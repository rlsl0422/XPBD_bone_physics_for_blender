"""Topology analysis, crease-aware simulation mesh generation, LRA tethers, and local-frame binding."""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
from typing import Dict, List, Optional, Set, Tuple

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import numpy as np

from .math_utils import clamp, stiffness_to_compliance
from .xpbd_bridge import XpbdClothBindRecord, has_cloth_remesh_api, remesh_cloth_surface_native


_CORE_PIN_EXCLUDE_TOKENS = (
    "thigh", "leg", "calf", "shin", "knee", "foot", "ankle", "toe",
    "skirt", "dress", "frill", "pleat", "hem", "cape", "cloak", "coat",
    "ribbon", "tie", "hair", "tail", "arm", "hand", "finger",
    "太もも", "足", "膝", "すね", "スカート", "裾", "フリル", "マント",
)
_CORE_PIN_ALLOW_TOKENS = (
    "pelvis", "hip", "hips", "waist", "spine", "chest", "torso", "abdomen",
    "clavicle", "shoulder", "neck", "back", "腰", "上半身", "下半身", "胴", "首", "肩",
)


def _is_core_anchor_bone_name(name: str) -> bool:
    low = (name or "").lower()
    if any(tok in low for tok in _CORE_PIN_EXCLUDE_TOKENS):
        return False
    return any(tok in low for tok in _CORE_PIN_ALLOW_TOKENS)


def _is_leg_bone_name(name: str) -> bool:
    low = (name or "").lower()
    return any(tok in low for tok in ("thigh", "leg", "calf", "shin", "knee", "foot", "upleg", "太もも", "足", "膝", "すね"))


def _closest_point_on_triangle(p: Vector, a: Vector, b: Vector, c: Vector) -> Tuple[Vector, float, float, float]:
    """Return (closest_pt, u, v, w) for point p and triangle (a, b, c) with u+v+w = 1."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = ab.dot(ap)
    d2 = ac.dot(ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return (a, 1.0, 0.0, 0.0)

    bp = p - b
    d3 = ab.dot(bp)
    d4 = ac.dot(bp)
    if d3 >= 0.0 and d4 <= d3:
        return (b, 0.0, 1.0, 0.0)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3) if abs(d1 - d3) > 1e-12 else 0.0
        return (a + ab * v, 1.0 - v, v, 0.0)

    cp = p - c
    d5 = ab.dot(cp)
    d6 = ac.dot(cp)
    if d6 >= 0.0 and d5 <= d6:
        return (c, 0.0, 0.0, 1.0)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6) if abs(d2 - d6) > 1e-12 else 0.0
        return (a + ac * w, 1.0 - w, 0.0, w)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        denom = (d4 - d3) + (d5 - d6)
        w = (d4 - d3) / denom if abs(denom) > 1e-12 else 0.0
        return (b + (c - b) * w, 0.0, 1.0 - w, w)

    denom = va + vb + vc
    if abs(denom) <= 1e-12:
        return (a, 1.0, 0.0, 0.0)
    inv_d = 1.0 / denom
    v = vb * inv_d
    w = vc * inv_d
    u = 1.0 - v - w
    return (a + ab * v + ac * w, u, v, w)


@dataclass
class TopologyReport:
    raw_verts: int = 0
    raw_faces: int = 0
    raw_islands: int = 0
    welded_verts: int = 0
    welded_shells: int = 0
    main_shells: int = 0
    trim_shells: int = 0
    duplicate_backfaces_removed: int = 0
    is_solidified: bool = False
    median_thickness: float = 0.0
    sharp_edge_ratio: float = 0.0
    crease_edges_raw: int = 0
    boundary_ratio: float = 0.0
    is_tube_like: bool = False
    angular_coverage_deg: float = 0.0
    recommended_mode: str = "CREASE_AWARE_MESH"
    recommended_preset: str = "SOFT_CLOTH"
    weld_eps: float = 0.0005

    def summary_text(self) -> str:
        parts = [f"{self.recommended_mode.replace('_', ' ').title()}"]
        if self.raw_islands > 1:
            parts.append(f"{self.raw_islands} isl->{self.main_shells} sh")
        elif self.main_shells > 1:
            parts.append(f"{self.main_shells} tiers")
        if self.is_solidified:
            parts.append(f"Solid {self.median_thickness * 1000.0:.1f}mm")
        elif self.duplicate_backfaces_removed > 0:
            parts.append("2-sided dedup")
        return " · ".join(parts)


@dataclass
class ClothProxyData:
    report: TopologyReport
    effective_mode: str
    proxy_rest_pos: np.ndarray        # (P, 3) float32 in mesh local space
    proxy_rest_n: np.ndarray          # (P, 3) float32 in mesh local space
    proxy_inv_mass: np.ndarray        # (P,) float32
    proxy_retention_comp: np.ndarray  # (P,) float32
    proxy_backstop_dist: np.ndarray   # (P,) float32
    proxy_backstop_inward: np.ndarray # (P,) float32
    proxy_shell_id: np.ndarray        # (P,) int32
    proxy_tris: np.ndarray            # (T, 3) int32
    proxy_edges: np.ndarray           # (E, 2) int32 (all structural edges)
    crease_edges: np.ndarray          # (Ec, 2) int32 (folded crease edges)
    panel_edges: np.ndarray           # (Ep, 2) int32 (supple flat-panel edges)
    stretch_pairs: np.ndarray         # (S, 2) int32
    stretch_rest: np.ndarray          # (S,) float32
    stretch_comp: np.ndarray          # (S,) float32
    compress_comp: np.ndarray         # (S,) float32
    bend_quads: np.ndarray            # (B, 4) int32
    bend_rest_angles: np.ndarray      # (B,) float32
    bend_comp: np.ndarray             # (B,) float32
    tether_pairs: np.ndarray          # (L, 2) int32
    tether_max_dists: np.ndarray      # (L,) float32
    tether_comp: np.ndarray           # (L,) float32
    bind_records: object              # (XpbdClothBindRecord * R) ctypes array
    render_blend_weights: np.ndarray  # (R,) float32
    render_vert_count: int = 0
    pin_indices: List[int] = field(default_factory=list)
    anchor_bone_name: str = ""
    proxy_bone_weights: List[List[Tuple[str, float]]] = field(default_factory=list)
    proxy_core_weights: List[List[Tuple[str, float]]] = field(default_factory=list)
    mountain_crease_edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int32))
    valley_crease_edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int32))
    uniform_spacing_m: float = 0.0
    edge_ratio_p90_p10: float = 1.0
    median_aspect_ratio: float = 1.0
    # Live parameter update metadata (enables zero-rebuild material tuning)
    stretch_kind: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int8))
    bend_is_crease: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=bool))
    particle_depth_t: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    tether_base_dists: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    inward_collision_pad: float = 0.0


def _weld_and_clean_mesh(mesh_obj, weld_eps_override: float = 0.0):
    """Analyze mesh_obj, weld spatially close verts, deduplicate zero-thickness backfaces, and split shells."""
    me = mesh_obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    n_raw_v = len(bm.verts)
    n_raw_f = len(bm.faces)
    if n_raw_v == 0 or n_raw_f == 0:
        bm.free()
        raise ValueError(f"Mesh '{mesh_obj.name}' has no geometry")

    raw_coords = np.empty(n_raw_v * 3, dtype=np.float32)
    me.vertices.foreach_get("co", raw_coords)
    raw_coords = raw_coords.reshape((n_raw_v, 3))
    bb_min = raw_coords.min(axis=0)
    bb_max = raw_coords.max(axis=0)
    diag = float(np.linalg.norm(bb_max - bb_min))
    weld_eps = float(weld_eps_override) if weld_eps_override > 1e-6 else max(0.0003, min(0.00055, 0.00065 * diag))

    parent_raw = list(range(n_raw_v))

    def _find(arr, x):
        while arr[x] != x:
            arr[x] = arr[arr[x]]
            x = arr[x]
        return x

    def _union(arr, a, b):
        ra, rb = _find(arr, a), _find(arr, b)
        if ra != rb:
            arr[ra] = rb

    for e in bm.edges:
        _union(parent_raw, e.verts[0].index, e.verts[1].index)
    raw_island_id = [_find(parent_raw, i) for i in range(n_raw_v)]
    raw_islands = len(set(raw_island_id))
    raw_is_bnd = [False] * n_raw_v
    for e in bm.edges:
        if len(e.link_faces) <= 1:
            raw_is_bnd[e.verts[0].index] = True
            raw_is_bnd[e.verts[1].index] = True

    sharp_edges = sum(
        1 for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > 0.436
    )
    sharp_ratio = float(sharp_edges) / float(max(1, len(bm.edges)))

    # Seam-aware KDTree spatial weld: weld across split islands, compatible boundary seams, or exact duplicates,
    # NEVER across interior manifold vertices or opposite-facing boundary walls of a tight 180-deg knife-pleat fold!
    raw_vn = [v.normal.copy() for v in bm.verts]
    kd = KDTree(n_raw_v)
    for i in range(n_raw_v):
        kd.insert(Vector(raw_coords[i]), i)
    kd.balance()

    parent_w = list(range(n_raw_v))
    for i in range(n_raw_v):
        vi = Vector(raw_coords[i])
        isl_i = raw_island_id[i]
        bnd_i = raw_is_bnd[i]
        ni = raw_vn[i]
        for (_co, j, d) in kd.find_range(vi, weld_eps):
            if j <= i:
                continue
            same_side_bnd = bnd_i and raw_is_bnd[j] and (ni.dot(raw_vn[j]) > -0.25)
            if isl_i != raw_island_id[j] or same_side_bnd or d < 1e-5:
                _union(parent_w, i, j)

    root_to_w: Dict[int, int] = {}
    raw_to_w = [0] * n_raw_v
    w_sums: List[Vector] = []
    w_counts: List[int] = []
    for i in range(n_raw_v):
        r = _find(parent_w, i)
        wi = root_to_w.get(r)
        if wi is None:
            wi = len(w_sums)
            root_to_w[r] = wi
            w_sums.append(Vector((0.0, 0.0, 0.0)))
            w_counts.append(0)
        raw_to_w[i] = wi
        w_sums[wi] += bm.verts[i].co
        w_counts[wi] += 1

    n_w = len(w_sums)
    w_pos = [w_sums[i] / float(w_counts[i]) for i in range(n_w)]
    mesh_cen = sum(w_pos, Vector((0.0, 0.0, 0.0))) / float(max(1, n_w))

    # Deduplicate polygons (e.g. opposite-winding zero-thickness backfaces) BEFORE triangulation
    # so opposing quad diagonals don't leave duplicated sheets or 4-face non-manifold edges.
    poly_map: Dict[Tuple[int, ...], Tuple[List[int], float]] = {}
    dup_removed = 0
    for f in bm.faces:
        raw_v = [raw_to_w[v.index] for v in f.verts]
        uniq_v: List[int] = []
        for idx in raw_v:
            if not uniq_v or uniq_v[-1] != idx:
                uniq_v.append(idx)
        if len(uniq_v) > 1 and uniq_v[0] == uniq_v[-1]:
            uniq_v.pop()
        if len(set(uniq_v)) < 3:
            continue

        p_cr = Vector((0.0, 0.0, 0.0))
        p_cen = Vector((0.0, 0.0, 0.0))
        for pv in uniq_v:
            p_cen += w_pos[pv]
        p_cen *= 1.0 / float(len(uniq_v))
        p0 = w_pos[uniq_v[0]]
        for k in range(1, len(uniq_v) - 1):
            p_cr += (w_pos[uniq_v[k]] - p0).cross(w_pos[uniq_v[k + 1]] - p0)
        if p_cr.length_squared < 1e-18:
            continue
        p_rad = Vector((p_cen.x - mesh_cen.x, p_cen.y - mesh_cen.y, 0.0))
        p_out_score = p_cr.dot(p_rad)

        pkey = tuple(sorted(set(uniq_v)))
        prev_poly = poly_map.get(pkey)
        if prev_poly is None:
            poly_map[pkey] = (uniq_v, p_out_score)
        else:
            dup_removed += 1
            if p_out_score > prev_poly[1]:
                poly_map[pkey] = (uniq_v, p_out_score)

    # Triangulate surviving polygons and run triangle-level safety deduplication
    tri_map: Dict[Tuple[int, int, int], Tuple[Tuple[int, int, int], float]] = {}
    for uniq_v, _p_score in poly_map.values():
        tris_local = [(uniq_v[0], uniq_v[k], uniq_v[k + 1]) for k in range(1, len(uniq_v) - 1)]
        for a, b, c in tris_local:
            if a == b or b == c or a == c:
                continue
            pa, pb, pc = w_pos[a], w_pos[b], w_pos[c]
            cr = (pb - pa).cross(pc - pa)
            area2 = cr.length
            if area2 < 1e-10:
                continue
            key = tuple(sorted((a, b, c)))
            tri_cen = (pa + pb + pc) * (1.0 / 3.0)
            rad_dir = Vector((tri_cen.x - mesh_cen.x, tri_cen.y - mesh_cen.y, 0.0))
            out_score = cr.dot(rad_dir)
            prev = tri_map.get(key)
            if prev is None:
                tri_map[key] = ((a, b, c), out_score)
            else:
                dup_removed += 1
                if out_score > prev[1]:
                    tri_map[key] = ((a, b, c), out_score)

    w_tris = [v[0] for v in tri_map.values()]

    # Deduplicate zero-thickness opposite-diagonal quad backfaces (same 4 welded vertices, opposing normals)
    if w_tris:
        t_norm: List[Vector] = []
        t_cen: List[Vector] = []
        t_out: List[float] = []
        e2t: Dict[Tuple[int, int], List[int]] = {}
        for ti, (a, b, c) in enumerate(w_tris):
            pa, pb, pc = w_pos[a], w_pos[b], w_pos[c]
            cr = (pb - pa).cross(pc - pa)
            t_norm.append(cr.normalized() if cr.length_squared > 1e-14 else Vector((0.0, 0.0, 1.0)))
            tc = (pa + pb + pc) * (1.0 / 3.0)
            t_cen.append(tc)
            t_out.append(cr.dot(Vector((tc.x - mesh_cen.x, tc.y - mesh_cen.y, 0.0))))
            for u, v in ((a, b), (b, c), (c, a)):
                ek = (u, v) if u < v else (v, u)
                e2t.setdefault(ek, []).append(ti)

        quad_tris: Dict[Tuple[int, ...], Set[int]] = {}
        for (u, v), tl in e2t.items():
            if len(tl) < 2:
                continue
            ev_vec = w_pos[v] - w_pos[u]
            ev_len = ev_vec.length
            if ev_len < 1e-10:
                continue
            ev = ev_vec * (1.0 / ev_len)
            for ii in range(len(tl)):
                t1 = tl[ii]
                n1 = t_norm[t1]
                c1 = t_cen[t1]
                for jj in range(ii + 1, len(tl)):
                    t2 = tl[jj]
                    n2 = t_norm[t2]
                    if n1.dot(n2) >= -0.92:
                        continue
                    c2 = t_cen[t2]
                    d1 = c1 - w_pos[u]
                    d1 = d1 - ev * d1.dot(ev)
                    d2 = c2 - w_pos[u]
                    d2 = d2 - ev * d2.dot(ev)
                    if d1.dot(d2) <= 0.0 or abs((c2 - c1).dot(n1)) > 0.002:
                        continue
                    qkey = tuple(sorted(set(w_tris[t1]) | set(w_tris[t2])))
                    if len(qkey) == 4:
                        quad_tris.setdefault(qkey, set()).update((t1, t2))

        quad_rm: Set[int] = set()
        for tset in quad_tris.values():
            if len(tset) != 4:
                continue
            tl = list(tset)
            ref_n = t_norm[tl[0]]
            grp_a = [ti for ti in tl if t_norm[ti].dot(ref_n) > 0.0]
            grp_b = [ti for ti in tl if t_norm[ti].dot(ref_n) <= 0.0]
            if len(grp_a) == 2 and len(grp_b) == 2:
                sa = sum(t_out[ti] for ti in grp_a)
                sb = sum(t_out[ti] for ti in grp_b)
                quad_rm.update(grp_b if sa >= sb else grp_a)
        if quad_rm:
            w_tris = [tri for i, tri in enumerate(w_tris) if i not in quad_rm]
            dup_removed += len(quad_rm)

    # Boundary-edge ratio on welded triangle soup distinguishes truly closed Solidified shells from single sheets
    w_edge_counts: Dict[Tuple[int, int], int] = {}
    w_edge_tris: Dict[Tuple[int, int], List[Vector]] = {}
    w_fn = [Vector((0.0, 0.0, 0.0)) for _ in range(n_w)]
    for a, b, c in w_tris:
        cr = (w_pos[b] - w_pos[a]).cross(w_pos[c] - w_pos[a])
        w_fn[a] += cr
        w_fn[b] += cr
        w_fn[c] += cr
        cr_n = cr.normalized() if cr.length_squared > 1e-14 else Vector((0.0, 0.0, 1.0))
        for u, v in ((a, b), (b, c), (c, a)):
            ek = (u, v) if u < v else (v, u)
            w_edge_counts[ek] = w_edge_counts.get(ek, 0) + 1
            w_edge_tris.setdefault(ek, []).append(cr_n)

    for i in range(n_w):
        if w_fn[i].length_squared > 1e-12:
            w_fn[i].normalize()

    bnd_edges = sum(1 for cnt in w_edge_counts.values() if cnt == 1)
    bnd_ratio = float(bnd_edges) / float(max(1, len(w_edge_counts)))
    crease_edges_raw = sum(
        1 for ns in w_edge_tris.values()
        if len(ns) == 2 and ns[0].dot(ns[1]) <= math.cos(math.radians(25.0))
    )

    w_kd = KDTree(n_w)
    for i, p in enumerate(w_pos):
        w_kd.insert(p, i)
    w_kd.balance()

    opp_dists: List[float] = []
    opp_back_dists: List[float] = []
    thick_min = max(0.0015, weld_eps * 1.5)
    thick_max = 0.028
    for i in range(n_w):
        ni = w_fn[i]
        if ni.length_squared < 0.5:
            continue
        best_d = None
        best_back_d = None
        pi = w_pos[i]
        for (_co, j, dist) in w_kd.find_range(pi, thick_max):
            if j == i or dist < thick_min:
                continue
            if ni.dot(w_fn[j]) < -0.55:
                if best_d is None or dist < best_d:
                    best_d = dist
                # True solidified inner/outer wall partner lies BEHIND vertex i along -ni
                if (w_pos[j] - pi).dot(ni) < -0.35 * dist:
                    if best_back_d is None or dist < best_back_d:
                        best_back_d = dist
        if best_d is not None:
            opp_dists.append(best_d)
        if best_back_d is not None:
            opp_back_dists.append(best_back_d)

    # True solidified shells have balanced outward/inward wall areas (~1:1) and >55% behind-paired verts;
    # deep single-sheet knife-pleated skirts (e.g. skirt3) have mostly outward area (in/out ~ 0.2) and open waist/hem loops.
    # Compute orientation-invariant spine axis from area-weighted normal tensor so rotated/Y-up meshes classify identically.
    norm_tensor = np.zeros((3, 3), dtype=np.float64)
    w_tot_area = 0.0
    for a, b, c in w_tris:
        pa, pb, pc = w_pos[a], w_pos[b], w_pos[c]
        cr = (pb - pa).cross(pc - pa)
        area = 0.5 * cr.length
        if area < 1e-10:
            continue
        cn = cr / (2.0 * area)
        nv_arr = np.array([cn.x, cn.y, cn.z], dtype=np.float64)
        norm_tensor += area * np.outer(nv_arr, nv_arr)
        w_tot_area += area
    if w_tot_area > 1e-10:
        _ev, _evec = np.linalg.eigh(norm_tensor / w_tot_area)
        spine_ax = Vector(_evec[:, 0].tolist()).normalized()
    else:
        spine_ax = Vector((0.0, 0.0, 1.0))

    out_area = 0.0
    in_area = 0.0
    for a, b, c in w_tris:
        pa, pb, pc = w_pos[a], w_pos[b], w_pos[c]
        cr = (pb - pa).cross(pc - pa)
        area = 0.5 * cr.length
        if area < 1e-10:
            continue
        tc = (pa + pb + pc) * (1.0 / 3.0)
        rel = tc - mesh_cen
        rad = rel - spine_ax * rel.dot(spine_ax)
        if rad.length_squared > 1e-10:
            rd = cr.normalized().dot(rad.normalized())
            if rd > 0.20:
                out_area += area
            elif rd < -0.20:
                in_area += area
    wall_balance = min(out_area, in_area) / max(1e-6, max(out_area, in_area))
    is_solidified = (
        (bnd_ratio < 0.025)
        and (len(opp_back_dists) > max(16, int(0.55 * n_w)))
        and (wall_balance > 0.55)
    )
    med_thick = float(sorted(opp_back_dists)[len(opp_back_dists) // 2]) if opp_back_dists else (
        float(sorted(opp_dists)[len(opp_dists) // 2]) if opp_dists else 0.0
    )

    # Connected shells over w_tris
    sh_parent = list(range(n_w))
    for a, b, c in w_tris:
        _union(sh_parent, a, b)
        _union(sh_parent, b, c)

    shell_verts: Dict[int, List[int]] = {}
    for i in range(n_w):
        r = _find(sh_parent, i)
        shell_verts.setdefault(r, []).append(i)

    shell_tris_map: Dict[int, List[Tuple[int, int, int]]] = {}
    for a, b, c in w_tris:
        r = _find(sh_parent, a)
        shell_tris_map.setdefault(r, []).append((a, b, c))

    shells_sorted = sorted(
        [(r, vs, shell_tris_map.get(r, [])) for r, vs in shell_verts.items() if shell_tris_map.get(r)],
        key=lambda x: -len(x[1]),
    )

    z_all_min = float(bb_min[2])
    z_all_max = float(bb_max[2])
    z_all_span = max(1e-4, z_all_max - z_all_min)

    main_shells = []
    trim_shells = []
    for idx_s, (_r, vs, ts) in enumerate(shells_sorted):
        zs = [w_pos[i].z for i in vs]
        z0, z1 = min(zs), max(zs)
        z_span = z1 - z0
        is_top_trim = (
            idx_s > 0
            and len(shells_sorted) >= 2
            and z_span < 0.14 * z_all_span
            and z0 > (z_all_max - 0.25 * z_all_span)
        )
        if is_top_trim:
            trim_shells.append((vs, ts))
        else:
            main_shells.append((vs, ts))
    if not main_shells and trim_shells:
        main_shells = trim_shells
        trim_shells = []

    cx = float(mesh_cen.x)
    cy = float(mesh_cen.y)
    z_mid = 0.5 * (z_all_min + z_all_max)
    z_band = max(0.02, 0.20 * z_all_span)
    bins = [False] * 16
    r_vals = []
    for i in range(n_w):
        if abs(w_pos[i].z - z_mid) <= z_band:
            rx = w_pos[i].x - cx
            ry = w_pos[i].y - cy
            rr = math.hypot(rx, ry)
            r_vals.append(rr)
            ang = math.atan2(ry, rx) + math.pi
            bi = min(15, max(0, int((ang / (2.0 * math.pi)) * 16.0)))
            bins[bi] = True
    cov_deg = (sum(1 for b in bins if b) / 16.0) * 360.0
    min_r = min(r_vals) if r_vals else 0.0
    is_tube_like = (cov_deg >= 270.0) and (min_r > 0.02)

    bm.free()

    return {
        "raw_verts": n_raw_v,
        "raw_faces": n_raw_f,
        "raw_islands": raw_islands,
        "raw_coords": raw_coords,
        "raw_to_w": raw_to_w,
        "weld_eps": weld_eps,
        "w_pos": w_pos,
        "w_fn": w_fn,
        "w_tris": w_tris,
        "dup_removed": dup_removed,
        "is_solidified": is_solidified,
        "med_thick": med_thick,
        "sharp_ratio": sharp_ratio,
        "crease_edges_raw": crease_edges_raw,
        "bnd_ratio": bnd_ratio,
        "main_shells": main_shells,
        "trim_shells": trim_shells,
        "is_tube_like": is_tube_like,
        "cov_deg": cov_deg,
        "bb_min": bb_min,
        "bb_max": bb_max,
    }


def analyze_cloth_topology(mesh_obj, weld_eps_override: float = 0.0) -> TopologyReport:
    """Inspect a garment mesh and return topology diagnostics and recommended proxy/preset."""
    info = _weld_and_clean_mesh(mesh_obj, weld_eps_override=weld_eps_override)
    n_main = len(info["main_shells"])
    n_trim = len(info["trim_shells"])
    is_tube = info["is_tube_like"]
    is_solid = info["is_solidified"]
    sharp = info["sharp_ratio"]
    crease_raw = info["crease_edges_raw"]
    raw_isl = info["raw_islands"]
    n_w = len(info["w_pos"])

    rec_mode = "UNIFORM_GRID" if has_cloth_remesh_api() else "CREASE_AWARE_MESH"
    if n_main >= 2 and is_tube:
        rec_preset = "RUFFLED_SKIRT"
    elif is_tube and (is_solid or sharp > 0.06 or crease_raw >= 30 or raw_isl >= 10):
        rec_preset = "PLEATED_SKIRT"
    elif not is_tube:
        rec_preset = "FOLDED_COAT" if is_solid else "HEAVY_CAPE"
    elif n_w > 450 and info["dup_removed"] == 0:
        rec_preset = "RUFFLED_SKIRT"
    else:
        rec_preset = "SOFT_CLOTH"

    return TopologyReport(
        raw_verts=info["raw_verts"],
        raw_faces=info["raw_faces"],
        raw_islands=raw_isl,
        welded_verts=n_w,
        welded_shells=n_main + n_trim,
        main_shells=n_main,
        trim_shells=n_trim,
        duplicate_backfaces_removed=info["dup_removed"],
        is_solidified=is_solid,
        median_thickness=info["med_thick"],
        sharp_edge_ratio=sharp,
        crease_edges_raw=crease_raw,
        boundary_ratio=info["bnd_ratio"],
        is_tube_like=is_tube,
        angular_coverage_deg=info["cov_deg"],
        recommended_mode=rec_mode,
        recommended_preset=rec_preset,
        weld_eps=info["weld_eps"],
    )


def _build_pleated_envelope_proxy(
    info: dict,
    nu: int,
    nv: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """Fit a smooth (Nu x Nv) cylindrical mid-surface envelope to a tube-like pleated skirt."""
    nu = max(12, min(64, int(nu)))
    nv = max(4, min(24, int(nv)))
    w_pos: List[Vector] = info["w_pos"]
    main_vs: List[int] = info["main_shells"][0][0]

    pts = np.array([[w_pos[i].x, w_pos[i].y, w_pos[i].z] for i in main_vs], dtype=np.float64)
    z_min_g = float(pts[:, 2].min())
    z_max_g = float(pts[:, 2].max())
    z_span_g = max(1e-4, z_max_g - z_min_g)

    n_slices = 8
    slice_cx = np.zeros(n_slices, dtype=np.float64)
    slice_cy = np.zeros(n_slices, dtype=np.float64)
    for si in range(n_slices):
        zs0 = z_min_g + (si / n_slices) * z_span_g
        zs1 = z_min_g + ((si + 1) / n_slices) * z_span_g
        mask = (pts[:, 2] >= zs0 - 0.05 * z_span_g) & (pts[:, 2] <= zs1 + 0.05 * z_span_g)
        if np.any(mask):
            slice_cx[si] = float(pts[mask, 0].mean())
            slice_cy[si] = float(pts[mask, 1].mean())
        else:
            slice_cx[si] = float(pts[:, 0].mean())
            slice_cy[si] = float(pts[:, 1].mean())

    def _center_at_z(zv: float) -> Tuple[float, float]:
        t = clamp((zv - z_min_g) / z_span_g, 0.0, 1.0) * (n_slices - 1)
        i0 = int(math.floor(t))
        i1 = min(n_slices - 1, i0 + 1)
        f = t - i0
        return (
            float(slice_cx[i0] * (1.0 - f) + slice_cx[i1] * f),
            float(slice_cy[i0] * (1.0 - f) + slice_cy[i1] * f),
        )

    cx_m = float(pts[:, 0].mean())
    cy_m = float(pts[:, 1].mean())
    pts_dx = pts[:, 0] - cx_m
    pts_dy = pts[:, 1] - cy_m
    pts_ang = np.arctan2(pts_dy, pts_dx)
    pts_r = np.hypot(pts_dx, pts_dy)

    dtheta = (2.0 * math.pi) / float(nu)
    z_top_col = np.zeros(nu, dtype=np.float64)
    z_bot_col = np.zeros(nu, dtype=np.float64)
    for iu in range(nu):
        th = -math.pi + (iu + 0.5) * dtheta
        ang_diff = np.abs(np.arctan2(np.sin(pts_ang - th), np.cos(pts_ang - th)))
        col_mask = ang_diff <= dtheta * 1.65
        if np.any(col_mask):
            z_top_col[iu] = float(pts[col_mask, 2].max())
            z_bot_col[iu] = float(pts[col_mask, 2].min())
        else:
            z_top_col[iu] = z_max_g
            z_bot_col[iu] = z_min_g

    z_top_s = np.array(
        [0.2 * z_top_col[(iu - 1) % nu] + 0.6 * z_top_col[iu] + 0.2 * z_top_col[(iu + 1) % nu] for iu in range(nu)]
    )
    z_bot_s = np.array(
        [0.2 * z_bot_col[(iu - 1) % nu] + 0.6 * z_bot_col[iu] + 0.2 * z_bot_col[(iu + 1) % nu] for iu in range(nu)]
    )

    sig_th = dtheta * 1.45
    sig_z = max(0.015, z_span_g / float(max(2, nv - 1)) * 0.95)
    inv_2sig_th2 = 1.0 / (2.0 * sig_th * sig_th)
    inv_2sig_z2 = 1.0 / (2.0 * sig_z * sig_z)

    p_count = nu * nv
    pos = np.zeros((p_count, 3), dtype=np.float32)
    shell_ids = np.zeros(p_count, dtype=np.int32)

    for iv in range(nv):
        vf = float(iv) / float(nv - 1)
        for iu in range(nu):
            th = -math.pi + (iu + 0.5) * dtheta
            zv = z_top_s[iu] * (1.0 - vf) + z_bot_s[iu] * vf
            c_x, c_y = _center_at_z(zv)

            ang_diff = np.arctan2(np.sin(pts_ang - th), np.cos(pts_ang - th))
            dz = pts[:, 2] - zv
            w = np.exp(-(ang_diff * ang_diff) * inv_2sig_th2 - (dz * dz) * inv_2sig_z2)
            w_sum = float(w.sum())
            if w_sum > 1e-8:
                px = float((w * pts[:, 0]).sum() / w_sum)
                py = float((w * pts[:, 1]).sum() / w_sum)
                r_w = float((w * np.hypot(pts[:, 0] - c_x, pts[:, 1] - c_y)).sum() / w_sum)
                px_r = c_x + r_w * math.cos(th)
                py_r = c_y + r_w * math.sin(th)
                px = 0.35 * px + 0.65 * px_r
                py = 0.35 * py + 0.65 * py_r
            else:
                r_fb = float(pts_r.mean())
                px = c_x + r_fb * math.cos(th)
                py = c_y + r_fb * math.sin(th)

            idx = iv * nu + iu
            pos[idx, 0] = px
            pos[idx, 1] = py
            pos[idx, 2] = zv

    tris_list: List[Tuple[int, int, int]] = []
    for iv in range(nv - 1):
        for iu in range(nu):
            un = (iu + 1) % nu
            a = iv * nu + iu
            b = iv * nu + un
            c = (iv + 1) * nu + iu
            d = (iv + 1) * nu + un
            if (iv + iu) % 2 == 0:
                tris_list.append((a, b, d))
                tris_list.append((a, d, c))
            else:
                tris_list.append((a, b, c))
                tris_list.append((b, d, c))

    ring_2hop_pairs: List[Tuple[int, int]] = []
    for iv in range(1, nv):
        for iu in range(nu):
            ring_2hop_pairs.append((iv * nu + iu, iv * nu + ((iu + 2) % nu)))

    return pos, np.array(tris_list, dtype=np.int32), shell_ids, ring_2hop_pairs


def _peel_solidified_shell_bmesh(
    w_pos: List[Vector],
    shell_tris: List[Tuple[int, int, int]],
    med_thick: float,
) -> Tuple[List[Vector], List[Tuple[int, int, int]]]:
    """Extract outer wall of a solidified shell and offset inward by 0.5*thickness to mid-surface."""
    bm = bmesh.new()
    used_verts: Dict[int, object] = {}
    for a, b, c in shell_tris:
        for idx in (a, b, c):
            if idx not in used_verts:
                used_verts[idx] = bm.verts.new(w_pos[idx])
        try:
            bm.faces.new((used_verts[a], used_verts[b], used_verts[c]))
        except ValueError:
            pass
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    cen = Vector((0.0, 0.0, 0.0))
    for v in bm.verts:
        cen += v.co
    if len(bm.verts) > 0:
        cen /= float(len(bm.verts))

    face_rad_dot: Dict[object, float] = {}
    for f in bm.faces:
        fc = f.calc_center_median()
        rad = Vector((fc.x - cen.x, fc.y - cen.y, 0.0))
        face_rad_dot[f] = f.normal.dot(rad.normalized()) if rad.length_squared > 1e-12 else 0.0

    # Remove only true solidify rim bridge faces (waist/hem caps or thin vertical slit bridges)
    rim_edge_max = max(0.002, med_thick * 1.65)
    rim_faces = set()
    for f in bm.faces:
        if not f.edges:
            continue
        min_edge = min(e.calc_length() for e in f.edges)
        if min_edge > rim_edge_max or abs(face_rad_dot[f]) >= 0.45:
            continue
        if abs(f.normal.z) > 0.55:
            rim_faces.add(f)
            continue
        out_inc = [
            fa
            for v in f.verts
            for fa in v.link_faces
            if fa != f and face_rad_dot.get(fa, 0.0) > 0.20
        ]
        in_inc = [
            fb
            for v in f.verts
            for fb in v.link_faces
            if fb != f and face_rad_dot.get(fb, 0.0) < -0.20
        ]
        if any(fa.normal.dot(fb.normal) < -0.60 for fa in out_inc for fb in in_inc):
            rim_faces.add(f)

    if rim_faces and len(rim_faces) < len(bm.faces) * 0.4:
        bmesh.ops.delete(bm, geom=list(rim_faces), context="FACES")
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

    def _collect_components() -> List[Tuple[float, List]]:
        bm.faces.ensure_lookup_table()
        visited: Set[int] = set()
        result: List[Tuple[float, List]] = []
        for f in bm.faces:
            if f.index in visited:
                continue
            stack = [f]
            comp_faces = []
            out_score = 0.0
            while stack:
                cur = stack.pop()
                if cur.index in visited:
                    continue
                visited.add(cur.index)
                comp_faces.append(cur)
                fc = cur.calc_center_median()
                rad = Vector((fc.x - cen.x, fc.y - cen.y, 0.0))
                out_score += cur.normal.dot(rad) * cur.calc_area()
                for e in cur.edges:
                    for nf in e.link_faces:
                        if nf.index not in visited:
                            stack.append(nf)
            result.append((out_score, comp_faces))
        return result

    comps = _collect_components()
    if len(comps) < 2:
        wide_edge_max = max(0.002, med_thick * 2.0)
        wide_caps = [
            f
            for f in bm.faces
            if f.edges
            and min(e.calc_length() for e in f.edges) <= wide_edge_max
            and abs(f.normal.z) > 0.45
            and abs(face_rad_dot.get(f, 0.0)) < 0.45
        ]
        if wide_caps and len(wide_caps) < len(bm.faces) * 0.4:
            bmesh.ops.delete(bm, geom=wide_caps, context="FACES")
            bm.verts.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            comps = _collect_components()

    if len(comps) < 2:
        bm.free()
        return w_pos, shell_tris

    comps.sort(key=lambda x: -x[0])
    keep_set = set(comps[0][1])
    del_faces = [f for f in bm.faces if f not in keep_set]
    if del_faces:
        bmesh.ops.delete(bm, geom=del_faces, context="FACES")
        orphan_verts = [v for v in bm.verts if not v.link_faces]
        if orphan_verts:
            bmesh.ops.delete(bm, geom=orphan_verts, context="VERTS")
    bm.normal_update()
    for v in bm.verts:
        v.co -= v.normal * (0.5 * med_thick)

    bm.verts.ensure_lookup_table()
    v_idx_map = {v: i for i, v in enumerate(bm.verts)}
    out_pos = [v.co.copy() for v in bm.verts]
    out_tris = [
        (v_idx_map[f.verts[0]], v_idx_map[f.verts[1]], v_idx_map[f.verts[2]])
        for f in bm.faces
        if len(f.verts) == 3
    ]
    bm.free()
    return out_pos, out_tris


def _refine_and_decimate_crease_bmesh(
    pts: List[Vector],
    tris: List[Tuple[int, int, int]],
    target_verts: int,
    crease_angle_rad: float,
    subdivide_long: bool = True,
    max_edge_len: float = 0.042,
    direct_mode: bool = False,
) -> Tuple[List[Vector], List[Tuple[int, int, int]]]:
    """Refine long planar strips AND decimate flat interiors while strictly preserving sharp fold creases."""
    bm = bmesh.new()
    bverts = [bm.verts.new(p) for p in pts]
    for a, b, c in tris:
        try:
            bm.faces.new((bverts[a], bverts[b], bverts[c]))
        except ValueError:
            pass
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    # 1. Subdivide overly long panel edges (e.g. long vertical strips in skirt1 & skirt4)
    if not direct_mode and subdivide_long and max_edge_len > 1e-3:
        for _pass in range(2):
            if len(bm.verts) >= target_verts:
                break
            bm.edges.ensure_lookup_table()
            long_edges = [
                (e.calc_length(), e)
                for e in bm.edges
                if e.calc_length() > max_edge_len
            ]
            if not long_edges:
                break
            long_edges.sort(key=lambda x: -x[0])
            budget_left = max(1, target_verts - len(bm.verts))
            chosen = [e for _, e in long_edges[:budget_left]]
            bmesh.ops.subdivide_edges(bm, edges=chosen, cuts=1, use_grid_fill=True)
            non_tri = [f for f in bm.faces if len(f.verts) > 3]
            if non_tri:
                bmesh.ops.triangulate(bm, faces=non_tri)
            bm.verts.ensure_lookup_table()
            bm.faces.ensure_lookup_table()

    # 2. Crease-preserving edge-collapse decimation when denser than target_verts
    if not direct_mode and len(bm.verts) > target_verts:
        non_tri = [f for f in bm.faces if len(f.verts) > 3]
        if non_tri:
            bmesh.ops.triangulate(bm, faces=non_tri)
        guard = 0
        while len(bm.verts) > target_verts and guard < 80:
            guard += 1
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.normal_update()

            is_crease_v = [False] * len(bm.verts)
            for e in bm.edges:
                if len(e.link_faces) == 2 and e.calc_face_angle(0.0) >= crease_angle_rad:
                    is_crease_v[e.verts[0].index] = True
                    is_crease_v[e.verts[1].index] = True

            cands = []
            for e in bm.edges:
                v0, v1 = e.verts[0], e.verts[1]
                if not e.is_boundary and v0.is_boundary and v1.is_boundary:
                    continue
                is_crease_edge = len(e.link_faces) == 2 and e.calc_face_angle(0.0) >= crease_angle_rad
                elen = e.calc_length()
                if is_crease_edge:
                    # Do not collapse sharp crease hinge edges
                    score = elen * 500.0
                elif e.is_boundary:
                    score = elen * 12.0
                elif v0.is_boundary != v1.is_boundary:
                    score = elen * 25.0
                elif is_crease_v[v0.index] and is_crease_v[v1.index]:
                    # Collapsing across flat face between two crease lines would bridge pleat
                    score = elen * 180.0
                elif is_crease_v[v0.index] or is_crease_v[v1.index]:
                    score = elen * 20.0
                else:
                    score = elen
                cands.append((score, e))
            if not cands:
                break
            cands.sort(key=lambda x: x[0])
            used: Set[int] = set()
            to_collapse = []
            need = len(bm.verts) - target_verts
            batch_cap = max(1, min(need, max(1, len(cands) // 4)))
            for _, e in cands:
                v0, v1 = e.verts[0], e.verts[1]
                if v0.index in used or v1.index in used:
                    continue
                conflict = False
                for ee in list(v0.link_edges) + list(v1.link_edges):
                    ov = ee.other_vert(v0 if v0 in ee.verts else v1)
                    if ov.index in used:
                        conflict = True
                        break
                if conflict:
                    continue
                for ee in list(v0.link_edges) + list(v1.link_edges):
                    used.add(ee.verts[0].index)
                    used.add(ee.verts[1].index)
                to_collapse.append(e)
                if len(to_collapse) >= batch_cap:
                    break
            if not to_collapse:
                break
            bmesh.ops.collapse(bm, edges=to_collapse, uvs=False)
            non_tri = [f for f in bm.faces if len(f.verts) > 3]
            if non_tri:
                bmesh.ops.triangulate(bm, faces=non_tri)

    # Remove degenerate faces / orphan verts
    bm.faces.ensure_lookup_table()
    degen = [f for f in bm.faces if len(f.verts) != 3 or f.calc_area() < 1e-10]
    if degen:
        bmesh.ops.delete(bm, geom=degen, context="FACES")
    orphans = [v for v in bm.verts if not v.link_faces]
    if orphans:
        bmesh.ops.delete(bm, geom=orphans, context="VERTS")

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    # Smooth ONLY flat interior panel vertices (never touch boundary or crease vertices!)
    if not direct_mode:
        crease_verts: Set[object] = set()
        for e in bm.edges:
            if len(e.link_faces) == 2 and e.calc_face_angle(0.0) >= crease_angle_rad:
                crease_verts.add(e.verts[0])
                crease_verts.add(e.verts[1])
        for _ in range(2):
            updates = {}
            for v in bm.verts:
                if v.is_boundary or v in crease_verts or not v.link_edges:
                    continue
                avg = Vector((0.0, 0.0, 0.0))
                for e in v.link_edges:
                    avg += e.other_vert(v).co
                avg /= float(len(v.link_edges))
                updates[v] = v.co.lerp(avg, 0.20)
            for v, cand_co in updates.items():
                old_co = v.co.copy()
                old_ns = [f.normal.copy() for f in v.link_faces]
                v.co = cand_co
                ok = True
                for f, on in zip(v.link_faces, old_ns):
                    f.normal_update()
                    if f.calc_area() < 1e-10 or f.normal.dot(on) < 0.45:
                        ok = False
                        break
                if not ok:
                    v.co = old_co
                    for f in v.link_faces:
                        f.normal_update()

    bm.verts.ensure_lookup_table()
    v_idx_map = {v: i for i, v in enumerate(bm.verts)}
    out_pos = [v.co.copy() for v in bm.verts]
    out_tris = [(v_idx_map[f.verts[0]], v_idx_map[f.verts[1]], v_idx_map[f.verts[2]]) for f in bm.faces]
    bm.free()
    return out_pos, out_tris


def _build_surface_proxy(
    info: dict,
    target_sim_verts: int,
    crease_angle_rad: float = math.radians(25.0),
    subdivide_long: bool = True,
    max_edge_len: float = 0.042,
    direct_mode: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """Build per-shell crease-aware simulation mesh (CREASE_AWARE_MESH / SURFACE_PROXY / DIRECT_WELDED)."""
    w_pos: List[Vector] = info["w_pos"]
    main_shells = info["main_shells"]
    is_solid = info["is_solidified"] and not direct_mode
    med_thick = info["med_thick"]

    total_shell_verts = sum(len(vs) for vs, _ in main_shells)
    all_pos: List[Vector] = []
    all_tris: List[Tuple[int, int, int]] = []
    all_shells: List[int] = []

    for s_id, (vs, ts) in enumerate(main_shells):
        g2l = {g: i for i, g in enumerate(vs)}
        s_pos = [w_pos[g].copy() for g in vs]
        s_tris = [(g2l[a], g2l[b], g2l[c]) for (a, b, c) in ts]

        if is_solid:
            s_pos, s_tris = _peel_solidified_shell_bmesh(s_pos, s_tris, med_thick)

        share = float(len(vs)) / float(max(1, total_shell_verts))
        s_budget = max(96, int(round(target_sim_verts * share)))
        s_pos, s_tris = _refine_and_decimate_crease_bmesh(
            s_pos,
            s_tris,
            target_verts=s_budget,
            crease_angle_rad=crease_angle_rad,
            subdivide_long=subdivide_long,
            max_edge_len=max_edge_len,
            direct_mode=direct_mode,
        )

        base = len(all_pos)
        all_pos.extend(s_pos)
        all_shells.extend([s_id] * len(s_pos))
        for a, b, c in s_tris:
            all_tris.append((base + a, base + b, base + c))

    pos_np = np.array([[p.x, p.y, p.z] for p in all_pos], dtype=np.float32)
    tri_np = np.array(all_tris, dtype=np.int32)
    sh_np = np.array(all_shells, dtype=np.int32)
    return pos_np, tri_np, sh_np, []


def _strip_narrow_border_lips(
    s_pos: List[Vector],
    s_tris: List[Tuple[int, int, int]],
) -> Tuple[List[Vector], List[Tuple[int, int, int]]]:
    """Strip narrow 90-deg turned-in hem/waist lip rings (e.g. 2mm rolled borders on MD/Clo3D skirts)."""
    if len(s_tris) < 64:
        return s_pos, s_tris
    bm = bmesh.new()
    bverts = [bm.verts.new(p) for p in s_pos]
    for a, b, c in s_tris:
        try:
            bm.faces.new((bverts[a], bverts[b], bverts[c]))
        except ValueError:
            pass
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    # Identify genuine continuous rolled border lip rings turned sharply (>70 deg) relative to their interior neighbor
    lip_faces = set()
    for f in bm.faces:
        if not any(e.is_boundary for e in f.edges):
            continue
        min_e = min(e.calc_length() for e in f.edges)
        if min_e > 0.0040:
            continue
        sharp_turn = False
        for e in f.edges:
            if len(e.link_faces) == 2:
                nf = e.link_faces[0] if e.link_faces[1] == f else e.link_faces[1]
                if not any(ne.is_boundary for ne in nf.edges):
                    if f.normal.dot(nf.normal) < 0.35:
                        sharp_turn = True
                        break
        if sharp_turn:
            lip_faces.add(f)

    # Also include the mating triangle of each narrow border quad (whose opposite edge lies on the sharp crease)
    if lip_faces:
        extra = set()
        for f in list(lip_faces):
            for e in f.edges:
                if len(e.link_faces) == 2:
                    nf = e.link_faces[0] if e.link_faces[1] == f else e.link_faces[1]
                    if nf not in lip_faces and nf.normal.dot(f.normal) > 0.85:
                        if min(ne.calc_length() for ne in nf.edges) <= 0.0045:
                            extra.add(nf)
        lip_faces |= extra

    # Ignore small isolated pleat corner gussets (< 40 faces) so normal pleated skirts keep full hem perimeter
    if len(lip_faces) < 40 or len(lip_faces) > int(0.10 * len(bm.faces)):
        bm.free()
        return s_pos, s_tris

    bmesh.ops.delete(bm, geom=list(lip_faces), context="FACES")
    orphans = [v for v in bm.verts if not v.link_faces]
    if orphans:
        bmesh.ops.delete(bm, geom=orphans, context="VERTS")
    bm.verts.ensure_lookup_table()
    v_idx_map = {v: i for i, v in enumerate(bm.verts)}
    out_pos = [v.co.copy() for v in bm.verts]
    out_tris = [
        (v_idx_map[f.verts[0]], v_idx_map[f.verts[1]], v_idx_map[f.verts[2]])
        for f in bm.faces
        if len(f.verts) == 3
    ]
    bm.free()
    return (out_pos, out_tris) if (out_pos and out_tris) else (s_pos, s_tris)


def _compute_shell_principal_frame(
    s_pos: List[Vector],
    s_tris: List[Tuple[int, int, int]],
) -> dict:
    """Compute orientation-invariant principal frame from area-weighted face normal outer-product tensor.

    For any tubular/flared skirt (tall or short, upright Z-up, Y-up 90-deg, or tilted), face normals are
    predominantly perpendicular to the garment spine, so the smallest eigenvector of N = sum(w_f * n_f n_f^T)
    is the exact garment spine axis. For a flat pleated curtain/panel, face normals align with the sheet
    thickness normal, so the largest eigenvalue dominates (lambda_2 >= 0.72 and lambda_1/lambda_2 < 0.30).
    """
    pts = np.array([[p.x, p.y, p.z] for p in s_pos], dtype=np.float64)
    tris = np.array(s_tris, dtype=np.int32)
    cen = pts.mean(axis=0)
    v0 = pts[tris[:, 0]]
    v1 = pts[tris[:, 1]]
    v2 = pts[tris[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    a2 = np.linalg.norm(cr, axis=1)
    valid = a2 > 1e-10
    if not np.any(valid):
        return {
            "kind": "TUBULAR",
            "cen": cen,
            "axis": np.array([0.0, 0.0, 1.0], dtype=np.float64),
            "u_vec": np.array([1.0, 0.0, 0.0], dtype=np.float64),
            "v_vec": np.array([0.0, 1.0, 0.0], dtype=np.float64),
            "cov_deg": 0.0,
            "evals": np.array([0.0, 0.5, 0.5], dtype=np.float64),
        }

    nrm = cr[valid] / a2[valid, None]
    w = 0.5 * a2[valid]
    w /= max(1e-12, float(w.sum()))
    N = (nrm * w[:, None]).T @ nrm
    evals, evecs = np.linalg.eigh(N)  # ascending: evals[0] <= evals[1] <= evals[2]

    ratio12 = float(evals[1]) / max(1e-6, float(evals[2]))
    is_planar = (float(evals[2]) >= 0.72) and (ratio12 < 0.30)

    if is_planar:
        n_sheet = evecs[:, 2].copy()
        n_sheet /= max(1e-12, float(np.linalg.norm(n_sheet)))
        # Pick u_vec & v_vec from in-plane vertex PCA so grid aligns naturally with curtain width & height
        rel = pts - cen
        rel_p = rel - np.outer(rel @ n_sheet, n_sheet)
        cov_p = (rel_p.T @ rel_p) / float(max(1, len(pts)))
        pevals, pevecs = np.linalg.eigh(cov_p)
        u_vec = pevecs[:, 2].copy()
        u_vec -= n_sheet * float(np.dot(u_vec, n_sheet))
        un = float(np.linalg.norm(u_vec))
        if un < 1e-6:
            u_vec = evecs[:, 0].copy()
            un = max(1e-12, float(np.linalg.norm(u_vec)))
        u_vec /= un
        v_vec = np.cross(n_sheet, u_vec)
        v_vec /= max(1e-12, float(np.linalg.norm(v_vec)))
        return {
            "kind": "PLANAR",
            "cen": cen,
            "axis": n_sheet,
            "u_vec": u_vec,
            "v_vec": v_vec,
            "cov_deg": 0.0,
            "evals": evals,
        }

    axis = evecs[:, 0].copy()
    axis /= max(1e-12, float(np.linalg.norm(axis)))
    # Consistent sign orientation (prefer +Z if close to vertical, else largest component positive)
    if abs(axis[2]) > 0.15:
        if axis[2] < 0.0:
            axis = -axis
    else:
        dom = int(np.argmax(np.abs(axis)))
        if axis[dom] < 0.0:
            axis = -axis

    # Build right-handed orthonormal basis (u_vec, v_vec, axis)
    u_vec = evecs[:, 1].copy()
    u_vec -= axis * float(np.dot(u_vec, axis))
    u_vec /= max(1e-12, float(np.linalg.norm(u_vec)))
    v_vec = np.cross(axis, u_vec)
    v_vec /= max(1e-12, float(np.linalg.norm(v_vec)))

    # Measure angular coverage around `axis` using surviving shell vertices only
    used_vi = np.unique(tris.ravel())
    rel = pts[used_vi] - cen
    h = rel @ axis
    h0, h1 = float(h.min()), float(h.max())
    h_mid = 0.5 * (h0 + h1)
    h_band = max(0.02, 0.25 * max(1e-4, h1 - h0))
    bmask = np.abs(h - h_mid) <= h_band
    if not np.any(bmask):
        bmask = np.ones(len(used_vi), dtype=bool)
    ru = rel[bmask] @ u_vec
    rv = rel[bmask] @ v_vec
    angs = np.arctan2(rv, ru) + math.pi
    bins = np.unique(np.clip((angs / (2.0 * math.pi) * 24.0).astype(np.int32), 0, 23))
    cov_deg = float(len(bins)) / 24.0 * 360.0

    return {
        "kind": "TUBULAR",
        "cen": cen,
        "axis": axis,
        "u_vec": u_vec,
        "v_vec": v_vec,
        "cov_deg": cov_deg,
        "evals": evals,
    }


def _detect_deep_overlapping_pleats(
    s_pos: List[Vector],
    s_tris: List[Tuple[int, int, int]],
) -> Tuple[bool, float, str, dict]:
    """Detect deep 180-deg overlapping Z-fold knife pleats in any orientation (tubular, open-slit, or planar)."""
    empty_frame: dict = {}
    if len(s_pos) < 120 or len(s_tris) < 120:
        return (False, 0.0, "NONE", empty_frame)
    bm = bmesh.new()
    bverts = [bm.verts.new(p) for p in s_pos]
    for a, b, c in s_tris:
        try:
            bm.faces.new((bverts[a], bverts[b], bverts[c]))
        except ValueError:
            pass
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    if len(bm.faces) < 64:
        bm.free()
        return (False, 0.0, "NONE", empty_frame)

    frame = _compute_shell_principal_frame(s_pos, s_tris)
    bvh = BVHTree.FromBMesh(bm)

    pts = np.array([[p.x, p.y, p.z] for p in s_pos], dtype=np.float64)
    cen = frame["cen"]
    axis = frame["axis"]
    u_vec = frame["u_vec"]
    v_vec = frame["v_vec"]
    rel = pts - cen

    total_rays = 0
    opp_hits = 0

    if frame["kind"] == "PLANAR":
        pu = rel @ u_vec
        pv = rel @ v_vec
        pw = rel @ axis
        u0, u1 = float(pu.min()), float(pu.max())
        v0, v1 = float(pv.min()), float(pv.max())
        w_start = float(pw.min()) - 0.05
        rdir = Vector(axis.tolist())
        for vf in np.linspace(0.15, 0.85, 7):
            vv = v0 + float(vf) * (v1 - v0)
            for uf in np.linspace(0.05, 0.95, 28):
                uu = u0 + float(uf) * (u1 - u0)
                orig_np = cen + u_vec * uu + v_vec * vv + axis * w_start
                cur = Vector(orig_np.tolist())
                hits = []
                for _ in range(10):
                    loc, nrm, _idx, _dist = bvh.ray_cast(cur, rdir)
                    if loc is None:
                        break
                    hits.append(float(nrm.dot(rdir)))
                    cur = loc + rdir * 0.0002
                if hits:
                    total_rays += 1
                    if any(s < -0.25 for s in hits) and any(s > 0.25 for s in hits):
                        opp_hits += 1
        bm.free()
        ratio = float(opp_hits) / float(max(1, total_rays))
        return (total_rays >= 32 and ratio >= 0.12, ratio, "PLANAR", frame)

    # Tubular (supports closed 360-deg tubes AND open-slit wrap skirts >= 150-deg in any 3D orientation)
    if frame["cov_deg"] < 150.0:
        bm.free()
        return (False, 0.0, "NONE", frame)

    ph = rel @ axis
    h0, h1 = float(ph.min()), float(ph.max())
    h_span = max(1e-4, h1 - h0)
    for hf in (0.30, 0.50, 0.70):
        hv = h0 + hf * h_span
        band = np.abs(ph - hv) <= 0.08 * h_span
        if np.any(band):
            cu = float((rel[band] @ u_vec).mean())
            cv = float((rel[band] @ v_vec).mean())
        else:
            cu, cv = 0.0, 0.0
        orig_np = cen + u_vec * cu + v_vec * cv + axis * hv
        orig = Vector(orig_np.tolist())
        for k in range(36):
            th = (2.0 * math.pi * k) / 36.0
            rdir_np = u_vec * math.cos(th) + v_vec * math.sin(th)
            rdir = Vector(rdir_np.tolist())
            cur = orig.copy()
            hits = []
            for _ in range(10):
                loc, nrm, _idx, _dist = bvh.ray_cast(cur, rdir)
                if loc is None:
                    break
                hits.append(float(nrm.dot(rdir)))
                cur = loc + rdir * 0.0002
            if hits:
                total_rays += 1
                if any(s < -0.25 for s in hits) and any(s > 0.25 for s in hits):
                    opp_hits += 1
    bm.free()
    ratio = float(opp_hits) / float(max(1, total_rays))
    min_rays = 36 if frame["cov_deg"] < 300.0 else 48
    return (total_rays >= min_rays and ratio >= 0.12, ratio, "TUBULAR", frame)


def _extract_single_layer_pleated_midsurface(
    s_pos: List[Vector],
    s_tris: List[Tuple[int, int, int]],
    mode: str = "TUBULAR",
    frame: Optional[dict] = None,
    nu: int = 128,
    nv: int = 24,
) -> Tuple[List[Vector], List[Tuple[int, int, int]]]:
    """Extract a clean, manifold, single-valued pleated mid-surface from deep overlapping Z-fold pleats.

    Works in the shell's own orientation-invariant normal-tensor frame:
    - TUBULAR: radial BVH multi-hit raycasting from the per-height spine (supports upright, tilted, Y-up, & open-slit).
    - PLANAR: parallel BVH multi-hit raycasting along the sheet thickness normal (supports pleated curtains/panels).
    """
    if frame is None or "axis" not in frame:
        frame = _compute_shell_principal_frame(s_pos, s_tris)

    bm = bmesh.new()
    bverts = [bm.verts.new(p) for p in s_pos]
    for a, b, c in s_tris:
        try:
            bm.faces.new((bverts[a], bverts[b], bverts[c]))
        except ValueError:
            pass
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bvh = BVHTree.FromBMesh(bm)

    pts = np.array([[p.x, p.y, p.z] for p in s_pos], dtype=np.float64)
    cen = frame["cen"]
    axis = frame["axis"]
    u_vec = frame["u_vec"]
    v_vec = frame["v_vec"]
    rel = pts - cen

    if mode == "PLANAR":
        pu = rel @ u_vec
        pv = rel @ v_vec
        pw = rel @ axis
        u0, u1 = float(pu.min()), float(pu.max())
        v0, v1 = float(pv.min()), float(pv.max())
        u_span = max(1e-4, u1 - u0)
        v_span = max(1e-4, v1 - v0)
        w_start = float(pw.min()) - 0.06

        p_nu = max(32, min(96, int(round(64 * max(0.5, min(1.5, u_span / max(1e-4, v_span)))))))
        p_nv = max(12, min(48, int(round(24 * max(0.5, min(1.5, v_span / max(1e-4, u_span)))))))
        w_grid = np.zeros((p_nv, p_nu), dtype=np.float64)
        valid = np.zeros((p_nv, p_nu), dtype=bool)
        rdir = Vector(axis.tolist())

        for iv in range(p_nv):
            vf = float(iv) / float(p_nv - 1)
            vf_ray = 0.01 + 0.98 * vf
            vv = v0 + vf_ray * v_span
            for iu in range(p_nu):
                uf = float(iu) / float(p_nu - 1)
                uf_ray = 0.01 + 0.98 * uf
                uu = u0 + uf_ray * u_span
                orig_np = cen + u_vec * uu + v_vec * vv + axis * w_start
                orig = Vector(orig_np.tolist())
                hits: List[float] = []
                cur = orig.copy()
                for _ in range(12):
                    loc, _nrm, _idx, _dist = bvh.ray_cast(cur, rdir)
                    if loc is None:
                        break
                    hits.append(w_start + (loc - orig).length)
                    cur = loc + rdir * 0.0002
                if hits:
                    w_grid[iv, iu] = 0.50 * (min(hits) + max(hits))
                    valid[iv, iu] = True
        bm.free()

        # Fill isolated missed rays from immediate neighbors
        for _ in range(2):
            wf = w_grid.copy()
            vf_m = valid.copy()
            for iv in range(p_nv):
                for iu in range(p_nu):
                    if valid[iv, iu]:
                        continue
                    vals = []
                    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ni, nj = iv + di, iu + dj
                        if 0 <= ni < p_nv and 0 <= nj < p_nu and valid[ni, nj]:
                            vals.append(w_grid[ni, nj])
                    if len(vals) >= 2:
                        wf[iv, iu] = sum(vals) / float(len(vals))
                        vf_m[iv, iu] = True
            w_grid = wf
            valid = vf_m

        # 1 gentle smoothing pass converts abrupt 180-deg steps into crisp V-pleats
        w_s = w_grid.copy()
        for iv in range(p_nv):
            for iu in range(p_nu):
                if not valid[iv, iu]:
                    continue
                acc = 0.65 * w_grid[iv, iu]
                wt = 0.65
                if iu > 0 and valid[iv, iu - 1]:
                    acc += 0.175 * w_grid[iv, iu - 1]
                    wt += 0.175
                if iu + 1 < p_nu and valid[iv, iu + 1]:
                    acc += 0.175 * w_grid[iv, iu + 1]
                    wt += 0.175
                w_s[iv, iu] = acc / wt
        w_grid = w_s

        idx_map = np.full((p_nv, p_nu), -1, dtype=np.int32)
        out_pos: List[Vector] = []
        for iv in range(p_nv):
            vf = float(iv) / float(p_nv - 1)
            vv = v0 + vf * v_span
            for iu in range(p_nu):
                if not valid[iv, iu]:
                    continue
                uf = float(iu) / float(p_nu - 1)
                uu = u0 + uf * u_span
                p3 = cen + u_vec * uu + v_vec * vv + axis * w_grid[iv, iu]
                idx_map[iv, iu] = len(out_pos)
                out_pos.append(Vector(p3.tolist()))

        out_tris: List[Tuple[int, int, int]] = []
        for iv in range(p_nv - 1):
            for iu in range(p_nu - 1):
                a = int(idx_map[iv, iu])
                b = int(idx_map[iv, iu + 1])
                c = int(idx_map[iv + 1, iu])
                d = int(idx_map[iv + 1, iu + 1])
                if a >= 0 and b >= 0 and c >= 0 and d >= 0:
                    if (iv + iu) % 2 == 0:
                        out_tris.append((a, b, d))
                        out_tris.append((a, d, c))
                    else:
                        out_tris.append((a, b, c))
                        out_tris.append((b, d, c))
        return (out_pos, out_tris) if (len(out_pos) >= 32 and len(out_tris) >= 32) else (s_pos, s_tris)

    # --- TUBULAR mode in orthonormal shell frame (u_vec, v_vec, axis) ---
    pu = rel @ u_vec
    pv = rel @ v_vec
    ph = rel @ axis
    h_min_g = float(ph.min())
    h_max_g = float(ph.max())
    h_span = max(1e-4, h_max_g - h_min_g)

    n_sl = 8
    sl_cu = np.zeros(n_sl, dtype=np.float64)
    sl_cv = np.zeros(n_sl, dtype=np.float64)
    for si in range(n_sl):
        hs0 = h_min_g + (si / float(n_sl)) * h_span
        hs1 = h_min_g + ((si + 1) / float(n_sl)) * h_span
        mask = (ph >= hs0 - 0.05 * h_span) & (ph <= hs1 + 0.05 * h_span)
        if np.any(mask):
            sl_cu[si] = float(pu[mask].mean())
            sl_cv[si] = float(pv[mask].mean())
        else:
            sl_cu[si] = float(pu.mean())
            sl_cv[si] = float(pv.mean())

    def _center_at_h(hv: float) -> Tuple[float, float]:
        t = clamp((hv - h_min_g) / h_span, 0.0, 1.0) * (n_sl - 1)
        i0 = int(math.floor(t))
        i1 = min(n_sl - 1, i0 + 1)
        f = t - i0
        return (
            float(sl_cu[i0] * (1.0 - f) + sl_cu[i1] * f),
            float(sl_cv[i0] * (1.0 - f) + sl_cv[i1] * f),
        )

    dth = (2.0 * math.pi) / float(nu)
    cu_m = float(pu.mean())
    cv_m = float(pv.mean())
    pts_ang = np.arctan2(pv - cv_m, pu - cu_m)

    h_top = np.zeros(nu, dtype=np.float64)
    h_bot = np.zeros(nu, dtype=np.float64)
    col_has_pts = np.zeros(nu, dtype=bool)
    for iu in range(nu):
        th = -math.pi + (iu + 0.5) * dth
        ad = np.abs(np.arctan2(np.sin(pts_ang - th), np.cos(pts_ang - th)))
        cm = ad <= dth * 1.15
        if np.any(cm):
            h_top[iu] = float(ph[cm].max())
            h_bot[iu] = float(ph[cm].min())
            col_has_pts[iu] = True
        else:
            h_top[iu] = h_max_g
            h_bot[iu] = h_min_g

    # Smooth h_top/h_bot ONLY across populated neighbor columns (preserves open front slits cleanly!)
    ht_s = h_top.copy()
    hb_s = h_bot.copy()
    for i in range(nu):
        if not col_has_pts[i]:
            continue
        il = (i - 1) % nu
        ir = (i + 1) % nu
        wt = 0.50
        at = 0.50 * h_top[i]
        ab = 0.50 * h_bot[i]
        if col_has_pts[il]:
            at += 0.25 * h_top[il]
            ab += 0.25 * h_bot[il]
            wt += 0.25
        if col_has_pts[ir]:
            at += 0.25 * h_top[ir]
            ab += 0.25 * h_bot[ir]
            wt += 0.25
        ht_s[i] = at / wt
        hb_s[i] = ab / wt
    h_top = ht_s
    h_bot = hb_s

    r_grid = np.zeros((nv, nu), dtype=np.float64)
    valid = np.zeros((nv, nu), dtype=bool)
    h_grid = np.zeros((nv, nu), dtype=np.float64)

    for iv in range(nv):
        vf = float(iv) / float(nv - 1)
        vf_ray = 0.015 + 0.97 * vf
        for iu in range(nu):
            th = -math.pi + (iu + 0.5) * dth
            hv = h_top[iu] * (1.0 - vf) + h_bot[iu] * vf
            hv_ray = h_top[iu] * (1.0 - vf_ray) + h_bot[iu] * vf_ray
            h_grid[iv, iu] = hv
            if not col_has_pts[iu]:
                continue
            cu, cv = _center_at_h(hv_ray)
            orig_np = cen + u_vec * cu + v_vec * cv + axis * hv_ray
            rdir_np = u_vec * math.cos(th) + v_vec * math.sin(th)
            orig = Vector(orig_np.tolist())
            rdir = Vector(rdir_np.tolist())
            hits: List[float] = []
            cur = orig.copy()
            for _ in range(12):
                loc, _nrm, _idx, _dist = bvh.ray_cast(cur, rdir)
                if loc is None:
                    break
                hits.append((loc - orig).length)
                cur = loc + rdir * 0.0002
            if hits:
                # Exact symmetric mid-surface between inner & outer pleat walls
                r_grid[iv, iu] = 0.50 * (max(hits) + min(hits))
                valid[iv, iu] = True
    bm.free()

    # Fill isolated missed rays inside populated columns from valid neighbors
    for _pass in range(2):
        r_fill = r_grid.copy()
        v_fill = valid.copy()
        for iv in range(nv):
            for iu in range(nu):
                if valid[iv, iu] or not col_has_pts[iu]:
                    continue
                vals = []
                for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ni = max(0, min(nv - 1, iv + di))
                    nj = (iu + dj) % nu
                    if valid[ni, nj]:
                        vals.append(r_grid[ni, nj])
                if vals:
                    r_fill[iv, iu] = sum(vals) / float(len(vals))
                    v_fill[iv, iu] = True
        r_grid = r_fill
        valid = v_fill

    # Single light smoothing pass turns abrupt 180-deg overhang cliffs into crisp non-overlapping V-pleats
    r_h = r_grid.copy()
    for iv in range(nv):
        for iu in range(nu):
            if not valid[iv, iu]:
                continue
            il = (iu - 1) % nu
            ir = (iu + 1) % nu
            w = 0.64
            acc = 0.64 * r_grid[iv, iu]
            if valid[iv, il]:
                acc += 0.18 * r_grid[iv, il]
                w += 0.18
            if valid[iv, ir]:
                acc += 0.18 * r_grid[iv, ir]
                w += 0.18
            r_h[iv, iu] = acc / w
    r_v = r_h.copy()
    for iv in range(1, nv - 1):
        for iu in range(nu):
            if not valid[iv, iu]:
                continue
            w = 0.72
            acc = 0.72 * r_h[iv, iu]
            if valid[iv - 1, iu]:
                acc += 0.14 * r_h[iv - 1, iu]
                w += 0.14
            if valid[iv + 1, iu]:
                acc += 0.14 * r_h[iv + 1, iu]
                w += 0.14
            r_v[iv, iu] = acc / w
    r_grid = r_v

    idx_map = np.full((nv, nu), -1, dtype=np.int32)
    out_pos: List[Vector] = []
    for iv in range(nv):
        for iu in range(nu):
            if not valid[iv, iu]:
                continue
            th = -math.pi + (iu + 0.5) * dth
            hv = h_grid[iv, iu]
            cu, cv = _center_at_h(hv)
            p3 = (
                cen
                + u_vec * (cu + r_grid[iv, iu] * math.cos(th))
                + v_vec * (cv + r_grid[iv, iu] * math.sin(th))
                + axis * hv
            )
            idx_map[iv, iu] = len(out_pos)
            out_pos.append(Vector(p3.tolist()))

    out_tris: List[Tuple[int, int, int]] = []
    for iv in range(nv - 1):
        for iu in range(nu):
            un = (iu + 1) % nu
            a = int(idx_map[iv, iu])
            b = int(idx_map[iv, un])
            c = int(idx_map[iv + 1, iu])
            d = int(idx_map[iv + 1, un])
            if a >= 0 and b >= 0 and c >= 0 and d >= 0:
                if (iv + iu) % 2 == 0:
                    out_tris.append((a, c, d))
                    out_tris.append((a, d, b))
                else:
                    out_tris.append((a, c, b))
                    out_tris.append((b, c, d))

    return (out_pos, out_tris) if (len(out_pos) >= 32 and len(out_tris) >= 32) else (s_pos, s_tris)


def _build_uniform_grid_proxy(
    info: dict,
    target_sim_verts: int,
    uniform_spacing: float = 0.0,
    crease_angle_deg: float = 28.0,
    crease_detect_scale: float = 1.25,
    min_chain_edges: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[Tuple[int, int], int], Dict[str, float]]:
    """Build an isotropic uniform-grid virtual simulation object with multi-scale mountain/valley crease tags."""
    w_pos: List[Vector] = info["w_pos"]
    main_shells = info["main_shells"]
    is_solid = info["is_solidified"]
    med_thick = info["med_thick"]
    is_tube = bool(info.get("is_tube_like", False))

    clean_shells: List[Tuple[int, np.ndarray, np.ndarray, bool]] = []
    total_area = 0.0
    any_midsurface = False
    for s_id, (vs, ts) in enumerate(main_shells):
        g2l = {g: i for i, g in enumerate(vs)}
        s_pos = [w_pos[g].copy() for g in vs]
        s_tris = [(g2l[a], g2l[b], g2l[c]) for (a, b, c) in ts]
        used_midsurf = False
        if is_solid:
            s_pos, s_tris = _peel_solidified_shell_bmesh(s_pos, s_tris, med_thick)
        else:
            s_pos, s_tris = _strip_narrow_border_lips(s_pos, s_tris)
            is_deep_zfold, _ratio, pleat_mode, pleat_frame = _detect_deep_overlapping_pleats(s_pos, s_tris)
            if is_deep_zfold:
                s_pos, s_tris = _extract_single_layer_pleated_midsurface(
                    s_pos, s_tris, mode=pleat_mode, frame=pleat_frame, nu=128, nv=24
                )
                used_midsurf = True
                any_midsurface = True
        if not s_pos or not s_tris:
            continue
        p_arr = np.array([[p.x, p.y, p.z] for p in s_pos], dtype=np.float32)
        t_arr = np.array(s_tris, dtype=np.int32)
        v0 = p_arr[t_arr[:, 0]]
        v1 = p_arr[t_arr[:, 1]]
        v2 = p_arr[t_arr[:, 2]]
        area_s = float(0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())
        total_area += max(1e-6, area_s)
        clean_shells.append((s_id, p_arr, t_arr, used_midsurf))

    if not clean_shells:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
            {},
            {"spacing_m": 0.0, "p90_p10": 1.0, "ar_med": 1.0},
        )

    manual_L = float(uniform_spacing) > 1e-4
    if manual_L:
        L = clamp(float(uniform_spacing), 0.008, 0.080)
    else:
        L = clamp(math.sqrt(2.0 * total_area / (math.sqrt(3.0) * float(max(64, target_sim_verts)))), 0.010, 0.065)

    def _run_pass(spacing: float):
        all_v: List[np.ndarray] = []
        all_t: List[np.ndarray] = []
        all_s: List[np.ndarray] = []
        tag_map: Dict[Tuple[int, int], int] = {}
        base_v = 0
        for s_id, p_arr, t_arr, used_midsurf in clean_shells:
            # For gently corrugated pleated mid-surfaces, lower crease threshold slightly so all pleat spines tag cleanly
            eff_crease_deg = min(crease_angle_deg, 18.0) if used_midsurf else crease_angle_deg
            eff_detect_sc = min(crease_detect_scale, 1.15) if used_midsurf else crease_detect_scale
            ov, ot, oe, otags, _ofolds, _st = remesh_cloth_surface_native(
                p_arr,
                t_arr,
                target_spacing=spacing,
                target_verts=max(128, int(target_sim_verts)),
                crease_angle_deg=eff_crease_deg,
                crease_detect_scale=eff_detect_sc,
                min_chain_edges=min_chain_edges,
                remesh_iterations=8,
            )
            if len(ov) == 0 or len(ot) == 0:
                continue
            all_v.append(ov)
            all_t.append(ot + base_v)
            all_s.append(np.full((len(ov),), s_id, dtype=np.int32))
            for idx_e in range(len(oe)):
                a = base_v + int(oe[idx_e, 0])
                b = base_v + int(oe[idx_e, 1])
                ek = (a, b) if a < b else (b, a)
                tag_map[ek] = int(otags[idx_e])
            base_v += len(ov)
        return all_v, all_t, all_s, tag_map, base_v

    def _measure_mesh_quality(
        p_arr: np.ndarray, t_arr: np.ndarray, tags: Dict[Tuple[int, int], int], fallback_l: float
    ) -> Tuple[float, float, float]:
        med_l = fallback_l
        p90_10 = 1.0
        ar = 1.0
        if len(t_arr) > 0 and len(p_arr) > 0:
            edge_pairs = np.array(list(tags.keys()), dtype=np.int32) if tags else np.zeros((0, 2), dtype=np.int32)
            if len(edge_pairs) > 0:
                elens = np.linalg.norm(p_arr[edge_pairs[:, 0]] - p_arr[edge_pairs[:, 1]], axis=1)
                p10 = float(np.percentile(elens, 10))
                p90 = float(np.percentile(elens, 90))
                med_l = float(np.median(elens))
                p90_10 = p90 / max(1e-6, p10)
            va = p_arr[t_arr[:, 0]]
            vb = p_arr[t_arr[:, 1]]
            vc = p_arr[t_arr[:, 2]]
            e0 = np.linalg.norm(vb - va, axis=1)
            e1 = np.linalg.norm(vc - vb, axis=1)
            e2 = np.linalg.norm(va - vc, axis=1)
            ar_arr = np.maximum(np.maximum(e0, e1), e2) / np.maximum(np.minimum(np.minimum(e0, e1), e2), 1e-6)
            ar = float(np.median(ar_arr))
        return med_l, p90_10, ar

    all_v, all_t, all_s, tag_map, tot_v = _run_pass(L)
    if not manual_L and tot_v > 0 and target_sim_verts >= 300:
        if tot_v > int(target_sim_verts * 1.45) or tot_v < int(target_sim_verts * 0.55):
            L_adj = clamp(L * math.sqrt(float(tot_v) / float(target_sim_verts)), 0.010, 0.065)
            if abs(L_adj - L) > 0.0015:
                v2, t2, s2, tm2, tv2 = _run_pass(L_adj)
                if tv2 > 0:
                    L = L_adj
                    all_v, all_t, all_s, tag_map, tot_v = v2, t2, s2, tm2, tv2

    pos_np = np.vstack(all_v).astype(np.float32, copy=False) if all_v else np.zeros((0, 3), dtype=np.float32)
    tri_np = np.vstack(all_t).astype(np.int32, copy=False) if all_t else np.zeros((0, 3), dtype=np.int32)
    sh_np = np.concatenate(all_s).astype(np.int32, copy=False) if all_s else np.zeros((0,), dtype=np.int32)

    med_L, p90_p10, ar_med = _measure_mesh_quality(pos_np, tri_np, tag_map, L)
    if not manual_L and p90_p10 > 2.25 and 0 < tot_v < 1500:
        L_fine = clamp(L * 0.85, 0.015, 0.050)
        vf, tf, sf, tmf, tvf = _run_pass(L_fine)
        if 0 < tvf <= 1850:
            p_f = np.vstack(vf).astype(np.float32, copy=False)
            t_f = np.vstack(tf).astype(np.int32, copy=False)
            med_f, p90_f, ar_f = _measure_mesh_quality(p_f, t_f, tmf, L_fine)
            if p90_f < p90_p10:
                L = L_fine
                pos_np = p_f
                tri_np = t_f
                sh_np = np.concatenate(sf).astype(np.int32, copy=False)
                tag_map = tmf
                med_L, p90_p10, ar_med = med_f, p90_f, ar_f

    return (
        pos_np,
        tri_np,
        sh_np,
        tag_map,
        {
            "spacing_m": med_L,
            "p90_p10": p90_p10,
            "ar_med": ar_med,
            "used_midsurface": 1.0 if any_midsurface else 0.0,
        },
    )


def _ensure_pin_vertex_group(
    mesh_obj,
    info: dict,
    arm_obj,
    group_name: str,
    top_ratio: float,
    force_regenerate: bool = False,
) -> np.ndarray:
    """Read or auto-generate pin weights [0..1] per render vertex in mesh_obj."""
    me = mesh_obj.data
    n_rv = len(me.vertices)
    vg = mesh_obj.vertex_groups.get(group_name)

    if vg is not None and not force_regenerate:
        weights = np.zeros(n_rv, dtype=np.float32)
        gi = vg.index
        has_any = False
        for vi, v in enumerate(me.vertices):
            for g in v.groups:
                if g.group == gi:
                    weights[vi] = float(g.weight)
                    if g.weight > 1e-4:
                        has_any = True
                    break
        if has_any:
            return weights

    if vg is None:
        vg = mesh_obj.vertex_groups.new(name=group_name)

    core_w = np.zeros(n_rv, dtype=np.float32)
    if arm_obj is not None:
        vg_names = {g.index: g.name for g in mesh_obj.vertex_groups}
        core_idxs = {idx for idx, nm in vg_names.items() if _is_core_anchor_bone_name(nm)}
        if core_idxs:
            for vi, v in enumerate(me.vertices):
                s = 0.0
                for g in v.groups:
                    if g.group in core_idxs:
                        s += float(g.weight)
                core_w[vi] = min(1.0, s)

    core_pinned_count = int((core_w >= 0.5).sum())
    use_core = (0.04 * n_rv) <= core_pinned_count <= (0.35 * n_rv)

    raw_coords = info["raw_coords"]
    raw_to_w = info["raw_to_w"]
    w_to_shell: Dict[int, int] = {}
    shell_z_bounds: Dict[int, Tuple[float, float]] = {}
    for s_id, (vs, _ts) in enumerate(info["main_shells"]):
        zs = [info["w_pos"][w].z for w in vs]
        shell_z_bounds[s_id] = (min(zs), max(zs))
        for w in vs:
            w_to_shell[w] = s_id

    weights = np.zeros(n_rv, dtype=np.float32)
    ratio = clamp(float(top_ratio), 0.02, 0.5)
    for vi in range(n_rv):
        wi = raw_to_w[vi]
        sid = w_to_shell.get(wi, -1)
        if sid < 0:
            weights[vi] = 1.0
            continue
        z0, z1 = shell_z_bounds[sid]
        z_span = max(1e-4, z1 - z0)
        z_thresh = z1 - ratio * z_span
        zv = float(raw_coords[vi, 2])
        top_w = 1.0 if zv >= z_thresh else 0.0
        weights[vi] = max(top_w, float(core_w[vi])) if use_core else top_w

    for vi in range(n_rv):
        wval = float(weights[vi])
        if wval > 1e-4:
            vg.add([vi], wval, "REPLACE")
        else:
            try:
                vg.remove([vi])
            except RuntimeError:
                pass

    return weights


def _detect_anchor_bone(mesh_obj, arm_obj) -> str:
    """Find best kinematic anchor bone (pelvis/hips/spine/chest) for COLLIDER_DRIVEN mode."""
    if arm_obj is None:
        return ""
    bones = arm_obj.data.bones
    vg_names = {g.index: g.name for g in mesh_obj.vertex_groups}
    core_totals: Dict[str, float] = {}
    for v in mesh_obj.data.vertices:
        for g in v.groups:
            bname = vg_names.get(g.group)
            if bname and bname in bones and _is_core_anchor_bone_name(bname):
                core_totals[bname] = core_totals.get(bname, 0.0) + float(g.weight)
    if core_totals:
        return max(core_totals.items(), key=lambda kv: kv[1])[0]

    for kw in ("pelvis", "hips", "hip", "waist", "spine", "腰", "下半身", "torso"):
        for b in bones:
            if kw in b.name.lower() and not _is_leg_bone_name(b.name):
                return b.name
    for b in bones:
        if b.parent is None:
            return b.name
    return bones[0].name if len(bones) > 0 else ""


def build_cloth_proxy(
    mesh_obj,
    cloth_cfg,
    arm_obj=None,
    force_repin: bool = False,
) -> ClothProxyData:
    """Analyze mesh_obj, classify folded creases vs flat panels, build simulation proxy, LRA tethers, and binding."""
    weld_ovr = float(getattr(cloth_cfg, "weld_distance", 0.0))
    info = _weld_and_clean_mesh(mesh_obj, weld_eps_override=weld_ovr)
    report = analyze_cloth_topology(mesh_obj, weld_eps_override=weld_ovr)

    req_mode = getattr(cloth_cfg, "proxy_mode", "AUTO")
    eff_mode = report.recommended_mode if req_mode == "AUTO" else req_mode

    nu = int(getattr(cloth_cfg, "envelope_rings_u", 28))
    nv = int(getattr(cloth_cfg, "envelope_rings_v", 10))
    target_v = int(getattr(cloth_cfg, "target_sim_verts", 900))
    crease_deg = clamp(float(getattr(cloth_cfg, "crease_angle_deg", 28.0)), 5.0, 90.0)
    crease_rad = math.radians(crease_deg)
    subdiv_long = bool(getattr(cloth_cfg, "subdivide_long_edges", True))
    max_edge_len = clamp(float(getattr(cloth_cfg, "max_sim_edge_length", 0.042)), 0.015, 0.15)
    uniform_sp = float(getattr(cloth_cfg, "uniform_spacing", 0.0))
    detect_scale = clamp(float(getattr(cloth_cfg, "crease_detect_scale", 1.25)), 0.5, 3.0)
    min_chain_edges = int(clamp(int(getattr(cloth_cfg, "crease_min_chain_edges", 3)), 1, 12))

    if eff_mode == "UNIFORM_GRID" and not has_cloth_remesh_api():
        eff_mode = "CREASE_AWARE_MESH"
    if eff_mode == "PLEATED_ENVELOPE" and not info["is_tube_like"]:
        eff_mode = "UNIFORM_GRID" if has_cloth_remesh_api() else "CREASE_AWARE_MESH"

    edge_tag_map: Optional[Dict[Tuple[int, int], int]] = None
    uniform_metrics: Dict[str, float] = {"spacing_m": 0.0, "p90_p10": 1.0, "ar_med": 1.0}
    ring_2hop: List[Tuple[int, int]] = []

    if eff_mode == "UNIFORM_GRID":
        p_pos, p_tris, p_shell, edge_tag_map, uniform_metrics = _build_uniform_grid_proxy(
            info,
            target_sim_verts=target_v,
            uniform_spacing=uniform_sp,
            crease_angle_deg=crease_deg,
            crease_detect_scale=detect_scale,
            min_chain_edges=min_chain_edges,
        )
    elif eff_mode == "PLEATED_ENVELOPE":
        p_pos, p_tris, p_shell, ring_2hop = _build_pleated_envelope_proxy(info, nu=nu, nv=nv)
    elif eff_mode == "DIRECT_WELDED":
        p_pos, p_tris, p_shell, _ring_2hop = _build_surface_proxy(
            info, target_sim_verts=target_v, crease_angle_rad=crease_rad, subdivide_long=False, direct_mode=True
        )
    elif eff_mode == "SURFACE_PROXY":
        p_pos, p_tris, p_shell, _ring_2hop = _build_surface_proxy(
            info, target_sim_verts=target_v, crease_angle_rad=crease_rad, subdivide_long=False, direct_mode=False
        )
    else:
        eff_mode = "CREASE_AWARE_MESH"
        p_pos, p_tris, p_shell, _ring_2hop = _build_surface_proxy(
            info,
            target_sim_verts=target_v,
            crease_angle_rad=crease_rad,
            subdivide_long=subdiv_long,
            max_edge_len=max_edge_len,
            direct_mode=False,
        )

    n_p = len(p_pos)
    n_t = len(p_tris)
    if n_p == 0 or n_t == 0:
        raise ValueError(f"Failed to build valid cloth proxy for '{mesh_obj.name}'")

    # Compute smooth rest normals & triangle-area masses at proxy vertices
    p_nrm = np.zeros((n_p, 3), dtype=np.float32)
    p_area = np.zeros(n_p, dtype=np.float64)
    for a, b, c in p_tris:
        va, vb, vc = p_pos[a], p_pos[b], p_pos[c]
        cr = np.cross(vb - va, vc - va)
        area3 = float(np.linalg.norm(cr)) * (0.5 / 3.0)
        p_nrm[a] += cr
        p_nrm[b] += cr
        p_nrm[c] += cr
        p_area[a] += area3
        p_area[b] += area3
        p_area[c] += area3
    norms = np.maximum(np.linalg.norm(p_nrm, axis=1, keepdims=True), 1e-8)
    p_nrm /= norms

    # Ensure / read Pin vertex group and transfer pin weights to proxy vertices
    pin_vg_name = (getattr(cloth_cfg, "pin_vertex_group", "") or "XPBD_Cloth_Pin").strip() or "XPBD_Cloth_Pin"
    top_ratio = float(getattr(cloth_cfg, "auto_pin_top_ratio", 0.12))
    render_pin_w = _ensure_pin_vertex_group(
        mesh_obj, info, arm_obj, pin_vg_name, top_ratio, force_regenerate=force_repin
    )

    raw_coords = info["raw_coords"]
    n_rv = len(raw_coords)
    kd_render = KDTree(n_rv)
    for i in range(n_rv):
        kd_render.insert(Vector(raw_coords[i]), i)
    kd_render.balance()

    p_pin_w = np.zeros(n_p, dtype=np.float32)
    for pi in range(n_p):
        pv = Vector(p_pos[pi])
        hits = kd_render.find_n(pv, 4)
        w_sum = 0.0
        val_sum = 0.0
        for (_co, r_idx, dist) in hits:
            wt = 1.0 / (dist + 0.005)
            w_sum += wt
            val_sum += wt * float(render_pin_w[r_idx])
        p_pin_w[pi] = val_sum / max(1e-8, w_sum)

    unique_shells = sorted(set(int(s) for s in p_shell))
    for s_id in unique_shells:
        idxs = [i for i in range(n_p) if int(p_shell[i]) == s_id]
        pinned_in_shell = [i for i in idxs if p_pin_w[i] >= 0.5]
        if len(pinned_in_shell) < 3:
            idxs_sorted = sorted(idxs, key=lambda i: -float(p_pos[i, 2]))
            z_top = float(p_pos[idxs_sorted[0], 2])
            z_bot = float(p_pos[idxs_sorted[-1], 2])
            z_cut = z_top - max(0.015, 0.10 * max(1e-4, z_top - z_bot))
            for idx in idxs_sorted:
                if float(p_pos[idx, 2]) >= z_cut or len(pinned_in_shell) < 4:
                    p_pin_w[idx] = 1.0
                    pinned_in_shell.append(idx)

    # Area-weighted inverse mass (mean free particle mass = 1.0, clamped safely to avoid sliver kicks)
    free_mask = p_pin_w < 0.5
    mean_a = float(p_area[free_mask].mean()) if np.any(free_mask) else 1.0
    mean_a = max(1e-8, mean_a)
    p_mass = np.clip(p_area / mean_a, 0.45, 2.5)
    p_inv_mass = np.where(free_mask, 1.0 / p_mass, 0.0).astype(np.float32)
    pin_indices = [i for i in range(n_p) if p_inv_mass[i] <= 0.0]

    # Collect edge -> adjacent triangles for explicit Crease vs Flat-Panel classification
    edge_tris: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
    for a, b, c in p_tris:
        for e0, e1, opp in ((a, b, c), (b, c, a), (c, a, b)):
            ek = (e0, e1) if e0 < e1 else (e1, e0)
            edge_tris.setdefault(ek, []).append((e0, e1, opp))

    crease_edges_l: List[Tuple[int, int]] = []
    mountain_edges_l: List[Tuple[int, int]] = []
    valley_edges_l: List[Tuple[int, int]] = []
    panel_edges_l: List[Tuple[int, int]] = []
    crease_vert_set: Set[int] = set()
    structural_set: Set[Tuple[int, int]] = set(edge_tris.keys())

    bend_stiff = clamp(float(getattr(cloth_cfg, "bend_stiffness", 0.12)), 0.0, 1.0)
    pleat_ret = clamp(float(getattr(cloth_cfg, "pleat_retention", 0.82)), 0.0, 1.0)
    panel_bend_c = stiffness_to_compliance(max(0.02, bend_stiff)) * 0.25 if bend_stiff > 0.005 else 10.0
    crease_bend_c = stiffness_to_compliance(max(0.05, pleat_ret * 0.85)) * 0.08 if pleat_ret > 0.01 else panel_bend_c

    bend_quads_l: List[Tuple[int, int, int, int]] = []
    bend_angles_l: List[float] = []
    bend_comp_l: List[float] = []
    bend_is_crease_l: List[bool] = []

    hinge_pairs_l: List[Tuple[int, int]] = []
    hinge_rest_l: List[float] = []
    hinge_st_comp_l: List[float] = []
    hinge_cmp_comp_l: List[float] = []
    hinge_st_comp = 10.0
    hinge_cmp_comp = stiffness_to_compliance(max(0.05, pleat_ret * 0.55)) * 0.12 if pleat_ret > 0.01 else 15.0

    for ek, faces in edge_tris.items():
        if len(faces) != 2:
            panel_edges_l.append(ek)
            continue
        e0, e1, opp0 = faces[0]
        f1_a, _f1_b, opp1 = faces[1]
        if f1_a == e0:
            panel_edges_l.append(ek)
            continue

        x0 = Vector(p_pos[e0])
        x1 = Vector(p_pos[e1])
        x2 = Vector(p_pos[opp0])
        x3 = Vector(p_pos[opp1])
        ev = x1 - x0
        elen = ev.length
        c1 = ev.cross(x2 - x0)
        c2 = (x3 - x0).cross(ev)
        if elen > 1e-6 and c1.length > 1e-8 and c2.length > 1e-8:
            n1 = c1.normalized()
            n2 = c2.normalized()
            eh = ev / elen
            rest_ang = math.atan2(eh.dot(n1.cross(n2)), clamp(n1.dot(n2), -1.0, 1.0))
        else:
            rest_ang = 0.0

        if edge_tag_map is not None:
            e_tag = edge_tag_map.get(ek, 0)
            is_crease = e_tag != 0
        else:
            e_tag = 1 if rest_ang >= 0.0 else -1
            is_crease = (abs(rest_ang) >= crease_rad) and (eff_mode != "PLEATED_ENVELOPE")

        if is_crease:
            crease_edges_l.append(ek)
            if e_tag > 0:
                mountain_edges_l.append(ek)
            else:
                valley_edges_l.append(ek)
            crease_vert_set.add(ek[0])
            crease_vert_set.add(ek[1])
            bend_quads_l.append((e0, e1, opp0, opp1))
            bend_angles_l.append(rest_ang)
            bend_comp_l.append(crease_bend_c)
            bend_is_crease_l.append(True)

            # Singularity-free cross-crease hinge spring across (opp0, opp1) holds fold angle crisply
            hk = (opp0, opp1) if opp0 < opp1 else (opp1, opp0)
            if opp0 != opp1 and hk not in structural_set:
                hlen = float((x2 - x3).length)
                if hlen > 1e-4:
                    structural_set.add(hk)
                    hinge_pairs_l.append((opp0, opp1))
                    hinge_rest_l.append(hlen)
                    hinge_st_comp_l.append(hinge_st_comp)
                    hinge_cmp_comp_l.append(hinge_cmp_comp)
        else:
            panel_edges_l.append(ek)
            bend_quads_l.append((e0, e1, opp0, opp1))
            bend_angles_l.append(rest_ang)
            bend_comp_l.append(panel_bend_c)
            bend_is_crease_l.append(False)

    # Structural woven stretch constraints (near-inextensible along warp/weft, gentle anti-collapse compression)
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n_p)]
    stretch_pairs_l: List[Tuple[int, int]] = []
    stretch_rest_l: List[float] = []
    stretch_comp_l: List[float] = []
    compress_comp_l: List[float] = []
    stretch_kind_l: List[int] = []  # 0=panel, 1=crease, 2=hinge, 3=ring_2hop

    st_stiff = clamp(float(getattr(cloth_cfg, "stretch_stiffness", 0.99)), 0.05, 1.0)
    st_comp = stiffness_to_compliance(st_stiff) * 0.002
    panel_comp_c = max(0.0005, st_comp * 150.0)
    crease_comp_c = max(1e-5, st_comp * 60.0)

    for (ea, eb) in sorted(edge_tris.keys()):
        dist = float(np.linalg.norm(p_pos[ea] - p_pos[eb]))
        if dist < 1e-5:
            continue
        adj[ea].append((eb, dist))
        adj[eb].append((ea, dist))
        stretch_pairs_l.append((ea, eb))
        stretch_rest_l.append(dist)
        stretch_comp_l.append(st_comp)
        if ea in crease_vert_set or eb in crease_vert_set:
            compress_comp_l.append(crease_comp_c)
            stretch_kind_l.append(1)
        else:
            # Gentle finite compression support prevents 0mm triangle collapse & snap-through popping while buckling softly
            compress_comp_l.append(panel_comp_c)
            stretch_kind_l.append(0)

    # Append cross-crease hinge springs
    for (ha, hb), hl, hsc, hcc in zip(hinge_pairs_l, hinge_rest_l, hinge_st_comp_l, hinge_cmp_comp_l):
        stretch_pairs_l.append((ha, hb))
        stretch_rest_l.append(hl)
        stretch_comp_l.append(hsc)
        compress_comp_l.append(hcc)
        stretch_kind_l.append(2)

    # Optional 2-hop circumferential pleat rings for explicit PLEATED_ENVELOPE fallback
    if ring_2hop:
        ring_comp = stiffness_to_compliance(pleat_ret * 0.45) if pleat_ret > 0.01 else 10.0
        for ea, eb in ring_2hop:
            dist = float(np.linalg.norm(p_pos[ea] - p_pos[eb]))
            if dist > 1e-5:
                stretch_pairs_l.append((ea, eb))
                stretch_rest_l.append(dist)
                stretch_comp_l.append(ring_comp)
                compress_comp_l.append(ring_comp * 1.5)
                stretch_kind_l.append(3)

    # Multi-source Dijkstra geodesic distance from pinned particles for LRA tethers
    geo_dist = [1e9] * n_p
    nearest_pin = [-1] * n_p
    pq: List[Tuple[float, int, int]] = []
    for pi in pin_indices:
        geo_dist[pi] = 0.0
        nearest_pin[pi] = pi
        heapq.heappush(pq, (0.0, pi, pi))
    while pq:
        d_cur, u, src = heapq.heappop(pq)
        if d_cur > geo_dist[u] + 1e-7:
            continue
        for v, elen in adj[u]:
            nd = d_cur + elen
            if nd < geo_dist[v]:
                geo_dist[v] = nd
                nearest_pin[v] = src
                heapq.heappush(pq, (nd, v, src))

    max_geo_by_shell: Dict[int, float] = {}
    for i in range(n_p):
        if geo_dist[i] < 1e8:
            sid = int(p_shell[i])
            max_geo_by_shell[sid] = max(max_geo_by_shell.get(sid, 1e-4), geo_dist[i])

    tether_max_stretch = clamp(float(getattr(cloth_cfg, "tether_max_stretch", 1.06)), 1.0, 1.5)
    tether_pairs_l: List[Tuple[int, int]] = []
    tether_base_dists_l: List[float] = []
    tether_dists_l: List[float] = []
    tether_comp_l: List[float] = []

    shape_ret = clamp(float(getattr(cloth_cfg, "shape_retention", 0.04)), 0.0, 1.0)
    bs_dist_max = max(0.0, float(getattr(cloth_cfg, "backstop_distance", 0.55)))
    bs_inward_ratio = clamp(float(getattr(cloth_cfg, "backstop_inward_ratio", 0.25)), 0.05, 1.0)

    p_ret_comp = np.full(n_p, -1.0, dtype=np.float32)
    p_bs_dist = np.full(n_p, -1.0, dtype=np.float32)
    p_bs_inward = np.full(n_p, -1.0, dtype=np.float32)
    p_depth_t = np.zeros(n_p, dtype=np.float32)

    for i in range(n_p):
        if p_inv_mass[i] <= 0.0:
            continue
        sid = int(p_shell[i])
        mg = max(1e-4, max_geo_by_shell.get(sid, 0.2))
        gd = geo_dist[i] if geo_dist[i] < 1e8 else mg
        depth_t = clamp(gd / mg, 0.0, 1.0)
        p_depth_t[i] = depth_t

        anc = nearest_pin[i]
        if anc >= 0 and anc != i and gd > 1e-4:
            eucl = float(np.linalg.norm(p_pos[i] - p_pos[anc]))
            base_d = max(gd, eucl)
            tether_pairs_l.append((anc, i))
            tether_base_dists_l.append(base_d)
            tether_dists_l.append(base_d * tether_max_stretch)
            tether_comp_l.append(0.0001)

        if shape_ret > 0.005:
            eff_st = shape_ret * (0.15 + 0.85 * ((1.0 - depth_t) ** 1.5))
            p_ret_comp[i] = stiffness_to_compliance(eff_st) * 0.8

        if bs_dist_max > 1e-4:
            d_bs = bs_dist_max * max(0.10, depth_t)
            p_bs_dist[i] = d_bs
            p_bs_inward[i] = d_bs * bs_inward_ratio

    # Build render-vertex to proxy-triangle local-frame binding
    w_to_shell: Dict[int, int] = {}
    for s_id, (vs, _ts) in enumerate(info["main_shells"]):
        for w in vs:
            w_to_shell[w] = s_id

    tri_shell = [int(p_shell[a]) for (a, b, c) in p_tris]
    tri_cens = [Vector(((p_pos[a] + p_pos[b] + p_pos[c]) * (1.0 / 3.0)).tolist()) for (a, b, c) in p_tris]
    p_vecs = [Vector(p_pos[i].tolist()) for i in range(n_p)]

    global_tri_kd = KDTree(n_t)
    shell_tri_indices: Dict[int, List[int]] = {}
    for ti, cen in enumerate(tri_cens):
        global_tri_kd.insert(cen, ti)
        shell_tri_indices.setdefault(tri_shell[ti], []).append(ti)
    global_tri_kd.balance()

    shell_tri_kds: Dict[int, Tuple[KDTree, List[int]]] = {}
    for s_id, t_idxs in shell_tri_indices.items():
        skd = KDTree(len(t_idxs))
        for local_ti, global_ti in enumerate(t_idxs):
            skd.insert(tri_cens[global_ti], local_ti)
        skd.balance()
        shell_tri_kds[s_id] = (skd, t_idxs)

    bind_arr = (XpbdClothBindRecord * n_rv)()
    blend_weights = np.ones(n_rv, dtype=np.float32)

    mask_vg_name = (getattr(cloth_cfg, "cloth_mask_group", "") or "").strip()
    mask_vg_idx = mesh_obj.vertex_groups[mask_vg_name].index if (mask_vg_name and mask_vg_name in mesh_obj.vertex_groups) else -1
    if mask_vg_idx >= 0:
        for vi, v in enumerate(mesh_obj.data.vertices):
            bw = 0.0
            for g in v.groups:
                if g.group == mask_vg_idx:
                    bw = clamp(float(g.weight), 0.0, 1.0)
                    break
            blend_weights[vi] = bw

    raw_to_w = info["raw_to_w"]
    w_pos = info["w_pos"]
    w_fn = info["w_fn"]

    tri_v0 = p_pos[p_tris[:, 0]]
    tri_v1 = p_pos[p_tris[:, 1]]
    tri_v2 = p_pos[p_tris[:, 2]]
    tri_cr = np.cross(tri_v1 - tri_v0, tri_v2 - tri_v0)
    tri_cr /= np.maximum(np.linalg.norm(tri_cr, axis=1, keepdims=True), 1e-8)
    tri_nrm_vecs = [Vector(tri_cr[ti].tolist()) for ti in range(n_t)]
    used_midsurf_proxy = bool(uniform_metrics.get("used_midsurface", 0.0) > 0.5)
    allow_backface_bind = bool(info["is_solidified"]) or (int(info.get("dup_removed", 0)) > 0) or used_midsurf_proxy
    normal_w2 = (0.004 * 0.004) if allow_backface_bind else (0.008 * 0.008)
    welded_bind_cache: Dict[int, Tuple[int, int, int, float, float, float, Vector]] = {}
    signed_offs = np.zeros(n_rv, dtype=np.float32) if used_midsurf_proxy else None
    p_nrm_vecs = [Vector(p_nrm[i].tolist()) for i in range(n_p)] if used_midsurf_proxy else None

    for vi in range(n_rv):
        rv = Vector(raw_coords[vi].tolist())
        wi = raw_to_w[vi]
        cached = welded_bind_cache.get(wi)
        if cached is None:
            rv_w = w_pos[wi]
            rn = w_fn[wi].copy()
            if rn.length_squared > 1e-10:
                rn.normalize()
            sid = w_to_shell.get(wi, -1)
            if sid in shell_tri_kds:
                skd, t_idxs = shell_tri_kds[sid]
                cand_tris = [t_idxs[hit[1]] for hit in skd.find_n(rv_w, min(16, len(t_idxs)))]
            else:
                cand_tris = [hit[1] for hit in global_tri_kd.find_n(rv_w, min(16, n_t))]

            best_score2 = 1e30
            cached = (0, 0, 0, 1.0, 0.0, 0.0, p_vecs[0])
            for ti in cand_tris:
                ia, ib, ic = int(p_tris[ti, 0]), int(p_tris[ti, 1]), int(p_tris[ti, 2])
                cpt, u, v, w = _closest_point_on_triangle(rv_w, p_vecs[ia], p_vecs[ib], p_vecs[ic])
                d2 = (rv_w - cpt).length_squared
                dot_n = float(rn.dot(tri_nrm_vecs[ti])) if rn.length_squared > 0.5 else 1.0
                s_dot = abs(dot_n) if allow_backface_bind else max(0.0, dot_n)
                score2 = d2 + normal_w2 * ((1.0 - s_dot) ** 2)
                if score2 < best_score2:
                    best_score2 = score2
                    cached = (ia, ib, ic, u, v, w, cpt)
            welded_bind_cache[wi] = cached

        ia, ib, ic, u, v, w, cpt = cached
        off = rv - cpt
        if signed_offs is not None and p_nrm_vecs is not None:
            na = p_nrm_vecs[ia] * u + p_nrm_vecs[ib] * v + p_nrm_vecs[ic] * w
            if na.length_squared > 1e-12:
                na.normalize()
                signed_offs[vi] = float(off.dot(na))
        rec = bind_arr[vi]
        rec.v0 = ia
        rec.v1 = ib
        rec.v2 = ic
        rec.bary_u = float(u)
        rec.bary_v = float(v)
        rec.bary_w = float(w)
        rec.rest_offset[:] = (float(off.x), float(off.y), float(off.z))
        rec.blend_weight = float(blend_weights[vi])

    inward_pad = (
        clamp(float(-np.percentile(signed_offs, 2)), 0.0, 0.012)
        if (signed_offs is not None and len(signed_offs) > 0)
        else 0.0
    )

    anchor_bone = (getattr(cloth_cfg, "anchor_bone", "") or "").strip()
    if arm_obj is not None and (not anchor_bone or anchor_bone not in arm_obj.data.bones):
        anchor_bone = _detect_anchor_bone(mesh_obj, arm_obj)

    proxy_bone_weights: List[List[Tuple[str, float]]] = [[] for _ in range(n_p)]
    proxy_core_weights: List[List[Tuple[str, float]]] = [[] for _ in range(n_p)]
    if arm_obj is not None and len(mesh_obj.vertex_groups) > 0:
        bones_set = set(arm_obj.data.bones.keys())
        vg_names = {g.index: g.name for g in mesh_obj.vertex_groups if g.name in bones_set}
        if vg_names:
            for pi in range(n_p):
                pv = Vector(p_pos[pi])
                hits = kd_render.find_n(pv, 4)
                acc_all: Dict[str, float] = {}
                acc_core: Dict[str, float] = {}
                for (_co, r_idx, dist) in hits:
                    wt = 1.0 / (dist + 0.005)
                    for g in mesh_obj.data.vertices[r_idx].groups:
                        bn = vg_names.get(g.group)
                        if not bn or g.weight <= 1e-4:
                            continue
                        acc_all[bn] = acc_all.get(bn, 0.0) + wt * float(g.weight)
                        if _is_core_anchor_bone_name(bn):
                            acc_core[bn] = acc_core.get(bn, 0.0) + wt * float(g.weight)
                if acc_all:
                    s_all = sum(acc_all.values())
                    if s_all > 1e-6:
                        proxy_bone_weights[pi] = sorted(
                            [(bn, val / s_all) for bn, val in acc_all.items() if val / s_all > 0.005],
                            key=lambda x: -x[1],
                        )[:4]
                if acc_core:
                    s_core = sum(acc_core.values())
                    if s_core > 1e-6:
                        proxy_core_weights[pi] = sorted(
                            [(bn, val / s_core) for bn, val in acc_core.items() if val / s_core > 0.005],
                            key=lambda x: -x[1],
                        )[:4]

    structural_edges = np.array(sorted(edge_tris.keys()), dtype=np.int32)
    crease_arr = np.array(crease_edges_l, dtype=np.int32) if crease_edges_l else np.zeros((0, 2), dtype=np.int32)
    mountain_arr = np.array(mountain_edges_l, dtype=np.int32) if mountain_edges_l else np.zeros((0, 2), dtype=np.int32)
    valley_arr = np.array(valley_edges_l, dtype=np.int32) if valley_edges_l else np.zeros((0, 2), dtype=np.int32)
    panel_arr = np.array(panel_edges_l, dtype=np.int32) if panel_edges_l else np.zeros((0, 2), dtype=np.int32)

    return ClothProxyData(
        report=report,
        effective_mode=eff_mode,
        proxy_rest_pos=p_pos,
        proxy_rest_n=p_nrm,
        proxy_inv_mass=p_inv_mass,
        proxy_retention_comp=p_ret_comp,
        proxy_backstop_dist=p_bs_dist,
        proxy_backstop_inward=p_bs_inward,
        proxy_shell_id=p_shell,
        proxy_tris=p_tris,
        proxy_edges=structural_edges,
        crease_edges=crease_arr,
        panel_edges=panel_arr,
        stretch_pairs=np.array(stretch_pairs_l, dtype=np.int32) if stretch_pairs_l else np.zeros((0, 2), dtype=np.int32),
        stretch_rest=np.array(stretch_rest_l, dtype=np.float32) if stretch_rest_l else np.zeros((0,), dtype=np.float32),
        stretch_comp=np.array(stretch_comp_l, dtype=np.float32) if stretch_comp_l else np.zeros((0,), dtype=np.float32),
        compress_comp=np.array(compress_comp_l, dtype=np.float32) if compress_comp_l else np.zeros((0,), dtype=np.float32),
        bend_quads=np.array(bend_quads_l, dtype=np.int32) if bend_quads_l else np.zeros((0, 4), dtype=np.int32),
        bend_rest_angles=np.array(bend_angles_l, dtype=np.float32) if bend_angles_l else np.zeros((0,), dtype=np.float32),
        bend_comp=np.array(bend_comp_l, dtype=np.float32) if bend_comp_l else np.zeros((0,), dtype=np.float32),
        tether_pairs=np.array(tether_pairs_l, dtype=np.int32) if tether_pairs_l else np.zeros((0, 2), dtype=np.int32),
        tether_max_dists=np.array(tether_dists_l, dtype=np.float32) if tether_dists_l else np.zeros((0,), dtype=np.float32),
        tether_comp=np.array(tether_comp_l, dtype=np.float32) if tether_comp_l else np.zeros((0,), dtype=np.float32),
        bind_records=bind_arr,
        render_blend_weights=blend_weights,
        render_vert_count=n_rv,
        pin_indices=pin_indices,
        anchor_bone_name=anchor_bone,
        proxy_bone_weights=proxy_bone_weights,
        proxy_core_weights=proxy_core_weights,
        mountain_crease_edges=mountain_arr,
        valley_crease_edges=valley_arr,
        uniform_spacing_m=float(uniform_metrics.get("spacing_m", 0.0)),
        edge_ratio_p90_p10=float(uniform_metrics.get("p90_p10", 1.0)),
        median_aspect_ratio=float(uniform_metrics.get("ar_med", 1.0)),
        stretch_kind=np.array(stretch_kind_l, dtype=np.int8) if stretch_kind_l else np.zeros((0,), dtype=np.int8),
        bend_is_crease=np.array(bend_is_crease_l, dtype=bool) if bend_is_crease_l else np.zeros((0,), dtype=bool),
        particle_depth_t=p_depth_t,
        tether_base_dists=np.array(tether_base_dists_l, dtype=np.float32) if tether_base_dists_l else np.zeros((0,), dtype=np.float32),
        inward_collision_pad=inward_pad,
    )


def compute_cloth_material_arrays(proxy: ClothProxyData, cloth_cfg) -> dict:
    """Recompute per-constraint/per-particle material arrays in-place without rebuilding proxy topology."""
    st_stiff = clamp(float(getattr(cloth_cfg, "stretch_stiffness", 0.99)), 0.05, 1.0)
    st_comp = stiffness_to_compliance(st_stiff) * 0.002
    panel_comp_c = max(0.0005, st_comp * 150.0)
    crease_comp_c = max(1e-5, st_comp * 60.0)

    bend_stiff = clamp(float(getattr(cloth_cfg, "bend_stiffness", 0.12)), 0.0, 1.0)
    pleat_ret = clamp(float(getattr(cloth_cfg, "pleat_retention", 0.82)), 0.0, 1.0)
    panel_bend_c = stiffness_to_compliance(max(0.02, bend_stiff)) * 0.25 if bend_stiff > 0.005 else 10.0
    crease_bend_c = stiffness_to_compliance(max(0.05, pleat_ret * 0.85)) * 0.08 if pleat_ret > 0.01 else panel_bend_c
    hinge_st_comp = 10.0
    hinge_cmp_comp = stiffness_to_compliance(max(0.05, pleat_ret * 0.55)) * 0.12 if pleat_ret > 0.01 else 15.0
    ring_comp = stiffness_to_compliance(pleat_ret * 0.45) if pleat_ret > 0.01 else 10.0

    sk = proxy.stretch_kind
    n_s = len(proxy.stretch_pairs)
    stretch_comp = np.full((n_s,), st_comp, dtype=np.float32)
    compress_comp = np.full((n_s,), panel_comp_c, dtype=np.float32)
    if len(sk) == n_s and n_s > 0:
        m_cr = sk == 1
        m_hg = sk == 2
        m_rg = sk == 3
        compress_comp[m_cr] = crease_comp_c
        stretch_comp[m_hg] = hinge_st_comp
        compress_comp[m_hg] = hinge_cmp_comp
        stretch_comp[m_rg] = ring_comp
        compress_comp[m_rg] = ring_comp * 1.5

    n_b = len(proxy.bend_quads)
    bend_comp = np.full((n_b,), panel_bend_c, dtype=np.float32)
    if len(proxy.bend_is_crease) == n_b and n_b > 0:
        bend_comp[proxy.bend_is_crease] = crease_bend_c

    tether_max_stretch = clamp(float(getattr(cloth_cfg, "tether_max_stretch", 1.06)), 1.0, 1.5)
    tether_max_dists = (proxy.tether_base_dists * tether_max_stretch).astype(np.float32, copy=False)

    n_p = len(proxy.proxy_rest_pos)
    free_mask = proxy.proxy_inv_mass > 0.0
    depth_t = proxy.particle_depth_t if len(proxy.particle_depth_t) == n_p else np.ones((n_p,), dtype=np.float32)

    shape_ret = clamp(float(getattr(cloth_cfg, "shape_retention", 0.04)), 0.0, 1.0)
    ret_comp = np.full((n_p,), -1.0, dtype=np.float32)
    if shape_ret > 0.005:
        eff_st = shape_ret * (0.15 + 0.85 * np.power(np.clip(1.0 - depth_t, 0.0, 1.0), 1.5))
        for i in range(n_p):
            if free_mask[i]:
                ret_comp[i] = stiffness_to_compliance(float(eff_st[i])) * 0.8

    bs_dist_max = max(0.0, float(getattr(cloth_cfg, "backstop_distance", 0.55)))
    bs_inward_ratio = clamp(float(getattr(cloth_cfg, "backstop_inward_ratio", 0.25)), 0.05, 1.0)
    bs_dist = np.full((n_p,), -1.0, dtype=np.float32)
    bs_inward = np.full((n_p,), -1.0, dtype=np.float32)
    if bs_dist_max > 1e-4:
        d_bs = bs_dist_max * np.maximum(0.10, depth_t)
        bs_dist[free_mask] = d_bs[free_mask]
        bs_inward[free_mask] = (d_bs * bs_inward_ratio)[free_mask]

    return {
        "stretch_comp": stretch_comp,
        "compress_comp": compress_comp,
        "bend_comp": bend_comp,
        "tether_max_dists": tether_max_dists,
        "retention_comp": ret_comp,
        "backstop_dist": bs_dist,
        "backstop_inward": bs_inward,
    }
