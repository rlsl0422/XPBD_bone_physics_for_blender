"""Direct integration bridge from MMD Lite normalized physics metadata to xpbd_bone_physics."""

from __future__ import annotations

import json
import logging
import math
import statistics
import sys
from typing import Any

import bpy
from mathutils import Matrix, Quaternion, Vector

from . import physics_data

logger = logging.getLogger(__name__)


def _resolve_xpbd_modules():
    """Dynamically locate installed xpbd_bone_physics submodules (handles Blender 5.x bl_ext.* namespacing)."""
    props_mod = None
    presets_mod = None
    auto_mod = None
    mgr_mod = None
    math_mod = None
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if mod_name == "xpbd_bone_physics.properties" or mod_name.endswith(".xpbd_bone_physics.properties"):
            props_mod = mod
        elif mod_name == "xpbd_bone_physics.core.presets" or mod_name.endswith(".xpbd_bone_physics.core.presets"):
            presets_mod = mod
        elif mod_name == "xpbd_bone_physics.core.auto_setup" or mod_name.endswith(".xpbd_bone_physics.core.auto_setup"):
            auto_mod = mod
        elif mod_name == "xpbd_bone_physics.core.manager" or mod_name.endswith(".xpbd_bone_physics.core.manager"):
            mgr_mod = mod
        elif mod_name == "xpbd_bone_physics.core.math_utils" or mod_name.endswith(".xpbd_bone_physics.core.math_utils"):
            math_mod = mod
    return props_mod, presets_mod, auto_mod, mgr_mod, math_mod


def is_xpbd_available() -> bool:
    return hasattr(bpy.types.Object, "xpbd_bone_physics")


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _infer_chain_group(bone_name: str, jp_name: str) -> tuple[str, str]:
    b_low = bone_name.lower()
    j_low = jp_name.lower()
    comb = b_low + " " + j_low
    if b_low.startswith("s_") or j_low.startswith("s_") or any(
        k in comb for k in ("skirt", "dress", "frill", "apron", "スカート", "フリル", "エプロン")
    ):
        return ("Skirt", "SKIRT_CLOTH")
    if any(k in comb for k in ("tie", "necktie", "ネクタイ")):
        return ("Tie", "SKIRT_CLOTH")
    if any(k in comb for k in ("cape", "coat", "scarf", "cloak", "muffler", "マント", "コート", "スカーフ")):
        return ("Cape", "SKIRT_CLOTH")
    if any(k in comb for k in ("sleeve", "袖")):
        return ("Sleeve", "SKIRT_CLOTH")
    if any(k in comb for k in ("ribbon", "bow", "リボン")):
        return ("Ribbon", "HAIR_ANIME")
    if any(k in comb for k in ("twintail", "twin", "pigtail", "ponytail", "braid", "ツイン", "おさげ", "ポニー")):
        return ("Twintails", "HAIR_SILKY")
    if any(k in comb for k in ("fronthair", "bang", "ahoge", "前髪", "アホ毛")):
        return ("Bangs", "HAIR_ANIME")
    if any(k in comb for k in ("backhair", "rearhair", "後髪", "襟足")):
        return ("BackHair", "HAIR_ANIME")
    if any(k in comb for k in ("sidehair", "sideburn", "横髪", "もみあげ")):
        return ("SideHair", "HAIR_ANIME")
    if any(k in comb for k in ("hair", "髪", "ヘア")):
        return ("Hair", "HAIR_SILKY")
    if any(k in comb for k in ("breast", "bust", "oppai", "胸", "乳")):
        return ("Chest", "RIGID_ACCESSORY")
    if any(k in comb for k in ("tail", "尻尾")):
        return ("Tail", "TAIL_TENTACLE")
    if any(k in comb for k in ("ear", "耳")):
        return ("Ears", "HAIR_ANIME")
    if any(k in comb for k in ("wing", "羽", "翼")):
        return ("Wings", "HAIR_ANIME")
    return ("Misc", "HAIR_SILKY")


def _decompose_dynamic_chains(
    arm_data: bpy.types.Armature,
    dynamic_bones: set[str],
) -> list[list[str]]:
    """Decompose dynamic Mode 1/2 bones into ordered non-branching bone chains."""
    bones = arm_data.bones
    # Build children restricted to dynamic_bones
    dyn_children: dict[str, list[str]] = {bn: [] for bn in dynamic_bones if bn in bones}
    for bn in list(dyn_children.keys()):
        b = bones[bn]
        if b.parent and b.parent.name in dyn_children:
            dyn_children[b.parent.name].append(bn)

    visited: set[str] = set()
    chains: list[list[str]] = []

    # Start chains from roots (parent not in dynamic_bones) or branch children
    roots = []
    for bn in sorted(dyn_children.keys()):
        p = bones[bn].parent
        if p is None or p.name not in dyn_children or len(dyn_children[p.name]) != 1:
            roots.append(bn)

    for root in roots:
        if root in visited:
            continue
        seq: list[str] = []
        cur: str | None = root
        while cur is not None and cur not in visited:
            visited.add(cur)
            seq.append(cur)
            chs = dyn_children.get(cur, [])
            if len(chs) == 1:
                cur = chs[0]
            else:
                cur = None
        if seq:
            chains.append(seq)

    # Catch any remaining cycle/unvisited bones as single-bone chains
    for bn in sorted(dyn_children.keys()):
        if bn not in visited:
            chains.append([bn])
    return chains


def _quat_from_y_to(dir_vec: Vector) -> Quaternion:
    """Shortest-arc quaternion rotating local +Y=(0,1,0) onto dir_vec.normalized()."""
    if dir_vec.length_squared < 1e-12:
        return Quaternion((1.0, 0.0, 0.0, 0.0))
    u = Vector((0.0, 1.0, 0.0))
    v = dir_vec.normalized()
    d = max(-1.0, min(1.0, u.dot(v)))
    if d > 0.99999:
        return Quaternion((1.0, 0.0, 0.0, 0.0))
    if d < -0.99999:
        return Quaternion((1.0, 0.0, 0.0), math.pi).normalized()
    c = u.cross(v)
    return Quaternion((1.0 + d, c.x, c.y, c.z)).normalized()


def _make_spine_box_basis(y_dir: Vector) -> Matrix:
    """Orthonormal 3x3 basis for torso ROUNDED_BOX: X=left/right, Y=up (bone), Z=forward (-Y arm)."""
    y = y_dir.normalized() if y_dir.length_squared > 1e-12 else Vector((0.0, 0.0, 1.0))
    x_raw = Vector((1.0, 0.0, 0.0)) - y * y.x
    if x_raw.length_squared < 1e-8:
        x_raw = Vector((0.0, -1.0, 0.0)) - y * (-y.y)
    x = x_raw.normalized()
    z = x.cross(y).normalized()
    x = y.cross(z).normalized()
    return Matrix((x, y, z)).transposed()


def _collect_def_bone_vertices(arm_obj: bpy.types.Object) -> dict[str, list[Vector]]:
    """Collect Armature-space vertices heavily weighted (w >= 0.45) to DEF-* or core bones."""
    bverts: dict[str, list[Vector]] = {}
    arm_inv = arm_obj.matrix_world.inverted()
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None or obj.name.startswith("WGT-"):
            continue
        if not obj.vertex_groups:
            continue
        bound = obj.parent == arm_obj
        if not bound:
            for mod in obj.modifiers:
                if mod.type == "ARMATURE" and mod.object == arm_obj:
                    bound = True
                    break
        if not bound:
            continue
        to_arm = arm_inv @ obj.matrix_world
        is_id = True
        for r in range(4):
            for c in range(4):
                exp = 1.0 if r == c else 0.0
                if abs(to_arm[r][c] - exp) > 1e-5:
                    is_id = False
                    break
            if not is_id:
                break
        idx_to_name = {
            g.index: g.name
            for g in obj.vertex_groups
            if g.name.startswith("DEF-")
        }
        if not idx_to_name:
            continue
        for v in obj.data.vertices:
            co = v.co.copy() if is_id else (to_arm @ v.co)
            for g in v.groups:
                if g.weight >= 0.45:
                    bn = idx_to_name.get(g.group)
                    if bn:
                        bverts.setdefault(bn, []).append(co)
    return bverts


_OVERLAP_GUARD_PREFIXES = (
    "DEF-spine",
    "DEF-shoulder.",
    "DEF-pelvis.",
    "Spine",
    "Chest",
    "UpperChest",
    "Neck",
    "Pelvis",
    "Shoulder.",
)


def _collider_distance_to_point(col_entry: dict[str, Any], pt: Vector) -> float:
    """Approximate signed surface distance from collider entry to Armature-space point pt."""
    shape = col_entry.get("shape", "CAPSULE")
    center = Vector(col_entry["pos_arm"])
    q_use = Quaternion(col_entry["quat_xpbd"] if shape == "CAPSULE" else col_entry["quat_arm"]).normalized()
    local_p = q_use.conjugated() @ (pt - center)
    if shape == "SPHERE":
        return local_p.length - float(col_entry.get("radius", 0.04))
    if shape == "CAPSULE":
        r = float(col_entry.get("radius", 0.04))
        h = max(r * 2.0, float(col_entry.get("height", r * 2.0)))
        half_cyl = max(0.0, h * 0.5 - r)
        cy = _clamp(local_p.y, -half_cyl, half_cyl)
        return (local_p - Vector((0.0, cy, 0.0))).length - r
    # BOX / ROUNDED_BOX
    bs = col_entry.get("box_size", [0.1, 0.1, 0.1])
    hx, hy, hz = float(bs[0]) * 0.5, float(bs[1]) * 0.5, float(bs[2]) * 0.5
    qx = abs(local_p.x) - hx
    qy = abs(local_p.y) - hy
    qz = abs(local_p.z) - hz
    out_v = Vector((max(qx, 0.0), max(qy, 0.0), max(qz, 0.0)))
    inside_d = min(max(qx, qy, qz), 0.0)
    return out_v.length + inside_d


def _promote_overlapping_chest_colliders(
    col_entries: list[dict[str, Any]],
    chest_spheres: list[tuple[Vector, float]],
) -> None:
    """Promote torso/shoulder/neck/pelvis BODY colliders overlapping Chest rest spheres to TORSO (128)."""
    if not chest_spheres:
        return
    for entry in col_entries:
        if entry.get("col_role") != "BODY":
            continue
        bn = str(entry.get("bone_name", "") or "")
        if not bn.startswith(_OVERLAP_GUARD_PREFIXES):
            continue
        for cpos, crad in chest_spheres:
            sd = _collider_distance_to_point(entry, cpos)
            if sd < (crad + 0.004):
                entry["col_role"] = "TORSO"
                break


def _build_def_rigify_colliders(
    arm_obj: bpy.types.Object,
    has_tie_chains: bool,
    tie_positions: list[Vector],
    skirt_roots: list[tuple[float, float, float]],
) -> list[dict[str, Any]]:
    """Build complete, mesh-fitted anatomical colliders purely from Rigify DEF-* bones."""
    bones = arm_obj.data.bones
    if "DEF-spine" not in bones or "DEF-spine.006" not in bones:
        return []

    torso_span = (bones["DEF-spine.006"].head_local - bones["DEF-spine"].head_local).length
    s = _clamp(torso_span / 0.465, 0.35, 3.0)
    bverts = _collect_def_bone_vertices(arm_obj)
    pct = physics_data.percentile

    def _gather(vg_names: list[str]) -> list[Vector]:
        out: list[Vector] = []
        for vn in vg_names:
            out.extend(bverts.get(vn, ()))
        return out

    def _measure_seg_rad(
        pa: Vector,
        pb: Vector,
        vg_names: list[str],
        q: float,
        r_min: float,
        r_max: float,
    ) -> float | None:
        seg = pb - pa
        slen = seg.length
        if slen < 1e-4:
            return None
        u = seg / slen
        rads: list[float] = []
        pad = 0.02 * s
        for p in _gather(vg_names):
            rel = p - pa
            t = rel.dot(u)
            if -pad <= t <= slen + pad:
                perp = rel - u * t
                rads.append(perp.length)
        if len(rads) < 10:
            return None
        rads.sort()
        return _clamp(pct(rads, q), r_min, r_max)

    def _make_capsule(
        col_name: str,
        bone_name: str,
        pa: Vector,
        pb: Vector,
        radius: float,
        h_scale: float = 0.96,
        col_role: str = "BODY",
    ) -> dict[str, Any]:
        diff = pb - pa
        slen = diff.length
        center = (pa + pb) * 0.5
        q_arm = _quat_from_y_to(diff)
        height = max(radius * 2.0, slen * h_scale)
        return {
            "col_name": col_name,
            "bone_name": bone_name,
            "shape": "CAPSULE",
            "pos_arm": [float(center.x), float(center.y), float(center.z)],
            "quat_arm": [float(q_arm.w), float(q_arm.x), float(q_arm.y), float(q_arm.z)],
            "quat_xpbd": [float(q_arm.w), float(q_arm.x), float(q_arm.y), float(q_arm.z)],
            "radius": float(radius),
            "height": float(height),
            "box_size": [float(radius * 2.0), float(height), float(radius * 2.0)],
            "friction": 0.25,
            "bounce": 0.0,
            "col_role": col_role,
        }

    def _make_rbox(
        col_name: str,
        bone_name: str,
        center: Vector,
        y_dir: Vector,
        w: float,
        h: float,
        d: float,
        col_role: str,
    ) -> dict[str, Any]:
        basis = _make_spine_box_basis(y_dir)
        q_arm = basis.to_quaternion().normalized()
        cr = _clamp(min(w, h, d) * 0.34, 0.008 * s, 0.042 * s)
        return {
            "col_name": col_name,
            "bone_name": bone_name,
            "shape": "ROUNDED_BOX",
            "pos_arm": [float(center.x), float(center.y), float(center.z)],
            "quat_arm": [float(q_arm.w), float(q_arm.x), float(q_arm.y), float(q_arm.z)],
            "quat_xpbd": [float(q_arm.w), float(q_arm.x), float(q_arm.y), float(q_arm.z)],
            "radius": float(min(w, d) * 0.5),
            "height": float(h),
            "box_size": [float(w), float(h), float(d)],
            "corner_radius": float(cr),
            "friction": 0.25,
            "bounce": 0.0,
            "col_role": col_role,
        }

    cols: list[dict[str, Any]] = []

    # 1. Head (SPHERE, BODY)
    b_head = bones["DEF-spine.006"]
    hh = b_head.head_local
    head_pts = [
        p for p in _gather(["DEF-spine.006"])
        if (hh.z + 0.01 * s) <= p.z <= (hh.z + 0.22 * s) and abs(p.x - hh.x) <= 0.14 * s
    ]
    if len(head_pts) >= 20:
        ys = sorted(p.y for p in head_pts)
        zs = sorted(p.z for p in head_pts)
        cy = _clamp(pct(ys, 0.50), hh.y - 0.035 * s, hh.y + 0.035 * s)
        cz = _clamp(0.5 * (pct(zs, 0.15) + pct(zs, 0.85)), hh.z + 0.078 * s, hh.z + 0.122 * s)
        h_center = Vector((hh.x, cy, cz))
        dists = sorted((p - h_center).length for p in head_pts)
        h_rad = _clamp(pct(dists, 0.55), 0.074 * s, 0.096 * s)
    else:
        h_center = Vector((hh.x, hh.y, hh.z + 0.095 * s))
        h_rad = 0.086 * s
    cols.append({
        "col_name": "Col_Head",
        "bone_name": "DEF-spine.006",
        "shape": "SPHERE",
        "pos_arm": [float(h_center.x), float(h_center.y), float(h_center.z)],
        "quat_arm": [1.0, 0.0, 0.0, 0.0],
        "quat_xpbd": [1.0, 0.0, 0.0, 0.0],
        "radius": float(h_rad),
        "height": float(h_rad * 2.0),
        "box_size": [float(h_rad * 2.0), float(h_rad * 2.0), float(h_rad * 2.0)],
        "friction": 0.25,
        "bounce": 0.0,
        "col_role": "BODY",
    })

    # 2. Neck (CAPSULE, BODY)
    if "DEF-spine.004" in bones:
        pa = bones["DEF-spine.004"].head_local
        pb = hh
        r_neck = _measure_seg_rad(pa, pb, ["DEF-spine.004", "DEF-spine.005"], 0.50, 0.026 * s, 0.042 * s)
        if r_neck is None:
            r_neck = 0.032 * s
        cols.append(_make_capsule("Col_Neck", "DEF-spine.004", pa, pb, r_neck, h_scale=1.15, col_role="BODY"))

    # 3. Chest (ROUNDED_BOX, TORSO)
    b_ch = bones.get("DEF-spine.003") or bones.get("DEF-spine.002")
    chest_w, chest_d, chest_cy = 0.162 * s, 0.115 * s, 0.0
    if b_ch is not None:
        p_bot = bones["DEF-spine.002"].head_local if "DEF-spine.002" in bones else (
            bones["DEF-spine.001"].tail_local if "DEF-spine.001" in bones else b_ch.head_local
        )
        p_top = bones["DEF-spine.004"].head_local if "DEF-spine.004" in bones else b_ch.tail_local
        seg = p_top - p_bot
        mid = (p_bot + p_top) * 0.5
        cx = 0.5 * (p_bot.x + p_top.x)
        ch_pts = [
            p for p in _gather(["DEF-spine.002", "DEF-spine.003"])
            if abs(p.x - cx) <= 0.14 * s and (p_bot.z - 0.01 * s) <= p.z <= (p_top.z + 0.01 * s)
        ]
        if len(ch_pts) >= 20:
            xs = sorted(p.x for p in ch_pts)
            ys = sorted(p.y for p in ch_pts)
            chest_w = _clamp(pct(xs, 0.90) - pct(xs, 0.10), 0.125 * s, 0.200 * s)
            chest_d = _clamp(pct(ys, 0.90) - pct(ys, 0.10), 0.085 * s, 0.140 * s)
            chest_cy = _clamp(0.5 * (pct(ys, 0.15) + pct(ys, 0.85)), mid.y - 0.035 * s, mid.y + 0.035 * s)
        else:
            chest_cy = mid.y
        chest_h = _clamp(seg.length * 0.96, 0.110 * s, 0.215 * s)
        chest_cz = mid.z

        # Tie clearance: nudge Col_Chest slightly backward (+Y) if front ties start inside it
        if has_tie_chains and tie_positions:
            z_lo, z_hi = chest_cz - chest_h * 0.55, chest_cz + chest_h * 0.55
            in_band = [tp for tp in tie_positions if z_lo <= tp.z <= z_hi and abs(tp.x - cx) < chest_w * 0.55]
            if in_band:
                min_tie_y = min(tp.y for tp in in_band)
                col_front_y = chest_cy - chest_d * 0.5
                overlap = (min_tie_y + 0.006) - col_front_y
                if overlap > 0.0:
                    shift = min(overlap, 0.025 * s)
                    chest_cy += shift
                    rem = overlap - shift
                    if rem > 0.0:
                        chest_d = max(0.070 * s, chest_d - rem)

        cols.append(
            _make_rbox(
                "Col_Chest",
                b_ch.name,
                Vector((cx, chest_cy, chest_cz)),
                seg if seg.length > 1e-4 else Vector((0.0, 0.0, 1.0)),
                chest_w,
                chest_h,
                chest_d,
                col_role="TORSO",
            )
        )

    # 4. Pelvis (ROUNDED_BOX, BODY)
    b_pel = bones["DEF-spine"]
    thigh_zs = [bones[tn].head_local.z for tn in ("DEF-thigh.L", "DEF-thigh.R") if tn in bones]
    z_bot = (min(thigh_zs) - 0.030 * s) if thigh_zs else (b_pel.head_local.z - 0.04 * s)
    z_top = bones["DEF-spine.001"].head_local.z if "DEF-spine.001" in bones else b_pel.tail_local.z
    if z_top < z_bot + 0.06 * s:
        z_top = z_bot + 0.11 * s
    pel_cx = b_pel.head_local.x
    pel_pts = [
        p for p in _gather(["DEF-spine", "DEF-pelvis.L", "DEF-pelvis.R"])
        if abs(p.x - pel_cx) <= 0.15 * s and (z_bot - 0.02 * s) <= p.z <= (z_top + 0.02 * s)
    ]
    if len(pel_pts) >= 20:
        xs = sorted(p.x for p in pel_pts)
        ys = sorted(p.y for p in pel_pts)
        pel_w = _clamp(pct(xs, 0.90) - pct(xs, 0.10), 0.130 * s, 0.205 * s)
        pel_d = _clamp(pct(ys, 0.90) - pct(ys, 0.10), 0.088 * s, 0.145 * s)
        pel_cy = _clamp(0.5 * (pct(ys, 0.15) + pct(ys, 0.85)), b_pel.head_local.y - 0.035 * s, b_pel.head_local.y + 0.035 * s)
    else:
        pel_w, pel_d, pel_cy = 0.160 * s, 0.110 * s, b_pel.head_local.y
    pel_h = _clamp((z_top - z_bot) * 0.95, 0.100 * s, 0.190 * s)
    pel_cz = 0.5 * (z_bot + z_top)

    # Skirt root clearance: trim Col_Pelvis width/depth gently if skirt waist roots sit inside
    if skirt_roots:
        in_z = [sr for sr in skirt_roots if (pel_cz - pel_h * 0.6) <= sr[2] <= (pel_cz + pel_h * 0.6)]
        if in_z:
            pad = 0.008
            rx = max(pel_w * 0.5, 1e-4)
            ry = max(pel_d * 0.5, 1e-4)
            min_ell = min(
                math.hypot((sr[0] - pel_cx) / (rx + pad), (sr[1] - pel_cy) / (ry + pad))
                for sr in in_z
            )
            if min_ell < 1.0:
                shrink = _clamp(min_ell, 0.65, 1.0)
                pel_w = max(0.105 * s, pel_w * shrink)
                pel_d = max(0.074 * s, pel_d * shrink)

    pel_y_dir = b_pel.tail_local - b_pel.head_local
    cols.append(
        _make_rbox(
            "Col_Pelvis",
            "DEF-spine",
            Vector((pel_cx, pel_cy, pel_cz)),
            pel_y_dir if pel_y_dir.length > 1e-4 else Vector((0.0, 0.0, 1.0)),
            pel_w,
            pel_h,
            pel_d,
            col_role="BODY",
        )
    )

    # 5. Torso / Abdomen (ROUNDED_BOX, TORSO)
    if "DEF-spine.001" in bones:
        b_tor = bones["DEF-spine.001"]
        tp_bot = b_tor.head_local
        tp_top = bones["DEF-spine.002"].head_local if "DEF-spine.002" in bones else b_tor.tail_local
        t_seg = tp_top - tp_bot
        t_mid = (tp_bot + tp_top) * 0.5
        t_pts = [p for p in _gather(["DEF-spine.001"]) if abs(p.x - t_mid.x) <= 0.13 * s]
        if len(t_pts) >= 20:
            xs = sorted(p.x for p in t_pts)
            ys = sorted(p.y for p in t_pts)
            tor_w = _clamp(pct(xs, 0.90) - pct(xs, 0.10), 0.105 * s, 0.180 * s)
            tor_d = _clamp(pct(ys, 0.90) - pct(ys, 0.10), 0.075 * s, 0.130 * s)
            tor_cy = _clamp(0.5 * (pct(ys, 0.15) + pct(ys, 0.85)), t_mid.y - 0.030 * s, t_mid.y + 0.030 * s)
        else:
            # Models like Genoge Miku have 0 verts weighted to DEF-spine.001: interpolate cleanly
            tor_w = min(chest_w, pel_w) * 0.88
            tor_d = min(chest_d, pel_d) * 0.90
            tor_cy = 0.5 * (chest_cy + pel_cy)
        tor_h = _clamp(t_seg.length * 1.05, 0.075 * s, 0.165 * s)
        cols.append(
            _make_rbox(
                "Col_Torso",
                "DEF-spine.001",
                Vector((t_mid.x, tor_cy, t_mid.z)),
                t_seg if t_seg.length > 1e-4 else Vector((0.0, 0.0, 1.0)),
                tor_w,
                tor_h,
                tor_d,
                col_role="TORSO",
            )
        )

    # 6. Paired Limb Colliders (.L / .R, BODY, with L<->R symmetry fallback)
    def _add_paired_limb(
        col_prefix: str,
        bone_a_prefix: str,
        endpoint_fn,
        vgs_fn,
        q: float,
        r_min: float,
        r_max: float,
        r_default: float,
        h_scale: float = 0.96,
    ) -> None:
        raw_defs: dict[str, tuple[str, Vector, Vector, float | None]] = {}
        for sd in (".L", ".R"):
            ba_n = f"{bone_a_prefix}{sd}"
            if ba_n not in bones:
                continue
            ba = bones[ba_n]
            ep = endpoint_fn(ba, sd)
            if ep is None:
                continue
            pa, pb = ep
            if (pb - pa).length < 0.015 * s:
                continue
            rm = _measure_seg_rad(pa, pb, vgs_fn(sd), q, r_min, r_max)
            raw_defs[sd] = (ba_n, pa, pb, rm)
        for sd, (ba_n, pa, pb, rm) in raw_defs.items():
            other = ".R" if sd == ".L" else ".L"
            if rm is None:
                rm = raw_defs[other][3] if (other in raw_defs and raw_defs[other][3] is not None) else r_default
            cols.append(_make_capsule(f"{col_prefix}{sd}", ba_n, pa, pb, rm, h_scale=h_scale, col_role="BODY"))

    def _ep_to_next(next_prefix: str):
        def _fn(ba, sd):
            nb = bones.get(f"{next_prefix}{sd}")
            if nb is not None:
                return (ba.head_local.copy(), nb.head_local.copy())
            return (ba.head_local.copy(), ba.tail_local.copy())
        return _fn

    def _ep_hand(ba, sd):
        pa = ba.head_local.copy()
        mid_b = bones.get(f"DEF-f_middle.01{sd}")
        if mid_b is not None:
            pb = mid_b.tail_local.copy()
        else:
            hdir = ba.tail_local - pa
            hdir = hdir.normalized() if hdir.length > 1e-4 else Vector((1.0 if sd == ".L" else -1.0, 0.0, 0.0))
            pb = pa + hdir * max(ba.length, 0.065 * s)
        return (pa, pb)

    def _ep_foot(ba, sd):
        pa = ba.head_local.copy()
        toe_b = bones.get(f"DEF-toe{sd}")
        pb = toe_b.tail_local.copy() if toe_b is not None else ba.tail_local.copy()
        fpts = _gather([f"DEF-foot{sd}", f"DEF-toe{sd}"])
        if len(fpts) >= 10:
            z_vals = sorted(p.z for p in fpts)
            z_min = pct(z_vals, 0.05)
            r_est = 0.034 * s
            # Keep foot capsule seated cleanly near shoe mid-height without dipping below floor Z=0
            z_target = max(0.0 + r_est * 0.85, z_min + r_est * 0.90)
            pa.z = max(z_target, min(pa.z, z_target + 0.030 * s))
            pb.z = max(z_target, min(pb.z, z_target + 0.025 * s))
        return (pa, pb)

    _add_paired_limb(
        "Col_Shoulder", "DEF-shoulder", _ep_to_next("DEF-upper_arm"),
        lambda sd: [f"DEF-shoulder{sd}"],
        0.50, 0.028 * s, 0.048 * s, 0.036 * s, h_scale=1.10,
    )
    _add_paired_limb(
        "Col_UpperArm", "DEF-upper_arm", _ep_to_next("DEF-forearm"),
        lambda sd: [f"DEF-upper_arm{sd}", f"DEF-upper_arm{sd}.001"],
        0.55, 0.024 * s, 0.052 * s, 0.034 * s, h_scale=0.96,
    )
    _add_paired_limb(
        "Col_Forearm", "DEF-forearm", _ep_to_next("DEF-hand"),
        lambda sd: [f"DEF-forearm{sd}", f"DEF-forearm{sd}.001"],
        0.55, 0.019 * s, 0.042 * s, 0.027 * s, h_scale=0.96,
    )
    _add_paired_limb(
        "Col_Hand", "DEF-hand", _ep_hand,
        lambda sd: [
            f"DEF-hand{sd}",
            f"DEF-palm.01{sd}", f"DEF-palm.02{sd}", f"DEF-palm.03{sd}", f"DEF-palm.04{sd}",
            f"DEF-thumb.01{sd}", f"DEF-f_index.01{sd}", f"DEF-f_middle.01{sd}",
            f"DEF-f_ring.01{sd}", f"DEF-f_pinky.01{sd}",
        ],
        0.50, 0.018 * s, 0.036 * s, 0.026 * s, h_scale=0.95,
    )
    _add_paired_limb(
        "Col_Thigh", "DEF-thigh", _ep_to_next("DEF-shin"),
        lambda sd: [f"DEF-thigh{sd}", f"DEF-thigh{sd}.001"],
        0.55, 0.044 * s, 0.072 * s, 0.056 * s, h_scale=0.96,
    )
    _add_paired_limb(
        "Col_Shin", "DEF-shin", _ep_to_next("DEF-foot"),
        lambda sd: [f"DEF-shin{sd}", f"DEF-shin{sd}.001"],
        0.55, 0.030 * s, 0.052 * s, 0.040 * s, h_scale=0.96,
    )
    _add_paired_limb(
        "Col_Foot", "DEF-foot", _ep_foot,
        lambda sd: [f"DEF-foot{sd}", f"DEF-toe{sd}"],
        0.50, 0.026 * s, 0.048 * s, 0.034 * s, h_scale=0.95,
    )

    # 7. Optional TieGuard on Layer 2 (Guard) when model has Tie chains
    if has_tie_chains:
        cols.append(
            _make_rbox(
                "Col_TieGuard",
                "DEF-spine",
                Vector((pel_cx, pel_cy - pel_d * 0.5 - 0.018 * s, pel_cz)),
                Vector((0.0, 0.0, 1.0)),
                0.14 * s,
                0.14 * s,
                0.045 * s,
                col_role="GUARD",
            )
        )

    return cols


def apply_physics_to_xpbd(
    arm_obj: bpy.types.Object,
    layer_mode: str = "COMPACT_8",
    add_floor: bool = True,
    replace_existing: bool = True,
    collider_source: str = "DEF_RIGIFY",
) -> dict[str, Any]:
    """Inject remapped PMX colliders, chains, cross-links, and layers into arm_obj.xpbd_bone_physics."""
    if not is_xpbd_available():
        raise RuntimeError(
            "xpbd_bone_physics add-on is not enabled in this Blender session. Enable it to inject physics."
        )

    phys_json = arm_obj.mmd_lite.physics_json or ""
    if not phys_json:
        raise RuntimeError(f"No MMD Lite physics metadata stored on '{arm_obj.name}'.")
    phys_dict = json.loads(phys_json)
    rigids: list[dict[str, Any]] = phys_dict.get("rigids", [])
    joints: list[dict[str, Any]] = phys_dict.get("joints", [])

    props_mod, presets_mod, _auto_mod, mgr_mod, math_mod = _resolve_xpbd_modules()
    sim_pg = arm_obj.xpbd_bone_physics
    arm_data = arm_obj.data
    bones = arm_data.bones

    # Collect bones referenced as additionalTransform drivers (e.g. EarPhys_01..03)
    add_ref_targets: set[str] = set()
    for b in bones:
        for k in ("mmd_add_rot_bone", "mmd_add_loc_bone"):
            ref = b.get(k) or ""
            if ref and ref in bones:
                add_ref_targets.add(ref)

    # Map bone_name -> best rigid body (prefer dynamic Mode 1/2 over static), skipping junk leaves/counterweights
    dyn_rigid_by_bone: dict[str, tuple[int, dict[str, Any]]] = {}
    for ri, r in enumerate(rigids):
        bn = r.get("bone_name", "")
        if r.get("mode", 0) in (1, 2) and bn and bn in bones:
            if bn.startswith(("DEF-", "ORG-", "MCH-")):
                continue
            b = bones[bn]
            jp = str(b.get("mmd_name_j", "") or "")
            vis = bool(b.get("mmd_visible", True))
            vc = b.get("mmd_vert_count", None)
            is_leaf = len(b.children) == 0
            if bn not in add_ref_targets and is_leaf:
                is_zero_v = vc is not None and int(vc) == 0
                is_cw = any(k in jp for k in ("錘", "おもり", "オモリ")) and (vc is None or int(vc) == 0)
                if (not vis and is_zero_v) or is_cw:
                    continue
            if bn not in dyn_rigid_by_bone:
                dyn_rigid_by_bone[bn] = (ri, r)

    use_canonical = (layer_mode != "RAW_16")
    if use_canonical:
        layer_names = list(physics_data.CANONICAL_LAYER_NAMES)
        layer_info = {
            "layer_names": layer_names,
            "active_groups": sorted({int(r.get("collision_group", 0)) for r in rigids}),
        }
        rigid_layers = []
        rigid_masks = []
    else:
        layer_info = physics_data.compact_collision_groups(rigids, mode="RAW_16")
        rigid_layers = layer_info["rigid_layers"]
        rigid_masks = layer_info["rigid_masks"]
        layer_names = layer_info["layer_names"]

    # Map child_bone -> vertical joint for angular limit & spring calibration
    vert_joint_by_dst: dict[str, dict[str, Any]] = {}
    for j in joints:
        if j.get("joint_kind") == "VERTICAL":
            dst_b = j.get("dest_bone", "")
            if dst_b:
                vert_joint_by_dst[dst_b] = j

    def _set_sync(flag: bool) -> None:
        if props_mod is not None and hasattr(props_mod, "set_syncing_ui"):
            props_mod.set_syncing_ui(flag)

    col_count = 0
    chain_count = 0
    ov_count = 0
    link_count = 0
    used_collider_source = collider_source

    # Pre-collect dynamic chain semantics (skirt roots, tie positions, chest spheres)
    dyn_chains = _decompose_dynamic_chains(arm_data, set(dyn_rigid_by_bone.keys()))
    skirt_roots: list[tuple[float, float, float]] = []
    tie_positions: list[Vector] = []
    has_tie_chains = False
    chest_spheres: list[tuple[Vector, float]] = []
    for seq in dyn_chains:
        first_bn = seq[0]
        r0 = dyn_rigid_by_bone[first_bn][1]
        gname, _ = _infer_chain_group(first_bn, r0.get("name_j", ""))
        if gname == "Skirt" and first_bn in bones:
            skirt_roots.append(tuple(bones[first_bn].head_local))
        elif gname == "Tie":
            has_tie_chains = True
            for bn in seq:
                if bn in bones:
                    tie_positions.append(bones[bn].head_local.copy())
        elif gname == "Chest":
            for bn in seq:
                if bn in bones:
                    rr = dyn_rigid_by_bone[bn][1]
                    b = bones[bn]
                    center = (b.head_local + b.tail_local) * 0.5
                    chest_spheres.append((center, _clamp(float(rr.get("radius", 0.025)), 0.004, 1.0)))

    _set_sync(True)
    try:
        if replace_existing:
            sim_pg.colliders.clear()
            sim_pg.chains.clear()
            sim_pg.neighbor_links.clear()

        if props_mod is not None and hasattr(props_mod, "ensure_layer_names"):
            props_mod.ensure_layer_names(sim_pg)
        for i in range(min(8, len(sim_pg.layer_names))):
            sim_pg.layer_names[i].name = layer_names[i]

        # 1. Inject Static Colliders
        used_col_names: set[str] = {c.name for c in sim_pg.colliders}
        has_rigify_def = ("DEF-spine" in bones and "DEF-spine.006" in bones)
        lb = physics_data.CANONICAL_LAYER_BITS

        if use_canonical:
            if collider_source == "DEF_RIGIFY" and has_rigify_def:
                col_entries = _build_def_rigify_colliders(
                    arm_obj,
                    has_tie_chains=has_tie_chains,
                    tie_positions=tie_positions,
                    skirt_roots=skirt_roots,
                )
            elif collider_source == "PMX_HYBRID" and has_rigify_def:
                used_pmx = physics_data.clean_mode0_colliders(
                    rigids,
                    dynamic_bones=set(dyn_rigid_by_bone.keys()),
                    valid_bones=set(bones.keys()),
                    skirt_root_positions=skirt_roots,
                )
                def_cols = _build_def_rigify_colliders(
                    arm_obj,
                    has_tie_chains=has_tie_chains,
                    tie_positions=tie_positions,
                    skirt_roots=skirt_roots,
                )
                covered_bones = {
                    str(c.get("bone_name", ""))
                    for c in used_pmx
                    if c.get("col_role") != "GUARD"
                }
                covered_names = {str(c.get("col_name", "")) for c in used_pmx}
                col_entries = list(used_pmx)
                for dc in def_cols:
                    if dc["col_role"] == "GUARD":
                        if "Col_TieGuard" not in covered_names:
                            col_entries.append(dc)
                    elif dc["bone_name"] not in covered_bones and dc["col_name"] not in covered_names:
                        col_entries.append(dc)
            else:
                used_collider_source = "PMX_ONLY" if not has_rigify_def else collider_source
                col_entries = physics_data.clean_mode0_colliders(
                    rigids,
                    dynamic_bones=set(dyn_rigid_by_bone.keys()),
                    valid_bones=set(bones.keys()),
                    skirt_root_positions=skirt_roots,
                )

            # Automatic rest-pose Chest overlap guard: promote overlapping torso/shoulder/neck/pelvis BODY -> TORSO (128)
            _promote_overlapping_chest_colliders(col_entries, chest_spheres)

            for r in col_entries:
                bn = r.get("bone_name", "")
                if not bn or bn not in bones:
                    continue
                bone = bones[bn]
                shape = r.get("shape", "CAPSULE")
                q_use = Quaternion(r["quat_xpbd"] if shape == "CAPSULE" else r["quat_arm"]).normalized()
                arm_xf = Matrix.Translation(Vector(r["pos_arm"])) @ q_use.to_matrix().to_4x4()
                off_mat = bone.matrix_local.inverted() @ arm_xf

                base_cn = str(r.get("col_name") or f"Col_{bn.replace('DEF-', '')}")[:48]
                cname = base_cn
                sfx = 1
                while cname in used_col_names:
                    cname = f"{base_cn}_{sfx:02d}"
                    sfx += 1
                used_col_names.add(cname)

                role = r.get("col_role", "BODY")
                if role == "GUARD":
                    c_layer = lb["Guard"]
                elif role == "TORSO":
                    c_layer = lb["Torso"]
                else:
                    c_layer = lb["Body"]

                col = sim_pg.colliders.add()
                col.enabled = True
                col.name = cname
                col.shape_type = shape if shape in ("SPHERE", "CAPSULE", "BOX", "ROUNDED_BOX") else "CAPSULE"
                col.radius = _clamp(float(r.get("radius", 0.04)), 0.005, 5.0)
                col.height = max(col.radius * 2.0, _clamp(float(r.get("height", 0.12)), 0.01, 10.0))
                bs = r.get("box_size", [0.1, 0.1, 0.1])
                col.box_size = (
                    _clamp(float(bs[0]), 0.01, 10.0),
                    _clamp(float(bs[1]), 0.01, 10.0),
                    _clamp(float(bs[2]), 0.01, 10.0),
                )
                if col.shape_type == "ROUNDED_BOX":
                    col.corner_radius = _clamp(float(r.get("corner_radius", 0.025)), 0.005, min(col.box_size) * 0.45)
                col.collision_layer = int(c_layer)
                col.friction = _clamp(float(r.get("friction", 0.3)), 0.0, 2.0)
                col.restitution = _clamp(float(r.get("bounce", 0.0)), 0.0, 1.0)
                col.attach_mode = "BONE"
                col.bone_name = bn
                col.offset_location = tuple(off_mat.translation)
                col.offset_rotation_euler = tuple(off_mat.to_euler("XYZ"))
                col_count += 1
        else:
            used_collider_source = "PMX_ONLY"
            for ri, r in enumerate(rigids):
                if int(r.get("mode", 0)) != 0:
                    continue
                bn = r.get("bone_name", "")
                if not bn or bn not in bones:
                    continue
                bone = bones[bn]
                shape = r.get("shape", "CAPSULE")
                q_use = Quaternion(r["quat_xpbd"] if shape == "CAPSULE" else r["quat_arm"]).normalized()
                arm_xf = Matrix.Translation(Vector(r["pos_arm"])) @ q_use.to_matrix().to_4x4()
                off_mat = bone.matrix_local.inverted() @ arm_xf

                base_cn = f"Col_MMD_{r.get('bone_name', 'Body')}"[:48]
                cname = base_cn
                sfx = 1
                while cname in used_col_names:
                    cname = f"{base_cn}_{sfx:02d}"
                    sfx += 1
                used_col_names.add(cname)

                col = sim_pg.colliders.add()
                col.enabled = True
                col.name = cname
                col.shape_type = shape if shape in ("SPHERE", "CAPSULE", "BOX") else "CAPSULE"
                col.radius = _clamp(float(r.get("radius", 0.04)), 0.005, 5.0)
                col.height = max(col.radius * 2.0, _clamp(float(r.get("height", 0.12)), 0.01, 10.0))
                bs = r.get("box_size", [0.1, 0.1, 0.1])
                col.box_size = (
                    _clamp(float(bs[0]), 0.01, 10.0),
                    _clamp(float(bs[1]), 0.01, 10.0),
                    _clamp(float(bs[2]), 0.01, 10.0),
                )
                col.collision_layer = int(rigid_layers[ri])
                col.friction = _clamp(float(r.get("friction", 0.3)), 0.0, 2.0)
                col.restitution = _clamp(float(r.get("bounce", 0.0)), 0.0, 1.0)
                col.attach_mode = "BONE"
                col.bone_name = bn
                col.offset_location = tuple(off_mat.translation)
                col.offset_rotation_euler = tuple(off_mat.to_euler("XYZ"))
                col_count += 1

        if add_floor and "Col_Floor" not in used_col_names:
            c_floor = sim_pg.colliders.add()
            c_floor.enabled = True
            c_floor.name = "Col_Floor"
            c_floor.shape_type = "PLANE"
            c_floor.attach_mode = "WORLD"
            c_floor.collision_layer = 1
            c_floor.friction = 0.5
            c_floor.offset_location = (0.0, 0.0, 0.0)
            c_floor.offset_rotation_euler = (math.radians(90.0), 0.0, 0.0)
            col_count += 1

        # 2. Inject Mode 1/2 Dynamic Chains (no per-bone overrides)
        for seq in dyn_chains:
            first_bn = seq[0]
            ri0, r0 = dyn_rigid_by_bone[first_bn]
            gname, preset_id = _infer_chain_group(first_bn, r0.get("name_j", ""))

            if len(seq) >= 2:
                seg_sum = sum((bones[seq[k + 1]].head_local - bones[seq[k]].head_local).length for k in range(len(seq) - 1))
                avg_seg_len = max(0.01, seg_sum / float(len(seq) - 1))
            else:
                avg_seg_len = max(0.01, float(bones[first_bn].length))

            ch = sim_pg.chains.add()
            ch.enabled = True
            ch.root_bone = seq[0]
            ch.end_bone = seq[-1]
            ch.chain_name = seq[0]
            ch.group_name = gname

            if presets_mod is not None and hasattr(presets_mod, "apply_smart_group_tuning"):
                presets_mod.apply_smart_group_tuning(ch, gname, preset_id, avg_seg_len)

            # Aggregate PMX rigid properties across chain
            chain_rigids = [dyn_rigid_by_bone[bn][1] for bn in seq]
            chain_r_idxs = [dyn_rigid_by_bone[bn][0] for bn in seq]
            avg_mass = sum(float(rr["mass"]) for rr in chain_rigids) / len(chain_rigids)
            med_rad = statistics.median(float(rr["radius"]) for rr in chain_rigids)
            avg_lin_d = sum(float(rr["linear_damping"]) for rr in chain_rigids) / len(chain_rigids)
            avg_ang_d = sum(float(rr["angular_damping"]) for rr in chain_rigids) / len(chain_rigids)
            avg_fric = sum(float(rr["friction"]) for rr in chain_rigids) / len(chain_rigids)
            avg_rest = sum(float(rr["bounce"]) for rr in chain_rigids) / len(chain_rigids)
            med_box = (
                statistics.median(float(rr["box_size"][0]) for rr in chain_rigids),
                statistics.median(float(rr["box_size"][1]) for rr in chain_rigids),
                statistics.median(float(rr["box_size"][2]) for rr in chain_rigids),
            )

            pmx_shape = r0.get("shape", "CAPSULE")
            if pmx_shape == "BOX" and gname in ("Skirt", "Tie", "Cape", "Sleeve"):
                ch.shape_type = "ROUNDED_BOX"
            elif pmx_shape in ("CAPSULE", "SPHERE", "BOX"):
                ch.shape_type = pmx_shape
            ch.mass = _clamp(avg_mass, 0.05, 50.0)
            ch.radius = _clamp(med_rad, 0.004, 1.0)
            if ch.shape_type in ("ROUNDED_BOX", "BOX") and gname in ("Skirt", "Tie", "Cape", "Sleeve"):
                # Align box axes with XPBD RADIAL frame: X=tangential width, Y=bone length, Z=thin fabric thickness
                dims_sorted = sorted(med_box)
                panel_thick = _clamp(dims_sorted[0], 0.008, 0.020)
                panel_width = _clamp(dims_sorted[2], 0.020, 0.14)
                panel_len = _clamp(avg_seg_len * 0.85, 0.020, 0.16)
                ch.box_size = (panel_width, panel_len, panel_thick)
                ch.corner_radius = _clamp(panel_thick * 0.35, 0.002, 0.008)
                # Disable inflated preset radius_curve so explicit PMX panel widths don't overlap like bricks
                if hasattr(ch, "radius_curve"):
                    ch.radius_curve.enabled = False
            else:
                ch.box_size = (
                    _clamp(med_box[0], 0.008, 2.0),
                    _clamp(med_box[1], 0.008, 2.0),
                    _clamp(med_box[2], 0.008, 2.0),
                )
            ch.linear_drag = _clamp(1.0 + avg_lin_d * 5.0, 0.5, 12.0)
            ch.angular_drag = _clamp(1.5 + avg_ang_d * 6.5, 0.8, 14.0)
            ch.friction = _clamp(avg_fric, 0.0, 2.0)
            ch.restitution = _clamp(avg_rest, 0.0, 1.0)
            if use_canonical:
                c_lyr, c_msk = physics_data.canonical_chain_layer_mask(gname)
                ch.collision_layer = int(c_lyr)
                ch.collision_mask = int(c_msk)
                if gname == "Chest":
                    # Avoid Breast.L <-> Breast.R rest push while keeping collisions with Body/Hair/Ribbon
                    ch.enable_self_collision = False
            else:
                ch.collision_layer = int(rigid_layers[chain_r_idxs[0]])
                ch.collision_mask = int(rigid_masks[chain_r_idxs[0]])

            # Mode 2 (dynamic+bone-aligned) or strong spring rotation -> DRIVEN PoseDrive
            j0 = vert_joint_by_dst.get(seq[0]) or (vert_joint_by_dst.get(seq[1]) if len(seq) > 1 else None)
            has_mode2 = any(int(rr.get("mode", 1)) == 2 for rr in chain_rigids)
            spr_mag = 0.0
            if j0 is not None:
                sr = j0.get("spring_rot", [0.0, 0.0, 0.0])
                spr_mag = max(abs(float(x)) for x in sr)
                lim_min = j0.get("limit_rot_min", [-0.6, -0.3, -0.6])
                lim_max = j0.get("limit_rot_max", [0.6, 0.3, 0.6])
                sx_deg = max(abs(math.degrees(float(lim_min[0]))), abs(math.degrees(float(lim_max[0]))))
                sz_deg = max(abs(math.degrees(float(lim_min[2]))), abs(math.degrees(float(lim_max[2]))))
                ch.enable_swing_limit = True
                ch.swing_limit_deg_x = _clamp(sx_deg if sx_deg > 1.0 else 45.0, 2.0, 170.0)
                ch.swing_limit_deg_z = _clamp(sz_deg if sz_deg > 1.0 else 45.0, 2.0, 170.0)
                ch.enable_twist_limit = True
                ch.twist_min_deg = _clamp(math.degrees(float(lim_min[1])), -180.0, 180.0)
                ch.twist_max_deg = _clamp(math.degrees(float(lim_max[1])), -180.0, 180.0)
                if ch.twist_min_deg > ch.twist_max_deg:
                    ch.twist_min_deg, ch.twist_max_deg = ch.twist_max_deg, ch.twist_min_deg

            if has_mode2 or spr_mag > 12.0:
                ch.body_mode = "DRIVEN"
                legacy_stiff = _clamp(0.25 + min(0.55, spr_mag / 150.0), 0.15, 0.85)
                if (
                    math_mod is not None
                    and hasattr(math_mod, "compliance_to_pose_stiffness")
                    and hasattr(math_mod, "stiffness_to_compliance")
                ):
                    ch.pose_stiffness = _clamp(
                        float(math_mod.compliance_to_pose_stiffness(math_mod.stiffness_to_compliance(legacy_stiff))),
                        0.0,
                        1.0,
                    )
                else:
                    ch.pose_stiffness = legacy_stiff

            # Do NOT create per-bone collision size/mass overrides (causes XPBD jitter)
            chain_count += 1

        # 3. Inject CROSS joints as neighbor_links
        existing_links: set[tuple[str, str]] = set()
        for nl in sim_pg.neighbor_links:
            if nl.bone_a and nl.bone_b:
                a, b = (nl.bone_a, nl.bone_b) if nl.bone_a < nl.bone_b else (nl.bone_b, nl.bone_a)
                existing_links.add((a, b))

        dyn_set = set(dyn_rigid_by_bone.keys())
        for j in joints:
            if j.get("joint_kind") != "CROSS":
                continue
            ba = j.get("src_bone", "")
            bb = j.get("dest_bone", "")
            if not ba or not bb or ba == bb:
                continue
            if ba not in dyn_set or bb not in dyn_set:
                continue
            key = (ba, bb) if ba < bb else (bb, ba)
            if key in existing_links:
                continue
            existing_links.add(key)
            nl = sim_pg.neighbor_links.add()
            nl.enabled = True
            nl.bone_a = ba
            nl.bone_b = bb
            nl.stretch_compliance = 0.0005
            nl.compress_compliance = 0.12
            nl.rest_length_scale = 1.0
            link_count += 1

        sim_pg.enable_self_collision = True
        sim_pg.is_setup = True
    finally:
        _set_sync(False)

    if props_mod is not None and hasattr(props_mod, "refresh_groups_cache"):
        props_mod.refresh_groups_cache(sim_pg)
    if mgr_mod is not None and hasattr(mgr_mod, "SimulationManager"):
        try:
            mgr_mod.SimulationManager.get_instance().mark_topology_dirty(arm_obj)
        except Exception:
            pass

    stats = {
        "colliders": col_count,
        "chains": chain_count,
        "overrides": ov_count,
        "neighbor_links": link_count,
        "active_mmd_groups": len(layer_info["active_groups"]),
        "layer_mode": layer_mode,
        "collider_source": used_collider_source,
    }
    logger.info(
        "MMD Lite -> XPBD injected on '%s' (%s): %d colliders, %d chains, %d overrides, %d cross-links",
        arm_obj.name,
        used_collider_source,
        col_count,
        chain_count,
        ov_count,
        link_count,
    )
    return stats
