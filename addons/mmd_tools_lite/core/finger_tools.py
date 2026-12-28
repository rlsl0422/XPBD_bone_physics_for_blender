"""Fast manual Rigify finger quick-fix tools (bend roll, phalanx shift, joint refit, curl preview)."""

from __future__ import annotations

import base64
import json
import math
import zlib
from typing import Any

import bpy
from mathutils import Vector

from .rigify_converter import compute_hand_palm_normal, compute_thumb_curl_dir

FINGER_NAMES: tuple[str, ...] = ("thumb", "f_index", "f_middle", "f_ring", "f_pinky")
FINGER_TO_PALM: dict[str, str] = {
    "f_index": "palm.01",
    "f_middle": "palm.02",
    "f_ring": "palm.03",
    "f_pinky": "palm.04",
}
_SIDES: tuple[str, ...] = (".L", ".R")
_PREFIXES: tuple[str, ...] = ("", "ORG-", "DEF-", "MCH-")


def has_rigify_fingers(rig_obj: bpy.types.Object | None) -> bool:
    """Return True if armature contains Rigify super_finger bones."""
    if rig_obj is None or rig_obj.type != "ARMATURE" or rig_obj.data is None:
        return False
    bones = rig_obj.data.bones
    return any(
        f"{fn}.01_master{sd}" in bones or f"{fn}.01{sd}" in bones
        for sd in _SIDES
        for fn in FINGER_NAMES
    )


def get_rigify_finger_bones(arm_data: bpy.types.Armature, fn: str, sd: str) -> list[str]:
    """Return all existing Rigify bones (up to 17) belonging to one finger on one side."""
    bones = arm_data.bones if hasattr(arm_data, "bones") else arm_data
    candidates: list[str] = []
    for idx in (1, 2, 3):
        for pfx in _PREFIXES:
            candidates.append(f"{pfx}{fn}.0{idx}{sd}")
        candidates.append(f"MCH-{fn}.0{idx}_drv{sd}")
    candidates.append(f"{fn}.01_master{sd}")
    candidates.append(f"{fn}.01{sd}.001")
    return [bn for bn in candidates if bn in bones]


def parse_finger_from_bone_name(bone_name: str) -> tuple[str, str] | None:
    """Parse (finger_name, side) from any Rigify finger or palm bone name."""
    if not bone_name:
        return None
    sd = ".L" if ".L" in bone_name else (".R" if ".R" in bone_name else "")
    if not sd:
        return None
    for fn in FINGER_NAMES:
        if f"{fn}." in bone_name:
            return (fn, sd)
    for fn, palm_prefix in FINGER_TO_PALM.items():
        if f"{palm_prefix}{sd}" in bone_name:
            return (fn, sd)
    return None


def _all_available_fingers(rig_obj: bpy.types.Object) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    bones = rig_obj.data.bones
    for sd in _SIDES:
        for fn in FINGER_NAMES:
            if f"{fn}.01{sd}" in bones or f"DEF-{fn}.01{sd}" in bones:
                out.append((fn, sd))
    return out


def resolve_target_fingers(
    context: bpy.types.Context,
    rig_obj: bpy.types.Object,
    scope: str = "AUTO",
    mirror_lr: bool = True,
) -> list[tuple[str, str]]:
    """Resolve target (finger_name, side) tuples from UI scope and selection."""
    available = set(_all_available_fingers(rig_obj))
    if not available:
        return []

    if scope == "ALL":
        return [t for t in _all_available_fingers(rig_obj)]

    selected: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(pair: tuple[str, str] | None) -> None:
        if pair is None or pair not in available or pair in seen:
            return
        seen.add(pair)
        selected.append(pair)

    if rig_obj.mode == "EDIT":
        ebs = rig_obj.data.edit_bones
        if ebs.active is not None:
            _add(parse_finger_from_bone_name(ebs.active.name))
        for eb in ebs:
            if eb.select:
                _add(parse_finger_from_bone_name(eb.name))
    elif rig_obj.mode == "POSE":
        active_pb = context.active_pose_bone
        if active_pb is not None:
            _add(parse_finger_from_bone_name(active_pb.name))
        for pb in context.selected_pose_bones or ():
            _add(parse_finger_from_bone_name(pb.name))

    if not selected:
        if scope == "SELECTED":
            return []
        return _all_available_fingers(rig_obj)

    if mirror_lr:
        for fn, sd in list(selected):
            opp = (fn, ".R" if sd == ".L" else ".L")
            _add(opp)

    return selected


def _ensure_rig_active(context: bpy.types.Context, rig_obj: bpy.types.Object) -> tuple[bpy.types.Object | None, str]:
    prev_active = context.view_layer.objects.active
    prev_mode = rig_obj.mode if rig_obj.mode in ("OBJECT", "EDIT", "POSE") else "OBJECT"
    if prev_active != rig_obj:
        if prev_active is not None and prev_active.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.select_all(action="DESELECT")
        rig_obj.select_set(True)
        context.view_layer.objects.active = rig_obj
        prev_mode = "OBJECT"
    return prev_active, prev_mode


def _restore_mode(rig_obj: bpy.types.Object, mode: str) -> None:
    if rig_obj.mode != mode:
        bpy.ops.object.mode_set(mode=mode)


def _reset_stretch_to_constraints(rig_obj: bpy.types.Object, fn: str, sd: str) -> None:
    pbs = rig_obj.pose.bones
    for bn in get_rigify_finger_bones(rig_obj.data, fn, sd):
        pb = pbs.get(bn)
        if pb is None:
            continue
        for c in pb.constraints:
            if c.type == "STRETCH_TO":
                c.rest_length = 0.0


def _decode_finger_snapshot(rig_obj: bpy.types.Object) -> dict[str, Any]:
    b64 = getattr(rig_obj.mmd_lite, "finger_source_b64", "") or ""
    if not b64:
        return {}
    try:
        raw = zlib.decompress(base64.b64decode(b64.encode("ascii")))
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _encode_finger_snapshot(rig_obj: bpy.types.Object, data: dict[str, Any]) -> None:
    raw = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    rig_obj.mmd_lite.finger_source_b64 = base64.b64encode(zlib.compress(raw, level=6)).decode("ascii")


def roll_fingers(
    context: bpy.types.Context,
    rig_obj: bpy.types.Object,
    targets: list[tuple[str, str]],
    delta_deg: float,
    mirror_lr: bool = True,
) -> int:
    """Rotate curl/bend roll across all 17 Rigify bones of each target finger with 0.000 deg rest drift."""
    if not targets or abs(delta_deg) < 1e-6:
        return 0
    delta_rad = math.radians(delta_deg)
    target_set = set(targets)
    _prev_obj, prev_mode = _ensure_rig_active(context, rig_obj)

    count = 0
    try:
        if rig_obj.mode != "EDIT":
            bpy.ops.object.mode_set(mode="EDIT")
        ebs = rig_obj.data.edit_bones
        for fn, sd in targets:
            # Mirror sign symmetrically across X=0 when rotating both sides together
            both_sides = (fn, ".L") in target_set and (fn, ".R") in target_set
            if mirror_lr and both_sides and sd == ".R":
                d_rad = -delta_rad
            else:
                d_rad = delta_rad
            bnames = get_rigify_finger_bones(rig_obj.data, fn, sd)
            for bn in bnames:
                eb = ebs.get(bn)
                if eb is not None:
                    eb.roll += d_rad
            if bnames:
                count += 1
    finally:
        _restore_mode(rig_obj, prev_mode)
    context.view_layer.update()
    return count


def auto_align_finger_rolls(
    context: bpy.types.Context,
    rig_obj: bpy.types.Object,
    targets: list[tuple[str, str]],
) -> int:
    """Re-align target fingers' +Z curl axis anatomically inward toward the palm."""
    if not targets:
        return 0
    _prev_obj, prev_mode = _ensure_rig_active(context, rig_obj)

    count = 0
    try:
        if rig_obj.mode != "EDIT":
            bpy.ops.object.mode_set(mode="EDIT")
        ebs = rig_obj.data.edit_bones

        # Precompute palm normal & thumb curl dir per side from current joint positions
        side_dirs: dict[str, tuple[Vector, Vector]] = {}
        for sd in _SIDES:
            pts: dict[str, Vector] = {}
            for fn in FINGER_NAMES:
                for si in ("01", "02"):
                    eb = ebs.get(f"DEF-{fn}.{si}{sd}") or ebs.get(f"{fn}.{si}{sd}")
                    if eb is not None:
                        pts[f"{fn}.{si}"] = eb.head.copy()
            pn = compute_hand_palm_normal(sd, pts)
            tc = compute_thumb_curl_dir(pts, pn)
            side_dirs[sd] = (pn, tc)

        for fn, sd in targets:
            pn, tc = side_dirs[sd]
            curl_z = tc if fn == "thumb" else pn
            bnames = get_rigify_finger_bones(rig_obj.data, fn, sd)
            for bn in bnames:
                eb = ebs.get(bn)
                if eb is not None and eb.length > 1e-5:
                    try:
                        eb.align_roll(curl_z)
                    except Exception:
                        pass
            if bnames:
                count += 1
    finally:
        _restore_mode(rig_obj, prev_mode)
    context.view_layer.update()
    return count


def _apply_finger_joint_positions(
    ebs: bpy.types.ArmatureEditBones,
    arm_data: bpy.types.Armature,
    fn: str,
    sd: str,
    p1: Vector,
    p2: Vector,
    p3: Vector,
    p4: Vector,
    preserve_roll_z: Vector | None = None,
) -> None:
    """Update all 17 Rigify finger bones + palm.0X tail in Edit mode to match (p1, p2, p3, p4)."""
    ref_eb = ebs.get(f"{fn}.01{sd}") or ebs.get(f"DEF-{fn}.01{sd}")
    roll_z = preserve_roll_z.copy() if preserve_roll_z is not None else (ref_eb.z_axis.copy() if ref_eb is not None else Vector((0.0, 0.0, -1.0)))

    def _safe_tail(h: Vector, t: Vector, fallback_dir: Vector) -> Vector:
        if (t - h).length >= 0.002:
            return t.copy()
        d = fallback_dir.normalized() if fallback_dir.length > 1e-5 else Vector((1.0 if sd == ".L" else -1.0, 0.0, 0.0))
        return h + d * 0.005

    p2_s = _safe_tail(p1, p2, p2 - p1)
    p3_s = _safe_tail(p2_s, p3, p3 - p2_s)
    p4_s = _safe_tail(p3_s, p4, p3_s - p2_s)
    tip_dir = (p4_s - p3_s).normalized() if (p4_s - p3_s).length > 1e-5 else Vector((1.0 if sd == ".L" else -1.0, 0.0, 0.0))
    tip_len = max(0.005, (p4_s - p3_s).length * 0.5)

    segs = {
        1: (p1, p2_s),
        2: (p2_s, p3_s),
        3: (p3_s, p4_s),
    }
    for idx, (h, t) in segs.items():
        for pfx in _PREFIXES:
            eb = ebs.get(f"{pfx}{fn}.0{idx}{sd}")
            if eb is not None:
                eb.head = h.copy()
                eb.tail = t.copy()
        eb_drv = ebs.get(f"MCH-{fn}.0{idx}_drv{sd}")
        if eb_drv is not None:
            eb_drv.head = h.copy()
            eb_drv.tail = t.copy()

    eb_m = ebs.get(f"{fn}.01_master{sd}")
    if eb_m is not None:
        eb_m.head = p1.copy()
        eb_m.tail = p4_s.copy() if (p4_s - p1).length >= 0.005 else (p1 + (p2_s - p1))

    eb_tip = ebs.get(f"{fn}.01{sd}.001")
    if eb_tip is not None:
        eb_tip.head = p4_s.copy()
        eb_tip.tail = p4_s + tip_dir * tip_len

    # Only update palm.0X for the 4 fingers; thumb shares parent ORG-palm.01 whose tail belongs to index!
    palm_prefix = FINGER_TO_PALM.get(fn)
    if palm_prefix is not None:
        for ppfx in ("ORG-", "DEF-"):
            peb = ebs.get(f"{ppfx}{palm_prefix}{sd}")
            if peb is not None and (p1 - peb.head).length > 0.005:
                peb.tail = p1.copy()

    # Keep consistent curl roll across all 17 bones
    for bn in get_rigify_finger_bones(arm_data, fn, sd):
        eb = ebs.get(bn)
        if eb is not None and eb.length > 1e-5:
            try:
                eb.align_roll(roll_z)
            except Exception:
                pass


def _smoothstep(t: float) -> float:
    tc = max(0.0, min(1.0, t))
    return tc * tc * (3.0 - 2.0 * tc)


def _finger_palm_or_hand_group(rig_obj: bpy.types.Object, fn: str, sd: str) -> str:
    palm_prefix = FINGER_TO_PALM.get(fn)
    if palm_prefix is not None:
        cname = f"DEF-{palm_prefix}{sd}"
        if cname in rig_obj.data.bones:
            return cname
    hname = f"DEF-hand{sd}"
    return hname if hname in rig_obj.data.bones else f"DEF-{fn}.01{sd}"


def _reweight_finger_geometric(
    rig_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    fn: str,
    sd: str,
    p1: Vector,
    p2: Vector,
    p3: Vector,
    p4: Vector,
    include_proximal_hand: bool = False,
) -> int:
    """Smoothly re-project finger vertex weights onto [p1, p2, p3, p4], preserving unrelated weights."""
    g_palm = _finger_palm_or_hand_group(rig_obj, fn, sd)
    g1, g2, g3 = f"DEF-{fn}.01{sd}", f"DEF-{fn}.02{sd}", f"DEF-{fn}.03{sd}"
    finger_groups = (g1, g2, g3)
    all_target_groups = (g_palm, g1, g2, g3) if g_palm != g1 else finger_groups

    vg_map: dict[str, bpy.types.VertexGroup] = {}
    for gn in all_target_groups:
        vg = mesh_obj.vertex_groups.get(gn)
        if vg is None:
            vg = mesh_obj.vertex_groups.new(name=gn)
        vg_map[gn] = vg

    f_vg_idxs = {vg_map[gn].index for gn in finger_groups}
    palm_vg_idx = vg_map[g_palm].index if g_palm not in finger_groups else -1
    all_vg_idxs = f_vg_idxs | ({palm_vg_idx} if palm_vg_idx >= 0 else set())

    l1 = max(1e-4, (p2 - p1).length)
    l2 = max(1e-4, (p3 - p2).length)
    l3 = max(1e-4, (p4 - p3).length)
    s1 = l1
    s2 = l1 + l2
    avg_len = (l1 + l2 + l3) / 3.0
    hw = max(0.002, avg_len * 0.18)
    cap_rad = max(0.012, avg_len * 0.68)

    d1 = (p2 - p1) / l1
    d2 = (p3 - p2) / l2
    d3 = (p4 - p3) / l3
    arm_from_mesh = rig_obj.matrix_world.inverted() @ mesh_obj.matrix_world

    def _project_s_dist(pos: Vector) -> tuple[float, float]:
        best_d2 = 1e18
        best_s = 0.0
        for a, d_vec, seg_l, s0 in (
            (p1, d1, l1, 0.0),
            (p2, d2, l2, s1),
            (p3, d3, l3, s2),
        ):
            rel = pos - a
            t = rel.dot(d_vec)
            tc = max(0.0, min(seg_l, t))
            closest = a + d_vec * tc
            dd2 = (pos - closest).length_squared
            if dd2 < best_d2:
                best_d2 = dd2
                best_s = s0 + t if (s0 == 0.0 and t < 0.0) else (s0 + seg_l + (t - seg_l) if (s0 == s2 and t > seg_l) else s0 + tc)
        return best_s, math.sqrt(best_d2)

    updates: dict[str, list[tuple[int, float]]] = {gn: [] for gn in all_target_groups}
    removals: dict[str, list[int]] = {gn: [] for gn in all_target_groups}
    updated_count = 0

    for v in mesh_obj.data.vertices:
        w_by_idx = {g.group: float(g.weight) for g in v.groups if g.group in all_vg_idxs and g.weight > 1e-5}
        if not w_by_idx:
            continue
        has_finger = any(gi in f_vg_idxs for gi in w_by_idx)
        pos_arm = arm_from_mesh @ v.co
        s, dist = _project_s_dist(pos_arm)

        if not has_finger:
            if not (include_proximal_hand and palm_vg_idx in w_by_idx and s >= -hw and dist <= cap_rad):
                continue

        total_w = sum(w_by_idx.values())
        if total_w <= 1e-5:
            continue

        # Smooth blend across joints 0, s1, s2
        w_palm = 0.0
        w1 = w2 = w3 = 0.0
        if g_palm != g1 and s < hw:
            alpha = _smoothstep((s + hw) / (2.0 * hw))
            w_palm = 1.0 - alpha
            w1 = alpha
        elif s < s1 - hw:
            w1 = 1.0
        elif s < s1 + hw:
            alpha = _smoothstep((s - (s1 - hw)) / (2.0 * hw))
            w1 = 1.0 - alpha
            w2 = alpha
        elif s < s2 - hw:
            w2 = 1.0
        elif s < s2 + hw:
            alpha = _smoothstep((s - (s2 - hw)) / (2.0 * hw))
            w2 = 1.0 - alpha
            w3 = alpha
        else:
            w3 = 1.0

        targets_w = {g1: w1 * total_w, g2: w2 * total_w, g3: w3 * total_w}
        if g_palm != g1:
            targets_w[g_palm] = w_palm * total_w

        for gn in all_target_groups:
            nv = round(targets_w.get(gn, 0.0), 4)
            if nv > 1e-4:
                updates[gn].append((v.index, nv))
            elif vg_map[gn].index in w_by_idx:
                removals[gn].append(v.index)
        updated_count += 1

    for gn in all_target_groups:
        vg = vg_map[gn]
        if removals[gn]:
            vg.remove(removals[gn])
        if updates[gn]:
            buckets: dict[float, list[int]] = {}
            for vi, wv in updates[gn]:
                buckets.setdefault(wv, []).append(vi)
            for wv, vlist in buckets.items():
                vg.add(vlist, wv, "REPLACE")

    return updated_count


def _restore_exact_chain_weights(
    rig_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    fn: str,
    sd: str,
    chain: list[dict[str, Any]],
    old_start: int,
    new_start: int,
) -> None:
    """Losslessly swap PMX finger-chain weights between old_start and new_start without touching unrelated weights."""
    g_palm = _finger_palm_or_hand_group(rig_obj, fn, sd)
    g1, g2, g3 = f"DEF-{fn}.01{sd}", f"DEF-{fn}.02{sd}", f"DEF-{fn}.03{sd}"

    def _bucket_group(i: int, start: int) -> str:
        if i < start:
            return g_palm
        if i == start:
            return g1
        if i == start + 1:
            return g2
        return g3

    old_contrib: dict[str, dict[int, float]] = {}
    new_contrib: dict[str, dict[int, float]] = {}
    touched_verts: set[int] = set()

    for i, item in enumerate(chain):
        og = _bucket_group(i, old_start)
        ng = _bucket_group(i, new_start)
        od = old_contrib.setdefault(og, {})
        nd = new_contrib.setdefault(ng, {})
        for vi, wv in item.get("weights", ()):
            vii = int(vi)
            wf = float(wv)
            od[vii] = od.get(vii, 0.0) + wf
            nd[vii] = nd.get(vii, 0.0) + wf
            touched_verts.add(vii)

    affected_groups = sorted(set(old_contrib.keys()) | set(new_contrib.keys()))
    vg_map: dict[str, bpy.types.VertexGroup] = {}
    for gn in affected_groups:
        vg = mesh_obj.vertex_groups.get(gn)
        if vg is None:
            vg = mesh_obj.vertex_groups.new(name=gn)
        vg_map[gn] = vg

    idx_to_gn = {vg.index: gn for gn, vg in vg_map.items()}
    verts = mesh_obj.data.vertices
    n_verts = len(verts)

    buckets_add: dict[str, dict[float, list[int]]] = {gn: {} for gn in affected_groups}
    removals: dict[str, list[int]] = {gn: [] for gn in affected_groups}

    for vi in touched_verts:
        if vi < 0 or vi >= n_verts:
            continue
        cur_w: dict[str, float] = {}
        for g in verts[vi].groups:
            gn = idx_to_gn.get(g.group)
            if gn is not None:
                cur_w[gn] = float(g.weight)
        for gn in affected_groups:
            ow = old_contrib.get(gn, {}).get(vi, 0.0)
            nw = new_contrib.get(gn, {}).get(vi, 0.0)
            if abs(nw - ow) <= 1e-6:
                continue
            updated = max(0.0, min(1.0, cur_w.get(gn, 0.0) - ow + nw))
            if updated <= 1e-4:
                if gn in cur_w:
                    removals[gn].append(vi)
            else:
                wr = round(updated, 4)
                buckets_add[gn].setdefault(wr, []).append(vi)

    for gn in affected_groups:
        vg = vg_map[gn]
        if removals[gn]:
            vg.remove(removals[gn])
        for wr, vlist in buckets_add[gn].items():
            vg.add(vlist, wr, "REPLACE")


def shift_finger_phalanges(
    context: bpy.types.Context,
    rig_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object | None,
    targets: list[tuple[str, str]],
    direction: int,
    reweight: bool = True,
) -> tuple[int, str]:
    """Shift finger joints (+1 outward toward tip, -1 inward toward palm).

    Uses lossless PMX chain metadata when available, otherwise falls back cleanly to geometric shifting.
    """
    if not targets or direction == 0:
        return 0, "none"
    step = 1 if direction > 0 else -1
    snapshot = _decode_finger_snapshot(rig_obj)
    snap_dirty = False
    _prev_obj, prev_mode = _ensure_rig_active(context, rig_obj)

    exact_jobs: list[tuple[str, str, list[dict[str, Any]], int, int]] = []
    geom_jobs: list[tuple[str, str, Vector, Vector, Vector, Vector]] = []
    count = 0

    try:
        if rig_obj.mode != "EDIT":
            bpy.ops.object.mode_set(mode="EDIT")
        ebs = rig_obj.data.edit_bones

        for fn, sd in targets:
            fkey = f"{fn}{sd}"
            entry = snapshot.get(fkey)
            used_exact = False

            if entry and isinstance(entry.get("chain"), list) and len(entry["chain"]) >= 2:
                chain = entry["chain"]
                cur_start = int(entry.get("window_start", 0))
                new_start = cur_start + step
                if 0 <= new_start and new_start + 1 < len(chain):
                    p1 = Vector(chain[new_start]["head"])
                    p2 = Vector(chain[new_start + 1]["head"])
                    tip_pos = Vector(entry["tip_pos"]) if entry.get("tip_pos") else None
                    if new_start + 2 < len(chain):
                        p3 = Vector(chain[new_start + 2]["head"])
                        p4 = Vector(chain[new_start + 2]["tail"])
                        if (p4 - p3).length < 0.006 and tip_pos is not None and (tip_pos - p3).length >= 0.006:
                            p4 = tip_pos
                        if (p4 - p3).length < 0.006:
                            d = (p3 - p2).normalized() if (p3 - p2).length > 1e-5 else Vector((1.0 if sd == ".L" else -1.0, 0.0, 0.0))
                            p4 = p3 + d * max(0.012, (p3 - p2).length * 0.75)
                    else:
                        p3 = Vector(chain[new_start + 1]["tail"])
                        if tip_pos is not None and (tip_pos - p2).length >= 0.008:
                            p3 = tip_pos
                        d = (p3 - p2).normalized() if (p3 - p2).length > 1e-5 else Vector((1.0 if sd == ".L" else -1.0, 0.0, 0.0))
                        p4 = p3 + d * max(0.012, (p3 - p2).length * 0.75)

                    _apply_finger_joint_positions(ebs, rig_obj.data, fn, sd, p1, p2, p3, p4)
                    entry["window_start"] = new_start
                    snap_dirty = True
                    exact_jobs.append((fn, sd, chain, cur_start, new_start))
                    used_exact = True
                    count += 1

            if not used_exact:
                eb1 = ebs.get(f"DEF-{fn}.01{sd}") or ebs.get(f"{fn}.01{sd}")
                eb2 = ebs.get(f"DEF-{fn}.02{sd}") or ebs.get(f"{fn}.02{sd}")
                eb3 = ebs.get(f"DEF-{fn}.03{sd}") or ebs.get(f"{fn}.03{sd}")
                if eb1 is None or eb2 is None or eb3 is None:
                    continue
                p1_c, p2_c, p3_c, p4_c = eb1.head.copy(), eb2.head.copy(), eb3.head.copy(), eb3.tail.copy()
                if step > 0:
                    # Outward (+1): shift joints toward tip using mesh extent when available
                    d3 = (p4_c - p3_c).normalized() if (p4_c - p3_c).length > 1e-5 else (p3_c - p2_c).normalized()
                    seg3_len = max(0.008, (p4_c - p3_c).length)
                    p4_new = p4_c + d3 * (seg3_len * 0.78)
                    if mesh_obj is not None:
                        vg3 = mesh_obj.vertex_groups.get(f"DEF-{fn}.03{sd}")
                        if vg3 is not None:
                            arm_from_mesh = rig_obj.matrix_world.inverted() @ mesh_obj.matrix_world
                            max_t = (p4_c - p3_c).length
                            for v in mesh_obj.data.vertices:
                                if any(g.group == vg3.index and g.weight > 0.2 for g in v.groups):
                                    t = (arm_from_mesh @ v.co - p3_c).dot(d3)
                                    if t > max_t:
                                        max_t = t
                            if max_t > (p4_c - p3_c).length * 1.05:
                                p4_new = p3_c + d3 * max_t
                    p1_n, p2_n, p3_n, p4_n = p2_c, p3_c, p4_c, p4_new
                else:
                    # Inward (-1): insert proximal joint into palm and drop distal
                    palm_prefix = FINGER_TO_PALM.get(fn)
                    peb = ebs.get(f"DEF-{palm_prefix}{sd}") if palm_prefix else None
                    if peb is not None and (p1_c - peb.head).length > 0.01:
                        p0_in = peb.head.lerp(p1_c, 0.45)
                    else:
                        d1 = (p2_c - p1_c).normalized() if (p2_c - p1_c).length > 1e-5 else Vector((1.0 if sd == ".L" else -1.0, 0.0, 0.0))
                        p0_in = p1_c - d1 * max(0.012, (p2_c - p1_c).length * 0.85)
                    p1_n, p2_n, p3_n, p4_n = p0_in, p1_c, p2_c, p3_c

                _apply_finger_joint_positions(ebs, rig_obj.data, fn, sd, p1_n, p2_n, p3_n, p4_n)
                geom_jobs.append((fn, sd, p1_n, p2_n, p3_n, p4_n))
                count += 1
    finally:
        _restore_mode(rig_obj, "OBJECT" if prev_mode == "OBJECT" else prev_mode)

    for fn, sd in targets:
        _reset_stretch_to_constraints(rig_obj, fn, sd)

    if snap_dirty:
        _encode_finger_snapshot(rig_obj, snapshot)

    if reweight and mesh_obj is not None:
        for fn, sd, chain, old_s, new_s in exact_jobs:
            _restore_exact_chain_weights(rig_obj, mesh_obj, fn, sd, chain, old_s, new_s)
        for fn, sd, p1_n, p2_n, p3_n, p4_n in geom_jobs:
            _reweight_finger_geometric(rig_obj, mesh_obj, fn, sd, p1_n, p2_n, p3_n, p4_n, include_proximal_hand=(step < 0))

    context.view_layer.update()
    if exact_jobs and not geom_jobs:
        mode_lbl = "exact"
    elif geom_jobs and not exact_jobs:
        mode_lbl = "geometric"
    elif exact_jobs and geom_jobs:
        mode_lbl = "mixed"
    else:
        mode_lbl = "none"
    return count, mode_lbl


def enter_edit_finger_joints(
    context: bpy.types.Context,
    rig_obj: bpy.types.Object,
    targets: list[tuple[str, str]],
) -> int:
    """Reveal finger detail controls, enter Edit mode, and select only f_*.01..03 control bones."""
    if not targets:
        return 0
    _ensure_rig_active(context, rig_obj)

    if hasattr(rig_obj.data, "collections"):
        for col_name in ("Fingers (Detail)", "Fingers"):
            col = rig_obj.data.collections.get(col_name)
            if col is not None:
                col.is_visible = True

    if rig_obj.mode != "EDIT":
        bpy.ops.object.mode_set(mode="EDIT")

    ebs = rig_obj.data.edit_bones
    for eb in ebs:
        eb.select = False
        eb.select_head = False
        eb.select_tail = False

    selected_count = 0
    first_eb = None
    for fn, sd in targets:
        for idx in (1, 2, 3):
            eb = ebs.get(f"{fn}.0{idx}{sd}")
            if eb is not None:
                eb.select = True
                eb.select_head = True
                eb.select_tail = True
                if first_eb is None:
                    first_eb = eb
                selected_count += 1
    if first_eb is not None:
        ebs.active = first_eb
    return selected_count


def sync_finger_joints_from_controls(
    context: bpy.types.Context,
    rig_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object | None,
    targets: list[tuple[str, str]],
    mirror_lr: bool = True,
    reweight: bool = True,
) -> int:
    """Sync all 17 Rigify bones (+ optional L↔R mirror & mesh weights) from edited f_*.01..03 controls."""
    if not targets:
        return 0
    _ensure_rig_active(context, rig_obj)

    sync_jobs: list[tuple[str, str, Vector, Vector, Vector, Vector]] = []
    try:
        if rig_obj.mode != "EDIT":
            bpy.ops.object.mode_set(mode="EDIT")
        ebs = rig_obj.data.edit_bones

        # Read edited positions & displacement per (fn, sd)
        extracted: dict[tuple[str, str], tuple[Vector, Vector, Vector, Vector, float]] = {}
        for fn, sd in targets:
            eb1 = ebs.get(f"{fn}.01{sd}")
            eb2 = ebs.get(f"{fn}.02{sd}")
            eb3 = ebs.get(f"{fn}.03{sd}")
            if eb1 is None or eb2 is None or eb3 is None:
                continue
            org1 = ebs.get(f"ORG-{fn}.01{sd}") or eb1
            org2 = ebs.get(f"ORG-{fn}.02{sd}") or eb2
            org3 = ebs.get(f"ORG-{fn}.03{sd}") or eb3
            eb_tip = ebs.get(f"{fn}.01{sd}.001")

            p1 = eb1.head.copy()
            p2 = eb2.head.copy() if (eb2.head - org2.head).length >= (eb1.tail - org1.tail).length else eb1.tail.copy()
            p3 = eb3.head.copy() if (eb3.head - org3.head).length >= (eb2.tail - org2.tail).length else eb2.tail.copy()
            if eb_tip is not None and (eb_tip.head - org3.tail).length > (eb3.tail - org3.tail).length + 1e-5:
                p4 = eb_tip.head.copy()
            else:
                p4 = eb3.tail.copy()

            disp = (
                (p1 - org1.head).length
                + (p2 - org2.head).length
                + (p3 - org3.head).length
                + (p4 - org3.tail).length
            )
            extracted[(fn, sd)] = (p1, p2, p3, p4, disp)

        def _mx(v: Vector) -> Vector:
            return Vector((-v.x, v.y, v.z))

        # Symmetric mirror from whichever side was moved more
        if mirror_lr:
            fnames = sorted({fn for fn, _sd in extracted})
            for fn in fnames:
                kl, kr = (fn, ".L"), (fn, ".R")
                if kl in extracted and kr in extracted:
                    dl, dr = extracted[kl][4], extracted[kr][4]
                    if dl > dr + 1e-4:
                        p1, p2, p3, p4, _ = extracted[kl]
                        extracted[kr] = (_mx(p1), _mx(p2), _mx(p3), _mx(p4), dl)
                    elif dr > dl + 1e-4:
                        p1, p2, p3, p4, _ = extracted[kr]
                        extracted[kl] = (_mx(p1), _mx(p2), _mx(p3), _mx(p4), dr)

        for (fn, sd), (p1, p2, p3, p4, _disp) in extracted.items():
            _apply_finger_joint_positions(ebs, rig_obj.data, fn, sd, p1, p2, p3, p4)
            sync_jobs.append((fn, sd, p1, p2, p3, p4))
    finally:
        _restore_mode(rig_obj, "POSE")

    for fn, sd, _p1, _p2, _p3, _p4 in sync_jobs:
        _reset_stretch_to_constraints(rig_obj, fn, sd)

    if reweight and mesh_obj is not None:
        for fn, sd, p1, p2, p3, p4 in sync_jobs:
            _reweight_finger_geometric(rig_obj, mesh_obj, fn, sd, p1, p2, p3, p4, include_proximal_hand=True)

    context.view_layer.update()
    return len(sync_jobs)


def toggle_test_finger_curl(
    context: bpy.types.Context,
    rig_obj: bpy.types.Object,
    targets: list[tuple[str, str]],
    curl_scale: float = 0.65,
    reset_only: bool = False,
) -> bool:
    """Toggle Pose-mode test curl preview (f_*.01_master.scale.y = 0.65 vs 1.0). Returns True if curled."""
    if not targets:
        return False
    _ensure_rig_active(context, rig_obj)
    if rig_obj.mode != "POSE":
        bpy.ops.object.mode_set(mode="POSE")

    pbs = rig_obj.pose.bones
    is_curled = any(
        (pb := pbs.get(f"{fn}.01_master{sd}")) is not None and pb.scale.y < 0.92
        for fn, sd in targets
    )
    do_reset = reset_only or is_curled

    for fn, sd in targets:
        pm = pbs.get(f"{fn}.01_master{sd}")
        if pm is not None:
            pm.scale = (1.0, 1.0 if do_reset else curl_scale, 1.0)
            if do_reset:
                pm.rotation_euler = (0.0, 0.0, 0.0)
                pm.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        if do_reset:
            for idx in (1, 2, 3):
                pb = pbs.get(f"{fn}.0{idx}{sd}")
                if pb is not None:
                    pb.scale = (1.0, 1.0, 1.0)
                    pb.rotation_euler = (0.0, 0.0, 0.0)
                    pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)

    context.view_layer.update()
    return not do_reset
