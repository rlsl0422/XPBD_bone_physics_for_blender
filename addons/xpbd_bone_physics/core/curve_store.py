"""Persistent Blender CurveMapping storage & live edit sync for XPBD group profiles."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import bpy

from .math_utils import clamp, sample_curve4


CURVE_ATTRS: Tuple[str, ...] = ("radius_curve", "mass_curve", "pose_stiffness_curve")

_CURVE_BOUNDS: Dict[str, Tuple[float, float, float, float]] = {
    "radius_curve": (0.0, 1.0, 0.0, 1.0),
    "mass_curve": (0.0, 1.0, 0.0, 1.0),
    "pose_stiffness_curve": (0.0, 1.0, 0.0, 1.0),
}

_CURVE_PRESET_POINTS: Dict[str, List[Tuple[float, float]]] = {
    "FLAT": [(0.0, 1.0), (1.0, 1.0)],
    "TAPER_TIP": [(0.0, 1.0), (0.33, 0.85), (0.67, 0.68), (1.0, 0.45)],
    "FLARE_HEM": [(0.0, 0.37), (0.45, 0.60), (0.75, 0.82), (1.0, 1.0)],
    "ROOT_STIFF": [(0.0, 1.0), (0.35, 0.42), (0.70, 0.18), (1.0, 0.08)],
    "TIP_HEAVY": [(0.0, 0.44), (0.33, 0.58), (0.67, 0.80), (1.0, 1.0)],
    "BELL": [(0.0, 0.60), (0.33, 1.0), (0.67, 1.0), (1.0, 0.60)],
}

_LAST_CURVE_SIGS: Dict[int, tuple] = {}


def _node_key_name(group_name: str, curve_attr: str) -> str:
    return f"{group_name}::{curve_attr}"[:60]


def _points_from_curve4(curve4_pg) -> List[Tuple[float, float]]:
    if curve4_pg is None:
        return [(0.0, 1.0), (1.0, 1.0)]
    t1 = clamp(float(curve4_pg.t1), 0.02, 0.96)
    t2 = clamp(float(curve4_pg.t2), t1 + 0.01, 0.98)
    pts = [
        (0.0, float(curve4_pg.p0)),
        (t1, float(curve4_pg.p1)),
        (t2, float(curve4_pg.p2)),
        (1.0, float(curve4_pg.p3)),
    ]
    return pts


def _enforce_curve_bounds(node, force_reset_view: bool = False) -> bool:
    """Clamp a CurveMapping node strictly to [0, 1] x [0, 1] and prevent spline overshoot."""
    if node is None or not hasattr(node, "mapping"):
        return False
    cm = node.mapping
    xmin, xmax, ymin, ymax = (0.0, 1.0, 0.0, 1.0)
    changed = False

    if (
        not cm.use_clip
        or abs(float(cm.clip_min_x) - xmin) > 1e-6
        or abs(float(cm.clip_max_x) - xmax) > 1e-6
        or abs(float(cm.clip_min_y) - ymin) > 1e-6
        or abs(float(cm.clip_max_y) - ymax) > 1e-6
    ):
        cm.use_clip = True
        cm.clip_min_x = xmin
        cm.clip_max_x = xmax
        cm.clip_min_y = ymin
        cm.clip_max_y = ymax
        changed = True

    if cm.curves:
        curve = cm.curves[0]
        for pt in curve.points:
            px = float(pt.location.x)
            py = float(pt.location.y)
            cx = clamp(px, xmin, xmax)
            cy = clamp(py, ymin, ymax)
            out_of_range = abs(cx - px) > 1e-6 or abs(cy - py) > 1e-6
            if out_of_range:
                pt.location = (cx, cy)
                changed = True
            if pt.handle_type == "AUTO" and (out_of_range or cy >= 0.95 or cy <= 0.05):
                pt.handle_type = "AUTO_CLAMPED"
                changed = True

    if changed or force_reset_view:
        cm.update()
        cm.reset_view()
    return changed


def enforce_all_curve_bounds(arm_obj) -> bool:
    """Ensure all ShaderNodeFloatCurve nodes on arm_obj stay strictly within [0, 1] x [0, 1]."""
    if arm_obj is None or not hasattr(arm_obj, "xpbd_bone_physics"):
        return False
    sim_pg = arm_obj.xpbd_bone_physics
    nt = getattr(sim_pg, "curve_node_tree", None)
    if nt is None or not hasattr(nt, "nodes"):
        return False
    any_changed = False
    for node in nt.nodes:
        if getattr(node, "bl_idname", "") != "ShaderNodeFloatCurve":
            continue
        if _enforce_curve_bounds(node):
            any_changed = True
    return any_changed


def _apply_points_to_node(node, curve_attr: str, points: Sequence[Tuple[float, float]]) -> None:
    if node is None or not hasattr(node, "mapping"):
        return
    cm = node.mapping
    xmin, xmax, ymin, ymax = _CURVE_BOUNDS.get(curve_attr, (0.0, 1.0, 0.0, 1.0))

    cm.use_clip = True
    cm.clip_min_x = xmin
    cm.clip_max_x = xmax
    cm.clip_min_y = ymin
    cm.clip_max_y = ymax

    if not cm.curves:
        return
    curve = cm.curves[0]
    pts_sorted = sorted(
        [(clamp(float(x), xmin, xmax), clamp(float(y), ymin, ymax)) for x, y in points],
        key=lambda p: p[0],
    )
    if len(pts_sorted) < 2:
        pts_sorted = [(0.0, 1.0), (1.0, 1.0)]

    while len(curve.points) > 2:
        curve.points.remove(curve.points[-1])

    curve.points[0].location = pts_sorted[0]
    curve.points[0].handle_type = "AUTO_CLAMPED"
    curve.points[1].location = pts_sorted[-1]
    curve.points[1].handle_type = "AUTO_CLAMPED"
    for x, y in pts_sorted[1:-1]:
        pt = curve.points.new(x, y)
        pt.handle_type = "AUTO_CLAMPED"
    cm.update()
    cm.reset_view()


def _find_node(nt, group_name: str, curve_attr: str):
    if nt is None or not group_name:
        return None
    fallback_name = _node_key_name(group_name, curve_attr)
    for node in nt.nodes:
        if getattr(node, "bl_idname", "") != "ShaderNodeFloatCurve":
            continue
        if node.get("xpbd_group") == group_name and node.get("xpbd_attr") == curve_attr:
            return node
        if node.name == fallback_name and "xpbd_group" not in node:
            return node
    return None


def ensure_curve_tree(arm_obj):
    """Return or create the hidden ShaderNodeTree storing .blend-persistent group curves."""
    if arm_obj is None or not hasattr(arm_obj, "xpbd_bone_physics"):
        return None
    sim_pg = arm_obj.xpbd_bone_physics
    nt = getattr(sim_pg, "curve_node_tree", None)
    if nt is not None and getattr(nt, "bl_idname", "") == "ShaderNodeTree":
        return nt
    tree_name = f".XPBD_Curves_{arm_obj.name}"[:60]
    nt = bpy.data.node_groups.new(tree_name, "ShaderNodeTree")
    sim_pg.curve_node_tree = nt
    return nt


def get_group_curve_node(arm_obj, group_name: str, curve_attr: str):
    """Read-only lookup of a group's ShaderNodeFloatCurve (safe inside UILayout.draw)."""
    if arm_obj is None or not hasattr(arm_obj, "xpbd_bone_physics") or not group_name:
        return None
    sim_pg = arm_obj.xpbd_bone_physics
    nt = getattr(sim_pg, "curve_node_tree", None)
    return _find_node(nt, group_name, curve_attr)


def ensure_group_curve_node(arm_obj, group_name: str, curve_attr: str, fallback_curve4=None):
    """Return existing ShaderNodeFloatCurve for (group_name, curve_attr) or create & seed it."""
    if arm_obj is None or not group_name:
        return None
    nt = ensure_curve_tree(arm_obj)
    if nt is None:
        return None
    existing = _find_node(nt, group_name, curve_attr)
    if existing is not None:
        _enforce_curve_bounds(existing)
        return existing
    node = nt.nodes.new("ShaderNodeFloatCurve")
    node.name = _node_key_name(group_name, curve_attr)
    node.label = f"{group_name}: {curve_attr}"
    node["xpbd_group"] = str(group_name)
    node["xpbd_attr"] = str(curve_attr)
    pts = _points_from_curve4(fallback_curve4)
    _apply_points_to_node(node, curve_attr, pts)
    return node


def sync_curve4_to_node(arm_obj, group_name: str, curve_attr: str, curve4_pg) -> None:
    """Sync a ChainConfig Curve4 PropertyGroup into the corresponding CurveMapping node."""
    if not group_name or curve4_pg is None:
        return
    node = ensure_group_curve_node(arm_obj, group_name, curve_attr, fallback_curve4=curve4_pg)
    if node is not None:
        _apply_points_to_node(node, curve_attr, _points_from_curve4(curve4_pg))


def ensure_all_group_curves(arm_obj, record_sig: bool = True) -> None:
    """Ensure interactive CurveMapping nodes exist for every chain group on arm_obj."""
    if arm_obj is None or not hasattr(arm_obj, "xpbd_bone_physics"):
        return
    sim_pg = arm_obj.xpbd_bone_physics
    reps: Dict[str, object] = {}
    for ch in sim_pg.chains:
        cg = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
        if cg not in reps:
            reps[cg] = ch
    for gname, rep in reps.items():
        for cattr in CURVE_ATTRS:
            c4 = getattr(rep, cattr, None)
            ensure_group_curve_node(arm_obj, gname, cattr, fallback_curve4=c4)
    if record_sig:
        record_curve_signature(arm_obj)


def evaluate_group_curve(
    arm_obj, group_name: str, curve_attr: str, t: float, fallback_curve4=None, default: float = 1.0
) -> float:
    """Evaluate user-drawn CurveMapping at normalized chain depth t in [0, 1]."""
    tc = clamp(float(t), 0.0, 1.0)
    node = get_group_curve_node(arm_obj, group_name, curve_attr)
    if node is not None and hasattr(node, "mapping") and len(node.mapping.curves) > 0:
        cm = node.mapping
        cm.update()
        val = float(cm.evaluate(cm.curves[0], tc))
        return clamp(val, 0.0, 1.0)
    if fallback_curve4 is not None:
        return clamp(sample_curve4(fallback_curve4, tc, min_val=0.0), 0.0, 1.0)
    return clamp(float(default), 0.0, 1.0)


def apply_preset_to_curve_node(arm_obj, group_name: str, curve_attr: str, preset: str, curve4_list=()) -> None:
    """Apply a named preset cleanly to both ChainConfig Curve4 entries and the visual CurveMapping."""
    pts = _CURVE_PRESET_POINTS.get(preset, _CURVE_PRESET_POINTS["FLAT"])
    c4_presets: Dict[str, Tuple[float, float, float, float, float, float]] = {
        "FLAT": (1.0, 1.0, 1.0, 1.0, 0.33, 0.67),
        "TAPER_TIP": (1.0, 0.85, 0.68, 0.45, 0.33, 0.67),
        "FLARE_HEM": (0.37, 0.60, 0.82, 1.0, 0.45, 0.75),
        "ROOT_STIFF": (1.0, 0.42, 0.18, 0.08, 0.35, 0.70),
        "TIP_HEAVY": (0.44, 0.58, 0.80, 1.0, 0.33, 0.67),
        "BELL": (0.60, 1.0, 1.0, 0.60, 0.33, 0.67),
    }
    vals = c4_presets.get(preset, c4_presets["FLAT"])
    for c4 in curve4_list:
        if c4 is None:
            continue
        c4.enabled = True
        c4.p0, c4.p1, c4.p2, c4.p3, c4.t1, c4.t2 = vals
    if arm_obj is not None and group_name:
        node = ensure_group_curve_node(arm_obj, group_name, curve_attr)
        if node is not None:
            _apply_points_to_node(node, curve_attr, pts)
        record_curve_signature(arm_obj)


def rename_group_curve_nodes(arm_obj, old_name: str, new_name: str) -> None:
    """Reassign CurveMapping nodes when a chain group is renamed."""
    if arm_obj is None or not old_name or not new_name or old_name == new_name:
        return
    sim_pg = getattr(arm_obj, "xpbd_bone_physics", None)
    nt = getattr(sim_pg, "curve_node_tree", None) if sim_pg else None
    if nt is None:
        return
    for cattr in CURVE_ATTRS:
        node = _find_node(nt, old_name, cattr)
        if node is not None:
            node["xpbd_group"] = str(new_name)
            node.name = _node_key_name(new_name, cattr)
            node.label = f"{new_name}: {cattr}"
    record_curve_signature(arm_obj)


def copy_group_curve_nodes(arm_obj, src_group: str, dst_group: str, overwrite: bool = False) -> None:
    """Duplicate visual curve control points from src_group to dst_group when splitting a group."""
    if arm_obj is None or not src_group or not dst_group or src_group == dst_group:
        return
    for cattr in CURVE_ATTRS:
        src_node = get_group_curve_node(arm_obj, src_group, cattr)
        if src_node is None or not src_node.mapping.curves:
            continue
        existing_dst = get_group_curve_node(arm_obj, dst_group, cattr)
        if existing_dst is not None and not overwrite:
            continue
        pts = [(float(p.location.x), float(p.location.y)) for p in src_node.mapping.curves[0].points]
        dst_node = ensure_group_curve_node(arm_obj, dst_group, cattr)
        if dst_node is not None:
            _apply_points_to_node(dst_node, cattr, pts)
    record_curve_signature(arm_obj)


def _compute_curve_tree_sig(arm_obj) -> Optional[tuple]:
    if arm_obj is None or not hasattr(arm_obj, "xpbd_bone_physics"):
        return None
    sim_pg = arm_obj.xpbd_bone_physics
    nt = getattr(sim_pg, "curve_node_tree", None)
    if nt is None or not hasattr(nt, "nodes"):
        return None
    items = []
    for node in nt.nodes:
        if getattr(node, "bl_idname", "") != "ShaderNodeFloatCurve":
            continue
        if not node.mapping.curves:
            continue
        c = node.mapping.curves[0]
        pts = tuple((round(float(p.location.x), 4), round(float(p.location.y), 4), str(p.handle_type)) for p in c.points)
        items.append((str(node.get("xpbd_group", node.name)), str(node.get("xpbd_attr", "")), pts))
    items.sort()
    return tuple(items)


def record_curve_signature(arm_obj) -> None:
    sig = _compute_curve_tree_sig(arm_obj)
    if sig is not None:
        _LAST_CURVE_SIGS[int(arm_obj.session_uid)] = sig


def check_and_sync_curve_edits(arm_obj) -> bool:
    """Detect user edits inside CurveMapping UI and mark simulation topology dirty."""
    enforce_all_curve_bounds(arm_obj)
    sig = _compute_curve_tree_sig(arm_obj)
    if sig is None:
        return False
    uid = int(arm_obj.session_uid)
    prev = _LAST_CURVE_SIGS.get(uid)
    if prev is None:
        _LAST_CURVE_SIGS[uid] = sig
        return False
    if sig != prev:
        _LAST_CURVE_SIGS[uid] = sig
        from .manager import SimulationManager

        SimulationManager.get_instance().mark_topology_dirty(arm_obj)
        return True
    return False
