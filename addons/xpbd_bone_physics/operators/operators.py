"""Operators for XPBD Bone Physics setup, cross-linking, colliders, live control, and baking."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Set, Tuple

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from bpy.types import Operator
from bpy_extras import view3d_utils
from mathutils import Euler, Matrix, Vector

from ..core.auto_setup import (
    add_chain_from_root_bone,
    auto_generate_cross_links_angular,
    auto_generate_cross_links_nearest,
    auto_generate_humanoid_colliders,
    expand_chain_bones,
    is_helper_bone_name,
    mirror_collider_lr,
    run_one_click_setup,
    smart_detect_physics_chains,
)
from ..core.bake import bake_armature_physics, clear_baked_physics_keyframes
from ..core.curve_store import (
    CURVE_ATTRS,
    apply_preset_to_curve_node,
    copy_group_curve_nodes,
    ensure_all_group_curves,
    rename_group_curve_nodes,
    sync_curve4_to_node,
)
from ..core.manager import SimulationManager
from ..core.math_utils import clamp, quat_from_to
from ..core.pattern_autofill import build_pattern_sync_plan
from ..core.presets import apply_chain_preset
from ..properties import (
    CHAIN_SHAPE_ITEMS,
    PRESET_ITEMS,
    ensure_layer_names,
    refresh_groups_cache,
    set_syncing_ui,
    sync_group_tuner_from_active_group,
)
from ..viewport.edit_gizmos import pick_collider_by_ray


def _active_armature(context):
    obj = getattr(context, "active_object", None)
    if obj is not None and obj.type == "ARMATURE":
        return obj
    return None


def _active_sim_object(context):
    """Return active Armature OR standalone XPBD Cloth Mesh object."""
    obj = getattr(context, "active_object", None)
    if obj is None:
        return None
    if obj.type == "ARMATURE":
        return obj
    if obj.type == "MESH" and hasattr(obj, "xpbd_bone_physics") and obj.xpbd_bone_physics.is_standalone_cloth:
        return obj
    return None


def find_linked_armature(obj):
    """Resolve an Armature object from obj itself, Armature modifiers, find_armature(), or parent chain."""
    if obj is None:
        return None
    if getattr(obj, "type", None) == "ARMATURE":
        return obj
    finder = getattr(obj, "find_armature", None)
    if callable(finder):
        try:
            arm = finder()
            if arm is not None and getattr(arm, "type", None) == "ARMATURE":
                return arm
        except Exception:
            pass
    for mod in getattr(obj, "modifiers", ()) or ():
        if getattr(mod, "type", None) == "ARMATURE":
            tgt = getattr(mod, "object", None)
            if tgt is not None and getattr(tgt, "type", None) == "ARMATURE":
                return tgt
    cur = getattr(obj, "parent", None)
    while cur is not None:
        if getattr(cur, "type", None) == "ARMATURE":
            return cur
        cur = getattr(cur, "parent", None)
    return None


def _active_bone_name(context, arm_obj) -> str:
    if arm_obj is None:
        return ""
    pb = getattr(context, "active_pose_bone", None)
    if pb is not None and pb.id_data == arm_obj:
        return pb.name
    b = getattr(arm_obj.data.bones, "active", None)
    if b is not None:
        return b.name
    return ""


def _group_chain_indices(arm_obj, group_name: str) -> List[int]:
    if not group_name:
        return []
    sim_pg = arm_obj.xpbd_bone_physics
    res: List[int] = []
    for i, ch in enumerate(sim_pg.chains):
        cg = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
        if cg == group_name:
            res.append(i)
    return res


def _group_bone_set(arm_obj, group_name: str) -> Set[str]:
    sim_pg = arm_obj.xpbd_bone_physics
    arm_data = arm_obj.data
    res: Set[str] = set()
    for idx in _group_chain_indices(arm_obj, group_name):
        ch = sim_pg.chains[idx]
        for bn in expand_chain_bones(arm_data, ch.root_bone, ch.end_bone):
            res.add(bn)
    return res


def _select_group_by_name(sim_pg, gname: str) -> None:
    for i, g in enumerate(sim_pg.groups):
        if g.name == gname:
            sim_pg.active_group_index = i
            return


def _rebuild_and_redraw(context, arm_obj, preserve_state: bool = True) -> None:
    mgr = SimulationManager.get_instance()
    sess = mgr.get_or_create_session(arm_obj)
    sess.topology_dirty = True
    sess.ensure_built(arm_obj, preserve_state=preserve_state)
    mgr.tag_redraw(context)


_EXISTING_GROUPS_ENUM_CACHE: List[Tuple[str, str, str]] = [("Misc", "Misc", "Default Misc group")]


def _enum_existing_groups(_self, context):
    """Dynamic EnumProperty callback returning read-only current chain group names."""
    global _EXISTING_GROUPS_ENUM_CACHE
    ctx = context if context is not None else bpy.context
    arm = _active_armature(ctx)
    items: List[Tuple[str, str, str]] = []
    seen: Set[str] = set()
    if arm is not None and hasattr(arm, "xpbd_bone_physics"):
        sim_pg = arm.xpbd_bone_physics
        for g in sim_pg.groups:
            if g.name and g.name not in seen:
                seen.add(g.name)
                info = f"{g.chain_count}ch" if g.chain_count else ""
                items.append((g.name, g.name, info))
        for ch in sim_pg.chains:
            cg = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
            if cg not in seen:
                seen.add(cg)
                items.append((cg, cg, ""))
    if not items:
        items = [("Misc", "Misc", "Default Misc group")]
    _EXISTING_GROUPS_ENUM_CACHE = items
    return _EXISTING_GROUPS_ENUM_CACHE


def _selected_pose_bone_names(arm_obj, allow_object_mode: bool = False) -> Set[str]:
    """Collect selected bone names in Pose or Edit mode (optionally from Pose selection in Object mode)."""
    res: Set[str] = set()
    if arm_obj is None:
        return res
    mode = getattr(arm_obj, "mode", "OBJECT")
    if mode == "EDIT" and getattr(arm_obj.data, "edit_bones", None):
        for eb in arm_obj.data.edit_bones:
            if getattr(eb, "select", False):
                res.add(eb.name)
        return res
    if mode == "POSE" or allow_object_mode:
        pose = getattr(arm_obj, "pose", None)
        if pose is not None:
            for pb in pose.bones:
                if getattr(pb, "select", False):
                    res.add(pb.name)
    return res


def find_chains_matching_bones(arm_obj, sim_pg, bone_names: Set[str], sess=None) -> Set[int]:
    """Return chain indices whose bones intersect bone_names, using fast session lookup when available."""
    matched: Set[int] = set()
    if arm_obj is None or not bone_names:
        return matched
    has_disabled = False
    if sess is not None and getattr(sess, "mapped_bodies", None):
        n_bodies = len(sess.mapped_bodies)
        b2b = sess.bone_to_body
        for bn in bone_names:
            bidx = b2b.get(bn)
            if bidx is not None and 0 <= bidx < n_bodies:
                cidx = sess.mapped_bodies[bidx].chain_idx
                if cidx >= 0:
                    matched.add(cidx)
        for ch in sim_pg.chains:
            if not ch.enabled:
                has_disabled = True
                break
        if not has_disabled:
            return matched

    arm_data = arm_obj.data
    for i, ch in enumerate(sim_pg.chains):
        if i in matched:
            continue
        if sess is not None and getattr(sess, "mapped_bodies", None) and ch.enabled:
            continue
        if not ch.root_bone:
            continue
        for bn in expand_chain_bones(arm_data, ch.root_bone, ch.end_bone):
            if bn in bone_names:
                matched.add(i)
                break
    return matched


def collect_batch_chain_indices(
    context, arm_obj, include_pose: bool = True, fallback_active: bool = True, sess=None
) -> Tuple[List[int], int, int]:
    """Return (sorted_chain_indices, ui_checked_count, pose_matched_count)."""
    if arm_obj is None or not hasattr(arm_obj, "xpbd_bone_physics"):
        return ([], 0, 0)
    sim_pg = arm_obj.xpbd_bone_physics
    checked: Set[int] = {i for i, ch in enumerate(sim_pg.chains) if getattr(ch, "ui_selected", False)}
    pose_matched: Set[int] = set()
    if include_pose and getattr(arm_obj, "mode", "OBJECT") in ("POSE", "EDIT"):
        if sess is None:
            sess = SimulationManager.get_instance().get_session(arm_obj)
        sel_bones = _selected_pose_bone_names(arm_obj, allow_object_mode=False)
        if sel_bones:
            pose_matched = find_chains_matching_bones(arm_obj, sim_pg, sel_bones, sess=sess)
    union = checked | pose_matched
    if not union and fallback_active:
        aci = int(getattr(sim_pg, "active_chain_index", -1))
        if 0 <= aci < len(sim_pg.chains):
            union.add(aci)
    return (sorted(union), len(checked), len(pose_matched))


_CHAIN_GROUP_TUNING_ATTRS = (
    "shape_type",
    "shape_orientation_mode",
    "shape_rotation_offset_deg",
    "writeback_mode",
    "root_mode",
    "body_mode",
    "mass",
    "radius",
    "box_size",
    "corner_radius",
    "pose_stiffness",
    "positional_compliance",
    "angular_compliance",
    "joint_damping",
    "linear_drag",
    "angular_drag",
    "gravity_scale",
    "wind_scale",
    "aero_drag",
    "aero_lift",
    "bend_stiffness",
    "cloth_ring_bend_stiffness",
    "cloth_compress_softness",
    "wind_phase_spread",
    "hair_clump_cohesion",
    "neighbor_link_anchor_mode",
    "capsule_fit_mode",
    "capsule_length_scale",
    "capsule_length",
    "enable_tether",
    "tether_max_stretch",
    "tether_compliance",
    "joint_type",
    "enable_swing_limit",
    "swing_limit_deg_x",
    "swing_limit_deg_z",
    "enable_twist_limit",
    "twist_min_deg",
    "twist_max_deg",
    "collision_layer",
    "collision_mask",
    "enable_self_collision",
    "friction",
    "restitution",
)
_CHAIN_EXTRA_SNAPSHOT_ATTRS = ("bone_axis", "extend_end_bone", "end_bone_length", "enabled")
_CHAIN_CURVE_ATTRS = ("mass_curve", "radius_curve", "pose_stiffness_curve")


def _copy_chain_group_tuning(src_ch, dst_ch) -> None:
    """Copy group-level shape, physics, limits, collision, and curve tuning from src_ch to dst_ch."""
    for attr in _CHAIN_GROUP_TUNING_ATTRS:
        setattr(dst_ch, attr, getattr(src_ch, attr))
    for cname in _CHAIN_CURVE_ATTRS:
        src_c = getattr(src_ch, cname)
        dst_c = getattr(dst_ch, cname)
        dst_c.enabled = src_c.enabled
        dst_c.p0 = src_c.p0
        dst_c.p1 = src_c.p1
        dst_c.p2 = src_c.p2
        dst_c.p3 = src_c.p3
        dst_c.t1 = src_c.t1
        dst_c.t2 = src_c.t2


def _snapshot_chain_tuning(src_ch) -> Dict[str, Any]:
    """Capture a plain-Python snapshot of src_ch tuning safe across CollectionProperty mutations."""
    attrs: Dict[str, Any] = {}
    for attr in (*_CHAIN_GROUP_TUNING_ATTRS, *_CHAIN_EXTRA_SNAPSHOT_ATTRS):
        val = getattr(src_ch, attr)
        if attr in ("box_size", "shape_rotation_offset_deg"):
            val = tuple(val)
        attrs[attr] = val
    curves: Dict[str, Tuple[bool, float, float, float, float, float, float]] = {}
    for cname in _CHAIN_CURVE_ATTRS:
        sc = getattr(src_ch, cname)
        curves[cname] = (bool(sc.enabled), float(sc.p0), float(sc.p1), float(sc.p2), float(sc.p3), float(sc.t1), float(sc.t2))
    return {"attrs": attrs, "curves": curves}


def _apply_chain_tuning_snapshot(snap: Dict[str, Any], dst_ch) -> None:
    """Apply a previously captured chain tuning snapshot onto dst_ch."""
    for attr, val in snap["attrs"].items():
        setattr(dst_ch, attr, val)
    for cname, vals in snap["curves"].items():
        dc = getattr(dst_ch, cname)
        dc.enabled, dc.p0, dc.p1, dc.p2, dc.p3, dc.t1, dc.t2 = vals


def _count_group_links_by_bones(sim_pg, bone_set: Set[str]) -> int:
    """Count neighbor links touching any bone in bone_set."""
    if not bone_set:
        return 0
    return sum(1 for nl in sim_pg.neighbor_links if nl.bone_a in bone_set or nl.bone_b in bone_set)


def _group_bones_with_endpoints(arm_obj, group_name: str) -> Set[str]:
    """Collect expanded bones plus explicit root/end names (including broken paths) for group_name."""
    bones = _group_bone_set(arm_obj, group_name)
    sim_pg = arm_obj.xpbd_bone_physics
    for idx in _group_chain_indices(arm_obj, group_name):
        ch = sim_pg.chains[idx]
        if ch.root_bone:
            bones.add(ch.root_bone)
        if ch.end_bone:
            bones.add(ch.end_bone)
    return bones


def _first_group_chain(sim_pg, group_name: str):
    """Return the first ChainConfig belonging to group_name, or None."""
    if not group_name:
        return None
    for ch in sim_pg.chains:
        cg = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
        if cg == group_name:
            return ch
    return None


def _highest_root_bones(arm_data, selected: Set[str]) -> List[str]:
    """Filter selected bone names to highest-level roots (excluding descendants of selected ancestors)."""
    roots: List[str] = []
    for bone in arm_data.bones:
        if bone.name not in selected:
            continue
        has_sel_anc = False
        p = bone.parent
        while p is not None:
            if p.name in selected:
                has_sel_anc = True
                break
            p = p.parent
        if not has_sel_anc:
            roots.append(bone.name)
    return roots


def _selected_chain_root_bones(context, arm_obj) -> List[str]:
    """Collect highest-level selected bone roots (filtering descendants already covered by a selected ancestor)."""
    selected: Set[str] = set()
    sel_pbs = getattr(context, "selected_pose_bones", None) or ()
    for pb in sel_pbs:
        if pb.id_data == arm_obj:
            selected.add(pb.name)
    if not selected and arm_obj.mode == "EDIT":
        for eb in getattr(context, "selected_bones", None) or ():
            selected.add(eb.name)
    if not selected:
        for pb in arm_obj.pose.bones:
            if getattr(pb, "select", False):
                selected.add(pb.name)
    if not selected:
        bname = _active_bone_name(context, arm_obj)
        if bname:
            selected.add(bname)
    return _highest_root_bones(arm_obj.data, selected)


def _fit_collider_to_bone_geometry(arm_obj, col_pg) -> bool:
    """Fit a BONE-attached collider's offset, orientation, and extents to its assigned bone."""
    arm_data = arm_obj.data
    bname = col_pg.bone_name
    if not bname or bname not in arm_data.bones:
        return False
    bone = arm_data.bones[bname]
    child = None
    for c in bone.children:
        if not is_helper_bone_name(c.name):
            child = c
            break
    if child is None and bone.children:
        child = bone.children[0]

    r = max(0.01, float(col_pg.radius))
    if child is not None:
        diff = child.head_local - bone.head_local
        seg_len = diff.length
        if seg_len > 1e-4:
            inv_b = bone.matrix_local.to_3x3().inverted_safe()
            q_align = quat_from_to(Vector((0.0, 1.0, 0.0)), diff / seg_len)
            col_pg.offset_location = tuple(inv_b @ (diff * 0.5))
            col_pg.offset_rotation_euler = tuple((inv_b @ q_align.to_matrix()).to_euler("XYZ"))
            col_pg.height = max(r * 2.4, seg_len * 0.95)
            col_pg.box_size = (max(0.04, r * 1.6), max(0.02, seg_len), max(0.04, r * 1.4))
            return True

    blen = max(0.04, float(bone.length))
    col_pg.offset_location = (0.0, blen * 0.5, 0.0)
    col_pg.offset_rotation_euler = (0.0, 0.0, 0.0)
    col_pg.height = max(r * 2.4, blen * 0.95)
    col_pg.box_size = (max(0.04, r * 1.6), blen, max(0.04, r * 1.4))
    return True


_CURVE_PRESETS = {
    "FLAT": (True, 1.0, 1.0, 1.0, 1.0, 0.33, 0.67),
    "TAPER_TIP": (True, 1.0, 0.85, 0.68, 0.45, 0.33, 0.67),
    "FLARE_HEM": (True, 0.85, 1.38, 1.88, 2.30, 0.45, 0.75),
    "ROOT_STIFF": (True, 1.0, 0.42, 0.18, 0.08, 0.35, 0.70),
    "TIP_HEAVY": (True, 0.60, 0.78, 1.08, 1.35, 0.33, 0.67),
    "BELL": (True, 0.70, 1.15, 1.15, 0.70, 0.33, 0.67),
}


class _ArmaturePollMixin:
    @classmethod
    def poll(cls, context):
        return _active_armature(context) is not None


class _SetupArmaturePollMixin:
    @classmethod
    def poll(cls, context):
        arm = _active_armature(context)
        return arm is not None and hasattr(arm, "xpbd_bone_physics") and arm.xpbd_bone_physics.is_setup


class _SimObjPollMixin:
    @classmethod
    def poll(cls, context):
        return _active_sim_object(context) is not None


class _SetupSimObjPollMixin:
    @classmethod
    def poll(cls, context):
        obj = _active_sim_object(context)
        return obj is not None and hasattr(obj, "xpbd_bone_physics") and obj.xpbd_bone_physics.is_setup


class XPBDBONE_OT_one_click_setup(_ArmaturePollMixin, Operator):
    """Auto-detect physics bone chains, generate cloth cross-links, and build humanoid colliders"""

    bl_idname = "xpbdbone.one_click_setup"
    bl_label = "1-Click Auto-Setup XPBD Physics"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        ensure_layer_names(arm.xpbd_bone_physics)
        res = run_one_click_setup(arm)
        ensure_all_group_curves(arm)
        mgr = SimulationManager.get_instance()
        sess = mgr.get_or_create_session(arm)
        sess.topology_dirty = True
        sess.ensure_built(arm, preserve_state=False)
        mgr.tag_redraw(context)
        self.report(
            {"INFO"},
            f"XPBD Setup complete: {res['chains']} chains, {res['links']} links, {res['colliders']} colliders",
        )
        return {"FINISHED"}


class XPBDBONE_OT_smart_detect(_ArmaturePollMixin, Operator):
    """Detect remaining hair/skirt/tie/accessory bone chains automatically"""

    bl_idname = "xpbdbone.smart_detect"
    bl_label = "Smart Detect Chains"
    bl_options = {"REGISTER", "UNDO"}

    trim_leaf_tip_bones: BoolProperty(
        name="Trim Empty Tip Bones",
        description="Exclude zero-weight leaf tip bones so extra colliders are not spawned below chain ends",
        default=True,
    )

    def execute(self, context):
        arm = _active_armature(context)
        ensure_layer_names(arm.xpbd_bone_physics)
        added = smart_detect_physics_chains(
            arm,
            exclude_fingers=True,
            exclude_ik=True,
            trim_leaf_tip_bones=self.trim_leaf_tip_bones,
        )
        ensure_all_group_curves(arm)
        mgr = SimulationManager.get_instance()
        sess = mgr.get_or_create_session(arm)
        sess.topology_dirty = True
        sess.ensure_built(arm, preserve_state=True)
        mgr.tag_redraw(context)
        self.report({"INFO"}, f"Smart Detect added {added} chain(s)")
        return {"FINISHED"}


class XPBDBONE_OT_add_chain_from_active_bone(_ArmaturePollMixin, Operator):
    """Create a physics chain rooted at the currently active bone"""

    bl_idname = "xpbdbone.add_chain_from_active_bone"
    bl_label = "+ Chain from Active Bone"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        bname = _active_bone_name(context, arm)
        if not bname:
            self.report({"WARNING"}, "Select a bone in Pose or Edit/Object mode first")
            return {"CANCELLED"}
        sim_pg = arm.xpbd_bone_physics
        add_chain_from_root_bone(arm, bname, preset=sim_pg.new_chain_preset, group_name=bname)
        ensure_all_group_curves(arm)
        mgr = SimulationManager.get_instance()
        sess = mgr.get_or_create_session(arm)
        sess.topology_dirty = True
        sess.ensure_built(arm, preserve_state=True)
        mgr.tag_redraw(context)
        self.report({"INFO"}, f"Added chain rooted at '{bname}'")
        return {"FINISHED"}


class XPBDBONE_OT_remove_chain(_SetupArmaturePollMixin, Operator):
    """Remove the selected individual chain"""

    bl_idname = "xpbdbone.remove_chain"
    bl_label = "Remove Chain"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        idx = sim_pg.active_chain_index
        if not (0 <= idx < len(sim_pg.chains)):
            return {"CANCELLED"}
        sim_pg.chains.remove(idx)
        sim_pg.active_chain_index = max(0, min(idx, len(sim_pg.chains) - 1))
        refresh_groups_cache(sim_pg)
        mgr = SimulationManager.get_instance()
        sess = mgr.get_or_create_session(arm)
        sess.topology_dirty = True
        sess.ensure_built(arm, preserve_state=True)
        mgr.tag_redraw(context)
        return {"FINISHED"}


class XPBDBONE_OT_delete_group(_SetupArmaturePollMixin, Operator):
    """Delete all chains and links belonging to the active group"""

    bl_idname = "xpbdbone.delete_group"
    bl_label = "Delete Group"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        gname = sim_pg.active_group_name
        if not gname:
            return {"CANCELLED"}

        group_bones = _group_bone_set(arm, gname)
        set_syncing_ui(True)
        try:
            for i in range(len(sim_pg.neighbor_links) - 1, -1, -1):
                nl = sim_pg.neighbor_links[i]
                if nl.bone_a in group_bones or nl.bone_b in group_bones:
                    sim_pg.neighbor_links.remove(i)
            for i in range(len(sim_pg.chains) - 1, -1, -1):
                ch = sim_pg.chains[i]
                cg = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
                if cg == gname:
                    sim_pg.chains.remove(i)
        finally:
            set_syncing_ui(False)

        refresh_groups_cache(sim_pg)
        mgr = SimulationManager.get_instance()
        sess = mgr.get_or_create_session(arm)
        sess.topology_dirty = True
        sess.ensure_built(arm, preserve_state=True)
        mgr.tag_redraw(context)
        self.report({"INFO"}, f"Deleted group '{gname}'")
        return {"FINISHED"}


class XPBDBONE_OT_apply_group_preset(_SetupArmaturePollMixin, Operator):
    """Apply a physics preset to all chains in the active group"""

    bl_idname = "xpbdbone.apply_group_preset"
    bl_label = "Apply Group Preset"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(name="Preset", items=PRESET_ITEMS, default="HAIR_SILKY")

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        idxs = _group_chain_indices(arm, sim_pg.active_group_name)
        if not idxs:
            return {"CANCELLED"}
        set_syncing_ui(True)
        try:
            for i in idxs:
                apply_chain_preset(sim_pg.chains[i], self.preset)
        finally:
            set_syncing_ui(False)
        sync_group_tuner_from_active_group(sim_pg)
        rep_ch = sim_pg.chains[idxs[0]]
        for cattr in CURVE_ATTRS:
            sync_curve4_to_node(arm, sim_pg.active_group_name, cattr, getattr(rep_ch, cattr, None))
        mgr = SimulationManager.get_instance()
        sess = mgr.get_or_create_session(arm)
        sess.topology_dirty = True
        sess.ensure_built(arm, preserve_state=True)
        mgr.tag_redraw(context)
        self.report({"INFO"}, f"Applied preset '{self.preset}' to {len(idxs)} chain(s)")
        return {"FINISHED"}


class XPBDBONE_OT_clear_group_filter(_SetupArmaturePollMixin, Operator):
    """Clear group gizmo filter and show all groups"""

    bl_idname = "xpbdbone.clear_group_filter"
    bl_label = "Show All Groups"
    bl_options = {"REGISTER"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        set_syncing_ui(True)
        try:
            sim_pg.active_group_name = ""
            sim_pg.gizmo_isolate_group = False
        finally:
            set_syncing_ui(False)
        SimulationManager.get_instance().tag_redraw(context)
        return {"FINISHED"}


class XPBDBONE_OT_link_group_angular(_SetupArmaturePollMixin, Operator):
    """Sort active group by angle around root and link as closed cloth ring + shear links"""

    bl_idname = "xpbdbone.link_group_angular"
    bl_label = "Link Ring"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        idxs = _group_chain_indices(arm, sim_pg.active_group_name)
        if len(idxs) < 2:
            self.report({"WARNING"}, "Select a group with at least 2 chains")
            return {"CANCELLED"}
        added = auto_generate_cross_links_angular(
            arm, idxs, close_loop=True, stretch_compliance=0.0004, compress_compliance=0.15, add_shear_links=True, shear_compliance=0.004
        )
        mgr = SimulationManager.get_instance()
        sess = mgr.get_or_create_session(arm)
        sess.topology_dirty = True
        sess.ensure_built(arm, preserve_state=True)
        mgr.tag_redraw(context)
        self.report({"INFO"}, f"Added {added} cloth ring+shear link(s) for '{sim_pg.active_group_name}'")
        return {"FINISHED"}


class XPBDBONE_OT_link_group_nearest(_SetupArmaturePollMixin, Operator):
    """Connect each chain in the active group to its nearest neighbors"""

    bl_idname = "xpbdbone.link_group_nearest"
    bl_label = "Link Nearest"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        idxs = _group_chain_indices(arm, sim_pg.active_group_name)
        if len(idxs) < 2:
            self.report({"WARNING"}, "Select a group with at least 2 chains")
            return {"CANCELLED"}
        added = auto_generate_cross_links_nearest(
            arm, idxs, neighbors_per_chain=2, stretch_compliance=0.002, compress_compliance=0.05
        )
        mgr = SimulationManager.get_instance()
        sess = mgr.get_or_create_session(arm)
        sess.topology_dirty = True
        sess.ensure_built(arm, preserve_state=True)
        mgr.tag_redraw(context)
        self.report({"INFO"}, f"Added {added} nearest link(s) for '{sim_pg.active_group_name}'")
        return {"FINISHED"}


class XPBDBONE_OT_clear_group_links(_SetupArmaturePollMixin, Operator):
    """Remove all neighbor cross-links touching the active group"""

    bl_idname = "xpbdbone.clear_group_links"
    bl_label = "Clear Links"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        gname = sim_pg.active_group_name
        group_bones = _group_bone_set(arm, gname)
        if not group_bones:
            return {"CANCELLED"}
        removed = 0
        set_syncing_ui(True)
        try:
            for i in range(len(sim_pg.neighbor_links) - 1, -1, -1):
                nl = sim_pg.neighbor_links[i]
                if nl.bone_a in group_bones or nl.bone_b in group_bones:
                    sim_pg.neighbor_links.remove(i)
                    removed += 1
        finally:
            set_syncing_ui(False)
        mgr = SimulationManager.get_instance()
        sess = mgr.get_or_create_session(arm)
        sess.topology_dirty = True
        sess.ensure_built(arm, preserve_state=True)
        mgr.tag_redraw(context)
        self.report({"INFO"}, f"Cleared {removed} link(s)")
        return {"FINISHED"}


class XPBDBONE_OT_auto_humanoid_colliders(_ArmaturePollMixin, Operator):
    """Auto-generate body colliders (Head, Neck, Chest, Torso, Pelvis, Arms, Legs, Guard, Floor)"""

    bl_idname = "xpbdbone.auto_humanoid_colliders"
    bl_label = "Auto Humanoid Colliders"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        ensure_layer_names(arm.xpbd_bone_physics)
        added = auto_generate_humanoid_colliders(arm, include_waist_guard=True, include_floor=True)
        mgr = SimulationManager.get_instance()
        sess = mgr.get_or_create_session(arm)
        sess.ensure_built(arm, preserve_state=True)
        mgr.tag_redraw(context)
        self.report({"INFO"}, f"Added {added} humanoid collider(s)")
        return {"FINISHED"}


class XPBDBONE_OT_add_collider(_SimObjPollMixin, Operator):
    """Add a collider attached to the active bone (or world if no bone selected / standalone cloth)"""

    bl_idname = "xpbdbone.add_collider"
    bl_label = "+ Add Collider"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_sim_object(context)
        sim_pg = arm.xpbd_bone_physics
        ensure_layer_names(sim_pg)
        arm_data = arm.data if arm.type == "ARMATURE" else None
        bname = _active_bone_name(context, arm) if arm.type == "ARMATURE" else ""

        set_syncing_ui(True)
        try:
            col = sim_pg.colliders.add()
            col.enabled = True
            col.shape_type = sim_pg.new_collider_shape
            col.radius = 0.055
            col.height = 0.16
            col.box_size = (0.14, 0.14, 0.09)
            col.corner_radius = 0.03
            col.friction = 0.25
            col.collision_layer = 1

            if arm_data is not None and bname and bname in arm_data.bones:
                col.attach_mode = "BONE"
                col.bone_name = bname
                col.name = f"Col_{bname}"
                _fit_collider_to_bone_geometry(arm, col)
            else:
                col.attach_mode = "WORLD"
                col.name = f"Collider_{len(sim_pg.colliders)}"

            sim_pg.active_collider_index = len(sim_pg.colliders) - 1
            sim_pg.is_setup = True
        finally:
            set_syncing_ui(False)

        SimulationManager.get_instance().tag_redraw(context)
        return {"FINISHED"}


class XPBDBONE_OT_add_floor_collider(_SimObjPollMixin, Operator):
    """Add an infinite Z-up floor plane collider at Z = 0"""

    bl_idname = "xpbdbone.add_floor_collider"
    bl_label = "+ Floor Plane"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_sim_object(context)
        sim_pg = arm.xpbd_bone_physics
        set_syncing_ui(True)
        try:
            col = sim_pg.colliders.add()
            col.enabled = True
            col.name = "Col_Floor"
            col.shape_type = "PLANE"
            col.attach_mode = "WORLD"
            col.collision_layer = 1
            col.friction = 0.5
            col.offset_location = (0.0, 0.0, 0.0)
            col.offset_rotation_euler = (math.radians(90.0), 0.0, 0.0)
            sim_pg.active_collider_index = len(sim_pg.colliders) - 1
            sim_pg.is_setup = True
        finally:
            set_syncing_ui(False)
        SimulationManager.get_instance().tag_redraw(context)
        return {"FINISHED"}


class XPBDBONE_OT_mirror_collider_lr(_SetupArmaturePollMixin, Operator):
    """Create or update mirrored Left<->Right collider on the opposite limb bone"""

    bl_idname = "xpbdbone.mirror_collider_lr"
    bl_label = "Mirror L <-> R"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        idx = sim_pg.active_collider_index
        dst_idx = mirror_collider_lr(arm, idx)
        if dst_idx < 0:
            self.report({"WARNING"}, "No matching L/R opposite bone found for selected collider")
            return {"CANCELLED"}
        SimulationManager.get_instance().tag_redraw(context)
        self.report({"INFO"}, f"Mirrored collider -> '{sim_pg.colliders[dst_idx].name}'")
        return {"FINISHED"}


class XPBDBONE_OT_remove_collider(_SetupSimObjPollMixin, Operator):
    """Delete the selected collider"""

    bl_idname = "xpbdbone.remove_collider"
    bl_label = "Delete Collider"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_sim_object(context)
        sim_pg = arm.xpbd_bone_physics
        idx = sim_pg.active_collider_index
        if not (0 <= idx < len(sim_pg.colliders)):
            return {"CANCELLED"}
        sim_pg.colliders.remove(idx)
        sim_pg.active_collider_index = max(0, min(idx, len(sim_pg.colliders) - 1))
        SimulationManager.get_instance().tag_redraw(context)
        return {"FINISHED"}


class XPBDBONE_OT_toggle_live_sim(_SetupSimObjPollMixin, Operator):
    """Toggle real-time 60Hz viewport physics simulation"""

    bl_idname = "xpbdbone.toggle_live_sim"
    bl_label = "Toggle Live Sim"
    bl_options = {"REGISTER"}

    def execute(self, context):
        arm = _active_sim_object(context)
        sim_pg = arm.xpbd_bone_physics
        sim_pg.live_viewport_sim = not sim_pg.live_viewport_sim
        return {"FINISHED"}


class XPBDBONE_OT_reset_sim(_SetupSimObjPollMixin, Operator):
    """Reset simulated bones and/or cloth back to rest/animated pose"""

    bl_idname = "xpbdbone.reset_sim"
    bl_label = "Reset Physics"
    bl_options = {"REGISTER"}

    def execute(self, context):
        arm = _active_sim_object(context)
        mgr = SimulationManager.get_instance()
        if arm.type == "MESH":
            mgr.reset_standalone_cloth(arm)
        else:
            sess = mgr.get_or_create_session(arm)
            sess.reset_to_rest(arm)
        mgr.tag_redraw(context)
        return {"FINISHED"}


class XPBDBONE_OT_rebuild_sim(_SetupSimObjPollMixin, Operator):
    """Force rebuild XPBD solver topology (preserving dynamic state)"""

    bl_idname = "xpbdbone.rebuild_sim"
    bl_label = "Rebuild Topology"
    bl_options = {"REGISTER"}

    def execute(self, context):
        arm = _active_sim_object(context)
        mgr = SimulationManager.get_instance()
        if arm.type == "MESH":
            cs = mgr.get_or_create_standalone_cloth_session(arm)
            cs.mark_dirty()
            if arm.xpbd_bone_physics.cloth_meshes:
                cs.ensure_built(arm, arm.xpbd_bone_physics.cloth_meshes[0], arm_obj=None)
        else:
            sess = mgr.get_or_create_session(arm)
            sess.topology_dirty = True
            sess.ensure_built(arm, preserve_state=True)
        mgr.tag_redraw(context)
        return {"FINISHED"}


class XPBDBONE_OT_toggle_wind(_SetupSimObjPollMixin, Operator):
    """Toggle quick viewport test wind (0 vs 6 m/s^2)"""

    bl_idname = "xpbdbone.toggle_wind"
    bl_label = "Toggle Wind"
    bl_options = {"REGISTER"}

    def execute(self, context):
        arm = _active_sim_object(context)
        sim_pg = arm.xpbd_bone_physics
        sim_pg.wind_strength = 0.0 if sim_pg.wind_strength > 0.05 else 6.0
        return {"FINISHED"}


class XPBDBONE_OT_poke_impulse(_SetupArmaturePollMixin, Operator):
    """Apply a radial poke impulse near the character center"""

    bl_idname = "xpbdbone.poke_impulse"
    bl_label = "Poke"
    bl_options = {"REGISTER"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        if not sim_pg.live_viewport_sim:
            sim_pg.live_viewport_sim = True
        mgr = SimulationManager.get_instance()
        sess = mgr.get_or_create_session(arm)
        center = arm.matrix_world @ Vector((0.0, -0.45, 1.05))
        sess.apply_explosion_impulse(arm, center, 1.4, 1.5)
        mgr.tag_redraw(context)
        return {"FINISHED"}


class XPBDBONE_OT_bake_keyframes(_SetupSimObjPollMixin, Operator):
    """Simulate and bake XPBD bone physics (+ cloth caches) into PoseBone keyframes / MDD cache"""

    bl_idname = "xpbdbone.bake_keyframes"
    bl_label = "Bake Physics to Keyframes"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_sim_object(context)
        sim_pg = arm.xpbd_bone_physics
        scene = context.scene
        f_start = int(scene.frame_start) if sim_pg.bake_use_scene_range else int(sim_pg.bake_frame_start)
        f_end = int(scene.frame_end) if sim_pg.bake_use_scene_range else int(sim_pg.bake_frame_end)
        n_bones = bake_armature_physics(
            context,
            arm,
            f_start,
            f_end,
            preroll_frames=int(sim_pg.bake_preroll_frames),
            subframes=int(sim_pg.bake_subframes),
        )
        SimulationManager.get_instance().tag_redraw(context)
        if arm.type == "MESH":
            self.report({"INFO"}, f"Baked standalone cloth across frames {f_start}..{f_end}")
        else:
            self.report({"INFO"}, f"Baked {n_bones} physics bone(s)/cloth across frames {f_start}..{f_end}")
        return {"FINISHED"}


class XPBDBONE_OT_clear_baked_keyframes(_SetupSimObjPollMixin, Operator):
    """Clear baked physics F-Curves / Cloth caches from simulated bones and garments"""

    bl_idname = "xpbdbone.clear_baked_keyframes"
    bl_label = "Clear Baked Keys"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_sim_object(context)
        removed = clear_baked_physics_keyframes(arm)
        SimulationManager.get_instance().tag_redraw(context)
        self.report({"INFO"}, f"Removed {removed} physics key/cache item(s)")
        return {"FINISHED"}


class XPBDBONE_OT_add_bone_override(_SetupArmaturePollMixin, Operator):
    """Add a per-bone override entry to the active chain"""

    bl_idname = "xpbdbone.add_bone_override"
    bl_label = "+ Bone Override"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        idx = sim_pg.active_chain_index
        if not (0 <= idx < len(sim_pg.chains)):
            return {"CANCELLED"}
        ch = sim_pg.chains[idx]
        ov = ch.overrides.add()
        bname = _active_bone_name(context, arm)
        if bname:
            ov.bone_name = bname
        ch.active_override_index = len(ch.overrides) - 1
        return {"FINISHED"}


class XPBDBONE_OT_remove_bone_override(_SetupArmaturePollMixin, Operator):
    """Remove selected per-bone override from the active chain"""

    bl_idname = "xpbdbone.remove_bone_override"
    bl_label = "Remove Bone Override"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        idx = sim_pg.active_chain_index
        if not (0 <= idx < len(sim_pg.chains)):
            return {"CANCELLED"}
        ch = sim_pg.chains[idx]
        ov_idx = ch.active_override_index
        if not (0 <= ov_idx < len(ch.overrides)):
            return {"CANCELLED"}
        ch.overrides.remove(ov_idx)
        ch.active_override_index = max(0, min(ov_idx, len(ch.overrides) - 1))
        SimulationManager.get_instance().mark_topology_dirty(arm)
        return {"FINISHED"}


class XPBDBONE_OT_manual_init(_ArmaturePollMixin, Operator):
    """Initialize manual XPBD physics setup without auto-generating chains or colliders"""

    bl_idname = "xpbdbone.manual_init"
    bl_label = "Start Manual Setup"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        ensure_layer_names(sim_pg)
        sim_pg.is_setup = True
        ensure_all_group_curves(arm)
        mgr = SimulationManager.get_instance()
        mgr.get_or_create_session(arm)
        mgr.tag_redraw(context)
        self.report({"INFO"}, "XPBD initialized. Add bone chains or colliders manually.")
        return {"FINISHED"}


class XPBDBONE_OT_add_chains_from_selected(_ArmaturePollMixin, Operator):
    """Create physics chain(s) from selected bones into the active group or a new group"""

    bl_idname = "xpbdbone.add_chains_from_selected"
    bl_label = "Add Chains from Selected Bones"
    bl_options = {"REGISTER", "UNDO"}

    target_mode: EnumProperty(
        name="Target",
        items=[
            ("NEW_GROUP", "New Group", "Create a new named chain group"),
            ("ACTIVE_GROUP", "Active Group", "Add selected bones into the active group"),
        ],
        default="NEW_GROUP",
    )
    group_name: StringProperty(name="Group Name", default="Hair")
    preset: EnumProperty(name="Preset", items=PRESET_ITEMS, default="HAIR_SILKY")
    shape_type: EnumProperty(name="Shape", items=CHAIN_SHAPE_ITEMS, default="CAPSULE")

    def invoke(self, context, event):
        arm = _active_armature(context)
        if arm is None:
            return {"CANCELLED"}
        sim_pg = arm.xpbd_bone_physics
        roots = _selected_chain_root_bones(context, arm)
        if not roots:
            self.report({"WARNING"}, "Select one or more bones in Pose/Edit mode first")
            return {"CANCELLED"}
        if self.target_mode == "NEW_GROUP":
            bclean = roots[0].split("_")[0].split(".")[0] or "Custom"
            self.group_name = bclean
            self.preset = sim_pg.new_chain_preset
            return context.window_manager.invoke_props_dialog(self)
        return self.execute(context)

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        roots = _selected_chain_root_bones(context, arm)
        if not roots:
            self.report({"WARNING"}, "Select one or more bones first")
            return {"CANCELLED"}

        rep_ch = None
        if self.target_mode == "ACTIVE_GROUP" and sim_pg.active_group_name:
            target_grp = sim_pg.active_group_name
            preset_to_use = sim_pg.new_chain_preset
            rep_ch = _first_group_chain(sim_pg, target_grp)
        else:
            target_grp = (self.group_name or roots[0]).strip() or "Custom"
            preset_to_use = self.preset

        existing_roots = {ch.root_bone for ch in sim_pg.chains}
        added = 0
        for rname in roots:
            if rname in existing_roots:
                continue
            cfg = add_chain_from_root_bone(arm, rname, preset=preset_to_use, group_name=target_grp)
            set_syncing_ui(True)
            try:
                if rep_ch is not None:
                    _copy_chain_group_tuning(rep_ch, cfg)
                elif self.target_mode == "NEW_GROUP":
                    cfg.shape_type = self.shape_type
            finally:
                set_syncing_ui(False)
            existing_roots.add(rname)
            added += 1

        if added == 0:
            self.report({"INFO"}, "Selected bone roots already belong to existing chains")
            return {"CANCELLED"}

        refresh_groups_cache(sim_pg)
        _select_group_by_name(sim_pg, target_grp)
        ensure_all_group_curves(arm)
        _rebuild_and_redraw(context, arm, preserve_state=True)
        self.report({"INFO"}, f"Added {added} chain(s) to group '{target_grp}'")
        return {"FINISHED"}


class XPBDBONE_OT_assign_selected_to_group(_ArmaturePollMixin, Operator):
    """Add 3D-selected bones (or reassign existing chains) directly into the active Chain Group"""

    bl_idname = "xpbdbone.assign_selected_to_group"
    bl_label = "Add / Assign Selected to Group"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        arm = _active_armature(context)
        return arm is not None and bool(arm.xpbd_bone_physics.active_group_name)

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        target_grp = sim_pg.active_group_name
        if not target_grp:
            return {"CANCELLED"}

        rep_ch = _first_group_chain(sim_pg, target_grp)
        sel_bones = _selected_pose_bone_names(arm, allow_object_mode=True)
        if not sel_bones:
            bname = _active_bone_name(context, arm)
            if bname:
                sel_bones.add(bname)
        if not sel_bones:
            self.report({"WARNING"}, "Select bone(s) in Pose or Edit Mode first")
            return {"CANCELLED"}

        sess = SimulationManager.get_instance().get_session(arm)
        moved = 0
        added = 0
        last_touched_root = ""

        # A. Reassign any existing chains whose bones overlap the 3D selection
        matched_idxs = find_chains_matching_bones(arm, sim_pg, sel_bones, sess=sess)
        set_syncing_ui(True)
        try:
            for ci in sorted(matched_idxs):
                ch = sim_pg.chains[ci]
                old_grp = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
                if old_grp != target_grp:
                    ch.group_name = target_grp
                    if rep_ch is not None:
                        _copy_chain_group_tuning(rep_ch, ch)
                    moved += 1
                    last_touched_root = ch.root_bone
        finally:
            set_syncing_ui(False)

        # B. Add new chains for any selected bones not already covered by an existing chain
        covered_bones: Set[str] = set()
        for ch in sim_pg.chains:
            if ch.root_bone:
                for bn in expand_chain_bones(arm.data, ch.root_bone, ch.end_bone):
                    covered_bones.add(bn)
        uncovered = sel_bones - covered_bones
        cand_roots = _highest_root_bones(arm.data, uncovered)
        for rname in cand_roots:
            cfg = add_chain_from_root_bone(arm, rname, preset=sim_pg.new_chain_preset, group_name=target_grp)
            if rep_ch is not None:
                set_syncing_ui(True)
                try:
                    _copy_chain_group_tuning(rep_ch, cfg)
                finally:
                    set_syncing_ui(False)
            added += 1
            last_touched_root = rname

        if added == 0 and moved == 0:
            self.report({"INFO"}, f"Selected bone(s) are already in group '{target_grp}'")
            return {"CANCELLED"}

        refresh_groups_cache(sim_pg)
        _select_group_by_name(sim_pg, target_grp)
        if last_touched_root:
            for i, ch in enumerate(sim_pg.chains):
                if ch.root_bone == last_touched_root:
                    sim_pg.active_chain_index = i
                    break
        ensure_all_group_curves(arm)
        _rebuild_and_redraw(context, arm, preserve_state=True)
        self.report({"INFO"}, f"Group '{target_grp}': added {added}, moved {moved} chain(s)")
        return {"FINISHED"}


class XPBDBONE_OT_remove_selected_chains(_SetupArmaturePollMixin, Operator):
    """Remove all checked chains (or the active chain if none are checked)"""

    bl_idname = "xpbdbone.remove_selected_chains"
    bl_label = "Remove Selected Chain(s)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        checked = [i for i, ch in enumerate(sim_pg.chains) if getattr(ch, "ui_selected", False)]
        if checked:
            target_idxs = checked
            anchor_idx = checked[0]
        elif 0 <= sim_pg.active_chain_index < len(sim_pg.chains):
            target_idxs = [sim_pg.active_chain_index]
            anchor_idx = sim_pg.active_chain_index
        else:
            return {"CANCELLED"}

        removed = len(target_idxs)
        for i in reversed(target_idxs):
            sim_pg.chains.remove(i)
        sim_pg.active_chain_index = max(0, min(anchor_idx, len(sim_pg.chains) - 1))
        refresh_groups_cache(sim_pg)
        _rebuild_and_redraw(context, arm, preserve_state=True)
        self.report({"INFO"}, f"Removed {removed} chain(s)")
        return {"FINISHED"}


class XPBDBONE_OT_rename_group(_SetupArmaturePollMixin, Operator):
    """Rename the active chain group (or merge into an existing group name)"""

    bl_idname = "xpbdbone.rename_group"
    bl_label = "Rename Group"
    bl_options = {"REGISTER", "UNDO"}

    new_name: StringProperty(name="New Group Name", default="")

    def invoke(self, context, event):
        arm = _active_armature(context)
        if arm is None or not arm.xpbd_bone_physics.active_group_name:
            return {"CANCELLED"}
        self.new_name = arm.xpbd_bone_physics.active_group_name
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        old_name = sim_pg.active_group_name
        cleaned = (self.new_name or "").strip()
        if not old_name or not cleaned:
            return {"CANCELLED"}
        set_syncing_ui(True)
        try:
            for i in _group_chain_indices(arm, old_name):
                sim_pg.chains[i].group_name = cleaned
            sim_pg.active_group_name = cleaned
        finally:
            set_syncing_ui(False)
        refresh_groups_cache(sim_pg)
        _select_group_by_name(sim_pg, cleaned)
        rename_group_curve_nodes(arm, old_name, cleaned)
        _rebuild_and_redraw(context, arm, preserve_state=True)
        self.report({"INFO"}, f"Renamed group '{old_name}' -> '{cleaned}'")
        return {"FINISHED"}


class XPBDBONE_OT_select_group_bones(_SetupArmaturePollMixin, Operator):
    """Select all bones belonging to the active chain group in the 3D Viewport"""

    bl_idname = "xpbdbone.select_group_bones"
    bl_label = "Select Group Bones"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        gname = sim_pg.active_group_name
        group_bones = _group_bone_set(arm, gname)
        if not group_bones:
            self.report({"WARNING"}, "Active group has no bones")
            return {"CANCELLED"}

        if arm.mode == "OBJECT":
            try:
                bpy.ops.object.mode_set(mode="POSE")
            except Exception:
                pass

        first_bone = None
        if arm.mode == "EDIT" and arm.data.edit_bones:
            for eb in arm.data.edit_bones:
                sel = eb.name in group_bones
                eb.select = sel
                eb.select_head = sel
                eb.select_tail = sel
                if sel and first_bone is None:
                    first_bone = arm.data.bones.get(eb.name)
        else:
            for pb in arm.pose.bones:
                sel = pb.name in group_bones
                pb.select = sel
                if sel and first_bone is None:
                    first_bone = pb.bone

        if first_bone is not None:
            arm.data.bones.active = first_bone
        SimulationManager.get_instance().tag_redraw(context)
        self.report({"INFO"}, f"Selected {len(group_bones)} bone(s) in '{gname}'")
        return {"FINISHED"}


class XPBDBONE_OT_move_chain_to_group(_SetupArmaturePollMixin, Operator):
    """Move the selected individual chain to another or new group"""

    bl_idname = "xpbdbone.move_chain_to_group"
    bl_label = "Move Chain to Group"
    bl_options = {"REGISTER", "UNDO"}

    target_group: StringProperty(name="Target Group", default="")

    def invoke(self, context, event):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        idx = sim_pg.active_chain_index
        if not (0 <= idx < len(sim_pg.chains)):
            return {"CANCELLED"}
        self.target_group = sim_pg.chains[idx].group_name or sim_pg.active_group_name
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        idx = sim_pg.active_chain_index
        cleaned = (self.target_group or "").strip()
        if not (0 <= idx < len(sim_pg.chains)) or not cleaned:
            return {"CANCELLED"}
        old_grp = (sim_pg.chains[idx].group_name or sim_pg.chains[idx].chain_name or "Misc").strip() or "Misc"
        set_syncing_ui(True)
        try:
            sim_pg.chains[idx].group_name = cleaned
            sim_pg.active_group_name = cleaned
        finally:
            set_syncing_ui(False)
        copy_group_curve_nodes(arm, old_grp, cleaned, overwrite=False)
        refresh_groups_cache(sim_pg)
        _select_group_by_name(sim_pg, cleaned)
        _rebuild_and_redraw(context, arm, preserve_state=True)
        return {"FINISHED"}


class XPBDBONE_OT_select_chains_batch(_SetupArmaturePollMixin, Operator):
    """Batch-select/deselect Individual Chains or sync selection with Pose/Edit bones"""

    bl_idname = "xpbdbone.select_chains_batch"
    bl_label = "Batch Select Chains"
    bl_options = {"REGISTER", "UNDO"}

    action: EnumProperty(
        name="Action",
        items=[
            ("ALL", "All", "Check all visible chains"),
            ("NONE", "Clear", "Uncheck all chains"),
            ("INVERT", "Invert", "Invert checked state of visible chains"),
            ("FROM_POSE", "From 3D Selection", "Check chains owning currently selected bones in 3D View"),
            ("TO_POSE", "Select in 3D View", "Select all bones of checked chains in Pose Mode"),
        ],
        default="ALL",
    )

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        if not sim_pg.chains:
            return {"CANCELLED"}

        use_filter = bool(getattr(sim_pg, "filter_chains_by_group", False) and sim_pg.active_group_name)
        target_grp = sim_pg.active_group_name
        mgr = SimulationManager.get_instance()
        sess = mgr.get_session(arm)

        if self.action == "ALL":
            cnt = 0
            for ch in sim_pg.chains:
                cg = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
                if use_filter and cg != target_grp:
                    continue
                ch.ui_selected = True
                cnt += 1
            mgr.tag_redraw(context)
            self.report({"INFO"}, f"Selected {cnt} chain(s)")
            return {"FINISHED"}

        if self.action == "NONE":
            for ch in sim_pg.chains:
                ch.ui_selected = False
            mgr.tag_redraw(context)
            self.report({"INFO"}, "Cleared chain selection")
            return {"FINISHED"}

        if self.action == "INVERT":
            cnt = 0
            for ch in sim_pg.chains:
                cg = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
                if use_filter and cg != target_grp:
                    continue
                ch.ui_selected = not ch.ui_selected
                if ch.ui_selected:
                    cnt += 1
            mgr.tag_redraw(context)
            self.report({"INFO"}, f"Inverted selection ({cnt} selected)")
            return {"FINISHED"}

        if self.action == "FROM_POSE":
            sel_bones = _selected_pose_bone_names(arm, allow_object_mode=True)
            if not sel_bones:
                self.report({"WARNING"}, "Select one or more bones in Pose/Edit Mode first")
                return {"CANCELLED"}
            matched = find_chains_matching_bones(arm, sim_pg, sel_bones, sess=sess)
            for i, ch in enumerate(sim_pg.chains):
                ch.ui_selected = i in matched
            if matched:
                sim_pg.active_chain_index = min(matched)
            mgr.tag_redraw(context)
            self.report({"INFO"}, f"Checked {len(matched)} chain(s) from 3D bone selection")
            return {"FINISHED"}

        # TO_POSE
        idxs = [i for i, ch in enumerate(sim_pg.chains) if ch.ui_selected]
        if not idxs and 0 <= sim_pg.active_chain_index < len(sim_pg.chains):
            idxs = [sim_pg.active_chain_index]
        if not idxs:
            self.report({"WARNING"}, "No chains checked or active")
            return {"CANCELLED"}

        arm_data = arm.data
        target_bones: Set[str] = set()
        for ci in idxs:
            ch = sim_pg.chains[ci]
            if ch.root_bone:
                for bn in expand_chain_bones(arm_data, ch.root_bone, ch.end_bone):
                    target_bones.add(bn)
        if not target_bones:
            return {"CANCELLED"}

        if arm.mode == "OBJECT":
            try:
                bpy.ops.object.mode_set(mode="POSE")
            except Exception:
                pass

        first_bone = None
        if arm.mode == "EDIT" and arm_data.edit_bones:
            for eb in arm_data.edit_bones:
                sel = eb.name in target_bones
                eb.select = sel
                eb.select_head = sel
                eb.select_tail = sel
                if sel and first_bone is None:
                    first_bone = arm_data.bones.get(eb.name)
        else:
            for pb in arm.pose.bones:
                sel = pb.name in target_bones
                pb.select = sel
                if sel and first_bone is None:
                    first_bone = pb.bone
        if first_bone is not None:
            arm_data.bones.active = first_bone
        mgr.tag_redraw(context)
        self.report({"INFO"}, f"Selected {len(target_bones)} bone(s) across {len(idxs)} chain(s)")
        return {"FINISHED"}


class XPBDBONE_OT_move_selected_chains_to_group(_SetupArmaturePollMixin, Operator):
    """Batch-move checked chains (and Pose-selected chains) to an existing or newly created group"""

    bl_idname = "xpbdbone.move_selected_chains_to_group"
    bl_label = "Move / Split Selected Chains"
    bl_options = {"REGISTER", "UNDO"}

    mode: EnumProperty(
        name="Destination",
        items=[
            ("EXISTING", "Existing Group", "Move selected chains into an existing group"),
            ("NEW", "New Group", "Split selected chains into a newly named group"),
        ],
        default="NEW",
    )
    existing_group: EnumProperty(
        name="Target Group",
        description="Existing destination group",
        items=_enum_existing_groups,
    )
    new_group_name: StringProperty(
        name="New Group Name",
        description="Name for the new destination group",
        default="",
    )
    tuning_mode: EnumProperty(
        name="Settings",
        items=[
            ("KEEP", "Keep Current", "Preserve each chain's current shape & physics settings"),
            ("COPY_TARGET", "Copy Target Group", "Adopt shape & physics settings from destination group"),
            ("PRESET", "Apply Preset", "Apply a built-in preset to the moved chains"),
        ],
        default="KEEP",
    )
    preset: EnumProperty(name="Preset", items=PRESET_ITEMS, default="HAIR_SILKY")
    clear_selection: BoolProperty(
        name="Clear Selection After Move",
        description="Uncheck moved chains automatically after moving them",
        default=True,
    )

    def invoke(self, context, event):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        indices, _, _ = collect_batch_chain_indices(context, arm, include_pose=True, fallback_active=True)
        if not indices:
            self.report({"WARNING"}, "Check one or more chains or select bones in Pose Mode first")
            return {"CANCELLED"}
        if not self.new_group_name:
            base = sim_pg.active_group_name or "Group"
            self.new_group_name = f"{base}_Split"
        items = _enum_existing_groups(self, context)
        non_active = [it[0] for it in items if it[0] != sim_pg.active_group_name]
        if non_active:
            self.existing_group = non_active[0]
        elif items:
            self.existing_group = items[0][0]
        return context.window_manager.invoke_props_dialog(self, width=320)

    def draw(self, context):
        layout = self.layout
        arm = _active_armature(context)
        indices, _, _ = collect_batch_chain_indices(context, arm, include_pose=True, fallback_active=True)
        layout.label(text=f"Moving {len(indices)} selected chain(s)", icon="GROUP_BONE")
        row = layout.row(align=True)
        row.prop(self, "mode", expand=True)
        if self.mode == "EXISTING":
            layout.prop(self, "existing_group")
        else:
            layout.prop(self, "new_group_name")
        layout.prop(self, "tuning_mode")
        if self.tuning_mode == "PRESET":
            layout.prop(self, "preset")
        layout.prop(self, "clear_selection")

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        indices, _, _ = collect_batch_chain_indices(context, arm, include_pose=True, fallback_active=True)
        target_grp = (self.existing_group if self.mode == "EXISTING" else self.new_group_name).strip()
        if not indices or not target_grp:
            self.report({"WARNING"}, "Specify target chains and a valid group name")
            return {"CANCELLED"}

        moved_set = set(indices)
        first_src_grp = (sim_pg.chains[indices[0]].group_name or sim_pg.chains[indices[0]].chain_name or "Misc").strip() or "Misc"
        target_rep = None
        if self.tuning_mode == "COPY_TARGET":
            for ci, ch in enumerate(sim_pg.chains):
                if ci in moved_set:
                    continue
                cg = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
                if cg == target_grp:
                    target_rep = ch
                    break

        set_syncing_ui(True)
        try:
            for ci in indices:
                ch = sim_pg.chains[ci]
                ch.group_name = target_grp
                if target_rep is not None:
                    _copy_chain_group_tuning(target_rep, ch)
                elif self.tuning_mode == "PRESET":
                    apply_chain_preset(ch, self.preset)
                if self.clear_selection:
                    ch.ui_selected = False
            sim_pg.active_group_name = target_grp
            sim_pg.active_chain_index = indices[0]
        finally:
            set_syncing_ui(False)

        if self.tuning_mode == "PRESET":
            rep_ch = sim_pg.chains[indices[0]]
            for cattr in CURVE_ATTRS:
                sync_curve4_to_node(arm, target_grp, cattr, getattr(rep_ch, cattr, None))
        elif target_rep is None:
            copy_group_curve_nodes(arm, first_src_grp, target_grp, overwrite=False)

        refresh_groups_cache(sim_pg)
        _select_group_by_name(sim_pg, target_grp)
        sync_group_tuner_from_active_group(sim_pg)
        ensure_all_group_curves(arm)
        _rebuild_and_redraw(context, arm, preserve_state=True)
        self.report({"INFO"}, f"Moved {len(indices)} chain(s) to group '{target_grp}'")
        return {"FINISHED"}


class XPBDBONE_OT_apply_curve_preset(_SetupArmaturePollMixin, Operator):
    """Apply a shape/mass/stiffness distribution curve preset from root to tip"""

    bl_idname = "xpbdbone.apply_curve_preset"
    bl_label = "Apply Curve Preset"
    bl_options = {"REGISTER", "UNDO"}

    curve_attr: EnumProperty(
        name="Curve",
        items=[
            ("radius_curve", "Radius Curve", ""),
            ("mass_curve", "Mass Curve", ""),
            ("pose_stiffness_curve", "Stiffness Curve", ""),
        ],
        default="radius_curve",
    )
    preset: EnumProperty(
        name="Preset",
        items=[
            ("FLAT", "Flat (1.0)", "Uniform 1.0 multiplier along chain"),
            ("TAPER_TIP", "Taper Tip", "Thick root tapering down toward tip"),
            ("FLARE_HEM", "Flare Hem", "Narrow at root/waist flaring outward toward skirt hem"),
            ("ROOT_STIFF", "Root Strong", "High multiplier at root fading quickly toward tip"),
            ("TIP_HEAVY", "Tip Heavy", "Light root increasing toward tip"),
            ("BELL", "Mid Bulge", "Wider/heavier along middle of chain"),
        ],
        default="TAPER_TIP",
    )

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        gt = sim_pg.group_tuner
        curve_pg = getattr(gt, self.curve_attr, None)
        if curve_pg is None:
            return {"CANCELLED"}
        targets = [curve_pg]
        for i in _group_chain_indices(arm, sim_pg.active_group_name):
            targets.append(getattr(sim_pg.chains[i], self.curve_attr))
        set_syncing_ui(True)
        try:
            apply_preset_to_curve_node(arm, sim_pg.active_group_name, self.curve_attr, self.preset, curve4_list=targets)
        finally:
            set_syncing_ui(False)
        _rebuild_and_redraw(context, arm, preserve_state=True)
        return {"FINISHED"}


class XPBDBONE_OT_init_curve_editor(_SetupArmaturePollMixin, Operator):
    """Initialize visual CurveMapping nodes for all chain groups on this armature"""

    bl_idname = "xpbdbone.init_curve_editor"
    bl_label = "Initialize Visual Curve Editor"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        ensure_all_group_curves(arm)
        SimulationManager.get_instance().tag_redraw(context)
        self.report({"INFO"}, "Initialized interactive curves for all groups")
        return {"FINISHED"}


class XPBDBONE_OT_duplicate_collider(_SetupArmaturePollMixin, Operator):
    """Duplicate the selected collider"""

    bl_idname = "xpbdbone.duplicate_collider"
    bl_label = "Duplicate Collider"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        idx = sim_pg.active_collider_index
        if not (0 <= idx < len(sim_pg.colliders)):
            return {"CANCELLED"}
        src = sim_pg.colliders[idx]
        set_syncing_ui(True)
        try:
            dst = sim_pg.colliders.add()
            for prop in ("enabled", "shape_type", "radius", "height", "box_size", "corner_radius",
                         "collision_layer", "friction", "restitution", "inverted",
                         "attach_mode", "bone_name", "offset_location", "offset_rotation_euler", "target_object"):
                setattr(dst, prop, getattr(src, prop))
            dst.name = f"{src.name}_Copy"
            if src.attach_mode == "WORLD" and src.shape_type != "PLANE":
                loc = list(dst.offset_location)
                loc[0] += 0.04
                dst.offset_location = tuple(loc)
            sim_pg.active_collider_index = len(sim_pg.colliders) - 1
        finally:
            set_syncing_ui(False)
        SimulationManager.get_instance().tag_redraw(context)
        return {"FINISHED"}


class XPBDBONE_OT_fit_collider_to_bone(_SetupArmaturePollMixin, Operator):
    """Automatically fit the selected collider's position, rotation, and length to its assigned bone"""

    bl_idname = "xpbdbone.fit_collider_to_bone"
    bl_label = "Fit Collider to Bone"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        idx = sim_pg.active_collider_index
        if not (0 <= idx < len(sim_pg.colliders)):
            return {"CANCELLED"}
        col = sim_pg.colliders[idx]
        if col.attach_mode != "BONE":
            self.report({"WARNING"}, "Fit to Bone requires Attach Mode = Bone")
            return {"CANCELLED"}
        if not _fit_collider_to_bone_geometry(arm, col):
            self.report({"WARNING"}, "Assign a valid Bone name first")
            return {"CANCELLED"}
        SimulationManager.get_instance().tag_redraw(context)
        return {"FINISHED"}


class XPBDBONE_OT_reset_collider_offset(_SetupArmaturePollMixin, Operator):
    """Reset the selected collider's local offset location and rotation to zero"""

    bl_idname = "xpbdbone.reset_collider_offset"
    bl_label = "Reset Collider Offset"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        idx = sim_pg.active_collider_index
        if not (0 <= idx < len(sim_pg.colliders)):
            return {"CANCELLED"}
        col = sim_pg.colliders[idx]
        set_syncing_ui(True)
        try:
            col.offset_location = (0.0, 0.0, 0.0)
            col.offset_rotation_euler = (math.radians(90.0), 0.0, 0.0) if col.shape_type == "PLANE" else (0.0, 0.0, 0.0)
        finally:
            set_syncing_ui(False)
        SimulationManager.get_instance().tag_redraw(context)
        return {"FINISHED"}


class XPBDBONE_OT_scale_collider_step(_SetupArmaturePollMixin, Operator):
    """Uniformly scale the active collider dimensions by a multiplier"""

    bl_idname = "xpbdbone.scale_collider_step"
    bl_label = "Scale Collider"
    bl_options = {"REGISTER", "UNDO"}

    factor: FloatProperty(name="Factor", default=1.1, min=0.1, max=10.0)

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        idx = sim_pg.active_collider_index
        if not (0 <= idx < len(sim_pg.colliders)):
            return {"CANCELLED"}
        col = sim_pg.colliders[idx]
        f = float(self.factor)
        set_syncing_ui(True)
        try:
            col.radius = clamp(float(col.radius) * f, 0.005, 5.0)
            col.height = clamp(float(col.height) * f, float(col.radius) * 2.0, 10.0)
            col.box_size = tuple(clamp(float(v) * f, 0.01, 10.0) for v in col.box_size)
            max_cr = min(col.box_size) * 0.5
            col.corner_radius = clamp(float(col.corner_radius) * f, 0.0, max_cr)
        finally:
            set_syncing_ui(False)
        SimulationManager.get_instance().tag_redraw(context)
        return {"FINISHED"}


class XPBDBONE_OT_assign_active_bone_to_collider(_SetupArmaturePollMixin, Operator):
    """Attach selected collider to the currently active Armature bone"""

    bl_idname = "xpbdbone.assign_active_bone_to_collider"
    bl_label = "Use Active Bone"
    bl_options = {"REGISTER", "UNDO"}

    auto_fit: BoolProperty(name="Auto Fit", default=True)

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        idx = sim_pg.active_collider_index
        bname = _active_bone_name(context, arm)
        if not (0 <= idx < len(sim_pg.colliders)) or not bname:
            self.report({"WARNING"}, "Select a bone and a collider first")
            return {"CANCELLED"}
        col = sim_pg.colliders[idx]
        set_syncing_ui(True)
        try:
            col.attach_mode = "BONE"
            col.bone_name = bname
            if self.auto_fit:
                _fit_collider_to_bone_geometry(arm, col)
        finally:
            set_syncing_ui(False)
        SimulationManager.get_instance().tag_redraw(context)
        self.report({"INFO"}, f"Attached '{col.name}' -> '{bname}'")
        return {"FINISHED"}


class XPBDBONE_OT_add_object_collider(_ArmaturePollMixin, Operator):
    """Create a Scene Object collider from another selected Mesh/Empty object"""

    bl_idname = "xpbdbone.add_object_collider"
    bl_label = "+ Object Collider"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        other = None
        for obj in getattr(context, "selected_objects", ()) or ():
            if obj != arm:
                other = obj
                break

        set_syncing_ui(True)
        try:
            col = sim_pg.colliders.add()
            col.enabled = True
            col.attach_mode = "OBJECT"
            col.collision_layer = 1
            col.friction = 0.25
            if other is not None:
                col.target_object = other
                col.name = f"Col_{other.name}"
                dims = other.dimensions
                if dims.length_squared > 1e-6:
                    col.shape_type = "ROUNDED_BOX"
                    sx = max(0.02, float(dims.x))
                    sy = max(0.02, float(dims.y))
                    sz = max(0.02, float(dims.z))
                    col.box_size = (sx, sy, sz)
                    col.corner_radius = min(sx, sy, sz) * 0.15
                else:
                    col.shape_type = "SPHERE"
                    col.radius = 0.15
            else:
                col.name = f"ObjCollider_{len(sim_pg.colliders)}"
                col.shape_type = "SPHERE"
                col.radius = 0.15
            sim_pg.active_collider_index = len(sim_pg.colliders) - 1
            if sim_pg.collider_edit_mode == "OFF":
                sim_pg.collider_edit_mode = "SIZE"
            sim_pg.is_setup = True
        finally:
            set_syncing_ui(False)

        SimulationManager.get_instance().tag_redraw(context)
        if other is None:
            self.report({"INFO"}, "Added Object Collider — assign Target Object in the inspector")
        else:
            self.report({"INFO"}, f"Added Object Collider linked to '{other.name}'")
        return {"FINISHED"}


class XPBDBONE_OT_pick_collider_3d(_SetupArmaturePollMixin, Operator):
    """Click a collider wireframe in the 3D Viewport to select and edit it"""

    bl_idname = "xpbdbone.pick_collider_3d"
    bl_label = "Pick Collider in 3D"
    bl_options = {"REGISTER"}

    _arm_name: str = ""

    def _finish(self, context):
        if context.scene and hasattr(context.scene, "xpbd_bone_physics_ui"):
            context.scene.xpbd_bone_physics_ui.is_pick_collider_active = False
        if context.area:
            context.area.header_text_set(None)
            context.area.tag_redraw()
        if context.window:
            try:
                context.window.cursor_modal_restore()
            except Exception:
                pass

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Run Pick Collider 3D inside a 3D Viewport")
            return {"CANCELLED"}
        arm = _active_armature(context)
        if arm is None or not arm.xpbd_bone_physics.colliders:
            self.report({"WARNING"}, "No colliders to pick")
            return {"CANCELLED"}
        self._arm_name = arm.name
        arm.xpbd_bone_physics.gizmo_show_colliders = True
        context.scene.xpbd_bone_physics_ui.is_pick_collider_active = True
        context.area.header_text_set("Click a Collider wireframe in 3D Viewport | MMB Orbit | RMB/ESC Cancel")
        try:
            context.window.cursor_modal_set("EYEDROPPER")
        except Exception:
            pass
        context.window_manager.modal_handler_add(self)
        SimulationManager.get_instance().tag_redraw(context)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        arm = bpy.data.objects.get(self._arm_name) or _active_armature(context)
        if arm is None:
            self._finish(context)
            return {"CANCELLED"}

        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self._finish(context)
            return {"CANCELLED"}

        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
            return {"PASS_THROUGH"}
        if event.alt and event.type == "LEFTMOUSE":
            return {"PASS_THROUGH"}

        region = context.region
        rv3d = context.region_data
        if region is None or rv3d is None:
            return {"PASS_THROUGH"}
        if not (0 <= event.mouse_region_x <= region.width and 0 <= event.mouse_region_y <= region.height):
            return {"PASS_THROUGH"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            coord = (event.mouse_region_x, event.mouse_region_y)
            ro = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
            rd = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
            sess = SimulationManager.get_instance().get_session(arm)
            hit_idx = pick_collider_by_ray(arm, ro, rd, sess=sess)
            self._finish(context)
            if hit_idx >= 0:
                sim_pg = arm.xpbd_bone_physics
                sim_pg.active_collider_index = hit_idx
                if sim_pg.collider_edit_mode == "OFF":
                    sim_pg.collider_edit_mode = "SIZE"
                SimulationManager.get_instance().tag_redraw(context)
                self.report({"INFO"}, f"Selected collider '{sim_pg.colliders[hit_idx].name}'")
                return {"FINISHED"}
            self.report({"INFO"}, "No collider hit at cursor")
            return {"CANCELLED"}

        return {"RUNNING_MODAL"}


class XPBDBONE_OT_select_linked_armature(Operator):
    """Select the Armature driving the currently selected mesh or object"""

    bl_idname = "xpbdbone.select_linked_armature"
    bl_label = "Select Linked Armature"
    bl_options = {"REGISTER", "UNDO"}

    enter_pose: BoolProperty(name="Enter Pose Mode", default=False)

    @classmethod
    def poll(cls, context):
        return find_linked_armature(getattr(context, "active_object", None)) is not None

    def execute(self, context):
        arm = find_linked_armature(getattr(context, "active_object", None))
        if arm is None:
            return {"CANCELLED"}
        if getattr(context, "mode", "OBJECT") != "OBJECT":
            try:
                bpy.ops.object.mode_set(mode="OBJECT")
            except RuntimeError:
                pass
        for obj in list(getattr(context, "selected_objects", ()) or ()):
            obj.select_set(False)
        try:
            arm.hide_set(False)
        except Exception:
            pass
        arm.select_set(True)
        context.view_layer.objects.active = arm
        if self.enter_pose:
            try:
                bpy.ops.object.mode_set(mode="POSE")
            except RuntimeError:
                pass
        SimulationManager.get_instance().tag_redraw(context)
        return {"FINISHED"}


class XPBDBONE_OT_finish_3d_edit(_ArmaturePollMixin, Operator):
    """Exit active 3D viewport shape or collider handle editing"""

    bl_idname = "xpbdbone.finish_3d_edit"
    bl_label = "Done Editing 3D"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        sim_pg.shape_edit_3d = False
        sim_pg.collider_edit_mode = "OFF"
        if context.scene and hasattr(context.scene, "xpbd_bone_physics_ui"):
            context.scene.xpbd_bone_physics_ui.is_pick_collider_active = False
        SimulationManager.get_instance().tag_redraw(context)
        return {"FINISHED"}


class XPBDBONE_OT_cycle_gizmo_depth(Operator):
    """Cycle XPBD gizmo viewport depth mode (X-Ray -> In Front -> Occluded)"""

    bl_idname = "xpbdbone.cycle_gizmo_depth"
    bl_label = "Cycle Gizmo Depth Mode"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return find_linked_armature(getattr(context, "active_object", None)) is not None

    def execute(self, context):
        arm = find_linked_armature(getattr(context, "active_object", None))
        if arm is None or not hasattr(arm, "xpbd_bone_physics"):
            return {"CANCELLED"}
        sim_pg = arm.xpbd_bone_physics
        order = ("XRAY", "IN_FRONT", "OCCLUDED")
        cur = getattr(sim_pg, "gizmo_depth_mode", "XRAY")
        idx = order.index(cur) if cur in order else 0
        sim_pg.gizmo_depth_mode = order[(idx + 1) % len(order)]
        SimulationManager.get_instance().tag_redraw(context)
        return {"FINISHED"}


class XPBDBONE_OT_pattern_sync_group(_SetupArmaturePollMixin, Operator):
    """Infer naming pattern from checked (or active) fixed chain(s) and auto-fix/fill all matching chains in the active group"""

    bl_idname = "xpbdbone.pattern_sync_group"
    bl_label = "Pattern Sync Group Chains"
    bl_options = {"REGISTER", "UNDO"}

    apply_mode: EnumProperty(
        name="Sync Mode",
        items=[
            (
                "UPDATE_AND_FILL",
                "Update & Fill",
                "Fix overlapping chains in-place, clean duplicate fragments, and add missing ones",
            ),
            (
                "REPLACE_GROUP",
                "Replace Group",
                "Replace all chains in the active group with the verified pattern series",
            ),
        ],
        default="UPDATE_AND_FILL",
    )
    fallback_to_leaf: BoolProperty(
        name="Fallback to Leaf if End Missing",
        description="When an inferred End Bone does not exist on a strand, walk downward to its deepest bone",
        default=True,
    )
    rebuild_links: BoolProperty(
        name="Rebuild Group Cloth Links",
        description="Remove stale neighbor links touching this group and regenerate ring+shear links",
        default=False,
    )
    link_close_loop: BoolProperty(
        name="Close Cloth Ring",
        description="Connect the ring closed loop when regenerating cloth cross-links (OFF for open capes)",
        default=True,
    )
    sync_chain_settings: BoolProperty(
        name="Copy Example Chain Settings",
        description="Apply the example chain's shape, physics, limits, and curves across synced chains",
        default=True,
    )
    clear_selection: BoolProperty(
        name="Clear Checkboxes After Sync",
        description="Uncheck group chain checkboxes automatically after Pattern Sync completes",
        default=True,
    )

    @classmethod
    def poll(cls, context):
        arm = _active_armature(context)
        return arm is not None and bool(arm.xpbd_bone_physics.active_group_name)

    def invoke(self, context, event):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        gname = sim_pg.active_group_name
        group_bones = _group_bones_with_endpoints(arm, gname)
        self.rebuild_links = _count_group_links_by_bones(sim_pg, group_bones) > 0
        self.link_close_loop = gname.strip().lower() != "cape"
        return context.window_manager.invoke_props_dialog(self, width=380)

    def draw(self, context):
        layout = self.layout
        arm = _active_armature(context)
        if arm is None:
            return
        sim_pg = arm.xpbd_bone_physics
        gname = sim_pg.active_group_name
        plan = build_pattern_sync_plan(
            arm.data,
            sim_pg,
            gname,
            apply_mode=self.apply_mode,
            fallback_to_leaf=self.fallback_to_leaf,
        )

        group_idxs = _group_chain_indices(arm, gname)
        if plan.used_checked_examples:
            ex_txt = f"Examples: {len(plan.example_indices)} checked chain(s)"
        elif plan.example_indices:
            ex_ch = sim_pg.chains[plan.example_indices[0]]
            ex_txt = f"Example: active chain '{ex_ch.chain_name}'"
        else:
            ex_txt = "No example chain"

        hdr = layout.box()
        hdr.label(text=f"Group: {gname} ({len(group_idxs)} current)", icon="GROUP_BONE")
        hdr.label(text=ex_txt, icon="EYEDROPPER")

        if not plan.ok:
            err = layout.box()
            err.alert = True
            err.label(text=plan.error_message, icon="ERROR")
            tip = err.row()
            tip.enabled = False
            tip.label(text="Tip: Fix 1-2 chains, check their boxes, then click Pattern Sync.")
        else:
            pbox = layout.box()
            pbox.label(text=f"Root: {plan.root_pattern_display}", icon="BONE_DATA")
            pbox.label(text=f"End:  {plan.end_pattern_display}", icon="CONSTRAINT_BONE")
            if self.apply_mode == "UPDATE_AND_FILL":
                parts = [
                    f"Matched {len(plan.candidates)}",
                    f"Update {plan.update_count}",
                    f"Add {plan.add_count}",
                ]
                if plan.remove_fragment_count > 0:
                    parts.append(f"Clean {plan.remove_fragment_count} dup")
                if plan.fallback_count > 0:
                    parts.append(f"{plan.fallback_count} leaf fallback")
                pbox.label(text=" · ".join(parts), icon="INFO")
            else:
                pbox.label(
                    text=f"Replace {len(group_idxs)} chain(s) -> {len(plan.candidates)} verified chain(s)",
                    icon="INFO",
                )

            preview = pbox.column(align=True)
            preview.enabled = False
            cands = plan.candidates
            show_cands = cands if len(cands) <= 4 else [*cands[:3], None, cands[-1]]
            for cand in show_cands:
                if cand is None:
                    preview.label(text=f"   ... ({len(cands) - 4} more) ...")
                    continue
                tag = " [leaf]" if cand.used_fallback else ""
                end_disp = cand.end_bone or "(Subtree)"
                preview.label(text=f"{cand.root_bone} -> {end_disp}{tag}")

        opts = layout.box()
        mrow = opts.row(align=True)
        mrow.prop(self, "apply_mode", expand=True)
        opts.prop(self, "fallback_to_leaf")
        opts.prop(self, "sync_chain_settings")
        opts.prop(self, "rebuild_links")
        if self.rebuild_links:
            sub = opts.row()
            sub.separator(factor=2.0)
            sub.prop(self, "link_close_loop")
        opts.prop(self, "clear_selection")

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        gname = sim_pg.active_group_name
        if not gname:
            return {"CANCELLED"}

        plan = build_pattern_sync_plan(
            arm.data,
            sim_pg,
            gname,
            apply_mode=self.apply_mode,
            fallback_to_leaf=self.fallback_to_leaf,
        )
        if not plan.ok:
            self.report({"WARNING"}, plan.error_message)
            return {"CANCELLED"}

        old_group_bones = _group_bones_with_endpoints(arm, gname)
        tuning_snap = _snapshot_chain_tuning(sim_pg.chains[plan.example_indices[0]])
        group_idxs = _group_chain_indices(arm, gname)

        updated = 0
        added = 0
        removed_dups = 0

        set_syncing_ui(True)
        try:
            if self.apply_mode == "UPDATE_AND_FILL":
                to_remove: Set[int] = set()
                for act in plan.actions:
                    cand = act.candidate
                    if act.action == "UPDATE":
                        ch = sim_pg.chains[act.target_chain_index]
                        ch.chain_name = cand.chain_name
                        ch.group_name = gname
                        ch.root_bone = cand.root_bone
                        ch.end_bone = cand.end_bone
                        if self.sync_chain_settings:
                            _apply_chain_tuning_snapshot(tuning_snap, ch)
                        updated += 1
                    elif act.action == "KEEP":
                        if self.sync_chain_settings and act.target_chain_index != plan.example_indices[0]:
                            _apply_chain_tuning_snapshot(tuning_snap, sim_pg.chains[act.target_chain_index])
                    to_remove.update(act.remove_fragment_indices)

                for act in plan.actions:
                    if act.action != "ADD":
                        continue
                    cand = act.candidate
                    ch = sim_pg.chains.add()
                    ch.chain_name = cand.chain_name
                    ch.group_name = gname
                    ch.root_bone = cand.root_bone
                    ch.end_bone = cand.end_bone
                    _apply_chain_tuning_snapshot(tuning_snap, ch)
                    added += 1

                for ridx in sorted(to_remove, reverse=True):
                    sim_pg.chains.remove(ridx)
                    removed_dups += 1
            else:
                removed_dups = len(group_idxs)
                for ridx in sorted(group_idxs, reverse=True):
                    sim_pg.chains.remove(ridx)
                for cand in plan.candidates:
                    ch = sim_pg.chains.add()
                    ch.chain_name = cand.chain_name
                    ch.group_name = gname
                    ch.root_bone = cand.root_bone
                    ch.end_bone = cand.end_bone
                    _apply_chain_tuning_snapshot(tuning_snap, ch)
                    added += 1

            if self.clear_selection:
                for ch in sim_pg.chains:
                    cg = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
                    if cg == gname:
                        ch.ui_selected = False

            if self.rebuild_links:
                new_group_bones = _group_bones_with_endpoints(arm, gname)
                purge_bones = old_group_bones | new_group_bones
                for li in range(len(sim_pg.neighbor_links) - 1, -1, -1):
                    nl = sim_pg.neighbor_links[li]
                    if nl.bone_a in purge_bones or nl.bone_b in purge_bones:
                        sim_pg.neighbor_links.remove(li)
        finally:
            set_syncing_ui(False)

        links_added = 0
        if self.rebuild_links:
            new_group_idxs = _group_chain_indices(arm, gname)
            if len(new_group_idxs) >= 2:
                links_added = auto_generate_cross_links_angular(
                    arm,
                    new_group_idxs,
                    close_loop=self.link_close_loop,
                    stretch_compliance=0.0004,
                    compress_compliance=0.15,
                    add_shear_links=True,
                    shear_compliance=0.004,
                )

        refresh_groups_cache(sim_pg)
        _select_group_by_name(sim_pg, gname)
        first_idxs = _group_chain_indices(arm, gname)
        if first_idxs:
            sim_pg.active_chain_index = first_idxs[0]
        ensure_all_group_curves(arm)
        _rebuild_and_redraw(context, arm, preserve_state=True)

        if self.apply_mode == "REPLACE_GROUP":
            msg = f"Pattern Sync replaced group '{gname}' with {added} verified chain(s)"
        else:
            msg = f"Pattern Sync '{gname}': updated {updated}, added {added}, removed {removed_dups} duplicate(s)"
        if self.rebuild_links:
            msg += f", rebuilt {links_added} cloth link(s)"
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class XPBDBONE_OT_set_group_collision_mask(_SetupArmaturePollMixin, Operator):
    """Enable all (1-8) or clear all collision mask bits on the active Chain Group"""

    bl_idname = "xpbdbone.set_group_collision_mask"
    bl_label = "Set Group Collision Mask"
    bl_options = {"REGISTER", "UNDO"}

    action: EnumProperty(
        name="Action",
        items=[
            ("ALL", "All (1-8)", "Enable collision with layers 1-8 (bitmask 255)"),
            ("NONE", "None", "Disable all collision mask bits (bitmask 0)"),
        ],
        default="ALL",
    )

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        if not sim_pg.active_group_name:
            self.report({"WARNING"}, "No active group selected.")
            return {"CANCELLED"}
        sim_pg.group_tuner.collision_mask = 255 if self.action == "ALL" else 0
        # Explicitly propagate to active group's chains via GroupTuner update helper
        gname = sim_pg.active_group_name
        mask_val = int(sim_pg.group_tuner.collision_mask)
        for ch in sim_pg.chains:
            cg = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
            if cg == gname:
                ch.collision_mask = mask_val
        _rebuild_and_redraw(context, arm, preserve_state=True)
        return {"FINISHED"}


class XPBDBONE_OT_init_layer_names(_ArmaturePollMixin, Operator):
    """Initialize or reset custom labels for collision layers 1-8"""

    bl_idname = "xpbdbone.init_layer_names"
    bl_label = "Layer Names"
    bl_options = {"REGISTER", "UNDO"}

    reset: BoolProperty(
        name="Reset to Defaults",
        description="Reset all layer names back to Layer 1 .. Layer 8",
        default=False,
    )

    def execute(self, context):
        arm = _active_armature(context)
        sim_pg = arm.xpbd_bone_physics
        ensure_layer_names(sim_pg)
        if self.reset:
            for idx in range(min(8, len(sim_pg.layer_names))):
                sim_pg.layer_names[idx].name = f"Layer {idx + 1}"
        SimulationManager.get_instance().tag_redraw(context)
        return {"FINISHED"}


CLASSES = (
    XPBDBONE_OT_one_click_setup,
    XPBDBONE_OT_manual_init,
    XPBDBONE_OT_smart_detect,
    XPBDBONE_OT_add_chain_from_active_bone,
    XPBDBONE_OT_add_chains_from_selected,
    XPBDBONE_OT_remove_chain,
    XPBDBONE_OT_rename_group,
    XPBDBONE_OT_select_group_bones,
    XPBDBONE_OT_move_chain_to_group,
    XPBDBONE_OT_select_chains_batch,
    XPBDBONE_OT_move_selected_chains_to_group,
    XPBDBONE_OT_delete_group,
    XPBDBONE_OT_apply_group_preset,
    XPBDBONE_OT_apply_curve_preset,
    XPBDBONE_OT_init_curve_editor,
    XPBDBONE_OT_clear_group_filter,
    XPBDBONE_OT_link_group_angular,
    XPBDBONE_OT_link_group_nearest,
    XPBDBONE_OT_clear_group_links,
    XPBDBONE_OT_auto_humanoid_colliders,
    XPBDBONE_OT_add_collider,
    XPBDBONE_OT_add_object_collider,
    XPBDBONE_OT_add_floor_collider,
    XPBDBONE_OT_duplicate_collider,
    XPBDBONE_OT_fit_collider_to_bone,
    XPBDBONE_OT_reset_collider_offset,
    XPBDBONE_OT_scale_collider_step,
    XPBDBONE_OT_assign_active_bone_to_collider,
    XPBDBONE_OT_pick_collider_3d,
    XPBDBONE_OT_mirror_collider_lr,
    XPBDBONE_OT_remove_collider,
    XPBDBONE_OT_toggle_live_sim,
    XPBDBONE_OT_reset_sim,
    XPBDBONE_OT_rebuild_sim,
    XPBDBONE_OT_toggle_wind,
    XPBDBONE_OT_poke_impulse,
    XPBDBONE_OT_bake_keyframes,
    XPBDBONE_OT_clear_baked_keyframes,
    XPBDBONE_OT_add_bone_override,
    XPBDBONE_OT_remove_bone_override,
    XPBDBONE_OT_select_linked_armature,
    XPBDBONE_OT_finish_3d_edit,
    XPBDBONE_OT_cycle_gizmo_depth,
    XPBDBONE_OT_assign_selected_to_group,
    XPBDBONE_OT_remove_selected_chains,
    XPBDBONE_OT_pattern_sync_group,
    XPBDBONE_OT_set_group_collision_mask,
    XPBDBONE_OT_init_layer_names,
)
