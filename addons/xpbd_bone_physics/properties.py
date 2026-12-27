"""Blender RNA PropertyGroups for XPBD Bone Physics (.blend persistent)."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import AddonPreferences, PropertyGroup

from .core.cloth_presets import CLOTH_PRESET_ITEMS


_SYNCING_UI: bool = False


def set_syncing_ui(flag: bool) -> None:
    global _SYNCING_UI
    _SYNCING_UI = bool(flag)


def is_syncing_ui() -> bool:
    return _SYNCING_UI


def _find_owning_sim_object(datablock_or_pg):
    """Resolve the owning Armature OR Standalone Cloth Mesh Object for an RNA PropertyGroup."""
    if datablock_or_pg is None:
        return None
    owner = getattr(datablock_or_pg, "id_data", None)
    if isinstance(owner, bpy.types.Object):
        if owner.type == "ARMATURE":
            return owner
        if owner.type == "MESH" and hasattr(owner, "xpbd_bone_physics") and owner.xpbd_bone_physics.is_standalone_cloth:
            return owner
    ctx_obj = getattr(bpy.context, "active_object", None)
    if ctx_obj is not None:
        if ctx_obj.type == "ARMATURE":
            return ctx_obj
        if ctx_obj.type == "MESH" and hasattr(ctx_obj, "xpbd_bone_physics") and ctx_obj.xpbd_bone_physics.is_standalone_cloth:
            return ctx_obj
    return None


def _find_owning_armature(datablock_or_pg):
    """Resolve the Armature Object owning an RNA PropertyGroup."""
    owner = _find_owning_sim_object(datablock_or_pg)
    if owner is not None and owner.type == "ARMATURE":
        return owner
    ctx_obj = getattr(bpy.context, "active_object", None)
    if ctx_obj is not None and ctx_obj.type == "ARMATURE":
        return ctx_obj
    return None


def _mark_topology_dirty(self, _context=None) -> None:
    if _SYNCING_UI:
        return
    owner = _find_owning_sim_object(self)
    if owner is None:
        return
    from .core.manager import SimulationManager

    mgr = SimulationManager.get_instance()
    if owner.type == "ARMATURE":
        mgr.mark_topology_dirty(owner)
    else:
        cs = mgr.get_standalone_cloth_session(owner)
        if cs is not None:
            cs.mark_dirty()
        mgr.tag_redraw(_context)


def _sync_solver_settings(self, _context=None) -> None:
    if _SYNCING_UI:
        return
    owner = _find_owning_sim_object(self)
    if owner is None:
        return
    from .core.manager import SimulationManager

    mgr = SimulationManager.get_instance()
    if owner.type == "ARMATURE":
        mgr.sync_solver_settings(owner)
        sess = mgr.get_session(owner)
        if sess is not None:
            for c_cfg in owner.xpbd_bone_physics.cloth_meshes:
                m_obj = getattr(c_cfg, "mesh_object", None)
                if m_obj is not None:
                    cs = sess.cloth_sessions.get(int(m_obj.session_uid))
                    if cs is not None:
                        cs.sync_settings(owner, c_cfg)
    else:
        cs = mgr.get_standalone_cloth_session(owner)
        if cs is not None and owner.xpbd_bone_physics.cloth_meshes:
            cs.sync_settings(owner, owner.xpbd_bone_physics.cloth_meshes[0])
        mgr.tag_redraw(_context)


def _on_live_sim_toggled(self, _context=None) -> None:
    if _SYNCING_UI:
        return
    owner = _find_owning_sim_object(self)
    if owner is None:
        return
    from .core.manager import SimulationManager

    mgr = SimulationManager.get_instance()
    if self.live_viewport_sim:
        mgr.enable_live_for_armature(owner)
    else:
        mgr.disable_live_for_armature(owner)


def _on_preview_motion_changed(self, _context=None) -> None:
    if _SYNCING_UI:
        return
    arm = _find_owning_armature(self)
    if arm is None:
        return
    from .core.manager import SimulationManager

    SimulationManager.get_instance().set_preview_motion_mode(arm, self.preview_motion_mode)


def _on_gizmo_prop_changed(self, context=None) -> None:
    if _SYNCING_UI:
        return
    owner = _find_owning_sim_object(self)
    if owner is not None:
        from .core.manager import SimulationManager

        SimulationManager.get_instance().tag_redraw(context)


def _resolve_cloth_cfg_and_session(datablock_or_pg):
    """Find owning object, matching ClothMeshConfig, and active ClothMeshSession (if built)."""
    owner = _find_owning_sim_object(datablock_or_pg)
    if owner is None:
        return (None, None, None)
    from .core.manager import SimulationManager

    mgr = SimulationManager.get_instance()
    cloth_cfg = datablock_or_pg if hasattr(datablock_or_pg, "mesh_object") else None
    if owner.type == "MESH":
        if cloth_cfg is None and owner.xpbd_bone_physics.cloth_meshes:
            cloth_cfg = owner.xpbd_bone_physics.cloth_meshes[0]
        return (owner, cloth_cfg, mgr.get_standalone_cloth_session(owner))

    sess = mgr.get_session(owner)
    if cloth_cfg is None:
        sim_pg = owner.xpbd_bone_physics
        if 0 <= sim_pg.active_cloth_index < len(sim_pg.cloth_meshes):
            cloth_cfg = sim_pg.cloth_meshes[sim_pg.active_cloth_index]
    m_obj = getattr(cloth_cfg, "mesh_object", None) if cloth_cfg is not None else None
    cs = sess.cloth_sessions.get(int(m_obj.session_uid)) if (sess is not None and m_obj is not None) else None
    return (owner, cloth_cfg, cs)


def _sync_cloth_settings(self, context=None) -> None:
    if _SYNCING_UI:
        return
    owner, cloth_cfg, cs = _resolve_cloth_cfg_and_session(self)
    if owner is None or cloth_cfg is None:
        return
    if cs is not None:
        cs.sync_settings(owner, cloth_cfg)
    from .core.manager import SimulationManager

    SimulationManager.get_instance().tag_redraw(context)


def _sync_cloth_material(self, context=None) -> None:
    """Update cloth material constraints in-place during live sim without rebuilding proxy or snapping pose."""
    if _SYNCING_UI:
        return
    owner, cloth_cfg, cs = _resolve_cloth_cfg_and_session(self)
    if owner is None or cloth_cfg is None:
        return
    if cs is not None:
        cs.sync_material_params(owner, cloth_cfg)
    from .core.manager import SimulationManager

    SimulationManager.get_instance().tag_redraw(context)


def _mark_cloth_dirty(self, context=None) -> None:
    if _SYNCING_UI:
        return
    owner, _cloth_cfg, cs = _resolve_cloth_cfg_and_session(self)
    if owner is None:
        return
    if cs is not None:
        cs.mark_dirty()
    from .core.manager import SimulationManager

    SimulationManager.get_instance().tag_redraw(context)


def _on_collider_edit_mode_changed(self, context=None) -> None:
    if _SYNCING_UI:
        return
    if self.collider_edit_mode != "OFF" and not self.gizmo_enabled:
        set_syncing_ui(True)
        try:
            self.gizmo_enabled = True
        finally:
            set_syncing_ui(False)
    _on_gizmo_prop_changed(self, context)


def _on_shape_edit_3d_changed(self, context=None) -> None:
    if _SYNCING_UI:
        return
    if self.shape_edit_3d and not self.gizmo_enabled:
        set_syncing_ui(True)
        try:
            self.gizmo_enabled = True
        finally:
            set_syncing_ui(False)
    _on_gizmo_prop_changed(self, context)


def _on_sync_selection_toggled(self, context=None) -> None:
    if _SYNCING_UI:
        return
    arm = _find_owning_armature(self)
    if arm is None:
        return
    from .core.manager import SimulationManager

    mgr = SimulationManager.get_instance()
    if self.sync_selection_from_viewport:
        mgr.sync_active_selection_from_bone(arm, context=context, force=True)
    else:
        mgr.tag_redraw(context)


def refresh_groups_cache(sim_pg) -> None:
    """Rebuild sim_pg.groups from sim_pg.chains preserving selection where possible."""
    global _SYNCING_UI
    prev_name = sim_pg.active_group_name
    counts: dict[str, int] = {}
    any_enabled: dict[str, bool] = {}
    rep_shape: dict[str, str] = {}
    bones_by_grp: dict[str, set[str]] = {}
    order: list[str] = []

    arm = _find_owning_armature(sim_pg)
    arm_data = arm.data if (arm is not None and isinstance(getattr(arm, "data", None), bpy.types.Armature)) else None
    expand_fn = None
    if arm_data is not None:
        try:
            from .core.auto_setup import expand_chain_bones

            expand_fn = expand_chain_bones
        except Exception:
            expand_fn = None

    for ch in sim_pg.chains:
        gname = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
        if gname not in counts:
            counts[gname] = 0
            any_enabled[gname] = False
            rep_shape[gname] = ch.shape_type
            bones_by_grp[gname] = set()
            order.append(gname)
        counts[gname] += 1
        if ch.enabled:
            any_enabled[gname] = True
        if expand_fn is not None and ch.root_bone:
            for bn in expand_fn(arm_data, ch.root_bone, ch.end_bone):
                bones_by_grp[gname].add(bn)

    old_sync = _SYNCING_UI
    _SYNCING_UI = True
    try:
        sim_pg.groups.clear()
        sel_idx = 0
        for idx, gname in enumerate(order):
            it = sim_pg.groups.add()
            it.name = gname
            it.chain_count = counts[gname]
            it.bone_count = len(bones_by_grp[gname])
            it.shape_type = rep_shape[gname]
            it.enabled = any_enabled[gname]
            if gname == prev_name:
                sel_idx = idx
        if order:
            sim_pg.active_group_index = min(sel_idx, len(order) - 1)
            sim_pg.active_group_name = order[sim_pg.active_group_index]
        else:
            sim_pg.active_group_index = 0
            sim_pg.active_group_name = ""
    finally:
        _SYNCING_UI = old_sync

    sync_group_tuner_from_active_group(sim_pg)


def _on_group_item_enabled_changed(self, _context=None) -> None:
    """Propagate UIList group checkbox toggle to all member chains and Group Tuner."""
    global _SYNCING_UI
    if _SYNCING_UI:
        return
    arm = _find_owning_armature(self)
    if arm is None or not hasattr(arm, "xpbd_bone_physics"):
        return
    sim_pg = arm.xpbd_bone_physics
    gname = (self.name or "").strip()
    if not gname:
        return

    old_sync = _SYNCING_UI
    _SYNCING_UI = True
    try:
        for ch in sim_pg.chains:
            cg = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
            if cg == gname:
                ch.enabled = bool(self.enabled)
        if gname == sim_pg.active_group_name:
            sim_pg.group_tuner.enabled = bool(self.enabled)
    finally:
        _SYNCING_UI = old_sync

    from .core.manager import SimulationManager

    SimulationManager.get_instance().mark_topology_dirty(arm)


def sync_group_tuner_from_active_group(sim_pg) -> None:
    """Copy representative chain values from active_group_name into sim_pg.group_tuner."""
    global _SYNCING_UI
    gname = sim_pg.active_group_name
    rep = None
    for ch in sim_pg.chains:
        cg = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
        if cg == gname:
            rep = ch
            break
    if rep is None:
        return

    gt = sim_pg.group_tuner
    old_sync = _SYNCING_UI
    _SYNCING_UI = True
    try:
        gt.enabled = rep.enabled
        gt.shape_type = rep.shape_type
        gt.shape_orientation_mode = rep.shape_orientation_mode
        gt.shape_rotation_offset_deg = rep.shape_rotation_offset_deg
        gt.writeback_mode = rep.writeback_mode
        gt.root_mode = rep.root_mode
        gt.body_mode = rep.body_mode
        gt.mass = rep.mass
        gt.radius = rep.radius
        gt.box_size = rep.box_size
        gt.corner_radius = rep.corner_radius
        gt.pose_stiffness = rep.pose_stiffness
        gt.positional_compliance = rep.positional_compliance
        gt.angular_compliance = rep.angular_compliance
        gt.joint_damping = rep.joint_damping
        gt.linear_drag = rep.linear_drag
        gt.angular_drag = rep.angular_drag
        gt.gravity_scale = rep.gravity_scale
        gt.wind_scale = rep.wind_scale
        gt.enable_tether = rep.enable_tether
        gt.tether_max_stretch = rep.tether_max_stretch
        gt.tether_compliance = rep.tether_compliance
        gt.joint_type = rep.joint_type
        gt.enable_swing_limit = rep.enable_swing_limit
        gt.swing_limit_deg_x = rep.swing_limit_deg_x
        gt.swing_limit_deg_z = rep.swing_limit_deg_z
        gt.enable_twist_limit = rep.enable_twist_limit
        gt.twist_min_deg = rep.twist_min_deg
        gt.twist_max_deg = rep.twist_max_deg
        gt.collision_layer = rep.collision_layer
        gt.collision_mask = rep.collision_mask
        gt.enable_self_collision = rep.enable_self_collision
        gt.friction = rep.friction
        gt.restitution = rep.restitution
        gt.aero_drag = rep.aero_drag
        gt.aero_lift = rep.aero_lift
        gt.bend_stiffness = rep.bend_stiffness
        gt.cloth_ring_bend_stiffness = rep.cloth_ring_bend_stiffness
        gt.cloth_compress_softness = rep.cloth_compress_softness
        gt.wind_phase_spread = rep.wind_phase_spread
        gt.hair_clump_cohesion = rep.hair_clump_cohesion
        gt.neighbor_link_anchor_mode = rep.neighbor_link_anchor_mode
        gt.capsule_fit_mode = rep.capsule_fit_mode
        gt.capsule_length_scale = rep.capsule_length_scale
        gt.capsule_length = rep.capsule_length

        for cname in ("mass_curve", "radius_curve", "pose_stiffness_curve"):
            src_c = getattr(rep, cname)
            dst_c = getattr(gt, cname)
            dst_c.enabled = src_c.enabled
            dst_c.p0 = src_c.p0
            dst_c.p1 = src_c.p1
            dst_c.p2 = src_c.p2
            dst_c.p3 = src_c.p3
            dst_c.t1 = src_c.t1
            dst_c.t2 = src_c.t2
    finally:
        _SYNCING_UI = old_sync


def _on_active_group_index_changed(self, _context=None) -> None:
    global _SYNCING_UI
    if _SYNCING_UI:
        return
    if 0 <= self.active_group_index < len(self.groups):
        self.active_group_name = self.groups[self.active_group_index].name
    else:
        self.active_group_name = ""

    if self.active_group_name and self.chains:
        cur_ok = (
            0 <= self.active_chain_index < len(self.chains)
            and ((self.chains[self.active_chain_index].group_name or self.chains[self.active_chain_index].chain_name or "Misc").strip() or "Misc")
            == self.active_group_name
        )
        if not cur_ok:
            old_sync = _SYNCING_UI
            _SYNCING_UI = True
            try:
                for i, ch in enumerate(self.chains):
                    cg = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
                    if cg == self.active_group_name:
                        self.active_chain_index = i
                        break
            finally:
                _SYNCING_UI = old_sync

    sync_group_tuner_from_active_group(self)
    _on_gizmo_prop_changed(self, _context)


def _apply_group_tuner_prop(gt_pg, prop_name: str, is_curve: bool = False) -> None:
    global _SYNCING_UI
    if _SYNCING_UI:
        return
    arm = _find_owning_armature(gt_pg)
    if arm is None or not hasattr(arm, "xpbd_bone_physics"):
        return
    sim_pg = arm.xpbd_bone_physics
    gname = sim_pg.active_group_name
    if not gname:
        return

    old_sync = _SYNCING_UI
    _SYNCING_UI = True
    try:
        for ch in sim_pg.chains:
            cg = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
            if cg != gname:
                continue
            if is_curve:
                src_c = getattr(gt_pg, prop_name)
                dst_c = getattr(ch, prop_name)
                dst_c.enabled = src_c.enabled
                dst_c.p0 = src_c.p0
                dst_c.p1 = src_c.p1
                dst_c.p2 = src_c.p2
                dst_c.p3 = src_c.p3
                dst_c.t1 = src_c.t1
                dst_c.t2 = src_c.t2
            else:
                setattr(ch, prop_name, getattr(gt_pg, prop_name))
        if prop_name in ("enabled", "shape_type") and 0 <= sim_pg.active_group_index < len(sim_pg.groups):
            setattr(sim_pg.groups[sim_pg.active_group_index], prop_name, getattr(gt_pg, prop_name))
    finally:
        _SYNCING_UI = old_sync

    from .core.manager import SimulationManager

    SimulationManager.get_instance().mark_topology_dirty(arm)


def _make_gt_updater(prop_name: str, is_curve: bool = False):
    def _upd(self, _ctx=None):
        _apply_group_tuner_prop(self, prop_name, is_curve=is_curve)
    return _upd


def _on_gt_curve_changed(self, _ctx=None) -> None:
    if _SYNCING_UI:
        return
    arm = _find_owning_armature(self)
    if arm is None or not hasattr(arm, "xpbd_bone_physics"):
        return
    try:
        rna_path = self.path_from_id()
    except Exception:
        rna_path = ""
    if ".group_tuner." in rna_path:
        cname = rna_path.rsplit(".", 1)[-1]
        if cname in ("mass_curve", "radius_curve", "pose_stiffness_curve"):
            _apply_group_tuner_prop(arm.xpbd_bone_physics.group_tuner, cname, is_curve=True)
            return
    _mark_topology_dirty(self)


NUM_COLLISION_LAYERS: int = 8


def ensure_layer_names(sim_pg) -> None:
    """Populate default Layer 1..8 entries on sim_pg.layer_names (operators/setup only)."""
    if sim_pg is None or not hasattr(sim_pg, "layer_names"):
        return
    if len(sim_pg.layer_names) >= NUM_COLLISION_LAYERS:
        for idx in range(NUM_COLLISION_LAYERS):
            if not (sim_pg.layer_names[idx].name or "").strip():
                sim_pg.layer_names[idx].name = f"Layer {idx + 1}"
        return
    old_sync = _SYNCING_UI
    set_syncing_ui(True)
    try:
        while len(sim_pg.layer_names) < NUM_COLLISION_LAYERS:
            idx = len(sim_pg.layer_names)
            it = sim_pg.layer_names.add()
            it.name = f"Layer {idx + 1}"
    finally:
        set_syncing_ui(old_sync)


def get_layer_label(sim_pg, idx: int, short: bool = False) -> str:
    """Read-only UI label for collision layer slot idx (0-based)."""
    default_name = f"Layer {idx + 1}"
    custom = ""
    if sim_pg is not None and hasattr(sim_pg, "layer_names") and 0 <= idx < len(sim_pg.layer_names):
        custom = (sim_pg.layer_names[idx].name or "").strip()
    if custom and custom != default_name:
        if short:
            trimmed = custom if len(custom) <= 7 else (custom[:6] + "…")
            return f"{idx + 1}:{trimmed}"
        return f"{idx + 1}: {custom}"
    return str(idx + 1) if short else default_name


def _make_mask_bit_get(bit: int):
    def _get(self) -> bool:
        return (int(self.collision_mask) & bit) != 0
    return _get


def _make_mask_bit_set(bit: int, is_group_tuner: bool = False, target: str = ""):
    tgt = target or ("group_tuner" if is_group_tuner else "chain")

    def _set(self, val: bool) -> None:
        m = int(self.collision_mask)
        self.collision_mask = (m | bit) if val else (m & ~bit)
        if tgt == "group_tuner":
            _apply_group_tuner_prop(self, "collision_mask")
        elif tgt == "cloth":
            _sync_cloth_settings(self)
        else:
            _mark_topology_dirty(self)
    return _set


def _make_layer_bit_get(bit: int):
    def _get(self) -> bool:
        return (int(self.collision_layer) & bit) != 0
    return _get


def _make_layer_bit_set(bit: int, target: str = "chain"):
    def _set(self, val: bool) -> None:
        cur = int(self.collision_layer)
        self.collision_layer = (cur | bit) if val else (cur & ~bit)
        if target == "group_tuner":
            _apply_group_tuner_prop(self, "collision_layer")
        elif target == "collider":
            _on_gizmo_prop_changed(self)
        else:
            _mark_topology_dirty(self)
    return _set


def _get_layer_preset(self) -> int:
    v = int(self.collision_layer)
    mapping = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4}
    return mapping.get(v, 5)


def _set_layer_preset(self, idx: int, is_group_tuner: bool = False) -> None:
    rev = {0: 1, 1: 2, 2: 4, 3: 8, 4: 16}
    if idx in rev:
        self.collision_layer = rev[idx]
        if is_group_tuner:
            _apply_group_tuner_prop(self, "collision_layer")
        else:
            _mark_topology_dirty(self)


def _set_collider_layer_preset(self, idx: int) -> None:
    rev = {0: 1, 1: 2, 2: 4, 3: 8, 4: 16}
    if idx in rev:
        self.collision_layer = rev[idx]
        _on_gizmo_prop_changed(self)


BODY_MODE_ITEMS = [
    ("KINEMATIC", "Kinematic", "Follows animation/parent strictly"),
    ("DYNAMIC", "Dynamic", "Fully simulated by XPBD physics"),
    ("DRIVEN", "Driven", "Simulated with active PoseDrive toward animation"),
]

ROOT_MODE_ITEMS = [
    ("KINEMATIC", "Pin Head", "Pin Root Bone's head to its Blender parent and simulate Root through End"),
    ("DYNAMIC", "Free Dynamic", "No head pin; Root Bone moves freely in space"),
    ("DRIVEN", "Free Driven", "No head pin; Root Bone follows target with active PoseDrive"),
]

OVERRIDE_BODY_MODE_ITEMS = [
    ("INHERIT", "Inherit", "Use chain's default root/body mode"),
    ("KINEMATIC", "Kinematic", "Follows animation strictly"),
    ("DYNAMIC", "Dynamic", "Fully simulated"),
    ("DRIVEN", "Driven", "Active PoseDrive toward animation"),
]

CHAIN_SHAPE_ITEMS = [
    ("CAPSULE", "Capsule", "Capsule rigid body along bone axis", "MESH_CAPSULE", 0),
    ("SPHERE", "Sphere", "Sphere rigid body at bone COM", "MESH_UVSPHERE", 1),
    ("BOX", "Box", "Oriented box rigid body", "MESH_CUBE", 2),
    ("ROUNDED_BOX", "R-Box", "Beveled rounded box SDF (recommended for Skirt/Tie)", "MOD_BEVEL", 3),
]

COLLIDER_SHAPE_ITEMS = [
    ("SPHERE", "Sphere", "Analytical sphere collider", "MESH_UVSPHERE", 0),
    ("CAPSULE", "Capsule", "Analytical capsule collider (local +Y axis)", "MESH_CAPSULE", 1),
    ("BOX", "Box", "Analytical box collider", "MESH_CUBE", 2),
    ("PLANE", "Plane", "Infinite half-space plane (normal = local +Y)", "MESH_GRID", 3),
    ("ROUNDED_BOX", "R-Box", "Beveled box collider", "MOD_BEVEL", 4),
]

BONE_AXIS_ITEMS = [
    ("AUTO", "Auto", "Infer bone segment axis from child/parent bone heads"),
    ("PLUS_Y", "+Y", "Local +Y axis"),
    ("MINUS_Y", "-Y", "Local -Y axis"),
    ("PLUS_X", "+X", "Local +X axis"),
    ("MINUS_X", "-X", "Local -X axis"),
    ("PLUS_Z", "+Z", "Local +Z axis"),
    ("MINUS_Z", "-Z", "Local -Z axis"),
]

WRITEBACK_ITEMS = [
    ("ROTATION_ONLY", "Rotation Only", "Apply simulated rotation while keeping bone head attached"),
    ("FULL_TRANSFORM", "Full Transform", "Apply both position and rotation (recommended for cloth rings)"),
]

SHAPE_ORIENT_ITEMS = [
    ("BONE_LOCAL", "Bone Local", "Align shape to bone's local axes"),
    ("RADIAL", "Radial (Skirt/Ring)", "Orient +Z radially outward from group ring centroid"),
    ("ALIGN_Y", "Align Y to Bone", "Align shape +Y to inferred bone segment axis"),
]

JOINT_TYPE_ITEMS = [
    ("SWING_TWIST", "Swing-Twist", "Cone swing limits + twist axis limits", "CON_ROTLIMIT", 0),
    ("HINGE", "Hinge", "Single-axis hinge joint", "ORIENTATION_LOCAL", 1),
    ("LOCKED", "Locked", "Rigidly lock relative orientation", "LOCKED", 2),
    ("FREE", "Free", "No angular limit", "UNLOCKED", 3),
]

GROUP_TUNER_TAB_ITEMS = [
    ("SHAPE", "Shape", "Collision shape, size, orientation, and thickness curve", "MESH_CAPSULE", 0),
    ("PHYSICS", "Motion", "Mass, stiffness, drag, damping, cloth/hair feel, and tethers", "FORCE_HARMONIC", 1),
    ("LIMITS", "Joints", "Joint angle limits, cloth cross-links, and writeback mode", "CON_ROTLIMIT", 2),
    ("COLLISION", "Collision", "Self-collision, collision layer, and collision mask matrix", "SHADING_WIRE", 3),
]

COLLIDER_EDIT_MODE_ITEMS = [
    ("OFF", "Off", "Hide 3D collider edit handles", "X", 0),
    ("SIZE", "Size", "Drag surface handles in 3D viewport to resize collider", "FULLSCREEN_ENTER", 1),
    ("MOVE", "Move", "Drag arrows/center handle in 3D viewport to move collider offset", "EMPTY_ARROWS", 2),
    ("ROTATE", "Rotate", "Drag 3D rotation dials to orient collider offset", "LOOP_FORWARDS", 3),
    ("ALL", "All", "Show both Size and Move handles in 3D viewport", "GIZMO", 4),
]

PRESET_ITEMS = [
    ("HAIR_SILKY", "Hair (Silky)", "Dynamic flowing hair strands with tether and self-collision"),
    ("HAIR_WAVY", "Hair (Wavy / Bouncy)", "Elastic coiled hair strands with soft clump cohesion and air bounce"),
    ("HAIR_ANIME", "Hair (Anime/Driven)", "Stiffer PoseDrive-guided hair strands"),
    ("CLOTH_SILK", "Cloth: Silk / Chiffon", "Light, airy fabric with high air cushion, soft fold buckling, and flutter"),
    ("CLOTH_PLEATED_SKIRT", "Cloth: Pleated Skirt", "Skirt panels holding sharp pleats radially with natural fabric drape"),
    ("CLOTH_COTTON", "Cloth: Cotton / Linen", "Crisp medium-weight woven cloth with balanced drape & moderate folding"),
    ("CLOTH_HEAVY", "Cloth: Heavy Coat / Wool", "Heavy, thick fabric with high bend stiffness and low air flutter"),
    ("SKIRT_CLOTH", "Skirt Cloth (Default)", "Radial RoundedBox skirt panel with cloth layer, aero & tether"),
    ("TAIL_TENTACLE", "Tail / Tentacle", "Driven flexible tail/tentacle chain"),
    ("RIGID_ACCESSORY", "Rigid Accessory", "Box accessory / pouch / badge"),
    ("ACTIVE_RAGDOLL_LIMB", "Active Ragdoll Limb", "Heavy driven limb with full transform writeback"),
]

GIZMO_DISPLAY_STYLE_ITEMS = [
    ("WIRE", "Wire", "Render collision shapes as wireframes only", "SHADING_WIRE", 0),
    ("SOLID", "Solid", "Render collision shapes with shaded solid/translucent faces", "SHADING_SOLID", 1),
    ("SOLID_WIRE", "Both", "Render shaded solid faces with wireframe overlay", "OVERLAY", 2),
]

GIZMO_DEPTH_MODE_ITEMS = [
    ("XRAY", "X-Ray", "Render occluded wireframes faintly through meshes and front parts brightly", "XRAY", 0),
    ("IN_FRONT", "In Front", "Render all XPBD gizmos and colliders completely on top of meshes", "OVERLAY", 1),
    ("OCCLUDED", "Occluded", "Hide gizmo lines behind solid meshes using scene depth", "SHADING_SOLID", 2),
]

LAYER_PRESET_ITEMS = [
    ("1", "Layer 1 (1)", "Collision layer 1 (bitmask 1)"),
    ("2", "Layer 2 (2)", "Collision layer 2 (bitmask 2)"),
    ("4", "Layer 3 (4)", "Collision layer 3 (bitmask 4)"),
    ("8", "Layer 4 (8)", "Collision layer 4 (bitmask 8)"),
    ("16", "Layer 5 (16)", "Collision layer 5 (bitmask 16)"),
    ("CUSTOM", "Custom", "Custom bitmask value"),
]

SIMD_BACKEND_ITEMS = [
    ("AUTO", "Auto (Fastest)", "Automatically select AVX-512 / AVX2 / SSE4.2 / Scalar"),
    ("SCALAR", "Scalar", "Portable 1-lane fallback"),
    ("SSE42", "SSE4.2", "4-lane SSE4.2 SIMD"),
    ("AVX2", "AVX2 + FMA", "8-lane AVX2 + FMA SIMD"),
    ("AVX512", "AVX-512", "16-lane AVX-512F/VL/DQ/BW + FMA SIMD"),
]

STEP_MODE_ITEMS = [
    ("VARIABLE_SUBSTEPS", "Variable Substeps", "Divide frame delta into N substeps"),
    ("FIXED_ACCUMULATOR", "Fixed Accumulator", "Step at fixed timestep accumulator"),
]

FAST_LOCK_MODE_ITEMS = [
    ("RIGID_CARRY", "Rigid Carry", "Carry dynamic bodies rigidly with root motion during bursts"),
    ("RETURN_TO_REST", "Blend to Rest", "Pull dynamic bodies toward rest pose during bursts"),
]

COLLIDER_ATTACH_ITEMS = [
    ("BONE", "Bone", "Follow an Armature bone with local offset", "BONE_DATA", 0),
    ("WORLD", "World Fixed", "Static world-space collider", "ORIENTATION_GLOBAL", 1),
    ("OBJECT", "Scene Object", "Follow another Blender Object (Mesh/Empty)", "OBJECT_ORIGIN", 2),
]

PREVIEW_MOTION_ITEMS = [
    ("OFF", "Motion: Off", "No procedural preview motion"),
    ("SWAY", "Motion: Sway", "Side-to-side X sway motion"),
    ("HEAD_TURN", "Motion: Head Turn", "Head yaw & pitch look-around motion"),
    ("BOUNCE", "Motion: Bounce", "Vertical Z bounce motion"),
    ("SPIN", "Motion: Spin", "Continuous Z turntable spin"),
    ("WALK_LEGS", "Motion: Walk Legs", "Alternating leg swing motion"),
]

LINK_ANCHOR_MODE_ITEMS = [
    ("AUTO_SIDE", "Side Edge", "Connect Box/RoundedBox panels at their facing side edges (Capsules/Spheres use center)"),
    ("SIDE_DOUBLE", "2-Pt Hinge", "Connect Box/RoundedBox horizontal neighbors with upper & lower side-edge seams"),
    ("CENTER", "Center", "Connect bodies center-to-center"),
]

CAPSULE_FIT_MODE_ITEMS = [
    ("SPAN_BONE", "Span Bone", "Keep cylinder proportional to bone length so increasing radius never collapses capsule into a sphere"),
    ("FIT_INSIDE", "Fit Inside", "Fit hemispheres inside bone length (hl = max(0, 0.5*L - r))"),
    ("FIXED_LENGTH", "Manual", "Use explicit cylinder length independent of bone length"),
]

GRAB_FALLOFF_ITEMS = [
    ("SMOOTH", "Smooth", "Cubic smoothstep falloff from brush center to edge"),
    ("SHARP", "Sharp", "Quadratic falloff concentrating pull near center"),
    ("LINEAR", "Linear", "Linear falloff from center to edge"),
    ("CONSTANT", "Flat", "Uniform pull within brush radius"),
]


class XPBDBONE_PG_LayerName(PropertyGroup):
    name: StringProperty(name="Layer Name", default="")


class XPBDBONE_PG_Curve4(PropertyGroup):
    enabled: BoolProperty(name="Use Curve", default=False, update=_on_gt_curve_changed)
    p0: FloatProperty(name="Root (0.0)", default=1.0, min=0.0, max=1.0, update=_on_gt_curve_changed)
    p1: FloatProperty(name="Mid 1", default=1.0, min=0.0, max=1.0, update=_on_gt_curve_changed)
    p2: FloatProperty(name="Mid 2", default=1.0, min=0.0, max=1.0, update=_on_gt_curve_changed)
    p3: FloatProperty(name="Tip (1.0)", default=1.0, min=0.0, max=1.0, update=_on_gt_curve_changed)
    t1: FloatProperty(name="t1", default=0.33, min=0.01, max=0.98, update=_on_gt_curve_changed)
    t2: FloatProperty(name="t2", default=0.67, min=0.02, max=0.99, update=_on_gt_curve_changed)


class XPBDBONE_PG_BoneOverride(PropertyGroup):
    bone_name: StringProperty(name="Bone", default="", update=_mark_topology_dirty)
    body_mode: EnumProperty(name="Mode", items=OVERRIDE_BODY_MODE_ITEMS, default="INHERIT", update=_mark_topology_dirty)

    override_shape: BoolProperty(name="Override Shape", default=False, update=_mark_topology_dirty)
    shape_type: EnumProperty(name="Shape", items=CHAIN_SHAPE_ITEMS, default="CAPSULE", update=_mark_topology_dirty)
    radius: FloatProperty(name="Radius", default=0.05, min=0.002, max=1.0, unit="LENGTH", precision=3, step=0.5, update=_mark_topology_dirty)
    box_size: FloatVectorProperty(name="Box Size", size=3, default=(0.1, 0.2, 0.1), min=0.005, max=2.0, unit="LENGTH", precision=3, step=0.5, update=_mark_topology_dirty)
    corner_radius: FloatProperty(name="Corner Radius", default=0.006, min=0.0, max=0.2, unit="LENGTH", precision=3, step=0.2, update=_mark_topology_dirty)

    override_mass: BoolProperty(name="Override Mass", default=False, update=_mark_topology_dirty)
    mass: FloatProperty(name="Mass", default=0.5, min=0.001, max=50.0, update=_mark_topology_dirty)

    override_drive: BoolProperty(name="Override Drive", default=False, update=_mark_topology_dirty)
    pose_stiffness: FloatProperty(name="Pose Stiffness", description="Linearized pose-return stiffness (0 = free physics, 0..1 = linear pairwise range, 1..10 = high-stiffness root-anchored overdrive)", default=0.5, min=0.0, soft_min=0.0, soft_max=10.0, max=10.0, step=1, precision=2, update=_mark_topology_dirty)

    override_limits: BoolProperty(name="Override Limits", default=False, update=_mark_topology_dirty)
    joint_type: EnumProperty(name="Joint Type", items=JOINT_TYPE_ITEMS, default="SWING_TWIST", update=_mark_topology_dirty)
    swing_limit_deg_x: FloatProperty(name="Swing X (deg)", default=45.0, min=0.5, max=179.0, update=_mark_topology_dirty)
    swing_limit_deg_z: FloatProperty(name="Swing Z (deg)", default=45.0, min=0.5, max=179.0, update=_mark_topology_dirty)
    twist_min_deg: FloatProperty(name="Twist Min", default=-20.0, min=-180.0, max=180.0, update=_mark_topology_dirty)
    twist_max_deg: FloatProperty(name="Twist Max", default=20.0, min=-180.0, max=180.0, update=_mark_topology_dirty)
    hinge_axis: FloatVectorProperty(name="Hinge Axis", size=3, default=(1.0, 0.0, 0.0), update=_mark_topology_dirty)
    hinge_min_deg: FloatProperty(name="Hinge Min", default=-90.0, min=-180.0, max=180.0, update=_mark_topology_dirty)
    hinge_max_deg: FloatProperty(name="Hinge Max", default=90.0, min=-180.0, max=180.0, update=_mark_topology_dirty)

    override_collision: BoolProperty(name="Override Collision", default=False, update=_mark_topology_dirty)
    collision_layer: IntProperty(name="Layer", default=1, min=0, update=_mark_topology_dirty)
    collision_mask: IntProperty(name="Mask", default=1, min=0, update=_mark_topology_dirty)


class XPBDBONE_PG_ChainConfig(PropertyGroup):
    enabled: BoolProperty(name="Enabled", default=True, update=_mark_topology_dirty)
    ui_selected: BoolProperty(
        name="Select",
        description="Mark this chain for batch move/split to another or new group (highlighted in 3D Viewport)",
        default=False,
        update=_on_gizmo_prop_changed,
    )
    chain_name: StringProperty(name="Chain Name", default="Chain", update=_mark_topology_dirty)
    group_name: StringProperty(name="Group", default="Misc", update=_mark_topology_dirty)
    root_bone: StringProperty(name="Root Bone", default="", update=_mark_topology_dirty)
    end_bone: StringProperty(name="End Bone", default="", update=_mark_topology_dirty)
    extend_end_bone: BoolProperty(name="Extend End Bone", default=True, update=_mark_topology_dirty)
    end_bone_length: FloatProperty(name="End Bone Length", default=0.0, min=0.0, max=2.0, unit="LENGTH", precision=3, step=0.5, update=_mark_topology_dirty)
    bone_axis: EnumProperty(name="Bone Axis", items=BONE_AXIS_ITEMS, default="AUTO", update=_mark_topology_dirty)
    writeback_mode: EnumProperty(name="Writeback", items=WRITEBACK_ITEMS, default="ROTATION_ONLY", update=_mark_topology_dirty)
    root_mode: EnumProperty(name="Root Anchor", items=ROOT_MODE_ITEMS, default="KINEMATIC", update=_mark_topology_dirty)
    body_mode: EnumProperty(name="Body Mode", items=BODY_MODE_ITEMS, default="DYNAMIC", update=_mark_topology_dirty)

    shape_type: EnumProperty(name="Shape", items=CHAIN_SHAPE_ITEMS, default="CAPSULE", update=_mark_topology_dirty)
    mass: FloatProperty(name="Mass", default=0.5, min=0.001, max=50.0, update=_mark_topology_dirty)
    mass_curve: PointerProperty(type=XPBDBONE_PG_Curve4)
    radius: FloatProperty(name="Radius", default=0.04, min=0.002, max=1.0, unit="LENGTH", precision=3, step=0.5, update=_mark_topology_dirty)
    radius_curve: PointerProperty(type=XPBDBONE_PG_Curve4)
    box_size: FloatVectorProperty(name="Box Size", size=3, default=(0.08, 0.16, 0.08), min=0.005, max=2.0, unit="LENGTH", precision=3, step=0.5, update=_mark_topology_dirty)
    corner_radius: FloatProperty(name="Corner Radius", default=0.006, min=0.0, max=0.2, unit="LENGTH", precision=3, step=0.2, update=_mark_topology_dirty)
    shape_orientation_mode: EnumProperty(name="Shape Orientation", items=SHAPE_ORIENT_ITEMS, default="BONE_LOCAL", update=_mark_topology_dirty)
    shape_rotation_offset_deg: FloatVectorProperty(name="Shape Rot Offset (deg)", size=3, default=(0.0, 0.0, 0.0), update=_mark_topology_dirty)
    capsule_fit_mode: EnumProperty(name="Capsule Fit", items=CAPSULE_FIT_MODE_ITEMS, default="SPAN_BONE", description="How capsule cylinder length maps to bone length", update=_mark_topology_dirty)
    capsule_length_scale: FloatProperty(name="Length Scale", default=0.30, min=0.05, max=1.20, subtype="FACTOR", description="Fraction of bone segment length used as the capsule cylinder (Span Bone mode; never collapses into a sphere)", update=_mark_topology_dirty)
    capsule_length: FloatProperty(name="Cylinder Length", default=0.06, min=0.0, max=1.0, unit="LENGTH", precision=3, step=0.5, description="Manual capsule cylinder length (Manual Length mode)", update=_mark_topology_dirty)
    neighbor_link_anchor_mode: EnumProperty(name="Link Anchor", items=LINK_ANCHOR_MODE_ITEMS, default="AUTO_SIDE", description="Where neighbor cross-links attach on Box/RoundedBox bodies", update=_mark_topology_dirty)

    pose_stiffness: FloatProperty(name="Pose Stiffness", description="Linearized pose-return stiffness (0 = free physics, 0..1 = linear pairwise range, 1..10 = high-stiffness root-anchored overdrive)", default=0.5, min=0.0, soft_min=0.0, soft_max=10.0, max=10.0, step=1, precision=2, update=_mark_topology_dirty)
    pose_stiffness_curve: PointerProperty(type=XPBDBONE_PG_Curve4)
    positional_compliance: FloatProperty(name="Pos Compliance", default=0.0, min=0.0, max=0.1, precision=4, update=_mark_topology_dirty)
    angular_compliance: FloatProperty(name="Ang Compliance", default=0.0, min=0.0, max=0.1, precision=4, update=_mark_topology_dirty)
    joint_damping: FloatProperty(name="Joint Damping", description="Internal bending resistance that settles joint oscillation quickly", default=4.0, min=0.0, max=30.0, update=_mark_topology_dirty)
    linear_drag: FloatProperty(name="Linear Drag", description="Global air damping slowing translational bone motion", default=0.8, min=0.0, max=20.0, update=_mark_topology_dirty)
    angular_drag: FloatProperty(name="Angular Drag", description="Global air damping slowing rotational twist and swing motion", default=1.2, min=0.0, max=20.0, update=_mark_topology_dirty)
    gravity_scale: FloatProperty(name="Gravity Scale", description="Multiplier for scene gravity on this group (negative flips upward)", default=1.0, min=-2.0, max=4.0, update=_mark_topology_dirty)
    wind_scale: FloatProperty(name="Wind Scale", description="How strongly global wind pushes this group", default=1.0, min=0.0, max=5.0, update=_mark_topology_dirty)
    aero_drag: FloatProperty(name="Air Cushion (Drag)", default=0.0, min=0.0, max=12.0, description="Perpendicular air resistance that lets cloth billow and float gently", update=_mark_topology_dirty)
    aero_lift: FloatProperty(name="Flutter / Lift", default=0.0, min=0.0, max=5.0, description="Cross-flow aerodynamic lift creating fabric ripples and waves", update=_mark_topology_dirty)
    bend_stiffness: FloatProperty(name="Vertical Bend", default=0.0, min=0.0, max=1.0, subtype="FACTOR", description="2-hop elastic structural bending along chains for smooth S-curves", update=_mark_topology_dirty)
    cloth_ring_bend_stiffness: FloatProperty(name="Ring Pleat Bend", default=0.0, min=0.0, max=1.0, subtype="FACTOR", description="2-hop circumferential bending resistance holding skirt pleats & silhouette", update=_mark_topology_dirty)
    cloth_compress_softness: FloatProperty(name="Fold / Buckle Softness", default=0.5, min=0.0, max=1.0, subtype="FACTOR", description="Soften compression on cross-links so pushed fabric forms pleats instead of stiff bouncing", update=_mark_topology_dirty)
    wind_phase_spread: FloatProperty(name="Wind Phase Spread", default=0.0, min=0.0, max=6.28, description="Per-strand wind phase offset for organic out-of-phase fluttering", update=_mark_topology_dirty)
    hair_clump_cohesion: FloatProperty(name="Strand Cohesion", default=0.0, min=0.0, max=1.0, subtype="FACTOR", description="Soft neighbor cohesion keeping hair locks flowing together naturally", update=_mark_topology_dirty)

    enable_tether: BoolProperty(name="Anti-Stretch Tether", default=False, update=_mark_topology_dirty)
    tether_max_stretch: FloatProperty(name="Max Stretch", default=1.04, min=1.0, max=1.5, update=_mark_topology_dirty)
    tether_compliance: FloatProperty(name="Tether Compliance", default=0.0005, min=0.0, max=0.05, precision=5, update=_mark_topology_dirty)

    joint_type: EnumProperty(name="Joint Type", items=JOINT_TYPE_ITEMS, default="SWING_TWIST", update=_mark_topology_dirty)
    enable_swing_limit: BoolProperty(name="Swing Limit", default=True, update=_mark_topology_dirty)
    swing_limit_deg_x: FloatProperty(name="Swing X (deg)", default=45.0, min=0.5, max=179.0, update=_mark_topology_dirty)
    swing_limit_deg_z: FloatProperty(name="Swing Z (deg)", default=45.0, min=0.5, max=179.0, update=_mark_topology_dirty)
    enable_twist_limit: BoolProperty(name="Twist Limit", default=True, update=_mark_topology_dirty)
    twist_min_deg: FloatProperty(name="Twist Min (deg)", default=-20.0, min=-180.0, max=180.0, update=_mark_topology_dirty)
    twist_max_deg: FloatProperty(name="Twist Max (deg)", default=20.0, min=-180.0, max=180.0, update=_mark_topology_dirty)
    hinge_axis: FloatVectorProperty(name="Hinge Axis", size=3, default=(1.0, 0.0, 0.0), update=_mark_topology_dirty)
    hinge_min_deg: FloatProperty(name="Hinge Min (deg)", default=-90.0, min=-180.0, max=180.0, update=_mark_topology_dirty)
    hinge_max_deg: FloatProperty(name="Hinge Max (deg)", default=90.0, min=-180.0, max=180.0, update=_mark_topology_dirty)

    collision_layer: IntProperty(name="Layer", default=1, min=0, update=_mark_topology_dirty)
    collision_mask: IntProperty(name="Mask", default=1, min=0, update=_mark_topology_dirty)
    enable_self_collision: BoolProperty(name="Self Collision", default=True, update=_mark_topology_dirty)
    friction: FloatProperty(name="Friction", description="Surface sliding resistance against colliders and self-contacts", default=0.35, min=0.0, max=2.0, update=_mark_topology_dirty)
    restitution: FloatProperty(name="Bounce", description="Collision bounciness (restitution) against body and scene colliders", default=0.05, min=0.0, max=1.0, update=_mark_topology_dirty)

    overrides: CollectionProperty(type=XPBDBONE_PG_BoneOverride)
    active_override_index: IntProperty(name="Active Override", default=0)


class XPBDBONE_PG_NeighborLink(PropertyGroup):
    enabled: BoolProperty(name="Enabled", default=True, update=_mark_topology_dirty)
    bone_a: StringProperty(name="Bone A", default="", update=_mark_topology_dirty)
    bone_b: StringProperty(name="Bone B", default="", update=_mark_topology_dirty)
    stretch_compliance: FloatProperty(name="Stretch Compliance", default=0.0005, min=0.0, max=1.0, precision=5, update=_mark_topology_dirty)
    compress_compliance: FloatProperty(name="Compress Compliance", default=0.02, min=-1.0, max=1.0, precision=4, update=_mark_topology_dirty)
    rest_length_scale: FloatProperty(name="Rest Scale", default=1.0, min=0.1, max=3.0, update=_mark_topology_dirty)


class XPBDBONE_PG_Collider(PropertyGroup):
    enabled: BoolProperty(name="Enabled", default=True, update=_on_gizmo_prop_changed)
    name: StringProperty(name="Name", default="Collider", update=_on_gizmo_prop_changed)
    shape_type: EnumProperty(name="Shape", items=COLLIDER_SHAPE_ITEMS, default="CAPSULE", update=_on_gizmo_prop_changed)
    radius: FloatProperty(name="Radius", default=0.06, min=0.005, max=5.0, unit="LENGTH", precision=3, step=0.5, update=_on_gizmo_prop_changed)
    height: FloatProperty(name="Total Height", default=0.25, min=0.01, max=10.0, unit="LENGTH", precision=3, step=0.5, update=_on_gizmo_prop_changed)
    box_size: FloatVectorProperty(name="Box Size", size=3, default=(0.16, 0.16, 0.10), min=0.01, max=10.0, unit="LENGTH", precision=3, step=0.5, update=_on_gizmo_prop_changed)
    corner_radius: FloatProperty(name="Corner Bevel", default=0.03, min=0.0, max=1.0, unit="LENGTH", precision=3, step=0.2, update=_on_gizmo_prop_changed)
    collision_layer: IntProperty(name="Layer", default=1, min=0, update=_on_gizmo_prop_changed)
    layer_preset: EnumProperty(
        name="Layer",
        description="Collision layer matching Chain Group masks",
        items=LAYER_PRESET_ITEMS,
        get=_get_layer_preset,
        set=_set_collider_layer_preset,
    )
    friction: FloatProperty(name="Friction", description="Surface sliding friction imparted by this collider", default=0.25, min=0.0, max=2.0)
    restitution: FloatProperty(name="Bounce", description="Collision bounciness (restitution) when bones strike this collider", default=0.0, min=0.0, max=1.0)
    inverted: BoolProperty(name="Inverted", description="Keep physics bones trapped INSIDE this collider volume instead of pushing out", default=False, update=_on_gizmo_prop_changed)

    attach_mode: EnumProperty(name="Attach Mode", items=COLLIDER_ATTACH_ITEMS, default="BONE", update=_on_gizmo_prop_changed)
    bone_name: StringProperty(name="Bone", default="", update=_on_gizmo_prop_changed)
    offset_location: FloatVectorProperty(name="Offset Location", size=3, default=(0.0, 0.0, 0.0), subtype="TRANSLATION", unit="LENGTH", precision=3, step=0.5, update=_on_gizmo_prop_changed)
    offset_rotation_euler: FloatVectorProperty(name="Offset Rotation", size=3, default=(0.0, 0.0, 0.0), subtype="EULER", update=_on_gizmo_prop_changed)
    target_object: PointerProperty(name="Target Object", type=bpy.types.Object, update=_on_gizmo_prop_changed)


class XPBDBONE_PG_GroupItem(PropertyGroup):
    name: StringProperty(name="Group Name", default="")
    chain_count: IntProperty(name="Chains", default=0)
    bone_count: IntProperty(name="Bones", default=0)
    shape_type: StringProperty(name="Shape Type", default="CAPSULE")
    enabled: BoolProperty(name="Enabled", default=True, update=_on_group_item_enabled_changed)


class XPBDBONE_PG_GroupTuner(PropertyGroup):
    """Proxy properties synced with the active chain group for batch editing."""

    enabled: BoolProperty(name="Enabled", default=True, update=_make_gt_updater("enabled"))
    writeback_mode: EnumProperty(name="Writeback", items=WRITEBACK_ITEMS, default="ROTATION_ONLY", update=_make_gt_updater("writeback_mode"))
    root_mode: EnumProperty(name="Root Anchor", items=ROOT_MODE_ITEMS, default="KINEMATIC", update=_make_gt_updater("root_mode"))
    body_mode: EnumProperty(name="Body Mode", items=BODY_MODE_ITEMS, default="DYNAMIC", update=_make_gt_updater("body_mode"))

    shape_type: EnumProperty(name="Shape", items=CHAIN_SHAPE_ITEMS, default="CAPSULE", update=_make_gt_updater("shape_type"))
    shape_orientation_mode: EnumProperty(name="Shape Orientation", items=SHAPE_ORIENT_ITEMS, default="BONE_LOCAL", update=_make_gt_updater("shape_orientation_mode"))
    shape_rotation_offset_deg: FloatVectorProperty(name="Shape Rot Offset", size=3, default=(0.0, 0.0, 0.0), update=_make_gt_updater("shape_rotation_offset_deg"))
    capsule_fit_mode: EnumProperty(name="Capsule Fit", items=CAPSULE_FIT_MODE_ITEMS, default="SPAN_BONE", description="How capsule cylinder length maps to bone length", update=_make_gt_updater("capsule_fit_mode"))
    capsule_length_scale: FloatProperty(name="Length Scale", default=0.30, min=0.05, max=1.20, subtype="FACTOR", description="Fraction of bone segment length used as the capsule cylinder (Span Bone mode; never collapses into a sphere)", update=_make_gt_updater("capsule_length_scale"))
    capsule_length: FloatProperty(name="Cylinder Length", default=0.06, min=0.0, max=1.0, unit="LENGTH", precision=3, step=0.5, description="Manual capsule cylinder length (Manual Length mode)", update=_make_gt_updater("capsule_length"))
    neighbor_link_anchor_mode: EnumProperty(name="Link Anchor", items=LINK_ANCHOR_MODE_ITEMS, default="AUTO_SIDE", description="Where neighbor cross-links attach on Box/RoundedBox bodies", update=_make_gt_updater("neighbor_link_anchor_mode"))

    mass: FloatProperty(name="Mass", default=0.5, min=0.001, max=50.0, update=_make_gt_updater("mass"))
    radius: FloatProperty(name="Radius", default=0.04, min=0.002, max=1.0, unit="LENGTH", precision=3, step=0.5, update=_make_gt_updater("radius"))
    box_size: FloatVectorProperty(name="Box Size", size=3, default=(0.08, 0.16, 0.08), min=0.005, max=2.0, unit="LENGTH", precision=3, step=0.5, update=_make_gt_updater("box_size"))
    corner_radius: FloatProperty(name="Corner Bevel", default=0.006, min=0.0, max=0.2, unit="LENGTH", precision=3, step=0.2, update=_make_gt_updater("corner_radius"))

    mass_curve: PointerProperty(type=XPBDBONE_PG_Curve4)
    radius_curve: PointerProperty(type=XPBDBONE_PG_Curve4)
    pose_stiffness_curve: PointerProperty(type=XPBDBONE_PG_Curve4)

    pose_stiffness: FloatProperty(name="Pose Stiffness", description="Linearized pose-return stiffness (0 = free physics, 0..1 = linear pairwise range, 1..10 = high-stiffness root-anchored overdrive)", default=0.5, min=0.0, soft_min=0.0, soft_max=10.0, max=10.0, step=1, precision=2, update=_make_gt_updater("pose_stiffness"))
    positional_compliance: FloatProperty(name="Pos Compliance", default=0.0, min=0.0, max=0.1, precision=4, update=_make_gt_updater("positional_compliance"))
    angular_compliance: FloatProperty(name="Ang Compliance", default=0.0, min=0.0, max=0.1, precision=4, update=_make_gt_updater("angular_compliance"))
    joint_damping: FloatProperty(name="Joint Damping", description="Internal bending resistance that settles joint oscillation quickly", default=4.0, min=0.0, max=30.0, update=_make_gt_updater("joint_damping"))
    linear_drag: FloatProperty(name="Linear Drag", description="Global air damping slowing translational bone motion", default=0.8, min=0.0, max=20.0, update=_make_gt_updater("linear_drag"))
    angular_drag: FloatProperty(name="Angular Drag", description="Global air damping slowing rotational twist and swing motion", default=1.2, min=0.0, max=20.0, update=_make_gt_updater("angular_drag"))
    gravity_scale: FloatProperty(name="Gravity Scale", description="Multiplier for scene gravity on this group (negative flips upward)", default=1.0, min=-2.0, max=4.0, update=_make_gt_updater("gravity_scale"))
    wind_scale: FloatProperty(name="Wind Scale", description="How strongly global wind pushes this group", default=1.0, min=0.0, max=5.0, update=_make_gt_updater("wind_scale"))
    aero_drag: FloatProperty(name="Air Cushion (Drag)", default=0.0, min=0.0, max=12.0, description="Perpendicular air resistance for fabric billowing and gentle settling", update=_make_gt_updater("aero_drag"))
    aero_lift: FloatProperty(name="Flutter / Lift", default=0.0, min=0.0, max=5.0, description="Cross-flow aerodynamic lift creating cloth ripples", update=_make_gt_updater("aero_lift"))
    bend_stiffness: FloatProperty(name="Vertical Bend", default=0.0, min=0.0, max=1.0, subtype="FACTOR", description="2-hop elastic structural bending along chains for smooth S-curves", update=_make_gt_updater("bend_stiffness"))
    cloth_ring_bend_stiffness: FloatProperty(name="Ring Pleat Bend", default=0.0, min=0.0, max=1.0, subtype="FACTOR", description="2-hop circumferential bending resistance holding skirt pleats", update=_make_gt_updater("cloth_ring_bend_stiffness"))
    cloth_compress_softness: FloatProperty(name="Fold / Buckle Softness", default=0.5, min=0.0, max=1.0, subtype="FACTOR", description="Soften link compression for natural cloth folding & buckling", update=_make_gt_updater("cloth_compress_softness"))
    wind_phase_spread: FloatProperty(name="Wind Phase Spread", default=0.0, min=0.0, max=6.28, description="Per-strand wind phase offset for organic fluttering", update=_make_gt_updater("wind_phase_spread"))
    hair_clump_cohesion: FloatProperty(name="Strand Cohesion", default=0.0, min=0.0, max=1.0, subtype="FACTOR", description="Soft cohesion keeping hair strands moving in natural locks", update=_make_gt_updater("hair_clump_cohesion"))

    enable_tether: BoolProperty(name="Anti-Stretch Tether", default=False, update=_make_gt_updater("enable_tether"))
    tether_max_stretch: FloatProperty(name="Max Stretch", default=1.04, min=1.0, max=1.5, update=_make_gt_updater("tether_max_stretch"))
    tether_compliance: FloatProperty(name="Tether Compliance", default=0.0005, min=0.0, max=0.05, precision=5, update=_make_gt_updater("tether_compliance"))

    joint_type: EnumProperty(name="Joint Type", items=JOINT_TYPE_ITEMS, default="SWING_TWIST", update=_make_gt_updater("joint_type"))
    enable_swing_limit: BoolProperty(name="Swing Limit", default=True, update=_make_gt_updater("enable_swing_limit"))
    swing_limit_deg_x: FloatProperty(name="Swing X (deg)", default=45.0, min=0.5, max=179.0, update=_make_gt_updater("swing_limit_deg_x"))
    swing_limit_deg_z: FloatProperty(name="Swing Z (deg)", default=45.0, min=0.5, max=179.0, update=_make_gt_updater("swing_limit_deg_z"))
    enable_twist_limit: BoolProperty(name="Twist Limit", default=True, update=_make_gt_updater("enable_twist_limit"))
    twist_min_deg: FloatProperty(name="Twist Min", default=-20.0, min=-180.0, max=180.0, update=_make_gt_updater("twist_min_deg"))
    twist_max_deg: FloatProperty(name="Twist Max", default=20.0, min=-180.0, max=180.0, update=_make_gt_updater("twist_max_deg"))

    collision_layer: IntProperty(name="Layer", default=1, min=0, update=_make_gt_updater("collision_layer"))
    collision_mask: IntProperty(name="Mask", default=1, min=0, update=_make_gt_updater("collision_mask"))
    enable_self_collision: BoolProperty(name="Self Collision", default=True, update=_make_gt_updater("enable_self_collision"))
    friction: FloatProperty(name="Friction", description="Surface sliding resistance against colliders and self-contacts", default=0.35, min=0.0, max=2.0, update=_make_gt_updater("friction"))
    restitution: FloatProperty(name="Bounce", description="Collision bounciness (restitution) against body and scene colliders", default=0.05, min=0.0, max=1.0, update=_make_gt_updater("restitution"))

    layer_preset: EnumProperty(
        name="Layer",
        items=LAYER_PRESET_ITEMS,
        get=_get_layer_preset,
        set=lambda self, val: _set_layer_preset(self, val, is_group_tuner=True),
    )
    mask_body: BoolProperty(name="Layer 1", get=_make_mask_bit_get(1), set=_make_mask_bit_set(1, True))
    mask_guard: BoolProperty(name="Layer 2", get=_make_mask_bit_get(2), set=_make_mask_bit_set(2, True))
    mask_hair: BoolProperty(name="Layer 3", get=_make_mask_bit_get(4), set=_make_mask_bit_set(4, True))
    mask_skirt: BoolProperty(name="Layer 4", get=_make_mask_bit_get(8), set=_make_mask_bit_set(8, True))
    mask_tie: BoolProperty(name="Layer 5", get=_make_mask_bit_get(16), set=_make_mask_bit_set(16, True))


def _attach_layer_bits(cls, target: str, include_mask: bool = True, include_layer: bool = True) -> None:
    """Attach generic 8-slot collision_layer / collision_mask BoolProperties onto PropertyGroup cls."""
    for idx in range(NUM_COLLISION_LAYERS):
        bit = 1 << idx
        n_idx = idx + 1
        if include_layer:
            cls.__annotations__[f"layer_bit_{idx}"] = BoolProperty(
                name=f"L{n_idx}",
                description=f"Include in collision layer {n_idx} (bitmask {bit})",
                get=_make_layer_bit_get(bit),
                set=_make_layer_bit_set(bit, target=target),
            )
        if include_mask:
            cls.__annotations__[f"mask_bit_{idx}"] = BoolProperty(
                name=f"M{n_idx}",
                description=f"Collide with objects on layer {n_idx} (bitmask {bit})",
                get=_make_mask_bit_get(bit),
                set=_make_mask_bit_set(bit, target=target),
            )


CLOTH_PROXY_MODE_ITEMS = [
    ("AUTO", "Auto Detect", "Automatically choose Uniform Grid (or fallback) based on mesh topology"),
    ("UNIFORM_GRID", "Uniform Grid (Remesh)", "Isotropic uniform-spacing virtual proxy with multi-scale geodesic crease detection"),
    ("CREASE_AWARE_MESH", "Crease-Aware Mesh", "Explicit folded-crease vs supple flat-panel simulation mesh preserving folds and high point density"),
    ("PLEATED_ENVELOPE", "Pleated Envelope", "Smooth cylindrical mid-surface envelope preserving knife/box pleats and thickness"),
    ("SURFACE_PROXY", "Surface Proxy", "Per-shell decimated mid-surface proxy for multi-tier skirts, capes, and flowing robes"),
    ("DIRECT_WELDED", "Direct Welded", "Direct welded mesh simulation without decimation (best for low-poly cloth)"),
]

CLOTH_COUPLING_MODE_ITEMS = [
    ("COLLIDER_DRIVEN", "Collider Driven", "Pin waistband/core weights and collide cloth freely against body/leg colliders"),
    ("BONE_GUIDED", "Bone Guided", "Follow skirt bone targets softly while preserving XPBD cloth draping and self-collision"),
]

CLOTH_BAKE_MODE_ITEMS = [
    ("MDD", "MDD Point Cache", "Bake high-speed .mdd point cache driven by Mesh Cache modifier (non-destructive)"),
    ("SHAPE_KEYS", "Shape Keys", "Bake per-frame Shape Keys inside the mesh datablock"),
]

CLOTH_TAB_ITEMS = [
    ("CLOTH", "Cloth", "Material stiffness, pleat/shape retention, and aerodynamics"),
    ("PROXY", "Proxy", "Topology-adaptive simulation proxy resolution and welding"),
    ("PIN_RIG", "Pin & Rig", "Pin vertex group, coupling mode, and weight mask"),
    ("COLLISION_BAKE", "Collide & Bake", "Self/collider collision and MDD / Shape Key bake"),
]


def _poll_mesh_object(_self, obj) -> bool:
    return obj is not None and getattr(obj, "type", None) == "MESH"


class XPBDBONE_PG_ClothMeshConfig(PropertyGroup):
    enabled: BoolProperty(name="Enabled", default=True, update=_mark_cloth_dirty)
    mesh_object: PointerProperty(
        name="Cloth Mesh",
        description="Garment mesh simulated by Topology-Adaptive XPBD Cloth",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
        update=_mark_cloth_dirty,
    )
    preset: EnumProperty(name="Preset", items=CLOTH_PRESET_ITEMS, default="PLEATED_SKIRT")

    # Proxy & Topology
    proxy_mode: EnumProperty(name="Proxy Mode", items=CLOTH_PROXY_MODE_ITEMS, default="AUTO", update=_mark_cloth_dirty)
    target_sim_verts: IntProperty(
        name="Target Proxy Verts",
        description="Target simulation vertex budget for Crease-Aware / Surface Proxy meshes",
        default=900,
        min=128,
        max=3000,
        update=_mark_cloth_dirty,
    )
    crease_angle_deg: FloatProperty(
        name="Crease Angle (deg)",
        description="Dihedral fold threshold separating sharp pleated creases from supple flat panels",
        default=28.0,
        min=5.0,
        max=90.0,
        update=_mark_cloth_dirty,
    )
    uniform_spacing: FloatProperty(
        name="Grid Spacing (0=Auto)",
        description="Target uniform simulation point spacing in meters (0 = auto-computed from surface area)",
        default=0.0,
        min=0.0,
        max=0.10,
        unit="LENGTH",
        precision=3,
        update=_mark_cloth_dirty,
    )
    crease_detect_scale: FloatProperty(
        name="Crease Detect Scale",
        description="Geodesic neighborhood radius multiplier (x Grid Spacing) for multi-scale fold detection",
        default=1.25,
        min=0.5,
        max=3.0,
        update=_mark_cloth_dirty,
    )
    crease_min_chain_edges: IntProperty(
        name="Min Crease Chain",
        description="Minimum connected edges required to keep a crease chain (prunes isolated noise)",
        default=3,
        min=1,
        max=12,
        update=_mark_cloth_dirty,
    )
    subdivide_long_edges: BoolProperty(
        name="Subdivide Long Panels",
        description="Split long flat pleated strips into denser cloth grid points for realistic drape",
        default=True,
        update=_mark_cloth_dirty,
    )
    max_sim_edge_length: FloatProperty(
        name="Max Edge Length",
        description="Subdivide structural panel edges longer than this threshold when building proxy",
        default=0.042,
        min=0.015,
        max=0.15,
        unit="LENGTH",
        precision=3,
        update=_mark_cloth_dirty,
    )
    envelope_rings_u: IntProperty(
        name="Around (U)",
        description="Circumferential segments for Pleated Envelope proxy",
        default=28,
        min=12,
        max=64,
        update=_mark_cloth_dirty,
    )
    envelope_rings_v: IntProperty(
        name="Vertical (V)",
        description="Vertical rings from waist to hem for Pleated Envelope proxy",
        default=10,
        min=4,
        max=24,
        update=_mark_cloth_dirty,
    )
    weld_distance: FloatProperty(
        name="Weld Distance (0=Auto)",
        description="Spatial weld threshold across UV/pleat seams (0 = auto from bounding box)",
        default=0.0,
        min=0.0,
        max=0.02,
        unit="LENGTH",
        precision=4,
        update=_mark_cloth_dirty,
    )

    # Rig Coupling & Pinning
    coupling_mode: EnumProperty(
        name="Rig Coupling",
        items=CLOTH_COUPLING_MODE_ITEMS,
        default="COLLIDER_DRIVEN",
        update=_sync_cloth_settings,
    )
    anchor_bone: StringProperty(
        name="Anchor Bone",
        description="Root torso/pelvis bone carrying the pinned waistband in Collider Driven mode",
        default="",
        update=_sync_cloth_settings,
    )
    mute_overlapping_skirt_bones: BoolProperty(
        name="Mute Skirt Bone Chains",
        description="Automatically mute overlapping Skirt bone physics chains when Collider Driven cloth is added",
        default=True,
    )
    pin_vertex_group: StringProperty(
        name="Pin Vertex Group",
        description="Vertex group marking pinned cloth vertices (weight >= 0.5 pinned; editable in Weight Paint)",
        default="XPBD_Cloth_Pin",
        update=_mark_cloth_dirty,
    )
    auto_pin_top_ratio: FloatProperty(
        name="Auto-Pin Top Band",
        description="Fraction of each shell's top height auto-pinned when no core bone weights exist",
        default=0.12,
        min=0.02,
        max=0.50,
        subtype="FACTOR",
        update=_mark_cloth_dirty,
    )
    cloth_mask_group: StringProperty(
        name="Blend Mask Group",
        description="Optional vertex group blending cloth deformation (empty = 100% cloth)",
        default="",
        update=_mark_cloth_dirty,
    )

    # Material, Retention & Backstop (live in-place update without proxy rebuild or explosion)
    stretch_stiffness: FloatProperty(name="Stretch Stiffness", default=0.99, min=0.05, max=1.0, subtype="FACTOR", update=_sync_cloth_material)
    bend_stiffness: FloatProperty(name="Panel Bend (Flat)", default=0.12, min=0.0, max=1.0, subtype="FACTOR", update=_sync_cloth_material)
    pleat_retention: FloatProperty(name="Crease Stiffness (Fold)", default=0.82, min=0.0, max=1.0, subtype="FACTOR", update=_sync_cloth_material)
    shape_retention: FloatProperty(name="Shape Retention", default=0.04, min=0.0, max=1.0, subtype="FACTOR", update=_sync_cloth_material)
    backstop_distance: FloatProperty(name="Backstop Outward", default=0.55, min=0.0, max=1.5, unit="LENGTH", precision=3, update=_sync_cloth_material)
    backstop_inward_ratio: FloatProperty(name="Inward Ratio", default=0.25, min=0.05, max=1.0, subtype="FACTOR", update=_sync_cloth_material)
    tether_max_stretch: FloatProperty(name="Tether Limit", default=1.06, min=1.0, max=1.5, update=_sync_cloth_material)

    # Dynamics & Aerodynamics
    damping: FloatProperty(name="Damping", default=0.70, min=0.0, max=25.0, update=_sync_cloth_settings)
    aero_drag: FloatProperty(name="Aero Drag", default=1.6, min=0.0, max=15.0, update=_sync_cloth_settings)
    aero_lift: FloatProperty(name="Aero Lift", default=0.35, min=0.0, max=5.0, update=_sync_cloth_settings)
    gravity_scale: FloatProperty(name="Gravity Scale", default=1.0, min=0.0, max=3.0, update=_sync_cloth_settings)
    wind_scale: FloatProperty(name="Wind Scale", default=1.0, min=0.0, max=4.0, update=_sync_cloth_settings)
    solver_iterations: IntProperty(name="Cloth Iterations", default=2, min=1, max=16, update=_sync_cloth_settings)
    cloth_substeps: IntProperty(name="Cloth Substeps", default=6, min=1, max=32, update=_sync_cloth_settings)

    # Collision & Self-Collision
    collision_thickness: FloatProperty(name="Thickness", default=0.010, min=0.001, max=0.1, unit="LENGTH", precision=4, update=_sync_cloth_settings)
    friction: FloatProperty(name="Friction", default=0.35, min=0.0, max=1.0, subtype="FACTOR", update=_sync_cloth_settings)
    enable_self_collision: BoolProperty(name="Self Collision", default=True, update=_sync_cloth_settings)
    self_collision_radius: FloatProperty(name="Self Radius", default=0.010, min=0.002, max=0.1, unit="LENGTH", precision=4, update=_sync_cloth_settings)
    collision_mask: IntProperty(name="Collision Mask", default=0xFFFF, update=_sync_cloth_settings)

    # Bake
    bake_mode: EnumProperty(name="Cloth Bake Format", items=CLOTH_BAKE_MODE_ITEMS, default="MDD")
    cache_filepath: StringProperty(name="MDD Filepath", description="Leave blank to auto-save next to .blend", subtype="FILE_PATH", default="")

    # Diagnostics (UI read-only feedback)
    detected_summary: StringProperty(name="Topology Summary", default="")
    sim_vert_count: IntProperty(name="Sim Verts", default=0)
    shell_count: IntProperty(name="Main Shells", default=0)
    crease_edge_count: IntProperty(name="Crease Edges", default=0)
    panel_edge_count: IntProperty(name="Panel Edges", default=0)
    actual_spacing_mm: FloatProperty(name="Grid Spacing (mm)", default=0.0)


_attach_layer_bits(XPBDBONE_PG_BoneOverride, target="override", include_mask=True)
_attach_layer_bits(XPBDBONE_PG_Collider, target="collider", include_mask=False)
_attach_layer_bits(XPBDBONE_PG_GroupTuner, target="group_tuner", include_mask=True)
_attach_layer_bits(XPBDBONE_PG_ClothMeshConfig, target="cloth", include_mask=True, include_layer=False)


def _make_accent_color_get(key: str, fallback: tuple[float, float, float]):
    def _get(_self):
        try:
            from .ui.theme_ui import get_accent_rgb

            return get_accent_rgb(key)
        except Exception:
            return fallback

    return _get


class XPBDBONE_PG_SimulatorSettings(PropertyGroup):
    # Read-only theme-harmonious UI accent bars (used as thin visual dividers)
    ui_accent_chains: FloatVectorProperty(
        name="Chain Groups & Shapes",
        description="Section accent: Chain Groups & Shapes",
        subtype="COLOR_GAMMA",
        size=3,
        min=0.0,
        max=1.0,
        get=_make_accent_color_get("chains", (0.36, 0.62, 0.84)),
    )
    ui_accent_chains_members: FloatVectorProperty(
        name="Group Member Chains",
        description="Section accent: Member Chains inside Active Group",
        subtype="COLOR_GAMMA",
        size=3,
        min=0.0,
        max=1.0,
        get=_make_accent_color_get("chains_members", (0.32, 0.62, 0.66)),
    )
    ui_accent_colliders: FloatVectorProperty(
        name="Body & Scene Colliders",
        description="Section accent: Body & Scene Colliders",
        subtype="COLOR_GAMMA",
        size=3,
        min=0.0,
        max=1.0,
        get=_make_accent_color_get("colliders", (0.84, 0.56, 0.30)),
    )
    ui_accent_cloth: FloatVectorProperty(
        name="Cloth Meshes",
        description="Section accent: Cloth Meshes",
        subtype="COLOR_GAMMA",
        size=3,
        min=0.0,
        max=1.0,
        get=_make_accent_color_get("cloth", (0.40, 0.68, 0.48)),
    )
    ui_accent_solver: FloatVectorProperty(
        name="Solver & Forces",
        description="Section accent: Solver, Forces & Fast-Motion Lock",
        subtype="COLOR_GAMMA",
        size=3,
        min=0.0,
        max=1.0,
        get=_make_accent_color_get("solver", (0.58, 0.48, 0.78)),
    )
    ui_accent_bake: FloatVectorProperty(
        name="Keyframe Bake",
        description="Section accent: Keyframe Bake",
        subtype="COLOR_GAMMA",
        size=3,
        min=0.0,
        max=1.0,
        get=_make_accent_color_get("bake", (0.74, 0.64, 0.34)),
    )

    is_setup: BoolProperty(name="Is Setup", default=False)
    enabled: BoolProperty(name="Physics Enabled", default=True, update=_sync_solver_settings)
    influence: FloatProperty(name="Influence", default=1.0, min=0.0, max=1.0, subtype="FACTOR")

    live_viewport_sim: BoolProperty(name="Live Sim", default=False, update=_on_live_sim_toggled)
    freeze_sim: BoolProperty(name="Freeze", default=False)
    sync_timeline_playback: BoolProperty(name="Sync Timeline Playback", default=True)

    simd_backend: EnumProperty(name="SIMD Backend", items=SIMD_BACKEND_ITEMS, default="AUTO", update=_sync_solver_settings)
    async_live_preview: BoolProperty(
        name="Async Live Preview",
        description="Overlap C++ solver step with Blender viewport draw on a background thread (1-frame visual lag, Live Preview only; Bake is always synchronous)",
        default=False,
    )
    step_mode: EnumProperty(name="Step Mode", items=STEP_MODE_ITEMS, default="VARIABLE_SUBSTEPS", update=_sync_solver_settings)
    substeps: IntProperty(name="Substeps", default=8, min=1, max=32, update=_sync_solver_settings)
    solver_iterations: IntProperty(name="Iterations", default=2, min=1, max=16, update=_sync_solver_settings)
    fixed_fps: FloatProperty(name="Fixed FPS", default=60.0, min=15.0, max=360.0, update=_sync_solver_settings)
    max_delta: FloatProperty(name="Max Delta", default=0.05, min=0.005, max=0.25, update=_sync_solver_settings)

    gravity: FloatVectorProperty(name="Gravity", size=3, default=(0.0, 0.0, -9.8), subtype="ACCELERATION", update=_sync_solver_settings)
    wind_direction: FloatVectorProperty(name="Wind Direction", size=3, default=(1.0, -0.25, 0.08), update=_sync_solver_settings)
    wind_strength: FloatProperty(name="Wind Strength", default=0.0, min=0.0, max=30.0, update=_sync_solver_settings)
    wind_turbulence: FloatProperty(name="Wind Turbulence", default=0.5, min=0.0, max=3.0, update=_sync_solver_settings)
    wind_frequency: FloatProperty(name="Wind Frequency", default=1.5, min=0.0, max=20.0, update=_sync_solver_settings)

    global_inertia_scale: FloatProperty(name="Inertia Scale", default=0.78, min=0.0, max=2.0)
    max_linear_velocity: FloatProperty(name="Max Lin Vel", default=14.0, min=0.5, max=100.0, update=_sync_solver_settings)
    max_angular_velocity: FloatProperty(name="Max Ang Vel", default=20.0, min=0.5, max=100.0, update=_sync_solver_settings)
    contact_compliance: FloatProperty(name="Contact Compliance", default=0.0001, min=0.0, max=0.05, precision=5, update=_sync_solver_settings)
    enable_self_collision: BoolProperty(name="Chain / Self Collision", default=True, update=_sync_solver_settings)

    # Global Multi-Domain Solver Coupling (Bone Physics + Cloth + Derived FBIK Addons)
    global_lockstep_substeps: IntProperty(
        name="Global Lockstep Slices",
        description="Number of lockstep substep slices per frame coupling Bone Physics, Cloth, and derived FBIK domains",
        default=1,
        min=1,
        max=8,
    )
    couple_bone_to_cloth: BoolProperty(
        name="Dynamic Bones -> Cloth",
        description="Export dynamic Bone Physics bodies as live moving colliders for Cloth meshes in the Global World",
        default=False,
    )
    couple_cloth_to_bone: BoolProperty(
        name="2-Way Cloth -> Bones",
        description="Apply damped reactive impulses from Cloth contacts back onto dynamic Bone Physics bodies",
        default=False,
    )
    cloth_to_bone_strength: FloatProperty(
        name="Cloth Feedback Strength",
        description="Strength of 2-way cloth-to-bone reactive impulse feedback",
        default=0.25,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )

    teleport_distance_threshold: FloatProperty(name="Teleport Dist (m)", default=2.0, min=0.0, max=50.0)
    teleport_angle_threshold_deg: FloatProperty(name="Teleport Angle (deg)", default=90.0, min=0.0, max=180.0)
    enable_fast_motion_lock: BoolProperty(name="Fast-Motion Lock", default=True)
    fast_motion_lock_mode: EnumProperty(name="Lock Mode", items=FAST_LOCK_MODE_ITEMS, default="RIGID_CARRY")
    fast_motion_linear_speed: FloatProperty(name="Lock Speed (m/s)", default=5.0, min=0.5, max=50.0)
    fast_motion_angular_speed_deg: FloatProperty(name="Lock Spin (deg/s)", default=360.0, min=30.0, max=1800.0)
    fast_motion_lock_hold_time: FloatProperty(name="Hold Time (s)", default=0.12, min=0.0, max=2.0)
    fast_motion_recovery_time: FloatProperty(name="Recovery Time (s)", default=0.25, min=0.02, max=5.0)

    gizmo_enabled: BoolProperty(name="Show Gizmos", default=True, update=_on_gizmo_prop_changed)
    gizmo_show_bodies: BoolProperty(name="Bodies", default=True, update=_on_gizmo_prop_changed)
    gizmo_show_colliders: BoolProperty(name="Colliders", default=True, update=_on_gizmo_prop_changed)
    gizmo_show_joint_cones: BoolProperty(name="Joint Cones", default=False, update=_on_gizmo_prop_changed)
    gizmo_show_neighbor_links: BoolProperty(name="Cross-Links", default=True, update=_on_gizmo_prop_changed)
    gizmo_show_contacts: BoolProperty(name="Contacts", default=True, update=_on_gizmo_prop_changed)
    gizmo_isolate_group: BoolProperty(name="Isolate Group", default=False, update=_on_gizmo_prop_changed)
    gizmo_color_by_group: BoolProperty(name="Color by Group", default=True, update=_on_gizmo_prop_changed)

    bake_use_scene_range: BoolProperty(name="Use Scene Frame Range", default=True)
    bake_frame_start: IntProperty(name="Start Frame", default=1, min=-100000, max=100000)
    bake_frame_end: IntProperty(name="End Frame", default=250, min=-100000, max=100000)
    bake_preroll_frames: IntProperty(name="Pre-roll Frames", default=30, min=0, max=240)
    bake_subframes: IntProperty(name="Subframes", default=1, min=1, max=8)

    preview_motion_mode: EnumProperty(name="Preview Motion", items=PREVIEW_MOTION_ITEMS, default="OFF", update=_on_preview_motion_changed)

    grab_radius: FloatProperty(
        name="Grab Radius",
        description="Soft brush radius for proportional 3D grab (0 = single body)",
        default=0.18,
        min=0.0,
        max=1.5,
        unit="LENGTH",
        precision=3,
        step=1.0,
        update=_on_gizmo_prop_changed,
    )
    grab_strength: FloatProperty(
        name="Grab Strength",
        description="Pull stiffness of interactive 3D grab",
        default=0.85,
        min=0.05,
        max=1.0,
        subtype="FACTOR",
    )
    grab_falloff: EnumProperty(
        name="Falloff",
        description="Proportional falloff curve across the 3D grab radius",
        items=GRAB_FALLOFF_ITEMS,
        default="SMOOTH",
    )
    grab_same_group_only: BoolProperty(
        name="Same Group Only",
        description="Only pull bodies belonging to the same Chain Group as the picked bone",
        default=False,
    )

    chains: CollectionProperty(type=XPBDBONE_PG_ChainConfig)
    active_chain_index: IntProperty(name="Active Chain", default=0, update=_on_gizmo_prop_changed)
    groups: CollectionProperty(type=XPBDBONE_PG_GroupItem)
    active_group_index: IntProperty(name="Active Group Index", default=0, update=_on_active_group_index_changed)
    active_group_name: StringProperty(name="Active Group Name", default="")
    group_tuner: PointerProperty(type=XPBDBONE_PG_GroupTuner)

    neighbor_links: CollectionProperty(type=XPBDBONE_PG_NeighborLink)
    colliders: CollectionProperty(type=XPBDBONE_PG_Collider)
    active_collider_index: IntProperty(name="Active Collider", default=0, update=_on_gizmo_prop_changed)
    layer_names: CollectionProperty(type=XPBDBONE_PG_LayerName)
    sync_selection_from_viewport: BoolProperty(
        name="Sync 3D Selection",
        description="Automatically highlight & select matching Collider and Chain/Group when clicking a bone in the 3D Viewport",
        default=True,
        update=_on_sync_selection_toggled,
    )

    # UI helper fields
    new_chain_preset: EnumProperty(name="New Chain Preset", items=PRESET_ITEMS, default="HAIR_SILKY")
    new_collider_shape: EnumProperty(name="New Collider Shape", items=COLLIDER_SHAPE_ITEMS, default="CAPSULE")
    show_individual_chains: BoolProperty(name="Show Individual Chains", default=False, update=_on_gizmo_prop_changed)
    filter_chains_by_group: BoolProperty(name="Filter by Active Group", default=True)
    group_tuner_tab: EnumProperty(name="Tuner Tab", items=GROUP_TUNER_TAB_ITEMS, default="SHAPE")
    collider_edit_mode: EnumProperty(
        name="3D Collider Edit",
        description="Show interactive 3D resize/move/rotate handles on the selected collider",
        items=COLLIDER_EDIT_MODE_ITEMS,
        default="OFF",
        update=_on_collider_edit_mode_changed,
    )
    shape_edit_3d: BoolProperty(
        name="Edit Shape in 3D",
        description="Show interactive 3D resize handles on the active group's collision shape",
        default=False,
        update=_on_shape_edit_3d_changed,
    )
    gizmo_focus_selected: BoolProperty(
        name="Focus Selected",
        description="Highlight the edited group/collider and dim unrelated wireframes",
        default=True,
        update=_on_gizmo_prop_changed,
    )
    gizmo_show_local_axes: BoolProperty(
        name="Local XYZ Axes",
        description="Show local X (Red), Y (Green), Z (Blue) axis lines on the selected collider or shape",
        default=True,
        update=_on_gizmo_prop_changed,
    )
    gizmo_display_style: EnumProperty(
        name="Display Style",
        description="Render collision shapes as wireframes, shaded solid faces, or both",
        items=GIZMO_DISPLAY_STYLE_ITEMS,
        default="WIRE",
        update=_on_gizmo_prop_changed,
    )
    gizmo_solid_opacity: FloatProperty(
        name="Face Opacity",
        description="Opacity of solid collision shape faces (1.00 = fully opaque)",
        default=1.0,
        min=0.05,
        max=1.0,
        subtype="FACTOR",
        update=_on_gizmo_prop_changed,
    )
    gizmo_show_profiler: BoolProperty(
        name="Profiler HUD",
        description="Display XPBD performance profiler overlay at the bottom-left of the 3D Viewport",
        default=False,
        update=_on_gizmo_prop_changed,
    )
    gizmo_depth_mode: EnumProperty(
        name="Depth Mode",
        description="Control how wireframes and colliders draw when inside or behind scene meshes",
        items=GIZMO_DEPTH_MODE_ITEMS,
        default="XRAY",
        update=_on_gizmo_prop_changed,
    )
    gizmo_xray_opacity: FloatProperty(
        name="X-Ray Alpha",
        description="Opacity of collider/body wireframes when occluded behind scene meshes in X-Ray mode",
        default=0.40,
        min=0.05,
        max=1.0,
        subtype="FACTOR",
        update=_on_gizmo_prop_changed,
    )
    curve_node_tree: PointerProperty(
        name="Curve Node Tree",
        description="Hidden ShaderNodeTree storing interactive visual curves for chains and groups",
        type=bpy.types.NodeTree,
    )

    # Topology-Adaptive XPBD Cloth
    is_standalone_cloth: BoolProperty(
        name="Standalone Cloth",
        description="Simulate this mesh directly without an owning Armature",
        default=False,
    )
    cloth_meshes: CollectionProperty(type=XPBDBONE_PG_ClothMeshConfig)
    active_cloth_index: IntProperty(name="Active Cloth Mesh", default=0, update=_on_gizmo_prop_changed)
    cloth_ui_tab: EnumProperty(name="Cloth Tab", items=CLOTH_TAB_ITEMS, default="CLOTH")
    gizmo_show_cloth_proxy: BoolProperty(
        name="Cloth Proxy",
        description="Show cloth simulation proxy wireframe in 3D Viewport",
        default=True,
        update=_on_gizmo_prop_changed,
    )
    gizmo_show_cloth_points: BoolProperty(
        name="Cloth Points",
        description="Draw individual XPBD cloth simulation points (mint=dynamic, gold=pinned)",
        default=True,
        update=_on_gizmo_prop_changed,
    )
    gizmo_show_cloth_creases: BoolProperty(
        name="Cloth Creases",
        description="Highlight detected folded crease edges vs flat panel edges in 3D Viewport",
        default=True,
        update=_on_gizmo_prop_changed,
    )
    gizmo_cloth_point_size: FloatProperty(
        name="Point Size",
        description="Pixel size of debug XPBD cloth simulation points",
        default=5.5,
        min=2.0,
        max=14.0,
        update=_on_gizmo_prop_changed,
    )
    bake_include_cloth: BoolProperty(
        name="Bake Cloth Caches",
        description="Simultaneously bake active XPBD Cloth meshes (.mdd / Shape Keys) when baking keyframes",
        default=True,
    )


class XPBDBONE_PG_SceneUI(PropertyGroup):
    is_grab_modal_active: BoolProperty(name="Grab Mode Active", default=False)
    grab_status_text: StringProperty(name="Grab Status", default="")
    is_pick_collider_active: BoolProperty(name="Pick Collider Mode Active", default=False)
    is_chain_select_active: BoolProperty(name="Chain Select Mode Active", default=False)


def get_addon_preferences(context=None):
    """Return this extension's AddonPreferences instance, or None if unavailable."""
    ctx = context if context is not None else getattr(bpy, "context", None)
    prefs = getattr(ctx, "preferences", None)
    addons = getattr(prefs, "addons", None)
    if addons is None:
        return None
    entry = addons.get(__package__)
    return getattr(entry, "preferences", None) if entry is not None else None


def is_experimental_cloth_enabled(context=None) -> bool:
    """Return True when experimental Cloth Mesh solver features are enabled in Preferences."""
    addon_prefs = get_addon_preferences(context)
    return bool(getattr(addon_prefs, "enable_experimental_cloth", False))


class XPBDBONE_Preferences(AddonPreferences):
    bl_idname = __package__

    show_viewport_header_controls: BoolProperty(
        name="Show 3D Viewport Header Quick Controls",
        description="Display quick Sim / Grab / Reset buttons in the 3D View header when an XPBD Armature is active",
        default=True,
    )
    custom_dll_path: StringProperty(
        name="Custom xpbd_bone_capi Path (Optional)",
        description="Leave empty to use the bundled native SIMD library",
        subtype="FILE_PATH",
        default="",
    )
    enable_experimental_cloth: BoolProperty(
        name="Cloth Mesh Solver (Experimental)",
        description="Show experimental Topology-Adaptive Cloth Mesh panels, gizmo overlays, and standalone cloth tools",
        default=False,
    )

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "show_viewport_header_controls")
        layout.prop(self, "custom_dll_path")

        exp_box = layout.box()
        exp_box.label(text="Experimental Features", icon="EXPERIMENTAL")
        exp_box.prop(self, "enable_experimental_cloth")
        hint = exp_box.row()
        hint.enabled = False
        hint.label(
            text="Unlocks Cloth Meshes (Advanced), Standalone Cloth, Cloth gizmo overlays & Global Multi-Domain panel",
            icon="INFO",
        )


CLASSES = (
    XPBDBONE_PG_LayerName,
    XPBDBONE_PG_Curve4,
    XPBDBONE_PG_BoneOverride,
    XPBDBONE_PG_ChainConfig,
    XPBDBONE_PG_NeighborLink,
    XPBDBONE_PG_Collider,
    XPBDBONE_PG_ClothMeshConfig,
    XPBDBONE_PG_GroupItem,
    XPBDBONE_PG_GroupTuner,
    XPBDBONE_PG_SimulatorSettings,
    XPBDBONE_PG_SceneUI,
    XPBDBONE_Preferences,
)
