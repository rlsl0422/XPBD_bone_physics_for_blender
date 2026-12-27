"""Operators for Topology-Adaptive XPBD Cloth Meshes (Armature-coupled and Standalone)."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import bpy
from bpy.props import EnumProperty, IntProperty, StringProperty
from bpy.types import Operator
from mathutils import Vector

from .operators import find_linked_armature
from ..core.cloth_presets import CLOTH_PRESET_ITEMS, apply_cloth_preset
from ..core.cloth_proxy import analyze_cloth_topology
from ..core.manager import SimulationManager
from ..properties import ensure_layer_names, set_syncing_ui


def _resolve_cloth_owner_and_cfg(context, index: int = -1):
    """Return (owner_obj, arm_obj, sim_pg, active_idx, cloth_cfg) for Armature or Standalone Mesh."""
    obj = getattr(context, "active_object", None)
    if obj is None:
        return (None, None, None, -1, None)

    if obj.type == "MESH":
        sim_pg = getattr(obj, "xpbd_bone_physics", None)
        if sim_pg is not None and sim_pg.is_standalone_cloth and len(sim_pg.cloth_meshes) > 0:
            idx = 0 if index < 0 else min(index, len(sim_pg.cloth_meshes) - 1)
            return (obj, None, sim_pg, idx, sim_pg.cloth_meshes[idx])
        linked_arm = find_linked_armature(obj)
        if linked_arm is not None:
            a_pg = linked_arm.xpbd_bone_physics
            for i, c in enumerate(a_pg.cloth_meshes):
                if getattr(c, "mesh_object", None) == obj:
                    return (linked_arm, linked_arm, a_pg, i, c)
            return (linked_arm, linked_arm, a_pg, -1, None)
        return (None, None, None, -1, None)

    if obj.type == "ARMATURE":
        sim_pg = obj.xpbd_bone_physics
        idx = sim_pg.active_cloth_index if index < 0 else index
        cfg = sim_pg.cloth_meshes[idx] if 0 <= idx < len(sim_pg.cloth_meshes) else None
        return (obj, obj, sim_pg, idx, cfg)

    return (None, None, None, -1, None)


def _cleanup_cloth_mesh_datablock(mesh_obj) -> None:
    if mesh_obj is None or mesh_obj.type != "MESH":
        return
    for mod_name in ("XPBD_Cloth", "XPBD_Cloth_Cache"):
        mod = mesh_obj.modifiers.get(mod_name)
        if mod is not None:
            try:
                mesh_obj.modifiers.remove(mod)
            except Exception:
                pass
    me = getattr(mesh_obj, "data", None)
    if me is not None:
        for attr_name in ("xpbd_cloth_pos", "xpbd_cloth_weight"):
            attr = me.attributes.get(attr_name)
            if attr is not None:
                try:
                    me.attributes.remove(attr)
                except Exception:
                    pass
        if me.shape_keys is not None:
            for kb in list(me.shape_keys.key_blocks):
                if kb.name.startswith("XPBD_F"):
                    try:
                        mesh_obj.shape_key_remove(kb)
                    except Exception:
                        pass
            if me.shape_keys is not None and len(me.shape_keys.key_blocks) == 1 and me.shape_keys.key_blocks[0].name == "Basis":
                try:
                    mesh_obj.shape_key_remove(me.shape_keys.key_blocks[0])
                except Exception:
                    pass


def _mute_skirt_bone_chains(arm_obj) -> int:
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return 0
    muted = 0
    for ch in arm_obj.xpbd_bone_physics.chains:
        gname = (ch.group_name or ch.chain_name or "").lower()
        if "skirt" in gname or "スカート" in gname:
            if ch.enabled:
                ch.enabled = False
                muted += 1
    return muted


class XPBDBONE_OT_add_cloth_mesh(Operator):
    """Attach a garment mesh to the Armature's XPBD Cloth simulation"""

    bl_idname = "xpbdbone.add_cloth_mesh"
    bl_label = "+ Add Cloth Mesh"
    bl_options = {"REGISTER", "UNDO"}

    mesh_name: StringProperty(name="Mesh Name", default="")
    armature_name: StringProperty(name="Armature Name", default="")

    @classmethod
    def poll(cls, context):
        obj = getattr(context, "active_object", None)
        if obj is None:
            return False
        if obj.type == "ARMATURE":
            return True
        if obj.type == "MESH":
            return find_linked_armature(obj) is not None
        return False

    def execute(self, context):
        mesh_obj = bpy.data.objects.get(self.mesh_name) if self.mesh_name else None
        arm = bpy.data.objects.get(self.armature_name) if self.armature_name else None
        active = getattr(context, "active_object", None)

        if mesh_obj is None and active is not None and active.type == "MESH":
            mesh_obj = active
        if arm is None:
            if active is not None and active.type == "ARMATURE":
                arm = active
            elif mesh_obj is not None:
                arm = find_linked_armature(mesh_obj)

        if arm is None:
            self.report({"WARNING"}, "No target Armature found for cloth mesh")
            return {"CANCELLED"}

        sim_pg = arm.xpbd_bone_physics
        existing_meshes = {
            getattr(c, "mesh_object", None) for c in sim_pg.cloth_meshes if getattr(c, "mesh_object", None) is not None
        }

        if mesh_obj is None:
            for m in getattr(context, "selected_objects", ()):
                if m.type == "MESH" and m not in existing_meshes:
                    mesh_obj = m
                    break
        if mesh_obj is None:
            for m in context.scene.objects:
                if m.type == "MESH" and find_linked_armature(m) == arm and m not in existing_meshes:
                    mesh_obj = m
                    break
        if mesh_obj is None:
            for m in context.scene.objects:
                if m.type == "MESH" and find_linked_armature(m) == arm:
                    mesh_obj = m
                    break

        ensure_layer_names(sim_pg)
        if mesh_obj is None:
            # Add empty slot so user can pick mesh via PointerProperty
            c_cfg = sim_pg.cloth_meshes.add()
            c_cfg.enabled = True
            sim_pg.is_setup = True
            sim_pg.active_cloth_index = len(sim_pg.cloth_meshes) - 1
            return {"FINISHED"}

        # Check if already registered -> focus and rebuild
        for i, c_cfg in enumerate(sim_pg.cloth_meshes):
            if getattr(c_cfg, "mesh_object", None) == mesh_obj:
                sim_pg.active_cloth_index = i
                c_cfg.enabled = True
                mgr = SimulationManager.get_instance()
                sess = mgr.get_or_create_session(arm)
                cs = sess._get_or_create_cloth_session(mesh_obj)
                cs.mark_dirty()
                cs.ensure_built(arm, c_cfg, arm_obj=arm)
                mgr.tag_redraw(context)
                self.report({"INFO"}, f"Updated cloth mesh '{mesh_obj.name}': {c_cfg.detected_summary}")
                return {"FINISHED"}

        report = analyze_cloth_topology(mesh_obj)
        set_syncing_ui(True)
        try:
            c_cfg = sim_pg.cloth_meshes.add()
            c_cfg.mesh_object = mesh_obj
            c_cfg.enabled = True
            c_cfg.proxy_mode = "AUTO"
            c_cfg.coupling_mode = "COLLIDER_DRIVEN"
            apply_cloth_preset(c_cfg, report.recommended_preset)
            sim_pg.active_cloth_index = len(sim_pg.cloth_meshes) - 1
            sim_pg.is_setup = True
        finally:
            set_syncing_ui(False)

        muted = 0
        if c_cfg.mute_overlapping_skirt_bones and c_cfg.coupling_mode == "COLLIDER_DRIVEN":
            muted = _mute_skirt_bone_chains(arm)

        mgr = SimulationManager.get_instance()
        sess = mgr.get_or_create_session(arm)
        if muted > 0:
            sess.topology_dirty = True
        sess.ensure_built(arm, preserve_state=True)
        cs = sess._get_or_create_cloth_session(mesh_obj)
        cs.ensure_built(arm, c_cfg, arm_obj=arm)
        mgr.tag_redraw(context)
        msg = f"Added XPBD Cloth '{mesh_obj.name}': {c_cfg.detected_summary}"
        if muted > 0:
            msg += f" (muted {muted} Skirt bone chains)"
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class XPBDBONE_OT_setup_standalone_cloth(Operator):
    """Setup the active Mesh as a standalone XPBD Cloth simulator (no Armature required)"""

    bl_idname = "xpbdbone.setup_standalone_cloth"
    bl_label = "Setup Standalone XPBD Cloth"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = getattr(context, "active_object", None)
        return obj is not None and obj.type == "MESH"

    def execute(self, context):
        mesh_obj = context.active_object
        sim_pg = mesh_obj.xpbd_bone_physics
        ensure_layer_names(sim_pg)
        report = analyze_cloth_topology(mesh_obj)

        set_syncing_ui(True)
        try:
            sim_pg.is_standalone_cloth = True
            sim_pg.is_setup = True
            if len(sim_pg.cloth_meshes) == 0:
                c_cfg = sim_pg.cloth_meshes.add()
            else:
                c_cfg = sim_pg.cloth_meshes[0]
            c_cfg.mesh_object = mesh_obj
            c_cfg.enabled = True
            c_cfg.proxy_mode = "AUTO"
            apply_cloth_preset(c_cfg, report.recommended_preset)
            sim_pg.active_cloth_index = 0
        finally:
            set_syncing_ui(False)

        mgr = SimulationManager.get_instance()
        cs = mgr.get_or_create_standalone_cloth_session(mesh_obj)
        cs.mark_dirty()
        cs.ensure_built(mesh_obj, sim_pg.cloth_meshes[0], arm_obj=None)
        mgr.tag_redraw(context)
        self.report({"INFO"}, f"Standalone XPBD Cloth ready: {sim_pg.cloth_meshes[0].detected_summary}")
        return {"FINISHED"}


class XPBDBONE_OT_add_cloth_test_collider(Operator):
    """Add a bounding-box-sized world collider for testing standalone cloth collisions"""

    bl_idname = "xpbdbone.add_cloth_test_collider"
    bl_label = "+ Cloth Test Collider"
    bl_options = {"REGISTER", "UNDO"}

    shape: EnumProperty(
        name="Shape",
        items=[("CAPSULE", "Capsule", "Leg/cylinder test collider"), ("SPHERE", "Sphere", "Sphere test collider")],
        default="CAPSULE",
    )

    @classmethod
    def poll(cls, context):
        owner, _arm, _pg, _idx, _cfg = _resolve_cloth_owner_and_cfg(context)
        return owner is not None

    def execute(self, context):
        owner, _arm, sim_pg, _idx, cloth_cfg = _resolve_cloth_owner_and_cfg(context)
        if owner is None:
            return {"CANCELLED"}
        ensure_layer_names(sim_pg)

        m_obj = getattr(cloth_cfg, "mesh_object", None) if cloth_cfg is not None else owner
        bb = [m_obj.matrix_world @ Vector(corner) for corner in m_obj.bound_box]
        bb_min = Vector((min(v.x for v in bb), min(v.y for v in bb), min(v.z for v in bb)))
        bb_max = Vector((max(v.x for v in bb), max(v.y for v in bb), max(v.z for v in bb)))
        cen = (bb_min + bb_max) * 0.5
        span = bb_max - bb_min
        r = max(0.03, min(span.x, span.y) * 0.22)
        h = max(r * 2.4, span.z * 0.85)

        set_syncing_ui(True)
        try:
            col = sim_pg.colliders.add()
            col.enabled = True
            col.shape_type = self.shape
            col.attach_mode = "WORLD"
            col.name = f"ClothCol_{len(sim_pg.colliders)}"
            col.radius = r
            col.height = h
            col.friction = 0.25
            col.collision_layer = 1
            col.offset_location = (cen.x, cen.y, cen.z - 0.08 * span.z)
            # Capsule local axis in XPBD colliders is +Y -> rotate 90deg around X so it stands vertically along Z
            col.offset_rotation_euler = (math.radians(90.0), 0.0, 0.0) if self.shape == "CAPSULE" else (0.0, 0.0, 0.0)
            sim_pg.active_collider_index = len(sim_pg.colliders) - 1
        finally:
            set_syncing_ui(False)

        SimulationManager.get_instance().tag_redraw(context)
        self.report({"INFO"}, f"Added {self.shape} collider '{col.name}'")
        return {"FINISHED"}


class XPBDBONE_OT_remove_cloth_mesh(Operator):
    """Remove an XPBD Cloth configuration and clean up its modifiers/attributes"""

    bl_idname = "xpbdbone.remove_cloth_mesh"
    bl_label = "Remove Cloth Mesh"
    bl_options = {"REGISTER", "UNDO"}

    index: IntProperty(default=-1)

    @classmethod
    def poll(cls, context):
        owner, _arm, sim_pg, idx, _cfg = _resolve_cloth_owner_and_cfg(context)
        return owner is not None and sim_pg is not None and len(sim_pg.cloth_meshes) > 0 and idx >= 0

    def execute(self, context):
        owner, _arm, sim_pg, idx, cloth_cfg = _resolve_cloth_owner_and_cfg(context, self.index)
        if owner is None or cloth_cfg is None:
            return {"CANCELLED"}

        m_obj = getattr(cloth_cfg, "mesh_object", None)
        mgr = SimulationManager.get_instance()

        if owner.type == "MESH":
            cs = mgr.get_standalone_cloth_session(owner)
            if cs is not None:
                cs.restore_base_pose(cloth_cfg)
                cs.close()
            mgr._standalone_cloth.pop(int(owner.session_uid), None)
            _cleanup_cloth_mesh_datablock(m_obj or owner)
            sim_pg.cloth_meshes.clear()
            set_syncing_ui(True)
            try:
                sim_pg.live_viewport_sim = False
                sim_pg.is_standalone_cloth = False
                sim_pg.is_setup = False
                sim_pg.active_cloth_index = 0
            finally:
                set_syncing_ui(False)
            mgr.tag_redraw(context)
            self.report({"INFO"}, f"Removed Standalone XPBD Cloth from '{owner.name}'")
            return {"FINISHED"}

        sess = mgr.get_session(owner)
        if m_obj is not None:
            if sess is not None:
                cs = sess.cloth_sessions.pop(int(m_obj.session_uid), None)
                if cs is not None:
                    cs.restore_base_pose(cloth_cfg)
                    cs.close()
            _cleanup_cloth_mesh_datablock(m_obj)

        sim_pg.cloth_meshes.remove(idx)
        sim_pg.active_cloth_index = max(0, min(idx, len(sim_pg.cloth_meshes) - 1))
        mgr.tag_redraw(context)
        self.report({"INFO"}, "Removed cloth mesh from Armature XPBD simulation")
        return {"FINISHED"}


class XPBDBONE_OT_rebuild_cloth_proxy(Operator):
    """Rebuild the simulation proxy and bindings for the selected Cloth Mesh"""

    bl_idname = "xpbdbone.rebuild_cloth_proxy"
    bl_label = "Rebuild Cloth Proxy"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        _owner, _arm, _pg, _idx, cfg = _resolve_cloth_owner_and_cfg(context)
        return cfg is not None and getattr(cfg, "mesh_object", None) is not None

    def execute(self, context):
        owner, arm, _pg, _idx, cloth_cfg = _resolve_cloth_owner_and_cfg(context)
        m_obj = cloth_cfg.mesh_object
        mgr = SimulationManager.get_instance()
        if owner.type == "MESH":
            cs = mgr.get_or_create_standalone_cloth_session(owner)
            cs.mark_dirty()
            cs.ensure_built(owner, cloth_cfg, arm_obj=None)
        else:
            sess = mgr.get_or_create_session(owner)
            cs = sess._get_or_create_cloth_session(m_obj)
            cs.mark_dirty()
            cs.ensure_built(owner, cloth_cfg, arm_obj=arm)
        mgr.tag_redraw(context)
        self.report({"INFO"}, f"Rebuilt proxy: {cloth_cfg.detected_summary}")
        return {"FINISHED"}


class XPBDBONE_OT_apply_cloth_preset(Operator):
    """Apply selected cloth material preset to the active Cloth Mesh"""

    bl_idname = "xpbdbone.apply_cloth_preset"
    bl_label = "Apply Cloth Preset"
    bl_options = {"REGISTER", "UNDO"}

    preset_id: StringProperty(default="")

    @classmethod
    def poll(cls, context):
        _owner, _arm, _pg, _idx, cfg = _resolve_cloth_owner_and_cfg(context)
        return cfg is not None

    def execute(self, context):
        owner, arm, _pg, _idx, cloth_cfg = _resolve_cloth_owner_and_cfg(context)
        pid = self.preset_id or cloth_cfg.preset
        prev_topo = (
            float(getattr(cloth_cfg, "crease_angle_deg", 28.0)),
            float(getattr(cloth_cfg, "crease_detect_scale", 1.25)),
            int(getattr(cloth_cfg, "crease_min_chain_edges", 3)),
        )
        set_syncing_ui(True)
        try:
            apply_cloth_preset(cloth_cfg, pid)
        finally:
            set_syncing_ui(False)
        new_topo = (
            float(getattr(cloth_cfg, "crease_angle_deg", 28.0)),
            float(getattr(cloth_cfg, "crease_detect_scale", 1.25)),
            int(getattr(cloth_cfg, "crease_min_chain_edges", 3)),
        )
        topo_changed = (
            abs(prev_topo[0] - new_topo[0]) > 1e-3
            or abs(prev_topo[1] - new_topo[1]) > 1e-3
            or prev_topo[2] != new_topo[2]
        )

        m_obj = getattr(cloth_cfg, "mesh_object", None)
        mgr = SimulationManager.get_instance()
        if m_obj is not None:
            if owner.type == "MESH":
                cs = mgr.get_or_create_standalone_cloth_session(owner)
                if not topo_changed and cs.proxy is not None and not cs.proxy_dirty:
                    cs.sync_material_params(owner, cloth_cfg)
                else:
                    cs.mark_dirty()
                    cs.ensure_built(owner, cloth_cfg, arm_obj=None, preserve_state=True)
            else:
                sess = mgr.get_or_create_session(owner)
                cs = sess._get_or_create_cloth_session(m_obj)
                if not topo_changed and cs.proxy is not None and not cs.proxy_dirty:
                    cs.sync_material_params(owner, cloth_cfg)
                else:
                    cs.mark_dirty()
                    cs.ensure_built(owner, cloth_cfg, arm_obj=arm, preserve_state=True)
        mgr.tag_redraw(context)
        self.report({"INFO"}, f"Applied cloth preset '{pid}'")
        return {"FINISHED"}


class XPBDBONE_OT_auto_pin_cloth(Operator):
    """Regenerate XPBD_Cloth_Pin vertex group from core bones / upper waist band"""

    bl_idname = "xpbdbone.auto_pin_cloth"
    bl_label = "Auto-Pin Waist / Top"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        _owner, _arm, _pg, _idx, cfg = _resolve_cloth_owner_and_cfg(context)
        return cfg is not None and getattr(cfg, "mesh_object", None) is not None

    def execute(self, context):
        owner, arm, _pg, _idx, cloth_cfg = _resolve_cloth_owner_and_cfg(context)
        m_obj = cloth_cfg.mesh_object
        mgr = SimulationManager.get_instance()
        if owner.type == "MESH":
            cs = mgr.get_or_create_standalone_cloth_session(owner)
            cs.build(owner, cloth_cfg, arm_obj=None, force_repin=True)
        else:
            sess = mgr.get_or_create_session(owner)
            cs = sess._get_or_create_cloth_session(m_obj)
            cs.build(owner, cloth_cfg, arm_obj=arm, force_repin=True)
        mgr.tag_redraw(context)
        pin_count = len(cs.proxy.pin_indices) if cs.proxy is not None else 0
        self.report({"INFO"}, f"Auto-pinned {pin_count} proxy particles in '{cloth_cfg.pin_vertex_group}'")
        return {"FINISHED"}


class XPBDBONE_OT_paint_cloth_pin(Operator):
    """Switch to Weight Paint on the cloth mesh with XPBD_Cloth_Pin active"""

    bl_idname = "xpbdbone.paint_cloth_pin"
    bl_label = "Paint Pin Weights"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        _owner, _arm, _pg, _idx, cfg = _resolve_cloth_owner_and_cfg(context)
        return cfg is not None and getattr(cfg, "mesh_object", None) is not None

    def execute(self, context):
        owner, arm, _pg, _idx, cloth_cfg = _resolve_cloth_owner_and_cfg(context)
        m_obj = cloth_cfg.mesh_object
        pin_name = (cloth_cfg.pin_vertex_group or "XPBD_Cloth_Pin").strip() or "XPBD_Cloth_Pin"
        if pin_name not in m_obj.vertex_groups:
            mgr = SimulationManager.get_instance()
            if owner.type == "MESH":
                cs = mgr.get_or_create_standalone_cloth_session(owner)
                cs.ensure_built(owner, cloth_cfg, arm_obj=None)
            else:
                sess = mgr.get_or_create_session(owner)
                cs = sess._get_or_create_cloth_session(m_obj)
                cs.ensure_built(owner, cloth_cfg, arm_obj=arm)

        if m_obj.vertex_groups.get(pin_name) is not None:
            m_obj.vertex_groups.active = m_obj.vertex_groups[pin_name]
        try:
            if getattr(context, "mode", "OBJECT") != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            for o in context.selected_objects:
                o.select_set(False)
            m_obj.select_set(True)
            context.view_layer.objects.active = m_obj
            bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        except Exception as exc:
            self.report({"WARNING"}, f"Could not enter Weight Paint: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


class XPBDBONE_OT_bake_cloth_cache(Operator):
    """Bake active XPBD Cloth mesh to MDD point cache or Shape Keys"""

    bl_idname = "xpbdbone.bake_cloth_cache"
    bl_label = "Bake Cloth Cache"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        _owner, _arm, _pg, _idx, cfg = _resolve_cloth_owner_and_cfg(context)
        return cfg is not None and getattr(cfg, "mesh_object", None) is not None

    def execute(self, context):
        from ..core.bake import bake_cloth_mesh_cache

        owner, _arm, sim_pg, _idx, cloth_cfg = _resolve_cloth_owner_and_cfg(context)
        scene = context.scene
        f_start = int(scene.frame_start) if sim_pg.bake_use_scene_range else int(sim_pg.bake_frame_start)
        f_end = int(scene.frame_end) if sim_pg.bake_use_scene_range else int(sim_pg.bake_frame_end)
        frames = bake_cloth_mesh_cache(
            context,
            owner,
            cloth_cfg,
            f_start,
            f_end,
            preroll_frames=int(sim_pg.bake_preroll_frames),
            subframes=int(sim_pg.bake_subframes),
        )
        SimulationManager.get_instance().tag_redraw(context)
        self.report({"INFO"}, f"Baked cloth '{cloth_cfg.mesh_object.name}' ({cloth_cfg.bake_mode}, {frames} frames)")
        return {"FINISHED"}


class XPBDBONE_OT_clear_cloth_cache(Operator):
    """Remove baked Cloth MDD modifier or Shape Keys and restore live XPBD Cloth"""

    bl_idname = "xpbdbone.clear_cloth_cache"
    bl_label = "Clear Cloth Cache"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        _owner, _arm, _pg, _idx, cfg = _resolve_cloth_owner_and_cfg(context)
        return cfg is not None and getattr(cfg, "mesh_object", None) is not None

    def execute(self, context):
        from ..core.bake import clear_cloth_mesh_cache

        owner, _arm, _pg, _idx, cloth_cfg = _resolve_cloth_owner_and_cfg(context)
        removed = clear_cloth_mesh_cache(owner, cloth_cfg)
        SimulationManager.get_instance().tag_redraw(context)
        self.report({"INFO"}, f"Cleared {removed} cloth cache item(s)")
        return {"FINISHED"}


class XPBDBONE_OT_inspect_cloth_proxy(Operator):
    """Create or update a visible Blender Mesh copy of the Uniform-Grid virtual cloth proxy for inspection"""

    bl_idname = "xpbdbone.inspect_cloth_proxy"
    bl_label = "Inspect Proxy Mesh"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        _owner, _arm, _pg, _idx, cfg = _resolve_cloth_owner_and_cfg(context)
        return cfg is not None and getattr(cfg, "mesh_object", None) is not None

    def execute(self, context):
        owner, arm_obj, _pg, _idx, cloth_cfg = _resolve_cloth_owner_and_cfg(context)
        m_obj = getattr(cloth_cfg, "mesh_object", None)
        if owner is None or m_obj is None:
            return {"CANCELLED"}

        mgr = SimulationManager.get_instance()
        if arm_obj is not None:
            sess = mgr.get_or_create_session(arm_obj)
            cs = sess._get_or_create_cloth_session(m_obj)
            cs.ensure_built(arm_obj, cloth_cfg, arm_obj=arm_obj)
        else:
            cs = mgr.get_or_create_standalone_cloth_session(m_obj)
            cs.ensure_built(owner, cloth_cfg, arm_obj=None)

        if cs is None or cs.proxy is None:
            return {"CANCELLED"}

        proxy = cs.proxy
        proxy_name = f"{m_obj.name}_XPBD_Proxy"
        me = bpy.data.meshes.get(proxy_name)
        if me is None:
            me = bpy.data.meshes.new(proxy_name)
        else:
            me.clear_geometry()

        verts = [tuple(map(float, p)) for p in proxy.proxy_rest_pos]
        tris = [tuple(map(int, t)) for t in proxy.proxy_tris]
        me.from_pydata(verts, [], tris)
        me.update()

        tag_map = {}
        for ea, eb in getattr(proxy, "mountain_crease_edges", []):
            a, b = int(ea), int(eb)
            tag_map[(a, b) if a < b else (b, a)] = 1
        for ea, eb in getattr(proxy, "valley_crease_edges", []):
            a, b = int(ea), int(eb)
            tag_map[(a, b) if a < b else (b, a)] = -1
        if not tag_map:
            for ea, eb in getattr(proxy, "crease_edges", []):
                a, b = int(ea), int(eb)
                tag_map[(a, b) if a < b else (b, a)] = 1

        if len(me.edges) > 0:
            attr = me.attributes.get("xpbd_crease_tag")
            if attr is None or attr.domain != "EDGE" or attr.data_type != "INT":
                if attr is not None:
                    me.attributes.remove(attr)
                attr = me.attributes.new("xpbd_crease_tag", "INT", "EDGE")
            edge_tags = []
            for e in me.edges:
                a, b = e.vertices[0], e.vertices[1]
                edge_tags.append(tag_map.get((a, b) if a < b else (b, a), 0))
            attr.data.foreach_set("value", edge_tags)

        p_obj = bpy.data.objects.get(proxy_name)
        if p_obj is None:
            p_obj = bpy.data.objects.new(proxy_name, me)
            context.collection.objects.link(p_obj)
        else:
            p_obj.data = me
            if p_obj.name not in context.collection.objects:
                context.collection.objects.link(p_obj)
        p_obj.matrix_world = m_obj.matrix_world.copy()
        p_obj.show_wire = True
        p_obj.show_all_edges = True

        self.report(
            {"INFO"},
            f"Updated '{proxy_name}': {len(verts)} pts, {len(tris)} tris (attr 'xpbd_crease_tag': +1=M, -1=V)",
        )
        return {"FINISHED"}


CLASSES = (
    XPBDBONE_OT_add_cloth_mesh,
    XPBDBONE_OT_setup_standalone_cloth,
    XPBDBONE_OT_add_cloth_test_collider,
    XPBDBONE_OT_remove_cloth_mesh,
    XPBDBONE_OT_rebuild_cloth_proxy,
    XPBDBONE_OT_apply_cloth_preset,
    XPBDBONE_OT_auto_pin_cloth,
    XPBDBONE_OT_paint_cloth_pin,
    XPBDBONE_OT_bake_cloth_cache,
    XPBDBONE_OT_clear_cloth_cache,
    XPBDBONE_OT_inspect_cloth_proxy,
)
