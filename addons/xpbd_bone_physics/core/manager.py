"""Global singleton SimulationManager orchestrating 60Hz live preview and timeline playback."""

from __future__ import annotations

from collections import deque
import time
from typing import Dict, Optional, Tuple

import bpy
from bpy.app.handlers import persistent
from mathutils import Euler, Matrix, Vector

from .math_utils import bl_quat_to_xpbd
from .preview_motion import PreviewMotionController
from .session import ArmatureSimSession, _COL_SHAPE_MAP
from .xpbd_bridge import ColliderShapeType, XpbdColliderData


def _resolve_active_armature(context=None):
    """Resolve the active Armature Object across VIEW_3D, panel, handler, and timer contexts."""
    ctx = context if context is not None else bpy.context
    if ctx is not None:
        obj = getattr(ctx, "active_object", None)
        if obj is not None and obj.type == "ARMATURE":
            return obj
        vl = getattr(ctx, "view_layer", None)
        if vl is not None and getattr(vl, "objects", None) is not None:
            vobj = vl.objects.active
            if vobj is not None and vobj.type == "ARMATURE":
                return vobj
    bctx = bpy.context
    if bctx is not None and bctx is not ctx:
        vl2 = getattr(bctx, "view_layer", None)
        if vl2 is not None and getattr(vl2, "objects", None) is not None:
            vobj2 = vl2.objects.active
            if vobj2 is not None and vobj2.type == "ARMATURE":
                return vobj2
    return None


def _expand_chain_bones_any_mode(arm_data, root_bone_name: str, end_bone_name: str = ""):
    """Expand chain bones in Object/Pose mode or Edit mode (edit_bones fallback)."""
    from .auto_setup import expand_chain_bones

    seq = expand_chain_bones(arm_data, root_bone_name, end_bone_name)
    if seq or arm_data is None:
        return seq
    ebones = getattr(arm_data, "edit_bones", None)
    if not ebones or not root_bone_name or root_bone_name not in ebones:
        return []
    if end_bone_name:
        if end_bone_name not in ebones:
            return []
        path = []
        cur = ebones[end_bone_name]
        while cur is not None:
            path.append(cur.name)
            if cur.name == root_bone_name:
                path.reverse()
                return path
            cur = cur.parent
        return []
    result = []
    q = deque([ebones[root_bone_name]])
    while q:
        cur = q.popleft()
        result.append(cur.name)
        for ch in cur.children:
            q.append(ch)
    return result


class SimulationManager:
    _instance: Optional["SimulationManager"] = None

    def __init__(self) -> None:
        self._sessions: Dict[int, ArmatureSimSession] = {}
        self._standalone_cloth: Dict[int, dict] = {}
        self._preview_ctrls: Dict[int, PreviewMotionController] = {}
        self._last_frame_by_uid: Dict[int, int] = {}
        self._last_synced_bone_by_uid: Dict[int, Tuple[str, bool]] = {}
        self._deferred_sync_pending: bool = False
        self._msgbus_owner: object = object()
        self._msgbus_registered: bool = False
        self._timer_registered: bool = False
        self._last_timer_time: float = 0.0
        self._is_updating: bool = False
        self._baking_active: bool = False

    @classmethod
    def get_instance(cls) -> "SimulationManager":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @staticmethod
    def _dll_override_path() -> Optional[str]:
        try:
            pkg = __package__.rsplit(".", 1)[0] if __package__ else "xpbd_bone_physics"
            prefs = bpy.context.preferences.addons.get(pkg)
            if prefs and getattr(prefs.preferences, "custom_dll_path", ""):
                return prefs.preferences.custom_dll_path
        except Exception:
            pass
        return None

    def get_session(self, arm_obj) -> Optional[ArmatureSimSession]:
        if arm_obj is None:
            return None
        return self._sessions.get(int(arm_obj.session_uid))

    def get_or_create_session(self, arm_obj) -> ArmatureSimSession:
        uid = int(arm_obj.session_uid)
        sess = self._sessions.get(uid)
        if sess is None:
            sess = ArmatureSimSession(arm_obj, lib_path=self._dll_override_path())
            self._sessions[uid] = sess
        else:
            sess.arm_name = arm_obj.name
        return sess

    def get_or_create_preview_ctrl(self, arm_obj) -> PreviewMotionController:
        uid = int(arm_obj.session_uid)
        ctrl = self._preview_ctrls.get(uid)
        if ctrl is None:
            ctrl = PreviewMotionController(arm_obj)
            self._preview_ctrls[uid] = ctrl
        else:
            ctrl.arm_name = arm_obj.name
        return ctrl

    def set_preview_motion_mode(self, arm_obj, mode: str) -> None:
        ctrl = self.get_or_create_preview_ctrl(arm_obj)
        ctrl.set_mode(arm_obj, mode)
        self.tag_redraw()

    def restore_all_preview_motions(self) -> None:
        for uid, ctrl in list(self._preview_ctrls.items()):
            ctrl.restore()

    def get_standalone_cloth_session(self, mesh_obj):
        if mesh_obj is None or mesh_obj.type != "MESH":
            return None
        entry = self._standalone_cloth.get(int(mesh_obj.session_uid))
        return entry["session"] if entry is not None else None

    def get_or_create_standalone_cloth_session(self, mesh_obj):
        from .cloth_session import ClothMeshSession

        uid = int(mesh_obj.session_uid)
        entry = self._standalone_cloth.get(uid)
        if entry is None:
            cs = ClothMeshSession(mesh_obj.name, lib_path=self._dll_override_path())
            entry = {
                "session": cs,
                "col_buf": (XpbdColliderData * 16)(),
                "col_cap": 16,
                "col_prev": {},
                "has_prev_xf": False,
                "prev_pos": Vector((0.0, 0.0, 0.0)),
            }
            self._standalone_cloth[uid] = entry
        else:
            entry["session"].mesh_name = mesh_obj.name
        return entry["session"]

    def _populate_standalone_colliders(self, mesh_obj, entry: dict, dt: float, reset_vel: bool) -> Tuple[object, int]:
        sim_pg = mesh_obj.xpbd_bone_physics
        n_total = len(sim_pg.colliders)
        if n_total > entry["col_cap"]:
            entry["col_cap"] = max(32, n_total)
            entry["col_buf"] = (XpbdColliderData * entry["col_cap"])()
        buf = entry["col_buf"]
        prev_map = entry["col_prev"]
        safe_dt = max(float(dt), 1.0 / 240.0)
        out_idx = 0
        for c_idx, col_pg in enumerate(sim_pg.colliders):
            if not col_pg.enabled:
                prev_map.pop(c_idx, None)
                continue
            off_mat = Matrix.LocRotScale(
                Vector(col_pg.offset_location),
                Euler(col_pg.offset_rotation_euler, "XYZ").to_quaternion(),
                Vector((1.0, 1.0, 1.0)),
            )
            if col_pg.attach_mode == "WORLD":
                xf = off_mat
            elif col_pg.attach_mode == "OBJECT":
                if col_pg.target_object is None:
                    continue
                xf = col_pg.target_object.matrix_world @ off_mat
            else:
                xf = mesh_obj.matrix_world @ off_mat

            cd = buf[out_idx]
            cd.enabled = 1
            cd.shape_type = int(_COL_SHAPE_MAP.get(col_pg.shape_type, ColliderShapeType.SPHERE))
            pos_w = xf.translation
            quat_w = xf.to_quaternion().normalized()
            cd.pos[:] = (float(pos_w.x), float(pos_w.y), float(pos_w.z))
            cd.quat[:] = bl_quat_to_xpbd(quat_w)
            cd.radius = float(col_pg.radius)
            cd.half_height = max(0.0, 0.5 * float(col_pg.height) - float(col_pg.radius))
            cd.half_extents[:] = (
                float(col_pg.box_size[0]) * 0.5,
                float(col_pg.box_size[1]) * 0.5,
                float(col_pg.box_size[2]) * 0.5,
            )
            cd.corner_radius = float(col_pg.corner_radius)
            cd.collision_layer = int(col_pg.collision_layer)
            cd.friction = float(col_pg.friction)
            cd.restitution = float(col_pg.restitution)
            cd.inverted = 1 if col_pg.inverted else 0

            prev_p = prev_map.get(c_idx)
            if reset_vel or prev_p is None or dt <= 1e-6:
                cd.vel[:] = (0.0, 0.0, 0.0)
            else:
                v = (pos_w - prev_p) / safe_dt
                vlen = v.length
                if vlen > 40.0:
                    v = Vector((0.0, 0.0, 0.0))
                elif vlen > 15.0:
                    v = v * (15.0 / vlen)
                cd.vel[:] = (float(v.x), float(v.y), float(v.z))
            prev_map[c_idx] = pos_w.copy()
            out_idx += 1
        return buf, out_idx

    def step_standalone_cloth(self, mesh_obj, dt: float, reset_vel: bool = False) -> None:
        if mesh_obj is None or mesh_obj.type != "MESH" or not hasattr(mesh_obj, "xpbd_bone_physics"):
            return
        sim_pg = mesh_obj.xpbd_bone_physics
        if not sim_pg.is_standalone_cloth or not sim_pg.cloth_meshes:
            return
        c_cfg = sim_pg.cloth_meshes[0]
        if not c_cfg.enabled:
            return
        if getattr(c_cfg, "mesh_object", None) is None:
            c_cfg.mesh_object = mesh_obj
        cs = self.get_or_create_standalone_cloth_session(mesh_obj)
        entry = self._standalone_cloth[int(mesh_obj.session_uid)]
        cur_pos = mesh_obj.matrix_world.translation.copy()
        delta_pos = (cur_pos - entry["prev_pos"]) if entry["has_prev_xf"] else Vector((0.0, 0.0, 0.0))
        teleported = (
            sim_pg.teleport_distance_threshold > 0.0
            and entry["has_prev_xf"]
            and delta_pos.length > sim_pg.teleport_distance_threshold
        )
        entry["prev_pos"] = cur_pos
        entry["has_prev_xf"] = True
        col_buf, col_cnt = self._populate_standalone_colliders(mesh_obj, entry, dt, reset_vel or teleported)
        from .global_solver import GlobalXPBDCoordinator

        mw = GlobalXPBDCoordinator.get_instance().get_or_create_world(mesh_obj, lib_path=self._dll_override_path())
        if mw.available:
            if cs.prepare_for_global_step(
                mesh_obj,
                c_cfg,
                arm_obj=None,
                reset_vel=reset_vel,
                teleported=teleported,
                delta_arm_pos=delta_pos,
            ):
                mw.sync_global_forces(sim_pg)
                mw.sync_shared_colliders(col_buf, col_cnt)
                mw.ensure_cloth(
                    int(mesh_obj.session_uid),
                    cs.solver,
                    enabled=True,
                    step_in_world=(dt > 1e-6),
                    receive_shared_colliders=True,
                    receive_body_colliders=True,
                )
                if dt > 1e-6:
                    mw.step(float(dt))
                    if cs.solver is not None:
                        cs.last_step_ms = float(cs.solver.get_stats().step_us) * 1e-3
                cs.write_back(mesh_obj, c_cfg)
        else:
            cs.step(
                mesh_obj,
                c_cfg,
                dt,
                colliders_arr=col_buf,
                collider_count=col_cnt,
                arm_obj=None,
                reset_vel=reset_vel,
                teleported=teleported,
                delta_arm_pos=delta_pos,
            )

    def reset_standalone_cloth(self, mesh_obj) -> None:
        if mesh_obj is None or mesh_obj.type != "MESH" or not hasattr(mesh_obj, "xpbd_bone_physics"):
            return
        sim_pg = mesh_obj.xpbd_bone_physics
        if not sim_pg.cloth_meshes:
            return
        c_cfg = sim_pg.cloth_meshes[0]
        if getattr(c_cfg, "mesh_object", None) is None:
            c_cfg.mesh_object = mesh_obj
        cs = self.get_or_create_standalone_cloth_session(mesh_obj)
        entry = self._standalone_cloth[int(mesh_obj.session_uid)]
        entry["col_prev"].clear()
        entry["has_prev_xf"] = False
        cs.reset_to_rest(mesh_obj, c_cfg, arm_obj=None)

    def mark_topology_dirty(self, arm_obj) -> None:
        if arm_obj is not None and arm_obj.type == "MESH":
            cs = self.get_standalone_cloth_session(arm_obj)
            if cs is not None:
                cs.mark_dirty()
                self.tag_redraw()
            return
        sess = self.get_session(arm_obj)
        if sess is not None:
            sess.flush_async()
            sess.topology_dirty = True
            self.tag_redraw()

    def sync_solver_settings(self, arm_obj) -> None:
        if arm_obj is not None and arm_obj.type == "MESH":
            cs = self.get_standalone_cloth_session(arm_obj)
            if cs is not None and arm_obj.xpbd_bone_physics.cloth_meshes:
                cs.sync_settings(arm_obj, arm_obj.xpbd_bone_physics.cloth_meshes[0])
            return
        sess = self.get_session(arm_obj)
        if sess is not None:
            sess.sync_settings(arm_obj)

    def enable_live_for_armature(self, arm_obj) -> None:
        if arm_obj is not None and arm_obj.type == "MESH":
            if arm_obj.xpbd_bone_physics.is_standalone_cloth and arm_obj.xpbd_bone_physics.cloth_meshes:
                cs = self.get_or_create_standalone_cloth_session(arm_obj)
                cs.ensure_built(arm_obj, arm_obj.xpbd_bone_physics.cloth_meshes[0], arm_obj=None)
                self.ensure_timer_running()
                self.tag_redraw()
            return
        sess = self.get_or_create_session(arm_obj)
        sess.flush_async()
        sess.ensure_built(arm_obj, preserve_state=True)
        self.ensure_timer_running()
        self.tag_redraw()

    def disable_live_for_armature(self, arm_obj) -> None:
        if arm_obj is not None and arm_obj.type == "MESH":
            cs = self.get_standalone_cloth_session(arm_obj)
            if cs is not None and arm_obj.xpbd_bone_physics.cloth_meshes:
                cs.end_grab()
                cs.restore_base_pose(arm_obj.xpbd_bone_physics.cloth_meshes[0])
            self.tag_redraw()
            return
        uid = int(arm_obj.session_uid)
        ctrl = self._preview_ctrls.get(uid)
        if ctrl is not None and ctrl.mode != "OFF":
            ctrl.restore(arm_obj)
            if hasattr(arm_obj, "xpbd_bone_physics") and arm_obj.xpbd_bone_physics.preview_motion_mode != "OFF":
                from ..properties import set_syncing_ui

                set_syncing_ui(True)
                try:
                    arm_obj.xpbd_bone_physics.preview_motion_mode = "OFF"
                finally:
                    set_syncing_ui(False)
        sess = self.get_session(arm_obj)
        if sess is not None:
            sess.flush_async()
            sess.end_mouse_grab()
            sess.restore_base_poses(arm_obj)
        self.tag_redraw()

    def set_baking_active(self, active: bool) -> None:
        self._baking_active = bool(active)
        if self._baking_active:
            for sess in self._sessions.values():
                sess.flush_async()

    def clear_all(self) -> None:
        self.stop_timer()
        self._deferred_sync_pending = False
        try:
            if bpy.app.timers.is_registered(self._flush_deferred_bone_sync):
                bpy.app.timers.unregister(self._flush_deferred_bone_sync)
        except Exception:
            pass
        self.restore_all_preview_motions()
        for sess in self._sessions.values():
            sess.close()
        self._sessions.clear()
        for entry in self._standalone_cloth.values():
            try:
                entry["session"].close()
            except Exception:
                pass
        self._standalone_cloth.clear()
        self._preview_ctrls.clear()
        self._last_frame_by_uid.clear()
        self._last_synced_bone_by_uid.clear()
        from .global_solver import GlobalXPBDCoordinator

        GlobalXPBDCoordinator.get_instance().clear_all()

    def _prune_deleted_objects(self) -> None:
        live_uids = {int(o.session_uid): o for o in bpy.data.objects if o.type == "ARMATURE"}
        for uid in list(self._sessions.keys()):
            if uid not in live_uids:
                self._sessions[uid].close()
                del self._sessions[uid]
                self._preview_ctrls.pop(uid, None)
                self._last_frame_by_uid.pop(uid, None)
                self._last_synced_bone_by_uid.pop(uid, None)
        live_mesh_uids = {int(o.session_uid) for o in bpy.data.objects if o.type == "MESH"}
        for uid in list(self._standalone_cloth.keys()):
            if uid not in live_mesh_uids:
                try:
                    self._standalone_cloth[uid]["session"].close()
                except Exception:
                    pass
                del self._standalone_cloth[uid]
                self._last_frame_by_uid.pop(uid, None)
        from .global_solver import GlobalXPBDCoordinator

        GlobalXPBDCoordinator.get_instance().prune_missing_uids(set(live_uids.keys()) | live_mesh_uids)

    def _on_bone_selection_msgbus(self) -> None:
        try:
            ctx = bpy.context
            arm = _resolve_active_armature(ctx)
            if arm is not None:
                self.sync_active_selection_from_bone(arm, context=ctx)
        except Exception:
            pass

    def register_msgbus_subscriptions(self) -> None:
        self.unregister_msgbus_subscriptions()
        subscribed = False
        for key_cls in (bpy.types.ArmatureBones, bpy.types.ArmatureEditBones):
            try:
                bpy.msgbus.subscribe_rna(
                    key=(key_cls, "active"),
                    owner=self._msgbus_owner,
                    args=(),
                    notify=_msgbus_bone_active_notify,
                )
                subscribed = True
            except Exception:
                pass
        self._msgbus_registered = subscribed

    def unregister_msgbus_subscriptions(self) -> None:
        try:
            bpy.msgbus.clear_by_owner(self._msgbus_owner)
        except Exception:
            pass
        self._msgbus_registered = False

    @staticmethod
    def _extract_viewport_bone_state(arm_obj, context=None) -> Tuple[str, bool]:
        """Return (bone_name, is_selected) for Pose/Edit viewport selection, or ('', False) outside."""
        if arm_obj is None or arm_obj.mode not in ("POSE", "EDIT"):
            return ("", False)
        arm_data = getattr(arm_obj, "data", None)
        if arm_data is None:
            return ("", False)
        ctx = context if context is not None else bpy.context

        if arm_obj.mode == "EDIT":
            ebones = getattr(arm_data, "edit_bones", None)
            if not ebones:
                return ("", False)
            eb = ebones.active
            if eb is not None and getattr(eb, "select", False):
                return (eb.name, True)
            for sel_eb in ebones:
                if getattr(sel_eb, "select", False):
                    return (sel_eb.name, True)
            return (eb.name, False) if eb is not None else ("", False)

        pose = getattr(arm_obj, "pose", None)
        pbones = pose.bones if pose is not None else None
        active_name = ""
        apb = getattr(ctx, "active_pose_bone", None) if ctx is not None else None
        if apb is not None and apb.id_data == arm_obj:
            active_name = apb.name
        elif getattr(arm_data, "bones", None) and arm_data.bones.active is not None:
            active_name = arm_data.bones.active.name

        if active_name:
            pb = pbones.get(active_name) if pbones is not None else None
            if pb is not None and getattr(pb, "select", False):
                return (active_name, True)
            bone = arm_data.bones.get(active_name) if getattr(arm_data, "bones", None) else None
            if pb is None and bone is not None and getattr(bone, "select", False):
                return (active_name, True)

        if pbones is not None:
            for sel_pb in pbones:
                if getattr(sel_pb, "select", False):
                    return (sel_pb.name, True)

        return (active_name, False) if active_name else ("", False)

    def _flush_deferred_bone_sync(self) -> Optional[float]:
        self._deferred_sync_pending = False
        if self._is_updating or self._baking_active:
            return None
        try:
            arm = _resolve_active_armature(bpy.context)
            if arm is not None:
                self.sync_active_selection_from_bone(arm, context=bpy.context)
        except Exception:
            pass
        return None

    def schedule_deferred_bone_sync_if_needed(self, context=None) -> None:
        if bpy.app.background or self._deferred_sync_pending or self._is_updating or self._baking_active:
            return
        try:
            from ..properties import is_syncing_ui

            if is_syncing_ui():
                return
            arm = _resolve_active_armature(context)
            if arm is None or arm.mode not in ("POSE", "EDIT") or not hasattr(arm, "xpbd_bone_physics"):
                return
            sim_pg = arm.xpbd_bone_physics
            if not sim_pg.is_setup or not getattr(sim_pg, "sync_selection_from_viewport", True):
                return
            bname, is_sel = self._extract_viewport_bone_state(arm, context)
            if not bname:
                return
            uid = int(arm.session_uid)
            prev = self._last_synced_bone_by_uid.get(uid)
            if prev == (bname, is_sel):
                return
            if not is_sel and prev is not None and prev[0] == bname:
                return
            self._deferred_sync_pending = True
            bpy.app.timers.register(self._flush_deferred_bone_sync, first_interval=0.0)
        except Exception:
            self._deferred_sync_pending = False

    def sync_active_selection_from_bone(self, arm_obj, context=None, force: bool = False) -> bool:
        """Reverse-sync UI active Collider and Chain/Group when the user picks a bone in 3D View."""
        if arm_obj is None or arm_obj.type != "ARMATURE" or not hasattr(arm_obj, "xpbd_bone_physics"):
            return False
        if self._is_updating or self._baking_active:
            return False

        from ..properties import is_syncing_ui, refresh_groups_cache

        if is_syncing_ui():
            return False

        sim_pg = arm_obj.xpbd_bone_physics
        if not sim_pg.is_setup or not getattr(sim_pg, "sync_selection_from_viewport", True):
            return False

        uid = int(arm_obj.session_uid)
        if arm_obj.mode not in ("POSE", "EDIT"):
            self._last_synced_bone_by_uid.pop(uid, None)
            return False

        ctx = context if context is not None else bpy.context
        scene = getattr(ctx, "scene", None) if ctx is not None else None
        ui_pg = getattr(scene, "xpbd_bone_physics_ui", None) if scene is not None else None
        if ui_pg is not None and (
            getattr(ui_pg, "is_grab_modal_active", False)
            or getattr(ui_pg, "is_pick_collider_active", False)
            or getattr(ui_pg, "is_chain_select_active", False)
        ):
            return False

        arm_data = getattr(arm_obj, "data", None)
        if arm_data is None:
            return False

        active_bname, is_sel = self._extract_viewport_bone_state(arm_obj, ctx)
        if not active_bname:
            self._last_synced_bone_by_uid.pop(uid, None)
            return False

        prev = self._last_synced_bone_by_uid.get(uid)
        if not force:
            if prev == (active_bname, is_sel):
                return False
            if not is_sel and prev is not None and prev[0] == active_bname:
                self._last_synced_bone_by_uid[uid] = (active_bname, False)
                return False
        self._last_synced_bone_by_uid[uid] = (active_bname, is_sel)

        changed = False

        # 1. Reverse-sync active Collider if a BONE-attached collider targets active_bname
        if sim_pg.colliders:
            cur_ci = int(sim_pg.active_collider_index)
            cur_col = sim_pg.colliders[cur_ci] if (0 <= cur_ci < len(sim_pg.colliders)) else None
            already_matches = (
                cur_col is not None
                and cur_col.attach_mode == "BONE"
                and cur_col.bone_name == active_bname
            )
            if not already_matches:
                found_col_idx = -1
                for ci, col in enumerate(sim_pg.colliders):
                    if col.attach_mode == "BONE" and col.bone_name == active_bname:
                        if col.enabled:
                            found_col_idx = ci
                            break
                        if found_col_idx < 0:
                            found_col_idx = ci
                if found_col_idx >= 0 and found_col_idx != cur_ci:
                    sim_pg.active_collider_index = found_col_idx
                    changed = True

        # 2. Reverse-sync active Chain Group & Chain if active_bname belongs to a Chain
        if sim_pg.chains:
            cidx = -1
            sess = self.get_session(arm_obj)
            if sess is not None and active_bname in sess.bone_to_body:
                bidx = sess.bone_to_body[active_bname]
                if 0 <= bidx < len(sess.mapped_bodies):
                    cand = int(sess.mapped_bodies[bidx].chain_idx)
                    if 0 <= cand < len(sim_pg.chains):
                        cidx = cand
            if cidx < 0:
                for ci, ch in enumerate(sim_pg.chains):
                    if ch.root_bone and active_bname in _expand_chain_bones_any_mode(arm_data, ch.root_bone, ch.end_bone):
                        cidx = ci
                        break

            if 0 <= cidx < len(sim_pg.chains):
                ch = sim_pg.chains[cidx]
                target_grp = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
                if not any(g.name == target_grp for g in sim_pg.groups):
                    refresh_groups_cache(sim_pg)
                for gi, grp in enumerate(sim_pg.groups):
                    if grp.name == target_grp:
                        if target_grp != sim_pg.active_group_name or int(sim_pg.active_group_index) != gi:
                            sim_pg.active_group_index = gi
                            changed = True
                        break
                if int(sim_pg.active_chain_index) != cidx:
                    sim_pg.active_chain_index = cidx
                    changed = True

        if changed:
            self.tag_redraw(ctx)
        return changed

    def _is_any_screen_playing(self) -> bool:
        try:
            wm = bpy.context.window_manager
            if wm is None:
                return False
            for win in wm.windows:
                if win.screen and win.screen.is_animation_playing:
                    return True
        except Exception:
            pass
        return False

    def tag_redraw(self, context=None) -> None:
        if bpy.app.background:
            return
        try:
            wm = context.window_manager if (context and getattr(context, "window_manager", None)) else bpy.context.window_manager
            if wm is None:
                return
            for win in wm.windows:
                if not win.screen:
                    continue
                for area in win.screen.areas:
                    if area.type == "VIEW_3D":
                        area.tag_redraw()
        except Exception:
            pass

    def ensure_timer_running(self) -> None:
        if bpy.app.background or self._timer_registered:
            return
        self._last_timer_time = time.perf_counter()
        self._timer_registered = True
        bpy.app.timers.register(self._on_timer, first_interval=1.0 / 60.0, persistent=True)

    def stop_timer(self) -> None:
        if self._timer_registered:
            self._timer_registered = False
            try:
                if bpy.app.timers.is_registered(self._on_timer):
                    bpy.app.timers.unregister(self._on_timer)
            except Exception:
                pass

    def _on_timer(self) -> Optional[float]:
        if not self._timer_registered:
            return None
        if self._is_updating or self._baking_active:
            return 1.0 / 60.0

        now = time.perf_counter()
        raw_dt = now - self._last_timer_time if self._last_timer_time > 0.0 else (1.0 / 60.0)
        self._last_timer_time = now
        raw_dt = max(1.0 / 240.0, min(raw_dt, 1.0 / 30.0))

        self._prune_deleted_objects()
        is_playing = self._is_any_screen_playing()
        any_live = False
        any_updated = False

        self._is_updating = True
        try:
            live_armatures = [
                o
                for o in bpy.data.objects
                if o.type == "ARMATURE"
                and hasattr(o, "xpbd_bone_physics")
                and o.xpbd_bone_physics.enabled
                and o.xpbd_bone_physics.live_viewport_sim
            ]
            live_standalone = [
                o
                for o in bpy.data.objects
                if o.type == "MESH"
                and hasattr(o, "xpbd_bone_physics")
                and o.xpbd_bone_physics.is_standalone_cloth
                and o.xpbd_bone_physics.enabled
                and o.xpbd_bone_physics.live_viewport_sim
            ]
            if not live_armatures and not live_standalone:
                self._timer_registered = False
                return None

            any_live = True
            needs_view_layer_update = False
            refresh_fk_by_uid: Dict[int, bool] = {}

            # Collect any completed pipelined async step from previous tick and write poses
            pending_writebacks: Dict[int, bool] = {}
            for arm_obj in live_armatures:
                sim_pg = arm_obj.xpbd_bone_physics
                if is_playing and sim_pg.sync_timeline_playback:
                    continue
                uid = int(arm_obj.session_uid)
                sess = self.get_or_create_session(arm_obj)
                if sess.has_pending_async():
                    if not getattr(sim_pg, "async_live_preview", False) or sim_pg.freeze_sim or sess.topology_dirty:
                        sess.flush_async()
                    elif sess.collect_async_step():
                        pending_writebacks[uid] = True

            for arm_obj in live_armatures:
                sim_pg = arm_obj.xpbd_bone_physics
                if is_playing and sim_pg.sync_timeline_playback:
                    continue
                uid = int(arm_obj.session_uid)
                sess = self.get_or_create_session(arm_obj)
                if sim_pg.preview_motion_mode != "OFF" and not sim_pg.freeze_sim:
                    ctrl = self.get_or_create_preview_ctrl(arm_obj)
                    if ctrl.mode != sim_pg.preview_motion_mode:
                        ctrl.set_mode(arm_obj, sim_pg.preview_motion_mode)
                    if ctrl.step(arm_obj, raw_dt) and ctrl.mutates_pose_bones():
                        if sess.has_pose_constraints:
                            needs_view_layer_update = True
                        else:
                            refresh_fk_by_uid[uid] = True

            if needs_view_layer_update:
                try:
                    bpy.context.view_layer.update()
                except Exception:
                    pass

            for arm_obj in live_armatures:
                sim_pg = arm_obj.xpbd_bone_physics
                if is_playing and sim_pg.sync_timeline_playback:
                    continue
                uid = int(arm_obj.session_uid)
                refresh_fk = refresh_fk_by_uid.get(uid, False)
                sess = self.get_or_create_session(arm_obj)
                if sim_pg.freeze_sim:
                    sess.flush_async()
                    if sess.ensure_built(arm_obj, preserve_state=True):
                        sess.write_back(arm_obj, refresh_kin_fk=refresh_fk)
                        any_updated = True
                    continue

                dt = min(raw_dt, float(sim_pg.max_delta))
                has_active_cloth = any(
                    bool(getattr(c, "enabled", False)) for c in getattr(sim_pg, "cloth_meshes", ())
                )
                from .global_solver import GlobalXPBDCoordinator

                mw_live = GlobalXPBDCoordinator.get_instance().get_world(arm_obj)
                has_external_domains = bool(
                    mw_live is not None and (mw_live.external_rigids or mw_live.external_cloths)
                )
                use_async = (
                    bool(getattr(sim_pg, "async_live_preview", False))
                    and not has_active_cloth
                    and not has_external_domains
                    and not sess.is_grab_active()
                    and not sess.topology_dirty
                )
                if use_async and sess.ensure_built(arm_obj, preserve_state=True):
                    t_tick0 = time.perf_counter()
                    wb_ms = 0.0
                    if pending_writebacks.get(uid, False):
                        wb_t0 = time.perf_counter()
                        sess.write_back(arm_obj, refresh_kin_fk=refresh_fk)
                        wb_ms = (time.perf_counter() - wb_t0) * 1e3
                        any_updated = True
                    si_t0 = time.perf_counter()
                    sess.sync_in(arm_obj, dt, reset_vel=False, frame_changed=False, refresh_kin_fk=refresh_fk)
                    si_ms = (time.perf_counter() - si_t0) * 1e3
                    if not sess.fast_motion_step_locked:
                        sess.submit_async_step(dt)
                    elif not pending_writebacks.get(uid, False):
                        sess.write_back(arm_obj, refresh_kin_fk=refresh_fk)
                        any_updated = True
                    sess.last_profile["sync_in_ms"] = si_ms
                    if pending_writebacks.get(uid, False):
                        sess.last_profile["write_back_ms"] = wb_ms
                    sess.last_profile["total_addon_ms"] = (
                        (time.perf_counter() - t_tick0) * 1e3 + float(sess.last_profile.get("gizmo_ms", 0.0))
                    )
                else:
                    sess.flush_async()
                    sess.step_and_write_back(
                        arm_obj, dt, reset_vel=False, frame_changed=False, refresh_kin_fk=refresh_fk
                    )
                    any_updated = True

            for mesh_obj in live_standalone:
                sim_pg = mesh_obj.xpbd_bone_physics
                if is_playing and sim_pg.sync_timeline_playback:
                    continue
                if sim_pg.freeze_sim:
                    cs = self.get_or_create_standalone_cloth_session(mesh_obj)
                    if sim_pg.cloth_meshes and cs.ensure_built(mesh_obj, sim_pg.cloth_meshes[0], arm_obj=None):
                        cs.write_back(mesh_obj, sim_pg.cloth_meshes[0])
                        any_updated = True
                    continue
                dt = min(raw_dt, float(sim_pg.max_delta))
                self.step_standalone_cloth(mesh_obj, dt, reset_vel=False)
                any_updated = True

            if any_updated:
                self.tag_redraw()
        finally:
            self._is_updating = False

        try:
            active_arm = _resolve_active_armature(bpy.context)
            if active_arm is not None and active_arm.mode in ("POSE", "EDIT"):
                self.sync_active_selection_from_bone(active_arm)
        except Exception:
            pass

        if not any_live:
            return None
        elapsed = time.perf_counter() - now
        return max(0.001, (1.0 / 60.0) - elapsed)

    def on_frame_change_post(self, scene, depsgraph=None) -> None:
        if self._is_updating or self._baking_active:
            return
        self._prune_deleted_objects()

        armatures = [
            o
            for o in bpy.data.objects
            if o.type == "ARMATURE"
            and hasattr(o, "xpbd_bone_physics")
            and o.xpbd_bone_physics.enabled
            and o.xpbd_bone_physics.sync_timeline_playback
            and o.xpbd_bone_physics.is_setup
        ]
        standalone_meshes = [
            o
            for o in bpy.data.objects
            if o.type == "MESH"
            and hasattr(o, "xpbd_bone_physics")
            and o.xpbd_bone_physics.is_standalone_cloth
            and o.xpbd_bone_physics.enabled
            and o.xpbd_bone_physics.sync_timeline_playback
            and o.xpbd_bone_physics.is_setup
        ]
        if not armatures and not standalone_meshes:
            return

        fps = float(scene.render.fps) / max(1e-6, float(scene.render.fps_base))
        frame_dt = 1.0 / max(1.0, fps)
        cur_frame = int(scene.frame_current)

        self._is_updating = True
        try:
            for arm_obj in armatures:
                sim_pg = arm_obj.xpbd_bone_physics
                sess = self.get_or_create_session(arm_obj)
                sess.flush_async()
                if sim_pg.freeze_sim:
                    if sess.ensure_built(arm_obj, preserve_state=True):
                        sess.write_back(arm_obj)
                    continue

                uid = int(arm_obj.session_uid)
                last_f = self._last_frame_by_uid.get(uid)
                sess.ensure_built(arm_obj, preserve_state=True)

                if last_f is None or (cur_frame <= int(scene.frame_start) and last_f != cur_frame - 1):
                    sess.reset_to_rest(arm_obj)
                    sess.step_and_write_back(arm_obj, frame_dt, reset_vel=True, frame_changed=True)
                elif cur_frame == last_f:
                    continue
                elif cur_frame < last_f or (cur_frame - last_f) > 5:
                    sess.reset_to_rest(arm_obj)
                    sess.step_and_write_back(arm_obj, frame_dt, reset_vel=True, frame_changed=True)
                else:
                    steps = min(cur_frame - last_f, 5)
                    for s_i in range(steps):
                        sess.step_and_write_back(
                            arm_obj, frame_dt, reset_vel=False, frame_changed=(s_i == steps - 1)
                        )
                self._last_frame_by_uid[uid] = cur_frame

            for mesh_obj in standalone_meshes:
                sim_pg = mesh_obj.xpbd_bone_physics
                if sim_pg.freeze_sim:
                    cs = self.get_or_create_standalone_cloth_session(mesh_obj)
                    if sim_pg.cloth_meshes and cs.ensure_built(mesh_obj, sim_pg.cloth_meshes[0], arm_obj=None):
                        cs.write_back(mesh_obj, sim_pg.cloth_meshes[0])
                    continue
                uid = int(mesh_obj.session_uid)
                last_f = self._last_frame_by_uid.get(uid)
                if last_f is None or (cur_frame <= int(scene.frame_start) and last_f != cur_frame - 1):
                    self.reset_standalone_cloth(mesh_obj)
                    self.step_standalone_cloth(mesh_obj, frame_dt, reset_vel=True)
                elif cur_frame == last_f:
                    continue
                elif cur_frame < last_f or (cur_frame - last_f) > 5:
                    self.reset_standalone_cloth(mesh_obj)
                    self.step_standalone_cloth(mesh_obj, frame_dt, reset_vel=True)
                else:
                    steps = min(cur_frame - last_f, 5)
                    for _s_i in range(steps):
                        self.step_standalone_cloth(mesh_obj, frame_dt, reset_vel=False)
                self._last_frame_by_uid[uid] = cur_frame
        finally:
            self._is_updating = False


def _msgbus_bone_active_notify() -> None:
    """Plain function required by bpy.msgbus.subscribe_rna(notify=...)."""
    SimulationManager.get_instance()._on_bone_selection_msgbus()


@persistent
def on_load_pre_handler(_dummy=None) -> None:
    SimulationManager.get_instance().clear_all()


@persistent
def on_load_post_handler(_dummy=None) -> None:
    SimulationManager.get_instance().register_msgbus_subscriptions()
    from .global_solver import register_global_solver_service

    register_global_solver_service()
    try:
        from .curve_store import enforce_all_curve_bounds

        for o in bpy.data.objects:
            if o.type == "ARMATURE" and hasattr(o, "xpbd_bone_physics"):
                if o.xpbd_bone_physics.curve_node_tree is not None:
                    enforce_all_curve_bounds(o)
    except Exception:
        pass


@persistent
def on_save_pre_handler(_dummy=None) -> None:
    mgr = SimulationManager.get_instance()
    mgr.restore_all_preview_motions()
    for o in bpy.data.objects:
        if o.type == "ARMATURE" and hasattr(o, "xpbd_bone_physics"):
            if o.xpbd_bone_physics.preview_motion_mode != "OFF":
                from ..properties import set_syncing_ui

                set_syncing_ui(True)
                try:
                    o.xpbd_bone_physics.preview_motion_mode = "OFF"
                finally:
                    set_syncing_ui(False)


@persistent
def on_frame_change_post_handler(scene, depsgraph=None) -> None:
    SimulationManager.get_instance().on_frame_change_post(scene, depsgraph)


@persistent
def on_depsgraph_update_post_handler(scene, depsgraph=None) -> None:
    mgr = SimulationManager.get_instance()
    if mgr._is_updating or mgr._baking_active:
        return
    try:
        from .curve_store import check_and_sync_curve_edits

        arm = _resolve_active_armature(bpy.context)
        if arm is not None and hasattr(arm, "xpbd_bone_physics"):
            mgr.sync_active_selection_from_bone(arm, context=bpy.context)
            if arm.xpbd_bone_physics.curve_node_tree is not None:
                check_and_sync_curve_edits(arm)
    except Exception:
        pass
