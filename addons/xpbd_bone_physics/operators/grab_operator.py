"""Modal 3D viewport mouse grab operator for XPBD physics bodies."""

from __future__ import annotations

import bpy
from bpy.types import Operator
from bpy_extras import view3d_utils
from mathutils import Vector

from ..core.manager import SimulationManager


def _grab_idle_text(sim_pg) -> str:
    grp_tag = " | GroupOnly" if sim_pg.grab_same_group_only else ""
    return (
        f"LMB Drag (Brush R={sim_pg.grab_radius:.2f}m, {sim_pg.grab_falloff}{grp_tag}) | "
        "Shift+Wheel or [ ] Radius | G Same-Group | RMB/ESC Exit"
    )


def _grab_active_text(info: dict, sim_pg) -> str:
    cnt = int(info.get("count", 1))
    bname = info.get("bone_name", "")
    gname = info.get("group_name", "")
    return (
        f"Grabbing {cnt} body(s): {bname} ({gname}) | R={sim_pg.grab_radius:.2f}m | "
        "Release LMB to drop | RMB/ESC Exit"
    )


class XPBDBONE_OT_interactive_grab(Operator):
    """Drag dynamic/driven XPBD physics bones directly in the 3D viewport with proportional falloff"""

    bl_idname = "xpbdbone.interactive_grab"
    bl_label = "Interactive 3D Grab"
    bl_options = {"REGISTER"}

    _arm_name: str = ""
    _dragging: bool = False

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if obj is None or not hasattr(obj, "xpbd_bone_physics"):
            return False
        sim_pg = obj.xpbd_bone_physics
        if not sim_pg.is_setup:
            return False
        return obj.type == "ARMATURE" or (obj.type == "MESH" and sim_pg.is_standalone_cloth)

    def _finish(self, context):
        obj = bpy.data.objects.get(self._arm_name) or context.active_object
        if obj is not None:
            mgr = SimulationManager.get_instance()
            if obj.type == "MESH":
                cs = mgr.get_standalone_cloth_session(obj)
                if cs is not None:
                    cs.end_grab()
            else:
                sess = mgr.get_session(obj)
                if sess is not None:
                    sess.set_grab_hover(None, 0.0)
                    sess.end_mouse_grab()
        if context.scene and hasattr(context.scene, "xpbd_bone_physics_ui"):
            context.scene.xpbd_bone_physics_ui.is_grab_modal_active = False
            context.scene.xpbd_bone_physics_ui.grab_status_text = ""
        if context.area:
            context.area.header_text_set(None)
            context.area.tag_redraw()
        if context.window:
            try:
                context.window.cursor_modal_restore()
            except Exception:
                pass
        self._dragging = False

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Run Interactive Grab inside a 3D Viewport")
            return {"CANCELLED"}

        arm = context.active_object
        self._arm_name = arm.name
        sim_pg = arm.xpbd_bone_physics
        if not sim_pg.live_viewport_sim:
            sim_pg.live_viewport_sim = True
        if sim_pg.freeze_sim:
            sim_pg.freeze_sim = False

        mgr = SimulationManager.get_instance()
        if arm.type == "MESH":
            cs = mgr.get_or_create_standalone_cloth_session(arm)
            if sim_pg.cloth_meshes:
                cs.ensure_built(arm, sim_pg.cloth_meshes[0], arm_obj=None)
        else:
            sess = mgr.get_or_create_session(arm)
            sess.ensure_built(arm, preserve_state=True)
            sess.set_grab_hover(None, 0.0)

        ui_pg = context.scene.xpbd_bone_physics_ui
        ui_pg.is_grab_modal_active = True
        msg = _grab_idle_text(sim_pg)
        ui_pg.grab_status_text = msg
        context.area.header_text_set(msg)
        try:
            context.window.cursor_modal_set("HAND")
        except Exception:
            pass
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        arm = bpy.data.objects.get(self._arm_name)
        if arm is None or not arm.xpbd_bone_physics.live_viewport_sim:
            self._finish(context)
            return {"FINISHED"}

        sim_pg = arm.xpbd_bone_physics

        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self._finish(context)
            return {"FINISHED"}

        # Proportional Brush radius & group shortcuts (intercept Shift+Wheel before navigation pass-through)
        if (event.shift and event.type == "WHEELUPMOUSE") or (event.type == "RIGHT_BRACKET" and event.value == "PRESS"):
            r = float(sim_pg.grab_radius)
            sim_pg.grab_radius = min(1.5, 0.04 if r < 0.02 else r * 1.15)
            sess_cur = SimulationManager.get_instance().get_session(arm)
            if sess_cur is not None:
                if sess_cur.grab_hover_active:
                    sess_cur.set_grab_hover(sess_cur.grab_hover_world, sim_pg.grab_radius)
                msg = _grab_active_text(sess_cur.get_grab_info(), sim_pg) if self._dragging else _grab_idle_text(sim_pg)
                context.scene.xpbd_bone_physics_ui.grab_status_text = msg
                if context.area:
                    context.area.header_text_set(msg)
                    context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if (event.shift and event.type == "WHEELDOWNMOUSE") or (event.type == "LEFT_BRACKET" and event.value == "PRESS"):
            r = float(sim_pg.grab_radius)
            sim_pg.grab_radius = 0.0 if r <= 0.025 else r / 1.15
            sess_cur = SimulationManager.get_instance().get_session(arm)
            if sess_cur is not None:
                if sess_cur.grab_hover_active:
                    sess_cur.set_grab_hover(sess_cur.grab_hover_world, sim_pg.grab_radius)
                msg = _grab_active_text(sess_cur.get_grab_info(), sim_pg) if self._dragging else _grab_idle_text(sim_pg)
                context.scene.xpbd_bone_physics_ui.grab_status_text = msg
                if context.area:
                    context.area.header_text_set(msg)
                    context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "G" and event.value == "PRESS":
            sim_pg.grab_same_group_only = not sim_pg.grab_same_group_only
            sess_cur = SimulationManager.get_instance().get_session(arm)
            msg = _grab_active_text(sess_cur.get_grab_info(), sim_pg) if (self._dragging and sess_cur) else _grab_idle_text(sim_pg)
            context.scene.xpbd_bone_physics_ui.grab_status_text = msg
            if context.area:
                context.area.header_text_set(msg)
                context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        # Allow normal Blender 3D navigation
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
            return {"PASS_THROUGH"}
        if event.alt and event.type == "LEFTMOUSE":
            return {"PASS_THROUGH"}

        region = context.region
        rv3d = context.region_data
        if region is None or rv3d is None:
            return {"PASS_THROUGH"}

        # If pointer is outside main 3D region (e.g. N-panel / Header), allow UI clicks
        if not (0 <= event.mouse_region_x <= region.width and 0 <= event.mouse_region_y <= region.height):
            if self._dragging and event.type == "LEFTMOUSE" and event.value == "RELEASE":
                mgr = SimulationManager.get_instance()
                if arm.type == "MESH":
                    cs = mgr.get_standalone_cloth_session(arm)
                    if cs is not None:
                        cs.end_grab()
                else:
                    sess = mgr.get_session(arm)
                    if sess is not None:
                        sess.end_mouse_grab()
                self._dragging = False
            return {"PASS_THROUGH"}

        mgr = SimulationManager.get_instance()
        coord = (event.mouse_region_x, event.mouse_region_y)

        if arm.type == "MESH":
            cs = mgr.get_or_create_standalone_cloth_session(arm)
            if event.type == "LEFTMOUSE" and event.value == "PRESS":
                ray_origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
                ray_dir = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
                hit = cs.pick_particle_by_ray(ray_origin, ray_dir, max_distance=30.0, pad=0.04)
                if hit is not None and cs.begin_grab(arm, hit["particle_idx"], hit["hit_world"]):
                    self._dragging = True
                    msg = f"Grabbing Cloth '{arm.name}' ({len(cs.grab_items)} pts) · R={sim_pg.grab_radius:.2f}m"
                    context.scene.xpbd_bone_physics_ui.grab_status_text = msg
                    if context.area:
                        context.area.header_text_set(msg)
                        context.area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == "MOUSEMOVE":
                if self._dragging and cs.grab_active:
                    ray_origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
                    ray_dir = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
                    cam_fwd = rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))
                    cs.update_grab_ray(ray_origin, ray_dir, cam_fwd)
                    if context.area:
                        context.area.tag_redraw()
                    return {"RUNNING_MODAL"}
                return {"PASS_THROUGH"}
            if event.type == "LEFTMOUSE" and event.value == "RELEASE":
                if self._dragging:
                    cs.end_grab()
                    self._dragging = False
                    msg = _grab_idle_text(sim_pg)
                    context.scene.xpbd_bone_physics_ui.grab_status_text = msg
                    if context.area:
                        context.area.header_text_set(msg)
                        context.area.tag_redraw()
                return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}

        sess = mgr.get_or_create_session(arm)

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            ray_origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
            ray_dir = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
            ok = sess.begin_mouse_grab(arm, ray_origin, ray_dir, max_distance=30.0, radius_padding=0.03)
            if ok:
                self._dragging = True
                info = sess.get_grab_info()
                msg = _grab_active_text(info, sim_pg)
                context.scene.xpbd_bone_physics_ui.grab_status_text = msg
                if context.area:
                    context.area.header_text_set(msg)
                    context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "MOUSEMOVE":
            ray_origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
            ray_dir = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
            if self._dragging and sess.is_grab_active():
                cam_fwd = rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))
                sess.update_mouse_grab_ray(arm, ray_origin, ray_dir, cam_fwd)
                if context.area:
                    context.area.tag_redraw()
                return {"RUNNING_MODAL"}
            hit = sess.pick_body_by_ray(ray_origin, ray_dir, max_distance=30.0, radius_padding=0.04)
            if hit is not None:
                sess.set_grab_hover(hit["hit_world"], sim_pg.grab_radius)
            else:
                sess.set_grab_hover(None, 0.0)
            if context.area:
                context.area.tag_redraw()
            return {"PASS_THROUGH"}

        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if self._dragging:
                sess.end_mouse_grab()
                self._dragging = False
                msg = _grab_idle_text(sim_pg)
                context.scene.xpbd_bone_physics_ui.grab_status_text = msg
                if context.area:
                    context.area.header_text_set(msg)
                    context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        return {"PASS_THROUGH"}
