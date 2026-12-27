"""XPBD Bone Physics Blender 5.3 Extension entry point."""

from __future__ import annotations

import bpy
from bpy.props import PointerProperty

from . import properties
from .core.global_solver import register_global_solver_service, unregister_global_solver_service
from .core.manager import (
    SimulationManager,
    on_depsgraph_update_post_handler,
    on_frame_change_post_handler,
    on_load_post_handler,
    on_load_pre_handler,
    on_save_pre_handler,
)
from .operators import chain_select_operator, cloth_operators, grab_operator, operators
from .ui import panels, theme_ui
from .viewport import edit_gizmos
from .viewport.viewport_gizmo import ViewportGizmoDrawer


_CLASSES = (
    *properties.CLASSES,
    *operators.CLASSES,
    *cloth_operators.CLASSES,
    grab_operator.XPBDBONE_OT_interactive_grab,
    *chain_select_operator.CLASSES,
    *edit_gizmos.CLASSES,
    *panels.CLASSES,
)


def _append_handler_unique(handler_list, fn) -> None:
    if fn not in handler_list:
        handler_list.append(fn)


def _remove_handler_safe(handler_list, fn) -> None:
    while fn in handler_list:
        handler_list.remove(fn)


def register() -> None:
    theme_ui.register_ui_icons()
    for cls in _CLASSES:
        bpy.utils.register_class(cls)

    bpy.types.Object.xpbd_bone_physics = PointerProperty(type=properties.XPBDBONE_PG_SimulatorSettings)
    bpy.types.Scene.xpbd_bone_physics_ui = PointerProperty(type=properties.XPBDBONE_PG_SceneUI)

    _append_handler_unique(bpy.app.handlers.frame_change_post, on_frame_change_post_handler)
    _append_handler_unique(bpy.app.handlers.depsgraph_update_post, on_depsgraph_update_post_handler)
    _append_handler_unique(bpy.app.handlers.load_pre, on_load_pre_handler)
    _append_handler_unique(bpy.app.handlers.load_post, on_load_post_handler)
    _append_handler_unique(bpy.app.handlers.save_pre, on_save_pre_handler)

    if hasattr(bpy.types, "VIEW3D_HT_header"):
        bpy.types.VIEW3D_HT_header.append(panels.draw_view3d_header_controls)

    SimulationManager.get_instance().register_msgbus_subscriptions()
    register_global_solver_service()
    ViewportGizmoDrawer.get_instance().start()


def unregister() -> None:
    unregister_global_solver_service()
    if hasattr(bpy.types, "VIEW3D_HT_header"):
        try:
            bpy.types.VIEW3D_HT_header.remove(panels.draw_view3d_header_controls)
        except Exception:
            pass

    ViewportGizmoDrawer.get_instance().stop()
    mgr = SimulationManager.get_instance()
    mgr.unregister_msgbus_subscriptions()
    mgr.clear_all()

    _remove_handler_safe(bpy.app.handlers.frame_change_post, on_frame_change_post_handler)
    _remove_handler_safe(bpy.app.handlers.depsgraph_update_post, on_depsgraph_update_post_handler)
    _remove_handler_safe(bpy.app.handlers.load_pre, on_load_pre_handler)
    _remove_handler_safe(bpy.app.handlers.load_post, on_load_post_handler)
    _remove_handler_safe(bpy.app.handlers.save_pre, on_save_pre_handler)

    if hasattr(bpy.types.Scene, "xpbd_bone_physics_ui"):
        del bpy.types.Scene.xpbd_bone_physics_ui
    if hasattr(bpy.types.Object, "xpbd_bone_physics"):
        del bpy.types.Object.xpbd_bone_physics

    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    theme_ui.unregister_ui_icons()
