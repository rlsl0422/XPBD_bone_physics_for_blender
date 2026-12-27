"""MMD Tools Lite Blender 5.3 Extension entry point."""

from __future__ import annotations

try:
    import bpy
    from bpy.props import PointerProperty

    from . import operators, properties, ui, xpbd_optimizer

    _CLASSES = (
        *properties.CLASSES,
        *operators.CLASSES,
        *ui.CLASSES,
    )
    _HAS_BPY = True
except ImportError:
    bpy = None  # type: ignore[assignment]
    PointerProperty = None  # type: ignore[assignment]
    _CLASSES = ()
    _HAS_BPY = False


def _menu_func_import(self, _context):
    self.layout.operator("mmd_lite.import_model", text="MMD Model Lite (.pmx/.pmd)")


def register() -> None:
    if not _HAS_BPY:
        raise RuntimeError("MMD Tools Lite requires Blender (bpy) to register.")
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.mmd_lite = PointerProperty(type=properties.MMDLITE_PG_ObjectMetadata)
    bpy.types.Scene.mmd_lite_settings = PointerProperty(type=properties.MMDLITE_PG_SceneSettings)
    xpbd_optimizer.register()
    bpy.types.TOPBAR_MT_file_import.append(_menu_func_import)


def unregister() -> None:
    if not _HAS_BPY:
        return
    bpy.types.TOPBAR_MT_file_import.remove(_menu_func_import)
    xpbd_optimizer.unregister()
    if hasattr(bpy.types.Scene, "mmd_lite_settings"):
        del bpy.types.Scene.mmd_lite_settings
    if hasattr(bpy.types.Object, "mmd_lite"):
        del bpy.types.Object.mmd_lite
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
