"""Detachable Blender PropertyGroup, Operator, and UI helper for XPBD optimization.

Zero dependency on any host importer add-on. Can be dropped directly into
xpbd_bone_physics or registered standalone.
"""

from __future__ import annotations

import logging
import bpy
from bpy.props import BoolProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, PropertyGroup

from .solver import OptimizerConfig, is_xpbd_available, optimize_armature_physics

logger = logging.getLogger(__name__)


def _resolve_active_armature(context) -> bpy.types.Object | None:
    obj = getattr(context, "active_object", None)
    if obj is None:
        return None
    if obj.type == "ARMATURE":
        return obj
    if obj.type == "MESH":
        if obj.parent is not None and obj.parent.type == "ARMATURE":
            return obj.parent
        for mod in obj.modifiers:
            if mod.type == "ARMATURE" and mod.object is not None:
                return mod.object
    return None


class XPBDOPT_PG_Settings(PropertyGroup):
    normalize_physics: BoolProperty(
        name="Normalize Hair / Skirt / Chest",
        description="Reset Hair and Skirt to minimal stiffness and calibrate Chest physics",
        default=True,
    )
    optimize_joint_limits: BoolProperty(
        name="Auto Joint Angle Limits",
        description="Compute swing/twist limits algorithmically from geometry and clearance",
        default=True,
    )
    optimize_colliders: BoolProperty(
        name="Optimize Collider Size & Fit",
        description="Iteratively refine static collider sizes/offsets and chain thickness",
        default=True,
    )
    use_solver_feedback: BoolProperty(
        name="Live XPBD Solver Feedback",
        description="Run short C++ XPBD rest and motion probes to eliminate residual pops",
        default=True,
    )
    max_geom_iters: IntProperty(
        name="Geom Iters",
        description="Maximum iterative geometric SDF refinement passes",
        default=8,
        min=1,
        max=20,
    )
    max_sim_iters: IntProperty(
        name="Solver Iters",
        description="Maximum closed-loop C++ XPBD feedback passes",
        default=4,
        min=1,
        max=10,
    )
    last_summary: StringProperty(
        name="Last Result",
        default="",
    )


class XPBDOPT_OT_optimize_physics(Operator):
    """Iteratively inspect and optimize colliders, joint angle limits, and Hair/Skirt/Chest physics."""

    bl_idname = "xpbd_opt.optimize_physics"
    bl_label = "Optimize Physics & Colliders"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _resolve_active_armature(context)
        if arm is None:
            self.report({"ERROR"}, "Select an Armature (or bound Mesh) with XPBD physics")
            return {"CANCELLED"}
        if not is_xpbd_available() or not arm.xpbd_bone_physics.is_setup:
            self.report({"ERROR"}, "XPBD Bone Physics is not set up on the selected Armature")
            return {"CANCELLED"}

        opt_s = context.scene.xpbd_opt_settings
        cfg = OptimizerConfig(
            normalize_physics=bool(opt_s.normalize_physics),
            optimize_joint_limits=bool(opt_s.optimize_joint_limits),
            optimize_colliders=bool(opt_s.optimize_colliders),
            optimize_chain_shapes=bool(opt_s.optimize_colliders),
            use_solver_feedback=bool(opt_s.use_solver_feedback),
            max_geom_iters=int(opt_s.max_geom_iters),
            max_sim_iters=int(opt_s.max_sim_iters),
        )
        try:
            report = optimize_armature_physics(arm, cfg)
        except Exception as exc:
            self.report({"ERROR"}, f"XPBD optimization failed: {exc}")
            logger.exception("XPBD optimization failed")
            return {"CANCELLED"}

        summary = report.format_summary()
        opt_s.last_summary = summary
        self.report({"INFO"}, f"Optimized: {summary}")
        return {"FINISHED"}


def draw_optimizer_ui(layout, context) -> None:
    """Draw a compact, self-contained optimizer UI box inside any panel layout."""
    box = layout.box()
    box.label(text="XPBD Physics Optimizer", icon="MOD_SMOOTH")
    opt_s = getattr(context.scene, "xpbd_opt_settings", None)
    if opt_s is None:
        return
    col = box.column(align=True)
    col.prop(opt_s, "normalize_physics")
    col.prop(opt_s, "optimize_joint_limits")
    col.prop(opt_s, "optimize_colliders")
    col.prop(opt_s, "use_solver_feedback")
    row = box.row()
    row.scale_y = 1.15
    row.operator("xpbd_opt.optimize_physics", icon="MOD_SMOOTH")
    if opt_s.last_summary:
        box.label(text=opt_s.last_summary, icon="INFO")


CLASSES = (
    XPBDOPT_PG_Settings,
    XPBDOPT_OT_optimize_physics,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.xpbd_opt_settings = PointerProperty(type=XPBDOPT_PG_Settings)


def unregister() -> None:
    if hasattr(bpy.types.Scene, "xpbd_opt_settings"):
        del bpy.types.Scene.xpbd_opt_settings
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
