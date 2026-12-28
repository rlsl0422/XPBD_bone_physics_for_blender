"""Fast manual Rigify finger quick-fix operators for MMD Tools Lite N-panel."""

from __future__ import annotations

import logging
import bpy
from bpy.props import BoolProperty, FloatProperty, IntProperty
from bpy.types import Operator

from ..core import finger_tools
from .pipeline_ops import resolve_mmd_lite_pair

logger = logging.getLogger(__name__)


def _resolve_rig_and_targets(context) -> tuple[bpy.types.Object | None, bpy.types.Object | None, list[tuple[str, str]]]:
    arm, mesh = resolve_mmd_lite_pair(context)
    if arm is None or not finger_tools.has_rigify_fingers(arm):
        return None, None, []
    s = context.scene.mmd_lite_settings
    targets = finger_tools.resolve_target_fingers(
        context,
        arm,
        scope=s.finger_tool_scope,
        mirror_lr=s.finger_tool_mirror,
    )
    return arm, mesh, targets


class MMDLITE_OT_finger_roll(Operator):
    """Adjust finger bend/curl roll direction across all 17 Rigify bones with zero rest-pose drift."""

    bl_idname = "mmd_lite.finger_roll"
    bl_label = "Adjust Finger Curl Roll"
    bl_options = {"REGISTER", "UNDO"}

    angle_deg: FloatProperty(
        name="Angle (deg)",
        description="Roll angle offset applied around the bone axis",
        default=180.0,
        min=-360.0,
        max=360.0,
    )
    auto_palm: BoolProperty(
        name="Auto Palm Roll",
        description="Automatically align curl direction inward toward the palm",
        default=False,
    )

    def execute(self, context):
        arm, _mesh, targets = _resolve_rig_and_targets(context)
        if arm is None:
            self.report({"ERROR"}, "Select a Rigify armature with finger bones")
            return {"CANCELLED"}
        if not targets:
            self.report({"WARNING"}, "Select a finger bone (or set Target to Auto/All)")
            return {"CANCELLED"}
        s = context.scene.mmd_lite_settings
        if self.auto_palm:
            n = finger_tools.auto_align_finger_rolls(context, arm, targets)
            self.report({"INFO"}, f"Auto-aligned curl roll on {n} finger(s)")
        else:
            n = finger_tools.roll_fingers(context, arm, targets, self.angle_deg, mirror_lr=s.finger_tool_mirror)
            self.report({"INFO"}, f"Rotated curl roll by {self.angle_deg:+.0f}° on {n} finger(s)")
        return {"FINISHED"}


class MMDLITE_OT_finger_shift_phalanx(Operator):
    """Shift finger phalanges one joint inward (-1) or outward (+1), updating all Rigify bones and weights."""

    bl_idname = "mmd_lite.finger_shift_phalanx"
    bl_label = "Shift Finger Phalanges"
    bl_options = {"REGISTER", "UNDO"}

    direction: IntProperty(
        name="Direction",
        description="-1 shifts inward toward palm; +1 shifts outward toward fingertip",
        default=1,
    )

    def execute(self, context):
        arm, mesh, targets = _resolve_rig_and_targets(context)
        if arm is None:
            self.report({"ERROR"}, "Select a Rigify armature with finger bones")
            return {"CANCELLED"}
        if not targets:
            self.report({"WARNING"}, "Select a finger bone (or set Target to Auto/All)")
            return {"CANCELLED"}
        s = context.scene.mmd_lite_settings
        n, mode_lbl = finger_tools.shift_finger_phalanges(
            context,
            arm,
            mesh,
            targets,
            direction=self.direction,
            reweight=s.finger_tool_reweight,
        )
        dir_lbl = "outward (+1)" if self.direction > 0 else "inward (-1)"
        self.report({"INFO"}, f"Shifted {n} finger(s) {dir_lbl} [{mode_lbl}]")
        return {"FINISHED"}


class MMDLITE_OT_finger_edit_joints(Operator):
    """Enter Edit Mode with only the target finger control bones (f_*.01..03) selected for fast dragging."""

    bl_idname = "mmd_lite.finger_edit_joints"
    bl_label = "Edit Finger Joints"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm, _mesh, targets = _resolve_rig_and_targets(context)
        if arm is None:
            self.report({"ERROR"}, "Select a Rigify armature with finger bones")
            return {"CANCELLED"}
        if not targets:
            self.report({"WARNING"}, "Select a finger bone (or set Target to Auto/All)")
            return {"CANCELLED"}
        sel_n = finger_tools.enter_edit_finger_joints(context, arm, targets)
        self.report({"INFO"}, f"Selected {sel_n} finger control bones — move joints with G, then click Sync Joints")
        return {"FINISHED"}


class MMDLITE_OT_finger_sync_joints(Operator):
    """Sync all internal Rigify finger bones, STRETCH_TO lengths, and optional weights from edited controls."""

    bl_idname = "mmd_lite.finger_sync_joints"
    bl_label = "Sync Finger Joints"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm, mesh, targets = _resolve_rig_and_targets(context)
        if arm is None:
            self.report({"ERROR"}, "Select a Rigify armature with finger bones")
            return {"CANCELLED"}
        if not targets:
            self.report({"WARNING"}, "Select a finger bone (or set Target to Auto/All)")
            return {"CANCELLED"}
        s = context.scene.mmd_lite_settings
        n = finger_tools.sync_finger_joints_from_controls(
            context,
            arm,
            mesh,
            targets,
            mirror_lr=s.finger_tool_mirror,
            reweight=s.finger_tool_reweight,
        )
        self.report({"INFO"}, f"Synced all Rigify bones on {n} finger(s)")
        return {"FINISHED"}


class MMDLITE_OT_finger_test_curl(Operator):
    """Toggle a test curl pose (scale.y = 0.65) on target fingers to check bend direction live."""

    bl_idname = "mmd_lite.finger_test_curl"
    bl_label = "Test Finger Curl"
    bl_options = {"REGISTER", "UNDO"}

    reset_only: BoolProperty(
        name="Reset Only",
        description="Reset finger controls back to flat rest pose",
        default=False,
    )

    def execute(self, context):
        arm, _mesh, targets = _resolve_rig_and_targets(context)
        if arm is None:
            self.report({"ERROR"}, "Select a Rigify armature with finger bones")
            return {"CANCELLED"}
        if not targets:
            self.report({"WARNING"}, "Select a finger bone (or set Target to Auto/All)")
            return {"CANCELLED"}
        curled = finger_tools.toggle_test_finger_curl(context, arm, targets, curl_scale=0.65, reset_only=self.reset_only)
        self.report({"INFO"}, "Test curl active" if curled else "Finger curl reset")
        return {"FINISHED"}


CLASSES = (
    MMDLITE_OT_finger_roll,
    MMDLITE_OT_finger_shift_phalanx,
    MMDLITE_OT_finger_edit_joints,
    MMDLITE_OT_finger_sync_joints,
    MMDLITE_OT_finger_test_curl,
)
