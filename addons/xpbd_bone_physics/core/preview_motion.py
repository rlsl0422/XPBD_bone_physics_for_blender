"""Non-destructive procedural preview motions (Z-up port of XPBDPreviewMotion)."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import bpy
from mathutils import Matrix, Quaternion, Vector


class PreviewMotionController:
    """Applies temporary procedural motion to an Armature and restores cleanly on stop/save."""

    def __init__(self, arm_obj) -> None:
        self.arm_name: str = arm_obj.name
        self.mode: str = "OFF"
        self.time: float = 0.0
        self._has_snapshot: bool = False
        self._base_loc: Vector = Vector((0.0, 0.0, 0.0))
        self._base_rot_quat: Quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        self._base_rot_mode: str = "XYZ"
        self._saved_bones: Dict[str, Tuple[Vector, Quaternion, Vector, str]] = {}

    def _get_arm(self):
        return bpy.data.objects.get(self.arm_name)

    def mutates_pose_bones(self) -> bool:
        """Return True if the active preview mode modifies PoseBone transforms (vs object-only)."""
        return self.mode in ("HEAD_TURN", "WALK_LEGS")

    def set_mode(self, arm_obj, new_mode: str) -> None:
        if new_mode == "OFF":
            self.restore(arm_obj)
            return
        if not self._has_snapshot:
            self._take_snapshot(arm_obj)
        else:
            self._reset_saved_bones(arm_obj)
            self._restore_obj_transform(arm_obj)
        self.mode = new_mode
        self.time = 0.0

    def step(self, arm_obj, delta: float) -> bool:
        if self.mode == "OFF" or arm_obj is None:
            return False
        if not self._has_snapshot:
            self._take_snapshot(arm_obj)
        self.time += max(0.0, float(delta))
        self._apply(arm_obj, self.time)
        return True

    def restore(self, arm_obj=None) -> None:
        if arm_obj is None:
            arm_obj = self._get_arm()
        if arm_obj is not None:
            self._restore_saved_bones_full(arm_obj)
            if self._has_snapshot:
                self._restore_obj_transform(arm_obj)
        self._saved_bones.clear()
        self._has_snapshot = False
        self.mode = "OFF"
        self.time = 0.0

    def _take_snapshot(self, arm_obj) -> None:
        self._base_loc = arm_obj.location.copy()
        self._base_rot_mode = arm_obj.rotation_mode
        if arm_obj.rotation_mode == "QUATERNION":
            self._base_rot_quat = arm_obj.rotation_quaternion.copy()
        else:
            self._base_rot_quat = arm_obj.rotation_euler.to_quaternion()
        self._has_snapshot = True
        self._saved_bones.clear()

    def _restore_obj_transform(self, arm_obj) -> None:
        arm_obj.location = self._base_loc.copy()
        if arm_obj.rotation_mode == "QUATERNION":
            arm_obj.rotation_quaternion = self._base_rot_quat.copy()
        else:
            arm_obj.rotation_euler = self._base_rot_quat.to_euler(arm_obj.rotation_mode)

    def _reset_saved_bones(self, arm_obj) -> None:
        pose_bones = arm_obj.pose.bones
        for bname, (_loc, rot_q, _scale, _rmode) in self._saved_bones.items():
            pb = pose_bones.get(bname)
            if pb is not None:
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = rot_q.copy()

    def _restore_saved_bones_full(self, arm_obj) -> None:
        pose_bones = arm_obj.pose.bones
        for bname, (loc, rot_q, scale, rmode) in self._saved_bones.items():
            pb = pose_bones.get(bname)
            if pb is None:
                continue
            pb.location = loc.copy()
            pb.scale = scale.copy()
            pb.rotation_mode = rmode
            if rmode == "QUATERNION":
                pb.rotation_quaternion = rot_q.copy()
            elif rmode == "AXIS_ANGLE":
                ax, ang = rot_q.to_axis_angle()
                pb.rotation_axis_angle = (ang, ax.x, ax.y, ax.z)
            else:
                pb.rotation_euler = rot_q.to_euler(rmode)

    def _apply(self, arm_obj, t: float) -> None:
        self._restore_obj_transform(arm_obj)
        m = self.mode

        if m == "SWAY":
            arm_obj.location = self._base_loc + Vector((math.sin(t * 2.5) * 0.35, 0.0, abs(math.cos(t * 5.0)) * 0.04))
            self._reset_saved_bones(arm_obj)

        elif m == "HEAD_TURN":
            self._reset_saved_bones(arm_obj)
            self._rotate_bone(
                arm_obj,
                ("頭", "Head", "J_Bip_C_Head", "mixamorig:Head", "spine.006"),
                Vector((0.0, 0.0, 1.0)),
                math.sin(t * 2.4) * 0.65,
                Vector((1.0, 0.0, 0.0)),
                math.sin(t * 1.6) * 0.20,
            )

        elif m == "BOUNCE":
            arm_obj.location = self._base_loc + Vector((0.0, 0.0, abs(math.sin(t * 4.2)) * 0.25))
            self._reset_saved_bones(arm_obj)

        elif m == "SPIN":
            q_spin = Quaternion(Vector((0.0, 0.0, 1.0)), t * 2.3) @ self._base_rot_quat
            if arm_obj.rotation_mode == "QUATERNION":
                arm_obj.rotation_quaternion = q_spin
            else:
                arm_obj.rotation_euler = q_spin.to_euler(arm_obj.rotation_mode)
            self._reset_saved_bones(arm_obj)

        elif m == "WALK_LEGS":
            arm_obj.location = self._base_loc + Vector((0.0, 0.0, abs(math.sin(t * 4.0)) * 0.03))
            self._reset_saved_bones(arm_obj)
            leg_swing = math.sin(t * 4.0) * 0.55
            self._rotate_bone(
                arm_obj,
                ("足.L", "左足", "LeftUpperLeg", "J_Bip_L_UpperLeg", "mixamorig:LeftUpLeg", "thigh.L"),
                Vector((1.0, 0.0, 0.0)),
                -leg_swing,
            )
            self._rotate_bone(
                arm_obj,
                ("足.R", "右足", "RightUpperLeg", "J_Bip_R_UpperLeg", "mixamorig:RightUpLeg", "thigh.R"),
                Vector((1.0, 0.0, 0.0)),
                leg_swing,
            )
            self._rotate_bone(
                arm_obj,
                ("ひざ.L", "左ひざ", "LeftLowerLeg", "J_Bip_L_LowerLeg", "mixamorig:LeftLeg", "shin.L"),
                Vector((1.0, 0.0, 0.0)),
                max(0.0, math.cos(t * 4.0) * 0.55),
            )
            self._rotate_bone(
                arm_obj,
                ("ひざ.R", "右ひざ", "RightLowerLeg", "J_Bip_R_LowerLeg", "mixamorig:RightLeg", "shin.R"),
                Vector((1.0, 0.0, 0.0)),
                max(0.0, -math.cos(t * 4.0) * 0.55),
            )

    def _rotate_bone(
        self,
        arm_obj,
        candidates: Sequence[str],
        axis1_arm: Vector,
        angle1: float,
        axis2_arm: Optional[Vector] = None,
        angle2: float = 0.0,
    ) -> None:
        pose_bones = arm_obj.pose.bones
        pb = None
        for cname in candidates:
            pb = pose_bones.get(cname)
            if pb is not None:
                break
        if pb is None:
            return

        if pb.name not in self._saved_bones:
            if pb.rotation_mode == "QUATERNION":
                q0 = pb.rotation_quaternion.copy()
            elif pb.rotation_mode == "AXIS_ANGLE":
                aa = pb.rotation_axis_angle
                q0 = Quaternion(Vector((aa[1], aa[2], aa[3])), aa[0])
            else:
                q0 = pb.rotation_euler.to_quaternion()
            self._saved_bones[pb.name] = (pb.location.copy(), q0, pb.scale.copy(), pb.rotation_mode)
            pb.rotation_mode = "QUATERNION"

        base_q = self._saved_bones[pb.name][1]
        bone_rest_inv = pb.bone.matrix_local.to_3x3().inverted()
        if pb.parent is not None:
            # Parent posed basis rotation in armature space -> convert armature axis into pb's local basis space
            parent_pose_arm = pb.parent.matrix.to_3x3().normalized()
            rest_rel_3 = pb.parent.bone.matrix_local.to_3x3().inverted() @ pb.bone.matrix_local.to_3x3()
            basis_frame_inv = (parent_pose_arm @ rest_rel_3).inverted()
        else:
            basis_frame_inv = bone_rest_inv

        delta_q = Quaternion((1.0, 0.0, 0.0, 0.0))
        if abs(angle1) > 1e-5 and axis1_arm.length_squared > 0.5:
            loc_ax1 = (basis_frame_inv @ axis1_arm).normalized()
            delta_q = Quaternion(loc_ax1, angle1) @ delta_q
        if axis2_arm is not None and abs(angle2) > 1e-5 and axis2_arm.length_squared > 0.5:
            loc_ax2 = (basis_frame_inv @ axis2_arm).normalized()
            delta_q = Quaternion(loc_ax2, angle2) @ delta_q

        pb.rotation_quaternion = (delta_q @ base_q).normalized()
