"""Pure-stdlib ctypes wrapper for xpbd_bone_capi (zero Godot dependency).

All quaternions passed to/from the C solver use [x, y, z, w] (scalar-last).
Blender mathutils.Quaternion uses (w, x, y, z); use blender_quat_to_xpbd() /
xpbd_quat_to_blender() when transferring bone transforms.
"""

from __future__ import annotations

import ctypes
from ctypes import POINTER, Structure, c_char_p, c_double, c_float, c_int32, c_uint8, c_uint32, c_void_p
from enum import IntEnum
import os
from pathlib import Path
import platform
import sys
from typing import Iterable, Optional, Sequence, Tuple


class SimdBackend(IntEnum):
    AUTO = 0
    SCALAR = 1
    SSE42 = 2
    AVX2 = 3
    AVX512 = 4


class StepMode(IntEnum):
    VARIABLE_SUBSTEPS = 0
    FIXED_ACCUMULATOR = 1


class BodyMode(IntEnum):
    KINEMATIC = 0
    DYNAMIC = 1
    DRIVEN = 2


class BodyShapeType(IntEnum):
    CAPSULE = 0
    SPHERE = 1
    BOX = 2
    ROUNDED_BOX = 3


class ColliderShapeType(IntEnum):
    SPHERE = 0
    CAPSULE = 1
    BOX = 2
    PLANE = 3
    ROUNDED_BOX = 4


class JointType(IntEnum):
    SWING_TWIST = 0
    HINGE = 1
    LOCKED = 2
    FREE = 3


class EffectorMode(IntEnum):
    FREE = 0
    PIN_POS = 1
    PIN_FULL = 2
    FULCRUM = 3


class GlobalDomainKind(IntEnum):
    BONE_PHYSICS = 0
    FBIK_BODY = 1
    CLOTH = 2
    CUSTOM = 3


class XpbdEffectorDesc(Structure):
    _fields_ = [
        ("body_idx", c_int32),
        ("mode", c_int32),
        ("local_anchor", c_float * 3),
        ("target_pos", c_float * 3),
        ("target_quat", c_float * 4),
        ("pos_compliance", c_float),
        ("rot_compliance", c_float),
        ("enable_pole", c_int32),
        ("pole_target", c_float * 3),
        ("pole_local_axis", c_float * 3),
        ("pole_compliance", c_float),
    ]


class XpbdComTargetDesc(Structure):
    _fields_ = [
        ("active", c_int32),
        ("target_pos", c_float * 3),
        ("xy_only", c_int32),
        ("compliance", c_float),
    ]


class XpbdFbikSolveParams(Structure):
    _fields_ = [
        ("iterations", c_int32),
        ("virtual_dt", c_float),
        ("enable_floor", c_int32),
        ("floor_z", c_float),
        ("enable_balance", c_int32),
        ("balance_compliance", c_float),
        ("enable_colliders", c_int32),
        ("enable_self_collision", c_int32),
        ("enable_pose_drives", c_int32),
    ]


class XpbdComTelemetry(Structure):
    _fields_ = [
        ("com_pos", c_float * 3),
        ("com_vel", c_float * 3),
        ("ground_proj", c_float * 3),
        ("total_mass", c_float),
        ("linear_momentum", c_float * 3),
        ("angular_momentum", c_float * 3),
        ("support_center", c_float * 3),
        ("balance_margin", c_float),
        ("is_balanced", c_int32),
        ("fulcrum_count", c_int32),
    ]


class XpbdAutoPhysicsClipParams(Structure):
    _fields_ = [
        ("frame_count", c_int32),
        ("fps", c_float),
        ("gravity", c_float * 3),
        ("floor_z", c_float),
        ("pose_stiffness", c_float),
        ("overlap_amount", c_float),
        ("balance_weight", c_float),
        ("enable_ballistic_lock", c_int32),
        ("enable_angular_momentum", c_int32),
        ("enable_floor", c_int32),
        ("substeps", c_int32),
        ("solver_iterations", c_int32),
    ]


class XpbdGlobalWorldCouplingConfig(Structure):
    _fields_ = [
        ("lockstep_substeps", c_int32),
        ("enable_shared_colliders", c_int32),
        ("enable_global_forces", c_int32),
        ("enable_body_to_cloth", c_int32),
        ("enable_cloth_to_body", c_int32),
        ("cloth_to_body_strength", c_float),
        ("enable_fbik_to_bone_colliders", c_int32),
        ("fbik_collider_layer", c_uint32),
    ]


class XpbdGlobalWorldForces(Structure):
    _fields_ = [
        ("gravity", c_float * 3),
        ("wind_direction", c_float * 3),
        ("wind_strength", c_float),
        ("wind_turbulence", c_float),
        ("wind_frequency", c_float),
    ]


class XpbdGlobalRigidAttachDesc(Structure):
    _fields_ = [
        ("kind", c_int32),
        ("enabled", c_int32),
        ("step_in_world", c_int32),
        ("export_colliders_to_cloth", c_int32),
        ("export_colliders_to_bone", c_int32),
        ("export_collider_layer", c_uint32),
        ("export_dynamic_only", c_int32),
        ("collider_radius_scale", c_float),
        ("receive_shared_colliders", c_int32),
        ("receive_global_forces", c_int32),
    ]


class XpbdGlobalClothAttachDesc(Structure):
    _fields_ = [
        ("enabled", c_int32),
        ("step_in_world", c_int32),
        ("receive_shared_colliders", c_int32),
        ("receive_body_colliders", c_int32),
        ("receive_global_forces", c_int32),
        ("feedback_to_bodies", c_int32),
        ("feedback_strength", c_float),
    ]


class XpbdGlobalWorldStats(Structure):
    _fields_ = [
        ("rigid_domain_count", c_int32),
        ("cloth_domain_count", c_int32),
        ("shared_collider_count", c_int32),
        ("coupled_body_collider_count", c_int32),
        ("lockstep_slices_executed", c_int32),
        ("total_active_contacts", c_int32),
        ("step_us", c_double),
        ("rigid_us", c_double),
        ("cloth_us", c_double),
        ("coupling_us", c_double),
    ]


class XpbdCpuInfo(Structure):
    _fields_ = [
        ("has_sse42", c_int32),
        ("has_osxsave", c_int32),
        ("has_avx2", c_int32),
        ("has_fma", c_int32),
        ("resolved_auto_backend", c_int32),
    ]


class XpbdCpuInfoEx(Structure):
    _fields_ = [
        ("has_sse42", c_int32),
        ("has_osxsave", c_int32),
        ("has_avx2", c_int32),
        ("has_fma", c_int32),
        ("has_avx512f", c_int32),
        ("has_avx512vl", c_int32),
        ("has_avx512dq", c_int32),
        ("has_avx512bw", c_int32),
        ("has_avx512_usable", c_int32),
        ("resolved_auto_backend", c_int32),
    ]


class XpbdWritebackBoneMeta(Structure):
    _fields_ = [
        ("body_idx", c_int32),
        ("parent_meta_idx", c_int32),
        ("is_kinematic", c_int32),
        ("full_transform", c_int32),
        ("rest_rel_mat", c_float * 16),
        ("ref_basis_mat", c_float * 16),
        ("local_com_offset", c_float * 3),
        ("_pad", c_float),
    ]


class XpbdGizmoColliderVisual(Structure):
    _fields_ = [
        ("shape_type", c_int32),
        ("xf_mat", c_float * 16),
        ("radius", c_float),
        ("height", c_float),
        ("box_size", c_float * 3),
        ("corner_radius", c_float),
        ("rgba", c_float * 4),
    ]


class XpbdSimSettings(Structure):
    _fields_ = [
        ("backend", c_int32),
        ("step_mode", c_int32),
        ("substeps", c_int32),
        ("solver_iterations", c_int32),
        ("fixed_timestep", c_float),
        ("max_delta", c_float),
        ("gravity", c_float * 3),
        ("wind_direction", c_float * 3),
        ("wind_strength", c_float),
        ("wind_turbulence", c_float),
        ("wind_frequency", c_float),
        ("max_linear_velocity", c_float),
        ("max_angular_velocity", c_float),
        ("sleep_linear_threshold", c_float),
        ("sleep_angular_threshold", c_float),
        ("enable_self_collision", c_int32),
        ("contact_compliance", c_float),
    ]


class XpbdSimStats(Structure):
    _fields_ = [
        ("active_backend", c_int32),
        ("body_count", c_int32),
        ("positional_count", c_int32),
        ("angular_count", c_int32),
        ("drive_count", c_int32),
        ("distance_count", c_int32),
        ("color_count", c_int32),
        ("active_contacts", c_int32),
        ("substeps_executed", c_int32),
        ("_reserved_pad", c_int32),
        ("step_us", c_double),
        ("integrate_us", c_double),
        ("constraints_us", c_double),
        ("collision_us", c_double),
        ("velocity_us", c_double),
    ]


class XpbdRigidBodyDesc(Structure):
    _fields_ = [
        ("pos", c_float * 3),
        ("quat", c_float * 4),
        ("vel", c_float * 3),
        ("omega", c_float * 3),
        ("mode", c_int32),
        ("shape_type", c_int32),
        ("mass", c_float),
        ("radius", c_float),
        ("half_length", c_float),
        ("shape_axis", c_float * 3),
        ("box_half_extents", c_float * 3),
        ("corner_radius", c_float),
        ("shape_local_quat", c_float * 4),
        ("linear_drag", c_float),
        ("angular_drag", c_float),
        ("gravity_scale", c_float),
        ("wind_scale", c_float),
        ("friction", c_float),
        ("restitution", c_float),
        ("collision_layer", c_uint32),
        ("collision_mask", c_uint32),
        ("self_collision", c_int32),
    ]


class XpbdPositionalJointDesc(Structure):
    _fields_ = [
        ("body_a", c_int32),
        ("body_b", c_int32),
        ("local_anchor_a", c_float * 3),
        ("local_anchor_b", c_float * 3),
        ("compliance", c_float),
        ("damping", c_float),
    ]


class XpbdAngularLimitDesc(Structure):
    _fields_ = [
        ("body_a", c_int32),
        ("body_b", c_int32),
        ("joint_type", c_int32),
        ("local_frame_a", c_float * 4),
        ("local_frame_b", c_float * 4),
        ("swing_x", c_float),
        ("swing_z", c_float),
        ("twist_min", c_float),
        ("twist_max", c_float),
        ("hinge_min", c_float),
        ("hinge_max", c_float),
        ("compliance", c_float),
        ("align_compliance", c_float),
        ("enable_swing", c_int32),
        ("enable_twist", c_int32),
    ]


class XpbdPoseDriveDesc(Structure):
    _fields_ = [
        ("body_a", c_int32),
        ("body_b", c_int32),
        ("target_rel_quat", c_float * 4),
        ("compliance", c_float),
        ("damping", c_float),
    ]


class XpbdDistanceConstraintDesc(Structure):
    _fields_ = [
        ("body_a", c_int32),
        ("body_b", c_int32),
        ("local_anchor_a", c_float * 3),
        ("local_anchor_b", c_float * 3),
        ("rest_length", c_float),
        ("stretch_compliance", c_float),
        ("compress_compliance", c_float),
    ]


class XpbdColliderData(Structure):
    _fields_ = [
        ("shape_type", c_int32),
        ("pos", c_float * 3),
        ("quat", c_float * 4),
        ("vel", c_float * 3),
        ("radius", c_float),
        ("half_height", c_float),
        ("half_extents", c_float * 3),
        ("corner_radius", c_float),
        ("collision_layer", c_uint32),
        ("friction", c_float),
        ("restitution", c_float),
        ("inverted", c_int32),
        ("enabled", c_int32),
    ]


class XpbdWorldContactPlane(Structure):
    _fields_ = [
        ("body_idx", c_int32),
        ("point", c_float * 3),
        ("normal", c_float * 3),
        ("friction", c_float),
        ("restitution", c_float),
    ]


class XpbdContactRecord(Structure):
    _fields_ = [
        ("body_a", c_int32),
        ("body_b", c_int32),
        ("local_r_a", c_float * 3),
        ("local_r_b", c_float * 3),
        ("world_point_b", c_float * 3),
        ("normal", c_float * 3),
        ("collider_vel", c_float * 3),
        ("penetration", c_float),
        ("lambda_n", c_float),
        ("friction", c_float),
        ("restitution", c_float),
    ]


class XpbdClothSimSettings(Structure):
    _fields_ = [
        ("substeps", c_int32),
        ("solver_iterations", c_int32),
        ("max_delta", c_float),
        ("gravity", c_float * 3),
        ("wind_direction", c_float * 3),
        ("wind_strength", c_float),
        ("wind_turbulence", c_float),
        ("wind_frequency", c_float),
        ("damping", c_float),
        ("aero_drag", c_float),
        ("aero_lift", c_float),
        ("gravity_scale", c_float),
        ("wind_scale", c_float),
        ("max_velocity", c_float),
        ("collision_thickness", c_float),
        ("friction", c_float),
        ("collision_mask", c_uint32),
        ("enable_self_collision", c_int32),
        ("self_collision_radius", c_float),
        ("self_collision_compliance", c_float),
        ("global_stretch_compliance", c_float),
        ("global_compress_compliance", c_float),
        ("global_bend_compliance", c_float),
        ("shape_retention_scale", c_float),
        ("backstop_scale", c_float),
    ]


class XpbdClothSimStats(Structure):
    _fields_ = [
        ("particle_count", c_int32),
        ("stretch_count", c_int32),
        ("bend_count", c_int32),
        ("tether_count", c_int32),
        ("active_contacts", c_int32),
        ("active_self_contacts", c_int32),
        ("substeps_executed", c_int32),
        ("_pad", c_int32),
        ("step_us", c_double),
        ("integrate_us", c_double),
        ("constraints_us", c_double),
        ("collision_us", c_double),
        ("deform_us", c_double),
    ]


class XpbdClothBindRecord(Structure):
    _fields_ = [
        ("v0", c_int32),
        ("v1", c_int32),
        ("v2", c_int32),
        ("bary_u", c_float),
        ("bary_v", c_float),
        ("bary_w", c_float),
        ("rest_offset", c_float * 3),
        ("blend_weight", c_float),
    ]


class XpbdClothRemeshParams(Structure):
    _fields_ = [
        ("target_spacing", c_float),
        ("target_verts", c_int32),
        ("crease_angle_deg", c_float),
        ("crease_detect_scale", c_float),
        ("min_chain_edges", c_int32),
        ("remesh_iterations", c_int32),
    ]


class XpbdClothRemeshStats(Structure):
    _fields_ = [
        ("vert_count", c_int32),
        ("tri_count", c_int32),
        ("edge_count", c_int32),
        ("mountain_crease_count", c_int32),
        ("valley_crease_count", c_int32),
        ("panel_edge_count", c_int32),
        ("target_spacing", c_float),
        ("edge_min", c_float),
        ("edge_p10", c_float),
        ("edge_median", c_float),
        ("edge_p90", c_float),
        ("edge_max", c_float),
        ("aspect_ratio_median", c_float),
        ("max_proj_err", c_float),
    ]


def blender_quat_to_xpbd(q_wxyz: Sequence[float]) -> Tuple[float, float, float, float]:
    """Convert Blender (w, x, y, z) quaternion to XPBD (x, y, z, w)."""
    return (float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]), float(q_wxyz[0]))


def xpbd_quat_to_blender(q_xyzw: Sequence[float]) -> Tuple[float, float, float, float]:
    """Convert XPBD (x, y, z, w) quaternion to Blender (w, x, y, z)."""
    return (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))


def _default_lib_candidates() -> Iterable[Path]:
    addon_root = Path(__file__).resolve().parent.parent
    workspace_root = addon_root.parent

    if sys.platform.startswith("win"):
        plat_dir = "windows_x64"
        names = ["xpbd_bone_capi.dll", "libxpbd_bone_capi.dll"]
    elif sys.platform == "darwin":
        arch = platform.machine().lower()
        plat_dir = "macos_arm64" if "arm" in arch or "aarch64" in arch else "macos_x64"
        names = ["libxpbd_bone_capi.dylib", "xpbd_bone_capi.dylib"]
    else:
        plat_dir = "linux_x64"
        names = ["libxpbd_bone_capi.so", "xpbd_bone_capi.so"]

    search_dirs = [
        addon_root / "lib" / plat_dir,
        addon_root / "lib",
        addon_root / "bin",
        workspace_root / "blender_xpbd_port_kit" / "bin",
    ]
    for sdir in search_dirs:
        for name in names:
            yield sdir / name


_CACHED_LIB: Optional[ctypes.CDLL] = None
_CACHED_LIB_PATH: Optional[str] = None
_DLL_DIR_HANDLES: dict[str, object] = {}


def _configure_capi_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.xpbd_capi_version.argtypes = []
    lib.xpbd_capi_version.restype = c_int32

    lib.xpbd_detect_cpu.argtypes = [POINTER(XpbdCpuInfo)]
    lib.xpbd_detect_cpu.restype = None

    lib.xpbd_backend_name.argtypes = [c_int32]
    lib.xpbd_backend_name.restype = c_char_p

    lib.xpbd_default_settings.argtypes = [POINTER(XpbdSimSettings)]
    lib.xpbd_default_settings.restype = None

    lib.xpbd_default_body_desc.argtypes = [POINTER(XpbdRigidBodyDesc)]
    lib.xpbd_default_body_desc.restype = None

    lib.xpbd_default_angular_limit_desc.argtypes = [POINTER(XpbdAngularLimitDesc)]
    lib.xpbd_default_angular_limit_desc.restype = None

    lib.xpbd_default_collider_data.argtypes = [POINTER(XpbdColliderData)]
    lib.xpbd_default_collider_data.restype = None

    lib.xpbd_solver_create.argtypes = []
    lib.xpbd_solver_create.restype = c_void_p

    lib.xpbd_solver_destroy.argtypes = [c_void_p]
    lib.xpbd_solver_destroy.restype = None

    lib.xpbd_solver_clear.argtypes = [c_void_p]
    lib.xpbd_solver_clear.restype = None

    lib.xpbd_solver_set_settings.argtypes = [c_void_p, POINTER(XpbdSimSettings)]
    lib.xpbd_solver_set_settings.restype = None

    lib.xpbd_solver_get_settings.argtypes = [c_void_p, POINTER(XpbdSimSettings)]
    lib.xpbd_solver_get_settings.restype = None

    lib.xpbd_solver_allocate_bodies.argtypes = [c_void_p, c_int32]
    lib.xpbd_solver_allocate_bodies.restype = None

    lib.xpbd_solver_set_body.argtypes = [c_void_p, c_int32, POINTER(XpbdRigidBodyDesc)]
    lib.xpbd_solver_set_body.restype = None

    lib.xpbd_solver_add_positional_joint.argtypes = [c_void_p, POINTER(XpbdPositionalJointDesc)]
    lib.xpbd_solver_add_positional_joint.restype = None

    lib.xpbd_solver_add_angular_limit.argtypes = [c_void_p, POINTER(XpbdAngularLimitDesc)]
    lib.xpbd_solver_add_angular_limit.restype = None

    lib.xpbd_solver_add_pose_drive.argtypes = [c_void_p, POINTER(XpbdPoseDriveDesc)]
    lib.xpbd_solver_add_pose_drive.restype = c_int32

    lib.xpbd_solver_add_distance_constraint.argtypes = [c_void_p, POINTER(XpbdDistanceConstraintDesc)]
    lib.xpbd_solver_add_distance_constraint.restype = None

    lib.xpbd_solver_add_collision_exclusion.argtypes = [c_void_p, c_int32, c_int32]
    lib.xpbd_solver_add_collision_exclusion.restype = None

    lib.xpbd_solver_compile_topology.argtypes = [c_void_p, c_int32]
    lib.xpbd_solver_compile_topology.restype = None

    lib.xpbd_solver_set_kinematic_target.argtypes = [c_void_p, c_int32, POINTER(c_float), POINTER(c_float), c_float]
    lib.xpbd_solver_set_kinematic_target.restype = None

    lib.xpbd_solver_set_kinematic_targets_bulk.argtypes = [
        c_void_p,
        c_int32,
        POINTER(c_int32),
        POINTER(c_float),
        POINTER(c_float),
        c_float,
    ]
    lib.xpbd_solver_set_kinematic_targets_bulk.restype = None

    lib.xpbd_solver_snap_body_pose.argtypes = [c_void_p, c_int32, POINTER(c_float), POINTER(c_float)]
    lib.xpbd_solver_snap_body_pose.restype = None

    lib.xpbd_solver_translate_dynamic_bodies.argtypes = [c_void_p, POINTER(c_float)]
    lib.xpbd_solver_translate_dynamic_bodies.restype = None

    lib.xpbd_solver_transform_dynamic_body.argtypes = [
        c_void_p,
        c_int32,
        POINTER(c_float),
        POINTER(c_float),
        POINTER(c_float),
        c_float,
        c_float,
    ]
    lib.xpbd_solver_transform_dynamic_body.restype = None

    lib.xpbd_solver_damp_dynamic_velocities.argtypes = [c_void_p, c_float, c_float]
    lib.xpbd_solver_damp_dynamic_velocities.restype = None

    lib.xpbd_solver_blend_dynamic_body_toward.argtypes = [c_void_p, c_int32, POINTER(c_float), POINTER(c_float), c_float]
    lib.xpbd_solver_blend_dynamic_body_toward.restype = None

    lib.xpbd_solver_set_pose_drive_target.argtypes = [c_void_p, c_int32, POINTER(c_float)]
    lib.xpbd_solver_set_pose_drive_target.restype = None

    lib.xpbd_solver_set_pose_drive_targets_bulk.argtypes = [c_void_p, c_int32, POINTER(c_int32), POINTER(c_float)]
    lib.xpbd_solver_set_pose_drive_targets_bulk.restype = None

    lib.xpbd_solver_set_pose_drive_compliance.argtypes = [c_void_p, c_int32, c_float]
    lib.xpbd_solver_set_pose_drive_compliance.restype = None

    lib.xpbd_solver_set_colliders.argtypes = [c_void_p, POINTER(XpbdColliderData), c_int32]
    lib.xpbd_solver_set_colliders.restype = None

    lib.xpbd_solver_set_world_contact_planes.argtypes = [c_void_p, POINTER(XpbdWorldContactPlane), c_int32]
    lib.xpbd_solver_set_world_contact_planes.restype = None

    lib.xpbd_solver_apply_impulse.argtypes = [c_void_p, c_int32, POINTER(c_float), POINTER(c_float)]
    lib.xpbd_solver_apply_impulse.restype = None

    lib.xpbd_solver_apply_explosion.argtypes = [c_void_p, POINTER(c_float), c_float, c_float]
    lib.xpbd_solver_apply_explosion.restype = None

    lib.xpbd_solver_set_grab.argtypes = [c_void_p, c_int32, POINTER(c_float), POINTER(c_float), c_float, c_float]
    lib.xpbd_solver_set_grab.restype = None

    lib.xpbd_solver_update_grab_target.argtypes = [c_void_p, POINTER(c_float)]
    lib.xpbd_solver_update_grab_target.restype = None

    lib.xpbd_solver_clear_grab.argtypes = [c_void_p]
    lib.xpbd_solver_clear_grab.restype = None

    lib.xpbd_solver_is_grab_active.argtypes = [c_void_p]
    lib.xpbd_solver_is_grab_active.restype = c_int32

    lib.xpbd_solver_get_grab_body_idx.argtypes = [c_void_p]
    lib.xpbd_solver_get_grab_body_idx.restype = c_int32

    lib.xpbd_solver_get_grab_anchor_world.argtypes = [c_void_p, POINTER(c_float)]
    lib.xpbd_solver_get_grab_anchor_world.restype = None

    lib.xpbd_solver_step.argtypes = [c_void_p, c_float]
    lib.xpbd_solver_step.restype = None

    lib.xpbd_solver_get_stats.argtypes = [c_void_p, POINTER(XpbdSimStats)]
    lib.xpbd_solver_get_stats.restype = None

    lib.xpbd_solver_get_body_count.argtypes = [c_void_p]
    lib.xpbd_solver_get_body_count.restype = c_int32

    lib.xpbd_solver_get_body_pose.argtypes = [c_void_p, c_int32, POINTER(c_float), POINTER(c_float)]
    lib.xpbd_solver_get_body_pose.restype = c_int32

    lib.xpbd_solver_get_body_poses_bulk.argtypes = [c_void_p, POINTER(c_float), POINTER(c_float), c_int32]
    lib.xpbd_solver_get_body_poses_bulk.restype = c_int32

    lib.xpbd_solver_get_last_contacts.argtypes = [c_void_p, POINTER(XpbdContactRecord), c_int32]
    lib.xpbd_solver_get_last_contacts.restype = c_int32

    if hasattr(lib, "xpbd_detect_cpu_ex"):
        lib.xpbd_detect_cpu_ex.argtypes = [POINTER(XpbdCpuInfoEx)]
        lib.xpbd_detect_cpu_ex.restype = None

    if hasattr(lib, "xpbd_solver_compute_bone_writeback_bulk"):
        lib.xpbd_solver_compute_bone_writeback_bulk.argtypes = [
            c_void_p,
            c_int32,
            POINTER(XpbdWritebackBoneMeta),
            POINTER(c_float),
            POINTER(c_int32),
            POINTER(c_float),
            POINTER(c_float),
            c_float,
            POINTER(c_float),
            POINTER(c_int32),
            POINTER(c_float),
        ]
        lib.xpbd_solver_compute_bone_writeback_bulk.restype = c_int32

    if hasattr(lib, "xpbd_solver_build_gizmo_lines"):
        lib.xpbd_solver_build_gizmo_lines.argtypes = [
            c_void_p,
            c_int32,
            POINTER(c_float),
            POINTER(XpbdGizmoColliderVisual),
            c_int32,
            POINTER(c_int32),
            c_int32,
            POINTER(c_float),
            c_int32,
            POINTER(c_float),
            c_int32,
            POINTER(c_float),
            POINTER(c_float),
            c_int32,
            POINTER(c_float),
            POINTER(c_float),
        ]
        lib.xpbd_solver_build_gizmo_lines.restype = c_int32

    if hasattr(lib, "xpbd_solver_set_body_aero"):
        lib.xpbd_solver_set_body_aero.argtypes = [c_void_p, c_int32, c_float, c_float, c_float]
        lib.xpbd_solver_set_body_aero.restype = None

    if hasattr(lib, "xpbd_solver_set_bodies_aero_bulk"):
        lib.xpbd_solver_set_bodies_aero_bulk.argtypes = [
            c_void_p,
            c_int32,
            POINTER(c_int32),
            POINTER(c_float),
            POINTER(c_float),
            POINTER(c_float),
        ]
        lib.xpbd_solver_set_bodies_aero_bulk.restype = None

    if hasattr(lib, "xpbd_solver_set_grab_multi"):
        lib.xpbd_solver_set_grab_multi.argtypes = [
            c_void_p,
            c_int32,
            POINTER(c_int32),
            POINTER(c_float),
            POINTER(c_float),
            POINTER(c_float),
            POINTER(c_float),
        ]
        lib.xpbd_solver_set_grab_multi.restype = None

    if hasattr(lib, "xpbd_solver_update_grab_targets_multi"):
        lib.xpbd_solver_update_grab_targets_multi.argtypes = [c_void_p, c_int32, POINTER(c_float)]
        lib.xpbd_solver_update_grab_targets_multi.restype = None

    if hasattr(lib, "xpbd_solver_get_grab_count"):
        lib.xpbd_solver_get_grab_count.argtypes = [c_void_p]
        lib.xpbd_solver_get_grab_count.restype = c_int32

    if hasattr(lib, "xpbd_solver_get_grab_anchors_world"):
        lib.xpbd_solver_get_grab_anchors_world.argtypes = [c_void_p, POINTER(c_float), c_int32]
        lib.xpbd_solver_get_grab_anchors_world.restype = c_int32

    if hasattr(lib, "xpbd_solver_build_gizmo_lines_ex"):
        lib.xpbd_solver_build_gizmo_lines_ex.argtypes = [
            c_void_p,
            c_int32,
            POINTER(c_float),
            POINTER(XpbdGizmoColliderVisual),
            c_int32,
            POINTER(c_int32),
            POINTER(c_float),
            c_int32,
            POINTER(c_float),
            c_int32,
            POINTER(c_float),
            c_int32,
            POINTER(c_float),
            POINTER(c_float),
            c_float,
            c_int32,
            POINTER(c_float),
            POINTER(c_float),
        ]
        lib.xpbd_solver_build_gizmo_lines_ex.restype = c_int32

    if hasattr(lib, "xpbd_cloth_create"):
        lib.xpbd_cloth_default_settings.argtypes = [POINTER(XpbdClothSimSettings)]
        lib.xpbd_cloth_default_settings.restype = None

        lib.xpbd_cloth_create.argtypes = []
        lib.xpbd_cloth_create.restype = c_void_p

        lib.xpbd_cloth_destroy.argtypes = [c_void_p]
        lib.xpbd_cloth_destroy.restype = None

        lib.xpbd_cloth_clear.argtypes = [c_void_p]
        lib.xpbd_cloth_clear.restype = None

        lib.xpbd_cloth_set_settings.argtypes = [c_void_p, POINTER(XpbdClothSimSettings)]
        lib.xpbd_cloth_set_settings.restype = None

        lib.xpbd_cloth_get_stats.argtypes = [c_void_p, POINTER(XpbdClothSimStats)]
        lib.xpbd_cloth_get_stats.restype = None

        lib.xpbd_cloth_set_particles.argtypes = [
            c_void_p, c_int32, POINTER(c_float), POINTER(c_float),
            POINTER(c_float), POINTER(c_float), POINTER(c_float), POINTER(c_int32),
        ]
        lib.xpbd_cloth_set_particles.restype = None

        lib.xpbd_cloth_set_triangles.argtypes = [c_void_p, POINTER(c_int32), c_int32]
        lib.xpbd_cloth_set_triangles.restype = None

        lib.xpbd_cloth_set_stretch_constraints.argtypes = [
            c_void_p, POINTER(c_int32), POINTER(c_float), POINTER(c_float), POINTER(c_float), c_int32
        ]
        lib.xpbd_cloth_set_stretch_constraints.restype = None

        lib.xpbd_cloth_set_bend_constraints.argtypes = [
            c_void_p, POINTER(c_int32), POINTER(c_float), POINTER(c_float), c_int32
        ]
        lib.xpbd_cloth_set_bend_constraints.restype = None

        lib.xpbd_cloth_set_tether_constraints.argtypes = [
            c_void_p, POINTER(c_int32), POINTER(c_float), POINTER(c_float), c_int32
        ]
        lib.xpbd_cloth_set_tether_constraints.restype = None

        lib.xpbd_cloth_set_bind_records.argtypes = [c_void_p, POINTER(XpbdClothBindRecord), c_int32]
        lib.xpbd_cloth_set_bind_records.restype = None

        lib.xpbd_cloth_compile_topology.argtypes = [c_void_p]
        lib.xpbd_cloth_compile_topology.restype = None

        if hasattr(lib, "xpbd_cloth_update_stretch_compliances"):
            lib.xpbd_cloth_update_stretch_compliances.argtypes = [
                c_void_p, POINTER(c_float), POINTER(c_float), c_int32
            ]
            lib.xpbd_cloth_update_stretch_compliances.restype = None
            lib.xpbd_cloth_update_bend_compliances.argtypes = [c_void_p, POINTER(c_float), c_int32]
            lib.xpbd_cloth_update_bend_compliances.restype = None
            lib.xpbd_cloth_update_tether_params.argtypes = [
                c_void_p, POINTER(c_float), POINTER(c_float), c_int32
            ]
            lib.xpbd_cloth_update_tether_params.restype = None
            lib.xpbd_cloth_update_particle_limits.argtypes = [
                c_void_p, POINTER(c_float), POINTER(c_float), POINTER(c_float), c_int32
            ]
            lib.xpbd_cloth_update_particle_limits.restype = None
            lib.xpbd_cloth_set_particle_positions_preserve.argtypes = [
                c_void_p, POINTER(c_float), c_int32, c_float
            ]
            lib.xpbd_cloth_set_particle_positions_preserve.restype = None

        lib.xpbd_cloth_set_reference_targets_bulk.argtypes = [c_void_p, POINTER(c_float), POINTER(c_float), c_int32]
        lib.xpbd_cloth_set_reference_targets_bulk.restype = None

        lib.xpbd_cloth_snap_to_targets.argtypes = [c_void_p]
        lib.xpbd_cloth_snap_to_targets.restype = None

        lib.xpbd_cloth_translate_dynamic.argtypes = [c_void_p, POINTER(c_float)]
        lib.xpbd_cloth_translate_dynamic.restype = None

        lib.xpbd_cloth_set_colliders.argtypes = [c_void_p, POINTER(XpbdColliderData), c_int32]
        lib.xpbd_cloth_set_colliders.restype = None

        lib.xpbd_cloth_set_grab_multi.argtypes = [
            c_void_p, c_int32, POINTER(c_int32), POINTER(c_float), POINTER(c_float), POINTER(c_float)
        ]
        lib.xpbd_cloth_set_grab_multi.restype = None

        lib.xpbd_cloth_update_grab_targets_multi.argtypes = [c_void_p, c_int32, POINTER(c_float)]
        lib.xpbd_cloth_update_grab_targets_multi.restype = None

        lib.xpbd_cloth_clear_grab.argtypes = [c_void_p]
        lib.xpbd_cloth_clear_grab.restype = None

        lib.xpbd_cloth_step.argtypes = [c_void_p, c_float]
        lib.xpbd_cloth_step.restype = None

        lib.xpbd_cloth_get_particle_count.argtypes = [c_void_p]
        lib.xpbd_cloth_get_particle_count.restype = c_int32

        lib.xpbd_cloth_get_particle_positions.argtypes = [c_void_p, POINTER(c_float), c_int32]
        lib.xpbd_cloth_get_particle_positions.restype = c_int32

        lib.xpbd_cloth_deform_render_mesh.argtypes = [c_void_p, POINTER(c_float), POINTER(c_float), c_int32]
        lib.xpbd_cloth_deform_render_mesh.restype = c_int32

    if hasattr(lib, "xpbd_cloth_remesh_build"):
        lib.xpbd_cloth_remesh_default_params.argtypes = [POINTER(XpbdClothRemeshParams)]
        lib.xpbd_cloth_remesh_default_params.restype = None

        lib.xpbd_cloth_remesh_build.argtypes = [
            POINTER(c_float),
            c_int32,
            POINTER(c_int32),
            c_int32,
            POINTER(XpbdClothRemeshParams),
        ]
        lib.xpbd_cloth_remesh_build.restype = c_void_p

        lib.xpbd_cloth_remesh_get_counts.argtypes = [
            c_void_p,
            POINTER(c_int32),
            POINTER(c_int32),
            POINTER(c_int32),
        ]
        lib.xpbd_cloth_remesh_get_counts.restype = None

        lib.xpbd_cloth_remesh_get_mesh.argtypes = [
            c_void_p,
            POINTER(c_float),
            c_int32,
            POINTER(c_int32),
            c_int32,
            POINTER(c_int32),
            POINTER(c_int32),
            POINTER(c_float),
            c_int32,
        ]
        lib.xpbd_cloth_remesh_get_mesh.restype = c_int32

        lib.xpbd_cloth_remesh_get_stats.argtypes = [c_void_p, POINTER(XpbdClothRemeshStats)]
        lib.xpbd_cloth_remesh_get_stats.restype = None

        lib.xpbd_cloth_remesh_destroy.argtypes = [c_void_p]
        lib.xpbd_cloth_remesh_destroy.restype = None

    if hasattr(lib, "xpbd_solver_solve_fbik"):
        lib.xpbd_default_fbik_params.argtypes = [POINTER(XpbdFbikSolveParams)]
        lib.xpbd_default_fbik_params.restype = None

        lib.xpbd_default_autophysics_params.argtypes = [POINTER(XpbdAutoPhysicsClipParams)]
        lib.xpbd_default_autophysics_params.restype = None

        lib.xpbd_solver_set_body_mobility.argtypes = [c_void_p, c_int32, c_float]
        lib.xpbd_solver_set_body_mobility.restype = None

        lib.xpbd_solver_set_body_mobility_bulk.argtypes = [
            c_void_p,
            c_int32,
            POINTER(c_int32),
            POINTER(c_float),
        ]
        lib.xpbd_solver_set_body_mobility_bulk.restype = None

        lib.xpbd_solver_snap_body_poses_bulk.argtypes = [
            c_void_p,
            c_int32,
            POINTER(c_float),
            POINTER(c_float),
        ]
        lib.xpbd_solver_snap_body_poses_bulk.restype = None

        lib.xpbd_solver_set_pose_drive_compliances_bulk.argtypes = [
            c_void_p,
            c_int32,
            POINTER(c_int32),
            POINTER(c_float),
        ]
        lib.xpbd_solver_set_pose_drive_compliances_bulk.restype = None

        lib.xpbd_solver_set_effectors.argtypes = [c_void_p, POINTER(XpbdEffectorDesc), c_int32]
        lib.xpbd_solver_set_effectors.restype = None

        lib.xpbd_solver_clear_effectors.argtypes = [c_void_p]
        lib.xpbd_solver_clear_effectors.restype = None

        lib.xpbd_solver_set_com_target.argtypes = [c_void_p, POINTER(XpbdComTargetDesc)]
        lib.xpbd_solver_set_com_target.restype = None

        lib.xpbd_solver_clear_com_target.argtypes = [c_void_p]
        lib.xpbd_solver_clear_com_target.restype = None

        lib.xpbd_solver_solve_fbik.argtypes = [c_void_p, POINTER(XpbdFbikSolveParams)]
        lib.xpbd_solver_solve_fbik.restype = None

        lib.xpbd_solver_compute_com_telemetry.argtypes = [c_void_p, c_float, POINTER(XpbdComTelemetry)]
        lib.xpbd_solver_compute_com_telemetry.restype = None

        lib.xpbd_solver_solve_autophysics_clip.argtypes = [
            c_void_p,
            POINTER(XpbdAutoPhysicsClipParams),
            POINTER(c_float),
            POINTER(c_float),
            POINTER(c_int32),
            POINTER(c_float),
            c_int32,
            POINTER(c_uint8),
            POINTER(c_float),
            POINTER(c_float),
            POINTER(c_float),
            POINTER(XpbdComTelemetry),
            POINTER(c_float),
            POINTER(c_uint8),
        ]
        lib.xpbd_solver_solve_autophysics_clip.restype = None

        lib.xpbd_eval_fk_chain_bulk.argtypes = [
            c_int32,
            c_int32,
            POINTER(c_int32),
            POINTER(c_float),
            POINTER(c_float),
            POINTER(c_float),
            POINTER(c_float),
        ]
        lib.xpbd_eval_fk_chain_bulk.restype = c_int32

    if hasattr(lib, "xpbd_world_create"):
        lib.xpbd_default_world_coupling_config.argtypes = [POINTER(XpbdGlobalWorldCouplingConfig)]
        lib.xpbd_default_world_coupling_config.restype = None

        lib.xpbd_default_world_rigid_attach_desc.argtypes = [POINTER(XpbdGlobalRigidAttachDesc)]
        lib.xpbd_default_world_rigid_attach_desc.restype = None

        lib.xpbd_default_world_cloth_attach_desc.argtypes = [POINTER(XpbdGlobalClothAttachDesc)]
        lib.xpbd_default_world_cloth_attach_desc.restype = None

        lib.xpbd_world_create.argtypes = []
        lib.xpbd_world_create.restype = c_void_p

        lib.xpbd_world_destroy.argtypes = [c_void_p]
        lib.xpbd_world_destroy.restype = None

        lib.xpbd_world_clear.argtypes = [c_void_p]
        lib.xpbd_world_clear.restype = None

        lib.xpbd_world_set_coupling_config.argtypes = [c_void_p, POINTER(XpbdGlobalWorldCouplingConfig)]
        lib.xpbd_world_set_coupling_config.restype = None

        lib.xpbd_world_get_coupling_config.argtypes = [c_void_p, POINTER(XpbdGlobalWorldCouplingConfig)]
        lib.xpbd_world_get_coupling_config.restype = None

        lib.xpbd_world_set_global_forces.argtypes = [c_void_p, POINTER(XpbdGlobalWorldForces)]
        lib.xpbd_world_set_global_forces.restype = None

        lib.xpbd_world_set_shared_colliders.argtypes = [c_void_p, POINTER(XpbdColliderData), c_int32]
        lib.xpbd_world_set_shared_colliders.restype = None

        lib.xpbd_world_attach_rigid_solver.argtypes = [c_void_p, c_void_p, POINTER(XpbdGlobalRigidAttachDesc)]
        lib.xpbd_world_attach_rigid_solver.restype = c_int32

        lib.xpbd_world_update_rigid_domain.argtypes = [c_void_p, c_int32, POINTER(XpbdGlobalRigidAttachDesc)]
        lib.xpbd_world_update_rigid_domain.restype = c_int32

        lib.xpbd_world_detach_rigid_solver.argtypes = [c_void_p, c_void_p]
        lib.xpbd_world_detach_rigid_solver.restype = c_int32

        lib.xpbd_world_attach_cloth_solver.argtypes = [c_void_p, c_void_p, POINTER(XpbdGlobalClothAttachDesc)]
        lib.xpbd_world_attach_cloth_solver.restype = c_int32

        lib.xpbd_world_update_cloth_domain.argtypes = [c_void_p, c_int32, POINTER(XpbdGlobalClothAttachDesc)]
        lib.xpbd_world_update_cloth_domain.restype = c_int32

        lib.xpbd_world_detach_cloth_solver.argtypes = [c_void_p, c_void_p]
        lib.xpbd_world_detach_cloth_solver.restype = c_int32

        lib.xpbd_world_step.argtypes = [c_void_p, c_float]
        lib.xpbd_world_step.restype = None

        lib.xpbd_world_get_stats.argtypes = [c_void_p, POINTER(XpbdGlobalWorldStats)]
        lib.xpbd_world_get_stats.restype = None

    return lib


def load_xpbd_capi(lib_path: Optional[Path | str] = None) -> ctypes.CDLL:
    global _CACHED_LIB, _CACHED_LIB_PATH

    target_path: Optional[Path] = None
    if lib_path is not None and str(lib_path).strip():
        target_path = Path(str(lib_path).strip())
    if target_path is None:
        if _CACHED_LIB is not None:
            return _CACHED_LIB
        for cand in _default_lib_candidates():
            if cand.is_file():
                target_path = cand
                break

    if target_path is None or not target_path.is_file():
        tried = ", ".join(str(p) for p in _default_lib_candidates())
        raise FileNotFoundError(f"Could not find xpbd_bone_capi shared library (tried: {tried})")

    resolved_str = str(target_path.resolve())
    if _CACHED_LIB is not None and _CACHED_LIB_PATH == resolved_str:
        return _CACHED_LIB

    if sys.platform.startswith("win") and hasattr(os, "add_dll_directory"):
        parent_str = str(target_path.resolve().parent)
        if parent_str not in _DLL_DIR_HANDLES:
            try:
                _DLL_DIR_HANDLES[parent_str] = os.add_dll_directory(parent_str)
            except OSError:
                pass

    lib = ctypes.CDLL(resolved_str)
    _configure_capi_signatures(lib)
    _CACHED_LIB = lib
    _CACHED_LIB_PATH = resolved_str
    return lib


def _to_c_float3(v: Sequence[float]):
    return (c_float * 3)(float(v[0]), float(v[1]), float(v[2]))


def _to_c_float4(q: Sequence[float]):
    return (c_float * 4)(float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _as_c_array_ptr(buf, elem_ctype, expected_len: int):
    if isinstance(buf, ctypes.Array):
        return ctypes.cast(buf, POINTER(elem_ctype))
    if hasattr(buf, "ctypes"):
        return buf.ctypes.data_as(POINTER(elem_ctype))
    arr_t = elem_ctype * expected_len
    return ctypes.cast(arr_t(*buf), POINTER(elem_ctype))


def _as_opt_c_array_ptr(buf, elem_ctype, expected_len: int):
    if buf is None or expected_len <= 0:
        return None
    return _as_c_array_ptr(buf, elem_ctype, expected_len)


class XpbdSolver:
    """High-level context-managed Python wrapper around an XPBD C-API solver handle."""

    def __init__(self, lib_path: Optional[Path | str] = None) -> None:
        self._lib = load_xpbd_capi(lib_path)
        self._handle = self._lib.xpbd_solver_create()
        if not self._handle:
            raise MemoryError("xpbd_solver_create() returned NULL")

    def __enter__(self) -> "XpbdSolver":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.xpbd_solver_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def dummy_idx(self) -> int:
        """Index of the internal fixed world dummy body in RigidBodySoA (always == active_count)."""
        return self.get_body_count()

    @staticmethod
    def capi_version(lib_path: Optional[Path | str] = None) -> int:
        return int(load_xpbd_capi(lib_path).xpbd_capi_version())

    @staticmethod
    def detect_cpu(lib_path: Optional[Path | str] = None) -> XpbdCpuInfo:
        info = XpbdCpuInfo()
        load_xpbd_capi(lib_path).xpbd_detect_cpu(ctypes.byref(info))
        return info

    @staticmethod
    def detect_cpu_ex(lib_path: Optional[Path | str] = None) -> Optional[XpbdCpuInfoEx]:
        lib = load_xpbd_capi(lib_path)
        if not hasattr(lib, "xpbd_detect_cpu_ex"):
            return None
        info = XpbdCpuInfoEx()
        lib.xpbd_detect_cpu_ex(ctypes.byref(info))
        return info

    @property
    def has_fast_writeback(self) -> bool:
        return hasattr(self._lib, "xpbd_solver_compute_bone_writeback_bulk")

    @property
    def has_fast_gizmo(self) -> bool:
        return hasattr(self._lib, "xpbd_solver_build_gizmo_lines")

    @property
    def has_fast_gizmo_ex(self) -> bool:
        return hasattr(self._lib, "xpbd_solver_build_gizmo_lines_ex")

    @property
    def has_multi_grab(self) -> bool:
        return hasattr(self._lib, "xpbd_solver_set_grab_multi")

    @property
    def has_aero_api(self) -> bool:
        return hasattr(self._lib, "xpbd_solver_set_bodies_aero_bulk")

    @property
    def has_fbik_api(self) -> bool:
        return hasattr(self._lib, "xpbd_solver_solve_fbik")

    @property
    def raw_handle(self):
        return self._handle

    def default_fbik_params(self) -> XpbdFbikSolveParams:
        p = XpbdFbikSolveParams()
        if self.has_fbik_api:
            self._lib.xpbd_default_fbik_params(ctypes.byref(p))
        return p

    def default_autophysics_params(self) -> XpbdAutoPhysicsClipParams:
        p = XpbdAutoPhysicsClipParams()
        if self.has_fbik_api:
            self._lib.xpbd_default_autophysics_params(ctypes.byref(p))
        return p

    def set_body_mobility(self, body_idx: int, weight: float) -> None:
        if self._handle and self.has_fbik_api:
            self._lib.xpbd_solver_set_body_mobility(self._handle, int(body_idx), float(weight))

    def set_body_mobility_bulk(self, indices, weights, count: Optional[int] = None) -> None:
        n = len(indices) if count is None else int(count)
        if not self._handle or n <= 0 or not self.has_fbik_api:
            return
        self._lib.xpbd_solver_set_body_mobility_bulk(
            self._handle,
            n,
            _as_c_array_ptr(indices, c_int32, n),
            _as_c_array_ptr(weights, c_float, n),
        )

    def snap_body_poses_bulk(self, pos_xyz, quat_xyzw, count: int) -> None:
        c = int(count)
        if not self._handle or c <= 0 or not self.has_fbik_api:
            return
        self._lib.xpbd_solver_snap_body_poses_bulk(
            self._handle,
            c,
            _as_c_array_ptr(pos_xyz, c_float, c * 3),
            _as_c_array_ptr(quat_xyzw, c_float, c * 4),
        )

    def set_pose_drive_compliances_bulk(self, drive_indices, compliances, count: Optional[int] = None) -> None:
        n = len(drive_indices) if count is None else int(count)
        if not self._handle or n <= 0 or not self.has_fbik_api:
            return
        self._lib.xpbd_solver_set_pose_drive_compliances_bulk(
            self._handle,
            n,
            _as_c_array_ptr(drive_indices, c_int32, n),
            _as_c_array_ptr(compliances, c_float, n),
        )

    def set_effectors(self, effectors: Sequence[XpbdEffectorDesc]) -> None:
        if not self._handle or not self.has_fbik_api:
            return
        n = len(effectors)
        if n <= 0:
            self._lib.xpbd_solver_clear_effectors(self._handle)
            return
        arr_t = XpbdEffectorDesc * n
        arr = arr_t(*effectors)
        self._lib.xpbd_solver_set_effectors(self._handle, arr, n)

    def clear_effectors(self) -> None:
        if self._handle and self.has_fbik_api:
            self._lib.xpbd_solver_clear_effectors(self._handle)

    def set_com_target(self, com_target: XpbdComTargetDesc) -> None:
        if self._handle and self.has_fbik_api:
            self._lib.xpbd_solver_set_com_target(self._handle, ctypes.byref(com_target))

    def clear_com_target(self) -> None:
        if self._handle and self.has_fbik_api:
            self._lib.xpbd_solver_clear_com_target(self._handle)

    def solve_fbik(self, params: XpbdFbikSolveParams) -> None:
        if self._handle and self.has_fbik_api:
            self._lib.xpbd_solver_solve_fbik(self._handle, ctypes.byref(params))

    def compute_com_telemetry(self, floor_z: float = 0.0) -> XpbdComTelemetry:
        tel = XpbdComTelemetry()
        if self._handle and self.has_fbik_api:
            self._lib.xpbd_solver_compute_com_telemetry(self._handle, float(floor_z), ctypes.byref(tel))
        return tel

    def solve_autophysics_clip(
        self,
        params: XpbdAutoPhysicsClipParams,
        in_pos_xyz,
        in_quat_xyzw,
        fulcrum_body_indices,
        fulcrum_local_anchors_xyz,
        fulcrum_slot_count: int,
        in_fulcrum_flags,
        in_body_overlap_weight,
        out_pos_xyz,
        out_quat_xyzw,
        out_telemetry=None,
        out_target_com_xyz=None,
        out_ballistic_mask=None,
    ) -> None:
        if not self._handle or not self.has_fbik_api:
            return
        F = int(params.frame_count)
        B = self.get_body_count()
        S = int(fulcrum_slot_count)
        self._lib.xpbd_solver_solve_autophysics_clip(
            self._handle,
            ctypes.byref(params),
            _as_c_array_ptr(in_pos_xyz, c_float, F * B * 3),
            _as_c_array_ptr(in_quat_xyzw, c_float, F * B * 4),
            _as_opt_c_array_ptr(fulcrum_body_indices, c_int32, S),
            _as_opt_c_array_ptr(fulcrum_local_anchors_xyz, c_float, S * 3),
            S,
            _as_opt_c_array_ptr(in_fulcrum_flags, c_uint8, F * S),
            _as_opt_c_array_ptr(in_body_overlap_weight, c_float, B),
            _as_c_array_ptr(out_pos_xyz, c_float, F * B * 3),
            _as_c_array_ptr(out_quat_xyzw, c_float, F * B * 4),
            ctypes.cast(out_telemetry, POINTER(XpbdComTelemetry)) if out_telemetry is not None else None,
            _as_opt_c_array_ptr(out_target_com_xyz, c_float, F * 3),
            _as_opt_c_array_ptr(out_ballistic_mask, c_uint8, F),
        )

    def set_body_aero(self, body_idx: int, aero_drag: float, aero_lift: float, wind_phase: float) -> None:
        if hasattr(self._lib, "xpbd_solver_set_body_aero"):
            self._lib.xpbd_solver_set_body_aero(
                self._handle, int(body_idx), float(aero_drag), float(aero_lift), float(wind_phase)
            )

    def set_bodies_aero_bulk(self, indices, aero_drag, aero_lift, wind_phase, count: Optional[int] = None) -> None:
        if not self.has_aero_api:
            return
        n = len(indices) if count is None else int(count)
        if n <= 0:
            return
        idx_p = _as_c_array_ptr(indices, c_int32, n)
        ad_p = _as_opt_c_array_ptr(aero_drag, c_float, n)
        al_p = _as_opt_c_array_ptr(aero_lift, c_float, n)
        wp_p = _as_opt_c_array_ptr(wind_phase, c_float, n)
        self._lib.xpbd_solver_set_bodies_aero_bulk(self._handle, n, idx_p, ad_p, al_p, wp_p)

    @staticmethod
    def backend_name(backend: int, lib_path: Optional[Path | str] = None) -> str:
        raw = load_xpbd_capi(lib_path).xpbd_backend_name(int(backend))
        return raw.decode("utf-8") if raw else "Unknown"

    def default_settings(self) -> XpbdSimSettings:
        s = XpbdSimSettings()
        self._lib.xpbd_default_settings(ctypes.byref(s))
        return s

    def default_body_desc(self) -> XpbdRigidBodyDesc:
        d = XpbdRigidBodyDesc()
        self._lib.xpbd_default_body_desc(ctypes.byref(d))
        return d

    def default_angular_limit_desc(self) -> XpbdAngularLimitDesc:
        d = XpbdAngularLimitDesc()
        self._lib.xpbd_default_angular_limit_desc(ctypes.byref(d))
        return d

    def default_collider_data(self) -> XpbdColliderData:
        c = XpbdColliderData()
        self._lib.xpbd_default_collider_data(ctypes.byref(c))
        return c

    def clear(self) -> None:
        self._lib.xpbd_solver_clear(self._handle)

    def set_settings(self, settings: XpbdSimSettings) -> None:
        self._lib.xpbd_solver_set_settings(self._handle, ctypes.byref(settings))

    def get_settings(self) -> XpbdSimSettings:
        s = XpbdSimSettings()
        self._lib.xpbd_solver_get_settings(self._handle, ctypes.byref(s))
        return s

    def allocate_bodies(self, count: int) -> None:
        self._lib.xpbd_solver_allocate_bodies(self._handle, int(count))

    def set_body(self, idx: int, desc: XpbdRigidBodyDesc) -> None:
        self._lib.xpbd_solver_set_body(self._handle, int(idx), ctypes.byref(desc))

    def add_positional_joint(
        self,
        body_a: int,
        body_b: int,
        local_anchor_a: Sequence[float] = (0.0, 0.0, 0.0),
        local_anchor_b: Sequence[float] = (0.0, 0.0, 0.0),
        compliance: float = 0.0,
        damping: float = 0.0,
    ) -> None:
        desc = XpbdPositionalJointDesc(
            body_a=int(body_a),
            body_b=int(body_b),
            local_anchor_a=_to_c_float3(local_anchor_a),
            local_anchor_b=_to_c_float3(local_anchor_b),
            compliance=float(compliance),
            damping=float(damping),
        )
        self._lib.xpbd_solver_add_positional_joint(self._handle, ctypes.byref(desc))

    def add_angular_limit(self, desc: XpbdAngularLimitDesc) -> None:
        self._lib.xpbd_solver_add_angular_limit(self._handle, ctypes.byref(desc))

    def add_pose_drive(
        self,
        body_a: int,
        body_b: int,
        target_rel_quat_xyzw: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
        compliance: float = 0.005,
        damping: float = 0.05,
    ) -> int:
        desc = XpbdPoseDriveDesc(
            body_a=int(body_a),
            body_b=int(body_b),
            target_rel_quat=_to_c_float4(target_rel_quat_xyzw),
            compliance=float(compliance),
            damping=float(damping),
        )
        return int(self._lib.xpbd_solver_add_pose_drive(self._handle, ctypes.byref(desc)))

    def add_distance_constraint(
        self,
        body_a: int,
        body_b: int,
        local_anchor_a: Sequence[float] = (0.0, 0.0, 0.0),
        local_anchor_b: Sequence[float] = (0.0, 0.0, 0.0),
        rest_length: float = 0.1,
        stretch_compliance: float = 0.001,
        compress_compliance: float = 0.05,
    ) -> None:
        desc = XpbdDistanceConstraintDesc(
            body_a=int(body_a),
            body_b=int(body_b),
            local_anchor_a=_to_c_float3(local_anchor_a),
            local_anchor_b=_to_c_float3(local_anchor_b),
            rest_length=float(rest_length),
            stretch_compliance=float(stretch_compliance),
            compress_compliance=float(compress_compliance),
        )
        self._lib.xpbd_solver_add_distance_constraint(self._handle, ctypes.byref(desc))

    def add_collision_exclusion(self, body_a: int, body_b: int) -> None:
        self._lib.xpbd_solver_add_collision_exclusion(self._handle, int(body_a), int(body_b))

    def compile_topology(self, exclude_initial_overlaps: bool = False) -> None:
        self._lib.xpbd_solver_compile_topology(self._handle, 1 if exclude_initial_overlaps else 0)

    def set_kinematic_target(
        self,
        body_idx: int,
        pos_xyz: Sequence[float],
        quat_xyzw: Sequence[float],
        frame_dt: float,
    ) -> None:
        p = _to_c_float3(pos_xyz)
        q = _to_c_float4(quat_xyzw)
        self._lib.xpbd_solver_set_kinematic_target(self._handle, int(body_idx), p, q, float(frame_dt))

    def set_kinematic_targets_bulk(
        self,
        indices,
        pos_xyz,
        quat_xyzw,
        frame_dt: float,
        count: Optional[int] = None,
    ) -> None:
        n = len(indices) if count is None else int(count)
        if n <= 0:
            return
        idx_p = _as_c_array_ptr(indices, c_int32, n)
        pos_p = _as_c_array_ptr(pos_xyz, c_float, n * 3)
        quat_p = _as_c_array_ptr(quat_xyzw, c_float, n * 4)
        self._lib.xpbd_solver_set_kinematic_targets_bulk(self._handle, n, idx_p, pos_p, quat_p, float(frame_dt))

    def snap_body_pose(self, body_idx: int, pos_xyz: Sequence[float], quat_xyzw: Sequence[float]) -> None:
        self._lib.xpbd_solver_snap_body_pose(self._handle, int(body_idx), _to_c_float3(pos_xyz), _to_c_float4(quat_xyzw))

    def translate_dynamic_bodies(self, delta_xyz: Sequence[float]) -> None:
        self._lib.xpbd_solver_translate_dynamic_bodies(self._handle, _to_c_float3(delta_xyz))

    def transform_dynamic_body(
        self,
        body_idx: int,
        pivot_from_xyz: Sequence[float],
        pivot_to_xyz: Sequence[float],
        delta_rot_xyzw: Sequence[float],
        trans_blend: float,
        rot_blend: float,
    ) -> None:
        self._lib.xpbd_solver_transform_dynamic_body(
            self._handle,
            int(body_idx),
            _to_c_float3(pivot_from_xyz),
            _to_c_float3(pivot_to_xyz),
            _to_c_float4(delta_rot_xyzw),
            float(trans_blend),
            float(rot_blend),
        )

    def damp_dynamic_velocities(self, linear_factor: float, angular_factor: float) -> None:
        self._lib.xpbd_solver_damp_dynamic_velocities(self._handle, float(linear_factor), float(angular_factor))

    def blend_dynamic_body_toward(
        self,
        body_idx: int,
        target_pos_xyz: Sequence[float],
        target_quat_xyzw: Sequence[float],
        alpha: float,
    ) -> None:
        self._lib.xpbd_solver_blend_dynamic_body_toward(
            self._handle,
            int(body_idx),
            _to_c_float3(target_pos_xyz),
            _to_c_float4(target_quat_xyzw),
            float(alpha),
        )

    def set_pose_drive_target(self, drive_idx: int, quat_xyzw: Sequence[float]) -> None:
        self._lib.xpbd_solver_set_pose_drive_target(self._handle, int(drive_idx), _to_c_float4(quat_xyzw))

    def set_pose_drive_targets_bulk(self, drive_indices, quat_xyzw, count: Optional[int] = None) -> None:
        n = len(drive_indices) if count is None else int(count)
        if n <= 0:
            return
        idx_p = _as_c_array_ptr(drive_indices, c_int32, n)
        quat_p = _as_c_array_ptr(quat_xyzw, c_float, n * 4)
        self._lib.xpbd_solver_set_pose_drive_targets_bulk(self._handle, n, idx_p, quat_p)

    def set_pose_drive_compliance(self, drive_idx: int, compliance: float) -> None:
        self._lib.xpbd_solver_set_pose_drive_compliance(self._handle, int(drive_idx), float(compliance))

    def set_colliders(self, colliders: Sequence[XpbdColliderData]) -> None:
        n = len(colliders)
        if n == 0:
            self._lib.xpbd_solver_set_colliders(self._handle, None, 0)
            return
        arr = (XpbdColliderData * n)(*colliders)
        self._lib.xpbd_solver_set_colliders(self._handle, arr, n)

    def set_colliders_array(self, colliders_arr, count: int) -> None:
        n = int(count)
        if n <= 0 or colliders_arr is None:
            self._lib.xpbd_solver_set_colliders(self._handle, None, 0)
            return
        ptr = ctypes.cast(colliders_arr, POINTER(XpbdColliderData))
        self._lib.xpbd_solver_set_colliders(self._handle, ptr, n)

    def set_world_contact_planes(self, planes: Sequence[XpbdWorldContactPlane]) -> None:
        n = len(planes)
        if n == 0:
            self._lib.xpbd_solver_set_world_contact_planes(self._handle, None, 0)
            return
        arr = (XpbdWorldContactPlane * n)(*planes)
        self._lib.xpbd_solver_set_world_contact_planes(self._handle, arr, n)

    def apply_impulse(
        self,
        body_idx: int,
        impulse_xyz: Sequence[float],
        world_offset_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        self._lib.xpbd_solver_apply_impulse(
            self._handle, int(body_idx), _to_c_float3(impulse_xyz), _to_c_float3(world_offset_xyz)
        )

    def apply_explosion(self, center_xyz: Sequence[float], strength: float, radius: float) -> None:
        self._lib.xpbd_solver_apply_explosion(self._handle, _to_c_float3(center_xyz), float(strength), float(radius))

    def set_grab(
        self,
        body_idx: int,
        local_anchor_xyz: Sequence[float],
        world_target_xyz: Sequence[float],
        compliance: float = 0.0005,
        damping: float = 12.0,
    ) -> None:
        self._lib.xpbd_solver_set_grab(
            self._handle,
            int(body_idx),
            _to_c_float3(local_anchor_xyz),
            _to_c_float3(world_target_xyz),
            float(compliance),
            float(damping),
        )

    def set_grab_multi(
        self,
        body_indices,
        local_anchors_xyz,
        world_targets_xyz,
        compliances,
        dampings,
        count: Optional[int] = None,
    ) -> None:
        if not self.has_multi_grab:
            return
        n = len(body_indices) if count is None else int(count)
        if n <= 0:
            self.clear_grab()
            return
        idx_p = _as_c_array_ptr(body_indices, c_int32, n)
        la_p = _as_opt_c_array_ptr(local_anchors_xyz, c_float, n * 3)
        wt_p = _as_opt_c_array_ptr(world_targets_xyz, c_float, n * 3)
        comp_p = _as_opt_c_array_ptr(compliances, c_float, n)
        damp_p = _as_opt_c_array_ptr(dampings, c_float, n)
        self._lib.xpbd_solver_set_grab_multi(self._handle, n, idx_p, la_p, wt_p, comp_p, damp_p)

    def update_grab_target(self, world_target_xyz: Sequence[float]) -> None:
        self._lib.xpbd_solver_update_grab_target(self._handle, _to_c_float3(world_target_xyz))

    def update_grab_targets_multi(self, world_targets_xyz, count: Optional[int] = None) -> None:
        if not hasattr(self._lib, "xpbd_solver_update_grab_targets_multi"):
            return
        n = (len(world_targets_xyz) // 3) if count is None and not hasattr(world_targets_xyz, "shape") else (
            int(world_targets_xyz.shape[0]) if count is None and hasattr(world_targets_xyz, "shape") else int(count)
        )
        if n <= 0:
            return
        wt_p = _as_c_array_ptr(world_targets_xyz, c_float, n * 3)
        self._lib.xpbd_solver_update_grab_targets_multi(self._handle, n, wt_p)

    def clear_grab(self) -> None:
        self._lib.xpbd_solver_clear_grab(self._handle)

    def is_grab_active(self) -> bool:
        return bool(self._lib.xpbd_solver_is_grab_active(self._handle))

    def get_grab_body_idx(self) -> int:
        return int(self._lib.xpbd_solver_get_grab_body_idx(self._handle))

    def get_grab_count(self) -> int:
        if hasattr(self._lib, "xpbd_solver_get_grab_count"):
            return int(self._lib.xpbd_solver_get_grab_count(self._handle))
        return 1 if self.is_grab_active() else 0

    def get_grab_anchor_world(self) -> Tuple[float, float, float]:
        out = (c_float * 3)()
        self._lib.xpbd_solver_get_grab_anchor_world(self._handle, out)
        return (float(out[0]), float(out[1]), float(out[2]))

    def get_grab_anchors_world(self, max_count: int = 256) -> List[Tuple[float, float, float]]:
        if not hasattr(self._lib, "xpbd_solver_get_grab_anchors_world"):
            return [self.get_grab_anchor_world()] if self.is_grab_active() else []
        n = max(1, int(max_count))
        out = (c_float * (n * 3))()
        total = int(self._lib.xpbd_solver_get_grab_anchors_world(self._handle, out, n))
        cnt = min(total, n)
        return [(float(out[i * 3 + 0]), float(out[i * 3 + 1]), float(out[i * 3 + 2])) for i in range(cnt)]

    def step(self, delta_time: float) -> None:
        self._lib.xpbd_solver_step(self._handle, float(delta_time))

    def get_stats(self) -> XpbdSimStats:
        st = XpbdSimStats()
        self._lib.xpbd_solver_get_stats(self._handle, ctypes.byref(st))
        return st

    def get_body_count(self) -> int:
        return int(self._lib.xpbd_solver_get_body_count(self._handle))

    def get_body_pose(self, body_idx: int) -> Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]:
        pos = (c_float * 3)()
        quat = (c_float * 4)()
        ok = self._lib.xpbd_solver_get_body_pose(self._handle, int(body_idx), pos, quat)
        if not ok:
            raise IndexError(f"Body index out of range: {body_idx}")
        return ((float(pos[0]), float(pos[1]), float(pos[2])), (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])))

    def get_body_poses_bulk(self, max_count: Optional[int] = None, out_pos=None, out_quat=None):
        n = self.get_body_count() if max_count is None else min(int(max_count), self.get_body_count())
        if n <= 0:
            return (0, out_pos, out_quat)
        if out_pos is None:
            out_pos = (c_float * (n * 3))()
        if out_quat is None:
            out_quat = (c_float * (n * 4))()
        pos_p = _as_c_array_ptr(out_pos, c_float, n * 3)
        quat_p = _as_c_array_ptr(out_quat, c_float, n * 4)
        written = int(self._lib.xpbd_solver_get_body_poses_bulk(self._handle, pos_p, quat_p, n))
        return (written, out_pos, out_quat)

    def get_last_contacts(self, max_count: int = 1024):
        arr = (XpbdContactRecord * max_count)()
        total = int(self._lib.xpbd_solver_get_last_contacts(self._handle, arr, max_count))
        return [arr[i] for i in range(min(total, max_count))]

    def compute_bone_writeback_bulk(
        self,
        count: int,
        metas_arr,
        ext_parent_mats,
        has_ext_parent,
        arm_inv_mat16,
        arm_inv_quat_xyzw,
        influence: float,
        out_basis_mats,
        override_basis_mats=None,
        has_override_basis=None,
    ) -> int:
        n = int(count)
        if n <= 0 or metas_arr is None or not self.has_fast_writeback:
            return 0
        metas_p = ctypes.cast(metas_arr, POINTER(XpbdWritebackBoneMeta))
        ext_p = _as_opt_c_array_ptr(ext_parent_mats, c_float, n * 16)
        has_ext_p = _as_opt_c_array_ptr(has_ext_parent, c_int32, n)
        arm_inv_p = _as_c_array_ptr(arm_inv_mat16, c_float, 16)
        arm_q_p = _as_c_array_ptr(arm_inv_quat_xyzw, c_float, 4)
        ovr_p = _as_opt_c_array_ptr(override_basis_mats, c_float, n * 16)
        has_ovr_p = _as_opt_c_array_ptr(has_override_basis, c_int32, n)
        out_p = _as_c_array_ptr(out_basis_mats, c_float, n * 16)
        return int(
            self._lib.xpbd_solver_compute_bone_writeback_bulk(
                self._handle,
                n,
                metas_p,
                ext_p,
                has_ext_p,
                arm_inv_p,
                arm_q_p,
                float(influence),
                ovr_p,
                has_ovr_p,
                out_p,
            )
        )

    def build_gizmo_lines(
        self,
        body_count: int,
        body_rgba,
        colliders_arr,
        collider_count: int,
        link_pairs,
        link_count: int,
        link_rgba,
        show_contacts: bool,
        contact_rgba,
        show_grab: bool,
        grab_target_xyz,
        grab_rgba,
        max_verts: int,
        out_pos,
        out_rgba,
    ) -> int:
        mv = int(max_verts)
        if mv <= 0 or not self.has_fast_gizmo:
            return 0
        bc = int(body_count)
        cc = int(collider_count)
        lc = int(link_count)
        body_rgba_p = _as_opt_c_array_ptr(body_rgba, c_float, bc * 4)
        col_p = ctypes.cast(colliders_arr, POINTER(XpbdGizmoColliderVisual)) if (colliders_arr is not None and cc > 0) else None
        link_p = _as_opt_c_array_ptr(link_pairs, c_int32, lc * 2)
        link_rgba_p = _as_opt_c_array_ptr(link_rgba, c_float, 4)
        contact_rgba_p = _as_opt_c_array_ptr(contact_rgba, c_float, 4)
        grab_tgt_p = _as_opt_c_array_ptr(grab_target_xyz, c_float, 3)
        grab_rgba_p = _as_opt_c_array_ptr(grab_rgba, c_float, 4)
        out_pos_p = _as_c_array_ptr(out_pos, c_float, mv * 3)
        out_rgba_p = _as_c_array_ptr(out_rgba, c_float, mv * 4)
        return int(
            self._lib.xpbd_solver_build_gizmo_lines(
                self._handle,
                bc,
                body_rgba_p,
                col_p,
                cc,
                link_p,
                lc,
                link_rgba_p,
                1 if show_contacts else 0,
                contact_rgba_p,
                1 if show_grab else 0,
                grab_tgt_p,
                grab_rgba_p,
                mv,
                out_pos_p,
                out_rgba_p,
            )
        )

    def build_gizmo_lines_ex(
        self,
        body_count: int,
        body_rgba,
        colliders_arr,
        collider_count: int,
        link_pairs,
        link_anchors_ab,
        link_count: int,
        link_rgba,
        show_contacts: bool,
        contact_rgba,
        show_grab: int,
        grab_target_xyz,
        grab_rgba,
        grab_brush_radius: float,
        max_verts: int,
        out_pos,
        out_rgba,
    ) -> int:
        mv = int(max_verts)
        if mv <= 0:
            return 0
        if not self.has_fast_gizmo_ex:
            return self.build_gizmo_lines(
                body_count,
                body_rgba,
                colliders_arr,
                collider_count,
                link_pairs,
                link_count,
                link_rgba,
                show_contacts,
                contact_rgba,
                bool(show_grab == 1),
                grab_target_xyz,
                grab_rgba,
                max_verts,
                out_pos,
                out_rgba,
            )
        bc = int(body_count)
        cc = int(collider_count)
        lc = int(link_count)
        body_rgba_p = _as_opt_c_array_ptr(body_rgba, c_float, bc * 4)
        col_p = ctypes.cast(colliders_arr, POINTER(XpbdGizmoColliderVisual)) if (colliders_arr is not None and cc > 0) else None
        link_p = _as_opt_c_array_ptr(link_pairs, c_int32, lc * 2)
        link_anc_p = _as_opt_c_array_ptr(link_anchors_ab, c_float, lc * 6)
        link_rgba_p = _as_opt_c_array_ptr(link_rgba, c_float, 4)
        contact_rgba_p = _as_opt_c_array_ptr(contact_rgba, c_float, 4)
        grab_tgt_p = _as_opt_c_array_ptr(grab_target_xyz, c_float, 3)
        grab_rgba_p = _as_opt_c_array_ptr(grab_rgba, c_float, 4)
        out_pos_p = _as_c_array_ptr(out_pos, c_float, mv * 3)
        out_rgba_p = _as_c_array_ptr(out_rgba, c_float, mv * 4)
        return int(
            self._lib.xpbd_solver_build_gizmo_lines_ex(
                self._handle,
                bc,
                body_rgba_p,
                col_p,
                cc,
                link_p,
                link_anc_p,
                lc,
                link_rgba_p,
                1 if show_contacts else 0,
                contact_rgba_p,
                int(show_grab),
                grab_tgt_p,
                grab_rgba_p,
                float(grab_brush_radius),
                mv,
                out_pos_p,
                out_rgba_p,
            )
        )


class XpbdClothSolver:
    """High-level Python wrapper over an opaque XpbdClothHandle (CAPI v5)."""

    def __init__(self, lib_path: Optional[Path | str] = None) -> None:
        self._lib = load_xpbd_capi(lib_path)
        self.has_cloth_api = hasattr(self._lib, "xpbd_cloth_create")
        self._handle: Optional[int] = None
        if self.has_cloth_api:
            self._handle = self._lib.xpbd_cloth_create()
            if not self._handle:
                raise RuntimeError("xpbd_cloth_create() returned NULL")

    def close(self) -> None:
        if self._handle is not None and self.has_cloth_api:
            self._lib.xpbd_cloth_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "XpbdClothSolver":
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.close()

    def clear(self) -> None:
        if self._handle:
            self._lib.xpbd_cloth_clear(self._handle)

    def default_settings(self) -> XpbdClothSimSettings:
        s = XpbdClothSimSettings()
        if self.has_cloth_api:
            self._lib.xpbd_cloth_default_settings(ctypes.byref(s))
        return s

    def set_settings(self, settings: XpbdClothSimSettings) -> None:
        if self._handle:
            self._lib.xpbd_cloth_set_settings(self._handle, ctypes.byref(settings))

    def get_stats(self) -> XpbdClothSimStats:
        st = XpbdClothSimStats()
        if self._handle:
            self._lib.xpbd_cloth_get_stats(self._handle, ctypes.byref(st))
        return st

    def set_particles(
        self,
        count: int,
        pos_xyz,
        inv_mass,
        retention_comp=None,
        backstop_dist=None,
        backstop_inward=None,
        shell_id=None,
    ) -> None:
        n = int(count)
        if not self._handle or n <= 0:
            return
        self._lib.xpbd_cloth_set_particles(
            self._handle,
            n,
            _as_c_array_ptr(pos_xyz, c_float, n * 3),
            _as_c_array_ptr(inv_mass, c_float, n),
            _as_opt_c_array_ptr(retention_comp, c_float, n),
            _as_opt_c_array_ptr(backstop_dist, c_float, n),
            _as_opt_c_array_ptr(backstop_inward, c_float, n),
            _as_opt_c_array_ptr(shell_id, c_int32, n),
        )

    def set_triangles(self, tri_indices, tri_count: int) -> None:
        tc = int(tri_count)
        if not self._handle:
            return
        p = _as_opt_c_array_ptr(tri_indices, c_int32, tc * 3) if tc > 0 else None
        self._lib.xpbd_cloth_set_triangles(self._handle, p, tc)

    def set_stretch_constraints(self, pairs_2, rest_lens, stretch_comps, compress_comps, count: int) -> None:
        c = int(count)
        if not self._handle:
            return
        if c <= 0:
            self._lib.xpbd_cloth_set_stretch_constraints(self._handle, None, None, None, None, 0)
            return
        self._lib.xpbd_cloth_set_stretch_constraints(
            self._handle,
            _as_c_array_ptr(pairs_2, c_int32, c * 2),
            _as_opt_c_array_ptr(rest_lens, c_float, c),
            _as_opt_c_array_ptr(stretch_comps, c_float, c),
            _as_opt_c_array_ptr(compress_comps, c_float, c),
            c,
        )

    def set_bend_constraints(self, quads_4, rest_angles, comps, count: int) -> None:
        c = int(count)
        if not self._handle:
            return
        if c <= 0:
            self._lib.xpbd_cloth_set_bend_constraints(self._handle, None, None, None, 0)
            return
        self._lib.xpbd_cloth_set_bend_constraints(
            self._handle,
            _as_c_array_ptr(quads_4, c_int32, c * 4),
            _as_opt_c_array_ptr(rest_angles, c_float, c),
            _as_opt_c_array_ptr(comps, c_float, c),
            c,
        )

    def set_tether_constraints(self, pairs_2, max_dists, comps, count: int) -> None:
        c = int(count)
        if not self._handle:
            return
        if c <= 0:
            self._lib.xpbd_cloth_set_tether_constraints(self._handle, None, None, None, 0)
            return
        self._lib.xpbd_cloth_set_tether_constraints(
            self._handle,
            _as_c_array_ptr(pairs_2, c_int32, c * 2),
            _as_opt_c_array_ptr(max_dists, c_float, c),
            _as_opt_c_array_ptr(comps, c_float, c),
            c,
        )

    def set_bind_records(self, records_arr, count: int) -> None:
        c = int(count)
        if not self._handle:
            return
        if c <= 0 or records_arr is None:
            self._lib.xpbd_cloth_set_bind_records(self._handle, None, 0)
            return
        ptr = ctypes.cast(records_arr, POINTER(XpbdClothBindRecord))
        self._lib.xpbd_cloth_set_bind_records(self._handle, ptr, c)

    def compile_topology(self) -> None:
        if self._handle:
            self._lib.xpbd_cloth_compile_topology(self._handle)

    @property
    def has_live_update_api(self) -> bool:
        return bool(hasattr(self._lib, "xpbd_cloth_update_stretch_compliances"))

    def update_stretch_compliances(self, stretch_comps, compress_comps, count: int) -> None:
        c = int(count)
        if not self._handle or c <= 0 or not self.has_live_update_api:
            return
        self._lib.xpbd_cloth_update_stretch_compliances(
            self._handle,
            _as_opt_c_array_ptr(stretch_comps, c_float, c),
            _as_opt_c_array_ptr(compress_comps, c_float, c),
            c,
        )

    def update_bend_compliances(self, comps, count: int) -> None:
        c = int(count)
        if not self._handle or c <= 0 or not self.has_live_update_api:
            return
        self._lib.xpbd_cloth_update_bend_compliances(
            self._handle,
            _as_opt_c_array_ptr(comps, c_float, c),
            c,
        )

    def update_tether_params(self, max_dists, comps, count: int) -> None:
        c = int(count)
        if not self._handle or c <= 0 or not self.has_live_update_api:
            return
        self._lib.xpbd_cloth_update_tether_params(
            self._handle,
            _as_opt_c_array_ptr(max_dists, c_float, c),
            _as_opt_c_array_ptr(comps, c_float, c),
            c,
        )

    def update_particle_limits(self, retention_comp, backstop_dist, backstop_inward, count: int) -> None:
        c = int(count)
        if not self._handle or c <= 0 or not self.has_live_update_api:
            return
        self._lib.xpbd_cloth_update_particle_limits(
            self._handle,
            _as_opt_c_array_ptr(retention_comp, c_float, c),
            _as_opt_c_array_ptr(backstop_dist, c_float, c),
            _as_opt_c_array_ptr(backstop_inward, c_float, c),
            c,
        )

    def set_particle_positions_preserve(self, pos_xyz, count: int, vel_damp: float = 0.25) -> None:
        c = int(count)
        if not self._handle or c <= 0 or not self.has_live_update_api:
            return
        self._lib.xpbd_cloth_set_particle_positions_preserve(
            self._handle,
            _as_c_array_ptr(pos_xyz, c_float, c * 3),
            c,
            float(vel_damp),
        )

    def set_reference_targets_bulk(self, pos_xyz, normal_xyz, count: int) -> None:
        c = int(count)
        if not self._handle or c <= 0:
            return
        self._lib.xpbd_cloth_set_reference_targets_bulk(
            self._handle,
            _as_c_array_ptr(pos_xyz, c_float, c * 3),
            _as_opt_c_array_ptr(normal_xyz, c_float, c * 3),
            c,
        )

    def snap_to_targets(self) -> None:
        if self._handle:
            self._lib.xpbd_cloth_snap_to_targets(self._handle)

    def translate_dynamic(self, delta_xyz: Sequence[float]) -> None:
        if self._handle:
            self._lib.xpbd_cloth_translate_dynamic(self._handle, _to_c_float3(delta_xyz))

    def set_colliders_array(self, colliders_arr, count: int) -> None:
        if not self._handle:
            return
        n = int(count)
        if n <= 0 or colliders_arr is None:
            self._lib.xpbd_cloth_set_colliders(self._handle, None, 0)
            return
        ptr = ctypes.cast(colliders_arr, POINTER(XpbdColliderData))
        self._lib.xpbd_cloth_set_colliders(self._handle, ptr, n)

    def set_grab_multi(self, particle_indices, world_targets_xyz, compliances, dampings, count: int) -> None:
        c = int(count)
        if not self._handle:
            return
        if c <= 0:
            self._lib.xpbd_cloth_clear_grab(self._handle)
            return
        self._lib.xpbd_cloth_set_grab_multi(
            self._handle,
            c,
            _as_c_array_ptr(particle_indices, c_int32, c),
            _as_c_array_ptr(world_targets_xyz, c_float, c * 3),
            _as_opt_c_array_ptr(compliances, c_float, c),
            _as_opt_c_array_ptr(dampings, c_float, c),
        )

    def update_grab_targets_multi(self, world_targets_xyz, count: int) -> None:
        c = int(count)
        if not self._handle or c <= 0:
            return
        self._lib.xpbd_cloth_update_grab_targets_multi(
            self._handle, c, _as_c_array_ptr(world_targets_xyz, c_float, c * 3)
        )

    def clear_grab(self) -> None:
        if self._handle:
            self._lib.xpbd_cloth_clear_grab(self._handle)

    def step(self, delta_time: float) -> None:
        if self._handle:
            self._lib.xpbd_cloth_step(self._handle, float(delta_time))

    def get_particle_count(self) -> int:
        return int(self._lib.xpbd_cloth_get_particle_count(self._handle)) if self._handle else 0

    def get_particle_positions(self, out_pos, max_count: int) -> int:
        c = int(max_count)
        if not self._handle or c <= 0:
            return 0
        return int(
            self._lib.xpbd_cloth_get_particle_positions(
                self._handle, _as_c_array_ptr(out_pos, c_float, c * 3), c
            )
        )

    @property
    def raw_handle(self):
        return self._handle

    def deform_render_mesh(self, world_to_local_mat16, out_local_pos, max_verts: int) -> int:
        mv = int(max_verts)
        if not self._handle or mv <= 0:
            return 0
        mat_p = _as_opt_c_array_ptr(world_to_local_mat16, c_float, 16)
        out_p = _as_c_array_ptr(out_local_pos, c_float, mv * 3)
        return int(self._lib.xpbd_cloth_deform_render_mesh(self._handle, mat_p, out_p, mv))


def has_cloth_remesh_api(lib_path: Optional[Path | str] = None) -> bool:
    lib = load_xpbd_capi(lib_path)
    return bool(hasattr(lib, "xpbd_cloth_remesh_build"))


def remesh_cloth_surface_native(
    verts_xyz,
    tris_3,
    target_spacing: float = 0.025,
    target_verts: int = 900,
    crease_angle_deg: float = 28.0,
    crease_detect_scale: float = 1.25,
    min_chain_edges: int = 3,
    remesh_iterations: int = 6,
    lib_path: Optional[Path | str] = None,
):
    """Run native C++ isotropic uniform remeshing & multi-scale crease detection on one mesh shell."""
    import numpy as np

    lib = load_xpbd_capi(lib_path)
    if not hasattr(lib, "xpbd_cloth_remesh_build"):
        raise RuntimeError("Loaded xpbd_bone_capi library does not support C-API v6 cloth remeshing")

    v_arr = np.ascontiguousarray(verts_xyz, dtype=np.float32).reshape((-1, 3))
    t_arr = np.ascontiguousarray(tris_3, dtype=np.int32).reshape((-1, 3))
    nv = int(len(v_arr))
    nt = int(len(t_arr))
    if nv < 3 or nt < 1:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 2), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
            {"vert_count": 0, "tri_count": 0, "edge_count": 0},
        )

    params = XpbdClothRemeshParams()
    lib.xpbd_cloth_remesh_default_params(ctypes.byref(params))
    params.target_spacing = float(target_spacing)
    params.target_verts = int(target_verts)
    params.crease_angle_deg = float(crease_angle_deg)
    params.crease_detect_scale = float(crease_detect_scale)
    params.min_chain_edges = int(min_chain_edges)
    params.remesh_iterations = int(remesh_iterations)

    handle = lib.xpbd_cloth_remesh_build(
        v_arr.ctypes.data_as(POINTER(c_float)),
        nv,
        t_arr.ctypes.data_as(POINTER(c_int32)),
        nt,
        ctypes.byref(params),
    )
    if not handle:
        raise MemoryError("xpbd_cloth_remesh_build() returned NULL")

    try:
        out_nv = c_int32(0)
        out_nt = c_int32(0)
        out_ne = c_int32(0)
        lib.xpbd_cloth_remesh_get_counts(handle, ctypes.byref(out_nv), ctypes.byref(out_nt), ctypes.byref(out_ne))
        c_nv = int(out_nv.value)
        c_nt = int(out_nt.value)
        c_ne = int(out_ne.value)

        out_v = np.empty((c_nv, 3), dtype=np.float32) if c_nv > 0 else np.zeros((0, 3), dtype=np.float32)
        out_t = np.empty((c_nt, 3), dtype=np.int32) if c_nt > 0 else np.zeros((0, 3), dtype=np.int32)
        out_e = np.empty((c_ne, 2), dtype=np.int32) if c_ne > 0 else np.zeros((0, 2), dtype=np.int32)
        out_tags = np.empty((c_ne,), dtype=np.int32) if c_ne > 0 else np.zeros((0,), dtype=np.int32)
        out_folds = np.empty((c_ne,), dtype=np.float32) if c_ne > 0 else np.zeros((0,), dtype=np.float32)

        lib.xpbd_cloth_remesh_get_mesh(
            handle,
            out_v.ctypes.data_as(POINTER(c_float)) if c_nv > 0 else None,
            c_nv,
            out_t.ctypes.data_as(POINTER(c_int32)) if c_nt > 0 else None,
            c_nt,
            out_e.ctypes.data_as(POINTER(c_int32)) if c_ne > 0 else None,
            out_tags.ctypes.data_as(POINTER(c_int32)) if c_ne > 0 else None,
            out_folds.ctypes.data_as(POINTER(c_float)) if c_ne > 0 else None,
            c_ne,
        )

        st = XpbdClothRemeshStats()
        lib.xpbd_cloth_remesh_get_stats(handle, ctypes.byref(st))
        stats_dict = {
            "vert_count": int(st.vert_count),
            "tri_count": int(st.tri_count),
            "edge_count": int(st.edge_count),
            "mountain_crease_count": int(st.mountain_crease_count),
            "valley_crease_count": int(st.valley_crease_count),
            "panel_edge_count": int(st.panel_edge_count),
            "target_spacing": float(st.target_spacing),
            "edge_min": float(st.edge_min),
            "edge_p10": float(st.edge_p10),
            "edge_median": float(st.edge_median),
            "edge_p90": float(st.edge_p90),
            "edge_max": float(st.edge_max),
            "aspect_ratio_median": float(st.aspect_ratio_median),
            "max_proj_err": float(st.max_proj_err),
        }
        return out_v, out_t, out_e, out_tags, out_folds, stats_dict
    finally:
        lib.xpbd_cloth_remesh_destroy(handle)


def has_global_world_api(lib_path: Optional[Path | str] = None) -> bool:
    lib = load_xpbd_capi(lib_path)
    return bool(hasattr(lib, "xpbd_world_create"))


def has_fbik_api(lib_path: Optional[Path | str] = None) -> bool:
    lib = load_xpbd_capi(lib_path)
    return bool(hasattr(lib, "xpbd_solver_solve_fbik"))


def eval_fk_chain_bulk(
    frame_count: int,
    bone_count: int,
    parent_indices,
    rest_rel_mats_16,
    basis_mats_16,
    arm_world_mats_16,
    out_world_mats_16,
    lib_path: Optional[Path | str] = None,
) -> int:
    lib = load_xpbd_capi(lib_path)
    if not hasattr(lib, "xpbd_eval_fk_chain_bulk"):
        return 0
    return int(
        lib.xpbd_eval_fk_chain_bulk(
            int(frame_count),
            int(bone_count),
            _as_c_array_ptr(parent_indices, c_int32, bone_count),
            _as_c_array_ptr(rest_rel_mats_16, c_float, bone_count * 16),
            _as_c_array_ptr(basis_mats_16, c_float, frame_count * bone_count * 16),
            _as_c_array_ptr(arm_world_mats_16, c_float, frame_count * 16),
            _as_c_array_ptr(out_world_mats_16, c_float, frame_count * bone_count * 16),
        )
    )


class XpbdGlobalWorld:
    """Context-managed wrapper around XpbdWorldHandle (C-API v8 unified multi-domain solver)."""

    def __init__(self, lib_path: Optional[Path | str] = None) -> None:
        self._lib = load_xpbd_capi(lib_path)
        if not hasattr(self._lib, "xpbd_world_create"):
            raise RuntimeError("Loaded xpbd_bone_capi library does not support C-API v8 Global World")
        self._handle = self._lib.xpbd_world_create()
        if not self._handle:
            raise MemoryError("xpbd_world_create() returned NULL")

    def __enter__(self) -> "XpbdGlobalWorld":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.xpbd_world_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def raw_handle(self):
        return self._handle

    def clear(self) -> None:
        if self._handle:
            self._lib.xpbd_world_clear(self._handle)

    def default_coupling_config(self) -> XpbdGlobalWorldCouplingConfig:
        cfg = XpbdGlobalWorldCouplingConfig()
        self._lib.xpbd_default_world_coupling_config(ctypes.byref(cfg))
        return cfg

    def default_rigid_attach_desc(self) -> XpbdGlobalRigidAttachDesc:
        d = XpbdGlobalRigidAttachDesc()
        self._lib.xpbd_default_world_rigid_attach_desc(ctypes.byref(d))
        return d

    def default_cloth_attach_desc(self) -> XpbdGlobalClothAttachDesc:
        d = XpbdGlobalClothAttachDesc()
        self._lib.xpbd_default_world_cloth_attach_desc(ctypes.byref(d))
        return d

    def set_coupling_config(self, cfg: XpbdGlobalWorldCouplingConfig) -> None:
        if self._handle:
            self._lib.xpbd_world_set_coupling_config(self._handle, ctypes.byref(cfg))

    def get_coupling_config(self) -> XpbdGlobalWorldCouplingConfig:
        cfg = XpbdGlobalWorldCouplingConfig()
        if self._handle:
            self._lib.xpbd_world_get_coupling_config(self._handle, ctypes.byref(cfg))
        return cfg

    def set_global_forces(self, forces: XpbdGlobalWorldForces) -> None:
        if self._handle:
            self._lib.xpbd_world_set_global_forces(self._handle, ctypes.byref(forces))

    def set_shared_colliders_array(self, colliders_arr, count: int) -> None:
        if not self._handle:
            return
        n = int(count)
        if n <= 0 or colliders_arr is None:
            self._lib.xpbd_world_set_shared_colliders(self._handle, None, 0)
            return
        ptr = ctypes.cast(colliders_arr, POINTER(XpbdColliderData))
        self._lib.xpbd_world_set_shared_colliders(self._handle, ptr, n)

    @staticmethod
    def _unwrap_handle(obj):
        if obj is None:
            return None
        return getattr(obj, "_handle", obj)

    def attach_rigid_solver(self, solver_or_handle, desc: Optional[XpbdGlobalRigidAttachDesc] = None) -> int:
        h = self._unwrap_handle(solver_or_handle)
        if not self._handle or not h:
            return -1
        d = desc if desc is not None else self.default_rigid_attach_desc()
        return int(self._lib.xpbd_world_attach_rigid_solver(self._handle, h, ctypes.byref(d)))

    def update_rigid_domain(self, domain_id: int, desc: XpbdGlobalRigidAttachDesc) -> bool:
        if not self._handle or domain_id < 0:
            return False
        return bool(self._lib.xpbd_world_update_rigid_domain(self._handle, int(domain_id), ctypes.byref(desc)))

    def detach_rigid_solver(self, solver_or_handle) -> bool:
        h = self._unwrap_handle(solver_or_handle)
        if not self._handle or not h:
            return False
        return bool(self._lib.xpbd_world_detach_rigid_solver(self._handle, h))

    def attach_cloth_solver(self, cloth_or_handle, desc: Optional[XpbdGlobalClothAttachDesc] = None) -> int:
        h = self._unwrap_handle(cloth_or_handle)
        if not self._handle or not h:
            return -1
        d = desc if desc is not None else self.default_cloth_attach_desc()
        return int(self._lib.xpbd_world_attach_cloth_solver(self._handle, h, ctypes.byref(d)))

    def update_cloth_domain(self, domain_id: int, desc: XpbdGlobalClothAttachDesc) -> bool:
        if not self._handle or domain_id < 0:
            return False
        return bool(self._lib.xpbd_world_update_cloth_domain(self._handle, int(domain_id), ctypes.byref(desc)))

    def detach_cloth_solver(self, cloth_or_handle) -> bool:
        h = self._unwrap_handle(cloth_or_handle)
        if not self._handle or not h:
            return False
        return bool(self._lib.xpbd_world_detach_cloth_solver(self._handle, h))

    def step(self, delta_time: float) -> None:
        if self._handle:
            self._lib.xpbd_world_step(self._handle, float(delta_time))

    def get_stats(self) -> XpbdGlobalWorldStats:
        st = XpbdGlobalWorldStats()
        if self._handle:
            self._lib.xpbd_world_get_stats(self._handle, ctypes.byref(st))
        return st
