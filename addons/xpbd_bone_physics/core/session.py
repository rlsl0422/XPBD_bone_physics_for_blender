"""Per-Armature XPBD simulation session: topology, bulk sync-in, step, write-back, and ray-grab."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import math
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

from .action_utils import get_animated_pose_bone_names
from .auto_setup import expand_chain_bones, is_helper_bone_name
from .curve_store import evaluate_group_curve
from .math_utils import (
    axis_mode_to_vec,
    bl_quat_to_xpbd,
    clamp,
    make_basis_from_cols,
    make_hinge_frame,
    normalize_safe,
    quat_from_to,
    pose_stiffness_overdrive_factor,
    pose_stiffness_to_compliance,
    pose_stiffness_to_root_compliance,
    sample_curve4,
    stiffness_to_compliance,
    xpbd_quat_to_bl,
)
from .xpbd_bridge import (
    BodyMode,
    BodyShapeType,
    ColliderShapeType,
    JointType,
    SimdBackend,
    StepMode,
    XpbdAngularLimitDesc,
    XpbdColliderData,
    XpbdRigidBodyDesc,
    XpbdSimStats,
    XpbdSolver,
    XpbdWritebackBoneMeta,
)


def _quat_angle_rad(q1: Quaternion, q2: Quaternion) -> float:
    d = abs(q1.dot(q2))
    if d >= 1.0:
        return 0.0
    return 2.0 * math.acos(d)


def _pack_mat4_row(dst16, mat: Matrix) -> None:
    """Copy a mathutils 4x4 Matrix row-major into a 16-element float slice/array."""
    dst16[0:4] = mat[0]
    dst16[4:8] = mat[1]
    dst16[8:12] = mat[2]
    dst16[12:16] = mat[3]


def _eval_grab_falloff(u: float, mode: str) -> float:
    u = clamp(float(u), 0.0, 1.0)
    if mode == "CONSTANT":
        return 1.0
    if mode == "LINEAR":
        return 1.0 - u
    if mode == "SHARP":
        t = 1.0 - u
        return t * t
    return (1.0 - u) * (1.0 - u) * (1.0 + 2.0 * u)


def _compute_neighbor_link_anchor_pairs(
    item_a: dict,
    item_b: dict,
) -> List[Tuple[Vector, Vector, float, float]]:
    """Compute (local_anchor_a, local_anchor_b, rest_dist_raw, compliance_mul) for a neighbor link.

    For Box/RoundedBox bodies with AUTO_SIDE or SIDE_DOUBLE, attaches links at facing
    width (X) side edges with non-crossing seam clamping so overlapping rest panels never invert.
    """
    mb_a: MappedBody = item_a["map"]
    mb_b: MappedBody = item_b["map"]
    ch_a = item_a["chain"]
    ch_b = item_b["chain"]
    pa = item_a["rest_com_arm"].translation
    pb = item_b["rest_com_arm"].translation
    d_ab = pb - pa
    d_center = d_ab.length
    if d_center <= 1e-5:
        return []

    mode = getattr(ch_a, "neighbor_link_anchor_mode", "AUTO_SIDE")
    if mode == "AUTO_SIDE" and getattr(ch_b, "neighbor_link_anchor_mode", "AUTO_SIDE") != "AUTO_SIDE":
        mode = getattr(ch_b, "neighbor_link_anchor_mode", "AUTO_SIDE")

    is_box_a = mb_a.shape_type in (BodyShapeType.BOX, BodyShapeType.ROUNDED_BOX)
    is_box_b = mb_b.shape_type in (BodyShapeType.BOX, BodyShapeType.ROUNDED_BOX)
    if mode == "CENTER" or (not is_box_a and not is_box_b):
        return [(Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 0.0)), d_center, 1.0)]

    qa_arm = item_a["rest_com_arm"].to_quaternion().normalized()
    qb_arm = item_b["rest_com_arm"].to_quaternion().normalized()
    qsh_a = (qa_arm @ mb_a.shape_local_quat_bl).normalized()
    qsh_b = (qb_arm @ mb_b.shape_local_quat_bl).normalized()
    x_a = qsh_a @ Vector((1.0, 0.0, 0.0))
    x_b = qsh_b @ Vector((1.0, 0.0, 0.0))
    y_a = qsh_a @ Vector((0.0, 1.0, 0.0))
    y_b = qsh_b @ Vector((0.0, 1.0, 0.0))

    u_ab = d_ab / d_center
    sx_a = (1.0 if u_ab.dot(x_a) >= 0.0 else -1.0) if is_box_a else 0.0
    sx_b = (1.0 if (-u_ab).dot(x_b) >= 0.0 else -1.0) if is_box_b else 0.0
    off_xa = float(mb_a.box_half_extents.x) if is_box_a else 0.0
    off_xb = float(mb_b.box_half_extents.x) if is_box_b else 0.0
    proj_a = abs(u_ab.dot(x_a)) * off_xa
    proj_b = abs((-u_ab).dot(x_b)) * off_xb

    # Clamp inward when facing sides already touch or overlap in rest pose so anchors never cross
    min_seam_gap = 0.006 if d_center > 0.010 else d_center * 0.4
    proj_sum = proj_a + proj_b
    avail = max(0.0, d_center - min_seam_gap)
    if proj_sum > avail and proj_sum > 1e-6:
        scale = avail / proj_sum
        eff_xa = off_xa * scale
        eff_xb = off_xb * scale
    else:
        eff_xa = off_xa
        eff_xb = off_xb

    y_b_aligned = y_b if y_a.dot(y_b) >= 0.0 else -y_b
    y_avg = y_a + y_b_aligned
    dy = abs(d_ab.dot(y_avg.normalized())) if y_avg.length_squared > 1e-8 else 0.0
    ref_hy = max(
        float(mb_a.box_half_extents.y) if is_box_a else 0.0,
        float(mb_b.box_half_extents.y) if is_box_b else 0.0,
        0.01,
    )
    is_shear = dy > 0.35 * ref_hy

    def _make_pair(sh_ya: float, sh_yb: float, comp_mul: float) -> Optional[Tuple[Vector, Vector, float, float]]:
        loc_a_sh = Vector((sx_a * eff_xa, sh_ya, 0.0)) if is_box_a else Vector((0.0, 0.0, 0.0))
        loc_b_sh = Vector((sx_b * eff_xb, sh_yb, 0.0)) if is_box_b else Vector((0.0, 0.0, 0.0))
        la_body = mb_a.shape_local_quat_bl @ loc_a_sh
        lb_body = mb_b.shape_local_quat_bl @ loc_b_sh
        pa_anc = pa + (qa_arm @ la_body)
        pb_anc = pb + (qb_arm @ lb_body)
        rdist = (pa_anc - pb_anc).length
        if rdist < 0.002:
            return None
        return (la_body, lb_body, rdist, comp_mul)

    out: List[Tuple[Vector, Vector, float, float]] = []
    if is_shear:
        sy_a = (1.0 if d_ab.dot(y_a) >= 0.0 else -1.0) if is_box_a else 0.0
        sy_b = (1.0 if (-d_ab).dot(y_b) >= 0.0 else -1.0) if is_box_b else 0.0
        pair = _make_pair(float(mb_a.box_half_extents.y) * 0.45 * sy_a, float(mb_b.box_half_extents.y) * 0.45 * sy_b, 1.0)
        if pair is None:
            pair = _make_pair(0.0, 0.0, 1.0)
        if pair is not None:
            out.append(pair)
    elif mode == "SIDE_DOUBLE" and is_box_a and is_box_b:
        for yf in (0.55, -0.55):
            pair = _make_pair(float(mb_a.box_half_extents.y) * yf, float(mb_b.box_half_extents.y) * yf, 2.0)
            if pair is not None:
                out.append(pair)
    else:
        pair = _make_pair(0.0, 0.0, 1.0)
        if pair is not None:
            out.append(pair)

    if not out:
        return [(Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 0.0)), d_center, 1.0)]
    return out


_COL_SHAPE_MAP = {
    "SPHERE": ColliderShapeType.SPHERE,
    "CAPSULE": ColliderShapeType.CAPSULE,
    "BOX": ColliderShapeType.BOX,
    "PLANE": ColliderShapeType.PLANE,
    "ROUNDED_BOX": ColliderShapeType.ROUNDED_BOX,
}


@dataclass
class MappedBody:
    body_idx: int
    bone_name: str
    parent_bone_name: str = ""
    parent_body_idx: int = -1
    root_kin_body_idx: int = -1
    pose_drive_idx: int = -1
    root_pose_drive_idx: int = -1
    mode: BodyMode = BodyMode.DYNAMIC
    shape_type: BodyShapeType = BodyShapeType.CAPSULE
    writeback_mode: str = "ROTATION_ONLY"
    local_com_offset: Vector = field(default_factory=lambda: Vector((0.0, 0.0, 0.0)))
    shape_axis_local: Vector = field(default_factory=lambda: Vector((0.0, 1.0, 0.0)))
    shape_local_quat_bl: Quaternion = field(default_factory=lambda: Quaternion((1.0, 0.0, 0.0, 0.0)))
    radius: float = 0.04
    half_length: float = 0.08
    box_half_extents: Vector = field(default_factory=lambda: Vector((0.04, 0.08, 0.04)))
    corner_radius: float = 0.0
    mass: float = 0.5
    group_name: str = ""
    chain_idx: int = -1
    rest_local_matrix: Matrix = field(default_factory=lambda: Matrix.Identity(4))
    rest_rel_matrix: Matrix = field(default_factory=lambda: Matrix.Identity(4))
    is_virtual_anchor: bool = False
    anchor_for_bone: str = ""
    has_prev_target: bool = False
    prev_target_pos: Vector = field(default_factory=lambda: Vector((0.0, 0.0, 0.0)))
    prev_target_quat: Quaternion = field(default_factory=lambda: Quaternion((1.0, 0.0, 0.0, 0.0)))
    has_prev_sim: bool = False
    prev_sim_pos: Vector = field(default_factory=lambda: Vector((0.0, 0.0, 0.0)))
    prev_sim_dt: float = 1.0 / 60.0


@dataclass
class JointConeDebug:
    parent_body_idx: int
    child_body_idx: int
    joint_type: JointType
    local_frame_a_bl: Quaternion
    local_anchor_a: Vector
    swing_x: float
    swing_z: float
    hinge_min: float
    hinge_max: float
    group_name: str


class ArmatureSimSession:
    """Manages one C++ XpbdSolver handle and mapping state for a single Blender Armature."""

    def __init__(self, arm_obj, lib_path: Optional[str] = None) -> None:
        self.arm_name: str = arm_obj.name
        self.solver: Optional[XpbdSolver] = XpbdSolver(lib_path=lib_path)
        self.topology_dirty: bool = True

        self.mapped_bodies: List[MappedBody] = []
        self.bone_to_body: Dict[str, int] = {}
        self.joint_cones: List[JointConeDebug] = []
        self.neighbor_link_pairs: List[Tuple[int, int]] = []
        self.neighbor_link_descs: List[Tuple[int, int, Vector, Vector]] = []

        # Anti-drift pose snapshots
        self.base_basis: Dict[str, Matrix] = {}
        self.anim_basis: Dict[str, Matrix] = {}
        self.animated_bones: Set[str] = set()
        self.lock_animated_bones_cache: bool = False
        self.cached_bone_count: int = -1

        # Teleport & Fast-Motion Lock state
        self.has_prev_arm_xform: bool = False
        self.prev_arm_xform: Matrix = Matrix.Identity(4)
        self.fast_lock_hold_timer: float = 0.0
        self.fast_lock_blend: float = 0.0
        self.fast_motion_step_locked: bool = False
        self.pending_small_delta: float = 0.0
        self.internal_bend_count: int = 0
        self.internal_cohesion_count: int = 0

        # Cloth mesh sessions (zero overhead when empty)
        self._lib_path: Optional[str] = lib_path
        self.cloth_sessions: Dict[int, object] = {}
        self._last_collider_count: int = 0
        self._last_teleported: bool = False
        self._last_delta_arm_pos: Vector = Vector((0.0, 0.0, 0.0))
        self._active_cloth_grab_key: Optional[int] = None

        # Collider velocity tracking (col_idx -> (has_prev, prev_pos))
        self.collider_prev_pos: Dict[int, Vector] = {}

        # Grab state (single + multi-body proportional brush)
        self.grab_plane_origin: Vector = Vector((0.0, 0.0, 0.0))
        self.grab_target_world: Vector = Vector((0.0, 0.0, 0.0))
        self.grab_items: List[dict] = []
        self.grab_primary_body_idx: int = -1
        self.grab_weights_map: Dict[int, float] = {}
        self.grab_hover_active: bool = False
        self.grab_hover_world: Vector = Vector((0.0, 0.0, 0.0))
        self.grab_brush_radius_active: float = 0.0
        self._grab_targets_np = np.zeros((0, 3), dtype=np.float32)

        # Reusable bulk transfer arrays
        self._kin_indices_list: List[int] = []
        self._kin_pos_buf = np.zeros((0, 3), dtype=np.float32)
        self._kin_quat_buf = np.zeros((0, 4), dtype=np.float32)
        self._kin_idx_buf = np.zeros((0,), dtype=np.int32)

        self._drive_indices_list: List[int] = []
        self._drive_body_indices_list: List[int] = []
        self._drive_parent_indices_list: List[int] = []
        self._has_world_pose_drive: bool = False
        self._drive_idx_buf = np.zeros((0,), dtype=np.int32)
        self._drive_quat_buf = np.zeros((0, 4), dtype=np.float32)

        self._out_pos_buf = np.zeros((0, 3), dtype=np.float32)
        self._out_quat_buf = np.zeros((0, 4), dtype=np.float32)
        self._prev_bulk_pos_buf = np.zeros((0, 3), dtype=np.float32)
        self._has_prev_bulk_pos: bool = False
        self._last_sim_dt: float = 1.0 / 60.0

        # Fast C++ bulk writeback & zero-depsgraph FK caches
        self.sim_generation: int = 0
        self.has_pose_constraints: bool = False
        self._kin_pb_names: List[str] = []
        self._drive_targets_synced: bool = False
        self._last_kin_q_sig: Optional[Tuple[Tuple[float, float, float, float], ...]] = None
        self._fk_rest_mats: Dict[str, Tuple[str, Matrix]] = {}

        self._wb_metas = None
        self._wb_ext_indices: List[Tuple[int, str, bool]] = []
        self._wb_dyn_indices: List[int] = []
        self._wb_dyn_bone_names: List[str] = []
        self._wb_dyn_idx_arr = np.zeros((0,), dtype=np.int32)
        self._wb_ext_parent_np = np.zeros((0, 16), dtype=np.float32)
        self._wb_has_ext_parent_np = np.zeros((0,), dtype=np.int32)
        self._wb_override_basis_np = np.zeros((0, 16), dtype=np.float32)
        self._wb_has_override_np = np.zeros((0,), dtype=np.int32)
        self._wb_out_np = np.zeros((0, 4, 4), dtype=np.float32)
        self._arm_inv_np = np.zeros((16,), dtype=np.float32)
        self._arm_inv_q_np = np.zeros((4,), dtype=np.float32)

        self._col_ctypes_cap: int = 0
        self._collider_ctypes_buf = None

        self.last_stats: Optional[XpbdSimStats] = None
        self.last_world_stats: Dict[str, object] = {}
        self.last_profile: Dict[str, float] = {
            "sync_in_ms": 0.0,
            "cpp_step_ms": 0.0,
            "write_back_ms": 0.0,
            "gizmo_ms": 0.0,
            "total_addon_ms": 0.0,
        }

        # Optional 1-frame pipelined live preview worker (disabled for Bake / E2E / Grab)
        self._async_executor: Optional[ThreadPoolExecutor] = None
        self._async_future: Optional[Future] = None
        self._async_dt: float = 0.0

    def close(self) -> None:
        self.flush_async()
        if self._async_executor is not None:
            try:
                self._async_executor.shutdown(wait=True)
            except Exception:
                pass
            self._async_executor = None
        for cs in self.cloth_sessions.values():
            try:
                cs.close()
            except Exception:
                pass
        self.cloth_sessions.clear()
        if self.solver is not None:
            self.solver.close()
            self.solver = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def sync_settings(self, arm_obj) -> None:
        if self.solver is None:
            return
        self.flush_async()
        sim_pg = arm_obj.xpbd_bone_physics
        cfg = self.solver.default_settings()

        backend_map = {
            "AUTO": SimdBackend.AUTO,
            "SCALAR": SimdBackend.SCALAR,
            "SSE42": SimdBackend.SSE42,
            "AVX2": SimdBackend.AVX2,
            "AVX512": SimdBackend.AVX512,
        }
        step_map = {
            "VARIABLE_SUBSTEPS": StepMode.VARIABLE_SUBSTEPS,
            "FIXED_ACCUMULATOR": StepMode.FIXED_ACCUMULATOR,
        }
        cfg.backend = int(backend_map.get(sim_pg.simd_backend, SimdBackend.AUTO))
        cfg.step_mode = int(step_map.get(sim_pg.step_mode, StepMode.VARIABLE_SUBSTEPS))
        cfg.substeps = int(clamp(sim_pg.substeps, 1, 32))
        cfg.solver_iterations = int(clamp(sim_pg.solver_iterations, 1, 16))
        cfg.fixed_timestep = 1.0 / max(15.0, float(sim_pg.fixed_fps))
        cfg.max_delta = float(clamp(sim_pg.max_delta, 0.005, 0.25))
        cfg.gravity[:] = (float(sim_pg.gravity[0]), float(sim_pg.gravity[1]), float(sim_pg.gravity[2]))
        cfg.wind_direction[:] = (
            float(sim_pg.wind_direction[0]),
            float(sim_pg.wind_direction[1]),
            float(sim_pg.wind_direction[2]),
        )
        cfg.wind_strength = float(sim_pg.wind_strength)
        cfg.wind_turbulence = float(sim_pg.wind_turbulence)
        cfg.wind_frequency = float(sim_pg.wind_frequency)
        cfg.max_linear_velocity = float(sim_pg.max_linear_velocity)
        cfg.max_angular_velocity = float(sim_pg.max_angular_velocity)
        cfg.enable_self_collision = 1 if sim_pg.enable_self_collision else 0
        cfg.contact_compliance = float(sim_pg.contact_compliance)
        self.solver.set_settings(cfg)

    def ensure_built(self, arm_obj, preserve_state: bool = True) -> bool:
        if self.solver is None or arm_obj is None or arm_obj.type != "ARMATURE":
            return False
        bone_count = len(arm_obj.data.bones)
        if bone_count != self.cached_bone_count:
            self.topology_dirty = True
        if not self.topology_dirty:
            return len(self.mapped_bodies) > 0
        self.build_or_rebuild(arm_obj, preserve_state=preserve_state)
        return len(self.mapped_bodies) > 0

    def build_or_rebuild(self, arm_obj, preserve_state: bool = True) -> None:
        if self.solver is None:
            return
        self.flush_async()
        self.topology_dirty = False
        self.pending_small_delta = 0.0
        self.fast_lock_hold_timer = 0.0
        self.fast_lock_blend = 0.0
        self.fast_motion_step_locked = False

        sim_pg = arm_obj.xpbd_bone_physics
        arm_data = arm_obj.data
        bones = arm_data.bones
        pose_bones = arm_obj.pose.bones
        arm_xform = self._get_effective_arm_world_matrix(arm_obj)
        arm_rot = arm_xform.to_quaternion().normalized()

        # Save previous dynamic state for anti-pop live rebuilds
        prev_states: Dict[str, Tuple[Vector, Quaternion, Vector, BodyMode]] = {}
        if preserve_state and self.mapped_bodies and self.solver.get_body_count() == len(self.mapped_bodies):
            n_prev, p_buf, q_buf = self.solver.get_body_poses_bulk(
                len(self.mapped_bodies), self._out_pos_buf, self._out_quat_buf
            )
            use_bulk_prev = self._has_prev_bulk_pos and len(self._prev_bulk_pos_buf) >= n_prev and self._last_sim_dt > 1e-5
            for idx in range(n_prev):
                mb = self.mapped_bodies[idx]
                if mb.is_virtual_anchor:
                    continue
                pos_w = Vector((float(p_buf[idx, 0]), float(p_buf[idx, 1]), float(p_buf[idx, 2])))
                quat_w = xpbd_quat_to_bl(q_buf[idx])
                vel_est = Vector((0.0, 0.0, 0.0))
                if mb.has_prev_sim and mb.prev_sim_dt > 1e-5:
                    vel_est = (pos_w - mb.prev_sim_pos) / mb.prev_sim_dt
                elif use_bulk_prev:
                    prev_p = self._prev_bulk_pos_buf[idx]
                    vel_est = Vector((
                        (pos_w.x - float(prev_p[0])) / self._last_sim_dt,
                        (pos_w.y - float(prev_p[1])) / self._last_sim_dt,
                        (pos_w.z - float(prev_p[2])) / self._last_sim_dt,
                    ))
                vmax = float(sim_pg.max_linear_velocity)
                if vel_est.length > vmax:
                    vel_est = vel_est.normalized() * vmax
                prev_states[mb.bone_name] = (pos_w, quat_w, vel_est, mb.mode)

        saved_grab_bone = ""
        saved_grab_target = Vector((0.0, 0.0, 0.0))
        saved_grab_anchor = Vector((0.0, 0.0, 0.0))
        if preserve_state and self.solver.is_grab_active():
            g_idx = self.solver.get_grab_body_idx()
            if 0 <= g_idx < len(self.mapped_bodies):
                saved_grab_bone = self.mapped_bodies[g_idx].bone_name
                g_aw = Vector(self.solver.get_grab_anchor_world())
                p_g, q_g = self.solver.get_body_pose(g_idx)
                saved_grab_anchor = xpbd_quat_to_bl(q_g).inverted() @ (g_aw - Vector(p_g))
                saved_grab_target = g_aw

        self.solver.clear()
        self.sync_settings(arm_obj)
        self.mapped_bodies.clear()
        self.bone_to_body.clear()
        self.joint_cones.clear()
        self.neighbor_link_pairs.clear()
        self.neighbor_link_descs.clear()
        self.internal_bend_count = 0
        self.internal_cohesion_count = 0

        self.prev_arm_xform = arm_xform
        self.has_prev_arm_xform = True
        self._last_teleported = False
        self._last_delta_arm_pos = Vector((0.0, 0.0, 0.0))
        self.animated_bones = get_animated_pose_bone_names(arm_obj)

        mode_map = {
            "KINEMATIC": BodyMode.KINEMATIC,
            "DYNAMIC": BodyMode.DYNAMIC,
            "DRIVEN": BodyMode.DRIVEN,
        }
        shape_map = {
            "CAPSULE": BodyShapeType.CAPSULE,
            "SPHERE": BodyShapeType.SPHERE,
            "BOX": BodyShapeType.BOX,
            "ROUNDED_BOX": BodyShapeType.ROUNDED_BOX,
        }
        joint_map = {
            "SWING_TWIST": JointType.SWING_TWIST,
            "HINGE": JointType.HINGE,
            "LOCKED": JointType.LOCKED,
            "FREE": JointType.FREE,
        }

        # Pre-pass: radial rings for SHAPE_ORIENT_RADIAL chains
        radial_rings: Dict[str, dict] = {}
        for ch in sim_pg.chains:
            if not ch.enabled or ch.shape_orientation_mode != "RADIAL":
                continue
            seq = expand_chain_bones(arm_data, ch.root_bone, ch.end_bone)
            if not seq:
                continue
            gkey = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
            ri = radial_rings.setdefault(
                gkey,
                {
                    "anchor_sum": Vector((0.0, 0.0, 0.0)),
                    "dir_sum": Vector((0.0, 0.0, 0.0)),
                    "count": 0,
                    "row_sum": [],
                    "row_count": [],
                    "center": Vector((0.0, 0.0, 0.0)),
                    "axis": Vector((0.0, 0.0, -1.0)),
                },
            )
            if len(ri["row_sum"]) < len(seq):
                diff_n = len(seq) - len(ri["row_sum"])
                ri["row_sum"].extend([Vector((0.0, 0.0, 0.0)) for _ in range(diff_n)])
                ri["row_count"].extend([0 for _ in range(diff_n)])
            for r_bi in range(len(seq)):
                ri["row_sum"][r_bi] += bones[seq[r_bi]].head_local
                ri["row_count"][r_bi] += 1
            p_anchor = bones[seq[0]].head_local
            p_tip = bones[seq[-1]].head_local if len(seq) >= 2 else bones[seq[0]].tail_local
            ri["anchor_sum"] += p_anchor
            d = p_tip - p_anchor
            if d.length_squared > 1e-8:
                ri["dir_sum"] += d.normalized()
            ri["count"] += 1

        for ri in radial_rings.values():
            if ri["count"] > 0:
                ri["center"] = ri["anchor_sum"] / float(ri["count"])
                ri["axis"] = ri["dir_sum"].normalized() if ri["dir_sum"].length_squared > 1e-8 else Vector((0.0, 0.0, -1.0))

        # Pass 1: Collect unique bones across enabled chains
        pending: List[dict] = []
        pending_tethers: List[dict] = []
        seen_bones: Dict[str, int] = {}
        active_chain_seqs: List[Tuple[str, object, List[str]]] = []
        group_strand_counter: Dict[str, int] = {}

        for ch_idx, ch in enumerate(sim_pg.chains):
            if not ch.enabled:
                continue
            seq = expand_chain_bones(arm_data, ch.root_bone, ch.end_bone)
            if not seq:
                continue
            cg_name = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
            strand_idx = group_strand_counter.get(cg_name, 0)
            group_strand_counter[cg_name] = strand_idx + 1
            active_chain_seqs.append((cg_name, ch, seq))

            chain_bone_set = set(seq)
            override_map = {ov.bone_name: ov for ov in ch.overrides if ov.bone_name}

            prev_seg_len = 0.05
            cum_arc_len = 0.0
            tether_root_anchor_arm = Vector((0.0, 0.0, 0.0))

            is_single_bone = (len(seq) == 1)
            for bi, bname in enumerate(seq):
                bone = bones[bname]
                rest_mat = bone.matrix_local
                rest_head = rest_mat.translation.copy()
                rest_q = rest_mat.to_quaternion().normalized()

                if bi == 0:
                    tether_root_anchor_arm = rest_head.copy()
                elif bi >= 1:
                    prev_head = bones[seq[bi - 1]].head_local
                    cum_arc_len += (rest_head - prev_head).length

                # Determine child bone for segment direction & length
                child_bone = None
                for c in bone.children:
                    if c.name in chain_bone_set:
                        child_bone = c
                        break
                if child_bone is None and bone.children:
                    for c in bone.children:
                        if not is_helper_bone_name(c.name):
                            child_bone = c
                            break
                    if child_bone is None:
                        child_bone = bone.children[0]

                axis_local = Vector((0.0, 1.0, 0.0))
                if is_single_bone:
                    tail_delta = rest_q.inverted() @ (bone.tail_local - rest_head)
                    tail_len = tail_delta.length
                    if ch.bone_axis == "AUTO":
                        if tail_len > 1e-4:
                            axis_local = tail_delta.normalized()
                        elif child_bone is not None and (child_bone.head_local - rest_head).length > 1e-4:
                            axis_local = (rest_q.inverted() @ (child_bone.head_local - rest_head)).normalized()
                        elif bone.parent is not None and (rest_head - bone.parent.head_local).length > 1e-4:
                            axis_local = (rest_q.inverted() @ (rest_head - bone.parent.head_local)).normalized()

                        if ch.end_bone_length > 1e-4:
                            seg_len = float(ch.end_bone_length)
                        elif tail_len > 1e-4:
                            seg_len = clamp(tail_len, 0.005, 5.0)
                        elif child_bone is not None and (child_bone.head_local - rest_head).length > 1e-4:
                            seg_len = (child_bone.head_local - rest_head).length
                        else:
                            seg_len = 0.05
                    else:
                        axis_local = axis_mode_to_vec(ch.bone_axis)
                        if ch.end_bone_length > 1e-4:
                            seg_len = float(ch.end_bone_length)
                        elif tail_len > 1e-4:
                            seg_len = clamp(tail_len, 0.005, 5.0)
                        else:
                            seg_len = 0.05
                elif ch.bone_axis == "AUTO":
                    if child_bone is not None:
                        delta_loc = rest_q.inverted() @ (child_bone.head_local - rest_head)
                        if delta_loc.length > 1e-4:
                            axis_local = delta_loc.normalized()
                            seg_len = delta_loc.length
                            prev_seg_len = seg_len
                        else:
                            seg_len = ch.end_bone_length if ch.end_bone_length > 1e-4 else prev_seg_len
                    else:
                        if bone.parent is not None:
                            delta_loc = rest_q.inverted() @ (rest_head - bone.parent.head_local)
                            if delta_loc.length > 1e-4:
                                axis_local = delta_loc.normalized()
                        if ch.end_bone_length > 1e-4:
                            seg_len = ch.end_bone_length
                        elif ch.extend_end_bone:
                            blen = (bone.tail_local - rest_head).length
                            if blen > 1e-4:
                                seg_len = clamp(blen, 0.005, max(prev_seg_len * 1.25, 0.05))
                            else:
                                seg_len = clamp(prev_seg_len, 0.01, 0.5)
                        else:
                            seg_len = 0.0
                else:
                    axis_local = axis_mode_to_vec(ch.bone_axis)
                    if child_bone is not None:
                        d = (child_bone.head_local - rest_head).length
                        if d > 1e-4:
                            seg_len = d
                            prev_seg_len = seg_len
                        else:
                            seg_len = ch.end_bone_length if ch.end_bone_length > 1e-4 else prev_seg_len
                    else:
                        if ch.end_bone_length > 1e-4:
                            seg_len = ch.end_bone_length
                        elif ch.extend_end_bone:
                            blen = (bone.tail_local - rest_head).length
                            if blen > 1e-4:
                                seg_len = clamp(blen, 0.005, max(prev_seg_len * 1.25, 0.05))
                            else:
                                seg_len = clamp(prev_seg_len, 0.01, 0.5)
                        else:
                            seg_len = 0.0

                if ch.enable_tether and len(seq) >= 2 and bi >= 1:
                    max_dist = (cum_arc_len + seg_len * 0.5) * float(ch.tether_max_stretch)
                    if max_dist > 1e-4:
                        pending_tethers.append(
                            {
                                "root_bone_name": seq[0],
                                "target_bone_name": bname,
                                "root_anchor_arm": tether_root_anchor_arm.copy(),
                                "max_dist": max_dist,
                                "compliance": float(ch.tether_compliance),
                            }
                        )

                if bname in seen_bones:
                    continue

                is_root = (bi == 0)
                depth_t = float(bi) / float(len(seq) - 1) if len(seq) > 1 else 0.0
                ov = override_map.get(bname)

                pin_head = False
                if is_root:
                    if ov is not None and ov.body_mode != "INHERIT":
                        mode = mode_map.get(ov.body_mode, BodyMode.DYNAMIC)
                        pin_head = (ch.root_mode == "KINEMATIC" and mode != BodyMode.KINEMATIC)
                    elif ch.root_mode == "KINEMATIC":
                        mode = mode_map.get(ch.body_mode, BodyMode.DYNAMIC)
                        pin_head = (mode != BodyMode.KINEMATIC)
                    else:
                        mode = mode_map.get(ch.root_mode, BodyMode.DYNAMIC)
                        pin_head = False
                else:
                    mode = mode_map.get(ch.body_mode, BodyMode.DYNAMIC)
                    if ov is not None and ov.body_mode != "INHERIT":
                        mode = mode_map.get(ov.body_mode, mode)

                mass_mul = (
                    max(
                        0.01,
                        evaluate_group_curve(
                            arm_obj, cg_name, "mass_curve", depth_t, fallback_curve4=ch.mass_curve, default=1.0
                        ),
                    )
                    if ch.mass_curve.enabled
                    else 1.0
                )
                rad_mul = (
                    max(
                        0.05,
                        evaluate_group_curve(
                            arm_obj, cg_name, "radius_curve", depth_t, fallback_curve4=ch.radius_curve, default=1.0
                        ),
                    )
                    if ch.radius_curve.enabled
                    else 1.0
                )

                mass = float(ch.mass) * mass_mul
                radius = float(ch.radius) * rad_mul
                shape = shape_map.get(ch.shape_type, BodyShapeType.CAPSULE)
                box_size = Vector(ch.box_size)
                corner_r = float(ch.corner_radius)
                c_layer = int(ch.collision_layer)
                c_mask = int(ch.collision_mask)

                if ov is not None:
                    if ov.override_mass:
                        mass = float(ov.mass)
                    if ov.override_shape:
                        shape = shape_map.get(ov.shape_type, shape)
                        radius = float(ov.radius)
                        box_size = Vector(ov.box_size)
                        corner_r = float(ov.corner_radius)
                    if ov.override_collision:
                        c_layer = int(ov.collision_layer)
                        c_mask = int(ov.collision_mask)

                if ch.radius_curve.enabled and (ov is None or not ov.override_shape):
                    box_size.x *= rad_mul

                box_he = Vector(
                    (
                        max(0.0025, box_size.x * 0.5),
                        max(0.0025, box_size.y * 0.5),
                        max(0.0025, box_size.z * 0.5),
                    )
                )
                clamped_cr = (
                    clamp(corner_r, 0.0, min(box_he.x, box_he.y, box_he.z))
                    if shape == BodyShapeType.ROUNDED_BOX
                    else 0.0
                )

                local_com = (
                    Vector((0.0, 0.0, 0.0))
                    if (mode == BodyMode.KINEMATIC or seg_len <= 1e-4)
                    else (axis_local * (seg_len * 0.5))
                )
                com_arm = rest_head + (rest_q @ local_com)
                rest_com_arm = Matrix.Translation(com_arm) @ rest_q.to_matrix().to_4x4()
                world_com = arm_xform @ rest_com_arm

                # Snapshot non-physics base_basis if not yet captured
                if mode != BodyMode.KINEMATIC and bname not in self.base_basis and bname in pose_bones:
                    self.base_basis[bname] = pose_bones[bname].matrix_basis.copy()

                # Shape local orientation for Box / RoundedBox
                shape_loc_q_bl = Quaternion((1.0, 0.0, 0.0, 0.0))
                radial_frame_arm = None
                if shape in (BodyShapeType.BOX, BodyShapeType.ROUNDED_BOX):
                    orient_mode = ch.shape_orientation_mode
                    off_deg = Vector(ch.shape_rotation_offset_deg)
                    q_shape_arm = rest_q.copy()

                    if orient_mode != "BONE_LOCAL" and (not is_root or mode != BodyMode.KINEMATIC):
                        y_arm = normalize_safe(rest_q @ axis_local, Vector((0.0, 0.0, -1.0)))
                        z_arm = Vector((0.0, 0.0, 0.0))
                        has_z = False

                        if orient_mode == "RADIAL":
                            gkey = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
                            ri = radial_rings.get(gkey)
                            r_center = bones[seq[0]].head_local.copy()
                            r_axis = Vector((0.0, 0.0, -1.0))
                            if ri is not None and ri["count"] >= 2:
                                r_center = ri["center"]
                                r_axis = ri["axis"]
                            rad_raw = com_arm - r_center
                            if ri is not None and bi < len(ri["row_count"]) and ri["row_count"][bi] >= 2:
                                row_center = ri["row_sum"][bi] / float(ri["row_count"][bi])
                                rad_raw = rest_head - row_center
                            rad_raw = rad_raw - r_axis * rad_raw.dot(r_axis)
                            rad_perp = rad_raw - y_arm * rad_raw.dot(y_arm)
                            if rad_perp.length_squared > 1e-7:
                                z_arm = rad_perp.normalized()
                                has_z = True

                        if not has_z:
                            hint_z = rest_q @ Vector((0.0, 0.0, 1.0))
                            perp = hint_z - y_arm * hint_z.dot(y_arm)
                            if perp.length_squared < 1e-6:
                                fb = Vector((0.0, 0.0, 1.0)) if abs(y_arm.z) < 0.8 else Vector((1.0, 0.0, 0.0))
                                perp = fb - y_arm * fb.dot(y_arm)
                            z_arm = perp.normalized()

                        x_arm = y_arm.cross(z_arm).normalized()
                        z_arm = x_arm.cross(y_arm).normalized()
                        q_shape_arm = make_basis_from_cols(x_arm, y_arm, z_arm).to_quaternion().normalized()
                        if orient_mode == "RADIAL":
                            radial_frame_arm = q_shape_arm.copy()

                    if off_deg.length_squared > 1e-6:
                        off_eul = Euler(
                            (math.radians(off_deg.x), math.radians(off_deg.y), math.radians(off_deg.z)), "XYZ"
                        )
                        q_shape_arm = (q_shape_arm @ off_eul.to_quaternion()).normalized()

                    shape_loc_q_bl = (rest_q.inverted() @ q_shape_arm).normalized()

                rest_rel_m = (
                    bone.parent.matrix_local.inverted() @ bone.matrix_local
                    if bone.parent is not None
                    else bone.matrix_local.copy()
                )
                pbone_parent_name = bone.parent.name if bone.parent is not None else ""

                fit_mode = getattr(ch, "capsule_fit_mode", "SPAN_BONE")
                if fit_mode == "FIT_INSIDE":
                    cap_hl = max(0.0, seg_len * 0.5 - radius)
                elif fit_mode == "FIXED_LENGTH":
                    cap_hl = max(0.0, float(getattr(ch, "capsule_length", 0.06)) * 0.5)
                else:
                    cap_scale = clamp(float(getattr(ch, "capsule_length_scale", 0.30)), 0.05, 1.20)
                    cap_hl = max(0.002, seg_len * 0.5 * cap_scale) if seg_len > 1e-4 else 0.0

                desc = self.solver.default_body_desc()
                w_pos = world_com.translation
                w_quat = (arm_rot @ rest_q).normalized()
                desc.pos[:] = (float(w_pos.x), float(w_pos.y), float(w_pos.z))
                desc.quat[:] = bl_quat_to_xpbd(w_quat)
                desc.mode = int(mode)
                desc.shape_type = int(shape)
                desc.mass = float(mass)
                desc.radius = float(radius)
                desc.half_length = float(cap_hl)
                desc.shape_axis[:] = (float(axis_local.x), float(axis_local.y), float(axis_local.z))
                desc.box_half_extents[:] = (float(box_he.x), float(box_he.y), float(box_he.z))
                desc.corner_radius = float(clamped_cr)
                desc.shape_local_quat[:] = bl_quat_to_xpbd(shape_loc_q_bl)
                desc.linear_drag = float(ch.linear_drag)
                desc.angular_drag = float(ch.angular_drag)
                desc.gravity_scale = float(ch.gravity_scale)
                desc.wind_scale = float(ch.wind_scale)
                desc.friction = float(ch.friction)
                desc.restitution = float(ch.restitution)
                desc.collision_layer = int(c_layer)
                desc.collision_mask = int(c_mask)
                desc.self_collision = 1 if ch.enable_self_collision else 0

                mb = MappedBody(
                    body_idx=len(pending),
                    bone_name=bname,
                    parent_bone_name=pbone_parent_name,
                    mode=mode,
                    shape_type=shape,
                    writeback_mode=ch.writeback_mode,
                    local_com_offset=local_com,
                    shape_axis_local=axis_local,
                    shape_local_quat_bl=shape_loc_q_bl,
                    radius=radius,
                    half_length=float(cap_hl),
                    box_half_extents=box_he,
                    corner_radius=clamped_cr,
                    mass=mass,
                    group_name=(ch.group_name or ch.chain_name or "Misc").strip() or "Misc",
                    chain_idx=ch_idx,
                    rest_local_matrix=rest_mat.copy(),
                    rest_rel_matrix=rest_rel_m,
                )

                seen_bones[bname] = len(pending)
                pending.append(
                    {
                        "map": mb,
                        "desc": desc,
                        "rest_com_arm": rest_com_arm,
                        "chain": ch,
                        "override": ov,
                        "bone_axis_local": axis_local,
                        "depth_t": depth_t,
                        "strand_idx": strand_idx,
                        "pin_head": pin_head,
                        "virtual_anchor_key": "",
                        "radial_frame_arm": radial_frame_arm,
                    }
                )

        if not pending:
            self.cached_bone_count = len(bones)
            return

        # Pass 1.5: Synthesize invisible kinematic head-anchor bodies for inclusive chain roots
        # Multiple chains sharing the same Blender parent bone share ONE virtual parent anchor so
        # C++ 2-hop topology self-collision exclusions match sibling root geometry.
        created_virtual_anchors: Set[str] = set()
        for item in list(pending):
            if not item.get("pin_head", False):
                continue
            mb = item["map"]
            if mb.parent_bone_name in seen_bones:
                continue

            if mb.parent_bone_name and mb.parent_bone_name in bones:
                anc_key = f"__xpbd_parent__:{mb.parent_bone_name}"
                anc_parent_bname = mb.parent_bone_name
                anc_for_bname = mb.parent_bone_name
                anc_bone = bones[mb.parent_bone_name]
            else:
                anc_key = f"__xpbd_anchor__:{mb.bone_name}"
                anc_parent_bname = ""
                anc_for_bname = mb.bone_name
                anc_bone = bones[mb.bone_name]

            item["virtual_anchor_key"] = anc_key
            if anc_key in created_virtual_anchors:
                continue
            created_virtual_anchors.add(anc_key)

            anc_rest_mat = anc_bone.matrix_local.copy()
            anc_q = anc_rest_mat.to_quaternion().normalized()
            anc_world = arm_xform @ anc_rest_mat
            anc_wpos = anc_world.translation
            anc_wq = (arm_rot @ anc_q).normalized()

            anc_desc = self.solver.default_body_desc()
            anc_desc.pos[:] = (float(anc_wpos.x), float(anc_wpos.y), float(anc_wpos.z))
            anc_desc.quat[:] = bl_quat_to_xpbd(anc_wq)
            anc_desc.mode = int(BodyMode.KINEMATIC)
            anc_desc.shape_type = int(BodyShapeType.SPHERE)
            anc_desc.mass = 1.0
            anc_desc.radius = 0.001
            anc_desc.half_length = 0.0
            anc_desc.collision_layer = 0
            anc_desc.collision_mask = 0
            anc_desc.self_collision = 0

            anc_mb = MappedBody(
                body_idx=len(pending),
                bone_name=anc_key,
                parent_bone_name=anc_parent_bname,
                mode=BodyMode.KINEMATIC,
                shape_type=BodyShapeType.SPHERE,
                radius=0.001,
                half_length=0.0,
                mass=1.0,
                group_name="",
                chain_idx=-1,
                rest_local_matrix=anc_rest_mat,
                rest_rel_matrix=Matrix.Identity(4),
                is_virtual_anchor=True,
                anchor_for_bone=anc_for_bname,
            )
            pending.append(
                {
                    "map": anc_mb,
                    "desc": anc_desc,
                    "rest_com_arm": anc_rest_mat,
                    "chain": item["chain"],
                    "override": None,
                    "bone_axis_local": item["bone_axis_local"],
                    "depth_t": 0.0,
                    "strand_idx": item["strand_idx"],
                    "pin_head": False,
                    "virtual_anchor_key": "",
                    "radial_frame_arm": None,
                }
            )

        # Topological parent-before-child ordering (hierarchy depth)
        depth_list = []
        for idx, item in enumerate(pending):
            mb = item["map"]
            target_bname = mb.anchor_for_bone if mb.is_virtual_anchor else mb.bone_name
            depth = 0.0
            cur = bones[target_bname]
            while cur.parent is not None:
                cur = cur.parent
                depth += 1.0
            if mb.is_virtual_anchor:
                depth -= 0.5
            depth_list.append((depth, idx))
        depth_list.sort(key=lambda x: x[0])

        sorted_pending = []
        anchor_key_to_body: Dict[str, int] = {}
        for new_i, (_, old_i) in enumerate(depth_list):
            item = pending[old_i]
            mb = item["map"]
            mb.body_idx = new_i
            if mb.is_virtual_anchor:
                anchor_key_to_body[mb.bone_name] = new_i
            else:
                self.bone_to_body[mb.bone_name] = new_i
            sorted_pending.append(item)
        pending = sorted_pending

        n_bodies = len(pending)
        self.solver.allocate_bodies(n_bodies)
        self.mapped_bodies = [item["map"] for item in pending]
        for i, item in enumerate(pending):
            self.solver.set_body(i, item["desc"])

        if self.solver.has_aero_api and n_bodies > 0:
            aero_idx = np.arange(n_bodies, dtype=np.int32)
            aero_drag = np.zeros(n_bodies, dtype=np.float32)
            aero_lift = np.zeros(n_bodies, dtype=np.float32)
            wind_phase = np.zeros(n_bodies, dtype=np.float32)
            for i, item in enumerate(pending):
                mb = item["map"]
                ch = item["chain"]
                if mb.mode == BodyMode.KINEMATIC:
                    continue
                dt_n = float(item["depth_t"])
                aero_drag[i] = max(0.0, float(ch.aero_drag)) * (0.70 + 0.60 * dt_n)
                aero_lift[i] = max(0.0, float(ch.aero_lift)) * (0.60 + 0.60 * dt_n)
                s_idx = int(item.get("strand_idx", 0))
                wind_phase[i] = ((s_idx * 1.61803398875) % 1.0) * 6.2831853 * float(ch.wind_phase_spread)
            self.solver.set_bodies_aero_bulk(aero_idx, aero_drag, aero_lift, wind_phase, count=n_bodies)

        # Pass 2: Positional Joints, Angular Limits, and Pose Drives
        self._kin_indices_list.clear()
        self._drive_indices_list.clear()
        self._drive_body_indices_list.clear()
        self._drive_parent_indices_list.clear()
        self._has_world_pose_drive = False
        dummy_idx = n_bodies  # C++ RigidBodySoA::dummy_idx == active_count

        # Pre-Pass 2: Resolve parent_body_idx and nearest kinematic ancestor for all bodies
        for i, item in enumerate(pending):
            mb = self.mapped_bodies[i]
            if mb.mode == BodyMode.KINEMATIC:
                mb.root_kin_body_idx = i
                continue
            if mb.parent_bone_name in self.bone_to_body:
                mb.parent_body_idx = self.bone_to_body[mb.parent_bone_name]
            elif item.get("virtual_anchor_key") in anchor_key_to_body:
                mb.parent_body_idx = anchor_key_to_body[item["virtual_anchor_key"]]

        for mb in self.mapped_bodies:
            if mb.mode == BodyMode.KINEMATIC:
                mb.root_kin_body_idx = mb.body_idx
                continue
            cur = mb.parent_body_idx
            guard = 0
            while 0 <= cur < n_bodies and guard < 256:
                if self.mapped_bodies[cur].mode == BodyMode.KINEMATIC:
                    mb.root_kin_body_idx = cur
                    break
                cur = self.mapped_bodies[cur].parent_body_idx
                guard += 1

        for i, item in enumerate(pending):
            mb = self.mapped_bodies[i]
            ch = item["chain"]
            ov = item["override"]

            if mb.mode == BodyMode.KINEMATIC:
                self._kin_indices_list.append(i)
                continue

            stiff = max(0.0, float(ch.pose_stiffness))
            if ch.pose_stiffness_curve.enabled:
                stiff_mul = clamp(
                    evaluate_group_curve(
                        arm_obj,
                        mb.group_name,
                        "pose_stiffness_curve",
                        item["depth_t"],
                        fallback_curve4=ch.pose_stiffness_curve,
                        default=1.0,
                    ),
                    0.0,
                    1.0,
                )
                stiff = max(0.0, stiff * stiff_mul)
            if ov is not None and ov.override_drive:
                stiff = max(0.0, float(ov.pose_stiffness))
            drive_comp = pose_stiffness_to_compliance(stiff)
            root_drive_comp = pose_stiffness_to_root_compliance(stiff)
            root_overdrive = pose_stiffness_overdrive_factor(stiff)

            if mb.parent_body_idx >= 0:
                parent_item = pending[mb.parent_body_idx]
                parent_com_inv = parent_item["rest_com_arm"].inverted()
                child_com_inv = item["rest_com_arm"].inverted()
                joint_pivot_arm = bones[mb.bone_name].head_local

                anchor_a = parent_com_inv @ joint_pivot_arm
                anchor_b = child_com_inv @ joint_pivot_arm
                pos_comp = 0.0 if mb.writeback_mode == "ROTATION_ONLY" else float(ch.positional_compliance)
                self.solver.add_positional_joint(
                    mb.parent_body_idx,
                    mb.body_idx,
                    local_anchor_a=(anchor_a.x, anchor_a.y, anchor_a.z),
                    local_anchor_b=(anchor_b.x, anchor_b.y, anchor_b.z),
                    compliance=pos_comp,
                    damping=float(ch.joint_damping),
                )

                jtype = joint_map.get(ch.joint_type, JointType.SWING_TWIST)
                sw_x = float(ch.swing_limit_deg_x)
                sw_z = float(ch.swing_limit_deg_z)
                tw_min = float(ch.twist_min_deg)
                tw_max = float(ch.twist_max_deg)
                h_axis = Vector(ch.hinge_axis)
                h_min = float(ch.hinge_min_deg)
                h_max = float(ch.hinge_max_deg)

                if ov is not None and ov.override_limits:
                    jtype = joint_map.get(ov.joint_type, jtype)
                    sw_x = float(ov.swing_limit_deg_x)
                    sw_z = float(ov.swing_limit_deg_z)
                    tw_min = float(ov.twist_min_deg)
                    tw_max = float(ov.twist_max_deg)
                    h_axis = Vector(ov.hinge_axis)
                    h_min = float(ov.hinge_min_deg)
                    h_max = float(ov.hinge_max_deg)

                if jtype != JointType.FREE:
                    qa_rest = parent_item["rest_com_arm"].to_quaternion().normalized()
                    qb_rest = item["rest_com_arm"].to_quaternion().normalized()
                    bone_dir_arm = qb_rest @ item["bone_axis_local"]

                    if jtype == JointType.HINGE:
                        h_dir_arm = qb_rest @ h_axis
                        q_j_arm = make_hinge_frame(h_dir_arm, bone_dir_arm)
                    elif item.get("radial_frame_arm") is not None:
                        q_j_arm = item["radial_frame_arm"]
                    else:
                        q_j_arm = quat_from_to(Vector((0.0, 1.0, 0.0)), bone_dir_arm)

                    frame_a = (qa_rest.inverted() @ q_j_arm).normalized()
                    frame_b = (qb_rest.inverted() @ q_j_arm).normalized()

                    al = self.solver.default_angular_limit_desc()
                    al.body_a = mb.parent_body_idx
                    al.body_b = mb.body_idx
                    al.joint_type = int(jtype)
                    al.local_frame_a[:] = bl_quat_to_xpbd(frame_a)
                    al.local_frame_b[:] = bl_quat_to_xpbd(frame_b)
                    al.swing_x = math.radians(sw_x)
                    al.swing_z = math.radians(sw_z)
                    al.twist_min = math.radians(tw_min)
                    al.twist_max = math.radians(tw_max)
                    al.hinge_min = math.radians(h_min)
                    al.hinge_max = math.radians(h_max)
                    al.compliance = float(ch.angular_compliance)
                    al.align_compliance = 0.0
                    al.enable_swing = 1 if ch.enable_swing_limit else 0
                    al.enable_twist = 1 if ch.enable_twist_limit else 0
                    self.solver.add_angular_limit(al)

                    self.joint_cones.append(
                        JointConeDebug(
                            parent_body_idx=al.body_a,
                            child_body_idx=al.body_b,
                            joint_type=jtype,
                            local_frame_a_bl=frame_a,
                            local_anchor_a=anchor_a.copy(),
                            swing_x=al.swing_x,
                            swing_z=al.swing_z,
                            hinge_min=al.hinge_min,
                            hinge_max=al.hinge_max,
                            group_name=mb.group_name,
                        )
                    )

                if mb.mode == BodyMode.DRIVEN or stiff > 0.0001:
                    qa_rest = parent_item["rest_com_arm"].to_quaternion().normalized()
                    qb_rest = item["rest_com_arm"].to_quaternion().normalized()
                    rel_q = (qa_rest.inverted() @ qb_rest).normalized()
                    pd_idx = self.solver.add_pose_drive(
                        mb.parent_body_idx,
                        mb.body_idx,
                        target_rel_quat_xyzw=bl_quat_to_xpbd(rel_q),
                        compliance=drive_comp,
                        damping=float(ch.joint_damping),
                    )
                    mb.pose_drive_idx = pd_idx
                    self._drive_indices_list.append(pd_idx)
                    self._drive_body_indices_list.append(mb.body_idx)
                    self._drive_parent_indices_list.append(mb.parent_body_idx)

            elif mb.mode == BodyMode.DRIVEN or stiff > 0.0001:
                # Root dynamic/driven body -> world pose drive via dummy_idx
                w_q = xpbd_quat_to_bl(item["desc"].quat)
                pd_idx = self.solver.add_pose_drive(
                    dummy_idx,
                    mb.body_idx,
                    target_rel_quat_xyzw=bl_quat_to_xpbd(w_q),
                    compliance=drive_comp,
                    damping=float(ch.joint_damping),
                )
                mb.pose_drive_idx = pd_idx
                self._drive_indices_list.append(pd_idx)
                self._drive_body_indices_list.append(mb.body_idx)
                self._drive_parent_indices_list.append(-1)
                self._has_world_pose_drive = True

            # Root-Anchor Overdrive PoseDrive for effective stiffness > 1.0
            if root_drive_comp < 1e8:
                anchor_idx = mb.root_kin_body_idx if (0 <= mb.root_kin_body_idx < n_bodies) else -1
                if anchor_idx != mb.parent_body_idx:
                    if anchor_idx >= 0:
                        qa_root = pending[anchor_idx]["rest_com_arm"].to_quaternion().normalized()
                        qb_rest = item["rest_com_arm"].to_quaternion().normalized()
                        rel_root_q = (qa_root.inverted() @ qb_rest).normalized()
                        solver_anchor = anchor_idx
                    else:
                        rel_root_q = xpbd_quat_to_bl(item["desc"].quat)
                        solver_anchor = dummy_idx
                        self._has_world_pose_drive = True
                    root_damp = float(ch.joint_damping) * root_overdrive
                    rpd_idx = self.solver.add_pose_drive(
                        solver_anchor,
                        mb.body_idx,
                        target_rel_quat_xyzw=bl_quat_to_xpbd(rel_root_q),
                        compliance=root_drive_comp,
                        damping=root_damp,
                    )
                    mb.root_pose_drive_idx = rpd_idx
                    self._drive_indices_list.append(rpd_idx)
                    self._drive_body_indices_list.append(mb.body_idx)
                    self._drive_parent_indices_list.append(anchor_idx)

        # Pass 3: Cross-chain Neighbor Links (with Box side-edge anchors + cloth compression buckling)
        existing_dist_pairs: Set[Tuple[int, int]] = set()
        for nl in sim_pg.neighbor_links:
            if not nl.enabled:
                continue
            ia = self.bone_to_body.get(nl.bone_a, -1)
            ib = self.bone_to_body.get(nl.bone_b, -1)
            if ia < 0 or ib < 0 or ia == ib:
                continue
            anchor_pairs = _compute_neighbor_link_anchor_pairs(pending[ia], pending[ib])
            if not anchor_pairs:
                continue
            comp_c = float(nl.compress_compliance)
            if comp_c >= 0.0:
                softness = max(
                    float(pending[ia]["chain"].cloth_compress_softness),
                    float(pending[ib]["chain"].cloth_compress_softness),
                )
                if softness >= 0.98:
                    comp_c = -1.0
                else:
                    delta_s = softness - 0.5
                    if delta_s >= 0.0:
                        comp_c = max(1e-4, comp_c) * (1.0 + delta_s * 16.0)
                    else:
                        comp_c = comp_c / (1.0 + (-delta_s) * 16.0)
            pk = (ia, ib) if ia < ib else (ib, ia)
            existing_dist_pairs.add(pk)
            for la_body, lb_body, raw_dist, comp_mul in anchor_pairs:
                rest_dist = raw_dist * float(nl.rest_length_scale)
                if rest_dist <= 1e-5:
                    continue
                self.solver.add_distance_constraint(
                    ia,
                    ib,
                    local_anchor_a=(la_body.x, la_body.y, la_body.z),
                    local_anchor_b=(lb_body.x, lb_body.y, lb_body.z),
                    rest_length=rest_dist,
                    stretch_compliance=float(nl.stretch_compliance) * comp_mul,
                    compress_compliance=(comp_c * comp_mul) if comp_c >= 0.0 else -1.0,
                )
                self.neighbor_link_pairs.append((ia, ib))
                self.neighbor_link_descs.append((ia, ib, la_body.copy(), lb_body.copy()))

        # Pass 4: Chain Anti-Stretch Tethers
        for pt in pending_tethers:
            root_bidx = self.bone_to_body.get(pt["root_bone_name"], -1)
            ib = self.bone_to_body.get(pt["target_bone_name"], -1)
            if root_bidx < 0 or ib < 0:
                continue
            p_anc = self.mapped_bodies[root_bidx].parent_body_idx
            ia = p_anc if p_anc >= 0 else root_bidx
            if ia == ib:
                continue
            anchor_a = pending[ia]["rest_com_arm"].inverted() @ pt["root_anchor_arm"]
            self.solver.add_distance_constraint(
                ia,
                ib,
                local_anchor_a=(anchor_a.x, anchor_a.y, anchor_a.z),
                local_anchor_b=(0.0, 0.0, 0.0),
                rest_length=pt["max_dist"],
                stretch_compliance=pt["compliance"],
                compress_compliance=-1.0,
            )

        # Pass 5: Internal Cloth/Hair Structural Constraints (2-hop bend, ring pleat bend, hair clump cohesion)
        groups_by_name: Dict[str, List[Tuple[object, List[int]]]] = {}
        for cg_name, ch, seq in active_chain_seqs:
            b_seq = [self.bone_to_body[bn] for bn in seq if bn in self.bone_to_body]
            if not b_seq:
                continue
            groups_by_name.setdefault(cg_name, []).append((ch, b_seq))

            # 5A. 2-hop vertical elastic chain bending
            vbend = float(ch.bend_stiffness)
            if vbend > 0.001 and len(b_seq) >= 2:
                p_anc = self.mapped_bodies[b_seq[0]].parent_body_idx
                bend_seq = ([p_anc] + b_seq) if p_anc >= 0 else b_seq
                if len(bend_seq) >= 3:
                    b_comp = stiffness_to_compliance(vbend * 0.45)
                    for d in range(len(bend_seq) - 2):
                        ba, bb = bend_seq[d], bend_seq[d + 2]
                        if ba == bb:
                            continue
                        if pending[ba]["map"].mode == BodyMode.KINEMATIC and pending[bb]["map"].mode == BodyMode.KINEMATIC:
                            continue
                        pk = (ba, bb) if ba < bb else (bb, ba)
                        if pk in existing_dist_pairs:
                            continue
                        rdist = (pending[ba]["rest_com_arm"].translation - pending[bb]["rest_com_arm"].translation).length
                        if rdist > 1e-5:
                            self.solver.add_distance_constraint(ba, bb, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), rdist, b_comp, b_comp)
                            existing_dist_pairs.add(pk)
                            self.internal_bend_count += 1

        for cg_name, items in groups_by_name.items():
            if len(items) < 2:
                continue
            rep_ch = items[0][0]
            ring_bend = float(rep_ch.cloth_ring_bend_stiffness)
            cohesion = float(rep_ch.hair_clump_cohesion)
            comp_soft = float(rep_ch.cloth_compress_softness)

            # 5B. 2-hop circumferential ring pleat bending (for Skirts/Capes >= 4 strands)
            if ring_bend > 0.001 and len(items) >= 4:
                ring_items = []
                centroid = Vector((0.0, 0.0, 0.0))
                dir_sum = Vector((0.0, 0.0, 0.0))
                for _c, b_seq in items:
                    if len(b_seq) >= 1:
                        p_a = pending[b_seq[0]]["rest_com_arm"].translation
                        if len(b_seq) >= 2:
                            p_t = pending[b_seq[-1]]["rest_com_arm"].translation
                        else:
                            q_t = pending[b_seq[0]]["rest_com_arm"].to_quaternion()
                            p_t = p_a + (q_t @ pending[b_seq[0]]["bone_axis_local"]) * 0.1
                        centroid += p_a
                        dir_sum += p_t - p_a
                        ring_items.append({"b_seq": b_seq, "anchor": p_a, "angle": 0.0})
                if len(ring_items) >= 4:
                    centroid /= float(len(ring_items))
                    up_ax = dir_sum.normalized() if dir_sum.length_squared > 1e-8 else Vector((0.0, 0.0, -1.0))
                    ref = Vector((1.0, 0.0, 0.0)) if abs(up_ax.x) < 0.8 else Vector((0.0, 1.0, 0.0))
                    e1 = (ref - up_ax * ref.dot(up_ax)).normalized()
                    e2 = up_ax.cross(e1).normalized()
                    for it in ring_items:
                        off = it["anchor"] - centroid
                        it["angle"] = math.atan2(off.dot(e2), off.dot(e1))
                    ring_items.sort(key=lambda x: x["angle"])

                    s_comp = stiffness_to_compliance(ring_bend * 0.35)
                    c_comp = -1.0 if comp_soft >= 0.98 else s_comp
                    rn = len(ring_items)
                    for idx_r in range(rn):
                        seq_a = ring_items[idx_r]["b_seq"]
                        seq_b = ring_items[(idx_r + 2) % rn]["b_seq"]
                        for d in range(0, min(len(seq_a), len(seq_b))):
                            ba, bb = seq_a[d], seq_b[d]
                            if ba == bb:
                                continue
                            pk = (ba, bb) if ba < bb else (bb, ba)
                            if pk in existing_dist_pairs:
                                continue
                            rdist = (pending[ba]["rest_com_arm"].translation - pending[bb]["rest_com_arm"].translation).length
                            if rdist > 1e-5:
                                self.solver.add_distance_constraint(ba, bb, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), rdist, s_comp, c_comp)
                                existing_dist_pairs.add(pk)
                                self.internal_bend_count += 1

            # 5C. Soft hair clump cohesion (unilateral tension-only nearest-neighbor lock cohesion)
            elif cohesion > 0.001:
                anchors = [(i_s, pending[b_seq[0]]["rest_com_arm"].translation) for i_s, (_c, b_seq) in enumerate(items) if len(b_seq) >= 1]
                if len(anchors) >= 2:
                    s_comp = stiffness_to_compliance(cohesion * 0.25)
                    for a_i in range(len(anchors)):
                        idx_a, pos_a = anchors[a_i]
                        dists = [((pos_a - pos_b).length, idx_b) for b_i, (idx_b, pos_b) in enumerate(anchors) if b_i != a_i]
                        dists.sort(key=lambda x: x[0])
                        if not dists:
                            continue
                        max_d = max(0.18, dists[0][0] * 2.5)
                        seq_a = items[idx_a][1]
                        linked_k = 0
                        for dist_val, idx_b in dists:
                            if linked_k >= 2 or dist_val > max_d:
                                break
                            linked_k += 1
                            seq_b = items[idx_b][1]
                            for d in range(0, min(len(seq_a), len(seq_b))):
                                ba, bb = seq_a[d], seq_b[d]
                                if ba == bb:
                                    continue
                                pk = (ba, bb) if ba < bb else (bb, ba)
                                if pk in existing_dist_pairs:
                                    continue
                                rdist = (pending[ba]["rest_com_arm"].translation - pending[bb]["rest_com_arm"].translation).length
                                if rdist > 1e-5:
                                    self.solver.add_distance_constraint(ba, bb, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), rdist, s_comp, -1.0)
                                    existing_dist_pairs.add(pk)
                                    self.internal_cohesion_count += 1

        self.solver.compile_topology(exclude_initial_overlaps=True)
        self.cached_bone_count = len(bones)

        # Allocate reusable NumPy bulk buffers
        n_kin = len(self._kin_indices_list)
        self._kin_idx_buf = np.array(self._kin_indices_list, dtype=np.int32)
        self._kin_pos_buf = np.zeros((n_kin, 3), dtype=np.float32)
        self._kin_quat_buf = np.zeros((n_kin, 4), dtype=np.float32)

        n_drv = len(self._drive_indices_list)
        self._drive_idx_buf = np.array(self._drive_indices_list, dtype=np.int32)
        self._drive_quat_buf = np.zeros((n_drv, 4), dtype=np.float32)

        self._out_pos_buf = np.zeros((n_bodies, 3), dtype=np.float32)
        self._out_quat_buf = np.zeros((n_bodies, 4), dtype=np.float32)
        self._prev_bulk_pos_buf = np.zeros((n_bodies, 3), dtype=np.float32)
        self._has_prev_bulk_pos = False

        # Preserve dynamic pose & velocity across live rebuilds (Anti-Pop)
        if preserve_state and prev_states:
            for mb in self.mapped_bodies:
                if mb.mode == BodyMode.KINEMATIC:
                    continue
                st = prev_states.get(mb.bone_name)
                if st is None:
                    continue
                pos_w, quat_w, vel_est, prev_mode = st
                self.solver.snap_body_pose(mb.body_idx, tuple(pos_w), bl_quat_to_xpbd(quat_w))
                if prev_mode != BodyMode.KINEMATIC and vel_est.length_squared > 1e-8:
                    imp = vel_est * mb.mass
                    self.solver.apply_impulse(mb.body_idx, (imp.x, imp.y, imp.z), (0.0, 0.0, 0.0))

        if preserve_state and saved_grab_bone and saved_grab_bone in self.bone_to_body:
            g_bidx = self.bone_to_body[saved_grab_bone]
            if self.mapped_bodies[g_bidx].mode != BodyMode.KINEMATIC:
                self.solver.set_grab(
                    g_bidx,
                    tuple(saved_grab_anchor),
                    tuple(saved_grab_target),
                    0.0008,
                    12.0,
                )

        self._rebuild_fast_caches(arm_obj)
        self.sim_generation += 1
        self.last_stats = self.solver.get_stats()

    def _get_effective_arm_world_matrix(self, arm_obj) -> Matrix:
        """Compute object world matrix directly when unconstrained to avoid view_layer.update stalls."""
        if (
            arm_obj.parent is None
            and not arm_obj.constraints
            and arm_obj.delta_location.length_squared == 0.0
            and (arm_obj.delta_scale - Vector((1.0, 1.0, 1.0))).length_squared == 0.0
            and abs(arm_obj.delta_rotation_euler.x) == 0.0
            and abs(arm_obj.delta_rotation_euler.y) == 0.0
            and abs(arm_obj.delta_rotation_euler.z) == 0.0
        ):
            rmode = arm_obj.rotation_mode
            if rmode == "QUATERNION":
                rq = arm_obj.rotation_quaternion
            elif rmode == "AXIS_ANGLE":
                aa = arm_obj.rotation_axis_angle
                rq = Quaternion(Vector((aa[1], aa[2], aa[3])), aa[0])
            else:
                rq = arm_obj.rotation_euler.to_quaternion()
            return Matrix.LocRotScale(arm_obj.location, rq, arm_obj.scale)
        return arm_obj.matrix_world.copy()

    def _rebuild_fast_caches(self, arm_obj) -> None:
        """Pre-build FK rest transforms, collider ctypes buffer, and C++ bulk writeback metadata."""
        pose_bones = arm_obj.pose.bones
        self.has_pose_constraints = any(
            (len(pb.constraints) > 0 or not pb.bone.use_inherit_rotation or pb.bone.inherit_scale != "FULL")
            for pb in pose_bones
        )

        self._fk_rest_mats = {}
        for pb in pose_bones:
            if pb.parent is not None:
                rr = pb.parent.bone.matrix_local.inverted() @ pb.bone.matrix_local
                self._fk_rest_mats[pb.name] = (pb.parent.name, rr)
            else:
                self._fk_rest_mats[pb.name] = ("", pb.bone.matrix_local.copy())

        self._kin_pb_names = [
            self.mapped_bodies[i].bone_name
            for i in self._kin_indices_list
            if not self.mapped_bodies[i].is_virtual_anchor
        ]
        self._drive_targets_synced = False
        self._last_kin_q_sig = None

        n_cols_need = max(32, len(arm_obj.xpbd_bone_physics.colliders))
        if self._collider_ctypes_buf is None or self._col_ctypes_cap < n_cols_need:
            self._col_ctypes_cap = n_cols_need
            self._collider_ctypes_buf = (XpbdColliderData * n_cols_need)()

        n_bodies = len(self.mapped_bodies)
        self._wb_ext_indices = []
        self._wb_dyn_indices = []
        self._wb_dyn_bone_names = []
        if n_bodies <= 0:
            self._wb_metas = None
            self._wb_dyn_idx_arr = np.zeros((0,), dtype=np.int32)
            return

        metas = (XpbdWritebackBoneMeta * n_bodies)()
        self._wb_ext_parent_np = np.zeros((n_bodies, 16), dtype=np.float32)
        self._wb_has_ext_parent_np = np.zeros((n_bodies,), dtype=np.int32)
        self._wb_override_basis_np = np.zeros((n_bodies, 16), dtype=np.float32)
        self._wb_has_override_np = np.zeros((n_bodies,), dtype=np.int32)
        self._wb_out_np = np.zeros((n_bodies, 4, 4), dtype=np.float32)

        ident = Matrix.Identity(4)
        for idx, mb in enumerate(self.mapped_bodies):
            meta = metas[idx]
            meta.body_idx = int(mb.body_idx)
            pb = pose_bones.get(mb.bone_name)
            if mb.is_virtual_anchor:
                meta.is_kinematic = 1
                meta.parent_meta_idx = -1
                meta.full_transform = 0
                self._wb_has_ext_parent_np[idx] = 0
                rr = ident
            elif mb.mode == BodyMode.KINEMATIC:
                meta.is_kinematic = 1
                meta.parent_meta_idx = -1
                meta.full_transform = 0
                self._wb_has_ext_parent_np[idx] = 1
                self._wb_ext_indices.append((idx, mb.bone_name, True))
                rr = ident
            else:
                meta.is_kinematic = 0
                meta.full_transform = 1 if mb.writeback_mode == "FULL_TRANSFORM" else 0
                if pb is not None and pb.parent is not None:
                    p_meta = self.bone_to_body.get(pb.parent.name, -1)
                    if 0 <= p_meta < idx:
                        meta.parent_meta_idx = int(p_meta)
                        self._wb_has_ext_parent_np[idx] = 0
                    else:
                        meta.parent_meta_idx = -1
                        self._wb_has_ext_parent_np[idx] = 1
                        self._wb_ext_indices.append((idx, pb.parent.name, False))
                    rr = mb.rest_rel_matrix
                else:
                    meta.parent_meta_idx = -1
                    self._wb_has_ext_parent_np[idx] = 0
                    rr = mb.rest_local_matrix
                if pb is not None:
                    self._wb_dyn_indices.append(idx)
                    self._wb_dyn_bone_names.append(mb.bone_name)

            _pack_mat4_row(meta.rest_rel_mat, rr)
            ref_b = self.base_basis.get(mb.bone_name, ident)
            _pack_mat4_row(meta.ref_basis_mat, ref_b)
            meta.local_com_offset[:] = (
                float(mb.local_com_offset.x),
                float(mb.local_com_offset.y),
                float(mb.local_com_offset.z),
            )

        self._wb_metas = metas
        self._wb_dyn_idx_arr = np.array(self._wb_dyn_indices, dtype=np.int32)

    def _compute_fk_arm_matrix(self, pose_bones, bone_name: str, fk_cache: Dict[str, Matrix]) -> Matrix:
        cached = fk_cache.get(bone_name)
        if cached is not None:
            return cached
        pb = pose_bones.get(bone_name)
        if pb is None:
            m = Matrix.Identity(4)
            fk_cache[bone_name] = m
            return m
        entry = self._fk_rest_mats.get(bone_name)
        if entry is not None:
            p_name, rest_rel = entry
        else:
            p_name = pb.parent.name if pb.parent is not None else ""
            rest_rel = (
                (pb.parent.bone.matrix_local.inverted() @ pb.bone.matrix_local)
                if pb.parent is not None
                else pb.bone.matrix_local.copy()
            )
            self._fk_rest_mats[bone_name] = (p_name, rest_rel)

        b_idx = self.bone_to_body.get(bone_name, -1)
        is_dyn_mapped = (0 <= b_idx < len(self.mapped_bodies)) and (
            self.mapped_bodies[b_idx].mode != BodyMode.KINEMATIC
        )
        if is_dyn_mapped:
            basis_m = self.anim_basis.get(bone_name) if bone_name in self.animated_bones else self.base_basis.get(bone_name)
            if basis_m is None:
                basis_m = pb.matrix_basis
        else:
            basis_m = pb.matrix_basis
        if p_name:
            p_mat = self._compute_fk_arm_matrix(pose_bones, p_name, fk_cache)
            m = p_mat @ rest_rel @ basis_m
        else:
            m = rest_rel @ basis_m
        fk_cache[bone_name] = m
        return m

    def _get_bone_arm_mat(
        self,
        pose_bones,
        bone_name: str,
        fk_cache: Dict[str, Matrix],
        refresh_kin_fk: bool,
    ) -> Optional[Matrix]:
        if refresh_kin_fk and not self.has_pose_constraints:
            return self._compute_fk_arm_matrix(pose_bones, bone_name, fk_cache)
        pb = pose_bones.get(bone_name)
        return pb.matrix if pb is not None else None

    def _get_virtual_anchor_arm_mat(
        self,
        pose_bones,
        mb: MappedBody,
        fk_cache: Dict[str, Matrix],
        refresh_kin_fk: bool,
    ) -> Matrix:
        if mb.parent_bone_name:
            p_mat = self._get_bone_arm_mat(pose_bones, mb.parent_bone_name, fk_cache, refresh_kin_fk)
            if p_mat is not None:
                return p_mat
        return mb.rest_local_matrix.copy()

    def restore_base_poses(self, arm_obj) -> None:
        """Restore non-physics snapshot poses onto dynamic/driven pose bones."""
        if arm_obj is None or arm_obj.type != "ARMATURE":
            return
        pose_bones = arm_obj.pose.bones
        for bname, mat_b in self.base_basis.items():
            pb = pose_bones.get(bname)
            if pb is not None:
                pb.matrix_basis = mat_b.copy()
        if hasattr(arm_obj, "xpbd_bone_physics") and arm_obj.xpbd_bone_physics.cloth_meshes:
            for c_cfg in arm_obj.xpbd_bone_physics.cloth_meshes:
                m_obj = getattr(c_cfg, "mesh_object", None)
                if m_obj is not None:
                    cs = self.cloth_sessions.get(int(m_obj.session_uid))
                    if cs is not None:
                        cs.restore_base_pose(c_cfg)
        arm_obj.update_tag()

    def reset_to_rest(self, arm_obj) -> None:
        """Reset all simulated bones to base pose and snap physics bodies to current armature pose."""
        if self.solver is None or arm_obj is None:
            return
        self.flush_async()
        self.solver.clear_grab()
        self.fast_lock_hold_timer = 0.0
        self.fast_lock_blend = 0.0
        self.fast_motion_step_locked = False
        self.pending_small_delta = 0.0
        self.collider_prev_pos.clear()
        self.anim_basis.clear()
        self._drive_targets_synced = False
        self._last_kin_q_sig = None

        self.restore_base_poses(arm_obj)
        self.ensure_built(arm_obj, preserve_state=False)
        if not self.mapped_bodies:
            self.reset_cloth_meshes(arm_obj)
            return

        arm_xform = self._get_effective_arm_world_matrix(arm_obj)
        arm_rot = arm_xform.to_quaternion().normalized()
        self.prev_arm_xform = arm_xform
        self.has_prev_arm_xform = True
        self._last_teleported = False
        self._last_delta_arm_pos = Vector((0.0, 0.0, 0.0))

        pose_bones = arm_obj.pose.bones
        anim_arm_mats = self._compute_pre_physics_arm_matrices(arm_obj, frame_changed=True)
        for mb in self.mapped_bodies:
            m_arm = anim_arm_mats[mb.bone_name]
            q_arm = m_arm.to_quaternion().normalized()
            com_arm = m_arm.translation + (q_arm @ mb.local_com_offset)
            com_w = arm_xform @ com_arm
            q_w = (arm_rot @ q_arm).normalized()
            self.solver.snap_body_pose(mb.body_idx, tuple(com_w), bl_quat_to_xpbd(q_w))
            mb.prev_target_pos = com_w.copy()
            mb.prev_target_quat = q_w.copy()
            mb.has_prev_target = True
            mb.prev_sim_pos = com_w.copy()
            mb.has_prev_sim = True
        self._has_prev_bulk_pos = False
        self.sim_generation += 1
        self.last_stats = self.solver.get_stats()
        self.reset_cloth_meshes(arm_obj)

    def _compute_pre_physics_arm_matrices(self, arm_obj, frame_changed: bool) -> Dict[str, Matrix]:
        """Compute Armature-space pre-physics transforms without PoseDrive feedback drift."""
        pose_bones = arm_obj.pose.bones
        result: Dict[str, Matrix] = {}

        # Refresh animated bone set if Action changed (locked during baking to avoid reading newly inserted keys)
        if frame_changed and not self.lock_animated_bones_cache:
            self.animated_bones = get_animated_pose_bone_names(arm_obj)

        for mb in self.mapped_bodies:
            bname = mb.bone_name
            if mb.is_virtual_anchor:
                if mb.parent_bone_name and mb.parent_bone_name in pose_bones:
                    p_mat = result.get(mb.parent_bone_name)
                    if p_mat is None:
                        p_mat = pose_bones[mb.parent_bone_name].matrix.copy()
                    result[bname] = p_mat
                else:
                    result[bname] = mb.rest_local_matrix.copy()
                continue

            pb = pose_bones.get(bname)
            if pb is None:
                result[bname] = mb.rest_local_matrix.copy()
                continue

            if mb.mode == BodyMode.KINEMATIC:
                # Kinematic bones are never overwritten by physics; pbone.matrix is always authoritative
                result[bname] = pb.matrix.copy()
                continue

            # Dynamic / Driven bone: prevent reading back our own previous physics write-back!
            if bname in self.animated_bones:
                if frame_changed or bname not in self.anim_basis:
                    self.anim_basis[bname] = pb.matrix_basis.copy()
                basis_m = self.anim_basis[bname]
            else:
                if bname not in self.base_basis:
                    self.base_basis[bname] = pb.matrix_basis.copy()
                basis_m = self.base_basis[bname]

            if pb.parent is not None:
                p_name = pb.parent.name
                p_mat = result.get(p_name)
                if p_mat is None:
                    p_mat = pb.parent.matrix.copy()
                result[bname] = p_mat @ mb.rest_rel_matrix @ basis_m
            else:
                result[bname] = mb.rest_local_matrix @ basis_m

        return result

    def compute_collider_world_transform(
        self,
        arm_obj,
        col_pg,
        arm_xform: Optional[Matrix] = None,
        fk_cache: Optional[Dict[str, Matrix]] = None,
        refresh_kin_fk: bool = False,
    ) -> Optional[Matrix]:
        off_mat = Matrix.LocRotScale(
            Vector(col_pg.offset_location),
            Euler(col_pg.offset_rotation_euler, "XYZ").to_quaternion(),
            Vector((1.0, 1.0, 1.0)),
        )
        mode = col_pg.attach_mode
        if mode == "WORLD":
            return off_mat
        if mode == "OBJECT":
            obj = col_pg.target_object
            if obj is None:
                return None
            return obj.matrix_world @ off_mat
        if arm_xform is None:
            arm_xform = self._get_effective_arm_world_matrix(arm_obj)
        # BONE mode
        if col_pg.bone_name and col_pg.bone_name in arm_obj.pose.bones:
            if refresh_kin_fk and not self.has_pose_constraints:
                cache = fk_cache if fk_cache is not None else {}
                bmat = self._compute_fk_arm_matrix(arm_obj.pose.bones, col_pg.bone_name, cache)
            else:
                bmat = arm_obj.pose.bones[col_pg.bone_name].matrix
            return arm_xform @ bmat @ off_mat
        return arm_xform @ off_mat

    def _populate_colliders(
        self,
        arm_obj,
        sim_pg,
        safe_dt: float,
        dt: float,
        reset_col_vel: bool,
        arm_xform: Matrix,
        fk_cache: Dict[str, Matrix],
        refresh_kin_fk: bool,
    ) -> None:
        """Populate reusable ctypes ColliderData buffer in-place and upload to C++."""
        n_total = len(sim_pg.colliders)
        if n_total > self._col_ctypes_cap:
            new_cap = max(n_total, self._col_ctypes_cap * 2 if self._col_ctypes_cap > 0 else 32)
            self._col_ctypes_cap = new_cap
            self._collider_ctypes_buf = (XpbdColliderData * new_cap)()

        out_idx = 0
        for c_idx, col_pg in enumerate(sim_pg.colliders):
            if not col_pg.enabled:
                self.collider_prev_pos.pop(c_idx, None)
                continue
            xf = self.compute_collider_world_transform(
                arm_obj, col_pg, arm_xform=arm_xform, fk_cache=fk_cache, refresh_kin_fk=refresh_kin_fk
            )
            if xf is None:
                continue

            cd = self._collider_ctypes_buf[out_idx]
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

            prev_p = self.collider_prev_pos.get(c_idx)
            if reset_col_vel or prev_p is None or dt <= 1e-6:
                cd.vel[:] = (0.0, 0.0, 0.0)
            else:
                v = (pos_w - prev_p) / safe_dt
                vlen = v.length
                if vlen > 40.0:
                    v = Vector((0.0, 0.0, 0.0))
                elif vlen > 15.0:
                    v = v * (15.0 / vlen)
                cd.vel[:] = (float(v.x), float(v.y), float(v.z))
            self.collider_prev_pos[c_idx] = pos_w.copy()
            out_idx += 1

        self._last_collider_count = out_idx
        self.solver.set_colliders_array(self._collider_ctypes_buf, out_idx)

    def sync_in(
        self,
        arm_obj,
        dt: float,
        reset_vel: bool = False,
        frame_changed: bool = False,
        refresh_kin_fk: bool = False,
    ) -> None:
        if self.solver is None or not self.mapped_bodies:
            return
        sim_pg = arm_obj.xpbd_bone_physics
        arm_xform = self._get_effective_arm_world_matrix(arm_obj)
        arm_q = arm_xform.to_quaternion().normalized()
        safe_dt = max(float(dt), 1.0 / 240.0)
        pose_bones = arm_obj.pose.bones

        if frame_changed and not self.lock_animated_bones_cache:
            self.animated_bones = get_animated_pose_bone_names(arm_obj)
            for bname in self.animated_bones:
                pb = pose_bones.get(bname)
                if pb is not None:
                    self.anim_basis[bname] = pb.matrix_basis.copy()

        # 1. Detect teleport & measure skeleton/kinematic speed
        teleported = False
        peak_lin_speed = 0.0
        peak_ang_speed_deg = 0.0
        delta_arm_pos = Vector((0.0, 0.0, 0.0))
        prev_arm_q = arm_q
        if self.has_prev_arm_xform:
            delta_arm_pos = arm_xform.translation - self.prev_arm_xform.translation
            prev_arm_q = self.prev_arm_xform.to_quaternion().normalized()
            ang_deg = math.degrees(_quat_angle_rad(arm_q, prev_arm_q))
            if (
                (sim_pg.teleport_distance_threshold > 0.0 and delta_arm_pos.length > sim_pg.teleport_distance_threshold)
                or (sim_pg.teleport_angle_threshold_deg > 0.0 and ang_deg > sim_pg.teleport_angle_threshold_deg)
            ):
                teleported = True
            else:
                peak_lin_speed = delta_arm_pos.length / safe_dt
                peak_ang_speed_deg = ang_deg / safe_dt

        fk_cache: Dict[str, Matrix] = {}
        n_bodies = len(self.mapped_bodies)

        # Compute only kinematic poses first unless full teleport/reset requires all bodies
        kin_wps: List[Vector] = []
        kin_wqs: List[Quaternion] = []
        kin_q_sig_list: List[Tuple[float, float, float, float]] = []
        for row, k_idx in enumerate(self._kin_indices_list):
            mb = self.mapped_bodies[k_idx]
            if mb.is_virtual_anchor:
                m_arm = self._get_virtual_anchor_arm_mat(pose_bones, mb, fk_cache, refresh_kin_fk)
            else:
                m_arm = self._get_bone_arm_mat(pose_bones, mb.bone_name, fk_cache, refresh_kin_fk)
            if m_arm is None:
                m_arm = mb.rest_local_matrix
            q_arm = m_arm.to_quaternion().normalized()
            com_arm = m_arm.translation + (q_arm @ mb.local_com_offset)
            wp = arm_xform @ com_arm
            wq = (arm_q @ q_arm).normalized()
            kin_wps.append(wp)
            kin_wqs.append(wq)
            kin_q_sig_list.append((round(q_arm.w, 4), round(q_arm.x, 4), round(q_arm.y, 4), round(q_arm.z, 4)))
            if mb.has_prev_target and not teleported and not reset_vel:
                peak_lin_speed = max(peak_lin_speed, (wp - mb.prev_target_pos).length / safe_dt)
                peak_ang_speed_deg = max(
                    peak_ang_speed_deg, math.degrees(_quat_angle_rad(wq, mb.prev_target_quat)) / safe_dt
                )

        # 2. Fast Motion Lock hold/blend state machine
        speed_exceeded = (
            sim_pg.enable_fast_motion_lock
            and not teleported
            and not reset_vel
            and self.has_prev_arm_xform
            and (
                (sim_pg.fast_motion_linear_speed > 0.0 and peak_lin_speed > sim_pg.fast_motion_linear_speed)
                or (
                    sim_pg.fast_motion_angular_speed_deg > 0.0
                    and peak_ang_speed_deg > sim_pg.fast_motion_angular_speed_deg
                )
            )
        )

        if not sim_pg.enable_fast_motion_lock or teleported or reset_vel:
            self.fast_lock_hold_timer = 0.0
            self.fast_lock_blend = 0.0
        elif speed_exceeded:
            self.fast_lock_hold_timer = float(sim_pg.fast_motion_lock_hold_time)
            self.fast_lock_blend = 1.0
        elif self.fast_lock_hold_timer > 0.0:
            self.fast_lock_hold_timer = max(0.0, self.fast_lock_hold_timer - dt)
            self.fast_lock_blend = 1.0
        elif self.fast_lock_blend > 0.0:
            rec_t = max(0.02, float(sim_pg.fast_motion_recovery_time))
            self.fast_lock_blend = max(0.0, self.fast_lock_blend - dt / rec_t)

        smooth_lock = self.fast_lock_blend * self.fast_lock_blend * (3.0 - 2.0 * self.fast_lock_blend)
        self.fast_motion_step_locked = (
            sim_pg.enable_fast_motion_lock
            and not teleported
            and not reset_vel
            and self.fast_lock_blend >= 0.999
        )

        need_all_targets = teleported or reset_vel or (
            not teleported and not reset_vel and self.has_prev_arm_xform and smooth_lock > 1e-4
        )
        target_wps: Optional[List[Vector]] = None
        target_wqs: Optional[List[Quaternion]] = None
        target_arm_qs: Optional[List[Quaternion]] = None
        if need_all_targets or (self._drive_indices_list and (not self._drive_targets_synced or frame_changed or refresh_kin_fk or self.animated_bones)):
            anim_arm_mats = self._compute_pre_physics_arm_matrices(arm_obj, frame_changed=False)
            target_wps = [Vector((0.0, 0.0, 0.0))] * n_bodies
            target_wqs = [Quaternion((1.0, 0.0, 0.0, 0.0))] * n_bodies
            target_arm_qs = [Quaternion((1.0, 0.0, 0.0, 0.0))] * n_bodies
            for i, mb in enumerate(self.mapped_bodies):
                m_arm = anim_arm_mats[mb.bone_name]
                q_arm = m_arm.to_quaternion().normalized()
                target_arm_qs[i] = q_arm
                com_arm = m_arm.translation + (q_arm @ mb.local_com_offset)
                target_wps[i] = arm_xform @ com_arm
                target_wqs[i] = (arm_q @ q_arm).normalized()

        # 3. Global inertia scale / Fast-motion rigid carry
        if not teleported and not reset_vel and self.has_prev_arm_xform:
            if smooth_lock <= 1e-4:
                if sim_pg.global_inertia_scale < 0.999 and delta_arm_pos.length_squared > 1e-10:
                    d_tr = delta_arm_pos * (1.0 - float(sim_pg.global_inertia_scale))
                    self.solver.translate_dynamic_bodies((d_tr.x, d_tr.y, d_tr.z))
            else:
                skel_from = self.prev_arm_xform.translation
                skel_to = arm_xform.translation
                skel_drot = (arm_q @ prev_arm_q.inverted()).normalized()
                base_trans = clamp(1.0 - float(sim_pg.global_inertia_scale), 0.0, 1.0)
                trans_blend = max(base_trans, smooth_lock)
                return_alpha = (
                    (1.0 - math.exp(-14.0 * smooth_lock * dt))
                    if sim_pg.fast_motion_lock_mode == "RETURN_TO_REST"
                    else 0.0
                )

                for i, mb in enumerate(self.mapped_bodies):
                    if mb.mode == BodyMode.KINEMATIC:
                        continue
                    p_from = skel_from
                    p_to = skel_to
                    drot = skel_drot
                    rk_idx = mb.root_kin_body_idx
                    if 0 <= rk_idx < n_bodies:
                        rk = self.mapped_bodies[rk_idx]
                        if rk.has_prev_target:
                            p_from = rk.prev_target_pos
                            p_to = target_wps[rk_idx]
                            drot = (target_wqs[rk_idx] @ rk.prev_target_quat.inverted()).normalized()
                    self.solver.transform_dynamic_body(
                        mb.body_idx,
                        tuple(p_from),
                        tuple(p_to),
                        bl_quat_to_xpbd(drot),
                        trans_blend,
                        smooth_lock,
                    )
                    if return_alpha > 1e-4:
                        self.solver.blend_dynamic_body_toward(
                            mb.body_idx,
                            tuple(target_wps[i]),
                            bl_quat_to_xpbd(target_wqs[i]),
                            return_alpha,
                        )

                vel_damp = math.exp(-25.0 * dt) if self.fast_motion_step_locked else math.exp(-12.0 * smooth_lock * dt)
                self.solver.damp_dynamic_velocities(vel_damp, vel_damp)

        self.prev_arm_xform = arm_xform
        self.has_prev_arm_xform = True
        self._last_teleported = teleported
        self._last_delta_arm_pos = delta_arm_pos.copy()

        # 4. Sync kinematic targets & snap on teleport/lock
        if teleported or reset_vel:
            for i, mb in enumerate(self.mapped_bodies):
                self.solver.snap_body_pose(mb.body_idx, tuple(target_wps[i]), bl_quat_to_xpbd(target_wqs[i]))
                mb.prev_target_pos = target_wps[i].copy()
                mb.prev_target_quat = target_wqs[i].copy()
                mb.has_prev_target = True
        elif self.fast_motion_step_locked:
            for row, k_idx in enumerate(self._kin_indices_list):
                self.solver.snap_body_pose(k_idx, tuple(kin_wps[row]), bl_quat_to_xpbd(kin_wqs[row]))
                mb = self.mapped_bodies[k_idx]
                mb.prev_target_pos = kin_wps[row].copy()
                mb.prev_target_quat = kin_wqs[row].copy()
                mb.has_prev_target = True
        elif self._kin_indices_list:
            for row, k_idx in enumerate(self._kin_indices_list):
                wp = kin_wps[row]
                wq = kin_wqs[row]
                self._kin_pos_buf[row, 0] = wp.x
                self._kin_pos_buf[row, 1] = wp.y
                self._kin_pos_buf[row, 2] = wp.z
                self._kin_quat_buf[row, :] = bl_quat_to_xpbd(wq)
                mb = self.mapped_bodies[k_idx]
                mb.prev_target_pos = wp.copy()
                mb.prev_target_quat = wq.copy()
                mb.has_prev_target = True
            self.solver.set_kinematic_targets_bulk(
                self._kin_idx_buf, self._kin_pos_buf, self._kin_quat_buf, float(dt)
            )

        # 5. Bulk update Pose Drive targets (skip unchanged static rest frames)
        if self._has_world_pose_drive:
            kin_q_sig_list.append((round(arm_q.w, 4), round(arm_q.x, 4), round(arm_q.y, 4), round(arm_q.z, 4)))
        kin_q_sig = tuple(kin_q_sig_list)
        if self._drive_indices_list:
            if (not self._drive_targets_synced) or frame_changed or refresh_kin_fk or self.animated_bones or (kin_q_sig != self._last_kin_q_sig):
                if target_arm_qs is None:
                    anim_arm_mats = self._compute_pre_physics_arm_matrices(arm_obj, frame_changed=False)
                    target_wqs = [Quaternion((1.0, 0.0, 0.0, 0.0))] * n_bodies
                    target_arm_qs = [Quaternion((1.0, 0.0, 0.0, 0.0))] * n_bodies
                    for i, mb in enumerate(self.mapped_bodies):
                        q_arm = anim_arm_mats[mb.bone_name].to_quaternion().normalized()
                        target_arm_qs[i] = q_arm
                        target_wqs[i] = (arm_q @ q_arm).normalized()
                for row, (p_idx, b_idx) in enumerate(zip(self._drive_parent_indices_list, self._drive_body_indices_list)):
                    if p_idx >= 0:
                        rel_q = (target_arm_qs[p_idx].inverted() @ target_arm_qs[b_idx]).normalized()
                        self._drive_quat_buf[row, :] = bl_quat_to_xpbd(rel_q)
                    else:
                        self._drive_quat_buf[row, :] = bl_quat_to_xpbd(target_wqs[b_idx])
                self.solver.set_pose_drive_targets_bulk(self._drive_idx_buf, self._drive_quat_buf)
                self._drive_targets_synced = True
        self._last_kin_q_sig = kin_q_sig

        # 6. Sync analytical colliders zero-alloc
        reset_col_vel = teleported or reset_vel or self.fast_motion_step_locked
        self._populate_colliders(arm_obj, sim_pg, safe_dt, dt, reset_col_vel, arm_xform, fk_cache, refresh_kin_fk)

    def write_back(self, arm_obj, update_view_layer: bool = False, refresh_kin_fk: bool = False) -> None:
        """Write simulated world poses back onto Armature PoseBones using C++ bulk transform when available."""
        if self.solver is None or not self.mapped_bodies:
            return
        sim_pg = arm_obj.xpbd_bone_physics
        inf = clamp(float(sim_pg.influence), 0.0, 1.0)
        n = len(self.mapped_bodies)
        pose_bones = arm_obj.pose.bones

        if self.solver.has_fast_writeback and self._wb_metas is not None and len(self._wb_metas) == n:
            arm_xform = self._get_effective_arm_world_matrix(arm_obj)
            arm_inv = arm_xform.inverted_safe()
            _pack_mat4_row(self._arm_inv_np, arm_inv)
            self._arm_inv_q_np[:] = bl_quat_to_xpbd(arm_inv.to_quaternion().normalized())

            fk_cache: Dict[str, Matrix] = {}
            for idx, bname, _is_kin in self._wb_ext_indices:
                bm = self._get_bone_arm_mat(pose_bones, bname, fk_cache, refresh_kin_fk)
                if bm is not None:
                    _pack_mat4_row(self._wb_ext_parent_np[idx], bm)

            override_mats = None
            has_override = None
            if self.animated_bones:
                self._wb_has_override_np.fill(0)
                for bname in self.animated_bones:
                    idx = self.bone_to_body.get(bname, -1)
                    if 0 <= idx < n:
                        ovr = self.anim_basis.get(bname)
                        if ovr is None:
                            pb = pose_bones.get(bname)
                            ovr = pb.matrix_basis if pb is not None else None
                        if ovr is not None:
                            _pack_mat4_row(self._wb_override_basis_np[idx], ovr)
                            self._wb_has_override_np[idx] = 1
                override_mats = self._wb_override_basis_np
                has_override = self._wb_has_override_np

            written = self.solver.compute_bone_writeback_bulk(
                n,
                self._wb_metas,
                self._wb_ext_parent_np,
                self._wb_has_ext_parent_np,
                self._arm_inv_np,
                self._arm_inv_q_np,
                inf,
                self._wb_out_np,
                override_basis_mats=override_mats,
                has_override_basis=has_override,
            )
            if written > 0 and len(self._wb_dyn_idx_arr) > 0:
                dyn_mats_cm = self._wb_out_np[self._wb_dyn_idx_arr].transpose(0, 2, 1).tolist()
                for bname, col_mat_list in zip(self._wb_dyn_bone_names, dyn_mats_cm):
                    pose_bones[bname].matrix_basis = col_mat_list
            self.sim_generation += 1
            arm_obj.update_tag()
            if update_view_layer:
                import bpy

                bpy.context.view_layer.update()
            return

        # Python fallback (v1 C-API compatibility)
        written, p_buf, q_buf = self.solver.get_body_poses_bulk(n, self._out_pos_buf, self._out_quat_buf)
        if written <= 0:
            return

        arm_xform = self._get_effective_arm_world_matrix(arm_obj)
        arm_inv = arm_xform.inverted_safe()
        arm_inv_q = arm_inv.to_quaternion().normalized()
        anim_arm_mats = self._compute_pre_physics_arm_matrices(arm_obj, frame_changed=False)
        written_arm_mats: Dict[str, Matrix] = {}

        for idx in range(written):
            mb = self.mapped_bodies[idx]
            pb = pose_bones.get(mb.bone_name)
            if pb is None:
                continue

            if mb.mode == BodyMode.KINEMATIC:
                written_arm_mats[mb.bone_name] = pb.matrix.copy()
                continue

            com_w = Vector((float(p_buf[idx, 0]), float(p_buf[idx, 1]), float(p_buf[idx, 2])))
            q_w = xpbd_quat_to_bl(q_buf[idx])
            mb.prev_sim_pos = com_w.copy()
            mb.has_prev_sim = True

            if pb.parent is not None:
                p_mat_arm = written_arm_mats.get(pb.parent.name)
                if p_mat_arm is None:
                    p_mat_arm = pb.parent.matrix
                parent_prefix = p_mat_arm @ mb.rest_rel_matrix
            else:
                parent_prefix = mb.rest_local_matrix

            if mb.bone_name in self.animated_bones and mb.bone_name in self.anim_basis:
                ref_basis = self.anim_basis[mb.bone_name]
            else:
                ref_basis = self.base_basis.get(mb.bone_name)

            if ref_basis is not None:
                ref_arm = parent_prefix @ ref_basis
            else:
                ref_arm = anim_arm_mats.get(mb.bone_name, parent_prefix)

            _, anim_q_arm, anim_scale = ref_arm.decompose()
            anim_origin = ref_arm.translation

            sim_q_arm = (arm_inv_q @ q_w).normalized()
            final_q_arm = anim_q_arm.slerp(sim_q_arm, inf) if inf < 0.9999 else sim_q_arm

            final_origin = anim_origin
            if mb.writeback_mode == "FULL_TRANSFORM":
                com_arm = arm_inv @ com_w
                sim_head_arm = com_arm - (sim_q_arm @ mb.local_com_offset)
                final_origin = anim_origin.lerp(sim_head_arm, inf) if inf < 0.9999 else sim_head_arm

            final_arm_mat = Matrix.LocRotScale(final_origin, final_q_arm, anim_scale)
            pb.matrix_basis = parent_prefix.inverted_safe() @ final_arm_mat
            written_arm_mats[mb.bone_name] = final_arm_mat

        self.sim_generation += 1
        arm_obj.update_tag()
        if update_view_layer:
            import bpy

            bpy.context.view_layer.update()

    def _snapshot_pre_step_positions(self) -> None:
        if self.solver is None or not self.mapped_bodies:
            return
        n = len(self.mapped_bodies)
        if len(self._prev_bulk_pos_buf) != n:
            self._prev_bulk_pos_buf = np.zeros((n, 3), dtype=np.float32)
        self.solver.get_body_poses_bulk(n, self._prev_bulk_pos_buf, self._out_quat_buf)
        self._has_prev_bulk_pos = True

    def has_pending_async(self) -> bool:
        return self._async_future is not None

    def submit_async_step(self, dt: float) -> None:
        """Schedule asynchronous C++ physics step on a 1-worker thread pool (GIL released)."""
        self.flush_async()
        if self.solver is None or not self.mapped_bodies or self.fast_motion_step_locked or dt <= 1e-6:
            return
        self._snapshot_pre_step_positions()
        self._async_dt = float(dt)
        if self._async_executor is None:
            self._async_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="xpbd_step")
        solver_ref = self.solver
        step_dt = float(dt)
        self._async_future = self._async_executor.submit(solver_ref.step, step_dt)

    def collect_async_step(self) -> bool:
        """Wait for any in-flight async C++ step and refresh stats/profile."""
        fut = self._async_future
        if fut is None:
            return False
        self._async_future = None
        t0 = time.perf_counter()
        fut.result()
        wait_ms = (time.perf_counter() - t0) * 1e3
        self._last_sim_dt = max(1e-6, float(self._async_dt))
        if self.solver is not None:
            self.last_stats = self.solver.get_stats()
            self.last_profile["cpp_step_ms"] = max(wait_ms, float(self.last_stats.step_us) * 1e-3)
        return True

    def flush_async(self) -> None:
        """Synchronize any pending async worker before mutations, reset, grab, or Bake."""
        if self._async_future is not None:
            self.collect_async_step()

    def step_and_write_back(
        self,
        arm_obj,
        dt: float,
        reset_vel: bool = False,
        frame_changed: bool = False,
        update_view_layer: bool = False,
        refresh_kin_fk: bool = False,
    ) -> None:
        self.flush_async()
        has_bones = self.ensure_built(arm_obj, preserve_state=True)
        has_cloth = hasattr(arm_obj, "xpbd_bone_physics") and bool(arm_obj.xpbd_bone_physics.cloth_meshes)
        if not has_bones and not has_cloth:
            return
        if not has_bones and has_cloth:
            # Cloth-only armature (0 bone chains): track armature motion/teleport, populate colliders, and step via Global World
            sim_pg = arm_obj.xpbd_bone_physics
            arm_xform = self._get_effective_arm_world_matrix(arm_obj)
            arm_q = arm_xform.to_quaternion().normalized()
            safe_dt = max(float(dt), 1.0 / 240.0)
            teleported = False
            delta_arm_pos = Vector((0.0, 0.0, 0.0))
            if self.has_prev_arm_xform:
                delta_arm_pos = arm_xform.translation - self.prev_arm_xform.translation
                prev_arm_q = self.prev_arm_xform.to_quaternion().normalized()
                ang_deg = math.degrees(_quat_angle_rad(arm_q, prev_arm_q))
                if (
                    (sim_pg.teleport_distance_threshold > 0.0 and delta_arm_pos.length > sim_pg.teleport_distance_threshold)
                    or (sim_pg.teleport_angle_threshold_deg > 0.0 and ang_deg > sim_pg.teleport_angle_threshold_deg)
                ):
                    teleported = True
            self.prev_arm_xform = arm_xform.copy()
            self.has_prev_arm_xform = True
            self._last_teleported = teleported
            self._last_delta_arm_pos = delta_arm_pos.copy()
            self._populate_colliders(
                arm_obj, sim_pg, safe_dt, dt, (reset_vel or teleported), arm_xform, {}, refresh_kin_fk
            )
            self._step_cloth_meshes_global(arm_obj, dt, reset_vel=reset_vel, arm_xform=arm_xform)
            return
        if self.solver is None or not self.mapped_bodies:
            return
        if dt <= 1e-6:
            self.write_back(arm_obj, update_view_layer=update_view_layer, refresh_kin_fk=refresh_kin_fk)
            return

        from .global_solver import GlobalXPBDCoordinator

        t0 = time.perf_counter()
        self.sync_in(arm_obj, dt, reset_vel=reset_vel, frame_changed=frame_changed, refresh_kin_fk=refresh_kin_fk)
        arm_xform = self._get_effective_arm_world_matrix(arm_obj)
        mw = GlobalXPBDCoordinator.get_instance().get_or_create_world(arm_obj, lib_path=self._lib_path)

        coupled_cloths = []
        bone_guided_cloths = []
        if mw.available:
            sim_pg = arm_obj.xpbd_bone_physics
            couple_b2c = bool(getattr(sim_pg, "couple_bone_to_cloth", False))
            couple_c2b = bool(getattr(sim_pg, "couple_cloth_to_bone", False))
            mw.configure_coupling(
                lockstep_substeps=int(getattr(sim_pg, "global_lockstep_substeps", 1)),
                enable_shared_colliders=True,
                enable_body_to_cloth=True,
                enable_cloth_to_body=couple_c2b,
                cloth_to_body_strength=float(getattr(sim_pg, "cloth_to_bone_strength", 0.25)),
                enable_fbik_to_bone_colliders=True,
            )
            mw.sync_global_forces(sim_pg)
            mw.sync_shared_colliders(self._collider_ctypes_buf, self._last_collider_count)
            mw.ensure_primary_rigid(
                self.solver,
                enabled=True,
                step_in_world=(not self.fast_motion_step_locked),
                export_colliders_to_cloth=couple_b2c,
                receive_shared_colliders=True,
            )
            if sim_pg.cloth_meshes:
                coupled_cloths, bone_guided_cloths = self._prepare_armature_cloths_for_global(
                    arm_obj, mw, arm_xform, reset_vel=reset_vel
                )

        t1 = time.perf_counter()
        if mw.available:
            if not self.fast_motion_step_locked:
                self._snapshot_pre_step_positions()
                self._last_sim_dt = float(dt)
            self.last_world_stats = mw.step(float(dt))
            for _uid, cs, _c_cfg in coupled_cloths:
                if cs.solver is not None:
                    cs.last_step_ms = float(cs.solver.get_stats().step_us) * 1e-3
        else:
            if not self.fast_motion_step_locked:
                self._snapshot_pre_step_positions()
                self.solver.step(float(dt))
                self._last_sim_dt = float(dt)
        t2 = time.perf_counter()
        self.write_back(arm_obj, update_view_layer=update_view_layer, refresh_kin_fk=refresh_kin_fk)
        if mw.available:
            for _uid, cs, c_cfg in coupled_cloths:
                cs.write_back(arm_obj, c_cfg)
            for _uid, cs, c_cfg in bone_guided_cloths:
                cs.step(
                    arm_obj,
                    c_cfg,
                    dt,
                    colliders_arr=self._collider_ctypes_buf,
                    collider_count=self._last_collider_count,
                    arm_obj=arm_obj,
                    arm_xform=arm_xform,
                    reset_vel=reset_vel,
                    teleported=self._last_teleported,
                    delta_arm_pos=self._last_delta_arm_pos,
                    fast_motion_locked=self.fast_motion_step_locked,
                )
        else:
            self.step_cloth_meshes(arm_obj, dt, reset_vel=reset_vel)
        t3 = time.perf_counter()
        self.last_stats = self.solver.get_stats()
        self.last_profile["sync_in_ms"] = (t1 - t0) * 1e3
        self.last_profile["cpp_step_ms"] = (t2 - t1) * 1e3
        self.last_profile["write_back_ms"] = (t3 - t2) * 1e3
        self.last_profile["total_addon_ms"] = (t3 - t0) * 1e3 + float(self.last_profile.get("gizmo_ms", 0.0))

    # ------------------------------------------------------------------
    # Advanced Topology-Adaptive Cloth Mesh Sessions (opt-in, zero overhead when unused)
    # ------------------------------------------------------------------
    def _get_or_create_cloth_session(self, mesh_obj):
        from .cloth_session import ClothMeshSession

        uid = int(mesh_obj.session_uid)
        cs = self.cloth_sessions.get(uid)
        if cs is None:
            cs = ClothMeshSession(mesh_obj.name, lib_path=self._lib_path)
            self.cloth_sessions[uid] = cs
        else:
            cs.mesh_name = mesh_obj.name
        return cs

    def mark_cloth_dirty(self, mesh_obj=None) -> None:
        if mesh_obj is None:
            for cs in self.cloth_sessions.values():
                cs.mark_dirty()
        else:
            cs = self.cloth_sessions.get(int(mesh_obj.session_uid))
            if cs is not None:
                cs.mark_dirty()

    def reset_cloth_meshes(self, arm_obj) -> None:
        if arm_obj is None or not hasattr(arm_obj, "xpbd_bone_physics"):
            return
        sim_pg = arm_obj.xpbd_bone_physics
        if not sim_pg.cloth_meshes:
            return
        for c_cfg in sim_pg.cloth_meshes:
            if not c_cfg.enabled:
                continue
            m_obj = getattr(c_cfg, "mesh_object", None)
            if m_obj is None or m_obj.type != "MESH":
                continue
            cs = self._get_or_create_cloth_session(m_obj)
            cs.reset_to_rest(arm_obj, c_cfg, arm_obj=arm_obj)

    def _prepare_armature_cloths_for_global(self, arm_obj, mw, arm_xform: Matrix, reset_vel: bool = False):
        """Prepare & attach armature cloth solvers into the Armature's ManagedGlobalWorld."""
        sim_pg = arm_obj.xpbd_bone_physics
        coupled = []
        bone_guided = []
        live_uids = set()
        for c_cfg in sim_pg.cloth_meshes:
            m_obj = getattr(c_cfg, "mesh_object", None)
            if m_obj is None or m_obj.type != "MESH":
                continue
            uid = int(m_obj.session_uid)
            live_uids.add(uid)
            cs = self._get_or_create_cloth_session(m_obj)
            if not c_cfg.enabled:
                mw.detach_cloth(uid, getattr(cs, "solver", None))
                continue
            coupling = str(getattr(c_cfg, "coupling_mode", "COLLIDER_DRIVEN"))
            if coupling == "BONE_GUIDED" and self.mapped_bodies:
                # Bone-guided cloth needs updated dynamic pose bones after rigid write_back
                mw.detach_cloth(uid, getattr(cs, "solver", None))
                bone_guided.append((uid, cs, c_cfg))
                continue
            ready = cs.prepare_for_global_step(
                arm_obj,
                c_cfg,
                arm_obj=arm_obj,
                arm_xform=arm_xform,
                reset_vel=reset_vel,
                teleported=self._last_teleported,
                delta_arm_pos=self._last_delta_arm_pos,
                fast_motion_locked=self.fast_motion_step_locked,
            )
            if ready and cs.solver is not None:
                couple_c2b = bool(getattr(sim_pg, "couple_cloth_to_bone", False))
                mw.ensure_cloth(
                    uid,
                    cs.solver,
                    enabled=True,
                    step_in_world=(not self.fast_motion_step_locked),
                    receive_shared_colliders=True,
                    receive_body_colliders=True,
                    feedback_to_bodies=couple_c2b,
                    feedback_strength=float(getattr(sim_pg, "cloth_to_bone_strength", 0.25)),
                )
                coupled.append((uid, cs, c_cfg))
        for uid in list(self.cloth_sessions.keys()):
            if uid not in live_uids:
                mw.detach_cloth(uid, getattr(self.cloth_sessions[uid], "solver", None))
                self.cloth_sessions[uid].close()
                del self.cloth_sessions[uid]
        return coupled, bone_guided

    def _step_cloth_meshes_global(self, arm_obj, dt: float, reset_vel: bool = False, arm_xform: Optional[Matrix] = None) -> None:
        from .global_solver import GlobalXPBDCoordinator

        if arm_obj is None or not hasattr(arm_obj, "xpbd_bone_physics"):
            return
        sim_pg = arm_obj.xpbd_bone_physics
        if not sim_pg.cloth_meshes:
            return
        if arm_xform is None:
            arm_xform = self._get_effective_arm_world_matrix(arm_obj)
        mw = GlobalXPBDCoordinator.get_instance().get_or_create_world(arm_obj, lib_path=self._lib_path)
        if not mw.available:
            self.step_cloth_meshes(arm_obj, dt, reset_vel=reset_vel)
            return
        mw.sync_global_forces(sim_pg)
        mw.sync_shared_colliders(self._collider_ctypes_buf, self._last_collider_count)
        if self.solver is not None and not self.mapped_bodies:
            mw.detach_primary_rigid(self.solver)
        coupled, _ = self._prepare_armature_cloths_for_global(arm_obj, mw, arm_xform, reset_vel=reset_vel)
        if dt > 1e-6 and not self.fast_motion_step_locked:
            self.last_world_stats = mw.step(float(dt))
            for _uid, cs, _c_cfg in coupled:
                if cs.solver is not None:
                    cs.last_step_ms = float(cs.solver.get_stats().step_us) * 1e-3
        for _uid, cs, c_cfg in coupled:
            cs.write_back(arm_obj, c_cfg)

    def step_cloth_meshes(self, arm_obj, dt: float, reset_vel: bool = False) -> None:
        if arm_obj is None or not hasattr(arm_obj, "xpbd_bone_physics"):
            return
        sim_pg = arm_obj.xpbd_bone_physics
        if not sim_pg.cloth_meshes:
            return
        arm_xform = self._get_effective_arm_world_matrix(arm_obj)
        live_uids = set()
        for c_cfg in sim_pg.cloth_meshes:
            m_obj = getattr(c_cfg, "mesh_object", None)
            if m_obj is None or m_obj.type != "MESH":
                continue
            uid = int(m_obj.session_uid)
            live_uids.add(uid)
            if not c_cfg.enabled:
                continue
            cs = self._get_or_create_cloth_session(m_obj)
            cs.step(
                arm_obj,
                c_cfg,
                dt,
                colliders_arr=self._collider_ctypes_buf,
                collider_count=self._last_collider_count,
                arm_obj=arm_obj,
                arm_xform=arm_xform,
                reset_vel=reset_vel,
                teleported=self._last_teleported,
                delta_arm_pos=self._last_delta_arm_pos,
                fast_motion_locked=self.fast_motion_step_locked,
            )
        for uid in list(self.cloth_sessions.keys()):
            if uid not in live_uids:
                self.cloth_sessions[uid].close()
                del self.cloth_sessions[uid]

    # ------------------------------------------------------------------
    # Impulses, Ray Picking & Interactive Grab
    # ------------------------------------------------------------------
    def apply_explosion_impulse(self, arm_obj, center: Vector, strength: float, radius: float) -> None:
        self.flush_async()
        if not self.ensure_built(arm_obj, preserve_state=True) or self.solver is None:
            return
        self.solver.apply_explosion((float(center.x), float(center.y), float(center.z)), float(strength), float(radius))

    def apply_impulse_to_bone(self, arm_obj, bone_name: str, impulse: Vector, world_offset: Vector = Vector()) -> None:
        self.flush_async()
        if not self.ensure_built(arm_obj, preserve_state=True) or self.solver is None:
            return
        idx = self.bone_to_body.get(bone_name, -1)
        if idx >= 0:
            self.solver.apply_impulse(
                idx,
                (float(impulse.x), float(impulse.y), float(impulse.z)),
                (float(world_offset.x), float(world_offset.y), float(world_offset.z)),
            )

    def pick_body_by_ray(
        self,
        ray_origin: Vector,
        ray_dir: Vector,
        max_distance: float = 20.0,
        radius_padding: float = 0.025,
    ) -> Optional[dict]:
        self.flush_async()
        if self.solver is None or not self.mapped_bodies or ray_dir.length_squared < 1e-10:
            return None

        rd = ray_dir.normalized()
        max_dist = max(0.05, float(max_distance))
        pad = max(0.0, float(radius_padding))

        n, p_buf, q_buf = self.solver.get_body_poses_bulk(
            len(self.mapped_bodies), self._out_pos_buf, self._out_quat_buf
        )

        best_body = -1
        best_bone = ""
        best_score = 1e30
        best_ray_t = 0.0
        best_hit_world = Vector((0.0, 0.0, 0.0))
        best_group = ""

        for idx in range(n):
            mb = self.mapped_bodies[idx]
            if mb.is_virtual_anchor:
                continue
            if mb.mode == BodyMode.KINEMATIC:
                continue
            p = Vector((float(p_buf[idx, 0]), float(p_buf[idx, 1]), float(p_buf[idx, 2])))
            q = xpbd_quat_to_bl(q_buf[idx])

            if mb.shape_type in (BodyShapeType.BOX, BodyShapeType.ROUNDED_BOX):
                q_shape = (q @ mb.shape_local_quat_bl).normalized()
                q_inv = q_shape.inverted()
                ro_loc = q_inv @ (ray_origin - p)
                rd_loc = (q_inv @ rd).normalized()

                def slab_test(box_he: Vector):
                    t0 = 0.0
                    t1 = max_dist
                    for k in range(3):
                        if abs(rd_loc[k]) < 1e-6:
                            if ro_loc[k] < -box_he[k] or ro_loc[k] > box_he[k]:
                                return None
                        else:
                            inv_d = 1.0 / rd_loc[k]
                            a = (-box_he[k] - ro_loc[k]) * inv_d
                            b = (+box_he[k] - ro_loc[k]) * inv_d
                            if a > b:
                                a, b = b, a
                            t0 = max(t0, a)
                            t1 = min(t1, b)
                            if t0 > t1:
                                return None
                    return (t0, t1)

                he_exact = mb.box_half_extents
                res_exact = slab_test(he_exact)
                if res_exact is not None:
                    u0, _ = res_exact
                    hit_loc = Vector(
                        (
                            clamp(ro_loc.x + rd_loc.x * u0, -he_exact.x, he_exact.x),
                            clamp(ro_loc.y + rd_loc.y * u0, -he_exact.y, he_exact.y),
                            clamp(ro_loc.z + rd_loc.z * u0, -he_exact.z, he_exact.z),
                        )
                    )
                    if u0 < best_score:
                        best_score = u0
                        best_body = mb.body_idx
                        best_bone = mb.bone_name
                        best_ray_t = u0
                        best_hit_world = p + (q_shape @ hit_loc)
                        best_group = mb.group_name
                else:
                    res_pad = slab_test(he_exact + Vector((pad, pad, pad)))
                    if res_pad is not None:
                        p0, p1 = res_pad
                        t_mid = 0.5 * (p0 + p1)
                        pt_ray_loc = ro_loc + rd_loc * t_mid
                        hit_loc = Vector(
                            (
                                clamp(pt_ray_loc.x, -he_exact.x, he_exact.x),
                                clamp(pt_ray_loc.y, -he_exact.y, he_exact.y),
                                clamp(pt_ray_loc.z, -he_exact.z, he_exact.z),
                            )
                        )
                        perp_dist = (pt_ray_loc - hit_loc).length
                        score = t_mid + perp_dist * 2.0
                        if score < best_score:
                            best_score = score
                            best_body = mb.body_idx
                            best_bone = mb.bone_name
                            best_ray_t = t_mid
                            best_hit_world = p + (q_shape @ hit_loc)
                            best_group = mb.group_name
                continue

            if mb.shape_type == BodyShapeType.SPHERE:
                eff_r = mb.radius + pad
                diff = p - ray_origin
                proj = clamp(rd.dot(diff), 0.0, max_dist)
                pt_ray = ray_origin + rd * proj
                dist = (pt_ray - p).length
                if dist <= eff_r:
                    surf_err = max(0.0, dist - mb.radius)
                    score = proj + surf_err * 2.0
                    if score < best_score:
                        best_score = score
                        best_body = mb.body_idx
                        best_bone = mb.bone_name
                        best_ray_t = proj
                        best_hit_world = p.copy()
                        best_group = mb.group_name
                continue

            # Capsule
            ax = (q @ mb.shape_axis_local).normalized()
            cap_half = max(0.0, mb.half_length)
            s0 = p - ax * cap_half
            s1 = p + ax * cap_half
            d2 = s1 - s0
            r = ray_origin - s0
            e = d2.length_squared
            c = rd.dot(r)
            if e <= 1e-10:
                s = clamp(-c, 0.0, max_dist)
                u = 0.0
            else:
                b_dot = rd.dot(d2)
                f = d2.dot(r)
                denom = e - b_dot * b_dot
                s = clamp((b_dot * f - c * e) / denom, 0.0, max_dist) if denom > 1e-8 else 0.0
                u = (b_dot * s + f) / e
                if u < 0.0:
                    u = 0.0
                    s = clamp(-c, 0.0, max_dist)
                elif u > 1.0:
                    u = 1.0
                    s = clamp(b_dot - c, 0.0, max_dist)

            pt_ray = ray_origin + rd * s
            pt_seg = s0 + d2 * u
            dist = (pt_ray - pt_seg).length
            eff_r = mb.radius + pad
            if dist <= eff_r:
                surf_err = max(0.0, dist - mb.radius)
                score = s + surf_err * 2.0
                if score < best_score:
                    best_score = score
                    best_body = mb.body_idx
                    best_bone = mb.bone_name
                    best_ray_t = s
                    best_hit_world = pt_seg
                    best_group = mb.group_name

        if best_body >= 0:
            return {
                "body_idx": best_body,
                "bone_name": best_bone,
                "group_name": best_group,
                "hit_world": best_hit_world,
                "distance": best_ray_t,
            }
        return None

    def set_grab_hover(self, world_pt: Optional[Vector], radius: float = 0.0) -> None:
        if world_pt is None:
            self.grab_hover_active = False
            self.grab_brush_radius_active = 0.0
        else:
            self.grab_hover_active = True
            self.grab_hover_world = world_pt.copy()
            self.grab_brush_radius_active = max(0.0, float(radius))

    def start_body_grab(
        self,
        arm_obj,
        body_idx: int,
        world_hit_point: Vector,
        compliance: Optional[float] = None,
        grab_radius: Optional[float] = None,
        falloff: Optional[str] = None,
        same_group_only: Optional[bool] = None,
    ) -> bool:
        self.flush_async()
        if not self.ensure_built(arm_obj, preserve_state=True) or self.solver is None:
            return False
        if body_idx < 0 or body_idx >= len(self.mapped_bodies):
            return False
        primary_mb = self.mapped_bodies[body_idx]
        if primary_mb.mode == BodyMode.KINEMATIC:
            return False

        sim_pg = arm_obj.xpbd_bone_physics if (arm_obj is not None and hasattr(arm_obj, "xpbd_bone_physics")) else None
        eff_radius = (
            max(0.0, float(grab_radius))
            if grab_radius is not None
            else (max(0.0, float(getattr(sim_pg, "grab_radius", 0.0))) if sim_pg else 0.0)
        )
        eff_falloff = falloff if falloff is not None else (getattr(sim_pg, "grab_falloff", "SMOOTH") if sim_pg else "SMOOTH")
        eff_same_grp = (
            bool(same_group_only)
            if same_group_only is not None
            else (bool(getattr(sim_pg, "grab_same_group_only", False)) if sim_pg else False)
        )
        if compliance is None:
            strength = clamp(float(getattr(sim_pg, "grab_strength", 0.85)) if sim_pg else 0.85, 0.05, 1.0)
            base_comp = 0.0002 + ((1.0 - strength) ** 2) * 0.015
        else:
            base_comp = max(0.0, float(compliance))

        p_w, q_w = self.solver.get_body_pose(body_idx)
        body_p = Vector(p_w)
        body_q = xpbd_quat_to_bl(q_w)
        local_anchor = body_q.inverted() @ (world_hit_point - body_p)

        items: List[dict] = [
            {
                "body_idx": body_idx,
                "local_anchor": local_anchor.copy(),
                "init_anchor_world": world_hit_point.copy(),
                "weight": 1.0,
                "compliance": base_comp,
                "damping": 12.0,
            }
        ]

        if eff_radius > 1e-4 and self.solver.has_multi_grab:
            n_b, p_buf, _ = self.solver.get_body_poses_bulk(
                len(self.mapped_bodies), self._out_pos_buf, self._out_quat_buf
            )
            primary_grp = primary_mb.group_name
            for idx in range(n_b):
                if idx == body_idx:
                    continue
                mb = self.mapped_bodies[idx]
                if mb.mode == BodyMode.KINEMATIC or mb.mass <= 1e-6:
                    continue
                if eff_same_grp and mb.group_name != primary_grp:
                    continue
                bp = Vector((float(p_buf[idx, 0]), float(p_buf[idx, 1]), float(p_buf[idx, 2])))
                dist = (bp - world_hit_point).length
                if dist <= eff_radius:
                    w = _eval_grab_falloff(dist / eff_radius, eff_falloff)
                    if w > 0.02:
                        comp_i = max(base_comp, 1e-4) / max(w * w, 0.02)
                        damp_i = 12.0 * w
                        items.append(
                            {
                                "body_idx": idx,
                                "local_anchor": Vector((0.0, 0.0, 0.0)),
                                "init_anchor_world": bp.copy(),
                                "weight": w,
                                "compliance": comp_i,
                                "damping": damp_i,
                            }
                        )

        self.grab_items = items
        self.grab_primary_body_idx = body_idx
        self.grab_weights_map = {it["body_idx"]: it["weight"] for it in items}
        self.grab_hover_active = False
        self.grab_brush_radius_active = eff_radius
        self.grab_plane_origin = world_hit_point.copy()
        self.grab_target_world = world_hit_point.copy()

        if len(items) > 1 and self.solver.has_multi_grab:
            m = len(items)
            b_idx_np = np.array([it["body_idx"] for it in items], dtype=np.int32)
            la_np = np.array([tuple(it["local_anchor"]) for it in items], dtype=np.float32)
            wt_np = np.array([tuple(it["init_anchor_world"]) for it in items], dtype=np.float32)
            comp_np = np.array([it["compliance"] for it in items], dtype=np.float32)
            damp_np = np.array([it["damping"] for it in items], dtype=np.float32)
            if len(self._grab_targets_np) < m:
                self._grab_targets_np = np.zeros((max(m, 32), 3), dtype=np.float32)
            self._grab_targets_np[:m] = wt_np
            self.solver.set_grab_multi(b_idx_np, la_np, wt_np, comp_np, damp_np, count=m)
        else:
            self.solver.set_grab(
                body_idx,
                (local_anchor.x, local_anchor.y, local_anchor.z),
                (world_hit_point.x, world_hit_point.y, world_hit_point.z),
                base_comp,
                12.0,
            )
        return self.solver.is_grab_active()

    def begin_mouse_grab(
        self,
        arm_obj,
        ray_origin: Vector,
        ray_dir: Vector,
        max_distance: float = 20.0,
        compliance: Optional[float] = None,
        radius_padding: float = 0.025,
    ) -> bool:
        self.ensure_built(arm_obj, preserve_state=True)
        hit = self.pick_body_by_ray(ray_origin, ray_dir, max_distance, radius_padding)

        best_cloth_uid = None
        best_cloth_hit = None
        if self.cloth_sessions:
            for uid, cs in self.cloth_sessions.items():
                ch = cs.pick_particle_by_ray(ray_origin, ray_dir, max_distance, pad=max(0.035, radius_padding))
                if ch is not None and (best_cloth_hit is None or ch["distance"] < best_cloth_hit["distance"]):
                    best_cloth_hit = ch
                    best_cloth_uid = uid

        if best_cloth_hit is not None and (hit is None or best_cloth_hit["distance"] < hit["distance"]):
            cs = self.cloth_sessions[best_cloth_uid]
            if cs.begin_grab(arm_obj, best_cloth_hit["particle_idx"], best_cloth_hit["hit_world"]):
                self._active_cloth_grab_key = best_cloth_uid
                self.grab_plane_origin = best_cloth_hit["hit_world"].copy()
                self.grab_target_world = best_cloth_hit["hit_world"].copy()
                return True

        if hit is None:
            return False
        self._active_cloth_grab_key = None
        return self.start_body_grab(arm_obj, hit["body_idx"], hit["hit_world"], compliance=compliance)

    def update_mouse_grab_target(self, arm_obj, world_target: Vector) -> None:
        self.flush_async()
        if self.solver is None or not self.solver.is_grab_active():
            return
        clamped = world_target.copy()
        ref = self.grab_plane_origin
        if ref is None and arm_obj is not None:
            ref = arm_obj.matrix_world.translation + Vector((0.0, 0.0, 1.0))
        if ref is not None:
            diff = clamped - ref
            max_pull = 2.5
            if diff.length > max_pull:
                clamped = ref + diff.normalized() * max_pull
        self.grab_target_world = clamped.copy()
        if len(self.grab_items) > 1 and self.solver.has_multi_grab:
            delta = clamped - self.grab_plane_origin
            m = len(self.grab_items)
            if len(self._grab_targets_np) < m:
                self._grab_targets_np = np.zeros((max(m, 32), 3), dtype=np.float32)
            for k, it in enumerate(self.grab_items):
                t_w = it["init_anchor_world"] + delta * it["weight"]
                self._grab_targets_np[k, 0] = t_w.x
                self._grab_targets_np[k, 1] = t_w.y
                self._grab_targets_np[k, 2] = t_w.z
            self.solver.update_grab_targets_multi(self._grab_targets_np[:m], count=m)
        else:
            self.solver.update_grab_target((clamped.x, clamped.y, clamped.z))

    def update_mouse_grab_ray(self, arm_obj, ray_origin: Vector, ray_dir: Vector, camera_forward: Vector) -> None:
        if self._active_cloth_grab_key is not None:
            cs = self.cloth_sessions.get(self._active_cloth_grab_key)
            if cs is not None and cs.grab_active:
                cs.update_grab_ray(ray_origin, ray_dir, camera_forward)
                self.grab_target_world = cs.grab_target_world.copy()
                return
        if self.solver is None or not self.solver.is_grab_active() or ray_dir.length_squared < 1e-10:
            return
        plane_n = camera_forward.normalized() if camera_forward.length_squared > 1e-8 else ray_dir.normalized()
        rd = ray_dir.normalized()
        denom = rd.dot(plane_n)
        if abs(denom) < 1e-4:
            return
        t = (self.grab_plane_origin - ray_origin).dot(plane_n) / denom
        if t <= 0.02 or t > 40.0:
            return
        self.update_mouse_grab_target(arm_obj, ray_origin + rd * t)

    def end_mouse_grab(self) -> None:
        self.flush_async()
        self.grab_items.clear()
        self.grab_weights_map.clear()
        self.grab_primary_body_idx = -1
        self.grab_hover_active = False
        if self._active_cloth_grab_key is not None:
            cs = self.cloth_sessions.get(self._active_cloth_grab_key)
            if cs is not None:
                cs.end_grab()
            self._active_cloth_grab_key = None
        if self.solver is not None and self.solver.is_grab_active():
            self.solver.clear_grab()
            self.sim_generation += 1

    def is_grab_active(self) -> bool:
        if self._active_cloth_grab_key is not None:
            cs = self.cloth_sessions.get(self._active_cloth_grab_key)
            if cs is not None and cs.grab_active:
                return True
        return self.solver is not None and self.solver.is_grab_active()

    def get_grab_info(self) -> dict:
        if self._active_cloth_grab_key is not None:
            cs = self.cloth_sessions.get(self._active_cloth_grab_key)
            if cs is not None and cs.grab_active:
                return {
                    "active": True,
                    "body_idx": -1,
                    "count": len(cs.grab_items),
                    "radius": self.grab_brush_radius_active,
                    "bone_name": cs.mesh_name,
                    "group_name": "Cloth",
                    "anchor_world": cs.grab_plane_origin.copy(),
                    "target_world": cs.grab_target_world.copy(),
                }
        if self.solver is None or not self.solver.is_grab_active():
            return {"active": False, "count": 0}
        b_idx = self.solver.get_grab_body_idx()
        bone_name = self.mapped_bodies[b_idx].bone_name if 0 <= b_idx < len(self.mapped_bodies) else ""
        group_name = self.mapped_bodies[b_idx].group_name if 0 <= b_idx < len(self.mapped_bodies) else ""
        anchor_w = Vector(self.solver.get_grab_anchor_world())
        return {
            "active": True,
            "body_idx": b_idx,
            "count": max(len(self.grab_items), self.solver.get_grab_count()),
            "radius": self.grab_brush_radius_active,
            "bone_name": bone_name,
            "group_name": group_name,
            "anchor_world": anchor_w,
            "target_world": self.grab_target_world.copy(),
        }

    def get_debug_body_transforms(self) -> Dict[str, Matrix]:
        """Return bone_name -> 4x4 world Transform of each body's collision shape (matching Godot API)."""
        if self.solver is None or not self.mapped_bodies:
            return {}
        n, p_buf, q_buf = self.solver.get_body_poses_bulk(
            len(self.mapped_bodies), self._out_pos_buf, self._out_quat_buf
        )
        res: Dict[str, Matrix] = {}
        y_up = Vector((0.0, 1.0, 0.0))
        for idx in range(n):
            mb = self.mapped_bodies[idx]
            if mb.is_virtual_anchor:
                continue
            p = Vector((float(p_buf[idx, 0]), float(p_buf[idx, 1]), float(p_buf[idx, 2])))
            q = xpbd_quat_to_bl(q_buf[idx])
            if mb.shape_type in (BodyShapeType.BOX, BodyShapeType.ROUNDED_BOX):
                qf = (q @ mb.shape_local_quat_bl).normalized()
            elif mb.shape_type == BodyShapeType.SPHERE:
                qf = q
            else:
                qf = (q @ quat_from_to(y_up, mb.shape_axis_local)).normalized()
            res[mb.bone_name] = Matrix.Translation(p) @ qf.to_matrix().to_4x4()
        return res
