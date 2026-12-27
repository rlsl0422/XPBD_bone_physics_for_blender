"""Native 3D Viewport interactive GizmoGroups and ray-pick helpers for XPBD colliders and chain shapes."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import bpy
from bpy.types import GizmoGroup
from mathutils import Euler, Matrix, Quaternion, Vector

from ..core.math_utils import clamp, quat_from_to, xpbd_quat_to_bl
from ..core.xpbd_bridge import BodyMode, BodyShapeType


# ---------------------------------------------------------------------------
# Pure testable 3D math & transform helpers
# ---------------------------------------------------------------------------

def axis_basis_matrix(origin: Vector, world_z_dir: Vector) -> Matrix:
    """Build an orthonormal 4x4 matrix with translation at origin and local +Z along world_z_dir."""
    z_ax = world_z_dir.normalized() if world_z_dir.length_squared > 1e-12 else Vector((0.0, 0.0, 1.0))
    ref = Vector((1.0, 0.0, 0.0)) if abs(z_ax.x) < 0.9 else Vector((0.0, 1.0, 0.0))
    x_ax = ref.cross(z_ax).normalized()
    y_ax = z_ax.cross(x_ax).normalized()
    mat = Matrix.Identity(4)
    mat[0][0], mat[1][0], mat[2][0] = x_ax.x, x_ax.y, x_ax.z
    mat[0][1], mat[1][1], mat[2][1] = y_ax.x, y_ax.y, y_ax.z
    mat[0][2], mat[1][2], mat[2][2] = z_ax.x, z_ax.y, z_ax.z
    mat[0][3], mat[1][3], mat[2][3] = origin.x, origin.y, origin.z
    return mat


def plane_basis_matrix(origin: Vector, x_dir: Vector, y_dir: Vector, z_dir: Vector) -> Matrix:
    """Build an orthonormal 4x4 matrix at origin for GIZMO_GT_move_3d."""
    z_ax = z_dir.normalized() if z_dir.length_squared > 1e-12 else Vector((0.0, 0.0, 1.0))
    x_proj = x_dir - z_ax * x_dir.dot(z_ax)
    if x_proj.length_squared < 1e-10:
        ref = Vector((1.0, 0.0, 0.0)) if abs(z_ax.x) < 0.9 else Vector((0.0, 1.0, 0.0))
        x_proj = ref - z_ax * ref.dot(z_ax)
    x_ax = x_proj.normalized()
    y_ax = z_ax.cross(x_ax).normalized()
    mat = Matrix.Identity(4)
    mat[0][0], mat[1][0], mat[2][0] = x_ax.x, x_ax.y, x_ax.z
    mat[0][1], mat[1][1], mat[2][1] = y_ax.x, y_ax.y, y_ax.z
    mat[0][2], mat[1][2], mat[2][2] = z_ax.x, z_ax.y, z_ax.z
    mat[0][3], mat[1][3], mat[2][3] = origin.x, origin.y, origin.z
    return mat


def compute_collider_gizmo_scale(col_pg, world_scale: float = 1.0) -> float:
    """Return a compact world-space gizmo scale matched to collider shape dimensions."""
    if col_pg is None:
        return 0.12
    ws = max(1e-3, float(world_scale))
    st = getattr(col_pg, "shape_type", "CAPSULE")
    if st == "SPHERE":
        base = float(col_pg.radius)
    elif st == "CAPSULE":
        r = float(col_pg.radius)
        base = max(r * 1.15, min(max(r, float(col_pg.height) * 0.5), r * 2.4))
    elif st in ("BOX", "ROUNDED_BOX"):
        he = (
            max(0.005, float(col_pg.box_size[0]) * 0.5),
            max(0.005, float(col_pg.box_size[1]) * 0.5),
            max(0.005, float(col_pg.box_size[2]) * 0.5),
        )
        base = max(he) * 0.65 + (sum(he) / 3.0) * 0.35
    elif st == "PLANE":
        base = 0.30
    else:
        base = 0.12
    return clamp(base * ws, 0.035, 0.60)


def compute_collider_axis_extent(col_pg, attr: str) -> float:
    """Return the collider surface half-extent corresponding to a scale stem attribute."""
    if col_pg is None:
        return 0.06
    st = getattr(col_pg, "shape_type", "CAPSULE")
    if st == "SPHERE":
        return float(col_pg.radius)
    if st == "CAPSULE":
        return float(col_pg.height) * 0.5 if attr == "sz_py" else float(col_pg.radius)
    if st in ("BOX", "ROUNDED_BOX"):
        if attr == "sz_px":
            return float(col_pg.box_size[0]) * 0.5
        if attr == "sz_py":
            return float(col_pg.box_size[1]) * 0.5
        if attr == "sz_pz":
            return float(col_pg.box_size[2]) * 0.5
        return min(float(col_pg.box_size[0]), float(col_pg.box_size[1]), float(col_pg.box_size[2])) * 0.45
    return 0.10


def compute_chain_shape_gizmo_scale(group_tuner, mapped_body=None, world_scale: float = 1.0) -> float:
    """Return a compact world-space gizmo scale matched to active chain group shape dimensions."""
    if group_tuner is None:
        return 0.06
    ws = max(1e-3, float(world_scale))
    st = getattr(group_tuner, "shape_type", "CAPSULE")
    if st == "SPHERE":
        base = float(group_tuner.radius)
    elif st == "CAPSULE":
        r = float(group_tuner.radius)
        hh = (
            float(mapped_body.half_length + mapped_body.radius)
            if mapped_body is not None and hasattr(mapped_body, "half_length")
            else (r * 2.0)
        )
        base = max(r * 1.15, min(max(r, hh), r * 2.4))
    elif st in ("BOX", "ROUNDED_BOX"):
        he = (
            max(0.0025, float(group_tuner.box_size[0]) * 0.5),
            max(0.0025, float(group_tuner.box_size[1]) * 0.5),
            max(0.0025, float(group_tuner.box_size[2]) * 0.5),
        )
        base = max(he) * 0.65 + (sum(he) / 3.0) * 0.35
    else:
        base = 0.06
    return clamp(base * ws, 0.025, 0.35)


def compute_chain_shape_axis_extent(group_tuner, attr: str) -> float:
    """Return the chain shape surface half-extent corresponding to a scale stem attribute."""
    if group_tuner is None:
        return 0.04
    st = getattr(group_tuner, "shape_type", "CAPSULE")
    if st == "SPHERE":
        return float(group_tuner.radius)
    if st == "CAPSULE":
        return float(group_tuner.radius)
    if st in ("BOX", "ROUNDED_BOX"):
        if attr == "sh_px":
            return float(group_tuner.box_size[0]) * 0.5
        if attr == "sh_py":
            return float(group_tuner.box_size[1]) * 0.5
        if attr == "sh_pz":
            return float(group_tuner.box_size[2]) * 0.5
        return min(float(group_tuner.box_size[0]), float(group_tuner.box_size[1]), float(group_tuner.box_size[2])) * 0.45
    return 0.05


def compute_collider_parent_matrix(arm_obj, col_pg, sess=None) -> Optional[Matrix]:
    """Return world transform of the collider's parent space (Bone, Object, or World)."""
    if arm_obj is None or col_pg is None:
        return None
    mode = col_pg.attach_mode
    if mode == "WORLD":
        return Matrix.Identity(4)
    if mode == "OBJECT":
        obj = col_pg.target_object
        if obj is None:
            return None
        return obj.matrix_world.copy()
    arm_xform = (
        sess._get_effective_arm_world_matrix(arm_obj)
        if sess is not None and hasattr(sess, "_get_effective_arm_world_matrix")
        else arm_obj.matrix_world.copy()
    )
    if col_pg.bone_name and col_pg.bone_name in arm_obj.pose.bones:
        return arm_xform @ arm_obj.pose.bones[col_pg.bone_name].matrix
    return arm_xform


def compute_collider_world_matrix_simple(arm_obj, col_pg, sess=None) -> Optional[Matrix]:
    """Compute world transform of a collider without requiring an active solver session."""
    if sess is not None and hasattr(sess, "compute_collider_world_transform"):
        return sess.compute_collider_world_transform(arm_obj, col_pg)
    parent_mat = compute_collider_parent_matrix(arm_obj, col_pg, sess=None)
    if parent_mat is None:
        return None
    off_mat = Matrix.LocRotScale(
        Vector(col_pg.offset_location),
        Euler(col_pg.offset_rotation_euler, "XYZ").to_quaternion(),
        Vector((1.0, 1.0, 1.0)),
    )
    return parent_mat @ off_mat


def _clamp_box_dim_and_bevel(target_pg, axis_idx: int, new_size: float, max_dim: float = 10.0) -> None:
    sz = max(0.01, min(max_dim, float(new_size)))
    box = list(target_pg.box_size)
    box[axis_idx] = sz
    target_pg.box_size = tuple(box)
    if getattr(target_pg, "shape_type", "") == "ROUNDED_BOX":
        max_cr = min(box[0], box[1], box[2]) * 0.5
        if target_pg.corner_radius > max_cr:
            target_pg.corner_radius = max_cr


def apply_collider_size_drag(col_pg, handle_kind: str, offset_val: float) -> None:
    """Apply an interactive 3D handle drag offset to the active collider dimensions."""
    val = float(offset_val)
    if handle_kind == "RADIUS":
        r = max(0.005, min(5.0, val))
        col_pg.radius = r
        if col_pg.shape_type == "CAPSULE" and col_pg.height < 2.0 * r:
            col_pg.height = 2.0 * r
    elif handle_kind == "HEIGHT":
        h = max(col_pg.radius * 2.0, min(10.0, val * 2.0))
        col_pg.height = h
    elif handle_kind == "BOX_X":
        _clamp_box_dim_and_bevel(col_pg, 0, val * 2.0, max_dim=10.0)
    elif handle_kind == "BOX_Y":
        _clamp_box_dim_and_bevel(col_pg, 1, val * 2.0, max_dim=10.0)
    elif handle_kind == "BOX_Z":
        _clamp_box_dim_and_bevel(col_pg, 2, val * 2.0, max_dim=10.0)
    elif handle_kind == "CORNER":
        max_cr = min(float(col_pg.box_size[0]), float(col_pg.box_size[1]), float(col_pg.box_size[2])) * 0.5
        col_pg.corner_radius = max(0.0, min(max_cr, val))


def apply_collider_move_drag(col_pg, base_loc: Vector, parent_mat: Matrix, delta_world: Vector) -> None:
    """Convert a world-space drag delta into the collider parent frame and update offset_location."""
    parent_inv3 = parent_mat.to_3x3().inverted_safe()
    local_delta = parent_inv3 @ delta_world
    col_pg.offset_location = tuple(base_loc + local_delta)


def apply_collider_plane_move_drag(
    col_pg, base_loc: Vector, parent_mat: Matrix, delta_world: Vector, plane_normal_world: Vector
) -> None:
    """Project a world-space drag delta onto a plane perpendicular to plane_normal_world and apply move."""
    n = plane_normal_world.normalized() if plane_normal_world.length_squared > 1e-12 else Vector((0.0, 0.0, 1.0))
    delta_proj = delta_world - n * delta_world.dot(n)
    apply_collider_move_drag(col_pg, base_loc, parent_mat, delta_proj)


def apply_collider_rotate_drag(col_pg, base_quat: Quaternion, local_axis: Vector, angle_rad: float) -> None:
    """Rotate collider offset quaternion around one of its local axes from drag start."""
    ax = local_axis.normalized() if local_axis.length_squared > 1e-12 else Vector((0.0, 0.0, 1.0))
    new_q = (base_quat @ Quaternion(ax, float(angle_rad))).normalized()
    col_pg.offset_rotation_euler = tuple(new_q.to_euler("XYZ"))


def _get_size_metric(target_pg, handle_kind: str) -> float:
    if handle_kind == "RADIUS":
        return float(target_pg.radius)
    if handle_kind == "HEIGHT":
        return float(target_pg.height) * 0.5
    if handle_kind == "BOX_X":
        return float(target_pg.box_size[0]) * 0.5
    if handle_kind == "BOX_Y":
        return float(target_pg.box_size[1]) * 0.5
    if handle_kind == "BOX_Z":
        return float(target_pg.box_size[2]) * 0.5
    if handle_kind == "CORNER":
        return float(target_pg.corner_radius)
    return 0.0


def _get_base_size_metric(base_dims: Tuple[float, float, Tuple[float, float, float], float], handle_kind: str) -> float:
    base_r, base_h, base_box, base_cr = base_dims
    if handle_kind == "RADIUS":
        return float(base_r)
    if handle_kind == "HEIGHT":
        return float(base_h) * 0.5
    if handle_kind == "BOX_X":
        return float(base_box[0]) * 0.5
    if handle_kind == "BOX_Y":
        return float(base_box[1]) * 0.5
    if handle_kind == "BOX_Z":
        return float(base_box[2]) * 0.5
    if handle_kind == "CORNER":
        return float(base_cr)
    return 0.0


def apply_collider_size_delta_drag(
    col_pg,
    handle_kind: str,
    base_dims: Tuple[float, float, Tuple[float, float, float], float],
    delta_val: float,
) -> None:
    """Apply a delta drag offset relative to base_dims onto the active collider."""
    base_metric = _get_base_size_metric(base_dims, handle_kind)
    apply_collider_size_drag(col_pg, handle_kind, base_metric + float(delta_val))


def apply_chain_shape_size_drag(group_tuner, handle_kind: str, offset_val: float) -> None:
    """Apply an interactive 3D handle drag offset to the active group's GroupTuner dimensions."""
    val = float(offset_val)
    if handle_kind == "RADIUS":
        group_tuner.radius = max(0.002, min(1.0, val))
    elif handle_kind == "BOX_X":
        _clamp_box_dim_and_bevel(group_tuner, 0, val * 2.0, max_dim=2.0)
    elif handle_kind == "BOX_Y":
        _clamp_box_dim_and_bevel(group_tuner, 1, val * 2.0, max_dim=2.0)
    elif handle_kind == "BOX_Z":
        _clamp_box_dim_and_bevel(group_tuner, 2, val * 2.0, max_dim=2.0)
    elif handle_kind == "CORNER":
        max_cr = min(float(group_tuner.box_size[0]), float(group_tuner.box_size[1]), float(group_tuner.box_size[2])) * 0.5
        group_tuner.corner_radius = max(0.0, min(max(0.0, min(0.2, max_cr)), val))


def apply_chain_shape_size_delta_drag(
    group_tuner,
    handle_kind: str,
    base_dims: Tuple[float, Tuple[float, float, float], float],
    delta_val: float,
) -> None:
    """Apply a delta drag offset relative to base_dims onto the active GroupTuner."""
    base_r, base_box, base_cr = base_dims
    base_metric = _get_base_size_metric((base_r, 0.0, base_box, base_cr), handle_kind)
    apply_chain_shape_size_drag(group_tuner, handle_kind, base_metric + float(delta_val))


def _ray_sphere_t(ro: Vector, rd: Vector, center: Vector, r: float) -> Optional[float]:
    oc = ro - center
    b = oc.dot(rd)
    c = oc.length_squared - r * r
    disc = b * b - c
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    t = -b - sq
    if t < 0.0:
        t = -b + sq
    return t if t >= 0.0 else None


def _ray_capsule_local_t(ro: Vector, rd: Vector, radius: float, total_height: float) -> Optional[float]:
    hl = max(0.0, 0.5 * total_height - radius)
    best_t: Optional[float] = None
    for cy in (-hl, hl):
        th = _ray_sphere_t(ro, rd, Vector((0.0, cy, 0.0)), radius)
        if th is not None and (best_t is None or th < best_t):
            best_t = th

    if hl > 1e-5:
        a = rd.x * rd.x + rd.z * rd.z
        if a > 1e-10:
            b = 2.0 * (ro.x * rd.x + ro.z * rd.z)
            c = ro.x * ro.x + ro.z * ro.z - radius * radius
            disc = b * b - 4.0 * a * c
            if disc >= 0.0:
                sq = math.sqrt(disc)
                for tc in ((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)):
                    if tc >= 0.0:
                        py = ro.y + rd.y * tc
                        if -hl <= py <= hl and (best_t is None or tc < best_t):
                            best_t = tc
    return best_t


def _ray_box_local_t(ro: Vector, rd: Vector, he: Vector) -> Optional[float]:
    tmin = 0.0
    tmax = 1e30
    for k in range(3):
        if abs(rd[k]) < 1e-8:
            if abs(ro[k]) > he[k]:
                return None
        else:
            inv_d = 1.0 / rd[k]
            t1 = (-he[k] - ro[k]) * inv_d
            t2 = (he[k] - ro[k]) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return None
    return tmin


def pick_collider_by_ray(arm_obj, ray_origin: Vector, ray_dir: Vector, sess=None, max_distance: float = 40.0) -> int:
    """Return index of the closest enabled collider intersected by the 3D ray, or -1."""
    if arm_obj is None or not hasattr(arm_obj, "xpbd_bone_physics") or ray_dir.length_squared < 1e-10:
        return -1
    sim_pg = arm_obj.xpbd_bone_physics
    rd_w = ray_dir.normalized()
    pad = 0.015
    best_t = float(max_distance)
    best_idx = -1

    for idx, col in enumerate(sim_pg.colliders):
        if not col.enabled:
            continue
        xf = compute_collider_world_matrix_simple(arm_obj, col, sess=sess)
        if xf is None:
            continue
        inv = xf.inverted_safe()
        ro_l = inv @ ray_origin
        rd_l = inv.to_3x3() @ rd_w
        if rd_l.length_squared < 1e-12:
            continue
        rd_len = rd_l.length
        rd_ln = rd_l / rd_len

        t_hit: Optional[float] = None
        st = col.shape_type
        if st == "SPHERE":
            t_hit = _ray_sphere_t(ro_l, rd_ln, Vector((0.0, 0.0, 0.0)), float(col.radius) + pad)
        elif st == "CAPSULE":
            t_hit = _ray_capsule_local_t(ro_l, rd_ln, float(col.radius) + pad, float(col.height) + 2.0 * pad)
        elif st in ("BOX", "ROUNDED_BOX"):
            he = Vector(col.box_size) * 0.5 + Vector((pad, pad, pad))
            t_hit = _ray_box_local_t(ro_l, rd_ln, he)
        elif st == "PLANE":
            if abs(rd_ln.y) > 1e-6:
                t_p = -ro_l.y / rd_ln.y
                if t_p >= 0.0:
                    pt = ro_l + rd_ln * t_p
                    if pt.x * pt.x + pt.z * pt.z <= 0.90 * 0.90:
                        t_hit = t_p

        if t_hit is not None:
            world_t = t_hit / rd_len
            if 0.0 <= world_t < best_t:
                best_t = world_t
                best_idx = idx

    return best_idx


def resolve_active_group_preview_body(context, arm_obj, sess) -> Optional[Tuple[int, Vector, Quaternion, object]]:
    """Find a representative body (pos_w, quat_w, MappedBody) for 3D Chain Shape editing."""
    if arm_obj is None or sess is None or sess.solver is None or not sess.mapped_bodies:
        return None
    sim_pg = arm_obj.xpbd_bone_physics
    gname = (sim_pg.active_group_name or "").strip()
    if not gname:
        return None

    chosen_idx = -1
    pb = getattr(context, "active_pose_bone", None)
    if pb is not None and pb.id_data == arm_obj and pb.name in sess.bone_to_body:
        b_idx = sess.bone_to_body[pb.name]
        mb = sess.mapped_bodies[b_idx]
        if mb.group_name == gname and mb.mode != BodyMode.KINEMATIC:
            chosen_idx = b_idx

    if chosen_idx < 0:
        for mb in sess.mapped_bodies:
            if mb.is_virtual_anchor:
                continue
            if mb.group_name == gname and mb.mode != BodyMode.KINEMATIC:
                chosen_idx = mb.body_idx
                break

    if chosen_idx < 0:
        for mb in sess.mapped_bodies:
            if mb.is_virtual_anchor:
                continue
            if mb.group_name == gname:
                chosen_idx = mb.body_idx
                break

    if chosen_idx < 0 or chosen_idx >= sess.solver.get_body_count():
        return None

    pos_t, quat_t = sess.solver.get_body_pose(chosen_idx)
    return (chosen_idx, Vector(pos_t), xpbd_quat_to_bl(quat_t), sess.mapped_bodies[chosen_idx])


# ---------------------------------------------------------------------------
# Blender 5.3 GizmoGroup Classes
# ---------------------------------------------------------------------------

def _configure_arrow_gizmo(gz, color, color_hi, style="NORMAL", scale=1.0, length=1.0, line_width=2.5, stem=True):
    gz.draw_style = style
    gz.length = length
    gz.scale_basis = scale
    gz.line_width = line_width
    if stem and hasattr(gz, "draw_options"):
        try:
            gz.draw_options = {"STEM"}
        except Exception:
            pass
    gz.use_draw_offset_scale = False
    gz.use_draw_value = True
    gz.color = color
    gz.alpha = 0.85
    gz.color_highlight = color_hi
    gz.alpha_highlight = 1.0


def _configure_dial_gizmo(gz, color, color_hi, scale=1.0, line_width=2.5):
    gz.scale_basis = scale
    gz.line_width = line_width
    gz.draw_options = {"CLIP", "ANGLE_START_Y"}
    gz.use_draw_value = True
    gz.color = color
    gz.alpha = 0.80
    gz.color_highlight = color_hi
    gz.alpha_highlight = 1.0


class XPBDBONE_GGT_collider_edit(GizmoGroup):
    """Interactive Blender-standard 3D Size / Move / Rotate handles for the selected XPBD Collider."""

    bl_idname = "XPBDBONE_GGT_collider_edit"
    bl_label = "XPBD Collider 3D Edit"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT", "SCALE"}

    @classmethod
    def poll(cls, context):
        arm = getattr(context, "active_object", None)
        if arm is None or arm.type != "ARMATURE" or not hasattr(arm, "xpbd_bone_physics"):
            return False
        sim_pg = arm.xpbd_bone_physics
        if not sim_pg.is_setup or not sim_pg.gizmo_enabled or sim_pg.collider_edit_mode == "OFF":
            return False
        return 0 <= sim_pg.active_collider_index < len(sim_pg.colliders)

    @staticmethod
    def _get_active(context):
        arm = getattr(context, "active_object", None)
        if arm is None or not hasattr(arm, "xpbd_bone_physics"):
            return (None, None, None)
        sim_pg = arm.xpbd_bone_physics
        idx = sim_pg.active_collider_index
        if not (0 <= idx < len(sim_pg.colliders)):
            return (arm, sim_pg, None)
        return (arm, sim_pg, sim_pg.colliders[idx])

    def setup(self, context):
        self._base_loc = Vector((0.0, 0.0, 0.0))
        self._base_quat = Quaternion((1.0, 0.0, 0.0, 0.0))
        self._base_parent_mat = Matrix.Identity(4)
        self._base_origin = Vector((0.0, 0.0, 0.0))
        self._base_rot_mat3 = Matrix.Identity(3)
        self._base_dims = (0.06, 0.25, (0.16, 0.16, 0.10), 0.03)
        self._base_gizmo_scale = 0.12
        self._modal_rot_angles = {"X": 0.0, "Y": 0.0, "Z": 0.0}

        from ..core.manager import SimulationManager

        def _tag(ctx):
            SimulationManager.get_instance().tag_redraw(ctx)

        # Delta-based RGB Scale axis stems (+X Red, +Y Green, +Z Blue, Bevel Yellow)
        def _make_size_handlers(kind_getter):
            def _get():
                _arm, _sim, col = self._get_active(context)
                if col is None:
                    return 0.0
                kind = kind_getter(col)
                return _get_size_metric(col, kind) - _get_base_size_metric(self._base_dims, kind)

            def _set(val):
                _arm, _sim, col = self._get_active(context)
                if col is None:
                    return
                apply_collider_size_delta_drag(col, kind_getter(col), self._base_dims, val)
                _tag(context)

            return _get, _set

        self._sz_specs = [
            ("sz_px", (1, 0, 0), (0.95, 0.25, 0.25), (1.0, 0.58, 0.58), lambda c: "RADIUS" if c.shape_type in ("SPHERE", "CAPSULE") else "BOX_X"),
            ("sz_py", (0, 1, 0), (0.25, 0.90, 0.35), (0.58, 1.0, 0.65), lambda c: "RADIUS" if c.shape_type == "SPHERE" else ("HEIGHT" if c.shape_type == "CAPSULE" else "BOX_Y")),
            ("sz_pz", (0, 0, 1), (0.25, 0.55, 1.0), (0.62, 0.82, 1.0), lambda c: "RADIUS" if c.shape_type in ("SPHERE", "CAPSULE") else "BOX_Z"),
            ("sz_corner", (1, 1, 1), (1.0, 0.85, 0.15), (1.0, 1.0, 0.55), lambda _c: "CORNER"),
        ]
        self._sz_gizmos = []
        for attr, _dir, col_rgb, col_hi, kind_fn in self._sz_specs:
            gz = self.gizmos.new("GIZMO_GT_arrow_3d")
            _configure_arrow_gizmo(gz, col_rgb, col_hi, style="BOX", scale=0.12, length=1.0, line_width=2.5, stem=True)
            g_cb, s_cb = _make_size_handlers(kind_fn)
            gz.target_set_handler("offset", get=g_cb, set=s_cb)
            setattr(self, attr, gz)
            self._sz_gizmos.append(gz)

        # Move axis arrows
        def _make_move_axis_handlers(axis_idx: int):
            def _get():
                arm, _sim, col = self._get_active(context)
                if arm is None or col is None:
                    return 0.0
                xf = compute_collider_world_matrix_simple(arm, col)
                if xf is None:
                    return 0.0
                ax_w = self._base_rot_mat3.col[axis_idx].normalized()
                return float((xf.translation - self._base_origin).dot(ax_w))

            def _set(val):
                _arm, _sim, col = self._get_active(context)
                if col is None:
                    return
                ax_w = self._base_rot_mat3.col[axis_idx].normalized()
                apply_collider_move_drag(col, self._base_loc, self._base_parent_mat, ax_w * float(val))
                _tag(context)

            return _get, _set

        self._mv_axis_gizmos = []
        for attr, axis_idx, col_rgb, col_hi in (
            ("mv_x", 0, (0.95, 0.25, 0.25), (1.0, 0.60, 0.60)),
            ("mv_y", 1, (0.25, 0.90, 0.35), (0.60, 1.0, 0.65)),
            ("mv_z", 2, (0.25, 0.55, 1.0), (0.65, 0.85, 1.0)),
        ):
            gz = self.gizmos.new("GIZMO_GT_arrow_3d")
            _configure_arrow_gizmo(gz, col_rgb, col_hi, style="NORMAL", scale=0.12, length=1.0, line_width=2.5, stem=True)
            g_cb, s_cb = _make_move_axis_handlers(axis_idx)
            gz.target_set_handler("offset", get=g_cb, set=s_cb)
            setattr(self, attr, gz)
            self._mv_axis_gizmos.append(gz)

        # Planar XY / YZ / XZ move handles
        def _make_plane_move_handlers(u_idx: int, v_idx: int, norm_idx: int):
            def _get():
                arm, _sim, col = self._get_active(context)
                if arm is None or col is None:
                    return (0.0, 0.0, 0.0)
                xf = compute_collider_world_matrix_simple(arm, col)
                if xf is None:
                    return (0.0, 0.0, 0.0)
                delta = xf.translation - self._base_origin
                u = self._base_rot_mat3.col[u_idx]
                v = self._base_rot_mat3.col[v_idx]
                return (float(u.dot(delta)), float(v.dot(delta)), 0.0)

            def _set(val):
                _arm, _sim, col = self._get_active(context)
                if col is None:
                    return
                u = self._base_rot_mat3.col[u_idx]
                v = self._base_rot_mat3.col[v_idx]
                n = self._base_rot_mat3.col[norm_idx]
                delta_w = u * float(val[0]) + v * float(val[1]) + n * float(val[2])
                apply_collider_plane_move_drag(col, self._base_loc, self._base_parent_mat, delta_w, n)
                _tag(context)

            return _get, _set

        self._mv_plane_specs = [
            ("mv_xy", "XY", 0, 1, 2, (0.25, 0.55, 1.0), (0.65, 0.85, 1.0)),
            ("mv_yz", "YZ", 1, 2, 0, (0.95, 0.25, 0.25), (1.0, 0.60, 0.60)),
            ("mv_xz", "XZ", 2, 0, 1, (0.25, 0.90, 0.35), (0.60, 1.0, 0.65)),
        ]
        self._mv_plane_gizmos = []
        for attr, _key, u_idx, v_idx, norm_idx, col_rgb, col_hi in self._mv_plane_specs:
            gz = self.gizmos.new("GIZMO_GT_move_3d")
            gz.draw_style = "RING_2D"
            gz.draw_options = {"FILL", "FILL_SELECT"}
            gz.scale_basis = 0.02
            gz.line_width = 1.5
            gz.color = col_rgb
            gz.alpha = 0.55
            gz.color_highlight = col_hi
            gz.alpha_highlight = 0.95
            gz.use_draw_value = True
            gz.matrix_basis = Matrix.Identity(4)
            g_cb, s_cb = _make_plane_move_handlers(u_idx, v_idx, norm_idx)
            gz.target_set_handler("offset", get=g_cb, set=s_cb)
            setattr(self, attr, gz)
            self._mv_plane_gizmos.append(gz)

        # Compact center view-plane free move ring (never blocks axis shafts)
        def _free_get():
            arm, _sim, col = self._get_active(context)
            if arm is None or col is None:
                return (0.0, 0.0, 0.0)
            xf = compute_collider_world_matrix_simple(arm, col)
            return tuple(xf.translation) if xf is not None else (0.0, 0.0, 0.0)

        def _free_set(val):
            _arm, _sim, col = self._get_active(context)
            if col is None:
                return
            delta_w = Vector(val) - self._base_origin
            apply_collider_move_drag(col, self._base_loc, self._base_parent_mat, delta_w)
            _tag(context)

        gz_free = self.gizmos.new("GIZMO_GT_move_3d")
        gz_free.draw_style = "RING_2D"
        gz_free.draw_options = {"ALIGN_VIEW"}
        gz_free.scale_basis = 0.025
        gz_free.line_width = 1.5
        gz_free.color = (1.0, 1.0, 1.0)
        gz_free.alpha = 0.72
        gz_free.color_highlight = (1.0, 0.95, 0.40)
        gz_free.alpha_highlight = 1.0
        gz_free.use_draw_value = True
        gz_free.matrix_basis = Matrix.Identity(4)
        gz_free.target_set_handler("offset", get=_free_get, set=_free_set)
        self.mv_free = gz_free

        # Rotate 3D dials
        def _make_rot_handlers(key: str, axis_vec: Tuple[float, float, float]):
            local_ax = Vector(axis_vec)

            def _get():
                return float(self._modal_rot_angles.get(key, 0.0))

            def _set(val):
                _arm, _sim, col = self._get_active(context)
                if col is None:
                    return
                ang = float(val)
                self._modal_rot_angles[key] = ang
                apply_collider_rotate_drag(col, self._base_quat, local_ax, ang)
                _tag(context)

            return _get, _set

        self._rot_gizmos = []
        for attr, key, ax_v, col_rgb, col_hi in (
            ("rot_x", "X", (1.0, 0.0, 0.0), (0.95, 0.25, 0.25), (1.0, 0.60, 0.60)),
            ("rot_y", "Y", (0.0, 1.0, 0.0), (0.25, 0.90, 0.35), (0.60, 1.0, 0.65)),
            ("rot_z", "Z", (0.0, 0.0, 1.0), (0.25, 0.55, 1.0), (0.65, 0.85, 1.0)),
        ):
            gz = self.gizmos.new("GIZMO_GT_dial_3d")
            _configure_dial_gizmo(gz, col_rgb, col_hi, scale=0.12, line_width=2.5)
            g_cb, s_cb = _make_rot_handlers(key, ax_v)
            gz.target_set_handler("offset", get=g_cb, set=s_cb)
            setattr(self, attr, gz)
            self._rot_gizmos.append(gz)

    def draw_prepare(self, context):
        arm, sim_pg, col = self._get_active(context)
        if arm is None or sim_pg is None or col is None or not sim_pg.gizmo_enabled or sim_pg.collider_edit_mode == "OFF":
            for g in self.gizmos:
                g.hide = True
            return

        from ..core.manager import SimulationManager

        sess = SimulationManager.get_instance().get_session(arm)
        parent_mat = compute_collider_parent_matrix(arm, col, sess=sess)
        col_xf = compute_collider_world_matrix_simple(arm, col, sess=sess)
        if parent_mat is None or col_xf is None:
            for g in self.gizmos:
                g.hide = True
            return

        cur_origin = col_xf.translation
        cur_rot3 = col_xf.to_3x3().normalized()
        sc = col_xf.to_scale()
        ws = max(1e-3, (abs(sc.x) + abs(sc.y) + abs(sc.z)) / 3.0)
        g_scale = compute_collider_gizmo_scale(col, world_scale=ws)

        is_dragging = any(g.is_modal for g in self.gizmos)
        if not is_dragging:
            self._base_loc = Vector(col.offset_location)
            self._base_quat = Euler(col.offset_rotation_euler, "XYZ").to_quaternion()
            self._base_parent_mat = parent_mat.copy()
            self._base_origin = cur_origin.copy()
            self._base_rot_mat3 = cur_rot3.copy()
            self._base_dims = (float(col.radius), float(col.height), tuple(col.box_size), float(col.corner_radius))
            self._base_gizmo_scale = g_scale
            self._modal_rot_angles["X"] = 0.0
            self._modal_rot_angles["Y"] = 0.0
            self._modal_rot_angles["Z"] = 0.0

        eff_scale = self._base_gizmo_scale if is_dragging else g_scale
        mode = sim_pg.collider_edit_mode
        is_all = (mode == "ALL")
        show_size = mode in ("SIZE", "ALL")
        show_move = mode in ("MOVE", "ALL")
        show_planes = (mode == "MOVE")
        show_rot = mode in ("ROTATE", "ALL")

        st = col.shape_type

        sz_basis = (eff_scale * 0.82) if is_all else eff_scale
        for (attr, local_dir, _, _, _), gz in zip(self._sz_specs, self._sz_gizmos):
            if not show_size or st == "PLANE":
                gz.hide = True
                continue
            visible = False
            if st in ("SPHERE", "CAPSULE", "BOX"):
                visible = attr != "sz_corner"
            elif st == "ROUNDED_BOX":
                visible = True
            gz.hide = not visible
            if visible:
                world_dir = cur_rot3 @ Vector(local_dir).normalized()
                is_corner = (attr == "sz_corner")
                if is_corner:
                    gz.scale_basis = sz_basis * 0.78
                    gz.length = 0.80 if is_all else 0.85
                else:
                    gz.scale_basis = sz_basis
                    min_l, max_l = (0.60, 1.05) if is_all else (0.65, 1.85)
                    gz.length = clamp((compute_collider_axis_extent(col, attr) * ws) / max(sz_basis, 1e-4), min_l, max_l)
                gz.matrix_basis = axis_basis_matrix(cur_origin, world_dir)

        mv_basis = eff_scale * (1.18 if is_all else 1.15)
        mv_len = 1.22 if is_all else 1.12
        for idx, gz in enumerate(self._mv_axis_gizmos):
            gz.hide = not show_move
            if show_move:
                anchor = self._base_origin if gz.is_modal else cur_origin
                rot3 = self._base_rot_mat3 if gz.is_modal else cur_rot3
                gz.scale_basis = mv_basis
                gz.length = mv_len
                gz.matrix_basis = axis_basis_matrix(anchor, rot3.col[idx])

        quad_d = 0.42 * mv_basis
        for (_attr, _key, u_idx, v_idx, n_idx, _, _), gz in zip(self._mv_plane_specs, self._mv_plane_gizmos):
            gz.hide = not show_planes
            if show_planes:
                anchor_base = self._base_origin if gz.is_modal else cur_origin
                rot3 = self._base_rot_mat3 if gz.is_modal else cur_rot3
                anchor_plane = anchor_base + (rot3.col[u_idx] + rot3.col[v_idx]) * quad_d
                gz.scale_basis = 0.16 * mv_basis
                gz.matrix_basis = plane_basis_matrix(anchor_plane, rot3.col[u_idx], rot3.col[v_idx], rot3.col[n_idx])

        self.mv_free.hide = not show_move
        self.mv_free.scale_basis = (0.18 if is_all else 0.20) * eff_scale
        self.mv_free.matrix_basis = Matrix.Identity(4)

        rot_scale = eff_scale * (1.12 if is_all else 1.18)
        rot_lw = 2.0 if is_all else 2.5
        for idx, gz in enumerate(self._rot_gizmos):
            gz.hide = not show_rot
            if show_rot:
                anchor = self._base_origin if gz.is_modal else cur_origin
                rot3 = self._base_rot_mat3 if gz.is_modal else cur_rot3
                gz.scale_basis = rot_scale
                gz.line_width = rot_lw
                gz.matrix_basis = axis_basis_matrix(anchor, rot3.col[idx])


class XPBDBONE_GGT_chain_shape_edit(GizmoGroup):
    """Interactive Blender-standard 3D scale stems for the active Chain Group's collision shape."""

    bl_idname = "XPBDBONE_GGT_chain_shape_edit"
    bl_label = "XPBD Chain Shape 3D Edit"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT", "SCALE"}

    @classmethod
    def poll(cls, context):
        arm = getattr(context, "active_object", None)
        if arm is None or arm.type != "ARMATURE" or not hasattr(arm, "xpbd_bone_physics"):
            return False
        sim_pg = arm.xpbd_bone_physics
        return bool(sim_pg.is_setup and sim_pg.gizmo_enabled and sim_pg.shape_edit_3d and sim_pg.active_group_name)

    def setup(self, context):
        self._base_dims = (0.04, (0.08, 0.16, 0.08), 0.006)
        self._base_gizmo_scale = 0.06
        from ..core.manager import SimulationManager

        def _get_gt():
            arm = getattr(context, "active_object", None)
            if arm is None or not hasattr(arm, "xpbd_bone_physics"):
                return None
            return arm.xpbd_bone_physics.group_tuner

        def _make_handlers(kind_fn):
            def _get():
                gt = _get_gt()
                if gt is None:
                    return 0.0
                kind = kind_fn(gt)
                return _get_size_metric(gt, kind) - _get_base_size_metric(
                    (self._base_dims[0], 0.0, self._base_dims[1], self._base_dims[2]),
                    kind,
                )

            def _set(val):
                gt = _get_gt()
                if gt is None:
                    return
                apply_chain_shape_size_delta_drag(gt, kind_fn(gt), self._base_dims, val)
                SimulationManager.get_instance().tag_redraw(context)

            return _get, _set

        self._specs = [
            ("sh_px", (1, 0, 0), (0.95, 0.25, 0.25), (1.0, 0.58, 0.58), lambda g: "RADIUS" if g.shape_type in ("SPHERE", "CAPSULE") else "BOX_X"),
            ("sh_py", (0, 1, 0), (0.25, 0.90, 0.35), (0.58, 1.0, 0.65), lambda g: "RADIUS" if g.shape_type == "SPHERE" else "BOX_Y"),
            ("sh_pz", (0, 0, 1), (0.25, 0.55, 1.0), (0.62, 0.82, 1.0), lambda g: "RADIUS" if g.shape_type in ("SPHERE", "CAPSULE") else "BOX_Z"),
            ("sh_corner", (1, 1, 1), (1.0, 0.85, 0.15), (1.0, 1.0, 0.55), lambda _g: "CORNER"),
        ]
        self._gizmos = []
        for attr, _dir, col_rgb, col_hi, kind_fn in self._specs:
            gz = self.gizmos.new("GIZMO_GT_arrow_3d")
            _configure_arrow_gizmo(gz, col_rgb, col_hi, style="BOX", scale=0.06, length=1.0, line_width=2.5, stem=True)
            g_cb, s_cb = _make_handlers(kind_fn)
            gz.target_set_handler("offset", get=g_cb, set=s_cb)
            setattr(self, attr, gz)
            self._gizmos.append(gz)

    def draw_prepare(self, context):
        arm = getattr(context, "active_object", None)
        if arm is None or arm.type != "ARMATURE" or not hasattr(arm, "xpbd_bone_physics"):
            for g in self._gizmos:
                g.hide = True
            return
        sim_pg = arm.xpbd_bone_physics
        if not sim_pg.is_setup or not sim_pg.gizmo_enabled or not sim_pg.shape_edit_3d:
            for g in self._gizmos:
                g.hide = True
            return

        from ..core.manager import SimulationManager

        sess = SimulationManager.get_instance().get_or_create_session(arm)
        if not sess.ensure_built(arm, preserve_state=True):
            for g in self._gizmos:
                g.hide = True
            return

        info = resolve_active_group_preview_body(context, arm, sess)
        if info is None:
            for g in self._gizmos:
                g.hide = True
            return

        _bidx, pos_w, quat_w, mb = info
        gt = sim_pg.group_tuner
        g_scale = compute_chain_shape_gizmo_scale(gt, mb)
        is_dragging = any(g.is_modal for g in self._gizmos)
        if not is_dragging:
            self._base_dims = (float(gt.radius), tuple(gt.box_size), float(gt.corner_radius))
            self._base_gizmo_scale = g_scale
        eff_scale = self._base_gizmo_scale if is_dragging else g_scale

        st = gt.shape_type
        if st in ("BOX", "ROUNDED_BOX"):
            q_shape = (quat_w @ mb.shape_local_quat_bl).normalized()
        elif st == "CAPSULE":
            q_shape = (quat_w @ quat_from_to(Vector((0.0, 1.0, 0.0)), mb.shape_axis_local)).normalized()
        else:
            q_shape = quat_w
        rot3 = q_shape.to_matrix()

        for (attr, local_dir, _, _, _), gz in zip(self._specs, self._gizmos):
            visible = False
            if st in ("SPHERE", "BOX"):
                visible = attr != "sh_corner"
            elif st == "CAPSULE":
                visible = attr in ("sh_px", "sh_pz")
            elif st == "ROUNDED_BOX":
                visible = True
            gz.hide = not visible
            if visible:
                world_dir = rot3 @ Vector(local_dir).normalized()
                is_corner = (attr == "sh_corner")
                if is_corner:
                    gz.scale_basis = eff_scale * 0.78
                    gz.length = 0.85
                else:
                    gz.scale_basis = eff_scale
                    gz.length = clamp(compute_chain_shape_axis_extent(gt, attr) / max(eff_scale, 1e-4), 0.65, 1.85)
                gz.matrix_basis = axis_basis_matrix(pos_w, world_dir)


CLASSES = (
    XPBDBONE_GGT_collider_edit,
    XPBDBONE_GGT_chain_shape_edit,
)
