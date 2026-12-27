"""Math, quaternion, coordinate space, and curve helpers for XPBD Bone Physics."""

from __future__ import annotations

import math
from typing import Sequence, Tuple

from mathutils import Matrix, Quaternion, Vector


# Pure +90 deg X rotation: maps Godot (+X Left, +Y Up, +Z Fwd) -> Blender (+X Left, -Y Fwd, +Z Up)
# (x, y, z)_godot -> (x, -z, y)_blender
R_GODOT_TO_BLENDER: Matrix = Matrix.Rotation(math.radians(90.0), 3, "X")
Q_GODOT_TO_BLENDER: Quaternion = R_GODOT_TO_BLENDER.to_quaternion().normalized()


def gd_vec_to_bl(v: Sequence[float]) -> Vector:
    """Convert a Godot Y-up Z-forward vector into Blender Z-up (-Y-forward)."""
    return Vector((float(v[0]), -float(v[2]), float(v[1])))


def bl_quat_to_xpbd(q: Quaternion) -> Tuple[float, float, float, float]:
    """Convert Blender (w, x, y, z) quaternion to XPBD (x, y, z, w)."""
    qn = q.normalized()
    return (float(qn.x), float(qn.y), float(qn.z), float(qn.w))


def xpbd_quat_to_bl(q_xyzw: Sequence[float]) -> Quaternion:
    """Convert XPBD (x, y, z, w) quaternion to Blender (w, x, y, z)."""
    q = Quaternion((float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])))
    if q.dot(q) < 1e-12:
        return Quaternion((1.0, 0.0, 0.0, 0.0))
    return q.normalized()


def normalize_safe(v: Vector, fallback: Vector = Vector((0.0, 1.0, 0.0))) -> Vector:
    """Safely normalize a Vector, returning fallback if near-zero."""
    if v.length_squared > 1e-12:
        return v.normalized()
    return fallback.copy()


def quat_from_to(v_from: Vector, v_to: Vector) -> Quaternion:
    """Shortest-arc rotation quaternion from v_from to v_to with 180-deg safety."""
    u = normalize_safe(v_from, Vector((0.0, 1.0, 0.0)))
    v = normalize_safe(v_to, Vector((0.0, 1.0, 0.0)))
    d = max(-1.0, min(1.0, u.dot(v)))
    if d > 0.99999:
        return Quaternion((1.0, 0.0, 0.0, 0.0))
    if d < -0.99999:
        ortho = Vector((1.0, 0.0, 0.0)) if abs(u.x) < 0.8 else Vector((0.0, 1.0, 0.0))
        axis = normalize_safe(u.cross(ortho), Vector((0.0, 0.0, 1.0)))
        return Quaternion(axis, math.pi).normalized()
    c = u.cross(v)
    return Quaternion((1.0 + d, c.x, c.y, c.z)).normalized()


def make_basis_from_cols(x_col: Vector, y_col: Vector, z_col: Vector) -> Matrix:
    """Construct an orthonormal right-handed 3x3 Matrix whose columns are x_col, y_col, z_col."""
    y = normalize_safe(y_col, Vector((0.0, 1.0, 0.0)))
    x_ortho = x_col - y * x_col.dot(y)
    if x_ortho.length_squared < 1e-10:
        fb = Vector((1.0, 0.0, 0.0)) if abs(y.x) < 0.8 else Vector((0.0, 0.0, 1.0))
        x_ortho = fb - y * fb.dot(y)
    x = normalize_safe(x_ortho, Vector((1.0, 0.0, 0.0)))
    z = normalize_safe(x.cross(y), Vector((0.0, 0.0, 1.0)))
    x = normalize_safe(y.cross(z), Vector((1.0, 0.0, 0.0)))
    return Matrix((x, y, z)).transposed()


def make_hinge_frame(hinge_axis_w: Vector, bone_dir_w: Vector) -> Quaternion:
    """Construct hinge joint frame (+X = hinge axis, +Y = bone dir) matching C++ make_hinge_world_frame."""
    x = normalize_safe(hinge_axis_w, Vector((1.0, 0.0, 0.0)))
    y_proj = bone_dir_w - x * bone_dir_w.dot(x)
    if y_proj.length_squared < 1e-6:
        ortho = Vector((1.0, 0.0, 0.0)) if abs(x.x) < 0.8 else Vector((0.0, 1.0, 0.0))
        y_proj = x.cross(ortho)
    y = normalize_safe(y_proj, Vector((0.0, 1.0, 0.0)))
    z = normalize_safe(x.cross(y), Vector((0.0, 0.0, 1.0)))
    return make_basis_from_cols(x, y, z).to_quaternion().normalized()


def stiffness_to_compliance(stiffness: float) -> float:
    """Exact port of XPBDBoneChainConfig::stiffness_to_compliance."""
    s = max(0.0, min(1.0, float(stiffness)))
    if s <= 0.0001:
        return 1e9
    if s >= 0.9999:
        return 0.0
    return 0.5 * (10.0 ** (-4.5 * s))


_POSE_STIFFNESS_SCALE: float = 0.40


def pose_stiffness_to_compliance(stiffness: float) -> float:
    """Perceptually linearized mapping from Pose Stiffness [0, 1] to angular XPBD compliance.

    Uses the continuous rational/log-odds law:
        alpha(s) = 0.40 * (1 - s)^2 / s
    Approaches +inf smoothly as s -> 0 and 0 smoothly as s -> 1, removing the
    0..0.1 jump and spreading usable stiffness linearly across 0..1.
    Values >= 1.0 saturate pairwise compliance at 0.0; overdrive above 1.0 is
    handled by pose_stiffness_to_root_compliance().
    """
    s = max(0.0, min(1.0, float(stiffness)))
    if s <= 0.0001:
        return 1e9
    if s >= 0.9999:
        return 0.0
    one_minus_s = 1.0 - s
    return _POSE_STIFFNESS_SCALE * (one_minus_s * one_minus_s) / s


def compliance_to_pose_stiffness(compliance: float) -> float:
    """Exact closed-form inverse of pose_stiffness_to_compliance(s)."""
    c = float(compliance)
    if c >= 1e8:
        return 0.0
    if c <= 0.0:
        return 1.0
    r = c / _POSE_STIFFNESS_SCALE
    return max(0.0, min(1.0, 0.5 * ((2.0 + r) - math.sqrt(r * (r + 4.0)))))


POSE_STIFFNESS_OVERDRIVE_MAX: float = 3.0
_POSE_STIFFNESS_ROOT_SCALE: float = 0.50


def pose_stiffness_overdrive_factor(stiffness: float) -> float:
    """Normalized overdrive factor u in [0, 1] for Pose Stiffness > 1.0 (1.0 -> 0, 3.0+ -> 1)."""
    s = float(stiffness)
    if s <= 1.0001:
        return 0.0
    span = max(1e-6, POSE_STIFFNESS_OVERDRIVE_MAX - 1.0)
    return clamp((s - 1.0) / span, 0.0, 1.0)


def pose_stiffness_to_root_compliance(stiffness: float) -> float:
    """Smooth angular compliance for Root-Anchor Overdrive PoseDrive when Pose Stiffness > 1.0.

    Returns 1e9 (inactive) for s <= 1.0 so [0, 1] stays bit-for-bit identical to pairwise beta.2,
    then transitions smoothly from +inf down to 0.0 across (1.0, POSE_STIFFNESS_OVERDRIVE_MAX].
    """
    u = pose_stiffness_overdrive_factor(stiffness)
    if u <= 0.0001:
        return 1e9
    if u >= 0.9999:
        return 0.0
    one_minus_u = 1.0 - u
    return _POSE_STIFFNESS_ROOT_SCALE * (one_minus_u * one_minus_u) / u


def axis_mode_to_vec(axis_mode: str) -> Vector:
    """Convert bone_axis enum string to local unit Vector."""
    mapping = {
        "PLUS_Y": Vector((0.0, 1.0, 0.0)),
        "MINUS_Y": Vector((0.0, -1.0, 0.0)),
        "PLUS_X": Vector((1.0, 0.0, 0.0)),
        "MINUS_X": Vector((-1.0, 0.0, 0.0)),
        "PLUS_Z": Vector((0.0, 0.0, 1.0)),
        "MINUS_Z": Vector((0.0, 0.0, -1.0)),
    }
    return mapping.get(axis_mode, Vector((0.0, 1.0, 0.0))).copy()


def sample_curve4(curve_pg, t: float, min_val: float = 0.0) -> float:
    """Evaluate a 4-point piecewise-linear XPBDBONE_PG_Curve4 profile at normalized depth t in [0, 1]."""
    if curve_pg is None or not getattr(curve_pg, "enabled", False):
        return 1.0
    u = max(0.0, min(1.0, float(t)))
    t1 = max(0.001, min(0.998, float(curve_pg.t1)))
    t2 = max(t1 + 0.001, min(0.999, float(curve_pg.t2)))
    pts = (
        (0.0, float(curve_pg.p0)),
        (t1, float(curve_pg.p1)),
        (t2, float(curve_pg.p2)),
        (1.0, float(curve_pg.p3)),
    )
    for i in range(3):
        ta, va = pts[i]
        tb, vb = pts[i + 1]
        if u <= tb or i == 2:
            span = max(1e-6, tb - ta)
            frac = max(0.0, min(1.0, (u - ta) / span))
            val = va + (vb - va) * frac
            return max(min_val, val)
    return max(min_val, float(curve_pg.p3))


def clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def extract_loc_rot_no_scale(mat: Matrix) -> Tuple[Vector, Quaternion]:
    """Return translation and normalized rotation quaternion from a 4x4 transform matrix."""
    loc, rot, _ = mat.decompose()
    return loc.copy(), rot.normalized()


def matrix_from_loc_rot_scale(loc: Vector, rot: Quaternion, scale: Vector) -> Matrix:
    """Build 4x4 TRS matrix cleanly."""
    return Matrix.LocRotScale(loc, rot.normalized(), scale)
