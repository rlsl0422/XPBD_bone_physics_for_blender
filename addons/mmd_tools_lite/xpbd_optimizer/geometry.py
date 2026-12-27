"""Pure-Python analytical SDF, multi-probe sampling, and joint-limit math for XPBD optimization.

Zero dependency on bpy, mathutils, or mmd_tools_lite so this package can be moved
verbatim into xpbd_bone_physics or another Blender add-on.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

Vec3 = tuple[float, float, float]
QuatWXYZ = tuple[float, float, float, float]


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def percentile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    qc = clamp(float(q), 0.0, 1.0)
    idx = qc * (n - 1)
    lo = int(math.floor(idx))
    hi = min(n - 1, lo + 1)
    frac = idx - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_len_sq(a: Vec3) -> float:
    return a[0] * a[0] + a[1] * a[1] + a[2] * a[2]


def v_len(a: Vec3) -> float:
    return math.sqrt(v_len_sq(a))


def v_norm(a: Vec3, fallback: Vec3 = (0.0, 1.0, 0.0)) -> Vec3:
    n = v_len(a)
    if n < 1e-12:
        return fallback
    inv = 1.0 / n
    return (a[0] * inv, a[1] * inv, a[2] * inv)


def q_norm(q: QuatWXYZ) -> QuatWXYZ:
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    inv = 1.0 / n
    return (q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv)


def q_conj(q: QuatWXYZ) -> QuatWXYZ:
    return (q[0], -q[1], -q[2], -q[3])


def q_mul(a: QuatWXYZ, b: QuatWXYZ) -> QuatWXYZ:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def q_rot(q: QuatWXYZ, v: Vec3) -> Vec3:
    """Rotate vector v by unit quaternion q (w, x, y, z)."""
    qw, qx, qy, qz = q_norm(q)
    tx = 2.0 * (qy * v[2] - qz * v[1])
    ty = 2.0 * (qz * v[0] - qx * v[2])
    tz = 2.0 * (qx * v[1] - qy * v[0])
    return (
        v[0] + qw * tx + (qy * tz - qz * ty),
        v[1] + qw * ty + (qz * tx - qx * tz),
        v[2] + qw * tz + (qx * ty - qy * tx),
    )


def q_inv_rot(q: QuatWXYZ, v: Vec3) -> Vec3:
    """Rotate vector v by conjugate (inverse) of unit quaternion q (w, x, y, z)."""
    return q_rot(q_conj(q), v)


@dataclass
class ColliderState:
    index: int
    name: str
    bone_name: str
    shape_type: str  # SPHERE / CAPSULE / BOX / ROUNDED_BOX / PLANE
    collision_layer: int
    center: Vec3
    quat: QuatWXYZ  # Armature-space orientation (CAPSULE axis = local +Y, PLANE normal = local +Y)
    radius: float
    height: float
    box_size: Vec3  # (wx, hy, dz)
    corner_radius: float = 0.0
    enabled: bool = True

    # Anatomical optimization bounds (populated from mesh envelope or conservative defaults)
    orig_center: Vec3 = (0.0, 0.0, 0.0)
    min_radius: float = 0.012
    max_radius: float = 0.25
    min_height: float = 0.024
    max_height: float = 0.80
    min_box: Vec3 = (0.02, 0.02, 0.02)
    max_box: Vec3 = (0.40, 0.40, 0.40)
    max_shift: float = 0.025


@dataclass
class DynamicBodySample:
    body_idx: int
    chain_idx: int
    bone_name: str
    group_name: str
    depth_t: float
    chain_len: int
    shape_type: str  # CAPSULE / SPHERE / BOX / ROUNDED_BOX
    center: Vec3
    quat: QuatWXYZ
    shape_local_quat: QuatWXYZ
    axis_local: Vec3
    radius: float
    half_length: float
    box_half_extents: Vec3
    corner_radius: float
    collision_layer: int
    collision_mask: int
    self_collision: bool


def collider_sdf_and_local_grad(col: ColliderState, pt_arm: Vec3) -> tuple[float, Vec3, Vec3]:
    """Exact signed distance, outward local normal, and local point for collider in Armature space."""
    lp = q_inv_rot(col.quat, v_sub(pt_arm, col.center))
    st = col.shape_type

    if st == "SPHERE":
        d = v_len(lp)
        n = (lp[0] / d, lp[1] / d, lp[2] / d) if d > 1e-8 else (0.0, 1.0, 0.0)
        return (d - col.radius, n, lp)

    if st == "CAPSULE":
        r = max(1e-4, col.radius)
        h = max(r * 2.0, col.height)
        half_cyl = max(0.0, h * 0.5 - r)
        cy = clamp(lp[1], -half_cyl, half_cyl)
        dvec = (lp[0], lp[1] - cy, lp[2])
        d = v_len(dvec)
        if d > 1e-8:
            n = (dvec[0] / d, dvec[1] / d, dvec[2] / d)
        else:
            # Degenerate point on axis: push radially outward or along +Y near cap
            if half_cyl > 1e-6 and abs(lp[1]) >= half_cyl - 1e-6:
                n = (0.0, 1.0 if lp[1] >= 0.0 else -1.0, 0.0)
            else:
                n = (0.0, 0.0, 1.0)
        return (d - r, n, lp)

    if st == "PLANE":
        return (lp[1], (0.0, 1.0, 0.0), lp)

    # BOX / ROUNDED_BOX
    hx = max(1e-4, col.box_size[0] * 0.5)
    hy = max(1e-4, col.box_size[1] * 0.5)
    hz = max(1e-4, col.box_size[2] * 0.5)
    cr = clamp(col.corner_radius, 0.0, min(hx, hy, hz)) if st == "ROUNDED_BOX" else 0.0
    ix = hx - cr
    iy = hy - cr
    iz = hz - cr

    qx = abs(lp[0]) - ix
    qy = abs(lp[1]) - iy
    qz = abs(lp[2]) - iz

    ox = max(qx, 0.0)
    oy = max(qy, 0.0)
    oz = max(qz, 0.0)
    out_len = math.sqrt(ox * ox + oy * oy + oz * oz)
    inside_d = min(max(qx, qy, qz), 0.0)
    sd = out_len + inside_d - cr

    if out_len > 1e-8:
        sx = 1.0 if lp[0] >= 0.0 else -1.0
        sy = 1.0 if lp[1] >= 0.0 else -1.0
        sz = 1.0 if lp[2] >= 0.0 else -1.0
        n = (sx * ox / out_len, sy * oy / out_len, sz * oz / out_len)
    else:
        # Interior point: push out along face with smallest penetration margin
        if qx >= qy and qx >= qz:
            n = (1.0 if lp[0] >= 0.0 else -1.0, 0.0, 0.0)
        elif qy >= qx and qy >= qz:
            n = (0.0, 1.0 if lp[1] >= 0.0 else -1.0, 0.0)
        else:
            n = (0.0, 0.0, 1.0 if lp[2] >= 0.0 else -1.0)
    return (sd, n, lp)


def sample_body_probes(body: DynamicBodySample) -> list[tuple[Vec3, float]]:
    """Return [(pos_arm, probe_radius), ...] covering the real collision volume of a dynamic body."""
    st = body.shape_type
    if st == "SPHERE":
        return [(body.center, max(1e-4, body.radius))]

    if st == "CAPSULE":
        r = max(1e-4, body.radius)
        hl = max(0.0, body.half_length)
        if hl <= 1e-5:
            return [(body.center, r)]
        axis_arm = q_norm(body.quat)
        dir_arm = v_norm(q_rot(axis_arm, body.axis_local), (0.0, 0.0, -1.0))
        off = v_scale(dir_arm, hl)
        return [
            (body.center, r),
            (v_add(body.center, off), r),
            (v_sub(body.center, off), r),
        ]

    # BOX / ROUNDED_BOX
    hx = max(1e-4, body.box_half_extents[0])
    hy = max(1e-4, body.box_half_extents[1])
    hz = max(1e-4, body.box_half_extents[2])
    min_h = min(hx, hy, hz)
    if st == "ROUNDED_BOX" and body.corner_radius > 0.001:
        ir = clamp(body.corner_radius, 0.001, min_h)
    else:
        ir = min_h

    dx = max(0.0, hx - ir)
    dy = max(0.0, hy - ir)
    dz = max(0.0, hz - ir)
    q_sh = q_norm(q_mul(body.quat, body.shape_local_quat))

    local_pts: list[Vec3] = [(0.0, 0.0, 0.0)]
    if dx > 1e-5:
        local_pts.extend([(-dx, 0.0, 0.0), (dx, 0.0, 0.0)])
    if dy > 1e-5:
        local_pts.extend([(0.0, -dy, 0.0), (0.0, dy, 0.0)])
    if dz > 1e-5:
        local_pts.extend([(0.0, 0.0, -dz), (0.0, 0.0, dz)])
    if dx > 1e-5 or dy > 1e-5 or dz > 1e-5:
        sx_vals = (-dx, dx) if dx > 1e-5 else (0.0,)
        sy_vals = (-dy, dy) if dy > 1e-5 else (0.0,)
        sz_vals = (-dz, dz) if dz > 1e-5 else (0.0,)
        for sx in sx_vals:
            for sy in sy_vals:
                for sz in sz_vals:
                    if (sx != 0.0) + (sy != 0.0) + (sz != 0.0) >= 2:
                        local_pts.append((sx, sy, sz))

    # Deduplicate any overlapping corner probes when one extent is ~0
    probes: list[tuple[Vec3, float]] = []
    for lp in local_pts:
        probes.append((v_add(body.center, q_rot(q_sh, lp)), ir))
    return probes


def body_bounding_radius(body: DynamicBodySample) -> float:
    if body.shape_type == "SPHERE":
        return max(1e-4, body.radius)
    if body.shape_type == "CAPSULE":
        return max(1e-4, body.half_length + body.radius)
    hx, hy, hz = body.box_half_extents
    return math.sqrt(hx * hx + hy * hy + hz * hz)


def body_collider_penetration(
    body: DynamicBodySample,
    col: ColliderState,
    margin: float = 0.0025,
) -> tuple[float, Vec3, Vec3]:
    """Return (max_penetration, worst_local_normal, worst_local_pos) for body against col."""
    max_pen = 0.0
    worst_n: Vec3 = (0.0, 0.0, 0.0)
    worst_lp: Vec3 = (0.0, 0.0, 0.0)
    for p_arm, pr in sample_body_probes(body):
        sd, loc_n, loc_p = collider_sdf_and_local_grad(col, p_arm)
        pen = pr + margin - sd
        if pen > max_pen:
            max_pen = pen
            worst_n = loc_n
            worst_lp = loc_p
    return (max_pen, worst_n, worst_lp)


def body_body_penetration(
    a: DynamicBodySample,
    b: DynamicBodySample,
    margin: float = 0.0015,
) -> float:
    """Fast bounding-sphere reject + multi-probe overlap query between two dynamic bodies."""
    ra_b = body_bounding_radius(a)
    rb_b = body_bounding_radius(b)
    thresh_sq = (ra_b + rb_b + margin) ** 2
    if v_len_sq(v_sub(a.center, b.center)) > thresh_sq:
        return 0.0

    probes_a = sample_body_probes(a)
    probes_b = sample_body_probes(b)
    max_pen = 0.0
    for pa, ra in probes_a:
        for pb, rb in probes_b:
            sum_r = ra + rb + margin
            d_sq = v_len_sq(v_sub(pa, pb))
            if d_sq < sum_r * sum_r:
                pen = sum_r - math.sqrt(d_sq)
                if pen > max_pen:
                    max_pen = pen
    return max_pen


def body_collider_min_sdf(body: DynamicBodySample, col: ColliderState) -> float:
    """Minimum surface-to-surface signed distance between body probes and col."""
    best = 1e9
    for p_arm, pr in sample_body_probes(body):
        sd, _ln, _lp = collider_sdf_and_local_grad(col, p_arm)
        gap = sd - pr
        if gap < best:
            best = gap
    return best


def compute_collider_mesh_bounds(
    col: ColliderState,
    verts_arm: Iterable[Vec3],
    model_scale: float,
) -> None:
    """Populate anatomical min/max bounds and trim excessive capsule axial overhang."""
    s = clamp(float(model_scale), 0.35, 3.0)
    col.orig_center = col.center
    name_low = col.name.lower()
    bone_low = col.bone_name.lower()
    comb = f"{name_low} {bone_low}"

    is_head = "head" in comb or "spine.006" in comb
    is_torso = any(k in comb for k in ("chest", "torso", "pelvis", "spine.001", "spine.002", "spine.003", "hips")) or (
        bone_low.endswith("def-spine")
    )
    is_guard = "guard" in comb or col.collision_layer == 2
    is_neck = "neck" in comb or "spine.004" in comb or "spine.005" in comb
    is_shoulder = "shoulder" in comb
    is_thigh = "thigh" in comb
    is_hand = "hand" in comb

    col.max_shift = 0.030 * s if is_guard else (0.024 * s if is_head else (0.018 * s if is_torso else 0.014 * s))

    pts = list(verts_arm)
    local_pts = [q_inv_rot(col.quat, v_sub(p, col.center)) for p in pts] if pts else []

    if col.shape_type == "SPHERE":
        hard_min = 0.062 * s if is_head else (0.015 * s)
        if len(local_pts) >= 16:
            dists = sorted(v_len(lp) for lp in local_pts)
            mesh_r = percentile(dists, 0.55)
            col.min_radius = clamp(max(hard_min, min(col.radius * 0.78, mesh_r * 0.70)), hard_min, col.radius)
            col.max_radius = max(col.radius * 1.15, mesh_r * 1.15)
        else:
            col.min_radius = min(col.radius, max(hard_min, col.radius * 0.72))
            col.max_radius = max(col.radius * 1.15, hard_min * 1.2)
        return

    if col.shape_type == "CAPSULE":
        if is_head:
            hard_min_r = 0.056 * s
        elif is_thigh:
            hard_min_r = 0.032 * s
        elif is_neck:
            hard_min_r = 0.020 * s
        elif is_hand:
            hard_min_r = 0.014 * s
        else:
            hard_min_r = 0.016 * s

        if len(local_pts) >= 12:
            # Measure axial extent along local +Y and trim excessive end-cap overhang
            ys = sorted(lp[1] for lp in local_pts)
            y_lo = percentile(ys, 0.05)
            y_hi = percentile(ys, 0.95)
            mesh_span = max(0.02 * s, y_hi - y_lo)

            # Filter radial points inside the axial band
            pad = 0.015 * s
            rad_vals = sorted(
                math.hypot(lp[0], lp[2])
                for lp in local_pts
                if (y_lo - pad) <= lp[1] <= (y_hi + pad)
            )
            if len(rad_vals) >= 10:
                mesh_r = percentile(rad_vals, 0.50)
                col.min_radius = clamp(max(hard_min_r, min(col.radius * 0.72, mesh_r * 0.68)), hard_min_r, col.radius)
                col.max_radius = max(col.radius * 1.15, mesh_r * 1.15)
            else:
                col.min_radius = min(col.radius, max(hard_min_r, col.radius * 0.70))
                col.max_radius = col.radius * 1.15

            # Trim shoulder/limb end-cap overhang when mesh span is clearly shorter than capsule height
            target_max_h = mesh_span + (0.45 * col.radius if is_shoulder else 0.90 * col.radius)
            if is_shoulder and col.height > target_max_h:
                col.height = max(col.radius * 2.0, target_max_h)
            elif col.height > mesh_span + 1.40 * col.radius:
                col.height = max(col.radius * 2.0, mesh_span + 1.10 * col.radius)

            col.min_height = max(col.min_radius * 2.0, min(col.height * 0.68, mesh_span * 0.72))
            col.max_height = max(col.height * 1.15, mesh_span * 1.15)
        else:
            col.min_radius = min(col.radius, max(hard_min_r, col.radius * 0.68))
            col.max_radius = col.radius * 1.15
            col.min_height = max(col.min_radius * 2.0, col.height * 0.65)
            col.max_height = col.height * 1.15
        return

    # BOX / ROUNDED_BOX
    wx, hy, dz = col.box_size
    if is_guard:
        min_wx = max(0.050 * s, wx * 0.50)
        min_hy = max(0.050 * s, hy * 0.55)
        min_dz = max(0.018 * s, dz * 0.45)
    elif is_torso:
        min_wx = max(0.085 * s, wx * 0.65)
        min_hy = max(0.060 * s, hy * 0.72)
        min_dz = max(0.060 * s, dz * 0.65)
    else:
        min_wx = max(0.025 * s, wx * 0.65)
        min_hy = max(0.025 * s, hy * 0.65)
        min_dz = max(0.025 * s, dz * 0.65)

    if len(local_pts) >= 20 and not is_guard:
        xs = sorted(lp[0] for lp in local_pts)
        ys = sorted(lp[1] for lp in local_pts)
        zs = sorted(lp[2] for lp in local_pts)
        mw = max(0.04 * s, percentile(xs, 0.90) - percentile(xs, 0.10))
        mh = max(0.04 * s, percentile(ys, 0.90) - percentile(ys, 0.10))
        md = max(0.04 * s, percentile(zs, 0.90) - percentile(zs, 0.10))
        col.min_box = (
            min(wx, max(min_wx, mw * 0.65)),
            min(hy, max(min_hy, mh * 0.68)),
            min(dz, max(min_dz, md * 0.65)),
        )
        col.max_box = (max(wx * 1.15, mw * 1.15), max(hy * 1.15, mh * 1.15), max(dz * 1.15, md * 1.15))
    else:
        col.min_box = (min(wx, min_wx), min(hy, min_hy), min(dz, min_dz))
        col.max_box = (wx * 1.15, hy * 1.15, dz * 1.15)


def compute_algorithmic_joint_limits(
    group_category: str,
    chain_len: int,
    avg_seg_len: float,
    min_collider_clearance: float,
    neighbor_spacing: float | None = None,
    is_radial: bool = False,
) -> tuple[float, float, float, float]:
    """Compute healthy (swing_x_deg, swing_z_deg, twist_min_deg, twist_max_deg) from geometry + role."""
    len_factor = clamp(1.0 / (max(1, chain_len) ** 0.30), 0.58, 1.05)

    # Gentle moderation when resting right next to static colliders to reduce high-speed tunneling
    if min_collider_clearance < 0.015:
        t = clamp(min_collider_clearance / 0.015, 0.0, 1.0)
        clr_f = 0.82 + 0.18 * t
    else:
        clr_f = 1.0

    cat = group_category.upper()
    if cat in ("TWINTAILS", "HAIR"):
        sx = clamp(56.0 * len_factor * clr_f, 34.0, 64.0)
        sz = clamp(52.0 * len_factor * clr_f, 32.0, 60.0)
        tw = 18.0
    elif cat in ("BANGS", "SIDE_HAIR", "BACK_HAIR"):
        sx = clamp(34.0 * len_factor * clr_f, 22.0, 42.0)
        sz = clamp(30.0 * len_factor * clr_f, 20.0, 38.0)
        tw = 12.0
    elif cat in ("SKIRT", "CAPE", "SLEEVE"):
        # XPBD RADIAL frame: swing_x tilts radially outward/inward, swing_z tilts tangentially
        sx = clamp(68.0 * len_factor, 52.0, 76.0)
        if neighbor_spacing is not None and neighbor_spacing > 1e-4 and avg_seg_len > 1e-4:
            geom_z = math.degrees(math.atan2(0.75 * neighbor_spacing, avg_seg_len))
            sz_raw = 0.5 * geom_z + 0.5 * 40.0
        else:
            sz_raw = 40.0 if is_radial else 42.0
        sz = clamp(sz_raw, 30.0, 48.0)
        tw = 16.0
    elif cat == "CHEST":
        seg_scale = clamp(0.065 / max(0.035, avg_seg_len), 0.75, 1.20)
        sx = clamp(20.0 * seg_scale, 14.0, 26.0)
        sz = clamp(18.0 * seg_scale, 12.0, 24.0)
        tw = 8.0
    elif cat in ("TIE", "RIBBON"):
        sx = clamp(65.0 * len_factor, 42.0, 74.0)
        sz = clamp(38.0 * len_factor, 24.0, 46.0)
        tw = 15.0
    elif cat in ("TAIL", "EARS", "WINGS"):
        sx = clamp(48.0 * len_factor, 28.0, 56.0)
        sz = clamp(44.0 * len_factor, 26.0, 52.0)
        tw = 20.0
    else:
        sx = clamp(45.0 * len_factor, 26.0, 54.0)
        sz = clamp(40.0 * len_factor, 24.0, 48.0)
        tw = 15.0

    return (round(sx, 2), round(sz, 2), round(-tw, 2), round(tw, 2))
