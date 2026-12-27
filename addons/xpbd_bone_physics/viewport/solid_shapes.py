"""Solid / shaded GPU mesh renderer for XPBD collision shapes (Sphere, Capsule, Box, RoundedBox, Plane)."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np


_TAN_PI_8 = math.tan(math.pi / 8.0)  # 0.41421356237309503

# Six right-handed face frames (u, v, n) with u x v = n.
_CUBE_FACE_FRAMES = (
    ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),    # +X
    ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)),   # -X
    ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),    # +Y
    ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),   # -Y
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),    # +Z
    ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),   # -Z
)


def _build_box_template() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """24 vertices / 12 triangles unit half-extent box with flat face normals."""
    pos = []
    nor = []
    idx = []
    corners_uv = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
    for u, v, n in _CUBE_FACE_FRAMES:
        base = len(pos)
        for cu, cv in corners_uv:
            pos.append((
                u[0] * cu + v[0] * cv + n[0],
                u[1] * cu + v[1] * cv + n[1],
                u[2] * cu + v[2] * cv + n[2],
            ))
            nor.append(n)
        idx.append((base + 0, base + 1, base + 2))
        idx.append((base + 0, base + 2, base + 3))
    return (
        np.array(pos, dtype=np.float32),
        np.array(nor, dtype=np.float32),
        np.array(idx, dtype=np.uint32),
    )


def _build_sphere_template() -> Tuple[np.ndarray, np.ndarray]:
    """Cube-sphere unit normals (k=2 equal-angle tangent grid) and outward CCW triangle indices."""
    samples = (-1.0, -_TAN_PI_8, 0.0, _TAN_PI_8, 1.0)
    m = len(samples)
    nor = []
    idx = []
    for u, v, n in _CUBE_FACE_FRAMES:
        base = len(nor)
        for sv in samples:
            for su in samples:
                px = u[0] * su + v[0] * sv + n[0]
                py = u[1] * su + v[1] * sv + n[1]
                pz = u[2] * su + v[2] * sv + n[2]
                inv_l = 1.0 / math.sqrt(px * px + py * py + pz * pz)
                nor.append((px * inv_l, py * inv_l, pz * inv_l))
        for j in range(m - 1):
            row0 = base + j * m
            row1 = row0 + m
            for i in range(m - 1):
                a = row0 + i
                b = row0 + i + 1
                c = row1 + i + 1
                d = row1 + i
                idx.append((a, b, c))
                idx.append((a, c, d))
    return (
        np.array(nor, dtype=np.float32),
        np.array(idx, dtype=np.uint32),
    )


def _build_rounded_box_template() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cube-sphere octant grid template with explicit core corner signs and unit normals."""
    samples = (
        (-1.0, -1.0),
        (-_TAN_PI_8, -1.0),
        (-0.0, -1.0),
        (0.0, 1.0),
        (_TAN_PI_8, 1.0),
        (1.0, 1.0),
    )
    m = len(samples)
    sgn = []
    nor = []
    idx = []
    for u, v, n in _CUBE_FACE_FRAMES:
        base = len(nor)
        for tv, t_sign in samples:
            for su, s_sign in samples:
                px = u[0] * su + v[0] * tv + n[0]
                py = u[1] * su + v[1] * tv + n[1]
                pz = u[2] * su + v[2] * tv + n[2]
                inv_l = 1.0 / math.sqrt(px * px + py * py + pz * pz)
                nor.append((px * inv_l, py * inv_l, pz * inv_l))
                sgn.append((
                    u[0] * s_sign + v[0] * t_sign + n[0],
                    u[1] * s_sign + v[1] * t_sign + n[1],
                    u[2] * s_sign + v[2] * t_sign + n[2],
                ))
        for j in range(m - 1):
            row0 = base + j * m
            row1 = row0 + m
            for i in range(m - 1):
                a = row0 + i
                b = row0 + i + 1
                c = row1 + i + 1
                d = row1 + i
                idx.append((a, b, c))
                idx.append((a, c, d))
    return (
        np.array(sgn, dtype=np.float32),
        np.array(nor, dtype=np.float32),
        np.array(idx, dtype=np.uint32),
    )


def _build_capsule_template(segs: int = 12, cap_rings: int = 3) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Capsule along local +Y storing unit normals, Y hemisphere sign (-1/+1), and outward CCW triangles."""
    rings = []
    # Bottom hemisphere: pole (-pi/2) up to bottom equator (0)
    for k in range(cap_rings + 1):
        lat = -0.5 * math.pi + (0.5 * math.pi * k) / cap_rings
        rings.append((lat, -1.0))
    # Top hemisphere: top equator (0) up to pole (+pi/2)
    for k in range(cap_rings + 1):
        lat = (0.5 * math.pi * k) / cap_rings
        rings.append((lat, 1.0))

    nor = []
    sgn_y = []
    n_rings = len(rings)
    for lat, sy in rings:
        cl = math.cos(lat)
        sl = math.sin(lat)
        for s in range(segs):
            th = (2.0 * math.pi * s) / segs
            nor.append((cl * math.cos(th), sl, cl * math.sin(th)))
            sgn_y.append(sy)

    idx = []
    for r in range(n_rings - 1):
        row0 = r * segs
        row1 = (r + 1) * segs
        for s in range(segs):
            s_next = (s + 1) % segs
            a = row0 + s
            b = row1 + s
            c = row1 + s_next
            d = row0 + s_next
            # d_lat x d_theta points strictly outward for rings increasing in lat and s increasing in theta.
            if r > 0:
                idx.append((a, b, c))
            if r < n_rings - 2:
                idx.append((a, c, d))

    return (
        np.array(nor, dtype=np.float32),
        np.array(sgn_y, dtype=np.float32),
        np.array(idx, dtype=np.uint32),
    )


def _build_plane_template(half_size: float = 0.8) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Double-sided local X-Z quad with +Y and -Y faces so back-face culling stays clean."""
    h = float(half_size)
    pos = np.array([
        (-h, 0.0, -h), (-h, 0.0, h), (h, 0.0, h), (h, 0.0, -h),
        (-h, 0.0, -h), (-h, 0.0, h), (h, 0.0, h), (h, 0.0, -h),
    ], dtype=np.float32)
    nor = np.array([
        (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.0, 0.0),
        (0.0, -1.0, 0.0), (0.0, -1.0, 0.0), (0.0, -1.0, 0.0), (0.0, -1.0, 0.0),
    ], dtype=np.float32)
    idx = np.array([
        (0, 1, 2), (0, 2, 3),
        (4, 6, 5), (4, 7, 6),
    ], dtype=np.uint32)
    return pos, nor, idx


_BOX_POS, _BOX_NOR, _BOX_IDX = _build_box_template()
_SPHERE_NOR, _SPHERE_IDX = _build_sphere_template()
_RBOX_SGN, _RBOX_NOR, _RBOX_IDX = _build_rounded_box_template()
_CAP_NOR, _CAP_SGNY, _CAP_IDX = _build_capsule_template(segs=12, cap_rings=3)
_PLANE_POS, _PLANE_NOR, _PLANE_IDX = _build_plane_template(half_size=0.8)


def _eval_local_shape(shape_type: str, dims: Tuple[float, ...]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if shape_type == "SPHERE":
        r = max(1e-4, float(dims[0]))
        return _SPHERE_NOR * r, _SPHERE_NOR, _SPHERE_IDX
    if shape_type == "CAPSULE":
        r = max(1e-4, float(dims[0]))
        total_len = max(2.0 * r, float(dims[1]))
        hl = max(0.0, 0.5 * total_len - r)
        lpos = _CAP_NOR * r
        lpos = lpos.copy()
        lpos[:, 1] += _CAP_SGNY * hl
        return lpos, _CAP_NOR, _CAP_IDX
    if shape_type == "BOX":
        he = np.array((max(1e-4, float(dims[0])), max(1e-4, float(dims[1])), max(1e-4, float(dims[2]))), dtype=np.float32)
        return _BOX_POS * he, _BOX_NOR, _BOX_IDX
    if shape_type == "ROUNDED_BOX":
        hx = max(1e-4, float(dims[0]))
        hy = max(1e-4, float(dims[1]))
        hz = max(1e-4, float(dims[2]))
        cr = max(0.0, min(float(dims[3]) if len(dims) > 3 else 0.0, hx, hy, hz))
        if cr <= 1e-5:
            he = np.array((hx, hy, hz), dtype=np.float32)
            return _BOX_POS * he, _BOX_NOR, _BOX_IDX
        core = np.array((max(0.0, hx - cr), max(0.0, hy - cr), max(0.0, hz - cr)), dtype=np.float32)
        lpos = _RBOX_SGN * core + _RBOX_NOR * cr
        return lpos, _RBOX_NOR, _RBOX_IDX
    # PLANE
    scale = float(dims[0]) / 0.8 if (dims and dims[0] > 1e-4) else 1.0
    if abs(scale - 1.0) < 1e-5:
        return _PLANE_POS, _PLANE_NOR, _PLANE_IDX
    return _PLANE_POS * np.float32(scale), _PLANE_NOR, _PLANE_IDX


def build_solid_shapes_arrays(
    shape_descs: Sequence[Tuple[str, Sequence[float], np.ndarray, Tuple[float, ...], Sequence[float]]],
    sort_view_dir: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble contiguous world-space vertex/normal/color/index arrays from shape descriptors.

    Each descriptor is (shape_type, pos_w_3, rot_3x3, dims_tuple, rgba_4).
    """
    if not shape_descs:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint32),
        )

    items = list(shape_descs)
    if sort_view_dir is not None:
        vx, vy, vz = float(sort_view_dir[0]), float(sort_view_dir[1]), float(sort_view_dir[2])
        items.sort(
            key=lambda d: (float(d[1][0]) * vx + float(d[1][1]) * vy + float(d[1][2]) * vz),
            reverse=True,
        )

    pos_parts: List[np.ndarray] = []
    nor_parts: List[np.ndarray] = []
    col_parts: List[np.ndarray] = []
    idx_parts: List[np.ndarray] = []
    v_offset = 0

    for shape_type, pos_w, rot_3x3, dims, rgba in items:
        lpos, lnor, lidx = _eval_local_shape(shape_type, dims)
        rot = np.asarray(rot_3x3, dtype=np.float32)
        pw = np.asarray(pos_w, dtype=np.float32)
        rt = rot.T
        wpos = lpos @ rt + pw
        wnor = lnor @ rt
        n_verts = len(wpos)
        col = np.empty((n_verts, 4), dtype=np.float32)
        col[:, 0] = float(rgba[0])
        col[:, 1] = float(rgba[1])
        col[:, 2] = float(rgba[2])
        col[:, 3] = float(rgba[3])
        pos_parts.append(wpos)
        nor_parts.append(wnor)
        col_parts.append(col)
        idx_parts.append(lidx + np.uint32(v_offset))
        v_offset += n_verts

    return (
        np.ascontiguousarray(np.concatenate(pos_parts, axis=0), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(nor_parts, axis=0), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(col_parts, axis=0), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(idx_parts, axis=0), dtype=np.uint32),
    )


_VERT_SHADER_SRC = """
void main()
{
    vec3 p_world = pos - nor * u_normal_inset;
    gl_Position = ModelViewProjectionMatrix * vec4(p_world, 1.0);
    vec3 n_view = mat3(ModelViewMatrix) * nor;
    float nl = length(n_view);
    v_view_nor = (nl > 1e-6) ? (n_view / nl) : vec3(0.0, 0.0, 1.0);
    v_col = col;
}
"""

_FRAG_SHADER_SRC = """
void main()
{
    vec3 N = normalize(v_view_nor);
    if (!gl_FrontFacing) {
        N = -N;
    }
    vec3 L_key = normalize(vec3(0.35, 0.55, 0.76));
    vec3 L_fill = normalize(vec3(-0.60, -0.25, 0.76));
    float diff_key = max(dot(N, L_key), 0.0);
    float diff_fill = max(dot(N, L_fill), 0.0);
    float hemi = 0.5 + 0.5 * N.y;
    float rim = pow(1.0 - max(N.z, 0.0), 3.0);
    float shade = 0.22 + 0.56 * diff_key + 0.14 * diff_fill + 0.08 * hemi;
    vec3 rgb = v_col.rgb * shade + vec3(0.06, 0.07, 0.08) * rim;
    fragColor = vec4(clamp(rgb, 0.0, 1.0), clamp(v_col.a * u_alpha_scale, 0.0, 1.0));
}
"""


class SolidShapeRenderer:
    """Cross-backend lit solid shape renderer for Blender 5.3 3D Viewport."""

    def __init__(self) -> None:
        self._shader = None
        self._fmt = None
        self._use_fallback = False

    def release(self) -> None:
        self._shader = None
        self._fmt = None
        self._use_fallback = False

    def _ensure_shader(self):
        if self._shader is not None:
            return self._shader
        import gpu

        try:
            info = gpu.types.GPUShaderCreateInfo()
            info.push_constant("MAT4", "ModelViewProjectionMatrix")
            info.push_constant("MAT4", "ModelViewMatrix")
            info.push_constant("FLOAT", "u_alpha_scale")
            info.push_constant("FLOAT", "u_normal_inset")
            info.vertex_in(0, "VEC3", "pos")
            info.vertex_in(1, "VEC3", "nor")
            info.vertex_in(2, "VEC4", "col")

            iface = gpu.types.GPUStageInterfaceInfo("xpbd_solid_iface")
            iface.smooth("VEC3", "v_view_nor")
            iface.smooth("VEC4", "v_col")
            info.vertex_out(iface)

            info.fragment_out(0, "VEC4", "fragColor")
            info.vertex_source(_VERT_SHADER_SRC)
            info.fragment_source(_FRAG_SHADER_SRC)

            self._shader = gpu.shader.create_from_info(info)
            self._use_fallback = False
            fmt = gpu.types.GPUVertFormat()
            fmt.attr_add(id="pos", comp_type="F32", len=3, fetch_mode="FLOAT")
            fmt.attr_add(id="nor", comp_type="F32", len=3, fetch_mode="FLOAT")
            fmt.attr_add(id="col", comp_type="F32", len=4, fetch_mode="FLOAT")
            self._fmt = fmt
        except Exception:
            self._shader = gpu.shader.from_builtin("SMOOTH_COLOR")
            self._use_fallback = True
            self._fmt = self._shader.format_calc()
        return self._shader

    def build_batch(
        self,
        pos_np: np.ndarray,
        nor_np: np.ndarray,
        col_np: np.ndarray,
        idx_np: np.ndarray,
    ):
        if len(pos_np) == 0 or len(idx_np) == 0:
            return None
        from gpu.types import GPUBatch, GPUIndexBuf, GPUVertBuf

        self._ensure_shader()
        vbo = GPUVertBuf(self._fmt, len(pos_np))
        vbo.attr_fill("pos", pos_np)
        if self._use_fallback:
            hemi = 0.55 + 0.45 * np.clip(nor_np[:, 2:3], -1.0, 1.0)
            shaded = col_np.copy()
            shaded[:, :3] = np.clip(shaded[:, :3] * hemi, 0.0, 1.0)
            vbo.attr_fill("color", shaded)
        else:
            vbo.attr_fill("nor", nor_np)
            vbo.attr_fill("col", col_np)
        ibo = GPUIndexBuf(type="TRIS", seq=idx_np)
        return GPUBatch(type="TRIS", buf=vbo, elem=ibo)

    def draw(self, batch, alpha_scale: float = 1.0, normal_inset: float = 0.0) -> None:
        if batch is None:
            return
        import gpu

        shader = self._ensure_shader()
        shader.bind()
        if not self._use_fallback:
            mv = gpu.matrix.get_model_view_matrix()
            proj = gpu.matrix.get_projection_matrix()
            shader.uniform_float("ModelViewProjectionMatrix", proj @ mv)
            shader.uniform_float("ModelViewMatrix", mv)
            shader.uniform_float("u_alpha_scale", float(alpha_scale))
            shader.uniform_float("u_normal_inset", float(normal_inset))
        batch.draw(shader)
