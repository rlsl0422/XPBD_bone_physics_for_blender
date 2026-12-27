"""3D Viewport GPU wireframe gizmo renderer for XPBD bodies, colliders, joints, links, and contacts."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Set, Tuple

import bpy
import gpu
from gpu.types import GPUBatch, GPUVertBuf
from gpu_extras.batch import batch_for_shader
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

from ..core.math_utils import clamp, quat_from_to, xpbd_quat_to_bl
from ..core.xpbd_bridge import BodyMode, BodyShapeType, ColliderShapeType, JointType, XpbdGizmoColliderVisual
from ..properties import is_experimental_cloth_enabled
from .profiler_hud import draw_profiler_hud
from .solid_shapes import SolidShapeRenderer, build_solid_shapes_arrays


_GROUP_COLORS: Dict[str, Tuple[float, float, float, float]] = {
    "Twintails": (0.25, 0.85, 0.95, 0.85),
    "HairRibbons": (0.95, 0.45, 0.85, 0.85),
    "Bangs": (0.45, 0.70, 1.00, 0.80),
    "SideHair": (0.35, 0.80, 0.90, 0.80),
    "BackHair": (0.45, 0.60, 0.95, 0.80),
    "Hair": (0.30, 0.85, 0.95, 0.80),
    "Skirt": (0.95, 0.55, 0.25, 0.85),
    "Tie": (0.20, 0.95, 0.55, 0.90),
    "Cape": (0.85, 0.45, 0.95, 0.85),
    "Ribbon": (1.00, 0.55, 0.75, 0.85),
    "Misc": (0.65, 0.90, 0.45, 0.80),
}

_CHAIN_MULTI_SEL_RGBA = (1.0, 0.12, 0.85, 1.0)
_CHAIN_ACTIVE_IND_RGBA = (1.0, 0.30, 0.18, 1.0)


def resolve_viewport_highlighted_chains(arm_obj, sim_pg, sess) -> Tuple[Set[int], int]:
    """Return (multi_selected_chain_indices, active_individual_chain_index) for 3D highlighting."""
    selected_chains: Set[int] = {
        idx for idx, ch in enumerate(sim_pg.chains) if getattr(ch, "ui_selected", False)
    }
    if arm_obj is not None and arm_obj.mode in ("POSE", "EDIT") and sess is not None:
        sel_bones: Set[str] = set()
        if arm_obj.mode == "EDIT" and getattr(arm_obj.data, "edit_bones", None):
            for eb in arm_obj.data.edit_bones:
                if getattr(eb, "select", False):
                    sel_bones.add(eb.name)
        elif getattr(arm_obj, "pose", None):
            for pb in arm_obj.pose.bones:
                if getattr(pb, "select", False):
                    sel_bones.add(pb.name)
        if sel_bones:
            n_bodies = len(sess.mapped_bodies)
            for bn in sel_bones:
                bidx = sess.bone_to_body.get(bn)
                if bidx is not None and 0 <= bidx < n_bodies:
                    cidx = sess.mapped_bodies[bidx].chain_idx
                    if cidx >= 0:
                        selected_chains.add(cidx)

    active_ind_chain = -1
    if getattr(sim_pg, "show_individual_chains", False):
        aci = int(getattr(sim_pg, "active_chain_index", -1))
        if 0 <= aci < len(sim_pg.chains) and aci not in selected_chains:
            active_ind_chain = aci

    return selected_chains, active_ind_chain


def _color_for_group(gname: str) -> Tuple[float, float, float, float]:
    if gname in _GROUP_COLORS:
        return _GROUP_COLORS[gname]
    h = sum(ord(c) for c in gname) % 360
    ang = math.radians(h)
    return (
        0.55 + 0.35 * math.cos(ang),
        0.55 + 0.35 * math.cos(ang + 2.094),
        0.55 + 0.35 * math.cos(ang + 4.188),
        0.80,
    )


def _append_sphere_wire(out: List[Tuple[float, float, float]], xf: Matrix, radius: float, segs: int = 12) -> None:
    for s in range(segs):
        a0 = (2.0 * math.pi * s) / segs
        a1 = (2.0 * math.pi * (s + 1)) / segs
        c0, s0 = math.cos(a0) * radius, math.sin(a0) * radius
        c1, s1 = math.cos(a1) * radius, math.sin(a1) * radius
        out.append(tuple(xf @ Vector((c0, s0, 0.0))))
        out.append(tuple(xf @ Vector((c1, s1, 0.0))))
        out.append(tuple(xf @ Vector((c0, 0.0, s0))))
        out.append(tuple(xf @ Vector((c1, 0.0, s1))))
        out.append(tuple(xf @ Vector((0.0, c0, s0))))
        out.append(tuple(xf @ Vector((0.0, c1, s1))))


def _append_capsule_wire(
    out: List[Tuple[float, float, float]], xf: Matrix, radius: float, total_length: float, segs: int = 12
) -> None:
    hl = max(0.0, 0.5 * total_length - radius)
    c_top = Vector((0.0, hl, 0.0))
    c_bot = Vector((0.0, -hl, 0.0))

    for s in range(segs):
        a0 = (2.0 * math.pi * s) / segs
        a1 = (2.0 * math.pi * (s + 1)) / segs
        x0, z0 = math.cos(a0) * radius, math.sin(a0) * radius
        x1, z1 = math.cos(a1) * radius, math.sin(a1) * radius
        out.append(tuple(xf @ (c_top + Vector((x0, 0.0, z0)))))
        out.append(tuple(xf @ (c_top + Vector((x1, 0.0, z1)))))
        out.append(tuple(xf @ (c_bot + Vector((x0, 0.0, z0)))))
        out.append(tuple(xf @ (c_bot + Vector((x1, 0.0, z1)))))

    for k in range(4):
        a = (2.0 * math.pi * k) / 4.0
        off = Vector((math.cos(a) * radius, 0.0, math.sin(a) * radius))
        out.append(tuple(xf @ (c_bot + off)))
        out.append(tuple(xf @ (c_top + off)))

    half_s = max(2, segs // 2)
    for s in range(half_s):
        a0 = (math.pi * s) / half_s
        a1 = (math.pi * (s + 1)) / half_s
        ca0, sa0 = math.cos(a0) * radius, math.sin(a0) * radius
        ca1, sa1 = math.cos(a1) * radius, math.sin(a1) * radius
        out.append(tuple(xf @ (c_top + Vector((ca0, sa0, 0.0)))))
        out.append(tuple(xf @ (c_top + Vector((ca1, sa1, 0.0)))))
        out.append(tuple(xf @ (c_top + Vector((0.0, sa0, ca0)))))
        out.append(tuple(xf @ (c_top + Vector((0.0, sa1, ca1)))))

        out.append(tuple(xf @ (c_bot + Vector((ca0, -sa0, 0.0)))))
        out.append(tuple(xf @ (c_bot + Vector((ca1, -sa1, 0.0)))))
        out.append(tuple(xf @ (c_bot + Vector((0.0, -sa0, ca0)))))
        out.append(tuple(xf @ (c_bot + Vector((0.0, -sa1, ca1)))))


def _append_box_wire(out: List[Tuple[float, float, float]], xf: Matrix, he: Vector) -> None:
    c = (
        tuple(xf @ Vector((-he.x, -he.y, -he.z))),
        tuple(xf @ Vector((+he.x, -he.y, -he.z))),
        tuple(xf @ Vector((+he.x, +he.y, -he.z))),
        tuple(xf @ Vector((-he.x, +he.y, -he.z))),
        tuple(xf @ Vector((-he.x, -he.y, +he.z))),
        tuple(xf @ Vector((+he.x, -he.y, +he.z))),
        tuple(xf @ Vector((+he.x, +he.y, +he.z))),
        tuple(xf @ Vector((-he.x, +he.y, +he.z))),
    )
    edges = (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    for e0, e1 in edges:
        out.append(c[e0])
        out.append(c[e1])


def _append_rounded_box_wire(
    out: List[Tuple[float, float, float]], xf: Matrix, he: Vector, corner_r: float, arc_segs: int = 2
) -> None:
    cr = clamp(corner_r, 0.0, min(he.x, he.y, he.z))
    if cr <= 1e-4:
        _append_box_wire(out, xf, he)
        return
    core = Vector((max(0.0, he.x - cr), max(0.0, he.y - cr), max(0.0, he.z - cr)))

    def append_rect(u_axis: int, v_axis: int, w_axis: int, w_val: float) -> None:
        hu, hv = he[u_axis], he[v_axis]
        cu, cv = core[u_axis], core[v_axis]

        def mk(u: float, v: float) -> Tuple[float, float, float]:
            p = [0.0, 0.0, 0.0]
            p[u_axis] = u
            p[v_axis] = v
            p[w_axis] = w_val
            return tuple(xf @ Vector(p))

        if cu > 1e-5:
            out.append(mk(-cu, +hv)); out.append(mk(+cu, +hv))
            out.append(mk(-cu, -hv)); out.append(mk(+cu, -hv))
        if cv > 1e-5:
            out.append(mk(+hu, -cv)); out.append(mk(+hu, +cv))
            out.append(mk(-hu, -cv)); out.append(mk(-hu, +cv))

        su_arr = (1.0, -1.0, -1.0, 1.0)
        sv_arr = (1.0, 1.0, -1.0, -1.0)
        for q in range(4):
            a_start = q * (math.pi * 0.5)
            cu_q = su_arr[q] * cu
            cv_q = sv_arr[q] * cv
            for s in range(arc_segs):
                a0 = a_start + (math.pi * 0.5 * s) / arc_segs
                a1 = a_start + (math.pi * 0.5 * (s + 1)) / arc_segs
                out.append(mk(cu_q + math.cos(a0) * cr, cv_q + math.sin(a0) * cr))
                out.append(mk(cu_q + math.cos(a1) * cr, cv_q + math.sin(a1) * cr))

    append_rect(0, 1, 2, +core.z)
    if core.z > 1e-5:
        append_rect(0, 1, 2, -core.z)
    append_rect(2, 1, 0, +core.x)
    if core.x > 1e-5:
        append_rect(2, 1, 0, -core.x)
    append_rect(0, 2, 1, +core.y)
    if core.y > 1e-5:
        append_rect(0, 2, 1, -core.y)


def _append_plane_grid_wire(out: List[Tuple[float, float, float]], xf: Matrix, half_size: float = 0.8) -> None:
    # Plane normal is local +Y, so plane spans local X-Z
    steps = 4
    for i in range(-steps, steps + 1):
        t = (half_size * i) / steps
        out.append(tuple(xf @ Vector((-half_size, 0.0, t))))
        out.append(tuple(xf @ Vector((+half_size, 0.0, t))))
        out.append(tuple(xf @ Vector((t, 0.0, -half_size))))
        out.append(tuple(xf @ Vector((t, 0.0, +half_size))))
    out.append(tuple(xf @ Vector((0.0, 0.0, 0.0))))
    out.append(tuple(xf @ Vector((0.0, 0.2, 0.0))))


_COL_TYPE_MAP = {
    "SPHERE": int(ColliderShapeType.SPHERE),
    "CAPSULE": int(ColliderShapeType.CAPSULE),
    "BOX": int(ColliderShapeType.BOX),
    "PLANE": int(ColliderShapeType.PLANE),
    "ROUNDED_BOX": int(ColliderShapeType.ROUNDED_BOX),
}


def _should_draw_armature_gizmo(arm_obj) -> bool:
    """Return True when XPBD gizmos should be drawn for arm_obj in the 3D Viewport."""
    if arm_obj is None or arm_obj.type != "ARMATURE" or not hasattr(arm_obj, "xpbd_bone_physics"):
        return False
    sim_pg = arm_obj.xpbd_bone_physics
    if not sim_pg.is_setup or not sim_pg.gizmo_enabled:
        return False
    return bool(arm_obj.visible_get())


def _should_draw_standalone_cloth_gizmo(mesh_obj) -> bool:
    """Return True when XPBD gizmos should be drawn for a standalone cloth mesh."""
    if mesh_obj is None or mesh_obj.type != "MESH" or not hasattr(mesh_obj, "xpbd_bone_physics"):
        return False
    sim_pg = mesh_obj.xpbd_bone_physics
    if not sim_pg.is_standalone_cloth or not sim_pg.is_setup or not sim_pg.gizmo_enabled:
        return False
    return bool(mesh_obj.visible_get())


class ViewportGizmoDrawer:
    _instance: Optional["ViewportGizmoDrawer"] = None

    def __init__(self) -> None:
        self._handle = None
        self._hud_handle = None
        self._shader = None
        self._use_polyline = False
        self._smooth_shader = None
        self._smooth_fmt = None
        self._use_smooth_polyline = False
        self._solid_renderer = SolidShapeRenderer()

        # Reusable C++/GPU upload staging buffers + per-armature batch cache
        self._vert_cap: int = 131072
        self._pos_np = np.zeros((self._vert_cap, 3), dtype=np.float32)
        self._rgba_np = np.zeros((self._vert_cap, 4), dtype=np.float32)
        self._body_rgba_np = np.zeros((0, 4), dtype=np.float32)
        self._link_pairs_np = np.zeros((0, 2), dtype=np.int32)
        self._link_anchors_np = np.zeros((0, 6), dtype=np.float32)
        self._col_cap: int = 0
        self._col_buf = None
        self._link_rgba_np = np.array([0.20, 0.95, 1.0, 0.65], dtype=np.float32)
        self._contact_rgba_np = np.array([1.0, 0.25, 0.25, 0.90], dtype=np.float32)
        self._grab_rgba_np = np.array([1.0, 1.0, 0.20, 1.0], dtype=np.float32)
        self._grab_tgt_np = np.zeros((3,), dtype=np.float32)

        self._fast_cache: Dict[int, dict] = {}
        self._cone_cache: Dict[int, dict] = {}
        self._solid_cache: Dict[int, dict] = {}

    @classmethod
    def get_instance(cls) -> "ViewportGizmoDrawer":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def start(self) -> None:
        if bpy.app.background:
            return
        if self._handle is None:
            self._handle = bpy.types.SpaceView3D.draw_handler_add(
                self._draw_callback, (), "WINDOW", "POST_VIEW"
            )
        if self._hud_handle is None:
            self._hud_handle = bpy.types.SpaceView3D.draw_handler_add(
                self._draw_hud_callback, (), "WINDOW", "POST_PIXEL"
            )

    def stop(self) -> None:
        if self._handle is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(self._handle, "WINDOW")
            except Exception:
                pass
            self._handle = None
        if self._hud_handle is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(self._hud_handle, "WINDOW")
            except Exception:
                pass
            self._hud_handle = None
        self._shader = None
        self._smooth_shader = None
        self._smooth_fmt = None
        self._solid_renderer.release()
        self._fast_cache.clear()
        self._cone_cache.clear()
        self._solid_cache.clear()

    def clear_cache(self) -> None:
        self._fast_cache.clear()
        self._cone_cache.clear()
        self._solid_cache.clear()

    def _draw_hud_callback(self) -> None:
        if bpy.app.background:
            return
        try:
            draw_profiler_hud(bpy.context)
        except Exception:
            pass

    def _ensure_shader(self):
        if self._shader is not None:
            return self._shader
        try:
            self._shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
            self._use_polyline = True
        except Exception:
            self._shader = gpu.shader.from_builtin("UNIFORM_COLOR")
            self._use_polyline = False
        return self._shader

    def _ensure_smooth_shader(self):
        if self._smooth_shader is not None:
            return self._smooth_shader
        try:
            self._smooth_shader = gpu.shader.from_builtin("POLYLINE_SMOOTH_COLOR")
            self._use_smooth_polyline = True
        except Exception:
            self._smooth_shader = gpu.shader.from_builtin("SMOOTH_COLOR")
            self._use_smooth_polyline = False
        self._smooth_fmt = self._smooth_shader.format_calc()
        return self._smooth_shader

    def _ensure_point_shader(self):
        sh = getattr(self, "_point_shader", None)
        if sh is not None:
            return sh
        sh = gpu.shader.from_builtin("UNIFORM_COLOR")
        self._point_shader = sh
        return sh

    def _draw_points(self, pts: List[Tuple[float, float, float]], color: Tuple[float, float, float, float], point_size: float = 5.5) -> None:
        if not pts:
            return
        shader = self._ensure_point_shader()
        batch = batch_for_shader(shader, "POINTS", {"pos": pts})
        gpu.state.point_size_set(max(1.0, float(point_size)))
        shader.bind()
        shader.uniform_float("color", color)
        batch.draw(shader)

    def _draw_lines(self, pts: List[Tuple[float, float, float]], color: Tuple[float, float, float, float], width: float = 1.5) -> None:
        if not pts:
            return
        shader = self._ensure_shader()
        batch = batch_for_shader(shader, "LINES", {"pos": pts})
        self._draw_uniform_batch(shader, batch, color, width)

    def _draw_uniform_batch(self, shader, batch, color: Tuple[float, float, float, float], width: float = 1.5) -> None:
        shader.bind()
        shader.uniform_float("color", color)
        if self._use_polyline:
            region = bpy.context.region
            if region is not None:
                shader.uniform_float("viewportSize", (float(region.width), float(region.height)))
            shader.uniform_float("lineWidth", float(width))
        batch.draw(shader)

    def _draw_smooth_batch(self, shader, batch, width: float = 1.5) -> None:
        shader.bind()
        if self._use_smooth_polyline:
            region = getattr(bpy.context, "region", None)
            if region is not None:
                shader.uniform_float("viewportSize", (float(region.width), float(region.height)))
            shader.uniform_float("lineWidth", float(width))
        batch.draw(shader)

    def _build_joint_cone_batch(self, shader, arm_obj, sim_pg, sess, n: int):
        """Build cached uniform-color batch for optional joint limit cones."""
        cone_pts: List[Tuple[float, float, float]] = []
        if sim_pg.gizmo_show_joint_cones and sess.joint_cones:
            solver = sess.solver
            _, p_buf, q_buf = solver.get_body_poses_bulk(n, sess._out_pos_buf, sess._out_quat_buf)
            body_pos = [Vector((float(p_buf[i, 0]), float(p_buf[i, 1]), float(p_buf[i, 2]))) for i in range(n)]
            body_quat = [xpbd_quat_to_bl(q_buf[i]) for i in range(n)]
            filter_group = sim_pg.active_group_name
            has_filter = bool(filter_group)
            isolate = bool(sim_pg.gizmo_isolate_group)
            for jc in sess.joint_cones:
                if jc.parent_body_idx < 0 or jc.parent_body_idx >= n:
                    continue
                if has_filter and isolate and jc.group_name != filter_group:
                    continue
                pa = body_pos[jc.parent_body_idx]
                qa = body_quat[jc.parent_body_idx]
                anchor_w = pa + (qa @ jc.local_anchor_a)
                frame_w = (qa @ jc.local_frame_a_bl).normalized()
                if jc.joint_type == JointType.HINGE:
                    r = 0.055
                    segs = 10
                    span = jc.hinge_max - jc.hinge_min
                    prev_pt = None
                    for s in range(segs + 1):
                        a = jc.hinge_min + (span * s) / segs
                        pt = anchor_w + (frame_w @ Vector((0.0, math.cos(a) * r, math.sin(a) * r)))
                        if s == 0 or s == segs:
                            cone_pts.append(tuple(anchor_w))
                            cone_pts.append(tuple(pt))
                        if prev_pt is not None:
                            cone_pts.append(tuple(prev_pt))
                            cone_pts.append(tuple(pt))
                        prev_pt = pt
                else:
                    h = 0.06
                    rx = math.tan(clamp(jc.swing_z, 0.01, 1.45)) * h
                    rz = math.tan(clamp(jc.swing_x, 0.01, 1.45)) * h
                    segs = 12
                    prev_pt = None
                    for s in range(segs + 1):
                        a = (2.0 * math.pi * s) / segs
                        pt = anchor_w + (frame_w @ Vector((math.cos(a) * rx, h, math.sin(a) * rz)))
                        if s < segs and (s % 3 == 0):
                            cone_pts.append(tuple(anchor_w))
                            cone_pts.append(tuple(pt))
                        if prev_pt is not None:
                            cone_pts.append(tuple(prev_pt))
                            cone_pts.append(tuple(pt))
                        prev_pt = pt
        return batch_for_shader(shader, "LINES", {"pos": cone_pts}) if cone_pts else None

    def _build_axis_overlay_batch(self, shader, arm_obj, sim_pg, sess, col_xfs, alpha_scale: float = 1.0):
        """Build cached RGB local XYZ axis guide batch for active collider / active shape body."""
        if not getattr(sim_pg, "gizmo_show_local_axes", True):
            return None
        pts: List[Tuple[float, float, float]] = []
        cols: List[Tuple[float, float, float, float]] = []

        def _push_axes(origin: Vector, rot3, ax_len: float) -> None:
            a = 0.95 * float(alpha_scale)
            axes_colors = (
                (0, (1.0, 0.25, 0.25, a)),
                (1, (0.25, 1.0, 0.35, a)),
                (2, (0.25, 0.60, 1.0, a)),
            )
            for idx_ax, rgba in axes_colors:
                p1 = origin + rot3.col[idx_ax].normalized() * ax_len
                pts.append((float(origin.x), float(origin.y), float(origin.z)))
                pts.append((float(p1.x), float(p1.y), float(p1.z)))
                cols.append(rgba)
                cols.append(rgba)

        for _c_idx, col_pg, xf, is_sel in col_xfs:
            if not is_sel:
                continue
            span = max(float(col_pg.radius) * 1.4, float(col_pg.height) * 0.6, max(col_pg.box_size) * 0.65)
            ax_len = clamp(span, 0.06, 0.25)
            _push_axes(xf.translation, xf.to_3x3(), ax_len)

        if getattr(sim_pg, "shape_edit_3d", False):
            from .edit_gizmos import resolve_active_group_preview_body

            info = resolve_active_group_preview_body(bpy.context, arm_obj, sess)
            if info is not None:
                _bidx, pos_w, quat_w, mb = info
                gt = sim_pg.group_tuner
                if gt.shape_type in ("BOX", "ROUNDED_BOX"):
                    q_sh = (quat_w @ mb.shape_local_quat_bl).normalized()
                    span = max(gt.box_size) * 0.75
                elif gt.shape_type == "CAPSULE":
                    q_sh = (quat_w @ quat_from_to(Vector((0.0, 1.0, 0.0)), mb.shape_axis_local)).normalized()
                    span = max(float(gt.radius) * 1.8, float(mb.half_length + mb.radius) * 1.1)
                else:
                    q_sh = quat_w
                    span = float(gt.radius) * 1.8
                _push_axes(pos_w, q_sh.to_matrix(), clamp(span, 0.05, 0.22))

        if not pts:
            return None
        vbo = GPUVertBuf(self._smooth_fmt, len(pts))
        vbo.attr_fill("pos", np.array(pts, dtype=np.float32))
        vbo.attr_fill("color", np.array(cols, dtype=np.float32))
        return GPUBatch(type="LINES", buf=vbo)

    def _get_sort_view_dir(self, need_sort: bool) -> Tuple[Optional[Tuple[float, float, float]], Optional[Tuple[int, int, int]]]:
        if not need_sort:
            return (None, None)
        rv3d = getattr(bpy.context, "region_data", None)
        if rv3d is None or not hasattr(rv3d, "view_rotation"):
            return (None, None)
        fwd = rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))
        if fwd.length_squared < 1e-10:
            return (None, None)
        fwd.normalize()
        # Quantize direction (~20 bins per axis) to avoid unnecessary re-sorts during tiny camera jitters
        return (
            (float(fwd.x), float(fwd.y), float(fwd.z)),
            (int(round(fwd.x * 16.0)), int(round(fwd.y * 16.0)), int(round(fwd.z * 16.0))),
        )

    def _draw_solid_batch(
        self,
        batch,
        depth_mode: str,
        xray_op: float,
        solid_opacity: float,
        has_dimmed: bool,
        display_style: str,
    ) -> None:
        if batch is None:
            return
        inset = 0.0006 if display_style == "SOLID_WIRE" else 0.0
        opaque_enough = solid_opacity >= 0.99
        gpu.state.face_culling_set("BACK")
        if depth_mode == "XRAY":
            gpu.state.blend_set("ALPHA")
            gpu.state.depth_mask_set(False)
            gpu.state.depth_test_set("GREATER")
            self._solid_renderer.draw(batch, alpha_scale=xray_op * 0.55, normal_inset=inset)
            gpu.state.depth_mask_set(opaque_enough)
            gpu.state.depth_test_set("LESS_EQUAL")
            self._solid_renderer.draw(batch, alpha_scale=1.0, normal_inset=inset)
        elif depth_mode == "IN_FRONT":
            gpu.state.blend_set("ALPHA")
            gpu.state.depth_mask_set(False)
            gpu.state.depth_test_set("NONE")
            self._solid_renderer.draw(batch, alpha_scale=1.0, normal_inset=inset)
        else:
            # OCCLUDED
            gpu.state.depth_test_set("LESS_EQUAL")
            gpu.state.depth_mask_set(opaque_enough)
            gpu.state.blend_set("NONE" if (opaque_enough and not has_dimmed) else "ALPHA")
            self._solid_renderer.draw(batch, alpha_scale=1.0, normal_inset=inset)
        gpu.state.face_culling_set("NONE")
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_mask_set(False)

    def _prepare_solid_batch(self, cache_uid: int, cache_key, shape_descs, sort_view_dir):
        cached = self._solid_cache.get(cache_uid)
        if cached is not None and cached["key"] == cache_key:
            return cached["batch"]
        pos_np, nor_np, col_np, idx_np = build_solid_shapes_arrays(shape_descs, sort_view_dir=sort_view_dir)
        batch = self._solid_renderer.build_batch(pos_np, nor_np, col_np, idx_np)
        self._solid_cache[cache_uid] = {"key": cache_key, "batch": batch}
        return batch

    def _prepare_fast_gizmo_batch(self, arm_obj, sim_pg, sess):
        """Return cached or freshly built GPUVertBuf-backed GPUBatch using C++ bulk line generator."""
        shader = self._ensure_smooth_shader()
        if not sim_pg.gizmo_enabled:
            return (shader, None, 0, None, None, False)
        solver = sess.solver
        n = len(sess.mapped_bodies)
        filter_group = sim_pg.active_group_name
        has_filter = bool(filter_group)
        isolate = bool(sim_pg.gizmo_isolate_group)
        color_by_grp = bool(sim_pg.gizmo_color_by_group)
        edit_col_mode = getattr(sim_pg, "collider_edit_mode", "OFF")
        editing_collider = edit_col_mode != "OFF"
        editing_shape = bool(getattr(sim_pg, "shape_edit_3d", False))
        focus_on = bool(getattr(sim_pg, "gizmo_focus_selected", True))
        show_axes = bool(getattr(sim_pg, "gizmo_show_local_axes", True))
        show_bodies_eff = bool(sim_pg.gizmo_show_bodies) or editing_shape
        show_cols_eff = bool(sim_pg.gizmo_show_colliders) or editing_collider
        show_links_eff = bool(sim_pg.gizmo_show_neighbor_links) and (sim_pg.gizmo_enabled or editing_shape)
        show_contacts_eff = bool(sim_pg.gizmo_show_contacts) and sim_pg.gizmo_enabled
        display_style = getattr(sim_pg, "gizmo_display_style", "WIRE")
        solid_opacity = clamp(float(getattr(sim_pg, "gizmo_solid_opacity", 1.0)), 0.05, 1.0)
        want_solid = display_style in ("SOLID", "SOLID_WIRE")
        want_shape_wire = display_style in ("WIRE", "SOLID_WIRE")

        grab_active = solver.is_grab_active()
        grabbed_idx = solver.get_grab_body_idx() if grab_active else -1
        grab_weights_map = getattr(sess, "grab_weights_map", {})
        grab_hover_active = bool(getattr(sess, "grab_hover_active", False)) and (grabbed_idx < 0)
        grab_hover_pt = getattr(sess, "grab_hover_world", Vector((0.0, 0.0, 0.0)))
        brush_radius = max(0.0, float(getattr(sim_pg, "grab_radius", 0.0)))
        show_grab_mode = 1 if grabbed_idx >= 0 else (2 if (grab_hover_active and brush_radius > 1e-4) else 0)
        grab_t = (
            (round(sess.grab_target_world.x, 4), round(sess.grab_target_world.y, 4), round(sess.grab_target_world.z, 4))
            if grabbed_idx >= 0
            else (
                (round(grab_hover_pt.x, 4), round(grab_hover_pt.y, 4), round(grab_hover_pt.z, 4))
                if grab_hover_active
                else None
            )
        )
        grab_sig = tuple(sorted((int(k), round(float(v), 2)) for k, v in grab_weights_map.items())) if grab_weights_map else ()

        # Lightweight collider signature so moving colliders / editing collider UI refreshes cache
        col_sig_parts = []
        col_xfs = []
        if show_cols_eff:
            arm_xform = sess._get_effective_arm_world_matrix(arm_obj)
            for c_idx, col_pg in enumerate(sim_pg.colliders):
                if not col_pg.enabled:
                    continue
                xf = sess.compute_collider_world_transform(arm_obj, col_pg, arm_xform=arm_xform)
                if xf is None:
                    continue
                is_sel = (c_idx == sim_pg.active_collider_index)
                p = xf.translation
                q = xf.to_quaternion()
                col_sig_parts.append((
                    c_idx,
                    col_pg.shape_type,
                    is_sel,
                    round(p.x, 4), round(p.y, 4), round(p.z, 4),
                    round(q.w, 4), round(q.x, 4), round(q.y, 4), round(q.z, 4),
                    round(float(col_pg.radius), 4),
                    round(float(col_pg.height), 4),
                    tuple(round(float(v), 4) for v in col_pg.box_size),
                    round(float(col_pg.corner_radius), 4),
                ))
                col_xfs.append((c_idx, col_pg, xf, is_sel))

        preview_body_sig = None
        if show_axes and editing_shape:
            from .edit_gizmos import resolve_active_group_preview_body

            p_info = resolve_active_group_preview_body(bpy.context, arm_obj, sess)
            if p_info is not None:
                preview_body_sig = p_info[0]

        selected_chains, active_ind_chain = resolve_viewport_highlighted_chains(arm_obj, sim_pg, sess)
        sel_chain_sig = tuple(sorted(selected_chains))
        depth_mode = getattr(sim_pg, "gizmo_depth_mode", "XRAY")
        xray_opacity = clamp(float(getattr(sim_pg, "gizmo_xray_opacity", 0.40)), 0.05, 1.0)
        need_sort = want_solid and ((solid_opacity < 0.99) or (depth_mode == "IN_FRONT"))
        sort_view_dir, sort_key = self._get_sort_view_dir(need_sort)

        cache_key = (
            int(sess.sim_generation),
            display_style,
            show_bodies_eff,
            show_cols_eff,
            show_links_eff,
            show_contacts_eff,
            color_by_grp,
            isolate,
            filter_group,
            grabbed_idx,
            grab_t,
            show_grab_mode,
            round(brush_radius, 3),
            grab_sig,
            edit_col_mode,
            editing_shape,
            focus_on,
            show_axes,
            preview_body_sig,
            sel_chain_sig,
            active_ind_chain,
            depth_mode,
            round(xray_opacity, 2),
            tuple(col_sig_parts),
        )
        solid_cache_key = (
            int(sess.sim_generation),
            show_bodies_eff,
            show_cols_eff,
            color_by_grp,
            isolate,
            filter_group,
            grabbed_idx,
            grab_sig,
            edit_col_mode,
            editing_shape,
            focus_on,
            sel_chain_sig,
            active_ind_chain,
            round(solid_opacity, 2),
            sort_key,
            tuple(col_sig_parts),
        )
        uid = int(arm_obj.session_uid)
        cached = self._fast_cache.get(uid)
        solid_cached = self._solid_cache.get(uid) if want_solid else None
        if cached is not None and cached["key"] == cache_key and (not want_solid or (solid_cached is not None and solid_cached["key"] == solid_cache_key)):
            cone_batch = None
            if sim_pg.gizmo_show_joint_cones:
                c_key = (int(sess.sim_generation), isolate, filter_group)
                cc = self._cone_cache.get(uid)
                if cc is None or cc["key"] != c_key:
                    cone_batch = self._build_joint_cone_batch(self._ensure_shader(), arm_obj, sim_pg, sess, n)
                    self._cone_cache[uid] = {"key": c_key, "batch": cone_batch}
                else:
                    cone_batch = cc["batch"]
            return (
                shader,
                cached["batch"],
                cached["nv"],
                cone_batch,
                solid_cached["batch"] if solid_cached is not None else None,
                bool(solid_cached.get("has_dimmed", False)) if solid_cached is not None else False,
            )

        # Build / resize staging arrays cleanly
        body_rgba_arg = None
        body_has_dimmed = False
        body_solid_rgba = None
        if show_bodies_eff and n > 0:
            if len(self._body_rgba_np) != n:
                self._body_rgba_np = np.zeros((n, 4), dtype=np.float32)
            body_rgba_np = self._body_rgba_np
            if want_solid:
                body_solid_rgba = np.zeros((n, 4), dtype=np.float32)
            has_chain_sel = bool(selected_chains)
            for idx, mb in enumerate(sess.mapped_bodies):
                if mb.is_virtual_anchor:
                    body_rgba_np[idx, :] = (0.0, 0.0, 0.0, 0.0)
                    continue
                grab_w = grab_weights_map.get(idx, 1.0 if idx == grabbed_idx else 0.0)
                is_grabbed = grab_w > 0.0
                is_chain_sel = mb.chain_idx in selected_chains
                is_active_ind = (not is_chain_sel) and (mb.chain_idx == active_ind_chain)
                is_grp_match = has_filter and mb.group_name == filter_group
                visible_match = is_grabbed or is_chain_sel or is_active_ind or is_grp_match
                if has_filter and isolate and not visible_match:
                    body_rgba_np[idx, :] = (0.0, 0.0, 0.0, 0.0)
                    continue
                if is_grabbed:
                    rgba = [1.0, 0.45 + 0.50 * grab_w, 0.15 + 0.10 * grab_w, 0.90 + 0.10 * grab_w]
                elif is_chain_sel:
                    rgba = list(_CHAIN_MULTI_SEL_RGBA)
                elif is_active_ind:
                    rgba = list(_CHAIN_ACTIVE_IND_RGBA)
                elif is_grp_match:
                    rgba = [1.0, 0.95, 0.25, 0.95]
                elif mb.mode == BodyMode.KINEMATIC:
                    rgba = [0.25, 0.55, 1.0, 0.45]
                elif color_by_grp and mb.group_name:
                    rgba = list(_color_for_group(mb.group_name))
                elif mb.mode == BodyMode.DRIVEN:
                    rgba = [1.0, 0.80, 0.25, 0.75]
                else:
                    rgba = [0.25, 0.90, 0.40, 0.75]

                dim_mul = 1.0
                if focus_on:
                    if editing_collider:
                        dim_mul = 0.20
                    elif editing_shape and has_filter and not visible_match:
                        dim_mul = 0.22
                    elif has_chain_sel and not (is_grabbed or is_chain_sel or is_active_ind):
                        dim_mul = 0.40
                if dim_mul < 0.99:
                    body_has_dimmed = True
                rgba[3] *= dim_mul
                body_rgba_np[idx, :] = rgba
                if body_solid_rgba is not None:
                    body_solid_rgba[idx, :] = (rgba[0], rgba[1], rgba[2], solid_opacity * dim_mul)
            if want_shape_wire:
                body_rgba_arg = body_rgba_np

        col_count = len(col_xfs)
        col_arg = None
        dim_other_cols = focus_on and (editing_collider or editing_shape)
        if col_count > 0 and want_shape_wire:
            if col_count > self._col_cap or self._col_buf is None:
                self._col_cap = max(col_count, 32)
                self._col_buf = (XpbdGizmoColliderVisual * self._col_cap)()
            for ci, (_c_idx, col_pg, xf, is_sel) in enumerate(col_xfs):
                cv = self._col_buf[ci]
                cv.shape_type = _COL_TYPE_MAP.get(col_pg.shape_type, 0)
                cv.xf_mat[0:4] = xf[0]
                cv.xf_mat[4:8] = xf[1]
                cv.xf_mat[8:12] = xf[2]
                cv.xf_mat[12:16] = xf[3]
                cv.radius = float(col_pg.radius)
                cv.height = float(col_pg.height)
                cv.box_size[:] = (float(col_pg.box_size[0]), float(col_pg.box_size[1]), float(col_pg.box_size[2]))
                cv.corner_radius = float(col_pg.corner_radius)
                if is_sel:
                    cv.rgba[:] = (1.0, 0.65, 0.10, 1.0) if editing_collider else (1.0, 0.55, 0.15, 0.95)
                else:
                    cv.rgba[:] = (0.15, 0.85, 0.75, 0.16 if dim_other_cols else 0.55)
            col_arg = self._col_buf

        solid_batch = None
        solid_has_dimmed = body_has_dimmed
        if want_solid:
            if solid_cached is not None and solid_cached["key"] == solid_cache_key:
                solid_batch = solid_cached["batch"]
                solid_has_dimmed = bool(solid_cached.get("has_dimmed", False))
            else:
                solid_descs = []
                if show_bodies_eff and body_solid_rgba is not None and n > 0:
                    y_up = Vector((0.0, 1.0, 0.0))
                    _, p_buf, q_buf = solver.get_body_poses_bulk(n, sess._out_pos_buf, sess._out_quat_buf)
                    for idx, mb in enumerate(sess.mapped_bodies):
                        a = float(body_solid_rgba[idx, 3])
                        if mb.is_virtual_anchor or a <= 0.0:
                            continue
                        p = (float(p_buf[idx, 0]), float(p_buf[idx, 1]), float(p_buf[idx, 2]))
                        q = xpbd_quat_to_bl(q_buf[idx])
                        rgba = (
                            float(body_solid_rgba[idx, 0]),
                            float(body_solid_rgba[idx, 1]),
                            float(body_solid_rgba[idx, 2]),
                            a,
                        )
                        if mb.shape_type == BodyShapeType.SPHERE:
                            solid_descs.append(("SPHERE", p, np.array(q.to_matrix(), dtype=np.float32), (float(mb.radius),), rgba))
                        elif mb.shape_type == BodyShapeType.BOX:
                            qf = (q @ mb.shape_local_quat_bl).normalized()
                            he = mb.box_half_extents
                            solid_descs.append(("BOX", p, np.array(qf.to_matrix(), dtype=np.float32), (float(he.x), float(he.y), float(he.z)), rgba))
                        elif mb.shape_type == BodyShapeType.ROUNDED_BOX:
                            qf = (q @ mb.shape_local_quat_bl).normalized()
                            he = mb.box_half_extents
                            solid_descs.append(("ROUNDED_BOX", p, np.array(qf.to_matrix(), dtype=np.float32), (float(he.x), float(he.y), float(he.z), float(mb.corner_radius)), rgba))
                        else:
                            qf = (q @ quat_from_to(y_up, mb.shape_axis_local)).normalized()
                            total_len = (float(mb.half_length) + float(mb.radius)) * 2.0
                            solid_descs.append(("CAPSULE", p, np.array(qf.to_matrix(), dtype=np.float32), (float(mb.radius), total_len), rgba))

                if col_count > 0:
                    for _c_idx, col_pg, xf, is_sel in col_xfs:
                        if is_sel:
                            base_c = (1.0, 0.65, 0.10) if editing_collider else (1.0, 0.55, 0.15)
                            c_alpha = solid_opacity
                        else:
                            base_c = (0.15, 0.85, 0.75)
                            dim_mul = 0.20 if dim_other_cols else 1.0
                            if dim_mul < 0.99:
                                solid_has_dimmed = True
                            c_alpha = solid_opacity * dim_mul
                        p = (float(xf.translation.x), float(xf.translation.y), float(xf.translation.z))
                        rot3 = np.array(xf.to_3x3(), dtype=np.float32)
                        st = col_pg.shape_type
                        if st == "SPHERE":
                            dims = (float(col_pg.radius),)
                        elif st == "CAPSULE":
                            dims = (float(col_pg.radius), float(col_pg.height))
                        elif st == "BOX":
                            dims = (float(col_pg.box_size[0]) * 0.5, float(col_pg.box_size[1]) * 0.5, float(col_pg.box_size[2]) * 0.5)
                        elif st == "ROUNDED_BOX":
                            dims = (
                                float(col_pg.box_size[0]) * 0.5,
                                float(col_pg.box_size[1]) * 0.5,
                                float(col_pg.box_size[2]) * 0.5,
                                float(col_pg.corner_radius),
                            )
                        else:
                            dims = (0.8,)
                        solid_descs.append((st, p, rot3, dims, (base_c[0], base_c[1], base_c[2], c_alpha)))

                pos_np, nor_np, col_np, idx_np = build_solid_shapes_arrays(solid_descs, sort_view_dir=sort_view_dir)
                solid_batch = self._solid_renderer.build_batch(pos_np, nor_np, col_np, idx_np)
                self._solid_cache[uid] = {
                    "key": solid_cache_key,
                    "batch": solid_batch,
                    "has_dimmed": solid_has_dimmed,
                }

        link_count = 0
        link_arg = None
        link_anc_arg = None
        if show_links_eff and sess.neighbor_link_descs:
            filtered_links = []
            filtered_anchors = []
            for ia, ib, la, lb in sess.neighbor_link_descs:
                if ia >= n or ib >= n:
                    continue
                if has_filter and isolate:
                    if (sess.mapped_bodies[ia].group_name != filter_group) and (
                        sess.mapped_bodies[ib].group_name != filter_group
                    ):
                        continue
                filtered_links.append((ia, ib))
                filtered_anchors.append((float(la.x), float(la.y), float(la.z), float(lb.x), float(lb.y), float(lb.z)))
            link_count = len(filtered_links)
            if link_count > 0:
                if len(self._link_pairs_np) < link_count:
                    new_cap = max(link_count, 64)
                    self._link_pairs_np = np.zeros((new_cap, 2), dtype=np.int32)
                    self._link_anchors_np = np.zeros((new_cap, 6), dtype=np.float32)
                self._link_pairs_np[:link_count] = filtered_links
                self._link_anchors_np[:link_count] = filtered_anchors
                link_arg = self._link_pairs_np
                link_anc_arg = self._link_anchors_np
                self._link_rgba_np[3] = 0.16 if (focus_on and editing_collider) else 0.65

        if show_grab_mode == 1:
            self._grab_tgt_np[:] = (
                float(sess.grab_target_world.x),
                float(sess.grab_target_world.y),
                float(sess.grab_target_world.z),
            )
        elif show_grab_mode == 2:
            self._grab_tgt_np[:] = (
                float(grab_hover_pt.x),
                float(grab_hover_pt.y),
                float(grab_hover_pt.z),
            )

        while True:
            nv = solver.build_gizmo_lines_ex(
                n,
                body_rgba_arg,
                col_arg,
                col_count if want_shape_wire else 0,
                link_arg,
                link_anc_arg,
                link_count,
                self._link_rgba_np,
                show_contacts_eff,
                self._contact_rgba_np,
                show_grab_mode,
                self._grab_tgt_np,
                self._grab_rgba_np,
                brush_radius,
                self._vert_cap,
                self._pos_np,
                self._rgba_np,
            )
            if nv < self._vert_cap - 256 or self._vert_cap >= 2097152:
                break
            self._vert_cap *= 2
            self._pos_np = np.zeros((self._vert_cap, 3), dtype=np.float32)
            self._rgba_np = np.zeros((self._vert_cap, 4), dtype=np.float32)

        batch = None
        xray_batch = None
        if nv >= 2:
            vbo = GPUVertBuf(self._smooth_fmt, nv)
            vbo.attr_fill("pos", self._pos_np[:nv])
            vbo.attr_fill("color", self._rgba_np[:nv])
            batch = GPUBatch(type="LINES", buf=vbo)
            if depth_mode == "XRAY":
                rgba_xray = self._rgba_np[:nv].copy()
                rgba_xray[:, 3] *= xray_opacity
                vbo_x = GPUVertBuf(self._smooth_fmt, nv)
                vbo_x.attr_fill("pos", self._pos_np[:nv])
                vbo_x.attr_fill("color", rgba_xray)
                xray_batch = GPUBatch(type="LINES", buf=vbo_x)

        axis_batch = self._build_axis_overlay_batch(shader, arm_obj, sim_pg, sess, col_xfs, alpha_scale=1.0)
        xray_axis_batch = (
            self._build_axis_overlay_batch(shader, arm_obj, sim_pg, sess, col_xfs, alpha_scale=xray_opacity)
            if (depth_mode == "XRAY" and axis_batch is not None)
            else None
        )
        self._fast_cache[uid] = {
            "key": cache_key,
            "batch": batch,
            "xray_batch": xray_batch,
            "nv": nv,
            "axis_batch": axis_batch,
            "xray_axis_batch": xray_axis_batch,
        }

        cone_batch = None
        if sim_pg.gizmo_show_joint_cones:
            c_key = (int(sess.sim_generation), isolate, filter_group)
            cc = self._cone_cache.get(uid)
            if cc is None or cc["key"] != c_key:
                cone_batch = self._build_joint_cone_batch(self._ensure_shader(), arm_obj, sim_pg, sess, n)
                self._cone_cache[uid] = {"key": c_key, "batch": cone_batch}
            else:
                cone_batch = cc["batch"]
        else:
            self._cone_cache.pop(uid, None)

        return (shader, batch, nv, cone_batch, solid_batch, solid_has_dimmed)

    def _draw_cloth_overlays(self, sim_pg, cloth_sessions, depth_mode: str, xray_op: float) -> None:
        if not is_experimental_cloth_enabled() and not getattr(sim_pg, "is_standalone_cloth", False) and not cloth_sessions:
            return
        show_proxy = bool(getattr(sim_pg, "gizmo_show_cloth_proxy", True))
        show_points = bool(getattr(sim_pg, "gizmo_show_cloth_points", True))
        show_creases = bool(getattr(sim_pg, "gizmo_show_cloth_creases", True))
        pt_sz = clamp(float(getattr(sim_pg, "gizmo_cloth_point_size", 5.5)), 2.0, 14.0)
        if not (show_proxy or show_points) or not cloth_sessions:
            return

        panel_edge_pts: List[Tuple[float, float, float]] = []
        mountain_edge_pts: List[Tuple[float, float, float]] = []
        valley_edge_pts: List[Tuple[float, float, float]] = []
        crease_edge_pts: List[Tuple[float, float, float]] = []
        dyn_pt_coords: List[Tuple[float, float, float]] = []
        pin_pt_coords: List[Tuple[float, float, float]] = []
        grab_pt_coords: List[Tuple[float, float, float]] = []
        pin_cross_pts: List[Tuple[float, float, float]] = []
        grab_pts: List[Tuple[float, float, float]] = []
        cs_sz = 0.008

        for cs in cloth_sessions:
            if cs is None or cs.proxy is None or cs.solver is None:
                continue
            pts = cs.get_proxy_world_positions()
            n_p = len(pts)
            if n_p == 0:
                continue

            if show_proxy:
                has_mv = (
                    show_creases
                    and hasattr(cs.proxy, "mountain_crease_edges")
                    and (len(cs.proxy.mountain_crease_edges) > 0 or len(cs.proxy.valley_crease_edges) > 0)
                )
                has_split = show_creases and hasattr(cs.proxy, "crease_edges") and len(cs.proxy.crease_edges) > 0
                if has_mv or has_split:
                    for ea, eb in cs.proxy.panel_edges:
                        ia, ib = int(ea), int(eb)
                        if ia < n_p and ib < n_p:
                            panel_edge_pts.append((float(pts[ia, 0]), float(pts[ia, 1]), float(pts[ia, 2])))
                            panel_edge_pts.append((float(pts[ib, 0]), float(pts[ib, 1]), float(pts[ib, 2])))
                    if has_mv:
                        for ea, eb in cs.proxy.mountain_crease_edges:
                            ia, ib = int(ea), int(eb)
                            if ia < n_p and ib < n_p:
                                mountain_edge_pts.append((float(pts[ia, 0]), float(pts[ia, 1]), float(pts[ia, 2])))
                                mountain_edge_pts.append((float(pts[ib, 0]), float(pts[ib, 1]), float(pts[ib, 2])))
                        for ea, eb in cs.proxy.valley_crease_edges:
                            ia, ib = int(ea), int(eb)
                            if ia < n_p and ib < n_p:
                                valley_edge_pts.append((float(pts[ia, 0]), float(pts[ia, 1]), float(pts[ia, 2])))
                                valley_edge_pts.append((float(pts[ib, 0]), float(pts[ib, 1]), float(pts[ib, 2])))
                    else:
                        for ea, eb in cs.proxy.crease_edges:
                            ia, ib = int(ea), int(eb)
                            if ia < n_p and ib < n_p:
                                crease_edge_pts.append((float(pts[ia, 0]), float(pts[ia, 1]), float(pts[ia, 2])))
                                crease_edge_pts.append((float(pts[ib, 0]), float(pts[ib, 1]), float(pts[ib, 2])))
                else:
                    for ea, eb in cs.proxy.proxy_edges:
                        ia, ib = int(ea), int(eb)
                        if ia < n_p and ib < n_p:
                            panel_edge_pts.append((float(pts[ia, 0]), float(pts[ia, 1]), float(pts[ia, 2])))
                            panel_edge_pts.append((float(pts[ib, 0]), float(pts[ib, 1]), float(pts[ib, 2])))

            grabbed_set = {it[0] for it in cs.grab_items} if (cs.grab_active and cs.grab_items) else set()
            if show_points:
                inv_m = cs.proxy.proxy_inv_mass
                for i in range(n_p):
                    coord = (float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2]))
                    if i in grabbed_set:
                        grab_pt_coords.append(coord)
                    elif inv_m[i] <= 0.0:
                        pin_pt_coords.append(coord)
                    else:
                        dyn_pt_coords.append(coord)
            elif show_proxy:
                for pi in cs.proxy.pin_indices:
                    if 0 <= pi < n_p:
                        px, py, pz = float(pts[pi, 0]), float(pts[pi, 1]), float(pts[pi, 2])
                        pin_cross_pts.append((px - cs_sz, py, pz)); pin_cross_pts.append((px + cs_sz, py, pz))
                        pin_cross_pts.append((px, py - cs_sz, pz)); pin_cross_pts.append((px, py + cs_sz, pz))
                        pin_cross_pts.append((px, py, pz - cs_sz)); pin_cross_pts.append((px, py, pz + cs_sz))

            if cs.grab_active and cs.grab_items:
                p0_idx = cs.grab_items[0][0]
                if 0 <= p0_idx < n_p:
                    gt = cs.grab_target_world
                    grab_pts.append((float(pts[p0_idx, 0]), float(pts[p0_idx, 1]), float(pts[p0_idx, 2])))
                    grab_pts.append((gt.x, gt.y, gt.z))
                    g_sz = 0.025
                    grab_pts.append((gt.x - g_sz, gt.y, gt.z)); grab_pts.append((gt.x + g_sz, gt.y, gt.z))
                    grab_pts.append((gt.x, gt.y - g_sz, gt.z)); grab_pts.append((gt.x, gt.y + g_sz, gt.z))
                    grab_pts.append((gt.x, gt.y, gt.z - g_sz)); grab_pts.append((gt.x, gt.y, gt.z + g_sz))

        if not (panel_edge_pts or mountain_edge_pts or valley_edge_pts or crease_edge_pts or dyn_pt_coords or pin_pt_coords or grab_pt_coords or pin_cross_pts or grab_pts):
            return

        def _flush_cloth(a_mul: float, w_mul: float) -> None:
            self._draw_lines(panel_edge_pts, (0.20, 0.85, 1.0, 0.40 * a_mul), 1.05 * w_mul)
            self._draw_lines(mountain_edge_pts, (1.0, 0.34, 0.10, 0.96 * a_mul), 2.4 * w_mul)
            self._draw_lines(valley_edge_pts, (0.92, 0.25, 0.95, 0.96 * a_mul), 2.4 * w_mul)
            self._draw_lines(crease_edge_pts, (1.0, 0.36, 0.12, 0.95 * a_mul), 2.3 * w_mul)
            self._draw_lines(pin_cross_pts, (1.0, 0.85, 0.15, 0.95 * a_mul), 2.0 * w_mul)
            self._draw_lines(grab_pts, (1.0, 1.0, 0.20, 1.0 * a_mul), 2.4 * w_mul)
            self._draw_points(dyn_pt_coords, (0.22, 1.0, 0.68, 0.92 * a_mul), pt_sz * w_mul)
            self._draw_points(pin_pt_coords, (1.0, 0.82, 0.12, 1.0 * a_mul), (pt_sz + 2.5) * w_mul)
            self._draw_points(grab_pt_coords, (1.0, 1.0, 0.20, 1.0 * a_mul), (pt_sz + 3.0) * w_mul)

        if depth_mode == "XRAY":
            gpu.state.depth_test_set("GREATER")
            _flush_cloth(xray_op, 0.75)
            gpu.state.depth_test_set("LESS_EQUAL")
            _flush_cloth(1.0, 1.0)
        else:
            gpu.state.depth_test_set("NONE" if depth_mode == "IN_FRONT" else "LESS_EQUAL")
            _flush_cloth(1.0, 1.0)
        gpu.state.point_size_set(1.0)

    def _draw_callback(self) -> None:
        if bpy.app.background:
            return
        prev_blend = None
        prev_depth = None
        prev_depth_mask = None
        try:
            from ..core.manager import SimulationManager

            mgr = SimulationManager.get_instance()
            mgr.schedule_deferred_bone_sync_if_needed(bpy.context)
            armatures = [
                o
                for o in bpy.data.objects
                if _should_draw_armature_gizmo(o)
            ]
            standalone_meshes = [
                o
                for o in bpy.data.objects
                if _should_draw_standalone_cloth_gizmo(o)
            ]
            if not armatures and not standalone_meshes:
                return

            prev_blend = gpu.state.blend_get()
            prev_depth = gpu.state.depth_test_get()
            prev_depth_mask = gpu.state.depth_mask_get()
            gpu.state.blend_set("ALPHA")
            gpu.state.depth_mask_set(False)

            y_up = Vector((0.0, 1.0, 0.0))

            for arm_obj in armatures:
                sim_pg = arm_obj.xpbd_bone_physics
                sess = mgr.get_or_create_session(arm_obj)
                has_bones = sess.ensure_built(arm_obj, preserve_state=True) and (sess.solver is not None) and bool(sess.mapped_bodies)
                depth_mode = getattr(sim_pg, "gizmo_depth_mode", "XRAY")
                xray_op = clamp(float(getattr(sim_pg, "gizmo_xray_opacity", 0.40)), 0.05, 1.0)
                display_style = getattr(sim_pg, "gizmo_display_style", "WIRE")
                solid_opacity = clamp(float(getattr(sim_pg, "gizmo_solid_opacity", 1.0)), 0.05, 1.0)
                want_solid = display_style in ("SOLID", "SOLID_WIRE")
                want_shape_wire = display_style in ("WIRE", "SOLID_WIRE")

                if not has_bones:
                    if sim_pg.gizmo_show_colliders and sim_pg.colliders:
                        col_pts: List[Tuple[float, float, float]] = []
                        col_sel: List[Tuple[float, float, float]] = []
                        solid_descs = []
                        for c_idx, col_pg in enumerate(sim_pg.colliders):
                            if not col_pg.enabled:
                                continue
                            xf = sess.compute_collider_world_transform(arm_obj, col_pg)
                            if xf is None:
                                continue
                            is_sel = (c_idx == sim_pg.active_collider_index)
                            if want_shape_wire:
                                dst = col_sel if is_sel else col_pts
                                if col_pg.shape_type == "SPHERE":
                                    _append_sphere_wire(dst, xf, float(col_pg.radius), 14)
                                elif col_pg.shape_type == "CAPSULE":
                                    _append_capsule_wire(dst, xf, float(col_pg.radius), float(col_pg.height), 12)
                                elif col_pg.shape_type == "BOX":
                                    _append_box_wire(dst, xf, Vector(col_pg.box_size) * 0.5)
                                elif col_pg.shape_type == "ROUNDED_BOX":
                                    _append_rounded_box_wire(dst, xf, Vector(col_pg.box_size) * 0.5, float(col_pg.corner_radius), 2)
                                elif col_pg.shape_type == "PLANE":
                                    _append_plane_grid_wire(dst, xf, 0.8)
                            if want_solid:
                                c_rgb = (1.0, 0.55, 0.15) if is_sel else (0.15, 0.85, 0.75)
                                p = (float(xf.translation.x), float(xf.translation.y), float(xf.translation.z))
                                rot3 = np.array(xf.to_3x3(), dtype=np.float32)
                                st = col_pg.shape_type
                                if st == "SPHERE":
                                    dims = (float(col_pg.radius),)
                                elif st == "CAPSULE":
                                    dims = (float(col_pg.radius), float(col_pg.height))
                                elif st == "BOX":
                                    dims = (float(col_pg.box_size[0]) * 0.5, float(col_pg.box_size[1]) * 0.5, float(col_pg.box_size[2]) * 0.5)
                                elif st == "ROUNDED_BOX":
                                    dims = (float(col_pg.box_size[0]) * 0.5, float(col_pg.box_size[1]) * 0.5, float(col_pg.box_size[2]) * 0.5, float(col_pg.corner_radius))
                                else:
                                    dims = (0.8,)
                                solid_descs.append((st, p, rot3, dims, (c_rgb[0], c_rgb[1], c_rgb[2], solid_opacity)))
                        if want_solid and solid_descs:
                            need_sort = (solid_opacity < 0.99) or (depth_mode == "IN_FRONT")
                            sort_dir, _ = self._get_sort_view_dir(need_sort)
                            pos_np, nor_np, col_np, idx_np = build_solid_shapes_arrays(solid_descs, sort_view_dir=sort_dir)
                            sb = self._solid_renderer.build_batch(pos_np, nor_np, col_np, idx_np)
                            self._draw_solid_batch(sb, depth_mode, xray_op, solid_opacity, False, display_style)
                        if want_shape_wire:
                            gpu.state.depth_test_set("NONE" if depth_mode == "IN_FRONT" else "LESS_EQUAL")
                            self._draw_lines(col_pts, (0.15, 0.85, 0.75, 0.55), 1.2)
                            self._draw_lines(col_sel, (1.0, 0.55, 0.15, 0.95), 2.2)
                    self._draw_cloth_overlays(sim_pg, list(sess.cloth_sessions.values()), depth_mode, xray_op)
                    continue

                solver = sess.solver

                if solver.has_fast_gizmo:
                    gt0 = time.perf_counter()
                    shader, batch, _nv, cone_batch, solid_batch, solid_has_dimmed = self._prepare_fast_gizmo_batch(arm_obj, sim_pg, sess)
                    if want_solid and solid_batch is not None:
                        self._draw_solid_batch(solid_batch, depth_mode, xray_op, solid_opacity, solid_has_dimmed, display_style)
                    cached_entry = self._fast_cache.get(int(arm_obj.session_uid))
                    axis_batch = cached_entry.get("axis_batch") if cached_entry else None
                    xray_batch = cached_entry.get("xray_batch") if cached_entry else None
                    xray_axis_batch = cached_entry.get("xray_axis_batch") if cached_entry else None
                    if depth_mode == "XRAY":
                        gpu.state.depth_test_set("GREATER")
                        if xray_batch is not None:
                            self._draw_smooth_batch(shader, xray_batch, 1.2)
                        if xray_axis_batch is not None:
                            self._draw_smooth_batch(shader, xray_axis_batch, 1.8)
                        if cone_batch is not None:
                            self._draw_uniform_batch(self._ensure_shader(), cone_batch, (0.85, 0.55, 1.0, 0.70 * xray_op), 1.0)
                        gpu.state.depth_test_set("LESS_EQUAL")
                        if batch is not None:
                            self._draw_smooth_batch(shader, batch, 1.6)
                        if axis_batch is not None:
                            self._draw_smooth_batch(shader, axis_batch, 2.4)
                        if cone_batch is not None:
                            self._draw_uniform_batch(self._ensure_shader(), cone_batch, (0.85, 0.55, 1.0, 0.70), 1.2)
                    else:
                        gpu.state.depth_test_set("NONE" if depth_mode == "IN_FRONT" else "LESS_EQUAL")
                        if batch is not None:
                            self._draw_smooth_batch(shader, batch, 1.6)
                        if axis_batch is not None:
                            self._draw_smooth_batch(shader, axis_batch, 2.4)
                        if cone_batch is not None:
                            self._draw_uniform_batch(self._ensure_shader(), cone_batch, (0.85, 0.55, 1.0, 0.70), 1.2)
                    self._draw_cloth_overlays(sim_pg, list(sess.cloth_sessions.values()), depth_mode, xray_op)
                    sess.last_profile["gizmo_ms"] = (time.perf_counter() - gt0) * 1e3
                    continue

                gt0 = time.perf_counter()
                n, p_buf, q_buf = solver.get_body_poses_bulk(
                    len(sess.mapped_bodies), sess._out_pos_buf, sess._out_quat_buf
                )
                body_pos = [Vector((float(p_buf[i, 0]), float(p_buf[i, 1]), float(p_buf[i, 2]))) for i in range(n)]
                body_quat = [xpbd_quat_to_bl(q_buf[i]) for i in range(n)]

                filter_group = sim_pg.active_group_name
                has_filter = bool(filter_group)
                isolate = bool(sim_pg.gizmo_isolate_group)
                color_by_grp = bool(sim_pg.gizmo_color_by_group)
                grabbed_idx = solver.get_grab_body_idx() if solver.is_grab_active() else -1
                selected_chains, active_ind_chain = resolve_viewport_highlighted_chains(arm_obj, sim_pg, sess)

                buckets: Dict[str, List[Tuple[float, float, float]]] = {
                    "kinematic": [],
                    "driven": [],
                    "dynamic": [],
                    "highlighted": [],
                    "selected_chains": [],
                    "active_chain": [],
                }
                group_buckets: Dict[str, List[Tuple[float, float, float]]] = {}

                # 1. Bodies
                if sim_pg.gizmo_show_bodies:
                    for idx in range(n):
                        mb = sess.mapped_bodies[idx]
                        if mb.is_virtual_anchor:
                            continue
                        is_grabbed = (idx == grabbed_idx)
                        is_chain_sel = mb.chain_idx in selected_chains
                        is_active_ind = (not is_chain_sel) and (mb.chain_idx == active_ind_chain)
                        matches = is_grabbed or is_chain_sel or is_active_ind or (has_filter and mb.group_name == filter_group)
                        if has_filter and isolate and not matches:
                            continue

                        if is_grabbed:
                            dst = buckets["highlighted"]
                        elif is_chain_sel:
                            dst = buckets["selected_chains"]
                        elif is_active_ind:
                            dst = buckets["active_chain"]
                        elif mb.mode == BodyMode.KINEMATIC:
                            dst = buckets["kinematic"]
                        elif matches:
                            dst = buckets["highlighted"]
                        elif color_by_grp and mb.group_name:
                            dst = group_buckets.setdefault(mb.group_name, [])
                        elif mb.mode == BodyMode.DRIVEN:
                            dst = buckets["driven"]
                        else:
                            dst = buckets["dynamic"]

                        p = body_pos[idx]
                        q = body_quat[idx]
                        if mb.shape_type == BodyShapeType.SPHERE:
                            _append_sphere_wire(dst, Matrix.Translation(p) @ q.to_matrix().to_4x4(), mb.radius, 10)
                        elif mb.shape_type == BodyShapeType.BOX:
                            qf = (q @ mb.shape_local_quat_bl).normalized()
                            _append_box_wire(dst, Matrix.Translation(p) @ qf.to_matrix().to_4x4(), mb.box_half_extents)
                        elif mb.shape_type == BodyShapeType.ROUNDED_BOX:
                            qf = (q @ mb.shape_local_quat_bl).normalized()
                            _append_rounded_box_wire(
                                dst, Matrix.Translation(p) @ qf.to_matrix().to_4x4(), mb.box_half_extents, mb.corner_radius, 2
                            )
                        else:
                            qf = (q @ quat_from_to(y_up, mb.shape_axis_local)).normalized()
                            _append_capsule_wire(
                                dst,
                                Matrix.Translation(p) @ qf.to_matrix().to_4x4(),
                                mb.radius,
                                (mb.half_length + mb.radius) * 2.0,
                                10,
                            )

                # 2. Neighbor links
                link_pts: List[Tuple[float, float, float]] = []
                if sim_pg.gizmo_show_neighbor_links and sess.neighbor_link_descs:
                    for ia, ib, la, lb in sess.neighbor_link_descs:
                        if ia >= n or ib >= n:
                            continue
                        if has_filter and isolate:
                            ma = sess.mapped_bodies[ia].group_name == filter_group
                            mb_ok = sess.mapped_bodies[ib].group_name == filter_group
                            if not ma and not mb_ok:
                                continue
                        pa = body_pos[ia] + (body_quat[ia] @ la)
                        pb = body_pos[ib] + (body_quat[ib] @ lb)
                        link_pts.append(tuple(pa))
                        link_pts.append(tuple(pb))

                # 3. Joint cones
                cone_pts: List[Tuple[float, float, float]] = []
                if sim_pg.gizmo_show_joint_cones and sess.joint_cones:
                    for jc in sess.joint_cones:
                        if jc.parent_body_idx < 0 or jc.parent_body_idx >= n:
                            continue
                        if has_filter and isolate and jc.group_name != filter_group:
                            continue
                        pa = body_pos[jc.parent_body_idx]
                        qa = body_quat[jc.parent_body_idx]
                        anchor_w = pa + (qa @ jc.local_anchor_a)
                        frame_w = (qa @ jc.local_frame_a_bl).normalized()
                        if jc.joint_type == JointType.HINGE:
                            r = 0.055
                            segs = 10
                            span = jc.hinge_max - jc.hinge_min
                            prev_pt = None
                            for s in range(segs + 1):
                                a = jc.hinge_min + (span * s) / segs
                                pt = anchor_w + (frame_w @ Vector((0.0, math.cos(a) * r, math.sin(a) * r)))
                                if s == 0 or s == segs:
                                    cone_pts.append(tuple(anchor_w))
                                    cone_pts.append(tuple(pt))
                                if prev_pt is not None:
                                    cone_pts.append(tuple(prev_pt))
                                    cone_pts.append(tuple(pt))
                                prev_pt = pt
                        else:
                            h = 0.06
                            rx = math.tan(clamp(jc.swing_z, 0.01, 1.45)) * h
                            rz = math.tan(clamp(jc.swing_x, 0.01, 1.45)) * h
                            segs = 12
                            prev_pt = None
                            for s in range(segs + 1):
                                a = (2.0 * math.pi * s) / segs
                                pt = anchor_w + (frame_w @ Vector((math.cos(a) * rx, h, math.sin(a) * rz)))
                                if s < segs and (s % 3 == 0):
                                    cone_pts.append(tuple(anchor_w))
                                    cone_pts.append(tuple(pt))
                                if prev_pt is not None:
                                    cone_pts.append(tuple(prev_pt))
                                    cone_pts.append(tuple(pt))
                                prev_pt = pt

                # 4. Colliders
                col_pts: List[Tuple[float, float, float]] = []
                col_sel_pts: List[Tuple[float, float, float]] = []
                if sim_pg.gizmo_show_colliders:
                    for c_idx, col_pg in enumerate(sim_pg.colliders):
                        if not col_pg.enabled:
                            continue
                        xf = sess.compute_collider_world_transform(arm_obj, col_pg)
                        if xf is None:
                            continue
                        dst = col_sel_pts if c_idx == sim_pg.active_collider_index else col_pts
                        st = col_pg.shape_type
                        if st == "SPHERE":
                            _append_sphere_wire(dst, xf, float(col_pg.radius), 14)
                        elif st == "CAPSULE":
                            _append_capsule_wire(dst, xf, float(col_pg.radius), float(col_pg.height), 12)
                        elif st == "BOX":
                            _append_box_wire(dst, xf, Vector(col_pg.box_size) * 0.5)
                        elif st == "ROUNDED_BOX":
                            _append_rounded_box_wire(
                                dst, xf, Vector(col_pg.box_size) * 0.5, float(col_pg.corner_radius), 2
                            )
                        elif st == "PLANE":
                            _append_plane_grid_wire(dst, xf, 0.8)

                # 5. Contacts
                contact_pts: List[Tuple[float, float, float]] = []
                if sim_pg.gizmo_show_contacts:
                    for rec in solver.get_last_contacts(512):
                        pw = Vector(rec.world_point_b)
                        nw = Vector(rec.normal)
                        contact_pts.append(tuple(pw))
                        contact_pts.append(tuple(pw + nw * 0.10))

                # 6. Grab line & reticle
                grab_pts: List[Tuple[float, float, float]] = []
                if grabbed_idx >= 0:
                    ga = Vector(solver.get_grab_anchor_world())
                    gt = sess.grab_target_world
                    grab_pts.append(tuple(ga))
                    grab_pts.append(tuple(gt))
                    cs = 0.03
                    grab_pts.append(tuple(gt - Vector((cs, 0.0, 0.0))))
                    grab_pts.append(tuple(gt + Vector((cs, 0.0, 0.0))))
                    grab_pts.append(tuple(gt - Vector((0.0, cs, 0.0))))
                    grab_pts.append(tuple(gt + Vector((0.0, cs, 0.0))))
                    grab_pts.append(tuple(gt - Vector((0.0, 0.0, cs))))
                    grab_pts.append(tuple(gt + Vector((0.0, 0.0, cs))))

                # Flush GPU batches (respecting XRAY / IN_FRONT / OCCLUDED depth mode)
                def _flush_fallback(a_mul: float, w_mul: float) -> None:
                    self._draw_lines(buckets["kinematic"], (0.25, 0.55, 1.0, 0.45 * a_mul), 1.0 * w_mul)
                    self._draw_lines(buckets["dynamic"], (0.25, 0.90, 0.40, 0.75 * a_mul), 1.4 * w_mul)
                    self._draw_lines(buckets["driven"], (1.0, 0.80, 0.25, 0.75 * a_mul), 1.4 * w_mul)
                    for gname, gpts in group_buckets.items():
                        gc = _color_for_group(gname)
                        self._draw_lines(gpts, (gc[0], gc[1], gc[2], gc[3] * a_mul), 1.4 * w_mul)
                    self._draw_lines(buckets["highlighted"], (1.0, 0.95, 0.25, 0.95 * a_mul), 2.2 * w_mul)
                    self._draw_lines(
                        buckets["active_chain"],
                        (_CHAIN_ACTIVE_IND_RGBA[0], _CHAIN_ACTIVE_IND_RGBA[1], _CHAIN_ACTIVE_IND_RGBA[2], _CHAIN_ACTIVE_IND_RGBA[3] * a_mul),
                        2.0 * w_mul,
                    )
                    self._draw_lines(
                        buckets["selected_chains"],
                        (_CHAIN_MULTI_SEL_RGBA[0], _CHAIN_MULTI_SEL_RGBA[1], _CHAIN_MULTI_SEL_RGBA[2], _CHAIN_MULTI_SEL_RGBA[3] * a_mul),
                        2.4 * w_mul,
                    )
                    self._draw_lines(link_pts, (0.20, 0.95, 1.0, 0.65 * a_mul), 1.2 * w_mul)
                    self._draw_lines(cone_pts, (0.85, 0.55, 1.0, 0.70 * a_mul), 1.2 * w_mul)
                    self._draw_lines(col_pts, (0.15, 0.85, 0.75, 0.55 * a_mul), 1.2 * w_mul)
                    self._draw_lines(col_sel_pts, (1.0, 0.55, 0.15, 0.95 * a_mul), 2.2 * w_mul)
                    self._draw_lines(contact_pts, (1.0, 0.25, 0.25, 0.90 * a_mul), 2.0 * w_mul)
                    self._draw_lines(grab_pts, (1.0, 1.0, 0.20, 1.0 * a_mul), 2.6 * w_mul)

                if depth_mode == "XRAY":
                    gpu.state.depth_test_set("GREATER")
                    _flush_fallback(xray_op, 0.75)
                    gpu.state.depth_test_set("LESS_EQUAL")
                    _flush_fallback(1.0, 1.0)
                else:
                    gpu.state.depth_test_set("NONE" if depth_mode == "IN_FRONT" else "LESS_EQUAL")
                    _flush_fallback(1.0, 1.0)
                self._draw_cloth_overlays(sim_pg, list(sess.cloth_sessions.values()), depth_mode, xray_op)
                sess.last_profile["gizmo_ms"] = (time.perf_counter() - gt0) * 1e3

            for mesh_obj in standalone_meshes:
                sim_pg = mesh_obj.xpbd_bone_physics
                cs = mgr.get_or_create_standalone_cloth_session(mesh_obj)
                if sim_pg.cloth_meshes:
                    cs.ensure_built(mesh_obj, sim_pg.cloth_meshes[0], arm_obj=None)
                depth_mode = getattr(sim_pg, "gizmo_depth_mode", "XRAY")
                xray_op = clamp(float(getattr(sim_pg, "gizmo_xray_opacity", 0.40)), 0.05, 1.0)
                display_style = getattr(sim_pg, "gizmo_display_style", "WIRE")
                solid_opacity = clamp(float(getattr(sim_pg, "gizmo_solid_opacity", 1.0)), 0.05, 1.0)
                want_solid = display_style in ("SOLID", "SOLID_WIRE")
                want_shape_wire = display_style in ("WIRE", "SOLID_WIRE")
                if sim_pg.gizmo_show_colliders and sim_pg.colliders:
                    col_pts: List[Tuple[float, float, float]] = []
                    col_sel: List[Tuple[float, float, float]] = []
                    solid_descs = []
                    for c_idx, col_pg in enumerate(sim_pg.colliders):
                        if not col_pg.enabled:
                            continue
                        loc = Matrix.Translation(col_pg.offset_location)
                        rot = col_pg.offset_rotation_euler.to_matrix().to_4x4()
                        xf = loc @ rot
                        if col_pg.attach_mode == "OBJECT" and col_pg.target_object is not None:
                            xf = col_pg.target_object.matrix_world @ xf
                        is_sel = (c_idx == sim_pg.active_collider_index)
                        if want_shape_wire:
                            dst = col_sel if is_sel else col_pts
                            if col_pg.shape_type == "SPHERE":
                                _append_sphere_wire(dst, xf, float(col_pg.radius), 14)
                            elif col_pg.shape_type == "CAPSULE":
                                _append_capsule_wire(dst, xf, float(col_pg.radius), float(col_pg.height), 12)
                            elif col_pg.shape_type == "BOX":
                                _append_box_wire(dst, xf, Vector(col_pg.box_size) * 0.5)
                            elif col_pg.shape_type == "ROUNDED_BOX":
                                _append_rounded_box_wire(dst, xf, Vector(col_pg.box_size) * 0.5, float(col_pg.corner_radius), 2)
                            elif col_pg.shape_type == "PLANE":
                                _append_plane_grid_wire(dst, xf, 0.8)
                        if want_solid:
                            c_rgb = (1.0, 0.55, 0.15) if is_sel else (0.15, 0.85, 0.75)
                            p = (float(xf.translation.x), float(xf.translation.y), float(xf.translation.z))
                            rot3 = np.array(xf.to_3x3(), dtype=np.float32)
                            st = col_pg.shape_type
                            if st == "SPHERE":
                                dims = (float(col_pg.radius),)
                            elif st == "CAPSULE":
                                dims = (float(col_pg.radius), float(col_pg.height))
                            elif st == "BOX":
                                dims = (float(col_pg.box_size[0]) * 0.5, float(col_pg.box_size[1]) * 0.5, float(col_pg.box_size[2]) * 0.5)
                            elif st == "ROUNDED_BOX":
                                dims = (float(col_pg.box_size[0]) * 0.5, float(col_pg.box_size[1]) * 0.5, float(col_pg.box_size[2]) * 0.5, float(col_pg.corner_radius))
                            else:
                                dims = (0.8,)
                            solid_descs.append((st, p, rot3, dims, (c_rgb[0], c_rgb[1], c_rgb[2], solid_opacity)))
                    if want_solid and solid_descs:
                        need_sort = (solid_opacity < 0.99) or (depth_mode == "IN_FRONT")
                        sort_dir, _ = self._get_sort_view_dir(need_sort)
                        pos_np, nor_np, col_np, idx_np = build_solid_shapes_arrays(solid_descs, sort_view_dir=sort_dir)
                        sb = self._solid_renderer.build_batch(pos_np, nor_np, col_np, idx_np)
                        self._draw_solid_batch(sb, depth_mode, xray_op, solid_opacity, False, display_style)
                    if want_shape_wire:
                        gpu.state.depth_test_set("NONE" if depth_mode == "IN_FRONT" else "LESS_EQUAL")
                        self._draw_lines(col_pts, (0.15, 0.85, 0.75, 0.55), 1.2)
                        self._draw_lines(col_sel, (1.0, 0.55, 0.15, 0.95), 2.2)
                self._draw_cloth_overlays(sim_pg, [cs], depth_mode, xray_op)
        except Exception:
            pass
        finally:
            gpu.state.face_culling_set("NONE")
            if prev_blend is not None:
                gpu.state.blend_set(prev_blend)
            if prev_depth is not None:
                gpu.state.depth_test_set(prev_depth)
            if prev_depth_mask is not None:
                gpu.state.depth_mask_set(prev_depth_mask)
