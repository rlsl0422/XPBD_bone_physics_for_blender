"""Modal 3D viewport interactive bone-chain selector (pick End Bone -> climb Parents -> click Apply)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import bpy
from bpy.props import EnumProperty
from bpy.types import Operator
from bpy_extras import view3d_utils
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from ..core.auto_setup import (
    add_chain_from_root_bone,
    apply_single_bone_default_dimensions,
    expand_chain_bones,
)
from ..core.curve_store import ensure_all_group_curves
from ..properties import refresh_groups_cache, set_syncing_ui
from .operators import (
    _copy_chain_group_tuning,
    _first_group_chain,
    _rebuild_and_redraw,
    _select_group_by_name,
)


_TARGET_MODE_ITEMS = [
    ("ACTIVE_GROUP", "Active Group", "Add or assign picked chain to the active Chain Group"),
    ("NEW_GROUP", "New Group", "Create a new Chain Group from the picked chain"),
    ("UPDATE_ACTIVE_CHAIN", "Update Active Chain", "Update the active chain's Root Bone and End Bone"),
]

_COLOR_SKEL_HINT = (0.55, 0.78, 0.95, 0.35)
_COLOR_CYAN = (0.15, 0.95, 1.0, 1.0)
_COLOR_MAGENTA = (1.0, 0.15, 0.85, 1.0)
_COLOR_YELLOW = (1.0, 0.92, 0.15, 1.0)
_COLOR_NEXT_PARENT = (0.85, 0.85, 0.85, 0.45)
_COLOR_RUBBER = (0.85, 0.96, 1.0, 0.70)
_COLOR_RING = (0.15, 0.95, 1.0, 0.65)


class _OverlayState:
    arm_name: str = ""
    phase: str = "PICK_END"
    hover_bone: str = ""
    ancestors: List[str] = []
    depth: int = 0
    click_xy: Tuple[float, float] = (0.0, 0.0)
    mouse_xy: Tuple[float, float] = (0.0, 0.0)

    @classmethod
    def clear(cls) -> None:
        cls.arm_name = ""
        cls.phase = "PICK_END"
        cls.hover_bone = ""
        cls.ancestors = []
        cls.depth = 0
        cls.click_xy = (0.0, 0.0)
        cls.mouse_xy = (0.0, 0.0)


def build_parent_ancestor_chain(arm_data, end_bone_name: str) -> List[str]:
    """Return [end_bone, parent, grandparent, ...] walking bone.parent relations."""
    if arm_data is None or not end_bone_name:
        return []
    bones = getattr(arm_data, "bones", None)
    if bones is None or end_bone_name not in bones:
        return []
    chain: List[str] = []
    seen: Set[str] = set()
    cur = bones[end_bone_name]
    while cur is not None and cur.name not in seen:
        seen.add(cur.name)
        chain.append(cur.name)
        cur = cur.parent
    return chain


def point_to_segment_2d_dist(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    """Return Euclidean distance in pixels from (px, py) to 2D segment (ax, ay)-(bx, by)."""
    dx = bx - ax
    dy = by - ay
    len2 = dx * dx + dy * dy
    if len2 <= 1e-8:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len2))
    return math.hypot(px - (ax + dx * t), py - (ay + dy * t))


def get_bone_world_endpoints(arm_obj, bone_name: str) -> Optional[Tuple[Vector, Vector]]:
    """Return world-space (head, tail) Vectors for bone_name in Edit, Pose, or Rest mode."""
    if arm_obj is None or getattr(arm_obj, "data", None) is None or not bone_name:
        return None
    mw = arm_obj.matrix_world
    if getattr(arm_obj, "mode", "OBJECT") == "EDIT" and getattr(arm_obj.data, "edit_bones", None):
        eb = arm_obj.data.edit_bones.get(bone_name)
        if eb is not None:
            return (mw @ eb.head.copy(), mw @ eb.tail.copy())
    pose = getattr(arm_obj, "pose", None)
    if pose is not None:
        pb = pose.bones.get(bone_name)
        if pb is not None:
            return (mw @ pb.head.copy(), mw @ pb.tail.copy())
    b = arm_obj.data.bones.get(bone_name)
    if b is not None:
        return (mw @ b.head_local.copy(), mw @ b.tail_local.copy())
    return None


def _project_bone_2d(
    arm_obj, region, rv3d, bone_name: str
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]:
    """Project bone endpoints to (seg_2d_head, seg_2d_tail, cam_depth) or None if off-camera."""
    pts = get_bone_world_endpoints(arm_obj, bone_name)
    if pts is None or region is None or rv3d is None:
        return None
    h_w, t_w = pts
    mid_w = (h_w + t_w) * 0.5
    cam_pos = rv3d.view_matrix @ mid_w
    if getattr(rv3d, "is_perspective", True) and cam_pos.z >= 0.0:
        return None
    p0 = view3d_utils.location_3d_to_region_2d(region, rv3d, h_w, default=None)
    p1 = view3d_utils.location_3d_to_region_2d(region, rv3d, t_w, default=None)
    if p0 is None and p1 is None:
        return None
    if p0 is None:
        p0 = p1
    elif p1 is None:
        p1 = p0
    return ((float(p0.x), float(p0.y)), (float(p1.x), float(p1.y)), float(-cam_pos.z))


def pick_bone_in_viewport_2d(
    arm_obj,
    region,
    rv3d,
    mouse_xy: Tuple[float, float],
    max_px: float = 28.0,
) -> Optional[str]:
    """Find the closest visible Armature bone to mouse_xy within max_px in screen space."""
    if arm_obj is None or getattr(arm_obj, "data", None) is None or region is None or rv3d is None:
        return None
    mx, my = float(mouse_xy[0]), float(mouse_xy[1])
    candidates: List[Tuple[float, float, str]] = []
    for b in arm_obj.data.bones:
        if getattr(b, "hide", False):
            continue
        proj = _project_bone_2d(arm_obj, region, rv3d, b.name)
        if proj is None:
            continue
        (ax, ay), (bx, by), cam_depth = proj
        d_px = point_to_segment_2d_dist(mx, my, ax, ay, bx, by)
        if d_px <= max_px:
            candidates.append((d_px, cam_depth, b.name))
    if not candidates:
        return None
    min_d = min(c[0] for c in candidates)
    near_best = [c for c in candidates if c[0] <= min_d + 4.0]
    near_best.sort(key=lambda c: (c[1], c[0]))
    return near_best[0][2]


def compute_climb_depth_from_mouse(
    click_xy: Tuple[float, float],
    mouse_xy: Tuple[float, float],
    max_depth: int,
    step_px: float = 18.0,
    deadzone_px: float = 14.0,
) -> int:
    """Expand parent-chain selection monotonically with mouse travel distance from click_xy."""
    if max_depth <= 0 or step_px <= 1e-4:
        return 0
    dist = math.hypot(float(mouse_xy[0]) - float(click_xy[0]), float(mouse_xy[1]) - float(click_xy[1]))
    if dist < deadzone_px:
        return 0
    return min(max_depth, 1 + int((dist - deadzone_px) // step_px))


def apply_interactive_chain_selection(
    context,
    arm_obj,
    root_bone: str,
    end_bone: str,
    target_mode: str = "ACTIVE_GROUP",
) -> Tuple[bool, str]:
    """Create or update a ChainConfig from the interactively picked (root_bone, end_bone)."""
    if arm_obj is None or getattr(arm_obj, "type", None) != "ARMATURE":
        return (False, "Active object is not an Armature")
    seq = expand_chain_bones(arm_obj.data, root_bone, end_bone)
    if not seq:
        return (False, "Picked bones do not form a valid parent-child chain")

    sim_pg = arm_obj.xpbd_bone_physics

    if target_mode == "UPDATE_ACTIVE_CHAIN" and 0 <= sim_pg.active_chain_index < len(sim_pg.chains):
        ch = sim_pg.chains[sim_pg.active_chain_index]
        grp = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
        set_syncing_ui(True)
        try:
            ch.root_bone = root_bone
            ch.end_bone = end_bone
            sim_pg.is_setup = True
        finally:
            set_syncing_ui(False)
        refresh_groups_cache(sim_pg)
        _select_group_by_name(sim_pg, grp)
        ensure_all_group_curves(arm_obj)
        _rebuild_and_redraw(context, arm_obj, preserve_state=True)
        return (True, f"Updated '{ch.chain_name}': {root_bone} -> {end_bone} ({len(seq)} bones)")

    if target_mode in ("ACTIVE_GROUP", "UPDATE_ACTIVE_CHAIN") and sim_pg.active_group_name:
        target_grp = sim_pg.active_group_name
        rep_ch = _first_group_chain(sim_pg, target_grp)

        existing_idx = -1
        for i, ch in enumerate(sim_pg.chains):
            if ch.root_bone == root_bone:
                existing_idx = i
                break

        if existing_idx >= 0:
            ch = sim_pg.chains[existing_idx]
            set_syncing_ui(True)
            try:
                ch.end_bone = end_bone
                ch.group_name = target_grp
                if rep_ch is not None and rep_ch != ch:
                    _copy_chain_group_tuning(rep_ch, ch)
                sim_pg.is_setup = True
            finally:
                set_syncing_ui(False)
            sel_chain_idx = existing_idx
        else:
            cfg = add_chain_from_root_bone(
                arm_obj, root_bone, preset=sim_pg.new_chain_preset, group_name=target_grp
            )
            set_syncing_ui(True)
            try:
                cfg.end_bone = end_bone
                if rep_ch is not None:
                    _copy_chain_group_tuning(rep_ch, cfg)
                else:
                    apply_single_bone_default_dimensions(cfg, arm_obj.data, root_bone, end_bone)
            finally:
                set_syncing_ui(False)
            sel_chain_idx = len(sim_pg.chains) - 1

        refresh_groups_cache(sim_pg)
        _select_group_by_name(sim_pg, target_grp)
        sim_pg.active_chain_index = max(0, min(sel_chain_idx, len(sim_pg.chains) - 1))
        ensure_all_group_curves(arm_obj)
        _rebuild_and_redraw(context, arm_obj, preserve_state=True)
        return (True, f"Group '{target_grp}': {root_bone} -> {end_bone} ({len(seq)} bones)")

    # NEW_GROUP (or fallback when no active group exists)
    base = (root_bone.split("_")[0].split(".")[0] or "Custom").strip() or "Custom"
    existing_groups = {
        ((ch.group_name or ch.chain_name or "Misc").strip() or "Misc") for ch in sim_pg.chains
    }
    new_grp = base
    suffix = 2
    while new_grp in existing_groups:
        new_grp = f"{base}_{suffix}"
        suffix += 1

    cfg = add_chain_from_root_bone(
        arm_obj, root_bone, preset=sim_pg.new_chain_preset, group_name=new_grp
    )
    set_syncing_ui(True)
    try:
        cfg.end_bone = end_bone
        apply_single_bone_default_dimensions(cfg, arm_obj.data, root_bone, end_bone)
    finally:
        set_syncing_ui(False)

    refresh_groups_cache(sim_pg)
    _select_group_by_name(sim_pg, new_grp)
    sim_pg.active_chain_index = max(0, len(sim_pg.chains) - 1)
    ensure_all_group_curves(arm_obj)
    _rebuild_and_redraw(context, arm_obj, preserve_state=True)
    return (True, f"Created group '{new_grp}': {root_bone} -> {end_bone} ({len(seq)} bones)")


def _append_diamond(
    verts: List[Tuple[float, float, float]],
    cols: List[Tuple[float, float, float, float]],
    center: Vector,
    radius: float,
    rgba: Tuple[float, float, float, float],
) -> None:
    pts = (
        center + Vector((radius, 0.0, 0.0)),
        center + Vector((-radius, 0.0, 0.0)),
        center + Vector((0.0, radius, 0.0)),
        center + Vector((0.0, -radius, 0.0)),
        center + Vector((0.0, 0.0, radius)),
        center + Vector((0.0, 0.0, -radius)),
    )
    edges = (
        (0, 2), (2, 1), (1, 3), (3, 0),
        (4, 0), (4, 1), (4, 2), (4, 3),
        (5, 0), (5, 1), (5, 2), (5, 3),
    )
    for ia, ib in edges:
        verts.append((pts[ia].x, pts[ia].y, pts[ia].z))
        verts.append((pts[ib].x, pts[ib].y, pts[ib].z))
        cols.append(rgba)
        cols.append(rgba)


def _draw_smooth_color_lines(
    verts: List[Tuple[float, float, float]],
    cols: List[Tuple[float, float, float, float]],
    line_width: float = 3.5,
    depth_test: Optional[str] = None,
) -> None:
    if not verts:
        return
    try:
        shader = gpu.shader.from_builtin("POLYLINE_SMOOTH_COLOR")
        is_poly = True
    except Exception:
        shader = gpu.shader.from_builtin("SMOOTH_COLOR")
        is_poly = False

    batch = batch_for_shader(shader, "LINES", {"pos": verts, "color": cols})
    prev_blend = gpu.state.blend_get()
    prev_depth = gpu.state.depth_test_get()
    try:
        gpu.state.blend_set("ALPHA")
        if depth_test is not None:
            gpu.state.depth_test_set(depth_test)
        shader.bind()
        if is_poly:
            region = getattr(bpy.context, "region", None)
            if region is not None:
                shader.uniform_float("viewportSize", (float(region.width), float(region.height)))
            shader.uniform_float("lineWidth", float(line_width))
        batch.draw(shader)
    finally:
        if depth_test is not None:
            gpu.state.depth_test_set(prev_depth)
        gpu.state.blend_set(prev_blend)


def _draw_chain_select_overlay() -> None:
    if not _OverlayState.arm_name:
        return
    arm = bpy.data.objects.get(_OverlayState.arm_name)
    if arm is None or arm.type != "ARMATURE":
        return

    verts: List[Tuple[float, float, float]] = []
    cols: List[Tuple[float, float, float, float]] = []

    if _OverlayState.phase == "PICK_END":
        for b in arm.data.bones:
            if getattr(b, "hide", False):
                continue
            pts_b = get_bone_world_endpoints(arm, b.name)
            if pts_b is not None:
                verts.extend(((pts_b[0].x, pts_b[0].y, pts_b[0].z), (pts_b[1].x, pts_b[1].y, pts_b[1].z)))
                cols.extend((_COLOR_SKEL_HINT, _COLOR_SKEL_HINT))
        if _OverlayState.hover_bone:
            pts = get_bone_world_endpoints(arm, _OverlayState.hover_bone)
            if pts is not None:
                h_w, t_w = pts
                blen = max(0.02, (t_w - h_w).length)
                r = min(0.035, max(0.008, blen * 0.22))
                verts.extend(((h_w.x, h_w.y, h_w.z), (t_w.x, t_w.y, t_w.z)))
                cols.extend((_COLOR_CYAN, _COLOR_CYAN))
                _append_diamond(verts, cols, h_w, r, _COLOR_CYAN)
                _append_diamond(verts, cols, t_w, r * 0.75, _COLOR_CYAN)
    elif _OverlayState.phase == "CLIMB_PARENT" and _OverlayState.ancestors:
        anc = _OverlayState.ancestors
        d = max(0, min(_OverlayState.depth, len(anc) - 1))

        prev_head: Optional[Vector] = None
        for i in range(d + 1):
            pts = get_bone_world_endpoints(arm, anc[i])
            if pts is None:
                continue
            h_w, t_w = pts
            verts.extend(((h_w.x, h_w.y, h_w.z), (t_w.x, t_w.y, t_w.z)))
            cols.extend((_COLOR_MAGENTA, _COLOR_MAGENTA))
            if prev_head is not None and (prev_head - t_w).length > 1e-4:
                verts.extend(((prev_head.x, prev_head.y, prev_head.z), (t_w.x, t_w.y, t_w.z)))
                cols.extend((_COLOR_MAGENTA, _COLOR_MAGENTA))
            prev_head = h_w

        # End bone cyan marker
        pts_end = get_bone_world_endpoints(arm, anc[0])
        if pts_end is not None:
            r_end = min(0.03, max(0.008, (pts_end[1] - pts_end[0]).length * 0.22))
            _append_diamond(verts, cols, (pts_end[0] + pts_end[1]) * 0.5, r_end, _COLOR_CYAN)

        # Current top root yellow marker
        pts_root = get_bone_world_endpoints(arm, anc[d])
        if pts_root is not None:
            r_rt = min(0.04, max(0.011, (pts_root[1] - pts_root[0]).length * 0.28))
            _append_diamond(verts, cols, pts_root[0], r_rt, _COLOR_YELLOW)

        # Next parent preview in faint white-gray
        if d + 1 < len(anc):
            pts_next = get_bone_world_endpoints(arm, anc[d + 1])
            if pts_next is not None:
                h_n, t_n = pts_next
                verts.extend(((h_n.x, h_n.y, h_n.z), (t_n.x, t_n.y, t_n.z)))
                cols.extend((_COLOR_NEXT_PARENT, _COLOR_NEXT_PARENT))

    _draw_smooth_color_lines(verts, cols, line_width=3.5, depth_test="NONE")


def _draw_chain_select_pixel_guide() -> None:
    if not _OverlayState.arm_name or _OverlayState.phase != "CLIMB_PARENT":
        return
    cx, cy = _OverlayState.click_xy
    mx, my = _OverlayState.mouse_xy
    verts: List[Tuple[float, float, float]] = []
    cols: List[Tuple[float, float, float, float]] = []

    segs = 16
    rad = 14.0
    for i in range(segs):
        a0 = (2.0 * math.pi * i) / segs
        a1 = (2.0 * math.pi * (i + 1)) / segs
        verts.append((cx + math.cos(a0) * rad, cy + math.sin(a0) * rad, 0.0))
        verts.append((cx + math.cos(a1) * rad, cy + math.sin(a1) * rad, 0.0))
        cols.extend((_COLOR_RING, _COLOR_RING))

    if math.hypot(mx - cx, my - cy) >= 4.0:
        verts.append((cx, cy, 0.0))
        verts.append((mx, my, 0.0))
        cols.extend((_COLOR_RUBBER, _COLOR_RUBBER))

    _draw_smooth_color_lines(verts, cols, line_width=1.8, depth_test=None)


def _snapshot_bone_selection(arm_obj) -> Tuple[List[str], str]:
    sel: List[str] = []
    if arm_obj is None or getattr(arm_obj, "data", None) is None:
        return (sel, "")
    active_b = arm_obj.data.bones.active.name if arm_obj.data.bones.active else ""
    if getattr(arm_obj, "mode", "OBJECT") == "EDIT" and getattr(arm_obj.data, "edit_bones", None):
        sel = [eb.name for eb in arm_obj.data.edit_bones if getattr(eb, "select", False)]
    elif getattr(arm_obj, "pose", None):
        sel = [pb.name for pb in arm_obj.pose.bones if getattr(pb, "select", False)]
    return (sel, active_b)


def _sync_live_bone_selection(arm_obj, selected_names: Set[str], active_name: str) -> None:
    if arm_obj is None or getattr(arm_obj, "data", None) is None:
        return
    if getattr(arm_obj, "mode", "OBJECT") == "EDIT" and getattr(arm_obj.data, "edit_bones", None):
        for eb in arm_obj.data.edit_bones:
            s = eb.name in selected_names
            eb.select = s
            eb.select_head = s
            eb.select_tail = s
    elif getattr(arm_obj, "pose", None):
        for pb in arm_obj.pose.bones:
            pb.select = pb.name in selected_names
    b = arm_obj.data.bones.get(active_name) if active_name else None
    if b is not None:
        arm_obj.data.bones.active = b


def _find_view3d_window_region(context):
    area = getattr(context, "area", None)
    if area is None or area.type != "VIEW_3D":
        return (None, None)
    win_reg = None
    for reg in area.regions:
        if reg.type == "WINDOW":
            win_reg = reg
            break
    rv3d = None
    space = getattr(area, "spaces", None)
    if space is not None and space.active is not None:
        rv3d = getattr(space.active, "region_3d", None)
    return (win_reg, rv3d)


class XPBDBONE_OT_interactive_chain_select(Operator):
    """Click an End Bone in 3D View, move mouse to climb parent bones, and click again to apply"""

    bl_idname = "xpbdbone.interactive_chain_select"
    bl_label = "Interactive Select"
    bl_options = {"REGISTER", "UNDO"}

    target_mode: EnumProperty(
        name="Target Mode",
        items=_TARGET_MODE_ITEMS,
        default="ACTIVE_GROUP",
    )

    _arm_name: str = ""
    _phase: str = "PICK_END"
    _hover_bone: str = ""
    _end_bone: str = ""
    _ancestors: List[str] = []
    _depth: int = 0
    _manual_offset: int = 0
    _click_xy: Tuple[float, float] = (0.0, 0.0)
    _mouse_xy: Tuple[float, float] = (0.0, 0.0)
    _saved_sel: Tuple[List[str], str] = ([], "")
    _draw_handle = None
    _pixel_handle = None

    @classmethod
    def poll(cls, context):
        obj = getattr(context, "active_object", None)
        return obj is not None and obj.type == "ARMATURE" and hasattr(obj, "xpbd_bone_physics")

    def _update_header_and_overlay(self, context, arm) -> None:
        _OverlayState.arm_name = arm.name
        _OverlayState.phase = self._phase
        _OverlayState.hover_bone = self._hover_bone
        _OverlayState.ancestors = list(self._ancestors)
        _OverlayState.depth = int(self._depth)
        _OverlayState.click_xy = self._click_xy
        _OverlayState.mouse_xy = self._mouse_xy

        if self._phase == "PICK_END":
            hov = f" | Hover: {self._hover_bone}" if self._hover_bone else ""
            msg = f"Step 1/2: Click End Bone in 3D View{hov} | MMB Orbit | RMB/ESC Cancel"
        else:
            root_bn = self._ancestors[self._depth] if self._ancestors else ""
            cnt = self._depth + 1
            msg = (
                f"Step 2/2: Move Mouse to Expand Range ({cnt} bones: {root_bn} -> {self._end_bone}) | "
                "[ ] Fine-Tune | LMB Confirm | RMB/ESC Cancel"
            )
            sel_set = set(self._ancestors[: cnt])
            _sync_live_bone_selection(arm, sel_set, root_bn)

        if context.area:
            context.area.header_text_set(msg)
            context.area.tag_redraw()

    def _finish(self, context, restore_sel: bool) -> None:
        if self._draw_handle is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(self._draw_handle, "WINDOW")
            except Exception:
                pass
            self._draw_handle = None
        if self._pixel_handle is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(self._pixel_handle, "WINDOW")
            except Exception:
                pass
            self._pixel_handle = None
        _OverlayState.clear()

        arm = bpy.data.objects.get(self._arm_name) or getattr(context, "active_object", None)
        if restore_sel and arm is not None:
            _sync_live_bone_selection(arm, set(self._saved_sel[0]), self._saved_sel[1])

        if context.scene and hasattr(context.scene, "xpbd_bone_physics_ui"):
            context.scene.xpbd_bone_physics_ui.is_chain_select_active = False
        if context.area:
            context.area.header_text_set(None)
            context.area.tag_redraw()
        if context.window:
            try:
                context.window.cursor_modal_restore()
            except Exception:
                pass

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Run Interactive Select inside a 3D Viewport")
            return {"CANCELLED"}

        arm = context.active_object
        if arm is None or arm.type != "ARMATURE":
            return {"CANCELLED"}

        self._arm_name = arm.name
        self._phase = "PICK_END"
        self._hover_bone = ""
        self._end_bone = ""
        self._ancestors = []
        self._depth = 0
        self._manual_offset = 0
        self._click_xy = (0.0, 0.0)
        self._mouse_xy = (0.0, 0.0)
        self._saved_sel = _snapshot_bone_selection(arm)

        if context.scene and hasattr(context.scene, "xpbd_bone_physics_ui"):
            context.scene.xpbd_bone_physics_ui.is_chain_select_active = True

        self._draw_handle = bpy.types.SpaceView3D.draw_handler_add(
            _draw_chain_select_overlay, (), "WINDOW", "POST_VIEW"
        )
        self._pixel_handle = bpy.types.SpaceView3D.draw_handler_add(
            _draw_chain_select_pixel_guide, (), "WINDOW", "POST_PIXEL"
        )
        try:
            context.window.cursor_modal_set("EYEDROPPER")
        except Exception:
            pass

        self._update_header_and_overlay(context, arm)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _apply_fine_tune(self, delta: int) -> None:
        max_d = max(0, len(self._ancestors) - 1)
        base = compute_climb_depth_from_mouse(self._click_xy, self._mouse_xy, max_d)
        target_d = max(0, min(max_d, self._depth + delta))
        self._manual_offset = target_d - base
        self._depth = target_d

    def modal(self, context, event):
        arm = bpy.data.objects.get(self._arm_name) or getattr(context, "active_object", None)
        if arm is None or arm.type != "ARMATURE":
            self._finish(context, restore_sel=True)
            return {"CANCELLED"}

        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self._finish(context, restore_sel=True)
            return {"CANCELLED"}

        if (event.shift and event.type == "WHEELUPMOUSE") or (
            event.type in {"RIGHT_BRACKET", "UP_ARROW"} and event.value == "PRESS"
        ):
            if self._phase == "CLIMB_PARENT" and self._ancestors:
                self._apply_fine_tune(+1)
                self._update_header_and_overlay(context, arm)
                return {"RUNNING_MODAL"}

        if (event.shift and event.type == "WHEELDOWNMOUSE") or (
            event.type in {"LEFT_BRACKET", "DOWN_ARROW"} and event.value == "PRESS"
        ):
            if self._phase == "CLIMB_PARENT" and self._ancestors:
                self._apply_fine_tune(-1)
                self._update_header_and_overlay(context, arm)
                return {"RUNNING_MODAL"}

        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
            return {"PASS_THROUGH"}
        if event.alt and event.type == "LEFTMOUSE":
            return {"PASS_THROUGH"}

        win_reg, rv3d = _find_view3d_window_region(context)
        if win_reg is None or rv3d is None:
            return {"PASS_THROUGH"}

        rx = float(event.mouse_x - win_reg.x)
        ry = float(event.mouse_y - win_reg.y)
        in_window = (0.0 <= rx <= float(win_reg.width)) and (0.0 <= ry <= float(win_reg.height))
        if not in_window:
            return {"PASS_THROUGH"}

        if self._phase == "PICK_END":
            if event.type == "MOUSEMOVE":
                self._hover_bone = pick_bone_in_viewport_2d(arm, win_reg, rv3d, (rx, ry)) or ""
                if self._hover_bone:
                    _sync_live_bone_selection(arm, {self._hover_bone}, self._hover_bone)
                self._update_header_and_overlay(context, arm)
                return {"RUNNING_MODAL"}

            if event.type == "LEFTMOUSE" and event.value == "PRESS":
                picked = self._hover_bone or pick_bone_in_viewport_2d(arm, win_reg, rv3d, (rx, ry)) or ""
                if not picked:
                    self.report({"WARNING"}, "No bone found under cursor — click closer to a bone")
                    return {"RUNNING_MODAL"}
                anc = build_parent_ancestor_chain(arm.data, picked)
                if not anc:
                    return {"RUNNING_MODAL"}
                self._end_bone = picked
                self._ancestors = anc
                self._depth = 0
                self._manual_offset = 0
                self._click_xy = (rx, ry)
                self._mouse_xy = (rx, ry)
                self._phase = "CLIMB_PARENT"
                self._update_header_and_overlay(context, arm)
                return {"RUNNING_MODAL"}

            return {"RUNNING_MODAL"}

        # Phase 2: CLIMB_PARENT
        if event.type == "MOUSEMOVE":
            self._mouse_xy = (rx, ry)
            max_d = max(0, len(self._ancestors) - 1)
            base = compute_climb_depth_from_mouse(self._click_xy, self._mouse_xy, max_d)
            self._depth = max(0, min(max_d, base + self._manual_offset))
            self._update_header_and_overlay(context, arm)
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            root_bone = self._ancestors[self._depth]
            end_bone = self._end_bone
            mode = self.target_mode
            self._finish(context, restore_sel=False)
            ok, msg = apply_interactive_chain_selection(context, arm, root_bone, end_bone, target_mode=mode)
            if ok:
                self.report({"INFO"}, msg)
                return {"FINISHED"}
            self.report({"WARNING"}, msg)
            return {"CANCELLED"}

        return {"RUNNING_MODAL"}


CLASSES = (XPBDBONE_OT_interactive_chain_select,)
