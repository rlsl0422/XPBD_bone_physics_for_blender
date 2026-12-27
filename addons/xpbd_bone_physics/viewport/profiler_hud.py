"""Bottom-left 3D Viewport HUD renderer for XPBD performance profiler metrics."""

from __future__ import annotations

from typing import List, Optional, Tuple

import blf
import gpu
from gpu_extras.batch import batch_for_shader

from ..core.xpbd_bridge import XpbdSolver
from ..operators.operators import find_linked_armature


def _resolve_target_object(context) -> Tuple[Optional[object], bool]:
    """Return (sim_obj, is_standalone_cloth) for active standalone cloth or active/linked armature."""
    active = getattr(context, "active_object", None)
    if active is not None and active.type == "MESH" and hasattr(active, "xpbd_bone_physics"):
        if active.xpbd_bone_physics.is_standalone_cloth:
            return (active, True)
    arm = find_linked_armature(active)
    if arm is not None:
        return (arm, False)
    return (None, False)


def _compute_bottom_left_anchor(context, ui_scale: float) -> Tuple[float, float]:
    """Compute safe bottom-left WINDOW pixel coordinates avoiding overlapping Toolbar / Asset Shelf."""
    margin_x = 14.0 * ui_scale
    margin_y = 18.0 * ui_scale
    tools_w = 0.0
    shelf_h = 0.0

    prefs_sys = getattr(getattr(context, "preferences", None), "system", None)
    use_overlap = bool(getattr(prefs_sys, "use_region_overlap", False))
    area = getattr(context, "area", None)
    if use_overlap and area is not None:
        for reg in area.regions:
            if reg.type == "TOOLS" and reg.width > 1:
                tools_w = max(tools_w, float(reg.width))
            elif reg.type in ("ASSET_SHELF", "ASSET_SHELF_HEADER") and reg.height > 1:
                shelf_h += float(reg.height)

    return tools_w + margin_x, shelf_h + margin_y


def _draw_rect_tris(shader, x0: float, y0: float, x1: float, y1: float, rgba: Tuple[float, float, float, float]) -> None:
    verts = ((x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1))
    batch = batch_for_shader(shader, "TRIS", {"pos": verts})
    shader.bind()
    shader.uniform_float("color", rgba)
    batch.draw(shader)


def _draw_rect_border(shader, x0: float, y0: float, x1: float, y1: float, rgba: Tuple[float, float, float, float]) -> None:
    verts = (
        (x0, y0), (x1, y0),
        (x1, y0), (x1, y1),
        (x1, y1), (x0, y1),
        (x0, y1), (x0, y0),
    )
    batch = batch_for_shader(shader, "LINES", {"pos": verts})
    shader.bind()
    shader.uniform_float("color", rgba)
    batch.draw(shader)


def _collect_profiler_lines(target_obj, is_standalone: bool) -> Tuple[List[str], Tuple[float, float, float, float]]:
    from ..core.manager import SimulationManager

    sim_pg = target_obj.xpbd_bone_physics
    mgr = SimulationManager.get_instance()

    if is_standalone:
        cs = mgr.get_standalone_cloth_session(target_obj)
        state_lbl = "FROZEN" if sim_pg.freeze_sim else ("LIVE" if sim_pg.live_viewport_sim else "IDLE")
        accent = (0.25, 0.90, 0.55, 0.95) if state_lbl == "LIVE" else (0.55, 0.65, 0.78, 0.85)
        if cs is None or cs.proxy is None:
            return (
                [
                    f"XPBD Profiler · {target_obj.name} · Cloth · {state_lbl}",
                    "No active cloth session yet (Enable Sim to inspect timings)",
                ],
                accent,
            )
        return (
            [
                f"XPBD Profiler · {target_obj.name} · Cloth · {state_lbl}",
                f"Verts {len(cs.proxy.proxy_inv_mass)} · Step {cs.last_step_ms:.2f} ms",
            ],
            accent,
        )

    sess = mgr.get_session(target_obj)
    if sim_pg.freeze_sim:
        state_lbl = "FROZEN"
        accent = (0.45, 0.75, 1.0, 0.95)
    elif sess is not None and sess.fast_lock_blend > 0.01:
        state_lbl = "LOCKED"
        accent = (1.0, 0.65, 0.18, 0.95)
    elif sim_pg.live_viewport_sim:
        state_lbl = "LIVE"
        accent = (0.25, 0.90, 0.55, 0.95)
    else:
        state_lbl = "IDLE"
        accent = (0.55, 0.65, 0.78, 0.85)

    if sess is None or sess.last_stats is None:
        return (
            [
                f"XPBD Profiler · {target_obj.name} · {state_lbl}",
                "Run physics or Enable Sim to inspect step timings",
            ],
            accent,
        )

    st = sess.last_stats
    pr = sess.last_profile
    isa = XpbdSolver.backend_name(st.active_backend)
    lines = [
        f"XPBD Profiler · {target_obj.name} · {isa} ({st.color_count}c) · {state_lbl}",
        (
            f"Bodies {st.body_count} · Pos {st.positional_count} · Ang {st.angular_count} · "
            f"Drv {st.drive_count} · Links {st.distance_count} · Contacts {st.active_contacts}"
        ),
        (
            f"C++ {st.step_us / 1000.0:.2f} ms "
            f"(Int {st.integrate_us:.0f} / Con {st.constraints_us:.0f} / Col {st.collision_us:.0f} / Vel {st.velocity_us:.0f} us)"
        ),
        (
            f"Add-on {pr.get('total_addon_ms', 0.0):.2f} ms "
            f"(Sync {pr.get('sync_in_ms', 0.0):.2f} · Write {pr.get('write_back_ms', 0.0):.2f} · Gizmo {pr.get('gizmo_ms', 0.0):.2f} ms)"
        ),
    ]

    cloth_sessions = [cs for cs in getattr(sess, "cloth_sessions", {}).values() if cs is not None]
    if cloth_sessions:
        cloth_ms = sum(float(getattr(cs, "last_step_ms", 0.0)) for cs in cloth_sessions)
        cloth_pts = sum(len(cs.proxy.proxy_inv_mass) for cs in cloth_sessions if cs.proxy is not None)
        lines.append(f"Cloth {len(cloth_sessions)} mesh(es) · {cloth_pts} pts · {cloth_ms:.2f} ms")

    return lines, accent


def draw_profiler_hud(context) -> None:
    """Draw the toggleable XPBD performance profiler HUD at the bottom-left of the 3D Viewport."""
    target_obj, is_standalone = _resolve_target_object(context)
    if target_obj is None or not hasattr(target_obj, "xpbd_bone_physics"):
        return
    sim_pg = target_obj.xpbd_bone_physics
    if not sim_pg.is_setup or not getattr(sim_pg, "gizmo_show_profiler", False):
        return

    lines, accent = _collect_profiler_lines(target_obj, is_standalone)
    if not lines:
        return

    ui_scale = max(0.5, float(getattr(getattr(getattr(context, "preferences", None), "system", None), "ui_scale", 1.0)))
    font_id = 0
    font_px = 11.5 * ui_scale
    pad_x = 10.0 * ui_scale
    pad_y = 8.0 * ui_scale
    bar_w = 3.0 * ui_scale
    line_gap = 4.5 * ui_scale

    prev_blend = None
    prev_depth = None
    try:
        blf.size(font_id, font_px)
        dims = [blf.dimensions(font_id, txt) for txt in lines]
        max_w = max((d[0] for d in dims), default=120.0)
        line_h = max((d[1] for d in dims), default=font_px)

        panel_w = bar_w + pad_x * 2.0 + max_w
        panel_h = pad_y * 2.0 + line_h * len(lines) + line_gap * max(0, len(lines) - 1)
        x0, y0 = _compute_bottom_left_anchor(context, ui_scale)
        x1 = x0 + panel_w
        y1 = y0 + panel_h

        prev_blend = gpu.state.blend_get()
        prev_depth = gpu.state.depth_test_get()
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("NONE")

        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        _draw_rect_tris(shader, x0, y0, x1, y1, (0.07, 0.08, 0.10, 0.74))
        _draw_rect_tris(shader, x0, y0, x0 + bar_w, y1, accent)
        _draw_rect_border(shader, x0, y0, x1, y1, (1.0, 1.0, 1.0, 0.14))

        blf.enable(font_id, blf.SHADOW)
        blf.shadow(font_id, 3, 0.0, 0.0, 0.0, 0.65)
        blf.shadow_offset(font_id, 1, -1)

        text_x = x0 + bar_w + pad_x
        cursor_y = y1 - pad_y - line_h
        for i, txt in enumerate(lines):
            if i == 0:
                blf.color(font_id, 0.96, 0.98, 1.0, 0.98)
            else:
                blf.color(font_id, 0.84, 0.87, 0.92, 0.92)
            blf.position(font_id, text_x, cursor_y, 0.0)
            blf.draw(font_id, txt)
            cursor_y -= (line_h + line_gap)
        blf.disable(font_id, blf.SHADOW)
    except Exception:
        pass
    finally:
        if prev_blend is not None:
            gpu.state.blend_set(prev_blend)
        if prev_depth is not None:
            gpu.state.depth_test_set(prev_depth)
