"""Theme-harmonious accent palette, procedural preview icons, and panel hierarchy helpers."""

from __future__ import annotations

import math
from typing import Dict, Optional, Set, Tuple

import bpy
import bpy.utils.previews


# (dark_theme_rgb, light_theme_rgb) in sRGB/gamma [0, 1] — desaturated to sit naturally inside Blender's UI.
ACCENT_PALETTE: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
    # Major N-panel sections
    "chains": ((0.36, 0.62, 0.84), (0.24, 0.48, 0.72)),
    "chains_members": ((0.32, 0.62, 0.66), (0.20, 0.50, 0.55)),
    "colliders": ((0.84, 0.56, 0.30), (0.74, 0.44, 0.18)),
    "cloth": ((0.40, 0.68, 0.48), (0.26, 0.54, 0.36)),
    "solver": ((0.58, 0.48, 0.78), (0.44, 0.34, 0.66)),
    "bake": ((0.74, 0.64, 0.34), (0.62, 0.50, 0.22)),
    # Cool-family sub-menu pips (Chains)
    "sub_shape_fit": ((0.38, 0.64, 0.84), (0.24, 0.50, 0.72)),
    "sub_orient": ((0.32, 0.66, 0.72), (0.20, 0.54, 0.60)),
    "sub_curve": ((0.52, 0.52, 0.84), (0.38, 0.38, 0.72)),
    "sub_cloth_hair": ((0.36, 0.68, 0.58), (0.22, 0.54, 0.46)),
    "sub_tether": ((0.46, 0.58, 0.82), (0.32, 0.44, 0.70)),
    "sub_links": ((0.36, 0.64, 0.68), (0.24, 0.52, 0.56)),
    "sub_writeback": ((0.52, 0.58, 0.68), (0.40, 0.46, 0.56)),
    "sub_chain_details": ((0.50, 0.54, 0.76), (0.38, 0.42, 0.64)),
    "sub_layers_cool": ((0.48, 0.56, 0.66), (0.36, 0.44, 0.54)),
    # Warm-family sub-menu pips (Colliders)
    "sub_col_handles": ((0.86, 0.60, 0.30), (0.74, 0.48, 0.18)),
    "sub_col_shape": ((0.82, 0.50, 0.32), (0.70, 0.38, 0.20)),
    "sub_col_attach": ((0.78, 0.64, 0.36), (0.66, 0.52, 0.24)),
    "sub_col_surface": ((0.78, 0.46, 0.40), (0.66, 0.34, 0.28)),
    "sub_layers_warm": ((0.64, 0.56, 0.48), (0.52, 0.44, 0.36)),
    # Violet/Slate-family sub-menu pips (Solver)
    "sub_solver_quality": ((0.60, 0.50, 0.80), (0.46, 0.36, 0.68)),
    "sub_solver_global": ((0.42, 0.62, 0.72), (0.28, 0.48, 0.58)),
    "sub_solver_forces": ((0.44, 0.58, 0.78), (0.30, 0.44, 0.66)),
    "sub_solver_fastlock": ((0.74, 0.48, 0.56), (0.62, 0.36, 0.44)),
}

_PREVIEW_COLLECTION: Optional[bpy.utils.previews.ImagePreviewCollection] = None
_VALID_ICONS_CACHE: Optional[Set[str]] = None
_ICON_SIZE: int = 32


def is_light_theme() -> bool:
    """Return True when the active Blender UI theme uses a light background."""
    try:
        ctx = bpy.context
        if ctx is None or not ctx.preferences.themes:
            return False
        inner = ctx.preferences.themes[0].user_interface.wcol_box.inner
        lum = 0.2126 * float(inner[0]) + 0.7152 * float(inner[1]) + 0.0722 * float(inner[2])
        return lum > 0.5
    except Exception:
        return False


def get_accent_rgb(key: str) -> Tuple[float, float, float]:
    """Return theme-adapted RGB accent tuple in [0, 1] for palette key."""
    pair = ACCENT_PALETTE.get(key, ACCENT_PALETTE["chains"])
    return pair[1] if is_light_theme() else pair[0]


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _rounded_rect_sdf(px: float, py: float, cx: float, cy: float, hw: float, hh: float, r: float) -> float:
    dx = max(abs(px - cx) - (hw - r), 0.0)
    dy = max(abs(py - cy) - (hh - r), 0.0)
    return math.hypot(dx, dy) - r


def _make_pill_pixels(rgb: Tuple[float, float, float]) -> list[float]:
    """Generate a 32x32 RGBA anti-aliased vertical rounded pill bar."""
    r0, g0, b0 = rgb
    size = _ICON_SIZE
    out = [0.0] * (size * size * 4)
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.5
    hw = 5.0
    hh = 11.5
    radius = 4.0
    for y in range(size):
        # Bottom-to-top pixel row ordering in Blender previews; subtle sheen near top.
        ny = float(y) / float(size - 1)
        shade = 0.90 + 0.14 * ny
        rr = _clamp01(r0 * shade)
        gg = _clamp01(g0 * shade)
        bb = _clamp01(b0 * shade)
        for x in range(size):
            d = _rounded_rect_sdf(float(x), float(y), cx, cy, hw, hh, radius)
            # Soft AA edge over 1.2 px
            alpha = _clamp01((0.6 - d) / 1.2)
            if alpha <= 0.0:
                continue
            idx = (y * size + x) * 4
            out[idx] = rr
            out[idx + 1] = gg
            out[idx + 2] = bb
            out[idx + 3] = alpha
    return out


def _make_pip_pixels(rgb: Tuple[float, float, float]) -> list[float]:
    """Generate a 32x32 RGBA anti-aliased rounded square pip with a subtle halo."""
    r0, g0, b0 = rgb
    size = _ICON_SIZE
    out = [0.0] * (size * size * 4)
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.5
    hw = 6.5
    hh = 6.5
    radius = 3.8
    for y in range(size):
        ny = float(y) / float(size - 1)
        shade = 0.92 + 0.12 * ny
        rr = _clamp01(r0 * shade)
        gg = _clamp01(g0 * shade)
        bb = _clamp01(b0 * shade)
        for x in range(size):
            d = _rounded_rect_sdf(float(x), float(y), cx, cy, hw, hh, radius)
            core_a = _clamp01((0.6 - d) / 1.2)
            halo_a = _clamp01((2.2 - d) / 2.2) * 0.16 if d > 0.0 else 0.0
            alpha = max(core_a, halo_a)
            if alpha <= 0.0:
                continue
            idx = (y * size + x) * 4
            out[idx] = rr
            out[idx + 1] = gg
            out[idx + 2] = bb
            out[idx + 3] = alpha
    return out


def register_ui_icons() -> None:
    """Build procedural preview icons once at addon registration."""
    global _PREVIEW_COLLECTION
    unregister_ui_icons()
    pcoll = bpy.utils.previews.new()
    light = is_light_theme()
    for key, pair in ACCENT_PALETTE.items():
        rgb = pair[1] if light else pair[0]
        bar = pcoll.new(f"bar_{key}")
        bar.icon_size = (_ICON_SIZE, _ICON_SIZE)
        bar.icon_pixels_float = _make_pill_pixels(rgb)

        pip = pcoll.new(f"pip_{key}")
        pip.icon_size = (_ICON_SIZE, _ICON_SIZE)
        pip.icon_pixels_float = _make_pip_pixels(rgb)
    _PREVIEW_COLLECTION = pcoll


def unregister_ui_icons() -> None:
    """Release procedural preview icons cleanly on addon unregister."""
    global _PREVIEW_COLLECTION
    if _PREVIEW_COLLECTION is not None:
        try:
            bpy.utils.previews.remove(_PREVIEW_COLLECTION)
        except Exception:
            pass
        _PREVIEW_COLLECTION = None


def get_accent_icon_id(key: str, kind: str = "pip") -> int:
    """Read-only lookup of preview icon_id (returns 0 in headless mode or when unavailable)."""
    if _PREVIEW_COLLECTION is None:
        return 0
    prefix = "bar" if kind == "bar" else "pip"
    icon = _PREVIEW_COLLECTION.get(f"{prefix}_{key}")
    if icon is None:
        return 0
    try:
        return int(icon.icon_id)
    except Exception:
        return 0


def safe_icon(preferred: str, fallback: str = "NONE") -> str:
    """Return preferred icon identifier if present in this Blender build, else fallback."""
    global _VALID_ICONS_CACHE
    if _VALID_ICONS_CACHE is None:
        try:
            items = bpy.types.UILayout.bl_rna.functions["label"].parameters["icon"].enum_items
            _VALID_ICONS_CACHE = {it.identifier for it in items}
        except Exception:
            _VALID_ICONS_CACHE = set()
    if preferred and preferred in _VALID_ICONS_CACHE:
        return preferred
    if fallback and fallback in _VALID_ICONS_CACHE:
        return fallback
    return "NONE"


def draw_divider(layout, factor: float = 0.6) -> None:
    """Draw a subtle hairline divider compatible with Blender 4.2+ and 5.x."""
    try:
        layout.separator(factor=factor, type="LINE")
    except TypeError:
        layout.separator(factor=factor)


def draw_accent_bar(layout, sim_pg, prop_name: str, scale_y: float = 0.24) -> None:
    """Draw a thin non-interactive horizontal accent strip stretched across the layout width."""
    if sim_pg is None or not prop_name or not hasattr(sim_pg, prop_name):
        return
    row = layout.row(align=True)
    row.scale_y = scale_y
    row.enabled = False
    row.prop(sim_pg, prop_name, text="")


def draw_panel_header_badge(layout, accent_key: str, fallback_icon: str = "NONE") -> None:
    """Draw only the sleek accent pill icon inside Panel.draw_header (never duplicate bl_label)."""
    icon_id = get_accent_icon_id(accent_key, kind="bar")
    if icon_id:
        layout.label(text="", icon_value=icon_id)
    else:
        fb = safe_icon(fallback_icon, fallback="DOT")
        if fb != "NONE":
            layout.label(text="", icon=fb)


def draw_sub_panel(
    parent_layout,
    panel_id: str,
    title: str,
    accent_key: str,
    fallback_icon: str = "NONE",
    default_closed: bool = True,
    header_prop=None,
    boxed: bool = True,
    sim_pg=None,
    accent_prop: str = "",
):
    """Draw a collapsible sub-panel with theme-harmonious pip badge, optional card box, and divider.

    header_prop: optional (data_obj, prop_name, label_text) tuple to draw a toggle checkbox in the header.
    Returns (container_layout, body_layout_or_None).
    """
    container = parent_layout.box() if boxed else parent_layout
    if boxed and sim_pg is not None and accent_prop:
        draw_accent_bar(container, sim_pg, accent_prop, scale_y=0.18)

    hdr, body = container.panel(panel_id, default_closed=default_closed)
    icon_id = get_accent_icon_id(accent_key, kind="pip")
    fb = safe_icon(fallback_icon, fallback="NONE")

    hrow = hdr.row(align=True)
    if header_prop is not None:
        data_obj, prop_name, prop_label = header_prop
        if icon_id:
            hrow.label(text="", icon_value=icon_id)
        hrow.prop(data_obj, prop_name, text=prop_label)
    else:
        if icon_id:
            hrow.label(text=title, icon_value=icon_id)
        else:
            if fb != "NONE":
                hrow.label(text=title, icon=fb)
            else:
                hrow.label(text=title)

    if icon_id and fb != "NONE":
        r_ico = hrow.row(align=True)
        r_ico.alignment = "RIGHT"
        r_ico.enabled = False
        r_ico.label(text="", icon=fb)

    if body is not None:
        draw_divider(body, factor=0.5)

    return (container, body)


def draw_sub_card_header(
    card,
    title: str,
    accent_key: str,
    fallback_icon: str = "NONE",
    right_text: str = "",
) -> None:
    """Draw a consistent header + hairline divider for non-collapsible sub-cards."""
    row = card.row(align=True)
    icon_id = get_accent_icon_id(accent_key, kind="pip")
    fb = safe_icon(fallback_icon, fallback="NONE")
    if icon_id:
        row.label(text=title, icon_value=icon_id)
    elif fb != "NONE":
        row.label(text=title, icon=fb)
    else:
        row.label(text=title)

    if right_text:
        r_sub = row.row(align=True)
        r_sub.alignment = "RIGHT"
        r_sub.enabled = False
        r_sub.label(text=right_text)
    elif icon_id and fb != "NONE":
        r_ico = row.row(align=True)
        r_ico.alignment = "RIGHT"
        r_ico.enabled = False
        r_ico.label(text="", icon=fb)

    draw_divider(card, factor=0.45)
