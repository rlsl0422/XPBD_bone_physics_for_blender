"""Studio-Grade Generalized 2D Convex Morph-Driven Face Control Rig.

Features:
- Pure-Python polar convex wheel solver (``face_morph_solver``): sum(w_k) <= 1.0
  everywhere inside and outside the rim, eliminating 2D diagonal face crushing.
- Recursive PMX GROUP morph baking (e.g. Mejiro Dober Brow/Mouth group morphs).
- Strict L/R spatial verification & smooth ramp splitting (zero cross-eye bleed).
- Self-documenting non-selectable wireframe Guide Frames (``FRM_*``) in the
  toggleable ``Face - Guides`` collection with circular rims, spoke ticks,
  facial pictograms, and crisp left-to-right vector labels.
- Vivid, bold interactive handles (``CTRL_Brow.L/R``, ``CTRL_Blink.L/R``,
  ``CTRL_Mouth``, ``CTRL_Corner.L/R``) + ``CTRL_Eyes`` (gaze + pupil scale)
  in ``Face - On-Face``.
- Labeled secondary HUD slider board (``CTRL_FaceBoard_Root`` + ``SLD_*``)
  in ``Face - Morph Sliders`` (hidden by default).
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any

import bpy
import numpy as np
from mathutils import Vector

from . import face_morph_solver as fms
from .morph_filter import is_facial_expression_morph

logger = logging.getLogger(__name__)

WGT_COL_NAME = "WGTS_mmd_lite"
ON_FACE_COL_NAME = "Face - On-Face"
GUIDES_COL_NAME = "Face - Guides"
SLIDERS_COL_NAME = "Face - Morph Sliders"
DEF_EYES_COL_NAME = "Face - Eyes"

# Full ASCII single-stroke vector font (unit box [0..1] x [0..1])
_VECTOR_FONT: dict[str, list[tuple[tuple[float, float], tuple[float, float]]]] = {
    "A": [((0.0, 0.0), (0.5, 1.0)), ((0.5, 1.0), (1.0, 0.0)), ((0.2, 0.38), (0.8, 0.38))],
    "B": [((0.0, 0.0), (0.0, 1.0)), ((0.0, 1.0), (0.72, 1.0)), ((0.72, 1.0), (0.9, 0.78)), ((0.9, 0.78), (0.7, 0.52)), ((0.0, 0.52), (0.74, 0.52)), ((0.74, 0.52), (0.95, 0.25)), ((0.95, 0.25), (0.72, 0.0)), ((0.72, 0.0), (0.0, 0.0))],
    "C": [((0.92, 0.84), (0.3, 1.0)), ((0.3, 1.0), (0.0, 0.5)), ((0.0, 0.5), (0.3, 0.0)), ((0.3, 0.0), (0.92, 0.16))],
    "D": [((0.0, 0.0), (0.0, 1.0)), ((0.0, 1.0), (0.62, 1.0)), ((0.62, 1.0), (0.95, 0.68)), ((0.95, 0.68), (0.95, 0.32)), ((0.95, 0.32), (0.62, 0.0)), ((0.62, 0.0), (0.0, 0.0))],
    "E": [((0.9, 1.0), (0.0, 1.0)), ((0.0, 1.0), (0.0, 0.0)), ((0.0, 0.0), (0.9, 0.0)), ((0.0, 0.5), (0.72, 0.5))],
    "F": [((0.9, 1.0), (0.0, 1.0)), ((0.0, 1.0), (0.0, 0.0)), ((0.0, 0.5), (0.72, 0.5))],
    "G": [((0.92, 0.84), (0.3, 1.0)), ((0.3, 1.0), (0.0, 0.5)), ((0.0, 0.5), (0.3, 0.0)), ((0.3, 0.0), (0.9, 0.0)), ((0.9, 0.0), (0.9, 0.45)), ((0.52, 0.45), (0.9, 0.45))],
    "H": [((0.0, 0.0), (0.0, 1.0)), ((0.9, 0.0), (0.9, 1.0)), ((0.0, 0.5), (0.9, 0.5))],
    "I": [((0.18, 1.0), (0.82, 1.0)), ((0.5, 1.0), (0.5, 0.0)), ((0.18, 0.0), (0.82, 0.0))],
    "J": [((0.2, 1.0), (0.9, 1.0)), ((0.72, 1.0), (0.72, 0.22)), ((0.72, 0.22), (0.45, 0.0)), ((0.45, 0.0), (0.12, 0.16))],
    "K": [((0.0, 0.0), (0.0, 1.0)), ((0.9, 1.0), (0.0, 0.48)), ((0.22, 0.6), (0.92, 0.0))],
    "L": [((0.0, 1.0), (0.0, 0.0)), ((0.0, 0.0), (0.9, 0.0))],
    "M": [((0.0, 0.0), (0.0, 1.0)), ((0.0, 1.0), (0.5, 0.42)), ((0.5, 0.42), (1.0, 1.0)), ((1.0, 1.0), (1.0, 0.0))],
    "N": [((0.0, 0.0), (0.0, 1.0)), ((0.0, 1.0), (0.9, 0.0)), ((0.9, 0.0), (0.9, 1.0))],
    "O": [((0.25, 0.0), (0.75, 0.0)), ((0.75, 0.0), (1.0, 0.28)), ((1.0, 0.28), (1.0, 0.72)), ((1.0, 0.72), (0.75, 1.0)), ((0.75, 1.0), (0.25, 1.0)), ((0.25, 1.0), (0.0, 0.72)), ((0.0, 0.72), (0.0, 0.28)), ((0.0, 0.28), (0.25, 0.0))],
    "P": [((0.0, 0.0), (0.0, 1.0)), ((0.0, 1.0), (0.72, 1.0)), ((0.72, 1.0), (0.95, 0.75)), ((0.95, 0.75), (0.72, 0.5)), ((0.72, 0.5), (0.0, 0.5))],
    "Q": [((0.25, 0.0), (0.75, 0.0)), ((0.75, 0.0), (1.0, 0.28)), ((1.0, 0.28), (1.0, 0.72)), ((1.0, 0.72), (0.75, 1.0)), ((0.75, 1.0), (0.25, 1.0)), ((0.25, 1.0), (0.0, 0.72)), ((0.0, 0.72), (0.0, 0.28)), ((0.0, 0.28), (0.25, 0.0)), ((0.58, 0.3), (1.0, -0.05))],
    "R": [((0.0, 0.0), (0.0, 1.0)), ((0.0, 1.0), (0.72, 1.0)), ((0.72, 1.0), (0.95, 0.75)), ((0.95, 0.75), (0.72, 0.5)), ((0.72, 0.5), (0.0, 0.5)), ((0.44, 0.5), (0.95, 0.0))],
    "S": [((0.9, 0.85), (0.64, 1.0)), ((0.64, 1.0), (0.22, 1.0)), ((0.22, 1.0), (0.05, 0.76)), ((0.05, 0.76), (0.25, 0.53)), ((0.25, 0.53), (0.74, 0.47)), ((0.74, 0.47), (0.95, 0.24)), ((0.95, 0.24), (0.74, 0.0)), ((0.74, 0.0), (0.22, 0.0)), ((0.22, 0.0), (0.04, 0.16))],
    "T": [((0.0, 1.0), (1.0, 1.0)), ((0.5, 1.0), (0.5, 0.0))],
    "U": [((0.0, 1.0), (0.0, 0.24)), ((0.0, 0.24), (0.28, 0.0)), ((0.28, 0.0), (0.72, 0.0)), ((0.72, 0.0), (1.0, 0.24)), ((1.0, 0.24), (1.0, 1.0))],
    "V": [((0.0, 1.0), (0.5, 0.0)), ((0.5, 0.0), (1.0, 1.0))],
    "W": [((0.0, 1.0), (0.2, 0.0)), ((0.2, 0.0), (0.5, 0.52)), ((0.5, 0.52), (0.8, 0.0)), ((0.8, 0.0), (1.0, 1.0))],
    "X": [((0.0, 1.0), (0.95, 0.0)), ((0.0, 0.0), (0.95, 1.0))],
    "Y": [((0.0, 1.0), (0.5, 0.5)), ((1.0, 1.0), (0.5, 0.5)), ((0.5, 0.5), (0.5, 0.0))],
    "Z": [((0.0, 1.0), (0.95, 1.0)), ((0.95, 1.0), (0.0, 0.0)), ((0.0, 0.0), (0.95, 0.0))],
    "0": [((0.25, 0.0), (0.75, 0.0)), ((0.75, 0.0), (0.95, 0.28)), ((0.95, 0.28), (0.95, 0.72)), ((0.95, 0.72), (0.75, 1.0)), ((0.75, 1.0), (0.25, 1.0)), ((0.25, 1.0), (0.05, 0.72)), ((0.05, 0.72), (0.05, 0.28)), ((0.05, 0.28), (0.25, 0.0)), ((0.18, 0.2), (0.82, 0.8))],
    "1": [((0.25, 0.78), (0.55, 1.0)), ((0.55, 1.0), (0.55, 0.0)), ((0.22, 0.0), (0.88, 0.0))],
    "2": [((0.08, 0.78), (0.3, 1.0)), ((0.3, 1.0), (0.75, 1.0)), ((0.75, 1.0), (0.92, 0.75)), ((0.92, 0.75), (0.08, 0.0)), ((0.08, 0.0), (0.94, 0.0))],
    "3": [((0.08, 0.86), (0.35, 1.0)), ((0.35, 1.0), (0.75, 1.0)), ((0.75, 1.0), (0.92, 0.75)), ((0.92, 0.75), (0.65, 0.5)), ((0.35, 0.5), (0.65, 0.5)), ((0.65, 0.5), (0.95, 0.25)), ((0.95, 0.25), (0.72, 0.0)), ((0.72, 0.0), (0.28, 0.0)), ((0.28, 0.0), (0.05, 0.16))],
    "4": [((0.72, 0.0), (0.72, 1.0)), ((0.72, 1.0), (0.05, 0.32)), ((0.05, 0.32), (0.95, 0.32))],
    "5": [((0.9, 1.0), (0.12, 1.0)), ((0.12, 1.0), (0.12, 0.55)), ((0.12, 0.55), (0.7, 0.55)), ((0.7, 0.55), (0.94, 0.32)), ((0.94, 0.32), (0.7, 0.0)), ((0.7, 0.0), (0.22, 0.0)), ((0.22, 0.0), (0.06, 0.16))],
    "6": [((0.84, 0.9), (0.35, 1.0)), ((0.35, 1.0), (0.08, 0.55)), ((0.08, 0.55), (0.08, 0.2)), ((0.08, 0.2), (0.32, 0.0)), ((0.32, 0.0), (0.72, 0.0)), ((0.72, 0.0), (0.94, 0.25)), ((0.94, 0.25), (0.72, 0.5)), ((0.72, 0.5), (0.08, 0.5))],
    "7": [((0.05, 1.0), (0.95, 1.0)), ((0.95, 1.0), (0.35, 0.0))],
    "8": [((0.3, 0.5), (0.1, 0.75)), ((0.1, 0.75), (0.3, 1.0)), ((0.3, 1.0), (0.7, 1.0)), ((0.7, 1.0), (0.9, 0.75)), ((0.9, 0.75), (0.7, 0.5)), ((0.7, 0.5), (0.3, 0.5)), ((0.3, 0.5), (0.06, 0.25)), ((0.06, 0.25), (0.28, 0.0)), ((0.28, 0.0), (0.72, 0.0)), ((0.72, 0.0), (0.94, 0.25)), ((0.94, 0.25), (0.7, 0.5))],
    "9": [((0.92, 0.5), (0.28, 0.5)), ((0.28, 0.5), (0.06, 0.75)), ((0.06, 0.75), (0.28, 1.0)), ((0.28, 1.0), (0.7, 1.0)), ((0.7, 1.0), (0.92, 0.78)), ((0.92, 0.78), (0.92, 0.25)), ((0.92, 0.25), (0.65, 0.0)), ((0.65, 0.0), (0.16, 0.1))],
    "+": [((0.5, 0.2), (0.5, 0.8)), ((0.15, 0.5), (0.85, 0.5))],
    "-": [((0.15, 0.5), (0.85, 0.5))],
    "/": [((0.1, 0.0), (0.9, 1.0))],
    ".": [((0.45, 0.02), (0.55, 0.02)), ((0.55, 0.02), (0.55, 0.12)), ((0.55, 0.12), (0.45, 0.12)), ((0.45, 0.12), (0.45, 0.02))],
    ":": [((0.44, 0.22), (0.56, 0.22)), ((0.56, 0.22), (0.56, 0.34)), ((0.56, 0.34), (0.44, 0.34)), ((0.44, 0.34), (0.44, 0.22)),
          ((0.44, 0.66), (0.56, 0.66)), ((0.56, 0.66), (0.56, 0.78)), ((0.56, 0.78), (0.44, 0.78)), ((0.44, 0.78), (0.44, 0.66))],
    "_": [((0.05, 0.0), (0.95, 0.0))],
}

# Vivid high-contrast color palettes (linear RGB for Blender 5.3 CUSTOM bone colors)
_COLOR_SCHEMES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = {
    # key -> (ctrl_normal, frm_normal, active_highlight)
    "brow":   ((0.28, 1.00, 0.42), (0.20, 0.88, 0.34), (0.90, 1.00, 0.82)),
    "eye":    ((0.20, 0.96, 1.00), (0.18, 0.78, 0.96), (0.88, 1.00, 1.00)),
    "mouth":  ((1.00, 0.40, 0.36), (0.96, 0.42, 0.38), (1.00, 0.90, 0.86)),
    "corner": ((1.00, 0.84, 0.18), (0.92, 0.74, 0.18), (1.00, 0.98, 0.78)),
    "gaze":   ((0.36, 0.94, 1.00), (0.26, 0.78, 0.94), (0.92, 1.00, 1.00)),
}


def _ensure_widget_collection(context: bpy.types.Context) -> bpy.types.Collection:
    col = bpy.data.collections.get(WGT_COL_NAME)
    if col is None:
        col = bpy.data.collections.new(WGT_COL_NAME)
        context.scene.collection.children.link(col)
    col.hide_viewport = True
    col.hide_render = True
    return col


def _make_wire_widget(
    name: str,
    verts: list[tuple[float, float, float]],
    edges: list[tuple[int, int]],
    col: bpy.types.Collection,
    replace: bool = False,
) -> bpy.types.Object:
    existing = bpy.data.objects.get(name)
    if existing is not None:
        if not replace:
            return existing
        old_mesh = existing.data
        bpy.data.objects.remove(existing, do_unlink=True)
        if old_mesh and old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, edges, [])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    return obj


def _append_line(verts, edges, p0: tuple[float, float, float], p1: tuple[float, float, float]) -> None:
    base = len(verts)
    verts.extend([p0, p1])
    edges.append((base, base + 1))


def _append_polyline(verts, edges, pts: list[tuple[float, float]], closed: bool = False) -> None:
    if len(pts) < 2:
        return
    base = len(verts)
    for x, y in pts:
        verts.append((x, y, 0.0))
    for i in range(len(pts) - 1):
        edges.append((base + i, base + i + 1))
    if closed and len(pts) > 2:
        edges.append((base + len(pts) - 1, base))


def _append_circle(verts, edges, cx: float, cy: float, radius: float, segs: int = 24) -> None:
    pts = [
        (cx + math.cos(TWO_PI_F * i / segs) * radius, cy + math.sin(TWO_PI_F * i / segs) * radius)
        for i in range(segs)
    ]
    _append_polyline(verts, edges, pts, closed=True)


TWO_PI_F = 2.0 * math.pi


def _draw_text(verts, edges, text: str, cx: float, cy: float, height: float) -> float:
    """Draw left-to-right single-stroke wireframe text centered at (cx, cy). Returns total width."""
    txt = (text or "").upper()
    if not txt:
        return 0.0
    cw = height * 0.62
    gap = height * 0.24
    tw = len(txt) * cw + max(0, len(txt) - 1) * gap
    xx = cx - tw * 0.5
    yy0 = cy - height * 0.5
    for ch in txt:
        for (ax, ay), (bx, by) in _VECTOR_FONT.get(ch, []):
            _append_line(verts, edges, (xx + ax * cw, yy0 + ay * height, 0.0), (xx + bx * cw, yy0 + by * height, 0.0))
        xx += cw + gap
    return tw


def _draw_icon(verts, edges, icon_id: str, cx: float, cy: float, sz: float) -> None:
    """Draw a compact geometric facial pictogram centered at (cx, cy) with half-size ``sz``."""
    s = sz
    if icon_id == "eye_wide":
        _append_polyline(verts, edges, [
            (cx - 1.05 * s, cy), (cx - 0.45 * s, cy + 0.62 * s), (cx + 0.45 * s, cy + 0.62 * s),
            (cx + 1.05 * s, cy), (cx + 0.45 * s, cy - 0.62 * s), (cx - 0.45 * s, cy - 0.62 * s),
        ], closed=True)
        _append_circle(verts, edges, cx, cy, 0.30 * s, segs=10)
    elif icon_id == "eye_blink":
        _append_polyline(verts, edges, [
            (cx - 0.95 * s, cy + 0.18 * s), (cx - 0.35 * s, cy - 0.30 * s),
            (cx + 0.35 * s, cy - 0.30 * s), (cx + 0.95 * s, cy + 0.18 * s),
        ])
    elif icon_id == "eye_smile":
        _append_polyline(verts, edges, [
            (cx - 0.95 * s, cy - 0.25 * s), (cx - 0.35 * s, cy + 0.38 * s),
            (cx + 0.35 * s, cy + 0.38 * s), (cx + 0.95 * s, cy - 0.25 * s),
        ])
    elif icon_id == "eye_jito":
        _append_line(verts, edges, (cx - 0.95 * s, cy + 0.22 * s, 0.0), (cx + 0.95 * s, cy + 0.22 * s, 0.0))
        _append_polyline(verts, edges, [
            (cx - 0.72 * s, cy + 0.22 * s), (cx - 0.42 * s, cy - 0.32 * s),
            (cx + 0.42 * s, cy - 0.32 * s), (cx + 0.72 * s, cy + 0.22 * s),
        ])
    elif icon_id == "arrow_up":
        _append_polyline(verts, edges, [
            (cx - 0.62 * s, cy - 0.12 * s), (cx, cy + 0.56 * s), (cx + 0.62 * s, cy - 0.12 * s),
        ])
        _append_line(verts, edges, (cx, cy + 0.50 * s, 0.0), (cx, cy - 0.56 * s, 0.0))
    elif icon_id == "arrow_down":
        _append_polyline(verts, edges, [
            (cx - 0.62 * s, cy + 0.12 * s), (cx, cy - 0.56 * s), (cx + 0.62 * s, cy + 0.12 * s),
        ])
        _append_line(verts, edges, (cx, cy - 0.50 * s, 0.0), (cx, cy + 0.56 * s, 0.0))
    elif icon_id == "brow_smile":
        _append_polyline(verts, edges, [
            (cx - 0.85 * s, cy - 0.22 * s), (cx, cy + 0.36 * s), (cx + 0.85 * s, cy - 0.22 * s),
        ])
    elif icon_id == "brow_sad_l":
        # Viewer sees character's left brow (+X): inner corner is left (-X), outer is right (+X)
        _append_line(verts, edges, (cx - 0.85 * s, cy + 0.42 * s, 0.0), (cx + 0.85 * s, cy - 0.34 * s, 0.0))
    elif icon_id == "brow_sad_r":
        # Viewer sees character's right brow (-X): outer corner is left (-X), inner is right (+X)
        _append_line(verts, edges, (cx - 0.85 * s, cy - 0.34 * s, 0.0), (cx + 0.85 * s, cy + 0.42 * s, 0.0))
    elif icon_id == "brow_angry_l":
        _append_line(verts, edges, (cx - 0.85 * s, cy - 0.36 * s, 0.0), (cx + 0.85 * s, cy + 0.40 * s, 0.0))
    elif icon_id == "brow_angry_r":
        _append_line(verts, edges, (cx - 0.85 * s, cy + 0.40 * s, 0.0), (cx + 0.85 * s, cy - 0.36 * s, 0.0))
    elif icon_id == "mouth_smile":
        _append_polyline(verts, edges, [
            (cx - 0.85 * s, cy + 0.24 * s), (cx - 0.38 * s, cy - 0.34 * s),
            (cx + 0.38 * s, cy - 0.34 * s), (cx + 0.85 * s, cy + 0.24 * s),
        ])
    elif icon_id == "mouth_frown":
        _append_polyline(verts, edges, [
            (cx - 0.85 * s, cy - 0.28 * s), (cx - 0.36 * s, cy + 0.30 * s),
            (cx + 0.36 * s, cy + 0.30 * s), (cx + 0.85 * s, cy - 0.28 * s),
        ])
    elif icon_id == "mouth_cat":
        _append_polyline(verts, edges, [
            (cx - 0.90 * s, cy + 0.20 * s), (cx - 0.45 * s, cy - 0.32 * s),
            (cx, cy + 0.14 * s), (cx + 0.45 * s, cy - 0.32 * s), (cx + 0.90 * s, cy + 0.20 * s),
        ])
    elif icon_id == "mouth_a":
        _append_circle(verts, edges, cx, cy, 0.50 * s, segs=10)
    elif icon_id == "mouth_o":
        _append_circle(verts, edges, cx, cy, 0.36 * s, segs=10)
    elif icon_id == "mouth_u":
        _append_circle(verts, edges, cx, cy, 0.22 * s, segs=8)
    elif icon_id == "mouth_i":
        _append_polyline(verts, edges, [
            (cx - 0.78 * s, cy - 0.22 * s), (cx + 0.78 * s, cy - 0.22 * s),
            (cx + 0.78 * s, cy + 0.22 * s), (cx - 0.78 * s, cy + 0.22 * s),
        ], closed=True)
        _append_line(verts, edges, (cx - 0.78 * s, cy, 0.0), (cx + 0.78 * s, cy, 0.0))
    elif icon_id == "mouth_e":
        _append_polyline(verts, edges, [
            (cx - 0.72 * s, cy - 0.36 * s), (cx + 0.72 * s, cy - 0.36 * s),
            (cx + 0.72 * s, cy + 0.36 * s), (cx - 0.72 * s, cy + 0.36 * s),
        ], closed=True)


def _create_wheel_frame_widget(
    col: bpy.types.Collection,
    widget_name: str,
    wheel: fms.WheelSpec,
) -> bpy.types.Object:
    """Generate a self-documenting circular dial (or 1D vertical track) wireframe widget in exact meters."""
    vs: list[tuple[float, float, float]] = []
    es: list[tuple[int, int]] = []
    r = wheel.radius

    if wheel.mode == "VERTICAL":
        # Vertical rail with end caps and midpoint neutral notch
        _append_line(vs, es, (0.0, -r, 0.0), (0.0, r, 0.0))
        cap = r * 0.28
        _append_line(vs, es, (-cap, -r, 0.0), (cap, -r, 0.0))
        _append_line(vs, es, (-cap, r, 0.0), (cap, r, 0.0))
        _append_line(vs, es, (-cap * 0.65, 0.0, 0.0), (cap * 0.65, 0.0, 0.0))
        txt_h = r * 0.34
        for sp in wheel.spokes:
            is_up = math.sin(sp.angle_rad) >= 0.0
            sy = r + txt_h * 0.95 if is_up else -r - txt_h * 0.95
            _draw_icon(vs, es, sp.icon_id, 0.0, sy + (txt_h * 0.78 if is_up else -txt_h * 0.78), txt_h * 0.42)
            _draw_text(vs, es, sp.label, 0.0, sy, txt_h * 0.78)
        return _make_wire_widget(widget_name, vs, es, col, replace=True)

    # 2D Polar Wheel: clean outer rim, subtle origin crosshair, spoke rays, icons & crisp labels
    _append_circle(vs, es, 0.0, 0.0, r, segs=32)
    ch = r * 0.14
    _append_line(vs, es, (-ch, 0.0, 0.0), (ch, 0.0, 0.0))
    _append_line(vs, es, (0.0, -ch, 0.0), (0.0, ch, 0.0))

    txt_h = max(0.0044, r * 0.30)
    ico_s = txt_h * 0.54
    is_mouth = wheel.ctrl_name == "CTRL_Mouth"

    # Subtle horizontal dashed divider separating upper moods from lower vowels on Mouth wheel
    if is_mouth:
        div_y = r * 0.30
        div_x = math.sqrt(max(0.0, r * r - div_y * div_y))
        n_dash = 7
        for di in range(n_dash):
            t0 = -div_x + (2.0 * div_x) * (di / n_dash)
            t1 = -div_x + (2.0 * div_x) * ((di + 0.55) / n_dash)
            _append_line(vs, es, (t0, div_y, 0.0), (t1, div_y, 0.0))

    for sp in wheel.spokes:
        ca = math.cos(sp.angle_rad)
        sa = math.sin(sp.angle_rad)
        # Faint spoke line from inner ring out to rim tick
        _append_line(vs, es, (ca * r * 0.34, sa * r * 0.34, 0.0), (ca * r * 1.12, sa * r * 1.12, 0.0))
        # Small anchor diamond/tick on the rim
        tx, ty = ca * r, sa * r
        tk = r * 0.07
        _append_polyline(vs, es, [(tx, ty + tk), (tx + tk, ty), (tx, ty - tk), (tx - tk, ty)], closed=True)

        # Compute clean outer label + icon position (never mirrored text!)
        if is_mouth and len(sp.label) == 1:
            # Crisp vowel letters (A, E, I, O, U) read cleanly right outside the rim
            lx = ca * r * 1.48
            ly = sa * r * 1.44
            _draw_text(vs, es, sp.label, lx, ly, txt_h * 1.16)
        else:
            # Keep icon slightly inside outer offset, text just outside it
            # Push inner labels slightly tighter horizontally? No, push clear of rim so handles never overlap!
            base_dist = r * 1.60
            lx = ca * base_dist
            ly = sa * base_dist
            if abs(ca) > 0.75:
                # Left/right cardinal: place icon just above text
                _draw_icon(vs, es, sp.icon_id, lx, ly + txt_h * 0.62, ico_s)
                _draw_text(vs, es, sp.label, lx, ly - txt_h * 0.38, txt_h * 0.88)
            elif sa > 0.65:
                # Top spoke: text on top, icon below it (extra radial clearance above rim handle)
                _draw_icon(vs, es, sp.icon_id, lx, r * 1.40, ico_s)
                _draw_text(vs, es, sp.label, lx, r * 1.40 + txt_h * 0.96, txt_h * 0.88)
            elif sa < -0.65:
                # Bottom spoke: icon near rim, text below
                _draw_icon(vs, es, sp.icon_id, lx, -r * 1.38, ico_s)
                _draw_text(vs, es, sp.label, lx, -r * 1.38 - txt_h * 0.96, txt_h * 0.88)
            else:
                # Diagonal spoke: stack compactly
                _draw_icon(vs, es, sp.icon_id, lx, ly + txt_h * 0.52, ico_s * 0.94)
                _draw_text(vs, es, sp.label, lx, ly - txt_h * 0.44, txt_h * 0.84)

    return _make_wire_widget(widget_name, vs, es, col, replace=True)


def _create_handle_widget(col: bpy.types.Collection, name: str, radius: float, kind: str) -> bpy.types.Object:
    """Create a bold, easily grabbable compact hollow handle centered at (0, 0) in exact meters."""
    vs: list[tuple[float, float, float]] = []
    es: list[tuple[int, int]] = []
    hr = max(0.0024, radius)
    if kind == "corner":
        # Compact horizontal pill bar for 1D vertical corner tracks
        w, h = hr * 1.45, hr * 0.62
        _append_polyline(vs, es, [(-w, -h), (w, -h), (w, h), (-w, h)], closed=True)
        _append_line(vs, es, (-w * 0.55, 0.0, 0.0), (w * 0.55, 0.0, 0.0))
    else:
        # Compact hollow ring + diamond tick (doesn't cover rim labels like WIDE!)
        _append_circle(vs, es, 0.0, 0.0, hr * 0.82, segs=12)
        _append_polyline(vs, es, [(0.0, hr * 1.10), (hr * 1.10, 0.0), (0.0, -hr * 1.10), (-hr * 1.10, 0.0)], closed=True)
    return _make_wire_widget(name, vs, es, col, replace=True)


def _create_eye_goggle_widgets(
    col: bpy.types.Collection,
    half_x: float,
    rad: float,
    sub_rad: float | None = None,
) -> tuple[bpy.types.Object, bpy.types.Object]:
    """Create compact head-normalized binocular gaze goggle & pupil crosshair widgets in exact meters."""
    gv: list[tuple[float, float, float]] = []
    ge: list[tuple[int, int]] = []
    segs = 10
    pts: list[tuple[float, float]] = []
    for i in range(segs + 1):
        a = -math.pi * 0.5 + math.pi * (i / segs)
        pts.append((half_x + math.cos(a) * rad, math.sin(a) * rad))
    for i in range(segs + 1):
        a = math.pi * 0.5 + math.pi * (i / segs)
        pts.append((-half_x + math.cos(a) * rad, math.sin(a) * rad))
    _append_polyline(gv, ge, pts, closed=True)
    _append_line(gv, ge, (0.0, rad * 0.55, 0.0), (0.0, -rad * 0.55, 0.0))
    txt_h = max(0.0046, rad * 0.52)
    _draw_text(gv, ge, "GAZE", 0.0, rad * 1.38, txt_h)
    _draw_text(gv, ge, "S:PUPIL", 0.0, -rad * 1.42, txt_h * 0.78)
    w_master = _make_wire_widget("WGT_MMD_EyeGoggle", gv, ge, col, replace=True)

    cv2: list[tuple[float, float, float]] = []
    ce2: list[tuple[int, int]] = []
    pr = max(0.0030, sub_rad) if sub_rad is not None else max(0.0042, rad * 0.52)
    _append_circle(cv2, ce2, 0.0, 0.0, pr, segs=16)
    _append_line(cv2, ce2, (-pr * 0.55, 0.0, 0.0), (pr * 0.55, 0.0, 0.0))
    _append_line(cv2, ce2, (0.0, -pr * 0.55, 0.0), (0.0, pr * 0.55, 0.0))
    w_sub = _make_wire_widget("WGT_MMD_EyePupil", cv2, ce2, col, replace=True)
    return w_master, w_sub


def _create_common_widgets(context: bpy.types.Context) -> dict[str, bpy.types.Object]:
    col = _ensure_widget_collection(context)

    sv: list[tuple[float, float, float]] = []
    se: list[tuple[int, int]] = []
    _append_circle(sv, se, 0.0, 0.0, 0.32, segs=12)
    _append_polyline(sv, se, [(-0.44, -0.15), (0.44, -0.15), (0.44, 0.15), (-0.44, 0.15)], closed=True)
    w_knob = _make_wire_widget("WGT_MMD_SliderDot", sv, se, col, replace=True)

    return {"knob": w_knob}


def _set_bone_custom_color(
    arm_data,
    pose_bones,
    bone_name: str,
    normal_rgb: tuple[float, float, float],
    active_rgb: tuple[float, float, float],
) -> None:
    for holder in (arm_data.bones.get(bone_name), pose_bones.get(bone_name)):
        if holder is not None and hasattr(holder, "color"):
            holder.color.palette = "CUSTOM"
            holder.color.custom.normal = normal_rgb
            holder.color.custom.select = active_rgb
            holder.color.custom.active = (1.0, 1.0, 1.0)


def _add_transform_var(
    drv: bpy.types.Driver,
    var_name: str,
    rig_obj: bpy.types.Object,
    bone_name: str,
    transform_type: str = "LOC_Y",
) -> None:
    var = drv.variables.new()
    var.name = var_name
    var.type = "TRANSFORMS"
    t = var.targets[0]
    t.id = rig_obj
    t.bone_target = bone_name
    t.transform_type = transform_type
    t.transform_space = "LOCAL_SPACE"


def _add_limit_loc(
    pb: bpy.types.PoseBone,
    min_x=0.0,
    max_x=0.0,
    min_y=0.0,
    max_y=0.0,
    min_z=0.0,
    max_z=0.0,
) -> None:
    con = pb.constraints.new("LIMIT_LOCATION")
    con.owner_space = "LOCAL"
    con.use_transform_limit = True
    con.use_min_x = con.use_max_x = True
    con.use_min_y = con.use_max_y = True
    con.use_min_z = con.use_max_z = True
    con.min_x, con.max_x = min_x, max_x
    con.min_y, con.max_y = min_y, max_y
    con.min_z, con.max_z = min_z, max_z


def _add_limit_distance_inside(
    pb: bpy.types.PoseBone,
    rig_obj: bpy.types.Object,
    frame_bone_name: str,
    distance: float,
) -> None:
    con = pb.constraints.new("LIMIT_DISTANCE")
    con.name = "MMD_Dial_Rim"
    con.owner_space = "LOCAL"
    con.target_space = "LOCAL"
    con.target = rig_obj
    con.subtarget = frame_bone_name
    con.distance = distance
    con.limit_mode = "LIMITDIST_INSIDE"
    con.use_transform_limit = True


def _extract_mesh_triangles(mesh_data: bpy.types.Mesh) -> np.ndarray:
    """Fast extraction of triangle vertex index array (M, 3) from a Blender mesh."""
    n_polys = len(mesh_data.polygons)
    if n_polys == 0:
        return np.empty((0, 3), dtype=np.int32)
    totals = np.empty(n_polys, dtype=np.int32)
    mesh_data.polygons.foreach_get("loop_total", totals)
    if np.all(totals == 3):
        loop_vi = np.empty(n_polys * 3, dtype=np.int32)
        mesh_data.loops.foreach_get("vertex_index", loop_vi)
        return loop_vi.reshape((n_polys, 3))
    # Mixed polygon fallback
    tris: list[tuple[int, int, int]] = []
    for p in mesh_data.polygons:
        vs = p.vertices
        if len(vs) >= 3:
            v0 = vs[0]
            for i in range(1, len(vs) - 1):
                tris.append((v0, vs[i], vs[i + 1]))
    return np.asarray(tris, dtype=np.int32) if tris else np.empty((0, 3), dtype=np.int32)


def _short_slider_label(name: str, max_len: int = 8) -> str:
    """Compact uppercase ASCII label for secondary HUD slider tracks."""
    s = (name or "").upper()
    for pfx in ("MOUTH_", "BROW_", "EYE_", "FX_"):
        if s.startswith(pfx) and len(s) > len(pfx) + 1:
            s = s[len(pfx):]
            break
    s = s.replace("CORNER_", "CRN").replace("HIGHLIGHT", "HL").replace("HALFCLOSED", "JITO")
    s = s.replace("BIGLAUGH", "LAUGH").replace("TEHEPERO", "TEHE").replace("HANDSOME", "HANDS")
    s = s.replace("UPPER", "UP").replace("LOWER", "LO").replace("SQUASH", "SQ")
    out = "".join(c for c in s if c in _VECTOR_FONT)
    return out[:max_len] or "MRPH"


def _create_or_update_shape_key(
    mesh_obj: bpy.types.Object,
    name: str,
    target_co_local: np.ndarray,
) -> str:
    """Create/update a Shape Key with explicit value=0.0 (Blender 5.3 defaults to 1.0!)."""
    kbs = mesh_obj.data.shape_keys.key_blocks
    sk = kbs.get(name) or mesh_obj.shape_key_add(name=name, from_mix=False)
    sk.value = 0.0
    sk.data.foreach_set("co", target_co_local.astype(np.float32).ravel())
    return sk.name


def build_face_control_rig(
    context: bpy.types.Context,
    rig_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    board_scale: float = 1.0,
) -> dict[str, int]:
    """Generate generalized 2D convex Face Control Wheels, Guides, Eye Goggle, and Labeled HUD."""
    if rig_obj.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    rig_obj.select_set(True)
    context.view_layer.objects.active = rig_obj

    arm_data = rig_obj.data
    head_bone = arm_data.bones.get("DEF-spine.006") or arm_data.bones.get("ORG-spine.006") or arm_data.bones.get("Head")
    if head_bone is None:
        logger.warning("MMD Lite Face Rig: head bone not found on %s", rig_obj.name)
        return {"sliders": 0, "primary": 0, "eyes": 0, "guides": 0, "split_keys": 0, "filtered_out": 0}

    head_pos = head_bone.head_local.copy()
    head_h = max(0.14, (head_bone.tail_local - head_bone.head_local).length)
    eye_l = arm_data.bones.get("DEF-eye.L")
    eye_r = arm_data.bones.get("DEF-eye.R")

    if eye_l and eye_r:
        eye_center = (eye_l.head_local + eye_r.head_local) * 0.5
        eye_dist = max(0.05, abs(eye_l.head_local.x - eye_r.head_local.x))
    else:
        eye_center = head_pos + Vector((0.0, -head_h * 0.35, head_h * 0.38))
        eye_dist = head_h * 0.30

    wgt_col = _ensure_widget_collection(context)
    common_widgets = _create_common_widgets(context)
    all_morphs: list[dict[str, Any]] = json.loads(rig_obj.mmd_lite.morphs_json or "[]")
    morphs_meta = [m for m in all_morphs if is_facial_expression_morph(m)]
    filtered_out = len(all_morphs) - len(morphs_meta)
    morph_by_name: dict[str, dict[str, Any]] = {m.get("name", ""): m for m in all_morphs if m.get("name")}

    shape_keys = (
        mesh_obj.data.shape_keys.key_blocks
        if (mesh_obj.data.shape_keys and mesh_obj.data.shape_keys.key_blocks)
        else None
    )

    basis_co_local: np.ndarray | None = None
    basis_co_arm: np.ndarray | None = None
    rot_to_arm: np.ndarray | None = None
    faces_np = _extract_mesh_triangles(mesh_obj.data)

    if shape_keys is not None and "Basis" in shape_keys:
        basis_sk = shape_keys["Basis"]
        n_verts = len(mesh_obj.data.vertices)
        b_buf = np.empty(n_verts * 3, dtype=np.float32)
        basis_sk.data.foreach_get("co", b_buf)
        basis_co_local = b_buf.reshape((n_verts, 3))
        to_arm = rig_obj.matrix_world.inverted() @ mesh_obj.matrix_world
        rot_to_arm = np.array(to_arm.to_3x3(), dtype=np.float32)
        trans = np.array(to_arm.translation, dtype=np.float32)
        basis_co_arm = (basis_co_local @ rot_to_arm.T) + trans

    # Recursive local delta resolver (supports VERTEX and GROUP morphs cleanly!)
    delta_local_cache: dict[str, np.ndarray | None] = {}

    def _resolve_delta_local(mname: str, depth: int = 0) -> np.ndarray | None:
        if depth > 5 or shape_keys is None or basis_co_local is None:
            return None
        if mname in delta_local_cache:
            return delta_local_cache[mname]
        mp = morph_by_name.get(mname)
        if mp is None:
            delta_local_cache[mname] = None
            return None
        mt = mp.get("type", "")
        if mt == "VERTEX":
            sk = shape_keys.get(mname)
            if sk is None:
                delta_local_cache[mname] = None
                return None
            buf = np.empty(basis_co_local.size, dtype=np.float32)
            sk.data.foreach_get("co", buf)
            d = buf.reshape(basis_co_local.shape) - basis_co_local
            delta_local_cache[mname] = d
            return d
        if mt == "GROUP":
            acc = np.zeros_like(basis_co_local, dtype=np.float32)
            any_v = False
            for off in mp.get("offsets", []):
                cn = off.get("morph_name", "")
                fac = float(off.get("factor", 1.0))
                if cn and abs(fac) > 1e-6:
                    cd = _resolve_delta_local(cn, depth + 1)
                    if cd is not None:
                        acc += cd * fac
                        any_v = True
            res = acc if any_v else None
            delta_local_cache[mname] = res
            return res
        delta_local_cache[mname] = None
        return None

    # Analyze all vertex and group morphs referenced by filtered metadata
    morph_info: dict[str, dict[str, Any]] = {}
    by_sem: dict[str, list[dict[str, Any]]] = {}
    if shape_keys is not None and basis_co_arm is not None and rot_to_arm is not None:
        for mp in morphs_meta:
            mname = mp.get("name", "")
            sem = mp.get("semantic_id", "")
            mt = mp.get("type", "")
            if mt in ("VERTEX", "GROUP"):
                dl = _resolve_delta_local(mname)
                if dl is not None:
                    da = dl @ rot_to_arm.T
                    info = fms.compute_lr_split_weights(basis_co_arm, da)
                    info["type"] = mt
                    info["delta_local"] = dl
                    info["delta_arm"] = da
                    morph_info[mname] = info
            if sem:
                by_sem.setdefault(sem, []).append(mp)

    # --- Compute exact On-Face Landmark Positions in Armature Space ---
    def _avg_landmark(
        sem_ids: tuple[str, ...],
        side_key: str,
        fallback: Vector,
    ) -> tuple[Vector, float]:
        xs: list[float] = []
        zs: list[float] = []
        ys: list[float] = []
        for sid in sem_ids:
            for mp in by_sem.get(sid, []):
                info = morph_info.get(mp.get("name", ""))
                if not info:
                    continue
                if side_key == "L":
                    c = info["centroid_L"] if info["centroid_L"] is not None else (info["centroid"] if info["side"] == "L" else None)
                    my = info["min_y_L"] if info["min_y_L"] is not None else (info["min_y"] if info["side"] == "L" else None)
                elif side_key == "R":
                    c = info["centroid_R"] if info["centroid_R"] is not None else (info["centroid"] if info["side"] == "R" else None)
                    my = info["min_y_R"] if info["min_y_R"] is not None else (info["min_y"] if info["side"] == "R" else None)
                else:
                    c = info["centroid"]
                    my = info["min_y"]
                if c is not None and my is not None:
                    xs.append(c[0])
                    zs.append(c[2])
                    ys.append(my)
        if xs:
            return Vector((sum(xs) / len(xs), min(ys), sum(zs) / len(zs))), min(ys)
        return fallback.copy(), fallback.y

    eye_fb_y = eye_center.y - head_h * 0.22
    eye_x_l = eye_l.head_local.x if eye_l else eye_dist * 0.5
    eye_x_r = eye_r.head_local.x if eye_r else -eye_dist * 0.5
    eye_ret_l = arm_data.bones.get("DEF-eye_return.L")
    eye_ret_r = arm_data.bones.get("DEF-eye_return.R")

    eye_lm_l, eye_min_y_l = _avg_landmark(("blink_l", "blink_both", "blink_smile_l"), "L", Vector((eye_ret_l.head_local.x if eye_ret_l else eye_x_l, eye_fb_y, eye_center.z)))
    eye_lm_r, eye_min_y_r = _avg_landmark(("blink_r", "blink_both", "blink_smile_r"), "R", Vector((eye_ret_r.head_local.x if eye_ret_r else eye_x_r, eye_fb_y, eye_center.z)))
    eye_front_y = min(eye_min_y_l, eye_min_y_r)

    raw_eye_xl = eye_lm_l.x if abs(eye_lm_l.x) > 0.015 else (eye_ret_l.head_local.x if eye_ret_l else eye_x_l)
    raw_eye_xr = eye_lm_r.x if abs(eye_lm_r.x) > 0.015 else (eye_ret_r.head_local.x if eye_ret_r else eye_x_r)
    vis_eye_dist = max(0.05, abs(raw_eye_xl - raw_eye_xr))

    sc = float(board_scale)
    r_eye = max(0.013, vis_eye_dist * 0.21) * sc
    r_brow = max(0.012, vis_eye_dist * 0.19) * sc
    r_mouth = max(0.016, vis_eye_dist * 0.25) * sc
    r_corner = max(0.010, vis_eye_dist * 0.16) * sc

    # --- Resolve Spoke Candidates (VERTEX first, GROUP fallback; strict L/R split) ---
    split_baked_names: set[str] = set()
    used_target_keys: set[str] = set()
    native_claimed_morphs: set[str] = set()
    pupil_bindings: dict[str, str] = {}  # sk_name -> simple expr using `ps`

    def _pick_candidate(
        sem_ids: tuple[str, ...],
        prefer_names: tuple[str, ...],
        want_side: str,  # "L" | "R" | "ANY"
    ) -> tuple[str | None, str]:
        """Return (morph_name, kind: 'NATIVE'|'SPLIT'|'NONE')."""
        for allow_type in ("VERTEX", "GROUP"):
            for sid in sem_ids:
                cands = by_sem.get(sid, [])
                if prefer_names:
                    ordered = sorted(
                        cands,
                        key=lambda mp: (prefer_names.index(mp["name"]) if mp.get("name") in prefer_names else 999),
                    )
                else:
                    ordered = cands
                if want_side in ("L", "R"):
                    # 1st priority: native single-side matching want_side
                    for mp in ordered:
                        mn = mp.get("name", "")
                        inf = morph_info.get(mn)
                        if inf and inf["type"] == allow_type and inf["side"] == want_side:
                            return mn, "NATIVE"
                    # 2nd priority: cleanly splittable bilateral morph
                    for mp in ordered:
                        mn = mp.get("name", "")
                        inf = morph_info.get(mn)
                        if inf and inf["type"] == allow_type and inf["can_split"]:
                            return mn, "SPLIT"
                else:
                    for mp in ordered:
                        mn = mp.get("name", "")
                        inf = morph_info.get(mn)
                        if inf and inf["type"] == allow_type:
                            return mn, "NATIVE"
        return None, "NONE"

    def _materialize_target_key(src_name: str, kind: str, side: str) -> tuple[str, str, bool, np.ndarray]:
        """Return (shape_key_name, source_type, is_exclusive_split, delta_arm)."""
        inf = morph_info[src_name]
        mt = inf["type"]
        dl = inf["delta_local"]
        da = inf["delta_arm"]
        assert basis_co_local is not None and shape_keys is not None

        if kind == "NATIVE" and mt == "VERTEX":
            return src_name, "NATIVE", False, da

        if kind == "NATIVE" and mt == "GROUP":
            out_name = f"GRP_{src_name[:54]}"
            sk_name = _create_or_update_shape_key(mesh_obj, out_name, basis_co_local + dl)
            split_baked_names.add(sk_name)
            return sk_name, "GROUP_BAKED", True, da

        # Split bilateral morph smoothly along midline (side is ".L" or ".R")
        w_vec = inf["w_L"] if side == ".L" else inf["w_R"]
        dl_s = dl * w_vec[:, None]
        da_s = da * w_vec[:, None]
        prefix = "GRP_" if mt == "GROUP" else ""
        base_n = src_name[: max(8, 58 - len(prefix))]
        out_name = f"{prefix}{base_n}{side}"
        sk_name = _create_or_update_shape_key(mesh_obj, out_name, basis_co_local + dl_s)
        split_baked_names.add(sk_name)
        stype = "GROUP_SPLIT" if mt == "GROUP" else "SPLIT"
        return sk_name, stype, True, da_s

    def _build_wheel(
        ctrl_name: str,
        frame_name: str,
        title: str,
        radius: float,
        templates: list[fms.SpokeTemplate],
        side: str,
        mode: str = "WHEEL",
    ) -> fms.WheelSpec | None:
        wheel = fms.WheelSpec(ctrl_name=ctrl_name, frame_name=frame_name, title=title, radius=radius, mode=mode, side=side)
        spoke_deltas_arm: dict[str, np.ndarray] = {}
        want_side = "L" if side == ".L" else ("R" if side == ".R" else "ANY")

        used_src_for_wheel: set[str] = set()
        for tmpl in templates:
            src_name, kind = _pick_candidate(tmpl.sem_ids, tmpl.prefer_names, want_side)
            if src_name is None:
                continue
            if src_name in used_src_for_wheel:
                continue
            sk_name, stype, is_excl, da_s = _materialize_target_key(src_name, kind, side)
            if sk_name in used_target_keys:
                continue
            used_src_for_wheel.add(src_name)
            used_target_keys.add(sk_name)
            if not is_excl:
                native_claimed_morphs.add(sk_name)
            sp = fms.SpokeSpec(
                slot_id=tmpl.slot_id,
                label=tmpl.label,
                icon_id=tmpl.icon_id,
                angle_rad=math.radians(tmpl.angle_deg),
                morph_name=sk_name,
                source_type=stype,
                is_split=is_excl,
                raw_morph_name=src_name,
            )
            wheel.spokes.append(sp)
            spoke_deltas_arm[sp.slot_id] = da_s

        # Fallback: if CTRL_Mouth has no mouth_smile at +90°, promote mouth_cat to +90°
        if ctrl_name == "CTRL_Mouth":
            has_top = any(sp.slot_id == "mouth_smile" for sp in wheel.spokes)
            cat_sp = next((sp for sp in wheel.spokes if sp.slot_id == "mouth_cat"), None)
            if not has_top and cat_sp is not None:
                cat_sp.angle_rad = math.radians(90.0)

        if not wheel.spokes:
            return None

        fms.compute_circular_gaps(wheel.spokes)
        if mode == "WHEEL" and basis_co_arm is not None and faces_np.shape[0] > 0:
            adjs = fms.auto_damp_wheel_gammas(wheel, basis_co_arm, faces_np, spoke_deltas_arm)
            if adjs:
                logger.info("MMD Lite Face Rig %s auto-damped: %s", ctrl_name, adjs)
        return wheel

    wheels: list[fms.WheelSpec] = []
    for sd, s_lbl in ((".L", "L"), (".R", "R")):
        w_brow = _build_wheel(f"CTRL_Brow{sd}", f"FRM_Brow{sd}", f"BROW {s_lbl}", r_brow, fms.get_brow_templates(sd), sd)
        if w_brow:
            wheels.append(w_brow)
        w_eye = _build_wheel(f"CTRL_Blink{sd}", f"FRM_Blink{sd}", f"EYE {s_lbl}", r_eye, fms.get_eye_templates(sd), sd)
        if w_eye:
            wheels.append(w_eye)
        w_crn = _build_wheel(
            f"CTRL_Corner{sd}", f"FRM_Corner{sd}", f"CRN {s_lbl}", r_corner, fms.get_corner_templates(), sd, mode="VERTICAL"
        )
        if w_crn:
            wheels.append(w_crn)

    w_mouth = _build_wheel("CTRL_Mouth", "FRM_Mouth", "MOUTH", r_mouth, fms.get_mouth_templates(), "")
    if w_mouth:
        wheels.append(w_mouth)

    # Orthogonal Pupil Scale bindings on CTRL_Eyes (scale < 1.0 -> pupil_small, > 1.0 -> pupil_big)
    if eye_l and eye_r:
        for sem_id, p_expr in (("pupil_small", "max(0.0,min(1.0,(1.0-ps)*2.5))"), ("pupil_big", "max(0.0,min(1.0,(ps-1.0)*2.5))")):
            src_p, _ = _pick_candidate((sem_id,), (), "ANY")
            if src_p and src_p not in used_target_keys and morph_info[src_p]["type"] == "VERTEX":
                pupil_bindings[src_p] = p_expr
                used_target_keys.add(src_p)
                native_claimed_morphs.add(src_p)

    # --- Compute Non-Overlapping On-Face Coordinates ---
    eye_z = eye_center.z
    brow_fb_z = eye_z + (r_eye + r_brow) * 1.95
    brow_lm_l, brow_min_y_l = _avg_landmark(("brow_up", "brow_down", "brow_angry", "brow_sad", "brow_smile"), "L", Vector((raw_eye_xl, eye_front_y, brow_fb_z)))
    brow_lm_r, brow_min_y_r = _avg_landmark(("brow_up", "brow_down", "brow_angry", "brow_sad", "brow_smile"), "R", Vector((raw_eye_xr, eye_front_y, brow_fb_z)))
    brow_front_y = min(brow_min_y_l, brow_min_y_r)

    mouth_fb_z = eye_z - (r_eye + r_mouth) * 2.05
    mouth_lm, mouth_front_y = _avg_landmark(("vowel_a", "vowel_i", "vowel_u", "mouth_smile"), "BOTH", Vector((0.0, eye_front_y, mouth_fb_z)))

    def _front_surface_y(z_center: float, half_h: float, x_half_w: float, fallback_y: float) -> float:
        if basis_co_arm is None or basis_co_arm.shape[0] == 0:
            return fallback_y
        mask = (
            (np.abs(basis_co_arm[:, 2] - z_center) <= half_h)
            & (np.abs(basis_co_arm[:, 0]) <= x_half_w)
            & (basis_co_arm[:, 1] < eye_center.y + 0.02)
        )
        if np.any(mask):
            return min(fallback_y, float(np.min(basis_co_arm[mask, 1])))
        return fallback_y

    eye_x_abs = max(abs(raw_eye_xl), abs(raw_eye_xr), r_eye * 2.40)
    brow_z = max((brow_lm_l.z + brow_lm_r.z) * 0.5 + r_brow * 0.12, eye_z + (r_eye + r_brow) * 1.85)
    brow_x_abs = max((abs(brow_lm_l.x) + abs(brow_lm_r.x)) * 0.5, eye_x_abs)
    mouth_z = min(mouth_lm.z - r_mouth * 0.15, eye_z - (r_eye + r_mouth) * 2.08)
    corner_x_abs = r_mouth * 2.50

    eye_front_y = _front_surface_y(eye_z, max(0.018, r_eye * 1.4), eye_x_abs + r_eye * 1.8, eye_front_y)
    brow_front_y = _front_surface_y(brow_z, max(0.018, r_brow * 1.4), brow_x_abs + r_brow * 1.8, brow_front_y)
    mouth_front_y = _front_surface_y(mouth_z, max(0.018, r_mouth * 1.4), corner_x_abs + r_corner * 1.4, mouth_front_y)

    # Clear front offsets so bangs/eyelashes never occlude guide rings or labels
    pad_y = 0.024 * sc
    wheel_specs_pos: dict[str, tuple[Vector, str]] = {
        "CTRL_Brow.L":   (Vector(( brow_x_abs,   brow_front_y - pad_y, brow_z)), "brow"),
        "CTRL_Brow.R":   (Vector((-brow_x_abs,   brow_front_y - pad_y, brow_z)), "brow"),
        "CTRL_Blink.L":  (Vector(( eye_x_abs,    eye_front_y - pad_y,  eye_z)), "eye"),
        "CTRL_Blink.R":  (Vector((-eye_x_abs,    eye_front_y - pad_y,  eye_z)), "eye"),
        "CTRL_Mouth":    (Vector((0.0,           mouth_front_y - pad_y, mouth_z)), "mouth"),
        "CTRL_Corner.L": (Vector(( corner_x_abs, mouth_front_y - pad_y, mouth_z)), "corner"),
        "CTRL_Corner.R": (Vector((-corner_x_abs, mouth_front_y - pad_y, mouth_z)), "corner"),
    }

    # Build per-wheel guide frame widgets and shared compact handle widgets
    frame_widgets: dict[str, bpy.types.Object] = {}
    for w in wheels:
        frame_widgets[w.frame_name] = _create_wheel_frame_widget(wgt_col, f"WGT_MMD_{w.frame_name}", w)
    handle_widgets = {
        "brow": _create_handle_widget(wgt_col, "WGT_MMD_Handle_Brow", r_brow * 0.17, "wheel"),
        "eye": _create_handle_widget(wgt_col, "WGT_MMD_Handle_Eye", r_eye * 0.17, "wheel"),
        "mouth": _create_handle_widget(wgt_col, "WGT_MMD_Handle_Mouth", r_mouth * 0.16, "wheel"),
        "corner": _create_handle_widget(wgt_col, "WGT_MMD_Handle_Corner", r_corner * 0.25, "corner"),
    }
    def _eye_rest_target(eye_bone, look_y_val: float) -> Vector:
        head = eye_bone.head_local.copy()
        ray = eye_bone.tail_local - eye_bone.head_local
        ray = ray.normalized() if ray.length > 1e-6 else Vector((0.0, -1.0, 0.0))
        if ray.y < -1e-4:
            t = (look_y_val - head.y) / ray.y
            if t > 0.01:
                return head + ray * t
        return Vector((head.x, look_y_val, head.z))

    look_y = min(
        eye_front_y - pad_y - max(0.065, vis_eye_dist * 0.85),
        eye_center.y - max(0.12, vis_eye_dist * 1.45),
    )
    if eye_l and eye_r:
        look_y = min(look_y, min(eye_l.head_local.y, eye_r.head_local.y) - 0.10)
        eye_target_l = _eye_rest_target(eye_l, look_y)
        eye_target_r = _eye_rest_target(eye_r, look_y)
        eye_goggle_center = (eye_target_l + eye_target_r) * 0.5
        actual_half_x = abs(eye_target_l.x - eye_target_r.x) * 0.5
    else:
        eye_target_l = eye_target_r = eye_goggle_center = Vector((0.0, look_y, eye_center.z))
        actual_half_x = max(eye_x_abs * 0.85, r_eye * 1.8)

    goggle_rad = max(0.009, min(r_eye * 0.72, max(actual_half_x * 0.95, 0.011)))
    goggle_half_x = max(actual_half_x, goggle_rad * 0.85)
    sub_rad = min(max(0.0032, goggle_rad * 0.52), max(0.0032, actual_half_x * 0.72))
    w_eye_master, w_eye_sub = _create_eye_goggle_widgets(wgt_col, goggle_half_x, goggle_rad, sub_rad=sub_rad)

    # --- Labeled Secondary Morph Slider HUD Board (hidden by default) ---
    slider_len = 0.042 * sc
    col_meta = [
        (1, "BROW", "THEME03"),
        (2, "EYE", "THEME04"),
        (3, "MOUTH", "THEME01"),
        (4, "FX", "THEME09"),
    ]
    grouped: dict[int, list[dict[str, Any]]] = {c: [] for c, _, _ in col_meta}
    for mp in morphs_meta:
        cat = int(mp.get("category", 4))
        grouped[cat if cat in grouped else 4].append(mp)

    col_spacing_x = 0.092 * sc
    row_spacing_z = slider_len * 1.85
    max_rows = 10

    col_widths: list[tuple[int, str, str, int, int]] = []
    total_subcols = 0
    for cat, label, pal in col_meta:
        n_items = len(grouped[cat])
        if n_items == 0:
            continue
        sub_n = max(1, math.ceil(n_items / float(max_rows)))
        col_widths.append((cat, label, pal, total_subcols, sub_n))
        total_subcols += sub_n
    total_subcols = max(total_subcols, 4)

    board_w = total_subcols * col_spacing_x + 0.06 * sc
    max_used_rows = max((min(len(grouped[c]), max_rows) for c, _, _, _, _ in col_widths), default=4)
    header_h = 0.055 * sc
    sliders_zone_h = max_used_rows * row_spacing_z + 0.07 * sc
    board_h = header_h + sliders_zone_h
    board_origin = Vector((head_pos.x + head_h * 1.48 * sc, eye_center.y - head_h * 0.15, eye_center.z + head_h * 0.90))

    hv: list[tuple[float, float, float]] = []
    he: list[tuple[int, int]] = []

    def _h_rect(x0, z0, x1, z1):
        _append_polyline(hv, he, [(x0, z0), (x1, z0), (x1, z1), (x0, z1)], closed=True)

    _h_rect(0.0, -board_h, board_w, 0.0)
    _append_line(hv, he, (0.0, -header_h, 0.0), (board_w, -header_h, 0.0))
    _draw_text(hv, he, "MORPHS (SECONDARY)", board_w * 0.5, -header_h * 0.5, 0.022 * sc)

    slider_zone_top_z = -header_h - 0.048 * sc
    slider_specs: list[tuple[dict[str, Any], float, float, str]] = []
    for cat, label, pal, start_sub, sub_n in col_widths:
        col_x0 = 0.03 * sc + start_sub * col_spacing_x
        col_cx = col_x0 + (sub_n * col_spacing_x) * 0.5
        _draw_text(hv, he, label, col_cx, -header_h - 0.022 * sc, 0.017 * sc)
        if start_sub > 0:
            _append_line(hv, he, (col_x0, -header_h, 0.0), (col_x0, -board_h, 0.0))
        for idx, mp in enumerate(grouped[cat]):
            sub_col = idx // max_rows
            row = idx % max_rows
            sx = col_x0 + (sub_col + 0.5) * col_spacing_x
            sz_base = slider_zone_top_z - slider_len - row * row_spacing_z
            _append_line(hv, he, (sx, sz_base, 0.0), (sx, sz_base + slider_len, 0.0))
            _append_line(hv, he, (sx - 0.010 * sc, sz_base, 0.0), (sx + 0.010 * sc, sz_base, 0.0))
            _append_line(hv, he, (sx - 0.006 * sc, sz_base + slider_len * 0.5, 0.0), (sx + 0.006 * sc, sz_base + slider_len * 0.5, 0.0))
            _append_line(hv, he, (sx - 0.010 * sc, sz_base + slider_len, 0.0), (sx + 0.010 * sc, sz_base + slider_len, 0.0))
            _draw_text(hv, he, _short_slider_label(mp.get("name", "")), sx, sz_base - 0.014 * sc, 0.011 * sc)
            slider_specs.append((mp, sx, sz_base, pal))

    w_hud = _make_wire_widget(
        f"WGT_MMD_FaceHUD_{rig_obj.name[:24]}",
        hv,
        he,
        wgt_col,
        replace=True,
    )

    # --- Create Bones (idempotent cleanup first) ---
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = arm_data.edit_bones
    stale = [
        b.name for b in ebs
        if b.name.startswith(("CTRL_FaceBoard", "CTRL_Eye", "CTRL_Blink", "CTRL_Brow", "CTRL_Mouth", "CTRL_Corner", "FRM_", "SLD_", "MCH-Eyes_Parent", "MCH-FaceBoard_Parent"))
    ]
    for sn in stale:
        eb = ebs.get(sn)
        if eb is not None:
            ebs.remove(eb)

    root_eb = ebs.get("root") or ebs.get("Root") or ebs.get("全ての親")
    root_target_name = root_eb.name if root_eb is not None else ""
    head_eb = ebs.get("DEF-spine.006") or ebs.get("ORG-spine.006") or ebs.get("Head")
    primary_bones: list[str] = []
    guide_bones: list[str] = []
    board_bones: list[str] = []
    eye_ctrl_bones: list[str] = []
    mch_bones: list[str] = []
    slider_bone_by_morph: dict[str, str] = {}
    slider_palette_by_bone: dict[str, str] = {}

    try:
        # 1. Compact head-normalized Eye Look-At Goggle aligned along exact eye rest rays
        if eye_l and eye_r:
            mch_e = ebs.new("MCH-Eyes_Parent")
            mch_e.head = eye_goggle_center.copy()
            mch_e.tail = mch_e.head + Vector((0.0, 0.0, max(0.032, vis_eye_dist * 0.40)))
            mch_e.roll = 0.0
            mch_e.parent = None
            mch_e.use_deform = False
            mch_bones.append(mch_e.name)

            m_eb = ebs.new("CTRL_Eyes")
            m_eb.head = mch_e.head.copy()
            m_eb.tail = mch_e.tail.copy()
            m_eb.roll = 0.0
            m_eb.parent = mch_e
            eye_ctrl_bones.append(m_eb.name)

            for sd, target_pos in ((".L", eye_target_l), (".R", eye_target_r)):
                c_eb = ebs.new(f"CTRL_Eye{sd}")
                c_eb.head = target_pos.copy()
                c_eb.tail = c_eb.head + Vector((0.0, 0.0, max(0.020, vis_eye_dist * 0.26)))
                c_eb.roll = 0.0
                # Parent to MCH-Eyes_Parent (not CTRL_Eyes) so scaling CTRL_Eyes for pupils never pulls eyes cross-eyed
                c_eb.parent = mch_e
                eye_ctrl_bones.append(c_eb.name)

        # 2. On-Face 2D Convex Wheels & 1D Corner Tracks + sibling non-selectable Guide Frames
        for w in wheels:
            pos, _scheme = wheel_specs_pos[w.ctrl_name]
            feb = ebs.new(w.frame_name)
            feb.head = pos.copy()
            feb.tail = pos + Vector((0.0, 0.0, w.radius))
            feb.roll = 0.0
            if head_eb is not None:
                feb.parent = head_eb
            elif root_eb is not None:
                feb.parent = root_eb
            guide_bones.append(feb.name)

            ceb = ebs.new(w.ctrl_name)
            ceb.head = pos.copy()
            ceb.tail = pos + Vector((0.0, 0.0, w.radius))
            ceb.roll = 0.0
            if head_eb is not None:
                ceb.parent = head_eb
            elif root_eb is not None:
                ceb.parent = root_eb
            primary_bones.append(ceb.name)

        # 3. Secondary Morph Slider HUD Root (unparented MCH parent avoids root double-transform)
        mch_fb = ebs.new("MCH-FaceBoard_Parent")
        mch_fb.head = board_origin.copy()
        mch_fb.tail = board_origin + Vector((0.0, 0.0, 1.0))
        mch_fb.roll = 0.0
        mch_fb.parent = None
        mch_fb.use_deform = False
        mch_bones.append(mch_fb.name)

        fb_root = ebs.new("CTRL_FaceBoard_Root")
        fb_root.head = mch_fb.head.copy()
        fb_root.tail = mch_fb.tail.copy()
        fb_root.roll = 0.0
        fb_root.parent = mch_fb
        board_bones.append(fb_root.name)

        # 4. Secondary Morph Sliders
        for idx, (mp, sx, sz_base, pal) in enumerate(slider_specs):
            mname = mp.get("name", f"Morph_{idx}")
            s_name = f"SLD_{mname}"[:58]
            suffix = 1
            while s_name in ebs:
                s_name = f"SLD_{mname[:48]}_{suffix:02d}"
                suffix += 1
            s_eb = ebs.new(s_name)
            s_eb.head = board_origin + Vector((sx, 0.0, sz_base))
            s_eb.tail = s_eb.head + Vector((0.0, 0.0, 0.022 * sc))
            s_eb.roll = 0.0
            s_eb.parent = fb_root
            s_eb["mmd_morph_name"] = mname
            s_eb["mmd_morph_type"] = mp.get("type", "VERTEX")
            board_bones.append(s_eb.name)
            slider_bone_by_morph[mname] = s_eb.name
            slider_palette_by_bone[s_eb.name] = pal
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    # --- Configure PoseBones (Shapes, Colors, Limits, Follow-Head) ---
    pbs = rig_obj.pose.bones

    # Prune stale constraint drivers before wiring new parent-switch drivers
    if rig_obj.animation_data and rig_obj.animation_data.drivers:
        stale_prefixes = (
            'pose.bones["CTRL_Eyes"].constraints',
            'pose.bones["CTRL_FaceBoard_Root"].constraints',
            'pose.bones["MCH-Eyes_Parent"].constraints',
            'pose.bones["MCH-FaceBoard_Parent"].constraints',
        )
        for fc in list(rig_obj.animation_data.drivers):
            if fc.data_path.startswith(stale_prefixes):
                rig_obj.animation_data.drivers.remove(fc)

    def _wire_parent_switch(
        mch_name: str,
        ctrl_name: str,
        r_name: str,
        h_name: str,
        con_name: str,
    ) -> None:
        mpb = pbs.get(mch_name)
        if mpb is None:
            return
        for old_c in [c for c in mpb.constraints if c.name == con_name or c.type == "ARMATURE"]:
            mpb.constraints.remove(old_c)
        if not r_name and not h_name:
            return
        con = mpb.constraints.new("ARMATURE")
        con.name = con_name

        def _drive_weight(target_item, expr: str) -> None:
            drv = target_item.driver_add("weight").driver
            drv.type = "SCRIPTED"
            v = drv.variables.new()
            v.name = "fh"
            v.type = "SINGLE_PROP"
            v.targets[0].id = rig_obj
            v.targets[0].data_path = f'pose.bones["{ctrl_name}"]["follow_head"]'
            drv.expression = expr

        if r_name and h_name:
            t_root = con.targets.new()
            t_root.target = rig_obj
            t_root.subtarget = r_name
            t_root.weight = 0.0
            t_head = con.targets.new()
            t_head.target = rig_obj
            t_head.subtarget = h_name
            t_head.weight = 1.0
            _drive_weight(t_root, "1.0-fh")
            _drive_weight(t_head, "fh")
        elif h_name:
            t_head = con.targets.new()
            t_head.target = rig_obj
            t_head.subtarget = h_name
            t_head.weight = 1.0
            _drive_weight(t_head, "fh")
        else:
            t_root = con.targets.new()
            t_root.target = rig_obj
            t_root.subtarget = r_name
            t_root.weight = 1.0

    head_target_name = "DEF-spine.006" if "DEF-spine.006" in pbs else (head_bone.name if head_bone else "")

    if eye_l and eye_r:
        g_ctrl, g_frm, g_act = _COLOR_SCHEMES["gaze"]
        for bn, wobj, col_rgb in (
            ("CTRL_Eyes", w_eye_master, g_ctrl),
            ("CTRL_Eye.L", w_eye_sub, g_frm),
            ("CTRL_Eye.R", w_eye_sub, g_frm),
        ):
            pb = pbs.get(bn)
            if pb is not None:
                pb.custom_shape = wobj
                pb.use_custom_shape_bone_size = False
                if hasattr(pb, "custom_shape_wire_width"):
                    pb.custom_shape_wire_width = 1.6 if bn == "CTRL_Eyes" else 1.4
                _set_bone_custom_color(arm_data, pbs, bn, col_rgb, g_act)

        eyes_pb = pbs.get("CTRL_Eyes")
        if eyes_pb is not None:
            eyes_pb["follow_head"] = 1.0
            eyes_pb.id_properties_ui("follow_head").update(
                min=0.0, max=1.0, description="Follow Head bone (1) or stay fixed in root space (0)"
            )
            eyes_pb.lock_rotation = (True, True, True)
            eyes_pb.lock_scale = (False, False, False)
            ls_con = eyes_pb.constraints.new("LIMIT_SCALE")
            ls_con.owner_space = "LOCAL"
            ls_con.use_transform_limit = True
            ls_con.use_min_x = ls_con.use_max_x = True
            ls_con.use_min_y = ls_con.use_max_y = True
            ls_con.use_min_z = ls_con.use_max_z = True
            ls_con.min_x = ls_con.min_y = ls_con.min_z = 0.5
            ls_con.max_x = ls_con.max_y = ls_con.max_z = 1.5

            for old_c in [c for c in eyes_pb.constraints if c.name == "MMD_Eyes_Follow_Head"]:
                eyes_pb.constraints.remove(old_c)
            _wire_parent_switch(
                "MCH-Eyes_Parent",
                "CTRL_Eyes",
                root_target_name,
                head_target_name,
                "MMD_Eyes_ParentSwitch",
            )

        for sd in (".L", ".R"):
            c_pb = pbs.get(f"CTRL_Eye{sd}")
            if c_pb is None:
                continue
            c_pb.lock_rotation = (True, True, True)
            c_pb.lock_scale = (True, True, True)
            for old_c in [c for c in c_pb.constraints if c.name == "MMD_Eye_FollowMaster"]:
                c_pb.constraints.remove(old_c)
            cl = c_pb.constraints.new("COPY_LOCATION")
            cl.name = "MMD_Eye_FollowMaster"
            cl.target = rig_obj
            cl.subtarget = "CTRL_Eyes"
            cl.target_space = "LOCAL"
            cl.owner_space = "LOCAL"
            cl.use_offset = True

        for sd, eb_name, ctrl_name in ((".L", "DEF-eye.L", "CTRL_Eye.L"), (".R", "DEF-eye.R", "CTRL_Eye.R")):
            epb = pbs.get(eb_name)
            eb_data = arm_data.bones.get(eb_name)
            if epb is None or eb_data is None:
                continue
            for old_c in [c for c in epb.constraints if c.name.startswith("MMD_Eye_")]:
                epb.constraints.remove(old_c)

            er_data = arm_data.bones.get(f"DEF-eye_return{sd}")
            if er_data is not None:
                lever_r = (er_data.head_local - eb_data.head_local).length
            elif basis_co_arm is not None:
                vg = mesh_obj.vertex_groups.get(eb_name)
                dists = []
                if vg is not None:
                    gi = vg.index
                    eh = np.array(eb_data.head_local, dtype=np.float32)
                    for vi, v in enumerate(mesh_obj.data.vertices):
                        if any(g.group == gi and g.weight > 0.2 for g in v.groups):
                            dists.append(float(np.linalg.norm(basis_co_arm[vi] - eh)))
                if dists:
                    dists.sort()
                    lever_r = dists[min(len(dists) - 1, int(len(dists) * 0.9))]
                else:
                    lever_r = 0.025
            else:
                lever_r = 0.025
            lever_r = max(0.015, min(0.10, lever_r))

            max_dx = max(0.007, vis_eye_dist * 0.14)
            max_dz = max(0.005, vis_eye_dist * 0.10)
            max_yaw = max(math.radians(8.0), min(math.radians(26.0), math.asin(min(0.45, max_dx / lever_r))))
            max_pitch = max(math.radians(6.0), min(math.radians(20.0), math.asin(min(0.35, max_dz / lever_r))))

            dt = epb.constraints.new("DAMPED_TRACK")
            dt.name = "MMD_Eye_Track"
            dt.target = rig_obj
            dt.subtarget = ctrl_name
            dt.track_axis = "TRACK_Y"
            lr = epb.constraints.new("LIMIT_ROTATION")
            lr.name = "MMD_Eye_Limit"
            lr.owner_space = "LOCAL"
            lr.use_limit_x = lr.use_limit_y = lr.use_limit_z = True
            lr.min_x, lr.max_x = -max_pitch, max_pitch
            lr.min_y, lr.max_y = 0.0, 0.0
            lr.min_z, lr.max_z = -max_yaw, max_yaw

    # Configure Guide Frames (non-selectable) and Interactive Handles
    for w in wheels:
        _pos, scheme = wheel_specs_pos[w.ctrl_name]
        c_rgb, f_rgb, a_rgb = _COLOR_SCHEMES[scheme]

        # Guide Frame
        f_data = arm_data.bones.get(w.frame_name)
        if f_data is not None:
            f_data.hide_select = True
        fpb = pbs.get(w.frame_name)
        if fpb is not None:
            fpb.custom_shape = frame_widgets[w.frame_name]
            fpb.use_custom_shape_bone_size = False
            if hasattr(fpb, "custom_shape_wire_width"):
                fpb.custom_shape_wire_width = 1.45
            fpb.lock_location = (True, True, True)
            fpb.lock_rotation = (True, True, True)
            fpb.lock_scale = (True, True, True)
            _set_bone_custom_color(arm_data, pbs, w.frame_name, f_rgb, a_rgb)

        # Interactive Handle
        cpb = pbs.get(w.ctrl_name)
        if cpb is not None:
            cpb.custom_shape = handle_widgets[scheme]
            cpb.use_custom_shape_bone_size = False
            if hasattr(cpb, "custom_shape_wire_width"):
                cpb.custom_shape_wire_width = 2.6
            cpb.lock_rotation = (True, True, True)
            cpb.lock_scale = (True, True, True)
            _set_bone_custom_color(arm_data, pbs, w.ctrl_name, c_rgb, a_rgb)
            if w.mode == "VERTICAL":
                cpb.lock_location = (True, False, True)
                _add_limit_loc(cpb, 0.0, 0.0, -w.radius, w.radius, 0.0, 0.0)
            else:
                cpb.lock_location = (False, False, True)
                _add_limit_loc(cpb, -w.radius, w.radius, -w.radius, w.radius, 0.0, 0.0)
                _add_limit_distance_inside(cpb, rig_obj, w.frame_name, w.radius)

    # Secondary Slider HUD Root
    fb_pb = pbs.get("CTRL_FaceBoard_Root")
    if fb_pb is not None:
        fb_pb.custom_shape = w_hud
        fb_pb.use_custom_shape_bone_size = False
        _set_bone_custom_color(arm_data, pbs, "CTRL_FaceBoard_Root", (0.72, 0.72, 0.78), (1.0, 1.0, 1.0))
        fb_pb["follow_head"] = 1.0
        fb_pb.id_properties_ui("follow_head").update(
            min=0.0, max=1.0, description="Follow Head bone (1) or stay fixed in root space (0)"
        )
        for old_c in [c for c in fb_pb.constraints if c.name == "MMD_Follow_Head"]:
            fb_pb.constraints.remove(old_c)
        _wire_parent_switch(
            "MCH-FaceBoard_Parent",
            "CTRL_FaceBoard_Root",
            root_target_name,
            head_target_name,
            "MMD_FaceBoard_ParentSwitch",
        )

    # Secondary Slider Knobs
    _pal_rgb = {
        "THEME03": ((0.22, 0.90, 0.36), (0.88, 1.0, 0.85)),
        "THEME04": ((0.18, 0.84, 1.00), (0.85, 1.0, 1.0)),
        "THEME01": ((1.00, 0.36, 0.32), (1.0, 0.88, 0.86)),
        "THEME09": ((1.00, 0.80, 0.16), (1.0, 0.96, 0.78)),
    }
    for s_name in slider_bone_by_morph.values():
        pb = pbs.get(s_name)
        if pb is None:
            continue
        pb.custom_shape = common_widgets["knob"]
        pb.use_custom_shape_bone_size = True
        nr, ar = _pal_rgb.get(slider_palette_by_bone.get(s_name, "THEME09"), ((1.0, 0.8, 0.2), (1.0, 1.0, 0.9)))
        _set_bone_custom_color(arm_data, pbs, s_name, nr, ar)
        pb.lock_location = (True, False, True)
        pb.lock_rotation = (True, True, True)
        pb.lock_scale = (True, True, True)
        _add_limit_loc(pb, 0.0, 0.0, 0.0, slider_len, 0.0, 0.0)

    # --- Bone Collections ---
    if hasattr(arm_data, "collections"):
        for old_col in ("Face", "Face (Primary)", "Face (Secondary)", "Face - Primary", "Face - Morph Board"):
            oc = arm_data.collections.get(old_col)
            if oc is not None:
                arm_data.collections.remove(oc)

        col_onface = arm_data.collections.get(ON_FACE_COL_NAME) or arm_data.collections.new(ON_FACE_COL_NAME)
        for bn in primary_bones + eye_ctrl_bones:
            b = arm_data.bones.get(bn)
            if b is not None:
                col_onface.assign(b)
        col_onface.is_visible = True

        col_guides = arm_data.collections.get(GUIDES_COL_NAME) or arm_data.collections.new(GUIDES_COL_NAME)
        for bn in guide_bones:
            b = arm_data.bones.get(bn)
            if b is not None:
                col_guides.assign(b)
        col_guides.is_visible = True

        col_sliders = arm_data.collections.get(SLIDERS_COL_NAME) or arm_data.collections.new(SLIDERS_COL_NAME)
        for bn in board_bones:
            b = arm_data.bones.get(bn)
            if b is not None:
                col_sliders.assign(b)
        col_sliders.is_visible = False

        col_def_eyes = arm_data.collections.get(DEF_EYES_COL_NAME)
        if col_def_eyes is not None:
            col_def_eyes.is_visible = False

        if mch_bones:
            col_mch = arm_data.collections.get("MCH")
            if col_mch is None:
                col_mch = arm_data.collections.new("MCH")
                col_mch.is_visible = False
            for bn in mch_bones:
                b = arm_data.bones.get(bn)
                if b is not None:
                    col_mch.assign(b)

    # --- Wire Shape Key Drivers ---
    inv_sld = f"{1.0 / max(1e-5, slider_len):.4f}"
    group_refs: dict[str, list[tuple[str, float]]] = {}
    for mp in morphs_meta:
        if mp.get("type") == "GROUP":
            gm_name = mp.get("name", "")
            for off in mp.get("offsets", []):
                child_n = off.get("morph_name", "")
                fac = float(off.get("factor", 1.0))
                if child_n and gm_name:
                    group_refs.setdefault(child_n, []).append((gm_name, fac))

    # Build lookup: sk_name -> (wheel, spoke)
    wheel_spoke_by_sk: dict[str, tuple[fms.WheelSpec, fms.SpokeSpec]] = {}
    for w in wheels:
        for sp in w.spokes:
            wheel_spoke_by_sk[sp.morph_name] = (w, sp)

    # Clear stale drivers on split/baked shape keys
    if shape_keys is not None:
        for sk_name in split_baked_names:
            sk = shape_keys.get(sk_name)
            if sk is not None:
                try:
                    sk.driver_remove("value")
                except Exception:
                    pass

    # 1. Filtered morph slider drivers (combining native wheel/pupil bindings when applicable)
    for mp in morphs_meta:
        mname = mp.get("name", "")
        mtype = mp.get("type", "VERTEX")
        s_bone = slider_bone_by_morph.get(mname)
        if not s_bone:
            continue

        if mtype == "VERTEX" and shape_keys and mname in shape_keys:
            sk = shape_keys[mname]
            try:
                sk.driver_remove("value")
            except Exception:
                pass
            drv = sk.driver_add("value").driver
            drv.type = "SCRIPTED"
            _add_transform_var(drv, "sld", rig_obj, s_bone, "LOC_Y")
            terms = [f"sld*{inv_sld}"]

            ws = wheel_spoke_by_sk.get(mname)
            if ws is not None and not ws[1].is_split:
                w_obj, sp_obj = ws
                if w_obj.mode == "VERTICAL":
                    _add_transform_var(drv, "wy", rig_obj, w_obj.ctrl_name, "LOC_Y")
                    terms.append(fms.make_spoke_driver_expr(sp_obj, w_obj.radius, var_x="wx", var_y="wy", mode="VERTICAL"))
                else:
                    _add_transform_var(drv, "wx", rig_obj, w_obj.ctrl_name, "LOC_X")
                    _add_transform_var(drv, "wy", rig_obj, w_obj.ctrl_name, "LOC_Y")
                    terms.append(fms.make_spoke_driver_expr(sp_obj, w_obj.radius, var_x="wx", var_y="wy", mode="WHEEL"))
            elif mname in pupil_bindings:
                _add_transform_var(drv, "ps", rig_obj, "CTRL_Eyes", "SCALE_AVG")
                terms.append(pupil_bindings[mname])

            for gi, (gm_name, fac) in enumerate(group_refs.get(mname, [])):
                gm_bone = slider_bone_by_morph.get(gm_name)
                if gm_bone:
                    vn = f"g{gi}"
                    _add_transform_var(drv, vn, rig_obj, gm_bone, "LOC_Y")
                    terms.append(f"{vn}*{inv_sld}*{fac:.4f}")

            drv.expression = f"min(1.0,max(0.0,{'+'.join(terms)}))"

        elif mtype == "MATERIAL":
            for off in mp.get("offsets", []):
                tmat_name = off.get("target_material", "")
                mat = bpy.data.materials.get(tmat_name) if tmat_name else None
                if mat is None or not mat.use_nodes:
                    continue
                n_alpha = mat.node_tree.nodes.get("MMD_Morph_AlphaMul")
                if n_alpha is not None:
                    diff_a = float(off.get("diffuse", [1, 1, 1, 1])[3])
                    off_type = int(off.get("offset_type", 0))
                    if off_type == 0 and abs(diff_a - 1.0) > 0.01:
                        drv = n_alpha.outputs[0].driver_add("default_value").driver
                        drv.type = "SCRIPTED"
                        _add_transform_var(drv, "sld", rig_obj, s_bone, "LOC_Y")
                        drv.expression = f"1.0+(({diff_a:.4f})-1.0)*min(1.0,max(0.0,sld*{inv_sld}))"
                    elif off_type == 1 and abs(diff_a) > 0.01:
                        drv = n_alpha.outputs[0].driver_add("default_value").driver
                        drv.type = "SCRIPTED"
                        _add_transform_var(drv, "sld", rig_obj, s_bone, "LOC_Y")
                        drv.expression = f"min(1.0,max(0.0,1.0+({diff_a:.4f})*min(1.0,max(0.0,sld*{inv_sld}))))"

        elif mtype == "BONE":
            for off in mp.get("offsets", []):
                tb_name = off.get("bone_name", "")
                if tb_name.startswith(("DEF-spine", "ORG-", "MCH-", "CTRL_", "FRM_", "SLD_")):
                    continue
                tpb = pbs.get(tb_name)
                if tpb is None:
                    continue
                loc_off = off.get("loc_arm", [0.0, 0.0, 0.0])
                if sum(abs(x) for x in loc_off) > 1e-5:
                    for axis_i in range(3):
                        if abs(loc_off[axis_i]) < 1e-5:
                            continue
                        drv = tpb.driver_add("location", axis_i).driver
                        drv.type = "SCRIPTED"
                        _add_transform_var(drv, "sld", rig_obj, s_bone, "LOC_Y")
                        drv.expression = f"({loc_off[axis_i]:.5f})*min(1.0,max(0.0,sld*{inv_sld}))"

        elif mtype == "UV":
            du, dv = mp.get("avg_offset", [0.0, 0.0])
            if abs(du) > 1e-5 or abs(dv) > 1e-5:
                for mat in mesh_obj.data.materials:
                    if mat is None or not mat.use_nodes:
                        continue
                    n_map = mat.node_tree.nodes.get("MMD_UV_Offset")
                    if n_map is not None:
                        if abs(du) > 1e-5:
                            drv = n_map.inputs["Location"].driver_add("default_value", 0).driver
                            drv.type = "SCRIPTED"
                            _add_transform_var(drv, "sld", rig_obj, s_bone, "LOC_Y")
                            drv.expression = f"({du:.5f})*min(1.0,max(0.0,sld*{inv_sld}))"
                        if abs(dv) > 1e-5:
                            drv = n_map.inputs["Location"].driver_add("default_value", 1).driver
                            drv.type = "SCRIPTED"
                            _add_transform_var(drv, "sld", rig_obj, s_bone, "LOC_Y")
                            drv.expression = f"({dv:.5f})*min(1.0,max(0.0,sld*{inv_sld}))"

    # 2. Exclusive Split & GROUP-Baked Shape Key drivers
    if shape_keys is not None:
        for sk_name in sorted(split_baked_names):
            sk = shape_keys.get(sk_name)
            ws = wheel_spoke_by_sk.get(sk_name)
            if sk is None or ws is None:
                continue
            w_obj, sp_obj = ws
            drv = sk.driver_add("value").driver
            drv.type = "SCRIPTED"
            if w_obj.mode == "VERTICAL":
                _add_transform_var(drv, "wy", rig_obj, w_obj.ctrl_name, "LOC_Y")
                drv.expression = fms.make_spoke_driver_expr(sp_obj, w_obj.radius, var_x="wx", var_y="wy", mode="VERTICAL")
            else:
                _add_transform_var(drv, "wx", rig_obj, w_obj.ctrl_name, "LOC_X")
                _add_transform_var(drv, "wy", rig_obj, w_obj.ctrl_name, "LOC_Y")
                drv.expression = fms.make_spoke_driver_expr(sp_obj, w_obj.radius, var_x="wx", var_y="wy", mode="WHEEL")

    # Save concise summary metadata on armature for introspection / debugging
    rig_obj["mmd_face_wheels"] = json.dumps(
        [
            {
                "ctrl": w.ctrl_name,
                "frame": w.frame_name,
                "mode": w.mode,
                "radius": round(w.radius, 5),
                "spokes": [
                    {
                        "slot": sp.slot_id,
                        "label": sp.label,
                        "morph": sp.morph_name,
                        "src": sp.source_type,
                        "gamma": round(sp.gamma, 2),
                    }
                    for sp in w.spokes
                ],
            }
            for w in wheels
        ],
        ensure_ascii=False,
    )

    rig_obj.mmd_lite.has_face_rig = True
    mesh_obj.mmd_lite.has_face_rig = True
    return {
        "sliders": len(slider_bone_by_morph),
        "primary": len(primary_bones),
        "guides": len(guide_bones),
        "eyes": len(eye_ctrl_bones),
        "split_keys": len(split_baked_names),
        "filtered_out": filtered_out,
    }
