"""Pure NumPy + Blender Image API texture atlas packer (zero external PIL dependency)."""

from __future__ import annotations

import math

import bpy
import numpy as np


def _resize_rgba_nearest(arr: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """Fast vectorized nearest/area resize of (H, W, 4) float32 RGBA array."""
    h, w, _ = arr.shape
    if h == new_h and w == new_w:
        return arr
    yi = np.clip((np.arange(new_h) * (h / float(new_h))).astype(np.int32), 0, h - 1)
    xi = np.clip((np.arange(new_w) * (w / float(new_w))).astype(np.int32), 0, w - 1)
    return arr[np.ix_(yi, xi)]


def _read_image_rgba(image: bpy.types.Image) -> np.ndarray:
    w, h = int(image.size[0]), int(image.size[1])
    buf = np.empty(w * h * 4, dtype=np.float32)
    image.pixels.foreach_get(buf)
    return buf.reshape((h, w, 4))


def _next_pow2(n: int, min_val: int = 64, max_val: int = 4096) -> int:
    v = max(min_val, 1)
    while v < n and v < max_val:
        v <<= 1
    return min(v, max_val)


def _pack_shelf(sizes: list[tuple[str, int, int]], max_w: int, padding: int) -> tuple[dict[str, tuple[int, int]], int, int] | None:
    """Simple shelf bin packing sorted by descending height. Returns placements & atlas (w, h)."""
    order = sorted(sizes, key=lambda it: it[2], reverse=True)
    placements: dict[str, tuple[int, int]] = {}
    x = padding
    y = padding
    row_h = 0
    used_w = 0

    for key, tw, th in order:
        if tw + padding * 2 > max_w:
            return None
        if x + tw + padding > max_w:
            x = padding
            y += row_h + padding
            row_h = 0
        placements[key] = (x, y)
        x += tw + padding
        used_w = max(used_w, x)
        row_h = max(row_h, th)

    used_h = y + row_h + padding
    if used_h > max_w:
        return None
    return placements, used_w, used_h


def build_texture_atlas(
    atlas_name: str,
    image_map: dict[str, bpy.types.Image | None],
    solid_colors: dict[str, tuple[float, float, float, float]] | None = None,
    max_size: int = 4096,
    padding: int = 4,
    with_alpha: bool = False,
) -> tuple[bpy.types.Image, dict[str, tuple[float, float, float, float]]]:
    """Pack multiple textures (and optional tiny solid color swatches) into one packed Blender Image.

    Returns (atlas_image, uv_rects) where uv_rects[key] = (u0, v0, u_scale, v_scale).
    """
    tiles: dict[str, np.ndarray] = {}
    for key, img in image_map.items():
        if img is not None and int(img.size[0]) > 0 and int(img.size[1]) > 0:
            tiles[key] = _read_image_rgba(img)
    if solid_colors:
        for key, rgba in solid_colors.items():
            swatch = np.empty((16, 16, 4), dtype=np.float32)
            swatch[..., 0] = rgba[0]
            swatch[..., 1] = rgba[1]
            swatch[..., 2] = rgba[2]
            swatch[..., 3] = rgba[3] if with_alpha else 1.0
            tiles[key] = swatch

    if not tiles:
        empty_img = bpy.data.images.new(atlas_name, width=64, height=64, alpha=with_alpha)
        empty_img.pixels.foreach_set(np.ones(64 * 64 * 4, dtype=np.float32))
        empty_img.pack()
        return empty_img, {}

    # Iteratively scale down if total tiles don't fit within max_size x max_size
    scale = 1.0
    max_dim = max(512, int(max_size))
    placements = None
    used_w = used_h = max_dim
    scaled_sizes: list[tuple[str, int, int]] = []

    for _ in range(8):
        scaled_sizes = []
        for k, arr in tiles.items():
            th, tw, _ = arr.shape
            nw = max(4, int(round(tw * scale)))
            nh = max(4, int(round(th * scale)))
            scaled_sizes.append((k, nw, nh))
        res = _pack_shelf(scaled_sizes, max_dim, padding)
        if res is not None:
            placements, used_w, used_h = res
            break
        scale *= 0.72

    if placements is None:
        # Emergency fit: force uniform small tiles
        count = max(1, len(tiles))
        cell = max(16, (max_dim // int(math.ceil(math.sqrt(count)))) - padding * 2)
        scaled_sizes = [(k, cell, cell) for k in tiles]
        res = _pack_shelf(scaled_sizes, max_dim, padding)
        assert res is not None
        placements, used_w, used_h = res

    atlas_w = _next_pow2(used_w, min_val=64, max_val=max_dim)
    atlas_h = _next_pow2(used_h, min_val=64, max_val=max_dim)

    canvas = np.zeros((atlas_h, atlas_w, 4), dtype=np.float32)
    if not with_alpha:
        canvas[..., 3] = 1.0

    size_lookup = {k: (nw, nh) for k, nw, nh in scaled_sizes}
    uv_rects: dict[str, tuple[float, float, float, float]] = {}

    for k, (px, py) in placements.items():
        nw, nh = size_lookup[k]
        tile = _resize_rgba_nearest(tiles[k], nh, nw)
        if not with_alpha:
            tile = tile.copy()
            tile[..., 3] = 1.0

        # Place main tile
        canvas[py : py + nh, px : px + nw] = tile

        # Edge-clamp gutter padding to prevent mipmap / bilinear seam bleeding
        pad = min(padding, px, py, atlas_w - (px + nw), atlas_h - (py + nh))
        if pad > 0:
            canvas[py : py + nh, px - pad : px] = tile[:, :1]
            canvas[py : py + nh, px + nw : px + nw + pad] = tile[:, -1:]
            canvas[py - pad : py, px - pad : px + nw + pad] = canvas[py : py + 1, px - pad : px + nw + pad]
            canvas[py + nh : py + nh + pad, px - pad : px + nw + pad] = canvas[
                py + nh - 1 : py + nh, px - pad : px + nw + pad
            ]

        # Inset UV rect by half texel for crisp sampling
        u0 = (px + 0.5) / float(atlas_w)
        v0 = (py + 0.5) / float(atlas_h)
        u_scale = max(0.0, (nw - 1.0) / float(atlas_w))
        v_scale = max(0.0, (nh - 1.0) / float(atlas_h))
        uv_rects[k] = (u0, v0, u_scale, v_scale)

    atlas_img = bpy.data.images.new(atlas_name, width=atlas_w, height=atlas_h, alpha=with_alpha)
    atlas_img.colorspace_settings.name = "sRGB"
    atlas_img.pixels.foreach_set(canvas.ravel())
    atlas_img.pack()
    return atlas_img, uv_rects
