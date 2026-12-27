"""NumPy-based texture alpha channel analyzer for strict Opaque / Cutout / Translucent classification."""

from __future__ import annotations

import bpy
import numpy as np

_ALPHA_CACHE: dict[tuple[str, int, int], dict[str, float]] = {}


def clear_cache() -> None:
    _ALPHA_CACHE.clear()


def analyze_image_alpha(image: bpy.types.Image | None) -> dict[str, float]:
    """Return alpha distribution stats for a Blender Image using NumPy."""
    if image is None:
        return {"min_alpha": 1.0, "frac_transparent": 0.0, "frac_semi": 0.0}

    w, h = int(image.size[0]), int(image.size[1])
    if w <= 0 or h <= 0:
        return {"min_alpha": 1.0, "frac_transparent": 0.0, "frac_semi": 0.0}

    key = (image.filepath or image.name, w, h)
    cached = _ALPHA_CACHE.get(key)
    if cached is not None:
        return cached

    channels = int(image.channels) if getattr(image, "channels", 4) else 4
    if channels < 4:
        res = {"min_alpha": 1.0, "frac_transparent": 0.0, "frac_semi": 0.0}
        _ALPHA_CACHE[key] = res
        return res

    total = w * h * 4
    buf = np.empty(total, dtype=np.float32)
    try:
        image.pixels.foreach_get(buf)
    except Exception:
        res = {"min_alpha": 1.0, "frac_transparent": 0.0, "frac_semi": 0.0}
        _ALPHA_CACHE[key] = res
        return res

    alpha = buf[3::4]
    n = float(alpha.size)
    min_a = float(np.min(alpha)) if n > 0 else 1.0
    if min_a >= 0.98:
        res = {"min_alpha": min_a, "frac_transparent": 0.0, "frac_semi": 0.0}
    else:
        frac_trans = float(np.count_nonzero(alpha < 0.05)) / n
        frac_semi = float(np.count_nonzero((alpha >= 0.05) & (alpha <= 0.95))) / n
        res = {
            "min_alpha": min_a,
            "frac_transparent": frac_trans,
            "frac_semi": frac_semi,
        }

    _ALPHA_CACHE[key] = res
    return res


def classify_alpha(image: bpy.types.Image | None, mat_alpha: float) -> str:
    """Classify a material into 'OPAQUE', 'CUTOUT', or 'TRANSLUCENT'."""
    if float(mat_alpha) < 0.995:
        return "TRANSLUCENT"
    if image is None:
        return "OPAQUE"
    stats = analyze_image_alpha(image)
    if stats["min_alpha"] >= 0.98:
        return "OPAQUE"
    if stats["frac_semi"] < 0.02:
        return "CUTOUT"
    return "TRANSLUCENT"
