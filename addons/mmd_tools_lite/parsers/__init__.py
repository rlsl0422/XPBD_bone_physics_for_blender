"""Pure-Python read-only PMX/PMD parser package (no bpy dependency)."""

from __future__ import annotations

import os

from . import pmd, pmd_to_pmx, pmx


def load_model(filepath: str) -> pmx.Model:
    """Load a .pmx or .pmd file into a unified pmx.Model object."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".pmx":
        return pmx.load(filepath)
    if ext == ".pmd":
        return pmd_to_pmx.import_pmd_to_pmx(filepath)
    raise ValueError(f"Unsupported MMD model format: {ext!r} (expected .pmx or .pmd)")


__all__ = ["load_model", "pmx", "pmd", "pmd_to_pmx"]
