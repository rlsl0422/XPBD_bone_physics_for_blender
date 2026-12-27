"""Detachable XPBD collider, joint-limit, and physics parameter optimizer subpackage."""

from __future__ import annotations

from . import geometry, profiles

__all__ = [
    "geometry",
    "profiles",
    "OptimizerConfig",
    "OptimizerReport",
    "is_xpbd_available",
    "optimize_armature_physics",
    "draw_ui",
    "register",
    "unregister",
]

try:
    from .blender_ops import draw_optimizer_ui as draw_ui
    from .blender_ops import register, unregister
    from .solver import (
        OptimizerConfig,
        OptimizerReport,
        is_xpbd_available,
        optimize_armature_physics,
    )
except ImportError:
    OptimizerConfig = None  # type: ignore[assignment,misc]
    OptimizerReport = None  # type: ignore[assignment,misc]
    is_xpbd_available = None  # type: ignore[assignment]
    optimize_armature_physics = None  # type: ignore[assignment]
    draw_ui = None  # type: ignore[assignment]
    register = None  # type: ignore[assignment]
    unregister = None  # type: ignore[assignment]
