"""Cloth material & silhouette presets for Topology-Adaptive XPBD Cloth."""

from __future__ import annotations

from typing import List, Tuple


CLOTH_PRESET_ITEMS: List[Tuple[str, str, str]] = [
    ("PLEATED_SKIRT", "Pleated Skirt", "Crisp folded knife/box pleats with supple woven flat panels"),
    ("RUFFLED_SKIRT", "Ruffled / Tiered Skirt", "Airy flared or multi-tier ruffled skirt with independent tier drape"),
    ("SILK_DRESS", "Silk / Chiffon Dress", "Lightweight flowing silk with fluid creases and gentle air cushion"),
    ("HEAVY_CAPE", "Heavy Cape / Cloak", "Broad draped cloak pinned at shoulders with natural pendulum weight"),
    ("FOLDED_COAT", "Folded Coat / Jacket", "Tailored coat tails/lapels keeping folded seams crisp while flowing"),
    ("SOFT_CLOTH", "Cotton / Linen Cloth", "Balanced everyday woven fabric with natural crease & drape"),
]


def apply_cloth_preset(cloth_cfg, preset_id: str) -> None:
    """Apply a curated real-cloth preset to an XPBDBONE_PG_ClothMeshConfig."""
    if cloth_cfg is None:
        return
    cloth_cfg.preset = preset_id

    if preset_id == "PLEATED_SKIRT":
        cloth_cfg.stretch_stiffness = 0.99
        cloth_cfg.bend_stiffness = 0.12      # flat panel bend (supple cloth drape)
        cloth_cfg.pleat_retention = 0.82     # crease fold hinge stiffness
        cloth_cfg.crease_angle_deg = 28.0
        if hasattr(cloth_cfg, "crease_detect_scale"):
            cloth_cfg.crease_detect_scale = 1.25
        if hasattr(cloth_cfg, "crease_min_chain_edges"):
            cloth_cfg.crease_min_chain_edges = 3
        cloth_cfg.shape_retention = 0.04     # minimal phantom spring so it behaves like real fabric
        cloth_cfg.backstop_distance = 0.55
        cloth_cfg.backstop_inward_ratio = 0.25
        cloth_cfg.tether_max_stretch = 1.06
        cloth_cfg.damping = 0.70
        cloth_cfg.aero_drag = 1.6
        cloth_cfg.aero_lift = 0.35
        cloth_cfg.gravity_scale = 1.0
        cloth_cfg.wind_scale = 1.0
        cloth_cfg.solver_iterations = 2
        cloth_cfg.cloth_substeps = 6
        cloth_cfg.collision_thickness = 0.010
        cloth_cfg.friction = 0.35
        cloth_cfg.enable_self_collision = True
        cloth_cfg.self_collision_radius = 0.010

    elif preset_id == "RUFFLED_SKIRT":
        cloth_cfg.stretch_stiffness = 0.99
        cloth_cfg.bend_stiffness = 0.07
        cloth_cfg.pleat_retention = 0.55
        cloth_cfg.crease_angle_deg = 42.0
        if hasattr(cloth_cfg, "crease_detect_scale"):
            cloth_cfg.crease_detect_scale = 1.25
        if hasattr(cloth_cfg, "crease_min_chain_edges"):
            cloth_cfg.crease_min_chain_edges = 4
        cloth_cfg.shape_retention = 0.02
        cloth_cfg.backstop_distance = 0.55
        cloth_cfg.backstop_inward_ratio = 0.28
        cloth_cfg.tether_max_stretch = 1.06
        cloth_cfg.damping = 0.65
        cloth_cfg.aero_drag = 2.0
        cloth_cfg.aero_lift = 0.55
        cloth_cfg.gravity_scale = 0.95
        cloth_cfg.wind_scale = 1.15
        cloth_cfg.solver_iterations = 2
        cloth_cfg.cloth_substeps = 6
        cloth_cfg.collision_thickness = 0.010
        cloth_cfg.friction = 0.28
        cloth_cfg.enable_self_collision = True
        cloth_cfg.self_collision_radius = 0.010

    elif preset_id == "SILK_DRESS":
        cloth_cfg.stretch_stiffness = 0.98
        cloth_cfg.bend_stiffness = 0.03
        cloth_cfg.pleat_retention = 0.15
        cloth_cfg.crease_angle_deg = 30.0
        if hasattr(cloth_cfg, "crease_detect_scale"):
            cloth_cfg.crease_detect_scale = 1.25
        if hasattr(cloth_cfg, "crease_min_chain_edges"):
            cloth_cfg.crease_min_chain_edges = 3
        cloth_cfg.shape_retention = 0.0
        cloth_cfg.backstop_distance = 0.65
        cloth_cfg.backstop_inward_ratio = 0.40
        cloth_cfg.tether_max_stretch = 1.05
        cloth_cfg.damping = 0.55
        cloth_cfg.aero_drag = 2.8
        cloth_cfg.aero_lift = 0.75
        cloth_cfg.gravity_scale = 0.85
        cloth_cfg.wind_scale = 1.35
        cloth_cfg.solver_iterations = 2
        cloth_cfg.cloth_substeps = 6
        cloth_cfg.collision_thickness = 0.008
        cloth_cfg.friction = 0.20
        cloth_cfg.enable_self_collision = True
        cloth_cfg.self_collision_radius = 0.010

    elif preset_id == "HEAVY_CAPE":
        cloth_cfg.stretch_stiffness = 0.995
        cloth_cfg.bend_stiffness = 0.18
        cloth_cfg.pleat_retention = 0.45
        cloth_cfg.crease_angle_deg = 30.0
        if hasattr(cloth_cfg, "crease_detect_scale"):
            cloth_cfg.crease_detect_scale = 1.25
        if hasattr(cloth_cfg, "crease_min_chain_edges"):
            cloth_cfg.crease_min_chain_edges = 3
        cloth_cfg.shape_retention = 0.03
        cloth_cfg.backstop_distance = 0.75
        cloth_cfg.backstop_inward_ratio = 0.25
        cloth_cfg.tether_max_stretch = 1.04
        cloth_cfg.damping = 0.75
        cloth_cfg.aero_drag = 1.8
        cloth_cfg.aero_lift = 0.40
        cloth_cfg.gravity_scale = 1.1
        cloth_cfg.wind_scale = 1.1
        cloth_cfg.solver_iterations = 2
        cloth_cfg.cloth_substeps = 6
        cloth_cfg.collision_thickness = 0.010
        cloth_cfg.friction = 0.40
        cloth_cfg.enable_self_collision = True
        cloth_cfg.self_collision_radius = 0.012

    elif preset_id == "FOLDED_COAT":
        cloth_cfg.stretch_stiffness = 0.995
        cloth_cfg.bend_stiffness = 0.30
        cloth_cfg.pleat_retention = 0.85
        cloth_cfg.crease_angle_deg = 26.0
        if hasattr(cloth_cfg, "crease_detect_scale"):
            cloth_cfg.crease_detect_scale = 1.25
        if hasattr(cloth_cfg, "crease_min_chain_edges"):
            cloth_cfg.crease_min_chain_edges = 3
        cloth_cfg.shape_retention = 0.08
        cloth_cfg.backstop_distance = 0.45
        cloth_cfg.backstop_inward_ratio = 0.22
        cloth_cfg.tether_max_stretch = 1.04
        cloth_cfg.damping = 0.90
        cloth_cfg.aero_drag = 1.1
        cloth_cfg.aero_lift = 0.18
        cloth_cfg.gravity_scale = 1.05
        cloth_cfg.wind_scale = 0.80
        cloth_cfg.solver_iterations = 2
        cloth_cfg.cloth_substeps = 6
        cloth_cfg.collision_thickness = 0.010
        cloth_cfg.friction = 0.45
        cloth_cfg.enable_self_collision = True
        cloth_cfg.self_collision_radius = 0.012

    else:  # SOFT_CLOTH
        cloth_cfg.stretch_stiffness = 0.99
        cloth_cfg.bend_stiffness = 0.10
        cloth_cfg.pleat_retention = 0.35
        cloth_cfg.crease_angle_deg = 30.0
        if hasattr(cloth_cfg, "crease_detect_scale"):
            cloth_cfg.crease_detect_scale = 1.25
        if hasattr(cloth_cfg, "crease_min_chain_edges"):
            cloth_cfg.crease_min_chain_edges = 3
        cloth_cfg.shape_retention = 0.03
        cloth_cfg.backstop_distance = 0.55
        cloth_cfg.backstop_inward_ratio = 0.30
        cloth_cfg.tether_max_stretch = 1.05
        cloth_cfg.damping = 0.70
        cloth_cfg.aero_drag = 1.6
        cloth_cfg.aero_lift = 0.32
        cloth_cfg.gravity_scale = 1.0
        cloth_cfg.wind_scale = 1.0
        cloth_cfg.solver_iterations = 2
        cloth_cfg.cloth_substeps = 6
        cloth_cfg.collision_thickness = 0.009
        cloth_cfg.friction = 0.35
        cloth_cfg.enable_self_collision = True
        cloth_cfg.self_collision_radius = 0.010
