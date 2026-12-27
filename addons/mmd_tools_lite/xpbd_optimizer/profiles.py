"""Pure-Python physics parameter profiles for detachable XPBD optimizer.

Designed to keep Hair and Skirt at minimal, natural stiffness and give Chest
calibrated soft-elastic parameters without relying on mmd_tools_lite metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .geometry import clamp


@dataclass(frozen=True)
class CurveSpec:
    enabled: bool
    p0: float = 1.0
    p1: float = 1.0
    p2: float = 1.0
    p3: float = 1.0
    t1: float = 0.33
    t2: float = 0.67


@dataclass(frozen=True)
class ChainPhysicsProfile:
    category: str
    body_mode: str
    mass: float
    pose_stiffness: float
    stiff_curve: CurveSpec
    linear_drag: float
    angular_drag: float
    joint_damping: float
    gravity_scale: float
    wind_scale: float
    aero_drag: float
    aero_lift: float
    bend_stiffness: float
    cloth_ring_bend_stiffness: float
    cloth_compress_softness: float
    enable_tether: bool
    tether_max_stretch: float
    friction: float
    restitution: float
    enable_self_collision: bool
    radius_bounds: tuple[float, float]
    radius_curve: CurveSpec = CurveSpec(enabled=False)
    shape_type_prefer: Optional[str] = None
    orient_prefer: Optional[str] = None
    panel_thick_bounds: tuple[float, float] = (0.006, 0.014)
    panel_width_bounds: tuple[float, float] = (0.018, 0.100)


def classify_group_category(group_name: str, root_bone: str = "") -> str:
    """Classify any chain group/bone name into a semantic physics category."""
    comb = f"{group_name or ''} {root_bone or ''}".lower()
    if any(k in comb for k in ("twintail", "twin", "pigtail", "ponytail", "braid", "ツイン", "おさげ", "ポニー")):
        return "TWINTAILS"
    if any(k in comb for k in ("bang", "fronthair", "ahoge", "前髪", "アホ毛")):
        return "BANGS"
    if any(k in comb for k in ("sidehair", "sideburn", "横髪", "もみあげ")):
        return "SIDE_HAIR"
    if any(k in comb for k in ("backhair", "rearhair", "後髪", "襟足")):
        return "BACK_HAIR"
    if any(k in comb for k in ("hair", "髪", "ヘア")):
        return "HAIR"
    if any(k in comb for k in ("skirt", "dress", "frill", "apron", "スカート", "フリル", "エプロン")):
        return "SKIRT"
    if any(k in comb for k in ("cape", "coat", "scarf", "cloak", "muffler", "マント", "コート", "スカーフ")):
        return "CAPE"
    if any(k in comb for k in ("sleeve", "袖")):
        return "SLEEVE"
    if any(k in comb for k in ("chest", "breast", "bust", "oppai", "胸", "乳")):
        return "CHEST"
    if any(k in comb for k in ("tie", "necktie", "ネクタイ")):
        return "TIE"
    if any(k in comb for k in ("ribbon", "bow", "リボン")):
        return "RIBBON"
    if any(k in comb for k in ("tail", "尻尾")):
        return "TAIL"
    if any(k in comb for k in ("ear", "耳")):
        return "EARS"
    if any(k in comb for k in ("wing", "羽", "翼")):
        return "WINGS"
    return "MISC"


def get_profile(category: str, chain_len: int = 3, avg_seg_len: float = 0.05) -> ChainPhysicsProfile:
    """Return a clean, minimal-stiffness ChainPhysicsProfile tailored to the category."""
    cat = (category or "MISC").upper()
    _ = chain_len  # reserved for future length-adaptive tuning
    seg_scale = clamp(avg_seg_len / 0.05, 0.70, 1.35) if avg_seg_len > 1e-4 else 1.0

    if cat == "TWINTAILS":
        return ChainPhysicsProfile(
            category="TWINTAILS",
            body_mode="DYNAMIC",
            mass=0.18,
            pose_stiffness=0.04,
            stiff_curve=CurveSpec(True, 1.0, 0.42, 0.16, 0.05),
            linear_drag=1.8,
            angular_drag=3.6,
            joint_damping=4.2,
            gravity_scale=0.95,
            wind_scale=1.15,
            aero_drag=0.85,
            aero_lift=0.20,
            bend_stiffness=0.06,
            cloth_ring_bend_stiffness=0.0,
            cloth_compress_softness=0.5,
            enable_tether=True,
            tether_max_stretch=1.04,
            friction=0.20,
            restitution=0.0,
            enable_self_collision=True,
            radius_bounds=(0.008, 0.030),
        )

    if cat == "HAIR":
        return ChainPhysicsProfile(
            category="HAIR",
            body_mode="DYNAMIC",
            mass=0.18,
            pose_stiffness=0.05,
            stiff_curve=CurveSpec(True, 1.0, 0.45, 0.18, 0.06),
            linear_drag=1.9,
            angular_drag=3.8,
            joint_damping=4.5,
            gravity_scale=0.95,
            wind_scale=1.05,
            aero_drag=0.75,
            aero_lift=0.18,
            bend_stiffness=0.06,
            cloth_ring_bend_stiffness=0.0,
            cloth_compress_softness=0.5,
            enable_tether=True,
            tether_max_stretch=1.04,
            friction=0.20,
            restitution=0.0,
            enable_self_collision=True,
            radius_bounds=(0.007, 0.028),
        )

    if cat in ("BANGS", "SIDE_HAIR", "BACK_HAIR"):
        stiff = 0.07 if cat == "BACK_HAIR" else 0.10
        return ChainPhysicsProfile(
            category=cat,
            body_mode="DYNAMIC",
            mass=0.14,
            pose_stiffness=stiff,
            stiff_curve=CurveSpec(True, 1.0, 0.50, 0.22, 0.08),
            linear_drag=2.1,
            angular_drag=4.0,
            joint_damping=4.8,
            gravity_scale=0.85,
            wind_scale=0.75,
            aero_drag=0.55,
            aero_lift=0.12,
            bend_stiffness=0.07,
            cloth_ring_bend_stiffness=0.0,
            cloth_compress_softness=0.5,
            enable_tether=True,
            tether_max_stretch=1.04,
            friction=0.20,
            restitution=0.0,
            enable_self_collision=True,
            radius_bounds=(0.006, 0.018),
        )

    if cat in ("SKIRT", "CAPE", "SLEEVE"):
        return ChainPhysicsProfile(
            category=cat,
            body_mode="DYNAMIC",
            mass=0.24,
            pose_stiffness=0.05,
            stiff_curve=CurveSpec(True, 1.0, 0.28, 0.08, 0.02),
            linear_drag=2.0,
            angular_drag=3.6,
            joint_damping=4.2,
            gravity_scale=0.85,
            wind_scale=1.10,
            aero_drag=1.60,
            aero_lift=0.30,
            bend_stiffness=0.08,
            cloth_ring_bend_stiffness=0.12,
            cloth_compress_softness=0.72,
            enable_tether=True,
            tether_max_stretch=1.04,
            friction=0.22,
            restitution=0.0,
            enable_self_collision=True,
            radius_bounds=(0.008, 0.020),
            shape_type_prefer="ROUNDED_BOX",
            orient_prefer="RADIAL" if cat == "SKIRT" else None,
            panel_thick_bounds=(0.006, 0.014),
            panel_width_bounds=(0.018, 0.100),
        )

    if cat == "CHEST":
        return ChainPhysicsProfile(
            category="CHEST",
            body_mode="DRIVEN",
            mass=0.22,
            pose_stiffness=0.32,
            stiff_curve=CurveSpec(False),
            linear_drag=1.8,
            angular_drag=3.0,
            joint_damping=3.8,
            gravity_scale=0.30,
            wind_scale=0.05,
            aero_drag=0.0,
            aero_lift=0.0,
            bend_stiffness=0.0,
            cloth_ring_bend_stiffness=0.0,
            cloth_compress_softness=0.5,
            enable_tether=False,
            tether_max_stretch=1.04,
            friction=0.20,
            restitution=0.0,
            enable_self_collision=False,
            radius_bounds=(0.016, 0.034),
            shape_type_prefer="SPHERE",
        )

    if cat in ("TIE", "RIBBON"):
        return ChainPhysicsProfile(
            category=cat,
            body_mode="DYNAMIC",
            mass=0.14,
            pose_stiffness=0.04 if cat == "TIE" else 0.06,
            stiff_curve=CurveSpec(True, 1.0, 0.35, 0.14, 0.04),
            linear_drag=2.2,
            angular_drag=4.0,
            joint_damping=4.6,
            gravity_scale=0.92,
            wind_scale=0.90,
            aero_drag=1.00,
            aero_lift=0.20,
            bend_stiffness=0.06,
            cloth_ring_bend_stiffness=0.0,
            cloth_compress_softness=0.55,
            enable_tether=True,
            tether_max_stretch=1.04,
            friction=0.20,
            restitution=0.0,
            enable_self_collision=True,
            radius_bounds=(0.005, 0.016),
        )

    if cat == "TAIL":
        return ChainPhysicsProfile(
            category="TAIL",
            body_mode="DRIVEN",
            mass=0.30,
            pose_stiffness=0.14,
            stiff_curve=CurveSpec(True, 1.0, 0.60, 0.30, 0.12),
            linear_drag=1.6,
            angular_drag=3.0,
            joint_damping=3.5,
            gravity_scale=0.80,
            wind_scale=0.60,
            aero_drag=0.30,
            aero_lift=0.05,
            bend_stiffness=0.10,
            cloth_ring_bend_stiffness=0.0,
            cloth_compress_softness=0.5,
            enable_tether=True,
            tether_max_stretch=1.05,
            friction=0.25,
            restitution=0.0,
            enable_self_collision=True,
            radius_bounds=(0.012, 0.038),
        )

    if cat in ("EARS", "WINGS"):
        return ChainPhysicsProfile(
            category=cat,
            body_mode="DRIVEN",
            mass=0.18,
            pose_stiffness=0.20,
            stiff_curve=CurveSpec(True, 1.0, 0.65, 0.35, 0.15),
            linear_drag=2.0,
            angular_drag=3.8,
            joint_damping=4.2,
            gravity_scale=0.60,
            wind_scale=0.50,
            aero_drag=0.25,
            aero_lift=0.05,
            bend_stiffness=0.08,
            cloth_ring_bend_stiffness=0.0,
            cloth_compress_softness=0.5,
            enable_tether=False,
            tether_max_stretch=1.04,
            friction=0.20,
            restitution=0.0,
            enable_self_collision=True,
            radius_bounds=(0.008, 0.028),
        )

    _ = seg_scale
    return ChainPhysicsProfile(
        category="MISC",
        body_mode="DYNAMIC",
        mass=0.18,
        pose_stiffness=0.06,
        stiff_curve=CurveSpec(True, 1.0, 0.45, 0.18, 0.06),
        linear_drag=2.0,
        angular_drag=3.8,
        joint_damping=4.4,
        gravity_scale=0.90,
        wind_scale=0.80,
        aero_drag=0.45,
        aero_lift=0.10,
        bend_stiffness=0.06,
        cloth_ring_bend_stiffness=0.0,
        cloth_compress_softness=0.5,
        enable_tether=True,
        tether_max_stretch=1.04,
        friction=0.22,
        restitution=0.0,
        enable_self_collision=True,
        radius_bounds=(0.006, 0.026),
    )


def mirror_lr_name(name: str) -> Optional[str]:
    """Return mirrored .L <-> .R (or _L <-> _R) name, or None if not bilateral."""
    if not name:
        return None
    if name.endswith(".L"):
        return name[:-2] + ".R"
    if name.endswith(".R"):
        return name[:-2] + ".L"
    if name.endswith("_L"):
        return name[:-2] + "_R"
    if name.endswith("_R"):
        return name[:-2] + "_L"
    return None
