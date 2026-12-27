"""Chain presets and smart-detected group profiles (ported from Godot XPBD reference)."""

from __future__ import annotations

from .math_utils import clamp


def _reset_curve(curve_pg, enabled: bool = False, p0: float = 1.0, p1: float = 1.0, p2: float = 1.0, p3: float = 1.0, t1: float = 0.33, t2: float = 0.67) -> None:
    if curve_pg is None:
        return
    curve_pg.enabled = bool(enabled)
    curve_pg.p0 = float(p0)
    curve_pg.p1 = float(p1)
    curve_pg.p2 = float(p2)
    curve_pg.p3 = float(p3)
    curve_pg.t1 = float(t1)
    curve_pg.t2 = float(t2)


def apply_chain_preset(ch, preset: str) -> None:
    """Apply one of the XPBD cloth/hair/accessory chain presets to a ChainConfig PropertyGroup."""
    ch.shape_orientation_mode = "BONE_LOCAL"
    ch.shape_rotation_offset_deg = (0.0, 0.0, 0.0)
    ch.aero_drag = 0.0
    ch.aero_lift = 0.0
    ch.bend_stiffness = 0.0
    ch.cloth_ring_bend_stiffness = 0.0
    ch.cloth_compress_softness = 0.5
    ch.wind_phase_spread = 0.0
    ch.hair_clump_cohesion = 0.0
    _reset_curve(ch.mass_curve, enabled=False)
    _reset_curve(ch.radius_curve, enabled=False)
    _reset_curve(ch.pose_stiffness_curve, enabled=False)

    if preset == "HAIR_SILKY":
        ch.root_mode = "KINEMATIC"
        ch.body_mode = "DYNAMIC"
        ch.writeback_mode = "ROTATION_ONLY"
        ch.shape_type = "CAPSULE"
        ch.mass = 0.22
        ch.radius = 0.028
        ch.pose_stiffness = 0.59
        ch.positional_compliance = 0.0
        ch.angular_compliance = 0.0
        ch.joint_damping = 6.0
        ch.linear_drag = 2.0
        ch.angular_drag = 4.8
        ch.gravity_scale = 1.0
        ch.wind_scale = 1.25
        ch.aero_drag = 0.9
        ch.aero_lift = 0.25
        ch.bend_stiffness = 0.14
        ch.wind_phase_spread = 2.6
        ch.hair_clump_cohesion = 0.12
        ch.enable_tether = True
        ch.tether_max_stretch = 1.04
        ch.tether_compliance = 0.0004
        ch.joint_type = "SWING_TWIST"
        ch.enable_swing_limit = True
        ch.swing_limit_deg_x = 55.0
        ch.swing_limit_deg_z = 55.0
        ch.enable_twist_limit = True
        ch.twist_min_deg = -15.0
        ch.twist_max_deg = 15.0
        ch.collision_layer = 4
        ch.collision_mask = 1 | 4 | 8 | 16
        ch.enable_self_collision = True
        ch.friction = 0.2
        ch.restitution = 0.0

    elif preset == "HAIR_WAVY":
        ch.root_mode = "KINEMATIC"
        ch.body_mode = "DRIVEN"
        ch.writeback_mode = "ROTATION_ONLY"
        ch.shape_type = "CAPSULE"
        ch.mass = 0.28
        ch.radius = 0.032
        ch.pose_stiffness = 0.83
        _reset_curve(ch.pose_stiffness_curve, enabled=True, p0=1.0, p1=0.87, p2=0.73, p3=0.58, t1=0.33, t2=0.67)
        ch.positional_compliance = 0.0
        ch.angular_compliance = 0.0
        ch.joint_damping = 5.2
        ch.linear_drag = 1.8
        ch.angular_drag = 4.2
        ch.gravity_scale = 0.85
        ch.wind_scale = 1.15
        ch.aero_drag = 1.1
        ch.aero_lift = 0.30
        ch.bend_stiffness = 0.26
        ch.wind_phase_spread = 3.1
        ch.hair_clump_cohesion = 0.28
        ch.enable_tether = True
        ch.tether_max_stretch = 1.05
        ch.tether_compliance = 0.0005
        ch.joint_type = "SWING_TWIST"
        ch.enable_swing_limit = True
        ch.swing_limit_deg_x = 48.0
        ch.swing_limit_deg_z = 48.0
        ch.enable_twist_limit = True
        ch.twist_min_deg = -15.0
        ch.twist_max_deg = 15.0
        ch.collision_layer = 4
        ch.collision_mask = 1 | 4 | 8 | 16
        ch.enable_self_collision = True
        ch.friction = 0.22
        ch.restitution = 0.0

    elif preset == "HAIR_ANIME":
        ch.root_mode = "KINEMATIC"
        ch.body_mode = "DRIVEN"
        ch.writeback_mode = "ROTATION_ONLY"
        ch.shape_type = "CAPSULE"
        ch.mass = 0.4
        ch.radius = 0.045
        ch.pose_stiffness = 0.94
        ch.positional_compliance = 0.0
        ch.angular_compliance = 0.0
        ch.joint_damping = 8.0
        ch.linear_drag = 2.8
        ch.angular_drag = 6.0
        ch.gravity_scale = 0.7
        ch.wind_scale = 0.8
        ch.aero_drag = 0.55
        ch.aero_lift = 0.12
        ch.bend_stiffness = 0.18
        ch.wind_phase_spread = 1.6
        ch.hair_clump_cohesion = 0.08
        ch.enable_tether = False
        ch.joint_type = "SWING_TWIST"
        ch.enable_swing_limit = True
        ch.swing_limit_deg_x = 40.0
        ch.swing_limit_deg_z = 40.0
        ch.enable_twist_limit = True
        ch.twist_min_deg = -10.0
        ch.twist_max_deg = 10.0
        ch.collision_layer = 4
        ch.collision_mask = 1 | 4 | 8 | 16
        ch.enable_self_collision = True
        ch.friction = 0.25
        ch.restitution = 0.0

    elif preset == "CLOTH_SILK":
        ch.root_mode = "KINEMATIC"
        ch.body_mode = "DYNAMIC"
        ch.writeback_mode = "ROTATION_ONLY"
        ch.shape_type = "ROUNDED_BOX"
        ch.shape_orientation_mode = "RADIAL"
        ch.mass = 0.20
        ch.radius = 0.016
        ch.box_size = (0.062, 0.042, 0.014)
        ch.corner_radius = 0.005
        ch.pose_stiffness = 0.45
        _reset_curve(ch.pose_stiffness_curve, enabled=True, p0=1.0, p1=0.85, p2=0.79, p3=0.77, t1=0.25, t2=0.65)
        ch.positional_compliance = 0.0
        ch.angular_compliance = 0.0
        ch.joint_damping = 3.5
        ch.linear_drag = 1.9
        ch.angular_drag = 3.8
        ch.gravity_scale = 0.65
        ch.wind_scale = 1.55
        ch.aero_drag = 3.4
        ch.aero_lift = 0.85
        ch.bend_stiffness = 0.06
        ch.cloth_ring_bend_stiffness = 0.08
        ch.cloth_compress_softness = 0.92
        ch.wind_phase_spread = 2.4
        ch.enable_tether = True
        ch.tether_max_stretch = 1.04
        ch.tether_compliance = 0.0004
        ch.joint_type = "SWING_TWIST"
        ch.enable_swing_limit = True
        ch.swing_limit_deg_x = 75.0
        ch.swing_limit_deg_z = 65.0
        ch.enable_twist_limit = True
        ch.twist_min_deg = -20.0
        ch.twist_max_deg = 20.0
        ch.collision_layer = 8
        ch.collision_mask = 21
        ch.enable_self_collision = True
        ch.friction = 0.18
        ch.restitution = 0.0

    elif preset == "CLOTH_PLEATED_SKIRT":
        ch.root_mode = "KINEMATIC"
        ch.body_mode = "DYNAMIC"
        ch.writeback_mode = "ROTATION_ONLY"
        ch.shape_type = "ROUNDED_BOX"
        ch.shape_orientation_mode = "RADIAL"
        ch.mass = 0.32
        ch.radius = 0.0368
        ch.box_size = (0.147, 0.044, 0.018)
        ch.corner_radius = 0.006
        _reset_curve(ch.radius_curve, enabled=True, p0=0.37, p1=0.63, p2=0.82, p3=1.0, t1=0.50, t2=0.75)
        ch.pose_stiffness = 0.83
        _reset_curve(ch.pose_stiffness_curve, enabled=True, p0=1.0, p1=0.75, p2=0.52, p3=0.47, t1=0.25, t2=0.65)
        ch.positional_compliance = 0.0
        ch.angular_compliance = 0.0
        ch.joint_damping = 4.6
        ch.linear_drag = 2.5
        ch.angular_drag = 4.5
        ch.gravity_scale = 0.60
        ch.wind_scale = 1.15
        ch.aero_drag = 2.1
        ch.aero_lift = 0.45
        ch.bend_stiffness = 0.22
        ch.cloth_ring_bend_stiffness = 0.38
        ch.cloth_compress_softness = 0.72
        ch.wind_phase_spread = 1.8
        ch.enable_tether = True
        ch.tether_max_stretch = 1.05
        ch.tether_compliance = 0.0005
        ch.joint_type = "SWING_TWIST"
        ch.enable_swing_limit = True
        ch.swing_limit_deg_x = 65.0
        ch.swing_limit_deg_z = 55.0
        ch.enable_twist_limit = True
        ch.twist_min_deg = -18.0
        ch.twist_max_deg = 18.0
        ch.collision_layer = 8
        ch.collision_mask = 21
        ch.enable_self_collision = True
        ch.friction = 0.28
        ch.restitution = 0.0

    elif preset == "CLOTH_COTTON":
        ch.root_mode = "KINEMATIC"
        ch.body_mode = "DYNAMIC"
        ch.writeback_mode = "ROTATION_ONLY"
        ch.shape_type = "ROUNDED_BOX"
        ch.shape_orientation_mode = "RADIAL"
        ch.mass = 0.36
        ch.radius = 0.018
        ch.box_size = (0.062, 0.042, 0.018)
        ch.corner_radius = 0.006
        ch.pose_stiffness = 0.67
        _reset_curve(ch.pose_stiffness_curve, enabled=True, p0=1.0, p1=0.75, p2=0.60, p3=0.55, t1=0.28, t2=0.68)
        ch.positional_compliance = 0.0
        ch.angular_compliance = 0.0
        ch.joint_damping = 4.8
        ch.linear_drag = 2.6
        ch.angular_drag = 4.8
        ch.gravity_scale = 0.85
        ch.wind_scale = 1.0
        ch.aero_drag = 1.7
        ch.aero_lift = 0.30
        ch.bend_stiffness = 0.28
        ch.cloth_ring_bend_stiffness = 0.26
        ch.cloth_compress_softness = 0.65
        ch.wind_phase_spread = 1.5
        ch.enable_tether = True
        ch.tether_max_stretch = 1.04
        ch.tether_compliance = 0.0004
        ch.joint_type = "SWING_TWIST"
        ch.enable_swing_limit = True
        ch.swing_limit_deg_x = 62.0
        ch.swing_limit_deg_z = 52.0
        ch.enable_twist_limit = True
        ch.twist_min_deg = -16.0
        ch.twist_max_deg = 16.0
        ch.collision_layer = 8
        ch.collision_mask = 21
        ch.enable_self_collision = True
        ch.friction = 0.35
        ch.restitution = 0.0

    elif preset == "CLOTH_HEAVY":
        ch.root_mode = "KINEMATIC"
        ch.body_mode = "DYNAMIC"
        ch.writeback_mode = "ROTATION_ONLY"
        ch.shape_type = "ROUNDED_BOX"
        ch.shape_orientation_mode = "RADIAL"
        ch.mass = 0.65
        ch.radius = 0.022
        ch.box_size = (0.068, 0.048, 0.024)
        ch.corner_radius = 0.008
        ch.pose_stiffness = 0.77
        _reset_curve(ch.pose_stiffness_curve, enabled=True, p0=1.0, p1=0.81, p2=0.64, p3=0.54, t1=0.30, t2=0.70)
        ch.positional_compliance = 0.0
        ch.angular_compliance = 0.0
        ch.joint_damping = 6.2
        ch.linear_drag = 3.2
        ch.angular_drag = 5.8
        ch.gravity_scale = 1.15
        ch.wind_scale = 0.55
        ch.aero_drag = 0.85
        ch.aero_lift = 0.12
        ch.bend_stiffness = 0.45
        ch.cloth_ring_bend_stiffness = 0.42
        ch.cloth_compress_softness = 0.38
        ch.wind_phase_spread = 0.9
        ch.enable_tether = True
        ch.tether_max_stretch = 1.03
        ch.tether_compliance = 0.0003
        ch.joint_type = "SWING_TWIST"
        ch.enable_swing_limit = True
        ch.swing_limit_deg_x = 50.0
        ch.swing_limit_deg_z = 45.0
        ch.enable_twist_limit = True
        ch.twist_min_deg = -12.0
        ch.twist_max_deg = 12.0
        ch.collision_layer = 8
        ch.collision_mask = 21
        ch.enable_self_collision = True
        ch.friction = 0.45
        ch.restitution = 0.0

    elif preset == "SKIRT_CLOTH":
        ch.root_mode = "KINEMATIC"
        ch.body_mode = "DYNAMIC"
        ch.writeback_mode = "ROTATION_ONLY"
        ch.shape_type = "ROUNDED_BOX"
        ch.shape_orientation_mode = "RADIAL"
        ch.mass = 0.35
        ch.radius = 0.04
        ch.box_size = (0.052, 0.030, 0.018)
        ch.corner_radius = 0.006
        ch.pose_stiffness = 0.55
        ch.positional_compliance = 0.0
        ch.angular_compliance = 0.0
        ch.joint_damping = 4.5
        ch.linear_drag = 2.6
        ch.angular_drag = 4.5
        ch.gravity_scale = 1.0
        ch.wind_scale = 1.4
        ch.aero_drag = 1.8
        ch.aero_lift = 0.40
        ch.bend_stiffness = 0.18
        ch.cloth_ring_bend_stiffness = 0.24
        ch.cloth_compress_softness = 0.50
        ch.wind_phase_spread = 1.8
        ch.enable_tether = True
        ch.tether_max_stretch = 1.04
        ch.tether_compliance = 0.0005
        ch.joint_type = "SWING_TWIST"
        ch.enable_swing_limit = True
        ch.swing_limit_deg_x = 65.0
        ch.swing_limit_deg_z = 65.0
        ch.enable_twist_limit = True
        ch.twist_min_deg = -15.0
        ch.twist_max_deg = 15.0
        ch.collision_layer = 8
        ch.collision_mask = 1 | 4 | 16
        ch.enable_self_collision = True
        ch.friction = 0.3
        ch.restitution = 0.0

    elif preset == "TAIL_TENTACLE":
        ch.root_mode = "KINEMATIC"
        ch.body_mode = "DRIVEN"
        ch.writeback_mode = "ROTATION_ONLY"
        ch.shape_type = "CAPSULE"
        ch.mass = 0.6
        ch.radius = 0.055
        ch.pose_stiffness = 0.86
        ch.angular_compliance = 0.0
        ch.joint_damping = 0.45
        ch.linear_drag = 0.9
        ch.angular_drag = 1.4
        ch.gravity_scale = 0.9
        ch.wind_scale = 0.6
        ch.enable_tether = False
        ch.joint_type = "SWING_TWIST"
        ch.enable_swing_limit = True
        ch.swing_limit_deg_x = 50.0
        ch.swing_limit_deg_z = 50.0
        ch.enable_twist_limit = True
        ch.twist_min_deg = -25.0
        ch.twist_max_deg = 25.0
        ch.collision_layer = 16
        ch.collision_mask = 1 | 4 | 8 | 16
        ch.enable_self_collision = True
        ch.friction = 0.4
        ch.restitution = 0.05

    elif preset == "RIGID_ACCESSORY":
        ch.root_mode = "KINEMATIC"
        ch.body_mode = "DYNAMIC"
        ch.writeback_mode = "ROTATION_ONLY"
        ch.shape_type = "BOX"
        ch.mass = 0.8
        ch.radius = 0.06
        ch.box_size = (0.12, 0.16, 0.06)
        ch.pose_stiffness = 0.43
        ch.positional_compliance = 0.0
        ch.angular_compliance = 0.0
        ch.joint_damping = 0.3
        ch.linear_drag = 0.4
        ch.angular_drag = 0.8
        ch.gravity_scale = 1.2
        ch.wind_scale = 0.25
        ch.enable_tether = False
        ch.joint_type = "SWING_TWIST"
        ch.enable_swing_limit = True
        ch.swing_limit_deg_x = 35.0
        ch.swing_limit_deg_z = 25.0
        ch.enable_twist_limit = True
        ch.twist_min_deg = -15.0
        ch.twist_max_deg = 15.0
        ch.collision_layer = 16
        ch.collision_mask = 1 | 4 | 8 | 16
        ch.enable_self_collision = True
        ch.friction = 0.5
        ch.restitution = 0.1

    elif preset == "ACTIVE_RAGDOLL_LIMB":
        ch.root_mode = "DRIVEN"
        ch.body_mode = "DRIVEN"
        ch.writeback_mode = "FULL_TRANSFORM"
        ch.shape_type = "CAPSULE"
        ch.mass = 3.5
        ch.radius = 0.075
        ch.pose_stiffness = 0.96
        ch.positional_compliance = 0.0
        ch.angular_compliance = 0.0
        ch.joint_damping = 1.2
        ch.linear_drag = 0.2
        ch.angular_drag = 0.5
        ch.gravity_scale = 1.0
        ch.wind_scale = 0.0
        ch.enable_tether = False
        ch.joint_type = "SWING_TWIST"
        ch.enable_swing_limit = True
        ch.swing_limit_deg_x = 75.0
        ch.swing_limit_deg_z = 60.0
        ch.enable_twist_limit = True
        ch.twist_min_deg = -35.0
        ch.twist_max_deg = 35.0
        ch.collision_layer = 1
        ch.collision_mask = 1 | 4 | 8 | 16
        ch.enable_self_collision = True
        ch.friction = 0.7
        ch.restitution = 0.05


def apply_smart_group_tuning(ch, group_name: str, preset: str, avg_seg_len: float) -> None:
    """Apply preset + validated Miku-tuned curves, shapes, and semantic collision layers."""
    apply_chain_preset(ch, preset)
    ch.end_bone_length = 0.0  # Auto-inherit parent segment length

    if group_name == "Twintails":
        ch.enable_self_collision = True
        ch.collision_layer = 4
        ch.collision_mask = 29
        ch.mass = 0.18
        ch.radius = clamp(avg_seg_len * 0.52, 0.022, 0.032)
        _reset_curve(ch.radius_curve, enabled=True, p0=1.0, p1=0.85, p2=0.70, p3=0.55, t1=0.33, t2=0.67)
        ch.pose_stiffness = 0.50
        _reset_curve(ch.pose_stiffness_curve, enabled=True, p0=1.0, p1=0.83, p2=0.77, p3=0.72, t1=0.40, t2=0.70)
        ch.linear_drag = 2.4
        ch.angular_drag = 5.5
        ch.joint_damping = 6.5
        ch.swing_limit_deg_x = 55.0
        ch.swing_limit_deg_z = 55.0
        ch.wind_scale = 1.0
        ch.aero_drag = 0.9
        ch.aero_lift = 0.22
        ch.bend_stiffness = 0.12
        ch.wind_phase_spread = 2.8
        ch.hair_clump_cohesion = 0.0
        ch.enable_tether = True
        ch.tether_max_stretch = 1.03
        ch.tether_compliance = 0.0002

    elif group_name == "HairRibbons":
        ch.enable_self_collision = True
        ch.collision_layer = 4
        ch.collision_mask = 29
        ch.mass = 0.14
        ch.radius = clamp(avg_seg_len * 0.34, 0.012, 0.018)
        _reset_curve(ch.radius_curve, enabled=True, p0=1.0, p1=0.85, p2=0.70, p3=0.55, t1=0.33, t2=0.67)
        ch.pose_stiffness = 0.47
        _reset_curve(ch.pose_stiffness_curve, enabled=True, p0=1.0, p1=0.85, p2=0.81, p3=0.77, t1=0.40, t2=0.70)
        ch.linear_drag = 2.6
        ch.angular_drag = 5.5
        ch.joint_damping = 6.5
        ch.swing_limit_deg_x = 55.0
        ch.swing_limit_deg_z = 55.0
        ch.wind_scale = 1.1
        ch.aero_drag = 1.1
        ch.aero_lift = 0.30
        ch.bend_stiffness = 0.10
        ch.wind_phase_spread = 2.4
        ch.enable_tether = True
        ch.tether_max_stretch = 1.03
        ch.tether_compliance = 0.0002

    elif group_name in ("Bangs", "SideHair", "BackHair", "Hair"):
        ch.enable_self_collision = True
        ch.collision_layer = 4
        ch.collision_mask = 29
        ch.radius = clamp(avg_seg_len * 0.42, 0.012, 0.026)
        ch.pose_stiffness = 0.67 if group_name == "Hair" else 0.90
        if group_name == "Hair":
            _reset_curve(ch.pose_stiffness_curve, enabled=True, p0=1.0, p1=0.91, p2=0.80, p3=0.69, t1=0.33, t2=0.67)
        else:
            _reset_curve(ch.pose_stiffness_curve, enabled=True, p0=1.0, p1=0.93, p2=0.82, p3=0.68, t1=0.33, t2=0.67)
        ch.linear_drag = 3.2
        ch.angular_drag = 6.0
        ch.joint_damping = 8.0
        ch.swing_limit_deg_x = 26.0
        ch.swing_limit_deg_z = 26.0
        ch.wind_scale = 0.55
        ch.aero_drag = 0.65
        ch.aero_lift = 0.15
        ch.bend_stiffness = 0.14
        ch.wind_phase_spread = 2.0
        ch.enable_tether = True
        ch.tether_max_stretch = 1.03

    elif group_name == "Tie":
        ch.enable_self_collision = True
        ch.collision_layer = 16
        ch.collision_mask = 31
        ch.shape_type = "ROUNDED_BOX"
        ch.shape_orientation_mode = "ALIGN_Y"
        ch.box_size = (0.052, clamp(avg_seg_len * 1.10, 0.026, 0.045), 0.015)
        ch.corner_radius = 0.005
        ch.radius = clamp(avg_seg_len * 0.45, 0.012, 0.020)
        ch.pose_stiffness = 0.38
        _reset_curve(ch.pose_stiffness_curve, enabled=True, p0=1.0, p1=0.94, p2=0.93, p3=0.92, t1=0.35, t2=0.68)
        ch.linear_drag = 3.8
        ch.angular_drag = 5.5
        ch.joint_damping = 6.0
        ch.swing_limit_deg_x = 85.0
        ch.swing_limit_deg_z = 45.0
        ch.wind_scale = 0.85
        ch.aero_drag = 1.4
        ch.aero_lift = 0.25
        ch.bend_stiffness = 0.10
        ch.enable_tether = True
        ch.tether_max_stretch = 1.03

    elif group_name == "Skirt":
        ch.enable_self_collision = True
        ch.collision_layer = 8
        ch.collision_mask = 21
        ch.shape_type = "ROUNDED_BOX"
        ch.shape_orientation_mode = "RADIAL"
        ch.box_size = (0.147, clamp(avg_seg_len * 1.55, 0.036, 0.052), 0.018)
        ch.corner_radius = 0.006
        ch.radius = clamp(avg_seg_len * 0.55, 0.013, 0.018) * 2.30
        _reset_curve(ch.radius_curve, enabled=True, p0=0.37, p1=0.63, p2=0.82, p3=1.0, t1=0.50, t2=0.75)
        ch.gravity_scale = 0.55
        ch.pose_stiffness = 0.86
        _reset_curve(ch.pose_stiffness_curve, enabled=True, p0=0.93, p1=0.74, p2=0.50, p3=0.45, t1=0.18, t2=0.62)
        ch.linear_drag = 2.8
        ch.angular_drag = 4.8
        ch.joint_damping = 5.0
        ch.swing_limit_deg_x = 65.0
        ch.swing_limit_deg_z = 55.0
        ch.twist_min_deg = -20.0
        ch.twist_max_deg = 20.0
        ch.wind_scale = 1.1
        ch.aero_drag = 1.8
        ch.aero_lift = 0.40
        ch.bend_stiffness = 0.18
        ch.cloth_ring_bend_stiffness = 0.24
        ch.cloth_compress_softness = 0.50
        ch.wind_phase_spread = 1.8
        ch.enable_tether = True
        ch.tether_max_stretch = 1.05

    else:
        ch.enable_self_collision = True
        ch.collision_layer = 16
        ch.collision_mask = 29
        ch.radius = clamp(avg_seg_len * 0.45, 0.014, 0.035)
