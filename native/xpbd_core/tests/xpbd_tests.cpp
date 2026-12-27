#include "xpbd_cpu_detect.h"
#include "xpbd_cloth_remesh.h"
#include "xpbd_cloth_solver.h"
#include "xpbd_global_world.h"
#include "xpbd_solver.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace xpbd;

namespace {

int g_failures = 0;

#define XPBD_CHECK(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::printf("[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);          \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

inline bool is_finite_vec3(const Vec3 &v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline bool is_finite_quat(const Quat &q) {
    return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w);
}

inline float quat_angle_diff(const Quat &a, const Quat &b) {
    float d = std::abs(quat_dot(quat_normalize(a), quat_normalize(b)));
    d = std::min(1.0f, std::max(0.0f, d));
    return 2.0f * std::acos(d);
}

void setup_rich_scene(XPBDSolver &solver, SimdBackend backend) {
    solver.clear();
    SimSettings cfg;
    cfg.backend = backend;
    cfg.substeps = 6;
    cfg.solver_iterations = 1;
    cfg.gravity = {0.0f, -9.8f, 0.0f};
    cfg.wind_direction = {1.0f, 0.1f, 0.3f};
    cfg.wind_strength = 4.5f;
    cfg.wind_turbulence = 0.6f;
    cfg.enable_self_collision = false;
    solver.set_settings(cfg);

    // 2 parallel 5-bone chains (root + 4 dynamic each = 10 bodies) + 1 hinge limb (2 bodies) + 1 driven body = 13 bodies (tests partial AVX2/SSE tails!)
    const int32_t total = 13;
    solver.allocate_bodies(total);

    for (int c = 0; c < 2; ++c) {
        const float x_off = c == 0 ? -0.15f : 0.15f;
        const int base = c * 5;

        RigidBodyDesc root;
        root.mode = BodyMode::KINEMATIC;
        root.pos = {x_off, 1.5f, 0.0f};
        root.radius = 0.05f;
        root.half_length = 0.1f;
        solver.set_body(base, root);

        for (int b = 1; b < 5; ++b) {
            RigidBodyDesc dyn;
            dyn.mode = BodyMode::DYNAMIC;
            dyn.pos = {x_off, 1.5f - b * 0.2f, 0.0f};
            dyn.mass = 0.5f;
            dyn.radius = 0.04f;
            dyn.half_length = 0.1f;
            dyn.linear_drag = 0.3f;
            dyn.angular_drag = 0.5f;
            solver.set_body(base + b, dyn);

            PositionalJointDesc pj;
            pj.body_a = base + b - 1;
            pj.body_b = base + b;
            pj.local_anchor_a = {0.0f, -0.1f, 0.0f};
            pj.local_anchor_b = {0.0f, 0.1f, 0.0f};
            pj.compliance = 0.0f;
            pj.damping = 0.5f;
            solver.add_positional_joint(pj);

            AngularLimitDesc al;
            al.body_a = base + b - 1;
            al.body_b = base + b;
            al.joint_type = JointType::JOINT_SWING_TWIST;
            al.swing_x = 0.7f;
            al.swing_z = 0.5f;
            al.twist_min = -0.3f;
            al.twist_max = 0.3f;
            al.compliance = 0.0f;
            al.enable_swing = true;
            al.enable_twist = true;
            solver.add_angular_limit(al);

            PoseDriveDesc pd;
            pd.body_a = base + b - 1;
            pd.body_b = base + b;
            pd.target_rel_quat = Quat::identity();
            pd.compliance = 0.02f;
            pd.damping = 0.2f;
            solver.add_pose_drive(pd);
        }
    }

    // Cross-chain neighbor links between chain 0 and chain 1
    for (int b = 1; b < 5; ++b) {
        DistanceConstraintDesc dc;
        dc.body_a = b;
        dc.body_b = 5 + b;
        dc.rest_length = 0.3f;
        dc.stretch_compliance = 0.001f;
        dc.compress_compliance = 0.02f;
        solver.add_distance_constraint(dc);
    }

    // Hinge limb: body 10 (kinematic) -> body 11 (dynamic)
    RigidBodyDesc h0;
    h0.mode = BodyMode::KINEMATIC;
    h0.pos = {0.8f, 1.2f, 0.0f};
    h0.radius = 0.05f;
    h0.half_length = 0.1f;
    solver.set_body(10, h0);

    RigidBodyDesc h1;
    h1.mode = BodyMode::DYNAMIC;
    h1.pos = {0.8f, 1.0f, 0.0f};
    h1.mass = 1.0f;
    h1.radius = 0.05f;
    h1.half_length = 0.1f;
    solver.set_body(11, h1);

    PositionalJointDesc hpj{10, 11, {0.0f, -0.1f, 0.0f}, {0.0f, 0.1f, 0.0f}, 0.0f, 0.1f};
    solver.add_positional_joint(hpj);
    AngularLimitDesc hal;
    hal.body_a = 10;
    hal.body_b = 11;
    hal.joint_type = JointType::JOINT_HINGE;
    hal.hinge_min = -0.2f;
    hal.hinge_max = 1.2f;
    solver.add_angular_limit(hal);

    // Body 12: free falling sphere onto box/plane collider
    RigidBodyDesc fb;
    fb.mode = BodyMode::DYNAMIC;
    fb.shape_type = BodyShapeType::SHAPE_SPHERE;
    fb.pos = {0.0f, 1.1f, 0.3f};
    fb.mass = 1.0f;
    fb.radius = 0.08f;
    fb.half_length = 0.0f;
    solver.set_body(12, fb);

    // Colliders: sphere + capsule + box + ground plane
    std::vector<ColliderData> cols(4);
    cols[0].shape_type = ColliderShapeType::COL_SPHERE;
    cols[0].pos = {0.05f, 0.9f, 0.05f};
    cols[0].radius = 0.18f;

    cols[1].shape_type = ColliderShapeType::COL_CAPSULE;
    cols[1].pos = {-0.1f, 0.7f, 0.1f};
    cols[1].radius = 0.1f;
    cols[1].half_height = 0.2f;

    cols[2].shape_type = ColliderShapeType::COL_BOX;
    cols[2].pos = {0.0f, 0.8f, 0.3f};
    cols[2].half_extents = {0.25f, 0.08f, 0.25f};

    cols[3].shape_type = ColliderShapeType::COL_PLANE;
    cols[3].pos = {0.0f, 0.45f, 0.0f};

    solver.set_colliders(cols);
    solver.compile_topology();
}

void test_cpu_detect() {
    CpuFeatures f = detect_cpu_features();
    std::printf(
        "CPU features: SSE4.2=%d OSXSAVE=%d AVX2=%d FMA=%d AVX512F=%d VL=%d DQ=%d BW=%d usable=%d\n",
        f.has_sse42 ? 1 : 0,
        f.has_osxsave ? 1 : 0,
        f.has_avx2 ? 1 : 0,
        f.has_fma ? 1 : 0,
        f.has_avx512f ? 1 : 0,
        f.has_avx512vl ? 1 : 0,
        f.has_avx512dq ? 1 : 0,
        f.has_avx512bw ? 1 : 0,
        f.has_avx512_usable ? 1 : 0
    );
    XPBD_CHECK(f.has_sse42, "Host CPU should support SSE4.2");
    XPBD_CHECK(f.has_avx2 && f.has_fma, "Host CPU should support AVX2 + FMA");
    const SimdBackend expected_auto = f.has_avx512_usable ? SimdBackend::AVX512 : SimdBackend::AVX2;
    XPBD_CHECK(resolve_backend(SimdBackend::AUTO) == expected_auto, "AUTO resolves to fastest available ISA");
    XPBD_CHECK(resolve_backend(SimdBackend::SCALAR) == SimdBackend::SCALAR, "SCALAR override");
    XPBD_CHECK(resolve_backend(SimdBackend::SSE42) == SimdBackend::SSE42, "SSE42 override");
    XPBD_CHECK(resolve_backend(SimdBackend::AVX2) == SimdBackend::AVX2, "AVX2 override");
    if (f.has_avx512_usable) {
        XPBD_CHECK(resolve_backend(SimdBackend::AVX512) == SimdBackend::AVX512, "AVX512 override");
    }
}

void test_cross_isa_equivalence() {
    XPBDSolver s_scalar, s_sse, s_avx, s_avx512;
    setup_rich_scene(s_scalar, SimdBackend::SCALAR);
    setup_rich_scene(s_sse, SimdBackend::SSE42);
    setup_rich_scene(s_avx, SimdBackend::AVX2);
    setup_rich_scene(s_avx512, SimdBackend::AVX512);

    for (int step = 0; step < 60; ++step) {
        const float t = step * (1.0f / 60.0f);
        const Vec3 head_move{0.15f * std::sin(t * 3.0f), 1.5f, 0.05f * std::cos(t * 2.0f)};
        s_scalar.set_kinematic_target(0, {head_move.x - 0.15f, head_move.y, head_move.z}, Quat::identity(), 1.0f / 60.0f);
        s_sse.set_kinematic_target(0, {head_move.x - 0.15f, head_move.y, head_move.z}, Quat::identity(), 1.0f / 60.0f);
        s_avx.set_kinematic_target(0, {head_move.x - 0.15f, head_move.y, head_move.z}, Quat::identity(), 1.0f / 60.0f);
        s_avx512.set_kinematic_target(0, {head_move.x - 0.15f, head_move.y, head_move.z}, Quat::identity(), 1.0f / 60.0f);

        s_scalar.step(1.0f / 60.0f);
        s_sse.step(1.0f / 60.0f);
        s_avx.step(1.0f / 60.0f);
        s_avx512.step(1.0f / 60.0f);
    }

    float max_pos_sse = 0.0f, max_ang_sse = 0.0f;
    float max_pos_avx = 0.0f, max_ang_avx = 0.0f;
    float max_pos_avx512 = 0.0f, max_ang_avx512 = 0.0f;

    for (int32_t i = 0; i < s_scalar.get_bodies().active_count; ++i) {
        const Vec3 ps = s_scalar.get_body_pos(i);
        const Vec3 p4 = s_sse.get_body_pos(i);
        const Vec3 p8 = s_avx.get_body_pos(i);
        const Vec3 p16 = s_avx512.get_body_pos(i);
        const Quat qs = s_scalar.get_body_quat(i);
        const Quat q4 = s_sse.get_body_quat(i);
        const Quat q8 = s_avx.get_body_quat(i);
        const Quat q16 = s_avx512.get_body_quat(i);

        XPBD_CHECK(is_finite_vec3(ps) && is_finite_quat(qs), "Scalar output finite");
        XPBD_CHECK(is_finite_vec3(p4) && is_finite_quat(q4), "SSE42 output finite");
        XPBD_CHECK(is_finite_vec3(p8) && is_finite_quat(q8), "AVX2 output finite");
        XPBD_CHECK(is_finite_vec3(p16) && is_finite_quat(q16), "AVX512 output finite");

        max_pos_sse = std::max(max_pos_sse, length(ps - p4));
        max_ang_sse = std::max(max_ang_sse, quat_angle_diff(qs, q4));
        max_pos_avx = std::max(max_pos_avx, length(ps - p8));
        max_ang_avx = std::max(max_ang_avx, quat_angle_diff(qs, q8));
        max_pos_avx512 = std::max(max_pos_avx512, length(ps - p16));
        max_ang_avx512 = std::max(max_ang_avx512, quat_angle_diff(qs, q16));
    }

    std::printf(
        "Cross-ISA diff: SSE4.2 pos=%.6e ang=%.6e | AVX2 pos=%.6e ang=%.6e | AVX512 pos=%.6e ang=%.6e\n",
        max_pos_sse, max_ang_sse, max_pos_avx, max_ang_avx, max_pos_avx512, max_ang_avx512
    );
    XPBD_CHECK(max_pos_sse < 1e-3f, "SSE4.2 pos equivalence < 1e-3");
    XPBD_CHECK(max_ang_sse < 1e-3f, "SSE4.2 ang equivalence < 1e-3");
    XPBD_CHECK(max_pos_avx < 1e-3f, "AVX2 pos equivalence < 1e-3");
    XPBD_CHECK(max_ang_avx < 1e-3f, "AVX2 ang equivalence < 1e-3");
    XPBD_CHECK(max_pos_avx512 < 1e-3f, "AVX512 pos equivalence < 1e-3");
    XPBD_CHECK(max_ang_avx512 < 1e-3f, "AVX512 ang equivalence < 1e-3");
}

void test_free_fall() {
    XPBDSolver solver;
    SimSettings cfg;
    cfg.backend = SimdBackend::AVX2;
    cfg.substeps = 10;
    cfg.gravity = {0.0f, -10.0f, 0.0f};
    solver.set_settings(cfg);
    solver.allocate_bodies(1);
    RigidBodyDesc b;
    b.mode = BodyMode::DYNAMIC;
    b.pos = {0.0f, 10.0f, 0.0f};
    b.linear_drag = 0.0f;
    b.angular_drag = 0.0f;
    solver.set_body(0, b);
    solver.compile_topology();

    for (int i = 0; i < 60; ++i) {
        solver.step(1.0f / 60.0f);
    }
    // t = 1.0 s -> y = 10 - 0.5*10*1^2 = 5.0 (semi-implicit Euler with 600 substeps matches within ~0.01)
    const Vec3 p = solver.get_body_pos(0);
    XPBD_CHECK(std::abs(p.y - 5.0f) < 0.02f, "Free fall accuracy");
}

void test_pendulum_and_compliance_invariance() {
    auto run_pendulum = [](int substeps, float compliance, Vec3 start_pos, float drag) -> float {
        XPBDSolver solver;
        SimSettings cfg;
        cfg.backend = SimdBackend::AVX2;
        cfg.substeps = substeps;
        cfg.gravity = {0.0f, -9.8f, 0.0f};
        solver.set_settings(cfg);
        solver.allocate_bodies(2);

        RigidBodyDesc root;
        root.mode = BodyMode::KINEMATIC;
        root.pos = {0.0f, 2.0f, 0.0f};
        solver.set_body(0, root);

        RigidBodyDesc bob;
        bob.mode = BodyMode::DYNAMIC;
        bob.pos = start_pos;
        bob.mass = 1.0f;
        bob.radius = 0.05f;
        bob.half_length = 0.2f;
        bob.linear_drag = drag;
        bob.angular_drag = drag;
        solver.set_body(1, bob);

        PositionalJointDesc pj;
        pj.body_a = 0;
        pj.body_b = 1;
        pj.local_anchor_a = {0.0f, 0.0f, 0.0f};
        pj.local_anchor_b = {0.0f, 0.2f, 0.0f};
        pj.compliance = compliance;
        solver.add_positional_joint(pj);
        solver.compile_topology();

        for (int i = 0; i < 180; ++i) {
            solver.step(1.0f / 60.0f);
        }
        const Vec3 p0 = solver.get_body_pos(0);
        const Vec3 p1 = solver.get_body_pos(1) + quat_rotate(solver.get_body_quat(1), {0.0f, 0.2f, 0.0f});
        return length(p0 - p1);
    };

    const float stiff_err = run_pendulum(6, 0.0f, {0.4f, 2.0f, 0.0f}, 0.5f);
    XPBD_CHECK(stiff_err < 1e-3f, "Ball-socket stiff anchor error < 1e-3");

    const float sag_4 = run_pendulum(4, 0.01f, {0.0f, 1.8f, 0.0f}, 6.0f);
    const float sag_12 = run_pendulum(12, 0.01f, {0.0f, 1.8f, 0.0f}, 6.0f);
    std::printf("Compliance invariance sag: 4sub=%.5f 12sub=%.5f (expected ~0.09800)\n", sag_4, sag_12);
    XPBD_CHECK(std::abs(sag_4 - 0.098f) < 0.005f && std::abs(sag_4 - sag_12) < 0.005f, "XPBD compliance invariant across substeps");
}

void test_swing_twist_and_hinge_limits() {
    // Swing-twist test: apply large side gravity + twist torque, verify angles remain clamped
    {
        XPBDSolver solver;
        SimSettings cfg;
        cfg.backend = SimdBackend::AVX2;
        cfg.substeps = 8;
        cfg.gravity = {15.0f, -2.0f, 0.0f};
        solver.set_settings(cfg);
        solver.allocate_bodies(2);

        RigidBodyDesc a;
        a.mode = BodyMode::KINEMATIC;
        a.pos = {0.0f, 1.0f, 0.0f};
        solver.set_body(0, a);

        RigidBodyDesc b;
        b.mode = BodyMode::DYNAMIC;
        b.pos = {0.0f, 0.8f, 0.0f};
        b.mass = 1.0f;
        b.radius = 0.05f;
        b.half_length = 0.1f;
        b.angular_drag = 2.0f;
        solver.set_body(1, b);

        solver.add_positional_joint({0, 1, {0.0f, -0.1f, 0.0f}, {0.0f, 0.1f, 0.0f}, 0.0f, 0.0f});
        AngularLimitDesc al;
        al.body_a = 0;
        al.body_b = 1;
        al.joint_type = JointType::JOINT_SWING_TWIST;
        al.swing_x = 0.4f;
        al.swing_z = 0.4f;
        al.twist_min = -0.2f;
        al.twist_max = 0.2f;
        al.enable_swing = true;
        al.enable_twist = true;
        solver.add_angular_limit(al);
        solver.compile_topology();

        // Add twist impulse around Y
        solver.apply_impulse(1, {0.0f, 0.0f, 2.0f}, {0.05f, 0.0f, 0.0f});
        for (int i = 0; i < 60; ++i) {
            solver.step(1.0f / 60.0f);
        }

        const Quat q1 = solver.get_body_quat(1);
        const Quat qt = quat_normalize({0.0f, q1.y, 0.0f, q1.w});
        const float twist = std::abs(2.0f * std::atan2(qt.y, qt.w));
        const Quat qs = quat_mul(q1, quat_conj(qt));
        const float swing = 2.0f * std::atan2(std::sqrt(qs.x * qs.x + qs.z * qs.z), std::abs(qs.w));
        XPBD_CHECK(swing <= 0.43f, "Swing angle stays within cone limit");
        XPBD_CHECK(twist <= 0.23f, "Twist angle stays within twist limit");
    }

    // Hinge joint test: push sideways along +X (orthogonal to hinge plane YZ), must stay near 0 X-swing and within hinge_max
    {
        XPBDSolver solver;
        SimSettings cfg;
        cfg.backend = SimdBackend::AVX2;
        cfg.substeps = 8;
        cfg.gravity = {5.0f, -9.8f, 10.0f};
        solver.set_settings(cfg);
        solver.allocate_bodies(2);

        RigidBodyDesc a;
        a.mode = BodyMode::KINEMATIC;
        a.pos = {0.0f, 1.0f, 0.0f};
        solver.set_body(0, a);

        RigidBodyDesc b;
        b.mode = BodyMode::DYNAMIC;
        b.pos = {0.0f, 0.8f, 0.0f};
        b.mass = 1.0f;
        b.radius = 0.05f;
        b.half_length = 0.1f;
        solver.set_body(1, b);

        solver.add_positional_joint({0, 1, {0.0f, -0.1f, 0.0f}, {0.0f, 0.1f, 0.0f}, 0.0f, 0.0f});
        AngularLimitDesc al;
        al.body_a = 0;
        al.body_b = 1;
        al.joint_type = JointType::JOINT_HINGE;
        al.hinge_min = -0.3f;
        al.hinge_max = 0.6f;
        solver.add_angular_limit(al);
        solver.compile_topology();

        for (int i = 0; i < 60; ++i) {
            solver.step(1.0f / 60.0f);
        }

        const Quat q1 = solver.get_body_quat(1);
        const Vec3 x_axis = quat_rotate(q1, {1.0f, 0.0f, 0.0f});
        const Vec3 y_axis = quat_rotate(q1, {0.0f, 1.0f, 0.0f});
        const float hinge_ang = std::atan2(dot(cross({0.0f, 1.0f, 0.0f}, y_axis), {1.0f, 0.0f, 0.0f}), dot({0.0f, 1.0f, 0.0f}, y_axis));
        XPBD_CHECK(length(x_axis - Vec3{1.0f, 0.0f, 0.0f}) < 0.02f, "Hinge axis aligned to 1 DOF");
        XPBD_CHECK(hinge_ang >= -0.33f && hinge_ang <= 0.63f, "Hinge angle within limits");
    }
}

void test_pose_drive_and_distance_constraints() {
    XPBDSolver solver;
    SimSettings cfg;
    cfg.backend = SimdBackend::AVX2;
    cfg.substeps = 6;
    cfg.gravity = {0.0f, 0.0f, 0.0f};
    solver.set_settings(cfg);
    solver.allocate_bodies(3);

    RigidBodyDesc b0;
    b0.mode = BodyMode::DYNAMIC;
    b0.pos = {0.0f, 0.0f, 0.0f};
    b0.quat = quat_from_axis_angle({0.0f, 0.0f, 1.0f}, 0.8f);
    b0.angular_drag = 3.0f;
    solver.set_body(0, b0);

    const Quat target_q = quat_from_axis_angle({0.0f, 1.0f, 0.0f}, 0.5f);
    PoseDriveDesc pd;
    pd.body_a = solver.get_bodies().dummy_idx;
    pd.body_b = 0;
    pd.target_rel_quat = target_q;
    pd.compliance = 0.002f;
    pd.damping = 1.0f;
    solver.add_pose_drive(pd);

    RigidBodyDesc b1, b2;
    b1.mode = BodyMode::DYNAMIC;
    b1.pos = {-0.5f, 0.0f, 0.0f};
    b2.mode = BodyMode::DYNAMIC;
    b2.pos = {0.5f, 0.0f, 0.0f};
    b2.vel = {5.0f, 0.0f, 0.0f}; // Pulls apart
    solver.set_body(1, b1);
    solver.set_body(2, b2);
    solver.add_distance_constraint({1, 2, {0, 0, 0}, {0, 0, 0}, 1.0f, 0.0f, -1.0f});
    solver.compile_topology();

    for (int i = 0; i < 60; ++i) {
        solver.step(1.0f / 60.0f);
    }

    const float drive_err = quat_angle_diff(solver.get_body_quat(0), target_q);
    const float dist = length(solver.get_body_pos(1) - solver.get_body_pos(2));
    XPBD_CHECK(drive_err < 0.03f, "Pose drive converges toward target orientation");
    XPBD_CHECK(std::abs(dist - 1.0f) < 0.01f, "Distance constraint prevents stretch beyond rest length");
}

void test_colliders_friction_and_restitution() {
    // 1. All collider shapes keep dynamic body non-penetrating
    auto test_collider = [](ColliderData col, Vec3 start_pos, float expected_min_y, bool inverted_sphere = false) {
        XPBDSolver solver;
        SimSettings cfg;
        cfg.backend = SimdBackend::AVX2;
        cfg.substeps = 8;
        cfg.gravity = {0.0f, -9.8f, 0.0f};
        solver.set_settings(cfg);
        solver.allocate_bodies(1);

        RigidBodyDesc b;
        b.mode = BodyMode::DYNAMIC;
        b.shape_type = BodyShapeType::SHAPE_SPHERE;
        b.pos = start_pos;
        b.radius = 0.1f;
        b.half_length = 0.0f;
        b.restitution = 0.0f;
        solver.set_body(0, b);
        solver.set_colliders({col});
        solver.compile_topology();

        for (int i = 0; i < 90; ++i) {
            solver.step(1.0f / 60.0f);
        }
        const Vec3 p = solver.get_body_pos(0);
        if (inverted_sphere) {
            XPBD_CHECK(length(p - col.pos) <= col.radius - b.radius + 0.005f, "Inverted sphere keeps body inside");
        } else {
            XPBD_CHECK(p.y >= expected_min_y - 0.005f, "Collider keeps body above surface");
        }
    };

    ColliderData c_sph;
    c_sph.shape_type = ColliderShapeType::COL_SPHERE;
    c_sph.pos = {0.0f, 0.0f, 0.0f};
    c_sph.radius = 0.5f;
    test_collider(c_sph, {0.0f, 0.8f, 0.0f}, 0.6f);

    ColliderData c_cap;
    c_cap.shape_type = ColliderShapeType::COL_CAPSULE;
    c_cap.pos = {0.0f, 0.0f, 0.0f};
    c_cap.quat = quat_from_axis_angle({0.0f, 0.0f, 1.0f}, kPi * 0.5f);
    c_cap.radius = 0.3f;
    c_cap.half_height = 0.5f;
    test_collider(c_cap, {0.0f, 0.7f, 0.0f}, 0.4f);

    ColliderData c_box;
    c_box.shape_type = ColliderShapeType::COL_BOX;
    c_box.pos = {0.0f, 0.0f, 0.0f};
    c_box.half_extents = {0.5f, 0.2f, 0.5f};
    test_collider(c_box, {0.0f, 0.6f, 0.0f}, 0.3f);

    ColliderData c_plane;
    c_plane.shape_type = ColliderShapeType::COL_PLANE;
    c_plane.pos = {0.0f, 0.0f, 0.0f};
    test_collider(c_plane, {0.0f, 0.5f, 0.0f}, 0.1f);

    ColliderData c_inv;
    c_inv.shape_type = ColliderShapeType::COL_SPHERE;
    c_inv.pos = {0.0f, 0.0f, 0.0f};
    c_inv.radius = 0.6f;
    c_inv.inverted = true;
    test_collider(c_inv, {0.0f, 0.0f, 0.0f}, -1.0f, true);

    // 2. High-friction inclined plane prevents sliding
    {
        XPBDSolver solver;
        SimSettings cfg;
        cfg.backend = SimdBackend::AVX2;
        cfg.substeps = 6;
        cfg.gravity = {0.0f, -9.8f, 0.0f};
        solver.set_settings(cfg);
        solver.allocate_bodies(1);

        RigidBodyDesc b;
        b.mode = BodyMode::DYNAMIC;
        b.shape_type = BodyShapeType::SHAPE_BOX;
        b.box_half_extents = {0.1f, 0.1f, 0.1f};
        b.pos = {0.0f, 0.12f, 0.0f};
        b.quat = quat_from_axis_angle({0.0f, 0.0f, 1.0f}, -0.25f);
        b.friction = 0.9f;
        solver.set_body(0, b);

        ColliderData plane;
        plane.shape_type = ColliderShapeType::COL_PLANE;
        plane.quat = quat_from_axis_angle({0.0f, 0.0f, 1.0f}, -0.25f);
        plane.friction = 0.9f;
        solver.set_colliders({plane});
        solver.compile_topology();

        for (int i = 0; i < 60; ++i) {
            solver.step(1.0f / 60.0f);
        }
        XPBD_CHECK(std::abs(solver.get_body_pos(0).x) < 0.05f, "Static friction holds box on gentle incline");
    }

    // 3. Restitution bounce test (zero gravity horizontal bounce off plane)
    {
        XPBDSolver solver;
        SimSettings cfg;
        cfg.backend = SimdBackend::AVX2;
        cfg.substeps = 6;
        cfg.gravity = {0.0f, 0.0f, 0.0f};
        solver.set_settings(cfg);
        solver.allocate_bodies(1);

        RigidBodyDesc b;
        b.mode = BodyMode::DYNAMIC;
        b.shape_type = BodyShapeType::SHAPE_SPHERE;
        b.pos = {0.0f, 0.25f, 0.0f};
        b.vel = {0.0f, -2.0f, 0.0f};
        b.radius = 0.1f;
        b.linear_drag = 0.0f;
        b.restitution = 0.85f;
        solver.set_body(0, b);

        ColliderData plane;
        plane.shape_type = ColliderShapeType::COL_PLANE;
        plane.restitution = 0.85f;
        plane.friction = 0.0f;
        solver.set_colliders({plane});
        solver.compile_topology();

        for (int i = 0; i < 20; ++i) {
            solver.step(1.0f / 60.0f);
        }
        XPBD_CHECK(solver.get_bodies().vel_y[0] > 1.3f, "Restitution bounces sphere back upward");
    }
}

void test_graph_coloring_and_self_collision() {
    XPBDSolver solver;
    setup_rich_scene(solver, SimdBackend::AVX2);
    const auto &batches = solver.get_colored_batches();
    const auto &bodies = solver.get_bodies();

    auto verify_batch = [&](const auto &batch_vec) {
        for (const auto &batch : batch_vec) {
            std::vector<int32_t> seen;
            for (int32_t lane = 0; lane < batch.count; ++lane) {
                const int32_t a = batch.body_a[lane];
                const int32_t b = batch.body_b[lane];
                if (a >= 0 && a < bodies.active_count && bodies.body_mode[a] != static_cast<int32_t>(BodyMode::KINEMATIC)) {
                    XPBD_CHECK(std::find(seen.begin(), seen.end(), a) == seen.end(), "No duplicate dynamic body_a in color");
                    seen.push_back(a);
                }
                if (b >= 0 && b < bodies.active_count && bodies.body_mode[b] != static_cast<int32_t>(BodyMode::KINEMATIC)) {
                    XPBD_CHECK(std::find(seen.begin(), seen.end(), b) == seen.end(), "No duplicate dynamic body_b in color");
                    seen.push_back(b);
                }
            }
        }
    };

    verify_batch(batches.positional_batches);
    verify_batch(batches.angular_batches);
    verify_batch(batches.pose_drive_batches);
    verify_batch(batches.distance_batches);

    // Self-collision test: two overlapping free capsules separate; parent-child overlapping pair does not explode
    XPBDSolver sc;
    SimSettings cfg;
    cfg.backend = SimdBackend::AVX2;
    cfg.substeps = 6;
    cfg.gravity = {0.0f, 0.0f, 0.0f};
    cfg.enable_self_collision = true;
    sc.set_settings(cfg);
    sc.allocate_bodies(4);

    RigidBodyDesc b0, b1, p0, p1;
    b0.mode = BodyMode::DYNAMIC;
    b0.pos = {-0.02f, 0.0f, 0.0f};
    b0.radius = 0.06f;
    b0.half_length = 0.1f;

    b1.mode = BodyMode::DYNAMIC;
    b1.pos = {0.02f, 0.0f, 0.0f};
    b1.radius = 0.06f;
    b1.half_length = 0.1f;

    p0.mode = BodyMode::KINEMATIC;
    p0.pos = {2.0f, 0.0f, 0.0f};
    p0.radius = 0.1f;

    p1.mode = BodyMode::DYNAMIC;
    p1.pos = {2.02f, 0.0f, 0.0f};
    p1.radius = 0.1f;

    sc.set_body(0, b0);
    sc.set_body(1, b1);
    sc.set_body(2, p0);
    sc.set_body(3, p1);
    sc.add_positional_joint({2, 3, {0, 0, 0}, {0, 0, 0}, 0.0f, 0.0f});
    sc.compile_topology();

    for (int i = 0; i < 15; ++i) {
        sc.step(1.0f / 60.0f);
    }

    const float sep = length(sc.get_body_pos(0) - sc.get_body_pos(1));
    const float excluded_sep = length(sc.get_body_pos(2) - sc.get_body_pos(3));
    XPBD_CHECK(sep >= 0.115f, "Self-collision separates overlapping non-excluded capsules");
    XPBD_CHECK(excluded_sep < 0.01f, "Parent-child positional pair stays excluded from self-collision");
}

void benchmark_simd(int num_bodies) {
    const int chain_len = 8;
    const int num_chains = num_bodies / chain_len;
    const int frames = 100;

    auto run_bench = [&](SimdBackend backend) -> double {
        XPBDSolver solver;
        SimSettings cfg;
        cfg.backend = backend;
        cfg.substeps = 6;
        cfg.solver_iterations = 1;
        cfg.gravity = {0.0f, -9.8f, 0.0f};
        cfg.wind_strength = 3.0f;
        solver.set_settings(cfg);
        solver.allocate_bodies(num_chains * chain_len);

        for (int c = 0; c < num_chains; ++c) {
            const float x = (c % 16) * 0.25f - 2.0f;
            const float z = (c / 16) * 0.25f - 1.0f;
            const int base = c * chain_len;
            for (int b = 0; b < chain_len; ++b) {
                RigidBodyDesc d;
                d.mode = (b == 0) ? BodyMode::KINEMATIC : BodyMode::DYNAMIC;
                d.pos = {x, 2.0f - b * 0.16f, z};
                d.mass = 0.4f;
                d.radius = 0.04f;
                d.half_length = 0.08f;
                solver.set_body(base + b, d);

                if (b > 0) {
                    solver.add_positional_joint({base + b - 1, base + b, {0, -0.08f, 0}, {0, 0.08f, 0}, 0.0f, 0.2f});
                    solver.add_angular_limit({base + b - 1, base + b, JointType::JOINT_SWING_TWIST, Quat::identity(), Quat::identity(), 0.6f, 0.6f, -0.3f, 0.3f, -1.0f, 1.0f, 0.0f, 0.0f, true, true});
                    solver.add_pose_drive({base + b - 1, base + b, Quat::identity(), 0.02f, 0.1f});
                }
            }
        }

        ColliderData sph;
        sph.shape_type = ColliderShapeType::COL_SPHERE;
        sph.pos = {0.0f, 1.2f, 0.0f};
        sph.radius = 0.6f;
        ColliderData plane;
        plane.shape_type = ColliderShapeType::COL_PLANE;
        plane.pos = {0.0f, 0.1f, 0.0f};
        solver.set_colliders({sph, plane});
        solver.compile_topology();

        // Warmup
        for (int i = 0; i < 5; ++i) {
            solver.step(1.0f / 60.0f);
        }

        double total_us = 0.0;
        for (int i = 0; i < frames; ++i) {
            solver.step(1.0f / 60.0f);
            total_us += solver.get_stats().step_us;
        }
        return total_us / frames;
    };

    const double us_scalar = run_bench(SimdBackend::SCALAR);
    const double us_sse = run_bench(SimdBackend::SSE42);
    const double us_avx = run_bench(SimdBackend::AVX2);
    const double us_avx512 = run_bench(SimdBackend::AVX512);
    std::printf(
        "Benchmark [%4d bodies, 6 substeps]: Scalar=%7.1f us | SSE4.2=%7.1f us (%.2fx) | AVX2=%7.1f us (%.2fx) | AVX-512=%7.1f us (%.2fx)\n",
        num_bodies, us_scalar, us_sse, us_scalar / us_sse, us_avx, us_scalar / us_avx, us_avx512, us_scalar / us_avx512
    );
    XPBD_CHECK(us_avx < us_scalar, "AVX2 faster than Scalar");
    XPBD_CHECK(us_avx512 < us_scalar, "AVX-512 faster than Scalar");
}

void benchmark_miku_scale() {
    auto run_miku_bench = [](SimdBackend backend, int frames, SimStats &avg_out) {
        XPBDSolver solver;
        SimSettings cfg;
        cfg.backend = backend;
        cfg.substeps = 8;
        cfg.solver_iterations = 2;
        cfg.gravity = {0.0f, 0.0f, -9.8f};
        cfg.enable_self_collision = true;
        cfg.contact_compliance = 0.0001f;
        solver.set_settings(cfg);

        // 701 bodies: 15 skirt chains (12 ea = 180) + 31 hair chains (16 ea = 496) + 1 tie (25)
        constexpr int n_skirt = 15, skirt_len = 12;
        constexpr int n_hair = 31, hair_len = 16;
        constexpr int n_tie = 1, tie_len = 25;
        const int total_bodies = n_skirt * skirt_len + n_hair * hair_len + n_tie * tie_len;
        solver.allocate_bodies(total_bodies);

        int idx = 0;
        // Skirt RoundedBoxes arranged radially in a ring around pelvis
        for (int c = 0; c < n_skirt; ++c) {
            const float ang = (kTwoPi * c) / n_skirt;
            const float cx = std::cos(ang) * 0.16f;
            const float cy = std::sin(ang) * 0.16f;
            const int base = idx;
            for (int b = 0; b < skirt_len; ++b) {
                RigidBodyDesc d;
                d.mode = (b == 0) ? BodyMode::KINEMATIC : BodyMode::DYNAMIC;
                d.shape_type = BodyShapeType::SHAPE_ROUNDED_BOX;
                d.pos = {cx, cy, 0.88f - b * 0.05f};
                d.mass = 0.25f;
                d.box_half_extents = {0.03f, 0.025f, 0.008f};
                d.corner_radius = 0.003f;
                d.collision_layer = 8u;
                d.collision_mask = 21u;
                solver.set_body(idx++, d);
                if (b > 0) {
                    solver.add_positional_joint({base + b - 1, base + b, {0, 0, -0.025f}, {0, 0, 0.025f}, 0.0f, 4.0f});
                    solver.add_angular_limit({base + b - 1, base + b});
                    solver.add_pose_drive({base + b - 1, base + b, Quat::identity(), 0.01f, 3.0f});
                }
            }
        }
        // Hair Capsules
        for (int c = 0; c < n_hair; ++c) {
            const float ang = (kTwoPi * c) / n_hair;
            const float cx = std::cos(ang) * 0.14f;
            const float cy = std::sin(ang) * 0.14f;
            const int base = idx;
            for (int b = 0; b < hair_len; ++b) {
                RigidBodyDesc d;
                d.mode = (b == 0) ? BodyMode::KINEMATIC : BodyMode::DYNAMIC;
                d.shape_type = BodyShapeType::SHAPE_CAPSULE;
                d.pos = {cx, cy, 1.55f - b * 0.055f};
                d.mass = 0.2f;
                d.radius = 0.018f;
                d.half_length = 0.028f;
                d.collision_layer = 4u;
                d.collision_mask = 29u;
                solver.set_body(idx++, d);
                if (b > 0) {
                    solver.add_positional_joint({base + b - 1, base + b, {0, 0, -0.028f}, {0, 0, 0.028f}, 0.0f, 4.0f});
                    solver.add_angular_limit({base + b - 1, base + b});
                    solver.add_pose_drive({base + b - 1, base + b, Quat::identity(), 0.02f, 3.0f});
                }
            }
        }
        // Tie RoundedBox chain
        {
            const int base = idx;
            for (int b = 0; b < tie_len; ++b) {
                RigidBodyDesc d;
                d.mode = (b == 0) ? BodyMode::KINEMATIC : BodyMode::DYNAMIC;
                d.shape_type = BodyShapeType::SHAPE_ROUNDED_BOX;
                d.pos = {0.0f, -0.11f, 1.32f - b * 0.03f};
                d.mass = 0.2f;
                d.box_half_extents = {0.025f, 0.015f, 0.006f};
                d.corner_radius = 0.002f;
                d.collision_layer = 16u;
                d.collision_mask = 31u;
                solver.set_body(idx++, d);
                if (b > 0) {
                    solver.add_positional_joint({base + b - 1, base + b, {0, 0, -0.015f}, {0, 0, 0.015f}, 0.0f, 4.0f});
                    solver.add_pose_drive({base + b - 1, base + b, Quat::identity(), 0.01f, 3.0f});
                }
            }
        }
        // Skirt ring distance links
        for (int r = 1; r < skirt_len; ++r) {
            for (int c = 0; c < n_skirt; ++c) {
                const int a = c * skirt_len + r;
                const int b = ((c + 1) % n_skirt) * skirt_len + r;
                solver.add_distance_constraint({a, b, {0, 0, 0}, {0, 0, 0}, 0.068f, 0.002f, 0.02f});
            }
        }

        // 19 Colliders (RoundedBox chest/torso/pelvis + Capsules + Floor Plane)
        std::vector<ColliderData> cols(19);
        for (int ci = 0; ci < 18; ++ci) {
            if (ci < 4) {
                cols[ci].shape_type = ColliderShapeType::COL_ROUNDED_BOX;
                cols[ci].pos = {0.0f, 0.0f, 1.25f - ci * 0.14f};
                cols[ci].half_extents = {0.11f, 0.08f, 0.10f};
                cols[ci].corner_radius = 0.025f;
            } else {
                cols[ci].shape_type = ColliderShapeType::COL_CAPSULE;
                cols[ci].pos = {(ci % 2 == 0 ? 0.09f : -0.09f), 0.0f, 0.85f - (ci - 4) * 0.04f};
                cols[ci].radius = 0.06f;
                cols[ci].half_height = 0.14f;
            }
            cols[ci].collision_layer = (ci == 3) ? 2u : 1u;
        }
        cols[18].shape_type = ColliderShapeType::COL_PLANE;
        cols[18].pos = {0.0f, 0.0f, 0.0f};
        cols[18].quat = quat_from_axis_angle({1.0f, 0.0f, 0.0f}, kPi * 0.5f);
        solver.set_colliders(cols);
        solver.compile_topology(true);

        for (int i = 0; i < 8; ++i) {
            solver.step(1.0f / 60.0f);
        }
        avg_out = SimStats{};
        for (int f = 0; f < frames; ++f) {
            solver.step(1.0f / 60.0f);
            const auto &st = solver.get_stats();
            avg_out.step_us += st.step_us;
            avg_out.integrate_us += st.integrate_us;
            avg_out.constraints_us += st.constraints_us;
            avg_out.collision_us += st.collision_us;
            avg_out.velocity_us += st.velocity_us;
        }
        avg_out.step_us /= frames;
        avg_out.integrate_us /= frames;
        avg_out.constraints_us /= frames;
        avg_out.collision_us /= frames;
        avg_out.velocity_us /= frames;
    };

    SimStats s_sc{}, s_sse{}, s_avx{}, s_512{};
    run_miku_bench(SimdBackend::SCALAR, 40, s_sc);
    run_miku_bench(SimdBackend::SSE42, 40, s_sse);
    run_miku_bench(SimdBackend::AVX2, 40, s_avx);
    run_miku_bench(SimdBackend::AVX512, 40, s_512);
    std::printf(
        "Miku-Scale [701 bodies, 19 cols, self-col, 8sub/2iter]:\n"
        "  Scalar : %6.1f us (int=%.1f con=%.1f col=%.1f vel=%.1f)\n"
        "  SSE4.2 : %6.1f us (%.2fx) (int=%.1f con=%.1f col=%.1f vel=%.1f)\n"
        "  AVX2   : %6.1f us (%.2fx) (int=%.1f con=%.1f col=%.1f vel=%.1f)\n"
        "  AVX-512: %6.1f us (%.2fx) (int=%.1f con=%.1f col=%.1f vel=%.1f)\n",
        s_sc.step_us, s_sc.integrate_us, s_sc.constraints_us, s_sc.collision_us, s_sc.velocity_us,
        s_sse.step_us, s_sc.step_us / std::max(1.0, s_sse.step_us), s_sse.integrate_us, s_sse.constraints_us, s_sse.collision_us, s_sse.velocity_us,
        s_avx.step_us, s_sc.step_us / std::max(1.0, s_avx.step_us), s_avx.integrate_us, s_avx.constraints_us, s_avx.collision_us, s_avx.velocity_us,
        s_512.step_us, s_sc.step_us / std::max(1.0, s_512.step_us), s_512.integrate_us, s_512.constraints_us, s_512.collision_us, s_512.velocity_us
    );
}

void test_grab_constraint() {
    XPBDSolver solver;
    SimSettings cfg;
    cfg.backend = SimdBackend::AVX2;
    cfg.substeps = 6;
    cfg.gravity = {0.0f, -9.8f, 0.0f};
    solver.set_settings(cfg);
    solver.allocate_bodies(2);

    RigidBodyDesc root;
    root.mode = BodyMode::KINEMATIC;
    root.pos = {0.0f, 1.5f, 0.0f};
    solver.set_body(0, root);

    RigidBodyDesc bob;
    bob.mode = BodyMode::DYNAMIC;
    bob.pos = {0.0f, 1.0f, 0.0f};
    bob.mass = 0.5f;
    bob.radius = 0.04f;
    bob.half_length = 0.25f;
    bob.linear_drag = 2.0f;
    bob.angular_drag = 2.0f;
    solver.set_body(1, bob);

    solver.add_positional_joint({0, 1, {0.0f, -0.25f, 0.0f}, {0.0f, 0.25f, 0.0f}, 0.0f, 0.0f});
    solver.compile_topology();

    solver.set_grab(1, {0.0f, -0.2f, 0.0f}, {0.35f, 1.05f, 0.2f}, 0.0005f, 10.0f);
    XPBD_CHECK(solver.is_grab_active() && solver.get_grab_body_idx() == 1, "Grab constraint active");

    for (int i = 0; i < 45; ++i) {
        if (i == 20) {
            solver.update_grab_target({0.45f, 1.15f, 0.25f});
        }
        solver.step(1.0f / 60.0f);
    }

    const Vec3 anchor_w = solver.get_grab_anchor_world();
    const Vec3 target_w = solver.get_grab_target_world();
    XPBD_CHECK(is_finite_vec3(anchor_w), "Grab anchor finite");
    XPBD_CHECK(length(anchor_w - target_w) < 0.08f, "Grab pulls body close to target");

    solver.clear_grab();
    XPBD_CHECK(!solver.is_grab_active(), "Grab cleared cleanly");
    for (int i = 0; i < 30; ++i) {
        solver.step(1.0f / 60.0f);
    }
    XPBD_CHECK(is_finite_vec3(solver.get_body_pos(1)), "Body remains finite after releasing grab");
}

void test_rounded_box_sdf_and_contacts() {
    // 1. Exact SDF sanity check
    {
        Vec3 core;
        float cr = 0.0f;
        compute_rounded_box_core({0.10f, 0.05f, 0.02f}, 0.01f, core, cr);
        XPBD_CHECK(std::abs(cr - 0.01f) < 1e-6f, "RoundedBox core radius exact");
        XPBD_CHECK(std::abs(core.x - 0.09f) < 1e-6f && std::abs(core.z - 0.01f) < 1e-6f, "RoundedBox core extents exact");

        float sd = 0.0f;
        Vec3 n, surf;
        // Point diagonally outside corner (core + 0.01/sqrt(3) * (1,1,1)) lies right on the rounded surface!
        const float k = 0.01f / std::sqrt(3.0f);
        eval_rounded_box_sdf({core.x + k, core.y + k, core.z + k}, core, cr, sd, n, surf);
        XPBD_CHECK(std::abs(sd) < 1e-4f, "Diagonal corner SDF == 0 on rounded corner surface");
        XPBD_CHECK(std::abs(n.x - 1.0f / std::sqrt(3.0f)) < 1e-3f, "C1 smooth corner normal");
    }

    // 2. Capsule & RoundedBox colliding against Plane, Sphere, Capsule, Box, and RoundedBox + Cross-ISA equivalence
    auto run_rbox_scene = [&](SimdBackend backend, std::vector<Vec3> &out_pos, std::vector<Quat> &out_quat) {
        XPBDSolver solver;
        SimSettings cfg;
        cfg.backend = backend;
        cfg.substeps = 8;
        cfg.solver_iterations = 2;
        cfg.gravity = {0.0f, -9.8f, 0.0f};
        cfg.enable_self_collision = false;
        solver.set_settings(cfg);
        solver.allocate_bodies(5);

        // 0: RoundedBox falling onto Floor plane
        RigidBodyDesc b0;
        b0.mode = BodyMode::DYNAMIC;
        b0.shape_type = BodyShapeType::SHAPE_ROUNDED_BOX;
        b0.pos = {0.0f, 0.15f, 0.0f};
        b0.quat = quat_from_axis_angle({0.0f, 0.0f, 1.0f}, 0.2f);
        b0.mass = 0.8f;
        b0.box_half_extents = {0.10f, 0.05f, 0.04f};
        b0.corner_radius = 0.015f;
        b0.linear_drag = 1.5f;
        b0.angular_drag = 2.0f;
        solver.set_body(0, b0);

        // 1: Sphere falling onto RoundedBox collider (c_rbox) edge
        RigidBodyDesc b1;
        b1.mode = BodyMode::DYNAMIC;
        b1.shape_type = BodyShapeType::SHAPE_SPHERE;
        b1.pos = {0.20f, 0.55f, 0.0f};
        b1.mass = 0.5f;
        b1.radius = 0.04f;
        b1.linear_drag = 1.0f;
        solver.set_body(1, b1);

        // 2: Capsule hitting RoundedBox collider centered along wide X shelf
        RigidBodyDesc b2;
        b2.mode = BodyMode::DYNAMIC;
        b2.shape_type = BodyShapeType::SHAPE_CAPSULE;
        b2.pos = {0.0f, 0.42f, 0.0f};
        b2.quat = quat_from_axis_angle({0.0f, 0.0f, 1.0f}, 1.35f);
        b2.mass = 0.4f;
        b2.radius = 0.03f;
        b2.half_length = 0.12f;
        b2.linear_drag = 2.0f;
        b2.angular_drag = 2.5f;
        b2.friction = 0.8f;
        solver.set_body(2, b2);

        // 3: RoundedBox resting against Sphere collider
        RigidBodyDesc b3;
        b3.mode = BodyMode::DYNAMIC;
        b3.shape_type = BodyShapeType::SHAPE_ROUNDED_BOX;
        b3.pos = {0.80f, 0.45f, 0.0f};
        b3.mass = 0.6f;
        b3.box_half_extents = {0.06f, 0.12f, 0.015f};
        b3.corner_radius = 0.006f;
        b3.linear_drag = 2.0f;
        b3.angular_drag = 2.5f;
        solver.set_body(3, b3);

        // 4: SHARP Box resting against RoundedBox collider
        RigidBodyDesc b4;
        b4.mode = BodyMode::DYNAMIC;
        b4.shape_type = BodyShapeType::SHAPE_BOX;
        b4.pos = {-0.80f, 0.45f, 0.0f};
        b4.mass = 0.6f;
        b4.box_half_extents = {0.06f, 0.06f, 0.06f};
        b4.linear_drag = 1.5f;
        b4.angular_drag = 2.0f;
        solver.set_body(4, b4);

        ColliderData plane;
        plane.shape_type = ColliderShapeType::COL_PLANE;
        plane.pos = {0.0f, 0.0f, 0.0f};

        ColliderData rbox;
        rbox.shape_type = ColliderShapeType::COL_ROUNDED_BOX;
        rbox.pos = {0.0f, 0.25f, 0.0f};
        rbox.half_extents = {0.35f, 0.08f, 0.15f};
        rbox.corner_radius = 0.025f;

        ColliderData sph;
        sph.shape_type = ColliderShapeType::COL_SPHERE;
        sph.pos = {0.80f, 0.20f, 0.0f};
        sph.radius = 0.12f;

        ColliderData c_rbox2;
        c_rbox2.shape_type = ColliderShapeType::COL_ROUNDED_BOX;
        c_rbox2.pos = {-0.80f, 0.20f, 0.0f};
        c_rbox2.half_extents = {0.15f, 0.10f, 0.15f};
        c_rbox2.corner_radius = 0.03f;

        solver.set_colliders({plane, rbox, sph, c_rbox2});
        solver.compile_topology();

        for (int f = 0; f < 90; ++f) {
            solver.step(1.0f / 60.0f);
        }

        out_pos.clear();
        out_quat.clear();
        for (int i = 0; i < 5; ++i) {
            out_pos.push_back(solver.get_body_pos(i));
            out_quat.push_back(solver.get_body_quat(i));
        }
    };

    std::vector<Vec3> ps_sc, ps_ss, ps_av;
    std::vector<Quat> qs_sc, qs_ss, qs_av;
    run_rbox_scene(SimdBackend::SCALAR, ps_sc, qs_sc);
    run_rbox_scene(SimdBackend::SSE42, ps_ss, qs_ss);
    run_rbox_scene(SimdBackend::AVX2, ps_av, qs_av);

    // Body 0 settled near y >= 0.035 (half_extent.y = 0.05) on floor y=0
    XPBD_CHECK(is_finite_vec3(ps_av[0]) && ps_av[0].y > 0.030f && ps_av[0].y < 0.10f, "RoundedBox rests cleanly on Floor");
    XPBD_CHECK(ps_av[1].y > 0.30f, "Sphere held above COL_ROUNDED_BOX top (y=0.33)");
    std::printf("  RoundedBox positions: b0=(%.3f,%.3f,%.3f) b1=(%.3f,%.3f,%.3f) b2=(%.3f,%.3f,%.3f) b3=(%.3f,%.3f,%.3f) b4=(%.3f,%.3f,%.3f)\n",
        ps_av[0].x, ps_av[0].y, ps_av[0].z,
        ps_av[1].x, ps_av[1].y, ps_av[1].z,
        ps_av[2].x, ps_av[2].y, ps_av[2].z,
        ps_av[3].x, ps_av[3].y, ps_av[3].z,
        ps_av[4].x, ps_av[4].y, ps_av[4].z);
    XPBD_CHECK(ps_av[2].y > 0.28f, "Capsule held above COL_ROUNDED_BOX");
    XPBD_CHECK(ps_av[3].y >= 0.31f, "RoundedBox body rests atop Sphere collider (y=0.32)");
    XPBD_CHECK(ps_av[4].y >= 0.34f, "Sharp Box body rests atop COL_ROUNDED_BOX (y=0.30+0.06)");

    float max_pdiff = 0.0f;
    float max_qdiff = 0.0f;
    for (size_t i = 0; i < 5; ++i) {
        max_pdiff = std::max(max_pdiff, length(ps_sc[i] - ps_ss[i]));
        max_pdiff = std::max(max_pdiff, length(ps_sc[i] - ps_av[i]));
        max_qdiff = std::max(max_qdiff, quat_angle_diff(qs_sc[i], qs_ss[i]));
        max_qdiff = std::max(max_qdiff, quat_angle_diff(qs_sc[i], qs_av[i]));
    }
    XPBD_CHECK(max_pdiff < 1e-3f && max_qdiff < 1e-2f, "Scalar == SSE4.2 == AVX2 on RoundedBox scene");
}

void test_thin_hair_chain_settled_jitter() {
    auto measure_chain_jitter = [&](SimdBackend backend, float &out_avg_deg, float &out_max_deg) {
        XPBDSolver solver;
        SimSettings cfg;
        cfg.backend = backend;
        cfg.substeps = 8;
        cfg.solver_iterations = 2;
        cfg.gravity = {0.0f, -9.8f, 0.0f};
        cfg.enable_self_collision = false;
        solver.set_settings(cfg);

        const int N = 25;
        solver.allocate_bodies(N);
        const float seg_len = 0.03f;
        const float rad = 0.014f;

        RigidBodyDesc root;
        root.mode = BodyMode::KINEMATIC;
        root.pos = {0.0f, 1.5f, 0.0f};
        root.radius = rad;
        root.half_length = seg_len * 0.5f;
        solver.set_body(0, root);

        for (int b = 1; b < N; ++b) {
            RigidBodyDesc d;
            d.mode = BodyMode::DYNAMIC;
            d.pos = {0.04f * b * 0.1f, 1.5f - b * seg_len, -0.02f * b * 0.1f};
            d.mass = 0.25f;
            d.radius = rad;
            d.half_length = std::max(0.0f, seg_len * 0.5f - rad);
            d.linear_drag = 2.4f;
            d.angular_drag = 5.5f;
            d.friction = 0.2f;
            solver.set_body(b, d);

            solver.add_positional_joint({b - 1, b, {0.0f, -seg_len * 0.5f, 0.0f}, {0.0f, seg_len * 0.5f, 0.0f}, 0.0f, 6.0f});
            AngularLimitDesc al;
            al.body_a = b - 1;
            al.body_b = b;
            al.joint_type = JointType::JOINT_SWING_TWIST;
            al.swing_x = 55.0f * kDegToRad;
            al.swing_z = 55.0f * kDegToRad;
            al.twist_min = -15.0f * kDegToRad;
            al.twist_max = 15.0f * kDegToRad;
            solver.add_angular_limit(al);
            solver.add_pose_drive({b - 1, b, Quat::identity(), 0.2f, 6.0f});

            if (b >= 2) {
                DistanceConstraintDesc tether;
                tether.body_a = 0;
                tether.body_b = b;
                tether.rest_length = b * seg_len * 1.03f;
                tether.stretch_compliance = 0.0002f;
                tether.compress_compliance = -1.0f;
                solver.add_distance_constraint(tether);
            }
        }

        // Rest hair strand near a rounded shoulder/chest collider
        ColliderData col;
        col.shape_type = ColliderShapeType::COL_ROUNDED_BOX;
        col.pos = {0.0f, 1.25f, 0.03f};
        col.half_extents = {0.09f, 0.08f, 0.045f};
        col.corner_radius = 0.03f;
        solver.set_colliders({col});
        solver.compile_topology();

        for (int f = 0; f < 240; ++f) {
            solver.step(1.0f / 60.0f);
        }

        Quat prev_q[N];
        for (int b = 1; b < N; ++b) {
            prev_q[b] = solver.get_body_quat(b);
        }
        double sum_deg = 0.0;
        float max_deg = 0.0f;
        const int frames = 60;
        for (int f = 0; f < frames; ++f) {
            solver.step(1.0f / 60.0f);
            for (int b = 1; b < N; ++b) {
                Quat cq = solver.get_body_quat(b);
                float deg = quat_angle_diff(prev_q[b], cq) * kRadToDeg;
                sum_deg += deg;
                max_deg = std::max(max_deg, deg);
                prev_q[b] = cq;
            }
        }
        out_avg_deg = static_cast<float>(sum_deg / (frames * (N - 1)));
        out_max_deg = max_deg;
    };

    float avg_s = 0.0f, max_s = 0.0f, avg_a = 0.0f, max_a = 0.0f;
    measure_chain_jitter(SimdBackend::SCALAR, avg_s, max_s);
    measure_chain_jitter(SimdBackend::AVX2, avg_a, max_a);
    std::printf("Thin Hair Settled Jitter: Scalar avg=%.4f max=%.4f deg/f | AVX2 avg=%.4f max=%.4f deg/f\n",
        avg_s, max_s, avg_a, max_a);
    XPBD_CHECK(avg_s < 0.08f && max_s < 0.20f, "Scalar thin hair jitter quiet (< 0.08 avg, < 0.20 max deg/f)");
    XPBD_CHECK(avg_a < 0.08f && max_a < 0.20f, "AVX2 thin hair jitter quiet (< 0.08 avg, < 0.20 max deg/f)");
}

void test_self_collision_rounded_box() {
    XPBDSolver solver;
    SimSettings cfg;
    cfg.backend = SimdBackend::AVX2;
    cfg.substeps = 8;
    cfg.solver_iterations = 2;
    cfg.gravity = {0.0f, -9.8f, 0.0f};
    cfg.enable_self_collision = true;
    solver.set_settings(cfg);
    solver.allocate_bodies(2);

    RigidBodyDesc b0;
    b0.mode = BodyMode::KINEMATIC;
    b0.shape_type = BodyShapeType::SHAPE_ROUNDED_BOX;
    b0.pos = {0.0f, 0.5f, 0.0f};
    b0.box_half_extents = {0.15f, 0.05f, 0.15f};
    b0.corner_radius = 0.015f;
    solver.set_body(0, b0);

    RigidBodyDesc b1;
    b1.mode = BodyMode::DYNAMIC;
    b1.shape_type = BodyShapeType::SHAPE_ROUNDED_BOX;
    b1.pos = {0.02f, 0.8f, 0.0f};
    b1.mass = 0.5f;
    b1.box_half_extents = {0.08f, 0.04f, 0.08f};
    b1.corner_radius = 0.01f;
    b1.linear_drag = 1.5f;
    b1.angular_drag = 2.0f;
    solver.set_body(1, b1);

    solver.compile_topology(false);
    for (int f = 0; f < 90; ++f) {
        solver.step(1.0f / 60.0f);
    }
    const Vec3 p1 = solver.get_body_pos(1);
    XPBD_CHECK(is_finite_vec3(p1), "Self-colliding RoundedBox finite");
    XPBD_CHECK(p1.y >= 0.5f + 0.05f + 0.04f - 0.015f, "Upper RoundedBox rests atop lower RoundedBox via Broadphase");
}

void test_shape_local_quat_radial_contacts() {
    auto run_orient_scene = [&](SimdBackend backend, Vec3 &out_b0, Vec3 &out_b1, Vec3 &out_b2) {
        XPBDSolver solver;
        SimSettings cfg;
        cfg.backend = backend;
        cfg.substeps = 8;
        cfg.solver_iterations = 2;
        cfg.gravity = {0.0f, 0.0f, 0.0f};
        cfg.enable_self_collision = true;
        solver.set_settings(cfg);
        solver.allocate_bodies(3);

        // b0: wide along X (he.x=0.14), thin along Z (he.z=0.015), rotated +90 deg around Y via shape_local_quat
        // -> now thin (0.015) along World X, wide (0.14) along World Z!
        RigidBodyDesc b0;
        b0.mode = BodyMode::DYNAMIC;
        b0.shape_type = BodyShapeType::SHAPE_ROUNDED_BOX;
        b0.pos = {0.0f, 0.5f, 0.0f};
        b0.quat = Quat::identity();
        b0.shape_local_quat = quat_from_axis_angle({0.0f, 1.0f, 0.0f}, kPi * 0.5f);
        b0.mass = 0.5f;
        b0.box_half_extents = {0.14f, 0.08f, 0.015f};
        b0.corner_radius = 0.005f;
        b0.linear_drag = 3.0f;
        b0.angular_drag = 5.0f;
        solver.set_body(0, b0);

        // b1: identical radial panel overlapping b0 in World X slightly (+0.025m), testing Broadphase with shape_local_quat
        RigidBodyDesc b1 = b0;
        b1.pos = {0.024f, 0.5f, 0.0f};
        b1.vel = {0.0f, 0.0f, 0.0f};
        solver.set_body(1, b1);

        // b2: panel lying rotated 90 deg around X via shape_local_quat so he.y (0.08) becomes horizontal Z and he.z (0.015) becomes vertical Y
        RigidBodyDesc b2;
        b2.mode = BodyMode::DYNAMIC;
        b2.shape_type = BodyShapeType::SHAPE_ROUNDED_BOX;
        b2.pos = {1.0f, 0.01f, 0.0f};
        b2.quat = Quat::identity();
        b2.shape_local_quat = quat_from_axis_angle({1.0f, 0.0f, 0.0f}, kPi * 0.5f);
        b2.mass = 0.5f;
        b2.box_half_extents = {0.08f, 0.08f, 0.015f};
        b2.corner_radius = 0.005f;
        b2.linear_drag = 3.0f;
        b2.angular_drag = 5.0f;
        solver.set_body(2, b2);

        // Sphere pushing b0 along +X from -0.06 (radius 0.05 -> surface at x=-0.01);
        // without shape_local_quat, b0 would extend to x=-0.14 (deep overlap -> pushed to +0.13);
        // with shape_local_quat, b0 thin edge is at -0.015 -> pushed gently only to x ~= +0.005!
        ColliderData sph;
        sph.shape_type = ColliderShapeType::COL_SPHERE;
        sph.pos = {-0.06f, 0.5f, 0.0f};
        sph.radius = 0.05f;

        ColliderData plane;
        plane.shape_type = ColliderShapeType::COL_PLANE;
        plane.pos = {0.0f, 0.0f, 0.0f};

        solver.set_colliders({sph, plane});
        solver.compile_topology(false);

        for (int f = 0; f < 45; ++f) {
            solver.step(1.0f / 60.0f);
        }
        out_b0 = solver.get_body_pos(0);
        out_b1 = solver.get_body_pos(1);
        out_b2 = solver.get_body_pos(2);
    };

    Vec3 sc0, sc1, sc2, ss0, ss1, ss2, av0, av1, av2;
    run_orient_scene(SimdBackend::SCALAR, sc0, sc1, sc2);
    run_orient_scene(SimdBackend::SSE42, ss0, ss1, ss2);
    run_orient_scene(SimdBackend::AVX2, av0, av1, av2);

    std::printf("  ShapeLocalQuat positions: b0.x=%.4f b1.x=%.4f b2.y=%.4f\n", av0.x, av1.x, av2.y);
    XPBD_CHECK(is_finite_vec3(av0) && av0.x > 0.002f && av0.x < 0.040f, "Rotated thin panel uses Z half-extent along X (not wide X=0.14)");
    XPBD_CHECK(av1.x >= av0.x + 0.025f, "Broadphase self-collision separates two shape_local_quat panels cleanly");
    XPBD_CHECK(av2.y > 0.010f && av2.y < 0.030f, "Rotated floor panel rests on thin Z=0.015 extent (not 0.08)");
    XPBD_CHECK(length(sc0 - ss0) < 1e-4f && length(sc0 - av0) < 1e-4f, "Scalar == SSE4.2 == AVX2 with shape_local_quat");
}

void test_multichunk_kinematic_monotonic() {
    auto run_chain = [&](bool single_large_step) -> Vec3 {
        XPBDSolver solver;
        SimSettings cfg;
        cfg.backend = SimdBackend::AVX2;
        cfg.step_mode = StepMode::VARIABLE_SUBSTEPS;
        cfg.substeps = 6;
        cfg.solver_iterations = 2;
        cfg.gravity = {0.0f, -9.8f, 0.0f};
        solver.set_settings(cfg);
        solver.allocate_bodies(2);

        RigidBodyDesc root;
        root.mode = BodyMode::KINEMATIC;
        root.pos = {0.0f, 1.5f, 0.0f};
        root.radius = 0.03f;
        root.half_length = 0.05f;
        solver.set_body(0, root);

        RigidBodyDesc dyn;
        dyn.mode = BodyMode::DYNAMIC;
        dyn.pos = {0.0f, 1.3f, 0.0f};
        dyn.mass = 0.4f;
        dyn.radius = 0.03f;
        dyn.half_length = 0.07f;
        dyn.linear_drag = 2.0f;
        dyn.angular_drag = 3.0f;
        solver.set_body(1, dyn);

        solver.add_positional_joint({0, 1, {0.0f, -0.1f, 0.0f}, {0.0f, 0.1f, 0.0f}, 0.0f, 4.0f});
        solver.add_pose_drive({0, 1, Quat::identity(), 0.02f, 4.0f});
        solver.compile_topology();

        if (single_large_step) {
            // 0.045s triggers 3 chunks inside step()
            solver.set_kinematic_target(0, {0.045f, 1.5f, 0.0f}, Quat::identity(), 0.045f);
            solver.step(0.045f);
        } else {
            for (int c = 1; c <= 3; ++c) {
                solver.set_kinematic_target(0, {0.015f * c, 1.5f, 0.0f}, Quat::identity(), 0.015f);
                solver.step(0.015f);
            }
        }
        return solver.get_body_pos(1);
    };

    const Vec3 p_chunked = run_chain(true);
    const Vec3 p_smooth = run_chain(false);
    const float diff = length(p_chunked - p_smooth);
    std::printf("  Multi-chunk vs smooth 3x15ms kinematic diff: %.5f m\n", diff);
    XPBD_CHECK(is_finite_vec3(p_chunked) && diff < 0.008f, "Multi-chunk dt=45ms matches 3x15ms monotonic kinematic trajectory");
}

void test_contact_no_phantom_depenetration_pop() {
    XPBDSolver solver;
    SimSettings cfg;
    cfg.backend = SimdBackend::AVX2;
    cfg.substeps = 8;
    cfg.solver_iterations = 2;
    cfg.gravity = {0.0f, 0.0f, 0.0f};
    solver.set_settings(cfg);
    solver.allocate_bodies(1);

    // 5mm overlap into top of collider box (top at y = 0.25 + 0.08 = 0.33, body center at y = 0.365, r = 0.04 -> bottom at 0.325)
    RigidBodyDesc b;
    b.mode = BodyMode::DYNAMIC;
    b.shape_type = BodyShapeType::SHAPE_SPHERE;
    b.pos = {0.0f, 0.365f, 0.0f};
    b.mass = 0.25f;
    b.radius = 0.04f;
    b.restitution = 0.0f;
    b.friction = 0.2f;
    b.linear_drag = 0.0f;
    solver.set_body(0, b);

    ColliderData box;
    box.shape_type = ColliderShapeType::COL_ROUNDED_BOX;
    box.pos = {0.0f, 0.25f, 0.0f};
    box.half_extents = {0.20f, 0.08f, 0.20f};
    box.corner_radius = 0.02f;
    box.restitution = 0.0f;
    box.friction = 0.2f;
    solver.set_colliders({box});
    solver.compile_topology();

    solver.step(1.0f / 60.0f);
    const Vec3 p_after = solver.get_body_pos(0);
    const float vy_after = solver.get_bodies().vel_y[0];
    std::printf("  Zero-restitution 5mm overlap depenetration: y=%.5f vy=%.5f m/s\n", p_after.y, vy_after);
    XPBD_CHECK(p_after.y >= 0.369f, "Position resolved out of collider (y >= 0.369)");
    XPBD_CHECK(std::abs(vy_after) < 0.15f, "Phantom depenetration launch velocity cancelled (|vy| < 0.15 m/s)");

    for (int f = 0; f < 30; ++f) {
        solver.step(1.0f / 60.0f);
    }
    XPBD_CHECK(solver.get_body_pos(0).y < 0.375f, "Zero-restitution body stays resting without bouncing off");
}

void test_self_collision_2hop_and_cloth_link_exclusions() {
    XPBDSolver solver;
    SimSettings cfg;
    cfg.backend = SimdBackend::AVX2;
    cfg.substeps = 8;
    cfg.solver_iterations = 2;
    cfg.gravity = {0.0f, -9.8f, 0.0f};
    cfg.enable_self_collision = true;
    solver.set_settings(cfg);

    // 2 closely spaced 4-body chains (0.028m apart, capsule r=0.03m, seg=0.025m -> both 2-hop and cloth links overlap geometrically!)
    solver.allocate_bodies(8);
    for (int c = 0; c < 2; ++c) {
        const float x = c == 0 ? -0.014f : 0.014f;
        const int base = c * 4;
        RigidBodyDesc root;
        root.mode = BodyMode::KINEMATIC;
        root.pos = {x, 1.0f, 0.0f};
        root.radius = 0.03f;
        root.half_length = 0.01f;
        solver.set_body(base, root);

        for (int s = 1; s < 4; ++s) {
            RigidBodyDesc d;
            d.mode = BodyMode::DYNAMIC;
            d.pos = {x, 1.0f - s * 0.025f, 0.0f};
            d.mass = 0.35f;
            d.radius = 0.03f;
            d.half_length = 0.01f;
            d.linear_drag = 2.5f;
            d.angular_drag = 5.0f;
            solver.set_body(base + s, d);
            solver.add_positional_joint({base + s - 1, base + s, {0.0f, -0.0125f, 0.0f}, {0.0f, 0.0125f, 0.0f}, 0.0f, 5.0f});
            solver.add_pose_drive({base + s - 1, base + s, Quat::identity(), 0.05f, 5.0f});
        }
    }
    // Cloth weft + diagonal shear links with compress_compliance >= 0 (automatically excluded from self-collision)
    for (int s = 1; s < 4; ++s) {
        solver.add_distance_constraint({s, 4 + s, {0, 0, 0}, {0, 0, 0}, 0.028f, 0.0004f, 0.15f});
        if (s + 1 < 4) {
            solver.add_distance_constraint({s, 4 + s + 1, {0, 0, 0}, {0, 0, 0}, 0.038f, 0.004f, 0.024f});
            solver.add_distance_constraint({s + 1, 4 + s, {0, 0, 0}, {0, 0, 0}, 0.038f, 0.004f, 0.024f});
        }
    }
    // Kinematic root 0 <-> 4 also has radius overlap in this tight spacing test -> exclude initial overlaps as in Simulator3D
    solver.compile_topology(true);

    for (int f = 0; f < 90; ++f) {
        solver.step(1.0f / 60.0f);
    }
    XPBD_CHECK(solver.get_stats().active_contacts == 0, "2-hop chain neighbors & cloth links produce 0 self-collision jitter contacts");
    float max_deg = 0.0f;
    Quat prev_q[8];
    for (int i = 0; i < 8; ++i) prev_q[i] = solver.get_body_quat(i);
    for (int f = 0; f < 30; ++f) {
        solver.step(1.0f / 60.0f);
        for (int i = 0; i < 8; ++i) {
            Quat q = solver.get_body_quat(i);
            max_deg = std::max(max_deg, quat_angle_diff(prev_q[i], q) * kRadToDeg);
            prev_q[i] = q;
        }
    }
    XPBD_CHECK(max_deg < 0.05f, "2-hop + cloth-linked self-collision chain settled with zero jitter (< 0.05 deg/f)");
}

void test_parallel_capsule_self_collision_quiet() {
    XPBDSolver solver;
    SimSettings cfg;
    cfg.backend = SimdBackend::AVX2;
    cfg.substeps = 8;
    cfg.solver_iterations = 2;
    cfg.gravity = {0.0f, -9.8f, 0.0f};
    cfg.enable_self_collision = true;
    cfg.contact_compliance = 0.0001f;
    solver.set_settings(cfg);

    const int chain_len = 10;
    const float seg_len = 0.035f;
    const float rad = 0.014f;
    solver.allocate_bodies(chain_len * 2);

    for (int c = 0; c < 2; ++c) {
        const float x = (c == 0) ? -0.012f : 0.012f; // 0.024m apart < 2*r (0.028m)
        const int base = c * chain_len;

        RigidBodyDesc root;
        root.mode = BodyMode::KINEMATIC;
        root.pos = {x, 1.5f, 0.0f};
        root.radius = rad;
        root.half_length = std::max(0.0f, seg_len * 0.5f - rad);
        solver.set_body(base, root);

        for (int b = 1; b < chain_len; ++b) {
            RigidBodyDesc d;
            d.mode = BodyMode::DYNAMIC;
            d.pos = {x, 1.5f - b * seg_len, 0.0f};
            d.mass = 0.25f;
            d.radius = rad;
            d.half_length = std::max(0.0f, seg_len * 0.5f - rad);
            d.linear_drag = 2.4f;
            d.angular_drag = 5.5f;
            d.friction = 0.2f;
            solver.set_body(base + b, d);

            solver.add_positional_joint({base + b - 1, base + b, {0.0f, -seg_len * 0.5f, 0.0f}, {0.0f, seg_len * 0.5f, 0.0f}, 0.0f, 6.0f});
            AngularLimitDesc al;
            al.body_a = base + b - 1;
            al.body_b = base + b;
            al.joint_type = JointType::JOINT_SWING_TWIST;
            al.swing_x = 55.0f * kDegToRad;
            al.swing_z = 55.0f * kDegToRad;
            al.twist_min = -15.0f * kDegToRad;
            al.twist_max = 15.0f * kDegToRad;
            solver.add_angular_limit(al);
            solver.add_pose_drive({base + b - 1, base + b, Quat::identity(), 0.2f, 6.0f});
        }
    }
    solver.compile_topology(false);

    for (int f = 0; f < 120; ++f) {
        solver.step(1.0f / 60.0f);
    }

    std::vector<Quat> prev_q(chain_len * 2);
    for (int i = 0; i < chain_len * 2; ++i) {
        prev_q[static_cast<size_t>(i)] = solver.get_body_quat(i);
    }
    double sum_deg = 0.0;
    float max_deg = 0.0f;
    const int measure_frames = 60;
    int dyn_count = 0;
    for (int f = 0; f < measure_frames; ++f) {
        solver.step(1.0f / 60.0f);
        for (int c = 0; c < 2; ++c) {
            for (int b = 1; b < chain_len; ++b) {
                const int idx = c * chain_len + b;
                const Quat cq = solver.get_body_quat(idx);
                const float deg = quat_angle_diff(prev_q[static_cast<size_t>(idx)], cq) * kRadToDeg;
                sum_deg += deg;
                max_deg = std::max(max_deg, deg);
                prev_q[static_cast<size_t>(idx)] = cq;
                ++dyn_count;
            }
        }
    }
    const float avg_deg = static_cast<float>(sum_deg / std::max(1, dyn_count));
    const float tip_sep = length(solver.get_body_pos(chain_len - 1) - solver.get_body_pos(2 * chain_len - 1));
    std::printf("Parallel Capsule Self-Col Jitter: avg=%.4f max=%.4f deg/f | tip_sep=%.4f m | contacts=%d\n",
        avg_deg, max_deg, tip_sep, solver.get_stats().active_contacts);
    XPBD_CHECK(avg_deg < 0.06f && max_deg < 0.20f, "Parallel hanging capsule self-collision quiet (< 0.06 avg, < 0.20 max deg/f)");
    XPBD_CHECK(tip_sep >= 0.026f, "Parallel capsule chains separated cleanly without collapsing (sep >= 0.026 m)");
}

void test_intergroup_skirt_tie_hair_no_passthrough() {
    // Part A: Tie RoundedBox (L16) & Hair Capsule (L4) pushed into wider Skirt RoundedBox (L8) without corner overlap
    {
        XPBDSolver solver;
        SimSettings cfg;
        cfg.backend = SimdBackend::AVX2;
        cfg.substeps = 8;
        cfg.solver_iterations = 2;
        cfg.gravity = {0.0f, -9.8f, 0.0f};
        cfg.enable_self_collision = true;
        cfg.contact_compliance = 0.0001f;
        solver.set_settings(cfg);
        solver.allocate_bodies(6);

        // 0: Skirt kinematic anchor, 1: Skirt panel (wide in X=0.18, short in Y=0.08 so Tie corners never overlap Skirt)
        RigidBodyDesc sk_root;
        sk_root.mode = BodyMode::KINEMATIC;
        sk_root.pos = {0.0f, 1.12f, 0.0f};
        sk_root.collision_layer = 8u;
        sk_root.collision_mask = 21u;
        solver.set_body(0, sk_root);

        RigidBodyDesc sk_body;
        sk_body.mode = BodyMode::DYNAMIC;
        sk_body.shape_type = BodyShapeType::SHAPE_ROUNDED_BOX;
        sk_body.pos = {0.0f, 1.00f, 0.0f};
        sk_body.mass = 0.35f;
        sk_body.box_half_extents = {0.09f, 0.04f, 0.014f};
        sk_body.corner_radius = 0.005f;
        sk_body.linear_drag = 2.0f;
        sk_body.angular_drag = 4.0f;
        sk_body.collision_layer = 8u;
        sk_body.collision_mask = 21u;
        solver.set_body(1, sk_body);
        solver.add_positional_joint({0, 1, {0.0f, 0.0f, 0.0f}, {0.0f, 0.12f, 0.0f}, 0.0f, 5.0f});
        solver.add_pose_drive({0, 1, Quat::identity(), 0.05f, 5.0f});

        // 2: Tie root, 3: Tie RoundedBox (narrow in X=0.06, tall in Y=0.24)
        RigidBodyDesc tie_root;
        tie_root.mode = BodyMode::KINEMATIC;
        tie_root.pos = {0.0f, 1.14f, 0.04f};
        tie_root.collision_layer = 16u;
        tie_root.collision_mask = 31u;
        solver.set_body(2, tie_root);

        RigidBodyDesc tie_body;
        tie_body.mode = BodyMode::DYNAMIC;
        tie_body.shape_type = BodyShapeType::SHAPE_ROUNDED_BOX;
        tie_body.pos = {0.0f, 1.00f, 0.04f};
        tie_body.mass = 0.25f;
        tie_body.box_half_extents = {0.03f, 0.12f, 0.010f};
        tie_body.corner_radius = 0.004f;
        tie_body.linear_drag = 2.0f;
        tie_body.angular_drag = 4.0f;
        tie_body.collision_layer = 16u;
        tie_body.collision_mask = 31u;
        solver.set_body(3, tie_body);
        solver.add_positional_joint({2, 3, {0.0f, 0.0f, 0.0f}, {0.0f, 0.14f, 0.0f}, 0.0f, 5.0f});

        // 4: Hair root, 5: Hair Capsule offset in X so Tie & Hair both test Skirt independently
        RigidBodyDesc hair_root;
        hair_root.mode = BodyMode::KINEMATIC;
        hair_root.pos = {0.06f, 1.15f, 0.05f};
        hair_root.collision_layer = 4u;
        hair_root.collision_mask = 29u;
        solver.set_body(4, hair_root);

        RigidBodyDesc hair_body;
        hair_body.mode = BodyMode::DYNAMIC;
        hair_body.shape_type = BodyShapeType::SHAPE_CAPSULE;
        hair_body.pos = {0.06f, 1.00f, 0.05f};
        hair_body.mass = 0.25f;
        hair_body.radius = 0.018f;
        hair_body.half_length = 0.05f;
        hair_body.linear_drag = 2.0f;
        hair_body.angular_drag = 4.0f;
        hair_body.collision_layer = 4u;
        hair_body.collision_mask = 29u;
        solver.set_body(5, hair_body);
        solver.add_positional_joint({4, 5, {0.0f, 0.0f, 0.0f}, {0.0f, 0.15f, 0.0f}, 0.0f, 5.0f});

        solver.compile_topology(true);

        // Drive Tie (-Z) into cornerless center of Skirt
        solver.set_grab(3, {0.0f, 0.0f, 0.0f}, {0.0f, 1.00f, -0.06f}, 0.002f, 4.0f);
        for (int f = 0; f < 45; ++f) {
            solver.step(1.0f / 60.0f);
        }
        const Vec3 tie_p = solver.get_body_pos(3);
        const Vec3 sk_p = solver.get_body_pos(1);
        std::printf("  InterGroup Tie->Skirt: tie.z=%.4f sk.z=%.4f (dz=%.4f)\n", tie_p.z, sk_p.z, tie_p.z - sk_p.z);
        XPBD_CHECK(tie_p.z > sk_p.z + 0.012f, "Cornerless Tie RoundedBox stays in front of Skirt RoundedBox");
        XPBD_CHECK(sk_p.z < -0.002f, "Tie contact pushes dynamic Skirt backward");

        // Now release Tie and drive Hair (-Z) against Skirt
        solver.clear_grab();
        solver.set_grab(5, {0.0f, 0.0f, 0.0f}, {0.06f, 1.00f, -0.06f}, 0.002f, 4.0f);
        for (int f = 0; f < 45; ++f) {
            solver.step(1.0f / 60.0f);
        }
        const Vec3 hair_p = solver.get_body_pos(5);
        const Vec3 sk_p2 = solver.get_body_pos(1);
        std::printf("  InterGroup Hair->Skirt: hair.z=%.4f sk.z=%.4f (dz=%.4f)\n", hair_p.z, sk_p2.z, hair_p.z - sk_p2.z);
        XPBD_CHECK(hair_p.z > sk_p2.z + 0.014f, "Hair Capsule stays outside Skirt RoundedBox");
    }

    // Part B: Hair Capsule (L4) driven across Tie RoundedBox (L16)
    {
        XPBDSolver solver;
        SimSettings cfg;
        cfg.backend = SimdBackend::AVX2;
        cfg.substeps = 8;
        cfg.solver_iterations = 2;
        cfg.gravity = {0.0f, -9.8f, 0.0f};
        cfg.enable_self_collision = true;
        cfg.contact_compliance = 0.0001f;
        solver.set_settings(cfg);
        solver.allocate_bodies(4);

        RigidBodyDesc tie_root;
        tie_root.mode = BodyMode::KINEMATIC;
        tie_root.pos = {0.0f, 1.15f, 0.06f};
        tie_root.collision_layer = 16u;
        tie_root.collision_mask = 31u;
        solver.set_body(0, tie_root);

        RigidBodyDesc tie_body;
        tie_body.mode = BodyMode::DYNAMIC;
        tie_body.shape_type = BodyShapeType::SHAPE_ROUNDED_BOX;
        tie_body.pos = {0.0f, 1.00f, 0.06f};
        tie_body.mass = 0.25f;
        tie_body.box_half_extents = {0.026f, 0.06f, 0.010f};
        tie_body.corner_radius = 0.004f;
        tie_body.linear_drag = 2.0f;
        tie_body.angular_drag = 4.0f;
        tie_body.collision_layer = 16u;
        tie_body.collision_mask = 31u;
        solver.set_body(1, tie_body);
        solver.add_positional_joint({0, 1, {0.0f, 0.0f, 0.0f}, {0.0f, 0.15f, 0.0f}, 0.0f, 5.0f});
        solver.add_pose_drive({0, 1, Quat::identity(), 0.03f, 5.0f});

        RigidBodyDesc hair_root;
        hair_root.mode = BodyMode::KINEMATIC;
        hair_root.pos = {-0.05f, 1.15f, 0.06f};
        hair_root.collision_layer = 4u;
        hair_root.collision_mask = 29u;
        solver.set_body(2, hair_root);

        RigidBodyDesc hair_body;
        hair_body.mode = BodyMode::DYNAMIC;
        hair_body.shape_type = BodyShapeType::SHAPE_CAPSULE;
        hair_body.pos = {-0.05f, 1.00f, 0.06f};
        hair_body.mass = 0.25f;
        hair_body.radius = 0.018f;
        hair_body.half_length = 0.06f;
        hair_body.linear_drag = 2.0f;
        hair_body.angular_drag = 4.0f;
        hair_body.collision_layer = 4u;
        hair_body.collision_mask = 29u;
        solver.set_body(3, hair_body);
        solver.add_positional_joint({2, 3, {0.0f, 0.0f, 0.0f}, {0.0f, 0.15f, 0.0f}, 0.0f, 5.0f});

        solver.compile_topology(true);
        solver.set_grab(3, {0.0f, 0.0f, 0.0f}, {0.05f, 1.00f, 0.06f}, 0.002f, 4.0f);
        for (int f = 0; f < 45; ++f) {
            solver.step(1.0f / 60.0f);
        }
        const Vec3 tie_p = solver.get_body_pos(1);
        const Vec3 hair_p = solver.get_body_pos(3);
        std::printf("  InterGroup Hair->Tie: hair.x=%.4f tie.x=%.4f\n", hair_p.x, tie_p.x);
        XPBD_CHECK(tie_p.x > 0.008f, "Hair Capsule deflects Tie RoundedBox smoothly");
        XPBD_CHECK(hair_p.x < tie_p.x, "Hair Capsule does not pass through Tie RoundedBox");
    }

    // Part C: Fast Thin-Panel Swept CCD (Hair capsule at vel.z=-9.0 m/s vs 16mm Skirt panel at z=0)
    {
        XPBDSolver solver;
        SimSettings cfg;
        cfg.backend = SimdBackend::AVX2;
        cfg.substeps = 4;
        cfg.solver_iterations = 2;
        cfg.gravity = {0.0f, -9.8f, 0.0f};
        cfg.enable_self_collision = true;
        cfg.contact_compliance = 0.0f;
        solver.set_settings(cfg);
        solver.allocate_bodies(3);

        RigidBodyDesc skirt_root;
        skirt_root.mode = BodyMode::KINEMATIC;
        skirt_root.pos = {0.0f, 1.30f, 0.0f};
        skirt_root.collision_layer = 8u;
        skirt_root.collision_mask = 21u;
        solver.set_body(0, skirt_root);

        RigidBodyDesc skirt_body;
        skirt_body.mode = BodyMode::DYNAMIC;
        skirt_body.shape_type = BodyShapeType::SHAPE_ROUNDED_BOX;
        skirt_body.pos = {0.0f, 1.00f, 0.0f};
        skirt_body.mass = 0.6f;
        skirt_body.box_half_extents = {0.08f, 0.12f, 0.008f};
        skirt_body.corner_radius = 0.002f;
        skirt_body.linear_drag = 2.0f;
        skirt_body.angular_drag = 4.0f;
        skirt_body.collision_layer = 8u;
        skirt_body.collision_mask = 21u;
        solver.set_body(1, skirt_body);
        solver.add_positional_joint({0, 1, {0.0f, 0.0f, 0.0f}, {0.0f, 0.30f, 0.0f}, 0.0f, 4.0f});
        solver.add_pose_drive({0, 1, Quat::identity(), 0.03f, 4.0f});

        RigidBodyDesc hair_body;
        hair_body.mode = BodyMode::DYNAMIC;
        hair_body.shape_type = BodyShapeType::SHAPE_CAPSULE;
        hair_body.pos = {0.0f, 1.00f, 0.028f};
        hair_body.vel = {0.0f, 0.0f, -9.0f};
        hair_body.mass = 0.25f;
        hair_body.radius = 0.014f;
        hair_body.half_length = 0.04f;
        hair_body.linear_drag = 1.5f;
        hair_body.angular_drag = 3.0f;
        hair_body.gravity_scale = 0.0f;
        hair_body.collision_layer = 4u;
        hair_body.collision_mask = 29u;
        solver.set_body(2, hair_body);

        solver.compile_topology(true);
        for (int f = 0; f < 20; ++f) {
            solver.step(1.0f / 60.0f);
        }
        const Vec3 skirt_p = solver.get_body_pos(1);
        const Vec3 hair_p = solver.get_body_pos(2);
        std::printf("  InterGroup FastCCD Hair->Skirt: hair.z=%.4f skirt.z=%.4f (dz=%.4f)\n", hair_p.z, skirt_p.z, hair_p.z - skirt_p.z);
        XPBD_CHECK(hair_p.z > skirt_p.z + 0.012f, "Fast Hair Capsule does not tunnel through 16mm Skirt panel");
    }
}

void test_anisotropic_cloth_aerodynamics_and_wind_phase() {
    std::printf("[Test] Anisotropic Cloth Aerodynamics & Wind Phase (Scalar/SSE4.2/AVX2/AVX-512)\n");
    const SimdBackend backends[] = {
        SimdBackend::SCALAR,
        SimdBackend::SSE42,
        SimdBackend::AVX2,
        SimdBackend::AVX512,
    };
    const CpuFeatures cpu = detect_cpu_features();
    for (SimdBackend b : backends) {
        if (b == SimdBackend::AVX2 && !cpu.has_avx2) continue;
        if (b == SimdBackend::AVX512 && !cpu.has_avx512_usable) continue;

        XPBDSolver solver;
        SimSettings s;
        s.backend = b;
        s.substeps = 4;
        s.gravity = {0.0f, 0.0f, -9.8f};
        solver.set_settings(s);
        solver.allocate_bodies(3);

        RigidBodyDesc base;
        base.mode = BodyMode::DYNAMIC;
        base.shape_type = BodyShapeType::SHAPE_ROUNDED_BOX;
        base.mass = 0.5f;
        base.box_half_extents = {0.1f, 0.1f, 0.01f};
        base.gravity_scale = 1.0f;
        base.linear_drag = 0.0f;

        // Body 0: aero_drag = 0 (freefall reference)
        base.pos = {0.0f, 0.0f, 2.0f};
        base.shape_local_quat = Quat::identity();
        solver.set_body(0, base);

        // Body 1: horizontal cloth panel (+Z normal along gravity -> maximal air cushion)
        base.pos = {1.0f, 0.0f, 2.0f};
        base.shape_local_quat = Quat::identity();
        solver.set_body(1, base);
        solver.set_body_aero(1, 5.0f, 0.0f, 0.0f);

        // Body 2: vertical knife-edge panel (local +Z rotated 90 deg to +X -> minimal Z air drag)
        base.pos = {2.0f, 0.0f, 2.0f};
        base.shape_local_quat = {0.0f, 0.70710678f, 0.0f, 0.70710678f};
        solver.set_body(2, base);
        solver.set_body_aero(2, 5.0f, 0.0f, 0.0f);

        solver.compile_topology(false);
        for (int f = 0; f < 30; ++f) {
            solver.step(1.0f / 60.0f);
        }
        const float drop_free = 2.0f - solver.get_body_pos(0).z;
        const float drop_flat = 2.0f - solver.get_body_pos(1).z;
        const float drop_edge = 2.0f - solver.get_body_pos(2).z;
        XPBD_CHECK(drop_flat < drop_edge * 0.65f, "Normal-facing cloth panel slows significantly vs edge-on panel");
        XPBD_CHECK(std::abs(drop_edge - drop_free) < 0.02f, "Edge-on cloth panel slides cleanly without normal drag");
    }

    // Wind phase independence test
    {
        XPBDSolver solver;
        SimSettings s;
        s.backend = SimdBackend::AVX2;
        s.substeps = 4;
        s.gravity = {0.0f, 0.0f, 0.0f};
        s.wind_direction = {1.0f, 0.0f, 0.0f};
        s.wind_strength = 6.0f;
        s.wind_turbulence = 1.0f;
        s.wind_frequency = 4.0f;
        solver.set_settings(s);
        solver.allocate_bodies(2);

        RigidBodyDesc bd;
        bd.mode = BodyMode::DYNAMIC;
        bd.wind_scale = 1.0f;
        bd.pos = {0.0f, 0.0f, 1.0f};
        solver.set_body(0, bd);
        solver.set_body(1, bd);
        solver.set_body_aero(0, 1.5f, 0.4f, 0.0f);
        solver.set_body_aero(1, 1.5f, 0.4f, 3.14159f);
        solver.compile_topology(false);
        for (int f = 0; f < 25; ++f) {
            solver.step(1.0f / 60.0f);
        }
        const float dx = std::abs(solver.get_body_pos(0).x - solver.get_body_pos(1).x);
        const float dy = std::abs(solver.get_body_pos(0).y - solver.get_body_pos(1).y);
        XPBD_CHECK(dx > 0.01f && dy > 0.005f, "Out-of-phase wind & cross-gust diverge neighboring strands organically");
    }
}

void test_multi_grab_falloff() {
    std::printf("[Test] Multi-Body Proportional Soft Grab\n");
    XPBDSolver solver;
    SimSettings cfg;
    cfg.backend = SimdBackend::AVX2;
    cfg.substeps = 4;
    cfg.gravity = {0.0f, 0.0f, 0.0f};
    solver.set_settings(cfg);
    solver.allocate_bodies(3);

    for (int i = 0; i < 3; ++i) {
        RigidBodyDesc bd;
        bd.mode = BodyMode::DYNAMIC;
        bd.pos = {0.0f, 0.1f * i, 1.0f};
        bd.mass = 0.5f;
        bd.linear_drag = 3.0f;
        solver.set_body(i, bd);
    }
    solver.compile_topology(false);

    std::vector<GrabConstraint> items(3);
    const float w[3] = {1.0f, 0.5f, 0.1f};
    const float comps[3] = {0.0004f, 0.0016f, 0.04f};
    for (int i = 0; i < 3; ++i) {
        items[i].body_idx = i;
        items[i].local_anchor = {0.0f, 0.0f, 0.0f};
        items[i].world_target = {0.4f * w[i], 0.1f * i, 1.0f};
        items[i].compliance = comps[i];
        items[i].damping = 8.0f * w[i];
    }
    solver.set_grab_multi(items);
    XPBD_CHECK(solver.is_grab_active() && solver.get_grab_count() == 3, "Multi-grab active count == 3");

    for (int f = 0; f < 30; ++f) {
        if (f == 15) {
            solver.update_grab_targets_multi({
                {0.5f, 0.0f, 1.0f},
                {0.25f, 0.1f, 1.0f},
                {0.05f, 0.2f, 1.0f},
            });
        }
        solver.step(1.0f / 60.0f);
    }

    const float x0 = solver.get_body_pos(0).x;
    const float x1 = solver.get_body_pos(1).x;
    const float x2 = solver.get_body_pos(2).x;
    const Vec3 a1 = solver.get_grab_anchor_world_at(1);
    XPBD_CHECK(x0 > x1 && x1 > x2 && x2 > 0.005f, "Proportional grab moves bodies monotonically by falloff weight");
    XPBD_CHECK(std::abs(a1.x - x1) < 1e-4f, "get_grab_anchor_world_at returns accurate anchor");

    solver.clear_grab();
    XPBD_CHECK(!solver.is_grab_active() && solver.get_grab_count() == 0, "Multi-grab clears cleanly");
}

void test_cloth_solver_core_and_bench() {
    std::printf("[Test] XPBDClothSolver: Dihedral Pleat, LRA Tether, SDF Colliders, Multi-Shell & Deform\n");

    // 1. Dihedral Rest-Angle Recovery (90 deg folded pleat under zero gravity)
    {
        XPBDClothSolver cs;
        ClothSimSettings cfg;
        cfg.substeps = 6;
        cfg.solver_iterations = 4;
        cfg.gravity = {0.0f, 0.0f, 0.0f};
        cfg.damping = 4.0f;
        cfg.global_stretch_compliance = 0.0f;
        cfg.global_bend_compliance = 0.08f;
        cfg.enable_self_collision = 0;
        cs.set_settings(cfg);

        // Edge (0, 1) along X; vertex 2 at (0,1,0), vertex 3 bent 90 deg upward at (0,0,1)
        const float pos[12] = {
            0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 1.0f,
        };
        const float im[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        cs.set_particles(4, pos, im);
        const int32_t tris[6] = {0, 1, 2, 1, 0, 3};
        cs.set_triangles(tris, 2);
        const ClothStretchDesc stretches[5] = {
            {0, 1, 1.0f, 0.0f, 0.0f},
            {0, 2, 1.0f, 0.0f, 0.0f},
            {1, 2, std::sqrt(2.0f), 0.0f, 0.0f},
            {0, 3, 1.0f, 0.0f, 0.0f},
            {1, 3, std::sqrt(2.0f), 0.0f, 0.0f},
        };
        cs.set_stretch_constraints(stretches, 5);
        ClothBendDesc bd{0, 1, 2, 3, -100.0f, 0.08f};
        cs.set_bend_constraints(&bd, 1);
        cs.compile_topology();

        // Perturb vertex 3 toward flat (-Y)
        const float pert_pos[12] = {
            0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f,
            0.0f, -0.7f, 0.714f,
        };
        // Re-snap by setting reference targets? Only kinematic use targets; directly test recovery by applying wind then letting settle
        cfg.wind_direction = {0.0f, -1.0f, 0.0f};
        cfg.wind_strength = 12.0f;
        cs.set_settings(cfg);
        for (int f = 0; f < 30; ++f) cs.step(1.0f / 60.0f);
        const float displaced_y = cs.get_particle_pos(3).y;
        XPBD_CHECK(displaced_y < -0.05f, "Wind pushes hinged pleat flap");

        cfg.wind_strength = 0.0f;
        cs.set_settings(cfg);
        for (int f = 0; f < 90; ++f) cs.step(1.0f / 60.0f);
        const Vec3 rec = cs.get_particle_pos(3);
        XPBD_CHECK(std::abs(rec.z - 1.0f) < 0.05f && std::abs(rec.y) < 0.1f, "Dihedral bend restores 90-deg fold angle");
        (void)pert_pos;
    }

    // 2. LRA Tether under 10g acceleration + Capsule/RoundedBox SDF collision + Deform Rigidity
    {
        XPBDClothSolver cs;
        ClothSimSettings cfg;
        cfg.substeps = 6;
        cfg.solver_iterations = 3;
        cfg.gravity = {0.0f, 0.0f, -98.0f}; // 10g!
        cfg.global_stretch_compliance = 0.005f;
        cfg.global_bend_compliance = 0.002f;
        cfg.collision_thickness = 0.01f;
        cfg.enable_self_collision = 1;
        cfg.self_collision_radius = 0.015f;
        cs.set_settings(cfg);

        // 5x5 cloth sheet at Z=1.0
        constexpr int N = 5;
        std::vector<float> pos(N * N * 3);
        std::vector<float> im(N * N, 1.0f);
        for (int y = 0; y < N; ++y) {
            for (int x = 0; x < N; ++x) {
                const int idx = y * N + x;
                pos[idx * 3 + 0] = (x - 2) * 0.1f;
                pos[idx * 3 + 1] = (y - 2) * 0.1f;
                pos[idx * 3 + 2] = 1.0f;
                if (y == 0) im[idx] = 0.0f; // pin top edge
            }
        }
        std::vector<int32_t> tris;
        std::vector<ClothStretchDesc> stretches;
        std::vector<ClothTetherDesc> tethers;
        for (int y = 0; y < N - 1; ++y) {
            for (int x = 0; x < N - 1; ++x) {
                const int a = y * N + x, b = a + 1, c = a + N, d = c + 1;
                tris.push_back(a); tris.push_back(b); tris.push_back(d);
                tris.push_back(a); tris.push_back(d); tris.push_back(c);
            }
        }
        for (int y = 0; y < N; ++y) {
            for (int x = 0; x < N; ++x) {
                const int idx = y * N + x;
                if (x + 1 < N) stretches.push_back({idx, idx + 1, 0.1f, 0.005f, 0.01f});
                if (y + 1 < N) stretches.push_back({idx, idx + N, 0.1f, 0.005f, 0.01f});
                if (y > 0) tethers.push_back({x, idx, y * 0.1f * 1.04f, 0.0f});
            }
        }

        // Bind a render vertex offset by +0.02 in Z above center triangle
        ClothBindRecord bind;
        bind.v0 = 12; bind.v1 = 13; bind.v2 = 18;
        bind.bary_u = 1.0f; bind.bary_v = 0.0f; bind.bary_w = 0.0f;
        bind.rest_offset[0] = 0.0f; bind.rest_offset[1] = 0.0f; bind.rest_offset[2] = 0.02f;
        bind.blend_weight = 1.0f;

        cs.set_particles(N * N, pos.data(), im.data());
        cs.set_triangles(tris.data(), static_cast<int32_t>(tris.size() / 3));
        cs.set_stretch_constraints(stretches.data(), static_cast<int32_t>(stretches.size()));
        cs.set_tether_constraints(tethers.data(), static_cast<int32_t>(tethers.size()));
        cs.set_bind_records(&bind, 1);
        cs.compile_topology();

        // Check rest pose deform accuracy (< 1e-5 m)
        float ident[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        float out_r[3] = {0, 0, 0};
        cs.deform_render_mesh(ident, out_r, 1);
        const float rest_err = length(Vec3{out_r[0], out_r[1], out_r[2]} - Vec3{pos[12*3], pos[12*3+1], pos[12*3+2] + 0.02f});
        XPBD_CHECK(rest_err < 1e-5f, "Cloth deform_render_mesh rest pose error < 1e-5 m");

        // Add Sphere collider below sheet at (0, 0.1, 0.78) radius 0.15
        ColliderData col;
        col.shape_type = ColliderShapeType::COL_SPHERE;
        col.pos = {0.0f, 0.1f, 0.78f};
        col.radius = 0.15f;
        col.enabled = true;
        cs.set_colliders({col});

        for (int f = 0; f < 45; ++f) cs.step(1.0f / 60.0f);

        // Verify LRA tether limits stretch under 10g & no penetration through sphere
        bool all_ok = true;
        for (int y = 1; y < N; ++y) {
            for (int x = 0; x < N; ++x) {
                const Vec3 p = cs.get_particle_pos(y * N + x);
                const Vec3 pin_p = cs.get_particle_pos(x);
                if (!is_finite_vec3(p)) all_ok = false;
                if (length(p - pin_p) > y * 0.1f * 1.07f) all_ok = false;
                if (length(p - col.pos) < col.radius + cfg.collision_thickness - 0.002f) all_ok = false;
            }
        }
        XPBD_CHECK(all_ok, "LRA tether holds <= 1.07x under 10g and SDF collider prevents penetration");
    }

    // 3. Multi-shell self-collision & 400-particle + 8000-render-vert performance benchmark
    {
        XPBDClothSolver cs;
        ClothSimSettings cfg;
        cfg.substeps = 6;
        cfg.solver_iterations = 3;
        cfg.enable_self_collision = 1;
        cfg.self_collision_radius = 0.014f;
        cs.set_settings(cfg);

        constexpr int Nu = 20, Nv = 20; // 400 particles
        std::vector<float> pos(Nu * Nv * 3);
        std::vector<float> im(Nu * Nv, 1.0f);
        std::vector<int32_t> shell(Nu * Nv, 0);
        for (int v = 0; v < Nv; ++v) {
            for (int u = 0; u < Nu; ++u) {
                const int idx = v * Nu + u;
                const float ang = kTwoPi * u / Nu;
                const float r = 0.12f + 0.008f * v;
                pos[idx * 3 + 0] = r * std::cos(ang);
                pos[idx * 3 + 1] = r * std::sin(ang);
                pos[idx * 3 + 2] = 0.30f - 0.025f * v;
                if (v == 0) im[idx] = 0.0f;
            }
        }
        std::vector<int32_t> tris;
        std::vector<ClothStretchDesc> stretches;
        std::vector<ClothBendDesc> bends;
        for (int v = 0; v < Nv - 1; ++v) {
            for (int u = 0; u < Nu; ++u) {
                const int un = (u + 1) % Nu;
                const int a = v * Nu + u, b = v * Nu + un, c = (v + 1) * Nu + u, d = (v + 1) * Nu + un;
                tris.push_back(a); tris.push_back(b); tris.push_back(d);
                tris.push_back(a); tris.push_back(d); tris.push_back(c);
                stretches.push_back({a, b, length(Vec3{pos[a*3]-pos[b*3], pos[a*3+1]-pos[b*3+1], pos[a*3+2]-pos[b*3+2]}), 0.00002f, 0.001f});
                stretches.push_back({a, c, length(Vec3{pos[a*3]-pos[c*3], pos[a*3+1]-pos[c*3+1], pos[a*3+2]-pos[c*3+2]}), 0.00002f, 0.001f});
                bends.push_back({a, d, b, c, -100.0f, 0.002f});
            }
        }
        std::vector<ClothBindRecord> binds(8000);
        const int tc = static_cast<int>(tris.size() / 3);
        for (int i = 0; i < 8000; ++i) {
            const int ti = i % tc;
            binds[i].v0 = tris[ti * 3 + 0];
            binds[i].v1 = tris[ti * 3 + 1];
            binds[i].v2 = tris[ti * 3 + 2];
            binds[i].bary_u = 0.333f; binds[i].bary_v = 0.333f; binds[i].bary_w = 0.334f;
            binds[i].rest_offset[2] = 0.004f;
            binds[i].blend_weight = 1.0f;
        }
        cs.set_particles(Nu * Nv, pos.data(), im.data(), nullptr, nullptr, nullptr, shell.data());
        cs.set_triangles(tris.data(), tc);
        cs.set_stretch_constraints(stretches.data(), static_cast<int32_t>(stretches.size()));
        cs.set_bend_constraints(bends.data(), static_cast<int32_t>(bends.size()));
        cs.set_bind_records(binds.data(), 8000);
        cs.compile_topology();

        std::vector<float> out_v(8000 * 3);
        float ident[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        const auto bt0 = std::chrono::steady_clock::now();
        for (int f = 0; f < 60; ++f) {
            cs.step(1.0f / 60.0f);
            cs.deform_render_mesh(ident, out_v.data(), 8000);
        }
        const auto bt1 = std::chrono::steady_clock::now();
        const double ms_per_frame = std::chrono::duration<double, std::milli>(bt1 - bt0).count() / 60.0;
        std::printf("Cloth Bench (400 particles + 8000 render verts, 6 substeps): %.3f ms/frame\n", ms_per_frame);
        XPBD_CHECK(ms_per_frame < 3.0, "Cloth 400p+8000v step+deform < 3.0 ms/frame");
    }

    // 4. Tight same-shell knife-pleat fold stability & scale-normalized bending test
    {
        XPBDClothSolver cs;
        ClothSimSettings cfg;
        cfg.substeps = 10;
        cfg.solver_iterations = 4;
        cfg.damping = 0.7f;
        cfg.enable_self_collision = 1;
        cfg.self_collision_radius = 0.012f;
        cs.set_settings(cfg);

        // Build a narrow folded Z-pleat strip: front wall at y=0, fold edge at x=0.05, back wall only 4mm behind (y=0.004)
        std::vector<float> pos = {
            0.0f, 0.0f, 0.2f,     0.05f, 0.0f, 0.2f,     0.0f, 0.004f, 0.2f,   // top pinned
            0.0f, 0.0f, 0.0f,     0.05f, 0.0f, 0.0f,     0.0f, 0.004f, 0.0f,   // bottom free
        };
        std::vector<float> im = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
        std::vector<int32_t> shell(6, 0);
        std::vector<int32_t> tris = {0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4};
        std::vector<ClothStretchDesc> stretches = {
            {0, 3, 0.2f, 1e-8f, -1.0f}, {1, 4, 0.2f, 1e-8f, -1.0f}, {2, 5, 0.2f, 1e-8f, -1.0f},
            {3, 4, 0.05f, 1e-8f, 1e-5f}, {4, 5, 0.05016f, 1e-8f, 1e-5f},
            {0, 4, std::hypot(0.05f, 0.2f), 1e-8f, -1.0f}, {1, 5, std::hypot(0.05f, 0.2f), 1e-8f, -1.0f},
        };
        // Explicit cross-crease hinge between particle 3 & 5 keeping the fold gap crisp
        stretches.push_back({3, 5, 0.004f, 1e-6f, 2e-6f});
        std::vector<ClothBendDesc> bends = {{1, 4, 0, 2, -100.0f, 0.005f}};
        cs.set_particles(6, pos.data(), im.data(), nullptr, nullptr, nullptr, shell.data());
        cs.set_triangles(tris.data(), 4);
        cs.set_stretch_constraints(stretches.data(), static_cast<int32_t>(stretches.size()));
        cs.set_bend_constraints(bends.data(), static_cast<int32_t>(bends.size()));
        cs.compile_topology();
        for (int f = 0; f < 30; ++f) {
            cs.step(1.0f / 60.0f);
        }
        const Vec3 p3 = cs.get_particle_pos(3);
        const Vec3 p5 = cs.get_particle_pos(5);
        const float fold_gap = length(p3 - p5);
        XPBD_CHECK(std::isfinite(fold_gap) && fold_gap > 0.002f && fold_gap < 0.012f,
                   "Tight same-shell pleat fold stays intact without exploding");
    }

    // 5. Uniform-Grid Isotropic Remesher + Multi-Scale Beveled Crease Detection (v1.3.0)
    {
        // 5a. Remesh highly non-uniform strip mesh (2mm sliver bands + 120mm long strips)
        std::vector<float> in_v;
        std::vector<int32_t> in_t;
        const float xs[5] = {0.0f, 0.002f, 0.120f, 0.240f, 0.242f};
        const float zs[3] = {0.0f, 0.120f, 0.240f};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 5; ++c) {
                // Fold X=0.120 upward slightly as a 60 deg mountain ridge
                const float y = (c == 2) ? 0.060f : 0.0f;
                in_v.push_back(xs[c]);
                in_v.push_back(y);
                in_v.push_back(zs[r]);
            }
        }
        for (int r = 0; r < 2; ++r) {
            for (int c = 0; c < 4; ++c) {
                const int i0 = r * 5 + c;
                const int i1 = i0 + 1;
                const int i2 = i0 + 5;
                const int i3 = i2 + 1;
                in_t.push_back(i0); in_t.push_back(i1); in_t.push_back(i3);
                in_t.push_back(i0); in_t.push_back(i3); in_t.push_back(i2);
            }
        }
        ClothRemeshParams rp;
        rp.target_spacing = 0.025f;
        rp.target_verts = 250;
        rp.crease_angle_deg = 25.0f;
        rp.crease_detect_scale = 1.25f;
        rp.min_chain_edges = 2;
        rp.remesh_iterations = 6;

        const ClothRemeshResult rr = remesh_uniform_cloth_surface(
            in_v.data(),
            static_cast<int32_t>(in_v.size() / 3),
            in_t.data(),
            static_cast<int32_t>(in_t.size() / 3),
            rp
        );
        const float p90_p10 = rr.stats.edge_p90 / std::max(1e-6f, rr.stats.edge_p10);
        std::printf(
            "Uniform Remesh Strip: %dv/%dt edges=%d (%dM/%dV/%dpl) p90/p10=%.2f ar_med=%.2f max_proj=%.3fmm\n",
            rr.stats.vert_count, rr.stats.tri_count, rr.stats.edge_count,
            rr.stats.mountain_crease_count, rr.stats.valley_crease_count, rr.stats.panel_edge_count,
            p90_p10, rr.stats.aspect_ratio_median, rr.stats.max_proj_err * 1000.0f
        );
        XPBD_CHECK(rr.stats.vert_count >= 60, "Remesher refined non-uniform strips to dense uniform grid");
        XPBD_CHECK(p90_p10 <= 2.2f, "Remeshed edge length p90/p10 <= 2.2");
        XPBD_CHECK(rr.stats.aspect_ratio_median < 1.45f, "Remeshed median triangle aspect ratio < 1.45");
        XPBD_CHECK(rr.stats.max_proj_err < 0.0005f, "Remeshed surface projection error < 0.5 mm");
        XPBD_CHECK((rr.stats.mountain_crease_count + rr.stats.valley_crease_count) >= 6, "Crease spine preserved across uniform remesh");

        // 5b. Multi-scale detector on 3-edge beveled fold (18deg * 3 = 54deg) + smooth low-curvature wave
        std::vector<Vec3> bv;
        std::vector<int32_t> bt;
        // 8 strips along X forming a 3-bevel crease near x=0.05..0.065, plus smooth circular wave on x=0.10..0.24
        const int nx = 10;
        const int nz = 6;
        const float px[10] = {0.0f, 0.03f, 0.055f, 0.062f, 0.069f, 0.076f, 0.10f, 0.14f, 0.18f, 0.22f};
        const float py[10] = {0.0f, 0.0f,  0.0f,   0.0022f, 0.0067f, 0.0135f, 0.025f, 0.028f, 0.026f, 0.020f};
        // Angles between panels: x<0.055 has dy/dx=0 (0deg); bevel steps turn ~18deg each; x>=0.076 has steep slope (~54deg total), then gently flattens
        for (int r = 0; r < nz; ++r) {
            const float z = 0.03f * static_cast<float>(r);
            for (int c = 0; c < nx; ++c) {
                bv.push_back({px[c], py[c], z});
            }
        }
        for (int r = 0; r < nz - 1; ++r) {
            for (int c = 0; c < nx - 1; ++c) {
                const int i0 = r * nx + c;
                const int i1 = i0 + 1;
                const int i2 = i0 + nx;
                const int i3 = i2 + 1;
                bt.push_back(i0); bt.push_back(i1); bt.push_back(i3);
                bt.push_back(i0); bt.push_back(i3); bt.push_back(i2);
            }
        }
        std::vector<int32_t> be, btags;
        std::vector<float> bfolds;
        detect_multiscale_creases(
            bv.data(),
            static_cast<int32_t>(bv.size()),
            bt.data(),
            static_cast<int32_t>(bt.size() / 3),
            0.030f,
            28.0f,
            2,
            be,
            btags,
            bfolds
        );
        int32_t cr_bevel = 0, cr_wave = 0;
        for (size_t ei = 0; ei < btags.size(); ++ei) {
            if (btags[ei] == 0) continue;
            const float mx = 0.5f * (bv[be[ei * 2 + 0]].x + bv[be[ei * 2 + 1]].x);
            if (mx >= 0.045f && mx <= 0.090f) ++cr_bevel;
            if (mx > 0.12f) ++cr_wave;
        }
        std::printf("Multi-Scale Beveled Crease Test: bevel_creases=%d, wave_false_creases=%d\n", cr_bevel, cr_wave);
        XPBD_CHECK(cr_bevel >= 3, "Multi-scale detector catches 3-edge beveled fold spine");
        XPBD_CHECK(cr_wave == 0, "Multi-scale detector ignores smooth low-curvature wave");
    }
}

void test_bugfix_regressions_and_global_world() {
    std::printf("[Test] Bugfix Regressions & XPBDGlobalWorld Unified Multi-Domain Coupling\n");

    // 1. Regression: FIXED_ACCUMULATOR preserves active_contacts when steps_to_run == 0
    {
        XPBDSolver solver;
        SimSettings cfg;
        cfg.step_mode = StepMode::FIXED_ACCUMULATOR;
        cfg.fixed_timestep = 1.0f / 60.0f;
        cfg.substeps = 4;
        cfg.gravity = {0.0f, 0.0f, -9.8f};
        solver.set_settings(cfg);
        solver.allocate_bodies(1);
        RigidBodyDesc bd;
        bd.mode = BodyMode::DYNAMIC;
        bd.shape_type = BodyShapeType::SHAPE_SPHERE;
        bd.pos = {0.0f, 0.0f, 0.04f};
        bd.radius = 0.05f;
        bd.mass = 1.0f;
        solver.set_body(0, bd);
        ColliderData plane;
        plane.shape_type = ColliderShapeType::COL_PLANE;
        plane.pos = {0.0f, 0.0f, 0.0f};
        plane.quat = quat_from_to({0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f});
        plane.enabled = true;
        solver.set_colliders({plane});
        solver.compile_topology(false);
        solver.step(1.0f / 60.0f);
        const int32_t c_after_step = solver.get_stats().active_contacts;
        XPBD_CHECK(c_after_step >= 1, "Fixed accumulator records resting plane contact");
        solver.step(0.002f); // < fixed_timestep -> 0 steps run
        XPBD_CHECK(
            solver.get_stats().active_contacts == c_after_step,
            "Fixed accumulator preserves active_contacts when 0 substeps run"
        );
    }

    // 2. Regression: FbikSolveParams::enable_self_collision separates overlapping dynamic bodies
    {
        XPBDSolver fbik;
        fbik.allocate_bodies(2);
        RigidBodyDesc b0;
        b0.mode = BodyMode::DYNAMIC;
        b0.shape_type = BodyShapeType::SHAPE_SPHERE;
        b0.pos = {0.0f, 0.0f, 1.0f};
        b0.radius = 0.12f;
        b0.mass = 2.0f;
        b0.self_collision = true;
        b0.collision_layer = 1u;
        b0.collision_mask = 1u;
        fbik.set_body(0, b0);

        RigidBodyDesc b1 = b0;
        b1.pos = {0.05f, 0.0f, 1.0f}; // strongly overlapping (dist=0.05 < 0.24)
        fbik.set_body(1, b1);
        fbik.compile_topology(false);

        FbikSolveParams fp;
        fp.iterations = 12;
        fp.enable_floor = 0;
        fp.enable_balance = 0;
        fp.enable_colliders = 0;
        fp.enable_self_collision = 1;
        fp.enable_pose_drives = 0;
        fbik.solve_fbik_quasistatic(fp);

        const float sep = length(fbik.get_body_pos(1) - fbik.get_body_pos(0));
        XPBD_CHECK(sep > 0.20f, "FBIK enable_self_collision resolves overlapping bodies");
    }

    // 3. Unified XPBDGlobalWorld: FBIK_BODY + BONE_PHYSICS + CLOTH in lockstep with shared colliders & 2-way feedback
    {
        XPBDGlobalWorld world;
        GlobalWorldCouplingConfig wcfg;
        wcfg.lockstep_substeps = 2;
        wcfg.enable_shared_colliders = 1;
        wcfg.enable_global_forces = 1;
        wcfg.enable_body_to_cloth = 1;
        wcfg.enable_cloth_to_body = 1;
        wcfg.cloth_to_body_strength = 0.5f;
        wcfg.enable_fbik_to_bone_colliders = 1;
        wcfg.fbik_collider_layer = 1u;
        world.set_coupling_config(wcfg);

        GlobalWorldForces wf;
        wf.gravity = {0.0f, 0.0f, -9.8f};
        wf.wind_direction = {1.0f, 0.0f, 0.0f};
        wf.wind_strength = 0.0f;
        world.set_global_forces(wf);

        // Shared floor plane collider at z = 0
        ColliderData floor_col;
        floor_col.shape_type = ColliderShapeType::COL_PLANE;
        floor_col.pos = {0.0f, 0.0f, 0.0f};
        floor_col.quat = quat_from_to({0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f});
        floor_col.collision_layer = 1u;
        floor_col.friction = 0.4f;
        floor_col.enabled = true;
        world.set_shared_colliders({floor_col});

        // Domain A: FBIK_BODY (1 sphere body positioned directly in front of cloth/bone to deflect them)
        XPBDSolver fbik_solver;
        fbik_solver.allocate_bodies(1);
        RigidBodyDesc fb_desc;
        fb_desc.mode = BodyMode::DYNAMIC;
        fb_desc.shape_type = BodyShapeType::SHAPE_SPHERE;
        fb_desc.pos = {0.0f, 0.0f, 0.72f};
        fb_desc.radius = 0.14f;
        fb_desc.mass = 10.0f;
        fb_desc.collision_layer = 1u;
        fb_desc.collision_mask = 1u;
        fbik_solver.set_body(0, fb_desc);
        fbik_solver.compile_topology(false);

        GlobalRigidAttachDesc fb_att;
        fb_att.kind = GlobalDomainKind::FBIK_BODY;
        fb_att.enabled = 1;
        fb_att.step_in_world = 0; // quasi-static body driven externally
        fb_att.export_colliders_to_bone = 1;
        fb_att.export_colliders_to_cloth = 1;
        fb_att.export_collider_layer = 1u;
        fb_att.receive_shared_colliders = 0;
        fb_att.receive_global_forces = 0;
        const int32_t fb_dom = world.attach_rigid_solver(&fbik_solver, fb_att);
        XPBD_CHECK(fb_dom >= 0, "Attached FBIK_BODY domain to XPBDGlobalWorld");

        // Domain B: BONE_PHYSICS (kinematic root + dynamic bob swinging toward FBIK sphere)
        XPBDSolver bone_solver;
        SimSettings bcfg;
        bcfg.substeps = 4;
        bcfg.solver_iterations = 2;
        bone_solver.set_settings(bcfg);
        bone_solver.allocate_bodies(2);
        RigidBodyDesc broot;
        broot.mode = BodyMode::KINEMATIC;
        broot.pos = {0.0f, 0.0f, 1.05f};
        broot.radius = 0.02f;
        bone_solver.set_body(0, broot);
        RigidBodyDesc bbob;
        bbob.mode = BodyMode::DYNAMIC;
        bbob.shape_type = BodyShapeType::SHAPE_SPHERE;
        bbob.pos = {0.16f, 0.0f, 0.90f};
        bbob.radius = 0.04f;
        bbob.mass = 0.4f;
        bbob.collision_layer = 4u;
        bbob.collision_mask = 1u;
        bone_solver.set_body(1, bbob);
        bone_solver.add_positional_joint({0, 1, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.28f}, 0.0f, 2.0f});
        bone_solver.compile_topology(false);

        GlobalRigidAttachDesc bone_att;
        bone_att.kind = GlobalDomainKind::BONE_PHYSICS;
        bone_att.enabled = 1;
        bone_att.step_in_world = 1;
        bone_att.export_colliders_to_cloth = 1;
        bone_att.export_dynamic_only = 1;
        bone_att.export_collider_layer = 1u;
        bone_att.receive_shared_colliders = 1;
        bone_att.receive_global_forces = 1;
        const int32_t bone_dom = world.attach_rigid_solver(&bone_solver, bone_att);
        XPBD_CHECK(bone_dom >= 0, "Attached BONE_PHYSICS domain to XPBDGlobalWorld");

        // Domain C: CLOTH (2x2 hanging sheet draping directly onto the FBIK body sphere)
        XPBDClothSolver cloth_solver;
        ClothSimSettings ccfg;
        ccfg.substeps = 4;
        ccfg.solver_iterations = 3;
        ccfg.collision_thickness = 0.01f;
        ccfg.collision_mask = 0xFFFFFFFFu;
        cloth_solver.set_settings(ccfg);
        const float c_pos[12] = {
            -0.12f, 0.0f, 1.00f,
             0.12f, 0.0f, 1.00f,
            -0.12f, 0.16f, 0.72f,
             0.12f, 0.16f, 0.72f,
        };
        const float c_im[4] = {0.0f, 0.0f, 1.0f, 1.0f};
        const int32_t c_tris[6] = {0, 2, 3, 0, 3, 1};
        cloth_solver.set_particles(4, c_pos, c_im);
        cloth_solver.set_triangles(c_tris, 2);
        ClothStretchDesc s_descs[5] = {
            {0, 1, 0.24f, 0.0f, 0.0f},
            {2, 3, 0.24f, 0.0f, 0.0f},
            {0, 2, 0.32249f, 0.0f, 0.0f},
            {1, 3, 0.32249f, 0.0f, 0.0f},
            {0, 3, 0.402f, 0.0f, 0.0f},
        };
        cloth_solver.set_stretch_constraints(s_descs, 5);
        cloth_solver.compile_topology();
        cloth_solver.set_reference_targets_bulk(c_pos, nullptr, 4);
        cloth_solver.snap_to_targets();

        GlobalClothAttachDesc cl_att;
        cl_att.enabled = 1;
        cl_att.step_in_world = 1;
        cl_att.receive_shared_colliders = 1;
        cl_att.receive_body_colliders = 1;
        cl_att.receive_global_forces = 1;
        cl_att.feedback_to_bodies = 1;
        cl_att.feedback_strength = 0.5f;
        const int32_t cl_dom = world.attach_cloth_solver(&cloth_solver, cl_att);
        XPBD_CHECK(cl_dom >= 0, "Attached CLOTH domain to XPBDGlobalWorld");

        // Step 30 frames: cloth swings under gravity into FBIK sphere (y=0, r=0.14) and stays outside!
        for (int f = 0; f < 30; ++f) {
            world.step(1.0f / 60.0f);
        }

        const GlobalWorldStats wst = world.get_stats();
        const Vec3 bp = bone_solver.get_body_pos(1);
        const Vec3 cp2 = cloth_solver.get_particle_pos(2);
        const Vec3 cp3 = cloth_solver.get_particle_pos(3);
        const Vec3 fb_p = fbik_solver.get_body_pos(0);
        const float cloth_dist = length(cp2 - fb_p);
        const float bone_dist = length(bp - fb_p);
        std::printf(
            "  GlobalWorld: rigids=%d cloths=%d coupled_cols=%d slices=%d cloth_dist=%.4f bone_dist=%.4f\n",
            wst.rigid_domain_count,
            wst.cloth_domain_count,
            wst.coupled_body_collider_count,
            wst.lockstep_slices_executed,
            cloth_dist,
            bone_dist
        );
        XPBD_CHECK(wst.rigid_domain_count == 2 && wst.cloth_domain_count == 1, "GlobalWorld reports 2 rigid + 1 cloth domains");
        XPBD_CHECK(wst.coupled_body_collider_count >= 2, "GlobalWorld exported FBIK + dynamic Bone colliders to cloth");
        XPBD_CHECK(wst.lockstep_slices_executed == 2, "GlobalWorld executed 2 lockstep slices");
        XPBD_CHECK(is_finite_vec3(bp) && is_finite_vec3(cp2) && is_finite_vec3(cp3), "GlobalWorld positions are finite");
        XPBD_CHECK(cloth_dist >= 0.135f, "Cloth stays outside FBIK exported body sphere");
        XPBD_CHECK(bone_dist >= 0.165f, "Bone Physics body stays outside FBIK exported body sphere");
        XPBD_CHECK(bp.z > 0.0f && cp2.z > 0.0f, "Shared floor collider prevents falling below z=0");
    }
}

void test_rounded_box_linked_chain_rotation() {
    std::printf("\n[Test] Rounded-box linked chain rotation (SIDE_DOUBLE + radial swing limits)\n");
    XPBDSolver solver;
    SimSettings cfg;
    cfg.backend = SimdBackend::AVX2;
    cfg.substeps = 8;
    cfg.solver_iterations = 2;
    cfg.gravity = {0.0f, -9.8f, 0.0f};
    cfg.enable_self_collision = false;
    solver.set_settings(cfg);

    // 2 kinematic roots (0, 5) + 2 chains of 4 dynamic ROUNDED_BOX panels (1..4, 6..9)
    solver.allocate_bodies(10);

    const float seg_len = 0.05f;
    const float half_seg = seg_len * 0.5f;
    const float x_spacing = 0.078f;
    const Vec3 box_he{0.035f, 0.0245f, 0.016f};

    for (int c = 0; c < 2; ++c) {
        const int base = c * 5;
        const float x_pos = (c == 0) ? 0.0f : x_spacing;

        RigidBodyDesc root;
        root.mode = BodyMode::KINEMATIC;
        root.shape_type = BodyShapeType::SHAPE_SPHERE;
        root.pos = {x_pos, 1.0f, 0.0f};
        root.radius = 0.005f;
        solver.set_body(base, root);

        for (int r = 1; r <= 4; ++r) {
            RigidBodyDesc b;
            b.mode = BodyMode::DYNAMIC;
            b.shape_type = BodyShapeType::SHAPE_ROUNDED_BOX;
            b.pos = {x_pos, 1.0f - (static_cast<float>(r) - 0.5f) * seg_len, 0.0f};
            b.mass = 0.05f;
            b.box_half_extents = box_he;
            b.corner_radius = 0.004f;
            b.linear_drag = 5.0f;
            b.angular_drag = 7.0f;
            b.gravity_scale = 1.0f;
            solver.set_body(base + r, b);

            PositionalJointDesc pj;
            pj.body_a = base + r - 1;
            pj.body_b = base + r;
            pj.local_anchor_a = (r == 1) ? Vec3{0.0f, 0.0f, 0.0f} : Vec3{0.0f, -half_seg, 0.0f};
            pj.local_anchor_b = {0.0f, half_seg, 0.0f};
            pj.compliance = 0.0f;
            pj.damping = 5.0f;
            solver.add_positional_joint(pj);

            AngularLimitDesc al;
            al.body_a = base + r - 1;
            al.body_b = base + r;
            al.joint_type = JointType::JOINT_SWING_TWIST;
            al.swing_x = 30.0f * kDegToRad;
            al.swing_z = 2.0f * kDegToRad;
            al.twist_min = -10.0f * kDegToRad;
            al.twist_max = 10.0f * kDegToRad;
            al.compliance = 0.0f;
            al.enable_swing = true;
            al.enable_twist = true;
            solver.add_angular_limit(al);
        }
    }

    // SIDE_DOUBLE-style horizontal side-edge links + shear links between chain 0 and chain 1
    const float edge_gap = x_spacing - 2.0f * box_he.x;
    for (int r = 1; r <= 4; ++r) {
        const int a = r;
        const int b = 5 + r;
        for (float yf : {-0.0135f, 0.0135f}) {
            DistanceConstraintDesc dc;
            dc.body_a = a;
            dc.body_b = b;
            dc.local_anchor_a = {box_he.x, yf, 0.0f};
            dc.local_anchor_b = {-box_he.x, yf, 0.0f};
            dc.rest_length = edge_gap;
            dc.stretch_compliance = 0.001f;
            dc.compress_compliance = 0.24f;
            solver.add_distance_constraint(dc);
        }
        if (r < 4) {
            const float shear_rest = std::sqrt(edge_gap * edge_gap + (seg_len - 2.0f * 0.011f) * (seg_len - 2.0f * 0.011f));
            DistanceConstraintDesc sh1;
            sh1.body_a = a;
            sh1.body_b = 5 + r + 1;
            sh1.local_anchor_a = {box_he.x, -0.011f, 0.0f};
            sh1.local_anchor_b = {-box_he.x, 0.011f, 0.0f};
            sh1.rest_length = shear_rest;
            sh1.stretch_compliance = 0.004f;
            sh1.compress_compliance = 0.024f;
            solver.add_distance_constraint(sh1);

            DistanceConstraintDesc sh2;
            sh2.body_a = a + 1;
            sh2.body_b = 5 + r;
            sh2.local_anchor_a = {box_he.x, 0.011f, 0.0f};
            sh2.local_anchor_b = {-box_he.x, -0.011f, 0.0f};
            sh2.rest_length = shear_rest;
            sh2.stretch_compliance = 0.004f;
            sh2.compress_compliance = 0.024f;
            solver.add_distance_constraint(sh2);
        }
    }

    solver.compile_topology(true);

    // Grab tip of chain 0 (body 4) and pull outward along +Z (bending around X hinge axis) and up (+Y)
    const Vec3 tip_rest = solver.get_body_pos(4);
    solver.set_grab(4, {0.0f, 0.0f, 0.0f}, tip_rest + Vec3{0.0f, 0.06f, 0.18f}, 0.0005f, 12.0f);

    for (int f = 0; f < 45; ++f) {
        solver.step(1.0f / 60.0f);
    }

    float max_gap = 0.0f;
    float max_misalign_rad = 0.0f;
    for (int c = 0; c < 2; ++c) {
        const int base = c * 5;
        for (int r = 1; r <= 4; ++r) {
            const Vec3 pa = solver.get_body_pos(base + r - 1);
            const Quat qa = solver.get_body_quat(base + r - 1);
            const Vec3 pb = solver.get_body_pos(base + r);
            const Quat qb = solver.get_body_quat(base + r);
            XPBD_CHECK(is_finite_vec3(pb) && is_finite_quat(qb), "Linked rounded-box pose finite");

            const Vec3 anc_a = (r == 1) ? Vec3{0.0f, 0.0f, 0.0f} : Vec3{0.0f, -half_seg, 0.0f};
            const Vec3 anc_b = {0.0f, half_seg, 0.0f};
            const float gap = length((pa + quat_rotate(qa, anc_a)) - (pb + quat_rotate(qb, anc_b)));
            max_gap = std::max(max_gap, gap);
        }
        if (c == 0) {
            for (int r = 1; r <= 3; ++r) {
                const Vec3 p0 = solver.get_body_pos(base + r);
                const Vec3 p1 = solver.get_body_pos(base + r + 1);
                const Quat q0 = solver.get_body_quat(base + r);
                const Vec3 seg_dir = normalize_safe(p1 - p0, Vec3{0.0f, -1.0f, 0.0f});
                const Vec3 body_down = normalize_safe(quat_rotate(q0, Vec3{0.0f, -1.0f, 0.0f}), Vec3{0.0f, -1.0f, 0.0f});
                const float ang = std::acos(std::min(1.0f, std::max(-1.0f, dot(seg_dir, body_down))));
                max_misalign_rad = std::max(max_misalign_rad, ang);
            }
        }
    }

    const float tip0_rot_rad = quat_angle_diff(Quat::identity(), solver.get_body_quat(4));
    const float tip1_rot_rad = quat_angle_diff(Quat::identity(), solver.get_body_quat(9));
    std::printf(
        "  Linked RoundedBox Pull: max_gap=%.5f m | tip0_rot=%.2f deg | tip1_rot=%.2f deg | max_misalign=%.2f deg\n",
        max_gap,
        tip0_rot_rad * kRadToDeg,
        tip1_rot_rad * kRadToDeg,
        max_misalign_rad * kRadToDeg
    );

    XPBD_CHECK(max_gap < 0.004f, "All joints in linked rounded-box chains remain tightly hinged (< 4 mm)");
    XPBD_CHECK(tip0_rot_rad > 25.0f * kDegToRad, "Grabbed rounded-box tip rotates naturally (> 25 deg)");
    XPBD_CHECK(max_misalign_rad < 8.0f * kDegToRad, "Rounded-box axis stays aligned with chain segment (< 8 deg)");
    XPBD_CHECK(tip1_rot_rad > 10.0f * kDegToRad, "Adjacent SIDE_DOUBLE-linked chain rotates sympathetically (> 10 deg)");
}

} // namespace

int main() {
    test_cpu_detect();
    test_cross_isa_equivalence();
    test_free_fall();
    test_pendulum_and_compliance_invariance();
    test_swing_twist_and_hinge_limits();
    test_pose_drive_and_distance_constraints();
    test_colliders_friction_and_restitution();
    test_graph_coloring_and_self_collision();
    test_grab_constraint();
    test_rounded_box_sdf_and_contacts();
    test_thin_hair_chain_settled_jitter();
    test_self_collision_rounded_box();
    test_shape_local_quat_radial_contacts();
    test_multichunk_kinematic_monotonic();
    test_contact_no_phantom_depenetration_pop();
    test_self_collision_2hop_and_cloth_link_exclusions();
    test_parallel_capsule_self_collision_quiet();
    test_intergroup_skirt_tie_hair_no_passthrough();
    test_anisotropic_cloth_aerodynamics_and_wind_phase();
    test_multi_grab_falloff();
    test_cloth_solver_core_and_bench();
    test_bugfix_regressions_and_global_world();
    test_rounded_box_linked_chain_rotation();

    benchmark_simd(256);
    benchmark_simd(512);
    benchmark_simd(1024);
    benchmark_miku_scale();

    if (g_failures == 0) {
        std::printf("ALL XPBD CORE TESTS PASSED!\n");
        return 0;
    }
    std::printf("FAILED %d CHECK(S)!\n", g_failures);
    return 1;
}
