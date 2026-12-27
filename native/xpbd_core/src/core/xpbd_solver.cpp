#include "xpbd_solver.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace xpbd {

namespace {

inline float world_inv_inertia_quad_scalar(
    const RigidBodySoA &b,
    int32_t idx,
    const Quat &q,
    const Vec3 &world_v
) {
    const Vec3 lv = quat_inv_rotate(q, world_v);
    return lv.x * lv.x * b.inv_ix[idx] +
           lv.y * lv.y * b.inv_iy[idx] +
           lv.z * lv.z * b.inv_iz[idx];
}

inline Vec3 apply_world_inv_inertia_scalar(
    const RigidBodySoA &b,
    int32_t idx,
    const Quat &q,
    const Vec3 &world_v
) {
    const Vec3 lv = quat_inv_rotate(q, world_v);
    const Vec3 ld{lv.x * b.inv_ix[idx], lv.y * b.inv_iy[idx], lv.z * b.inv_iz[idx]};
    return quat_rotate(q, ld);
}

inline Quat integrate_quat_scalar(const Quat &q, const Vec3 &dtheta) {
    const Quat wq{dtheta.x, dtheta.y, dtheta.z, 0.0f};
    const Quat dq = quat_mul(wq, q);
    return quat_normalize({
        q.x + 0.5f * dq.x,
        q.y + 0.5f * dq.y,
        q.z + 0.5f * dq.z,
        q.w + 0.5f * dq.w,
    });
}

} // namespace

void XPBDSolver::clear() {
    bodies_.allocate(0);
    positional_descs_.clear();
    angular_descs_.clear();
    pose_drive_descs_.clear();
    distance_descs_.clear();
    coupled_joint_descs_.clear();
    limb_chains_.clear();
    extra_exclusions_.clear();
    grabs_.clear();
    effectors_.clear();
    com_target_ = ComTargetDesc{};
    com_pin_scale_scratch_.clear();
    batches_ = ColoredBatchResult{};
    broadphase_.clear();
    colliders_.clear();
    world_planes_.clear();
    contacts_.clear();
    last_contacts_.clear();
    pre_rel_vn_.clear();
    accumulator_ = 0.0f;
    sim_time_ = 0.0f;
    topology_dirty_ = false;
    stats_ = SimStats{};
}

void XPBDSolver::allocate_bodies(int32_t count) {
    bodies_.allocate(count);
    topology_dirty_ = true;
}

void XPBDSolver::set_body(int32_t idx, const RigidBodyDesc &desc) {
    if (idx < 0 || idx >= bodies_.active_count) {
        return;
    }
    bodies_.set_body(idx, desc);
    broadphase_.invalidate_cache();
}

void XPBDSolver::set_body_aero(int32_t idx, float aero_drag, float aero_lift, float wind_phase) {
    if (idx < 0 || idx >= bodies_.active_count) {
        return;
    }
    bodies_.aero_drag[idx] = std::max(0.0f, aero_drag);
    bodies_.aero_lift[idx] = std::max(0.0f, aero_lift);
    bodies_.wind_phase[idx] = wind_phase;
}

void XPBDSolver::add_positional_joint(const PositionalJointDesc &desc) {
    positional_descs_.push_back(desc);
    topology_dirty_ = true;
}

void XPBDSolver::add_angular_limit(const AngularLimitDesc &desc) {
    angular_descs_.push_back(desc);
    topology_dirty_ = true;
}

int32_t XPBDSolver::add_pose_drive(const PoseDriveDesc &desc) {
    const int32_t idx = static_cast<int32_t>(pose_drive_descs_.size());
    pose_drive_descs_.push_back(desc);
    topology_dirty_ = true;
    return idx;
}

void XPBDSolver::add_distance_constraint(const DistanceConstraintDesc &desc) {
    distance_descs_.push_back(desc);
    topology_dirty_ = true;
}

void XPBDSolver::add_coupled_joint(const CoupledJointDesc &desc) {
    coupled_joint_descs_.push_back(desc);
}

void XPBDSolver::clear_coupled_joints() {
    coupled_joint_descs_.clear();
}

void XPBDSolver::set_body_inertia_aniso_floor(int32_t body_idx, float aniso_floor) {
    if (body_idx < 0 || body_idx >= bodies_.active_count) {
        return;
    }
    if (bodies_.body_mode[body_idx] == static_cast<int32_t>(BodyMode::KINEMATIC) || bodies_.inv_mass[body_idx] <= 0.0f) {
        return;
    }
    const float mass = 1.0f / bodies_.inv_mass[body_idx];
    const Vec3 inv_i = compute_local_inv_inertia(
        static_cast<BodyMode>(bodies_.body_mode[body_idx]),
        static_cast<BodyShapeType>(bodies_.shape_type[body_idx]),
        mass,
        bodies_.shape_radius[body_idx],
        bodies_.shape_half_length[body_idx],
        {bodies_.shape_axis_x[body_idx], bodies_.shape_axis_y[body_idx], bodies_.shape_axis_z[body_idx]},
        {bodies_.box_hx[body_idx], bodies_.box_hy[body_idx], bodies_.box_hz[body_idx]},
        bodies_.shape_corner_radius[body_idx],
        aniso_floor
    );
    bodies_.inv_ix[body_idx] = inv_i.x;
    bodies_.inv_iy[body_idx] = inv_i.y;
    bodies_.inv_iz[body_idx] = inv_i.z;
}

void XPBDSolver::solve_coupled_joints_position(float dt_s) {
    if (coupled_joint_descs_.empty() || dt_s <= 1e-7f) {
        return;
    }
    const float inv_dt2 = 1.0f / (dt_s * dt_s);
    for (const CoupledJointDesc &cj : coupled_joint_descs_) {
        if (cj.driver_a < 0 || cj.driver_a >= bodies_.active_count ||
            cj.driver_b < 0 || cj.driver_b >= bodies_.active_count ||
            cj.driven_a < 0 || cj.driven_a >= bodies_.active_count ||
            cj.driven_b < 0 || cj.driven_b >= bodies_.active_count) {
            continue;
        }
        const int32_t da = cj.driven_a;
        const int32_t db = cj.driven_b;
        if (bodies_.body_mode[db] == static_cast<int32_t>(BodyMode::KINEMATIC) || bodies_.inv_mass[db] <= 0.0f) {
            continue;
        }
        const Quat q_dra = get_body_quat(cj.driver_a);
        const Quat q_drb = get_body_quat(cj.driver_b);
        const Quat q_dr_rel = quat_mul(quat_conj(q_dra), q_drb);
        // Left-relative delta lives in driver_a (parent) local frame, matching driver_axis_local.
        Quat q_dr_delta = quat_mul(q_dr_rel, quat_conj(cj.driver_rest_rel));
        if (q_dr_delta.w < 0.0f) {
            q_dr_delta = {-q_dr_delta.x, -q_dr_delta.y, -q_dr_delta.z, -q_dr_delta.w};
        }
        const Vec3 dr_axis = normalize_safe(cj.driver_axis_local, {0.0f, 0.0f, 1.0f});
        const float sin_half = dot({q_dr_delta.x, q_dr_delta.y, q_dr_delta.z}, dr_axis);
        const float driver_ang = 2.0f * std::atan2(sin_half, std::max(0.0f, q_dr_delta.w));
        const float abs_ang = std::abs(driver_ang);
        if (abs_ang <= cj.deadzone_rad) {
            continue;
        }
        const float sign_a = (driver_ang >= 0.0f) ? 1.0f : -1.0f;
        const float target_ang = sign_a * std::min(cj.max_angle_rad, cj.ratio * (abs_ang - cj.deadzone_rad));

        const Quat q_dna = get_body_quat(da);
        const Quat q_dnb = get_body_quat(db);
        const Vec3 dn_axis = normalize_safe(cj.driven_axis_local, {0.0f, 0.0f, 1.0f});
        // Left-multiply target delta in driven_a (parent) local frame, matching driven_axis_local.
        const Quat q_target_rel = quat_mul(quat_from_axis_angle(dn_axis, target_ang), cj.driven_rest_rel);
        const Quat q_cur_rel = quat_mul(quat_conj(q_dna), q_dnb);
        Quat q_err = quat_mul(q_target_rel, quat_conj(q_cur_rel));
        if (q_err.w < 0.0f) {
            q_err = {-q_err.x, -q_err.y, -q_err.z, -q_err.w};
        }
        const Vec3 dn_axis_w = quat_rotate(q_dna, dn_axis);
        const float err_ang = 2.0f * std::atan2(dot({q_err.x, q_err.y, q_err.z}, {dn_axis.x, dn_axis.y, dn_axis.z}), std::max(0.0f, q_err.w));
        if (std::abs(err_ang) <= 1e-5f) {
            continue;
        }
        const bool da_dyn = (bodies_.body_mode[da] != static_cast<int32_t>(BodyMode::KINEMATIC) && bodies_.inv_mass[da] > 0.0f);
        const float w_a = da_dyn ? world_inv_inertia_quad_scalar(bodies_, da, q_dna, dn_axis_w) : 0.0f;
        const float w_b = world_inv_inertia_quad_scalar(bodies_, db, q_dnb, dn_axis_w);
        const float w_sum = w_a + w_b;
        if (w_sum <= 1e-12f) {
            continue;
        }
        const float alpha_t = std::max(0.0f, cj.compliance) * inv_dt2;
        const float dlam = err_ang / (w_sum + alpha_t);
        if (da_dyn) {
            const Vec3 dtheta_a = apply_world_inv_inertia_scalar(bodies_, da, q_dna, dn_axis_w * (-dlam));
            const Quat nqa = integrate_quat_scalar(q_dna, dtheta_a);
            bodies_.quat_x[da] = nqa.x;
            bodies_.quat_y[da] = nqa.y;
            bodies_.quat_z[da] = nqa.z;
            bodies_.quat_w[da] = nqa.w;
        }
        const Vec3 dtheta_b = apply_world_inv_inertia_scalar(bodies_, db, q_dnb, dn_axis_w * dlam);
        const Quat nqb = integrate_quat_scalar(q_dnb, dtheta_b);
        bodies_.quat_x[db] = nqb.x;
        bodies_.quat_y[db] = nqb.y;
        bodies_.quat_z[db] = nqb.z;
        bodies_.quat_w[db] = nqb.w;
    }
}

void XPBDSolver::add_collision_exclusion(int32_t body_a, int32_t body_b) {
    if (body_a >= 0 && body_b >= 0 && body_a != body_b) {
        extra_exclusions_.push_back(Broadphase::make_pair_key(body_a, body_b));
        topology_dirty_ = true;
    }
}

void XPBDSolver::compile_topology(bool exclude_initial_overlaps) {
    build_colored_batches(
        bodies_,
        positional_descs_,
        angular_descs_,
        pose_drive_descs_,
        distance_descs_,
        batches_
    );

    std::vector<uint64_t> exclusions = extra_exclusions_;
    std::vector<std::vector<int32_t>> adj(static_cast<size_t>(std::max<int32_t>(0, bodies_.active_count)));
    for (const auto &j : positional_descs_) {
        if (j.body_a >= 0 && j.body_b >= 0 && j.body_a != j.body_b &&
            j.body_a < bodies_.active_count && j.body_b < bodies_.active_count) {
            exclusions.push_back(Broadphase::make_pair_key(j.body_a, j.body_b));
            adj[static_cast<size_t>(j.body_a)].push_back(j.body_b);
            adj[static_cast<size_t>(j.body_b)].push_back(j.body_a);
        }
    }
    // Also exclude 2-hop neighbors along the same bone chain to prevent capsule overlap jitter
    for (int32_t u = 0; u < bodies_.active_count; ++u) {
        const auto &nu = adj[static_cast<size_t>(u)];
        for (int32_t v : nu) {
            const auto &nv = adj[static_cast<size_t>(v)];
            for (int32_t w : nv) {
                if (w != u) {
                    exclusions.push_back(Broadphase::make_pair_key(u, w));
                }
            }
        }
    }

    auto eff_bound_radius = [&](int32_t idx) -> float {
        const int32_t st = bodies_.shape_type[idx];
        if (st == static_cast<int32_t>(BodyShapeType::SHAPE_BOX) ||
            st == static_cast<int32_t>(BodyShapeType::SHAPE_ROUNDED_BOX)) {
            const float hx = bodies_.box_hx[idx];
            const float hy = bodies_.box_hy[idx];
            const float hz = bodies_.box_hz[idx];
            return std::sqrt(hx * hx + hy * hy + hz * hz);
        }
        if (st == static_cast<int32_t>(BodyShapeType::SHAPE_SPHERE)) {
            return bodies_.shape_radius[idx];
        }
        return bodies_.shape_half_length[idx] + bodies_.shape_radius[idx];
    };

    for (const auto &d : distance_descs_) {
        if (d.body_a >= 0 && d.body_b >= 0 && d.body_a != d.body_b &&
            d.body_a < bodies_.active_count && d.body_b < bodies_.active_count) {
            const bool is_cloth_link =
                (bodies_.body_mode[d.body_a] != static_cast<int32_t>(BodyMode::KINEMATIC)) &&
                (bodies_.body_mode[d.body_b] != static_cast<int32_t>(BodyMode::KINEMATIC)) &&
                (d.compress_compliance >= 0.0f);
            const float sum_r = eff_bound_radius(d.body_a) + eff_bound_radius(d.body_b);
            if (is_cloth_link || d.rest_length < sum_r * 1.15f) {
                exclusions.push_back(Broadphase::make_pair_key(d.body_a, d.body_b));
            }
        }
    }
    broadphase_.set_exclusions(exclusions);
    if (exclude_initial_overlaps) {
        std::vector<ContactRecord> rest_overlaps;
        broadphase_.detect_self_contacts(bodies_, rest_overlaps, 0.004f);
        bool added_overlap_excl = false;
        for (const auto &c : rest_overlaps) {
            if (c.body_a >= 0 && c.body_b >= 0 && c.body_a != c.body_b &&
                bodies_.collision_layer[c.body_a] == bodies_.collision_layer[c.body_b]) {
                exclusions.push_back(Broadphase::make_pair_key(c.body_a, c.body_b));
                added_overlap_excl = true;
            }
        }
        if (added_overlap_excl) {
            broadphase_.set_exclusions(exclusions);
        }
    }
    topology_dirty_ = false;
    stats_.body_count = bodies_.active_count;
    stats_.positional_count = static_cast<int32_t>(positional_descs_.size());
    stats_.angular_count = static_cast<int32_t>(angular_descs_.size());
    stats_.drive_count = static_cast<int32_t>(pose_drive_descs_.size());
    stats_.distance_count = static_cast<int32_t>(distance_descs_.size());
    stats_.color_count = batches_.max_colors;
}

void XPBDSolver::set_kinematic_target(int32_t body_idx, const Vec3 &pos, const Quat &quat, float frame_dt) {
    if (body_idx < 0 || body_idx >= bodies_.active_count) {
        return;
    }
    const Quat qn = quat_normalize(quat);
    bodies_.kin_start_px[body_idx] = bodies_.pos_x[body_idx];
    bodies_.kin_start_py[body_idx] = bodies_.pos_y[body_idx];
    bodies_.kin_start_pz[body_idx] = bodies_.pos_z[body_idx];
    bodies_.kin_start_qx[body_idx] = bodies_.quat_x[body_idx];
    bodies_.kin_start_qy[body_idx] = bodies_.quat_y[body_idx];
    bodies_.kin_start_qz[body_idx] = bodies_.quat_z[body_idx];
    bodies_.kin_start_qw[body_idx] = bodies_.quat_w[body_idx];

    bodies_.kin_end_px[body_idx] = pos.x;
    bodies_.kin_end_py[body_idx] = pos.y;
    bodies_.kin_end_pz[body_idx] = pos.z;
    bodies_.kin_end_qx[body_idx] = qn.x;
    bodies_.kin_end_qy[body_idx] = qn.y;
    bodies_.kin_end_qz[body_idx] = qn.z;
    bodies_.kin_end_qw[body_idx] = qn.w;

    if (frame_dt > 1e-6f) {
        const float inv_dt = 1.0f / frame_dt;
        Vec3 kv{
            (pos.x - bodies_.pos_x[body_idx]) * inv_dt,
            (pos.y - bodies_.pos_y[body_idx]) * inv_dt,
            (pos.z - bodies_.pos_z[body_idx]) * inv_dt,
        };
        const float max_lv = std::max(0.1f, settings_.max_linear_velocity);
        const float kv_len2 = length_sq(kv);
        if (kv_len2 > max_lv * max_lv) {
            kv *= (max_lv / std::sqrt(kv_len2));
        }
        bodies_.vel_x[body_idx] = kv.x;
        bodies_.vel_y[body_idx] = kv.y;
        bodies_.vel_z[body_idx] = kv.z;

        const Quat prev_q{
            bodies_.quat_x[body_idx],
            bodies_.quat_y[body_idx],
            bodies_.quat_z[body_idx],
            bodies_.quat_w[body_idx],
        };
        Quat dq = quat_mul(qn, quat_conj(prev_q));
        if (dq.w < 0.0f) {
            dq = {-dq.x, -dq.y, -dq.z, -dq.w};
        }
        Vec3 kw{2.0f * dq.x * inv_dt, 2.0f * dq.y * inv_dt, 2.0f * dq.z * inv_dt};
        const float max_aw = std::max(0.1f, settings_.max_angular_velocity);
        const float kw_len2 = length_sq(kw);
        if (kw_len2 > max_aw * max_aw) {
            kw *= (max_aw / std::sqrt(kw_len2));
        }
        bodies_.omega_x[body_idx] = kw.x;
        bodies_.omega_y[body_idx] = kw.y;
        bodies_.omega_z[body_idx] = kw.z;
    } else {
        bodies_.vel_x[body_idx] = bodies_.vel_y[body_idx] = bodies_.vel_z[body_idx] = 0.0f;
        bodies_.omega_x[body_idx] = bodies_.omega_y[body_idx] = bodies_.omega_z[body_idx] = 0.0f;
    }
}

void XPBDSolver::snap_body_pose(int32_t body_idx, const Vec3 &pos, const Quat &quat) {
    if (body_idx < 0 || body_idx >= bodies_.active_count) {
        return;
    }
    const Quat q = quat_normalize(quat);
    bodies_.pos_x[body_idx] = bodies_.prev_pos_x[body_idx] = pos.x;
    bodies_.pos_y[body_idx] = bodies_.prev_pos_y[body_idx] = pos.y;
    bodies_.pos_z[body_idx] = bodies_.prev_pos_z[body_idx] = pos.z;

    bodies_.quat_x[body_idx] = bodies_.prev_quat_x[body_idx] = q.x;
    bodies_.quat_y[body_idx] = bodies_.prev_quat_y[body_idx] = q.y;
    bodies_.quat_z[body_idx] = bodies_.prev_quat_z[body_idx] = q.z;
    bodies_.quat_w[body_idx] = bodies_.prev_quat_w[body_idx] = q.w;

    bodies_.kin_start_px[body_idx] = bodies_.kin_end_px[body_idx] = pos.x;
    bodies_.kin_start_py[body_idx] = bodies_.kin_end_py[body_idx] = pos.y;
    bodies_.kin_start_pz[body_idx] = bodies_.kin_end_pz[body_idx] = pos.z;
    bodies_.kin_start_qx[body_idx] = bodies_.kin_end_qx[body_idx] = q.x;
    bodies_.kin_start_qy[body_idx] = bodies_.kin_end_qy[body_idx] = q.y;
    bodies_.kin_start_qz[body_idx] = bodies_.kin_end_qz[body_idx] = q.z;
    bodies_.kin_start_qw[body_idx] = bodies_.kin_end_qw[body_idx] = q.w;

    bodies_.vel_x[body_idx] = bodies_.vel_y[body_idx] = bodies_.vel_z[body_idx] = 0.0f;
    bodies_.omega_x[body_idx] = bodies_.omega_y[body_idx] = bodies_.omega_z[body_idx] = 0.0f;
}

void XPBDSolver::translate_dynamic_bodies(const Vec3 &delta) {
    for (int32_t i = 0; i < bodies_.active_count; ++i) {
        if (bodies_.body_mode[i] != static_cast<int32_t>(BodyMode::KINEMATIC)) {
            bodies_.pos_x[i] += delta.x;
            bodies_.pos_y[i] += delta.y;
            bodies_.pos_z[i] += delta.z;
            bodies_.prev_pos_x[i] += delta.x;
            bodies_.prev_pos_y[i] += delta.y;
            bodies_.prev_pos_z[i] += delta.z;
        }
    }
}

void XPBDSolver::transform_dynamic_body(
    int32_t body_idx,
    const Vec3 &pivot_from,
    const Vec3 &pivot_to,
    const Quat &delta_rot,
    float trans_blend,
    float rot_blend
) {
    if (body_idx < 0 || body_idx >= bodies_.active_count) {
        return;
    }
    if (bodies_.body_mode[body_idx] == static_cast<int32_t>(BodyMode::KINEMATIC)) {
        return;
    }

    const float tb = std::min(1.0f, std::max(0.0f, trans_blend));
    const float rb = std::min(1.0f, std::max(0.0f, rot_blend));
    Quat drot = quat_normalize(delta_rot);
    if (drot.w < 0.0f) {
        drot = {-drot.x, -drot.y, -drot.z, -drot.w};
    }
    const Quat q_step = (rb > 1e-6f) ? quat_slerp(Quat::identity(), drot, rb) : Quat::identity();
    const Vec3 dp_trans = (pivot_to - pivot_from) * tb;

    const Vec3 pos{bodies_.pos_x[body_idx], bodies_.pos_y[body_idx], bodies_.pos_z[body_idx]};
    const Vec3 ppos{bodies_.prev_pos_x[body_idx], bodies_.prev_pos_y[body_idx], bodies_.prev_pos_z[body_idx]};
    const Quat q{bodies_.quat_x[body_idx], bodies_.quat_y[body_idx], bodies_.quat_z[body_idx], bodies_.quat_w[body_idx]};
    const Quat pq{bodies_.prev_quat_x[body_idx], bodies_.prev_quat_y[body_idx], bodies_.prev_quat_z[body_idx], bodies_.prev_quat_w[body_idx]};

    const Vec3 new_pos = pivot_from + quat_rotate(q_step, pos - pivot_from) + dp_trans;
    const Vec3 new_ppos = pivot_from + quat_rotate(q_step, ppos - pivot_from) + dp_trans;
    const Quat new_q = quat_normalize(quat_mul(q_step, q));
    const Quat new_pq = quat_normalize(quat_mul(q_step, pq));

    bodies_.pos_x[body_idx] = new_pos.x;
    bodies_.pos_y[body_idx] = new_pos.y;
    bodies_.pos_z[body_idx] = new_pos.z;
    bodies_.prev_pos_x[body_idx] = new_ppos.x;
    bodies_.prev_pos_y[body_idx] = new_ppos.y;
    bodies_.prev_pos_z[body_idx] = new_ppos.z;

    bodies_.quat_x[body_idx] = new_q.x;
    bodies_.quat_y[body_idx] = new_q.y;
    bodies_.quat_z[body_idx] = new_q.z;
    bodies_.quat_w[body_idx] = new_q.w;
    bodies_.prev_quat_x[body_idx] = new_pq.x;
    bodies_.prev_quat_y[body_idx] = new_pq.y;
    bodies_.prev_quat_z[body_idx] = new_pq.z;
    bodies_.prev_quat_w[body_idx] = new_pq.w;

    if (rb > 1e-6f) {
        const Vec3 vel{bodies_.vel_x[body_idx], bodies_.vel_y[body_idx], bodies_.vel_z[body_idx]};
        const Vec3 omega{bodies_.omega_x[body_idx], bodies_.omega_y[body_idx], bodies_.omega_z[body_idx]};
        const Vec3 nvel = quat_rotate(q_step, vel);
        const Vec3 nomega = quat_rotate(q_step, omega);
        bodies_.vel_x[body_idx] = nvel.x;
        bodies_.vel_y[body_idx] = nvel.y;
        bodies_.vel_z[body_idx] = nvel.z;
        bodies_.omega_x[body_idx] = nomega.x;
        bodies_.omega_y[body_idx] = nomega.y;
        bodies_.omega_z[body_idx] = nomega.z;
    }
}

void XPBDSolver::damp_dynamic_velocities(float linear_factor, float angular_factor) {
    const float lf = std::min(1.0f, std::max(0.0f, linear_factor));
    const float af = std::min(1.0f, std::max(0.0f, angular_factor));
    for (int32_t i = 0; i < bodies_.active_count; ++i) {
        if (bodies_.body_mode[i] != static_cast<int32_t>(BodyMode::KINEMATIC)) {
            bodies_.vel_x[i] *= lf;
            bodies_.vel_y[i] *= lf;
            bodies_.vel_z[i] *= lf;
            bodies_.omega_x[i] *= af;
            bodies_.omega_y[i] *= af;
            bodies_.omega_z[i] *= af;
        }
    }
}

void XPBDSolver::blend_dynamic_body_toward(
    int32_t body_idx,
    const Vec3 &target_pos,
    const Quat &target_quat,
    float alpha
) {
    if (body_idx < 0 || body_idx >= bodies_.active_count) {
        return;
    }
    if (bodies_.body_mode[body_idx] == static_cast<int32_t>(BodyMode::KINEMATIC)) {
        return;
    }
    const float a = std::min(1.0f, std::max(0.0f, alpha));
    if (a <= 1e-6f) {
        return;
    }
    const Vec3 pos{bodies_.pos_x[body_idx], bodies_.pos_y[body_idx], bodies_.pos_z[body_idx]};
    const Quat q{bodies_.quat_x[body_idx], bodies_.quat_y[body_idx], bodies_.quat_z[body_idx], bodies_.quat_w[body_idx]};
    const Vec3 np = lerp(pos, target_pos, a);
    const Quat nq = quat_slerp(q, quat_normalize(target_quat), a);
    bodies_.pos_x[body_idx] = bodies_.prev_pos_x[body_idx] = np.x;
    bodies_.pos_y[body_idx] = bodies_.prev_pos_y[body_idx] = np.y;
    bodies_.pos_z[body_idx] = bodies_.prev_pos_z[body_idx] = np.z;
    bodies_.quat_x[body_idx] = bodies_.prev_quat_x[body_idx] = nq.x;
    bodies_.quat_y[body_idx] = bodies_.prev_quat_y[body_idx] = nq.y;
    bodies_.quat_z[body_idx] = bodies_.prev_quat_z[body_idx] = nq.z;
    bodies_.quat_w[body_idx] = bodies_.prev_quat_w[body_idx] = nq.w;
}

void XPBDSolver::set_pose_drive_target(int32_t drive_idx, const Quat &target_rel_quat) {
    if (drive_idx < 0 || drive_idx >= static_cast<int32_t>(pose_drive_descs_.size())) {
        return;
    }
    const Quat q = quat_normalize(target_rel_quat);
    pose_drive_descs_[static_cast<size_t>(drive_idx)].target_rel_quat = q;
    if (!topology_dirty_ && drive_idx < static_cast<int32_t>(batches_.pose_drive_slots.size())) {
        const BatchSlot slot = batches_.pose_drive_slots[static_cast<size_t>(drive_idx)];
        if (slot.batch_idx >= 0 && slot.lane_idx >= 0) {
            auto &b = batches_.pose_drive_batches[static_cast<size_t>(slot.batch_idx)];
            const size_t lane = static_cast<size_t>(slot.lane_idx);
            b.tq_x[lane] = q.x;
            b.tq_y[lane] = q.y;
            b.tq_z[lane] = q.z;
            b.tq_w[lane] = q.w;
        }
    }
}

void XPBDSolver::set_pose_drive_compliance(int32_t drive_idx, float compliance) {
    if (drive_idx < 0 || drive_idx >= static_cast<int32_t>(pose_drive_descs_.size())) {
        return;
    }
    const float c = std::max(0.0f, compliance);
    pose_drive_descs_[static_cast<size_t>(drive_idx)].compliance = c;
    if (!topology_dirty_ && drive_idx < static_cast<int32_t>(batches_.pose_drive_slots.size())) {
        const BatchSlot slot = batches_.pose_drive_slots[static_cast<size_t>(drive_idx)];
        if (slot.batch_idx >= 0 && slot.lane_idx >= 0) {
            batches_.pose_drive_batches[static_cast<size_t>(slot.batch_idx)].compliance[static_cast<size_t>(slot.lane_idx)] = c;
        }
    }
}

void XPBDSolver::set_colliders(const std::vector<ColliderData> &colliders) {
    set_colliders_raw(colliders.data(), static_cast<int32_t>(colliders.size()));
}

void XPBDSolver::set_colliders_raw(const ColliderData *colliders, int32_t count) {
    if (!colliders || count <= 0) {
        colliders_.clear();
        return;
    }
    colliders_.assign(colliders, colliders + count);
    for (auto &c : colliders_) {
        prepare_collider(c);
    }
}

void XPBDSolver::set_world_contact_planes(const std::vector<WorldContactPlane> &planes) {
    set_world_contact_planes_raw(planes.data(), static_cast<int32_t>(planes.size()));
}

void XPBDSolver::set_world_contact_planes_raw(const WorldContactPlane *planes, int32_t count) {
    if (!planes || count <= 0) {
        world_planes_.clear();
        return;
    }
    world_planes_.assign(planes, planes + count);
}

void XPBDSolver::apply_impulse(int32_t body_idx, const Vec3 &impulse, const Vec3 &world_offset) {
    if (body_idx < 0 || body_idx >= bodies_.active_count) {
        return;
    }
    if (bodies_.body_mode[body_idx] == static_cast<int32_t>(BodyMode::KINEMATIC)) {
        return;
    }
    const float im = bodies_.inv_mass[body_idx];
    bodies_.vel_x[body_idx] += impulse.x * im;
    bodies_.vel_y[body_idx] += impulse.y * im;
    bodies_.vel_z[body_idx] += impulse.z * im;

    const Quat q{bodies_.quat_x[body_idx], bodies_.quat_y[body_idx], bodies_.quat_z[body_idx], bodies_.quat_w[body_idx]};
    const Vec3 domega = apply_world_inv_inertia_scalar(bodies_, body_idx, q, cross(world_offset, impulse));
    bodies_.omega_x[body_idx] += domega.x;
    bodies_.omega_y[body_idx] += domega.y;
    bodies_.omega_z[body_idx] += domega.z;
}

void XPBDSolver::apply_explosion(const Vec3 &center, float strength, float radius) {
    if (radius <= 1e-6f) {
        return;
    }
    const float r2 = radius * radius;
    for (int32_t i = 0; i < bodies_.active_count; ++i) {
        if (bodies_.body_mode[i] == static_cast<int32_t>(BodyMode::KINEMATIC)) {
            continue;
        }
        const Vec3 p{bodies_.pos_x[i], bodies_.pos_y[i], bodies_.pos_z[i]};
        const Vec3 diff = p - center;
        const float d2 = length_sq(diff);
        if (d2 >= r2) {
            continue;
        }
        const float d = std::sqrt(std::max(d2, 1e-8f));
        const Vec3 dir = d > 1e-5f ? (diff / d) : Vec3{0.0f, 1.0f, 0.0f};
        const float falloff = 1.0f - (d / radius);
        apply_impulse(i, dir * (strength * falloff), {0.0f, 0.0f, 0.0f});
    }
}

void XPBDSolver::set_grab(
    int32_t body_idx,
    const Vec3 &local_anchor,
    const Vec3 &world_target,
    float compliance,
    float damping
) {
    GrabConstraint g;
    g.body_idx = body_idx;
    g.local_anchor = local_anchor;
    g.world_target = world_target;
    g.compliance = compliance;
    g.damping = damping;
    set_grab_multi({g});
}

void XPBDSolver::set_grab_multi(const std::vector<GrabConstraint> &items) {
    set_grab_multi_raw(items.data(), static_cast<int32_t>(items.size()));
}

void XPBDSolver::set_grab_multi_raw(const GrabConstraint *items, int32_t count) {
    grabs_.clear();
    if (!items || count <= 0) {
        return;
    }
    grabs_.reserve(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const GrabConstraint &in = items[i];
        if (in.body_idx < 0 || in.body_idx >= bodies_.active_count) {
            continue;
        }
        if (bodies_.body_mode[in.body_idx] == static_cast<int32_t>(BodyMode::KINEMATIC) ||
            bodies_.inv_mass[in.body_idx] <= 0.0f) {
            continue;
        }
        GrabConstraint g = in;
        g.active = true;
        g.compliance = std::max(0.0f, in.compliance);
        g.damping = std::max(0.0f, in.damping);
        g.lambda = 0.0f;
        grabs_.push_back(g);
    }
}

void XPBDSolver::update_grab_target(const Vec3 &world_target) {
    if (!grabs_.empty() && grabs_[0].active) {
        grabs_[0].world_target = world_target;
    }
}

void XPBDSolver::update_grab_targets_multi(const std::vector<Vec3> &targets) {
    update_grab_targets_multi_raw(targets.data(), static_cast<int32_t>(targets.size()));
}

void XPBDSolver::update_grab_targets_multi_raw(const Vec3 *targets, int32_t count) {
    if (!targets || count <= 0) {
        return;
    }
    const size_t n = std::min(grabs_.size(), static_cast<size_t>(count));
    for (size_t i = 0; i < n; ++i) {
        if (grabs_[i].active) {
            grabs_[i].world_target = targets[i];
        }
    }
}

void XPBDSolver::clear_grab() {
    grabs_.clear();
}

Vec3 XPBDSolver::get_grab_anchor_world_at(int32_t grab_idx) const {
    if (grab_idx < 0 || grab_idx >= static_cast<int32_t>(grabs_.size())) {
        return {0.0f, 0.0f, 0.0f};
    }
    const GrabConstraint &g = grabs_[static_cast<size_t>(grab_idx)];
    if (!g.active || g.body_idx < 0 || g.body_idx >= bodies_.active_count) {
        return {0.0f, 0.0f, 0.0f};
    }
    return get_body_pos(g.body_idx) + quat_rotate(get_body_quat(g.body_idx), g.local_anchor);
}

Vec3 XPBDSolver::get_grab_anchor_world() const {
    return get_grab_anchor_world_at(0);
}

void XPBDSolver::solve_grab_position(float dt_s) {
    if (grabs_.empty()) {
        return;
    }
    const float inv_dt2 = 1.0f / (dt_s * dt_s);
    for (GrabConstraint &g : grabs_) {
        if (!g.active || g.body_idx < 0 || g.body_idx >= bodies_.active_count) {
            continue;
        }
        const int32_t a = g.body_idx;
        if (bodies_.body_mode[a] == static_cast<int32_t>(BodyMode::KINEMATIC) || bodies_.inv_mass[a] <= 0.0f) {
            continue;
        }
        const Vec3 xa{bodies_.pos_x[a], bodies_.pos_y[a], bodies_.pos_z[a]};
        const Quat qa{bodies_.quat_x[a], bodies_.quat_y[a], bodies_.quat_z[a], bodies_.quat_w[a]};
        const Vec3 ra = quat_rotate(qa, g.local_anchor);
        const Vec3 pa = xa + ra;
        const Vec3 diff = pa - g.world_target;
        const float c = length(diff);
        if (c <= 1e-6f) {
            continue;
        }
        const Vec3 n = diff / c;
        const Vec3 lv = quat_inv_rotate(qa, cross(ra, n));
        const Vec3 ld{lv.x * bodies_.inv_ix[a], lv.y * bodies_.inv_iy[a], lv.z * bodies_.inv_iz[a]};
        const float w = bodies_.inv_mass[a] + dot(lv, ld);
        if (w <= 1e-12f) {
            continue;
        }
        const float alpha_tilde = g.compliance * inv_dt2;
        const float dlam = (-c - alpha_tilde * g.lambda) / (w + alpha_tilde);
        g.lambda += dlam;
        const float im = bodies_.inv_mass[a];
        bodies_.pos_x[a] += n.x * (dlam * im);
        bodies_.pos_y[a] += n.y * (dlam * im);
        bodies_.pos_z[a] += n.z * (dlam * im);
        const Quat nq = integrate_quat_scalar(qa, quat_rotate(qa, ld * dlam));
        bodies_.quat_x[a] = nq.x;
        bodies_.quat_y[a] = nq.y;
        bodies_.quat_z[a] = nq.z;
        bodies_.quat_w[a] = nq.w;
    }
}

void XPBDSolver::step(float delta_time) {
    if (topology_dirty_) {
        compile_topology();
    }

    const KernelDispatch &kernels = get_kernel_dispatch(settings_.backend);
    stats_.active_backend = kernels.backend;
    stats_.body_count = bodies_.active_count;
    stats_.positional_count = static_cast<int32_t>(positional_descs_.size());
    stats_.angular_count = static_cast<int32_t>(angular_descs_.size());
    stats_.drive_count = static_cast<int32_t>(pose_drive_descs_.size());
    stats_.distance_count = static_cast<int32_t>(distance_descs_.size());
    stats_.color_count = batches_.max_colors;
    stats_.substeps_executed = 0;
    stats_.step_us = 0.0;
    stats_.integrate_us = 0.0;
    stats_.constraints_us = 0.0;
    stats_.collision_us = 0.0;
    stats_.velocity_us = 0.0;

    if (bodies_.active_count <= 0) {
        last_contacts_.clear();
        stats_.active_contacts = 0;
        return;
    }

    const float clamped_dt = std::min(std::max(delta_time, 0.0f), std::max(1e-4f, settings_.max_delta));
    if (clamped_dt <= 1e-6f) {
        stats_.active_contacts = static_cast<int32_t>(last_contacts_.size());
        return;
    }

    const auto t_start = std::chrono::steady_clock::now();

    if (settings_.step_mode == StepMode::FIXED_ACCUMULATOR) {
        const float fixed_dt = std::max(1e-4f, settings_.fixed_timestep);
        accumulator_ += clamped_dt;
        float rem = accumulator_;
        int32_t steps_to_run = 0;
        while (rem >= fixed_dt && steps_to_run < 4) {
            rem -= fixed_dt;
            ++steps_to_run;
        }
        for (int32_t s = 0; s < steps_to_run; ++s) {
            const float t0 = static_cast<float>(s) / static_cast<float>(steps_to_run);
            const float t1 = static_cast<float>(s + 1) / static_cast<float>(steps_to_run);
            step_once(fixed_dt, t0, t1);
            accumulator_ -= fixed_dt;
        }
        if (steps_to_run >= 4 && accumulator_ > fixed_dt) {
            accumulator_ = std::fmod(accumulator_, fixed_dt);
        }
    } else {
        const float max_chunk_dt = 1.0f / 55.0f;
        if (clamped_dt > max_chunk_dt) {
            const int32_t chunks = std::min<int32_t>(3, static_cast<int32_t>(std::ceil(clamped_dt / (1.0f / 60.0f))));
            const float chunk_dt = clamped_dt / static_cast<float>(chunks);
            for (int32_t ch = 0; ch < chunks; ++ch) {
                const float t0 = static_cast<float>(ch) / static_cast<float>(chunks);
                const float t1 = static_cast<float>(ch + 1) / static_cast<float>(chunks);
                step_once(chunk_dt, t0, t1);
            }
        } else {
            step_once(clamped_dt, 0.0f, 1.0f);
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    stats_.step_us = std::chrono::duration<double, std::micro>(t_end - t_start).count();
}

void XPBDSolver::step_coupled_slice(
    float slice_dt,
    float t_kin_start,
    float t_kin_end,
    int32_t substep_override,
    bool reset_stats
) {
    if (topology_dirty_) {
        compile_topology();
    }
    const KernelDispatch &kernels = get_kernel_dispatch(settings_.backend);
    stats_.active_backend = kernels.backend;
    stats_.body_count = bodies_.active_count;
    stats_.positional_count = static_cast<int32_t>(positional_descs_.size());
    stats_.angular_count = static_cast<int32_t>(angular_descs_.size());
    stats_.drive_count = static_cast<int32_t>(pose_drive_descs_.size());
    stats_.distance_count = static_cast<int32_t>(distance_descs_.size());
    stats_.color_count = batches_.max_colors;
    if (reset_stats) {
        stats_.substeps_executed = 0;
        stats_.step_us = 0.0;
        stats_.integrate_us = 0.0;
        stats_.constraints_us = 0.0;
        stats_.collision_us = 0.0;
        stats_.velocity_us = 0.0;
    }

    if (bodies_.active_count <= 0) {
        last_contacts_.clear();
        stats_.active_contacts = 0;
        return;
    }

    const float clamped_dt = std::min(std::max(slice_dt, 0.0f), std::max(1e-4f, settings_.max_delta));
    if (clamped_dt <= 1e-6f) {
        stats_.active_contacts = static_cast<int32_t>(last_contacts_.size());
        return;
    }

    const auto t_start = std::chrono::steady_clock::now();
    step_once(clamped_dt, t_kin_start, t_kin_end, substep_override);
    const auto t_end = std::chrono::steady_clock::now();
    stats_.step_us += std::chrono::duration<double, std::micro>(t_end - t_start).count();
}

void XPBDSolver::step_once(float step_dt, float t_kin_start, float t_kin_end, int32_t substep_override) {
    const KernelDispatch &kernels = get_kernel_dispatch(settings_.backend);
    const int32_t substeps = (substep_override > 0) ? substep_override : std::max(1, settings_.substeps);
    const int32_t iterations = std::max(1, settings_.solver_iterations);
    const float dt_s = step_dt / static_cast<float>(substeps);

    using clock = std::chrono::steady_clock;

    for (int32_t sub = 0; sub < substeps; ++sub) {
        const float frac = static_cast<float>(sub + 1) / static_cast<float>(substeps);
        const float t_kin = t_kin_start + (t_kin_end - t_kin_start) * frac;

        for (auto &b : batches_.positional_batches) {
            std::fill(b.lambda.begin(), b.lambda.end(), 0.0f);
        }
        for (auto &b : batches_.angular_batches) {
            std::fill(b.lambda_align.begin(), b.lambda_align.end(), 0.0f);
            std::fill(b.lambda_limit.begin(), b.lambda_limit.end(), 0.0f);
        }
        for (auto &b : batches_.pose_drive_batches) {
            std::fill(b.lambda.begin(), b.lambda.end(), 0.0f);
        }
        for (auto &b : batches_.distance_batches) {
            std::fill(b.lambda.begin(), b.lambda.end(), 0.0f);
        }
        for (auto &g : grabs_) {
            g.lambda = 0.0f;
        }
        for (auto &e : effectors_) {
            e.lambda_pos = 0.0f;
            e.lambda_rot = 0.0f;
            e.lambda_pole = 0.0f;
        }

        const auto t0 = clock::now();
        kernels.integrate_bodies(bodies_, dt_s, t_kin, sim_time_, settings_);
        const auto t1 = clock::now();
        stats_.integrate_us += std::chrono::duration<double, std::micro>(t1 - t0).count();

        const auto t2 = clock::now();
        for (int32_t iter = 0; iter < iterations; ++iter) {
            for (auto &b : batches_.distance_batches) {
                kernels.solve_distance_batch(bodies_, b, dt_s);
            }
            if (!grabs_.empty()) {
                solve_grab_position(dt_s);
            }
            if (!effectors_.empty()) {
                solve_effectors_position(dt_s);
            }
            if (com_target_.active) {
                solve_com_balance_position(dt_s, false, com_target_.compliance);
            }
            for (auto &b : batches_.positional_batches) {
                kernels.solve_positional_batch(bodies_, b, dt_s);
            }
            for (auto &b : batches_.pose_drive_batches) {
                kernels.solve_pose_drive_batch(bodies_, b, dt_s);
            }
            for (auto &b : batches_.angular_batches) {
                kernels.solve_angular_limit_batch(bodies_, b, dt_s);
            }
            if (!coupled_joint_descs_.empty()) {
                solve_coupled_joints_position(dt_s);
            }
        }
        if (!batches_.positional_batches.empty()) {
            const int32_t nb = static_cast<int32_t>(batches_.positional_batches.size());
            for (int32_t pass = 0; pass < 3; ++pass) {
                if ((pass & 1) == 0) {
                    for (int32_t bi = 0; bi < nb; ++bi) {
                        kernels.solve_positional_batch(bodies_, batches_.positional_batches[static_cast<size_t>(bi)], dt_s);
                    }
                } else {
                    for (int32_t bi = nb - 1; bi >= 0; --bi) {
                        kernels.solve_positional_batch(bodies_, batches_.positional_batches[static_cast<size_t>(bi)], dt_s);
                    }
                }
            }
        }
        const auto t3 = clock::now();
        stats_.constraints_us += std::chrono::duration<double, std::micro>(t3 - t2).count();

        const auto t4 = clock::now();
        contacts_.clear();
        if (!colliders_.empty()) {
            kernels.detect_analytical_contacts(
                bodies_,
                colliders_.data(),
                static_cast<int32_t>(colliders_.size()),
                contacts_
            );
        }
        if (settings_.enable_self_collision) {
            broadphase_.detect_self_contacts_substep(bodies_, contacts_, kernels, sub, substeps, dt_s);
        }
        if (!world_planes_.empty()) {
            append_world_plane_contacts();
        }

        if (!contacts_.empty()) {
            pre_rel_vn_.resize(contacts_.size());
            kernels.compute_pre_rel_vn(bodies_, contacts_.data(), contacts_.size(), pre_rel_vn_.data());
            kernels.solve_contacts_position(bodies_, contacts_.data(), contacts_.size(), settings_, dt_s, false);
            if (!batches_.positional_batches.empty()) {
                for (auto &b : batches_.positional_batches) {
                    kernels.solve_positional_batch(bodies_, b, dt_s);
                }
            }
            kernels.solve_contacts_position(bodies_, contacts_.data(), contacts_.size(), settings_, dt_s, true);
        }
        const auto t5 = clock::now();
        stats_.collision_us += std::chrono::duration<double, std::micro>(t5 - t4).count();

        const auto t6 = clock::now();
        kernels.derive_velocities(
            bodies_,
            dt_s,
            settings_.max_linear_velocity,
            settings_.max_angular_velocity,
            settings_.sleep_linear_threshold,
            settings_.sleep_angular_threshold
        );
        if (!grabs_.empty()) {
            for (const auto &g : grabs_) {
                if (g.active && g.body_idx >= 0 && g.body_idx < bodies_.active_count && g.damping > 0.0f) {
                    const int32_t ga = g.body_idx;
                    const float damp = std::exp(-g.damping * dt_s);
                    bodies_.vel_x[ga] *= damp;
                    bodies_.vel_y[ga] *= damp;
                    bodies_.vel_z[ga] *= damp;
                    bodies_.omega_x[ga] *= damp;
                    bodies_.omega_y[ga] *= damp;
                    bodies_.omega_z[ga] *= damp;
                }
            }
        }
        if (!contacts_.empty()) {
            kernels.solve_contacts_velocity(
                bodies_,
                contacts_.data(),
                contacts_.size(),
                pre_rel_vn_.data(),
                vel_cache_scratch_,
                settings_,
                dt_s
            );
        }
        for (const auto &b : batches_.pose_drive_batches) {
            if (b.has_damping) {
                kernels.solve_joint_damping_batch(
                    bodies_, b.body_a.data(), b.body_b.data(), b.damping.data(), b.count, dt_s
                );
            }
        }
        for (const auto &b : batches_.positional_batches) {
            if (b.has_damping) {
                kernels.solve_joint_damping_batch(
                    bodies_, b.body_a.data(), b.body_b.data(), b.damping.data(), b.count, dt_s
                );
            }
        }
        const auto t7 = clock::now();
        stats_.velocity_us += std::chrono::duration<double, std::micro>(t7 - t6).count();

        sim_time_ += dt_s;
        ++stats_.substeps_executed;
        if (sub == substeps - 1) {
            last_contacts_ = contacts_;
            stats_.active_contacts = static_cast<int32_t>(last_contacts_.size());
        }
    }
}

void XPBDSolver::append_world_plane_contacts() {
    for (const auto &wp : world_planes_) {
        const int32_t idx = wp.body_idx;
        if (idx < 0 || idx >= bodies_.active_count) {
            continue;
        }
        if (bodies_.body_mode[idx] == static_cast<int32_t>(BodyMode::KINEMATIC)) {
            continue;
        }
        const Vec3 pos{bodies_.pos_x[idx], bodies_.pos_y[idx], bodies_.pos_z[idx]};
        const Quat q{bodies_.quat_x[idx], bodies_.quat_y[idx], bodies_.quat_z[idx], bodies_.quat_w[idx]};
        const Vec3 n = normalize_safe(wp.normal, {0.0f, 1.0f, 0.0f});
        const float r = bodies_.shape_radius[idx];

        auto test_pt = [&](const Vec3 &pt, float rad) {
            const float d = dot(pt - wp.point, n);
            const float pen = rad - d;
            if (pen > 0.0f) {
                ContactRecord rec;
                rec.body_a = idx;
                rec.body_b = -2;
                rec.local_r_a = quat_inv_rotate(q, (pt - n * rad) - pos);
                rec.world_point_b = pt - n * d;
                rec.normal = n;
                rec.penetration = pen;
                rec.friction = wp.friction;
                rec.restitution = wp.restitution;
                contacts_.push_back(rec);
            }
        };

        if (bodies_.shape_type[idx] == static_cast<int32_t>(BodyShapeType::SHAPE_SPHERE)) {
            test_pt(pos, r);
        } else if (bodies_.shape_type[idx] == static_cast<int32_t>(BodyShapeType::SHAPE_BOX) ||
                   bodies_.shape_type[idx] == static_cast<int32_t>(BodyShapeType::SHAPE_ROUNDED_BOX)) {
            const Quat sq{bodies_.shape_qx[idx], bodies_.shape_qy[idx], bodies_.shape_qz[idx], bodies_.shape_qw[idx]};
            const Quat q_shape = quat_mul(q, sq);
            const Vec3 core{bodies_.box_core_x[idx], bodies_.box_core_y[idx], bodies_.box_core_z[idx]};
            const float cr = bodies_.box_eff_cr[idx];
            const int nx = core.x > 1e-5f ? 2 : 1;
            const int ny = core.y > 1e-5f ? 2 : 1;
            const int nz = core.z > 1e-5f ? 2 : 1;
            for (int ix = 0; ix < nx; ++ix) {
                const float px = (nx == 1) ? 0.0f : (ix == 0 ? -core.x : core.x);
                for (int iy = 0; iy < ny; ++iy) {
                    const float py = (ny == 1) ? 0.0f : (iy == 0 ? -core.y : core.y);
                    for (int iz = 0; iz < nz; ++iz) {
                        const float pz = (nz == 1) ? 0.0f : (iz == 0 ? -core.z : core.z);
                        test_pt(pos + quat_rotate(q_shape, {px, py, pz}), cr);
                    }
                }
            }
        } else {
            const Vec3 ax = quat_rotate(q, {bodies_.shape_axis_x[idx], bodies_.shape_axis_y[idx], bodies_.shape_axis_z[idx]});
            const float hl = bodies_.shape_half_length[idx];
            test_pt(pos - ax * hl, r);
            test_pt(pos + ax * hl, r);
        }
    }
}

void XPBDSolver::apply_body_impulse_internal(
    int32_t idx,
    const Vec3 &p,
    const Vec3 &r_world,
    bool is_pos_level
) {
    if (idx < 0 || idx >= bodies_.active_count) {
        return;
    }
    if (bodies_.body_mode[idx] == static_cast<int32_t>(BodyMode::KINEMATIC)) {
        return;
    }
    const float im = bodies_.inv_mass[idx];
    const Quat q{bodies_.quat_x[idx], bodies_.quat_y[idx], bodies_.quat_z[idx], bodies_.quat_w[idx]};
    const Vec3 d_ang = apply_world_inv_inertia_scalar(bodies_, idx, q, cross(r_world, p));

    if (is_pos_level) {
        bodies_.pos_x[idx] += p.x * im;
        bodies_.pos_y[idx] += p.y * im;
        bodies_.pos_z[idx] += p.z * im;
        const Quat nq = integrate_quat_scalar(q, d_ang);
        bodies_.quat_x[idx] = nq.x;
        bodies_.quat_y[idx] = nq.y;
        bodies_.quat_z[idx] = nq.z;
        bodies_.quat_w[idx] = nq.w;
    } else {
        bodies_.vel_x[idx] += p.x * im;
        bodies_.vel_y[idx] += p.y * im;
        bodies_.vel_z[idx] += p.z * im;
        bodies_.omega_x[idx] += d_ang.x;
        bodies_.omega_y[idx] += d_ang.y;
        bodies_.omega_z[idx] += d_ang.z;
    }
}

} // namespace xpbd
