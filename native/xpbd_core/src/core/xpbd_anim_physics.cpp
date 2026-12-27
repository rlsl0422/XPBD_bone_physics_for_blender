#include "xpbd_solver.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace xpbd {

namespace {

inline Vec3 compute_bodies_com(const RigidBodySoA &b, float &out_total_mass) {
    float m_sum = 0.0f;
    Vec3 p_sum{0.0f, 0.0f, 0.0f};
    for (int32_t i = 0; i < b.active_count; ++i) {
        if (b.body_mode[i] == static_cast<int32_t>(BodyMode::KINEMATIC) || b.inv_mass[i] <= 0.0f) {
            continue;
        }
        const float m = 1.0f / b.inv_mass[i];
        m_sum += m;
        p_sum.x += m * b.pos_x[i];
        p_sum.y += m * b.pos_y[i];
        p_sum.z += m * b.pos_z[i];
    }
    out_total_mass = m_sum;
    return (m_sum > 1e-6f) ? (p_sum / m_sum) : Vec3{0.0f, 0.0f, 0.0f};
}

inline Vec3 world_angular_momentum_body(
    const RigidBodySoA &b,
    int32_t idx,
    const Vec3 &com_pos,
    const Vec3 &com_vel
) {
    const float m = 1.0f / b.inv_mass[idx];
    const Vec3 r{b.pos_x[idx] - com_pos.x, b.pos_y[idx] - com_pos.y, b.pos_z[idx] - com_pos.z};
    const Vec3 v_rel{b.vel_x[idx] - com_vel.x, b.vel_y[idx] - com_vel.y, b.vel_z[idx] - com_vel.z};
    const Vec3 L_orb = cross(r, v_rel * m);

    const Quat q{b.quat_x[idx], b.quat_y[idx], b.quat_z[idx], b.quat_w[idx]};
    const Vec3 omega_w{b.omega_x[idx], b.omega_y[idx], b.omega_z[idx]};
    const Vec3 omega_l = quat_inv_rotate(q, omega_w);
    const float ix = (b.inv_ix[idx] > 1e-6f) ? (1.0f / b.inv_ix[idx]) : 0.0f;
    const float iy = (b.inv_iy[idx] > 1e-6f) ? (1.0f / b.inv_iy[idx]) : 0.0f;
    const float iz = (b.inv_iz[idx] > 1e-6f) ? (1.0f / b.inv_iz[idx]) : 0.0f;
    const Vec3 L_spin = quat_rotate(q, {ix * omega_l.x, iy * omega_l.y, iz * omega_l.z});
    return L_orb + L_spin;
}

} // namespace

ComTelemetry XPBDSolver::compute_com_telemetry(float floor_z) const {
    ComTelemetry out{};
    float total_mass = 0.0f;
    const Vec3 com = compute_bodies_com(bodies_, total_mass);
    out.total_mass = total_mass;
    out.com_pos[0] = com.x;
    out.com_pos[1] = com.y;
    out.com_pos[2] = com.z;
    out.ground_proj[0] = com.x;
    out.ground_proj[1] = com.y;
    out.ground_proj[2] = floor_z;

    if (total_mass <= 1e-6f) {
        out.is_balanced = 1;
        return out;
    }

    Vec3 lin_mom{0.0f, 0.0f, 0.0f};
    for (int32_t i = 0; i < bodies_.active_count; ++i) {
        if (bodies_.body_mode[i] == static_cast<int32_t>(BodyMode::KINEMATIC) || bodies_.inv_mass[i] <= 0.0f) {
            continue;
        }
        const float m = 1.0f / bodies_.inv_mass[i];
        lin_mom.x += m * bodies_.vel_x[i];
        lin_mom.y += m * bodies_.vel_y[i];
        lin_mom.z += m * bodies_.vel_z[i];
    }
    const Vec3 com_vel = lin_mom / total_mass;

    Vec3 ang_mom{0.0f, 0.0f, 0.0f};
    for (int32_t i = 0; i < bodies_.active_count; ++i) {
        if (bodies_.body_mode[i] == static_cast<int32_t>(BodyMode::KINEMATIC) || bodies_.inv_mass[i] <= 0.0f) {
            continue;
        }
        ang_mom += world_angular_momentum_body(bodies_, i, com, com_vel);
    }

    out.com_vel[0] = com_vel.x;
    out.com_vel[1] = com_vel.y;
    out.com_vel[2] = com_vel.z;
    out.linear_momentum[0] = lin_mom.x;
    out.linear_momentum[1] = lin_mom.y;
    out.linear_momentum[2] = lin_mom.z;
    out.angular_momentum[0] = ang_mom.x;
    out.angular_momentum[1] = ang_mom.y;
    out.angular_momentum[2] = ang_mom.z;

    Vec3 sup_center, clamped_com;
    float margin = 0.0f;
    int32_t f_count = 0;
    compute_support_polygon_xy(bodies_, effectors_, com, sup_center, clamped_com, margin, f_count);

    out.support_center[0] = sup_center.x;
    out.support_center[1] = sup_center.y;
    out.support_center[2] = sup_center.z;
    out.balance_margin = margin;
    out.fulcrum_count = f_count;
    out.is_balanced = (f_count == 0 || margin >= -0.01f) ? 1 : 0;
    return out;
}

void XPBDSolver::solve_autophysics_clip(
    const AutoPhysicsClipParams &params,
    const float *in_pos_xyz,
    const float *in_quat_xyzw,
    const int32_t *fulcrum_body_indices,
    const float *fulcrum_local_anchors_xyz,
    int32_t fulcrum_slot_count,
    const uint8_t *in_fulcrum_flags,
    const float *in_body_overlap_weight,
    float *out_pos_xyz,
    float *out_quat_xyzw,
    ComTelemetry *out_telemetry,
    float *out_target_com_xyz,
    uint8_t *out_ballistic_mask
) {
    const int32_t F = params.frame_count;
    const int32_t B = bodies_.active_count;
    if (F <= 0 || B <= 0 || !in_pos_xyz || !in_quat_xyzw || !out_pos_xyz || !out_quat_xyzw) {
        return;
    }

    if (topology_dirty_) {
        compile_topology();
    }

    // Save mutable solver state to restore cleanly after offline clip simulation
    const SimSettings saved_settings = settings_;
    const std::vector<EffectorDesc> saved_effectors = effectors_;
    const ComTargetDesc saved_com_target = com_target_;
    const std::vector<WorldContactPlane> saved_planes = world_planes_;
    std::vector<float> saved_drive_compliances(pose_drive_descs_.size(), 0.005f);
    std::vector<Quat> saved_drive_targets(pose_drive_descs_.size(), Quat::identity());
    for (size_t di = 0; di < pose_drive_descs_.size(); ++di) {
        saved_drive_compliances[di] = pose_drive_descs_[di].compliance;
        saved_drive_targets[di] = pose_drive_descs_[di].target_rel_quat;
    }

    const float fps = std::max(1.0f, params.fps);
    const float frame_dt = 1.0f / fps;
    const Vec3 g{params.gravity[0], params.gravity[1], params.gravity[2]};

    auto read_in_pos = [&](int32_t f, int32_t b) -> Vec3 {
        const size_t off = (static_cast<size_t>(f) * static_cast<size_t>(B) + static_cast<size_t>(b)) * 3u;
        return {in_pos_xyz[off + 0], in_pos_xyz[off + 1], in_pos_xyz[off + 2]};
    };
    auto read_in_quat = [&](int32_t f, int32_t b) -> Quat {
        const size_t off = (static_cast<size_t>(f) * static_cast<size_t>(B) + static_cast<size_t>(b)) * 4u;
        return quat_normalize({in_quat_xyzw[off + 0], in_quat_xyzw[off + 1], in_quat_xyzw[off + 2], in_quat_xyzw[off + 3]});
    };

    // -------------------------------------------------------------------------
    // Stage A: Compute raw CoM curve, identify airborne intervals & parabolic arcs
    // -------------------------------------------------------------------------
    std::vector<Vec3> anim_com(static_cast<size_t>(F), Vec3{0.0f, 0.0f, 0.0f});
    std::vector<int32_t> fulcrum_counts(static_cast<size_t>(F), 0);
    std::vector<uint8_t> ballistic_mask(static_cast<size_t>(F), 0);

    float total_dyn_mass = 0.0f;
    for (int32_t b = 0; b < B; ++b) {
        if (bodies_.body_mode[b] != static_cast<int32_t>(BodyMode::KINEMATIC) && bodies_.inv_mass[b] > 0.0f) {
            total_dyn_mass += 1.0f / bodies_.inv_mass[b];
        }
    }
    if (total_dyn_mass <= 1e-6f) {
        return;
    }

    for (int32_t f = 0; f < F; ++f) {
        Vec3 c{0.0f, 0.0f, 0.0f};
        for (int32_t b = 0; b < B; ++b) {
            if (bodies_.body_mode[b] == static_cast<int32_t>(BodyMode::KINEMATIC) || bodies_.inv_mass[b] <= 0.0f) {
                continue;
            }
            const float m = 1.0f / bodies_.inv_mass[b];
            c += read_in_pos(f, b) * m;
        }
        anim_com[static_cast<size_t>(f)] = c / total_dyn_mass;

        int32_t cnt = 0;
        if (in_fulcrum_flags && fulcrum_body_indices && fulcrum_slot_count > 0) {
            for (int32_t s = 0; s < fulcrum_slot_count; ++s) {
                if (in_fulcrum_flags[static_cast<size_t>(f) * static_cast<size_t>(fulcrum_slot_count) + static_cast<size_t>(s)]) {
                    ++cnt;
                }
            }
        }
        fulcrum_counts[static_cast<size_t>(f)] = cnt;
    }

    std::vector<Vec3> target_com = anim_com;

    if (params.enable_ballistic_lock) {
        int32_t f = 0;
        while (f < F) {
            if (fulcrum_counts[static_cast<size_t>(f)] == 0) {
                const int32_t fa = f;
                while (f < F && fulcrum_counts[static_cast<size_t>(f)] == 0) {
                    ++f;
                }
                const int32_t fb = f - 1;
                if (fa > 0 && fb < F - 1 && (fb - fa + 1) >= 2) {
                    const int32_t f0 = fa - 1;
                    const int32_t f1 = fb + 1;
                    const float T = static_cast<float>(f1 - f0) * frame_dt;
                    const Vec3 c0 = anim_com[static_cast<size_t>(f0)];
                    const Vec3 c1 = anim_com[static_cast<size_t>(f1)];
                    const Vec3 v0 = (c1 - c0 - g * (0.5f * T * T)) / std::max(1e-4f, T);
                    for (int32_t kf = fa; kf <= fb; ++kf) {
                        const float t = static_cast<float>(kf - f0) * frame_dt;
                        target_com[static_cast<size_t>(kf)] = c0 + v0 * t + g * (0.5f * t * t);
                        ballistic_mask[static_cast<size_t>(kf)] = 1;
                    }
                }
            } else {
                ++f;
            }
        }
    }

    const float bal_w = std::min(1.0f, std::max(0.0f, params.balance_weight));
    if (bal_w > 1e-4f && fulcrum_body_indices && fulcrum_slot_count > 0) {
        std::vector<EffectorDesc> tmp_effs;
        for (int32_t f = 0; f < F; ++f) {
            if (fulcrum_counts[static_cast<size_t>(f)] <= 0) {
                continue;
            }
            for (int32_t b = 0; b < B; ++b) {
                const Vec3 p = read_in_pos(f, b);
                const Quat q = read_in_quat(f, b);
                bodies_.pos_x[b] = p.x;
                bodies_.pos_y[b] = p.y;
                bodies_.pos_z[b] = p.z;
                bodies_.quat_x[b] = q.x;
                bodies_.quat_y[b] = q.y;
                bodies_.quat_z[b] = q.z;
                bodies_.quat_w[b] = q.w;
            }
            tmp_effs.clear();
            for (int32_t s = 0; s < fulcrum_slot_count; ++s) {
                if (!in_fulcrum_flags[static_cast<size_t>(f) * static_cast<size_t>(fulcrum_slot_count) + static_cast<size_t>(s)]) {
                    continue;
                }
                const int32_t bi = fulcrum_body_indices[s];
                if (bi < 0 || bi >= B) {
                    continue;
                }
                EffectorDesc e;
                e.body_idx = bi;
                e.mode = EFF_FULCRUM;
                if (fulcrum_local_anchors_xyz) {
                    e.local_anchor = {
                        fulcrum_local_anchors_xyz[s * 3 + 0],
                        fulcrum_local_anchors_xyz[s * 3 + 1],
                        fulcrum_local_anchors_xyz[s * 3 + 2],
                    };
                }
                tmp_effs.push_back(e);
            }
            Vec3 sup_c, clamped_c;
            float margin = 0.0f;
            int32_t f_cnt = 0;
            compute_support_polygon_xy(bodies_, tmp_effs, anim_com[static_cast<size_t>(f)], sup_c, clamped_c, margin, f_cnt);
            if (f_cnt > 0 && margin < 0.0f) {
                target_com[static_cast<size_t>(f)].x = anim_com[static_cast<size_t>(f)].x + (clamped_c.x - anim_com[static_cast<size_t>(f)].x) * bal_w;
                target_com[static_cast<size_t>(f)].y = anim_com[static_cast<size_t>(f)].y + (clamped_c.y - anim_com[static_cast<size_t>(f)].y) * bal_w;
            }
        }
    }

    if (out_target_com_xyz) {
        for (int32_t f = 0; f < F; ++f) {
            out_target_com_xyz[f * 3 + 0] = target_com[static_cast<size_t>(f)].x;
            out_target_com_xyz[f * 3 + 1] = target_com[static_cast<size_t>(f)].y;
            out_target_com_xyz[f * 3 + 2] = target_com[static_cast<size_t>(f)].z;
        }
    }
    if (out_ballistic_mask) {
        std::copy(ballistic_mask.begin(), ballistic_mask.end(), out_ballistic_mask);
    }

    // -------------------------------------------------------------------------
    // Stage B: Full-body forward XPBD tracking pass
    // -------------------------------------------------------------------------
    const int32_t substeps = std::max(1, params.substeps);
    settings_.step_mode = StepMode::VARIABLE_SUBSTEPS;
    settings_.substeps = 1;
    settings_.solver_iterations = std::max(1, params.solver_iterations);
    settings_.gravity = g;
    settings_.max_delta = std::max(0.05f, frame_dt * 1.5f);

    if (params.enable_floor) {
        std::vector<WorldContactPlane> planes;
        planes.reserve(static_cast<size_t>(B));
        for (int32_t b = 0; b < B; ++b) {
            if (bodies_.body_mode[b] != static_cast<int32_t>(BodyMode::KINEMATIC)) {
                WorldContactPlane wp;
                wp.body_idx = b;
                wp.point = {0.0f, 0.0f, params.floor_z};
                wp.normal = {0.0f, 0.0f, 1.0f};
                wp.friction = 0.85f;
                wp.restitution = 0.0f;
                planes.push_back(wp);
            }
        }
        set_world_contact_planes(planes);
    }

    for (int32_t b = 0; b < B; ++b) {
        snap_body_pose(b, read_in_pos(0, b), read_in_quat(0, b));
        if (F >= 2 && bodies_.body_mode[b] != static_cast<int32_t>(BodyMode::KINEMATIC)) {
            const Vec3 p0 = read_in_pos(0, b);
            const Vec3 p1 = read_in_pos(1, b);
            const Vec3 v0 = (p1 - p0) / frame_dt;
            bodies_.vel_x[b] = v0.x;
            bodies_.vel_y[b] = v0.y;
            bodies_.vel_z[b] = v0.z;

            // Initialize frame-0 angular velocity omega so airborne/ragdoll clips inherit spin
            const Quat q0 = read_in_quat(0, b);
            const Quat q1 = read_in_quat(1, b);
            Quat dq = quat_mul(q1, quat_conj(q0));
            if (dq.w < 0.0f) {
                dq = {-dq.x, -dq.y, -dq.z, -dq.w};
            }
            const Vec3 qv{dq.x, dq.y, dq.z};
            const float qv_len = length(qv);
            if (qv_len > 1e-6f) {
                const float angle = 2.0f * std::atan2(qv_len, std::max(0.0f, dq.w));
                const Vec3 w0 = (qv / qv_len) * (angle / frame_dt);
                bodies_.omega_x[b] = w0.x;
                bodies_.omega_y[b] = w0.y;
                bodies_.omega_z[b] = w0.z;
            }
        }
    }

    const float base_stiff = std::min(1.0f, std::max(0.01f, params.pose_stiffness));
    const float overlap = std::min(1.0f, std::max(0.0f, params.overlap_amount));
    const float g_comp = std::min(1.0f, std::max(0.0f, params.gravity_comp_scale));
    if (g_comp > 1e-4f) {
        settings_.gravity = g * (1.0f - g_comp);
    }

    bool has_takeoff_L = false;
    Vec3 takeoff_L{0.0f, 0.0f, 0.0f};
    if (fulcrum_counts[0] == 0 && params.enable_angular_momentum) {
        const ComTelemetry t0 = compute_com_telemetry(params.floor_z);
        takeoff_L = {t0.angular_momentum[0], t0.angular_momentum[1], t0.angular_momentum[2]};
        has_takeoff_L = true;
    }
    Vec3 prev_sim_com = compute_bodies_com(bodies_, total_dyn_mass);

    std::vector<Quat> prev_drive_targets(pose_drive_descs_.size(), Quat::identity());
    std::vector<Quat> curr_drive_targets(pose_drive_descs_.size(), Quat::identity());
    for (size_t di = 0; di < pose_drive_descs_.size(); ++di) {
        const PoseDriveDesc &pd = pose_drive_descs_[di];
        const Quat qa = (pd.body_a >= 0 && pd.body_a < B) ? read_in_quat(0, pd.body_a) : Quat::identity();
        const Quat qb = (pd.body_b >= 0 && pd.body_b < B) ? read_in_quat(0, pd.body_b) : Quat::identity();
        prev_drive_targets[di] = quat_normalize(quat_mul(quat_conj(qa), qb));
        curr_drive_targets[di] = prev_drive_targets[di];
    }

    struct EffPair {
        EffectorDesc start;
        EffectorDesc end;
    };
    std::vector<EffPair> frame_eff_pairs;
    std::vector<EffectorDesc> frame_effs;
    for (int32_t f = 0; f < F; ++f) {
        const int32_t f_prev = std::max(0, f - 1);
        for (size_t di = 0; di < pose_drive_descs_.size(); ++di) {
            const PoseDriveDesc &pd = pose_drive_descs_[di];
            const int32_t ba = pd.body_a;
            const int32_t bb = pd.body_b;
            const Quat qa = (ba >= 0 && ba < B) ? read_in_quat(f, ba) : Quat::identity();
            const Quat qb = (bb >= 0 && bb < B) ? read_in_quat(f, bb) : Quat::identity();
            const Quat rel_q = quat_normalize(quat_mul(quat_conj(qa), qb));
            prev_drive_targets[di] = curr_drive_targets[di];
            curr_drive_targets[di] = rel_q;
            set_pose_drive_target(static_cast<int32_t>(di), rel_q);

            const float ow = (in_body_overlap_weight && bb >= 0 && bb < B)
                                 ? std::min(1.0f, std::max(0.0f, in_body_overlap_weight[bb]))
                                 : 0.35f;
            const float eff_s = std::min(0.995f, std::max(0.02f, base_stiff * (1.0f - 0.85f * overlap * ow)));
            const float comp = (eff_s >= 0.999f) ? 0.0f : (0.5f * std::pow(10.0f, -4.5f * eff_s));
            set_pose_drive_compliance(static_cast<int32_t>(di), comp);
        }

        frame_eff_pairs.clear();
        frame_effs.clear();
        bool use_com_target = false;
        int32_t com_xy_only = 1;
        float com_comp = 0.002f;
        Vec3 frame_com_end = target_com[static_cast<size_t>(f)];

        if (fulcrum_counts[static_cast<size_t>(f)] > 0 && fulcrum_body_indices && fulcrum_slot_count > 0) {
            for (int32_t s = 0; s < fulcrum_slot_count; ++s) {
                if (!in_fulcrum_flags[static_cast<size_t>(f) * static_cast<size_t>(fulcrum_slot_count) + static_cast<size_t>(s)]) {
                    continue;
                }
                const int32_t bi = fulcrum_body_indices[s];
                if (bi < 0 || bi >= B) {
                    continue;
                }
                const Vec3 bp_prev = read_in_pos(f_prev, bi);
                const Quat bq_prev = read_in_quat(f_prev, bi);
                const Vec3 bp_in = read_in_pos(f, bi);
                const Quat bq_in = read_in_quat(f, bi);
                Vec3 la{0.0f, 0.0f, 0.0f};
                if (fulcrum_local_anchors_xyz) {
                    la = {
                        fulcrum_local_anchors_xyz[s * 3 + 0],
                        fulcrum_local_anchors_xyz[s * 3 + 1],
                        fulcrum_local_anchors_xyz[s * 3 + 2],
                    };
                }
                Vec3 wp_prev = bp_prev + quat_rotate(bq_prev, la);
                Vec3 wp = bp_in + quat_rotate(bq_in, la);
                if (params.enable_floor) {
                    if (wp_prev.z < params.floor_z) wp_prev.z = params.floor_z;
                    if (wp.z < params.floor_z) wp.z = params.floor_z;
                }
                EffectorDesc ed_end;
                ed_end.body_idx = bi;
                ed_end.mode = EFF_FULCRUM;
                ed_end.local_anchor = la;
                ed_end.target_pos = wp;
                ed_end.target_quat = bq_in;
                ed_end.pos_compliance = 1e-6f;
                ed_end.rot_compliance = 2e-4f;
                EffectorDesc ed_start = ed_end;
                ed_start.target_pos = wp_prev;
                ed_start.target_quat = bq_prev;
                frame_eff_pairs.push_back({ed_start, ed_end});
                frame_effs.push_back(ed_end);
            }
            set_effectors(frame_effs);
            has_takeoff_L = false;

            if (bal_w > 1e-4f) {
                use_com_target = true;
                com_xy_only = 1;
                com_comp = 1e-5f + (1.0f - bal_w) * 1e-3f;
            }
        } else {
            clear_effectors();
            if (!has_takeoff_L && f > 0 && fulcrum_counts[static_cast<size_t>(f - 1)] > 0) {
                const ComTelemetry t_prev = compute_com_telemetry(params.floor_z);
                takeoff_L = {t_prev.angular_momentum[0], t_prev.angular_momentum[1], t_prev.angular_momentum[2]};
                has_takeoff_L = true;
            }
            if (ballistic_mask[static_cast<size_t>(f)] && params.enable_ballistic_lock) {
                use_com_target = true;
                com_xy_only = 0;
                com_comp = 1e-7f;
            }
        }

        if (f > 0) {
            const float sub_dt = frame_dt / static_cast<float>(substeps);
            const Vec3 com_start = prev_sim_com;
            for (int32_t sub = 0; sub < substeps; ++sub) {
                const float alpha = static_cast<float>(sub + 1) / static_cast<float>(substeps);
                // Smoothly interpolate PoseDrive and Fulcrum targets across substeps (eliminates 6x shock spike!)
                for (size_t di = 0; di < pose_drive_descs_.size(); ++di) {
                    set_pose_drive_target(
                        static_cast<int32_t>(di),
                        quat_slerp(prev_drive_targets[di], curr_drive_targets[di], alpha)
                    );
                }
                if (!frame_eff_pairs.empty()) {
                    frame_effs.resize(frame_eff_pairs.size());
                    for (size_t ei = 0; ei < frame_eff_pairs.size(); ++ei) {
                        EffectorDesc ed = frame_eff_pairs[ei].end;
                        ed.target_pos = lerp(frame_eff_pairs[ei].start.target_pos, frame_eff_pairs[ei].end.target_pos, alpha);
                        ed.target_quat = quat_slerp(frame_eff_pairs[ei].start.target_quat, frame_eff_pairs[ei].end.target_quat, alpha);
                        frame_effs[ei] = ed;
                    }
                    set_effectors(frame_effs);
                }
                if (use_com_target) {
                    ComTargetDesc ct;
                    ct.active = 1;
                    ct.target_pos = lerp(com_start, frame_com_end, alpha);
                    ct.xy_only = com_xy_only;
                    ct.compliance = com_comp;
                    set_com_target(ct);
                } else {
                    clear_com_target();
                }
                step(sub_dt);
            }

            if (params.enable_angular_momentum && has_takeoff_L &&
                fulcrum_counts[static_cast<size_t>(f)] == 0 && last_contacts_.empty()) {
                const ComTelemetry t_now = compute_com_telemetry(params.floor_z);
                const Vec3 L_now{t_now.angular_momentum[0], t_now.angular_momentum[1], t_now.angular_momentum[2]};
                const Vec3 dL = takeoff_L - L_now;
                const Vec3 com_now{t_now.com_pos[0], t_now.com_pos[1], t_now.com_pos[2]};

                // Exact 3x3 centroidal inertia tensor: I_tot = sum(R*I_b*R^T + m*(|r|^2 I3 - r r^T))
                float I[3][3] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
                for (int32_t b = 0; b < B; ++b) {
                    if (bodies_.body_mode[b] == static_cast<int32_t>(BodyMode::KINEMATIC) || bodies_.inv_mass[b] <= 0.0f) {
                        continue;
                    }
                    const float m = 1.0f / bodies_.inv_mass[b];
                    const Vec3 r{bodies_.pos_x[b] - com_now.x, bodies_.pos_y[b] - com_now.y, bodies_.pos_z[b] - com_now.z};
                    const float r2 = length_sq(r);
                    I[0][0] += m * (r2 - r.x * r.x);
                    I[0][1] += m * (-r.x * r.y);
                    I[0][2] += m * (-r.x * r.z);
                    I[1][1] += m * (r2 - r.y * r.y);
                    I[1][2] += m * (-r.y * r.z);
                    I[2][2] += m * (r2 - r.z * r.z);

                    const Quat qb{bodies_.quat_x[b], bodies_.quat_y[b], bodies_.quat_z[b], bodies_.quat_w[b]};
                    const float ix = (bodies_.inv_ix[b] > 1e-6f) ? (1.0f / bodies_.inv_ix[b]) : 0.0f;
                    const float iy = (bodies_.inv_iy[b] > 1e-6f) ? (1.0f / bodies_.inv_iy[b]) : 0.0f;
                    const float iz = (bodies_.inv_iz[b] > 1e-6f) ? (1.0f / bodies_.inv_iz[b]) : 0.0f;
                    const Vec3 ex = quat_rotate(qb, {1.0f, 0.0f, 0.0f});
                    const Vec3 ey = quat_rotate(qb, {0.0f, 1.0f, 0.0f});
                    const Vec3 ez = quat_rotate(qb, {0.0f, 0.0f, 1.0f});
                    I[0][0] += ix * ex.x * ex.x + iy * ey.x * ey.x + iz * ez.x * ez.x;
                    I[0][1] += ix * ex.x * ex.y + iy * ey.x * ey.y + iz * ez.x * ez.y;
                    I[0][2] += ix * ex.x * ex.z + iy * ey.x * ey.z + iz * ez.x * ez.z;
                    I[1][1] += ix * ex.y * ex.y + iy * ey.y * ey.y + iz * ez.y * ez.y;
                    I[1][2] += ix * ex.y * ex.z + iy * ey.y * ey.z + iz * ez.y * ez.z;
                    I[2][2] += ix * ex.z * ex.z + iy * ey.z * ey.z + iz * ez.z * ez.z;
                }
                I[1][0] = I[0][1];
                I[2][0] = I[0][2];
                I[2][1] = I[1][2];

                const float c00 = I[1][1] * I[2][2] - I[1][2] * I[2][1];
                const float c01 = I[1][2] * I[2][0] - I[1][0] * I[2][2];
                const float c02 = I[1][0] * I[2][1] - I[1][1] * I[2][0];
                const float det = I[0][0] * c00 + I[0][1] * c01 + I[0][2] * c02;
                Vec3 d_omega{0.0f, 0.0f, 0.0f};
                if (std::abs(det) > 1e-8f) {
                    const float inv_det = 1.0f / det;
                    const float c11 = I[0][0] * I[2][2] - I[0][2] * I[2][0];
                    const float c12 = I[0][1] * I[2][0] - I[0][0] * I[2][1];
                    const float c22 = I[0][0] * I[1][1] - I[0][1] * I[1][0];
                    d_omega = {
                        (c00 * dL.x + c01 * dL.y + c02 * dL.z) * inv_det,
                        (c01 * dL.x + c11 * dL.y + c12 * dL.z) * inv_det,
                        (c02 * dL.x + c12 * dL.y + c22 * dL.z) * inv_det,
                    };
                } else {
                    const float trace = I[0][0] + I[1][1] + I[2][2];
                    if (trace > 1e-5f) {
                        d_omega = dL / (trace / 3.0f);
                    }
                }
                d_omega *= 0.25f;
                const float dw_len = length(d_omega);
                if (dw_len > 15.0f) {
                    d_omega *= (15.0f / dw_len);
                }
                if (dw_len > 1e-6f) {
                    for (int32_t b = 0; b < B; ++b) {
                        if (bodies_.body_mode[b] == static_cast<int32_t>(BodyMode::KINEMATIC) || bodies_.inv_mass[b] <= 0.0f) {
                            continue;
                        }
                        const Vec3 r{bodies_.pos_x[b] - com_now.x, bodies_.pos_y[b] - com_now.y, bodies_.pos_z[b] - com_now.z};
                        const Vec3 dv = cross(d_omega, r);
                        bodies_.vel_x[b] += dv.x;
                        bodies_.vel_y[b] += dv.y;
                        bodies_.vel_z[b] += dv.z;
                        bodies_.omega_x[b] += d_omega.x;
                        bodies_.omega_y[b] += d_omega.y;
                        bodies_.omega_z[b] += d_omega.z;
                    }
                }
            }
        } else {
            clear_com_target();
        }
        prev_sim_com = compute_bodies_com(bodies_, total_dyn_mass);

        for (int32_t b = 0; b < B; ++b) {
            const size_t p_off = (static_cast<size_t>(f) * static_cast<size_t>(B) + static_cast<size_t>(b)) * 3u;
            const size_t q_off = (static_cast<size_t>(f) * static_cast<size_t>(B) + static_cast<size_t>(b)) * 4u;
            out_pos_xyz[p_off + 0] = bodies_.pos_x[b];
            out_pos_xyz[p_off + 1] = bodies_.pos_y[b];
            out_pos_xyz[p_off + 2] = bodies_.pos_z[b];
            out_quat_xyzw[q_off + 0] = bodies_.quat_x[b];
            out_quat_xyzw[q_off + 1] = bodies_.quat_y[b];
            out_quat_xyzw[q_off + 2] = bodies_.quat_z[b];
            out_quat_xyzw[q_off + 3] = bodies_.quat_w[b];
        }
        if (out_telemetry) {
            out_telemetry[f] = compute_com_telemetry(params.floor_z);
        }
    }

    // Restore original settings & solver state cleanly
    settings_ = saved_settings;
    effectors_ = saved_effectors;
    com_target_ = saved_com_target;
    world_planes_ = saved_planes;
    for (size_t di = 0; di < pose_drive_descs_.size(); ++di) {
        set_pose_drive_compliance(static_cast<int32_t>(di), saved_drive_compliances[di]);
        set_pose_drive_target(static_cast<int32_t>(di), saved_drive_targets[di]);
    }
}

} // namespace xpbd
