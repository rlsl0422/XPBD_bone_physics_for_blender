#include "xpbd_cloth_solver.h"
#include "xpbd_kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace xpbd {

namespace {

inline uint64_t quantize_f32_u64(float v) {
    const int64_t q = static_cast<int64_t>(std::llround(static_cast<double>(v) * 1000.0));
    return static_cast<uint64_t>(q);
}

inline uint64_t compute_collider_fingerprint(const ColliderData &c) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(c.shape_type));
    mix(static_cast<uint64_t>(c.collision_layer));
    mix(static_cast<uint64_t>(c.inverted ? 1 : 0));
    mix(static_cast<uint64_t>(c.enabled ? 1 : 0));
    mix(quantize_f32_u64(c.radius));
    mix(quantize_f32_u64(c.half_height));
    mix(quantize_f32_u64(c.half_extents.x));
    mix(quantize_f32_u64(c.half_extents.y));
    mix(quantize_f32_u64(c.half_extents.z));
    mix(quantize_f32_u64(c.corner_radius));
    return h;
}

constexpr uint64_t kEmptyPairKey = 0xFFFFFFFFFFFFFFFFULL;

inline uint64_t make_pair_key_u64(int32_t a, int32_t b) {
    int32_t lo = a < b ? a : b;
    int32_t hi = a < b ? b : a;
    return (static_cast<uint64_t>(static_cast<uint32_t>(lo)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(hi));
}

inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

inline int32_t spatial_hash_cell(int32_t cx, int32_t cy, int32_t cz, int32_t table_mask) {
    uint32_t h = static_cast<uint32_t>(cx * 73856093) ^
                 static_cast<uint32_t>(cy * 19349663) ^
                 static_cast<uint32_t>(cz * 83492791);
    return static_cast<int32_t>(h & static_cast<uint32_t>(table_mask));
}

inline float wrap_pi(float a) {
    while (a > kPi) {
        a -= kTwoPi;
    }
    while (a < -kPi) {
        a += kTwoPi;
    }
    return a;
}

inline Quat mat3_to_quat(const Vec3 &c0, const Vec3 &c1, const Vec3 &c2) {
    // Columns are c0 (X), c1 (Y), c2 (Z) of a right-handed orthonormal rotation matrix R
    const float m00 = c0.x, m01 = c1.x, m02 = c2.x;
    const float m10 = c0.y, m11 = c1.y, m12 = c2.y;
    const float m20 = c0.z, m21 = c1.z, m22 = c2.z;
    const float trace = m00 + m11 + m22;
    Quat q;
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (m21 - m12) / s;
        q.y = (m02 - m20) / s;
        q.z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(std::max(1e-8f, 1.0f + m00 - m11 - m22)) * 2.0f;
        q.w = (m21 - m12) / s;
        q.x = 0.25f * s;
        q.y = (m01 + m10) / s;
        q.z = (m02 + m20) / s;
    } else if (m11 > m22) {
        const float s = std::sqrt(std::max(1e-8f, 1.0f + m11 - m00 - m22)) * 2.0f;
        q.w = (m02 - m20) / s;
        q.x = (m01 + m10) / s;
        q.y = 0.25f * s;
        q.z = (m12 + m21) / s;
    } else {
        const float s = std::sqrt(std::max(1e-8f, 1.0f + m22 - m00 - m11)) * 2.0f;
        q.w = (m10 - m01) / s;
        q.x = (m02 + m20) / s;
        q.y = (m12 + m21) / s;
        q.z = 0.25f * s;
    }
    return quat_normalize(q);
}

inline void eval_collider_sdf(
    const ColliderData &c,
    const Vec3 &p_world,
    float &out_signed_dist,
    Vec3 &out_normal_world
) {
    const Vec3 p_rel = p_world - c.pos;
    if (c.shape_type == ColliderShapeType::COL_SPHERE) {
        const float d2 = length_sq(p_rel);
        const float r = std::max(0.0f, c.radius);
        if (d2 > 1e-12f) {
            const float d = std::sqrt(d2);
            const Vec3 n = p_rel / d;
            out_signed_dist = c.inverted ? (r - d) : (d - r);
            out_normal_world = c.inverted ? -n : n;
        } else {
            out_signed_dist = c.inverted ? r : -r;
            out_normal_world = Vec3{0.0f, 0.0f, 1.0f};
        }
        return;
    }

    if (c.shape_type == ColliderShapeType::COL_CAPSULE) {
        const Vec3 ax = quat_rotate(c.quat, Vec3{0.0f, 1.0f, 0.0f});
        const float hh = std::max(0.0f, c.half_height);
        const float proj = std::clamp(dot(p_rel, ax), -hh, hh);
        const Vec3 closest = ax * proj;
        const Vec3 diff = p_rel - closest;
        const float d2 = length_sq(diff);
        const float r = std::max(0.0f, c.radius);
        if (d2 > 1e-12f) {
            const float d = std::sqrt(d2);
            const Vec3 n = diff / d;
            out_signed_dist = c.inverted ? (r - d) : (d - r);
            out_normal_world = c.inverted ? -n : n;
        } else {
            Vec3 fb = std::abs(ax.x) < 0.8f ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 0.0f, 1.0f};
            Vec3 n = normalize_safe(cross(ax, fb));
            out_signed_dist = c.inverted ? r : -r;
            out_normal_world = c.inverted ? -n : n;
        }
        return;
    }

    if (c.shape_type == ColliderShapeType::COL_PLANE) {
        const Vec3 pn = normalize_safe(quat_rotate(c.quat, Vec3{0.0f, 1.0f, 0.0f}), Vec3{0.0f, 0.0f, 1.0f});
        const Vec3 n = c.inverted ? -pn : pn;
        out_signed_dist = dot(p_rel, n);
        out_normal_world = n;
        return;
    }

    // COL_BOX or COL_ROUNDED_BOX
    const Vec3 p_loc = quat_inv_rotate(c.quat, p_rel);
    float sd = 0.0f;
    Vec3 n_loc, surf_loc;
    eval_rounded_box_sdf(p_loc, c.core_he, c.eff_cr, sd, n_loc, surf_loc);
    const Vec3 n_w = normalize_safe(quat_rotate(c.quat, n_loc), Vec3{0.0f, 0.0f, 1.0f});
    out_signed_dist = c.inverted ? -sd : sd;
    out_normal_world = c.inverted ? -n_w : n_w;
}

inline bool ramp_compliance_log(float &cur, float tgt, float alpha, float max_log_step) {
    if (tgt < 0.0f) {
        if (cur < 0.0f) return false;
        const float lc = std::log(std::max(1e-7f, cur));
        const float lt = std::log(50.0f);
        const float dl = std::clamp((lt - lc) * alpha, -max_log_step, max_log_step);
        cur = std::exp(lc + dl);
        if (cur >= 25.0f) {
            cur = -1.0f;
            return false;
        }
        return true;
    }
    const float t_clamped = std::clamp(tgt, 1e-7f, 1e3f);
    if (cur < 0.0f) {
        cur = std::max(t_clamped, 0.05f);
    }
    const float c_clamped = std::clamp(cur, 1e-7f, 1e3f);
    const float ratio = c_clamped / t_clamped;
    if (ratio > 0.985f && ratio < 1.015f) {
        cur = tgt;
        return false;
    }
    const float lc = std::log(c_clamped);
    const float lt = std::log(t_clamped);
    const float dl = std::clamp((lt - lc) * alpha, -max_log_step, max_log_step);
    cur = std::exp(lc + dl);
    return true;
}

inline bool ramp_limit_linear(float &cur, float tgt, float alpha, float max_step) {
    if (tgt < 0.0f) {
        cur = -1.0f;
        return false;
    }
    if (cur < 0.0f) {
        cur = tgt;
        return false;
    }
    const float diff = tgt - cur;
    if (std::abs(diff) <= 0.0004f) {
        cur = tgt;
        return false;
    }
    float step = std::clamp(diff * alpha, -max_step, max_step);
    const float min_step = std::min(max_step, 0.0004f);
    if (std::abs(step) < min_step) {
        step = (diff > 0.0f) ? min_step : -min_step;
    }
    if (std::abs(step) >= std::abs(diff)) {
        cur = tgt;
        return false;
    }
    cur += step;
    return true;
}

} // namespace

void XPBDClothSolver::set_settings(const ClothSimSettings &settings) {
    if (sim_time_ > 0.0f && particles_.count > 0) {
        const Vec3 old_g = settings_.gravity * settings_.gravity_scale;
        const Vec3 new_g = settings.gravity * settings.gravity_scale;
        const Vec3 old_w = normalize_safe(settings_.wind_direction, {1.0f, 0.0f, 0.0f}) * (settings_.wind_strength * settings_.wind_scale);
        const Vec3 new_w = normalize_safe(settings.wind_direction, {1.0f, 0.0f, 0.0f}) * (settings.wind_strength * settings.wind_scale);
        const bool scalar_changed =
            length_sq(new_g - old_g) > 0.01f ||
            length_sq(new_w - old_w) > 0.04f ||
            std::abs(settings.collision_thickness - settings_.collision_thickness) > 0.0002f ||
            std::abs(settings.self_collision_radius - settings_.self_collision_radius) > 0.0002f ||
            std::abs(settings.damping - settings_.damping) > 0.05f ||
            std::abs(settings.aero_drag - settings_.aero_drag) > 0.10f ||
            std::abs(settings.aero_lift - settings_.aero_lift) > 0.05f ||
            settings.enable_self_collision != settings_.enable_self_collision;
        const bool major_change =
            scalar_changed ||
            std::abs(settings.shape_retention_scale - settings_.shape_retention_scale) > 0.02f ||
            std::abs(settings.backstop_scale - settings_.backstop_scale) > 0.02f ||
            settings.substeps != settings_.substeps ||
            settings.solver_iterations != settings_.solver_iterations ||
            std::abs(settings.global_stretch_compliance - settings_.global_stretch_compliance) > 1e-6f ||
            std::abs(settings.global_bend_compliance - settings_.global_bend_compliance) > 1e-4f;
        if (scalar_changed) {
            has_pending_ramps_ = true;
        }
        if (major_change) {
            notify_param_change(0.18f);
        }
    }
    settings_ = settings;
    if (!eff_scalars_init_ || sim_time_ <= 0.0f) {
        eff_gravity_ = settings_.gravity * settings_.gravity_scale;
        eff_wind_vec_ = normalize_safe(settings_.wind_direction, {1.0f, 0.0f, 0.0f}) *
                        (settings_.wind_strength * settings_.wind_scale);
        eff_collision_thickness_ = std::max(0.0f, settings_.collision_thickness);
        eff_self_col_radius_ = std::max(0.0f, settings_.self_collision_radius);
        eff_damping_ = std::max(0.0f, settings_.damping);
        eff_aero_drag_ = std::max(0.0f, settings_.aero_drag);
        eff_aero_lift_ = std::max(0.0f, settings_.aero_lift);
        self_col_ramp_ = settings_.enable_self_collision ? 1.0f : 0.0f;
        eff_scalars_init_ = true;
    }
}

void XPBDClothSolver::snap_param_ramps_to_targets() {
    for (auto &batch : stretch_batches_) {
        batch.stretch_compliance = batch.target_stretch_compliance;
        batch.compress_compliance = batch.target_compress_compliance;
    }
    for (auto &batch : bend_batches_) {
        batch.compliance = batch.target_compliance;
    }
    for (size_t k = 0; k < tether_descs_.size(); ++k) {
        if (k < tether_target_max_dist_.size()) tether_descs_[k].max_dist = tether_target_max_dist_[k];
        if (k < tether_target_comp_.size()) tether_descs_[k].compliance = tether_target_comp_[k];
    }
    for (int32_t i = 0; i < particles_.count; ++i) {
        particles_.retention_compliance[i] = particles_.target_retention_compliance[i];
        particles_.backstop_dist[i] = particles_.target_backstop_dist[i];
        particles_.backstop_inward_limit[i] = particles_.target_backstop_inward_limit[i];
    }
    eff_gravity_ = settings_.gravity * settings_.gravity_scale;
    eff_wind_vec_ = normalize_safe(settings_.wind_direction, {1.0f, 0.0f, 0.0f}) *
                    (settings_.wind_strength * settings_.wind_scale);
    eff_collision_thickness_ = std::max(0.0f, settings_.collision_thickness);
    eff_self_col_radius_ = std::max(0.0f, settings_.self_collision_radius);
    eff_damping_ = std::max(0.0f, settings_.damping);
    eff_aero_drag_ = std::max(0.0f, settings_.aero_drag);
    eff_aero_lift_ = std::max(0.0f, settings_.aero_lift);
    self_col_ramp_ = settings_.enable_self_collision ? 1.0f : 0.0f;
    eff_scalars_init_ = true;
    has_pending_ramps_ = false;
}

void XPBDClothSolver::advance_param_ramps(float dt) {
    if (!has_pending_ramps_) {
        return;
    }
    bool still_pending = false;
    const float alpha_comp = 1.0f - std::exp(-dt / 0.14f);
    const float max_log_step = 14.0f * dt;  // smooth log-compliance glide (prevents multi-decade snap)
    const float alpha_scalar = 1.0f - std::exp(-dt / 0.095f);
    const float alpha_lim = 1.0f - std::exp(-dt / 0.16f);
    const float max_bs_step = 0.22f * dt;
    const float max_tether_step = 0.14f * dt;

    // 1. Stretch & cross-crease hinge compliances
    for (auto &batch : stretch_batches_) {
        for (int32_t k = 0; k < batch.active_count; ++k) {
            if (ramp_compliance_log(batch.stretch_compliance[k], batch.target_stretch_compliance[k], alpha_comp, max_log_step)) {
                still_pending = true;
            }
            if (ramp_compliance_log(batch.compress_compliance[k], batch.target_compress_compliance[k], alpha_comp, max_log_step)) {
                still_pending = true;
            }
        }
    }

    // 2. Dihedral bend compliances
    for (auto &batch : bend_batches_) {
        for (int32_t k = 0; k < batch.active_count; ++k) {
            if (ramp_compliance_log(batch.compliance[k], batch.target_compliance[k], alpha_comp, max_log_step)) {
                still_pending = true;
            }
        }
    }

    // 3. Tether limits & compliance
    for (size_t k = 0; k < tether_descs_.size(); ++k) {
        if (k < tether_target_max_dist_.size()) {
            if (ramp_limit_linear(tether_descs_[k].max_dist, tether_target_max_dist_[k], alpha_lim, max_tether_step)) {
                still_pending = true;
            }
        }
        if (k < tether_target_comp_.size()) {
            if (ramp_compliance_log(tether_descs_[k].compliance, tether_target_comp_[k], alpha_comp, max_log_step)) {
                still_pending = true;
            }
        }
    }

    // 4. Per-particle retention & backstop limits
    for (int32_t i = 0; i < particles_.count; ++i) {
        if (ramp_compliance_log(particles_.retention_compliance[i], particles_.target_retention_compliance[i], alpha_comp, max_log_step)) {
            still_pending = true;
        }
        if (ramp_limit_linear(particles_.backstop_dist[i], particles_.target_backstop_dist[i], alpha_lim, max_bs_step)) {
            still_pending = true;
        }
        if (ramp_limit_linear(particles_.backstop_inward_limit[i], particles_.target_backstop_inward_limit[i], alpha_lim, max_bs_step)) {
            still_pending = true;
        }
    }

    // 5. Scalar forces & collision margins
    const Vec3 tgt_g = settings_.gravity * settings_.gravity_scale;
    const Vec3 dg = tgt_g - eff_gravity_;
    if (length_sq(dg) > 1e-4f) {
        eff_gravity_ += dg * alpha_scalar;
        still_pending = true;
    } else {
        eff_gravity_ = tgt_g;
    }

    const Vec3 tgt_w = normalize_safe(settings_.wind_direction, {1.0f, 0.0f, 0.0f}) *
                       (settings_.wind_strength * settings_.wind_scale);
    const Vec3 dw = tgt_w - eff_wind_vec_;
    if (length_sq(dw) > 1e-4f) {
        eff_wind_vec_ += dw * alpha_scalar;
        still_pending = true;
    } else {
        eff_wind_vec_ = tgt_w;
    }

    const float tgt_ct = std::max(0.0f, settings_.collision_thickness);
    if (std::abs(tgt_ct - eff_collision_thickness_) > 0.0001f) {
        eff_collision_thickness_ += std::clamp((tgt_ct - eff_collision_thickness_) * alpha_scalar, -0.10f * dt, 0.10f * dt);
        still_pending = true;
    } else {
        eff_collision_thickness_ = tgt_ct;
    }

    const float tgt_sr = std::max(0.0f, settings_.self_collision_radius);
    if (std::abs(tgt_sr - eff_self_col_radius_) > 0.0001f) {
        eff_self_col_radius_ += std::clamp((tgt_sr - eff_self_col_radius_) * alpha_scalar, -0.10f * dt, 0.10f * dt);
        still_pending = true;
    } else {
        eff_self_col_radius_ = tgt_sr;
    }

    const float tgt_dmp = std::max(0.0f, settings_.damping);
    if (std::abs(tgt_dmp - eff_damping_) > 0.01f) {
        eff_damping_ += (tgt_dmp - eff_damping_) * alpha_scalar;
        still_pending = true;
    } else {
        eff_damping_ = tgt_dmp;
    }

    const float tgt_ad = std::max(0.0f, settings_.aero_drag);
    if (std::abs(tgt_ad - eff_aero_drag_) > 0.02f) {
        eff_aero_drag_ += (tgt_ad - eff_aero_drag_) * alpha_scalar;
        still_pending = true;
    } else {
        eff_aero_drag_ = tgt_ad;
    }

    const float tgt_al = std::max(0.0f, settings_.aero_lift);
    if (std::abs(tgt_al - eff_aero_lift_) > 0.01f) {
        eff_aero_lift_ += (tgt_al - eff_aero_lift_) * alpha_scalar;
        still_pending = true;
    } else {
        eff_aero_lift_ = tgt_al;
    }

    const float tgt_ramp = settings_.enable_self_collision ? 1.0f : 0.0f;
    if (std::abs(tgt_ramp - self_col_ramp_) > 0.005f) {
        const float rate = (tgt_ramp > self_col_ramp_) ? (3.5f * dt) : (8.0f * dt);
        if (tgt_ramp > self_col_ramp_) {
            self_col_ramp_ = std::min(1.0f, self_col_ramp_ + rate);
        } else {
            self_col_ramp_ = std::max(0.0f, self_col_ramp_ - rate);
        }
        still_pending = true;
    } else {
        self_col_ramp_ = tgt_ramp;
    }

    has_pending_ramps_ = still_pending;
    if (still_pending && param_transition_timer_ < 0.08f) {
        // Never drop transition damping/cap mid-ramp before limits & compliances finish gliding
        param_transition_timer_ = 0.08f;
    }
}

void XPBDClothSolver::notify_param_change(float transition_sec) {
    if (transition_sec > param_transition_timer_) {
        param_transition_timer_ = std::min(transition_sec, 0.40f);
    }
}

void XPBDClothSolver::clear() {
    particles_.allocate(0);
    tri_indices_.clear();
    tri_count_ = 0;
    dyn_tri_indices_.clear();
    dyn_tri_src_.clear();
    stretch_descs_.clear();
    bend_descs_.clear();
    tether_descs_.clear();
    tether_target_max_dist_.clear();
    tether_target_comp_.clear();
    tether_lambdas_.clear();
    bind_records_.clear();
    bind_soa_.clear();
    stretch_batches_.clear();
    bend_batches_.clear();
    colliders_.clear();
    grabs_.clear();
    contacts_.clear();
    excl_table_.clear();
    excl_mask_ = 0;
    hash_count_.clear();
    hash_offset_.clear();
    hash_cursor_.clear();
    hash_sorted_.clear();
    p_cell_x_.clear();
    p_cell_y_.clear();
    p_cell_z_.clear();
    self_pairs_.clear();
    aero_dv_x_.clear();
    aero_dv_y_.clear();
    aero_dv_z_.clear();
    vert_inv_tri_deg_.clear();
    sc_dx_.clear();
    contact_touched_.clear();
    eff_scalars_init_ = false;
    has_pending_ramps_ = false;
    sim_time_ = 0.0f;
    param_transition_timer_ = 0.0f;
    topology_dirty_ = false;
    rest_col_captured_ = false;
    rest_col_count_ = 0;
    rest_col_fingerprints_.clear();
    rest_col_sd_.clear();
    rest_tri_col_sd_.clear();
    stats_ = ClothSimStats{};
}

void XPBDClothSolver::set_particles(
    int32_t count,
    const float *pos_xyz,
    const float *inv_mass,
    const float *retention_comp,
    const float *backstop_dist,
    const float *backstop_inward,
    const int32_t *shell_id
) {
    if (count < 0) {
        count = 0;
    }
    particles_.allocate(count);
    for (int32_t i = 0; i < count; ++i) {
        const float px = pos_xyz ? pos_xyz[i * 3 + 0] : 0.0f;
        const float py = pos_xyz ? pos_xyz[i * 3 + 1] : 0.0f;
        const float pz = pos_xyz ? pos_xyz[i * 3 + 2] : 0.0f;
        particles_.pos_x[i] = particles_.prev_pos_x[i] = particles_.rest_pos_x[i] = px;
        particles_.pos_y[i] = particles_.prev_pos_y[i] = particles_.rest_pos_y[i] = py;
        particles_.pos_z[i] = particles_.prev_pos_z[i] = particles_.rest_pos_z[i] = pz;
        particles_.ref_start_x[i] = particles_.ref_end_x[i] = px;
        particles_.ref_start_y[i] = particles_.ref_end_y[i] = py;
        particles_.ref_start_z[i] = particles_.ref_end_z[i] = pz;
        particles_.inv_mass[i] = inv_mass ? std::max(0.0f, inv_mass[i]) : 1.0f;
        const float rc_val = retention_comp ? retention_comp[i] : -1.0f;
        const float bs_val = backstop_dist ? backstop_dist[i] : -1.0f;
        const float bi_val = backstop_inward ? backstop_inward[i] : -1.0f;
        particles_.retention_compliance[i] = particles_.target_retention_compliance[i] = rc_val;
        particles_.backstop_dist[i] = particles_.target_backstop_dist[i] = bs_val;
        particles_.backstop_inward_limit[i] = particles_.target_backstop_inward_limit[i] = bi_val;
        particles_.shell_id[i] = shell_id ? shell_id[i] : 0;
    }
    aero_dv_x_.assign(static_cast<size_t>(count), 0.0f);
    aero_dv_y_.assign(static_cast<size_t>(count), 0.0f);
    aero_dv_z_.assign(static_cast<size_t>(count), 0.0f);
    vert_inv_tri_deg_.assign(static_cast<size_t>(count), 1.0f);
    sc_dx_.assign(static_cast<size_t>(count), 0.0f);
    contact_touched_.assign(static_cast<size_t>(count), 0);
    topology_dirty_ = true;
    rest_col_captured_ = false;
    rest_col_count_ = 0;
    rest_col_fingerprints_.clear();
    rest_col_sd_.clear();
    rest_tri_col_sd_.clear();
}

void XPBDClothSolver::set_triangles(const int32_t *tri_indices_3, int32_t tri_count) {
    if (!tri_indices_3 || tri_count <= 0) {
        tri_indices_.clear();
        tri_count_ = 0;
    } else {
        tri_count_ = tri_count;
        tri_indices_.assign(tri_indices_3, tri_indices_3 + static_cast<size_t>(tri_count) * 3u);
    }
    topology_dirty_ = true;
}

void XPBDClothSolver::set_stretch_constraints(const ClothStretchDesc *descs, int32_t count) {
    if (!descs || count <= 0) {
        stretch_descs_.clear();
    } else {
        stretch_descs_.assign(descs, descs + count);
    }
    topology_dirty_ = true;
}

void XPBDClothSolver::set_bend_constraints(const ClothBendDesc *descs, int32_t count) {
    if (!descs || count <= 0) {
        bend_descs_.clear();
    } else {
        bend_descs_.assign(descs, descs + count);
    }
    topology_dirty_ = true;
}

void XPBDClothSolver::set_tether_constraints(const ClothTetherDesc *descs, int32_t count) {
    if (!descs || count <= 0) {
        tether_descs_.clear();
        tether_target_max_dist_.clear();
        tether_target_comp_.clear();
        tether_lambdas_.clear();
    } else {
        tether_descs_.assign(descs, descs + count);
        tether_target_max_dist_.resize(static_cast<size_t>(count));
        tether_target_comp_.resize(static_cast<size_t>(count));
        for (int32_t i = 0; i < count; ++i) {
            tether_target_max_dist_[static_cast<size_t>(i)] = descs[i].max_dist;
            tether_target_comp_[static_cast<size_t>(i)] = descs[i].compliance;
        }
        tether_lambdas_.assign(static_cast<size_t>(count), 0.0f);
    }
}

void XPBDClothSolver::build_bind_soa() {
    bind_soa_.clear();
    const int32_t p_count = particles_.count;
    const int32_t r_count = static_cast<int32_t>(bind_records_.size());
    if (p_count <= 0 || r_count <= 0) {
        return;
    }
    const int32_t padded = ((r_count + kSimdLaneWidth - 1) / kSimdLaneWidth) * kSimdLaneWidth;
    bind_soa_.active_count = r_count;
    bind_soa_.count = padded;
    bind_soa_.v0.assign(static_cast<size_t>(padded), 0);
    bind_soa_.v1.assign(static_cast<size_t>(padded), 0);
    bind_soa_.v2.assign(static_cast<size_t>(padded), 0);
    bind_soa_.bary_u.assign(static_cast<size_t>(padded), 1.0f);
    bind_soa_.bary_v.assign(static_cast<size_t>(padded), 0.0f);
    bind_soa_.bary_w.assign(static_cast<size_t>(padded), 0.0f);
    bind_soa_.off_x.assign(static_cast<size_t>(padded), 0.0f);
    bind_soa_.off_y.assign(static_cast<size_t>(padded), 0.0f);
    bind_soa_.off_z.assign(static_cast<size_t>(padded), 0.0f);

    for (int32_t i = 0; i < r_count; ++i) {
        const ClothBindRecord &rec = bind_records_[static_cast<size_t>(i)];
        bind_soa_.v0[static_cast<size_t>(i)] = std::clamp(rec.v0, 0, p_count - 1);
        bind_soa_.v1[static_cast<size_t>(i)] = std::clamp(rec.v1, 0, p_count - 1);
        bind_soa_.v2[static_cast<size_t>(i)] = std::clamp(rec.v2, 0, p_count - 1);
        bind_soa_.bary_u[static_cast<size_t>(i)] = rec.bary_u;
        bind_soa_.bary_v[static_cast<size_t>(i)] = rec.bary_v;
        bind_soa_.bary_w[static_cast<size_t>(i)] = rec.bary_w;
        bind_soa_.off_x[static_cast<size_t>(i)] = rec.rest_offset[0];
        bind_soa_.off_y[static_cast<size_t>(i)] = rec.rest_offset[1];
        bind_soa_.off_z[static_cast<size_t>(i)] = rec.rest_offset[2];
    }
}

void XPBDClothSolver::set_bind_records(const ClothBindRecord *records, int32_t count) {
    if (!records || count <= 0) {
        bind_records_.clear();
        bind_soa_.clear();
    } else {
        bind_records_.assign(records, records + count);
        if (particles_.count > 0) {
            build_bind_soa();
        }
    }
}

void XPBDClothSolver::compute_vertex_frames(
    const float *px,
    const float *py,
    const float *pz,
    float *out_nx,
    float *out_ny,
    float *out_nz,
    float *out_qx,
    float *out_qy,
    float *out_qz,
    float *out_qw,
    bool store_rest
) {
    const int32_t n = particles_.count;
    if (n <= 0) {
        return;
    }
    std::fill(out_nx, out_nx + n, 0.0f);
    std::fill(out_ny, out_ny + n, 0.0f);
    std::fill(out_nz, out_nz + n, 0.0f);

    for (int32_t ti = 0; ti < tri_count_; ++ti) {
        const int32_t i0 = tri_indices_[ti * 3 + 0];
        const int32_t i1 = tri_indices_[ti * 3 + 1];
        const int32_t i2 = tri_indices_[ti * 3 + 2];
        if (i0 < 0 || i0 >= n || i1 < 0 || i1 >= n || i2 < 0 || i2 >= n) {
            continue;
        }
        const Vec3 p0{px[i0], py[i0], pz[i0]};
        const Vec3 p1{px[i1], py[i1], pz[i1]};
        const Vec3 p2{px[i2], py[i2], pz[i2]};
        const Vec3 cr = cross(p1 - p0, p2 - p0);
        out_nx[i0] += cr.x; out_ny[i0] += cr.y; out_nz[i0] += cr.z;
        out_nx[i1] += cr.x; out_ny[i1] += cr.y; out_nz[i1] += cr.z;
        out_nx[i2] += cr.x; out_ny[i2] += cr.y; out_nz[i2] += cr.z;
    }

    if (store_rest) {
        for (int32_t ti = 0; ti < tri_count_; ++ti) {
            const int32_t i0 = tri_indices_[ti * 3 + 0];
            const int32_t i1 = tri_indices_[ti * 3 + 1];
            const int32_t i2 = tri_indices_[ti * 3 + 2];
            if (i0 < 0 || i0 >= n || i1 < 0 || i1 >= n || i2 < 0 || i2 >= n) {
                continue;
            }
            if (particles_.ref_edge_nbr[i0] < 0) particles_.ref_edge_nbr[i0] = i1;
            if (particles_.ref_edge_nbr[i1] < 0) particles_.ref_edge_nbr[i1] = i2;
            if (particles_.ref_edge_nbr[i2] < 0) particles_.ref_edge_nbr[i2] = i0;
        }
    }

    for (int32_t i = 0; i < n; ++i) {
        const Vec3 nv = normalize_safe({out_nx[i], out_ny[i], out_nz[i]}, {0.0f, 0.0f, 1.0f});
        out_nx[i] = nv.x;
        out_ny[i] = nv.y;
        out_nz[i] = nv.z;

        const int32_t nbr = particles_.ref_edge_nbr[i];
        Vec3 tang{1.0f, 0.0f, 0.0f};
        if (nbr >= 0 && nbr < n && nbr != i) {
            const Vec3 edge{px[nbr] - px[i], py[nbr] - py[i], pz[nbr] - pz[i]};
            const Vec3 proj = edge - nv * dot(edge, nv);
            if (length_sq(proj) > 1e-10f) {
                tang = normalize_safe(proj);
            } else {
                const Vec3 fb = std::abs(nv.x) < 0.8f ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 1.0f, 0.0f};
                tang = normalize_safe(cross(fb, nv));
            }
        } else {
            const Vec3 fb = std::abs(nv.x) < 0.8f ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 1.0f, 0.0f};
            tang = normalize_safe(cross(fb, nv));
        }

        if (store_rest) {
            particles_.rest_tx[i] = tang.x;
            particles_.rest_ty[i] = tang.y;
            particles_.rest_tz[i] = tang.z;
            particles_.ref_nx[i] = nv.x;
            particles_.ref_ny[i] = nv.y;
            particles_.ref_nz[i] = nv.z;
        } else if (out_qx && out_qy && out_qz && out_qw) {
            const Vec3 n0{particles_.rest_nx[i], particles_.rest_ny[i], particles_.rest_nz[i]};
            const Vec3 t0{particles_.rest_tx[i], particles_.rest_ty[i], particles_.rest_tz[i]};
            const Vec3 b0 = cross(n0, t0);
            const Vec3 b1 = cross(nv, tang);
            // R = [tang, b1, nv] * [t0, b0, n0]^T
            const Vec3 col0{
                tang.x * t0.x + b1.x * b0.x + nv.x * n0.x,
                tang.y * t0.x + b1.y * b0.x + nv.y * n0.x,
                tang.z * t0.x + b1.z * b0.x + nv.z * n0.x,
            };
            const Vec3 col1{
                tang.x * t0.y + b1.x * b0.y + nv.x * n0.y,
                tang.y * t0.y + b1.y * b0.y + nv.y * n0.y,
                tang.z * t0.y + b1.z * b0.y + nv.z * n0.y,
            };
            const Vec3 col2{
                tang.x * t0.z + b1.x * b0.z + nv.x * n0.z,
                tang.y * t0.z + b1.y * b0.z + nv.y * n0.z,
                tang.z * t0.z + b1.z * b0.z + nv.z * n0.z,
            };
            const Quat q = mat3_to_quat(col0, col1, col2);
            out_qx[i] = q.x;
            out_qy[i] = q.y;
            out_qz[i] = q.z;
            out_qw[i] = q.w;
        }
    }
}

void XPBDClothSolver::compile_topology() {
    const int32_t n = particles_.count;
    stretch_batches_.clear();
    bend_batches_.clear();
    dyn_tri_indices_.clear();
    dyn_tri_src_.clear();
    excl_table_.clear();
    excl_mask_ = 0;
    self_pairs_.clear();
    rest_col_captured_ = false;
    rest_col_count_ = 0;
    rest_col_fingerprints_.clear();
    rest_col_sd_.clear();
    rest_tri_col_sd_.clear();

    if (n <= 0) {
        topology_dirty_ = false;
        stats_ = ClothSimStats{};
        return;
    }

    // 1. Build rest vertex frames & per-vertex inverse triangle degree for normalized aerodynamics
    compute_vertex_frames(
        particles_.rest_pos_x.data(),
        particles_.rest_pos_y.data(),
        particles_.rest_pos_z.data(),
        particles_.rest_nx.data(),
        particles_.rest_ny.data(),
        particles_.rest_nz.data(),
        nullptr, nullptr, nullptr, nullptr,
        true
    );

    std::vector<int32_t> tri_deg(static_cast<size_t>(n), 0);
    dyn_tri_indices_.reserve(static_cast<size_t>(tri_count_) * 3u);
    dyn_tri_src_.reserve(static_cast<size_t>(tri_count_));
    for (int32_t ti = 0; ti < tri_count_; ++ti) {
        const int32_t v0 = tri_indices_[ti * 3 + 0];
        const int32_t v1 = tri_indices_[ti * 3 + 1];
        const int32_t v2 = tri_indices_[ti * 3 + 2];
        if (v0 >= 0 && v0 < n) ++tri_deg[v0];
        if (v1 >= 0 && v1 < n) ++tri_deg[v1];
        if (v2 >= 0 && v2 < n) ++tri_deg[v2];
        if (v0 >= 0 && v0 < n && v1 >= 0 && v1 < n && v2 >= 0 && v2 < n &&
            particles_.inv_mass[v0] > 0.0f && particles_.inv_mass[v1] > 0.0f && particles_.inv_mass[v2] > 0.0f) {
            dyn_tri_indices_.push_back(v0);
            dyn_tri_indices_.push_back(v1);
            dyn_tri_indices_.push_back(v2);
            dyn_tri_src_.push_back(ti);
        }
    }
    vert_inv_tri_deg_.resize(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        vert_inv_tri_deg_[i] = 1.0f / static_cast<float>(std::max(1, tri_deg[i]));
    }

    // 2. Greedy graph coloring for Stretch constraints (unbounded colors -> 100% conflict-free SIMD batches padded to 16)
    if (!stretch_descs_.empty()) {
        std::vector<int32_t> vert_color_stamp(static_cast<size_t>(n), -1);
        std::vector<int32_t> assigned(stretch_descs_.size(), 0);
        size_t remaining = stretch_descs_.size();
        for (size_t ci = 0; ci < stretch_descs_.size(); ++ci) {
            const auto &d = stretch_descs_[ci];
            if (d.a < 0 || d.a >= n || d.b < 0 || d.b >= n || d.a == d.b ||
                (particles_.inv_mass[d.a] + particles_.inv_mass[d.b]) <= 1e-12f) {
                assigned[ci] = 1;
                --remaining;
            }
        }
        const int32_t dummy = particles_.dummy_idx;
        int32_t color = 0;
        while (remaining > 0) {
            ClothStretchBatch batch;
            for (size_t ci = 0; ci < stretch_descs_.size(); ++ci) {
                if (assigned[ci]) continue;
                const auto &d = stretch_descs_[ci];
                const bool dyn_a = particles_.inv_mass[d.a] > 0.0f;
                const bool dyn_b = particles_.inv_mass[d.b] > 0.0f;
                if ((dyn_a && vert_color_stamp[d.a] == color) || (dyn_b && vert_color_stamp[d.b] == color)) {
                    continue;
                }
                if (dyn_a) vert_color_stamp[d.a] = color;
                if (dyn_b) vert_color_stamp[d.b] = color;
                batch.a.push_back(d.a);
                batch.b.push_back(d.b);
                batch.desc_idx.push_back(static_cast<int32_t>(ci));
                batch.rest_length.push_back(d.rest_length);
                batch.rest_length_sq.push_back(d.rest_length * d.rest_length);
                batch.stretch_compliance.push_back(d.stretch_compliance);
                batch.target_stretch_compliance.push_back(d.stretch_compliance);
                batch.compress_compliance.push_back(d.compress_compliance);
                batch.target_compress_compliance.push_back(d.compress_compliance);
                batch.lambda.push_back(0.0f);
                ++batch.active_count;
                assigned[ci] = 1;
                --remaining;
            }
            if (batch.active_count > 0) {
                const int32_t padded = ((batch.active_count + kSimdLaneWidth - 1) / kSimdLaneWidth) * kSimdLaneWidth;
                batch.count = padded;
                for (int32_t p = batch.active_count; p < padded; ++p) {
                    batch.a.push_back(dummy);
                    batch.b.push_back(dummy);
                    batch.desc_idx.push_back(-1);
                    batch.rest_length.push_back(0.0f);
                    batch.rest_length_sq.push_back(0.0f);
                    batch.stretch_compliance.push_back(1e10f);
                    batch.target_stretch_compliance.push_back(1e10f);
                    batch.compress_compliance.push_back(-1.0f);
                    batch.target_compress_compliance.push_back(-1.0f);
                    batch.lambda.push_back(0.0f);
                }
                stretch_batches_.push_back(std::move(batch));
            }
            ++color;
        }
    }

    // 3. Greedy graph coloring for Bend constraints (pre-computing cos/sin rest angle & rest_h_min, filtering pinned & needle slivers)
    if (!bend_descs_.empty()) {
        std::vector<float> bend_rest_h(bend_descs_.size(), 0.015f);
        std::vector<uint8_t> bend_degenerate(bend_descs_.size(), 0);
        for (size_t ci = 0; ci < bend_descs_.size(); ++ci) {
            auto &d = bend_descs_[ci];
            if (d.p0 >= 0 && d.p0 < n && d.p1 >= 0 && d.p1 < n &&
                d.p2 >= 0 && d.p2 < n && d.p3 >= 0 && d.p3 < n) {
                const Vec3 x0{particles_.rest_pos_x[d.p0], particles_.rest_pos_y[d.p0], particles_.rest_pos_z[d.p0]};
                const Vec3 x1{particles_.rest_pos_x[d.p1], particles_.rest_pos_y[d.p1], particles_.rest_pos_z[d.p1]};
                const Vec3 x2{particles_.rest_pos_x[d.p2], particles_.rest_pos_y[d.p2], particles_.rest_pos_z[d.p2]};
                const Vec3 x3{particles_.rest_pos_x[d.p3], particles_.rest_pos_y[d.p3], particles_.rest_pos_z[d.p3]};
                const Vec3 e = x1 - x0;
                const float elen = length(e);
                const Vec3 p2 = x2 - x0;
                const Vec3 p3 = x3 - x0;
                const Vec3 c1 = cross(e, p2);
                const Vec3 c2 = cross(p3, e);
                const float a1 = length(c1);
                const float a2 = length(c2);
                if (elen > 1e-6f && a1 > 1e-8f && a2 > 1e-8f) {
                    const float h_raw = std::min(a1 / elen, a2 / elen);
                    const float inv_e2 = 1.0f / (elen * elen);
                    const float u2_r = dot(e, p2) * inv_e2;
                    const float u3_r = dot(e, p3) * inv_e2;
                    // Needle/sliver dihedral quads have huge u2/u3 gradient singularities and spin wildly under sub-mm motion
                    if (elen < 0.0025f || h_raw < 0.0025f || std::abs(u2_r) > 4.0f || std::abs(u3_r) > 4.0f || elen > 12.0f * h_raw) {
                        bend_degenerate[ci] = 1;
                    }
                    bend_rest_h[ci] = std::max(0.005f, h_raw);
                    if (d.rest_angle < -10.0f) {
                        const Vec3 n1 = c1 / a1;
                        const Vec3 n2 = c2 / a2;
                        const Vec3 eh = e / elen;
                        d.rest_angle = std::atan2(dot(eh, cross(n1, n2)), std::clamp(dot(n1, n2), -1.0f, 1.0f));
                    }
                } else {
                    bend_degenerate[ci] = 1;
                    if (d.rest_angle < -10.0f) d.rest_angle = 0.0f;
                }
            } else {
                bend_degenerate[ci] = 1;
            }
        }

        std::vector<int32_t> vert_color_stamp(static_cast<size_t>(n), -1);
        std::vector<int32_t> assigned(bend_descs_.size(), 0);
        size_t remaining = bend_descs_.size();
        for (size_t ci = 0; ci < bend_descs_.size(); ++ci) {
            const auto &d = bend_descs_[ci];
            if (bend_degenerate[ci] ||
                (particles_.inv_mass[d.p0] + particles_.inv_mass[d.p1] +
                 particles_.inv_mass[d.p2] + particles_.inv_mass[d.p3]) <= 1e-12f) {
                assigned[ci] = 1;
                --remaining;
            }
        }
        const int32_t dummy = particles_.dummy_idx;
        int32_t color = 0;
        while (remaining > 0) {
            ClothBendBatch batch;
            for (size_t ci = 0; ci < bend_descs_.size(); ++ci) {
                if (assigned[ci]) continue;
                const auto &d = bend_descs_[ci];
                const bool d0 = particles_.inv_mass[d.p0] > 0.0f;
                const bool d1 = particles_.inv_mass[d.p1] > 0.0f;
                const bool d2 = particles_.inv_mass[d.p2] > 0.0f;
                const bool d3 = particles_.inv_mass[d.p3] > 0.0f;
                if ((d0 && vert_color_stamp[d.p0] == color) || (d1 && vert_color_stamp[d.p1] == color) ||
                    (d2 && vert_color_stamp[d.p2] == color) || (d3 && vert_color_stamp[d.p3] == color)) {
                    continue;
                }
                if (d0) vert_color_stamp[d.p0] = color;
                if (d1) vert_color_stamp[d.p1] = color;
                if (d2) vert_color_stamp[d.p2] = color;
                if (d3) vert_color_stamp[d.p3] = color;
                batch.p0.push_back(d.p0);
                batch.p1.push_back(d.p1);
                batch.p2.push_back(d.p2);
                batch.p3.push_back(d.p3);
                batch.desc_idx.push_back(static_cast<int32_t>(ci));
                batch.rest_angle.push_back(d.rest_angle);
                batch.cos_rest.push_back(std::cos(d.rest_angle));
                batch.sin_rest.push_back(std::sin(d.rest_angle));
                batch.rest_h_min.push_back(bend_rest_h[ci]);
                batch.compliance.push_back(d.compliance);
                batch.target_compliance.push_back(d.compliance);
                batch.lambda.push_back(0.0f);
                ++batch.active_count;
                assigned[ci] = 1;
                --remaining;
            }
            if (batch.active_count > 0) {
                const int32_t padded = ((batch.active_count + kSimdLaneWidth - 1) / kSimdLaneWidth) * kSimdLaneWidth;
                batch.count = padded;
                for (int32_t p = batch.active_count; p < padded; ++p) {
                    batch.p0.push_back(dummy);
                    batch.p1.push_back(dummy);
                    batch.p2.push_back(dummy);
                    batch.p3.push_back(dummy);
                    batch.desc_idx.push_back(-1);
                    batch.rest_angle.push_back(0.0f);
                    batch.cos_rest.push_back(1.0f);
                    batch.sin_rest.push_back(0.0f);
                    batch.rest_h_min.push_back(0.015f);
                    batch.compliance.push_back(10.0f);
                    batch.target_compliance.push_back(10.0f);
                    batch.lambda.push_back(0.0f);
                }
                bend_batches_.push_back(std::move(batch));
            }
            ++color;
        }
    }

    // 4. Build self-collision exclusion table (1-ring and 2-ring mesh neighbors)
    std::vector<std::vector<int32_t>> adj(static_cast<size_t>(n));
    for (int32_t ti = 0; ti < tri_count_; ++ti) {
        const int32_t v0 = tri_indices_[ti * 3 + 0];
        const int32_t v1 = tri_indices_[ti * 3 + 1];
        const int32_t v2 = tri_indices_[ti * 3 + 2];
        if (v0 >= 0 && v0 < n && v1 >= 0 && v1 < n && v2 >= 0 && v2 < n) {
            adj[v0].push_back(v1); adj[v0].push_back(v2);
            adj[v1].push_back(v0); adj[v1].push_back(v2);
            adj[v2].push_back(v0); adj[v2].push_back(v1);
        }
    }
    for (const auto &d : stretch_descs_) {
        if (d.a >= 0 && d.a < n && d.b >= 0 && d.b < n && d.a != d.b) {
            adj[d.a].push_back(d.b);
            adj[d.b].push_back(d.a);
        }
    }

    std::vector<uint64_t> excl_keys;
    excl_keys.reserve(static_cast<size_t>(n) * 16u);
    for (int32_t u = 0; u < n; ++u) {
        for (int32_t v : adj[u]) {
            if (u < v) {
                excl_keys.push_back(make_pair_key_u64(u, v));
            }
            for (int32_t w : adj[v]) {
                if (u < w) {
                    excl_keys.push_back(make_pair_key_u64(u, w));
                }
            }
        }
    }

    std::sort(excl_keys.begin(), excl_keys.end());
    excl_keys.erase(std::unique(excl_keys.begin(), excl_keys.end()), excl_keys.end());
    if (!excl_keys.empty()) {
        size_t sz = 64u;
        while (sz < excl_keys.size() * 2u) {
            sz <<= 1u;
        }
        excl_table_.assign(sz, kEmptyPairKey);
        excl_mask_ = sz - 1u;
        for (uint64_t k : excl_keys) {
            size_t slot = static_cast<size_t>(hash_u64(k)) & excl_mask_;
            while (excl_table_[slot] != kEmptyPairKey) {
                slot = (slot + 1u) & excl_mask_;
            }
            excl_table_[slot] = k;
        }
    }

    // Pre-size compact CSR spatial hash buffers
    size_t hsz = 64u;
    while (hsz < static_cast<size_t>(n) * 4u) {
        hsz <<= 1u;
    }
    hash_count_.assign(hsz, 0);
    hash_offset_.assign(hsz + 1u, 0);
    hash_cursor_.assign(hsz, 0);
    hash_sorted_.assign(static_cast<size_t>(n), 0);
    p_cell_x_.assign(static_cast<size_t>(n), 0);
    p_cell_y_.assign(static_cast<size_t>(n), 0);
    p_cell_z_.assign(static_cast<size_t>(n), 0);
    self_pairs_.reserve(static_cast<size_t>(n) * 2u);

    build_bind_soa();
    topology_dirty_ = false;
    stats_.particle_count = n;
    stats_.stretch_count = static_cast<int32_t>(stretch_descs_.size());
    stats_.bend_count = static_cast<int32_t>(bend_descs_.size());
    stats_.tether_count = static_cast<int32_t>(tether_descs_.size());
}

void XPBDClothSolver::update_stretch_compliances(
    const float *stretch_comps,
    const float *compress_comps,
    int32_t count
) {
    const int32_t n = std::min(count, static_cast<int32_t>(stretch_descs_.size()));
    if (n <= 0) return;
    const bool live = (sim_time_ > 0.0f);
    for (int32_t i = 0; i < n; ++i) {
        if (stretch_comps) stretch_descs_[i].stretch_compliance = stretch_comps[i];
        if (compress_comps) stretch_descs_[i].compress_compliance = compress_comps[i];
    }
    for (auto &batch : stretch_batches_) {
        for (int32_t k = 0; k < batch.active_count; ++k) {
            const int32_t di = batch.desc_idx[k];
            if (di >= 0 && di < n) {
                if (stretch_comps) {
                    batch.target_stretch_compliance[k] = stretch_comps[di];
                    if (!live) batch.stretch_compliance[k] = stretch_comps[di];
                }
                if (compress_comps) {
                    batch.target_compress_compliance[k] = compress_comps[di];
                    if (!live) batch.compress_compliance[k] = compress_comps[di];
                }
            }
        }
    }
    if (live) {
        has_pending_ramps_ = true;
        notify_param_change(0.20f);
    }
}

void XPBDClothSolver::update_bend_compliances(const float *comps, int32_t count) {
    const int32_t n = std::min(count, static_cast<int32_t>(bend_descs_.size()));
    if (!comps || n <= 0) return;
    const bool live = (sim_time_ > 0.0f);
    for (int32_t i = 0; i < n; ++i) {
        bend_descs_[i].compliance = comps[i];
    }
    for (auto &batch : bend_batches_) {
        for (int32_t k = 0; k < batch.active_count; ++k) {
            const int32_t di = batch.desc_idx[k];
            if (di >= 0 && di < n) {
                batch.target_compliance[k] = comps[di];
                if (!live) batch.compliance[k] = comps[di];
            }
        }
    }
    if (live) {
        has_pending_ramps_ = true;
        notify_param_change(0.20f);
    }
}

void XPBDClothSolver::update_tether_params(const float *max_dists, const float *comps, int32_t count) {
    const int32_t n = std::min(count, static_cast<int32_t>(tether_descs_.size()));
    if (n <= 0) return;
    const bool live = (sim_time_ > 0.0f);
    if (tether_target_max_dist_.size() != tether_descs_.size()) {
        tether_target_max_dist_.resize(tether_descs_.size());
        tether_target_comp_.resize(tether_descs_.size());
        for (size_t i = 0; i < tether_descs_.size(); ++i) {
            tether_target_max_dist_[i] = tether_descs_[i].max_dist;
            tether_target_comp_[i] = tether_descs_[i].compliance;
        }
    }
    for (int32_t i = 0; i < n; ++i) {
        if (max_dists) {
            const float tgt_d = max_dists[i];
            tether_target_max_dist_[i] = tgt_d;
            if (!live) {
                tether_descs_[i].max_dist = tgt_d;
            } else if (tgt_d < tether_descs_[i].max_dist) {
                // Start tightening from the current live span so tether pulls in smoothly without snapping
                const int32_t a = tether_descs_[i].anchor;
                const int32_t b = tether_descs_[i].particle;
                if (a >= 0 && a < particles_.count && b >= 0 && b < particles_.count) {
                    const float dx = particles_.pos_x[b] - particles_.pos_x[a];
                    const float dy = particles_.pos_y[b] - particles_.pos_y[a];
                    const float dz = particles_.pos_z[b] - particles_.pos_z[a];
                    const float cur_d = std::sqrt(dx * dx + dy * dy + dz * dz);
                    tether_descs_[i].max_dist = std::max(tgt_d, std::min(tether_descs_[i].max_dist, cur_d + 0.002f));
                }
            }
        }
        if (comps) {
            tether_target_comp_[i] = comps[i];
            if (!live) tether_descs_[i].compliance = comps[i];
        }
    }
    if (live) {
        has_pending_ramps_ = true;
        notify_param_change(0.20f);
    }
}

void XPBDClothSolver::update_particle_limits(
    const float *retention_comp,
    const float *backstop_dist,
    const float *backstop_inward,
    int32_t count
) {
    const int32_t n = std::min(count, particles_.count);
    if (n <= 0) return;
    const bool live = (sim_time_ > 0.0f);
    for (int32_t i = 0; i < n; ++i) {
        if (retention_comp) {
            particles_.target_retention_compliance[i] = retention_comp[i];
            if (!live) particles_.retention_compliance[i] = retention_comp[i];
        }
        if (backstop_dist) {
            const float tgt_bs = backstop_dist[i];
            particles_.target_backstop_dist[i] = tgt_bs;
            if (!live) {
                particles_.backstop_dist[i] = tgt_bs;
            } else if (tgt_bs >= 0.0f) {
                const float dx = particles_.pos_x[i] - particles_.ref_end_x[i];
                const float dy = particles_.pos_y[i] - particles_.ref_end_y[i];
                const float dz = particles_.pos_z[i] - particles_.ref_end_z[i];
                const float cur_d = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (particles_.backstop_dist[i] < 0.0f) {
                    // Turning backstop ON mid-sim: start right at particle's live offset & glide in smoothly
                    particles_.backstop_dist[i] = std::max(tgt_bs, cur_d + 0.002f);
                } else if (tgt_bs < particles_.backstop_dist[i]) {
                    // Shrinking backstop: start from min(old_limit, live_dist) so glide begins immediately & smoothly
                    particles_.backstop_dist[i] = std::max(tgt_bs, std::min(particles_.backstop_dist[i], cur_d + 0.003f));
                }
            }
        }
        if (backstop_inward) {
            const float tgt_in = backstop_inward[i];
            particles_.target_backstop_inward_limit[i] = tgt_in;
            if (!live) {
                particles_.backstop_inward_limit[i] = tgt_in;
            } else if (tgt_in >= 0.0f) {
                const Vec3 diff{
                    particles_.pos_x[i] - particles_.ref_end_x[i],
                    particles_.pos_y[i] - particles_.ref_end_y[i],
                    particles_.pos_z[i] - particles_.ref_end_z[i],
                };
                const Vec3 rn{particles_.ref_nx[i], particles_.ref_ny[i], particles_.ref_nz[i]};
                const float cur_in = std::max(0.0f, -dot(diff, rn));
                if (particles_.backstop_inward_limit[i] < 0.0f) {
                    particles_.backstop_inward_limit[i] = std::max(tgt_in, cur_in + 0.002f);
                } else if (tgt_in < particles_.backstop_inward_limit[i]) {
                    particles_.backstop_inward_limit[i] = std::max(tgt_in, std::min(particles_.backstop_inward_limit[i], cur_in + 0.003f));
                }
            }
        }
    }
    if (live) {
        has_pending_ramps_ = true;
        notify_param_change(0.22f);
    }
}

void XPBDClothSolver::set_particle_positions_preserve(const float *pos_xyz, int32_t count, float vel_damp) {
    if (!pos_xyz) return;
    const int32_t n = std::min(count, particles_.count);
    const float vd = std::clamp(vel_damp, 0.0f, 1.0f);
    for (int32_t i = 0; i < n; ++i) {
        if (particles_.inv_mass[i] <= 0.0f) {
            const float rx = particles_.ref_end_x[i];
            const float ry = particles_.ref_end_y[i];
            const float rz = particles_.ref_end_z[i];
            particles_.pos_x[i] = particles_.prev_pos_x[i] = rx;
            particles_.pos_y[i] = particles_.prev_pos_y[i] = ry;
            particles_.pos_z[i] = particles_.prev_pos_z[i] = rz;
            particles_.vel_x[i] = particles_.vel_y[i] = particles_.vel_z[i] = 0.0f;
            continue;
        }
        const float px = pos_xyz[i * 3 + 0];
        const float py = pos_xyz[i * 3 + 1];
        const float pz = pos_xyz[i * 3 + 2];
        particles_.pos_x[i] = particles_.prev_pos_x[i] = px;
        particles_.pos_y[i] = particles_.prev_pos_y[i] = py;
        particles_.pos_z[i] = particles_.prev_pos_z[i] = pz;
        particles_.vel_x[i] *= vd;
        particles_.vel_y[i] *= vd;
        particles_.vel_z[i] *= vd;
    }
    notify_param_change(0.20f);
}

bool XPBDClothSolver::is_self_excluded(int32_t a, int32_t b) const {
    if (excl_table_.empty()) {
        return false;
    }
    const uint64_t key = make_pair_key_u64(a, b);
    size_t slot = static_cast<size_t>(hash_u64(key)) & excl_mask_;
    while (true) {
        const uint64_t entry = excl_table_[slot];
        if (entry == key) return true;
        if (entry == kEmptyPairKey) return false;
        slot = (slot + 1u) & excl_mask_;
    }
}

void XPBDClothSolver::set_reference_targets_bulk(const float *pos_xyz, const float *normal_xyz, int32_t count) {
    const int32_t n = std::min(count, particles_.count);
    for (int32_t i = 0; i < n; ++i) {
        particles_.ref_start_x[i] = particles_.ref_end_x[i];
        particles_.ref_start_y[i] = particles_.ref_end_y[i];
        particles_.ref_start_z[i] = particles_.ref_end_z[i];
        if (pos_xyz) {
            particles_.ref_end_x[i] = pos_xyz[i * 3 + 0];
            particles_.ref_end_y[i] = pos_xyz[i * 3 + 1];
            particles_.ref_end_z[i] = pos_xyz[i * 3 + 2];
        }
        if (normal_xyz) {
            const Vec3 nn = normalize_safe(
                {normal_xyz[i * 3 + 0], normal_xyz[i * 3 + 1], normal_xyz[i * 3 + 2]},
                {0.0f, 0.0f, 1.0f}
            );
            particles_.ref_nx[i] = nn.x;
            particles_.ref_ny[i] = nn.y;
            particles_.ref_nz[i] = nn.z;
        }
    }
}

void XPBDClothSolver::snap_to_targets() {
    for (int32_t i = 0; i < particles_.count; ++i) {
        const float px = particles_.ref_end_x[i];
        const float py = particles_.ref_end_y[i];
        const float pz = particles_.ref_end_z[i];
        particles_.pos_x[i] = particles_.prev_pos_x[i] = particles_.ref_start_x[i] = px;
        particles_.pos_y[i] = particles_.prev_pos_y[i] = particles_.ref_start_y[i] = py;
        particles_.pos_z[i] = particles_.prev_pos_z[i] = particles_.ref_start_z[i] = pz;
        particles_.vel_x[i] = particles_.vel_y[i] = particles_.vel_z[i] = 0.0f;
    }
    param_transition_timer_ = 0.0f;
    snap_param_ramps_to_targets();
    rest_col_captured_ = false;
    rest_col_count_ = 0;
    rest_col_fingerprints_.clear();
    rest_col_sd_.clear();
    rest_tri_col_sd_.clear();
}

void XPBDClothSolver::translate_dynamic(const Vec3 &delta) {
    for (int32_t i = 0; i < particles_.count; ++i) {
        if (particles_.inv_mass[i] > 0.0f) {
            particles_.pos_x[i] += delta.x;
            particles_.pos_y[i] += delta.y;
            particles_.pos_z[i] += delta.z;
            particles_.prev_pos_x[i] += delta.x;
            particles_.prev_pos_y[i] += delta.y;
            particles_.prev_pos_z[i] += delta.z;
        }
    }
}

void XPBDClothSolver::set_colliders(const std::vector<ColliderData> &colliders) {
    colliders_ = colliders;
    for (auto &c : colliders_) {
        prepare_collider(c);
    }
}

void XPBDClothSolver::set_colliders_raw(const ColliderData *colliders, int32_t count) {
    if (!colliders || count <= 0) {
        colliders_.clear();
        return;
    }
    colliders_.assign(colliders, colliders + count);
    for (auto &c : colliders_) {
        prepare_collider(c);
    }
}

void XPBDClothSolver::set_grab_multi(const std::vector<ClothGrabItem> &items) {
    grabs_.clear();
    for (const auto &g : items) {
        if (g.particle_idx >= 0 && g.particle_idx < particles_.count && particles_.inv_mass[g.particle_idx] > 0.0f) {
            ClothGrabItem copy = g;
            copy.compliance = std::max(0.0f, copy.compliance);
            copy.damping = std::max(0.0f, copy.damping);
            copy.lambda = 0.0f;
            grabs_.push_back(copy);
        }
    }
}

void XPBDClothSolver::update_grab_targets_multi(const Vec3 *targets, int32_t count) {
    if (!targets) return;
    const size_t n = std::min(grabs_.size(), static_cast<size_t>(std::max(0, count)));
    for (size_t i = 0; i < n; ++i) {
        grabs_[i].world_target = targets[i];
    }
}

void XPBDClothSolver::clear_grab() {
    grabs_.clear();
}

void XPBDClothSolver::solve_tethers(float dt_s, float max_step_cap) {
    const float inv_dt2 = 1.0f / (dt_s * dt_s);
    const int32_t n = particles_.count;
    for (size_t k = 0; k < tether_descs_.size(); ++k) {
        const auto &t = tether_descs_[k];
        if (t.anchor < 0 || t.anchor >= n || t.particle < 0 || t.particle >= n) continue;
        const float wa = particles_.inv_mass[t.anchor];
        const float wb = particles_.inv_mass[t.particle];
        const float w_sum = wa + wb;
        if (w_sum <= 1e-12f) continue;

        const Vec3 pa{particles_.pos_x[t.anchor], particles_.pos_y[t.anchor], particles_.pos_z[t.anchor]};
        const Vec3 pb{particles_.pos_x[t.particle], particles_.pos_y[t.particle], particles_.pos_z[t.particle]};
        const Vec3 d = pb - pa;
        const float d2 = length_sq(d);
        if (d2 <= t.max_dist * t.max_dist || d2 <= 1e-12f) {
            tether_lambdas_[k] = 0.0f;
            continue;
        }

        const float dist = std::sqrt(d2);
        const float C = dist - t.max_dist;
        const float alpha_tilde = std::max(0.0f, t.compliance) * inv_dt2;
        const float old_lam = tether_lambdas_[k];
        const float raw_dlam = (-C - alpha_tilde * old_lam) / (w_sum + alpha_tilde);
        const float new_lam = std::min(0.0f, old_lam + raw_dlam);
        float dlam = new_lam - old_lam;
        bool capped = false;
        if (max_step_cap > 0.0f && wb > 0.0f) {
            const float step_b = std::abs(dlam * wb);
            if (step_b > max_step_cap) {
                dlam = (dlam < 0.0f ? -1.0f : 1.0f) * (max_step_cap / wb);
                capped = true;
            }
        }
        tether_lambdas_[k] = old_lam + dlam;
        const Vec3 corr = d * (dlam / dist);
        if (wa > 0.0f) {
            particles_.pos_x[t.anchor] -= corr.x * wa;
            particles_.pos_y[t.anchor] -= corr.y * wa;
            particles_.pos_z[t.anchor] -= corr.z * wa;
        }
        if (wb > 0.0f) {
            particles_.pos_x[t.particle] += corr.x * wb;
            particles_.pos_y[t.particle] += corr.y * wb;
            particles_.pos_z[t.particle] += corr.z * wb;
            if (capped) {
                // Absorb excess transition pull inelastically so parameter tightening never kicks
                particles_.prev_pos_x[t.particle] += corr.x * (wb * 0.75f);
                particles_.prev_pos_y[t.particle] += corr.y * (wb * 0.75f);
                particles_.prev_pos_z[t.particle] += corr.z * (wb * 0.75f);
            }
        }
    }
}

void XPBDClothSolver::solve_retention_and_backstop(float dt_s, float frac, float max_step_cap, bool in_transition) {
    const float inv_dt2 = 1.0f / (dt_s * dt_s);
    const float ret_scale = std::max(0.0f, settings_.shape_retention_scale);
    const float bs_scale = std::max(0.0f, settings_.backstop_scale);
    const float step_cap = (max_step_cap > 0.0f) ? max_step_cap : 0.015f;

    for (int32_t i = 0; i < particles_.count; ++i) {
        const float w = particles_.inv_mass[i];
        if (w <= 0.0f) continue;

        const Vec3 ref_p{
            particles_.ref_start_x[i] + (particles_.ref_end_x[i] - particles_.ref_start_x[i]) * frac,
            particles_.ref_start_y[i] + (particles_.ref_end_y[i] - particles_.ref_start_y[i]) * frac,
            particles_.ref_start_z[i] + (particles_.ref_end_z[i] - particles_.ref_start_z[i]) * frac,
        };
        const Vec3 orig_pos{particles_.pos_x[i], particles_.pos_y[i], particles_.pos_z[i]};
        Vec3 pos = orig_pos;

        // 1. Soft Shape Retention (with smooth cap during live parameter transitions)
        const float base_rc = particles_.retention_compliance[i];
        if (base_rc >= 0.0f && ret_scale > 1e-5f) {
            const float eff_rc = base_rc / ret_scale;
            const Vec3 diff = pos - ref_p;
            const float d2 = length_sq(diff);
            if (d2 > 1e-12f) {
                const float dist = std::sqrt(d2);
                const float alpha_tilde = eff_rc * inv_dt2;
                float dlam = (-dist - alpha_tilde * particles_.retention_lambda[i]) / (w + alpha_tilde);
                float disp = w * dlam;
                if (in_transition && std::abs(disp) > step_cap) {
                    disp = (disp < 0.0f ? -step_cap : step_cap);
                    dlam = disp / w;
                }
                particles_.retention_lambda[i] += dlam;
                pos += diff * (disp / dist);
            }
        }

        // 2. Backstop Envelope (step-capped + inelastic prev_pos shift so resting or shrinking never kicks)
        bool hit_backstop = false;
        if (bs_scale > 1e-5f) {
            const float bs_dist = particles_.backstop_dist[i] * bs_scale;
            if (bs_dist > 1e-5f) {
                const Vec3 diff = pos - ref_p;
                const float d2 = length_sq(diff);
                if (d2 > bs_dist * bs_dist) {
                    const float d = std::sqrt(d2);
                    const float pen = std::min(d - bs_dist, step_cap);
                    pos += diff * (-pen / d);
                    hit_backstop = true;
                }
            }
            const float bs_in = particles_.backstop_inward_limit[i] * bs_scale;
            if (bs_in >= 0.0f && particles_.backstop_inward_limit[i] >= 0.0f) {
                const Vec3 rn{particles_.ref_nx[i], particles_.ref_ny[i], particles_.ref_nz[i]};
                const float s = dot(pos - ref_p, rn);
                if (s < -bs_in) {
                    const float pen = std::min(-bs_in - s, step_cap);
                    pos += rn * pen;
                    hit_backstop = true;
                }
            }
        }

        // Cap combined retention + backstop correction per substep and absorb excess transition pull inelastically
        Vec3 total_corr = pos - orig_pos;
        const float tc2 = length_sq(total_corr);
        if (tc2 > 1e-14f) {
            bool capped = false;
            if (in_transition && tc2 > step_cap * step_cap) {
                total_corr *= (step_cap / std::sqrt(tc2));
                pos = orig_pos + total_corr;
                capped = true;
            }
            if (capped) {
                particles_.prev_pos_x[i] += total_corr.x * 0.95f;
                particles_.prev_pos_y[i] += total_corr.y * 0.95f;
                particles_.prev_pos_z[i] += total_corr.z * 0.95f;
            } else if (hit_backstop) {
                particles_.prev_pos_x[i] += total_corr.x * 0.88f;
                particles_.prev_pos_y[i] += total_corr.y * 0.88f;
                particles_.prev_pos_z[i] += total_corr.z * 0.88f;
            }
        }

        particles_.pos_x[i] = pos.x;
        particles_.pos_y[i] = pos.y;
        particles_.pos_z[i] = pos.z;
    }
}

void XPBDClothSolver::solve_grabs(float dt_s) {
    if (grabs_.empty()) return;
    const float inv_dt2 = 1.0f / (dt_s * dt_s);
    for (auto &g : grabs_) {
        const int32_t i = g.particle_idx;
        if (i < 0 || i >= particles_.count) continue;
        const float w = particles_.inv_mass[i];
        if (w <= 0.0f) continue;
        const Vec3 p{particles_.pos_x[i], particles_.pos_y[i], particles_.pos_z[i]};
        const Vec3 diff = p - g.world_target;
        const float d2 = length_sq(diff);
        if (d2 <= 1e-12f) continue;
        const float d = std::sqrt(d2);
        const float alpha_tilde = g.compliance * inv_dt2;
        const float dlam = (-d - alpha_tilde * g.lambda) / (w + alpha_tilde);
        g.lambda += dlam;
        const Vec3 corr = diff * (w * dlam / d);
        particles_.pos_x[i] += corr.x;
        particles_.pos_y[i] += corr.y;
        particles_.pos_z[i] += corr.z;
    }
}

void XPBDClothSolver::solve_collider_contacts(float time_back, float max_push_cap) {
    contacts_.clear();
    if (colliders_.empty() || particles_.count <= 0) return;
    const float margin = std::max(0.0f, eff_scalars_init_ ? eff_collision_thickness_ : settings_.collision_thickness);
    const uint32_t mask = settings_.collision_mask;
    const bool has_rest_sd = rest_col_captured_ && (static_cast<int32_t>(colliders_.size()) == rest_col_count_);
    const int32_t np = particles_.count;

    float *__restrict px = particles_.pos_x.data();
    float *__restrict py = particles_.pos_y.data();
    float *__restrict pz = particles_.pos_z.data();
    float *__restrict ppx = particles_.prev_pos_x.data();
    float *__restrict ppy = particles_.prev_pos_y.data();
    float *__restrict ppz = particles_.prev_pos_z.data();
    const float *__restrict inv_m = particles_.inv_mass.data();

    // Compute cloth AABB once per substep to broadphase-cull distant colliders
    float bmin_x = px[0], bmax_x = bmin_x;
    float bmin_y = py[0], bmax_y = bmin_y;
    float bmin_z = pz[0], bmax_z = bmin_z;
    for (int32_t i = 1; i < np; ++i) {
        const float x = px[i], y = py[i], z = pz[i];
        if (x < bmin_x) bmin_x = x; else if (x > bmax_x) bmax_x = x;
        if (y < bmin_y) bmin_y = y; else if (y > bmax_y) bmax_y = y;
        if (z < bmin_z) bmin_z = z; else if (z > bmax_z) bmax_z = z;
    }

    for (size_t ci = 0; ci < colliders_.size(); ++ci) {
        const auto &c_raw = colliders_[ci];
        if (!c_raw.enabled) continue;
        if ((c_raw.collision_layer & mask) == 0u) continue;
        const float *col_sd = has_rest_sd ? (rest_col_sd_.data() + ci * static_cast<size_t>(np)) : nullptr;
        const float *tri_sd = (has_rest_sd && !rest_tri_col_sd_.empty())
            ? (rest_tri_col_sd_.data() + ci * static_cast<size_t>(tri_count_))
            : nullptr;

        Vec3 cpos = c_raw.pos;
        if (time_back > 1e-6f && length_sq(c_raw.vel) > 1e-6f) {
            cpos = c_raw.pos - c_raw.vel * time_back;
        }

        const bool is_plane = (c_raw.shape_type == ColliderShapeType::COL_PLANE);
        const bool inv_flag = (c_raw.inverted != 0);
        // Fitted-garment body envelope: when a cloth particle starts closely fitted around an anatomical body collider
        // (margin < rest_sd <= margin + fit_extra), preserve its rest silhouette so approximate capsules never let skin
        // poke through, while loose/distant parts (rest_sd >= margin + fit_extra + 14mm) stay at exact base `margin`.
        const float fit_extra = (!is_plane && !inv_flag && has_rest_sd) ? std::min(0.014f, margin * 1.4f) : 0.0f;
        const float max_eff_margin = margin + fit_extra;
        const float reach = c_raw.bound_radius + max_eff_margin + 0.03f;
        if (!is_plane && !inv_flag) {
            if (cpos.x + reach < bmin_x || cpos.x - reach > bmax_x ||
                cpos.y + reach < bmin_y || cpos.y - reach > bmax_y ||
                cpos.z + reach < bmin_z || cpos.z - reach > bmax_z) {
                continue;
            }
        }

        const float max_reach = c_raw.bound_radius + max_eff_margin + 0.02f;
        const float eff_fric = std::max(settings_.friction, c_raw.friction);

        // Precompute collider world basis & tight world AABB ONCE outside inner triangle & vertex loops
        const Vec3 ax_y = normalize_safe(quat_rotate(c_raw.quat, Vec3{0.0f, 1.0f, 0.0f}), Vec3{0.0f, 0.0f, 1.0f});
        const Vec3 ax_x = quat_rotate(c_raw.quat, Vec3{1.0f, 0.0f, 0.0f});
        const Vec3 ax_z = quat_rotate(c_raw.quat, Vec3{0.0f, 0.0f, 1.0f});
        const float c_rad = std::max(0.0f, c_raw.radius);
        const float c_hh = std::max(0.0f, c_raw.half_height);
        const Vec3 core_he = c_raw.core_he;
        const float eff_cr = c_raw.eff_cr;
        const ColliderShapeType stype = c_raw.shape_type;

        float cmin_x = -1e30f, cmax_x = 1e30f;
        float cmin_y = -1e30f, cmax_y = 1e30f;
        float cmin_z = -1e30f, cmax_z = 1e30f;
        if (!is_plane && !inv_flag) {
            float ex = max_reach, ey = max_reach, ez = max_reach;
            if (stype == ColliderShapeType::COL_CAPSULE) {
                const float rm = c_rad + max_eff_margin + 0.01f;
                ex = std::abs(ax_y.x) * c_hh + rm;
                ey = std::abs(ax_y.y) * c_hh + rm;
                ez = std::abs(ax_y.z) * c_hh + rm;
            } else if (stype == ColliderShapeType::COL_SPHERE) {
                const float rm = c_rad + max_eff_margin + 0.01f;
                ex = ey = ez = rm;
            } else {
                const float hx = c_raw.half_extents.x;
                const float hy = c_raw.half_extents.y;
                const float hz = c_raw.half_extents.z;
                const float pad = max_eff_margin + 0.01f;
                ex = std::abs(ax_x.x) * hx + std::abs(ax_y.x) * hy + std::abs(ax_z.x) * hz + pad;
                ey = std::abs(ax_x.y) * hx + std::abs(ax_y.y) * hy + std::abs(ax_z.y) * hz + pad;
                ez = std::abs(ax_x.z) * hx + std::abs(ax_y.z) * hy + std::abs(ax_z.z) * hz + pad;
            }
            cmin_x = cpos.x - ex; cmax_x = cpos.x + ex;
            cmin_y = cpos.y - ey; cmax_y = cpos.y + ey;
            cmin_z = cpos.z - ez; cmax_z = cpos.z + ez;
            if (cmax_x < bmin_x || cmin_x > bmax_x ||
                cmax_y < bmin_y || cmin_y > bmax_y ||
                cmax_z < bmin_z || cmin_z > bmax_z) {
                continue;
            }
        }

        auto eval_fast = [&](const Vec3 &pw, float &out_sd, Vec3 &out_n) {
            const Vec3 rel = pw - cpos;
            if (stype == ColliderShapeType::COL_CAPSULE) {
                const float proj = std::clamp(dot(rel, ax_y), -c_hh, c_hh);
                const Vec3 diff = rel - ax_y * proj;
                const float d2 = length_sq(diff);
                if (d2 > 1e-12f) {
                    const float d = std::sqrt(d2);
                    const Vec3 n = diff * (1.0f / d);
                    out_sd = inv_flag ? (c_rad - d) : (d - c_rad);
                    out_n = inv_flag ? -n : n;
                } else {
                    const Vec3 n = ax_x;
                    out_sd = inv_flag ? c_rad : -c_rad;
                    out_n = inv_flag ? -n : n;
                }
                return;
            }
            if (stype == ColliderShapeType::COL_SPHERE) {
                const float d2 = length_sq(rel);
                if (d2 > 1e-12f) {
                    const float d = std::sqrt(d2);
                    const Vec3 n = rel * (1.0f / d);
                    out_sd = inv_flag ? (c_rad - d) : (d - c_rad);
                    out_n = inv_flag ? -n : n;
                } else {
                    out_sd = inv_flag ? c_rad : -c_rad;
                    out_n = Vec3{0.0f, 0.0f, 1.0f};
                }
                return;
            }
            if (stype == ColliderShapeType::COL_PLANE) {
                const Vec3 n = inv_flag ? -ax_y : ax_y;
                out_sd = dot(rel, n);
                out_n = n;
                return;
            }
            // COL_BOX or COL_ROUNDED_BOX using precomputed orthonormal basis (no quat ops!)
            const Vec3 p_loc{dot(rel, ax_x), dot(rel, ax_y), dot(rel, ax_z)};
            float sd = 0.0f;
            Vec3 n_loc, surf_loc;
            eval_rounded_box_sdf(p_loc, core_he, eff_cr, sd, n_loc, surf_loc);
            const Vec3 nw = ax_x * n_loc.x + ax_y * n_loc.y + ax_z * n_loc.z;
            out_sd = inv_flag ? -sd : sd;
            out_n = inv_flag ? -nw : nw;
        };

        auto eval_fitted_margin = [&](float rest_sd) -> float {
            if (rest_sd <= margin) {
                return rest_sd;
            }
            if (fit_extra <= 1e-5f) {
                return margin;
            }
            const float fit_hi = margin + fit_extra;
            const float fade_hi = fit_hi + 0.014f;
            if (rest_sd <= fit_hi) {
                return std::max(margin, rest_sd - 0.0005f);
            }
            if (rest_sd < fade_hi) {
                const float t = (rest_sd - fit_hi) / 0.014f;
                return std::max(margin, (fit_hi - 0.0005f) * (1.0f - t) + margin * t);
            }
            return margin;
        };

        // Triangle-centroid pass over pre-filtered dynamic triangles prevents narrow limb capsules
        // from slipping between adjacent vertices (half-space planes never need this pass)
        if (!is_plane && !dyn_tri_src_.empty()) {
            const int32_t *__restrict dt_idx = dyn_tri_indices_.data();
            const int32_t *__restrict dt_src = dyn_tri_src_.data();
            const int32_t dt_n = static_cast<int32_t>(dyn_tri_src_.size());
            for (int32_t di = 0; di < dt_n; ++di) {
                const int32_t i0 = dt_idx[di * 3 + 0];
                const int32_t i1 = dt_idx[di * 3 + 1];
                const int32_t i2 = dt_idx[di * 3 + 2];

                const float pmx = (px[i0] + px[i1] + px[i2]) * (1.0f / 3.0f);
                if (pmx < cmin_x || pmx > cmax_x) continue;
                const float pmy = (py[i0] + py[i1] + py[i2]) * (1.0f / 3.0f);
                if (pmy < cmin_y || pmy > cmax_y) continue;
                const float pmz = (pz[i0] + pz[i1] + pz[i2]) * (1.0f / 3.0f);
                if (pmz < cmin_z || pmz > cmax_z) continue;
                const Vec3 pm{pmx, pmy, pmz};
                float sd = 0.0f;
                Vec3 nw{0.0f, 0.0f, 1.0f};
                eval_fast(pm, sd, nw);
                const int32_t ti = dt_src[di];
                const float tri_rest_sd = tri_sd
                    ? tri_sd[ti]
                    : (col_sd ? std::min(col_sd[i0], std::min(col_sd[i1], col_sd[i2])) : 1e6f);
                const float tri_margin = (tri_sd || col_sd) ? eval_fitted_margin(tri_rest_sd) : margin;
                if (sd < tri_margin) {
                    const float w0 = inv_m[i0];
                    const float w1 = inv_m[i1];
                    const float w2 = inv_m[i2];
                    const float pen = std::min(tri_margin - sd, max_push_cap);
                    const float push = (0.90f * pen) / (w0 + w1 + w2);
                    auto push_tri_v = [&](int32_t idx, float wi) {
                        const float p = push * wi;
                        const float dx = nw.x * p, dy = nw.y * p, dz = nw.z * p;
                        px[idx] += dx; py[idx] += dy; pz[idx] += dz;
                        ppx[idx] += dx; ppy[idx] += dy; ppz[idx] += dz;
                        contact_touched_[idx] = 1;
                    };
                    push_tri_v(i0, w0);
                    push_tri_v(i1, w1);
                    push_tri_v(i2, w2);
                }
            }
        }

        // Particle-vertex pass guarantees every particle resolves smoothly outside effective rest clearance margin
        for (int32_t i = 0; i < np; ++i) {
            if (inv_m[i] <= 0.0f) continue;
            const float x = px[i];
            if (x < cmin_x || x > cmax_x) continue;
            const float y = py[i];
            if (y < cmin_y || y > cmax_y) continue;
            const float z = pz[i];
            if (z < cmin_z || z > cmax_z) continue;
            const Vec3 pw{x, y, z};
            float sd = 0.0f;
            Vec3 nw{0.0f, 0.0f, 1.0f};
            eval_fast(pw, sd, nw);
            const float eff_margin = col_sd ? eval_fitted_margin(col_sd[i]) : margin;
            if (sd < eff_margin) {
                const float push = std::min(eff_margin - sd, max_push_cap);
                const float dx = nw.x * push;
                const float dy = nw.y * push;
                const float dz = nw.z * push;
                px[i] += dx; py[i] += dy; pz[i] += dz;
                // Exact inelastic prev_pos shift eliminates fake +push/dt bounce velocity for all resting contacts
                ppx[i] += dx; ppy[i] += dy; ppz[i] += dz;
                contact_touched_[i] = 1;

                ClothContactInfo cinfo;
                cinfo.particle_idx = i;
                cinfo.collider_idx = ci;
                cinfo.normal = nw;
                cinfo.collider_vel = c_raw.vel;
                cinfo.friction = eff_fric;
                cinfo.push_dist = push;
                contacts_.push_back(cinfo);
            }
        }
    }
    stats_.active_contacts = static_cast<int32_t>(contacts_.size());
}

void XPBDClothSolver::build_self_collision_pairs() {
    self_pairs_.clear();
    const int32_t n = particles_.count;
    if ((!settings_.enable_self_collision && self_col_ramp_ <= 1e-4f) || n <= 1 || hash_count_.empty()) {
        return;
    }
    const float sc_r = eff_scalars_init_ ? eff_self_col_radius_ : settings_.self_collision_radius;
    if (sc_r <= 1e-4f) return;

    // Broadphase skin margin allows caching candidate pairs cleanly across all substeps of step_once()
    const float query_r = sc_r + 0.010f;
    const float query_r2 = query_r * query_r;
    const float cell_size = std::max(query_r, 0.010f);
    const float inv_cell = 1.0f / cell_size;
    const int32_t hsz = static_cast<int32_t>(hash_count_.size());
    const int32_t mask = hsz - 1;

    std::fill(hash_count_.begin(), hash_count_.end(), 0);
    for (int32_t i = 0; i < n; ++i) {
        const int32_t cx = static_cast<int32_t>(std::floor(particles_.pos_x[i] * inv_cell));
        const int32_t cy = static_cast<int32_t>(std::floor(particles_.pos_y[i] * inv_cell));
        const int32_t cz = static_cast<int32_t>(std::floor(particles_.pos_z[i] * inv_cell));
        p_cell_x_[i] = cx;
        p_cell_y_[i] = cy;
        p_cell_z_[i] = cz;
        const int32_t h = spatial_hash_cell(cx, cy, cz, mask);
        ++hash_count_[h];
    }

    int32_t sum = 0;
    for (int32_t h = 0; h < hsz; ++h) {
        hash_offset_[h] = sum;
        hash_cursor_[h] = sum;
        sum += hash_count_[h];
    }
    hash_offset_[hsz] = sum;

    for (int32_t i = 0; i < n; ++i) {
        const int32_t h = spatial_hash_cell(p_cell_x_[i], p_cell_y_[i], p_cell_z_[i], mask);
        hash_sorted_[hash_cursor_[h]++] = i;
    }

    // 13 forward half-shell offsets (+ home cell handled separately) visit every adjacent pair exactly once
    static constexpr int32_t kFwdOff[13][3] = {
        { 0,  0,  1},
        { 0,  1, -1}, { 0,  1,  0}, { 0,  1,  1},
        { 1, -1, -1}, { 1, -1,  0}, { 1, -1,  1},
        { 1,  0, -1}, { 1,  0,  0}, { 1,  0,  1},
        { 1,  1, -1}, { 1,  1,  0}, { 1,  1,  1},
    };

    const float *__restrict px = particles_.pos_x.data();
    const float *__restrict py = particles_.pos_y.data();
    const float *__restrict pz = particles_.pos_z.data();
    const float *__restrict rx = particles_.rest_pos_x.data();
    const float *__restrict ry = particles_.rest_pos_y.data();
    const float *__restrict rz = particles_.rest_pos_z.data();
    const float *__restrict inv_m = particles_.inv_mass.data();
    const int32_t *__restrict shell = particles_.shell_id.data();

    auto consider_pair = [&](int32_t i, int32_t j) {
        if ((inv_m[i] + inv_m[j]) <= 1e-12f) return;
        const float dx = px[i] - px[j];
        const float dy = py[i] - py[j];
        const float dz = pz[i] - pz[j];
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= query_r2 || d2 <= 1e-12f) return;
        if (shell[i] == shell[j] && is_self_excluded(i, j)) return;

        // C0-continuous rest-gap clamping (no discontinuous jump at rd == sc_r) keeps tight pleats calm at idle
        const float rdx = rx[i] - rx[j];
        const float rdy = ry[i] - ry[j];
        const float rdz = rz[i] - rz[j];
        const float rd2 = rdx * rdx + rdy * rdy + rdz * rdz;
        const float rd = std::sqrt(rd2);
        const float eff_r = std::max(0.001f, std::min(sc_r, rd * 0.80f));
        self_pairs_.push_back({i, j, eff_r});
    };

    for (int32_t i = 0; i < n; ++i) {
        const int32_t cx = p_cell_x_[i];
        const int32_t cy = p_cell_y_[i];
        const int32_t cz = p_cell_z_[i];

        const int32_t h0 = spatial_hash_cell(cx, cy, cz, mask);
        for (int32_t idx = hash_offset_[h0]; idx < hash_offset_[h0 + 1]; ++idx) {
            const int32_t j = hash_sorted_[idx];
            if (j <= i) continue;
            if (p_cell_x_[j] != cx || p_cell_y_[j] != cy || p_cell_z_[j] != cz) continue;
            consider_pair(i, j);
        }

        for (int32_t f = 0; f < 13; ++f) {
            const int32_t nx = cx + kFwdOff[f][0];
            const int32_t ny = cy + kFwdOff[f][1];
            const int32_t nz = cz + kFwdOff[f][2];
            const int32_t hf = spatial_hash_cell(nx, ny, nz, mask);
            const int32_t b_start = hash_offset_[hf];
            const int32_t b_end = hash_offset_[hf + 1];
            for (int32_t idx = b_start; idx < b_end; ++idx) {
                const int32_t j = hash_sorted_[idx];
                if (p_cell_x_[j] != nx || p_cell_y_[j] != ny || p_cell_z_[j] != nz) continue;
                consider_pair(i, j);
            }
        }
    }
}

void XPBDClothSolver::solve_self_collision_pairs(float dt_s, float max_push_cap, float ramp_weight) {
    stats_.active_self_contacts = 0;
    if (ramp_weight <= 1e-4f || self_pairs_.empty()) {
        return;
    }

    const float inv_dt2 = 1.0f / (dt_s * dt_s);
    const float sc_comp = std::max(1e-5f, settings_.self_collision_compliance) / std::max(0.08f, ramp_weight);
    const float alpha_tilde = sc_comp * inv_dt2;
    const bool low_substep = (dt_s > 0.007f);
    const float base_pair_cap = low_substep ? 0.0028f : 0.0045f;
    const float base_vert_cap = low_substep ? 0.0036f : 0.0055f;
    const float pair_cap = std::min(max_push_cap, base_pair_cap) * (0.25f + 0.75f * ramp_weight);
    const float vert_cap = std::min(max_push_cap, base_vert_cap) * (0.25f + 0.75f * ramp_weight);
    const float relax = (dt_s > 0.012f) ? 0.40f : (low_substep ? 0.52f : 0.68f);

    float *__restrict px = particles_.pos_x.data();
    float *__restrict py = particles_.pos_y.data();
    float *__restrict pz = particles_.pos_z.data();
    const float *__restrict inv_m = particles_.inv_mass.data();

    // Enforce cumulative per-particle push budget during turn-on ramp (0->1) and at low substeps (dt_s > 7ms)
    // so multi-neighbor pleat self-contacts never overshoot or fight stretch constraints.
    const bool use_vert_budget = (ramp_weight < 0.99f || max_push_cap < 0.012f || low_substep);
    if (use_vert_budget) {
        std::fill(sc_dx_.begin(), sc_dx_.end(), 0.0f);
    }

    int32_t sc_hits = 0;
    for (const auto &pr : self_pairs_) {
        const int32_t i = pr.a;
        const int32_t j = pr.b;
        const float wi = inv_m[i];
        const float wj = inv_m[j];
        const float w_sum = wi + wj;
        if (w_sum <= 1e-12f) continue;

        const float dx = px[i] - px[j];
        const float dy = py[i] - py[j];
        const float dz = pz[i] - pz[j];
        const float d2 = dx * dx + dy * dy + dz * dz;
        const float eff_r = pr.eff_r;
        if (d2 >= eff_r * eff_r || d2 <= 1e-12f) continue;

        const float dist = std::sqrt(d2);
        const float pen = eff_r - dist;
        float push = (pen * w_sum) / (w_sum + alpha_tilde);
        push = std::min(push * (relax * ramp_weight), pair_cap);

        float sc = 1.0f;
        if (use_vert_budget) {
            if (wi > 0.0f) {
                const float rem = std::max(0.0f, vert_cap - sc_dx_[i]);
                const float mi = push * (wi / w_sum);
                if (mi > rem) sc = std::min(sc, rem / std::max(1e-7f, mi));
            }
            if (wj > 0.0f) {
                const float rem = std::max(0.0f, vert_cap - sc_dx_[j]);
                const float mj = push * (wj / w_sum);
                if (mj > rem) sc = std::min(sc, rem / std::max(1e-7f, mj));
            }
            if (sc <= 1e-5f) continue;
            push *= sc;
            if (wi > 0.0f) sc_dx_[i] += push * (wi / w_sum);
            if (wj > 0.0f) sc_dx_[j] += push * (wj / w_sum);
        }

        const float s = push / (dist * w_sum);
        const float cx = dx * s, cy = dy * s, cz = dz * s;

        if (wi > 0.0f) {
            const float mx = cx * wi, my = cy * wi, mz = cz * wi;
            px[i] += mx; py[i] += my; pz[i] += mz;
            contact_touched_[i] = 1;
        }
        if (wj > 0.0f) {
            const float mx = cx * wj, my = cy * wj, mz = cz * wj;
            px[j] -= mx; py[j] -= my; pz[j] -= mz;
            contact_touched_[j] = 1;
        }
        ++sc_hits;
    }
    stats_.active_self_contacts = sc_hits;
}

void XPBDClothSolver::capture_rest_collider_sd(int32_t ci) {
    const int32_t np = particles_.count;
    const auto &c = colliders_[static_cast<size_t>(ci)];
    float *row = rest_col_sd_.data() + static_cast<size_t>(ci) * static_cast<size_t>(np);
    std::fill_n(row, static_cast<size_t>(np), 1e6f);
    if (tri_count_ > 0) {
        float *trow = rest_tri_col_sd_.data() + static_cast<size_t>(ci) * static_cast<size_t>(tri_count_);
        std::fill_n(trow, static_cast<size_t>(tri_count_), 1e6f);
    }
    if (!c.enabled || c.shape_type == ColliderShapeType::COL_PLANE) {
        return;
    }
    // Always capture from reference rest pose (ref_end), never from deformed live pos
    for (int32_t i = 0; i < np; ++i) {
        const Vec3 pw{particles_.ref_end_x[i], particles_.ref_end_y[i], particles_.ref_end_z[i]};
        float sd = 0.0f;
        Vec3 nw{0.0f, 0.0f, 1.0f};
        eval_collider_sdf(c, pw, sd, nw);
        if (sd < 0.06f) {
            row[i] = sd;
        }
    }
    if (tri_count_ > 0) {
        float *trow = rest_tri_col_sd_.data() + static_cast<size_t>(ci) * static_cast<size_t>(tri_count_);
        for (int32_t ti = 0; ti < tri_count_; ++ti) {
            const int32_t i0 = tri_indices_[ti * 3 + 0];
            const int32_t i1 = tri_indices_[ti * 3 + 1];
            const int32_t i2 = tri_indices_[ti * 3 + 2];
            const Vec3 pm{
                (particles_.ref_end_x[i0] + particles_.ref_end_x[i1] + particles_.ref_end_x[i2]) * (1.0f / 3.0f),
                (particles_.ref_end_y[i0] + particles_.ref_end_y[i1] + particles_.ref_end_y[i2]) * (1.0f / 3.0f),
                (particles_.ref_end_z[i0] + particles_.ref_end_z[i1] + particles_.ref_end_z[i2]) * (1.0f / 3.0f),
            };
            float sd = 0.0f;
            Vec3 nw{0.0f, 0.0f, 1.0f};
            eval_collider_sdf(c, pm, sd, nw);
            if (sd < 0.06f) {
                trow[ti] = sd;
            }
        }
    }
}

void XPBDClothSolver::step(float delta_time) {
    if (topology_dirty_) {
        compile_topology();
    }
    stats_.particle_count = particles_.count;
    stats_.stretch_count = static_cast<int32_t>(stretch_descs_.size());
    stats_.bend_count = static_cast<int32_t>(bend_descs_.size());
    stats_.tether_count = static_cast<int32_t>(tether_descs_.size());
    stats_.substeps_executed = 0;
    stats_.active_contacts = 0;
    stats_.active_self_contacts = 0;
    stats_.step_us = 0.0;
    stats_.integrate_us = 0.0;
    stats_.constraints_us = 0.0;
    stats_.collision_us = 0.0;

    if (particles_.count <= 0) {
        return;
    }

    const float clamped_dt = std::min(std::max(delta_time, 0.0f), std::max(1e-4f, settings_.max_delta));
    if (clamped_dt <= 1e-6f) {
        return;
    }

    ensure_rest_collider_sd();

    const auto t0 = std::chrono::steady_clock::now();
    constexpr float kMaxChunkDt = 1.0f / 55.0f;
    if (clamped_dt > kMaxChunkDt) {
        const int32_t chunks = std::min<int32_t>(3, static_cast<int32_t>(std::ceil(clamped_dt / (1.0f / 60.0f))));
        const float chunk_dt = clamped_dt / static_cast<float>(chunks);
        for (int32_t ch = 0; ch < chunks; ++ch) {
            const float ts = static_cast<float>(ch) / static_cast<float>(chunks);
            const float te = static_cast<float>(ch + 1) / static_cast<float>(chunks);
            step_once(chunk_dt, ts, te);
        }
    } else {
        step_once(clamped_dt, 0.0f, 1.0f);
    }
    const auto t1 = std::chrono::steady_clock::now();
    stats_.step_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
}

void XPBDClothSolver::ensure_rest_collider_sd() {
    if (colliders_.empty() || particles_.count <= 0) {
        return;
    }
    const int32_t nc = static_cast<int32_t>(colliders_.size());
    const int32_t np = particles_.count;
    if (!rest_col_captured_ || nc != rest_col_count_) {
        rest_col_sd_.assign(static_cast<size_t>(nc) * static_cast<size_t>(np), 1e6f);
        rest_tri_col_sd_.assign(static_cast<size_t>(nc) * static_cast<size_t>(tri_count_), 1e6f);
        rest_col_fingerprints_.resize(static_cast<size_t>(nc), 0ULL);
        for (int32_t ci = 0; ci < nc; ++ci) {
            rest_col_fingerprints_[static_cast<size_t>(ci)] = compute_collider_fingerprint(colliders_[static_cast<size_t>(ci)]);
            capture_rest_collider_sd(ci);
        }
        rest_col_captured_ = true;
        rest_col_count_ = nc;
    } else {
        for (int32_t ci = 0; ci < nc; ++ci) {
            const uint64_t fp = compute_collider_fingerprint(colliders_[static_cast<size_t>(ci)]);
            if (fp != rest_col_fingerprints_[static_cast<size_t>(ci)]) {
                rest_col_fingerprints_[static_cast<size_t>(ci)] = fp;
                capture_rest_collider_sd(ci);
            }
        }
    }
}

void XPBDClothSolver::step_coupled_slice(
    float slice_dt,
    float t_start,
    float t_end,
    int32_t substep_override,
    bool reset_stats
) {
    if (topology_dirty_) {
        compile_topology();
    }
    if (reset_stats) {
        stats_.substeps_executed = 0;
        stats_.active_contacts = 0;
        stats_.active_self_contacts = 0;
        stats_.step_us = 0.0;
        stats_.integrate_us = 0.0;
        stats_.constraints_us = 0.0;
        stats_.collision_us = 0.0;
    }
    if (particles_.count <= 0) {
        return;
    }
    const float clamped_dt = std::min(std::max(slice_dt, 0.0f), std::max(1e-4f, settings_.max_delta));
    if (clamped_dt <= 1e-6f) {
        return;
    }
    ensure_rest_collider_sd();

    const auto t0 = std::chrono::steady_clock::now();
    step_once(clamped_dt, t_start, t_end, substep_override);
    const auto t1 = std::chrono::steady_clock::now();
    stats_.step_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
}

void XPBDClothSolver::step_once(float step_dt, float t_start, float t_end, int32_t substep_override) {
    using clock = std::chrono::steady_clock;
    const int32_t substeps = (substep_override > 0) ? substep_override : std::max(1, settings_.substeps);
    const int32_t base_iters = std::max(1, settings_.solver_iterations);
    // At low substeps (<=4), ensure >=3 constraint iterations BEFORE collisions (replaces post-contact stretch)
    const int32_t iters = (substeps <= 4) ? std::max(base_iters, 3) : base_iters;
    const float dt_s = step_dt / static_cast<float>(substeps);
    const int32_t n = particles_.count;

    // Advance smooth live parameter ramps once per step (zero cost when idle/settled)
    advance_param_ramps(step_dt);

    const Vec3 g_acc = eff_scalars_init_ ? eff_gravity_ : (settings_.gravity * settings_.gravity_scale);
    const Vec3 wind_vec = eff_scalars_init_
        ? eff_wind_vec_
        : (normalize_safe(settings_.wind_direction, {1.0f, 0.0f, 0.0f}) * (settings_.wind_strength * settings_.wind_scale));
    const float w_str = length(wind_vec);
    const bool has_wind = (w_str > 1e-5f);
    const Vec3 wind_dir = has_wind ? (wind_vec * (1.0f / w_str)) : Vec3{1.0f, 0.0f, 0.0f};
    const Vec3 wind_up_ref = std::abs(wind_dir.z) < 0.9f ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
    const Vec3 wind_side = normalize_safe(cross(wind_dir, wind_up_ref), {0.0f, 1.0f, 0.0f});
    const float drag_val = eff_scalars_init_ ? eff_aero_drag_ : std::max(0.0f, settings_.aero_drag);
    const float lift_val = eff_scalars_init_ ? eff_aero_lift_ : std::max(0.0f, settings_.aero_lift);
    const float base_damp = eff_scalars_init_ ? eff_damping_ : std::max(0.0f, settings_.damping);
    const bool has_aero = (drag_val > 1e-5f || lift_val > 1e-5f);
    const float max_v = std::max(0.5f, settings_.max_velocity);
    const float max_v2 = max_v * max_v;

    // Implicit XPBD bending damping scales up gently at low substeps (<=4) to kill low-step flutter
    const float bend_damp = (substeps <= 2) ? 0.48f : ((substeps <= 4) ? 0.25f : 0.12f);

    // Broadphase self-collision pair discovery runs ONCE per step_once (5x-8x faster & smooth every substep!)
    const auto tbp0 = clock::now();
    if (settings_.enable_self_collision || self_col_ramp_ > 1e-4f) {
        build_self_collision_pairs();
    } else {
        self_pairs_.clear();
    }
    const auto tbp1 = clock::now();
    stats_.collision_us += std::chrono::duration<double, std::micro>(tbp1 - tbp0).count();

    const KernelDispatch &kernels = get_kernel_dispatch(simd_backend_);
    for (int32_t sub = 0; sub < substeps; ++sub) {
        const float frac = t_start + (t_end - t_start) * (static_cast<float>(sub + 1) / static_cast<float>(substeps));
        const float trans_alpha = (param_transition_timer_ > 1e-5f)
            ? std::clamp(param_transition_timer_ / 0.22f, 0.0f, 1.0f)
            : 0.0f;
        const bool in_transition = (trans_alpha > 1e-4f);
        const float eff_damping = base_damp + trans_alpha * 3.5f;
        const float damp_factor = std::exp(-eff_damping * dt_s);
        // Smoothly interpolate caps with trans_alpha so there is NEVER a cliff when a transition finishes
        const float trans_cap_sub = 0.008f / static_cast<float>(substeps);
        const float max_step_cap = 0.020f + (trans_cap_sub - 0.020f) * trans_alpha;
        const float max_bend_cap = 0.004f + (std::min(0.004f, trans_cap_sub) - 0.004f) * trans_alpha;
        const float bend_prev_abs = 0.65f * trans_alpha;
        const float max_col_push = 0.025f + (std::max(0.002f, trans_cap_sub) - 0.025f) * trans_alpha;

        for (auto &b : stretch_batches_) std::fill(b.lambda.begin(), b.lambda.end(), 0.0f);
        for (auto &b : bend_batches_) std::fill(b.lambda.begin(), b.lambda.end(), 0.0f);
        std::fill(tether_lambdas_.begin(), tether_lambdas_.end(), 0.0f);
        std::fill(particles_.retention_lambda.begin(), particles_.retention_lambda.end(), 0.0f);
        for (auto &g : grabs_) g.lambda = 0.0f;

        // 1. Integrate & Unconditionally Stable Fast Implicit Aerodynamics
        const auto ti0 = clock::now();
        std::fill(aero_dv_x_.begin(), aero_dv_x_.end(), 0.0f);
        std::fill(aero_dv_y_.begin(), aero_dv_y_.end(), 0.0f);
        std::fill(aero_dv_z_.begin(), aero_dv_z_.end(), 0.0f);

        auto eval_wind_at = [&](const Vec3 &p) -> Vec3 {
            if (!has_wind) return {0.0f, 0.0f, 0.0f};
            const float spatial = p.x * 1.7f + p.y * 2.3f + p.z * 1.3f;
            const float phase = sim_time_ * settings_.wind_frequency + spatial;
            const float s1 = std::sin(phase);
            const float s2 = std::sin(phase * 2.37f + 1.1f);
            const float gust = 0.65f + 0.35f * s1 + settings_.wind_turbulence * 0.35f * s2;
            const float cross_mag = w_str * settings_.wind_turbulence * 0.22f * s2;
            return wind_dir * (w_str * gust) + wind_side * cross_mag;
        };

        // Fast check: skip triangle aero completely when wind is off and cloth is stationary
        bool run_aero = has_aero && tri_count_ > 0;
        if (run_aero && !has_wind) {
            float v2_max_chk = 0.0f;
            for (int32_t i = 0; i < n; ++i) {
                const float v2i = particles_.vel_x[i] * particles_.vel_x[i] +
                                  particles_.vel_y[i] * particles_.vel_y[i] +
                                  particles_.vel_z[i] * particles_.vel_z[i];
                if (v2i > v2_max_chk) v2_max_chk = v2i;
            }
            if (v2_max_chk < 1e-6f) {
                run_aero = false;
            }
        }

        if (run_aero) {
            const float drag_c = drag_val;
            const float lift_c = lift_val;
            const int32_t *__restrict t_idx = tri_indices_.data();
            const float *__restrict px = particles_.pos_x.data();
            const float *__restrict py = particles_.pos_y.data();
            const float *__restrict pz = particles_.pos_z.data();
            const float *__restrict vx_a = particles_.vel_x.data();
            const float *__restrict vy_a = particles_.vel_y.data();
            const float *__restrict vz_a = particles_.vel_z.data();
            for (int32_t ti = 0; ti < tri_count_; ++ti) {
                const int32_t i0 = t_idx[ti * 3 + 0];
                const int32_t i1 = t_idx[ti * 3 + 1];
                const int32_t i2 = t_idx[ti * 3 + 2];
                if (i0 < 0 || i0 >= n || i1 < 0 || i1 >= n || i2 < 0 || i2 >= n) continue;

                const Vec3 p0{px[i0], py[i0], pz[i0]};
                const Vec3 p1{px[i1], py[i1], pz[i1]};
                const Vec3 p2{px[i2], py[i2], pz[i2]};
                const Vec3 cr = cross(p1 - p0, p2 - p0);
                const float area2_sq = length_sq(cr);
                if (area2_sq < 1e-12f) continue;

                Vec3 v_rel{
                    (vx_a[i0] + vx_a[i1] + vx_a[i2]) * (1.0f / 3.0f),
                    (vy_a[i0] + vy_a[i1] + vy_a[i2]) * (1.0f / 3.0f),
                    (vz_a[i0] + vz_a[i1] + vz_a[i2]) * (1.0f / 3.0f),
                };
                if (has_wind) {
                    const Vec3 p_cen = (p0 + p1 + p2) * (1.0f / 3.0f);
                    v_rel -= eval_wind_at(p_cen) * 0.45f;
                }
                const float vr2 = length_sq(v_rel);
                if (vr2 <= 1e-10f) continue;
                if (vr2 > max_v2) {
                    v_rel *= (max_v / std::sqrt(vr2));
                }
                const Vec3 nrm = cr * (1.0f / std::sqrt(area2_sq));
                const float vn = dot(v_rel, nrm);
                // Fast unconditionally-stable Padé implicit normal drag: strictly in [0, 1), zero exp() cost!
                const float k_n = drag_c * (1.0f + 0.35f * std::min(std::abs(vn), max_v));
                const float x = k_n * dt_s;
                const float x_num = x + 0.5f * x * x;
                const float frac_n = x_num / (1.0f + x_num);
                Vec3 dv_tot = nrm * (-vn * frac_n);

                if (lift_c > 1e-5f) {
                    const Vec3 ld = cross(v_rel, cross(nrm, v_rel));
                    const float ld2 = length_sq(ld);
                    if (ld2 > 1e-10f) {
                        const float vr_mag = std::sqrt(std::min(vr2, max_v2));
                        const float l_acc = (-lift_c * 0.45f * vn * vr_mag) / (1.0f + 0.25f * vr_mag);
                        const float l_dv = std::clamp(l_acc * dt_s, -0.35f * vr_mag, 0.35f * vr_mag);
                        dv_tot += ld * (l_dv / std::sqrt(ld2));
                    }
                }
                aero_dv_x_[i0] += dv_tot.x; aero_dv_y_[i0] += dv_tot.y; aero_dv_z_[i0] += dv_tot.z;
                aero_dv_x_[i1] += dv_tot.x; aero_dv_y_[i1] += dv_tot.y; aero_dv_z_[i1] += dv_tot.z;
                aero_dv_x_[i2] += dv_tot.x; aero_dv_y_[i2] += dv_tot.y; aero_dv_z_[i2] += dv_tot.z;
            }
        }

        const float inv_dt = 1.0f / dt_s;
        for (int32_t i = 0; i < n; ++i) {
            particles_.prev_pos_x[i] = particles_.pos_x[i];
            particles_.prev_pos_y[i] = particles_.pos_y[i];
            particles_.prev_pos_z[i] = particles_.pos_z[i];

            if (particles_.inv_mass[i] <= 0.0f) {
                const float tx = particles_.ref_start_x[i] + (particles_.ref_end_x[i] - particles_.ref_start_x[i]) * frac;
                const float ty = particles_.ref_start_y[i] + (particles_.ref_end_y[i] - particles_.ref_start_y[i]) * frac;
                const float tz = particles_.ref_start_z[i] + (particles_.ref_end_z[i] - particles_.ref_start_z[i]) * frac;
                particles_.vel_x[i] = (tx - particles_.pos_x[i]) * inv_dt;
                particles_.vel_y[i] = (ty - particles_.pos_y[i]) * inv_dt;
                particles_.vel_z[i] = (tz - particles_.pos_z[i]) * inv_dt;
                particles_.pos_x[i] = tx;
                particles_.pos_y[i] = ty;
                particles_.pos_z[i] = tz;
                continue;
            }

            Vec3 acc = g_acc;
            if (has_wind) {
                acc += eval_wind_at({particles_.pos_x[i], particles_.pos_y[i], particles_.pos_z[i]});
            }
            const float inv_deg = vert_inv_tri_deg_[i];
            const float vx = (particles_.vel_x[i] + acc.x * dt_s + aero_dv_x_[i] * inv_deg) * damp_factor;
            const float vy = (particles_.vel_y[i] + acc.y * dt_s + aero_dv_y_[i] * inv_deg) * damp_factor;
            const float vz = (particles_.vel_z[i] + acc.z * dt_s + aero_dv_z_[i] * inv_deg) * damp_factor;
            particles_.vel_x[i] = vx;
            particles_.vel_y[i] = vy;
            particles_.vel_z[i] = vz;
            particles_.pos_x[i] += vx * dt_s;
            particles_.pos_y[i] += vy * dt_s;
            particles_.pos_z[i] += vz * dt_s;
        }
        const auto ti1 = clock::now();
        stats_.integrate_us += std::chrono::duration<double, std::micro>(ti1 - ti0).count();

        // 2. Constraints: bend -> stretch -> self-collision (before final stretch pass) -> tethers -> retention/backstop
        const auto tc0 = clock::now();
        std::fill(contact_touched_.begin(), contact_touched_.end(), uint8_t{0});
        stats_.active_self_contacts = 0;
        for (int32_t iter = 0; iter < iters; ++iter) {
            if (iter == 0) {
                for (auto &b : bend_batches_) {
                    kernels.solve_cloth_bend_batch(
                        particles_, b, dt_s, settings_.global_bend_compliance, bend_damp, max_bend_cap, bend_prev_abs
                    );
                }
            }
            const bool run_sc_here = (iter == iters - 1 && self_col_ramp_ > 1e-4f && !self_pairs_.empty());
            if (run_sc_here) {
                const size_t n_sz = static_cast<size_t>(n);
                if (sc_pre_x_.size() < n_sz) {
                    sc_pre_x_.resize(n_sz); sc_pre_y_.resize(n_sz); sc_pre_z_.resize(n_sz);
                    sc_push_x_.resize(n_sz); sc_push_y_.resize(n_sz); sc_push_z_.resize(n_sz);
                }
                std::copy_n(particles_.pos_x.data(), n_sz, sc_pre_x_.data());
                std::copy_n(particles_.pos_y.data(), n_sz, sc_pre_y_.data());
                std::copy_n(particles_.pos_z.data(), n_sz, sc_pre_z_.data());
                solve_self_collision_pairs(dt_s, max_col_push, self_col_ramp_);
                for (int32_t i = 0; i < n; ++i) {
                    if (contact_touched_[static_cast<size_t>(i)] != 0) {
                        sc_push_x_[i] = particles_.pos_x[i] - sc_pre_x_[i];
                        sc_push_y_[i] = particles_.pos_y[i] - sc_pre_y_[i];
                        sc_push_z_[i] = particles_.pos_z[i] - sc_pre_z_[i];
                    }
                }
            }
            for (auto &b : stretch_batches_) {
                kernels.solve_cloth_stretch_batch(
                    particles_, b, dt_s, settings_.global_stretch_compliance, settings_.global_compress_compliance
                );
            }
            if (!tether_descs_.empty()) solve_tethers(dt_s, in_transition ? max_step_cap : 0.0f);
            if (run_sc_here) {
                // Absorb only the post-stretch surviving self-collision projection into prev_pos:
                // zero shift when stretch cancels push (prevents limit cycles), full absorption on free contacts (prevents rebound).
                for (int32_t i = 0; i < n; ++i) {
                    if (contact_touched_[static_cast<size_t>(i)] == 0 || particles_.inv_mass[i] <= 0.0f) continue;
                    const Vec3 sc_p{sc_push_x_[i], sc_push_y_[i], sc_push_z_[i]};
                    const float sc_p2 = length_sq(sc_p);
                    if (sc_p2 <= 1e-12f) continue;
                    const Vec3 act{
                        particles_.pos_x[i] - sc_pre_x_[i],
                        particles_.pos_y[i] - sc_pre_y_[i],
                        particles_.pos_z[i] - sc_pre_z_[i],
                    };
                    const float t = std::clamp(dot(act, sc_p) / sc_p2, 0.0f, 1.0f);
                    const float k = 0.92f * t;
                    particles_.prev_pos_x[i] += sc_p.x * k;
                    particles_.prev_pos_y[i] += sc_p.y * k;
                    particles_.prev_pos_z[i] += sc_p.z * k;
                }
            }
            if (iter == iters - 1) {
                solve_retention_and_backstop(dt_s, frac, max_step_cap, in_transition);
            }
            if (!grabs_.empty()) solve_grabs(dt_s);
        }
        const auto tc1 = clock::now();
        stats_.constraints_us += std::chrono::duration<double, std::micro>(tc1 - tc0).count();

        // 3. Analytical SDF Collider Contacts LAST so stretch never pulls cloth back inside body colliders
        const auto tk0 = clock::now();
        const float substep_time_back = step_dt * (1.0f - (static_cast<float>(sub + 1) / static_cast<float>(substeps)));
        solve_collider_contacts(substep_time_back, max_col_push);
        const auto tk1 = clock::now();
        stats_.collision_us += std::chrono::duration<double, std::micro>(tk1 - tk0).count();

        // 4. Derive velocities + smooth axial edge damping + substep-independent contact friction + velocity clamp
        for (int32_t i = 0; i < n; ++i) {
            if (particles_.inv_mass[i] <= 0.0f) continue;
            float vx = (particles_.pos_x[i] - particles_.prev_pos_x[i]) * inv_dt;
            float vy = (particles_.pos_y[i] - particles_.prev_pos_y[i]) * inv_dt;
            float vz = (particles_.pos_z[i] - particles_.prev_pos_z[i]) * inv_dt;
            const float v2 = vx * vx + vy * vy + vz * vz;
            if (v2 > max_v2) {
                const float s = max_v / std::sqrt(v2);
                vx *= s; vy *= s; vz *= s;
            }
            particles_.vel_x[i] = vx;
            particles_.vel_y[i] = vy;
            particles_.vel_z[i] = vz;
        }

        // Smooth per-substep axial relative-velocity damping over SIMD-padded colored stretch batches
        const float k_edge_damp = std::clamp(0.18f * dt_s * 60.0f, 0.015f, 0.24f);
        for (const auto &batch : stretch_batches_) {
            kernels.solve_cloth_edge_damping_batch(particles_, batch, k_edge_damp);
        }

        // Momentum-conserving inelastic normal damping on active self-contacts:
        // kills positional projection recoil (rv_dot_d > 0) and approaching slam (rv_dot_d < 0)
        // without shifting prev_pos prior to stretch projection.
        if (self_col_ramp_ > 1e-4f && !self_pairs_.empty()) {
            float *__restrict vx_a = particles_.vel_x.data();
            float *__restrict vy_a = particles_.vel_y.data();
            float *__restrict vz_a = particles_.vel_z.data();
            const float *__restrict px = particles_.pos_x.data();
            const float *__restrict py = particles_.pos_y.data();
            const float *__restrict pz = particles_.pos_z.data();
            const float *__restrict inv_m = particles_.inv_mass.data();
            for (const auto &pr : self_pairs_) {
                const int32_t ia = pr.a;
                const int32_t ib = pr.b;
                const float wa = inv_m[ia];
                const float wb = inv_m[ib];
                const float w_sum = wa + wb;
                if (w_sum <= 1e-12f) continue;
                const float dx = px[ia] - px[ib];
                const float dy = py[ia] - py[ib];
                const float dz = pz[ia] - pz[ib];
                const float d2 = dx * dx + dy * dy + dz * dz;
                const float active_r = pr.eff_r + 0.0015f;
                if (d2 >= active_r * active_r || d2 <= 1e-12f) continue;
                const float rvx = vx_a[ia] - vx_a[ib];
                const float rvy = vy_a[ia] - vy_a[ib];
                const float rvz = vz_a[ia] - vz_a[ib];
                const float rv_dot_d = rvx * dx + rvy * dy + rvz * dz;
                const float damp_k = ((rv_dot_d > 0.0f) ? 0.85f : 0.70f) * self_col_ramp_;
                const float scale = (rv_dot_d / d2) * (damp_k / w_sum);
                if (wa > 0.0f) {
                    const float imp = scale * wa;
                    vx_a[ia] -= dx * imp;
                    vy_a[ia] -= dy * imp;
                    vz_a[ia] -= dz * imp;
                }
                if (wb > 0.0f) {
                    const float imp = scale * wb;
                    vx_a[ib] += dx * imp;
                    vy_a[ib] += dy * imp;
                    vz_a[ib] += dz * imp;
                }
            }
        }

        for (const auto &ci : contacts_) {
            const int32_t i = ci.particle_idx;
            if (i < 0 || i >= n || particles_.inv_mass[i] <= 0.0f) continue;
            const Vec3 v{particles_.vel_x[i], particles_.vel_y[i], particles_.vel_z[i]};
            const Vec3 v_rel = v - ci.collider_vel;
            const float vn = dot(v_rel, ci.normal);
            const Vec3 vt = v_rel - ci.normal * vn;
            const float vt_len = length(vt);
            const float vn_out = std::max(0.0f, vn);
            Vec3 vt_out = vt;
            if (vt_len > 1e-6f && ci.friction > 0.0f) {
                // Substep-independent tangential friction decay
                const float slip_damp = 1.0f / (1.0f + ci.friction * 18.0f * dt_s);
                vt_out = vt * slip_damp;
            }
            const Vec3 v_final = ci.collider_vel + ci.normal * vn_out + vt_out;
            particles_.vel_x[i] = v_final.x;
            particles_.vel_y[i] = v_final.y;
            particles_.vel_z[i] = v_final.z;
        }

        for (const auto &g : grabs_) {
            const int32_t i = g.particle_idx;
            if (i < 0 || i >= n || particles_.inv_mass[i] <= 0.0f || g.damping <= 0.0f) continue;
            const float gd = std::exp(-g.damping * dt_s);
            particles_.vel_x[i] *= gd;
            particles_.vel_y[i] *= gd;
            particles_.vel_z[i] *= gd;
        }

        if (param_transition_timer_ > 0.0f) {
            param_transition_timer_ = std::max(0.0f, param_transition_timer_ - dt_s);
        }
        sim_time_ += dt_s;
        ++stats_.substeps_executed;
    }
}

int32_t XPBDClothSolver::get_particle_positions(float *out_pos_xyz, int32_t max_count) const {
    if (!out_pos_xyz || max_count <= 0) return 0;
    const int32_t n = std::min(particles_.count, max_count);
    for (int32_t i = 0; i < n; ++i) {
        out_pos_xyz[i * 3 + 0] = particles_.pos_x[i];
        out_pos_xyz[i * 3 + 1] = particles_.pos_y[i];
        out_pos_xyz[i * 3 + 2] = particles_.pos_z[i];
    }
    return n;
}

int32_t XPBDClothSolver::deform_render_mesh(
    const float world_to_local_mat4[16],
    float *out_local_pos_xyz,
    int32_t max_verts
) {
    if (!out_local_pos_xyz || max_verts <= 0 || bind_records_.empty() || particles_.count <= 0) {
        return 0;
    }
    if (topology_dirty_) {
        compile_topology();
    }
    const auto td0 = std::chrono::steady_clock::now();

    compute_vertex_frames(
        particles_.pos_x.data(),
        particles_.pos_y.data(),
        particles_.pos_z.data(),
        particles_.cur_nx.data(),
        particles_.cur_ny.data(),
        particles_.cur_nz.data(),
        particles_.cur_qx.data(),
        particles_.cur_qy.data(),
        particles_.cur_qz.data(),
        particles_.cur_qw.data(),
        false
    );

    if (bind_soa_.active_count != static_cast<int32_t>(bind_records_.size())) {
        build_bind_soa();
    }
    const int32_t out_n = std::min<int32_t>(bind_soa_.active_count, max_verts);
    const KernelDispatch &kernels = get_kernel_dispatch(simd_backend_);
    kernels.deform_cloth_render_mesh(particles_, bind_soa_, world_to_local_mat4, out_local_pos_xyz, out_n);

    const auto td1 = std::chrono::steady_clock::now();
    stats_.deform_us = std::chrono::duration<double, std::micro>(td1 - td0).count();
    return out_n;
}

} // namespace xpbd
