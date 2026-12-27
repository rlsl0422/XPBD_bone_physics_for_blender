#pragma once

#include "xpbd_types.h"

#include <cstdint>

namespace xpbd {

struct ClothSimSettings {
    int32_t substeps = 8;
    int32_t solver_iterations = 3;
    float max_delta = 0.05f;
    Vec3 gravity{0.0f, 0.0f, -9.8f};
    Vec3 wind_direction{1.0f, -0.25f, 0.08f};
    float wind_strength = 0.0f;
    float wind_turbulence = 0.5f;
    float wind_frequency = 1.5f;
    float damping = 2.5f;
    float aero_drag = 1.8f;
    float aero_lift = 0.45f;
    float gravity_scale = 1.0f;
    float wind_scale = 1.0f;
    float max_velocity = 14.0f;
    float collision_thickness = 0.008f;
    float friction = 0.35f;
    uint32_t collision_mask = 0xFFFFFFFFu;
    int32_t enable_self_collision = 1;
    float self_collision_radius = 0.012f;
    float self_collision_compliance = 0.0005f;
    float global_stretch_compliance = 0.00002f;
    float global_compress_compliance = 0.001f;
    float global_bend_compliance = 0.002f;
    float shape_retention_scale = 1.0f;
    float backstop_scale = 1.0f;
};

struct ClothSimStats {
    int32_t particle_count = 0;
    int32_t stretch_count = 0;
    int32_t bend_count = 0;
    int32_t tether_count = 0;
    int32_t active_contacts = 0;
    int32_t active_self_contacts = 0;
    int32_t substeps_executed = 0;
    int32_t _pad = 0;
    double step_us = 0.0;
    double integrate_us = 0.0;
    double constraints_us = 0.0;
    double collision_us = 0.0;
    double deform_us = 0.0;
};

struct ClothParticleSoA {
    int32_t count = 0;
    int32_t dummy_idx = 0;
    int32_t padded_count = 0;

    AlignedVector<float> pos_x, pos_y, pos_z;
    AlignedVector<float> prev_pos_x, prev_pos_y, prev_pos_z;
    AlignedVector<float> vel_x, vel_y, vel_z;
    AlignedVector<float> inv_mass;

    AlignedVector<float> ref_start_x, ref_start_y, ref_start_z;
    AlignedVector<float> ref_end_x, ref_end_y, ref_end_z;
    AlignedVector<float> ref_nx, ref_ny, ref_nz;

    AlignedVector<float> retention_compliance;
    AlignedVector<float> target_retention_compliance;
    AlignedVector<float> retention_lambda;
    AlignedVector<float> backstop_dist;
    AlignedVector<float> target_backstop_dist;
    AlignedVector<float> backstop_inward_limit;
    AlignedVector<float> target_backstop_inward_limit;
    AlignedVector<int32_t> shell_id;

    // Rest-pose local frames for smooth local-frame barycentric render skinning
    AlignedVector<float> rest_pos_x, rest_pos_y, rest_pos_z;
    AlignedVector<float> rest_nx, rest_ny, rest_nz;
    AlignedVector<float> rest_tx, rest_ty, rest_tz;
    AlignedVector<int32_t> ref_edge_nbr;

    AlignedVector<float> cur_nx, cur_ny, cur_nz;
    AlignedVector<float> cur_qx, cur_qy, cur_qz, cur_qw;

    void allocate(int32_t n) {
        count = n;
        dummy_idx = n;
        padded_count = (n > 0) ? (((n + 1 + kSimdLaneWidth - 1) / kSimdLaneWidth) * kSimdLaneWidth) : 0;
        const size_t alloc_n = static_cast<size_t>(padded_count);
        auto init_f = [&](AlignedVector<float> &v, float val) {
            v.assign(alloc_n, val);
        };
        auto init_i = [&](AlignedVector<int32_t> &v, int32_t val) {
            v.assign(alloc_n, val);
        };
        init_f(pos_x, 0.0f);
        init_f(pos_y, 0.0f);
        init_f(pos_z, 0.0f);
        init_f(prev_pos_x, 0.0f);
        init_f(prev_pos_y, 0.0f);
        init_f(prev_pos_z, 0.0f);
        init_f(vel_x, 0.0f);
        init_f(vel_y, 0.0f);
        init_f(vel_z, 0.0f);
        init_f(inv_mass, 0.0f);
        for (int32_t i = 0; i < n; ++i) {
            inv_mass[static_cast<size_t>(i)] = 1.0f;
        }

        init_f(ref_start_x, 0.0f);
        init_f(ref_start_y, 0.0f);
        init_f(ref_start_z, 0.0f);
        init_f(ref_end_x, 0.0f);
        init_f(ref_end_y, 0.0f);
        init_f(ref_end_z, 0.0f);
        init_f(ref_nx, 0.0f);
        init_f(ref_ny, 0.0f);
        init_f(ref_nz, 1.0f);

        init_f(retention_compliance, -1.0f);
        init_f(target_retention_compliance, -1.0f);
        init_f(retention_lambda, 0.0f);
        init_f(backstop_dist, -1.0f);
        init_f(target_backstop_dist, -1.0f);
        init_f(backstop_inward_limit, -1.0f);
        init_f(target_backstop_inward_limit, -1.0f);
        init_i(shell_id, 0);

        init_f(rest_pos_x, 0.0f);
        init_f(rest_pos_y, 0.0f);
        init_f(rest_pos_z, 0.0f);
        init_f(rest_nx, 0.0f);
        init_f(rest_ny, 0.0f);
        init_f(rest_nz, 1.0f);
        init_f(rest_tx, 1.0f);
        init_f(rest_ty, 0.0f);
        init_f(rest_tz, 0.0f);
        init_i(ref_edge_nbr, -1);

        init_f(cur_nx, 0.0f);
        init_f(cur_ny, 0.0f);
        init_f(cur_nz, 1.0f);
        init_f(cur_qx, 0.0f);
        init_f(cur_qy, 0.0f);
        init_f(cur_qz, 0.0f);
        init_f(cur_qw, 1.0f);
    }
};

struct ClothStretchDesc {
    int32_t a = 0;
    int32_t b = 0;
    float rest_length = 0.05f;
    float stretch_compliance = 0.0f;   // < 0 means use global_stretch_compliance
    float compress_compliance = -1.0f; // < 0 means compression ignored; >= 0 explicit, or scaled
};

struct ClothBendDesc {
    int32_t p0 = 0;
    int32_t p1 = 0;
    int32_t p2 = 0;
    int32_t p3 = 0;
    float rest_angle = 0.0f;
    float compliance = -1.0f; // < 0 means use global_bend_compliance
};

struct ClothTetherDesc {
    int32_t anchor = 0;
    int32_t particle = 0;
    float max_dist = 0.1f;
    float compliance = 0.0002f;
};

struct ClothBindRecord {
    int32_t v0 = 0;
    int32_t v1 = 0;
    int32_t v2 = 0;
    float bary_u = 1.0f;
    float bary_v = 0.0f;
    float bary_w = 0.0f;
    float rest_offset[3] = {0.0f, 0.0f, 0.0f};
    float blend_weight = 1.0f;
};

struct ClothStretchBatch {
    AlignedVector<int32_t> a, b;
    AlignedVector<int32_t> desc_idx;
    AlignedVector<float> rest_length;
    AlignedVector<float> rest_length_sq;
    AlignedVector<float> stretch_compliance;
    AlignedVector<float> target_stretch_compliance;
    AlignedVector<float> compress_compliance;
    AlignedVector<float> target_compress_compliance;
    AlignedVector<float> lambda;
    int32_t active_count = 0;
    int32_t count = 0; // padded to multiple of kSimdLaneWidth (16)
};

struct ClothBindSoA {
    int32_t active_count = 0;
    int32_t count = 0; // padded to multiple of kSimdLaneWidth (16)
    AlignedVector<int32_t> v0, v1, v2;
    AlignedVector<float> bary_u, bary_v, bary_w;
    AlignedVector<float> off_x, off_y, off_z;

    void clear() {
        active_count = 0;
        count = 0;
        v0.clear(); v1.clear(); v2.clear();
        bary_u.clear(); bary_v.clear(); bary_w.clear();
        off_x.clear(); off_y.clear(); off_z.clear();
    }
};

struct ClothBendBatch {
    AlignedVector<int32_t> p0, p1, p2, p3;
    AlignedVector<int32_t> desc_idx;
    AlignedVector<float> rest_angle;
    AlignedVector<float> cos_rest;
    AlignedVector<float> sin_rest;
    AlignedVector<float> rest_h_min;
    AlignedVector<float> compliance;
    AlignedVector<float> target_compliance;
    AlignedVector<float> lambda;
    int32_t active_count = 0;
    int32_t count = 0; // padded to multiple of kSimdLaneWidth (16)
};

struct ClothSelfPair {
    int32_t a = 0;
    int32_t b = 0;
    float eff_r = 0.01f;
};

struct ClothGrabItem {
    int32_t particle_idx = -1;
    Vec3 world_target{0.0f, 0.0f, 0.0f};
    float compliance = 0.0005f;
    float damping = 8.0f;
    float lambda = 0.0f;
};

struct ClothContactInfo {
    int32_t particle_idx = -1;
    int32_t collider_idx = -1;
    Vec3 normal{0.0f, 0.0f, 1.0f};
    Vec3 collider_vel{0.0f, 0.0f, 0.0f};
    float friction = 0.35f;
    float push_dist = 0.0f;
};

} // namespace xpbd
