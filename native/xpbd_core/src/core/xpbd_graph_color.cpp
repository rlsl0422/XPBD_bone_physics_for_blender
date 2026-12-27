#include "xpbd_graph_color.h"

#include <algorithm>
#include <cstdint>

namespace xpbd {

namespace {

inline bool is_dynamic_body(const RigidBodySoA &bodies, int32_t idx) {
    if (idx < 0 || idx >= bodies.active_count) {
        return false;
    }
    return bodies.body_mode[idx] != static_cast<int32_t>(BodyMode::KINEMATIC);
}

inline int32_t pad_to_simd(int32_t n) {
    return ((n + kSimdLaneWidth - 1) / kSimdLaneWidth) * kSimdLaneWidth;
}

template <typename DescT>
void greedy_color_constraints(
    const RigidBodySoA &bodies,
    const std::vector<DescT> &descs,
    bool allow_dummy_a,
    std::vector<std::vector<int32_t>> &out_groups,
    std::vector<BatchSlot> *out_slots = nullptr
) {
    out_groups.clear();
    if (out_slots) {
        out_slots->assign(descs.size(), BatchSlot{-1, -1});
    }
    if (descs.empty() || bodies.active_count <= 0) {
        return;
    }

    // Track per-body color usage as dynamic bitsets (uint64_t words)
    const int32_t num_bodies = bodies.padded_count;
    std::vector<std::vector<uint64_t>> body_color_bits(static_cast<size_t>(num_bodies));

    auto is_color_used = [&](int32_t body, int32_t color) -> bool {
        const size_t word = static_cast<size_t>(color) >> 6;
        const uint64_t bit = 1ull << (color & 63);
        const auto &bits = body_color_bits[static_cast<size_t>(body)];
        return word < bits.size() && (bits[word] & bit) != 0ull;
    };

    auto mark_color_used = [&](int32_t body, int32_t color) {
        const size_t word = static_cast<size_t>(color) >> 6;
        const uint64_t bit = 1ull << (color & 63);
        auto &bits = body_color_bits[static_cast<size_t>(body)];
        if (word >= bits.size()) {
            bits.resize(word + 1, 0ull);
        }
        bits[word] |= bit;
    };

    for (size_t i = 0; i < descs.size(); ++i) {
        const int32_t a = descs[i].body_a;
        const int32_t b = descs[i].body_b;

        const bool valid_a = (a >= 0 && a < bodies.active_count) || (allow_dummy_a && a == bodies.dummy_idx);
        const bool valid_b = (b >= 0 && b < bodies.active_count);
        if (!valid_a || !valid_b || a == b) {
            continue;
        }

        const bool dyn_a = is_dynamic_body(bodies, a);
        const bool dyn_b = is_dynamic_body(bodies, b);
        if (!dyn_a && !dyn_b) {
            continue;
        }

        int32_t chosen_color = -1;
        const int32_t num_colors = static_cast<int32_t>(out_groups.size());
        for (int32_t c = 0; c < num_colors; ++c) {
            if ((!dyn_a || !is_color_used(a, c)) && (!dyn_b || !is_color_used(b, c))) {
                chosen_color = c;
                break;
            }
        }
        if (chosen_color < 0) {
            chosen_color = num_colors;
            out_groups.emplace_back();
        }

        const int32_t lane = static_cast<int32_t>(out_groups[chosen_color].size());
        out_groups[chosen_color].push_back(static_cast<int32_t>(i));
        if (out_slots) {
            (*out_slots)[i] = BatchSlot{chosen_color, lane};
        }
        if (dyn_a) {
            mark_color_used(a, chosen_color);
        }
        if (dyn_b) {
            mark_color_used(b, chosen_color);
        }
    }
}

} // namespace

void build_colored_batches(
    const RigidBodySoA &bodies,
    const std::vector<PositionalJointDesc> &positional,
    const std::vector<AngularLimitDesc> &angular,
    const std::vector<PoseDriveDesc> &pose_drives,
    const std::vector<DistanceConstraintDesc> &distances,
    ColoredBatchResult &out
) {
    out.positional_batches.clear();
    out.angular_batches.clear();
    out.pose_drive_batches.clear();
    out.pose_drive_slots.clear();
    out.distance_batches.clear();
    out.max_colors = 0;

    const int32_t dummy = bodies.dummy_idx;
    std::vector<std::vector<int32_t>> groups;

    // 1. Positional joints
    greedy_color_constraints(bodies, positional, false, groups);
    out.max_colors = std::max(out.max_colors, static_cast<int32_t>(groups.size()));
    out.positional_batches.resize(groups.size());
    for (size_t c = 0; c < groups.size(); ++c) {
        const auto &g = groups[c];
        const int32_t n = pad_to_simd(static_cast<int32_t>(g.size()));
        auto &b = out.positional_batches[c];
        b.count = n;
        b.has_damping = false;
        b.has_stretch = false;
        b.body_a.assign(static_cast<size_t>(n), dummy);
        b.body_b.assign(static_cast<size_t>(n), dummy);
        b.r1_x.assign(static_cast<size_t>(n), 0.0f);
        b.r1_y.assign(static_cast<size_t>(n), 0.0f);
        b.r1_z.assign(static_cast<size_t>(n), 0.0f);
        b.r2_x.assign(static_cast<size_t>(n), 0.0f);
        b.r2_y.assign(static_cast<size_t>(n), 0.0f);
        b.r2_z.assign(static_cast<size_t>(n), 0.0f);
        b.compliance.assign(static_cast<size_t>(n), 1e10f);
        b.damping.assign(static_cast<size_t>(n), 0.0f);
        b.max_stretch.assign(static_cast<size_t>(n), 0.0f);
        b.stretch_compliance.assign(static_cast<size_t>(n), 0.0f);
        b.lambda.assign(static_cast<size_t>(n), 0.0f);

        for (size_t lane = 0; lane < g.size(); ++lane) {
            const auto &d = positional[static_cast<size_t>(g[lane])];
            b.body_a[lane] = d.body_a;
            b.body_b[lane] = d.body_b;
            b.r1_x[lane] = d.local_anchor_a.x;
            b.r1_y[lane] = d.local_anchor_a.y;
            b.r1_z[lane] = d.local_anchor_a.z;
            b.r2_x[lane] = d.local_anchor_b.x;
            b.r2_y[lane] = d.local_anchor_b.y;
            b.r2_z[lane] = d.local_anchor_b.z;
            b.compliance[lane] = std::max(0.0f, d.compliance);
            const float dk = std::max(0.0f, d.damping);
            b.damping[lane] = dk;
            if (dk > 1e-6f) {
                b.has_damping = true;
            }
            const float ms = std::max(0.0f, d.max_stretch);
            b.max_stretch[lane] = ms;
            b.stretch_compliance[lane] = std::max(0.0f, d.stretch_compliance);
            if (ms > 1e-6f) {
                b.has_stretch = true;
            }
        }
    }

    // 2. Angular limits
    greedy_color_constraints(bodies, angular, false, groups);
    out.max_colors = std::max(out.max_colors, static_cast<int32_t>(groups.size()));
    out.angular_batches.resize(groups.size());
    for (size_t c = 0; c < groups.size(); ++c) {
        const auto &g = groups[c];
        const int32_t n = pad_to_simd(static_cast<int32_t>(g.size()));
        auto &b = out.angular_batches[c];
        b.count = n;
        b.has_extended = false;
        b.body_a.assign(static_cast<size_t>(n), dummy);
        b.body_b.assign(static_cast<size_t>(n), dummy);
        b.joint_type.assign(static_cast<size_t>(n), static_cast<int32_t>(JointType::JOINT_FREE));
        b.fa_x.assign(static_cast<size_t>(n), 0.0f);
        b.fa_y.assign(static_cast<size_t>(n), 0.0f);
        b.fa_z.assign(static_cast<size_t>(n), 0.0f);
        b.fa_w.assign(static_cast<size_t>(n), 1.0f);
        b.fb_x.assign(static_cast<size_t>(n), 0.0f);
        b.fb_y.assign(static_cast<size_t>(n), 0.0f);
        b.fb_z.assign(static_cast<size_t>(n), 0.0f);
        b.fb_w.assign(static_cast<size_t>(n), 1.0f);
        b.swing_x.assign(static_cast<size_t>(n), kPi);
        b.swing_z.assign(static_cast<size_t>(n), kPi);
        b.swing_x_pos.assign(static_cast<size_t>(n), kPi);
        b.swing_x_neg.assign(static_cast<size_t>(n), kPi);
        b.swing_z_pos.assign(static_cast<size_t>(n), kPi);
        b.swing_z_neg.assign(static_cast<size_t>(n), kPi);
        b.twist_min.assign(static_cast<size_t>(n), -kPi);
        b.twist_max.assign(static_cast<size_t>(n), kPi);
        b.hinge_min.assign(static_cast<size_t>(n), -kPi);
        b.hinge_max.assign(static_cast<size_t>(n), kPi);
        b.compliance.assign(static_cast<size_t>(n), 0.0f);
        b.align_compliance.assign(static_cast<size_t>(n), 0.0f);
        b.soft_zone_rad.assign(static_cast<size_t>(n), 0.0f);
        b.enable_swing.assign(static_cast<size_t>(n), 0);
        b.enable_twist.assign(static_cast<size_t>(n), 0);
        b.lambda_align.assign(static_cast<size_t>(n), 0.0f);
        b.lambda_limit.assign(static_cast<size_t>(n), 0.0f);

        for (size_t lane = 0; lane < g.size(); ++lane) {
            const auto &d = angular[static_cast<size_t>(g[lane])];
            Quat fa = quat_normalize(d.local_frame_a);
            Quat fb = quat_normalize(d.local_frame_b);
            b.body_a[lane] = d.body_a;
            b.body_b[lane] = d.body_b;
            b.joint_type[lane] = static_cast<int32_t>(d.joint_type);
            if (d.joint_type == JointType::JOINT_ASYM_SWING_TWIST ||
                d.joint_type == JointType::JOINT_HINGE_TWIST ||
                (d.joint_type == JointType::JOINT_HINGE && d.soft_zone_rad > 1e-4f)) {
                b.has_extended = true;
            }
            b.fa_x[lane] = fa.x;
            b.fa_y[lane] = fa.y;
            b.fa_z[lane] = fa.z;
            b.fa_w[lane] = fa.w;
            b.fb_x[lane] = fb.x;
            b.fb_y[lane] = fb.y;
            b.fb_z[lane] = fb.z;
            b.fb_w[lane] = fb.w;
            const float sx = std::max(1e-3f, d.swing_x);
            const float sz = std::max(1e-3f, d.swing_z);
            b.swing_x[lane] = sx;
            b.swing_z[lane] = sz;
            b.swing_x_pos[lane] = (d.swing_x_pos >= 0.0f) ? std::max(1e-3f, d.swing_x_pos) : sx;
            b.swing_x_neg[lane] = (d.swing_x_neg >= 0.0f) ? std::max(1e-3f, d.swing_x_neg) : sx;
            b.swing_z_pos[lane] = (d.swing_z_pos >= 0.0f) ? std::max(1e-3f, d.swing_z_pos) : sz;
            b.swing_z_neg[lane] = (d.swing_z_neg >= 0.0f) ? std::max(1e-3f, d.swing_z_neg) : sz;
            b.twist_min[lane] = std::min(d.twist_min, d.twist_max);
            b.twist_max[lane] = std::max(d.twist_min, d.twist_max);
            b.hinge_min[lane] = std::min(d.hinge_min, d.hinge_max);
            b.hinge_max[lane] = std::max(d.hinge_min, d.hinge_max);
            b.compliance[lane] = std::max(0.0f, d.compliance);
            b.align_compliance[lane] = std::max(0.0f, d.align_compliance);
            b.soft_zone_rad[lane] = std::max(0.0f, d.soft_zone_rad);
            b.enable_swing[lane] = d.enable_swing ? 1 : 0;
            b.enable_twist[lane] = d.enable_twist ? 1 : 0;
        }
    }

    // 3. Pose drives (allow body_a == dummy_idx for world target)
    greedy_color_constraints(bodies, pose_drives, true, groups, &out.pose_drive_slots);
    out.max_colors = std::max(out.max_colors, static_cast<int32_t>(groups.size()));
    out.pose_drive_batches.resize(groups.size());
    for (size_t c = 0; c < groups.size(); ++c) {
        const auto &g = groups[c];
        const int32_t n = pad_to_simd(static_cast<int32_t>(g.size()));
        auto &b = out.pose_drive_batches[c];
        b.count = n;
        b.has_damping = false;
        b.body_a.assign(static_cast<size_t>(n), dummy);
        b.body_b.assign(static_cast<size_t>(n), dummy);
        b.tq_x.assign(static_cast<size_t>(n), 0.0f);
        b.tq_y.assign(static_cast<size_t>(n), 0.0f);
        b.tq_z.assign(static_cast<size_t>(n), 0.0f);
        b.tq_w.assign(static_cast<size_t>(n), 1.0f);
        b.compliance.assign(static_cast<size_t>(n), 1e10f);
        b.damping.assign(static_cast<size_t>(n), 0.0f);
        b.lambda.assign(static_cast<size_t>(n), 0.0f);

        for (size_t lane = 0; lane < g.size(); ++lane) {
            const auto &d = pose_drives[static_cast<size_t>(g[lane])];
            Quat tq = quat_normalize(d.target_rel_quat);
            b.body_a[lane] = d.body_a;
            b.body_b[lane] = d.body_b;
            b.tq_x[lane] = tq.x;
            b.tq_y[lane] = tq.y;
            b.tq_z[lane] = tq.z;
            b.tq_w[lane] = tq.w;
            b.compliance[lane] = std::max(0.0f, d.compliance);
            const float dk = std::max(0.0f, d.damping);
            b.damping[lane] = dk;
            if (dk > 1e-6f) {
                b.has_damping = true;
            }
        }
    }

    // 4. Distance constraints (cross-chain neighbor links)
    greedy_color_constraints(bodies, distances, false, groups);
    out.max_colors = std::max(out.max_colors, static_cast<int32_t>(groups.size()));
    out.distance_batches.resize(groups.size());
    for (size_t c = 0; c < groups.size(); ++c) {
        const auto &g = groups[c];
        const int32_t n = pad_to_simd(static_cast<int32_t>(g.size()));
        auto &b = out.distance_batches[c];
        b.count = n;
        b.body_a.assign(static_cast<size_t>(n), dummy);
        b.body_b.assign(static_cast<size_t>(n), dummy);
        b.r1_x.assign(static_cast<size_t>(n), 0.0f);
        b.r1_y.assign(static_cast<size_t>(n), 0.0f);
        b.r1_z.assign(static_cast<size_t>(n), 0.0f);
        b.r2_x.assign(static_cast<size_t>(n), 0.0f);
        b.r2_y.assign(static_cast<size_t>(n), 0.0f);
        b.r2_z.assign(static_cast<size_t>(n), 0.0f);
        b.rest_length.assign(static_cast<size_t>(n), 0.0f);
        b.stretch_compliance.assign(static_cast<size_t>(n), -1.0f);
        b.compress_compliance.assign(static_cast<size_t>(n), -1.0f);
        b.lambda.assign(static_cast<size_t>(n), 0.0f);

        for (size_t lane = 0; lane < g.size(); ++lane) {
            const auto &d = distances[static_cast<size_t>(g[lane])];
            b.body_a[lane] = d.body_a;
            b.body_b[lane] = d.body_b;
            b.r1_x[lane] = d.local_anchor_a.x;
            b.r1_y[lane] = d.local_anchor_a.y;
            b.r1_z[lane] = d.local_anchor_a.z;
            b.r2_x[lane] = d.local_anchor_b.x;
            b.r2_y[lane] = d.local_anchor_b.y;
            b.r2_z[lane] = d.local_anchor_b.z;
            b.rest_length[lane] = std::max(0.0f, d.rest_length);
            b.stretch_compliance[lane] = d.stretch_compliance;
            b.compress_compliance[lane] = d.compress_compliance;
        }
    }
}

} // namespace xpbd
