#include "xpbd_broadphase.h"

#include <algorithm>
#include <cmath>

namespace xpbd {

namespace {

constexpr uint64_t kEmptyExclKey = 0xFFFFFFFFFFFFFFFFull;

inline uint64_t hash_pair_u64(uint64_t k) {
    k ^= k >> 30;
    k *= 0xbf58476d1ce4e5b9ull;
    k ^= k >> 27;
    k *= 0x94d049bb133111ebull;
    k ^= k >> 31;
    return k;
}

inline void quat_to_axes_bp(const Quat &q, Vec3 &ax0, Vec3 &ax1, Vec3 &ax2) {
    const float xx = q.x * q.x;
    const float yy = q.y * q.y;
    const float zz = q.z * q.z;
    const float xy = q.x * q.y;
    const float xz = q.x * q.z;
    const float yz = q.y * q.z;
    const float wx = q.w * q.x;
    const float wy = q.w * q.y;
    const float wz = q.w * q.z;
    ax0 = {1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz), 2.0f * (xz - wy)};
    ax1 = {2.0f * (xy - wz), 1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx)};
    ax2 = {2.0f * (xz + wy), 2.0f * (yz - wx), 1.0f - 2.0f * (xx + yy)};
}

inline void compute_swept_aabb(
    const RigidBodySoA &bodies,
    int32_t i,
    float pad,
    BodyAABB &box
) {
    const Vec3 pos{bodies.pos_x[i], bodies.pos_y[i], bodies.pos_z[i]};
    const Vec3 prev_pos{bodies.prev_pos_x[i], bodies.prev_pos_y[i], bodies.prev_pos_z[i]};
    const Vec3 lo{std::min(pos.x, prev_pos.x), std::min(pos.y, prev_pos.y), std::min(pos.z, prev_pos.z)};
    const Vec3 hi{std::max(pos.x, prev_pos.x), std::max(pos.y, prev_pos.y), std::max(pos.z, prev_pos.z)};
    const Quat q{bodies.quat_x[i], bodies.quat_y[i], bodies.quat_z[i], bodies.quat_w[i]};
    const Quat prev_q{bodies.prev_quat_x[i], bodies.prev_quat_y[i], bodies.prev_quat_z[i], bodies.prev_quat_w[i]};
    const float r = bodies.shape_radius[i];
    const int32_t st = bodies.shape_type[i];

    box.body_idx = i;
    box.collision_layer = bodies.collision_layer[i];
    box.collision_mask = bodies.collision_mask[i];
    box.is_dynamic = (bodies.body_mode[i] != static_cast<int32_t>(BodyMode::KINEMATIC)) ? 1u : 0u;
    box.is_box = (st == static_cast<int32_t>(BodyShapeType::SHAPE_BOX) ||
                  st == static_cast<int32_t>(BodyShapeType::SHAPE_ROUNDED_BOX)) ? 1u : 0u;

    if (st == static_cast<int32_t>(BodyShapeType::SHAPE_SPHERE)) {
        const float rp = r + pad;
        box.min_x = lo.x - rp;
        box.max_x = hi.x + rp;
        box.min_y = lo.y - rp;
        box.max_y = hi.y + rp;
        box.min_z = lo.z - rp;
        box.max_z = hi.z + rp;
    } else if (box.is_box) {
        const Quat sq{bodies.shape_qx[i], bodies.shape_qy[i], bodies.shape_qz[i], bodies.shape_qw[i]};
        const Quat q_shape = quat_mul(q, sq);
        Vec3 ax, ay, az;
        quat_to_axes_bp(q_shape, ax, ay, az);
        const float hx = bodies.box_hx[i];
        const float hy = bodies.box_hy[i];
        const float hz = bodies.box_hz[i];
        float ex = std::abs(ax.x) * hx + std::abs(ay.x) * hy + std::abs(az.x) * hz;
        float ey = std::abs(ax.y) * hx + std::abs(ay.y) * hy + std::abs(az.y) * hz;
        float ez = std::abs(ax.z) * hx + std::abs(ay.z) * hy + std::abs(az.z) * hz;
        const float qd = quat_dot(q, prev_q);
        if (qd * qd < 0.999999f) {
            const Quat prev_q_shape = quat_mul(prev_q, sq);
            Vec3 pax, pay, paz;
            quat_to_axes_bp(prev_q_shape, pax, pay, paz);
            ex = std::max(ex, std::abs(pax.x) * hx + std::abs(pay.x) * hy + std::abs(paz.x) * hz);
            ey = std::max(ey, std::abs(pax.y) * hx + std::abs(pay.y) * hy + std::abs(paz.y) * hz);
            ez = std::max(ez, std::abs(pax.z) * hx + std::abs(pay.z) * hy + std::abs(paz.z) * hz);
        }
        ex += pad;
        ey += pad;
        ez += pad;
        box.min_x = lo.x - ex;
        box.max_x = hi.x + ex;
        box.min_y = lo.y - ey;
        box.max_y = hi.y + ey;
        box.min_z = lo.z - ez;
        box.max_z = hi.z + ez;
    } else {
        const Vec3 local_axis{bodies.shape_axis_x[i], bodies.shape_axis_y[i], bodies.shape_axis_z[i]};
        const Vec3 ax = quat_rotate(q, local_axis);
        const float qd = quat_dot(q, prev_q);
        const Vec3 pax = (qd * qd < 0.999999f) ? quat_rotate(prev_q, local_axis) : ax;
        const float hl = bodies.shape_half_length[i];
        const Vec3 ext{
            std::max(std::abs(ax.x), std::abs(pax.x)) * hl + r + pad,
            std::max(std::abs(ax.y), std::abs(pax.y)) * hl + r + pad,
            std::max(std::abs(ax.z), std::abs(pax.z)) * hl + r + pad,
        };
        box.min_x = lo.x - ext.x;
        box.max_x = hi.x + ext.x;
        box.min_y = lo.y - ext.y;
        box.max_y = hi.y + ext.y;
        box.min_z = lo.z - ext.z;
        box.max_z = hi.z + ext.z;
    }
}

inline void insertion_sort_aabbs(std::vector<BodyAABB> &aabbs) {
    const size_t n = aabbs.size();
    for (size_t i = 1; i < n; ++i) {
        const BodyAABB key = aabbs[i];
        size_t j = i;
        while (j > 0 && aabbs[j - 1].sort_min > key.sort_min) {
            aabbs[j] = aabbs[j - 1];
            --j;
        }
        aabbs[j] = key;
    }
}

} // namespace

void Broadphase::set_exclusions(const std::vector<uint64_t> &sorted_pairs) {
    std::vector<uint64_t> uniq = sorted_pairs;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

    excl_table_.clear();
    excl_mask_ = 0;
    if (!uniq.empty()) {
        size_t cap = 16;
        const size_t min_cap = uniq.size() * 2u;
        while (cap < min_cap) {
            cap <<= 1;
        }
        excl_table_.assign(cap, kEmptyExclKey);
        excl_mask_ = cap - 1u;
        for (uint64_t key : uniq) {
            if (key == kEmptyExclKey) {
                continue;
            }
            size_t slot = static_cast<size_t>(hash_pair_u64(key)) & excl_mask_;
            while (excl_table_[slot] != kEmptyExclKey) {
                slot = (slot + 1u) & excl_mask_;
            }
            excl_table_[slot] = key;
        }
    }
    candidates_dirty_ = true;
    cached_active_count_ = -1;
    last_axis_ = -1;
}

void Broadphase::clear() {
    excl_table_.clear();
    excl_mask_ = 0;
    aabbs_.clear();
    last_axis_ = -1;
    cand_cap_a_.clear();
    cand_cap_b_.clear();
    cand_box_a_.clear();
    cand_box_b_.clear();
    cand_box_flags_.clear();
    body_cache_.clear();
    cache_body_indices_.clear();
    cache_pos_x_.clear();
    cache_pos_y_.clear();
    cache_pos_z_.clear();
    cache_qx_.clear();
    cache_qy_.clear();
    cache_qz_.clear();
    cache_qw_.clear();
    cache_trans_lim_sq_.clear();
    cache_qdot_min_sq_.clear();
    cached_active_count_ = -1;
    cached_extra_margin_ = -1.0f;
    candidates_dirty_ = true;
}

bool Broadphase::is_excluded(uint64_t key) const {
    if (excl_mask_ == 0) {
        return false;
    }
    size_t idx = static_cast<size_t>(hash_pair_u64(key)) & excl_mask_;
    while (true) {
        const uint64_t entry = excl_table_[idx];
        if (entry == key) {
            return true;
        }
        if (entry == kEmptyExclKey) {
            return false;
        }
        idx = (idx + 1u) & excl_mask_;
    }
}

bool Broadphase::needs_candidate_rebuild(const RigidBodySoA &bodies) const {
    if (candidates_dirty_ || cached_active_count_ != bodies.active_count) {
        return true;
    }
    const size_t n = cache_body_indices_.size();
    for (size_t k = 0; k < n; ++k) {
        const int32_t b = cache_body_indices_[k];
        const float dx = bodies.pos_x[b] - cache_pos_x_[k];
        const float dy = bodies.pos_y[b] - cache_pos_y_[k];
        const float dz = bodies.pos_z[b] - cache_pos_z_[k];
        if (dx * dx + dy * dy + dz * dz > cache_trans_lim_sq_[k]) {
            return true;
        }
        const float qd =
            bodies.quat_x[b] * cache_qx_[k] +
            bodies.quat_y[b] * cache_qy_[k] +
            bodies.quat_z[b] * cache_qz_[k] +
            bodies.quat_w[b] * cache_qw_[k];
        if (qd * qd < cache_qdot_min_sq_[k]) {
            return true;
        }
    }
    return false;
}

void Broadphase::build_aabbs_and_candidates(
    const RigidBodySoA &bodies,
    float extra_margin,
    float sweep_dt,
    bool use_temporal_sort
) {
    cand_cap_a_.clear();
    cand_cap_b_.clear();
    cand_box_a_.clear();
    cand_box_b_.clear();
    cand_box_flags_.clear();

    if (bodies.active_count < 2) {
        aabbs_.clear();
        cache_body_indices_.clear();
        cached_active_count_ = bodies.active_count;
        candidates_dirty_ = false;
        return;
    }

    const float base_pad = std::max(0.0f, extra_margin);
    const bool track_cache = (sweep_dt > 0.0f);

    double sum_x = 0.0, sum_y = 0.0, sum_z = 0.0;
    double sum_x2 = 0.0, sum_y2 = 0.0, sum_z2 = 0.0;

    // Can update existing sorted aabbs_ in-place if temporal sort is active and same collidable bodies
    const bool reuse_order = use_temporal_sort && !aabbs_.empty() && cached_active_count_ == bodies.active_count;
    if (!reuse_order) {
        aabbs_.clear();
        aabbs_.reserve(static_cast<size_t>(bodies.active_count));
        for (int32_t i = 0; i < bodies.active_count; ++i) {
            if (!bodies.self_collision[i]) {
                continue;
            }
            if (bodies.collision_layer[i] == 0u && bodies.collision_mask[i] == 0u) {
                continue;
            }
            const float px = bodies.pos_x[i];
            const float py = bodies.pos_y[i];
            const float pz = bodies.pos_z[i];
            sum_x += px;
            sum_y += py;
            sum_z += pz;
            sum_x2 += static_cast<double>(px) * px;
            sum_y2 += static_cast<double>(py) * py;
            sum_z2 += static_cast<double>(pz) * pz;

            float pad_i = base_pad;
            if (track_cache) {
                const float lin_spd = std::abs(bodies.vel_x[i]) + std::abs(bodies.vel_y[i]) + std::abs(bodies.vel_z[i]);
                pad_i = base_pad + std::min(0.18f, std::max(0.016f, lin_spd * sweep_dt * 1.45f + 0.012f));
            }
            BodyAABB box{};
            compute_swept_aabb(bodies, i, pad_i, box);
            aabbs_.push_back(box);
        }
    } else {
        for (BodyAABB &box : aabbs_) {
            const int32_t i = box.body_idx;
            const float px = bodies.pos_x[i];
            const float py = bodies.pos_y[i];
            const float pz = bodies.pos_z[i];
            sum_x += px;
            sum_y += py;
            sum_z += pz;
            sum_x2 += static_cast<double>(px) * px;
            sum_y2 += static_cast<double>(py) * py;
            sum_z2 += static_cast<double>(pz) * pz;

            float pad_i = base_pad;
            if (track_cache) {
                const float lin_spd = std::abs(bodies.vel_x[i]) + std::abs(bodies.vel_y[i]) + std::abs(bodies.vel_z[i]);
                pad_i = base_pad + std::min(0.18f, std::max(0.016f, lin_spd * sweep_dt * 1.45f + 0.012f));
            }
            compute_swept_aabb(bodies, i, pad_i, box);
        }
    }

    if (aabbs_.size() < 2) {
        candidates_dirty_ = false;
        cached_active_count_ = bodies.active_count;
        return;
    }

    const double inv_n = 1.0 / static_cast<double>(aabbs_.size());
    const double vx = sum_x2 - sum_x * sum_x * inv_n;
    const double vy = sum_y2 - sum_y * sum_y * inv_n;
    const double vz = sum_z2 - sum_z * sum_z * inv_n;
    int best_axis = 0;
    if (vy > vx && vy >= vz) {
        best_axis = 1;
    } else if (vz > vx && vz > vy) {
        best_axis = 2;
    }

    for (BodyAABB &box : aabbs_) {
        if (best_axis == 0) {
            box.sort_min = box.min_x;
            box.sort_max = box.max_x;
        } else if (best_axis == 1) {
            box.sort_min = box.min_y;
            box.sort_max = box.max_y;
        } else {
            box.sort_min = box.min_z;
            box.sort_max = box.max_z;
        }
    }

    if (reuse_order && best_axis == last_axis_) {
        insertion_sort_aabbs(aabbs_);
    } else {
        std::sort(aabbs_.begin(), aabbs_.end(), [](const BodyAABB &a, const BodyAABB &b) {
            return a.sort_min < b.sort_min;
        });
    }
    last_axis_ = best_axis;

    // Record invalidation state per cached body in SAP order
    if (track_cache) {
        const size_t cn = aabbs_.size();
        cache_body_indices_.resize(cn);
        cache_pos_x_.resize(cn);
        cache_pos_y_.resize(cn);
        cache_pos_z_.resize(cn);
        cache_qx_.resize(cn);
        cache_qy_.resize(cn);
        cache_qz_.resize(cn);
        cache_qw_.resize(cn);
        cache_trans_lim_sq_.resize(cn);
        cache_qdot_min_sq_.resize(cn);

        for (size_t k = 0; k < cn; ++k) {
            const int32_t bi = aabbs_[k].body_idx;
            const float lin_spd = std::abs(bodies.vel_x[bi]) + std::abs(bodies.vel_y[bi]) + std::abs(bodies.vel_z[bi]);
            const float slack = std::min(0.18f, std::max(0.016f, lin_spd * sweep_dt * 1.45f + 0.012f));
            const float trans_lim = 0.45f * slack;
            const float rot_lim = 0.40f * slack;
            const float br = std::max(0.01f, bodies.body_bound_r[bi]);
            const float qdot_drop = (rot_lim * rot_lim) / (4.0f * br * br);

            cache_body_indices_[k] = bi;
            cache_pos_x_[k] = bodies.pos_x[bi];
            cache_pos_y_[k] = bodies.pos_y[bi];
            cache_pos_z_[k] = bodies.pos_z[bi];
            cache_qx_[k] = bodies.quat_x[bi];
            cache_qy_[k] = bodies.quat_y[bi];
            cache_qz_[k] = bodies.quat_z[bi];
            cache_qw_[k] = bodies.quat_w[bi];
            cache_trans_lim_sq_[k] = trans_lim * trans_lim;
            cache_qdot_min_sq_[k] = std::max(0.0f, 1.0f - qdot_drop);
        }
        cached_active_count_ = bodies.active_count;
        cached_extra_margin_ = base_pad;
        candidates_dirty_ = false;
    } else {
        cached_active_count_ = -1;
        cached_extra_margin_ = -1.0f;
        candidates_dirty_ = true;
    }

    const size_t n = aabbs_.size();
    for (size_t i = 0; i < n; ++i) {
        const BodyAABB &ba = aabbs_[i];
        const int32_t a = ba.body_idx;

        for (size_t j = i + 1; j < n; ++j) {
            const BodyAABB &bb = aabbs_[j];
            if (bb.sort_min > ba.sort_max) {
                break;
            }
            if (bb.min_x > ba.max_x || bb.max_x < ba.min_x ||
                bb.min_y > ba.max_y || bb.max_y < ba.min_y ||
                bb.min_z > ba.max_z || bb.max_z < ba.min_z) {
                continue;
            }
            if (!ba.is_dynamic && !bb.is_dynamic) {
                continue;
            }
            const bool layer_ok =
                ((ba.collision_mask & bb.collision_layer) != 0u) &&
                ((bb.collision_mask & ba.collision_layer) != 0u);
            if (!layer_ok) {
                continue;
            }

            const int32_t b = bb.body_idx;
            const uint64_t key = make_pair_key(a, b);
            if (is_excluded(key)) {
                continue;
            }

            if (!ba.is_box && !bb.is_box) {
                cand_cap_a_.push_back(a);
                cand_cap_b_.push_back(b);
            } else {
                cand_box_a_.push_back(a);
                cand_box_b_.push_back(b);
                cand_box_flags_.push_back(static_cast<uint8_t>((ba.is_box ? 1u : 0u) | (bb.is_box ? 2u : 0u)));
            }
        }
    }
}

void Broadphase::detect_self_contacts(
    const RigidBodySoA &bodies,
    std::vector<ContactRecord> &out_contacts,
    float extra_margin
) {
    if (bodies.active_count < 2) {
        return;
    }
    build_aabbs_and_candidates(bodies, extra_margin, 0.0f, false);
    const KernelDispatch &kernels = get_kernel_dispatch(SimdBackend::AUTO);
    if (!cand_cap_a_.empty() || !cand_box_a_.empty()) {
        kernels.prepare_self_collision_cache(bodies, body_cache_);
        kernels.detect_self_narrowphase(
            bodies,
            body_cache_,
            cand_cap_a_.data(),
            cand_cap_b_.data(),
            static_cast<int32_t>(cand_cap_a_.size()),
            cand_box_a_.data(),
            cand_box_b_.data(),
            cand_box_flags_.data(),
            static_cast<int32_t>(cand_box_a_.size()),
            out_contacts,
            extra_margin
        );
    }
    // Ensure immediate call never pollutes swept cache
    candidates_dirty_ = true;
    cached_active_count_ = -1;
    last_axis_ = -1;
}

void Broadphase::detect_self_contacts_substep(
    const RigidBodySoA &bodies,
    std::vector<ContactRecord> &out_contacts,
    const KernelDispatch &kernels,
    int32_t sub_idx,
    int32_t total_substeps,
    float dt_s,
    float extra_margin
) {
    if (bodies.active_count < 2) {
        return;
    }
    if (extra_margin > cached_extra_margin_ + 1e-6f || needs_candidate_rebuild(bodies)) {
        const float rem_dt = std::max(dt_s, static_cast<float>(std::max(1, total_substeps - sub_idx)) * dt_s);
        build_aabbs_and_candidates(bodies, extra_margin, rem_dt, true);
    }
    if (!cand_cap_a_.empty() || !cand_box_a_.empty()) {
        kernels.prepare_self_collision_cache(bodies, body_cache_);
        kernels.detect_self_narrowphase(
            bodies,
            body_cache_,
            cand_cap_a_.data(),
            cand_cap_b_.data(),
            static_cast<int32_t>(cand_cap_a_.size()),
            cand_box_a_.data(),
            cand_box_b_.data(),
            cand_box_flags_.data(),
            static_cast<int32_t>(cand_box_a_.size()),
            out_contacts,
            extra_margin
        );
    }
}

} // namespace xpbd
