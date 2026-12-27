#pragma once

#include "xpbd_kernels.h"
#include "xpbd_types.h"

#include <cstdint>
#include <vector>

namespace xpbd {

struct BodyAABB {
    float min_x, max_x;
    float min_y, max_y;
    float min_z, max_z;
    float sort_min = 0.0f;
    float sort_max = 0.0f;
    int32_t body_idx = 0;
    uint32_t collision_layer = 1u;
    uint32_t collision_mask = 1u;
    uint8_t is_dynamic = 1u;
    uint8_t is_box = 0u;
};

class Broadphase {
public:
    void set_exclusions(const std::vector<uint64_t> &sorted_pairs);
    void clear();
    void invalidate_cache() {
        candidates_dirty_ = true;
        cached_active_count_ = -1;
        cached_extra_margin_ = -1.0f;
        last_axis_ = -1;
    }

    // Exact immediate broadphase + narrowphase (used at compile_topology / unit tests).
    void detect_self_contacts(
        const RigidBodySoA &bodies,
        std::vector<ContactRecord> &out_contacts,
        float extra_margin = 0.0f
    );

    // Temporal-coherent SAP + swept candidate pair caching across substeps + ISA-dispatched narrowphase.
    void detect_self_contacts_substep(
        const RigidBodySoA &bodies,
        std::vector<ContactRecord> &out_contacts,
        const KernelDispatch &kernels,
        int32_t sub_idx,
        int32_t total_substeps,
        float dt_s,
        float extra_margin = 0.0f
    );

    static inline uint64_t make_pair_key(int32_t a, int32_t b) {
        int32_t lo = a < b ? a : b;
        int32_t hi = a < b ? b : a;
        return (static_cast<uint64_t>(static_cast<uint32_t>(lo)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(hi));
    }

private:
    bool is_excluded(uint64_t key) const;
    bool needs_candidate_rebuild(const RigidBodySoA &bodies) const;
    void build_aabbs_and_candidates(
        const RigidBodySoA &bodies,
        float extra_margin,
        float sweep_dt,
        bool use_temporal_sort
    );

    // O(1) open-addressed flat exclusion hash table (kEmptyExclKey = empty slot)
    std::vector<uint64_t> excl_table_;
    size_t excl_mask_ = 0;

    std::vector<BodyAABB> aabbs_;
    int last_axis_ = -1;

    // Cached candidate pairs split into Capsule/Sphere (SIMD) and Box (SIMD sphere-cull + cached narrowphase)
    AlignedVector<int32_t> cand_cap_a_;
    AlignedVector<int32_t> cand_cap_b_;
    AlignedVector<int32_t> cand_box_a_;
    AlignedVector<int32_t> cand_box_b_;
    std::vector<uint8_t> cand_box_flags_; // bit0: a_is_box, bit1: b_is_box
    SelfCollisionBodyCache body_cache_{};

    // Displacement/rotation invalidation thresholds for each collidable body
    std::vector<int32_t> cache_body_indices_;
    std::vector<float> cache_pos_x_, cache_pos_y_, cache_pos_z_;
    std::vector<float> cache_qx_, cache_qy_, cache_qz_, cache_qw_;
    std::vector<float> cache_trans_lim_sq_;
    std::vector<float> cache_qdot_min_sq_;
    int32_t cached_active_count_ = -1;
    float cached_extra_margin_ = -1.0f;
    bool candidates_dirty_ = true;
};

} // namespace xpbd
