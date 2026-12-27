#pragma once

#include "xpbd_cloth_solver.h"
#include "xpbd_solver.h"

#include <cstdint>
#include <vector>

namespace xpbd {

enum class GlobalDomainKind : int32_t {
    BONE_PHYSICS = 0,
    FBIK_BODY = 1,
    CLOTH = 2,
    CUSTOM = 3,
};

struct GlobalWorldCouplingConfig {
    int32_t lockstep_substeps = 1;
    int32_t enable_shared_colliders = 1;
    int32_t enable_global_forces = 0;
    int32_t enable_body_to_cloth = 1;
    int32_t enable_cloth_to_body = 0;
    float cloth_to_body_strength = 0.25f;
    int32_t enable_fbik_to_bone_colliders = 1;
    uint32_t fbik_collider_layer = 1u;
};

struct GlobalWorldForces {
    Vec3 gravity{0.0f, 0.0f, -9.8f};
    Vec3 wind_direction{1.0f, 0.0f, 0.0f};
    float wind_strength = 0.0f;
    float wind_turbulence = 0.0f;
    float wind_frequency = 1.5f;
};

struct GlobalRigidAttachDesc {
    GlobalDomainKind kind = GlobalDomainKind::BONE_PHYSICS;
    int32_t enabled = 1;
    int32_t step_in_world = 1;
    int32_t export_colliders_to_cloth = 0;
    int32_t export_colliders_to_bone = 0;
    uint32_t export_collider_layer = 1u;
    int32_t export_dynamic_only = 0;
    float collider_radius_scale = 1.0f;
    int32_t receive_shared_colliders = 1;
    int32_t receive_global_forces = 0;
};

struct GlobalClothAttachDesc {
    int32_t enabled = 1;
    int32_t step_in_world = 1;
    int32_t receive_shared_colliders = 1;
    int32_t receive_body_colliders = 1;
    int32_t receive_global_forces = 0;
    int32_t feedback_to_bodies = 0;
    float feedback_strength = 0.25f;
};

struct GlobalWorldStats {
    int32_t rigid_domain_count = 0;
    int32_t cloth_domain_count = 0;
    int32_t shared_collider_count = 0;
    int32_t coupled_body_collider_count = 0;
    int32_t lockstep_slices_executed = 0;
    int32_t total_active_contacts = 0;
    double step_us = 0.0;
    double rigid_us = 0.0;
    double cloth_us = 0.0;
    double coupling_us = 0.0;
};

class XPBDGlobalWorld {
public:
    XPBDGlobalWorld() = default;

    void clear();

    void set_coupling_config(const GlobalWorldCouplingConfig &cfg);
    const GlobalWorldCouplingConfig &get_coupling_config() const { return coupling_; }

    void set_global_forces(const GlobalWorldForces &forces);
    const GlobalWorldForces &get_global_forces() const { return forces_; }

    void set_shared_colliders(const std::vector<ColliderData> &colliders);
    void set_shared_colliders_raw(const ColliderData *colliders, int32_t count);
    const std::vector<ColliderData> &get_shared_colliders() const { return shared_colliders_; }

    int32_t attach_rigid_solver(XPBDSolver *solver, const GlobalRigidAttachDesc &desc);
    bool update_rigid_domain(int32_t domain_id, const GlobalRigidAttachDesc &desc);
    bool detach_rigid_solver(XPBDSolver *solver);
    bool detach_rigid_domain(int32_t domain_id);

    int32_t attach_cloth_solver(XPBDClothSolver *solver, const GlobalClothAttachDesc &desc);
    bool update_cloth_domain(int32_t domain_id, const GlobalClothAttachDesc &desc);
    bool detach_cloth_solver(XPBDClothSolver *solver);
    bool detach_cloth_domain(int32_t domain_id);

    void step(float delta_time);

    const GlobalWorldStats &get_stats() const { return stats_; }

private:
    struct RigidDomainEntry {
        int32_t domain_id = -1;
        XPBDSolver *solver = nullptr;
        GlobalRigidAttachDesc desc{};
        std::vector<Vec3> prev_export_pos;
        bool has_prev_export = false;
    };

    struct ClothDomainEntry {
        int32_t domain_id = -1;
        XPBDClothSolver *solver = nullptr;
        GlobalClothAttachDesc desc{};
    };

    struct CoupledColliderSource {
        XPBDSolver *solver = nullptr;
        int32_t body_idx = -1;
    };

    void export_rigid_domain_colliders(
        RigidDomainEntry &entry,
        float dt_for_vel,
        uint32_t layer_override,
        std::vector<ColliderData> &out_cols,
        std::vector<CoupledColliderSource> *out_sources
    );
    void apply_cloth_to_body_feedback(
        XPBDClothSolver *cloth,
        int32_t coupled_col_offset,
        float feedback_strength,
        float slice_dt
    );

    GlobalWorldCouplingConfig coupling_{};
    GlobalWorldForces forces_{};
    GlobalWorldStats stats_{};

    std::vector<ColliderData> shared_colliders_;
    std::vector<RigidDomainEntry> rigid_domains_;
    std::vector<ClothDomainEntry> cloth_domains_;
    int32_t next_domain_id_ = 1;

    // Reusable per-step scratch buffers (zero heap allocation in steady state)
    std::vector<ColliderData> fbik_colliders_scratch_;
    std::vector<ColliderData> bone_colliders_scratch_;
    std::vector<ColliderData> cloth_colliders_scratch_;
    std::vector<CoupledColliderSource> cloth_col_sources_scratch_;
};

} // namespace xpbd
