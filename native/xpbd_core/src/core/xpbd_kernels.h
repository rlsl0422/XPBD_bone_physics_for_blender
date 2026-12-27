#pragma once

#include "xpbd_cloth_types.h"
#include "xpbd_types.h"

#include <vector>

namespace xpbd {

struct KernelDispatch {
    SimdBackend backend = SimdBackend::SCALAR;

    void (*integrate_bodies)(
        RigidBodySoA &bodies,
        float dt_s,
        float t_kin_alpha,
        float sim_time,
        const SimSettings &settings
    ) = nullptr;

    void (*solve_positional_batch)(
        RigidBodySoA &bodies,
        PositionalBatchSoA &batch,
        float dt_s
    ) = nullptr;

    void (*solve_angular_limit_batch)(
        RigidBodySoA &bodies,
        AngularBatchSoA &batch,
        float dt_s
    ) = nullptr;

    void (*solve_pose_drive_batch)(
        RigidBodySoA &bodies,
        PoseDriveBatchSoA &batch,
        float dt_s
    ) = nullptr;

    void (*solve_distance_batch)(
        RigidBodySoA &bodies,
        DistanceBatchSoA &batch,
        float dt_s
    ) = nullptr;

    void (*detect_analytical_contacts)(
        const RigidBodySoA &bodies,
        const ColliderData *colliders,
        int32_t collider_count,
        std::vector<ContactRecord> &out_contacts
    ) = nullptr;

    void (*derive_velocities)(
        RigidBodySoA &bodies,
        float dt_s,
        float max_lin_vel,
        float max_ang_vel,
        float sleep_lin_thresh,
        float sleep_ang_thresh
    ) = nullptr;

    void (*solve_joint_damping_batch)(
        RigidBodySoA &bodies,
        const int32_t *body_a,
        const int32_t *body_b,
        const float *damping,
        int32_t count,
        float dt_s
    ) = nullptr;

    void (*prepare_self_collision_cache)(
        const RigidBodySoA &bodies,
        SelfCollisionBodyCache &cache
    ) = nullptr;

    void (*detect_self_narrowphase)(
        const RigidBodySoA &bodies,
        const SelfCollisionBodyCache &cache,
        const int32_t *cap_a,
        const int32_t *cap_b,
        int32_t cap_count,
        const int32_t *box_a,
        const int32_t *box_b,
        const uint8_t *box_flags,
        int32_t box_count,
        std::vector<ContactRecord> &out_contacts,
        float extra_margin
    ) = nullptr;

    void (*compute_pre_rel_vn)(
        const RigidBodySoA &bodies,
        const ContactRecord *contacts,
        size_t contact_count,
        float *out_pre_rel_vn
    ) = nullptr;

    void (*solve_contacts_position)(
        RigidBodySoA &bodies,
        ContactRecord *contacts,
        size_t contact_count,
        const SimSettings &settings,
        float dt_s,
        bool reverse
    ) = nullptr;

    void (*solve_contacts_velocity)(
        RigidBodySoA &bodies,
        const ContactRecord *contacts,
        size_t contact_count,
        const float *pre_rel_vn,
        std::vector<ContactVelCache> &vel_cache_scratch,
        const SimSettings &settings,
        float dt_s
    ) = nullptr;

    void (*solve_cloth_stretch_batch)(
        ClothParticleSoA &particles,
        ClothStretchBatch &batch,
        float dt_s,
        float global_stretch_comp,
        float global_compress_comp
    ) = nullptr;

    void (*solve_cloth_bend_batch)(
        ClothParticleSoA &particles,
        ClothBendBatch &batch,
        float dt_s,
        float global_bend_comp,
        float bend_damp,
        float max_disp_cap,
        float prev_abs_factor
    ) = nullptr;

    void (*solve_cloth_edge_damping_batch)(
        ClothParticleSoA &particles,
        const ClothStretchBatch &batch,
        float k_edge_damp
    ) = nullptr;

    void (*deform_cloth_render_mesh)(
        const ClothParticleSoA &particles,
        const ClothBindSoA &binds,
        const float *world_to_local_mat4,
        float *out_local_pos_xyz,
        int32_t out_n
    ) = nullptr;
};

const KernelDispatch &get_kernel_dispatch(SimdBackend backend);

// Implemented per translation unit with isolated compiler ISA flags.
const KernelDispatch &get_scalar_kernels();
const KernelDispatch &get_sse42_kernels();
const KernelDispatch &get_avx2_kernels();
const KernelDispatch &get_avx512_kernels();

} // namespace xpbd
