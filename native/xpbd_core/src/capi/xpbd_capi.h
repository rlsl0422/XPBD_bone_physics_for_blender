#pragma once

#include <stdint.h>

#if defined(_WIN32)
#if defined(XPBD_CAPI_EXPORTS)
#define XPBD_CAPI_API __declspec(dllexport)
#elif defined(XPBD_CAPI_STATIC)
#define XPBD_CAPI_API
#else
#define XPBD_CAPI_API __declspec(dllimport)
#endif
#else
#if defined(__GNUC__) || defined(__clang__)
#define XPBD_CAPI_API __attribute__((visibility("default")))
#else
#define XPBD_CAPI_API
#endif
#endif

#define XPBD_CAPI_VERSION 8

#ifdef __cplusplus
extern "C" {
#endif

typedef struct XpbdSolverOpaque *XpbdSolverHandle;
typedef struct XpbdClothOpaque *XpbdClothHandle;
typedef struct XpbdClothRemeshOpaque *XpbdClothRemeshHandle;
typedef struct XpbdWorldOpaque *XpbdWorldHandle;

typedef enum XpbdSimdBackend {
    XPBD_SIMD_AUTO = 0,
    XPBD_SIMD_SCALAR = 1,
    XPBD_SIMD_SSE42 = 2,
    XPBD_SIMD_AVX2 = 3,
    XPBD_SIMD_AVX512 = 4,
} XpbdSimdBackend;

typedef enum XpbdStepMode {
    XPBD_STEP_VARIABLE_SUBSTEPS = 0,
    XPBD_STEP_FIXED_ACCUMULATOR = 1,
} XpbdStepMode;

typedef enum XpbdBodyMode {
    XPBD_BODY_KINEMATIC = 0,
    XPBD_BODY_DYNAMIC = 1,
    XPBD_BODY_DRIVEN = 2,
} XpbdBodyMode;

typedef enum XpbdBodyShapeType {
    XPBD_SHAPE_CAPSULE = 0,
    XPBD_SHAPE_SPHERE = 1,
    XPBD_SHAPE_BOX = 2,
    XPBD_SHAPE_ROUNDED_BOX = 3,
} XpbdBodyShapeType;

typedef enum XpbdColliderShapeType {
    XPBD_COL_SPHERE = 0,
    XPBD_COL_CAPSULE = 1,
    XPBD_COL_BOX = 2,
    XPBD_COL_PLANE = 3,
    XPBD_COL_ROUNDED_BOX = 4,
} XpbdColliderShapeType;

typedef enum XpbdJointType {
    XPBD_JOINT_SWING_TWIST = 0,
    XPBD_JOINT_HINGE = 1,
    XPBD_JOINT_LOCKED = 2,
    XPBD_JOINT_FREE = 3,
    XPBD_JOINT_ASYM_SWING_TWIST = 4,
    XPBD_JOINT_HINGE_TWIST = 5,
} XpbdJointType;

typedef struct XpbdCpuInfo {
    int32_t has_sse42;
    int32_t has_osxsave;
    int32_t has_avx2;
    int32_t has_fma;
    int32_t resolved_auto_backend;
} XpbdCpuInfo;

typedef struct XpbdCpuInfoEx {
    int32_t has_sse42;
    int32_t has_osxsave;
    int32_t has_avx2;
    int32_t has_fma;
    int32_t has_avx512f;
    int32_t has_avx512vl;
    int32_t has_avx512dq;
    int32_t has_avx512bw;
    int32_t has_avx512_usable;
    int32_t resolved_auto_backend;
} XpbdCpuInfoEx;

typedef struct XpbdWritebackBoneMeta {
    int32_t body_idx;
    int32_t parent_meta_idx;
    int32_t is_kinematic;
    int32_t full_transform;
    float rest_rel_mat[16];
    float ref_basis_mat[16];
    float local_com_offset[3];
    float _pad;
} XpbdWritebackBoneMeta;

typedef struct XpbdGizmoColliderVisual {
    int32_t shape_type;
    float xf_mat[16];
    float radius;
    float height;
    float box_size[3];
    float corner_radius;
    float rgba[4];
} XpbdGizmoColliderVisual;

typedef struct XpbdSimSettings {
    int32_t backend;
    int32_t step_mode;
    int32_t substeps;
    int32_t solver_iterations;
    float fixed_timestep;
    float max_delta;
    float gravity[3];
    float wind_direction[3];
    float wind_strength;
    float wind_turbulence;
    float wind_frequency;
    float max_linear_velocity;
    float max_angular_velocity;
    float sleep_linear_threshold;
    float sleep_angular_threshold;
    int32_t enable_self_collision;
    float contact_compliance;
} XpbdSimSettings;

typedef struct XpbdSimStats {
    int32_t active_backend;
    int32_t body_count;
    int32_t positional_count;
    int32_t angular_count;
    int32_t drive_count;
    int32_t distance_count;
    int32_t color_count;
    int32_t active_contacts;
    int32_t substeps_executed;
    int32_t _reserved_pad;
    double step_us;
    double integrate_us;
    double constraints_us;
    double collision_us;
    double velocity_us;
} XpbdSimStats;

/* All quaternions use [x, y, z, w] scalar-last convention (convert Blender's (w, x, y, z) on bridge). */
typedef struct XpbdRigidBodyDesc {
    float pos[3];
    float quat[4];
    float vel[3];
    float omega[3];
    int32_t mode;
    int32_t shape_type;
    float mass;
    float radius;
    float half_length;
    float shape_axis[3];
    float box_half_extents[3];
    float corner_radius;
    float shape_local_quat[4];
    float linear_drag;
    float angular_drag;
    float gravity_scale;
    float wind_scale;
    float friction;
    float restitution;
    uint32_t collision_layer;
    uint32_t collision_mask;
    int32_t self_collision;
} XpbdRigidBodyDesc;

typedef struct XpbdPositionalJointDesc {
    int32_t body_a;
    int32_t body_b;
    float local_anchor_a[3];
    float local_anchor_b[3];
    float compliance;
    float damping;
} XpbdPositionalJointDesc;

typedef struct XpbdAngularLimitDesc {
    int32_t body_a;
    int32_t body_b;
    int32_t joint_type;
    float local_frame_a[4];
    float local_frame_b[4];
    float swing_x;
    float swing_z;
    float twist_min;
    float twist_max;
    float hinge_min;
    float hinge_max;
    float compliance;
    float align_compliance;
    int32_t enable_swing;
    int32_t enable_twist;
} XpbdAngularLimitDesc;

typedef struct XpbdPoseDriveDesc {
    int32_t body_a;
    int32_t body_b;
    float target_rel_quat[4];
    float compliance;
    float damping;
} XpbdPoseDriveDesc;

typedef struct XpbdDistanceConstraintDesc {
    int32_t body_a;
    int32_t body_b;
    float local_anchor_a[3];
    float local_anchor_b[3];
    float rest_length;
    float stretch_compliance;
    float compress_compliance;
} XpbdDistanceConstraintDesc;

typedef struct XpbdColliderData {
    int32_t shape_type;
    float pos[3];
    float quat[4];
    float vel[3];
    float radius;
    float half_height;
    float half_extents[3];
    float corner_radius;
    uint32_t collision_layer;
    float friction;
    float restitution;
    int32_t inverted;
    int32_t enabled;
} XpbdColliderData;

typedef struct XpbdWorldContactPlane {
    int32_t body_idx;
    float point[3];
    float normal[3];
    float friction;
    float restitution;
} XpbdWorldContactPlane;

typedef struct XpbdContactRecord {
    int32_t body_a;
    int32_t body_b;
    float local_r_a[3];
    float local_r_b[3];
    float world_point_b[3];
    float normal[3];
    float collider_vel[3];
    float penetration;
    float lambda_n;
    float friction;
    float restitution;
} XpbdContactRecord;

/* Version & CPU capability queries */
XPBD_CAPI_API int32_t xpbd_capi_version(void);
XPBD_CAPI_API void xpbd_detect_cpu(XpbdCpuInfo *out_info);
XPBD_CAPI_API void xpbd_detect_cpu_ex(XpbdCpuInfoEx *out_info);
XPBD_CAPI_API const char *xpbd_backend_name(int32_t backend);

/* Default descriptor initializers matching xpbd::SimSettings / RigidBodyDesc / etc. */
XPBD_CAPI_API void xpbd_default_settings(XpbdSimSettings *out_settings);
XPBD_CAPI_API void xpbd_default_body_desc(XpbdRigidBodyDesc *out_desc);
XPBD_CAPI_API void xpbd_default_angular_limit_desc(XpbdAngularLimitDesc *out_desc);
XPBD_CAPI_API void xpbd_default_collider_data(XpbdColliderData *out_col);

/* Solver lifecycle & settings */
XPBD_CAPI_API XpbdSolverHandle xpbd_solver_create(void);
XPBD_CAPI_API void xpbd_solver_destroy(XpbdSolverHandle handle);
XPBD_CAPI_API void xpbd_solver_clear(XpbdSolverHandle handle);
XPBD_CAPI_API void xpbd_solver_set_settings(XpbdSolverHandle handle, const XpbdSimSettings *settings);
XPBD_CAPI_API void xpbd_solver_get_settings(XpbdSolverHandle handle, XpbdSimSettings *out_settings);

/* Topology construction */
XPBD_CAPI_API void xpbd_solver_allocate_bodies(XpbdSolverHandle handle, int32_t count);
XPBD_CAPI_API void xpbd_solver_set_body(XpbdSolverHandle handle, int32_t idx, const XpbdRigidBodyDesc *desc);
XPBD_CAPI_API void xpbd_solver_set_body_aero(
    XpbdSolverHandle handle,
    int32_t body_idx,
    float aero_drag,
    float aero_lift,
    float wind_phase
);
XPBD_CAPI_API void xpbd_solver_set_bodies_aero_bulk(
    XpbdSolverHandle handle,
    int32_t count,
    const int32_t *body_indices,
    const float *aero_drag,
    const float *aero_lift,
    const float *wind_phase
);
XPBD_CAPI_API void xpbd_solver_add_positional_joint(XpbdSolverHandle handle, const XpbdPositionalJointDesc *desc);
XPBD_CAPI_API void xpbd_solver_add_angular_limit(XpbdSolverHandle handle, const XpbdAngularLimitDesc *desc);
XPBD_CAPI_API int32_t xpbd_solver_add_pose_drive(XpbdSolverHandle handle, const XpbdPoseDriveDesc *desc);
XPBD_CAPI_API void xpbd_solver_add_distance_constraint(XpbdSolverHandle handle, const XpbdDistanceConstraintDesc *desc);
XPBD_CAPI_API void xpbd_solver_add_collision_exclusion(XpbdSolverHandle handle, int32_t body_a, int32_t body_b);
XPBD_CAPI_API void xpbd_solver_compile_topology(XpbdSolverHandle handle, int32_t exclude_initial_overlaps);

/* Per-frame kinematic, pose drive, collider inputs (single & bulk) */
XPBD_CAPI_API void xpbd_solver_set_kinematic_target(
    XpbdSolverHandle handle,
    int32_t body_idx,
    const float pos_xyz[3],
    const float quat_xyzw[4],
    float frame_dt
);
XPBD_CAPI_API void xpbd_solver_set_kinematic_targets_bulk(
    XpbdSolverHandle handle,
    int32_t count,
    const int32_t *body_indices,
    const float *pos_xyz,
    const float *quat_xyzw,
    float frame_dt
);
XPBD_CAPI_API void xpbd_solver_snap_body_pose(
    XpbdSolverHandle handle,
    int32_t body_idx,
    const float pos_xyz[3],
    const float quat_xyzw[4]
);
XPBD_CAPI_API void xpbd_solver_translate_dynamic_bodies(XpbdSolverHandle handle, const float delta_xyz[3]);
XPBD_CAPI_API void xpbd_solver_transform_dynamic_body(
    XpbdSolverHandle handle,
    int32_t body_idx,
    const float pivot_from_xyz[3],
    const float pivot_to_xyz[3],
    const float delta_rot_xyzw[4],
    float trans_blend,
    float rot_blend
);
XPBD_CAPI_API void xpbd_solver_damp_dynamic_velocities(
    XpbdSolverHandle handle,
    float linear_factor,
    float angular_factor
);
XPBD_CAPI_API void xpbd_solver_blend_dynamic_body_toward(
    XpbdSolverHandle handle,
    int32_t body_idx,
    const float target_pos_xyz[3],
    const float target_quat_xyzw[4],
    float alpha
);

XPBD_CAPI_API void xpbd_solver_set_pose_drive_target(
    XpbdSolverHandle handle,
    int32_t drive_idx,
    const float target_rel_quat_xyzw[4]
);
XPBD_CAPI_API void xpbd_solver_set_pose_drive_targets_bulk(
    XpbdSolverHandle handle,
    int32_t count,
    const int32_t *drive_indices,
    const float *quat_xyzw
);
XPBD_CAPI_API void xpbd_solver_set_pose_drive_compliance(
    XpbdSolverHandle handle,
    int32_t drive_idx,
    float compliance
);

XPBD_CAPI_API void xpbd_solver_set_colliders(
    XpbdSolverHandle handle,
    const XpbdColliderData *colliders,
    int32_t count
);
XPBD_CAPI_API void xpbd_solver_set_world_contact_planes(
    XpbdSolverHandle handle,
    const XpbdWorldContactPlane *planes,
    int32_t count
);

/* Impulses & interactive viewport mouse grab */
XPBD_CAPI_API void xpbd_solver_apply_impulse(
    XpbdSolverHandle handle,
    int32_t body_idx,
    const float impulse_xyz[3],
    const float world_offset_xyz[3]
);
XPBD_CAPI_API void xpbd_solver_apply_explosion(
    XpbdSolverHandle handle,
    const float center_xyz[3],
    float strength,
    float radius
);

XPBD_CAPI_API void xpbd_solver_set_grab(
    XpbdSolverHandle handle,
    int32_t body_idx,
    const float local_anchor_xyz[3],
    const float world_target_xyz[3],
    float compliance,
    float damping
);
XPBD_CAPI_API void xpbd_solver_set_grab_multi(
    XpbdSolverHandle handle,
    int32_t count,
    const int32_t *body_indices,
    const float *local_anchors_xyz,
    const float *world_targets_xyz,
    const float *compliances,
    const float *dampings
);
XPBD_CAPI_API void xpbd_solver_update_grab_target(
    XpbdSolverHandle handle,
    const float world_target_xyz[3]
);
XPBD_CAPI_API void xpbd_solver_update_grab_targets_multi(
    XpbdSolverHandle handle,
    int32_t count,
    const float *world_targets_xyz
);
XPBD_CAPI_API void xpbd_solver_clear_grab(XpbdSolverHandle handle);
XPBD_CAPI_API int32_t xpbd_solver_is_grab_active(XpbdSolverHandle handle);
XPBD_CAPI_API int32_t xpbd_solver_get_grab_body_idx(XpbdSolverHandle handle);
XPBD_CAPI_API int32_t xpbd_solver_get_grab_count(XpbdSolverHandle handle);
XPBD_CAPI_API void xpbd_solver_get_grab_anchor_world(XpbdSolverHandle handle, float out_xyz[3]);
XPBD_CAPI_API int32_t xpbd_solver_get_grab_anchors_world(
    XpbdSolverHandle handle,
    float *out_xyz,
    int32_t max_count
);

/* Stepping & readback (single & bulk) */
XPBD_CAPI_API void xpbd_solver_step(XpbdSolverHandle handle, float delta_time);
XPBD_CAPI_API void xpbd_solver_get_stats(XpbdSolverHandle handle, XpbdSimStats *out_stats);
XPBD_CAPI_API int32_t xpbd_solver_get_body_count(XpbdSolverHandle handle);
XPBD_CAPI_API int32_t xpbd_solver_get_body_pose(
    XpbdSolverHandle handle,
    int32_t body_idx,
    float out_pos_xyz[3],
    float out_quat_xyzw[4]
);
XPBD_CAPI_API int32_t xpbd_solver_get_body_poses_bulk(
    XpbdSolverHandle handle,
    float *out_pos_xyz,
    float *out_quat_xyzw,
    int32_t max_count
);
XPBD_CAPI_API int32_t xpbd_solver_get_last_contacts(
    XpbdSolverHandle handle,
    XpbdContactRecord *out_contacts,
    int32_t max_count
);

/* Fast v2 bulk Blender write-back & GPU wireframe line generation */
XPBD_CAPI_API int32_t xpbd_solver_compute_bone_writeback_bulk(
    XpbdSolverHandle handle,
    int32_t count,
    const XpbdWritebackBoneMeta *metas,
    const float *external_parent_arm_mats,
    const int32_t *has_external_parent,
    const float arm_inv_mat[16],
    const float arm_inv_quat_xyzw[4],
    float influence,
    const float *override_basis_mats,
    const int32_t *has_override_basis,
    float *out_matrix_basis_16
);

XPBD_CAPI_API int32_t xpbd_solver_build_gizmo_lines(
    XpbdSolverHandle handle,
    int32_t body_count,
    const float *body_rgba_4,
    const XpbdGizmoColliderVisual *colliders,
    int32_t collider_count,
    const int32_t *link_pair_indices,
    int32_t link_count,
    const float link_rgba[4],
    int32_t show_contacts,
    const float contact_rgba[4],
    int32_t show_grab,
    const float grab_target_xyz[3],
    const float grab_rgba[4],
    int32_t max_verts,
    float *out_pos_xyz,
    float *out_rgba_4
);

/* v4 extended gizmo builder supporting per-link local anchors, multi-grab lines, and brush radius */
XPBD_CAPI_API int32_t xpbd_solver_build_gizmo_lines_ex(
    XpbdSolverHandle handle,
    int32_t body_count,
    const float *body_rgba_4,
    const XpbdGizmoColliderVisual *colliders,
    int32_t collider_count,
    const int32_t *link_pair_indices,
    const float *link_local_anchors_ab,
    int32_t link_count,
    const float link_rgba[4],
    int32_t show_contacts,
    const float contact_rgba[4],
    int32_t show_grab,
    const float grab_target_xyz[3],
    const float grab_rgba[4],
    float grab_brush_radius,
    int32_t max_verts,
    float *out_pos_xyz,
    float *out_rgba_4
);

/* ============================================================================
 * v5: Advanced Topology-Adaptive XPBD Cloth Solver C-API
 * ============================================================================ */

typedef struct XpbdClothSimSettings {
    int32_t substeps;
    int32_t solver_iterations;
    float max_delta;
    float gravity[3];
    float wind_direction[3];
    float wind_strength;
    float wind_turbulence;
    float wind_frequency;
    float damping;
    float aero_drag;
    float aero_lift;
    float gravity_scale;
    float wind_scale;
    float max_velocity;
    float collision_thickness;
    float friction;
    uint32_t collision_mask;
    int32_t enable_self_collision;
    float self_collision_radius;
    float self_collision_compliance;
    float global_stretch_compliance;
    float global_compress_compliance;
    float global_bend_compliance;
    float shape_retention_scale;
    float backstop_scale;
} XpbdClothSimSettings;

typedef struct XpbdClothSimStats {
    int32_t particle_count;
    int32_t stretch_count;
    int32_t bend_count;
    int32_t tether_count;
    int32_t active_contacts;
    int32_t active_self_contacts;
    int32_t substeps_executed;
    int32_t _pad;
    double step_us;
    double integrate_us;
    double constraints_us;
    double collision_us;
    double deform_us;
} XpbdClothSimStats;

typedef struct XpbdClothBindRecord {
    int32_t v0;
    int32_t v1;
    int32_t v2;
    float bary_u;
    float bary_v;
    float bary_w;
    float rest_offset[3];
    float blend_weight;
} XpbdClothBindRecord;

XPBD_CAPI_API void xpbd_cloth_default_settings(XpbdClothSimSettings *out_settings);
XPBD_CAPI_API XpbdClothHandle xpbd_cloth_create(void);
XPBD_CAPI_API void xpbd_cloth_destroy(XpbdClothHandle handle);
XPBD_CAPI_API void xpbd_cloth_clear(XpbdClothHandle handle);
XPBD_CAPI_API void xpbd_cloth_set_settings(XpbdClothHandle handle, const XpbdClothSimSettings *settings);
XPBD_CAPI_API void xpbd_cloth_get_stats(XpbdClothHandle handle, XpbdClothSimStats *out_stats);

XPBD_CAPI_API void xpbd_cloth_set_particles(
    XpbdClothHandle handle,
    int32_t count,
    const float *pos_xyz,
    const float *inv_mass,
    const float *retention_comp,
    const float *backstop_dist,
    const float *backstop_inward,
    const int32_t *shell_id
);
XPBD_CAPI_API void xpbd_cloth_set_triangles(
    XpbdClothHandle handle,
    const int32_t *tri_indices_3,
    int32_t tri_count
);
XPBD_CAPI_API void xpbd_cloth_set_stretch_constraints(
    XpbdClothHandle handle,
    const int32_t *pairs_2,
    const float *rest_lens,
    const float *stretch_comps,
    const float *compress_comps,
    int32_t count
);
XPBD_CAPI_API void xpbd_cloth_set_bend_constraints(
    XpbdClothHandle handle,
    const int32_t *quads_4,
    const float *rest_angles,
    const float *comps,
    int32_t count
);
XPBD_CAPI_API void xpbd_cloth_set_tether_constraints(
    XpbdClothHandle handle,
    const int32_t *pairs_2,
    const float *max_dists,
    const float *comps,
    int32_t count
);
XPBD_CAPI_API void xpbd_cloth_set_bind_records(
    XpbdClothHandle handle,
    const XpbdClothBindRecord *records,
    int32_t count
);
XPBD_CAPI_API void xpbd_cloth_compile_topology(XpbdClothHandle handle);

/* v7: State-preserving live parameter updates (zero rebuild, zero pose snap) */
XPBD_CAPI_API void xpbd_cloth_update_stretch_compliances(
    XpbdClothHandle handle,
    const float *stretch_comps,
    const float *compress_comps,
    int32_t count
);
XPBD_CAPI_API void xpbd_cloth_update_bend_compliances(
    XpbdClothHandle handle,
    const float *comps,
    int32_t count
);
XPBD_CAPI_API void xpbd_cloth_update_tether_params(
    XpbdClothHandle handle,
    const float *max_dists,
    const float *comps,
    int32_t count
);
XPBD_CAPI_API void xpbd_cloth_update_particle_limits(
    XpbdClothHandle handle,
    const float *retention_comp,
    const float *backstop_dist,
    const float *backstop_inward,
    int32_t count
);
XPBD_CAPI_API void xpbd_cloth_set_particle_positions_preserve(
    XpbdClothHandle handle,
    const float *pos_xyz,
    int32_t count,
    float vel_damp
);

XPBD_CAPI_API void xpbd_cloth_set_reference_targets_bulk(
    XpbdClothHandle handle,
    const float *pos_xyz,
    const float *normal_xyz,
    int32_t count
);
XPBD_CAPI_API void xpbd_cloth_snap_to_targets(XpbdClothHandle handle);
XPBD_CAPI_API void xpbd_cloth_translate_dynamic(XpbdClothHandle handle, const float delta_xyz[3]);
XPBD_CAPI_API void xpbd_cloth_set_colliders(
    XpbdClothHandle handle,
    const XpbdColliderData *colliders,
    int32_t count
);
XPBD_CAPI_API void xpbd_cloth_set_grab_multi(
    XpbdClothHandle handle,
    int32_t count,
    const int32_t *particle_indices,
    const float *world_targets_xyz,
    const float *compliances,
    const float *dampings
);
XPBD_CAPI_API void xpbd_cloth_update_grab_targets_multi(
    XpbdClothHandle handle,
    int32_t count,
    const float *world_targets_xyz
);
XPBD_CAPI_API void xpbd_cloth_clear_grab(XpbdClothHandle handle);

XPBD_CAPI_API void xpbd_cloth_step(XpbdClothHandle handle, float delta_time);
XPBD_CAPI_API int32_t xpbd_cloth_get_particle_count(XpbdClothHandle handle);
XPBD_CAPI_API int32_t xpbd_cloth_get_particle_positions(
    XpbdClothHandle handle,
    float *out_pos_xyz,
    int32_t max_count
);
XPBD_CAPI_API int32_t xpbd_cloth_deform_render_mesh(
    XpbdClothHandle handle,
    const float world_to_local_mat4[16],
    float *out_local_pos_xyz,
    int32_t max_verts
);

/* --------------------------------------------------------------------------
 * Uniform-Grid Cloth Remesher & Multi-Scale Crease Detector (CAPI v6)
 * -------------------------------------------------------------------------- */
typedef struct XpbdClothRemeshParams {
    float target_spacing;
    int32_t target_verts;
    float crease_angle_deg;
    float crease_detect_scale;
    int32_t min_chain_edges;
    int32_t remesh_iterations;
} XpbdClothRemeshParams;

typedef struct XpbdClothRemeshStats {
    int32_t vert_count;
    int32_t tri_count;
    int32_t edge_count;
    int32_t mountain_crease_count;
    int32_t valley_crease_count;
    int32_t panel_edge_count;
    float target_spacing;
    float edge_min;
    float edge_p10;
    float edge_median;
    float edge_p90;
    float edge_max;
    float aspect_ratio_median;
    float max_proj_err;
} XpbdClothRemeshStats;

XPBD_CAPI_API void xpbd_cloth_remesh_default_params(XpbdClothRemeshParams *out_params);
XPBD_CAPI_API XpbdClothRemeshHandle xpbd_cloth_remesh_build(
    const float *in_verts_xyz,
    int32_t vert_count,
    const int32_t *in_tris_3,
    int32_t tri_count,
    const XpbdClothRemeshParams *params
);
XPBD_CAPI_API void xpbd_cloth_remesh_get_counts(
    XpbdClothRemeshHandle handle,
    int32_t *out_vert_count,
    int32_t *out_tri_count,
    int32_t *out_edge_count
);
XPBD_CAPI_API int32_t xpbd_cloth_remesh_get_mesh(
    XpbdClothRemeshHandle handle,
    float *out_verts_xyz,
    int32_t max_verts,
    int32_t *out_tris_3,
    int32_t max_tris,
    int32_t *out_edges_2,
    int32_t *out_edge_tags,
    float *out_edge_fold_angles,
    int32_t max_edges
);
XPBD_CAPI_API void xpbd_cloth_remesh_get_stats(
    XpbdClothRemeshHandle handle,
    XpbdClothRemeshStats *out_stats
);
XPBD_CAPI_API void xpbd_cloth_remesh_destroy(XpbdClothRemeshHandle handle);

/* ============================================================================
 * v8: Unified FBIK / CoM / AutoPhysics & Global Multi-Domain Solver World C-API
 * ============================================================================ */

typedef enum XpbdEffectorMode {
    XPBD_EFF_FREE = 0,
    XPBD_EFF_PIN_POS = 1,
    XPBD_EFF_PIN_FULL = 2,
    XPBD_EFF_FULCRUM = 3,
} XpbdEffectorMode;

typedef struct XpbdEffectorDesc {
    int32_t body_idx;
    int32_t mode;
    float local_anchor[3];
    float target_pos[3];
    float target_quat[4];
    float pos_compliance;
    float rot_compliance;
    int32_t enable_pole;
    float pole_target[3];
    float pole_local_axis[3];
    float pole_compliance;
} XpbdEffectorDesc;

typedef struct XpbdComTargetDesc {
    int32_t active;
    float target_pos[3];
    int32_t xy_only;
    float compliance;
} XpbdComTargetDesc;

typedef struct XpbdFbikSolveParams {
    int32_t iterations;
    float virtual_dt;
    int32_t enable_floor;
    float floor_z;
    int32_t enable_balance;
    float balance_compliance;
    int32_t enable_colliders;
    int32_t enable_self_collision;
    int32_t enable_pose_drives;
} XpbdFbikSolveParams;

typedef struct XpbdComTelemetry {
    float com_pos[3];
    float com_vel[3];
    float ground_proj[3];
    float total_mass;
    float linear_momentum[3];
    float angular_momentum[3];
    float support_center[3];
    float balance_margin;
    int32_t is_balanced;
    int32_t fulcrum_count;
} XpbdComTelemetry;

typedef struct XpbdAutoPhysicsClipParams {
    int32_t frame_count;
    float fps;
    float gravity[3];
    float floor_z;
    float pose_stiffness;
    float overlap_amount;
    float balance_weight;
    int32_t enable_ballistic_lock;
    int32_t enable_angular_momentum;
    int32_t enable_floor;
    int32_t substeps;
    int32_t solver_iterations;
} XpbdAutoPhysicsClipParams;

typedef enum XpbdGlobalDomainKind {
    XPBD_DOMAIN_BONE_PHYSICS = 0,
    XPBD_DOMAIN_FBIK_BODY = 1,
    XPBD_DOMAIN_CLOTH = 2,
    XPBD_DOMAIN_CUSTOM = 3,
} XpbdGlobalDomainKind;

typedef struct XpbdGlobalWorldCouplingConfig {
    int32_t lockstep_substeps;
    int32_t enable_shared_colliders;
    int32_t enable_global_forces;
    int32_t enable_body_to_cloth;
    int32_t enable_cloth_to_body;
    float cloth_to_body_strength;
    int32_t enable_fbik_to_bone_colliders;
    uint32_t fbik_collider_layer;
} XpbdGlobalWorldCouplingConfig;

typedef struct XpbdGlobalWorldForces {
    float gravity[3];
    float wind_direction[3];
    float wind_strength;
    float wind_turbulence;
    float wind_frequency;
} XpbdGlobalWorldForces;

typedef struct XpbdGlobalRigidAttachDesc {
    int32_t kind;
    int32_t enabled;
    int32_t step_in_world;
    int32_t export_colliders_to_cloth;
    int32_t export_colliders_to_bone;
    uint32_t export_collider_layer;
    int32_t export_dynamic_only;
    float collider_radius_scale;
    int32_t receive_shared_colliders;
    int32_t receive_global_forces;
} XpbdGlobalRigidAttachDesc;

typedef struct XpbdGlobalClothAttachDesc {
    int32_t enabled;
    int32_t step_in_world;
    int32_t receive_shared_colliders;
    int32_t receive_body_colliders;
    int32_t receive_global_forces;
    int32_t feedback_to_bodies;
    float feedback_strength;
} XpbdGlobalClothAttachDesc;

typedef struct XpbdGlobalWorldStats {
    int32_t rigid_domain_count;
    int32_t cloth_domain_count;
    int32_t shared_collider_count;
    int32_t coupled_body_collider_count;
    int32_t lockstep_slices_executed;
    int32_t total_active_contacts;
    double step_us;
    double rigid_us;
    double cloth_us;
    double coupling_us;
} XpbdGlobalWorldStats;

/* v8 FBIK, CoM Telemetry, AutoPhysics & Bulk FK API on XpbdSolverHandle */
XPBD_CAPI_API void xpbd_default_fbik_params(XpbdFbikSolveParams *out_params);
XPBD_CAPI_API void xpbd_default_autophysics_params(XpbdAutoPhysicsClipParams *out_params);
XPBD_CAPI_API void xpbd_solver_set_body_mobility(XpbdSolverHandle handle, int32_t body_idx, float weight);
XPBD_CAPI_API void xpbd_solver_set_body_mobility_bulk(
    XpbdSolverHandle handle,
    int32_t count,
    const int32_t *body_indices,
    const float *weights
);
XPBD_CAPI_API void xpbd_solver_snap_body_poses_bulk(
    XpbdSolverHandle handle,
    int32_t count,
    const float *pos_xyz,
    const float *quat_xyzw
);
XPBD_CAPI_API void xpbd_solver_set_pose_drive_compliances_bulk(
    XpbdSolverHandle handle,
    int32_t count,
    const int32_t *drive_indices,
    const float *compliances
);
XPBD_CAPI_API void xpbd_solver_set_effectors(
    XpbdSolverHandle handle,
    const XpbdEffectorDesc *effectors,
    int32_t count
);
XPBD_CAPI_API void xpbd_solver_clear_effectors(XpbdSolverHandle handle);
XPBD_CAPI_API void xpbd_solver_set_com_target(
    XpbdSolverHandle handle,
    const XpbdComTargetDesc *com_target
);
XPBD_CAPI_API void xpbd_solver_clear_com_target(XpbdSolverHandle handle);
XPBD_CAPI_API void xpbd_solver_solve_fbik(
    XpbdSolverHandle handle,
    const XpbdFbikSolveParams *params
);
XPBD_CAPI_API void xpbd_solver_compute_com_telemetry(
    XpbdSolverHandle handle,
    float floor_z,
    XpbdComTelemetry *out_telemetry
);
XPBD_CAPI_API void xpbd_solver_solve_autophysics_clip(
    XpbdSolverHandle handle,
    const XpbdAutoPhysicsClipParams *params,
    const float *in_pos_xyz,
    const float *in_quat_xyzw,
    const int32_t *fulcrum_body_indices,
    const float *fulcrum_local_anchors_xyz,
    int32_t fulcrum_slot_count,
    const uint8_t *in_fulcrum_flags,
    const float *in_body_overlap_weight,
    float *out_pos_xyz,
    float *out_quat_xyzw,
    XpbdComTelemetry *out_telemetry,
    float *out_target_com_xyz,
    uint8_t *out_ballistic_mask
);
XPBD_CAPI_API int32_t xpbd_eval_fk_chain_bulk(
    int32_t frame_count,
    int32_t bone_count,
    const int32_t *parent_indices,
    const float *rest_rel_mats_16,
    const float *basis_mats_16,
    const float *arm_world_mats_16,
    float *out_world_mats_16
);

/* v8 Global Multi-Domain World API */
XPBD_CAPI_API void xpbd_default_world_coupling_config(XpbdGlobalWorldCouplingConfig *out_cfg);
XPBD_CAPI_API void xpbd_default_world_rigid_attach_desc(XpbdGlobalRigidAttachDesc *out_desc);
XPBD_CAPI_API void xpbd_default_world_cloth_attach_desc(XpbdGlobalClothAttachDesc *out_desc);
XPBD_CAPI_API XpbdWorldHandle xpbd_world_create(void);
XPBD_CAPI_API void xpbd_world_destroy(XpbdWorldHandle world);
XPBD_CAPI_API void xpbd_world_clear(XpbdWorldHandle world);
XPBD_CAPI_API void xpbd_world_set_coupling_config(
    XpbdWorldHandle world,
    const XpbdGlobalWorldCouplingConfig *cfg
);
XPBD_CAPI_API void xpbd_world_get_coupling_config(
    XpbdWorldHandle world,
    XpbdGlobalWorldCouplingConfig *out_cfg
);
XPBD_CAPI_API void xpbd_world_set_global_forces(
    XpbdWorldHandle world,
    const XpbdGlobalWorldForces *forces
);
XPBD_CAPI_API void xpbd_world_set_shared_colliders(
    XpbdWorldHandle world,
    const XpbdColliderData *colliders,
    int32_t count
);
XPBD_CAPI_API int32_t xpbd_world_attach_rigid_solver(
    XpbdWorldHandle world,
    XpbdSolverHandle solver,
    const XpbdGlobalRigidAttachDesc *desc
);
XPBD_CAPI_API int32_t xpbd_world_update_rigid_domain(
    XpbdWorldHandle world,
    int32_t domain_id,
    const XpbdGlobalRigidAttachDesc *desc
);
XPBD_CAPI_API int32_t xpbd_world_detach_rigid_solver(
    XpbdWorldHandle world,
    XpbdSolverHandle solver
);
XPBD_CAPI_API int32_t xpbd_world_attach_cloth_solver(
    XpbdWorldHandle world,
    XpbdClothHandle cloth,
    const XpbdGlobalClothAttachDesc *desc
);
XPBD_CAPI_API int32_t xpbd_world_update_cloth_domain(
    XpbdWorldHandle world,
    int32_t domain_id,
    const XpbdGlobalClothAttachDesc *desc
);
XPBD_CAPI_API int32_t xpbd_world_detach_cloth_solver(
    XpbdWorldHandle world,
    XpbdClothHandle cloth
);
XPBD_CAPI_API void xpbd_world_step(XpbdWorldHandle world, float delta_time);
XPBD_CAPI_API void xpbd_world_get_stats(XpbdWorldHandle world, XpbdGlobalWorldStats *out_stats);

/* v9 ABI-safe biomechanical extensions (4-quadrant asym cone, 2-DOF elbow, controlled stretch, scapula coupling) */
typedef struct XpbdPositionalJointDescEx {
    int32_t body_a;
    int32_t body_b;
    float local_anchor_a[3];
    float local_anchor_b[3];
    float compliance;
    float damping;
    float max_stretch;
    float stretch_compliance;
} XpbdPositionalJointDescEx;

typedef struct XpbdAngularLimitDescEx {
    int32_t body_a;
    int32_t body_b;
    int32_t joint_type;
    float local_frame_a[4];
    float local_frame_b[4];
    float swing_x_pos;
    float swing_x_neg;
    float swing_z_pos;
    float swing_z_neg;
    float twist_min;
    float twist_max;
    float hinge_min;
    float hinge_max;
    float compliance;
    float align_compliance;
    float soft_zone_rad;
    int32_t enable_swing;
    int32_t enable_twist;
} XpbdAngularLimitDescEx;

typedef struct XpbdCoupledJointDesc {
    int32_t driver_a;
    int32_t driver_b;
    int32_t driven_a;
    int32_t driven_b;
    float driver_axis_local[3];
    float driven_axis_local[3];
    float driver_rest_rel[4];
    float driven_rest_rel[4];
    float deadzone_rad;
    float ratio;
    float max_angle_rad;
    float compliance;
} XpbdCoupledJointDesc;

XPBD_CAPI_API void xpbd_solver_add_positional_joint_ex(
    XpbdSolverHandle handle,
    const XpbdPositionalJointDescEx *desc
);
XPBD_CAPI_API void xpbd_solver_add_angular_limit_ex(
    XpbdSolverHandle handle,
    const XpbdAngularLimitDescEx *desc
);
XPBD_CAPI_API void xpbd_solver_add_coupled_joint(
    XpbdSolverHandle handle,
    const XpbdCoupledJointDesc *desc
);
XPBD_CAPI_API void xpbd_solver_clear_coupled_joints(XpbdSolverHandle handle);
XPBD_CAPI_API void xpbd_solver_set_body_inertia_aniso_floor(
    XpbdSolverHandle handle,
    int32_t body_idx,
    float aniso_floor
);

/* v10 ABI-safe dedicated FBIK extensions (IK effective mass scale + analytical 2-bone limb chains) */
typedef struct XpbdLimbChainDesc {
    int32_t parent_body;
    int32_t upper_body;
    int32_t mid_body;
    int32_t end_body;
    float upper_joint_local[3];
    float upper_head_local[3];
    float mid_head_local[3];
    float end_head_local[3];
    float default_pole_local[3];
    float upper_len;
    float mid_len;
    float min_bend_rad;
    float max_bend_rad;
    int32_t is_leg;
    int32_t has_pole_target;
    float pole_target_world[3];
} XpbdLimbChainDesc;

XPBD_CAPI_API void xpbd_solver_set_body_ik_mass_scale(
    XpbdSolverHandle handle,
    int32_t body_idx,
    float mass_scale
);
XPBD_CAPI_API void xpbd_solver_set_body_ik_mass_scale_bulk(
    XpbdSolverHandle handle,
    int32_t count,
    const int32_t *body_indices,
    const float *mass_scales
);
XPBD_CAPI_API void xpbd_solver_clear_limb_chains(XpbdSolverHandle handle);
XPBD_CAPI_API int32_t xpbd_solver_add_limb_chain(
    XpbdSolverHandle handle,
    const XpbdLimbChainDesc *desc
);
XPBD_CAPI_API void xpbd_solver_set_limb_pole_target(
    XpbdSolverHandle handle,
    int32_t limb_idx,
    const float world_pos[3],
    int32_t active
);

#ifdef __cplusplus
}
#endif
