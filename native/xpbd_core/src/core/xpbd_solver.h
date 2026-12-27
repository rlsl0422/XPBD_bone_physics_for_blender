#pragma once

#include "xpbd_anim_physics.h"
#include "xpbd_broadphase.h"
#include "xpbd_fbik.h"
#include "xpbd_graph_color.h"
#include "xpbd_kernels.h"
#include "xpbd_types.h"

#include <cstdint>
#include <vector>

namespace xpbd {

struct GrabConstraint {
    bool active = false;
    int32_t body_idx = -1;
    Vec3 local_anchor{0.0f, 0.0f, 0.0f};
    Vec3 world_target{0.0f, 0.0f, 0.0f};
    float compliance = 0.0005f;
    float damping = 12.0f;
    float lambda = 0.0f;
};

class XPBDSolver {
public:
    XPBDSolver() = default;

    void clear();
    void allocate_bodies(int32_t count);
    void set_body(int32_t idx, const RigidBodyDesc &desc);
    void set_body_aero(int32_t idx, float aero_drag, float aero_lift, float wind_phase);
    void set_body_mobility(int32_t body_idx, float weight);
    void set_body_ik_mass_scale(int32_t body_idx, float mass_scale);

    void clear_limb_chains();
    int32_t add_limb_chain(const LimbChainDesc &desc);
    void set_limb_pole_target(int32_t limb_idx, const Vec3 &world_pos, bool active);

    void add_positional_joint(const PositionalJointDesc &desc);
    void add_angular_limit(const AngularLimitDesc &desc);
    int32_t add_pose_drive(const PoseDriveDesc &desc);
    void add_distance_constraint(const DistanceConstraintDesc &desc);
    void add_coupled_joint(const CoupledJointDesc &desc);
    void clear_coupled_joints();
    void set_body_inertia_aniso_floor(int32_t body_idx, float aniso_floor);
    void add_collision_exclusion(int32_t body_a, int32_t body_b);

    void compile_topology(bool exclude_initial_overlaps = false);

    void set_kinematic_target(int32_t body_idx, const Vec3 &pos, const Quat &quat, float frame_dt);
    void snap_body_pose(int32_t body_idx, const Vec3 &pos, const Quat &quat);
    void translate_dynamic_bodies(const Vec3 &delta);
    void transform_dynamic_body(
        int32_t body_idx,
        const Vec3 &pivot_from,
        const Vec3 &pivot_to,
        const Quat &delta_rot,
        float trans_blend,
        float rot_blend
    );
    void damp_dynamic_velocities(float linear_factor, float angular_factor);
    void blend_dynamic_body_toward(
        int32_t body_idx,
        const Vec3 &target_pos,
        const Quat &target_quat,
        float alpha
    );

    void set_pose_drive_target(int32_t drive_idx, const Quat &target_rel_quat);
    void set_pose_drive_compliance(int32_t drive_idx, float compliance);

    void set_colliders(const std::vector<ColliderData> &colliders);
    void set_colliders_raw(const ColliderData *colliders, int32_t count);
    void set_world_contact_planes(const std::vector<WorldContactPlane> &planes);
    void set_world_contact_planes_raw(const WorldContactPlane *planes, int32_t count);
    const std::vector<ColliderData> &get_colliders() const { return colliders_; }

    void apply_impulse(int32_t body_idx, const Vec3 &impulse, const Vec3 &world_offset);
    void apply_explosion(const Vec3 &center, float strength, float radius);

    void set_grab(
        int32_t body_idx,
        const Vec3 &local_anchor,
        const Vec3 &world_target,
        float compliance = 0.0005f,
        float damping = 12.0f
    );
    void set_grab_multi(const std::vector<GrabConstraint> &items);
    void set_grab_multi_raw(const GrabConstraint *items, int32_t count);
    void update_grab_target(const Vec3 &world_target);
    void update_grab_targets_multi(const std::vector<Vec3> &targets);
    void update_grab_targets_multi_raw(const Vec3 *targets, int32_t count);
    void clear_grab();
    bool is_grab_active() const { return !grabs_.empty(); }
    int32_t get_grab_body_idx() const { return grabs_.empty() ? -1 : grabs_[0].body_idx; }
    int32_t get_grab_count() const { return static_cast<int32_t>(grabs_.size()); }
    const GrabConstraint &get_grab() const {
        static const GrabConstraint kEmpty{};
        return grabs_.empty() ? kEmpty : grabs_[0];
    }
    const std::vector<GrabConstraint> &get_grabs() const { return grabs_; }
    Vec3 get_grab_anchor_world() const;
    Vec3 get_grab_anchor_world_at(int32_t grab_idx) const;
    Vec3 get_grab_target_world() const { return grabs_.empty() ? Vec3{0.0f, 0.0f, 0.0f} : grabs_[0].world_target; }

    void set_effectors(const std::vector<EffectorDesc> &effectors);
    void set_effectors_raw(const EffectorDesc *effectors, int32_t count);
    void clear_effectors();
    const std::vector<EffectorDesc> &get_effectors() const { return effectors_; }

    void set_com_target(const ComTargetDesc &com_target);
    void clear_com_target();
    const ComTargetDesc &get_com_target() const { return com_target_; }

    void solve_fbik_quasistatic(const FbikSolveParams &params);
    ComTelemetry compute_com_telemetry(float floor_z = 0.0f) const;
    void solve_autophysics_clip(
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
        ComTelemetry *out_telemetry = nullptr,
        float *out_target_com_xyz = nullptr,
        uint8_t *out_ballistic_mask = nullptr
    );

    void step(float delta_time);
    void step_coupled_slice(
        float slice_dt,
        float t_kin_start,
        float t_kin_end,
        int32_t substep_override = 0,
        bool reset_stats = true
    );

    void set_settings(const SimSettings &settings) { settings_ = settings; }
    const SimSettings &get_settings() const { return settings_; }
    SimSettings &mutable_settings() { return settings_; }

    const SimStats &get_stats() const { return stats_; }
    const RigidBodySoA &get_bodies() const { return bodies_; }
    RigidBodySoA &mutable_bodies() { return bodies_; }
    const std::vector<ContactRecord> &get_last_contacts() const { return last_contacts_; }
    const ColoredBatchResult &get_colored_batches() const { return batches_; }
    const std::vector<PositionalJointDesc> &get_positional_descs() const { return positional_descs_; }
    const std::vector<DistanceConstraintDesc> &get_distance_descs() const { return distance_descs_; }

    Vec3 get_body_pos(int32_t idx) const {
        return {bodies_.pos_x[idx], bodies_.pos_y[idx], bodies_.pos_z[idx]};
    }
    Quat get_body_quat(int32_t idx) const {
        return {bodies_.quat_x[idx], bodies_.quat_y[idx], bodies_.quat_z[idx], bodies_.quat_w[idx]};
    }

private:
    void step_once(float step_dt, float t_kin_start = 0.0f, float t_kin_end = 1.0f, int32_t substep_override = 0);
    void append_world_plane_contacts();
    void solve_grab_position(float dt_s);
    void solve_effectors_position(float dt_s);
    void solve_limb_chains_analytical_guide();
    void solve_coupled_joints_position(float dt_s);
    void solve_com_balance_position(float dt_s, bool enable_auto_balance, float balance_compliance, const float *phys_inv_mass = nullptr);
    void solve_floor_projection(float floor_z);
    void apply_body_impulse_internal(
        int32_t body_idx,
        const Vec3 &p,
        const Vec3 &r_world,
        bool is_pos_level
    );

    SimSettings settings_{};
    SimStats stats_{};

    RigidBodySoA bodies_{};
    std::vector<PositionalJointDesc> positional_descs_;
    std::vector<AngularLimitDesc> angular_descs_;
    std::vector<PoseDriveDesc> pose_drive_descs_;
    std::vector<DistanceConstraintDesc> distance_descs_;
    std::vector<CoupledJointDesc> coupled_joint_descs_;
    std::vector<LimbChainDesc> limb_chains_;
    std::vector<uint64_t> extra_exclusions_;
    std::vector<GrabConstraint> grabs_;
    std::vector<EffectorDesc> effectors_;
    ComTargetDesc com_target_{};
    std::vector<float> com_pin_scale_scratch_;
    std::vector<float> fbik_orig_inv_mass_;
    std::vector<float> fbik_orig_inv_ix_;
    std::vector<float> fbik_orig_inv_iy_;
    std::vector<float> fbik_orig_inv_iz_;

    ColoredBatchResult batches_{};
    Broadphase broadphase_{};

    std::vector<ColliderData> colliders_;
    std::vector<WorldContactPlane> world_planes_;
    std::vector<ContactRecord> contacts_;
    std::vector<ContactRecord> last_contacts_;
    std::vector<float> pre_rel_vn_;
    std::vector<ContactVelCache> vel_cache_scratch_;

    float accumulator_ = 0.0f;
    float sim_time_ = 0.0f;
    bool topology_dirty_ = false;
};

} // namespace xpbd
