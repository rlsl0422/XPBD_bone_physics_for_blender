#pragma once

#include "xpbd_cloth_types.h"

#include <cstdint>
#include <vector>

namespace xpbd {

class XPBDClothSolver {
public:
    XPBDClothSolver() = default;

    void clear();

    void set_settings(const ClothSimSettings &settings);
    const ClothSimSettings &get_settings() const { return settings_; }
    ClothSimSettings &mutable_settings() { return settings_; }
    void set_simd_backend(SimdBackend backend) { simd_backend_ = backend; }
    SimdBackend get_simd_backend() const { return simd_backend_; }

    void set_particles(
        int32_t count,
        const float *pos_xyz,
        const float *inv_mass,
        const float *retention_comp = nullptr,
        const float *backstop_dist = nullptr,
        const float *backstop_inward = nullptr,
        const int32_t *shell_id = nullptr
    );
    void set_triangles(const int32_t *tri_indices_3, int32_t tri_count);
    void set_stretch_constraints(const ClothStretchDesc *descs, int32_t count);
    void set_bend_constraints(const ClothBendDesc *descs, int32_t count);
    void set_tether_constraints(const ClothTetherDesc *descs, int32_t count);
    void set_bind_records(const ClothBindRecord *records, int32_t count);

    void compile_topology();

    // Live state-preserving parameter update methods (zero topology rebuild, zero pose snap)
    void update_stretch_compliances(const float *stretch_comps, const float *compress_comps, int32_t count);
    void update_bend_compliances(const float *comps, int32_t count);
    void update_tether_params(const float *max_dists, const float *comps, int32_t count);
    void update_particle_limits(
        const float *retention_comp,
        const float *backstop_dist,
        const float *backstop_inward,
        int32_t count
    );
    void set_particle_positions_preserve(const float *pos_xyz, int32_t count, float vel_damp = 0.25f);
    void notify_param_change(float transition_sec = 0.16f);

    void set_reference_targets_bulk(const float *pos_xyz, const float *normal_xyz, int32_t count);
    void snap_to_targets();
    void translate_dynamic(const Vec3 &delta);

    void set_colliders(const std::vector<ColliderData> &colliders);
    void set_colliders_raw(const ColliderData *colliders, int32_t count);

    void set_grab_multi(const std::vector<ClothGrabItem> &items);
    void update_grab_targets_multi(const Vec3 *targets, int32_t count);
    void clear_grab();
    bool is_grab_active() const { return !grabs_.empty(); }

    void step(float delta_time);
    void step_coupled_slice(
        float slice_dt,
        float t_start,
        float t_end,
        int32_t substep_override = 0,
        bool reset_stats = true
    );

    int32_t get_particle_count() const { return particles_.count; }
    int32_t get_particle_positions(float *out_pos_xyz, int32_t max_count) const;
    int32_t deform_render_mesh(const float world_to_local_mat4[16], float *out_local_pos_xyz, int32_t max_verts);

    const ClothSimStats &get_stats() const { return stats_; }
    const ClothParticleSoA &get_particles() const { return particles_; }
    const std::vector<ClothContactInfo> &get_last_contacts() const { return contacts_; }

    Vec3 get_particle_pos(int32_t idx) const {
        return {particles_.pos_x[idx], particles_.pos_y[idx], particles_.pos_z[idx]};
    }

private:
    void step_once(float step_dt, float t_start, float t_end, int32_t substep_override = 0);
    void ensure_rest_collider_sd();
    void build_bind_soa();
    void capture_rest_collider_sd(int32_t ci);
    void advance_param_ramps(float dt);
    void snap_param_ramps_to_targets();
    void solve_tethers(float dt_s, float max_step_cap);
    void solve_retention_and_backstop(float dt_s, float frac, float max_step_cap, bool in_transition);
    void solve_grabs(float dt_s);
    void solve_collider_contacts(float time_back = 0.0f, float max_push_cap = 0.025f);
    void build_self_collision_pairs();
    void solve_self_collision_pairs(float dt_s, float max_push_cap, float ramp_weight);
    void compute_vertex_frames(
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
    );
    bool is_self_excluded(int32_t a, int32_t b) const;

    ClothSimSettings settings_{};
    ClothSimStats stats_{};

    ClothParticleSoA particles_{};
    std::vector<int32_t> tri_indices_;
    int32_t tri_count_ = 0;
    std::vector<int32_t> dyn_tri_indices_;
    std::vector<int32_t> dyn_tri_src_;

    std::vector<ClothStretchDesc> stretch_descs_;
    std::vector<ClothBendDesc> bend_descs_;
    std::vector<ClothTetherDesc> tether_descs_;
    std::vector<float> tether_target_max_dist_;
    std::vector<float> tether_target_comp_;
    std::vector<float> tether_lambdas_;
    std::vector<ClothBindRecord> bind_records_;
    ClothBindSoA bind_soa_{};

    std::vector<ClothStretchBatch> stretch_batches_;
    std::vector<ClothBendBatch> bend_batches_;

    std::vector<ColliderData> colliders_;
    std::vector<ClothGrabItem> grabs_;
    std::vector<ClothContactInfo> contacts_;

    // Self-collision exclusion open-addressed hash table (1-ring and 2-ring mesh neighbors)
    std::vector<uint64_t> excl_table_;
    size_t excl_mask_ = 0;

    // Compact CSR spatial hash & cached broadphase self-collision pairs (zero alloc per substep)
    std::vector<int32_t> hash_count_;
    std::vector<int32_t> hash_offset_;
    std::vector<int32_t> hash_cursor_;
    std::vector<int32_t> hash_sorted_;
    std::vector<int32_t> p_cell_x_, p_cell_y_, p_cell_z_;
    std::vector<ClothSelfPair> self_pairs_;

    // Aerodynamic velocity-delta scratch buffers & per-vertex inverse triangle degree
    std::vector<float> aero_dv_x_, aero_dv_y_, aero_dv_z_;
    std::vector<float> vert_inv_tri_deg_;
    // Self-collision per-particle budget accumulator & post-contact stabilization scratch buffers
    std::vector<float> sc_dx_;
    std::vector<uint8_t> contact_touched_;
    std::vector<float> sc_pre_x_, sc_pre_y_, sc_pre_z_;
    std::vector<float> sc_push_x_, sc_push_y_, sc_push_z_;

    // Smooth live parameter state (eliminates mid-sim shock & timer cliffs)
    Vec3 eff_gravity_{0.0f, 0.0f, -9.8f};
    Vec3 eff_wind_vec_{0.0f, 0.0f, 0.0f};
    float eff_collision_thickness_ = 0.008f;
    float eff_self_col_radius_ = 0.012f;
    float eff_damping_ = 2.5f;
    float eff_aero_drag_ = 1.8f;
    float eff_aero_lift_ = 0.45f;
    float self_col_ramp_ = 1.0f;
    bool eff_scalars_init_ = false;
    bool has_pending_ramps_ = false;

    SimdBackend simd_backend_ = SimdBackend::AUTO;
    float sim_time_ = 0.0f;
    float param_transition_timer_ = 0.0f;
    bool topology_dirty_ = false;
    bool rest_col_captured_ = false;
    int32_t rest_col_count_ = 0;
    std::vector<uint64_t> rest_col_fingerprints_;
    std::vector<float> rest_col_sd_;
    std::vector<float> rest_tri_col_sd_;
};

} // namespace xpbd
