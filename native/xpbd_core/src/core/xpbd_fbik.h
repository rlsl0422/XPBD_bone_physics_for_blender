#pragma once

#include "xpbd_types.h"

#include <cstdint>
#include <vector>

namespace xpbd {

enum EffectorMode : int32_t {
    EFF_FREE = 0,
    EFF_PIN_POS = 1,
    EFF_PIN_FULL = 2,
    EFF_FULCRUM = 3,
};

struct EffectorDesc {
    int32_t body_idx = -1;
    int32_t mode = EFF_FREE;
    Vec3 local_anchor{0.0f, 0.0f, 0.0f};
    Vec3 target_pos{0.0f, 0.0f, 0.0f};
    Quat target_quat = Quat::identity();
    float pos_compliance = 1e-5f;
    float rot_compliance = 1e-4f;
    int32_t enable_pole = 0;
    Vec3 pole_target{0.0f, 0.0f, 0.0f};
    Vec3 pole_local_axis{0.0f, 0.0f, 1.0f};
    float pole_compliance = 0.005f;
    float lambda_pos = 0.0f;
    float lambda_rot = 0.0f;
    float lambda_pole = 0.0f;
};

struct ComTargetDesc {
    int32_t active = 0;
    Vec3 target_pos{0.0f, 0.0f, 0.0f};
    int32_t xy_only = 1;
    float compliance = 0.0005f;
};

struct FbikSolveParams {
    int32_t iterations = 24;
    float virtual_dt = 1.0f / 60.0f;
    int32_t enable_floor = 1;
    float floor_z = 0.0f;
    int32_t enable_balance = 1;
    float balance_compliance = 0.001f;
    int32_t enable_colliders = 1;
    int32_t enable_self_collision = 0;
    int32_t enable_pose_drives = 1;
};

struct LimbChainDesc {
    int32_t parent_body = -1;      // PELVIS or CLAVICLE/CHEST
    int32_t upper_body = -1;       // THIGH or UPPER_ARM
    int32_t mid_body = -1;         // SHIN or FOREARM
    int32_t end_body = -1;         // FOOT or HAND
    Vec3 upper_joint_local{0.0f, 0.0f, 0.0f};   // parent-local hip/shoulder socket
    Vec3 upper_head_local{0.0f, 0.0f, 0.0f};    // upper-local head (-upper_com)
    Vec3 mid_head_local{0.0f, 0.0f, 0.0f};      // mid-local head (-mid_com)
    Vec3 end_head_local{0.0f, 0.0f, 0.0f};      // end-local head (-end_com)
    Vec3 default_pole_local{0.0f, -1.0f, 0.0f}; // parent-local anatomical bend dir
    float upper_len = 0.3f;
    float mid_len = 0.3f;
    float min_bend_rad = 0.04f;
    float max_bend_rad = 2.45f;
    int32_t is_leg = 0;
    int32_t has_pole_target = 0;
    Vec3 pole_target_world{0.0f, 0.0f, 0.0f};
};

// Support polygon projection helper in XY plane (Z-up)
void compute_support_polygon_xy(
    const RigidBodySoA &bodies,
    const std::vector<EffectorDesc> &effectors,
    const Vec3 &com_pos,
    Vec3 &out_support_center,
    Vec3 &out_clamped_com,
    float &out_balance_margin,
    int32_t &out_fulcrum_count
);

} // namespace xpbd
