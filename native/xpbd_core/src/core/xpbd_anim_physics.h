#pragma once

#include "xpbd_types.h"

#include <cstdint>

namespace xpbd {

struct ComTelemetry {
    float com_pos[3] = {0.0f, 0.0f, 0.0f};
    float com_vel[3] = {0.0f, 0.0f, 0.0f};
    float ground_proj[3] = {0.0f, 0.0f, 0.0f};
    float total_mass = 0.0f;
    float linear_momentum[3] = {0.0f, 0.0f, 0.0f};
    float angular_momentum[3] = {0.0f, 0.0f, 0.0f};
    float support_center[3] = {0.0f, 0.0f, 0.0f};
    float balance_margin = 0.0f;
    int32_t is_balanced = 1;
    int32_t fulcrum_count = 0;
};

struct AutoPhysicsClipParams {
    int32_t frame_count = 0;
    float fps = 24.0f;
    float gravity[3] = {0.0f, 0.0f, -9.8f};
    float floor_z = 0.0f;
    float pose_stiffness = 0.45f;
    float overlap_amount = 0.35f;
    float balance_weight = 0.65f;
    int32_t enable_ballistic_lock = 1;
    int32_t enable_angular_momentum = 1;
    int32_t enable_floor = 1;
    int32_t substeps = 6;
    int32_t solver_iterations = 6;
    float gravity_comp_scale = 0.0f;
};

} // namespace xpbd
