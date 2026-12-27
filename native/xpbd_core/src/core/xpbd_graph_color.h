#pragma once

#include "xpbd_types.h"

#include <vector>

namespace xpbd {

struct ColoredBatchResult {
    std::vector<PositionalBatchSoA> positional_batches;
    std::vector<AngularBatchSoA> angular_batches;
    std::vector<PoseDriveBatchSoA> pose_drive_batches;
    std::vector<BatchSlot> pose_drive_slots;
    std::vector<DistanceBatchSoA> distance_batches;
    int32_t max_colors = 0;
};

void build_colored_batches(
    const RigidBodySoA &bodies,
    const std::vector<PositionalJointDesc> &positional,
    const std::vector<AngularLimitDesc> &angular,
    const std::vector<PoseDriveDesc> &pose_drives,
    const std::vector<DistanceConstraintDesc> &distances,
    ColoredBatchResult &out
);

} // namespace xpbd
