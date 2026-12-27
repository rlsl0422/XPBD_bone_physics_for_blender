#pragma once

#include "xpbd_types.h"

#include <cstdint>
#include <vector>

namespace xpbd {

struct ClothRemeshParams {
    float target_spacing = 0.025f;
    int32_t target_verts = 900;
    float crease_angle_deg = 28.0f;
    float crease_detect_scale = 1.25f;
    int32_t min_chain_edges = 3;
    int32_t remesh_iterations = 6;
};

struct ClothRemeshStats {
    int32_t vert_count = 0;
    int32_t tri_count = 0;
    int32_t edge_count = 0;
    int32_t mountain_crease_count = 0;
    int32_t valley_crease_count = 0;
    int32_t panel_edge_count = 0;
    float target_spacing = 0.0f;
    float edge_min = 0.0f;
    float edge_p10 = 0.0f;
    float edge_median = 0.0f;
    float edge_p90 = 0.0f;
    float edge_max = 0.0f;
    float aspect_ratio_median = 0.0f;
    float max_proj_err = 0.0f;
};

struct ClothRemeshResult {
    std::vector<float> verts_xyz;         // 3 * vert_count
    std::vector<int32_t> tris;            // 3 * tri_count
    std::vector<int32_t> edges;           // 2 * edge_count
    std::vector<int32_t> edge_tags;       // edge_count: 0 = flat panel, +1 = mountain crease, -1 = valley crease
    std::vector<float> edge_fold_angles;  // edge_count: signed fold angle in radians
    ClothRemeshStats stats{};
};

void detect_multiscale_creases(
    const Vec3 *verts,
    int32_t vert_count,
    const int32_t *tris_3,
    int32_t tri_count,
    float scale_radius,
    float crease_angle_deg,
    int32_t min_chain_edges,
    std::vector<int32_t> &out_edges_2,
    std::vector<int32_t> &out_edge_tags,
    std::vector<float> &out_edge_fold_angles
);

ClothRemeshResult remesh_uniform_cloth_surface(
    const float *in_verts_xyz,
    int32_t vert_count,
    const int32_t *in_tris_3,
    int32_t tri_count,
    const ClothRemeshParams &params
);

} // namespace xpbd
