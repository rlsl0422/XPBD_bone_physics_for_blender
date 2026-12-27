#include "xpbd_capi.h"

#include "xpbd_cloth_remesh.h"
#include "xpbd_cloth_solver.h"
#include "xpbd_cpu_detect.h"
#include "xpbd_global_world.h"
#include "xpbd_solver.h"

#include <algorithm>
#include <cstring>
#include <new>
#include <vector>

struct XpbdWorldOpaque;

struct XpbdSolverOpaque {
    xpbd::XPBDSolver solver;
    std::vector<float> wb_scratch_arm_mats;
    std::vector<xpbd::ColliderData> col_scratch;
    std::vector<xpbd::WorldContactPlane> plane_scratch;
    std::vector<xpbd::GrabConstraint> grab_scratch;
    std::vector<xpbd::EffectorDesc> eff_scratch;
    std::vector<xpbd::Vec3> vec3_scratch;
    std::vector<XpbdWorldOpaque *> attached_worlds;
};

struct XpbdClothOpaque {
    xpbd::XPBDClothSolver solver;
    std::vector<xpbd::ColliderData> col_scratch;
    std::vector<xpbd::ClothGrabItem> grab_scratch;
    std::vector<xpbd::Vec3> vec3_scratch;
    std::vector<XpbdWorldOpaque *> attached_worlds;
};

struct XpbdClothRemeshOpaque {
    xpbd::ClothRemeshResult result;
};

struct XpbdWorldOpaque {
    xpbd::XPBDGlobalWorld world;
    std::vector<xpbd::ColliderData> col_scratch;
    std::vector<XpbdSolverOpaque *> attached_rigids;
    std::vector<XpbdClothOpaque *> attached_cloths;
};

namespace {

inline xpbd::Vec3 to_vec3(const float v[3]) {
    return v ? xpbd::Vec3{v[0], v[1], v[2]} : xpbd::Vec3{0.0f, 0.0f, 0.0f};
}

inline xpbd::Quat to_quat(const float q[4]) {
    return q ? xpbd::Quat{q[0], q[1], q[2], q[3]} : xpbd::Quat::identity();
}

inline void write_vec3(float out[3], const xpbd::Vec3 &v) {
    if (out) {
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
    }
}

inline void write_quat(float out[4], const xpbd::Quat &q) {
    if (out) {
        out[0] = q.x;
        out[1] = q.y;
        out[2] = q.z;
        out[3] = q.w;
    }
}

inline void settings_to_c(const xpbd::SimSettings &in, XpbdSimSettings *out) {
    if (!out) {
        return;
    }
    out->backend = static_cast<int32_t>(in.backend);
    out->step_mode = static_cast<int32_t>(in.step_mode);
    out->substeps = in.substeps;
    out->solver_iterations = in.solver_iterations;
    out->fixed_timestep = in.fixed_timestep;
    out->max_delta = in.max_delta;
    write_vec3(out->gravity, in.gravity);
    write_vec3(out->wind_direction, in.wind_direction);
    out->wind_strength = in.wind_strength;
    out->wind_turbulence = in.wind_turbulence;
    out->wind_frequency = in.wind_frequency;
    out->max_linear_velocity = in.max_linear_velocity;
    out->max_angular_velocity = in.max_angular_velocity;
    out->sleep_linear_threshold = in.sleep_linear_threshold;
    out->sleep_angular_threshold = in.sleep_angular_threshold;
    out->enable_self_collision = in.enable_self_collision ? 1 : 0;
    out->contact_compliance = in.contact_compliance;
}

inline xpbd::SimSettings settings_from_c(const XpbdSimSettings *in) {
    xpbd::SimSettings s;
    if (!in) {
        return s;
    }
    s.backend = static_cast<xpbd::SimdBackend>(in->backend);
    s.step_mode = static_cast<xpbd::StepMode>(in->step_mode);
    s.substeps = in->substeps;
    s.solver_iterations = in->solver_iterations;
    s.fixed_timestep = in->fixed_timestep;
    s.max_delta = in->max_delta;
    s.gravity = to_vec3(in->gravity);
    s.wind_direction = to_vec3(in->wind_direction);
    s.wind_strength = in->wind_strength;
    s.wind_turbulence = in->wind_turbulence;
    s.wind_frequency = in->wind_frequency;
    s.max_linear_velocity = in->max_linear_velocity;
    s.max_angular_velocity = in->max_angular_velocity;
    s.sleep_linear_threshold = in->sleep_linear_threshold;
    s.sleep_angular_threshold = in->sleep_angular_threshold;
    s.enable_self_collision = (in->enable_self_collision != 0);
    s.contact_compliance = in->contact_compliance;
    return s;
}

inline void mat4_identity(float out[16]) {
    out[0] = 1.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 0.0f;
    out[4] = 0.0f; out[5] = 1.0f; out[6] = 0.0f; out[7] = 0.0f;
    out[8] = 0.0f; out[9] = 0.0f; out[10] = 1.0f; out[11] = 0.0f;
    out[12] = 0.0f; out[13] = 0.0f; out[14] = 0.0f; out[15] = 1.0f;
}

inline void mat4_mul(const float a[16], const float b[16], float out[16]) {
    for (int r = 0; r < 4; ++r) {
        const float a0 = a[r * 4 + 0];
        const float a1 = a[r * 4 + 1];
        const float a2 = a[r * 4 + 2];
        const float a3 = a[r * 4 + 3];
        out[r * 4 + 0] = a0 * b[0] + a1 * b[4] + a2 * b[8] + a3 * b[12];
        out[r * 4 + 1] = a0 * b[1] + a1 * b[5] + a2 * b[9] + a3 * b[13];
        out[r * 4 + 2] = a0 * b[2] + a1 * b[6] + a2 * b[10] + a3 * b[14];
        out[r * 4 + 3] = a0 * b[3] + a1 * b[7] + a2 * b[11] + a3 * b[15];
    }
}

inline xpbd::Vec3 mat4_mul_point(const float m[16], const xpbd::Vec3 &p) {
    return {
        m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
        m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
        m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11],
    };
}

inline bool mat4_invert_affine(const float m[16], float out[16]) {
    const float c00 = m[5] * m[10] - m[6] * m[9];
    const float c01 = m[6] * m[8] - m[4] * m[10];
    const float c02 = m[4] * m[9] - m[5] * m[8];
    const float det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (std::abs(det) < 1e-18f) {
        mat4_identity(out);
        return false;
    }
    const float inv_det = 1.0f / det;
    out[0] = c00 * inv_det;
    out[1] = (m[2] * m[9] - m[1] * m[10]) * inv_det;
    out[2] = (m[1] * m[6] - m[2] * m[5]) * inv_det;
    out[4] = c01 * inv_det;
    out[5] = (m[0] * m[10] - m[2] * m[8]) * inv_det;
    out[6] = (m[2] * m[4] - m[0] * m[6]) * inv_det;
    out[8] = c02 * inv_det;
    out[9] = (m[1] * m[8] - m[0] * m[9]) * inv_det;
    out[10] = (m[0] * m[5] - m[1] * m[4]) * inv_det;

    const float tx = m[3];
    const float ty = m[7];
    const float tz = m[11];
    out[3] = -(out[0] * tx + out[1] * ty + out[2] * tz);
    out[7] = -(out[4] * tx + out[5] * ty + out[6] * tz);
    out[11] = -(out[8] * tx + out[9] * ty + out[10] * tz);
    out[12] = 0.0f;
    out[13] = 0.0f;
    out[14] = 0.0f;
    out[15] = 1.0f;
    return true;
}

inline void mat4_decompose_trs(
    const float m[16],
    xpbd::Vec3 &out_pos,
    xpbd::Quat &out_quat,
    xpbd::Vec3 &out_scale
) {
    out_pos = {m[3], m[7], m[11]};
    xpbd::Vec3 c0{m[0], m[4], m[8]};
    xpbd::Vec3 c1{m[1], m[5], m[9]};
    xpbd::Vec3 c2{m[2], m[6], m[10]};
    float sx = xpbd::length(c0);
    float sy = xpbd::length(c1);
    float sz = xpbd::length(c2);
    const float det = xpbd::dot(xpbd::cross(c0, c1), c2);
    if (det < 0.0f) {
        sx = -sx;
    }
    out_scale = {sx, sy, sz};

    const xpbd::Vec3 r0 = std::abs(sx) > 1e-8f ? (c0 / sx) : xpbd::Vec3{1.0f, 0.0f, 0.0f};
    const xpbd::Vec3 r1 = std::abs(sy) > 1e-8f ? (c1 / sy) : xpbd::Vec3{0.0f, 1.0f, 0.0f};
    const xpbd::Vec3 r2 = std::abs(sz) > 1e-8f ? (c2 / sz) : xpbd::Vec3{0.0f, 0.0f, 1.0f};

    const float m00 = r0.x, m01 = r1.x, m02 = r2.x;
    const float m10 = r0.y, m11 = r1.y, m12 = r2.y;
    const float m20 = r0.z, m21 = r1.z, m22 = r2.z;

    const float trace = m00 + m11 + m22;
    xpbd::Quat q;
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (m21 - m12) / s;
        q.y = (m02 - m20) / s;
        q.z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(std::max(1e-12f, 1.0f + m00 - m11 - m22)) * 2.0f;
        q.w = (m21 - m12) / s;
        q.x = 0.25f * s;
        q.y = (m01 + m10) / s;
        q.z = (m02 + m20) / s;
    } else if (m11 > m22) {
        const float s = std::sqrt(std::max(1e-12f, 1.0f + m11 - m00 - m22)) * 2.0f;
        q.w = (m02 - m20) / s;
        q.x = (m01 + m10) / s;
        q.y = 0.25f * s;
        q.z = (m12 + m21) / s;
    } else {
        const float s = std::sqrt(std::max(1e-12f, 1.0f + m22 - m00 - m11)) * 2.0f;
        q.w = (m10 - m01) / s;
        q.x = (m02 + m20) / s;
        q.y = (m12 + m21) / s;
        q.z = 0.25f * s;
    }
    out_quat = xpbd::quat_normalize(q);
}

inline void mat4_compose_trs(
    const xpbd::Vec3 &pos,
    const xpbd::Quat &q,
    const xpbd::Vec3 &scale,
    float out[16]
) {
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;

    out[0] = (1.0f - 2.0f * (yy + zz)) * scale.x;
    out[1] = 2.0f * (xy - wz) * scale.y;
    out[2] = 2.0f * (xz + wy) * scale.z;
    out[3] = pos.x;

    out[4] = 2.0f * (xy + wz) * scale.x;
    out[5] = (1.0f - 2.0f * (xx + zz)) * scale.y;
    out[6] = 2.0f * (yz - wx) * scale.z;
    out[7] = pos.y;

    out[8] = 2.0f * (xz - wy) * scale.x;
    out[9] = 2.0f * (yz + wx) * scale.y;
    out[10] = (1.0f - 2.0f * (xx + yy)) * scale.z;
    out[11] = pos.z;

    out[12] = 0.0f;
    out[13] = 0.0f;
    out[14] = 0.0f;
    out[15] = 1.0f;
}

inline void mat4_from_pos_quat(const xpbd::Vec3 &pos, const xpbd::Quat &q, float out[16]) {
    mat4_compose_trs(pos, q, {1.0f, 1.0f, 1.0f}, out);
}

struct GizmoVertexWriter {
    float *pos = nullptr;
    float *rgba = nullptr;
    int32_t max_verts = 0;
    int32_t count = 0;

    inline void push_seg_pt(const xpbd::Vec3 &p0, const xpbd::Vec3 &p1, const float c[4]) {
        if (count + 2 > max_verts) {
            return;
        }
        const size_t p_off = static_cast<size_t>(count) * 3u;
        const size_t c_off = static_cast<size_t>(count) * 4u;
        pos[p_off + 0] = p0.x; pos[p_off + 1] = p0.y; pos[p_off + 2] = p0.z;
        pos[p_off + 3] = p1.x; pos[p_off + 4] = p1.y; pos[p_off + 5] = p1.z;
        rgba[c_off + 0] = c[0]; rgba[c_off + 1] = c[1]; rgba[c_off + 2] = c[2]; rgba[c_off + 3] = c[3];
        rgba[c_off + 4] = c[0]; rgba[c_off + 5] = c[1]; rgba[c_off + 6] = c[2]; rgba[c_off + 7] = c[3];
        count += 2;
    }

    inline void push_seg_xf(const float xf[16], const xpbd::Vec3 &a, const xpbd::Vec3 &b, const float c[4]) {
        push_seg_pt(mat4_mul_point(xf, a), mat4_mul_point(xf, b), c);
    }
};

void append_sphere_wire(GizmoVertexWriter &w, const float xf[16], float radius, int segs, const float col[4]) {
    for (int s = 0; s < segs; ++s) {
        const float a0 = (xpbd::kTwoPi * s) / segs;
        const float a1 = (xpbd::kTwoPi * (s + 1)) / segs;
        const float c0 = std::cos(a0) * radius, s0 = std::sin(a0) * radius;
        const float c1 = std::cos(a1) * radius, s1 = std::sin(a1) * radius;
        w.push_seg_xf(xf, {c0, s0, 0.0f}, {c1, s1, 0.0f}, col);
        w.push_seg_xf(xf, {c0, 0.0f, s0}, {c1, 0.0f, s1}, col);
        w.push_seg_xf(xf, {0.0f, c0, s0}, {0.0f, c1, s1}, col);
    }
}

void append_capsule_wire(GizmoVertexWriter &w, const float xf[16], float radius, float total_len, int segs, const float col[4]) {
    const float hl = std::max(0.0f, 0.5f * total_len - radius);
    for (int s = 0; s < segs; ++s) {
        const float a0 = (xpbd::kTwoPi * s) / segs;
        const float a1 = (xpbd::kTwoPi * (s + 1)) / segs;
        const float x0 = std::cos(a0) * radius, z0 = std::sin(a0) * radius;
        const float x1 = std::cos(a1) * radius, z1 = std::sin(a1) * radius;
        w.push_seg_xf(xf, {x0, hl, z0}, {x1, hl, z1}, col);
        w.push_seg_xf(xf, {x0, -hl, z0}, {x1, -hl, z1}, col);
    }
    for (int k = 0; k < 4; ++k) {
        const float a = (xpbd::kTwoPi * k) * 0.25f;
        const float x = std::cos(a) * radius;
        const float z = std::sin(a) * radius;
        w.push_seg_xf(xf, {x, -hl, z}, {x, hl, z}, col);
    }
    const int half_s = std::max(2, segs / 2);
    for (int s = 0; s < half_s; ++s) {
        const float a0 = (xpbd::kPi * s) / half_s;
        const float a1 = (xpbd::kPi * (s + 1)) / half_s;
        const float ca0 = std::cos(a0) * radius, sa0 = std::sin(a0) * radius;
        const float ca1 = std::cos(a1) * radius, sa1 = std::sin(a1) * radius;
        w.push_seg_xf(xf, {ca0, hl + sa0, 0.0f}, {ca1, hl + sa1, 0.0f}, col);
        w.push_seg_xf(xf, {0.0f, hl + sa0, ca0}, {0.0f, hl + sa1, ca1}, col);
        w.push_seg_xf(xf, {ca0, -hl - sa0, 0.0f}, {ca1, -hl - sa1, 0.0f}, col);
        w.push_seg_xf(xf, {0.0f, -hl - sa0, ca0}, {0.0f, -hl - sa1, ca1}, col);
    }
}

void append_box_wire(GizmoVertexWriter &w, const float xf[16], const xpbd::Vec3 &he, const float col[4]) {
    const xpbd::Vec3 c[8] = {
        mat4_mul_point(xf, {-he.x, -he.y, -he.z}),
        mat4_mul_point(xf, {+he.x, -he.y, -he.z}),
        mat4_mul_point(xf, {+he.x, +he.y, -he.z}),
        mat4_mul_point(xf, {-he.x, +he.y, -he.z}),
        mat4_mul_point(xf, {-he.x, -he.y, +he.z}),
        mat4_mul_point(xf, {+he.x, -he.y, +he.z}),
        mat4_mul_point(xf, {+he.x, +he.y, +he.z}),
        mat4_mul_point(xf, {-he.x, +he.y, +he.z}),
    };
    static constexpr int kEdges[12][2] = {
        {0, 1}, {1, 2}, {2, 3}, {3, 0},
        {4, 5}, {5, 6}, {6, 7}, {7, 4},
        {0, 4}, {1, 5}, {2, 6}, {3, 7},
    };
    for (int e = 0; e < 12; ++e) {
        w.push_seg_pt(c[kEdges[e][0]], c[kEdges[e][1]], col);
    }
}

void append_rounded_box_wire(
    GizmoVertexWriter &w,
    const float xf[16],
    const xpbd::Vec3 &he,
    float corner_r,
    int arc_segs,
    const float col[4]
) {
    const float cr = std::min(std::max(0.0f, corner_r), std::min({he.x, he.y, he.z}));
    if (cr <= 1e-4f) {
        append_box_wire(w, xf, he, col);
        return;
    }
    const float core[3] = {
        std::max(0.0f, he.x - cr),
        std::max(0.0f, he.y - cr),
        std::max(0.0f, he.z - cr),
    };
    const float he_arr[3] = {he.x, he.y, he.z};

    auto append_rect = [&](int u_ax, int v_ax, int w_ax, float w_val) {
        const float hu = he_arr[u_ax], hv = he_arr[v_ax];
        const float cu = core[u_ax], cv = core[v_ax];
        auto mk = [&](float u, float v) -> xpbd::Vec3 {
            float p[3] = {0.0f, 0.0f, 0.0f};
            p[u_ax] = u;
            p[v_ax] = v;
            p[w_ax] = w_val;
            return {p[0], p[1], p[2]};
        };
        if (cu > 1e-5f) {
            w.push_seg_xf(xf, mk(-cu, +hv), mk(+cu, +hv), col);
            w.push_seg_xf(xf, mk(-cu, -hv), mk(+cu, -hv), col);
        }
        if (cv > 1e-5f) {
            w.push_seg_xf(xf, mk(+hu, -cv), mk(+hu, +cv), col);
            w.push_seg_xf(xf, mk(-hu, -cv), mk(-hu, +cv), col);
        }
        static constexpr float su_arr[4] = {1.0f, -1.0f, -1.0f, 1.0f};
        static constexpr float sv_arr[4] = {1.0f, 1.0f, -1.0f, -1.0f};
        for (int q = 0; q < 4; ++q) {
            const float a_start = q * (xpbd::kPi * 0.5f);
            const float cu_q = su_arr[q] * cu;
            const float cv_q = sv_arr[q] * cv;
            for (int s = 0; s < arc_segs; ++s) {
                const float a0 = a_start + (xpbd::kPi * 0.5f * s) / arc_segs;
                const float a1 = a_start + (xpbd::kPi * 0.5f * (s + 1)) / arc_segs;
                w.push_seg_xf(
                    xf,
                    mk(cu_q + std::cos(a0) * cr, cv_q + std::sin(a0) * cr),
                    mk(cu_q + std::cos(a1) * cr, cv_q + std::sin(a1) * cr),
                    col
                );
            }
        }
    };

    append_rect(0, 1, 2, +core[2]);
    if (core[2] > 1e-5f) append_rect(0, 1, 2, -core[2]);
    append_rect(2, 1, 0, +core[0]);
    if (core[0] > 1e-5f) append_rect(2, 1, 0, -core[0]);
    append_rect(0, 2, 1, +core[1]);
    if (core[1] > 1e-5f) append_rect(0, 2, 1, -core[1]);
}

void append_plane_grid_wire(GizmoVertexWriter &w, const float xf[16], float half_size, const float col[4]) {
    constexpr int steps = 4;
    for (int i = -steps; i <= steps; ++i) {
        const float t = (half_size * i) / steps;
        w.push_seg_xf(xf, {-half_size, 0.0f, t}, {+half_size, 0.0f, t}, col);
        w.push_seg_xf(xf, {t, 0.0f, -half_size}, {t, 0.0f, +half_size}, col);
    }
    w.push_seg_xf(xf, {0.0f, 0.0f, 0.0f}, {0.0f, 0.2f, 0.0f}, col);
}

} // namespace

extern "C" {

XPBD_CAPI_API int32_t xpbd_capi_version(void) {
    return XPBD_CAPI_VERSION;
}

XPBD_CAPI_API void xpbd_detect_cpu(XpbdCpuInfo *out_info) {
    if (!out_info) {
        return;
    }
    const xpbd::CpuFeatures f = xpbd::detect_cpu_features();
    out_info->has_sse42 = f.has_sse42 ? 1 : 0;
    out_info->has_osxsave = f.has_osxsave ? 1 : 0;
    out_info->has_avx2 = f.has_avx2 ? 1 : 0;
    out_info->has_fma = f.has_fma ? 1 : 0;
    out_info->resolved_auto_backend = static_cast<int32_t>(xpbd::resolve_backend(xpbd::SimdBackend::AUTO));
}

XPBD_CAPI_API void xpbd_detect_cpu_ex(XpbdCpuInfoEx *out_info) {
    if (!out_info) {
        return;
    }
    const xpbd::CpuFeatures f = xpbd::detect_cpu_features();
    out_info->has_sse42 = f.has_sse42 ? 1 : 0;
    out_info->has_osxsave = f.has_osxsave ? 1 : 0;
    out_info->has_avx2 = f.has_avx2 ? 1 : 0;
    out_info->has_fma = f.has_fma ? 1 : 0;
    out_info->has_avx512f = f.has_avx512f ? 1 : 0;
    out_info->has_avx512vl = f.has_avx512vl ? 1 : 0;
    out_info->has_avx512dq = f.has_avx512dq ? 1 : 0;
    out_info->has_avx512bw = f.has_avx512bw ? 1 : 0;
    out_info->has_avx512_usable = f.has_avx512_usable ? 1 : 0;
    out_info->resolved_auto_backend = static_cast<int32_t>(xpbd::resolve_backend(xpbd::SimdBackend::AUTO));
}

XPBD_CAPI_API const char *xpbd_backend_name(int32_t backend) {
    return xpbd::backend_name(static_cast<xpbd::SimdBackend>(backend));
}

XPBD_CAPI_API void xpbd_default_settings(XpbdSimSettings *out_settings) {
    xpbd::SimSettings def;
    settings_to_c(def, out_settings);
}

XPBD_CAPI_API void xpbd_default_body_desc(XpbdRigidBodyDesc *out_desc) {
    if (!out_desc) {
        return;
    }
    xpbd::RigidBodyDesc d;
    write_vec3(out_desc->pos, d.pos);
    write_quat(out_desc->quat, d.quat);
    write_vec3(out_desc->vel, d.vel);
    write_vec3(out_desc->omega, d.omega);
    out_desc->mode = static_cast<int32_t>(d.mode);
    out_desc->shape_type = static_cast<int32_t>(d.shape_type);
    out_desc->mass = d.mass;
    out_desc->radius = d.radius;
    out_desc->half_length = d.half_length;
    write_vec3(out_desc->shape_axis, d.shape_axis);
    write_vec3(out_desc->box_half_extents, d.box_half_extents);
    out_desc->corner_radius = d.corner_radius;
    write_quat(out_desc->shape_local_quat, d.shape_local_quat);
    out_desc->linear_drag = d.linear_drag;
    out_desc->angular_drag = d.angular_drag;
    out_desc->gravity_scale = d.gravity_scale;
    out_desc->wind_scale = d.wind_scale;
    out_desc->friction = d.friction;
    out_desc->restitution = d.restitution;
    out_desc->collision_layer = d.collision_layer;
    out_desc->collision_mask = d.collision_mask;
    out_desc->self_collision = d.self_collision ? 1 : 0;
}

XPBD_CAPI_API void xpbd_default_angular_limit_desc(XpbdAngularLimitDesc *out_desc) {
    if (!out_desc) {
        return;
    }
    xpbd::AngularLimitDesc d;
    out_desc->body_a = d.body_a;
    out_desc->body_b = d.body_b;
    out_desc->joint_type = static_cast<int32_t>(d.joint_type);
    write_quat(out_desc->local_frame_a, d.local_frame_a);
    write_quat(out_desc->local_frame_b, d.local_frame_b);
    out_desc->swing_x = d.swing_x;
    out_desc->swing_z = d.swing_z;
    out_desc->twist_min = d.twist_min;
    out_desc->twist_max = d.twist_max;
    out_desc->hinge_min = d.hinge_min;
    out_desc->hinge_max = d.hinge_max;
    out_desc->compliance = d.compliance;
    out_desc->align_compliance = d.align_compliance;
    out_desc->enable_swing = d.enable_swing ? 1 : 0;
    out_desc->enable_twist = d.enable_twist ? 1 : 0;
}

XPBD_CAPI_API void xpbd_default_collider_data(XpbdColliderData *out_col) {
    if (!out_col) {
        return;
    }
    xpbd::ColliderData c;
    out_col->shape_type = static_cast<int32_t>(c.shape_type);
    write_vec3(out_col->pos, c.pos);
    write_quat(out_col->quat, c.quat);
    write_vec3(out_col->vel, c.vel);
    out_col->radius = c.radius;
    out_col->half_height = c.half_height;
    write_vec3(out_col->half_extents, c.half_extents);
    out_col->corner_radius = c.corner_radius;
    out_col->collision_layer = c.collision_layer;
    out_col->friction = c.friction;
    out_col->restitution = c.restitution;
    out_col->inverted = c.inverted ? 1 : 0;
    out_col->enabled = c.enabled ? 1 : 0;
}

XPBD_CAPI_API XpbdSolverHandle xpbd_solver_create(void) {
    return new (std::nothrow) XpbdSolverOpaque();
}

XPBD_CAPI_API void xpbd_solver_destroy(XpbdSolverHandle handle) {
    if (handle) {
        auto worlds = handle->attached_worlds;
        for (XpbdWorldOpaque *w : worlds) {
            if (w) {
                w->world.detach_rigid_solver(&handle->solver);
                w->attached_rigids.erase(
                    std::remove(w->attached_rigids.begin(), w->attached_rigids.end(), handle),
                    w->attached_rigids.end()
                );
            }
        }
        handle->attached_worlds.clear();
        delete handle;
    }
}

XPBD_CAPI_API void xpbd_solver_clear(XpbdSolverHandle handle) {
    if (handle) {
        handle->solver.clear();
    }
}

XPBD_CAPI_API void xpbd_solver_set_settings(XpbdSolverHandle handle, const XpbdSimSettings *settings) {
    if (handle && settings) {
        handle->solver.set_settings(settings_from_c(settings));
    }
}

XPBD_CAPI_API void xpbd_solver_get_settings(XpbdSolverHandle handle, XpbdSimSettings *out_settings) {
    if (handle && out_settings) {
        settings_to_c(handle->solver.get_settings(), out_settings);
    }
}

XPBD_CAPI_API void xpbd_solver_allocate_bodies(XpbdSolverHandle handle, int32_t count) {
    if (handle) {
        handle->solver.allocate_bodies(count);
    }
}

XPBD_CAPI_API void xpbd_solver_set_body(XpbdSolverHandle handle, int32_t idx, const XpbdRigidBodyDesc *desc) {
    if (!handle || !desc) {
        return;
    }
    xpbd::RigidBodyDesc d;
    d.pos = to_vec3(desc->pos);
    d.quat = to_quat(desc->quat);
    d.vel = to_vec3(desc->vel);
    d.omega = to_vec3(desc->omega);
    d.mode = static_cast<xpbd::BodyMode>(desc->mode);
    d.shape_type = static_cast<xpbd::BodyShapeType>(desc->shape_type);
    d.mass = desc->mass;
    d.radius = desc->radius;
    d.half_length = desc->half_length;
    d.shape_axis = to_vec3(desc->shape_axis);
    d.box_half_extents = to_vec3(desc->box_half_extents);
    d.corner_radius = desc->corner_radius;
    d.shape_local_quat = to_quat(desc->shape_local_quat);
    d.linear_drag = desc->linear_drag;
    d.angular_drag = desc->angular_drag;
    d.gravity_scale = desc->gravity_scale;
    d.wind_scale = desc->wind_scale;
    d.friction = desc->friction;
    d.restitution = desc->restitution;
    d.collision_layer = desc->collision_layer;
    d.collision_mask = desc->collision_mask;
    d.self_collision = (desc->self_collision != 0);
    handle->solver.set_body(idx, d);
}

XPBD_CAPI_API void xpbd_solver_add_positional_joint(XpbdSolverHandle handle, const XpbdPositionalJointDesc *desc) {
    if (!handle || !desc) {
        return;
    }
    xpbd::PositionalJointDesc d;
    d.body_a = desc->body_a;
    d.body_b = desc->body_b;
    d.local_anchor_a = to_vec3(desc->local_anchor_a);
    d.local_anchor_b = to_vec3(desc->local_anchor_b);
    d.compliance = desc->compliance;
    d.damping = desc->damping;
    handle->solver.add_positional_joint(d);
}

XPBD_CAPI_API void xpbd_solver_add_angular_limit(XpbdSolverHandle handle, const XpbdAngularLimitDesc *desc) {
    if (!handle || !desc) {
        return;
    }
    xpbd::AngularLimitDesc d;
    d.body_a = desc->body_a;
    d.body_b = desc->body_b;
    d.joint_type = static_cast<xpbd::JointType>(desc->joint_type);
    d.local_frame_a = to_quat(desc->local_frame_a);
    d.local_frame_b = to_quat(desc->local_frame_b);
    d.swing_x = desc->swing_x;
    d.swing_z = desc->swing_z;
    d.twist_min = desc->twist_min;
    d.twist_max = desc->twist_max;
    d.hinge_min = desc->hinge_min;
    d.hinge_max = desc->hinge_max;
    d.compliance = desc->compliance;
    d.align_compliance = desc->align_compliance;
    d.enable_swing = (desc->enable_swing != 0);
    d.enable_twist = (desc->enable_twist != 0);
    handle->solver.add_angular_limit(d);
}

XPBD_CAPI_API int32_t xpbd_solver_add_pose_drive(XpbdSolverHandle handle, const XpbdPoseDriveDesc *desc) {
    if (!handle || !desc) {
        return -1;
    }
    xpbd::PoseDriveDesc d;
    d.body_a = desc->body_a;
    d.body_b = desc->body_b;
    d.target_rel_quat = to_quat(desc->target_rel_quat);
    d.compliance = desc->compliance;
    d.damping = desc->damping;
    return handle->solver.add_pose_drive(d);
}

XPBD_CAPI_API void xpbd_solver_add_distance_constraint(XpbdSolverHandle handle, const XpbdDistanceConstraintDesc *desc) {
    if (!handle || !desc) {
        return;
    }
    xpbd::DistanceConstraintDesc d;
    d.body_a = desc->body_a;
    d.body_b = desc->body_b;
    d.local_anchor_a = to_vec3(desc->local_anchor_a);
    d.local_anchor_b = to_vec3(desc->local_anchor_b);
    d.rest_length = desc->rest_length;
    d.stretch_compliance = desc->stretch_compliance;
    d.compress_compliance = desc->compress_compliance;
    handle->solver.add_distance_constraint(d);
}

XPBD_CAPI_API void xpbd_solver_add_collision_exclusion(XpbdSolverHandle handle, int32_t body_a, int32_t body_b) {
    if (handle) {
        handle->solver.add_collision_exclusion(body_a, body_b);
    }
}

XPBD_CAPI_API void xpbd_solver_compile_topology(XpbdSolverHandle handle, int32_t exclude_initial_overlaps) {
    if (handle) {
        handle->solver.compile_topology(exclude_initial_overlaps != 0);
    }
}

XPBD_CAPI_API void xpbd_solver_set_kinematic_target(
    XpbdSolverHandle handle,
    int32_t body_idx,
    const float pos_xyz[3],
    const float quat_xyzw[4],
    float frame_dt
) {
    if (handle) {
        handle->solver.set_kinematic_target(body_idx, to_vec3(pos_xyz), to_quat(quat_xyzw), frame_dt);
    }
}

XPBD_CAPI_API void xpbd_solver_set_kinematic_targets_bulk(
    XpbdSolverHandle handle,
    int32_t count,
    const int32_t *body_indices,
    const float *pos_xyz,
    const float *quat_xyzw,
    float frame_dt
) {
    if (!handle || !body_indices || !pos_xyz || !quat_xyzw || count <= 0) {
        return;
    }
    for (int32_t i = 0; i < count; ++i) {
        const int32_t idx = body_indices[i];
        const float *p = pos_xyz + static_cast<size_t>(i) * 3;
        const float *q = quat_xyzw + static_cast<size_t>(i) * 4;
        handle->solver.set_kinematic_target(
            idx,
            xpbd::Vec3{p[0], p[1], p[2]},
            xpbd::Quat{q[0], q[1], q[2], q[3]},
            frame_dt
        );
    }
}

XPBD_CAPI_API void xpbd_solver_set_body_aero(
    XpbdSolverHandle handle,
    int32_t body_idx,
    float aero_drag,
    float aero_lift,
    float wind_phase
) {
    if (handle) {
        handle->solver.set_body_aero(body_idx, aero_drag, aero_lift, wind_phase);
    }
}

XPBD_CAPI_API void xpbd_solver_set_bodies_aero_bulk(
    XpbdSolverHandle handle,
    int32_t count,
    const int32_t *body_indices,
    const float *aero_drag,
    const float *aero_lift,
    const float *wind_phase
) {
    if (!handle || !body_indices || count <= 0) {
        return;
    }
    for (int32_t i = 0; i < count; ++i) {
        handle->solver.set_body_aero(
            body_indices[i],
            aero_drag ? aero_drag[i] : 0.0f,
            aero_lift ? aero_lift[i] : 0.0f,
            wind_phase ? wind_phase[i] : 0.0f
        );
    }
}

XPBD_CAPI_API void xpbd_solver_snap_body_pose(
    XpbdSolverHandle handle,
    int32_t body_idx,
    const float pos_xyz[3],
    const float quat_xyzw[4]
) {
    if (handle) {
        handle->solver.snap_body_pose(body_idx, to_vec3(pos_xyz), to_quat(quat_xyzw));
    }
}

XPBD_CAPI_API void xpbd_solver_translate_dynamic_bodies(XpbdSolverHandle handle, const float delta_xyz[3]) {
    if (handle) {
        handle->solver.translate_dynamic_bodies(to_vec3(delta_xyz));
    }
}

XPBD_CAPI_API void xpbd_solver_transform_dynamic_body(
    XpbdSolverHandle handle,
    int32_t body_idx,
    const float pivot_from_xyz[3],
    const float pivot_to_xyz[3],
    const float delta_rot_xyzw[4],
    float trans_blend,
    float rot_blend
) {
    if (handle) {
        handle->solver.transform_dynamic_body(
            body_idx,
            to_vec3(pivot_from_xyz),
            to_vec3(pivot_to_xyz),
            to_quat(delta_rot_xyzw),
            trans_blend,
            rot_blend
        );
    }
}

XPBD_CAPI_API void xpbd_solver_damp_dynamic_velocities(
    XpbdSolverHandle handle,
    float linear_factor,
    float angular_factor
) {
    if (handle) {
        handle->solver.damp_dynamic_velocities(linear_factor, angular_factor);
    }
}

XPBD_CAPI_API void xpbd_solver_blend_dynamic_body_toward(
    XpbdSolverHandle handle,
    int32_t body_idx,
    const float target_pos_xyz[3],
    const float target_quat_xyzw[4],
    float alpha
) {
    if (handle) {
        handle->solver.blend_dynamic_body_toward(body_idx, to_vec3(target_pos_xyz), to_quat(target_quat_xyzw), alpha);
    }
}

XPBD_CAPI_API void xpbd_solver_set_pose_drive_target(
    XpbdSolverHandle handle,
    int32_t drive_idx,
    const float target_rel_quat_xyzw[4]
) {
    if (handle) {
        handle->solver.set_pose_drive_target(drive_idx, to_quat(target_rel_quat_xyzw));
    }
}

XPBD_CAPI_API void xpbd_solver_set_pose_drive_targets_bulk(
    XpbdSolverHandle handle,
    int32_t count,
    const int32_t *drive_indices,
    const float *quat_xyzw
) {
    if (!handle || !drive_indices || !quat_xyzw || count <= 0) {
        return;
    }
    for (int32_t i = 0; i < count; ++i) {
        const float *q = quat_xyzw + static_cast<size_t>(i) * 4;
        handle->solver.set_pose_drive_target(drive_indices[i], xpbd::Quat{q[0], q[1], q[2], q[3]});
    }
}

XPBD_CAPI_API void xpbd_solver_set_pose_drive_compliance(
    XpbdSolverHandle handle,
    int32_t drive_idx,
    float compliance
) {
    if (handle) {
        handle->solver.set_pose_drive_compliance(drive_idx, compliance);
    }
}

XPBD_CAPI_API void xpbd_solver_set_colliders(
    XpbdSolverHandle handle,
    const XpbdColliderData *colliders,
    int32_t count
) {
    if (!handle) {
        return;
    }
    if (!colliders || count <= 0) {
        handle->solver.set_colliders_raw(nullptr, 0);
        return;
    }
    handle->col_scratch.resize(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const XpbdColliderData &src = colliders[i];
        xpbd::ColliderData &dst = handle->col_scratch[static_cast<size_t>(i)];
        dst.shape_type = static_cast<xpbd::ColliderShapeType>(src.shape_type);
        dst.pos = to_vec3(src.pos);
        dst.quat = to_quat(src.quat);
        dst.vel = to_vec3(src.vel);
        dst.radius = src.radius;
        dst.half_height = src.half_height;
        dst.half_extents = to_vec3(src.half_extents);
        dst.corner_radius = src.corner_radius;
        dst.collision_layer = src.collision_layer;
        dst.friction = src.friction;
        dst.restitution = src.restitution;
        dst.inverted = (src.inverted != 0);
        dst.enabled = (src.enabled != 0);
    }
    handle->solver.set_colliders_raw(handle->col_scratch.data(), count);
}

XPBD_CAPI_API void xpbd_solver_set_world_contact_planes(
    XpbdSolverHandle handle,
    const XpbdWorldContactPlane *planes,
    int32_t count
) {
    if (!handle) {
        return;
    }
    if (!planes || count <= 0) {
        handle->solver.set_world_contact_planes_raw(nullptr, 0);
        return;
    }
    handle->plane_scratch.resize(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const XpbdWorldContactPlane &src = planes[i];
        xpbd::WorldContactPlane &dst = handle->plane_scratch[static_cast<size_t>(i)];
        dst.body_idx = src.body_idx;
        dst.point = to_vec3(src.point);
        dst.normal = to_vec3(src.normal);
        dst.friction = src.friction;
        dst.restitution = src.restitution;
    }
    handle->solver.set_world_contact_planes_raw(handle->plane_scratch.data(), count);
}

XPBD_CAPI_API void xpbd_solver_apply_impulse(
    XpbdSolverHandle handle,
    int32_t body_idx,
    const float impulse_xyz[3],
    const float world_offset_xyz[3]
) {
    if (handle) {
        handle->solver.apply_impulse(body_idx, to_vec3(impulse_xyz), to_vec3(world_offset_xyz));
    }
}

XPBD_CAPI_API void xpbd_solver_apply_explosion(
    XpbdSolverHandle handle,
    const float center_xyz[3],
    float strength,
    float radius
) {
    if (handle) {
        handle->solver.apply_explosion(to_vec3(center_xyz), strength, radius);
    }
}

XPBD_CAPI_API void xpbd_solver_set_grab(
    XpbdSolverHandle handle,
    int32_t body_idx,
    const float local_anchor_xyz[3],
    const float world_target_xyz[3],
    float compliance,
    float damping
) {
    if (handle) {
        handle->solver.set_grab(body_idx, to_vec3(local_anchor_xyz), to_vec3(world_target_xyz), compliance, damping);
    }
}

XPBD_CAPI_API void xpbd_solver_set_grab_multi(
    XpbdSolverHandle handle,
    int32_t count,
    const int32_t *body_indices,
    const float *local_anchors_xyz,
    const float *world_targets_xyz,
    const float *compliances,
    const float *dampings
) {
    if (!handle) {
        return;
    }
    if (!body_indices || count <= 0) {
        handle->solver.clear_grab();
        return;
    }
    handle->grab_scratch.resize(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        xpbd::GrabConstraint &g = handle->grab_scratch[static_cast<size_t>(i)];
        g = xpbd::GrabConstraint{};
        g.body_idx = body_indices[i];
        if (local_anchors_xyz) {
            const float *la = local_anchors_xyz + static_cast<size_t>(i) * 3u;
            g.local_anchor = {la[0], la[1], la[2]};
        }
        if (world_targets_xyz) {
            const float *wt = world_targets_xyz + static_cast<size_t>(i) * 3u;
            g.world_target = {wt[0], wt[1], wt[2]};
        }
        g.compliance = compliances ? compliances[i] : 0.0005f;
        g.damping = dampings ? dampings[i] : 12.0f;
    }
    handle->solver.set_grab_multi_raw(handle->grab_scratch.data(), count);
}

XPBD_CAPI_API void xpbd_solver_update_grab_target(
    XpbdSolverHandle handle,
    const float world_target_xyz[3]
) {
    if (handle) {
        handle->solver.update_grab_target(to_vec3(world_target_xyz));
    }
}

XPBD_CAPI_API void xpbd_solver_update_grab_targets_multi(
    XpbdSolverHandle handle,
    int32_t count,
    const float *world_targets_xyz
) {
    if (!handle || !world_targets_xyz || count <= 0) {
        return;
    }
    handle->vec3_scratch.resize(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const float *wt = world_targets_xyz + static_cast<size_t>(i) * 3u;
        handle->vec3_scratch[static_cast<size_t>(i)] = {wt[0], wt[1], wt[2]};
    }
    handle->solver.update_grab_targets_multi_raw(handle->vec3_scratch.data(), count);
}

XPBD_CAPI_API void xpbd_solver_clear_grab(XpbdSolverHandle handle) {
    if (handle) {
        handle->solver.clear_grab();
    }
}

XPBD_CAPI_API int32_t xpbd_solver_is_grab_active(XpbdSolverHandle handle) {
    return (handle && handle->solver.is_grab_active()) ? 1 : 0;
}

XPBD_CAPI_API int32_t xpbd_solver_get_grab_body_idx(XpbdSolverHandle handle) {
    return handle ? handle->solver.get_grab_body_idx() : -1;
}

XPBD_CAPI_API int32_t xpbd_solver_get_grab_count(XpbdSolverHandle handle) {
    return handle ? handle->solver.get_grab_count() : 0;
}

XPBD_CAPI_API void xpbd_solver_get_grab_anchor_world(XpbdSolverHandle handle, float out_xyz[3]) {
    if (!out_xyz) {
        return;
    }
    if (!handle) {
        out_xyz[0] = out_xyz[1] = out_xyz[2] = 0.0f;
        return;
    }
    write_vec3(out_xyz, handle->solver.get_grab_anchor_world());
}

XPBD_CAPI_API int32_t xpbd_solver_get_grab_anchors_world(
    XpbdSolverHandle handle,
    float *out_xyz,
    int32_t max_count
) {
    if (!handle) {
        return 0;
    }
    const int32_t total = handle->solver.get_grab_count();
    if (!out_xyz || max_count <= 0) {
        return total;
    }
    const int32_t n = std::min(total, max_count);
    for (int32_t i = 0; i < n; ++i) {
        write_vec3(out_xyz + static_cast<size_t>(i) * 3u, handle->solver.get_grab_anchor_world_at(i));
    }
    return total;
}

XPBD_CAPI_API void xpbd_solver_step(XpbdSolverHandle handle, float delta_time) {
    if (handle) {
        handle->solver.step(delta_time);
    }
}

XPBD_CAPI_API void xpbd_solver_get_stats(XpbdSolverHandle handle, XpbdSimStats *out_stats) {
    if (!out_stats) {
        return;
    }
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (!handle) {
        return;
    }
    const xpbd::SimStats &st = handle->solver.get_stats();
    out_stats->active_backend = static_cast<int32_t>(st.active_backend);
    out_stats->body_count = st.body_count;
    out_stats->positional_count = st.positional_count;
    out_stats->angular_count = st.angular_count;
    out_stats->drive_count = st.drive_count;
    out_stats->distance_count = st.distance_count;
    out_stats->color_count = st.color_count;
    out_stats->active_contacts = st.active_contacts;
    out_stats->substeps_executed = st.substeps_executed;
    out_stats->_reserved_pad = 0;
    out_stats->step_us = st.step_us;
    out_stats->integrate_us = st.integrate_us;
    out_stats->constraints_us = st.constraints_us;
    out_stats->collision_us = st.collision_us;
    out_stats->velocity_us = st.velocity_us;
}

XPBD_CAPI_API int32_t xpbd_solver_get_body_count(XpbdSolverHandle handle) {
    return handle ? handle->solver.get_bodies().active_count : 0;
}

XPBD_CAPI_API int32_t xpbd_solver_get_body_pose(
    XpbdSolverHandle handle,
    int32_t body_idx,
    float out_pos_xyz[3],
    float out_quat_xyzw[4]
) {
    if (!handle) {
        return 0;
    }
    const xpbd::RigidBodySoA &b = handle->solver.get_bodies();
    if (body_idx < 0 || body_idx >= b.active_count) {
        return 0;
    }
    if (out_pos_xyz) {
        out_pos_xyz[0] = b.pos_x[body_idx];
        out_pos_xyz[1] = b.pos_y[body_idx];
        out_pos_xyz[2] = b.pos_z[body_idx];
    }
    if (out_quat_xyzw) {
        out_quat_xyzw[0] = b.quat_x[body_idx];
        out_quat_xyzw[1] = b.quat_y[body_idx];
        out_quat_xyzw[2] = b.quat_z[body_idx];
        out_quat_xyzw[3] = b.quat_w[body_idx];
    }
    return 1;
}

XPBD_CAPI_API int32_t xpbd_solver_get_body_poses_bulk(
    XpbdSolverHandle handle,
    float *out_pos_xyz,
    float *out_quat_xyzw,
    int32_t max_count
) {
    if (!handle || max_count <= 0) {
        return 0;
    }
    const xpbd::RigidBodySoA &b = handle->solver.get_bodies();
    const int32_t n = std::min(max_count, b.active_count);
    if (out_pos_xyz) {
        for (int32_t i = 0; i < n; ++i) {
            out_pos_xyz[i * 3 + 0] = b.pos_x[i];
            out_pos_xyz[i * 3 + 1] = b.pos_y[i];
            out_pos_xyz[i * 3 + 2] = b.pos_z[i];
        }
    }
    if (out_quat_xyzw) {
        for (int32_t i = 0; i < n; ++i) {
            out_quat_xyzw[i * 4 + 0] = b.quat_x[i];
            out_quat_xyzw[i * 4 + 1] = b.quat_y[i];
            out_quat_xyzw[i * 4 + 2] = b.quat_z[i];
            out_quat_xyzw[i * 4 + 3] = b.quat_w[i];
        }
    }
    return n;
}

XPBD_CAPI_API int32_t xpbd_solver_get_last_contacts(
    XpbdSolverHandle handle,
    XpbdContactRecord *out_contacts,
    int32_t max_count
) {
    if (!handle) {
        return 0;
    }
    const auto &contacts = handle->solver.get_last_contacts();
    const int32_t total = static_cast<int32_t>(contacts.size());
    if (!out_contacts || max_count <= 0) {
        return total;
    }
    const int32_t n = std::min(max_count, total);
    for (int32_t i = 0; i < n; ++i) {
        const xpbd::ContactRecord &src = contacts[static_cast<size_t>(i)];
        XpbdContactRecord &dst = out_contacts[i];
        dst.body_a = src.body_a;
        dst.body_b = src.body_b;
        write_vec3(dst.local_r_a, src.local_r_a);
        write_vec3(dst.local_r_b, src.local_r_b);
        write_vec3(dst.world_point_b, src.world_point_b);
        write_vec3(dst.normal, src.normal);
        write_vec3(dst.collider_vel, src.collider_vel);
        dst.penetration = src.penetration;
        dst.lambda_n = src.lambda_n;
        dst.friction = src.friction;
        dst.restitution = src.restitution;
    }
    return total;
}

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
) {
    if (!handle || !metas || !arm_inv_mat || !arm_inv_quat_xyzw || !out_matrix_basis_16 || count <= 0) {
        return 0;
    }
    const xpbd::RigidBodySoA &b = handle->solver.get_bodies();
    const int32_t n = std::min(count, b.active_count);
    if (n <= 0) {
        return 0;
    }

    const float inf = std::min(1.0f, std::max(0.0f, influence));
    const bool full_inf = (inf >= 0.9999f);
    const xpbd::Quat arm_inv_q = xpbd::quat_normalize(to_quat(arm_inv_quat_xyzw));

    handle->wb_scratch_arm_mats.resize(static_cast<size_t>(n) * 16u);
    float *written_mats = handle->wb_scratch_arm_mats.data();

    for (int32_t i = 0; i < n; ++i) {
        const XpbdWritebackBoneMeta &meta = metas[i];
        float *dst_basis = out_matrix_basis_16 + static_cast<size_t>(i) * 16u;
        float *dst_written = written_mats + static_cast<size_t>(i) * 16u;

        if (meta.is_kinematic) {
            if (external_parent_arm_mats) {
                std::memcpy(dst_written, external_parent_arm_mats + static_cast<size_t>(i) * 16u, sizeof(float) * 16u);
            } else {
                mat4_identity(dst_written);
            }
            mat4_identity(dst_basis);
            continue;
        }

        const int32_t bi = meta.body_idx;
        if (bi < 0 || bi >= b.active_count) {
            mat4_identity(dst_written);
            mat4_identity(dst_basis);
            continue;
        }

        float parent_prefix[16];
        if (meta.parent_meta_idx >= 0 && meta.parent_meta_idx < i) {
            const float *p_arm = written_mats + static_cast<size_t>(meta.parent_meta_idx) * 16u;
            mat4_mul(p_arm, meta.rest_rel_mat, parent_prefix);
        } else if (has_external_parent && has_external_parent[i] && external_parent_arm_mats) {
            const float *p_arm = external_parent_arm_mats + static_cast<size_t>(i) * 16u;
            mat4_mul(p_arm, meta.rest_rel_mat, parent_prefix);
        } else {
            std::memcpy(parent_prefix, meta.rest_rel_mat, sizeof(float) * 16u);
        }

        const float *ref_basis = (override_basis_mats && has_override_basis && has_override_basis[i])
                                     ? (override_basis_mats + static_cast<size_t>(i) * 16u)
                                     : meta.ref_basis_mat;
        float ref_arm[16];
        mat4_mul(parent_prefix, ref_basis, ref_arm);

        xpbd::Vec3 anim_origin, anim_scale;
        xpbd::Quat anim_q_arm;
        mat4_decompose_trs(ref_arm, anim_origin, anim_q_arm, anim_scale);

        const xpbd::Quat q_w{b.quat_x[bi], b.quat_y[bi], b.quat_z[bi], b.quat_w[bi]};
        const xpbd::Quat sim_q_arm = xpbd::quat_normalize(xpbd::quat_mul(arm_inv_q, q_w));
        const xpbd::Quat final_q_arm = full_inf ? sim_q_arm : xpbd::quat_slerp(anim_q_arm, sim_q_arm, inf);

        xpbd::Vec3 final_origin = anim_origin;
        if (meta.full_transform) {
            const xpbd::Vec3 com_w{b.pos_x[bi], b.pos_y[bi], b.pos_z[bi]};
            const xpbd::Vec3 com_arm = mat4_mul_point(arm_inv_mat, com_w);
            const xpbd::Vec3 local_com{meta.local_com_offset[0], meta.local_com_offset[1], meta.local_com_offset[2]};
            const xpbd::Vec3 sim_head_arm = com_arm - xpbd::quat_rotate(sim_q_arm, local_com);
            final_origin = full_inf ? sim_head_arm : xpbd::lerp(anim_origin, sim_head_arm, inf);
        }

        mat4_compose_trs(final_origin, final_q_arm, anim_scale, dst_written);

        float parent_inv[16];
        mat4_invert_affine(parent_prefix, parent_inv);
        mat4_mul(parent_inv, dst_written, dst_basis);
    }

    return n;
}

static void append_brush_sphere_wire(GizmoVertexWriter &w, const xpbd::Vec3 &center, float radius, int segs, const float col[4]) {
    if (radius <= 1e-4f || col[3] <= 0.0f) {
        return;
    }
    for (int s = 0; s < segs; ++s) {
        const float a0 = (xpbd::kTwoPi * s) / segs;
        const float a1 = (xpbd::kTwoPi * (s + 1)) / segs;
        const float c0 = std::cos(a0) * radius, s0 = std::sin(a0) * radius;
        const float c1 = std::cos(a1) * radius, s1 = std::sin(a1) * radius;
        w.push_seg_pt({center.x + c0, center.y + s0, center.z}, {center.x + c1, center.y + s1, center.z}, col);
        w.push_seg_pt({center.x + c0, center.y, center.z + s0}, {center.x + c1, center.y, center.z + s1}, col);
        w.push_seg_pt({center.x, center.y + c0, center.z + s0}, {center.x, center.y + c1, center.z + s1}, col);
    }
}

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
) {
    if (!handle || !out_pos_xyz || !out_rgba_4 || max_verts <= 0) {
        return 0;
    }

    GizmoVertexWriter w;
    w.pos = out_pos_xyz;
    w.rgba = out_rgba_4;
    w.max_verts = max_verts;
    w.count = 0;

    const xpbd::RigidBodySoA &b = handle->solver.get_bodies();
    const int32_t n = std::min(body_count, b.active_count);
    const xpbd::Vec3 y_up{0.0f, 1.0f, 0.0f};

    // 1. Bodies
    if (body_rgba_4 && n > 0) {
        for (int32_t i = 0; i < n; ++i) {
            const float *col = body_rgba_4 + static_cast<size_t>(i) * 4u;
            if (col[3] <= 0.0f) {
                continue;
            }
            const xpbd::Vec3 p{b.pos_x[i], b.pos_y[i], b.pos_z[i]};
            const xpbd::Quat q{b.quat_x[i], b.quat_y[i], b.quat_z[i], b.quat_w[i]};
            const int32_t st = b.shape_type[i];
            float xf[16];

            if (st == static_cast<int32_t>(xpbd::BodyShapeType::SHAPE_SPHERE)) {
                mat4_from_pos_quat(p, q, xf);
                append_sphere_wire(w, xf, b.shape_radius[i], 10, col);
            } else if (st == static_cast<int32_t>(xpbd::BodyShapeType::SHAPE_BOX)) {
                const xpbd::Quat sq{b.shape_qx[i], b.shape_qy[i], b.shape_qz[i], b.shape_qw[i]};
                mat4_from_pos_quat(p, xpbd::quat_normalize(xpbd::quat_mul(q, sq)), xf);
                append_box_wire(w, xf, {b.box_hx[i], b.box_hy[i], b.box_hz[i]}, col);
            } else if (st == static_cast<int32_t>(xpbd::BodyShapeType::SHAPE_ROUNDED_BOX)) {
                const xpbd::Quat sq{b.shape_qx[i], b.shape_qy[i], b.shape_qz[i], b.shape_qw[i]};
                mat4_from_pos_quat(p, xpbd::quat_normalize(xpbd::quat_mul(q, sq)), xf);
                append_rounded_box_wire(w, xf, {b.box_hx[i], b.box_hy[i], b.box_hz[i]}, b.shape_corner_radius[i], 2, col);
            } else {
                const xpbd::Vec3 ax{b.shape_axis_x[i], b.shape_axis_y[i], b.shape_axis_z[i]};
                const xpbd::Quat qf = xpbd::quat_normalize(xpbd::quat_mul(q, xpbd::quat_from_to(y_up, ax)));
                mat4_from_pos_quat(p, qf, xf);
                // Pass total length = 2 * (half_length + radius) so append_capsule_wire does not double-subtract radius
                append_capsule_wire(w, xf, b.shape_radius[i], (b.shape_half_length[i] + b.shape_radius[i]) * 2.0f, 10, col);
            }
        }
    }

    // 2. Neighbor links (with optional local side-edge anchors)
    if (link_pair_indices && link_count > 0 && link_rgba && link_rgba[3] > 0.0f) {
        for (int32_t li = 0; li < link_count; ++li) {
            const int32_t ia = link_pair_indices[li * 2 + 0];
            const int32_t ib = link_pair_indices[li * 2 + 1];
            if (ia < 0 || ib < 0 || ia >= b.active_count || ib >= b.active_count) {
                continue;
            }
            xpbd::Vec3 pa{b.pos_x[ia], b.pos_y[ia], b.pos_z[ia]};
            xpbd::Vec3 pb{b.pos_x[ib], b.pos_y[ib], b.pos_z[ib]};
            if (link_local_anchors_ab) {
                const float *la = link_local_anchors_ab + static_cast<size_t>(li) * 6u;
                const xpbd::Quat qa{b.quat_x[ia], b.quat_y[ia], b.quat_z[ia], b.quat_w[ia]};
                const xpbd::Quat qb{b.quat_x[ib], b.quat_y[ib], b.quat_z[ib], b.quat_w[ib]};
                pa = pa + xpbd::quat_rotate(qa, {la[0], la[1], la[2]});
                pb = pb + xpbd::quat_rotate(qb, {la[3], la[4], la[5]});
            }
            w.push_seg_pt(pa, pb, link_rgba);
        }
    }

    // 3. Colliders
    if (colliders && collider_count > 0) {
        for (int32_t ci = 0; ci < collider_count; ++ci) {
            const XpbdGizmoColliderVisual &cv = colliders[ci];
            if (cv.rgba[3] <= 0.0f) {
                continue;
            }
            if (cv.shape_type == XPBD_COL_SPHERE) {
                append_sphere_wire(w, cv.xf_mat, cv.radius, 14, cv.rgba);
            } else if (cv.shape_type == XPBD_COL_CAPSULE) {
                append_capsule_wire(w, cv.xf_mat, cv.radius, cv.height, 12, cv.rgba);
            } else if (cv.shape_type == XPBD_COL_BOX) {
                append_box_wire(w, cv.xf_mat, {cv.box_size[0] * 0.5f, cv.box_size[1] * 0.5f, cv.box_size[2] * 0.5f}, cv.rgba);
            } else if (cv.shape_type == XPBD_COL_ROUNDED_BOX) {
                append_rounded_box_wire(
                    w, cv.xf_mat,
                    {cv.box_size[0] * 0.5f, cv.box_size[1] * 0.5f, cv.box_size[2] * 0.5f},
                    cv.corner_radius, 2, cv.rgba
                );
            } else if (cv.shape_type == XPBD_COL_PLANE) {
                append_plane_grid_wire(w, cv.xf_mat, 0.8f, cv.rgba);
            }
        }
    }

    // 4. Contacts
    if (show_contacts && contact_rgba && contact_rgba[3] > 0.0f) {
        const auto &contacts = handle->solver.get_last_contacts();
        const size_t c_max = std::min<size_t>(contacts.size(), 512u);
        for (size_t ci = 0; ci < c_max; ++ci) {
            const xpbd::ContactRecord &rec = contacts[ci];
            w.push_seg_pt(rec.world_point_b, rec.world_point_b + rec.normal * 0.10f, contact_rgba);
        }
    }

    // 5. Interactive Grab lines (all active grab bodies) + crosshair + soft brush sphere
    const bool draw_active_grab = (show_grab != 0) && handle->solver.is_grab_active();
    const bool draw_hover_brush = (show_grab == 2) && grab_target_xyz && (grab_brush_radius > 1e-4f);
    if ((draw_active_grab || draw_hover_brush) && grab_rgba && grab_rgba[3] > 0.0f) {
        if (draw_active_grab) {
            const auto &grabs = handle->solver.get_grabs();
            for (const xpbd::GrabConstraint &g : grabs) {
                if (!g.active || g.body_idx < 0 || g.body_idx >= b.active_count) {
                    continue;
                }
                const int32_t bi = g.body_idx;
                const xpbd::Vec3 bp{b.pos_x[bi], b.pos_y[bi], b.pos_z[bi]};
                const xpbd::Quat bq{b.quat_x[bi], b.quat_y[bi], b.quat_z[bi], b.quat_w[bi]};
                const xpbd::Vec3 ga = bp + xpbd::quat_rotate(bq, g.local_anchor);
                w.push_seg_pt(ga, g.world_target, grab_rgba);
            }
        } else if (!handle->solver.get_effectors().empty()) {
            const auto &effs = handle->solver.get_effectors();
            for (const xpbd::EffectorDesc &e : effs) {
                if (e.mode == xpbd::EFF_FREE || e.body_idx < 0 || e.body_idx >= b.active_count) {
                    continue;
                }
                const int32_t bi = e.body_idx;
                const xpbd::Vec3 bp{b.pos_x[bi], b.pos_y[bi], b.pos_z[bi]};
                const xpbd::Quat bq{b.quat_x[bi], b.quat_y[bi], b.quat_z[bi], b.quat_w[bi]};
                const xpbd::Vec3 ga = bp + xpbd::quat_rotate(bq, e.local_anchor);
                w.push_seg_pt(ga, e.target_pos, grab_rgba);
            }
        }
        if (grab_target_xyz) {
            const xpbd::Vec3 gt = to_vec3(grab_target_xyz);
            constexpr float cs = 0.03f;
            w.push_seg_pt({gt.x - cs, gt.y, gt.z}, {gt.x + cs, gt.y, gt.z}, grab_rgba);
            w.push_seg_pt({gt.x, gt.y - cs, gt.z}, {gt.x, gt.y + cs, gt.z}, grab_rgba);
            w.push_seg_pt({gt.x, gt.y, gt.z - cs}, {gt.x, gt.y, gt.z + cs}, grab_rgba);
            if (grab_brush_radius > 1e-4f) {
                const float brush_rgba[4] = {grab_rgba[0], grab_rgba[1], grab_rgba[2], grab_rgba[3] * 0.45f};
                append_brush_sphere_wire(w, gt, grab_brush_radius, 20, brush_rgba);
            }
        }
    }

    return w.count;
}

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
) {
    return xpbd_solver_build_gizmo_lines_ex(
        handle,
        body_count,
        body_rgba_4,
        colliders,
        collider_count,
        link_pair_indices,
        nullptr,
        link_count,
        link_rgba,
        show_contacts,
        contact_rgba,
        show_grab,
        grab_target_xyz,
        grab_rgba,
        0.0f,
        max_verts,
        out_pos_xyz,
        out_rgba_4
    );
}

/* ============================================================================
 * v5: Advanced Topology-Adaptive XPBD Cloth Solver C-API
 * ============================================================================ */

namespace {

inline void cloth_settings_to_c(const xpbd::ClothSimSettings &in, XpbdClothSimSettings *out) {
    if (!out) return;
    out->substeps = in.substeps;
    out->solver_iterations = in.solver_iterations;
    out->max_delta = in.max_delta;
    write_vec3(out->gravity, in.gravity);
    write_vec3(out->wind_direction, in.wind_direction);
    out->wind_strength = in.wind_strength;
    out->wind_turbulence = in.wind_turbulence;
    out->wind_frequency = in.wind_frequency;
    out->damping = in.damping;
    out->aero_drag = in.aero_drag;
    out->aero_lift = in.aero_lift;
    out->gravity_scale = in.gravity_scale;
    out->wind_scale = in.wind_scale;
    out->max_velocity = in.max_velocity;
    out->collision_thickness = in.collision_thickness;
    out->friction = in.friction;
    out->collision_mask = in.collision_mask;
    out->enable_self_collision = in.enable_self_collision;
    out->self_collision_radius = in.self_collision_radius;
    out->self_collision_compliance = in.self_collision_compliance;
    out->global_stretch_compliance = in.global_stretch_compliance;
    out->global_compress_compliance = in.global_compress_compliance;
    out->global_bend_compliance = in.global_bend_compliance;
    out->shape_retention_scale = in.shape_retention_scale;
    out->backstop_scale = in.backstop_scale;
}

inline xpbd::ClothSimSettings cloth_settings_from_c(const XpbdClothSimSettings *in) {
    xpbd::ClothSimSettings s;
    if (!in) return s;
    s.substeps = in->substeps;
    s.solver_iterations = in->solver_iterations;
    s.max_delta = in->max_delta;
    s.gravity = to_vec3(in->gravity);
    s.wind_direction = to_vec3(in->wind_direction);
    s.wind_strength = in->wind_strength;
    s.wind_turbulence = in->wind_turbulence;
    s.wind_frequency = in->wind_frequency;
    s.damping = in->damping;
    s.aero_drag = in->aero_drag;
    s.aero_lift = in->aero_lift;
    s.gravity_scale = in->gravity_scale;
    s.wind_scale = in->wind_scale;
    s.max_velocity = in->max_velocity;
    s.collision_thickness = in->collision_thickness;
    s.friction = in->friction;
    s.collision_mask = in->collision_mask;
    s.enable_self_collision = in->enable_self_collision;
    s.self_collision_radius = in->self_collision_radius;
    s.self_collision_compliance = in->self_collision_compliance;
    s.global_stretch_compliance = in->global_stretch_compliance;
    s.global_compress_compliance = in->global_compress_compliance;
    s.global_bend_compliance = in->global_bend_compliance;
    s.shape_retention_scale = in->shape_retention_scale;
    s.backstop_scale = in->backstop_scale;
    return s;
}

} // namespace

XPBD_CAPI_API void xpbd_cloth_default_settings(XpbdClothSimSettings *out_settings) {
    xpbd::ClothSimSettings def;
    cloth_settings_to_c(def, out_settings);
}

XPBD_CAPI_API XpbdClothHandle xpbd_cloth_create(void) {
    return new (std::nothrow) XpbdClothOpaque();
}

XPBD_CAPI_API void xpbd_cloth_destroy(XpbdClothHandle handle) {
    if (handle) {
        auto worlds = handle->attached_worlds;
        for (XpbdWorldOpaque *w : worlds) {
            if (w) {
                w->world.detach_cloth_solver(&handle->solver);
                w->attached_cloths.erase(
                    std::remove(w->attached_cloths.begin(), w->attached_cloths.end(), handle),
                    w->attached_cloths.end()
                );
            }
        }
        handle->attached_worlds.clear();
        delete handle;
    }
}

XPBD_CAPI_API void xpbd_cloth_clear(XpbdClothHandle handle) {
    if (handle) handle->solver.clear();
}

XPBD_CAPI_API void xpbd_cloth_set_settings(XpbdClothHandle handle, const XpbdClothSimSettings *settings) {
    if (handle && settings) {
        handle->solver.set_settings(cloth_settings_from_c(settings));
    }
}

XPBD_CAPI_API void xpbd_cloth_get_stats(XpbdClothHandle handle, XpbdClothSimStats *out_stats) {
    if (!handle || !out_stats) return;
    const auto &st = handle->solver.get_stats();
    out_stats->particle_count = st.particle_count;
    out_stats->stretch_count = st.stretch_count;
    out_stats->bend_count = st.bend_count;
    out_stats->tether_count = st.tether_count;
    out_stats->active_contacts = st.active_contacts;
    out_stats->active_self_contacts = st.active_self_contacts;
    out_stats->substeps_executed = st.substeps_executed;
    out_stats->_pad = 0;
    out_stats->step_us = st.step_us;
    out_stats->integrate_us = st.integrate_us;
    out_stats->constraints_us = st.constraints_us;
    out_stats->collision_us = st.collision_us;
    out_stats->deform_us = st.deform_us;
}

XPBD_CAPI_API void xpbd_cloth_set_particles(
    XpbdClothHandle handle,
    int32_t count,
    const float *pos_xyz,
    const float *inv_mass,
    const float *retention_comp,
    const float *backstop_dist,
    const float *backstop_inward,
    const int32_t *shell_id
) {
    if (handle) {
        handle->solver.set_particles(
            count, pos_xyz, inv_mass, retention_comp, backstop_dist, backstop_inward, shell_id
        );
    }
}

XPBD_CAPI_API void xpbd_cloth_set_triangles(
    XpbdClothHandle handle,
    const int32_t *tri_indices_3,
    int32_t tri_count
) {
    if (handle) {
        handle->solver.set_triangles(tri_indices_3, tri_count);
    }
}

XPBD_CAPI_API void xpbd_cloth_set_stretch_constraints(
    XpbdClothHandle handle,
    const int32_t *pairs_2,
    const float *rest_lens,
    const float *stretch_comps,
    const float *compress_comps,
    int32_t count
) {
    if (!handle) return;
    if (!pairs_2 || count <= 0) {
        handle->solver.set_stretch_constraints(nullptr, 0);
        return;
    }
    std::vector<xpbd::ClothStretchDesc> vec(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        vec[i].a = pairs_2[i * 2 + 0];
        vec[i].b = pairs_2[i * 2 + 1];
        vec[i].rest_length = rest_lens ? rest_lens[i] : 0.05f;
        vec[i].stretch_compliance = stretch_comps ? stretch_comps[i] : -1.0f;
        vec[i].compress_compliance = compress_comps ? compress_comps[i] : -1.0f;
    }
    handle->solver.set_stretch_constraints(vec.data(), count);
}

XPBD_CAPI_API void xpbd_cloth_set_bend_constraints(
    XpbdClothHandle handle,
    const int32_t *quads_4,
    const float *rest_angles,
    const float *comps,
    int32_t count
) {
    if (!handle) return;
    if (!quads_4 || count <= 0) {
        handle->solver.set_bend_constraints(nullptr, 0);
        return;
    }
    std::vector<xpbd::ClothBendDesc> vec(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        vec[i].p0 = quads_4[i * 4 + 0];
        vec[i].p1 = quads_4[i * 4 + 1];
        vec[i].p2 = quads_4[i * 4 + 2];
        vec[i].p3 = quads_4[i * 4 + 3];
        vec[i].rest_angle = rest_angles ? rest_angles[i] : -100.0f;
        vec[i].compliance = comps ? comps[i] : -1.0f;
    }
    handle->solver.set_bend_constraints(vec.data(), count);
}

XPBD_CAPI_API void xpbd_cloth_set_tether_constraints(
    XpbdClothHandle handle,
    const int32_t *pairs_2,
    const float *max_dists,
    const float *comps,
    int32_t count
) {
    if (!handle) return;
    if (!pairs_2 || count <= 0) {
        handle->solver.set_tether_constraints(nullptr, 0);
        return;
    }
    std::vector<xpbd::ClothTetherDesc> vec(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        vec[i].anchor = pairs_2[i * 2 + 0];
        vec[i].particle = pairs_2[i * 2 + 1];
        vec[i].max_dist = max_dists ? max_dists[i] : 0.1f;
        vec[i].compliance = comps ? comps[i] : 0.0002f;
    }
    handle->solver.set_tether_constraints(vec.data(), count);
}

XPBD_CAPI_API void xpbd_cloth_set_bind_records(
    XpbdClothHandle handle,
    const XpbdClothBindRecord *records,
    int32_t count
) {
    if (!handle) return;
    if (!records || count <= 0) {
        handle->solver.set_bind_records(nullptr, 0);
        return;
    }
    std::vector<xpbd::ClothBindRecord> vec(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        vec[i].v0 = records[i].v0;
        vec[i].v1 = records[i].v1;
        vec[i].v2 = records[i].v2;
        vec[i].bary_u = records[i].bary_u;
        vec[i].bary_v = records[i].bary_v;
        vec[i].bary_w = records[i].bary_w;
        vec[i].rest_offset[0] = records[i].rest_offset[0];
        vec[i].rest_offset[1] = records[i].rest_offset[1];
        vec[i].rest_offset[2] = records[i].rest_offset[2];
        vec[i].blend_weight = records[i].blend_weight;
    }
    handle->solver.set_bind_records(vec.data(), count);
}

XPBD_CAPI_API void xpbd_cloth_compile_topology(XpbdClothHandle handle) {
    if (handle) handle->solver.compile_topology();
}

XPBD_CAPI_API void xpbd_cloth_update_stretch_compliances(
    XpbdClothHandle handle,
    const float *stretch_comps,
    const float *compress_comps,
    int32_t count
) {
    if (handle) handle->solver.update_stretch_compliances(stretch_comps, compress_comps, count);
}

XPBD_CAPI_API void xpbd_cloth_update_bend_compliances(
    XpbdClothHandle handle,
    const float *comps,
    int32_t count
) {
    if (handle) handle->solver.update_bend_compliances(comps, count);
}

XPBD_CAPI_API void xpbd_cloth_update_tether_params(
    XpbdClothHandle handle,
    const float *max_dists,
    const float *comps,
    int32_t count
) {
    if (handle) handle->solver.update_tether_params(max_dists, comps, count);
}

XPBD_CAPI_API void xpbd_cloth_update_particle_limits(
    XpbdClothHandle handle,
    const float *retention_comp,
    const float *backstop_dist,
    const float *backstop_inward,
    int32_t count
) {
    if (handle) handle->solver.update_particle_limits(retention_comp, backstop_dist, backstop_inward, count);
}

XPBD_CAPI_API void xpbd_cloth_set_particle_positions_preserve(
    XpbdClothHandle handle,
    const float *pos_xyz,
    int32_t count,
    float vel_damp
) {
    if (handle) handle->solver.set_particle_positions_preserve(pos_xyz, count, vel_damp);
}

XPBD_CAPI_API void xpbd_cloth_set_reference_targets_bulk(
    XpbdClothHandle handle,
    const float *pos_xyz,
    const float *normal_xyz,
    int32_t count
) {
    if (handle) {
        handle->solver.set_reference_targets_bulk(pos_xyz, normal_xyz, count);
    }
}

XPBD_CAPI_API void xpbd_cloth_snap_to_targets(XpbdClothHandle handle) {
    if (handle) handle->solver.snap_to_targets();
}

XPBD_CAPI_API void xpbd_cloth_translate_dynamic(XpbdClothHandle handle, const float delta_xyz[3]) {
    if (handle && delta_xyz) {
        handle->solver.translate_dynamic(to_vec3(delta_xyz));
    }
}

XPBD_CAPI_API void xpbd_cloth_set_colliders(
    XpbdClothHandle handle,
    const XpbdColliderData *colliders,
    int32_t count
) {
    if (!handle) return;
    if (!colliders || count <= 0) {
        handle->solver.set_colliders_raw(nullptr, 0);
        return;
    }
    handle->col_scratch.resize(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const auto &in = colliders[i];
        auto &out = handle->col_scratch[static_cast<size_t>(i)];
        out.shape_type = static_cast<xpbd::ColliderShapeType>(in.shape_type);
        out.pos = to_vec3(in.pos);
        out.quat = to_quat(in.quat);
        out.vel = to_vec3(in.vel);
        out.radius = in.radius;
        out.half_height = in.half_height;
        out.half_extents = to_vec3(in.half_extents);
        out.corner_radius = in.corner_radius;
        out.collision_layer = in.collision_layer;
        out.friction = in.friction;
        out.restitution = in.restitution;
        out.inverted = (in.inverted != 0);
        out.enabled = (in.enabled != 0);
    }
    handle->solver.set_colliders_raw(handle->col_scratch.data(), count);
}

XPBD_CAPI_API void xpbd_cloth_set_grab_multi(
    XpbdClothHandle handle,
    int32_t count,
    const int32_t *particle_indices,
    const float *world_targets_xyz,
    const float *compliances,
    const float *dampings
) {
    if (!handle || !particle_indices || !world_targets_xyz || count <= 0) {
        if (handle) handle->solver.clear_grab();
        return;
    }
    handle->grab_scratch.resize(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        auto &g = handle->grab_scratch[static_cast<size_t>(i)];
        g.particle_idx = particle_indices[i];
        g.world_target = to_vec3(world_targets_xyz + i * 3);
        g.compliance = compliances ? compliances[i] : 0.0005f;
        g.damping = dampings ? dampings[i] : 8.0f;
        g.lambda = 0.0f;
    }
    handle->solver.set_grab_multi(handle->grab_scratch);
}

XPBD_CAPI_API void xpbd_cloth_update_grab_targets_multi(
    XpbdClothHandle handle,
    int32_t count,
    const float *world_targets_xyz
) {
    if (!handle || !world_targets_xyz || count <= 0) return;
    handle->vec3_scratch.resize(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        handle->vec3_scratch[static_cast<size_t>(i)] = to_vec3(world_targets_xyz + i * 3);
    }
    handle->solver.update_grab_targets_multi(handle->vec3_scratch.data(), count);
}

XPBD_CAPI_API void xpbd_cloth_clear_grab(XpbdClothHandle handle) {
    if (handle) handle->solver.clear_grab();
}

XPBD_CAPI_API void xpbd_cloth_step(XpbdClothHandle handle, float delta_time) {
    if (handle) handle->solver.step(delta_time);
}

XPBD_CAPI_API int32_t xpbd_cloth_get_particle_count(XpbdClothHandle handle) {
    return handle ? handle->solver.get_particle_count() : 0;
}

XPBD_CAPI_API int32_t xpbd_cloth_get_particle_positions(
    XpbdClothHandle handle,
    float *out_pos_xyz,
    int32_t max_count
) {
    return handle ? handle->solver.get_particle_positions(out_pos_xyz, max_count) : 0;
}

XPBD_CAPI_API int32_t xpbd_cloth_deform_render_mesh(
    XpbdClothHandle handle,
    const float world_to_local_mat4[16],
    float *out_local_pos_xyz,
    int32_t max_verts
) {
    return handle ? handle->solver.deform_render_mesh(world_to_local_mat4, out_local_pos_xyz, max_verts) : 0;
}

XPBD_CAPI_API void xpbd_cloth_remesh_default_params(XpbdClothRemeshParams *out_params) {
    if (!out_params) return;
    xpbd::ClothRemeshParams d;
    out_params->target_spacing = d.target_spacing;
    out_params->target_verts = d.target_verts;
    out_params->crease_angle_deg = d.crease_angle_deg;
    out_params->crease_detect_scale = d.crease_detect_scale;
    out_params->min_chain_edges = d.min_chain_edges;
    out_params->remesh_iterations = d.remesh_iterations;
}

XPBD_CAPI_API XpbdClothRemeshHandle xpbd_cloth_remesh_build(
    const float *in_verts_xyz,
    int32_t vert_count,
    const int32_t *in_tris_3,
    int32_t tri_count,
    const XpbdClothRemeshParams *params
) {
    xpbd::ClothRemeshParams rp;
    if (params) {
        rp.target_spacing = params->target_spacing;
        rp.target_verts = params->target_verts;
        rp.crease_angle_deg = params->crease_angle_deg;
        rp.crease_detect_scale = params->crease_detect_scale;
        rp.min_chain_edges = params->min_chain_edges;
        rp.remesh_iterations = params->remesh_iterations;
    }
    auto *h = new (std::nothrow) XpbdClothRemeshOpaque();
    if (!h) return nullptr;
    h->result = xpbd::remesh_uniform_cloth_surface(in_verts_xyz, vert_count, in_tris_3, tri_count, rp);
    return h;
}

XPBD_CAPI_API void xpbd_cloth_remesh_get_counts(
    XpbdClothRemeshHandle handle,
    int32_t *out_vert_count,
    int32_t *out_tri_count,
    int32_t *out_edge_count
) {
    if (!handle) {
        if (out_vert_count) *out_vert_count = 0;
        if (out_tri_count) *out_tri_count = 0;
        if (out_edge_count) *out_edge_count = 0;
        return;
    }
    if (out_vert_count) *out_vert_count = handle->result.stats.vert_count;
    if (out_tri_count) *out_tri_count = handle->result.stats.tri_count;
    if (out_edge_count) *out_edge_count = handle->result.stats.edge_count;
}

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
) {
    if (!handle) return 0;
    const auto &r = handle->result;
    if (out_verts_xyz && max_verts > 0 && !r.verts_xyz.empty()) {
        const int32_t nv = std::min(max_verts, r.stats.vert_count);
        std::memcpy(out_verts_xyz, r.verts_xyz.data(), static_cast<size_t>(nv) * 3u * sizeof(float));
    }
    if (out_tris_3 && max_tris > 0 && !r.tris.empty()) {
        const int32_t nt = std::min(max_tris, r.stats.tri_count);
        std::memcpy(out_tris_3, r.tris.data(), static_cast<size_t>(nt) * 3u * sizeof(int32_t));
    }
    if (max_edges > 0 && r.stats.edge_count > 0) {
        const int32_t ne = std::min(max_edges, r.stats.edge_count);
        if (out_edges_2 && !r.edges.empty()) {
            std::memcpy(out_edges_2, r.edges.data(), static_cast<size_t>(ne) * 2u * sizeof(int32_t));
        }
        if (out_edge_tags && !r.edge_tags.empty()) {
            std::memcpy(out_edge_tags, r.edge_tags.data(), static_cast<size_t>(ne) * sizeof(int32_t));
        }
        if (out_edge_fold_angles && !r.edge_fold_angles.empty()) {
            std::memcpy(out_edge_fold_angles, r.edge_fold_angles.data(), static_cast<size_t>(ne) * sizeof(float));
        }
    }
    return 1;
}

XPBD_CAPI_API void xpbd_cloth_remesh_get_stats(
    XpbdClothRemeshHandle handle,
    XpbdClothRemeshStats *out_stats
) {
    if (!out_stats) return;
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (!handle) return;
    const auto &s = handle->result.stats;
    out_stats->vert_count = s.vert_count;
    out_stats->tri_count = s.tri_count;
    out_stats->edge_count = s.edge_count;
    out_stats->mountain_crease_count = s.mountain_crease_count;
    out_stats->valley_crease_count = s.valley_crease_count;
    out_stats->panel_edge_count = s.panel_edge_count;
    out_stats->target_spacing = s.target_spacing;
    out_stats->edge_min = s.edge_min;
    out_stats->edge_p10 = s.edge_p10;
    out_stats->edge_median = s.edge_median;
    out_stats->edge_p90 = s.edge_p90;
    out_stats->edge_max = s.edge_max;
    out_stats->aspect_ratio_median = s.aspect_ratio_median;
    out_stats->max_proj_err = s.max_proj_err;
}

XPBD_CAPI_API void xpbd_cloth_remesh_destroy(XpbdClothRemeshHandle handle) {
    delete handle;
}

/* ============================================================================
 * v8: Unified FBIK / CoM / AutoPhysics & Global Multi-Domain Solver World C-API
 * ============================================================================ */

namespace {

inline xpbd::GlobalWorldCouplingConfig coupling_from_c(const XpbdGlobalWorldCouplingConfig *in) {
    xpbd::GlobalWorldCouplingConfig cfg;
    if (!in) return cfg;
    cfg.lockstep_substeps = in->lockstep_substeps;
    cfg.enable_shared_colliders = in->enable_shared_colliders;
    cfg.enable_global_forces = in->enable_global_forces;
    cfg.enable_body_to_cloth = in->enable_body_to_cloth;
    cfg.enable_cloth_to_body = in->enable_cloth_to_body;
    cfg.cloth_to_body_strength = in->cloth_to_body_strength;
    cfg.enable_fbik_to_bone_colliders = in->enable_fbik_to_bone_colliders;
    cfg.fbik_collider_layer = in->fbik_collider_layer;
    return cfg;
}

inline void coupling_to_c(const xpbd::GlobalWorldCouplingConfig &in, XpbdGlobalWorldCouplingConfig *out) {
    if (!out) return;
    out->lockstep_substeps = in.lockstep_substeps;
    out->enable_shared_colliders = in.enable_shared_colliders;
    out->enable_global_forces = in.enable_global_forces;
    out->enable_body_to_cloth = in.enable_body_to_cloth;
    out->enable_cloth_to_body = in.enable_cloth_to_body;
    out->cloth_to_body_strength = in.cloth_to_body_strength;
    out->enable_fbik_to_bone_colliders = in.enable_fbik_to_bone_colliders;
    out->fbik_collider_layer = in.fbik_collider_layer;
}

inline xpbd::GlobalRigidAttachDesc rigid_attach_from_c(const XpbdGlobalRigidAttachDesc *in) {
    xpbd::GlobalRigidAttachDesc d;
    if (!in) return d;
    d.kind = static_cast<xpbd::GlobalDomainKind>(in->kind);
    d.enabled = in->enabled;
    d.step_in_world = in->step_in_world;
    d.export_colliders_to_cloth = in->export_colliders_to_cloth;
    d.export_colliders_to_bone = in->export_colliders_to_bone;
    d.export_collider_layer = in->export_collider_layer;
    d.export_dynamic_only = in->export_dynamic_only;
    d.collider_radius_scale = in->collider_radius_scale;
    d.receive_shared_colliders = in->receive_shared_colliders;
    d.receive_global_forces = in->receive_global_forces;
    return d;
}

inline xpbd::GlobalClothAttachDesc cloth_attach_from_c(const XpbdGlobalClothAttachDesc *in) {
    xpbd::GlobalClothAttachDesc d;
    if (!in) return d;
    d.enabled = in->enabled;
    d.step_in_world = in->step_in_world;
    d.receive_shared_colliders = in->receive_shared_colliders;
    d.receive_body_colliders = in->receive_body_colliders;
    d.receive_global_forces = in->receive_global_forces;
    d.feedback_to_bodies = in->feedback_to_bodies;
    d.feedback_strength = in->feedback_strength;
    return d;
}

inline void com_telemetry_to_c(const xpbd::ComTelemetry &src, XpbdComTelemetry *dst) {
    if (!dst) return;
    std::memcpy(dst->com_pos, src.com_pos, sizeof(src.com_pos));
    std::memcpy(dst->com_vel, src.com_vel, sizeof(src.com_vel));
    std::memcpy(dst->ground_proj, src.ground_proj, sizeof(src.ground_proj));
    dst->total_mass = src.total_mass;
    std::memcpy(dst->linear_momentum, src.linear_momentum, sizeof(src.linear_momentum));
    std::memcpy(dst->angular_momentum, src.angular_momentum, sizeof(src.angular_momentum));
    std::memcpy(dst->support_center, src.support_center, sizeof(src.support_center));
    dst->balance_margin = src.balance_margin;
    dst->is_balanced = src.is_balanced;
    dst->fulcrum_count = src.fulcrum_count;
}

} // namespace

XPBD_CAPI_API void xpbd_default_fbik_params(XpbdFbikSolveParams *out_params) {
    if (!out_params) return;
    xpbd::FbikSolveParams p;
    out_params->iterations = p.iterations;
    out_params->virtual_dt = p.virtual_dt;
    out_params->enable_floor = p.enable_floor;
    out_params->floor_z = p.floor_z;
    out_params->enable_balance = p.enable_balance;
    out_params->balance_compliance = p.balance_compliance;
    out_params->enable_colliders = p.enable_colliders;
    out_params->enable_self_collision = p.enable_self_collision;
    out_params->enable_pose_drives = p.enable_pose_drives;
}

XPBD_CAPI_API void xpbd_default_autophysics_params(XpbdAutoPhysicsClipParams *out_params) {
    if (!out_params) return;
    xpbd::AutoPhysicsClipParams p;
    out_params->frame_count = p.frame_count;
    out_params->fps = p.fps;
    out_params->gravity[0] = p.gravity[0];
    out_params->gravity[1] = p.gravity[1];
    out_params->gravity[2] = p.gravity[2];
    out_params->floor_z = p.floor_z;
    out_params->pose_stiffness = p.pose_stiffness;
    out_params->overlap_amount = p.overlap_amount;
    out_params->balance_weight = p.balance_weight;
    out_params->enable_ballistic_lock = p.enable_ballistic_lock;
    out_params->enable_angular_momentum = p.enable_angular_momentum;
    out_params->enable_floor = p.enable_floor;
    out_params->substeps = p.substeps;
    out_params->solver_iterations = p.solver_iterations;
}

XPBD_CAPI_API void xpbd_solver_set_body_mobility(XpbdSolverHandle handle, int32_t body_idx, float weight) {
    if (handle) {
        handle->solver.set_body_mobility(body_idx, weight);
    }
}

XPBD_CAPI_API void xpbd_solver_set_body_mobility_bulk(
    XpbdSolverHandle handle,
    int32_t count,
    const int32_t *body_indices,
    const float *weights
) {
    if (!handle || !body_indices || !weights || count <= 0) return;
    for (int32_t i = 0; i < count; ++i) {
        handle->solver.set_body_mobility(body_indices[i], weights[i]);
    }
}

XPBD_CAPI_API void xpbd_solver_snap_body_poses_bulk(
    XpbdSolverHandle handle,
    int32_t count,
    const float *pos_xyz,
    const float *quat_xyzw
) {
    if (!handle || !pos_xyz || !quat_xyzw || count <= 0) return;
    const int32_t n = std::min(count, handle->solver.get_bodies().active_count);
    for (int32_t i = 0; i < n; ++i) {
        const float *p = pos_xyz + static_cast<size_t>(i) * 3u;
        const float *q = quat_xyzw + static_cast<size_t>(i) * 4u;
        handle->solver.snap_body_pose(i, {p[0], p[1], p[2]}, {q[0], q[1], q[2], q[3]});
    }
}

XPBD_CAPI_API void xpbd_solver_set_pose_drive_compliances_bulk(
    XpbdSolverHandle handle,
    int32_t count,
    const int32_t *drive_indices,
    const float *compliances
) {
    if (!handle || !drive_indices || !compliances || count <= 0) return;
    for (int32_t i = 0; i < count; ++i) {
        handle->solver.set_pose_drive_compliance(drive_indices[i], compliances[i]);
    }
}

XPBD_CAPI_API void xpbd_solver_set_effectors(
    XpbdSolverHandle handle,
    const XpbdEffectorDesc *effectors,
    int32_t count
) {
    if (!handle) return;
    if (!effectors || count <= 0) {
        handle->solver.clear_effectors();
        return;
    }
    handle->eff_scratch.resize(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const XpbdEffectorDesc &src = effectors[i];
        xpbd::EffectorDesc &dst = handle->eff_scratch[static_cast<size_t>(i)];
        dst.body_idx = src.body_idx;
        dst.mode = src.mode;
        dst.local_anchor = to_vec3(src.local_anchor);
        dst.target_pos = to_vec3(src.target_pos);
        dst.target_quat = to_quat(src.target_quat);
        dst.pos_compliance = src.pos_compliance;
        dst.rot_compliance = src.rot_compliance;
        dst.enable_pole = src.enable_pole;
        dst.pole_target = to_vec3(src.pole_target);
        dst.pole_local_axis = to_vec3(src.pole_local_axis);
        dst.pole_compliance = src.pole_compliance;
    }
    handle->solver.set_effectors_raw(handle->eff_scratch.data(), count);
}

XPBD_CAPI_API void xpbd_solver_clear_effectors(XpbdSolverHandle handle) {
    if (handle) handle->solver.clear_effectors();
}

XPBD_CAPI_API void xpbd_solver_set_com_target(
    XpbdSolverHandle handle,
    const XpbdComTargetDesc *com_target
) {
    if (!handle || !com_target) return;
    xpbd::ComTargetDesc ct;
    ct.active = com_target->active;
    ct.target_pos = to_vec3(com_target->target_pos);
    ct.xy_only = com_target->xy_only;
    ct.compliance = com_target->compliance;
    handle->solver.set_com_target(ct);
}

XPBD_CAPI_API void xpbd_solver_clear_com_target(XpbdSolverHandle handle) {
    if (handle) handle->solver.clear_com_target();
}

XPBD_CAPI_API void xpbd_solver_solve_fbik(
    XpbdSolverHandle handle,
    const XpbdFbikSolveParams *params
) {
    if (!handle) return;
    xpbd::FbikSolveParams p;
    if (params) {
        p.iterations = params->iterations;
        p.virtual_dt = params->virtual_dt;
        p.enable_floor = params->enable_floor;
        p.floor_z = params->floor_z;
        p.enable_balance = params->enable_balance;
        p.balance_compliance = params->balance_compliance;
        p.enable_colliders = params->enable_colliders;
        p.enable_self_collision = params->enable_self_collision;
        p.enable_pose_drives = params->enable_pose_drives;
    }
    handle->solver.solve_fbik_quasistatic(p);
}

XPBD_CAPI_API void xpbd_solver_compute_com_telemetry(
    XpbdSolverHandle handle,
    float floor_z,
    XpbdComTelemetry *out_telemetry
) {
    if (!out_telemetry) return;
    std::memset(out_telemetry, 0, sizeof(*out_telemetry));
    if (!handle) return;
    const xpbd::ComTelemetry t = handle->solver.compute_com_telemetry(floor_z);
    com_telemetry_to_c(t, out_telemetry);
}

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
) {
    if (!handle || !params) return;
    xpbd::AutoPhysicsClipParams p;
    p.frame_count = params->frame_count;
    p.fps = params->fps;
    p.gravity[0] = params->gravity[0];
    p.gravity[1] = params->gravity[1];
    p.gravity[2] = params->gravity[2];
    p.floor_z = params->floor_z;
    p.pose_stiffness = params->pose_stiffness;
    p.overlap_amount = params->overlap_amount;
    p.balance_weight = params->balance_weight;
    p.enable_ballistic_lock = params->enable_ballistic_lock;
    p.enable_angular_momentum = params->enable_angular_momentum;
    p.enable_floor = params->enable_floor;
    p.substeps = params->substeps;
    p.solver_iterations = params->solver_iterations;

    std::vector<xpbd::ComTelemetry> tmp_tel;
    if (out_telemetry && p.frame_count > 0) {
        tmp_tel.resize(static_cast<size_t>(p.frame_count));
    }

    handle->solver.solve_autophysics_clip(
        p,
        in_pos_xyz,
        in_quat_xyzw,
        fulcrum_body_indices,
        fulcrum_local_anchors_xyz,
        fulcrum_slot_count,
        in_fulcrum_flags,
        in_body_overlap_weight,
        out_pos_xyz,
        out_quat_xyzw,
        out_telemetry ? tmp_tel.data() : nullptr,
        out_target_com_xyz,
        out_ballistic_mask
    );

    if (out_telemetry && p.frame_count > 0) {
        for (int32_t f = 0; f < p.frame_count; ++f) {
            com_telemetry_to_c(tmp_tel[static_cast<size_t>(f)], &out_telemetry[f]);
        }
    }
}

XPBD_CAPI_API int32_t xpbd_eval_fk_chain_bulk(
    int32_t frame_count,
    int32_t bone_count,
    const int32_t *parent_indices,
    const float *rest_rel_mats_16,
    const float *basis_mats_16,
    const float *arm_world_mats_16,
    float *out_world_mats_16
) {
    if (frame_count <= 0 || bone_count <= 0 || !parent_indices || !rest_rel_mats_16 ||
        !basis_mats_16 || !arm_world_mats_16 || !out_world_mats_16) {
        return 0;
    }

    std::vector<float> arm_mats(static_cast<size_t>(bone_count) * 16u);
    float tmp[16];

    for (int32_t f = 0; f < frame_count; ++f) {
        const float *arm_w = arm_world_mats_16 + static_cast<size_t>(f) * 16u;
        for (int32_t bi = 0; bi < bone_count; ++bi) {
            const int32_t p = parent_indices[bi];
            const float *rr = rest_rel_mats_16 + static_cast<size_t>(bi) * 16u;
            const float *bm = basis_mats_16 + (static_cast<size_t>(f) * static_cast<size_t>(bone_count) + static_cast<size_t>(bi)) * 16u;
            float *dst_arm = arm_mats.data() + static_cast<size_t>(bi) * 16u;
            float *dst_w = out_world_mats_16 + (static_cast<size_t>(f) * static_cast<size_t>(bone_count) + static_cast<size_t>(bi)) * 16u;

            if (p >= 0 && p < bi) {
                const float *p_arm = arm_mats.data() + static_cast<size_t>(p) * 16u;
                mat4_mul(p_arm, rr, tmp);
                mat4_mul(tmp, bm, dst_arm);
            } else {
                mat4_mul(rr, bm, dst_arm);
            }
            mat4_mul(arm_w, dst_arm, dst_w);
        }
    }
    return frame_count * bone_count;
}

XPBD_CAPI_API void xpbd_default_world_coupling_config(XpbdGlobalWorldCouplingConfig *out_cfg) {
    xpbd::GlobalWorldCouplingConfig def;
    coupling_to_c(def, out_cfg);
}

XPBD_CAPI_API void xpbd_default_world_rigid_attach_desc(XpbdGlobalRigidAttachDesc *out_desc) {
    if (!out_desc) return;
    xpbd::GlobalRigidAttachDesc d;
    out_desc->kind = static_cast<int32_t>(d.kind);
    out_desc->enabled = d.enabled;
    out_desc->step_in_world = d.step_in_world;
    out_desc->export_colliders_to_cloth = d.export_colliders_to_cloth;
    out_desc->export_colliders_to_bone = d.export_colliders_to_bone;
    out_desc->export_collider_layer = d.export_collider_layer;
    out_desc->export_dynamic_only = d.export_dynamic_only;
    out_desc->collider_radius_scale = d.collider_radius_scale;
    out_desc->receive_shared_colliders = d.receive_shared_colliders;
    out_desc->receive_global_forces = d.receive_global_forces;
}

XPBD_CAPI_API void xpbd_default_world_cloth_attach_desc(XpbdGlobalClothAttachDesc *out_desc) {
    if (!out_desc) return;
    xpbd::GlobalClothAttachDesc d;
    out_desc->enabled = d.enabled;
    out_desc->step_in_world = d.step_in_world;
    out_desc->receive_shared_colliders = d.receive_shared_colliders;
    out_desc->receive_body_colliders = d.receive_body_colliders;
    out_desc->receive_global_forces = d.receive_global_forces;
    out_desc->feedback_to_bodies = d.feedback_to_bodies;
    out_desc->feedback_strength = d.feedback_strength;
}

XPBD_CAPI_API XpbdWorldHandle xpbd_world_create(void) {
    return new (std::nothrow) XpbdWorldOpaque();
}

XPBD_CAPI_API void xpbd_world_clear(XpbdWorldHandle world) {
    if (!world) return;
    for (XpbdSolverOpaque *s : world->attached_rigids) {
        if (s) {
            s->attached_worlds.erase(
                std::remove(s->attached_worlds.begin(), s->attached_worlds.end(), world),
                s->attached_worlds.end()
            );
        }
    }
    for (XpbdClothOpaque *c : world->attached_cloths) {
        if (c) {
            c->attached_worlds.erase(
                std::remove(c->attached_worlds.begin(), c->attached_worlds.end(), world),
                c->attached_worlds.end()
            );
        }
    }
    world->attached_rigids.clear();
    world->attached_cloths.clear();
    world->world.clear();
}

XPBD_CAPI_API void xpbd_world_destroy(XpbdWorldHandle world) {
    if (world) {
        xpbd_world_clear(world);
        delete world;
    }
}

XPBD_CAPI_API void xpbd_world_set_coupling_config(
    XpbdWorldHandle world,
    const XpbdGlobalWorldCouplingConfig *cfg
) {
    if (world && cfg) {
        world->world.set_coupling_config(coupling_from_c(cfg));
    }
}

XPBD_CAPI_API void xpbd_world_get_coupling_config(
    XpbdWorldHandle world,
    XpbdGlobalWorldCouplingConfig *out_cfg
) {
    if (world && out_cfg) {
        coupling_to_c(world->world.get_coupling_config(), out_cfg);
    }
}

XPBD_CAPI_API void xpbd_world_set_global_forces(
    XpbdWorldHandle world,
    const XpbdGlobalWorldForces *forces
) {
    if (!world || !forces) return;
    xpbd::GlobalWorldForces f;
    f.gravity = to_vec3(forces->gravity);
    f.wind_direction = to_vec3(forces->wind_direction);
    f.wind_strength = forces->wind_strength;
    f.wind_turbulence = forces->wind_turbulence;
    f.wind_frequency = forces->wind_frequency;
    world->world.set_global_forces(f);
}

XPBD_CAPI_API void xpbd_world_set_shared_colliders(
    XpbdWorldHandle world,
    const XpbdColliderData *colliders,
    int32_t count
) {
    if (!world) return;
    if (!colliders || count <= 0) {
        world->world.set_shared_colliders_raw(nullptr, 0);
        return;
    }
    world->col_scratch.resize(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const auto &src = colliders[i];
        auto &dst = world->col_scratch[static_cast<size_t>(i)];
        dst.shape_type = static_cast<xpbd::ColliderShapeType>(src.shape_type);
        dst.pos = to_vec3(src.pos);
        dst.quat = to_quat(src.quat);
        dst.vel = to_vec3(src.vel);
        dst.radius = src.radius;
        dst.half_height = src.half_height;
        dst.half_extents = to_vec3(src.half_extents);
        dst.corner_radius = src.corner_radius;
        dst.collision_layer = src.collision_layer;
        dst.friction = src.friction;
        dst.restitution = src.restitution;
        dst.inverted = (src.inverted != 0);
        dst.enabled = (src.enabled != 0);
    }
    world->world.set_shared_colliders_raw(world->col_scratch.data(), count);
}

XPBD_CAPI_API int32_t xpbd_world_attach_rigid_solver(
    XpbdWorldHandle world,
    XpbdSolverHandle solver,
    const XpbdGlobalRigidAttachDesc *desc
) {
    if (!world || !solver) return -1;
    const int32_t id = world->world.attach_rigid_solver(&solver->solver, rigid_attach_from_c(desc));
    if (id >= 0) {
        if (std::find(world->attached_rigids.begin(), world->attached_rigids.end(), solver) == world->attached_rigids.end()) {
            world->attached_rigids.push_back(solver);
        }
        if (std::find(solver->attached_worlds.begin(), solver->attached_worlds.end(), world) == solver->attached_worlds.end()) {
            solver->attached_worlds.push_back(world);
        }
    }
    return id;
}

XPBD_CAPI_API int32_t xpbd_world_update_rigid_domain(
    XpbdWorldHandle world,
    int32_t domain_id,
    const XpbdGlobalRigidAttachDesc *desc
) {
    if (!world || !desc) return 0;
    return world->world.update_rigid_domain(domain_id, rigid_attach_from_c(desc)) ? 1 : 0;
}

XPBD_CAPI_API int32_t xpbd_world_detach_rigid_solver(
    XpbdWorldHandle world,
    XpbdSolverHandle solver
) {
    if (!world || !solver) return 0;
    const bool ok = world->world.detach_rigid_solver(&solver->solver);
    world->attached_rigids.erase(
        std::remove(world->attached_rigids.begin(), world->attached_rigids.end(), solver),
        world->attached_rigids.end()
    );
    solver->attached_worlds.erase(
        std::remove(solver->attached_worlds.begin(), solver->attached_worlds.end(), world),
        solver->attached_worlds.end()
    );
    return ok ? 1 : 0;
}

XPBD_CAPI_API int32_t xpbd_world_attach_cloth_solver(
    XpbdWorldHandle world,
    XpbdClothHandle cloth,
    const XpbdGlobalClothAttachDesc *desc
) {
    if (!world || !cloth) return -1;
    const int32_t id = world->world.attach_cloth_solver(&cloth->solver, cloth_attach_from_c(desc));
    if (id >= 0) {
        if (std::find(world->attached_cloths.begin(), world->attached_cloths.end(), cloth) == world->attached_cloths.end()) {
            world->attached_cloths.push_back(cloth);
        }
        if (std::find(cloth->attached_worlds.begin(), cloth->attached_worlds.end(), world) == cloth->attached_worlds.end()) {
            cloth->attached_worlds.push_back(world);
        }
    }
    return id;
}

XPBD_CAPI_API int32_t xpbd_world_update_cloth_domain(
    XpbdWorldHandle world,
    int32_t domain_id,
    const XpbdGlobalClothAttachDesc *desc
) {
    if (!world || !desc) return 0;
    return world->world.update_cloth_domain(domain_id, cloth_attach_from_c(desc)) ? 1 : 0;
}

XPBD_CAPI_API int32_t xpbd_world_detach_cloth_solver(
    XpbdWorldHandle world,
    XpbdClothHandle cloth
) {
    if (!world || !cloth) return 0;
    const bool ok = world->world.detach_cloth_solver(&cloth->solver);
    world->attached_cloths.erase(
        std::remove(world->attached_cloths.begin(), world->attached_cloths.end(), cloth),
        world->attached_cloths.end()
    );
    cloth->attached_worlds.erase(
        std::remove(cloth->attached_worlds.begin(), cloth->attached_worlds.end(), world),
        cloth->attached_worlds.end()
    );
    return ok ? 1 : 0;
}

XPBD_CAPI_API void xpbd_world_step(XpbdWorldHandle world, float delta_time) {
    if (world) {
        world->world.step(delta_time);
    }
}

XPBD_CAPI_API void xpbd_world_get_stats(XpbdWorldHandle world, XpbdGlobalWorldStats *out_stats) {
    if (!out_stats) return;
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (!world) return;
    const auto &st = world->world.get_stats();
    out_stats->rigid_domain_count = st.rigid_domain_count;
    out_stats->cloth_domain_count = st.cloth_domain_count;
    out_stats->shared_collider_count = st.shared_collider_count;
    out_stats->coupled_body_collider_count = st.coupled_body_collider_count;
    out_stats->lockstep_slices_executed = st.lockstep_slices_executed;
    out_stats->total_active_contacts = st.total_active_contacts;
    out_stats->step_us = st.step_us;
    out_stats->rigid_us = st.rigid_us;
    out_stats->cloth_us = st.cloth_us;
    out_stats->coupling_us = st.coupling_us;
}

XPBD_CAPI_API void xpbd_solver_add_positional_joint_ex(
    XpbdSolverHandle handle,
    const XpbdPositionalJointDescEx *desc
) {
    if (!handle || !desc) return;
    xpbd::PositionalJointDesc d;
    d.body_a = desc->body_a;
    d.body_b = desc->body_b;
    d.local_anchor_a = to_vec3(desc->local_anchor_a);
    d.local_anchor_b = to_vec3(desc->local_anchor_b);
    d.compliance = desc->compliance;
    d.damping = desc->damping;
    d.max_stretch = desc->max_stretch;
    d.stretch_compliance = desc->stretch_compliance;
    handle->solver.add_positional_joint(d);
}

XPBD_CAPI_API void xpbd_solver_add_angular_limit_ex(
    XpbdSolverHandle handle,
    const XpbdAngularLimitDescEx *desc
) {
    if (!handle || !desc) return;
    xpbd::AngularLimitDesc d;
    d.body_a = desc->body_a;
    d.body_b = desc->body_b;
    d.joint_type = static_cast<xpbd::JointType>(desc->joint_type);
    d.local_frame_a = to_quat(desc->local_frame_a);
    d.local_frame_b = to_quat(desc->local_frame_b);
    d.swing_x = 0.5f * (desc->swing_x_pos + desc->swing_x_neg);
    d.swing_z = 0.5f * (desc->swing_z_pos + desc->swing_z_neg);
    d.swing_x_pos = desc->swing_x_pos;
    d.swing_x_neg = desc->swing_x_neg;
    d.swing_z_pos = desc->swing_z_pos;
    d.swing_z_neg = desc->swing_z_neg;
    d.twist_min = desc->twist_min;
    d.twist_max = desc->twist_max;
    d.hinge_min = desc->hinge_min;
    d.hinge_max = desc->hinge_max;
    d.compliance = desc->compliance;
    d.align_compliance = desc->align_compliance;
    d.soft_zone_rad = desc->soft_zone_rad;
    d.enable_swing = (desc->enable_swing != 0);
    d.enable_twist = (desc->enable_twist != 0);
    handle->solver.add_angular_limit(d);
}

XPBD_CAPI_API void xpbd_solver_add_coupled_joint(
    XpbdSolverHandle handle,
    const XpbdCoupledJointDesc *desc
) {
    if (!handle || !desc) return;
    xpbd::CoupledJointDesc d;
    d.driver_a = desc->driver_a;
    d.driver_b = desc->driver_b;
    d.driven_a = desc->driven_a;
    d.driven_b = desc->driven_b;
    d.driver_axis_local = to_vec3(desc->driver_axis_local);
    d.driven_axis_local = to_vec3(desc->driven_axis_local);
    d.driver_rest_rel = xpbd::quat_normalize(to_quat(desc->driver_rest_rel));
    d.driven_rest_rel = xpbd::quat_normalize(to_quat(desc->driven_rest_rel));
    d.deadzone_rad = desc->deadzone_rad;
    d.ratio = desc->ratio;
    d.max_angle_rad = desc->max_angle_rad;
    d.compliance = desc->compliance;
    handle->solver.add_coupled_joint(d);
}

XPBD_CAPI_API void xpbd_solver_clear_coupled_joints(XpbdSolverHandle handle) {
    if (handle) handle->solver.clear_coupled_joints();
}

XPBD_CAPI_API void xpbd_solver_set_body_inertia_aniso_floor(
    XpbdSolverHandle handle,
    int32_t body_idx,
    float aniso_floor
) {
    if (handle) handle->solver.set_body_inertia_aniso_floor(body_idx, aniso_floor);
}

XPBD_CAPI_API void xpbd_solver_set_body_ik_mass_scale(
    XpbdSolverHandle handle,
    int32_t body_idx,
    float mass_scale
) {
    if (handle) handle->solver.set_body_ik_mass_scale(body_idx, mass_scale);
}

XPBD_CAPI_API void xpbd_solver_set_body_ik_mass_scale_bulk(
    XpbdSolverHandle handle,
    int32_t count,
    const int32_t *body_indices,
    const float *mass_scales
) {
    if (!handle || !body_indices || !mass_scales || count <= 0) return;
    for (int32_t i = 0; i < count; ++i) {
        handle->solver.set_body_ik_mass_scale(body_indices[i], mass_scales[i]);
    }
}

XPBD_CAPI_API void xpbd_solver_clear_limb_chains(XpbdSolverHandle handle) {
    if (handle) handle->solver.clear_limb_chains();
}

XPBD_CAPI_API int32_t xpbd_solver_add_limb_chain(
    XpbdSolverHandle handle,
    const XpbdLimbChainDesc *desc
) {
    if (!handle || !desc) return -1;
    xpbd::LimbChainDesc d;
    d.parent_body = desc->parent_body;
    d.upper_body = desc->upper_body;
    d.mid_body = desc->mid_body;
    d.end_body = desc->end_body;
    d.upper_joint_local = to_vec3(desc->upper_joint_local);
    d.upper_head_local = to_vec3(desc->upper_head_local);
    d.mid_head_local = to_vec3(desc->mid_head_local);
    d.end_head_local = to_vec3(desc->end_head_local);
    d.default_pole_local = to_vec3(desc->default_pole_local);
    d.upper_len = desc->upper_len;
    d.mid_len = desc->mid_len;
    d.min_bend_rad = desc->min_bend_rad;
    d.max_bend_rad = desc->max_bend_rad;
    d.is_leg = desc->is_leg;
    d.has_pole_target = desc->has_pole_target;
    d.pole_target_world = to_vec3(desc->pole_target_world);
    return handle->solver.add_limb_chain(d);
}

XPBD_CAPI_API void xpbd_solver_set_limb_pole_target(
    XpbdSolverHandle handle,
    int32_t limb_idx,
    const float world_pos[3],
    int32_t active
) {
    if (!handle || !world_pos) return;
    handle->solver.set_limb_pole_target(limb_idx, to_vec3(world_pos), active != 0);
}

} // extern "C"
