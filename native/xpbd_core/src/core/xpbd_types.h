#pragma once

#include "xpbd_cpu_detect.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace xpbd {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kDegToRad = kPi / 180.0f;
constexpr float kRadToDeg = 180.0f / kPi;
constexpr int32_t kSimdLaneWidth = 16;

template <typename T, size_t Alignment = 64>
class AlignedVector {
    static_assert(std::is_trivially_copyable<T>::value, "AlignedVector requires trivially copyable T");

public:
    AlignedVector() = default;
    ~AlignedVector() { free_buffer(data_, capacity_); }

    AlignedVector(const AlignedVector &other) {
        if (other.size_ > 0) {
            reserve(other.size_);
            std::memcpy(data_, other.data_, other.size_ * sizeof(T));
            size_ = other.size_;
        }
    }

    AlignedVector &operator=(const AlignedVector &other) {
        if (this == &other) {
            return *this;
        }
        clear();
        if (other.size_ > 0) {
            reserve(other.size_);
            std::memcpy(data_, other.data_, other.size_ * sizeof(T));
            size_ = other.size_;
        }
        return *this;
    }

    AlignedVector(AlignedVector &&other) noexcept
        : data_(other.data_), size_(other.size_), capacity_(other.capacity_) {
        other.data_ = nullptr;
        other.size_ = 0;
        other.capacity_ = 0;
    }

    AlignedVector &operator=(AlignedVector &&other) noexcept {
        if (this != &other) {
            free_buffer(data_, capacity_);
            data_ = other.data_;
            size_ = other.size_;
            capacity_ = other.capacity_;
            other.data_ = nullptr;
            other.size_ = 0;
            other.capacity_ = 0;
        }
        return *this;
    }

    void reserve(size_t new_cap) {
        if (new_cap <= capacity_) {
            return;
        }
        size_t alloc_cap = ((new_cap + 15u) / 16u) * 16u;
        T *new_data = alloc_buffer(alloc_cap);
        if (data_ && size_ > 0) {
            std::memcpy(new_data, data_, size_ * sizeof(T));
        }
        free_buffer(data_, capacity_);
        data_ = new_data;
        capacity_ = alloc_cap;
    }

    void resize(size_t new_size, const T &val = T{}) {
        if (new_size > capacity_) {
            size_t grown = capacity_ > 0 ? capacity_ * 2u : 16u;
            reserve(std::max(new_size, grown));
        }
        if (new_size > size_) {
            for (size_t i = size_; i < new_size; ++i) {
                data_[i] = val;
            }
        }
        size_ = new_size;
    }

    void assign(size_t count, const T &val) {
        reserve(count);
        for (size_t i = 0; i < count; ++i) {
            data_[i] = val;
        }
        size_ = count;
    }

    void push_back(const T &val) {
        if (size_ == capacity_) {
            reserve(capacity_ > 0 ? capacity_ * 2u : 16u);
        }
        data_[size_++] = val;
    }

    void clear() { size_ = 0; }

    T *data() { return data_; }
    const T *data() const { return data_; }
    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }

    T &operator[](size_t idx) { return data_[idx]; }
    const T &operator[](size_t idx) const { return data_[idx]; }

    T *begin() { return data_; }
    T *end() { return data_ + size_; }
    const T *begin() const { return data_; }
    const T *end() const { return data_ + size_; }

private:
    static T *alloc_buffer(size_t count) {
        if (count == 0) {
            return nullptr;
        }
        size_t bytes = count * sizeof(T);
        bytes = ((bytes + Alignment - 1u) / Alignment) * Alignment;
#if defined(_WIN32)
        return static_cast<T *>(_aligned_malloc(bytes, Alignment));
#else
        return static_cast<T *>(std::aligned_alloc(Alignment, bytes));
#endif
    }

    static void free_buffer(T *ptr, size_t) {
        if (!ptr) {
            return;
        }
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    }

    T *data_ = nullptr;
    size_t size_ = 0;
    size_t capacity_ = 0;
};

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    Vec3() = default;
    Vec3(float px, float py, float pz) : x(px), y(py), z(pz) {}

    Vec3 operator+(const Vec3 &o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3 &o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(float s) const {
        float inv = 1.0f / s;
        return {x * inv, y * inv, z * inv};
    }
    Vec3 &operator+=(const Vec3 &o) {
        x += o.x;
        y += o.y;
        z += o.z;
        return *this;
    }
    Vec3 &operator-=(const Vec3 &o) {
        x -= o.x;
        y -= o.y;
        z -= o.z;
        return *this;
    }
    Vec3 &operator*=(float s) {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }
};

inline Vec3 operator*(float s, const Vec3 &v) { return {v.x * s, v.y * s, v.z * s}; }

inline float dot(const Vec3 &a, const Vec3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline Vec3 cross(const Vec3 &a, const Vec3 &b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

inline float length_sq(const Vec3 &v) { return dot(v, v); }
inline float length(const Vec3 &v) { return std::sqrt(length_sq(v)); }

inline Vec3 normalize_safe(const Vec3 &v, const Vec3 &fallback = Vec3{0.0f, 1.0f, 0.0f}) {
    float len2 = length_sq(v);
    if (len2 > 1e-12f) {
        float inv = 1.0f / std::sqrt(len2);
        return {v.x * inv, v.y * inv, v.z * inv};
    }
    return fallback;
}

inline Vec3 lerp(const Vec3 &a, const Vec3 &b, float t) {
    return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
}

struct Quat {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;

    Quat() = default;
    Quat(float px, float py, float pz, float pw) : x(px), y(py), z(pz), w(pw) {}

    static Quat identity() { return {0.0f, 0.0f, 0.0f, 1.0f}; }
};

inline float quat_dot(const Quat &a, const Quat &b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

inline Quat quat_conj(const Quat &q) { return {-q.x, -q.y, -q.z, q.w}; }

inline Quat quat_normalize(const Quat &q) {
    float len2 = quat_dot(q, q);
    if (len2 > 1e-12f) {
        float inv = 1.0f / std::sqrt(len2);
        return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
    }
    return Quat::identity();
}

inline Quat quat_mul(const Quat &a, const Quat &b) {
    return {
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    };
}

inline Vec3 quat_rotate(const Quat &q, const Vec3 &v) {
    Vec3 qv{q.x, q.y, q.z};
    Vec3 t = cross(qv, v) * 2.0f;
    return v + t * q.w + cross(qv, t);
}

inline Vec3 quat_inv_rotate(const Quat &q, const Vec3 &v) {
    return quat_rotate(quat_conj(q), v);
}

inline Quat quat_slerp(const Quat &a, const Quat &b_in, float t) {
    Quat b = b_in;
    float cos_theta = quat_dot(a, b);
    if (cos_theta < 0.0f) {
        b = {-b.x, -b.y, -b.z, -b.w};
        cos_theta = -cos_theta;
    }
    if (cos_theta > 0.9995f) {
        return quat_normalize({
            a.x + (b.x - a.x) * t,
            a.y + (b.y - a.y) * t,
            a.z + (b.z - a.z) * t,
            a.w + (b.w - a.w) * t,
        });
    }
    cos_theta = std::min(1.0f, std::max(-1.0f, cos_theta));
    float theta = std::acos(cos_theta);
    float sin_theta = std::sin(theta);
    float w0 = std::sin((1.0f - t) * theta) / sin_theta;
    float w1 = std::sin(t * theta) / sin_theta;
    return quat_normalize({
        a.x * w0 + b.x * w1,
        a.y * w0 + b.y * w1,
        a.z * w0 + b.z * w1,
        a.w * w0 + b.w * w1,
    });
}

inline Quat quat_from_axis_angle(const Vec3 &axis, float angle_rad) {
    Vec3 n = normalize_safe(axis, Vec3{0.0f, 1.0f, 0.0f});
    float half = 0.5f * angle_rad;
    float s = std::sin(half);
    return quat_normalize({n.x * s, n.y * s, n.z * s, std::cos(half)});
}

inline Quat quat_from_to(const Vec3 &from_in, const Vec3 &to_in) {
    Vec3 u = normalize_safe(from_in, Vec3{0.0f, 1.0f, 0.0f});
    Vec3 v = normalize_safe(to_in, Vec3{0.0f, 1.0f, 0.0f});
    float d = dot(u, v);
    if (d > 0.99999f) {
        return Quat::identity();
    }
    if (d < -0.99999f) {
        Vec3 ortho = std::abs(u.x) < 0.8f ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 1.0f, 0.0f};
        Vec3 axis = normalize_safe(cross(u, ortho));
        return {axis.x, axis.y, axis.z, 0.0f};
    }
    Vec3 c = cross(u, v);
    return quat_normalize({c.x, c.y, c.z, 1.0f + d});
}

enum class BodyMode : int32_t {
    KINEMATIC = 0,
    DYNAMIC = 1,
    DRIVEN = 2,
};

enum class BodyShapeType : int32_t {
    SHAPE_CAPSULE = 0,
    SHAPE_SPHERE = 1,
    SHAPE_BOX = 2,
    SHAPE_ROUNDED_BOX = 3,
};

enum class ColliderShapeType : int32_t {
    COL_SPHERE = 0,
    COL_CAPSULE = 1,
    COL_BOX = 2,
    COL_PLANE = 3,
    COL_ROUNDED_BOX = 4,
};

inline void compute_rounded_box_core(
    const Vec3 &half_extents,
    float corner_radius,
    Vec3 &out_core,
    float &out_cr
) {
    const float min_h = std::min({
        std::max(0.0f, half_extents.x),
        std::max(0.0f, half_extents.y),
        std::max(0.0f, half_extents.z),
    });
    out_cr = std::min(std::max(0.0f, corner_radius), min_h);
    out_core = {
        std::max(0.0f, half_extents.x - out_cr),
        std::max(0.0f, half_extents.y - out_cr),
        std::max(0.0f, half_extents.z - out_cr),
    };
}

inline void eval_rounded_box_sdf(
    const Vec3 &p_local,
    const Vec3 &core_b,
    float corner_r,
    float &out_signed_dist,
    Vec3 &out_normal_local,
    Vec3 &out_surface_pt_local
) {
    const Vec3 q{
        std::min(core_b.x, std::max(-core_b.x, p_local.x)),
        std::min(core_b.y, std::max(-core_b.y, p_local.y)),
        std::min(core_b.z, std::max(-core_b.z, p_local.z)),
    };
    const Vec3 d = p_local - q;
    const float d2 = length_sq(d);
    if (d2 > 1e-12f) {
        const float dist = std::sqrt(d2);
        const Vec3 n = d / dist;
        out_signed_dist = dist - corner_r;
        out_normal_local = n;
        out_surface_pt_local = q + n * corner_r;
        return;
    }

    const float dx = core_b.x - std::abs(p_local.x);
    const float dy = core_b.y - std::abs(p_local.y);
    const float dz = core_b.z - std::abs(p_local.z);
    out_surface_pt_local = p_local;
    if (dx <= dy && dx <= dz) {
        const float s = p_local.x >= 0.0f ? 1.0f : -1.0f;
        out_normal_local = {s, 0.0f, 0.0f};
        out_surface_pt_local.x = s * (core_b.x + corner_r);
        out_signed_dist = -(dx + corner_r);
    } else if (dy <= dx && dy <= dz) {
        const float s = p_local.y >= 0.0f ? 1.0f : -1.0f;
        out_normal_local = {0.0f, s, 0.0f};
        out_surface_pt_local.y = s * (core_b.y + corner_r);
        out_signed_dist = -(dy + corner_r);
    } else {
        const float s = p_local.z >= 0.0f ? 1.0f : -1.0f;
        out_normal_local = {0.0f, 0.0f, s};
        out_surface_pt_local.z = s * (core_b.z + corner_r);
        out_signed_dist = -(dz + corner_r);
    }
}

inline float closest_t_segment_rounded_box(
    const Vec3 &l0,
    const Vec3 &l1,
    const Vec3 &core_b,
    float corner_r
) {
    (void)corner_r;
    const Vec3 d = l1 - l0;
    const float d_len2 = length_sq(d);
    if (d_len2 <= 1e-12f) {
        return 0.5f;
    }

    // 1. Fast Kay-Kajiya slab test against the inner core AABB [-core_b, +core_b]
    float t_enter = 0.0f;
    float t_exit = 1.0f;
    bool hits_core = true;
    auto slab_axis = [&](float p0, float dv, float c) {
        if (std::abs(dv) <= 1e-8f) {
            if (p0 < -c || p0 > c) {
                hits_core = false;
            }
            return;
        }
        const float inv_dv = 1.0f / dv;
        float t1 = (-c - p0) * inv_dv;
        float t2 = (c - p0) * inv_dv;
        if (t1 > t2) {
            std::swap(t1, t2);
        }
        if (t1 > t_enter) t_enter = t1;
        if (t2 < t_exit) t_exit = t2;
        if (t_enter > t_exit) {
            hits_core = false;
        }
    };
    slab_axis(l0.x, d.x, core_b.x);
    if (hits_core) slab_axis(l0.y, d.y, core_b.y);
    if (hits_core) slab_axis(l0.z, d.z, core_b.z);

    if (hits_core && t_exit >= 0.0f && t_enter <= 1.0f) {
        // Segment intersects the inner core box: minimize interior SDF -(min_k(core_k - |p_k(t)|)) (zero sqrt!)
        const float ta = std::max(0.0f, t_enter);
        const float tb = std::min(1.0f, t_exit);
        if (tb - ta <= 1e-5f) {
            return 0.5f * (ta + tb);
        }
        constexpr float kInvPhi = 0.61803398875f;
        float a = ta;
        float b = tb;
        float x1 = b - kInvPhi * (b - a);
        float x2 = a + kInvPhi * (b - a);
        auto eval_inner = [&](float t) -> float {
            const float px = l0.x + d.x * t;
            const float py = l0.y + d.y * t;
            const float pz = l0.z + d.z * t;
            const float dx = core_b.x - std::abs(px);
            const float dy = core_b.y - std::abs(py);
            const float dz = core_b.z - std::abs(pz);
            return -std::min(dx, std::min(dy, dz));
        };
        float f1 = eval_inner(x1);
        float f2 = eval_inner(x2);
        for (int iter = 0; iter < 6; ++iter) {
            if (f1 <= f2) {
                b = x2;
                x2 = x1;
                f2 = f1;
                x1 = b - kInvPhi * (b - a);
                f1 = eval_inner(x1);
            } else {
                a = x1;
                x1 = x2;
                f1 = f2;
                x2 = a + kInvPhi * (b - a);
                f2 = eval_inner(x2);
            }
        }
        return 0.5f * (a + b);
    }

    // 2. Segment lies outside the inner core box:
    //    g(t) = sum_k max(0, |l0_k + t*d_k| - core_k)^2 is C^1 convex piecewise-quadratic!
    auto deriv_g = [&](float t) -> float {
        const float px = l0.x + d.x * t;
        const float py = l0.y + d.y * t;
        const float pz = l0.z + d.z * t;
        const float ex = px - std::min(core_b.x, std::max(-core_b.x, px));
        const float ey = py - std::min(core_b.y, std::max(-core_b.y, py));
        const float ez = pz - std::min(core_b.z, std::max(-core_b.z, pz));
        return d.x * ex + d.y * ey + d.z * ez;
    };

    if (deriv_g(0.0f) >= 0.0f) {
        return 0.0f;
    }
    if (deriv_g(1.0f) <= 0.0f) {
        return 1.0f;
    }

    // Collect up to 6 interior breakpoints where p_k(t) = +/- core_k
    float bp[8];
    int nb = 0;
    auto add_bp = [&](float p0, float dv, float c) {
        if (std::abs(dv) <= 1e-8f) {
            return;
        }
        const float inv_dv = 1.0f / dv;
        const float t1 = (-c - p0) * inv_dv;
        if (t1 > 0.0f && t1 < 1.0f) {
            bp[nb++] = t1;
        }
        if (c > 1e-7f) {
            const float t2 = (c - p0) * inv_dv;
            if (t2 > 0.0f && t2 < 1.0f) {
                bp[nb++] = t2;
            }
        }
    };
    add_bp(l0.x, d.x, core_b.x);
    add_bp(l0.y, d.y, core_b.y);
    add_bp(l0.z, d.z, core_b.z);

    // Tiny insertion sort (nb <= 6)
    for (int i = 1; i < nb; ++i) {
        const float v = bp[i];
        int j = i;
        while (j > 0 && bp[j - 1] > v) {
            bp[j] = bp[j - 1];
            --j;
        }
        bp[j] = v;
    }
    bp[nb++] = 1.0f;

    float t_prev = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float t_next = bp[i];
        if (t_next - t_prev <= 1e-7f) {
            t_prev = t_next;
            continue;
        }
        if (i == nb - 1 || deriv_g(t_next) >= 0.0f) {
            const float tm = 0.5f * (t_prev + t_next);
            float A = 0.0f;
            float B = 0.0f;
            auto accum_axis = [&](float p0, float dv, float c) {
                const float pm = p0 + dv * tm;
                if (pm > c) {
                    A += dv * dv;
                    B += dv * (p0 - c);
                } else if (pm < -c) {
                    A += dv * dv;
                    B += dv * (p0 + c);
                }
            };
            accum_axis(l0.x, d.x, core_b.x);
            accum_axis(l0.y, d.y, core_b.y);
            accum_axis(l0.z, d.z, core_b.z);
            if (A > 1e-12f) {
                return std::min(t_next, std::max(t_prev, -B / A));
            }
            return tm;
        }
        t_prev = t_next;
    }
    return 0.5f;
}

enum class JointType : int32_t {
    JOINT_SWING_TWIST = 0,
    JOINT_HINGE = 1,
    JOINT_LOCKED = 2,
    JOINT_FREE = 3,
    JOINT_ASYM_SWING_TWIST = 4,
    JOINT_HINGE_TWIST = 5,
};

enum class StepMode : int32_t {
    VARIABLE_SUBSTEPS = 0,
    FIXED_ACCUMULATOR = 1,
};

struct RigidBodyDesc {
    Vec3 pos{0.0f, 0.0f, 0.0f};
    Quat quat = Quat::identity();
    Vec3 vel{0.0f, 0.0f, 0.0f};
    Vec3 omega{0.0f, 0.0f, 0.0f};
    BodyMode mode = BodyMode::DYNAMIC;
    BodyShapeType shape_type = BodyShapeType::SHAPE_CAPSULE;
    float mass = 1.0f;
    float radius = 0.05f;
    float half_length = 0.1f;
    Vec3 shape_axis{0.0f, 1.0f, 0.0f};
    Vec3 box_half_extents{0.05f, 0.1f, 0.05f};
    float corner_radius = 0.0f;
    Quat shape_local_quat = Quat::identity();
    float linear_drag = 0.5f;
    float angular_drag = 1.0f;
    float gravity_scale = 1.0f;
    float wind_scale = 1.0f;
    float friction = 0.35f;
    float restitution = 0.05f;
    uint32_t collision_layer = 1u;
    uint32_t collision_mask = 1u;
    bool self_collision = true;
    float inertia_aniso_floor = 0.55f;
};

inline Vec3 compute_local_inv_inertia(
    BodyMode mode,
    BodyShapeType shape,
    float mass,
    float radius,
    float half_length,
    const Vec3 &shape_axis,
    const Vec3 &box_half_extents,
    float corner_radius = 0.0f,
    float aniso_floor = 0.55f
) {
    if (mode == BodyMode::KINEMATIC || mass <= 1e-6f) {
        return {0.0f, 0.0f, 0.0f};
    }

    float ix = 1e-4f;
    float iy = 1e-4f;
    float iz = 1e-4f;

    if (shape == BodyShapeType::SHAPE_SPHERE) {
        float r = std::max(radius, 0.01f);
        float i = 0.4f * mass * r * r;
        ix = iy = iz = std::max(i, 1e-5f);
    } else if (shape == BodyShapeType::SHAPE_BOX || shape == BodyShapeType::SHAPE_ROUNDED_BOX) {
        float hx = std::max(box_half_extents.x, 0.01f);
        float hy = std::max(box_half_extents.y, 0.01f);
        float hz = std::max(box_half_extents.z, 0.01f);
        float r_factor = 1.0f;
        if (shape == BodyShapeType::SHAPE_ROUNDED_BOX && corner_radius > 0.0f) {
            const float min_h = std::max(std::min({hx, hy, hz}), 1e-4f);
            const float ratio = std::min(1.0f, std::max(0.0f, corner_radius / min_h));
            r_factor = 1.0f - 0.10f * ratio;
        }
        ix = std::max((1.0f / 3.0f) * mass * (hy * hy + hz * hz) * r_factor, 1e-5f);
        iy = std::max((1.0f / 3.0f) * mass * (hx * hx + hz * hz) * r_factor, 1e-5f);
        iz = std::max((1.0f / 3.0f) * mass * (hx * hx + hy * hy) * r_factor, 1e-5f);
    } else {
        // Capsule aligned primarily along shape_axis
        float r = std::max(radius, 0.01f);
        float L = std::max(half_length * 2.0f, 0.02f);
        float v_cyl = kPi * r * r * L;
        float v_sph = (4.0f / 3.0f) * kPi * r * r * r;
        float v_tot = v_cyl + v_sph;
        float m_cyl = mass * (v_cyl / v_tot);
        float m_sph = mass - m_cyl;

        float i_trans = m_cyl * ((1.0f / 12.0f) * L * L + 0.25f * r * r) +
                        m_sph * (0.4f * r * r + 0.25f * L * L + 0.375f * L * r);
        i_trans = std::max(i_trans, 1e-5f);
        float i_axial = m_cyl * 0.5f * r * r + m_sph * 0.4f * r * r;
        i_axial = std::max(i_axial, 0.1f * i_trans);

        float ax = std::abs(shape_axis.x);
        float ay = std::abs(shape_axis.y);
        float az = std::abs(shape_axis.z);
        if (ax >= ay && ax >= az) {
            ix = i_axial;
            iy = i_trans;
            iz = i_trans;
        } else if (az >= ax && az >= ay) {
            ix = i_trans;
            iy = i_trans;
            iz = i_axial;
        } else {
            ix = i_trans;
            iy = i_axial;
            iz = i_trans;
        }
    }

    // Regularize rotational inertia proportionally to body size and mass so thin/light bones
    // resist axial spin jitter without becoming rotationally frozen (mass-invariant w_ang / w_lin).
    const float i_max = std::max({ix, iy, iz});
    const float clamped_aniso = std::min(1.0f, std::max(0.05f, aniso_floor));
    const float i_aniso_floor = clamped_aniso * i_max;
    float r_floor = 0.055f;
    if (shape == BodyShapeType::SHAPE_BOX || shape == BodyShapeType::SHAPE_ROUNDED_BOX) {
        const float max_he = std::max({
            std::max(box_half_extents.x, 0.01f),
            std::max(box_half_extents.y, 0.01f),
            std::max(box_half_extents.z, 0.01f),
        });
        r_floor = std::min(0.035f, std::max(0.012f, 0.65f * max_he));
    } else if (shape == BodyShapeType::SHAPE_SPHERE) {
        r_floor = std::min(0.055f, std::max(0.015f, std::max(radius, 0.01f)));
    } else {
        const float char_r = std::max(half_length, 0.01f) + std::max(radius, 0.01f);
        r_floor = std::min(0.055f, std::max(0.018f, 0.65f * char_r));
    }
    const float i_mass_floor = 0.4f * mass * r_floor * r_floor;
    const float i_floor = std::max(i_aniso_floor, i_mass_floor);
    ix = std::max(ix, i_floor);
    iy = std::max(iy, i_floor);
    iz = std::max(iz, i_floor);

    const float max_inv_inertia = std::min(1.0e6f, std::max(2500.0f, 3000.0f / std::max(mass, 1e-4f)));
    return {
        std::min(1.0f / ix, max_inv_inertia),
        std::min(1.0f / iy, max_inv_inertia),
        std::min(1.0f / iz, max_inv_inertia),
    };
}

struct RigidBodySoA {
    int32_t active_count = 0;
    int32_t dummy_idx = 0;
    int32_t padded_count = 0;

    AlignedVector<float> pos_x, pos_y, pos_z;
    AlignedVector<float> prev_pos_x, prev_pos_y, prev_pos_z;

    AlignedVector<float> quat_x, quat_y, quat_z, quat_w;
    AlignedVector<float> prev_quat_x, prev_quat_y, prev_quat_z, prev_quat_w;

    AlignedVector<float> vel_x, vel_y, vel_z;
    AlignedVector<float> omega_x, omega_y, omega_z;

    AlignedVector<float> inv_mass;
    AlignedVector<float> inv_ix, inv_iy, inv_iz;

    AlignedVector<float> kin_start_px, kin_start_py, kin_start_pz;
    AlignedVector<float> kin_end_px, kin_end_py, kin_end_pz;
    AlignedVector<float> kin_start_qx, kin_start_qy, kin_start_qz, kin_start_qw;
    AlignedVector<float> kin_end_qx, kin_end_qy, kin_end_qz, kin_end_qw;

    AlignedVector<float> shape_radius;
    AlignedVector<float> shape_half_length;
    AlignedVector<float> shape_axis_x, shape_axis_y, shape_axis_z;
    AlignedVector<float> box_hx, box_hy, box_hz;
    AlignedVector<float> box_core_x, box_core_y, box_core_z, box_eff_cr;
    AlignedVector<float> body_bound_r;
    AlignedVector<float> shape_corner_radius;
    AlignedVector<float> shape_qx, shape_qy, shape_qz, shape_qw;
    AlignedVector<int32_t> shape_type;

    AlignedVector<float> linear_drag;
    AlignedVector<float> angular_drag;
    AlignedVector<float> gravity_scale;
    AlignedVector<float> wind_scale;
    AlignedVector<float> aero_drag;
    AlignedVector<float> aero_lift;
    AlignedVector<float> wind_phase;
    AlignedVector<float> friction;
    AlignedVector<float> restitution;

    AlignedVector<uint32_t> collision_layer;
    AlignedVector<uint32_t> collision_mask;
    AlignedVector<int32_t> body_mode;
    AlignedVector<int32_t> self_collision;
    AlignedVector<float> mobility_weight;
    AlignedVector<float> ik_inv_mass_scale;

    void allocate(int32_t num_active) {
        active_count = num_active;
        dummy_idx = num_active;
        // +1 for dummy body, rounded up to multiple of kSimdLaneWidth (16)
        padded_count = ((num_active + 1 + kSimdLaneWidth - 1) / kSimdLaneWidth) * kSimdLaneWidth;

        auto init_f = [&](AlignedVector<float> &v, float val) { v.assign(static_cast<size_t>(padded_count), val); };
        auto init_i = [&](AlignedVector<int32_t> &v, int32_t val) { v.assign(static_cast<size_t>(padded_count), val); };
        auto init_u = [&](AlignedVector<uint32_t> &v, uint32_t val) { v.assign(static_cast<size_t>(padded_count), val); };

        init_f(pos_x, 0.0f);
        init_f(pos_y, 0.0f);
        init_f(pos_z, 0.0f);
        init_f(prev_pos_x, 0.0f);
        init_f(prev_pos_y, 0.0f);
        init_f(prev_pos_z, 0.0f);

        init_f(quat_x, 0.0f);
        init_f(quat_y, 0.0f);
        init_f(quat_z, 0.0f);
        init_f(quat_w, 1.0f);
        init_f(prev_quat_x, 0.0f);
        init_f(prev_quat_y, 0.0f);
        init_f(prev_quat_z, 0.0f);
        init_f(prev_quat_w, 1.0f);

        init_f(vel_x, 0.0f);
        init_f(vel_y, 0.0f);
        init_f(vel_z, 0.0f);
        init_f(omega_x, 0.0f);
        init_f(omega_y, 0.0f);
        init_f(omega_z, 0.0f);

        init_f(inv_mass, 0.0f);
        init_f(inv_ix, 0.0f);
        init_f(inv_iy, 0.0f);
        init_f(inv_iz, 0.0f);

        init_f(kin_start_px, 0.0f);
        init_f(kin_start_py, 0.0f);
        init_f(kin_start_pz, 0.0f);
        init_f(kin_end_px, 0.0f);
        init_f(kin_end_py, 0.0f);
        init_f(kin_end_pz, 0.0f);
        init_f(kin_start_qx, 0.0f);
        init_f(kin_start_qy, 0.0f);
        init_f(kin_start_qz, 0.0f);
        init_f(kin_start_qw, 1.0f);
        init_f(kin_end_qx, 0.0f);
        init_f(kin_end_qy, 0.0f);
        init_f(kin_end_qz, 0.0f);
        init_f(kin_end_qw, 1.0f);

        init_f(shape_radius, 0.01f);
        init_f(shape_half_length, 0.01f);
        init_f(shape_axis_x, 0.0f);
        init_f(shape_axis_y, 1.0f);
        init_f(shape_axis_z, 0.0f);
        init_f(box_hx, 0.01f);
        init_f(box_hy, 0.01f);
        init_f(box_hz, 0.01f);
        init_f(box_core_x, 0.01f);
        init_f(box_core_y, 0.01f);
        init_f(box_core_z, 0.01f);
        init_f(box_eff_cr, 0.0f);
        init_f(body_bound_r, 0.02f);
        init_f(shape_corner_radius, 0.0f);
        init_f(shape_qx, 0.0f);
        init_f(shape_qy, 0.0f);
        init_f(shape_qz, 0.0f);
        init_f(shape_qw, 1.0f);
        init_i(shape_type, static_cast<int32_t>(BodyShapeType::SHAPE_CAPSULE));

        init_f(linear_drag, 0.0f);
        init_f(angular_drag, 0.0f);
        init_f(gravity_scale, 0.0f);
        init_f(wind_scale, 0.0f);
        init_f(aero_drag, 0.0f);
        init_f(aero_lift, 0.0f);
        init_f(wind_phase, 0.0f);
        init_f(friction, 0.3f);
        init_f(restitution, 0.0f);

        init_u(collision_layer, 0u);
        init_u(collision_mask, 0u);
        init_i(body_mode, static_cast<int32_t>(BodyMode::KINEMATIC));
        init_i(self_collision, 0);
        init_f(mobility_weight, 1.0f);
        init_f(ik_inv_mass_scale, 1.0f);
    }

    void set_body(int32_t idx, const RigidBodyDesc &d) {
        pos_x[idx] = d.pos.x;
        pos_y[idx] = d.pos.y;
        pos_z[idx] = d.pos.z;
        prev_pos_x[idx] = d.pos.x;
        prev_pos_y[idx] = d.pos.y;
        prev_pos_z[idx] = d.pos.z;

        Quat q = quat_normalize(d.quat);
        quat_x[idx] = q.x;
        quat_y[idx] = q.y;
        quat_z[idx] = q.z;
        quat_w[idx] = q.w;
        prev_quat_x[idx] = q.x;
        prev_quat_y[idx] = q.y;
        prev_quat_z[idx] = q.z;
        prev_quat_w[idx] = q.w;

        vel_x[idx] = d.vel.x;
        vel_y[idx] = d.vel.y;
        vel_z[idx] = d.vel.z;
        omega_x[idx] = d.omega.x;
        omega_y[idx] = d.omega.y;
        omega_z[idx] = d.omega.z;

        kin_start_px[idx] = d.pos.x;
        kin_start_py[idx] = d.pos.y;
        kin_start_pz[idx] = d.pos.z;
        kin_end_px[idx] = d.pos.x;
        kin_end_py[idx] = d.pos.y;
        kin_end_pz[idx] = d.pos.z;
        kin_start_qx[idx] = q.x;
        kin_start_qy[idx] = q.y;
        kin_start_qz[idx] = q.z;
        kin_start_qw[idx] = q.w;
        kin_end_qx[idx] = q.x;
        kin_end_qy[idx] = q.y;
        kin_end_qz[idx] = q.z;
        kin_end_qw[idx] = q.w;

        inv_mass[idx] = (d.mode == BodyMode::KINEMATIC || d.mass <= 1e-6f) ? 0.0f : (1.0f / d.mass);
        const float min_box_h = std::min({
            std::max(0.0f, d.box_half_extents.x),
            std::max(0.0f, d.box_half_extents.y),
            std::max(0.0f, d.box_half_extents.z),
        });
        const float clamped_cr = (d.shape_type == BodyShapeType::SHAPE_ROUNDED_BOX)
                                     ? std::min(std::max(0.0f, d.corner_radius), min_box_h)
                                     : 0.0f;
        Vec3 inv_i = compute_local_inv_inertia(
            d.mode, d.shape_type, d.mass, d.radius, d.half_length, d.shape_axis, d.box_half_extents, clamped_cr, d.inertia_aniso_floor
        );
        inv_ix[idx] = inv_i.x;
        inv_iy[idx] = inv_i.y;
        inv_iz[idx] = inv_i.z;

        Vec3 ax = normalize_safe(d.shape_axis, Vec3{0.0f, 1.0f, 0.0f});
        shape_radius[idx] = d.radius;
        shape_half_length[idx] = d.half_length;
        shape_axis_x[idx] = ax.x;
        shape_axis_y[idx] = ax.y;
        shape_axis_z[idx] = ax.z;
        box_hx[idx] = d.box_half_extents.x;
        box_hy[idx] = d.box_half_extents.y;
        box_hz[idx] = d.box_half_extents.z;
        Vec3 box_core;
        float eff_cr = 0.0f;
        compute_rounded_box_core(d.box_half_extents, clamped_cr, box_core, eff_cr);
        box_core_x[idx] = box_core.x;
        box_core_y[idx] = box_core.y;
        box_core_z[idx] = box_core.z;
        box_eff_cr[idx] = eff_cr;
        if (d.shape_type == BodyShapeType::SHAPE_SPHERE) {
            body_bound_r[idx] = std::max(0.0f, d.radius);
        } else if (d.shape_type == BodyShapeType::SHAPE_BOX ||
                   d.shape_type == BodyShapeType::SHAPE_ROUNDED_BOX) {
            const float hx = std::max(0.0f, d.box_half_extents.x);
            const float hy = std::max(0.0f, d.box_half_extents.y);
            const float hz = std::max(0.0f, d.box_half_extents.z);
            body_bound_r[idx] = std::sqrt(hx * hx + hy * hy + hz * hz);
        } else {
            body_bound_r[idx] = std::max(0.0f, d.half_length) + std::max(0.0f, d.radius);
        }
        shape_corner_radius[idx] = clamped_cr;
        const Quat sq = quat_normalize(d.shape_local_quat);
        shape_qx[idx] = sq.x;
        shape_qy[idx] = sq.y;
        shape_qz[idx] = sq.z;
        shape_qw[idx] = sq.w;
        shape_type[idx] = static_cast<int32_t>(d.shape_type);

        linear_drag[idx] = d.linear_drag;
        angular_drag[idx] = d.angular_drag;
        gravity_scale[idx] = d.gravity_scale;
        wind_scale[idx] = d.wind_scale;
        aero_drag[idx] = 0.0f;
        aero_lift[idx] = 0.0f;
        wind_phase[idx] = 0.0f;
        friction[idx] = d.friction;
        restitution[idx] = d.restitution;

        collision_layer[idx] = d.collision_layer;
        collision_mask[idx] = d.collision_mask;
        body_mode[idx] = static_cast<int32_t>(d.mode);
        self_collision[idx] = d.self_collision ? 1 : 0;
        mobility_weight[idx] = 1.0f;
        ik_inv_mass_scale[idx] = 1.0f;
    }
};

struct PositionalJointDesc {
    int32_t body_a = 0;
    int32_t body_b = 0;
    Vec3 local_anchor_a{0.0f, 0.0f, 0.0f};
    Vec3 local_anchor_b{0.0f, 0.0f, 0.0f};
    float compliance = 0.0f;
    float damping = 0.0f;
    float max_stretch = 0.0f;
    float stretch_compliance = 0.0f;
};

struct AngularLimitDesc {
    int32_t body_a = 0;
    int32_t body_b = 0;
    JointType joint_type = JointType::JOINT_SWING_TWIST;
    Quat local_frame_a = Quat::identity(); // In SwingTwist: +Y is twist axis; in Hinge: +X is hinge axis, +Y is ref dir
    Quat local_frame_b = Quat::identity();
    float swing_x = 0.6f; // rad (symmetric fallback)
    float swing_z = 0.6f; // rad (symmetric fallback)
    float swing_x_pos = -1.0f; // >= 0 overrides +X swing limit (rad)
    float swing_x_neg = -1.0f; // >= 0 overrides -X swing limit (rad)
    float swing_z_pos = -1.0f; // >= 0 overrides +Z swing limit (rad)
    float swing_z_neg = -1.0f; // >= 0 overrides -Z swing limit (rad)
    float twist_min = -0.35f; // rad
    float twist_max = 0.35f; // rad
    float hinge_min = -1.57f; // rad
    float hinge_max = 1.57f; // rad
    float compliance = 0.0f;
    float align_compliance = 0.0f;
    float soft_zone_rad = 0.0f;
    bool enable_swing = true;
    bool enable_twist = true;
};

struct CoupledJointDesc {
    int32_t driver_a = 0;
    int32_t driver_b = 0;
    int32_t driven_a = 0;
    int32_t driven_b = 0;
    Vec3 driver_axis_local{0.0f, 0.0f, 1.0f};
    Vec3 driven_axis_local{0.0f, 0.0f, 1.0f};
    Quat driver_rest_rel = Quat::identity();
    Quat driven_rest_rel = Quat::identity();
    float deadzone_rad = 0.52359878f; // 30 deg GH setting phase
    float ratio = 0.33333334f;        // 2:1 GH:scapula rhythm
    float max_angle_rad = 0.6981317f; // 40 deg max clavicle elevation
    float compliance = 0.0005f;
};

struct PoseDriveDesc {
    int32_t body_a = 0; // If world target, can point to dummy_idx (identity quat)
    int32_t body_b = 0;
    Quat target_rel_quat = Quat::identity();
    float compliance = 0.005f;
    float damping = 0.05f;
};

struct DistanceConstraintDesc {
    int32_t body_a = 0;
    int32_t body_b = 0;
    Vec3 local_anchor_a{0.0f, 0.0f, 0.0f};
    Vec3 local_anchor_b{0.0f, 0.0f, 0.0f};
    float rest_length = 0.1f;
    float stretch_compliance = 0.001f;
    float compress_compliance = 0.05f; // <= 0 means compression ignored
};

struct BatchSlot {
    int32_t batch_idx = 0;
    int32_t lane_idx = 0;
};

struct PositionalBatchSoA {
    int32_t count = 0; // padded to multiple of kSimdLaneWidth (16)
    bool has_damping = false;
    bool has_stretch = false;
    AlignedVector<int32_t> body_a, body_b;
    AlignedVector<float> r1_x, r1_y, r1_z;
    AlignedVector<float> r2_x, r2_y, r2_z;
    AlignedVector<float> compliance;
    AlignedVector<float> damping;
    AlignedVector<float> max_stretch;
    AlignedVector<float> stretch_compliance;
    AlignedVector<float> lambda;
};

struct AngularBatchSoA {
    int32_t count = 0;
    bool has_extended = false;
    AlignedVector<int32_t> body_a, body_b;
    AlignedVector<int32_t> joint_type;
    AlignedVector<float> fa_x, fa_y, fa_z, fa_w;
    AlignedVector<float> fb_x, fb_y, fb_z, fb_w;
    AlignedVector<float> swing_x, swing_z;
    AlignedVector<float> swing_x_pos, swing_x_neg;
    AlignedVector<float> swing_z_pos, swing_z_neg;
    AlignedVector<float> twist_min, twist_max;
    AlignedVector<float> hinge_min, hinge_max;
    AlignedVector<float> compliance;
    AlignedVector<float> align_compliance;
    AlignedVector<float> soft_zone_rad;
    AlignedVector<int32_t> enable_swing, enable_twist;
    AlignedVector<float> lambda_align, lambda_limit;
};

struct PoseDriveBatchSoA {
    int32_t count = 0;
    bool has_damping = false;
    AlignedVector<int32_t> body_a, body_b;
    AlignedVector<float> tq_x, tq_y, tq_z, tq_w;
    AlignedVector<float> compliance;
    AlignedVector<float> damping;
    AlignedVector<float> lambda;
};

struct DistanceBatchSoA {
    int32_t count = 0;
    AlignedVector<int32_t> body_a, body_b;
    AlignedVector<float> r1_x, r1_y, r1_z;
    AlignedVector<float> r2_x, r2_y, r2_z;
    AlignedVector<float> rest_length;
    AlignedVector<float> stretch_compliance;
    AlignedVector<float> compress_compliance;
    AlignedVector<float> lambda;
};

struct ColliderData {
    ColliderShapeType shape_type = ColliderShapeType::COL_SPHERE;
    Vec3 pos{0.0f, 0.0f, 0.0f};
    Quat quat = Quat::identity();
    Vec3 vel{0.0f, 0.0f, 0.0f};
    float radius = 0.1f;
    float half_height = 0.2f; // for capsule: cylinder half-height along local +Y
    Vec3 half_extents{0.1f, 0.1f, 0.1f}; // for box / rounded box
    float corner_radius = 0.0f; // for rounded box
    uint32_t collision_layer = 1u;
    float friction = 0.3f;
    float restitution = 0.0f;
    bool inverted = false;
    bool enabled = true;
    // Precomputed invariant geometry (populated by prepare_collider / set_colliders)
    Vec3 core_he{0.0f, 0.0f, 0.0f};
    float eff_cr = 0.0f;
    float bound_radius = 0.0f;
};

inline void prepare_collider(ColliderData &c) {
    if (c.shape_type == ColliderShapeType::COL_SPHERE) {
        c.bound_radius = std::max(0.0f, c.radius);
        c.core_he = {0.0f, 0.0f, 0.0f};
        c.eff_cr = 0.0f;
    } else if (c.shape_type == ColliderShapeType::COL_CAPSULE) {
        c.bound_radius = std::max(0.0f, c.half_height) + std::max(0.0f, c.radius);
        c.core_he = {0.0f, 0.0f, 0.0f};
        c.eff_cr = 0.0f;
    } else if (c.shape_type == ColliderShapeType::COL_BOX ||
               c.shape_type == ColliderShapeType::COL_ROUNDED_BOX) {
        const float cr_in = (c.shape_type == ColliderShapeType::COL_ROUNDED_BOX) ? c.corner_radius : 0.0f;
        compute_rounded_box_core(c.half_extents, cr_in, c.core_he, c.eff_cr);
        c.bound_radius = length(c.half_extents);
    } else {
        c.bound_radius = 1e9f;
        c.core_he = {0.0f, 0.0f, 0.0f};
        c.eff_cr = 0.0f;
    }
}

struct SelfCandidatePair {
    int32_t a = 0;
    int32_t b = 0;
    uint8_t a_is_box = 0;
    uint8_t b_is_box = 0;
};

struct SelfCollisionBodyCache {
    int32_t count = 0;
    AlignedVector<float> seg_e0_x, seg_e0_y, seg_e0_z;
    AlignedVector<float> seg_d_x, seg_d_y, seg_d_z;
    AlignedVector<float> seg_len2;
    AlignedVector<float> sweep_disp;
    AlignedVector<float> sweep_bound_r;
    AlignedVector<float> rot_mv;
    AlignedVector<float> box_ax0_x, box_ax0_y, box_ax0_z;
    AlignedVector<float> box_ax1_x, box_ax1_y, box_ax1_z;
    AlignedVector<float> box_ax2_x, box_ax2_y, box_ax2_z;

    void ensure_size(int32_t padded_count) {
        if (count == padded_count) {
            return;
        }
        count = padded_count;
        const size_t n = static_cast<size_t>(std::max(0, padded_count));
        seg_e0_x.resize(n, 0.0f); seg_e0_y.resize(n, 0.0f); seg_e0_z.resize(n, 0.0f);
        seg_d_x.resize(n, 0.0f);  seg_d_y.resize(n, 0.0f);  seg_d_z.resize(n, 0.0f);
        seg_len2.resize(n, 0.0f);
        sweep_disp.resize(n, 0.0f);
        sweep_bound_r.resize(n, 0.0f);
        rot_mv.resize(n, 0.0f);
        box_ax0_x.resize(n, 1.0f); box_ax0_y.resize(n, 0.0f); box_ax0_z.resize(n, 0.0f);
        box_ax1_x.resize(n, 0.0f); box_ax1_y.resize(n, 1.0f); box_ax1_z.resize(n, 0.0f);
        box_ax2_x.resize(n, 0.0f); box_ax2_y.resize(n, 0.0f); box_ax2_z.resize(n, 1.0f);
    }

    void clear() {
        count = 0;
        seg_e0_x.clear(); seg_e0_y.clear(); seg_e0_z.clear();
        seg_d_x.clear();  seg_d_y.clear();  seg_d_z.clear();
        seg_len2.clear();
        sweep_disp.clear();
        sweep_bound_r.clear();
        rot_mv.clear();
        box_ax0_x.clear(); box_ax0_y.clear(); box_ax0_z.clear();
        box_ax1_x.clear(); box_ax1_y.clear(); box_ax1_z.clear();
        box_ax2_x.clear(); box_ax2_y.clear(); box_ax2_z.clear();
    }
};

struct WorldContactPlane {
    int32_t body_idx = -1;
    Vec3 point{0.0f, 0.0f, 0.0f};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    float friction = 0.5f;
    float restitution = 0.0f;
};

struct ContactRecord {
    int32_t body_a = -1;
    int32_t body_b = -1; // -1: analytical collider, -2: world contact plane
    Vec3 local_r_a{0.0f, 0.0f, 0.0f};
    Vec3 local_r_b{0.0f, 0.0f, 0.0f};
    Vec3 world_point_b{0.0f, 0.0f, 0.0f};
    Vec3 normal{0.0f, 1.0f, 0.0f}; // pushes body_a along +normal
    Vec3 collider_vel{0.0f, 0.0f, 0.0f};
    float penetration = 0.0f;
    float lambda_n = 0.0f;
    float friction = 0.3f;
    float restitution = 0.0f;
};

struct ContactVelCache {
    int32_t a = -1;
    int32_t b = -1;
    Vec3 ra{0.0f, 0.0f, 0.0f};
    Vec3 rb{0.0f, 0.0f, 0.0f};
    Vec3 ang_axis_a{0.0f, 0.0f, 0.0f}; // I_a^-1 * (ra x n) in world space
    Vec3 ang_axis_b{0.0f, 0.0f, 0.0f}; // I_b^-1 * (rb x n) in world space
    Vec3 normal{0.0f, 1.0f, 0.0f};
    Vec3 collider_vel{0.0f, 0.0f, 0.0f};
    float inv_wn = 0.0f;
    float dep_budget = 0.0f;
    float desired_vn = 0.0f;
    float lambda_n = 0.0f;
    float friction = 0.0f;
    float restitution = 0.0f;
    uint8_t flags = 0u; // bit0: should_bounce, bit1: dyn_a, bit2: dyn_b
};

struct SimSettings {
    SimdBackend backend = SimdBackend::AUTO;
    StepMode step_mode = StepMode::VARIABLE_SUBSTEPS;
    int32_t substeps = 6;
    int32_t solver_iterations = 1;
    float fixed_timestep = 1.0f / 60.0f;
    float max_delta = 0.05f;
    Vec3 gravity{0.0f, -9.8f, 0.0f};
    Vec3 wind_direction{1.0f, 0.0f, 0.2f};
    float wind_strength = 0.0f;
    float wind_turbulence = 0.5f;
    float wind_frequency = 1.5f;
    float max_linear_velocity = 30.0f;
    float max_angular_velocity = 40.0f;
    float sleep_linear_threshold = 0.0f;
    float sleep_angular_threshold = 0.03f;
    bool enable_self_collision = false;
    float contact_compliance = 0.0f;
};

struct SimStats {
    SimdBackend active_backend = SimdBackend::SCALAR;
    int32_t body_count = 0;
    int32_t positional_count = 0;
    int32_t angular_count = 0;
    int32_t drive_count = 0;
    int32_t distance_count = 0;
    int32_t color_count = 0;
    int32_t active_contacts = 0;
    int32_t substeps_executed = 0;
    double step_us = 0.0;
    double integrate_us = 0.0;
    double constraints_us = 0.0;
    double collision_us = 0.0;
    double velocity_us = 0.0;
};

} // namespace xpbd
