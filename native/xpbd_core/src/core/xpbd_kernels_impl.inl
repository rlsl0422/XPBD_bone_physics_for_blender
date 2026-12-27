#pragma once

#include "xpbd_kernels.h"
#include "xpbd_simd_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace xpbd {
namespace detail {

using simd::Vec3N;
using simd::QuatN;
using simd::fmadd;

inline int ctz_u32(uint32_t mask) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, mask);
    return static_cast<int>(idx);
#else
    return __builtin_ctz(mask);
#endif
}

inline float world_inv_inertia_quad_scalar(
    const RigidBodySoA &b,
    int32_t idx,
    const Quat &q,
    const Vec3 &world_v
) {
    const Vec3 lv = quat_inv_rotate(q, world_v);
    return lv.x * lv.x * b.inv_ix[idx] +
           lv.y * lv.y * b.inv_iy[idx] +
           lv.z * lv.z * b.inv_iz[idx];
}

inline Vec3 apply_world_inv_inertia_scalar(
    const RigidBodySoA &b,
    int32_t idx,
    const Quat &q,
    const Vec3 &world_v
) {
    const Vec3 lv = quat_inv_rotate(q, world_v);
    const Vec3 ld{lv.x * b.inv_ix[idx], lv.y * b.inv_iy[idx], lv.z * b.inv_iz[idx]};
    return quat_rotate(q, ld);
}

inline Quat integrate_quat_scalar(const Quat &q, const Vec3 &dtheta) {
    const Quat wq{dtheta.x, dtheta.y, dtheta.z, 0.0f};
    const Quat dq = quat_mul(wq, q);
    return quat_normalize({
        q.x + 0.5f * dq.x,
        q.y + 0.5f * dq.y,
        q.z + 0.5f * dq.z,
        q.w + 0.5f * dq.w,
    });
}

inline void apply_body_impulse_scalar(
    RigidBodySoA &bodies,
    int32_t idx,
    const Vec3 &p,
    const Vec3 &r_world,
    bool is_pos_level
) {
    if (idx < 0 || idx >= bodies.active_count) {
        return;
    }
    if (bodies.body_mode[idx] == static_cast<int32_t>(BodyMode::KINEMATIC)) {
        return;
    }
    const float im = bodies.inv_mass[idx];
    const Quat q{bodies.quat_x[idx], bodies.quat_y[idx], bodies.quat_z[idx], bodies.quat_w[idx]};
    const Vec3 d_ang = apply_world_inv_inertia_scalar(bodies, idx, q, cross(r_world, p));

    if (is_pos_level) {
        bodies.pos_x[idx] += p.x * im;
        bodies.pos_y[idx] += p.y * im;
        bodies.pos_z[idx] += p.z * im;
        const Quat nq = integrate_quat_scalar(q, d_ang);
        bodies.quat_x[idx] = nq.x;
        bodies.quat_y[idx] = nq.y;
        bodies.quat_z[idx] = nq.z;
        bodies.quat_w[idx] = nq.w;
    } else {
        bodies.vel_x[idx] += p.x * im;
        bodies.vel_y[idx] += p.y * im;
        bodies.vel_z[idx] += p.z * im;
        bodies.omega_x[idx] += d_ang.x;
        bodies.omega_y[idx] += d_ang.y;
        bodies.omega_z[idx] += d_ang.z;
    }
}

template <typename T>
void integrate_bodies_impl(
    RigidBodySoA &bodies,
    float dt_s,
    float t_kin_alpha,
    float sim_time,
    const SimSettings &settings
) {
    using F = typename T::FloatN;
    using I = typename T::IntN;
    using M = typename T::MaskN;

    const F dt = T::set1(dt_s);
    const F t_alpha = T::set1(t_kin_alpha);
    const F gx = T::set1(settings.gravity.x);
    const F gy = T::set1(settings.gravity.y);
    const F gz = T::set1(settings.gravity.z);

    Vec3 wind_dir = normalize_safe(settings.wind_direction, Vec3{1.0f, 0.0f, 0.0f});
    Vec3 wind_up_ref = std::abs(wind_dir.z) < 0.9f ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
    Vec3 wind_side = normalize_safe(cross(wind_dir, wind_up_ref), Vec3{0.0f, 1.0f, 0.0f});
    const bool has_wind = std::abs(settings.wind_strength) > 1e-6f;
    const F w_str = T::set1(settings.wind_strength);
    const F w_turb = T::set1(settings.wind_turbulence);
    const F w_phase_t = T::set1(sim_time * settings.wind_frequency);
    const F wdx = T::set1(wind_dir.x);
    const F wdy = T::set1(wind_dir.y);
    const F wdz = T::set1(wind_dir.z);
    const F wsx = T::set1(wind_side.x);
    const F wsy = T::set1(wind_side.y);
    const F wsz = T::set1(wind_side.z);
    const F max_vr = T::set1(std::max(1.0f, settings.max_linear_velocity));
    const F max_vr2 = T::mul(max_vr, max_vr);

    const I kin_mode_v = T::set1_i(0);

    for (int32_t i = 0; i < bodies.padded_count; i += T::kWidth) {
        const I mode = T::load_i(&bodies.body_mode[i]);
        const M is_dyn = T::cmp_neq_i(mode, kin_mode_v);

        Vec3N<T> pos = Vec3N<T>::load(&bodies.pos_x[i], &bodies.pos_y[i], &bodies.pos_z[i]);
        QuatN<T> quat = QuatN<T>::load(&bodies.quat_x[i], &bodies.quat_y[i], &bodies.quat_z[i], &bodies.quat_w[i]);

        // Store prev_pos and prev_quat at start of substep
        pos.store(&bodies.prev_pos_x[i], &bodies.prev_pos_y[i], &bodies.prev_pos_z[i]);
        quat.store(&bodies.prev_quat_x[i], &bodies.prev_quat_y[i], &bodies.prev_quat_z[i], &bodies.prev_quat_w[i]);

        // Kinematic interpolation target
        Vec3N<T> ks_p = Vec3N<T>::load(&bodies.kin_start_px[i], &bodies.kin_start_py[i], &bodies.kin_start_pz[i]);
        Vec3N<T> ke_p = Vec3N<T>::load(&bodies.kin_end_px[i], &bodies.kin_end_py[i], &bodies.kin_end_pz[i]);
        Vec3N<T> kin_p = fmadd<T>(ke_p - ks_p, t_alpha, ks_p);

        QuatN<T> ks_q = QuatN<T>::load(&bodies.kin_start_qx[i], &bodies.kin_start_qy[i], &bodies.kin_start_qz[i], &bodies.kin_start_qw[i]);
        QuatN<T> ke_q = QuatN<T>::load(&bodies.kin_end_qx[i], &bodies.kin_end_qy[i], &bodies.kin_end_qz[i], &bodies.kin_end_qw[i]);
        QuatN<T> kin_q = simd::quat_nlerp<T>(ks_q, ke_q, t_alpha);

        if (T::any_true(is_dyn)) {
            Vec3N<T> vel = Vec3N<T>::load(&bodies.vel_x[i], &bodies.vel_y[i], &bodies.vel_z[i]);
            Vec3N<T> omega = Vec3N<T>::load(&bodies.omega_x[i], &bodies.omega_y[i], &bodies.omega_z[i]);

            const F g_scale = T::load(&bodies.gravity_scale[i]);
            Vec3N<T> acc{T::mul(gx, g_scale), T::mul(gy, g_scale), T::mul(gz, g_scale)};

            Vec3N<T> w_vel{T::zero(), T::zero(), T::zero()};
            if (has_wind) {
                const F ws = T::load(&bodies.wind_scale[i]);
                const F w_ph = T::load(&bodies.wind_phase[i]);
                F spatial = T::fmadd(pos.x, T::set1(1.7f), T::fmadd(pos.y, T::set1(2.3f), T::mul(pos.z, T::set1(1.3f))));
                F phase = T::add(T::add(w_phase_t, spatial), w_ph);
                F s1 = simd::sin_approx_simd<T>(phase);
                F s2 = simd::sin_approx_simd<T>(T::fmadd(phase, T::set1(2.37f), T::set1(1.1f)));
                F gust = T::fmadd(w_turb, T::mul(T::set1(0.35f), s2), T::fmadd(s1, T::set1(0.35f), T::set1(0.65f)));
                F w_mag = T::mul(T::mul(w_str, ws), gust);
                F cross_mag = T::mul(T::mul(T::mul(w_str, ws), w_turb), T::mul(s2, T::set1(0.22f)));
                Vec3N<T> w_acc{
                    T::fmadd(wsx, cross_mag, T::mul(wdx, w_mag)),
                    T::fmadd(wsy, cross_mag, T::mul(wdy, w_mag)),
                    T::fmadd(wsz, cross_mag, T::mul(wdz, w_mag)),
                };
                acc.x = T::add(acc.x, w_acc.x);
                acc.y = T::add(acc.y, w_acc.y);
                acc.z = T::add(acc.z, w_acc.z);
                w_vel = w_acc * T::set1(0.45f);
            }

            const F a_drag = T::load(&bodies.aero_drag[i]);
            const F a_lift = T::load(&bodies.aero_lift[i]);
            const M has_aero = T::mask_and(
                is_dyn,
                T::mask_or(T::cmp_gt(a_drag, T::set1(1e-5f)), T::cmp_gt(a_lift, T::set1(1e-5f)))
            );
            if (T::any_true(has_aero)) {
                QuatN<T> sq = QuatN<T>::load(&bodies.shape_qx[i], &bodies.shape_qy[i], &bodies.shape_qz[i], &bodies.shape_qw[i]);
                QuatN<T> q_panel = simd::quat_mul<T>(quat, sq);
                Vec3N<T> n_w = simd::quat_rotate<T>(q_panel, Vec3N<T>{T::zero(), T::zero(), T::set1(1.0f)});
                Vec3N<T> v_rel = vel - w_vel;
                F v_rel2 = simd::dot<T>(v_rel, v_rel);
                M over_vr = T::cmp_gt(v_rel2, max_vr2);
                if (T::any_true(over_vr)) {
                    F v_inv = T::mul(max_vr, T::rsqrt_fast(T::max(v_rel2, T::set1(1e-12f))));
                    F vr_scale = T::select(over_vr, v_inv, T::set1(1.0f));
                    v_rel = v_rel * vr_scale;
                    v_rel2 = simd::dot<T>(v_rel, v_rel);
                }

                F vn = simd::dot<T>(v_rel, n_w);
                F abs_vn = T::abs(vn);
                F drag_coeff = T::mul(T::neg(a_drag), T::mul(vn, T::fmadd(abs_vn, T::set1(0.35f), T::set1(1.0f))));
                Vec3N<T> a_drag_vec = n_w * drag_coeff;

                // Orthogonal energy-conserving panel lift (symmetric under n_w -> -n_w)
                Vec3N<T> lift_dir = simd::cross<T>(v_rel, simd::cross<T>(n_w, v_rel));
                F ld2 = simd::dot<T>(lift_dir, lift_dir);
                M lift_ok = T::cmp_gt(ld2, T::set1(1e-12f));
                F inv_ld = T::rsqrt_fast(T::max(ld2, T::set1(1e-12f)));
                Vec3N<T> lift_unit = lift_dir * inv_ld;
                F vr_mag = T::sqrt(T::max(v_rel2, T::zero()));
                F lift_mag = T::div(
                    T::mul(T::mul(a_lift, T::set1(0.45f)), T::mul(T::neg(vn), vr_mag)),
                    T::fmadd(vr_mag, T::set1(0.25f), T::set1(1.0f))
                );
                lift_mag = T::select(lift_ok, lift_mag, T::zero());
                Vec3N<T> a_aero = a_drag_vec + lift_unit * lift_mag;

                F aa2 = simd::dot<T>(a_aero, a_aero);
                constexpr float kMaxAeroAcc = 35.0f;
                const F max_aa = T::set1(kMaxAeroAcc);
                M over_aa = T::cmp_gt(aa2, T::set1(kMaxAeroAcc * kMaxAeroAcc));
                if (T::any_true(over_aa)) {
                    F aa_scale = T::select(over_aa, T::mul(max_aa, T::rsqrt_fast(T::max(aa2, T::set1(1e-12f)))), T::set1(1.0f));
                    a_aero = a_aero * aa_scale;
                }
                acc.x = T::select(has_aero, T::add(acc.x, a_aero.x), acc.x);
                acc.y = T::select(has_aero, T::add(acc.y, a_aero.y), acc.y);
                acc.z = T::select(has_aero, T::add(acc.z, a_aero.z), acc.z);
            }

            const F lin_damp = simd::exp_neg_simd<T>(T::mul(T::load(&bodies.linear_drag[i]), dt));
            const F ang_damp = simd::exp_neg_simd<T>(T::mul(T::load(&bodies.angular_drag[i]), dt));

            Vec3N<T> dyn_vel = fmadd<T>(acc, dt, vel) * lin_damp;
            Vec3N<T> dyn_pos = fmadd<T>(dyn_vel, dt, pos);
            Vec3N<T> dyn_omega = omega * ang_damp;
            QuatN<T> dyn_quat = simd::integrate_quat_world<T>(quat, dyn_omega * dt);

            Vec3N<T> out_vel = simd::select<T>(is_dyn, dyn_vel, vel);
            Vec3N<T> out_omega = simd::select<T>(is_dyn, dyn_omega, omega);
            Vec3N<T> out_pos = simd::select<T>(is_dyn, dyn_pos, kin_p);
            QuatN<T> out_quat{
                T::select(is_dyn, dyn_quat.x, kin_q.x),
                T::select(is_dyn, dyn_quat.y, kin_q.y),
                T::select(is_dyn, dyn_quat.z, kin_q.z),
                T::select(is_dyn, dyn_quat.w, kin_q.w),
            };

            out_vel.store(&bodies.vel_x[i], &bodies.vel_y[i], &bodies.vel_z[i]);
            out_omega.store(&bodies.omega_x[i], &bodies.omega_y[i], &bodies.omega_z[i]);
            out_pos.store(&bodies.pos_x[i], &bodies.pos_y[i], &bodies.pos_z[i]);
            out_quat.store(&bodies.quat_x[i], &bodies.quat_y[i], &bodies.quat_z[i], &bodies.quat_w[i]);
        } else {
            kin_p.store(&bodies.pos_x[i], &bodies.pos_y[i], &bodies.pos_z[i]);
            kin_q.store(&bodies.quat_x[i], &bodies.quat_y[i], &bodies.quat_z[i], &bodies.quat_w[i]);
        }
    }
}

inline void apply_body_impulse_precomputed_scalar(
    RigidBodySoA &bodies,
    int32_t idx,
    const Quat &q,
    const Vec3 &p,
    const Vec3 &d_ang,
    bool is_pos_level
) {
    const float im = bodies.inv_mass[idx];
    if (is_pos_level) {
        bodies.pos_x[idx] += p.x * im;
        bodies.pos_y[idx] += p.y * im;
        bodies.pos_z[idx] += p.z * im;
        const Quat nq = integrate_quat_scalar(q, d_ang);
        bodies.quat_x[idx] = nq.x;
        bodies.quat_y[idx] = nq.y;
        bodies.quat_z[idx] = nq.z;
        bodies.quat_w[idx] = nq.w;
    } else {
        bodies.vel_x[idx] += p.x * im;
        bodies.vel_y[idx] += p.y * im;
        bodies.vel_z[idx] += p.z * im;
        bodies.omega_x[idx] += d_ang.x;
        bodies.omega_y[idx] += d_ang.y;
        bodies.omega_z[idx] += d_ang.z;
    }
}

template <typename T>
void solve_positional_batch_impl(RigidBodySoA &bodies, PositionalBatchSoA &batch, float dt_s) {
    using F = typename T::FloatN;
    using I = typename T::IntN;
    using M = typename T::MaskN;

    const F inv_dt2 = T::set1(1.0f / (dt_s * dt_s));

    for (int32_t i = 0; i < batch.count; i += T::kWidth) {
        const int32_t *idx_a = &batch.body_a[i];
        const int32_t *idx_b = &batch.body_b[i];
        const I ia = T::load_i(idx_a);
        const I ib = T::load_i(idx_b);

        Vec3N<T> x1 = Vec3N<T>::gather(bodies.pos_x.data(), bodies.pos_y.data(), bodies.pos_z.data(), idx_a, ia);
        Vec3N<T> x2 = Vec3N<T>::gather(bodies.pos_x.data(), bodies.pos_y.data(), bodies.pos_z.data(), idx_b, ib);
        QuatN<T> q1 = QuatN<T>::gather(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_a, ia);
        QuatN<T> q2 = QuatN<T>::gather(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_b, ib);

        Vec3N<T> r1_loc = Vec3N<T>::load(&batch.r1_x[i], &batch.r1_y[i], &batch.r1_z[i]);
        Vec3N<T> r2_loc = Vec3N<T>::load(&batch.r2_x[i], &batch.r2_y[i], &batch.r2_z[i]);

        Vec3N<T> r1 = simd::quat_rotate<T>(q1, r1_loc);
        Vec3N<T> r2 = simd::quat_rotate<T>(q2, r2_loc);
        Vec3N<T> delta = (x1 + r1) - (x2 + r2);

        F c2 = simd::dot<T>(delta, delta);
        M active = T::cmp_gt(c2, T::set1(1e-14f));
        if (!T::any_true(active)) {
            continue;
        }

        F im1 = T::gather(bodies.inv_mass.data(), idx_a, ia);
        F im2 = T::gather(bodies.inv_mass.data(), idx_b, ib);
        Vec3N<T> ii1 = Vec3N<T>::gather(bodies.inv_ix.data(), bodies.inv_iy.data(), bodies.inv_iz.data(), idx_a, ia);
        Vec3N<T> ii2 = Vec3N<T>::gather(bodies.inv_ix.data(), bodies.inv_iy.data(), bodies.inv_iz.data(), idx_b, ib);

        F safe_c2 = T::max(c2, T::set1(1e-14f));
        F inv_c = T::rsqrt_fast(safe_c2);
        F c = T::mul(c2, inv_c);
        Vec3N<T> n{
            T::select(active, T::mul(delta.x, inv_c), T::zero()),
            T::select(active, T::mul(delta.y, inv_c), T::zero()),
            T::select(active, T::mul(delta.z, inv_c), T::zero()),
        };

        // Single cross + quat_inv_rotate per body: reuse ld1/ld2 for both w and dtheta
        Vec3N<T> lv1 = simd::quat_inv_rotate<T>(q1, simd::cross<T>(r1, n));
        Vec3N<T> lv2 = simd::quat_inv_rotate<T>(q2, simd::cross<T>(r2, n));
        Vec3N<T> ld1{T::mul(lv1.x, ii1.x), T::mul(lv1.y, ii1.y), T::mul(lv1.z, ii1.z)};
        Vec3N<T> ld2{T::mul(lv2.x, ii2.x), T::mul(lv2.y, ii2.y), T::mul(lv2.z, ii2.z)};

        F w1 = T::add(im1, simd::dot<T>(lv1, ld1));
        F w2 = T::add(im2, simd::dot<T>(lv2, ld2));
        F w_sum = T::add(w1, w2);

        M movable = T::mask_and(active, T::cmp_gt(w_sum, T::set1(1e-12f)));
        if (!T::any_true(movable)) {
            continue;
        }

        F comp = T::load(&batch.compliance[i]);
        F lam = T::load(&batch.lambda[i]);
        F alpha_tilde = T::mul(comp, inv_dt2);
        F denom = T::max(T::add(w_sum, alpha_tilde), T::set1(1e-12f));
        F dlambda = T::div(T::neg(T::fmadd(alpha_tilde, lam, c)), denom);
        F new_lam = T::add(lam, dlambda);
        if (batch.has_stretch) {
            F ms = T::load(&batch.max_stretch[i]);
            F sc = T::load(&batch.stretch_compliance[i]);
            M has_ms = T::cmp_gt(ms, T::set1(1e-6f));
            M over_ms = T::cmp_gt(c, ms);
            // Soft elastic pull inside (0, max_stretch]
            F sc_alpha = T::mul(sc, inv_dt2);
            F sc_denom = T::max(T::add(w_sum, sc_alpha), T::set1(1e-12f));
            F dlam_soft = T::div(T::neg(T::fmadd(sc_alpha, lam, c)), sc_denom);
            // Hard clamp past max_stretch without polluting soft Lagrange multiplier
            F dlam_hard = T::div(T::neg(T::sub(c, ms)), T::max(w_sum, T::set1(1e-12f)));
            dlambda = T::select(has_ms, T::select(over_ms, dlam_hard, dlam_soft), dlambda);
            new_lam = T::select(has_ms, T::select(over_ms, T::zero(), T::add(lam, dlam_soft)), new_lam);
        }
        dlambda = T::select(movable, dlambda, T::zero());
        lam = T::select(movable, new_lam, lam);
        T::store(&batch.lambda[i], lam);

        int mask_a = T::movemask(T::mask_and(movable, T::cmp_gt(im1, T::zero())));
        int mask_b = T::movemask(T::mask_and(movable, T::cmp_gt(im2, T::zero())));

        Vec3N<T> impulse = n * dlambda;
        if (mask_a) {
            Vec3N<T> nx1 = fmadd<T>(impulse, im1, x1);
            Vec3N<T> dtheta1 = simd::quat_rotate<T>(q1, ld1 * dlambda);
            QuatN<T> nq1 = simd::integrate_quat_world<T>(q1, dtheta1);
            nx1.scatter_masked(bodies.pos_x.data(), bodies.pos_y.data(), bodies.pos_z.data(), idx_a, ia, mask_a);
            nq1.scatter_masked(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_a, ia, mask_a);
        }
        if (mask_b) {
            Vec3N<T> nx2 = fmadd<T>(impulse.neg(), im2, x2);
            Vec3N<T> dtheta2 = simd::quat_rotate<T>(q2, ld2 * T::neg(dlambda));
            QuatN<T> nq2 = simd::integrate_quat_world<T>(q2, dtheta2);
            nx2.scatter_masked(bodies.pos_x.data(), bodies.pos_y.data(), bodies.pos_z.data(), idx_b, ib, mask_b);
            nq2.scatter_masked(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_b, ib, mask_b);
        }
    }
}

template <typename T>
void solve_angular_limit_batch_impl(RigidBodySoA &bodies, AngularBatchSoA &batch, float dt_s) {
    using F = typename T::FloatN;
    using I = typename T::IntN;
    using M = typename T::MaskN;

    const F inv_dt2 = T::set1(1.0f / (dt_s * dt_s));

    const I jt_st_v = T::set1_i(0);
    const I jt_hg_v = T::set1_i(1);
    const I jt_lk_v = T::set1_i(2);
    const I zero_i_v = T::set1_i(0);
    const M false_m = T::cmp_neq_i(zero_i_v, zero_i_v);

    for (int32_t i = 0; i < batch.count; i += T::kWidth) {
        const I jt = T::load_i(&batch.joint_type[i]);
        const M is_st = T::cmp_eq_i(jt, jt_st_v);
        const M is_hg = T::cmp_eq_i(jt, jt_hg_v);
        const M is_lk = T::cmp_eq_i(jt, jt_lk_v);
        const M any_valid = T::mask_or(is_st, T::mask_or(is_hg, is_lk));
        if (!T::any_true(any_valid)) {
            continue;
        }

        const int32_t *idx_a = &batch.body_a[i];
        const int32_t *idx_b = &batch.body_b[i];
        const I ia = T::load_i(idx_a);
        const I ib = T::load_i(idx_b);

        QuatN<T> q1 = QuatN<T>::gather(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_a, ia);
        QuatN<T> q2 = QuatN<T>::gather(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_b, ib);
        F im1 = T::gather(bodies.inv_mass.data(), idx_a, ia);
        F im2 = T::gather(bodies.inv_mass.data(), idx_b, ib);
        Vec3N<T> ii1 = Vec3N<T>::gather(bodies.inv_ix.data(), bodies.inv_iy.data(), bodies.inv_iz.data(), idx_a, ia);
        Vec3N<T> ii2 = Vec3N<T>::gather(bodies.inv_ix.data(), bodies.inv_iy.data(), bodies.inv_iz.data(), idx_b, ib);

        QuatN<T> fa = QuatN<T>::load(&batch.fa_x[i], &batch.fa_y[i], &batch.fa_z[i], &batch.fa_w[i]);
        QuatN<T> fb = QuatN<T>::load(&batch.fb_x[i], &batch.fb_y[i], &batch.fb_z[i], &batch.fb_w[i]);
        F comp = T::load(&batch.compliance[i]);
        F align_comp = T::load(&batch.align_compliance[i]);
        F lam_align = T::load(&batch.lambda_align[i]);
        F lam_limit = T::load(&batch.lambda_limit[i]);

        QuatN<T> out_q1 = q1;
        QuatN<T> out_q2 = q2;
        F out_lam_align = lam_align;
        F out_lam_limit = lam_limit;
        M any_modified = false_m;

        // --- Swing-Twist ---
        if (T::any_true(is_st)) {
            QuatN<T> st_q1 = q1;
            QuatN<T> st_q2 = q2;
            F lam_sw = lam_align;
            F lam_tw = lam_limit;

            const M en_sw = T::mask_and(is_st, T::cmp_neq_i(T::load_i(&batch.enable_swing[i]), zero_i_v));
            const M en_tw = T::mask_and(is_st, T::cmp_neq_i(T::load_i(&batch.enable_twist[i]), zero_i_v));
            const bool do_sw = T::any_true(en_sw);
            const bool do_tw = T::any_true(en_tw);
            bool sw_modified = false;

            QuatN<T> qj1, qrel;
            F tw_len2 = T::zero(), tw_inv = T::set1(1.0f);
            M tw_ok = false_m;

            if (do_sw || do_tw) {
                qj1 = simd::quat_mul<T>(st_q1, fa);
                QuatN<T> qj2 = simd::quat_mul<T>(st_q2, fb);
                qrel = simd::quat_mul<T>(simd::quat_conj<T>(qj1), qj2);
                M neg_w = T::cmp_lt(qrel.w, T::zero());
                qrel = {
                    T::select(neg_w, T::neg(qrel.x), qrel.x),
                    T::select(neg_w, T::neg(qrel.y), qrel.y),
                    T::select(neg_w, T::neg(qrel.z), qrel.z),
                    T::select(neg_w, T::neg(qrel.w), qrel.w),
                };
                tw_len2 = T::fmadd(qrel.y, qrel.y, T::mul(qrel.w, qrel.w));
                tw_ok = T::cmp_gt(tw_len2, T::set1(1e-10f));
                tw_inv = T::rsqrt_fast(T::max(tw_len2, T::set1(1e-10f)));
            }

            if (do_sw) {
                QuatN<T> q_twist{
                    T::zero(),
                    T::select(tw_ok, T::mul(qrel.y, tw_inv), T::zero()),
                    T::zero(),
                    T::select(tw_ok, T::mul(qrel.w, tw_inv), T::set1(1.0f)),
                };
                QuatN<T> q_swing = simd::quat_mul<T>(qrel, simd::quat_conj<T>(q_twist));
                M sw_neg_w = T::cmp_lt(q_swing.w, T::zero());
                q_swing = {
                    T::select(sw_neg_w, T::neg(q_swing.x), q_swing.x),
                    T::select(sw_neg_w, T::neg(q_swing.y), q_swing.y),
                    T::select(sw_neg_w, T::neg(q_swing.z), q_swing.z),
                    T::select(sw_neg_w, T::neg(q_swing.w), q_swing.w),
                };

                F s_norm = T::sqrt(T::fmadd(q_swing.x, q_swing.x, T::mul(q_swing.z, q_swing.z)));
                F psi = T::mul(T::set1(2.0f), simd::atan2_simd<T>(s_norm, q_swing.w));
                F inv_sn = T::div(T::set1(1.0f), T::max(s_norm, T::set1(1e-12f)));
                F psi_x = T::mul(psi, T::mul(q_swing.x, inv_sn));
                F psi_z = T::mul(psi, T::mul(q_swing.z, inv_sn));

                F lim_x = T::load(&batch.swing_x[i]);
                F lim_z = T::load(&batch.swing_z[i]);
                F rx = T::div(psi_x, lim_x);
                F rz = T::div(psi_z, lim_z);
                F ell = T::sqrt(T::fmadd(rx, rx, T::mul(rz, rz)));
                M violated = T::mask_and(en_sw, T::mask_and(T::cmp_gt(s_norm, T::set1(1e-7f)), T::cmp_gt(ell, T::set1(1.0f))));
                lam_sw = T::select(violated, lam_sw, T::zero());

                if (T::any_true(violated)) {
                    sw_modified = true;
                    any_modified = T::mask_or(any_modified, violated);
                    F scale = T::sub(T::div(T::set1(1.0f), T::max(ell, T::set1(1e-6f))), T::set1(1.0f));
                    Vec3N<T> corr_loc{
                        T::select(violated, T::mul(psi_x, scale), T::zero()),
                        T::zero(),
                        T::select(violated, T::mul(psi_z, scale), T::zero()),
                    };
                    Vec3N<T> corr_w = simd::quat_rotate<T>(qj1, corr_loc);

                    QuatN<T> nq1, nq2;
                    simd::solve_angular_pair_impulse<T>(st_q1, st_q2, ii1, ii2, corr_w, comp, inv_dt2, lam_sw, nq1, nq2);
                    st_q1 = {
                        T::select(violated, nq1.x, st_q1.x),
                        T::select(violated, nq1.y, st_q1.y),
                        T::select(violated, nq1.z, st_q1.z),
                        T::select(violated, nq1.w, st_q1.w),
                    };
                    st_q2 = {
                        T::select(violated, nq2.x, st_q2.x),
                        T::select(violated, nq2.y, st_q2.y),
                        T::select(violated, nq2.z, st_q2.z),
                        T::select(violated, nq2.w, st_q2.w),
                    };
                }
            }

            if (do_tw) {
                if (sw_modified) {
                    qj1 = simd::quat_mul<T>(st_q1, fa);
                    QuatN<T> qj2 = simd::quat_mul<T>(st_q2, fb);
                    qrel = simd::quat_mul<T>(simd::quat_conj<T>(qj1), qj2);
                    M neg_w = T::cmp_lt(qrel.w, T::zero());
                    qrel = {
                        T::select(neg_w, T::neg(qrel.x), qrel.x),
                        T::select(neg_w, T::neg(qrel.y), qrel.y),
                        T::select(neg_w, T::neg(qrel.z), qrel.z),
                        T::select(neg_w, T::neg(qrel.w), qrel.w),
                    };
                    tw_len2 = T::fmadd(qrel.y, qrel.y, T::mul(qrel.w, qrel.w));
                    tw_ok = T::cmp_gt(tw_len2, T::set1(1e-10f));
                    tw_inv = T::rsqrt_fast(T::max(tw_len2, T::set1(1e-10f)));
                }

                F ty = T::select(tw_ok, T::mul(qrel.y, tw_inv), T::zero());
                F tw = T::select(tw_ok, T::mul(qrel.w, tw_inv), T::set1(1.0f));
                F phi = T::mul(T::set1(2.0f), simd::atan2_simd<T>(ty, tw));

                F tmin = T::load(&batch.twist_min[i]);
                F tmax = T::load(&batch.twist_max[i]);
                F excess = T::select(
                    T::cmp_lt(phi, tmin),
                    T::sub(tmin, phi),
                    T::select(T::cmp_gt(phi, tmax), T::sub(tmax, phi), T::zero())
                );
                M tw_viol = T::mask_and(en_tw, T::cmp_gt(T::abs(excess), T::set1(1e-7f)));
                lam_tw = T::select(tw_viol, lam_tw, T::zero());

                if (T::any_true(tw_viol)) {
                    any_modified = T::mask_or(any_modified, tw_viol);
                    Vec3N<T> axis_y_world = simd::quat_rotate<T>(qj1, Vec3N<T>{T::zero(), T::set1(1.0f), T::zero()});
                    Vec3N<T> corr_tw = axis_y_world * T::select(tw_viol, excess, T::zero());

                    QuatN<T> nq1, nq2;
                    simd::solve_angular_pair_impulse<T>(st_q1, st_q2, ii1, ii2, corr_tw, comp, inv_dt2, lam_tw, nq1, nq2);
                    st_q1 = {
                        T::select(tw_viol, nq1.x, st_q1.x),
                        T::select(tw_viol, nq1.y, st_q1.y),
                        T::select(tw_viol, nq1.z, st_q1.z),
                        T::select(tw_viol, nq1.w, st_q1.w),
                    };
                    st_q2 = {
                        T::select(tw_viol, nq2.x, st_q2.x),
                        T::select(tw_viol, nq2.y, st_q2.y),
                        T::select(tw_viol, nq2.z, st_q2.z),
                        T::select(tw_viol, nq2.w, st_q2.w),
                    };
                }
            }

            if (T::any_true(T::mask_and(is_st, any_modified))) {
                out_q1 = {
                    T::select(is_st, st_q1.x, out_q1.x),
                    T::select(is_st, st_q1.y, out_q1.y),
                    T::select(is_st, st_q1.z, out_q1.z),
                    T::select(is_st, st_q1.w, out_q1.w),
                };
                out_q2 = {
                    T::select(is_st, st_q2.x, out_q2.x),
                    T::select(is_st, st_q2.y, out_q2.y),
                    T::select(is_st, st_q2.z, out_q2.z),
                    T::select(is_st, st_q2.w, out_q2.w),
                };
            }
            out_lam_align = T::select(is_st, lam_sw, out_lam_align);
            out_lam_limit = T::select(is_st, lam_tw, out_lam_limit);
        }

        // --- Hinge (local +X = hinge axis, local +Y = reference angle axis) ---
        if (T::any_true(is_hg)) {
            QuatN<T> hg_q1 = q1;
            QuatN<T> hg_q2 = q2;
            F lam_al = lam_align;
            F lam_hl = lam_limit;
            bool al_modified = false;

            // Step 1: Hinge axis alignment
            QuatN<T> qj1 = simd::quat_mul<T>(hg_q1, fa);
            QuatN<T> qj2 = simd::quat_mul<T>(hg_q2, fb);
            Vec3N<T> ux{T::set1(1.0f), T::zero(), T::zero()};
            Vec3N<T> uy{T::zero(), T::set1(1.0f), T::zero()};
            Vec3N<T> a1 = simd::quat_rotate<T>(qj1, ux);
            Vec3N<T> b1 = simd::quat_rotate<T>(qj1, uy);
            {
                Vec3N<T> a2 = simd::quat_rotate<T>(qj2, ux);
                Vec3N<T> ca = simd::cross<T>(a2, a1);
                F sin_a = T::sqrt(simd::dot<T>(ca, ca));
                F cos_a = simd::dot<T>(a1, a2);
                F ang = simd::atan2_simd<T>(sin_a, cos_a);
                M al_viol = T::mask_and(is_hg, T::cmp_gt(T::abs(ang), T::set1(1e-7f)));
                if (T::any_true(al_viol)) {
                    al_modified = true;
                    any_modified = T::mask_or(any_modified, al_viol);
                    M has_sin = T::cmp_gt(sin_a, T::set1(1e-6f));
                    Vec3N<T> axis_a = simd::select<T>(has_sin, ca * T::div(T::set1(1.0f), T::max(sin_a, T::set1(1e-6f))), b1);
                    Vec3N<T> corr_al = axis_a * T::select(is_hg, ang, T::zero());

                    QuatN<T> nq1, nq2;
                    simd::solve_angular_pair_impulse<T>(hg_q1, hg_q2, ii1, ii2, corr_al, align_comp, inv_dt2, lam_al, nq1, nq2);
                    hg_q1 = {
                        T::select(is_hg, nq1.x, hg_q1.x),
                        T::select(is_hg, nq1.y, hg_q1.y),
                        T::select(is_hg, nq1.z, hg_q1.z),
                        T::select(is_hg, nq1.w, hg_q1.w),
                    };
                    hg_q2 = {
                        T::select(is_hg, nq2.x, hg_q2.x),
                        T::select(is_hg, nq2.y, hg_q2.y),
                        T::select(is_hg, nq2.z, hg_q2.z),
                        T::select(is_hg, nq2.w, hg_q2.w),
                    };
                }
            }

            // Step 2: Hinge angle limit
            {
                if (al_modified) {
                    qj1 = simd::quat_mul<T>(hg_q1, fa);
                    qj2 = simd::quat_mul<T>(hg_q2, fb);
                    a1 = simd::quat_rotate<T>(qj1, ux);
                    b1 = simd::quat_rotate<T>(qj1, uy);
                }
                Vec3N<T> b2 = simd::quat_rotate<T>(qj2, uy);

                Vec3N<T> b2p = b2 - a1 * simd::dot<T>(b2, a1);
                F b2p_len2 = simd::dot<T>(b2p, b2p);
                b2p = b2p * T::rsqrt_fast(T::max(b2p_len2, T::set1(1e-12f)));

                F sin_phi = simd::dot<T>(simd::cross<T>(b1, b2p), a1);
                F cos_phi = simd::dot<T>(b1, b2p);
                F phi = simd::atan2_simd<T>(sin_phi, cos_phi);

                F hmin = T::load(&batch.hinge_min[i]);
                F hmax = T::load(&batch.hinge_max[i]);
                F hmid = T::mul(T::set1(0.5f), T::add(hmin, hmax));
                F hspan = T::mul(T::set1(0.5f), T::sub(hmax, hmin));
                F dphi = T::sub(phi, hmid);
                F turns = T::round_nearest(T::mul(dphi, T::set1(1.0f / kTwoPi)));
                F rel = T::fnmadd(turns, T::set1(kTwoPi), dphi);
                F excess = T::select(
                    T::cmp_lt(rel, T::neg(hspan)),
                    T::sub(T::neg(hspan), rel),
                    T::select(T::cmp_gt(rel, hspan), T::sub(hspan, rel), T::zero())
                );
                M hg_viol = T::mask_and(is_hg, T::cmp_gt(T::abs(excess), T::set1(1e-7f)));
                lam_hl = T::select(hg_viol, lam_hl, T::zero());

                if (T::any_true(hg_viol)) {
                    any_modified = T::mask_or(any_modified, hg_viol);
                    Vec3N<T> corr_hl = a1 * T::select(hg_viol, excess, T::zero());
                    QuatN<T> nq1, nq2;
                    simd::solve_angular_pair_impulse<T>(hg_q1, hg_q2, ii1, ii2, corr_hl, comp, inv_dt2, lam_hl, nq1, nq2);
                    hg_q1 = {
                        T::select(hg_viol, nq1.x, hg_q1.x),
                        T::select(hg_viol, nq1.y, hg_q1.y),
                        T::select(hg_viol, nq1.z, hg_q1.z),
                        T::select(hg_viol, nq1.w, hg_q1.w),
                    };
                    hg_q2 = {
                        T::select(hg_viol, nq2.x, hg_q2.x),
                        T::select(hg_viol, nq2.y, hg_q2.y),
                        T::select(hg_viol, nq2.z, hg_q2.z),
                        T::select(hg_viol, nq2.w, hg_q2.w),
                    };
                }
            }

            if (T::any_true(T::mask_and(is_hg, any_modified))) {
                out_q1 = {
                    T::select(is_hg, hg_q1.x, out_q1.x),
                    T::select(is_hg, hg_q1.y, out_q1.y),
                    T::select(is_hg, hg_q1.z, out_q1.z),
                    T::select(is_hg, hg_q1.w, out_q1.w),
                };
                out_q2 = {
                    T::select(is_hg, hg_q2.x, out_q2.x),
                    T::select(is_hg, hg_q2.y, out_q2.y),
                    T::select(is_hg, hg_q2.z, out_q2.z),
                    T::select(is_hg, hg_q2.w, out_q2.w),
                };
            }
            out_lam_align = T::select(is_hg, lam_al, out_lam_align);
            out_lam_limit = T::select(is_hg, lam_hl, out_lam_limit);
        }

        // --- Locked joint ---
        if (T::any_true(is_lk)) {
            QuatN<T> qj1 = simd::quat_mul<T>(q1, fa);
            QuatN<T> qj2 = simd::quat_mul<T>(q2, fb);
            QuatN<T> q_err = simd::quat_mul<T>(qj1, simd::quat_conj<T>(qj2));
            M neg_w = T::cmp_lt(q_err.w, T::zero());
            q_err = {
                T::select(neg_w, T::neg(q_err.x), q_err.x),
                T::select(neg_w, T::neg(q_err.y), q_err.y),
                T::select(neg_w, T::neg(q_err.z), q_err.z),
                T::select(neg_w, T::neg(q_err.w), q_err.w),
            };
            Vec3N<T> qv{q_err.x, q_err.y, q_err.z};
            F vlen = T::sqrt(simd::dot<T>(qv, qv));
            M lk_viol = T::mask_and(is_lk, T::cmp_gt(vlen, T::set1(1e-7f)));
            if (T::any_true(lk_viol)) {
                any_modified = T::mask_or(any_modified, lk_viol);
                F theta = T::mul(T::set1(2.0f), simd::atan2_simd<T>(vlen, q_err.w));
                Vec3N<T> corr_lk = qv * T::div(T::select(lk_viol, theta, T::zero()), T::max(vlen, T::set1(1e-12f)));

                F lam_lk = lam_align;
                QuatN<T> nq1, nq2;
                simd::solve_angular_pair_impulse<T>(q1, q2, ii1, ii2, corr_lk, comp, inv_dt2, lam_lk, nq1, nq2);

                out_q1 = {
                    T::select(lk_viol, nq1.x, out_q1.x),
                    T::select(lk_viol, nq1.y, out_q1.y),
                    T::select(lk_viol, nq1.z, out_q1.z),
                    T::select(lk_viol, nq1.w, out_q1.w),
                };
                out_q2 = {
                    T::select(lk_viol, nq2.x, out_q2.x),
                    T::select(lk_viol, nq2.y, out_q2.y),
                    T::select(lk_viol, nq2.z, out_q2.z),
                    T::select(lk_viol, nq2.w, out_q2.w),
                };
                out_lam_align = T::select(is_lk, lam_lk, out_lam_align);
            }
        }

        T::store(&batch.lambda_align[i], out_lam_align);
        T::store(&batch.lambda_limit[i], out_lam_limit);

        if (T::any_true(any_modified)) {
            int mask_a = T::movemask(T::mask_and(any_modified, T::cmp_gt(im1, T::zero())));
            int mask_b = T::movemask(T::mask_and(any_modified, T::cmp_gt(im2, T::zero())));
            if (mask_a) {
                out_q1.scatter_masked(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_a, ia, mask_a);
            }
            if (mask_b) {
                out_q2.scatter_masked(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_b, ib, mask_b);
            }
        }
    }

    // Exact scalar path for extended biomechanical joints (JOINT_ASYM_SWING_TWIST=4, JOINT_HINGE_TWIST=5)
    // Guarantees identical precision across Scalar / SSE4.2 / AVX2 / AVX-512 backends.
    if (!batch.has_extended) {
        return;
    }

    const float inv_dt2_s = 1.0f / (dt_s * dt_s);
    auto wrap_pi_s = [](float a) -> float {
        return std::atan2(std::sin(a), std::cos(a));
    };
    auto apply_ang_pair_s = [&](int32_t a, int32_t b, Quat &qa, Quat &qb, const Vec3 &corr_w, float comp_s, float &lam_io) {
        const float c_mag = length(corr_w);
        if (c_mag <= 1e-7f) {
            return;
        }
        const Vec3 n = corr_w / c_mag;
        const Vec3 lv1 = quat_inv_rotate(qa, n);
        const Vec3 ld1{lv1.x * bodies.inv_ix[a], lv1.y * bodies.inv_iy[a], lv1.z * bodies.inv_iz[a]};
        const Vec3 lv2 = quat_inv_rotate(qb, n);
        const Vec3 ld2{lv2.x * bodies.inv_ix[b], lv2.y * bodies.inv_iy[b], lv2.z * bodies.inv_iz[b]};
        const float w1 = (bodies.inv_mass[a] > 0.0f) ? dot(lv1, ld1) : 0.0f;
        const float w2 = (bodies.inv_mass[b] > 0.0f) ? dot(lv2, ld2) : 0.0f;
        const float w_sum = w1 + w2;
        if (w_sum <= 1e-12f) {
            return;
        }
        const float alpha_t = std::max(0.0f, comp_s) * inv_dt2_s;
        const float dlam = (c_mag - alpha_t * lam_io) / (w_sum + alpha_t);
        lam_io += dlam;
        if (bodies.inv_mass[a] > 0.0f) {
            qa = integrate_quat_scalar(qa, quat_rotate(qa, ld1 * (-dlam)));
        }
        if (bodies.inv_mass[b] > 0.0f) {
            qb = integrate_quat_scalar(qb, quat_rotate(qb, ld2 * dlam));
        }
    };

    for (int32_t k = 0; k < batch.count; ++k) {
        const int32_t jt = batch.joint_type[k];
        const float soft_rad = std::max(0.0f, batch.soft_zone_rad[k]);
        if (jt != 4 && jt != 5 && !(jt == 1 && soft_rad > 1e-4f)) {
            continue;
        }
        const int32_t a = batch.body_a[k];
        const int32_t b = batch.body_b[k];
        if (a < 0 || a >= bodies.active_count || b < 0 || b >= bodies.active_count) {
            continue;
        }
        Quat q1{bodies.quat_x[a], bodies.quat_y[a], bodies.quat_z[a], bodies.quat_w[a]};
        Quat q2{bodies.quat_x[b], bodies.quat_y[b], bodies.quat_z[b], bodies.quat_w[b]};
        const Quat fa{batch.fa_x[k], batch.fa_y[k], batch.fa_z[k], batch.fa_w[k]};
        const Quat fb{batch.fb_x[k], batch.fb_y[k], batch.fb_z[k], batch.fb_w[k]};
        const float comp_s = batch.compliance[k];
        const float align_comp_s = batch.align_compliance[k];
        float lam_a = batch.lambda_align[k];
        float lam_l = batch.lambda_limit[k];

        if (jt == 1) {
            // Progressive elastic soft-zone cushion inside hard JOINT_HINGE limits (SIMD already handles hard stop)
            const Vec3 ux{1.0f, 0.0f, 0.0f};
            const Vec3 uy{0.0f, 1.0f, 0.0f};
            const Quat qj1 = quat_mul(q1, fa);
            const Quat qj2 = quat_mul(q2, fb);
            const Vec3 a1 = quat_rotate(qj1, ux);
            const Vec3 b1 = quat_rotate(qj1, uy);
            const Vec3 b2 = quat_rotate(qj2, uy);
            Vec3 b2p = b2 - a1 * dot(b2, a1);
            const float b2p_l2 = length_sq(b2p);
            if (b2p_l2 > 1e-10f) {
                b2p = b2p / std::sqrt(b2p_l2);
                const float phi = std::atan2(dot(cross(b1, b2p), a1), dot(b1, b2p));
                const float hmin = batch.hinge_min[k];
                const float hmax = batch.hinge_max[k];
                const float hmid = 0.5f * (hmin + hmax);
                const float hspan = 0.5f * (hmax - hmin);
                const float eff_soft = std::min(soft_rad, 0.35f * std::max(0.05f, hspan));
                const float inner = hspan - eff_soft;
                const float rel = wrap_pi_s(phi - hmid);
                if (eff_soft > 1e-4f && std::abs(rel) > inner && std::abs(rel) <= hspan) {
                    const float sign_r = (rel >= 0.0f) ? 1.0f : -1.0f;
                    const float pen = (std::abs(rel) - inner);
                    const float u = std::min(1.0f, pen / eff_soft);
                    const float comp_soft = 0.015f / (u * u + 0.02f);
                    float lam_soft = 0.0f;
                    apply_ang_pair_s(a, b, q1, q2, a1 * (-sign_r * pen), comp_soft, lam_soft);
                    if (bodies.inv_mass[a] > 0.0f) {
                        bodies.quat_x[a] = q1.x;
                        bodies.quat_y[a] = q1.y;
                        bodies.quat_z[a] = q1.z;
                        bodies.quat_w[a] = q1.w;
                    }
                    if (bodies.inv_mass[b] > 0.0f) {
                        bodies.quat_x[b] = q2.x;
                        bodies.quat_y[b] = q2.y;
                        bodies.quat_z[b] = q2.z;
                        bodies.quat_w[b] = q2.w;
                    }
                }
            }
            continue;
        }

        if (jt == 4) {
            // --- JOINT_ASYM_SWING_TWIST: 4-quadrant elliptical cone with progressive soft-zone & hard outer stop ---
            Quat qj1 = quat_mul(q1, fa);
            Quat qj2 = quat_mul(q2, fb);
            Quat qrel = quat_mul(quat_conj(qj1), qj2);
            if (qrel.w < 0.0f) {
                qrel = {-qrel.x, -qrel.y, -qrel.z, -qrel.w};
            }
            if (batch.enable_swing[k]) {
                const float tw_l2 = qrel.y * qrel.y + qrel.w * qrel.w;
                Quat q_tw = (tw_l2 > 1e-10f)
                                ? Quat{0.0f, qrel.y / std::sqrt(tw_l2), 0.0f, qrel.w / std::sqrt(tw_l2)}
                                : Quat::identity();
                Quat q_sw = quat_mul(qrel, quat_conj(q_tw));
                if (q_sw.w < 0.0f) {
                    q_sw = {-q_sw.x, -q_sw.y, -q_sw.z, -q_sw.w};
                }
                const float sn = std::sqrt(q_sw.x * q_sw.x + q_sw.z * q_sw.z);
                if (sn > 1e-7f) {
                    const float psi = 2.0f * std::atan2(sn, q_sw.w);
                    const float px_in = psi * (q_sw.x / sn);
                    const float pz_in = psi * (q_sw.z / sn);
                    const float semi_x = std::max(1e-3f, (px_in >= 0.0f) ? batch.swing_x_pos[k] : batch.swing_x_neg[k]);
                    const float semi_z = std::max(1e-3f, (pz_in >= 0.0f) ? batch.swing_z_pos[k] : batch.swing_z_neg[k]);
                    const float rx = px_in / semi_x;
                    const float rz = pz_in / semi_z;
                    const float ell = std::sqrt(rx * rx + rz * rz);
                    const float r_lim = (ell > 1e-6f) ? (psi / ell) : std::min(semi_x, semi_z);
                    const float soft_frac = std::min(0.35f, std::max(0.0f, soft_rad / std::max(0.05f, r_lim)));
                    if (ell > 1.0f) {
                        // Outer hard anatomical limit (compliance = 0.0f blocks breaking even vs stiff effectors)
                        const float hx = px_in / ell;
                        const float hz = pz_in / ell;
                        const float gx = hx / (semi_x * semi_x);
                        const float gz = hz / (semi_z * semi_z);
                        const float glen = std::sqrt(gx * gx + gz * gz);
                        if (glen > 1e-12f) {
                            const float nx = gx / glen;
                            const float nz = gz / glen;
                            const float c_norm = (px_in - hx) * nx + (pz_in - hz) * nz;
                            if (c_norm > 1e-6f) {
                                const Vec3 corr_w = quat_rotate(qj1, {-c_norm * nx, 0.0f, -c_norm * nz});
                                apply_ang_pair_s(a, b, q1, q2, corr_w, 0.0f, lam_a);
                            }
                        }
                    } else if (soft_frac > 1e-4f && ell > (1.0f - soft_frac)) {
                        // Inner progressive elastic soft-zone cushioning
                        const float ell_in = 1.0f - soft_frac;
                        const float u = std::min(1.0f, (ell - ell_in) / soft_frac);
                        const float hx = px_in * (ell_in / ell);
                        const float hz = pz_in * (ell_in / ell);
                        const float gx = hx / (semi_x * semi_x);
                        const float gz = hz / (semi_z * semi_z);
                        const float glen = std::sqrt(gx * gx + gz * gz);
                        if (glen > 1e-12f) {
                            const float nx = gx / glen;
                            const float nz = gz / glen;
                            const float c_soft = (px_in - hx) * nx + (pz_in - hz) * nz;
                            if (c_soft > 1e-6f) {
                                const float comp_soft = 0.015f / (u * u + 0.02f);
                                float lam_soft = 0.0f;
                                const Vec3 corr_w = quat_rotate(qj1, {-c_soft * nx, 0.0f, -c_soft * nz});
                                apply_ang_pair_s(a, b, q1, q2, corr_w, comp_soft, lam_soft);
                            }
                        }
                        lam_a = 0.0f;
                    } else {
                        lam_a = 0.0f;
                    }
                } else {
                    lam_a = 0.0f;
                }
            }
            if (batch.enable_twist[k]) {
                qj1 = quat_mul(q1, fa);
                qj2 = quat_mul(q2, fb);
                qrel = quat_mul(quat_conj(qj1), qj2);
                if (qrel.w < 0.0f) {
                    qrel = {-qrel.x, -qrel.y, -qrel.z, -qrel.w};
                }
                const float tw_l2 = qrel.y * qrel.y + qrel.w * qrel.w;
                if (tw_l2 > 1e-10f) {
                    const float inv_tw = 1.0f / std::sqrt(tw_l2);
                    const float phi = 2.0f * std::atan2(qrel.y * inv_tw, qrel.w * inv_tw);
                    const float tmin = batch.twist_min[k];
                    const float tmax = batch.twist_max[k];
                    const float tmid = 0.5f * (tmin + tmax);
                    const float tspan = 0.5f * (tmax - tmin);
                    const float rel = wrap_pi_s(phi - tmid);
                    const float eff_soft = std::min(soft_rad, 0.35f * std::max(0.05f, tspan));
                    if (std::abs(rel) > tspan) {
                        const float excess = (rel < -tspan) ? (-tspan - rel) : (tspan - rel);
                        if (std::abs(excess) > 1e-6f) {
                            const Vec3 ay_w = quat_rotate(qj1, {0.0f, 1.0f, 0.0f});
                            apply_ang_pair_s(a, b, q1, q2, ay_w * excess, 0.0f, lam_l);
                        }
                    } else if (eff_soft > 1e-4f && std::abs(rel) > (tspan - eff_soft)) {
                        const float sign_r = (rel >= 0.0f) ? 1.0f : -1.0f;
                        const float pen = std::abs(rel) - (tspan - eff_soft);
                        const float u = std::min(1.0f, pen / eff_soft);
                        const float comp_soft = 0.015f / (u * u + 0.02f);
                        float lam_soft = 0.0f;
                        const Vec3 ay_w = quat_rotate(qj1, {0.0f, 1.0f, 0.0f});
                        apply_ang_pair_s(a, b, q1, q2, ay_w * (-sign_r * pen), comp_soft, lam_soft);
                        lam_l = 0.0f;
                    } else {
                        lam_l = 0.0f;
                    }
                }
            }
        } else {
            // --- JOINT_HINGE_TWIST (2-DOF elbow): lock varus/valgus ONLY, flex on +X, pronate/supinate on child +Y ---
            const Vec3 ux{1.0f, 0.0f, 0.0f};
            const Vec3 uy{0.0f, 1.0f, 0.0f};
            // Step 1: Enforce a1 · b2 = 0 (strict lock against sideways bend while keeping axial twist free)
            {
                const Quat qj1 = quat_mul(q1, fa);
                const Quat qj2 = quat_mul(q2, fb);
                const Vec3 a1 = quat_rotate(qj1, ux);
                const Vec3 b2 = quat_rotate(qj2, uy);
                const float dot_ab = std::min(1.0f, std::max(-1.0f, dot(a1, b2)));
                if (std::abs(dot_ab) > 1e-6f) {
                    Vec3 u_raw = cross(a1, b2);
                    float u_len = length(u_raw);
                    if (u_len <= 1e-6f && std::abs(dot_ab) > 0.5f) {
                        u_raw = quat_rotate(qj1, {0.0f, 0.0f, 1.0f});
                        u_len = length(u_raw);
                    }
                    if (u_len > 1e-6f) {
                        const float ang = std::asin(std::min(1.0f, std::max(-1.0f, dot_ab)));
                        apply_ang_pair_s(a, b, q1, q2, (u_raw / u_len) * ang, 0.0f, lam_a);
                    }
                } else {
                    lam_a = 0.0f;
                }
            }
            // Step 2: Flexion angle around a1 with midpoint S^1 wrapping + soft zone + hard stop
            {
                const Quat qj1 = quat_mul(q1, fa);
                const Quat qj2 = quat_mul(q2, fb);
                const Vec3 a1 = quat_rotate(qj1, ux);
                const Vec3 b1 = quat_rotate(qj1, uy);
                const Vec3 b2 = quat_rotate(qj2, uy);
                Vec3 b2p = b2 - a1 * dot(b2, a1);
                const float b2p_l2 = length_sq(b2p);
                if (b2p_l2 > 1e-10f) {
                    b2p = b2p / std::sqrt(b2p_l2);
                    const float phi = std::atan2(dot(cross(b1, b2p), a1), dot(b1, b2p));
                    const float hmin = batch.hinge_min[k];
                    const float hmax = batch.hinge_max[k];
                    const float hmid = 0.5f * (hmin + hmax);
                    const float hspan = 0.5f * (hmax - hmin);
                    const float rel = wrap_pi_s(phi - hmid);
                    const float eff_soft = std::min(soft_rad, 0.35f * std::max(0.05f, hspan));
                    if (std::abs(rel) > hspan) {
                        const float excess = (rel < -hspan) ? (-hspan - rel) : (hspan - rel);
                        if (std::abs(excess) > 1e-6f) {
                            float lam_flex = 0.0f;
                            apply_ang_pair_s(a, b, q1, q2, a1 * excess, 0.0f, lam_flex);
                        }
                    } else if (eff_soft > 1e-4f && std::abs(rel) > (hspan - eff_soft)) {
                        const float sign_r = (rel >= 0.0f) ? 1.0f : -1.0f;
                        const float pen = std::abs(rel) - (hspan - eff_soft);
                        const float u = std::min(1.0f, pen / eff_soft);
                        const float comp_soft = 0.015f / (u * u + 0.02f);
                        float lam_soft = 0.0f;
                        apply_ang_pair_s(a, b, q1, q2, a1 * (-sign_r * pen), comp_soft, lam_soft);
                    }
                }
            }
            // Step 3: Pronation/supination twist of child +X relative to parent +X around child +Y
            if (batch.enable_twist[k]) {
                const Quat qj1 = quat_mul(q1, fa);
                const Quat qj2 = quat_mul(q2, fb);
                const Vec3 a1 = quat_rotate(qj1, ux);
                const Vec3 a2 = quat_rotate(qj2, ux);
                const Vec3 b2 = quat_rotate(qj2, uy);
                Vec3 a1p = a1 - b2 * dot(a1, b2);
                Vec3 a2p = a2 - b2 * dot(a2, b2);
                const float l1 = length_sq(a1p);
                const float l2 = length_sq(a2p);
                if (l1 > 1e-10f && l2 > 1e-10f) {
                    a1p = a1p / std::sqrt(l1);
                    a2p = a2p / std::sqrt(l2);
                    const float tw = std::atan2(dot(cross(a1p, a2p), b2), dot(a1p, a2p));
                    const float tmin = batch.twist_min[k];
                    const float tmax = batch.twist_max[k];
                    const float tmid = 0.5f * (tmin + tmax);
                    const float tspan = 0.5f * (tmax - tmin);
                    const float rel = wrap_pi_s(tw - tmid);
                    const float eff_soft = std::min(soft_rad, 0.35f * std::max(0.05f, tspan));
                    if (std::abs(rel) > tspan) {
                        const float excess = (rel < -tspan) ? (-tspan - rel) : (tspan - rel);
                        if (std::abs(excess) > 1e-6f) {
                            apply_ang_pair_s(a, b, q1, q2, b2 * excess, 0.0f, lam_l);
                        }
                    } else if (eff_soft > 1e-4f && std::abs(rel) > (tspan - eff_soft)) {
                        const float sign_r = (rel >= 0.0f) ? 1.0f : -1.0f;
                        const float pen = std::abs(rel) - (tspan - eff_soft);
                        const float u = std::min(1.0f, pen / eff_soft);
                        const float comp_soft = 0.015f / (u * u + 0.02f);
                        float lam_soft = 0.0f;
                        apply_ang_pair_s(a, b, q1, q2, b2 * (-sign_r * pen), comp_soft, lam_soft);
                        lam_l = 0.0f;
                    } else {
                        lam_l = 0.0f;
                    }
                }
            }
        }

        (void)comp_s;
        (void)align_comp_s;

        batch.lambda_align[k] = lam_a;
        batch.lambda_limit[k] = lam_l;
        if (bodies.inv_mass[a] > 0.0f) {
            bodies.quat_x[a] = q1.x;
            bodies.quat_y[a] = q1.y;
            bodies.quat_z[a] = q1.z;
            bodies.quat_w[a] = q1.w;
        }
        if (bodies.inv_mass[b] > 0.0f) {
            bodies.quat_x[b] = q2.x;
            bodies.quat_y[b] = q2.y;
            bodies.quat_z[b] = q2.z;
            bodies.quat_w[b] = q2.w;
        }
    }
}

template <typename T>
void solve_pose_drive_batch_impl(RigidBodySoA &bodies, PoseDriveBatchSoA &batch, float dt_s) {
    using F = typename T::FloatN;
    using I = typename T::IntN;
    using M = typename T::MaskN;

    const F inv_dt2 = T::set1(1.0f / (dt_s * dt_s));

    for (int32_t i = 0; i < batch.count; i += T::kWidth) {
        F comp = T::load(&batch.compliance[i]);
        M comp_ok = T::cmp_lt(comp, T::set1(1e8f));
        if (!T::any_true(comp_ok)) {
            continue;
        }

        const int32_t *idx_a = &batch.body_a[i];
        const int32_t *idx_b = &batch.body_b[i];
        const I ia = T::load_i(idx_a);
        const I ib = T::load_i(idx_b);

        QuatN<T> q1 = QuatN<T>::gather(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_a, ia);
        QuatN<T> q2 = QuatN<T>::gather(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_b, ib);

        QuatN<T> tq = QuatN<T>::load(&batch.tq_x[i], &batch.tq_y[i], &batch.tq_z[i], &batch.tq_w[i]);
        QuatN<T> q_target = simd::quat_mul<T>(q1, tq);
        QuatN<T> q_err = simd::quat_mul<T>(q_target, simd::quat_conj<T>(q2));
        M neg_w = T::cmp_lt(q_err.w, T::zero());
        q_err = {
            T::select(neg_w, T::neg(q_err.x), q_err.x),
            T::select(neg_w, T::neg(q_err.y), q_err.y),
            T::select(neg_w, T::neg(q_err.z), q_err.z),
            T::select(neg_w, T::neg(q_err.w), q_err.w),
        };

        Vec3N<T> qv{q_err.x, q_err.y, q_err.z};
        F vlen = T::sqrt(simd::dot<T>(qv, qv));
        M active = T::mask_and(T::cmp_gt(vlen, T::set1(1e-7f)), comp_ok);
        if (!T::any_true(active)) {
            continue;
        }

        F im1 = T::gather(bodies.inv_mass.data(), idx_a, ia);
        F im2 = T::gather(bodies.inv_mass.data(), idx_b, ib);
        Vec3N<T> ii1 = Vec3N<T>::gather(bodies.inv_ix.data(), bodies.inv_iy.data(), bodies.inv_iz.data(), idx_a, ia);
        Vec3N<T> ii2 = Vec3N<T>::gather(bodies.inv_ix.data(), bodies.inv_iy.data(), bodies.inv_iz.data(), idx_b, ib);

        F theta = T::mul(T::set1(2.0f), simd::atan2_simd<T>(vlen, q_err.w));
        Vec3N<T> corr = qv * T::div(T::select(active, theta, T::zero()), T::max(vlen, T::set1(1e-12f)));

        F lam = T::load(&batch.lambda[i]);
        QuatN<T> nq1, nq2;
        simd::solve_angular_pair_impulse<T>(q1, q2, ii1, ii2, corr, comp, inv_dt2, lam, nq1, nq2);
        T::store(&batch.lambda[i], lam);

        int mask_a = T::movemask(T::mask_and(active, T::cmp_gt(im1, T::zero())));
        int mask_b = T::movemask(T::mask_and(active, T::cmp_gt(im2, T::zero())));
        if (mask_a) {
            nq1.scatter_masked(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_a, ia, mask_a);
        }
        if (mask_b) {
            nq2.scatter_masked(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_b, ib, mask_b);
        }
    }
}

template <typename T>
void solve_distance_batch_impl(RigidBodySoA &bodies, DistanceBatchSoA &batch, float dt_s) {
    using F = typename T::FloatN;
    using I = typename T::IntN;
    using M = typename T::MaskN;

    const F inv_dt2 = T::set1(1.0f / (dt_s * dt_s));

    for (int32_t i = 0; i < batch.count; i += T::kWidth) {
        const int32_t *idx_a = &batch.body_a[i];
        const int32_t *idx_b = &batch.body_b[i];
        const I ia = T::load_i(idx_a);
        const I ib = T::load_i(idx_b);

        Vec3N<T> x1 = Vec3N<T>::gather(bodies.pos_x.data(), bodies.pos_y.data(), bodies.pos_z.data(), idx_a, ia);
        Vec3N<T> x2 = Vec3N<T>::gather(bodies.pos_x.data(), bodies.pos_y.data(), bodies.pos_z.data(), idx_b, ib);
        QuatN<T> q1 = QuatN<T>::gather(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_a, ia);
        QuatN<T> q2 = QuatN<T>::gather(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_b, ib);

        Vec3N<T> r1_loc = Vec3N<T>::load(&batch.r1_x[i], &batch.r1_y[i], &batch.r1_z[i]);
        Vec3N<T> r2_loc = Vec3N<T>::load(&batch.r2_x[i], &batch.r2_y[i], &batch.r2_z[i]);
        Vec3N<T> r1 = simd::quat_rotate<T>(q1, r1_loc);
        Vec3N<T> r2 = simd::quat_rotate<T>(q2, r2_loc);
        Vec3N<T> delta = (x1 + r1) - (x2 + r2);

        F dist2 = simd::dot<T>(delta, delta);
        M dist_ok = T::cmp_gt(dist2, T::set1(1e-14f));
        F safe_d2 = T::max(dist2, T::set1(1e-14f));
        F inv_dist = T::rsqrt_fast(safe_d2);
        F dist = T::mul(safe_d2, inv_dist);

        F rest = T::load(&batch.rest_length[i]);
        F diff = T::sub(dist, rest);
        F s_comp = T::load(&batch.stretch_compliance[i]);
        F c_comp = T::load(&batch.compress_compliance[i]);

        M is_stretch = T::cmp_gt(diff, T::zero());
        F comp = T::select(is_stretch, s_comp, c_comp);
        M comp_enabled = T::cmp_ge(comp, T::zero());
        M cand = T::mask_and(T::mask_and(dist_ok, comp_enabled), T::cmp_gt(T::abs(diff), T::set1(1e-7f)));
        if (!T::any_true(cand)) {
            T::store(&batch.lambda[i], T::zero());
            continue;
        }

        F im1 = T::gather(bodies.inv_mass.data(), idx_a, ia);
        F im2 = T::gather(bodies.inv_mass.data(), idx_b, ib);
        Vec3N<T> ii1 = Vec3N<T>::gather(bodies.inv_ix.data(), bodies.inv_iy.data(), bodies.inv_iz.data(), idx_a, ia);
        Vec3N<T> ii2 = Vec3N<T>::gather(bodies.inv_ix.data(), bodies.inv_iy.data(), bodies.inv_iz.data(), idx_b, ib);

        Vec3N<T> n = delta * inv_dist;
        Vec3N<T> lv1 = simd::quat_inv_rotate<T>(q1, simd::cross<T>(r1, n));
        Vec3N<T> lv2 = simd::quat_inv_rotate<T>(q2, simd::cross<T>(r2, n));
        Vec3N<T> ld1{T::mul(lv1.x, ii1.x), T::mul(lv1.y, ii1.y), T::mul(lv1.z, ii1.z)};
        Vec3N<T> ld2{T::mul(lv2.x, ii2.x), T::mul(lv2.y, ii2.y), T::mul(lv2.z, ii2.z)};

        F w1 = T::add(im1, simd::dot<T>(lv1, ld1));
        F w2 = T::add(im2, simd::dot<T>(lv2, ld2));
        F w_sum = T::add(w1, w2);

        M active = T::mask_and(cand, T::cmp_gt(w_sum, T::set1(1e-12f)));
        if (!T::any_true(active)) {
            T::store(&batch.lambda[i], T::zero());
            continue;
        }

        F lam = T::load(&batch.lambda[i]);
        lam = T::select(active, lam, T::zero());
        F alpha_tilde = T::mul(T::max(comp, T::zero()), inv_dt2);
        F denom = T::max(T::add(w_sum, alpha_tilde), T::set1(1e-12f));
        F dlambda = T::div(T::neg(T::fmadd(alpha_tilde, lam, diff)), denom);
        dlambda = T::select(active, dlambda, T::zero());
        lam = T::add(lam, dlambda);
        T::store(&batch.lambda[i], lam);

        int mask_a = T::movemask(T::mask_and(active, T::cmp_gt(im1, T::zero())));
        int mask_b = T::movemask(T::mask_and(active, T::cmp_gt(im2, T::zero())));
        Vec3N<T> impulse = n * dlambda;
        if (mask_a) {
            Vec3N<T> nx1 = fmadd<T>(impulse, im1, x1);
            Vec3N<T> dtheta1 = simd::quat_rotate<T>(q1, ld1 * dlambda);
            QuatN<T> nq1 = simd::integrate_quat_world<T>(q1, dtheta1);
            nx1.scatter_masked(bodies.pos_x.data(), bodies.pos_y.data(), bodies.pos_z.data(), idx_a, ia, mask_a);
            nq1.scatter_masked(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_a, ia, mask_a);
        }
        if (mask_b) {
            Vec3N<T> nx2 = fmadd<T>(impulse.neg(), im2, x2);
            Vec3N<T> dtheta2 = simd::quat_rotate<T>(q2, ld2 * T::neg(dlambda));
            QuatN<T> nq2 = simd::integrate_quat_world<T>(q2, dtheta2);
            nx2.scatter_masked(bodies.pos_x.data(), bodies.pos_y.data(), bodies.pos_z.data(), idx_b, ib, mask_b);
            nq2.scatter_masked(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_b, ib, mask_b);
        }
    }
}

template <typename EmitFn>
inline void emit_point_vs_box_axes_scalar(
    int32_t body_idx,
    const Vec3 &pos_b,
    const Quat &q_b,
    const Vec3 &p_world,
    float r_b,
    const ColliderData &col,
    const Vec3 &col_ax0,
    const Vec3 &col_ax1,
    const Vec3 &col_ax2,
    const Vec3 &col_core,
    float col_cr,
    EmitFn &&emit
) {
    const Vec3 rel = p_world - col.pos;
    const Vec3 lp{dot(rel, col_ax0), dot(rel, col_ax1), dot(rel, col_ax2)};
    if (!col.inverted) {
        float sd = 0.0f;
        Vec3 n_loc;
        Vec3 surf_loc;
        eval_rounded_box_sdf(lp, col_core, col_cr, sd, n_loc, surf_loc);
        const float pen = r_b - sd;
        if (pen > 0.0f) {
            const Vec3 n = col_ax0 * n_loc.x + col_ax1 * n_loc.y + col_ax2 * n_loc.z;
            ContactRecord rec;
            rec.body_a = body_idx;
            rec.body_b = -1;
            rec.local_r_a = quat_inv_rotate(q_b, (p_world - n * r_b) - pos_b);
            rec.world_point_b = col.pos + col_ax0 * surf_loc.x + col_ax1 * surf_loc.y + col_ax2 * surf_loc.z;
            rec.normal = n;
            rec.collider_vel = col.vel;
            rec.penetration = pen;
            rec.friction = col.friction;
            rec.restitution = col.restitution;
            emit(rec);
        }
    } else {
        const Vec3 &he = col.half_extents;
        const float lim_x = std::max(0.001f, he.x - r_b);
        const float lim_y = std::max(0.001f, he.y - r_b);
        const float lim_z = std::max(0.001f, he.z - r_b);
        auto check_axis = [&](float val, float lim, int ax_i, float bound) {
            if (std::abs(val) > lim) {
                const float s = val > 0.0f ? -1.0f : 1.0f;
                const Vec3 &axis_w = (ax_i == 0) ? col_ax0 : ((ax_i == 1) ? col_ax1 : col_ax2);
                const Vec3 n = axis_w * s;
                Vec3 face_loc = lp;
                if (ax_i == 0) face_loc.x = -s * bound;
                else if (ax_i == 1) face_loc.y = -s * bound;
                else face_loc.z = -s * bound;
                ContactRecord rec;
                rec.body_a = body_idx;
                rec.body_b = -1;
                rec.local_r_a = quat_inv_rotate(q_b, (p_world - n * r_b) - pos_b);
                rec.world_point_b = col.pos + col_ax0 * face_loc.x + col_ax1 * face_loc.y + col_ax2 * face_loc.z;
                rec.normal = n;
                rec.collider_vel = col.vel;
                rec.penetration = std::abs(val) - lim;
                rec.friction = col.friction;
                rec.restitution = col.restitution;
                emit(rec);
            }
        };
        check_axis(lp.x, lim_x, 0, he.x);
        check_axis(lp.y, lim_y, 1, he.y);
        check_axis(lp.z, lim_z, 2, he.z);
    }
}

inline float quat_dot_scalar(const Quat &a, const Quat &b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

inline void quat_to_axes(const Quat &q, Vec3 &ax0, Vec3 &ax1, Vec3 &ax2) {
    const float xx = q.x * q.x;
    const float yy = q.y * q.y;
    const float zz = q.z * q.z;
    const float xy = q.x * q.y;
    const float xz = q.x * q.z;
    const float yz = q.y * q.z;
    const float wx = q.w * q.x;
    const float wy = q.w * q.y;
    const float wz = q.w * q.z;
    ax0 = {1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz), 2.0f * (xz - wy)};
    ax1 = {2.0f * (xy - wz), 1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx)};
    ax2 = {2.0f * (xz + wy), 2.0f * (yz - wx), 1.0f - 2.0f * (xx + yy)};
}

struct RelBoxFrame {
    // R = A^T * B: transforms a vector from B-local to A-local (and R^T transforms A-local to B-local)
    float r00, r01, r02;
    float r10, r11, r12;
    float r20, r21, r22;
    // t_ab = A^T * (pos_b - pos_a): origin of B in A-local
    float tx, ty, tz;

    inline Vec3 b_to_a(const Vec3 &pb) const {
        return {
            r00 * pb.x + r01 * pb.y + r02 * pb.z + tx,
            r10 * pb.x + r11 * pb.y + r12 * pb.z + ty,
            r20 * pb.x + r21 * pb.y + r22 * pb.z + tz,
        };
    }
    inline Vec3 a_to_b(const Vec3 &pa, const Vec3 &t_ba) const {
        return {
            r00 * pa.x + r10 * pa.y + r20 * pa.z + t_ba.x,
            r01 * pa.x + r11 * pa.y + r21 * pa.z + t_ba.y,
            r02 * pa.x + r12 * pa.y + r22 * pa.z + t_ba.z,
        };
    }
    inline Vec3 compute_t_ba() const {
        return {
            -(tx * r00 + ty * r10 + tz * r20),
            -(tx * r01 + ty * r11 + tz * r21),
            -(tx * r02 + ty * r12 + tz * r22),
        };
    }
};

inline void compute_rel_box_frame(
    const Vec3 &pos_a, const Vec3 &a0, const Vec3 &a1, const Vec3 &a2,
    const Vec3 &pos_b, const Vec3 &b0, const Vec3 &b1, const Vec3 &b2,
    RelBoxFrame &out
) {
    const Vec3 d = pos_b - pos_a;
    out.tx = dot(d, a0);
    out.ty = dot(d, a1);
    out.tz = dot(d, a2);
    out.r00 = dot(a0, b0); out.r01 = dot(a0, b1); out.r02 = dot(a0, b2);
    out.r10 = dot(a1, b0); out.r11 = dot(a1, b1); out.r12 = dot(a1, b2);
    out.r20 = dot(a2, b0); out.r21 = dot(a2, b1); out.r22 = dot(a2, b2);
}

/// Conservative 15-axis OBB Separating Axis Test from precomputed RelBoxFrame.
inline bool obb_overlap_sat_rel(
    const RelBoxFrame &f,
    const Vec3 &he_a,
    const Vec3 &he_b,
    float margin
) {
    const float ar00 = std::abs(f.r00) + 1e-5f, ar01 = std::abs(f.r01) + 1e-5f, ar02 = std::abs(f.r02) + 1e-5f;
    const float ar10 = std::abs(f.r10) + 1e-5f, ar11 = std::abs(f.r11) + 1e-5f, ar12 = std::abs(f.r12) + 1e-5f;
    const float ar20 = std::abs(f.r20) + 1e-5f, ar21 = std::abs(f.r21) + 1e-5f, ar22 = std::abs(f.r22) + 1e-5f;

    const float ax = he_a.x, ay = he_a.y, az = he_a.z;
    const float bx = he_b.x, by = he_b.y, bz = he_b.z;
    const float tx = f.tx, ty = f.ty, tz = f.tz;

    // 3 face axes of A
    if (std::abs(tx) > ax + margin + bx * ar00 + by * ar01 + bz * ar02) return false;
    if (std::abs(ty) > ay + margin + bx * ar10 + by * ar11 + bz * ar12) return false;
    if (std::abs(tz) > az + margin + bx * ar20 + by * ar21 + bz * ar22) return false;

    // 3 face axes of B
    if (std::abs(tx * f.r00 + ty * f.r10 + tz * f.r20) > (ax * ar00 + ay * ar10 + az * ar20) + bx + margin) return false;
    if (std::abs(tx * f.r01 + ty * f.r11 + tz * f.r21) > (ax * ar01 + ay * ar11 + az * ar21) + by + margin) return false;
    if (std::abs(tx * f.r02 + ty * f.r12 + tz * f.r22) > (ax * ar02 + ay * ar12 + az * ar22) + bz + margin) return false;

    // 9 edge-edge cross axes A_i x B_j
    const float ex = ax + margin, ey = ay + margin, ez = az + margin;
    if (std::abs(tz * f.r10 - ty * f.r20) > ey * ar20 + ez * ar10 + by * ar02 + bz * ar01) return false;
    if (std::abs(tz * f.r11 - ty * f.r21) > ey * ar21 + ez * ar11 + bx * ar02 + bz * ar00) return false;
    if (std::abs(tz * f.r12 - ty * f.r22) > ey * ar22 + ez * ar12 + bx * ar01 + by * ar00) return false;

    if (std::abs(tx * f.r20 - tz * f.r00) > ex * ar20 + ez * ar00 + by * ar12 + bz * ar11) return false;
    if (std::abs(tx * f.r21 - tz * f.r01) > ex * ar21 + ez * ar01 + bx * ar12 + bz * ar10) return false;
    if (std::abs(tx * f.r22 - tz * f.r02) > ex * ar22 + ez * ar02 + bx * ar11 + by * ar10) return false;

    if (std::abs(ty * f.r00 - tx * f.r10) > ex * ar10 + ey * ar00 + by * ar22 + bz * ar21) return false;
    if (std::abs(ty * f.r01 - tx * f.r11) > ex * ar11 + ey * ar01 + bx * ar22 + bz * ar20) return false;
    if (std::abs(ty * f.r02 - tx * f.r12) > ex * ar12 + ey * ar02 + bx * ar21 + by * ar20) return false;

    return true;
}

inline int gather_unique_core_points(const Vec3 &core, Vec3 (&pts)[8]) {
    const int nx = core.x > 1e-5f ? 2 : 1;
    const int ny = core.y > 1e-5f ? 2 : 1;
    const int nz = core.z > 1e-5f ? 2 : 1;
    int count = 0;
    for (int ix = 0; ix < nx; ++ix) {
        const float px = (nx == 1) ? 0.0f : (ix == 0 ? -core.x : core.x);
        for (int iy = 0; iy < ny; ++iy) {
            const float py = (ny == 1) ? 0.0f : (iy == 0 ? -core.y : core.y);
            for (int iz = 0; iz < nz; ++iz) {
                const float pz = (nz == 1) ? 0.0f : (iz == 0 ? -core.z : core.z);
                pts[count++] = {px, py, pz};
            }
        }
    }
    return count;
}

inline void collide_box_body_vs_collider_scalar(
    int32_t b_idx,
    const RigidBodySoA &bodies,
    const ColliderData &col,
    const Vec3 &col_ax0,
    const Vec3 &col_ax1,
    const Vec3 &col_ax2,
    const Vec3 &col_c0,
    const Vec3 &col_c1,
    const Vec3 &col_core,
    float col_cr,
    float col_br,
    std::vector<ContactRecord> &out
) {
    const Vec3 bpos{bodies.pos_x[b_idx], bodies.pos_y[b_idx], bodies.pos_z[b_idx]};
    const Quat bq_body{bodies.quat_x[b_idx], bodies.quat_y[b_idx], bodies.quat_z[b_idx], bodies.quat_w[b_idx]};
    const Quat sq{bodies.shape_qx[b_idx], bodies.shape_qy[b_idx], bodies.shape_qz[b_idx], bodies.shape_qw[b_idx]};
    const Quat bq_shape = quat_mul(bq_body, sq);
    const Vec3 body_core{bodies.box_core_x[b_idx], bodies.box_core_y[b_idx], bodies.box_core_z[b_idx]};
    const float body_cr = bodies.box_eff_cr[b_idx];
    const float body_br = bodies.body_bound_r[b_idx];

    Vec3 ba0, ba1, ba2;
    quat_to_axes(bq_shape, ba0, ba1, ba2);

    if (col.shape_type == ColliderShapeType::COL_PLANE) {
        const Vec3 pn = col.inverted ? -col_ax1 : col_ax1;
        const Vec3 pn_r_loc = quat_inv_rotate(bq_body, pn * body_cr);
        Vec3 pts[8];
        const int n_pts = gather_unique_core_points(body_core, pts);
        for (int p = 0; p < n_pts; ++p) {
            const Vec3 world_c = bpos + ba0 * pts[p].x + ba1 * pts[p].y + ba2 * pts[p].z;
            const float d = dot(world_c - col.pos, pn);
            const float pen = body_cr - d;
            if (pen > 0.0f) {
                ContactRecord rec;
                rec.body_a = b_idx;
                rec.body_b = -1;
                rec.local_r_a = quat_rotate(sq, pts[p]) - pn_r_loc;
                rec.world_point_b = world_c - pn * d;
                rec.normal = pn;
                rec.collider_vel = col.vel;
                rec.penetration = pen;
                rec.friction = col.friction;
                rec.restitution = col.restitution;
                out.push_back(rec);
            }
        }
        return;
    }

    if (col.shape_type == ColliderShapeType::COL_SPHERE) {
        if (!col.inverted) {
            const float bound_r = body_br + col.radius;
            const Vec3 rel = col.pos - bpos;
            if (length_sq(rel) > bound_r * bound_r) {
                return;
            }
            const Vec3 lp{dot(rel, ba0), dot(rel, ba1), dot(rel, ba2)};
            float sd = 0.0f;
            Vec3 n_box_loc, surf_box_loc;
            eval_rounded_box_sdf(lp, body_core, body_cr, sd, n_box_loc, surf_box_loc);
            const float pen = col.radius - sd;
            if (pen > 0.0f) {
                const Vec3 n_world = -(ba0 * n_box_loc.x + ba1 * n_box_loc.y + ba2 * n_box_loc.z);
                ContactRecord rec;
                rec.body_a = b_idx;
                rec.body_b = -1;
                rec.local_r_a = quat_rotate(sq, surf_box_loc);
                rec.world_point_b = col.pos + n_world * col.radius;
                rec.normal = n_world;
                rec.collider_vel = col.vel;
                rec.penetration = pen;
                rec.friction = col.friction;
                rec.restitution = col.restitution;
                out.push_back(rec);
            }
        } else {
            Vec3 pts[8];
            const int n_pts = gather_unique_core_points(body_core, pts);
            for (int p = 0; p < n_pts; ++p) {
                const Vec3 world_c = bpos + ba0 * pts[p].x + ba1 * pts[p].y + ba2 * pts[p].z;
                const Vec3 diff = col.pos - world_c;
                const float d = length(diff);
                const float pen = (d + body_cr) - col.radius;
                if (pen > 0.0f) {
                    const Vec3 n = d > 1e-6f ? (diff / d) : Vec3{0.0f, 1.0f, 0.0f};
                    ContactRecord rec;
                    rec.body_a = b_idx;
                    rec.body_b = -1;
                    rec.local_r_a = quat_rotate(sq, pts[p]) - quat_inv_rotate(bq_body, n * body_cr);
                    rec.world_point_b = col.pos - n * col.radius;
                    rec.normal = n;
                    rec.collider_vel = col.vel;
                    rec.penetration = pen;
                    rec.friction = col.friction;
                    rec.restitution = col.restitution;
                    out.push_back(rec);
                }
            }
        }
        return;
    }

    if (col.shape_type == ColliderShapeType::COL_CAPSULE) {
        if (!col.inverted) {
            const float bound_r = body_br + col.radius + col.half_height;
            if (length_sq(bpos - col.pos) > bound_r * bound_r) {
                return;
            }
            const Vec3 r0 = col_c0 - bpos;
            const Vec3 r1 = col_c1 - bpos;
            const Vec3 l0{dot(r0, ba0), dot(r0, ba1), dot(r0, ba2)};
            const Vec3 l1{dot(r1, ba0), dot(r1, ba1), dot(r1, ba2)};
            const Vec3 body_he{body_core.x + body_cr, body_core.y + body_cr, body_core.z + body_cr};
            if (std::min(l0.x, l1.x) > body_he.x + col.radius || std::max(l0.x, l1.x) < -(body_he.x + col.radius) ||
                std::min(l0.y, l1.y) > body_he.y + col.radius || std::max(l0.y, l1.y) < -(body_he.y + col.radius) ||
                std::min(l0.z, l1.z) > body_he.z + col.radius || std::max(l0.z, l1.z) < -(body_he.z + col.radius)) {
                return;
            }
            const float t_mid = closest_t_segment_rounded_box(l0, l1, body_core, body_cr);

            auto test_cap_t = [&](float t) {
                const Vec3 pt_loc = lerp(l0, l1, t);
                float sd = 0.0f;
                Vec3 n_box_loc, surf_box_loc;
                eval_rounded_box_sdf(pt_loc, body_core, body_cr, sd, n_box_loc, surf_box_loc);
                const float pen = col.radius - sd;
                if (pen > 0.0f) {
                    const Vec3 pt_w = lerp(col_c0, col_c1, t);
                    const Vec3 n_world = -(ba0 * n_box_loc.x + ba1 * n_box_loc.y + ba2 * n_box_loc.z);
                    ContactRecord rec;
                    rec.body_a = b_idx;
                    rec.body_b = -1;
                    rec.local_r_a = quat_rotate(sq, surf_box_loc);
                    rec.world_point_b = pt_w + n_world * col.radius;
                    rec.normal = n_world;
                    rec.collider_vel = col.vel;
                    rec.penetration = pen;
                    rec.friction = col.friction;
                    rec.restitution = col.restitution;
                    out.push_back(rec);
                }
            };
            test_cap_t(t_mid);
            if (t_mid > 0.05f) {
                test_cap_t(0.0f);
            }
            if (t_mid < 0.95f) {
                test_cap_t(1.0f);
            }
        } else {
            Vec3 pts[8];
            const int n_pts = gather_unique_core_points(body_core, pts);
            const Vec3 cap_seg = col_c1 - col_c0;
            const float e = length_sq(cap_seg);
            for (int p = 0; p < n_pts; ++p) {
                const Vec3 world_c = bpos + ba0 * pts[p].x + ba1 * pts[p].y + ba2 * pts[p].z;
                const float t = (e > 1e-12f) ? std::min(1.0f, std::max(0.0f, dot(world_c - col_c0, cap_seg) / e)) : 0.0f;
                const Vec3 pc = (e > 1e-12f) ? (col_c0 + cap_seg * t) : col.pos;
                const Vec3 diff = pc - world_c;
                const float d = length(diff);
                const float pen = (d + body_cr) - col.radius;
                if (pen > 0.0f) {
                    const Vec3 n = d > 1e-6f ? (diff / d) : Vec3{0.0f, 1.0f, 0.0f};
                    ContactRecord rec;
                    rec.body_a = b_idx;
                    rec.body_b = -1;
                    rec.local_r_a = quat_rotate(sq, pts[p]) - quat_inv_rotate(bq_body, n * body_cr);
                    rec.world_point_b = pc - n * col.radius;
                    rec.normal = n;
                    rec.collider_vel = col.vel;
                    rec.penetration = pen;
                    rec.friction = col.friction;
                    rec.restitution = col.restitution;
                    out.push_back(rec);
                }
            }
        }
        return;
    }

    // COL_BOX or COL_ROUNDED_BOX
    if (col.inverted) {
        Vec3 body_pts[8];
        const int n_bpts = gather_unique_core_points(body_core, body_pts);
        auto push_out = [&](const ContactRecord &rec) { out.push_back(rec); };
        for (int p = 0; p < n_bpts; ++p) {
            const Vec3 world_c = bpos + ba0 * body_pts[p].x + ba1 * body_pts[p].y + ba2 * body_pts[p].z;
            emit_point_vs_box_axes_scalar(
                b_idx, bpos, bq_body, world_c, body_cr, col, col_ax0, col_ax1, col_ax2, col_core, col_cr, push_out
            );
        }
        return;
    }

    const float bound_r = body_br + col_br;
    if (length_sq(bpos - col.pos) > bound_r * bound_r) {
        return;
    }
    RelBoxFrame rf;
    compute_rel_box_frame(bpos, ba0, ba1, ba2, col.pos, col_ax0, col_ax1, col_ax2, rf);
    const Vec3 body_he{body_core.x + body_cr, body_core.y + body_cr, body_core.z + body_cr};
    const Vec3 col_he{col_core.x + col_cr, col_core.y + col_cr, col_core.z + col_cr};
    if (!obb_overlap_sat_rel(rf, body_he, col_he, 0.0f)) {
        return;
    }

    const Vec3 t_ba = rf.compute_t_ba();
    Vec3 body_pts[8];
    const int n_bpts = gather_unique_core_points(body_core, body_pts);

    // Stack buffer for corner hits (max 8 corners + 1 center = 9, zero heap alloc!)
    const size_t start_sz = out.size();
    ContactRecord corner_hits[9];
    int corner_count = 0;

    auto test_body_local_pt = [&](const Vec3 &pt_loc) {
        const Vec3 lp = rf.a_to_b(pt_loc, t_ba);
        float sd = 0.0f;
        Vec3 n_loc, surf_loc;
        eval_rounded_box_sdf(lp, col_core, col_cr, sd, n_loc, surf_loc);
        const float pen = body_cr - sd;
        if (pen > 0.0f && corner_count < 9) {
            const Vec3 n = col_ax0 * n_loc.x + col_ax1 * n_loc.y + col_ax2 * n_loc.z;
            ContactRecord &rec = corner_hits[corner_count++];
            rec.body_a = b_idx;
            rec.body_b = -1;
            rec.local_r_a = quat_rotate(sq, pt_loc) - quat_inv_rotate(bq_body, n * body_cr);
            rec.world_point_b = col.pos + col_ax0 * surf_loc.x + col_ax1 * surf_loc.y + col_ax2 * surf_loc.z;
            rec.normal = n;
            rec.collider_vel = col.vel;
            rec.penetration = pen;
            rec.friction = col.friction;
            rec.restitution = col.restitution;
        }
    };
    for (int p = 0; p < n_bpts; ++p) {
        test_body_local_pt(body_pts[p]);
    }
    if (n_bpts > 1) {
        test_body_local_pt({0.0f, 0.0f, 0.0f});
    }

    float max_corner_pen = 0.0f;
    if (corner_count <= 4) {
        for (int k = 0; k < corner_count; ++k) {
            max_corner_pen = std::max(max_corner_pen, corner_hits[k].penetration);
            out.push_back(corner_hits[k]);
        }
    } else {
        std::sort(corner_hits, corner_hits + corner_count, [](const ContactRecord &a, const ContactRecord &b) {
            return a.penetration > b.penetration;
        });
        max_corner_pen = corner_hits[0].penetration;
        for (int k = 0; k < 4; ++k) {
            out.push_back(corner_hits[k]);
        }
    }

    // Symmetrically check Collider's unique core corners against Body SDF (emit deepest penetrating hit)
    Vec3 col_pts[8];
    const int n_cpts = gather_unique_core_points(col_core, col_pts);
    float best_col_pen = 0.0f;
    int best_col_idx = -1;
    Vec3 best_n_loc{0.0f, 1.0f, 0.0f};
    Vec3 best_surf_loc{0.0f, 0.0f, 0.0f};
    for (int p = 0; p < n_cpts; ++p) {
        const Vec3 c_in_b = rf.b_to_a(col_pts[p]);
        float sd = 0.0f;
        Vec3 n_box_loc, surf_box_loc;
        eval_rounded_box_sdf(c_in_b, body_core, body_cr, sd, n_box_loc, surf_box_loc);
        const float pen = col_cr - sd;
        if (pen > best_col_pen) {
            best_col_pen = pen;
            best_col_idx = p;
            best_n_loc = n_box_loc;
            best_surf_loc = surf_box_loc;
        }
    }
    if (best_col_idx >= 0 && (out.size() == start_sz || best_col_pen >= max_corner_pen * 0.90f)) {
        const Vec3 &cp = col_pts[best_col_idx];
        const Vec3 cw = col.pos + col_ax0 * cp.x + col_ax1 * cp.y + col_ax2 * cp.z;
        const Vec3 n_world = -(ba0 * best_n_loc.x + ba1 * best_n_loc.y + ba2 * best_n_loc.z);
        ContactRecord best_col_rec;
        best_col_rec.body_a = b_idx;
        best_col_rec.body_b = -1;
        best_col_rec.local_r_a = quat_rotate(sq, best_surf_loc);
        best_col_rec.world_point_b = cw + n_world * col_cr;
        best_col_rec.normal = n_world;
        best_col_rec.collider_vel = col.vel;
        best_col_rec.penetration = best_col_pen;
        best_col_rec.friction = col.friction;
        best_col_rec.restitution = col.restitution;
        out.push_back(best_col_rec);
    }
}

template <typename T>
void detect_analytical_contacts_impl(
    const RigidBodySoA &bodies,
    const ColliderData *colliders,
    int32_t collider_count,
    std::vector<ContactRecord> &out_contacts
) {
    using F = typename T::FloatN;
    using I = typename T::IntN;
    using M = typename T::MaskN;

    if (collider_count <= 0 || bodies.active_count <= 0) {
        return;
    }

    const I kin_mode_v = T::set1_i(0);
    const I sph_type_v = T::set1_i(1);
    const I box_type_v = T::set1_i(2);
    const I rbox_type_v = T::set1_i(3);

    for (int32_t c_idx = 0; c_idx < collider_count; ++c_idx) {
        const ColliderData &col = colliders[c_idx];
        if (!col.enabled) {
            continue;
        }

        // Hoist per-collider orthonormal basis & shape precomputations outside the body loop
        Vec3 col_ax0, col_ax1, col_ax2;
        quat_to_axes(col.quat, col_ax0, col_ax1, col_ax2);
        const Vec3 col_c0 = col.pos - col_ax1 * col.half_height;
        const Vec3 col_c1 = col.pos + col_ax1 * col.half_height;

        Vec3 col_core = col.core_he;
        float col_cr = col.eff_cr;
        float col_br = col.bound_radius;
        if (col_br <= 0.0f) {
            ColliderData tmp = col;
            prepare_collider(tmp);
            col_core = tmp.core_he;
            col_cr = tmp.eff_cr;
            col_br = tmp.bound_radius;
        }
        const bool can_sphere_cull = (!col.inverted) && (col.shape_type != ColliderShapeType::COL_PLANE);

        const Vec3N<T> cpos = Vec3N<T>::set1(col.pos);
        const Vec3N<T> c0_v = Vec3N<T>::set1(col_c0);
        const Vec3N<T> c1_v = Vec3N<T>::set1(col_c1);
        const F c_rad = T::set1(col.radius);
        const F col_br_v = T::set1(col_br);

        for (int32_t i = 0; i < bodies.padded_count; i += T::kWidth) {
            const I mode = T::load_i(&bodies.body_mode[i]);
            const M is_dyn = T::cmp_neq_i(mode, kin_mode_v);
            const M layer_ok = T::cmp_u32_mask_intersect(&bodies.collision_mask[i], col.collision_layer);
            M cand_mask = T::mask_and(is_dyn, layer_ok);
            if (!T::any_true(cand_mask)) {
                continue;
            }

            Vec3N<T> pos = Vec3N<T>::load(&bodies.pos_x[i], &bodies.pos_y[i], &bodies.pos_z[i]);
            if (can_sphere_cull) {
                Vec3N<T> dp_col = pos - cpos;
                F dist2_col = simd::dot<T>(dp_col, dp_col);
                F r_bound = T::add(T::load(&bodies.body_bound_r[i]), col_br_v);
                cand_mask = T::mask_and(cand_mask, T::cmp_le(dist2_col, T::mul(r_bound, r_bound)));
                if (!T::any_true(cand_mask)) {
                    continue;
                }
            }

            I stype = T::load_i(&bodies.shape_type[i]);
            M is_box_or_rbox = T::mask_or(T::cmp_eq_i(stype, box_type_v), T::cmp_eq_i(stype, rbox_type_v));
            M non_box_cand = T::mask_and(cand_mask, T::mask_not(is_box_or_rbox));
            M box_cand = T::mask_and(cand_mask, is_box_or_rbox);

            if (T::any_true(non_box_cand)) {
                auto emit_lanes = [&](int hit_mask, const Vec3N<T> &p_body_v, const Vec3N<T> &p_col_v, const Vec3N<T> &n_v, F pen_v) {
                    if (!hit_mask) {
                        return;
                    }
                    alignas(64) float bx[kSimdLaneWidth], by[kSimdLaneWidth], bz[kSimdLaneWidth];
                    alignas(64) float cx[kSimdLaneWidth], cy[kSimdLaneWidth], cz[kSimdLaneWidth];
                    alignas(64) float nx[kSimdLaneWidth], ny[kSimdLaneWidth], nz[kSimdLaneWidth], pv[kSimdLaneWidth];
                    p_body_v.store(bx, by, bz);
                    p_col_v.store(cx, cy, cz);
                    n_v.store(nx, ny, nz);
                    T::store(pv, pen_v);

                    uint32_t bits = static_cast<uint32_t>(hit_mask);
                    while (bits) {
                        const int lane = ctz_u32(bits);
                        bits &= (bits - 1u);
                        const int32_t b_idx = i + lane;
                        if (b_idx >= bodies.active_count) {
                            continue;
                        }
                        const Vec3 bpos{bodies.pos_x[b_idx], bodies.pos_y[b_idx], bodies.pos_z[b_idx]};
                        const Quat bq{bodies.quat_x[b_idx], bodies.quat_y[b_idx], bodies.quat_z[b_idx], bodies.quat_w[b_idx]};
                        const Vec3 n{nx[lane], ny[lane], nz[lane]};
                        const Vec3 pb{bx[lane], by[lane], bz[lane]};
                        ContactRecord rec;
                        rec.body_a = b_idx;
                        rec.body_b = -1;
                        rec.local_r_a = quat_inv_rotate(bq, (pb - n * bodies.shape_radius[b_idx]) - bpos);
                        rec.world_point_b = {cx[lane], cy[lane], cz[lane]};
                        rec.normal = n;
                        rec.collider_vel = col.vel;
                        rec.penetration = pv[lane];
                        rec.friction = col.friction;
                        rec.restitution = col.restitution;
                        out_contacts.push_back(rec);
                    }
                };

                if (col.shape_type == ColliderShapeType::COL_BOX ||
                    col.shape_type == ColliderShapeType::COL_ROUNDED_BOX) {
                    auto push_out = [&](const ContactRecord &rec) { out_contacts.push_back(rec); };
                    uint32_t nb_bits = static_cast<uint32_t>(T::movemask(non_box_cand));
                    while (nb_bits) {
                        const int lane = ctz_u32(nb_bits);
                        nb_bits &= (nb_bits - 1u);
                        const int32_t b_idx = i + lane;
                        if (b_idx >= bodies.active_count) {
                            continue;
                        }
                        const Vec3 bpos{bodies.pos_x[b_idx], bodies.pos_y[b_idx], bodies.pos_z[b_idx]};
                        const Quat bq{bodies.quat_x[b_idx], bodies.quat_y[b_idx], bodies.quat_z[b_idx], bodies.quat_w[b_idx]};
                        const float rb = bodies.shape_radius[b_idx];
                        if (bodies.shape_type[b_idx] == static_cast<int32_t>(BodyShapeType::SHAPE_SPHERE)) {
                            emit_point_vs_box_axes_scalar(
                                b_idx, bpos, bq, bpos, rb, col, col_ax0, col_ax1, col_ax2, col_core, col_cr, push_out
                            );
                        } else {
                            const float hl = bodies.shape_half_length[b_idx];
                            const Vec3 ax = quat_rotate(bq, Vec3{bodies.shape_axis_x[b_idx], bodies.shape_axis_y[b_idx], bodies.shape_axis_z[b_idx]});
                            const Vec3 we0 = bpos - ax * hl;
                            const Vec3 we1 = bpos + ax * hl;
                            if (col.inverted) {
                                emit_point_vs_box_axes_scalar(b_idx, bpos, bq, we0, rb, col, col_ax0, col_ax1, col_ax2, col_core, col_cr, push_out);
                                emit_point_vs_box_axes_scalar(b_idx, bpos, bq, we1, rb, col, col_ax0, col_ax1, col_ax2, col_core, col_cr, push_out);
                            } else {
                                const Vec3 r0 = we0 - col.pos;
                                const Vec3 r1 = we1 - col.pos;
                                const Vec3 l0{dot(r0, col_ax0), dot(r0, col_ax1), dot(r0, col_ax2)};
                                const Vec3 l1{dot(r1, col_ax0), dot(r1, col_ax1), dot(r1, col_ax2)};
                                const float t_mid = closest_t_segment_rounded_box(l0, l1, col_core, col_cr);
                                emit_point_vs_box_axes_scalar(b_idx, bpos, bq, lerp(we0, we1, t_mid), rb, col, col_ax0, col_ax1, col_ax2, col_core, col_cr, push_out);
                                if (t_mid > 0.05f) {
                                    emit_point_vs_box_axes_scalar(b_idx, bpos, bq, we0, rb, col, col_ax0, col_ax1, col_ax2, col_core, col_cr, push_out);
                                }
                                if (t_mid < 0.95f) {
                                    emit_point_vs_box_axes_scalar(b_idx, bpos, bq, we1, rb, col, col_ax0, col_ax1, col_ax2, col_core, col_cr, push_out);
                                }
                            }
                        }
                    }
                } else {
                    QuatN<T> quat = QuatN<T>::load(&bodies.quat_x[i], &bodies.quat_y[i], &bodies.quat_z[i], &bodies.quat_w[i]);
                    F r_b = T::load(&bodies.shape_radius[i]);
                    F half_l = T::load(&bodies.shape_half_length[i]);
                    Vec3N<T> axis_loc = Vec3N<T>::load(&bodies.shape_axis_x[i], &bodies.shape_axis_y[i], &bodies.shape_axis_z[i]);
                    M is_sph = T::cmp_eq_i(stype, sph_type_v);
                    F eff_hl = T::select(is_sph, T::zero(), half_l);
                    Vec3N<T> axis_w = simd::quat_rotate<T>(quat, axis_loc);
                    Vec3N<T> e0 = pos - axis_w * eff_hl;
                    Vec3N<T> e1 = pos + axis_w * eff_hl;

                    if (col.shape_type == ColliderShapeType::COL_SPHERE) {
                        if (!col.inverted) {
                            Vec3N<T> seg = e1 - e0;
                            F seg_len2 = simd::dot<T>(seg, seg);
                            F t = T::clamp(T::div(simd::dot<T>(cpos - e0, seg), T::max(seg_len2, T::set1(1e-12f))), T::zero(), T::set1(1.0f));
                            M has_seg = T::cmp_gt(seg_len2, T::set1(1e-12f));
                            Vec3N<T> pb = simd::select<T>(has_seg, fmadd<T>(seg, t, e0), pos);

                            Vec3N<T> diff = pb - cpos;
                            F d2 = simd::dot<T>(diff, diff);
                            F safe_d2 = T::max(d2, T::set1(1e-12f));
                            F inv_d = T::rsqrt_fast(safe_d2);
                            F dist = T::mul(safe_d2, inv_d);
                            F pen = T::sub(T::add(c_rad, r_b), dist);
                            M hit = T::mask_and(non_box_cand, T::cmp_gt(pen, T::zero()));
                            int hit_mask = T::movemask(hit);
                            if (hit_mask) {
                                M dist_ok = T::cmp_gt(d2, T::set1(1e-12f));
                                Vec3N<T> n = simd::select<T>(
                                    dist_ok,
                                    diff * inv_d,
                                    Vec3N<T>{T::zero(), T::set1(1.0f), T::zero()}
                                );
                                Vec3N<T> pc = fmadd<T>(n, c_rad, cpos);
                                emit_lanes(hit_mask, pb, pc, n, pen);
                            }
                        } else {
                            auto check_inv_pt = [&](const Vec3N<T> &pt, M active_pt) {
                                Vec3N<T> diff = cpos - pt;
                                F d2 = simd::dot<T>(diff, diff);
                                F safe_d2 = T::max(d2, T::set1(1e-12f));
                                F inv_d = T::rsqrt_fast(safe_d2);
                                F dist = T::mul(safe_d2, inv_d);
                                F pen = T::sub(T::add(dist, r_b), c_rad);
                                M hit = T::mask_and(active_pt, T::cmp_gt(pen, T::zero()));
                                int hit_mask = T::movemask(hit);
                                if (hit_mask) {
                                    Vec3N<T> n = diff * inv_d;
                                    Vec3N<T> pc = cpos - n * c_rad;
                                    emit_lanes(hit_mask, pt, pc, n, pen);
                                }
                            };
                            check_inv_pt(e0, non_box_cand);
                            check_inv_pt(e1, T::mask_and(non_box_cand, T::mask_not(is_sph)));
                        }
                    } else if (col.shape_type == ColliderShapeType::COL_CAPSULE) {
                        if (!col.inverted) {
                            Vec3N<T> d1 = e1 - e0;
                            Vec3N<T> d2 = c1_v - c0_v;
                            Vec3N<T> r = e0 - c0_v;
                            F a = simd::dot<T>(d1, d1);
                            F e = simd::dot<T>(d2, d2);
                            F f = simd::dot<T>(d2, r);
                            F b = simd::dot<T>(d1, d2);
                            F c = simd::dot<T>(d1, r);
                            F denom = T::fmsub(a, e, T::mul(b, b));

                            M a_ok = T::cmp_gt(a, T::set1(1e-12f));
                            M e_ok = T::cmp_gt(e, T::set1(1e-12f));
                            M denom_ok = T::cmp_gt(denom, T::set1(1e-10f));
                            F s = T::select(
                                denom_ok,
                                T::clamp(T::div(T::fmsub(b, f, T::mul(c, e)), T::max(denom, T::set1(1e-10f))), T::zero(), T::set1(1.0f)),
                                T::zero()
                            );
                            F t_nom = T::fmadd(b, s, f);
                            F t = T::div(t_nom, T::max(e, T::set1(1e-12f)));

                            M t_lt0 = T::cmp_lt(t, T::zero());
                            M t_gt1 = T::cmp_gt(t, T::set1(1.0f));
                            F s_at0 = T::clamp(T::div(T::neg(c), T::max(a, T::set1(1e-12f))), T::zero(), T::set1(1.0f));
                            F s_at1 = T::clamp(T::div(T::sub(b, c), T::max(a, T::set1(1e-12f))), T::zero(), T::set1(1.0f));
                            s = T::select(t_lt0, s_at0, T::select(t_gt1, s_at1, s));
                            t = T::clamp(t, T::zero(), T::set1(1.0f));

                            // Properly handle degenerate capsule collider (e <= 1e-12 -> point at c0)
                            s = T::select(e_ok, s, s_at0);
                            s = T::select(a_ok, s, T::zero());
                            t = T::select(e_ok, t, T::zero());

                            Vec3N<T> pb = fmadd<T>(d1, s, e0);
                            Vec3N<T> pc = fmadd<T>(d2, t, c0_v);
                            Vec3N<T> diff = pb - pc;
                            F dist2 = simd::dot<T>(diff, diff);
                            F safe_d2 = T::max(dist2, T::set1(1e-12f));
                            F inv_d = T::rsqrt_fast(safe_d2);
                            F dist = T::mul(safe_d2, inv_d);
                            F pen = T::sub(T::add(c_rad, r_b), dist);
                            M hit = T::mask_and(non_box_cand, T::cmp_gt(pen, T::zero()));
                            int hit_mask = T::movemask(hit);
                            if (hit_mask) {
                                M dist_ok = T::cmp_gt(dist2, T::set1(1e-12f));
                                Vec3N<T> n = simd::select<T>(
                                    dist_ok,
                                    diff * inv_d,
                                    Vec3N<T>{T::zero(), T::set1(1.0f), T::zero()}
                                );
                                Vec3N<T> p_surf_c = fmadd<T>(n, c_rad, pc);
                                emit_lanes(hit_mask, pb, p_surf_c, n, pen);
                            }
                        } else {
                            auto check_inv_cap = [&](const Vec3N<T> &pt, M active_pt) {
                                Vec3N<T> d2 = c1_v - c0_v;
                                F e = simd::dot<T>(d2, d2);
                                F t = T::clamp(T::div(simd::dot<T>(pt - c0_v, d2), T::max(e, T::set1(1e-12f))), T::zero(), T::set1(1.0f));
                                Vec3N<T> pc = T::any_true(T::cmp_gt(e, T::set1(1e-12f))) ? fmadd<T>(d2, t, c0_v) : cpos;
                                Vec3N<T> diff = pc - pt;
                                F safe_d2 = T::max(simd::dot<T>(diff, diff), T::set1(1e-12f));
                                F inv_d = T::rsqrt_fast(safe_d2);
                                F dist = T::mul(safe_d2, inv_d);
                                F pen = T::sub(T::add(dist, r_b), c_rad);
                                M hit = T::mask_and(active_pt, T::cmp_gt(pen, T::zero()));
                                int hit_mask = T::movemask(hit);
                                if (hit_mask) {
                                    Vec3N<T> n = diff * inv_d;
                                    Vec3N<T> p_surf_c = pc - n * c_rad;
                                    emit_lanes(hit_mask, pt, p_surf_c, n, pen);
                                }
                            };
                            check_inv_cap(e0, non_box_cand);
                            check_inv_cap(e1, T::mask_and(non_box_cand, T::mask_not(is_sph)));
                        }
                    } else if (col.shape_type == ColliderShapeType::COL_PLANE) {
                        Vec3 pn = col.inverted ? -col_ax1 : col_ax1;
                        Vec3N<T> pn_v = Vec3N<T>::set1(pn);
                        auto check_plane_pt = [&](const Vec3N<T> &pt, M active_pt) {
                            F d = simd::dot<T>(pt - cpos, pn_v);
                            F pen = T::sub(r_b, d);
                            M hit = T::mask_and(active_pt, T::cmp_gt(pen, T::zero()));
                            int hit_mask = T::movemask(hit);
                            if (hit_mask) {
                                Vec3N<T> pc = pt - pn_v * d;
                                emit_lanes(hit_mask, pt, pc, pn_v, pen);
                            }
                        };
                        check_plane_pt(e0, non_box_cand);
                        check_plane_pt(e1, T::mask_and(non_box_cand, T::mask_not(is_sph)));
                    }
                }
            }

            // Box / Rounded Box rigid bodies vs ANY analytical collider
            uint32_t box_bits = static_cast<uint32_t>(T::movemask(box_cand));
            while (box_bits) {
                const int lane = ctz_u32(box_bits);
                box_bits &= (box_bits - 1u);
                const int32_t b_idx = i + lane;
                if (b_idx >= bodies.active_count) {
                    continue;
                }
                collide_box_body_vs_collider_scalar(
                    b_idx, bodies, col, col_ax0, col_ax1, col_ax2, col_c0, col_c1, col_core, col_cr, col_br, out_contacts
                );
            }
        }
    }
}

template <typename T>
void derive_velocities_impl(
    RigidBodySoA &bodies,
    float dt_s,
    float max_lin_vel,
    float max_ang_vel,
    float sleep_lin_thresh,
    float sleep_ang_thresh
) {
    using F = typename T::FloatN;
    using I = typename T::IntN;
    using M = typename T::MaskN;

    const F inv_dt = T::set1(1.0f / dt_s);
    const F two_inv_dt = T::set1(2.0f / dt_s);
    const F max_lv = T::set1(max_lin_vel);
    const F max_lv2 = T::mul(max_lv, max_lv);
    const F max_av = T::set1(max_ang_vel);
    const F max_av2 = T::mul(max_av, max_av);
    const bool use_sleep_lin = (sleep_lin_thresh > 1e-6f);
    const bool use_sleep_ang = (sleep_ang_thresh > 1e-6f);
    const F inv_sleep_lin = T::set1(use_sleep_lin ? (1.0f / sleep_lin_thresh) : 1.0f);
    const F inv_sleep_ang = T::set1(use_sleep_ang ? (1.0f / sleep_ang_thresh) : 1.0f);

    const I kin_mode_v = T::set1_i(0);

    for (int32_t i = 0; i < bodies.padded_count; i += T::kWidth) {
        const I mode = T::load_i(&bodies.body_mode[i]);
        const M is_dyn = T::cmp_neq_i(mode, kin_mode_v);
        if (!T::any_true(is_dyn)) {
            continue;
        }

        Vec3N<T> pos = Vec3N<T>::load(&bodies.pos_x[i], &bodies.pos_y[i], &bodies.pos_z[i]);
        Vec3N<T> ppos = Vec3N<T>::load(&bodies.prev_pos_x[i], &bodies.prev_pos_y[i], &bodies.prev_pos_z[i]);
        Vec3N<T> vel = (pos - ppos) * inv_dt;

        F v2 = simd::dot<T>(vel, vel);
        M v_clamp = T::cmp_gt(v2, max_lv2);
        F safe_v2 = T::max(v2, T::set1(1e-12f));
        F inv_v = T::rsqrt_fast(safe_v2);
        F v_scale = T::mul(max_lv, inv_v);
        vel = simd::select<T>(v_clamp, vel * v_scale, vel);
        if (use_sleep_lin) {
            F v_len = T::mul(v2, inv_v);
            F sleep_v = T::min(T::mul(v_len, inv_sleep_lin), T::set1(1.0f));
            vel = vel * sleep_v;
        }

        QuatN<T> q = QuatN<T>::load(&bodies.quat_x[i], &bodies.quat_y[i], &bodies.quat_z[i], &bodies.quat_w[i]);
        QuatN<T> pq = QuatN<T>::load(&bodies.prev_quat_x[i], &bodies.prev_quat_y[i], &bodies.prev_quat_z[i], &bodies.prev_quat_w[i]);
        QuatN<T> dq = simd::quat_mul<T>(q, simd::quat_conj<T>(pq));

        M neg_w = T::cmp_lt(dq.w, T::zero());
        Vec3N<T> dqv{
            T::select(neg_w, T::neg(dq.x), dq.x),
            T::select(neg_w, T::neg(dq.y), dq.y),
            T::select(neg_w, T::neg(dq.z), dq.z),
        };
        Vec3N<T> omega = dqv * two_inv_dt;
        F w2 = simd::dot<T>(omega, omega);
        M w_clamp = T::cmp_gt(w2, max_av2);
        F safe_w2 = T::max(w2, T::set1(1e-12f));
        F inv_w = T::rsqrt_fast(safe_w2);
        F w_scale = T::mul(max_av, inv_w);
        omega = simd::select<T>(w_clamp, omega * w_scale, omega);
        if (use_sleep_ang) {
            F w_len = T::mul(w2, inv_w);
            F sleep_w = T::min(T::mul(w_len, inv_sleep_ang), T::set1(1.0f));
            omega = omega * sleep_w;
        }

        Vec3N<T> old_vel = Vec3N<T>::load(&bodies.vel_x[i], &bodies.vel_y[i], &bodies.vel_z[i]);
        Vec3N<T> old_omega = Vec3N<T>::load(&bodies.omega_x[i], &bodies.omega_y[i], &bodies.omega_z[i]);

        Vec3N<T> out_vel = simd::select<T>(is_dyn, vel, old_vel);
        Vec3N<T> out_omega = simd::select<T>(is_dyn, omega, old_omega);
        out_vel.store(&bodies.vel_x[i], &bodies.vel_y[i], &bodies.vel_z[i]);
        out_omega.store(&bodies.omega_x[i], &bodies.omega_y[i], &bodies.omega_z[i]);
    }
}

template <typename T>
void solve_joint_damping_batch_impl(
    RigidBodySoA &bodies,
    const int32_t *body_a_ptr,
    const int32_t *body_b_ptr,
    const float *damping_ptr,
    int32_t count,
    float dt_s
) {
    using F = typename T::FloatN;
    using I = typename T::IntN;
    using M = typename T::MaskN;

    if (count <= 0) {
        return;
    }

    const F dt_v = T::set1(dt_s);

    for (int32_t i = 0; i < count; i += T::kWidth) {
        const F damp_k = T::load(&damping_ptr[i]);
        const M has_damp = T::cmp_gt(damp_k, T::set1(1e-6f));
        if (!T::any_true(has_damp)) {
            continue;
        }

        const int32_t *idx_a = &body_a_ptr[i];
        const int32_t *idx_b = &body_b_ptr[i];
        const I ia = T::load_i(idx_a);
        const I ib = T::load_i(idx_b);

        Vec3N<T> wa = Vec3N<T>::gather(bodies.omega_x.data(), bodies.omega_y.data(), bodies.omega_z.data(), idx_a, ia);
        Vec3N<T> wb = Vec3N<T>::gather(bodies.omega_x.data(), bodies.omega_y.data(), bodies.omega_z.data(), idx_b, ib);
        Vec3N<T> dw = wb - wa;
        F dw2 = simd::dot<T>(dw, dw);
        M cand = T::mask_and(has_damp, T::cmp_gt(dw2, T::set1(1e-12f)));
        if (!T::any_true(cand)) {
            continue;
        }

        F safe_dw2 = T::max(dw2, T::set1(1e-12f));
        F inv_dw = T::rsqrt_fast(safe_dw2);
        F dw_len = T::mul(safe_dw2, inv_dw);
        Vec3N<T> u = dw * inv_dw;

        QuatN<T> qa = QuatN<T>::gather(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_a, ia);
        QuatN<T> qb = QuatN<T>::gather(bodies.quat_x.data(), bodies.quat_y.data(), bodies.quat_z.data(), bodies.quat_w.data(), idx_b, ib);
        Vec3N<T> iia = Vec3N<T>::gather(bodies.inv_ix.data(), bodies.inv_iy.data(), bodies.inv_iz.data(), idx_a, ia);
        Vec3N<T> iib = Vec3N<T>::gather(bodies.inv_ix.data(), bodies.inv_iy.data(), bodies.inv_iz.data(), idx_b, ib);

        Vec3N<T> lva = simd::quat_inv_rotate<T>(qa, u);
        Vec3N<T> lvb = simd::quat_inv_rotate<T>(qb, u);
        Vec3N<T> lda{T::mul(lva.x, iia.x), T::mul(lva.y, iia.y), T::mul(lva.z, iia.z)};
        Vec3N<T> ldb{T::mul(lvb.x, iib.x), T::mul(lvb.y, iib.y), T::mul(lvb.z, iib.z)};

        F w1 = simd::dot<T>(lva, lda);
        F w2 = simd::dot<T>(lvb, ldb);
        F w_sum = T::add(w1, w2);
        M active = T::mask_and(cand, T::cmp_gt(w_sum, T::set1(1e-12f)));
        if (!T::any_true(active)) {
            continue;
        }

        F damp_frac = T::sub(T::set1(1.0f), simd::exp_neg_simd<T>(T::mul(damp_k, dt_v)));
        F mag = T::div(T::mul(damp_frac, dw_len), T::max(w_sum, T::set1(1e-12f)));

        F ima = T::gather(bodies.inv_mass.data(), idx_a, ia);
        F imb = T::gather(bodies.inv_mass.data(), idx_b, ib);
        int mask_a = T::movemask(T::mask_and(active, T::cmp_gt(ima, T::zero())));
        int mask_b = T::movemask(T::mask_and(active, T::cmp_gt(imb, T::zero())));

        if (mask_a) {
            Vec3N<T> nwa = wa + simd::quat_rotate<T>(qa, lda * mag);
            nwa.scatter_masked(bodies.omega_x.data(), bodies.omega_y.data(), bodies.omega_z.data(), idx_a, ia, mask_a);
        }
        if (mask_b) {
            Vec3N<T> nwb = wb + simd::quat_rotate<T>(qb, ldb * T::neg(mag));
            nwb.scatter_masked(bodies.omega_x.data(), bodies.omega_y.data(), bodies.omega_z.data(), idx_b, ib, mask_b);
        }
    }
}

inline void refine_parallel_segment_contact_scalar(
    const Vec3 &p1, const Vec3 &d1, float a,
    const Vec3 &p2, const Vec3 &d2, float e,
    Vec3 &c1, Vec3 &c2
) {
    if (a <= 1e-12f || e <= 1e-12f) {
        return;
    }
    const float inv_a = 1.0f / a;
    const float s_p2 = dot(p2 - p1, d1) * inv_a;
    const float s_q2 = s_p2 + dot(d2, d1) * inv_a;
    const float s_lo = std::max(0.0f, std::min(s_p2, s_q2));
    const float s_hi = std::min(1.0f, std::max(s_p2, s_q2));
    if (s_hi > s_lo + 1e-5f) {
        const float s_mid = 0.5f * (s_lo + s_hi);
        const Vec3 c1_mid = p1 + d1 * s_mid;
        const float t_mid = std::min(1.0f, std::max(0.0f, dot(c1_mid - p2, d2) / e));
        const Vec3 c2_mid = p2 + d2 * t_mid;
        const float d_exact = length(c1 - c2);
        const float d_mid = length(c1_mid - c2_mid);
        const float excess = d_mid - d_exact;
        constexpr float kBlendBand = 5e-4f;
        if (excess < kBlendBand) {
            const float w = 1.0f - std::max(0.0f, excess) / kBlendBand;
            c1 = lerp(c1, c1_mid, w);
            c2 = lerp(c2, c2_mid, w);
        }
    }
}

inline void narrowphase_capsule_pair_scalar(
    int32_t a_idx,
    int32_t b_idx,
    const RigidBodySoA &bodies,
    float pad,
    std::vector<ContactRecord> &out_contacts
) {
    auto get_seg = [&](int32_t idx, Vec3 &e0, Vec3 &e1, float &rad, Vec3 &pos, Quat &q) {
        pos = {bodies.pos_x[idx], bodies.pos_y[idx], bodies.pos_z[idx]};
        q = {bodies.quat_x[idx], bodies.quat_y[idx], bodies.quat_z[idx], bodies.quat_w[idx]};
        rad = bodies.shape_radius[idx];
        if (bodies.shape_type[idx] == static_cast<int32_t>(BodyShapeType::SHAPE_SPHERE)) {
            e0 = pos;
            e1 = pos;
        } else {
            const Vec3 ax = quat_rotate(q, {bodies.shape_axis_x[idx], bodies.shape_axis_y[idx], bodies.shape_axis_z[idx]});
            const float hl = bodies.shape_half_length[idx];
            e0 = pos - ax * hl;
            e1 = pos + ax * hl;
        }
    };

    Vec3 a0, a1, pos_a, b0, b1, pos_b;
    Quat q_a, q_b;
    float ra = 0.0f, rb = 0.0f;
    get_seg(a_idx, a0, a1, ra, pos_a, q_a);
    get_seg(b_idx, b0, b1, rb, pos_b, q_b);

    const Vec3 d1 = a1 - a0;
    const Vec3 d2 = b1 - b0;
    const Vec3 r = a0 - b0;
    const float a = dot(d1, d1);
    const float e = dot(d2, d2);
    const float f = dot(d2, r);

    float s = 0.0f;
    float t = 0.0f;
    if (a <= 1e-12f && e <= 1e-12f) {
        s = 0.0f;
        t = 0.0f;
    } else if (a <= 1e-12f) {
        s = 0.0f;
        t = std::min(1.0f, std::max(0.0f, f / e));
    } else {
        const float c = dot(d1, r);
        if (e <= 1e-12f) {
            t = 0.0f;
            s = std::min(1.0f, std::max(0.0f, -c / a));
        } else {
            const float b = dot(d1, d2);
            const float denom = a * e - b * b;
            s = (denom > 1e-10f) ? std::min(1.0f, std::max(0.0f, (b * f - c * e) / denom)) : 0.0f;
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = std::min(1.0f, std::max(0.0f, -c / a));
            } else if (t > 1.0f) {
                t = 1.0f;
                s = std::min(1.0f, std::max(0.0f, (b - c) / a));
            }
        }
    }
    Vec3 pa = a0 + d1 * s;
    Vec3 pb = b0 + d2 * t;
    const float r_sum = ra + rb + pad;
    const float r_sum2 = r_sum * r_sum;

    // Exact minimum distance check BEFORE parallel midpoint blend (d_mid >= d_exact always)
    if (length_sq(pa - pb) >= r_sum2) {
        return;
    }

    refine_parallel_segment_contact_scalar(a0, d1, a, b0, d2, e, pa, pb);
    const Vec3 diff = pa - pb;
    const float d2_fin = length_sq(diff);
    if (d2_fin >= r_sum2) {
        return;
    }

    const float d = std::sqrt(std::max(d2_fin, 1e-12f));
    const Vec3 norm = d2_fin > 1e-12f ? (diff / d) : Vec3{0.0f, 1.0f, 0.0f};
    const float pen = r_sum - d;

    ContactRecord rec;
    rec.body_a = a_idx;
    rec.body_b = b_idx;
    rec.local_r_a = quat_inv_rotate(q_a, (pa - norm * ra) - pos_a);
    rec.local_r_b = quat_inv_rotate(q_b, (pb + norm * rb) - pos_b);
    rec.normal = norm;
    rec.penetration = pen;
    rec.friction = 0.5f * (bodies.friction[a_idx] + bodies.friction[b_idx]);
    rec.restitution = std::max(bodies.restitution[a_idx], bodies.restitution[b_idx]);
    out_contacts.push_back(rec);
}

inline void narrowphase_box_pair_cached_scalar(
    int32_t a,
    int32_t b,
    bool a_is_box,
    bool b_is_box,
    const RigidBodySoA &bodies,
    const SelfCollisionBodyCache &cache,
    float pad,
    std::vector<ContactRecord> &out_contacts
) {
    const Vec3 pos_a{bodies.pos_x[a], bodies.pos_y[a], bodies.pos_z[a]};
    const Vec3 pos_b{bodies.pos_x[b], bodies.pos_y[b], bodies.pos_z[b]};
    const float sweep_margin = cache.sweep_disp[a] + cache.sweep_disp[b];
    const float max_d = cache.sweep_bound_r[a] + cache.sweep_bound_r[b] + pad;
    if (length_sq(pos_a - pos_b) > max_d * max_d) {
        return;
    }

    const Vec3 prev_pos_a{bodies.prev_pos_x[a], bodies.prev_pos_y[a], bodies.prev_pos_z[a]};
    const Vec3 prev_pos_b{bodies.prev_pos_x[b], bodies.prev_pos_y[b], bodies.prev_pos_z[b]};
    const Quat q_a_body{bodies.quat_x[a], bodies.quat_y[a], bodies.quat_z[a], bodies.quat_w[a]};
    const Quat prev_q_a_body{bodies.prev_quat_x[a], bodies.prev_quat_y[a], bodies.prev_quat_z[a], bodies.prev_quat_w[a]};
    const Quat sq_a{bodies.shape_qx[a], bodies.shape_qy[a], bodies.shape_qz[a], bodies.shape_qw[a]};
    const Quat q_b_body{bodies.quat_x[b], bodies.quat_y[b], bodies.quat_z[b], bodies.quat_w[b]};
    const Quat prev_q_b_body{bodies.prev_quat_x[b], bodies.prev_quat_y[b], bodies.prev_quat_z[b], bodies.prev_quat_w[b]};
    const Quat sq_b{bodies.shape_qx[b], bodies.shape_qy[b], bodies.shape_qz[b], bodies.shape_qw[b]};

    const float total_motion = sweep_margin + cache.rot_mv[a] + cache.rot_mv[b];

    float best_pen = 0.0f;
    int32_t tie_count = 0;
    Vec3 tie_lra_sum{0.0f, 0.0f, 0.0f};
    Vec3 tie_lrb_sum{0.0f, 0.0f, 0.0f};
    Vec3 tie_n_sum{0.0f, 0.0f, 0.0f};
    ContactRecord best_rec;
    best_rec.body_a = a;
    best_rec.body_b = b;
    best_rec.friction = 0.5f * (bodies.friction[a] + bodies.friction[b]);
    best_rec.restitution = std::max(bodies.restitution[a], bodies.restitution[b]);

    auto apply_thin_z_ccd = [](
        const Vec3 &lp,
        const Vec3 &prev_lp,
        const Vec3 &core_box,
        float cr_box,
        float &sd,
        Vec3 &n_box_loc,
        Vec3 &surf_box_loc
    ) {
        const bool crossed_pos_to_neg = (prev_lp.z > 0.0f && lp.z <= 0.0f);
        const bool crossed_neg_to_pos = (prev_lp.z < 0.0f && lp.z >= 0.0f);
        if (crossed_pos_to_neg || crossed_neg_to_pos) {
            const float dz = lp.z - prev_lp.z;
            const float t_cross = (std::abs(dz) > 1e-8f) ? std::clamp(-prev_lp.z / dz, 0.0f, 1.0f) : 0.5f;
            const float cross_x = prev_lp.x + (lp.x - prev_lp.x) * t_cross;
            const float cross_y = prev_lp.y + (lp.y - prev_lp.y) * t_cross;
            const float dx = std::max(0.0f, std::abs(cross_x) - core_box.x);
            const float dy = std::max(0.0f, std::abs(cross_y) - core_box.y);
            const Vec3 entry_n = crossed_pos_to_neg ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 0.0f, -1.0f};
            if (dx * dx + dy * dy <= cr_box * cr_box + 1e-8f && dot(n_box_loc, entry_n) < -0.25f) {
                const float z_surf = core_box.z + std::sqrt(std::max(0.0f, cr_box * cr_box - dx * dx - dy * dy));
                const float sx = std::clamp(lp.x, -core_box.x, core_box.x);
                const float sy = std::clamp(lp.y, -core_box.y, core_box.y);
                n_box_loc = entry_n;
                surf_box_loc = {sx, sy, crossed_pos_to_neg ? z_surf : -z_surf};
                sd = crossed_pos_to_neg ? (lp.z - z_surf) : (-lp.z - z_surf);
            }
        }
    };

    auto record_hit = [&](float pen, const Vec3 &lra, const Vec3 &lrb, const Vec3 &norm) {
        if (pen > best_pen + 1e-4f) {
            best_pen = pen;
            tie_count = 1;
            tie_lra_sum = lra;
            tie_lrb_sum = lrb;
            tie_n_sum = norm;
            best_rec.penetration = pen;
        } else if (tie_count > 0 && std::abs(pen - best_pen) <= 1e-4f &&
                   dot(norm, normalize_safe(tie_n_sum)) > 0.9f) {
            ++tie_count;
            tie_lra_sum += lra;
            tie_lrb_sum += lrb;
            tie_n_sum += norm;
            best_rec.penetration = std::max(best_pen, pen);
        }
    };

    if (a_is_box && b_is_box) {
        const Vec3 a0{cache.box_ax0_x[a], cache.box_ax0_y[a], cache.box_ax0_z[a]};
        const Vec3 a1{cache.box_ax1_x[a], cache.box_ax1_y[a], cache.box_ax1_z[a]};
        const Vec3 a2{cache.box_ax2_x[a], cache.box_ax2_y[a], cache.box_ax2_z[a]};
        const Vec3 b0{cache.box_ax0_x[b], cache.box_ax0_y[b], cache.box_ax0_z[b]};
        const Vec3 b1{cache.box_ax1_x[b], cache.box_ax1_y[b], cache.box_ax1_z[b]};
        const Vec3 b2{cache.box_ax2_x[b], cache.box_ax2_y[b], cache.box_ax2_z[b]};

        RelBoxFrame rf;
        compute_rel_box_frame(pos_a, a0, a1, a2, pos_b, b0, b1, b2, rf);

        const Vec3 core_a{bodies.box_core_x[a], bodies.box_core_y[a], bodies.box_core_z[a]};
        const float cr_a = bodies.box_eff_cr[a];
        const Vec3 core_b{bodies.box_core_x[b], bodies.box_core_y[b], bodies.box_core_z[b]};
        const float cr_b = bodies.box_eff_cr[b];
        const Vec3 he_a{core_a.x + cr_a, core_a.y + cr_a, core_a.z + cr_a};
        const Vec3 he_b{core_b.x + cr_b, core_b.y + cr_b, core_b.z + cr_b};
        const float sat_margin = pad + total_motion;
        if (!obb_overlap_sat_rel(rf, he_a, he_b, sat_margin)) {
            return;
        }

        const Vec3 t_ba = rf.compute_t_ba();
        const bool thin_a = (he_a.z > 1e-5f && he_a.z <= 0.85f * std::min(he_a.x, he_a.y));
        const bool thin_b = (he_b.z > 1e-5f && he_b.z <= 0.85f * std::min(he_b.x, he_b.y));
        const bool need_ccd = (total_motion > 1e-6f) && (thin_a || thin_b);

        RelBoxFrame prev_rf{};
        Vec3 prev_t_ba{0.0f, 0.0f, 0.0f};
        if (need_ccd) {
            const Quat prev_q_a_shape = quat_mul(prev_q_a_body, sq_a);
            const Quat prev_q_b_shape = quat_mul(prev_q_b_body, sq_b);
            Vec3 pa0, pa1, pa2, pb0, pb1, pb2;
            quat_to_axes(prev_q_a_shape, pa0, pa1, pa2);
            quat_to_axes(prev_q_b_shape, pb0, pb1, pb2);
            compute_rel_box_frame(prev_pos_a, pa0, pa1, pa2, prev_pos_b, pb0, pb1, pb2, prev_rf);
            prev_t_ba = prev_rf.compute_t_ba();
        }

        // Direction 1: points of Box A tested against Box B SDF
        {
            const bool ccd_b = thin_b && (total_motion > 1e-6f);
            auto test_pt_a_vs_b = [&](const Vec3 &p_loc_a) {
                const Vec3 lp = rf.a_to_b(p_loc_a, t_ba);
                float sd = 0.0f;
                Vec3 n_box_loc, surf_box_loc;
                eval_rounded_box_sdf(lp, core_b, cr_b, sd, n_box_loc, surf_box_loc);
                if (ccd_b) {
                    const float prev_z = prev_rf.r02 * p_loc_a.x + prev_rf.r12 * p_loc_a.y + prev_rf.r22 * p_loc_a.z + prev_t_ba.z;
                    if ((prev_z > 0.0f && lp.z <= 0.0f) || (prev_z < 0.0f && lp.z >= 0.0f)) {
                        const Vec3 prev_lp{
                            prev_rf.r00 * p_loc_a.x + prev_rf.r10 * p_loc_a.y + prev_rf.r20 * p_loc_a.z + prev_t_ba.x,
                            prev_rf.r01 * p_loc_a.x + prev_rf.r11 * p_loc_a.y + prev_rf.r21 * p_loc_a.z + prev_t_ba.y,
                            prev_z,
                        };
                        apply_thin_z_ccd(lp, prev_lp, core_b, cr_b, sd, n_box_loc, surf_box_loc);
                    }
                }
                const float pen = (cr_a + pad) - sd;
                if (pen <= 0.0f || (best_pen > 0.0f && pen < best_pen - 1e-4f)) {
                    return;
                }
                const Vec3 n_world = b0 * n_box_loc.x + b1 * n_box_loc.y + b2 * n_box_loc.z;
                const Vec3 lra = quat_rotate(sq_a, p_loc_a) - quat_inv_rotate(q_a_body, n_world * cr_a);
                const Vec3 lrb = quat_rotate(sq_b, surf_box_loc);
                record_hit(pen, lra, lrb, n_world);
            };

            Vec3 pts_a[8];
            const int n_pa = gather_unique_core_points(core_a, pts_a);
            for (int p = 0; p < n_pa; ++p) {
                test_pt_a_vs_b(pts_a[p]);
            }
            if (n_pa > 1) {
                test_pt_a_vs_b({0.0f, 0.0f, 0.0f});
            }
            if (core_a.x > 1e-5f) {
                const Vec3 ax_b{rf.r00 * core_a.x, rf.r01 * core_a.x, rf.r02 * core_a.x};
                const float t_mid = closest_t_segment_rounded_box(t_ba - ax_b, t_ba + ax_b, core_b, cr_b);
                test_pt_a_vs_b({(2.0f * t_mid - 1.0f) * core_a.x, 0.0f, 0.0f});
            }
            if (core_a.y > 1e-5f) {
                const Vec3 ay_b{rf.r10 * core_a.y, rf.r11 * core_a.y, rf.r12 * core_a.y};
                const float t_mid = closest_t_segment_rounded_box(t_ba - ay_b, t_ba + ay_b, core_b, cr_b);
                test_pt_a_vs_b({0.0f, (2.0f * t_mid - 1.0f) * core_a.y, 0.0f});
            }
        }

        // Direction 2: points of Box B tested against Box A SDF
        {
            const bool ccd_a = thin_a && (total_motion > 1e-6f);
            const Vec3 t_ab{rf.tx, rf.ty, rf.tz};
            auto test_pt_b_vs_a = [&](const Vec3 &p_loc_b) {
                const Vec3 lp = rf.b_to_a(p_loc_b);
                float sd = 0.0f;
                Vec3 n_box_loc, surf_box_loc;
                eval_rounded_box_sdf(lp, core_a, cr_a, sd, n_box_loc, surf_box_loc);
                if (ccd_a) {
                    const float prev_z = prev_rf.r20 * p_loc_b.x + prev_rf.r21 * p_loc_b.y + prev_rf.r22 * p_loc_b.z + prev_rf.tz;
                    if ((prev_z > 0.0f && lp.z <= 0.0f) || (prev_z < 0.0f && lp.z >= 0.0f)) {
                        const Vec3 prev_lp{
                            prev_rf.r00 * p_loc_b.x + prev_rf.r01 * p_loc_b.y + prev_rf.r02 * p_loc_b.z + prev_rf.tx,
                            prev_rf.r10 * p_loc_b.x + prev_rf.r11 * p_loc_b.y + prev_rf.r12 * p_loc_b.z + prev_rf.ty,
                            prev_z,
                        };
                        apply_thin_z_ccd(lp, prev_lp, core_a, cr_a, sd, n_box_loc, surf_box_loc);
                    }
                }
                const float pen = (cr_b + pad) - sd;
                if (pen <= 0.0f || (best_pen > 0.0f && pen < best_pen - 1e-4f)) {
                    return;
                }
                const Vec3 n_world = a0 * n_box_loc.x + a1 * n_box_loc.y + a2 * n_box_loc.z;
                const Vec3 lra = quat_rotate(sq_a, surf_box_loc);
                const Vec3 lrb = quat_rotate(sq_b, p_loc_b) - quat_inv_rotate(q_b_body, n_world * cr_b);
                record_hit(pen, lra, lrb, -n_world);
            };

            Vec3 pts_b[8];
            const int n_pb = gather_unique_core_points(core_b, pts_b);
            for (int p = 0; p < n_pb; ++p) {
                test_pt_b_vs_a(pts_b[p]);
            }
            if (n_pb > 1) {
                test_pt_b_vs_a({0.0f, 0.0f, 0.0f});
            }
            if (core_b.x > 1e-5f) {
                const Vec3 bx_a{rf.r00 * core_b.x, rf.r10 * core_b.x, rf.r20 * core_b.x};
                const float t_mid = closest_t_segment_rounded_box(t_ab - bx_a, t_ab + bx_a, core_a, cr_a);
                test_pt_b_vs_a({(2.0f * t_mid - 1.0f) * core_b.x, 0.0f, 0.0f});
            }
            if (core_b.y > 1e-5f) {
                const Vec3 by_a{rf.r01 * core_b.y, rf.r11 * core_b.y, rf.r21 * core_b.y};
                const float t_mid = closest_t_segment_rounded_box(t_ab - by_a, t_ab + by_a, core_a, cr_a);
                test_pt_b_vs_a({0.0f, (2.0f * t_mid - 1.0f) * core_b.y, 0.0f});
            }
        }
    } else {
        const bool seg_is_a = !a_is_box;
        const int32_t seg_idx = seg_is_a ? a : b;
        const int32_t box_idx = seg_is_a ? b : a;
        const Vec3 &pos_s = seg_is_a ? pos_a : pos_b;
        const Vec3 &prev_pos_s = seg_is_a ? prev_pos_a : prev_pos_b;
        const Quat &q_s_body = seg_is_a ? q_a_body : q_b_body;
        const Quat &prev_q_s_body = seg_is_a ? prev_q_a_body : prev_q_b_body;
        const Vec3 &pos_x = seg_is_a ? pos_b : pos_a;
        const Vec3 &prev_pos_x = seg_is_a ? prev_pos_b : prev_pos_a;
        const Quat &prev_q_x_body = seg_is_a ? prev_q_b_body : prev_q_a_body;
        const Quat &sq_x = seg_is_a ? sq_b : sq_a;
        const float r_s = bodies.shape_radius[seg_idx];

        const Vec3 bx0{cache.box_ax0_x[box_idx], cache.box_ax0_y[box_idx], cache.box_ax0_z[box_idx]};
        const Vec3 bx1{cache.box_ax1_x[box_idx], cache.box_ax1_y[box_idx], cache.box_ax1_z[box_idx]};
        const Vec3 bx2{cache.box_ax2_x[box_idx], cache.box_ax2_y[box_idx], cache.box_ax2_z[box_idx]};

        const Vec3 core_x{bodies.box_core_x[box_idx], bodies.box_core_y[box_idx], bodies.box_core_z[box_idx]};
        const float cr_x = bodies.box_eff_cr[box_idx];
        const Vec3 he_x{core_x.x + cr_x, core_x.y + cr_x, core_x.z + cr_x};
        const float seg_margin = r_s + pad + total_motion;
        const bool need_ccd_x = (total_motion > 1e-6f) && (he_x.z > 1e-5f && he_x.z <= 0.85f * std::min(he_x.x, he_x.y));

        Vec3 pbx0, pbx1, pbx2;
        bool prev_axes_ready = false;
        auto ensure_prev_axes = [&]() {
            if (!prev_axes_ready) {
                quat_to_axes(quat_mul(prev_q_x_body, sq_x), pbx0, pbx1, pbx2);
                prev_axes_ready = true;
            }
        };

        auto test_seg_pt = [&](const Vec3 &lp, const Vec3 &pw_pt, const Vec3 &prev_pw_pt) {
            float sd = 0.0f;
            Vec3 n_box_loc, surf_box_loc;
            eval_rounded_box_sdf(lp, core_x, cr_x, sd, n_box_loc, surf_box_loc);
            if (need_ccd_x) {
                ensure_prev_axes();
                const Vec3 prev_rel = prev_pw_pt - prev_pos_x;
                const float prev_z = dot(prev_rel, pbx2);
                if ((prev_z > 0.0f && lp.z <= 0.0f) || (prev_z < 0.0f && lp.z >= 0.0f)) {
                    const Vec3 prev_lp{dot(prev_rel, pbx0), dot(prev_rel, pbx1), prev_z};
                    apply_thin_z_ccd(lp, prev_lp, core_x, cr_x, sd, n_box_loc, surf_box_loc);
                }
            }
            const float pen = (r_s + pad) - sd;
            if (pen <= 0.0f || (best_pen > 0.0f && pen < best_pen - 1e-4f)) {
                return;
            }
            const Vec3 n_world = bx0 * n_box_loc.x + bx1 * n_box_loc.y + bx2 * n_box_loc.z;
            const Vec3 lra = seg_is_a
                                 ? quat_inv_rotate(q_s_body, (pw_pt - n_world * r_s) - pos_s)
                                 : quat_rotate(sq_x, surf_box_loc);
            const Vec3 lrb = seg_is_a
                                 ? quat_rotate(sq_x, surf_box_loc)
                                 : quat_inv_rotate(q_s_body, (pw_pt - n_world * r_s) - pos_s);
            record_hit(pen, lra, lrb, seg_is_a ? n_world : -n_world);
        };

        if (cache.seg_len2[seg_idx] <= 1e-12f) {
            const Vec3 rel = pos_s - pos_x;
            const Vec3 lp_sph{dot(rel, bx0), dot(rel, bx1), dot(rel, bx2)};
            if (std::abs(lp_sph.x) > he_x.x + seg_margin ||
                std::abs(lp_sph.y) > he_x.y + seg_margin ||
                std::abs(lp_sph.z) > he_x.z + seg_margin) {
                return;
            }
            test_seg_pt(lp_sph, pos_s, prev_pos_s);
        } else {
            const Vec3 e0{cache.seg_e0_x[seg_idx], cache.seg_e0_y[seg_idx], cache.seg_e0_z[seg_idx]};
            const Vec3 d_seg{cache.seg_d_x[seg_idx], cache.seg_d_y[seg_idx], cache.seg_d_z[seg_idx]};
            const Vec3 e1 = e0 + d_seg;
            const Vec3 rel0 = e0 - pos_x;
            const Vec3 rel1 = e1 - pos_x;
            const Vec3 l0{dot(rel0, bx0), dot(rel0, bx1), dot(rel0, bx2)};
            const Vec3 l1{dot(rel1, bx0), dot(rel1, bx1), dot(rel1, bx2)};
            if (std::min(l0.x, l1.x) > he_x.x + seg_margin || std::max(l0.x, l1.x) < -(he_x.x + seg_margin) ||
                std::min(l0.y, l1.y) > he_x.y + seg_margin || std::max(l0.y, l1.y) < -(he_x.y + seg_margin) ||
                std::min(l0.z, l1.z) > he_x.z + seg_margin || std::max(l0.z, l1.z) < -(he_x.z + seg_margin)) {
                return;
            }
            Vec3 prev_e0 = prev_pos_s;
            Vec3 prev_e1 = prev_pos_s;
            if (need_ccd_x) {
                const Vec3 local_ax{bodies.shape_axis_x[seg_idx], bodies.shape_axis_y[seg_idx], bodies.shape_axis_z[seg_idx]};
                const Vec3 prev_ax = quat_rotate(prev_q_s_body, local_ax);
                const float hl = bodies.shape_half_length[seg_idx];
                prev_e0 = prev_pos_s - prev_ax * hl;
                prev_e1 = prev_pos_s + prev_ax * hl;
            }
            const float t_mid = closest_t_segment_rounded_box(l0, l1, core_x, cr_x);
            test_seg_pt(lerp(l0, l1, t_mid), lerp(e0, e1, t_mid), lerp(prev_e0, prev_e1, t_mid));
            if (t_mid > 0.05f) {
                test_seg_pt(l0, e0, prev_e0);
            }
            if (t_mid < 0.95f) {
                test_seg_pt(l1, e1, prev_e1);
            }
        }
    }

    if (best_pen > 0.0f && tie_count > 0) {
        const float inv_tc = 1.0f / static_cast<float>(tie_count);
        best_rec.local_r_a = tie_lra_sum * inv_tc;
        best_rec.local_r_b = tie_lrb_sum * inv_tc;
        best_rec.normal = normalize_safe(tie_n_sum, {0.0f, 1.0f, 0.0f});
        out_contacts.push_back(best_rec);
    }
}

template <typename T>
void prepare_self_collision_cache_impl(
    const RigidBodySoA &bodies,
    SelfCollisionBodyCache &cache
) {
    using F = typename T::FloatN;
    using I = typename T::IntN;
    using M = typename T::MaskN;

    cache.ensure_size(bodies.padded_count);
    const I sph_type_v = T::set1_i(static_cast<int32_t>(BodyShapeType::SHAPE_SPHERE));
    const I box_type_v = T::set1_i(static_cast<int32_t>(BodyShapeType::SHAPE_BOX));
    const I rbox_type_v = T::set1_i(static_cast<int32_t>(BodyShapeType::SHAPE_ROUNDED_BOX));
    const F zero_v = T::zero();
    const F one_v = T::set1(1.0f);
    const F two_v = T::set1(2.0f);

    for (int32_t i = 0; i < bodies.padded_count; i += T::kWidth) {
        Vec3N<T> pos = Vec3N<T>::load(&bodies.pos_x[i], &bodies.pos_y[i], &bodies.pos_z[i]);
        Vec3N<T> prev_pos = Vec3N<T>::load(&bodies.prev_pos_x[i], &bodies.prev_pos_y[i], &bodies.prev_pos_z[i]);
        QuatN<T> q = QuatN<T>::load(&bodies.quat_x[i], &bodies.quat_y[i], &bodies.quat_z[i], &bodies.quat_w[i]);
        QuatN<T> pq = QuatN<T>::load(&bodies.prev_quat_x[i], &bodies.prev_quat_y[i], &bodies.prev_quat_z[i], &bodies.prev_quat_w[i]);
        F br = T::load(&bodies.body_bound_r[i]);

        Vec3N<T> dp = pos - prev_pos;
        F disp = T::sqrt(T::max(simd::dot<T>(dp, dp), zero_v));
        T::store(&cache.sweep_disp[i], disp);
        T::store(&cache.sweep_bound_r[i], T::add(br, disp));

        F qd = simd::quat_dot<T>(q, pq);
        F rmv = T::mul(T::mul(two_v, br), T::sqrt(T::max(T::fnmadd(qd, qd, one_v), zero_v)));
        T::store(&cache.rot_mv[i], rmv);

        I st = T::load_i(&bodies.shape_type[i]);
        M is_sph = T::cmp_eq_i(st, sph_type_v);
        M is_box = T::mask_or(T::cmp_eq_i(st, box_type_v), T::cmp_eq_i(st, rbox_type_v));

        F hl = T::load(&bodies.shape_half_length[i]);
        F eff_hl = T::select(is_sph, zero_v, hl);
        Vec3N<T> ax_l = Vec3N<T>::load(&bodies.shape_axis_x[i], &bodies.shape_axis_y[i], &bodies.shape_axis_z[i]);
        Vec3N<T> ax_w = simd::quat_rotate<T>(q, ax_l) * eff_hl;
        Vec3N<T> e0 = pos - ax_w;
        Vec3N<T> d = ax_w * two_v;
        e0.store(&cache.seg_e0_x[i], &cache.seg_e0_y[i], &cache.seg_e0_z[i]);
        d.store(&cache.seg_d_x[i], &cache.seg_d_y[i], &cache.seg_d_z[i]);
        T::store(&cache.seg_len2[i], simd::dot<T>(d, d));

        if (T::any_true(is_box)) {
            QuatN<T> sq = QuatN<T>::load(&bodies.shape_qx[i], &bodies.shape_qy[i], &bodies.shape_qz[i], &bodies.shape_qw[i]);
            QuatN<T> qs = simd::quat_mul<T>(q, sq);
            F xx = T::mul(qs.x, qs.x), yy = T::mul(qs.y, qs.y), zz = T::mul(qs.z, qs.z);
            F xy = T::mul(qs.x, qs.y), xz = T::mul(qs.x, qs.z), yz = T::mul(qs.y, qs.z);
            F wx = T::mul(qs.w, qs.x), wy = T::mul(qs.w, qs.y), wz = T::mul(qs.w, qs.z);

            Vec3N<T> ax0{
                T::fnmadd(two_v, T::add(yy, zz), one_v),
                T::mul(two_v, T::add(xy, wz)),
                T::mul(two_v, T::sub(xz, wy)),
            };
            Vec3N<T> ax1{
                T::mul(two_v, T::sub(xy, wz)),
                T::fnmadd(two_v, T::add(xx, zz), one_v),
                T::mul(two_v, T::add(yz, wx)),
            };
            Vec3N<T> ax2{
                T::mul(two_v, T::add(xz, wy)),
                T::mul(two_v, T::sub(yz, wx)),
                T::fnmadd(two_v, T::add(xx, yy), one_v),
            };
            ax0.store(&cache.box_ax0_x[i], &cache.box_ax0_y[i], &cache.box_ax0_z[i]);
            ax1.store(&cache.box_ax1_x[i], &cache.box_ax1_y[i], &cache.box_ax1_z[i]);
            ax2.store(&cache.box_ax2_x[i], &cache.box_ax2_y[i], &cache.box_ax2_z[i]);
        }
    }
}

template <typename T>
void detect_self_narrowphase_impl(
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
) {
    using F = typename T::FloatN;
    using I = typename T::IntN;
    using M = typename T::MaskN;

    const float pad = std::max(0.0f, extra_margin);
    const F pad_v = T::set1(pad);
    const F eps12 = T::set1(1e-12f);
    const F eps10 = T::set1(1e-10f);
    const F zero_v = T::zero();
    const F one_v = T::set1(1.0f);

    // 1. Capsule/Sphere pairs: 100% precomputed segment endpoints + SIMD narrowphase!
    int32_t k = 0;
    for (; k + T::kWidth <= cap_count; k += T::kWidth) {
        const int32_t *pa_ptr = &cap_a[k];
        const int32_t *pb_ptr = &cap_b[k];
        const I ia = T::load_i(pa_ptr);
        const I ib = T::load_i(pb_ptr);

        Vec3N<T> pos_a = Vec3N<T>::gather(bodies.pos_x.data(), bodies.pos_y.data(), bodies.pos_z.data(), pa_ptr, ia);
        Vec3N<T> pos_b = Vec3N<T>::gather(bodies.pos_x.data(), bodies.pos_y.data(), bodies.pos_z.data(), pb_ptr, ib);
        F br_a = T::gather(bodies.body_bound_r.data(), pa_ptr, ia);
        F br_b = T::gather(bodies.body_bound_r.data(), pb_ptr, ib);

        Vec3N<T> diff_c = pos_a - pos_b;
        F d2_c = simd::dot<T>(diff_c, diff_c);
        F r_bound = T::add(T::add(br_a, br_b), pad_v);
        M near_mask = T::cmp_lt(d2_c, T::mul(r_bound, r_bound));
        if (!T::any_true(near_mask)) {
            continue;
        }

        Vec3N<T> a0 = Vec3N<T>::gather(cache.seg_e0_x.data(), cache.seg_e0_y.data(), cache.seg_e0_z.data(), pa_ptr, ia);
        Vec3N<T> d1 = Vec3N<T>::gather(cache.seg_d_x.data(), cache.seg_d_y.data(), cache.seg_d_z.data(), pa_ptr, ia);
        Vec3N<T> b0 = Vec3N<T>::gather(cache.seg_e0_x.data(), cache.seg_e0_y.data(), cache.seg_e0_z.data(), pb_ptr, ib);
        Vec3N<T> d2 = Vec3N<T>::gather(cache.seg_d_x.data(), cache.seg_d_y.data(), cache.seg_d_z.data(), pb_ptr, ib);
        F a_len2 = T::gather(cache.seg_len2.data(), pa_ptr, ia);
        F e_len2 = T::gather(cache.seg_len2.data(), pb_ptr, ib);
        F ra = T::gather(bodies.shape_radius.data(), pa_ptr, ia);
        F rb = T::gather(bodies.shape_radius.data(), pb_ptr, ib);

        Vec3N<T> r = a0 - b0;
        F f_dot = simd::dot<T>(d2, r);
        F b_dot = simd::dot<T>(d1, d2);
        F c_dot = simd::dot<T>(d1, r);
        F denom = T::fmsub(a_len2, e_len2, T::mul(b_dot, b_dot));

        M a_ok = T::cmp_gt(a_len2, eps12);
        M e_ok = T::cmp_gt(e_len2, eps12);
        M denom_ok = T::cmp_gt(denom, eps10);
        F s = T::select(
            denom_ok,
            T::clamp(T::div(T::fmsub(b_dot, f_dot, T::mul(c_dot, e_len2)), T::max(denom, eps10)), zero_v, one_v),
            zero_v
        );
        F t_nom = T::fmadd(b_dot, s, f_dot);
        F t = T::div(t_nom, T::max(e_len2, eps12));

        M t_lt0 = T::cmp_lt(t, zero_v);
        M t_gt1 = T::cmp_gt(t, one_v);
        F s_at0 = T::clamp(T::div(T::neg(c_dot), T::max(a_len2, eps12)), zero_v, one_v);
        F s_at1 = T::clamp(T::div(T::sub(b_dot, c_dot), T::max(a_len2, eps12)), zero_v, one_v);
        s = T::select(t_lt0, s_at0, T::select(t_gt1, s_at1, s));
        t = T::clamp(t, zero_v, one_v);

        s = T::select(e_ok, s, s_at0);
        s = T::select(a_ok, s, zero_v);
        t = T::select(e_ok, t, zero_v);

        Vec3N<T> pa = fmadd<T>(d1, s, a0);
        Vec3N<T> pb = fmadd<T>(d2, t, b0);
        Vec3N<T> diff = pa - pb;
        F dist2 = simd::dot<T>(diff, diff);
        F r_sum = T::add(T::add(ra, rb), pad_v);
        M hit = T::mask_and(near_mask, T::cmp_lt(dist2, T::mul(r_sum, r_sum)));

        uint32_t hit_bits = static_cast<uint32_t>(T::movemask(hit));
        if (!hit_bits) {
            continue;
        }

        alignas(64) float pax[kSimdLaneWidth], pay[kSimdLaneWidth], paz[kSimdLaneWidth];
        alignas(64) float pbx[kSimdLaneWidth], pby[kSimdLaneWidth], pbz[kSimdLaneWidth];
        pa.store(pax, pay, paz);
        pb.store(pbx, pby, pbz);

        while (hit_bits) {
            const int lane = ctz_u32(hit_bits);
            hit_bits &= (hit_bits - 1u);
            const int32_t a_i = pa_ptr[lane];
            const int32_t b_i = pb_ptr[lane];
            Vec3 c1{pax[lane], pay[lane], paz[lane]};
            Vec3 c2{pbx[lane], pby[lane], pbz[lane]};
            refine_parallel_segment_contact_scalar(
                {cache.seg_e0_x[a_i], cache.seg_e0_y[a_i], cache.seg_e0_z[a_i]},
                {cache.seg_d_x[a_i], cache.seg_d_y[a_i], cache.seg_d_z[a_i]},
                cache.seg_len2[a_i],
                {cache.seg_e0_x[b_i], cache.seg_e0_y[b_i], cache.seg_e0_z[b_i]},
                {cache.seg_d_x[b_i], cache.seg_d_y[b_i], cache.seg_d_z[b_i]},
                cache.seg_len2[b_i],
                c1, c2
            );
            const float r_a = bodies.shape_radius[a_i];
            const float r_b = bodies.shape_radius[b_i];
            const float r_s = r_a + r_b + pad;
            const Vec3 df = c1 - c2;
            const float d2_f = length_sq(df);
            if (d2_f >= r_s * r_s) {
                continue;
            }
            const float d = std::sqrt(std::max(d2_f, 1e-12f));
            const Vec3 norm = d2_f > 1e-12f ? (df / d) : Vec3{0.0f, 1.0f, 0.0f};
            const Vec3 pa_pos{bodies.pos_x[a_i], bodies.pos_y[a_i], bodies.pos_z[a_i]};
            const Vec3 pb_pos{bodies.pos_x[b_i], bodies.pos_y[b_i], bodies.pos_z[b_i]};
            const Quat qa_s{bodies.quat_x[a_i], bodies.quat_y[a_i], bodies.quat_z[a_i], bodies.quat_w[a_i]};
            const Quat qb_s{bodies.quat_x[b_i], bodies.quat_y[b_i], bodies.quat_z[b_i], bodies.quat_w[b_i]};

            ContactRecord rec;
            rec.body_a = a_i;
            rec.body_b = b_i;
            rec.local_r_a = quat_inv_rotate(qa_s, (c1 - norm * r_a) - pa_pos);
            rec.local_r_b = quat_inv_rotate(qb_s, (c2 + norm * r_b) - pb_pos);
            rec.normal = norm;
            rec.penetration = r_s - d;
            rec.friction = 0.5f * (bodies.friction[a_i] + bodies.friction[b_i]);
            rec.restitution = std::max(bodies.restitution[a_i], bodies.restitution[b_i]);
            out_contacts.push_back(rec);
        }
    }
    for (; k < cap_count; ++k) {
        const int32_t a = cap_a[k];
        const int32_t b = cap_b[k];
        const float dx = bodies.pos_x[a] - bodies.pos_x[b];
        const float dy = bodies.pos_y[a] - bodies.pos_y[b];
        const float dz = bodies.pos_z[a] - bodies.pos_z[b];
        const float r_max = bodies.body_bound_r[a] + bodies.body_bound_r[b] + pad;
        if (dx * dx + dy * dy + dz * dz < r_max * r_max) {
            narrowphase_capsule_pair_scalar(a, b, bodies, pad, out_contacts);
        }
    }

    // 2. Box-Box & Box-Capsule pairs: SIMD swept bounding-sphere prefilter + cached axes narrowphase!
    int32_t bi = 0;
    for (; bi + T::kWidth <= box_count; bi += T::kWidth) {
        const int32_t *pa_ptr = &box_a[bi];
        const int32_t *pb_ptr = &box_b[bi];
        const I ia = T::load_i(pa_ptr);
        const I ib = T::load_i(pb_ptr);

        Vec3N<T> pos_a = Vec3N<T>::gather(bodies.pos_x.data(), bodies.pos_y.data(), bodies.pos_z.data(), pa_ptr, ia);
        Vec3N<T> pos_b = Vec3N<T>::gather(bodies.pos_x.data(), bodies.pos_y.data(), bodies.pos_z.data(), pb_ptr, ib);
        F sbr_a = T::gather(cache.sweep_bound_r.data(), pa_ptr, ia);
        F sbr_b = T::gather(cache.sweep_bound_r.data(), pb_ptr, ib);

        Vec3N<T> diff = pos_a - pos_b;
        F d2 = simd::dot<T>(diff, diff);
        F max_d = T::add(T::add(sbr_a, sbr_b), pad_v);
        uint32_t bits = static_cast<uint32_t>(T::movemask(T::cmp_le(d2, T::mul(max_d, max_d))));
        while (bits) {
            const int lane = ctz_u32(bits);
            bits &= (bits - 1u);
            const uint8_t fl = box_flags[bi + lane];
            narrowphase_box_pair_cached_scalar(
                pa_ptr[lane], pb_ptr[lane], (fl & 1u) != 0u, (fl & 2u) != 0u, bodies, cache, pad, out_contacts
            );
        }
    }
    for (; bi < box_count; ++bi) {
        const int32_t a = box_a[bi];
        const int32_t b = box_b[bi];
        const uint8_t fl = box_flags[bi];
        narrowphase_box_pair_cached_scalar(
            a, b, (fl & 1u) != 0u, (fl & 2u) != 0u, bodies, cache, pad, out_contacts
        );
    }
}

template <typename T>
void compute_pre_rel_vn_impl(
    const RigidBodySoA &bodies,
    const ContactRecord *contacts,
    size_t contact_count,
    float *out_pre_rel_vn
) {
    for (size_t ci = 0; ci < contact_count; ++ci) {
        const ContactRecord &c = contacts[ci];
        const int32_t a = c.body_a;
        const int32_t b = c.body_b;
        const Quat qa{bodies.quat_x[a], bodies.quat_y[a], bodies.quat_z[a], bodies.quat_w[a]};
        const Vec3 ra = quat_rotate(qa, c.local_r_a);
        const Vec3 va{bodies.vel_x[a], bodies.vel_y[a], bodies.vel_z[a]};
        const Vec3 wa{bodies.omega_x[a], bodies.omega_y[a], bodies.omega_z[a]};
        const Vec3 vp1 = va + cross(wa, ra);

        Vec3 vp2 = c.collider_vel;
        if (b >= 0) {
            const Quat qb{bodies.quat_x[b], bodies.quat_y[b], bodies.quat_z[b], bodies.quat_w[b]};
            const Vec3 rb = quat_rotate(qb, c.local_r_b);
            const Vec3 vb{bodies.vel_x[b], bodies.vel_y[b], bodies.vel_z[b]};
            const Vec3 wb{bodies.omega_x[b], bodies.omega_y[b], bodies.omega_z[b]};
            vp2 = vb + cross(wb, rb);
        }
        out_pre_rel_vn[ci] = dot(vp1 - vp2, c.normal);
    }
}

template <typename T>
void solve_contacts_position_impl(
    RigidBodySoA &bodies,
    ContactRecord *contacts,
    size_t contact_count,
    const SimSettings &settings,
    float dt_s,
    bool reverse
) {
    if (contact_count == 0) {
        return;
    }
    const float inv_dt2 = 1.0f / (dt_s * dt_s);
    for (size_t step_i = 0; step_i < contact_count; ++step_i) {
        const size_t ci = reverse ? (contact_count - 1 - step_i) : step_i;
        ContactRecord &c = contacts[ci];
        const int32_t a = c.body_a;
        const int32_t b = c.body_b;

        const bool dyn_a = (bodies.body_mode[a] != static_cast<int32_t>(BodyMode::KINEMATIC));
        const bool dyn_b = (b >= 0) && (bodies.body_mode[b] != static_cast<int32_t>(BodyMode::KINEMATIC));
        const bool same_layer_dyn_self = (b >= 0) && dyn_a && dyn_b &&
            (bodies.collision_layer[a] == bodies.collision_layer[b]);
        const bool cross_layer_dyn = (b >= 0) && dyn_a && dyn_b &&
            (bodies.collision_layer[a] != bodies.collision_layer[b]);
        const float c_comp = same_layer_dyn_self
                                 ? (settings.contact_compliance * 3.5f)
                                 : (cross_layer_dyn ? (settings.contact_compliance * 0.08f) : settings.contact_compliance);
        const float alpha_tilde = c_comp * inv_dt2;

        const Vec3 xa{bodies.pos_x[a], bodies.pos_y[a], bodies.pos_z[a]};
        const Quat qa{bodies.quat_x[a], bodies.quat_y[a], bodies.quat_z[a], bodies.quat_w[a]};
        const Vec3 ra = quat_rotate(qa, c.local_r_a);
        const Vec3 p1 = xa + ra;

        Vec3 xb{0.0f, 0.0f, 0.0f};
        Quat qb = Quat::identity();
        Vec3 rb{0.0f, 0.0f, 0.0f};
        Vec3 p2 = c.world_point_b;
        if (b >= 0) {
            xb = {bodies.pos_x[b], bodies.pos_y[b], bodies.pos_z[b]};
            qb = {bodies.quat_x[b], bodies.quat_y[b], bodies.quat_z[b], bodies.quat_w[b]};
            rb = quat_rotate(qb, c.local_r_b);
            p2 = xb + rb;
        }

        const float d = dot(p1 - p2, c.normal);
        if (d >= 0.0f) {
            continue;
        }
        const float pen_eff = std::min(-d, cross_layer_dyn ? 0.06f : 0.03f);

        // Single-pass local inertia projection: reuse ld_a/ld_b for both w and angular impulse
        Vec3 ld_a{0.0f, 0.0f, 0.0f};
        float w1 = 0.0f;
        if (dyn_a) {
            const Vec3 lv_a = quat_inv_rotate(qa, cross(ra, c.normal));
            ld_a = {lv_a.x * bodies.inv_ix[a], lv_a.y * bodies.inv_iy[a], lv_a.z * bodies.inv_iz[a]};
            w1 = bodies.inv_mass[a] + dot(lv_a, ld_a);
        }
        Vec3 ld_b{0.0f, 0.0f, 0.0f};
        float w2 = 0.0f;
        if (dyn_b) {
            const Vec3 lv_b = quat_inv_rotate(qb, cross(rb, c.normal));
            ld_b = {lv_b.x * bodies.inv_ix[b], lv_b.y * bodies.inv_iy[b], lv_b.z * bodies.inv_iz[b]};
            w2 = bodies.inv_mass[b] + dot(lv_b, ld_b);
        }
        const float w_sum = w1 + w2;
        if (w_sum <= 1e-12f) {
            continue;
        }

        float dlam = (pen_eff - alpha_tilde * c.lambda_n) / (w_sum + alpha_tilde);
        const float new_lam = std::max(0.0f, c.lambda_n + dlam);
        dlam = new_lam - c.lambda_n;
        c.lambda_n = new_lam;

        const bool moved_normal = (std::abs(dlam) > 1e-12f);
        if (moved_normal) {
            const Vec3 p_n = c.normal * dlam;
            if (dyn_a) {
                apply_body_impulse_precomputed_scalar(bodies, a, qa, p_n, quat_rotate(qa, ld_a * dlam), true);
            }
            if (dyn_b) {
                apply_body_impulse_precomputed_scalar(bodies, b, qb, -p_n, quat_rotate(qb, ld_b * (-dlam)), true);
            }
        }

        if (c.friction > 0.0f && c.lambda_n > 0.0f) {
            Quat qa_cur = qa;
            Vec3 ra_cur = ra;
            Vec3 p1_cur = p1;
            if (moved_normal && dyn_a) {
                const Vec3 xa_cur{bodies.pos_x[a], bodies.pos_y[a], bodies.pos_z[a]};
                qa_cur = {bodies.quat_x[a], bodies.quat_y[a], bodies.quat_z[a], bodies.quat_w[a]};
                ra_cur = quat_rotate(qa_cur, c.local_r_a);
                p1_cur = xa_cur + ra_cur;
            }
            const Vec3 xa_prev{bodies.prev_pos_x[a], bodies.prev_pos_y[a], bodies.prev_pos_z[a]};
            const Quat qa_prev{bodies.prev_quat_x[a], bodies.prev_quat_y[a], bodies.prev_quat_z[a], bodies.prev_quat_w[a]};
            const Vec3 p1_prev = xa_prev + quat_rotate(qa_prev, c.local_r_a);

            Vec3 p2_cur = p2;
            Vec3 p2_prev = c.world_point_b - c.collider_vel * dt_s;
            Vec3 rb_cur = rb;
            Quat qb_cur = qb;
            if (b >= 0) {
                if (moved_normal && dyn_b) {
                    const Vec3 xb_cur{bodies.pos_x[b], bodies.pos_y[b], bodies.pos_z[b]};
                    qb_cur = {bodies.quat_x[b], bodies.quat_y[b], bodies.quat_z[b], bodies.quat_w[b]};
                    rb_cur = quat_rotate(qb_cur, c.local_r_b);
                    p2_cur = xb_cur + rb_cur;
                }
                const Vec3 xb_prev{bodies.prev_pos_x[b], bodies.prev_pos_y[b], bodies.prev_pos_z[b]};
                const Quat qb_prev{bodies.prev_quat_x[b], bodies.prev_quat_y[b], bodies.prev_quat_z[b], bodies.prev_quat_w[b]};
                p2_prev = xb_prev + quat_rotate(qb_prev, c.local_r_b);
            }

            const Vec3 dp = (p1_cur - p1_prev) - (p2_cur - p2_prev);
            const Vec3 dp_t = dp - c.normal * dot(dp, c.normal);
            const float t_len = length(dp_t);
            if (t_len > 1e-7f) {
                const Vec3 t_dir = dp_t / t_len;
                Vec3 ldt_a{0.0f, 0.0f, 0.0f};
                float wt1 = 0.0f;
                if (dyn_a) {
                    const Vec3 lvt_a = quat_inv_rotate(qa_cur, cross(ra_cur, t_dir));
                    ldt_a = {lvt_a.x * bodies.inv_ix[a], lvt_a.y * bodies.inv_iy[a], lvt_a.z * bodies.inv_iz[a]};
                    wt1 = bodies.inv_mass[a] + dot(lvt_a, ldt_a);
                }
                Vec3 ldt_b{0.0f, 0.0f, 0.0f};
                float wt2 = 0.0f;
                if (dyn_b) {
                    const Vec3 lvt_b = quat_inv_rotate(qb_cur, cross(rb_cur, t_dir));
                    ldt_b = {lvt_b.x * bodies.inv_ix[b], lvt_b.y * bodies.inv_iy[b], lvt_b.z * bodies.inv_iz[b]};
                    wt2 = bodies.inv_mass[b] + dot(lvt_b, ldt_b);
                }
                const float wt = wt1 + wt2;
                if (wt > 1e-12f) {
                    const float lam_t = t_len / wt;
                    if (lam_t <= c.friction * c.lambda_n) {
                        const Vec3 p_t = -t_dir * lam_t;
                        if (dyn_a) {
                            apply_body_impulse_precomputed_scalar(bodies, a, qa_cur, p_t, quat_rotate(qa_cur, ldt_a * (-lam_t)), true);
                        }
                        if (dyn_b) {
                            apply_body_impulse_precomputed_scalar(bodies, b, qb_cur, -p_t, quat_rotate(qb_cur, ldt_b * lam_t), true);
                        }
                    }
                }
            }
        }
    }
}

template <typename T>
void solve_contacts_velocity_impl(
    RigidBodySoA &bodies,
    const ContactRecord *contacts,
    size_t contact_count,
    const float *pre_rel_vn,
    std::vector<ContactVelCache> &vel_cache_scratch,
    const SimSettings &settings,
    float dt_s
) {
    if (contact_count == 0) {
        return;
    }
    const float g_mag = length(settings.gravity);
    const float bounce_threshold = 2.0f * g_mag * dt_s;
    const float inv_dt = 1.0f / dt_s;

    // Precompute per-active-contact ra, rb, ang_axis_a, ang_axis_b, inv_wn ONCE (quats are invariant across velocity passes!)
    vel_cache_scratch.clear();
    vel_cache_scratch.reserve(contact_count);

    for (size_t ci = 0; ci < contact_count; ++ci) {
        const ContactRecord &c = contacts[ci];
        if (c.lambda_n <= 0.0f) {
            continue;
        }
        const int32_t a = c.body_a;
        const int32_t b = c.body_b;
        const bool dyn_a = (bodies.body_mode[a] != static_cast<int32_t>(BodyMode::KINEMATIC));
        const bool dyn_b = (b >= 0) && (bodies.body_mode[b] != static_cast<int32_t>(BodyMode::KINEMATIC));

        const Quat qa{bodies.quat_x[a], bodies.quat_y[a], bodies.quat_z[a], bodies.quat_w[a]};
        const Vec3 ra = quat_rotate(qa, c.local_r_a);
        Vec3 ang_axis_a{0.0f, 0.0f, 0.0f};
        float wn1 = 0.0f;
        if (dyn_a) {
            const Vec3 lv_a = quat_inv_rotate(qa, cross(ra, c.normal));
            const Vec3 ld_a{lv_a.x * bodies.inv_ix[a], lv_a.y * bodies.inv_iy[a], lv_a.z * bodies.inv_iz[a]};
            wn1 = bodies.inv_mass[a] + dot(lv_a, ld_a);
            ang_axis_a = quat_rotate(qa, ld_a);
        }

        Vec3 rb{0.0f, 0.0f, 0.0f};
        Vec3 ang_axis_b{0.0f, 0.0f, 0.0f};
        float wn2 = 0.0f;
        if (b >= 0) {
            const Quat qb{bodies.quat_x[b], bodies.quat_y[b], bodies.quat_z[b], bodies.quat_w[b]};
            rb = quat_rotate(qb, c.local_r_b);
            if (dyn_b) {
                const Vec3 lv_b = quat_inv_rotate(qb, cross(rb, c.normal));
                const Vec3 ld_b{lv_b.x * bodies.inv_ix[b], lv_b.y * bodies.inv_iy[b], lv_b.z * bodies.inv_iz[b]};
                wn2 = bodies.inv_mass[b] + dot(lv_b, ld_b);
                ang_axis_b = quat_rotate(qb, ld_b);
            }
        }

        const float wn = wn1 + wn2;
        if (wn <= 1e-12f) {
            continue;
        }

        const float v_pre_n = pre_rel_vn[ci];
        const bool should_bounce = (c.restitution > 1e-4f && v_pre_n < -bounce_threshold);
        float desired_vn = 0.0f;
        if (should_bounce) {
            desired_vn = -c.restitution * v_pre_n;
        } else if (v_pre_n > 0.0f) {
            desired_vn = v_pre_n;
        }

        ContactVelCache item;
        item.a = a;
        item.b = b;
        item.ra = ra;
        item.rb = rb;
        item.ang_axis_a = ang_axis_a;
        item.ang_axis_b = ang_axis_b;
        item.normal = c.normal;
        item.collider_vel = c.collider_vel;
        item.inv_wn = 1.0f / wn;
        item.dep_budget = c.lambda_n;
        item.desired_vn = desired_vn;
        item.lambda_n = c.lambda_n;
        item.friction = c.friction;
        item.restitution = c.restitution;
        item.flags = (should_bounce ? 1u : 0u) | (dyn_a ? 2u : 0u) | (dyn_b ? 4u : 0u);
        vel_cache_scratch.push_back(item);
    }

    const size_t active_n = vel_cache_scratch.size();
    if (active_n == 0) {
        return;
    }

    // Pass 0 & 1: Normal restitution / depenetration cancellation (ZERO quaternion ops!)
    for (int pass = 0; pass < 2; ++pass) {
        const bool rev = (pass == 1);
        for (size_t step_i = 0; step_i < active_n; ++step_i) {
            ContactVelCache &item = vel_cache_scratch[rev ? (active_n - 1 - step_i) : step_i];
            const int32_t a = item.a;
            const int32_t b = item.b;

            const Vec3 vp1{
                bodies.vel_x[a] + (bodies.omega_y[a] * item.ra.z - bodies.omega_z[a] * item.ra.y),
                bodies.vel_y[a] + (bodies.omega_z[a] * item.ra.x - bodies.omega_x[a] * item.ra.z),
                bodies.vel_z[a] + (bodies.omega_x[a] * item.ra.y - bodies.omega_y[a] * item.ra.x),
            };
            Vec3 vp2 = item.collider_vel;
            if (b >= 0) {
                vp2 = {
                    bodies.vel_x[b] + (bodies.omega_y[b] * item.rb.z - bodies.omega_z[b] * item.rb.y),
                    bodies.vel_y[b] + (bodies.omega_z[b] * item.rb.x - bodies.omega_x[b] * item.rb.z),
                    bodies.vel_z[b] + (bodies.omega_x[b] * item.rb.y - bodies.omega_y[b] * item.rb.x),
                };
            }

            const float vn = dot(vp1 - vp2, item.normal);
            const bool should_bounce = (item.flags & 1u) != 0u;
            float imp = 0.0f;

            if (vn > item.desired_vn + 1e-5f) {
                const float max_imp = item.dep_budget * inv_dt;
                const float req_imp = (vn - item.desired_vn) * item.inv_wn;
                const float cancel_imp = std::min(req_imp, max_imp);
                if (cancel_imp > 1e-5f) {
                    item.dep_budget = std::max(0.0f, item.dep_budget - cancel_imp * dt_s);
                    imp = -cancel_imp;
                }
            } else if (should_bounce && pass == 0 && vn < item.desired_vn - 1e-5f) {
                imp = (item.desired_vn - vn) * item.inv_wn;
            } else if (b >= 0 && pass == 0 && !should_bounce && item.restitution < 0.01f && vn < -1e-5f) {
                imp = (-vn * 0.35f) * item.inv_wn;
            }

            if (imp != 0.0f) {
                if (item.flags & 2u) {
                    const float lin_a = imp * bodies.inv_mass[a];
                    bodies.vel_x[a] += item.normal.x * lin_a;
                    bodies.vel_y[a] += item.normal.y * lin_a;
                    bodies.vel_z[a] += item.normal.z * lin_a;
                    bodies.omega_x[a] += item.ang_axis_a.x * imp;
                    bodies.omega_y[a] += item.ang_axis_a.y * imp;
                    bodies.omega_z[a] += item.ang_axis_a.z * imp;
                }
                if (item.flags & 4u) {
                    const float lin_b = -imp * bodies.inv_mass[b];
                    bodies.vel_x[b] += item.normal.x * lin_b;
                    bodies.vel_y[b] += item.normal.y * lin_b;
                    bodies.vel_z[b] += item.normal.z * lin_b;
                    bodies.omega_x[b] -= item.ang_axis_b.x * imp;
                    bodies.omega_y[b] -= item.ang_axis_b.y * imp;
                    bodies.omega_z[b] -= item.ang_axis_b.z * imp;
                }
            }
        }
    }

    // Pass 2: Dynamic Coulomb friction (reuses cached ra/rb + single-pass local inertia!)
    for (size_t ci = 0; ci < active_n; ++ci) {
        const ContactVelCache &item = vel_cache_scratch[ci];
        if (item.friction <= 0.0f) {
            continue;
        }
        const int32_t a = item.a;
        const int32_t b = item.b;

        const Vec3 vp1{
            bodies.vel_x[a] + (bodies.omega_y[a] * item.ra.z - bodies.omega_z[a] * item.ra.y),
            bodies.vel_y[a] + (bodies.omega_z[a] * item.ra.x - bodies.omega_x[a] * item.ra.z),
            bodies.vel_z[a] + (bodies.omega_x[a] * item.ra.y - bodies.omega_y[a] * item.ra.x),
        };
        Vec3 vp2 = item.collider_vel;
        if (b >= 0) {
            vp2 = {
                bodies.vel_x[b] + (bodies.omega_y[b] * item.rb.z - bodies.omega_z[b] * item.rb.y),
                bodies.vel_y[b] + (bodies.omega_z[b] * item.rb.x - bodies.omega_x[b] * item.rb.z),
                bodies.vel_z[b] + (bodies.omega_x[b] * item.rb.y - bodies.omega_y[b] * item.rb.x),
            };
        }

        const Vec3 v_rel = vp1 - vp2;
        const Vec3 vt = v_rel - item.normal * dot(v_rel, item.normal);
        const float vt_len2 = length_sq(vt);
        if (vt_len2 <= 1e-12f) {
            continue;
        }
        const float vt_len = std::sqrt(vt_len2);
        const Vec3 t_dir = vt * (1.0f / vt_len);

        const bool dyn_a = (item.flags & 2u) != 0u;
        const bool dyn_b = (item.flags & 4u) != 0u;
        Quat qa = Quat::identity();
        Vec3 ldt_a{0.0f, 0.0f, 0.0f};
        float wt1 = 0.0f;
        if (dyn_a) {
            qa = {bodies.quat_x[a], bodies.quat_y[a], bodies.quat_z[a], bodies.quat_w[a]};
            const Vec3 lvt_a = quat_inv_rotate(qa, cross(item.ra, t_dir));
            ldt_a = {lvt_a.x * bodies.inv_ix[a], lvt_a.y * bodies.inv_iy[a], lvt_a.z * bodies.inv_iz[a]};
            wt1 = bodies.inv_mass[a] + dot(lvt_a, ldt_a);
        }
        Quat qb = Quat::identity();
        Vec3 ldt_b{0.0f, 0.0f, 0.0f};
        float wt2 = 0.0f;
        if (dyn_b) {
            qb = {bodies.quat_x[b], bodies.quat_y[b], bodies.quat_z[b], bodies.quat_w[b]};
            const Vec3 lvt_b = quat_inv_rotate(qb, cross(item.rb, t_dir));
            ldt_b = {lvt_b.x * bodies.inv_ix[b], lvt_b.y * bodies.inv_iy[b], lvt_b.z * bodies.inv_iz[b]};
            wt2 = bodies.inv_mass[b] + dot(lvt_b, ldt_b);
        }
        const float wt = wt1 + wt2;
        if (wt > 1e-12f) {
            const float max_jt = item.friction * (item.lambda_n * inv_dt);
            const float jt = std::min(vt_len / wt, max_jt);
            const Vec3 j_t = -t_dir * jt;
            if (dyn_a) {
                apply_body_impulse_precomputed_scalar(bodies, a, qa, j_t, quat_rotate(qa, ldt_a * (-jt)), false);
            }
            if (dyn_b) {
                apply_body_impulse_precomputed_scalar(bodies, b, qb, -j_t, quat_rotate(qb, ldt_b * jt), false);
            }
        }
    }
}

// ============================================================================
// Vectorized Cloth Kernels (SSE4.2 / AVX2 / AVX-512)
// ============================================================================

template <typename T>
void solve_cloth_stretch_batch_impl(
    ClothParticleSoA &particles,
    ClothStretchBatch &batch,
    float dt_s,
    float global_stretch_comp,
    float global_compress_comp
) {
    using F = typename T::FloatN;
    using I = typename T::IntN;
    using M = typename T::MaskN;

    const F inv_dt2 = T::set1(1.0f / (dt_s * dt_s));
    const F g_stretch = T::set1(std::max(0.0f, global_stretch_comp));
    const F g_comp = T::set1(global_compress_comp);
    const F zero_v = T::zero();
    const F eps12 = T::set1(1e-12f);
    const F eps7 = T::set1(1e-7f);

    float *px = particles.pos_x.data();
    float *py = particles.pos_y.data();
    float *pz = particles.pos_z.data();
    const float *inv_m = particles.inv_mass.data();

    for (int32_t k = 0; k < batch.count; k += T::kWidth) {
        const int32_t *idx_a = &batch.a[k];
        const int32_t *idx_b = &batch.b[k];
        const I ia = T::load_i(idx_a);
        const I ib = T::load_i(idx_b);

        F wa = T::gather(inv_m, idx_a, ia);
        F wb = T::gather(inv_m, idx_b, ib);
        F w_sum = T::add(wa, wb);
        M has_w = T::cmp_gt(w_sum, eps12);
        if (!T::any_true(has_w)) {
            continue;
        }

        Vec3N<T> pa = Vec3N<T>::gather(px, py, pz, idx_a, ia);
        Vec3N<T> pb = Vec3N<T>::gather(px, py, pz, idx_b, ib);
        Vec3N<T> d = pa - pb;
        F d2 = simd::dot<T>(d, d);
        M d_ok = T::mask_and(has_w, T::cmp_gt(d2, eps12));
        if (!T::any_true(d_ok)) {
            continue;
        }

        F safe_d2 = T::max(d2, eps12);
        F inv_len = T::rsqrt_fast(safe_d2);
        F len = T::mul(safe_d2, inv_len);
        F rlen = T::load(&batch.rest_length[k]);
        F c = T::sub(len, rlen);

        F sc = T::load(&batch.stretch_compliance[k]);
        F cc = T::load(&batch.compress_compliance[k]);
        F eff_s = T::select(T::cmp_ge(sc, zero_v), sc, g_stretch);
        F eff_c = T::select(T::cmp_ge(cc, zero_v), cc, g_comp);

        M is_comp = T::cmp_lt(c, zero_v);
        F comp = T::select(is_comp, eff_c, eff_s);
        M comp_enabled = T::cmp_ge(comp, zero_v);
        M active = T::mask_and(
            T::mask_and(d_ok, comp_enabled),
            T::cmp_gt(T::abs(c), eps7)
        );

        F lam = T::load(&batch.lambda[k]);
        // Clear positive compression lambda when compression is disabled on compressed lanes
        M clear_pos_lam = T::mask_and(T::mask_and(is_comp, T::mask_not(comp_enabled)), T::cmp_gt(lam, zero_v));
        lam = T::select(clear_pos_lam, zero_v, lam);

        if (!T::any_true(active)) {
            if (T::any_true(clear_pos_lam)) {
                T::store(&batch.lambda[k], lam);
            }
            continue;
        }

        F old_lam = T::select(is_comp, T::max(zero_v, lam), T::min(zero_v, lam));
        F alpha_tilde = T::mul(T::max(comp, zero_v), inv_dt2);
        F denom = T::max(T::add(w_sum, alpha_tilde), eps12);
        F raw_dlam = T::div(T::neg(T::fmadd(alpha_tilde, old_lam, c)), denom);
        F sum_lam = T::add(old_lam, raw_dlam);
        F new_lam = T::select(is_comp, T::max(zero_v, sum_lam), T::min(zero_v, sum_lam));
        F dlam = T::select(active, T::sub(new_lam, old_lam), zero_v);
        lam = T::select(active, new_lam, lam);
        T::store(&batch.lambda[k], lam);

        F s = T::mul(dlam, inv_len);
        Vec3N<T> corr = d * s;

        int mask_a = T::movemask(T::mask_and(active, T::cmp_gt(wa, zero_v)));
        int mask_b = T::movemask(T::mask_and(active, T::cmp_gt(wb, zero_v)));
        if (mask_a) {
            Vec3N<T> npa = fmadd<T>(corr, wa, pa);
            npa.scatter_masked(px, py, pz, idx_a, ia, mask_a);
        }
        if (mask_b) {
            Vec3N<T> npb = fmadd<T>(corr.neg(), wb, pb);
            npb.scatter_masked(px, py, pz, idx_b, ib, mask_b);
        }
    }
}

template <typename T>
void solve_cloth_bend_batch_impl(
    ClothParticleSoA &particles,
    ClothBendBatch &batch,
    float dt_s,
    float global_bend_comp,
    float bend_damp,
    float max_disp_cap,
    float prev_abs_factor
) {
    using F = typename T::FloatN;
    using I = typename T::IntN;
    using M = typename T::MaskN;

    const F inv_dt2 = T::set1(1.0f / (dt_s * dt_s));
    const F g_bend = T::set1(std::max(0.0f, global_bend_comp));
    const F zero_v = T::zero();
    const F one_v = T::set1(1.0f);
    const F neg_one_v = T::set1(-1.0f);
    const F comp_cut = T::set1(9.5f);
    const F eps10 = T::set1(1e-10f);
    const F eps12 = T::set1(1e-12f);
    const F eps5 = T::set1(1e-5f);
    const F min_elen = T::set1(0.0015f);
    const F min_h = T::set1(0.0010f);
    const F max_u = T::set1(6.0f);
    const F bd_v = T::set1(bend_damp);
    const F one_p_bd = T::set1(1.0f + bend_damp);
    const F cap_v = T::set1(max_disp_cap);
    const bool use_damp = (bend_damp > 1e-5f);
    const bool use_prev_abs = (prev_abs_factor > 1e-6f);
    const F prev_abs_v = T::set1(prev_abs_factor);

    float *px = particles.pos_x.data();
    float *py = particles.pos_y.data();
    float *pz = particles.pos_z.data();
    float *ppx = particles.prev_pos_x.data();
    float *ppy = particles.prev_pos_y.data();
    float *ppz = particles.prev_pos_z.data();
    const float *inv_m = particles.inv_mass.data();

    for (int32_t k = 0; k < batch.count; k += T::kWidth) {
        F raw_c = T::load(&batch.compliance[k]);
        F comp = T::select(T::cmp_ge(raw_c, zero_v), raw_c, g_bend);
        M active = T::cmp_lt(comp, comp_cut);
        if (!T::any_true(active)) {
            continue;
        }

        const int32_t *ip0 = &batch.p0[k];
        const int32_t *ip1 = &batch.p1[k];
        const int32_t *ip2 = &batch.p2[k];
        const int32_t *ip3 = &batch.p3[k];
        const I i0 = T::load_i(ip0);
        const I i1 = T::load_i(ip1);
        const I i2 = T::load_i(ip2);
        const I i3 = T::load_i(ip3);

        Vec3N<T> x0 = Vec3N<T>::gather(px, py, pz, ip0, i0);
        Vec3N<T> x1 = Vec3N<T>::gather(px, py, pz, ip1, i1);
        Vec3N<T> x2 = Vec3N<T>::gather(px, py, pz, ip2, i2);
        Vec3N<T> x3 = Vec3N<T>::gather(px, py, pz, ip3, i3);

        Vec3N<T> e = x1 - x0;
        F elen2 = simd::dot<T>(e, e);
        Vec3N<T> p2 = x2 - x0;
        Vec3N<T> p3 = x3 - x0;
        Vec3N<T> c1 = simd::cross<T>(e, p2);
        Vec3N<T> c2 = simd::cross<T>(p3, e);
        F a1_sq = simd::dot<T>(c1, c1);
        F a2_sq = simd::dot<T>(c2, c2);

        active = T::mask_and(active, T::cmp_ge(elen2, eps10));
        active = T::mask_and(active, T::mask_and(T::cmp_ge(a1_sq, eps12), T::cmp_ge(a2_sq, eps12)));
        if (!T::any_true(active)) {
            continue;
        }

        F inv_elen = T::rsqrt_fast(T::max(elen2, eps10));
        F elen = T::mul(elen2, inv_elen);
        F inv_a1 = T::rsqrt_fast(T::max(a1_sq, eps12));
        F inv_a2 = T::rsqrt_fast(T::max(a2_sq, eps12));
        F h_cur = T::min(T::mul(T::mul(a1_sq, inv_a1), inv_elen), T::mul(T::mul(a2_sq, inv_a2), inv_elen));

        active = T::mask_and(active, T::mask_and(T::cmp_ge(elen, min_elen), T::cmp_ge(h_cur, min_h)));
        if (!T::any_true(active)) {
            continue;
        }

        Vec3N<T> n1 = c1 * inv_a1;
        Vec3N<T> n2 = c2 * inv_a2;
        Vec3N<T> e_hat = e * inv_elen;

        F cos_phi = T::clamp(simd::dot<T>(n1, n2), neg_one_v, one_v);
        F sin_phi = simd::dot<T>(e_hat, simd::cross<T>(n1, n2));
        F cr = T::load(&batch.cos_rest[k]);
        F sr = T::load(&batch.sin_rest[k]);
        F cos_d = T::fmadd(cos_phi, cr, T::mul(sin_phi, sr));
        F sin_d = T::fmsub(sin_phi, cr, T::mul(cos_phi, sr));

        F C = simd::atan2_simd<T>(sin_d, cos_d);
        active = T::mask_and(active, T::cmp_ge(T::abs(C), eps5));
        if (!T::any_true(active)) {
            continue;
        }

        F inv_elen2 = T::mul(inv_elen, inv_elen);
        F u2 = T::mul(simd::dot<T>(e, p2), inv_elen2);
        F u3 = T::mul(simd::dot<T>(e, p3), inv_elen2);
        F u_max = T::max(T::abs(u2), T::abs(u3));
        active = T::mask_and(active, T::cmp_le(u_max, max_u));
        if (!T::any_true(active)) {
            continue;
        }

        F w0 = T::gather(inv_m, ip0, i0);
        F w1 = T::gather(inv_m, ip1, i1);
        F w2 = T::gather(inv_m, ip2, i2);
        F w3 = T::gather(inv_m, ip3, i3);

        Vec3N<T> q2 = n1 * T::neg(T::mul(elen, inv_a1));
        Vec3N<T> q3 = n2 * T::neg(T::mul(elen, inv_a2));
        Vec3N<T> q1 = q2 * T::neg(u2) + q3 * T::neg(u3);
        Vec3N<T> q0 = q2 * T::sub(u2, one_v) + q3 * T::sub(u3, one_v);

        F q0_sq = simd::dot<T>(q0, q0);
        F q1_sq = simd::dot<T>(q1, q1);
        F q2_sq = simd::dot<T>(q2, q2);
        F q3_sq = simd::dot<T>(q3, q3);
        F sum_grad = T::fmadd(w0, q0_sq, T::fmadd(w1, q1_sq, T::fmadd(w2, q2_sq, T::mul(w3, q3_sq))));
        active = T::mask_and(active, T::cmp_gt(sum_grad, eps12));
        if (!T::any_true(active)) {
            continue;
        }

        F h_rest = T::load(&batch.rest_h_min[k]);
        F alpha_tilde = T::div(T::mul(comp, inv_dt2), T::mul(h_rest, h_rest));

        F damp_term = zero_v;
        if (use_damp) {
            Vec3N<T> px0 = Vec3N<T>::gather(ppx, ppy, ppz, ip0, i0);
            Vec3N<T> px1 = Vec3N<T>::gather(ppx, ppy, ppz, ip1, i1);
            Vec3N<T> px2 = Vec3N<T>::gather(ppx, ppy, ppz, ip2, i2);
            Vec3N<T> px3 = Vec3N<T>::gather(ppx, ppy, ppz, ip3, i3);
            F dC = T::add(
                T::add(simd::dot<T>(q0, x0 - px0), simd::dot<T>(q1, x1 - px1)),
                T::add(simd::dot<T>(q2, x2 - px2), simd::dot<T>(q3, x3 - px3))
            );
            damp_term = T::mul(bd_v, dC);
        }

        F lam = T::load(&batch.lambda[k]);
        F num = T::sub(T::neg(T::fmadd(alpha_tilde, lam, C)), damp_term);
        F den = T::max(T::fmadd(one_p_bd, sum_grad, alpha_tilde), eps12);
        F dlam = T::div(num, den);

        // Smooth sliver / needle attenuation
        F h_thresh = T::max(T::set1(0.004f), T::mul(T::set1(0.35f), h_rest));
        F h_ratio = T::clamp(T::div(T::sub(h_cur, min_h), T::max(T::sub(h_thresh, min_h), eps5)), zero_v, one_v);
        dlam = T::select(T::cmp_lt(h_cur, h_thresh), T::mul(dlam, T::mul(h_ratio, h_ratio)), dlam);

        F u_ratio = T::clamp(T::mul(T::sub(max_u, u_max), T::set1(0.4f)), zero_v, one_v);
        dlam = T::select(T::cmp_gt(u_max, T::set1(3.5f)), T::mul(dlam, T::mul(u_ratio, u_ratio)), dlam);

        F max_vgrad2 = T::max(
            T::max(T::mul(T::mul(w0, w0), q0_sq), T::mul(T::mul(w1, w1), q1_sq)),
            T::max(T::mul(T::mul(w2, w2), q2_sq), T::mul(T::mul(w3, w3), q3_sq))
        );
        F max_disp = T::min(T::mul(T::set1(0.08f), h_cur), cap_v);
        M clamped_m = T::mask_and(
            active,
            T::mask_and(T::cmp_gt(T::mul(T::mul(dlam, dlam), max_vgrad2), T::mul(max_disp, max_disp)),
                        T::cmp_gt(max_vgrad2, T::set1(1e-16f)))
        );
        if (T::any_true(clamped_m)) {
            F max_dlam = T::mul(max_disp, T::rsqrt_fast(T::max(max_vgrad2, T::set1(1e-16f))));
            dlam = T::select(clamped_m, T::clamp(dlam, T::neg(max_dlam), max_dlam), dlam);
        }

        dlam = T::select(active, dlam, zero_v);
        T::store(&batch.lambda[k], T::add(lam, dlam));

        const bool do_pabs = use_prev_abs && T::any_true(clamped_m);
        F pabs = do_pabs ? T::select(clamped_m, prev_abs_v, zero_v) : zero_v;

        auto scatter_v = [&](const Vec3N<T> &x, const Vec3N<T> &q_grad, F w_i, const int32_t *ip, I iv) {
            int mask = T::movemask(T::mask_and(active, T::cmp_gt(w_i, zero_v)));
            if (!mask) return;
            Vec3N<T> mvec = q_grad * T::mul(w_i, dlam);
            Vec3N<T> nx = x + mvec;
            nx.scatter_masked(px, py, pz, ip, iv, mask);
            if (do_pabs) {
                int pmask = T::movemask(T::mask_and(clamped_m, T::cmp_gt(w_i, zero_v)));
                if (pmask) {
                    Vec3N<T> old_p = Vec3N<T>::gather(ppx, ppy, ppz, ip, iv);
                    Vec3N<T> np = fmadd<T>(mvec, pabs, old_p);
                    np.scatter_masked(ppx, ppy, ppz, ip, iv, pmask);
                }
            }
        };
        scatter_v(x0, q0, w0, ip0, i0);
        scatter_v(x1, q1, w1, ip1, i1);
        scatter_v(x2, q2, w2, ip2, i2);
        scatter_v(x3, q3, w3, ip3, i3);
    }
}

template <typename T>
void solve_cloth_edge_damping_batch_impl(
    ClothParticleSoA &particles,
    const ClothStretchBatch &batch,
    float k_edge_damp
) {
    using F = typename T::FloatN;
    using I = typename T::IntN;
    using M = typename T::MaskN;

    const F kd_v = T::set1(k_edge_damp);
    const F zero_v = T::zero();
    const F eps10 = T::set1(1e-10f);

    float *vx = particles.vel_x.data();
    float *vy = particles.vel_y.data();
    float *vz = particles.vel_z.data();
    const float *px = particles.pos_x.data();
    const float *py = particles.pos_y.data();
    const float *pz = particles.pos_z.data();
    const float *inv_m = particles.inv_mass.data();

    for (int32_t k = 0; k < batch.count; k += T::kWidth) {
        const int32_t *idx_a = &batch.a[k];
        const int32_t *idx_b = &batch.b[k];
        const I ia = T::load_i(idx_a);
        const I ib = T::load_i(idx_b);

        F wa = T::gather(inv_m, idx_a, ia);
        F wb = T::gather(inv_m, idx_b, ib);
        F w_sum = T::add(wa, wb);
        M has_w = T::cmp_gt(w_sum, eps10);
        if (!T::any_true(has_w)) {
            continue;
        }

        Vec3N<T> pa = Vec3N<T>::gather(px, py, pz, idx_a, ia);
        Vec3N<T> pb = Vec3N<T>::gather(px, py, pz, idx_b, ib);
        Vec3N<T> d = pb - pa;
        F d2 = simd::dot<T>(d, d);
        M active = T::mask_and(has_w, T::cmp_gt(d2, eps10));
        if (!T::any_true(active)) {
            continue;
        }

        Vec3N<T> va = Vec3N<T>::gather(vx, vy, vz, idx_a, ia);
        Vec3N<T> vb = Vec3N<T>::gather(vx, vy, vz, idx_b, ib);
        Vec3N<T> dv = vb - va;
        F scale = T::div(T::mul(simd::dot<T>(dv, d), kd_v), T::max(T::mul(d2, w_sum), eps10));
        scale = T::select(active, scale, zero_v);

        int mask_a = T::movemask(T::mask_and(active, T::cmp_gt(wa, zero_v)));
        int mask_b = T::movemask(T::mask_and(active, T::cmp_gt(wb, zero_v)));
        if (mask_a) {
            Vec3N<T> nva = fmadd<T>(d, T::mul(scale, wa), va);
            nva.scatter_masked(vx, vy, vz, idx_a, ia, mask_a);
        }
        if (mask_b) {
            Vec3N<T> nvb = fmadd<T>(d.neg(), T::mul(scale, wb), vb);
            nvb.scatter_masked(vx, vy, vz, idx_b, ib, mask_b);
        }
    }
}

template <typename T>
void deform_cloth_render_mesh_impl(
    const ClothParticleSoA &particles,
    const ClothBindSoA &binds,
    const float *m,
    float *out_local_pos_xyz,
    int32_t out_n
) {
    using F = typename T::FloatN;
    using I = typename T::IntN;
    using M = typename T::MaskN;

    const float *px = particles.pos_x.data();
    const float *py = particles.pos_y.data();
    const float *pz = particles.pos_z.data();
    const float *qx = particles.cur_qx.data();
    const float *qy = particles.cur_qy.data();
    const float *qz = particles.cur_qz.data();
    const float *qw = particles.cur_qw.data();

    const F zero_v = T::zero();
    F m00, m01, m02, m03, m10, m11, m12, m13, m20, m21, m22, m23;
    if (m) {
        m00 = T::set1(m[0]); m01 = T::set1(m[1]); m02 = T::set1(m[2]); m03 = T::set1(m[3]);
        m10 = T::set1(m[4]); m11 = T::set1(m[5]); m12 = T::set1(m[6]); m13 = T::set1(m[7]);
        m20 = T::set1(m[8]); m21 = T::set1(m[9]); m22 = T::set1(m[10]); m23 = T::set1(m[11]);
    }

    alignas(64) float ox[kSimdLaneWidth], oy[kSimdLaneWidth], oz[kSimdLaneWidth];

    for (int32_t i = 0; i < out_n; i += T::kWidth) {
        const int32_t *iv0 = &binds.v0[i];
        const int32_t *iv1 = &binds.v1[i];
        const int32_t *iv2 = &binds.v2[i];
        const I i0 = T::load_i(iv0);
        const I i1 = T::load_i(iv1);
        const I i2 = T::load_i(iv2);

        F u = T::load(&binds.bary_u[i]);
        F v = T::load(&binds.bary_v[i]);
        F w = T::load(&binds.bary_w[i]);

        Vec3N<T> p0 = Vec3N<T>::gather(px, py, pz, iv0, i0);
        Vec3N<T> p1 = Vec3N<T>::gather(px, py, pz, iv1, i1);
        Vec3N<T> p2 = Vec3N<T>::gather(px, py, pz, iv2, i2);
        Vec3N<T> surf_w{
            T::fmadd(u, p0.x, T::fmadd(v, p1.x, T::mul(w, p2.x))),
            T::fmadd(u, p0.y, T::fmadd(v, p1.y, T::mul(w, p2.y))),
            T::fmadd(u, p0.z, T::fmadd(v, p1.z, T::mul(w, p2.z))),
        };

        QuatN<T> q0 = QuatN<T>::gather(qx, qy, qz, qw, iv0, i0);
        QuatN<T> q1 = QuatN<T>::gather(qx, qy, qz, qw, iv1, i1);
        QuatN<T> q2 = QuatN<T>::gather(qx, qy, qz, qw, iv2, i2);

        M flip1 = T::cmp_lt(simd::quat_dot<T>(q0, q1), zero_v);
        M flip2 = T::cmp_lt(simd::quat_dot<T>(q0, q2), zero_v);
        q1 = {
            T::select(flip1, T::neg(q1.x), q1.x),
            T::select(flip1, T::neg(q1.y), q1.y),
            T::select(flip1, T::neg(q1.z), q1.z),
            T::select(flip1, T::neg(q1.w), q1.w),
        };
        q2 = {
            T::select(flip2, T::neg(q2.x), q2.x),
            T::select(flip2, T::neg(q2.y), q2.y),
            T::select(flip2, T::neg(q2.z), q2.z),
            T::select(flip2, T::neg(q2.w), q2.w),
        };

        QuatN<T> qb = simd::quat_normalize<T>({
            T::fmadd(u, q0.x, T::fmadd(v, q1.x, T::mul(w, q2.x))),
            T::fmadd(u, q0.y, T::fmadd(v, q1.y, T::mul(w, q2.y))),
            T::fmadd(u, q0.z, T::fmadd(v, q1.z, T::mul(w, q2.z))),
            T::fmadd(u, q0.w, T::fmadd(v, q1.w, T::mul(w, q2.w))),
        });

        Vec3N<T> off = Vec3N<T>::load(&binds.off_x[i], &binds.off_y[i], &binds.off_z[i]);
        Vec3N<T> pw = surf_w + simd::quat_rotate<T>(qb, off);

        Vec3N<T> out_p = pw;
        if (m) {
            out_p = {
                T::fmadd(m00, pw.x, T::fmadd(m01, pw.y, T::fmadd(m02, pw.z, m03))),
                T::fmadd(m10, pw.x, T::fmadd(m11, pw.y, T::fmadd(m12, pw.z, m13))),
                T::fmadd(m20, pw.x, T::fmadd(m21, pw.y, T::fmadd(m22, pw.z, m23))),
            };
        }

        out_p.store(ox, oy, oz);
        const int32_t rem = std::min<int32_t>(T::kWidth, out_n - i);
        float *dst = out_local_pos_xyz + static_cast<size_t>(i) * 3u;
        for (int32_t lane = 0; lane < rem; ++lane) {
            dst[lane * 3 + 0] = ox[lane];
            dst[lane * 3 + 1] = oy[lane];
            dst[lane * 3 + 2] = oz[lane];
        }
    }
}

template <typename T>
KernelDispatch make_kernel_dispatch(SimdBackend backend) {
    KernelDispatch d;
    d.backend = backend;
    d.integrate_bodies = &integrate_bodies_impl<T>;
    d.solve_positional_batch = &solve_positional_batch_impl<T>;
    d.solve_angular_limit_batch = &solve_angular_limit_batch_impl<T>;
    d.solve_pose_drive_batch = &solve_pose_drive_batch_impl<T>;
    d.solve_distance_batch = &solve_distance_batch_impl<T>;
    d.detect_analytical_contacts = &detect_analytical_contacts_impl<T>;
    d.derive_velocities = &derive_velocities_impl<T>;
    d.solve_joint_damping_batch = &solve_joint_damping_batch_impl<T>;
    d.prepare_self_collision_cache = &prepare_self_collision_cache_impl<T>;
    d.detect_self_narrowphase = &detect_self_narrowphase_impl<T>;
    d.compute_pre_rel_vn = &compute_pre_rel_vn_impl<T>;
    d.solve_contacts_position = &solve_contacts_position_impl<T>;
    d.solve_contacts_velocity = &solve_contacts_velocity_impl<T>;
    d.solve_cloth_stretch_batch = &solve_cloth_stretch_batch_impl<T>;
    d.solve_cloth_bend_batch = &solve_cloth_bend_batch_impl<T>;
    d.solve_cloth_edge_damping_batch = &solve_cloth_edge_damping_batch_impl<T>;
    d.deform_cloth_render_mesh = &deform_cloth_render_mesh_impl<T>;
    return d;
}

} // namespace detail
} // namespace xpbd
