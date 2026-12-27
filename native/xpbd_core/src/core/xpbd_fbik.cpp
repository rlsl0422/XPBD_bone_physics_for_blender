#include "xpbd_solver.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace xpbd {

namespace {

inline Quat integrate_quat_fbik(const Quat &q, const Vec3 &dtheta) {
    const Quat wq{dtheta.x, dtheta.y, dtheta.z, 0.0f};
    const Quat dq = quat_mul(wq, q);
    return quat_normalize({
        q.x + 0.5f * dq.x,
        q.y + 0.5f * dq.y,
        q.z + 0.5f * dq.z,
        q.w + 0.5f * dq.w,
    });
}

struct Pt2D {
    float x = 0.0f;
    float y = 0.0f;
};

inline float cross2d(const Pt2D &o, const Pt2D &a, const Pt2D &b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

inline Pt2D closest_pt_seg_2d(const Pt2D &p, const Pt2D &a, const Pt2D &b) {
    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    const float len2 = dx * dx + dy * dy;
    if (len2 <= 1e-12f) {
        return a;
    }
    const float t = std::min(1.0f, std::max(0.0f, ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2));
    return {a.x + dx * t, a.y + dy * t};
}

// Stack-friendly convex hull returning hull vertex count into out_hull (capacity >= 2 * n)
size_t convex_hull_2d_inplace(Pt2D *pts, size_t n, Pt2D *unique_pts, Pt2D *out_hull) {
    if (n <= 1) {
        if (n == 1) out_hull[0] = pts[0];
        return n;
    }
    std::sort(pts, pts + n, [](const Pt2D &a, const Pt2D &b) {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    size_t u_cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        if (u_cnt == 0) {
            unique_pts[u_cnt++] = pts[i];
        } else {
            const float dx = pts[i].x - unique_pts[u_cnt - 1].x;
            const float dy = pts[i].y - unique_pts[u_cnt - 1].y;
            if (dx * dx + dy * dy > 1e-10f) {
                unique_pts[u_cnt++] = pts[i];
            }
        }
    }
    if (u_cnt <= 2) {
        for (size_t i = 0; i < u_cnt; ++i) out_hull[i] = unique_pts[i];
        return u_cnt;
    }
    size_t k = 0;
    for (size_t i = 0; i < u_cnt; ++i) {
        while (k >= 2 && cross2d(out_hull[k - 2], out_hull[k - 1], unique_pts[i]) <= 0.0f) {
            --k;
        }
        out_hull[k++] = unique_pts[i];
    }
    for (size_t i = u_cnt - 1, t = k + 1; i > 0; --i) {
        const Pt2D &p = unique_pts[i - 1];
        while (k >= t && cross2d(out_hull[k - 2], out_hull[k - 1], p) <= 0.0f) {
            --k;
        }
        out_hull[k++] = p;
    }
    return (k > 1) ? (k - 1) : k;
}

} // namespace

void compute_support_polygon_xy(
    const RigidBodySoA &bodies,
    const std::vector<EffectorDesc> &effectors,
    const Vec3 &com_pos,
    Vec3 &out_support_center,
    Vec3 &out_clamped_com,
    float &out_balance_margin,
    int32_t &out_fulcrum_count
) {
    // Fast zero-alloc stack storage for common humanoid rigs (<= 16 fulcrums / 64 support points)
    constexpr size_t kStackPts = 64;
    Pt2D stack_pts[kStackPts];
    Pt2D stack_uniq[kStackPts];
    Pt2D stack_hull[kStackPts * 2];
    std::vector<Pt2D> heap_pts;
    std::vector<Pt2D> heap_uniq;
    std::vector<Pt2D> heap_hull;
    size_t pt_count = 0;
    bool using_heap = false;

    auto push_pt = [&](Pt2D pt) {
        if (!using_heap) {
            if (pt_count < kStackPts) {
                stack_pts[pt_count++] = pt;
                return;
            }
            using_heap = true;
            heap_pts.assign(stack_pts, stack_pts + pt_count);
        }
        heap_pts.push_back(pt);
        pt_count = heap_pts.size();
    };

    Vec3 sum_p{0.0f, 0.0f, 0.0f};
    int32_t f_count = 0;

    for (const EffectorDesc &e : effectors) {
        if (e.mode != EFF_FULCRUM || e.body_idx < 0 || e.body_idx >= bodies.active_count) {
            continue;
        }
        const int32_t bi = e.body_idx;
        const Vec3 bp{bodies.pos_x[bi], bodies.pos_y[bi], bodies.pos_z[bi]};
        const Quat bq{bodies.quat_x[bi], bodies.quat_y[bi], bodies.quat_z[bi], bodies.quat_w[bi]};
        const Vec3 wp = bp + quat_rotate(bq, e.local_anchor);
        sum_p += wp;
        ++f_count;

        const float pad = std::max(0.03f, bodies.shape_radius[bi]);
        if (bodies.shape_type[bi] == static_cast<int32_t>(BodyShapeType::SHAPE_CAPSULE)) {
            const Vec3 ax = quat_rotate(bq, {bodies.shape_axis_x[bi], bodies.shape_axis_y[bi], bodies.shape_axis_z[bi]});
            const float hl = bodies.shape_half_length[bi];
            const Vec3 p0 = bp - ax * hl;
            const Vec3 p1 = bp + ax * hl;
            push_pt({p0.x, p0.y});
            push_pt({p1.x, p1.y});
        } else {
            push_pt({wp.x, wp.y});
        }
        if (bodies.shape_type[bi] == static_cast<int32_t>(BodyShapeType::SHAPE_SPHERE)) {
            push_pt({wp.x - pad * 0.5f, wp.y});
            push_pt({wp.x + pad * 0.5f, wp.y});
        }
    }

    out_fulcrum_count = f_count;
    if (f_count == 0 || pt_count == 0) {
        out_support_center = com_pos;
        out_clamped_com = com_pos;
        out_balance_margin = 0.0f;
        return;
    }

    out_support_center = sum_p / static_cast<float>(f_count);

    Pt2D *pts_ptr = stack_pts;
    Pt2D *uniq_ptr = stack_uniq;
    Pt2D *hull_ptr = stack_hull;
    if (using_heap) {
        heap_uniq.resize(pt_count);
        heap_hull.resize(pt_count * 2u);
        pts_ptr = heap_pts.data();
        uniq_ptr = heap_uniq.data();
        hull_ptr = heap_hull.data();
    }
    const size_t hull_n = convex_hull_2d_inplace(pts_ptr, pt_count, uniq_ptr, hull_ptr);
    const Pt2D q{com_pos.x, com_pos.y};

    if (hull_n == 1) {
        const float dx = hull_ptr[0].x - q.x;
        const float dy = hull_ptr[0].y - q.y;
        const float dist = std::sqrt(dx * dx + dy * dy);
        out_clamped_com = {hull_ptr[0].x, hull_ptr[0].y, com_pos.z};
        out_balance_margin = -dist;
        return;
    }
    if (hull_n == 2) {
        const Pt2D cp = closest_pt_seg_2d(q, hull_ptr[0], hull_ptr[1]);
        const float dx = cp.x - q.x;
        const float dy = cp.y - q.y;
        const float dist = std::sqrt(dx * dx + dy * dy);
        out_clamped_com = {cp.x, cp.y, com_pos.z};
        out_balance_margin = -dist;
        return;
    }

    bool inside = true;
    float min_edge_dist = 1e9f;
    float best_out_dist2 = 1e9f;
    Pt2D best_out_pt = q;

    for (size_t i = 0; i < hull_n; ++i) {
        const Pt2D &a = hull_ptr[i];
        const Pt2D &b = hull_ptr[(i + 1) % hull_n];
        const float ex = b.x - a.x;
        const float ey = b.y - a.y;
        const float elen = std::sqrt(ex * ex + ey * ey);
        const float cr = ex * (q.y - a.y) - ey * (q.x - a.x);
        if (elen > 1e-6f) {
            const float signed_d = cr / elen;
            if (signed_d < 0.0f) {
                inside = false;
            }
            if (signed_d < min_edge_dist) {
                min_edge_dist = signed_d;
            }
        }
        const Pt2D cp = closest_pt_seg_2d(q, a, b);
        const float dx = cp.x - q.x;
        const float dy = cp.y - q.y;
        const float d2 = dx * dx + dy * dy;
        if (d2 < best_out_dist2) {
            best_out_dist2 = d2;
            best_out_pt = cp;
        }
    }

    if (inside) {
        out_clamped_com = com_pos;
        out_balance_margin = std::max(0.0f, min_edge_dist);
    } else {
        out_clamped_com = {best_out_pt.x, best_out_pt.y, com_pos.z};
        out_balance_margin = -std::sqrt(best_out_dist2);
    }
}

void XPBDSolver::set_body_mobility(int32_t body_idx, float weight) {
    if (body_idx >= 0 && body_idx < bodies_.active_count) {
        bodies_.mobility_weight[body_idx] = std::max(0.0f, weight);
    }
}

void XPBDSolver::set_body_ik_mass_scale(int32_t body_idx, float mass_scale) {
    if (body_idx >= 0 && body_idx < bodies_.active_count) {
        const float ms = std::min(50.0f, std::max(0.05f, mass_scale));
        bodies_.ik_inv_mass_scale[body_idx] = 1.0f / ms;
    }
}

void XPBDSolver::clear_limb_chains() {
    limb_chains_.clear();
}

int32_t XPBDSolver::add_limb_chain(const LimbChainDesc &desc) {
    if (desc.parent_body < 0 || desc.upper_body < 0 || desc.mid_body < 0 || desc.end_body < 0) {
        return -1;
    }
    const int32_t idx = static_cast<int32_t>(limb_chains_.size());
    limb_chains_.push_back(desc);
    return idx;
}

void XPBDSolver::set_limb_pole_target(int32_t limb_idx, const Vec3 &world_pos, bool active) {
    if (limb_idx < 0 || limb_idx >= static_cast<int32_t>(limb_chains_.size())) {
        return;
    }
    limb_chains_[static_cast<size_t>(limb_idx)].has_pole_target = active ? 1 : 0;
    limb_chains_[static_cast<size_t>(limb_idx)].pole_target_world = world_pos;
}

void XPBDSolver::solve_limb_chains_analytical_guide() {
    if (limb_chains_.empty() || effectors_.empty()) {
        return;
    }
    const int32_t n = bodies_.active_count;
    for (const LimbChainDesc &lc : limb_chains_) {
        if (lc.parent_body < 0 || lc.parent_body >= n ||
            lc.upper_body < 0 || lc.upper_body >= n ||
            lc.mid_body < 0 || lc.mid_body >= n ||
            lc.end_body < 0 || lc.end_body >= n) {
            continue;
        }
        if (bodies_.inv_mass[lc.upper_body] <= 0.0f || bodies_.inv_mass[lc.mid_body] <= 0.0f) {
            continue;
        }

        // Find active positional effector on end_body
        const EffectorDesc *eff = nullptr;
        for (const EffectorDesc &e : effectors_) {
            if (e.body_idx == lc.end_body && e.mode != EFF_FREE && e.pos_compliance < 1.0f) {
                eff = &e;
                break;
            }
        }
        if (!eff) {
            continue;
        }

        const Vec3 p_par{bodies_.pos_x[lc.parent_body], bodies_.pos_y[lc.parent_body], bodies_.pos_z[lc.parent_body]};
        const Quat q_par{bodies_.quat_x[lc.parent_body], bodies_.quat_y[lc.parent_body], bodies_.quat_z[lc.parent_body], bodies_.quat_w[lc.parent_body]};
        const Vec3 p_root = p_par + quat_rotate(q_par, lc.upper_joint_local);

        const Vec3 p_end_body{bodies_.pos_x[lc.end_body], bodies_.pos_y[lc.end_body], bodies_.pos_z[lc.end_body]};
        const Quat q_end{bodies_.quat_x[lc.end_body], bodies_.quat_y[lc.end_body], bodies_.quat_z[lc.end_body], bodies_.quat_w[lc.end_body]};
        const Vec3 p_end_cur = p_end_body + quat_rotate(q_end, lc.end_head_local);
        // Convert effector world target (which sits at eff->local_anchor) back to joint pivot (lc.end_head_local)
        const Vec3 p_tgt = eff->target_pos + quat_rotate(q_end, lc.end_head_local - eff->local_anchor);

        const float l1 = std::max(0.02f, lc.upper_len);
        const float l2 = std::max(0.02f, lc.mid_len);
        const float total_l = l1 + l2;
        const Vec3 chord = p_tgt - p_root;
        const float d = length(chord);
        if (d < 1e-4f) {
            continue;
        }

        // Smooth C1 activation: inactive for 0..5mm micro-nudges (preserves exact zero-delta invariance),
        // fully active once limb target moves >= 40mm inside reach OR when a pole target is explicitly set.
        float guide_w = 0.0f;
        if (lc.has_pole_target) {
            guide_w = 1.0f;
        } else {
            const float tgt_disp = length(p_tgt - p_end_cur);
            if (tgt_disp > 0.005f) {
                const float t = std::min(1.0f, std::max(0.0f, (tgt_disp - 0.005f) / 0.035f));
                guide_w = t * t * (3.0f - 2.0f * t);
            }
        }
        if (guide_w <= 1e-4f) {
            continue;
        }

        const Vec3 u_chord = chord / d;
        const float d_min = std::abs(l1 - l2) + 0.02f;
        const float min_bend = std::max(0.04f, lc.min_bend_rad);
        const float max_bend = std::min(2.70f, std::max(min_bend + 0.2f, lc.max_bend_rad));
        const float d_max = total_l * std::cos(0.5f * min_bend);
        const float d_bend_min = std::sqrt(std::max(1e-6f, l1 * l1 + l2 * l2 + 2.0f * l1 * l2 * std::cos(max_bend)));
        const float d_eff = std::min(d_max, std::max(std::max(d_min, d_bend_min), d));

        const float cos_a = std::min(1.0f, std::max(-1.0f, (l1 * l1 + d_eff * d_eff - l2 * l2) / (2.0f * l1 * d_eff)));
        const float sin_a = std::sqrt(std::max(0.0f, 1.0f - cos_a * cos_a));

        // Build orthogonal anatomical fallback pole direction
        Vec3 def_pole_w = quat_rotate(q_par, lc.default_pole_local);
        Vec3 def_pole_p = def_pole_w - u_chord * dot(def_pole_w, u_chord);
        if (length_sq(def_pole_p) < 1e-5f) {
            Vec3 fb = (std::abs(u_chord.y) < 0.85f) ? Vec3{0.0f, -1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
            def_pole_p = fb - u_chord * dot(fb, u_chord);
        }
        const Vec3 def_pole = normalize_safe(def_pole_p, Vec3{0.0f, -1.0f, 0.0f});

        const Vec3 p_mid_body{bodies_.pos_x[lc.mid_body], bodies_.pos_y[lc.mid_body], bodies_.pos_z[lc.mid_body]};
        const Quat q_mid{bodies_.quat_x[lc.mid_body], bodies_.quat_y[lc.mid_body], bodies_.quat_z[lc.mid_body], bodies_.quat_w[lc.mid_body]};
        const Vec3 p_mid_cur = p_mid_body + quat_rotate(q_mid, lc.mid_head_local);

        Vec3 pole_dir = def_pole;
        if (lc.has_pole_target) {
            Vec3 raw_p = lc.pole_target_world - p_root;
            raw_p = raw_p - u_chord * dot(raw_p, u_chord);
            if (length_sq(raw_p) > 1e-5f) {
                pole_dir = normalize_safe(raw_p, def_pole);
            }
        } else {
            Vec3 cur_bend = (p_mid_cur - p_root) - u_chord * dot(p_mid_cur - p_root, u_chord);
            if (length(cur_bend) > 0.04f * total_l) {
                const Vec3 cur_n = normalize_safe(cur_bend, def_pole);
                if (lc.is_leg != 0) {
                    pole_dir = (dot(cur_n, def_pole) > 0.15f)
                                   ? normalize_safe(cur_n * 0.55f + def_pole * 0.45f, def_pole)
                                   : def_pole;
                } else {
                    pole_dir = (dot(cur_n, def_pole) > -0.35f)
                                   ? normalize_safe(cur_n * 0.65f + def_pole * 0.35f, def_pole)
                                   : def_pole;
                }
            }
            pole_dir = normalize_safe(pole_dir - u_chord * dot(pole_dir, u_chord), def_pole);
        }

        const Vec3 p_mid_tgt = p_root + u_chord * (l1 * cos_a) + pole_dir * (l1 * sin_a);
        const Vec3 p_end_tgt = p_root + u_chord * d_eff;

        const Quat q_up{bodies_.quat_x[lc.upper_body], bodies_.quat_y[lc.upper_body], bodies_.quat_z[lc.upper_body], bodies_.quat_w[lc.upper_body]};
        const Vec3 upper_axis_loc = normalize_safe(-lc.upper_head_local, Vec3{0.0f, 1.0f, 0.0f});
        const Vec3 mid_axis_loc = normalize_safe(-lc.mid_head_local, Vec3{0.0f, 1.0f, 0.0f});
        const Vec3 cur_u_dir = quat_rotate(q_up, upper_axis_loc);
        const Vec3 cur_m_dir = quat_rotate(q_mid, mid_axis_loc);
        const Vec3 des_u_dir = normalize_safe(p_mid_tgt - p_root, cur_u_dir);
        const Vec3 des_m_dir = normalize_safe(p_end_tgt - p_mid_tgt, cur_m_dir);

        // Compute desired bend direction in des_u_dir's orthogonal plane
        const Vec3 des_bend_p = des_m_dir - des_u_dir * dot(des_m_dir, des_u_dir);
        const Vec3 des_bend = (length_sq(des_bend_p) > 1e-5f) ? normalize_safe(des_bend_p, pole_dir) : pole_dir;

        // Compute current bend direction from (cur_u_dir, cur_m_dir) with rest-pole fallback for straight limbs
        const Vec3 cur_bend_p = cur_m_dir - cur_u_dir * dot(cur_m_dir, cur_u_dir);
        const Vec3 cur_bend = (length_sq(cur_bend_p) > 2.5e-3f)
                                  ? normalize_safe(cur_bend_p, def_pole)
                                  : normalize_safe(def_pole - cur_u_dir * dot(def_pole, cur_u_dir), def_pole);

        const Quat dq_u = quat_from_to(cur_u_dir, des_u_dir);
        Quat dq_tw{0.0f, 0.0f, 0.0f, 1.0f};
        if (lc.has_pole_target != 0) {
            // Align upper_body's hinge plane with des_bend via axial twist around des_u_dir only
            // during explicit POLE drags so warm-started closed COM loops cannot accumulate twist.
            Vec3 carried_b = quat_rotate(dq_u, cur_bend);
            carried_b = carried_b - des_u_dir * dot(carried_b, des_u_dir);
            if (length_sq(carried_b) > 1e-5f) {
                dq_tw = quat_from_to(normalize_safe(carried_b, des_bend), des_bend);
            }
        }
        const Quat q_u_goal = quat_normalize(quat_mul(dq_tw, quat_mul(dq_u, q_up)));
        const Quat q_u_new = quat_slerp(q_up, q_u_goal, guide_w);
        const Vec3 p_u_new = p_root - quat_rotate(q_u_new, lc.upper_head_local);
        bodies_.pos_x[lc.upper_body] = p_u_new.x;
        bodies_.pos_y[lc.upper_body] = p_u_new.y;
        bodies_.pos_z[lc.upper_body] = p_u_new.z;
        bodies_.quat_x[lc.upper_body] = q_u_new.x;
        bodies_.quat_y[lc.upper_body] = q_u_new.y;
        bodies_.quat_z[lc.upper_body] = q_u_new.z;
        bodies_.quat_w[lc.upper_body] = q_u_new.w;

        const Vec3 p_mid_act = p_u_new + quat_rotate(q_u_new, lc.upper_head_local) + quat_rotate(q_u_new, upper_axis_loc) * l1;
        Quat q_m_new;
        if (lc.has_pole_target != 0) {
            const Quat q_u_delta = quat_normalize(quat_mul(q_u_new, quat_conj(q_up)));
            const Quat q_m_car = quat_normalize(quat_mul(q_u_delta, q_mid));
            const Vec3 car_m_dir = quat_rotate(q_m_car, mid_axis_loc);
            const Vec3 des_m_act = normalize_safe(p_end_tgt - p_mid_act, car_m_dir);
            const Quat dq_m = quat_from_to(car_m_dir, des_m_act);
            q_m_new = quat_slerp(q_mid, quat_normalize(quat_mul(dq_m, q_m_car)), guide_w);
        } else {
            const Vec3 des_m_act = normalize_safe(p_end_tgt - p_mid_act, cur_m_dir);
            const Quat dq_m = quat_from_to(cur_m_dir, des_m_act);
            q_m_new = quat_slerp(q_mid, quat_normalize(quat_mul(dq_m, q_mid)), guide_w);
        }
        const Vec3 p_m_new = p_mid_act - quat_rotate(q_m_new, lc.mid_head_local);
        bodies_.pos_x[lc.mid_body] = p_m_new.x;
        bodies_.pos_y[lc.mid_body] = p_m_new.y;
        bodies_.pos_z[lc.mid_body] = p_m_new.z;
        bodies_.quat_x[lc.mid_body] = q_m_new.x;
        bodies_.quat_y[lc.mid_body] = q_m_new.y;
        bodies_.quat_z[lc.mid_body] = q_m_new.z;
        bodies_.quat_w[lc.mid_body] = q_m_new.w;

        if (bodies_.inv_mass[lc.end_body] > 0.0f) {
            const Vec3 p_e_new = lerp(p_end_body, p_end_tgt - quat_rotate(q_end, lc.end_head_local), guide_w);
            bodies_.pos_x[lc.end_body] = p_e_new.x;
            bodies_.pos_y[lc.end_body] = p_e_new.y;
            bodies_.pos_z[lc.end_body] = p_e_new.z;
        }
    }
}

void XPBDSolver::set_effectors(const std::vector<EffectorDesc> &effectors) {
    set_effectors_raw(effectors.data(), static_cast<int32_t>(effectors.size()));
}

void XPBDSolver::set_effectors_raw(const EffectorDesc *effectors, int32_t count) {
    effectors_.clear();
    if (!effectors || count <= 0) {
        return;
    }
    effectors_.reserve(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const EffectorDesc &in = effectors[i];
        if (in.mode == EFF_FREE || in.body_idx < 0 || in.body_idx >= bodies_.active_count) {
            continue;
        }
        if (bodies_.body_mode[in.body_idx] == static_cast<int32_t>(BodyMode::KINEMATIC) ||
            bodies_.inv_mass[in.body_idx] <= 0.0f) {
            continue;
        }
        EffectorDesc e = in;
        e.target_quat = quat_normalize(in.target_quat);
        e.pos_compliance = std::max(0.0f, in.pos_compliance);
        e.pole_compliance = std::max(0.0f, in.pole_compliance);
        e.lambda_pos = 0.0f;
        e.lambda_rot = 0.0f;
        e.lambda_pole = 0.0f;
        effectors_.push_back(e);
    }
}

void XPBDSolver::clear_effectors() {
    effectors_.clear();
}

void XPBDSolver::set_com_target(const ComTargetDesc &com_target) {
    com_target_ = com_target;
    com_target_.compliance = std::max(0.0f, com_target.compliance);
}

void XPBDSolver::clear_com_target() {
    com_target_ = ComTargetDesc{};
}

void XPBDSolver::solve_effectors_position(float dt_s) {
    if (effectors_.empty() || dt_s <= 1e-7f) {
        return;
    }
    const float inv_dt2 = 1.0f / (dt_s * dt_s);
    for (EffectorDesc &e : effectors_) {
        if (e.mode == EFF_FREE || e.body_idx < 0 || e.body_idx >= bodies_.active_count) {
            continue;
        }
        const int32_t a = e.body_idx;
        if (bodies_.body_mode[a] == static_cast<int32_t>(BodyMode::KINEMATIC) || bodies_.inv_mass[a] <= 0.0f) {
            continue;
        }

        const float inv_m = bodies_.inv_mass[a];
        const float iix = bodies_.inv_ix[a];
        const float iiy = bodies_.inv_iy[a];
        const float iiz = bodies_.inv_iz[a];

        // 1. Positional effector constraint (single-pass lv/ld inertia reuse)
        {
            const Vec3 xa{bodies_.pos_x[a], bodies_.pos_y[a], bodies_.pos_z[a]};
            const Quat qa{bodies_.quat_x[a], bodies_.quat_y[a], bodies_.quat_z[a], bodies_.quat_w[a]};
            const Vec3 ra = quat_rotate(qa, e.local_anchor);
            const Vec3 diff = (xa + ra) - e.target_pos;
            const float c2 = length_sq(diff);
            if (c2 > 1e-12f) {
                const float c = std::sqrt(c2);
                const Vec3 n = diff / c;
                const Vec3 lv = quat_inv_rotate(qa, cross(ra, n));
                const Vec3 ld{lv.x * iix, lv.y * iiy, lv.z * iiz};
                const float w = inv_m + dot(lv, ld);
                if (w > 1e-12f) {
                    const float alpha_tilde = e.pos_compliance * inv_dt2;
                    const float dlam = (-c - alpha_tilde * e.lambda_pos) / (w + alpha_tilde);
                    e.lambda_pos += dlam;
                    bodies_.pos_x[a] += n.x * (dlam * inv_m);
                    bodies_.pos_y[a] += n.y * (dlam * inv_m);
                    bodies_.pos_z[a] += n.z * (dlam * inv_m);
                    const Vec3 dtheta = quat_rotate(qa, ld * dlam);
                    const Quat nq = integrate_quat_fbik(qa, dtheta);
                    bodies_.quat_x[a] = nq.x;
                    bodies_.quat_y[a] = nq.y;
                    bodies_.quat_z[a] = nq.z;
                    bodies_.quat_w[a] = nq.w;
                }
            }
        }

        // 2. Orientation constraint (EFF_PIN_FULL, or EFF_FULCRUM with rot_compliance >= 0)
        if ((e.mode == EFF_PIN_FULL || e.mode == EFF_FULCRUM) && e.rot_compliance >= 0.0f) {
            const Quat qa{bodies_.quat_x[a], bodies_.quat_y[a], bodies_.quat_z[a], bodies_.quat_w[a]};
            Quat dq = quat_mul(e.target_quat, quat_conj(qa));
            if (dq.w < 0.0f) {
                dq = {-dq.x, -dq.y, -dq.z, -dq.w};
            }
            const Vec3 qv{dq.x, dq.y, dq.z};
            const float vlen2 = length_sq(qv);
            if (vlen2 > 1e-12f) {
                const float vlen = std::sqrt(vlen2);
                const float theta = 2.0f * std::atan2(vlen, std::max(0.0f, dq.w));
                if (theta > 1e-5f) {
                    const Vec3 u = qv / vlen;
                    const Vec3 lv = quat_inv_rotate(qa, u);
                    const Vec3 ld{lv.x * iix, lv.y * iiy, lv.z * iiz};
                    const float w = dot(lv, ld);
                    if (w > 1e-12f) {
                        const float alpha_tilde = e.rot_compliance * inv_dt2;
                        const float dlam = (theta - alpha_tilde * e.lambda_rot) / (w + alpha_tilde);
                        e.lambda_rot += dlam;
                        const Vec3 dtheta = quat_rotate(qa, ld * dlam);
                        const Quat nq = integrate_quat_fbik(qa, dtheta);
                        bodies_.quat_x[a] = nq.x;
                        bodies_.quat_y[a] = nq.y;
                        bodies_.quat_z[a] = nq.z;
                        bodies_.quat_w[a] = nq.w;
                    }
                }
            }
        }

        // 3. Optional pole vector orientation hint (single-pass lv/ld inertia reuse)
        if (e.enable_pole) {
            const Vec3 xa{bodies_.pos_x[a], bodies_.pos_y[a], bodies_.pos_z[a]};
            const Quat qa{bodies_.quat_x[a], bodies_.quat_y[a], bodies_.quat_z[a], bodies_.quat_w[a]};
            const Vec3 cur_pole = normalize_safe(quat_rotate(qa, e.pole_local_axis), {0.0f, 0.0f, 1.0f});
            const Vec3 tgt_pole = normalize_safe(e.pole_target - xa, cur_pole);
            const Vec3 ax = cross(cur_pole, tgt_pole);
            const float sin_a = length(ax);
            if (sin_a > 1e-5f) {
                const float cos_a = std::min(1.0f, std::max(-1.0f, dot(cur_pole, tgt_pole)));
                const float theta = std::atan2(sin_a, cos_a);
                const Vec3 u = ax / sin_a;
                const Vec3 lv = quat_inv_rotate(qa, u);
                const Vec3 ld{lv.x * iix, lv.y * iiy, lv.z * iiz};
                const float w = dot(lv, ld);
                if (w > 1e-12f) {
                    const float alpha_tilde = e.pole_compliance * inv_dt2;
                    const float dlam = (theta - alpha_tilde * e.lambda_pole) / (w + alpha_tilde);
                    e.lambda_pole += dlam;
                    const Vec3 dtheta = quat_rotate(qa, ld * dlam);
                    const Quat nq = integrate_quat_fbik(qa, dtheta);
                    bodies_.quat_x[a] = nq.x;
                    bodies_.quat_y[a] = nq.y;
                    bodies_.quat_z[a] = nq.z;
                    bodies_.quat_w[a] = nq.w;
                }
            }
        }
    }
}

void XPBDSolver::solve_com_balance_position(
    float dt_s,
    bool enable_auto_balance,
    float balance_compliance,
    const float *phys_inv_mass
) {
    if (bodies_.active_count <= 0 || dt_s <= 1e-7f) {
        return;
    }

    auto get_im = [&](int32_t i) -> float {
        return phys_inv_mass ? phys_inv_mass[i] : bodies_.inv_mass[i];
    };

    float total_mass = 0.0f;
    Vec3 com{0.0f, 0.0f, 0.0f};
    for (int32_t i = 0; i < bodies_.active_count; ++i) {
        const float im = get_im(i);
        if (bodies_.body_mode[i] == static_cast<int32_t>(BodyMode::KINEMATIC) || im <= 0.0f) {
            continue;
        }
        const float m = 1.0f / im;
        total_mass += m;
        com.x += m * bodies_.pos_x[i];
        com.y += m * bodies_.pos_y[i];
        com.z += m * bodies_.pos_z[i];
    }
    if (total_mass <= 1e-6f) {
        return;
    }
    com = com / total_mass;

    bool has_target = false;
    Vec3 target = com;
    float eff_compliance = balance_compliance;

    if (com_target_.active) {
        target = com_target_.target_pos;
        if (com_target_.xy_only) {
            target.z = com.z;
        }
        eff_compliance = com_target_.compliance;
        has_target = true;
    } else if (enable_auto_balance) {
        Vec3 sup_center, clamped_com;
        float margin = 0.0f;
        int32_t f_count = 0;
        compute_support_polygon_xy(bodies_, effectors_, com, sup_center, clamped_com, margin, f_count);
        if (f_count > 0 && margin < 0.0f) {
            target = clamped_com;
            has_target = true;
        }
    }

    if (!has_target) {
        return;
    }

    const Vec3 delta_c = target - com;
    if (length_sq(delta_c) <= 1e-10f) {
        return;
    }

    // Reuse scratch buffer to avoid per-iteration heap allocations
    com_pin_scale_scratch_.assign(static_cast<size_t>(bodies_.active_count), 1.0f);
    for (const EffectorDesc &e : effectors_) {
        if (e.body_idx >= 0 && e.body_idx < bodies_.active_count) {
            if (e.mode == EFF_FULCRUM || e.mode == EFF_PIN_FULL || e.mode == EFF_PIN_POS) {
                com_pin_scale_scratch_[static_cast<size_t>(e.body_idx)] = 0.02f;
            }
        }
    }

    float weighted_mass = 0.0f;
    for (int32_t i = 0; i < bodies_.active_count; ++i) {
        const float im = get_im(i);
        if (bodies_.body_mode[i] == static_cast<int32_t>(BodyMode::KINEMATIC) || im <= 0.0f) {
            continue;
        }
        const float m = 1.0f / im;
        const float w = std::max(0.0f, bodies_.mobility_weight[i]) * com_pin_scale_scratch_[static_cast<size_t>(i)];
        weighted_mass += m * w;
    }
    if (weighted_mass <= 1e-6f) {
        return;
    }

    const float alpha_tilde = std::max(0.0f, eff_compliance) / (dt_s * dt_s);
    const float relax = 1.0f / (1.0f + alpha_tilde);
    const float norm_scale = std::min(3.5f, (total_mass / weighted_mass)) * relax;

    for (int32_t i = 0; i < bodies_.active_count; ++i) {
        if (bodies_.body_mode[i] == static_cast<int32_t>(BodyMode::KINEMATIC) || bodies_.inv_mass[i] <= 0.0f) {
            continue;
        }
        const float w = std::max(0.0f, bodies_.mobility_weight[i]) * com_pin_scale_scratch_[static_cast<size_t>(i)];
        if (w <= 1e-6f) {
            continue;
        }
        const float s = w * norm_scale;
        bodies_.pos_x[i] += delta_c.x * s;
        bodies_.pos_y[i] += delta_c.y * s;
        bodies_.pos_z[i] += delta_c.z * s;
    }
}

void XPBDSolver::solve_floor_projection(float floor_z) {
    for (int32_t i = 0; i < bodies_.active_count; ++i) {
        if (bodies_.body_mode[i] == static_cast<int32_t>(BodyMode::KINEMATIC) || bodies_.inv_mass[i] <= 0.0f) {
            continue;
        }
        const Vec3 pos{bodies_.pos_x[i], bodies_.pos_y[i], bodies_.pos_z[i]};
        const Quat q{bodies_.quat_x[i], bodies_.quat_y[i], bodies_.quat_z[i], bodies_.quat_w[i]};
        const int32_t st = bodies_.shape_type[i];
        const float r = bodies_.shape_radius[i];
        float min_z = pos.z - r;

        if (st == static_cast<int32_t>(BodyShapeType::SHAPE_SPHERE)) {
            min_z = pos.z - r;
        } else if (st == static_cast<int32_t>(BodyShapeType::SHAPE_BOX) ||
                   st == static_cast<int32_t>(BodyShapeType::SHAPE_ROUNDED_BOX)) {
            const Quat sq{bodies_.shape_qx[i], bodies_.shape_qy[i], bodies_.shape_qz[i], bodies_.shape_qw[i]};
            const Quat q_sh = quat_mul(q, sq);
            const Vec3 z_local = quat_inv_rotate(q_sh, {0.0f, 0.0f, 1.0f});
            const float ext = std::abs(z_local.x) * bodies_.box_hx[i] +
                              std::abs(z_local.y) * bodies_.box_hy[i] +
                              std::abs(z_local.z) * bodies_.box_hz[i];
            min_z = pos.z - ext;
        } else {
            const Vec3 ax = quat_rotate(q, {bodies_.shape_axis_x[i], bodies_.shape_axis_y[i], bodies_.shape_axis_z[i]});
            const float hl = bodies_.shape_half_length[i];
            min_z = std::min(pos.z - ax.z * hl, pos.z + ax.z * hl) - r;
        }

        if (min_z < floor_z) {
            bodies_.pos_z[i] += (floor_z - min_z);
        }
    }
}

void XPBDSolver::solve_fbik_quasistatic(const FbikSolveParams &params) {
    if (topology_dirty_) {
        compile_topology();
    }
    if (bodies_.active_count <= 0) {
        return;
    }

    const KernelDispatch &kernels = get_kernel_dispatch(settings_.backend);
    const int32_t iters = std::max(1, params.iterations);
    const float dt_s = std::max(1e-4f, params.virtual_dt);
    const int32_t n_act = bodies_.active_count;

    // Apply IK-specific effective mass scaling (keeps physical Winter mass intact for CoM & dynamics)
    fbik_orig_inv_mass_.assign(bodies_.inv_mass.data(), bodies_.inv_mass.data() + n_act);
    fbik_orig_inv_ix_.assign(bodies_.inv_ix.data(), bodies_.inv_ix.data() + n_act);
    fbik_orig_inv_iy_.assign(bodies_.inv_iy.data(), bodies_.inv_iy.data() + n_act);
    fbik_orig_inv_iz_.assign(bodies_.inv_iz.data(), bodies_.inv_iz.data() + n_act);
    struct MassRestoreGuard {
        RigidBodySoA &b;
        const std::vector<float> &im, &ix, &iy, &iz;
        ~MassRestoreGuard() {
            const size_t cnt = im.size();
            for (size_t i = 0; i < cnt; ++i) {
                b.inv_mass[i] = im[i];
                b.inv_ix[i] = ix[i];
                b.inv_iy[i] = iy[i];
                b.inv_iz[i] = iz[i];
            }
        }
    } mass_guard{bodies_, fbik_orig_inv_mass_, fbik_orig_inv_ix_, fbik_orig_inv_iy_, fbik_orig_inv_iz_};
    std::vector<uint8_t> stiff_effector_body(static_cast<size_t>(n_act), 0);
    for (const EffectorDesc &e : effectors_) {
        if (e.mode != EFF_FREE && e.pos_compliance < 1e-3f && e.body_idx >= 0 && e.body_idx < n_act) {
            stiff_effector_body[static_cast<size_t>(e.body_idx)] = 1;
        }
    }
    for (int32_t i = 0; i < n_act; ++i) {
        if (bodies_.body_mode[i] != static_cast<int32_t>(BodyMode::KINEMATIC) && bodies_.inv_mass[i] > 0.0f) {
            float s = bodies_.ik_inv_mass_scale[i];
            if (stiff_effector_body[static_cast<size_t>(i)]) {
                s = std::min(s, 1.0f);
            }
            bodies_.inv_mass[i] *= s;
            bodies_.inv_ix[i] *= s;
            bodies_.inv_iy[i] *= s;
            bodies_.inv_iz[i] *= s;
        }
    }

    // Sync prev poses and clear velocities for pure quasi-static projection
    for (int32_t i = 0; i < n_act; ++i) {
        bodies_.prev_pos_x[i] = bodies_.pos_x[i];
        bodies_.prev_pos_y[i] = bodies_.pos_y[i];
        bodies_.prev_pos_z[i] = bodies_.pos_z[i];
        bodies_.prev_quat_x[i] = bodies_.quat_x[i];
        bodies_.prev_quat_y[i] = bodies_.quat_y[i];
        bodies_.prev_quat_z[i] = bodies_.quat_z[i];
        bodies_.prev_quat_w[i] = bodies_.quat_w[i];
        bodies_.vel_x[i] = bodies_.vel_y[i] = bodies_.vel_z[i] = 0.0f;
        bodies_.omega_x[i] = bodies_.omega_y[i] = bodies_.omega_z[i] = 0.0f;
    }

    for (auto &b : batches_.positional_batches) {
        std::fill(b.lambda.begin(), b.lambda.end(), 0.0f);
    }
    for (auto &b : batches_.angular_batches) {
        std::fill(b.lambda_align.begin(), b.lambda_align.end(), 0.0f);
        std::fill(b.lambda_limit.begin(), b.lambda_limit.end(), 0.0f);
    }
    for (auto &b : batches_.pose_drive_batches) {
        std::fill(b.lambda.begin(), b.lambda.end(), 0.0f);
    }
    for (auto &b : batches_.distance_batches) {
        std::fill(b.lambda.begin(), b.lambda.end(), 0.0f);
    }
    for (auto &e : effectors_) {
        e.lambda_pos = 0.0f;
        e.lambda_rot = 0.0f;
        e.lambda_pole = 0.0f;
    }

    const bool do_colliders = (params.enable_colliders != 0) && !colliders_.empty();
    const bool do_self_col = (params.enable_self_collision != 0) && bodies_.active_count >= 2;
    if (do_self_col) {
        broadphase_.invalidate_cache();
    }

    bool any_pole_tgt = false;
    for (const LimbChainDesc &lc : limb_chains_) {
        if (lc.has_pole_target) {
            any_pole_tgt = true;
            break;
        }
    }
    if (!limb_chains_.empty()) {
        solve_limb_chains_analytical_guide();
    }

    for (int32_t iter = 0; iter < iters; ++iter) {
        if (any_pole_tgt && (iter == 1 || iter == 3)) {
            solve_limb_chains_analytical_guide();
        }
        for (auto &b : batches_.positional_batches) {
            kernels.solve_positional_batch(bodies_, b, dt_s);
        }
        for (auto &b : batches_.angular_batches) {
            kernels.solve_angular_limit_batch(bodies_, b, dt_s);
        }
        if (!coupled_joint_descs_.empty()) {
            solve_coupled_joints_position(dt_s);
        }
        if (params.enable_pose_drives) {
            for (auto &b : batches_.pose_drive_batches) {
                kernels.solve_pose_drive_batch(bodies_, b, dt_s);
            }
        }
        for (auto &b : batches_.distance_batches) {
            kernels.solve_distance_batch(bodies_, b, dt_s);
        }
        if (!effectors_.empty()) {
            solve_effectors_position(dt_s);
        }
        if (com_target_.active || params.enable_balance) {
            solve_com_balance_position(dt_s, params.enable_balance != 0, params.balance_compliance, fbik_orig_inv_mass_.data());
        }
        if (params.enable_floor) {
            solve_floor_projection(params.floor_z);
        }
        if (do_colliders || do_self_col) {
            contacts_.clear();
            if (do_colliders) {
                kernels.detect_analytical_contacts(
                    bodies_, colliders_.data(), static_cast<int32_t>(colliders_.size()), contacts_
                );
            }
            if (do_self_col) {
                broadphase_.detect_self_contacts_substep(bodies_, contacts_, kernels, iter, iters, dt_s);
            }
            if (!contacts_.empty()) {
                kernels.solve_contacts_position(bodies_, contacts_.data(), contacts_.size(), settings_, dt_s, false);
                if (do_self_col) {
                    kernels.solve_contacts_position(bodies_, contacts_.data(), contacts_.size(), settings_, dt_s, true);
                }
            }
        }
        // Extra positional pass keeps skeleton joints tight after effectors/CoM shift
        for (auto &b : batches_.positional_batches) {
            kernels.solve_positional_batch(bodies_, b, dt_s);
        }
    }

    // Final pin & joint polish pass without breaking floor constraint
    for (int32_t polish = 0; polish < 4; ++polish) {
        if (!effectors_.empty()) {
            solve_effectors_position(dt_s);
        }
        for (auto &b : batches_.positional_batches) {
            kernels.solve_positional_batch(bodies_, b, dt_s);
        }
        if (params.enable_floor) {
            solve_floor_projection(params.floor_z);
        }
    }

    if (do_colliders || do_self_col) {
        last_contacts_ = contacts_;
        stats_.active_contacts = static_cast<int32_t>(last_contacts_.size());
    }

    for (int32_t i = 0; i < bodies_.active_count; ++i) {
        bodies_.prev_pos_x[i] = bodies_.pos_x[i];
        bodies_.prev_pos_y[i] = bodies_.pos_y[i];
        bodies_.prev_pos_z[i] = bodies_.pos_z[i];
        bodies_.prev_quat_x[i] = bodies_.quat_x[i];
        bodies_.prev_quat_y[i] = bodies_.quat_y[i];
        bodies_.prev_quat_z[i] = bodies_.quat_z[i];
        bodies_.prev_quat_w[i] = bodies_.quat_w[i];
        bodies_.vel_x[i] = bodies_.vel_y[i] = bodies_.vel_z[i] = 0.0f;
        bodies_.omega_x[i] = bodies_.omega_y[i] = bodies_.omega_z[i] = 0.0f;
    }
}

} // namespace xpbd
