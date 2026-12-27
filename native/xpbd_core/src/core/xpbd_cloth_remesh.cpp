#include "xpbd_cloth_remesh.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xpbd {

namespace {

inline uint64_t edge_key_u64(int32_t a, int32_t b) {
    const uint32_t lo = static_cast<uint32_t>(a < b ? a : b);
    const uint32_t hi = static_cast<uint32_t>(a < b ? b : a);
    return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

inline Vec3 closest_point_on_triangle(const Vec3 &p, const Vec3 &a, const Vec3 &b, const Vec3 &c) {
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const Vec3 ap = p - a;
    const float d1 = dot(ab, ap);
    const float d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;

    const Vec3 bp = p - b;
    const float d3 = dot(ab, bp);
    const float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float v = d1 / std::max(1e-16f, d1 - d3);
        return a + ab * v;
    }

    const Vec3 cp = p - c;
    const float d5 = dot(ab, cp);
    const float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float w = d2 / std::max(1e-16f, d2 - d6);
        return a + ac * w;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float d43 = d4 - d3;
        const float d56 = d5 - d6;
        const float w = d43 / std::max(1e-16f, d43 + d56);
        return b + (c - b) * w;
    }

    const float denom = 1.0f / std::max(1e-16f, va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    return a + ab * v + ac * w;
}

inline Vec3 closest_point_on_segment(const Vec3 &p, const Vec3 &a, const Vec3 &b) {
    const Vec3 ab = b - a;
    const float len2 = length_sq(ab);
    if (len2 <= 1e-14f) return a;
    const float t = std::clamp(dot(p - a, ab) / len2, 0.0f, 1.0f);
    return a + ab * t;
}

struct AABB {
    Vec3 bmin{1e30f, 1e30f, 1e30f};
    Vec3 bmax{-1e30f, -1e30f, -1e30f};

    void expand(const Vec3 &p) {
        bmin.x = std::min(bmin.x, p.x);
        bmin.y = std::min(bmin.y, p.y);
        bmin.z = std::min(bmin.z, p.z);
        bmax.x = std::max(bmax.x, p.x);
        bmax.y = std::max(bmax.y, p.y);
        bmax.z = std::max(bmax.z, p.z);
    }

    void expand(const AABB &other) {
        bmin.x = std::min(bmin.x, other.bmin.x);
        bmin.y = std::min(bmin.y, other.bmin.y);
        bmin.z = std::min(bmin.z, other.bmin.z);
        bmax.x = std::max(bmax.x, other.bmax.x);
        bmax.y = std::max(bmax.y, other.bmax.y);
        bmax.z = std::max(bmax.z, other.bmax.z);
    }

    float dist_sq(const Vec3 &p) const {
        float d2 = 0.0f;
        if (p.x < bmin.x) { const float dx = bmin.x - p.x; d2 += dx * dx; }
        else if (p.x > bmax.x) { const float dx = p.x - bmax.x; d2 += dx * dx; }
        if (p.y < bmin.y) { const float dy = bmin.y - p.y; d2 += dy * dy; }
        else if (p.y > bmax.y) { const float dy = p.y - bmax.y; d2 += dy * dy; }
        if (p.z < bmin.z) { const float dz = bmin.z - p.z; d2 += dz * dz; }
        else if (p.z > bmax.z) { const float dz = p.z - bmax.z; d2 += dz * dz; }
        return d2;
    }
};

class RefSurfaceBVH {
public:
    void build(const std::vector<Vec3> &verts, const std::vector<int32_t> &tris_3) {
        verts_ = verts;
        const int32_t nt = static_cast<int32_t>(tris_3.size() / 3);
        tris_.resize(static_cast<size_t>(nt));
        tri_normals_.resize(static_cast<size_t>(nt));
        tri_boxes_.resize(static_cast<size_t>(nt));
        tri_cens_.resize(static_cast<size_t>(nt));
        order_.resize(static_cast<size_t>(nt));
        nodes_.clear();

        for (int32_t ti = 0; ti < nt; ++ti) {
            const int32_t a = tris_3[static_cast<size_t>(ti) * 3 + 0];
            const int32_t b = tris_3[static_cast<size_t>(ti) * 3 + 1];
            const int32_t c = tris_3[static_cast<size_t>(ti) * 3 + 2];
            tris_[static_cast<size_t>(ti)] = {a, b, c};
            const Vec3 &pa = verts_[static_cast<size_t>(a)];
            const Vec3 &pb = verts_[static_cast<size_t>(b)];
            const Vec3 &pc = verts_[static_cast<size_t>(c)];
            tri_normals_[static_cast<size_t>(ti)] = normalize_safe(cross(pb - pa, pc - pa), {0.0f, 0.0f, 1.0f});
            AABB box;
            box.expand(pa);
            box.expand(pb);
            box.expand(pc);
            tri_boxes_[static_cast<size_t>(ti)] = box;
            tri_cens_[static_cast<size_t>(ti)] = (pa + pb + pc) * (1.0f / 3.0f);
            order_[static_cast<size_t>(ti)] = ti;
        }
        if (nt > 0) {
            nodes_.reserve(static_cast<size_t>(nt) * 2u);
            build_node(0, nt);
        }
    }

    Vec3 closest_point(const Vec3 &p, const Vec3 &hint_normal, bool use_normal_hint, float *out_dist = nullptr) const {
        if (nodes_.empty()) {
            if (out_dist) *out_dist = 0.0f;
            return p;
        }
        float best_all_d2 = 1e30f;
        Vec3 best_all_q = p;
        float best_aligned_d2 = 1e30f;
        Vec3 best_aligned_q = p;
        bool has_aligned = false;

        int32_t stack[128];
        int32_t sp = 0;
        stack[sp++] = 0;

        while (sp > 0) {
            const Node &nd = nodes_[static_cast<size_t>(stack[--sp])];
            const float limit_d2 = (use_normal_hint && has_aligned)
                ? std::max(best_aligned_d2, best_all_d2 + 0.0004f)
                : best_all_d2;
            const float box_d2 = nd.box.dist_sq(p);
            if (nd.count > 0) {
                if (box_d2 > limit_d2) {
                    continue;
                }
                for (int32_t k = 0; k < nd.count; ++k) {
                    const int32_t ti = order_[static_cast<size_t>(nd.start + k)];
                    const auto &t = tris_[static_cast<size_t>(ti)];
                    const Vec3 q = closest_point_on_triangle(p, verts_[t.a], verts_[t.b], verts_[t.c]);
                    const float d2 = length_sq(q - p);
                    if (d2 < best_all_d2) {
                        best_all_d2 = d2;
                        best_all_q = q;
                    }
                    if (use_normal_hint) {
                        if (dot(tri_normals_[static_cast<size_t>(ti)], hint_normal) > 0.25f && d2 < best_aligned_d2) {
                            best_aligned_d2 = d2;
                            best_aligned_q = q;
                            has_aligned = true;
                        }
                    }
                }
            } else {
                const int32_t l = nd.left;
                const int32_t r = nd.right;
                const float dl = nodes_[static_cast<size_t>(l)].box.dist_sq(p);
                const float dr = nodes_[static_cast<size_t>(r)].box.dist_sq(p);
                const float prune_d2 = use_normal_hint
                    ? (has_aligned ? std::max(best_aligned_d2, best_all_d2) : 1e30f)
                    : best_all_d2;
                if (dl < dr) {
                    if (dr <= prune_d2 && sp < 128) stack[sp++] = r;
                    if (dl <= prune_d2 && sp < 128) stack[sp++] = l;
                } else {
                    if (dl <= prune_d2 && sp < 128) stack[sp++] = l;
                    if (dr <= prune_d2 && sp < 128) stack[sp++] = r;
                }
            }
        }

        if (use_normal_hint && has_aligned) {
            const float d_all = std::sqrt(best_all_d2);
            const float d_al = std::sqrt(best_aligned_d2);
            if (d_al <= std::max(d_all * 2.5f, d_all + 0.015f)) {
                if (out_dist) *out_dist = d_al;
                return best_aligned_q;
            }
        }
        if (out_dist) *out_dist = std::sqrt(best_all_d2);
        return best_all_q;
    }

private:
    struct TriIdx { int32_t a, b, c; };
    struct Node {
        AABB box;
        int32_t left = -1;
        int32_t right = -1;
        int32_t start = 0;
        int32_t count = 0;
    };

    int32_t build_node(int32_t start, int32_t end) {
        const int32_t my_idx = static_cast<int32_t>(nodes_.size());
        nodes_.emplace_back();
        AABB box;
        AABB cen_box;
        for (int32_t k = start; k < end; ++k) {
            const int32_t ti = order_[static_cast<size_t>(k)];
            box.expand(tri_boxes_[static_cast<size_t>(ti)]);
            cen_box.expand(tri_cens_[static_cast<size_t>(ti)]);
        }
        const int32_t cnt = end - start;
        if (cnt <= 6) {
            nodes_[static_cast<size_t>(my_idx)].box = box;
            nodes_[static_cast<size_t>(my_idx)].start = start;
            nodes_[static_cast<size_t>(my_idx)].count = cnt;
            return my_idx;
        }
        const Vec3 span = cen_box.bmax - cen_box.bmin;
        int axis = 0;
        if (span.y > span.x && span.y >= span.z) axis = 1;
        else if (span.z > span.x && span.z >= span.y) axis = 2;
        const int32_t mid = start + cnt / 2;
        std::nth_element(
            order_.begin() + start,
            order_.begin() + mid,
            order_.begin() + end,
            [&](int32_t ta, int32_t tb) {
                const Vec3 &ca = tri_cens_[static_cast<size_t>(ta)];
                const Vec3 &cb = tri_cens_[static_cast<size_t>(tb)];
                if (axis == 0) return ca.x < cb.x;
                if (axis == 1) return ca.y < cb.y;
                return ca.z < cb.z;
            }
        );
        const int32_t l = build_node(start, mid);
        const int32_t r = build_node(mid, end);
        nodes_[static_cast<size_t>(my_idx)].box = box;
        nodes_[static_cast<size_t>(my_idx)].left = l;
        nodes_[static_cast<size_t>(my_idx)].right = r;
        nodes_[static_cast<size_t>(my_idx)].count = 0;
        return my_idx;
    }

    std::vector<Vec3> verts_;
    std::vector<TriIdx> tris_;
    std::vector<Vec3> tri_normals_;
    std::vector<AABB> tri_boxes_;
    std::vector<Vec3> tri_cens_;
    std::vector<int32_t> order_;
    std::vector<Node> nodes_;
};

// Surface-local geodesic projector: prevents vertices on tightly stacked pleated layers (like knife pleats)
// from ever snapping across air gaps onto adjacent parallel sheets with similar normals.
class LocalSurfaceProjector {
public:
    void build(const std::vector<Vec3> &verts, const std::vector<int32_t> &tris_3) {
        verts_ = verts;
        const int32_t nv = static_cast<int32_t>(verts.size());
        const int32_t nt = static_cast<int32_t>(tris_3.size() / 3);
        tris_.resize(static_cast<size_t>(nt));
        tri_normals_.resize(static_cast<size_t>(nt));
        tri_cens_.resize(static_cast<size_t>(nt));
        tri_adj_.assign(static_cast<size_t>(nt), {});
        vert_seed_tri_.assign(static_cast<size_t>(nv), -1);

        std::unordered_map<uint64_t, int32_t> edge_first_tri;
        edge_first_tri.reserve(static_cast<size_t>(nt) * 2u);

        for (int32_t ti = 0; ti < nt; ++ti) {
            const int32_t a = tris_3[static_cast<size_t>(ti) * 3 + 0];
            const int32_t b = tris_3[static_cast<size_t>(ti) * 3 + 1];
            const int32_t c = tris_3[static_cast<size_t>(ti) * 3 + 2];
            tris_[static_cast<size_t>(ti)] = {a, b, c};
            if (a >= 0 && a < nv && vert_seed_tri_[a] < 0) vert_seed_tri_[a] = ti;
            if (b >= 0 && b < nv && vert_seed_tri_[b] < 0) vert_seed_tri_[b] = ti;
            if (c >= 0 && c < nv && vert_seed_tri_[c] < 0) vert_seed_tri_[c] = ti;

            const Vec3 &pa = verts_[static_cast<size_t>(a)];
            const Vec3 &pb = verts_[static_cast<size_t>(b)];
            const Vec3 &pc = verts_[static_cast<size_t>(c)];
            tri_normals_[static_cast<size_t>(ti)] = normalize_safe(cross(pb - pa, pc - pa), {0.0f, 0.0f, 1.0f});
            tri_cens_[static_cast<size_t>(ti)] = (pa + pb + pc) * (1.0f / 3.0f);

            const int32_t vs[3] = {a, b, c};
            for (int k = 0; k < 3; ++k) {
                const uint64_t ek = edge_key_u64(vs[k], vs[(k + 1) % 3]);
                auto it = edge_first_tri.find(ek);
                if (it == edge_first_tri.end()) {
                    edge_first_tri.emplace(ek, ti);
                } else if (it->second != ti) {
                    const int32_t ot = it->second;
                    tri_adj_[static_cast<size_t>(ti)].push_back(ot);
                    tri_adj_[static_cast<size_t>(ot)].push_back(ti);
                }
            }
        }
        stamp_.assign(static_cast<size_t>(nt), 0);
        dist_.assign(static_cast<size_t>(nt), 1e30f);
        cur_stamp_ = 0;
        visited_.reserve(80);
    }

    int32_t seed_tri_for_input_vert(int32_t vi) const {
        if (vi < 0 || vi >= static_cast<int32_t>(vert_seed_tri_.size())) return -1;
        return vert_seed_tri_[static_cast<size_t>(vi)];
    }

    Vec3 project_local(
        const Vec3 &cand,
        int32_t seed_tri,
        float max_geo_rad,
        const Vec3 &hint_n,
        bool use_hint,
        int32_t &out_best_tri
    ) {
        const int32_t nt = static_cast<int32_t>(tris_.size());
        if (seed_tri < 0 || seed_tri >= nt) {
            out_best_tri = -1;
            return cand;
        }

        if (++cur_stamp_ == 0) {
            std::fill(stamp_.begin(), stamp_.end(), 0);
            cur_stamp_ = 1;
        }
        visited_.clear();
        struct QNode {
            float d;
            int32_t ti;
            int32_t hops;
            bool operator>(const QNode &o) const { return d > o.d; }
        };
        std::priority_queue<QNode, std::vector<QNode>, std::greater<QNode>> pq;
        stamp_[static_cast<size_t>(seed_tri)] = cur_stamp_;
        dist_[static_cast<size_t>(seed_tri)] = 0.0f;
        pq.push({0.0f, seed_tri, 0});

        while (!pq.empty() && visited_.size() < 64u) {
            const auto top = pq.top();
            pq.pop();
            const float d = top.d;
            const int32_t ti = top.ti;
            if (d > dist_[static_cast<size_t>(ti)] + 1e-6f) continue;
            visited_.push_back(ti);

            const Vec3 &ci = tri_cens_[static_cast<size_t>(ti)];
            for (int32_t nb : tri_adj_[static_cast<size_t>(ti)]) {
                // Critical layer guard: never cross an opposite-facing underfold into another parallel sheet!
                if (use_hint && dot(tri_normals_[static_cast<size_t>(nb)], hint_n) < -0.30f) {
                    continue;
                }
                const int32_t nhops = top.hops + 1;
                const float nd = d + length(tri_cens_[static_cast<size_t>(nb)] - ci);
                // Always traverse at least 2 topological hops so huge low-poly strips (120mm tris) relax seamlessly
                if (nd > max_geo_rad && nhops > 2) continue;
                if (stamp_[static_cast<size_t>(nb)] != cur_stamp_ || nd < dist_[static_cast<size_t>(nb)]) {
                    stamp_[static_cast<size_t>(nb)] = cur_stamp_;
                    dist_[static_cast<size_t>(nb)] = nd;
                    pq.push({nd, nb, nhops});
                }
            }
        }

        float best_all_d2 = 1e30f;
        Vec3 best_all_q = cand;
        int32_t best_all_t = seed_tri;

        float best_al_d2 = 1e30f;
        Vec3 best_al_q = cand;
        int32_t best_al_t = seed_tri;
        bool has_al = false;

        for (int32_t ti : visited_) {
            const auto &t = tris_[static_cast<size_t>(ti)];
            const Vec3 q = closest_point_on_triangle(cand, verts_[t.a], verts_[t.b], verts_[t.c]);
            const float d2 = length_sq(q - cand);
            if (d2 < best_all_d2) {
                best_all_d2 = d2;
                best_all_q = q;
                best_all_t = ti;
            }
            if (use_hint && dot(tri_normals_[static_cast<size_t>(ti)], hint_n) > 0.15f && d2 < best_al_d2) {
                best_al_d2 = d2;
                best_al_q = q;
                best_al_t = ti;
                has_al = true;
            }
        }

        if (use_hint && has_al) {
            out_best_tri = best_al_t;
            return best_al_q;
        }
        out_best_tri = best_all_t;
        return best_all_q;
    }

private:
    struct TriIdx { int32_t a, b, c; };
    std::vector<Vec3> verts_;
    std::vector<TriIdx> tris_;
    std::vector<Vec3> tri_normals_;
    std::vector<Vec3> tri_cens_;
    std::vector<std::vector<int32_t>> tri_adj_;
    std::vector<int32_t> vert_seed_tri_;
    std::vector<uint32_t> stamp_;
    std::vector<float> dist_;
    std::vector<int32_t> visited_;
    uint32_t cur_stamp_ = 0;
};

// Analytic dominant eigenvector of 3x3 symmetric covariance matrix via power iteration + fallback orthogonal basis
inline Vec3 dominant_sym3_eigenvector(const float c[6], const Vec3 &seed) {
    // Symmetric matrix stored as [c00, c01, c02, c11, c12, c22]
    Vec3 v = normalize_safe(seed, {1.0f, 0.0f, 0.0f});
    for (int it = 0; it < 10; ++it) {
        const Vec3 w{
            c[0] * v.x + c[1] * v.y + c[2] * v.z,
            c[1] * v.x + c[3] * v.y + c[4] * v.z,
            c[2] * v.x + c[4] * v.y + c[5] * v.z,
        };
        const float l2 = length_sq(w);
        if (l2 <= 1e-16f) break;
        v = w / std::sqrt(l2);
    }
    return v;
}

struct EdgeAdjacencyInfo {
    int32_t u = -1;
    int32_t v = -1;
    int32_t t0 = -1;
    int32_t t1 = -1;
};

struct RawDetectedEdge {
    int32_t u = -1;
    int32_t v = -1;
    float score = 0.0f;
    float ang_direct = 0.0f;
    float elen = 0.0f;
    Vec3 dir{};
    int32_t sign = 0; // +1 mountain, -1 valley, 0 flat
    int32_t t0 = -1;
    int32_t t1 = -1;
};

struct ChainPolyline {
    bool is_crease = false;
    int32_t polarity = 0;
    std::vector<std::pair<Vec3, Vec3>> segments;

    Vec3 closest_point(const Vec3 &p) const {
        float best_d2 = 1e30f;
        Vec3 best_q = p;
        for (const auto &seg : segments) {
            const Vec3 q = closest_point_on_segment(p, seg.first, seg.second);
            const float d2 = length_sq(q - p);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_q = q;
            }
        }
        return best_q;
    }
};

} // namespace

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
) {
    out_edges_2.clear();
    out_edge_tags.clear();
    out_edge_fold_angles.clear();
    if (!verts || vert_count <= 0 || !tris_3 || tri_count <= 0) {
        return;
    }

    std::vector<Vec3> tc(static_cast<size_t>(tri_count));
    std::vector<Vec3> tn(static_cast<size_t>(tri_count));
    std::vector<float> ta(static_cast<size_t>(tri_count), 0.0f);

    std::unordered_map<uint64_t, int32_t> edge_map;
    edge_map.reserve(static_cast<size_t>(tri_count) * 2u);
    std::vector<EdgeAdjacencyInfo> edges;
    edges.reserve(static_cast<size_t>(tri_count) * 2u);
    std::vector<std::vector<int32_t>> tri_edges(static_cast<size_t>(tri_count));

    for (int32_t ti = 0; ti < tri_count; ++ti) {
        const int32_t i0 = tris_3[static_cast<size_t>(ti) * 3 + 0];
        const int32_t i1 = tris_3[static_cast<size_t>(ti) * 3 + 1];
        const int32_t i2 = tris_3[static_cast<size_t>(ti) * 3 + 2];
        if (i0 < 0 || i0 >= vert_count || i1 < 0 || i1 >= vert_count || i2 < 0 || i2 >= vert_count) {
            continue;
        }
        const Vec3 &p0 = verts[i0];
        const Vec3 &p1 = verts[i1];
        const Vec3 &p2 = verts[i2];
        tc[static_cast<size_t>(ti)] = (p0 + p1 + p2) * (1.0f / 3.0f);
        const Vec3 cr = cross(p1 - p0, p2 - p0);
        const float cr_len = length(cr);
        ta[static_cast<size_t>(ti)] = 0.5f * cr_len;
        tn[static_cast<size_t>(ti)] = (cr_len > 1e-12f) ? (cr / cr_len) : Vec3{0.0f, 0.0f, 1.0f};

        const int32_t vs[3] = {i0, i1, i2};
        for (int k = 0; k < 3; ++k) {
            const int32_t a = vs[k];
            const int32_t b = vs[(k + 1) % 3];
            const uint64_t key = edge_key_u64(a, b);
            auto it = edge_map.find(key);
            int32_t ei = -1;
            if (it == edge_map.end()) {
                ei = static_cast<int32_t>(edges.size());
                edge_map.emplace(key, ei);
                EdgeAdjacencyInfo e;
                e.u = a < b ? a : b;
                e.v = a < b ? b : a;
                e.t0 = ti;
                edges.push_back(e);
            } else {
                ei = it->second;
                if (edges[static_cast<size_t>(ei)].t1 < 0 && edges[static_cast<size_t>(ei)].t0 != ti) {
                    edges[static_cast<size_t>(ei)].t1 = ti;
                }
            }
            tri_edges[static_cast<size_t>(ti)].push_back(ei);
        }
    }

    const int32_t n_e = static_cast<int32_t>(edges.size());
    std::vector<std::vector<int32_t>> tri_adj(static_cast<size_t>(tri_count));
    std::vector<std::vector<int32_t>> vert_edges(static_cast<size_t>(vert_count));
    for (int32_t ei = 0; ei < n_e; ++ei) {
        const auto &e = edges[static_cast<size_t>(ei)];
        vert_edges[static_cast<size_t>(e.u)].push_back(ei);
        vert_edges[static_cast<size_t>(e.v)].push_back(ei);
        if (e.t0 >= 0 && e.t1 >= 0) {
            tri_adj[static_cast<size_t>(e.t0)].push_back(e.t1);
            tri_adj[static_cast<size_t>(e.t1)].push_back(e.t0);
        }
    }

    std::vector<RawDetectedEdge> raw(static_cast<size_t>(n_e));
    std::vector<int32_t> tri_stamp(static_cast<size_t>(tri_count), -1);
    std::vector<float> tri_dist(static_cast<size_t>(tri_count), 1e30f);
    std::vector<int32_t> patch_tris;
    patch_tris.reserve(64);
    const float R = std::max(0.005f, scale_radius);
    const float high_rad = std::clamp(crease_angle_deg, 5.0f, 170.0f) * kDegToRad;
    const float low_rad = 0.55f * high_rad;

    for (int32_t ei = 0; ei < n_e; ++ei) {
        const auto &e = edges[static_cast<size_t>(ei)];
        const Vec3 ev = verts[e.v] - verts[e.u];
        const float elen = length(ev);
        RawDetectedEdge &rd = raw[static_cast<size_t>(ei)];
        rd.u = e.u;
        rd.v = e.v;
        rd.elen = elen;
        rd.dir = elen > 1e-8f ? (ev / elen) : Vec3{1.0f, 0.0f, 0.0f};
        rd.t0 = e.t0;
        rd.t1 = e.t1;

        if (e.t0 < 0 || e.t1 < 0 || elen <= 1e-8f) {
            continue;
        }
        const int32_t tL = e.t0;
        const int32_t tR = e.t1;
        const Vec3 &nL = tn[static_cast<size_t>(tL)];
        const Vec3 &nR = tn[static_cast<size_t>(tR)];
        const float ang_direct = std::acos(std::clamp(dot(nL, nR), -1.0f, 1.0f));
        const int32_t sign_direct = (dot(tc[static_cast<size_t>(tR)] - tc[static_cast<size_t>(tL)], nL - nR) >= 0.0f) ? 1 : -1;
        rd.ang_direct = ang_direct;

        // Evaluate multi-scale geodesic patch at full radius R and (if R is wide) tight radius 0.55*R
        // so narrow 180-deg knife-pleat underfolds don't get swallowed by the neighboring pleat.
        auto eval_patch_scale = [&](float rad_lim, int32_t stamp_id, float &out_ang, int32_t &out_sign, size_t &out_cnt) {
            out_ang = 0.0f;
            out_sign = sign_direct;
            patch_tris.clear();
            using HeapNode = std::pair<float, int32_t>;
            std::priority_queue<HeapNode, std::vector<HeapNode>, std::greater<HeapNode>> pq;
            tri_stamp[static_cast<size_t>(tL)] = stamp_id;
            tri_dist[static_cast<size_t>(tL)] = 0.0f;
            tri_stamp[static_cast<size_t>(tR)] = stamp_id;
            tri_dist[static_cast<size_t>(tR)] = 0.0f;
            pq.push({0.0f, tL});
            pq.push({0.0f, tR});

            while (!pq.empty() && patch_tris.size() < 48u) {
                const auto top = pq.top();
                pq.pop();
                const float d = top.first;
                const int32_t ti = top.second;
                if (d > tri_dist[static_cast<size_t>(ti)] + 1e-6f) continue;
                patch_tris.push_back(ti);
                for (int32_t nt_idx : tri_adj[static_cast<size_t>(ti)]) {
                    const float nd = d + length(tc[static_cast<size_t>(nt_idx)] - tc[static_cast<size_t>(ti)]);
                    if (nd > rad_lim) continue;
                    if (tri_stamp[static_cast<size_t>(nt_idx)] != stamp_id || nd < tri_dist[static_cast<size_t>(nt_idx)]) {
                        tri_stamp[static_cast<size_t>(nt_idx)] = stamp_id;
                        tri_dist[static_cast<size_t>(nt_idx)] = nd;
                        pq.push({nd, nt_idx});
                    }
                }
            }
            out_cnt = patch_tris.size();
            if (patch_tris.size() < 4u) return;

            Vec3 n_mean{0.0f, 0.0f, 0.0f};
            float w_sum = 0.0f;
            for (int32_t ti : patch_tris) {
                const float w = std::max(1e-8f, ta[static_cast<size_t>(ti)]);
                n_mean += tn[static_cast<size_t>(ti)] * w;
                w_sum += w;
            }
            if (w_sum > 1e-10f) n_mean = n_mean * (1.0f / w_sum);
            float cov[6] = {0, 0, 0, 0, 0, 0};
            for (int32_t ti : patch_tris) {
                const float w = std::max(1e-8f, ta[static_cast<size_t>(ti)]) / std::max(1e-10f, w_sum);
                const Vec3 dn = tn[static_cast<size_t>(ti)] - n_mean;
                cov[0] += w * dn.x * dn.x;
                cov[1] += w * dn.x * dn.y;
                cov[2] += w * dn.x * dn.z;
                cov[3] += w * dn.y * dn.y;
                cov[4] += w * dn.y * dn.z;
                cov[5] += w * dn.z * dn.z;
            }
            const Vec3 v1 = dominant_sym3_eigenvector(cov, nL - nR);
            Vec3 nA{0, 0, 0}, nB{0, 0, 0}, pA{0, 0, 0}, pB{0, 0, 0};
            float wA = 0.0f, wB = 0.0f;
            for (int32_t ti : patch_tris) {
                const float w = std::max(1e-8f, ta[static_cast<size_t>(ti)]);
                const float side = dot(tn[static_cast<size_t>(ti)] - n_mean, v1);
                if (side >= 0.0f) {
                    nA += tn[static_cast<size_t>(ti)] * w;
                    pA += tc[static_cast<size_t>(ti)] * w;
                    wA += w;
                } else {
                    nB += tn[static_cast<size_t>(ti)] * w;
                    pB += tc[static_cast<size_t>(ti)] * w;
                    wB += w;
                }
            }
            if (wA <= 1e-10f || wB <= 1e-10f) return;
            nA = normalize_safe(nA, nL);
            nB = normalize_safe(nB, nR);
            pA = pA * (1.0f / wA);
            pB = pB * (1.0f / wB);
            float varA = 0.0f, varB = 0.0f;
            for (int32_t ti : patch_tris) {
                const float w = std::max(1e-8f, ta[static_cast<size_t>(ti)]);
                const float side = dot(tn[static_cast<size_t>(ti)] - n_mean, v1);
                if (side >= 0.0f) {
                    const float d = std::acos(std::clamp(dot(tn[static_cast<size_t>(ti)], nA), -1.0f, 1.0f));
                    varA += w * d * d;
                } else {
                    const float d = std::acos(std::clamp(dot(tn[static_cast<size_t>(ti)], nB), -1.0f, 1.0f));
                    varB += w * d * d;
                }
            }
            const float sigA = std::sqrt(varA / wA);
            const float sigB = std::sqrt(varB / wB);
            const float dot_AB = std::clamp(dot(nA, nB), -1.0f, 1.0f);
            const float ang_AB = std::acos(dot_AB);

            // Singularity-free fold hinge axis: when nA ~ -nB (180-deg knife pleat), cross(nA, nB) vanishes,
            // so use cross(nA, n_apex) where n_apex = normalize(nL + nR) points out of the hairpin tip!
            Vec3 axis = rd.dir;
            if (dot_AB < -0.70f) {
                const Vec3 n_apex = normalize_safe(nL + nR, {0.0f, 0.0f, 0.0f});
                const Vec3 c_ax = cross(nA, n_apex);
                if (length_sq(c_ax) > 1e-6f) {
                    axis = normalize_safe(c_ax, rd.dir);
                } else {
                    axis = normalize_safe(cross(nA, nB), rd.dir);
                }
            } else {
                axis = normalize_safe(cross(nA, nB), rd.dir);
            }
            const float align = std::abs(dot(rd.dir, axis));
            const float bimod = ang_AB / std::max(0.10f, sigA + sigB);
            if (bimod >= 1.55f && align >= 0.65f) {
                out_ang = ang_AB * align;
                out_sign = (dot(pB - pA, nA - nB) >= 0.0f) ? 1 : -1;
            }
        };

        float ang_ms = 0.0f;
        int32_t sign_ms = sign_direct;
        size_t patch_cnt = 0;
        eval_patch_scale(R, ei * 2 + 1, ang_ms, sign_ms, patch_cnt);

        const bool micro_edge = (elen < 0.35f * R && patch_cnt >= 6u);
        if (micro_edge) {
            rd.score = ang_ms;
            rd.sign = sign_ms;
        } else if (ang_ms > ang_direct) {
            rd.score = ang_ms;
            rd.sign = sign_ms;
        } else {
            rd.score = ang_direct;
            rd.sign = sign_direct;
        }
    }

    // 1D Cross-Ridge Non-Maximum Suppression across neighboring parallel ridges
    std::vector<uint8_t> suppressed(static_cast<size_t>(n_e), 0);
    for (int32_t ei = 0; ei < n_e; ++ei) {
        const auto &rd = raw[static_cast<size_t>(ei)];
        if (rd.score < low_rad || rd.t0 < 0 || rd.t1 < 0) continue;

        auto check_tris = [&](int32_t root_t) -> bool {
            if (root_t < 0) return false;
            for (int32_t oi : tri_edges[static_cast<size_t>(root_t)]) {
                if (oi != ei && raw[static_cast<size_t>(oi)].sign == rd.sign &&
                    std::abs(dot(rd.dir, raw[static_cast<size_t>(oi)].dir)) > 0.70f &&
                    raw[static_cast<size_t>(oi)].score > 1.02f * rd.score) {
                    return true;
                }
            }
            for (int32_t adj_t : tri_adj[static_cast<size_t>(root_t)]) {
                for (int32_t oi : tri_edges[static_cast<size_t>(adj_t)]) {
                    if (oi != ei && raw[static_cast<size_t>(oi)].sign == rd.sign &&
                        std::abs(dot(rd.dir, raw[static_cast<size_t>(oi)].dir)) > 0.70f &&
                        raw[static_cast<size_t>(oi)].score > 1.02f * rd.score) {
                        return true;
                    }
                }
            }
            return false;
        };

        if (check_tris(rd.t0) || check_tris(rd.t1)) {
            suppressed[static_cast<size_t>(ei)] = 1;
        }
    }

    // Hysteresis tracing + chain-length pruning
    std::vector<int32_t> final_tags(static_cast<size_t>(n_e), 0);
    std::vector<uint8_t> visited(static_cast<size_t>(n_e), 0);
    const int32_t req_edges = std::max(1, min_chain_edges);
    const float req_arc = std::max(1.8f * R, 0.030f);

    for (int32_t seed_ei = 0; seed_ei < n_e; ++seed_ei) {
        if (visited[static_cast<size_t>(seed_ei)] || suppressed[static_cast<size_t>(seed_ei)]) continue;
        if (raw[static_cast<size_t>(seed_ei)].score < high_rad) continue;

        const int32_t pol = raw[static_cast<size_t>(seed_ei)].sign;
        if (pol == 0) continue;

        std::vector<int32_t> chain;
        std::vector<int32_t> stack;
        stack.push_back(seed_ei);
        visited[static_cast<size_t>(seed_ei)] = 1;
        float arc_len = 0.0f;

        while (!stack.empty()) {
            const int32_t cur = stack.back();
            stack.pop_back();
            chain.push_back(cur);
            const auto &rc = raw[static_cast<size_t>(cur)];
            arc_len += rc.elen;

            const int32_t ends[2] = {rc.u, rc.v};
            for (int32_t vi : ends) {
                for (int32_t nb_ei : vert_edges[static_cast<size_t>(vi)]) {
                    if (visited[static_cast<size_t>(nb_ei)] || suppressed[static_cast<size_t>(nb_ei)]) continue;
                    const auto &rn = raw[static_cast<size_t>(nb_ei)];
                    if (rn.sign != pol || rn.score < low_rad) continue;
                    if (std::abs(dot(rc.dir, rn.dir)) < 0.55f) continue;
                    visited[static_cast<size_t>(nb_ei)] = 1;
                    stack.push_back(nb_ei);
                }
            }
        }

        if (static_cast<int32_t>(chain.size()) >= req_edges || arc_len >= req_arc) {
            for (int32_t ci : chain) {
                final_tags[static_cast<size_t>(ci)] = pol;
            }
        }
    }

    out_edges_2.reserve(static_cast<size_t>(n_e) * 2u);
    out_edge_tags.reserve(static_cast<size_t>(n_e));
    out_edge_fold_angles.reserve(static_cast<size_t>(n_e));
    for (int32_t ei = 0; ei < n_e; ++ei) {
        const auto &rd = raw[static_cast<size_t>(ei)];
        out_edges_2.push_back(rd.u);
        out_edges_2.push_back(rd.v);
        out_edge_tags.push_back(final_tags[static_cast<size_t>(ei)]);
        out_edge_fold_angles.push_back(rd.score * static_cast<float>(rd.sign));
    }
}

namespace {

// Indexed dynamic surface mesh supporting safe isotropic split, link-checked collapse, valence flip, and relaxation
struct DynamicTriMesh {
    std::vector<Vec3> pos;
    std::vector<uint8_t> v_alive;
    std::vector<uint8_t> v_feat;   // 0=interior, 1=crease, 2=corner/junction, 3=boundary
    std::vector<int32_t> v_chain;  // -1 or chain_id
    std::vector<int32_t> v_ref_tri; // reference surface triangle anchor for geodesic-local projection
    std::vector<std::vector<int32_t>> v_tris;

    struct Tri { int32_t v[3]; uint8_t alive = 1; };
    std::vector<Tri> tris;

    int32_t add_vert(const Vec3 &p, uint8_t feat, int32_t chain, int32_t ref_tri = -1) {
        const int32_t idx = static_cast<int32_t>(pos.size());
        pos.push_back(p);
        v_alive.push_back(1);
        v_feat.push_back(feat);
        v_chain.push_back(chain);
        v_ref_tri.push_back(ref_tri);
        v_tris.emplace_back();
        return idx;
    }

    int32_t add_tri(int32_t a, int32_t b, int32_t c) {
        const int32_t ti = static_cast<int32_t>(tris.size());
        tris.push_back({{a, b, c}, 1});
        v_tris[static_cast<size_t>(a)].push_back(ti);
        v_tris[static_cast<size_t>(b)].push_back(ti);
        v_tris[static_cast<size_t>(c)].push_back(ti);
        return ti;
    }

    void remove_tri(int32_t ti) {
        if (!tris[static_cast<size_t>(ti)].alive) return;
        tris[static_cast<size_t>(ti)].alive = 0;
        for (int k = 0; k < 3; ++k) {
            auto &list = v_tris[static_cast<size_t>(tris[static_cast<size_t>(ti)].v[k])];
            for (size_t i = 0; i < list.size(); ++i) {
                if (list[i] == ti) {
                    list[i] = list.back();
                    list.pop_back();
                    break;
                }
            }
        }
    }

    Vec3 tri_normal(int32_t ti) const {
        const auto &t = tris[static_cast<size_t>(ti)];
        return normalize_safe(cross(pos[t.v[1]] - pos[t.v[0]], pos[t.v[2]] - pos[t.v[0]]), {0.0f, 0.0f, 1.0f});
    }

    float tri_area(int32_t ti) const {
        const auto &t = tris[static_cast<size_t>(ti)];
        return 0.5f * length(cross(pos[t.v[1]] - pos[t.v[0]], pos[t.v[2]] - pos[t.v[0]]));
    }

    void get_shared_tris(int32_t u, int32_t v, std::vector<int32_t> &out) const {
        out.clear();
        for (int32_t ti : v_tris[static_cast<size_t>(u)]) {
            if (!tris[static_cast<size_t>(ti)].alive) continue;
            const auto &t = tris[static_cast<size_t>(ti)];
            if (t.v[0] == v || t.v[1] == v || t.v[2] == v) {
                out.push_back(ti);
            }
        }
    }

    int32_t opposite_vert(int32_t ti, int32_t u, int32_t v) const {
        const auto &t = tris[static_cast<size_t>(ti)];
        for (int k = 0; k < 3; ++k) {
            if (t.v[k] != u && t.v[k] != v) return t.v[k];
        }
        return -1;
    }

    bool has_edge(int32_t a, int32_t b) const {
        for (int32_t ti : v_tris[static_cast<size_t>(a)]) {
            if (!tris[static_cast<size_t>(ti)].alive) continue;
            const auto &t = tris[static_cast<size_t>(ti)];
            if (t.v[0] == b || t.v[1] == b || t.v[2] == b) return true;
        }
        return false;
    }

    int32_t valence(int32_t v) const {
        std::vector<int32_t> nbs;
        nbs.reserve(12);
        for (int32_t ti : v_tris[static_cast<size_t>(v)]) {
            if (!tris[static_cast<size_t>(ti)].alive) continue;
            const auto &t = tris[static_cast<size_t>(ti)];
            for (int k = 0; k < 3; ++k) {
                if (t.v[k] != v && std::find(nbs.begin(), nbs.end(), t.v[k]) == nbs.end()) {
                    nbs.push_back(t.v[k]);
                }
            }
        }
        return static_cast<int32_t>(nbs.size());
    }

    bool is_boundary_vert(int32_t v) const {
        std::unordered_map<int32_t, int32_t> cnt;
        for (int32_t ti : v_tris[static_cast<size_t>(v)]) {
            if (!tris[static_cast<size_t>(ti)].alive) continue;
            const auto &t = tris[static_cast<size_t>(ti)];
            for (int k = 0; k < 3; ++k) {
                if (t.v[k] != v) cnt[t.v[k]] += 1;
            }
        }
        for (const auto &kv : cnt) {
            if (kv.second == 1) return true;
        }
        return false;
    }

    void collect_unique_edges(std::vector<std::pair<int32_t, int32_t>> &out_edges) const {
        out_edges.clear();
        std::vector<uint64_t> keys;
        keys.reserve(tris.size() * 2u);
        for (const auto &t : tris) {
            if (!t.alive) continue;
            for (int k = 0; k < 3; ++k) {
                const int32_t a = t.v[k];
                const int32_t b = t.v[(k + 1) % 3];
                keys.push_back(edge_key_u64(a, b));
            }
        }
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        out_edges.reserve(keys.size());
        for (uint64_t k : keys) {
            out_edges.emplace_back(static_cast<int32_t>(k >> 32), static_cast<int32_t>(k & 0xFFFFFFFFULL));
        }
    }
};

} // namespace

ClothRemeshResult remesh_uniform_cloth_surface(
    const float *in_verts_xyz,
    int32_t vert_count,
    const int32_t *in_tris_3,
    int32_t tri_count,
    const ClothRemeshParams &params
) {
    ClothRemeshResult result;
    if (!in_verts_xyz || vert_count <= 2 || !in_tris_3 || tri_count <= 0) {
        return result;
    }

    const float L = std::clamp(params.target_spacing, 0.004f, 0.25f);
    const float L_hi = (4.0f / 3.0f) * L;
    const float L_lo = (4.0f / 5.0f) * L;
    const int32_t iters = std::clamp(params.remesh_iterations, 1, 12);
    const int32_t vert_cap = std::max(std::max(params.target_verts * 3, vert_count * 2), 4096);

    std::vector<Vec3> ref_verts(static_cast<size_t>(vert_count));
    for (int32_t i = 0; i < vert_count; ++i) {
        ref_verts[static_cast<size_t>(i)] = {
            in_verts_xyz[i * 3 + 0],
            in_verts_xyz[i * 3 + 1],
            in_verts_xyz[i * 3 + 2],
        };
    }
    std::vector<int32_t> ref_tris(in_tris_3, in_tris_3 + static_cast<size_t>(tri_count) * 3u);

    RefSurfaceBVH bvh;
    bvh.build(ref_verts, ref_tris);
    LocalSurfaceProjector local_proj;
    local_proj.build(ref_verts, ref_tris);

    // 1. Multi-scale crease detection on the input reference surface
    std::vector<int32_t> det_edges_2;
    std::vector<int32_t> det_tags;
    std::vector<float> det_angles;
    detect_multiscale_creases(
        ref_verts.data(),
        vert_count,
        ref_tris.data(),
        tri_count,
        L * std::max(0.5f, params.crease_detect_scale),
        params.crease_angle_deg,
        params.min_chain_edges,
        det_edges_2,
        det_tags,
        det_angles
    );

    // Build boundary + crease edge graph on input mesh to assign clean chain_ids & corners
    std::unordered_map<uint64_t, int32_t> ref_edge_tri_count;
    ref_edge_tri_count.reserve(static_cast<size_t>(tri_count) * 2u);
    for (int32_t ti = 0; ti < tri_count; ++ti) {
        const int32_t vs[3] = {ref_tris[ti * 3 + 0], ref_tris[ti * 3 + 1], ref_tris[ti * 3 + 2]};
        for (int k = 0; k < 3; ++k) {
            ref_edge_tri_count[edge_key_u64(vs[k], vs[(k + 1) % 3])] += 1;
        }
    }

    const int32_t n_det_e = static_cast<int32_t>(det_tags.size());
    std::vector<int32_t> vert_bnd_deg(static_cast<size_t>(vert_count), 0);
    std::vector<int32_t> vert_cr_deg(static_cast<size_t>(vert_count), 0);
    std::vector<std::vector<std::pair<int32_t, int32_t>>> vert_feat_adj(static_cast<size_t>(vert_count));
    std::vector<uint8_t> edge_feat_kind(static_cast<size_t>(n_det_e), 0); // 0=none, 1=crease, 2=boundary

    for (int32_t ei = 0; ei < n_det_e; ++ei) {
        const int32_t u = det_edges_2[static_cast<size_t>(ei) * 2 + 0];
        const int32_t v = det_edges_2[static_cast<size_t>(ei) * 2 + 1];
        const bool is_bnd = (ref_edge_tri_count[edge_key_u64(u, v)] == 1);
        const bool is_cr = (!is_bnd && det_tags[static_cast<size_t>(ei)] != 0);
        if (is_bnd) {
            edge_feat_kind[static_cast<size_t>(ei)] = 2;
            vert_bnd_deg[static_cast<size_t>(u)] += 1;
            vert_bnd_deg[static_cast<size_t>(v)] += 1;
            vert_feat_adj[static_cast<size_t>(u)].emplace_back(v, ei);
            vert_feat_adj[static_cast<size_t>(v)].emplace_back(u, ei);
        } else if (is_cr) {
            edge_feat_kind[static_cast<size_t>(ei)] = 1;
            vert_cr_deg[static_cast<size_t>(u)] += 1;
            vert_cr_deg[static_cast<size_t>(v)] += 1;
            vert_feat_adj[static_cast<size_t>(u)].emplace_back(v, ei);
            vert_feat_adj[static_cast<size_t>(v)].emplace_back(u, ei);
        }
    }

    // Trace connected feature segments into ChainPolylines so feature points slide strictly along their curve
    std::vector<ChainPolyline> chains;
    std::vector<int32_t> edge_chain_id(static_cast<size_t>(n_det_e), -1);
    std::vector<uint8_t> vert_is_corner(static_cast<size_t>(vert_count), 0);
    for (int32_t vi = 0; vi < vert_count; ++vi) {
        const bool b_junction = (vert_bnd_deg[static_cast<size_t>(vi)] > 0 && vert_bnd_deg[static_cast<size_t>(vi)] != 2);
        const bool c_junction = (vert_cr_deg[static_cast<size_t>(vi)] > 0 && vert_cr_deg[static_cast<size_t>(vi)] != 2);
        const bool mixed = (vert_bnd_deg[static_cast<size_t>(vi)] > 0 && vert_cr_deg[static_cast<size_t>(vi)] > 0);
        // Sharp corner along boundary curve
        bool sharp_bnd_turn = false;
        if (vert_bnd_deg[static_cast<size_t>(vi)] == 2 && vert_cr_deg[static_cast<size_t>(vi)] == 0) {
            std::vector<Vec3> dirs;
            for (const auto &pr : vert_feat_adj[static_cast<size_t>(vi)]) {
                if (edge_feat_kind[static_cast<size_t>(pr.second)] == 2) {
                    dirs.push_back(normalize_safe(ref_verts[pr.first] - ref_verts[vi], {1, 0, 0}));
                }
            }
            if (dirs.size() == 2 && dot(dirs[0], dirs[1]) > 0.35f) {
                sharp_bnd_turn = true;
            }
        }
        if (b_junction || c_junction || mixed || sharp_bnd_turn) {
            vert_is_corner[static_cast<size_t>(vi)] = 1;
        }
    }

    for (int32_t ei = 0; ei < n_det_e; ++ei) {
        const uint8_t kind = edge_feat_kind[static_cast<size_t>(ei)];
        if (kind == 0 || edge_chain_id[static_cast<size_t>(ei)] >= 0) continue;
        const int32_t pol = (kind == 1) ? det_tags[static_cast<size_t>(ei)] : 0;
        const int32_t cid = static_cast<int32_t>(chains.size());
        ChainPolyline cp;
        cp.is_crease = (kind == 1);
        cp.polarity = pol;

        std::vector<int32_t> stack;
        stack.push_back(ei);
        edge_chain_id[static_cast<size_t>(ei)] = cid;
        while (!stack.empty()) {
            const int32_t ce = stack.back();
            stack.pop_back();
            const int32_t u = det_edges_2[static_cast<size_t>(ce) * 2 + 0];
            const int32_t v = det_edges_2[static_cast<size_t>(ce) * 2 + 1];
            cp.segments.emplace_back(ref_verts[u], ref_verts[v]);
            const int32_t ends[2] = {u, v};
            for (int32_t end_v : ends) {
                if (vert_is_corner[static_cast<size_t>(end_v)]) continue;
                for (const auto &pr : vert_feat_adj[static_cast<size_t>(end_v)]) {
                    const int32_t ne = pr.second;
                    if (edge_chain_id[static_cast<size_t>(ne)] >= 0) continue;
                    if (edge_feat_kind[static_cast<size_t>(ne)] != kind) continue;
                    if (kind == 1 && det_tags[static_cast<size_t>(ne)] != pol) continue;
                    edge_chain_id[static_cast<size_t>(ne)] = cid;
                    stack.push_back(ne);
                }
            }
        }
        chains.push_back(std::move(cp));
    }

    // 2. Populate DynamicTriMesh
    DynamicTriMesh mesh;
    mesh.pos = ref_verts;
    mesh.v_alive.assign(static_cast<size_t>(vert_count), 1);
    mesh.v_feat.assign(static_cast<size_t>(vert_count), 0);
    mesh.v_chain.assign(static_cast<size_t>(vert_count), -1);
    mesh.v_ref_tri.resize(static_cast<size_t>(vert_count), -1);
    for (int32_t vi = 0; vi < vert_count; ++vi) {
        mesh.v_ref_tri[static_cast<size_t>(vi)] = local_proj.seed_tri_for_input_vert(vi);
    }
    mesh.v_tris.resize(static_cast<size_t>(vert_count));

    for (int32_t ei = 0; ei < n_det_e; ++ei) {
        const int32_t cid = edge_chain_id[static_cast<size_t>(ei)];
        if (cid < 0) continue;
        const uint8_t kind = edge_feat_kind[static_cast<size_t>(ei)];
        const uint8_t fval = (kind == 2) ? 3 : 1;
        const int32_t u = det_edges_2[static_cast<size_t>(ei) * 2 + 0];
        const int32_t v = det_edges_2[static_cast<size_t>(ei) * 2 + 1];
        if (!vert_is_corner[static_cast<size_t>(u)]) {
            mesh.v_feat[static_cast<size_t>(u)] = fval;
            mesh.v_chain[static_cast<size_t>(u)] = cid;
        }
        if (!vert_is_corner[static_cast<size_t>(v)]) {
            mesh.v_feat[static_cast<size_t>(v)] = fval;
            mesh.v_chain[static_cast<size_t>(v)] = cid;
        }
    }
    for (int32_t vi = 0; vi < vert_count; ++vi) {
        if (vert_is_corner[static_cast<size_t>(vi)]) {
            mesh.v_feat[static_cast<size_t>(vi)] = 2;
            mesh.v_chain[static_cast<size_t>(vi)] = -2 - vi; // unique corner tag prevents ever merging corners
        }
    }

    for (int32_t ti = 0; ti < tri_count; ++ti) {
        const int32_t a = ref_tris[static_cast<size_t>(ti) * 3 + 0];
        const int32_t b = ref_tris[static_cast<size_t>(ti) * 3 + 1];
        const int32_t c = ref_tris[static_cast<size_t>(ti) * 3 + 2];
        if (a != b && b != c && a != c) {
            mesh.add_tri(a, b, c);
        }
    }

    std::vector<std::pair<int32_t, int32_t>> cur_edges;
    std::vector<int32_t> shared_tris;

    // 3. Botsch-Kobbelt Feature-Aligned Isotropic Remeshing iterations
    for (int32_t it = 0; it < iters; ++it) {
        // --- 3A. Split edges > 4/3 * L ---
        mesh.collect_unique_edges(cur_edges);
        std::vector<std::pair<float, std::pair<int32_t, int32_t>>> split_cands;
        split_cands.reserve(cur_edges.size());
        for (const auto &ep : cur_edges) {
            if (!mesh.v_alive[ep.first] || !mesh.v_alive[ep.second]) continue;
            const float el = length(mesh.pos[ep.first] - mesh.pos[ep.second]);
            if (el > L_hi) {
                split_cands.push_back({el, ep});
            }
        }
        std::sort(split_cands.begin(), split_cands.end(), [](const auto &a, const auto &b) {
            return a.first > b.first;
        });

        int32_t alive_v_count = static_cast<int32_t>(std::count(mesh.v_alive.begin(), mesh.v_alive.end(), uint8_t{1}));
        for (const auto &sc : split_cands) {
            if (alive_v_count >= vert_cap) break;
            const int32_t u = sc.second.first;
            const int32_t v = sc.second.second;
            if (!mesh.v_alive[u] || !mesh.v_alive[v]) continue;
            mesh.get_shared_tris(u, v, shared_tris);
            if (shared_tris.empty() || shared_tris.size() > 2u) continue;

            // Only inherit feature chain if the edge itself lies along a chain (not bridging between two chains!)
            int32_t new_chain = -1;
            uint8_t new_feat = 0;
            const int32_t cu = mesh.v_chain[u];
            const int32_t cv = mesh.v_chain[v];
            if (cu >= 0 && cu == cv) {
                new_chain = cu;
                new_feat = chains[static_cast<size_t>(cu)].is_crease ? 1 : 3;
            } else if ((cu >= 0 && mesh.v_feat[v] == 2) || (cv >= 0 && mesh.v_feat[u] == 2)) {
                // Edge from chain vertex to corner: verify reference polyline contains segment near midpoint
                const int32_t cand_cid = (cu >= 0) ? cu : cv;
                if (cand_cid >= 0 && cand_cid < static_cast<int32_t>(chains.size())) {
                    const Vec3 mid = (mesh.pos[u] + mesh.pos[v]) * 0.5f;
                    const Vec3 q = chains[static_cast<size_t>(cand_cid)].closest_point(mid);
                    if (length(q - mid) < 0.25f * length(mesh.pos[u] - mesh.pos[v])) {
                        new_chain = cand_cid;
                        new_feat = chains[static_cast<size_t>(cand_cid)].is_crease ? 1 : 3;
                    }
                }
            }

            const Vec3 raw_mid = (mesh.pos[u] + mesh.pos[v]) * 0.5f;
            const float el_uv = length(mesh.pos[u] - mesh.pos[v]);
            Vec3 mid_p = raw_mid;
            int32_t mid_ref_tri = (mesh.v_ref_tri[u] >= 0) ? mesh.v_ref_tri[u] : mesh.v_ref_tri[v];
            if (new_chain >= 0) {
                mid_p = chains[static_cast<size_t>(new_chain)].closest_point(mid_p);
            } else {
                Vec3 hn{0, 0, 0};
                for (int32_t ti : shared_tris) hn += mesh.tri_normal(ti);
                hn = normalize_safe(hn, {0, 0, 1});
                if (mid_ref_tri >= 0) {
                    int32_t best_t = mid_ref_tri;
                    mid_p = local_proj.project_local(mid_p, mid_ref_tri, std::max(1.5f * el_uv, 2.2f * L), hn, true, best_t);
                    mid_ref_tri = best_t;
                } else {
                    mid_p = bvh.closest_point(mid_p, hn, true);
                }
            }
            // Never let projection snap a split midpoint right onto either endpoint (prevents sub-mm sliver edges!)
            if (length(mid_p - mesh.pos[u]) < 0.15f * el_uv || length(mid_p - mesh.pos[v]) < 0.15f * el_uv) {
                mid_p = raw_mid;
            }

            const int32_t m_idx = mesh.add_vert(mid_p, new_feat, new_chain, mid_ref_tri);
            ++alive_v_count;
            std::vector<int32_t> old_tris = shared_tris;
            for (int32_t ti : old_tris) {
                const auto t = mesh.tris[static_cast<size_t>(ti)];
                const int32_t opp = mesh.opposite_vert(ti, u, v);
                if (opp < 0) continue;
                int32_t iu = 0, iv = 1;
                for (int k = 0; k < 3; ++k) {
                    if (t.v[k] == u) iu = k;
                    if (t.v[k] == v) iv = k;
                }
                mesh.remove_tri(ti);
                if ((iu + 1) % 3 == iv) {
                    // winding: u -> v -> opp
                    mesh.add_tri(u, m_idx, opp);
                    mesh.add_tri(m_idx, v, opp);
                } else {
                    // winding: v -> u -> opp
                    mesh.add_tri(v, m_idx, opp);
                    mesh.add_tri(m_idx, u, opp);
                }
            }
        }

        // --- 3B. Collapse edges < 4/5 * L (shortest-first, topology & crease protected) ---
        mesh.collect_unique_edges(cur_edges);
        std::vector<std::pair<float, std::pair<int32_t, int32_t>>> col_cands;
        col_cands.reserve(cur_edges.size());
        for (const auto &ep : cur_edges) {
            const float el = length(mesh.pos[ep.first] - mesh.pos[ep.second]);
            if (el < L_lo) {
                col_cands.push_back({el, ep});
            }
        }
        std::sort(col_cands.begin(), col_cands.end(), [](const auto &a, const auto &b) {
            return a.first < b.first;
        });

        for (const auto &cc : col_cands) {
            int32_t u = cc.second.first;
            int32_t v = cc.second.second;
            if (!mesh.v_alive[u] || !mesh.v_alive[v]) continue;
            const float cur_el = length(mesh.pos[u] - mesh.pos[v]);
            if (cur_el >= L_lo) continue;

            mesh.get_shared_tris(u, v, shared_tris);
            if (shared_tris.empty() || shared_tris.size() > 2u) continue;

            const uint8_t fu = mesh.v_feat[u];
            const uint8_t fv = mesh.v_feat[v];
            const int32_t cu = mesh.v_chain[u];
            const int32_t cv = mesh.v_chain[v];

            const bool is_sliver_edge = (cur_el < 0.0015f);

            // Never merge two corners or two different feature chains (preserves tight knife pleats!),
            // except collapsing degenerate sub-1.5mm slivers where both endpoints aren't distinct corners.
            if (fu == 2 && fv == 2) continue;
            if (!is_sliver_edge && fu > 0 && fv > 0 && cu != cv && fu != 2 && fv != 2) continue;
            if (shared_tris.size() == 2u && mesh.is_boundary_vert(u) && mesh.is_boundary_vert(v)) continue;

            // Choose surviving vertex `keep` and removed vertex `kill`, plus target position `new_pos`
            int32_t keep = u;
            int32_t kill = v;
            Vec3 new_pos = (mesh.pos[u] + mesh.pos[v]) * 0.5f;
            int32_t new_ref_tri = (mesh.v_ref_tri[u] >= 0) ? mesh.v_ref_tri[u] : mesh.v_ref_tri[v];
            if (fu == 2) {
                keep = u; kill = v; new_pos = mesh.pos[u]; new_ref_tri = mesh.v_ref_tri[u];
            } else if (fv == 2) {
                keep = v; kill = u; new_pos = mesh.pos[v]; new_ref_tri = mesh.v_ref_tri[v];
            } else if (fu > 0 && fv == 0) {
                keep = u; kill = v; new_pos = mesh.pos[u]; new_ref_tri = mesh.v_ref_tri[u];
            } else if (fv > 0 && fu == 0) {
                keep = v; kill = u; new_pos = mesh.pos[v]; new_ref_tri = mesh.v_ref_tri[v];
            } else if (fu > 0 && fv > 0 && cu == cv && cu >= 0) {
                new_pos = chains[static_cast<size_t>(cu)].closest_point(new_pos);
            } else if (is_sliver_edge && fu > 0 && fv > 0) {
                keep = (fu >= fv) ? u : v;
                kill = (keep == u) ? v : u;
                new_pos = mesh.pos[keep];
                new_ref_tri = mesh.v_ref_tri[keep];
            } else {
                Vec3 hn{0, 0, 0};
                for (int32_t ti : shared_tris) hn += mesh.tri_normal(ti);
                hn = normalize_safe(hn, {0, 0, 1});
                if (new_ref_tri >= 0) {
                    int32_t best_t = new_ref_tri;
                    new_pos = local_proj.project_local(new_pos, new_ref_tri, std::max(1.5f * cur_el, 2.0f * L), hn, true, best_t);
                    new_ref_tri = best_t;
                } else {
                    new_pos = bvh.closest_point(new_pos, hn, true);
                }
            }

            // Protect un-tagged sharp fold ridges from collapsing away (prevents erasing narrow pleated folds!)
            if (!is_sliver_edge && cur_el > 0.08f * L) {
                if (shared_tris.size() == 2u && fu == 0 && fv == 0) {
                    const Vec3 nt0 = mesh.tri_normal(shared_tris[0]);
                    const Vec3 nt1 = mesh.tri_normal(shared_tris[1]);
                    if (dot(nt0, nt1) < -0.75f) {
                        continue;
                    }
                }
                if (mesh.v_feat[static_cast<size_t>(kill)] == 0) {
                    bool kill_on_sharp_ridge = false;
                    const auto &ktris = mesh.v_tris[static_cast<size_t>(kill)];
                    for (size_t a_i = 0; a_i < ktris.size() && !kill_on_sharp_ridge; ++a_i) {
                        const int32_t ta = ktris[a_i];
                        if (!mesh.tris[static_cast<size_t>(ta)].alive) continue;
                        const Vec3 na = mesh.tri_normal(ta);
                        for (size_t b_i = a_i + 1; b_i < ktris.size(); ++b_i) {
                            const int32_t tb = ktris[b_i];
                            if (!mesh.tris[static_cast<size_t>(tb)].alive) continue;
                            if (dot(na, mesh.tri_normal(tb)) < -0.50f) {
                                kill_on_sharp_ridge = true;
                                break;
                            }
                        }
                    }
                    if (kill_on_sharp_ridge) {
                        continue;
                    }
                }
            }

            // If edge ends include a corner + different chain, only collapse if short non-feature interior or same-chain
            if (!is_sliver_edge && ((fu == 2 && fv > 0 && fv != 2) || (fv == 2 && fu > 0 && fu != 2))) {
                const int32_t ch = (fu == 2) ? cv : cu;
                if (ch >= 0 && ch < static_cast<int32_t>(chains.size())) {
                    const Vec3 mid = (mesh.pos[u] + mesh.pos[v]) * 0.5f;
                    if (length(chains[static_cast<size_t>(ch)].closest_point(mid) - mid) > 0.35f * cur_el) {
                        continue;
                    }
                }
            }

            // Prevent creating edges much longer than L_hi (never block collapsing a sliver if edge does not lengthen)
            bool too_long = false;
            for (int32_t ti : mesh.v_tris[static_cast<size_t>(kill)]) {
                if (!mesh.tris[static_cast<size_t>(ti)].alive) continue;
                const auto &t = mesh.tris[static_cast<size_t>(ti)];
                for (int k = 0; k < 3; ++k) {
                    const int32_t ov = t.v[k];
                    if (ov != kill && ov != keep) {
                        const float new_len = length(mesh.pos[ov] - new_pos);
                        const float old_len = length(mesh.pos[ov] - mesh.pos[kill]);
                        if (new_len > L_hi * 1.15f && new_len > old_len * 1.02f) {
                            too_long = true;
                            break;
                        }
                    }
                }
                if (too_long) break;
            }
            if (too_long) continue;

            // Topological Link Condition: N(u) intersect N(v) == opposite vertices of shared_tris
            std::vector<int32_t> nu, nv;
            for (int32_t ti : mesh.v_tris[static_cast<size_t>(u)]) {
                if (!mesh.tris[static_cast<size_t>(ti)].alive) continue;
                for (int k = 0; k < 3; ++k) if (mesh.tris[ti].v[k] != u) nu.push_back(mesh.tris[ti].v[k]);
            }
            for (int32_t ti : mesh.v_tris[static_cast<size_t>(v)]) {
                if (!mesh.tris[static_cast<size_t>(ti)].alive) continue;
                for (int k = 0; k < 3; ++k) if (mesh.tris[ti].v[k] != v) nv.push_back(mesh.tris[ti].v[k]);
            }
            std::sort(nu.begin(), nu.end());
            nu.erase(std::unique(nu.begin(), nu.end()), nu.end());
            std::sort(nv.begin(), nv.end());
            nv.erase(std::unique(nv.begin(), nv.end()), nv.end());
            std::vector<int32_t> common;
            std::set_intersection(nu.begin(), nu.end(), nv.begin(), nv.end(), std::back_inserter(common));
            if (common.size() != shared_tris.size()) continue;
            bool match_opps = true;
            for (int32_t w : common) {
                bool found = false;
                for (int32_t ti : shared_tris) {
                    if (mesh.opposite_vert(ti, u, v) == w) { found = true; break; }
                }
                if (!found) { match_opps = false; break; }
            }
            if (!match_opps) continue;

            // Normal-flip & degeneracy check on all surviving incident triangles
            bool bad_tri = false;
            auto check_move = [&](int32_t v_check) {
                for (int32_t ti : mesh.v_tris[static_cast<size_t>(v_check)]) {
                    if (!mesh.tris[static_cast<size_t>(ti)].alive) continue;
                    if (std::find(shared_tris.begin(), shared_tris.end(), ti) != shared_tris.end()) continue;
                    const auto &t = mesh.tris[static_cast<size_t>(ti)];
                    const Vec3 old_n = mesh.tri_normal(ti);
                    Vec3 p[3] = {mesh.pos[t.v[0]], mesh.pos[t.v[1]], mesh.pos[t.v[2]]};
                    for (int k = 0; k < 3; ++k) {
                        if (t.v[k] == u || t.v[k] == v) p[k] = new_pos;
                    }
                    const Vec3 cr = cross(p[1] - p[0], p[2] - p[0]);
                    const float crl = length(cr);
                    if (crl < 1e-10f || dot(cr / crl, old_n) < 0.35f) {
                        bad_tri = true;
                        break;
                    }
                }
            };
            check_move(keep);
            if (!bad_tri) check_move(kill);
            if (bad_tri) continue;

            // Perform collapse: remove shared_tris, rewrite `kill` -> `keep`, mark `kill` dead
            std::vector<int32_t> kill_tris = mesh.v_tris[static_cast<size_t>(kill)];
            for (int32_t ti : shared_tris) {
                mesh.remove_tri(ti);
            }
            for (int32_t ti : kill_tris) {
                if (!mesh.tris[static_cast<size_t>(ti)].alive) continue;
                auto &t = mesh.tris[static_cast<size_t>(ti)];
                for (int k = 0; k < 3; ++k) {
                    if (t.v[k] == kill) t.v[k] = keep;
                }
                if (std::find(mesh.v_tris[static_cast<size_t>(keep)].begin(),
                              mesh.v_tris[static_cast<size_t>(keep)].end(), ti) ==
                    mesh.v_tris[static_cast<size_t>(keep)].end()) {
                    mesh.v_tris[static_cast<size_t>(keep)].push_back(ti);
                }
            }
            mesh.v_tris[static_cast<size_t>(kill)].clear();
            mesh.v_alive[static_cast<size_t>(kill)] = 0;
            mesh.pos[static_cast<size_t>(keep)] = new_pos;
            mesh.v_ref_tri[static_cast<size_t>(keep)] = new_ref_tri;
        }

        // --- 3C. Valence-6 Edge Flipping on interior non-crease edges ---
        mesh.collect_unique_edges(cur_edges);
        for (const auto &ep : cur_edges) {
            const int32_t u = ep.first;
            const int32_t v = ep.second;
            if (!mesh.v_alive[u] || !mesh.v_alive[v]) continue;
            // Never flip a crease edge!
            if (mesh.v_chain[u] >= 0 && mesh.v_chain[u] == mesh.v_chain[v]) continue;
            if ((mesh.v_feat[u] == 2 && mesh.v_chain[v] >= 0) || (mesh.v_feat[v] == 2 && mesh.v_chain[u] >= 0)) {
                // Might be a crease-to-corner edge: guard by dihedral angle below anyway
            }

            mesh.get_shared_tris(u, v, shared_tris);
            if (shared_tris.size() != 2u) continue;
            const int32_t t0 = shared_tris[0];
            const int32_t t1 = shared_tris[1];
            const Vec3 n0 = mesh.tri_normal(t0);
            const Vec3 n1 = mesh.tri_normal(t1);
            if (dot(n0, n1) < 0.82f) continue; // Do not flip across folded/curved ridges (> ~35 deg)

            const int32_t c = mesh.opposite_vert(t0, u, v);
            const int32_t d = mesh.opposite_vert(t1, u, v);
            if (c < 0 || d < 0 || c == d || mesh.has_edge(c, d)) continue;

            auto target_val = [&](int32_t vi) -> int32_t {
                return (mesh.v_feat[vi] > 0 || mesh.is_boundary_vert(vi)) ? 4 : 6;
            };
            const int32_t vu = mesh.valence(u);
            const int32_t vv = mesh.valence(v);
            const int32_t vc = mesh.valence(c);
            const int32_t vd = mesh.valence(d);
            const int32_t dev_before =
                std::abs(vu - target_val(u)) + std::abs(vv - target_val(v)) +
                std::abs(vc - target_val(c)) + std::abs(vd - target_val(d));
            const int32_t dev_after =
                std::abs((vu - 1) - target_val(u)) + std::abs((vv - 1) - target_val(v)) +
                std::abs((vc + 1) - target_val(c)) + std::abs((vd + 1) - target_val(d));
            if (dev_after >= dev_before) continue;

            // Preserve triangle winding order of t0: find order around t0 (u->v->c vs v->u->c)
            const auto &st0 = mesh.tris[static_cast<size_t>(t0)];
            int iu = 0, iv = 1;
            for (int k = 0; k < 3; ++k) {
                if (st0.v[k] == u) iu = k;
                if (st0.v[k] == v) iv = k;
            }
            const bool uv_order = ((iu + 1) % 3 == iv);
            // If t0 is (u, v, c), t1 must be (v, u, d); flipped tris are (c, u, d) and (c, d, v)
            const int32_t f0[3] = {uv_order ? c : d, u, uv_order ? d : c};
            const int32_t f1[3] = {uv_order ? c : d, uv_order ? d : c, v};
            const Vec3 cr0 = cross(mesh.pos[f0[1]] - mesh.pos[f0[0]], mesh.pos[f0[2]] - mesh.pos[f0[0]]);
            const Vec3 cr1 = cross(mesh.pos[f1[1]] - mesh.pos[f1[0]], mesh.pos[f1[2]] - mesh.pos[f1[0]]);
            const float l0 = length(cr0);
            const float l1 = length(cr1);
            if (l0 < 1e-10f || l1 < 1e-10f) continue;
            const Vec3 fn0 = cr0 / l0;
            const Vec3 fn1 = cr1 / l1;
            const Vec3 n_ref = normalize_safe(n0 + n1, n0);
            if (dot(fn0, n_ref) < 0.55f || dot(fn1, n_ref) < 0.55f) continue;

            mesh.remove_tri(t0);
            mesh.remove_tri(t1);
            mesh.add_tri(f0[0], f0[1], f0[2]);
            mesh.add_tri(f1[0], f1[1], f1[2]);
        }

        // --- 3D. Tangential Uniform Relaxation + Surface/Curve Local Geodesic Projection ---
        const int32_t n_cur_v = static_cast<int32_t>(mesh.pos.size());
        std::vector<Vec3> next_pos = mesh.pos;
        std::vector<int32_t> next_ref_tri = mesh.v_ref_tri;
        std::vector<Vec3> v_norm(static_cast<size_t>(n_cur_v), {0, 0, 1});
        for (int32_t vi = 0; vi < n_cur_v; ++vi) {
            if (!mesh.v_alive[static_cast<size_t>(vi)]) continue;
            Vec3 ns{0, 0, 0};
            for (int32_t ti : mesh.v_tris[static_cast<size_t>(vi)]) {
                if (!mesh.tris[static_cast<size_t>(ti)].alive) continue;
                ns += mesh.tri_normal(ti) * mesh.tri_area(ti);
            }
            v_norm[static_cast<size_t>(vi)] = normalize_safe(ns, {0, 0, 1});
        }

        for (int32_t vi = 0; vi < n_cur_v; ++vi) {
            if (!mesh.v_alive[static_cast<size_t>(vi)]) continue;
            const uint8_t ft = mesh.v_feat[static_cast<size_t>(vi)];
            if (ft == 2) continue; // Corner stays pinned

            if ((ft == 1 || ft == 3) && mesh.v_chain[static_cast<size_t>(vi)] >= 0) {
                const int32_t cid = mesh.v_chain[static_cast<size_t>(vi)];
                // Collect same-chain neighbors (or corner neighbors) for 1D uniform spacing
                std::vector<int32_t> curve_nbs;
                for (int32_t ti : mesh.v_tris[static_cast<size_t>(vi)]) {
                    if (!mesh.tris[static_cast<size_t>(ti)].alive) continue;
                    const auto &t = mesh.tris[static_cast<size_t>(ti)];
                    for (int k = 0; k < 3; ++k) {
                        const int32_t nb = t.v[k];
                        if (nb == vi) continue;
                        if ((mesh.v_chain[nb] == cid || mesh.v_feat[nb] == 2) &&
                            std::find(curve_nbs.begin(), curve_nbs.end(), nb) == curve_nbs.end()) {
                            // Ensure curve_nb is directly connected via edge and if corner, lies on chain
                            if (mesh.v_chain[nb] == cid ||
                                length(chains[static_cast<size_t>(cid)].closest_point(mesh.pos[nb]) - mesh.pos[nb]) < 0.002f) {
                                curve_nbs.push_back(nb);
                            }
                        }
                    }
                }
                if (curve_nbs.size() == 2u) {
                    const Vec3 mid = (mesh.pos[curve_nbs[0]] + mesh.pos[curve_nbs[1]]) * 0.5f;
                    const Vec3 cand = mesh.pos[vi] + (mid - mesh.pos[vi]) * 0.45f;
                    next_pos[static_cast<size_t>(vi)] = chains[static_cast<size_t>(cid)].closest_point(cand);
                }
                continue;
            }

            if (ft == 0 && !mesh.is_boundary_vert(vi)) {
                // Area-weighted 1-ring centroid + tangential relaxation + BVH projection
                std::vector<int32_t> ring;
                for (int32_t ti : mesh.v_tris[static_cast<size_t>(vi)]) {
                    if (!mesh.tris[static_cast<size_t>(ti)].alive) continue;
                    const auto &t = mesh.tris[static_cast<size_t>(ti)];
                    for (int k = 0; k < 3; ++k) {
                        if (t.v[k] != vi && std::find(ring.begin(), ring.end(), t.v[k]) == ring.end()) {
                            ring.push_back(t.v[k]);
                        }
                    }
                }
                if (ring.empty()) continue;
                Vec3 g{0, 0, 0};
                float w_sum = 0.0f;
                for (int32_t nb : ring) {
                    float a_nb = 0.0f;
                    for (int32_t ti : mesh.v_tris[static_cast<size_t>(nb)]) {
                        if (mesh.tris[static_cast<size_t>(ti)].alive) a_nb += mesh.tri_area(ti);
                    }
                    const float w = std::max(1e-7f, a_nb);
                    g += mesh.pos[static_cast<size_t>(nb)] * w;
                    w_sum += w;
                }
                g = g * (1.0f / std::max(1e-10f, w_sum));
                const Vec3 disp = g - mesh.pos[static_cast<size_t>(vi)];
                const Vec3 &nv = v_norm[static_cast<size_t>(vi)];
                const Vec3 tang_disp = disp - nv * dot(disp, nv);
                const Vec3 cand = mesh.pos[static_cast<size_t>(vi)] + tang_disp * 0.60f;
                const int32_t seed_t = mesh.v_ref_tri[static_cast<size_t>(vi)];
                if (seed_t >= 0) {
                    int32_t best_t = seed_t;
                    const float step_r = std::max(length(tang_disp) * 1.6f + 0.5f * L, 2.0f * L);
                    next_pos[static_cast<size_t>(vi)] = local_proj.project_local(cand, seed_t, step_r, nv, true, best_t);
                    next_ref_tri[static_cast<size_t>(vi)] = best_t;
                } else {
                    next_pos[static_cast<size_t>(vi)] = bvh.closest_point(cand, nv, true);
                }
            }
        }

        // Apply relaxed positions safely per vertex (reject any inverted triangle)
        for (int32_t vi = 0; vi < n_cur_v; ++vi) {
            if (!mesh.v_alive[static_cast<size_t>(vi)]) continue;
            const Vec3 &np = next_pos[static_cast<size_t>(vi)];
            if (length_sq(np - mesh.pos[static_cast<size_t>(vi)]) <= 1e-16f) continue;
            const Vec3 old_p = mesh.pos[static_cast<size_t>(vi)];
            bool ok = true;
            for (int32_t ti : mesh.v_tris[static_cast<size_t>(vi)]) {
                if (!mesh.tris[static_cast<size_t>(ti)].alive) continue;
                const auto &t = mesh.tris[static_cast<size_t>(ti)];
                const Vec3 old_n = mesh.tri_normal(ti);
                Vec3 p[3] = {mesh.pos[t.v[0]], mesh.pos[t.v[1]], mesh.pos[t.v[2]]};
                for (int k = 0; k < 3; ++k) {
                    if (t.v[k] == vi) {
                        p[k] = np;
                    } else {
                        const float old_el = length(mesh.pos[t.v[k]] - old_p);
                        const float new_el = length(mesh.pos[t.v[k]] - np);
                        const float min_guard = std::min(old_el * 0.50f, 0.0020f);
                        if (new_el < min_guard) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (!ok) break;
                const Vec3 cr = cross(p[1] - p[0], p[2] - p[0]);
                const float crl = length(cr);
                if (crl < 1e-10f || dot(cr / crl, old_n) < 0.35f) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                mesh.pos[static_cast<size_t>(vi)] = np;
                mesh.v_ref_tri[static_cast<size_t>(vi)] = next_ref_tri[static_cast<size_t>(vi)];
            } else {
                mesh.pos[static_cast<size_t>(vi)] = old_p;
            }
        }
    }

    // 4. Compact alive vertices & valid triangles
    const int32_t n_raw_out = static_cast<int32_t>(mesh.pos.size());
    std::vector<int32_t> remap(static_cast<size_t>(n_raw_out), -1);
    std::vector<Vec3> compact_verts;
    std::vector<uint8_t> compact_feat;
    std::vector<int32_t> compact_chain;
    compact_verts.reserve(static_cast<size_t>(n_raw_out));

    // Mark vertices referenced by alive non-degenerate triangles
    std::vector<uint8_t> vert_used(static_cast<size_t>(n_raw_out), 0);
    std::vector<int32_t> alive_tri_ids;
    alive_tri_ids.reserve(mesh.tris.size());
    for (int32_t ti = 0; ti < static_cast<int32_t>(mesh.tris.size()); ++ti) {
        const auto &t = mesh.tris[static_cast<size_t>(ti)];
        if (!t.alive) continue;
        if (!mesh.v_alive[t.v[0]] || !mesh.v_alive[t.v[1]] || !mesh.v_alive[t.v[2]]) continue;
        if (t.v[0] == t.v[1] || t.v[1] == t.v[2] || t.v[0] == t.v[2]) continue;
        if (mesh.tri_area(ti) < 1e-10f) continue;
        vert_used[t.v[0]] = 1;
        vert_used[t.v[1]] = 1;
        vert_used[t.v[2]] = 1;
        alive_tri_ids.push_back(ti);
    }

    for (int32_t vi = 0; vi < n_raw_out; ++vi) {
        if (!mesh.v_alive[static_cast<size_t>(vi)] || !vert_used[static_cast<size_t>(vi)]) continue;
        remap[static_cast<size_t>(vi)] = static_cast<int32_t>(compact_verts.size());
        compact_verts.push_back(mesh.pos[static_cast<size_t>(vi)]);
        compact_feat.push_back(mesh.v_feat[static_cast<size_t>(vi)]);
        compact_chain.push_back(mesh.v_chain[static_cast<size_t>(vi)]);
    }

    const int32_t n_cv = static_cast<int32_t>(compact_verts.size());
    const int32_t n_ct = static_cast<int32_t>(alive_tri_ids.size());
    std::vector<int32_t> compact_tris;
    compact_tris.reserve(static_cast<size_t>(n_ct) * 3u);
    for (int32_t ti : alive_tri_ids) {
        const auto &t = mesh.tris[static_cast<size_t>(ti)];
        compact_tris.push_back(remap[t.v[0]]);
        compact_tris.push_back(remap[t.v[1]]);
        compact_tris.push_back(remap[t.v[2]]);
    }

    // 5. Final multi-scale crease detection on the uniform virtual mesh merged with inherited crease chains
    detect_multiscale_creases(
        compact_verts.data(),
        n_cv,
        compact_tris.data(),
        n_ct,
        L * std::max(0.5f, params.crease_detect_scale),
        params.crease_angle_deg,
        std::max(1, params.min_chain_edges),
        result.edges,
        result.edge_tags,
        result.edge_fold_angles
    );

    // Ensure every edge lying cleanly along an inherited crease chain preserves its mountain/valley tag
    const int32_t n_out_e = static_cast<int32_t>(result.edge_tags.size());
    for (int32_t ei = 0; ei < n_out_e; ++ei) {
        const int32_t a = result.edges[static_cast<size_t>(ei) * 2 + 0];
        const int32_t b = result.edges[static_cast<size_t>(ei) * 2 + 1];
        if (result.edge_tags[static_cast<size_t>(ei)] == 0) {
            const int32_t ca = compact_chain[static_cast<size_t>(a)];
            const int32_t cb = compact_chain[static_cast<size_t>(b)];
            int32_t match_cid = -1;
            if (ca >= 0 && ca == cb && chains[static_cast<size_t>(ca)].is_crease) {
                match_cid = ca;
            } else if ((ca >= 0 && compact_feat[static_cast<size_t>(b)] == 2) ||
                       (cb >= 0 && compact_feat[static_cast<size_t>(a)] == 2)) {
                const int32_t cid = (ca >= 0) ? ca : cb;
                if (cid >= 0 && cid < static_cast<int32_t>(chains.size()) && chains[static_cast<size_t>(cid)].is_crease) {
                    const Vec3 mid = (compact_verts[static_cast<size_t>(a)] + compact_verts[static_cast<size_t>(b)]) * 0.5f;
                    const float el = length(compact_verts[static_cast<size_t>(a)] - compact_verts[static_cast<size_t>(b)]);
                    if (length(chains[static_cast<size_t>(cid)].closest_point(mid) - mid) < 0.25f * el) {
                        match_cid = cid;
                    }
                }
            }
            if (match_cid >= 0 && std::abs(result.edge_fold_angles[static_cast<size_t>(ei)]) > 0.20f) {
                result.edge_tags[static_cast<size_t>(ei)] = chains[static_cast<size_t>(match_cid)].polarity;
            }
        }
    }

    // 6. Populate verts_xyz, tris, and uniformity + projection accuracy statistics
    result.verts_xyz.resize(static_cast<size_t>(n_cv) * 3u);
    float max_proj = 0.0f;
    for (int32_t vi = 0; vi < n_cv; ++vi) {
        const Vec3 &p = compact_verts[static_cast<size_t>(vi)];
        result.verts_xyz[static_cast<size_t>(vi) * 3 + 0] = p.x;
        result.verts_xyz[static_cast<size_t>(vi) * 3 + 1] = p.y;
        result.verts_xyz[static_cast<size_t>(vi) * 3 + 2] = p.z;
        float dist = 0.0f;
        bvh.closest_point(p, {0, 0, 1}, false, &dist);
        max_proj = std::max(max_proj, dist);
    }
    result.tris = std::move(compact_tris);

    std::vector<float> elens;
    elens.reserve(static_cast<size_t>(n_out_e));
    int32_t m_cnt = 0, v_cnt = 0, p_cnt = 0;
    for (int32_t ei = 0; ei < n_out_e; ++ei) {
        const int32_t a = result.edges[static_cast<size_t>(ei) * 2 + 0];
        const int32_t b = result.edges[static_cast<size_t>(ei) * 2 + 1];
        elens.push_back(length(compact_verts[static_cast<size_t>(a)] - compact_verts[static_cast<size_t>(b)]));
        if (result.edge_tags[static_cast<size_t>(ei)] > 0) ++m_cnt;
        else if (result.edge_tags[static_cast<size_t>(ei)] < 0) ++v_cnt;
        else ++p_cnt;
    }
    std::sort(elens.begin(), elens.end());

    std::vector<float> ars;
    ars.reserve(static_cast<size_t>(n_ct));
    for (int32_t ti = 0; ti < n_ct; ++ti) {
        const Vec3 &pa = compact_verts[static_cast<size_t>(result.tris[static_cast<size_t>(ti) * 3 + 0])];
        const Vec3 &pb = compact_verts[static_cast<size_t>(result.tris[static_cast<size_t>(ti) * 3 + 1])];
        const Vec3 &pc = compact_verts[static_cast<size_t>(result.tris[static_cast<size_t>(ti) * 3 + 2])];
        const float l0 = length(pb - pa);
        const float l1 = length(pc - pb);
        const float l2 = length(pa - pc);
        const float lmax = std::max(l0, std::max(l1, l2));
        const float lmin = std::max(1e-6f, std::min(l0, std::min(l1, l2)));
        ars.push_back(lmax / lmin);
    }
    std::sort(ars.begin(), ars.end());

    result.stats.vert_count = n_cv;
    result.stats.tri_count = n_ct;
    result.stats.edge_count = n_out_e;
    result.stats.mountain_crease_count = m_cnt;
    result.stats.valley_crease_count = v_cnt;
    result.stats.panel_edge_count = p_cnt;
    result.stats.target_spacing = L;
    if (!elens.empty()) {
        result.stats.edge_min = elens.front();
        result.stats.edge_p10 = elens[elens.size() / 10u];
        result.stats.edge_median = elens[elens.size() / 2u];
        result.stats.edge_p90 = elens[(elens.size() * 9u) / 10u];
        result.stats.edge_max = elens.back();
    }
    if (!ars.empty()) {
        result.stats.aspect_ratio_median = ars[ars.size() / 2u];
    }
    result.stats.max_proj_err = max_proj;
    return result;
}

} // namespace xpbd
