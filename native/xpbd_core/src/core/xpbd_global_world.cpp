#include "xpbd_global_world.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace xpbd {

void XPBDGlobalWorld::clear() {
    shared_colliders_.clear();
    rigid_domains_.clear();
    cloth_domains_.clear();
    fbik_colliders_scratch_.clear();
    bone_colliders_scratch_.clear();
    cloth_colliders_scratch_.clear();
    cloth_col_sources_scratch_.clear();
    stats_ = GlobalWorldStats{};
}

void XPBDGlobalWorld::set_coupling_config(const GlobalWorldCouplingConfig &cfg) {
    coupling_ = cfg;
    coupling_.lockstep_substeps = std::clamp(cfg.lockstep_substeps, 1, 16);
    coupling_.cloth_to_body_strength = std::clamp(cfg.cloth_to_body_strength, 0.0f, 1.0f);
}

void XPBDGlobalWorld::set_global_forces(const GlobalWorldForces &forces) {
    forces_ = forces;
    forces_.wind_strength = std::max(0.0f, forces.wind_strength);
    forces_.wind_turbulence = std::max(0.0f, forces.wind_turbulence);
    forces_.wind_frequency = std::max(0.0f, forces.wind_frequency);
}

void XPBDGlobalWorld::set_shared_colliders(const std::vector<ColliderData> &colliders) {
    set_shared_colliders_raw(colliders.data(), static_cast<int32_t>(colliders.size()));
}

void XPBDGlobalWorld::set_shared_colliders_raw(const ColliderData *colliders, int32_t count) {
    if (!colliders || count <= 0) {
        shared_colliders_.clear();
        return;
    }
    shared_colliders_.assign(colliders, colliders + count);
    for (auto &c : shared_colliders_) {
        prepare_collider(c);
    }
}

int32_t XPBDGlobalWorld::attach_rigid_solver(XPBDSolver *solver, const GlobalRigidAttachDesc &desc) {
    if (!solver) {
        return -1;
    }
    for (auto &e : rigid_domains_) {
        if (e.solver == solver) {
            e.desc = desc;
            return e.domain_id;
        }
    }
    RigidDomainEntry entry;
    entry.domain_id = next_domain_id_++;
    entry.solver = solver;
    entry.desc = desc;
    rigid_domains_.push_back(std::move(entry));
    return rigid_domains_.back().domain_id;
}

bool XPBDGlobalWorld::update_rigid_domain(int32_t domain_id, const GlobalRigidAttachDesc &desc) {
    for (auto &e : rigid_domains_) {
        if (e.domain_id == domain_id) {
            e.desc = desc;
            return true;
        }
    }
    return false;
}

bool XPBDGlobalWorld::detach_rigid_solver(XPBDSolver *solver) {
    if (!solver) {
        return false;
    }
    const auto it = std::remove_if(rigid_domains_.begin(), rigid_domains_.end(), [&](const RigidDomainEntry &e) {
        return e.solver == solver;
    });
    if (it == rigid_domains_.end()) {
        return false;
    }
    rigid_domains_.erase(it, rigid_domains_.end());
    return true;
}

bool XPBDGlobalWorld::detach_rigid_domain(int32_t domain_id) {
    const auto it = std::remove_if(rigid_domains_.begin(), rigid_domains_.end(), [&](const RigidDomainEntry &e) {
        return e.domain_id == domain_id;
    });
    if (it == rigid_domains_.end()) {
        return false;
    }
    rigid_domains_.erase(it, rigid_domains_.end());
    return true;
}

int32_t XPBDGlobalWorld::attach_cloth_solver(XPBDClothSolver *solver, const GlobalClothAttachDesc &desc) {
    if (!solver) {
        return -1;
    }
    for (auto &e : cloth_domains_) {
        if (e.solver == solver) {
            e.desc = desc;
            return e.domain_id;
        }
    }
    ClothDomainEntry entry;
    entry.domain_id = next_domain_id_++;
    entry.solver = solver;
    entry.desc = desc;
    cloth_domains_.push_back(std::move(entry));
    return cloth_domains_.back().domain_id;
}

bool XPBDGlobalWorld::update_cloth_domain(int32_t domain_id, const GlobalClothAttachDesc &desc) {
    for (auto &e : cloth_domains_) {
        if (e.domain_id == domain_id) {
            e.desc = desc;
            return true;
        }
    }
    return false;
}

bool XPBDGlobalWorld::detach_cloth_solver(XPBDClothSolver *solver) {
    if (!solver) {
        return false;
    }
    const auto it = std::remove_if(cloth_domains_.begin(), cloth_domains_.end(), [&](const ClothDomainEntry &e) {
        return e.solver == solver;
    });
    if (it == cloth_domains_.end()) {
        return false;
    }
    cloth_domains_.erase(it, cloth_domains_.end());
    return true;
}

bool XPBDGlobalWorld::detach_cloth_domain(int32_t domain_id) {
    const auto it = std::remove_if(cloth_domains_.begin(), cloth_domains_.end(), [&](const ClothDomainEntry &e) {
        return e.domain_id == domain_id;
    });
    if (it == cloth_domains_.end()) {
        return false;
    }
    cloth_domains_.erase(it, cloth_domains_.end());
    return true;
}

void XPBDGlobalWorld::export_rigid_domain_colliders(
    RigidDomainEntry &entry,
    float dt_for_vel,
    uint32_t layer_override,
    std::vector<ColliderData> &out_cols,
    std::vector<CoupledColliderSource> *out_sources
) {
    if (!entry.solver || !entry.desc.enabled) {
        return;
    }
    const RigidBodySoA &b = entry.solver->get_bodies();
    const int32_t n = b.active_count;
    if (n <= 0) {
        return;
    }

    const bool use_fd_vel = (!entry.desc.step_in_world && dt_for_vel > 1e-5f);
    const bool valid_prev = entry.has_prev_export && static_cast<int32_t>(entry.prev_export_pos.size()) == n;
    if (static_cast<int32_t>(entry.prev_export_pos.size()) != n) {
        entry.prev_export_pos.resize(static_cast<size_t>(n), Vec3{0.0f, 0.0f, 0.0f});
    }

    const float r_scale = std::max(0.05f, entry.desc.collider_radius_scale);
    const Vec3 y_up{0.0f, 1.0f, 0.0f};
    const float inv_dt = (dt_for_vel > 1e-5f) ? (1.0f / dt_for_vel) : 0.0f;

    for (int32_t i = 0; i < n; ++i) {
        const Vec3 pos{b.pos_x[i], b.pos_y[i], b.pos_z[i]};
        const Vec3 prev_p = valid_prev ? entry.prev_export_pos[static_cast<size_t>(i)] : pos;
        entry.prev_export_pos[static_cast<size_t>(i)] = pos;

        const bool is_kin = (b.body_mode[i] == static_cast<int32_t>(BodyMode::KINEMATIC));
        if (entry.desc.export_dynamic_only && is_kin) {
            continue;
        }

        const int32_t st = b.shape_type[i];
        ColliderData c{};
        c.pos = pos;
        c.friction = b.friction[i];
        c.restitution = b.restitution[i];
        c.inverted = false;
        c.enabled = true;
        c.collision_layer = (layer_override != 0u)
                                ? layer_override
                                : ((entry.desc.export_collider_layer != 0u) ? entry.desc.export_collider_layer
                                                                            : std::max<uint32_t>(1u, b.collision_layer[i]));

        Vec3 vel{b.vel_x[i], b.vel_y[i], b.vel_z[i]};
        if (use_fd_vel && valid_prev) {
            vel = (pos - prev_p) * inv_dt;
            const float v2 = length_sq(vel);
            constexpr float kMaxVel = 12.0f;
            if (v2 > kMaxVel * kMaxVel) {
                vel *= (kMaxVel / std::sqrt(v2));
            }
        }
        c.vel = vel;

        const Quat qb{b.quat_x[i], b.quat_y[i], b.quat_z[i], b.quat_w[i]};
        if (st == static_cast<int32_t>(BodyShapeType::SHAPE_SPHERE)) {
            const float rad = b.shape_radius[i] * r_scale;
            if (rad <= 1e-4f) {
                continue;
            }
            c.shape_type = ColliderShapeType::COL_SPHERE;
            c.quat = qb;
            c.radius = rad;
        } else if (st == static_cast<int32_t>(BodyShapeType::SHAPE_BOX) ||
                   st == static_cast<int32_t>(BodyShapeType::SHAPE_ROUNDED_BOX)) {
            const Vec3 he{b.box_hx[i] * r_scale, b.box_hy[i] * r_scale, b.box_hz[i] * r_scale};
            if (he.x <= 1e-4f && he.y <= 1e-4f && he.z <= 1e-4f) {
                continue;
            }
            const Quat sq{b.shape_qx[i], b.shape_qy[i], b.shape_qz[i], b.shape_qw[i]};
            c.shape_type = (st == static_cast<int32_t>(BodyShapeType::SHAPE_ROUNDED_BOX))
                               ? ColliderShapeType::COL_ROUNDED_BOX
                               : ColliderShapeType::COL_BOX;
            c.quat = quat_normalize(quat_mul(qb, sq));
            c.half_extents = he;
            c.corner_radius = b.shape_corner_radius[i] * r_scale;
        } else {
            const float rad = b.shape_radius[i] * r_scale;
            if (rad <= 1e-4f) {
                continue;
            }
            const Vec3 ax{b.shape_axis_x[i], b.shape_axis_y[i], b.shape_axis_z[i]};
            c.shape_type = ColliderShapeType::COL_CAPSULE;
            c.quat = quat_normalize(quat_mul(qb, quat_from_to(y_up, ax)));
            c.radius = rad;
            c.half_height = b.shape_half_length[i];
        }

        prepare_collider(c);
        out_cols.push_back(c);
        if (out_sources) {
            out_sources->push_back({entry.solver, i});
        }
    }
    entry.has_prev_export = true;
}

void XPBDGlobalWorld::apply_cloth_to_body_feedback(
    XPBDClothSolver *cloth,
    int32_t coupled_col_offset,
    float feedback_strength,
    float slice_dt
) {
    if (!cloth || feedback_strength <= 1e-5f || slice_dt <= 1e-6f || cloth_col_sources_scratch_.empty()) {
        return;
    }
    const auto &contacts = cloth->get_last_contacts();
    if (contacts.empty()) {
        return;
    }
    const ClothParticleSoA &cp = cloth->get_particles();
    const float inv_dt = 1.0f / slice_dt;
    const float k_fb = std::clamp(feedback_strength, 0.0f, 1.0f);

    for (const ClothContactInfo &ci : contacts) {
        if (ci.collider_idx < coupled_col_offset) {
            continue;
        }
        const size_t src_idx = static_cast<size_t>(ci.collider_idx - coupled_col_offset);
        if (src_idx >= cloth_col_sources_scratch_.size()) {
            continue;
        }
        const CoupledColliderSource &src = cloth_col_sources_scratch_[src_idx];
        if (!src.solver || src.body_idx < 0) {
            continue;
        }
        const RigidBodySoA &rb = src.solver->get_bodies();
        if (src.body_idx >= rb.active_count ||
            rb.body_mode[src.body_idx] == static_cast<int32_t>(BodyMode::KINEMATIC) ||
            rb.inv_mass[src.body_idx] <= 0.0f) {
            continue;
        }
        const int32_t pi = ci.particle_idx;
        if (pi < 0 || pi >= cp.count || cp.inv_mass[pi] <= 0.0f) {
            continue;
        }
        // Damped cloth particle mass reaction onto the dynamic rigid body along -normal
        const float p_mass = std::min(0.05f, 1.0f / cp.inv_mass[pi]);
        const float dv_mag = std::min(1.5f, ci.push_dist * inv_dt);
        const float j_mag = p_mass * dv_mag * k_fb;
        if (j_mag <= 1e-6f) {
            continue;
        }
        const Vec3 impulse = -ci.normal * j_mag;
        const Vec3 hit_p{cp.pos_x[pi], cp.pos_y[pi], cp.pos_z[pi]};
        const Vec3 body_p{rb.pos_x[src.body_idx], rb.pos_y[src.body_idx], rb.pos_z[src.body_idx]};
        src.solver->apply_impulse(src.body_idx, impulse, hit_p - body_p);
    }
}

void XPBDGlobalWorld::step(float delta_time) {
    using clock = std::chrono::steady_clock;
    const auto t_world0 = clock::now();

    stats_ = GlobalWorldStats{};
    stats_.rigid_domain_count = static_cast<int32_t>(rigid_domains_.size());
    stats_.cloth_domain_count = static_cast<int32_t>(cloth_domains_.size());
    stats_.shared_collider_count = static_cast<int32_t>(shared_colliders_.size());

    if (delta_time <= 1e-6f || (rigid_domains_.empty() && cloth_domains_.empty())) {
        return;
    }

    // Apply shared global forces when configured
    if (coupling_.enable_global_forces) {
        for (auto &rd : rigid_domains_) {
            if (!rd.solver || !rd.desc.enabled || !rd.desc.receive_global_forces) {
                continue;
            }
            SimSettings &s = rd.solver->mutable_settings();
            s.gravity = forces_.gravity;
            s.wind_direction = forces_.wind_direction;
            s.wind_strength = forces_.wind_strength;
            s.wind_turbulence = forces_.wind_turbulence;
            s.wind_frequency = forces_.wind_frequency;
        }
        for (auto &cd : cloth_domains_) {
            if (!cd.solver || !cd.desc.enabled || !cd.desc.receive_global_forces) {
                continue;
            }
            ClothSimSettings &cs = cd.solver->mutable_settings();
            cs.gravity = forces_.gravity;
            cs.wind_direction = forces_.wind_direction;
            cs.wind_strength = forces_.wind_strength;
            cs.wind_turbulence = forces_.wind_turbulence;
            cs.wind_frequency = forces_.wind_frequency;
        }
    }

    const int32_t slices = std::clamp(coupling_.lockstep_substeps, 1, 16);
    const float slice_dt = delta_time / static_cast<float>(slices);
    const bool use_slices = (slices > 1);

    for (int32_t sl = 0; sl < slices; ++sl) {
        const float t0 = static_cast<float>(sl) / static_cast<float>(slices);
        const float t1 = static_cast<float>(sl + 1) / static_cast<float>(slices);
        const bool is_first = (sl == 0);

        // -----------------------------------------------------------------
        // Stage 1: FBIK_BODY rigid domains (core character skeleton first)
        // -----------------------------------------------------------------
        const auto tr0 = clock::now();
        for (auto &rd : rigid_domains_) {
            if (!rd.solver || !rd.desc.enabled || rd.desc.kind != GlobalDomainKind::FBIK_BODY) {
                continue;
            }
            if (coupling_.enable_shared_colliders && rd.desc.receive_shared_colliders) {
                rd.solver->set_colliders_raw(shared_colliders_.data(), static_cast<int32_t>(shared_colliders_.size()));
            }
            if (rd.desc.step_in_world) {
                if (!use_slices) {
                    rd.solver->step(delta_time);
                } else {
                    const int32_t sub_per = std::max(1, (rd.solver->get_settings().substeps + slices - 1) / slices);
                    rd.solver->step_coupled_slice(slice_dt, t0, t1, sub_per, is_first);
                }
            }
        }
        const auto tr1 = clock::now();
        stats_.rigid_us += std::chrono::duration<double, std::micro>(tr1 - tr0).count();

        // Export FBIK bodies as live colliders for BONE_PHYSICS chains & CLOTH
        const auto tc0 = clock::now();
        fbik_colliders_scratch_.clear();
        if (coupling_.enable_fbik_to_bone_colliders) {
            for (auto &rd : rigid_domains_) {
                if (!rd.solver || !rd.desc.enabled || rd.desc.kind != GlobalDomainKind::FBIK_BODY) {
                    continue;
                }
                if (rd.desc.export_colliders_to_bone) {
                    export_rigid_domain_colliders(rd, slice_dt, coupling_.fbik_collider_layer, fbik_colliders_scratch_, nullptr);
                }
            }
        }
        const auto tc1 = clock::now();
        stats_.coupling_us += std::chrono::duration<double, std::micro>(tc1 - tc0).count();

        // -----------------------------------------------------------------
        // Stage 2: BONE_PHYSICS & CUSTOM rigid domains
        // -----------------------------------------------------------------
        const auto tr2 = clock::now();
        const bool has_fbik_cols = !fbik_colliders_scratch_.empty();
        if (has_fbik_cols) {
            bone_colliders_scratch_.clear();
            if (coupling_.enable_shared_colliders) {
                bone_colliders_scratch_.insert(bone_colliders_scratch_.end(), shared_colliders_.begin(), shared_colliders_.end());
            }
            bone_colliders_scratch_.insert(bone_colliders_scratch_.end(), fbik_colliders_scratch_.begin(), fbik_colliders_scratch_.end());
        }

        for (auto &rd : rigid_domains_) {
            if (!rd.solver || !rd.desc.enabled || rd.desc.kind == GlobalDomainKind::FBIK_BODY) {
                continue;
            }
            if (coupling_.enable_shared_colliders && rd.desc.receive_shared_colliders) {
                if (has_fbik_cols) {
                    rd.solver->set_colliders_raw(bone_colliders_scratch_.data(), static_cast<int32_t>(bone_colliders_scratch_.size()));
                } else {
                    rd.solver->set_colliders_raw(shared_colliders_.data(), static_cast<int32_t>(shared_colliders_.size()));
                }
            }
            if (rd.desc.step_in_world) {
                if (!use_slices) {
                    rd.solver->step(delta_time);
                } else {
                    const int32_t sub_per = std::max(1, (rd.solver->get_settings().substeps + slices - 1) / slices);
                    rd.solver->step_coupled_slice(slice_dt, t0, t1, sub_per, is_first);
                }
            }
        }
        const auto tr3 = clock::now();
        stats_.rigid_us += std::chrono::duration<double, std::micro>(tr3 - tr2).count();

        // -----------------------------------------------------------------
        // Stage 3: Build coupled collider array & step CLOTH domains
        // -----------------------------------------------------------------
        if (!cloth_domains_.empty()) {
            const auto tc2 = clock::now();
            cloth_colliders_scratch_.clear();
            cloth_col_sources_scratch_.clear();

            if (coupling_.enable_shared_colliders) {
                cloth_colliders_scratch_.insert(
                    cloth_colliders_scratch_.end(), shared_colliders_.begin(), shared_colliders_.end()
                );
            }
            const int32_t coupled_offset = static_cast<int32_t>(cloth_colliders_scratch_.size());

            if (coupling_.enable_body_to_cloth) {
                for (auto &rd : rigid_domains_) {
                    if (!rd.solver || !rd.desc.enabled || !rd.desc.export_colliders_to_cloth) {
                        continue;
                    }
                    export_rigid_domain_colliders(
                        rd, slice_dt, 0u, cloth_colliders_scratch_, &cloth_col_sources_scratch_
                    );
                }
            }
            stats_.coupled_body_collider_count = static_cast<int32_t>(cloth_col_sources_scratch_.size());
            const auto tc3 = clock::now();
            stats_.coupling_us += std::chrono::duration<double, std::micro>(tc3 - tc2).count();

            const auto tcl0 = clock::now();
            for (auto &cd : cloth_domains_) {
                if (!cd.solver || !cd.desc.enabled || !cd.desc.step_in_world) {
                    continue;
                }
                if (cd.desc.receive_shared_colliders || cd.desc.receive_body_colliders) {
                    if (cd.desc.receive_body_colliders && cd.desc.receive_shared_colliders) {
                        cd.solver->set_colliders_raw(
                            cloth_colliders_scratch_.data(), static_cast<int32_t>(cloth_colliders_scratch_.size())
                        );
                    } else if (cd.desc.receive_shared_colliders) {
                        cd.solver->set_colliders_raw(
                            shared_colliders_.data(), static_cast<int32_t>(shared_colliders_.size())
                        );
                    } else if (cd.desc.receive_body_colliders) {
                        const int32_t body_n = static_cast<int32_t>(cloth_colliders_scratch_.size()) - coupled_offset;
                        cd.solver->set_colliders_raw(
                            body_n > 0 ? (cloth_colliders_scratch_.data() + coupled_offset) : nullptr, body_n
                        );
                    }
                }

                if (!use_slices) {
                    cd.solver->step(delta_time);
                } else {
                    const int32_t sub_per = std::max(1, (cd.solver->get_settings().substeps + slices - 1) / slices);
                    cd.solver->step_coupled_slice(slice_dt, t0, t1, sub_per, is_first);
                }

                if (coupling_.enable_cloth_to_body && cd.desc.feedback_to_bodies && !cloth_col_sources_scratch_.empty()) {
                    const float eff_fb = coupling_.cloth_to_body_strength * std::clamp(cd.desc.feedback_strength, 0.0f, 1.0f);
                    const int32_t eff_offset = cd.desc.receive_shared_colliders ? coupled_offset : 0;
                    apply_cloth_to_body_feedback(cd.solver, eff_offset, eff_fb, slice_dt);
                }
            }
            const auto tcl1 = clock::now();
            stats_.cloth_us += std::chrono::duration<double, std::micro>(tcl1 - tcl0).count();
        }

        ++stats_.lockstep_slices_executed;
    }

    int32_t total_contacts = 0;
    for (const auto &rd : rigid_domains_) {
        if (rd.solver && rd.desc.enabled) {
            total_contacts += rd.solver->get_stats().active_contacts;
        }
    }
    for (const auto &cd : cloth_domains_) {
        if (cd.solver && cd.desc.enabled) {
            total_contacts += cd.solver->get_stats().active_contacts;
        }
    }
    stats_.total_active_contacts = total_contacts;

    const auto t_world1 = clock::now();
    stats_.step_us = std::chrono::duration<double, std::micro>(t_world1 - t_world0).count();
}

} // namespace xpbd
