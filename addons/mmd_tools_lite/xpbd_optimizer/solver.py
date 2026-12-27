"""Iterative inspection & optimization engine for XPBD Bone Physics setups.

100% self-contained: has zero imports from any host importer add-on and reads only
the active Blender Armature, its bound character meshes, and the installed
xpbd_bone_physics runtime resolved dynamically from sys.modules.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
import sys
import time
from typing import Any, Optional

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

from .geometry import (
    ColliderState,
    DynamicBodySample,
    QuatWXYZ,
    Vec3,
    body_body_penetration,
    body_collider_min_sdf,
    body_collider_penetration,
    clamp,
    compute_algorithmic_joint_limits,
    compute_collider_mesh_bounds,
    q_inv_rot,
    q_rot,
    v_add,
    v_len,
    v_norm,
    v_scale,
    v_sub,
)
from .profiles import CurveSpec, classify_group_category, get_profile, mirror_lr_name


_BODY_SHAPE_INT_TO_STR = {
    0: "CAPSULE",
    1: "SPHERE",
    2: "BOX",
    3: "ROUNDED_BOX",
}

_OVERLAP_TORSO_PREFIXES = (
    "DEF-spine",
    "DEF-shoulder.",
    "DEF-pelvis.",
    "Spine",
    "Chest",
    "UpperChest",
    "Neck",
    "Pelvis",
    "Shoulder.",
)


@dataclass
class OptimizerConfig:
    normalize_physics: bool = True
    optimize_joint_limits: bool = True
    optimize_colliders: bool = True
    optimize_chain_shapes: bool = True
    use_solver_feedback: bool = True
    test_general_motion: bool = True
    max_geom_iters: int = 8
    max_sim_iters: int = 4
    clearance_margin: float = 0.0025
    enforce_lr_symmetry: bool = True


@dataclass
class OptimizerReport:
    initial_rest_contacts: int = 0
    final_rest_contacts: int = 0
    initial_max_rest_pop: float = 0.0
    final_max_rest_pop: float = 0.0
    settle_max_disp: float = 0.0
    motion_max_disp: float = 0.0
    motion_nan_count: int = 0
    colliders_adjusted: int = 0
    chains_tuned: int = 0
    limits_updated: int = 0
    overrides_cleared: int = 0
    geom_iters_run: int = 0
    sim_iters_run: int = 0
    elapsed_s: float = 0.0

    def format_summary(self) -> str:
        return (
            f"Contacts: {self.initial_rest_contacts}->{self.final_rest_contacts} | "
            f"Pop: {self.initial_max_rest_pop * 1000.0:.1f}->{self.final_max_rest_pop * 1000.0:.1f}mm | "
            f"Cols: {self.colliders_adjusted} | {self.elapsed_s:.2f}s"
        )


def _resolve_xpbd_modules():
    """Dynamically locate installed xpbd_bone_physics modules (supports Blender 5.x bl_ext.*)."""
    props_mod = None
    mgr_mod = None
    auto_mod = None
    math_mod = None
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if mod_name == "xpbd_bone_physics.properties" or mod_name.endswith(".xpbd_bone_physics.properties"):
            props_mod = mod
        elif mod_name == "xpbd_bone_physics.core.manager" or mod_name.endswith(".xpbd_bone_physics.core.manager"):
            mgr_mod = mod
        elif mod_name == "xpbd_bone_physics.core.auto_setup" or mod_name.endswith(".xpbd_bone_physics.core.auto_setup"):
            auto_mod = mod
        elif mod_name == "xpbd_bone_physics.core.math_utils" or mod_name.endswith(".xpbd_bone_physics.core.math_utils"):
            math_mod = mod
    return props_mod, mgr_mod, auto_mod, math_mod


def _map_legacy_stiffness_and_curve(legacy_base: float, spec: CurveSpec, math_mod) -> tuple[float, CurveSpec]:
    """Adapt legacy exponential stiffness profile to linearized Beta 2 scale when present."""
    if (
        math_mod is None
        or not hasattr(math_mod, "compliance_to_pose_stiffness")
        or not hasattr(math_mod, "stiffness_to_compliance")
    ):
        return (float(legacy_base), spec)

    def _map_one(s: float) -> float:
        return float(math_mod.compliance_to_pose_stiffness(math_mod.stiffness_to_compliance(s)))

    mapped_base = _map_one(legacy_base)
    if not spec.enabled:
        return (mapped_base, spec)

    eff = [_map_one(legacy_base * p) for p in (spec.p0, spec.p1, spec.p2, spec.p3)]
    new_base = max(mapped_base, max(eff))
    if new_base <= 1e-6:
        return (0.0, spec)
    return (
        new_base,
        CurveSpec(
            True,
            clamp(eff[0] / new_base, 0.0, 1.0),
            clamp(eff[1] / new_base, 0.0, 1.0),
            clamp(eff[2] / new_base, 0.0, 1.0),
            clamp(eff[3] / new_base, 0.0, 1.0),
            spec.t1,
            spec.t2,
        ),
    )


def is_xpbd_available() -> bool:
    return hasattr(bpy.types.Object, "xpbd_bone_physics")


def _quat_xyzw_to_wxyz(q_xyzw) -> QuatWXYZ:
    return (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))


def _quat_bl_to_wxyz(q_bl: Quaternion) -> QuatWXYZ:
    return (float(q_bl.w), float(q_bl.x), float(q_bl.y), float(q_bl.z))


def _vec_to_t3(v) -> Vec3:
    return (float(v[0]), float(v[1]), float(v[2]))


def _apply_curve(curve_pg, spec) -> None:
    if curve_pg is None:
        return
    curve_pg.enabled = bool(spec.enabled)
    curve_pg.p0 = float(spec.p0)
    curve_pg.p1 = float(spec.p1)
    curve_pg.p2 = float(spec.p2)
    curve_pg.p3 = float(spec.p3)
    curve_pg.t1 = float(spec.t1)
    curve_pg.t2 = float(spec.t2)


def _expand_chain(arm_data: bpy.types.Armature, root_bone: str, end_bone: str, auto_mod) -> list[str]:
    if auto_mod is not None and hasattr(auto_mod, "expand_chain_bones"):
        seq = list(auto_mod.expand_chain_bones(arm_data, root_bone, end_bone))
        if seq:
            return seq
    bones = arm_data.bones
    if root_bone not in bones:
        return []
    if not end_bone or end_bone == root_bone or end_bone not in bones:
        return [root_bone]
    seq: list[str] = []
    cur = bones[end_bone]
    visited: set[str] = set()
    while cur is not None and cur.name not in visited:
        visited.add(cur.name)
        seq.append(cur.name)
        if cur.name == root_bone:
            seq.reverse()
            return seq
        cur = cur.parent
    return [root_bone]


def _collect_bound_mesh_vertices(arm_obj: bpy.types.Object) -> dict[str, list[Vec3]]:
    """Collect Armature-space vertices weighted >= 0.35 per vertex group on bound character meshes."""
    verts_by_vg: dict[str, list[Vec3]] = {}
    arm_inv = arm_obj.matrix_world.inverted()
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None or obj.name.startswith("WGT-"):
            continue
        if not obj.vertex_groups:
            continue
        bound = obj.parent == arm_obj
        if not bound:
            for mod in obj.modifiers:
                if mod.type == "ARMATURE" and mod.object == arm_obj:
                    bound = True
                    break
        if not bound:
            continue
        to_arm = arm_inv @ obj.matrix_world
        is_id = all(
            abs(to_arm[r][c] - (1.0 if r == c else 0.0)) <= 1e-5
            for r in range(4)
            for c in range(4)
        )
        idx_to_name = {g.index: g.name for g in obj.vertex_groups}
        for v in obj.data.vertices:
            co = v.co if is_id else (to_arm @ v.co)
            tco: Vec3 = (float(co.x), float(co.y), float(co.z))
            for g in v.groups:
                if g.weight >= 0.35:
                    gn = idx_to_name.get(g.group)
                    if gn:
                        verts_by_vg.setdefault(gn, []).append(tco)
    return verts_by_vg


def _pooled_vgs_for_bone(bone_name: str, avail_vgs: set[str]) -> list[str]:
    """Pool Rigify twist halves and hand/foot/torso child vertex groups for accurate bounds."""
    out: list[str] = []
    if bone_name in avail_vgs:
        out.append(bone_name)
    if not bone_name:
        return out
    for sfx in (".001",):
        alt = f"{bone_name}{sfx}"
        if alt in avail_vgs and alt not in out:
            out.append(alt)
    if bone_name in ("DEF-spine.003", "DEF-spine.002"):
        for bn in ("DEF-spine.002", "DEF-spine.003"):
            if bn in avail_vgs and bn not in out:
                out.append(bn)
    elif bone_name == "DEF-spine":
        for bn in ("DEF-spine", "DEF-pelvis.L", "DEF-pelvis.R"):
            if bn in avail_vgs and bn not in out:
                out.append(bn)
    elif bone_name == "DEF-spine.004":
        if "DEF-spine.005" in avail_vgs and "DEF-spine.005" not in out:
            out.append("DEF-spine.005")
    elif bone_name.startswith("DEF-hand."):
        sd = bone_name[-2:]
        for pfx in (
            "DEF-palm.01", "DEF-palm.02", "DEF-palm.03", "DEF-palm.04",
            "DEF-thumb.01", "DEF-f_index.01", "DEF-f_middle.01",
            "DEF-f_ring.01", "DEF-f_pinky.01",
        ):
            bn = f"{pfx}{sd}"
            if bn in avail_vgs and bn not in out:
                out.append(bn)
    elif bone_name.startswith("DEF-foot."):
        sd = bone_name[-2:]
        bn = f"DEF-toe{sd}"
        if bn in avail_vgs and bn not in out:
            out.append(bn)
    return out


def _estimate_model_scale(arm_data: bpy.types.Armature, verts_by_vg: dict[str, list[Vec3]]) -> float:
    bones = arm_data.bones
    if "DEF-spine" in bones and "DEF-spine.006" in bones:
        span = (bones["DEF-spine.006"].head_local - bones["DEF-spine"].head_local).length
        if span > 0.05:
            return clamp(span / 0.465, 0.35, 3.0)
    z_min = 1e9
    z_max = -1e9
    for pts in verts_by_vg.values():
        for p in pts:
            if p[2] < z_min:
                z_min = p[2]
            if p[2] > z_max:
                z_max = p[2]
    if z_max > z_min + 0.1:
        return clamp((z_max - z_min) / 1.55, 0.35, 3.0)
    if bones:
        bz_min = min(b.head_local.z for b in bones)
        bz_max = max(max(b.head_local.z, b.tail_local.z) for b in bones)
        if bz_max > bz_min + 0.1:
            return clamp((bz_max - bz_min) / 1.55, 0.35, 3.0)
    return 1.0


def _extract_collider_states(
    arm_obj: bpy.types.Object,
    verts_by_vg: dict[str, list[Vec3]],
    model_scale: float,
) -> list[ColliderState]:
    sim_pg = arm_obj.xpbd_bone_physics
    bones = arm_obj.data.bones
    avail_vgs = set(verts_by_vg.keys())
    states: list[ColliderState] = []

    for ci, col in enumerate(sim_pg.colliders):
        if not col.enabled or col.shape_type == "PLANE":
            continue
        if col.attach_mode != "BONE" or not col.bone_name or col.bone_name not in bones:
            continue
        bone = bones[col.bone_name]
        off_mat = Matrix.Translation(col.offset_location) @ Euler(col.offset_rotation_euler, "XYZ").to_matrix().to_4x4()
        arm_xf = bone.matrix_local @ off_mat
        q_arm = arm_xf.to_quaternion().normalized()
        st = ColliderState(
            index=ci,
            name=col.name,
            bone_name=col.bone_name,
            shape_type=col.shape_type,
            collision_layer=int(col.collision_layer),
            center=_vec_to_t3(arm_xf.translation),
            quat=_quat_bl_to_wxyz(q_arm),
            radius=float(col.radius),
            height=max(float(col.radius) * 2.0, float(col.height)),
            box_size=(float(col.box_size[0]), float(col.box_size[1]), float(col.box_size[2])),
            corner_radius=float(col.corner_radius),
            enabled=True,
        )
        pooled: list[Vec3] = []
        for vn in _pooled_vgs_for_bone(col.bone_name, avail_vgs):
            pooled.extend(verts_by_vg.get(vn, ()))
        compute_collider_mesh_bounds(st, pooled, model_scale)
        states.append(st)
    return states


def _write_collider_states(arm_obj: bpy.types.Object, states: list[ColliderState]) -> int:
    sim_pg = arm_obj.xpbd_bone_physics
    bones = arm_obj.data.bones
    adjusted = 0
    for st in states:
        if st.index < 0 or st.index >= len(sim_pg.colliders):
            continue
        col = sim_pg.colliders[st.index]
        bone = bones.get(st.bone_name)
        if bone is None:
            continue

        # Detect meaningful adjustment
        off_orig = Matrix.Translation(col.offset_location) @ Euler(col.offset_rotation_euler, "XYZ").to_matrix().to_4x4()
        xf_orig = bone.matrix_local @ off_orig
        dc = v_len(v_sub(st.center, _vec_to_t3(xf_orig.translation)))
        dr = abs(st.radius - float(col.radius))
        dh = abs(st.height - float(col.height))
        db = max(
            abs(st.box_size[0] - float(col.box_size[0])),
            abs(st.box_size[1] - float(col.box_size[1])),
            abs(st.box_size[2] - float(col.box_size[2])),
        )
        dl = int(col.collision_layer) != st.collision_layer
        if dc > 2e-4 or dr > 2e-4 or dh > 2e-4 or db > 2e-4 or dl:
            adjusted += 1

        q_arm = Quaternion(st.quat).normalized()
        arm_xf = Matrix.Translation(Vector(st.center)) @ q_arm.to_matrix().to_4x4()
        off_mat = bone.matrix_local.inverted() @ arm_xf
        col.offset_location = tuple(off_mat.translation)
        col.offset_rotation_euler = tuple(off_mat.to_euler("XYZ"))
        col.radius = clamp(st.radius, 0.005, 5.0)
        col.height = max(col.radius * 2.0, clamp(st.height, 0.01, 10.0))
        col.box_size = (
            clamp(st.box_size[0], 0.01, 10.0),
            clamp(st.box_size[1], 0.01, 10.0),
            clamp(st.box_size[2], 0.01, 10.0),
        )
        if col.shape_type == "ROUNDED_BOX":
            col.corner_radius = clamp(st.corner_radius, 0.004, min(col.box_size) * 0.42)
        col.collision_layer = int(st.collision_layer)
    return adjusted


def _sync_collider_lr_symmetry(states: list[ColliderState]) -> None:
    by_name = {s.name: s for s in states}
    seen: set[str] = set()
    for st in states:
        if st.name in seen:
            continue
        mname = mirror_lr_name(st.name)
        if not mname or mname not in by_name:
            continue
        other = by_name[mname]
        seen.add(st.name)
        seen.add(other.name)
        if st.shape_type != other.shape_type:
            continue
        if st.shape_type == "SPHERE":
            r = min(st.radius, other.radius)
            st.radius = r
            other.radius = r
        elif st.shape_type == "CAPSULE":
            r = min(st.radius, other.radius)
            h = max(r * 2.0, min(st.height, other.height))
            st.radius = r
            other.radius = r
            st.height = h
            other.height = h
        elif st.shape_type in ("BOX", "ROUNDED_BOX"):
            bx = min(st.box_size[0], other.box_size[0])
            by = min(st.box_size[1], other.box_size[1])
            bz = min(st.box_size[2], other.box_size[2])
            st.box_size = (bx, by, bz)
            other.box_size = (bx, by, bz)
            if st.shape_type == "ROUNDED_BOX":
                cr = min(bx, by, bz) * 0.34
                st.corner_radius = cr
                other.corner_radius = cr


def _extract_body_samples(
    arm_obj: bpy.types.Object,
    sess,
    chain_meta: dict[int, dict[str, Any]],
) -> tuple[list[DynamicBodySample], dict[int, int], dict[int, int]]:
    """Build Armature-space DynamicBodySample list directly from live C++ session bodies."""
    sim_pg = arm_obj.xpbd_bone_physics
    arm_inv = arm_obj.matrix_world.inverted()
    arm_inv_q = arm_inv.to_quaternion().normalized()
    samples: list[DynamicBodySample] = []
    body_parent_map: dict[int, int] = {}
    idx_to_sample: dict[int, int] = {}

    for mb in sess.mapped_bodies:
        body_parent_map[mb.body_idx] = mb.parent_body_idx
        if mb.is_virtual_anchor or mb.chain_idx < 0 or mb.chain_idx >= len(sim_pg.chains):
            continue
        ch = sim_pg.chains[mb.chain_idx]
        p_w, q_xyzw = sess.solver.get_body_pose(mb.body_idx)
        p_arm = arm_inv @ Vector((float(p_w[0]), float(p_w[1]), float(p_w[2])))
        q_arm = (arm_inv_q @ Quaternion(_quat_xyzw_to_wxyz(q_xyzw))).normalized()

        cm = chain_meta.get(mb.chain_idx, {})
        seq = cm.get("seq", [])
        try:
            bi = seq.index(mb.bone_name)
        except ValueError:
            bi = 0
        clen = max(1, len(seq))
        dt_n = float(bi) / float(clen - 1) if clen > 1 else 0.0

        st_str = _BODY_SHAPE_INT_TO_STR.get(int(mb.shape_type), "CAPSULE")
        smp = DynamicBodySample(
            body_idx=mb.body_idx,
            chain_idx=mb.chain_idx,
            bone_name=mb.bone_name,
            group_name=mb.group_name,
            depth_t=dt_n,
            chain_len=clen,
            shape_type=st_str,
            center=_vec_to_t3(p_arm),
            quat=_quat_bl_to_wxyz(q_arm),
            shape_local_quat=_quat_bl_to_wxyz(mb.shape_local_quat_bl),
            axis_local=_vec_to_t3(mb.shape_axis_local),
            radius=float(mb.radius),
            half_length=float(mb.half_length),
            box_half_extents=(
                float(mb.box_half_extents.x),
                float(mb.box_half_extents.y),
                float(mb.box_half_extents.z),
            ),
            corner_radius=float(mb.corner_radius),
            collision_layer=int(ch.collision_layer),
            collision_mask=int(ch.collision_mask),
            self_collision=bool(ch.enable_self_collision),
        )
        idx_to_sample[mb.body_idx] = len(samples)
        samples.append(smp)

    return samples, body_parent_map, idx_to_sample


def _build_chain_meta(arm_obj: bpy.types.Object, auto_mod) -> dict[int, dict[str, Any]]:
    sim_pg = arm_obj.xpbd_bone_physics
    bones = arm_obj.data.bones
    meta: dict[int, dict[str, Any]] = {}
    for ci, ch in enumerate(sim_pg.chains):
        if not ch.enabled:
            continue
        seq = _expand_chain(arm_obj.data, ch.root_bone, ch.end_bone, auto_mod)
        if not seq:
            continue
        if len(seq) >= 2:
            seg_sum = sum(
                (bones[seq[k + 1]].head_local - bones[seq[k]].head_local).length
                for k in range(len(seq) - 1)
            )
            avg_seg_len = max(0.01, seg_sum / float(len(seq) - 1))
        else:
            avg_seg_len = max(0.01, float(bones[seq[0]].length))
        cat = classify_group_category(ch.group_name or ch.chain_name, ch.root_bone)
        meta[ci] = {
            "seq": seq,
            "chain_len": len(seq),
            "avg_seg_len": avg_seg_len,
            "category": cat,
            "root_head": _vec_to_t3(bones[seq[0]].head_local),
        }
    return meta


def _compute_neighbor_spacings(chain_meta: dict[int, dict[str, Any]]) -> dict[int, float]:
    """For each chain, compute nearest same-category sibling root spacing."""
    by_cat: dict[str, list[tuple[int, Vec3]]] = {}
    for ci, m in chain_meta.items():
        by_cat.setdefault(m["category"], []).append((ci, m["root_head"]))
    out: dict[int, float] = {}
    for items in by_cat.values():
        if len(items) < 2:
            continue
        for ci, pa in items:
            best = 1e9
            for cj, pb in items:
                if cj == ci:
                    continue
                d = v_len(v_sub(pb, pa))
                if d > 1e-4 and d < best:
                    best = d
            if best < 1e8:
                out[ci] = best
    return out


def _detect_torso_layer_bit(sim_pg) -> int:
    """Return bitmask for Torso collider layer if present (default 128 in canonical 8-layer rigs)."""
    for i, ln in enumerate(sim_pg.layer_names):
        if (ln.name or "").strip().lower() == "torso":
            return 1 << i
    return 128 if len(sim_pg.layer_names) >= 8 else 0


def _are_body_pair_adjacent(ia: int, ib: int, parent_map: dict[int, int]) -> bool:
    """Match XPBD C++ 2-hop topology exclusion (parent/child or direct siblings sharing parent)."""
    pa = parent_map.get(ia, -1)
    pb = parent_map.get(ib, -1)
    if pa == ib or pb == ia:
        return True
    if pa >= 0 and pa == pb:
        return True
    ppa = parent_map.get(pa, -1) if pa >= 0 else -1
    ppb = parent_map.get(pb, -1) if pb >= 0 else -1
    if ppa == ib or ppb == ia:
        return True
    return False


def _probe_rest_contacts(
    arm_obj: bpy.types.Object,
    sess,
    dt: float = 1.0 / 60.0,
    frames: int = 3,
) -> tuple[int, float, dict[int, Vec3], dict[int, Vec3]]:
    """Run short zero-gravity frames and return (active_contacts, max_pop_m, pop_vec_by_body_idx, rest_pos_by_body_idx)."""
    sim_pg = arm_obj.xpbd_bone_physics
    saved_g = tuple(sim_pg.gravity)
    sim_pg.gravity = (0.0, 0.0, 0.0)
    try:
        sess.build_or_rebuild(arm_obj, preserve_state=False)
        rest_pos: dict[int, Vec3] = {}
        for mb in sess.mapped_bodies:
            if not mb.is_virtual_anchor:
                pw, _qw = sess.solver.get_body_pose(mb.body_idx)
                rest_pos[mb.body_idx] = (float(pw[0]), float(pw[1]), float(pw[2]))
        for _ in range(max(1, frames)):
            sess.step_and_write_back(arm_obj, dt=dt)
        contacts = int(sess.last_stats.active_contacts) if sess.last_stats is not None else 0
        pop_vecs: dict[int, Vec3] = {}
        max_pop = 0.0
        for bidx, p0 in rest_pos.items():
            pw, _qw = sess.solver.get_body_pose(bidx)
            dv = (float(pw[0]) - p0[0], float(pw[1]) - p0[1], float(pw[2]) - p0[2])
            d = v_len(dv)
            if math.isfinite(d):
                pop_vecs[bidx] = dv
                if d > max_pop:
                    max_pop = d
        return contacts, max_pop, pop_vecs, rest_pos
    finally:
        sim_pg.gravity = saved_g


def _trim_chain_thickness(ch, cat: str, amount: float, model_scale: float) -> bool:
    """Gently reduce a dynamic chain's collision thickness down to safe minimums."""
    if amount <= 1e-5:
        return False
    s = clamp(model_scale, 0.35, 3.0)
    if ch.shape_type in ("ROUNDED_BOX", "BOX") and cat in ("SKIRT", "CAPE", "SLEEVE"):
        bx, by, bz = float(ch.box_size[0]), float(ch.box_size[1]), float(ch.box_size[2])
        min_w = 0.014 * s
        min_t = 0.005 * s
        new_bz = max(min_t, bz - amount * 0.85)
        new_bx = max(min_w, bx - amount * 0.55)
        if abs(new_bz - bz) > 1e-5 or abs(new_bx - bx) > 1e-5:
            ch.box_size = (new_bx, by, new_bz)
            if ch.shape_type == "ROUNDED_BOX":
                ch.corner_radius = clamp(new_bz * 0.35, 0.002, min(new_bx, by, new_bz) * 0.42)
            return True
        return False
    if ch.shape_type in ("ROUNDED_BOX", "BOX"):
        bx, by, bz = float(ch.box_size[0]), float(ch.box_size[1]), float(ch.box_size[2])
        new_bx = max(0.006 * s, bx - amount * 0.70)
        new_bz = max(0.006 * s, bz - amount * 0.70)
        if abs(new_bx - bx) > 1e-5 or abs(new_bz - bz) > 1e-5:
            ch.box_size = (new_bx, by, new_bz)
            if ch.shape_type == "ROUNDED_BOX":
                ch.corner_radius = clamp(min(new_bx, new_bz) * 0.32, 0.002, min(new_bx, by, new_bz) * 0.42)
            return True
        return False
    # SPHERE / CAPSULE
    min_r = (0.012 * s) if cat == "CHEST" else (0.004 * s)
    r = float(ch.radius)
    new_r = max(min_r, r - amount)
    if abs(new_r - r) > 1e-5:
        ch.radius = new_r
        return True
    return False


def _sync_sample_dims_from_chains(arm_obj: bpy.types.Object, samples: list[DynamicBodySample]) -> None:
    sim_pg = arm_obj.xpbd_bone_physics
    for smp in samples:
        if smp.chain_idx < 0 or smp.chain_idx >= len(sim_pg.chains):
            continue
        ch = sim_pg.chains[smp.chain_idx]
        smp.radius = float(ch.radius)
        smp.box_half_extents = (
            max(0.0025, float(ch.box_size[0]) * 0.5),
            max(0.0025, float(ch.box_size[1]) * 0.5),
            max(0.0025, float(ch.box_size[2]) * 0.5),
        )
        smp.corner_radius = float(ch.corner_radius) if ch.shape_type == "ROUNDED_BOX" else 0.0
        smp.collision_layer = int(ch.collision_layer)
        smp.collision_mask = int(ch.collision_mask)
        smp.self_collision = bool(ch.enable_self_collision)


def optimize_armature_physics(
    arm_obj: bpy.types.Object,
    config: Optional[OptimizerConfig] = None,
) -> OptimizerReport:
    """Run iterative inspection & optimization on arm_obj.xpbd_bone_physics."""
    if arm_obj is None or arm_obj.type != "ARMATURE":
        raise RuntimeError("Select an Armature object to optimize XPBD physics.")
    if not is_xpbd_available() or not arm_obj.xpbd_bone_physics.is_setup:
        raise RuntimeError("Active Armature does not have xpbd_bone_physics configured.")

    t0 = time.perf_counter()
    cfg = config if config is not None else OptimizerConfig()
    report = OptimizerReport()

    props_mod, mgr_mod, auto_mod, math_mod = _resolve_xpbd_modules()
    if mgr_mod is None or not hasattr(mgr_mod, "SimulationManager"):
        raise RuntimeError("xpbd_bone_physics SimulationManager is not loaded.")

    sim_pg = arm_obj.xpbd_bone_physics
    arm_data = arm_obj.data
    saved_gravity = tuple(float(x) for x in sim_pg.gravity)
    saved_basis = {pb.name: pb.matrix_basis.copy() for pb in arm_obj.pose.bones}
    saved_sync = False

    def _set_sync(flag: bool) -> None:
        if props_mod is not None and hasattr(props_mod, "set_syncing_ui"):
            props_mod.set_syncing_ui(flag)

    mgr = mgr_mod.SimulationManager.get_instance()
    sess = mgr.get_or_create_session(arm_obj)
    verts_by_vg = _collect_bound_mesh_vertices(arm_obj)
    model_scale = _estimate_model_scale(arm_data, verts_by_vg)
    torso_bit = _detect_torso_layer_bit(sim_pg)

    _set_sync(True)
    saved_sync = True
    try:
        # Baseline zero-gravity solver probe
        if cfg.use_solver_feedback:
            c0, p0, _, _ = _probe_rest_contacts(arm_obj, sess, frames=3)
            report.initial_rest_contacts = c0
            report.initial_max_rest_pop = p0

        chain_meta = _build_chain_meta(arm_obj, auto_mod)
        neighbor_spacings = _compute_neighbor_spacings(chain_meta)

        # Stage 1: Normalize Physics Parameters (minimal Hair/Skirt stiffness, tailored Chest)
        if cfg.normalize_physics:
            for ci, cm in chain_meta.items():
                ch = sim_pg.chains[ci]
                if len(ch.overrides) > 0:
                    report.overrides_cleared += len(ch.overrides)
                    ch.overrides.clear()

                cat = cm["category"]
                prof = get_profile(cat, cm["chain_len"], cm["avg_seg_len"])

                ch.body_mode = prof.body_mode
                ch.mass = prof.mass
                mapped_stiff, mapped_curve = _map_legacy_stiffness_and_curve(
                    prof.pose_stiffness, prof.stiff_curve, math_mod
                )
                ch.pose_stiffness = mapped_stiff
                _apply_curve(ch.pose_stiffness_curve, mapped_curve)
                ch.linear_drag = prof.linear_drag
                ch.angular_drag = prof.angular_drag
                ch.joint_damping = prof.joint_damping
                ch.gravity_scale = prof.gravity_scale
                ch.wind_scale = prof.wind_scale
                ch.aero_drag = prof.aero_drag
                ch.aero_lift = prof.aero_lift
                ch.bend_stiffness = prof.bend_stiffness
                ch.cloth_ring_bend_stiffness = prof.cloth_ring_bend_stiffness
                ch.cloth_compress_softness = prof.cloth_compress_softness
                ch.enable_tether = prof.enable_tether
                ch.tether_max_stretch = prof.tether_max_stretch
                ch.friction = prof.friction
                ch.restitution = prof.restitution
                ch.enable_self_collision = prof.enable_self_collision

                # Scale radius bounds cleanly to character size
                r_lo = prof.radius_bounds[0] * model_scale
                r_hi = prof.radius_bounds[1] * model_scale

                if cat == "CHEST":
                    ch.shape_type = "SPHERE"
                    ch.radius = clamp(float(ch.radius), r_lo, r_hi)
                    ch.enable_self_collision = False
                    if torso_bit > 0:
                        ch.collision_mask = (int(ch.collision_mask) & ~torso_bit) | 1
                elif cat in ("SKIRT", "CAPE", "SLEEVE"):
                    ch.shape_type = "ROUNDED_BOX"
                    if prof.orient_prefer:
                        ch.shape_orientation_mode = prof.orient_prefer
                    dims_sorted = sorted((float(ch.box_size[0]), float(ch.box_size[1]), float(ch.box_size[2])))
                    t_lo = prof.panel_thick_bounds[0] * model_scale
                    t_hi = prof.panel_thick_bounds[1] * model_scale
                    w_lo = prof.panel_width_bounds[0] * model_scale
                    w_hi = prof.panel_width_bounds[1] * model_scale
                    d_ring = neighbor_spacings.get(ci)
                    if d_ring is not None and d_ring > 1e-4:
                        w_hi = min(w_hi, max(w_lo, 0.86 * d_ring))
                    p_thick = clamp(dims_sorted[0], t_lo, t_hi)
                    p_width = clamp(max(float(ch.box_size[0]), dims_sorted[1]), w_lo, w_hi)
                    p_len = clamp(cm["avg_seg_len"] * 0.85, 0.018 * model_scale, 0.14 * model_scale)
                    ch.box_size = (p_width, p_len, p_thick)
                    ch.corner_radius = clamp(p_thick * 0.35, 0.002, min(p_width, p_len, p_thick) * 0.42)
                    ch.radius = clamp(float(ch.radius), r_lo, r_hi)
                    if hasattr(ch, "radius_curve"):
                        ch.radius_curve.enabled = False
                elif ch.shape_type == "BOX" and cat in ("HAIR", "TWINTAILS", "BANGS", "SIDE_HAIR", "BACK_HAIR", "RIBBON"):
                    # Replace blocky PMX hair/ribbon boxes with sleek capsules to avoid rest crowding
                    ch.shape_type = "CAPSULE"
                    ch.radius = clamp(cm["avg_seg_len"] * 0.26, r_lo, r_hi)
                    if hasattr(ch, "radius_curve"):
                        ch.radius_curve.enabled = False
                else:
                    ch.radius = clamp(float(ch.radius), r_lo, r_hi)
                    if hasattr(ch, "radius_curve"):
                        ch.radius_curve.enabled = False
                    if ch.shape_type == "BOX":
                        bx, by, bz = float(ch.box_size[0]), float(ch.box_size[1]), float(ch.box_size[2])
                        max_b = r_hi * 2.2
                        ch.box_size = (
                            clamp(bx, 0.008 * model_scale, max_b),
                            clamp(by, 0.008 * model_scale, max(max_b, cm["avg_seg_len"] * 0.95)),
                            clamp(bz, 0.008 * model_scale, max_b),
                        )
                report.chains_tuned += 1

            # Soften neighbor cross-links so skirt/cloth buckles naturally instead of popping
            for nl in sim_pg.neighbor_links:
                nl.stretch_compliance = clamp(float(nl.stretch_compliance), 0.0003, 0.002)
                nl.compress_compliance = max(float(nl.compress_compliance), 0.14)

        # Build clean session after Stage 1 to inspect exact C++ body poses & shapes
        sess.build_or_rebuild(arm_obj, preserve_state=False)
        col_states = _extract_collider_states(arm_obj, verts_by_vg, model_scale)
        saved_orig_centers = {cs.index: cs.orig_center for cs in col_states}
        samples, parent_map, _idx_map = _extract_body_samples(arm_obj, sess, chain_meta)

        # Stage 2: Iterative Geometric Collider & Dynamic-Shape Refinement
        if cfg.optimize_colliders or cfg.optimize_chain_shapes:
            # Ensure initial Chest-vs-Torso layer separation before measuring penetrations
            if torso_bit > 0:
                chest_samples = [smp for smp in samples if chain_meta.get(smp.chain_idx, {}).get("category") == "CHEST"]
                for cs_col in col_states:
                    if cs_col.collision_layer != 1:
                        continue
                    if not cs_col.bone_name.startswith(_OVERLAP_TORSO_PREFIXES):
                        continue
                    for ch_smp in chest_samples:
                        pen, _ln, _lp = body_collider_penetration(ch_smp, cs_col, margin=0.004)
                        if pen > 0.0:
                            cs_col.collision_layer = torso_bit
                            break

            for g_it in range(max(1, cfg.max_geom_iters)):
                report.geom_iters_run = g_it + 1
                col_hits: dict[int, list[tuple[float, Vec3, Vec3, int]]] = {}
                max_iter_pen = 0.0

                # A. Body-vs-Collider penetrations
                for smp in samples:
                    for col in col_states:
                        if (smp.collision_mask & col.collision_layer) == 0:
                            continue
                        pen, loc_n, loc_p = body_collider_penetration(smp, col, margin=cfg.clearance_margin)
                        if pen > 0.0:
                            col_hits.setdefault(col.index, []).append((pen, loc_n, loc_p, smp.chain_idx))
                            if pen > max_iter_pen:
                                max_iter_pen = pen

                # B. Update Colliders (directional nudge + axis-specific trim within anatomical floor)
                residual_chain_pens: dict[int, float] = {}
                if cfg.optimize_colliders:
                    for col in col_states:
                        hits = col_hits.get(col.index)
                        if not hits:
                            continue
                        worst_pen = max(h[0] for h in hits)

                        if col.shape_type in ("BOX", "ROUNDED_BOX"):
                            wx, hy, dz = col.box_size
                            min_wx, min_hy, min_dz = col.min_box
                            # Group normal bias per local axis
                            ax_pos = [0.0, 0.0, 0.0]
                            ax_neg = [0.0, 0.0, 0.0]
                            for pen, ln, _lp, _ci in hits:
                                ax = max(range(3), key=lambda k: abs(ln[k]))
                                if ln[ax] >= 0.0:
                                    ax_pos[ax] = max(ax_pos[ax], pen)
                                else:
                                    ax_neg[ax] = max(ax_neg[ax], pen)

                            new_sizes = [wx, hy, dz]
                            min_sizes = [min_wx, min_hy, min_dz]
                            local_shift = [0.0, 0.0, 0.0]
                            for ax in range(3):
                                pp, pn = ax_pos[ax], ax_neg[ax]
                                if pp <= 0.0 and pn <= 0.0:
                                    continue
                                if (pp > 0.0) != (pn > 0.0):
                                    # Predominantly one-sided hit: nudge away + trim
                                    dom_pen = pp if pp > pn else pn
                                    sign = -1.0 if pp > pn else 1.0
                                    local_shift[ax] = sign * dom_pen * 0.45
                                    new_sizes[ax] = max(min_sizes[ax], new_sizes[ax] - dom_pen * 0.55)
                                else:
                                    # Both sides hit: shrink axis symmetrically
                                    dom_pen = max(pp, pn)
                                    new_sizes[ax] = max(min_sizes[ax], new_sizes[ax] - dom_pen * 0.70)

                            if any(abs(x) > 1e-6 for x in local_shift):
                                world_shift = q_rot(col.quat, (local_shift[0], local_shift[1], local_shift[2]))
                                cand = v_add(col.center, world_shift)
                                off_v = v_sub(cand, col.orig_center)
                                off_l = v_len(off_v)
                                if off_l > col.max_shift and off_l > 1e-8:
                                    cand = v_add(col.orig_center, v_scale(off_v, col.max_shift / off_l))
                                col.center = cand

                            col.box_size = (new_sizes[0], new_sizes[1], new_sizes[2])
                            if col.shape_type == "ROUNDED_BOX":
                                col.corner_radius = clamp(min(col.box_size) * 0.34, 0.004, min(col.box_size) * 0.42)

                        elif col.shape_type == "SPHERE":
                            avg_n = [0.0, 0.0, 0.0]
                            for pen, ln, _lp, _ci in hits:
                                avg_n[0] += ln[0] * pen
                                avg_n[1] += ln[1] * pen
                                avg_n[2] += ln[2] * pen
                            ln_avg = v_norm((avg_n[0], avg_n[1], avg_n[2]), (0.0, 0.0, 0.0))
                            if v_len(ln_avg) > 1e-6:
                                nudge = q_rot(col.quat, v_scale(ln_avg, -worst_pen * 0.30))
                                cand = v_add(col.center, nudge)
                                off_v = v_sub(cand, col.orig_center)
                                off_l = v_len(off_v)
                                if off_l > col.max_shift and off_l > 1e-8:
                                    cand = v_add(col.orig_center, v_scale(off_v, col.max_shift / off_l))
                                col.center = cand
                            col.radius = max(col.min_radius, col.radius - worst_pen * 0.65)

                        elif col.shape_type == "CAPSULE":
                            half_cyl = max(0.0, col.height * 0.5 - col.radius)
                            cap_pen = 0.0
                            rad_pen = 0.0
                            avg_n = [0.0, 0.0, 0.0]
                            for pen, ln, lp, _ci in hits:
                                avg_n[0] += ln[0] * pen
                                avg_n[1] += ln[1] * pen
                                avg_n[2] += ln[2] * pen
                                if half_cyl > 1e-5 and abs(lp[1]) > half_cyl * 0.92:
                                    cap_pen = max(cap_pen, pen)
                                else:
                                    rad_pen = max(rad_pen, pen)
                            ln_avg = v_norm((avg_n[0], avg_n[1], avg_n[2]), (0.0, 0.0, 0.0))
                            if v_len(ln_avg) > 1e-6:
                                nudge = q_rot(col.quat, v_scale(ln_avg, -worst_pen * 0.35))
                                cand = v_add(col.center, nudge)
                                off_v = v_sub(cand, col.orig_center)
                                off_l = v_len(off_v)
                                if off_l > col.max_shift and off_l > 1e-8:
                                    cand = v_add(col.orig_center, v_scale(off_v, col.max_shift / off_l))
                                col.center = cand
                            if rad_pen > 0.0:
                                col.radius = max(col.min_radius, col.radius - rad_pen * 0.65)
                            if cap_pen > 0.0:
                                col.height = max(col.radius * 2.0, col.min_height, col.height - cap_pen * 0.70)
                            col.height = max(col.height, col.radius * 2.0)

                        # Record residual penetrations if collider is at or near anatomical floor
                        for pen, _ln, _lp, ci in hits:
                            if pen > 0.001:
                                cur = residual_chain_pens.get(ci, 0.0)
                                if pen > cur:
                                    residual_chain_pens[ci] = pen
                else:
                    for hits in col_hits.values():
                        for pen, _ln, _lp, ci in hits:
                            if pen > 0.001:
                                cur = residual_chain_pens.get(ci, 0.0)
                                if pen > cur:
                                    residual_chain_pens[ci] = pen

                # C. Dynamic chain thickness refinement (residual collider floor + body-body overlap)
                if cfg.optimize_chain_shapes:
                    # Re-check residual overlaps against updated colliders
                    for smp in samples:
                        for col in col_states:
                            if (smp.collision_mask & col.collision_layer) == 0:
                                continue
                            pen, _ln, _lp = body_collider_penetration(smp, col, margin=cfg.clearance_margin)
                            if pen > 0.001:
                                prev = residual_chain_pens.get(smp.chain_idx, 0.0)
                                if pen > prev:
                                    residual_chain_pens[smp.chain_idx] = pen

                    for ci, rpen in residual_chain_pens.items():
                        ch = sim_pg.chains[ci]
                        cat = chain_meta.get(ci, {}).get("category", "MISC")
                        _trim_chain_thickness(ch, cat, rpen * 0.65, model_scale)

                    # Body-vs-Body rest overlap pass (symmetric masks, non-adjacent bodies)
                    body_pair_pens: dict[int, float] = {}
                    n_s = len(samples)
                    for i in range(n_s):
                        a = samples[i]
                        if not a.self_collision:
                            continue
                        for j in range(i + 1, n_s):
                            b = samples[j]
                            if not b.self_collision or a.chain_idx == b.chain_idx:
                                continue
                            if ((a.collision_mask & b.collision_layer) == 0) or ((b.collision_mask & a.collision_layer) == 0):
                                continue
                            if _are_body_pair_adjacent(a.body_idx, b.body_idx, parent_map):
                                continue
                            pen = body_body_penetration(a, b, margin=0.001)
                            if pen > 0.001:
                                if pen > max_iter_pen:
                                    max_iter_pen = pen
                                # Prefer trimming the thicker chain
                                ta = a.radius if a.shape_type in ("SPHERE", "CAPSULE") else min(a.box_half_extents) * 2.0
                                tb = b.radius if b.shape_type in ("SPHERE", "CAPSULE") else min(b.box_half_extents) * 2.0
                                tgt = a.chain_idx if ta >= tb else b.chain_idx
                                if pen > body_pair_pens.get(tgt, 0.0):
                                    body_pair_pens[tgt] = pen

                    for ci, bpen in body_pair_pens.items():
                        ch = sim_pg.chains[ci]
                        cat = chain_meta.get(ci, {}).get("category", "MISC")
                        _trim_chain_thickness(ch, cat, bpen * 0.45, model_scale)

                    _sync_sample_dims_from_chains(arm_obj, samples)

                if cfg.enforce_lr_symmetry:
                    _sync_collider_lr_symmetry(col_states)

                if max_iter_pen < 0.0005:
                    break

            report.colliders_adjusted += _write_collider_states(arm_obj, col_states)

        # Stage 3: Algorithmic Joint Angular Limits
        if cfg.optimize_joint_limits:
            for ci, cm in chain_meta.items():
                ch = sim_pg.chains[ci]
                c_samples = [smp for smp in samples if smp.chain_idx == ci]
                min_clr = 1.0
                for smp in c_samples:
                    for col in col_states:
                        if (smp.collision_mask & col.collision_layer) == 0:
                            continue
                        g = body_collider_min_sdf(smp, col)
                        if g < min_clr:
                            min_clr = g
                is_radial = ch.shape_orientation_mode == "RADIAL"
                sx, sz, tmin, tmax = compute_algorithmic_joint_limits(
                    group_category=cm["category"],
                    chain_len=cm["chain_len"],
                    avg_seg_len=cm["avg_seg_len"],
                    min_collider_clearance=min_clr,
                    neighbor_spacing=neighbor_spacings.get(ci),
                    is_radial=is_radial,
                )
                ch.enable_swing_limit = True
                ch.swing_limit_deg_x = sx
                ch.swing_limit_deg_z = sz
                ch.enable_twist_limit = True
                ch.twist_min_deg = tmin
                ch.twist_max_deg = tmax
                report.limits_updated += 1

        # Stage 4: Closed-Loop C++ XPBD Solver Verification & Refinement
        if cfg.use_solver_feedback:
            from .geometry import collider_sdf_and_local_grad

            arm_inv = arm_obj.matrix_world.inverted()
            arm_inv_q = arm_inv.to_quaternion().normalized()

            for s_it in range(max(1, cfg.max_sim_iters)):
                report.sim_iters_run = s_it + 1
                contacts, max_pop, pop_vecs, rest_pos_map = _probe_rest_contacts(arm_obj, sess, frames=3)

                if contacts == 0 and max_pop < 0.0015:
                    break
                if max_pop < 0.0015 and s_it > 0:
                    break

                # Map popping bodies back to nearest compatible static collider using PRE-POP rest position
                col_states = _extract_collider_states(arm_obj, verts_by_vg, model_scale)
                for cs in col_states:
                    if cs.index in saved_orig_centers:
                        cs.orig_center = saved_orig_centers[cs.index]
                col_by_idx = {cs.index: cs for cs in col_states}
                changed = False

                for mb in sess.mapped_bodies:
                    if mb.is_virtual_anchor or mb.chain_idx < 0:
                        continue
                    dv_w = pop_vecs.get(mb.body_idx)
                    p0_w = rest_pos_map.get(mb.body_idx)
                    if dv_w is None or p0_w is None:
                        continue
                    pop_d = v_len(dv_w)
                    if pop_d <= 0.0015:
                        continue
                    ch = sim_pg.chains[mb.chain_idx]
                    cat = chain_meta.get(mb.chain_idx, {}).get("category", "MISC")
                    p_arm = _vec_to_t3(arm_inv @ Vector(p0_w))
                    dv_arm_v = arm_inv_q @ Vector(dv_w)
                    pop_dir = v_norm(_vec_to_t3(dv_arm_v), (0.0, 0.0, 0.0))

                    # Find closest compatible collider opposing the pop direction at rest
                    best_col = None
                    best_gap = 0.025
                    best_lp: Vec3 = (0.0, 0.0, 0.0)
                    for cs in col_states:
                        if (int(ch.collision_mask) & cs.collision_layer) == 0:
                            continue
                        c_sd, c_ln, c_lp = collider_sdf_and_local_grad(cs, p_arm)
                        c_n_arm = q_rot(cs.quat, c_ln)
                        align = c_n_arm[0] * pop_dir[0] + c_n_arm[1] * pop_dir[1] + c_n_arm[2] * pop_dir[2]
                        if c_sd < best_gap and align > 0.20:
                            best_gap = c_sd
                            best_col = cs
                            best_lp = c_lp

                    if best_col is not None and cfg.optimize_colliders:
                        cs = col_by_idx[best_col.index]
                        step_amt = min(pop_d * 0.65, 0.008 * model_scale)
                        mod_col = False
                        # First try small directional nudge away from pop if within max_shift
                        cand = v_add(cs.center, v_scale(pop_dir, -step_amt * 0.65))
                        off_v = v_sub(cand, cs.orig_center)
                        off_l = v_len(off_v)
                        if off_l <= cs.max_shift + 1e-6 and v_len(v_sub(cand, cs.center)) > 1e-4:
                            cs.center = cand
                            mod_col = True
                        if cs.shape_type == "SPHERE" and cs.radius > cs.min_radius + 1e-4:
                            cs.radius = max(cs.min_radius, cs.radius - step_amt * 0.55)
                            mod_col = True
                        elif cs.shape_type == "CAPSULE":
                            half_cyl = max(0.0, cs.height * 0.5 - cs.radius)
                            if half_cyl > 1e-5 and abs(best_lp[1]) > half_cyl * 0.85 and cs.height > max(cs.radius * 2.0, cs.min_height) + 1e-4:
                                cs.height = max(cs.radius * 2.0, cs.min_height, cs.height - step_amt * 0.70)
                                mod_col = True
                            elif cs.radius > cs.min_radius + 1e-4:
                                cs.radius = max(cs.min_radius, cs.radius - step_amt * 0.55)
                                cs.height = max(cs.height, cs.radius * 2.0)
                                mod_col = True
                        elif cs.shape_type in ("BOX", "ROUNDED_BOX"):
                            wx, hy, dz = cs.box_size
                            nx = max(cs.min_box[0], wx - step_amt * 0.55)
                            nz = max(cs.min_box[2], dz - step_amt * 0.55)
                            if nx < wx - 1e-4 or nz < dz - 1e-4:
                                cs.box_size = (nx, hy, nz)
                                if cs.shape_type == "ROUNDED_BOX":
                                    cs.corner_radius = clamp(min(cs.box_size) * 0.34, 0.004, min(cs.box_size) * 0.42)
                                mod_col = True
                        if mod_col:
                            changed = True
                        elif cfg.optimize_chain_shapes:
                            if _trim_chain_thickness(ch, cat, min(pop_d * 0.60, 0.005 * model_scale), model_scale):
                                changed = True
                    elif cfg.optimize_chain_shapes:
                        if _trim_chain_thickness(ch, cat, min(pop_d * 0.45, 0.004 * model_scale), model_scale):
                            changed = True

                if cfg.enforce_lr_symmetry:
                    _sync_collider_lr_symmetry(col_states)
                report.colliders_adjusted += _write_collider_states(arm_obj, col_states)
                if not changed:
                    break

            # Final zero-gravity probe after last refinement
            c_fin, p_fin, _, _ = _probe_rest_contacts(arm_obj, sess, frames=3)
            report.final_rest_contacts = c_fin
            report.final_max_rest_pop = p_fin

            # Real-gravity settle probe (15 frames)
            sim_pg.gravity = saved_gravity
            sess.build_or_rebuild(arm_obj, preserve_state=False)
            rest_p: dict[int, Vec3] = {}
            for mb in sess.mapped_bodies:
                if not mb.is_virtual_anchor:
                    pw, _qw = sess.solver.get_body_pose(mb.body_idx)
                    rest_p[mb.body_idx] = (float(pw[0]), float(pw[1]), float(pw[2]))
            for _ in range(15):
                sess.step_and_write_back(arm_obj, dt=1.0 / 60.0)
            nan_cnt = 0
            settle_max = 0.0
            for bidx, p0 in rest_p.items():
                pw, qw = sess.solver.get_body_pose(bidx)
                if not all(math.isfinite(float(x)) for x in (*pw, *qw)):
                    nan_cnt += 1
                    continue
                d = v_len((float(pw[0]) - p0[0], float(pw[1]) - p0[1], float(pw[2]) - p0[2]))
                if d > settle_max:
                    settle_max = d
            report.settle_max_disp = settle_max

            # General-motion inertial sway probe (3 orthogonal pulses, rig-agnostic)
            if cfg.test_general_motion:
                gz = saved_gravity[2]
                motion_max = 0.0
                for gx, gy in ((3.0, 0.0), (-3.0, 0.0), (0.0, -3.0)):
                    sim_pg.gravity = (gx, gy, gz)
                    sess.sync_settings(arm_obj)
                    for _ in range(6):
                        sess.step_and_write_back(arm_obj, dt=1.0 / 60.0)
                    for bidx, p0 in rest_p.items():
                        pw, qw = sess.solver.get_body_pose(bidx)
                        if not all(math.isfinite(float(x)) for x in (*pw, *qw)):
                            nan_cnt += 1
                            continue
                        d = v_len((float(pw[0]) - p0[0], float(pw[1]) - p0[1], float(pw[2]) - p0[2]))
                        if d > motion_max:
                            motion_max = d
                report.motion_max_disp = motion_max
            report.motion_nan_count = nan_cnt
    finally:
        sim_pg.gravity = saved_gravity
        for bn, mat in saved_basis.items():
            pb = arm_obj.pose.bones.get(bn)
            if pb is not None:
                pb.matrix_basis = mat
        if saved_sync:
            _set_sync(False)

    if props_mod is not None and hasattr(props_mod, "refresh_groups_cache"):
        props_mod.refresh_groups_cache(sim_pg)
    try:
        mgr.mark_topology_dirty(arm_obj)
    except Exception:
        pass

    report.elapsed_s = time.perf_counter() - t0
    return report
