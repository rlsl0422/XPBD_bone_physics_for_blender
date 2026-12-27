"""Per-mesh XPBD Cloth simulation session: proxy sync, solver step, GeoNodes writeback, and ray-grab."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import bpy
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree
import numpy as np

from .cloth_proxy import ClothProxyData, build_cloth_proxy, compute_cloth_material_arrays
from .math_utils import clamp, stiffness_to_compliance
from .xpbd_bridge import XpbdClothSolver


_GEONODES_GROUP_NAME = "XPBD_Cloth_Deform_NG"
_ATTR_POS_NAME = "xpbd_cloth_pos"
_ATTR_WEIGHT_NAME = "xpbd_cloth_weight"
_MODIFIER_NAME = "XPBD_Cloth"


def _ensure_shared_cloth_geonodes_group():
    """Create or reuse the 6-node GeometryNodeTree applying xpbd_cloth_pos & xpbd_cloth_weight."""
    ng = bpy.data.node_groups.get(_GEONODES_GROUP_NAME)
    if ng is not None and getattr(ng, "type", None) == "GEOMETRY":
        return ng

    ng = bpy.data.node_groups.new(_GEONODES_GROUP_NAME, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    pos_node = ng.nodes.new("GeometryNodeInputPosition")

    na_pos = ng.nodes.new("GeometryNodeInputNamedAttribute")
    na_pos.data_type = "FLOAT_VECTOR"
    na_pos.inputs["Name"].default_value = _ATTR_POS_NAME

    na_w = ng.nodes.new("GeometryNodeInputNamedAttribute")
    na_w.data_type = "FLOAT"
    na_w.inputs["Name"].default_value = _ATTR_WEIGHT_NAME

    mix = ng.nodes.new("ShaderNodeMix")
    mix.data_type = "VECTOR"

    setp = ng.nodes.new("GeometryNodeSetPosition")

    ng.links.new(gin.outputs["Geometry"], setp.inputs["Geometry"])
    ng.links.new(na_w.outputs["Attribute"], mix.inputs["Factor"])
    ng.links.new(pos_node.outputs["Position"], mix.inputs["A"])
    ng.links.new(na_pos.outputs["Attribute"], mix.inputs["B"])
    ng.links.new(mix.outputs["Result"], setp.inputs["Position"])
    ng.links.new(setp.outputs["Geometry"], gout.inputs["Geometry"])
    return ng


def _place_cloth_modifier_in_stack(mesh_obj) -> bpy.types.Modifier:
    """Ensure XPBD_Cloth GeometryNodes modifier exists right after ARMATURE and before SUBSURF."""
    ng = _ensure_shared_cloth_geonodes_group()
    mod = mesh_obj.modifiers.get(_MODIFIER_NAME)
    if mod is None or mod.type != "NODES":
        if mod is not None:
            mesh_obj.modifiers.remove(mod)
        mod = mesh_obj.modifiers.new(_MODIFIER_NAME, "NODES")
    mod.node_group = ng
    mod.show_viewport = True
    mod.show_render = True

    # Find target index: right after last ARMATURE modifier (or 0 if none)
    mods = mesh_obj.modifiers
    cur_idx = -1
    last_arm_idx = -1
    for i, m in enumerate(mods):
        if m == mod:
            cur_idx = i
        elif m.type == "ARMATURE":
            last_arm_idx = i
    target_idx = (last_arm_idx + 1) if last_arm_idx >= 0 else 0
    if cur_idx < target_idx:
        target_idx -= 1
    if cur_idx >= 0 and cur_idx != target_idx:
        try:
            mods.move(cur_idx, target_idx)
        except Exception:
            pass
    return mod


def _ensure_mesh_attributes(mesh_obj, rest_pos_local: np.ndarray, weights: np.ndarray) -> None:
    me = mesh_obj.data
    n = len(me.vertices)
    attr_p = me.attributes.get(_ATTR_POS_NAME)
    if attr_p is None or attr_p.domain != "POINT" or attr_p.data_type != "FLOAT_VECTOR":
        if attr_p is not None:
            me.attributes.remove(attr_p)
        attr_p = me.attributes.new(_ATTR_POS_NAME, "FLOAT_VECTOR", "POINT")
    attr_p.data.foreach_set("vector", np.ascontiguousarray(rest_pos_local, dtype=np.float32).ravel())

    attr_w = me.attributes.get(_ATTR_WEIGHT_NAME)
    if attr_w is None or attr_w.domain != "POINT" or attr_w.data_type != "FLOAT":
        if attr_w is not None:
            me.attributes.remove(attr_w)
        attr_w = me.attributes.new(_ATTR_WEIGHT_NAME, "FLOAT", "POINT")
    attr_w.data.foreach_set("value", np.ascontiguousarray(weights, dtype=np.float32).ravel())


def _eval_grab_falloff(u: float, mode: str) -> float:
    u = clamp(float(u), 0.0, 1.0)
    if mode == "CONSTANT":
        return 1.0
    if mode == "LINEAR":
        return 1.0 - u
    if mode == "SHARP":
        t = 1.0 - u
        return t * t
    return (1.0 - u) * (1.0 - u) * (1.0 + 2.0 * u)


class ClothMeshSession:
    """Manages native XpbdClothSolver, proxy state, and non-destructive GeoNodes writeback for one mesh."""

    def __init__(self, mesh_name: str, lib_path: Optional[str] = None) -> None:
        self.mesh_name: str = mesh_name
        self.solver: Optional[XpbdClothSolver] = XpbdClothSolver(lib_path=lib_path)
        self.proxy: Optional[ClothProxyData] = None
        self.proxy_dirty: bool = True

        # Cached NumPy buffers (zero alloc during 60Hz loop)
        self._rest_render_co = np.zeros((0, 3), dtype=np.float32)
        self._ref_pos_w = np.zeros((0, 3), dtype=np.float32)
        self._ref_n_w = np.zeros((0, 3), dtype=np.float32)
        self._proxy_pos_w = np.zeros((0, 3), dtype=np.float32)
        self._out_local_co = np.zeros((0, 3), dtype=np.float32)
        self._w2l_mat4 = np.zeros((16,), dtype=np.float32)
        self._last_eff_influence: float = -1.0
        self._settings_buf = None
        self._mod_placed: bool = False
        self._lbs_tables: Dict[str, Tuple[List[str], np.ndarray, np.ndarray]] = {}
        self._lbs_arm_key: str = ""

        # Grab state
        self.grab_active: bool = False
        self.grab_plane_origin: Vector = Vector((0.0, 0.0, 0.0))
        self.grab_target_world: Vector = Vector((0.0, 0.0, 0.0))
        self.grab_items: List[Tuple[int, Vector, float]] = []
        self._grab_targets_np = np.zeros((0, 3), dtype=np.float32)

        self.last_step_ms: float = 0.0
        self.last_deform_ms: float = 0.0

    def close(self) -> None:
        if self.solver is not None:
            self.solver.close()
            self.solver = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def mark_dirty(self) -> None:
        self.proxy_dirty = True

    def ensure_built(
        self,
        owner_obj,
        cloth_cfg,
        arm_obj=None,
        force_repin: bool = False,
        preserve_state: bool = True,
    ) -> bool:
        if self.solver is None or not self.solver.has_cloth_api:
            return False
        mesh_obj = getattr(cloth_cfg, "mesh_object", None)
        if mesh_obj is None or mesh_obj.type != "MESH" or mesh_obj.data is None:
            return False
        self.mesh_name = mesh_obj.name
        if not self.proxy_dirty and self.proxy is not None:
            if len(mesh_obj.data.vertices) != self.proxy.render_vert_count:
                self.proxy_dirty = True
            else:
                return True

        self.build(
            owner_obj,
            cloth_cfg,
            arm_obj=arm_obj,
            force_repin=force_repin,
            preserve_state=preserve_state,
        )
        return self.proxy is not None

    def build(
        self,
        owner_obj,
        cloth_cfg,
        arm_obj=None,
        force_repin: bool = False,
        preserve_state: bool = False,
    ) -> None:
        mesh_obj = getattr(cloth_cfg, "mesh_object", None)
        if self.solver is None or mesh_obj is None or mesh_obj.type != "MESH":
            return

        # Capture previous live world positions & shell IDs so topology rebuilds during live sim transition smoothly
        old_proxy_rest = None
        old_live_world = None
        old_shell_id = None
        if preserve_state and self.proxy is not None and self.solver.get_particle_count() == len(self.proxy.proxy_rest_pos):
            old_p = self.get_proxy_world_positions()
            if len(old_p) > 0 and np.all(np.isfinite(old_p)):
                old_proxy_rest = self.proxy.proxy_rest_pos.copy()
                old_live_world = old_p.copy()
                old_shell_id = self.proxy.proxy_shell_id.copy()

        self.proxy_dirty = False
        self._mod_placed = False
        self._lbs_tables.clear()
        self._lbs_arm_key = ""
        proxy = build_cloth_proxy(mesh_obj, cloth_cfg, arm_obj=arm_obj, force_repin=force_repin)
        self.proxy = proxy

        # Write diagnostic feedback onto cloth_cfg without triggering dirty recursion
        try:
            from ..properties import set_syncing_ui

            set_syncing_ui(True)
            try:
                m_cnt = int(len(getattr(proxy, "mountain_crease_edges", [])))
                v_cnt = int(len(getattr(proxy, "valley_crease_edges", [])))
                sp_mm = float(getattr(proxy, "uniform_spacing_m", 0.0)) * 1000.0
                if proxy.effective_mode == "UNIFORM_GRID" and sp_mm > 0.1:
                    edge_desc = f"{m_cnt}M/{v_cnt}V/{len(proxy.panel_edges)}pl"
                    mode_tag = f"Uniform Grid {sp_mm:.0f}mm"
                    base_sum = proxy.report.summary_text().replace("Uniform Grid", mode_tag, 1)
                else:
                    edge_desc = f"{len(proxy.crease_edges)}cr/{len(proxy.panel_edges)}pl"
                    base_sum = proxy.report.summary_text()
                cloth_cfg.detected_summary = (
                    f"{base_sum} · {len(proxy.proxy_rest_pos)}p/{proxy.render_vert_count}v ({edge_desc})"
                )
                cloth_cfg.sim_vert_count = int(len(proxy.proxy_rest_pos))
                cloth_cfg.shell_count = int(proxy.report.main_shells)
                if hasattr(cloth_cfg, "actual_spacing_mm"):
                    cloth_cfg.actual_spacing_mm = float(sp_mm)
                if hasattr(cloth_cfg, "crease_edge_count"):
                    cloth_cfg.crease_edge_count = int(len(proxy.crease_edges))
                if hasattr(cloth_cfg, "panel_edge_count"):
                    cloth_cfg.panel_edge_count = int(len(proxy.panel_edges))
                if not cloth_cfg.anchor_bone and proxy.anchor_bone_name:
                    cloth_cfg.anchor_bone = proxy.anchor_bone_name
            finally:
                set_syncing_ui(False)
        except Exception:
            pass

        n_p = len(proxy.proxy_rest_pos)
        n_rv = proxy.render_vert_count
        self._ref_pos_w = np.zeros((n_p, 3), dtype=np.float32)
        self._ref_n_w = np.zeros((n_p, 3), dtype=np.float32)
        self._proxy_pos_w = np.zeros((n_p, 3), dtype=np.float32)
        self._out_local_co = np.zeros((n_rv, 3), dtype=np.float32)
        self._rest_render_co = np.empty(n_rv * 3, dtype=np.float32)
        mesh_obj.data.vertices.foreach_get("co", self._rest_render_co)
        self._rest_render_co = self._rest_render_co.reshape((n_rv, 3))

        self.solver.clear()
        self.sync_settings(owner_obj, cloth_cfg)

        self.solver.set_particles(
            n_p,
            np.ascontiguousarray(proxy.proxy_rest_pos, dtype=np.float32),
            np.ascontiguousarray(proxy.proxy_inv_mass, dtype=np.float32),
            retention_comp=np.ascontiguousarray(proxy.proxy_retention_comp, dtype=np.float32),
            backstop_dist=np.ascontiguousarray(proxy.proxy_backstop_dist, dtype=np.float32),
            backstop_inward=np.ascontiguousarray(proxy.proxy_backstop_inward, dtype=np.float32),
            shell_id=np.ascontiguousarray(proxy.proxy_shell_id, dtype=np.int32),
        )
        self.solver.set_triangles(
            np.ascontiguousarray(proxy.proxy_tris, dtype=np.int32),
            len(proxy.proxy_tris),
        )
        self.solver.set_stretch_constraints(
            np.ascontiguousarray(proxy.stretch_pairs, dtype=np.int32),
            np.ascontiguousarray(proxy.stretch_rest, dtype=np.float32),
            np.ascontiguousarray(proxy.stretch_comp, dtype=np.float32),
            np.ascontiguousarray(proxy.compress_comp, dtype=np.float32),
            len(proxy.stretch_pairs),
        )
        self.solver.set_bend_constraints(
            np.ascontiguousarray(proxy.bend_quads, dtype=np.int32),
            np.ascontiguousarray(proxy.bend_rest_angles, dtype=np.float32),
            np.ascontiguousarray(proxy.bend_comp, dtype=np.float32),
            len(proxy.bend_quads),
        )
        self.solver.set_tether_constraints(
            np.ascontiguousarray(proxy.tether_pairs, dtype=np.int32),
            np.ascontiguousarray(proxy.tether_max_dists, dtype=np.float32),
            np.ascontiguousarray(proxy.tether_comp, dtype=np.float32),
            len(proxy.tether_pairs),
        )
        self.solver.set_bind_records(proxy.bind_records, n_rv)
        self.solver.compile_topology()

        _ensure_mesh_attributes(mesh_obj, self._rest_render_co, proxy.render_blend_weights)
        _place_cloth_modifier_in_stack(mesh_obj)
        self._mod_placed = True
        self._last_eff_influence = 1.0

        self.sync_reference_targets(arm_obj, cloth_cfg)
        self.solver.snap_to_targets()

        # Transfer previous live world pose per-shell onto the rebuilt proxy when preserve_state is active
        if old_proxy_rest is not None and old_live_world is not None and self.solver.has_live_update_api:
            try:
                global_kd = KDTree(len(old_proxy_rest))
                for i in range(len(old_proxy_rest)):
                    global_kd.insert(Vector(old_proxy_rest[i].tolist()), i)
                global_kd.balance()

                shell_kds: Dict[int, Tuple[KDTree, np.ndarray]] = {}
                if old_shell_id is not None and len(old_shell_id) == len(old_proxy_rest):
                    for sid in np.unique(old_shell_id):
                        idxs = np.nonzero(old_shell_id == sid)[0]
                        if len(idxs) > 0:
                            skd = KDTree(len(idxs))
                            for li, gi in enumerate(idxs):
                                skd.insert(Vector(old_proxy_rest[int(gi)].tolist()), li)
                            skd.balance()
                            shell_kds[int(sid)] = (skd, idxs)

                transferred = np.empty((n_p, 3), dtype=np.float32)
                for i in range(n_p):
                    if proxy.proxy_inv_mass[i] <= 0.0:
                        transferred[i] = self._ref_pos_w[i]
                        continue
                    sid = int(proxy.proxy_shell_id[i]) if i < len(proxy.proxy_shell_id) else 0
                    pt_v = Vector(proxy.proxy_rest_pos[i].tolist())
                    if sid in shell_kds:
                        skd, idxs = shell_kds[sid]
                        hits = skd.find_n(pt_v, min(4, len(idxs)))
                        mapped_hits = [(int(idxs[li]), dist) for (_co, li, dist) in hits]
                    else:
                        hits = global_kd.find_n(pt_v, min(4, len(old_proxy_rest)))
                        mapped_hits = [(oidx, dist) for (_co, oidx, dist) in hits]
                    w_sum = 0.0
                    acc = np.zeros(3, dtype=np.float64)
                    for oidx, dist in mapped_hits:
                        wt = 1.0 / (dist + 0.004)
                        w_sum += wt
                        acc += old_live_world[oidx] * wt
                    transferred[i] = (acc / max(1e-8, w_sum)).astype(np.float32)
                self.solver.set_particle_positions_preserve(transferred, n_p, vel_damp=0.20)
            except Exception:
                pass

        self.write_back(owner_obj, cloth_cfg)

    def sync_material_params(self, owner_obj, cloth_cfg) -> None:
        """Update stretch/bend/pleat/retention/backstop/tether constraints live without rebuilding proxy."""
        if self.solver is None or not self.solver.has_cloth_api:
            return
        if self.proxy is None or self.proxy_dirty:
            return
        if not self.solver.has_live_update_api:
            self.mark_dirty()
            return
        mats = compute_cloth_material_arrays(self.proxy, cloth_cfg)
        self.proxy.stretch_comp = mats["stretch_comp"]
        self.proxy.compress_comp = mats["compress_comp"]
        self.proxy.bend_comp = mats["bend_comp"]
        self.proxy.tether_max_dists = mats["tether_max_dists"]
        self.proxy.proxy_retention_comp = mats["retention_comp"]
        self.proxy.proxy_backstop_dist = mats["backstop_dist"]
        self.proxy.proxy_backstop_inward = mats["backstop_inward"]

        if len(mats["stretch_comp"]) > 0:
            self.solver.update_stretch_compliances(
                np.ascontiguousarray(mats["stretch_comp"], dtype=np.float32),
                np.ascontiguousarray(mats["compress_comp"], dtype=np.float32),
                len(mats["stretch_comp"]),
            )
        if len(mats["bend_comp"]) > 0:
            self.solver.update_bend_compliances(
                np.ascontiguousarray(mats["bend_comp"], dtype=np.float32),
                len(mats["bend_comp"]),
            )
        if len(mats["tether_max_dists"]) > 0:
            self.solver.update_tether_params(
                np.ascontiguousarray(mats["tether_max_dists"], dtype=np.float32),
                None,
                len(mats["tether_max_dists"]),
            )
        n_p = len(mats["retention_comp"])
        if n_p > 0:
            self.solver.update_particle_limits(
                np.ascontiguousarray(mats["retention_comp"], dtype=np.float32),
                np.ascontiguousarray(mats["backstop_dist"], dtype=np.float32),
                np.ascontiguousarray(mats["backstop_inward"], dtype=np.float32),
                n_p,
            )
        self.sync_settings(owner_obj, cloth_cfg)

    def sync_settings(self, owner_obj, cloth_cfg) -> None:
        if self.solver is None or not self.solver.has_cloth_api:
            return
        sim_pg = owner_obj.xpbd_bone_physics
        if self._settings_buf is None:
            self._settings_buf = self.solver.default_settings()
        cfg = self._settings_buf
        cfg.substeps = int(clamp(getattr(cloth_cfg, "cloth_substeps", 6), 1, 32))
        cfg.solver_iterations = int(clamp(getattr(cloth_cfg, "solver_iterations", 2), 1, 16))
        cfg.max_delta = float(clamp(sim_pg.max_delta, 0.005, 0.25))
        cfg.gravity[:] = (float(sim_pg.gravity[0]), float(sim_pg.gravity[1]), float(sim_pg.gravity[2]))
        cfg.wind_direction[:] = (
            float(sim_pg.wind_direction[0]),
            float(sim_pg.wind_direction[1]),
            float(sim_pg.wind_direction[2]),
        )
        cfg.wind_strength = float(sim_pg.wind_strength)
        cfg.wind_turbulence = float(sim_pg.wind_turbulence)
        cfg.wind_frequency = float(sim_pg.wind_frequency)

        cfg.damping = float(cloth_cfg.damping)
        cfg.aero_drag = float(cloth_cfg.aero_drag)
        cfg.aero_lift = float(cloth_cfg.aero_lift)
        cfg.gravity_scale = float(cloth_cfg.gravity_scale)
        cfg.wind_scale = float(cloth_cfg.wind_scale)
        cfg.max_velocity = float(sim_pg.max_linear_velocity)
        inward_pad = float(getattr(self.proxy, "inward_collision_pad", 0.0)) if self.proxy is not None else 0.0
        cfg.collision_thickness = float(cloth_cfg.collision_thickness) + inward_pad
        cfg.friction = float(cloth_cfg.friction)
        cfg.collision_mask = int(cloth_cfg.collision_mask) & 0xFFFFFFFF
        cfg.enable_self_collision = 1 if cloth_cfg.enable_self_collision else 0
        cfg.self_collision_radius = float(cloth_cfg.self_collision_radius)
        cfg.global_stretch_compliance = stiffness_to_compliance(float(cloth_cfg.stretch_stiffness)) * 0.002
        cfg.global_compress_compliance = -1.0
        b_st = float(cloth_cfg.bend_stiffness)
        cfg.global_bend_compliance = stiffness_to_compliance(max(0.02, b_st)) * 0.25 if b_st > 0.005 else 10.0
        cfg.shape_retention_scale = 1.0
        cfg.backstop_scale = 1.0
        self.solver.set_settings(cfg)

    def sync_reference_targets(self, arm_obj, cloth_cfg, arm_xform: Optional[Matrix] = None) -> None:
        """Compute current world-space reference positions & normals for every proxy particle."""
        if self.solver is None or self.proxy is None:
            return
        mesh_obj = getattr(cloth_cfg, "mesh_object", None)
        if mesh_obj is None:
            return

        proxy = self.proxy
        n_p = len(proxy.proxy_rest_pos)
        mesh_world = mesh_obj.matrix_world

        if arm_obj is None or arm_obj.type != "ARMATURE":
            rot3 = mesh_world.to_3x3().to_quaternion().to_matrix()
            m_np = np.array(mesh_world, dtype=np.float32)
            r_np = np.array(rot3, dtype=np.float32)
            self._ref_pos_w[:] = (proxy.proxy_rest_pos @ m_np[:3, :3].T) + m_np[:3, 3]
            self._ref_n_w[:] = proxy.proxy_rest_n @ r_np.T
            self.solver.set_reference_targets_bulk(self._ref_pos_w, self._ref_n_w, n_p)
            return

        if arm_xform is None:
            arm_xform = arm_obj.matrix_world
        pose_bones = arm_obj.pose.bones
        bones = arm_obj.data.bones

        # Map mesh local -> armature rest space -> deformed bone pose -> world
        # Note: use arm_obj.matrix_world.inverted() @ mesh_world for mesh-to-arm rest placement
        mesh_to_arm = arm_obj.matrix_world.inverted_safe() @ mesh_world
        coupling = getattr(cloth_cfg, "coupling_mode", "COLLIDER_DRIVEN")

        bone_delta_cache: Dict[str, Matrix] = {}

        def _get_bone_world_delta(bname: str) -> Optional[Matrix]:
            m = bone_delta_cache.get(bname)
            if m is not None:
                return m
            pb = pose_bones.get(bname)
            b = bones.get(bname)
            if pb is None or b is None:
                return None
            # arm_xform @ (pbone.matrix @ bone.matrix_local^-1) @ mesh_to_arm
            m = arm_xform @ pb.matrix @ b.matrix_local.inverted_safe() @ mesh_to_arm
            bone_delta_cache[bname] = m
            return m

        anc_name = (getattr(cloth_cfg, "anchor_bone", "") or proxy.anchor_bone_name or "").strip()
        anc_mat = _get_bone_world_delta(anc_name) if anc_name else None
        if anc_mat is None:
            anc_mat = arm_xform @ mesh_to_arm

        if coupling == "BONE_GUIDED":
            weight_table = proxy.proxy_bone_weights
        else:
            weight_table = proxy.proxy_core_weights

        # Build / cache compact vectorized LBS tables once per (coupling, anchor) -> 35x faster than Python loop!
        lbs_key = f"{coupling}:{anc_name}"
        if self._lbs_arm_key != arm_obj.name:
            self._lbs_tables.clear()
            self._lbs_arm_key = arm_obj.name
        cached_lbs = self._lbs_tables.get(lbs_key)
        if cached_lbs is None:
            bone_to_idx: Dict[str, int] = {anc_name: 0}
            bone_names: List[str] = [anc_name]
            idx_arr = np.zeros((n_p, 4), dtype=np.int32)
            w_arr = np.zeros((n_p, 4), dtype=np.float32)
            for pi in range(n_p):
                ws = weight_table[pi] if pi < len(weight_table) else ()
                valid_w = [(bn, float(wt)) for (bn, wt) in ws if bn in bones and float(wt) > 1e-5]
                if not valid_w:
                    idx_arr[pi, 0] = 0
                    w_arr[pi, 0] = 1.0
                else:
                    s_w = sum(wt for _, wt in valid_w[:4])
                    inv_sw = 1.0 / max(1e-6, s_w)
                    for k, (bn, wt) in enumerate(valid_w[:4]):
                        bi = bone_to_idx.get(bn)
                        if bi is None:
                            bi = len(bone_names)
                            bone_to_idx[bn] = bi
                            bone_names.append(bn)
                        idx_arr[pi, k] = bi
                        w_arr[pi, k] = wt * inv_sw
            cached_lbs = (bone_names, idx_arr, w_arr)
            self._lbs_tables[lbs_key] = cached_lbs

        bone_names, idx_arr, w_arr = cached_lbs
        if len(bone_names) == 1:
            m_np = np.array(anc_mat, dtype=np.float32)
            r3 = anc_mat.to_3x3().normalized()
            r_np = np.array(r3, dtype=np.float32)
            self._ref_pos_w[:] = (proxy.proxy_rest_pos @ m_np[:3, :3].T) + m_np[:3, 3]
            self._ref_n_w[:] = proxy.proxy_rest_n @ r_np.T
        else:
            n_b = len(bone_names)
            m_bones = np.empty((n_b, 4, 4), dtype=np.float32)
            m_bones[0] = np.array(anc_mat, dtype=np.float32)
            for bi in range(1, n_b):
                bm = _get_bone_world_delta(bone_names[bi])
                m_bones[bi] = np.array(bm if bm is not None else anc_mat, dtype=np.float32)
            m_p = np.einsum("pk,pkij->pij", w_arr, m_bones[idx_arr])
            self._ref_pos_w[:] = np.einsum("pij,pj->pi", m_p[:, :3, :3], proxy.proxy_rest_pos) + m_p[:, :3, 3]
            rn = np.einsum("pij,pj->pi", m_p[:, :3, :3], proxy.proxy_rest_n)
            rn /= np.maximum(np.linalg.norm(rn, axis=1, keepdims=True), 1e-8)
            self._ref_n_w[:] = rn

        self.solver.set_reference_targets_bulk(self._ref_pos_w, self._ref_n_w, n_p)

    def prepare_for_global_step(
        self,
        owner_obj,
        cloth_cfg,
        arm_obj=None,
        arm_xform: Optional[Matrix] = None,
        reset_vel: bool = False,
        teleported: bool = False,
        delta_arm_pos: Optional[Vector] = None,
        fast_motion_locked: bool = False,
    ) -> bool:
        """Prepare cloth state & reference targets before a unified XpbdGlobalWorld step."""
        if not self.ensure_built(owner_obj, cloth_cfg, arm_obj=arm_obj):
            return False
        if self.solver is None or self.proxy is None:
            return False

        sim_pg = owner_obj.xpbd_bone_physics
        self.sync_settings(owner_obj, cloth_cfg)

        if not teleported and not reset_vel and delta_arm_pos is not None:
            if sim_pg.global_inertia_scale < 0.999 and delta_arm_pos.length_squared > 1e-10:
                d_tr = delta_arm_pos * (1.0 - float(sim_pg.global_inertia_scale))
                self.solver.translate_dynamic((d_tr.x, d_tr.y, d_tr.z))

        self.sync_reference_targets(arm_obj, cloth_cfg, arm_xform=arm_xform)
        if teleported or reset_vel or fast_motion_locked:
            self.solver.snap_to_targets()
        return True

    def step(
        self,
        owner_obj,
        cloth_cfg,
        dt: float,
        colliders_arr=None,
        collider_count: int = 0,
        arm_obj=None,
        arm_xform: Optional[Matrix] = None,
        reset_vel: bool = False,
        teleported: bool = False,
        delta_arm_pos: Optional[Vector] = None,
        fast_motion_locked: bool = False,
    ) -> None:
        if not self.prepare_for_global_step(
            owner_obj,
            cloth_cfg,
            arm_obj=arm_obj,
            arm_xform=arm_xform,
            reset_vel=reset_vel,
            teleported=teleported,
            delta_arm_pos=delta_arm_pos,
            fast_motion_locked=fast_motion_locked,
        ):
            return

        if dt > 1e-6 and not fast_motion_locked:
            self.solver.set_colliders_array(colliders_arr, collider_count)
            t0 = time.perf_counter()
            self.solver.step(float(dt))
            self.last_step_ms = (time.perf_counter() - t0) * 1e3

        self.write_back(owner_obj, cloth_cfg)

    def write_back(self, owner_obj, cloth_cfg) -> None:
        if self.solver is None or self.proxy is None:
            return
        mesh_obj = getattr(cloth_cfg, "mesh_object", None)
        if mesh_obj is None or mesh_obj.type != "MESH" or mesh_obj.data is None:
            return

        t0 = time.perf_counter()
        sim_pg = owner_obj.xpbd_bone_physics
        inf = clamp(float(sim_pg.influence), 0.0, 1.0)
        me = mesh_obj.data
        n_rv = self.proxy.render_vert_count
        if len(me.vertices) != n_rv:
            return

        # Keep attribute weights synced with influence
        if abs(inf - self._last_eff_influence) > 1e-4:
            attr_w = me.attributes.get(_ATTR_WEIGHT_NAME)
            if attr_w is not None:
                eff_w = np.ascontiguousarray(self.proxy.render_blend_weights * inf, dtype=np.float32)
                attr_w.data.foreach_set("value", eff_w)
            self._last_eff_influence = inf

        mod = mesh_obj.modifiers.get(_MODIFIER_NAME)
        if mod is None or mod.type != "NODES" or not self._mod_placed:
            mod = _place_cloth_modifier_in_stack(mesh_obj)
            self._mod_placed = True
        if not mod.show_viewport:
            mod.show_viewport = True

        w2l = mesh_obj.matrix_world.inverted_safe()
        self._w2l_mat4[0:4] = w2l[0]
        self._w2l_mat4[4:8] = w2l[1]
        self._w2l_mat4[8:12] = w2l[2]
        self._w2l_mat4[12:16] = w2l[3]

        written = self.solver.deform_render_mesh(self._w2l_mat4, self._out_local_co, n_rv)
        if written > 0:
            attr_p = me.attributes.get(_ATTR_POS_NAME)
            if attr_p is None:
                _ensure_mesh_attributes(mesh_obj, self._rest_render_co, self.proxy.render_blend_weights * inf)
                attr_p = me.attributes.get(_ATTR_POS_NAME)
            attr_p.data.foreach_set("vector", self._out_local_co.ravel())
            me.update()
        self.last_deform_ms = (time.perf_counter() - t0) * 1e3

    def reset_to_rest(self, owner_obj, cloth_cfg, arm_obj=None) -> None:
        if not self.ensure_built(owner_obj, cloth_cfg, arm_obj=arm_obj):
            return
        self.end_grab()
        self.sync_reference_targets(arm_obj, cloth_cfg)
        self.solver.snap_to_targets()
        self.write_back(owner_obj, cloth_cfg)

    def restore_base_pose(self, cloth_cfg) -> None:
        """Reset live GeoNodes attribute back to exact rest coordinates."""
        mesh_obj = getattr(cloth_cfg, "mesh_object", None)
        if mesh_obj is None or mesh_obj.type != "MESH" or mesh_obj.data is None:
            return
        me = mesh_obj.data
        attr_p = me.attributes.get(_ATTR_POS_NAME)
        if attr_p is not None and len(self._rest_render_co) == len(me.vertices):
            attr_p.data.foreach_set("vector", self._rest_render_co.ravel())
            me.update()

    def get_proxy_world_positions(self) -> np.ndarray:
        if self.solver is None or self.proxy is None:
            return np.zeros((0, 3), dtype=np.float32)
        n_p = len(self.proxy.proxy_rest_pos)
        if len(self._proxy_pos_w) != n_p:
            self._proxy_pos_w = np.zeros((n_p, 3), dtype=np.float32)
        self.solver.get_particle_positions(self._proxy_pos_w, n_p)
        return self._proxy_pos_w

    # ------------------------------------------------------------------
    # Ray picking & Proportional 3D Grab
    # ------------------------------------------------------------------
    def pick_particle_by_ray(self, ray_origin: Vector, ray_dir: Vector, max_distance: float = 20.0, pad: float = 0.035) -> Optional[dict]:
        if self.solver is None or self.proxy is None or ray_dir.length_squared < 1e-10:
            return None
        rd = ray_dir.normalized()
        pts = self.get_proxy_world_positions()
        if len(pts) == 0:
            return None
        inv_m = self.proxy.proxy_inv_mass

        best_idx = -1
        best_score = 1e30
        best_t = 0.0
        best_pt = Vector((0.0, 0.0, 0.0))

        for i in range(len(pts)):
            if inv_m[i] <= 0.0:
                continue
            p = Vector((float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])))
            diff = p - ray_origin
            t = clamp(rd.dot(diff), 0.0, max_distance)
            dist = (ray_origin + rd * t - p).length
            if dist <= pad:
                score = t + dist * 2.5
                if score < best_score:
                    best_score = score
                    best_idx = i
                    best_t = t
                    best_pt = p
        if best_idx < 0:
            return None
        return {
            "particle_idx": best_idx,
            "hit_world": best_pt,
            "distance": best_t,
            "mesh_name": self.mesh_name,
        }

    def begin_grab(self, owner_obj, particle_idx: int, hit_world: Vector) -> bool:
        if self.solver is None or self.proxy is None:
            return False
        sim_pg = owner_obj.xpbd_bone_physics
        radius = max(0.0, float(getattr(sim_pg, "grab_radius", 0.18)))
        falloff = getattr(sim_pg, "grab_falloff", "SMOOTH")
        strength = clamp(float(getattr(sim_pg, "grab_strength", 0.85)), 0.05, 1.0)
        base_comp = 0.0001 + ((1.0 - strength) ** 2) * 0.01

        pts = self.get_proxy_world_positions()
        inv_m = self.proxy.proxy_inv_mass
        items: List[Tuple[int, Vector, float]] = [(particle_idx, hit_world.copy(), 1.0)]
        if radius > 1e-4:
            for i in range(len(pts)):
                if i == particle_idx or inv_m[i] <= 0.0:
                    continue
                p = Vector((float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])))
                d = (p - hit_world).length
                if d <= radius:
                    w = _eval_grab_falloff(d / radius, falloff)
                    if w > 0.02:
                        items.append((i, p, w))

        m = len(items)
        idx_np = np.array([it[0] for it in items], dtype=np.int32)
        tgt_np = np.array([tuple(it[1]) for it in items], dtype=np.float32)
        comp_np = np.array([max(base_comp, 1e-5) / max(it[2] * it[2], 0.02) for it in items], dtype=np.float32)
        damp_np = np.array([8.0 * it[2] for it in items], dtype=np.float32)
        self.solver.set_grab_multi(idx_np, tgt_np, comp_np, damp_np, m)

        self.grab_items = items
        self.grab_plane_origin = hit_world.copy()
        self.grab_target_world = hit_world.copy()
        self.grab_active = True
        return True

    def update_grab_ray(self, ray_origin: Vector, ray_dir: Vector, camera_forward: Vector) -> None:
        if not self.grab_active or self.solver is None or ray_dir.length_squared < 1e-10:
            return
        plane_n = camera_forward.normalized() if camera_forward.length_squared > 1e-8 else ray_dir.normalized()
        rd = ray_dir.normalized()
        denom = rd.dot(plane_n)
        if abs(denom) < 1e-4:
            return
        t = (self.grab_plane_origin - ray_origin).dot(plane_n) / denom
        if t <= 0.02 or t > 40.0:
            return
        target = ray_origin + rd * t
        self.grab_target_world = target.copy()
        delta = target - self.grab_plane_origin
        m = len(self.grab_items)
        if len(self._grab_targets_np) < m:
            self._grab_targets_np = np.zeros((max(m, 32), 3), dtype=np.float32)
        for k, (_pidx, init_p, w) in enumerate(self.grab_items):
            tp = init_p + delta * w
            self._grab_targets_np[k, 0] = tp.x
            self._grab_targets_np[k, 1] = tp.y
            self._grab_targets_np[k, 2] = tp.z
        self.solver.update_grab_targets_multi(self._grab_targets_np[:m], m)

    def end_grab(self) -> None:
        self.grab_active = False
        self.grab_items.clear()
        if self.solver is not None:
            self.solver.clear_grab()
