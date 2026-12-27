"""Keyframe bake, MDD point-cache bake, and Shape-Key cloth bake utilities (Blender 5.3 compatible)."""

from __future__ import annotations

import os
from pathlib import Path
import struct
from typing import Dict, List, Set

import bpy
import numpy as np

from .action_utils import remove_pose_bone_fcurves
from .manager import SimulationManager
from .xpbd_bridge import BodyMode


_MDD_MODIFIER_NAME = "XPBD_Cloth_Cache"
_LIVE_CLOTH_MOD_NAME = "XPBD_Cloth"
_SHAPE_KEY_PREFIX = "XPBD_F"


def write_mdd_file(filepath: str, fps: float, frames_xyz: List[np.ndarray]) -> str:
    """Write standard big-endian .mdd point cache readable by Blender MESH_CACHE (POS_Y / POS_Z)."""
    if not frames_xyz:
        raise ValueError("No frames to write to MDD")
    n_frames = len(frames_xyz)
    n_verts = int(frames_xyz[0].shape[0])
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    times = (np.arange(n_frames, dtype=np.float32) / max(1.0, float(fps))).astype(">f4")
    with open(out_path, "wb") as f:
        f.write(struct.pack(">2i", n_frames, n_verts))
        f.write(times.tobytes())
        for arr in frames_xyz:
            f.write(np.ascontiguousarray(arr, dtype=">f4").tobytes())
    return str(out_path)


def _resolve_mdd_filepath(mesh_obj, cloth_cfg) -> str:
    custom = (getattr(cloth_cfg, "cache_filepath", "") or "").strip()
    if custom:
        return bpy.path.abspath(custom)
    safe_name = "".join(c if (c.isalnum() or c in "-_") else "_" for c in mesh_obj.name)
    if bpy.data.filepath:
        base_dir = Path(bpy.data.filepath).parent / "xpbd_cloth_cache"
    else:
        base_dir = Path(bpy.app.tempdir) / "xpbd_cloth_cache"
    return str(base_dir / f"{safe_name}_xpbd.mdd")


def _apply_cloth_baked_mdd(mesh_obj, cloth_cfg, mdd_path: str, frame_start: int) -> None:
    live_mod = mesh_obj.modifiers.get(_LIVE_CLOTH_MOD_NAME)
    if live_mod is not None:
        live_mod.show_viewport = False
        live_mod.show_render = False

    mod = mesh_obj.modifiers.get(_MDD_MODIFIER_NAME)
    if mod is None or mod.type != "MESH_CACHE":
        if mod is not None:
            mesh_obj.modifiers.remove(mod)
        mod = mesh_obj.modifiers.new(_MDD_MODIFIER_NAME, "MESH_CACHE")
    mod.cache_format = "MDD"
    mod.filepath = mdd_path
    mod.deform_mode = "OVERWRITE"
    mod.forward_axis = "POS_Y"
    mod.up_axis = "POS_Z"
    mod.frame_start = float(frame_start)
    mod.frame_scale = 1.0
    mod.show_viewport = True
    mod.show_render = True

    # Place right after last ARMATURE modifier (and before SUBSURF)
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

    from ..properties import set_syncing_ui

    set_syncing_ui(True)
    try:
        cloth_cfg.cache_filepath = mdd_path
    finally:
        set_syncing_ui(False)


def _apply_cloth_baked_shape_keys(mesh_obj, frame_start: int, frames_xyz: List[np.ndarray]) -> None:
    live_mod = mesh_obj.modifiers.get(_LIVE_CLOTH_MOD_NAME)
    if live_mod is not None:
        live_mod.show_viewport = False
        live_mod.show_render = False

    # Clear previous XPBD shape keys
    clear_cloth_shape_keys(mesh_obj)

    if mesh_obj.data.shape_keys is None:
        mesh_obj.shape_key_add(name="Basis", from_mix=False)
    sk_data = mesh_obj.data.shape_keys
    if sk_data.animation_data is None:
        sk_data.animation_data_create()

    n_v = len(mesh_obj.data.vertices)
    prev_kb = None
    for idx, arr in enumerate(frames_xyz):
        f = int(frame_start) + idx
        kb = mesh_obj.shape_key_add(name=f"{_SHAPE_KEY_PREFIX}{f}", from_mix=False)
        if len(arr) == n_v:
            kb.data.foreach_set("co", np.ascontiguousarray(arr, dtype=np.float32).ravel())
        kb.value = 0.0
        kb.keyframe_insert(data_path="value", frame=f - 1)
        kb.value = 1.0
        kb.keyframe_insert(data_path="value", frame=f)
        kb.value = 0.0
        kb.keyframe_insert(data_path="value", frame=f + 1)
        prev_kb = kb
    _ = prev_kb


def clear_cloth_shape_keys(mesh_obj) -> int:
    if mesh_obj is None or mesh_obj.type != "MESH" or mesh_obj.data.shape_keys is None:
        return 0
    sk_data = mesh_obj.data.shape_keys
    removed = 0
    for kb in list(sk_data.key_blocks):
        if kb.name.startswith(_SHAPE_KEY_PREFIX):
            mesh_obj.shape_key_remove(kb)
            removed += 1
    if len(sk_data.key_blocks) == 1 and sk_data.key_blocks[0].name == "Basis":
        mesh_obj.shape_key_remove(sk_data.key_blocks[0])
    return removed


def clear_cloth_mesh_cache(owner_obj, cloth_cfg) -> int:
    """Remove baked MESH_CACHE modifier or Shape Keys and re-enable live XPBD_Cloth modifier."""
    if cloth_cfg is None:
        return 0
    mesh_obj = getattr(cloth_cfg, "mesh_object", None)
    if mesh_obj is None or mesh_obj.type != "MESH":
        return 0
    removed = 0
    mod = mesh_obj.modifiers.get(_MDD_MODIFIER_NAME)
    if mod is not None:
        mesh_obj.modifiers.remove(mod)
        removed += 1
    removed += clear_cloth_shape_keys(mesh_obj)

    live_mod = mesh_obj.modifiers.get(_LIVE_CLOTH_MOD_NAME)
    if live_mod is not None:
        live_mod.show_viewport = True
        live_mod.show_render = True
    return removed


def _record_cloth_frame_positions(cloth_sess, cloth_cfg, mesh_obj) -> np.ndarray:
    """Return (N_verts, 3) float32 local positions for baking (mixing ARMATURE rest if partial mask)."""
    n_rv = len(mesh_obj.data.vertices)
    out = cloth_sess._out_local_co
    if len(out) == n_rv:
        return out.copy()
    arr = np.empty(n_rv * 3, dtype=np.float32)
    mesh_obj.data.vertices.foreach_get("co", arr)
    return arr.reshape((n_rv, 3))


def bake_cloth_mesh_cache(
    context,
    owner_obj,
    cloth_cfg,
    frame_start: int,
    frame_end: int,
    preroll_frames: int = 20,
    subframes: int = 1,
) -> int:
    """Bake a single ClothMeshConfig (Armature-owned or Standalone) to MDD or Shape Keys."""
    if owner_obj is None or cloth_cfg is None:
        return 0
    mesh_obj = getattr(cloth_cfg, "mesh_object", None)
    if mesh_obj is None or mesh_obj.type != "MESH":
        return 0
    if frame_end < frame_start:
        frame_start, frame_end = frame_end, frame_start

    from ..properties import set_syncing_ui

    scene = context.scene
    mgr = SimulationManager.get_instance()
    fps = float(scene.render.fps) / max(1e-6, float(scene.render.fps_base))
    frame_dt = 1.0 / max(1.0, fps)
    subframes = max(1, int(subframes))
    sub_dt = frame_dt / float(subframes)
    orig_frame = int(scene.frame_current)
    sim_pg = owner_obj.xpbd_bone_physics

    is_standalone = (owner_obj.type == "MESH")
    if not is_standalone:
        ctrl = mgr.get_or_create_preview_ctrl(owner_obj)
        if ctrl.mode != "OFF":
            ctrl.restore(owner_obj)

    mgr.set_baking_active(True)
    frames_xyz: List[np.ndarray] = []
    try:
        scene.frame_set(int(frame_start))
        if is_standalone:
            cs = mgr.get_or_create_standalone_cloth_session(mesh_obj)
            cs.ensure_built(mesh_obj, cloth_cfg, arm_obj=None)
            mgr.reset_standalone_cloth(mesh_obj)
            for _ in range(max(0, int(preroll_frames))):
                mgr.step_standalone_cloth(mesh_obj, frame_dt, reset_vel=False)
            for f in range(int(frame_start), int(frame_end) + 1):
                scene.frame_set(f)
                for _sf in range(subframes):
                    mgr.step_standalone_cloth(mesh_obj, sub_dt, reset_vel=False)
                frames_xyz.append(_record_cloth_frame_positions(cs, cloth_cfg, mesh_obj))
        else:
            sess = mgr.get_or_create_session(owner_obj)
            sess.flush_async()
            sess.ensure_built(owner_obj, preserve_state=False)
            sess.reset_to_rest(owner_obj)
            sess.lock_animated_bones_cache = True
            cs = sess._get_or_create_cloth_session(mesh_obj)
            for _ in range(max(0, int(preroll_frames))):
                sess.step_and_write_back(owner_obj, frame_dt, reset_vel=False, frame_changed=False)
            for f in range(int(frame_start), int(frame_end) + 1):
                scene.frame_set(f)
                for sf in range(subframes):
                    sess.step_and_write_back(
                        owner_obj, sub_dt, reset_vel=False, frame_changed=(sf == 0)
                    )
                frames_xyz.append(_record_cloth_frame_positions(cs, cloth_cfg, mesh_obj))
            sess.lock_animated_bones_cache = False

        bake_mode = getattr(cloth_cfg, "bake_mode", "MDD")
        if bake_mode == "SHAPE_KEYS":
            _apply_cloth_baked_shape_keys(mesh_obj, int(frame_start), frames_xyz)
        else:
            mdd_path = _resolve_mdd_filepath(mesh_obj, cloth_cfg)
            write_mdd_file(mdd_path, fps, frames_xyz)
            _apply_cloth_baked_mdd(mesh_obj, cloth_cfg, mdd_path, int(frame_start))

        set_syncing_ui(True)
        try:
            sim_pg.live_viewport_sim = False
            sim_pg.sync_timeline_playback = False
            sim_pg.freeze_sim = False
            if not is_standalone:
                sim_pg.preview_motion_mode = "OFF"
        finally:
            set_syncing_ui(False)
    finally:
        if not is_standalone:
            sess_cur = mgr.get_session(owner_obj)
            if sess_cur is not None:
                sess_cur.lock_animated_bones_cache = False
        mgr.set_baking_active(False)
        scene.frame_set(orig_frame)

    return len(frames_xyz)


def bake_armature_physics(
    context,
    arm_obj,
    frame_start: int,
    frame_end: int,
    preroll_frames: int = 30,
    subframes: int = 1,
) -> int:
    """Simulate [frame_start..frame_end] with optional preroll and insert pose bone keyframes (+ cloth cache)."""
    if arm_obj is None:
        return 0
    if arm_obj.type == "MESH":
        sim_pg = arm_obj.xpbd_bone_physics
        if sim_pg.is_standalone_cloth and sim_pg.cloth_meshes:
            return bake_cloth_mesh_cache(
                context, arm_obj, sim_pg.cloth_meshes[0], frame_start, frame_end, preroll_frames, subframes
            )
        return 0
    if arm_obj.type != "ARMATURE":
        return 0
    if frame_end < frame_start:
        frame_start, frame_end = frame_end, frame_start

    from ..properties import set_syncing_ui

    scene = context.scene
    mgr = SimulationManager.get_instance()
    sess = mgr.get_or_create_session(arm_obj)
    sim_pg = arm_obj.xpbd_bone_physics

    fps = float(scene.render.fps) / max(1e-6, float(scene.render.fps_base))
    frame_dt = 1.0 / max(1.0, fps)
    subframes = max(1, int(subframes))
    sub_dt = frame_dt / float(subframes)
    orig_frame = int(scene.frame_current)

    # Restore preview motion if any before baking
    ctrl = mgr.get_or_create_preview_ctrl(arm_obj)
    if ctrl.mode != "OFF":
        ctrl.restore(arm_obj)

    include_cloth = bool(getattr(sim_pg, "bake_include_cloth", True)) and bool(sim_pg.cloth_meshes)
    active_cloth_cfgs = [
        c_cfg for c_cfg in sim_pg.cloth_meshes
        if c_cfg.enabled and getattr(c_cfg, "mesh_object", None) is not None
    ] if include_cloth else []
    cloth_buffers: Dict[int, List[np.ndarray]] = {
        int(c_cfg.mesh_object.session_uid): [] for c_cfg in active_cloth_cfgs
    }

    mgr.set_baking_active(True)
    sess.flush_async()
    keyed_bones = 0
    try:
        scene.frame_set(int(frame_start))
        sess.ensure_built(arm_obj, preserve_state=False)
        sess.reset_to_rest(arm_obj)
        sess.lock_animated_bones_cache = True

        key_targets = [mb for mb in sess.mapped_bodies if mb.mode != BodyMode.KINEMATIC]
        if not key_targets and not active_cloth_cfgs:
            return 0

        pose_bones = arm_obj.pose.bones
        for mb in key_targets:
            pb = pose_bones.get(mb.bone_name)
            if pb is not None:
                pb.rotation_mode = "QUATERNION"

        # Pre-roll settling at frame_start
        for _ in range(max(0, int(preroll_frames))):
            sess.step_and_write_back(arm_obj, frame_dt, reset_vel=False, frame_changed=False)

        # Bake loop (bone physics + lockstep cloth)
        for f in range(int(frame_start), int(frame_end) + 1):
            scene.frame_set(f)
            for sf in range(subframes):
                sess.step_and_write_back(
                    arm_obj,
                    sub_dt,
                    reset_vel=False,
                    frame_changed=(sf == 0),
                )
            for mb in key_targets:
                pb = pose_bones.get(mb.bone_name)
                if pb is None:
                    continue
                if pb.rotation_mode != "QUATERNION":
                    pb.rotation_mode = "QUATERNION"
                pb.keyframe_insert(data_path="rotation_quaternion", frame=f)
                if mb.writeback_mode == "FULL_TRANSFORM":
                    pb.keyframe_insert(data_path="location", frame=f)

            for c_cfg in active_cloth_cfgs:
                m_obj = c_cfg.mesh_object
                uid = int(m_obj.session_uid)
                cs = sess.cloth_sessions.get(uid)
                if cs is not None:
                    cloth_buffers[uid].append(_record_cloth_frame_positions(cs, c_cfg, m_obj))

        # Finalize cloth caches
        for c_cfg in active_cloth_cfgs:
            m_obj = c_cfg.mesh_object
            uid = int(m_obj.session_uid)
            f_list = cloth_buffers.get(uid, [])
            if not f_list:
                continue
            if getattr(c_cfg, "bake_mode", "MDD") == "SHAPE_KEYS":
                _apply_cloth_baked_shape_keys(m_obj, int(frame_start), f_list)
            else:
                mdd_path = _resolve_mdd_filepath(m_obj, c_cfg)
                write_mdd_file(mdd_path, fps, f_list)
                _apply_cloth_baked_mdd(m_obj, c_cfg, mdd_path, int(frame_start))

        keyed_bones = len(key_targets) if key_targets else len(active_cloth_cfgs)

        # Disable live sim & timeline override so baked keyframes drive playback cleanly
        set_syncing_ui(True)
        try:
            sim_pg.live_viewport_sim = False
            sim_pg.sync_timeline_playback = False
            sim_pg.freeze_sim = False
            sim_pg.preview_motion_mode = "OFF"
        finally:
            set_syncing_ui(False)
    finally:
        sess.lock_animated_bones_cache = False
        mgr.set_baking_active(False)
        scene.frame_set(orig_frame)

    return keyed_bones


def clear_baked_physics_keyframes(arm_obj) -> int:
    """Remove baked F-Curves belonging to simulated dynamic/driven bones (+ cloth caches) and reset pose."""
    if arm_obj is None:
        return 0
    if arm_obj.type == "MESH":
        sim_pg = arm_obj.xpbd_bone_physics
        removed = 0
        for c_cfg in sim_pg.cloth_meshes:
            removed += clear_cloth_mesh_cache(arm_obj, c_cfg)
        SimulationManager.get_instance().reset_standalone_cloth(arm_obj)
        return removed
    if arm_obj.type != "ARMATURE":
        return 0
    mgr = SimulationManager.get_instance()
    sess = mgr.get_or_create_session(arm_obj)
    sess.ensure_built(arm_obj, preserve_state=False)

    removed = 0
    if hasattr(arm_obj, "xpbd_bone_physics"):
        for c_cfg in arm_obj.xpbd_bone_physics.cloth_meshes:
            removed += clear_cloth_mesh_cache(arm_obj, c_cfg)

    dyn_bones: Set[str] = {
        mb.bone_name for mb in sess.mapped_bodies if mb.mode != BodyMode.KINEMATIC
    }
    if dyn_bones:
        removed += remove_pose_bone_fcurves(arm_obj, dyn_bones)
        sess.animated_bones -= dyn_bones
        for bname in dyn_bones:
            sess.anim_basis.pop(bname, None)
    sess.reset_to_rest(arm_obj)
    return removed
