"""Fast NumPy-vectorized PMX/PMD importer (Armature + Mesh + Morphs + Physics JSON)."""

from __future__ import annotations

import json
import logging
import math
import os
import time
from typing import Any

import bpy
import numpy as np
from mathutils import Vector

from ..parsers import load_model, pmx
from . import material_optimizer, physics_data
from .translator import translate_bone_name, translate_morph_name

logger = logging.getLogger(__name__)


def _safe_obj_name(name: str, max_len: int = 50) -> str:
    cleaned = "".join(c if c not in "\\/:*?\"<>|" else "_" for c in (name or "MMD_Model")).strip()
    return (cleaned[:max_len] or "MMD_Model").strip()


def _resolve_texture_path(raw_path: str, pmx_dir: str) -> str:
    if not raw_path:
        return ""
    norm = os.path.normpath(raw_path)
    if os.path.isfile(norm):
        return norm
    # Try relative to pmx directory
    rel = os.path.normpath(os.path.join(pmx_dir, os.path.basename(raw_path)))
    if os.path.isfile(rel):
        return rel
    # Case-insensitive directory search fallback (common with JP/Windows PMX packages)
    parent = os.path.dirname(norm)
    target = os.path.basename(norm).lower()
    if os.path.isdir(parent):
        for fn in os.listdir(parent):
            if fn.lower() == target:
                cand = os.path.join(parent, fn)
                if os.path.isfile(cand):
                    return cand
    return norm


def _load_image_cached(path: str, image_cache: dict[str, bpy.types.Image | None]) -> bpy.types.Image | None:
    if not path:
        return None
    if path in image_cache:
        return image_cache[path]
    if not os.path.isfile(path):
        logger.warning("MMD Lite: missing texture file: %s", path)
        image_cache[path] = None
        return None
    try:
        img = bpy.data.images.load(path, check_existing=True)
        image_cache[path] = img
        return img
    except Exception as exc:
        logger.warning("MMD Lite: failed to load texture %s: %s", path, exc)
        image_cache[path] = None
        return None


def _ensure_object_mode(context: bpy.types.Context) -> None:
    obj = context.active_object
    if obj is not None and obj.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def _clean_faces_and_materials(pmx_model: pmx.Model) -> tuple[list[tuple[int, int, int]], list[int]]:
    """Drop degenerate or duplicate triangles per material while preserving material order."""
    new_faces: list[tuple[int, int, int]] = []
    mat_indices: list[int] = []
    face_idx = 0
    total_faces = len(pmx_model.faces)
    for mi, mat in enumerate(pmx_model.materials):
        tri_count = max(0, int(mat.vertex_count) // 3)
        used: set[frozenset[int]] = set()
        for _ in range(tri_count):
            if face_idx >= total_faces:
                break
            f = pmx_model.faces[face_idx]
            face_idx += 1
            if len({f[0], f[1], f[2]}) != 3:
                continue
            fkey = frozenset(f)
            if fkey in used:
                continue
            used.add(fkey)
            new_faces.append(f)
            mat_indices.append(mi)
    # Any trailing unassigned faces default to material 0
    while face_idx < total_faces:
        f = pmx_model.faces[face_idx]
        face_idx += 1
        if len({f[0], f[1], f[2]}) == 3:
            new_faces.append(f)
            mat_indices.append(0)
    return new_faces, mat_indices


def _create_armature(
    context: bpy.types.Context,
    pmx_model: pmx.Model,
    model_name: str,
    scale: float,
    translate_names: bool,
) -> tuple[bpy.types.Object, list[str], list[str | None]]:
    arm_data = bpy.data.armatures.new(name=f"{model_name}_Rig")
    arm_obj = bpy.data.objects.new(name=f"{model_name}_Rig", object_data=arm_data)
    context.collection.objects.link(arm_obj)

    _ensure_object_mode(context)
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    context.view_layer.objects.active = arm_obj

    bone_names: list[str] = []
    bone_roles: list[str | None] = []
    used_names: set[str] = set()

    for b in pmx_model.bones:
        x_bl = float(b.location[0]) * scale if math.isfinite(b.location[0]) else 0.0
        if translate_names:
            t_name, role = translate_bone_name(b.name, b.name_e, x_coord=x_bl, used_names=used_names)
        else:
            raw = b.name or "Bone"
            t_name = raw
            suffix = 1
            while t_name in used_names:
                t_name = f"{raw}_{suffix:02d}"
                suffix += 1
            used_names.add(t_name)
            _, role = translate_bone_name(b.name, b.name_e, x_coord=x_bl, used_names=None)
        bone_names.append(t_name)
        bone_roles.append(role)

    def _vec_xzy(v) -> Vector:
        if all(math.isfinite(float(x)) for x in v):
            return Vector((float(v[0]), float(v[2]), float(v[1])))
        return Vector((0.0, 0.0, 0.0))

    min_len = max(0.005 * scale, 0.001)
    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones: list[bpy.types.EditBone] = []
    try:
        for i, mb in enumerate(pmx_model.bones):
            eb = arm_data.edit_bones.new(bone_names[i])
            eb.head = _vec_xzy(mb.location) * scale
            eb.tail = eb.head + Vector((0.0, 0.0, max(min_len * 4.0, 0.01)))
            eb["mmd_name_j"] = mb.name
            eb["mmd_name_e"] = mb.name_e
            eb["mmd_role"] = bone_roles[i] or ""
            eb["mmd_bone_idx"] = i
            eb["mmd_visible"] = bool(mb.visible)
            eb["mmd_is_controllable"] = bool(mb.isControllable)
            eb["mmd_is_ik"] = bool(mb.isIK)
            eb["mmd_is_tip"] = bool(mb.displayConnection in (-1, (0.0, 0.0, 0.0), [0.0, 0.0, 0.0]))
            eb["mmd_vert_count"] = 0
            edit_bones.append(eb)
            # Capture exact Blender-assigned name (guaranteed sync)
            bone_names[i] = eb.name

        for i, (eb, mb) in enumerate(zip(edit_bones, pmx_model.bones)):
            if 0 <= mb.parent < len(edit_bones) and mb.parent != i:
                eb.parent = edit_bones[mb.parent]
                eb.use_connect = False

        for eb, mb in zip(edit_bones, pmx_model.bones):
            if isinstance(mb.displayConnection, int):
                if 0 <= mb.displayConnection < len(edit_bones):
                    target_head = edit_bones[mb.displayConnection].head
                    if (target_head - eb.head).length >= min_len:
                        eb.tail = target_head.copy()
            elif mb.displayConnection is not None:
                off = _vec_xzy(mb.displayConnection) * scale
                if off.length >= min_len:
                    eb.tail = eb.head + off

            if eb.length < min_len:
                if mb.axis is not None:
                    ax = _vec_xzy(mb.axis)
                    if ax.length > 1e-6:
                        eb.tail = eb.head + ax.normalized() * max(min_len * 4.0, 0.015)
                if eb.length < min_len:
                    eb.tail = eb.head + Vector((0.0, 0.0, max(min_len * 4.0, 0.015)))

            # Apply PMX local coordinate roll if valid
            if mb.localCoordinate is not None:
                try:
                    x_ax = _vec_xzy(mb.localCoordinate.x_axis)
                    if x_ax.length > 1e-6:
                        eb.align_roll(x_ax.normalized())
                except Exception:
                    pass
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    # Copy custom metadata onto Object Bones (EditBone ID props usually copy, ensure consistency)
    for i, mb in enumerate(pmx_model.bones):
        b = arm_data.bones.get(bone_names[i])
        if b is not None:
            b["mmd_name_j"] = mb.name
            b["mmd_name_e"] = mb.name_e
            b["mmd_role"] = bone_roles[i] or ""
            b["mmd_bone_idx"] = i
            b["mmd_visible"] = bool(mb.visible)
            b["mmd_is_controllable"] = bool(mb.isControllable)
            b["mmd_is_ik"] = bool(mb.isIK)
            b["mmd_is_tip"] = bool(mb.displayConnection in (-1, (0.0, 0.0, 0.0), [0.0, 0.0, 0.0]))
            b["mmd_vert_count"] = 0
            if mb.hasAdditionalRotate and mb.additionalTransform:
                src_idx, add_fac = mb.additionalTransform
                if isinstance(src_idx, int) and 0 <= src_idx < len(bone_names):
                    b["mmd_add_rot_bone"] = bone_names[src_idx]
                    b["mmd_add_rot_fac"] = float(add_fac)
            if mb.hasAdditionalLocation and mb.additionalTransform:
                src_idx, add_fac = mb.additionalTransform
                if isinstance(src_idx, int) and 0 <= src_idx < len(bone_names):
                    b["mmd_add_loc_bone"] = bone_names[src_idx]
                    b["mmd_add_loc_fac"] = float(add_fac)
        pb = arm_obj.pose.bones.get(bone_names[i])
        if pb is not None:
            pb.hide = not bool(mb.visible)

    arm_data.display_type = "WIRE"
    return arm_obj, bone_names, bone_roles


def _create_mesh(
    context: bpy.types.Context,
    pmx_model: pmx.Model,
    arm_obj: bpy.types.Object,
    bone_names: list[str],
    model_name: str,
    scale: float,
    translate_names: bool,
) -> tuple[bpy.types.Object, list[dict[str, Any]], list[dict[str, Any]]]:
    mesh_data = bpy.data.meshes.new(name=f"{model_name}_Mesh")
    mesh_obj = bpy.data.objects.new(name=f"{model_name}_Mesh", object_data=mesh_data)
    mesh_obj.parent = arm_obj
    context.collection.objects.link(mesh_obj)

    pmx_verts = pmx_model.vertices
    num_verts = len(pmx_verts)
    if num_verts == 0:
        return mesh_obj, [], []

    # Vectorized vertices: PMX (x, y, z) -> Blender (x, z, y) * scale
    co_np = np.array([v.co for v in pmx_verts], dtype=np.float32)
    co_bl = co_np[:, [0, 2, 1]] * np.float32(scale)
    mesh_data.vertices.add(num_verts)
    mesh_data.vertices.foreach_set("co", co_bl.ravel())

    # Clean faces & material indices
    clean_faces, mat_indices = _clean_faces_and_materials(pmx_model)
    num_faces = len(clean_faces)
    if num_faces > 0:
        faces_np = np.asarray(clean_faces, dtype=np.int32)
        loop_verts = faces_np.ravel()
        mesh_data.loops.add(num_faces * 3)
        mesh_data.loops.foreach_set("vertex_index", loop_verts)

        mesh_data.polygons.add(num_faces)
        loop_starts = np.arange(0, num_faces * 3, 3, dtype=np.int32)
        loop_totals = np.full(num_faces, 3, dtype=np.int32)
        smooth_arr = np.ones(num_faces, dtype=bool)
        mat_idx_np = np.asarray(mat_indices, dtype=np.int32)

        mesh_data.polygons.foreach_set("loop_start", loop_starts)
        mesh_data.polygons.foreach_set("loop_total", loop_totals)
        mesh_data.polygons.foreach_set("use_smooth", smooth_arr)
        mesh_data.polygons.foreach_set("material_index", mat_idx_np)

        # Store original PMX material index attribute for non-destructive re-merging
        orig_mat_attr = mesh_data.attributes.new(name="mmd_orig_mat_idx", type="INT", domain="FACE")
        orig_mat_attr.data.foreach_set("value", mat_idx_np)

        # Vectorized UV0 (flip V: 1.0 - v)
        uv_np = np.array([v.uv for v in pmx_verts], dtype=np.float32)
        uv_np[:, 1] = 1.0 - uv_np[:, 1]
        loop_uv = uv_np[loop_verts].ravel()
        uv_layer = mesh_data.uv_layers.new(name="UVMap")
        uv_layer.data.foreach_set("uv", loop_uv)

        # Additional UVs if present
        add_uv_count = pmx_model.header.additional_uvs if pmx_model.header else 0
        for ai in range(add_uv_count):
            add_arr = np.array(
                [v.additional_uvs[ai][:2] if len(v.additional_uvs) > ai else (0.0, 0.0) for v in pmx_verts],
                dtype=np.float32,
            )
            add_arr[:, 1] = 1.0 - add_arr[:, 1]
            al = mesh_data.uv_layers.new(name=f"UV{ai + 1}")
            al.data.foreach_set("uv", add_arr[loop_verts].ravel())

    mesh_data.update()

    # Vectorized custom normals (Blender 5.3 compatible — no use_auto_smooth)
    try:
        nrm_np = np.array([v.normal for v in pmx_verts], dtype=np.float32)[:, [0, 2, 1]]
        lens = np.linalg.norm(nrm_np, axis=1, keepdims=True)
        lens = np.where(lens < 1e-8, 1.0, lens)
        nrm_np = nrm_np / lens
        # Guard against NaN/Inf
        bad = ~np.isfinite(nrm_np).all(axis=1)
        if np.any(bad):
            nrm_np[bad] = (0.0, -1.0, 0.0)
        mesh_data.normals_split_custom_set_from_vertices(nrm_np.tolist())
    except Exception as exc:
        logger.warning("MMD Lite: custom normals skipped: %s", exc)

    # Batched vertex group weight assignment (much faster than per-vertex add())
    num_bones = len(bone_names)
    bone_weight_buckets: list[dict[float, list[int]]] = [{} for _ in range(num_bones)]

    for vi, pv in enumerate(pmx_verts):
        w_obj = pv.weight
        if w_obj is None:
            continue
        bones = w_obj.bones
        weights = w_obj.weights
        wtype = w_obj.type
        if wtype == pmx.BoneWeight.BDEF1:
            bi = bones[0]
            if 0 <= bi < num_bones:
                bone_weight_buckets[bi].setdefault(1.0, []).append(vi)
        elif wtype == pmx.BoneWeight.BDEF2:
            w0 = float(weights[0])
            w1 = 1.0 - w0
            if 0 <= bones[0] < num_bones and w0 > 1e-5:
                bone_weight_buckets[bones[0]].setdefault(round(w0, 4), []).append(vi)
            if 0 <= bones[1] < num_bones and w1 > 1e-5:
                bone_weight_buckets[bones[1]].setdefault(round(w1, 4), []).append(vi)
        elif wtype == pmx.BoneWeight.SDEF:
            w0 = float(weights.weight)
            w1 = 1.0 - w0
            if 0 <= bones[0] < num_bones and w0 > 1e-5:
                bone_weight_buckets[bones[0]].setdefault(round(w0, 4), []).append(vi)
            if 0 <= bones[1] < num_bones and w1 > 1e-5:
                bone_weight_buckets[bones[1]].setdefault(round(w1, 4), []).append(vi)
        else:
            # BDEF4 / QDEF
            for bi, wv in zip(bones, weights):
                wf = float(wv)
                if 0 <= bi < num_bones and wf > 1e-5:
                    bone_weight_buckets[bi].setdefault(round(wf, 4), []).append(vi)

    for bi, bname in enumerate(bone_names):
        buckets = bone_weight_buckets[bi]
        bone = arm_obj.data.bones.get(bname)
        if bone is not None:
            v_set = set()
            for vlist in buckets.values():
                v_set.update(vlist)
            bone["mmd_vert_count"] = len(v_set)
        if not buckets:
            continue
        vg = mesh_obj.vertex_groups.new(name=bname)
        for wval, vlist in buckets.items():
            vg.add(vlist, wval, "REPLACE")

    # Native Dual Quaternion skinning (fast, Rigify-compatible, zero Python SDEF overhead)
    arm_mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = arm_obj
    arm_mod.use_vertex_groups = True
    arm_mod.use_deform_preserve_volume = True

    # Vectorized Shape Keys (VertexMorphs) & metadata for ALL morph types
    morph_meta: list[dict[str, Any]] = []
    used_morph_names: set[str] = set()
    has_vertex_morph = any(isinstance(m, pmx.VertexMorph) for m in pmx_model.morphs)
    basis_np: np.ndarray | None = None
    if has_vertex_morph:
        mesh_obj.shape_key_add(name="Basis", from_mix=False)
        basis_np = co_bl.copy()

    # First pass: compute final unique translated names for all morphs (needed by GroupMorph references)
    morph_translated_names: list[str] = []
    morph_semantic_ids: list[str | None] = []
    for mp in pmx_model.morphs:
        if translate_names:
            t_name, sem = translate_morph_name(mp.name, mp.name_e, category=int(mp.category), used_names=used_morph_names)
        else:
            raw = mp.name or "Morph"
            t_name = raw
            suffix = 1
            while t_name in used_morph_names:
                t_name = f"{raw}_{suffix:02d}"
                suffix += 1
            used_morph_names.add(t_name)
            _, sem = translate_morph_name(mp.name, mp.name_e, category=int(mp.category), used_names=None)
        morph_translated_names.append(t_name)
        morph_semantic_ids.append(sem)

    for mi, mp in enumerate(pmx_model.morphs):
        t_name = morph_translated_names[mi]
        sem = morph_semantic_ids[mi]
        entry: dict[str, Any] = {
            "index": mi,
            "name": t_name,
            "name_j": mp.name,
            "name_e": mp.name_e,
            "category": int(mp.category),
            "semantic_id": sem or "",
        }
        if isinstance(mp, pmx.VertexMorph):
            entry["type"] = "VERTEX"
            if basis_np is not None:
                sk = mesh_obj.shape_key_add(name=t_name, from_mix=False)
                sk.value = 0.0
                entry["name"] = sk.name
                if mp.offsets:
                    coords = basis_np.copy()
                    idxs = np.array([d.index for d in mp.offsets if 0 <= d.index < num_verts], dtype=np.int32)
                    if len(idxs) > 0:
                        offs = np.array(
                            [d.offset for d in mp.offsets if 0 <= d.index < num_verts],
                            dtype=np.float32,
                        )[:, [0, 2, 1]] * np.float32(scale)
                        np.add.at(coords, idxs, offs)
                    sk.data.foreach_set("co", coords.ravel())
        elif isinstance(mp, pmx.MaterialMorph):
            entry["type"] = "MATERIAL"
            entry["offsets"] = [
                {
                    "mat_index": int(d.index),
                    "offset_type": int(d.offset_type),
                    "diffuse": [float(x) for x in d.diffuse_offset],
                    "specular": [float(x) for x in d.specular_offset],
                    "shininess": float(d.shininess_offset),
                    "ambient": [float(x) for x in d.ambient_offset],
                    "edge_color": [float(x) for x in d.edge_color_offset],
                    "edge_size": float(d.edge_size_offset),
                    "tex_factor": [float(x) for x in d.texture_factor],
                    "sph_factor": [float(x) for x in d.sphere_texture_factor],
                }
                for d in mp.offsets
            ]
        elif isinstance(mp, pmx.BoneMorph):
            entry["type"] = "BONE"
            entry["offsets"] = [
                {
                    "bone_index": int(d.index),
                    "bone_name": bone_names[d.index] if (d.index is not None and 0 <= d.index < num_bones) else "",
                    "loc_arm": [
                        float(d.location_offset[0]) * scale,
                        float(d.location_offset[2]) * scale,
                        float(d.location_offset[1]) * scale,
                    ],
                    "rot_xyzw": [float(x) for x in d.rotation_offset],
                }
                for d in mp.offsets
                if d.index is not None and 0 <= d.index < num_bones
            ]
        elif isinstance(mp, pmx.UVMorph):
            entry["type"] = "UV"
            entry["uv_index"] = int(mp.uv_index)
            if mp.offsets:
                # Store average UV shift for Mapping node driver approximation
                du = sum(float(d.offset[0]) for d in mp.offsets) / len(mp.offsets)
                dv = -sum(float(d.offset[1]) for d in mp.offsets) / len(mp.offsets)
                entry["avg_offset"] = [du, dv]
                entry["vert_count"] = len(mp.offsets)
            else:
                entry["avg_offset"] = [0.0, 0.0]
                entry["vert_count"] = 0
        elif isinstance(mp, pmx.GroupMorph):
            entry["type"] = "GROUP"
            entry["offsets"] = [
                {
                    "morph_index": int(d.morph),
                    "morph_name": morph_translated_names[d.morph] if (0 <= d.morph < len(morph_translated_names)) else "",
                    "factor": float(d.factor),
                }
                for d in mp.offsets
                if d.morph is not None and 0 <= d.morph < len(morph_translated_names)
            ]
        else:
            continue
        morph_meta.append(entry)

    # Extract raw PMX material definitions (textures resolved cleanly)
    pmx_dir = os.path.dirname(os.path.abspath(pmx_model.filepath))
    tex_paths = [_resolve_texture_path(t.path, pmx_dir) for t in pmx_model.textures]
    materials_meta: list[dict[str, Any]] = []
    for mi, mat in enumerate(pmx_model.materials):
        tex_path = tex_paths[mat.texture] if 0 <= mat.texture < len(tex_paths) else ""
        sph_path = tex_paths[mat.sphere_texture] if 0 <= mat.sphere_texture < len(tex_paths) else ""
        toon_path = ""
        if not mat.is_shared_toon_texture and 0 <= mat.toon_texture < len(tex_paths):
            toon_path = tex_paths[mat.toon_texture]
        materials_meta.append(
            {
                "index": mi,
                "name": mat.name,
                "name_e": mat.name_e,
                "diffuse": [float(x) for x in mat.diffuse],
                "specular": [float(x) for x in mat.specular],
                "shininess": float(mat.shininess),
                "ambient": [float(x) for x in mat.ambient],
                "alpha": float(mat.diffuse[3]),
                "is_double_sided": bool(mat.is_double_sided),
                "enabled_toon_edge": bool(mat.enabled_toon_edge),
                "edge_color": [float(x) for x in mat.edge_color],
                "edge_size": float(mat.edge_size),
                "texture_path": tex_path,
                "sphere_path": sph_path,
                "sphere_mode": int(mat.sphere_texture_mode),
                "toon_path": toon_path,
            }
        )

    return mesh_obj, morph_meta, materials_meta


def set_viewport_solid_texture(force_solid: bool = False) -> None:
    """Switch 3D Viewport Solid shading color mode to TEXTURE (optionally forcing SOLID type)."""
    seen: set[int] = set()
    screens = list(bpy.data.screens)
    wm = getattr(bpy.context, "window_manager", None)
    if wm is not None:
        for win in wm.windows:
            if win.screen is not None:
                screens.append(win.screen)
    for scr in screens:
        if scr.as_pointer() in seen:
            continue
        seen.add(scr.as_pointer())
        for area in scr.areas:
            if area.type != "VIEW_3D":
                continue
            for sp in area.spaces:
                if sp.type == "VIEW_3D" and hasattr(sp, "shading"):
                    sp.shading.color_type = "TEXTURE"
                    if force_solid:
                        sp.shading.type = "SOLID"


def import_pmx_lite(
    context: bpy.types.Context,
    filepath: str,
    settings,
) -> tuple[bpy.types.Object, bpy.types.Object, dict[str, Any]]:
    """Import a PMX/PMD file cleanly and run material/shader optimization."""
    t0 = time.perf_counter()
    pmx_model = load_model(filepath)
    t_parse = time.perf_counter()

    base_name = _safe_obj_name(os.path.splitext(os.path.basename(filepath))[0])
    scale = float(getattr(settings, "scale", 0.08))
    translate_names = bool(getattr(settings, "translate_names", True))

    arm_obj, bone_names, _bone_roles = _create_armature(context, pmx_model, base_name, scale, translate_names)
    mesh_obj, morph_meta, materials_meta = _create_mesh(
        context, pmx_model, arm_obj, bone_names, base_name, scale, translate_names
    )

    # Pre-load unique images once
    image_cache: dict[str, bpy.types.Image | None] = {}
    for mm in materials_meta:
        _load_image_cached(mm["texture_path"], image_cache)
        _load_image_cached(mm["sphere_path"], image_cache)

    # Extract normalized physics JSON
    phys_dict = physics_data.extract_from_pmx(pmx_model, bone_names, scale)

    # Populate metadata on both armature and mesh
    for obj in (arm_obj, mesh_obj):
        meta = obj.mmd_lite
        meta.is_mmd_lite_model = True
        meta.source_filepath = os.path.abspath(filepath)
        meta.model_name_j = pmx_model.name
        meta.model_name_e = pmx_model.name_e
        meta.import_scale = scale
        meta.is_translated = translate_names
        meta.is_rigified = False
        meta.has_face_rig = False
        meta.original_material_count = len(materials_meta)
        meta.physics_json = json.dumps(phys_dict, ensure_ascii=False)
        meta.morphs_json = json.dumps(morph_meta, ensure_ascii=False)
        meta.materials_json = json.dumps(materials_meta, ensure_ascii=False)

    t_build = time.perf_counter()

    # Run material optimization & shader assignment
    mat_stats = material_optimizer.optimize_materials(
        mesh_obj=mesh_obj,
        arm_obj=arm_obj,
        merge_mode=getattr(settings, "merge_mode", "BY_TEXTURE"),
        atlas_max_size=int(getattr(settings, "atlas_max_size", 4096)),
        shader_preset=getattr(settings, "shader_preset", "EEVEE_TOON"),
        alpha_clip_threshold=float(getattr(settings, "alpha_clip_threshold", 0.5)),
        translucent_render_method=getattr(settings, "translucent_render_method", "BLENDED"),
    )

    set_viewport_solid_texture(force_solid=False)

    t_end = time.perf_counter()
    stats = {
        "verts": len(pmx_model.vertices),
        "faces": len(mesh_obj.data.polygons),
        "bones": len(bone_names),
        "morphs": len(morph_meta),
        "rigids": len(phys_dict["rigids"]),
        "joints": len(phys_dict["joints"]),
        "orig_materials": len(materials_meta),
        "opt_materials": mat_stats.get("final_materials", 0),
        "parse_s": t_parse - t0,
        "build_s": t_build - t_parse,
        "mat_s": t_end - t_build,
        "total_s": t_end - t0,
    }
    logger.info(
        "MMD Lite imported '%s' in %.3fs (parse=%.3fs, build=%.3fs, mat=%.3fs): %d->%d mats",
        base_name,
        stats["total_s"],
        stats["parse_s"],
        stats["build_s"],
        stats["mat_s"],
        stats["orig_materials"],
        stats["opt_materials"],
    )
    return arm_obj, mesh_obj, stats
