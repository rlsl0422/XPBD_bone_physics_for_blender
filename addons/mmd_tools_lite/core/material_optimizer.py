"""Two-tier alpha-aware material optimizer (Non-destructive By-Texture merge & Texture Atlas packing)."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import bpy
import numpy as np

from . import alpha_analyzer, shaders, texture_atlas

logger = logging.getLogger(__name__)


def _load_image_if_exists(path: str) -> bpy.types.Image | None:
    if not path or not os.path.isfile(path):
        return None
    try:
        return bpy.data.images.load(path, check_existing=True)
    except Exception:
        return None


def _get_morph_targeted_materials(morphs_meta: list[dict[str, Any]], total_mats: int) -> set[int]:
    targeted: set[int] = set()
    for mp in morphs_meta:
        if mp.get("type") != "MATERIAL":
            continue
        for off in mp.get("offsets", []):
            mi = int(off.get("mat_index", -1))
            if mi == -1:
                # PMX -1 means ALL materials; skip isolating every mat to avoid defeating merging
                continue
            if not (0 <= mi < total_mats):
                continue
            # Ignore identity / no-op offsets so they don't block material merging
            otype = int(off.get("offset_type", 0))
            diff = off.get("diffuse", [1.0, 1.0, 1.0, 1.0])
            if otype == 0:
                is_noop = all(abs(float(x) - 1.0) < 0.01 for x in diff)
            else:
                is_noop = all(abs(float(x)) < 0.01 for x in diff)
            if not is_noop:
                targeted.add(mi)
    return targeted


def _ensure_orig_uv_backup(mesh: bpy.types.Mesh) -> bpy.types.MeshUVLoopLayer | None:
    uv_main = mesh.uv_layers.get("UVMap") or (mesh.uv_layers[0] if mesh.uv_layers else None)
    if uv_main is None:
        return None
    backup = mesh.uv_layers.get("UVMap_Orig")
    if backup is None:
        backup = mesh.uv_layers.new(name="UVMap_Orig")
        buf = np.empty(len(mesh.loops) * 2, dtype=np.float32)
        uv_main.data.foreach_get("uv", buf)
        backup.data.foreach_set("uv", buf)
        mesh.uv_layers.active = uv_main
        uv_main.active_render = True
    return backup


def _restore_uv_from_backup(mesh: bpy.types.Mesh) -> None:
    uv_main = mesh.uv_layers.get("UVMap") or (mesh.uv_layers[0] if mesh.uv_layers else None)
    backup = mesh.uv_layers.get("UVMap_Orig")
    if uv_main is None or backup is None:
        return
    buf = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    backup.data.foreach_get("uv", buf)
    uv_main.data.foreach_set("uv", buf)
    mesh.uv_layers.active = uv_main
    uv_main.active_render = True


def _detect_tiling_orig_mats(mesh: bpy.types.Mesh, orig_mat_idx: np.ndarray, total_mats: int) -> set[int]:
    uv_main = mesh.uv_layers.get("UVMap") or (mesh.uv_layers[0] if mesh.uv_layers else None)
    if uv_main is None or len(mesh.loops) == 0:
        return set()
    uv_arr = np.empty((len(mesh.loops), 2), dtype=np.float32)
    uv_main.data.foreach_get("uv", uv_arr.ravel())
    poly_mat_per_loop = np.repeat(orig_mat_idx, 3)
    if len(poly_mat_per_loop) != len(uv_arr):
        return set()
    tiling: set[int] = set()
    for mi in range(total_mats):
        mask = poly_mat_per_loop == mi
        if not np.any(mask):
            continue
        sub = uv_arr[mask]
        if (
            float(np.min(sub[:, 0])) < -0.05
            or float(np.max(sub[:, 0])) > 1.05
            or float(np.min(sub[:, 1])) < -0.05
            or float(np.max(sub[:, 1])) > 1.05
        ):
            tiling.add(mi)
    return tiling


def optimize_materials(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    merge_mode: str = "BY_TEXTURE",
    atlas_max_size: int = 4096,
    shader_preset: str = "EEVEE_TOON",
    alpha_clip_threshold: float = 0.5,
    translucent_render_method: str = "BLENDED",
) -> dict[str, Any]:
    """Optimize materials on mesh_obj using original PMX metadata stored on arm_obj."""
    mesh: bpy.types.Mesh = mesh_obj.data
    if not mesh.polygons:
        return {"orig_materials": 0, "final_materials": 0, "atlas_count": 0}

    materials_meta: list[dict[str, Any]] = json.loads(arm_obj.mmd_lite.materials_json or "[]")
    morphs_meta: list[dict[str, Any]] = json.loads(arm_obj.mmd_lite.morphs_json or "[]")
    if not materials_meta:
        return {"orig_materials": 0, "final_materials": 0, "atlas_count": 0}

    orig_attr = mesh.attributes.get("mmd_orig_mat_idx")
    if orig_attr is None:
        orig_mat_idx = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("material_index", orig_mat_idx)
        orig_attr = mesh.attributes.new(name="mmd_orig_mat_idx", type="INT", domain="FACE")
        orig_attr.data.foreach_set("value", orig_mat_idx)
    else:
        orig_mat_idx = np.empty(len(mesh.polygons), dtype=np.int32)
        orig_attr.data.foreach_get("value", orig_mat_idx)

    # Restore original UVs before applying a new merge mode (idempotent re-runs!)
    _ensure_orig_uv_backup(mesh)
    _restore_uv_from_backup(mesh)

    morph_targets = _get_morph_targeted_materials(morphs_meta, len(materials_meta))
    img_by_mat: dict[int, bpy.types.Image | None] = {}
    sph_by_mat: dict[int, bpy.types.Image | None] = {}
    alpha_by_mat: dict[int, str] = {}

    for mm in materials_meta:
        mi = mm["index"]
        img = _load_image_if_exists(mm.get("texture_path", ""))
        sph = _load_image_if_exists(mm.get("sphere_path", ""))
        img_by_mat[mi] = img
        sph_by_mat[mi] = sph
        alpha_by_mat[mi] = alpha_analyzer.classify_alpha(img, float(mm.get("alpha", 1.0)))

    # Clear existing material slots
    mesh.materials.clear()

    prefix = mesh_obj.name.replace("_Mesh", "")
    new_poly_mat = np.zeros(len(mesh.polygons), dtype=np.int32)
    orig_to_new_mat_name: dict[int, str] = {}
    atlas_count = 0

    def _create_slot(
        slot_name: str,
        diff_img: bpy.types.Image | None,
        base_color: tuple[float, float, float, float],
        alpha_class: str,
        double_sided: bool,
        use_tint_attr: bool,
        sph_img: bpy.types.Image | None,
        sph_mode: int,
        shininess: float,
        is_morph_tgt: bool,
    ) -> tuple[int, bpy.types.Material]:
        mat = bpy.data.materials.new(name=slot_name[:58])
        shaders.build_material_shader(
            mat=mat,
            preset=shader_preset,
            diffuse_image=diff_img,
            base_color=base_color,
            alpha_class=alpha_class,
            is_double_sided=double_sided,
            use_tint_attr=use_tint_attr,
            sphere_image=sph_img,
            sphere_mode=sph_mode,
            shininess=shininess,
            alpha_clip_threshold=alpha_clip_threshold,
            translucent_render_method=translucent_render_method,
            is_morph_target=is_morph_tgt,
            uv_layer_name="UVMap",
        )
        mesh.materials.append(mat)
        return len(mesh.materials) - 1, mat

    # Prepare per-original-material diffuse tint color (for merged buckets)
    tint_by_mat = np.ones((len(materials_meta), 4), dtype=np.float32)
    for mm in materials_meta:
        mi = mm["index"]
        d = mm.get("diffuse", [1.0, 1.0, 1.0, 1.0])
        tint_by_mat[mi] = (float(d[0]), float(d[1]), float(d[2]), 1.0)

    need_tint_attr = False

    if merge_mode == "NONE":
        for mm in materials_meta:
            mi = mm["index"]
            d = mm.get("diffuse", [1.0, 1.0, 1.0, 1.0])
            idx, mat = _create_slot(
                slot_name=f"{prefix}_M{mi:02d}_{mm.get('name', 'Mat')}",
                diff_img=img_by_mat[mi],
                base_color=(float(d[0]), float(d[1]), float(d[2]), float(d[3])),
                alpha_class=alpha_by_mat[mi],
                double_sided=bool(mm.get("is_double_sided", True)),
                use_tint_attr=False,
                sph_img=sph_by_mat[mi],
                sph_mode=int(mm.get("sphere_mode", 0)),
                shininess=float(mm.get("shininess", 10.0)),
                is_morph_tgt=(mi in morph_targets),
            )
            new_poly_mat[orig_mat_idx == mi] = idx
            orig_to_new_mat_name[mi] = mat.name

    elif merge_mode == "BY_TEXTURE":
        groups: dict[tuple, list[int]] = {}
        for mm in materials_meta:
            mi = mm["index"]
            if not np.any(orig_mat_idx == mi):
                continue
            morph_key = mi if mi in morph_targets else -1
            tex_key = mm.get("texture_path", "")
            sph_key = mm.get("sphere_path", "")
            key = (
                tex_key,
                sph_key,
                int(mm.get("sphere_mode", 0)),
                alpha_by_mat[mi],
                bool(mm.get("is_double_sided", True)),
                morph_key,
            )
            groups.setdefault(key, []).append(mi)

        for gi, (key, members) in enumerate(groups.items()):
            tex_key, _sph_key, sph_mode, alpha_cls, dbl, morph_key = key
            rep = materials_meta[members[0]]
            d0 = rep.get("diffuse", [1.0, 1.0, 1.0, 1.0])
            # Determine if tint varies across merged members
            varies = len(members) > 1 and any(
                not np.allclose(tint_by_mat[m], tint_by_mat[members[0]], atol=0.02) for m in members[1:]
            )
            if varies:
                need_tint_attr = True
            tex_tag = os.path.splitext(os.path.basename(tex_key))[0] if tex_key else "Solid"
            slot_name = f"{prefix}_{alpha_cls[:3]}_{gi:02d}_{tex_tag}"
            idx, mat = _create_slot(
                slot_name=slot_name,
                diff_img=img_by_mat[members[0]],
                base_color=(float(d0[0]), float(d0[1]), float(d0[2]), float(d0[3])),
                alpha_class=alpha_cls,
                double_sided=dbl,
                use_tint_attr=varies,
                sph_img=sph_by_mat[members[0]],
                sph_mode=sph_mode,
                shininess=float(rep.get("shininess", 10.0)),
                is_morph_tgt=(morph_key >= 0),
            )
            for mi in members:
                new_poly_mat[orig_mat_idx == mi] = idx
                orig_to_new_mat_name[mi] = mat.name

    else:  # ATLAS
        tiling_mats = _detect_tiling_orig_mats(mesh, orig_mat_idx, len(materials_meta))
        buckets: dict[tuple, list[int]] = {}
        fallback_groups: dict[tuple, list[int]] = {}

        for mm in materials_meta:
            mi = mm["index"]
            if not np.any(orig_mat_idx == mi):
                continue
            alpha_cls = alpha_by_mat[mi]
            dbl = bool(mm.get("is_double_sided", True))
            morph_key = mi if mi in morph_targets else -1
            if mi in tiling_mats or morph_key >= 0:
                key = (mm.get("texture_path", ""), alpha_cls, dbl, morph_key)
                fallback_groups.setdefault(key, []).append(mi)
            else:
                bkey = (alpha_cls, dbl)
                buckets.setdefault(bkey, []).append(mi)

        uv_main = mesh.uv_layers.get("UVMap") or (mesh.uv_layers[0] if mesh.uv_layers else None)
        uv_arr = None
        poly_mat_per_loop = None
        if uv_main is not None and len(mesh.loops) > 0:
            uv_arr = np.empty((len(mesh.loops), 2), dtype=np.float32)
            uv_main.data.foreach_get("uv", uv_arr.ravel())
            poly_mat_per_loop = np.repeat(orig_mat_idx, 3)

        for (alpha_cls, dbl), members in buckets.items():
            img_map: dict[str, bpy.types.Image | None] = {}
            solid_colors: dict[str, tuple[float, float, float, float]] = {}
            member_key: dict[int, str] = {}
            for mi in members:
                img = img_by_mat[mi]
                if img is not None:
                    k = f"tex:{img.filepath or img.name}"
                    img_map[k] = img
                    member_key[mi] = k
                else:
                    d = materials_meta[mi].get("diffuse", [1.0, 1.0, 1.0, 1.0])
                    k = f"solid:{mi}"
                    solid_colors[k] = (float(d[0]), float(d[1]), float(d[2]), float(d[3]))
                    member_key[mi] = k

            atlas_img, uv_rects = texture_atlas.build_texture_atlas(
                atlas_name=f"{prefix}_Atlas_{alpha_cls}_{'2S' if dbl else '1S'}",
                image_map=img_map,
                solid_colors=solid_colors,
                max_size=atlas_max_size,
                padding=4,
                with_alpha=(alpha_cls != "OPAQUE"),
            )
            atlas_count += 1

            # Remap UVs into atlas rects via NumPy
            if uv_arr is not None and poly_mat_per_loop is not None:
                for mi in members:
                    rect = uv_rects.get(member_key[mi])
                    if rect is None:
                        continue
                    u0, v0, us, vs = rect
                    mask = poly_mat_per_loop == mi
                    if np.any(mask):
                        sub = uv_arr[mask]
                        sub = np.clip(sub, 0.0, 1.0)
                        uv_arr[mask, 0] = u0 + sub[:, 0] * us
                        uv_arr[mask, 1] = v0 + sub[:, 1] * vs

            rep = materials_meta[members[0]]
            d0 = rep.get("diffuse", [1.0, 1.0, 1.0, 1.0])
            varies = len(members) > 1 and any(
                not np.allclose(tint_by_mat[m], tint_by_mat[members[0]], atol=0.02) for m in members[1:]
            )
            if varies:
                need_tint_attr = True
            idx, mat = _create_slot(
                slot_name=f"{prefix}_Atlas_{alpha_cls[:3]}_{'2S' if dbl else '1S'}",
                diff_img=atlas_img,
                base_color=(1.0, 1.0, 1.0, float(d0[3]) if alpha_cls == "TRANSLUCENT" else 1.0),
                alpha_class=alpha_cls,
                double_sided=dbl,
                use_tint_attr=varies,
                sph_img=None,
                sph_mode=0,
                shininess=float(rep.get("shininess", 10.0)),
                is_morph_tgt=False,
            )
            for mi in members:
                new_poly_mat[orig_mat_idx == mi] = idx
                orig_to_new_mat_name[mi] = mat.name

        if uv_main is not None and uv_arr is not None:
            uv_main.data.foreach_set("uv", uv_arr.ravel())

        # Keep tiled / morph-targeted materials in dedicated slots
        for fi, (key, members) in enumerate(fallback_groups.items()):
            tex_key, alpha_cls, dbl, morph_key = key
            rep = materials_meta[members[0]]
            d0 = rep.get("diffuse", [1.0, 1.0, 1.0, 1.0])
            idx, mat = _create_slot(
                slot_name=f"{prefix}_Keep_{fi:02d}_{alpha_cls[:3]}",
                diff_img=img_by_mat[members[0]],
                base_color=(float(d0[0]), float(d0[1]), float(d0[2]), float(d0[3])),
                alpha_class=alpha_cls,
                double_sided=dbl,
                use_tint_attr=False,
                sph_img=sph_by_mat[members[0]],
                sph_mode=int(rep.get("sphere_mode", 0)),
                shininess=float(rep.get("shininess", 10.0)),
                is_morph_tgt=(morph_key >= 0),
            )
            for mi in members:
                new_poly_mat[orig_mat_idx == mi] = idx
                orig_to_new_mat_name[mi] = mat.name

    # Write per-polygon material indices
    mesh.polygons.foreach_set("material_index", new_poly_mat)

    # Write per-corner diffuse tint color attribute if any merged slot requires it
    existing_tint = mesh.color_attributes.get("mmd_diffuse_tint")
    if need_tint_attr:
        if existing_tint is None:
            existing_tint = mesh.color_attributes.new(name="mmd_diffuse_tint", type="BYTE_COLOR", domain="CORNER")
        loop_colors = tint_by_mat[np.repeat(orig_mat_idx, 3)].ravel()
        existing_tint.data.foreach_set("color", loop_colors)
    elif existing_tint is not None:
        mesh.color_attributes.remove(existing_tint)

    mesh.update()

    # Persist resolved material mapping on morph metadata for face_rig MaterialMorph drivers
    for mp in morphs_meta:
        if mp.get("type") == "MATERIAL":
            for off in mp.get("offsets", []):
                mi = int(off.get("mat_index", -1))
                off["target_material"] = orig_to_new_mat_name.get(mi, "")

    final_count = len(mesh.materials)
    for obj in (arm_obj, mesh_obj):
        obj.mmd_lite.merge_mode = merge_mode
        obj.mmd_lite.shader_preset = shader_preset
        obj.mmd_lite.optimized_material_count = final_count
        obj.mmd_lite.morphs_json = json.dumps(morphs_meta, ensure_ascii=False)

    return {
        "orig_materials": len(materials_meta),
        "final_materials": final_count,
        "atlas_count": atlas_count,
        "alpha_counts": {
            "OPAQUE": sum(1 for v in alpha_by_mat.values() if v == "OPAQUE"),
            "CUTOUT": sum(1 for v in alpha_by_mat.values() if v == "CUTOUT"),
            "TRANSLUCENT": sum(1 for v in alpha_by_mat.values() if v == "TRANSLUCENT"),
        },
    }
