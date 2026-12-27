"""Step-by-step pipeline operators for MMD Tools Lite N-panel."""

from __future__ import annotations

import json
import logging
import bpy
from bpy.types import Operator

from ..core import face_rig, material_optimizer, rigify_converter, shaders, xpbd_bridge
from ..core.translator import translate_bone_name, translate_morph_name

logger = logging.getLogger(__name__)


def resolve_mmd_lite_pair(context) -> tuple[bpy.types.Object | None, bpy.types.Object | None]:
    """Find the active (armature, mesh) pair belonging to an MMD Lite model."""
    obj = context.active_object
    if obj is None:
        return None, None
    arm = None
    mesh = None
    if obj.type == "ARMATURE":
        arm = obj
        for child in obj.children:
            if child.type == "MESH" and child.mmd_lite.is_mmd_lite_model:
                mesh = child
                break
        if mesh is None:
            for o in bpy.data.objects:
                if o.type == "MESH":
                    for m in o.modifiers:
                        if m.type == "ARMATURE" and m.object == arm:
                            mesh = o
                            break
                    if mesh is not None:
                        break
    elif obj.type == "MESH":
        mesh = obj
        if obj.parent and obj.parent.type == "ARMATURE":
            arm = obj.parent
        else:
            for m in obj.modifiers:
                if m.type == "ARMATURE" and m.object is not None:
                    arm = m.object
                    break
    return arm, mesh


class MMDLITE_OT_translate_names(Operator):
    """Translate bone and morph names offline from Japanese to English with .L/.R symmetry."""

    bl_idname = "mmd_lite.translate_names"
    bl_label = "Translate Names (JP → EN)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm, mesh = resolve_mmd_lite_pair(context)
        if arm is None:
            self.report({"ERROR"}, "Select an MMD Lite Armature or Mesh")
            return {"CANCELLED"}

        used_bones: set[str] = set()
        renamed_bones = 0
        bone_name_map: dict[str, str] = {}
        for b in arm.data.bones:
            if b.name.startswith(("DEF-", "ORG-", "MCH-", "CTRL_", "SLD_")):
                used_bones.add(b.name)
                continue
            jp = b.get("mmd_name_j", b.name)
            en = b.get("mmd_name_e", "")
            new_n, role = translate_bone_name(jp, en, x_coord=float(b.head_local.x), used_names=used_bones)
            if new_n != b.name:
                old_n = b.name
                b.name = new_n
                bone_name_map[old_n] = b.name
                renamed_bones += 1
            if role:
                b["mmd_role"] = role

        if mesh is not None:
            for vg in mesh.vertex_groups:
                if vg.name in bone_name_map:
                    vg.name = bone_name_map[vg.name]

        renamed_morphs = 0
        if mesh is not None and mesh.data.shape_keys and mesh.data.shape_keys.key_blocks:
            used_m: set[str] = {"Basis"}
            morphs_meta = json.loads(arm.mmd_lite.morphs_json or "[]")
            meta_by_name = {m.get("name"): m for m in morphs_meta}
            for kb in mesh.data.shape_keys.key_blocks:
                if kb.name == "Basis":
                    continue
                mm = meta_by_name.get(kb.name)
                jp = mm.get("name_j", kb.name) if mm else kb.name
                en = mm.get("name_e", "") if mm else ""
                cat = int(mm.get("category", 4)) if mm else 4
                new_n, sem = translate_morph_name(jp, en, category=cat, used_names=used_m)
                if new_n != kb.name:
                    kb.name = new_n
                    renamed_morphs += 1
                if mm is not None:
                    mm["name"] = kb.name
                    if sem:
                        mm["semantic_id"] = sem
            jstr = json.dumps(morphs_meta, ensure_ascii=False)
            arm.mmd_lite.morphs_json = jstr
            mesh.mmd_lite.morphs_json = jstr

        arm.mmd_lite.is_translated = True
        if mesh is not None:
            mesh.mmd_lite.is_translated = True
        self.report({"INFO"}, f"Translated {renamed_bones} bones, {renamed_morphs} morphs")
        return {"FINISHED"}


class MMDLITE_OT_optimize_materials(Operator):
    """Analyze alpha, merge materials (or build texture atlases), and apply shaders."""

    bl_idname = "mmd_lite.optimize_materials"
    bl_label = "Optimize Materials & Shaders"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm, mesh = resolve_mmd_lite_pair(context)
        if arm is None or mesh is None:
            self.report({"ERROR"}, "Select an MMD Lite Armature or Mesh")
            return {"CANCELLED"}
        s = context.scene.mmd_lite_settings
        stats = material_optimizer.optimize_materials(
            mesh_obj=mesh,
            arm_obj=arm,
            merge_mode=s.merge_mode,
            atlas_max_size=s.atlas_max_size,
            shader_preset=s.shader_preset,
            alpha_clip_threshold=s.alpha_clip_threshold,
            translucent_render_method=s.translucent_render_method,
        )
        self.report(
            {"INFO"},
            f"Materials: {stats['orig_materials']} -> {stats['final_materials']} (atlases={stats['atlas_count']})",
        )
        return {"FINISHED"}


class MMDLITE_OT_rebuild_shaders(Operator):
    """Convert existing shaders on selected mesh(es) or MMD model in-place to the selected preset (works on MMD Lite, mmd_tools, Principled, and custom materials)"""

    bl_idname = "mmd_lite.rebuild_shaders"
    bl_label = "Convert / Apply Shader Preset"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        target_meshes: list[bpy.types.Object] = []
        seen_meshes: set[int] = set()
        touched_objs: list[bpy.types.Object] = []

        def _add_mesh(obj: bpy.types.Object | None) -> None:
            if obj is None or obj.type != "MESH":
                return
            ptr = obj.as_pointer()
            if ptr not in seen_meshes:
                seen_meshes.add(ptr)
                target_meshes.append(obj)

        def _add_armature_meshes(arm: bpy.types.Object) -> None:
            touched_objs.append(arm)
            for child in arm.children:
                _add_mesh(child)
            for o in bpy.data.objects:
                if o.type == "MESH":
                    for m in o.modifiers:
                        if m.type == "ARMATURE" and m.object == arm:
                            _add_mesh(o)
                            break

        candidates = list(context.selected_objects)
        if context.active_object is not None and context.active_object not in candidates:
            candidates.append(context.active_object)

        for obj in candidates:
            if obj.type == "MESH":
                _add_mesh(obj)
                if obj.parent and obj.parent.type == "ARMATURE":
                    touched_objs.append(obj.parent)
            elif obj.type == "ARMATURE":
                _add_armature_meshes(obj)

        if not target_meshes:
            arm, mesh = resolve_mmd_lite_pair(context)
            if mesh is not None:
                _add_mesh(mesh)
            if arm is not None:
                _add_armature_meshes(arm)

        if not target_meshes:
            self.report({"ERROR"}, "Select one or more Mesh objects (or an Armature with meshes)")
            return {"CANCELLED"}

        s = context.scene.mmd_lite_settings
        target_preset = s.shader_preset
        if target_preset == "ANIME_LIGHTING" and not shaders.has_material_lighting_nodes():
            self.report({"WARNING"}, "Blender 5.3 Material Lighting nodes unavailable; falling back to EEVEE_TOON")
            target_preset = "EEVEE_TOON"

        unique_mats: list[bpy.types.Material] = []
        seen_mats: set[int] = set()
        for mesh_obj in target_meshes:
            touched_objs.append(mesh_obj)
            for slot in mesh_obj.material_slots:
                mat = slot.material
                if mat is None:
                    continue
                ptr = mat.as_pointer()
                if ptr not in seen_mats:
                    seen_mats.add(ptr)
                    unique_mats.append(mat)

        if not unique_mats:
            self.report({"WARNING"}, "No materials found on selected mesh(es)")
            return {"CANCELLED"}

        converted = 0
        for mat in unique_mats:
            if shaders.convert_existing_material_shader(
                mat,
                preset=target_preset,
                alpha_clip_threshold=s.alpha_clip_threshold,
                translucent_render_method=s.translucent_render_method,
            ):
                converted += 1

        seen_meta: set[int] = set()
        for obj in touched_objs:
            ptr = obj.as_pointer()
            if ptr in seen_meta:
                continue
            seen_meta.add(ptr)
            if hasattr(obj, "mmd_lite") and obj.mmd_lite.is_mmd_lite_model:
                obj.mmd_lite.shader_preset = target_preset

        self.report(
            {"INFO"},
            f"Converted {converted} material(s) on {len(target_meshes)} mesh(es) to '{target_preset}'",
        )
        return {"FINISHED"}


class MMDLITE_OT_convert_rigify(Operator):
    """Convert MMD Lite model to a unified Rigify rig preserving secondary/physics bones."""

    bl_idname = "mmd_lite.convert_rigify"
    bl_label = "Convert to Rigify"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm, mesh = resolve_mmd_lite_pair(context)
        if arm is None or mesh is None:
            self.report({"ERROR"}, "Select an MMD Lite Armature or Mesh")
            return {"CANCELLED"}
        if arm.mmd_lite.is_rigified:
            self.report({"WARNING"}, "This model is already converted to Rigify")
            return {"CANCELLED"}
        s = context.scene.mmd_lite_settings
        try:
            rig_obj, cls = rigify_converter.convert_to_rigify(
                context,
                arm,
                mesh,
                keep_metarig=s.keep_metarig,
                keep_original_armature=s.keep_original_armature,
            )
        except Exception as exc:
            self.report({"ERROR"}, f"Rigify conversion failed: {exc}")
            logger.exception("Rigify conversion failed")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Rigify rig '{rig_obj.name}' created ({len(cls.physics_bones)} physics bones preserved)")
        return {"FINISHED"}


class MMDLITE_OT_build_face_rig(Operator):
    """Build or rebuild the hybrid face control rig (Eye Look-At + Primary + 2D Slider Board)."""

    bl_idname = "mmd_lite.build_face_rig"
    bl_label = "Build Face Control Rig"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm, mesh = resolve_mmd_lite_pair(context)
        if arm is None or mesh is None:
            self.report({"ERROR"}, "Select an MMD Lite Armature or Mesh")
            return {"CANCELLED"}
        s = context.scene.mmd_lite_settings
        try:
            stats = face_rig.build_face_control_rig(context, arm, mesh, board_scale=s.face_board_scale)
        except Exception as exc:
            self.report({"ERROR"}, f"Face rig build failed: {exc}")
            logger.exception("Face rig build failed")
            return {"CANCELLED"}
        self.report(
            {"INFO"},
            f"Face rig built: {stats['eyes']} eye ctrls, {stats['primary']} primary, {stats['sliders']} sliders",
        )
        return {"FINISHED"}


class MMDLITE_OT_apply_xpbd_physics(Operator):
    """Inject remapped PMX colliders, chains, cross-links, and layers into xpbd_bone_physics."""

    bl_idname = "mmd_lite.apply_xpbd_physics"
    bl_label = "Apply to XPBD Bone Physics"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm, _mesh = resolve_mmd_lite_pair(context)
        if arm is None:
            self.report({"ERROR"}, "Select an MMD Lite Armature or Mesh")
            return {"CANCELLED"}
        if not xpbd_bridge.is_xpbd_available():
            self.report({"ERROR"}, "xpbd_bone_physics add-on is not enabled")
            return {"CANCELLED"}
        s = context.scene.mmd_lite_settings
        try:
            stats = xpbd_bridge.apply_physics_to_xpbd(
                arm,
                layer_mode=s.xpbd_layer_mode,
                add_floor=s.xpbd_add_floor,
                replace_existing=s.xpbd_replace_existing,
                collider_source=s.xpbd_collider_source,
            )
        except Exception as exc:
            self.report({"ERROR"}, f"XPBD injection failed: {exc}")
            logger.exception("XPBD injection failed")
            return {"CANCELLED"}
        self.report(
            {"INFO"},
            f"XPBD applied: {stats['colliders']} cols, {stats['chains']} chains, {stats['overrides']} overrides, {stats['neighbor_links']} links",
        )
        return {"FINISHED"}


CLASSES = (
    MMDLITE_OT_translate_names,
    MMDLITE_OT_optimize_materials,
    MMDLITE_OT_rebuild_shaders,
    MMDLITE_OT_convert_rigify,
    MMDLITE_OT_build_face_rig,
    MMDLITE_OT_apply_xpbd_physics,
)
