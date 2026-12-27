"""File Import operator with optional one-click full pipeline."""

from __future__ import annotations

import logging
import bpy
from bpy.props import StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ImportHelper

from ..core import face_rig, importer, rigify_converter, xpbd_bridge

logger = logging.getLogger(__name__)


class MMDLITE_OT_import_model(Operator, ImportHelper):
    """Import a PMX/PMD model with optimization, optional Rigify conversion, face rig, and XPBD setup."""

    bl_idname = "mmd_lite.import_model"
    bl_label = "Import MMD Model Lite (.pmx/.pmd)"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".pmx"
    filter_glob: StringProperty(default="*.pmx;*.pmd", options={"HIDDEN"})

    def draw(self, context):
        layout = self.layout
        s = context.scene.mmd_lite_settings

        box = layout.box()
        box.label(text="Import & Optimization", icon="IMPORT")
        box.prop(s, "scale")
        box.prop(s, "translate_names")
        box.prop(s, "merge_mode")
        if s.merge_mode == "ATLAS":
            box.prop(s, "atlas_max_size")

        box_s = layout.box()
        box_s.label(text="Shaders", icon="SHADING_RENDERED")
        box_s.prop(s, "shader_preset")
        box_s.prop(s, "alpha_clip_threshold")
        box_s.prop(s, "translucent_render_method")

        box_r = layout.box()
        box_r.label(text="One-Click Pipeline", icon="ARMATURE_DATA")
        box_r.prop(s, "run_rigify")
        if s.run_rigify:
            box_r.prop(s, "keep_metarig")
            box_r.prop(s, "keep_original_armature")
        box_r.prop(s, "build_face_rig")
        if s.build_face_rig:
            box_r.prop(s, "face_board_scale")
        row = box_r.row()
        row.enabled = xpbd_bridge.is_xpbd_available()
        row.prop(s, "run_xpbd_setup")
        if s.run_xpbd_setup and xpbd_bridge.is_xpbd_available():
            box_r.prop(s, "xpbd_layer_mode")
            box_r.prop(s, "xpbd_collider_source")
            box_r.prop(s, "xpbd_add_floor")

    def execute(self, context):
        s = context.scene.mmd_lite_settings
        try:
            arm_obj, mesh_obj, stats = importer.import_pmx_lite(context, self.filepath, s)
        except Exception as exc:
            self.report({"ERROR"}, f"MMD Lite import failed: {exc}")
            logger.exception("MMD Lite import failed")
            return {"CANCELLED"}

        msg_parts = [
            f"Imported {stats['verts']} verts, {stats['orig_materials']}->{stats['opt_materials']} mats ({stats['total_s']:.2f}s)"
        ]

        if s.run_rigify:
            try:
                arm_obj, cls = rigify_converter.convert_to_rigify(
                    context,
                    arm_obj,
                    mesh_obj,
                    keep_metarig=s.keep_metarig,
                    keep_original_armature=s.keep_original_armature,
                )
                msg_parts.append(f"Rigify OK ({len(cls.physics_bones)} phys bones)")
            except Exception as exc:
                self.report({"WARNING"}, f"Rigify conversion skipped/failed: {exc}")
                logger.exception("Rigify conversion failed")

        if s.build_face_rig:
            try:
                fstats = face_rig.build_face_control_rig(context, arm_obj, mesh_obj, board_scale=s.face_board_scale)
                msg_parts.append(f"FaceRig ({fstats['sliders']} sliders)")
            except Exception as exc:
                self.report({"WARNING"}, f"Face rig generation skipped/failed: {exc}")
                logger.exception("Face rig generation failed")

        if s.run_xpbd_setup and xpbd_bridge.is_xpbd_available():
            try:
                xstats = xpbd_bridge.apply_physics_to_xpbd(
                    arm_obj,
                    layer_mode=s.xpbd_layer_mode,
                    add_floor=s.xpbd_add_floor,
                    replace_existing=s.xpbd_replace_existing,
                    collider_source=s.xpbd_collider_source,
                )
                msg_parts.append(
                    f"XPBD ({xstats['colliders']} cols, {xstats['chains']} chains, {xstats['neighbor_links']} links)"
                )
            except Exception as exc:
                self.report({"WARNING"}, f"XPBD setup skipped/failed: {exc}")
                logger.exception("XPBD setup failed")

        self.report({"INFO"}, " | ".join(msg_parts))
        return {"FINISHED"}


CLASSES = (MMDLITE_OT_import_model,)
