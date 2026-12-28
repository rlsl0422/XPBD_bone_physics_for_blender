"""3D Viewport N-Panel UI for MMD Tools Lite."""

from __future__ import annotations

import json
import bpy
from bpy.types import Panel

from .. import xpbd_optimizer
from ..core import finger_tools, xpbd_bridge
from ..operators.pipeline_ops import resolve_mmd_lite_pair


class MMDLITE_PT_main_panel(Panel):
    bl_label = "MMD Tools Lite"
    bl_idname = "MMDLITE_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MMD Lite"

    def draw(self, context):
        layout = self.layout
        s = context.scene.mmd_lite_settings
        arm, mesh = resolve_mmd_lite_pair(context)

        # 1. Import Section
        box = layout.box()
        box.label(text="Import PMX / PMD", icon="IMPORT")
        row = box.row(align=True)
        row.scale_y = 1.3
        row.operator("mmd_lite.import_model", text="Import MMD Model Lite", icon="FILE_FOLDER")
        box.prop(s, "scale")
        box.prop(s, "translate_names")

        # Pipeline quick toggles
        col_p = box.column(align=True)
        col_p.prop(s, "run_rigify")
        col_p.prop(s, "build_face_rig")
        r_xp = col_p.row(align=True)
        r_xp.enabled = xpbd_bridge.is_xpbd_available()
        r_xp.prop(s, "run_xpbd_setup")

        # Active Model Status
        if arm is not None and arm.mmd_lite.is_mmd_lite_model:
            meta = arm.mmd_lite
            st = layout.box()
            st.label(text=f"Model: {arm.name}", icon="OUTLINER_OB_ARMATURE")
            grid = st.grid_flow(columns=2, align=True)
            grid.label(text=f"Mats: {meta.original_material_count} → {meta.optimized_material_count}")
            grid.label(text=f"Bones: {len(arm.data.bones)}")
            grid.label(text=f"Rigify: {'Yes' if meta.is_rigified else 'No'}")
            grid.label(text=f"Face Rig: {'Yes' if meta.has_face_rig else 'No'}")
            if mesh is not None:
                sk_n = len(mesh.data.shape_keys.key_blocks) - 1 if (mesh.data.shape_keys and mesh.data.shape_keys.key_blocks) else 0
                grid.label(text=f"Verts: {len(mesh.data.vertices)}")
                grid.label(text=f"ShapeKeys: {max(0, sk_n)}")

        # 2. Names, Materials & Shaders
        mat_box = layout.box()
        mat_box.label(text="Materials & Shaders", icon="MATERIAL")
        mat_box.operator("mmd_lite.translate_names", icon="SORTALPHA")
        mat_box.prop(s, "merge_mode")
        if s.merge_mode == "ATLAS":
            mat_box.prop(s, "atlas_max_size")
        mat_box.prop(s, "shader_preset")
        if s.shader_preset == "ANIME_LIGHTING":
            info_row = mat_box.row()
            info_row.scale_y = 0.85
            info_row.label(text="5.3 Material Lighting + Env Ambient (in-place convert)", icon="LIGHT_SUN")
        mat_box.prop(s, "alpha_clip_threshold")
        mat_box.prop(s, "translucent_render_method")
        row_m = mat_box.row(align=True)
        row_m.operator("mmd_lite.optimize_materials", text="Optimize Mats", icon="MOD_DECIM")
        row_m.operator("mmd_lite.rebuild_shaders", text="Convert / Apply", icon="SHADING_RENDERED")

        # 3. Rigify & Face Control Rig
        rig_box = layout.box()
        rig_box.label(text="Rigify & Face Rig", icon="ARMATURE_DATA")
        rig_box.prop(s, "keep_metarig")
        rig_box.prop(s, "keep_original_armature")
        rig_box.operator("mmd_lite.convert_rigify", icon="OUTLINER_OB_ARMATURE")
        rig_box.prop(s, "face_board_scale")
        rig_box.operator("mmd_lite.build_face_rig", icon="OUTLINER_DATA_ARMATURE")

        if arm is not None and arm.mmd_lite.has_face_rig and hasattr(arm.data, "collections"):
            col_row = rig_box.row(align=True)
            for cname, label in (
                ("Face - On-Face", "Controls"),
                ("Face - Guides", "Guides"),
                ("Face - Morph Sliders", "Sliders"),
            ):
                bcol = arm.data.collections.get(cname)
                if bcol is not None:
                    col_row.prop(bcol, "is_visible", text=label, toggle=True)

        if arm is not None and "CTRL_Eyes" in arm.pose.bones:
            eye_pb = arm.pose.bones["CTRL_Eyes"]
            if "follow_head" in eye_pb:
                rig_box.prop(eye_pb, '["follow_head"]', text="Eye Target Follow Head", slider=True)

        if arm is not None and "CTRL_FaceBoard_Root" in arm.pose.bones:
            fb_pb = arm.pose.bones["CTRL_FaceBoard_Root"]
            if "follow_head" in fb_pb:
                rig_box.prop(fb_pb, '["follow_head"]', text="Face Board Follow Head", slider=True)

        # 3b. Finger Quick-Fix Tools (shown when Rigify finger bones exist)
        if arm is not None and finger_tools.has_rigify_fingers(arm):
            f_box = layout.box()
            hdr = f_box.row(align=True)
            icon = "TRIA_DOWN" if s.finger_tools_expanded else "TRIA_RIGHT"
            hdr.prop(s, "finger_tools_expanded", text="Finger Quick-Fix", icon=icon, emboss=False)
            if s.finger_tools_expanded:
                row_cfg = f_box.row(align=True)
                row_cfg.prop(s, "finger_tool_scope", text="")
                row_cfg.prop(s, "finger_tool_mirror", text="Mirror", toggle=True)

                row_prev = f_box.row(align=True)
                op_curl = row_prev.operator("mmd_lite.finger_test_curl", text="Test Curl", icon="MOD_SIMPLEDEFORM")
                op_curl.reset_only = False
                op_rst = row_prev.operator("mmd_lite.finger_test_curl", text="Reset", icon="LOOP_BACK")
                op_rst.reset_only = True

                # Bend direction (Roll)
                f_box.label(text="Bend Direction (Curl Roll)", icon="ORIENTATION_GIMBAL")
                row_r1 = f_box.row(align=True)
                op = row_r1.operator("mmd_lite.finger_roll", text="Flip 180°", icon="FILE_REFRESH")
                op.angle_deg = 180.0
                op.auto_palm = False
                op = row_r1.operator("mmd_lite.finger_roll", text="Auto Palm", icon="HAND")
                op.auto_palm = True

                row_r2 = f_box.row(align=True)
                for deg, lbl in ((-90.0, "-90°"), (-15.0, "-15°"), (15.0, "+15°"), (90.0, "+90°")):
                    op = row_r2.operator("mmd_lite.finger_roll", text=lbl)
                    op.angle_deg = deg
                    op.auto_palm = False

                # Phalanx shift & manual joint refit
                f_box.label(text="Phalanx Shift & Joints", icon="BONE_DATA")
                row_sh = f_box.row(align=True)
                op = row_sh.operator("mmd_lite.finger_shift_phalanx", text="← Inward", icon="BACK")
                op.direction = -1
                op = row_sh.operator("mmd_lite.finger_shift_phalanx", text="Outward →", icon="FORWARD")
                op.direction = 1
                row_sh.prop(s, "finger_tool_reweight", text="W", toggle=True)

                row_ed = f_box.row(align=True)
                row_ed.operator("mmd_lite.finger_edit_joints", text="Edit Joints", icon="EDITMODE_HLT")
                row_ed.operator("mmd_lite.finger_sync_joints", text="Sync Joints", icon="CHECKMARK")

        # 4. XPBD Bone Physics Bridge
        xp_box = layout.box()
        xp_box.label(text="XPBD Bone Physics Bridge", icon="PHYSICS")
        if arm is not None and arm.mmd_lite.physics_json:
            try:
                pd = json.loads(arm.mmd_lite.physics_json)
                rigs = pd.get("rigids", [])
                jnts = pd.get("joints", [])
                m0 = sum(1 for r in rigs if r.get("mode") == 0)
                m12 = sum(1 for r in rigs if r.get("mode") in (1, 2))
                cross_j = sum(1 for j in jnts if j.get("joint_kind") == "CROSS")
                xp_box.label(text=f"PMX Data: {m0} Cols | {m12} Dyn | {cross_j} Cross-Links")
            except Exception:
                pass
        xp_box.prop(s, "xpbd_layer_mode")
        xp_box.prop(s, "xpbd_collider_source")
        xp_box.prop(s, "xpbd_add_floor")
        xp_box.prop(s, "xpbd_replace_existing")
        if xpbd_bridge.is_xpbd_available():
            r_btn = xp_box.row()
            r_btn.scale_y = 1.2
            r_btn.operator("mmd_lite.apply_xpbd_physics", icon="PLAY")
            xpbd_optimizer.draw_ui(xp_box, context)
        else:
            xp_box.label(text="xpbd_bone_physics add-on not enabled", icon="ERROR")


CLASSES = (MMDLITE_PT_main_panel,)
