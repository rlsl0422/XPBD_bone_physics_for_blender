"""N-Panel UI, UILists, categorized menus, and 3D Viewport Header controls for XPBD Bone Physics."""

from __future__ import annotations

import bpy
from bpy.types import Menu, Panel, UIList

from ..core.auto_setup import expand_chain_bones
from ..core.curve_store import get_group_curve_node
from ..core.manager import SimulationManager
from ..core.xpbd_bridge import XpbdSolver
from ..operators.operators import collect_batch_chain_indices, find_linked_armature
from ..properties import NUM_COLLISION_LAYERS, get_layer_label, is_experimental_cloth_enabled
from .theme_ui import (
    draw_accent_bar,
    draw_divider,
    draw_panel_header_badge,
    draw_sub_card_header,
    draw_sub_panel,
    get_accent_icon_id,
)


_DISPLAY_STYLE_ICONS = {
    "WIRE": "SHADING_WIRE",
    "SOLID": "SHADING_SOLID",
    "SOLID_WIRE": "OVERLAY",
}


_SHAPE_BADGES = {
    "CAPSULE": ("MESH_CAPSULE", "Cap"),
    "SPHERE": ("MESH_UVSPHERE", "Sph"),
    "BOX": ("MESH_CUBE", "Box"),
    "ROUNDED_BOX": ("MOD_BEVEL", "R-Box"),
    "PLANE": ("MESH_GRID", "Pln"),
}

_DEPTH_BADGES = {
    "XRAY": ("XRAY", "X-Ray"),
    "IN_FRONT": ("OVERLAY", "In Front"),
    "OCCLUDED": ("SHADING_SOLID", "Occluded"),
}

_EDIT_MODE_HINTS = {
    "SIZE": "Drag colored RGB axis stems in 3D View to resize",
    "MOVE": "Drag XYZ arrows, XY/YZ/XZ planes, or center ring in 3D View",
    "ROTATE": "Drag XYZ rotation rings in 3D View to rotate collider",
    "ALL": "Drag outer Move arrows, middle Rotate rings, or inner Scale stems",
}


def _draw_layer_bit_grid(layout, sim_pg, target_pg, prop_prefix: str, header_text: str, show_all_none: bool = False) -> None:
    """Draw a compact 4x2 generic collision layer/mask bit grid."""
    hdr = layout.row(align=True)
    hdr.label(text=header_text)
    if show_all_none:
        op_all = hdr.operator("xpbdbone.set_group_collision_mask", text="All")
        op_all.action = "ALL"
        op_none = hdr.operator("xpbdbone.set_group_collision_mask", text="None")
        op_none.action = "NONE"
    for row_start in range(0, NUM_COLLISION_LAYERS, 4):
        r = layout.row(align=True)
        for idx in range(row_start, min(row_start + 4, NUM_COLLISION_LAYERS)):
            r.prop(target_pg, f"{prop_prefix}{idx}", text=get_layer_label(sim_pg, idx, short=True), toggle=True)


def _draw_layer_names_panel(
    layout,
    sim_pg,
    target_pg,
    panel_id: str,
    show_mask: bool = True,
    accent_key: str = "sub_layers_cool",
    boxed: bool = True,
) -> None:
    """Collapsible sub-panel for editing custom layer 1-8 labels and raw 32-bit bitmasks."""
    _card, lbody = draw_sub_panel(
        layout,
        panel_id,
        "Layer Names & Bitmask",
        accent_key,
        fallback_icon="PREFERENCES",
        default_closed=True,
        boxed=boxed,
    )
    if lbody is not None:
        bcol = lbody.column(align=True)
        _apply_split(bcol)
        bcol.prop(target_pg, "collision_layer", text="Layer Bitmask")
        if show_mask:
            bcol.prop(target_pg, "collision_mask", text="Mask Bitmask")
        draw_divider(lbody, factor=0.5)
        if len(sim_pg.layer_names) >= NUM_COLLISION_LAYERS:
            nhdr = lbody.row(align=True)
            nhdr.label(text="Layer Labels (1-8):")
            op_rst = nhdr.operator("xpbdbone.init_layer_names", text="Reset", icon="LOOP_BACK")
            op_rst.reset = True
            ncol = lbody.column(align=True)
            for idx in range(NUM_COLLISION_LAYERS):
                ncol.prop(sim_pg.layer_names[idx], "name", text=f"L{idx + 1}")
        else:
            op_init = lbody.operator("xpbdbone.init_layer_names", text="Customize Layer Names", icon="GREASEPENCIL")
            op_init.reset = False


def _apply_split(layout, factor: float = 0.44) -> None:
    layout.use_property_split = True
    layout.use_property_decorate = False


def _draw_visual_curve_editor(layout, arm, group_name: str, curve_pg, curve_attr: str, label: str) -> None:
    """Interactive CurveMapping graph widget with 2-row preset strip to prevent narrow-panel clipping."""
    box = layout.box()
    r_hdr = box.row(align=True)
    r_hdr.prop(curve_pg, "enabled", text=label)
    if not curve_pg.enabled:
        return

    r_pre = box.row(align=True)
    for preset_id, btn_txt in (("FLAT", "Flat"), ("TAPER_TIP", "Taper"), ("FLARE_HEM", "Flare"), ("ROOT_STIFF", "Root+"), ("BELL", "Bell")):
        op = r_pre.operator("xpbdbone.apply_curve_preset", text=btn_txt)
        op.curve_attr = curve_attr
        op.preset = preset_id

    node = get_group_curve_node(arm, group_name, curve_attr)
    if node is not None:
        box.template_curve_mapping(node, "mapping", type="NONE")
        cap = box.row()
        cap.enabled = False
        cap.label(text="X: Root (0) -> Tip (1) · Y: 0.0–1.0 (Max 1.0)", icon="FCURVE")
    else:
        box.operator("xpbdbone.init_curve_editor", text="Initialize Visual Curve Editor", icon="FCURVE")


def draw_bake_controls(layout, sim_pg, is_standalone: bool = False) -> None:
    """Reusable Keyframe Bake control block (isolated for future Bake extensions)."""
    bbox = layout.box()
    _apply_split(bbox)
    bbox.prop(sim_pg, "bake_use_scene_range")
    if not sim_pg.bake_use_scene_range:
        col_rng = bbox.column(align=True)
        col_rng.prop(sim_pg, "bake_frame_start", text="Frame Start")
        col_rng.prop(sim_pg, "bake_frame_end", text="End")
    col_pre = bbox.column(align=True)
    col_pre.prop(sim_pg, "bake_preroll_frames", text="Pre-roll")
    col_pre.prop(sim_pg, "bake_subframes", text="Subframes")
    if not is_standalone and is_experimental_cloth_enabled() and len(getattr(sim_pg, "cloth_meshes", ())) > 0:
        col_pre.prop(sim_pg, "bake_include_cloth", text="Bake Cloth Caches")
    r_bop = layout.row(align=True)
    r_bop.scale_y = 1.2
    lbl = "Bake Cloth Cache" if is_standalone else "Bake Keyframes"
    r_bop.operator("xpbdbone.bake_keyframes", text=lbl, icon="KEYTYPE_KEYFRAME_VEC")
    r_bop.operator("xpbdbone.clear_baked_keyframes", text="Clear Bake" if is_standalone else "Clear Keys", icon="TRASH")


def _resolve_ui_sim_object(context):
    """Return (sim_obj, sim_pg, is_standalone_cloth) for active Armature or Standalone Cloth Mesh."""
    active = getattr(context, "active_object", None)
    if active is None or not hasattr(active, "xpbd_bone_physics"):
        return (None, None, False)
    sim_pg = active.xpbd_bone_physics
    if active.type == "ARMATURE":
        return (active, sim_pg, False)
    if active.type == "MESH" and sim_pg.is_standalone_cloth:
        return (active, sim_pg, True)
    return (None, None, False)


def _count_group_links(arm_obj, sim_pg, gname: str) -> int:
    if not gname or not sim_pg.neighbor_links:
        return 0
    arm_data = arm_obj.data
    g_bones = set()
    for ch in sim_pg.chains:
        cg = (ch.group_name or ch.chain_name or "Misc").strip() or "Misc"
        if cg == gname and ch.root_bone:
            for bn in expand_chain_bones(arm_data, ch.root_bone, ch.end_bone):
                g_bones.add(bn)
    if not g_bones:
        return 0
    return sum(1 for nl in sim_pg.neighbor_links if nl.bone_a in g_bones or nl.bone_b in g_bones)


class XPBDBONE_UL_groups(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            sh_icon, sh_tag = _SHAPE_BADGES.get(getattr(item, "shape_type", "CAPSULE"), ("MESH_CAPSULE", "Cap"))
            row = layout.row(align=True)
            row.prop(item, "enabled", text="")
            row.label(text=item.name, icon=sh_icon)
            sub = row.row(align=True)
            sub.alignment = "RIGHT"
            sub.enabled = False
            b_cnt = getattr(item, "bone_count", 0)
            info = f"{item.chain_count}ch · {b_cnt}B · {sh_tag}" if b_cnt > 0 else f"{item.chain_count}ch · {sh_tag}"
            sub.label(text=info)
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=item.name)


class XPBDBONE_UL_chains(UIList):
    def filter_items(self, context, data, propname):
        items = getattr(data, propname)
        if not getattr(data, "filter_chains_by_group", False) or not data.active_group_name:
            return ([], [])
        target = data.active_group_name
        bitflag = self.bitflag_filter_item
        flags = [
            bitflag if ((ch.group_name or ch.chain_name or "Misc").strip() or "Misc") == target else 0
            for ch in items
        ]
        return (flags, [])

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            sh_icon, _ = _SHAPE_BADGES.get(item.shape_type, ("BONE_DATA", ""))
            row = layout.row(align=True)
            chk_icon = "CHECKBOX_HLT" if item.ui_selected else "CHECKBOX_DEHLT"
            row.prop(item, "ui_selected", text="", icon=chk_icon, emboss=False)
            row.label(text=item.chain_name, icon=sh_icon)
            sub = row.row(align=True)
            sub.alignment = "RIGHT"
            sub.enabled = False
            sub.label(text=item.group_name)
            row.prop(item, "enabled", text="", icon="HIDE_OFF" if item.enabled else "HIDE_ON", emboss=False)
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=item.chain_name)


class XPBDBONE_UL_colliders(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            sh_icon, sh_tag = _SHAPE_BADGES.get(item.shape_type, ("MESH_CAPSULE", "Col"))
            target = item.bone_name if item.attach_mode == "BONE" else (
                item.target_object.name if item.target_object else item.attach_mode
            )
            row = layout.row(align=True)
            row.prop(item, "enabled", text="")
            row.label(text=item.name, icon=sh_icon)
            sub = row.row(align=True)
            sub.alignment = "RIGHT"
            sub.enabled = False
            sub.label(text=f"{target} ({sh_tag})" if target else sh_tag)
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=item.name)


class XPBDBONE_UL_overrides(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            layout.label(text=item.bone_name or "(Unassigned)", icon="BONE_DATA")


class XPBDBONE_MT_group_presets(Menu):
    """Categorized material and behavior presets for the active Chain Group."""

    bl_idname = "XPBDBONE_MT_group_presets"
    bl_label = "Group Presets"

    def draw(self, context):
        layout = self.layout

        def add_item(preset_id: str, label: str, icon: str = "NONE") -> None:
            op = layout.operator("xpbdbone.apply_group_preset", text=label, icon=icon)
            op.preset = preset_id

        layout.label(text="Hair", icon="FORCE_HARMONIC")
        add_item("HAIR_SILKY", "Silky Flowing Hair", "FORCE_WIND")
        add_item("HAIR_WAVY", "Wavy / Bouncy Curls", "FORCE_HARMONIC")
        add_item("HAIR_ANIME", "Anime / Driven Strands", "CON_ROTLIMIT")

        layout.separator()
        layout.label(text="Cloth & Skirt", icon="MOD_CLOTH")
        add_item("CLOTH_PLEATED_SKIRT", "Pleated Skirt", "MOD_CLOTH")
        add_item("SKIRT_CLOTH", "Skirt Cloth (Default)", "MESH_CIRCLE")
        add_item("CLOTH_SILK", "Silk / Chiffon", "FORCE_WIND")
        add_item("CLOTH_COTTON", "Cotton / Linen", "MOD_BEVEL")
        add_item("CLOTH_HEAVY", "Heavy Coat / Wool", "MESH_CUBE")

        layout.separator()
        layout.label(text="Accessories & Creatures", icon="BONE_DATA")
        add_item("TAIL_TENTACLE", "Tail / Tentacle", "ORIENTATION_LOCAL")
        add_item("RIGID_ACCESSORY", "Rigid Accessory / Tie", "OBJECT_ORIGIN")
        add_item("ACTIVE_RAGDOLL_LIMB", "Active Ragdoll Limb", "ARMATURE_DATA")


class XPBDBONE_PT_main(Panel):
    bl_label = "XPBD Bone Physics"
    bl_idname = "XPBDBONE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "XPBD Physics"

    def _draw_linked_mesh_helper(self, layout, context, active_obj, linked_arm) -> None:
        box = layout.box()
        box.label(text=f"Linked Armature: {linked_arm.name}", icon="ARMATURE_DATA")
        row = box.row(align=True)
        row.scale_y = 1.25
        op_sel = row.operator("xpbdbone.select_linked_armature", text="Select Armature", icon="OUTLINER_OB_ARMATURE")
        op_sel.enter_pose = False
        op_pose = row.operator("xpbdbone.select_linked_armature", text="Pose Mode", icon="POSE_HLT")
        op_pose.enter_pose = True

        lsim = linked_arm.xpbd_bone_physics
        if lsim.is_setup:
            qbox = layout.box()
            qrow = qbox.row(align=True)
            sim_icon = "PAUSE" if lsim.live_viewport_sim else "PLAY"
            sim_txt = "Sim: ON" if lsim.live_viewport_sim else "Sim: OFF"
            qrow.prop(lsim, "live_viewport_sim", text=sim_txt, toggle=True, icon=sim_icon)
            qrow.prop(lsim, "gizmo_enabled", text="Gizmos", toggle=True, icon=_DISPLAY_STYLE_ICONS.get(lsim.gizmo_display_style, "SHADING_WIRE"))
            d_icon, d_txt = _DEPTH_BADGES.get(lsim.gizmo_depth_mode, ("XRAY", "X-Ray"))
            qrow.operator("xpbdbone.cycle_gizmo_depth", text=d_txt, icon=d_icon)
        else:
            sub = box.row()
            sub.enabled = False
            sub.label(text="Select the Armature to set up XPBD physics.")

        # 1-Click XPBD Cloth registration (Experimental Preference gated)
        if active_obj is not None and active_obj.type == "MESH" and is_experimental_cloth_enabled(context):
            cbox = layout.box()
            existing_idx = -1
            existing_cfg = None
            for i, c_cfg in enumerate(lsim.cloth_meshes):
                if getattr(c_cfg, "mesh_object", None) == active_obj:
                    existing_idx = i
                    existing_cfg = c_cfg
                    break
            if existing_cfg is None:
                cbox.label(text=f"Cloth Simulation: {active_obj.name}", icon="MOD_CLOTH")
                crow = cbox.row()
                crow.scale_y = 1.3
                op_add = crow.operator("xpbdbone.add_cloth_mesh", text="+ Add as XPBD Cloth (Skirt/Cape)", icon="MOD_CLOTH")
                op_add.mesh_name = active_obj.name
                op_add.armature_name = linked_arm.name
            else:
                cbox.label(text=f"XPBD Cloth Active: {active_obj.name}", icon="MOD_CLOTH")
                if existing_cfg.detected_summary:
                    srow = cbox.row()
                    srow.enabled = False
                    srow.label(text=existing_cfg.detected_summary)
                crow = cbox.row(align=True)
                crow.operator("xpbdbone.rebuild_cloth_proxy", text="Rebuild", icon="MOD_BUILD")
                crow.operator("xpbdbone.paint_cloth_pin", text="Paint Pin", icon="WPAINT_HLT")
                crow.operator("xpbdbone.bake_cloth_cache", text="Bake", icon="KEYTYPE_KEYFRAME_VEC")
                op_rm = crow.operator("xpbdbone.remove_cloth_mesh", text="", icon="TRASH")
                op_rm.index = existing_idx

            sbox = layout.box()
            sbox.operator("xpbdbone.setup_standalone_cloth", text="Use Standalone Cloth (Ignore Armature)", icon="MESH_DATA")

    def _draw_active_mode_banner(self, layout, arm, sim_pg, ui_pg) -> None:
        grab_active = bool(getattr(ui_pg, "is_grab_modal_active", False))
        pick_active = bool(getattr(ui_pg, "is_pick_collider_active", False))
        chain_sel_active = bool(getattr(ui_pg, "is_chain_select_active", False))
        shape_active = bool(sim_pg.shape_edit_3d and sim_pg.active_group_name)
        col_mode = sim_pg.collider_edit_mode

        if not (grab_active or pick_active or chain_sel_active or shape_active or col_mode != "OFF"):
            return

        banner = layout.box()
        top = banner.row(align=True)
        if chain_sel_active:
            top.label(text="Interactive Chain Select Active", icon="EYEDROPPER")
            hint = banner.row()
            hint.enabled = False
            hint.label(text="1) Click End Bone · 2) Move Mouse to Expand Range · 3) Click to Confirm (RMB/ESC Cancel)")
        elif grab_active:
            top.label(text=f"Grab Brush Active (R={sim_pg.grab_radius:.2f}m)", icon="HAND")
            hint = banner.row()
            hint.enabled = False
            hint.label(text="LMB Drag · Shift+Wheel / [ ] Radius · G Group · RMB/ESC Exit")
        elif pick_active:
            top.label(text="Pick Collider Mode Active", icon="EYEDROPPER")
            top.operator("xpbdbone.finish_3d_edit", text="Done", icon="CHECKMARK")
            hint = banner.row()
            hint.enabled = False
            hint.label(text="Click any collider wireframe in 3D View · RMB/ESC Cancel")
        else:
            parts = []
            if shape_active:
                parts.append(f"Shape: {sim_pg.active_group_name}")
            if col_mode != "OFF" and 0 <= sim_pg.active_collider_index < len(sim_pg.colliders):
                cname = sim_pg.colliders[sim_pg.active_collider_index].name
                parts.append(f"Collider ({col_mode.title()}): {cname}")
            top.label(text=" · ".join(parts) or "3D Edit Active", icon="GIZMO")
            top.operator("xpbdbone.finish_3d_edit", text="Done", icon="CHECKMARK")
            hint_txt = _EDIT_MODE_HINTS.get(col_mode) or "Drag 3D viewport handles to adjust group collision dimensions"
            hint = banner.row()
            hint.enabled = False
            hint.label(text=hint_txt)

    def _draw_standalone_cloth_main(self, layout, mesh_obj, sim_pg, ui_pg) -> None:
        box = layout.box()
        box.label(text=f"Standalone Cloth: {mesh_obj.name}", icon="MOD_CLOTH")
        row = box.row(align=True)
        row.scale_y = 1.35
        sim_icon = "PAUSE" if sim_pg.live_viewport_sim else "PLAY"
        sim_txt = "Sim: ON" if sim_pg.live_viewport_sim else "Sim: OFF"
        row.prop(sim_pg, "live_viewport_sim", text=sim_txt, toggle=True, icon=sim_icon)
        sub_f = row.row(align=True)
        sub_f.enabled = sim_pg.live_viewport_sim
        sub_f.prop(sim_pg, "freeze_sim", text="Freeze", toggle=True, icon="FREEZE")
        row.operator("xpbdbone.reset_sim", text="Reset", icon="FILE_REFRESH")

        col_ctl = box.column(align=True)
        _apply_split(col_ctl)
        col_ctl.prop(sim_pg, "influence", slider=True)
        row2 = box.row(align=True)
        row2.prop(sim_pg, "enabled", text="Enabled")
        row2.prop(sim_pg, "sync_timeline_playback", text="Timeline Sync")

        tbox = layout.box()
        trow = tbox.row(align=True)
        trow.scale_y = 1.1
        wind_on = sim_pg.wind_strength > 0.05
        trow.operator("xpbdbone.toggle_wind", text="Wind: ON" if wind_on else "Wind", depress=wind_on, icon="FORCE_WIND")
        grab_active = bool(getattr(ui_pg, "is_grab_modal_active", False))
        trow.operator("xpbdbone.interactive_grab", text="Grabbing..." if grab_active else "Grab 3D", depress=grab_active, icon="HAND")
        trow.operator("xpbdbone.add_cloth_test_collider", text="+ Test Collider", icon="MESH_CAPSULE")

        ghdr, gbody = tbox.panel("xpbd_main_grab_brush", default_closed=True)
        ghdr.label(text=f"Grab Brush (R = {sim_pg.grab_radius:.2f} m)", icon="HAND")
        if gbody is not None:
            gcol = gbody.column(align=True)
            _apply_split(gcol)
            gcol.prop(sim_pg, "grab_radius", text="Brush Radius")
            gcol.prop(sim_pg, "grab_strength", text="Strength", slider=True)
            gcol.prop(sim_pg, "grab_falloff", text="Falloff")

        cs = SimulationManager.get_instance().get_standalone_cloth_session(mesh_obj)
        if sim_pg.cloth_meshes:
            c0 = sim_pg.cloth_meshes[0]
            if c0.detected_summary:
                srow = layout.row()
                srow.enabled = False
                ms_txt = f" · {cs.last_step_ms:.2f} ms" if cs is not None else ""
                srow.label(text=f"{c0.detected_summary}{ms_txt}", icon="TIME")

        op_rm = layout.operator("xpbdbone.remove_cloth_mesh", text="Remove Standalone Cloth", icon="TRASH")
        op_rm.index = 0

    def draw(self, context):
        layout = self.layout
        active = context.active_object
        ui_pg = getattr(context.scene, "xpbd_bone_physics_ui", None)
        if active is None or active.type != "ARMATURE":
            if active is not None and active.type == "MESH":
                m_sim = active.xpbd_bone_physics
                if m_sim.is_standalone_cloth:
                    self._draw_standalone_cloth_main(layout, active, m_sim, ui_pg)
                    return
                linked = find_linked_armature(active)
                if linked is not None:
                    self._draw_linked_mesh_helper(layout, context, active, linked)
                elif is_experimental_cloth_enabled(context):
                    box = layout.box()
                    box.label(text=f"Standalone Mesh: {active.name} ({len(active.data.vertices)} verts)", icon="MESH_DATA")
                    row = box.row()
                    row.scale_y = 1.4
                    row.operator("xpbdbone.setup_standalone_cloth", text="Setup Standalone XPBD Cloth", icon="MOD_CLOTH")
                    sub = box.row()
                    sub.enabled = False
                    sub.label(text="Simulates skirt/cape/cloth directly without an Armature")
                else:
                    box = layout.box()
                    box.label(text="Select a character Armature", icon="INFO")
                    sub = box.row()
                    sub.enabled = False
                    sub.label(text="Standalone Cloth is available in Preferences > Experimental")
                return
            box = layout.box()
            box.label(text="Select a character Armature or Cloth Mesh", icon="INFO")
            return

        arm = active
        sim_pg = arm.xpbd_bone_physics
        if not sim_pg.is_setup and len(sim_pg.chains) == 0 and len(sim_pg.colliders) == 0:
            box = layout.box()
            box.label(text=f"Armature: {arm.name} ({len(arm.data.bones)} bones)", icon="ARMATURE_DATA")
            row = box.row()
            row.scale_y = 1.45
            row.operator("xpbdbone.one_click_setup", text="1-Click Auto-Setup XPBD Physics", icon="PHYSICS")
            sub = box.row()
            sub.enabled = False
            sub.label(text="Detects Hair, Skirt, Tie & Humanoid Colliders")
            box.separator()
            box.operator("xpbdbone.manual_init", text="Manual Init (Start Blank)", icon="TOOL_SETTINGS")
            return

        ui_pg = getattr(context.scene, "xpbd_bone_physics_ui", None)

        # Hero Simulation Bar
        box = layout.box()
        row = box.row(align=True)
        row.scale_y = 1.35
        sim_icon = "PAUSE" if sim_pg.live_viewport_sim else "PLAY"
        sim_txt = "Sim: ON" if sim_pg.live_viewport_sim else "Sim: OFF"
        row.prop(sim_pg, "live_viewport_sim", text=sim_txt, toggle=True, icon=sim_icon)
        sub_f = row.row(align=True)
        sub_f.enabled = sim_pg.live_viewport_sim
        sub_f.prop(sim_pg, "freeze_sim", text="Freeze", toggle=True, icon="FREEZE")
        row.operator("xpbdbone.reset_sim", text="Reset", icon="FILE_REFRESH")

        col_ctl = box.column(align=True)
        _apply_split(col_ctl)
        col_ctl.prop(sim_pg, "influence", slider=True)
        row2 = box.row(align=True)
        row2.prop(sim_pg, "enabled", text="Active")
        row2.prop(sim_pg, "sync_timeline_playback", text="Timeline Sync")
        row2.prop(sim_pg, "gizmo_show_profiler", text="HUD", icon="TIME", toggle=True)

        # Contextual Active 3D Mode Banner
        self._draw_active_mode_banner(layout, arm, sim_pg, ui_pg)

        # Interactive Play & Grab Card
        tbox = layout.box()
        tbox.prop(sim_pg, "preview_motion_mode", text="")
        trow = tbox.row(align=True)
        trow.scale_y = 1.1
        wind_on = sim_pg.wind_strength > 0.05
        trow.operator("xpbdbone.toggle_wind", text="Wind: ON" if wind_on else "Wind", depress=wind_on, icon="FORCE_WIND")
        trow.operator("xpbdbone.poke_impulse", text="Poke", icon="FORCE_FORCE")
        grab_active = bool(getattr(ui_pg, "is_grab_modal_active", False))
        trow.operator("xpbdbone.interactive_grab", text="Grabbing..." if grab_active else "Grab 3D", depress=grab_active, icon="HAND")

        if wind_on:
            wrow = tbox.row(align=True)
            _apply_split(wrow)
            wrow.prop(sim_pg, "wind_strength", text="Wind Strength")

        ghdr, gbody = tbox.panel("xpbd_main_grab_brush", default_closed=True)
        ghdr.label(text=f"Grab Brush (R = {sim_pg.grab_radius:.2f} m)", icon="HAND")
        if gbody is not None:
            gcol = gbody.column(align=True)
            _apply_split(gcol)
            gcol.prop(sim_pg, "grab_radius", text="Brush Radius")
            gcol.prop(sim_pg, "grab_strength", text="Strength", slider=True)
            gcol.prop(sim_pg, "grab_falloff", text="Falloff")
            gcol.prop(sim_pg, "grab_same_group_only", text="Same Group Only")


def _draw_group_tab_shape(box, arm, sim_pg, gt, gname: str) -> None:
    srow = box.row(align=True)
    srow.scale_y = 1.1
    srow.prop(gt, "shape_type", expand=True)

    erow = box.row()
    erow.prop(sim_pg, "shape_edit_3d", text="Edit Group Shape in 3D Viewport", toggle=True, icon="GIZMO")

    dcol = box.column(align=True)
    _apply_split(dcol)
    if gt.shape_type in ("BOX", "ROUNDED_BOX"):
        dcol.prop(gt, "box_size", index=0, text="Width (X)")
        dcol.prop(gt, "box_size", index=1, text="Length (Y)")
        dcol.prop(gt, "box_size", index=2, text="Thickness (Z)")
        if gt.shape_type == "ROUNDED_BOX":
            dcol.prop(gt, "corner_radius", text="Corner Bevel")
    else:
        dcol.prop(gt, "radius", text="Radius")

    if gt.shape_type == "CAPSULE":
        cap_box = box.box()
        draw_sub_card_header(cap_box, "Capsule Bone Fit", "sub_shape_fit", fallback_icon="MESH_CAPSULE")
        crow = cap_box.row(align=True)
        crow.prop(gt, "capsule_fit_mode", expand=True)
        ccol = cap_box.column(align=True)
        _apply_split(ccol)
        if gt.capsule_fit_mode == "SPAN_BONE":
            ccol.prop(gt, "capsule_length_scale", slider=True)
        elif gt.capsule_fit_mode == "FIXED_LENGTH":
            ccol.prop(gt, "capsule_length")

    if gt.shape_type in ("BOX", "ROUNDED_BOX"):
        _oc, obody = draw_sub_panel(
            box,
            "xpbd_shape_orient",
            "Orientation & Offset",
            "sub_orient",
            fallback_icon="ORIENTATION_LOCAL",
            default_closed=True,
        )
        if obody is not None:
            ocol = obody.column(align=True)
            _apply_split(ocol)
            ocol.prop(gt, "shape_orientation_mode", text="Alignment")
            ocol.prop(gt, "shape_rotation_offset_deg", text="Rot Offset")
            hint = obody.row()
            hint.enabled = False
            hint.label(text="X: Width · Y: Bone Axis · Z: Outward Normal", icon="INFO")

    _cc, cbody = draw_sub_panel(
        box,
        "xpbd_shape_size_curve",
        "Size Profile (Root -> Tip)",
        "sub_curve",
        fallback_icon="FCURVE",
        default_closed=True,
        header_prop=(gt.radius_curve, "enabled", "Size Profile (Root -> Tip)"),
    )
    if cbody is not None:
        _draw_visual_curve_editor(cbody, arm, gname, gt.radius_curve, "radius_curve", "Enable Size Curve")


def _draw_group_tab_physics(box, arm, gt, gname: str) -> None:
    core = box.column(align=True)
    _apply_split(core)
    core.prop(gt, "pose_stiffness", slider=True)
    core.prop(gt, "mass")
    core.prop(gt, "joint_damping")
    core.separator()
    core.prop(gt, "linear_drag")
    core.prop(gt, "angular_drag")
    core.separator()
    core.prop(gt, "gravity_scale")
    core.prop(gt, "wind_scale")

    _ch, cbody = draw_sub_panel(
        box,
        "xpbd_motion_cloth_hair",
        "Cloth & Hair Dynamics",
        "sub_cloth_hair",
        fallback_icon="MOD_CLOTH",
        default_closed=True,
    )
    if cbody is not None:
        ccol = cbody.column(align=True)
        _apply_split(ccol)
        ccol.label(text="Aerodynamics", icon="FORCE_WIND")
        ccol.prop(gt, "aero_drag", text="Air Cushion")
        ccol.prop(gt, "aero_lift", text="Flutter / Lift")
        ccol.prop(gt, "wind_phase_spread", text="Wind Spread")
        draw_divider(cbody, factor=0.5)
        fcol = cbody.column(align=True)
        _apply_split(fcol)
        fcol.label(text="Cloth & Folding", icon="MOD_CLOTH")
        fcol.prop(gt, "bend_stiffness", text="Vertical Bend", slider=True)
        fcol.prop(gt, "cloth_ring_bend_stiffness", text="Ring Pleat Bend", slider=True)
        fcol.prop(gt, "cloth_compress_softness", text="Fold Softness", slider=True)
        draw_divider(cbody, factor=0.5)
        hcol = cbody.column(align=True)
        _apply_split(hcol)
        hcol.label(text="Hair Clumping", icon="FORCE_HARMONIC")
        hcol.prop(gt, "hair_clump_cohesion", text="Strand Cohesion", slider=True)

    _th, tbody = draw_sub_panel(
        box,
        "xpbd_motion_tether",
        "Anti-Stretch Tether",
        "sub_tether",
        fallback_icon="LINKED",
        default_closed=True,
        header_prop=(gt, "enable_tether", "Anti-Stretch Tether"),
    )
    if tbody is not None:
        tcol = tbody.column(align=True)
        tcol.enabled = gt.enable_tether
        _apply_split(tcol)
        tcol.prop(gt, "tether_max_stretch", text="Max Stretch")
        tcol.prop(gt, "tether_compliance", text="Compliance")

    _mc, mbody = draw_sub_panel(
        box,
        "xpbd_motion_curves",
        "Mass & Stiffness Curves",
        "sub_curve",
        fallback_icon="FCURVE",
        default_closed=True,
    )
    if mbody is not None:
        _draw_visual_curve_editor(mbody, arm, gname, gt.mass_curve, "mass_curve", "Mass Profile")
        draw_divider(mbody, factor=0.5)
        _draw_visual_curve_editor(mbody, arm, gname, gt.pose_stiffness_curve, "pose_stiffness_curve", "Stiffness Profile")


def _draw_group_tab_limits(box, arm, sim_pg, gt, gname: str) -> None:
    jrow = box.row(align=True)
    jrow.scale_y = 1.05
    jrow.prop(gt, "joint_type", expand=True)

    if gt.joint_type == "SWING_TWIST":
        jcol = box.column(align=True)
        _apply_split(jcol)
        jcol.prop(gt, "enable_swing_limit", text="Swing Cone Limit")
        if gt.enable_swing_limit:
            jcol.prop(gt, "swing_limit_deg_x", text="Swing X (deg)")
            jcol.prop(gt, "swing_limit_deg_z", text="Swing Z (deg)")
        jcol.separator()
        jcol.prop(gt, "enable_twist_limit", text="Twist Limit")
        if gt.enable_twist_limit:
            jcol.prop(gt, "twist_min_deg", text="Twist Min (deg)")
            jcol.prop(gt, "twist_max_deg", text="Twist Max (deg)")

    n_links = _count_group_links(arm, sim_pg, gname)
    lk_box = box.box()
    draw_sub_card_header(
        lk_box,
        "Cloth Cross-Links",
        "sub_links",
        fallback_icon="MESH_CIRCLE",
        right_text=f"{n_links} in group",
    )
    lk_box.label(text="Seam Anchor:")
    arow = lk_box.row(align=True)
    arow.prop(gt, "neighbor_link_anchor_mode", expand=True)
    lrow = lk_box.row(align=True)
    lrow.operator("xpbdbone.link_group_angular", text="Link Ring", icon="MESH_CIRCLE")
    lrow.operator("xpbdbone.link_group_nearest", text="Link Nearest", icon="TRACKING")
    clr_sub = lrow.row(align=True)
    clr_sub.enabled = n_links > 0
    clr_sub.operator("xpbdbone.clear_group_links", text="Clear", icon="X")

    _wc, wbody = draw_sub_panel(
        box,
        "xpbd_joints_writeback",
        "Writeback & Body Mode",
        "sub_writeback",
        fallback_icon="TOOL_SETTINGS",
        default_closed=True,
    )
    if wbody is not None:
        wcol = wbody.column(align=True)
        _apply_split(wcol)
        wcol.prop(gt, "writeback_mode", text="Writeback")
        wcol.prop(gt, "root_mode", text="Root Anchor")
        wcol.prop(gt, "body_mode", text="Body Mode")


def _draw_group_tab_collision(box, sim_pg, gt) -> None:
    ccol = box.column(align=True)
    _apply_split(ccol)
    ccol.prop(gt, "enable_self_collision", text="Self Collision")

    draw_divider(box, factor=0.5)
    _draw_layer_bit_grid(box, sim_pg, gt, "layer_bit_", "My Layer(s):")
    _draw_layer_bit_grid(box, sim_pg, gt, "mask_bit_", "Collides With:", show_all_none=True)
    _draw_layer_names_panel(box, sim_pg, gt, "xpbd_gt_layer_names", show_mask=True, accent_key="sub_layers_cool", boxed=True)

    draw_divider(box, factor=0.5)
    fcol = box.column(align=True)
    _apply_split(fcol)
    fcol.prop(gt, "friction", text="Friction")
    fcol.prop(gt, "restitution", text="Bounce")


class XPBDBONE_PT_chains(Panel):
    bl_label = "Chain Groups & Shapes"
    bl_idname = "XPBDBONE_PT_chains"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "XPBD Physics"
    bl_parent_id = "XPBDBONE_PT_main"

    @classmethod
    def poll(cls, context):
        arm = context.active_object
        return arm is not None and arm.type == "ARMATURE"

    def draw_header(self, context):
        draw_panel_header_badge(self.layout, "chains", fallback_icon="STRIP_COLOR_05")

    def draw(self, context):
        layout = self.layout
        arm = context.active_object
        sim_pg = arm.xpbd_bone_physics
        ui_pg = getattr(context.scene, "xpbd_bone_physics_ui", None)
        chain_sel_active = bool(getattr(ui_pg, "is_chain_select_active", False))
        sess = SimulationManager.get_instance().get_session(arm)
        batch_idxs, checked_n, pose_n = collect_batch_chain_indices(
            context, arm, include_pose=True, fallback_active=False, sess=sess
        )

        draw_accent_bar(layout, sim_pg, "ui_accent_chains", scale_y=0.25)

        # Master Section: Chain Groups Overview & Creation
        hdr_top = layout.row(align=True)
        hdr_top.scale_y = 1.1
        hdr_top.operator("xpbdbone.smart_detect", text="Smart Detect", icon="VIEWZOOM")
        op_new = hdr_top.operator("xpbdbone.add_chains_from_selected", text="+ New Group", icon="ADD")
        op_new.target_mode = "NEW_GROUP"
        op_inw = hdr_top.operator(
            "xpbdbone.interactive_chain_select",
            text="Picking..." if chain_sel_active else "Interactive",
            depress=chain_sel_active,
            icon="EYEDROPPER",
        )
        op_inw.target_mode = "NEW_GROUP"

        if sim_pg.groups:
            row_gl = layout.row()
            row_gl.template_list(
                "XPBDBONE_UL_groups",
                "",
                sim_pg,
                "groups",
                sim_pg,
                "active_group_index",
                rows=4,
            )
            gcol = row_gl.column(align=True)
            gcol.operator("xpbdbone.rename_group", text="", icon="GREASEPENCIL")
            iso_icon = "HIDE_ON" if sim_pg.gizmo_isolate_group else "HIDE_OFF"
            gcol.prop(sim_pg, "gizmo_isolate_group", text="", icon=iso_icon, toggle=True)
            gcol.operator("xpbdbone.clear_group_filter", text="", icon="ZOOM_ALL")
            gcol.separator()
            gcol.operator("xpbdbone.delete_group", text="", icon="TRASH")
        else:
            onb = layout.box()
            onb.label(text="No chain groups yet.", icon="INFO")
            sub_o = onb.row()
            sub_o.enabled = False
            sub_o.label(text="Click Smart Detect, or select bone(s) in Pose Mode + New Group")
            return

        gname = sim_pg.active_group_name
        if not gname:
            hint_box = layout.box()
            hint_box.label(text="Select a group above to manage chains & settings", icon="INFO")
            return

        # Unified Active Group Workspace Card
        gt = sim_pg.group_tuner
        box = layout.box()
        draw_accent_bar(box, sim_pg, "ui_accent_chains", scale_y=0.22)

        hdr = box.row(align=True)
        g_pill = get_accent_icon_id("chains", kind="bar")
        if g_pill:
            hdr.label(text="", icon_value=g_pill)
        hdr.prop(gt, "enabled", text="")
        hdr.label(text=f"GROUP · {gname}", icon="GROUP_BONE")
        hdr.menu("XPBDBONE_MT_group_presets", text="Preset...", icon="PRESET")

        g_chain_count = 0
        g_bone_count = 0
        sh_tag = _SHAPE_BADGES.get(gt.shape_type, ("MESH_CAPSULE", gt.shape_type))[1]
        if 0 <= sim_pg.active_group_index < len(sim_pg.groups):
            gitem = sim_pg.groups[sim_pg.active_group_index]
            g_chain_count = gitem.chain_count
            g_bone_count = gitem.bone_count
        else:
            g_chain_count = sum(
                1 for ch in sim_pg.chains if ((ch.group_name or ch.chain_name or "Misc").strip() or "Misc") == gname
            )
        n_links = _count_group_links(arm, sim_pg, gname)
        link_txt = f" · {n_links} links" if n_links > 0 else ""
        srow = box.row(align=True)
        sub_info = srow.row()
        sub_info.enabled = False
        sub_info.label(text=f"{g_chain_count} chains · {g_bone_count} bones · {sh_tag}{link_txt}")

        draw_divider(box, factor=0.4)

        # Shared Group Properties (immediately accessible above member chains)
        tab_row = box.row(align=True)
        tab_row.scale_y = 1.1
        tab_row.prop(sim_pg, "group_tuner_tab", expand=True)

        tab = sim_pg.group_tuner_tab
        if tab == "SHAPE":
            _draw_group_tab_shape(box, arm, sim_pg, gt, gname)
        elif tab == "PHYSICS":
            _draw_group_tab_physics(box, arm, gt, gname)
        elif tab == "LIMITS":
            _draw_group_tab_limits(box, arm, sim_pg, gt, gname)
        else:
            _draw_group_tab_collision(box, sim_pg, gt)

        # Member Chains Inside This Group (Sibling Level-1 Card, Closed by Default)
        _mc, mbody = draw_sub_panel(
            layout,
            "xpbd_group_members",
            f"Chains in '{gname}' ({g_chain_count})",
            "chains_members",
            fallback_icon="BONE_DATA",
            default_closed=True,
            boxed=True,
            sim_pg=sim_pg,
            accent_prop="ui_accent_chains_members",
        )
        if mbody is not None:
            if arm.mode == "EDIT" and getattr(arm.data, "edit_bones", None):
                sel_count = len([eb for eb in arm.data.edit_bones if getattr(eb, "select", False)])
                active_bname = arm.data.bones.active.name if arm.data.bones.active else ""
            else:
                sel_count = len([pb for pb in arm.pose.bones if getattr(pb, "select", False)])
                active_pb = getattr(context, "active_pose_bone", None)
                active_bname = active_pb.name if (active_pb is not None and active_pb.id_data == arm) else (
                    arm.data.bones.active.name if arm.data.bones.active else ""
                )

            if sel_count > 0 or active_bname:
                sel_txt = f" ({sel_count} sel)" if sel_count > 1 else ""
                mbody.label(text=f"3D Bone: {active_bname}{sel_txt}", icon="BONE_DATA")
            else:
                b_hint = mbody.row()
                b_hint.enabled = False
                b_hint.label(text="Select bone(s) in Pose Mode to add or assign")

            arow = mbody.row(align=True)
            arow.scale_y = 1.1
            arow.operator("xpbdbone.assign_selected_to_group", text="+ Add / Assign Selected", icon="ADD")
            arow.operator("xpbdbone.select_group_bones", text="Select in 3D", icon="SELECT_SET")

            irow = mbody.row(align=True)
            irow.scale_y = 1.15
            op_ig = irow.operator(
                "xpbdbone.interactive_chain_select",
                text="Picking Chain in 3D..." if chain_sel_active else f"Interactive Select -> '{gname}'",
                depress=chain_sel_active,
                icon="EYEDROPPER",
            )
            op_ig.target_mode = "ACTIVE_GROUP"
            irow.operator("xpbdbone.pattern_sync_group", text="Pattern Sync", icon="MOD_ARRAY")

            if sim_pg.chains:
                sel_row = mbody.row(align=True)
                op_all = sel_row.operator("xpbdbone.select_chains_batch", text="All")
                op_all.action = "ALL"
                op_clr = sel_row.operator("xpbdbone.select_chains_batch", text="Clear")
                op_clr.action = "NONE"
                op_inv = sel_row.operator("xpbdbone.select_chains_batch", text="Invert")
                op_inv.action = "INVERT"
                op_f3d = sel_row.operator("xpbdbone.select_chains_batch", text="From 3D", icon="EYEDROPPER")
                op_f3d.action = "FROM_POSE"
                op_t3d = sel_row.operator("xpbdbone.select_chains_batch", text="To 3D", icon="BONE_DATA")
                op_t3d.action = "TO_POSE"
                sel_row.prop(sim_pg, "filter_chains_by_group", text="", icon="FILTER", toggle=True)

                row_c = mbody.row()
                row_c.template_list(
                    "XPBDBONE_UL_chains",
                    "",
                    sim_pg,
                    "chains",
                    sim_pg,
                    "active_chain_index",
                    rows=4,
                )
                col_c = row_c.column(align=True)
                col_c.operator("xpbdbone.assign_selected_to_group", text="", icon="ADD")
                col_c.operator("xpbdbone.remove_selected_chains", text="", icon="REMOVE")
                col_c.separator()
                op_sp = col_c.operator("xpbdbone.move_selected_chains_to_group", text="", icon="NEWFOLDER")
                op_sp.mode = "NEW"
                op_mv = col_c.operator("xpbdbone.move_selected_chains_to_group", text="", icon="GROUP_BONE")
                op_mv.mode = "EXISTING"

                total_n = len(batch_idxs)
                if checked_n > 0 or pose_n > 0:
                    mbody.label(text=f"Selected: {total_n} chain(s) (Magenta in 3D)", icon="SELECT_SET")
                brow = mbody.row(align=True)
                brow.scale_y = 1.1
                disp_n = total_n if total_n > 0 else (1 if 0 <= sim_pg.active_chain_index < len(sim_pg.chains) else 0)
                op_bs = brow.operator("xpbdbone.move_selected_chains_to_group", text=f"Split {disp_n} -> New Group", icon="NEWFOLDER")
                op_bs.mode = "NEW"
                op_bm = brow.operator("xpbdbone.move_selected_chains_to_group", text=f"Move {disp_n} -> Group", icon="GROUP_BONE")
                op_bm.mode = "EXISTING"

                active_ch = sim_pg.chains[sim_pg.active_chain_index] if 0 <= sim_pg.active_chain_index < len(sim_pg.chains) else None
                _dc, dbody = draw_sub_panel(
                    mbody,
                    "xpbd_chain_details",
                    f"Chain Details: {active_ch.chain_name}" if active_ch is not None else "Chain Details & Overrides",
                    "sub_chain_details",
                    fallback_icon="TOOL_SETTINGS",
                    default_closed=True,
                    boxed=True,
                )
                if dbody is not None and active_ch is not None:
                    dbody.prop(sim_pg, "show_individual_chains", text="Highlight Active Chain in 3D", toggle=True)
                    drow = dbody.row(align=True)
                    op_id = drow.operator(
                        "xpbdbone.interactive_chain_select",
                        text="Selecting Range in 3D..." if chain_sel_active else "Interactive Select",
                        depress=chain_sel_active,
                        icon="EYEDROPPER",
                    )
                    op_id.target_mode = "UPDATE_ACTIVE_CHAIN"
                    icol = dbody.column(align=True)
                    _apply_split(icol)
                    icol.prop(active_ch, "chain_name")
                    icol.prop_search(active_ch, "root_bone", arm.data, "bones")
                    icol.prop_search(active_ch, "end_bone", arm.data, "bones")
                    icol.prop(active_ch, "bone_axis")
                    icol.prop(active_ch, "extend_end_bone")
                    icol.prop(active_ch, "end_bone_length")

                    draw_divider(dbody, factor=0.5)
                    dbody.label(text="Per-Bone Overrides:", icon="BONE_DATA")
                    rov = dbody.row()
                    rov.template_list(
                        "XPBDBONE_UL_overrides", "", active_ch, "overrides", active_ch, "active_override_index", rows=2
                    )
                    cov = rov.column(align=True)
                    cov.operator("xpbdbone.add_bone_override", text="", icon="ADD")
                    cov.operator("xpbdbone.remove_bone_override", text="", icon="REMOVE")
                    if 0 <= active_ch.active_override_index < len(active_ch.overrides):
                        ov = active_ch.overrides[active_ch.active_override_index]
                        ovcol = dbody.column(align=True)
                        _apply_split(ovcol)
                        ovcol.prop_search(ov, "bone_name", arm.data, "bones")
                        ovcol.prop(ov, "body_mode")
                        ovcol.prop(ov, "override_mass")
                        if ov.override_mass:
                            ovcol.prop(ov, "mass")
                        ovcol.prop(ov, "override_drive")
                        if ov.override_drive:
                            ovcol.prop(ov, "pose_stiffness", slider=True)
                        ovcol.prop(ov, "override_shape")
                        if ov.override_shape:
                            ovcol.prop(ov, "shape_type")
                            ovcol.prop(ov, "radius")
                            if ov.shape_type in ("BOX", "ROUNDED_BOX"):
                                ovcol.prop(ov, "box_size")
                                ovcol.prop(ov, "corner_radius")
                        ovcol.prop(ov, "override_collision")
                        if ov.override_collision:
                            _draw_layer_bit_grid(dbody, sim_pg, ov, "layer_bit_", "Override Layer(s):")
                            _draw_layer_bit_grid(dbody, sim_pg, ov, "mask_bit_", "Override Mask:")


class XPBDBONE_UL_cloth_meshes(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            row.prop(item, "enabled", text="")
            m_obj = getattr(item, "mesh_object", None)
            row.label(text=m_obj.name if m_obj is not None else "(Unassigned Mesh)", icon="MOD_CLOTH")
            sub = row.row(align=True)
            sub.alignment = "RIGHT"
            sub.enabled = False
            mode_tag = item.proxy_mode.replace("_", " ").title()
            v_tag = f"{item.sim_vert_count}p" if item.sim_vert_count > 0 else mode_tag
            sub.label(text=v_tag)
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            m_obj = getattr(item, "mesh_object", None)
            layout.label(text=m_obj.name if m_obj is not None else "Cloth")


class XPBDBONE_PT_cloth(Panel):
    bl_label = "Cloth Meshes (Advanced)"
    bl_idname = "XPBDBONE_PT_cloth"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "XPBD Physics"
    bl_parent_id = "XPBDBONE_PT_main"

    @classmethod
    def poll(cls, context):
        if not is_experimental_cloth_enabled(context):
            return False
        owner, sim_pg, _is_standalone = _resolve_ui_sim_object(context)
        return owner is not None and sim_pg is not None and sim_pg.is_setup

    def draw_header(self, context):
        draw_panel_header_badge(self.layout, "cloth", fallback_icon="STRIP_COLOR_04")

    def draw(self, context):
        layout = self.layout
        owner, sim_pg, is_standalone = _resolve_ui_sim_object(context)
        if owner is None:
            return

        draw_accent_bar(layout, sim_pg, "ui_accent_cloth", scale_y=0.22)

        if not is_standalone:
            row_l = layout.row()
            row_l.template_list(
                "XPBDBONE_UL_cloth_meshes",
                "",
                sim_pg,
                "cloth_meshes",
                sim_pg,
                "active_cloth_index",
                rows=3,
            )
            col_ops = row_l.column(align=True)
            op_add = col_ops.operator("xpbdbone.add_cloth_mesh", text="", icon="ADD")
            op_add.armature_name = owner.name
            col_ops.operator("xpbdbone.rebuild_cloth_proxy", text="", icon="MOD_BUILD")
            op_rm = col_ops.operator("xpbdbone.remove_cloth_mesh", text="", icon="REMOVE")
            op_rm.index = sim_pg.active_cloth_index

        idx = 0 if is_standalone else sim_pg.active_cloth_index
        if not (0 <= idx < len(sim_pg.cloth_meshes)):
            info_box = layout.box()
            info_box.label(text="No Cloth Mesh attached yet.", icon="MOD_CLOTH")
            op_a = info_box.operator("xpbdbone.add_cloth_mesh", text="+ Add Skirt / Cape / Cloth Mesh", icon="ADD")
            op_a.armature_name = owner.name
            return

        c_cfg = sim_pg.cloth_meshes[idx]
        m_obj = getattr(c_cfg, "mesh_object", None)

        box = layout.box()
        if not is_standalone:
            r_obj = box.row(align=True)
            r_obj.prop(c_cfg, "enabled", text="")
            r_obj.prop(c_cfg, "mesh_object", text="")
            r_obj.operator("xpbdbone.rebuild_cloth_proxy", text="", icon="MOD_BUILD")

        if c_cfg.detected_summary:
            drow = box.row()
            drow.enabled = False
            drow.label(text=c_cfg.detected_summary, icon="INFO")

        prow = box.row(align=True)
        prow.prop(c_cfg, "preset", text="")
        op_pre = prow.operator("xpbdbone.apply_cloth_preset", text="Apply")
        op_pre.preset_id = c_cfg.preset

        trow = box.row(align=True)
        trow.scale_y = 1.08
        trow.prop(sim_pg, "cloth_ui_tab", expand=True)

        tab = sim_pg.cloth_ui_tab
        col = box.column(align=True)
        _apply_split(col)

        if tab == "CLOTH":
            col.prop(c_cfg, "stretch_stiffness", slider=True)
            col.prop(c_cfg, "bend_stiffness", slider=True)
            col.prop(c_cfg, "pleat_retention", slider=True)
            col.prop(c_cfg, "shape_retention", slider=True)
            col.separator()
            col.prop(c_cfg, "backstop_distance")
            col.prop(c_cfg, "backstop_inward_ratio", slider=True)
            col.prop(c_cfg, "tether_max_stretch")
            col.separator()
            col.prop(c_cfg, "damping")
            col.prop(c_cfg, "aero_drag")
            col.prop(c_cfg, "aero_lift")
            col.prop(c_cfg, "gravity_scale")
            col.prop(c_cfg, "wind_scale")
            col.prop(c_cfg, "solver_iterations")
            col.prop(c_cfg, "cloth_substeps")
        elif tab == "PROXY":
            col.prop(c_cfg, "proxy_mode")
            if c_cfg.proxy_mode in ("AUTO", "UNIFORM_GRID", "CREASE_AWARE_MESH", "SURFACE_PROXY"):
                col.prop(c_cfg, "target_sim_verts")
            if c_cfg.proxy_mode in ("AUTO", "UNIFORM_GRID"):
                col.prop(c_cfg, "uniform_spacing")
                col.prop(c_cfg, "crease_angle_deg")
                col.prop(c_cfg, "crease_detect_scale")
                col.prop(c_cfg, "crease_min_chain_edges")
            elif c_cfg.proxy_mode == "CREASE_AWARE_MESH":
                col.prop(c_cfg, "crease_angle_deg")
                col.prop(c_cfg, "subdivide_long_edges")
                if c_cfg.subdivide_long_edges:
                    col.prop(c_cfg, "max_sim_edge_length")
            if c_cfg.proxy_mode == "PLEATED_ENVELOPE":
                col.prop(c_cfg, "envelope_rings_u")
                col.prop(c_cfg, "envelope_rings_v")
            col.prop(c_cfg, "weld_distance")
            prow_ops = box.row(align=True)
            prow_ops.operator("xpbdbone.rebuild_cloth_proxy", text="Rebuild Proxy", icon="MOD_BUILD")
            prow_ops.operator("xpbdbone.inspect_cloth_proxy", text="Inspect Proxy", icon="MESH_GRID")

            dbox = box.box()
            dbox.label(text="Debug Points & Crease Display:", icon="VERTEXSEL")
            drow = dbox.row(align=True)
            drow.prop(sim_pg, "gizmo_show_cloth_points", text="Points", toggle=True)
            drow.prop(sim_pg, "gizmo_show_cloth_creases", text="Creases", toggle=True)
            drow.prop(sim_pg, "gizmo_show_cloth_proxy", text="Wire", toggle=True)
            if sim_pg.gizmo_show_cloth_points:
                ps = dbox.column(align=True)
                _apply_split(ps)
                ps.prop(sim_pg, "gizmo_cloth_point_size", text="Point Size")
            sinfo = dbox.row()
            sinfo.enabled = False
            sp_txt = f" · {c_cfg.actual_spacing_mm:.1f}mm" if getattr(c_cfg, "actual_spacing_mm", 0.0) > 0.1 else ""
            sinfo.label(
                text=f"{c_cfg.sim_vert_count} pts{sp_txt} · {c_cfg.crease_edge_count} creases · {c_cfg.panel_edge_count} panels"
            )
        elif tab == "PIN_RIG":
            if not is_standalone:
                col.prop(c_cfg, "coupling_mode")
                col.prop_search(c_cfg, "anchor_bone", owner.data, "bones", text="Anchor Bone")
                col.prop(c_cfg, "mute_overlapping_skirt_bones")
                col.separator()
            if m_obj is not None:
                col.prop_search(c_cfg, "pin_vertex_group", m_obj, "vertex_groups", text="Pin Group")
            else:
                col.prop(c_cfg, "pin_vertex_group")
            col.prop(c_cfg, "auto_pin_top_ratio", slider=True)
            if m_obj is not None:
                col.prop_search(c_cfg, "cloth_mask_group", m_obj, "vertex_groups", text="Blend Mask")
            brow = box.row(align=True)
            brow.operator("xpbdbone.auto_pin_cloth", text="Auto-Pin Waist/Top", icon="PINNED")
            brow.operator("xpbdbone.paint_cloth_pin", text="Paint Pin Weights", icon="WPAINT_HLT")
        else:
            col.prop(c_cfg, "collision_thickness")
            col.prop(c_cfg, "friction", slider=True)
            col.prop(c_cfg, "enable_self_collision")
            if c_cfg.enable_self_collision:
                col.prop(c_cfg, "self_collision_radius")
            _draw_layer_bit_grid(box, sim_pg, c_cfg, "mask_bit_", "Collide With Layers:")
            box.separator()
            bcol = box.column(align=True)
            _apply_split(bcol)
            bcol.prop(c_cfg, "bake_mode")
            if c_cfg.bake_mode == "MDD":
                bcol.prop(c_cfg, "cache_filepath")
            brow = box.row(align=True)
            brow.operator("xpbdbone.bake_cloth_cache", text="Bake This Cloth", icon="KEYTYPE_KEYFRAME_VEC")
            brow.operator("xpbdbone.clear_cloth_cache", text="Clear Bake", icon="TRASH")


class XPBDBONE_PT_colliders(Panel):
    bl_label = "Body & Scene Colliders"
    bl_idname = "XPBDBONE_PT_colliders"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "XPBD Physics"
    bl_parent_id = "XPBDBONE_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        owner, _pg, _is_st = _resolve_ui_sim_object(context)
        return owner is not None

    def draw_header(self, context):
        draw_panel_header_badge(self.layout, "colliders", fallback_icon="STRIP_COLOR_02")

    def draw(self, context):
        layout = self.layout
        arm, sim_pg, is_standalone = _resolve_ui_sim_object(context)
        if arm is None:
            return
        ui_pg = getattr(context.scene, "xpbd_bone_physics_ui", None)
        pick_active = bool(getattr(ui_pg, "is_pick_collider_active", False))

        draw_accent_bar(layout, sim_pg, "ui_accent_colliders", scale_y=0.25)

        # Quick Creation Bar
        qbox = layout.box()
        row1 = qbox.row(align=True)
        if not is_standalone:
            row1.operator("xpbdbone.auto_humanoid_colliders", text="Auto Humanoid", icon="OUTLINER_OB_ARMATURE")
        else:
            row1.operator("xpbdbone.add_cloth_test_collider", text="+ Test Capsule", icon="MESH_CAPSULE")
        row1.operator("xpbdbone.add_floor_collider", text="+ Floor", icon="MESH_GRID")
        if not is_standalone:
            row1.operator("xpbdbone.pick_collider_3d", text="Picking..." if pick_active else "Pick 3D", depress=pick_active, icon="EYEDROPPER")

        row2 = qbox.row(align=True)
        row2.prop(sim_pg, "new_collider_shape", text="")
        row2.operator("xpbdbone.add_collider", text="+ Collider" if is_standalone else "+ Bone Col", icon="ADD")
        if not is_standalone:
            row2.operator("xpbdbone.add_object_collider", text="+ Object", icon="OBJECT_ORIGIN")

        row_list = layout.row()
        row_list.template_list(
            "XPBDBONE_UL_colliders",
            "",
            sim_pg,
            "colliders",
            sim_pg,
            "active_collider_index",
            rows=5,
        )
        col_ops = row_list.column(align=True)
        col_ops.operator("xpbdbone.duplicate_collider", text="", icon="DUPLICATE")
        col_ops.operator("xpbdbone.mirror_collider_lr", text="", icon="MOD_MIRROR")
        col_ops.operator("xpbdbone.fit_collider_to_bone", text="", icon="MOD_LENGTH")
        col_ops.separator()
        col_ops.operator("xpbdbone.remove_collider", text="", icon="REMOVE")

        if 0 <= sim_pg.active_collider_index < len(sim_pg.colliders):
            col = sim_pg.colliders[sim_pg.active_collider_index]
            box = layout.box()
            draw_accent_bar(box, sim_pg, "ui_accent_colliders", scale_y=0.22)

            r_top = box.row(align=True)
            c_pill = get_accent_icon_id("colliders", kind="bar")
            if c_pill:
                r_top.label(text="", icon_value=c_pill)
            r_top.prop(col, "enabled", text="")
            r_top.label(text="COLLIDER")
            r_top.prop(col, "name", text="")

            # Dedicated Full-Width 3D Handle Bar Card
            hbox = box.box()
            draw_sub_card_header(hbox, "3D Viewport Handles", "sub_col_handles", fallback_icon="GIZMO")
            erow = hbox.row(align=True)
            erow.scale_y = 1.08
            erow.prop(sim_pg, "collider_edit_mode", expand=True)
            hint = _EDIT_MODE_HINTS.get(sim_pg.collider_edit_mode)
            if hint:
                hrow = hbox.row()
                hrow.enabled = False
                hrow.label(text=hint, icon="INFO")

            # Shape & Size Card
            sh_icon = _SHAPE_BADGES.get(col.shape_type, ("MESH_CAPSULE", ""))[0]
            shbox = box.box()
            draw_sub_card_header(shbox, "Shape & Dimensions", "sub_col_shape", fallback_icon=sh_icon)
            srow = shbox.row(align=True)
            srow.prop(col, "shape_type", expand=True)

            sc = shbox.column(align=True)
            _apply_split(sc)
            if col.shape_type == "SPHERE":
                sc.prop(col, "radius", text="Radius")
            elif col.shape_type == "CAPSULE":
                sc.prop(col, "radius", text="Radius")
                sc.prop(col, "height", text="Total Height")
            elif col.shape_type in ("BOX", "ROUNDED_BOX"):
                sc.prop(col, "box_size", index=0, text="Width (X)")
                sc.prop(col, "box_size", index=1, text="Height (Y)")
                sc.prop(col, "box_size", index=2, text="Depth (Z)")
                if col.shape_type == "ROUNDED_BOX":
                    sc.prop(col, "corner_radius", text="Corner Bevel")
            else:
                shbox.label(text="Infinite plane along local +Y normal", icon="INFO")

            if col.shape_type != "PLANE":
                qsc = shbox.row(align=True)
                op_dn = qsc.operator("xpbdbone.scale_collider_step", text="-10%")
                op_dn.factor = 0.9
                op_up = qsc.operator("xpbdbone.scale_collider_step", text="+10%")
                op_up.factor = 1.1
                if col.attach_mode == "BONE":
                    qsc.operator("xpbdbone.fit_collider_to_bone", text="Fit Bone", icon="MOD_LENGTH")

            # Collapsible Attachment & Offset
            _ac, abody = draw_sub_panel(
                box,
                "xpbd_col_attach",
                "Attachment & Offset",
                "sub_col_attach",
                fallback_icon="BONE_DATA",
                default_closed=False,
                boxed=True,
            )
            if abody is not None:
                if not is_standalone:
                    arow = abody.row(align=True)
                    arow.prop(col, "attach_mode", expand=True)
                    if col.attach_mode == "BONE":
                        brow = abody.row(align=True)
                        brow.prop_search(col, "bone_name", arm.data, "bones", text="")
                        op_eye = brow.operator("xpbdbone.assign_active_bone_to_collider", text="", icon="EYEDROPPER")
                        op_eye.auto_fit = True
                    elif col.attach_mode == "OBJECT":
                        obj_col = abody.column(align=True)
                        _apply_split(obj_col)
                        obj_col.prop(col, "target_object", text="Object")
                else:
                    if col.attach_mode == "OBJECT":
                        obj_col = abody.column(align=True)
                        _apply_split(obj_col)
                        obj_col.prop(col, "target_object", text="Object")

                tcol = abody.column(align=True)
                _apply_split(tcol)
                tcol.prop(col, "offset_location", text="Offset Loc")
                tcol.prop(col, "offset_rotation_euler", text="Offset Rot")
                abody.operator("xpbdbone.reset_collider_offset", text="Reset Offset", icon="LOOP_BACK")

            # Collapsible Layer & Surface Properties
            _sc, sbody = draw_sub_panel(
                box,
                "xpbd_col_surface",
                "Layer & Surface",
                "sub_col_surface",
                fallback_icon="SHADING_WIRE",
                default_closed=True,
                boxed=True,
            )
            if sbody is not None:
                _draw_layer_bit_grid(sbody, sim_pg, col, "layer_bit_", "Layer(s):")
                draw_divider(sbody, factor=0.45)
                _draw_layer_names_panel(
                    sbody,
                    sim_pg,
                    col,
                    "xpbd_col_layer_names",
                    show_mask=False,
                    accent_key="sub_layers_warm",
                    boxed=False,
                )
                draw_divider(sbody, factor=0.45)
                mcol = sbody.column(align=True)
                _apply_split(mcol)
                mcol.prop(col, "friction", text="Friction")
                mcol.prop(col, "restitution", text="Bounce")
                mcol.prop(col, "inverted", text="Inverted (Keep Inside)")


class XPBDBONE_PT_solver(Panel):
    bl_label = "Solver, Forces & Fast-Motion Lock"
    bl_idname = "XPBDBONE_PT_solver"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "XPBD Physics"
    bl_parent_id = "XPBDBONE_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        owner, _pg, _is_st = _resolve_ui_sim_object(context)
        return owner is not None

    def draw_header(self, context):
        draw_panel_header_badge(self.layout, "solver", fallback_icon="STRIP_COLOR_06")

    def draw(self, context):
        layout = self.layout
        arm, sim_pg, is_standalone = _resolve_ui_sim_object(context)
        if arm is None:
            return

        draw_accent_bar(layout, sim_pg, "ui_accent_solver", scale_y=0.22)

        _sc, sbody = draw_sub_panel(
            layout,
            "xpbd_solver_quality",
            "Solver Quality & SIMD",
            "sub_solver_quality",
            fallback_icon="MOD_PHYSICS",
            default_closed=False,
            boxed=True,
        )
        if sbody is not None:
            scol = sbody.column(align=True)
            _apply_split(scol)
            if not is_standalone:
                scol.prop(sim_pg, "simd_backend", text="SIMD Backend")
            scol.prop(sim_pg, "substeps", text="Substeps")
            if not is_standalone:
                scol.prop(sim_pg, "solver_iterations", text="Iterations")
            scol.separator()
            if not is_standalone:
                scol.prop(sim_pg, "step_mode", text="Step Mode")
                if sim_pg.step_mode == "FIXED_ACCUMULATOR":
                    scol.prop(sim_pg, "fixed_fps", text="Fixed FPS")
            scol.prop(sim_pg, "max_delta", text="Max Delta (s)")
            if not is_standalone:
                scol.separator()
                scol.prop(sim_pg, "enable_self_collision", text="Self Collision")
                scol.prop(sim_pg, "contact_compliance", text="Contact Softness")
                scol.prop(sim_pg, "async_live_preview", text="Async Live Preview")
            sbody.operator("xpbdbone.rebuild_sim", icon="MOD_BUILD")

        if is_experimental_cloth_enabled(context):
            _gc, gbody = draw_sub_panel(
                layout,
                "xpbd_solver_global_world",
                "Global Multi-Domain Solver",
                "sub_solver_global",
                fallback_icon="WORLD",
                default_closed=True,
                boxed=True,
            )
            if gbody is not None:
                gcol = gbody.column(align=True)
                _apply_split(gcol)
                gcol.prop(sim_pg, "global_lockstep_substeps", text="Lockstep Slices")
                if not is_standalone:
                    gcol.prop(sim_pg, "couple_bone_to_cloth", text="Dynamic Bones -> Cloth")
                    gcol.prop(sim_pg, "couple_cloth_to_bone", text="2-Way Cloth -> Bones")
                    if sim_pg.couple_cloth_to_bone:
                        gcol.prop(sim_pg, "cloth_to_bone_strength", text="Feedback Strength", slider=True)
                try:
                    from ..core.global_solver import GlobalXPBDCoordinator

                    mw = GlobalXPBDCoordinator.get_instance().get_world(arm)
                    if mw is not None and mw.available:
                        st = mw.last_stats_dict
                        n_rig = int(st.get("rigid_domain_count", (1 if mw.primary_rigid_domain_id >= 0 else 0) + len(mw.external_rigids)))
                        n_cl = int(st.get("cloth_domain_count", len(mw.cloth_domains) + len(mw.external_cloths)))
                        n_ext = len(mw.external_rigids) + len(mw.external_cloths)
                        info_row = gbody.row()
                        info_row.enabled = False
                        info_row.label(text=f"Domains: {n_rig} Rigid · {n_cl} Cloth ({n_ext} Derived)", icon="LINKED")
                except Exception:
                    pass

        _fc, fbody = draw_sub_panel(
            layout,
            "xpbd_solver_forces",
            "Gravity, Wind & Speed Limits",
            "sub_solver_forces",
            fallback_icon="FORCE_FORCE",
            default_closed=True,
            boxed=True,
        )
        if fbody is not None:
            fcol = fbody.column(align=True)
            _apply_split(fcol)
            fcol.prop(sim_pg, "gravity")
            fcol.separator()
            fcol.prop(sim_pg, "wind_direction", text="Wind Dir")
            fcol.prop(sim_pg, "wind_strength", text="Wind Strength")
            fcol.prop(sim_pg, "wind_turbulence", text="Turbulence")
            fcol.prop(sim_pg, "wind_frequency", text="Frequency")
            fcol.separator()
            fcol.prop(sim_pg, "global_inertia_scale", text="Inertia Scale")
            fcol.prop(sim_pg, "max_linear_velocity", text="Max Lin Vel")
            if not is_standalone:
                fcol.prop(sim_pg, "max_angular_velocity", text="Max Ang Vel")

        if not is_standalone:
            _lc, lbody = draw_sub_panel(
                layout,
                "xpbd_solver_fastlock",
                "Fast-Motion Lock & Teleport",
                "sub_solver_fastlock",
                fallback_icon="LOCKED",
                default_closed=True,
                header_prop=(sim_pg, "enable_fast_motion_lock", "Fast-Motion Lock & Teleport"),
                boxed=True,
            )
            if lbody is not None:
                lcol = lbody.column(align=True)
                _apply_split(lcol)
                if sim_pg.enable_fast_motion_lock:
                    lcol.prop(sim_pg, "fast_motion_lock_mode", text="Lock Mode")
                    lcol.prop(sim_pg, "fast_motion_linear_speed", text="Linear Speed")
                    lcol.prop(sim_pg, "fast_motion_angular_speed_deg", text="Angular Spin")
                    lcol.prop(sim_pg, "fast_motion_lock_hold_time", text="Hold Time")
                    lcol.prop(sim_pg, "fast_motion_recovery_time", text="Recovery Time")
                    lcol.separator()
                lcol.prop(sim_pg, "teleport_distance_threshold", text="Teleport Dist")
                lcol.prop(sim_pg, "teleport_angle_threshold_deg", text="Teleport Angle")


class XPBDBONE_PT_bake(Panel):
    bl_label = "Keyframe Bake"
    bl_idname = "XPBDBONE_PT_bake"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "XPBD Physics"
    bl_parent_id = "XPBDBONE_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        owner, sim_pg, _is_st = _resolve_ui_sim_object(context)
        return owner is not None and sim_pg is not None and sim_pg.is_setup

    def draw_header(self, context):
        draw_panel_header_badge(self.layout, "bake", fallback_icon="STRIP_COLOR_03")

    def draw(self, context):
        owner, sim_pg, is_standalone = _resolve_ui_sim_object(context)
        if owner is not None:
            draw_accent_bar(self.layout, sim_pg, "ui_accent_bake", scale_y=0.22)
            draw_bake_controls(self.layout, sim_pg, is_standalone=is_standalone)


def _resolve_header_sim_object(context):
    active = getattr(context, "active_object", None)
    if active is not None and active.type == "MESH" and hasattr(active, "xpbd_bone_physics"):
        if active.xpbd_bone_physics.is_standalone_cloth:
            return (active, True)
    arm = find_linked_armature(active)
    if arm is not None:
        return (arm, False)
    return (None, False)


class XPBDBONE_PT_header_gizmo_popover(Panel):
    """XPBD Gizmo display, visibility, depth, and Profiler HUD options in the 3D Viewport header."""

    bl_idname = "XPBDBONE_PT_header_gizmo_popover"
    bl_label = "XPBD Gizmos"
    bl_space_type = "VIEW_3D"
    bl_region_type = "HEADER"
    bl_ui_units_x = 14

    @classmethod
    def poll(cls, context):
        obj, _is_st = _resolve_header_sim_object(context)
        return obj is not None and hasattr(obj, "xpbd_bone_physics") and obj.xpbd_bone_physics.is_setup

    def draw(self, context):
        layout = self.layout
        arm, is_standalone = _resolve_header_sim_object(context)
        if arm is None:
            return
        sim_pg = arm.xpbd_bone_physics

        top = layout.row(align=True)
        top.prop(sim_pg, "gizmo_enabled", text="Show Gizmos")
        hud_sub = top.row(align=True)
        hud_sub.alignment = "RIGHT"
        hud_sub.prop(sim_pg, "gizmo_show_profiler", text="Profiler HUD", icon="TIME", toggle=True)

        sub = layout.column(align=False)
        sub.active = sim_pg.gizmo_enabled

        # Display style & depth
        dbox = sub.box()
        dcol = dbox.column(align=True)
        dcol.label(text="Display")
        srow = dcol.row(align=True)
        srow.prop(sim_pg, "gizmo_display_style", expand=True)
        if sim_pg.gizmo_display_style != "WIRE":
            sc = dcol.column(align=True)
            _apply_split(sc)
            sc.prop(sim_pg, "gizmo_solid_opacity", text="Face Opacity", slider=True)
        dcol.separator()
        drow = dcol.row(align=True)
        drow.prop(sim_pg, "gizmo_depth_mode", expand=True)
        if sim_pg.gizmo_depth_mode == "XRAY":
            xcol = dcol.column(align=True)
            _apply_split(xcol)
            xcol.prop(sim_pg, "gizmo_xray_opacity", text="X-Ray Alpha", slider=True)

        # Element visibility
        vcol = sub.column(align=True)
        vcol.label(text="Visibility")
        if not is_standalone:
            r_prim = vcol.row(align=True)
            r_prim.prop(sim_pg, "gizmo_show_bodies", text="Bodies", toggle=True)
            r_prim.prop(sim_pg, "gizmo_show_colliders", text="Colliders", toggle=True)

            r_diag = vcol.row(align=True)
            r_diag.prop(sim_pg, "gizmo_show_neighbor_links", text="Links", toggle=True)
            r_diag.prop(sim_pg, "gizmo_show_joint_cones", text="Cones", toggle=True)
            r_diag.prop(sim_pg, "gizmo_show_contacts", text="Contacts", toggle=True)
        else:
            vcol.prop(sim_pg, "gizmo_show_colliders", text="Colliders", toggle=True)

        show_cloth_vis = is_experimental_cloth_enabled(context) and (is_standalone or len(sim_pg.cloth_meshes) > 0)
        if show_cloth_vis:
            vcol.separator()
            vcol.label(text="Cloth (Experimental)")
            r_cl = vcol.row(align=True)
            r_cl.prop(sim_pg, "gizmo_show_cloth_proxy", text="Wire", toggle=True)
            r_cl.prop(sim_pg, "gizmo_show_cloth_points", text="Points", toggle=True)
            r_cl.prop(sim_pg, "gizmo_show_cloth_creases", text="Creases", toggle=True)
            if sim_pg.gizmo_show_cloth_points:
                pcol = vcol.column(align=True)
                _apply_split(pcol)
                pcol.prop(sim_pg, "gizmo_cloth_point_size", text="Point Size")

        # Color & editing aids
        if not is_standalone:
            acol = sub.column(align=True)
            acol.label(text="Color & Editing Aids")
            r_c1 = acol.row(align=True)
            r_c1.prop(sim_pg, "gizmo_color_by_group", text="Group Color", toggle=True)
            r_c1.prop(sim_pg, "gizmo_isolate_group", text="Isolate", toggle=True)
            r_c1.prop(sim_pg, "gizmo_focus_selected", text="Focus", toggle=True)
            r_c2 = acol.row(align=True)
            r_c2.prop(sim_pg, "gizmo_show_local_axes", text="Local Axes", toggle=True)
            r_c2.prop(sim_pg, "sync_selection_from_viewport", text="Sync 3D Sel", toggle=True, icon="RESTRICT_SELECT_OFF")

        # Quick edit footer
        if not is_standalone and context.active_object == arm and sim_pg.active_group_name:
            sub.separator()
            sub.prop(
                sim_pg,
                "shape_edit_3d",
                text=f"Edit '{sim_pg.active_group_name}' Shape in 3D",
                toggle=True,
                icon="GIZMO",
            )


class XPBDBONE_PT_header_popover(Panel):
    """Quick XPBD Physics simulation, wind, and brush controls in the 3D Viewport header."""

    bl_idname = "XPBDBONE_PT_header_popover"
    bl_label = "XPBD Quick Controls"
    bl_space_type = "VIEW_3D"
    bl_region_type = "HEADER"
    bl_ui_units_x = 12

    @classmethod
    def poll(cls, context):
        obj, _is_st = _resolve_header_sim_object(context)
        return obj is not None and hasattr(obj, "xpbd_bone_physics") and obj.xpbd_bone_physics.is_setup

    def draw(self, context):
        layout = self.layout
        arm, is_standalone = _resolve_header_sim_object(context)
        if arm is None:
            return
        sim_pg = arm.xpbd_bone_physics

        layout.label(text=f"XPBD · {arm.name}", icon="PHYSICS")

        pcol = layout.column(align=True)
        _apply_split(pcol)
        pcol.prop(sim_pg, "influence", text="Influence", slider=True)
        if sim_pg.live_viewport_sim:
            pcol.prop(sim_pg, "freeze_sim", text="Freeze", toggle=True, icon="FREEZE")
        if not is_standalone:
            pcol.prop(sim_pg, "preview_motion_mode", text="Motion")
        pcol.prop(sim_pg, "wind_strength", text="Wind")
        pcol.separator()
        pcol.prop(sim_pg, "grab_radius", text="Brush R")
        pcol.prop(sim_pg, "grab_falloff", text="Falloff")
        if not is_standalone:
            pcol.prop(sim_pg, "grab_same_group_only", text="Same Group")
        layout.separator()
        layout.prop(sim_pg, "gizmo_show_profiler", text="Profiler HUD", icon="TIME", toggle=True)


def draw_view3d_header_controls(self, context):
    active = context.active_object
    arm, is_standalone = _resolve_header_sim_object(context)
    if arm is None or not hasattr(arm, "xpbd_bone_physics"):
        return
    sim_pg = arm.xpbd_bone_physics
    if not sim_pg.is_setup:
        return

    try:
        pkg = __package__.rsplit(".", 1)[0] if __package__ else "xpbd_bone_physics"
        addon = context.preferences.addons.get(pkg)
        if addon and hasattr(addon.preferences, "show_viewport_header_controls"):
            if not addon.preferences.show_viewport_header_controls:
                return
    except Exception:
        pass

    row = self.layout.row(align=True)
    row.separator()
    sim_icon = "PAUSE" if sim_pg.live_viewport_sim else "PLAY"
    if active == arm:
        row.operator("xpbdbone.toggle_live_sim", text="Sim ON" if sim_pg.live_viewport_sim else "XPBD", depress=sim_pg.live_viewport_sim, icon=sim_icon)
        grab_active = getattr(context.scene.xpbd_bone_physics_ui, "is_grab_modal_active", False)
        row.operator("xpbdbone.interactive_grab", text="", depress=grab_active, icon="HAND")
        row.operator("xpbdbone.reset_sim", text="", icon="FILE_REFRESH")
    else:
        row.prop(sim_pg, "live_viewport_sim", text="Sim ON" if sim_pg.live_viewport_sim else "XPBD", toggle=True, icon=sim_icon)
        op_sel = row.operator("xpbdbone.select_linked_armature", text="", icon="ARMATURE_DATA")
        op_sel.enter_pose = False

    grow = self.layout.row(align=True)
    g_icon = _DISPLAY_STYLE_ICONS.get(getattr(sim_pg, "gizmo_display_style", "WIRE"), "SHADING_WIRE")
    grow.prop(sim_pg, "gizmo_enabled", text="", toggle=True, icon=g_icon)
    grow.popover(panel="XPBDBONE_PT_header_gizmo_popover", text="")

    prow = self.layout.row(align=True)
    prow.popover(panel="XPBDBONE_PT_header_popover", text="", icon="PHYSICS")


CLASSES = (
    XPBDBONE_UL_groups,
    XPBDBONE_UL_chains,
    XPBDBONE_UL_cloth_meshes,
    XPBDBONE_UL_colliders,
    XPBDBONE_UL_overrides,
    XPBDBONE_MT_group_presets,
    XPBDBONE_PT_main,
    XPBDBONE_PT_chains,
    XPBDBONE_PT_cloth,
    XPBDBONE_PT_colliders,
    XPBDBONE_PT_solver,
    XPBDBONE_PT_bake,
    XPBDBONE_PT_header_gizmo_popover,
    XPBDBONE_PT_header_popover,
)
