"""Blender RNA PropertyGroups for MMD Tools Lite."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import PropertyGroup


MERGE_MODE_ITEMS = [
    ("NONE", "None", "Keep original PMX material slots with alpha classification"),
    (
        "BY_TEXTURE",
        "By Texture (Non-Destructive)",
        "Merge materials sharing textures, alpha class, and culling; preserve tint via Face/Corner attribute",
    ),
    (
        "ATLAS",
        "Texture Atlas (Min Draw Calls)",
        "Pack non-tiling textures into atlases per alpha class for minimal draw calls",
    ),
]

SHADER_PRESET_ITEMS = [
    (
        "ANIME_LIGHTING",
        "Anime Lighting 5.3 (NPR)",
        "Blender 5.3 Material Lighting per-light cel shader with real environment light, hue-shifted shadows, terminator glow, stylized specular, and directional rim",
    ),
    (
        "EEVEE_TOON",
        "EEVEE Toon (Legacy S2RGB)",
        "Legacy Shader-to-RGB cel shading with sphere map/matcap and Fresnel rim light",
    ),
    (
        "PRINCIPLED",
        "Universal Principled",
        "Lightweight Principled BSDF compatible with both Cycles and EEVEE",
    ),
]

TRANSLUCENT_METHOD_ITEMS = [
    ("BLENDED", "Blended (Single-Pass)", "Smooth alpha blending with transparency overlap disabled"),
    ("DITHERED", "Dithered", "Fast stochastic alpha dithering with accurate sorting"),
]

XPBD_LAYER_MODE_ITEMS = [
    (
        "COMPACT_8",
        "Compact 8 Layers",
        "Losslessly map up to 8 groups or cluster >8 groups into XPBD's 8 UI layers",
    ),
    (
        "RAW_16",
        "Raw 16-bit MMD Masks",
        "Preserve raw 16-bit MMD collision group numbers and masks directly",
    ),
]

XPBD_COLLIDER_SOURCE_ITEMS = [
    (
        "DEF_RIGIFY",
        "Rigify DEF (Mesh-Fitted)",
        "Generate clean, complete anatomical colliders from Rigify DEF bones and mesh bounds (recommended)",
    ),
    (
        "PMX_HYBRID",
        "PMX + Fill Missing Limbs",
        "Use cleaned PMX Mode 0 colliders and fill any missing limb colliders from DEF bones",
    ),
    (
        "PMX_ONLY",
        "PMX Mode 0 Only",
        "Use only cleaned PMX Mode 0 rigid bodies",
    ),
]

FINGER_SCOPE_ITEMS = [
    (
        "AUTO",
        "Auto (Sel/All)",
        "Affect selected finger bone(s), or all 10 fingers when none are selected",
    ),
    (
        "SELECTED",
        "Selected Only",
        "Affect only currently selected finger bone(s)",
    ),
    (
        "ALL",
        "All Fingers",
        "Affect all 10 fingers on both hands",
    ),
]


class MMDLITE_PG_SceneSettings(PropertyGroup):
    scale: FloatProperty(
        name="Scale",
        description="PMX/PMD import scale (0.08 matches standard Blender/Rigify/XPBD meters)",
        default=0.08,
        min=0.001,
        max=10.0,
        precision=4,
    )
    translate_names: BoolProperty(
        name="Translate JP → EN",
        description="Translate bone and morph names offline with .L/.R symmetry",
        default=True,
    )
    merge_mode: EnumProperty(
        name="Material Merge",
        description="How to reduce material slot / draw call count",
        items=MERGE_MODE_ITEMS,
        default="BY_TEXTURE",
    )
    atlas_max_size: IntProperty(
        name="Atlas Max Size",
        description="Maximum width/height of generated texture atlases",
        default=4096,
        min=512,
        max=8192,
    )
    shader_preset: EnumProperty(
        name="Shader Preset",
        description="Shader style assigned to imported/optimized/converted materials",
        items=SHADER_PRESET_ITEMS,
        default="ANIME_LIGHTING",
    )
    alpha_clip_threshold: FloatProperty(
        name="Alpha Clip Threshold",
        description="Cutout alpha threshold for hard-edged alpha materials",
        default=0.5,
        min=0.01,
        max=0.99,
        subtype="FACTOR",
    )
    translucent_render_method: EnumProperty(
        name="Translucent Mode",
        description="Surface render method used for genuinely translucent materials",
        items=TRANSLUCENT_METHOD_ITEMS,
        default="BLENDED",
    )
    run_rigify: BoolProperty(
        name="Convert to Rigify",
        description="Automatically fit Rigify metarig, generate rig, merge twist weights, and keep physics bones",
        default=True,
    )
    keep_metarig: BoolProperty(
        name="Keep Metarig",
        description="Keep the generated Rigify metarig (hidden) for manual tweaking",
        default=False,
    )
    keep_original_armature: BoolProperty(
        name="Keep Original Armature",
        description="Keep the imported MMD armature (hidden) instead of removing it",
        default=False,
    )
    build_face_rig: BoolProperty(
        name="Build Face Control Rig",
        description="Generate eye look-at, primary facial joysticks, and 2D morph slider board",
        default=True,
    )
    face_board_scale: FloatProperty(
        name="Face Board Scale",
        description="Scale multiplier for the 2D morph slider board beside the head",
        default=1.0,
        min=0.2,
        max=3.0,
    )
    run_xpbd_setup: BoolProperty(
        name="Setup XPBD Bone Physics",
        description="Inject remapped PMX colliders, chains, cross-links, and layers into xpbd_bone_physics",
        default=True,
    )
    xpbd_layer_mode: EnumProperty(
        name="XPBD Layer Mode",
        description="Collision layer mapping strategy from 16 MMD groups to XPBD",
        items=XPBD_LAYER_MODE_ITEMS,
        default="COMPACT_8",
    )
    xpbd_collider_source: EnumProperty(
        name="Collider Source",
        description="How to generate static body/limb colliders for XPBD Bone Physics",
        items=XPBD_COLLIDER_SOURCE_ITEMS,
        default="DEF_RIGIFY",
    )
    xpbd_add_floor: BoolProperty(
        name="Add Floor Collider",
        description="Add a world-fixed Z=0 plane collider to XPBD Bone Physics",
        default=True,
    )
    xpbd_replace_existing: BoolProperty(
        name="Replace Existing XPBD Data",
        description="Clear existing XPBD colliders, chains, and neighbor links before injecting",
        default=True,
    )
    finger_tools_expanded: BoolProperty(
        name="Finger Quick-Fix",
        description="Show/hide fast manual finger bend direction and phalanx repair tools",
        default=True,
    )
    finger_tool_scope: EnumProperty(
        name="Target",
        description="Which fingers to affect with Finger Quick-Fix tools",
        items=FINGER_SCOPE_ITEMS,
        default="AUTO",
    )
    finger_tool_mirror: BoolProperty(
        name="Mirror L↔R",
        description="Apply bend roll, phalanx shift, and manual joint sync symmetrically to both hands",
        default=True,
    )
    finger_tool_reweight: BoolProperty(
        name="Re-weight",
        description="Update finger vertex weights when shifting phalanges or syncing manually edited joints",
        default=True,
    )


class MMDLITE_PG_ObjectMetadata(PropertyGroup):
    is_mmd_lite_model: BoolProperty(name="Is MMD Lite Model", default=False)
    source_filepath: StringProperty(name="Source Filepath", default="")
    model_name_j: StringProperty(name="Original Name (JP)", default="")
    model_name_e: StringProperty(name="Original Name (EN)", default="")
    import_scale: FloatProperty(name="Import Scale", default=0.08)
    is_translated: BoolProperty(name="Translated", default=False)
    is_rigified: BoolProperty(name="Rigified", default=False)
    has_face_rig: BoolProperty(name="Has Face Rig", default=False)
    shader_preset: StringProperty(name="Shader Preset", default="ANIME_LIGHTING")
    merge_mode: StringProperty(name="Merge Mode", default="BY_TEXTURE")
    physics_json: StringProperty(name="Physics JSON", default="")
    morphs_json: StringProperty(name="Morphs JSON", default="")
    materials_json: StringProperty(name="Materials JSON", default="")
    finger_source_b64: StringProperty(name="Finger Source Snapshot", default="")
    original_material_count: IntProperty(name="Original Material Count", default=0)
    optimized_material_count: IntProperty(name="Optimized Material Count", default=0)


CLASSES = (
    MMDLITE_PG_SceneSettings,
    MMDLITE_PG_ObjectMetadata,
)
