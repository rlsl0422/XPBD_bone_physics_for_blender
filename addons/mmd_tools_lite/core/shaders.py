"""Alpha-aware EEVEE 5.3 Material Lighting Anime Toon, Legacy Toon, and Principled shaders + universal converter."""

from __future__ import annotations

import logging
from typing import Any

import bpy

from . import alpha_analyzer

logger = logging.getLogger(__name__)

ANIME_LIGHTING_GROUP_NAME = "MMD_Lite_Anime_Lighting_Group"
TOON_GROUP_NAME = "MMD_Lite_Toon_Group"
PRINCIPLED_GROUP_NAME = "MMD_Lite_Principled_Group"

_DRIVER_NODE_NAMES = ("MMD_UV_Offset", "MMD_Morph_AlphaMul", "MMD_Morph_ColorAdd")
_REQUIRED_LIGHTING_NODES = (
    "ShaderNodeLightAccumulation",
    "ShaderNodeLightEvaluation",
    "ShaderNodeLightInfo",
    "ShaderNodeShadowRaycast",
)


def has_material_lighting_nodes() -> bool:
    """Return True when Blender 5.3 EEVEE Material Lighting shader nodes are available."""
    return all(hasattr(bpy.types, name) for name in _REQUIRED_LIGHTING_NODES)


def _set_surface_render_method(mat: bpy.types.Material, method: str) -> None:
    if hasattr(mat, "surface_render_method"):
        try:
            mat.surface_render_method = method
        except Exception:
            pass
    elif hasattr(mat, "blend_method"):
        try:
            mat.blend_method = "BLEND" if method == "BLENDED" else "CLIP"
        except Exception:
            pass


def _mix_socket(node: bpy.types.ShaderNode, name: str, sock_type: str, is_output: bool = False):
    col = node.outputs if is_output else node.inputs
    for s in col:
        if s.name == name and s.type == sock_type:
            return s
    return col[name]


def _new_mix_rgba(nodes, blend_type: str = "MIX", loc=(0, 0), factor: float | None = None):
    n = nodes.new("ShaderNodeMix")
    n.data_type = "RGBA"
    n.blend_type = blend_type
    n.location = loc
    if factor is not None:
        _mix_socket(n, "Factor", "VALUE").default_value = factor
    return n


def _new_mix_float(nodes, loc=(0, 0), factor: float | None = None):
    n = nodes.new("ShaderNodeMix")
    n.data_type = "FLOAT"
    n.location = loc
    if factor is not None:
        _mix_socket(n, "Factor", "VALUE").default_value = factor
    return n


def _new_mix_vec(nodes, loc=(0, 0), factor: float | None = None):
    n = nodes.new("ShaderNodeMix")
    n.data_type = "VECTOR"
    n.location = loc
    if factor is not None:
        _mix_socket(n, "Factor", "VALUE").default_value = factor
    return n


def _new_math(nodes, op: str, loc=(0, 0), v0: float | None = None, v1: float | None = None, clamp: bool = False):
    n = nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    n.location = loc
    if v0 is not None:
        n.inputs[0].default_value = v0
    if v1 is not None:
        n.inputs[1].default_value = v1
    return n


def _new_vec_math(nodes, op: str, loc=(0, 0)):
    n = nodes.new("ShaderNodeVectorMath")
    n.operation = op
    n.location = loc
    return n


def _new_map_range(nodes, interp: str = "SMOOTHSTEP", loc=(0, 0), clamp: bool = True, fmin=0.0, fmax=1.0, tmin=0.0, tmax=1.0):
    n = nodes.new("ShaderNodeMapRange")
    n.clamp = clamp
    n.interpolation_type = interp
    n.location = loc
    n.inputs["From Min"].default_value = fmin
    n.inputs["From Max"].default_value = fmax
    n.inputs["To Min"].default_value = tmin
    n.inputs["To Max"].default_value = tmax
    return n


def _add_interface_socket(iface, name: str, socket_type: str, default=None, min_val=None, max_val=None, in_out: str = "INPUT"):
    s = iface.new_socket(name, in_out=in_out, socket_type=socket_type)
    if default is not None:
        s.default_value = default
    if min_val is not None and hasattr(s, "min_value"):
        s.min_value = min_val
    if max_val is not None and hasattr(s, "max_value"):
        s.max_value = max_val
    return s


def _ensure_anime_lighting_group() -> bpy.types.ShaderNodeTree:
    """Build or return the shared Blender 5.3 Material Lighting Anime Toon node group."""
    nt = bpy.data.node_groups.get(ANIME_LIGHTING_GROUP_NAME)
    if nt is not None:
        return nt

    nt = bpy.data.node_groups.new(ANIME_LIGHTING_GROUP_NAME, "ShaderNodeTree")
    iface = nt.interface

    # Surface inputs
    _add_interface_socket(iface, "Base Color", "NodeSocketColor", (1.0, 1.0, 1.0, 1.0))
    _add_interface_socket(iface, "Tint", "NodeSocketColor", (1.0, 1.0, 1.0, 1.0))
    _add_interface_socket(iface, "Sphere Color", "NodeSocketColor", (0.0, 0.0, 0.0, 1.0))
    _add_interface_socket(iface, "Sphere Factor", "NodeSocketFloat", 0.0, 0.0, 1.0)
    _add_interface_socket(iface, "Sphere Is Add", "NodeSocketFloat", 0.0, 0.0, 1.0)
    _add_interface_socket(iface, "Morph Color Add", "NodeSocketColor", (0.0, 0.0, 0.0, 1.0))
    _add_interface_socket(iface, "Normal", "NodeSocketVector", (0.0, 0.0, 0.0))

    # Cel shadow inputs
    _add_interface_socket(iface, "Shadow Shift", "NodeSocketFloat", 0.45, 0.0, 1.0)
    _add_interface_socket(iface, "Shadow Softness", "NodeSocketFloat", 0.055, 0.001, 0.5)
    _add_interface_socket(iface, "Shadow Ray Softness", "NodeSocketFloat", 0.16, 0.0, 1.0)
    _add_interface_socket(iface, "Shadow Color", "NodeSocketColor", (0.76, 0.72, 0.88, 1.0))
    _add_interface_socket(iface, "Shadow Hue Shift", "NodeSocketFloat", -0.02, -0.5, 0.5)
    _add_interface_socket(iface, "Shadow Saturation", "NodeSocketFloat", 1.20, 0.0, 2.0)

    # Terminator (anime SSS edge) inputs
    _add_interface_socket(iface, "Terminator Color", "NodeSocketColor", (0.96, 0.48, 0.36, 1.0))
    _add_interface_socket(iface, "Terminator Strength", "NodeSocketFloat", 0.20, 0.0, 1.0)
    _add_interface_socket(iface, "Terminator Width", "NodeSocketFloat", 0.09, 0.01, 0.4)

    # Environment & ambient inputs
    _add_interface_socket(iface, "Env Influence", "NodeSocketFloat", 1.05, 0.0, 2.0)
    _add_interface_socket(iface, "Env Saturation", "NodeSocketFloat", 1.05, 0.0, 2.0)
    _add_interface_socket(iface, "Ambient Floor", "NodeSocketFloat", 0.13, 0.0, 1.0)
    _add_interface_socket(iface, "Hemisphere Strength", "NodeSocketFloat", 0.18, 0.0, 1.0)
    _add_interface_socket(iface, "AO Strength", "NodeSocketFloat", 0.36, 0.0, 1.0)
    _add_interface_socket(iface, "AO Distance", "NodeSocketFloat", 0.22, 0.01, 2.0)

    # Direct light response inputs
    _add_interface_socket(iface, "Direct Strength", "NodeSocketFloat", 0.96, 0.0, 3.0)
    _add_interface_socket(iface, "Light Color Influence", "NodeSocketFloat", 0.88, 0.0, 1.0)
    _add_interface_socket(iface, "Light Compression", "NodeSocketFloat", 0.65, 0.1, 5.0)

    # Stylized specular inputs
    _add_interface_socket(iface, "Specular Strength", "NodeSocketFloat", 0.09, 0.0, 2.0)
    _add_interface_socket(iface, "Specular Roughness", "NodeSocketFloat", 0.38, 0.02, 1.0)
    _add_interface_socket(iface, "Specular Threshold", "NodeSocketFloat", 0.62, 0.0, 1.0)

    # Directional rim inputs
    _add_interface_socket(iface, "Rim Strength", "NodeSocketFloat", 0.28, 0.0, 2.0)
    _add_interface_socket(iface, "Rim Width", "NodeSocketFloat", 0.24, 0.02, 0.9)
    _add_interface_socket(iface, "Rim Softness", "NodeSocketFloat", 0.10, 0.005, 0.5)

    _add_interface_socket(iface, "Shader", "NodeSocketShader", in_out="OUTPUT")

    nodes = nt.nodes
    links = nt.links

    n_in = nodes.new("NodeGroupInput")
    n_in.location = (-1600, 0)
    n_out = nodes.new("NodeGroupOutput")
    n_out.location = (1500, 0)

    n_geo = nodes.new("ShaderNodeNewGeometry")
    n_geo.location = (-1600, -450)

    # Safe normal selection: use Geometry.Normal when Normal input is near zero
    n_nlen = _new_vec_math(nodes, "LENGTH", (-1380, -340))
    links.new(n_in.outputs["Normal"], n_nlen.inputs[0])
    n_has_n = _new_math(nodes, "GREATER_THAN", (-1200, -340), v1=1e-4)
    links.new(n_nlen.outputs["Value"], n_has_n.inputs[0])
    n_nnorm = _new_vec_math(nodes, "NORMALIZE", (-1200, -480))
    links.new(n_in.outputs["Normal"], n_nnorm.inputs[0])
    n_n_mix = _new_mix_vec(nodes, (-1020, -380))
    links.new(n_has_n.outputs["Value"], _mix_socket(n_n_mix, "Factor", "VALUE"))
    links.new(n_geo.outputs["Normal"], _mix_socket(n_n_mix, "A", "VECTOR"))
    links.new(n_nnorm.outputs["Vector"], _mix_socket(n_n_mix, "B", "VECTOR"))
    sock_N = _mix_socket(n_n_mix, "Result", "VECTOR", is_output=True)

    # ── 1. Albedo = (Base Color * Tint + Morph Color Add) blended with Sphere Map ──
    n_mul_tint = _new_mix_rgba(nodes, "MULTIPLY", (-1280, 420), factor=1.0)
    links.new(n_in.outputs["Base Color"], _mix_socket(n_mul_tint, "A", "RGBA"))
    links.new(n_in.outputs["Tint"], _mix_socket(n_mul_tint, "B", "RGBA"))

    n_add_morph = _new_mix_rgba(nodes, "ADD", (-1100, 420), factor=1.0)
    links.new(_mix_socket(n_mul_tint, "Result", "RGBA", True), _mix_socket(n_add_morph, "A", "RGBA"))
    links.new(n_in.outputs["Morph Color Add"], _mix_socket(n_add_morph, "B", "RGBA"))

    n_sph_mul = _new_mix_rgba(nodes, "MULTIPLY", (-920, 520))
    links.new(n_in.outputs["Sphere Factor"], _mix_socket(n_sph_mul, "Factor", "VALUE"))
    links.new(_mix_socket(n_add_morph, "Result", "RGBA", True), _mix_socket(n_sph_mul, "A", "RGBA"))
    links.new(n_in.outputs["Sphere Color"], _mix_socket(n_sph_mul, "B", "RGBA"))

    n_sph_add = _new_mix_rgba(nodes, "ADD", (-920, 340))
    links.new(n_in.outputs["Sphere Factor"], _mix_socket(n_sph_add, "Factor", "VALUE"))
    links.new(_mix_socket(n_add_morph, "Result", "RGBA", True), _mix_socket(n_sph_add, "A", "RGBA"))
    links.new(n_in.outputs["Sphere Color"], _mix_socket(n_sph_add, "B", "RGBA"))

    n_sph_pick = _new_mix_rgba(nodes, "MIX", (-740, 420))
    links.new(n_in.outputs["Sphere Is Add"], _mix_socket(n_sph_pick, "Factor", "VALUE"))
    links.new(_mix_socket(n_sph_mul, "Result", "RGBA", True), _mix_socket(n_sph_pick, "A", "RGBA"))
    links.new(_mix_socket(n_sph_add, "Result", "RGBA", True), _mix_socket(n_sph_pick, "B", "RGBA"))
    sock_albedo = _mix_socket(n_sph_pick, "Result", "RGBA", True)

    # ── 2. Hue-Shifted Shadow Albedo ──
    n_hsv_shift = _new_math(nodes, "ADD", (-740, 180), v0=0.5)
    links.new(n_in.outputs["Shadow Hue Shift"], n_hsv_shift.inputs[1])

    n_sh_hsv = nodes.new("ShaderNodeHueSaturation")
    n_sh_hsv.inputs["Value"].default_value = 0.86
    n_sh_hsv.location = (-540, 220)
    links.new(n_hsv_shift.outputs["Value"], n_sh_hsv.inputs["Hue"])
    links.new(n_in.outputs["Shadow Saturation"], n_sh_hsv.inputs["Saturation"])
    links.new(sock_albedo, n_sh_hsv.inputs["Color"])

    n_sh_col = _new_mix_rgba(nodes, "MULTIPLY", (-340, 220), factor=1.0)
    links.new(n_sh_hsv.outputs["Color"], _mix_socket(n_sh_col, "A", "RGBA"))
    links.new(n_in.outputs["Shadow Color"], _mix_socket(n_sh_col, "B", "RGBA"))
    sock_shadow_albedo = _mix_socket(n_sh_col, "Result", "RGBA", True)

    # ── 3. Live Environment / World / GI Ambient Branch (Hue-Preserving Reinhard) ──
    n_env_diff = nodes.new("ShaderNodeBsdfDiffuse")
    n_env_diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    n_env_diff.location = (-740, -60)
    links.new(sock_N, n_env_diff.inputs["Normal"])

    n_env_s2r = nodes.new("ShaderNodeShaderToRGB")
    n_env_s2r.location = (-540, -60)
    links.new(n_env_diff.outputs["BSDF"], n_env_s2r.inputs["Shader"])

    n_env_lum = nodes.new("ShaderNodeRGBToBW")
    n_env_lum.location = (-360, -60)
    links.new(n_env_s2r.outputs["Color"], n_env_lum.inputs["Color"])

    n_env_denom = _new_math(nodes, "ADD", (-180, -20), v1=0.55)
    links.new(n_env_lum.outputs["Val"], n_env_denom.inputs[0])
    n_env_comp_lum = _new_math(nodes, "DIVIDE", (0, -20))
    links.new(n_env_lum.outputs["Val"], n_env_comp_lum.inputs[0])
    links.new(n_env_denom.outputs["Value"], n_env_comp_lum.inputs[1])

    n_env_safe_lum = _new_math(nodes, "MAXIMUM", (-180, -160), v1=1e-4)
    links.new(n_env_lum.outputs["Val"], n_env_safe_lum.inputs[0])
    n_env_scale = _new_math(nodes, "DIVIDE", (0, -160))
    links.new(n_env_comp_lum.outputs["Value"], n_env_scale.inputs[0])
    links.new(n_env_safe_lum.outputs["Value"], n_env_scale.inputs[1])

    n_env_comp_rgb = _new_vec_math(nodes, "SCALE", (180, -100))
    links.new(n_env_s2r.outputs["Color"], n_env_comp_rgb.inputs[0])
    links.new(n_env_scale.outputs["Value"], n_env_comp_rgb.inputs["Scale"])

    n_env_grey = nodes.new("ShaderNodeCombineColor")
    n_env_grey.location = (180, 60)
    links.new(n_env_comp_lum.outputs["Value"], n_env_grey.inputs["Red"])
    links.new(n_env_comp_lum.outputs["Value"], n_env_grey.inputs["Green"])
    links.new(n_env_comp_lum.outputs["Value"], n_env_grey.inputs["Blue"])

    n_env_sat = _new_mix_rgba(nodes, "MIX", (380, -20))
    links.new(n_in.outputs["Env Saturation"], _mix_socket(n_env_sat, "Factor", "VALUE"))
    links.new(n_env_grey.outputs["Color"], _mix_socket(n_env_sat, "A", "RGBA"))
    links.new(n_env_comp_rgb.outputs["Vector"], _mix_socket(n_env_sat, "B", "RGBA"))

    n_env_inf_mul = _new_math(nodes, "MULTIPLY", (380, -200), v1=0.65)
    links.new(n_in.outputs["Env Influence"], n_env_inf_mul.inputs[0])

    n_env_weighted = _new_vec_math(nodes, "SCALE", (560, -40))
    links.new(_mix_socket(n_env_sat, "Result", "RGBA", True), n_env_weighted.inputs[0])
    links.new(n_env_inf_mul.outputs["Value"], n_env_weighted.inputs["Scale"])

    n_floor_vec = nodes.new("ShaderNodeCombineColor")
    n_floor_vec.location = (560, -200)
    links.new(n_in.outputs["Ambient Floor"], n_floor_vec.inputs["Red"])
    links.new(n_in.outputs["Ambient Floor"], n_floor_vec.inputs["Green"])
    links.new(n_in.outputs["Ambient Floor"], n_floor_vec.inputs["Blue"])

    n_env_plus_floor = _new_vec_math(nodes, "ADD", (740, -60))
    links.new(n_env_weighted.outputs["Vector"], n_env_plus_floor.inputs[0])
    links.new(n_floor_vec.outputs["Color"], n_env_plus_floor.inputs[1])

    # Hemisphere sky/ground bounce from N.Z
    n_sep_n = nodes.new("ShaderNodeSeparateXYZ")
    n_sep_n.location = (180, -340)
    links.new(sock_N, n_sep_n.inputs["Vector"])
    n_hemi_map = _new_map_range(nodes, "LINEAR", (360, -340), clamp=True, fmin=-1.0, fmax=1.0, tmin=0.0, tmax=1.0)
    links.new(n_sep_n.outputs["Z"], n_hemi_map.inputs["Value"])
    n_hemi_raw = _new_mix_rgba(nodes, "MIX", (540, -340))
    links.new(n_hemi_map.outputs["Result"], _mix_socket(n_hemi_raw, "Factor", "VALUE"))
    _mix_socket(n_hemi_raw, "A", "RGBA").default_value = (0.96, 0.90, 0.86, 1.0)
    _mix_socket(n_hemi_raw, "B", "RGBA").default_value = (0.90, 0.95, 1.05, 1.0)
    n_hemi_tint = _new_mix_rgba(nodes, "MIX", (720, -340))
    links.new(n_in.outputs["Hemisphere Strength"], _mix_socket(n_hemi_tint, "Factor", "VALUE"))
    _mix_socket(n_hemi_tint, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
    links.new(_mix_socket(n_hemi_raw, "Result", "RGBA", True), _mix_socket(n_hemi_tint, "B", "RGBA"))

    # Crevice AO
    n_ao = nodes.new("ShaderNodeAmbientOcclusion")
    n_ao.samples = 8
    n_ao.only_local = False
    n_ao.location = (180, -560)
    links.new(n_in.outputs["AO Distance"], n_ao.inputs["Distance"])
    links.new(sock_N, n_ao.inputs["Normal"])
    n_ao_map = _new_map_range(nodes, "SMOOTHSTEP", (380, -560), clamp=True, fmin=0.15, fmax=0.95, tmin=0.0, tmax=1.0)
    links.new(n_ao.outputs["AO"], n_ao_map.inputs["Value"])
    n_ao_fac = _new_mix_float(nodes, (560, -560))
    links.new(n_in.outputs["AO Strength"], _mix_socket(n_ao_fac, "Factor", "VALUE"))
    _mix_socket(n_ao_fac, "A", "VALUE").default_value = 1.0
    links.new(n_ao_map.outputs["Result"], _mix_socket(n_ao_fac, "B", "VALUE"))

    n_amb_hemi = _new_vec_math(nodes, "MULTIPLY", (900, -140))
    links.new(n_env_plus_floor.outputs["Vector"], n_amb_hemi.inputs[0])
    links.new(_mix_socket(n_hemi_tint, "Result", "RGBA", True), n_amb_hemi.inputs[1])

    n_amb_ao = _new_vec_math(nodes, "SCALE", (1060, -140))
    links.new(n_amb_hemi.outputs["Vector"], n_amb_ao.inputs[0])
    links.new(_mix_socket(n_ao_fac, "Result", "VALUE", True), n_amb_ao.inputs["Scale"])

    n_amb_col = _new_vec_math(nodes, "MULTIPLY", (1200, 120))
    links.new(sock_shadow_albedo, n_amb_col.inputs[0])
    links.new(n_amb_ao.outputs["Vector"], n_amb_col.inputs[1])

    n_amb_emit = nodes.new("ShaderNodeEmission")
    n_amb_emit.inputs["Strength"].default_value = 1.0
    n_amb_emit.location = (1200, -60)
    links.new(n_amb_col.outputs["Vector"], n_amb_emit.inputs["Color"])

    # ── 4. Per-Light Direct Anime Loop (Blender 5.3 Material Lighting Nodes) ──
    n_li = nodes.new("ShaderNodeLightInfo")
    n_li.location = (-1020, -820)

    n_le_diff = nodes.new("ShaderNodeLightEvaluation")
    n_le_diff.mode = "DIFFUSE"
    n_le_diff.location = (-1020, -1020)
    links.new(n_geo.outputs["Position"], n_le_diff.inputs["Position"])
    links.new(sock_N, n_le_diff.inputs["Normal"])

    n_sr = nodes.new("ShaderNodeShadowRaycast")
    n_sr.location = (-1020, -1240)
    links.new(n_geo.outputs["Position"], n_sr.inputs["Position"])
    links.new(n_in.outputs["Shadow Ray Softness"], n_sr.inputs["Softness"])

    # Verified exact direct intensity: I_raw = Mask * Power (Power is already Lambertian-normalized)
    n_i_raw = _new_math(nodes, "MULTIPLY", (-780, -860))
    links.new(n_le_diff.outputs["Mask"], n_i_raw.inputs[0])
    links.new(n_li.outputs["Power"], n_i_raw.inputs[1])

    n_i_denom = _new_math(nodes, "ADD", (-600, -800))
    links.new(n_i_raw.outputs["Value"], n_i_denom.inputs[0])
    links.new(n_in.outputs["Light Compression"], n_i_denom.inputs[1])

    n_i_comp = _new_math(nodes, "DIVIDE", (-420, -820))
    links.new(n_i_raw.outputs["Value"], n_i_comp.inputs[0])
    links.new(n_i_denom.outputs["Value"], n_i_comp.inputs[1])

    n_i_styled = _new_math(nodes, "MULTIPLY", (-240, -820))
    links.new(n_i_comp.outputs["Value"], n_i_styled.inputs[0])
    links.new(n_in.outputs["Direct Strength"], n_i_styled.inputs[1])

    n_lcol_mix = _new_mix_rgba(nodes, "MIX", (-420, -680))
    links.new(n_in.outputs["Light Color Influence"], _mix_socket(n_lcol_mix, "Factor", "VALUE"))
    _mix_socket(n_lcol_mix, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
    links.new(n_li.outputs["Color"], _mix_socket(n_lcol_mix, "B", "RGBA"))

    n_light_col = _new_vec_math(nodes, "SCALE", (-60, -760))
    links.new(_mix_socket(n_lcol_mix, "Result", "RGBA", True), n_light_col.inputs[0])
    links.new(n_i_styled.outputs["Value"], n_light_col.inputs["Scale"])

    # Half-Lambert N·L (verified Direction points surface -> light)
    n_nl = _new_vec_math(nodes, "DOT_PRODUCT", (-780, -1040))
    links.new(sock_N, n_nl.inputs[0])
    links.new(n_le_diff.outputs["Direction"], n_nl.inputs[1])

    n_nl_half = _new_math(nodes, "MULTIPLY_ADD", (-600, -1040), v1=0.5)
    links.new(n_nl.outputs["Value"], n_nl_half.inputs[0])
    n_nl_half.inputs[2].default_value = 0.5

    # Cel band bounds
    n_sh_min = _new_math(nodes, "SUBTRACT", (-600, -1180))
    links.new(n_in.outputs["Shadow Shift"], n_sh_min.inputs[0])
    links.new(n_in.outputs["Shadow Softness"], n_sh_min.inputs[1])
    n_sh_max = _new_math(nodes, "ADD", (-600, -1320))
    links.new(n_in.outputs["Shadow Shift"], n_sh_max.inputs[0])
    links.new(n_in.outputs["Shadow Softness"], n_sh_max.inputs[1])

    n_cel_nl = _new_map_range(nodes, "SMOOTHSTEP", (-400, -1060), clamp=True)
    links.new(n_nl_half.outputs["Value"], n_cel_nl.inputs["Value"])
    links.new(n_sh_min.outputs["Value"], n_cel_nl.inputs["From Min"])
    links.new(n_sh_max.outputs["Value"], n_cel_nl.inputs["From Max"])

    # Cast shadow step
    n_sr_bw = nodes.new("ShaderNodeRGBToBW")
    n_sr_bw.location = (-780, -1260)
    links.new(n_sr.outputs["Color"], n_sr_bw.inputs["Color"])
    n_cs_min = _new_math(nodes, "SUBTRACT", (-600, -1460), v0=0.5)
    links.new(n_in.outputs["Shadow Softness"], n_cs_min.inputs[1])
    n_cs_max = _new_math(nodes, "ADD", (-600, -1600), v0=0.5)
    links.new(n_in.outputs["Shadow Softness"], n_cs_max.inputs[1])

    n_cast_step = _new_map_range(nodes, "SMOOTHSTEP", (-400, -1280), clamp=True)
    links.new(n_sr_bw.outputs["Val"], n_cast_step.inputs["Value"])
    links.new(n_cs_min.outputs["Value"], n_cast_step.inputs["From Min"])
    links.new(n_cs_max.outputs["Value"], n_cast_step.inputs["From Max"])

    n_cel_mask = _new_math(nodes, "MULTIPLY", (-180, -1080))
    links.new(n_cel_nl.outputs["Result"], n_cel_mask.inputs[0])
    links.new(n_cast_step.outputs["Result"], n_cel_mask.inputs[1])

    # Anime Terminator Glow (warm SSS edge right along Shift)
    n_td_sub = _new_math(nodes, "SUBTRACT", (-400, -1500))
    links.new(n_nl_half.outputs["Value"], n_td_sub.inputs[0])
    links.new(n_in.outputs["Shadow Shift"], n_td_sub.inputs[1])
    n_td_abs = _new_math(nodes, "ABSOLUTE", (-240, -1500))
    links.new(n_td_sub.outputs["Value"], n_td_abs.inputs[0])
    n_tw_safe = _new_math(nodes, "MAXIMUM", (-240, -1640), v1=0.01)
    links.new(n_in.outputs["Terminator Width"], n_tw_safe.inputs[0])
    n_t_div = _new_math(nodes, "DIVIDE", (-80, -1520))
    links.new(n_td_abs.outputs["Value"], n_t_div.inputs[0])
    links.new(n_tw_safe.outputs["Value"], n_t_div.inputs[1])
    n_t_inv = _new_math(nodes, "SUBTRACT", (80, -1520), v0=1.0, clamp=True)
    links.new(n_t_div.outputs["Value"], n_t_inv.inputs[1])
    n_t_sq = _new_math(nodes, "POWER", (240, -1520), v1=2.0)
    links.new(n_t_inv.outputs["Value"], n_t_sq.inputs[0])
    n_t_cast = _new_math(nodes, "MULTIPLY", (400, -1520))
    links.new(n_t_sq.outputs["Value"], n_t_cast.inputs[0])
    links.new(n_cast_step.outputs["Result"], n_t_cast.inputs[1])
    n_t_str = _new_math(nodes, "MULTIPLY", (560, -1520))
    links.new(n_t_cast.outputs["Value"], n_t_str.inputs[0])
    links.new(n_in.outputs["Terminator Strength"], n_t_str.inputs[1])

    n_term_rgb = _new_vec_math(nodes, "SCALE", (720, -1420))
    links.new(n_in.outputs["Terminator Color"], n_term_rgb.inputs[0])
    links.new(n_t_str.outputs["Value"], n_term_rgb.inputs["Scale"])

    n_cel_vec = nodes.new("ShaderNodeCombineColor")
    n_cel_vec.location = (560, -1100)
    links.new(n_cel_mask.outputs["Value"], n_cel_vec.inputs["Red"])
    links.new(n_cel_mask.outputs["Value"], n_cel_vec.inputs["Green"])
    links.new(n_cel_mask.outputs["Value"], n_cel_vec.inputs["Blue"])

    n_diff_fac = _new_vec_math(nodes, "ADD", (760, -1120))
    links.new(n_cel_vec.outputs["Color"], n_diff_fac.inputs[0])
    links.new(n_term_rgb.outputs["Vector"], n_diff_fac.inputs[1])

    n_diff_light = _new_vec_math(nodes, "MULTIPLY", (940, -900))
    links.new(n_light_col.outputs["Vector"], n_diff_light.inputs[0])
    links.new(n_diff_fac.outputs["Vector"], n_diff_light.inputs[1])

    # Stylized Anime Specular (per-light GGX lobe compressed & stepped)
    n_le_gloss = nodes.new("ShaderNodeLightEvaluation")
    n_le_gloss.mode = "GLOSSY"
    n_le_gloss.location = (-1020, -1540)
    links.new(n_geo.outputs["Position"], n_le_gloss.inputs["Position"])
    links.new(sock_N, n_le_gloss.inputs["Normal"])
    links.new(n_in.outputs["Specular Roughness"], n_le_gloss.inputs["Roughness"])

    n_g_fm = _new_math(nodes, "MULTIPLY", (-760, -1720))
    links.new(n_le_gloss.outputs["Factor"], n_g_fm.inputs[0])
    links.new(n_le_gloss.outputs["Mask"], n_g_fm.inputs[1])
    n_g_raw = _new_math(nodes, "MULTIPLY", (-580, -1720))
    links.new(n_g_fm.outputs["Value"], n_g_raw.inputs[0])
    links.new(n_li.outputs["Power"], n_g_raw.inputs[1])
    n_g_den = _new_math(nodes, "ADD", (-400, -1720), v1=2.5)
    links.new(n_g_raw.outputs["Value"], n_g_den.inputs[0])
    n_g_comp = _new_math(nodes, "DIVIDE", (-220, -1720))
    links.new(n_g_raw.outputs["Value"], n_g_comp.inputs[0])
    links.new(n_g_den.outputs["Value"], n_g_comp.inputs[1])

    n_sp_max = _new_math(nodes, "ADD", (-220, -1880), v1=0.08)
    links.new(n_in.outputs["Specular Threshold"], n_sp_max.inputs[0])
    n_sp_step = _new_map_range(nodes, "SMOOTHSTEP", (-40, -1760), clamp=True)
    links.new(n_g_comp.outputs["Value"], n_sp_step.inputs["Value"])
    links.new(n_in.outputs["Specular Threshold"], n_sp_step.inputs["From Min"])
    links.new(n_sp_max.outputs["Value"], n_sp_step.inputs["From Max"])

    n_sp_cast = _new_math(nodes, "MULTIPLY", (160, -1760))
    links.new(n_sp_step.outputs["Result"], n_sp_cast.inputs[0])
    links.new(n_cast_step.outputs["Result"], n_sp_cast.inputs[1])
    n_sp_val = _new_math(nodes, "MULTIPLY", (340, -1760))
    links.new(n_sp_cast.outputs["Value"], n_sp_val.inputs[0])
    links.new(n_in.outputs["Specular Strength"], n_sp_val.inputs[1])

    # Light-Aware Directional Rim Light
    n_nv = _new_vec_math(nodes, "DOT_PRODUCT", (-760, -1980))
    links.new(sock_N, n_nv.inputs[0])
    links.new(n_geo.outputs["Incoming"], n_nv.inputs[1])
    n_nv_pos = _new_math(nodes, "MAXIMUM", (-580, -1980), v1=0.0)
    links.new(n_nv.outputs["Value"], n_nv_pos.inputs[0])
    n_fres = _new_math(nodes, "SUBTRACT", (-400, -1980), v0=1.0, clamp=True)
    links.new(n_nv_pos.outputs["Value"], n_fres.inputs[1])

    n_rmin = _new_math(nodes, "SUBTRACT", (-400, -2140), v0=1.0)
    links.new(n_in.outputs["Rim Width"], n_rmin.inputs[1])
    n_rmax = _new_math(nodes, "ADD", (-220, -2140))
    links.new(n_rmin.outputs["Value"], n_rmax.inputs[0])
    links.new(n_in.outputs["Rim Softness"], n_rmax.inputs[1])

    n_rim_edge = _new_map_range(nodes, "SMOOTHSTEP", (-40, -2000), clamp=True)
    links.new(n_fres.outputs["Value"], n_rim_edge.inputs["Value"])
    links.new(n_rmin.outputs["Value"], n_rim_edge.inputs["From Min"])
    links.new(n_rmax.outputs["Value"], n_rim_edge.inputs["From Max"])

    n_rim_dir = _new_map_range(nodes, "SMOOTHSTEP", (-40, -2200), clamp=True, fmin=-0.35, fmax=0.55, tmin=0.0, tmax=1.0)
    links.new(n_nl.outputs["Value"], n_rim_dir.inputs["Value"])

    n_rim_dc = _new_math(nodes, "MULTIPLY", (160, -2080))
    links.new(n_rim_dir.outputs["Result"], n_rim_dc.inputs[0])
    links.new(n_cast_step.outputs["Result"], n_rim_dc.inputs[1])

    n_rim_comb = _new_math(nodes, "MULTIPLY", (340, -2020))
    links.new(n_rim_edge.outputs["Result"], n_rim_comb.inputs[0])
    links.new(n_rim_dc.outputs["Value"], n_rim_comb.inputs[1])

    n_rim_val = _new_math(nodes, "MULTIPLY", (520, -2020))
    links.new(n_rim_comb.outputs["Value"], n_rim_val.inputs[0])
    links.new(n_in.outputs["Rim Strength"], n_rim_val.inputs[1])

    n_gloss_sum = _new_math(nodes, "ADD", (700, -1880))
    links.new(n_sp_val.outputs["Value"], n_gloss_sum.inputs[0])
    links.new(n_rim_val.outputs["Value"], n_gloss_sum.inputs[1])

    n_gloss_light = _new_vec_math(nodes, "SCALE", (920, -1680))
    links.new(n_light_col.outputs["Vector"], n_gloss_light.inputs[0])
    links.new(n_gloss_sum.outputs["Value"], n_gloss_light.inputs["Scale"])

    n_gloss_col = _new_mix_rgba(nodes, "MIX", (920, -1480), factor=0.35)
    _mix_socket(n_gloss_col, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
    links.new(sock_albedo, _mix_socket(n_gloss_col, "B", "RGBA"))

    # Light Accumulation hub
    n_acc = nodes.new("ShaderNodeLightAccumulation")
    n_acc.location = (1160, -1080)
    links.new(n_diff_light.outputs["Vector"], n_acc.inputs["Diffuse Light"])
    links.new(sock_albedo, n_acc.inputs["Diffuse Color"])
    links.new(n_gloss_light.outputs["Vector"], n_acc.inputs["Glossy Light"])
    links.new(_mix_socket(n_gloss_col, "Result", "RGBA", True), n_acc.inputs["Glossy Color"])

    # Combine ambient emission + per-light cel accumulation
    n_add_sh = nodes.new("ShaderNodeAddShader")
    n_add_sh.location = (1340, -120)
    links.new(n_amb_emit.outputs["Emission"], n_add_sh.inputs[0])
    links.new(n_acc.outputs["Shader"], n_add_sh.inputs[1])
    links.new(n_add_sh.outputs["Shader"], n_out.inputs["Shader"])

    return nt


def _infer_anime_role_overrides(mat_name: str, tex_name: str = "") -> dict[str, Any]:
    """Return subtle anime shader tuning overrides inferred from material/texture names."""
    tag = f"{mat_name} {tex_name}".lower()

    # Check Eye first, excluding eyelashes / eyebrows
    is_lash_brow = any(k in tag for k in ("eyelash", "eyebrow", "lash", "brow", "まつげ", "睫毛", "まゆ", "眉"))
    if not is_lash_brow and any(k in tag for k in ("eye", "iris", "pupil", "瞳", "目", "眼球")):
        return {
            "Ambient Floor": 0.36,
            "Shadow Shift": 0.28,
            "Shadow Color": (0.86, 0.84, 0.94, 1.0),
            "AO Strength": 0.12,
            "Terminator Strength": 0.06,
            "Specular Strength": 0.34,
            "Specular Roughness": 0.16,
            "Specular Threshold": 0.50,
            "Rim Strength": 0.10,
        }

    if any(k in tag for k in ("skin", "face", "body", "head", "kao", "hada", "肌", "顔", "体", "首", "手", "足")):
        return {
            "Shadow Shift": 0.43,
            "Shadow Softness": 0.075,
            "Shadow Ray Softness": 0.20,
            "Shadow Color": (0.92, 0.76, 0.75, 1.0),
            "Shadow Hue Shift": -0.016,
            "Shadow Saturation": 1.22,
            "Terminator Color": (0.98, 0.48, 0.36, 1.0),
            "Terminator Strength": 0.25,
            "Ambient Floor": 0.18,
            "Specular Strength": 0.04,
            "Rim Strength": 0.22,
            "AO Strength": 0.28,
        }

    if any(k in tag for k in ("hair", "kami", "bang", "twin", "髪", "前髪", "後髪")):
        return {
            "Shadow Shift": 0.46,
            "Shadow Softness": 0.045,
            "Shadow Color": (0.74, 0.70, 0.88, 1.0),
            "Terminator Strength": 0.18,
            "Specular Strength": 0.28,
            "Specular Roughness": 0.28,
            "Specular Threshold": 0.56,
            "Rim Strength": 0.36,
            "AO Strength": 0.40,
        }

    if any(k in tag for k in ("metal", "acce", "gold", "silver", "ring", "buckle", "button", "pin", "gem", "金属", "アクセ", "装飾", "ボタン", "金具")):
        return {
            "Shadow Shift": 0.48,
            "Shadow Softness": 0.035,
            "Specular Strength": 0.45,
            "Specular Roughness": 0.20,
            "Specular Threshold": 0.46,
            "Rim Strength": 0.38,
            "Terminator Strength": 0.08,
        }

    return {}


def _ensure_toon_group() -> bpy.types.ShaderNodeTree:
    nt = bpy.data.node_groups.get(TOON_GROUP_NAME)
    if nt is not None:
        return nt

    nt = bpy.data.node_groups.new(TOON_GROUP_NAME, "ShaderNodeTree")
    iface = nt.interface
    iface.new_socket("Base Color", in_out="INPUT", socket_type="NodeSocketColor").default_value = (1.0, 1.0, 1.0, 1.0)
    iface.new_socket("Tint", in_out="INPUT", socket_type="NodeSocketColor").default_value = (1.0, 1.0, 1.0, 1.0)
    iface.new_socket("Sphere Color", in_out="INPUT", socket_type="NodeSocketColor").default_value = (0.0, 0.0, 0.0, 1.0)
    iface.new_socket("Sphere Factor", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.0
    iface.new_socket("Sphere Is Add", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.0
    iface.new_socket("Shadow Shift", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.42
    iface.new_socket("Shadow Softness", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.06
    iface.new_socket("Shadow Color", in_out="INPUT", socket_type="NodeSocketColor").default_value = (0.68, 0.64, 0.72, 1.0)
    iface.new_socket("Rim Strength", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.12
    iface.new_socket("Morph Color Add", in_out="INPUT", socket_type="NodeSocketColor").default_value = (0.0, 0.0, 0.0, 1.0)
    iface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")

    nodes = nt.nodes
    links = nt.links

    n_in = nodes.new("NodeGroupInput")
    n_in.location = (-900, 0)
    n_out = nodes.new("NodeGroupOutput")
    n_out.location = (700, 0)

    n_mul_tint = _new_mix_rgba(nodes, "MULTIPLY", (-600, 220), factor=1.0)
    links.new(n_in.outputs["Base Color"], _mix_socket(n_mul_tint, "A", "RGBA"))
    links.new(n_in.outputs["Tint"], _mix_socket(n_mul_tint, "B", "RGBA"))

    n_add_morph = _new_mix_rgba(nodes, "ADD", (-420, 220), factor=1.0)
    links.new(_mix_socket(n_mul_tint, "Result", "RGBA", True), _mix_socket(n_add_morph, "A", "RGBA"))
    links.new(n_in.outputs["Morph Color Add"], _mix_socket(n_add_morph, "B", "RGBA"))

    n_sph_mul = _new_mix_rgba(nodes, "MULTIPLY", (-240, 260))
    links.new(n_in.outputs["Sphere Factor"], _mix_socket(n_sph_mul, "Factor", "VALUE"))
    links.new(_mix_socket(n_add_morph, "Result", "RGBA", True), _mix_socket(n_sph_mul, "A", "RGBA"))
    links.new(n_in.outputs["Sphere Color"], _mix_socket(n_sph_mul, "B", "RGBA"))

    n_sph_add = _new_mix_rgba(nodes, "ADD", (-240, 80))
    links.new(n_in.outputs["Sphere Factor"], _mix_socket(n_sph_add, "Factor", "VALUE"))
    links.new(_mix_socket(n_add_morph, "Result", "RGBA", True), _mix_socket(n_sph_add, "A", "RGBA"))
    links.new(n_in.outputs["Sphere Color"], _mix_socket(n_sph_add, "B", "RGBA"))

    n_sph_pick = _new_mix_rgba(nodes, "MIX", (-60, 200))
    links.new(n_in.outputs["Sphere Is Add"], _mix_socket(n_sph_pick, "Factor", "VALUE"))
    links.new(_mix_socket(n_sph_mul, "Result", "RGBA", True), _mix_socket(n_sph_pick, "A", "RGBA"))
    links.new(_mix_socket(n_sph_add, "Result", "RGBA", True), _mix_socket(n_sph_pick, "B", "RGBA"))

    n_diff = nodes.new("ShaderNodeBsdfDiffuse")
    n_diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    n_diff.location = (-600, -180)

    n_s2rgb = nodes.new("ShaderNodeShaderToRGB")
    n_s2rgb.location = (-420, -180)
    links.new(n_diff.outputs["BSDF"], n_s2rgb.inputs["Shader"])

    n_bw = nodes.new("ShaderNodeRGBToBW")
    n_bw.location = (-240, -180)
    links.new(n_s2rgb.outputs["Color"], n_bw.inputs["Color"])

    n_sub = _new_math(nodes, "SUBTRACT", (-240, -340))
    links.new(n_in.outputs["Shadow Shift"], n_sub.inputs[0])
    links.new(n_in.outputs["Shadow Softness"], n_sub.inputs[1])

    n_add = _new_math(nodes, "ADD", (-240, -480))
    links.new(n_in.outputs["Shadow Shift"], n_add.inputs[0])
    links.new(n_in.outputs["Shadow Softness"], n_add.inputs[1])

    n_map = _new_map_range(nodes, "SMOOTHSTEP", (-60, -220), clamp=True)
    links.new(n_bw.outputs["Val"], n_map.inputs["Value"])
    links.new(n_sub.outputs["Value"], n_map.inputs["From Min"])
    links.new(n_add.outputs["Value"], n_map.inputs["From Max"])

    n_shadow_col = _new_mix_rgba(nodes, "MULTIPLY", (120, 40), factor=1.0)
    links.new(_mix_socket(n_sph_pick, "Result", "RGBA", True), _mix_socket(n_shadow_col, "A", "RGBA"))
    links.new(n_in.outputs["Shadow Color"], _mix_socket(n_shadow_col, "B", "RGBA"))

    n_cel = _new_mix_rgba(nodes, "MIX", (300, 120))
    links.new(n_map.outputs["Result"], _mix_socket(n_cel, "Factor", "VALUE"))
    links.new(_mix_socket(n_shadow_col, "Result", "RGBA", True), _mix_socket(n_cel, "A", "RGBA"))
    links.new(_mix_socket(n_sph_pick, "Result", "RGBA", True), _mix_socket(n_cel, "B", "RGBA"))

    n_lw = nodes.new("ShaderNodeLayerWeight")
    n_lw.inputs["Blend"].default_value = 0.25
    n_lw.location = (-60, -480)

    n_rim_pow = _new_math(nodes, "POWER", (120, -560), v1=3.0)
    links.new(n_lw.outputs["Facing"], n_rim_pow.inputs[0])

    n_rim_str = _new_math(nodes, "MULTIPLY", (300, -420))
    links.new(n_rim_pow.outputs["Value"], n_rim_str.inputs[0])
    links.new(n_in.outputs["Rim Strength"], n_rim_str.inputs[1])

    n_rim_mix = _new_mix_rgba(nodes, "ADD", (480, 120))
    _mix_socket(n_rim_mix, "B", "RGBA").default_value = (1.0, 0.98, 0.95, 1.0)
    links.new(n_rim_str.outputs["Value"], _mix_socket(n_rim_mix, "Factor", "VALUE"))
    links.new(_mix_socket(n_cel, "Result", "RGBA", True), _mix_socket(n_rim_mix, "A", "RGBA"))

    n_emit = nodes.new("ShaderNodeEmission")
    n_emit.location = (520, -80)
    links.new(_mix_socket(n_rim_mix, "Result", "RGBA", True), n_emit.inputs["Color"])
    links.new(n_emit.outputs["Emission"], n_out.inputs["Shader"])

    return nt


def _add_sphere_uv_nodes(nodes, links, sphere_image: bpy.types.Image) -> bpy.types.ShaderNodeTexImage:
    n_geo = nodes.new("ShaderNodeNewGeometry")
    n_geo.location = (-860, -240)
    n_vt = nodes.new("ShaderNodeVectorTransform")
    n_vt.vector_type = "NORMAL"
    n_vt.convert_from = "WORLD"
    n_vt.convert_to = "CAMERA"
    n_vt.location = (-680, -240)
    links.new(n_geo.outputs["Normal"], n_vt.inputs["Vector"])

    n_map = nodes.new("ShaderNodeMapping")
    n_map.inputs["Location"].default_value = (0.5, 0.5, 0.0)
    n_map.inputs["Scale"].default_value = (0.5, 0.5, 0.0)
    n_map.location = (-500, -240)
    links.new(n_vt.outputs["Vector"], n_map.inputs["Vector"])

    n_sph = nodes.new("ShaderNodeTexImage")
    n_sph.name = "MMD_Sphere_Tex"
    n_sph.image = sphere_image
    n_sph.extension = "CLIP"
    n_sph.location = (-300, -260)
    links.new(n_map.outputs["Vector"], n_sph.inputs["Vector"])
    return n_sph


def _find_upstream_image(socket: bpy.types.NodeSocket | None, max_depth: int = 6) -> bpy.types.Image | None:
    """Recursively search upstream from a socket for a ShaderNodeTexImage."""
    if socket is None or not socket.is_linked:
        return None
    visited: set[int] = set()
    stack: list[tuple[bpy.types.Node, int]] = [(socket.links[0].from_node, 0)]
    while stack:
        node, depth = stack.pop()
        ptr = node.as_pointer()
        if ptr in visited or depth > max_depth:
            continue
        visited.add(ptr)
        if node.type == "TEX_IMAGE" and getattr(node, "image", None) is not None:
            return node.image
        if node.name in ("MMD_Sphere_Tex", "MMD_Normal_Tex", "mmd_sphere_tex", "mmd_toon_tex"):
            continue
        # Follow color/image-bearing inputs in priority order
        for inp in node.inputs:
            if inp.is_linked and inp.type in ("RGBA", "VECTOR", "SHADER", "VALUE"):
                if inp.name in ("Factor", "Fac", "Alpha", "Mask"):
                    continue
                for lk in inp.links:
                    stack.append((lk.from_node, depth + 1))
    return None


def _socket_uses_attribute(socket: bpy.types.NodeSocket | None, attr_name: str, max_depth: int = 4) -> bool:
    if socket is None or not socket.is_linked:
        return False
    visited: set[int] = set()
    stack: list[tuple[bpy.types.Node, int]] = [(socket.links[0].from_node, 0)]
    while stack:
        node, depth = stack.pop()
        ptr = node.as_pointer()
        if ptr in visited or depth > max_depth:
            continue
        visited.add(ptr)
        if node.type == "ATTRIBUTE" and getattr(node, "attribute_name", "") == attr_name:
            return True
        for inp in node.inputs:
            if inp.is_linked:
                for lk in inp.links:
                    stack.append((lk.from_node, depth + 1))
    return False


def _has_upstream_node_type(socket: bpy.types.NodeSocket | None, node_type: str, op: str | None = None, max_depth: int = 5) -> bool:
    if socket is None or not socket.is_linked:
        return False
    visited: set[int] = set()
    stack: list[tuple[bpy.types.Node, int]] = [(socket.links[0].from_node, 0)]
    while stack:
        node, depth = stack.pop()
        ptr = node.as_pointer()
        if ptr in visited or depth > max_depth:
            continue
        visited.add(ptr)
        if node.type == node_type and (op is None or getattr(node, "operation", None) == op):
            return True
        for inp in node.inputs:
            if inp.is_linked:
                for lk in inp.links:
                    stack.append((lk.from_node, depth + 1))
    return False


def _has_morph_driver_nodes(mat: bpy.types.Material) -> bool:
    if not mat.use_nodes or mat.node_tree is None:
        return False
    nodes = mat.node_tree.nodes
    if "MMD_Morph_AlphaMul" in nodes or "MMD_Morph_ColorAdd" in nodes:
        return True
    ad = mat.node_tree.animation_data
    if ad is not None and ad.drivers:
        for fc in ad.drivers:
            dp = fc.data_path or ""
            if "MMD_Morph_AlphaMul" in dp or "MMD_Morph_ColorAdd" in dp:
                return True
    return False


def extract_material_shader_data(mat: bpy.types.Material) -> dict[str, Any]:
    """Extract reusable texture, color, alpha, sphere, normal, and morph metadata from ANY material."""
    diffuse_image: bpy.types.Image | None = None
    sphere_image: bpy.types.Image | None = None
    sphere_mode: int = 0
    normal_image: bpy.types.Image | None = None
    normal_strength: float = 1.0
    base_color: tuple[float, float, float, float] = tuple(float(c) for c in mat.diffuse_color)  # type: ignore[assignment]
    if len(base_color) != 4:
        base_color = (1.0, 1.0, 1.0, 1.0)
    is_double_sided = bool(mat.get("mmd_is_double_sided", not mat.use_backface_culling))
    shininess = float(mat.get("mmd_shininess", 10.0))
    use_tint_attr = False
    is_morph_target = _has_morph_driver_nodes(mat)
    uv_layer_name = "UVMap"
    alpha_class: str | None = str(mat["mmd_alpha_class"]) if "mmd_alpha_class" in mat else None

    if mat.use_nodes and mat.node_tree is not None:
        nt = mat.node_tree
        nodes = nt.nodes

        # UV layer
        n_uv = nodes.get("UVMap") or next((n for n in nodes if n.type == "UVMAP"), None)
        if n_uv is not None and getattr(n_uv, "uv_map", ""):
            uv_layer_name = n_uv.uv_map

        # Explicit MMD Lite / legacy mmd_tools named nodes
        n_base = nodes.get("MMD_Base_Tex") or nodes.get("mmd_base_tex")
        if n_base is not None and n_base.type == "TEX_IMAGE" and n_base.image is not None:
            diffuse_image = n_base.image

        n_sph = nodes.get("MMD_Sphere_Tex") or nodes.get("mmd_sphere_tex")
        if n_sph is not None and n_sph.type == "TEX_IMAGE" and n_sph.image is not None:
            sphere_image = n_sph.image

        n_nrm = nodes.get("MMD_Normal_Tex")
        if n_nrm is not None and n_nrm.type == "TEX_IMAGE" and n_nrm.image is not None:
            normal_image = n_nrm.image

        n_nmap = nodes.get("MMD_Normal_Map") or next((n for n in nodes if n.type == "NORMAL_MAP"), None)
        if n_nmap is not None:
            if "Strength" in n_nmap.inputs:
                normal_strength = float(n_nmap.inputs["Strength"].default_value)
            if normal_image is None and "Color" in n_nmap.inputs:
                normal_image = _find_upstream_image(n_nmap.inputs["Color"])

        # Detect MMD Lite shader groups (ANIME_LIGHTING / EEVEE_TOON)
        n_mmd_grp = next(
            (
                n for n in nodes
                if n.type == "GROUP" and n.node_tree is not None
                and n.node_tree.name in (ANIME_LIGHTING_GROUP_NAME, TOON_GROUP_NAME)
            ),
            None,
        )
        # Detect legacy blender_mmd_tools shader node
        n_legacy_mmd = nodes.get("mmd_shader")
        # Detect Principled / Diffuse / Emission / Toon
        n_princ = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        n_out = next((n for n in nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None) or next(
            (n for n in nodes if n.type == "OUTPUT_MATERIAL"), None
        )

        if n_mmd_grp is not None:
            bc_in = n_mmd_grp.inputs.get("Base Color")
            tint_in = n_mmd_grp.inputs.get("Tint")
            if diffuse_image is None and bc_in is not None:
                diffuse_image = _find_upstream_image(bc_in)
            if diffuse_image is None and bc_in is not None and not bc_in.is_linked:
                v = bc_in.default_value
                base_color = (float(v[0]), float(v[1]), float(v[2]), float(base_color[3]))
            elif tint_in is not None and not tint_in.is_linked:
                v = tint_in.default_value
                base_color = (float(v[0]), float(v[1]), float(v[2]), float(base_color[3]))
            if tint_in is not None:
                use_tint_attr = _socket_uses_attribute(tint_in, "mmd_diffuse_tint")
            sph_in = n_mmd_grp.inputs.get("Sphere Color")
            sf_in = n_mmd_grp.inputs.get("Sphere Factor")
            sa_in = n_mmd_grp.inputs.get("Sphere Is Add")
            if sphere_image is None and sph_in is not None:
                sphere_image = _find_upstream_image(sph_in)
            if sphere_image is not None and sf_in is not None and float(sf_in.default_value) > 0.01:
                is_add = sa_in is not None and float(sa_in.default_value) > 0.5
                sphere_mode = 2 if is_add else 1
            n_in = n_mmd_grp.inputs.get("Normal")
            if normal_image is None and n_in is not None:
                nm_up = n_in.links[0].from_node if n_in.is_linked else None
                if nm_up is not None and nm_up.type == "NORMAL_MAP":
                    normal_strength = float(nm_up.inputs["Strength"].default_value)
                    normal_image = _find_upstream_image(nm_up.inputs["Color"])
                else:
                    normal_image = _find_upstream_image(n_in)

        elif n_legacy_mmd is not None:
            dc_in = n_legacy_mmd.inputs.get("Diffuse Color")
            al_in = n_legacy_mmd.inputs.get("Alpha")
            sh_in = n_legacy_mmd.inputs.get("Shininess")
            bt_in = n_legacy_mmd.inputs.get("Base Tex")
            st_in = n_legacy_mmd.inputs.get("Sphere Tex")
            sf_in = n_legacy_mmd.inputs.get("Sphere Tex Fac")
            if diffuse_image is None and bt_in is not None:
                diffuse_image = _find_upstream_image(bt_in)
            if sphere_image is None and st_in is not None:
                sphere_image = _find_upstream_image(st_in)
            if sphere_image is not None:
                sph_fac = float(sf_in.default_value) if sf_in is not None else 1.0
                if sph_fac > 0.01:
                    # Check mmd_sphere_tex / node group naming for additive (.spa) hint
                    sp_path = (sphere_image.filepath or sphere_image.name).lower()
                    sphere_mode = 2 if sp_path.endswith(".spa") else 1
            if dc_in is not None and not dc_in.is_linked:
                v = dc_in.default_value
                a_val = float(al_in.default_value) if (al_in is not None and not al_in.is_linked) else float(base_color[3])
                base_color = (float(v[0]), float(v[1]), float(v[2]), a_val)
            if sh_in is not None and not sh_in.is_linked:
                shininess = float(sh_in.default_value)
            if alpha_class is None:
                a_val = float(base_color[3])
                if al_in is not None and al_in.is_linked:
                    alpha_class = alpha_analyzer.classify_alpha(diffuse_image, a_val)
                elif a_val < 0.99:
                    alpha_class = "TRANSLUCENT"

        elif n_princ is not None:
            bc_in = n_princ.inputs.get("Base Color")
            al_in = n_princ.inputs.get("Alpha")
            rg_in = n_princ.inputs.get("Roughness")
            nm_in = n_princ.inputs.get("Normal")
            if bc_in is not None:
                if diffuse_image is None:
                    diffuse_image = _find_upstream_image(bc_in)
                if not bc_in.is_linked:
                    v = bc_in.default_value
                    base_color = (float(v[0]), float(v[1]), float(v[2]), float(base_color[3]))
                use_tint_attr = _socket_uses_attribute(bc_in, "mmd_diffuse_tint")
            if al_in is not None and not al_in.is_linked:
                base_color = (base_color[0], base_color[1], base_color[2], float(al_in.default_value))
            if rg_in is not None and not rg_in.is_linked:
                rough = float(rg_in.default_value)
                shininess = max(1.0, min(60.0, (1.0 - rough) * 80.0))
            if normal_image is None and nm_in is not None and nm_in.is_linked:
                nm_up = nm_in.links[0].from_node
                if nm_up.type == "NORMAL_MAP":
                    normal_strength = float(nm_up.inputs["Strength"].default_value)
                    normal_image = _find_upstream_image(nm_up.inputs["Color"])
                else:
                    normal_image = _find_upstream_image(nm_in)
            if alpha_class is None and al_in is not None:
                if al_in.is_linked:
                    if _has_upstream_node_type(al_in, "MATH", "GREATER_THAN"):
                        alpha_class = "CUTOUT"
                    elif getattr(mat, "surface_render_method", "") == "BLENDED":
                        alpha_class = "TRANSLUCENT"
                    else:
                        alpha_class = alpha_analyzer.classify_alpha(diffuse_image, float(base_color[3]))
                elif float(al_in.default_value) < 0.99:
                    alpha_class = "TRANSLUCENT"

        else:
            # Generic fallback: trace from active Material Output for any image & base color
            if n_out is not None and n_out.inputs["Surface"].is_linked:
                surf_sock = n_out.inputs["Surface"]
                if diffuse_image is None:
                    diffuse_image = _find_upstream_image(surf_sock)
                # Inspect simple Diffuse / Emission / Toon shader color
                from_n = surf_sock.links[0].from_node
                if from_n.type in ("BSDF_DIFFUSE", "EMISSION", "BSDF_TOON"):
                    cin = from_n.inputs.get("Color")
                    if cin is not None and not cin.is_linked:
                        v = cin.default_value
                        base_color = (float(v[0]), float(v[1]), float(v[2]), float(base_color[3]))
                elif from_n.type == "MIX_SHADER":
                    # Check if transparent mix implies cutout/translucent
                    has_transp = any(
                        inp.is_linked and inp.links[0].from_node.type == "BSDF_TRANSPARENT"
                        for inp in from_n.inputs
                    )
                    if has_transp and alpha_class is None:
                        fac_in = from_n.inputs.get("Fac")
                        if _has_upstream_node_type(fac_in, "MATH", "GREATER_THAN"):
                            alpha_class = "CUTOUT"
                        elif getattr(mat, "surface_render_method", "") == "BLENDED":
                            alpha_class = "TRANSLUCENT"
                        else:
                            alpha_class = alpha_analyzer.classify_alpha(diffuse_image, float(base_color[3]))

        # Final fallback for diffuse image: first non-sphere/non-normal image node
        if diffuse_image is None:
            for n in nodes:
                if n.type == "TEX_IMAGE" and n.image is not None:
                    if n.name in ("MMD_Sphere_Tex", "MMD_Normal_Tex", "mmd_sphere_tex", "mmd_toon_tex"):
                        continue
                    if n.image == sphere_image or n.image == normal_image:
                        continue
                    diffuse_image = n.image
                    break

        # Detect alpha_class if still unset and a MixShader with Transparent BSDF is wired to output
        if alpha_class is None and n_out is not None and n_out.inputs["Surface"].is_linked:
            s_node = n_out.inputs["Surface"].links[0].from_node
            if s_node.type == "MIX_SHADER":
                has_transp = any(
                    inp.is_linked and inp.links[0].from_node.type == "BSDF_TRANSPARENT"
                    for inp in s_node.inputs
                )
                if has_transp:
                    fac_in = s_node.inputs.get("Fac")
                    if _has_upstream_node_type(fac_in, "MATH", "GREATER_THAN"):
                        alpha_class = "CUTOUT"
                    elif getattr(mat, "surface_render_method", "") == "BLENDED":
                        alpha_class = "TRANSLUCENT"
                    else:
                        alpha_class = alpha_analyzer.classify_alpha(diffuse_image, float(base_color[3]))

    if alpha_class is None:
        if float(base_color[3]) < 0.99:
            alpha_class = "TRANSLUCENT"
        else:
            alpha_class = "OPAQUE"

    return {
        "diffuse_image": diffuse_image,
        "base_color": base_color,
        "alpha_class": alpha_class,
        "is_double_sided": is_double_sided,
        "use_tint_attr": use_tint_attr,
        "sphere_image": sphere_image,
        "sphere_mode": sphere_mode,
        "shininess": shininess,
        "normal_image": normal_image,
        "normal_strength": normal_strength,
        "is_morph_target": is_morph_target,
        "uv_layer_name": uv_layer_name,
    }


def _clear_nodes_preserving_drivers(nt: bpy.types.ShaderNodeTree) -> dict[str, bpy.types.ShaderNode]:
    """Remove all nodes except Face Rig driver target nodes, unlinking their sockets."""
    kept: dict[str, bpy.types.ShaderNode] = {}
    to_remove: list[bpy.types.ShaderNode] = []
    for node in list(nt.nodes):
        if node.name in _DRIVER_NODE_NAMES:
            kept[node.name] = node
        else:
            to_remove.append(node)
    for lk in list(nt.links):
        nt.links.remove(lk)
    for node in to_remove:
        nt.nodes.remove(node)
    return kept


def _connect_alpha_mix(
    nodes,
    links,
    shader_out,
    n_out,
    alpha_class: str,
    n_tex,
    base_color,
    alpha_clip_threshold: float,
    n_morph_alpha,
) -> None:
    """Wrap shader_out with Transparent BSDF + Mix Shader for CUTOUT/TRANSLUCENT/morph targets."""
    n_transp = nodes.new("ShaderNodeBsdfTransparent")
    n_transp.location = (320, -160)
    n_mix = nodes.new("ShaderNodeMixShader")
    n_mix.location = (520, 40)
    links.new(n_transp.outputs["BSDF"], n_mix.inputs[1])
    links.new(shader_out, n_mix.inputs[2])

    if alpha_class == "CUTOUT" and n_tex is not None:
        n_gt = _new_math(nodes, "GREATER_THAN", (120, -240), v1=float(alpha_clip_threshold))
        links.new(n_tex.outputs["Alpha"], n_gt.inputs[0])
        fac_out = n_gt.outputs["Value"]
    elif n_tex is not None:
        n_amul = _new_math(nodes, "MULTIPLY", (120, -240), v1=float(base_color[3]))
        links.new(n_tex.outputs["Alpha"], n_amul.inputs[0])
        fac_out = n_amul.outputs["Value"]
    else:
        fac_out = None
        n_mix.inputs["Fac"].default_value = float(base_color[3])

    if n_morph_alpha is not None:
        if fac_out is not None:
            nm = _new_math(nodes, "MULTIPLY", (320, -300))
            links.new(fac_out, nm.inputs[0])
            links.new(n_morph_alpha.outputs[0], nm.inputs[1])
            links.new(nm.outputs["Value"], n_mix.inputs["Fac"])
        else:
            nm = _new_math(nodes, "MULTIPLY", (320, -300), v0=float(base_color[3]))
            links.new(n_morph_alpha.outputs[0], nm.inputs[1])
            links.new(nm.outputs["Value"], n_mix.inputs["Fac"])
    elif fac_out is not None:
        links.new(fac_out, n_mix.inputs["Fac"])

    links.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])


def build_material_shader(
    mat: bpy.types.Material,
    preset: str,
    diffuse_image: bpy.types.Image | None,
    base_color: tuple[float, float, float, float],
    alpha_class: str,
    is_double_sided: bool,
    use_tint_attr: bool = False,
    sphere_image: bpy.types.Image | None = None,
    sphere_mode: int = 0,
    shininess: float = 10.0,
    alpha_clip_threshold: float = 0.5,
    translucent_render_method: str = "BLENDED",
    is_morph_target: bool = False,
    uv_layer_name: str = "UVMap",
    normal_image: bpy.types.Image | None = None,
    normal_strength: float = 1.0,
    preserve_driver_nodes: bool = False,
) -> None:
    """Build an optimized shader node tree enforcing strict alpha separation."""
    if preset == "ANIME_LIGHTING" and not has_material_lighting_nodes():
        logger.warning("Blender 5.3 Material Lighting nodes unavailable; falling back to EEVEE_TOON for '%s'", mat.name)
        preset = "EEVEE_TOON"

    mat.use_nodes = True
    mat.use_backface_culling = not bool(is_double_sided)
    mat.diffuse_color = base_color

    if alpha_class in ("OPAQUE", "CUTOUT"):
        _set_surface_render_method(mat, "DITHERED")
    else:
        _set_surface_render_method(mat, translucent_render_method)
    if hasattr(mat, "use_transparency_overlap"):
        mat.use_transparency_overlap = False

    mat["mmd_alpha_class"] = alpha_class
    mat["mmd_is_double_sided"] = bool(is_double_sided)
    mat["mmd_shininess"] = float(shininess)
    mat["mmd_shader_preset"] = preset

    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links

    kept_nodes: dict[str, bpy.types.ShaderNode] = {}
    if preserve_driver_nodes:
        kept_nodes = _clear_nodes_preserving_drivers(nt)
    else:
        nodes.clear()

    n_out = nodes.new("ShaderNodeOutputMaterial")
    n_out.location = (740, 0)

    # Optional UV Mapping node (reused when preserving Face Rig UVMorph drivers)
    n_uv = nodes.new("ShaderNodeUVMap")
    n_uv.uv_map = uv_layer_name
    n_uv.location = (-920, 220)

    n_uv_map = kept_nodes.get("MMD_UV_Offset")
    if n_uv_map is None:
        n_uv_map = nodes.new("ShaderNodeMapping")
        n_uv_map.name = "MMD_UV_Offset"
    n_uv_map.location = (-720, 220)
    links.new(n_uv.outputs["UV"], n_uv_map.inputs["Vector"])

    # Diffuse texture
    n_tex = None
    if diffuse_image is not None:
        n_tex = nodes.new("ShaderNodeTexImage")
        n_tex.name = "MMD_Base_Tex"
        n_tex.image = diffuse_image
        n_tex.location = (-460, 240)
        links.new(n_uv_map.outputs["Vector"], n_tex.inputs["Vector"])

    # Optional Normal Map
    n_nmap = None
    if normal_image is not None:
        n_nrm_tex = nodes.new("ShaderNodeTexImage")
        n_nrm_tex.name = "MMD_Normal_Tex"
        n_nrm_tex.image = normal_image
        n_nrm_tex.location = (-460, -480)
        links.new(n_uv_map.outputs["Vector"], n_nrm_tex.inputs["Vector"])

        n_nmap = nodes.new("ShaderNodeNormalMap")
        n_nmap.name = "MMD_Normal_Map"
        n_nmap.inputs["Strength"].default_value = float(normal_strength)
        n_nmap.location = (-160, -480)
        links.new(n_nrm_tex.outputs["Color"], n_nmap.inputs["Color"])

    # Per-face/corner tint attribute for merged materials
    n_tint = None
    if use_tint_attr:
        n_tint = nodes.new("ShaderNodeAttribute")
        n_tint.attribute_name = "mmd_diffuse_tint"
        n_tint.location = (-460, -20)

    # Morph driver control nodes (created for morph targets or reused if preserved)
    n_morph_alpha = kept_nodes.get("MMD_Morph_AlphaMul")
    n_morph_add = kept_nodes.get("MMD_Morph_ColorAdd")
    if is_morph_target:
        if n_morph_alpha is None:
            n_morph_alpha = nodes.new("ShaderNodeValue")
            n_morph_alpha.name = "MMD_Morph_AlphaMul"
            n_morph_alpha.outputs[0].default_value = 1.0
        n_morph_alpha.location = (-160, -680)
        if n_morph_add is None:
            n_morph_add = nodes.new("ShaderNodeRGB")
            n_morph_add.name = "MMD_Morph_ColorAdd"
            n_morph_add.outputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
        n_morph_add.location = (-160, -820)

    if preset == "PRINCIPLED":
        n_bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        n_bsdf.location = (220, 120)
        rough = max(0.15, min(0.95, 1.0 - min(float(shininess), 60.0) / 80.0))
        n_bsdf.inputs["Roughness"].default_value = rough
        if "Specular IOR Level" in n_bsdf.inputs:
            n_bsdf.inputs["Specular IOR Level"].default_value = 0.25

        if n_tex is not None and n_tint is not None:
            n_mul = _new_mix_rgba(nodes, "MULTIPLY", (-80, 180), factor=1.0)
            links.new(n_tex.outputs["Color"], _mix_socket(n_mul, "A", "RGBA"))
            links.new(n_tint.outputs["Color"], _mix_socket(n_mul, "B", "RGBA"))
            links.new(_mix_socket(n_mul, "Result", "RGBA", True), n_bsdf.inputs["Base Color"])
        elif n_tex is not None:
            links.new(n_tex.outputs["Color"], n_bsdf.inputs["Base Color"])
        elif n_tint is not None:
            links.new(n_tint.outputs["Color"], n_bsdf.inputs["Base Color"])
        else:
            n_bsdf.inputs["Base Color"].default_value = base_color

        if n_nmap is not None:
            links.new(n_nmap.outputs["Normal"], n_bsdf.inputs["Normal"])

        # STRICT ALPHA PERFORMANCE: disconnect Alpha entirely for OPAQUE!
        if alpha_class == "OPAQUE" and not is_morph_target:
            links.new(n_bsdf.outputs["BSDF"], n_out.inputs["Surface"])
        elif alpha_class == "CUTOUT":
            if n_tex is not None:
                n_gt = _new_math(nodes, "GREATER_THAN", (-60, -140), v1=float(alpha_clip_threshold))
                links.new(n_tex.outputs["Alpha"], n_gt.inputs[0])
                alpha_out = n_gt.outputs["Value"]
                if n_morph_alpha is not None:
                    nm = _new_math(nodes, "MULTIPLY", (60, -240))
                    links.new(alpha_out, nm.inputs[0])
                    links.new(n_morph_alpha.outputs[0], nm.inputs[1])
                    alpha_out = nm.outputs["Value"]
                links.new(alpha_out, n_bsdf.inputs["Alpha"])
            links.new(n_bsdf.outputs["BSDF"], n_out.inputs["Surface"])
        else:
            alpha_src = n_tex.outputs["Alpha"] if n_tex is not None else None
            if alpha_src is not None:
                n_amul = _new_math(nodes, "MULTIPLY", (-60, -160), v1=float(base_color[3]))
                links.new(alpha_src, n_amul.inputs[0])
                a_out = n_amul.outputs["Value"]
                if n_morph_alpha is not None:
                    nm = _new_math(nodes, "MULTIPLY", (60, -260))
                    links.new(a_out, nm.inputs[0])
                    links.new(n_morph_alpha.outputs[0], nm.inputs[1])
                    a_out = nm.outputs["Value"]
                links.new(a_out, n_bsdf.inputs["Alpha"])
            elif n_morph_alpha is not None:
                nm = _new_math(nodes, "MULTIPLY", (60, -260), v0=float(base_color[3]))
                links.new(n_morph_alpha.outputs[0], nm.inputs[1])
                links.new(nm.outputs["Value"], n_bsdf.inputs["Alpha"])
            else:
                n_bsdf.inputs["Alpha"].default_value = float(base_color[3])
            links.new(n_bsdf.outputs["BSDF"], n_out.inputs["Surface"])
        if n_tex is not None:
            nodes.active = n_tex
        return

    if preset == "ANIME_LIGHTING":
        ng = _ensure_anime_lighting_group()
        n_grp = nodes.new("ShaderNodeGroup")
        n_grp.node_tree = ng
        n_grp.location = (120, 140)

        # Apply smart role-based anime defaults
        tex_name = diffuse_image.name if diffuse_image is not None else ""
        overrides = _infer_anime_role_overrides(mat.name, tex_name)
        for sock_name, val in overrides.items():
            if sock_name in n_grp.inputs:
                n_grp.inputs[sock_name].default_value = val

        if n_tex is not None:
            links.new(n_tex.outputs["Color"], n_grp.inputs["Base Color"])
        else:
            n_grp.inputs["Base Color"].default_value = base_color

        if n_tint is not None:
            links.new(n_tint.outputs["Color"], n_grp.inputs["Tint"])
        else:
            n_grp.inputs["Tint"].default_value = (1.0, 1.0, 1.0, 1.0) if n_tex is None else (
                base_color[0], base_color[1], base_color[2], 1.0
            )

        if sphere_image is not None and sphere_mode in (1, 2):
            n_sph = _add_sphere_uv_nodes(nodes, links, sphere_image)
            links.new(n_sph.outputs["Color"], n_grp.inputs["Sphere Color"])
            n_grp.inputs["Sphere Factor"].default_value = 0.35 if sphere_mode == 2 else 0.45
            n_grp.inputs["Sphere Is Add"].default_value = 1.0 if sphere_mode == 2 else 0.0

        if n_morph_add is not None:
            links.new(n_morph_add.outputs[0], n_grp.inputs["Morph Color Add"])

        if n_nmap is not None:
            links.new(n_nmap.outputs["Normal"], n_grp.inputs["Normal"])

        # STRICT ALPHA PERFORMANCE: zero Transparent BSDF on non-morph OPAQUE!
        if alpha_class == "OPAQUE" and not is_morph_target:
            links.new(n_grp.outputs["Shader"], n_out.inputs["Surface"])
        else:
            _connect_alpha_mix(
                nodes, links, n_grp.outputs["Shader"], n_out,
                alpha_class, n_tex, base_color, alpha_clip_threshold, n_morph_alpha,
            )

        if n_tex is not None:
            nodes.active = n_tex
        return

    # Legacy: EEVEE_TOON using shared node group
    toon_nt = _ensure_toon_group()
    n_grp = nodes.new("ShaderNodeGroup")
    n_grp.node_tree = toon_nt
    n_grp.location = (120, 120)

    if n_tex is not None:
        links.new(n_tex.outputs["Color"], n_grp.inputs["Base Color"])
    else:
        n_grp.inputs["Base Color"].default_value = base_color

    if n_tint is not None:
        links.new(n_tint.outputs["Color"], n_grp.inputs["Tint"])
    else:
        n_grp.inputs["Tint"].default_value = (1.0, 1.0, 1.0, 1.0) if n_tex is None else (
            base_color[0], base_color[1], base_color[2], 1.0
        )

    if sphere_image is not None and sphere_mode in (1, 2):
        n_sph = _add_sphere_uv_nodes(nodes, links, sphere_image)
        links.new(n_sph.outputs["Color"], n_grp.inputs["Sphere Color"])
        n_grp.inputs["Sphere Factor"].default_value = 0.35 if sphere_mode == 2 else 0.45
        n_grp.inputs["Sphere Is Add"].default_value = 1.0 if sphere_mode == 2 else 0.0

    if n_morph_add is not None:
        links.new(n_morph_add.outputs[0], n_grp.inputs["Morph Color Add"])

    if alpha_class == "OPAQUE" and not is_morph_target:
        links.new(n_grp.outputs["Shader"], n_out.inputs["Surface"])
    else:
        _connect_alpha_mix(
            nodes, links, n_grp.outputs["Shader"], n_out,
            alpha_class, n_tex, base_color, alpha_clip_threshold, n_morph_alpha,
        )

    if n_tex is not None:
        nodes.active = n_tex


def convert_existing_material_shader(
    mat: bpy.types.Material,
    preset: str = "ANIME_LIGHTING",
    alpha_clip_threshold: float = 0.5,
    translucent_render_method: str = "BLENDED",
) -> bool:
    """Convert any existing material shader in-place while preserving textures, alpha, culling, and drivers."""
    if mat is None:
        return False
    data = extract_material_shader_data(mat)
    build_material_shader(
        mat=mat,
        preset=preset,
        diffuse_image=data["diffuse_image"],
        base_color=data["base_color"],
        alpha_class=data["alpha_class"],
        is_double_sided=data["is_double_sided"],
        use_tint_attr=data["use_tint_attr"],
        sphere_image=data["sphere_image"],
        sphere_mode=data["sphere_mode"],
        shininess=data["shininess"],
        alpha_clip_threshold=alpha_clip_threshold,
        translucent_render_method=translucent_render_method,
        is_morph_target=data["is_morph_target"],
        uv_layer_name=data["uv_layer_name"],
        normal_image=data["normal_image"],
        normal_strength=data["normal_strength"],
        preserve_driver_nodes=True,
    )
    return True
