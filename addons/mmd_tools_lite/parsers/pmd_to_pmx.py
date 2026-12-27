"""Pure-Python adapter converting parsed PMD models into unified pmx.Model objects."""

from __future__ import annotations

import copy
import math
import os
import re

from . import pmd, pmx


def _vec_sub_norm(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    ln = math.sqrt(dx * dx + dy * dy + dz * dz)
    if ln < 1e-8:
        return (0.0, 1.0, 0.0)
    return (dx / ln, dy / ln, dz / ln)


def _vec_add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def import_pmd_to_pmx(filepath: str) -> pmx.Model:
    pmd_model = pmd.load(filepath)
    pmx_model = pmx.Model()
    pmx_model.filepath = filepath
    pmx_model.header = pmx.Header()
    pmx_model.name = pmd_model.name
    pmx_model.name_e = pmd_model.name_e
    pmx_model.comment = pmd_model.comment
    pmx_model.comment_e = pmd_model.comment_e

    for v in pmd_model.vertices:
        pv = pmx.Vertex()
        pv.co = v.position
        pv.normal = v.normal
        pv.uv = v.uv
        pv.additional_uvs = []
        pv.edge_scale = 1.0 if v.enable_edge == 0 else 0.0
        w = pmx.BoneWeight()
        if v.bones[0] != v.bones[1]:
            w.type = pmx.BoneWeight.BDEF2
            w.bones = list(v.bones)
            w.weights = [float(v.weight) / 100.0]
        else:
            w.type = pmx.BoneWeight.BDEF1
            w.bones = [v.bones[0]]
            w.weights = [1.0]
        pv.weight = w
        pmx_model.vertices.append(pv)

    pmx_model.faces = list(pmd_model.faces)

    knee_bones: set[int] = set()
    for i, bone in enumerate(pmd_model.bones):
        pb = pmx.Bone()
        pb.name = bone.name
        pb.name_e = bone.name_e
        pb.location = bone.position
        pb.parent = bone.parent
        pb.displayConnection = bone.tail_bone if (bone.type not in (8, 9) and bone.tail_bone > 0) else -1
        pb.isIK = False
        if bone.type == 0:
            pb.isMovable = False
        elif bone.type == 2:
            pb.transform_order = 1
        elif bone.type in (3, 4):
            pb.isMovable = False
        elif bone.type == 5:
            pb.transform_order = 2
            pb.isMovable = False
            pb.hasAdditionalRotate = True
            pb.additionalTransform = (bone.ik_bone, 1.0)
        elif bone.type in (6, 7):
            pb.visible = False
            pb.isMovable = False
        elif bone.type == 8:
            pb.isMovable = False
            if 0 <= bone.tail_bone < len(pmd_model.bones):
                pb.axis = _vec_sub_norm(pmd_model.bones[bone.tail_bone].position, bone.position)
        elif bone.type == 9:
            pb.visible = False
            pb.isMovable = False
            pb.hasAdditionalRotate = True
            pb.additionalTransform = (bone.tail_bone, float(bone.ik_bone) / 100.0)
        pmx_model.bones.append(pb)
        if re.search(r"ひざ$", pb.name):
            knee_bones.add(i)

    for pb in pmx_model.bones:
        if 0 <= pb.parent < len(pmx_model.bones):
            pb.transform_order = max(pb.transform_order, pmx_model.bones[pb.parent].transform_order)

    applied_ik: set[int] = set()
    for ik in pmd_model.iks:
        ik_idx = ik.bone
        if ik_idx in applied_ik:
            dup = copy.deepcopy(pmx_model.bones[ik_idx])
            dup.name += "+"
            dup.parent = ik_idx
            dup.ik_links = []
            pmx_model.bones.append(dup)
            ik_idx = len(pmx_model.bones) - 1
        pb = pmx_model.bones[ik_idx]
        pb.isIK = True
        pb.target = ik.target_bone
        pb.loopCount = ik.iterations
        pb.rotationConstraint = ik.control_weight * 4.0
        for child_idx in ik.ik_child_bones:
            link = pmx.IKLink()
            link.target = child_idx
            if child_idx in knee_bones:
                link.minimumAngle = (math.radians(-180.0), 0.0, 0.0)
                link.maximumAngle = (math.radians(-0.5), 0.0, 0.0)
            pb.ik_links.append(link)
        applied_ik.add(ik_idx)

    tex_map: dict[str, int] = {}
    toon_map: dict[str, tuple[bool, int]] = {}
    base_dir = os.path.dirname(filepath)

    def _add_tex(rel_path: str) -> int:
        if rel_path not in tex_map:
            t = pmx.Texture()
            t.path = os.path.normpath(os.path.join(base_dir, rel_path))
            pmx_model.textures.append(t)
            tex_map[rel_path] = len(pmx_model.textures) - 1
        return tex_map[rel_path]

    for i, mat in enumerate(pmd_model.materials):
        pm = pmx.Material()
        pm.name = f"Material_{i + 1}"
        pm.name_e = f"Material_{i + 1}"
        pm.diffuse = mat.diffuse
        pm.specular = mat.specular
        pm.shininess = mat.shininess
        pm.ambient = mat.ambient
        pm.is_double_sided = mat.diffuse[3] < 1.0
        pm.enabled_self_shadow_map = abs(mat.diffuse[3] - 0.98) > 1e-7
        pm.enabled_self_shadow = pm.enabled_self_shadow_map
        pm.enabled_toon_edge = mat.edge_flag != 0
        pm.enabled_drop_shadow = pm.enabled_toon_edge
        pm.edge_color = (0.0, 0.0, 0.0, 1.0)
        pm.vertex_count = mat.vertex_count
        if mat.texture_path:
            pm.texture = _add_tex(mat.texture_path)
        if mat.sphere_path:
            pm.sphere_texture = _add_tex(mat.sphere_path)
            pm.sphere_texture_mode = mat.sphere_mode
        pm.is_shared_toon_texture = False
        pm.toon_texture = -1
        if 0 <= mat.toon_index < len(pmd_model.toon_textures):
            tp = pmd_model.toon_textures[mat.toon_index]
            if tp not in toon_map:
                if re.match(r"toon(0[1-9]|10)\.bmp$", tp, re.IGNORECASE):
                    toon_map[tp] = (True, int(tp[-6:-4]) - 1)
                else:
                    toon_map[tp] = (False, _add_tex(tp))
            pm.is_shared_toon_texture, pm.toon_texture = toon_map[tp]
        pmx_model.materials.append(pm)

    base_morphs = [m for m in pmd_model.morphs if m.type == 0]
    if base_morphs:
        vertex_map = [d.index for d in base_morphs[0].data]
        for m in pmd_model.morphs:
            if m.type == 0:
                continue
            pm_morph = pmx.VertexMorph(m.name, m.name_e, m.type)
            for d in m.data:
                if 0 <= d.index < len(vertex_map):
                    off = pmx.VertexMorphOffset()
                    off.index = vertex_map[d.index]
                    off.offset = d.offset
                    pm_morph.offsets.append(off)
            pmx_model.morphs.append(pm_morph)

    for rigid in pmd_model.rigid_bodies:
        pr = pmx.Rigid()
        pr.name = rigid.name
        pr.bone = rigid.bone if rigid.bone >= 0 else None
        pr.collision_group_number = rigid.collision_group_number
        pr.collision_group_mask = rigid.collision_group_mask
        pr.type = rigid.type
        pr.size = rigid.size
        ref_idx = rigid.bone if (0 <= rigid.bone < len(pmx_model.bones)) else 0
        ref_loc = pmx_model.bones[ref_idx].location if pmx_model.bones else (0.0, 0.0, 0.0)
        pr.location = _vec_add(ref_loc, rigid.location)
        pr.rotation = rigid.rotation
        pr.mass = rigid.mass
        pr.velocity_attenuation = rigid.velocity_attenuation
        pr.rotation_attenuation = rigid.rotation_attenuation
        pr.bounce = rigid.bounce
        pr.friction = rigid.friction
        pr.mode = rigid.mode
        pmx_model.rigids.append(pr)

    for joint in pmd_model.joints:
        pj = pmx.Joint()
        pj.name = joint.name
        pj.src_rigid = joint.src_rigid
        pj.dest_rigid = joint.dest_rigid
        pj.location = joint.location
        pj.rotation = joint.rotation
        pj.minimum_location = joint.minimum_location
        pj.maximum_location = joint.maximum_location
        pj.minimum_rotation = joint.minimum_rotation
        pj.maximum_rotation = joint.maximum_rotation
        pj.spring_constant = joint.spring_constant
        pj.spring_rotation_constant = joint.spring_rotation_constant
        pmx_model.joints.append(pj)

    return pmx_model
