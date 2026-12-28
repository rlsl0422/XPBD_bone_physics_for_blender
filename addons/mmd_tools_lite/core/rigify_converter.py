"""Intelligent automated Rigify conversion preserving MMD secondary/physics bones and remapping weights."""

from __future__ import annotations

import base64
import json
import logging
import math
import zlib
from typing import Any

import addon_utils
import bpy
from mathutils import Vector

from . import physics_data
from .skeleton_classifier import SkeletonClassification, classify_skeleton

logger = logging.getLogger(__name__)


def _has_rigify_ops() -> bool:
    """Return True only when Rigify operators are actually registered in bpy.types."""
    return hasattr(bpy.types, "POSE_OT_rigify_generate") and hasattr(
        bpy.types, "OBJECT_OT_armature_human_metarig_add"
    )


def ensure_rigify_enabled() -> bool:
    """Ensure Rigify addon/extension is enabled in Blender."""
    if _has_rigify_ops():
        return True
    candidates = ["rigify"]
    for mod in addon_utils.modules():
        mn = getattr(mod, "__name__", "")
        if "rigify" in mn.lower() and mn not in candidates:
            candidates.append(mn)
    for mod_name in candidates:
        try:
            addon_utils.enable(mod_name, default_set=True, persistent=False)
            if _has_rigify_ops():
                return True
        except Exception:
            continue
    return _has_rigify_ops()


def _compute_mesh_foot_heel(
    mesh_obj: bpy.types.Object,
    foot_bone_names: set[str],
    foot_head: Vector,
    toe_head: Vector,
) -> tuple[Vector, Vector]:
    """Infer heel.02.L/R head & tail from actual foot-weighted mesh vertices."""
    vg_idxs = {g.index for g in mesh_obj.vertex_groups if g.name in foot_bone_names}
    pts: list[Vector] = []
    if vg_idxs:
        for v in mesh_obj.data.vertices:
            for g in v.groups:
                if g.group in vg_idxs and g.weight > 0.2:
                    pts.append(mesh_obj.matrix_world @ v.co)
                    break

    if pts:
        min_z = min(p.z for p in pts)
        max_y = max(p.y for p in pts)
        min_x = min(p.x for p in pts)
        max_x = max(p.x for p in pts)
        # Keep heel width realistic
        cx = foot_head.x
        half_w = max(0.025, min(0.07, (max_x - min_x) * 0.45))
        heel_y = max(foot_head.y + 0.02, min(max_y, foot_head.y + 0.10))
        if foot_head.x >= 0:
            return (Vector((cx - half_w, heel_y, min_z)), Vector((cx + half_w, heel_y, min_z)))
        return (Vector((cx + half_w, heel_y, min_z)), Vector((cx - half_w, heel_y, min_z)))

    # Fallback based on ankle/toe geometry
    sign = 1.0 if foot_head.x >= 0 else -1.0
    foot_len = max(0.08, (toe_head - foot_head).length)
    min_z = max(0.0, toe_head.z - 0.02)
    heel_y = foot_head.y + foot_len * 0.35
    hw = foot_len * 0.22
    return (
        Vector((foot_head.x - sign * hw, heel_y, min_z)),
        Vector((foot_head.x + sign * hw, heel_y, min_z)),
    )


def _compute_head_top(
    mesh_obj: bpy.types.Object,
    head_bone_name: str,
    head_pos: Vector,
    neck_pos: Vector,
) -> Vector:
    vg = mesh_obj.vertex_groups.get(head_bone_name)
    if vg is not None:
        max_z = -1e9
        for v in mesh_obj.data.vertices:
            for g in v.groups:
                if g.group == vg.index and g.weight > 0.3:
                    vz = v.co.z
                    if vz > max_z:
                        max_z = vz
                    break
        if max_z > head_pos.z + 0.05:
            return Vector((head_pos.x, head_pos.y, max_z))
    neck_h = max(0.06, (head_pos - neck_pos).length)
    return head_pos + Vector((0.0, 0.0, neck_h * 2.2))


def _ensure_pole_bend(a: Vector, b: Vector, c: Vector, bend_dir: Vector, min_offset: float = 0.008) -> Vector:
    """Push mid-joint b slightly along bend_dir if joints (a, b, c) are nearly collinear."""
    ac = c - a
    if ac.length < 1e-5:
        return b
    ac_u = ac.normalized()
    proj = a + ac_u * (b - a).dot(ac_u)
    off = b - proj
    b_dir = bend_dir.normalized()
    if off.dot(b_dir) < min_offset:
        return proj + b_dir * min_offset
    return b


_PALM_MAP: tuple[tuple[str, str], ...] = (
    ("f_index", "palm.01"),
    ("f_middle", "palm.02"),
    ("f_ring", "palm.03"),
    ("f_pinky", "palm.04"),
)


def compute_hand_palm_normal(side: str, finger_pts: dict[str, Vector]) -> Vector:
    """Compute anatomical palm-inward normal (+Z curl target for Rigify super_finger) for a hand."""
    p_idx1 = finger_pts.get("f_index.01")
    p_pnk1 = finger_pts.get("f_pinky.01")
    p_rng1 = finger_pts.get("f_ring.01")
    p_mid1 = finger_pts.get("f_middle.01")
    p_mid2 = finger_pts.get("f_middle.02")

    p_front = p_idx1 if p_idx1 is not None else p_mid1
    p_back = p_pnk1 if p_pnk1 is not None else p_rng1
    v_along: Vector | None = None
    for a_k, b_k in (("f_middle.01", "f_middle.02"), ("f_index.01", "f_index.02"), ("f_ring.01", "f_ring.02"), ("f_pinky.01", "f_pinky.02")):
        pa, pb = finger_pts.get(a_k), finger_pts.get(b_k)
        if pa is not None and pb is not None and (pb - pa).length > 1e-4:
            v_along = (pb - pa).normalized()
            break

    if p_front is not None and p_back is not None and v_along is not None:
        v_across = p_front - p_back
        if v_across.length > 1e-4:
            n = v_along.cross(v_across) if side == ".L" else v_across.cross(v_along)
            if n.length > 1e-5:
                return n.normalized()

    return Vector((0.0, 0.0, -1.0))


def compute_thumb_curl_dir(finger_pts: dict[str, Vector], palm_normal: Vector) -> Vector:
    """Compute thumb inward curl direction (+Z target) curling across palm like stock Rigify."""
    t1 = finger_pts.get("thumb.01")
    target = finger_pts.get("f_pinky.01") or finger_pts.get("f_ring.01") or finger_pts.get("f_middle.01")
    if t1 is not None and target is not None and (target - t1).length > 1e-4:
        across = (target - t1).normalized()
        vec = across * 0.85 + palm_normal * 0.45
        if vec.length > 1e-5:
            return vec.normalized()
    return (Vector((0.0, 0.85, 0.0)) + palm_normal * 0.52).normalized()


def _capture_finger_source_snapshot(
    arm_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    cls: SkeletonClassification,
) -> str:
    """Capture compact zlib+base64 snapshot of original PMX finger chains and vertex weights for lossless shifting."""
    if not cls.finger_chains:
        return ""

    orig_bones = arm_obj.data.bones
    vg_by_name = {g.name: g.index for g in mesh_obj.vertex_groups}
    needed_vg_idxs: dict[int, str] = {}
    for info in cls.finger_chains.values():
        for bn in info.get("chain", []):
            vi = vg_by_name.get(bn)
            if vi is not None:
                needed_vg_idxs[vi] = bn

    weights_by_bone: dict[str, list[list[float | int]]] = {bn: [] for bn in needed_vg_idxs.values()}
    if needed_vg_idxs:
        for v in mesh_obj.data.vertices:
            vidx = v.index
            for g in v.groups:
                bname = needed_vg_idxs.get(g.group)
                if bname is not None and g.weight > 1e-4:
                    weights_by_bone[bname].append([vidx, round(float(g.weight), 4)])

    snapshot: dict[str, Any] = {}
    for fkey, info in cls.finger_chains.items():
        chain_names = list(info.get("chain", []))
        tip_name = info.get("tip")
        chain_items: list[dict[str, Any]] = []
        for bn in chain_names:
            ob = orig_bones.get(bn)
            if ob is None:
                continue
            chain_items.append(
                {
                    "name": bn,
                    "head": [round(float(x), 6) for x in ob.head_local],
                    "tail": [round(float(x), 6) for x in ob.tail_local],
                    "weights": weights_by_bone.get(bn, []),
                }
            )
        tip_pos = None
        if tip_name and tip_name in orig_bones:
            tb = orig_bones[tip_name]
            tip_pos = [round(float(x), 6) for x in tb.head_local]
        if len(chain_items) >= 2:
            snapshot[fkey] = {
                "window_start": int(info.get("window_start", 0)),
                "palm_slot": info.get("palm_slot"),
                "tip_pos": tip_pos,
                "chain": chain_items,
            }

    if not snapshot:
        return ""
    raw = json.dumps(snapshot, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=6)).decode("ascii")


def _remove_bone_subtree(edit_bones, root_name: str) -> None:
    root = edit_bones.get(root_name)
    if root is None:
        return
    to_remove = []
    stack = [root]
    while stack:
        cur = stack.pop()
        to_remove.append(cur)
        stack.extend(list(cur.children))
    for eb in reversed(to_remove):
        edit_bones.remove(eb)


def _create_fitted_metarig(
    context: bpy.types.Context,
    arm_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    cls: SkeletonClassification,
    model_name: str,
) -> bpy.types.Object:
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.armature_human_metarig_add()
    meta_obj = context.active_object
    meta_obj.name = f"{model_name}_Metarig"
    meta_obj.location = arm_obj.location.copy()
    meta_obj.rotation_euler = arm_obj.rotation_euler.copy()
    meta_obj.scale = arm_obj.scale.copy()

    mmd_bones = arm_obj.data.bones

    def _head(slot: str, default: Vector | None = None) -> Vector:
        bn = cls.core_slots.get(slot)
        if bn and bn in mmd_bones:
            return mmd_bones[bn].head_local.copy()
        return default.copy() if default is not None else Vector((0.0, 0.0, 0.0))

    def _tail(slot: str, default: Vector | None = None) -> Vector:
        bn = cls.core_slots.get(slot)
        if bn and bn in mmd_bones:
            return mmd_bones[bn].tail_local.copy()
        return default.copy() if default is not None else Vector((0.0, 0.0, 0.1))

    bpy.ops.object.mode_set(mode="EDIT")
    ebs = meta_obj.data.edit_bones
    try:
        # Remove built-in Rigify face bones (we generate our own morph-driven Hybrid Face Rig!)
        _remove_bone_subtree(ebs, "face")
        # Remove Rigify breasts when the model already has physics breast bones
        if cls.has_physics_breasts:
            _remove_bone_subtree(ebs, "breast.L")
            _remove_bone_subtree(ebs, "breast.R")

        # --- Spine (always pointing UPWARD from pelvis/thigh midpoint to head top) ---
        th_l = _head("thigh.L", Vector((0.08, 0.0, 0.85)))
        th_r = _head("thigh.R", Vector((-0.08, 0.0, 0.85)))
        pelvis_base = (th_l + th_r) * 0.5
        spine_h = _head("spine", pelvis_base + Vector((0.0, 0.0, 0.12)))
        if spine_h.z <= pelvis_base.z + 0.02:
            pelvis_base.z = spine_h.z - 0.10
        chest_h = _head("chest", spine_h.lerp(_head("neck", spine_h + Vector((0.0, 0.0, 0.3))), 0.4))
        neck_h = _head("neck", chest_h + Vector((0.0, 0.0, 0.22)))
        upper_chest_h = (
            _head("upper_chest")
            if ("upper_chest" in cls.core_slots and cls.core_slots["upper_chest"] != cls.core_slots.get("chest"))
            else chest_h.lerp(neck_h, 0.52)
        )
        head_h = _head("head", neck_h + Vector((0.0, 0.0, 0.08)))
        neck_mid = neck_h.lerp(head_h, 0.5)
        if "head_tip" in cls.core_slots:
            head_top = _head("head_tip")
            if head_top.z < head_h.z + 0.08:
                head_top = _compute_head_top(mesh_obj, cls.core_slots.get("head", ""), head_h, neck_h)
        else:
            head_top = _compute_head_top(mesh_obj, cls.core_slots.get("head", ""), head_h, neck_h)

        spine_pts = [
            ("spine", pelvis_base, spine_h),
            ("spine.001", spine_h, chest_h),
            ("spine.002", chest_h, upper_chest_h),
            ("spine.003", upper_chest_h, neck_h),
            ("spine.004", neck_h, neck_mid),
            ("spine.005", neck_mid, head_h),
            ("spine.006", head_h, head_top),
        ]
        for bname, h, t in spine_pts:
            eb = ebs.get(bname)
            if eb is not None:
                eb.head = h
                eb.tail = t if (t - h).length > 0.005 else (h + Vector((0.0, 0.0, 0.04)))
                eb.roll = 0.0

        # Ensure pelvis bone exists nicely aligned
        for pn in ("pelvis.L", "pelvis.R"):
            peb = ebs.get(pn)
            if peb is not None:
                sx = 1.0 if pn.endswith(".L") else -1.0
                peb.head = pelvis_base.copy()
                peb.tail = pelvis_base + Vector((sx * abs(th_l.x - th_r.x) * 0.65, -0.02, 0.08))

        # --- Arms & Legs ---
        for sd in (".L", ".R"):
            sh_slot, ua_slot, fa_slot, ha_slot = f"shoulder{sd}", f"upper_arm{sd}", f"forearm{sd}", f"hand{sd}"
            if ua_slot in cls.core_slots and fa_slot in cls.core_slots and ha_slot in cls.core_slots:
                ua_h = _head(ua_slot)
                fa_h = _head(fa_slot)
                ha_h = _head(ha_slot)
                fa_h = _ensure_pole_bend(ua_h, fa_h, ha_h, Vector((0.0, 1.0, 0.0)), min_offset=0.008)
                ha_t = _tail(ha_slot)
                fa_dir = (ha_h - fa_h).normalized() if (ha_h - fa_h).length > 1e-4 else Vector((1.0 if sd == ".L" else -1.0, 0.0, 0.0))
                if (ha_t - ha_h).length < 0.02 or (ha_t - ha_h).normalized().dot(fa_dir) < 0.25:
                    mid1_slot = f"f_middle.01{sd}"
                    if mid1_slot in cls.core_slots and (_head(mid1_slot) - ha_h).length >= 0.02:
                        ha_t = _head(mid1_slot)
                    else:
                        ha_t = ha_h + fa_dir * 0.06
                if sh_slot in cls.core_slots:
                    sh_h = _head(sh_slot)
                    ebs[f"shoulder{sd}"].head = sh_h
                    ebs[f"shoulder{sd}"].tail = ua_h
                ebs[f"upper_arm{sd}"].head = ua_h
                ebs[f"upper_arm{sd}"].tail = fa_h
                ebs[f"forearm{sd}"].head = fa_h
                ebs[f"forearm{sd}"].tail = ha_h
                ebs[f"hand{sd}"].head = ha_h
                ebs[f"hand{sd}"].tail = ha_t

            th_slot, sn_slot, ft_slot, to_slot = f"thigh{sd}", f"shin{sd}", f"foot{sd}", f"toe{sd}"
            if th_slot in cls.core_slots and sn_slot in cls.core_slots and ft_slot in cls.core_slots:
                th_h = _head(th_slot)
                sn_h = _head(sn_slot)
                ft_h = _head(ft_slot)
                sn_h = _ensure_pole_bend(th_h, sn_h, ft_h, Vector((0.0, -1.0, 0.0)), min_offset=0.008)
                if to_slot in cls.core_slots:
                    to_h = _head(to_slot)
                else:
                    to_h = ft_h + Vector((0.0, -0.10, -ft_h.z + 0.01))
                to_dir = to_h - ft_h
                to_dir.z = 0.0
                if to_dir.length < 0.01:
                    to_dir = Vector((0.0, -1.0, 0.0))
                to_t = to_h + to_dir.normalized() * 0.05

                ebs[f"thigh{sd}"].head = th_h
                ebs[f"thigh{sd}"].tail = sn_h
                ebs[f"shin{sd}"].head = sn_h
                ebs[f"shin{sd}"].tail = ft_h
                ebs[f"foot{sd}"].head = ft_h
                ebs[f"foot{sd}"].tail = to_h
                ebs[f"toe{sd}"].head = to_h
                ebs[f"toe{sd}"].tail = to_t

                heel_eb = ebs.get(f"heel.02{sd}")
                if heel_eb is not None:
                    fnames = {cls.core_slots.get(ft_slot, ""), cls.core_slots.get(to_slot, "")}
                    hh, ht = _compute_mesh_foot_heel(mesh_obj, fnames, ft_h, to_h)
                    heel_eb.head = hh
                    heel_eb.tail = ht

            # --- Fingers & Palms ---
            hand_pts: dict[str, Vector] = {}
            for fn in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky"):
                for si in ("01", "02"):
                    sl = f"{fn}.{si}{sd}"
                    if sl in cls.core_slots:
                        hand_pts[f"{fn}.{si}"] = _head(sl)
            palm_normal = compute_hand_palm_normal(sd, hand_pts)
            thumb_curl_dir = compute_thumb_curl_dir(hand_pts, palm_normal)

            for fn in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky"):
                s1, s2, s3 = f"{fn}.01{sd}", f"{fn}.02{sd}", f"{fn}.03{sd}"
                if s1 not in cls.core_slots or s2 not in cls.core_slots:
                    continue
                p1 = _head(s1)
                p2 = _head(s2)
                tip_bn = cls.finger_chains.get(f"{fn}{sd}", {}).get("tip")
                if s3 in cls.core_slots:
                    p3 = _head(s3)
                    seg2_len = max(0.008, (p3 - p2).length)
                    prev_dir = (p3 - p2).normalized() if (p3 - p2).length > 1e-5 else Vector((0.0, 0.0, 0.0))

                    def _p4_ok(cand: Vector) -> bool:
                        v = cand - p3
                        if v.length < 0.006:
                            return False
                        return prev_dir.length < 1e-5 or v.normalized().dot(prev_dir) >= 0.35

                    p4 = _tail(s3)
                    s3_bn = cls.core_slots[s3]
                    has_exp = bool(mmd_bones[s3_bn].get("mmd_has_explicit_tail", True)) if s3_bn in mmd_bones else True
                    if (not has_exp or not _p4_ok(p4)) and tip_bn and tip_bn in mmd_bones:
                        tp = mmd_bones[tip_bn].head_local.copy()
                        if _p4_ok(tp):
                            p4 = tp
                    if not _p4_ok(p4):
                        # Fit terminal tip length along prev_dir from weighted mesh vertices
                        fitted = False
                        if prev_dir.length > 1e-5 and mesh_obj is not None:
                            vg3 = mesh_obj.vertex_groups.get(s3_bn)
                            if vg3 is not None:
                                gi = vg3.index
                                projs = []
                                for v in mesh_obj.data.vertices:
                                    if any(g.group == gi and g.weight > 0.25 for g in v.groups):
                                        d = (v.co - p3).dot(prev_dir)
                                        if d > 0.003:
                                            projs.append(d)
                                if len(projs) >= 4:
                                    projs.sort()
                                    p95 = projs[min(len(projs) - 1, int(len(projs) * 0.95))]
                                    est = min(max(p95, seg2_len * 0.45), seg2_len * 1.5)
                                    p4 = p3 + prev_dir * est
                                    fitted = True
                        if not fitted:
                            fb_dir = prev_dir if prev_dir.length > 1e-5 else Vector((1.0 if sd == ".L" else -1.0, 0.0, 0.0))
                            p4 = p3 + fb_dir * max(0.012, seg2_len * 0.78)
                else:
                    p3 = _tail(s2)
                    if tip_bn and tip_bn in mmd_bones:
                        tp = mmd_bones[tip_bn].head_local.copy()
                        if (tp - p2).length >= 0.008:
                            p3 = tp
                    p4 = p3 + (p3 - p2).normalized() * max(0.012, (p3 - p2).length * 0.75)

                curl_z = thumb_curl_dir if fn == "thumb" else palm_normal
                for eb_n, bh, bt in (
                    (s1, p1, p2),
                    (s2, p2, p3),
                    (s3, p3, p4),
                ):
                    feb = ebs.get(eb_n)
                    if feb is not None:
                        feb.head = bh
                        feb.tail = bt if (bt - bh).length > 0.002 else (bh + Vector((0.0, -0.01, 0.0)))
                        # Rigify super_finger curls +Y toward +Z on +X rotation -> +Z must point INTO the palm!
                        try:
                            feb.align_roll(curl_z)
                        except Exception:
                            pass

            for fn, palm_prefix in _PALM_MAP:
                peb = ebs.get(f"{palm_prefix}{sd}")
                s1 = f"{fn}.01{sd}"
                pslot = f"{palm_prefix}{sd}"
                if peb is not None and s1 in cls.core_slots and ha_slot in cls.core_slots:
                    p_tail = _head(s1)
                    if pslot in cls.core_slots and (p_tail - _head(pslot)).length > 0.005:
                        peb.head = _head(pslot)
                    else:
                        peb.head = _head(ha_slot).lerp(p_tail, 0.35)
                    peb.tail = p_tail
                    try:
                        peb.align_roll(palm_normal)
                    except Exception:
                        pass

    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    # Configure Rigify pose bone parameters for Blender 5.x
    pbs = meta_obj.pose.bones
    for bn in ("upper_arm.L", "upper_arm.R", "thigh.L", "thigh.R"):
        pb = pbs.get(bn)
        if pb is not None and hasattr(pb, "rigify_parameters"):
            if hasattr(pb.rigify_parameters, "segments"):
                pb.rigify_parameters.segments = 2
            if hasattr(pb.rigify_parameters, "rotation_axis"):
                try:
                    pb.rigify_parameters.rotation_axis = "automatic"
                except Exception:
                    pass
    for sd in (".L", ".R"):
        for fn in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky"):
            pb = pbs.get(f"{fn}.01{sd}")
            if pb is not None and hasattr(pb, "rigify_parameters"):
                if hasattr(pb.rigify_parameters, "primary_rotation_axis"):
                    try:
                        pb.rigify_parameters.primary_rotation_axis = "X"
                    except Exception:
                        pass

    return meta_obj


def _attach_secondary_and_eye_bones(
    context: bpy.types.Context,
    rig_obj: bpy.types.Object,
    orig_arm_obj: bpy.types.Object,
    cls: SkeletonClassification,
) -> dict[str, str]:
    """Copy preserved physics/secondary bones and eyes into the generated Rigify rig."""
    orig_bones = orig_arm_obj.data.bones
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    rig_obj.select_set(True)
    context.view_layer.objects.active = rig_obj

    bpy.ops.object.mode_set(mode="EDIT")
    ebs = rig_obj.data.edit_bones
    bone_remap: dict[str, str] = {}
    bones_by_collection: dict[str, list[str]] = {}

    try:
        # 1. Preserve Eye bones as DEF-eye.L / DEF-eye.R under DEF-spine.006 (canonical -Y forward, roll=0)
        head_parent = ebs.get("DEF-spine.006") or ebs.get("ORG-spine.006")
        created_eye_ebs: dict[str, bpy.types.EditBone] = {}
        for eye_key, orig_name in cls.eye_bones.items():
            ob = orig_bones.get(orig_name)
            if ob is None:
                continue
            sd = ".L" if eye_key.endswith(".L") else ".R"
            target_name = f"DEF-eye{sd}"
            neb = ebs.new(target_name)
            neb.head = ob.head_local.copy()
            neb.tail = neb.head + Vector((0.0, -0.04, 0.0))
            neb.roll = 0.0
            neb.use_deform = True
            if head_parent is not None:
                neb.parent = head_parent
                neb.use_connect = False
            created_eye_ebs[sd] = neb
            bone_remap[orig_name] = neb.name
            bones_by_collection.setdefault("Face - Eyes", []).append(neb.name)

        # 1b. Preserve Eye_Return counter-rotation bones as DEF-eye_return.L/R under DEF-eye.L/R
        for er_key, (orig_name, _add_fac) in cls.eye_return_bones.items():
            ob = orig_bones.get(orig_name)
            if ob is None:
                continue
            sd = ".L" if er_key.endswith(".L") else ".R"
            neb = ebs.new(f"DEF-eye_return{sd}")
            neb.head = ob.head_local.copy()
            neb.tail = neb.head + Vector((0.0, -0.03, 0.0))
            neb.roll = 0.0
            neb.use_deform = True
            parent_eye = created_eye_ebs.get(sd) or head_parent
            if parent_eye is not None:
                neb.parent = parent_eye
                neb.use_connect = False
            bone_remap[orig_name] = neb.name
            bones_by_collection.setdefault("Face - Eyes", []).append(neb.name)

        # 2. Create all preserved PHYSICS_SECONDARY bones
        created_phys: dict[str, bpy.types.EditBone] = {}
        for bn, grp in cls.physics_bones.items():
            ob = orig_bones.get(bn)
            if ob is None:
                continue
            neb = ebs.new(bn)
            neb.head = ob.head_local.copy()
            neb.tail = ob.tail_local.copy()
            if neb.length < 0.002:
                neb.tail = neb.head + Vector((0.0, 0.0, -0.02))
            # Match original roll from matrix_local
            try:
                neb.align_roll(ob.matrix_local.to_3x3().col[2])
            except Exception:
                pass
            neb.use_deform = True
            neb["mmd_name_j"] = ob.get("mmd_name_j", "")
            neb["mmd_phys_group"] = grp
            neb["mmd_visible"] = bool(ob.get("mmd_visible", True))
            if "mmd_vert_count" in ob:
                neb["mmd_vert_count"] = int(ob["mmd_vert_count"])
            if ob.get("mmd_add_rot_bone"):
                neb["mmd_add_rot_bone"] = ob.get("mmd_add_rot_bone", "")
                neb["mmd_add_rot_fac"] = float(ob.get("mmd_add_rot_fac", 1.0))
            created_phys[bn] = neb
            bone_remap[bn] = neb.name
            bones_by_collection.setdefault(f"Physics - {grp}", []).append(neb.name)

        # 3. Parent preserved physics bones (either internal chain parent or DEF-* anchor)
        for bn, neb in created_phys.items():
            ob = orig_bones[bn]
            orig_parent = ob.parent.name if ob.parent else ""
            if orig_parent in created_phys:
                neb.parent = created_phys[orig_parent]
                neb.use_connect = False
            else:
                anchor_name = cls.secondary_anchors.get(bn, "DEF-spine")
                anchor = ebs.get(anchor_name) or ebs.get("DEF-spine") or ebs.get("root")
                if anchor is not None:
                    neb.parent = anchor
                    neb.use_connect = False
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    # Apply native LOCAL counter-rotation constraints on DEF-eye_return.L/R
    for er_key, (_orig_name, add_fac) in cls.eye_return_bones.items():
        sd = ".L" if er_key.endswith(".L") else ".R"
        er_pb = rig_obj.pose.bones.get(f"DEF-eye_return{sd}")
        if er_pb is None or f"DEF-eye{sd}" not in rig_obj.data.bones:
            continue
        for old_c in [c for c in er_pb.constraints if c.name == "MMD_EyeReturn_CounterRot"]:
            er_pb.constraints.remove(old_c)
        cr = er_pb.constraints.new("COPY_ROTATION")
        cr.name = "MMD_EyeReturn_CounterRot"
        cr.target = rig_obj
        cr.subtarget = f"DEF-eye{sd}"
        cr.target_space = "LOCAL"
        cr.owner_space = "LOCAL"
        cr.use_x = cr.use_y = cr.use_z = True
        cr.invert_x = cr.invert_y = cr.invert_z = True
        cr.influence = min(0.95, max(0.0, abs(float(add_fac))))

    # Sync physics metadata, hide invisible 0-vert proxy drivers, and wire proxy COPY_ROTATION constraints
    phys_set = set(created_phys.keys())
    for bn in phys_set:
        ob = orig_bones.get(bn)
        nb = rig_obj.data.bones.get(bn)
        pb = rig_obj.pose.bones.get(bn)
        if ob is None or nb is None:
            continue
        is_vis = bool(ob.get("mmd_visible", True))
        vc = int(ob["mmd_vert_count"]) if "mmd_vert_count" in ob else 1
        nb["mmd_visible"] = is_vis
        if "mmd_vert_count" in ob:
            nb["mmd_vert_count"] = vc
        src_bn = ob.get("mmd_add_rot_bone", "") or ""
        add_fac = float(ob.get("mmd_add_rot_fac", 0.0) or 0.0)
        if src_bn:
            nb["mmd_add_rot_bone"] = src_bn
            nb["mmd_add_rot_fac"] = add_fac
        if pb is not None:
            # Hide invisible 0-vert proxy driver bones (e.g. EarPhys_01..03.L/R) in Object/Pose mode
            if (not is_vis) and vc == 0:
                pb.hide = True
            # Wire visible driven bones (e.g. Ear_01..03.L/R) to follow proxy physics bone rotation
            if src_bn and src_bn in phys_set and src_bn != bn and abs(add_fac) > 1e-4:
                for old_c in [c for c in pb.constraints if c.name == "MMD_ProxyPhysics_CopyRot"]:
                    pb.constraints.remove(old_c)
                cr = pb.constraints.new("COPY_ROTATION")
                cr.name = "MMD_ProxyPhysics_CopyRot"
                cr.target = rig_obj
                cr.subtarget = src_bn
                cr.target_space = "LOCAL"
                cr.owner_space = "LOCAL"
                cr.mix_mode = "ADD"
                cr.use_x = cr.use_y = cr.use_z = True
                if add_fac < 0.0:
                    cr.invert_x = cr.invert_y = cr.invert_z = True
                cr.influence = min(1.0, max(0.0, abs(add_fac)))

    # Organize preserved bones into Blender 5.x Bone Collections
    if hasattr(rig_obj.data, "collections"):
        for col_name, bnames in bones_by_collection.items():
            col = rig_obj.data.collections.get(col_name) or rig_obj.data.collections.new(col_name)
            for bn in bnames:
                b = rig_obj.data.bones.get(bn)
                if b is not None:
                    col.assign(b)
            col.is_visible = True

    return bone_remap


def _remap_mesh_weights(
    mesh_obj: bpy.types.Object,
    rig_obj: bpy.types.Object,
    weight_merge_plan: dict[str, list[tuple[str, float]]],
    eye_remap: dict[str, str],
) -> None:
    """Remap/merge MMD vertex groups onto Rigify DEF-* bones while preserving physics groups 1:1."""
    old_vgs = {g.index: g.name for g in mesh_obj.vertex_groups}
    rig_bone_names = {b.name for b in rig_obj.data.bones}

    # Accumulate merged weights: target_group -> {vert_idx: weight_sum}
    merged: dict[str, dict[int, float]] = {}

    for v in mesh_obj.data.vertices:
        vi = v.index
        for g in v.groups:
            w = float(g.weight)
            if w <= 1e-6:
                continue
            gname = old_vgs.get(g.group, "")
            if not gname or gname == "mmd_edge_scale":
                continue
            targets = weight_merge_plan.get(gname)
            if targets:
                for tgt_name, factor in targets:
                    if tgt_name in eye_remap:
                        tgt_name = eye_remap[tgt_name]
                    if tgt_name not in rig_bone_names:
                        # Fallback if e.g. Rigify didn't create .001
                        base_fb = tgt_name.replace(".001", "")
                        if base_fb in rig_bone_names:
                            tgt_name = base_fb
                        elif "DEF-spine" in rig_bone_names:
                            tgt_name = "DEF-spine"
                    d = merged.setdefault(tgt_name, {})
                    d[vi] = d.get(vi, 0.0) + w * float(factor)
            elif gname in rig_bone_names:
                d = merged.setdefault(gname, {})
                d[vi] = d.get(vi, 0.0) + w

    mesh_obj.vertex_groups.clear()

    for tgt_name, vmap in merged.items():
        if not vmap:
            continue
        vg = mesh_obj.vertex_groups.new(name=tgt_name)
        buckets: dict[float, list[int]] = {}
        for vi, wval in vmap.items():
            wc = round(max(0.0, min(1.0, wval)), 4)
            if wc > 1e-4:
                buckets.setdefault(wc, []).append(vi)
        for wc, vlist in buckets.items():
            vg.add(vlist, wc, "REPLACE")


def convert_to_rigify(
    context: bpy.types.Context,
    arm_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    keep_metarig: bool = False,
    keep_original_armature: bool = False,
) -> tuple[bpy.types.Object, SkeletonClassification]:
    """Convert an imported MMD Lite armature & mesh into a unified Rigify rig."""
    if not ensure_rigify_enabled():
        raise RuntimeError(
            "Rigify add-on is not enabled or unavailable in this Blender installation. Enable Rigify in Preferences > Add-ons."
        )

    # Collect bones_info for pure-Python classifier
    bones_info: list[dict[str, Any]] = []
    bone_parents: dict[str, str | None] = {}
    for b in arm_obj.data.bones:
        pname = b.parent.name if b.parent else None
        bone_parents[b.name] = pname
        bones_info.append(
            {
                "name": b.name,
                "mmd_name_j": b.get("mmd_name_j", ""),
                "mmd_role": b.get("mmd_role", ""),
                "mmd_visible": bool(b.get("mmd_visible", True)),
                "mmd_is_ik": bool(b.get("mmd_is_ik", False)),
                "mmd_is_tip": bool(b.get("mmd_is_tip", False)),
                "mmd_vert_count": int(b["mmd_vert_count"]) if "mmd_vert_count" in b else None,
                "mmd_add_rot_bone": b.get("mmd_add_rot_bone", ""),
                "mmd_add_rot_fac": float(b.get("mmd_add_rot_fac", 0.0)),
                "mmd_add_loc_bone": b.get("mmd_add_loc_bone", ""),
                "parent": pname,
                "head": tuple(b.head_local),
                "tail": tuple(b.tail_local),
            }
        )

    phys_dict = json.loads(arm_obj.mmd_lite.physics_json or "{}")
    cls = classify_skeleton(bones_info, phys_dict)

    model_name = arm_obj.name.replace("_Rig", "")
    meta_obj = _create_fitted_metarig(context, arm_obj, mesh_obj, cls, model_name)

    # Generate Rigify rig
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    meta_obj.select_set(True)
    context.view_layer.objects.active = meta_obj

    before_objs = set(bpy.data.objects)
    gen_res = bpy.ops.pose.rigify_generate()
    if "FINISHED" not in gen_res:
        raise RuntimeError(f"bpy.ops.pose.rigify_generate() failed: {gen_res}")

    rig_obj = context.active_object
    if rig_obj is None or rig_obj == meta_obj or rig_obj.type != "ARMATURE":
        new_arms = [o for o in bpy.data.objects if o not in before_objs and o.type == "ARMATURE"]
        if not new_arms:
            raise RuntimeError("Rigify did not create a generated Armature object")
        rig_obj = new_arms[0]
    rig_obj.name = f"{model_name}_Rigify"

    # Disable IK limb stretching so arms/legs preserve MMD proportions
    for pb in rig_obj.pose.bones:
        if "IK_Stretch" in pb:
            pb["IK_Stretch"] = 0.0

    # Re-attach preserved physics bones and eyes
    eye_and_phys_remap = _attach_secondary_and_eye_bones(context, rig_obj, arm_obj, cls)

    # Build complete bone remap for physics JSON (core slots + twist/helper + preserved)
    full_bone_remap: dict[str, str] = {}
    for bname, targets in cls.weight_merge_plan.items():
        if targets:
            full_bone_remap[bname] = targets[0][0]
    full_bone_remap.update(eye_and_phys_remap)

    # Capture compact original finger chain snapshot BEFORE clearing original vertex groups
    finger_source_b64 = _capture_finger_source_snapshot(arm_obj, mesh_obj, cls)

    # Remap vertex weights on mesh
    _remap_mesh_weights(mesh_obj, rig_obj, cls.weight_merge_plan, eye_and_phys_remap)

    # Bind mesh to Rigify rig with native Dual Quaternion skinning
    mesh_obj.parent = rig_obj
    mesh_obj.matrix_parent_inverse = rig_obj.matrix_world.inverted()
    arm_mod = next((m for m in mesh_obj.modifiers if m.type == "ARMATURE"), None)
    if arm_mod is None:
        arm_mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = rig_obj
    arm_mod.use_vertex_groups = True
    arm_mod.use_deform_preserve_volume = True

    # Transfer metadata & remap physics JSON to Rigify DEF-* / preserved bones
    surviving = {b.name for b in rig_obj.data.bones}
    remapped_phys = physics_data.remap_physics_after_rigify(
        phys_dict,
        full_bone_remap,
        bone_parents,
        surviving,
        excluded_bones=cls.excluded_physics_bones,
    )
    remapped_phys_json = json.dumps(remapped_phys, ensure_ascii=False)

    # Update bone names inside BONE morphs metadata too
    morphs_meta = json.loads(arm_obj.mmd_lite.morphs_json or "[]")
    for mp in morphs_meta:
        if mp.get("type") == "BONE":
            for off in mp.get("offsets", []):
                bn = off.get("bone_name", "")
                if bn in eye_and_phys_remap:
                    off["bone_name"] = eye_and_phys_remap[bn]
                elif bn in full_bone_remap and full_bone_remap[bn] in surviving:
                    off["bone_name"] = full_bone_remap[bn]
    morphs_json = json.dumps(morphs_meta, ensure_ascii=False)

    src_meta = arm_obj.mmd_lite
    for obj in (rig_obj, mesh_obj):
        dst = obj.mmd_lite
        dst.is_mmd_lite_model = True
        dst.source_filepath = src_meta.source_filepath
        dst.model_name_j = src_meta.model_name_j
        dst.model_name_e = src_meta.model_name_e
        dst.import_scale = src_meta.import_scale
        dst.is_translated = src_meta.is_translated
        dst.is_rigified = True
        dst.has_face_rig = False
        dst.shader_preset = src_meta.shader_preset
        dst.merge_mode = src_meta.merge_mode
        dst.original_material_count = src_meta.original_material_count
        dst.optimized_material_count = src_meta.optimized_material_count
        dst.materials_json = src_meta.materials_json
        dst.morphs_json = morphs_json
        dst.physics_json = remapped_phys_json
        dst.finger_source_b64 = finger_source_b64 if obj == rig_obj else ""

    # Cleanup or hide metarig & original armature
    if keep_metarig:
        meta_obj.hide_set(True)
        meta_obj.hide_render = True
    else:
        bpy.data.objects.remove(meta_obj, do_unlink=True)

    if keep_original_armature:
        arm_obj.hide_set(True)
        arm_obj.hide_render = True
    else:
        bpy.data.objects.remove(arm_obj, do_unlink=True)

    bpy.ops.object.select_all(action="DESELECT")
    rig_obj.select_set(True)
    context.view_layer.objects.active = rig_obj
    logger.info(
        "MMD Lite Rigify conversion complete: %s (%d physics bones preserved, %d rigids remapped)",
        rig_obj.name,
        len(cls.physics_bones),
        len(remapped_phys.get("rigids", [])),
    )
    return rig_obj, cls
