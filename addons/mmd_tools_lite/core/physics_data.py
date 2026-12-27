"""Pure-Python physics extraction, layer compaction, and Rigify remapping for XPBD Bone Physics."""

from __future__ import annotations

import math
from typing import Any


def _is_finite_vec(v) -> bool:
    return all(math.isfinite(float(x)) for x in v)


def _quat_mul(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Multiply two (w, x, y, z) quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _quat_norm(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (w / n, x / n, y / n, z / n)


def euler_yxz_to_quat_wxyz(rx: float, ry: float, rz: float) -> tuple[float, float, float, float]:
    """Convert Blender YXZ Euler radians (apply Z, then X, then Y) to (w, x, y, z) quaternion."""
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    qx = (cx, sx, 0.0, 0.0)
    qy = (cy, 0.0, sy, 0.0)
    qz = (cz, 0.0, 0.0, sz)
    # Intrinsic YXZ == R_y * R_x * R_z
    return _quat_norm(_quat_mul(_quat_mul(qy, qx), qz))


# Right-multiply PMX capsule quaternion by +90 deg X so XPBD local +Y aligns with PMX Blender +Z.
_Q_X_PLUS_90: tuple[float, float, float, float] = (
    math.cos(math.pi * 0.25),
    math.sin(math.pi * 0.25),
    0.0,
    0.0,
)

_SHAPE_NAMES = {
    0: "SPHERE",
    1: "BOX",
    2: "CAPSULE",
}


def extract_from_pmx(pmx_model, bone_names: list[str], scale: float) -> dict[str, Any]:
    """Extract normalized Armature-space rigid bodies & joints from a parsed pmx.Model."""
    bone_parents: dict[str, str | None] = {}
    for idx, b in enumerate(pmx_model.bones):
        bname = bone_names[idx] if idx < len(bone_names) else b.name
        pname = bone_names[b.parent] if (0 <= b.parent < len(bone_names)) else None
        bone_parents[bname] = pname

    rigids_out: list[dict[str, Any]] = []
    for i, r in enumerate(pmx_model.rigids):
        loc_raw = r.location if _is_finite_vec(r.location) else (0.0, 0.0, 0.0)
        rot_raw = r.rotation if _is_finite_vec(r.rotation) else (0.0, 0.0, 0.0)
        size_raw = r.size if _is_finite_vec(r.size) else (0.5, 0.5, 0.5)

        pos_arm = (
            float(loc_raw[0]) * scale,
            float(loc_raw[2]) * scale,
            float(loc_raw[1]) * scale,
        )
        # Match blender_mmd_tools: rot = Vector(rot_raw).xzy * -1 with rotation_mode='YXZ'
        rot_yxz = (
            -float(rot_raw[0]),
            -float(rot_raw[2]),
            -float(rot_raw[1]),
        )
        quat_arm = euler_yxz_to_quat_wxyz(*rot_yxz)

        shape_str = _SHAPE_NAMES.get(int(r.type), "CAPSULE")
        sx = max(0.0, float(size_raw[0])) * scale
        sy = max(0.0, float(size_raw[1])) * scale
        sz = max(0.0, float(size_raw[2])) * scale

        if shape_str == "SPHERE":
            radius = max(0.002, sx)
            height = radius * 2.0
            box_size = (radius * 2.0, radius * 2.0, radius * 2.0)
            quat_xpbd = quat_arm
        elif shape_str == "BOX":
            # PMX box sizes are half-extents in Y-up; XPBD expects full extents in Blender Z-up
            bx = max(0.005, sx * 2.0)
            by = max(0.005, sz * 2.0)
            bz = max(0.005, sy * 2.0)
            box_size = (bx, by, bz)
            radius = max(0.002, min(bx, by, bz) * 0.5)
            height = bz
            quat_xpbd = quat_arm
        else:
            # CAPSULE: PMX size = (radius, cylinder_height, 0), axis = +Z in Blender
            # XPBD collider CAPSULE: axis = +Y, height = TOTAL height (cyl + 2*r)
            radius = max(0.002, sx)
            cyl_h = max(0.0, sy)
            height = cyl_h + 2.0 * radius
            box_size = (radius * 2.0, height, radius * 2.0)
            quat_xpbd = _quat_norm(_quat_mul(quat_arm, _Q_X_PLUS_90))

        bone_idx = int(r.bone) if (r.bone is not None and 0 <= r.bone < len(bone_names)) else -1
        bone_name = bone_names[bone_idx] if bone_idx >= 0 else ""

        mass = float(r.mass) if math.isfinite(float(r.mass)) and float(r.mass) > 0.0 else 0.5
        lin_damp = float(r.velocity_attenuation) if math.isfinite(float(r.velocity_attenuation)) else 0.5
        ang_damp = float(r.rotation_attenuation) if math.isfinite(float(r.rotation_attenuation)) else 0.5
        bounce = float(r.bounce) if math.isfinite(float(r.bounce)) else 0.0
        friction = float(r.friction) if math.isfinite(float(r.friction)) else 0.5

        rigids_out.append(
            {
                "index": i,
                "name_j": r.name,
                "name_e": r.name_e,
                "mode": int(r.mode),
                "shape": shape_str,
                "bone_index": bone_idx,
                "bone_name": bone_name,
                "pos_arm": list(pos_arm),
                "rot_yxz_bl": list(rot_yxz),
                "quat_arm": list(quat_arm),
                "quat_xpbd": list(quat_xpbd),
                "radius": float(radius),
                "height": float(height),
                "box_size": list(box_size),
                "mass": max(0.01, mass),
                "linear_damping": max(0.0, min(1.0, lin_damp)),
                "angular_damping": max(0.0, min(1.0, ang_damp)),
                "bounce": max(0.0, min(1.0, bounce)),
                "friction": max(0.0, min(2.0, friction)),
                "collision_group": int(max(0, min(15, r.collision_group_number))),
                "collision_mask": int(r.collision_group_mask) & 0xFFFF,
            }
        )

    def _is_ancestor(a: str, b: str, max_hops: int = 2) -> bool:
        cur = bone_parents.get(b)
        hops = 0
        while cur is not None and hops < max_hops:
            if cur == a:
                return True
            cur = bone_parents.get(cur)
            hops += 1
        return False

    joints_out: list[dict[str, Any]] = []
    for i, j in enumerate(pmx_model.joints):
        src_idx = int(j.src_rigid) if j.src_rigid is not None else -1
        dst_idx = int(j.dest_rigid) if j.dest_rigid is not None else -1
        if not (0 <= src_idx < len(rigids_out) and 0 <= dst_idx < len(rigids_out)):
            continue
        src_r = rigids_out[src_idx]
        dst_r = rigids_out[dst_idx]
        src_b = src_r["bone_name"]
        dst_b = dst_r["bone_name"]

        loc_raw = j.location if _is_finite_vec(j.location) else (0.0, 0.0, 0.0)
        rot_raw = j.rotation if _is_finite_vec(j.rotation) else (0.0, 0.0, 0.0)
        min_r = j.minimum_rotation if _is_finite_vec(j.minimum_rotation) else (0.0, 0.0, 0.0)
        max_r = j.maximum_rotation if _is_finite_vec(j.maximum_rotation) else (0.0, 0.0, 0.0)
        spr_l = j.spring_constant if _is_finite_vec(j.spring_constant) else (0.0, 0.0, 0.0)
        spr_r = j.spring_rotation_constant if _is_finite_vec(j.spring_rotation_constant) else (0.0, 0.0, 0.0)

        pos_arm = (
            float(loc_raw[0]) * scale,
            float(loc_raw[2]) * scale,
            float(loc_raw[1]) * scale,
        )
        rot_yxz = (
            -float(rot_raw[0]),
            -float(rot_raw[2]),
            -float(rot_raw[1]),
        )
        # Convert angular limits into Blender Z-up
        lim_min = (-float(max_r[0]), -float(max_r[2]), -float(max_r[1]))
        lim_max = (-float(min_r[0]), -float(min_r[2]), -float(min_r[1]))

        if src_b and dst_b and src_b != dst_b and (_is_ancestor(src_b, dst_b) or _is_ancestor(dst_b, src_b)):
            kind = "VERTICAL"
        elif src_r["mode"] in (1, 2) and dst_r["mode"] in (1, 2) and src_b != dst_b:
            kind = "CROSS"
        else:
            kind = "OTHER"

        joints_out.append(
            {
                "index": i,
                "name_j": j.name,
                "name_e": j.name_e,
                "src_rigid": src_idx,
                "dest_rigid": dst_idx,
                "src_bone": src_b,
                "dest_bone": dst_b,
                "joint_kind": kind,
                "pos_arm": list(pos_arm),
                "rot_yxz_bl": list(rot_yxz),
                "limit_rot_min": list(lim_min),
                "limit_rot_max": list(lim_max),
                "spring_loc": [float(spr_l[0]), float(spr_l[2]), float(spr_l[1])],
                "spring_rot": [float(spr_r[0]), float(spr_r[2]), float(spr_r[1])],
            }
        )

    return {
        "version": 1,
        "scale": float(scale),
        "rigids": rigids_out,
        "joints": joints_out,
    }


def _infer_group_semantic_label(members: list[dict[str, Any]], fallback_grp: int) -> str:
    if not members:
        return f"Layer_{fallback_grp}"
    all_static = all(r["mode"] == 0 for r in members)
    names = " ".join((r.get("bone_name", "") + " " + r.get("name_j", "")).lower() for r in members)
    if all_static:
        if any(k in names for k in ("guard", "skirt", "腰", "pelvis", "spine")):
            return "Body"
        return "Body"
    if any(k in names for k in ("skirt", "dress", "frill", "スカート", "フリル", "s_")):
        return "Skirt"
    if any(k in names for k in ("hair", "twin", "bang", "ponytail", "braid", "sideburn", "髪", "ヘア", "ツイン", "おさげ", "アホ毛")):
        return "Hair"
    if any(k in names for k in ("ribbon", "bow", "tie", "necktie", "リボン", "ネクタイ")):
        return "Ribbon"
    if any(k in names for k in ("breast", "bust", "oppai", "胸", "乳")):
        return "Chest"
    if any(k in names for k in ("tail", "ear", "尻尾", "耳")):
        return "TailEar"
    if any(k in names for k in ("cape", "coat", "sleeve", "mantle", "マント", "袖", "コート")):
        return "Cloth"
    return f"Phys_{fallback_grp}"


def _jaccard_mask_similarity(m1: int, m2: int) -> float:
    inter = bin(m1 & m2).count("1")
    union = bin(m1 | m2).count("1")
    if union == 0:
        return 1.0
    return inter / float(union)


def compact_collision_groups(rigids: list[dict[str, Any]], mode: str = "COMPACT_8") -> dict[str, Any]:
    """Map MMD 16 collision groups to XPBD collision layers (8 UI layers or raw 16-bit).

    Returns:
      {
        "layer_names": list[str] (len 8),
        "group_to_slot": dict[int, int],
        "rigid_layers": list[int],   # collision_layer bitmask per rigid index
        "rigid_masks": list[int],    # collision_mask bitmask per rigid index
        "active_groups": list[int],
      }
    """
    active_map: dict[int, list[dict[str, Any]]] = {}
    for r in rigids:
        g = int(max(0, min(15, r.get("collision_group", 0))))
        active_map.setdefault(g, []).append(r)

    active_groups = sorted(active_map.keys())
    if mode == "RAW_16":
        layer_names = [f"Layer {i + 1}" for i in range(8)]
        for i in range(min(8, len(active_groups))):
            g = active_groups[i]
            layer_names[i] = _infer_group_semantic_label(active_map[g], g)
        return {
            "layer_names": layer_names,
            "group_to_slot": {g: g for g in active_groups},
            "rigid_layers": [1 << int(r["collision_group"]) for r in rigids],
            "rigid_masks": [int(r["collision_mask"]) & 0xFFFF for r in rigids],
            "active_groups": active_groups,
        }

    # Build clusters of MMD groups
    clusters: list[dict[str, Any]] = []
    for g in active_groups:
        members = active_map[g]
        # Majority mask across members in the group
        rep_mask = 0
        half = len(members) / 2.0
        for bit in range(16):
            cnt = sum(1 for m in members if (m["collision_mask"] & (1 << bit)))
            if cnt >= half:
                rep_mask |= 1 << bit
        label = _infer_group_semantic_label(members, g)
        clusters.append(
            {
                "groups": [g],
                "members": list(members),
                "rep_mask": rep_mask,
                "label": label,
                "is_static": all(m["mode"] == 0 for m in members),
            }
        )

    # Greedily merge clusters until <= 8 remain
    while len(clusters) > 8:
        best_score = -1.0
        best_pair = (0, 1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                ci, cj = clusters[i], clusters[j]
                same_static = 1.0 if ci["is_static"] == cj["is_static"] else 0.0
                same_label = 0.6 if ci["label"] == cj["label"] else 0.0
                sim = _jaccard_mask_similarity(ci["rep_mask"], cj["rep_mask"])
                size_penalty = -0.05 * (len(ci["groups"]) + len(cj["groups"]))
                score = same_static * 2.0 + same_label + sim + size_penalty
                if score > best_score:
                    best_score = score
                    best_pair = (i, j)
        a, b = best_pair
        merged = {
            "groups": clusters[a]["groups"] + clusters[b]["groups"],
            "members": clusters[a]["members"] + clusters[b]["members"],
            "rep_mask": clusters[a]["rep_mask"] | clusters[b]["rep_mask"],
            "label": clusters[a]["label"] if clusters[a]["label"] == clusters[b]["label"] else f"{clusters[a]['label']}+{clusters[b]['label']}",
            "is_static": clusters[a]["is_static"] and clusters[b]["is_static"],
        }
        clusters.pop(b)
        clusters[a] = merged

    # Sort static Body clusters first so Layer 1 is Body
    clusters.sort(key=lambda c: (0 if c["is_static"] else 1, c["groups"][0]))

    group_to_slot: dict[int, int] = {}
    layer_names = [f"Layer {i + 1}" for i in range(8)]
    used_lbls: dict[str, int] = {}
    for slot, cl in enumerate(clusters):
        base_lbl = cl["label"][:14]
        cnt = used_lbls.get(base_lbl, 0) + 1
        used_lbls[base_lbl] = cnt
        layer_names[slot] = base_lbl if cnt == 1 else f"{base_lbl} {cnt}"
        for g in cl["groups"]:
            group_to_slot[g] = slot

    rigid_layers: list[int] = []
    rigid_masks: list[int] = []
    for r in rigids:
        g = int(max(0, min(15, r.get("collision_group", 0))))
        slot = group_to_slot.get(g, 0)
        rigid_layers.append(1 << slot)
        old_mask = int(r["collision_mask"]) & 0xFFFF
        new_mask = 0
        for g_other, slot_other in group_to_slot.items():
            if old_mask & (1 << g_other):
                new_mask |= 1 << slot_other
        rigid_masks.append(new_mask)

    return {
        "layer_names": layer_names,
        "group_to_slot": group_to_slot,
        "rigid_layers": rigid_layers,
        "rigid_masks": rigid_masks,
        "active_groups": active_groups,
    }


def remap_physics_after_rigify(
    physics_dict: dict[str, Any],
    bone_remap: dict[str, str],
    bone_parents: dict[str, str | None],
    surviving_bones: set[str],
    excluded_bones: set[str] | None = None,
) -> dict[str, Any]:
    """Remap rigid body and joint bone names to surviving Rigify DEF-* / preserved physics bones."""
    def _resolve_bone(bname: str) -> str:
        if not bname:
            return ""
        if bname in surviving_bones:
            return bname
        mapped = bone_remap.get(bname, "")
        if mapped and mapped in surviving_bones:
            return mapped
        # Walk up original MMD hierarchy until reaching a surviving bone or mapped DEF-* bone
        cur = bone_parents.get(bname)
        visited: set[str] = {bname}
        while cur and cur not in visited:
            visited.add(cur)
            if cur in surviving_bones:
                return cur
            m = bone_remap.get(cur, "")
            if m and m in surviving_bones:
                return m
            cur = bone_parents.get(cur)
        return ""

    excluded = excluded_bones or set()
    old_to_new_rigid_idx: dict[int, int] = {}
    new_rigids = []
    for old_i, r in enumerate(physics_dict.get("rigids", [])):
        orig_bn = r.get("bone_name", "")
        if excluded and orig_bn in excluded:
            continue
        new_bn = _resolve_bone(orig_bn)
        # Never remap dynamic Mode 1/2 rigids onto core Rigify DEF-/ORG-/MCH- bones
        if int(r.get("mode", 0)) in (1, 2):
            if not new_bn or new_bn not in surviving_bones or new_bn.startswith(("DEF-", "ORG-", "MCH-")):
                continue
        nr = dict(r)
        nr["orig_bone_name"] = orig_bn
        nr["bone_name"] = new_bn
        nr["index"] = len(new_rigids)
        old_to_new_rigid_idx[old_i] = nr["index"]
        new_rigids.append(nr)

    new_joints = []
    for j in physics_dict.get("joints", []):
        src_r = int(j.get("src_rigid", -1))
        dst_r = int(j.get("dest_rigid", -1))
        if src_r not in old_to_new_rigid_idx or dst_r not in old_to_new_rigid_idx:
            continue
        orig_sb = j.get("src_bone", "")
        orig_db = j.get("dest_bone", "")
        if excluded and (orig_sb in excluded or orig_db in excluded):
            continue
        nj = dict(j)
        nj["src_rigid"] = old_to_new_rigid_idx[src_r]
        nj["dest_rigid"] = old_to_new_rigid_idx[dst_r]
        nj["src_bone"] = _resolve_bone(orig_sb)
        nj["dest_bone"] = _resolve_bone(orig_db)
        nj["index"] = len(new_joints)
        new_joints.append(nj)

    out = dict(physics_dict)
    out["rigids"] = new_rigids
    out["joints"] = new_joints
    return out


# Canonical 8-layer semantic architecture matching xpbd_bone_physics conventions
CANONICAL_LAYER_NAMES: list[str] = [
    "Body",     # 1   (Limbs, Head, Neck, Pelvis, Floor)
    "Guard",    # 2   (Tie/Waist guards)
    "Hair",     # 4
    "Skirt",    # 8
    "Ribbon",   # 16
    "Chest",    # 32
    "TailEar",  # 64
    "Torso",    # 128 (Chest & Torso colliders overlapping Breast chains)
]

CANONICAL_LAYER_BITS: dict[str, int] = {
    "Body": 1 << 0,     # 1
    "Guard": 1 << 1,    # 2
    "Hair": 1 << 2,     # 4
    "Skirt": 1 << 3,    # 8
    "Ribbon": 1 << 4,   # 16
    "Chest": 1 << 5,    # 32
    "TailEar": 1 << 6,  # 64
    "Torso": 1 << 7,    # 128
}

_TORSO_COL_BONES: set[str] = {
    "DEF-spine.003",
    "DEF-spine.002",
    "DEF-spine.001",
    "Chest",
    "UpperChest",
    "Spine",
}


def canonical_chain_layer_mask(group_name: str) -> tuple[int, int]:
    """Return (collision_layer, collision_mask) bitmasks for a dynamic chain group."""
    lb = CANONICAL_LAYER_BITS
    if group_name in ("Hair", "Twintails", "Bangs", "BackHair", "SideHair"):
        return (lb["Hair"], lb["Body"] | lb["Torso"] | lb["Hair"] | lb["Skirt"] | lb["Ribbon"] | lb["Chest"])
    if group_name in ("Skirt", "Cape", "Sleeve"):
        return (lb["Skirt"], lb["Body"] | lb["Torso"] | lb["Skirt"] | lb["Ribbon"])
    if group_name in ("Tie", "Ribbon"):
        return (lb["Ribbon"], lb["Body"] | lb["Torso"] | lb["Guard"] | lb["Hair"] | lb["Skirt"] | lb["Ribbon"] | lb["Chest"])
    if group_name == "Chest":
        # Exclude Torso (128) & Chest (32) so breasts ignore overlapping torso while colliding with limbs/hair/ribbon
        return (lb["Chest"], lb["Body"] | lb["Hair"] | lb["Ribbon"])
    return (lb["TailEar"], lb["Body"] | lb["Torso"] | lb["Hair"] | lb["TailEar"])


def percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated percentile on a non-empty pre-sorted list."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    qc = 0.0 if q < 0.0 else (1.0 if q > 1.0 else float(q))
    idx = qc * (n - 1)
    lo = int(math.floor(idx))
    hi = min(n - 1, lo + 1)
    frac = idx - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)

_PIN_NAME_KWS = ("親", "支え", "ダミー", "dummy", "pin")
_GUARD_NAME_KWS = ("アタリ", "貫通", "抑え", "ガード", "guard", "ネクタイ")

_BONE_TO_COL_NAME: dict[str, str] = {
    "DEF-spine.006": "Col_Head",
    "DEF-spine.005": "Col_Neck",
    "DEF-spine.004": "Col_Neck",
    "DEF-spine.003": "Col_Chest",
    "DEF-spine.002": "Col_Chest",
    "DEF-spine.001": "Col_Torso",
    "DEF-spine": "Col_Pelvis",
    "DEF-shoulder.L": "Col_Shoulder.L",
    "DEF-shoulder.R": "Col_Shoulder.R",
    "DEF-upper_arm.L": "Col_UpperArm.L",
    "DEF-upper_arm.R": "Col_UpperArm.R",
    "DEF-forearm.L": "Col_Forearm.L",
    "DEF-forearm.R": "Col_Forearm.R",
    "DEF-hand.L": "Col_Hand.L",
    "DEF-hand.R": "Col_Hand.R",
    "DEF-thigh.L": "Col_Thigh.L",
    "DEF-thigh.R": "Col_Thigh.R",
    "DEF-shin.L": "Col_Shin.L",
    "DEF-shin.R": "Col_Shin.R",
    "DEF-foot.L": "Col_Foot.L",
    "DEF-foot.R": "Col_Foot.R",
}

_LIMB_RADIUS_CAPS: dict[str, float] = {
    "DEF-thigh.L": 0.075,
    "DEF-thigh.R": 0.075,
    "DEF-shin.L": 0.060,
    "DEF-shin.R": 0.060,
    "DEF-upper_arm.L": 0.048,
    "DEF-upper_arm.R": 0.048,
    "DEF-forearm.L": 0.040,
    "DEF-forearm.R": 0.040,
    "DEF-neck": 0.050,
    "DEF-spine.004": 0.050,
    "DEF-spine.005": 0.050,
}

_SINGLE_LIMB_BONES = {
    "DEF-thigh.L", "DEF-thigh.R", "DEF-shin.L", "DEF-shin.R",
    "DEF-upper_arm.L", "DEF-upper_arm.R", "DEF-forearm.L", "DEF-forearm.R",
    "DEF-hand.L", "DEF-hand.R", "DEF-shoulder.L", "DEF-shoulder.R",
    "DEF-spine.004", "DEF-spine.005",
    "Thigh.L", "Thigh.R", "Shin.L", "Shin.R",
    "UpperArm.L", "UpperArm.R", "Forearm.L", "Forearm.R",
    "Hand.L", "Hand.R", "Neck",
}


def _vec_dist(a, b) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _quat_slerp_half(qa, qb) -> tuple[float, float, float, float]:
    dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3]
    if dot < 0.0:
        qb = (-qb[0], -qb[1], -qb[2], -qb[3])
    return _quat_norm((
        qa[0] + qb[0],
        qa[1] + qb[1],
        qa[2] + qb[2],
        qa[3] + qb[3],
    ))


def _shape_score(r: dict[str, Any]) -> tuple[int, float]:
    sh_rank = {"CAPSULE": 3, "ROUNDED_BOX": 3, "SPHERE": 2, "BOX": 1}.get(r.get("shape", ""), 0)
    vol_hint = float(r.get("radius", 0.0)) * float(r.get("height", 0.0))
    return (sh_rank, vol_hint)


def clean_mode0_colliders(
    rigids: list[dict[str, Any]],
    dynamic_bones: set[str],
    valid_bones: set[str] | None = None,
    skirt_root_positions: list[tuple[float, float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Algorithmically clean PMX Mode 0 colliders into crisp, non-overlapping XPBD colliders.

    - Drops Bullet pin anchors (tiny spheres/boxes, hair/ear/tail pin boxes), Mode 0 attached
      to dynamic physics bones, and giant root/center beachball spheres.
    - Classifies guard colliders (tie/waist/back-hair guards) into col_role='GUARD' (Layer 2)
      and anatomical colliders into col_role='BODY' (Layer 1).
    - Re-anchors pelvis/skirt-parent body colliders onto DEF-spine if available.
    - Collapses duplicate overlapping colliders on limbs (e.g. Tda Thigh_1 + Thigh_2 -> 1).
    - Merges symmetric chest/torso capsule pairs into 1 centered ROUNDED_BOX.
    - Gently trims pelvis radius if skirt root bones start inside it.
    """
    body_by_bone: dict[str, list[dict[str, Any]]] = {}
    guards: list[dict[str, Any]] = []

    for r in rigids:
        if int(r.get("mode", 0)) != 0:
            continue
        bn = str(r.get("bone_name", "") or "")
        orig_bn = str(r.get("orig_bone_name", bn) or bn)
        nj = str(r.get("name_j", "") or "")
        nj_low = nj.lower()
        sh = r.get("shape", "CAPSULE")
        rad = float(r.get("radius", 0.0))
        h = float(r.get("height", 0.0))
        bs = list(r.get("box_size", [0.05, 0.05, 0.05]))
        max_dim = max(bs) if bs else max(rad * 2.0, h)

        # Skip colliders attached to dynamic physics bones (e.g. Hair_01.L/R pin spheres)
        if bn in dynamic_bones or orig_bn in dynamic_bones:
            continue
        if valid_bones is not None and bn not in valid_bones:
            continue

        # Skip giant root/center beachball spheres (e.g. Tda's r=0.24m スカート on Center)
        if bn in ("Center", "Root", "Groove", "root") or orig_bn in ("Center", "Root", "Groove", "root"):
            if sh == "SPHERE" and rad > 0.16:
                continue

        # Skip tiny Bullet joint-pin anchors
        if sh == "SPHERE" and rad < 0.022:
            continue
        if sh == "BOX" and max_dim < 0.040:
            continue
        if sh == "CAPSULE" and rad < 0.018 and h < 0.060:
            continue
        if any(kw in nj_low for kw in _PIN_NAME_KWS) and max_dim < 0.055:
            continue

        # Skip calves/forearm weird flat backing boxes (e.g. Dober's ふくらはぎ支え / 二の腕支え)
        if any(kw in nj_low for kw in ("支え",)):
            continue

        # Normalize Skirt_Parent body collider -> DEF-spine when present
        target_bn = bn
        if (orig_bn == "Skirt_Parent" or bn == "Skirt_Parent") and (valid_bones is None or "DEF-spine" in valid_bones):
            if "下半身" in nj or "腰" in nj or "pelvis" in nj_low:
                target_bn = "DEF-spine"
            else:
                continue  # skip Skirt_Parent pin box

        # Determine BODY vs GUARD role
        is_primary_limb = target_bn in _SINGLE_LIMB_BONES or target_bn in ("DEF-spine.006", "DEF-spine.003", "DEF-spine.002", "DEF-spine.001", "DEF-spine", "Head", "Chest", "Spine", "Pelvis")
        is_guard_name = any(kw in nj_low for kw in _GUARD_NAME_KWS)
        if is_guard_name and (not is_primary_limb or "ネクタイ" in nj or "アタリ" in nj or "抑え" in nj or "貫通" in nj):
            # Keep only meaningful guards (skip overlapping thigh guards if same bone already has thigh body)
            if target_bn in ("DEF-thigh.L", "DEF-thigh.R", "DEF-spine.006") and "貫通" in nj:
                continue
            g = dict(r)
            g["bone_name"] = target_bn
            g["col_role"] = "GUARD"
            g["col_name"] = "Col_TieGuard" if "ネクタイ" in nj else f"Col_Guard_{target_bn.replace('DEF-', '')}"
            guards.append(g)
            continue

        entry = dict(r)
        entry["bone_name"] = target_bn
        entry["col_role"] = "TORSO" if target_bn in _TORSO_COL_BONES else "BODY"
        body_by_bone.setdefault(target_bn, []).append(entry)

    cleaned: list[dict[str, Any]] = []

    for bn, items in sorted(body_by_bone.items()):
        base_name = _BONE_TO_COL_NAME.get(bn, f"Col_{bn.replace('DEF-', '')}")

        # 1. Symmetric chest/torso capsule pair -> 1 centered ROUNDED_BOX
        if bn in ("DEF-spine.003", "DEF-spine.002", "DEF-spine.001", "Chest", "Spine") and len(items) == 2:
            a, b = items[0], items[1]
            pa, pb = a["pos_arm"], b["pos_arm"]
            if (
                a["shape"] == "CAPSULE"
                and b["shape"] == "CAPSULE"
                and (pa[0] * pb[0] < 0.0)
                and abs(pa[0] + pb[0]) < 0.025
                and abs(pa[2] - pb[2]) < 0.035
            ):
                ra, rb = float(a["radius"]), float(b["radius"])
                r_avg = (ra + rb) * 0.5
                h_avg = (float(a["height"]) + float(b["height"])) * 0.5
                width = abs(pb[0] - pa[0]) + 2.0 * r_avg
                # Clamp chest box nicely so arms never clip
                width = max(0.10, min(0.24, width))
                depth = max(0.06, min(0.16, r_avg * 2.0))
                height = max(0.10, min(0.28, h_avg))
                merged = dict(a)
                merged["col_name"] = base_name
                merged["shape"] = "ROUNDED_BOX"
                merged["pos_arm"] = [
                    (pa[0] + pb[0]) * 0.5,
                    (pa[1] + pb[1]) * 0.5,
                    (pa[2] + pb[2]) * 0.5,
                ]
                merged["quat_arm"] = list(_quat_slerp_half(a["quat_arm"], b["quat_arm"]))
                merged["quat_xpbd"] = list(merged["quat_arm"])
                merged["box_size"] = [width, depth, height]
                merged["radius"] = r_avg
                merged["height"] = height
                merged["corner_radius"] = min(width, depth, height) * 0.32
                cleaned.append(merged)
                continue

        # 2. Single-collider-per-limb deduplication (fixes Tda Thigh_1+Thigh_2, Dober multi-thigh/shin)
        if bn in _SINGLE_LIMB_BONES and len(items) > 1:
            items_sorted = sorted(items, key=_shape_score, reverse=True)
            best = dict(items_sorted[0])
            # Average center across overlapping same-bone capsules of the same shape
            same_sh = [it for it in items_sorted if it["shape"] == best["shape"] and _vec_dist(it["pos_arm"], best["pos_arm"]) < max(best["radius"], it["radius"]) * 1.1]
            if len(same_sh) > 1:
                cx = sum(it["pos_arm"][0] for it in same_sh) / len(same_sh)
                cy = sum(it["pos_arm"][1] for it in same_sh) / len(same_sh)
                cz = sum(it["pos_arm"][2] for it in same_sh) / len(same_sh)
                best["pos_arm"] = [cx, cy, cz]
                best["radius"] = max(float(it["radius"]) for it in same_sh)
                best["height"] = max(float(it["height"]) for it in same_sh)
            rcap = _LIMB_RADIUS_CAPS.get(bn)
            if rcap is not None:
                best["radius"] = min(float(best["radius"]), rcap)
            best["col_name"] = base_name
            cleaned.append(best)
            continue

        # 3. Head deduplication: keep 1 primary sphere + optional separated jaw capsule
        if bn in ("DEF-spine.006", "Head") and len(items) > 1:
            spheres = sorted([it for it in items if it["shape"] == "SPHERE"], key=lambda x: x["radius"], reverse=True)
            kept: list[dict[str, Any]] = []
            if spheres:
                head_main = dict(spheres[0])
                head_main["col_name"] = "Col_Head"
                kept.append(head_main)
                # Keep at most 1 non-overlapping jaw/chin capsule clearly below the sphere center
                for it in items:
                    if it is spheres[0]:
                        continue
                    if it["shape"] == "CAPSULE" and _vec_dist(it["pos_arm"], head_main["pos_arm"]) > head_main["radius"] * 0.65:
                        jaw = dict(it)
                        jaw["col_name"] = "Col_Jaw"
                        kept.append(jaw)
                        break
            else:
                best = dict(sorted(items, key=_shape_score, reverse=True)[0])
                best["col_name"] = "Col_Head"
                kept.append(best)
            cleaned.extend(kept)
            continue

        # 4. General overlap collapse on any other bone
        kept_gen: list[dict[str, Any]] = []
        for it in sorted(items, key=_shape_score, reverse=True):
            dup = False
            for k in kept_gen:
                if _vec_dist(it["pos_arm"], k["pos_arm"]) < max(float(it["radius"]), float(k["radius"])) * 0.85:
                    dup = True
                    break
            if not dup:
                ni = dict(it)
                ni["col_name"] = base_name if not kept_gen else f"{base_name}_{len(kept_gen) + 1}"
                kept_gen.append(ni)
        cleaned.extend(kept_gen)

    # 5. Trim Col_Pelvis radius slightly if skirt root bones start inside it
    if skirt_root_positions:
        for c in cleaned:
            if c.get("col_name") == "Col_Pelvis" and c["shape"] in ("CAPSULE", "SPHERE"):
                px, py = c["pos_arm"][0], c["pos_arm"][1]
                r_cur = float(c["radius"])
                min_xy = min(math.hypot(sx - px, sy - py) for (sx, sy, _sz) in skirt_root_positions)
                safe_r = max(0.042, min_xy - 0.010)
                if r_cur > safe_r:
                    c["radius"] = safe_r
                    c["box_size"] = [safe_r * 2.0, float(c["height"]), safe_r * 2.0]

    # Deduplicate guard names and append
    guard_seen: dict[str, int] = {}
    for g in guards:
        gn = g["col_name"]
        cnt = guard_seen.get(gn, 0) + 1
        guard_seen[gn] = cnt
        g["col_name"] = gn if cnt == 1 else f"{gn}_{cnt}"
        cleaned.append(g)

    return cleaned

