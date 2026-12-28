"""Pure-Python hybrid (semantic + topological + spatial) skeleton classifier for Rigify conversion."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SkeletonClassification:
    # canonical Rigify slot -> MMD bone name (e.g. 'upper_arm.L' -> 'UpperArm.L')
    core_slots: dict[str, str] = field(default_factory=dict)
    # physics / secondary bone name -> semantic group name ('Hair', 'Skirt', etc.)
    physics_bones: dict[str, str] = field(default_factory=dict)
    # bone name -> 'CORE' | 'HELPER_MERGE' | 'PHYSICS_SECONDARY' | 'EYE'
    bone_kind: dict[str, str] = field(default_factory=dict)
    # bone name -> list of (target_rigify_def_bone, factor)
    weight_merge_plan: dict[str, list[tuple[str, float]]] = field(default_factory=dict)
    # secondary root bone name -> target Rigify DEF-* parent bone name
    secondary_anchors: dict[str, str] = field(default_factory=dict)
    # eye bone names to preserve as DEF-eye.L / DEF-eye.R
    eye_bones: dict[str, str] = field(default_factory=dict)
    # eye return counter-rotation bones: 'eye_return.L'/'.R' -> (orig_name, add_rot_fac)
    eye_return_bones: dict[str, tuple[str, float]] = field(default_factory=dict)
    # physics/junk bones intentionally excluded from PHYSICS_SECONDARY (counterweights, invisible 0-vert tips, IK)
    excluded_physics_bones: set[str] = field(default_factory=set)
    # per-finger original chain info: 'f_index.L' -> {'chain': [...], 'window_start': int, 'palm_slot': str|None, 'tip': str|None}
    finger_chains: dict[str, dict[str, Any]] = field(default_factory=dict)
    has_physics_breasts: bool = False


_SLOT_TO_DEF: dict[str, str] = {
    "pelvis": "DEF-spine",
    "spine": "DEF-spine.001",
    "chest": "DEF-spine.002",
    "upper_chest": "DEF-spine.003",
    "neck": "DEF-spine.004",
    "head": "DEF-spine.006",
    "shoulder.L": "DEF-shoulder.L",
    "shoulder.R": "DEF-shoulder.R",
    "upper_arm.L": "DEF-upper_arm.L",
    "upper_arm.R": "DEF-upper_arm.R",
    "forearm.L": "DEF-forearm.L",
    "forearm.R": "DEF-forearm.R",
    "hand.L": "DEF-hand.L",
    "hand.R": "DEF-hand.R",
    "thigh.L": "DEF-thigh.L",
    "thigh.R": "DEF-thigh.R",
    "shin.L": "DEF-shin.L",
    "shin.R": "DEF-shin.R",
    "foot.L": "DEF-foot.L",
    "foot.R": "DEF-foot.R",
    "toe.L": "DEF-toe.L",
    "toe.R": "DEF-toe.R",
}

for _side in (".L", ".R"):
    for _pi in ("01", "02", "03", "04"):
        _SLOT_TO_DEF[f"palm.{_pi}{_side}"] = f"DEF-palm.{_pi}{_side}"
    for _fn in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky"):
        for _si in ("01", "02", "03"):
            _SLOT_TO_DEF[f"{_fn}.{_si}{_side}"] = f"DEF-{_fn}.{_si}{_side}"

_FINGER_ROLES: set[str] = {
    "thumb_01", "thumb_02", "thumb_03", "thumb_04",
    "index_00", "index_01", "index_02", "index_03",
    "middle_00", "middle_01", "middle_02", "middle_03",
    "ring_00", "ring_01", "ring_02", "ring_03",
    "pinky_00", "pinky_01", "pinky_02", "pinky_03",
}

_FINGER_SPECS: tuple[tuple[str, str | None, tuple[str, str, str, str], tuple[str, ...]], ...] = (
    ("thumb", None, ("thumb_01", "thumb_02", "thumb_03", "thumb_04"), ("thumb", "親指")),
    ("f_index", "palm.01", ("index_00", "index_01", "index_02", "index_03"), ("index", "人指", "人差指", "人差し指")),
    ("f_middle", "palm.02", ("middle_00", "middle_01", "middle_02", "middle_03"), ("middle", "中指")),
    ("f_ring", "palm.03", ("ring_00", "ring_01", "ring_02", "ring_03"), ("ring", "薬指")),
    ("f_pinky", "palm.04", ("pinky_00", "pinky_01", "pinky_02", "pinky_03"), ("pinky", "小指")),
)

_ROLE_TO_SLOT: dict[str, str] = {
    "pelvis": "pelvis",
    "spine": "spine",
    "chest": "chest",
    "upper_chest": "upper_chest",
    "neck": "neck",
    "head": "head",
    "shoulder": "shoulder",
    "upper_arm": "upper_arm",
    "forearm": "forearm",
    "hand": "hand",
    "thigh": "thigh",
    "thigh_d": "thigh",
    "shin": "shin",
    "shin_d": "shin",
    "foot": "foot",
    "foot_d": "foot",
    "toe": "toe",
    "toe_ex": "toe",
}


def _side_of(b: dict[str, Any]) -> str:
    name = b["name"]
    if name.endswith(".L"):
        return ".L"
    if name.endswith(".R"):
        return ".R"
    jp = b.get("mmd_name_j", "")
    if "左" in jp and "右" not in jp:
        return ".L"
    if "右" in jp and "左" not in jp:
        return ".R"
    hx = float(b["head"][0])
    if hx > 0.005:
        return ".L"
    if hx < -0.005:
        return ".R"
    return ""


def _infer_phys_group(bname: str, jp_name: str) -> str:
    b_low = bname.lower()
    j_low = jp_name.lower()
    comb = b_low + " " + j_low
    if b_low.startswith("s_") or j_low.startswith("s_") or any(
        k in comb for k in ("skirt", "dress", "frill", "apron", "スカート", "フリル", "エプロン", "袴")
    ):
        return "Skirt"
    if any(k in comb for k in ("twintail", "twin", "pigtail", "ponytail", "braid", "ツイン", "おさげ", "ポニー", "三つ編み")):
        return "Twintails"
    if any(k in comb for k in ("fronthair", "bang", "ahoge", "前髪", "アホ毛", "あほ毛")):
        return "Bangs"
    if any(k in comb for k in ("backhair", "rearhair", "後髪", "後ろ髪", "襟足", "襟髪")):
        return "BackHair"
    if any(k in comb for k in ("sidehair", "sideburn", "cheekhair", "横髪", "もみあげ", "頬髪")):
        return "SideHair"
    if any(k in comb for k in ("hair", "髪", "ヘア", "毛束")):
        return "Hair"
    if any(k in comb for k in ("tie", "necktie", "ネクタイ")):
        return "Tie"
    if any(k in comb for k in ("ribbon", "bow", "リボン")):
        return "Ribbon"
    if any(k in comb for k in ("cape", "coat", "scarf", "muffler", "cloak", "マント", "コート", "スカーフ", "マフラー")):
        return "Cape"
    if any(k in comb for k in ("sleeve", "袖")):
        return "Sleeve"
    if any(k in comb for k in ("breast", "bust", "oppai", "胸", "乳")):
        return "Chest"
    if any(k in comb for k in ("tail", "尻尾", "しっぽ")):
        return "Tail"
    if any(k in comb for k in ("ear", "耳")):
        return "Ears"
    if any(k in comb for k in ("wing", "feather", "翼", "羽")):
        return "Wings"
    return "Accessory"


def _has_phys_keyword(bname: str, jp_name: str) -> bool:
    comb = (bname + " " + jp_name).lower()
    kws = (
        "hair", "twin", "pigtail", "ponytail", "braid", "bang", "ahoge", "sideburn",
        "skirt", "frill", "apron", "dress", "ribbon", "tie", "cape", "coat", "scarf",
        "sleeve", "breast", "bust", "oppai", "tail", "ear", "wing", "chain", "pendant",
        "髪", "ツイン", "おさげ", "ポニー", "前髪", "後髪", "横髪", "アホ毛", "もみあげ",
        "スカート", "フリル", "エプロン", "リボン", "ネクタイ", "マント", "コート", "袖",
        "胸", "乳", "尻尾", "耳", "翼", "羽", "紐", "鎖", "主砲", "艤装", "魚雷", "砲身",
    )
    return any(k in comb for k in kws)


def _dist(a, b) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _proj_t(p, a, b) -> float:
    abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    denom = abx * abx + aby * aby + abz * abz
    if denom < 1e-10:
        return 0.0
    t = ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby + (p[2] - a[2]) * abz) / denom
    return max(0.0, min(1.0, t))


def _resolve_finger_chains(
    bones_info: list[dict[str, Any]],
    by_name: dict[str, dict[str, Any]],
    children_map: dict[str, list[str]],
    res: SkeletonClassification,
) -> None:
    """Resolve 0-indexed, 1-indexed, and 4-bone metacarpal finger chains cleanly onto Rigify slots."""
    for sd in (".L", ".R"):
        for fn, palm_slot, roles_4, kw_prefixes in _FINGER_SPECS:
            role_to_idx = {r: i for i, r in enumerate(roles_4)}
            found: dict[int, str] = {}

            # 1) Primary match via mmd_role
            for b in bones_info:
                if bool(b.get("mmd_is_ik", False)):
                    continue
                role = b.get("mmd_role", "") or ""
                if role not in role_to_idx:
                    continue
                if _side_of(b) != sd:
                    continue
                idx = role_to_idx[role]
                if idx not in found:
                    found[idx] = b["name"]

            # 2) Fallback match via name regex for non-standard finger naming (e.g. Index0..2, Thumb1..3)
            if len(found) < 2:
                pats = [
                    re.compile(rf"^(?:left|right|[lr][_\-\s])?{re.escape(kw)}[_\-\s]?0?([0-3])(?:[._\-\s]?[lr])?$", re.IGNORECASE)
                    for kw in kw_prefixes
                ]
                for b in bones_info:
                    if bool(b.get("mmd_is_ik", False)):
                        continue
                    role = b.get("mmd_role", "") or ""
                    if role in ("helper", "ik") or _side_of(b) != sd:
                        continue
                    bn = b["name"]
                    jp = (b.get("mmd_name_j", "") or "").translate(str.maketrans("０１２３", "0123"))
                    if any(k in bn.lower() or k in jp for k in ("tip", "先", "ik")):
                        continue
                    for pat in pats:
                        m = pat.match(bn) or pat.match(jp)
                        if m:
                            idx = int(m.group(1))
                            # For thumb, indices 0..3 map directly to 0..3; for 4-fingers 0..3 map directly to 0..3
                            if idx not in found:
                                found[idx] = bn
                            break

            if len(found) < 2:
                continue

            ordered_idxs = sorted(found.keys())
            chain: list[str] = [found[i] for i in ordered_idxs]
            last_bn = chain[-1]

            # Detect optional distal tip child bone (*_Tip / *先 / leaf marker)
            tip_name: str | None = None
            for ch in children_map.get(last_bn, []):
                cb = by_name[ch]
                cjp = cb.get("mmd_name_j", "") or ""
                if ch.endswith("_Tip") or "先" in cjp or (bool(cb.get("mmd_is_tip", False)) and int(cb.get("mmd_vert_count") or 0) == 0):
                    tip_name = ch
                    break

            # Determine which 3 bones occupy (.01, .02, .03) and optional palm.0X
            window_start = 0
            palm_bn: str | None = None

            if palm_slot is not None:
                # 4-finger (index, middle, ring, pinky)
                if 0 in found and 1 in found and 2 in found and 3 not in found:
                    # 0-indexed 3-bone finger (e.g. 人指0, 1, 2) -> (.01, .02, .03)
                    slots_assign = [found[0], found[1], found[2]]
                    window_start = 0
                elif 0 in found and 1 in found and 2 in found and 3 in found:
                    # 4-bone finger with metacarpal 0 (e.g. 赤井はあと 小指0..3) -> 0: palm.0X, 1..3: .01..03
                    palm_bn = found[0]
                    slots_assign = [found[1], found[2], found[3]]
                    window_start = 1
                else:
                    # Standard 1..3 (or 2-bone partial)
                    core_idxs = [i for i in ordered_idxs if i >= 1]
                    if len(core_idxs) >= 2:
                        slots_assign = [found[i] for i in core_idxs[:3]]
                        window_start = ordered_idxs.index(core_idxs[0])
                        if window_start > 0:
                            palm_bn = chain[window_start - 1]
                    else:
                        slots_assign = chain[:3]
                        window_start = 0
            else:
                # Thumb
                if 1 in found and 2 in found and 3 in found and 0 not in found:
                    # 1-indexed thumb (e.g. 親指1, 2, 3) -> (.01, .02, .03)
                    slots_assign = [found[1], found[2], found[3]]
                    window_start = 0
                elif 0 in found and 1 in found and 2 in found and 3 in found:
                    vc0 = by_name[found[0]].get("mmd_vert_count")
                    vc3 = by_name[found[3]].get("mmd_vert_count")
                    if (vc0 is not None and int(vc0) == 0) and (vc3 is not None and int(vc3) > 0):
                        slots_assign = [found[1], found[2], found[3]]
                        window_start = 1
                    else:
                        slots_assign = [found[0], found[1], found[2]]
                        window_start = 0
                else:
                    slots_assign = chain[:3]
                    window_start = 0

            if palm_bn is not None and palm_slot is not None:
                res.core_slots[f"{palm_slot}{sd}"] = palm_bn
            for si, bn in enumerate(slots_assign[:3], start=1):
                res.core_slots[f"{fn}.0{si}{sd}"] = bn

            res.finger_chains[f"{fn}{sd}"] = {
                "chain": chain,
                "window_start": window_start,
                "palm_slot": palm_slot,
                "tip": tip_name,
            }


def classify_skeleton(
    bones_info: list[dict[str, Any]],
    physics_dict: dict[str, Any] | None = None,
) -> SkeletonClassification:
    """Classify MMD bones into Core Rigify slots, Helper merge bones, Eyes, and Physics Secondary bones."""
    res = SkeletonClassification()
    by_name: dict[str, dict[str, Any]] = {b["name"]: b for b in bones_info}
    children_map: dict[str, list[str]] = {b["name"]: [] for b in bones_info}
    for b in bones_info:
        p = b.get("parent")
        if p and p in children_map:
            children_map[p].append(b["name"])

    # 1. Identify dynamic physics bones from PMX Mode 1/2 rigid bodies
    dynamic_rigids: set[str] = set()
    if physics_dict:
        for r in physics_dict.get("rigids", []):
            if int(r.get("mode", 0)) in (1, 2):
                bn = r.get("bone_name", "")
                if bn and bn in by_name:
                    dynamic_rigids.add(bn)

    # 2. Pass 1: Semantic role matching for Core humanoid slots & Eyes
    for b in bones_info:
        name = b["name"]
        role = b.get("mmd_role", "") or ""
        if role in ("helper", "ik", "root", "center", "groove", "waist", "secondary_parent") or role in _FINGER_ROLES:
            continue
        if role == "eye":
            sd = _side_of(b)
            if sd in (".L", ".R"):
                key = f"eye{sd}"
                if key not in res.eye_bones:
                    res.eye_bones[key] = name
            continue
        if role == "head_tip":
            if "head_tip" not in res.core_slots:
                res.core_slots["head_tip"] = name
            continue
        if role in _ROLE_TO_SLOT:
            slot_base = _ROLE_TO_SLOT[role]
            # Prefer primary (non-D) bone for metarig fitting
            is_d = role.endswith("_d") or role == "toe_ex"
            if slot_base in ("pelvis", "spine", "chest", "upper_chest", "neck", "head"):
                if slot_base not in res.core_slots:
                    res.core_slots[slot_base] = name
            else:
                sd = _side_of(b)
                if sd in (".L", ".R"):
                    slot = f"{slot_base}{sd}"
                    if slot not in res.core_slots:
                        res.core_slots[slot] = name
                    elif not is_d and by_name[res.core_slots[slot]].get("mmd_role", "").endswith("_d"):
                        res.core_slots[slot] = name

    # 2a. Resolve finger & palm chains (handles 0-indexed, 1-indexed, and 4-bone metacarpal chains)
    _resolve_finger_chains(bones_info, by_name, children_map, res)

    core_name_set = set(res.core_slots.values())
    eye_name_set = set(res.eye_bones.values())

    # 2b. Detect Eye_Return counter-rotation child bones (左目戻 / 右目戻) under eye.L/R
    eye_return_name_set: set[str] = set()
    eye_return_side_by_name: dict[str, str] = {}
    for sd in (".L", ".R"):
        eye_bn = res.eye_bones.get(f"eye{sd}")
        if not eye_bn:
            continue
        for ch_name in children_map.get(eye_bn, []):
            cb = by_name[ch_name]
            c_jp = cb.get("mmd_name_j", "") or ""
            c_fac = float(cb.get("mmd_add_rot_fac", 0.0) or 0.0)
            if "戻" in c_jp or "return" in ch_name.lower() or c_fac < -0.05:
                fac_use = c_fac if c_fac < 0.0 else -0.7
                res.eye_return_bones[f"eye_return{sd}"] = (ch_name, fac_use)
                eye_return_name_set.add(ch_name)
                eye_return_side_by_name[ch_name] = sd
                break

    # 3. Pass 2: Topological / spatial fallback for any missing critical limbs
    if "pelvis" not in res.core_slots and "spine" in res.core_slots:
        res.core_slots["pelvis"] = res.core_slots["spine"]
    if "chest" not in res.core_slots and "spine" in res.core_slots:
        sp = by_name[res.core_slots["spine"]]
        for ch in children_map.get(sp["name"], []):
            if ch not in dynamic_rigids and ch != res.core_slots.get("neck"):
                if abs(by_name[ch]["head"][0]) < 0.05 and by_name[ch]["head"][2] > sp["head"][2]:
                    res.core_slots["chest"] = ch
                    break
    if "upper_chest" not in res.core_slots and "chest" in res.core_slots:
        res.core_slots["upper_chest"] = res.core_slots["chest"]

    core_name_set = set(res.core_slots.values())

    # 4. Identify PHYSICS_SECONDARY bones (dynamic rigid + descendants, or physics keyword chains)
    # Collect bones referenced as additionalTransform drivers (e.g. EarPhys_01..03 driving Ear_01..03)
    add_ref_targets: set[str] = set()
    for b in bones_info:
        for k in ("mmd_add_rot_bone", "mmd_add_loc_bone"):
            ref = b.get(k) or ""
            if ref and ref in by_name:
                add_ref_targets.add(ref)

    def _is_ik_bone(b: dict[str, Any]) -> bool:
        bn_ = b["name"]
        role_ = b.get("mmd_role", "") or ""
        jp_ = b.get("mmd_name_j", "") or ""
        return (
            bool(b.get("mmd_is_ik", False))
            or role_ == "ik"
            or bn_.endswith(("_IK", "_Tip"))
            or "IK" in jp_
            or "ＩＫ" in jp_
        )

    def _is_counterweight_name(bn_: str, jp_: str) -> bool:
        return any(k in jp_ for k in ("錘", "おもり", "オモリ")) or ("omori" in bn_.lower())

    def _is_physics_junk_bone(bn_: str) -> bool:
        b = by_name[bn_]
        jp_ = b.get("mmd_name_j", "") or ""
        visible = bool(b.get("mmd_visible", True))
        vc = b.get("mmd_vert_count", None)
        is_zero_vert = vc is not None and int(vc) == 0
        is_leaf = len(children_map.get(bn_, [])) == 0
        is_referenced = bn_ in add_ref_targets
        if _is_ik_bone(b):
            return True
        if _is_counterweight_name(bn_, jp_) and (is_zero_vert or vc is None) and not is_referenced and is_leaf:
            return True
        if not visible and is_zero_vert and is_leaf and not is_referenced:
            return True
        return False

    phys_set: set[str] = set()
    # Mark all Mode 1/2 rigid bones (excluding any accidental core/eye bone and junk leaves)
    queue: list[str] = []
    for bn in dynamic_rigids:
        if bn not in core_name_set and bn not in eye_name_set and bn not in eye_return_name_set:
            if _is_physics_junk_bone(bn):
                res.excluded_physics_bones.add(bn)
                continue
            phys_set.add(bn)
            queue.append(bn)

    # Also catch physics keyword bones that are NOT core/helper/ik/junk
    for b in bones_info:
        bn = b["name"]
        if bn in core_name_set or bn in eye_name_set or bn in eye_return_name_set or bn in phys_set:
            continue
        role = b.get("mmd_role", "") or ""
        if role in ("helper", "ik", "twist_upper_arm", "twist_forearm", "root", "center", "groove", "waist"):
            continue
        if _has_phys_keyword(bn, b.get("mmd_name_j", "")):
            if _is_physics_junk_bone(bn):
                res.excluded_physics_bones.add(bn)
                continue
            phys_set.add(bn)
            queue.append(bn)

    # Expand descendants of physics bones so full strands stay intact (skipping junk leaves/IK)
    visited_q = set(queue)
    while queue:
        cur = queue.pop(0)
        for ch in children_map.get(cur, []):
            if ch in core_name_set or ch in eye_name_set or ch in eye_return_name_set or ch in visited_q:
                continue
            visited_q.add(ch)
            if _is_physics_junk_bone(ch):
                res.excluded_physics_bones.add(ch)
                continue
            phys_set.add(ch)
            queue.append(ch)

    # Bottom-up prune for multi-node dead subtrees of invisible zero-weight bones or counterweights
    changed = True
    while changed:
        changed = False
        for bn in list(phys_set):
            has_surviving_child = any(ch in phys_set for ch in children_map.get(bn, []))
            if has_surviving_child:
                continue
            b = by_name[bn]
            jp_ = b.get("mmd_name_j", "") or ""
            visible = bool(b.get("mmd_visible", True))
            vc = b.get("mmd_vert_count", None)
            is_zero_vert = vc is not None and int(vc) == 0
            is_referenced = bn in add_ref_targets
            if is_referenced:
                continue
            if (not visible and is_zero_vert) or (_is_counterweight_name(bn, jp_) and is_zero_vert):
                phys_set.remove(bn)
                res.excluded_physics_bones.add(bn)
                changed = True

    for bn in phys_set:
        grp = _infer_phys_group(bn, by_name[bn].get("mmd_name_j", ""))
        res.physics_bones[bn] = grp
        if grp == "Chest":
            res.has_physics_breasts = True

    # 5. Assign bone_kind for every bone
    for b in bones_info:
        bn = b["name"]
        if bn in eye_name_set:
            res.bone_kind[bn] = "EYE"
        elif bn in eye_return_name_set:
            res.bone_kind[bn] = "EYE_RETURN"
        elif bn in core_name_set:
            res.bone_kind[bn] = "CORE"
        elif bn in phys_set:
            res.bone_kind[bn] = "PHYSICS_SECONDARY"
        else:
            res.bone_kind[bn] = "HELPER_MERGE"

    # 6. Helper function: resolve nearest core DEF-* bone walking up hierarchy
    core_to_def: dict[str, str] = {}
    for slot, bname in res.core_slots.items():
        if slot == "head_tip":
            continue
        def_name = _SLOT_TO_DEF.get(slot)
        if def_name:
            core_to_def[bname] = def_name
    # Handle Tda/MMD duplicate deform bones (*D, *EX) explicitly
    for b in bones_info:
        role = b.get("mmd_role", "") or ""
        if role in ("thigh_d", "shin_d", "foot_d", "toe_ex"):
            sd = _side_of(b)
            if sd in (".L", ".R"):
                slot = f"{_ROLE_TO_SLOT[role]}{sd}"
                if slot in _SLOT_TO_DEF:
                    core_to_def[b["name"]] = _SLOT_TO_DEF[slot]

    def _nearest_core_def(bname: str) -> str:
        cur: str | None = bname
        visited: set[str] = set()
        while cur and cur not in visited:
            visited.add(cur)
            if cur in core_to_def:
                return core_to_def[cur]
            cur = by_name[cur].get("parent") if cur in by_name else None
        return "DEF-spine"

    def _resolve_eye_ancestor_def(bname: str) -> str | None:
        info = by_name.get(bname)
        if info is None:
            return None
        jp_cur = info.get("mmd_name_j", "") or ""
        # Skip tip marker bones (e.g. Kizuna Akari 右目先 has stray back-of-head weights)
        if bname.endswith("_Tip") or "目先" in jp_cur or "光先" in jp_cur:
            return None
        comb = (bname + " " + jp_cur).lower()
        is_eye_child = any(k in comb for k in ("戻", "瞳", "光", "hl", "pupil", "highlight", "eye", "iris"))
        cur = info.get("parent")
        visited: set[str] = set()
        while cur and cur not in visited:
            visited.add(cur)
            if cur in eye_return_side_by_name:
                return f"DEF-eye_return{eye_return_side_by_name[cur]}"
            if cur == res.eye_bones.get("eye.L"):
                if is_eye_child:
                    return "DEF-eye_return.L" if "eye_return.L" in res.eye_return_bones else "DEF-eye.L"
                return None
            if cur == res.eye_bones.get("eye.R"):
                if is_eye_child:
                    return "DEF-eye_return.R" if "eye_return.R" in res.eye_return_bones else "DEF-eye.R"
                return None
            cur = by_name[cur].get("parent") if cur in by_name else None
        return None

    # 7. Build weight_merge_plan for every MMD bone
    for b in bones_info:
        bn = b["name"]
        kind = res.bone_kind[bn]
        role = b.get("mmd_role", "") or ""
        if kind == "PHYSICS_SECONDARY":
            res.weight_merge_plan[bn] = [(bn, 1.0)]
            continue
        if kind == "EYE":
            def_eye = "DEF-eye.L" if bn == res.eye_bones.get("eye.L") else "DEF-eye.R"
            res.weight_merge_plan[bn] = [(def_eye, 1.0)]
            continue
        if kind == "EYE_RETURN":
            sd_er = eye_return_side_by_name.get(bn, ".L")
            res.weight_merge_plan[bn] = [(f"DEF-eye_return{sd_er}", 1.0)]
            continue
        if bn in core_to_def:
            res.weight_merge_plan[bn] = [(core_to_def[bn], 1.0)]
            continue

        # Twist bones: project onto parent limb segment [0..1] and split between base and .001!
        sd = _side_of(b)
        if role == "twist_upper_arm" and sd in (".L", ".R"):
            ua = res.core_slots.get(f"upper_arm{sd}")
            fa = res.core_slots.get(f"forearm{sd}")
            if ua and fa:
                t = _proj_t(b["head"], by_name[ua]["head"], by_name[fa]["head"])
                if t <= 0.05:
                    res.weight_merge_plan[bn] = [(f"DEF-upper_arm{sd}", 1.0)]
                elif t >= 0.95:
                    res.weight_merge_plan[bn] = [(f"DEF-upper_arm{sd}.001", 1.0)]
                else:
                    res.weight_merge_plan[bn] = [
                        (f"DEF-upper_arm{sd}", 1.0 - t),
                        (f"DEF-upper_arm{sd}.001", t),
                    ]
                continue

        if role == "twist_forearm" and sd in (".L", ".R"):
            fa = res.core_slots.get(f"forearm{sd}")
            ha = res.core_slots.get(f"hand{sd}")
            if fa and ha:
                t = _proj_t(b["head"], by_name[fa]["head"], by_name[ha]["head"])
                if t <= 0.05:
                    res.weight_merge_plan[bn] = [(f"DEF-forearm{sd}", 1.0)]
                elif t >= 0.95:
                    res.weight_merge_plan[bn] = [(f"DEF-forearm{sd}.001", 1.0)]
                else:
                    res.weight_merge_plan[bn] = [
                        (f"DEF-forearm{sd}", 1.0 - t),
                        (f"DEF-forearm{sd}.001", t),
                    ]
                continue

        # Deform-duplicate / rotation helper bones (足回転, ひざ回転, 手首回転, 肩P/C, 腰キャンセル)
        jp = b.get("mmd_name_j", "")
        if "腰キャンセル" in jp:
            res.weight_merge_plan[bn] = [("DEF-spine", 1.0)]
            continue
        if ("肩P" in jp or "肩C" in jp) and sd in (".L", ".R"):
            res.weight_merge_plan[bn] = [(f"DEF-shoulder{sd}", 1.0)]
            continue
        if "足回転" in jp and sd in (".L", ".R"):
            res.weight_merge_plan[bn] = [(f"DEF-thigh{sd}", 1.0)]
            continue
        if "ひざ回転" in jp and sd in (".L", ".R"):
            res.weight_merge_plan[bn] = [(f"DEF-shin{sd}", 1.0)]
            continue
        if "手首回転" in jp and sd in (".L", ".R"):
            res.weight_merge_plan[bn] = [(f"DEF-hand{sd}", 1.0)]
            continue
        if "ひじ補助" in jp and sd in (".L", ".R"):
            res.weight_merge_plan[bn] = [(f"DEF-forearm{sd}", 1.0)]
            continue

        # Eye child bones (Pupil_HL, Eye_Pupil, Eye_Highlight, etc.) stay on their eye bone
        eye_target = _resolve_eye_ancestor_def(bn)
        if eye_target is not None:
            res.weight_merge_plan[bn] = [(eye_target, 1.0)]
            continue

        # Generic fallback: merge to nearest core DEF-* ancestor
        res.weight_merge_plan[bn] = [(_nearest_core_def(bn), 1.0)]

    # 8. Record parent DEF-* anchor for each root of a PHYSICS_SECONDARY subtree
    for bn in phys_set:
        parent = by_name[bn].get("parent")
        if not parent or parent not in phys_set:
            res.secondary_anchors[bn] = _nearest_core_def(parent) if parent else "DEF-spine"

    return res
