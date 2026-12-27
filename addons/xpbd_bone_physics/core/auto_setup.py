"""Smart bone chain detection, cloth cross-link generation, and humanoid collider setup."""

from __future__ import annotations

from collections import deque
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple
import unicodedata

from mathutils import Euler, Matrix, Vector

from .math_utils import R_GODOT_TO_BLENDER, clamp, gd_vec_to_bl, make_basis_from_cols, quat_from_to
from .presets import apply_smart_group_tuning


_HELPER_TOKENS = {"shadow", "dummy"}
_END_TIP_TOKENS = {"end", "tip", "leaf", "null", "nub"}
_FINGER_TOKENS = {"thumb", "index", "pinky", "finger", "metacarpal", "proximal", "distal"}
_IK_TOKENS = {
    "ik", "fk", "tweak", "pole", "target", "ctrl", "control", "helper", "twist", "corrective",
    "mch", "org", "vis", "wgt", "widget", "mech", "mechanism", "driver", "roll", "spin", "parent",
    "master", "slider",
}
_RIGIFY_NON_DEFORM_PREFIXES = ("mch-", "mch_", "org-", "org_", "vis-", "vis_", "wgt-", "wgt_")
_PHYSICS_KW_TOKENS = {
    # Hair
    "hair", "hairs", "hairline", "twintail", "twintails", "twin", "twic", "pigtail", "pigtails",
    "ponytail", "ponytails", "sidetail", "sidetails", "braid", "braids", "bang", "bangs", "fringe",
    "ahoge", "forelock", "sidelock", "sidelocks", "sideburn", "sideburns", "backhair", "fronthair",
    "sidehair", "rearhair", "longhair", "shorthair", "strand", "strands", "tress", "tresses",
    "antenna", "tuft", "mane", "fur",
    # Skirt / Cloth / Garments
    "skirt", "skirts", "dress", "apron", "frill", "frills", "ruffle", "ruffles", "pleat", "pleats",
    "hem", "flounce", "tutu", "kilt", "kimono", "hakama", "obi", "loincloth", "tabard", "tasset",
    "tassets", "flap", "flaps", "drape", "cloth",
    # Tie / Cape / Scarf / Sleeve
    "tie", "necktie", "cravat", "bowtie", "scarf", "muffler", "shawl", "stole", "cape", "cloak",
    "mantle", "coat", "coattail", "coattails", "jacket", "cardigan", "robe", "trench", "veil",
    "hood", "sleeve", "sleeves", "cuff", "cuffs",
    # Ribbon / Accessories / Dangles
    "ribbon", "ribbons", "bow", "sash", "tassel", "tassels", "strap", "straps", "belt", "cord",
    "string", "lace", "chain", "pendant", "earring", "earrings", "pierce", "charm", "amulet",
    "bell", "keychain", "badge", "medal", "dangle", "jiggle", "spring", "plume", "feather",
    # Tails / Wings / Ears / Chest
    "tail", "tails", "wing", "wings", "ear", "ears", "kemonomimi", "breast", "breasts", "bust",
    "boob", "boobs", "oppai", "mune",
}
_PHYSICS_JP_SUBSTRINGS = (
    # Hair (half-width katakana matches via NFKC)
    "髪", "ヘア", "ヘアー", "ツイン", "おさげ", "三つ編み", "みつあみ", "ポニー", "ポニテ",
    "サイドテール", "前髪", "まえがみ", "後髪", "後ろ髪", "うしろ髪", "うしろがみ", "横髪",
    "よこがみ", "側髪", "もみあげ", "揉み上げ", "襟足", "えりあし", "アホ毛", "あほ毛", "あほげ",
    "後れ毛", "おくれ毛", "毛束", "触覚", "触角",
    # Skirt / Dress / Cape / Sleeve / Tie
    "スカート", "ドレス", "裾", "すそ", "フリル", "エプロン", "前垂れ", "袴", "着物", "振袖",
    "帯", "ネクタイ", "スカーフ", "マフラー", "ストール", "マント", "ケープ", "コート",
    "ジャケット", "カーディガン", "羽織", "ローブ", "ベール", "フード", "袖", "そで",
    # Ribbon / Accessory / Tail / Wing / Ear / Chest
    "リボン", "りぼん", "蝶結び", "タッセル", "房", "紐", "ひも", "ストラップ", "ベルト",
    "チェーン", "鎖", "ピアス", "イヤリング", "ネックレス", "ペンダント", "チャーム", "アクセ",
    "羽", "翼", "尻尾", "しっぽ", "シッポ", "胸", "乳", "バスト", "おっぱい", "耳", "みみ",
    "猫耳", "うさ耳", "狐耳", "ケモ耳",
)
_MMD_CORE_SUBSTRINGS = (
    "全ての親", "センター", "グルーブ", "腰", "上半身", "下半身",
    "首", "頭", "肩", "腕", "ひじ", "肘", "手首", "手",
    "足", "ひざ", "膝", "足首", "つま先", "脛", "すね", "腿", "もも", "太もも", "ふくらはぎ",
    "鎖骨", "背骨", "腹", "胴", "目", "両目", "視線", "眉", "まぶた", "瞼", "まつげ", "睫毛",
    "口", "舌", "歯", "顔", "頬", "ほほ", "顎", "あご", "鼻", "瞳", "眼球",
)
_CORE_TOKENS = {
    "root", "hips", "hip", "pelvis", "spine", "chest", "torso", "abdomen", "waist", "ribs",
    "ribcage", "neck", "head", "skull", "cranium", "face", "shoulder", "clavicle", "collar",
    "scapula", "arm", "forearm", "upperarm", "lowerarm", "elbow", "hand", "wrist", "palm",
    "leg", "thigh", "calf", "shin", "upleg", "upperleg", "lowerleg", "knee", "femur", "tibia",
    "foot", "ankle", "toe", "toebase", "heel", "ball", "butt", "glute", "eye", "eyes", "iris",
    "pupil", "eyeball", "lid", "lids", "eyelid", "eyelids", "brow", "brows", "eyebrow", "eyebrows",
    "lash", "lashes", "eyelash", "eyelashes", "jaw", "chin", "cheek", "cheeks", "lip", "lips",
    "mouth", "nose", "nostril", "forehead", "temple", "teeth", "tooth", "tongue", "bip",
}


def normalize_bone_name(name: str) -> str:
    """Normalize half-width katakana and full-width ASCII/punctuation via Unicode NFKC."""
    return unicodedata.normalize("NFKC", name) if name else ""


def is_rigify_mech_or_org(name: str) -> bool:
    """Return True if bone name carries Rigify non-deforming mechanism/ORG/widget prefixes."""
    low = normalize_bone_name(name).lower()
    return low.startswith(_RIGIFY_NON_DEFORM_PREFIXES)


def split_bone_tokens(name: str) -> List[str]:
    """Tokenize NFKC-normalized bone name on separators, camelCase, acronyms, digits, and CJK/ASCII boundaries."""
    s = normalize_bone_name(name)
    tokens: List[str] = []
    cur: List[str] = []
    seps = set("_.:- /\\")

    def is_lower(c: str) -> bool:
        return "a" <= c <= "z"

    def is_upper(c: str) -> bool:
        return "A" <= c <= "Z"

    def is_digit(c: str) -> bool:
        return "0" <= c <= "9"

    def is_alpha(c: str) -> bool:
        return is_lower(c) or is_upper(c)

    def is_ascii_alnum(c: str) -> bool:
        return is_alpha(c) or is_digit(c)

    n = len(s)
    for i, c in enumerate(s):
        if c in seps:
            if cur:
                tokens.append("".join(cur).lower())
                cur.clear()
            continue
        if cur:
            prev = s[i - 1]
            camel_split = is_lower(prev) and is_upper(c)
            acronym_split = is_upper(prev) and is_upper(c) and (i + 1 < n and is_lower(s[i + 1]))
            digit_split = (is_alpha(prev) and is_digit(c)) or (is_digit(prev) and is_alpha(c))
            script_split = is_ascii_alnum(prev) != is_ascii_alnum(c)
            if camel_split or acronym_split or digit_split or script_split:
                tokens.append("".join(cur).lower())
                cur.clear()
        cur.append(c)

    if cur:
        tokens.append("".join(cur).lower())
    return tokens


def is_helper_bone_name(name: str) -> bool:
    norm = normalize_bone_name(name)
    low = norm.lower()
    if "_shadow" in low or "_dummy" in low or low.startswith("shadow") or low.startswith("dummy"):
        return True
    toks = set(split_bone_tokens(norm))
    return bool(toks & _HELPER_TOKENS)


def should_exclude_smart_bone(name: str, exclude_fingers: bool = True, exclude_ik: bool = True) -> bool:
    norm = normalize_bone_name(name)
    if is_helper_bone_name(norm):
        return True
    if exclude_ik and is_rigify_mech_or_org(norm):
        return True

    toks = set(split_bone_tokens(norm))

    has_physics_kw = bool(toks & _PHYSICS_KW_TOKENS) or any(jp in norm for jp in _PHYSICS_JP_SUBSTRINGS)

    if exclude_ik:
        if ("IK" in norm and norm.endswith("IK")) or ("捩" in norm) or ("補" in norm) or bool(toks & _IK_TOKENS):
            return True

    if exclude_fingers:
        if (
            ("指" in norm)
            or bool(toks & _FINGER_TOKENS)
            or ("ring" in toks and "ear" not in toks)
            or ("middle" in toks and not has_physics_kw)
        ):
            return True

    if has_physics_kw:
        return False

    if any(k in norm for k in _MMD_CORE_SUBSTRINGS):
        return True

    return bool(toks & _CORE_TOKENS)


def classify_smart_chain(first_bone_name: str, parent_bone_name: str) -> Tuple[str, str]:
    """Return (group_name, preset_id) using NFKC-normalized multilingual heuristics."""
    norm = normalize_bone_name(first_bone_name)
    pnorm = normalize_bone_name(parent_bone_name)
    low = norm.lower()
    plow = pnorm.lower()
    toks = set(split_bone_tokens(norm))
    ptoks = set(split_bone_tokens(pnorm))
    has_hair_base = ("hair" in low) or ("髪" in norm) or ("ヘア" in norm) or ("ヘアー" in norm)

    if (
        toks & {"skirt", "skirts", "dress", "apron", "frill", "frills", "ruffle", "ruffles", "pleat", "pleats", "hem", "flounce", "tutu", "kilt", "hakama", "loincloth", "tabard", "tasset", "tassets"}
        or any(k in norm for k in ("スカート", "ドレス", "裾", "すそ", "フリル", "エプロン", "前垂れ", "袴"))
    ):
        return ("Skirt", "SKIRT_CLOTH")
    if (toks & {"tie", "necktie", "cravat", "bowtie"}) or ("ネクタイ" in norm) or ("タイ" in norm and "タイツ" not in norm and "スタイル" not in norm):
        return ("Tie", "SKIRT_CLOTH")
    if (
        toks & {"cape", "cloak", "mantle", "coat", "coattail", "coattails", "jacket", "cardigan", "robe", "trench", "scarf", "muffler", "shawl", "stole", "veil", "hood", "kimono"}
        or any(k in norm for k in ("マント", "ケープ", "コート", "ジャケット", "カーディガン", "羽織", "ローブ", "スカーフ", "マフラー", "ストール", "ベール", "フード", "着物"))
    ):
        return ("Cape", "SKIRT_CLOTH")
    if (toks & {"sleeve", "sleeves", "cuff", "cuffs"}) or any(k in norm for k in ("袖", "そで", "振袖")):
        return ("Sleeve", "SKIRT_CLOTH")
    if (
        toks & {"ribbon", "ribbons", "bow", "sash", "tassel", "tassels", "strap", "straps", "belt", "obi", "cord", "lace"}
        or any(k in norm for k in ("リボン", "りぼん", "蝶結び", "帯", "タッセル", "房", "紐", "ひも", "ストラップ", "ベルト"))
    ):
        return ("Ribbon", "HAIR_ANIME")
    if ("hairline" in toks) or ("hair" in toks and "line" in toks):
        return ("HairRibbons", "HAIR_SILKY")
    if (
        toks & {"twintail", "twintails", "twin", "twic", "pigtail", "pigtails", "ponytail", "ponytails", "sidetail", "sidetails", "braid", "braids"}
        or any(k in norm for k in ("ツイン", "おさげ", "ポニー", "ポニテ", "サイドテール", "三つ編み", "みつあみ"))
    ):
        return ("Twintails", "HAIR_SILKY")
    if (
        toks & {"bang", "bangs", "fringe", "ahoge", "forelock", "fronthair"}
        or any(k in norm for k in ("前髪", "まえがみ", "アホ毛", "あほ毛", "あほげ"))
        or (has_hair_base and ("前" in norm or bool(toks & {"front", "fore"}) or "front" in low))
    ):
        return ("Bangs", "HAIR_ANIME")
    if (
        toks & {"backhair", "rearhair"}
        or any(k in norm for k in ("後髪", "後ろ髪", "うしろ髪", "うしろがみ", "襟足", "えりあし", "後れ毛", "おくれ毛"))
        or (has_hair_base and ("後" in norm or bool(toks & {"back", "rear", "nape"})))
    ):
        return ("BackHair", "HAIR_ANIME")
    if (
        toks & {"sidehair", "sidelock", "sidelocks", "sideburn", "sideburns"}
        or any(k in norm for k in ("横髪", "よこがみ", "側髪", "もみあげ", "揉み上げ", "触覚", "触角"))
        or (has_hair_base and ("横" in norm or "側" in norm or bool(toks & {"side", "left", "right", "cheek"})))
    ):
        return ("SideHair", "HAIR_ANIME")
    if has_hair_base or ("毛束" in norm):
        return ("Hair", "HAIR_SILKY")
    if (toks & {"tail", "tails"}) or any(k in norm for k in ("尻尾", "しっぽ", "シッポ")):
        return ("Tail", "TAIL_TENTACLE")
    if (toks & {"wing", "wings", "plume", "feather"}) or any(k in norm for k in ("翼", "羽")):
        return ("Wings", "HAIR_ANIME")
    if (toks & {"ear", "ears", "kemonomimi"}) or any(k in norm for k in ("耳", "みみ")):
        return ("Ears", "HAIR_ANIME")
    if (toks & {"breast", "breasts", "bust", "boob", "boobs", "oppai", "mune"}) or any(k in norm for k in ("胸", "乳", "バスト", "おっぱい")):
        return ("Chest", "RIGID_ACCESSORY")
    if (
        toks & {"earring", "earrings", "pierce", "pendant", "chain", "charm", "amulet", "bell", "keychain", "badge", "medal"}
        or any(k in norm for k in ("ピアス", "イヤリング", "ネックレス", "ペンダント", "チェーン", "鎖", "チャーム", "アクセ"))
    ):
        return ("Accessory", "RIGID_ACCESSORY")
    if (
        (pnorm in ("頭", "DEF-spine.006", "ORG-spine.006", "spine.006"))
        or (plow == "head")
        or ("head" in ptoks and not is_rigify_mech_or_org(pnorm))
    ):
        return ("Hair", "HAIR_SILKY")
    return ("Misc", "HAIR_SILKY")


def expand_chain_bones(arm_data, root_bone_name: str, end_bone_name: str = "") -> List[str]:
    """Expand a chain config into an ordered list of bone names (root -> end or BFS subtree)."""
    bones = arm_data.bones
    if not root_bone_name or root_bone_name not in bones:
        return []

    if end_bone_name:
        if end_bone_name not in bones:
            return []
        path: List[str] = []
        cur = bones[end_bone_name]
        while cur is not None:
            path.append(cur.name)
            if cur.name == root_bone_name:
                path.reverse()
                return path
            cur = cur.parent
        return []

    # BFS subtree from root_bone_name
    result: List[str] = []
    q = deque([bones[root_bone_name]])
    while q:
        cur = q.popleft()
        result.append(cur.name)
        for ch in cur.children:
            q.append(ch)
    return result


def _collect_armature_vertex_weights(arm_obj) -> Tuple[Dict[str, int], bool]:
    """Return (bone_name -> weighted vertex count, has_bound_meshes) for meshes driven by arm_obj."""
    try:
        import bpy
    except Exception:
        return ({}, False)

    vg_verts: Dict[str, int] = {}
    has_bound = False
    for obj in getattr(bpy.data, "objects", ()):
        if getattr(obj, "type", None) != "MESH" or getattr(obj, "data", None) is None:
            continue
        bound = (obj.parent == arm_obj)
        if not bound:
            for mod in getattr(obj, "modifiers", ()):
                if getattr(mod, "type", None) == "ARMATURE" and getattr(mod, "object", None) == arm_obj:
                    bound = True
                    break
        if not bound:
            continue
        has_bound = True
        vgs = {g.index: g.name for g in getattr(obj, "vertex_groups", ())}
        if not vgs:
            continue
        for v in obj.data.vertices:
            for g in v.groups:
                if g.weight > 1e-4:
                    bname = vgs.get(g.group)
                    if bname:
                        vg_verts[bname] = vg_verts.get(bname, 0) + 1
    return (vg_verts, has_bound)


def is_leaf_tip_marker_bone(
    bone,
    vg_verts: Dict[str, int],
    has_bound_meshes: bool,
    chain_has_weights: bool,
) -> bool:
    """Return True if a childless leaf bone is a pure rig tip/end marker with no geometry below."""
    if len(bone.children) != 0:
        return False
    if not getattr(bone, "use_deform", True):
        return True
    norm = normalize_bone_name(bone.name)
    toks = set(split_bone_tokens(norm))
    if bool(toks & _END_TIP_TOKENS) or norm.endswith("先"):
        return True
    if has_bound_meshes and chain_has_weights and vg_verts.get(bone.name, 0) == 0:
        return True
    return False


def smart_detect_physics_chains(
    arm_obj,
    exclude_fingers: bool = True,
    exclude_ik: bool = True,
    trim_leaf_tip_bones: bool = True,
) -> int:
    """Auto-detect physics bone chains (hair, skirt, tie, ribbons, etc.) on arm_obj."""
    from ..properties import refresh_groups_cache, set_syncing_ui

    arm_data = arm_obj.data
    sim_pg = arm_obj.xpbd_bone_physics
    bones = arm_data.bones

    vg_verts: Dict[str, int] = {}
    has_bound_meshes = False
    if trim_leaf_tip_bones:
        vg_verts, has_bound_meshes = _collect_armature_vertex_weights(arm_obj)

    covered: Set[str] = set()
    for ch in sim_pg.chains:
        for bname in expand_chain_bones(arm_data, ch.root_bone, ch.end_bone):
            covered.add(bname)

    def get_real_children(bone):
        return [c for c in bone.children if not is_helper_bone_name(c.name)]

    added = 0
    set_syncing_ui(True)
    try:
        for b in bones:
            bname = b.name
            if bname in covered:
                continue
            if should_exclude_smart_bone(bname, exclude_fingers, exclude_ik):
                continue

            p = b.parent
            parent_allows_start = (p is None) or (p.name in covered)
            if not parent_allows_start:
                if should_exclude_smart_bone(p.name, exclude_fingers, exclude_ik):
                    parent_allows_start = True
                elif len(get_real_children(p)) != 1:
                    parent_allows_start = True
            if not parent_allows_start:
                continue

            seq = []
            cur = b
            while cur is not None and cur.name not in covered:
                if should_exclude_smart_bone(cur.name, exclude_fingers, exclude_ik):
                    break
                seq.append(cur)
                rc = get_real_children(cur)
                if len(rc) != 1:
                    break
                cur = rc[0]

            if len(seq) < 2:
                continue

            trimmed_leaf = None
            if trim_leaf_tip_bones and len(seq) >= 2:
                chain_has_weights = any(vg_verts.get(sb.name, 0) > 0 for sb in seq[:-1])
                if is_leaf_tip_marker_bone(seq[-1], vg_verts, has_bound_meshes, chain_has_weights):
                    trimmed_leaf = seq.pop()

            if len(seq) == 0 or (len(seq) < 2 and p is None):
                continue

            if len(seq) >= 2:
                len_sum = 0.0
                for i in range(len(seq) - 1):
                    len_sum += (seq[i + 1].head_local - seq[i].head_local).length
                avg_seg_len = len_sum / float(len(seq) - 1)
            elif trimmed_leaf is not None:
                avg_seg_len = max(0.01, (trimmed_leaf.head_local - seq[0].head_local).length)
            else:
                avg_seg_len = max(0.01, float(getattr(seq[0], "length", 0.05)))

            first_name = seq[0].name
            parent_name = p.name if p is not None else ""
            group_name, preset = classify_smart_chain(first_name, parent_name)

            root_bone = seq[0].name
            end_bone = seq[-1].name

            cfg = sim_pg.chains.add()
            cfg.enabled = True
            cfg.root_bone = root_bone
            cfg.end_bone = end_bone
            cfg.chain_name = first_name
            cfg.group_name = group_name
            apply_smart_group_tuning(cfg, group_name, preset, avg_seg_len)

            for sbone in seq:
                covered.add(sbone.name)
            if trimmed_leaf is not None:
                covered.add(trimmed_leaf.name)
            added += 1

        if added > 0:
            sim_pg.enable_self_collision = True
            sim_pg.is_setup = True
    finally:
        set_syncing_ui(False)

    if added > 0:
        refresh_groups_cache(sim_pg)
    return added


def apply_single_bone_default_dimensions(cfg, arm_data, root_bone_name: str, end_bone_name: str = "") -> bool:
    """Tune default Capsule/Box dimensions when a chain spans a single bone (head -> tail)."""
    if arm_data is None or not root_bone_name:
        return False
    seq = expand_chain_bones(arm_data, root_bone_name, end_bone_name)
    if len(seq) != 1:
        return False
    bone = arm_data.bones.get(seq[0])
    if bone is None:
        return False
    blen = float(getattr(bone, "length", 0.05))
    cfg.capsule_length_scale = 0.75
    box_sz = list(cfg.box_size)
    box_sz[1] = clamp(blen * 0.90, 0.02, 1.5)
    cfg.box_size = tuple(box_sz)
    return True


def add_chain_from_root_bone(arm_obj, root_bone_name: str, preset: str = "HAIR_SILKY", group_name: str = ""):
    """Create a physics chain rooted at root_bone_name (expanding subtree)."""
    from ..properties import refresh_groups_cache, set_syncing_ui
    from .presets import apply_chain_preset

    sim_pg = arm_obj.xpbd_bone_physics
    set_syncing_ui(True)
    try:
        cfg = sim_pg.chains.add()
        cfg.enabled = True
        cfg.root_bone = root_bone_name
        cfg.end_bone = ""
        cfg.chain_name = root_bone_name
        cfg.group_name = group_name or root_bone_name
        apply_chain_preset(cfg, preset)
        apply_single_bone_default_dimensions(cfg, arm_obj.data, root_bone_name, "")
        sim_pg.is_setup = True
    finally:
        set_syncing_ui(False)
    refresh_groups_cache(sim_pg)
    return cfg


def _collect_existing_link_keys(sim_pg) -> Set[Tuple[str, str]]:
    existing: Set[Tuple[str, str]] = set()
    for nl in sim_pg.neighbor_links:
        if nl.bone_a and nl.bone_b:
            a, b = (nl.bone_a, nl.bone_b) if nl.bone_a < nl.bone_b else (nl.bone_b, nl.bone_a)
            existing.add((a, b))
    return existing


def _add_single_neighbor_link(
    sim_pg,
    bone_a: str,
    bone_b: str,
    stretch_compliance: float,
    compress_compliance: float,
    existing: Set[Tuple[str, str]],
) -> bool:
    if not bone_a or not bone_b or bone_a == bone_b:
        return False
    key = (bone_a, bone_b) if bone_a < bone_b else (bone_b, bone_a)
    if key in existing:
        return False
    existing.add(key)
    nl = sim_pg.neighbor_links.add()
    nl.enabled = True
    nl.bone_a = bone_a
    nl.bone_b = bone_b
    nl.stretch_compliance = float(stretch_compliance)
    nl.compress_compliance = float(compress_compliance)
    nl.rest_length_scale = 1.0
    return True


def _add_links_between_sequences(
    sim_pg,
    c0: Sequence[str],
    c1: Sequence[str],
    stretch_compliance: float,
    compress_compliance: float,
    existing: Set[Tuple[str, str]],
    add_shear_links: bool = False,
    shear_compliance: float = 0.004,
) -> int:
    added = 0
    min_len = min(len(c0), len(c1))
    for d in range(0, min_len):
        if _add_single_neighbor_link(sim_pg, c0[d], c1[d], stretch_compliance, compress_compliance, existing):
            added += 1
        if add_shear_links and (d + 1) < min_len:
            shear_comp_compress = shear_compliance * 6.0
            if _add_single_neighbor_link(sim_pg, c0[d], c1[d + 1], shear_compliance, shear_comp_compress, existing):
                added += 1
            if _add_single_neighbor_link(sim_pg, c0[d + 1], c1[d], shear_compliance, shear_comp_compress, existing):
                added += 1
    return added


def auto_generate_cross_links_angular(
    arm_obj,
    chain_indices: Sequence[int],
    close_loop: bool = True,
    stretch_compliance: float = 0.0004,
    compress_compliance: float = 0.15,
    add_shear_links: bool = True,
    shear_compliance: float = 0.004,
) -> int:
    """Sort selected chains radially around centroid and connect adjacent columns (+ shear)."""
    from ..properties import set_syncing_ui

    arm_data = arm_obj.data
    sim_pg = arm_obj.xpbd_bone_physics
    if len(chain_indices) < 2:
        return 0

    items = []
    centroid = Vector((0.0, 0.0, 0.0))
    dir_sum = Vector((0.0, 0.0, 0.0))
    for idx in chain_indices:
        if idx < 0 or idx >= len(sim_pg.chains):
            continue
        ch = sim_pg.chains[idx]
        seq = expand_chain_bones(arm_data, ch.root_bone, ch.end_bone)
        if seq:
            anchor = arm_data.bones[seq[0]].head_local.copy()
            tip = arm_data.bones[seq[-1]].head_local.copy() if len(seq) >= 2 else arm_data.bones[seq[0]].tail_local.copy()
            centroid += anchor
            dir_sum += (tip - anchor)
            items.append({"bones": seq, "anchor": anchor, "angle": 0.0})

    if len(items) < 2:
        return 0

    centroid /= float(len(items))
    up_axis = dir_sum.normalized() if dir_sum.length > 1e-4 else Vector((0.0, 0.0, -1.0))
    ref = Vector((1.0, 0.0, 0.0)) if abs(up_axis.x) < 0.8 else Vector((0.0, 1.0, 0.0))
    e1 = (ref - up_axis * ref.dot(up_axis)).normalized()
    e2 = up_axis.cross(e1).normalized()

    for it in items:
        off = it["anchor"] - centroid
        it["angle"] = math.atan2(off.dot(e2), off.dot(e1))
    items.sort(key=lambda x: x["angle"])

    existing = _collect_existing_link_keys(sim_pg)
    added = 0
    set_syncing_ui(True)
    try:
        pair_count = len(items) if close_loop else len(items) - 1
        for c in range(pair_count):
            added += _add_links_between_sequences(
                sim_pg,
                items[c]["bones"],
                items[(c + 1) % len(items)]["bones"],
                stretch_compliance,
                compress_compliance,
                existing,
                add_shear_links=add_shear_links,
                shear_compliance=shear_compliance,
            )
    finally:
        set_syncing_ui(False)
    return added


def auto_generate_cross_links_nearest(
    arm_obj,
    chain_indices: Sequence[int],
    neighbors_per_chain: int = 2,
    stretch_compliance: float = 0.002,
    compress_compliance: float = 0.05,
) -> int:
    """Link each chain to its K nearest neighboring chains."""
    from ..properties import set_syncing_ui

    arm_data = arm_obj.data
    sim_pg = arm_obj.xpbd_bone_physics
    if len(chain_indices) < 2:
        return 0

    items = []
    for idx in chain_indices:
        if idx < 0 or idx >= len(sim_pg.chains):
            continue
        ch = sim_pg.chains[idx]
        seq = expand_chain_bones(arm_data, ch.root_bone, ch.end_bone)
        if seq:
            items.append((seq, arm_data.bones[seq[0]].head_local.copy()))
    if len(items) < 2:
        return 0

    existing = _collect_existing_link_keys(sim_pg)
    k_max = max(1, int(neighbors_per_chain))
    added = 0
    set_syncing_ui(True)
    try:
        for i in range(len(items)):
            dists = []
            for j in range(len(items)):
                if i == j:
                    continue
                dists.append(((items[i][1] - items[j][1]).length, j))
            dists.sort(key=lambda x: x[0])
            if not dists:
                continue
            max_dist = max(0.16, dists[0][0] * 2.5)
            linked = 0
            for d, j in dists:
                if linked >= k_max or d > max_dist:
                    break
                linked += 1
                added += _add_links_between_sequences(
                    sim_pg, items[i][0], items[j][0], stretch_compliance, compress_compliance, existing
                )
    finally:
        set_syncing_ui(False)
    return added


_COLLIDER_CTRL_TOKENS = {
    "ik", "fk", "tweak", "pole", "target", "ctrl", "control",
    "roll", "spin", "parent", "widget", "mch", "vis", "wgt",
}


def _find_bone_any(arm_data, exact_names: Sequence[str], suffix_tokens: Sequence[str] = ()) -> Optional[str]:
    bones = arm_data.bones
    # 1. Exact case-sensitive match
    for n in exact_names:
        if n in bones:
            return n

    # 2. NFKC case-insensitive exact match (prefers deforming bones, skips non-Rigify-ORG mechanisms)
    norm_map: Dict[str, str] = {}
    for b in bones:
        if is_helper_bone_name(b.name):
            continue
        low = normalize_bone_name(b.name).lower()
        if low.startswith(("mch-", "mch_", "vis-", "vis_", "wgt-", "wgt_")):
            continue
        prev = norm_map.get(low)
        if prev is None or (getattr(b, "use_deform", False) and not getattr(bones[prev], "use_deform", False)):
            norm_map[low] = b.name

    for n in exact_names:
        n_low = normalize_bone_name(n).lower()
        if n_low in norm_map:
            return norm_map[n_low]

    # 3. Token / separator-aware suffix fallback (prefers use_deform=True, skips control/MCH bones)
    if suffix_tokens:
        sfx_lows = [normalize_bone_name(s).lower() for s in suffix_tokens]
        for deform_only in (True, False):
            for b in bones:
                if deform_only and not getattr(b, "use_deform", False):
                    continue
                if is_helper_bone_name(b.name) or is_rigify_mech_or_org(b.name):
                    continue
                norm = normalize_bone_name(b.name)
                toks = split_bone_tokens(norm)
                if any(t in _COLLIDER_CTRL_TOKENS for t in toks):
                    continue
                low = norm.lower()
                last_tok = toks[-1] if toks else ""
                for sfx in sfx_lows:
                    if (
                        low == sfx
                        or last_tok == sfx
                        or any(low.endswith(sep + sfx) for sep in ("_", ".", "-", ":", "/", " "))
                    ):
                        return b.name
    return None


def _check_and_tune_tie_chest_clearance(arm_obj) -> None:
    """Ensure front Tie rest bones do not overlap Col_Chest in Blender (-Y forward)."""
    arm_data = arm_obj.data
    sim_pg = arm_obj.xpbd_bone_physics
    chest_col = None
    for c in sim_pg.colliders:
        if c.name == "Col_Chest":
            chest_col = c
            break
    if chest_col is None or not chest_col.bone_name or chest_col.bone_name not in arm_data.bones:
        return

    chest_bone = arm_data.bones[chest_col.bone_name]
    offset_m = Matrix.LocRotScale(
        Vector(chest_col.offset_location),
        Euler(chest_col.offset_rotation_euler, "XYZ").to_quaternion(),
        Vector((1.0, 1.0, 1.0)),
    )
    chest_arm_mat = chest_bone.matrix_local @ offset_m
    chest_pos = chest_arm_mat.translation
    chest_fwd_ext = (
        chest_col.box_size[2] * 0.5
        if chest_col.shape_type in ("BOX", "ROUNDED_BOX")
        else chest_col.radius
    )

    for tname in ("Tie_0_1", "Tie_2_1", "Tie_5_1"):
        if tname not in arm_data.bones:
            continue
        tie_pos = arm_data.bones[tname].head_local
        # In Blender Z-up (-Y forward), tie is in front when chest_pos.y - tie_pos.y > 0
        d_fwd = chest_pos.y - tie_pos.y
        req = chest_fwd_ext + 0.008
        if d_fwd < req:
            inv_b = chest_bone.matrix_local.to_3x3().inverted()
            push_arm = Vector((0.0, req - d_fwd, 0.0))  # Push Col_Chest toward +Y (back)
            cur_off = Vector(chest_col.offset_location)
            chest_col.offset_location = tuple(cur_off + (inv_b @ push_arm))
            break


def auto_generate_humanoid_colliders(
    arm_obj,
    include_waist_guard: bool = True,
    include_floor: bool = True,
) -> int:
    """Auto-generate Head, Neck, Chest, Torso, Pelvis, Arms, Legs, WaistGuard, and Floor colliders."""
    from ..properties import set_syncing_ui

    arm_data = arm_obj.data
    bones = arm_data.bones
    sim_pg = arm_obj.xpbd_bone_physics

    b_head = _find_bone_any(
        arm_data,
        ("頭", "Head", "DEF-spine.006", "ORG-spine.006", "J_Bip_C_Head", "mixamorig:Head", "spine.006", "Bip01 Head", "Bip001 Head"),
        ("head", "spine.006"),
    )
    b_neck = _find_bone_any(
        arm_data,
        ("首", "Neck", "DEF-spine.005", "DEF-spine.004", "ORG-spine.005", "ORG-spine.004", "J_Bip_C_Neck", "mixamorig:Neck", "spine.005", "spine.004", "neck_01", "Bip01 Neck", "Bip001 Neck"),
        ("neck",),
    )
    b_upper_chest = _find_bone_any(
        arm_data,
        ("上半身2", "上半身3", "UpperChest", "DEF-spine.003", "ORG-spine.003", "J_Bip_C_UpperChest", "mixamorig:Spine2", "Chest", "spine_03", "spine.003", "Bip01 Spine2", "Bip001 Spine2"),
    )
    b_spine = _find_bone_any(
        arm_data,
        ("上半身", "Spine", "DEF-spine.002", "DEF-spine.001", "ORG-spine.002", "ORG-spine.001", "J_Bip_C_Chest", "J_Bip_C_Spine", "mixamorig:Spine1", "mixamorig:Spine", "spine_02", "spine_01", "spine.002", "spine.001", "Bip01 Spine1", "Bip01 Spine", "Bip001 Spine1", "Bip001 Spine"),
    )
    b_pelvis = _find_bone_any(
        arm_data,
        ("下半身", "腰", "Hips", "Pelvis", "DEF-spine", "ORG-spine", "J_Bip_C_Hips", "mixamorig:Hips", "spine", "pelvis", "Bip01 Pelvis", "Bip001 Pelvis"),
    )

    b_ua_l = _find_bone_any(
        arm_data,
        ("腕.L", "左腕", "LeftUpperArm", "DEF-upper_arm.L", "ORG-upper_arm.L", "J_Bip_L_UpperArm", "mixamorig:LeftArm", "upper_arm.L", "upperarm_l", "Bip01 L UpperArm", "Bip001 L UpperArm"),
    )
    b_shd_l = _find_bone_any(
        arm_data,
        ("肩.L", "左肩", "LeftShoulder", "DEF-shoulder.L", "ORG-shoulder.L", "J_Bip_L_Shoulder", "mixamorig:LeftShoulder", "shoulder.L", "clavicle_l", "Bip01 L Clavicle", "Bip001 L Clavicle"),
    )
    b_fa_l = _find_bone_any(
        arm_data,
        ("ひじ.L", "左ひじ", "肘.L", "左肘", "LeftLowerArm", "DEF-forearm.L", "ORG-forearm.L", "J_Bip_L_LowerArm", "mixamorig:LeftForeArm", "forearm.L", "lowerarm_l", "Bip01 L Forearm", "Bip001 L Forearm"),
    )
    b_ha_l = _find_bone_any(
        arm_data,
        ("手首.L", "左手首", "手.L", "左手", "LeftHand", "DEF-hand.L", "ORG-hand.L", "J_Bip_L_Hand", "mixamorig:LeftHand", "hand.L", "hand_l", "Bip01 L Hand", "Bip001 L Hand"),
    )

    b_ua_r = _find_bone_any(
        arm_data,
        ("腕.R", "右腕", "RightUpperArm", "DEF-upper_arm.R", "ORG-upper_arm.R", "J_Bip_R_UpperArm", "mixamorig:RightArm", "upper_arm.R", "upperarm_r", "Bip01 R UpperArm", "Bip001 R UpperArm"),
    )
    b_shd_r = _find_bone_any(
        arm_data,
        ("肩.R", "右肩", "RightShoulder", "DEF-shoulder.R", "ORG-shoulder.R", "J_Bip_R_Shoulder", "mixamorig:RightShoulder", "shoulder.R", "clavicle_r", "Bip01 R Clavicle", "Bip001 R Clavicle"),
    )
    b_fa_r = _find_bone_any(
        arm_data,
        ("ひじ.R", "右ひじ", "肘.R", "右肘", "RightLowerArm", "DEF-forearm.R", "ORG-forearm.R", "J_Bip_R_LowerArm", "mixamorig:RightForeArm", "forearm.R", "lowerarm_r", "Bip01 R Forearm", "Bip001 R Forearm"),
    )
    b_ha_r = _find_bone_any(
        arm_data,
        ("手首.R", "右手首", "手.R", "右手", "RightHand", "DEF-hand.R", "ORG-hand.R", "J_Bip_R_Hand", "mixamorig:RightHand", "hand.R", "hand_r", "Bip01 R Hand", "Bip001 R Hand"),
    )

    b_th_l = _find_bone_any(
        arm_data,
        ("足.L", "左足", "太もも.L", "LeftUpperLeg", "DEF-thigh.L", "ORG-thigh.L", "J_Bip_L_UpperLeg", "mixamorig:LeftUpLeg", "thigh.L", "thigh_l", "Bip01 L Thigh", "Bip001 L Thigh"),
    )
    b_sh_l = _find_bone_any(
        arm_data,
        ("ひざ.L", "左ひざ", "膝.L", "左膝", "LeftLowerLeg", "DEF-shin.L", "ORG-shin.L", "J_Bip_L_LowerLeg", "mixamorig:LeftLeg", "shin.L", "calf_l", "Bip01 L Calf", "Bip001 L Calf"),
    )
    b_ft_l = _find_bone_any(
        arm_data,
        ("足首.L", "左足首", "LeftFoot", "DEF-foot.L", "ORG-foot.L", "J_Bip_L_Foot", "mixamorig:LeftFoot", "foot.L", "foot_l", "Bip01 L Foot", "Bip001 L Foot"),
    )

    b_th_r = _find_bone_any(
        arm_data,
        ("足.R", "右足", "太もも.R", "RightUpperLeg", "DEF-thigh.R", "ORG-thigh.R", "J_Bip_R_UpperLeg", "mixamorig:RightUpLeg", "thigh.R", "thigh_r", "Bip01 R Thigh", "Bip001 R Thigh"),
    )
    b_sh_r = _find_bone_any(
        arm_data,
        ("ひざ.R", "右ひざ", "膝.R", "右膝", "RightLowerLeg", "DEF-shin.R", "ORG-shin.R", "J_Bip_R_LowerLeg", "mixamorig:RightLeg", "shin.R", "calf_r", "Bip01 R Calf", "Bip001 R Calf"),
    )
    b_ft_r = _find_bone_any(
        arm_data,
        ("足首.R", "右足首", "RightFoot", "DEF-foot.R", "ORG-foot.R", "J_Bip_R_Foot", "mixamorig:RightFoot", "foot.R", "foot_r", "Bip01 R Foot", "Bip001 R Foot"),
    )

    scale = 1.0
    if b_head and b_pelvis:
        torso_len = (bones[b_head].head_local - bones[b_pelvis].head_local).length
        scale = clamp(torso_len / 0.355, 0.35, 3.0)
    elif b_head:
        scale = clamp(bones[b_head].head_local.z / 1.40, 0.35, 3.0)

    existing_names = {c.name for c in sim_pg.colliders}
    added = 0

    def add_col(
        col_name: str,
        bone_name: Optional[str],
        shape: str,
        radius: float,
        height: float,
        arm_offset: Vector,
        desired_arm_basis: Matrix,
        box_size=(0.15, 0.15, 0.15),
        corner_radius: float = 0.03,
        layer: int = 1,
        friction: float = 0.25,
    ) -> None:
        nonlocal added
        if not bone_name or bone_name not in bones or col_name in existing_names:
            return
        bone = bones[bone_name]
        inv_bone_basis = bone.matrix_local.to_3x3().inverted()
        loc_off = inv_bone_basis @ arm_offset
        rot_off = (inv_bone_basis @ desired_arm_basis).to_euler("XYZ")

        col = sim_pg.colliders.add()
        col.enabled = True
        col.name = col_name
        col.shape_type = shape
        col.radius = float(radius)
        if shape == "CAPSULE":
            col.height = max(radius * 2.0, float(height))
        elif shape in ("BOX", "ROUNDED_BOX"):
            col.box_size = (float(box_size[0]), float(box_size[1]), float(box_size[2]))
            if shape == "ROUNDED_BOX":
                col.corner_radius = float(corner_radius)
        col.collision_layer = int(layer)
        col.friction = float(friction)
        col.restitution = 0.0
        col.attach_mode = "BONE"
        col.bone_name = bone_name
        col.offset_location = tuple(loc_off)
        col.offset_rotation_euler = tuple(rot_off)
        existing_names.add(col_name)
        added += 1

    def add_segment_capsule(
        col_name: str,
        bone_a: Optional[str],
        bone_b: Optional[str],
        radius: float,
        height_scale: float = 0.92,
    ) -> None:
        if not bone_a or not bone_b or bone_a not in bones or bone_b not in bones:
            return
        pa = bones[bone_a].head_local
        pb = bones[bone_b].head_local
        diff = pb - pa
        seg_len = diff.length
        if seg_len < 0.02:
            return
        q_align = quat_from_to(Vector((0.0, 1.0, 0.0)), diff / seg_len)
        add_col(
            col_name,
            bone_a,
            "CAPSULE",
            radius,
            seg_len * height_scale,
            diff * 0.5,
            q_align.to_matrix(),
        )

    set_syncing_ui(True)
    try:
        # Note: Godot offsets & identity bases rotated via R_GODOT_TO_BLENDER (+90 X) into Z-up
        add_col(
            "Col_Head",
            b_head,
            "SPHERE",
            0.088 * scale,
            0.2 * scale,
            gd_vec_to_bl((0.0, 0.092 * scale, 0.012 * scale)),
            R_GODOT_TO_BLENDER,
        )
        add_col(
            "Col_Neck",
            b_neck,
            "CAPSULE",
            0.040 * scale,
            0.105 * scale,
            gd_vec_to_bl((0.0, 0.020 * scale, 0.002 * scale)),
            R_GODOT_TO_BLENDER,
        )

        chest_bone = b_upper_chest if b_upper_chest else b_spine
        add_col(
            "Col_Chest",
            chest_bone,
            "ROUNDED_BOX",
            0.066 * scale,
            0.21 * scale,
            gd_vec_to_bl((0.0, 0.080 * scale, -0.028 * scale)),
            R_GODOT_TO_BLENDER,
            box_size=(0.172 * scale, 0.160 * scale, 0.092 * scale),
            corner_radius=0.034 * scale,
        )
        if b_spine and b_spine != chest_bone:
            add_col(
                "Col_Torso",
                b_spine,
                "ROUNDED_BOX",
                0.058 * scale,
                0.14 * scale,
                gd_vec_to_bl((0.0, 0.062 * scale, -0.022 * scale)),
                R_GODOT_TO_BLENDER,
                box_size=(0.144 * scale, 0.125 * scale, 0.084 * scale),
                corner_radius=0.032 * scale,
            )
        add_col(
            "Col_Pelvis",
            b_pelvis,
            "ROUNDED_BOX",
            0.058 * scale,
            0.16 * scale,
            gd_vec_to_bl((0.0, -0.085 * scale, -0.005 * scale)),
            R_GODOT_TO_BLENDER,
            box_size=(0.156 * scale, 0.136 * scale, 0.096 * scale),
            corner_radius=0.038 * scale,
        )

        add_segment_capsule("Col_Shoulder_L", b_shd_l, b_ua_l, 0.038 * scale, 1.15)
        add_segment_capsule("Col_Shoulder_R", b_shd_r, b_ua_r, 0.038 * scale, 1.15)

        add_segment_capsule("Col_UpperArm_L", b_ua_l, b_fa_l, 0.036 * scale)
        add_segment_capsule("Col_ForeArm_L", b_fa_l, b_ha_l, 0.028 * scale)
        add_col("Col_Hand_L", b_ha_l, "SPHERE", 0.030 * scale, 0.06 * scale, Vector(), R_GODOT_TO_BLENDER)

        add_segment_capsule("Col_UpperArm_R", b_ua_r, b_fa_r, 0.036 * scale)
        add_segment_capsule("Col_ForeArm_R", b_fa_r, b_ha_r, 0.028 * scale)
        add_col("Col_Hand_R", b_ha_r, "SPHERE", 0.030 * scale, 0.06 * scale, Vector(), R_GODOT_TO_BLENDER)

        add_segment_capsule("Col_Thigh_L", b_th_l, b_sh_l, 0.052 * scale, 0.96)
        add_segment_capsule("Col_Shin_L", b_sh_l, b_ft_l, 0.042 * scale, 0.94)
        add_segment_capsule("Col_Thigh_R", b_th_r, b_sh_r, 0.052 * scale, 0.96)
        add_segment_capsule("Col_Shin_R", b_sh_r, b_ft_r, 0.042 * scale, 0.94)

        if include_waist_guard and b_pelvis:
            add_col(
                "Col_TieSkirtGuard",
                b_pelvis,
                "ROUNDED_BOX",
                0.05 * scale,
                0.14 * scale,
                gd_vec_to_bl((0.0, -0.14 * scale, 0.048 * scale)),
                R_GODOT_TO_BLENDER,
                box_size=(0.14 * scale, 0.14 * scale, 0.06 * scale),
                corner_radius=0.025 * scale,
                layer=2,
                friction=0.2,
            )

        if include_floor and "Col_Floor" not in existing_names:
            c_floor = sim_pg.colliders.add()
            c_floor.enabled = True
            c_floor.name = "Col_Floor"
            c_floor.shape_type = "PLANE"
            c_floor.attach_mode = "WORLD"
            c_floor.collision_layer = 1
            c_floor.friction = 0.5
            c_floor.offset_location = (0.0, 0.0, 0.0)
            # Local +Y plane normal rotated +90 deg X -> World +Z
            c_floor.offset_rotation_euler = (math.radians(90.0), 0.0, 0.0)
            existing_names.add("Col_Floor")
            added += 1

        _check_and_tune_tie_chest_clearance(arm_obj)
        sim_pg.is_setup = True
        if len(sim_pg.colliders) > 0 and sim_pg.active_collider_index >= len(sim_pg.colliders):
            sim_pg.active_collider_index = 0
    finally:
        set_syncing_ui(False)

    return added


def swap_side_str(s: str) -> str:
    pairs = (
        (".L", ".R"),
        ("_L", "_R"),
        ("Left", "Right"),
        ("left", "right"),
        ("左", "右"),
    )
    for a, b in pairs:
        if s.endswith(a):
            return s[: -len(a)] + b
        if s.endswith(b):
            return s[: -len(b)] + a
        if a in s:
            return s.replace(a, b, 1)
        if b in s:
            return s.replace(b, a, 1)
    for a, b in ((".l", ".r"), ("_l", "_r")):
        if s.endswith(a):
            return s[: -len(a)] + b
        if s.endswith(b):
            return s[: -len(b)] + a
    return s


def mirror_collider_lr(arm_obj, col_idx: int) -> int:
    """Create or update the X-mirrored L<->R counterpart of collider[col_idx]. Returns target index or -1."""
    from ..properties import set_syncing_ui

    arm_data = arm_obj.data
    sim_pg = arm_obj.xpbd_bone_physics
    if col_idx < 0 or col_idx >= len(sim_pg.colliders):
        return -1

    src = sim_pg.colliders[col_idx]
    if src.attach_mode != "BONE" or not src.bone_name or src.bone_name not in arm_data.bones:
        return -1

    mir_bone_name = swap_side_str(src.bone_name)
    if mir_bone_name == src.bone_name or mir_bone_name not in arm_data.bones:
        return -1

    src_bone = arm_data.bones[src.bone_name]
    dst_bone = arm_data.bones[mir_bone_name]

    src_off_mat = Matrix.LocRotScale(
        Vector(src.offset_location),
        Euler(src.offset_rotation_euler, "XYZ").to_quaternion(),
        Vector((1.0, 1.0, 1.0)),
    )
    src_arm_xf = src_bone.matrix_local @ src_off_mat
    src_b = src_arm_xf.to_3x3()
    mir_origin = Vector((-src_arm_xf.translation.x, src_arm_xf.translation.y, src_arm_xf.translation.z))
    y_col = src_b.col[1]
    z_col = src_b.col[2]
    mir_y = Vector((-y_col.x, y_col.y, y_col.z))
    mir_z = Vector((-z_col.x, z_col.y, z_col.z))
    mir_x = mir_y.cross(mir_z).normalized()
    mir_z = mir_x.cross(mir_y).normalized()
    mir_arm_basis = make_basis_from_cols(mir_x, mir_y, mir_z)
    mir_arm_xf = Matrix.Translation(mir_origin) @ mir_arm_basis.to_4x4()
    mir_off = dst_bone.matrix_local.inverted() @ mir_arm_xf

    mir_name = swap_side_str(src.name)
    if mir_name == src.name:
        mir_name = f"Col_{mir_bone_name}"

    dst_idx = -1
    for i, c in enumerate(sim_pg.colliders):
        if c.name == mir_name:
            dst_idx = i
            break

    set_syncing_ui(True)
    try:
        if dst_idx < 0:
            dst = sim_pg.colliders.add()
            dst_idx = len(sim_pg.colliders) - 1
        else:
            dst = sim_pg.colliders[dst_idx]

        dst.name = mir_name
        dst.enabled = src.enabled
        dst.shape_type = src.shape_type
        dst.radius = src.radius
        dst.height = src.height
        dst.box_size = src.box_size
        dst.corner_radius = src.corner_radius
        dst.collision_layer = src.collision_layer
        dst.friction = src.friction
        dst.restitution = src.restitution
        dst.inverted = src.inverted
        dst.attach_mode = "BONE"
        dst.bone_name = mir_bone_name
        dst.offset_location = tuple(mir_off.translation)
        dst.offset_rotation_euler = tuple(mir_off.to_euler("XYZ"))
        sim_pg.active_collider_index = dst_idx
    finally:
        set_syncing_ui(False)
    return dst_idx


def run_one_click_setup(arm_obj) -> Dict[str, int]:
    """One-click setup: Smart Detect + Skirt/Cape cross-links + Humanoid colliders."""
    sim_pg = arm_obj.xpbd_bone_physics
    chains_added = smart_detect_physics_chains(arm_obj, exclude_fingers=True, exclude_ik=True)

    skirt_idxs = []
    cape_idxs = []
    for i, ch in enumerate(sim_pg.chains):
        g = (ch.group_name or "").strip()
        if g == "Skirt":
            skirt_idxs.append(i)
        elif g == "Cape":
            cape_idxs.append(i)

    links_added = 0
    if len(skirt_idxs) >= 2:
        links_added += auto_generate_cross_links_angular(
            arm_obj, skirt_idxs, close_loop=True, stretch_compliance=0.0004, compress_compliance=0.15, add_shear_links=True, shear_compliance=0.004
        )
    if len(cape_idxs) >= 2:
        links_added += auto_generate_cross_links_angular(
            arm_obj, cape_idxs, close_loop=False, stretch_compliance=0.0004, compress_compliance=0.15, add_shear_links=True, shear_compliance=0.004
        )

    cols_added = auto_generate_humanoid_colliders(arm_obj, include_waist_guard=True, include_floor=True)
    sim_pg.is_setup = True
    return {
        "chains": chains_added,
        "links": links_added,
        "colliders": cols_added,
    }
