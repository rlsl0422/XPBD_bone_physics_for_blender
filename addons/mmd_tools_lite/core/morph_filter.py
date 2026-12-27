"""Pure-Python facial expression morph classifier (filters out technical/outfit/system morphs)."""

from __future__ import annotations

from typing import Any

# Reject morphs matching any of these substrings (case-insensitive) in name or name_j
_REJECT_SUBSTRINGS = (
    "lightup", "lightoff", "lightblink", "lightbs",
    "al未使用", "sys_", "見本", "掛かり", "男性トレ",
    "貫通", "隙間埋め", "輪郭", "主砲", "靴消し",
    "ジャケット", "ヘッドセット", "スカート", "スパッツ",
    "ぱんつ", "ドロワ", "太もも", "二の腕", "胸大",
    "肌色", "影on", "髪色", "コメくいて", "mmd上高さ",
    "aスタンス", "調整変形", "顔バランス", "袖",
    "原案目蓋", "outline", "noclip", "gapfix", "spats",
    "underwear", "jacket_off", "headset_off", "shoes_off",
    "skirt_short", "thigh_thick", "upperarm_slim",
    "breast_size", "sleeve_toggle", "drawers_", "maingun",
    "face_balance", "adjust_kit", "pose_astance",
)

# Whitelist for Category 4 (Other/FX) genuine facial/character expression morphs
_CAT4_ALLOW_SUBSTRINGS = (
    "照れ", "blush", "青ざめ", "pale", "涙", "tear", "汗", "sweat",
    "がーん", "ガーン", "gloom", "ムカッ", "anger", "恥ずかしい", "shy",
    "腹黒", "darkaura", "ほっぺた", "cheek", "ぷく", "puff",
    "八重歯", "fang", "耳", "ear", "メガネ", "glasses",
    "髪影消", "hairshadow",
)


def is_facial_expression_morph(morph_entry: dict[str, Any]) -> bool:
    """Return True if a PMX morph is a genuine facial/character expression worth a Face Rig control.

    Mesh Shape Keys remain intact regardless; this only declutters the Face Rig HUD.
    """
    cat = int(morph_entry.get("category", 4))
    name = str(morph_entry.get("name", "") or "")
    name_j = str(morph_entry.get("name_j", "") or "")
    comb = (name + " " + name_j).lower()

    # Reject Category 0 (System / internal rigging / helper morphs)
    if cat == 0:
        return False

    # Reject trailing Japanese '動' internal animation helper morphs
    if name_j.endswith("動") or name_j.endswith("動2"):
        return False

    for bad in _REJECT_SUBSTRINGS:
        if bad in comb:
            return False

    # Keep all genuine Eyebrow (1), Eye (2), and Mouth (3) morphs
    if cat in (1, 2, 3):
        return True

    # Category 4 (Other): only keep whitelisted expression FX
    return any(ok in comb for ok in _CAT4_ALLOW_SUBSTRINGS)
