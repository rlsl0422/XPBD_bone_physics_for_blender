"""Offline multi-stage JP->EN translator for MMD bone and morph names."""

from __future__ import annotations

import re
import unicodedata

from .dictionaries import (
    CORE_BONE_DICT,
    CORE_MORPH_DICT,
    MORPHEME_DICT,
    kana_to_romaji,
)

_CJK_RE = re.compile(r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")
_NON_ASCII_ALNUM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")

_SYMBOL_MAP = {
    "↑": "_Up",
    "↓": "_Down",
    "←": "_L",
    "→": "_R",
    "+": "_p",
    "ω": "Cat",
    "∧": "Frown",
    "Λ": "Frown",
    "▲": "Tri",
    "□": "Box",
    "〇": "Circle",
    "・": "_",
    " ": "_",
    "　": "_",
    "/": "_",
    "\\": "_",
    ":": "_",
    ";": "_",
    "(": "_",
    ")": "",
    "!": "",
    "?": "",
    "~": "_",
    "～": "_",
}


def normalize_jp(text: str) -> str:
    """Apply NFKC normalization (fixes half-width katakana & full-width ASCII/digits)."""
    if not text:
        return ""
    return unicodedata.normalize("NFKC", text).strip()


def has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text or ""))


def _is_valid_en_fallback(en_name: str, jp_side: str) -> bool:
    if not en_name:
        return False
    norm = normalize_jp(en_name)
    if not norm or has_cjk(norm):
        return False
    if len(norm) <= 1 and norm.upper() not in ("A", "I", "U", "E", "O"):
        return False
    # Reject placeholder English names like "D"
    if norm.lower() in ("none", "null", "bone", "morph"):
        return False
    # Reject if English name asserts a side that contradicts JP side
    if jp_side:
        en_side = _extract_en_side(norm)[1]
        if en_side and en_side != jp_side:
            return False
    return True


def _extract_en_side(name: str) -> tuple[str, str]:
    """Extract .L / .R suffix or Left/Right prefix from an English name."""
    s = name
    for suffix, side in (
        (".L", ".L"),
        (".R", ".R"),
        ("_L", ".L"),
        ("_R", ".R"),
        ("-L", ".L"),
        ("-R", ".R"),
        (" L", ".L"),
        (" R", ".R"),
        ("_l", ".L"),
        ("_r", ".R"),
        (".l", ".L"),
        (".r", ".R"),
    ):
        if s.endswith(suffix):
            return (s[: -len(suffix)].rstrip("._- "), side)
    for prefix, side in (
        ("Left_", ".L"),
        ("Right_", ".R"),
        ("left_", ".L"),
        ("right_", ".R"),
        ("Left", ".L"),
        ("Right", ".R"),
        ("L_", ".L"),
        ("R_", ".R"),
    ):
        if s.startswith(prefix) and len(s) > len(prefix):
            return (s[len(prefix) :].lstrip("._- "), side)
    return (s, "")


def _extract_jp_side(name: str) -> tuple[str, str]:
    """Strip Japanese left/right markers (左/右) while avoiding compound words like 左右."""
    if "左右" in name:
        return (name, "")
    s = name
    side = ""
    # Prefix 左 / 右
    if s.startswith("左") and len(s) > 1:
        return (s[1:], ".L")
    if s.startswith("右") and len(s) > 1:
        return (s[1:], ".R")
    # Suffix 左 / 右 (optionally followed by 先 or _右側 / _左側)
    for sfx, sd in (
        ("_左側", ".L"),
        ("_右側", ".R"),
        ("左側", ".L"),
        ("右側", ".R"),
        (" L", ".L"),
        (" R", ".R"),
        ("_L", ".L"),
        ("_R", ".R"),
        (".L", ".L"),
        (".R", ".R"),
    ):
        if s.endswith(sfx) and len(s) > len(sfx):
            return (s[: -len(sfx)], sd)
    if s.endswith("左") and len(s) > 1:
        return (s[:-1], ".L")
    if s.endswith("右") and len(s) > 1:
        return (s[:-1], ".R")
    # Mid-string side markers like "左" in "腰キャンセル左" already handled above;
    # handle cases like "右_上瞼下"
    if s.startswith("左_"):
        return (s[2:], ".L")
    if s.startswith("右_"):
        return (s[2:], ".R")
    return (s, side)


def detect_side(jp_name: str, en_name: str = "", x_coord: float | None = None) -> tuple[str, str]:
    """Determine (jp_base_without_side, side_suffix '.L'|'.R'|'').

    Priority strictly enforces: JP 左/右 > spatial X sign > English name_e side.
    This guarantees models with corrupted name_e (like 黒潮改二.pmx) stay accurate.
    """
    jp_norm = normalize_jp(jp_name)
    jp_base, jp_side = _extract_jp_side(jp_norm)
    if jp_side:
        return (jp_base, jp_side)
    # Handle internal single side markers such as "後飾り髪左+" or "後髪中央右A"
    if "左" in jp_base and "右" not in jp_base and "左右" not in jp_base:
        jp_base = jp_base.replace("左", "", 1)
        return (jp_base, ".L")
    if "右" in jp_base and "左" not in jp_base and "左右" not in jp_base:
        jp_base = jp_base.replace("右", "", 1)
        return (jp_base, ".R")
    # Spatial X check (Blender/PMX: +X = Left, -X = Right)
    if x_coord is not None and abs(x_coord) > 0.05:
        en_norm = normalize_jp(en_name)
        _, en_side = _extract_en_side(en_norm)
        spatial_side = ".L" if x_coord > 0 else ".R"
        # Only infer side from spatial X if the name doesn't represent a centered master bone
        if en_side == spatial_side:
            return (jp_base, spatial_side)
        if en_side and en_side != spatial_side:
            return (jp_base, spatial_side)
    # Fallback to English name_e side
    if en_name:
        _, en_side = _extract_en_side(normalize_jp(en_name))
        if en_side:
            return (jp_base, en_side)
    return (jp_base, "")


def _morpheme_translate(text: str) -> str:
    s = text
    for k, v in _SYMBOL_MAP.items():
        if k in s:
            s = s.replace(k, v)
    # Replace compound morphemes longest-first with separator awareness
    result_parts: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        matched = False
        for jp, en in MORPHEME_DICT:
            if s.startswith(jp, i):
                if result_parts and result_parts[-1] not in ("_", "-", ".") and not result_parts[-1].endswith("_"):
                    result_parts.append("_")
                result_parts.append(en)
                i += len(jp)
                matched = True
                break
        if not matched:
            result_parts.append(s[i])
            i += 1
    out = "".join(result_parts)
    if has_cjk(out):
        out = kana_to_romaji(out)
    return out


def _sanitize_ascii(text: str, max_len: int = 52) -> str:
    s = text
    for k, v in _SYMBOL_MAP.items():
        if k in s:
            s = s.replace(k, v)
    if has_cjk(s):
        s = kana_to_romaji(s)
    # Replace any remaining non-ASCII characters (rare kanji fallback -> deterministic hex code)
    cleaned_chars: list[str] = []
    for ch in s:
        if ord(ch) < 128:
            cleaned_chars.append(ch)
        else:
            cleaned_chars.append(f"_{ord(ch):x}_")
    s = "".join(cleaned_chars)
    s = _NON_ASCII_ALNUM_RE.sub("_", s)
    s = _MULTI_UNDERSCORE_RE.sub("_", s)
    s = s.strip("._-")
    if not s:
        s = "Item"
    # Format trailing bare digits cleanly when preceded by letters, e.g. FrontHair1 -> FrontHair_01
    m = re.match(r"^([A-Za-z_]*[A-Za-z])(\d+)$", s)
    if m and len(m.group(2)) == 1 and not s.startswith(("Chest", "Spine", "Bone", "Morph")):
        s = f"{m.group(1)}_0{m.group(2)}"
    if len(s) > max_len:
        s = s[:max_len].rstrip("._-")
    return s


def _make_unique(name: str, side: str, used_names: set[str] | None, max_bytes: int = 60) -> str:
    base_max = max(8, max_bytes - len(side) - 5)
    base = name[:base_max].rstrip("._-") or "Item"
    candidate = f"{base}{side}"
    if used_names is None:
        return candidate
    if candidate not in used_names:
        used_names.add(candidate)
        return candidate
    idx = 1
    while True:
        cand = f"{base}_{idx:02d}{side}"
        if cand not in used_names:
            used_names.add(cand)
            return cand
        idx += 1


def translate_bone_name(
    jp_name: str,
    en_name: str = "",
    x_coord: float | None = None,
    used_names: set[str] | None = None,
) -> tuple[str, str | None]:
    """Translate a PMX bone name to canonical English with .L/.R suffix.

    Returns (translated_name, role_id).
    """
    jp_norm = normalize_jp(jp_name)
    en_norm = normalize_jp(en_name)

    # Check exact match before stripping side (covers special names like 全ての親)
    if jp_norm in CORE_BONE_DICT:
        base_en, role = CORE_BONE_DICT[jp_norm]
        final = _make_unique(base_en, "", used_names)
        return (final, role)

    jp_base, side = detect_side(jp_norm, en_norm, x_coord=x_coord)
    jp_base = jp_base.strip(" _.-")

    # Stage 1: Exact dictionary match on side-stripped base
    if jp_base in CORE_BONE_DICT:
        base_en, role = CORE_BONE_DICT[jp_base]
        return (_make_unique(base_en, side, used_names), role)

    # Handle twist numbered variants like 腕捩1..5 / 手捩0..4 / 腕捩回転1
    m_twist = re.match(r"^(腕捩|手捩|腕X捩|腕XC捩)(\d+)$", jp_base)
    if m_twist:
        kind, num = m_twist.group(1), m_twist.group(2)
        prefix = "UpperArm_Twist" if "腕" in kind else "Forearm_Twist"
        role = "twist_upper_arm" if "腕" in kind else "twist_forearm"
        return (_make_unique(f"{prefix}_{int(num):02d}", side, used_names), role)

    m_rot = re.match(r"^(手首回転|左手首回転|右手首回転|手捩回転|腕回転|足回転|ひざ回転|ひじ回転)(\d*)$", jp_base)
    if m_rot:
        translated = _morpheme_translate(jp_base)
        return (_make_unique(_sanitize_ascii(translated), side, used_names), "helper")

    # Handle already-clean English physics names (e.g., Hair_Side_1_L錘)
    # Stage 2: Composite morpheme decomposition
    translated_jp = _morpheme_translate(jp_base)
    sanitized_jp = _sanitize_ascii(translated_jp)
    if sanitized_jp and not has_cjk(sanitized_jp) and "_" not in sanitized_jp[:2]:
        # Prefer JP morpheme translation unless JP had unreadable kanji hex escape
        if not re.search(r"_[0-9a-f]{4}_", sanitized_jp):
            return (_make_unique(sanitized_jp, side, used_names), None)

    # Stage 3: Valid English name_e fallback
    if _is_valid_en_fallback(en_norm, side):
        en_base, _ = _extract_en_side(en_norm)
        return (_make_unique(_sanitize_ascii(en_base), side, used_names), None)

    # Stage 4: Romaji + sanitized fallback
    return (_make_unique(sanitized_jp, side, used_names), None)


def translate_morph_name(
    jp_name: str,
    en_name: str = "",
    category: int = 4,
    used_names: set[str] | None = None,
) -> tuple[str, str | None]:
    """Translate a PMX morph name to canonical English.

    Returns (translated_name, semantic_id).
    """
    jp_norm = normalize_jp(jp_name)
    en_norm = normalize_jp(en_name)

    # Stage 1: Exact match in CORE_MORPH_DICT (preserves exact MMD morph semantics e.g. ウィンク -> Wink.L)
    if jp_norm in CORE_MORPH_DICT:
        base_en, sem = CORE_MORPH_DICT[jp_norm]
        # Split side off base_en so _make_unique preserves .L / .R properly
        b_no_side, side = _extract_en_side(base_en)
        return (_make_unique(b_no_side, side, used_names), sem)

    # Stage 2: Strip side, check dictionary again or decompose morphemes
    jp_base, side = detect_side(jp_norm, en_norm, x_coord=None)
    jp_base = jp_base.strip(" _.-")
    if jp_base in CORE_MORPH_DICT:
        base_en, sem = CORE_MORPH_DICT[jp_base]
        b_no_side, base_side = _extract_en_side(base_en)
        use_side = side or base_side
        return (_make_unique(b_no_side, use_side, used_names), sem)

    # Category prefix for ambiguous single-character names
    cat_prefix = {1: "Brow_", 2: "Eye_", 3: "Mouth_"}.get(category, "")

    translated = _morpheme_translate(jp_base)
    sanitized = _sanitize_ascii(translated)
    if sanitized and not re.search(r"_[0-9a-f]{4}_", sanitized):
        if cat_prefix and not sanitized.startswith(("Brow", "Eye", "Mouth", "Pupil", "HL", "FX", "Wink", "Blink")):
            sanitized = f"{cat_prefix}{sanitized}"
        return (_make_unique(sanitized, side, used_names), None)

    # Stage 3: Valid English name_e fallback
    if _is_valid_en_fallback(en_norm, side):
        en_base, _ = _extract_en_side(en_norm)
        return (_make_unique(_sanitize_ascii(en_base), side, used_names), None)

    # Stage 4: Fallback
    return (_make_unique(sanitized or "Morph", side, used_names), None)
