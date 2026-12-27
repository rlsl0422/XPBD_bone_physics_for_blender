"""Pattern inference and group synchronization for XPBD bone chains."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .auto_setup import expand_chain_bones, is_helper_bone_name


Token = Tuple[str, str]  # ("INT" | "ALPHA1" | "TEXT", text)
Template = Tuple[str, str, str]  # (prefix, suffix, kind)


@dataclass(frozen=True)
class ChainExample:
    chain_index: int
    chain_name: str
    root_bone: str
    end_bone: str


@dataclass(frozen=True)
class PatternCandidate:
    slot_value: str
    chain_name: str
    root_bone: str
    end_bone: str
    bone_names: List[str]
    used_fallback: bool = False


@dataclass
class PatternSyncAction:
    candidate: PatternCandidate
    action: str  # "UPDATE" | "ADD" | "KEEP"
    target_chain_index: int = -1
    remove_fragment_indices: List[int] = field(default_factory=list)


@dataclass
class PatternSyncPlan:
    ok: bool
    error_message: str = ""
    example_indices: List[int] = field(default_factory=list)
    used_checked_examples: bool = False
    root_pattern_display: str = ""
    end_pattern_display: str = ""
    name_pattern_display: str = ""
    candidates: List[PatternCandidate] = field(default_factory=list)
    actions: List[PatternSyncAction] = field(default_factory=list)
    replace_remove_indices: List[int] = field(default_factory=list)

    @property
    def update_count(self) -> int:
        return sum(1 for a in self.actions if a.action == "UPDATE")

    @property
    def keep_count(self) -> int:
        return sum(1 for a in self.actions if a.action == "KEEP")

    @property
    def add_count(self) -> int:
        return sum(1 for a in self.actions if a.action == "ADD")

    @property
    def remove_fragment_count(self) -> int:
        return sum(len(a.remove_fragment_indices) for a in self.actions)

    @property
    def fallback_count(self) -> int:
        return sum(1 for c in self.candidates if c.used_fallback)


def _is_ascii_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _is_ascii_alpha(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z")


def tokenize_pattern_slots(text: str) -> List[Token]:
    """Losslessly split text into INT, isolated single-letter ALPHA1, and merged TEXT tokens."""
    if not text:
        return []

    raw_tokens: List[Token] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if _is_ascii_digit(ch):
            j = i + 1
            while j < n and _is_ascii_digit(text[j]):
                j += 1
            raw_tokens.append(("INT", text[i:j]))
            i = j
        elif _is_ascii_alpha(ch):
            prev_alpha = i > 0 and _is_ascii_alpha(text[i - 1])
            next_alpha = (i + 1) < n and _is_ascii_alpha(text[i + 1])
            if not prev_alpha and not next_alpha:
                raw_tokens.append(("ALPHA1", ch))
                i += 1
            else:
                j = i + 1
                while j < n and _is_ascii_alpha(text[j]):
                    j += 1
                raw_tokens.append(("TEXT", text[i:j]))
                i = j
        else:
            raw_tokens.append(("TEXT", ch))
            i += 1

    merged: List[Token] = []
    for kind, tok_text in raw_tokens:
        if kind == "TEXT" and merged and merged[-1][0] == "TEXT":
            merged[-1] = ("TEXT", merged[-1][1] + tok_text)
        else:
            merged.append((kind, tok_text))
    return merged


def _normalize_slot_value(val: str, kind: str) -> str:
    if kind == "INT":
        return str(int(val))
    return val


def _infer_pad_width(values: Sequence[str], kind: str) -> int:
    if kind != "INT":
        return 1
    padded = [len(v) for v in values if len(v) > 1 and v.startswith("0")]
    if padded:
        return max(padded)
    return 1


def _format_slot_value(raw_val: str, kind: str, pad_width: int) -> List[str]:
    if kind != "INT":
        return [raw_val]
    num_str = str(int(raw_val))
    cands: List[str] = []
    for item in (
        raw_val,
        num_str.zfill(pad_width) if pad_width > 1 else num_str,
        num_str,
    ):
        if item not in cands:
            cands.append(item)
    return cands


def _format_single_value(raw_val: str, kind: str, pad_width: int) -> str:
    if kind != "INT":
        return raw_val
    num_str = str(int(raw_val))
    if pad_width > 1:
        return num_str.zfill(pad_width)
    return num_str


def _format_template_display(tpl: Optional[Template], empty_label: str) -> str:
    if tpl is None:
        return empty_label
    prefix, suffix, kind = tpl
    marker = "{N}" if kind == "INT" else "{A}"
    return f"{prefix}{marker}{suffix}"


def _non_helper_subtree_depth(bone, memo: Dict[str, int]) -> int:
    cached = memo.get(bone.name)
    if cached is not None:
        return cached
    best_child = 0
    for ch in bone.children:
        if is_helper_bone_name(ch.name):
            continue
        d = _non_helper_subtree_depth(ch, memo)
        if d > best_child:
            best_child = d
    depth = 1 + best_child
    memo[bone.name] = depth
    return depth


def _resolve_fallback_end_bone(arm_data, root_bone: str, target_depth: int) -> Tuple[str, List[str]]:
    """Walk downward from root_bone up to target_depth non-helper bones."""
    bones = arm_data.bones
    if not root_bone or root_bone not in bones:
        return ("", [])
    max_len = max(1, int(target_depth))
    memo: Dict[str, int] = {}
    cur = bones[root_bone]
    path: List[str] = [cur.name]

    while len(path) < max_len:
        remaining = max_len - len(path)
        children = [ch for ch in cur.children if not is_helper_bone_name(ch.name)]
        if not children:
            break
        if len(children) == 1:
            nxt = children[0]
        else:
            def _child_rank(ch_bone) -> Tuple[int, int, str]:
                sd = _non_helper_subtree_depth(ch_bone, memo)
                # Prefer a branch deep enough to reach remaining steps, closest to remaining, else deepest available.
                can_reach = 1 if sd >= remaining else 0
                dist_penalty = -abs(sd - remaining) if can_reach else sd
                return (can_reach, dist_penalty, ch_bone.name)

            nxt = max(children, key=_child_rank)
        path.append(nxt.name)
        cur = nxt
    return (cur.name, path)


def _scan_matching_bones(
    arm_data,
    prefix: str,
    suffix: str,
    kind: str,
    alpha_upper: Optional[bool] = None,
) -> List[Tuple[tuple, str, str]]:
    """Scan arm_data.bones matching prefix + slot + suffix, sorted naturally."""
    slot_re = r"([0-9]+)" if kind == "INT" else r"([A-Za-z])"
    pattern = re.compile("^" + re.escape(prefix) + slot_re + re.escape(suffix) + "$")

    matches: List[Tuple[tuple, str, str]] = []
    for bone in arm_data.bones:
        m = pattern.match(bone.name)
        if m is None:
            continue
        raw_val = m.group(1)
        if kind == "ALPHA1" and alpha_upper is not None:
            if raw_val.isupper() != alpha_upper:
                continue
        if kind == "INT":
            sort_key: tuple = (int(raw_val), len(raw_val), bone.name)
        else:
            sort_key = (ord(raw_val), bone.name)
        matches.append((sort_key, raw_val, bone.name))

    matches.sort(key=lambda item: item[0])
    return matches


def _build_candidates_for_template(
    arm_data,
    root_tpl: Template,
    end_tpl: Optional[Template],
    name_tpl: Optional[Template],
    name_mode: str,
    target_depth: int,
    fallback_to_leaf: bool,
    end_pad_width: int = 1,
    name_pad_width: int = 1,
    alpha_upper: Optional[bool] = None,
    exclude_internal_of: Optional[Set[str]] = None,
    fallback_end_by_depth: bool = False,
) -> List[PatternCandidate]:
    r_prefix, r_suffix, kind = root_tpl
    matched_roots = _scan_matching_bones(arm_data, r_prefix, r_suffix, kind, alpha_upper=alpha_upper)

    candidates: List[PatternCandidate] = []
    bones = arm_data.bones
    seen_roots: Set[str] = set()

    for _, raw_val, cand_root in matched_roots:
        if cand_root in seen_roots:
            continue
        if exclude_internal_of and cand_root in exclude_internal_of:
            continue
        seen_roots.add(cand_root)

        cand_end = ""
        bone_names: List[str] = []
        used_fallback = False

        if end_tpl is not None:
            e_prefix, e_suffix, _ = end_tpl
            for fmt_val in _format_slot_value(raw_val, kind, end_pad_width):
                trial_end = f"{e_prefix}{fmt_val}{e_suffix}"
                if trial_end in bones:
                    path = expand_chain_bones(arm_data, cand_root, trial_end)
                    if path:
                        cand_end = trial_end
                        bone_names = path
                        break
            if not bone_names:
                if not fallback_to_leaf:
                    continue
                cand_end, bone_names = _resolve_fallback_end_bone(arm_data, cand_root, target_depth)
                if not bone_names:
                    continue
                used_fallback = True
        elif fallback_end_by_depth:
            cand_end, bone_names = _resolve_fallback_end_bone(arm_data, cand_root, target_depth)
            if not bone_names:
                continue
            used_fallback = True
        else:
            cand_end = ""
            bone_names = expand_chain_bones(arm_data, cand_root, "")
            if not bone_names:
                continue

        if name_mode == "END" and cand_end and used_fallback:
            cand_name = cand_end
        elif name_tpl is not None:
            n_prefix, n_suffix, _ = name_tpl
            cand_name = f"{n_prefix}{_format_single_value(raw_val, kind, name_pad_width)}{n_suffix}"
        elif name_mode == "END" and cand_end:
            cand_name = cand_end
        elif name_mode == "ROOT":
            cand_name = cand_root
        else:
            cand_name = cand_end or cand_root

        candidates.append(
            PatternCandidate(
                slot_value=raw_val,
                chain_name=cand_name,
                root_bone=cand_root,
                end_bone=cand_end,
                bone_names=bone_names,
                used_fallback=used_fallback,
            )
        )

    return candidates


def _infer_name_pattern(
    examples: Sequence[ChainExample],
    r_norm_vals: Sequence[str],
    root_kind: str,
) -> Tuple[Optional[Template], str, int]:
    """Infer (name_tpl, name_mode, name_pad_width) from examples."""
    if all(ex.chain_name == ex.end_bone and ex.end_bone for ex in examples):
        name_mode = "END"
    elif all(ex.chain_name == ex.root_bone for ex in examples):
        name_mode = "ROOT"
    else:
        name_mode = "TEMPLATE"

    n_tok_lists = [tokenize_pattern_slots(ex.chain_name) for ex in examples]
    if n_tok_lists and all(len(t) == len(n_tok_lists[0]) for t in n_tok_lists) and n_tok_lists[0]:
        n_tok = len(n_tok_lists[0])
        struct_ok = True
        for k in range(n_tok):
            k0, t0 = n_tok_lists[0][k]
            if any(toks[k][0] != k0 for toks in n_tok_lists):
                struct_ok = False
                break
            if k0 == "TEXT" and any(toks[k][1] != t0 for toks in n_tok_lists):
                struct_ok = False
                break
        if struct_ok:
            matching_slots: List[int] = []
            for k in range(n_tok):
                if n_tok_lists[0][k][0] != root_kind:
                    continue
                vals = [toks[k][1] for toks in n_tok_lists]
                other_varies = any(
                    len({toks[j][1] for toks in n_tok_lists}) > 1 for j in range(n_tok) if j != k
                )
                if other_varies:
                    continue
                if [_normalize_slot_value(v, root_kind) for v in vals] == list(r_norm_vals):
                    matching_slots.append(k)
            if matching_slots:
                n_slot = matching_slots[-1]
                n_vals = [toks[n_slot][1] for toks in n_tok_lists]
                n_prefix = "".join(t for _, t in n_tok_lists[0][:n_slot])
                n_suffix = "".join(t for _, t in n_tok_lists[0][n_slot + 1 :])
                pad_w = _infer_pad_width(n_vals, root_kind)
                return ((n_prefix, n_suffix, root_kind), name_mode, pad_w)

    return (None, name_mode, 1)


def _infer_from_multiple_examples(
    arm_data,
    examples: Sequence[ChainExample],
    fallback_to_leaf: bool,
) -> Tuple[
    bool,
    str,
    List[PatternCandidate],
    str,
    str,
    str,
]:
    r_tok_lists = [tokenize_pattern_slots(ex.root_bone) for ex in examples]
    n_tok = len(r_tok_lists[0])
    if n_tok == 0 or any(len(t) != n_tok for t in r_tok_lists):
        return (
            False,
            "Checked root bone names do not share the same naming structure.",
            [],
            "",
            "",
            "",
        )

    for k in range(n_tok):
        k0, t0 = r_tok_lists[0][k]
        if any(toks[k][0] != k0 for toks in r_tok_lists):
            return (
                False,
                "Checked root bone names differ in token layout (digits vs text).",
                [],
                "",
                "",
                "",
            )
        if k0 == "TEXT" and any(toks[k][1] != t0 for toks in r_tok_lists):
            return (
                False,
                "Checked root bone names have differing prefix/suffix text.",
                [],
                "",
                "",
                "",
            )

    varying = [k for k in range(n_tok) if len({toks[k][1] for toks in r_tok_lists}) > 1]
    if len(varying) == 0:
        return (
            False,
            "Checked chains have identical Root Bones; pick 2+ different strand examples or only 1 fixed chain.",
            [],
            "",
            "",
            "",
        )
    if len(varying) > 1:
        return (
            False,
            "Checked Root Bones vary in multiple places; select examples within one strand series.",
            [],
            "",
            "",
            "",
        )

    r_slot = varying[0]
    root_kind = r_tok_lists[0][r_slot][0]
    if root_kind not in ("INT", "ALPHA1"):
        return (
            False,
            "Root bone variation is not a numeric or single-letter sequence.",
            [],
            "",
            "",
            "",
        )

    r_raw_vals = [toks[r_slot][1] for toks in r_tok_lists]
    r_norm_vals = [_normalize_slot_value(v, root_kind) for v in r_raw_vals]
    if len(set(r_norm_vals)) != len(examples):
        return (
            False,
            "Checked chains map to duplicate index values.",
            [],
            "",
            "",
            "",
        )

    alpha_upper: Optional[bool] = None
    if root_kind == "ALPHA1":
        if not (all(v.isupper() for v in r_raw_vals) or all(v.islower() for v in r_raw_vals)):
            return (
                False,
                "Single-letter strand markers mix uppercase and lowercase.",
                [],
                "",
                "",
                "",
            )
        alpha_upper = r_raw_vals[0].isupper()

    r_prefix = "".join(t for _, t in r_tok_lists[0][:r_slot])
    r_suffix = "".join(t for _, t in r_tok_lists[0][r_slot + 1 :])
    root_tpl: Template = (r_prefix, r_suffix, root_kind)

    depths = [
        len(expand_chain_bones(arm_data, ex.root_bone, ex.end_bone))
        for ex in examples
    ]
    valid_depths = sorted(d for d in depths if d > 0)
    target_depth = valid_depths[-1] if valid_depths else 1

    end_tpl: Optional[Template] = None
    end_pad_width = 1
    fallback_end_by_depth = False

    if all(not ex.end_bone for ex in examples):
        end_tpl = None
    elif all(bool(ex.end_bone) for ex in examples):
        e_tok_lists = [tokenize_pattern_slots(ex.end_bone) for ex in examples]
        n_etok = len(e_tok_lists[0]) if e_tok_lists else 0
        e_struct_ok = n_etok > 0 and all(len(t) == n_etok for t in e_tok_lists)
        if e_struct_ok:
            for k in range(n_etok):
                k0, t0 = e_tok_lists[0][k]
                if any(toks[k][0] != k0 for toks in e_tok_lists):
                    e_struct_ok = False
                    break
                if k0 == "TEXT" and any(toks[k][1] != t0 for toks in e_tok_lists):
                    e_struct_ok = False
                    break
        if e_struct_ok:
            exact_slots: List[int] = []
            strand_only_slots: List[int] = []
            for k in range(n_etok):
                if e_tok_lists[0][k][0] != root_kind:
                    continue
                vals = [toks[k][1] for toks in e_tok_lists]
                if [_normalize_slot_value(v, root_kind) for v in vals] != r_norm_vals:
                    continue
                other_varies = any(
                    len({toks[j][1] for toks in e_tok_lists}) > 1 for j in range(n_etok) if j != k
                )
                if not other_varies:
                    exact_slots.append(k)
                else:
                    strand_only_slots.append(k)

            if exact_slots:
                e_slot = exact_slots[-1]
                e_vals = [toks[e_slot][1] for toks in e_tok_lists]
                e_prefix = "".join(t for _, t in e_tok_lists[0][:e_slot])
                e_suffix = "".join(t for _, t in e_tok_lists[0][e_slot + 1 :])
                end_tpl = (e_prefix, e_suffix, root_kind)
                end_pad_width = _infer_pad_width(e_vals, root_kind)
            elif strand_only_slots and fallback_to_leaf:
                fallback_end_by_depth = True
            else:
                return (
                    False,
                    "Checked End Bones do not follow a single consistent strand index pattern.",
                    [],
                    "",
                    "",
                    "",
                )
        elif fallback_to_leaf:
            fallback_end_by_depth = True
        else:
            return (
                False,
                "Checked End Bones have inconsistent naming structure.",
                [],
                "",
                "",
                "",
            )
    else:
        return (
            False,
            "Checked examples mix empty (Subtree) and explicit End Bones.",
            [],
            "",
            "",
            "",
        )

    name_tpl, name_mode, name_pad_width = _infer_name_pattern(examples, r_norm_vals, root_kind)

    candidates = _build_candidates_for_template(
        arm_data=arm_data,
        root_tpl=root_tpl,
        end_tpl=end_tpl,
        name_tpl=name_tpl,
        name_mode=name_mode,
        target_depth=target_depth,
        fallback_to_leaf=fallback_to_leaf,
        end_pad_width=end_pad_width,
        name_pad_width=name_pad_width,
        alpha_upper=alpha_upper,
        exclude_internal_of=None,
        fallback_end_by_depth=fallback_end_by_depth,
    )
    if not candidates:
        return (
            False,
            "No valid bone paths matched the inferred Root/End pattern on this Armature.",
            [],
            "",
            "",
            "",
        )

    r_disp = _format_template_display(root_tpl, "")
    if end_tpl is not None:
        e_disp = _format_template_display(end_tpl, "")
    elif fallback_end_by_depth:
        e_disp = f"(Fallback depth ~{target_depth})"
    else:
        e_disp = "(Subtree)"
    n_disp = _format_template_display(name_tpl, f"({name_mode})")
    return (True, "", candidates, r_disp, e_disp, n_disp)


def _infer_from_single_example(
    arm_data,
    ex: ChainExample,
    fallback_to_leaf: bool,
) -> Tuple[
    bool,
    str,
    List[PatternCandidate],
    str,
    str,
    str,
]:
    bones = arm_data.bones
    ex_bones = expand_chain_bones(arm_data, ex.root_bone, ex.end_bone)
    if not ex_bones:
        return (
            False,
            f"Example chain '{ex.chain_name}' has an invalid Root -> End bone path.",
            [],
            "",
            "",
            "",
        )

    # Exclude internal child bones and ancestors of the example chain so bone-depth indices are ignored.
    exclude_set: Set[str] = set(ex_bones) - {ex.root_bone}
    anc = bones[ex.root_bone].parent
    while anc is not None:
        exclude_set.add(anc.name)
        anc = anc.parent

    ex_parent = bones[ex.root_bone].parent.name if bones[ex.root_bone].parent else ""
    target_depth = max(1, len(ex_bones))

    r_toks = tokenize_pattern_slots(ex.root_bone)
    e_toks = tokenize_pattern_slots(ex.end_bone) if ex.end_bone else []
    n_toks = tokenize_pattern_slots(ex.chain_name)

    best_score: Optional[int] = None
    best_result: Optional[Tuple[List[PatternCandidate], str, str, str]] = None

    for r_slot, (kind, r_val) in enumerate(r_toks):
        if kind not in ("INT", "ALPHA1"):
            continue
        r_norm = _normalize_slot_value(r_val, kind)
        alpha_upper = r_val.isupper() if kind == "ALPHA1" else None
        r_prefix = "".join(t for _, t in r_toks[:r_slot])
        r_suffix = "".join(t for _, t in r_toks[r_slot + 1 :])
        root_tpl: Template = (r_prefix, r_suffix, kind)

        end_hypotheses: List[Optional[int]] = []
        if ex.end_bone:
            for e_slot, (ekind, e_val) in enumerate(e_toks):
                if ekind == kind and _normalize_slot_value(e_val, kind) == r_norm:
                    end_hypotheses.append(e_slot)
            if fallback_to_leaf or not end_hypotheses:
                end_hypotheses.append(None)
        else:
            end_hypotheses.append(None)

        name_tpl: Optional[Template] = None
        name_pad_width = 1
        name_mode = "END" if (ex.end_bone and ex.chain_name == ex.end_bone) else ("ROOT" if ex.chain_name == ex.root_bone else "TEMPLATE")
        n_match_slots = [
            ns for ns, (nk, nv) in enumerate(n_toks)
            if nk == kind and _normalize_slot_value(nv, kind) == r_norm
        ]
        if n_match_slots:
            n_slot = n_match_slots[-1]
            n_prefix = "".join(t for _, t in n_toks[:n_slot])
            n_suffix = "".join(t for _, t in n_toks[n_slot + 1 :])
            name_tpl = (n_prefix, n_suffix, kind)
            name_pad_width = len(n_toks[n_slot][1]) if (kind == "INT" and len(n_toks[n_slot][1]) > 1 and n_toks[n_slot][1].startswith("0")) else 1

        for e_slot in end_hypotheses:
            end_tpl: Optional[Template] = None
            end_pad_width = 1
            fallback_by_depth = False
            if e_slot is not None:
                e_prefix = "".join(t for _, t in e_toks[:e_slot])
                e_suffix = "".join(t for _, t in e_toks[e_slot + 1 :])
                end_tpl = (e_prefix, e_suffix, kind)
                ev = e_toks[e_slot][1]
                if kind == "INT" and len(ev) > 1 and ev.startswith("0"):
                    end_pad_width = len(ev)
            elif ex.end_bone:
                if not fallback_to_leaf:
                    continue
                fallback_by_depth = True

            cands = _build_candidates_for_template(
                arm_data=arm_data,
                root_tpl=root_tpl,
                end_tpl=end_tpl,
                name_tpl=name_tpl,
                name_mode=name_mode,
                target_depth=target_depth,
                fallback_to_leaf=fallback_to_leaf,
                end_pad_width=end_pad_width,
                name_pad_width=name_pad_width,
                alpha_upper=alpha_upper,
                exclude_internal_of=exclude_set,
                fallback_end_by_depth=fallback_by_depth,
            )
            if len(cands) < 2:
                continue

            # Require disjoint parallel bone sets in single-example discovery.
            union_bones: Set[str] = set()
            total_bones = 0
            for c in cands:
                total_bones += len(c.bone_names)
                union_bones.update(c.bone_names)
            if len(union_bones) != total_bones:
                continue

            exact_end_count = sum(1 for c in cands if (not c.used_fallback and bool(c.end_bone)))
            same_parent_count = sum(
                1
                for c in cands
                if (bones[c.root_bone].parent.name if bones[c.root_bone].parent else "") == ex_parent
            )
            kind_bonus = 20 if kind == "INT" else (5 if len(cands) >= 3 else -40)
            score = (
                exact_end_count * 100
                + same_parent_count * 25
                + kind_bonus
                + len(cands) * 5
                + (15 if e_slot is not None else 0)
                + r_slot
            )

            if best_score is None or score > best_score:
                best_score = score
                r_disp = _format_template_display(root_tpl, "")
                if end_tpl is not None:
                    e_disp = _format_template_display(end_tpl, "")
                elif fallback_by_depth:
                    e_disp = f"(Fallback depth ~{target_depth})"
                else:
                    e_disp = "(Subtree)"
                n_disp = _format_template_display(name_tpl, f"({name_mode})")
                best_result = (cands, r_disp, e_disp, n_disp)

    if best_result is None:
        return (
            False,
            f"Could not infer a sibling strand pattern from '{ex.root_bone}'. Check 2 fixed example chains and retry.",
            [],
            "",
            "",
            "",
        )

    cands, r_disp, e_disp, n_disp = best_result
    return (True, "", cands, r_disp, e_disp, n_disp)


def build_pattern_sync_plan(
    arm_data,
    sim_pg,
    group_name: str,
    apply_mode: str = "UPDATE_AND_FILL",
    fallback_to_leaf: bool = True,
) -> PatternSyncPlan:
    """Analyze checked (or active) chains in group_name and plan Pattern Sync edits."""
    if arm_data is None or sim_pg is None or not group_name:
        return PatternSyncPlan(ok=False, error_message="Select an Armature and active Chain Group first.")

    group_idxs = [
        i
        for i, ch in enumerate(sim_pg.chains)
        if ((ch.group_name or ch.chain_name or "Misc").strip() or "Misc") == group_name
    ]
    if not group_idxs:
        return PatternSyncPlan(ok=False, error_message=f"Group '{group_name}' contains no chains.")

    checked_idxs = [i for i in group_idxs if getattr(sim_pg.chains[i], "ui_selected", False)]
    used_checked = bool(checked_idxs)
    if checked_idxs:
        ex_idxs = checked_idxs
    elif 0 <= int(getattr(sim_pg, "active_chain_index", -1)) < len(sim_pg.chains) and sim_pg.active_chain_index in group_idxs:
        ex_idxs = [int(sim_pg.active_chain_index)]
    else:
        ex_idxs = [group_idxs[0]]

    bones = arm_data.bones
    valid_examples: List[ChainExample] = []
    for ci in ex_idxs:
        ch = sim_pg.chains[ci]
        if not ch.root_bone or ch.root_bone not in bones:
            return PatternSyncPlan(
                ok=False,
                example_indices=ex_idxs,
                used_checked_examples=used_checked,
                error_message=f"Example chain '{ch.chain_name}' has missing Root Bone '{ch.root_bone}'.",
            )
        valid_examples.append(
            ChainExample(
                chain_index=ci,
                chain_name=ch.chain_name or "",
                root_bone=ch.root_bone,
                end_bone=ch.end_bone or "",
            )
        )

    if len(valid_examples) >= 2:
        ok, err, cands, r_disp, e_disp, n_disp = _infer_from_multiple_examples(
            arm_data, valid_examples, fallback_to_leaf=fallback_to_leaf
        )
    else:
        ok, err, cands, r_disp, e_disp, n_disp = _infer_from_single_example(
            arm_data, valid_examples[0], fallback_to_leaf=fallback_to_leaf
        )

    if not ok:
        return PatternSyncPlan(
            ok=False,
            example_indices=ex_idxs,
            used_checked_examples=used_checked,
            error_message=err,
        )

    plan = PatternSyncPlan(
        ok=True,
        example_indices=ex_idxs,
        used_checked_examples=used_checked,
        root_pattern_display=r_disp,
        end_pattern_display=e_disp,
        name_pattern_display=n_disp,
        candidates=cands,
    )

    if apply_mode == "REPLACE_GROUP":
        for cand in cands:
            plan.actions.append(PatternSyncAction(candidate=cand, action="ADD"))
        plan.replace_remove_indices = list(group_idxs)
        return plan

    # UPDATE_AND_FILL: match existing group chains by bone overlap or root/end match.
    ex_set = set(ex_idxs)
    existing_bone_sets: Dict[int, Set[str]] = {}
    for ci in group_idxs:
        ch = sim_pg.chains[ci]
        bset: Set[str] = set()
        if ch.root_bone and ch.root_bone in bones:
            bset.update(expand_chain_bones(arm_data, ch.root_bone, ch.end_bone))
            bset.add(ch.root_bone)
        if ch.end_bone and ch.end_bone in bones:
            bset.add(ch.end_bone)
        existing_bone_sets[ci] = bset

    claimed: Set[int] = set()
    cand_bone_sets = [set(c.bone_names) for c in cands]

    for c_idx, cand in enumerate(cands):
        cbset = cand_bone_sets[c_idx]
        overlaps: List[Tuple[int, int]] = []
        for ci in group_idxs:
            if ci in claimed:
                continue
            ch = sim_pg.chains[ci]
            ebset = existing_bone_sets[ci]
            hit_count = len(cbset & ebset)
            if hit_count == 0 and (ch.root_bone == cand.root_bone or (cand.end_bone and ch.end_bone == cand.end_bone)):
                hit_count = 1
            if hit_count > 0:
                overlaps.append((ci, hit_count))

        if not overlaps:
            plan.actions.append(PatternSyncAction(candidate=cand, action="ADD"))
            continue

        def _primary_rank(item: Tuple[int, int]) -> Tuple[int, int, int, int]:
            ci, hits = item
            ch = sim_pg.chains[ci]
            is_ex = 1 if ci in ex_set else 0
            exact_root = 1 if ch.root_bone == cand.root_bone else 0
            return (is_ex, exact_root, hits, -ci)

        primary_ci, _ = max(overlaps, key=_primary_rank)
        claimed.add(primary_ci)

        fragments: List[int] = []
        for ci, _ in overlaps:
            if ci == primary_ci or ci in ex_set:
                continue
            claimed.add(ci)
            fragments.append(ci)

        pch = sim_pg.chains[primary_ci]
        exact_match = (
            (pch.chain_name or "") == cand.chain_name
            and (pch.root_bone or "") == cand.root_bone
            and (pch.end_bone or "") == cand.end_bone
            and not fragments
        )
        act_kind = "KEEP" if exact_match else "UPDATE"
        plan.actions.append(
            PatternSyncAction(
                candidate=cand,
                action=act_kind,
                target_chain_index=primary_ci,
                remove_fragment_indices=fragments,
            )
        )

    return plan
