"""Blender 5.3 Layered Action / Channelbag F-Curve helpers with 4.x legacy fallback."""

from __future__ import annotations

import re
from typing import Iterable, List, Set, Tuple

_POSE_BONE_PATH_RE = re.compile(r'^pose\.bones\[(["\'])(.+?)\1\]')


def iter_object_fcurve_collections(obj) -> List[Tuple[object, object]]:
    """Return list of (fcurves_collection, fcurve) pairs for the active Action/Slot on obj."""
    ad = getattr(obj, "animation_data", None)
    if ad is None or ad.action is None:
        return []
    act = ad.action

    # Blender 4.4+/5.x Layered Action API
    if hasattr(act, "layers") and not getattr(act, "is_action_legacy", False):
        slot = getattr(ad, "action_slot", None)
        if slot is None:
            return []
        pairs: List[Tuple[object, object]] = []
        for layer in act.layers:
            for strip in layer.strips:
                if hasattr(strip, "channelbag"):
                    cb = strip.channelbag(slot, ensure=False)
                    if cb is not None and hasattr(cb, "fcurves"):
                        for fc in list(cb.fcurves):
                            pairs.append((cb.fcurves, fc))
        return pairs

    # Legacy Blender 4.x fallback
    if hasattr(act, "fcurves"):
        return [(act.fcurves, fc) for fc in list(act.fcurves)]
    return []


def get_object_action_fcurves(obj) -> list:
    """Return flat list of F-Curves bound to obj's active Action & Slot."""
    return [fc for _, fc in iter_object_fcurve_collections(obj)]


def extract_pose_bone_name_from_path(data_path: str) -> str:
    """Extract bone name from F-Curve data_path like 'pose.bones[\"Bone\"].rotation_quaternion'."""
    m = _POSE_BONE_PATH_RE.match(data_path or "")
    if not m:
        return ""
    return m.group(2)


def get_animated_pose_bone_names(arm_obj) -> Set[str]:
    """Return set of pose bone names that currently have F-Curves in arm_obj's active Action."""
    names: Set[str] = set()
    for fc in get_object_action_fcurves(arm_obj):
        bname = extract_pose_bone_name_from_path(getattr(fc, "data_path", ""))
        if bname:
            names.add(bname)
    return names


def remove_pose_bone_fcurves(arm_obj, bone_names: Iterable[str]) -> int:
    """Remove rotation/location/scale F-Curves for the specified pose bones. Returns removed count."""
    target_set = set(bone_names)
    if not target_set:
        return 0
    removed = 0
    for fcurves_coll, fc in iter_object_fcurve_collections(arm_obj):
        bname = extract_pose_bone_name_from_path(getattr(fc, "data_path", ""))
        if bname in target_set:
            fcurves_coll.remove(fc)
            removed += 1
    return removed
