"""Pure-Python 2D convex polar morph wheel solver & mesh-aware blend analyzer.

Strictly free of ``bpy`` imports so it can be unit-tested directly under system Python.

Design rationale (verified empirically across 6 diverse MMD PMX models):
- Same-region MMD morphs (e.g. Brow Jaccard 0.80-1.00, Eye Jaccard 0.70-0.99,
  Mouth vowels Jaccard 0.71-0.98) encode absolute target poses, so naive square
  2D controllers that allow (1.0, 1.0) cause 1.5x-2.0x overshoot and 115-318
  flipped triangles.
- A polar wheel with partition-of-unity angular weights ensures sum(w_k) = r <= 1.0
  and w_k >= 0 everywhere inside and outside the rim, eliminating nearly all
  triangle inversions while giving pure 1.0 at every cardinal/diagonal anchor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

TWO_PI = 2.0 * math.pi


@dataclass
class SpokeSpec:
    """One directional expression anchor on a 2D wheel or 1D vertical track."""

    slot_id: str
    label: str
    icon_id: str
    angle_rad: float
    morph_name: str
    source_type: str  # "NATIVE" | "SPLIT" | "GROUP_BAKED" | "GROUP_SPLIT"
    is_split: bool  # True if exclusive to this wheel (split or baked key not on slider board)
    ccw_gap: float = math.pi * 0.5
    cw_gap: float = math.pi * 0.5
    gamma: float = 1.0
    raw_morph_name: str = ""


@dataclass
class WheelSpec:
    """Generalized 2D polar wheel or 1D vertical slider control specification."""

    ctrl_name: str
    frame_name: str
    title: str
    radius: float
    spokes: list[SpokeSpec] = field(default_factory=list)
    mode: str = "WHEEL"  # "WHEEL" (2D polar) | "VERTICAL" (1D Y-axis track)
    side: str = ""  # ".L" | ".R" | ""


@dataclass(frozen=True)
class SpokeTemplate:
    slot_id: str
    label: str
    icon_id: str
    angle_deg: float
    sem_ids: tuple[str, ...]
    prefer_names: tuple[str, ...] = ()


def normalize_angle_2pi(rad: float) -> float:
    a = rad % TWO_PI
    if a < 0.0:
        a += TWO_PI
    return a


def wrap_angle_pi(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def get_eye_templates(side: str) -> list[SpokeTemplate]:
    """4 universal eye wheel spokes (mirrored OUT/IN for .L vs .R X-Mirror Pose Mode)."""
    is_left = side == ".L"
    out_deg = 0.0 if is_left else 180.0
    in_deg = 180.0 if is_left else 0.0
    if is_left:
        smile_sems = ("blink_smile_l", "blink_smile")
        blink_sems = ("blink_l", "blink_both")
    else:
        smile_sems = ("blink_smile_r", "blink_smile")
        blink_sems = ("blink_r", "blink_both")
    return [
        SpokeTemplate("eye_wide", "WIDE", "eye_wide", 90.0, ("eye_wide",)),
        SpokeTemplate("blink_smile", "SML", "eye_smile", out_deg, smile_sems),
        SpokeTemplate("blink", "BLK", "eye_blink", -90.0, blink_sems),
        SpokeTemplate("eye_jito", "JITO", "eye_jito", in_deg, ("eye_jito",)),
    ]


def get_brow_templates(side: str) -> list[SpokeTemplate]:
    """5 universal brow wheel spokes (eliminates hidden ROT_Z control)."""
    is_left = side == ".L"
    sml_deg = 30.0 if is_left else 150.0
    sad_deg = -25.0 if is_left else -155.0
    ang_deg = 180.0 if is_left else 0.0
    sad_icon = "brow_sad_l" if is_left else "brow_sad_r"
    ang_icon = "brow_angry_l" if is_left else "brow_angry_r"
    return [
        SpokeTemplate("brow_up", "UP", "arrow_up", 90.0, ("brow_up",)),
        SpokeTemplate("brow_smile", "SML", "brow_smile", sml_deg, ("brow_smile",)),
        SpokeTemplate(
            "brow_sad", "SAD", sad_icon, sad_deg, ("brow_sad",),
            prefer_names=("Brow_Sad", "Brow_Sad.L", "Brow_Sad.R", "Brow_Ha"),
        ),
        SpokeTemplate("brow_down", "DN", "arrow_down", -90.0, ("brow_down",)),
        SpokeTemplate(
            "brow_angry", "ANG", ang_icon, ang_deg, ("brow_angry",),
            prefer_names=("Brow_Angry", "Brow_Angry.L", "Brow_Angry.R"),
        ),
    ]


def get_mouth_templates() -> list[SpokeTemplate]:
    """8-spoke mouth wheel: closed moods on upper semicircle, vowels U-O-A-E-I on lower."""
    return [
        SpokeTemplate(
            "mouth_smile", "SML", "mouth_smile", 90.0, ("mouth_smile",),
            prefer_names=("Mouth_Smile", "Mouth_Grin", "Mouth_Nihihi", "Mouth_Nishishi"),
        ),
        SpokeTemplate("mouth_cat", "CAT", "mouth_cat", 45.0, ("mouth_cat",)),
        SpokeTemplate("vowel_i", "I", "mouth_i", 0.0, ("vowel_i",)),
        SpokeTemplate("vowel_e", "E", "mouth_e", -45.0, ("vowel_e",)),
        SpokeTemplate("vowel_a", "A", "mouth_a", -90.0, ("vowel_a",)),
        SpokeTemplate("vowel_o", "O", "mouth_o", -135.0, ("vowel_o",)),
        SpokeTemplate("vowel_u", "U", "mouth_u", 180.0, ("vowel_u",)),
        SpokeTemplate("mouth_frown", "FRN", "mouth_frown", 135.0, ("mouth_frown",)),
    ]


def get_corner_templates() -> list[SpokeTemplate]:
    """1D vertical orthogonal mouth corner track."""
    return [
        SpokeTemplate("mouth_corner_up", "UP", "arrow_up", 90.0, ("mouth_corner_up",)),
        SpokeTemplate("mouth_corner_down", "DN", "arrow_down", -90.0, ("mouth_corner_down",)),
    ]


def compute_circular_gaps(spokes: list[SpokeSpec]) -> None:
    """Compute exact positive CCW and CW angular gaps between surviving neighboring spokes."""
    n = len(spokes)
    if n == 0:
        return
    if n == 1:
        spokes[0].ccw_gap = math.pi
        spokes[0].cw_gap = math.pi
        return
    order = sorted(range(n), key=lambda i: normalize_angle_2pi(spokes[i].angle_rad))
    for pos, idx in enumerate(order):
        nxt_idx = order[(pos + 1) % n]
        prv_idx = order[(pos - 1) % n]
        th = normalize_angle_2pi(spokes[idx].angle_rad)
        th_n = normalize_angle_2pi(spokes[nxt_idx].angle_rad)
        th_p = normalize_angle_2pi(spokes[prv_idx].angle_rad)
        ccw = (th_n - th) % TWO_PI
        cw = (th - th_p) % TWO_PI
        spokes[idx].ccw_gap = ccw if ccw > 1e-4 else TWO_PI
        spokes[idx].cw_gap = cw if cw > 1e-4 else TWO_PI


def make_spoke_driver_expr(
    spoke: SpokeSpec,
    radius: float,
    var_x: str = "x",
    var_y: str = "y",
    mode: str = "WHEEL",
) -> str:
    """Build a compact Blender 5.3 Simple Expression driver string for a wheel/track spoke.

    Guaranteed finite at (0, 0), strictly non-negative, and bounded in [0, 1].
    """
    inv_r = 1.0 / max(1e-5, float(radius))
    if mode == "VERTICAL":
        sign = "" if math.sin(spoke.angle_rad) >= 0.0 else "-"
        return f"max(0.0,min(1.0,{sign}{var_y}*{inv_r:.4f}))"

    ck = math.cos(spoke.angle_rad)
    sk = math.sin(spoke.angle_rad)
    ccw_g = max(0.05, float(spoke.ccw_gap))
    cw_g = max(0.05, float(spoke.cw_gap))
    inv_ccw = 1.0 / ccw_g
    inv_cw = 1.0 / cw_g

    # Clean up tiny floating-point trig noise like 6.12e-17
    if abs(ck) < 1e-6:
        ck = 0.0
    if abs(sk) < 1e-6:
        sk = 0.0

    # atan2(y*c - x*s, x*c + y*s) == wrap_pi(phi - theta)
    num_parts: list[str] = []
    if ck != 0.0:
        num_parts.append(f"{var_y}" if abs(ck - 1.0) < 1e-5 else (f"-{var_y}" if abs(ck + 1.0) < 1e-5 else f"{var_y}*({ck:.5f})"))
    if sk != 0.0:
        term = f"{var_x}" if abs(sk - 1.0) < 1e-5 else (f"-{var_x}" if abs(sk + 1.0) < 1e-5 else f"{var_x}*({sk:.5f})")
        if num_parts:
            num_parts.append(f"-{term}" if not term.startswith("-") else f"+{term[1:]}")
        else:
            num_parts.append(f"-{term}" if not term.startswith("-") else term[1:])
    num_s = "".join(num_parts) if num_parts else "0.0"

    den_parts: list[str] = []
    if ck != 0.0:
        den_parts.append(f"{var_x}" if abs(ck - 1.0) < 1e-5 else (f"-{var_x}" if abs(ck + 1.0) < 1e-5 else f"{var_x}*({ck:.5f})"))
    if sk != 0.0:
        term = f"{var_y}" if abs(sk - 1.0) < 1e-5 else (f"-{var_y}" if abs(sk + 1.0) < 1e-5 else f"{var_y}*({sk:.5f})")
        if den_parts:
            den_parts.append(f"+{term}" if not term.startswith("-") else term)
        else:
            den_parts.append(term)
    den_s = "".join(den_parts) if den_parts else "0.0"

    ang = f"atan2({num_s},{den_s})"
    a_core = f"max(0.0,1.0-max(0.0,{ang})*{inv_ccw:.4f}-max(0.0,-{ang})*{inv_cw:.4f})"
    if abs(spoke.gamma - 1.0) > 1e-3:
        a_term = f"({a_core})**{spoke.gamma:.2f}"
    else:
        a_term = a_core
    rad_term = f"min(1.0,sqrt({var_x}*{var_x}+{var_y}*{var_y})*{inv_r:.4f})"
    return f"{rad_term}*{a_term}"


def eval_wheel_weights(wheel: WheelSpec, x: float, y: float) -> dict[str, float]:
    """Exact pure-Python mirror of the Blender polar/vertical driver expressions."""
    out: dict[str, float] = {}
    inv_r = 1.0 / max(1e-5, float(wheel.radius))
    if wheel.mode == "VERTICAL":
        for sp in wheel.spokes:
            val = y * inv_r if math.sin(sp.angle_rad) >= 0.0 else -y * inv_r
            out[sp.slot_id] = max(0.0, min(1.0, val))
        return out

    r_norm = min(1.0, math.hypot(x, y) * inv_r)
    if r_norm <= 1e-12:
        return {sp.slot_id: 0.0 for sp in wheel.spokes}

    for sp in wheel.spokes:
        ck = math.cos(sp.angle_rad)
        sk = math.sin(sp.angle_rad)
        delta = math.atan2(y * ck - x * sk, x * ck + y * sk)
        ccw_g = max(0.05, float(sp.ccw_gap))
        cw_g = max(0.05, float(sp.cw_gap))
        a = max(0.0, 1.0 - max(0.0, delta) / ccw_g - max(0.0, -delta) / cw_g)
        if abs(sp.gamma - 1.0) > 1e-3:
            a = a ** sp.gamma
        out[sp.slot_id] = r_norm * a
    return out


def compute_lr_split_weights(
    basis_co_arm: np.ndarray,
    delta: np.ndarray,
    disp_thresh: float = 0.0008,
    mid_band: float = 0.004,
    max_mid_fraction: float = 0.03,
) -> dict[str, Any]:
    """Classify a morph's affected side from actual armature-space vertex deltas and compute smooth L/R masks.

    Smooth ramp inside ``|x| < mid_band`` guarantees ``w_L + w_R == 1.0`` everywhere
    with zero midline seam tearing and zero cross-eye bleed.
    """
    mag = np.linalg.norm(delta, axis=1)
    active = mag >= disp_thresh
    if not np.any(active):
        return {
            "side": "UNKNOWN",
            "can_split": False,
            "pos_x": 0,
            "neg_x": 0,
            "mid_x": 0,
            "centroid": None,
            "min_y": None,
            "centroid_L": None,
            "centroid_R": None,
            "min_y_L": None,
            "min_y_R": None,
            "w_L": None,
            "w_R": None,
        }

    act_co = basis_co_arm[active]
    pos_mask = act_co[:, 0] > 0.002
    neg_mask = act_co[:, 0] < -0.002
    mid_mask = ~(pos_mask | neg_mask)
    pos_x = int(np.sum(pos_mask))
    neg_x = int(np.sum(neg_mask))
    mid_x = int(np.sum(mid_mask))
    total_act = max(1, int(np.sum(active)))
    lr_total = max(1, pos_x + neg_x)

    if pos_x >= 5 and (pos_x / lr_total) >= 0.85:
        side = "L"
    elif neg_x >= 5 and (neg_x / lr_total) >= 0.85:
        side = "R"
    elif pos_x >= 5 and neg_x >= 5 and 0.30 <= (pos_x / lr_total) <= 0.70:
        side = "BOTH"
    else:
        side = "UNKNOWN"

    can_split = (side == "BOTH") and ((mid_x / float(total_act)) < max_mid_fraction)

    # Smooth partition-of-unity L/R weights (exact 1.0 / 0.0 outside |x| >= mid_band)
    band = max(1e-5, float(mid_band))
    w_l = np.clip(0.5 + basis_co_arm[:, 0] / (2.0 * band), 0.0, 1.0).astype(np.float32)
    w_r = (1.0 - w_l).astype(np.float32)

    return {
        "side": side,
        "can_split": can_split,
        "pos_x": pos_x,
        "neg_x": neg_x,
        "mid_x": mid_x,
        "centroid": tuple(float(v) for v in np.mean(act_co, axis=0)),
        "min_y": float(np.min(act_co[:, 1])),
        "centroid_L": tuple(float(v) for v in np.mean(act_co[pos_mask], axis=0)) if pos_x > 0 else None,
        "centroid_R": tuple(float(v) for v in np.mean(act_co[neg_mask], axis=0)) if neg_x > 0 else None,
        "min_y_L": float(np.min(act_co[pos_mask, 1])) if pos_x > 0 else None,
        "min_y_R": float(np.min(act_co[neg_mask, 1])) if neg_x > 0 else None,
        "w_L": w_l,
        "w_R": w_r,
    }


def evaluate_pair_distortion(
    base_co: np.ndarray,
    faces_np: np.ndarray,
    delta_a: np.ndarray,
    delta_b: np.ndarray,
    wa: float = 0.5,
    wb: float = 0.5,
    active_thresh: float = 1e-4,
) -> dict[str, Any]:
    """Measure newly flipped triangles, displacement overshoot, and area blowup for a 2-morph blend."""
    if faces_np.shape[0] == 0:
        return {"flipped": 0, "ok_tris": 0, "flip_ratio": 0.0, "overshoot": 1.0, "area_blowup": 1.0}

    ma = np.linalg.norm(delta_a, axis=1) > active_thresh
    mb = np.linalg.norm(delta_b, axis=1) > active_thresh
    active_v = ma | mb
    tri_mask = active_v[faces_np[:, 0]] | active_v[faces_np[:, 1]] | active_v[faces_np[:, 2]]
    if not np.any(tri_mask):
        return {"flipped": 0, "ok_tris": 0, "flip_ratio": 0.0, "overshoot": 1.0, "area_blowup": 1.0}

    f = faces_np[tri_mask]

    def _tri_na(co: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cr = np.cross(co[f[:, 1]] - co[f[:, 0]], co[f[:, 2]] - co[f[:, 0]])
        return cr, np.linalg.norm(cr, axis=1)

    c0, a0 = _tri_na(base_co)
    ca, aa = _tri_na(base_co + delta_a)
    cb, ab = _tri_na(base_co + delta_b)
    cm, am = _tri_na(base_co + wa * delta_a + wb * delta_b)

    ok = (np.sum(ca * c0, axis=1) > 0.0) & (np.sum(cb * c0, axis=1) > 0.0) & (a0 > 1e-10)
    ok_tris = int(np.sum(ok))
    flipped = int(np.sum(ok & (np.sum(cm * c0, axis=1) < 0.0)))
    flip_ratio = flipped / float(max(1, ok_tris))

    ms = max(float(np.linalg.norm(delta_a, axis=1).max()), float(np.linalg.norm(delta_b, axis=1).max()), 1e-6)
    overshoot = float(np.linalg.norm(wa * delta_a + wb * delta_b, axis=1).max()) / ms
    max_ref_a = np.maximum(np.maximum(a0, aa), ab) + 1e-9
    area_blowup = float(np.max(am / max_ref_a)) if am.size > 0 else 1.0

    return {
        "flipped": flipped,
        "ok_tris": ok_tris,
        "flip_ratio": flip_ratio,
        "overshoot": overshoot,
        "area_blowup": area_blowup,
    }


def auto_damp_wheel_gammas(
    wheel: WheelSpec,
    base_co: np.ndarray,
    faces_np: np.ndarray,
    spoke_deltas: dict[str, np.ndarray],
    gamma_candidates: tuple[float, ...] = (1.2, 1.35, 1.5),
    flip_count_thresh: int = 10,
    flip_ratio_thresh: float = 0.01,
) -> list[tuple[str, str, float, int, int]]:
    """Apply minimal mild gamma damping (>=1.0) on adjacent spoke pairs that fold under 50/50 blend.

    Returns diagnostic list of ``(slot_a, slot_b, chosen_gamma, base_flips, final_flips)`` for adjusted pairs.
    """
    if wheel.mode != "WHEEL" or len(wheel.spokes) < 2 or faces_np.shape[0] == 0:
        return []

    order = sorted(wheel.spokes, key=lambda sp: normalize_angle_2pi(sp.angle_rad))
    adjustments: list[tuple[str, str, float, int, int]] = []

    for i in range(len(order)):
        sp_a = order[i]
        sp_b = order[(i + 1) % len(order)]
        da = spoke_deltas.get(sp_a.slot_id)
        db = spoke_deltas.get(sp_b.slot_id)
        if da is None or db is None:
            continue

        base_m = evaluate_pair_distortion(base_co, faces_np, da, db, 0.5, 0.5)
        if base_m["flipped"] <= flip_count_thresh or base_m["flip_ratio"] <= flip_ratio_thresh:
            continue

        best_gamma = 1.0
        best_flips = base_m["flipped"]
        for gc in gamma_candidates:
            w = 0.5 ** gc
            m = evaluate_pair_distortion(base_co, faces_np, da, db, w, w)
            if m["flipped"] < best_flips:
                best_flips = m["flipped"]
                best_gamma = gc
                if m["flipped"] <= flip_count_thresh or m["flip_ratio"] <= flip_ratio_thresh:
                    break

        if best_gamma > 1.0:
            sp_a.gamma = max(sp_a.gamma, best_gamma)
            sp_b.gamma = max(sp_b.gamma, best_gamma)
            adjustments.append((sp_a.slot_id, sp_b.slot_id, best_gamma, base_m["flipped"], best_flips))

    return adjustments
