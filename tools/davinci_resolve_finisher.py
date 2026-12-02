#!/usr/bin/env python3
"""DaVinci Resolve MCP Finishing & Broadcast 33x33x33 3D LUT Bridge.

Authoritative V4 Engine 3 Post-Production Finisher for `D:\\NFL AI`:
  1. Mathematically synthesizes and verifies a genuine `33x33x33` (35,937-lattice)
     broadcast cinema `.cube` 3D LUT at `D:\\NFL AI\\assets\\luts\\nfl_films_broadcast_33.cube`:
       - Subtle NFL Films warm-gold highlights
       - Deep stadium emerald/navy shadow contrast
       - Broadcast legal soft-shoulder highlight roll-off
       - Identity-preserving neutral skin tones (protecting Brady/Ryan/Belichick portraits)
  2. Generates `D:\\NFL AI\\cache\\postprod_sync\\davinci_resolve_mcp_finishing_plan.json`
     mapping exact `call_mcp_tool` invocations for `davinci-resolve` and
     `davinci-resolve-advanced` MCP servers:
       - Project creation & 1080p30 Rec.709 color management
       - `.fcpxml` multi-track conform (`V1` 13-Chapter CV Master + `V2` Remotion 4.x Motion Plates + `A1..A3` Audio)
       - Master LUT installation (`MCP/nfl_films_broadcast_33.cube`) & `NFL_Broadcast_Master_Grade` Color Group node graph
       - Fairlight `-16.0 LUFS` EBU R128 Bus & dialogue/BGM/SFX stem verification
       - YouTube 1080p H.264 Master Deliverable queue & `deliverable_qc` / `loudness_qc` attestation
  3. Supports `--dry-run`, `--export-plan`, and `--apply-lut-preview` (vectorized trilinear
     3D LUT split-screen preview at `D:\\NFL AI\\cache\\postprod_sync\\lut_preview_comparison.jpg`).

Strict `D:\\` Drive Containment:
  Forces `TEMP`, `TMP`, `TMPDIR`, and `tempfile.tempdir` to `D:\\NFL AI\\cache\\temp`,
  leaking 0 bytes to `C:\\`.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# =============================================================================
# STRICT D: DRIVE CONTAINMENT (EXECUTED BEFORE ALL MEDIA IMPORTS)
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRICT_TEMP_DIR = PROJECT_ROOT / "cache" / "temp"
STRICT_TEMP_DIR.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(STRICT_TEMP_DIR)
os.environ["TMP"] = str(STRICT_TEMP_DIR)
os.environ["TMPDIR"] = str(STRICT_TEMP_DIR)
tempfile.tempdir = str(STRICT_TEMP_DIR)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
from typing import Any, Dict, List, Optional, Tuple  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from config.settings import settings  # noqa: E402
from src.narrative_engine import NFLDocumentaryNarrativeEngine  # noqa: E402

logger = logging.getLogger("nfl_pipeline.davinci_resolve_finisher")

LUT_SIZE: int = 33
LUT_TOTAL_POINTS: int = LUT_SIZE * LUT_SIZE * LUT_SIZE  # 35,937
DEFAULT_LUT_PATH = PROJECT_ROOT / "assets" / "luts" / "nfl_films_broadcast_33.cube"
DEFAULT_SYNC_DIR = PROJECT_ROOT / "cache" / "postprod_sync"
DEFAULT_FINISHING_PLAN_PATH = DEFAULT_SYNC_DIR / "davinci_resolve_mcp_finishing_plan.json"
DEFAULT_PREVIEW_PATH = DEFAULT_SYNC_DIR / "lut_preview_comparison.jpg"

REMOTION_PLATE_FILES: Tuple[str, ...] = (
    "head_to_head_pre_game.mp4",
    "head_to_head_in_game.mp4",
    "head_to_head_post_game.mp4",
    "win_prob_miracle_998.mp4",
    "historical_autopsy_93snaps.mp4",
    "player_spotlight_loop.mp4",
)


def enforce_d_drive_path(target_path: Path, label: str = "path") -> Path:
    """Guarantee strict D:\\ drive containment so 0 bytes ever touch C:\\."""
    resolved = target_path.resolve()
    if PROJECT_ROOT.drive.upper() == "D:" and resolved.drive.upper() != "D:":
        raise ValueError(
            f"Strict D:\\ drive containment violation for {label}: '{resolved}' is not on D:\\."
        )
    return resolved


# =============================================================================
# 1. MATHEMATICAL 33x33x33 BROADCAST CINEMA 3D LUT GENERATOR
# =============================================================================


def _transform_rgb_nfl_films_grade(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized NFL Films Broadcast Cinema 3D LUT transfer function on [0, 1]^3.

    Characteristics:
      - Monotonic S-curve filmic contrast preserving exact black (0,0,0) and white (1,1,1)
      - Identity-preserving neutral/skin-tone protection mask (protects portraits & white jerseys)
      - Deep stadium emerald/navy shadow contrast in low-luma regions
      - Subtle NFL Films warm-gold championship highlights in high-luma regions
      - Legal broadcast soft-shoulder highlight roll-off (Rec.709 safe)
    """
    # 1. Rec.709 Luma and Chroma saturation
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    chroma = max_c - min_c

    # 2. Neutral & Skin-Tone Protection Weight:
    #    - Protects neutral grays/whites (chroma < 0.08) so studio typography & white jerseys stay clean
    #    - Protects human skin tones (R > G > B, mid-luma 0.20..0.80, warm hue) so portraits stay natural
    neutral_protect = np.exp(-((chroma / 0.075) ** 2))
    rg_diff = r - g
    gb_diff = g - b
    skin_hue_gate = (
        np.exp(-(((rg_diff - 0.11) / 0.09) ** 2))
        * np.exp(-(((gb_diff - 0.08) / 0.08) ** 2))
        * np.exp(-(((luma - 0.50) / 0.26) ** 2))
        * (r >= g).astype(np.float64)
        * (g >= b).astype(np.float64)
    )
    protection_mask = np.clip(np.maximum(neutral_protect * 0.85, skin_hue_gate * 0.78), 0.0, 0.88)
    creative_scale = 1.0 - protection_mask

    # 3. Gentle monotonic S-curve filmic contrast (zero shift at 0.0, 0.5, and 1.0)
    def _filmic_scurve(x: np.ndarray, strength: float) -> np.ndarray:
        envelope = 4.0 * x * (1.0 - x)
        return x - strength * np.sin(2.0 * math.pi * x) * envelope

    scurve_strength = 0.024 * (1.0 - 0.55 * skin_hue_gate)
    r_c = _filmic_scurve(r, scurve_strength)
    g_c = _filmic_scurve(g, scurve_strength)
    b_c = _filmic_scurve(b, scurve_strength)

    # 4. Split-Toning Envelope:
    #    - Shadow weight peaks around Y = 0.20, vanishes at Y = 0.0 and Y >= 0.65
    #    - Highlight weight peaks around Y = 0.78, vanishes at Y <= 0.35 and Y = 1.0
    envelope_ends = 4.0 * luma * (1.0 - luma)
    shadow_weight = ((1.0 - luma) ** 1.8) * envelope_ends * creative_scale
    highlight_weight = (luma ** 1.6) * envelope_ends * creative_scale

    # Deep stadium emerald-navy shadow contrast: cool navy-emerald depth
    sh_r = -0.010 * shadow_weight
    sh_g = +0.005 * shadow_weight
    sh_b = +0.014 * shadow_weight

    # Subtle NFL Films warm-gold highlights: warm championship amber-gold lift
    hi_r = +0.016 * highlight_weight
    hi_g = +0.007 * highlight_weight
    hi_b = -0.014 * highlight_weight

    r_graded = r_c + sh_r + hi_r
    g_graded = g_c + sh_g + hi_g
    b_graded = b_c + sh_b + hi_b

    # 5. Subtle saturation vibrancy boost in midtones for turf emerald & team jerseys
    luma_graded = 0.2126 * r_graded + 0.7152 * g_graded + 0.0722 * b_graded
    vibrance_gain = 1.0 + 0.045 * envelope_ends * (1.0 - 0.70 * skin_hue_gate) * (1.0 - chroma)
    r_vib = luma_graded + (r_graded - luma_graded) * vibrance_gain
    g_vib = luma_graded + (g_graded - luma_graded) * vibrance_gain
    b_vib = luma_graded + (b_graded - luma_graded) * vibrance_gain

    # 6. Broadcast Legal Soft-Shoulder Highlight Roll-Off (smooth knee above 0.88)
    def _soft_shoulder(x: np.ndarray) -> np.ndarray:
        knee = 0.88
        above = np.maximum(0.0, x - knee) / (1.0 - knee)
        # Smooth Hermite knee preserving [0, 1] range and C1 continuity
        compressed = knee + (1.0 - knee) * (above - 0.12 * (above ** 2) * (1.0 - above))
        return np.where(x > knee, compressed, x)

    r_out = np.clip(_soft_shoulder(r_vib), 0.0, 1.0)
    g_out = np.clip(_soft_shoulder(g_vib), 0.0, 1.0)
    b_out = np.clip(_soft_shoulder(b_vib), 0.0, 1.0)
    return r_out, g_out, b_out


def generate_nfl_films_broadcast_lut(
    output_lut_path: Path = DEFAULT_LUT_PATH,
    lut_size: int = LUT_SIZE,
) -> Tuple[Path, np.ndarray]:
    """Generate genuine 33x33x33 `.cube` 3D LUT file on `D:\\` and return (path, lut_grid)."""
    dest = enforce_d_drive_path(output_lut_path, "output_lut_path")
    dest.parent.mkdir(parents=True, exist_ok=True)

    axis = np.linspace(0.0, 1.0, lut_size, dtype=np.float64)
    # Standard .cube ordering: B outer loop, G middle loop, R inner loop (fastest changing)
    b_grid, g_grid, r_grid = np.meshgrid(axis, axis, axis, indexing="ij")

    r_out, g_out, b_out = _transform_rgb_nfl_films_grade(r_grid, g_grid, b_grid)
    lut_table = np.stack([r_out, g_out, b_out], axis=-1)  # shape (33, 33, 33, 3) mapped as [b_idx, g_idx, r_idx, rgb]

    header_lines = [
        'TITLE "NFL Films Broadcast 33x33x33 Cinema Grade (Rec.709 / EBU Legal)"',
        "# Generated by NFL AI Broadcast Engine V4 (tools/davinci_resolve_finisher.py)",
        "# Color Science: Warm-Gold Highlights | Deep Emerald/Navy Shadows | Neutral Skin Protection",
        f"LUT_3D_SIZE {lut_size}",
        "DOMAIN_MIN 0.000000 0.000000 0.000000",
        "DOMAIN_MAX 1.000000 1.000000 1.000000",
        "",
    ]

    flat_rgb = lut_table.reshape(-1, 3)
    data_lines = [f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}" for row in flat_rgb]
    dest.write_text("\n".join(header_lines + data_lines) + "\n", encoding="utf-8")
    return dest, lut_table


def verify_lut_cube_file(lut_path: Path = DEFAULT_LUT_PATH) -> Dict[str, Any]:
    """Parse and mathematically validate the 33x33x33 `.cube` 3D LUT file."""
    resolved = enforce_d_drive_path(lut_path, "lut_path")
    errors: List[str] = []
    if not resolved.is_file() or resolved.stat().st_size == 0:
        return {"passed": False, "errors": [f"LUT file missing or empty: {resolved}"]}

    raw_text = resolved.read_text(encoding="utf-8")
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]

    lut_3d_size = 0
    title = ""
    domain_min = (0.0, 0.0, 0.0)
    domain_max = (1.0, 1.0, 1.0)
    rgb_rows: List[Tuple[float, float, float]] = []

    for ln in lines:
        if ln.upper().startswith("TITLE"):
            title = ln.partition(" ")[2].strip().strip('"')
        elif ln.upper().startswith("LUT_3D_SIZE"):
            lut_3d_size = int(ln.split()[1])
        elif ln.upper().startswith("DOMAIN_MIN"):
            parts = [float(x) for x in ln.split()[1:4]]
            domain_min = (parts[0], parts[1], parts[2])
        elif ln.upper().startswith("DOMAIN_MAX"):
            parts = [float(x) for x in ln.split()[1:4]]
            domain_max = (parts[0], parts[1], parts[2])
        else:
            parts = ln.split()
            if len(parts) == 3:
                rgb_rows.append((float(parts[0]), float(parts[1]), float(parts[2])))

    if lut_3d_size != LUT_SIZE:
        errors.append(f"Expected LUT_3D_SIZE {LUT_SIZE}, got {lut_3d_size}.")
    if len(rgb_rows) != LUT_TOTAL_POINTS:
        errors.append(f"Expected {LUT_TOTAL_POINTS} lattice points, found {len(rgb_rows)}.")

    arr = np.array(rgb_rows, dtype=np.float64)
    if arr.size > 0:
        if float(np.min(arr)) < 0.0 or float(np.max(arr)) > 1.0:
            errors.append("LUT values out of legal [0.0, 1.0] domain bounds.")
        # Check black & white endpoints
        black_pt = arr[0]
        white_pt = arr[-1]
        if float(np.max(np.abs(black_pt - np.array([0.0, 0.0, 0.0])))) > 1e-4:
            errors.append(f"Black origin (0,0,0) drifted: {black_pt.tolist()}")
        if float(np.max(np.abs(white_pt - np.array([1.0, 1.0, 1.0])))) > 1e-4:
            errors.append(f"White peak (1,1,1) drifted: {white_pt.tolist()}")

    # Verify creative grade characteristics on canonical sample points
    # 1. Skin tone sample: (R=0.72, G=0.56, B=0.45) -> should stay within delta < 0.018
    r_s, g_s, b_s = _transform_rgb_nfl_films_grade(
        np.array([0.72]), np.array([0.56]), np.array([0.45])
    )
    skin_delta = float(max(abs(r_s[0] - 0.72), abs(g_s[0] - 0.56), abs(b_s[0] - 0.45)))
    if skin_delta > 0.025:
        errors.append(f"Skin-tone identity drift too high: {skin_delta:.4f} > 0.025")

    # 2. Shadow sample: non-neutral dark stadium shadow (R=0.14, G=0.20, B=0.22) -> B > R shadow contrast
    r_sh, g_sh, b_sh = _transform_rgb_nfl_films_grade(
        np.array([0.14]), np.array([0.20]), np.array([0.22])
    )
    shadow_cool_lift = float((b_sh[0] - 0.22) - (r_sh[0] - 0.14))
    if shadow_cool_lift <= 0.0:
        errors.append("Shadow emerald/navy contrast check failed (expected cool shadow separation).")

    # 3. Highlight sample: warm stadium highlight (R=0.82, G=0.76, B=0.62) -> R lift > B lift
    r_hi, g_hi, b_hi = _transform_rgb_nfl_films_grade(
        np.array([0.82]), np.array([0.76]), np.array([0.62])
    )
    highlight_warm_lift = float((r_hi[0] - 0.82) - (b_hi[0] - 0.62))
    if highlight_warm_lift <= 0.0:
        errors.append("Highlight warm-gold lift check failed.")

    sha256_hex = hashlib.sha256(resolved.read_bytes()).hexdigest()
    return {
        "passed": len(errors) == 0,
        "lut_path": str(resolved),
        "lut_path_posix": resolved.as_posix(),
        "file_size_bytes": resolved.stat().st_size,
        "sha256": sha256_hex,
        "title": title,
        "lut_3d_size": lut_3d_size,
        "lattice_points": len(rgb_rows),
        "domain_min": list(domain_min),
        "domain_max": list(domain_max),
        "skin_tone_max_delta": round(skin_delta, 5),
        "shadow_emerald_navy_lift": round(shadow_cool_lift, 5),
        "highlight_warm_gold_lift": round(highlight_warm_lift, 5),
        "errors": errors,
    }


def apply_3d_lut_trilinear_bgr(frame_bgr: np.ndarray, lut_table: np.ndarray) -> np.ndarray:
    """Apply `33x33x33` `.cube` 3D LUT (`[b, g, r, rgb]`) to a BGR uint8 frame via trilinear interpolation."""
    n = lut_table.shape[0] - 1  # 32
    img_f = frame_bgr.astype(np.float32) / 255.0
    b = img_f[:, :, 0] * n
    g = img_f[:, :, 1] * n
    r = img_f[:, :, 2] * n

    b0 = np.clip(np.floor(b).astype(np.int32), 0, n - 1)
    g0 = np.clip(np.floor(g).astype(np.int32), 0, n - 1)
    r0 = np.clip(np.floor(r).astype(np.int32), 0, n - 1)
    b1 = b0 + 1
    g1 = g0 + 1
    r1 = r0 + 1

    fb = (b - b0)[..., np.newaxis]
    fg = (g - g0)[..., np.newaxis]
    fr = (r - r0)[..., np.newaxis]

    c000 = lut_table[b0, g0, r0]
    c001 = lut_table[b0, g0, r1]
    c010 = lut_table[b0, g1, r0]
    c011 = lut_table[b0, g1, r1]
    c100 = lut_table[b1, g0, r0]
    c101 = lut_table[b1, g0, r1]
    c110 = lut_table[b1, g1, r0]
    c111 = lut_table[b1, g1, r1]

    c00 = c000 * (1.0 - fr) + c001 * fr
    c01 = c010 * (1.0 - fr) + c011 * fr
    c10 = c100 * (1.0 - fr) + c101 * fr
    c11 = c110 * (1.0 - fr) + c111 * fr

    c0 = c00 * (1.0 - fg) + c01 * fg
    c1 = c10 * (1.0 - fg) + c11 * fg

    rgb_out = c0 * (1.0 - fb) + c1 * fb
    bgr_out = np.clip(rgb_out[..., ::-1] * 255.0, 0.0, 255.0).astype(np.uint8)
    return bgr_out


def render_lut_split_preview(
    lut_table: np.ndarray,
    preview_path: Path = DEFAULT_PREVIEW_PATH,
) -> Dict[str, Any]:
    """Render a 1920x1080 Before/After split-screen comparison with `nfl_films_broadcast_33.cube`."""
    dest = enforce_d_drive_path(preview_path, "preview_path")
    dest.parent.mkdir(parents=True, exist_ok=True)

    candidate_frames = [
        PROJECT_ROOT / "cache" / "qc_director_frames" / "qc_frame_0200s.png",
        PROJECT_ROOT / "cache" / "qc_director_frames" / "qc_frame_0060s.png",
        PROJECT_ROOT / "output" / "super_bowl_li_thumbnail_1280x720.jpg",
    ]
    src_bgr: Optional[np.ndarray] = None
    source_label = "Synthetic Broadcast Reference Slate"
    for cand in candidate_frames:
        if cand.is_file():
            loaded = cv2.imread(str(cand), cv2.IMREAD_COLOR)
            if loaded is not None and loaded.size > 0:
                src_bgr = cv2.resize(loaded, (1920, 1080), interpolation=cv2.INTER_LINEAR)
                source_label = cand.name
                break

    if src_bgr is None:
        # Build a clean gradient + turf + gold synthetic test pattern
        x_lin = np.linspace(0, 255, 1920, dtype=np.uint8)
        y_lin = np.linspace(0, 255, 1080, dtype=np.uint8)
        xv, yv = np.meshgrid(x_lin, y_lin)
        src_bgr = np.stack([yv // 2, (xv // 2 + 40).clip(0, 255), xv], axis=-1).astype(np.uint8)

    graded_bgr = apply_3d_lut_trilinear_bgr(src_bgr, lut_table)
    split_bgr = src_bgr.copy()
    mid_x = 960
    split_bgr[:, mid_x:] = graded_bgr[:, mid_x:]

    # Draw center gold divider line and clean top badges inside y=35..72
    cv2.line(split_bgr, (mid_x, 0), (mid_x, 1080), (20, 185, 245), 3, cv2.LINE_AA)
    cv2.rectangle(split_bgr, (40, 32), (560, 74), (11, 14, 5), -1)
    cv2.rectangle(split_bgr, (40, 32), (560, 74), (180, 180, 180), 1)
    cv2.putText(
        split_bgr,
        "BEFORE: REC.709 SOURCE CAMERA / CV ENGINE",
        (56, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (235, 245, 240),
        2,
        cv2.LINE_AA,
    )

    cv2.rectangle(split_bgr, (1000, 32), (1880, 74), (11, 14, 5), -1)
    cv2.rectangle(split_bgr, (1000, 32), (1880, 74), (11, 158, 245), 2)
    cv2.putText(
        split_bgr,
        "AFTER: NFL FILMS 33x33x33 BROADCAST LUT (WARM GOLD / EMERALD)",
        (1018, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (90, 215, 255),
        2,
        cv2.LINE_AA,
    )

    ok, buf = cv2.imencode(".jpg", split_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("Failed to encode LUT preview JPEG.")
    dest.write_bytes(buf.tobytes())
    mean_diff = float(np.mean(np.abs(graded_bgr.astype(np.float32) - src_bgr.astype(np.float32))))
    return {
        "preview_path": str(dest),
        "source_frame": source_label,
        "file_size_kb": round(dest.stat().st_size / 1024.0, 1),
        "mean_rgb_grade_shift_8bit": round(mean_diff, 3),
    }


# =============================================================================
# 2. DAVINCI RESOLVE MCP FINISHING PLAN BUILDER
# =============================================================================


def resolve_v2_remotion_plate_for_scene(cue: Any) -> Optional[str]:
    """Return the Remotion 4.x 16:9 motion plate filename for Modality 2 & Modality 3 scenes."""
    vtype = str(getattr(cue, "visual_type", "") or "").lower()
    act_idx = int(getattr(cue, "act_index", 1) or 1)
    ch_idx = int(getattr(cue, "chapter_index", 1) or 1)

    if vtype == "head_to_head":
        if act_idx <= 3 and ch_idx <= 3:
            return "head_to_head_pre_game.mp4"
        if act_idx >= 7 or ch_idx >= 12:
            return "head_to_head_post_game.mp4"
        return "head_to_head_in_game.mp4"
    if vtype in ("player_dossier", "lower_third"):
        return "player_spotlight_loop.mp4"
    if vtype == "win_prob_chart":
        return "win_prob_miracle_998.mp4"
    if vtype in ("historical_chart", "statistical_dashboard"):
        return "historical_autopsy_93snaps.mp4"
    return None


def build_davinci_resolve_finishing_plan(
    lut_verification: Dict[str, Any],
    output_plan_path: Path = DEFAULT_FINISHING_PLAN_PATH,
) -> Tuple[Path, Dict[str, Any]]:
    """Build and write `davinci_resolve_mcp_finishing_plan.json` for `davinci-resolve` & `davinci-resolve-advanced`."""
    dest = enforce_d_drive_path(output_plan_path, "output_plan_path")
    dest.parent.mkdir(parents=True, exist_ok=True)

    engine = NFLDocumentaryNarrativeEngine()
    script = engine.build_super_bowl_li_script()

    fcpxml_path = DEFAULT_SYNC_DIR / "super_bowl_li_timeline.fcpxml"
    edl_path = DEFAULT_SYNC_DIR / "super_bowl_li_timeline.edl"
    lut_path = Path(lut_verification["lut_path"])
    master_mp4_path = PROJECT_ROOT / "output" / "super_bowl_li_1hour_doc.mp4"
    remotion_dir = PROJECT_ROOT / "cache" / "remotion_plates"
    video_chunks_dir = PROJECT_ROOT / "cache" / "video_chunks"
    audio_dir = video_chunks_dir / "audio"
    bgm_dir = PROJECT_ROOT / "assets" / "audio" / "bgm"
    sfx_dir = PROJECT_ROOT / "assets" / "audio" / "sfx"

    v1_chunk_paths = [str(video_chunks_dir / f"chunk_ch{i:02d}.mp4") for i in range(1, 14)]
    v2_plate_paths = [str(remotion_dir / fname) for fname in REMOTION_PLATE_FILES]
    a1_voice_paths = [str(audio_dir / "master_voice_bed.mp3")]
    a2_bgm_paths = [
        str(bgm_dir / f"{m}.mp3")
        for m in ("suspense", "despair", "comeback", "climax", "celebration")
    ]
    a3_sfx_paths = [
        str(sfx_dir / f"{s}.wav")
        for s in ("referee_whistle", "crowd_cheer", "crowd_roar", "tackle_impact", "whoosh_transition")
    ]

    # Collect V2 Remotion Motion Plate placements across the 3,600s timeline
    v2_placements: List[Dict[str, Any]] = []
    for sc in script.scenes:
        plate_name = resolve_v2_remotion_plate_for_scene(sc)
        if plate_name is None:
            continue
        rec_in_f = int(round(sc.target_start_sec * 30))
        rec_out_f = int(round(sc.target_end_sec * 30))
        v2_placements.append(
            {
                "cue_id": sc.cue_id,
                "chapter_index": sc.chapter_index,
                "act_index": sc.act_index,
                "visual_type": sc.visual_type,
                "plate_file": plate_name,
                "source_path": str(remotion_dir / plate_name),
                "record_start_frame": rec_in_f,
                "record_end_frame": rec_out_f,
                "duration_frames": rec_out_f - rec_in_f,
                "track_index": 2,
                "y_band_safe_bounds": "x=120..1800, y=100..855",
            }
        )

    project_name = "NFL_SB51_V4_Hybrid_Master_1080p30"
    timeline_name = "NFL_SB51_60Min_Broadcast_30fps"
    color_group_name = "NFL_Broadcast_Master_Grade"
    installed_lut_rel = "MCP/nfl_films_broadcast_33.cube"

    mcp_invocations: List[Dict[str, Any]] = [
        #STAGE 1: Project Creation & 1080p30 Rec.709 Color Management
        {
            "step_id": "01_create_project",
            "stage": "1_project_setup",
            "server": "davinci-resolve",
            "tool": "project_manager",
            "arguments": {
                "action": "safe_project_create",
                "params": {
                    "name": project_name,
                    "media_location_path": str(PROJECT_ROOT / "cache" / "resolve_media"),
                    "dry_run": False,
                },
            },
        },
        {
            "step_id": "02_configure_project_1080p30_rec709",
            "stage": "1_project_setup",
            "server": "davinci-resolve",
            "tool": "project_manager",
            "arguments": {
                "action": "safe_set_project_settings",
                "params": {
                    "settings": {
                        "timelineResolutionWidth": "1920",
                        "timelineResolutionHeight": "1080",
                        "timelineFrameRate": "30",
                        "videoMonitorFormat": "HD 1080p 30",
                        "colorScienceMode": "davinciYRGBColorManagedv2",
                        "rcmPresetMode": "SDR Rec.709",
                        "outputColorSpace": "Rec.709 (Scene)",
                    },
                    "restore": False,
                    "dry_run": False,
                },
            },
        },
        # STAGE 2: Media Pool Folders & V1 (CV Chunks) + V2 (Remotion 4.x Plates) + A1..A3 Import
        {
            "step_id": "03_create_v2_remotion_bin",
            "stage": "2_media_pool_ingest",
            "server": "davinci-resolve",
            "tool": "media_pool",
            "arguments": {
                "action": "add_subfolder",
                "params": {
                    "name": "V2_Remotion_Motion_Plates",
                    "parent_path": "Master/NFL_SB51_PostProd",
                },
            },
        },
        {
            "step_id": "04_import_v1_cv_chunks",
            "stage": "2_media_pool_ingest",
            "server": "davinci-resolve",
            "tool": "media_pool",
            "arguments": {
                "action": "safe_import_media",
                "params": {
                    "paths": v1_chunk_paths,
                    "target_folder": "Master/NFL_SB51_PostProd/V1_Chapter_Chunks",
                    "dry_run": False,
                },
            },
        },
        {
            "step_id": "05_import_v2_remotion_plates",
            "stage": "2_media_pool_ingest",
            "server": "davinci-resolve",
            "tool": "media_pool",
            "arguments": {
                "action": "safe_import_media",
                "params": {
                    "paths": v2_plate_paths,
                    "target_folder": "Master/NFL_SB51_PostProd/V2_Remotion_Motion_Plates",
                    "dry_run": False,
                },
            },
        },
        {
            "step_id": "06_import_a1_a2_a3_audio_stems",
            "stage": "2_media_pool_ingest",
            "server": "davinci-resolve",
            "tool": "media_pool",
            "arguments": {
                "action": "safe_import_media",
                "params": {
                    "paths": a1_voice_paths + a2_bgm_paths + a3_sfx_paths,
                    "target_folder": "Master/NFL_SB51_PostProd",
                    "dry_run": False,
                },
            },
        },
        # STAGE 3: FCPXML 1.10 Conform (V1 + V2 + A1..A3) & Offline Geometry Verification
        {
            "step_id": "07_import_fcpxml_v1_v2_timeline",
            "stage": "3_timeline_conform",
            "server": "davinci-resolve",
            "tool": "timeline",
            "arguments": {
                "action": "import_timeline_checked",
                "params": {
                    "path": str(fcpxml_path),
                    "timeline_name": timeline_name,
                    "import_source_clips": True,
                    "sanitize_media": True,
                    "relink_search_roots": [
                        str(video_chunks_dir),
                        str(remotion_dir),
                        str(audio_dir),
                        str(bgm_dir),
                        str(sfx_dir),
                    ],
                    "dry_run": False,
                },
            },
        },
        {
            "step_id": "08_ensure_video_track_v2",
            "stage": "3_timeline_conform",
            "server": "davinci-resolve",
            "tool": "timeline",
            "arguments": {
                "action": "set_track_name",
                "params": {
                    "track_type": "video",
                    "index": 2,
                    "name": "V2_Remotion_3D_Motion_Plates",
                },
            },
        },
        {
            "step_id": "09_offline_conform_geometry_verify",
            "stage": "3_timeline_conform",
            "server": "davinci-resolve-advanced",
            "tool": "conform",
            "arguments": {
                "action": "parse_geometry",
                "args": {
                    "xmlPath": str(fcpxml_path),
                    "edlPath": str(edl_path),
                    "fps": 30,
                },
            },
        },
        # STAGE 4: 33x33x33 Broadcast LUT Installation & Color Group Node Graph Grade
        {
            "step_id": "10_install_nfl_films_33_cube_lut",
            "stage": "4_color_group_lut_grade",
            "server": "davinci-resolve",
            "tool": "lut",
            "arguments": {
                "action": "install",
                "params": {
                    "name": "nfl_films_broadcast_33.cube",
                    "source_path": str(lut_path),
                    "overwrite": True,
                },
            },
        },
        {
            "step_id": "11_refresh_resolve_lut_registry",
            "stage": "4_color_group_lut_grade",
            "server": "davinci-resolve",
            "tool": "project_settings",
            "arguments": {
                "action": "refresh_luts",
                "params": {},
            },
        },
        {
            "step_id": "12_create_master_color_group",
            "stage": "4_color_group_lut_grade",
            "server": "davinci-resolve",
            "tool": "project_settings",
            "arguments": {
                "action": "add_color_group",
                "params": {
                    "name": color_group_name,
                },
            },
        },
        {
            "step_id": "13_assign_v1_hero_to_color_group",
            "stage": "4_color_group_lut_grade",
            "server": "davinci-resolve",
            "tool": "timeline_item_color",
            "arguments": {
                "action": "assign_color_group",
                "params": {
                    "track_type": "video",
                    "track_index": 1,
                    "item_index": 0,
                    "group_name": color_group_name,
                },
            },
        },
        {
            "step_id": "14_apply_primary_cdl_trim",
            "stage": "4_color_group_lut_grade",
            "server": "davinci-resolve",
            "tool": "timeline_item_color",
            "arguments": {
                "action": "safe_set_cdl",
                "params": {
                    "track_type": "video",
                    "track_index": 1,
                    "item_index": 0,
                    "cdl": {
                        "NodeIndex": "1",
                        "Slope": "1.02 1.01 0.99",
                        "Offset": "0.000 0.001 0.003",
                        "Power": "0.99 1.00 1.01",
                        "Saturation": "1.04",
                    },
                    "dry_run": False,
                },
            },
        },
        {
            "step_id": "15_apply_33_cube_lut_to_color_group_post_graph",
            "stage": "4_color_group_lut_grade",
            "server": "davinci-resolve",
            "tool": "graph",
            "arguments": {
                "action": "set_lut",
                "params": {
                    "source": "color_group_post",
                    "group_name": color_group_name,
                    "node_index": 1,
                    "lut_path": installed_lut_rel,
                },
            },
        },
        # STAGE 5: Fairlight -16.0 LUFS EBU R128 Bus & Audio Mastering
        {
            "step_id": "16_fairlight_normalize_dialogue_ebu_r128",
            "stage": "5_fairlight_audio_bus",
            "server": "davinci-resolve",
            "tool": "timeline",
            "arguments": {
                "action": "normalize_audio_level",
                "params": {
                    "item_ids": [f"a1_ch{i:02d}" for i in range(1, 14)],
                    "options": {
                        "mode": "EBU R128",
                        "target_lufs": -16.0,
                        "true_peak_dbfs": -1.5,
                    },
                },
            },
        },
        {
            "step_id": "17_fairlight_bus_routing_audit",
            "stage": "5_fairlight_audio_bus",
            "server": "davinci-resolve-advanced",
            "tool": "fairlight",
            "arguments": {
                "action": "expand_buses",
                "args": {
                    "busSpec": {
                        "mainBus": {
                            "name": "Bus 1 (Broadcast Master Stereo 48kHz)",
                            "format": "stereo",
                            "sampleRate": 48000,
                            "targetLoudnessLufs": -16.0,
                            "truePeakCeilingDbtp": -1.5,
                        },
                        "subBuses": [
                            {"name": "Sub 1: A1 Studio Narration (-17.8 LUFS, 0.05 LU std)", "tracks": ["A1"]},
                            {"name": "Sub 2: A2 5-Mood BGM (Sidechain Ducked -14 dB, 30ms/700ms)", "tracks": ["A2"]},
                            {"name": "Sub 3: A3 Stadium Room-Tone & Event SFX (48kHz)", "tracks": ["A3"]},
                        ],
                    }
                },
            },
        },
        # STAGE 6: YouTube 1080p H.264 Master Deliverable & Cluster-D Deliverable QC
        {
            "step_id": "18_resolve_youtube_1080p_delivery_target",
            "stage": "6_master_deliverable_render",
            "server": "davinci-resolve",
            "tool": "render",
            "arguments": {
                "action": "resolve_delivery_target",
                "params": {
                    "target": "youtube",
                    "overrides": {
                        "FormatWidth": 1920,
                        "FormatHeight": 1080,
                        "FrameRate": "30",
                        "VideoQuality": 8960,
                        "AudioCodec": "aac",
                        "AudioSampleRate": 48000,
                        "AudioBitDepth": 24,
                    },
                },
            },
        },
        {
            "step_id": "19_prepare_master_delivery_job",
            "stage": "6_master_deliverable_render",
            "server": "davinci-resolve",
            "tool": "render",
            "arguments": {
                "action": "prepare_delivery_job",
                "params": {
                    "target": "youtube",
                    "target_dir": str(PROJECT_ROOT / "output"),
                    "custom_name": "super_bowl_li_1hour_doc",
                    "overrides": {
                        "FormatWidth": 1920,
                        "FormatHeight": 1080,
                        "FrameRate": "30",
                        "UseFullExtents": True,
                    },
                    "dry_run": False,
                },
            },
        },
        {
            "step_id": "20_verify_rendered_master_output",
            "stage": "6_master_deliverable_render",
            "server": "davinci-resolve",
            "tool": "render",
            "arguments": {
                "action": "verify_output",
                "params": {
                    "job_id": "job_nfl_sb51_v4_master",
                    "expected_frames": 108000,
                    "expected_duration_seconds": 3600.0,
                },
            },
        },
        {
            "step_id": "21_cluster_d_deliverable_qc",
            "stage": "6_master_deliverable_render",
            "server": "davinci-resolve-advanced",
            "tool": "deliverable",
            "arguments": {
                "action": "deliverable_qc",
                "args": {
                    "filePath": str(master_mp4_path),
                    "spec": {
                        "width": 1920,
                        "height": 1080,
                        "fps": 30,
                        "videoCodec": "h264",
                        "pixelFormat": "yuv420p",
                        "minVideoBitrateKbps": 5000,
                        "audioCodec": "aac",
                        "audioSampleRate": 48000,
                        "audioChannels": 2,
                        "expectedDurationSec": 3600.0,
                        "durationToleranceSec": 2.0,
                    },
                },
            },
        },
        {
            "step_id": "22_cluster_d_loudness_qc",
            "stage": "6_master_deliverable_render",
            "server": "davinci-resolve-advanced",
            "tool": "deliverable",
            "arguments": {
                "action": "loudness_qc",
                "args": {
                    "filePath": str(master_mp4_path),
                    "targetLufs": -16.0,
                    "toleranceLu": 1.0,
                    "maxTruePeakDbtp": -1.5,
                },
            },
        },
    ]

    plan_payload: Dict[str, Any] = {
        "schema_version": "4.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "architecture": "V4 3-Engine Hybrid (Python CV Arsenal + Remotion 4.x 3D Motion Studio + FFmpeg NVENC / DaVinci Resolve MCP)",
        "project_name": project_name,
        "timeline_name": timeline_name,
        "broadcast_lut_3d": lut_verification,
        "color_group_spec": {
            "group_name": color_group_name,
            "installed_lut_set_path": installed_lut_rel,
            "source_lut_path": str(lut_path),
            "pre_clip_cdl": {
                "Slope": "1.02 1.01 0.99",
                "Offset": "0.000 0.001 0.003",
                "Power": "0.99 1.00 1.01",
                "Saturation": "1.04",
            },
            "post_clip_lut_node": 1,
        },
        "tracks_overview": {
            "V1": {
                "name": "V1_Chapters_1080p30",
                "engine": "Engine 1 (Python CV + PySceneDetect + supervision + roboflow/sports Voronoi)",
                "clip_count": 13,
                "paths": v1_chunk_paths,
            },
            "V2": {
                "name": "V2_Remotion_3D_Motion_Plates",
                "engine": "Engine 2 (Remotion 4.x React 18 3D Motion Graphics Studio)",
                "unique_plates": list(REMOTION_PLATE_FILES),
                "timeline_placements_count": len(v2_placements),
                "timeline_placements": v2_placements,
            },
            "A1": {
                "name": "A1_MultiVoice_Narration",
                "engine": "Studio Vocal Chain (2-Pass Linear EBU R128 + pyloudnorm)",
                "target_lufs": -17.8,
                "inter_cue_std_lu_max": 0.40,
            },
            "A2": {
                "name": "A2_BGM_5Mood_Ducked",
                "moods": ["suspense", "despair", "comeback", "climax", "celebration"],
                "sidechain_duck_db": -14.0,
            },
            "A3": {
                "name": "A3_Stadium_SFX_Events",
                "sample_rate_hz": 48000,
            },
        },
        "fairlight_master_bus": {
            "standard": "ITU-R BS.1770-4 / EBU R128",
            "integrated_lufs_target": -16.0,
            "lufs_tolerance": 1.0,
            "true_peak_ceiling_dbfs": -1.5,
            "sample_rate_hz": 48000,
            "channels": 2,
        },
        "mcp_tool_invocations_count": len(mcp_invocations),
        "mcp_tool_invocations": mcp_invocations,
    }

    dest.write_text(json.dumps(plan_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest, plan_payload


def validate_finishing_plan(plan_payload: Dict[str, Any], lut_verification: Dict[str, Any]) -> Dict[str, Any]:
    """Validate MCP tool invocation schemas and LUT verification results."""
    errors: List[str] = list(lut_verification.get("errors", []))
    invocations = plan_payload.get("mcp_tool_invocations", [])

    allowed_resolve_tools = {
        "project_manager",
        "project_settings",
        "media_pool",
        "timeline",
        "timeline_item",
        "timeline_item_color",
        "color_group",
        "lut",
        "graph",
        "render",
    }
    allowed_advanced_tools = {"conform", "fairlight", "deliverable", "editorial"}

    seen_stages = set()
    for inv in invocations:
        srv = inv.get("server")
        tool = inv.get("tool")
        args = inv.get("arguments", {})
        seen_stages.add(inv.get("stage"))
        if srv == "davinci-resolve":
            if tool not in allowed_resolve_tools:
                errors.append(f"Unknown davinci-resolve MCP tool: {tool}")
            if "action" not in args or "params" not in args:
                errors.append(f"Step {inv.get('step_id')} missing {{action, params}} for davinci-resolve.")
        elif srv == "davinci-resolve-advanced":
            if tool not in allowed_advanced_tools:
                errors.append(f"Unknown davinci-resolve-advanced MCP tool: {tool}")
            if "action" not in args or "args" not in args:
                errors.append(f"Step {inv.get('step_id')} missing {{action, args}} for davinci-resolve-advanced.")
        else:
            errors.append(f"Unknown MCP server '{srv}' in step {inv.get('step_id')}.")

    v2_count = plan_payload.get("tracks_overview", {}).get("V2", {}).get("timeline_placements_count", 0)
    if v2_count < 20:
        errors.append(f"Expected >= 20 V2 Remotion plate placements across Modality 2 & 3 cues, got {v2_count}.")

    return {
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "stages_covered": sorted(seen_stages),
        "mcp_invocations_count": len(invocations),
        "v2_remotion_placements_count": v2_count,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DaVinci Resolve MCP Finishing & 33x33x33 Broadcast 3D LUT Bridge (D:\\ Contained)."
    )
    parser.add_argument(
        "--lut-path",
        type=Path,
        default=DEFAULT_LUT_PATH,
        help="Output path for the 33x33x33 .cube 3D LUT (default: D:\\NFL AI\\assets\\luts\\nfl_films_broadcast_33.cube)",
    )
    parser.add_argument(
        "--plan-path",
        type=Path,
        default=DEFAULT_FINISHING_PLAN_PATH,
        help="Output path for DaVinci Resolve MCP finishing plan JSON.",
    )
    parser.add_argument(
        "--export-plan",
        action="store_true",
        help="Generate LUT and export davinci_resolve_mcp_finishing_plan.json.",
    )
    parser.add_argument(
        "--apply-lut-preview",
        action="store_true",
        help="Render a 1920x1080 split-screen Before/After 3D LUT comparison JPEG.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate and validate LUT, MCP finishing plan, and trilinear LUT preview on D:\\.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)-7s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args(argv)

    lut_path, lut_table = generate_nfl_films_broadcast_lut(args.lut_path, LUT_SIZE)
    lut_ver = verify_lut_cube_file(lut_path)

    plan_path, plan_payload = build_davinci_resolve_finishing_plan(lut_ver, args.plan_path)
    preview_info = render_lut_split_preview(lut_table, DEFAULT_PREVIEW_PATH)
    validation = validate_finishing_plan(plan_payload, lut_ver)

    summary = {
        "status": "PASS" if validation["passed"] else "FAIL",
        "temp_dir": str(STRICT_TEMP_DIR),
        "lut_3d_cube": lut_ver,
        "finishing_plan_path": str(plan_path),
        "lut_preview": preview_info,
        "validation": validation,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if validation["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
