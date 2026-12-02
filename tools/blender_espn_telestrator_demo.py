#!/usr/bin/env python3
"""Blender 4.2 + CUDA AI ESPN-Style NFL Telestrator Demo & Reusable Template.

Reproduces ALL 6 broadcast Telestrator effects seen in `Desktop\\7.mkv` on real
Super Bowl LI footage (Matt Ryan -> #11 Julio Jones 27-yard Sideline Toe-Tap Catch,
Wide Broadcast Angle + Clean Sideline Replay Angle) with 100% D:\\ containment
(0 bytes written to C:\\):

  1. Tracked Turf Foot-Halos (ESPN double dark/silver/white rings flat on Z=0,
     100% occluded strictly underneath players' cleats/legs via MaskRCNN holdout)
  2. Red Look-Off QB Vision Cone (3D translucent emission wedge fanning from QB
     helmet toward decoy receivers during a clean freeze-hold)
  3. Green Read QB Vision Cone + Selective B&W Freeze (stadium dims to dark B&W
     in Blender Compositor while QB + target WR + glowing green cone stay color)
  4. 3D Airborne White Tapered Pass Arc (true 3D Blender NURBS/Bevel/Taper curve
     with Fog Glow, growing smoothly behind the real flying football across the pan)
  5. Perspective-Locked Green Landing Zone + Animated Curved White Route Arrow
     (on Z=0 grass plane with white yardline preservation + dark outline arrow)
  6. B&W Freeze-Frame Hero Spotlight (iconic horizontal toe-tap catch frozen in
     dark B&W while ONLY crimson #11 Julio Jones + football pop in full color)

Usage:
  python tools/blender_espn_telestrator_demo.py --prep
  python tools/blender_espn_telestrator_demo.py --test-frames
  python tools/blender_espn_telestrator_demo.py --render-blender
  python tools/blender_espn_telestrator_demo.py --encode
  python tools/blender_espn_telestrator_demo.py --all
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ==============================================================================
# STRICT D:\ CONTAINMENT (0 BYTES ON C:\)
# ==============================================================================
PROJECT_ROOT = Path(r"D:\NFL AI")
CACHE_ROOT = PROJECT_ROOT / "cache" / "espn_telestrator_demo"
OUT_ROOT = PROJECT_ROOT / "output" / "espn_telestrator_demo"
ENV_ROOT = CACHE_ROOT / "_env"
BLENDER_USER_ROOT = ENV_ROOT / "blender_user"
TEMP_DIR = ENV_ROOT / "tmp"
TORCH_DIR = PROJECT_ROOT / "cache" / "torch"
PYCACHE_DIR = ENV_ROOT / "pycache"
OPTIX_CACHE_DIR = ENV_ROOT / "optix_cache"

for _d in (
    CACHE_ROOT,
    OUT_ROOT,
    ENV_ROOT,
    TEMP_DIR,
    PYCACHE_DIR,
    OPTIX_CACHE_DIR,
    BLENDER_USER_ROOT / "config",
    BLENDER_USER_ROOT / "scripts",
    BLENDER_USER_ROOT / "datafiles",
):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)
os.environ["TMPDIR"] = str(TEMP_DIR)
os.environ["TORCH_HOME"] = str(TORCH_DIR)
os.environ["PYTHONPYCACHEPREFIX"] = str(PYCACHE_DIR)
os.environ["BLENDER_USER_RESOURCES"] = str(BLENDER_USER_ROOT)
os.environ["BLENDER_USER_CONFIG"] = str(BLENDER_USER_ROOT / "config")
os.environ["BLENDER_USER_SCRIPTS"] = str(BLENDER_USER_ROOT / "scripts")
os.environ["BLENDER_USER_DATAFILES"] = str(BLENDER_USER_ROOT / "datafiles")
os.environ["CUDA_CACHE_PATH"] = str(OPTIX_CACHE_DIR)
os.environ["OPTIX_CACHE_PATH"] = str(OPTIX_CACHE_DIR)
tempfile.tempdir = str(TEMP_DIR)

BLENDER_CANDIDATES = [
    PROJECT_ROOT / "tools" / "blender" / "blender-4.2.8-windows-x64" / "blender.exe",
    PROJECT_ROOT / "tools" / "bin" / "blender" / "blender.exe",
]

SRC_CH09 = PROJECT_ROOT / "assets" / "footage" / "chapter_09_footage.mp4"
SRC_CH10 = PROJECT_ROOT / "assets" / "footage" / "chapter_10_footage.mp4"

RES_W = 1920
RES_H = 1080
SRC_W = 1280
SRC_H = 720
SCALE_X = RES_W / float(SRC_W)  # 1.5
SCALE_Y = RES_H / float(SRC_H)  # 1.5
FPS = 30

# Calibrated press-box sideline perspective camera (1 Blender unit = 1 yard, Z=0 grass)
CAM_LOC = (0.0, -48.0, 18.0)
CAM_TARGET = (0.0, 0.0, 0.0)
CAM_LENS_MM = 85.0
SENSOR_WIDTH_MM = 36.0

TRACKS_JSON = CACHE_ROOT / "telestrator_tracks.json"
FINAL_MP4 = OUT_ROOT / "blender_espn_telestrator_demo.mp4"
PROOF_GRID_JPG = OUT_ROOT / "espn_6_effects_proof_grid.jpg"
SFX_WAV = CACHE_ROOT / "telestrator_sfx_48k.wav"


def resolve_blender_exe() -> Path:
    for p in BLENDER_CANDIDATES:
        if p.exists():
            return p
    for p in (PROJECT_ROOT / "tools").rglob("blender.exe"):
        return p
    raise FileNotFoundError("Portable Blender 4.2.8 LTS not found under D:\\NFL AI\\tools!")


# ==============================================================================
# PINHOLE CAMERA MATH (EXACT 0.0PX SCREEN <-> 3D TURF REGISTRATION)
# ==============================================================================
def _cam_basis() -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    fx = CAM_TARGET[0] - CAM_LOC[0]
    fy = CAM_TARGET[1] - CAM_LOC[1]
    fz = CAM_TARGET[2] - CAM_LOC[2]
    fn = math.sqrt(fx * fx + fy * fy + fz * fz)
    fx, fy, fz = fx / fn, fy / fn, fz / fn
    rx, ry, rz = fy, -fx, 0.0
    rn = math.sqrt(rx * rx + ry * ry + rz * rz)
    rx, ry, rz = rx / rn, ry / rn, rz / rn
    ux = ry * fz - rz * fy
    uy = rz * fx - rx * fz
    uz = rx * fy - ry * fx
    return (rx, ry, rz), (ux, uy, uz), (fx, fy, fz)


def px_to_world_z(u_px: float, v_px: float, z_plane: float = 0.0) -> Tuple[float, float, float]:
    """Intersect camera ray from 1920x1080 pixel (u_px, v_px) with horizontal plane Z=z_plane."""
    right, up, fwd = _cam_basis()
    f_px = (CAM_LENS_MM / SENSOR_WIDTH_MM) * float(RES_W)
    nx = (float(u_px) - 0.5 * RES_W) / f_px
    ny = (0.5 * RES_H - float(v_px)) / f_px
    dx = fwd[0] + nx * right[0] + ny * up[0]
    dy = fwd[1] + nx * right[1] + ny * up[1]
    dz = fwd[2] + nx * right[2] + ny * up[2]
    if abs(dz) < 1e-6:
        dz = -1e-6
    t = max(1.0, min(280.0, (z_plane - CAM_LOC[2]) / dz))
    return (CAM_LOC[0] + t * dx, CAM_LOC[1] + t * dy, z_plane)


def px_to_world_depth(u_px: float, v_px: float, y_depth: float) -> Tuple[float, float, float]:
    """Intersect camera ray from 1920x1080 pixel (u_px, v_px) with vertical plane Y=y_depth."""
    right, up, fwd = _cam_basis()
    f_px = (CAM_LENS_MM / SENSOR_WIDTH_MM) * float(RES_W)
    nx = (float(u_px) - 0.5 * RES_W) / f_px
    ny = (0.5 * RES_H - float(v_px)) / f_px
    dx = fwd[0] + nx * right[0] + ny * up[0]
    dy = fwd[1] + nx * right[1] + ny * up[1]
    dz = fwd[2] + nx * right[2] + ny * up[2]
    if abs(dy) < 1e-6:
        dy = 1e-6
    t = max(2.0, min(260.0, (y_depth - CAM_LOC[1]) / dy))
    return (CAM_LOC[0] + t * dx, y_depth, CAM_LOC[2] + t * dz)


def smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def interp_knots_2d(t: float, knots: Sequence[Tuple[float, float, float]]) -> Tuple[float, float]:
    if t <= knots[0][0]:
        return knots[0][1], knots[0][2]
    if t >= knots[-1][0]:
        return knots[-1][1], knots[-1][2]
    for i in range(len(knots) - 1):
        t0, x0, y0 = knots[i]
        t1, x1, y1 = knots[i + 1]
        if t0 <= t <= t1:
            u = (t - t0) / max(1e-6, t1 - t0)
            return x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
    return knots[-1][1], knots[-1][2]


# ==============================================================================
# TIMELINE SPECIFICATIONS (2 ANGLES, 540 FRAMES = 18.0s @ 30FPS)
# ==============================================================================
# Angle 1 (Wide Broadcast, chapter_09_footage.mp4, 300 frames = 10.0s):
#   f 1..16    : live src 893..905  (QB + WR foot halos fade in)
#   f 17..70   : FREEZE src 905     (Effect #2: RED Look-Off Vision Cone)
#   f 71..79   : live src 905..908  (smooth bridge)
#   f 80..145  : FREEZE src 908     (Effect #3: GREEN Read Cone + B&W Selective Freeze)
#   f 146..218 : live src 908..984  (dropback & step-up with live tracked QB foot halo)
#   f 219..300 : src 984..1052      (Effect #4: 3D White Tapered Pass Arc following ball!)
#
# Angle 2 (Clean High Replay, chapter_10_footage.mp4, 240 frames = 8.0s):
#   f 1..18    : live src 28..44    (Julio foot halo locks on)
#   f 19..82   : FREEZE src 44      (Effect #5: Green Landing Zone + Curved White Route Arrow)
#   f 83..168  : live src 44..158   (tracked foot halo + incoming 3D White Pass Arc!)
#   f 169..226 : FREEZE src 158     (Effect #6: B&W Freeze-Frame Hero Spotlight on #11!)
#   f 227..240 : live src 158..172  (color restores, toe-tap landing completion)

ANGLE1_TOTAL = 300
ANGLE2_TOTAL = 240


def angle1_src_frame(out_f: int) -> float:
    if out_f <= 16:
        u = (out_f - 1) / 15.0
        return 893.0 + u * (905.0 - 893.0)
    if out_f <= 70:
        return 905.0
    if out_f <= 79:
        u = (out_f - 70) / 9.0
        return 905.0 + u * (908.0 - 905.0)
    if out_f <= 145:
        return 908.0
    if out_f <= 218:
        u = (out_f - 145) / 73.0
        return 908.0 + u * (984.0 - 908.0)
    # Ball flight + catch (src 984 -> 1052 over 82 frames, crisp ~0.83x)
    u = (out_f - 218) / float(ANGLE1_TOTAL - 218)
    return 984.0 + u * (1052.0 - 984.0)


def angle2_src_frame(out_f: int) -> float:
    if out_f <= 18:
        u = (out_f - 1) / 17.0
        return 28.0 + u * (44.0 - 28.0)
    if out_f <= 82:
        return 44.0
    if out_f <= 168:
        u = (out_f - 82) / 86.0
        return 44.0 + u * (158.0 - 44.0)
    if out_f <= 226:
        return 158.0
    u = (out_f - 226) / float(ANGLE2_TOTAL - 226)
    return 158.0 + u * (172.0 - 158.0)


# Verified seed coordinates in 1280x720 source pixels (refined automatically via MaskRCNN with tight gating!)
ANGLE1_QB_SEED = [
    (893.0, 355.0, 392.0),
    (905.0, 327.0, 378.0),
    (908.0, 324.0, 380.0),
    (914.0, 315.0, 387.0),
    (925.0, 302.0, 398.0),
    (932.0, 314.0, 396.0),
    (936.0, 312.0, 392.0),
    (940.0, 314.0, 396.0),
    (944.0, 322.0, 400.0),
    (948.0, 328.0, 405.0),
    (952.0, 330.0, 412.0),
    (956.0, 330.0, 418.0),
    (960.0, 332.0, 422.0),
    (964.0, 338.0, 428.0),
    (968.0, 348.0, 434.0),
    (972.0, 352.0, 438.0),
    (976.0, 356.0, 444.0),
    (980.0, 358.0, 452.0),
    (984.0, 354.0, 464.0),
    (988.0, 352.0, 472.0),
    (992.0, 362.0, 476.0),
    (996.0, 348.0, 478.0),
]

ANGLE1_WR_SEED = [
    (893.0, 910.0, 565.0),
    (905.0, 984.0, 599.0),
    (908.0, 1022.0, 608.0),
    (914.0, 1118.0, 622.0),
    (925.0, 1235.0, 635.0),
]

# Calibrated visible football screen positions (1280x720) starting from Matt Ryan's true release hand at src=988!
ANGLE1_BALL_SRC_KNOTS = [
    (988.0, 358.0, 396.0),   # Matt Ryan true throwing hand release!
    (994.0, 412.0, 325.0),
    (1000.0, 475.0, 268.0),
    (1008.0, 605.0, 245.0),  # Visible ball apex
    (1016.0, 600.0, 268.0),  # Visible ball mid-pan
    (1024.0, 612.0, 322.0),  # Visible ball descending
    (1032.0, 660.0, 388.0),  # Visible ball nearing sideline
    (1040.0, 745.0, 430.0),
    (1044.0, 782.0, 452.0),  # Julio outstretched catch hands!
    (1052.0, 795.0, 468.0),
]

ANGLE2_WR_SEED = [
    (28.0, 485.0, 505.0),
    (44.0, 658.0, 526.0),
    (65.0, 748.0, 485.0),
    (85.0, 740.0, 515.0),
    (105.0, 735.0, 525.0),
    (120.0, 728.0, 560.0),
    (134.0, 720.0, 540.0),
    (142.0, 735.0, 548.0),
    (146.0, 745.0, 565.0),
    (152.0, 755.0, 575.0),
    (158.0, 763.0, 592.0),
    (172.0, 810.0, 590.0),
]

# Angle 2 incoming football trajectory (1280x720): offscreen top-left -> visible ball at f=146 (588, 178) -> catch f=150 (648, 225)
ANGLE2_BALL_SRC_KNOTS = [
    (118.0, 120.0, 55.0),
    (128.0, 305.0, 72.0),
    (138.0, 465.0, 108.0),
    (146.0, 588.0, 168.0),   # Exact visible football right above #11!
    (150.0, 636.0, 205.0),
    (154.0, 668.0, 232.0),   # Right into Julio's red catch gloves!
    (158.0, 682.0, 265.0),
]


# ==============================================================================
# STAGE 1: PREP (SYSTEM PYTHON + CUDA MASKRCNN + HOMOGRAPHY PAN TRACKING)
# ==============================================================================
def _refine_player_matte_turf(bgr, raw_mask_f32):
    """Suppress pure green stadium grass pixels from MaskRCNN edges for razor-clean mattes."""
    import cv2
    import numpy as np

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Green turf: hue 28..72, decent saturation, mid value
    is_turf = (
        (hsv[:, :, 0] >= 28)
        & (hsv[:, :, 0] <= 74)
        & (hsv[:, :, 1] >= 48)
        & (hsv[:, :, 2] >= 35)
        & (hsv[:, :, 2] <= 215)
    )
    m = raw_mask_f32.copy()
    # Only shave green pixels near the outer fringe (probability < 0.85)
    fringe_turf = is_turf & (m < 0.85)
    m[fringe_turf] *= 0.12
    m = cv2.GaussianBlur(m, (3, 3), 0.7)
    return np.clip(m, 0.0, 1.0)


def _compute_pan_homographies(frames_bgr: Dict[int, Any], f_start: int, f_end: int) -> Dict[int, Any]:
    """Compute chained grass/yardline homographies H(f -> f+1) across a camera pan."""
    import cv2
    import numpy as np

    step_H: Dict[int, np.ndarray] = {}
    prev_f = f_start
    prev_gray = cv2.cvtColor(frames_bgr[prev_f], cv2.COLOR_BGR2GRAY)
    for f in range(f_start + 1, f_end + 1):
        cur_gray = cv2.cvtColor(frames_bgr[f], cv2.COLOR_BGR2GRAY)
        # Mask out top-left FOX scorebug (x<210, y<145) & top-right FOX logo
        roi_mask = np.full(prev_gray.shape, 255, dtype=np.uint8)
        roi_mask[0:155, 0:230] = 0
        roi_mask[0:115, 1020:1280] = 0
        roi_mask[660:720, :] = 0

        pts0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=320, qualityLevel=0.015, minDistance=16, mask=roi_mask)
        H_step = np.eye(3, dtype=np.float64)
        if pts0 is not None and len(pts0) >= 12:
            pts1, st, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, cur_gray, pts0, None, winSize=(25, 25), maxLevel=4
            )
            good0 = pts0[st.ravel() == 1]
            good1 = pts1[st.ravel() == 1]
            if len(good0) >= 10:
                # Prefer pure affine/similarity or clamped homography to prevent perspective explosion
                M_aff, inl = cv2.estimateAffinePartial2D(good0, good1, method=cv2.RANSAC, ransacReprojThreshold=3.5)
                if M_aff is not None:
                    H_step = np.vstack([M_aff, [0.0, 0.0, 1.0]])
        step_H[f] = H_step
        prev_gray = cur_gray
    return step_H


def _build_angle_data(
    angle_name: str,
    src_video: Path,
    total_out_frames: int,
    src_frame_fn,
    src_range: Tuple[int, int],
    model,
    device,
    qb_seed: Optional[List[Tuple[float, float, float]]],
    wr_seed: List[Tuple[float, float, float]],
    ball_knots: List[Tuple[float, float, float]],
    ball_flight_range: Tuple[int, int],
    spotlight_specs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    import cv2
    import numpy as np
    import torch

    angle_dir = CACHE_ROOT / angle_name
    plates_dir = angle_dir / "plates"
    fg_dir = angle_dir / "fg_mattes"
    hero_dir = angle_dir / "hero_mattes"
    for d in (plates_dir, fg_dir, hero_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    f_min, f_max = src_range
    print(f"[Prep:{angle_name}] Decoding {src_video.name} frames {f_min}..{f_max}...")
    cap = cv2.VideoCapture(str(src_video))
    raw_frames: Dict[int, np.ndarray] = {}
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_min)
    for fidx in range(f_min, f_max + 1):
        ok, bgr = cap.read()
        if not ok:
            break
        raw_frames[fidx] = bgr
    cap.release()

    # Determine unique integer source frames referenced by output timeline
    out_src_map = [src_frame_fn(o) for o in range(1, total_out_frames + 1)]
    needed_ints = sorted(set(int(round(sf)) for sf in out_src_map))
    # Also ensure full ball_flight_range is in raw_frames for homography
    print(f"[Prep:{angle_name}] Running CUDA MaskRCNN_V2 on {len(needed_ints)} unique frames...")

    fg_cache: Dict[int, np.ndarray] = {}
    inst_cache: Dict[int, List[Dict[str, Any]]] = {}

    batch_size = 4
    for i in range(0, len(needed_ints), batch_size):
        batch_f = needed_ints[i : i + batch_size]
        tensors = []
        for fidx in batch_f:
            bgr = raw_frames[fidx]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            tensors.append(torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0)
        with torch.no_grad():
            preds = model(tensors)
        for fidx, pred in zip(batch_f, preds):
            bgr = raw_frames[fidx]
            h, w = bgr.shape[:2]
            fg_union = np.zeros((h, w), dtype=np.float32)
            scores = pred["scores"].cpu().numpy()
            labels = pred["labels"].cpu().numpy()
            boxes = pred["boxes"].cpu().numpy()
            masks = pred["masks"].cpu().numpy()
            insts = []
            for sc, lb, bx, mk in zip(scores, labels, boxes, masks):
                if lb == 1 and sc >= 0.35:
                    m = mk[0]
                    fg_union = np.maximum(fg_union, m)
                    x1, y1, x2, y2 = [float(v) for v in bx]
                    insts.append(
                        {
                            "score": float(sc),
                            "box": (x1, y1, x2, y2),
                            "foot": (0.5 * (x1 + x2), y2),
                            "head": (0.5 * (x1 + x2), y1 + 0.14 * (y2 - y1)),
                            "center": (0.5 * (x1 + x2), 0.5 * (y1 + y2)),
                            "mask": m.astype(np.float16),
                        }
                    )
            fg_refined = _refine_player_matte_turf(bgr, fg_union)
            fg_cache[fidx] = (fg_refined * 255.0).astype(np.uint8)
            inst_cache[fidx] = insts
        del tensors, preds
    torch.cuda.empty_cache()

    def _match_track(seed_knots: List[Tuple[float, float, float]], max_dist: float = 85.0):
        pts: Dict[int, Tuple[float, float, float, float]] = {}
        f_lo, f_hi = seed_knots[0][0], seed_knots[-1][0]
        for fidx in needed_ints:
            if fidx < f_lo - 1 or fidx > f_hi + 1:
                continue
            sx, sy = interp_knots_2d(float(fidx), seed_knots)
            best = None
            best_d = max_dist
            for inst in inst_cache[fidx]:
                fx, fy = inst["foot"]
                d = math.hypot(fx - sx, fy - sy)
                if d < best_d:
                    best_d = d
                    best = inst
            if best is not None:
                fx, fy = best["foot"]
                hx, hy = best["head"]
                # Gentle blend toward seed if near frame edge
                pts[fidx] = (fx, fy, hx, hy)
            else:
                pts[fidx] = (sx, sy, sx, sy - 72.0)
        # Smooth with 5-tap Gaussian kernel over sorted keys
        keys = sorted(pts.keys())
        smoothed: Dict[int, Tuple[float, float, float, float]] = {}
        for idx, k in enumerate(keys):
            wsum = 0.0
            acc = [0.0, 0.0, 0.0, 0.0]
            for j in range(max(0, idx - 2), min(len(keys), idx + 3)):
                kj = keys[j]
                if abs(kj - k) > 8:
                    continue
                wt = math.exp(-0.5 * ((j - idx) / 1.15) ** 2)
                p = pts[kj]
                for c in range(4):
                    acc[c] += p[c] * wt
                wsum += wt
            smoothed[k] = tuple(acc[c] / max(wsum, 1e-6) for c in range(4))
        return smoothed

    qb_track = _match_track(qb_seed, max_dist=28.0) if qb_seed else {}
    wr_track = _match_track(wr_seed, max_dist=55.0)

    # Compute camera pan homographies across ball flight so 3D Pass Arc stays field-locked!
    bf0, bf1 = ball_flight_range
    step_H = _compute_pan_homographies(raw_frames, bf0, bf1)

    # Build per-frame ball arc polyline in 1920x1080 screen pixels:
    # At source frame `f` in [bf0..bf1], warp every prior ball point `k in bf0..f`
    # forward into frame `f` via cumulative homography H(k -> f), then smooth into 16 NURBS knots!
    ball_history_by_src: Dict[int, List[Tuple[float, float]]] = {}
    # Precompute cumulative transform from bf0 to every f
    cum_H: Dict[int, np.ndarray] = {bf0: np.eye(3, dtype=np.float64)}
    for f in range(bf0 + 1, bf1 + 1):
        cum_H[f] = step_H[f] @ cum_H[f - 1]

    # Map every flight frame's ball coordinate back into canonical frame `bf0` space!
    canon_pts = []
    for f in range(bf0, bf1 + 1):
        bx, by = interp_knots_2d(float(f), ball_knots)
        H_inv = np.linalg.inv(cum_H[f])
        v = H_inv @ np.array([bx, by, 1.0])
        canon_pts.append((f, float(v[0] / v[2]), float(v[1] / v[2])))

    # Fit a clean smooth quadratic parabola in canonical frame space so the white ribbon
    # looks like a razor-clean ESPN broadcast Bezier curve (ZERO optical-flow wobble!)
    ts = np.array([(p[0] - bf0) / max(1.0, float(bf1 - bf0)) for p in canon_pts])
    xs = np.array([p[1] for p in canon_pts])
    ys = np.array([p[2] for p in canon_pts])
    poly_x = np.poly1d(np.polyfit(ts, xs, deg=2))
    poly_y = np.poly1d(np.polyfit(ts, ys, deg=2))

    # For every flight source frame f, project 16 points along the canonical parabola into frame f!
    n_arc_pts = 16
    s_grid = np.linspace(0.0, 1.0, n_arc_pts)
    for f in range(bf0, bf1 + 1):
        Hf = cum_H[f]
        pts_1080 = []
        for s in s_grid:
            cx, cy = float(poly_x(s)), float(poly_y(s))
            v = Hf @ np.array([cx, cy, 1.0])
            u_1080 = float(v[0] / v[2]) * SCALE_X
            v_1080 = float(v[1] / v[2]) * SCALE_Y
            pts_1080.append((round(u_1080, 2), round(v_1080, 2)))
        ball_history_by_src[f] = pts_1080

    # Precompute hero spotlight mattes for specified freeze frames
    spotlight_matte_cache: Dict[int, np.ndarray] = {}
    for sp in spotlight_specs:
        sf = int(sp["src_frame"])
        bgr = raw_frames[sf]
        h, w = bgr.shape[:2]
        hero_m = np.zeros((h, w), dtype=np.float32)
        exclude_m = np.zeros((h, w), dtype=np.float32)

        for ex_x, ex_y in sp.get("exclude_pts", []):
            best_ex = None
            best_d = 68.0
            for inst in inst_cache[sf]:
                cx, cy = inst["center"]
                d = math.hypot(cx - ex_x, cy - ex_y)
                if d < best_d:
                    best_d = d
                    best_ex = inst
            if best_ex is not None:
                exclude_m = np.maximum(exclude_m, best_ex["mask"].astype(np.float32))

        for tx, ty in sp["include_pts"]:
            best_in = None
            best_d = 120.0
            for inst in inst_cache[sf]:
                cx, cy = inst["center"]
                d = math.hypot(cx - tx, cy - ty)
                if d < best_d:
                    best_d = d
                    best_in = inst
            if best_in is not None:
                hero_m = np.maximum(hero_m, best_in["mask"].astype(np.float32))

        # Subtract excluded overlapping defender cleanly (critical for #11 vs #25 at ch10 f=158!)
        if exclude_m.max() > 0.1:
            hero_m = np.where((exclude_m > 0.55) & (hero_m < 0.72), 0.0, hero_m)

        hero_m = _refine_player_matte_turf(bgr, hero_m)
        # Optionally add small football ROI circle around catch hands so brown leather football stays 100% colored!
        if "ball_keep_circle" in sp:
            bx, by, br = sp["ball_keep_circle"]
            yy, xx = np.ogrid[:h, :w]
            dist = np.sqrt((xx - bx) ** 2 + (yy - by) ** 2)
            # Only keep non-turf pixels inside the tiny football circle!
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            is_turf = (hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 74) & (hsv[:, :, 1] >= 48)
            ball_patch = np.clip(1.0 - (dist - br * 0.65) / max(1.0, br * 0.35), 0.0, 1.0)
            ball_patch[is_turf] = 0.0
            hero_m = np.maximum(hero_m, ball_patch.astype(np.float32))

        hero_m = np.clip((hero_m - 0.18) / 0.65, 0.0, 1.0)
        hero_m = cv2.GaussianBlur(hero_m, (3, 3), 0.6)
        spotlight_matte_cache[sf] = (hero_m * 255.0).astype(np.uint8)

    # Write 1920x1080 plates, fg_mattes, hero_mattes for every output frame 1..total_out_frames
    print(f"[Prep:{angle_name}] Writing {total_out_frames} crisp 1080p plates & mattes...")
    blank_hero = np.zeros((RES_H, RES_W), dtype=np.uint8)
    per_frame_meta = []
    for out_f in range(1, total_out_frames + 1):
        sf_float = out_src_map[out_f - 1]
        sf_int = int(round(sf_float))
        bgr_1080 = cv2.resize(raw_frames[sf_int], (RES_W, RES_H), interpolation=cv2.INTER_CUBIC)
        fg_1080 = cv2.resize(fg_cache[sf_int], (RES_W, RES_H), interpolation=cv2.INTER_LINEAR)

        # Pick active hero spotlight matte if this source frame has one
        if sf_int in spotlight_matte_cache:
            hero_1080 = cv2.resize(spotlight_matte_cache[sf_int], (RES_W, RES_H), interpolation=cv2.INTER_LINEAR)
        else:
            hero_1080 = blank_hero

        cv2.imwrite(str(plates_dir / f"plate_{out_f:04d}.jpg"), bgr_1080, [cv2.IMWRITE_JPEG_QUALITY, 94])
        cv2.imwrite(str(fg_dir / f"fg_{out_f:04d}.png"), fg_1080)
        cv2.imwrite(str(hero_dir / f"hero_{out_f:04d}.png"), hero_1080)

        rec: Dict[str, Any] = {"out_f": out_f, "src_f": sf_int}
        if sf_int in qb_track:
            fx, fy, hx, hy = qb_track[sf_int]
            rec["qb"] = [round(fx * SCALE_X, 2), round(fy * SCALE_Y, 2), round(hx * SCALE_X, 2), round(hy * SCALE_Y, 2)]
        if sf_int in wr_track:
            fx, fy, hx, hy = wr_track[sf_int]
            rec["wr"] = [round(fx * SCALE_X, 2), round(fy * SCALE_Y, 2), round(hx * SCALE_X, 2), round(hy * SCALE_Y, 2)]
        if bf0 <= sf_int <= bf1:
            rec["arc_pts"] = ball_history_by_src[sf_int]
            # Lock arc arrival cleanly to catch frame without overshooting hands
            catch_span = max(1.0, float((bf1 - 8) - bf0))
            rec["arc_progress"] = round(min(0.96, max(0.0, (sf_float - bf0) / catch_span)), 4)
        per_frame_meta.append(rec)

    return {
        "angle_name": angle_name,
        "total_frames": total_out_frames,
        "plates_dir": str(plates_dir),
        "fg_dir": str(fg_dir),
        "hero_dir": str(hero_dir),
        "frames": per_frame_meta,
    }


def run_prep() -> None:
    import torch
    import torchvision

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Prep] Loading MaskRCNN_ResNet50_FPN_V2 on {device}...")
    model = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights="DEFAULT").to(device).eval()

    angle1 = _build_angle_data(
        angle_name="angle1_wide",
        src_video=SRC_CH09,
        total_out_frames=ANGLE1_TOTAL,
        src_frame_fn=angle1_src_frame,
        src_range=(892, 1054),
        model=model,
        device=device,
        qb_seed=ANGLE1_QB_SEED,
        wr_seed=ANGLE1_WR_SEED,
        ball_knots=ANGLE1_BALL_SRC_KNOTS,
        ball_flight_range=(988, 1052),
        spotlight_specs=[
            {
                "src_frame": 908,
                "include_pts": [(324, 325), (1022, 555)],   # Matt Ryan + Julio Jones!
                "exclude_pts": [],                           # Both cleanly isolated on open turf!
            }
        ],
    )

    angle2 = _build_angle_data(
        angle_name="angle2_replay",
        src_video=SRC_CH10,
        total_out_frames=ANGLE2_TOTAL,
        src_frame_fn=angle2_src_frame,
        src_range=(28, 173),
        model=model,
        device=device,
        qb_seed=None,
        wr_seed=ANGLE2_WR_SEED,
        ball_knots=ANGLE2_BALL_SRC_KNOTS,
        ball_flight_range=(118, 158),
        spotlight_specs=[
            {
                "src_frame": 158,
                "include_pts": [(763, 455)],                 # ONLY #11 Julio Jones!
                "exclude_pts": [(622, 360)],                 # Exclude #25 Eric Rowe!
                "ball_keep_circle": (685, 372, 34),          # Keep brown football in color!
            }
        ],
    )

    payload = {
        "fps": FPS,
        "res_w": RES_W,
        "res_h": RES_H,
        "cam_loc": list(CAM_LOC),
        "cam_target": list(CAM_TARGET),
        "cam_lens_mm": CAM_LENS_MM,
        "angle1_wide": angle1,
        "angle2_replay": angle2,
    }
    TRACKS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[Prep] Completed in {time.time() - t0:.1f}s -> {TRACKS_JSON}")


# ==============================================================================
# STAGE 2: BLENDER 4.2 LTS (`bpy`) SCENE BUILDER + COMPOSITOR + OPTIX RENDER
# ==============================================================================
def _bpy_configure_cycles_optix(scene, samples: int = 16) -> None:
    import bpy

    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences
    cprefs = prefs.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA", "NONE"):
        try:
            cprefs.compute_device_type = backend
            cprefs.get_devices()
            gpu_found = False
            for dev in cprefs.devices:
                if dev.type in ("OPTIX", "CUDA"):
                    dev.use = True
                    gpu_found = True
                else:
                    dev.use = False
            if gpu_found:
                print(f"[Blender] Locked Cycles GPU backend: {backend}")
                break
        except Exception:
            continue
    try:
        bpy.ops.wm.save_userpref()
    except Exception:
        pass

    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    # Emission + transparent AR meshes have 0 GI noise -> disabling AI denoiser keeps razor-sharp thin rings & 2.5x speed!
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 2
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 6

    scene.render.resolution_x = RES_W
    scene.render.resolution_y = RES_H
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.film_transparent = True
    scene.render.use_persistent_data = True
    try:
        scene.render.compositor_device = "GPU"
    except Exception:
        pass
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 15

    # CRITICAL: Keep Standard Rec.709 view transform so broadcast footage colors stay 100% faithful!
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def _bpy_clear_and_setup_collections():
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("TelestratorWorld")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs[1].default_value = 0.0

    # Create 3 clean collections: Camera, TurfAR (underneath players), AirAR (above field)
    col_cam = bpy.data.collections.new("Camera_Col")
    col_turf = bpy.data.collections.new("TurfAR_Col")
    col_air = bpy.data.collections.new("AirAR_Col")
    scene.collection.children.link(col_cam)
    scene.collection.children.link(col_turf)
    scene.collection.children.link(col_air)

    # Calibrated perspective broadcast camera
    cam_data = bpy.data.cameras.new("BroadcastCam")
    cam_data.lens = CAM_LENS_MM
    cam_data.sensor_width = SENSOR_WIDTH_MM
    cam_data.clip_start = 0.1
    cam_data.clip_end = 500.0
    cam_obj = bpy.data.objects.new("BroadcastCam", cam_data)
    col_cam.objects.link(cam_obj)
    cam_obj.location = CAM_LOC
    direction = Vector(CAM_TARGET) - Vector(CAM_LOC)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    # Configure 2 ViewLayers: TurfAR & AirAR
    vl_turf = scene.view_layers[0]
    vl_turf.name = "TurfAR"
    vl_turf.layer_collection.children["AirAR_Col"].exclude = True

    vl_air = scene.view_layers.new("AirAR")
    vl_air.layer_collection.children["TurfAR_Col"].exclude = True

    return scene, col_turf, col_air, cam_obj


def _bpy_make_emission_alpha_mat(name: str, rgba: Tuple[float, float, float, float], strength: float = 1.0):
    """Create a shadeless Emission + Transparent BSDF material with animatable Opacity Value node."""
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
    emit.inputs["Strength"].default_value = strength

    op_val = nt.nodes.new("ShaderNodeValue")
    op_val.name = "Opacity"
    op_val.outputs[0].default_value = rgba[3]

    nt.links.new(op_val.outputs[0], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat, op_val


def _bpy_make_espn_foot_ring(name: str, collection, radius: float = 1.65):
    """Build ESPN-style concentric double turf foot-halo (dark disc + dark/silver/white rings on Z=0)."""
    import bpy

    parent = bpy.data.objects.new(name, None)
    collection.objects.link(parent)

    mat_disc, op_disc = _bpy_make_emission_alpha_mat(f"{name}_DiscMat", (0.04, 0.05, 0.09, 0.52), strength=0.6)
    mat_outer, op_outer = _bpy_make_emission_alpha_mat(f"{name}_OuterMat", (0.85, 0.90, 1.00, 0.95), strength=1.25)
    mat_rim, op_rim = _bpy_make_emission_alpha_mat(f"{name}_RimMat", (0.04, 0.05, 0.12, 0.92), strength=0.4)
    mat_inner, op_inner = _bpy_make_emission_alpha_mat(f"{name}_InnerMat", (0.58, 0.66, 0.96, 0.78), strength=1.0)

    def _add_annulus(subname, r_in, r_out, z_off, mat, segs=64):
        mesh = bpy.data.meshes.new(subname)
        verts = []
        faces = []
        if r_in <= 1e-4:
            verts.append((0.0, 0.0, z_off))
            for i in range(segs):
                a = 2.0 * math.pi * i / segs
                verts.append((r_out * math.cos(a), r_out * math.sin(a), z_off))
            for i in range(segs):
                faces.append((0, 1 + i, 1 + ((i + 1) % segs)))
        else:
            for i in range(segs):
                a = 2.0 * math.pi * i / segs
                verts.append((r_in * math.cos(a), r_in * math.sin(a), z_off))
                verts.append((r_out * math.cos(a), r_out * math.sin(a), z_off))
            for i in range(segs):
                n = (i + 1) % segs
                faces.append((2 * i, 2 * i + 1, 2 * n + 1, 2 * n))
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        obj = bpy.data.objects.new(subname, mesh)
        obj.data.materials.append(mat)
        obj.parent = parent
        collection.objects.link(obj)

    _add_annulus(f"{name}_Disc", 0.0, radius * 0.88, 0.004, mat_disc)
    _add_annulus(f"{name}_DarkRim", radius * 0.85, radius * 1.04, 0.008, mat_rim)
    _add_annulus(f"{name}_OuterRing", radius * 0.90, radius * 0.99, 0.012, mat_outer)
    _add_annulus(f"{name}_InnerRing", radius * 0.73, radius * 0.79, 0.010, mat_inner)

    return parent, [
        (op_disc, 0.50),
        (op_rim, 0.90),
        (op_outer, 0.96),
        (op_inner, 0.76),
    ]


def _bpy_make_vision_cone(
    name: str,
    collection,
    apex_3d: Tuple[float, float, float],
    far_left_3d: Tuple[float, float, float],
    far_right_3d: Tuple[float, float, float],
    color_rgb: Tuple[float, float, float],
    max_alpha: float = 0.78,
):
    """Create a 3D translucent gradient-faded QB Vision Cone with smooth radial sweep Reveal."""
    import bpy

    mesh = bpy.data.meshes.new(name)
    # Build subdivided triangle fan with UV.x = distance along cone (0 at QB -> 1 at far edge), UV.y = across cone (-1..+1 -> 0..1)
    n_u = 16
    n_v = 12
    verts = []
    faces = []
    uvs = []
    for iu in range(n_u + 1):
        u = iu / float(n_u)
        for iv in range(n_v + 1):
            v = iv / float(n_v)
            far_x = far_left_3d[0] + (far_right_3d[0] - far_left_3d[0]) * v
            far_y = far_left_3d[1] + (far_right_3d[1] - far_left_3d[1]) * v
            far_z = far_left_3d[2] + (far_right_3d[2] - far_left_3d[2]) * v
            px = apex_3d[0] + (far_x - apex_3d[0]) * u
            py = apex_3d[1] + (far_y - apex_3d[1]) * u
            pz = apex_3d[2] + (far_z - apex_3d[2]) * u
            verts.append((px, py, pz))
            uvs.append((u, v))

    for iu in range(n_u):
        for iv in range(n_v):
            a = iu * (n_v + 1) + iv
            b = a + 1
            c = (iu + 1) * (n_v + 1) + iv + 1
            d = (iu + 1) * (n_v + 1) + iv
            faces.append((a, b, c, d))

    mesh.from_pydata(verts, [], faces)
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            uv_layer.data[li].uv = uvs[vi]
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)

    # Procedural shader: gradient fade along UV.x, clipped smoothly at animatable `Reveal` (0..1), soft side edge
    mat = bpy.data.materials.new(f"{name}_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (color_rgb[0], color_rgb[1], color_rgb[2], 1.0)
    emit.inputs["Strength"].default_value = 1.45

    uv_node = nt.nodes.new("ShaderNodeUVMap")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv_node.outputs["UV"], sep.inputs["Vector"])

    # Longitudinal fade: strong near QB -> smooth gradient toward far edge
    ramp_len = nt.nodes.new("ShaderNodeValToRGB")
    ramp_len.color_ramp.elements[0].position = 0.0
    ramp_len.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
    e_mid = ramp_len.color_ramp.elements.new(0.65)
    e_mid.color = (0.72, 0.72, 0.72, 1.0)
    ramp_len.color_ramp.elements[-1].position = 1.0
    ramp_len.color_ramp.elements[-1].color = (0.0, 0.0, 0.0, 1.0)
    nt.links.new(sep.outputs["X"], ramp_len.inputs["Fac"])

    # Reveal sweep mask: clamp((Reveal - UV.x) * 14.0, 0, 1)
    reveal_val = nt.nodes.new("ShaderNodeValue")
    reveal_val.name = "Reveal"
    reveal_val.outputs[0].default_value = 0.0

    sub_rev = nt.nodes.new("ShaderNodeMath")
    sub_rev.operation = "SUBTRACT"
    nt.links.new(reveal_val.outputs[0], sub_rev.inputs[0])
    nt.links.new(sep.outputs["X"], sub_rev.inputs[1])

    mul_sharp = nt.nodes.new("ShaderNodeMath")
    mul_sharp.operation = "MULTIPLY"
    mul_sharp.use_clamp = True
    mul_sharp.inputs[1].default_value = 12.0
    nt.links.new(sub_rev.outputs[0], mul_sharp.inputs[0])

    # Soft side borders via UV.y (0..1) -> min(y, 1-y) * 18 clamped
    ramp_side = nt.nodes.new("ShaderNodeValToRGB")
    ramp_side.color_ramp.elements[0].position = 0.0
    ramp_side.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    s1 = ramp_side.color_ramp.elements.new(0.06)
    s1.color = (1.0, 1.0, 1.0, 1.0)
    s2 = ramp_side.color_ramp.elements.new(0.94)
    s2.color = (1.0, 1.0, 1.0, 1.0)
    ramp_side.color_ramp.elements[-1].position = 1.0
    ramp_side.color_ramp.elements[-1].color = (0.0, 0.0, 0.0, 1.0)
    nt.links.new(sep.outputs["Y"], ramp_side.inputs["Fac"])

    op_val = nt.nodes.new("ShaderNodeValue")
    op_val.name = "Opacity"
    op_val.outputs[0].default_value = 0.0

    m1 = nt.nodes.new("ShaderNodeMath")
    m1.operation = "MULTIPLY"
    nt.links.new(ramp_len.outputs["Color"], m1.inputs[0])
    nt.links.new(mul_sharp.outputs[0], m1.inputs[1])

    m2 = nt.nodes.new("ShaderNodeMath")
    m2.operation = "MULTIPLY"
    nt.links.new(m1.outputs[0], m2.inputs[0])
    nt.links.new(ramp_side.outputs["Color"], m2.inputs[1])

    m3 = nt.nodes.new("ShaderNodeMath")
    m3.operation = "MULTIPLY"
    nt.links.new(m2.outputs[0], m3.inputs[0])
    nt.links.new(op_val.outputs[0], m3.inputs[1])

    nt.links.new(m3.outputs[0], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    obj.data.materials.append(mat)
    return obj, reveal_val, op_val, max_alpha


def _bpy_make_green_landing_zone(name: str, collection, center_3d: Tuple[float, float, float], rx: float = 4.6, ry: float = 3.2):
    """Create ESPN emerald-green translucent landing ellipse flat on Z=0.01."""
    import bpy

    mesh = bpy.data.meshes.new(name)
    segs = 72
    verts = [(center_3d[0], center_3d[1], 0.008)]
    uvs = [(0.5, 0.5)]
    faces = []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        verts.append((center_3d[0] + rx * math.cos(a), center_3d[1] + ry * math.sin(a), 0.008))
        uvs.append((0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)))
    for i in range(segs):
        faces.append((0, 1 + i, 1 + ((i + 1) % segs)))
    mesh.from_pydata(verts, [], faces)
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            uv_layer.data[li].uv = uvs[mesh.loops[li].vertex_index]
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)

    mat = bpy.data.materials.new(f"{name}_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (0.02, 0.78, 0.14, 1.0)
    emit.inputs["Strength"].default_value = 1.15

    # Soft radial feather at outer 8% border
    uv_node = nt.nodes.new("ShaderNodeUVMap")
    vec_math = nt.nodes.new("ShaderNodeVectorMath")
    vec_math.operation = "DISTANCE"
    vec_math.inputs[1].default_value = (0.5, 0.5, 0.0)
    nt.links.new(uv_node.outputs["UV"], vec_math.inputs[0])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
    e1 = ramp.color_ramp.elements.new(0.45)
    e1.color = (0.95, 0.95, 0.95, 1.0)
    ramp.color_ramp.elements[-1].position = 0.50
    ramp.color_ramp.elements[-1].color = (0.0, 0.0, 0.0, 1.0)
    nt.links.new(vec_math.outputs["Value"], ramp.inputs["Fac"])

    op_val = nt.nodes.new("ShaderNodeValue")
    op_val.name = "Opacity"
    op_val.outputs[0].default_value = 0.0

    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    nt.links.new(ramp.outputs["Color"], mul.inputs[0])
    nt.links.new(op_val.outputs[0], mul.inputs[1])

    nt.links.new(mul.outputs[0], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    obj.data.materials.append(mat)
    return obj, op_val


def _bpy_make_curved_route_arrow(
    name: str,
    collection,
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    p2: Tuple[float, float, float],
):
    """Build ESPN curved white route arrow on Z=0.02 with crisp dark outline & animated Reveal."""
    import bpy

    # Sample quadratic Bezier curve from p0 -> p1 -> p2
    n_seg = 48
    pts = []
    tangents = []
    for i in range(n_seg + 1):
        t = i / float(n_seg)
        mt = 1.0 - t
        x = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0]
        y = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1]
        tx = 2.0 * mt * (p1[0] - p0[0]) + 2.0 * t * (p2[0] - p1[0])
        ty = 2.0 * mt * (p1[1] - p0[1]) + 2.0 * t * (p2[1] - p1[1])
        tn = max(1e-6, math.hypot(tx, ty))
        pts.append((x, y))
        tangents.append((tx / tn, ty / tn))

    def _build_arrow_mesh(subname, width_scale: float, z_off: float):
        mesh = bpy.data.meshes.new(subname)
        verts = []
        uvs = []
        faces = []
        head_start_t = 0.80
        for i in range(n_seg + 1):
            t = i / float(n_seg)
            x, y = pts[i]
            tx, ty = tangents[i]
            nx, ny = -ty, tx
            if t < head_start_t:
                # Gently expanding ribbon shaft
                half_w = (0.18 + 0.14 * (t / head_start_t)) * width_scale
            else:
                # Sharp triangular ESPN arrowhead
                u_head = (t - head_start_t) / (1.0 - head_start_t)
                half_w = (0.78 * (1.0 - u_head)) * width_scale
            verts.append((x + nx * half_w, y + ny * half_w, z_off))
            verts.append((x - nx * half_w, y - ny * half_w, z_off))
            uvs.append((t, 0.0))
            uvs.append((t, 1.0))
        for i in range(n_seg):
            a = 2 * i
            faces.append((a, a + 1, a + 3, a + 2))
        mesh.from_pydata(verts, [], faces)
        uv_layer = mesh.uv_layers.new(name="UVMap")
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                uv_layer.data[li].uv = uvs[mesh.loops[li].vertex_index]
        mesh.update()
        return mesh

    def _make_reveal_mat(mname, rgb, strength):
        mat = bpy.data.materials.new(mname)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        mix = nt.nodes.new("ShaderNodeMixShader")
        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        emit.inputs["Strength"].default_value = strength

        uv_node = nt.nodes.new("ShaderNodeUVMap")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(uv_node.outputs["UV"], sep.inputs["Vector"])

        rev = nt.nodes.new("ShaderNodeValue")
        rev.name = "Reveal"
        rev.outputs[0].default_value = 0.0
        op = nt.nodes.new("ShaderNodeValue")
        op.name = "Opacity"
        op.outputs[0].default_value = 0.0

        sub = nt.nodes.new("ShaderNodeMath")
        sub.operation = "SUBTRACT"
        nt.links.new(rev.outputs[0], sub.inputs[0])
        nt.links.new(sep.outputs["X"], sub.inputs[1])

        step_m = nt.nodes.new("ShaderNodeMath")
        step_m.operation = "MULTIPLY"
        step_m.use_clamp = True
        step_m.inputs[1].default_value = 35.0
        nt.links.new(sub.outputs[0], step_m.inputs[0])

        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        nt.links.new(step_m.outputs[0], mul.inputs[0])
        nt.links.new(op.outputs[0], mul.inputs[1])

        nt.links.new(mul.outputs[0], mix.inputs["Fac"])
        nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
        nt.links.new(emit.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        return mat, rev, op

    mesh_out = _build_arrow_mesh(f"{name}_Outline", 1.32, 0.018)
    mesh_core = _build_arrow_mesh(f"{name}_Core", 1.00, 0.024)
    mat_out, rev_out, op_out = _make_reveal_mat(f"{name}_OutMat", (0.04, 0.08, 0.06), 0.35)
    mat_core, rev_core, op_core = _make_reveal_mat(f"{name}_CoreMat", (0.98, 0.99, 1.00), 1.35)

    obj_out = bpy.data.objects.new(f"{name}_Outline", mesh_out)
    obj_out.data.materials.append(mat_out)
    collection.objects.link(obj_out)

    obj_core = bpy.data.objects.new(f"{name}_Core", mesh_core)
    obj_core.data.materials.append(mat_core)
    collection.objects.link(obj_core)

    return [rev_out, rev_core], [(op_out, 0.85), (op_core, 0.98)]


def _bpy_make_3d_pass_arc(name: str, collection, n_pts: int = 16, bevel_depth: float = 0.145):
    """Build true 3D Blender NURBS Pass Arc with Taper Object + Emission Glow."""
    import bpy

    # Taper profile curve (thin tail at QB release -> bold ribbon toward football tip -> slight point!)
    taper_data = bpy.data.curves.new(f"{name}_Taper", type="CURVE")
    taper_data.dimensions = "2D"
    tspl = taper_data.splines.new("POLY")
    taper_profile = [(0.0, 0.16), (0.25, 0.48), (0.62, 0.90), (0.86, 0.72), (0.96, 0.36), (1.0, 0.14)]
    tspl.points.add(len(taper_profile) - 1)
    for i, (tx, ty) in enumerate(taper_profile):
        tspl.points[i].co = (tx, ty, 0.0, 1.0)
    taper_obj = bpy.data.objects.new(f"{name}_Taper", taper_data)
    collection.objects.link(taper_obj)
    taper_obj.hide_render = True
    taper_obj.hide_viewport = True

    curve_data = bpy.data.curves.new(name, type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = 28
    curve_data.bevel_depth = bevel_depth
    curve_data.bevel_resolution = 8
    curve_data.taper_object = taper_obj
    curve_data.use_fill_caps = True
    curve_data.bevel_factor_mapping_start = "SPLINE"
    curve_data.bevel_factor_mapping_end = "SPLINE"
    curve_data.bevel_factor_start = 0.0
    curve_data.bevel_factor_end = 0.0

    spl = curve_data.splines.new("NURBS")
    spl.points.add(n_pts - 1)
    spl.order_u = 4
    spl.use_endpoint_u = True
    for i in range(n_pts):
        spl.points[i].co = (0.0, 0.0, -20.0, 1.0)

    obj = bpy.data.objects.new(name, curve_data)
    collection.objects.link(obj)

    mat, op_val = _bpy_make_emission_alpha_mat(f"{name}_Mat", (0.97, 0.985, 1.0, 0.0), strength=1.55)
    obj.data.materials.append(mat)
    return obj, curve_data, spl, op_val


def _bpy_build_compositor(
    scene,
    plates_dir: Path,
    fg_dir: Path,
    hero_dir: Path,
    total_frames: int,
    preserve_white_lines_on_turf_ar: bool = False,
):
    """Build ESPN Broadcast Compositor in Blender 4.2:
    1. Selective B&W Desaturation + Dimming driven by `BWStrength` Value node + `hero_matte`
    2. Subtle crisp white spotlight rim on hero player when B&W is active
    3. TurfAR (Foot rings, Green zone, Route arrow) occluded strictly UNDER `fg_matte`
       (with optional white-yardline preservation so field markings show through green zone!)
    4. AirAR (QB Vision Cones, 3D White Pass Arc) + subtle Fog Glow bloom on top
    """
    import bpy

    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()

    def _load_seq(path: Path, colorspace: str, label: str):
        img = bpy.data.images.load(str(path), check_existing=True)
        img.source = "SEQUENCE"
        img.colorspace_settings.name = colorspace
        node = nt.nodes.new("CompositorNodeImage")
        node.label = label
        node.image = img
        node.frame_duration = total_frames
        node.frame_start = 1
        node.frame_offset = 0
        node.use_auto_refresh = True
        return node

    plate_n = _load_seq(plates_dir / "plate_0001.jpg", "sRGB", "BroadcastPlate")
    fg_n = _load_seq(fg_dir / "fg_0001.png", "Non-Color", "PlayerHoldoutMatte")
    hero_n = _load_seq(hero_dir / "hero_0001.png", "Non-Color", "HeroSpotlightMatte")

    rl_turf = nt.nodes.new("CompositorNodeRLayers")
    rl_turf.layer = "TurfAR"
    rl_air = nt.nodes.new("CompositorNodeRLayers")
    rl_air.layer = "AirAR"

    # Animatable B&W Spotlight strength (0.0 = full color, 1.0 = dark moody ESPN B&W spotlight)
    bw_val = nt.nodes.new("CompositorNodeValue")
    bw_val.name = "BWStrength"
    bw_val.outputs[0].default_value = 0.0

    # Branch B: Darkened B&W Stadium Plate
    desat = nt.nodes.new("CompositorNodeHueSat")
    desat.inputs["Hue"].default_value = 0.5
    desat.inputs["Saturation"].default_value = 0.0
    desat.inputs["Value"].default_value = 0.44
    nt.links.new(plate_n.outputs["Image"], desat.inputs["Image"])

    # Slightly punch hero color & brightness when spotlighted
    hero_boost = nt.nodes.new("CompositorNodeHueSat")
    hero_boost.inputs["Hue"].default_value = 0.5
    hero_boost.inputs["Saturation"].default_value = 1.14
    hero_boost.inputs["Value"].default_value = 1.06
    nt.links.new(plate_n.outputs["Image"], hero_boost.inputs["Image"])

    # Background B&W factor = bw_val * (1 - hero_matte)
    inv_hero = nt.nodes.new("CompositorNodeMath")
    inv_hero.operation = "SUBTRACT"
    inv_hero.inputs[0].default_value = 1.0
    nt.links.new(hero_n.outputs["Image"], inv_hero.inputs[1])

    bg_bw_fac = nt.nodes.new("CompositorNodeMath")
    bg_bw_fac.operation = "MULTIPLY"
    bg_bw_fac.use_clamp = True
    nt.links.new(bw_val.outputs[0], bg_bw_fac.inputs[0])
    nt.links.new(inv_hero.outputs[0], bg_bw_fac.inputs[1])

    # Hero boost factor = bw_val * hero_matte
    hero_pop_fac = nt.nodes.new("CompositorNodeMath")
    hero_pop_fac.operation = "MULTIPLY"
    hero_pop_fac.use_clamp = True
    nt.links.new(bw_val.outputs[0], hero_pop_fac.inputs[0])
    nt.links.new(hero_n.outputs["Image"], hero_pop_fac.inputs[1])

    # Apply hero pop to base plate first
    plate_popped = nt.nodes.new("CompositorNodeMixRGB")
    plate_popped.blend_type = "MIX"
    nt.links.new(hero_pop_fac.outputs[0], plate_popped.inputs["Fac"])
    nt.links.new(plate_n.outputs["Image"], plate_popped.inputs[1])
    nt.links.new(hero_boost.outputs["Image"], plate_popped.inputs[2])

    # Apply B&W darkening everywhere outside hero_matte
    base_graded = nt.nodes.new("CompositorNodeMixRGB")
    base_graded.blend_type = "MIX"
    nt.links.new(bg_bw_fac.outputs[0], base_graded.inputs["Fac"])
    nt.links.new(plate_popped.outputs["Image"], base_graded.inputs[1])
    nt.links.new(desat.outputs["Image"], base_graded.inputs[2])

    # Subtle crisp broadcast rim highlight around hero during B&W freeze!
    dilate = nt.nodes.new("CompositorNodeDilateErode")
    dilate.mode = "DISTANCE"
    dilate.distance = 3
    nt.links.new(hero_n.outputs["Image"], dilate.inputs["Mask"])

    rim_diff = nt.nodes.new("CompositorNodeMath")
    rim_diff.operation = "SUBTRACT"
    rim_diff.use_clamp = True
    nt.links.new(dilate.outputs["Mask"], rim_diff.inputs[0])
    nt.links.new(hero_n.outputs["Image"], rim_diff.inputs[1])

    rim_fac = nt.nodes.new("CompositorNodeMath")
    rim_fac.operation = "MULTIPLY"
    rim_fac.use_clamp = True
    nt.links.new(rim_diff.outputs[0], rim_fac.inputs[0])
    nt.links.new(bw_val.outputs[0], rim_fac.inputs[1])

    rim_strength = nt.nodes.new("CompositorNodeMath")
    rim_strength.operation = "MULTIPLY"
    rim_strength.inputs[1].default_value = 0.45
    nt.links.new(rim_fac.outputs[0], rim_strength.inputs[0])

    # Occlude TurfAR strictly UNDERNEATH full-body player matte using SetAlpha(mode='APPLY')!
    # Because Cycles film_transparent outputs PREMULTIPLIED RGBA, APPLY multiplies BOTH RGB and Alpha
    # by (1 - fg_matte) so players standing on rings/green zones receive 0.00% color spill!
    inv_fg = nt.nodes.new("CompositorNodeMath")
    inv_fg.operation = "SUBTRACT"
    inv_fg.inputs[0].default_value = 1.0
    nt.links.new(fg_n.outputs["Image"], inv_fg.inputs[1])

    # Optional white yardline preservation on TurfAR (so white '30' yardline & hashes shine right through emerald zone!)
    if preserve_white_lines_on_turf_ar:
        rgb2bw = nt.nodes.new("CompositorNodeRGBToBW")
        nt.links.new(plate_n.outputs["Image"], rgb2bw.inputs["Image"])

        white_ramp = nt.nodes.new("CompositorNodeValToRGB")
        white_ramp.color_ramp.elements[0].position = 0.56
        white_ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
        white_ramp.color_ramp.elements[1].position = 0.78
        white_ramp.color_ramp.elements[1].color = (0.42, 0.42, 0.42, 1.0)
        nt.links.new(rgb2bw.outputs["Val"], white_ramp.inputs["Fac"])

        turf_mask_mul = nt.nodes.new("CompositorNodeMath")
        turf_mask_mul.operation = "MULTIPLY"
        turf_mask_mul.use_clamp = True
        nt.links.new(inv_fg.outputs[0], turf_mask_mul.inputs[0])
        nt.links.new(white_ramp.outputs[0], turf_mask_mul.inputs[1])
    else:
        turf_mask_mul = inv_fg

    # Scale premultiplied TurfAR RGBA cleanly by turf_mask_mul (APPLY mode zeroes RGB+Alpha wherever fg_matte=1!)
    turf_set_a = nt.nodes.new("CompositorNodeSetAlpha")
    turf_set_a.mode = "APPLY"
    nt.links.new(rl_turf.outputs["Image"], turf_set_a.inputs["Image"])
    nt.links.new(turf_mask_mul.outputs[0], turf_set_a.inputs["Alpha"])

    over_turf = nt.nodes.new("CompositorNodeAlphaOver")
    over_turf.use_premultiply = False
    nt.links.new(base_graded.outputs["Image"], over_turf.inputs[1])
    nt.links.new(turf_set_a.outputs["Image"], over_turf.inputs[2])

    # Add subtle Fog Glow bloom to AirAR (Vision Cones + 3D Airborne Pass Arc)
    glare = nt.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "HIGH"
    glare.mix = -0.35
    glare.threshold = 0.90
    glare.size = 7
    nt.links.new(rl_air.outputs["Image"], glare.inputs["Image"])

    # Combine AirAR (glowing RGB + original Alpha) over turf composite
    air_over = nt.nodes.new("CompositorNodeAlphaOver")
    air_over.use_premultiply = False
    nt.links.new(over_turf.outputs["Image"], air_over.inputs[1])
    nt.links.new(glare.outputs["Image"], air_over.inputs[2])

    # Add subtle crisp hero spotlight rim glow on top during B&W freeze
    rim_add = nt.nodes.new("CompositorNodeMixRGB")
    rim_add.blend_type = "ADD"
    nt.links.new(rim_strength.outputs[0], rim_add.inputs["Fac"])
    nt.links.new(air_over.outputs["Image"], rim_add.inputs[1])
    rim_add.inputs[2].default_value = (1.0, 0.97, 0.92, 1.0)

    # Re-composite full-color hero player ON TOP of vision cones ONLY when B&W spotlight is active
    # so the spotlighted player stays 100% razor-clean and crisp!
    final_over_hero = nt.nodes.new("CompositorNodeMixRGB")
    final_over_hero.blend_type = "MIX"
    nt.links.new(hero_pop_fac.outputs[0], final_over_hero.inputs["Fac"])
    nt.links.new(rim_add.outputs["Image"], final_over_hero.inputs[1])
    nt.links.new(hero_boost.outputs["Image"], final_over_hero.inputs[2])

    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(final_over_hero.outputs["Image"], comp.inputs["Image"])

    return bw_val


def _kf_val(val_node, frame: int, value: float) -> None:
    val_node.outputs[0].default_value = float(value)
    val_node.outputs[0].keyframe_insert(data_path="default_value", frame=int(frame))


def _bpy_build_and_render_angle1(meta: Dict[str, Any], render_frames: Optional[List[int]], samples: int) -> None:
    import bpy

    scene, col_turf, col_air, _ = _bpy_clear_and_setup_collections()
    _bpy_configure_cycles_optix(scene, samples=samples)
    total = int(meta["total_frames"])
    scene.frame_start = 1
    scene.frame_end = total

    bw_val = _bpy_build_compositor(
        scene,
        Path(meta["plates_dir"]),
        Path(meta["fg_dir"]),
        Path(meta["hero_dir"]),
        total,
        preserve_white_lines_on_turf_ar=False,
    )

    # 1. Tracked Turf Foot-Halos: QB #2 Matt Ryan & WR #11 Julio Jones
    qb_ring, qb_ops = _bpy_make_espn_foot_ring("QB_MattRyan_Ring", col_turf, radius=1.22)
    wr_ring, wr_ops = _bpy_make_espn_foot_ring("WR_JulioJones_Ring", col_turf, radius=1.25)

    frames_data = meta["frames"]
    for rec in frames_data:
        f = int(rec["out_f"])
        if "qb" in rec:
            ux, vy, _, _ = rec["qb"]
            wx, wy, wz = px_to_world_z(ux, vy - 16.0, 0.0)
            qb_ring.location = (wx, wy, 0.0)
            qb_ring.keyframe_insert("location", frame=f)
            fade = 1.0
            if f < 12:
                fade = smoothstep((f - 1) / 11.0)
            elif f > 224:
                fade = max(0.0, 1.0 - (f - 224) / 10.0)
            for op_n, base_a in qb_ops:
                _kf_val(op_n, f, base_a * fade)
        else:
            for op_n, _ in qb_ops:
                _kf_val(op_n, f, 0.0)

        if "wr" in rec and f <= 162:
            ux, vy, _, _ = rec["wr"]
            wx, wy, wz = px_to_world_z(ux, vy - 18.0, 0.0)
            wr_ring.location = (wx, wy, 0.0)
            wr_ring.keyframe_insert("location", frame=f)
            fade = 1.0
            if f < 14:
                fade = smoothstep((f - 1) / 13.0)
            elif f > 148:
                fade = max(0.0, 1.0 - (f - 148) / 12.0)
            for op_n, base_a in wr_ops:
                _kf_val(op_n, f, base_a * fade)
        else:
            for op_n, _ in wr_ops:
                _kf_val(op_n, f, 0.0)

    # 2. Effect #2: RED Look-Off Vision Cone during Freeze 1 (f=17..70, src=905)
    rec_f1 = frames_data[20]  # src 905
    _, _, qbh_u, qbh_v = rec_f1["qb"]
    qb_head_3d = px_to_world_z(qbh_u, qbh_v, z_plane=1.75)
    # Fan up-right toward top decoy WR & Patriots safeties ((982*1.5, 164*1.5) -> (1473, 246))
    red_left_3d = px_to_world_z(1360.0, 125.0, z_plane=1.80)
    red_right_3d = px_to_world_z(1590.0, 355.0, z_plane=1.80)
    _, red_rev, red_op, red_max = _bpy_make_vision_cone(
        "QB_RedLookOffCone", col_air, qb_head_3d, red_left_3d, red_right_3d, (0.88, 0.04, 0.05), max_alpha=0.78
    )
    for f, rv, op in [
        (1, 0.0, 0.0),
        (18, 0.0, 0.0),
        (21, 0.12, red_max),
        (36, 1.0, red_max),
        (58, 1.0, red_max),
        (69, 1.0, 0.0),
        (71, 0.0, 0.0),
    ]:
        _kf_val(red_rev, f, rv)
        _kf_val(red_op, f, op)

    # 3. Effect #3: GREEN Read Vision Cone + B&W Selective Freeze during Freeze 2 (f=80..145, src=908)
    rec_f2 = frames_data[90]  # src 908
    _, _, qbh2_u, qbh2_v = rec_f2["qb"]
    wr2_u, wr2_v, wrh2_u, wrh2_v = rec_f2["wr"]
    qb_head2_3d = px_to_world_z(qbh2_u, qbh2_v, z_plane=1.75)
    # Fan straight down-right from Matt Ryan's helmet onto Julio Jones at bottom-right!
    grn_top_3d = px_to_world_z(wr2_u + 150.0, wrh2_v - 130.0, z_plane=1.65)
    grn_bot_3d = px_to_world_z(wr2_u + 110.0, wr2_v + 95.0, z_plane=0.45)
    _, grn_rev, grn_op, grn_max = _bpy_make_vision_cone(
        "QB_GreenReadCone", col_air, qb_head2_3d, grn_top_3d, grn_bot_3d, (0.04, 0.92, 0.18), max_alpha=0.80
    )
    for f, rv, op in [
        (1, 0.0, 0.0),
        (80, 0.0, 0.0),
        (84, 0.15, grn_max),
        (100, 1.0, grn_max),
        (132, 1.0, grn_max),
        (144, 1.0, 0.0),
        (146, 0.0, 0.0),
    ]:
        _kf_val(grn_rev, f, rv)
        _kf_val(grn_op, f, op)

    # B&W Selective Spotlight animation during Freeze 2 (f=80..145)
    for f, bws in [
        (1, 0.0),
        (79, 0.0),
        (92, 1.0),
        (132, 1.0),
        (145, 0.0),
        (total, 0.0),
    ]:
        _kf_val(bw_val, f, bws)

    # 4. Effect #4: 3D Airborne White Tapered Pass Arc (f=223..300, true release at src=988!)
    _, arc_data, arc_spl, arc_op = _bpy_make_3d_pass_arc("PassArc_3D_Wide", col_air, n_pts=16, bevel_depth=0.095)
    _kf_val(arc_op, 1, 0.0)
    _kf_val(arc_op, 222, 0.0)
    arc_data.bevel_factor_end = 0.0
    arc_data.keyframe_insert("bevel_factor_end", frame=222)

    for rec in frames_data:
        f = int(rec["out_f"])
        if "arc_pts" not in rec or f < 223:
            continue
        pts_1080 = rec["arc_pts"]
        prog = float(rec["arc_progress"])
        # Project each of the 16 screen-space parabola points onto a smooth 3D aerial plane (Y = 0)
        for idx, (u_px, v_px) in enumerate(pts_1080):
            s = idx / float(len(pts_1080) - 1)
            # Subtle 3D depth arch so curve genuinely arcs in 3D space
            y_d = -1.5 + 3.0 * s
            wx, wy, wz = px_to_world_depth(u_px, v_px, y_depth=y_d)
            arc_spl.points[idx].co = (wx, wy, wz, 1.0)
            arc_spl.points[idx].keyframe_insert("co", frame=f)

        arc_data.bevel_factor_end = max(0.02, prog)
        arc_data.keyframe_insert("bevel_factor_end", frame=f)
        # Fade gently right after catch completes
        op = 0.96
        if f <= 227:
            op = 0.96 * smoothstep((f - 222) / 5.0)
        elif f >= 288:
            op = 0.96 * max(0.0, 1.0 - (f - 288) / 12.0)
        _kf_val(arc_op, f, op)

    blend_path = CACHE_ROOT / "angle1_wide_telestrator.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"[Blender] Saved Angle 1 scene -> {blend_path}")

    out_dir = CACHE_ROOT / "angle1_wide" / "rendered"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_to_do = render_frames if render_frames else list(range(1, total + 1))
    # Static peak-hold ranges where background + all AR animations are 100% static (zero pixel change)
    static_holds = [(37, 58, 36), (101, 132, 100)]
    t0 = time.time()
    rendered_cnt = 0
    for i, f in enumerate(frames_to_do):
        dst = out_dir / f"frame_{f:04d}.png"
        reused = False
        if not render_frames:
            for lo, hi, ref_f in static_holds:
                ref_p = out_dir / f"frame_{ref_f:04d}.png"
                if lo <= f <= hi and ref_p.exists():
                    shutil.copy2(ref_p, dst)
                    reused = True
                    break
        if not reused:
            scene.frame_set(f)
            scene.render.filepath = str(dst)
            bpy.ops.render.render(write_still=True)
            rendered_cnt += 1
        if (i + 1) % 30 == 0 or (i + 1) == len(frames_to_do):
            el = time.time() - t0
            print(f"[Blender:Angle1] Progress {i+1}/{len(frames_to_do)} ({rendered_cnt} rendered, {el:.1f}s)")


def _bpy_build_and_render_angle2(meta: Dict[str, Any], render_frames: Optional[List[int]], samples: int) -> None:
    import bpy

    scene, col_turf, col_air, _ = _bpy_clear_and_setup_collections()
    _bpy_configure_cycles_optix(scene, samples=samples)
    total = int(meta["total_frames"])
    scene.frame_start = 1
    scene.frame_end = total

    bw_val = _bpy_build_compositor(
        scene,
        Path(meta["plates_dir"]),
        Path(meta["fg_dir"]),
        Path(meta["hero_dir"]),
        total,
        preserve_white_lines_on_turf_ar=True,  # Keep crisp white '30' yardline visible through green zone!
    )

    frames_data = meta["frames"]

    # 1. Tracked Turf Foot-Halo under #11 Julio Jones (f=1..155, fades cleanly as he leaps airborne!)
    wr_ring, wr_ops = _bpy_make_espn_foot_ring("WR_JulioReplay_Ring", col_turf, radius=1.55)
    for rec in frames_data:
        f = int(rec["out_f"])
        if "wr" in rec and f <= 160:
            ux, vy, _, _ = rec["wr"]
            wx, wy, _ = px_to_world_z(ux, vy - 18.0, 0.0)
            wr_ring.location = (wx, wy, 0.0)
            wr_ring.keyframe_insert("location", frame=f)
            fade = 1.0
            if f < 10:
                fade = smoothstep((f - 1) / 9.0)
            elif f > 146:
                fade = max(0.0, 1.0 - (f - 146) / 14.0)
            for op_n, base_a in wr_ops:
                _kf_val(op_n, f, base_a * fade)
        else:
            for op_n, _ in wr_ops:
                _kf_val(op_n, f, 0.0)

    # 2. Effect #5: Green Target Landing Zone + Curved White Route Arrow during Freeze 1 (f=19..82, src=44)
    rec_f44 = frames_data[24]  # src 44
    wr_u, wr_v, _, _ = rec_f44["wr"]
    # Target landing zone sits on wide-open green grass right across the 35/30-yard space!
    zone_center_3d = px_to_world_z(1425.0, 710.0, 0.0)
    _, zone_op = _bpy_make_green_landing_zone("Green_Target_Zone", col_turf, zone_center_3d, rx=3.85, ry=2.45)
    for f, op in [
        (1, 0.0),
        (20, 0.0),
        (30, 0.74),
        (72, 0.74),
        (82, 0.0),
        (total, 0.0),
    ]:
        _kf_val(zone_op, f, op)

    # Curved White Route Arrow from Julio's foot-ring edge -> gentle outward arc -> center of Green Zone!
    p0 = px_to_world_z(wr_u + 68.0, wr_v - 18.0, 0.0)
    p1 = px_to_world_z(0.5 * (wr_u + 1425.0) + 10.0, 0.5 * (wr_v + 710.0) + 55.0, 0.0)
    p2 = px_to_world_z(1425.0, 710.0, 0.0)
    arr_revs, arr_ops = _bpy_make_curved_route_arrow("Route_White_Arrow", col_turf, p0, p1, p2)
    for f, rv, op_mul in [
        (1, 0.0, 0.0),
        (28, 0.0, 0.0),
        (30, 0.05, 1.0),
        (54, 1.0, 1.0),
        (72, 1.0, 1.0),
        (82, 1.0, 0.0),
        (84, 0.0, 0.0),
    ]:
        for r_n in arr_revs:
            _kf_val(r_n, f, rv)
        for o_n, base_a in arr_ops:
            _kf_val(o_n, f, base_a * op_mul)

    # 3. Incoming 3D Airborne White Tapered Pass Arc into Julio's catch hands (f=138..168, src 118..158)
    _, arc2_data, arc2_spl, arc2_op = _bpy_make_3d_pass_arc("PassArc_3D_Replay", col_air, n_pts=16, bevel_depth=0.125)
    _kf_val(arc2_op, 1, 0.0)
    _kf_val(arc2_op, 137, 0.0)
    arc2_data.bevel_factor_end = 0.0
    arc2_data.keyframe_insert("bevel_factor_end", frame=137)

    for rec in frames_data:
        f = int(rec["out_f"])
        if "arc_pts" not in rec or f < 138 or f > 170:
            continue
        pts_1080 = rec["arc_pts"]
        prog = float(rec["arc_progress"])
        for idx, (u_px, v_px) in enumerate(pts_1080):
            s = idx / float(len(pts_1080) - 1)
            wx, wy, wz = px_to_world_depth(u_px, v_px, y_depth=-1.0 + 2.0 * s)
            arc2_spl.points[idx].co = (wx, wy, wz, 1.0)
            arc2_spl.points[idx].keyframe_insert("co", frame=f)
        arc2_data.bevel_factor_end = max(0.02, prog)
        arc2_data.keyframe_insert("bevel_factor_end", frame=f)
        op = 0.94
        if f <= 141:
            op = 0.94 * smoothstep((f - 137) / 4.0)
        elif f >= 163:
            op = 0.94 * max(0.0, 1.0 - (f - 163) / 7.0)
        _kf_val(arc2_op, f, op)
    _kf_val(arc2_op, 171, 0.0)

    # 4. Effect #6: B&W Freeze-Frame Hero Spotlight on iconic toe-tap catch (f=169..226, src=158)
    for f, bws in [
        (1, 0.0),
        (168, 0.0),
        (180, 1.0),
        (214, 1.0),
        (226, 0.0),
        (total, 0.0),
    ]:
        _kf_val(bw_val, f, bws)

    blend_path = CACHE_ROOT / "angle2_replay_telestrator.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"[Blender] Saved Angle 2 scene -> {blend_path}")

    out_dir = CACHE_ROOT / "angle2_replay" / "rendered"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_to_do = render_frames if render_frames else list(range(1, total + 1))
    static_holds = [(55, 72, 54), (181, 214, 180)]
    t0 = time.time()
    rendered_cnt = 0
    for i, f in enumerate(frames_to_do):
        dst = out_dir / f"frame_{f:04d}.png"
        reused = False
        if not render_frames:
            for lo, hi, ref_f in static_holds:
                ref_p = out_dir / f"frame_{ref_f:04d}.png"
                if lo <= f <= hi and ref_p.exists():
                    shutil.copy2(ref_p, dst)
                    reused = True
                    break
        if not reused:
            scene.frame_set(f)
            scene.render.filepath = str(dst)
            bpy.ops.render.render(write_still=True)
            rendered_cnt += 1
        if (i + 1) % 30 == 0 or (i + 1) == len(frames_to_do):
            el = time.time() - t0
            print(f"[Blender:Angle2] Progress {i+1}/{len(frames_to_do)} ({rendered_cnt} rendered, {el:.1f}s)")


def run_bpy_worker(angle: str, test_only: bool, samples: int, frame_range: Optional[Tuple[int, int]] = None) -> None:
    meta_all = json.loads(TRACKS_JSON.read_text(encoding="utf-8"))
    if angle in ("angle1", "both"):
        if test_only:
            rf1 = [14, 46, 112, 255, 280]
        elif frame_range:
            rf1 = list(range(frame_range[0], frame_range[1] + 1))
        else:
            rf1 = None
        _bpy_build_and_render_angle1(meta_all["angle1_wide"], rf1, samples=samples)
    if angle in ("angle2", "both"):
        if test_only:
            rf2 = [14, 62, 154, 198]
        elif frame_range:
            rf2 = list(range(frame_range[0], frame_range[1] + 1))
        else:
            rf2 = None
        _bpy_build_and_render_angle2(meta_all["angle2_replay"], rf2, samples=samples)


def launch_blender(
    angle: str = "both",
    test_only: bool = False,
    samples: int = 16,
    frame_range: Optional[Tuple[int, int]] = None,
) -> None:
    blender_exe = resolve_blender_exe()
    env = os.environ.copy()
    env["TEMP"] = str(TEMP_DIR)
    env["TMP"] = str(TEMP_DIR)
    env["TMPDIR"] = str(TEMP_DIR)
    env["BLENDER_USER_RESOURCES"] = str(BLENDER_USER_ROOT)
    env["BLENDER_USER_CONFIG"] = str(BLENDER_USER_ROOT / "config")
    env["BLENDER_USER_SCRIPTS"] = str(BLENDER_USER_ROOT / "scripts")
    env["BLENDER_USER_DATAFILES"] = str(BLENDER_USER_ROOT / "datafiles")
    env["CUDA_CACHE_PATH"] = str(OPTIX_CACHE_DIR)
    env["OPTIX_CACHE_PATH"] = str(OPTIX_CACHE_DIR)

    cmd = [
        str(blender_exe),
        "-b",
        "--factory-startup",
        "-P",
        str(Path(__file__).resolve()),
        "--",
        "--bpy-worker",
        "--angle",
        angle,
        "--samples",
        str(samples),
    ]
    if test_only:
        cmd.append("--test-frames")
    if frame_range:
        cmd.extend(["--frame-range", str(frame_range[0]), str(frame_range[1])])
    print(f"[Launch] {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Blender render exited with code {proc.returncode}")


# ==============================================================================
# STAGE 3: SYNTHESIZE BROADCAST TELESTRATOR SFX + NVENC ENCODE + PROOF GRID
# ==============================================================================
def _synthesize_telestrator_sfx(total_sec: float, out_wav: Path) -> None:
    """Synthesize clean ESPN-style broadcast telestrator swooshes & freeze sub-hits at 48kHz stereo."""
    import numpy as np

    sr = 48000
    n = int(round(total_sec * sr))
    rng = np.random.default_rng(42)
    stereo = np.zeros((n, 2), dtype=np.float64)

    # Subtle stadium room air bed (-34 dBFS stereo decorrelated pink-ish hush)
    noise_l = rng.standard_normal(n)
    noise_r = rng.standard_normal(n)
    # 1-pole lowpass for warm stadium hush
    k_lp = 0.045
    bed_l = np.zeros(n)
    bed_r = np.zeros(n)
    al = ar = 0.0
    # Vectorized FFT lowpass filter for instant speed
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    filt = 1.0 / (1.0 + (freqs / 420.0) ** 2)
    bed_l = np.fft.irfft(np.fft.rfft(noise_l) * filt, n=n)
    bed_r = np.fft.irfft(np.fft.rfft(noise_r) * filt, n=n)
    bed_l = bed_l / max(1e-6, np.std(bed_l)) * 0.022
    bed_r = bed_r / max(1e-6, np.std(bed_r)) * 0.022
    stereo[:, 0] += bed_l
    stereo[:, 1] += bed_r

    def add_whoosh(t_sec: float, dur: float, f0: float, f1: float, amp: float, pan: float = 0.0):
        i0 = int(t_sec * sr)
        m = int(dur * sr)
        if i0 >= n or m <= 10:
            return
        m = min(m, n - i0)
        t = np.linspace(0.0, dur, m, endpoint=False)
        env = np.sin(np.pi * (t / dur)) ** 1.4
        # Band-swept filtered noise + subtle tonal harmonic
        wn = rng.standard_normal(m)
        phase = 2.0 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t * t / dur)
        sig = (0.55 * np.sin(phase) + 0.45 * wn * np.sin(0.5 * phase)) * env * amp
        gl = math.sqrt(0.5 * (1.0 - pan))
        gr = math.sqrt(0.5 * (1.0 + pan))
        stereo[i0 : i0 + m, 0] += sig * gl
        stereo[i0 : i0 + m, 1] += sig * gr

    def add_sub_hit(t_sec: float, dur: float, f_start: float, f_end: float, amp: float):
        i0 = int(t_sec * sr)
        m = int(dur * sr)
        if i0 >= n or m <= 10:
            return
        m = min(m, n - i0)
        t = np.linspace(0.0, dur, m, endpoint=False)
        env = (1.0 - np.exp(-t / 0.012)) * np.exp(-t / (dur * 0.36))
        inst_f = f_end + (f_start - f_end) * np.exp(-t / 0.09)
        phase = 2.0 * np.pi * np.cumsum(inst_f) / sr
        sig = np.sin(phase) * env * amp
        stereo[i0 : i0 + m, 0] += sig * 0.96
        stereo[i0 : i0 + m, 1] += sig * 1.00

    # Angle 1 cues (0.0s .. 10.0s)
    add_whoosh(0.65, 0.48, 220.0, 640.0, 0.22, pan=0.25)   # Red look-off cone sweep
    add_sub_hit(2.70, 0.95, 110.0, 44.0, 0.42)             # B&W Freeze 2 drop
    add_whoosh(2.80, 0.52, 260.0, 820.0, 0.25, pan=0.35)   # Green read cone sweep
    add_whoosh(7.35, 0.90, 320.0, 1180.0, 0.24, pan=0.0)   # 3D Pass Arc launch!

    # Angle 2 cues (10.0s .. 18.0s)
    add_sub_hit(10.00, 0.35, 160.0, 62.0, 0.22)            # Angle switch
    add_whoosh(10.75, 0.42, 240.0, 560.0, 0.20, pan=0.25)  # Green landing zone appear
    add_whoosh(11.00, 0.65, 300.0, 920.0, 0.26, pan=0.30)  # Curved white route arrow sweep
    add_whoosh(14.65, 0.65, 380.0, 980.0, 0.22, pan=-0.15) # Incoming 3D pass arc
    add_sub_hit(15.65, 1.35, 120.0, 42.0, 0.52)            # Iconic Toe-Tap B&W Freeze Spotlight!

    # Soft peak limit to -2.0 dBFS
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.78:
        stereo = stereo * (0.78 / peak)
    pcm = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def run_encode() -> None:
    import cv2
    import numpy as np

    r1 = CACHE_ROOT / "angle1_wide" / "rendered"
    r2 = CACHE_ROOT / "angle2_replay" / "rendered"
    seq_dir = CACHE_ROOT / "merged_seq"
    if seq_dir.exists():
        shutil.rmtree(seq_dir)
    seq_dir.mkdir(parents=True, exist_ok=True)

    # Link/copy merged 1..540 frame sequence with crisp broadcast-style labels?
    # Keep footage 100% pure clean without artificial text clutter (just like ESPN 7.mkv!)
    idx = 0
    for f in range(1, ANGLE1_TOTAL + 1):
        src = r1 / f"frame_{f:04d}.png"
        if not src.exists():
            raise FileNotFoundError(f"Missing rendered frame: {src}")
        idx += 1
        shutil.copy2(src, seq_dir / f"seq_{idx:04d}.png")
    for f in range(1, ANGLE2_TOTAL + 1):
        src = r2 / f"frame_{f:04d}.png"
        if not src.exists():
            raise FileNotFoundError(f"Missing rendered frame: {src}")
        idx += 1
        shutil.copy2(src, seq_dir / f"seq_{idx:04d}.png")

    total_sec = idx / float(FPS)
    _synthesize_telestrator_sfx(total_sec, SFX_WAV)

    # Encode 1080p30 master with NVENC (fallback libx264)
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(FPS),
        "-i",
        str(seq_dir / "seq_%04d.png"),
        "-i",
        str(SFX_WAV),
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p5",
        "-rc",
        "vbr",
        "-cq",
        "17",
        "-b:v",
        "10000k",
        "-maxrate",
        "15000k",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        "-shortest",
        str(FINAL_MP4),
    ]
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        cmd_cpu = [c if c != "h264_nvenc" else "libx264" for c in cmd]
        subprocess.run(cmd_cpu, check=True)

    # Build 6-Panel Proof Grid showcasing all 6 ESPN Telestrator effects side by side!
    panels = [
        (r1 / "frame_0014.png", "1. Tracked Turf Foot-Halos (Under Cleats)"),
        (r1 / "frame_0046.png", "2. Red QB Look-Off Vision Cone"),
        (r1 / "frame_0112.png", "3. Green Read Cone + B&W Selective Freeze"),
        (r1 / "frame_0268.png", "4. 3D Airborne White Tapered Pass Arc"),
        (r2 / "frame_0062.png", "5. Green Landing Zone + Curved White Arrow"),
        (r2 / "frame_0198.png", "6. B&W Freeze-Frame Hero Spotlight (#11)"),
    ]
    tiles = []
    for p, title in panels:
        im = cv2.imread(str(p))
        if im is None:
            im = np.zeros((RES_H, RES_W, 3), dtype=np.uint8)
        im = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
        cv2.rectangle(im, (0, 0), (960, 44), (10, 18, 16), -1)
        cv2.putText(im, title, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (110, 245, 190), 2, cv2.LINE_AA)
        tiles.append(im)
    grid = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])])
    cv2.imwrite(str(PROOF_GRID_JPG), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"[Encode] Final Demo MP4  -> {FINAL_MP4}")
    print(f"[Encode] 6-Effect Proof  -> {PROOF_GRID_JPG}")


def run_test_proof_grid() -> None:
    """Assemble quick 6-panel visual QA sheet right after `--test-frames`!"""
    import cv2
    import numpy as np

    r1 = CACHE_ROOT / "angle1_wide" / "rendered"
    r2 = CACHE_ROOT / "angle2_replay" / "rendered"
    panels = [
        (r1 / "frame_0014.png", "1. Foot-Halos (A1 f14)"),
        (r1 / "frame_0046.png", "2. Red Look-Off Cone (A1 f46)"),
        (r1 / "frame_0112.png", "3. Green Cone + B&W (A1 f112)"),
        (r1 / "frame_0255.png", "4. 3D Pass Arc (A1 f255)"),
        (r2 / "frame_0062.png", "5. Green Zone + Arrow (A2 f62)"),
        (r2 / "frame_0198.png", "6. B&W Spotlight #11 (A2 f198)"),
    ]
    tiles = []
    for p, title in panels:
        im = cv2.imread(str(p))
        if im is None:
            im = np.zeros((540, 960, 3), dtype=np.uint8)
        else:
            im = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
        cv2.rectangle(im, (0, 0), (960, 42), (10, 18, 16), -1)
        cv2.putText(im, title, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (110, 245, 190), 2, cv2.LINE_AA)
        tiles.append(im)
    grid = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])])
    out_p = CACHE_ROOT / "test_6_effects_grid.jpg"
    cv2.imwrite(str(out_p), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"[TestGrid] Saved -> {out_p}")


def main() -> None:
    argv = sys.argv[1:]
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    parser = argparse.ArgumentParser(description="Blender 4.2 + CUDA AI ESPN Telestrator Demo")
    parser.add_argument("--prep", action="store_true", help="Run MaskRCNN + Homography prep stage")
    parser.add_argument("--test-frames", action="store_true", help="Render only 6 hero test frames in Blender")
    parser.add_argument("--render-blender", action="store_true", help="Render all 540 frames in Blender OPTIX")
    parser.add_argument("--encode", action="store_true", help="Encode final 1080p MP4 + SFX + proof grid")
    parser.add_argument("--all", action="store_true", help="Run full pipeline end-to-end")
    parser.add_argument("--bpy-worker", action="store_true", help="Internal flag when launched inside Blender")
    parser.add_argument("--angle", choices=["angle1", "angle2", "both"], default="both")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--frame-range", nargs=2, type=int, default=None, metavar=("START", "END"))
    args = parser.parse_args(argv)
    fr = tuple(args.frame_range) if args.frame_range else None

    if args.bpy_worker:
        run_bpy_worker(args.angle, args.test_frames, args.samples, frame_range=fr)
        return

    if args.all or args.prep:
        run_prep()
    if args.test_frames:
        launch_blender(angle=args.angle, test_only=True, samples=args.samples)
        run_test_proof_grid()
    if args.all or args.render_blender:
        launch_blender(angle=args.angle, test_only=False, samples=args.samples, frame_range=fr)
    if args.all or args.encode:
        run_encode()


if __name__ == "__main__":
    main()
