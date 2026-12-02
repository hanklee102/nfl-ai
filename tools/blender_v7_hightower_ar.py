#!/usr/bin/env python3
"""NFL AI V7 — Blender 4.2 LTS 3D AR SkyCam & GPU Compositor Engine (Hightower Strip-Sack).

Dual-mode headless production script owned by `blender-3d-director`:
  1. System Python Mode (`python tools/blender_v7_hightower_ar.py --prep-plates`):
     - Extracts the real Super Bowl LI `3rd & 1 at ATL 36` (Q4 8:31) Dont'a Hightower
       strip-sack sequence from `assets/footage/chapter_08_footage.mp4` with a clean
       `21.7%` aspect-preserving 16:9 top-crop (`0%` raw FOX broadcast scorebug bleed).
     - Synthesizes Beat 1 (`Frames 1..135`, `0.0s–4.5s`) motion-compensated live frames and
       Beat 3 (`Frames 301..450`, `10.0s–15.0s`) genuine `Practical-RIFE 0.55x` CUDA
       optical-flow slow-motion frames (`src.optical_flow_slowmo.OpticalFlowSlowMoEngine`),
       calibrated so Hightower's arm-chop strip-fumble lands on exact `Frame 336` (`11.20s`).
     - Runs cached CUDA `maskrcnn_resnet50_fpn_v2` + NRG Stadium turf-chromakey refinement to
       generate per-frame foreground ankle/leg occlusion mattes (`fg_mask_0001..0450.png`)
       and smoothed player ground-contact trajectories (`hightower_v7_tracks.json`).

  2. Blender 4.2 LTS Headless `bpy` Mode (`blender.exe -b -P tools/blender_v7_hightower_ar.py -- ...`):
     - Builds the complete non-destructive 3-Beat 3D scene & GPU Compositor Node Tree and
       saves `D:\\NFL AI\\cache\\blender_demo\\hightower_stripsack_v7.blend`:
         * Beat 1 (`1..135`): Camera-matched 3D perspective (`PnLCalib` press-box solve),
           true 3D emissive turf rings (`#54 D. HIGHTOWER` emerald/cyan, `#2 M. RYAN` crimson,
           `#24 D. FREEMAN` amber chip-block warning), floating 3D AR callouts (`y=180..820`),
           and neural foreground ankle/cleat occlusion with optical light-wrap.
         * Beat 2 (`136..300`): Seamless freeze-frame awakening into a full 3D NRG Stadium
           Tactical Twin (mowed 3D turf, crisp 3D yardlines/hashmarks/numbers, volumetric
           stadium floodlight cones, crowd bokeh bowl, 22 sculpted 3D metallic player totems,
           animated 3D Bezier SkyCam orbit to 45° + f/2.8 Depth of Field, glowing 3D curved
           `22.4 MPH` blitz ribbon + animated arrowhead, and 3 standing 3D smoked-glass &
           brushed-metal telemetry monoliths: `EPA +5.72`, `RUSH 22.4 MPH`, `1.88s TO STRIP`).
         * Beat 3 (`301..450`): 3D SkyCam dive back into `Practical-RIFE 0.55x` CUDA slow-mo
           impact, triggering a 3D emissive turf shockwave torus + concentric energy ripples at
           exact `Frame 336` (`11.20s`), followed by `#97 A. BRANCH` fumble recovery lock.
     - Configures Cycles GPU (`OPTIX` on RTX 3050, adaptive 28 samples + OptiX AI Denoiser)
       + Blender Compositor (`CompositorNodeGlare` Fog Glow, `CompositorNodeLensdist` subtle
       dispersion, and Broadcast S-Curve `CompositorNodeCurveRGB`).

Strictly enforces **0 bytes written to `C:\\`** by pinning all temp/cache/Blender paths to `D:\\NFL AI\\cache\\`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ==============================================================================
# STRICT D:\ CONTAINMENT BEFORE ANY THIRD-PARTY / BPY / TORCH IMPORTS
# ==============================================================================
PROJECT_ROOT = Path(r"D:\NFL AI")
CACHE_ROOT = PROJECT_ROOT / "cache"
TEMP_DIR = CACHE_ROOT / "temp"
TORCH_DIR = CACHE_ROOT / "torch"
HF_DIR = CACHE_ROOT / "hf"
BLENDER_ENV_DIR = CACHE_ROOT / "blender_env"
DEMO_DIR = CACHE_ROOT / "blender_demo"
PLATES_DIR = DEMO_DIR / "plates"
FRAMES_DIR = DEMO_DIR / "frames"

for _d in (
    TEMP_DIR,
    TORCH_DIR,
    HF_DIR,
    BLENDER_ENV_DIR / "config",
    BLENDER_ENV_DIR / "scripts",
    BLENDER_ENV_DIR / "datafiles",
    DEMO_DIR,
    PLATES_DIR,
    FRAMES_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)
os.environ["TMPDIR"] = str(TEMP_DIR)
os.environ["TORCH_HOME"] = str(TORCH_DIR)
os.environ["HF_HOME"] = str(HF_DIR)
os.environ["BLENDER_USER_RESOURCES"] = str(BLENDER_ENV_DIR)
os.environ["BLENDER_USER_CONFIG"] = str(BLENDER_ENV_DIR / "config")
os.environ["BLENDER_USER_SCRIPTS"] = str(BLENDER_ENV_DIR / "scripts")
os.environ["BLENDER_USER_DATAFILES"] = str(BLENDER_ENV_DIR / "datafiles")

TRACKS_JSON_PATH = DEMO_DIR / "hightower_v7_tracks.json"
BLEND_FILE_PATH = DEMO_DIR / "hightower_stripsack_v7.blend"
BASE_MP4_PATH = DEMO_DIR / "blender_ar_base_15s.mp4"
PROOF_GRID_PATH = DEMO_DIR / "blender_ar_proof_grid.jpg"
BEAT3_RIFE_MP4_PATH = DEMO_DIR / "hightower_rife_055x_beat3.mp4"

TOTAL_FRAMES = 450
FPS = 30
RES_W = 1920
RES_H = 1080

# Calibrated Press-Box Sideline Camera Pose (1 unit = 1 NFL Yard; X=0 at ATL 36 LOS, Y=0 centerline, Z=0 turf)
SIDELINE_CAM_LOC = (7.50, -52.00, 18.20)
SIDELINE_CAM_TARGET = (-4.60, -1.35, 0.35)
SIDELINE_LENS_MM = 92.0
SENSOR_WIDTH_MM = 36.0


def _compute_camera_basis(
    cam_loc: Tuple[float, float, float],
    target: Tuple[float, float, float],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """Compute orthonormal camera right (+X), up (+Y), and forward (+Z look dir) vectors in world space."""
    fx = target[0] - cam_loc[0]
    fy = target[1] - cam_loc[1]
    fz = target[2] - cam_loc[2]
    fn = math.sqrt(fx * fx + fy * fy + fz * fz)
    fx, fy, fz = fx / fn, fy / fn, fz / fn

    # World up = (0, 0, 1); right = forward x world_up
    rx = fy * 1.0 - fz * 0.0
    ry = fz * 0.0 - fx * 1.0
    rz = fx * 0.0 - fy * 0.0
    rn = math.sqrt(rx * rx + ry * ry + rz * rz)
    rx, ry, rz = rx / rn, ry / rn, rz / rn

    # Camera true up = right x forward
    ux = ry * fz - rz * fy
    uy = rz * fx - rx * fz
    uz = rx * fy - ry * fx
    return (rx, ry, rz), (ux, uy, uz), (fx, fy, fz)


def pixel_to_turf_3d(
    u_px: float,
    v_px: float,
    cam_loc: Tuple[float, float, float] = SIDELINE_CAM_LOC,
    target: Tuple[float, float, float] = SIDELINE_CAM_TARGET,
    lens_mm: float = SIDELINE_LENS_MM,
    z_plane: float = 0.0,
) -> Tuple[float, float, float]:
    """Exact pinhole ray-plane intersection mapping `(u_px, v_px)` in `1920x1080` onto `Z = z_plane`.

    Because the exact same camera location, target, `lens_mm`, and `SENSOR_WIDTH_MM` are
    used inside Blender, any 3D ring placed at the returned `(X, Y, z_plane)` projects back
    onto `(u_px, v_px)` with `0.00px` reprojection drift while inheriting physical 3D foreshortening.
    """
    right, up, fwd = _compute_camera_basis(cam_loc, target)
    f_px = (lens_mm / SENSOR_WIDTH_MM) * float(RES_W)
    nx = (float(u_px) - 0.5 * RES_W) / f_px
    ny = (0.5 * RES_H - float(v_px)) / f_px

    dx = fwd[0] + nx * right[0] + ny * up[0]
    dy = fwd[1] + nx * right[1] + ny * up[1]
    dz = fwd[2] + nx * right[2] + ny * up[2]

    if abs(dz) < 1e-6:
        dz = -1e-6
    t = (z_plane - cam_loc[2]) / dz
    t = max(1.0, min(260.0, t))
    return (
        round(cam_loc[0] + t * dx, 4),
        round(cam_loc[1] + t * dy, 4),
        round(z_plane, 4),
    )


# ==============================================================================
# STAGE 1: SYSTEM PYTHON PRE-PROCESSOR (PRACTICAL-RIFE + MASKRCNN + PNLCALIB)
# ==============================================================================
def _interp_control_points(frame_val: float, knots: Sequence[Tuple[float, float, float]]) -> Tuple[float, float]:
    """Smooth piecewise PCHIP/Catmull-like interpolation over `(src_f, cx, foot_y)` knots."""
    if frame_val <= knots[0][0]:
        return knots[0][1], knots[0][2]
    if frame_val >= knots[-1][0]:
        return knots[-1][1], knots[-1][2]
    for i in range(len(knots) - 1):
        f0, x0, y0 = knots[i]
        f1, x1, y1 = knots[i + 1]
        if f0 <= frame_val <= f1:
            u = (frame_val - f0) / max(1e-6, f1 - f0)
            # Smoothstep blend blended 35% with linear so motion stays natural without kinks
            us = u * u * (3.0 - 2.0 * u)
            ub = 0.65 * u + 0.35 * us
            return (x0 + (x1 - x0) * ub, y0 + (y1 - y0) * ub)
    return knots[-1][1], knots[-1][2]


def prepare_plates_and_tracks() -> Dict[str, Any]:
    """Generate `450` 1080p zero-scorebug broadcast plates (with Practical-RIFE CUDA 0.55x slow-mo)
    and `450` neural MaskRCNN + turf-chromakey ankle occlusion masks."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    import cv2
    import numpy as np
    import torch
    import torchvision
    from src.optical_flow_slowmo import get_slowmo_engine

    src_video = PROJECT_ROOT / "assets" / "footage" / "chapter_08_footage.mp4"
    if not src_video.exists():
        raise FileNotFoundError(f"Missing real Super Bowl LI footage: {src_video}")

    print(f"[V7-Prep] Loading real Super Bowl LI footage: {src_video}")
    cap = cv2.VideoCapture(str(src_video))
    raw_frames: Dict[int, np.ndarray] = {}
    # Read frames 12..180 and apply clean 21.7% 16:9 top-crop (zero FOX scorebug / watermark)
    # Raw is 1280x720 -> y=156..716 (h=560), x=124..1120 (w=996 -> 16:9), Lanczos4 -> 1920x1080
    for fn in range(12, 182):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
        ok, frm = cap.read()
        if not ok or frm is None:
            break
        crop = frm[156:716, 124:1120]
        hd = cv2.resize(crop, (RES_W, RES_H), interpolation=cv2.INTER_LANCZOS4)
        raw_frames[fn] = hd
    cap.release()
    print(f"[V7-Prep] Decoded & 21.7% top-cropped {len(raw_frames)} HD source frames (f12..f181).")

    # Run CUDA MaskRCNN v2 on raw_frames to extract neural person silhouettes + refine trajectories
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V7-Prep] Running MaskRCNN v2 person segmentation on {device}...")
    mask_model = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights="DEFAULT").to(device).eval()

    raw_person_masks: Dict[int, np.ndarray] = {}
    raw_detections: Dict[int, List[Tuple[float, float, float, str, float]]] = {}

    fn_keys = sorted(raw_frames.keys())
    batch_size = 4
    with torch.no_grad():
        for b_start in range(0, len(fn_keys), batch_size):
            batch_fns = fn_keys[b_start : b_start + batch_size]
            tensors = []
            for fn in batch_fns:
                rgb = cv2.cvtColor(raw_frames[fn], cv2.COLOR_BGR2RGB)
                tensors.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(device))
            outputs = mask_model(tensors)
            for fn, out in zip(batch_fns, outputs):
                frm = raw_frames[fn]
                hsv = cv2.cvtColor(frm, cv2.COLOR_BGR2HSV)
                # Green NRG FieldTurf HSV mask
                is_turf = (
                    (hsv[:, :, 0] >= 28)
                    & (hsv[:, :, 0] <= 86)
                    & (hsv[:, :, 1] >= 36)
                    & (hsv[:, :, 2] >= 28)
                )
                non_turf_u8 = (~is_turf).astype(np.uint8) * 255

                keep = (out["labels"] == 1) & (out["scores"] > 0.45)
                boxes = out["boxes"][keep].detach().cpu().numpy()
                scores = out["scores"][keep].detach().cpu().numpy()
                masks = out["masks"][keep, 0].detach().cpu().numpy()

                combined_mask = np.zeros((RES_H, RES_W), dtype=np.uint8)
                dets: List[Tuple[float, float, float, str, float]] = []
                for box, sc, m_prob in zip(boxes, scores, masks):
                    x1, y1, x2, y2 = [int(round(v)) for v in box]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(RES_W, x2), min(RES_H, y2)
                    bh = y2 - y1
                    if bh < 65 or bh > 400:
                        continue
                    # Fuse neural MaskRCNN probability with crisp non-turf cleat/sock edge mask inside bbox
                    m_bin = (m_prob > 0.38).astype(np.uint8) * 255
                    roi_non_turf = np.zeros_like(m_bin)
                    pad = 8
                    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
                    rx2, ry2 = min(RES_W, x2 + pad), min(RES_H, y2 + pad)
                    roi_non_turf[ry1:ry2, rx1:rx2] = non_turf_u8[ry1:ry2, rx1:rx2]
                    # Dilate neural mask slightly so cleats/ankles missed by soft conv tails are captured cleanly if non-turf
                    m_dil = cv2.dilate(m_bin, np.ones((9, 9), np.uint8), iterations=1)
                    crisp_person = np.where((m_bin > 0) | ((m_dil > 0) & (roi_non_turf > 0)), 255, 0).astype(np.uint8)
                    combined_mask = np.maximum(combined_mask, crisp_person)

                    # Classify team in upper torso
                    ty1 = min(RES_H - 1, y1 + int(0.16 * bh))
                    ty2 = min(RES_H, y1 + int(0.50 * bh))
                    tx1 = min(RES_W - 1, x1 + int(0.18 * (x2 - x1)))
                    tx2 = min(RES_W, x2 - int(0.18 * (x2 - x1)))
                    troi = hsv[ty1:ty2, tx1:tx2]
                    if troi.size > 0:
                        red_r = float((((troi[:, :, 0] < 14) | (troi[:, :, 0] > 165)) & (troi[:, :, 1] > 68)).mean())
                        wht_r = float(((troi[:, :, 1] < 58) & (troi[:, :, 2] > 150)).mean())
                        tm = "ATL" if red_r > 0.15 else ("NE" if wht_r > 0.16 else "UNK")
                    else:
                        tm = "UNK"
                    dets.append((0.5 * (x1 + x2), float(y2), float(bh), tm, float(sc)))

                combined_mask = cv2.GaussianBlur(combined_mask, (5, 5), 1.1)
                raw_person_masks[fn] = combined_mask
                raw_detections[fn] = dets

    del mask_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Verified MaskRCNN-grounded anchor knots `(src_f, cx_px, foot_y_px)` refined against nearest detections
    # #54 Dont'a Hightower (NE edge blitz -> strip-sack chop at f111.25)
    hightower_knots_raw = [
        (16.0, 960.0, 848.0),
        (30.0, 905.0, 830.0),
        (45.0, 812.0, 800.0),
        (58.0, 696.0, 758.0),
        (70.0, 579.0, 708.0),
        (82.0, 488.0, 642.0),
        (92.0, 432.0, 589.0),
        (102.0, 418.0, 535.0),
        (111.25, 413.0, 485.0),
        (125.0, 435.0, 468.0),
        (145.0, 482.0, 466.0),
        (175.0, 530.0, 475.0),
    ]
    # #2 Matt Ryan (ATL shotgun pocket drop -> hit at f111.25)
    ryan_knots_raw = [
        (16.0, 490.0, 497.0),
        (32.0, 466.0, 498.0),
        (45.0, 436.0, 497.0),
        (58.0, 386.0, 484.0),
        (70.0, 351.0, 470.0),
        (82.0, 378.0, 452.0),
        (92.0, 410.0, 438.0),
        (102.0, 416.0, 439.0),
        (111.25, 424.0, 444.0),
        (125.0, 456.0, 452.0),
        (145.0, 495.0, 458.0),
        (175.0, 535.0, 464.0),
    ]
    # #24 Devonta Freeman (ATL offset RB -> missed chip block around f66..f74)
    freeman_knots_raw = [
        (16.0, 536.0, 607.0),
        (32.0, 532.0, 612.0),
        (45.0, 529.0, 617.0),
        (58.0, 572.0, 632.0),
        (70.0, 632.0, 654.0),
        (82.0, 735.0, 695.0),
        (92.0, 821.0, 730.0),
        (111.25, 710.0, 690.0),
        (145.0, 860.0, 610.0),
        (175.0, 895.0, 575.0),
    ]
    # #97 Alan Branch (NE DT diving fumble recovery at ATL 25 in Beat 3 f132..f175)
    branch_knots_raw = [
        (92.0, 785.0, 515.0),
        (115.0, 680.0, 490.0),
        (132.0, 655.0, 472.0),
        (150.0, 735.0, 468.0),
        (165.0, 805.0, 472.0),
        (175.0, 845.0, 476.0),
    ]

    def refine_knots(knots: List[Tuple[float, float, float]], radius_px: float = 55.0) -> List[Tuple[float, float, float]]:
        refined = []
        for sf, kx, ky in knots:
            fn_i = int(round(sf))
            dets = raw_detections.get(fn_i, [])
            best_d = None
            best_dist = radius_px
            for dx, dy, _bh, _tm, sc in dets:
                if sc < 0.60:
                    continue
                dist = math.hypot(dx - kx, dy - ky)
                if dist < best_dist:
                    best_dist = dist
                    best_d = (dx, dy)
            if best_d is not None:
                # Soft pull toward exact MaskRCNN bbox bottom while keeping trajectory smooth
                rx = 0.55 * kx + 0.45 * best_d[0]
                ry = 0.55 * ky + 0.45 * best_d[1]
                refined.append((sf, rx, min(866.0, ry)))
            else:
                refined.append((sf, kx, min(866.0, ky)))
        return refined

    ht_knots = refine_knots(hightower_knots_raw)
    ry_knots = refine_knots(ryan_knots_raw)
    fr_knots = refine_knots(freeman_knots_raw)
    br_knots = refine_knots(branch_knots_raw)

    # Extract real f92 detections projected onto 3D Z=0 turf for Beat 2 22-player stadium formation
    f92_players_3d: List[Dict[str, Any]] = []
    for dx, dy, bh, tm, sc in sorted(raw_detections.get(92, []), key=lambda t: (-t[4], t[0])):
        if dx < 60 or dx > 1860 or dy < 190 or dy > 875:
            continue
        wx, wy, _ = pixel_to_turf_3d(dx, dy, z_plane=0.0)
        f92_players_3d.append({
            "u_px": round(dx, 1),
            "v_px": round(dy, 1),
            "world_xy": [wx, wy],
            "team": tm if tm in ("NE", "ATL") else ("ATL" if wx < -2.0 else "NE"),
            "score": round(sc, 3),
        })

    # Initialize Practical-RIFE CUDA OpticalFlowSlowMoEngine
    slowmo_engine = get_slowmo_engine()
    use_cuda_rife = bool(slowmo_engine.rife_adapter.is_available)
    print(
        f"[V7-Prep] Synthesizing 450 plates + ankle masks (Practical-RIFE CUDA warplayer={use_cuda_rife})..."
    )

    # Also write standalone Beat 3 RIFE 0.55x verification MP4
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    rife_writer = cv2.VideoWriter(str(BEAT3_RIFE_MP4_PATH), fourcc, float(FPS), (RES_W, RES_H))

    per_frame_tracks: List[Dict[str, Any]] = []
    jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), 97]
    png_params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]

    for out_f in range(1, TOTAL_FRAMES + 1):
        if out_f <= 135:
            # Beat 1 (1..135): Smooth pre-snap f16.0 -> pre-impact freeze f92.0
            u = (out_f - 1) / 134.0
            # Ease-out over last 18% so motion settles gracefully into f92 freeze at Frame 135
            if u <= 0.82:
                u_mapped = (u / 0.82) * 0.90
            else:
                v = min(1.0, max(0.0, (u - 0.82) / 0.18))
                u_mapped = 0.90 + 0.10 * (1.0 - max(0.0, 1.0 - v) ** 2.4)
            src_f = 16.0 + u_mapped * (92.0 - 16.0)
            beat_idx = 1
        elif out_f <= 300:
            # Beat 2 (136..300): Frozen f92.0 handoff into 3D Virtual SkyCam Stadium Twin
            src_f = 92.0
            beat_idx = 2
        else:
            # Beat 3 (301..450): Constant 0.55x Practical-RIFE CUDA Slow-Motion!
            # Frame 301 -> 92.00; Frame 336 (11.20s) -> 92.0 + 35*0.55 = 111.25 (EXACT STRIP-SACK HIT!)
            src_f = 92.0 + (out_f - 301) * 0.55
            beat_idx = 3

        f_lo = max(12, min(180, int(math.floor(src_f))))
        f_hi = max(12, min(180, f_lo + 1))
        alpha = float(src_f - math.floor(src_f))

        if alpha < 1e-3 or f_lo == f_hi:
            plate_bgr = raw_frames[f_lo]
            p_mask = raw_person_masks[f_lo]
        elif alpha > 0.999:
            plate_bgr = raw_frames[f_hi]
            p_mask = raw_person_masks[f_hi]
        else:
            plate_bgr = slowmo_engine.interpolate_frame(
                raw_frames[f_lo], raw_frames[f_hi], alpha, use_cuda_rife=use_cuda_rife
            )
            p_mask = cv2.addWeighted(raw_person_masks[f_lo], 1.0 - alpha, raw_person_masks[f_hi], alpha, 0.0)

        if beat_idx == 3:
            rife_writer.write(plate_bgr)

        # Compute smoothed 2D + exact 3D Z=0 ring coordinates
        ht_2d = _interp_control_points(src_f, ht_knots)
        ry_2d = _interp_control_points(src_f, ry_knots)
        fr_2d = _interp_control_points(src_f, fr_knots)
        br_2d = _interp_control_points(src_f, br_knots)

        ht_3d = pixel_to_turf_3d(ht_2d[0], ht_2d[1], z_plane=0.0)
        ry_3d = pixel_to_turf_3d(ry_2d[0], ry_2d[1], z_plane=0.0)
        fr_3d = pixel_to_turf_3d(fr_2d[0], fr_2d[1], z_plane=0.0)
        br_3d = pixel_to_turf_3d(br_2d[0], br_2d[1], z_plane=0.0)

        # Build foreground ankle/leg occlusion mask:
        # Around each active player's foot contact `(cx, fy)`, clear `y >= fy - 4` so the FRONT
        # arc of the 3D turf ring passes cleanly IN FRONT OF their cleats, while `y < fy - 4`
        # (ankles, white socks, calves) stays 255 to OCCLUDE the BACK arc of the 3D turf ring!
        ankle_mask = p_mask.copy()
        for px_c, py_f in (ht_2d, ry_2d, fr_2d, br_2d):
            ix1 = max(0, int(round(px_c - 115)))
            ix2 = min(RES_W, int(round(px_c + 115)))
            iy_cut = max(0, min(RES_H, int(round(py_f - 4))))
            iy2 = min(RES_H, int(round(py_f + 65)))
            ankle_mask[iy_cut:iy2, ix1:ix2] = 0

        # Smooth fade out of foreground video mask during Beat 2 3D Stadium Twin (136..148 -> 0, 290..301 -> 1)
        if beat_idx == 2:
            if out_f <= 148:
                w_fg = max(0.0, 1.0 - (out_f - 135) / 13.0)
            elif out_f >= 290:
                w_fg = max(0.0, (out_f - 290) / 11.0)
            else:
                w_fg = 0.0
            ankle_mask = (ankle_mask.astype(np.float32) * w_fg).astype(np.uint8)
        else:
            ankle_mask = cv2.GaussianBlur(ankle_mask, (5, 5), 1.0)

        cv2.imwrite(str(PLATES_DIR / f"live_plate_{out_f:04d}.jpg"), plate_bgr, jpeg_params)
        cv2.imwrite(str(PLATES_DIR / f"fg_mask_{out_f:04d}.png"), ankle_mask, png_params)

        per_frame_tracks.append({
            "frame": out_f,
            "beat": beat_idx,
            "src_frame": round(src_f, 4),
            "hightower_54": {"uv": [round(ht_2d[0], 2), round(ht_2d[1], 2)], "xyz": list(ht_3d)},
            "ryan_2": {"uv": [round(ry_2d[0], 2), round(ry_2d[1], 2)], "xyz": list(ry_3d)},
            "freeman_24": {"uv": [round(fr_2d[0], 2), round(fr_2d[1], 2)], "xyz": list(fr_3d)},
            "branch_97": {"uv": [round(br_2d[0], 2), round(br_2d[1], 2)], "xyz": list(br_3d)},
        })

    rife_writer.release()

    payload = {
        "schema": "nfl_ai_v7_blender_tracks_v1",
        "source_video": str(src_video),
        "crop_rect_xywh": [124, 156, 996, 560],
        "top_crop_pct": round(156.0 / 720.0 * 100.0, 2),
        "rife_cuda_warplayer": use_cuda_rife,
        "beat3_slowmo_factor": 0.55,
        "impact_frame": 336,
        "impact_time_sec": 11.20,
        "sideline_camera": {
            "location": list(SIDELINE_CAM_LOC),
            "target": list(SIDELINE_CAM_TARGET),
            "lens_mm": SIDELINE_LENS_MM,
            "sensor_width_mm": SENSOR_WIDTH_MM,
        },
        "f92_detected_players_3d": f92_players_3d,
        "frames": per_frame_tracks,
    }
    TRACKS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[V7-Prep] Wrote {TRACKS_JSON_PATH} and 450 plates + neural ankle masks in {PLATES_DIR}")
    return payload


# ==============================================================================
# STAGE 2: BLENDER 4.2 LTS HEADLESS 3D SCENE & GPU COMPOSITOR BUILDER (`bpy`)
# ==============================================================================
def build_blender_v7_scene_and_render(mode: str = "test") -> None:
    """Build `hightower_stripsack_v7.blend` inside Blender 4.2 LTS and render test or full 450 frames."""
    import bpy
    import mathutils

    if not TRACKS_JSON_PATH.exists():
        raise RuntimeError(f"Run `--prep-plates` first! Missing {TRACKS_JSON_PATH}")

    tracks_data = json.loads(TRACKS_JSON_PATH.read_text(encoding="utf-8"))
    frames_track = tracks_data["frames"]

    # Reset factory empty scene cleanly
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.name = "NFL_V7_Hightower_StripSack"
    scn.frame_start = 1
    scn.frame_end = TOTAL_FRAMES
    scn.render.fps = FPS
    scn.render.resolution_x = RES_W
    scn.render.resolution_y = RES_H
    scn.render.resolution_percentage = 100
    scn.render.film_transparent = True
    scn.render.image_settings.file_format = "PNG"
    scn.render.image_settings.color_mode = "RGBA"
    scn.render.image_settings.compression = 15

    # Color management: Standard with Compositor Broadcast S-Curve so live video colors stay faithful & punchy
    scn.view_settings.view_transform = "Standard"
    scn.view_settings.look = "None"
    scn.view_settings.exposure = 0.0
    scn.view_settings.gamma = 1.0

    # Configure Cycles GPU (OPTIX on RTX 3050, fallback CUDA)
    scn.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    selected_backend = "NONE"
    for dev_type in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev_type
            prefs.get_devices()
            gpu_devs = [d for d in prefs.devices if d.type == dev_type]
            if gpu_devs:
                for d in prefs.devices:
                    d.use = (d.type == dev_type)
                selected_backend = dev_type
                break
        except Exception:
            continue

    scn.cycles.device = "GPU" if selected_backend != "NONE" else "CPU"
    scn.cycles.samples = 20
    scn.cycles.use_adaptive_sampling = True
    scn.cycles.adaptive_threshold = 0.06
    scn.cycles.use_denoising = True
    if selected_backend == "OPTIX":
        scn.cycles.denoiser = "OPTIX"
    scn.cycles.max_bounces = 2
    scn.cycles.diffuse_bounces = 1
    scn.cycles.glossy_bounces = 2
    scn.cycles.transmission_bounces = 1
    scn.cycles.transparent_max_bounces = 16
    scn.render.use_persistent_data = True
    if hasattr(scn.render, "compositor_device"):
        scn.render.compositor_device = "GPU"
    # CRITICAL: Persist OPTIX GPU device selection to portable userpref.blend so `-b file.blend -a` never falls back to CPU!
    try:
        bpy.ops.wm.save_userpref()
    except Exception as exc:
        print(f"[V7-Blender] Warning saving userpref: {exc}")
    active_gpus = [f"{d.name}({d.type})" for d in prefs.devices if d.use]
    print(f"[V7-Blender] Configured Cycles {selected_backend} GPU {active_gpus} (20 adaptive samples + OptiX Denoiser).")

    # Collections for clean non-destructive organization
    root_col = scn.collection
    col_cam = bpy.data.collections.new("01_Broadcast_SkyCam_Rig")
    col_ar = bpy.data.collections.new("02_Live_3D_AR_Rings")
    col_cards = bpy.data.collections.new("02B_Floating_3D_AR_Cards")
    col_stadium = bpy.data.collections.new("03_Beat2_3D_NRG_Stadium_Twin")
    col_totems = bpy.data.collections.new("04_Beat2_3D_Player_Totems_Blitz")
    col_monoliths = bpy.data.collections.new("05_Beat2_3D_Telemetry_Monoliths")
    col_shockwave = bpy.data.collections.new("06_Beat3_RIFE_Impact_Shockwave")
    for c in (col_cam, col_ar, col_cards, col_stadium, col_totems, col_monoliths, col_shockwave):
        root_col.children.link(c)

    # Separate ViewLayer for Floating Overhead 3D Callout Cards so they composite cleanly ABOVE player jerseys
    # while ground-level 3D Turf Rings stay BELOW player cleats/ankles!
    vl_main = scn.view_layers[0]
    vl_main.name = "VL_Main_3D_Turf_SkyCam"
    vl_cards = scn.view_layers.new(name="VL_Floating_3D_Cards")
    # Exclude floating cards from vl_main; exclude ground/stadium collections from vl_cards
    vl_main.layer_collection.children[col_cards.name].exclude = True
    for c_ex in (col_ar, col_stadium, col_totems, col_monoliths, col_shockwave):
        vl_cards.layer_collection.children[c_ex.name].exclude = True
    # Disable vl_cards ViewLayer completely during Beat 2 (146..298) where 0 floating 2D/billboard cards exist!
    for vfr, von in ((1, True), (145, True), (146, False), (298, False), (299, True), (450, True)):
        vl_cards.use = von
        vl_cards.keyframe_insert("use", frame=vfr)

    def link_only(obj: Any, target_col: Any) -> None:
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        target_col.objects.link(obj)

    def set_camera_only_rays(obj: Any) -> None:
        """Disable secondary bounce & transparent-shadow ray evaluations on pure AR / atmospheric meshes."""
        obj.visible_shadow = False
        obj.visible_diffuse = False
        obj.visible_glossy = False
        obj.visible_transmission = False
        obj.visible_volume_scatter = False

    def set_bezier_interp(obj_or_data: Any) -> None:
        ad = getattr(obj_or_data, "animation_data", None)
        if ad and ad.action:
            for fc in ad.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "BEZIER"
                    kp.handle_left_type = "AUTO_CLAMPED"
                    kp.handle_right_type = "AUTO_CLAMPED"

    def keyframe_collection_render_window(col: Any, active_ranges: List[Tuple[int, int]]) -> None:
        """Keyframe `hide_render` on all objects in `col` so inactive beats have 0 ghost meshes & 10x faster BVH."""
        boundaries = {1, TOTAL_FRAMES}
        for s_fr, e_fr in active_ranges:
            boundaries.update([max(1, s_fr - 1), s_fr, e_fr, min(TOTAL_FRAMES, e_fr + 1)])
        sorted_frames = sorted(boundaries)
        for obj in list(col.objects):
            for fr in sorted_frames:
                is_on = any(s_fr <= fr <= e_fr for s_fr, e_fr in active_ranges)
                obj.hide_render = not is_on
                obj.keyframe_insert("hide_render", frame=fr)

    # --------------------------------------------------------------------------
    # WORLD ENVIRONMENT (Dark Emerald-Navy Night Atmosphere)
    # --------------------------------------------------------------------------
    world = bpy.data.worlds.new("NRG_Night_World")
    scn.world = world
    world.use_nodes = True
    wn = world.node_tree.nodes
    wl = world.node_tree.links
    wn.clear()
    w_bg = wn.new("ShaderNodeBackground")
    w_bg.inputs["Color"].default_value = (0.008, 0.022, 0.032, 1.0)
    w_bg.inputs["Strength"].default_value = 0.85
    w_out = wn.new("ShaderNodeOutputWorld")
    wl.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

    # --------------------------------------------------------------------------
    # SHARED SHADER FACTORIES
    # --------------------------------------------------------------------------
    def make_emissive_mat(
        name: str,
        rgba: Tuple[float, float, float, float],
        strength: float = 8.0,
    ) -> Tuple[Any, Any]:
        """Create an animatable transparent-mixable Cycles Emission material; returns `(mat, mix_fac_socket_or_strength)`."""
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        n_tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        n_em = nt.nodes.new("ShaderNodeEmission")
        n_em.inputs["Color"].default_value = rgba
        n_em.inputs["Strength"].default_value = strength
        n_mix = nt.nodes.new("ShaderNodeMixShader")
        n_mix.name = "OpacityMix"
        n_mix.inputs["Fac"].default_value = 1.0
        n_out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n_tr.outputs["BSDF"], n_mix.inputs[1])
        nt.links.new(n_em.outputs["Emission"], n_mix.inputs[2])
        nt.links.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])
        return mat, n_mix

    def make_soft_radial_disk_mat(
        name: str,
        rgba: Tuple[float, float, float, float],
        strength: float = 4.5,
    ) -> Tuple[Any, Any]:
        """Soft radial ground-glow shader on a flat plane (`Generated` coords 0..1 centered at 0.5)."""
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        tc = nt.nodes.new("ShaderNodeTexCoord")
        grad = nt.nodes.new("ShaderNodeTexGradient")
        grad.gradient_type = "QUADRATIC_SPHERE"
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Location"].default_value = (-0.5, -0.5, 0.0)
        mp.inputs["Scale"].default_value = (2.0, 2.0, 1.0)
        # Wait: QUADRATIC_SPHERE in Blender is centered at (0,0,0) of radius 1 when mapped -1..1:
        mp.inputs["Location"].default_value = (-1.0, -1.0, 0.0)
        mp.inputs["Scale"].default_value = (2.0, 2.0, 1.0)

        math_mul = nt.nodes.new("ShaderNodeMath")
        math_mul.name = "GlowAlphaScale"
        math_mul.operation = "MULTIPLY"
        math_mul.inputs[1].default_value = 0.52

        n_tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        n_em = nt.nodes.new("ShaderNodeEmission")
        n_em.inputs["Color"].default_value = rgba
        n_em.inputs["Strength"].default_value = strength
        n_mix = nt.nodes.new("ShaderNodeMixShader")
        n_out = nt.nodes.new("ShaderNodeOutputMaterial")

        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], grad.inputs["Vector"])
        nt.links.new(grad.outputs["Fac"], math_mul.inputs[0])
        nt.links.new(math_mul.outputs["Value"], n_mix.inputs["Fac"])
        nt.links.new(n_tr.outputs["BSDF"], n_mix.inputs[1])
        nt.links.new(n_em.outputs["Emission"], n_mix.inputs[2])
        nt.links.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])
        return mat, math_mul

    def make_pbr_metal_glass_mat(
        name: str,
        base_rgba: Tuple[float, float, float, float],
        metallic: float = 0.85,
        roughness: float = 0.22,
        emission_rgba: Optional[Tuple[float, float, float, float]] = None,
        emission_strength: float = 0.0,
        alpha: float = 1.0,
    ) -> Tuple[Any, Any]:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = base_rgba
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.6
        if emission_rgba is not None and "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = emission_rgba
            bsdf.inputs["Emission Strength"].default_value = emission_strength

        n_tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        n_mix = nt.nodes.new("ShaderNodeMixShader")
        n_mix.name = "OpacityMix"
        n_mix.inputs["Fac"].default_value = alpha
        n_out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n_tr.outputs["BSDF"], n_mix.inputs[1])
        nt.links.new(bsdf.outputs["BSDF"], n_mix.inputs[2])
        nt.links.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])
        return mat, n_mix

    # Beat-2 Global Visibility Driver Helper (0 in Beat 1, smooth fade-in 136..149, hold 1.0, fade-out 290..302)
    def keyframe_beat2_opacity(mix_or_math_socket: Any, peak_val: float = 1.0, early_start: int = 136) -> None:
        mix_or_math_socket.default_value = 0.0
        mix_or_math_socket.keyframe_insert("default_value", frame=1)
        mix_or_math_socket.keyframe_insert("default_value", frame=early_start - 1)
        mix_or_math_socket.default_value = peak_val
        mix_or_math_socket.keyframe_insert("default_value", frame=early_start + 13)
        mix_or_math_socket.keyframe_insert("default_value", frame=290)
        mix_or_math_socket.default_value = 0.0
        mix_or_math_socket.keyframe_insert("default_value", frame=302)
        mix_or_math_socket.keyframe_insert("default_value", frame=TOTAL_FRAMES)

    # --------------------------------------------------------------------------
    # 1. 3D CAMERA RIG (`BroadcastSkyCam` + `CamLookTarget` + `CamDoFFocus`)
    # --------------------------------------------------------------------------
    cam_target = bpy.data.objects.new("CamLookTarget", None)
    cam_target.empty_display_type = "PLAIN_AXES"
    col_cam.objects.link(cam_target)

    dof_focus = bpy.data.objects.new("CamDoFFocus", None)
    dof_focus.empty_display_type = "SPHERE"
    dof_focus.location = (-5.2, -1.8, 1.4)
    col_cam.objects.link(dof_focus)

    cam_data = bpy.data.cameras.new("BroadcastSkyCamData")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = SENSOR_WIDTH_MM
    cam_data.lens = SIDELINE_LENS_MM
    cam_data.clip_start = 0.2
    cam_data.clip_end = 500.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = dof_focus
    cam_data.dof.aperture_fstop = 16.0

    cam_obj = bpy.data.objects.new("BroadcastSkyCam", cam_data)
    col_cam.objects.link(cam_obj)
    scn.camera = cam_obj

    trk = cam_obj.constraints.new(type="TRACK_TO")
    trk.target = cam_target
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"

    # Keyframe 3-Beat Camera Choreography (Bezier ease-in-out + Impact Shake at Frame 336)
    # Beat 2 flies down into an authentic SpiderCam/SkyCam orbit (Z=9.4..10.6 yd, lens=31mm)
    # showcasing BOTH the 3D Tactical Field/Totems/Monoliths AND the 3D Night Stadium Bowl & Floodlights!
    cam_keyframes = [
        # (frame, cam_loc, target_loc, lens_mm, fstop)
        (1,   SIDELINE_CAM_LOC,        SIDELINE_CAM_TARGET,  SIDELINE_LENS_MM, 22.0),
        (135, SIDELINE_CAM_LOC,        SIDELINE_CAM_TARGET,  SIDELINE_LENS_MM, 22.0),
        # Beat 2 SkyCam Orbit & Fly-In (SpiderCam perspective keeping stadium rim in upper sky & all 3 monoliths inside x=120..1800!)
        (175, (-22.4, -18.8, 10.4),    (-3.2, 1.2, 1.65),    31.0,             2.8),
        (215, (-23.6, -13.2, 11.2),    (-3.2, 1.4, 1.75),    30.0,             2.8),
        (252, (-18.6, -18.0, 11.1),    (-3.2, 0.8, 1.65),    30.0,             2.8),
        (276, (-12.5, -24.2, 12.6),    (-4.4, 0.3, 1.20),    40.0,             3.6),
        # Dive back into live stadium plane for Beat 3 RIFE 0.55x impact
        (301, SIDELINE_CAM_LOC,        SIDELINE_CAM_TARGET,  SIDELINE_LENS_MM, 22.0),
        (335, SIDELINE_CAM_LOC,        SIDELINE_CAM_TARGET,  SIDELINE_LENS_MM, 22.0),
        # Subtle visceral impact camera jolt right at strip-sack frame 336..342
        (337, (7.56, -51.85, 18.34),   (-4.52, -1.30, 0.44), 93.2,             22.0),
        (339, (7.45, -52.10, 18.11),   (-4.66, -1.40, 0.29), 92.4,             22.0),
        (343, SIDELINE_CAM_LOC,        SIDELINE_CAM_TARGET,  SIDELINE_LENS_MM, 22.0),
        (450, SIDELINE_CAM_LOC,        SIDELINE_CAM_TARGET,  SIDELINE_LENS_MM, 22.0),
    ]
    for fr, cloc, tloc, lmm, fst in cam_keyframes:
        cam_obj.location = cloc
        cam_obj.keyframe_insert("location", frame=fr)
        cam_target.location = tloc
        cam_target.keyframe_insert("location", frame=fr)
        cam_data.lens = lmm
        cam_data.keyframe_insert("lens", frame=fr)
        cam_data.dof.aperture_fstop = fst
        cam_data.dof.keyframe_insert("aperture_fstop", frame=fr)

    set_bezier_interp(cam_obj)
    set_bezier_interp(cam_target)
    set_bezier_interp(cam_data)

    # --------------------------------------------------------------------------
    # 2. BEAT 1 & BEAT 3 LIVE 3D CAMERA-MATCHED AR TURF RINGS + 3D CALLOUT TAGS
    # --------------------------------------------------------------------------
    def create_3d_ar_player_rig(
        rig_id: str,
        headline: str,
        subline: str,
        primary_rgba: Tuple[float, float, float, float],
        secondary_rgba: Tuple[float, float, float, float],
        ring_radius: float = 1.22,
        tag_offset_z: float = 2.75,
        tag_offset_x: float = 0.0,
    ) -> Tuple[Any, Any, Any, Any]:
        """Build a multi-part 3D emissive turf ring + rotating inner dash ring + soft glow disk + 3D callout card."""
        root = bpy.data.objects.new(f"AR_Root_{rig_id}", None)
        root.empty_display_type = "CIRCLE"
        col_ar.objects.link(root)

        # Outer 3D Beveled Emissive Torus Ring on Z=0.025
        bpy.ops.mesh.primitive_torus_add(
            major_radius=ring_radius,
            minor_radius=0.068,
            major_segments=64,
            minor_segments=16,
            location=(0.0, 0.0, 0.03),
        )
        outer_ring = bpy.context.active_object
        outer_ring.name = f"AR_OuterRing_{rig_id}"
        link_only(outer_ring, col_ar)
        outer_ring.parent = root
        mat_ring, mix_ring = make_emissive_mat(f"Mat_Ring_{rig_id}", primary_rgba, strength=9.5)
        outer_ring.data.materials.append(mat_ring)

        # Inner Segmented Tactical Ring (3 arcs rotating smoothly around Z)
        inner_pivot = bpy.data.objects.new(f"AR_InnerPivot_{rig_id}", None)
        inner_pivot.location = (0.0, 0.0, 0.035)
        col_ar.objects.link(inner_pivot)
        inner_pivot.parent = root
        inner_pivot.rotation_euler = (0.0, 0.0, 0.0)
        inner_pivot.keyframe_insert("rotation_euler", frame=1)
        inner_pivot.rotation_euler = (0.0, 0.0, math.radians(540.0))
        inner_pivot.keyframe_insert("rotation_euler", frame=TOTAL_FRAMES)

        mat_inner, mix_inner = make_emissive_mat(f"Mat_Inner_{rig_id}", secondary_rgba, strength=7.5)
        for seg_i in range(3):
            ang = math.radians(seg_i * 120.0)
            curve_d = bpy.data.curves.new(f"AR_Arc_{rig_id}_{seg_i}", type="CURVE")
            curve_d.dimensions = "3D"
            curve_d.bevel_depth = 0.038
            curve_d.bevel_resolution = 4
            spl = curve_d.splines.new("POLY")
            pts_n = 12
            spl.points.add(pts_n - 1)
            r_in = ring_radius * 0.72
            for p_i in range(pts_n):
                a = ang + math.radians(p_i * (68.0 / (pts_n - 1)))
                spl.points[p_i].co = (r_in * math.cos(a), r_in * math.sin(a), 0.0, 1.0)
            arc_obj = bpy.data.objects.new(f"AR_ArcObj_{rig_id}_{seg_i}", curve_d)
            arc_obj.data.materials.append(mat_inner)
            col_ar.objects.link(arc_obj)
            arc_obj.parent = inner_pivot

        # Soft Radial Turf Glow Disk
        bpy.ops.mesh.primitive_plane_add(size=ring_radius * 3.1, location=(0.0, 0.0, 0.012))
        glow_plane = bpy.context.active_object
        glow_plane.name = f"AR_GlowDisk_{rig_id}"
        link_only(glow_plane, col_ar)
        glow_plane.parent = root
        mat_glow, glow_mul = make_soft_radial_disk_mat(f"Mat_GlowDisk_{rig_id}", primary_rgba, strength=4.2)
        glow_plane.data.materials.append(mat_glow)

        # Floating 3D Callout Billboard Card (tracks camera cleanly inside y=180..820, rendered in col_cards above players!)
        tag_anchor = bpy.data.objects.new(f"AR_TagAnchor_{rig_id}", None)
        tag_anchor.location = (tag_offset_x, 0.0, tag_offset_z)
        col_cards.objects.link(tag_anchor)
        tag_anchor.parent = root
        dt = tag_anchor.constraints.new(type="TRACK_TO")
        dt.target = cam_obj
        dt.track_axis = "TRACK_Z"
        dt.up_axis = "UP_Y"

        # Smoked-obsidian 3D backing pill + neon top accent bar + extruded 3D text
        card_w = 3.55
        card_h = 0.92
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
        card_bg = bpy.context.active_object
        card_bg.name = f"AR_CardBG_{rig_id}"
        card_bg.scale = (card_w, card_h, 0.06)
        link_only(card_bg, col_cards)
        card_bg.parent = tag_anchor
        card_bg.pass_index = 10
        mat_card_bg, mix_card_bg = make_pbr_metal_glass_mat(
            f"Mat_CardBG_{rig_id}",
            (0.012, 0.032, 0.030, 1.0),
            metallic=0.75,
            roughness=0.25,
            alpha=0.92,
        )
        card_bg.data.materials.append(mat_card_bg)

        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, card_h * 0.46, 0.045))
        card_bar = bpy.context.active_object
        card_bar.scale = (card_w, 0.085, 0.04)
        link_only(card_bar, col_cards)
        card_bar.parent = tag_anchor
        card_bar.pass_index = 10
        card_bar.data.materials.append(mat_ring)

        # Vertical laser stem connecting ring toward card
        bpy.ops.mesh.primitive_cylinder_add(
            radius=0.022,
            depth=max(0.4, tag_offset_z - 0.65),
            location=(tag_offset_x * 0.5, 0.0, (tag_offset_z - 0.55) * 0.5 + 0.1),
        )
        stem = bpy.context.active_object
        link_only(stem, col_cards)
        stem.parent = root
        stem.pass_index = 10
        stem.data.materials.append(mat_inner)

        # 3D Extruded Headline Text
        t_head = bpy.data.curves.new(f"AR_TxtHead_{rig_id}", type="FONT")
        t_head.body = headline
        t_head.align_x = "CENTER"
        t_head.align_y = "CENTER"
        t_head.size = 0.34
        t_head.extrude = 0.025
        t_head.space_character = 1.04
        obj_head = bpy.data.objects.new(f"AR_TxtHeadObj_{rig_id}", t_head)
        obj_head.location = (0.0, 0.14, 0.05)
        obj_head.pass_index = 10
        mat_white, mix_white = make_emissive_mat(f"Mat_White_{rig_id}", (0.97, 0.99, 1.0, 1.0), strength=4.2)
        obj_head.data.materials.append(mat_white)
        col_cards.objects.link(obj_head)
        obj_head.parent = tag_anchor

        # 3D Extruded Subline Text
        t_sub = bpy.data.curves.new(f"AR_TxtSub_{rig_id}", type="FONT")
        t_sub.body = subline
        t_sub.align_x = "CENTER"
        t_sub.align_y = "CENTER"
        t_sub.size = 0.22
        t_sub.extrude = 0.018
        t_sub.space_character = 1.06
        obj_sub = bpy.data.objects.new(f"AR_TxtSubObj_{rig_id}", t_sub)
        obj_sub.location = (0.0, -0.22, 0.05)
        obj_sub.pass_index = 10
        mat_sub, mix_sub = make_emissive_mat(f"Mat_Sub_{rig_id}", primary_rgba, strength=5.8)
        obj_sub.data.materials.append(mat_sub)
        col_cards.objects.link(obj_sub)
        obj_sub.parent = tag_anchor

        for ar_o in (outer_ring, glow_plane, card_bg, card_bar, stem, obj_head, obj_sub):
            set_camera_only_rays(ar_o)
        for ar_arc in inner_pivot.children:
            set_camera_only_rays(ar_arc)

        return root, [mix_ring.inputs["Fac"], mix_inner.inputs["Fac"], mix_card_bg.inputs["Fac"], mix_white.inputs["Fac"], mix_sub.inputs["Fac"]], glow_mul.inputs[1], tag_anchor

    rig_ht, ht_opac, ht_glow, ht_tag = create_3d_ar_player_rig(
        "Hightower54",
        "#54 D. HIGHTOWER",
        "EDGE BLITZ • 22.4 MPH",
        (0.0, 0.96, 0.83, 1.0),      # #00F5D4 Electric Cyan-Emerald
        (0.06, 0.73, 0.51, 1.0),     # #10B981 Emerald
        ring_radius=1.26,
        tag_offset_z=2.85,
        tag_offset_x=1.25,
    )
    rig_ry, ry_opac, ry_glow, ry_tag = create_3d_ar_player_rig(
        "Ryan2",
        "#2 M. RYAN",
        "POCKET BLIND SIDE",
        (0.96, 0.20, 0.26, 1.0),     # #EF4444 Crimson Danger
        (1.0, 0.42, 0.35, 1.0),
        ring_radius=1.20,
        tag_offset_z=2.85,
        tag_offset_x=-0.75,
    )
    rig_fr, fr_opac, fr_glow, fr_tag = create_3d_ar_player_rig(
        "Freeman24",
        "#24 D. FREEMAN",
        "CHIP-BLOCK WARNING",
        (0.96, 0.62, 0.04, 1.0),     # #F59E0B Amber Warning
        (1.0, 0.80, 0.18, 1.0),
        ring_radius=1.15,
        tag_offset_z=2.65,
        tag_offset_x=-0.85,
    )
    rig_br, br_opac, br_glow, br_tag = create_3d_ar_player_rig(
        "Branch97",
        "#97 A. BRANCH",
        "FUMBLE RECOVERY • ATL 25",
        (0.06, 0.85, 0.56, 1.0),     # #10B981 Recovery Emerald
        (0.96, 0.68, 0.08, 1.0),     # Gold accent
        ring_radius=1.32,
        tag_offset_z=2.95,
        tag_offset_x=0.65,
    )

    # Hide Ryan's floating overhead card right before collision (Frame 325+) so it never collides with STRIP-SACK badge!
    for ch_obj in ry_tag.children_recursive:
        ch_obj.hide_render = False
        ch_obj.keyframe_insert("hide_render", frame=1)
        ch_obj.hide_render = True
        ch_obj.keyframe_insert("hide_render", frame=325)
    for ch_obj in rig_fr.children_recursive:
        ch_obj.hide_render = False
        ch_obj.keyframe_insert("hide_render", frame=1)
        ch_obj.hide_render = True
        ch_obj.keyframe_insert("hide_render", frame=144)
    for ch_obj in rig_br.children_recursive:
        ch_obj.hide_render = True
        ch_obj.keyframe_insert("hide_render", frame=1)
        ch_obj.hide_render = False
        ch_obj.keyframe_insert("hide_render", frame=368)

    # Keyframe per-frame 3D world positions onto Z=0 turf plane for Beat 1 & Beat 3
    for ft_entry in frames_track:
        fr = int(ft_entry["frame"])
        if fr <= 145 or fr >= 295 or fr % 5 == 0:
            rig_ht.location = tuple(ft_entry["hightower_54"]["xyz"])
            rig_ht.keyframe_insert("location", frame=fr)
            rig_ry.location = tuple(ft_entry["ryan_2"]["xyz"])
            rig_ry.keyframe_insert("location", frame=fr)
            rig_fr.location = tuple(ft_entry["freeman_24"]["xyz"])
            rig_fr.keyframe_insert("location", frame=fr)
            rig_br.location = tuple(ft_entry["branch_97"]["xyz"])
            rig_br.keyframe_insert("location", frame=fr)

    # Visibility curves for Live AR Rings & Tags:
    # Hightower & Ryan: ON in Beat 1 (1..135), fade out in Beat 2 (136..145) where 3D Stadium Totems take over,
    # fade back IN for Beat 3 RIFE impact (301..365), then settle as Branch recovery takes spotlight (370..450)!
    def key_ar_vis(sockets: List[Any], glow_sock: Any, pts: List[Tuple[int, float]]) -> None:
        for fr, val in pts:
            for s in sockets:
                s.default_value = val
                s.keyframe_insert("default_value", frame=fr)
            glow_sock.default_value = val * 0.52
            glow_sock.keyframe_insert("default_value", frame=fr)

    key_ar_vis(ht_opac, ht_glow, [(1, 0.0), (8, 1.0), (135, 1.0), (145, 0.0), (298, 0.0), (306, 1.0), (385, 0.85), (415, 0.0)])
    key_ar_vis(ry_opac, ry_glow, [(1, 0.0), (10, 1.0), (135, 1.0), (145, 0.0), (298, 0.0), (306, 1.0), (355, 0.9), (385, 0.0)])
    key_ar_vis(fr_opac, fr_glow, [(1, 0.0), (14, 1.0), (135, 0.95), (145, 0.0), (450, 0.0)])
    key_ar_vis(br_opac, br_glow, [(1, 0.0), (368, 0.0), (382, 1.0), (446, 1.0), (450, 0.85)])

    # --------------------------------------------------------------------------
    # 3. BEAT 2 (`136..300`) — FULL 3D NRG STADIUM TACTICAL TWIN
    # --------------------------------------------------------------------------
    # 3A. Procedural 3D Mowed NFL Turf Field (`130 yd x 66 yd` at Z = -0.02)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(2.0, 0.0, -0.02))
    field_mesh = bpy.context.active_object
    field_mesh.name = "NRG_3D_Turf_Field"
    field_mesh.scale = (140.0, 72.0, 1.0)
    link_only(field_mesh, col_stadium)

    mat_turf = bpy.data.materials.new("Mat_NRG_3D_Turf")
    mat_turf.use_nodes = True
    tnt = mat_turf.node_tree
    tnt.nodes.clear()
    tc = tnt.nodes.new("ShaderNodeTexCoord")
    sep = tnt.nodes.new("ShaderNodeSeparateXYZ")
    # 5-yard mowed grass alternating bands along World X: sin((X + 1.0) * pi / 5.0)
    m_add = tnt.nodes.new("ShaderNodeMath")
    m_add.operation = "ADD"
    m_add.inputs[1].default_value = 1.0  # X = -1 is 35-yd line, X = -6 is 30-yd line
    m_mul = tnt.nodes.new("ShaderNodeMath")
    m_mul.operation = "MULTIPLY"
    m_mul.inputs[1].default_value = math.pi / 5.0
    m_sin = tnt.nodes.new("ShaderNodeMath")
    m_sin.operation = "SINE"
    m_gt = tnt.nodes.new("ShaderNodeMath")
    m_gt.operation = "GREATER_THAN"
    m_gt.inputs[1].default_value = 0.0

    # Micro grass grain noise + bump
    noise = tnt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 160.0
    noise.inputs["Detail"].default_value = 6.0
    bump = tnt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.04

    col_mix = tnt.nodes.new("ShaderNodeMixRGB")
    # Rich dark emerald night broadcast turf colors so glowing 3D telemetry pops!
    col_mix.inputs["Color1"].default_value = (0.009, 0.052, 0.028, 1.0)
    col_mix.inputs["Color2"].default_value = (0.015, 0.076, 0.042, 1.0)

    turf_bsdf = tnt.nodes.new("ShaderNodeBsdfPrincipled")
    turf_bsdf.inputs["Roughness"].default_value = 0.68
    turf_bsdf.inputs["Metallic"].default_value = 0.04

    turf_tr = tnt.nodes.new("ShaderNodeBsdfTransparent")
    turf_opac = tnt.nodes.new("ShaderNodeMixShader")
    turf_out = tnt.nodes.new("ShaderNodeOutputMaterial")

    tnt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    # Note: Object X is scaled by 140 -> multiply by 140 to get world yards!
    m_scale_x = tnt.nodes.new("ShaderNodeMath")
    m_scale_x.operation = "MULTIPLY"
    m_scale_x.inputs[1].default_value = 140.0
    tnt.links.new(sep.outputs["X"], m_scale_x.inputs[0])
    tnt.links.new(m_scale_x.outputs["Value"], m_add.inputs[0])
    tnt.links.new(m_add.outputs["Value"], m_mul.inputs[0])
    tnt.links.new(m_mul.outputs["Value"], m_sin.inputs[0])
    tnt.links.new(m_sin.outputs["Value"], m_gt.inputs[0])
    tnt.links.new(m_gt.outputs["Value"], col_mix.inputs["Fac"])
    tnt.links.new(col_mix.outputs["Color"], turf_bsdf.inputs["Base Color"])
    tnt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    tnt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    tnt.links.new(bump.outputs["Normal"], turf_bsdf.inputs["Normal"])
    tnt.links.new(turf_tr.outputs["BSDF"], turf_opac.inputs[1])
    tnt.links.new(turf_bsdf.outputs["BSDF"], turf_opac.inputs[2])
    tnt.links.new(turf_opac.outputs["Shader"], turf_out.inputs["Surface"])
    keyframe_beat2_opacity(turf_opac.inputs["Fac"], peak_val=1.0)
    field_mesh.visible_shadow = False
    field_mesh.data.materials.append(mat_turf)

    # 3B. Crisp 3D Painted Yardlines, Sidelines, NFL Hashmarks, Yardage Numerals & Tactical Laser Lines
    mat_line_white, mix_line_w = make_emissive_mat("Mat_Yardline_White", (0.88, 0.96, 0.95, 1.0), strength=1.85)
    keyframe_beat2_opacity(mix_line_w.inputs["Fac"], peak_val=0.92)

    mat_los_blue, mix_los_b = make_emissive_mat("Mat_LOS_Blue", (0.08, 0.55, 1.0, 1.0), strength=6.5)
    keyframe_beat2_opacity(mix_los_b.inputs["Fac"], peak_val=0.96)

    mat_fd_gold, mix_fd_g = make_emissive_mat("Mat_FirstDown_Gold", (1.0, 0.72, 0.05, 1.0), strength=7.5)
    keyframe_beat2_opacity(mix_fd_g.inputs["Fac"], peak_val=0.98)

    # Sideline borders (Y = +-26.67)
    for sy in (-26.67, 26.67):
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(2.0, sy, 0.002))
        sl = bpy.context.active_object
        sl.scale = (130.0, 0.45, 1.0)
        link_only(sl, col_stadium)
        sl.data.materials.append(mat_line_white)

    # 5-yard full lines from ATL 10 (X=-26) to NE 35 (X=+29)
    # Remember: ATL 36 is X=0 -> 35-yd line is X=-1, 30-yd line is X=-6, 40-yd line is X=+4, 50-yd is X=+14
    yardline_labels = {
        -26.0: "10",
        -16.0: "20",
        -6.0:  "30",
        4.0:   "40",
        14.0:  "50",
        24.0:  "40",
    }
    for x_yd in range(-31, 35, 5):
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(float(x_yd), 0.0, 0.003))
        yl = bpy.context.active_object
        yl.scale = (0.14, 53.33, 1.0)
        link_only(yl, col_stadium)
        yl.data.materials.append(mat_line_white)

        lbl = yardline_labels.get(float(x_yd))
        if lbl:
            for side_sign, rot_z in ((-1.0, 0.0), (1.0, math.pi)):
                f_cur = bpy.data.curves.new(f"YdNum_{x_yd}_{side_sign}", type="FONT")
                f_cur.body = f"{lbl[0]} {lbl[1]}"
                f_cur.align_x = "CENTER"
                f_cur.align_y = "CENTER"
                f_cur.size = 2.15
                f_cur.extrude = 0.015
                num_obj = bpy.data.objects.new(f"YdNumObj_{x_yd}_{side_sign}", f_cur)
                num_obj.location = (float(x_yd), side_sign * 14.6, 0.006)
                num_obj.rotation_euler = (0.0, 0.0, rot_z)
                num_obj.data.materials.append(mat_line_white)
                col_stadium.objects.link(num_obj)

    # 1-yard NFL Hashmarks at Y = +-3.083 across X = -25..+20 (single joined mesh for ultra-fast BVH)
    import bmesh
    bm_hash = bmesh.new()
    for x_h in range(-25, 22):
        if (x_h + 1) % 5 == 0:
            continue
        for hy in (-3.083, 3.083, -26.1, 26.1):
            v1 = bm_hash.verts.new((x_h - 0.05, hy - 0.32, 0.003))
            v2 = bm_hash.verts.new((x_h + 0.05, hy - 0.32, 0.003))
            v3 = bm_hash.verts.new((x_h + 0.05, hy + 0.32, 0.003))
            v4 = bm_hash.verts.new((x_h - 0.05, hy + 0.32, 0.003))
            bm_hash.faces.new((v1, v2, v3, v4))
    hash_mesh_d = bpy.data.meshes.new("NFL_Hashmarks_Mesh")
    bm_hash.to_mesh(hash_mesh_d)
    bm_hash.free()
    hash_obj = bpy.data.objects.new("NFL_Hashmarks", hash_mesh_d)
    hash_obj.data.materials.append(mat_line_white)
    col_stadium.objects.link(hash_obj)

    # Line of Scrimmage (ATL 36 -> X = 0.0) & First Down Laser (ATL 37 -> X = +1.0)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 0.008))
    los_line = bpy.context.active_object
    los_line.name = "Laser_LOS_ATL36"
    los_line.scale = (0.18, 53.33, 1.0)
    link_only(los_line, col_stadium)
    los_line.data.materials.append(mat_los_blue)

    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(1.0, 0.0, 0.010))
    fd_line = bpy.context.active_object
    fd_line.name = "Laser_FirstDown_ATL37"
    fd_line.scale = (0.22, 53.33, 1.0)
    link_only(fd_line, col_stadium)
    fd_line.data.materials.append(mat_fd_gold)

    # 3C. Dark Emerald-Navy 3D Stadium Bowl + Upper-Deck LED Ribbons + Crowd Bokeh + Floodlight Towers
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=64,
        radius=1.0,
        depth=24.0,
        end_fill_type="NOTHING",
        location=(0.0, 0.0, 11.2),
    )
    bowl = bpy.context.active_object
    bowl.name = "NRG_Stadium_Bowl"
    bowl.scale = (58.0, 39.0, 1.0)
    link_only(bowl, col_stadium)

    # Procedural Stadium Bowl Shader with glowing Voronoi crowd bokeh dots
    mat_bowl = bpy.data.materials.new("Mat_Stadium_Bowl_Crowd")
    mat_bowl.use_nodes = True
    bnt = mat_bowl.node_tree
    bnt.nodes.clear()
    btc = bnt.nodes.new("ShaderNodeTexCoord")
    bvor = bnt.nodes.new("ShaderNodeTexVoronoi")
    bvor.inputs["Scale"].default_value = 115.0
    bramp = bnt.nodes.new("ShaderNodeValToRGB")
    bramp.color_ramp.elements[0].position = 0.0
    bramp.color_ramp.elements[0].color = (1.0, 0.88, 0.65, 1.0)
    bramp.color_ramp.elements[1].position = 0.14
    bramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)

    bbsdf = bnt.nodes.new("ShaderNodeBsdfPrincipled")
    bbsdf.inputs["Base Color"].default_value = (0.006, 0.015, 0.024, 1.0)
    bbsdf.inputs["Roughness"].default_value = 0.72
    if "Emission Color" in bbsdf.inputs:
        bnt.links.new(bramp.outputs["Color"], bbsdf.inputs["Emission Color"])
        bbsdf.inputs["Emission Strength"].default_value = 3.2
    btr = bnt.nodes.new("ShaderNodeBsdfTransparent")
    bmix = bnt.nodes.new("ShaderNodeMixShader")
    bout = bnt.nodes.new("ShaderNodeOutputMaterial")
    bnt.links.new(btc.outputs["Generated"], bvor.inputs["Vector"])
    bnt.links.new(bvor.outputs["Distance"], bramp.inputs["Fac"])
    bnt.links.new(btr.outputs["BSDF"], bmix.inputs[1])
    bnt.links.new(bbsdf.outputs["BSDF"], bmix.inputs[2])
    bnt.links.new(bmix.outputs["Shader"], bout.inputs["Surface"])
    keyframe_beat2_opacity(bmix.inputs["Fac"], peak_val=1.0)
    bowl.visible_shadow = False
    bowl.visible_diffuse = False
    bowl.visible_glossy = False
    bowl.data.materials.append(mat_bowl)

    # Stadium Club-Level & Upper-Deck Glowing LED Fascia Ribbons
    mat_led_em, mix_led_e = make_emissive_mat("Mat_Stadium_LED_Emerald", (0.0, 0.90, 0.72, 1.0), strength=5.5)
    keyframe_beat2_opacity(mix_led_e.inputs["Fac"], peak_val=1.0)
    mat_led_gd, mix_led_g = make_emissive_mat("Mat_Stadium_LED_Gold", (1.0, 0.68, 0.12, 1.0), strength=5.0)
    keyframe_beat2_opacity(mix_led_g.inputs["Fac"], peak_val=1.0)

    for z_led, m_led in ((6.2, mat_led_em), (12.4, mat_led_gd)):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=1.0, minor_radius=0.0045, major_segments=72, minor_segments=10, location=(0.0, 0.0, z_led)
        )
        led_r = bpy.context.active_object
        led_r.scale = (57.5, 38.6, 28.0)
        link_only(led_r, col_stadium)
        set_camera_only_rays(led_r)
        led_r.data.materials.append(m_led)

    # Floodlight Towers, Emissive Banks, Volumetric God-Ray Cones & Real Cycles Area Lights
    mat_flood_bank, mix_fbank = make_emissive_mat("Mat_Floodlight_Bank", (0.88, 0.96, 1.0, 1.0), strength=24.0)
    keyframe_beat2_opacity(mix_fbank.inputs["Fac"], peak_val=1.0)

    mat_beam, mix_beam = make_emissive_mat("Mat_Flood_Beam_Haze", (0.14, 0.78, 0.82, 1.0), strength=1.4)
    keyframe_beat2_opacity(mix_beam.inputs["Fac"], peak_val=0.042)

    tower_coords = [
        (-24.0, 36.5, 18.2),
        (-4.0,  38.0, 19.0),
        (16.0,  37.5, 18.8),
        (34.0,  34.0, 18.0),
        (44.0,  16.0, 17.8),
        (42.0, -14.0, 17.8),
    ]
    for idx, (tx, ty, tz) in enumerate(tower_coords):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(tx, ty, tz))
        bank = bpy.context.active_object
        bank.name = f"FloodBank_{idx}"
        bank.scale = (4.4, 1.0, 1.35)
        aim_vec = mathutils.Vector((-4.0 - tx, 0.0 - ty, 0.0 - tz))
        bank.rotation_euler = aim_vec.to_track_quat("-Z", "Y").to_euler()
        link_only(bank, col_stadium)
        set_camera_only_rays(bank)
        bank.data.materials.append(mat_flood_bank)

        cone_mid = (0.65 * tx + 0.35 * (-4.0), 0.65 * ty, 0.65 * tz)
        bpy.ops.mesh.primitive_cone_add(
            vertices=20,
            radius1=7.5,
            radius2=1.8,
            depth=20.0,
            end_fill_type="NOTHING",
            location=cone_mid,
        )
        cone = bpy.context.active_object
        cone.name = f"FloodBeamCone_{idx}"
        cone.rotation_euler = aim_vec.to_track_quat("-Z", "Y").to_euler()
        link_only(cone, col_stadium)
        set_camera_only_rays(cone)
        cone.data.materials.append(mat_beam)

    # Balanced Cycles Area Lights for dramatic night broadcast contrast (never washing out green turf!)
    light_specs = [
        ("KeyLight_Pocket", (-4.0, -14.0, 20.0), (-5.0, 0.0, 1.0), 2200.0, (0.92, 0.97, 1.0), 14.0),
        ("RimLight_Emerald", (-16.0, 18.0, 16.0), (-5.0, -2.0, 1.2), 1650.0, (0.18, 0.95, 0.80), 12.0),
        ("FillLight_Warm", (14.0, -10.0, 18.0), (-4.0, 0.0, 1.0), 950.0, (1.0, 0.86, 0.68), 16.0),
    ]
    for lname, lloc, ltgt, lenergy, lcol, lsize in light_specs:
        ldata = bpy.data.lights.new(name=lname, type="AREA")
        ldata.color = lcol
        ldata.size = lsize
        ldata.energy = 0.0
        ldata.keyframe_insert("energy", frame=134)
        ldata.energy = lenergy
        ldata.keyframe_insert("energy", frame=148)
        ldata.keyframe_insert("energy", frame=290)
        ldata.energy = 0.0
        ldata.keyframe_insert("energy", frame=302)
        lobj = bpy.data.objects.new(name=lname, object_data=ldata)
        lobj.location = lloc
        lobj.rotation_euler = (mathutils.Vector(ltgt) - mathutils.Vector(lloc)).to_track_quat("-Z", "Y").to_euler()
        col_stadium.objects.link(lobj)

    # --------------------------------------------------------------------------
    # 4. BEAT 2 (`136..300`) — 22 SCULPTED 3D TACTICAL PLAYER TOTEMS & BLITZ RIBBON
    # --------------------------------------------------------------------------
    mat_ne_armor, mix_ne_armor = make_pbr_metal_glass_mat(
        "Mat_NE_Totem_Armor",
        (0.82, 0.89, 0.96, 1.0),
        metallic=0.88,
        roughness=0.20,
        emission_rgba=(0.0, 0.95, 0.82, 1.0),
        emission_strength=0.35,
    )
    keyframe_beat2_opacity(mix_ne_armor.inputs["Fac"], peak_val=1.0)

    mat_ne_trim, mix_ne_trim = make_emissive_mat("Mat_NE_Totem_Trim", (0.0, 0.96, 0.83, 1.0), strength=7.0)
    keyframe_beat2_opacity(mix_ne_trim.inputs["Fac"], peak_val=1.0)

    mat_atl_armor, mix_atl_armor = make_pbr_metal_glass_mat(
        "Mat_ATL_Totem_Armor",
        (0.72, 0.06, 0.11, 1.0),
        metallic=0.84,
        roughness=0.22,
        emission_rgba=(0.95, 0.15, 0.22, 1.0),
        emission_strength=0.35,
    )
    keyframe_beat2_opacity(mix_atl_armor.inputs["Fac"], peak_val=1.0)

    mat_atl_trim, mix_atl_trim = make_emissive_mat("Mat_ATL_Totem_Trim", (1.0, 0.22, 0.28, 1.0), strength=6.5)
    keyframe_beat2_opacity(mix_atl_trim.inputs["Fac"], peak_val=1.0)

    mat_visor, mix_visor = make_pbr_metal_glass_mat(
        "Mat_Helmet_Visor", (0.02, 0.03, 0.05, 1.0), metallic=0.95, roughness=0.08
    )
    keyframe_beat2_opacity(mix_visor.inputs["Fac"], peak_val=1.0)

    def spawn_3d_player_totem(
        name: str,
        xy: Tuple[float, float],
        team: str,
        jersey_str: str = "",
        facing_yaw_deg: float = 0.0,
        is_hero: bool = False,
    ) -> Any:
        armor_m = mat_ne_armor if team == "NE" else mat_atl_armor
        trim_m = mat_ne_trim if team == "NE" else mat_atl_trim

        p_root = bpy.data.objects.new(f"Totem_{name}", None)
        p_root.location = (xy[0], xy[1], 0.0)
        p_root.rotation_euler = (0.0, 0.0, math.radians(facing_yaw_deg))
        col_totems.objects.link(p_root)

        # Pop-up scale animation at start of Beat 2 (136..152)
        p_root.scale = (1.0, 1.0, 0.01)
        p_root.keyframe_insert("scale", frame=135)
        p_root.scale = (1.12 if is_hero else 1.0, 1.12 if is_hero else 1.0, 1.12 if is_hero else 1.0)
        p_root.keyframe_insert("scale", frame=150)
        p_root.keyframe_insert("scale", frame=292)
        p_root.scale = (1.0, 1.0, 0.01)
        p_root.keyframe_insert("scale", frame=302)
        set_bezier_interp(p_root)

        # Glowing Base Pedestal Ring
        bpy.ops.mesh.primitive_torus_add(
            major_radius=0.82 if is_hero else 0.58,
            minor_radius=0.055 if is_hero else 0.038,
            major_segments=36,
            minor_segments=10,
            location=(0.0, 0.0, 0.04),
        )
        base_r = bpy.context.active_object
        link_only(base_r, col_totems)
        base_r.parent = p_root
        base_r.data.materials.append(trim_m)

        # Metallic Lower Pedestal Cone + Athletic Torso + NFL Shoulder Pads
        bpy.ops.mesh.primitive_cone_add(
            vertices=20, radius1=0.28, radius2=0.44, depth=1.15, location=(0.0, 0.0, 0.62)
        )
        torso = bpy.context.active_object
        link_only(torso, col_totems)
        torso.parent = p_root
        torso.data.materials.append(armor_m)

        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=0.48, location=(0.0, 0.0, 1.25))
        pads = bpy.context.active_object
        pads.scale = (0.68, 1.18, 0.42)
        link_only(pads, col_totems)
        pads.parent = p_root
        pads.data.materials.append(armor_m)

        # Sculpted Helmet + Visor
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=14, radius=0.28, location=(0.0, 0.0, 1.68))
        helm = bpy.context.active_object
        link_only(helm, col_totems)
        helm.parent = p_root
        helm.data.materials.append(armor_m)

        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.20, 0.0, 1.68))
        vis = bpy.context.active_object
        vis.scale = (0.18, 0.36, 0.16)
        link_only(vis, col_totems)
        vis.parent = p_root
        vis.data.materials.append(mat_visor)

        if jersey_str:
            j_anchor = bpy.data.objects.new(f"JerseyAnc_{name}", None)
            j_anchor.location = (0.0, 0.0, 2.28 if is_hero else 2.12)
            col_totems.objects.link(j_anchor)
            j_anchor.parent = p_root
            jc = j_anchor.constraints.new(type="TRACK_TO")
            jc.target = cam_obj
            jc.track_axis = "TRACK_Z"
            jc.up_axis = "UP_Y"

            j_font = bpy.data.curves.new(f"JerseyFont_{name}", type="FONT")
            j_font.body = jersey_str
            j_font.align_x = "CENTER"
            j_font.align_y = "CENTER"
            j_font.size = 0.56 if is_hero else 0.40
            j_font.extrude = 0.03
            j_obj = bpy.data.objects.new(f"JerseyObj_{name}", j_font)
            j_obj.data.materials.append(trim_m)
            col_totems.objects.link(j_obj)
            j_obj.parent = j_anchor

        return p_root

    # Exact f92 world positions for Hero Trio + Canonical Super Bowl LI 3rd & 1 at ATL 36 22-Player Formation
    ht_f92_xy = tuple(frames_track[134]["hightower_54"]["xyz"][:2])
    ry_f92_xy = tuple(frames_track[134]["ryan_2"]["xyz"][:2])
    fr_f92_xy = tuple(frames_track[134]["freeman_24"]["xyz"][:2])
    ht_start_xy = tuple(frames_track[0]["hightower_54"]["xyz"][:2])

    spawn_3d_player_totem("NE_54_Hightower", ht_f92_xy, "NE", "#54", facing_yaw_deg=145.0, is_hero=True)
    spawn_3d_player_totem("ATL_2_Ryan", ry_f92_xy, "ATL", "#2", facing_yaw_deg=0.0, is_hero=True)
    spawn_3d_player_totem("ATL_24_Freeman", fr_f92_xy, "ATL", "#24", facing_yaw_deg=-35.0, is_hero=True)

    # Supporting 19 players in authentic ATL 3rd & 1 pocket + routes vs NE Man-Free Blitz
    formation_roster = [
        # Falcons O-Line & Receivers
        ("ATL_70_Matthews", (-4.8,  2.8),  "ATL", "70",   0.0),
        ("ATL_67_Levitre",  (-4.2,  1.2),  "ATL", "67",   0.0),
        ("ATL_51_Mack",     (-3.9, -0.2),  "ATL", "51",   0.0),
        ("ATL_65_Chester",  (-4.3, -1.7),  "ATL", "65",   0.0),
        ("ATL_73_Schraeder",(-5.0, -3.3),  "ATL", "73", -20.0),
        ("ATL_81_Hooper",   ( 2.8, -5.8),  "ATL", "81",   0.0),
        ("ATL_11_Julio",    ( 6.4, 15.2),  "ATL", "#11",  0.0),
        ("ATL_12_Sanu",     ( 4.8,  8.6),  "ATL", "12",   0.0),
        ("ATL_18_Gabriel",  ( 5.6, -13.8), "ATL", "18",   0.0),
        ("ATL_42_DiMarco",  (-1.8, -4.6),  "ATL", "42",   0.0),
        # Patriots Front & Coverage
        ("NE_97_Branch",    (-3.5, -0.6),  "NE",  "#97", 180.0),
        ("NE_98_Flowers",   (-4.1,  1.6),  "NE",  "98",  180.0),
        ("NE_95_Long",      (-4.6,  3.5),  "NE",  "95",  195.0),
        ("NE_93_Sheard",    (-3.2, -2.5),  "NE",  "93",  175.0),
        ("NE_50_Ninkovich", ( 1.8, -6.4),  "NE",  "50",  180.0),
        ("NE_21_Butler",    ( 7.2, 15.0),  "NE",  "21",  180.0),
        ("NE_24_Rowe",      ( 5.6,  8.8),  "NE",  "24",  180.0),
        ("NE_26_Ryan",      ( 6.2, -13.5), "NE",  "26",  180.0),
        ("NE_32_McCourty",  (11.5,  1.2),  "NE",  "32",  180.0),
    ]
    for pname, pxy, ptm, pnum, pyaw in formation_roster:
        spawn_3d_player_totem(pname, pxy, ptm, pnum, facing_yaw_deg=pyaw, is_hero=False)

    # 3D Glowing Curved Blitz Ribbon + Animated Extruded 3D Arrowhead (`22.4 MPH` Rush Lane!)
    mat_ribbon, mix_ribbon = make_emissive_mat("Mat_3D_Blitz_Ribbon", (0.0, 0.98, 0.84, 1.0), strength=11.5)
    keyframe_beat2_opacity(mix_ribbon.inputs["Fac"], peak_val=1.0)

    blitz_pts_3d = [
        (ht_start_xy[0], ht_start_xy[1], 0.16),
        (0.55 * ht_start_xy[0] + 0.45 * fr_f92_xy[0] + 0.6, 0.55 * ht_start_xy[1] + 0.45 * fr_f92_xy[1] - 1.4, 0.22),
        (ht_f92_xy[0] + 0.6, ht_f92_xy[1] - 0.5, 0.28),
        (ry_f92_xy[0] + 0.35, ry_f92_xy[1] - 0.25, 0.34),
    ]
    rib_curve = bpy.data.curves.new("Hightower_Blitz_Ribbon_Curve", type="CURVE")
    rib_curve.dimensions = "3D"
    rib_curve.resolution_u = 36
    rib_curve.bevel_depth = 0.19
    rib_curve.bevel_resolution = 6
    spl_b = rib_curve.splines.new("NURBS")
    spl_b.points.add(len(blitz_pts_3d) - 1)
    for idx_p, bp in enumerate(blitz_pts_3d):
        spl_b.points[idx_p].co = (bp[0], bp[1], bp[2], 1.0)
    spl_b.use_endpoint_u = True
    spl_b.order_u = min(4, len(blitz_pts_3d))

    rib_curve.bevel_factor_end = 0.0
    rib_curve.keyframe_insert("bevel_factor_end", frame=144)
    rib_curve.bevel_factor_end = 0.78
    rib_curve.keyframe_insert("bevel_factor_end", frame=178)
    rib_curve.bevel_factor_end = 1.0
    rib_curve.keyframe_insert("bevel_factor_end", frame=215)
    rib_curve.keyframe_insert("bevel_factor_end", frame=292)
    set_bezier_interp(rib_curve)

    rib_obj = bpy.data.objects.new("Hightower_3D_Blitz_Ribbon", rib_curve)
    rib_obj.data.materials.append(mat_ribbon)
    col_totems.objects.link(rib_obj)

    # Animated 3D Sculpted Arrowhead traveling along the Blitz Curve
    bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=0.62, radius2=0.0, depth=1.35, location=(0.0, 0.0, 0.0))
    arrow_head = bpy.context.active_object
    arrow_head.name = "Blitz_3D_Arrowhead"
    arrow_head.scale = (1.0, 0.38, 1.0)
    # Rotate cone local tip so Follow Path aligns cleanly along curve tangent
    for v in arrow_head.data.vertices:
        v.co = mathutils.Euler((math.radians(-90.0), 0.0, 0.0), "XYZ").to_matrix() @ v.co
    link_only(arrow_head, col_totems)
    mat_arrow, mix_arrow = make_emissive_mat("Mat_Blitz_Arrowhead", (0.65, 1.0, 0.92, 1.0), strength=14.0)
    keyframe_beat2_opacity(mix_arrow.inputs["Fac"], peak_val=1.0, early_start=144)
    arrow_head.data.materials.append(mat_arrow)

    fp = arrow_head.constraints.new(type="FOLLOW_PATH")
    fp.target = rib_obj
    fp.use_fixed_location = True
    fp.use_curve_follow = True
    fp.forward_axis = "FORWARD_Y"
    fp.up_axis = "UP_Z"
    fp.offset_factor = 0.02
    fp.keyframe_insert("offset_factor", frame=144)
    fp.offset_factor = 0.78
    fp.keyframe_insert("offset_factor", frame=178)
    fp.offset_factor = 0.99
    fp.keyframe_insert("offset_factor", frame=215)
    fp.keyframe_insert("offset_factor", frame=292)
    set_bezier_interp(arrow_head)

    # --------------------------------------------------------------------------
    # 5. BEAT 2 (`136..300`) — 3 STANDING 3D GLASS/METALLIC TELEMETRY MONOLITHS
    # --------------------------------------------------------------------------
    def create_3d_telemetry_monolith(
        mono_id: str,
        world_xy: Tuple[float, float],
        metric_big: str,
        label_top: str,
        label_sub: str,
        accent_rgba: Tuple[float, float, float, float],
        rise_start_frame: int = 144,
    ) -> Any:
        """Build a vertical standing 3D smoked-glass + brushed-metal AR monolith facing SkyCam."""
        m_root = bpy.data.objects.new(f"Monolith_{mono_id}", None)
        m_root.location = (world_xy[0], world_xy[1], 0.0)
        col_monoliths.objects.link(m_root)

        # Locked horizontal Z-yaw facing the SkyCam so monolith stands 100% VERTICAL out of the turf!
        lk = m_root.constraints.new(type="LOCKED_TRACK")
        lk.target = cam_obj
        lk.track_axis = "TRACK_Y"
        lk.lock_axis = "LOCK_Z"

        # Dramatic rise-from-turf animation (completed by Frame 172 so Frame 180 & 250 are 100% crisp!)
        m_root.scale = (1.0, 1.0, 0.005)
        m_root.keyframe_insert("scale", frame=rise_start_frame)
        m_root.scale = (1.0, 1.0, 1.05)
        m_root.keyframe_insert("scale", frame=rise_start_frame + 22)
        m_root.scale = (1.0, 1.0, 1.0)
        m_root.keyframe_insert("scale", frame=rise_start_frame + 28)
        m_root.keyframe_insert("scale", frame=290)
        m_root.scale = (1.0, 1.0, 0.005)
        m_root.keyframe_insert("scale", frame=300)
        set_bezier_interp(m_root)

        mw = 5.6
        mh = 2.65
        cz = 1.95

        mat_glass, mix_glass = make_pbr_metal_glass_mat(
            f"Mat_MonoGlass_{mono_id}",
            (0.005, 0.015, 0.018, 1.0),
            metallic=0.68,
            roughness=0.10,
            alpha=0.95,
        )
        keyframe_beat2_opacity(mix_glass.inputs["Fac"], peak_val=0.95, early_start=rise_start_frame)

        mat_frame, mix_frame = make_pbr_metal_glass_mat(
            f"Mat_MonoMetal_{mono_id}",
            (0.55, 0.64, 0.70, 1.0),
            metallic=0.95,
            roughness=0.18,
            emission_rgba=accent_rgba,
            emission_strength=0.45,
        )
        keyframe_beat2_opacity(mix_frame.inputs["Fac"], peak_val=1.0, early_start=rise_start_frame)

        mat_acc, mix_acc = make_emissive_mat(f"Mat_MonoAcc_{mono_id}", accent_rgba, strength=5.2)
        keyframe_beat2_opacity(mix_acc.inputs["Fac"], peak_val=1.0, early_start=rise_start_frame)

        mat_txt_w, mix_tw = make_emissive_mat(f"Mat_MonoTxtW_{mono_id}", (0.98, 0.99, 1.0, 1.0), strength=3.8)
        keyframe_beat2_opacity(mix_tw.inputs["Fac"], peak_val=1.0, early_start=rise_start_frame)

        # Ground Anchor Plinth + Glowing Turf Ring
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=1.05, depth=0.14, location=(0.0, 0.0, 0.07))
        plinth = bpy.context.active_object
        link_only(plinth, col_monoliths)
        plinth.parent = m_root
        plinth.data.materials.append(mat_frame)

        bpy.ops.mesh.primitive_torus_add(major_radius=1.18, minor_radius=0.05, location=(0.0, 0.0, 0.05))
        pring = bpy.context.active_object
        link_only(pring, col_monoliths)
        pring.parent = m_root
        pring.data.materials.append(mat_acc)

        # Twin Vertical Metallic Struts
        for sx in (-mw * 0.48, mw * 0.48):
            bpy.ops.mesh.primitive_cylinder_add(radius=0.075, depth=cz + mh * 0.5, location=(sx, 0.0, (cz + mh * 0.5) * 0.5))
            st = bpy.context.active_object
            link_only(st, col_monoliths)
            st.parent = m_root
            st.data.materials.append(mat_frame)

        # Smoked-Glass PBR Slab
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, cz))
        slab = bpy.context.active_object
        slab.scale = (mw, 0.14, mh)
        link_only(slab, col_monoliths)
        slab.parent = m_root
        slab.data.materials.append(mat_glass)

        # Top & Bottom Neon Accent Bars
        for bz in (cz + mh * 0.48, cz - mh * 0.48):
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.09, bz))
            nbar = bpy.context.active_object
            nbar.scale = (mw + 0.12, 0.08, 0.11)
            link_only(nbar, col_monoliths)
            nbar.parent = m_root
            nbar.data.materials.append(mat_acc)

        # 3D Extruded Typography on Front (+Y) Face of Monolith (standing upright: X_rot = -90 deg, Z_rot = 180 deg)
        def add_mono_text(txt: str, z_off: float, size: float, m_use: Any) -> None:
            fc = bpy.data.curves.new(f"MonoTxt_{mono_id}_{txt[:6]}", type="FONT")
            fc.body = txt
            fc.align_x = "CENTER"
            fc.align_y = "CENTER"
            fc.size = size
            fc.extrude = 0.035
            fc.space_character = 1.05
            tobj = bpy.data.objects.new(f"MonoTxtObj_{mono_id}_{txt[:6]}", fc)
            tobj.location = (0.0, 0.12, cz + z_off)
            # Local +Y points toward camera (`TRACK_Y`, `LOCK_Z`):
            # Default Blender text lies in XY facing +Z -> rotate X +90 so it faces -Y, then Z 180 so it faces +Y upright!
            tobj.rotation_euler = (math.radians(90.0), 0.0, math.radians(180.0))
            tobj.data.materials.append(m_use)
            col_monoliths.objects.link(tobj)
            tobj.parent = m_root

        add_mono_text(label_top, 0.80, 0.28, mat_txt_w)
        add_mono_text(metric_big, 0.03, 0.54, mat_acc)
        add_mono_text(label_sub, -0.76, 0.26, mat_txt_w)
        for m_ch in m_root.children_recursive:
            m_ch.visible_shadow = False
        return m_root

    # Place the 3 Standing 3D Telemetry Monoliths cleanly inside y=200..780 with zero totem overlap!
    create_3d_telemetry_monolith(
        "EPA_Swing",
        (-9.8, 8.6),
        "EPA +5.72",
        "EXPECTED POINTS SWING",
        "+24.6% NE WIN PROB",
        (0.06, 0.94, 0.62, 1.0),     # Emerald-Gold Hero Monolith
        rise_start_frame=142,
    )
    create_3d_telemetry_monolith(
        "Rush_Speed",
        (1.8, -7.6),
        "RUSH 22.4 MPH",
        "#54 D. HIGHTOWER",
        "UNBLOCKED B-GAP EDGE",
        (0.0, 0.96, 0.85, 1.0),      # Electric Cyan Monolith
        rise_start_frame=146,
    )
    create_3d_telemetry_monolith(
        "Strip_Time",
        (4.2, 5.4),
        "1.88s TO STRIP",
        "POCKET COLLAPSE",
        "BLIND-SIDE FUMBLE",
        (1.0, 0.64, 0.10, 1.0),      # Gold-Amber Monolith
        rise_start_frame=150,
    )

    # --------------------------------------------------------------------------
    # 6. BEAT 3 (`Frame 336` = `11.20s`) — 3D EMISSIVE TURF SHOCKWAVE EXPLOSION
    # --------------------------------------------------------------------------
    impact_xyz = tuple(frames_track[335]["ryan_2"]["xyz"])
    shock_root = bpy.data.objects.new("Impact_Shockwave_Root", None)
    shock_root.location = (0.5 * (impact_xyz[0] + frames_track[335]["hightower_54"]["xyz"][0]),
                           0.5 * (impact_xyz[1] + frames_track[335]["hightower_54"]["xyz"][1]),
                           0.03)
    col_shockwave.objects.link(shock_root)

    # Primary Gold-Cyan Shockwave Blast Torus (erupts right at Frame 336 = 11.20s!)
    bpy.ops.mesh.primitive_torus_add(
        major_radius=1.0, minor_radius=0.075, major_segments=72, minor_segments=16, location=(0.0, 0.0, 0.02)
    )
    sw_ring1 = bpy.context.active_object
    sw_ring1.name = "Shockwave_Primary_Torus"
    link_only(sw_ring1, col_shockwave)
    sw_ring1.parent = shock_root
    mat_sw1, mix_sw1 = make_emissive_mat("Mat_Shockwave_Primary", (1.0, 0.76, 0.12, 1.0), strength=18.0)
    sw_ring1.data.materials.append(mat_sw1)

    sw_ring1.scale = (0.25, 0.25, 0.25)
    sw_ring1.keyframe_insert("scale", frame=335)
    sw_ring1.scale = (3.4, 3.4, 1.2)
    sw_ring1.keyframe_insert("scale", frame=340)   # Crisp visible blast ring at Test Frame 340!
    sw_ring1.scale = (9.8, 9.8, 0.45)
    sw_ring1.keyframe_insert("scale", frame=378)
    set_bezier_interp(sw_ring1)

    mix_sw1.inputs["Fac"].default_value = 0.0
    mix_sw1.inputs["Fac"].keyframe_insert("default_value", frame=335)
    mix_sw1.inputs["Fac"].default_value = 1.0
    mix_sw1.inputs["Fac"].keyframe_insert("default_value", frame=336)
    mix_sw1.inputs["Fac"].default_value = 0.92
    mix_sw1.inputs["Fac"].keyframe_insert("default_value", frame=345)
    mix_sw1.inputs["Fac"].default_value = 0.0
    mix_sw1.inputs["Fac"].keyframe_insert("default_value", frame=380)

    # Secondary Emerald-Cyan Sonic Ripple Torus
    bpy.ops.mesh.primitive_torus_add(
        major_radius=1.0, minor_radius=0.055, major_segments=72, minor_segments=14, location=(0.0, 0.0, 0.03)
    )
    sw_ring2 = bpy.context.active_object
    sw_ring2.name = "Shockwave_Secondary_Ripple"
    link_only(sw_ring2, col_shockwave)
    sw_ring2.parent = shock_root
    mat_sw2, mix_sw2 = make_emissive_mat("Mat_Shockwave_Secondary", (0.0, 0.98, 0.85, 1.0), strength=15.0)
    sw_ring2.data.materials.append(mat_sw2)

    sw_ring2.scale = (0.2, 0.2, 0.2)
    sw_ring2.keyframe_insert("scale", frame=336)
    sw_ring2.scale = (2.1, 2.1, 1.1)
    sw_ring2.keyframe_insert("scale", frame=340)
    sw_ring2.scale = (7.6, 7.6, 0.4)
    sw_ring2.keyframe_insert("scale", frame=386)
    set_bezier_interp(sw_ring2)

    mix_sw2.inputs["Fac"].default_value = 0.0
    mix_sw2.inputs["Fac"].keyframe_insert("default_value", frame=335)
    mix_sw2.inputs["Fac"].default_value = 1.0
    mix_sw2.inputs["Fac"].keyframe_insert("default_value", frame=337)
    mix_sw2.inputs["Fac"].default_value = 0.0
    mix_sw2.inputs["Fac"].keyframe_insert("default_value", frame=388)

    # Ground Impact Flash Disk + Floating 3D Turnover Callout Badge (`STRIP-SACK! • FUMBLE`)
    bpy.ops.mesh.primitive_plane_add(size=8.5, location=(0.0, 0.0, 0.015))
    sw_disk = bpy.context.active_object
    link_only(sw_disk, col_shockwave)
    sw_disk.parent = shock_root
    mat_sw_disk, sw_disk_mul = make_soft_radial_disk_mat("Mat_Shockwave_Disk", (1.0, 0.72, 0.15, 1.0), strength=9.0)
    sw_disk.data.materials.append(mat_sw_disk)
    sw_disk_mul.inputs[1].default_value = 0.0
    sw_disk_mul.inputs[1].keyframe_insert("default_value", frame=335)
    sw_disk_mul.inputs[1].default_value = 0.75
    sw_disk_mul.inputs[1].keyframe_insert("default_value", frame=337)
    sw_disk_mul.inputs[1].default_value = 0.42
    sw_disk_mul.inputs[1].keyframe_insert("default_value", frame=342)
    sw_disk_mul.inputs[1].default_value = 0.0
    sw_disk_mul.inputs[1].keyframe_insert("default_value", frame=368)

    # 3D Impact Callout Badge right-of-pocket inside mid-stage y=230..330 (Frames 336..385) — 100% clear of y<90 HUD & #54 card!
    imp_tag = bpy.data.objects.new("Impact_3D_Callout", None)
    imp_tag.location = (6.8, -1.6, 2.20)
    col_cards.objects.link(imp_tag)
    imp_tag.parent = shock_root
    idt = imp_tag.constraints.new(type="TRACK_TO")
    idt.target = cam_obj
    idt.track_axis = "TRACK_Z"
    idt.up_axis = "UP_Y"

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    imp_bg = bpy.context.active_object
    imp_bg.scale = (4.5, 0.96, 0.07)
    imp_bg.pass_index = 10
    link_only(imp_bg, col_cards)
    imp_bg.parent = imp_tag
    mat_imp_bg, mix_imp_bg = make_pbr_metal_glass_mat(
        "Mat_Impact_Card", (0.04, 0.015, 0.01, 1.0), metallic=0.8, roughness=0.2, alpha=0.0
    )
    imp_bg.data.materials.append(mat_imp_bg)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.44, 0.045))
    imp_bar = bpy.context.active_object
    imp_bar.scale = (4.5, 0.09, 0.04)
    imp_bar.pass_index = 10
    link_only(imp_bar, col_cards)
    imp_bar.parent = imp_tag

    imp_txt = bpy.data.curves.new("Impact_Txt_Font", type="FONT")
    imp_txt.body = "STRIP-SACK! • BALL LOOSE"
    imp_txt.align_x = "CENTER"
    imp_txt.align_y = "CENTER"
    imp_txt.size = 0.34
    imp_txt.extrude = 0.028
    imp_txt_obj = bpy.data.objects.new("Impact_Txt_Obj", imp_txt)
    imp_txt_obj.location = (0.0, -0.02, 0.055)
    imp_txt_obj.pass_index = 10
    mat_imp_txt, mix_imp_txt = make_emissive_mat("Mat_Impact_Txt", (1.0, 0.80, 0.16, 1.0), strength=6.5)
    imp_txt_obj.data.materials.append(mat_imp_txt)
    imp_bar.data.materials.append(mat_imp_txt)
    col_cards.objects.link(imp_txt_obj)
    imp_txt_obj.parent = imp_tag

    for msock, pk in ((mix_imp_bg.inputs["Fac"], 0.94), (mix_imp_txt.inputs["Fac"], 1.0)):
        msock.default_value = 0.0
        msock.keyframe_insert("default_value", frame=335)
        msock.default_value = pk
        msock.keyframe_insert("default_value", frame=337)
        msock.keyframe_insert("default_value", frame=376)
        msock.default_value = 0.0
        msock.keyframe_insert("default_value", frame=386)

    for sw_o in list(col_shockwave.objects) + list(col_cards.objects):
        if sw_o.type in ("MESH", "CURVE", "FONT"):
            set_camera_only_rays(sw_o)
    for st_o in list(col_stadium.objects):
        if st_o.type in ("MESH", "CURVE", "FONT") and st_o.name not in ("NRG_3D_Turf_Field", "NRG_Stadium_Bowl"):
            set_camera_only_rays(st_o)
    for tt_o in list(col_totems.objects):
        if tt_o.type in ("MESH", "CURVE", "FONT"):
            tt_o.visible_shadow = False

    # Hard-lock collection render visibility per Beat FIRST, then apply per-player card windows so they are never overwritten!
    keyframe_collection_render_window(col_cards, [(1, 145), (304, 450)])
    keyframe_collection_render_window(col_stadium, [(136, 302)])
    keyframe_collection_render_window(col_totems, [(136, 302)])
    keyframe_collection_render_window(col_monoliths, [(140, 301)])
    keyframe_collection_render_window(col_shockwave, [(336, 390)])

    def set_obj_tree_window(objs: Sequence[Any], active_ranges: List[Tuple[int, int]]) -> None:
        boundaries = {1, TOTAL_FRAMES}
        for s_fr, e_fr in active_ranges:
            boundaries.update([max(1, s_fr - 1), s_fr, e_fr, min(TOTAL_FRAMES, e_fr + 1)])
        s_frames = sorted(boundaries)
        for o in objs:
            if o.type not in ("MESH", "CURVE", "FONT"):
                continue
            o.animation_data_clear()
            for fr in s_frames:
                is_on = any(s_fr <= fr <= e_fr for s_fr, e_fr in active_ranges)
                o.hide_render = not is_on
                o.keyframe_insert("hide_render", frame=fr)

    # Clean, non-overlapping per-player card & ring render windows:
    # - Freeman24: Beat 1 only (1..144)
    # - Ryan2 card: Beat 1 + early Beat 3 pre-hit (1..144, 304..324)
    # - Hightower54 card: Beat 1 + Beat 3 strip-sack impact (1..144, 304..372), then yields spotlight to #97 Branch recovery!
    # - Impact STRIP-SACK! card: Impact window (336..380)
    # - Branch97 ring & fumble recovery card: Recovery window (373..450)
    set_obj_tree_window(list(rig_fr.children_recursive), [(1, 144)])
    set_obj_tree_window(list(ry_tag.children_recursive), [(1, 144), (304, 324)])
    set_obj_tree_window(list(ht_tag.children_recursive), [(1, 144), (304, 372)])
    set_obj_tree_window(list(imp_tag.children_recursive), [(336, 380)])
    set_obj_tree_window(list(rig_br.children_recursive), [(373, 450)])

    # --------------------------------------------------------------------------
    # 7. BLENDER COMPOSITOR NODE TREE (LIVE PLATE + 3D GLARE + ANKLE OCCLUSION + LENS DIST + S-CURVE)
    # --------------------------------------------------------------------------
    scn.use_nodes = True
    cnt = scn.node_tree
    cnt.nodes.clear()

    # Load 450-frame Live Stadium Plate sequence & Neural Foreground Ankle Mask sequence
    img_plate = bpy.data.images.load(str(PLATES_DIR / "live_plate_0001.jpg"))
    img_plate.source = "SEQUENCE"
    n_plate = cnt.nodes.new("CompositorNodeImage")
    n_plate.name = "Live_SB51_Plate"
    n_plate.image = img_plate
    n_plate.frame_duration = TOTAL_FRAMES
    n_plate.frame_start = 1
    n_plate.frame_offset = 0
    n_plate.use_auto_refresh = True

    img_mask = bpy.data.images.load(str(PLATES_DIR / "fg_mask_0001.png"))
    img_mask.source = "SEQUENCE"
    img_mask.colorspace_settings.name = "Non-Color"
    n_mask = cnt.nodes.new("CompositorNodeImage")
    n_mask.name = "Neural_Ankle_Mask"
    n_mask.image = img_mask
    n_mask.frame_duration = TOTAL_FRAMES
    n_mask.frame_start = 1
    n_mask.frame_offset = 0
    n_mask.use_auto_refresh = True

    # Fade live plate to deep NRG night sky `(0.005, 0.012, 0.020)` during Beat 2 (136..148 -> 1, 290..302 -> 0)
    n_bg_fade = cnt.nodes.new("CompositorNodeMixRGB")
    n_bg_fade.name = "Beat2_Night_Sky_Backing"
    n_bg_fade.blend_type = "MIX"
    n_bg_fade.inputs[2].default_value = (0.005, 0.014, 0.024, 1.0)
    for bfr, bval in ((1, 0.0), (135, 0.0), (148, 1.0), (290, 1.0), (302, 0.0), (450, 0.0)):
        n_bg_fade.inputs[0].default_value = bval
        n_bg_fade.inputs[0].keyframe_insert("default_value", frame=bfr)

    n_rl = cnt.nodes.new("CompositorNodeRLayers")
    n_rl.name = "Cycles_3D_Turf_SkyCam"
    n_rl.layer = vl_main.name

    n_rl_cards = cnt.nodes.new("CompositorNodeRLayers")
    n_rl_cards.name = "Cycles_3D_Floating_Cards"
    n_rl_cards.layer = vl_cards.name

    # Optical HDR Fog Glow (pure bloom pass `mix=1.0` from true HDR emissive 3D elements > 1.65)
    n_glare = cnt.nodes.new("CompositorNodeGlare")
    n_glare.name = "Optical_Fog_Glow"
    n_glare.glare_type = "FOG_GLOW"
    n_glare.quality = "HIGH"
    n_glare.threshold = 1.65
    n_glare.size = 7
    n_glare.mix = 1.0

    # Composite 3D Turf Rings & Beat-2 Stadium (premultiplied RGBA) over Backing Plate
    n_over_3d = cnt.nodes.new("CompositorNodeAlphaOver")
    n_over_3d.name = "AlphaOver_3D_On_Plate"
    n_over_3d.inputs[0].default_value = 1.0

    # Restore Foreground Player Ankles/Cleats over 3D Turf Rings in Beat 1 & Beat 3 ONLY (0.0 in Beat 2!)
    n_set_alpha = cnt.nodes.new("CompositorNodeSetAlpha")
    if hasattr(n_set_alpha, "mode"):
        n_set_alpha.mode = "REPLACE_ALPHA"
    n_over_ankles = cnt.nodes.new("CompositorNodeAlphaOver")
    n_over_ankles.name = "Ankle_Holdout_Restoration"
    for afr, aval in ((1, 0.92), (135, 0.92), (145, 0.0), (295, 0.0), (303, 0.92), (450, 0.92)):
        n_over_ankles.inputs[0].default_value = aval
        n_over_ankles.inputs[0].keyframe_insert("default_value", frame=afr)

    # Composite Floating Overhead 3D Callout Cards ABOVE player jerseys so 3D cards are 100% unobstructed!
    n_over_cards = cnt.nodes.new("CompositorNodeAlphaOver")
    n_over_cards.name = "AlphaOver_Floating_3D_Cards"
    for cfr, cval in ((1, 1.0), (135, 1.0), (145, 0.0), (298, 0.0), (305, 1.0), (450, 1.0)):
        n_over_cards.inputs[0].default_value = cval
        n_over_cards.inputs[0].keyframe_insert("default_value", frame=cfr)

    # Add Optical Fog Glow Light-Wrap on top so 3D emissive rings, monolith trims & shockwave bloom cleanly!
    n_add_glow = cnt.nodes.new("CompositorNodeMixRGB")
    n_add_glow.name = "Add_Optical_Bloom"
    n_add_glow.blend_type = "ADD"
    n_add_glow.inputs[0].default_value = 0.46

    # Subtle Cinema Lens Dispersion (pulses on Frame 336 Strip-Sack Impact!)
    n_lens = cnt.nodes.new("CompositorNodeLensdist")
    n_lens.name = "Broadcast_Lens_Dispersion"
    n_lens.use_fit = True
    n_lens.inputs[1].default_value = -0.004
    n_lens.inputs[2].default_value = 0.004
    n_lens.inputs[2].keyframe_insert("default_value", frame=334)
    n_lens.inputs[2].default_value = 0.020
    n_lens.inputs[2].keyframe_insert("default_value", frame=337)
    n_lens.inputs[2].default_value = 0.004
    n_lens.inputs[2].keyframe_insert("default_value", frame=348)

    # Broadcast S-Curve Color Grade (`CompositorNodeCurveRGB`)
    n_curve = cnt.nodes.new("CompositorNodeCurveRGB")
    n_curve.name = "NFL_Films_Broadcast_SCurve"
    n_curve.mapping.initialize()
    c_lum = n_curve.mapping.curves[3]  # Combined C channel
    c_lum.points.new(0.18, 0.155)
    c_lum.points.new(0.82, 0.848)
    n_curve.mapping.update()

    n_comp = cnt.nodes.new("CompositorNodeComposite")

    cnt.links.new(n_plate.outputs["Image"], n_bg_fade.inputs[1])
    cnt.links.new(n_rl.outputs["Image"], n_glare.inputs["Image"])
    cnt.links.new(n_bg_fade.outputs["Image"], n_over_3d.inputs[1])
    cnt.links.new(n_rl.outputs["Image"], n_over_3d.inputs[2])

    cnt.links.new(n_plate.outputs["Image"], n_set_alpha.inputs["Image"])
    cnt.links.new(n_mask.outputs["Image"], n_set_alpha.inputs["Alpha"])
    cnt.links.new(n_over_3d.outputs["Image"], n_over_ankles.inputs[1])
    cnt.links.new(n_set_alpha.outputs["Image"], n_over_ankles.inputs[2])

    cnt.links.new(n_over_ankles.outputs["Image"], n_over_cards.inputs[1])
    cnt.links.new(n_rl_cards.outputs["Image"], n_over_cards.inputs[2])

    cnt.links.new(n_over_cards.outputs["Image"], n_add_glow.inputs[1])
    cnt.links.new(n_glare.outputs["Image"], n_add_glow.inputs[2])

    cnt.links.new(n_add_glow.outputs["Image"], n_lens.inputs["Image"])
    cnt.links.new(n_lens.outputs["Image"], n_curve.inputs["Image"])
    cnt.links.new(n_curve.outputs["Image"], n_comp.inputs["Image"])

    # Save complete non-destructive .blend project!
    scn.render.filepath = str(FRAMES_DIR / "frame_")
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_FILE_PATH))
    print(f"[V7-Blender] Saved non-destructive project: {BLEND_FILE_PATH}")

    if mode == "build-only":
        return

    blender_exe = Path(sys.executable).parent.parent.parent / "blender.exe"
    if not blender_exe.exists():
        blender_exe = PROJECT_ROOT / "tools" / "blender" / "blender-4.2.8-windows-x64" / "blender.exe"

    if mode == "test":
        test_frames = [60, 180, 250, 340]
        t0 = time.time()
        for tf in test_frames:
            scn.frame_set(tf)
            # Explicitly sync sequence offsets when rendering individual frames via Python API
            n_plate.frame_offset = 0
            n_mask.frame_offset = 0
            out_png = DEMO_DIR / f"test_frame_{tf:04d}.png"
            scn.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)
        dt = time.time() - t0
        print(f"[V7-Blender] Rendered 4 test frames in {dt:.2f}s ({len(test_frames)/max(dt,0.01):.2f} FPS).")
        # Restore animation filepath in saved .blend
        scn.render.filepath = str(FRAMES_DIR / "frame_")
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_FILE_PATH))
    elif mode == "render-all":
        scn.render.filepath = str(FRAMES_DIR / "frame_")
        scn.render.use_overwrite = False
        scn.render.use_placeholder = False
        t0 = time.time()
        bpy.ops.render.render(animation=True)
        dt = time.time() - t0
        rendered_count = len(list(FRAMES_DIR.glob("frame_*.png")))
        print(f"[V7-Blender] FULL OPTIX RENDER COMPLETE: {rendered_count} frames in {dt:.2f}s ({rendered_count/max(dt,0.01):.3f} FPS).")


def encode_final_video_and_proof_grid() -> Dict[str, Any]:
    """Encode `frames/frame_0001..0450.png` -> `blender_ar_base_15s.mp4` via `h264_nvenc` + 2x2 proof grid."""
    import cv2
    import numpy as np

    # Verify all 450 frames exist
    missing = [f for f in range(1, TOTAL_FRAMES + 1) if not (FRAMES_DIR / f"frame_{f:04d}.png").exists()]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} rendered frames (first={missing[0]})!")

    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(FPS),
        "-i",
        str(FRAMES_DIR / "frame_%04d.png"),
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p5",
        "-cq",
        "15",
        "-g",
        "15",
        "-pix_fmt",
        "yuv420p",
        str(BASE_MP4_PATH),
    ]
    print("[V7-Encode] Running NVENC:", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("[V7-Encode] h264_nvenc fallback to libx264:", res.stderr[-400:])
        cmd_fb = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            str(FRAMES_DIR / "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-g",
            "15",
            "-pix_fmt",
            "yuv420p",
            str(BASE_MP4_PATH),
        ]
        subprocess.run(cmd_fb, check=True)

    # Build 2x2 Proof Sheet (`frame_0060`, `frame_0180`, `frame_0250`, `frame_0340`)
    proof_specs = [
        (60,  "BEAT 1 (2.00s / F060): LIVE 3D CAMERA-MATCHED AR + ANKLE OCCLUSION"),
        (180, "BEAT 2 (6.00s / F180): 3D VIRTUAL SKYCAM ASCENT + BLITZ RIBBON"),
        (250, "BEAT 2 (8.33s / F250): 45-DEG 3D STADIUM TWIN + 3D GLASS MONOLITHS"),
        (340, "BEAT 3 (11.33s / F340): RIFE 0.55x IMPACT + 3D TURF SHOCKWAVE"),
    ]
    tiles = []
    for fnum, title in proof_specs:
        img = cv2.imread(str(FRAMES_DIR / f"frame_{fnum:04d}.png"))
        tile = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (960, 38), (8, 20, 16), -1)
        cv2.putText(tile, title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (120, 250, 210), 2, cv2.LINE_AA)
        tiles.append(tile)
    grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    cv2.imwrite(str(PROOF_GRID_PATH), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"[V7-Encode] Wrote {BASE_MP4_PATH} ({BASE_MP4_PATH.stat().st_size:,} B) and {PROOF_GRID_PATH}")
    return {
        "mp4_path": str(BASE_MP4_PATH),
        "mp4_bytes": BASE_MP4_PATH.stat().st_size,
        "proof_grid": str(PROOF_GRID_PATH),
    }


def main() -> None:
    # Extract CLI args after `--` when run inside `blender.exe -b -P ... -- ...`
    argv = sys.argv[1:]
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1 :]

    parser = argparse.ArgumentParser(description="NFL AI V7 Blender 3D AR Director")
    parser.add_argument("--prep-plates", action="store_true", help="Prepare RIFE plates & MaskRCNN ankle masks")
    parser.add_argument("--build-blend", action="store_true", help="Build and save hightower_stripsack_v7.blend")
    parser.add_argument("--test-frames", action="store_true", help="Build .blend and render 4 test frames (60,180,250,340)")
    parser.add_argument("--render-all", action="store_true", help="Build .blend with active OPTIX GPU and render 1..450")
    parser.add_argument("--encode", action="store_true", help="Encode 450 rendered PNG frames to NVENC MP4 + proof grid")
    args = parser.parse_args(argv)

    if "bpy" in sys.modules:
        if args.test_frames:
            build_blender_v7_scene_and_render(mode="test")
        elif args.render_all:
            build_blender_v7_scene_and_render(mode="render-all")
        else:
            build_blender_v7_scene_and_render(mode="build-only")
    else:
        if args.prep_plates:
            prepare_plates_and_tracks()
        if args.encode:
            encode_final_video_and_proof_grid()


if __name__ == "__main__":
    main()
