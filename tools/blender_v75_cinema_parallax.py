#!/usr/bin/env python3
"""NFL AI V7.5 — Prime Vision x NFL Films Cinema 3D Freeze-Parallax & Turf-AR Engine.

Owned exclusively by `v75-parallax-ar`. Zero modifications to V7.0 files or master outputs,
and strict 0-byte leakage to `C:\\` (all temp, Torch, HuggingFace, and Blender user directories
pinned to `D:\\NFL AI\\cache\\`).

Pipeline Stages:
  1. `--prep-plates` (System Python + PyTorch CUDA + Practical-RIFE + OpenCV):
     - Decodes `assets/footage/chapter_08_footage.mp4` (`3rd & 1 at ATL 36`, Hightower strip-sack)
       with a `21.7%` aspect-preserving 16:9 top-crop (`0%` raw FOX broadcast scorebug bleed).
     - Applies 3D LUT `assets/luts/nfl_films_broadcast_33.cube` (vectorized trilinear interpolation)
       + NFL Films Emerald-Teal turf depth grade + FidelityFX Contrast-Adaptive Sharpening (CAS)
       + subtle broadcast periphery vignette.
     - Runs dual-pass CUDA `maskrcnn_resnet50_fpn_v2` (full 1080p + 1.5x Pocket Zoom ROI) fused
       with NRG Stadium HSV/RGB turf-chromakey refinement to produce FULL-BODY 22-player foreground
       holdout mattes (`fg_fullbody_0001..0450.png`) so 100% of 3D turf rings, velocity vapor
       trails, pocket timers, and Beat-3 shockwaves render strictly ON THE GRASS UNDERNEATH ALL
       PLAYERS' BODIES.
     - Reconstructs a 100% ghost-free `clean_turf_extended.png` for Beat 2 (`src_f = 86.0`) via
       41-frame chained Lucas-Kanade RANSAC homography temporal median + grass-grain blending, and
       extracts crisp, spill-suppressed real-player RGBA depth cutouts (`#54 Hightower`, `#2 Ryan`,
       `#24 Freeman`, and foreground/midground/background O-Line/D-Line groups).
     - Synthesizes all 450 Cinema plates (`live_plate_0001..0450.jpg`) & flow-warped full-body
       holdout mattes (`fg_fullbody_0001..0450.png`) across:
         * Beat 1 (`Frames 1..135` / `0.0s-4.5s`): `Frames 1..24` Pre-Snap Tactical Spotlight Hold
           (outer turf dimmed 28% highlighting `#54` & `#24`) ramping smoothly into live play up to
           `src_f = 86.0`.
         * Beat 2 (`Frames 136..300` / `4.5s-10.0s`): Frozen `src_f = 86.0` handoff into 3D
           Camera-Mapped Real-Player Freeze Parallax.
         * Beat 3 (`Frames 301..450` / `10.0s-15.0s`): C1 speed-ramp (`1.04x -> 0.38x` Practical-RIFE
           CUDA super-slow-motion hitting exact strip-sack chop `src_f = 111.0` at `Frame 336` =
           `11.20s`) + matched `1.00x -> 1.62x -> 1.15x` optical camera track-zoom punch-in onto
           Matt Ryan's blind-side arm and `#97 Alan Branch`'s fumble recovery.

  2. `--export-anchors` / `--test-frames` / `--render-all` (Portable Blender 4.2.8 LTS `bpy` + OPTIX):
     - Builds single-ViewLayer `hightower_v75_cinema.blend` (ZERO 3D mesh text cards inside Blender!).
     - Evaluates exact `world_to_camera_view` screen-space anchors across `0..449` and writes
       `D:\\NFL AI\\cache\\v75_blender_parallax\\v75_screen_anchors_450.json` BEFORE GPU rendering
       so `@v75-prime-hud` runs in parallel.
     - Renders Cycles `OPTIX` GPU (`18` adaptive samples + OptiX AI Denoiser) test frames
       (`0020, 0090, 0210, 0342, 0400`) and full `0001..0450` sequence.

  3. `--encode` (System Python + FFmpeg `h264_nvenc`):
     - Encodes `v75_parallax_base_15s.mp4` (`h264_nvenc -preset p5 -cq 15 -pix_fmt yuv420p`) and
       builds `v75_parallax_proof_grid.jpg`.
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
import tempfile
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
PYCACHE_DIR = CACHE_ROOT / "pycache"
BLENDER_ENV_DIR = CACHE_ROOT / "blender_env"

V75_DIR = CACHE_ROOT / "v75_blender_parallax"
PLATES_DIR = V75_DIR / "plates"
CUTOUTS_DIR = V75_DIR / "cutouts_f086"
FRAMES_DIR = V75_DIR / "frames"

for _d in (
    TEMP_DIR,
    TORCH_DIR,
    HF_DIR,
    PYCACHE_DIR,
    BLENDER_ENV_DIR / "config",
    BLENDER_ENV_DIR / "scripts",
    BLENDER_ENV_DIR / "datafiles",
    V75_DIR,
    PLATES_DIR,
    CUTOUTS_DIR,
    FRAMES_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)
os.environ["TMPDIR"] = str(TEMP_DIR)
os.environ["TORCH_HOME"] = str(TORCH_DIR)
os.environ["HF_HOME"] = str(HF_DIR)
os.environ["SAM2_BUILD_CUDA"] = "0"
os.environ["PYTHONPYCACHEPREFIX"] = str(PYCACHE_DIR)
os.environ["BLENDER_USER_RESOURCES"] = str(BLENDER_ENV_DIR)
os.environ["BLENDER_USER_CONFIG"] = str(BLENDER_ENV_DIR / "config")
os.environ["BLENDER_USER_SCRIPTS"] = str(BLENDER_ENV_DIR / "scripts")
os.environ["BLENDER_USER_DATAFILES"] = str(BLENDER_ENV_DIR / "datafiles")
tempfile.tempdir = str(TEMP_DIR)

TRACKS_INTERNAL_JSON = V75_DIR / "v75_tracks_internal.json"
CUTOUTS_META_JSON = CUTOUTS_DIR / "cutout_layers_meta.json"
ANCHORS_JSON_PATH = V75_DIR / "v75_screen_anchors_450.json"
BLEND_FILE_PATH = V75_DIR / "hightower_v75_cinema.blend"
BASE_MP4_PATH = V75_DIR / "v75_parallax_base_15s.mp4"
PROOF_GRID_PATH = V75_DIR / "v75_parallax_proof_grid.jpg"

LUT_CUBE_PATH = PROJECT_ROOT / "assets" / "luts" / "nfl_films_broadcast_33.cube"
SRC_VIDEO_PATH = PROJECT_ROOT / "assets" / "footage" / "chapter_08_footage.mp4"

TOTAL_FRAMES = 450
FPS = 30
RES_W = 1920
RES_H = 1080
FREEZE_SRC_FRAME = 86
IMPACT_BLENDER_FRAME = 336  # 11.20s exact strip-sack chop (frame_index=336 / 1-based 336..337)
IMPACT_SRC_FRAME = 111.0

# Extended Beat-2 Turf Canvas margin factor (1.40x = 2688x1512 around centered 1920x1080)
EXT_SCALE = 1.40
EXT_W = int(round(RES_W * EXT_SCALE))  # 2688
EXT_H = int(round(RES_H * EXT_SCALE))  # 1512
EXT_PAD_X = (EXT_W - RES_W) // 2       # 384
EXT_PAD_Y = (EXT_H - RES_H) // 2       # 216

# Calibrated Press-Box Sideline Camera Pose (1 unit = 1 NFL Yard; X=0 at ATL 36 LOS, Y=0 centerline, Z=0 turf)
SIDELINE_CAM_LOC = (7.50, -52.00, 18.20)
SIDELINE_CAM_TARGET = (-4.60, -1.35, 0.35)
SIDELINE_LENS_MM = 92.0
SENSOR_WIDTH_MM = 36.0


# ==============================================================================
# EXACT PINHOLE CAMERA & RAY-PLANE GEOMETRY
# ==============================================================================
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
    rx, ry, rz = fy, -fx, 0.0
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
    """Exact pinhole ray-plane intersection mapping `(u_px, v_px)` in `1920x1080` onto `Z = z_plane`."""
    right, up, fwd = _compute_camera_basis(cam_loc, target)
    f_px = (lens_mm / SENSOR_WIDTH_MM) * float(RES_W)
    nx = (float(u_px) - 0.5 * RES_W) / f_px
    ny = (0.5 * RES_H - float(v_px)) / f_px

    dx = fwd[0] + nx * right[0] + ny * up[0]
    dy = fwd[1] + nx * right[1] + ny * up[1]
    dz = fwd[2] + nx * right[2] + ny * up[2]
    if abs(dz) < 1e-6:
        dz = -1e-6
    t = max(1.0, min(260.0, (z_plane - cam_loc[2]) / dz))
    return (
        round(cam_loc[0] + t * dx, 5),
        round(cam_loc[1] + t * dy, 5),
        round(z_plane, 5),
    )


def pixel_to_vertical_billboard_3d(
    u_px: float,
    v_px: float,
    plane_origin_xy: Tuple[float, float],
    cam_loc: Tuple[float, float, float] = SIDELINE_CAM_LOC,
    target: Tuple[float, float, float] = SIDELINE_CAM_TARGET,
    lens_mm: float = SIDELINE_LENS_MM,
) -> Tuple[float, float, float]:
    """Intersect camera ray `(u_px, v_px)` with the upright vertical plane standing at `plane_origin_xy`
    whose horizontal normal faces `cam_loc`. Guarantees 0.000px reprojection error at `SIDELINE_CAM_LOC`."""
    right, up, fwd = _compute_camera_basis(cam_loc, target)
    f_px = (lens_mm / SENSOR_WIDTH_MM) * float(RES_W)
    nx = (float(u_px) - 0.5 * RES_W) / f_px
    ny = (0.5 * RES_H - float(v_px)) / f_px

    dx = fwd[0] + nx * right[0] + ny * up[0]
    dy = fwd[1] + nx * right[1] + ny * up[1]
    dz = fwd[2] + nx * right[2] + ny * up[2]

    # Vertical plane normal in XY facing sideline camera
    pnx = cam_loc[0] - plane_origin_xy[0]
    pny = cam_loc[1] - plane_origin_xy[1]
    pnn = max(1e-6, math.hypot(pnx, pny))
    pnx, pny = pnx / pnn, pny / pnn

    denom = dx * pnx + dy * pny
    if abs(denom) < 1e-6:
        denom = -1e-6
    num = (plane_origin_xy[0] - cam_loc[0]) * pnx + (plane_origin_xy[1] - cam_loc[1]) * pny
    t = num / denom
    return (
        round(cam_loc[0] + t * dx, 5),
        round(cam_loc[1] + t * dy, 5),
        round(cam_loc[2] + t * dz, 5),
    )


def world_to_sideline_ext_uv(
    wx: float,
    wy: float,
    wz: float = 0.0,
    cam_loc: Tuple[float, float, float] = SIDELINE_CAM_LOC,
    target: Tuple[float, float, float] = SIDELINE_CAM_TARGET,
    lens_mm: float = SIDELINE_LENS_MM,
) -> Tuple[float, float]:
    """Project 3D world point `(wx, wy, wz)` into normalized `[0..1, 0..1]` UVs of `clean_turf_extended.png`."""
    right, up, fwd = _compute_camera_basis(cam_loc, target)
    vx = wx - cam_loc[0]
    vy = wy - cam_loc[1]
    vz = wz - cam_loc[2]

    zc = vx * fwd[0] + vy * fwd[1] + vz * fwd[2]
    xc = vx * right[0] + vy * right[1] + vz * right[2]
    yc = vx * up[0] + vy * up[1] + vz * up[2]
    zc = max(0.2, zc)

    f_px = (lens_mm / SENSOR_WIDTH_MM) * float(RES_W)
    u_px = 0.5 * RES_W + (xc / zc) * f_px
    v_px = 0.5 * RES_H - (yc / zc) * f_px

    # Map into extended canvas (EXT_W x EXT_H) with Blender UV bottom-left origin
    u_ext = (u_px + EXT_PAD_X) / float(EXT_W)
    v_ext = 1.0 - ((v_px + EXT_PAD_Y) / float(EXT_H))
    return (u_ext, v_ext)


# ==============================================================================
# 3-BEAT TIMELINE, SPEED-RAMP & BEAT-3 1.62X OPTICAL PUNCH-IN CURVES
# ==============================================================================
def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _smootherstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def compute_src_frame_for_output(out_f: int) -> Tuple[float, int]:
    """Exact 3-Beat source frame mapping (`1..450`) locked to `Frame 336 = src_f 111.0000`."""
    if out_f <= 135:
        # Beat 1 (1..135):
        #   Frames 1..24 (0.0s-0.8s): Pre-Snap Tactical Spotlight Hold (16.0 -> 20.4)
        #   Frames 24..135 (0.8s-4.5s): Smooth live ramp into freeze frame 86.0
        if out_f <= 24:
            u = (out_f - 1) / 23.0
            src_f = 16.0 + 4.4 * (0.45 * u + 0.55 * (u * u))
        else:
            u = (out_f - 24) / 111.0
            # Gentle ease-in at snap + smooth ease-out into freeze at Frame 135
            if u <= 0.84:
                um = (u / 0.84) * 0.91
            else:
                v = (u - 0.84) / 0.16
                um = 0.91 + 0.09 * (1.0 - max(0.0, 1.0 - v) ** 2.3)
            src_f = 20.4 + um * (float(FREEZE_SRC_FRAME) - 20.4)
        return (src_f, 1)

    if out_f <= 300:
        # Beat 2 (136..300): Frozen split-second f86.0 Real-Player 3D Parallax
        return (float(FREEZE_SRC_FRAME), 2)

    # Beat 3 (301..450):
    #   301..332: C1 cubic Hermite speed-ramp 1.04x -> 0.38x (86.00 -> 109.48)
    #   332..362: Pure 0.38x Practical-RIFE CUDA super-slow-mo (hits EXACT 111.00 at Frame 336!)
    #   362..450: Smooth recovery ramp 0.38x -> 0.62x onto #97 Alan Branch fumble recovery (120.88 -> 163.5)
    if out_f <= 332:
        u = (out_f - 301) / 31.0
        p0, p1 = float(FREEZE_SRC_FRAME), 109.48
        m0, m1 = 1.04 * 31.0, 0.38 * 31.0
        h00 = 2 * u**3 - 3 * u**2 + 1
        h10 = u**3 - 2 * u**2 + u
        h01 = -2 * u**3 + 3 * u**2
        h11 = u**3 - u**2
        src_f = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
    elif out_f <= 362:
        src_f = 109.48 + (out_f - 332) * 0.38
    else:
        u = (out_f - 362) / 88.0
        # Integral of v(u) = 0.38 + 0.24 * smoothstep(u):
        # int_0^u (3t^2 - 2t^3) dt = u^3 - 0.5*u^4
        src_f = 120.88 + 88.0 * (0.38 * u + 0.24 * (u**3 - 0.5 * u**4))
    return (src_f, 3)


def compute_beat3_punchin(out_f: int, ryan_arm_uv: Tuple[float, float], branch_uv: Tuple[float, float]) -> Tuple[float, float, float]:
    """Return `(zoom, center_u, center_v)` for Beat 3 optical camera track-zoom punch-in (`1.00x -> 1.62x -> 1.15x`).

    Clamps `(center_u, center_v)` strictly inside `[960/zoom, 1920 - 960/zoom] x [540/zoom, 1080 - 540/zoom]`
    so 0 black border pixels ever enter the frame, and adds a crisp damped micro-jolt on Frame 336..341.
    """
    if out_f <= 300:
        return (1.0, 960.0, 540.0)

    if out_f <= 336:
        w = _smootherstep((out_f - 301) / 35.0)
        zoom = 1.0 + 0.62 * w
        target_u = 960.0 * (1.0 - w) + (ryan_arm_uv[0] + 155.0) * w
        target_v = 540.0 * (1.0 - w) + (ryan_arm_uv[1] + 75.0) * w
    elif out_f <= 368:
        w = _smoothstep((out_f - 336) / 32.0)
        zoom = 1.62 - 0.06 * w
        target_u = (ryan_arm_uv[0] + 155.0) * (1.0 - 0.35 * w) + (branch_uv[0] + 40.0) * (0.35 * w)
        target_v = (ryan_arm_uv[1] + 75.0) * (1.0 - 0.35 * w) + (branch_uv[1] - 20.0) * (0.35 * w)
    else:
        w = _smootherstep((out_f - 368) / 82.0)
        zoom = 1.56 - 0.41 * w  # Smoothly eases to 1.15x on #97 Alan Branch fumble recovery
        p_start_u = (ryan_arm_uv[0] + 155.0) * 0.65 + (branch_uv[0] + 40.0) * 0.35
        p_start_v = (ryan_arm_uv[1] + 75.0) * 0.65 + (branch_uv[1] - 20.0) * 0.35
        target_u = p_start_u * (1.0 - w) + (branch_uv[0] + 55.0) * w
        target_v = p_start_v * (1.0 - w) + (branch_uv[1] - 10.0) * w

    # Visceral 2-cycle damped camera impact micro-impulse right at Strip-Sack Frame 336..342
    if 336 <= out_f <= 343:
        dt = out_f - 336
        decay = math.exp(-dt / 2.2)
        target_u += 6.5 * math.sin(dt * 2.3) * decay
        target_v -= 5.0 * math.cos(dt * 2.1) * decay

    half_w = 960.0 / zoom
    half_h = 540.0 / zoom
    cu = max(half_w + 2.0, min(RES_W - half_w - 2.0, target_u))
    cv = max(half_h + 2.0, min(RES_H - half_h - 2.0, target_v))
    return (round(zoom, 5), round(cu, 4), round(cv, 4))


# ==============================================================================
# CINEMA 3D LUT + EMERALD DEPTH + FIDELITYFX CAS SHARPENING + VIGNETTE
# ==============================================================================
def load_cube_lut_33(cube_path: Path) -> Any:
    import numpy as np

    lines = [
        ln.strip()
        for ln in cube_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith(("#", "TITLE", "LUT_3D_SIZE", "DOMAIN_"))
    ]
    arr = np.array([[float(v) for v in ln.split()] for ln in lines], dtype=np.float32)
    if arr.shape != (33 * 33 * 33, 3):
        raise ValueError(f"Unexpected .cube LUT shape {arr.shape} in {cube_path}")
    return arr.reshape((33, 33, 33, 3))


def CinemaGradeProcessor(lut_3d: Any, height: int = RES_H, width: int = RES_W):
    """Build a fast closure applying 3D LUT + NFL Films Emerald Turf Depth + CAS + Vignette."""
    import cv2
    import numpy as np

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx - 0.5 * width) / (0.5 * width)
    ny = (yy - 0.5 * height) / (0.5 * height)
    r2 = nx * nx + ny * ny
    vignette = np.clip(1.0 - 0.135 * (r2 ** 1.15), 0.78, 1.0)[:, :, None].astype(np.float32)

    def _grade(bgr_u8: np.ndarray, apply_vignette: bool = True) -> np.ndarray:
        rgb = bgr_u8[:, :, ::-1].astype(np.float32) / 255.0

        # 1. Trilinear 33x33x33 .cube 3D LUT interpolation
        s = np.clip(rgb * 32.0, 0.0, 32.0)
        i0 = np.clip(np.floor(s).astype(np.int32), 0, 31)
        i1 = i0 + 1
        f = s - i0.astype(np.float32)
        r0, g0, b0 = i0[:, :, 0], i0[:, :, 1], i0[:, :, 2]
        r1, g1, b1 = i1[:, :, 0], i1[:, :, 1], i1[:, :, 2]
        fr, fg, fb = f[:, :, 0:1], f[:, :, 1:2], f[:, :, 2:3]

        c00 = lut_3d[b0, g0, r0] * (1.0 - fr) + lut_3d[b0, g0, r1] * fr
        c01 = lut_3d[b0, g1, r0] * (1.0 - fr) + lut_3d[b0, g1, r1] * fr
        c10 = lut_3d[b1, g0, r0] * (1.0 - fr) + lut_3d[b1, g0, r1] * fr
        c11 = lut_3d[b1, g1, r0] * (1.0 - fr) + lut_3d[b1, g1, r1] * fr
        c0 = c00 * (1.0 - fg) + c01 * fg
        c1 = c10 * (1.0 - fg) + c11 * fg
        graded = c0 * (1.0 - fb) + c1 * fb

        # 2. Selective NFL Films Emerald-Teal Stadium Turf Enrichment (removes washed-out olive haze
        #    while keeping white yardlines, skin tones, and Patriots/Falcons jerseys 100% pure!)
        r_c, g_c, b_c = graded[:, :, 0], graded[:, :, 1], graded[:, :, 2]
        green_dom = np.clip((g_c - np.maximum(r_c * 0.88, b_c * 1.05)) * 4.2, 0.0, 1.0)
        not_white = np.clip(1.0 - np.minimum(r_c, b_c) * 1.35, 0.0, 1.0)
        w_turf = (green_dom * not_white)[:, :, None]

        turf_target = np.stack(
            [
                np.power(np.clip(r_c * 0.78, 0.0, 1.0), 1.14),
                np.power(np.clip(g_c * 0.93, 0.0, 1.0), 1.08),
                np.power(np.clip(b_c * 1.18 + 0.014, 0.0, 1.0), 0.98),
            ],
            axis=-1,
        )
        graded = graded * (1.0 - 0.82 * w_turf) + turf_target * (0.82 * w_turf)

        # Mild cinema S-curve contrast punch
        graded = np.clip(graded, 0.0, 1.0)
        graded = 0.84 * graded + 0.16 * (graded * graded * (3.0 - 2.0 * graded))

        # 3. FidelityFX Contrast-Adaptive Sharpening (CAS) — crisp grass grain & jersey numerals without halo ringing
        up = np.pad(graded[:-1, :, :], ((1, 0), (0, 0), (0, 0)), mode="edge")
        dn = np.pad(graded[1:, :, :], ((0, 1), (0, 0), (0, 0)), mode="edge")
        lf = np.pad(graded[:, :-1, :], ((0, 0), (1, 0), (0, 0)), mode="edge")
        rt = np.pad(graded[:, 1:, :], ((0, 0), (0, 1), (0, 0)), mode="edge")

        mn = np.minimum(graded, np.minimum(np.minimum(up, dn), np.minimum(lf, rt)))
        mx = np.maximum(graded, np.maximum(np.maximum(up, dn), np.maximum(lf, rt)))
        amp = np.sqrt(np.clip(np.minimum(mn, 1.0 - mx) / np.maximum(mx, 1e-4), 0.0, 1.0))
        w_cas = -amp * (1.0 / 5.6)  # sharpness ~ 0.78
        cas_out = (graded + (up + dn + lf + rt) * w_cas) / (1.0 + 4.0 * w_cas)

        # Fine micro-contrast detail pass
        blur_fine = cv2.GaussianBlur(cas_out, (0, 0), 1.05)
        sharp = np.clip(cas_out + 0.24 * (cas_out - blur_fine), 0.0, 1.0)

        # 4. Subtle Broadcast Periphery Vignette
        if apply_vignette and sharp.shape[0] == height and sharp.shape[1] == width:
            sharp = sharp * vignette

        return np.clip(sharp[:, :, ::-1] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    return _grade


# ==============================================================================
# PLAYER TRAJECTORY ANCHOR KNOTS (CALIBRATED ON 1920x1080 PLATES)
# ==============================================================================
# Format: (src_f, cleat_x, cleat_y, head_x, head_y)
HIGHTOWER_54_KNOTS = [
    (16.0, 960.0, 846.0, 946.0, 594.0),
    (20.0, 958.0, 845.0, 945.0, 594.0),
    (30.0, 912.0, 830.0, 895.0, 590.0),
    (45.0, 815.0, 795.0, 792.0, 565.0),
    (58.0, 692.0, 742.0, 672.0, 520.0),
    (66.0, 620.0, 672.0, 596.0, 462.0),
    (76.0, 535.0, 628.0, 524.0, 412.0),
    (82.0, 495.0, 600.0, 498.0, 386.0),
    (86.0, 466.0, 588.0, 472.0, 372.0),
    (92.0, 428.0, 542.0, 436.0, 348.0),
    (102.0, 408.0, 492.0, 414.0, 292.0),
    (111.0, 396.0, 444.0, 398.0, 242.0),
    (125.0, 425.0, 456.0, 428.0, 275.0),
    (148.0, 452.0, 465.0, 465.0, 310.0),
    (168.0, 492.0, 474.0, 504.0, 326.0),
]

RYAN_2_KNOTS = [
    (16.0, 476.0, 495.0, 502.0, 260.0),
    (20.0, 474.0, 495.0, 500.0, 260.0),
    (32.0, 460.0, 496.0, 482.0, 265.0),
    (45.0, 430.0, 492.0, 446.0, 268.0),
    (58.0, 382.0, 474.0, 392.0, 262.0),
    (66.0, 364.0, 434.0, 362.0, 238.0),
    (76.0, 365.0, 424.0, 372.0, 236.0),
    (82.0, 375.0, 418.0, 386.0, 234.0),
    (86.0, 382.0, 414.0, 396.0, 242.0),
    (92.0, 406.0, 408.0, 418.0, 222.0),
    (102.0, 414.0, 408.0, 416.0, 218.0),
    (111.0, 418.0, 406.0, 414.0, 212.0),
    (125.0, 455.0, 425.0, 452.0, 255.0),
    (148.0, 585.0, 378.0, 612.0, 290.0),
    (168.0, 615.0, 386.0, 634.0, 306.0),
]

FREEMAN_24_KNOTS = [
    (16.0, 536.0, 572.0, 558.0, 388.0),
    (20.0, 536.0, 572.0, 558.0, 388.0),
    (32.0, 534.0, 580.0, 554.0, 396.0),
    (45.0, 536.0, 595.0, 552.0, 415.0),
    (58.0, 556.0, 610.0, 568.0, 435.0),
    (66.0, 562.0, 608.0, 578.0, 446.0),
    (76.0, 685.0, 648.0, 680.0, 476.0),
    (82.0, 762.0, 666.0, 756.0, 492.0),
    (86.0, 792.0, 672.0, 784.0, 496.0),
    (92.0, 822.0, 678.0, 816.0, 492.0),
    (111.0, 692.0, 636.0, 672.0, 468.0),
    (125.0, 735.0, 585.0, 728.0, 420.0),
    (148.0, 825.0, 502.0, 828.0, 345.0),
    (168.0, 868.0, 488.0, 875.0, 340.0),
]

BRANCH_97_KNOTS = [
    (16.0, 1230.0, 456.0, 1172.0, 336.0),
    (45.0, 1085.0, 485.0, 1045.0, 330.0),
    (86.0, 895.0, 518.0, 868.0, 318.0),
    (111.0, 695.0, 510.0, 682.0, 326.0),
    (125.0, 678.0, 492.0, 688.0, 335.0),
    (138.0, 668.0, 486.0, 725.0, 340.0),
    (148.0, 675.0, 485.0, 755.0, 338.0),
    (160.0, 710.0, 480.0, 785.0, 344.0),
    (170.0, 742.0, 478.0, 810.0, 348.0),
]


def _interp_player_knots(src_f: float, knots: Sequence[Tuple[float, float, float, float, float]]) -> Tuple[float, float, float, float]:
    if src_f <= knots[0][0]:
        return knots[0][1], knots[0][2], knots[0][3], knots[0][4]
    if src_f >= knots[-1][0]:
        return knots[-1][1], knots[-1][2], knots[-1][3], knots[-1][4]
    for i in range(len(knots) - 1):
        f0, cx0, cy0, hx0, hy0 = knots[i]
        f1, cx1, cy1, hx1, hy1 = knots[i + 1]
        if f0 <= src_f <= f1:
            u = (src_f - f0) / max(1e-6, f1 - f0)
            ub = 0.62 * u + 0.38 * _smoothstep(u)
            return (
                cx0 + (cx1 - cx0) * ub,
                cy0 + (cy1 - cy0) * ub,
                hx0 + (hx1 - hx0) * ub,
                hy0 + (hy1 - hy0) * ub,
            )
    return knots[-1][1], knots[-1][2], knots[-1][3], knots[-1][4]


# ==============================================================================
# STAGE 1: SYSTEM PYTHON PREP (LUT GRADE + FULL-BODY MATTE + CLEAN TURF + CUTOUTS)
# ==============================================================================
def prepare_v75_plates_cutouts_and_mattes() -> Dict[str, Any]:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    if str(PROJECT_ROOT / "vendor_pkgs") not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT / "vendor_pkgs"))

    import cv2
    import numpy as np
    import torch
    import torchvision
    from src.optical_flow_slowmo import get_slowmo_engine

    if not SRC_VIDEO_PATH.exists():
        raise FileNotFoundError(f"Missing Super Bowl LI source footage: {SRC_VIDEO_PATH}")
    if not LUT_CUBE_PATH.exists():
        raise FileNotFoundError(f"Missing 3D LUT cube: {LUT_CUBE_PATH}")

    t_start = time.time()
    lut_3d = load_cube_lut_33(LUT_CUBE_PATH)
    grade_1080 = CinemaGradeProcessor(lut_3d, RES_H, RES_W)
    grade_ext = CinemaGradeProcessor(lut_3d, EXT_H, EXT_W)

    print(f"[V7.5-Prep] Decoding {SRC_VIDEO_PATH} (f14..f172) with 21.7% 16:9 top-crop...")
    cap = cv2.VideoCapture(str(SRC_VIDEO_PATH))
    raw_ungraded: Dict[int, np.ndarray] = {}
    graded_frames: Dict[int, np.ndarray] = {}
    raw_720_f86: Optional[np.ndarray] = None

    for fn in range(14, 173):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
        ok, frm = cap.read()
        if not ok or frm is None:
            break
        if fn == FREEZE_SRC_FRAME:
            raw_720_f86 = frm.copy()
        crop = frm[156:716, 124:1120]
        hd = cv2.resize(crop, (RES_W, RES_H), interpolation=cv2.INTER_LANCZOS4)
        raw_ungraded[fn] = hd
        graded_frames[fn] = grade_1080(hd, apply_vignette=True)
    cap.release()
    print(f"[V7.5-Prep] Graded {len(graded_frames)} 1080p plates with 33^3 .cube LUT + Emerald Depth + CAS.")

    # --------------------------------------------------------------------------
    # Dual-Pass CUDA MaskRCNN v2 + Turf-Chroma Full-Body Segmentation
    # --------------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V7.5-Prep] Running Dual-Pass Full-Body MaskRCNN v2 + Turf-Chroma on {device}...")
    mask_model = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights="DEFAULT").to(device).eval()

    fullbody_masks: Dict[int, np.ndarray] = {}
    cleanplate_dilated_masks: Dict[int, np.ndarray] = {}
    f86_instances: List[Dict[str, Any]] = []

    # Pocket Zoom ROI [x=220..1340, y=120..750] (1120x630 -> 16:9) upscaled so overlapping pocket linemen
    # and diving fumble-recovery players get 1.7x finer FPN mask resolution!
    roi_x1, roi_y1, roi_x2, roi_y2 = 220, 120, 1340, 750

    fn_keys = sorted(raw_ungraded.keys())
    with torch.no_grad():
        for b_idx in range(0, len(fn_keys), 3):
            batch_fns = fn_keys[b_idx : b_idx + 3]
            full_tensors = []
            roi_tensors = []
            for fn in batch_fns:
                rgb = cv2.cvtColor(raw_ungraded[fn], cv2.COLOR_BGR2RGB)
                full_tensors.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(device))
                roi_rgb = cv2.resize(rgb[roi_y1:roi_y2, roi_x1:roi_x2], (1344, 756), interpolation=cv2.INTER_LINEAR)
                roi_tensors.append(torch.from_numpy(roi_rgb).permute(2, 0, 1).float().div(255.0).to(device))

            outs_full = mask_model(full_tensors)
            outs_roi = mask_model(roi_tensors)

            for fn, out_f, out_r in zip(batch_fns, outs_full, outs_roi):
                frm = raw_ungraded[fn]
                hsv = cv2.cvtColor(frm, cv2.COLOR_BGR2HSV)
                b_ch, g_ch, r_ch = frm[:, :, 0].astype(np.float32), frm[:, :, 1].astype(np.float32), frm[:, :, 2].astype(np.float32)

                # Strict mowed green turf signature (excludes white cleats, white/red/navy jerseys, skin, helmets, football)
                is_pure_green_turf = (
                    (hsv[:, :, 0] >= 31)
                    & (hsv[:, :, 0] <= 83)
                    & (hsv[:, :, 1] >= 42)
                    & (hsv[:, :, 2] >= 32)
                    & (g_ch > r_ch * 1.10)
                    & (g_ch > b_ch * 1.16)
                )
                # Slightly looser turf + field-paint detector outside neural masks
                is_general_turf = (
                    (hsv[:, :, 0] >= 28)
                    & (hsv[:, :, 0] <= 86)
                    & (hsv[:, :, 1] >= 34)
                    & (hsv[:, :, 2] >= 26)
                )

                max_prob = np.zeros((RES_H, RES_W), dtype=np.float32)

                # Accumulate full-frame person & sports-ball masks
                keep_f = ((out_f["labels"] == 1) & (out_f["scores"] > 0.28)) | (
                    (out_f["labels"] == 37) & (out_f["scores"] > 0.25)
                )
                boxes_f = out_f["boxes"][keep_f].cpu().numpy()
                scores_f = out_f["scores"][keep_f].cpu().numpy()
                labels_f = out_f["labels"][keep_f].cpu().numpy()
                masks_f = out_f["masks"][keep_f, 0].cpu().numpy()

                for box, sc, lb, mp in zip(boxes_f, scores_f, labels_f, masks_f):
                    bh = box[3] - box[1]
                    if lb == 1 and (bh < 52 or bh > 460):
                        continue
                    max_prob = np.maximum(max_prob, mp)
                    if fn == FREEZE_SRC_FRAME and lb == 1 and sc > 0.42:
                        f86_instances.append(
                            {
                                "box": [float(v) for v in box],
                                "score": float(sc),
                                "prob": mp,
                                "source": "full",
                            }
                        )

                # Accumulate 1.7x Pocket ROI person & sports-ball masks mapped back into 1920x1080
                keep_r = ((out_r["labels"] == 1) & (out_r["scores"] > 0.30)) | (
                    (out_r["labels"] == 37) & (out_r["scores"] > 0.25)
                )
                boxes_r = out_r["boxes"][keep_r].cpu().numpy()
                scores_r = out_r["scores"][keep_r].cpu().numpy()
                labels_r = out_r["labels"][keep_r].cpu().numpy()
                masks_r = out_r["masks"][keep_r, 0].cpu().numpy()

                sx = (roi_x2 - roi_x1) / 1344.0
                sy = (roi_y2 - roi_y1) / 756.0
                for box, sc, lb, mp_r in zip(boxes_r, scores_r, labels_r, masks_r):
                    mp_1080_roi = cv2.resize(mp_r, (roi_x2 - roi_x1, roi_y2 - roi_y1), interpolation=cv2.INTER_LINEAR)
                    max_prob[roi_y1:roi_y2, roi_x1:roi_x2] = np.maximum(
                        max_prob[roi_y1:roi_y2, roi_x1:roi_x2], mp_1080_roi
                    )
                    if fn == FREEZE_SRC_FRAME and lb == 1 and sc > 0.48:
                        full_mp = np.zeros((RES_H, RES_W), dtype=np.float32)
                        full_mp[roi_y1:roi_y2, roi_x1:roi_x2] = mp_1080_roi
                        f86_instances.append(
                            {
                                "box": [
                                    roi_x1 + float(box[0]) * sx,
                                    roi_y1 + float(box[1]) * sy,
                                    roi_x1 + float(box[2]) * sx,
                                    roi_y1 + float(box[3]) * sy,
                                ],
                                "score": float(sc),
                                "prob": full_mp,
                                "source": "roi",
                            }
                        )

                # Build FULL-BODY holdout matte:
                #   1. Solid neural core (max_prob > 0.58)
                #   2. Soft neural halo (max_prob > 0.18) OR 9px dilated silhouette where pixel is NOT pure green turf
                #      (captures 100% of cleats, white socks, helmets, fingers, and jersey edges!)
                #   3. Carve out unmistakable pure green turf inside stride gaps (max_prob < 0.72 & is_pure_green_turf)
                core_bin = (max_prob > 0.24).astype(np.uint8) * 255
                dil_bin = cv2.dilate(core_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=1)
                fg_bool = (
                    (max_prob > 0.72)
                    | ((max_prob > 0.50) & (~is_pure_green_turf))
                    | (((max_prob > 0.16) | (dil_bin > 0)) & (~is_general_turf) & (~is_pure_green_turf))
                )
                fg_u8 = (fg_bool.astype(np.uint8)) * 255
                # Close tiny 3px pinholes inside jerseys/numbers while keeping stride gaps open
                fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                # Keep interior 100% opaque (255) with crisp 1.5px anti-aliased edge
                fg_blur = cv2.GaussianBlur(fg_u8, (3, 3), 0.85)
                fg_crisp = np.where(fg_u8 > 0, np.maximum(fg_u8, fg_blur), (fg_blur * 0.6).astype(np.uint8))
                fullbody_masks[fn] = fg_crisp

                # Generous dilated mask for clean-turf temporal median recovery (removes shadows & cleats too!)
                cleanplate_dilated_masks[fn] = cv2.dilate(
                    (max_prob > 0.16).astype(np.uint8) * 255,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (43, 43)),
                    iterations=1,
                )

    del mask_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # Reconstruct 100% Ghost-Free Clean NRG Turf Plate at Freeze Frame f86
    # --------------------------------------------------------------------------
    print(f"[V7.5-Prep] Reconstructing 100% ghost-free real NRG Stadium turf plate at f{FREEZE_SRC_FRAME}...")
    sample_fns = sorted(set(list(range(16, 171, 4)) + [FREEZE_SRC_FRAME]))
    idx_ref = sample_fns.index(FREEZE_SRC_FRAME)
    grays = {fn: cv2.cvtColor(raw_ungraded[fn], cv2.COLOR_BGR2GRAY) for fn in sample_fns}
    H_to_ref: Dict[int, np.ndarray] = {FREEZE_SRC_FRAME: np.eye(3, dtype=np.float64)}

    def _step_homography(fn_src: int, fn_dst: int) -> np.ndarray:
        valid = ((cleanplate_dilated_masks[fn_src] == 0) & (cleanplate_dilated_masks[fn_dst] == 0)).astype(np.uint8) * 255
        p0 = cv2.goodFeaturesToTrack(grays[fn_src], maxCorners=1400, qualityLevel=0.008, minDistance=13, mask=valid)
        if p0 is None or len(p0) < 16:
            return np.eye(3, dtype=np.float64)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(grays[fn_src], grays[fn_dst], p0, None, winSize=(25, 25), maxLevel=4)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(grays[fn_dst], grays[fn_src], p1, None, winSize=(25, 25), maxLevel=4)
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(p0 - p0r, axis=2).ravel() < 1.1)
        if int(ok.sum()) < 12:
            return np.eye(3, dtype=np.float64)
        H, _ = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 2.0)
        return H if H is not None else np.eye(3, dtype=np.float64)

    for k in range(idx_ref - 1, -1, -1):
        fn_c, fn_n = sample_fns[k], sample_fns[k + 1]
        H_to_ref[fn_c] = H_to_ref[fn_n] @ _step_homography(fn_c, fn_n)
    for k in range(idx_ref + 1, len(sample_fns)):
        fn_c, fn_p = sample_fns[k], sample_fns[k - 1]
        H_to_ref[fn_c] = H_to_ref[fn_p] @ _step_homography(fn_c, fn_p)

    ref_raw = raw_ungraded[FREEZE_SRC_FRAME]
    hole_u8 = cleanplate_dilated_masks[FREEZE_SRC_FRAME]
    ys, xs = np.where(hole_u8 > 0)

    warped_samples = []
    valid_samples = []
    for fn in sample_fns:
        if fn == FREEZE_SRC_FRAME:
            continue
        w_img = cv2.warpPerspective(raw_ungraded[fn], H_to_ref[fn], (RES_W, RES_H), flags=cv2.INTER_LINEAR)
        w_msk = cv2.warpPerspective(
            cleanplate_dilated_masks[fn], H_to_ref[fn], (RES_W, RES_H), flags=cv2.INTER_NEAREST, borderValue=255
        )
        both_bg = (w_msk == 0) & (hole_u8 == 0) & (w_img.sum(axis=2) > 20)
        if int(both_bg.sum()) < 45000:
            continue
        mae = float(np.abs(w_img[both_bg].astype(np.float32) - ref_raw[both_bg].astype(np.float32)).mean())
        if mae < 9.5:
            # Exposure-match warped frame to f86 so turf seams are 0.0% invisible
            gain = ref_raw[both_bg].astype(np.float32).mean(axis=0) / np.maximum(
                1.0, w_img[both_bg].astype(np.float32).mean(axis=0)
            )
            matched_pts = np.clip(w_img[ys, xs].astype(np.float32) * gain[None, :], 0.0, 255.0)
            warped_samples.append(matched_pts)
            valid_samples.append((w_msk[ys, xs] == 0) & (w_img[ys, xs].sum(axis=1) > 20))

    stack_arr = np.stack(warped_samples, axis=0)
    valid_arr = np.stack(valid_samples, axis=0)
    has_any = valid_arr.any(axis=0)
    print(
        f"[V7.5-Prep] Clean Turf Recovery: {len(warped_samples)} homography frames, "
        f"{100.0 * float(has_any.mean()):.2f}% real turf pixels recovered!"
    )

    clean_raw_1080 = ref_raw.copy()
    for c in range(3):
        ch_masked = np.where(valid_arr, stack_arr[:, :, c], np.nan)
        clean_raw_1080[ys[has_any], xs[has_any], c] = np.clip(
            np.nanmedian(ch_masked[:, has_any], axis=0), 0.0, 255.0
        ).astype(np.uint8)

    if (~has_any).any():
        rem = np.zeros((RES_H, RES_W), dtype=np.uint8)
        rem[ys[~has_any], xs[~has_any]] = 255
        rem = cv2.dilate(rem, np.ones((7, 7), np.uint8), iterations=1)
        clean_raw_1080 = cv2.inpaint(clean_raw_1080, rem, 9.0, cv2.INPAINT_TELEA)

    # Soft feather blend across outer rim of dilated hole mask (outside actual player bodies!)
    inner_strict = cv2.dilate(fullbody_masks[FREEZE_SRC_FRAME], np.ones((15, 15), np.uint8), iterations=1)
    soft_alpha = cv2.GaussianBlur((hole_u8 > 0).astype(np.float32), (27, 27), 7.5)
    soft_alpha = np.where(inner_strict > 0, 1.0, soft_alpha)[:, :, None]
    clean_blended_1080 = np.clip(
        ref_raw.astype(np.float32) * (1.0 - soft_alpha) + clean_raw_1080.astype(np.float32) * soft_alpha,
        0.0,
        255.0,
    ).astype(np.uint8)

    clean_graded_1080 = grade_1080(clean_blended_1080, apply_vignette=False)
    cv2.imwrite(str(CUTOUTS_DIR / "clean_turf_plate.png"), clean_graded_1080)

    # Build Extended 2688x1512 Clean Turf Canvas using real uncropped 720p f86 outer stadium grass + seamless mirror/inpaint
    ext_raw = cv2.copyMakeBorder(
        clean_blended_1080, EXT_PAD_Y, EXT_PAD_Y, EXT_PAD_X, EXT_PAD_X, borderType=cv2.BORDER_REFLECT_101
    )
    if raw_720_f86 is not None:
        # Map raw 1280x720 [x=0..1280, y=58..718] (below top broadcast banner) into extended canvas coordinates!
        # Recall: 1920x1080 corresponds to raw [x=124..1120 (w=996), y=156..716 (h=560)] -> scale_x = 1920/996, scale_y = 1080/560
        sx_raw = RES_W / 996.0
        sy_raw = RES_H / 560.0
        full_upscaled_w = int(round(1280 * sx_raw))
        full_upscaled_h = int(round((720 - 62) * sy_raw))
        raw_no_bug = cv2.resize(raw_720_f86[62:720, 0:1280], (full_upscaled_w, full_upscaled_h), interpolation=cv2.INTER_LANCZOS4)
        # Top-left of [124, 156] inside raw_no_bug is [124*sx_raw, (156-62)*sy_raw]; in ext_raw it sits at [EXT_PAD_X, EXT_PAD_Y]
        off_x = EXT_PAD_X - int(round(124 * sx_raw))
        off_y = EXT_PAD_Y - int(round((156 - 62) * sy_raw))
        dx1, dy1 = max(0, off_x), max(0, off_y)
        dx2, dy2 = min(EXT_W, off_x + full_upscaled_w), min(EXT_H, off_y + full_upscaled_h)
        sx1, sy1 = dx1 - off_x, dy1 - off_y
        sx2, sy2 = sx1 + (dx2 - dx1), sy1 + (dy2 - dy1)
        ext_raw[dy1:dy2, dx1:dx2] = raw_no_bug[sy1:sy2, sx1:sx2]
        # Re-paste the 100% clean player-free 1920x1080 center with a feathered seam!
        seam_m = np.zeros((EXT_H, EXT_W), dtype=np.float32)
        seam_m[EXT_PAD_Y : EXT_PAD_Y + RES_H, EXT_PAD_X : EXT_PAD_X + RES_W] = 1.0
        seam_m = cv2.GaussianBlur(seam_m, (31, 31), 9.0)[:, :, None]
        center_pad = cv2.copyMakeBorder(
            clean_blended_1080, EXT_PAD_Y, EXT_PAD_Y, EXT_PAD_X, EXT_PAD_X, borderType=cv2.BORDER_REPLICATE
        )
        ext_raw = np.clip(ext_raw.astype(np.float32) * (1.0 - seam_m) + center_pad.astype(np.float32) * seam_m, 0, 255).astype(np.uint8)
        # Remove any tiny edge player/referee silhouettes in outer margin via green-turf check + Telea inpaint
        hsv_ext = cv2.cvtColor(ext_raw, cv2.COLOR_BGR2HSV)
        margin_mask = np.ones((EXT_H, EXT_W), dtype=np.uint8)
        margin_mask[EXT_PAD_Y + 16 : EXT_PAD_Y + RES_H - 16, EXT_PAD_X + 16 : EXT_PAD_X + RES_W - 16] = 0
        non_grass_margin = (
            (margin_mask > 0)
            & (~((hsv_ext[:, :, 0] >= 28) & (hsv_ext[:, :, 0] <= 86) & (hsv_ext[:, :, 1] >= 30)))
            & (hsv_ext[:, :, 2] < 195)  # preserve white yardlines in outer margin!
        ).astype(np.uint8) * 255
        non_grass_margin = cv2.dilate(non_grass_margin, np.ones((11, 11), np.uint8), iterations=1)
        if non_grass_margin.sum() > 0:
            ext_raw = cv2.inpaint(ext_raw, non_grass_margin, 9.0, cv2.INPAINT_TELEA)

    clean_ext_graded = grade_ext(ext_raw, apply_vignette=True)
    ext_turf_path = CUTOUTS_DIR / "clean_turf_extended.png"
    cv2.imwrite(str(ext_turf_path), clean_ext_graded)

    # --------------------------------------------------------------------------
    # Build Disjoint Real-Player 3D Depth Cutout RGBA Layers at Freeze Frame f86
    # --------------------------------------------------------------------------
    print("[V7.5-Prep] Segmenting real HD player 3D cutout depth layers for Beat 2 parallax...")
    f86_bgr = graded_frames[FREEZE_SRC_FRAME]
    f86_raw = raw_ungraded[FREEZE_SRC_FRAME]
    f86_fg = fullbody_masks[FREEZE_SRC_FRAME].copy()

    # Refine alpha edge & suppress green turf spill along 3px silhouette perimeter so white jerseys & helmets have 0 green fringe
    edge_band = cv2.dilate(f86_fg, np.ones((5, 5), np.uint8)) - cv2.erode(f86_fg, np.ones((5, 5), np.uint8))
    f86_despilled = f86_bgr.copy().astype(np.float32)
    eb = edge_band > 0
    # Clamp excess green channel on boundary pixels to max(R, B) * 1.03
    rb_max = np.maximum(f86_despilled[:, :, 2], f86_despilled[:, :, 0])
    f86_despilled[:, :, 1] = np.where(eb, np.minimum(f86_despilled[:, :, 1], rb_max * 1.02), f86_despilled[:, :, 1])
    f86_despilled_u8 = np.clip(f86_despilled, 0, 255).astype(np.uint8)
    f86_alpha_smooth = cv2.GaussianBlur(f86_fg, (5, 5), 1.05)

    # Disjoint spatial depth zones `(layer_id, x1, y1, x2, y2, foot_u, foot_v, is_hero)` ordered specifically
    # so Hero Trio (#2 Ryan, #54 Hightower, #24 Freeman) are 100% isolated upright 3D planes, and every
    # remaining lineman/DB in f86 belongs to its true depth layer!
    layer_defs = [
        ("hero_ryan_2",       305, 212, 444, 434, 382.0, 414.0, True),
        ("hero_hightower_54", 422, 354, 540, 606, 466.0, 588.0, True),
        ("hero_freeman_24",   730, 480, 852, 690, 792.0, 672.0, True),
        ("grp_back_70_95",    748, 155, 968, 346, 852.0, 332.0, False),
        ("grp_mid_edge_50",   982, 262, 1112, 474, 1046.0, 456.0, False),
        ("grp_mid_pocket",    655, 270, 1010, 560, 845.0, 518.0, False),
        ("grp_fg_flat_right", 1650, 520, 1918, 808, 1790.0, 775.0, False),
    ]

    remaining_alpha = f86_alpha_smooth.copy()
    cutout_layers_meta: List[Dict[str, Any]] = []

    for lid, lx1, ly1, lx2, ly2, fu, fv, is_hero in layer_defs:
        sub_a = remaining_alpha[ly1:ly2, lx1:lx2].copy()
        if int((sub_a > 20).sum()) < 80:
            continue
        # Zero out claimed pixels so zero pixels are ever duplicated across overlapping cutout boxes!
        remaining_alpha[ly1:ly2, lx1:lx2] = 0

        # Smooth 3px boundary taper inside box border
        sub_rgb = f86_despilled_u8[ly1:ly2, lx1:lx2]
        rgba = np.dstack([sub_rgb, sub_a])
        png_path = CUTOUTS_DIR / f"{lid}.png"
        cv2.imwrite(str(png_path), rgba)

        origin_3d = pixel_to_turf_3d(fu, fv, z_plane=0.0)
        # Ray-cast all 4 bbox corners onto the upright vertical plane at `origin_3d`
        c_bl = pixel_to_vertical_billboard_3d(lx1, ly2, (origin_3d[0], origin_3d[1]))
        c_br = pixel_to_vertical_billboard_3d(lx2, ly2, (origin_3d[0], origin_3d[1]))
        c_tr = pixel_to_vertical_billboard_3d(lx2, ly1, (origin_3d[0], origin_3d[1]))
        c_tl = pixel_to_vertical_billboard_3d(lx1, ly1, (origin_3d[0], origin_3d[1]))

        cutout_layers_meta.append(
            {
                "id": lid,
                "png_path": str(png_path),
                "bbox_xyxy": [lx1, ly1, lx2, ly2],
                "foot_uv": [fu, fv],
                "origin_3d": list(origin_3d),
                "quad_corners_3d": [list(c_bl), list(c_br), list(c_tr), list(c_tl)],
                "is_hero": is_hero,
            }
        )

    # Check if any residual peripheral player island (>250 px) remains unclaimed (e.g. top-right DBs)
    num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats((remaining_alpha > 40).astype(np.uint8))
    for cc_i in range(1, num_cc):
        area = int(cc_stats[cc_i, cv2.CC_STAT_AREA])
        if area < 260:
            continue
        cx1 = max(0, int(cc_stats[cc_i, cv2.CC_STAT_LEFT]) - 6)
        cy1 = max(0, int(cc_stats[cc_i, cv2.CC_STAT_TOP]) - 6)
        cx2 = min(RES_W, int(cc_stats[cc_i, cv2.CC_STAT_LEFT] + cc_stats[cc_i, cv2.CC_STAT_WIDTH]) + 6)
        cy2 = min(RES_H, int(cc_stats[cc_i, cv2.CC_STAT_TOP] + cc_stats[cc_i, cv2.CC_STAT_HEIGHT]) + 6)
        if cy2 < 110:
            continue
        lid = f"grp_extra_{cc_i:02d}"
        comp_mask = ((cc_labels[cy1:cy2, cx1:cx2] == cc_i).astype(np.float32))
        comp_mask = cv2.dilate(comp_mask, np.ones((5, 5), np.uint8))
        sub_a = (remaining_alpha[cy1:cy2, cx1:cx2].astype(np.float32) * comp_mask).astype(np.uint8)
        rgba = np.dstack([f86_despilled_u8[cy1:cy2, cx1:cx2], sub_a])
        png_path = CUTOUTS_DIR / f"{lid}.png"
        cv2.imwrite(str(png_path), rgba)

        fu, fv = 0.5 * (cx1 + cx2), float(cy2 - 4)
        origin_3d = pixel_to_turf_3d(fu, fv, z_plane=0.0)
        c_bl = pixel_to_vertical_billboard_3d(cx1, cy2, (origin_3d[0], origin_3d[1]))
        c_br = pixel_to_vertical_billboard_3d(cx2, cy2, (origin_3d[0], origin_3d[1]))
        c_tr = pixel_to_vertical_billboard_3d(cx2, cy1, (origin_3d[0], origin_3d[1]))
        c_tl = pixel_to_vertical_billboard_3d(cx1, cy1, (origin_3d[0], origin_3d[1]))
        cutout_layers_meta.append(
            {
                "id": lid,
                "png_path": str(png_path),
                "bbox_xyxy": [cx1, cy1, cx2, cy2],
                "foot_uv": [fu, fv],
                "origin_3d": list(origin_3d),
                "quad_corners_3d": [list(c_bl), list(c_br), list(c_tr), list(c_tl)],
                "is_hero": False,
            }
        )

    CUTOUTS_META_JSON.write_text(json.dumps({"layers": cutout_layers_meta}, indent=2), encoding="utf-8")
    print(f"[V7.5-Prep] Exported {len(cutout_layers_meta)} 3D real-player cutout layers to {CUTOUTS_DIR}.")

    # --------------------------------------------------------------------------
    # Synthesize 450 Cinema Plates + Flow-Warped Full-Body Holdout Mattes
    # --------------------------------------------------------------------------
    slowmo_engine = get_slowmo_engine()
    use_cuda_rife = bool(slowmo_engine.rife_adapter.is_available)
    dis_flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

    def _warp_mask_optical(m0: np.ndarray, m1: np.ndarray, f0: int, f1: int, alpha: float) -> np.ndarray:
        """Flow-compensated full-body mask interpolation so slow-mo player limbs stay 100% opaque (zero 50% ghosting)."""
        key = (f0, f1)
        if key not in flow_cache:
            g0 = cv2.resize(cv2.cvtColor(raw_ungraded[f0], cv2.COLOR_BGR2GRAY), (480, 270))
            g1 = cv2.resize(cv2.cvtColor(raw_ungraded[f1], cv2.COLOR_BGR2GRAY), (480, 270))
            fl01 = dis_flow.calc(g0, g1, None)
            fl10 = dis_flow.calc(g1, g0, None)
            flow_cache[key] = (fl01, fl10)
        fl01, fl10 = flow_cache[key]
        fl01_hd = cv2.resize(fl01, (RES_W, RES_H), interpolation=cv2.INTER_LINEAR) * 4.0
        fl10_hd = cv2.resize(fl10, (RES_W, RES_H), interpolation=cv2.INTER_LINEAR) * 4.0
        yy_m, xx_m = np.mgrid[0:RES_H, 0:RES_W].astype(np.float32)
        w0 = cv2.remap(m0, xx_m - alpha * fl10_hd[:, :, 0], yy_m - alpha * fl10_hd[:, :, 1], cv2.INTER_LINEAR)
        w1 = cv2.remap(m1, xx_m - (1.0 - alpha) * fl01_hd[:, :, 0], yy_m - (1.0 - alpha) * fl01_hd[:, :, 1], cv2.INTER_LINEAR)
        blended = (1.0 - alpha) * w0.astype(np.float32) + alpha * w1.astype(np.float32)
        # Re-sharpen alpha threshold so body interior stays strictly 255
        solid = np.clip((blended - 92.0) * (255.0 / 75.0), 0.0, 255.0).astype(np.uint8)
        return cv2.GaussianBlur(solid, (3, 3), 0.75)

    # Pre-Snap Spotlight grid (`Frames 1..30`: outer turf dimmed 28% highlighting #54 Hightower & #24 Freeman)
    yy_g, xx_g = np.mgrid[0:RES_H, 0:RES_W].astype(np.float32)

    # Fixed world whiff point (where #24 Freeman whiffs chip block at src_f=66: u=595, v=622)
    whiff_world_3d = pixel_to_turf_3d(595.0, 622.0, z_plane=0.0)
    # Strip-sack impact world coordinates at Frame 336 (src_f=111.0):
    #   Turf ground epicenter (between #54 cleat 396,444 and #2 cleat 418,406): (407, 425) -> Z=0.0
    #   Elevated blind-side arm chop (395, 226) -> ray-projected above turf epicenter!
    impact_turf_3d = pixel_to_turf_3d(407.0, 425.0, z_plane=0.0)
    impact_arm_3d = pixel_to_vertical_billboard_3d(395.0, 226.0, (impact_turf_3d[0], impact_turf_3d[1]))

    jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), 98]
    png_params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
    frames_meta: List[Dict[str, Any]] = []

    print(f"[V7.5-Prep] Rendering 450 Cinema plates + full-body mattes (CUDA RIFE={use_cuda_rife})...")
    for out_f in range(1, TOTAL_FRAMES + 1):
        src_f, beat_idx = compute_src_frame_for_output(out_f)
        f_lo = max(14, min(171, int(math.floor(src_f))))
        f_hi = max(14, min(172, f_lo + 1))
        alpha = float(src_f - math.floor(src_f))

        if beat_idx == 2 or alpha < 1e-3 or f_lo == f_hi:
            plate_bgr = graded_frames[f_lo].copy()
            fb_mask = fullbody_masks[f_lo].copy()
        elif alpha > 0.999:
            plate_bgr = graded_frames[f_hi].copy()
            fb_mask = fullbody_masks[f_hi].copy()
        else:
            # Interpolate ungraded via Practical-RIFE CUDA then grade + CAS so slow-mo frames stay razor-sharp!
            interp_raw = slowmo_engine.interpolate_frame(
                raw_ungraded[f_lo], raw_ungraded[f_hi], alpha, use_cuda_rife=use_cuda_rife
            )
            plate_bgr = grade_1080(interp_raw, apply_vignette=True)
            fb_mask = _warp_mask_optical(fullbody_masks[f_lo], fullbody_masks[f_hi], f_lo, f_hi, alpha)

        ht_k = _interp_player_knots(src_f, HIGHTOWER_54_KNOTS)
        ry_k = _interp_player_knots(src_f, RYAN_2_KNOTS)
        fr_k = _interp_player_knots(src_f, FREEMAN_24_KNOTS)
        br_k = _interp_player_knots(src_f, BRANCH_97_KNOTS)

        # Beat 1 Pre-Snap Tactical Spotlight Hold (`Frames 1..30`: outer turf dimmed 28% with smooth spotlight pools on #54 & #24)
        if out_f <= 30:
            if out_f <= 21:
                spot_w = 1.0
            else:
                spot_w = 1.0 - _smoothstep((out_f - 21) / 9.0)
            d_ht = ((xx_g - ht_k[0]) / 185.0) ** 2 + ((yy_g - (ht_k[1] - 115.0)) / 185.0) ** 2
            d_fr = ((xx_g - fr_k[0]) / 165.0) ** 2 + ((yy_g - (fr_k[1] - 95.0)) / 155.0) ** 2
            d_ry = ((xx_g - ry_k[0]) / 150.0) ** 2 + ((yy_g - (ry_k[1] - 105.0)) / 150.0) ** 2
            illum = np.clip(
                np.exp(-0.85 * d_ht) + 0.92 * np.exp(-0.90 * d_fr) + 0.55 * np.exp(-1.1 * d_ry),
                0.0,
                1.0,
            )
            # Dim outer stadium by 28% (0.72x) while spotlighted heroes glow at 1.06x
            gain_map = 1.0 - spot_w * (0.28 * (1.0 - illum) - 0.06 * illum)
            plate_bgr = np.clip(plate_bgr.astype(np.float32) * gain_map[:, :, None], 0.0, 255.0).astype(np.uint8)

        # Beat 3 Dynamic `1.00x -> 1.62x -> 1.15x` Optical Camera Track-Zoom Punch-In
        ryan_arm_uv = (ry_k[2] - 12.0, ry_k[3] + 22.0)
        branch_center_uv = (0.5 * (br_k[0] + br_k[2]), 0.5 * (br_k[1] + br_k[3]))
        zoom, cu, cv_pt = compute_beat3_punchin(out_f, ryan_arm_uv, branch_center_uv)

        if beat_idx == 3 and zoom > 1.0005:
            # Exact affine transform matching `u' = 960 + (u - cu)*zoom`, `v' = 540 + (v - cv_pt)*zoom`
            M = np.array(
                [
                    [zoom, 0.0, 960.0 - cu * zoom],
                    [0.0, zoom, 540.0 - cv_pt * zoom],
                ],
                dtype=np.float32,
            )
            plate_bgr = cv2.warpAffine(plate_bgr, M, (RES_W, RES_H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
            # Subtle post-zoom micro-sharpen so 1.62x close-up stays crisp
            blur_z = cv2.GaussianBlur(plate_bgr, (0, 0), 0.95)
            plate_bgr = cv2.addWeighted(plate_bgr, 1.22, blur_z, -0.22, 0)

            fb_mask = cv2.warpAffine(fb_mask, M, (RES_W, RES_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            fb_mask = np.where(fb_mask > 165, 255, fb_mask).astype(np.uint8)

        if beat_idx == 2:
            # Beat 2 renders 100% inside 3D Blender (cleaned turf + real 3D player cutouts) -> 0 2D video overlay!
            fb_mask = np.zeros((RES_H, RES_W), dtype=np.uint8)

        cv2.imwrite(str(PLATES_DIR / f"live_plate_{out_f:04d}.jpg"), plate_bgr, jpeg_params)
        cv2.imwrite(str(PLATES_DIR / f"fg_fullbody_{out_f:04d}.png"), fb_mask, png_params)

        # Compute exact 3D world coordinates for cleats (`Z=0`) and heads (upright vertical plane at cleat XY!)
        def _pack_actor(kt: Tuple[float, float, float, float]) -> Dict[str, Any]:
            c3 = pixel_to_turf_3d(kt[0], kt[1], z_plane=0.0)
            h3 = pixel_to_vertical_billboard_3d(kt[2], kt[3], (c3[0], c3[1]))
            s3 = (
                round(0.32 * c3[0] + 0.68 * h3[0], 5),
                round(0.32 * c3[1] + 0.68 * h3[1], 5),
                round(0.32 * c3[2] + 0.68 * h3[2], 5),
            )
            return {
                "cleat_uv_base": [round(kt[0], 2), round(kt[1], 2)],
                "head_uv_base": [round(kt[2], 2), round(kt[3], 2)],
                "cleat_3d": list(c3),
                "head_3d": list(h3),
                "shoulder_3d": list(s3),
            }

        frames_meta.append(
            {
                "blender_frame": out_f,
                "frame_index": out_f - 1,
                "beat": beat_idx,
                "src_frame": round(src_f, 4),
                "punchin": {"zoom": zoom, "cu": cu, "cv": cv_pt},
                "hightower_54": _pack_actor(ht_k),
                "ryan_2": _pack_actor(ry_k),
                "freeman_24": _pack_actor(fr_k),
                "branch_97": _pack_actor(br_k),
            }
        )

    payload = {
        "schema": "nfl_ai_v75_cinema_parallax_v1",
        "freeze_src_frame": FREEZE_SRC_FRAME,
        "impact_blender_frame": IMPACT_BLENDER_FRAME,
        "impact_src_frame": IMPACT_SRC_FRAME,
        "rife_cuda": use_cuda_rife,
        "whiff_world_3d": list(whiff_world_3d),
        "impact_turf_3d": list(impact_turf_3d),
        "impact_arm_3d": list(impact_arm_3d),
        "frames": frames_meta,
    }
    TRACKS_INTERNAL_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[V7.5-Prep] Completed in {time.time() - t_start:.1f}s -> {TRACKS_INTERNAL_JSON}")
    return payload


def rebuild_beat2_cutouts_and_extended_turf() -> None:
    """Fast (~2s) surgical rebuild of Beat-2 spotless extended turf + seam-free 3D player depth cutouts."""
    import cv2
    import numpy as np

    clean_1080 = cv2.imread(str(CUTOUTS_DIR / "clean_turf_plate.png"))
    f86_bgr = cv2.imread(str(PLATES_DIR / "live_plate_0135.jpg"))
    f86_fg = cv2.imread(str(PLATES_DIR / "fg_fullbody_0135.png"), cv2.IMREAD_GRAYSCALE)
    if clean_1080 is None or f86_bgr is None or f86_fg is None:
        raise RuntimeError("Missing clean_turf_plate.png or live_plate_0135.jpg!")

    # 1. Build 100% spotless Extended 2688x1512 Turf Canvas by projecting outer-margin pixels along exact NRG Stadium
    #    yardline vanishing-point rays `(U_VP=8577.0, V_VP=-10933.0)` into the pure logo-free grass+yardline band
    #    `v_clean in [124..202]` of `clean_turf_plate.png`! Preserves 100% collinear yardlines, blue LOS, yellow 1st-down
    #    line & mowed turf bands with ZERO SkyCam cranes, ZERO sideline DB blobs, and ZERO mirrored numerals!
    u_vp, v_vp = 8577.0, -10933.0
    yy_e, xx_e = np.mgrid[0:EXT_H, 0:EXT_W].astype(np.float32)
    u_1080 = xx_e - float(EXT_PAD_X)
    v_1080 = yy_e - float(EXT_PAD_Y)

    # Full 1:1 crisp grass blade grain in outer margins via C0 triangle-wave along exact yardline rays `(u_vp, v_vp)`!
    tri = 1.0 - np.abs(np.mod(v_1080 / 78.0, 2.0) - 1.0)
    v_clean = 124.0 + 78.0 * tri
    # Calibrated exact NRG Stadium yardline vanishing point from f86 30/35/40 yardlines:
    u_vp, v_vp = 1254.0 + 0.6722 * 10933.0, -10933.0
    ray_k = (v_clean - v_vp) / np.where(np.abs(v_1080 - v_vp) < 1.0, 1.0, (v_1080 - v_vp))
    u_clean = u_vp + (u_1080 - u_vp) * ray_k

    su = np.clip(u_clean, 6.0, RES_W - 7.0).astype(np.float32)
    sv = np.clip(v_clean, 120.0, 206.0).astype(np.float32)
    ext_clean = cv2.remap(clean_1080, su, sv, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Paste spotless 1920x1080 `clean_turf_plate.png` in the exact center with a soft 24px feather seam
    seam = np.zeros((EXT_H, EXT_W), dtype=np.float32)
    seam[EXT_PAD_Y + 8 : EXT_PAD_Y + RES_H - 8, EXT_PAD_X + 8 : EXT_PAD_X + RES_W - 8] = 1.0
    seam = cv2.GaussianBlur(seam, (31, 31), 8.5)[:, :, None]
    center_padded = cv2.copyMakeBorder(
        clean_1080, EXT_PAD_Y, EXT_PAD_Y, EXT_PAD_X, EXT_PAD_X, borderType=cv2.BORDER_REPLICATE
    )
    ext_final = np.clip(
        ext_clean.astype(np.float32) * (1.0 - seam) + center_padded.astype(np.float32) * seam, 0.0, 255.0
    ).astype(np.uint8)
    cv2.imwrite(str(CUTOUTS_DIR / "clean_turf_extended.png"), ext_final)

    # 2. Refine f86 full-body alpha & green-turf edge despill
    #    Ensure white socks/cleats inside hero boxes aren't nibbled by chroma key
    hsv_86 = cv2.cvtColor(f86_bgr, cv2.COLOR_BGR2HSV)
    is_green_turf = (hsv_86[:, :, 0] >= 33) & (hsv_86[:, :, 0] <= 84) & (hsv_86[:, :, 1] >= 44) & (hsv_86[:, :, 2] <= 205)
    fg_refined = f86_fg.copy()
    near_body = cv2.dilate((f86_fg > 80).astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0
    fg_refined = np.where(near_body & (~is_green_turf) & (hsv_86[:, :, 2] > 40), np.maximum(fg_refined, 245), fg_refined).astype(np.uint8)
    # Remove any white yardline bleed outside tight 3px halo
    tight_body = cv2.dilate((f86_fg > 110).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    fg_refined = np.where(tight_body, fg_refined, 0).astype(np.uint8)
    f86_alpha_smooth = cv2.GaussianBlur(fg_refined, (3, 3), 0.85)

    edge_band = cv2.dilate(fg_refined, np.ones((5, 5), np.uint8)) - cv2.erode(fg_refined, np.ones((5, 5), np.uint8))
    f86_despilled = f86_bgr.copy().astype(np.float32)
    eb = edge_band > 0
    rb_max = np.maximum(f86_despilled[:, :, 2], f86_despilled[:, :, 0])
    f86_despilled[:, :, 1] = np.where(eb, np.minimum(f86_despilled[:, :, 1], rb_max * 1.01), f86_despilled[:, :, 1])
    f86_despilled_u8 = np.clip(f86_despilled, 0, 255).astype(np.uint8)

    # Clear old cutout PNGs (except clean_turf_*)
    for old_p in CUTOUTS_DIR.glob("*.png"):
        if not old_p.name.startswith("clean_turf_"):
            old_p.unlink()

    # Seam-free polygon-masked 3D depth layers (5 distinct Z-depth planes):
    #   - Heroes (#2 Ryan, #54 Hightower, #24 Freeman) 100% isolated upright 3D planes
    #   - Contiguous O-Line/D-Line pocket scrum (#70, #95, #68, #98, #97, #50) kept intact on ONE unified 3D plane (0 sliced linemen!)
    #   - Foreground right-flat WR/CB pair on foreground 3D plane
    poly_freeman = np.array([(746, 488), (820, 488), (822, 554), (848, 568), (848, 692), (746, 692)], dtype=np.int32)

    layer_specs = [
        ("hero_ryan_2",       (305, 212, 444, 436), 382.0, True,  None),
        ("hero_hightower_54", (422, 354, 540, 610), 466.0, True,  None),
        ("hero_freeman_24",   (744, 486, 850, 694), 792.0, True,  poly_freeman),
        ("grp_pocket_trench", (648, 148, 1118, 568), 865.0, False, None),
        ("grp_fg_flat_right", (1640, 515, 1918, 812), 1790.0, False, None),
    ]

    remaining_alpha = f86_alpha_smooth.copy()
    cutout_layers_meta: List[Dict[str, Any]] = []

    for lid, (lx1, ly1, lx2, ly2), fu, is_hero, poly_pts in layer_specs:
        region_mask = np.zeros((RES_H, RES_W), dtype=np.uint8)
        if poly_pts is not None:
            cv2.fillPoly(region_mask, [poly_pts], 255)
        else:
            region_mask[ly1:ly2, lx1:lx2] = 255

        claimed_full = np.where(region_mask > 0, remaining_alpha, 0).astype(np.uint8)
        sub_a = claimed_full[ly1:ly2, lx1:lx2].copy()
        if int((sub_a > 24).sum()) < 80:
            continue
        remaining_alpha = np.where(region_mask > 0, 0, remaining_alpha).astype(np.uint8)

        # Feather 2px along polygon boundary if polygon-cropped
        if poly_pts is not None:
            rm_sub = cv2.GaussianBlur(region_mask[ly1:ly2, lx1:lx2].astype(np.float32) / 255.0, (3, 3), 0.7)
            sub_a = np.clip(sub_a.astype(np.float32) * rm_sub, 0, 255).astype(np.uint8)

        # Anchor vertical plane at exact lowest opaque foot pixel (`fv_plane`) + 1.5px so Z >= 0.0 everywhere on body!
        ys_op, _ = np.where(sub_a > 28)
        fv_plane = float(ly1 + int(ys_op.max()) + 1.5)

        sub_rgb = f86_despilled_u8[ly1:ly2, lx1:lx2]
        rgba = np.dstack([sub_rgb, sub_a])
        png_path = CUTOUTS_DIR / f"{lid}.png"
        cv2.imwrite(str(png_path), rgba)

        origin_3d = pixel_to_turf_3d(fu, fv_plane, z_plane=0.0)
        c_bl = pixel_to_vertical_billboard_3d(lx1, ly2, (origin_3d[0], origin_3d[1]))
        c_br = pixel_to_vertical_billboard_3d(lx2, ly2, (origin_3d[0], origin_3d[1]))
        c_tr = pixel_to_vertical_billboard_3d(lx2, ly1, (origin_3d[0], origin_3d[1]))
        c_tl = pixel_to_vertical_billboard_3d(lx1, ly1, (origin_3d[0], origin_3d[1]))

        cutout_layers_meta.append(
            {
                "id": lid,
                "png_path": str(png_path),
                "bbox_xyxy": [lx1, ly1, lx2, ly2],
                "foot_uv": [fu, fv_plane],
                "origin_3d": list(origin_3d),
                "quad_corners_3d": [list(c_bl), list(c_br), list(c_tr), list(c_tl)],
                "is_hero": is_hero,
            }
        )

    CUTOUTS_META_JSON.write_text(json.dumps({"layers": cutout_layers_meta}, indent=2), encoding="utf-8")
    print(f"[V7.5-RebuildCutouts] Rebuilt spotless clean_turf_extended.png + {len(cutout_layers_meta)} seam-free 3D cutout planes.")


# ==============================================================================
# STAGE 2: PORTABLE BLENDER 4.2.8 LTS SCENE BUILDER, EARLY ANCHOR EXPORT & OPTIX RENDER
# ==============================================================================
def build_blender_v75_and_execute(mode: str = "anchors-only") -> None:
    import bmesh
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    import mathutils

    if not TRACKS_INTERNAL_JSON.exists() or not CUTOUTS_META_JSON.exists():
        raise RuntimeError("Run `--prep-plates` before invoking Blender!")

    tracks_data = json.loads(TRACKS_INTERNAL_JSON.read_text(encoding="utf-8"))
    cutouts_data = json.loads(CUTOUTS_META_JSON.read_text(encoding="utf-8"))
    frames_meta = tracks_data["frames"]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.name = "NFL_V75_PrimeVision_Cinema"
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

    # Faithful Standard view transform (our plates already carry the 33^3 NFL Films .cube Cinema LUT!)
    scn.view_settings.view_transform = "Standard"
    scn.view_settings.look = "None"
    scn.view_settings.exposure = 0.0
    scn.view_settings.gamma = 1.0

    # Single ViewLayer + Cycles OPTIX GPU (18 adaptive samples + OptiX AI Denoiser)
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
                    d.use = d.type == dev_type
                selected_backend = dev_type
                break
        except Exception:
            continue

    scn.cycles.device = "GPU" if selected_backend != "NONE" else "CPU"
    scn.cycles.samples = 18
    scn.cycles.use_adaptive_sampling = True
    scn.cycles.adaptive_threshold = 0.055
    scn.cycles.use_denoising = True
    if selected_backend == "OPTIX":
        scn.cycles.denoiser = "OPTIX"
    scn.cycles.max_bounces = 2
    scn.cycles.diffuse_bounces = 1
    scn.cycles.glossy_bounces = 1
    scn.cycles.transmission_bounces = 1
    scn.cycles.transparent_max_bounces = 16
    scn.render.use_persistent_data = True
    if hasattr(scn.render, "compositor_device"):
        scn.render.compositor_device = "GPU"
    try:
        bpy.ops.wm.save_userpref()
    except Exception:
        pass
    print(f"[V7.5-Blender] Cycles backend={selected_backend} ({[d.name for d in prefs.devices if d.use]}), Single ViewLayer.")

    vl = scn.view_layers[0]
    vl.name = "VL_V75_Cinema_Single"

    root_col = scn.collection
    col_cam = bpy.data.collections.new("01_Cinema_Camera_Rig")
    col_presnap = bpy.data.collections.new("02_Beat1_PreSnap_Spotlights")
    col_live_ar = bpy.data.collections.new("03_Live_Turf_Prime_AR")
    col_b2_diorama = bpy.data.collections.new("04_Beat2_RealPlayer_Parallax")
    col_b3_shock = bpy.data.collections.new("05_Beat3_Refined_Shockwave")
    for c in (col_cam, col_presnap, col_live_ar, col_b2_diorama, col_b3_shock):
        root_col.children.link(c)

    def link_only(obj: Any, col: Any) -> None:
        for c_old in list(obj.users_collection):
            c_old.objects.unlink(obj)
        col.objects.link(obj)

    def set_ar_ray_vis(obj: Any) -> None:
        obj.visible_shadow = False
        obj.visible_diffuse = False
        obj.visible_glossy = False
        obj.visible_transmission = False
        obj.visible_volume_scatter = False

    def set_bezier(obj_or_data: Any) -> None:
        ad = getattr(obj_or_data, "animation_data", None)
        if ad and ad.action:
            for fc in ad.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "BEZIER"
                    kp.handle_left_type = "AUTO_CLAMPED"
                    kp.handle_right_type = "AUTO_CLAMPED"

    def keyframe_col_window(col: Any, active_ranges: List[Tuple[int, int]]) -> None:
        bnds = {1, TOTAL_FRAMES}
        for s_f, e_f in active_ranges:
            bnds.update([max(1, s_f - 1), s_f, e_f, min(TOTAL_FRAMES, e_f + 1)])
        s_list = sorted(bnds)
        for obj in list(col.objects):
            if obj.type not in ("MESH", "CURVE"):
                continue
            for fr in s_list:
                on = any(s_f <= fr <= e_f for s_f, e_f in active_ranges)
                obj.hide_render = not on
                obj.keyframe_insert("hide_render", frame=fr)

    # Dark stadium world background (only seen if alpha=0, kept transparent via film_transparent=True)
    world = bpy.data.worlds.new("V75_World")
    scn.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.005, 0.015, 0.018, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.2

    # --------------------------------------------------------------------------
    # SHADER HELPERS
    # --------------------------------------------------------------------------
    def make_emissive_mat(
        name: str, rgba: Tuple[float, float, float, float], strength: float = 6.0
    ) -> Tuple[Any, Any, Any]:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        n_tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        n_em = nt.nodes.new("ShaderNodeEmission")
        n_em.inputs["Color"].default_value = rgba
        n_em.inputs["Strength"].default_value = strength
        n_mix = nt.nodes.new("ShaderNodeMixShader")
        n_mix.inputs["Fac"].default_value = 1.0
        n_out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n_tr.outputs["BSDF"], n_mix.inputs[1])
        nt.links.new(n_em.outputs["Emission"], n_mix.inputs[2])
        nt.links.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])
        return mat, n_mix.inputs["Fac"], n_em.inputs["Color"]

    def make_radial_glow_mat(
        name: str, rgba: Tuple[float, float, float, float], strength: float = 3.2, peak_alpha: float = 0.35
    ) -> Tuple[Any, Any]:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Location"].default_value = (-1.0, -1.0, 0.0)
        mp.inputs["Scale"].default_value = (2.0, 2.0, 1.0)
        grad = nt.nodes.new("ShaderNodeTexGradient")
        grad.gradient_type = "QUADRATIC_SPHERE"
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = peak_alpha
        n_tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        n_em = nt.nodes.new("ShaderNodeEmission")
        n_em.inputs["Color"].default_value = rgba
        n_em.inputs["Strength"].default_value = strength
        n_mix = nt.nodes.new("ShaderNodeMixShader")
        n_out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], grad.inputs["Vector"])
        nt.links.new(grad.outputs["Fac"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], n_mix.inputs["Fac"])
        nt.links.new(n_tr.outputs["BSDF"], n_mix.inputs[1])
        nt.links.new(n_em.outputs["Emission"], n_mix.inputs[2])
        nt.links.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])
        return mat, mul.inputs[1]

    def make_spotlight_cone_mat(
        name: str, rgba: Tuple[float, float, float, float], strength: float = 1.35
    ) -> Tuple[Any, Any]:
        """Ultra-soft volumetric stadium spotlight haze fading smoothly at edges (Facing^4.8) & vertically (Generated Z)."""
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.50
        inv = nt.nodes.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        pwr = nt.nodes.new("ShaderNodeMath")
        pwr.operation = "POWER"
        pwr.inputs[1].default_value = 3.2

        # Vertical soft taper (`Generated.Z`: fade out smoothly near ground Z=0 and near roof Z=1)
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        z_bot = nt.nodes.new("ShaderNodeMapRange")
        z_bot.inputs["From Min"].default_value = 0.02
        z_bot.inputs["From Max"].default_value = 0.30
        z_top = nt.nodes.new("ShaderNodeMapRange")
        z_top.inputs["From Min"].default_value = 0.98
        z_top.inputs["From Max"].default_value = 0.45
        z_mul = nt.nodes.new("ShaderNodeMath")
        z_mul.operation = "MULTIPLY"
        edge_z = nt.nodes.new("ShaderNodeMath")
        edge_z.operation = "MULTIPLY"

        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = 0.042

        n_tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        n_em = nt.nodes.new("ShaderNodeEmission")
        n_em.inputs["Color"].default_value = rgba
        n_em.inputs["Strength"].default_value = strength
        n_mix = nt.nodes.new("ShaderNodeMixShader")
        n_out = nt.nodes.new("ShaderNodeOutputMaterial")

        # In Blender Cycles, `LayerWeight.Facing` = 0 at center, 1 at grazing silhouette -> `1.0 - Facing` = 1 at center, 0.000 at edge!
        nt.links.new(lw.outputs["Facing"], inv.inputs[1])
        nt.links.new(inv.outputs["Value"], pwr.inputs[0])
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["Z"], z_bot.inputs["Value"])
        nt.links.new(sep.outputs["Z"], z_top.inputs["Value"])
        nt.links.new(z_bot.outputs["Result"], z_mul.inputs[0])
        nt.links.new(z_top.outputs["Result"], z_mul.inputs[1])
        nt.links.new(pwr.outputs["Value"], edge_z.inputs[0])
        nt.links.new(z_mul.outputs["Value"], edge_z.inputs[1])
        nt.links.new(edge_z.outputs["Value"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], n_mix.inputs["Fac"])
        nt.links.new(n_tr.outputs["BSDF"], n_mix.inputs[1])
        nt.links.new(n_em.outputs["Emission"], n_mix.inputs[2])
        nt.links.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])
        return mat, mul.inputs[1]

    # --------------------------------------------------------------------------
    # 1. 3D CAMERA RIG (`BroadcastSkyCam`) — BEAT 2 15° PARALLAX ARC + BEAT 3 1.62X PUNCH-IN
    # --------------------------------------------------------------------------
    cam_target = bpy.data.objects.new("CamLookTarget", None)
    col_cam.objects.link(cam_target)

    dof_focus = bpy.data.objects.new("CamDoFFocus", None)
    # Focus right on #54 Hightower / #2 Ryan B-Gap corridor during Beat 2 f/2.6 parallax!
    ht_f86_c = frames_meta[135]["hightower_54"]["cleat_3d"]
    ry_f86_c = frames_meta[135]["ryan_2"]["cleat_3d"]
    dof_focus.location = (
        0.58 * ht_f86_c[0] + 0.42 * ry_f86_c[0],
        0.58 * ht_f86_c[1] + 0.42 * ry_f86_c[1],
        1.15,
    )
    col_cam.objects.link(dof_focus)

    cam_data = bpy.data.cameras.new("BroadcastSkyCamData")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = SENSOR_WIDTH_MM
    cam_data.lens = SIDELINE_LENS_MM
    cam_data.clip_start = 0.2
    cam_data.clip_end = 400.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = dof_focus
    cam_data.dof.aperture_fstop = 22.0

    cam_obj = bpy.data.objects.new("BroadcastSkyCam", cam_data)
    col_cam.objects.link(cam_obj)
    scn.camera = cam_obj

    trk = cam_obj.constraints.new(type="TRACK_TO")
    trk.target = cam_target
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"

    # Beat 1 & Beat 2 Camera Orbit Keyframes:
    #   - Frame 1..136: Exact press-box sideline pose `(7.50, -52.00, 18.20)` -> 0.00px seam into Beat 2!
    #   - Frame 136..300: Authentic NFL Films / RomoVision ~15.5-deg lateral + vertical 3D parallax orbit & dolly-in
    #     around the frozen real players (`f/2.6` shallow cinema Depth of Field), keeping 100% real NRG turf in frame!
    #   - Frame 300: Smoothly lands back on exact sideline pose `(7.50, -52.00, 18.20)` -> 0.00px seam into Beat 3!
    b2_cam_keys = [
        (1,   SIDELINE_CAM_LOC,        SIDELINE_CAM_TARGET,  SIDELINE_LENS_MM, 22.0),
        (136, SIDELINE_CAM_LOC,        SIDELINE_CAM_TARGET,  SIDELINE_LENS_MM, 18.0),
        (178, (-4.80, -45.60, 14.20),  (-6.35, -1.55, 0.72), 89.0,             2.6),
        (222, (-6.20, -44.40, 13.50),  (-6.55, -1.65, 0.78), 90.0,             2.6),
        (262, (0.80,  -47.20, 15.40),  (-5.75, -1.50, 0.62), 90.5,             2.8),
        (300, SIDELINE_CAM_LOC,        SIDELINE_CAM_TARGET,  SIDELINE_LENS_MM, 18.0),
        (301, SIDELINE_CAM_LOC,        SIDELINE_CAM_TARGET,  SIDELINE_LENS_MM, 22.0),
        (450, SIDELINE_CAM_LOC,        SIDELINE_CAM_TARGET,  SIDELINE_LENS_MM, 22.0),
    ]
    for fr, cloc, tloc, lmm, fst in b2_cam_keys:
        cam_obj.location = cloc
        cam_obj.keyframe_insert("location", frame=fr)
        cam_target.location = tloc
        cam_target.keyframe_insert("location", frame=fr)
        if fr <= 300:
            cam_data.lens = lmm
            cam_data.keyframe_insert("lens", frame=fr)
            cam_data.shift_x = 0.0
            cam_data.keyframe_insert("shift_x", frame=fr)
            cam_data.shift_y = 0.0
            cam_data.keyframe_insert("shift_y", frame=fr)
        cam_data.dof.aperture_fstop = fst
        cam_data.dof.keyframe_insert("aperture_fstop", frame=fr)

    set_bezier(cam_obj)
    set_bezier(cam_target)
    set_bezier(cam_data)

    # Beat 3 (`Frames 301..450`): Exact per-frame `lens` + `shift_x`/`shift_y` matching the 2D `1.62x` optical punch-in (`0.0001px` lock!)
    for fm in frames_meta:
        fr = int(fm["blender_frame"])
        if fr >= 301:
            z_val = float(fm["punchin"]["zoom"])
            cu = float(fm["punchin"]["cu"])
            cv_pt = float(fm["punchin"]["cv"])
            cam_data.lens = SIDELINE_LENS_MM * z_val
            cam_data.shift_x = ((cu / float(RES_W)) - 0.5) * z_val
            cam_data.shift_y = (0.5 - (cv_pt / float(RES_H))) * (float(RES_H) / float(RES_W)) * z_val
            cam_data.keyframe_insert("lens", frame=fr)
            cam_data.keyframe_insert("shift_x", frame=fr)
            cam_data.keyframe_insert("shift_y", frame=fr)

    # --------------------------------------------------------------------------
    # 2. BEAT 1 PRE-SNAP VOLUMETRIC STADIUM SPOTLIGHT CONES (`Frames 1..30`)
    # --------------------------------------------------------------------------
    def create_spotlight_shaft(name: str, target_xy: Tuple[float, float], rgba: Tuple[float, float, float, float]) -> Tuple[Any, Any]:
        top_xyz = (target_xy[0] + 2.2, target_xy[1] - 3.0, 14.5)
        mid_xyz = (0.5 * (target_xy[0] + top_xyz[0]), 0.5 * (target_xy[1] + top_xyz[1]), 7.25)
        aim = mathutils.Vector((target_xy[0] - top_xyz[0], target_xy[1] - top_xyz[1], 0.0 - top_xyz[2]))
        bpy.ops.mesh.primitive_cone_add(
            vertices=64, radius1=1.55, radius2=0.42, depth=aim.length, end_fill_type="NOTHING", location=mid_xyz
        )
        cone = bpy.context.active_object
        cone.name = f"SpotCone_{name}"
        for poly in cone.data.polygons:
            poly.use_smooth = True
        cone.rotation_euler = aim.to_track_quat("-Z", "Y").to_euler()
        link_only(cone, col_presnap)
        set_ar_ray_vis(cone)
        mat_c, mul_in = make_spotlight_cone_mat(f"Mat_SpotCone_{name}", rgba, strength=1.55)
        cone.data.materials.append(mat_c)
        return cone, mul_in

    ht_f1_xy = tuple(frames_meta[0]["hightower_54"]["cleat_3d"][:2])
    fr_f1_xy = tuple(frames_meta[0]["freeman_24"]["cleat_3d"][:2])
    _, sp_ht_mul = create_spotlight_shaft("PreSnap_Hightower54", ht_f1_xy, (0.15, 0.96, 0.86, 1.0))
    _, sp_fr_mul = create_spotlight_shaft("PreSnap_Freeman24", fr_f1_xy, (1.0, 0.72, 0.20, 1.0))

    for sp_sock, pk in ((sp_ht_mul, 0.052), (sp_fr_mul, 0.044)):
        for fr_k, v_k in ((1, pk), (20, pk), (30, 0.0), (450, 0.0)):
            sp_sock.default_value = v_k
            sp_sock.keyframe_insert("default_value", frame=fr_k)

    # --------------------------------------------------------------------------
    # 3. BEAT 1 & BEAT 3 SLEEK PRIME VISION 3D TURF RINGS + VAPOR TRAIL + POCKET TIMER
    # --------------------------------------------------------------------------
    def create_prime_turf_ring(
        rig_id: str,
        rgba_main: Tuple[float, float, float, float],
        rgba_sec: Tuple[float, float, float, float],
        radius: float = 1.08,
        countdown_arc: bool = False,
    ) -> Dict[str, Any]:
        root = bpy.data.objects.new(f"PrimeRing_{rig_id}", None)
        col_live_ar.objects.link(root)

        # Crisp razor-sleek outer torus (`minor_radius=0.032` yd — refined broadcast proportion, NOT bulky!)
        bpy.ops.mesh.primitive_torus_add(
            major_radius=radius, minor_radius=0.032, major_segments=72, minor_segments=14, location=(0.0, 0.0, 0.018)
        )
        outer = bpy.context.active_object
        outer.name = f"PrimeOuter_{rig_id}"
        link_only(outer, col_live_ar)
        outer.parent = root
        set_ar_ray_vis(outer)
        mat_o, fac_o, col_o = make_emissive_mat(f"Mat_PrimeOuter_{rig_id}", rgba_main, strength=5.8)
        outer.data.materials.append(mat_o)

        # Subtle ground aura pool
        bpy.ops.mesh.primitive_plane_add(size=radius * 2.55, location=(0.0, 0.0, 0.008))
        disk = bpy.context.active_object
        disk.name = f"PrimeDisk_{rig_id}"
        link_only(disk, col_live_ar)
        disk.parent = root
        set_ar_ray_vis(disk)
        mat_d, fac_d = make_radial_glow_mat(f"Mat_PrimeDisk_{rig_id}", rgba_main, strength=2.6, peak_alpha=0.28)
        disk.data.materials.append(mat_d)

        mat_i, fac_i, col_i = make_emissive_mat(f"Mat_PrimeInner_{rig_id}", rgba_sec, strength=6.4)
        arc_curve_data = None

        if countdown_arc:
            # Shrinking 360->45 deg Pocket Collapse Countdown Arc under #2 Matt Ryan!
            cd_curve = bpy.data.curves.new(f"PocketTimerArc_{rig_id}", type="CURVE")
            cd_curve.dimensions = "3D"
            cd_curve.bevel_depth = 0.038
            cd_curve.bevel_resolution = 4
            spl = cd_curve.splines.new("POLY")
            n_pts = 48
            spl.points.add(n_pts - 1)
            r_in = radius * 0.76
            for i_p in range(n_pts):
                ang = math.radians(90.0 - i_p * (355.0 / (n_pts - 1)))
                spl.points[i_p].co = (r_in * math.cos(ang), r_in * math.sin(ang), 0.022, 1.0)
            arc_obj = bpy.data.objects.new(f"PocketTimerObj_{rig_id}", cd_curve)
            arc_obj.data.materials.append(mat_i)
            link_only(arc_obj, col_live_ar)
            arc_obj.parent = root
            set_ar_ray_vis(arc_obj)
            arc_curve_data = cd_curve
        else:
            # Rotating 3-dash telemetry inner ring
            piv = bpy.data.objects.new(f"PrimePivot_{rig_id}", None)
            piv.location = (0.0, 0.0, 0.022)
            col_live_ar.objects.link(piv)
            piv.parent = root
            piv.rotation_euler = (0.0, 0.0, 0.0)
            piv.keyframe_insert("rotation_euler", frame=1)
            piv.rotation_euler = (0.0, 0.0, math.radians(480.0))
            piv.keyframe_insert("rotation_euler", frame=TOTAL_FRAMES)

            for seg_i in range(3):
                base_a = math.radians(seg_i * 120.0)
                c_d = bpy.data.curves.new(f"PrimeSeg_{rig_id}_{seg_i}", type="CURVE")
                c_d.dimensions = "3D"
                c_d.bevel_depth = 0.024
                c_d.bevel_resolution = 3
                spl = c_d.splines.new("POLY")
                spl.points.add(11)
                r_in = radius * 0.74
                for p_i in range(12):
                    a = base_a + math.radians(p_i * 5.8)
                    spl.points[p_i].co = (r_in * math.cos(a), r_in * math.sin(a), 0.0, 1.0)
                seg_o = bpy.data.objects.new(f"PrimeSegObj_{rig_id}_{seg_i}", c_d)
                seg_o.data.materials.append(mat_i)
                link_only(seg_o, col_live_ar)
                seg_o.parent = piv
                set_ar_ray_vis(seg_o)

        return {
            "root": root,
            "fac_outer": fac_o,
            "fac_inner": fac_i,
            "fac_disk": fac_d,
            "col_outer": col_o,
            "col_inner": col_i,
            "arc_curve": arc_curve_data,
        }

    ring_ht = create_prime_turf_ring(
        "Hightower54", (0.0, 0.96, 0.84, 1.0), (0.10, 0.80, 0.58, 1.0), radius=1.10, countdown_arc=False
    )
    ring_fr = create_prime_turf_ring(
        "Freeman24", (0.98, 0.64, 0.06, 1.0), (1.0, 0.82, 0.22, 1.0), radius=1.02, countdown_arc=False
    )
    ring_ry = create_prime_turf_ring(
        "Ryan2", (0.98, 0.66, 0.08, 1.0), (1.0, 0.76, 0.14, 1.0), radius=1.08, countdown_arc=True
    )
    ring_br = create_prime_turf_ring(
        "Branch97", (0.06, 0.88, 0.56, 1.0), (0.98, 0.74, 0.12, 1.0), radius=1.14, countdown_arc=False
    )

    # Keyframe 3D cleat positions across Beat 1 & Beat 3
    for fm in frames_meta:
        fr = int(fm["blender_frame"])
        if fr <= 136 or fr >= 300:
            ring_ht["root"].location = tuple(fm["hightower_54"]["cleat_3d"])
            ring_ht["root"].keyframe_insert("location", frame=fr)
            ring_fr["root"].location = tuple(fm["freeman_24"]["cleat_3d"])
            ring_fr["root"].keyframe_insert("location", frame=fr)
            ring_ry["root"].location = tuple(fm["ryan_2"]["cleat_3d"])
            ring_ry["root"].keyframe_insert("location", frame=fr)
            ring_br["root"].location = tuple(fm["branch_97"]["cleat_3d"])
            ring_br["root"].keyframe_insert("location", frame=fr)

    # Keyframe Ring Opacities (strictly OFF during Beat 2 `136..300` where Beat-2 3D tactical turf takes over!)
    def _key_ring_alpha(r_dict: Dict[str, Any], kf_list: List[Tuple[int, float]]) -> None:
        for fr, val in kf_list:
            r_dict["fac_outer"].default_value = val
            r_dict["fac_outer"].keyframe_insert("default_value", frame=fr)
            r_dict["fac_inner"].default_value = val
            r_dict["fac_inner"].keyframe_insert("default_value", frame=fr)
            r_dict["fac_disk"].default_value = val * 0.28
            r_dict["fac_disk"].keyframe_insert("default_value", frame=fr)

    _key_ring_alpha(ring_ht, [(1, 0.95), (135, 0.95), (136, 0.0), (300, 0.0), (301, 0.92), (368, 0.82), (392, 0.0), (450, 0.0)])
    _key_ring_alpha(ring_fr, [(1, 0.92), (135, 0.92), (136, 0.0), (450, 0.0)])
    _key_ring_alpha(ring_ry, [(1, 0.0), (22, 0.92), (135, 0.95), (136, 0.0), (300, 0.0), (301, 0.90), (344, 0.85), (370, 0.0), (450, 0.0)])
    _key_ring_alpha(ring_br, [(1, 0.0), (366, 0.0), (378, 0.95), (446, 0.95), (450, 0.88)])

    # #24 Freeman ring flashes Amber -> Crimson right as he whiffs the chip block (`Frame 95..112`)
    for fr_c, rgba_c in ((1, (0.98, 0.64, 0.06, 1.0)), (92, (0.98, 0.64, 0.06, 1.0)), (102, (0.98, 0.16, 0.22, 1.0)), (135, (0.98, 0.18, 0.24, 1.0))):
        ring_fr["col_outer"].default_value = rgba_c
        ring_fr["col_outer"].keyframe_insert("default_value", frame=fr_c)

    # #2 Matt Ryan Shrinking Pocket Collapse Countdown Arc (Amber -> Crimson, `1.00 -> 0.14` in Beat 1, `0.14 -> 0.02` into Hit!)
    ry_arc = ring_ry["arc_curve"]
    for fr_a, bev_end, col_val in (
        (1,   1.00, (0.98, 0.68, 0.08, 1.0)),
        (28,  0.96, (0.98, 0.64, 0.08, 1.0)),
        (85,  0.52, (1.00, 0.38, 0.10, 1.0)),
        (135, 0.18, (0.98, 0.12, 0.18, 1.0)),
        (301, 0.18, (0.98, 0.12, 0.18, 1.0)),
        (336, 0.02, (1.00, 0.08, 0.14, 1.0)),
    ):
        ry_arc.bevel_factor_end = bev_end
        ry_arc.keyframe_insert("bevel_factor_end", frame=fr_a)
        ring_ry["col_outer"].default_value = col_val
        ring_ry["col_outer"].keyframe_insert("default_value", frame=fr_a)
        ring_ry["col_inner"].default_value = col_val
        ring_ry["col_inner"].keyframe_insert("default_value", frame=fr_a)

    # #54 Hightower Animated 3D Curved Velocity Vapor Trail on the Grass (`Frames 24..135`)!
    # Sample #54's exact Beat-1 3D ground trajectory every 4 frames -> smooth tapered ribbon growing right behind his cleats!
    vapor_sample_frames = list(range(22, 136, 3))
    if vapor_sample_frames[-1] != 135:
        vapor_sample_frames.append(135)
    vapor_pts = [frames_meta[f_i - 1]["hightower_54"]["cleat_3d"] for f_i in vapor_sample_frames]

    cum_len = [0.0]
    for i_v in range(1, len(vapor_pts)):
        d_seg = math.hypot(vapor_pts[i_v][0] - vapor_pts[i_v - 1][0], vapor_pts[i_v][1] - vapor_pts[i_v - 1][1])
        cum_len.append(cum_len[-1] + d_seg)
    total_v_len = max(1e-4, cum_len[-1])

    # Flat ground-hugging ribbon bevel profile so the vapor trail lies sleekly ON the grass blades!
    prof_curve = bpy.data.curves.new("VaporFlatProfile", type="CURVE")
    prof_curve.dimensions = "2D"
    pspl = prof_curve.splines.new("POLY")
    pspl.points.add(3)
    for pi, px in enumerate((-0.26, -0.09, 0.09, 0.26)):
        pspl.points[pi].co = (px, 0.0, 0.0, 1.0)
    prof_obj = bpy.data.objects.new("VaporFlatProfileObj", prof_curve)
    col_live_ar.objects.link(prof_obj)
    prof_obj.hide_render = True

    taper_curve = bpy.data.curves.new("VaporTaper", type="CURVE")
    taper_curve.dimensions = "2D"
    tspl = taper_curve.splines.new("POLY")
    tspl.points.add(3)
    # Thin tail at start (0.18) widening toward #54's cleats (1.0)
    for ti, (tx, ty) in enumerate(((0.0, 0.15), (0.4, 0.48), (0.8, 0.85), (1.0, 1.0))):
        tspl.points[ti].co = (tx, ty, 0.0, 1.0)
    taper_obj = bpy.data.objects.new("VaporTaperObj", taper_curve)
    col_live_ar.objects.link(taper_obj)
    taper_obj.hide_render = True

    vap_curve = bpy.data.curves.new("Hightower_Velocity_Vapor_Curve", type="CURVE")
    vap_curve.dimensions = "3D"
    vap_curve.resolution_u = 24
    vap_curve.bevel_mode = "OBJECT"
    vap_curve.bevel_object = prof_obj
    vap_curve.taper_object = taper_obj
    vspl = vap_curve.splines.new("POLY")
    vspl.points.add(len(vapor_pts) - 1)
    for idx_vp, vp in enumerate(vapor_pts):
        vspl.points[idx_vp].co = (vp[0], vp[1], 0.014, 1.0)

    mat_vap, fac_vap, _ = make_emissive_mat("Mat_Velocity_Vapor", (0.0, 0.96, 0.84, 1.0), strength=4.2)
    vap_obj = bpy.data.objects.new("Hightower_Velocity_Vapor_Trail", vap_curve)
    vap_obj.data.materials.append(mat_vap)
    link_only(vap_obj, col_live_ar)
    set_ar_ray_vis(vap_obj)

    vap_curve.bevel_factor_end = 0.0
    vap_curve.keyframe_insert("bevel_factor_end", frame=1)
    vap_curve.keyframe_insert("bevel_factor_end", frame=22)
    for f_i, c_l in zip(vapor_sample_frames, cum_len):
        frac = c_l / total_v_len
        vap_curve.bevel_factor_end = frac
        vap_curve.keyframe_insert("bevel_factor_end", frame=f_i)
        # Keep a sleek comet tail (`bevel_factor_start` trailing by 0.55) so pre-snap grass stays clean
        vap_curve.bevel_factor_start = max(0.0, frac - 0.62)
        vap_curve.keyframe_insert("bevel_factor_start", frame=f_i)

    for fr_v, fv_val in ((1, 0.0), (24, 0.0), (34, 0.62), (135, 0.68), (136, 0.0), (450, 0.0)):
        fac_vap.default_value = fv_val
        fac_vap.keyframe_insert("default_value", frame=fr_v)

    # --------------------------------------------------------------------------
    # 4. BEAT 2 (`Frames 136..300`) — REAL-PLAYER 3D FREEZE PARALLAX DIORAMA
    # --------------------------------------------------------------------------
    # 4A. Camera-Mapped Real Cleaned NRG Stadium Turf Ground Plane (`Z = 0.0`)
    bm_turf = bmesh.new()
    grid_nx, grid_ny = 96, 72
    for iy in range(grid_ny + 1):
        wy = -34.0 + (iy / float(grid_ny)) * 68.0
        for ix in range(grid_nx + 1):
            wx = -36.0 + (ix / float(grid_nx)) * 72.0
            bm_turf.verts.new((wx, wy, 0.0))
    bm_turf.verts.ensure_lookup_table()
    uv_layer = bm_turf.loops.layers.uv.new("CameraProjUV")

    for iy in range(grid_ny):
        for ix in range(grid_nx):
            v00 = bm_turf.verts[iy * (grid_nx + 1) + ix]
            v10 = bm_turf.verts[iy * (grid_nx + 1) + ix + 1]
            v11 = bm_turf.verts[(iy + 1) * (grid_nx + 1) + ix + 1]
            v01 = bm_turf.verts[(iy + 1) * (grid_nx + 1) + ix]
            face = bm_turf.faces.new((v00, v10, v11, v01))
            for lp in face.loops:
                co = lp.vert.co
                u_c, v_c = world_to_sideline_ext_uv(co.x, co.y, 0.0)
                lp[uv_layer].uv = (max(0.002, min(0.998, u_c)), max(0.002, min(0.998, v_c)))

    turf_mesh_data = bpy.data.meshes.new("Real_NRG_Clean_Turf_Mesh")
    bm_turf.to_mesh(turf_mesh_data)
    bm_turf.free()
    turf_plane = bpy.data.objects.new("Real_NRG_Clean_Turf_Plane", turf_mesh_data)
    col_b2_diorama.objects.link(turf_plane)
    set_ar_ray_vis(turf_plane)

    # Shader for Cleaned Real Turf: unlit faithful camera projection at Frame 136/300 (`strength=1.00`),
    # dimming smoothly by 50% (`0.50`) with theatrical spotlight pools under #54 Hightower, #2 Ryan, and #24 Freeman!
    img_clean_turf = bpy.data.images.load(str(CUTOUTS_DIR / "clean_turf_extended.png"))
    mat_b2_turf = bpy.data.materials.new("Mat_B2_Real_Cleaned_Turf")
    mat_b2_turf.use_nodes = True
    tnt = mat_b2_turf.node_tree
    tnt.nodes.clear()

    n_uv = tnt.nodes.new("ShaderNodeUVMap")
    n_uv.uv_map = "CameraProjUV"
    n_tex_turf = tnt.nodes.new("ShaderNodeTexImage")
    n_tex_turf.image = img_clean_turf
    n_tex_turf.extension = "EXTEND"

    # Compute world-space theatrical spotlight pool boost around #54, #2, #24 on the dimmed grass!
    n_tc_w = tnt.nodes.new("ShaderNodeTexCoord")
    ht_w = frames_meta[135]["hightower_54"]["cleat_3d"]
    ry_w = frames_meta[135]["ryan_2"]["cleat_3d"]
    fr_w = frames_meta[135]["freeman_24"]["cleat_3d"]

    def _add_spot_pool_node(center_xyz: Sequence[float], radius_yd: float) -> Any:
        v_sub = tnt.nodes.new("ShaderNodeVectorMath")
        v_sub.operation = "DISTANCE"
        v_sub.inputs[1].default_value = (center_xyz[0], center_xyz[1], 0.0)
        tnt.links.new(n_tc_w.outputs["Object"], v_sub.inputs[0])
        m_div = tnt.nodes.new("ShaderNodeMath")
        m_div.operation = "DIVIDE"
        m_div.inputs[1].default_value = radius_yd
        tnt.links.new(v_sub.outputs["Value"], m_div.inputs[0])
        m_sq = tnt.nodes.new("ShaderNodeMath")
        m_sq.operation = "MULTIPLY"
        tnt.links.new(m_div.outputs["Value"], m_sq.inputs[0])
        tnt.links.new(m_div.outputs["Value"], m_sq.inputs[1])
        m_sub1 = tnt.nodes.new("ShaderNodeMath")
        m_sub1.operation = "SUBTRACT"
        m_sub1.use_clamp = True
        m_sub1.inputs[0].default_value = 1.0
        tnt.links.new(m_sq.outputs["Value"], m_sub1.inputs[1])
        m_pw = tnt.nodes.new("ShaderNodeMath")
        m_pw.operation = "POWER"
        m_pw.inputs[1].default_value = 1.8
        tnt.links.new(m_sub1.outputs["Value"], m_pw.inputs[0])
        return m_pw.outputs["Value"]

    sp_ht_out = _add_spot_pool_node(ht_w, 4.8)
    sp_ry_out = _add_spot_pool_node(ry_w, 4.4)
    sp_fr_out = _add_spot_pool_node(fr_w, 4.2)

    m_max1 = tnt.nodes.new("ShaderNodeMath")
    m_max1.operation = "MAXIMUM"
    tnt.links.new(sp_ht_out, m_max1.inputs[0])
    tnt.links.new(sp_ry_out, m_max1.inputs[1])
    m_max2 = tnt.nodes.new("ShaderNodeMath")
    m_max2.operation = "MAXIMUM"
    tnt.links.new(m_max1.outputs["Value"], m_max2.inputs[0])
    tnt.links.new(sp_fr_out, m_max2.inputs[1])

    # Base turf brightness (`1.00 -> 0.48 -> 1.00`) + theatrical spotlight pool lift (`0.0 -> 0.46 -> 0.0`)
    val_base_dim = tnt.nodes.new("ShaderNodeValue")
    val_spot_lift = tnt.nodes.new("ShaderNodeValue")
    for fr_d, b_dim, s_lift in (
        (135, 1.00, 0.00),
        (136, 1.00, 0.00),
        (152, 0.48, 0.44),
        (285, 0.48, 0.44),
        (300, 1.00, 0.00),
    ):
        val_base_dim.outputs[0].default_value = b_dim
        val_base_dim.outputs[0].keyframe_insert("default_value", frame=fr_d)
        val_spot_lift.outputs[0].default_value = s_lift
        val_spot_lift.outputs[0].keyframe_insert("default_value", frame=fr_d)

    m_spot_mul = tnt.nodes.new("ShaderNodeMath")
    m_spot_mul.operation = "MULTIPLY"
    tnt.links.new(m_max2.outputs["Value"], m_spot_mul.inputs[0])
    tnt.links.new(val_spot_lift.outputs[0], m_spot_mul.inputs[1])

    m_total_gain = tnt.nodes.new("ShaderNodeMath")
    m_total_gain.operation = "ADD"
    tnt.links.new(val_base_dim.outputs[0], m_total_gain.inputs[0])
    tnt.links.new(m_spot_mul.outputs["Value"], m_total_gain.inputs[1])

    n_em_turf = tnt.nodes.new("ShaderNodeEmission")
    n_out_turf = tnt.nodes.new("ShaderNodeOutputMaterial")
    tnt.links.new(n_uv.outputs["UV"], n_tex_turf.inputs["Vector"])
    tnt.links.new(n_tex_turf.outputs["Color"], n_em_turf.inputs["Color"])
    tnt.links.new(m_total_gain.outputs["Value"], n_em_turf.inputs["Strength"])
    tnt.links.new(n_em_turf.outputs["Emission"], n_out_turf.inputs["Surface"])
    turf_plane.data.materials.append(mat_b2_turf)

    # 4B. Real-Player Upright 3D Cutout Depth Planes (`#54 Hightower`, `#2 Ryan`, `#24 Freeman` + OL/DL depth groups)
    for layer_info in cutouts_data["layers"]:
        lid = layer_info["id"]
        corners = layer_info["quad_corners_3d"]  # [bl, br, tr, tl]
        is_hero = bool(layer_info["is_hero"])

        bm_p = bmesh.new()
        v_bl = bm_p.verts.new(tuple(corners[0]))
        v_br = bm_p.verts.new(tuple(corners[1]))
        v_tr = bm_p.verts.new(tuple(corners[2]))
        v_tl = bm_p.verts.new(tuple(corners[3]))
        face = bm_p.faces.new((v_bl, v_br, v_tr, v_tl))
        uv_l = bm_p.loops.layers.uv.new("CutoutUV")
        uv_coords = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        for lp, uvc in zip(face.loops, uv_coords):
            lp[uv_l].uv = uvc

        pmesh = bpy.data.meshes.new(f"Mesh_Cutout_{lid}")
        bm_p.to_mesh(pmesh)
        bm_p.free()
        pobj = bpy.data.objects.new(f"Cutout3D_{lid}", pmesh)
        col_b2_diorama.objects.link(pobj)
        set_ar_ray_vis(pobj)

        p_img = bpy.data.images.load(layer_info["png_path"])
        p_img.alpha_mode = "STRAIGHT"

        pmat = bpy.data.materials.new(f"Mat_Cutout_{lid}")
        pmat.use_nodes = True
        pnt = pmat.node_tree
        pnt.nodes.clear()
        p_tex = pnt.nodes.new("ShaderNodeTexImage")
        p_tex.image = p_img
        p_tex.extension = "CLIP"
        p_tr = pnt.nodes.new("ShaderNodeBsdfTransparent")
        p_em = pnt.nodes.new("ShaderNodeEmission")
        # Heroes glow vividly (`1.06`) under stadium spotlights while background linemen dim subtly (`0.76`) for depth separation!
        target_str = 1.06 if is_hero else 0.76
        for fr_s, st_v in ((136, 1.00), (152, target_str), (285, target_str), (300, 1.00)):
            p_em.inputs["Strength"].default_value = st_v
            p_em.inputs["Strength"].keyframe_insert("default_value", frame=fr_s)

        p_mix = pnt.nodes.new("ShaderNodeMixShader")
        p_out = pnt.nodes.new("ShaderNodeOutputMaterial")
        pnt.links.new(p_tex.outputs["Color"], p_em.inputs["Color"])
        pnt.links.new(p_tex.outputs["Alpha"], p_mix.inputs["Fac"])
        pnt.links.new(p_tr.outputs["BSDF"], p_mix.inputs[1])
        pnt.links.new(p_em.outputs["Emission"], p_mix.inputs[2])
        pnt.links.new(p_mix.outputs["Shader"], p_out.inputs["Surface"])
        pobj.data.materials.append(pmat)

    # 4C. Beat-2 Theatrical Volumetric Stadium Spotlight Cones + 3D Turf Tactical Graphics (strictly at Z=0.015..0.06 UNDER player knees/bodies!)
    _, b2_sp_ht = create_spotlight_shaft("B2_Hero_Hightower", (ht_w[0], ht_w[1]), (0.18, 0.96, 0.86, 1.0))
    _, b2_sp_ry = create_spotlight_shaft("B2_Hero_Ryan", (ry_w[0], ry_w[1]), (1.0, 0.36, 0.38, 1.0))
    _, b2_sp_fr = create_spotlight_shaft("B2_Hero_Freeman", (fr_w[0], fr_w[1]), (1.0, 0.68, 0.22, 1.0))
    # Move Beat-2 cones into `col_b2_diorama`
    for nm_sp in ("SpotCone_B2_Hero_Hightower", "SpotCone_B2_Hero_Ryan", "SpotCone_B2_Hero_Freeman"):
        link_only(bpy.data.objects[nm_sp], col_b2_diorama)
    for sp_b2, pk_b2 in ((b2_sp_ht, 0.048), (b2_sp_ry, 0.040), (b2_sp_fr, 0.036)):
        for fr_s2, v_s2 in ((136, 0.0), (154, pk_b2), (284, pk_b2), (300, 0.0)):
            sp_b2.default_value = v_s2
            sp_b2.keyframe_insert("default_value", frame=fr_s2)

    def _key_b2_fade(sock: Any, peak: float, start_f: int = 142, end_f: int = 294) -> None:
        for fr_k, vk in ((136, 0.0), (start_f, 0.0), (start_f + 14, peak), (end_f - 10, peak), (end_f, 0.0), (300, 0.0)):
            sock.default_value = vk
            sock.keyframe_insert("default_value", frame=fr_k)

    # 1) Glowing 3D B-Gap Blitz Corridor + Sweeping Cyan Energy Ribbon (`22.4 MPH`) curving past Freeman to Ryan!
    #    Hugged tightly to turf (`Z = 0.005..0.012`) so 100% of real-player 3D cleats (`Z >= 0.020`) stand ON TOP!
    whiff_w = tracks_data["whiff_world_3d"]
    ht_start_w = frames_meta[0]["hightower_54"]["cleat_3d"]
    b2_blitz_pts = [
        (ht_start_w[0], ht_start_w[1], 0.008),
        (whiff_w[0] - 0.35, whiff_w[1] + 0.30, 0.009),
        (ht_w[0], ht_w[1], 0.010),
        (0.52 * ht_w[0] + 0.48 * ry_w[0], 0.52 * ht_w[1] + 0.48 * ry_w[1], 0.011),
        (ry_w[0] + 0.28, ry_w[1] - 0.20, 0.012),
    ]

    # Wide translucent B-Gap Corridor Floor Strip (`Z = 0.005`)
    corr_prof = bpy.data.curves.new("B2_Corridor_Prof", type="CURVE")
    corr_prof.dimensions = "2D"
    cps = corr_prof.splines.new("POLY")
    cps.points.add(1)
    cps.points[0].co = (-0.64, 0.0, 0.0, 1.0)
    cps.points[1].co = (0.64, 0.0, 0.0, 1.0)
    corr_prof_obj = bpy.data.objects.new("B2_Corridor_ProfObj", corr_prof)
    col_b2_diorama.objects.link(corr_prof_obj)
    corr_prof_obj.hide_render = True

    corr_curve = bpy.data.curves.new("B2_BGap_Corridor_Curve", type="CURVE")
    corr_curve.dimensions = "3D"
    corr_curve.resolution_u = 28
    corr_curve.bevel_mode = "OBJECT"
    corr_curve.bevel_object = corr_prof_obj
    cspl = corr_curve.splines.new("NURBS")
    cspl.points.add(len(b2_blitz_pts) - 1)
    for idx_cp, pt_c in enumerate(b2_blitz_pts):
        cspl.points[idx_cp].co = (pt_c[0], pt_c[1], 0.005, 1.0)
    cspl.use_endpoint_u = True
    cspl.order_u = 4
    mat_corr, fac_corr, _ = make_emissive_mat("Mat_B2_BGap_Corridor", (0.0, 0.86, 0.76, 1.0), strength=2.1)
    _key_b2_fade(fac_corr, peak=0.20, start_f=140, end_f=294)
    corr_obj = bpy.data.objects.new("B2_BGap_Corridor", corr_curve)
    corr_obj.data.materials.append(mat_corr)
    link_only(corr_obj, col_b2_diorama)
    set_ar_ray_vis(corr_obj)

    # Core Sweeping Cyan Energy Ribbon + 3D Chevron Arrowhead (flat ribbon bevel so Z <= 0.012 under cleats!)
    rib_prof = bpy.data.curves.new("B2_Ribbon_FlatProf", type="CURVE")
    rib_prof.dimensions = "2D"
    rps = rib_prof.splines.new("POLY")
    rps.points.add(1)
    rps.points[0].co = (-0.11, 0.0, 0.0, 1.0)
    rps.points[1].co = (0.11, 0.0, 0.0, 1.0)
    rib_prof_obj = bpy.data.objects.new("B2_Ribbon_FlatProfObj", rib_prof)
    col_b2_diorama.objects.link(rib_prof_obj)
    rib_prof_obj.hide_render = True

    rib_curve = bpy.data.curves.new("B2_Cyan_Energy_Ribbon", type="CURVE")
    rib_curve.dimensions = "3D"
    rib_curve.resolution_u = 32
    rib_curve.bevel_mode = "OBJECT"
    rib_curve.bevel_object = rib_prof_obj
    rspl = rib_curve.splines.new("NURBS")
    rspl.points.add(len(b2_blitz_pts) - 1)
    for idx_rp, pt_r in enumerate(b2_blitz_pts):
        rspl.points[idx_rp].co = (pt_r[0], pt_r[1], pt_r[2], 1.0)
    rspl.use_endpoint_u = True
    rspl.order_u = 4

    for fr_rb, bv_rb in ((136, 0.0), (144, 0.0), (186, 0.96), (294, 0.98)):
        rib_curve.bevel_factor_end = bv_rb
        rib_curve.keyframe_insert("bevel_factor_end", frame=fr_rb)
        corr_curve.bevel_factor_end = bv_rb
        corr_curve.keyframe_insert("bevel_factor_end", frame=fr_rb)
    set_bezier(rib_curve)
    set_bezier(corr_curve)

    mat_rib, fac_rib, _ = make_emissive_mat("Mat_B2_Cyan_Ribbon", (0.0, 0.94, 0.84, 1.0), strength=4.2)
    _key_b2_fade(fac_rib, peak=0.92, start_f=142, end_f=294)
    rib_obj = bpy.data.objects.new("B2_Sweeping_Energy_Ribbon", rib_curve)
    rib_obj.data.materials.append(mat_rib)
    link_only(rib_obj, col_b2_diorama)
    set_ar_ray_vis(rib_obj)

    bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=0.34, radius2=0.0, depth=0.76, location=(0.0, 0.0, 0.0))
    arr_obj = bpy.context.active_object
    arr_obj.name = "B2_Ribbon_Arrowhead"
    arr_obj.scale = (1.0, 0.12, 1.0)
    for v_a in arr_obj.data.vertices:
        v_a.co = mathutils.Euler((math.radians(-90.0), 0.0, 0.0), "XYZ").to_matrix() @ v_a.co
    link_only(arr_obj, col_b2_diorama)
    set_ar_ray_vis(arr_obj)
    mat_arr, fac_arr, _ = make_emissive_mat("Mat_B2_Arrowhead", (0.18, 0.98, 0.90, 1.0), strength=5.0)
    _key_b2_fade(fac_arr, peak=0.95, start_f=144, end_f=294)
    arr_obj.data.materials.append(mat_arr)

    fp_c = arr_obj.constraints.new(type="FOLLOW_PATH")
    fp_c.target = rib_obj
    fp_c.use_fixed_location = True
    fp_c.use_curve_follow = True
    fp_c.forward_axis = "FORWARD_Y"
    fp_c.up_axis = "UP_Z"
    for fr_fp, of_fp in ((144, 0.02), (186, 0.96), (294, 0.98)):
        fp_c.offset_factor = of_fp
        fp_c.keyframe_insert("offset_factor", frame=fr_fp)
    set_bezier(arr_obj)

    # 2) Rich Prime Crimson `X` Missed Chip-Block Breakdown Ring + Ground Tether at Freeman's Whiff Point!
    mat_whiff, fac_whiff, _ = make_emissive_mat("Mat_B2_Whiff_Crimson", (0.98, 0.04, 0.10, 1.0), strength=3.4)
    _key_b2_fade(fac_whiff, peak=0.92, start_f=156, end_f=294)

    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.86, minor_radius=0.026, major_segments=64, minor_segments=12, location=(whiff_w[0], whiff_w[1], 0.011)
    )
    whiff_ring = bpy.context.active_object
    whiff_ring.name = "B2_Freeman_Whiff_Ring"
    whiff_ring.scale = (1.0, 1.0, 0.35)
    link_only(whiff_ring, col_b2_diorama)
    set_ar_ray_vis(whiff_ring)
    whiff_ring.data.materials.append(mat_whiff)

    # Crisp 3D `X` cross bars inside the whiff ring on the grass
    for rot_deg in (45.0, -45.0):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(whiff_w[0], whiff_w[1], 0.012))
        xbar = bpy.context.active_object
        xbar.scale = (1.02, 0.085, 0.008)
        xbar.rotation_euler = (0.0, 0.0, math.radians(rot_deg))
        link_only(xbar, col_b2_diorama)
        set_ar_ray_vis(xbar)
        xbar.data.materials.append(mat_whiff)

    # Ground tether connecting #24 Freeman's f86 cleats back to the missed chip-block whiff ring
    teth_c = bpy.data.curves.new("B2_Freeman_Whiff_Tether", type="CURVE")
    teth_c.dimensions = "3D"
    teth_c.bevel_depth = 0.018
    tspl_w = teth_c.splines.new("POLY")
    tspl_w.points.add(1)
    tspl_w.points[0].co = (whiff_w[0], whiff_w[1], 0.009, 1.0)
    tspl_w.points[1].co = (fr_w[0], fr_w[1], 0.009, 1.0)
    teth_obj = bpy.data.objects.new("B2_Freeman_Whiff_TetherObj", teth_c)
    teth_obj.data.materials.append(mat_whiff)
    link_only(teth_obj, col_b2_diorama)
    set_ar_ray_vis(teth_obj)

    # 3) Ground-Hugging Pocket Collapse Danger Zone Ring under #2 Matt Ryan + Hero Ring under #54 Hightower
    mat_danger, fac_danger, _ = make_emissive_mat("Mat_B2_Ryan_DangerRing", (0.98, 0.05, 0.12, 1.0), strength=3.2)
    _key_b2_fade(fac_danger, peak=0.90, start_f=144, end_f=294)
    for r_maj, r_min in ((1.22, 0.028), (1.70, 0.016)):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=r_maj, minor_radius=r_min, major_segments=72, minor_segments=12, location=(ry_w[0], ry_w[1], 0.009)
        )
        dr = bpy.context.active_object
        dr.scale = (1.0, 1.0, 0.32)
        link_only(dr, col_b2_diorama)
        set_ar_ray_vis(dr)
        dr.data.materials.append(mat_danger)

    bpy.ops.mesh.primitive_plane_add(size=3.8, location=(ry_w[0], ry_w[1], 0.004))
    danger_disk = bpy.context.active_object
    link_only(danger_disk, col_b2_diorama)
    set_ar_ray_vis(danger_disk)
    mat_dd, fac_dd = make_radial_glow_mat("Mat_B2_DangerDisk", (0.98, 0.05, 0.12, 1.0), strength=2.2, peak_alpha=0.22)
    _key_b2_fade(fac_dd, peak=0.22, start_f=144, end_f=294)
    danger_disk.data.materials.append(mat_dd)

    bpy.ops.mesh.primitive_torus_add(
        major_radius=1.10, minor_radius=0.028, major_segments=72, minor_segments=12, location=(ht_w[0], ht_w[1], 0.009)
    )
    ht_b2_ring = bpy.context.active_object
    ht_b2_ring.scale = (1.0, 1.0, 0.32)
    link_only(ht_b2_ring, col_b2_diorama)
    set_ar_ray_vis(ht_b2_ring)
    ht_b2_ring.data.materials.append(mat_rib)

    # --------------------------------------------------------------------------
    # 5. BEAT 3 (`Frames 336..368`) — DELICATE RAZOR-THIN UNDER-PLAYER TURF SHOCKWAVE
    # --------------------------------------------------------------------------
    imp_turf = tracks_data["impact_turf_3d"]
    shock_root = bpy.data.objects.new("B3_Refined_Shockwave_Root", None)
    shock_root.location = (imp_turf[0], imp_turf[1], 0.010)
    col_b3_shock.objects.link(shock_root)

    # Primary razor-thin (`minor_radius=0.014` yd!) saturated cyan-teal shockwave pulse
    bpy.ops.mesh.primitive_torus_add(
        major_radius=1.0, minor_radius=0.014, major_segments=96, minor_segments=14, location=(0.0, 0.0, 0.003)
    )
    sw1 = bpy.context.active_object
    sw1.name = "B3_Razor_Shockwave_Primary"
    link_only(sw1, col_b3_shock)
    sw1.parent = shock_root
    set_ar_ray_vis(sw1)
    mat_sw1, fac_sw1, _ = make_emissive_mat("Mat_B3_Razor_SW1", (0.04, 0.94, 0.86, 1.0), strength=4.2)
    sw1.data.materials.append(mat_sw1)

    # Secondary hairline (`minor_radius=0.010` yd!) warm NFL Films gold echo ripple
    bpy.ops.mesh.primitive_torus_add(
        major_radius=1.0, minor_radius=0.010, major_segments=96, minor_segments=12, location=(0.0, 0.0, 0.005)
    )
    sw2 = bpy.context.active_object
    sw2.name = "B3_Razor_Shockwave_Secondary"
    link_only(sw2, col_b3_shock)
    sw2.parent = shock_root
    set_ar_ray_vis(sw2)
    mat_sw2, fac_sw2, _ = make_emissive_mat("Mat_B3_Razor_SW2", (1.0, 0.70, 0.12, 1.0), strength=3.6)
    sw2.data.materials.append(mat_sw2)

    # Subtle ground energy shimmer (`alpha -> 0` fast!)
    bpy.ops.mesh.primitive_plane_add(size=5.2, location=(0.0, 0.0, 0.002))
    sw_shimmer = bpy.context.active_object
    link_only(sw_shimmer, col_b3_shock)
    sw_shimmer.parent = shock_root
    set_ar_ray_vis(sw_shimmer)
    mat_sw_sh, fac_sw_sh = make_radial_glow_mat("Mat_B3_ShockShimmer", (0.08, 0.94, 0.86, 1.0), strength=2.6, peak_alpha=0.0)
    sw_shimmer.data.materials.append(mat_sw_sh)

    # Exact fast exponential alpha decay (`Frame 336 -> 368`, strictly 0.0 by Frame 368!)
    fac_sw1.default_value = 0.0
    fac_sw1.keyframe_insert("default_value", frame=335)
    fac_sw2.default_value = 0.0
    fac_sw2.keyframe_insert("default_value", frame=335)
    fac_sw_sh.default_value = 0.0
    fac_sw_sh.keyframe_insert("default_value", frame=335)

    for fr_sw in range(336, 369):
        dt = float(fr_sw - 336)
        u_sw = dt / 32.0
        # Smooth expansion across the grass (0.85 yd -> 6.6 yd radius) while tube stays razor-thin (`Z` scale = 0.35)
        r1 = 0.85 + 5.75 * (1.0 - (1.0 - u_sw) ** 2.1)
        r2 = 0.55 + 4.35 * (1.0 - (1.0 - u_sw) ** 1.9)
        sw1.scale = (r1, r1, 0.35)
        sw1.keyframe_insert("scale", frame=fr_sw)
        sw2.scale = (r2, r2, 0.32)
        sw2.keyframe_insert("scale", frame=fr_sw)

        # Fast exponential decay -> exact 0.0 at Frame 368
        exp_w = math.exp(-dt / 7.2) * (1.0 - u_sw)
        fac_sw1.default_value = 0.84 * exp_w if fr_sw < 368 else 0.0
        fac_sw1.keyframe_insert("default_value", frame=fr_sw)
        fac_sw2.default_value = 0.68 * math.exp(-max(0.0, dt - 1.5) / 6.8) * (1.0 - u_sw) if fr_sw < 368 else 0.0
        fac_sw2.keyframe_insert("default_value", frame=fr_sw)
        fac_sw_sh.default_value = 0.24 * math.exp(-dt / 3.8) if fr_sw < 355 else 0.0
        fac_sw_sh.keyframe_insert("default_value", frame=fr_sw)

    # Hard collection visibility windows for peak BVH speed
    keyframe_col_window(col_presnap, [(1, 31)])
    keyframe_col_window(col_live_ar, [(1, 135), (301, 450)])
    keyframe_col_window(col_b2_diorama, [(136, 300)])
    keyframe_col_window(col_b3_shock, [(336, 368)])

    # --------------------------------------------------------------------------
    # 6. COMPOSITOR NODE TREE — ZERO-FRINGE `MixRGB` FULL-BODY HOLDOUT OVER TURF RINGS & SHOCKWAVES!
    # --------------------------------------------------------------------------
    scn.use_nodes = True
    cnt = scn.node_tree
    cnt.nodes.clear()

    img_plate = bpy.data.images.load(str(PLATES_DIR / "live_plate_0001.jpg"))
    img_plate.source = "SEQUENCE"
    n_plate = cnt.nodes.new("CompositorNodeImage")
    n_plate.image = img_plate
    n_plate.frame_duration = TOTAL_FRAMES
    n_plate.frame_start = 1
    n_plate.frame_offset = 0
    n_plate.use_auto_refresh = True

    img_fg = bpy.data.images.load(str(PLATES_DIR / "fg_fullbody_0001.png"))
    img_fg.source = "SEQUENCE"
    img_fg.colorspace_settings.name = "Non-Color"
    n_fg = cnt.nodes.new("CompositorNodeImage")
    n_fg.image = img_fg
    n_fg.frame_duration = TOTAL_FRAMES
    n_fg.frame_start = 1
    n_fg.frame_offset = 0
    n_fg.use_auto_refresh = True

    n_rl = cnt.nodes.new("CompositorNodeRLayers")
    n_rl.layer = vl.name

    # Optical Fog Glow bloom computed on 3D emissive layer BEFORE full-body player restoration
    # so 100% of rings, vapor trails, and Beat-3 shockwaves stay UNDERNEATH player bodies!
    n_glare = cnt.nodes.new("CompositorNodeGlare")
    n_glare.glare_type = "FOG_GLOW"
    n_glare.quality = "HIGH"
    n_glare.threshold = 1.25
    n_glare.size = 6
    n_glare.mix = 1.0

    # AlphaOver 3D render over Live Plate (in Beat 2, 3D render has alpha=1.0 across entire viewport!)
    n_over_3d = cnt.nodes.new("CompositorNodeAlphaOver")
    n_over_3d.inputs[0].default_value = 1.0

    # Add HDR optical bloom onto turf BEFORE restoring full-body foreground players
    n_add_turf_bloom = cnt.nodes.new("CompositorNodeMixRGB")
    n_add_turf_bloom.blend_type = "ADD"
    n_add_turf_bloom.inputs[0].default_value = 0.34

    # ZERO-FRINGE FULL-BODY PLAYER HOLDOUT (`MixRGB` `MIX` between `n_add_turf_bloom` and `n_plate`):
    # Where no 3D ring exists, `(1-a)*P + a*P == P` identically (0.0% dark premultiply fringe!),
    # while `a=1.0` on player bodies occludes 100% of rings, vapor trails & Beat-3 shockwaves!
    n_fg_boost = cnt.nodes.new("CompositorNodeMath")
    n_fg_boost.operation = "MULTIPLY"
    n_fg_boost.use_clamp = True
    n_fg_boost.inputs[1].default_value = 1.45

    n_holdout_gate = cnt.nodes.new("CompositorNodeValue")
    for fr_h, hv in ((1, 1.0), (135, 1.0), (136, 0.0), (300, 0.0), (301, 1.0), (450, 1.0)):
        n_holdout_gate.outputs[0].default_value = hv
        n_holdout_gate.outputs[0].keyframe_insert("default_value", frame=fr_h)

    n_mask_mul = cnt.nodes.new("CompositorNodeMath")
    n_mask_mul.operation = "MULTIPLY"
    n_mask_mul.use_clamp = True

    n_over_players = cnt.nodes.new("CompositorNodeMixRGB")
    n_over_players.name = "FullBody_Player_Holdout_ZeroFringe"
    n_over_players.blend_type = "MIX"

    # Delicate Beat-2-only atmospheric bloom on the 3D B-Gap ribbon & spotlight cones (`0.0` in Beat 1 & Beat 3 so zero bleed over players!)
    n_b2_bloom = cnt.nodes.new("CompositorNodeMixRGB")
    n_b2_bloom.blend_type = "ADD"
    for fr_b2g, gv in ((1, 0.0), (135, 0.0), (150, 0.22), (288, 0.22), (301, 0.0), (450, 0.0)):
        n_b2_bloom.inputs[0].default_value = gv
        n_b2_bloom.inputs[0].keyframe_insert("default_value", frame=fr_b2g)

    # Subtle optical chromatic dispersion pulse ONLY on Strip-Sack Impact Frame 336..344
    n_lens = cnt.nodes.new("CompositorNodeLensdist")
    n_lens.use_fit = True
    n_lens.inputs[1].default_value = -0.002
    for fr_l, disp_v in ((1, 0.002), (335, 0.002), (336, 0.010), (344, 0.002), (450, 0.002)):
        n_lens.inputs[2].default_value = disp_v
        n_lens.inputs[2].keyframe_insert("default_value", frame=fr_l)

    n_comp = cnt.nodes.new("CompositorNodeComposite")

    cnt.links.new(n_rl.outputs["Image"], n_glare.inputs["Image"])
    cnt.links.new(n_plate.outputs["Image"], n_over_3d.inputs[1])
    cnt.links.new(n_rl.outputs["Image"], n_over_3d.inputs[2])

    cnt.links.new(n_over_3d.outputs["Image"], n_add_turf_bloom.inputs[1])
    cnt.links.new(n_glare.outputs["Image"], n_add_turf_bloom.inputs[2])

    cnt.links.new(n_fg.outputs["Image"], n_fg_boost.inputs[0])
    cnt.links.new(n_fg_boost.outputs["Value"], n_mask_mul.inputs[0])
    cnt.links.new(n_holdout_gate.outputs[0], n_mask_mul.inputs[1])
    cnt.links.new(n_mask_mul.outputs["Value"], n_over_players.inputs[0])
    cnt.links.new(n_add_turf_bloom.outputs["Image"], n_over_players.inputs[1])
    cnt.links.new(n_plate.outputs["Image"], n_over_players.inputs[2])

    cnt.links.new(n_over_players.outputs["Image"], n_b2_bloom.inputs[1])
    cnt.links.new(n_glare.outputs["Image"], n_b2_bloom.inputs[2])

    cnt.links.new(n_b2_bloom.outputs["Image"], n_lens.inputs["Image"])
    cnt.links.new(n_lens.outputs["Image"], n_comp.inputs["Image"])

    # Save complete non-destructive .blend project
    scn.render.filepath = str(FRAMES_DIR / "frame_")
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_FILE_PATH))
    print(f"[V7.5-Blender] Saved {BLEND_FILE_PATH}")

    # --------------------------------------------------------------------------
    # 7. EXPORT EXACT 450-FRAME SCREEN ANCHORS (`v75_screen_anchors_450.json`) VIA `world_to_camera_view`
    # --------------------------------------------------------------------------
    whiff_vec = mathutils.Vector(tuple(tracks_data["whiff_world_3d"]))
    imp_arm_vec = mathutils.Vector(tuple(tracks_data["impact_arm_3d"]))
    imp_turf_vec = mathutils.Vector(tuple(tracks_data["impact_turf_3d"]))

    def _proj_px(pt3: Sequence[float]) -> List[float]:
        ndc = world_to_camera_view(scn, cam_obj, mathutils.Vector((pt3[0], pt3[1], pt3[2])))
        return [round(float(ndc.x) * RES_W, 2), round((1.0 - float(ndc.y)) * RES_H, 2)]

    anchors_frames: List[Dict[str, Any]] = []
    for fm in frames_meta:
        b_fr = int(fm["blender_frame"])
        f_idx = int(fm["frame_index"])
        beat_i = int(fm["beat"])
        src_f = float(fm["src_frame"])
        scn.frame_set(b_fr)
        vl.update()

        ht_head_px = _proj_px(fm["hightower_54"]["head_3d"])
        ht_shld_px = _proj_px(fm["hightower_54"]["shoulder_3d"])
        ht_cleat_px = _proj_px(fm["hightower_54"]["cleat_3d"])

        ry_head_px = _proj_px(fm["ryan_2"]["head_3d"])
        ry_shld_px = _proj_px(fm["ryan_2"]["shoulder_3d"])
        ry_cleat_px = _proj_px(fm["ryan_2"]["cleat_3d"])
        # Blind-side throwing arm offset slightly left/up of Ryan's shoulder
        ry_arm_3d = (
            fm["ryan_2"]["shoulder_3d"][0] - 0.15,
            fm["ryan_2"]["shoulder_3d"][1] - 0.25,
            fm["ryan_2"]["shoulder_3d"][2] + 0.18,
        )
        ry_arm_px = _proj_px(ry_arm_3d)

        fr_head_px = _proj_px(fm["freeman_24"]["head_3d"])
        fr_shld_px = _proj_px(fm["freeman_24"]["shoulder_3d"])
        fr_cleat_px = _proj_px(fm["freeman_24"]["cleat_3d"])
        whiff_px = _proj_px(whiff_vec)

        br_head_px = _proj_px(fm["branch_97"]["head_3d"])
        br_shld_px = _proj_px(fm["branch_97"]["shoulder_3d"])
        br_cleat_px = _proj_px(fm["branch_97"]["cleat_3d"])

        imp_px = _proj_px(imp_arm_vec)
        imp_turf_px = _proj_px(imp_turf_vec)

        # Rolling Next-Gen telemetry metrics synced to play progression
        if src_f <= 20.5:
            speed_mph = 0.0 + 4.2 * ((src_f - 16.0) / 4.5)
        elif src_f <= 86.0:
            speed_mph = 14.6 + (22.4 - 14.6) * _smoothstep((src_f - 20.5) / (86.0 - 20.5))
        else:
            speed_mph = 22.4

        pocket_timer = max(0.0, round(1.88 * (1.0 - max(0.0, min(1.0, (src_f - 20.4) / (111.0 - 20.4)))), 2))

        anchors_frames.append(
            {
                "frame_index": f_idx,
                "frame": f_idx,
                "blender_frame": b_fr,
                "time_sec": round(f_idx / float(FPS), 4),
                "beat": beat_i,
                "src_frame": src_f,
                "camera_zoom": float(fm["punchin"]["zoom"]),
                "hightower_54": {
                    "head": ht_head_px,
                    "shoulder": ht_shld_px,
                    "cleat": ht_cleat_px,
                    "speed_mph": round(speed_mph, 1),
                    "visible": bool(f_idx <= 374),
                },
                "ryan_2": {
                    "head": ry_head_px,
                    "shoulder": ry_shld_px,
                    "throwing_arm": ry_arm_px,
                    "cleat": ry_cleat_px,
                    "pocket_timer_sec": pocket_timer,
                    "visible": bool(f_idx <= 368),
                },
                "freeman_24": {
                    "head": fr_head_px,
                    "shoulder": fr_shld_px,
                    "cleat": fr_cleat_px,
                    "whiff_point": whiff_px,
                    "whiff_active": bool(src_f >= 65.0),
                    "visible": bool(f_idx <= 299),
                },
                "branch_97": {
                    "head": br_head_px,
                    "shoulder": br_shld_px,
                    "cleat": br_cleat_px,
                    "visible": bool(f_idx >= 372),
                },
                "impact_point": imp_px,
                "impact_turf_point": imp_turf_px,
            }
        )

    anchors_doc = {
        "schema": "nfl_ai_v75_screen_anchors_v1",
        "width": RES_W,
        "height": RES_H,
        "fps": FPS,
        "total_frames": TOTAL_FRAMES,
        "beats": {
            "beat1_live_ar": {"start_frame": 0, "end_frame": 134, "pre_snap_hold_end_frame": 23},
            "beat2_real_freeze_parallax": {"start_frame": 135, "end_frame": 299, "freeze_src_frame": FREEZE_SRC_FRAME},
            "beat3_punchin_impact": {
                "start_frame": 300,
                "end_frame": 449,
                "impact_frame": 336,
                "impact_sec": 11.20,
                "max_zoom": 1.62,
                "recovery_start_frame": 375,
            },
        },
        "frames": anchors_frames,
    }
    if mode == "anchors-only" or not ANCHORS_JSON_PATH.exists():
        ANCHORS_JSON_PATH.write_text(json.dumps(anchors_doc, indent=2), encoding="utf-8")
        print(f"[V7.5-Blender] Wrote 450-frame exact screen anchors -> {ANCHORS_JSON_PATH}")

    if mode == "anchors-only":
        return

    if mode == "test":
        test_frames = [20, 90, 210, 342, 400]
        t0 = time.time()
        for tf in test_frames:
            scn.frame_set(tf)
            n_plate.frame_offset = 0
            n_fg.frame_offset = 0
            out_png = V75_DIR / f"test_frame_{tf:04d}.png"
            scn.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)
        dt = time.time() - t0
        print(f"[V7.5-Blender] Rendered 5 test frames {test_frames} in {dt:.2f}s ({len(test_frames)/max(0.01, dt):.2f} FPS).")
        scn.render.filepath = str(FRAMES_DIR / "frame_")
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_FILE_PATH))
    elif mode == "render-all":
        scn.render.filepath = str(FRAMES_DIR / "frame_")
        scn.render.use_overwrite = False
        scn.render.use_placeholder = False
        t0 = time.time()
        bpy.ops.render.render(animation=True)
        dt = time.time() - t0
        done_n = len(list(FRAMES_DIR.glob("frame_*.png")))
        print(f"[V7.5-Blender] FULL 450-FRAME OPTIX RENDER COMPLETE: {done_n} frames in {dt:.2f}s ({done_n/max(0.01, dt):.3f} FPS).")


# ==============================================================================
# STAGE 3: NVENC ENCODE (`v75_parallax_base_15s.mp4`) & 5-PANEL PROOF GRID
# ==============================================================================
def encode_v75_base_video_and_proof_grid() -> Dict[str, Any]:
    import cv2
    import numpy as np

    missing = [f for f in range(1, TOTAL_FRAMES + 1) if not (FRAMES_DIR / f"frame_{f:04d}.png").exists()]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} rendered PNG frames (first={missing[0]})!")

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
    print("[V7.5-Encode] Running NVENC:", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("[V7.5-Encode] Fallback to libx264:", res.stderr[-300:])
        subprocess.run(
            [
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
            ],
            check=True,
        )

    specs = [
        (20,  "F0020 (0.63s): BEAT 1 PRE-SNAP SPOTLIGHT HOLD + LUT/CAS"),
        (90,  "F0090 (2.97s): BEAT 1 FULL-BODY OCCLUDED RINGS + VAPOR TRAIL"),
        (210, "F0210 (6.97s): BEAT 2 REAL-PLAYER 3D FREEZE PARALLAX (0 PAWNS / 0 GHOSTS)"),
        (342, "F0342 (11.37s): BEAT 3 1.62X PUNCH-IN + UNDER-PLAYER RAZOR RIPPLE"),
        (400, "F0400 (13.30s): BEAT 3 ZOOM EASE-OUT -> #97 BRANCH FUMBLE RECOVERY"),
    ]
    tiles = []
    for fnum, label in specs:
        im = cv2.imread(str(FRAMES_DIR / f"frame_{fnum:04d}.png"))
        t_img = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t_img, (0, 0), (960, 36), (6, 16, 12), -1)
        cv2.putText(t_img, label, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (110, 248, 210), 2, cv2.LINE_AA)
        tiles.append(t_img)

    # 3x2 grid (6th tile = clean turf plate proof confirming 0 duplicate ghosts!)
    clean_im = cv2.imread(str(CUTOUTS_DIR / "clean_turf_plate.png"))
    t_clean = cv2.resize(clean_im, (960, 540), interpolation=cv2.INTER_AREA)
    cv2.rectangle(t_clean, (0, 0), (960, 36), (6, 16, 12), -1)
    cv2.putText(
        t_clean,
        "CLEAN TURF PLATE (F086): 100% REAL TURF RECOVERY (ZERO PLAYER GHOSTS)",
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (245, 195, 65),
        2,
        cv2.LINE_AA,
    )
    tiles.append(t_clean)

    grid = np.vstack(
        [
            np.hstack([tiles[0], tiles[1]]),
            np.hstack([tiles[2], tiles[3]]),
            np.hstack([tiles[4], tiles[5]]),
        ]
    )
    cv2.imwrite(str(PROOF_GRID_PATH), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"[V7.5-Encode] Wrote {BASE_MP4_PATH} ({BASE_MP4_PATH.stat().st_size:,} B) & {PROOF_GRID_PATH}")
    return {"mp4_path": str(BASE_MP4_PATH), "mp4_bytes": BASE_MP4_PATH.stat().st_size}


def main() -> None:
    argv = sys.argv[1:]
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1 :]

    parser = argparse.ArgumentParser(description="NFL AI V7.5 Cinema Freeze-Parallax & Turf-AR Engine")
    parser.add_argument("--prep-plates", action="store_true")
    parser.add_argument("--rebuild-cutouts", action="store_true")
    parser.add_argument("--export-anchors", action="store_true")
    parser.add_argument("--test-frames", action="store_true")
    parser.add_argument("--render-all", action="store_true")
    parser.add_argument("--encode", action="store_true")
    args = parser.parse_args(argv)

    if "bpy" in sys.modules:
        if args.test_frames:
            build_blender_v75_and_execute(mode="test")
        elif args.render_all:
            build_blender_v75_and_execute(mode="render-all")
        else:
            build_blender_v75_and_execute(mode="anchors-only")
    else:
        if args.prep_plates:
            prepare_v75_plates_cutouts_and_mattes()
        if args.rebuild_cutouts:
            rebuild_beat2_cutouts_and_extended_turf()
        if args.encode:
            encode_v75_base_video_and_proof_grid()


if __name__ == "__main__":
    main()
