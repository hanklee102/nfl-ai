#!/usr/bin/env python3
"""NFL AI V8.0 — Multi-Climax 3D Real-Player Freeze-Parallax, Turf-AR & RIFE Slow-Mo Engine.

Owned exclusively by `v80-blender-climax-3d` in Phase 20 (V8.0 100% Full-Bleed Cinema 9-Minute Film).
Strict `D:\\` containment (`0` bytes leaked to `C:\\`) and cooperative RTX 3050 4GB VRAM locking via
`D:\\NFL AI\\cache\\v80_cinema_9min\\.gpu_heavy.lock`.

Renders the 4 NEW Hero Climax Base Sequences (`1920x1080 @ 30fps`, `h264_nvenc -preset p5 -cq 15`,
NO grain & NO HUD baked in yet — `@v80-cinema-compositor` applies unified 35mm grain BEFORE 4K HUD):
  1. `cue_012_julio_base.mp4`   (`pilot_cue_012`, 19.0s = 570f, Act 3): #11 Julio Jones Sideline Toe-Tap (`chapter_10_footage.mp4`)
  2. `cue_014_flowers_base.mp4` (`pilot_cue_014`, 20.0s = 600f, Act 3, GB #2 17.3..20.0s): #98 Trey Flowers 12-Yd Sack (`chapter_10_footage.mp4`)
  3. `cue_018_edelman_base.mp4` (`pilot_cue_018`, 20.0s = 600f, Act 4, GB #3 17.2..20.0s): #11 Julian Edelman 2-Inch Miracle Catch (`chapter_11_footage.mp4`)
  4. `cue_028_white_ot_base.mp4`(`pilot_cue_028`, 19.0s = 570f, Act 5, GB #4 16.2..19.0s): #28 James White OT Walk-Off TD 34-28 (`chapter_12_footage.mp4`)

Plus exports:
  - `D:\\NFL AI\\cache\\v80_cinema_9min\\climax_3d\\climax_anchors.json`
  - `D:\\NFL AI\\cache\\v80_cinema_9min\\climax_3d\\climax_3d_proof_grid.jpg`
"""

from __future__ import annotations

import argparse
import ctypes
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
V80_ROOT = CACHE_ROOT / "v80_cinema_9min"
CLIMAX_DIR = V80_ROOT / "climax_3d"

OWN_TEMP_DIR = CLIMAX_DIR / "work_cue_tmp"
BLENDER_ENV_DIR = CLIMAX_DIR / "work_cue_blender_env"
TORCH_DIR = CACHE_ROOT / "torch"
HF_DIR = CACHE_ROOT / "hf"
PYCACHE_DIR = CACHE_ROOT / "pycache"
GPU_LOCK_PATH = V80_ROOT / ".gpu_heavy.lock"

for _d in (
    V80_ROOT,
    CLIMAX_DIR,
    OWN_TEMP_DIR,
    TORCH_DIR,
    HF_DIR,
    PYCACHE_DIR,
    BLENDER_ENV_DIR / "config",
    BLENDER_ENV_DIR / "scripts",
    BLENDER_ENV_DIR / "datafiles",
):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(OWN_TEMP_DIR)
os.environ["TMP"] = str(OWN_TEMP_DIR)
os.environ["TMPDIR"] = str(OWN_TEMP_DIR)
os.environ["TORCH_HOME"] = str(TORCH_DIR)
os.environ["HF_HOME"] = str(HF_DIR)
os.environ["SAM2_BUILD_CUDA"] = "0"
os.environ["PYTHONPYCACHEPREFIX"] = str(PYCACHE_DIR)
os.environ["BLENDER_USER_RESOURCES"] = str(BLENDER_ENV_DIR)
os.environ["BLENDER_USER_CONFIG"] = str(BLENDER_ENV_DIR / "config")
os.environ["BLENDER_USER_SCRIPTS"] = str(BLENDER_ENV_DIR / "scripts")
os.environ["BLENDER_USER_DATAFILES"] = str(BLENDER_ENV_DIR / "datafiles")
tempfile.tempdir = str(OWN_TEMP_DIR)

LUT_CUBE_PATH = PROJECT_ROOT / "assets" / "luts" / "nfl_films_broadcast_33.cube"
BLENDER_CANDIDATES = [
    PROJECT_ROOT / "tools" / "blender" / "blender-4.2.8-windows-x64" / "blender.exe",
    PROJECT_ROOT / "tools" / "bin" / "blender" / "blender.exe",
]

FPS = 30
RES_W = 1920
RES_H = 1080

# Aspect-preserving 16:9 top-crop on 1280x720 source ([156:716, 124:1120] -> 996x560, 21.67% >= 21.5% crop!)
CROP_X1, CROP_Y1, CROP_X2, CROP_Y2 = 124, 156, 1120, 716

# Extended Beat-2 Turf Canvas (1.40x = 2688x1512 around centered 1920x1080)
EXT_SCALE = 1.40
EXT_W = int(round(RES_W * EXT_SCALE))  # 2688
EXT_H = int(round(RES_H * EXT_SCALE))  # 1512
EXT_PAD_X = (EXT_W - RES_W) // 2       # 384
EXT_PAD_Y = (EXT_H - RES_H) // 2       # 216

# Calibrated Press-Box Sideline Camera Pose (1 unit = 1 NFL Yard; Z=0 turf)
SIDELINE_CAM_LOC = (7.50, -52.00, 18.20)
SIDELINE_CAM_TARGET = (-4.60, -1.35, 0.35)
SIDELINE_LENS_MM = 92.0
SENSOR_WIDTH_MM = 36.0

ANCHORS_OUT_JSON = CLIMAX_DIR / "climax_anchors.json"
PROOF_GRID_OUT_JPG = CLIMAX_DIR / "climax_3d_proof_grid.jpg"


# ==============================================================================
# COOPERATIVE RTX 3050 (4GB VRAM) FILE LOCK PROTOCOL
# ==============================================================================
def _is_windows_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        exit_code = ctypes.c_ulong(0)
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
        kernel32.CloseHandle(handle)
        return bool(ok and exit_code.value == 259)  # STILL_ACTIVE == 259
    except Exception:
        return False


class GPUHeavyLock:
    """Atomic PID/timestamp file lock at `D:\\NFL AI\\cache\\v80_cinema_9min\\.gpu_heavy.lock`."""

    def __init__(self, stage_label: str, lock_path: Path = GPU_LOCK_PATH) -> None:
        self.stage_label = stage_label
        self.lock_path = lock_path
        self._acquired = False

    def __enter__(self) -> "GPUHeavyLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        my_pid = os.getpid()
        waited = 0.0
        while True:
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                payload = json.dumps(
                    {
                        "pid": my_pid,
                        "worker": "v80-blender-climax-3d",
                        "stage": self.stage_label,
                        "timestamp": round(time.time(), 3),
                    }
                )
                os.write(fd, payload.encode("utf-8"))
                os.close(fd)
                self._acquired = True
                if waited > 0:
                    print(f"[GPU-Lock] Acquired `{self.stage_label}` after waiting {waited:.1f}s.")
                return self
            except FileExistsError:
                stale = False
                try:
                    txt = self.lock_path.read_text(encoding="utf-8").strip()
                    info = json.loads(txt) if txt else {}
                    holder_pid = int(info.get("pid", -1))
                    ts = float(info.get("timestamp", 0.0))
                    age = time.time() - ts if ts > 0 else 0.0
                    if holder_pid > 0 and not _is_windows_pid_alive(holder_pid) and age > 3.0:
                        stale = True
                    elif age > 900.0:
                        stale = True
                except Exception:
                    try:
                        age_stat = time.time() - self.lock_path.stat().st_mtime
                        if age_stat > 900.0:
                            stale = True
                    except OSError:
                        pass
                if stale:
                    try:
                        self.lock_path.unlink()
                        print(f"[GPU-Lock] Cleared stale lock file before `{self.stage_label}`.")
                        continue
                    except OSError:
                        pass
                time.sleep(0.25)
                waited += 0.25

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            if self._acquired and self.lock_path.exists():
                try:
                    info = json.loads(self.lock_path.read_text(encoding="utf-8"))
                    if int(info.get("pid", os.getpid())) == os.getpid():
                        self.lock_path.unlink(missing_ok=True)
                except Exception:
                    self.lock_path.unlink(missing_ok=True)
        finally:
            self._acquired = False
            gc.collect()
            if "torch" in sys.modules:
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass


def resolve_blender_exe() -> Path:
    for p in BLENDER_CANDIDATES:
        if p.exists():
            return p
    for p in (PROJECT_ROOT / "tools").rglob("blender.exe"):
        return p
    raise FileNotFoundError("Portable Blender 4.2.8 LTS `blender.exe` not found under D:\\NFL AI\\tools!")


# ==============================================================================
# EXACT PINHOLE CAMERA & RAY-PLANE GEOMETRY
# ==============================================================================
def _compute_camera_basis(
    cam_loc: Tuple[float, float, float] = SIDELINE_CAM_LOC,
    target: Tuple[float, float, float] = SIDELINE_CAM_TARGET,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    fx = target[0] - cam_loc[0]
    fy = target[1] - cam_loc[1]
    fz = target[2] - cam_loc[2]
    fn = math.sqrt(fx * fx + fy * fy + fz * fz)
    fx, fy, fz = fx / fn, fy / fn, fz / fn

    rx, ry, rz = fy, -fx, 0.0
    rn = math.sqrt(rx * rx + ry * ry + rz * rz)
    rx, ry, rz = rx / rn, ry / rn, rz / rn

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
    right, up, fwd = _compute_camera_basis(cam_loc, target)
    f_px = (lens_mm / SENSOR_WIDTH_MM) * float(RES_W)
    nx = (float(u_px) - 0.5 * RES_W) / f_px
    ny = (0.5 * RES_H - float(v_px)) / f_px

    dx = fwd[0] + nx * right[0] + ny * up[0]
    dy = fwd[1] + nx * right[1] + ny * up[1]
    dz = fwd[2] + nx * right[2] + ny * up[2]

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


def world_to_sideline_px(
    wx: float,
    wy: float,
    wz: float = 0.0,
    cam_loc: Tuple[float, float, float] = SIDELINE_CAM_LOC,
    target: Tuple[float, float, float] = SIDELINE_CAM_TARGET,
    lens_mm: float = SIDELINE_LENS_MM,
) -> Tuple[float, float]:
    right, up, fwd = _compute_camera_basis(cam_loc, target)
    vx = wx - cam_loc[0]
    vy = wy - cam_loc[1]
    vz = wz - cam_loc[2]

    zc = max(0.2, vx * fwd[0] + vy * fwd[1] + vz * fwd[2])
    xc = vx * right[0] + vy * right[1] + vz * right[2]
    yc = vx * up[0] + vy * up[1] + vz * up[2]

    f_px = (lens_mm / SENSOR_WIDTH_MM) * float(RES_W)
    u_px = 0.5 * RES_W + (xc / zc) * f_px
    v_px = 0.5 * RES_H - (yc / zc) * f_px
    return (u_px, v_px)


def world_to_sideline_ext_uv(
    wx: float,
    wy: float,
    wz: float = 0.0,
    cam_loc: Tuple[float, float, float] = SIDELINE_CAM_LOC,
    target: Tuple[float, float, float] = SIDELINE_CAM_TARGET,
    lens_mm: float = SIDELINE_LENS_MM,
) -> Tuple[float, float]:
    u_px, v_px = world_to_sideline_px(wx, wy, wz, cam_loc, target, lens_mm)
    u_ext = (u_px + EXT_PAD_X) / float(EXT_W)
    v_ext = 1.0 - ((v_px + EXT_PAD_Y) / float(EXT_H))
    return (u_ext, v_ext)


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _smootherstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def _interp_player_knots(
    src_f: float, knots: Sequence[Tuple[float, float, float, float, float]]
) -> Tuple[float, float, float, float]:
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
# 4 CALIBRATED HERO CLIMAX SPECIFICATIONS
# ==============================================================================
HERO_CLIMAX_SPECS: Dict[str, Dict[str, Any]] = {
    "cue_012": {
        "short_id": "cue_012",
        "pilot_cue_id": "pilot_cue_012",
        "act_index": 3,
        "title": "#11 Julio Jones Superhuman Sideline Toe-Tap (NE 22)",
        "out_mp4_name": "cue_012_julio_base.mp4",
        "src_video_name": "chapter_10_footage.mp4",
        "decode_start": 4,
        "decode_end": 227,
        "homography_start": 6,
        "homography_end": 226,
        "homography_step": 5,
        "roi_zoom_box": (720, 80, 1620, 920),
        "has_crimson_endzone": False,
        "total_frames": 570,
        "duration_sec": 19.0,
        "b1_hold_end": 21,       # 0.70s pre-snap spotlight hold
        "b1_end": 165,           # 0.00..5.50s Beat 1
        "b2_start": 166,         # 5.50..11.00s Beat 2 (165 frames Blender OPTIX)
        "b2_end": 330,
        "b3_start": 331,         # 11.00..19.00s Beat 3 (RIFE 0.38x + 1.60x punch-in)
        "src_start": 5.0,
        "src_after_hold": 10.0,
        "freeze_src_frame": 146,
        "impact_src_frame": 179.0,
        "impact_out_frame": 456,  # 15.20s right as speech ends (15.094s) for 3.8s climax swell!
        "src_end": 225.0,
        "max_zoom": 1.60,
        "end_zoom": 1.18,
        "punchin_center_uv": (1185.0, 615.0),
        "punchin_follow_uv": (1215.0, 735.0),
        "impact_turf_uv": (1195.0, 645.0),
        "golden_breath": None,
        "focus_player": "Julio Jones",
        "jersey": "#11",
        "headshot_slug": "julio_jones",
        "secondary_player": "Eric Rowe",
        "secondary_jersey": "#25",
        "primary_rgba": (0.96, 0.16, 0.22, 1.0),    # Falcons Crimson
        "secondary_rgba": (1.00, 0.72, 0.12, 1.0),  # Championship Gold
        "defender_rgba": (0.04, 0.94, 0.84, 1.0),   # Patriots Cyan
        "primary_countdown_arc": False,
        "secondary_countdown_arc": False,
        "primary_knots": [
            (5.0,   495.0, 620.0,  505.0, 505.0),
            (26.0,  890.0, 595.0,  900.0, 485.0),
            (45.0, 1025.0, 610.0, 1035.0, 475.0),
            (73.0, 1075.0, 565.0, 1060.0, 425.0),
            (95.0, 1145.0, 595.0, 1065.0, 395.0),
            (120.0, 1135.0, 625.0, 1095.0, 415.0),
            (134.0, 1165.0, 650.0, 1145.0, 380.0),
            (146.0, 1216.0, 748.0, 1045.0, 215.0),
            (155.0, 1245.0, 755.0, 1105.0, 340.0),
            (165.0, 1192.0, 875.0, 1120.0, 535.0),
            (179.0, 1195.0, 650.0, 1125.0, 470.0),
            (194.0, 1285.0, 765.0, 1155.0, 685.0),
            (205.0, 1340.0, 895.0, 1055.0, 885.0),
            (225.0, 1385.0, 912.0, 1115.0, 892.0),
        ],
        "secondary_knots": [
            (5.0,   445.0, 755.0, 465.0, 615.0),
            (45.0,  695.0, 675.0, 735.0, 525.0),
            (95.0, 1140.0, 540.0, 1110.0, 365.0),
            (134.0, 1160.0, 595.0, 1155.0, 325.0),
            (146.0, 1125.0, 645.0, 975.0, 185.0),
            (165.0,  890.0, 805.0, 955.0, 495.0),
            (179.0,  912.0, 655.0, 875.0, 375.0),
            (205.0,  805.0, 825.0, 775.0, 580.0),
            (225.0,  855.0, 835.0, 835.0, 560.0),
        ],
        # Unified airborne contested catch plane so 0 scissor seam occurs between #11 & #25!
        "cutout_layer_specs": [
            ("hero_julio_rowe_catch", (842, 8, 1305, 768), 1205.0, 768.0, True),
        ],
        "b2_ribbon_uvs": [
            (495.0, 620.0),
            (890.0, 595.0),
            (1085.0, 590.0),
            (1195.0, 665.0),
            (1215.0, 745.0),
        ],
        "b2_target_ring_uv": (1195.0, 665.0),
        "b2_orbit": [
            (-4.60, -45.20, 13.85, -4.85, -1.50, 0.72, 95.0, 2.6),
            (-5.85, -44.40, 13.35, -5.05, -1.58, 0.76, 95.5, 2.6),
            (0.65,  -46.90, 15.20, -4.75, -1.45, 0.58, 94.0, 2.8),
        ],
    },
    "cue_014": {
        "short_id": "cue_014",
        "pilot_cue_id": "pilot_cue_014",
        "act_index": 3,
        "title": "#98 Trey Flowers 12-Yard Knockback Sack (NE 23 -> NE 35)",
        "out_mp4_name": "cue_014_flowers_base.mp4",
        "src_video_name": "chapter_10_footage.mp4",
        "decode_start": 416,
        "decode_end": 581,
        "homography_start": 416,
        "homography_end": 580,
        "homography_step": 4,
        "roi_zoom_box": (260, 80, 1280, 650),
        "has_crimson_endzone": False,
        "total_frames": 600,
        "duration_sec": 20.0,
        "b1_hold_end": 21,       # 0.70s pre-snap spotlight hold
        "b1_end": 180,           # 0.00..6.00s Beat 1
        "b2_start": 181,         # 6.00..11.50s Beat 2 (165 frames Blender OPTIX)
        "b2_end": 345,
        "b3_start": 346,         # 11.50..20.00s Beat 3 -> hits Golden Breath #2 at 17.30s!
        "src_start": 418.0,
        "src_after_hold": 423.0,
        "freeze_src_frame": 476,
        "impact_src_frame": 518.0,
        "impact_out_frame": 519,  # 17.30s == EXACT start of Golden Breath #2 (17.3..20.0s)!
        "src_end": 566.0,
        "max_zoom": 1.60,
        "end_zoom": 1.18,
        "punchin_center_uv": (565.0, 365.0),
        "punchin_follow_uv": (885.0, 415.0),
        "impact_turf_uv": (555.0, 385.0),
        "golden_breath": {"start_sec": 17.3, "end_sec": 20.0, "start_frame": 519, "end_frame": 600},
        "focus_player": "Trey Flowers",
        "jersey": "#98",
        "headshot_slug": "trey_flowers",
        "secondary_player": "Matt Ryan",
        "secondary_jersey": "#2",
        "primary_rgba": (0.00, 0.96, 0.84, 1.0),    # Patriots Prime Cyan
        "secondary_rgba": (0.98, 0.66, 0.08, 1.0),  # Pocket Collapse Amber->Crimson
        "defender_rgba": (1.00, 0.74, 0.14, 1.0),
        "primary_countdown_arc": False,
        "secondary_countdown_arc": True,            # Shrinking QB pocket arc under #2 Matt Ryan!
        "primary_knots": [
            (418.0,  985.0, 295.0,  965.0, 145.0),
            (444.0,  865.0, 285.0,  835.0, 135.0),
            (464.0,  625.0, 295.0,  575.0, 145.0),
            (476.0,  615.0, 365.0,  575.0, 195.0),
            (492.0,  495.0, 395.0,  535.0, 265.0),
            (506.0,  485.0, 435.0,  425.0, 355.0),
            (518.0,  745.0, 465.0,  715.0, 365.0),
            (540.0,  895.0, 445.0,  865.0, 295.0),
            (566.0, 1135.0, 565.0, 1125.0, 295.0),
        ],
        "secondary_knots": [
            (418.0,  785.0, 255.0,  795.0, 115.0),
            (444.0,  715.0, 245.0,  725.0, 105.0),
            (464.0,  435.0, 315.0,  425.0, 175.0),
            (476.0,  505.0, 385.0,  500.0, 225.0),
            (492.0,  585.0, 345.0,  615.0, 215.0),
            (506.0,  415.0, 395.0,  385.0, 225.0),
            (518.0,  545.0, 385.0,  465.0, 335.0),
            (540.0,  595.0, 365.0,  515.0, 325.0),
            (566.0,  815.0, 395.0,  765.0, 275.0),
        ],
        # Unified pocket-clash & mid-trench planes (Hightower extracted first so 0 helmets are ever sliced!)
        "cutout_layer_specs": [
            ("hero_hightower_loop",     (1212, 318, 1475, 598), 1288.0, None, True),
            ("hero_flowers_ryan_clash", (428,  68,  818,  422), 595.0,  None, True),
            ("grp_mid_trench",          (885,  16,  1422, 435), 1125.0, None, False),
        ],
        "b2_ribbon_uvs": [
            (985.0, 295.0),
            (840.0, 290.0),
            (685.0, 325.0),
            (575.0, 370.0),
            (495.0, 385.0),
        ],
        "b2_target_ring_uv": (505.0, 385.0),
        "b2_orbit": [
            (-5.10, -45.00, 13.75, -5.80, -1.50, 0.70, 95.0, 2.6),
            (-6.20, -44.20, 13.30, -6.05, -1.60, 0.75, 95.5, 2.6),
            (0.60,  -46.80, 15.15, -5.30, -1.45, 0.56, 94.0, 2.8),
        ],
    },
    "cue_018": {
        "short_id": "cue_018",
        "pilot_cue_id": "pilot_cue_018",
        "act_index": 4,
        "title": "#11 Julian Edelman 2-Inch Off-The-Turf Miracle Catch (ATL 41)",
        "out_mp4_name": "cue_018_edelman_base.mp4",
        "src_video_name": "chapter_11_footage.mp4",
        "decode_start": 745,
        "decode_end": 1006,
        # Restrict clean-turf homography to settled ATL 41 turf (f=836..1005, 57 frames -> 0 pan drift!)
        "homography_start": 836,
        "homography_end": 1005,
        "homography_step": 3,
        "roi_zoom_box": (360, 240, 1280, 760),
        "has_crimson_endzone": False,
        "total_frames": 600,
        "duration_sec": 20.0,
        "b1_hold_end": 21,       # 0.70s pre-snap spotlight hold
        "b1_end": 185,           # 0.00..6.17s Beat 1
        "b2_start": 186,         # 6.17..11.67s Beat 2 (165 frames Blender OPTIX)
        "b2_end": 350,
        "b3_start": 351,         # 11.67..20.00s Beat 3 -> hits Golden Breath #3 at 17.20s!
        "src_start": 746.0,
        "src_after_hold": 751.0,
        "freeze_src_frame": 850,
        "impact_src_frame": 886.0,
        "impact_out_frame": 516,  # 17.20s == EXACT start of Golden Breath #3 (17.2..20.0s)!
        "src_end": 936.0,
        "max_zoom": 1.60,
        "end_zoom": 1.24,
        "punchin_center_uv": (755.0, 545.0),
        "punchin_follow_uv": (765.0, 565.0),
        "impact_turf_uv": (745.0, 575.0),
        "golden_breath": {"start_sec": 17.2, "end_sec": 20.0, "start_frame": 516, "end_frame": 600},
        "focus_player": "Julian Edelman",
        "jersey": "#11",
        "headshot_slug": "julian_edelman",
        "secondary_player": "Robert Alford",
        "secondary_jersey": "#23",
        "primary_rgba": (0.00, 0.96, 0.84, 1.0),    # Patriots Prime Cyan
        "secondary_rgba": (0.98, 0.22, 0.26, 1.0),  # Falcons Tipped-Pass Crimson
        "defender_rgba": (1.00, 0.74, 0.12, 1.0),   # Miracle Gold
        "primary_countdown_arc": False,
        "secondary_countdown_arc": False,
        "primary_knots": [
            (746.0, 1005.0, 565.0,  995.0, 425.0),
            (785.0,  815.0, 685.0,  835.0, 555.0),
            (815.0, 1465.0, 665.0, 1485.0, 515.0),
            (843.0,  765.0, 495.0,  775.0, 325.0),
            (850.0,  716.0, 536.0,  795.0, 345.0),
            (858.0,  835.0, 545.0,  925.0, 415.0),
            (868.0,  765.0, 575.0,  825.0, 505.0),
            (876.0,  760.0, 585.0,  845.0, 515.0),
            (886.0,  755.0, 595.0,  855.0, 520.0),
            (936.0,  765.0, 615.0,  875.0, 535.0),
        ],
        "secondary_knots": [
            (746.0,  495.0, 545.0,  485.0, 415.0),
            (785.0,  555.0, 745.0,  545.0, 615.0),
            (815.0, 1295.0, 685.0, 1285.0, 545.0),
            (843.0,  995.0, 525.0,  945.0, 425.0),
            (850.0,  920.0, 672.0,  815.0, 575.0),
            (868.0,  785.0, 595.0,  715.0, 535.0),
            (886.0,  775.0, 615.0,  695.0, 545.0),
            (936.0,  780.0, 625.0,  685.0, 555.0),
        ],
        # 4 completely isolated real-player 3D planes + floating tipped NFL football!
        "cutout_layer_specs": [
            ("hero_edelman_11",      (685, 308, 868, 552),  716.0, None,  True),
            ("hero_alford_23",       (758, 553, 1118, 690), 920.0, None,  True),
            ("hero_neal_22",         (405, 295, 625, 552),  518.0, None,  True),
            ("grp_allen_37",         (38,  612, 322, 932),  168.0, None,  False),
            ("hero_tipped_football", (990, 106, 1074, 180), 935.0, 540.0, True),
        ],
        "b2_ribbon_uvs": [
            (716.0, 536.0),
            (735.0, 555.0),
            (765.0, 575.0),
            (835.0, 585.0),
            (920.0, 640.0),
        ],
        "b2_target_ring_uv": (755.0, 575.0),
        "b2_orbit": [
            (-5.00, -45.10, 13.75, -5.20, -1.50, 0.68, 95.0, 2.6),
            (-6.10, -44.30, 13.30, -5.45, -1.58, 0.74, 95.5, 2.6),
            (0.75,  -46.90, 15.15, -4.95, -1.45, 0.56, 94.0, 2.8),
        ],
    },
    "cue_028": {
        "short_id": "cue_028",
        "pilot_cue_id": "pilot_cue_028",
        "act_index": 5,
        "title": "#28 James White Toss-Right Overtime Walk-Off TD 34-28 OT (ATL 2)",
        "out_mp4_name": "cue_028_white_ot_base.mp4",
        "src_video_name": "chapter_12_footage.mp4",
        "decode_start": 4044,
        "decode_end": 4236,
        "homography_start": 4044,
        "homography_end": 4232,
        "homography_step": 4,
        "roi_zoom_box": (240, 240, 1580, 920),
        "has_crimson_endzone": True,
        "total_frames": 570,
        "duration_sec": 19.0,
        "b1_hold_end": 21,       # 0.70s pre-snap spotlight hold
        "b1_end": 165,           # 0.00..5.50s Beat 1
        "b2_start": 166,         # 5.50..11.00s Beat 2 (165 frames Blender OPTIX)
        "b2_end": 330,
        "b3_start": 331,         # 11.00..19.00s Beat 3 -> hits Golden Breath #4 at 16.20s!
        "src_start": 4046.0,
        "src_after_hold": 4052.0,
        "freeze_src_frame": 4098,
        "impact_src_frame": 4168.0,
        "impact_out_frame": 486,  # 16.20s == EXACT start of Golden Breath #4 (16.2..19.0s)!
        "src_end": 4226.0,
        "max_zoom": 1.60,
        "end_zoom": 1.20,
        "punchin_center_uv": (1065.0, 655.0),
        "punchin_follow_uv": (1185.0, 665.0),
        "impact_turf_uv": (1135.0, 680.0),
        "golden_breath": {"start_sec": 16.2, "end_sec": 19.0, "start_frame": 486, "end_frame": 570},
        "focus_player": "James White",
        "jersey": "#28",
        "headshot_slug": "james_white",
        "secondary_player": "Malcolm Mitchell",
        "secondary_jersey": "#19",
        "primary_rgba": (1.00, 0.76, 0.12, 1.0),    # Championship Walk-Off Gold
        "secondary_rgba": (0.00, 0.96, 0.84, 1.0),  # Patriots Prime Cyan
        "defender_rgba": (0.98, 0.22, 0.28, 1.0),
        "primary_countdown_arc": False,
        "secondary_countdown_arc": False,
        "primary_knots": [
            (4046.0,  325.0, 235.0,  345.0, 105.0),
            (4072.0,  385.0, 315.0,  405.0, 175.0),
            (4098.0,  345.0, 528.0,  365.0, 315.0),
            (4116.0,  585.0, 615.0,  645.0, 415.0),
            (4126.0,  695.0, 645.0,  795.0, 465.0),
            (4136.0,  775.0, 665.0,  865.0, 515.0),
            (4156.0,  865.0, 685.0, 1015.0, 615.0),
            (4168.0,  945.0, 695.0, 1145.0, 665.0),
            (4185.0, 1065.0, 715.0, 1235.0, 685.0),
            (4226.0, 1185.0, 725.0, 1345.0, 645.0),
        ],
        "secondary_knots": [
            (4046.0, 1025.0, 765.0, 1035.0, 625.0),
            (4072.0, 1215.0, 645.0, 1225.0, 515.0),
            (4098.0, 1345.0, 665.0, 1335.0, 475.0),
            (4126.0, 1235.0, 715.0, 1255.0, 515.0),
            (4168.0, 1315.0, 885.0, 1255.0, 595.0),
            (4226.0, 1125.0, 845.0, 1095.0, 565.0),
        ],
        # #28 James White isolated on open emerald grass + unified pursuit pack & goal-line seal planes!
        "cutout_layer_specs": [
            ("hero_white_28",      (265,  284, 466,  556), 345.0,  None, True),
            ("hero_mitchell_seal", (1235, 412, 1618, 742), 1425.0, None, True),
            ("grp_pursuit_pack",   (665,  2,   1135, 605), 885.0,  None, False),
            ("grp_ez_safety",      (1340, 2,   1538, 260), 1442.0, None, False),
        ],
        "b2_ribbon_uvs": [
            (345.0, 528.0),
            (595.0, 615.0),
            (845.0, 665.0),
            (1085.0, 680.0),
            (1265.0, 685.0),
        ],
        "b2_target_ring_uv": (1165.0, 680.0),
        "b2_orbit": [
            (-4.70, -45.20, 13.85, -4.80, -1.50, 0.70, 95.0, 2.6),
            (-5.85, -44.40, 13.35, -5.05, -1.58, 0.75, 95.5, 2.6),
            (0.65,  -46.90, 15.20, -4.70, -1.45, 0.58, 94.0, 2.8),
        ],
    },
}


# ==============================================================================
# 3-BEAT TIMELINE & OPTICAL PUNCH-IN MATH (GENERALIZED FOR ALL 4 PLAYS)
# ==============================================================================
def compute_cue_src_frame(out_f: int, spec: Dict[str, Any]) -> Tuple[float, int]:
    """Smooth C1 3-Beat timeline mapping output frame `1..total_frames` -> `(src_f, beat_idx)`."""
    b1_hold_end = int(spec["b1_hold_end"])
    b1_end = int(spec["b1_end"])
    b2_end = int(spec["b2_end"])
    b3_start = int(spec["b3_start"])
    imp_out = int(spec["impact_out_frame"])
    tot_f = int(spec["total_frames"])

    f_start = float(spec["src_start"])
    f_hold = float(spec["src_after_hold"])
    f_freeze = float(spec["freeze_src_frame"])
    f_imp = float(spec["impact_src_frame"])
    f_end = float(spec["src_end"])

    if out_f <= b1_end:
        if out_f <= b1_hold_end:
            u = (out_f - 1) / max(1.0, float(b1_hold_end - 1))
            src_f = f_start + (f_hold - f_start) * (0.45 * u + 0.55 * u * u)
        else:
            u = (out_f - b1_hold_end) / max(1.0, float(b1_end - b1_hold_end))
            if u <= 0.84:
                um = (u / 0.84) * 0.91
            else:
                v = (u - 0.84) / 0.16
                um = 0.91 + 0.09 * (1.0 - max(0.0, 1.0 - v) ** 2.2)
            src_f = f_hold + um * (f_freeze - f_hold)
        return (src_f, 1)

    if out_f <= b2_end:
        return (f_freeze, 2)

    # Beat 3: smooth ramp from f_freeze -> Practical-RIFE 0.38x slow-mo hitting EXACT f_imp at imp_out!
    n_pre = float(max(12, imp_out - b3_start))
    if out_f <= imp_out:
        # Allocate 30% of pre-impact span to C1 speed-ramp into 0.38x RIFE slow-mo window
        r_frames = max(18, min(42, int(round(0.28 * n_pre))))
        slow_frames = max(6.0, n_pre - float(r_frames))
        # Clamp pure slow-mo slope near 0.38x while respecting total available source frames (f_imp - f_freeze)
        total_span = f_imp - f_freeze
        v_slow = min(0.38, max(0.22, (total_span * 0.76) / slow_frames))
        p_mid = f_imp - v_slow * slow_frames
        v_entry = max(v_slow, min(0.95, 2.0 * (p_mid - f_freeze) / float(r_frames) - v_slow))

        r_end_f = b3_start + r_frames
        if out_f <= r_end_f:
            u = (out_f - b3_start) / max(1.0, float(r_frames))
            m0 = v_entry * float(r_frames)
            m1 = v_slow * float(r_frames)
            h00 = 2 * u**3 - 3 * u**2 + 1
            h10 = u**3 - 2 * u**2 + u
            h01 = -2 * u**3 + 3 * u**2
            h11 = u**3 - u**2
            src_f = h00 * f_freeze + h10 * m0 + h01 * p_mid + h11 * m1
        else:
            src_f = p_mid + float(out_f - r_end_f) * v_slow
        return (min(f_end, max(f_freeze, src_f)), 3)

    # Post-impact Golden Breath climax window (imp_out .. tot_f): 0.38x -> gentle follow-through to f_end
    n_post = max(1.0, float(tot_f - imp_out))
    u = (out_f - imp_out) / n_post
    span_post = max(4.0, f_end - f_imp)
    v0 = min(0.38, span_post / n_post)
    # Integral of v(u) = v0 + dv * smoothstep(u) over [0, 1] is v0 + 0.5 * dv == span_post / n_post
    dv = 2.0 * ((span_post / n_post) - v0)
    src_f = f_imp + n_post * (v0 * u + dv * (u**3 - 0.5 * u**4))
    return (min(f_end, src_f), 3)


def compute_cue_punchin(
    out_f: int,
    spec: Dict[str, Any],
    dyn_focus_uv: Tuple[float, float],
) -> Tuple[float, float, float]:
    """Smooth `1.00x -> 1.60x` optical camera punch-in clamped strictly inside `1920x1080` (`0` black borders)."""
    b2_end = int(spec["b2_end"])
    b3_start = int(spec["b3_start"])
    imp_out = int(spec["impact_out_frame"])
    tot_f = int(spec["total_frames"])
    max_z = float(spec["max_zoom"])
    end_z = float(spec["end_zoom"])
    imp_uv = spec["punchin_center_uv"]
    fol_uv = spec["punchin_follow_uv"]

    if out_f <= b2_end:
        return (1.0, 960.0, 540.0)

    # Blend 55% calibrated impact center + 45% live tracked hero center for rock-steady framing
    aim_u = 0.58 * float(imp_uv[0]) + 0.42 * float(dyn_focus_uv[0])
    aim_v = 0.58 * float(imp_uv[1]) + 0.42 * float(dyn_focus_uv[1])

    hold_end = min(tot_f - 12, imp_out + 28)
    if out_f <= imp_out:
        w = _smootherstep((out_f - b3_start) / max(1.0, float(imp_out - b3_start)))
        zoom = 1.0 + (max_z - 1.0) * w
        target_u = 960.0 * (1.0 - w) + aim_u * w
        target_v = 540.0 * (1.0 - w) + aim_v * w
    elif out_f <= hold_end:
        w = _smoothstep((out_f - imp_out) / max(1.0, float(hold_end - imp_out)))
        zoom = max_z - 0.05 * w
        target_u = aim_u * (1.0 - 0.30 * w) + float(fol_uv[0]) * (0.30 * w)
        target_v = aim_v * (1.0 - 0.30 * w) + float(fol_uv[1]) * (0.30 * w)
    else:
        w = _smootherstep((out_f - hold_end) / max(1.0, float(tot_f - hold_end)))
        z_mid = max_z - 0.05
        zoom = z_mid + (end_z - z_mid) * w
        p_u = aim_u * 0.70 + float(fol_uv[0]) * 0.30
        p_v = aim_v * 0.70 + float(fol_uv[1]) * 0.30
        target_u = p_u * (1.0 - w) + float(fol_uv[0]) * w
        target_v = p_v * (1.0 - w) + float(fol_uv[1]) * w

    # Visceral 2-cycle damped camera impact micro-impulse right at impact frame
    if imp_out <= out_f <= imp_out + 7:
        dt = float(out_f - imp_out)
        decay = math.exp(-dt / 2.2)
        target_u += 5.8 * math.sin(dt * 2.3) * decay
        target_v -= 4.5 * math.cos(dt * 2.1) * decay

    half_w = 960.0 / zoom
    half_h = 540.0 / zoom
    cu = max(half_w + 2.0, min(RES_W - half_w - 2.0, target_u))
    cv_pt = max(half_h + 2.0, min(RES_H - half_h - 2.0, target_v))
    return (round(zoom, 5), round(cu, 4), round(cv_pt, 4))


# ==============================================================================
# CINEMA 3D LUT + EMERALD DEPTH + FIDELITYFX CAS + PERIPHERAL VIGNETTE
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


def build_cinema_grader(lut_3d: Any, height: int = RES_H, width: int = RES_W):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx - 0.5 * width) / (0.5 * width)
    ny = (yy - 0.5 * height) / (0.5 * height)
    r2 = nx * nx + ny * ny
    vignette_np = np.clip(1.0 - 0.135 * (r2**1.15), 0.78, 1.0)[:, :, None].astype(np.float32)

    use_cuda = torch.cuda.is_available()
    lut_gpu = None
    vig_gpu = None
    gauss_k1d = None
    if use_cuda:
        dev = torch.device("cuda")
        # lut_3d has shape [B=33, G=33, R=33, C=3] -> [1, 3, D=33(B), H=33(G), W=33(R)]
        lut_gpu = torch.from_numpy(lut_3d).permute(3, 0, 1, 2).unsqueeze(0).contiguous().to(dev)
        vig_gpu = torch.from_numpy(vignette_np).to(dev)
        ax = torch.arange(-3, 4, dtype=torch.float32, device=dev)
        k1 = torch.exp(-(ax * ax) / (2.0 * 1.05 * 1.05))
        k1 = (k1 / k1.sum()).view(1, 1, 1, 7)
        gauss_k1d = k1

    def _grade(bgr_u8: np.ndarray, apply_vignette: bool = True) -> np.ndarray:
        if use_cuda and lut_gpu is not None and bgr_u8.shape[0] == height and bgr_u8.shape[1] == width:
            with torch.no_grad():
                dev = lut_gpu.device
                bgr_t = torch.from_numpy(bgr_u8).to(dev, dtype=torch.float32)
                rgb = bgr_t.flip(-1) * (1.0 / 255.0)
                # 1. Trilinear 33x33x33 .cube 3D LUT via hardware 5D grid_sample
                grid = (rgb.clamp(0.0, 1.0) * 2.0 - 1.0).unsqueeze(0).unsqueeze(1)  # [1, 1, H, W, 3]
                graded = F.grid_sample(lut_gpu, grid, mode="bilinear", padding_mode="border", align_corners=True)
                graded = graded[0, :, 0].permute(1, 2, 0).contiguous()  # [H, W, 3]

                # 2. Selective NFL Films Emerald-Teal Stadium Turf Enrichment
                r_c, g_c, b_c = graded[:, :, 0], graded[:, :, 1], graded[:, :, 2]
                green_dom = ((g_c - torch.maximum(r_c * 0.88, b_c * 1.05)) * 4.2).clamp(0.0, 1.0)
                not_white = (1.0 - torch.minimum(r_c, b_c) * 1.35).clamp(0.0, 1.0)
                w_turf = (green_dom * not_white).unsqueeze(-1)
                turf_target = torch.stack(
                    [
                        torch.pow((r_c * 0.78).clamp(0.0, 1.0), 1.14),
                        torch.pow((g_c * 0.93).clamp(0.0, 1.0), 1.08),
                        torch.pow((b_c * 1.18 + 0.014).clamp(0.0, 1.0), 0.98),
                    ],
                    dim=-1,
                )
                graded = graded * (1.0 - 0.82 * w_turf) + turf_target * (0.82 * w_turf)
                graded = graded.clamp(0.0, 1.0)
                graded = 0.84 * graded + 0.16 * (graded * graded * (3.0 - 2.0 * graded))

                # 3. FidelityFX Contrast-Adaptive Sharpening (CAS)
                chw = graded.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
                p_chw = F.pad(chw, (1, 1, 1, 1), mode="replicate")
                up = p_chw[:, :, :-2, 1:-1]
                dn = p_chw[:, :, 2:, 1:-1]
                lf = p_chw[:, :, 1:-1, :-2]
                rt = p_chw[:, :, 1:-1, 2:]
                mn = torch.minimum(chw, torch.minimum(torch.minimum(up, dn), torch.minimum(lf, rt)))
                mx = torch.maximum(chw, torch.maximum(torch.maximum(up, dn), torch.maximum(lf, rt)))
                amp = torch.sqrt((torch.minimum(mn, 1.0 - mx) / torch.clamp(mx, min=1e-4)).clamp(0.0, 1.0))
                w_cas = -amp * (1.0 / 5.6)
                cas_chw = (chw + (up + dn + lf + rt) * w_cas) / (1.0 + 4.0 * w_cas)

                # Separable sigma=1.05 unsharp micro-detail polish
                kh = gauss_k1d.expand(3, 1, 1, 7)
                kv = gauss_k1d.transpose(2, 3).expand(3, 1, 7, 1)
                blur_h = F.conv2d(F.pad(cas_chw, (3, 3, 0, 0), mode="replicate"), kh, groups=3)
                blur_hv = F.conv2d(F.pad(blur_h, (0, 0, 3, 3), mode="replicate"), kv, groups=3)
                sharp = (cas_chw + 0.24 * (cas_chw - blur_hv)).clamp(0.0, 1.0)[0].permute(1, 2, 0)

                if apply_vignette and vig_gpu is not None:
                    sharp = sharp * vig_gpu

                out_bgr = (sharp.flip(-1) * 255.0 + 0.5).clamp(0.0, 255.0).to(torch.uint8).cpu().numpy()
                return np.ascontiguousarray(out_bgr)

        rgb = bgr_u8[:, :, ::-1].astype(np.float32) / 255.0

        # 1. Trilinear 33x33x33 .cube 3D LUT interpolation (CPU fallback)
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
        graded = np.clip(graded, 0.0, 1.0)
        graded = 0.84 * graded + 0.16 * (graded * graded * (3.0 - 2.0 * graded))

        up = np.pad(graded[:-1, :, :], ((1, 0), (0, 0), (0, 0)), mode="edge")
        dn = np.pad(graded[1:, :, :], ((0, 1), (0, 0), (0, 0)), mode="edge")
        lf = np.pad(graded[:, :-1, :], ((0, 0), (1, 0), (0, 0)), mode="edge")
        rt = np.pad(graded[:, 1:, :], ((0, 0), (0, 1), (0, 0)), mode="edge")

        mn = np.minimum(graded, np.minimum(np.minimum(up, dn), np.minimum(lf, rt)))
        mx = np.maximum(graded, np.maximum(np.maximum(up, dn), np.maximum(lf, rt)))
        amp = np.sqrt(np.clip(np.minimum(mn, 1.0 - mx) / np.maximum(mx, 1e-4), 0.0, 1.0))
        w_cas = -amp * (1.0 / 5.6)
        cas_out = (graded + (up + dn + lf + rt) * w_cas) / (1.0 + 4.0 * w_cas)

        blur_fine = cv2.GaussianBlur(cas_out, (0, 0), 1.05)
        sharp = np.clip(cas_out + 0.24 * (cas_out - blur_fine), 0.0, 1.0)

        if apply_vignette and sharp.shape[0] == height and sharp.shape[1] == width:
            sharp = sharp * vignette_np

        return np.clip(sharp[:, :, ::-1] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    return _grade


# ==============================================================================
# 3D PERSPECTIVE TURF AR & RAZOR SHOCKWAVE RENDERER (STRICTLY UNDER FULL-BODY MATTE!)
# ==============================================================================
def render_perspective_turf_ar_under_matte(
    plate_bgr: Any,
    fullbody_matte_u8: Any,
    ring_specs: Sequence[Dict[str, Any]],
    vapor_pts_3d: Optional[Sequence[Tuple[float, float, float]]] = None,
    vapor_rgba: Tuple[float, float, float, float] = (0.0, 0.96, 0.84, 1.0),
    vapor_alpha: float = 0.0,
    shockwave_spec: Optional[Dict[str, Any]] = None,
    zoom_affine: Optional[Tuple[float, float, float]] = None,
) -> Any:
    """Render perspective-projected 3D turf rings, shrinking QB pocket arc, curved velocity vapor
    ribbon, and razor-thin (`minor_radius <= 0.014 yd`) Beat-3 shockwave ripples in HDR linear space
    with optical bloom, then restore `100%` of `fullbody_matte_u8` foreground pixels (`0%` jersey bleed!)."""
    import cv2
    import numpy as np

    ss = 2  # 2x supersampled anti-aliased vector rasterization on exact active ROIs
    emit_hdr = np.zeros((RES_H, RES_W, 3), dtype=np.float32)
    alpha_acc = np.zeros((RES_H, RES_W), dtype=np.float32)

    z_val, cu, cv_pt = zoom_affine if zoom_affine is not None else (1.0, 960.0, 540.0)

    def _proj_pt(wx: float, wy: float, wz: float = 0.015) -> Tuple[int, int]:
        u, v = world_to_sideline_px(wx, wy, wz)
        if z_val > 1.0005:
            u = 960.0 + (u - cu) * z_val
            v = 540.0 + (v - cv_pt) * z_val
        return (int(round(u * ss)), int(round(v * ss)))

    def _draw_3d_polyline_layer(
        pts_world: Sequence[Tuple[float, float, float]],
        bgr_float: Tuple[float, float, float],
        width_yd: float,
        layer_alpha: float,
        closed: bool = False,
    ) -> None:
        if layer_alpha <= 0.004 or len(pts_world) < 2:
            return
        pts_2d = np.array([_proj_pt(p[0], p[1], p[2]) for p in pts_world], dtype=np.int32)
        mid_w = pts_world[len(pts_world) // 2]
        p_a = _proj_pt(mid_w[0], mid_w[1], mid_w[2])
        p_b = _proj_pt(mid_w[0] + width_yd, mid_w[1], mid_w[2])
        thick_ss = max(2, int(round(math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1]))))
        pad_px = thick_ss + 6

        # Rasterize strictly inside 2x-aligned ROI bounding box (25x faster than full-screen 4K canvas)
        rx0 = max(0, (int(pts_2d[:, 0].min()) - pad_px) // ss)
        ry0 = max(0, (int(pts_2d[:, 1].min()) - pad_px) // ss)
        rx1 = min(RES_W, (int(pts_2d[:, 0].max()) + pad_px + ss - 1) // ss)
        ry1 = min(RES_H, (int(pts_2d[:, 1].max()) + pad_px + ss - 1) // ss)
        if rx1 <= rx0 or ry1 <= ry0:
            return

        sub_w_ss = (rx1 - rx0) * ss
        sub_h_ss = (ry1 - ry0) * ss
        canvas = np.zeros((sub_h_ss, sub_w_ss), dtype=np.uint8)
        pts_local = pts_2d.copy()
        pts_local[:, 0] -= rx0 * ss
        pts_local[:, 1] -= ry0 * ss
        cv2.polylines(canvas, [pts_local], isClosed=closed, color=255, thickness=thick_ss, lineType=cv2.LINE_AA)
        mask_roi = cv2.resize(canvas, (rx1 - rx0, ry1 - ry0), interpolation=cv2.INTER_AREA).astype(np.float32) * (
            float(layer_alpha) / 255.0
        )
        emit_slice = emit_hdr[ry0:ry1, rx0:rx1]
        for c_i in range(3):
            emit_slice[:, :, c_i] += mask_roi * bgr_float[c_i]
        alpha_slice = alpha_acc[ry0:ry1, rx0:rx1]
        np.maximum(alpha_slice, np.clip(mask_roi, 0.0, 0.92), out=alpha_slice)

    # 1. Curved Ground Velocity Vapor Trail (`Z = 0.014` yd)
    if vapor_pts_3d is not None and len(vapor_pts_3d) >= 3 and vapor_alpha > 0.01:
        vbgr = (vapor_rgba[2] * 1.15, vapor_rgba[1] * 1.15, vapor_rgba[0] * 1.15)
        n_v = len(vapor_pts_3d)
        # Draw 4 tapered comet segments so tail fades & narrows sleekly behind hero's cleats
        for s_idx in range(4):
            i0 = int((s_idx / 4.0) * (n_v - 1))
            i1 = int(((s_idx + 1) / 4.0) * (n_v - 1)) + 1
            seg = vapor_pts_3d[max(0, i0) : min(n_v, i1 + 1)]
            frac = (s_idx + 1) / 4.0
            _draw_3d_polyline_layer(
                seg,
                vbgr,
                width_yd=0.12 + 0.22 * frac,
                layer_alpha=vapor_alpha * (0.22 + 0.58 * frac),
                closed=False,
            )

    # 2. Perspective-Projected 3D Prime Vision Turf Rings + Rotating Dashes / Shrinking Pocket Arc
    for rs in ring_specs:
        r_alpha = float(rs.get("alpha", 0.0))
        if r_alpha <= 0.01:
            continue
        cx_w, cy_w, _ = rs["center_3d"]
        rad_yd = float(rs.get("radius_yd", 1.08))
        rgba_m = rs["rgba_main"]
        rgba_s = rs["rgba_sec"]
        bgr_m = (rgba_m[2] * 1.22, rgba_m[1] * 1.22, rgba_m[0] * 1.22)
        bgr_s = (rgba_s[2] * 1.25, rgba_s[1] * 1.25, rgba_s[0] * 1.25)

        # Soft ground aura pool inside ring
        u_c, v_c = world_to_sideline_px(cx_w, cy_w, 0.01)
        u_r, _ = world_to_sideline_px(cx_w + rad_yd * 1.25, cy_w, 0.01)
        _, v_r = world_to_sideline_px(cx_w, cy_w + rad_yd * 1.25, 0.01)
        if z_val > 1.0005:
            u_c = 960.0 + (u_c - cu) * z_val
            v_c = 540.0 + (v_c - cv_pt) * z_val
            u_r = 960.0 + (u_r - cu) * z_val
            v_r = 540.0 + (v_r - cv_pt) * z_val
        rx_px = max(8, int(round(abs(u_r - u_c))))
        ry_px = max(5, int(round(abs(v_r - v_c))))
        if -200 <= u_c <= RES_W + 200 and -200 <= v_c <= RES_H + 200:
            sig_a = max(3.0, rx_px * 0.35)
            pad_a = int(round(rx_px + 3.2 * sig_a + 6))
            ax0 = max(0, int(round(u_c)) - pad_a)
            ay0 = max(0, int(round(v_c)) - pad_a)
            ax1 = min(RES_W, int(round(u_c)) + pad_a)
            ay1 = min(RES_H, int(round(v_c)) + pad_a)
            if ax1 > ax0 and ay1 > ay0:
                aura = np.zeros((ay1 - ay0, ax1 - ax0), dtype=np.float32)
                cv2.ellipse(
                    aura,
                    (int(round(u_c)) - ax0, int(round(v_c)) - ay0),
                    (rx_px, ry_px),
                    0.0,
                    0.0,
                    360.0,
                    1.0,
                    -1,
                    cv2.LINE_AA,
                )
                aura = cv2.GaussianBlur(aura, (0, 0), sig_a) * (0.20 * r_alpha)
                emit_sub = emit_hdr[ay0:ay1, ax0:ax1]
                for c_i in range(3):
                    emit_sub[:, :, c_i] += aura * bgr_m[c_i]

        # Outer 3D torus (`minor_radius = 0.032 yd` -> width `0.064 yd`)
        outer_pts = [
            (cx_w + rad_yd * math.cos(a), cy_w + rad_yd * math.sin(a), 0.018)
            for a in [2.0 * math.pi * k / 64.0 for k in range(64)]
        ]
        _draw_3d_polyline_layer(outer_pts, bgr_m, width_yd=0.064, layer_alpha=0.88 * r_alpha, closed=True)

        # Inner rotating 3-dash telemetry ring OR shrinking QB pocket collapse arc
        r_in = rad_yd * 0.75
        if rs.get("countdown_frac") is not None:
            frac_arc = max(0.05, min(1.0, float(rs["countdown_frac"])))
            n_arc = max(6, int(round(48 * frac_arc)))
            arc_pts = [
                (
                    cx_w + r_in * math.cos(math.radians(90.0 - k * (355.0 * frac_arc / max(1, n_arc - 1)))),
                    cy_w + r_in * math.sin(math.radians(90.0 - k * (355.0 * frac_arc / max(1, n_arc - 1)))),
                    0.022,
                )
                for k in range(n_arc)
            ]
            _draw_3d_polyline_layer(arc_pts, bgr_s, width_yd=0.072, layer_alpha=0.92 * r_alpha, closed=False)
        else:
            rot_rad = float(rs.get("rot_rad", 0.0))
            for seg_i in range(3):
                b_ang = rot_rad + math.radians(seg_i * 120.0)
                dash_pts = [
                    (cx_w + r_in * math.cos(b_ang + math.radians(k * 5.8)), cy_w + r_in * math.sin(b_ang + math.radians(k * 5.8)), 0.022)
                    for k in range(12)
                ]
                _draw_3d_polyline_layer(dash_pts, bgr_s, width_yd=0.050, layer_alpha=0.90 * r_alpha, closed=False)

    # 3. Beat-3 Delicate Razor-Thin (`minor_radius <= 0.014 yd` -> width `<= 0.028 yd`) Impact Shockwave!
    if shockwave_spec is not None and float(shockwave_spec.get("alpha1", 0.0)) > 0.005:
        sx_w, sy_w, _ = shockwave_spec["center_3d"]
        r1 = float(shockwave_spec["r1_yd"])
        r2 = float(shockwave_spec["r2_yd"])
        a1 = float(shockwave_spec["alpha1"])
        a2 = float(shockwave_spec["alpha2"])
        c1 = shockwave_spec.get("rgba1", (0.04, 0.94, 0.86, 1.0))
        c2 = shockwave_spec.get("rgba2", (1.00, 0.72, 0.12, 1.0))

        pts_sw1 = [
            (sx_w + r1 * math.cos(a), sy_w + r1 * math.sin(a), 0.012)
            for a in [2.0 * math.pi * k / 84.0 for k in range(84)]
        ]
        # minor_radius = 0.014 yd -> diameter = 0.028 yd (razor-thin!)
        _draw_3d_polyline_layer(pts_sw1, (c1[2] * 1.30, c1[1] * 1.30, c1[0] * 1.30), width_yd=0.028, layer_alpha=a1, closed=True)

        if a2 > 0.005:
            pts_sw2 = [
                (sx_w + r2 * math.cos(a), sy_w + r2 * math.sin(a), 0.014)
                for a in [2.0 * math.pi * k / 84.0 for k in range(84)]
            ]
            # minor_radius = 0.010 yd -> diameter = 0.020 yd (hairline echo!)
            _draw_3d_polyline_layer(pts_sw2, (c2[2] * 1.25, c2[1] * 1.25, c2[0] * 1.25), width_yd=0.020, layer_alpha=a2, closed=True)

    if float(emit_hdr.max()) <= 1e-4:
        return plate_bgr

    # Optical Fog-Glow Bloom on turf BEFORE full-body player holdout restoration (2x/4x pyramid = 35x faster, 0 loss!)
    emit_half = cv2.resize(emit_hdr, (RES_W // 2, RES_H // 2), interpolation=cv2.INTER_AREA)
    bloom_tight = cv2.resize(cv2.GaussianBlur(emit_half, (0, 0), 2.75), (RES_W, RES_H), interpolation=cv2.INTER_LINEAR)
    emit_qtr = cv2.resize(emit_half, (RES_W // 4, RES_H // 4), interpolation=cv2.INTER_AREA)
    bloom_wide = cv2.resize(cv2.GaussianBlur(emit_qtr, (0, 0), 4.0), (RES_W, RES_H), interpolation=cv2.INTER_LINEAR)
    turf_glow_bgr = (emit_hdr + 0.42 * bloom_tight + 0.22 * bloom_wide) * 255.0

    plate_f = plate_bgr.astype(np.float32)
    a_3 = alpha_acc[:, :, None]
    ar_over_turf = np.clip(plate_f * (1.0 - 0.55 * a_3) + turf_glow_bgr, 0.0, 255.0)

    # ZERO-FRINGE FULL-BODY 22-PLAYER HOLDOUT RESTORATION (`0.0%` Jersey Bleed!)
    fg_alpha = np.clip((fullbody_matte_u8.astype(np.float32) / 255.0) * 1.35, 0.0, 1.0)[:, :, None]
    composited = ar_over_turf * (1.0 - fg_alpha) + plate_f * fg_alpha
    return np.clip(composited + 0.5, 0.0, 255.0).astype(np.uint8)


# ==============================================================================
# STAGE 1 (SYSTEM PYTHON): SEGMENTATION, CLEAN TURF, CUTOUTS & BEAT-1/BEAT-3 PLATES
# ==============================================================================
def prepare_cue_assets_and_live_beats(cue_key: str) -> Dict[str, Any]:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    if str(PROJECT_ROOT / "vendor_pkgs") not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT / "vendor_pkgs"))

    import cv2
    import numpy as np
    import torch
    import torchvision
    from src.optical_flow_slowmo import get_slowmo_engine

    spec = HERO_CLIMAX_SPECS[cue_key]
    work_dir = CLIMAX_DIR / f"work_{cue_key}"
    cutouts_dir = work_dir / "cutouts"
    b2_frames_dir = work_dir / "b2_frames"
    all_frames_dir = work_dir / "final_frames"
    for d in (work_dir, cutouts_dir, b2_frames_dir, all_frames_dir):
        d.mkdir(parents=True, exist_ok=True)

    src_video = PROJECT_ROOT / "assets" / "footage" / spec["src_video_name"]
    if not src_video.exists():
        raise FileNotFoundError(f"Missing source footage: {src_video}")
    if not LUT_CUBE_PATH.exists():
        raise FileNotFoundError(f"Missing 3D LUT: {LUT_CUBE_PATH}")

    t_start = time.time()
    lut_3d = load_cube_lut_33(LUT_CUBE_PATH)

    f_dec_start = int(spec["decode_start"])
    f_dec_end = int(spec["decode_end"])
    freeze_fn = int(spec["freeze_src_frame"])

    print(f"[{cue_key}] Decoding {src_video.name} f={f_dec_start}..{f_dec_end} with 21.7% 16:9 top-crop...")
    cap = cv2.VideoCapture(str(src_video))
    raw_ungraded: Dict[int, np.ndarray] = {}
    graded_frames: Dict[int, np.ndarray] = {}
    raw_720_freeze: Optional[np.ndarray] = None

    cap.set(cv2.CAP_PROP_POS_FRAMES, f_dec_start)
    for fn in range(f_dec_start, f_dec_end + 1):
        ok, frm = cap.read()
        if not ok or frm is None:
            break
        if fn == freeze_fn:
            raw_720_freeze = frm.copy()
        crop = frm[CROP_Y1:CROP_Y2, CROP_X1:CROP_X2]
        hd = cv2.resize(crop, (RES_W, RES_H), interpolation=cv2.INTER_LANCZOS4)
        raw_ungraded[fn] = hd
    cap.release()
    if freeze_fn not in raw_ungraded:
        raise RuntimeError(f"[{cue_key}] Freeze frame {freeze_fn} missing in decoded range!")

    # --------------------------------------------------------------------------
    # GPU Pass 1 (Locked): CUDA 3D LUT Grade + Dual-Pass MaskRCNN_ResNet50_FPN_V2 + HSV Turf-Chroma
    # --------------------------------------------------------------------------
    fullbody_masks: Dict[int, np.ndarray] = {}
    cleanplate_dilated_masks: Dict[int, np.ndarray] = {}
    rx1, ry1, rx2, ry2 = spec["roi_zoom_box"]
    has_ez = bool(spec["has_crimson_endzone"])
    xx_1080 = np.broadcast_to(np.arange(RES_W, dtype=np.float32)[None, :], (RES_H, RES_W))

    fn_keys = sorted(raw_ungraded.keys())
    with GPUHeavyLock(f"{cue_key}_maskrcnn_v2"):
        grade_1080 = build_cinema_grader(lut_3d, RES_H, RES_W)
        grade_ext = build_cinema_grader(lut_3d, EXT_H, EXT_W)
        for fn in fn_keys:
            graded_frames[fn] = grade_1080(raw_ungraded[fn], apply_vignette=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[{cue_key}] Dual-Pass MaskRCNN_ResNet50_FPN_V2 on {device} ({len(fn_keys)} frames)...")
        mask_model = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights="DEFAULT").to(device).eval()
        with torch.no_grad():
            for b_idx in range(0, len(fn_keys), 3):
                batch_fns = fn_keys[b_idx : b_idx + 3]
                full_tensors = []
                roi_tensors = []
                for fn in batch_fns:
                    rgb = cv2.cvtColor(raw_ungraded[fn], cv2.COLOR_BGR2RGB)
                    full_tensors.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(device))
                    roi_rgb = cv2.resize(rgb[ry1:ry2, rx1:rx2], (1280, 720), interpolation=cv2.INTER_LINEAR)
                    roi_tensors.append(torch.from_numpy(roi_rgb).permute(2, 0, 1).float().div(255.0).to(device))

                outs_full = mask_model(full_tensors)
                outs_roi = mask_model(roi_tensors)

                for fn, out_f, out_r in zip(batch_fns, outs_full, outs_roi):
                    frm = raw_ungraded[fn]
                    hsv = cv2.cvtColor(frm, cv2.COLOR_BGR2HSV)
                    b_ch = frm[:, :, 0].astype(np.float32)
                    g_ch = frm[:, :, 1].astype(np.float32)
                    r_ch = frm[:, :, 2].astype(np.float32)

                    is_pure_green_turf = (
                        (hsv[:, :, 0] >= 31)
                        & (hsv[:, :, 0] <= 84)
                        & (hsv[:, :, 1] >= 40)
                        & (hsv[:, :, 2] >= 30)
                        & (g_ch > r_ch * 1.09)
                        & (g_ch > b_ch * 1.14)
                    )
                    is_general_turf = (
                        (hsv[:, :, 0] >= 28)
                        & (hsv[:, :, 0] <= 86)
                        & (hsv[:, :, 1] >= 32)
                        & (hsv[:, :, 2] >= 26)
                    )
                    if has_ez:
                        # Crimson painted endzone grass on right side (x > 1255): maroon paint vs white/navy/bright-helmet players
                        is_ez_maroon_turf = (
                            (xx_1080 > 1255.0)
                            & ((hsv[:, :, 0] <= 16) | (hsv[:, :, 0] >= 165))
                            & (hsv[:, :, 1] >= 45)
                            & (hsv[:, :, 1] <= 175)
                            & (hsv[:, :, 2] >= 45)
                            & (hsv[:, :, 2] <= 178)
                        )
                        is_general_turf = is_general_turf | is_ez_maroon_turf

                    max_prob = np.zeros((RES_H, RES_W), dtype=np.float32)

                    keep_f = ((out_f["labels"] == 1) & (out_f["scores"] > 0.28)) | (
                        (out_f["labels"] == 37) & (out_f["scores"] > 0.22)
                    )
                    boxes_f = out_f["boxes"][keep_f].cpu().numpy()
                    labels_f = out_f["labels"][keep_f].cpu().numpy()
                    masks_f = out_f["masks"][keep_f, 0].cpu().numpy()
                    for box, lb, mp in zip(boxes_f, labels_f, masks_f):
                        bh = box[3] - box[1]
                        if lb == 1 and (bh < 45 or bh > 760):
                            continue
                        max_prob = np.maximum(max_prob, mp)

                    keep_r = ((out_r["labels"] == 1) & (out_r["scores"] > 0.30)) | (
                        (out_r["labels"] == 37) & (out_r["scores"] > 0.22)
                    )
                    masks_r = out_r["masks"][keep_r, 0].cpu().numpy()
                    for mp_r in masks_r:
                        mp_roi = cv2.resize(mp_r, (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_LINEAR)
                        max_prob[ry1:ry2, rx1:rx2] = np.maximum(max_prob[ry1:ry2, rx1:rx2], mp_roi)

                    core_bin = (max_prob > 0.24).astype(np.uint8) * 255
                    dil_bin = cv2.dilate(core_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=1)
                    fg_bool = (
                        (max_prob > 0.72)
                        | ((max_prob > 0.48) & (~is_pure_green_turf))
                        | (((max_prob > 0.16) | (dil_bin > 0)) & (~is_general_turf) & (~is_pure_green_turf))
                    )
                    fg_u8 = fg_bool.astype(np.uint8) * 255
                    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                    fg_blur = cv2.GaussianBlur(fg_u8, (3, 3), 0.85)
                    fg_crisp = np.where(fg_u8 > 0, np.maximum(fg_u8, fg_blur), (fg_blur * 0.6).astype(np.uint8))
                    fullbody_masks[fn] = fg_crisp

                    cleanplate_dilated_masks[fn] = cv2.dilate(
                        (max_prob > 0.16).astype(np.uint8) * 255,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)),
                        iterations=1,
                    )
        del mask_model

    # --------------------------------------------------------------------------
    # CPU Pass: Multi-Frame (>=35..58f) LK-RANSAC Homography Clean Turf Recovery
    # --------------------------------------------------------------------------
    h_start = int(spec["homography_start"])
    h_end = int(spec["homography_end"])
    h_step = int(spec["homography_step"])
    sample_fns = sorted(set([fn for fn in range(h_start, h_end + 1, h_step) if fn in raw_ungraded] + [freeze_fn]))
    idx_ref = sample_fns.index(freeze_fn)
    grays = {fn: cv2.cvtColor(raw_ungraded[fn], cv2.COLOR_BGR2GRAY) for fn in sample_fns}
    H_to_ref: Dict[int, np.ndarray] = {freeze_fn: np.eye(3, dtype=np.float64)}

    def _step_homography(fn_src: int, fn_dst: int) -> np.ndarray:
        valid = ((cleanplate_dilated_masks[fn_src] == 0) & (cleanplate_dilated_masks[fn_dst] == 0)).astype(np.uint8) * 255
        p0 = cv2.goodFeaturesToTrack(grays[fn_src], maxCorners=1500, qualityLevel=0.008, minDistance=12, mask=valid)
        if p0 is None or len(p0) < 14:
            return np.eye(3, dtype=np.float64)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(grays[fn_src], grays[fn_dst], p0, None, winSize=(25, 25), maxLevel=4)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(grays[fn_dst], grays[fn_src], p1, None, winSize=(25, 25), maxLevel=4)
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(p0 - p0r, axis=2).ravel() < 1.2)
        if int(ok.sum()) < 10:
            return np.eye(3, dtype=np.float64)
        H, _ = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 2.2)
        return H if H is not None else np.eye(3, dtype=np.float64)

    for k in range(idx_ref - 1, -1, -1):
        fn_c, fn_n = sample_fns[k], sample_fns[k + 1]
        H_to_ref[fn_c] = H_to_ref[fn_n] @ _step_homography(fn_c, fn_n)
    for k in range(idx_ref + 1, len(sample_fns)):
        fn_c, fn_p = sample_fns[k], sample_fns[k - 1]
        H_to_ref[fn_c] = H_to_ref[fn_p] @ _step_homography(fn_c, fn_p)

    ref_raw = raw_ungraded[freeze_fn]
    yy_1080, xx_grid_1080 = np.mgrid[0:RES_H, 0:RES_W]

    # Protect painted non-green stadium logos / virtual down-and-distance banners / crimson endzone from chroma expansion
    painted_logo_zone = np.zeros((RES_H, RES_W), dtype=bool)
    if cue_key == "cue_014":
        painted_logo_zone = (xx_grid_1080 > 1030) & (yy_1080 > 235)
    elif cue_key == "cue_018":
        painted_logo_zone = (xx_grid_1080 > 1510) & (yy_1080 > 475)
    elif cue_key == "cue_028":
        painted_logo_zone = (
            (xx_grid_1080 > 1220)
            | ((xx_grid_1080 < 355) & (yy_1080 < 178))
            | ((xx_grid_1080 > 435) & (xx_grid_1080 < 1105) & (yy_1080 < 142))
        )

    # Pre-refine freeze-frame full-body + geodesic helmet/limb silhouette BEFORE clean-turf hole_u8!
    frz_bgr = graded_frames[freeze_fn]
    frz_fg = fullbody_masks[freeze_fn].copy()
    hsv_raw_frz = cv2.cvtColor(ref_raw, cv2.COLOR_BGR2HSV)
    b_rf = ref_raw[:, :, 0].astype(np.float32)
    g_rf = ref_raw[:, :, 1].astype(np.float32)
    r_rf = ref_raw[:, :, 2].astype(np.float32)
    is_green_raw_frz = (
        (hsv_raw_frz[:, :, 0] >= 29)
        & (hsv_raw_frz[:, :, 0] <= 86)
        & (hsv_raw_frz[:, :, 1] >= 36)
        & (g_rf > r_rf * 1.05)
        & (g_rf > b_rf * 1.08)
    )
    # Straight white yardline chalk outside core MaskRCNN body is excluded from multi-step geodesic growth
    core_player_band = cv2.dilate((frz_fg > 95).astype(np.uint8), np.ones((15, 15), np.uint8), iterations=1) > 0
    is_white_chalk = (hsv_raw_frz[:, :, 1] < 38) & (hsv_raw_frz[:, :, 2] > 158) & (~core_player_band)
    grow_allowed = (~is_green_raw_frz) & (~is_white_chalk) & (~painted_logo_zone) & (hsv_raw_frz[:, :, 2] > 28)

    # Restrict geodesic expansion to cutout bounding boxes so peripheral sidelines never grow
    in_any_cutout_box = np.zeros((RES_H, RES_W), dtype=bool)
    for _, (lx1, ly1, lx2, ly2), _, _, _ in spec["cutout_layer_specs"]:
        in_any_cutout_box[max(0, ly1) : min(RES_H, ly2), max(0, lx1) : min(RES_W, lx2)] = True
    grow_allowed = grow_allowed & in_any_cutout_box

    grown = (frz_fg > 75).astype(np.uint8)
    kern_grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    for _ in range(6):
        grown = np.where(
            (cv2.dilate(grown, kern_grow, iterations=1) > 0) & grow_allowed,
            1,
            grown,
        ).astype(np.uint8)
    grown = cv2.morphologyEx(grown * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    hsv_frz = cv2.cvtColor(frz_bgr, cv2.COLOR_BGR2HSV)
    is_green_frz = (hsv_frz[:, :, 0] >= 33) & (hsv_frz[:, :, 0] <= 84) & (hsv_frz[:, :, 1] >= 42) & (hsv_frz[:, :, 2] <= 205)
    near_body = cv2.dilate(((frz_fg > 80) | (grown > 0)).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    fg_refined = np.where(near_body & (~is_green_frz) & (hsv_frz[:, :, 2] > 34), np.maximum(frz_fg, 248), frz_fg).astype(np.uint8)
    fg_refined = np.maximum(fg_refined, grown)
    tight_body = cv2.dilate(((frz_fg > 105) | (grown > 0)).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    fg_refined = np.where(tight_body, fg_refined, 0).astype(np.uint8)

    # Ensure airborne tipped football (`hero_tipped_football` on cue_018) is cleanly segmented by brown leather chroma!
    for lid, (lx1, ly1, lx2, ly2), _, _, _ in spec["cutout_layer_specs"]:
        if "football" in lid:
            sub_h = hsv_frz[ly1:ly2, lx1:lx2]
            ball_m = (~((sub_h[:, :, 0] >= 30) & (sub_h[:, :, 0] <= 86) & (sub_h[:, :, 1] >= 35))) & (sub_h[:, :, 2] < 185)
            ball_u8 = cv2.morphologyEx((ball_m.astype(np.uint8) * 255), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            fg_refined[ly1:ly2, lx1:lx2] = np.maximum(fg_refined[ly1:ly2, lx1:lx2], ball_u8)

    # Build comprehensive hole_u8 from BOTH MaskRCNN dilation AND geodesic-refined cutouts -> 0% helmet ghosts!
    hole_u8 = np.maximum(
        cleanplate_dilated_masks[freeze_fn],
        cv2.dilate((fg_refined > 16).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))),
    )
    for _, (lx1, ly1, lx2, ly2), _, _, _ in spec["cutout_layer_specs"]:
        if (lx2 - lx1) < 120 and (ly2 - ly1) < 120:
            hole_u8[max(0, ly1 - 8) : min(RES_H, ly2 + 8), max(0, lx1 - 8) : min(RES_W, lx2 + 8)] = 255

    ys, xs = np.where(hole_u8 > 0)
    open_grass_pts = ~painted_logo_zone[ys, xs]
    warped_samples = []
    valid_samples = []
    for fn in sample_fns:
        if fn == freeze_fn:
            continue
        w_img = cv2.warpPerspective(raw_ungraded[fn], H_to_ref[fn], (RES_W, RES_H), flags=cv2.INTER_LINEAR)
        w_msk = cv2.warpPerspective(
            cleanplate_dilated_masks[fn], H_to_ref[fn], (RES_W, RES_H), flags=cv2.INTER_NEAREST, borderValue=255
        )
        both_bg = (w_msk == 0) & (hole_u8 == 0) & (w_img.sum(axis=2) > 20)
        if int(both_bg.sum()) < 35000:
            continue
        mae = float(np.abs(w_img[both_bg].astype(np.float32) - ref_raw[both_bg].astype(np.float32)).mean())
        if mae < 11.5:
            gain = ref_raw[both_bg].astype(np.float32).mean(axis=0) / np.maximum(
                1.0, w_img[both_bg].astype(np.float32).mean(axis=0)
            )
            matched_pts = np.clip(w_img[ys, xs].astype(np.float32) * gain[None, :], 0.0, 255.0)
            # Also reject any unmasked non-turf/non-chalk pixel on open grass in neighbor frame!
            b_m, g_m, r_m = matched_pts[:, 0], matched_pts[:, 1], matched_pts[:, 2]
            mx_m = np.maximum(r_m, np.maximum(g_m, b_m))
            mn_m = np.minimum(r_m, np.minimum(g_m, b_m))
            sat_m = np.where(mx_m > 1.0, (mx_m - mn_m) * (255.0 / np.maximum(1.0, mx_m)), 0.0)
            is_turf_or_chalk_pt = ((g_m > r_m * 1.04) & (g_m > b_m * 1.06)) | ((sat_m < 44.0) & (mx_m > 142.0))
            ok_pt = (w_msk[ys, xs] == 0) & (w_img[ys, xs].sum(axis=1) > 20) & ((~open_grass_pts) | is_turf_or_chalk_pt)
            warped_samples.append(matched_pts)
            valid_samples.append(ok_pt)

    clean_raw_1080 = ref_raw.copy()
    if warped_samples:
        stack_arr = np.stack(warped_samples, axis=0)
        valid_arr = np.stack(valid_samples, axis=0)
        has_any = valid_arr.any(axis=0)
        print(
            f"[{cue_key}] Clean Turf Recovery: {len(warped_samples)} homography frames, "
            f"{100.0 * float(has_any.mean()):.2f}% real turf pixels recovered!"
        )
        for c in range(3):
            ch_masked = np.where(valid_arr, stack_arr[:, :, c], np.nan)
            clean_raw_1080[ys[has_any], xs[has_any], c] = np.clip(
                np.nanmedian(ch_masked[:, has_any], axis=0), 0.0, 255.0
            ).astype(np.uint8)
        if (~has_any).any():
            rem = np.zeros((RES_H, RES_W), dtype=np.uint8)
            rem[ys[~has_any], xs[~has_any]] = 255
            rem = cv2.dilate(rem, np.ones((9, 9), np.uint8), iterations=1)
            clean_raw_1080 = cv2.inpaint(clean_raw_1080, rem, 11.0, cv2.INPAINT_TELEA)
    else:
        clean_raw_1080 = cv2.inpaint(clean_raw_1080, hole_u8, 11.0, cv2.INPAINT_TELEA)

    inner_strict = cv2.dilate(fg_refined, np.ones((17, 17), np.uint8), iterations=1)
    soft_alpha = cv2.GaussianBlur((hole_u8 > 0).astype(np.float32), (27, 27), 7.5)
    soft_alpha = np.where(inner_strict > 0, 1.0, soft_alpha)[:, :, None]
    clean_blended_1080 = np.clip(
        ref_raw.astype(np.float32) * (1.0 - soft_alpha) + clean_raw_1080.astype(np.float32) * soft_alpha,
        0.0,
        255.0,
    ).astype(np.uint8)

    clean_graded_1080 = grade_1080(clean_blended_1080, apply_vignette=False)
    cv2.imwrite(str(cutouts_dir / "clean_turf_plate.png"), clean_graded_1080)

    # Build Spotless Extended 2688x1512 Clean Turf Canvas (strictly y>=78 in raw 720p -> 0% FOX scorebug!)
    ext_raw = cv2.copyMakeBorder(
        clean_blended_1080, EXT_PAD_Y, EXT_PAD_Y, EXT_PAD_X, EXT_PAD_X, borderType=cv2.BORDER_REFLECT_101
    )
    if raw_720_freeze is not None:
        sx_raw = RES_W / float(CROP_X2 - CROP_X1)
        sy_raw = RES_H / float(CROP_Y2 - CROP_Y1)
        safe_y0 = 78
        full_up_w = int(round(1280 * sx_raw))
        full_up_h = int(round((720 - safe_y0) * sy_raw))
        raw_no_bug = cv2.resize(raw_720_freeze[safe_y0:720, 0:1280], (full_up_w, full_up_h), interpolation=cv2.INTER_LANCZOS4)
        off_x = EXT_PAD_X - int(round(CROP_X1 * sx_raw))
        off_y = EXT_PAD_Y - int(round((CROP_Y1 - safe_y0) * sy_raw))
        dx1, dy1 = max(0, off_x), max(0, off_y)
        dx2, dy2 = min(EXT_W, off_x + full_up_w), min(EXT_H, off_y + full_up_h)
        sx1, sy1 = dx1 - off_x, dy1 - off_y
        sx2, sy2 = sx1 + (dx2 - dx1), sy1 + (dy2 - dy1)
        ext_raw[dy1:dy2, dx1:dx2] = raw_no_bug[sy1:sy2, sx1:sx2]

        seam_m = np.zeros((EXT_H, EXT_W), dtype=np.float32)
        seam_m[EXT_PAD_Y : EXT_PAD_Y + RES_H, EXT_PAD_X : EXT_PAD_X + RES_W] = 1.0
        seam_m = cv2.GaussianBlur(seam_m, (35, 35), 9.5)[:, :, None]
        center_pad = cv2.copyMakeBorder(
            clean_blended_1080, EXT_PAD_Y, EXT_PAD_Y, EXT_PAD_X, EXT_PAD_X, borderType=cv2.BORDER_REPLICATE
        )
        ext_raw = np.clip(ext_raw.astype(np.float32) * (1.0 - seam_m) + center_pad.astype(np.float32) * seam_m, 0, 255).astype(np.uint8)

        # Clean any outer-margin non-turf blobs (outside crimson endzone if present)
        hsv_ext = cv2.cvtColor(ext_raw, cv2.COLOR_BGR2HSV)
        margin_mask = np.ones((EXT_H, EXT_W), dtype=np.uint8)
        margin_mask[EXT_PAD_Y + 14 : EXT_PAD_Y + RES_H - 14, EXT_PAD_X + 14 : EXT_PAD_X + RES_W - 14] = 0
        if has_ez:
            margin_mask[:, EXT_PAD_X + 1220 :] = 0
        non_grass_margin = (
            (margin_mask > 0)
            & (~((hsv_ext[:, :, 0] >= 28) & (hsv_ext[:, :, 0] <= 86) & (hsv_ext[:, :, 1] >= 28)))
            & (hsv_ext[:, :, 2] < 192)
        ).astype(np.uint8) * 255
        non_grass_margin = cv2.dilate(non_grass_margin, np.ones((11, 11), np.uint8), iterations=1)
        if int(non_grass_margin.sum()) > 0:
            ext_raw = cv2.inpaint(ext_raw, non_grass_margin, 9.0, cv2.INPAINT_TELEA)

    clean_ext_graded = grade_ext(ext_raw, apply_vignette=True)
    cv2.imwrite(str(cutouts_dir / "clean_turf_extended.png"), clean_ext_graded)

    # --------------------------------------------------------------------------
    # Segment Seam-Free Real-Player 3D Depth Cutout RGBA Planes at Freeze Frame
    # --------------------------------------------------------------------------
    for old_p in cutouts_dir.glob("*.png"):
        if not old_p.name.startswith("clean_turf_"):
            old_p.unlink()

    alpha_smooth = cv2.GaussianBlur(fg_refined, (3, 3), 0.85)
    edge_band = cv2.dilate(fg_refined, np.ones((5, 5), np.uint8)) - cv2.erode(fg_refined, np.ones((5, 5), np.uint8))
    despilled = frz_bgr.copy().astype(np.float32)
    eb = edge_band > 0
    rb_max = np.maximum(despilled[:, :, 2], despilled[:, :, 0])
    despilled[:, :, 1] = np.where(eb, np.minimum(despilled[:, :, 1], rb_max * 1.02), despilled[:, :, 1])
    despilled_u8 = np.clip(despilled, 0, 255).astype(np.uint8)

    remaining_alpha = alpha_smooth.copy()
    cutout_layers_meta: List[Dict[str, Any]] = []

    for lid, (lx1, ly1, lx2, ly2), fu, fv_override, is_hero in spec["cutout_layer_specs"]:
        sub_a = remaining_alpha[ly1:ly2, lx1:lx2].copy()
        if int((sub_a > 24).sum()) < 25:
            continue
        remaining_alpha[ly1:ly2, lx1:lx2] = 0

        ys_op, _ = np.where(sub_a > 28)
        fv_plane = float(fv_override) if fv_override is not None else float(ly1 + int(ys_op.max()) + 1.5)

        rgba = np.dstack([despilled_u8[ly1:ly2, lx1:lx2], sub_a])
        png_path = cutouts_dir / f"{lid}.png"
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
                "is_hero": bool(is_hero),
            }
        )

    # Capture any remaining non-overlapping player islands (>260px) onto unified connected-component planes
    num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats((remaining_alpha > 42).astype(np.uint8))
    for cc_i in range(1, num_cc):
        area = int(cc_stats[cc_i, cv2.CC_STAT_AREA])
        if area < 260:
            continue
        cx1 = max(0, int(cc_stats[cc_i, cv2.CC_STAT_LEFT]) - 6)
        cy1 = max(0, int(cc_stats[cc_i, cv2.CC_STAT_TOP]) - 6)
        cx2 = min(RES_W, int(cc_stats[cc_i, cv2.CC_STAT_LEFT] + cc_stats[cc_i, cv2.CC_STAT_WIDTH]) + 6)
        cy2 = min(RES_H, int(cc_stats[cc_i, cv2.CC_STAT_TOP] + cc_stats[cc_i, cv2.CC_STAT_HEIGHT]) + 6)
        if cy2 < 95:
            continue
        lid = f"grp_extra_{cc_i:02d}"
        comp_m = cv2.dilate((cc_labels[cy1:cy2, cx1:cx2] == cc_i).astype(np.float32), np.ones((5, 5), np.uint8))
        sub_a = (remaining_alpha[cy1:cy2, cx1:cx2].astype(np.float32) * comp_m).astype(np.uint8)
        rgba = np.dstack([despilled_u8[cy1:cy2, cx1:cx2], sub_a])
        png_path = cutouts_dir / f"{lid}.png"
        cv2.imwrite(str(png_path), rgba)

        fu, fv_p = 0.5 * (cx1 + cx2), float(cy2 - 2.0)
        origin_3d = pixel_to_turf_3d(fu, fv_p, z_plane=0.0)
        c_bl = pixel_to_vertical_billboard_3d(cx1, cy2, (origin_3d[0], origin_3d[1]))
        c_br = pixel_to_vertical_billboard_3d(cx2, cy2, (origin_3d[0], origin_3d[1]))
        c_tr = pixel_to_vertical_billboard_3d(cx2, cy1, (origin_3d[0], origin_3d[1]))
        c_tl = pixel_to_vertical_billboard_3d(cx1, cy1, (origin_3d[0], origin_3d[1]))
        cutout_layers_meta.append(
            {
                "id": lid,
                "png_path": str(png_path),
                "bbox_xyxy": [cx1, cy1, cx2, cy2],
                "foot_uv": [fu, fv_p],
                "origin_3d": list(origin_3d),
                "quad_corners_3d": [list(c_bl), list(c_br), list(c_tr), list(c_tl)],
                "is_hero": False,
            }
        )

    (cutouts_dir / "cutout_layers_meta.json").write_text(
        json.dumps({"layers": cutout_layers_meta}, indent=2), encoding="utf-8"
    )
    print(f"[{cue_key}] Exported {len(cutout_layers_meta)} seam-free 3D cutout planes.")

    # --------------------------------------------------------------------------
    # GPU Pass 2 (Locked): Practical-RIFE CUDA 0.38x Slow-Mo + DIS Matte Warp + Under-Matte AR
    # --------------------------------------------------------------------------
    tot_f = int(spec["total_frames"])
    b1_hold_end = int(spec["b1_hold_end"])
    b1_end = int(spec["b1_end"])
    b2_start = int(spec["b2_start"])
    b2_end = int(spec["b2_end"])
    b3_start = int(spec["b3_start"])
    imp_out = int(spec["impact_out_frame"])

    dis_flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    yy_g, xx_g = np.mgrid[0:RES_H, 0:RES_W].astype(np.float32)

    def _warp_mask_optical(m0: np.ndarray, m1: np.ndarray, f0: int, f1: int, alpha: float) -> np.ndarray:
        key = (f0, f1)
        if key not in flow_cache:
            g0 = cv2.resize(cv2.cvtColor(raw_ungraded[f0], cv2.COLOR_BGR2GRAY), (480, 270))
            g1 = cv2.resize(cv2.cvtColor(raw_ungraded[f1], cv2.COLOR_BGR2GRAY), (480, 270))
            flow_cache[key] = (dis_flow.calc(g0, g1, None), dis_flow.calc(g1, g0, None))
        fl01, fl10 = flow_cache[key]
        fl01_hd = cv2.resize(fl01, (RES_W, RES_H), interpolation=cv2.INTER_LINEAR) * 4.0
        fl10_hd = cv2.resize(fl10, (RES_W, RES_H), interpolation=cv2.INTER_LINEAR) * 4.0
        w0 = cv2.remap(m0, xx_g - alpha * fl10_hd[:, :, 0], yy_g - alpha * fl10_hd[:, :, 1], cv2.INTER_LINEAR)
        w1 = cv2.remap(m1, xx_g - (1.0 - alpha) * fl01_hd[:, :, 0], yy_g - (1.0 - alpha) * fl01_hd[:, :, 1], cv2.INTER_LINEAR)
        blended = (1.0 - alpha) * w0.astype(np.float32) + alpha * w1.astype(np.float32)
        solid = np.clip((blended - 90.0) * (255.0 / 75.0), 0.0, 255.0).astype(np.uint8)
        return cv2.GaussianBlur(solid, (3, 3), 0.75)

    imp_turf_3d = pixel_to_turf_3d(spec["impact_turf_uv"][0], spec["impact_turf_uv"][1], z_plane=0.0)
    b2_ribbon_3d = [pixel_to_turf_3d(u, v, z_plane=0.010) for (u, v) in spec["b2_ribbon_uvs"]]
    b2_target_3d = pixel_to_turf_3d(spec["b2_target_ring_uv"][0], spec["b2_target_ring_uv"][1], z_plane=0.010)

    # Pre-save graded freeze plate so Beat-2 boundary feathering has exact reference
    cv2.imwrite(str(work_dir / "freeze_graded_1080.png"), graded_frames[freeze_fn])

    frames_meta: List[Dict[str, Any]] = []
    vapor_trail_history: List[Tuple[float, float, float]] = []
    jpeg_q = [int(cv2.IMWRITE_JPEG_QUALITY), 98]

    with GPUHeavyLock(f"{cue_key}_rife_slowmo"):
        slowmo_engine = get_slowmo_engine()
        use_cuda_rife = bool(slowmo_engine.rife_adapter.is_available)
        print(f"[{cue_key}] Synthesizing Beat-1 & Beat-3 plates + RIFE 0.38x slow-mo (CUDA RIFE={use_cuda_rife})...")

        min_fn, max_fn = min(fn_keys), max(fn_keys)
        for out_f in range(1, tot_f + 1):
            src_f, beat_idx = compute_cue_src_frame(out_f, spec)
            pk = _interp_player_knots(src_f, spec["primary_knots"])
            sk = _interp_player_knots(src_f, spec["secondary_knots"])

            p_c3 = pixel_to_turf_3d(pk[0], pk[1], z_plane=0.0)
            p_h3 = pixel_to_vertical_billboard_3d(pk[2], pk[3], (p_c3[0], p_c3[1]))
            p_s3 = (
                round(0.32 * p_c3[0] + 0.68 * p_h3[0], 5),
                round(0.32 * p_c3[1] + 0.68 * p_h3[1], 5),
                round(0.32 * p_c3[2] + 0.68 * p_h3[2], 5),
            )

            s_c3 = pixel_to_turf_3d(sk[0], sk[1], z_plane=0.0)
            s_h3 = pixel_to_vertical_billboard_3d(sk[2], sk[3], (s_c3[0], s_c3[1]))
            s_s3 = (
                round(0.32 * s_c3[0] + 0.68 * s_h3[0], 5),
                round(0.32 * s_c3[1] + 0.68 * s_h3[1], 5),
                round(0.32 * s_c3[2] + 0.68 * s_h3[2], 5),
            )

            dyn_uv = (0.5 * (pk[0] + pk[2]), 0.5 * (pk[1] + pk[3]))
            zoom, cu, cv_pt = compute_cue_punchin(out_f, spec, dyn_uv)

            if beat_idx != 2:
                f_lo = max(min_fn, min(max_fn - 1, int(math.floor(src_f))))
                f_hi = max(min_fn, min(max_fn, f_lo + 1))
                alpha = float(src_f - math.floor(src_f))

                if alpha < 1e-3 or f_lo == f_hi:
                    plate_bgr = graded_frames[f_lo].copy()
                    fb_mask = fullbody_masks[f_lo].copy()
                elif alpha > 0.999:
                    plate_bgr = graded_frames[f_hi].copy()
                    fb_mask = fullbody_masks[f_hi].copy()
                else:
                    interp_raw = slowmo_engine.interpolate_frame(
                        raw_ungraded[f_lo], raw_ungraded[f_hi], alpha, use_cuda_rife=use_cuda_rife
                    )
                    plate_bgr = grade_1080(interp_raw, apply_vignette=True)
                    fb_mask = _warp_mask_optical(fullbody_masks[f_lo], fullbody_masks[f_hi], f_lo, f_hi, alpha)

                # Beat-1 Pre-Snap Spotlight Hold (0.7s + 9-frame smooth release)
                if out_f <= b1_hold_end + 9:
                    spot_w = 1.0 if out_f <= b1_hold_end else (1.0 - _smoothstep((out_f - b1_hold_end) / 9.0))
                    d_p = ((xx_g - pk[0]) / 185.0) ** 2 + ((yy_g - 0.5 * (pk[1] + pk[3])) / 185.0) ** 2
                    d_s = ((xx_g - sk[0]) / 170.0) ** 2 + ((yy_g - 0.5 * (sk[1] + sk[3])) / 170.0) ** 2
                    illum = np.clip(np.exp(-0.85 * d_p) + 0.85 * np.exp(-0.92 * d_s), 0.0, 1.0)
                    gain_map = 1.0 - spot_w * (0.28 * (1.0 - illum) - 0.07 * illum)
                    plate_bgr = np.clip(plate_bgr.astype(np.float32) * gain_map[:, :, None], 0.0, 255.0).astype(np.uint8)

                # Beat-3 Dynamic 1.00x -> 1.60x Optical Camera Punch-In
                z_tuple = None
                if beat_idx == 3 and zoom > 1.0005:
                    M = np.array(
                        [[zoom, 0.0, 960.0 - cu * zoom], [0.0, zoom, 540.0 - cv_pt * zoom]],
                        dtype=np.float32,
                    )
                    plate_bgr = cv2.warpAffine(
                        plate_bgr, M, (RES_W, RES_H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE
                    )
                    blur_z = cv2.GaussianBlur(plate_bgr, (0, 0), 0.95)
                    plate_bgr = cv2.addWeighted(plate_bgr, 1.22, blur_z, -0.22, 0)
                    fb_mask = cv2.warpAffine(
                        fb_mask, M, (RES_W, RES_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
                    )
                    fb_mask = np.where(fb_mask > 160, 255, fb_mask).astype(np.uint8)
                    z_tuple = (zoom, cu, cv_pt)

                # Track ground velocity vapor ribbon in Beat 1
                if beat_idx == 1 and out_f >= b1_hold_end and out_f % 2 == 0:
                    vapor_trail_history.append((p_c3[0], p_c3[1], 0.014))
                    if len(vapor_trail_history) > 28:
                        vapor_trail_history = vapor_trail_history[-28:]

                rot_rad = math.radians((out_f / float(tot_f)) * 480.0)
                p_alpha = 0.94 if beat_idx == 1 else (0.90 if out_f <= imp_out + 42 else max(0.0, 0.90 * (1.0 - (out_f - (imp_out + 42)) / 26.0)))
                s_alpha = 0.88 if beat_idx == 1 else (0.82 if out_f <= imp_out + 18 else 0.0)

                cd_frac = None
                sec_col = spec["secondary_rgba"]
                if spec["secondary_countdown_arc"]:
                    prog = max(0.0, min(1.0, (src_f - float(spec["src_after_hold"])) / max(1.0, float(spec["impact_src_frame"]) - float(spec["src_after_hold"]))))
                    cd_frac = max(0.04, 1.0 - 0.95 * prog)
                    if prog > 0.55:
                        sec_col = (0.98, 0.12, 0.18, 1.0)

                ring_list = [
                    {
                        "center_3d": p_c3,
                        "radius_yd": 1.10,
                        "rgba_main": spec["primary_rgba"],
                        "rgba_sec": spec["defender_rgba"],
                        "alpha": p_alpha,
                        "rot_rad": rot_rad,
                    },
                    {
                        "center_3d": s_c3,
                        "radius_yd": 1.05,
                        "rgba_main": sec_col,
                        "rgba_sec": spec["defender_rgba"],
                        "alpha": s_alpha,
                        "rot_rad": -rot_rad,
                        "countdown_frac": cd_frac,
                    },
                ]

                sw_spec = None
                if beat_idx == 3 and imp_out <= out_f <= imp_out + 34:
                    dt_sw = float(out_f - imp_out)
                    u_sw = dt_sw / 34.0
                    exp_w = math.exp(-dt_sw / 7.5) * (1.0 - u_sw)
                    sw_spec = {
                        "center_3d": imp_turf_3d,
                        "r1_yd": 0.85 + 5.75 * (1.0 - (1.0 - u_sw) ** 2.1),
                        "r2_yd": 0.55 + 4.35 * (1.0 - (1.0 - u_sw) ** 1.9),
                        "alpha1": 0.86 * exp_w if out_f < imp_out + 34 else 0.0,
                        "alpha2": 0.70 * math.exp(-max(0.0, dt_sw - 1.5) / 7.0) * (1.0 - u_sw) if out_f < imp_out + 34 else 0.0,
                        "rgba1": spec["primary_rgba"],
                        "rgba2": (1.00, 0.74, 0.12, 1.0),
                    }

                vap_a = 0.66 * _smoothstep((out_f - b1_hold_end) / 14.0) if (beat_idx == 1 and out_f > b1_hold_end) else 0.0
                final_frame = render_perspective_turf_ar_under_matte(
                    plate_bgr=plate_bgr,
                    fullbody_matte_u8=fb_mask,
                    ring_specs=ring_list,
                    vapor_pts_3d=vapor_trail_history if vap_a > 0.01 else None,
                    vapor_rgba=spec["primary_rgba"],
                    vapor_alpha=vap_a,
                    shockwave_spec=sw_spec,
                    zoom_affine=z_tuple,
                )

                # Subtle chromatic dispersion micro-pulse on exact impact frames (imp_out..imp_out+6)
                if beat_idx == 3 and imp_out <= out_f <= imp_out + 6:
                    w_chr = 1.0 - (out_f - imp_out) / 7.0
                    sh_px = max(1, int(round(3.0 * w_chr)))
                    b_c, g_c, r_c = cv2.split(final_frame)
                    r_sh = np.roll(r_c, sh_px, axis=1)
                    b_sh = np.roll(b_c, -sh_px, axis=1)
                    final_frame = cv2.merge([b_sh, g_c, r_sh])

                cv2.imwrite(str(all_frames_dir / f"frame_{out_f:04d}.jpg"), final_frame, jpeg_q)

            frames_meta.append(
                {
                    "blender_frame": out_f,
                    "frame_index": out_f - 1,
                    "beat": beat_idx,
                    "src_frame": round(src_f, 4),
                    "punchin": {"zoom": zoom, "cu": cu, "cv": cv_pt},
                    "primary": {
                        "cleat_uv_base": [round(pk[0], 2), round(pk[1], 2)],
                        "head_uv_base": [round(pk[2], 2), round(pk[3], 2)],
                        "cleat_3d": list(p_c3),
                        "head_3d": list(p_h3),
                        "shoulder_3d": list(p_s3),
                    },
                    "secondary": {
                        "cleat_uv_base": [round(sk[0], 2), round(sk[1], 2)],
                        "head_uv_base": [round(sk[2], 2), round(sk[3], 2)],
                        "cleat_3d": list(s_c3),
                        "head_3d": list(s_h3),
                        "shoulder_3d": list(s_s3),
                    },
                }
            )
        del grade_1080, grade_ext
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    tracks_doc = {
        "cue_key": cue_key,
        "spec_id": spec["pilot_cue_id"],
        "total_frames": tot_f,
        "b2_start": b2_start,
        "b2_end": b2_end,
        "freeze_src_frame": freeze_fn,
        "impact_out_frame": imp_out,
        "impact_turf_3d": list(imp_turf_3d),
        "b2_ribbon_3d": [list(p) for p in b2_ribbon_3d],
        "b2_target_3d": list(b2_target_3d),
        "b2_orbit": [list(o) for o in spec["b2_orbit"]],
        "primary_rgba": list(spec["primary_rgba"]),
        "secondary_rgba": list(spec["secondary_rgba"]),
        "rife_cuda": use_cuda_rife,
        "frames": frames_meta,
    }
    tracks_json = work_dir / "tracks_internal.json"
    tracks_json.write_text(json.dumps(tracks_doc, indent=2), encoding="utf-8")
    print(f"[{cue_key}] Stage 1 Prep & Live Beats done in {time.time() - t_start:.1f}s -> {tracks_json}")
    return tracks_doc


# ==============================================================================
# STAGE 2 (HEADLESS BLENDER 4.2.8 LTS `bpy` + `OPTIX` GPU): BEAT-2 3D FREEZE PARALLAX
# ==============================================================================
def run_inside_blender_beat2(cue_key: str) -> None:
    import bmesh
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    import mathutils

    work_dir = CLIMAX_DIR / f"work_{cue_key}"
    cutouts_dir = work_dir / "cutouts"
    b2_frames_dir = work_dir / "b2_frames"

    tracks_data = json.loads((work_dir / "tracks_internal.json").read_text(encoding="utf-8"))
    cutouts_data = json.loads((cutouts_dir / "cutout_layers_meta.json").read_text(encoding="utf-8"))

    b2_start = int(tracks_data["b2_start"])
    b2_end = int(tracks_data["b2_end"])
    tot_f = int(tracks_data["total_frames"])
    frames_meta = tracks_data["frames"]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.name = f"NFL_V80_Climax_{cue_key}"
    scn.frame_start = b2_start
    scn.frame_end = b2_end
    scn.render.fps = FPS
    scn.render.resolution_x = RES_W
    scn.render.resolution_y = RES_H
    scn.render.resolution_percentage = 100
    scn.render.film_transparent = False
    scn.render.image_settings.file_format = "JPEG"
    scn.render.image_settings.quality = 98

    scn.view_settings.view_transform = "Standard"
    scn.view_settings.look = "None"
    scn.view_settings.exposure = 0.0
    scn.view_settings.gamma = 1.0

    # Cycles OPTIX GPU + 16 adaptive samples + OptiX AI Denoiser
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
    scn.cycles.samples = 16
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
    try:
        bpy.ops.wm.save_userpref()
    except Exception:
        pass
    print(f"[Blender-V8.0 {cue_key}] Backend={selected_backend}, rendering Beat-2 frames {b2_start}..{b2_end}.")

    vl = scn.view_layers[0]
    root_col = scn.collection
    col_diorama = bpy.data.collections.new("V80_Beat2_Parallax")
    root_col.children.link(col_diorama)

    world = bpy.data.worlds.new("V80_World")
    scn.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.015, 0.045, 0.032, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.35

    def link_only(obj: Any) -> None:
        for c_old in list(obj.users_collection):
            c_old.objects.unlink(obj)
        col_diorama.objects.link(obj)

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

    def make_emissive_mat(name: str, rgba: Sequence[float], strength: float = 4.2) -> Tuple[Any, Any]:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        n_tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        n_em = nt.nodes.new("ShaderNodeEmission")
        n_em.inputs["Color"].default_value = tuple(rgba)
        n_em.inputs["Strength"].default_value = strength
        n_mix = nt.nodes.new("ShaderNodeMixShader")
        n_mix.inputs["Fac"].default_value = 1.0
        n_out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(n_tr.outputs["BSDF"], n_mix.inputs[1])
        nt.links.new(n_em.outputs["Emission"], n_mix.inputs[2])
        nt.links.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])
        return mat, n_mix.inputs["Fac"]

    # 1. Camera Rig (~14-deg Bezier 3D Parallax Orbit + f/2.6 Shallow Cinema DoF)
    frz_meta = frames_meta[b2_start - 1]
    p_w = frz_meta["primary"]["cleat_3d"]
    s_w = frz_meta["secondary"]["cleat_3d"]

    cam_target = bpy.data.objects.new("CamLookTarget", None)
    col_diorama.objects.link(cam_target)

    dof_focus = bpy.data.objects.new("CamDoFFocus", None)
    dof_focus.location = (0.65 * p_w[0] + 0.35 * s_w[0], 0.65 * p_w[1] + 0.35 * s_w[1], 1.15)
    col_diorama.objects.link(dof_focus)

    cam_data = bpy.data.cameras.new("BroadcastSkyCamData")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = SENSOR_WIDTH_MM
    cam_data.lens = SIDELINE_LENS_MM
    cam_data.clip_start = 0.2
    cam_data.clip_end = 400.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = dof_focus
    cam_data.dof.aperture_fstop = 18.0

    cam_obj = bpy.data.objects.new("BroadcastSkyCam", cam_data)
    col_diorama.objects.link(cam_obj)
    scn.camera = cam_obj

    trk = cam_obj.constraints.new(type="TRACK_TO")
    trk.target = cam_target
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"

    o1, o2, o3 = tracks_data["b2_orbit"]
    span = b2_end - b2_start
    f_k1 = b2_start + int(round(0.26 * span))
    f_k2 = b2_start + int(round(0.54 * span))
    f_k3 = b2_start + int(round(0.78 * span))

    cam_keys = [
        (b2_start,     SIDELINE_CAM_LOC,       SIDELINE_CAM_TARGET,       SIDELINE_LENS_MM, 18.0),
        (b2_start + 3, SIDELINE_CAM_LOC,       SIDELINE_CAM_TARGET,       SIDELINE_LENS_MM, 16.0),
        (f_k1,         (o1[0], o1[1], o1[2]),  (o1[3], o1[4], o1[5]),     o1[6],            o1[7]),
        (f_k2,         (o2[0], o2[1], o2[2]),  (o2[3], o2[4], o2[5]),     o2[6],            o2[7]),
        (f_k3,         (o3[0], o3[1], o3[2]),  (o3[3], o3[4], o3[5]),     o3[6],            o3[7]),
        (b2_end - 3,   SIDELINE_CAM_LOC,       SIDELINE_CAM_TARGET,       SIDELINE_LENS_MM, 16.0),
        (b2_end,       SIDELINE_CAM_LOC,       SIDELINE_CAM_TARGET,       SIDELINE_LENS_MM, 18.0),
    ]
    for fr, cloc, tloc, lmm, fst in cam_keys:
        cam_obj.location = cloc
        cam_obj.keyframe_insert("location", frame=fr)
        cam_target.location = tloc
        cam_target.keyframe_insert("location", frame=fr)
        cam_data.lens = lmm
        cam_data.keyframe_insert("lens", frame=fr)
        cam_data.dof.aperture_fstop = fst
        cam_data.dof.keyframe_insert("aperture_fstop", frame=fr)

    set_bezier(cam_obj)
    set_bezier(cam_target)
    set_bezier(cam_data)

    # 2. Camera-Mapped Spotless Real Cleaned NRG Turf Plane (`Z = 0.0`)
    bm_turf = bmesh.new()
    grid_nx, grid_ny = 96, 72
    for iy in range(grid_ny + 1):
        wy = -38.0 + (iy / float(grid_ny)) * 76.0
        for ix in range(grid_nx + 1):
            wx = -42.0 + (ix / float(grid_nx)) * 84.0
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

    turf_mesh = bpy.data.meshes.new("Real_NRG_Clean_Turf_Mesh")
    bm_turf.to_mesh(turf_mesh)
    bm_turf.free()
    turf_plane = bpy.data.objects.new("Real_NRG_Clean_Turf_Plane", turf_mesh)
    col_diorama.objects.link(turf_plane)
    set_ar_ray_vis(turf_plane)

    img_clean_turf = bpy.data.images.load(str(cutouts_dir / "clean_turf_extended.png"))
    mat_turf = bpy.data.materials.new("Mat_B2_Real_Cleaned_Turf")
    mat_turf.use_nodes = True
    tnt = mat_turf.node_tree
    tnt.nodes.clear()

    n_uv = tnt.nodes.new("ShaderNodeUVMap")
    n_uv.uv_map = "CameraProjUV"
    n_tex_turf = tnt.nodes.new("ShaderNodeTexImage")
    n_tex_turf.image = img_clean_turf
    n_tex_turf.extension = "MIRROR"
    n_tc_w = tnt.nodes.new("ShaderNodeTexCoord")

    def _spot_pool_out(center_xyz: Sequence[float], rad_yd: float) -> Any:
        v_sub = tnt.nodes.new("ShaderNodeVectorMath")
        v_sub.operation = "DISTANCE"
        v_sub.inputs[1].default_value = (center_xyz[0], center_xyz[1], 0.0)
        tnt.links.new(n_tc_w.outputs["Object"], v_sub.inputs[0])
        m_div = tnt.nodes.new("ShaderNodeMath")
        m_div.operation = "DIVIDE"
        m_div.inputs[1].default_value = rad_yd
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

    sp1 = _spot_pool_out(p_w, 5.2)
    sp2 = _spot_pool_out(s_w, 4.6)
    m_max = tnt.nodes.new("ShaderNodeMath")
    m_max.operation = "MAXIMUM"
    tnt.links.new(sp1, m_max.inputs[0])
    tnt.links.new(sp2, m_max.inputs[1])

    # Peripheral turf dimmed 40% (`1.00 -> 0.60 -> 1.00`) + hero spotlight lift (`0.0 -> 0.36 -> 0.0`)
    val_base = tnt.nodes.new("ShaderNodeValue")
    val_lift = tnt.nodes.new("ShaderNodeValue")
    for fr_d, b_v, l_v in (
        (b2_start,      1.00, 0.00),
        (b2_start + 16, 0.60, 0.36),
        (b2_end - 16,   0.60, 0.36),
        (b2_end,        1.00, 0.00),
    ):
        val_base.outputs[0].default_value = b_v
        val_base.outputs[0].keyframe_insert("default_value", frame=fr_d)
        val_lift.outputs[0].default_value = l_v
        val_lift.outputs[0].keyframe_insert("default_value", frame=fr_d)

    m_mul = tnt.nodes.new("ShaderNodeMath")
    m_mul.operation = "MULTIPLY"
    tnt.links.new(m_max.outputs["Value"], m_mul.inputs[0])
    tnt.links.new(val_lift.outputs[0], m_mul.inputs[1])
    m_add = tnt.nodes.new("ShaderNodeMath")
    m_add.operation = "ADD"
    tnt.links.new(val_base.outputs[0], m_add.inputs[0])
    tnt.links.new(m_mul.outputs["Value"], m_add.inputs[1])

    n_em_t = tnt.nodes.new("ShaderNodeEmission")
    n_out_t = tnt.nodes.new("ShaderNodeOutputMaterial")
    tnt.links.new(n_uv.outputs["UV"], n_tex_turf.inputs["Vector"])
    tnt.links.new(n_tex_turf.outputs["Color"], n_em_t.inputs["Color"])
    tnt.links.new(m_add.outputs["Value"], n_em_t.inputs["Strength"])
    tnt.links.new(n_em_t.outputs["Emission"], n_out_t.inputs["Surface"])
    turf_plane.data.materials.append(mat_turf)

    # 3. Real-Player Upright 3D Depth Cutout Planes
    for layer_info in cutouts_data["layers"]:
        lid = layer_info["id"]
        corners = layer_info["quad_corners_3d"]
        is_hero = bool(layer_info["is_hero"])

        bm_p = bmesh.new()
        v_bl = bm_p.verts.new(tuple(corners[0]))
        v_br = bm_p.verts.new(tuple(corners[1]))
        v_tr = bm_p.verts.new(tuple(corners[2]))
        v_tl = bm_p.verts.new(tuple(corners[3]))
        face = bm_p.faces.new((v_bl, v_br, v_tr, v_tl))
        uv_l = bm_p.loops.layers.uv.new("CutoutUV")
        for lp, uvc in zip(face.loops, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
            lp[uv_l].uv = uvc

        pmesh = bpy.data.meshes.new(f"Mesh_{lid}")
        bm_p.to_mesh(pmesh)
        bm_p.free()
        pobj = bpy.data.objects.new(f"Cutout3D_{lid}", pmesh)
        col_diorama.objects.link(pobj)
        set_ar_ray_vis(pobj)

        p_img = bpy.data.images.load(layer_info["png_path"])
        p_img.alpha_mode = "STRAIGHT"

        pmat = bpy.data.materials.new(f"Mat_{lid}")
        pmat.use_nodes = True
        pnt = pmat.node_tree
        pnt.nodes.clear()
        p_tex = pnt.nodes.new("ShaderNodeTexImage")
        p_tex.image = p_img
        p_tex.extension = "CLIP"
        p_tr = pnt.nodes.new("ShaderNodeBsdfTransparent")
        p_em = pnt.nodes.new("ShaderNodeEmission")
        target_str = 1.07 if is_hero else 0.80
        for fr_s, st_v in (
            (b2_start,      1.00),
            (b2_start + 16, target_str),
            (b2_end - 16,   target_str),
            (b2_end,        1.00),
        ):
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

    # 4. Beat-2 3D Turf Tactical Energy Ribbon, Corridor & Target Rings (`Z = 0.006..0.012` under cleats!)
    def _key_b2_fade(sock: Any, peak: float) -> None:
        for fr_k, vk in (
            (b2_start,      0.0),
            (b2_start + 6,  0.0),
            (b2_start + 22, peak),
            (b2_end - 18,   peak),
            (b2_end - 4,    0.0),
            (b2_end,        0.0),
        ):
            sock.default_value = vk
            sock.keyframe_insert("default_value", frame=fr_k)

    rib_pts = tracks_data["b2_ribbon_3d"]
    prim_col = tuple(tracks_data["primary_rgba"])
    sec_col = tuple(tracks_data["secondary_rgba"])

    # Flat ribbon bevel profile
    rib_prof = bpy.data.curves.new("B2_RibProf", type="CURVE")
    rib_prof.dimensions = "2D"
    rps = rib_prof.splines.new("POLY")
    rps.points.add(1)
    rps.points[0].co = (-0.12, 0.0, 0.0, 1.0)
    rps.points[1].co = (0.12, 0.0, 0.0, 1.0)
    rib_prof_obj = bpy.data.objects.new("B2_RibProfObj", rib_prof)
    col_diorama.objects.link(rib_prof_obj)
    rib_prof_obj.hide_render = True

    corr_prof = bpy.data.curves.new("B2_CorrProf", type="CURVE")
    corr_prof.dimensions = "2D"
    cps = corr_prof.splines.new("POLY")
    cps.points.add(1)
    cps.points[0].co = (-0.58, 0.0, 0.0, 1.0)
    cps.points[1].co = (0.58, 0.0, 0.0, 1.0)
    corr_prof_obj = bpy.data.objects.new("B2_CorrProfObj", corr_prof)
    col_diorama.objects.link(corr_prof_obj)
    corr_prof_obj.hide_render = True

    for cname, prof_o, z_off, str_v, pk_a in (
        ("B2_Corridor", corr_prof_obj, 0.005, 2.0, 0.22),
        ("B2_Ribbon",   rib_prof_obj,  0.010, 4.0, 0.90),
    ):
        c_data = bpy.data.curves.new(cname, type="CURVE")
        c_data.dimensions = "3D"
        c_data.resolution_u = 28
        c_data.bevel_mode = "OBJECT"
        c_data.bevel_object = prof_o
        spl = c_data.splines.new("NURBS")
        spl.points.add(len(rib_pts) - 1)
        for idx_p, pt in enumerate(rib_pts):
            spl.points[idx_p].co = (pt[0], pt[1], z_off, 1.0)
        spl.use_endpoint_u = True
        spl.order_u = min(4, len(rib_pts))
        for fr_b, bv in ((b2_start + 6, 0.0), (b2_start + 46, 0.98), (b2_end, 0.98)):
            c_data.bevel_factor_end = bv
            c_data.keyframe_insert("bevel_factor_end", frame=fr_b)
        set_bezier(c_data)

        mat_c, fac_c = make_emissive_mat(f"Mat_{cname}", prim_col, strength=str_v)
        _key_b2_fade(fac_c, pk_a)
        c_obj = bpy.data.objects.new(f"Obj_{cname}", c_data)
        c_obj.data.materials.append(mat_c)
        link_only(c_obj)
        set_ar_ray_vis(c_obj)

    # Hero & Target Ground Rings (`Z = 0.008` strictly under player boots!)
    tgt_w = tracks_data["b2_target_3d"]
    for r_name, loc_xy, col_r, rad_r in (
        ("B2_HeroRing",   (p_w[0], p_w[1]),     prim_col, 1.12),
        ("B2_TargetRing", (tgt_w[0], tgt_w[1]), sec_col,  1.28),
    ):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=rad_r, minor_radius=0.026, major_segments=72, minor_segments=12, location=(loc_xy[0], loc_xy[1], 0.008)
        )
        tr_obj = bpy.context.active_object
        tr_obj.name = r_name
        tr_obj.scale = (1.0, 1.0, 0.32)
        link_only(tr_obj)
        set_ar_ray_vis(tr_obj)
        mat_r, fac_r = make_emissive_mat(f"Mat_{r_name}", col_r, strength=3.6)
        _key_b2_fade(fac_r, 0.88)
        tr_obj.data.materials.append(mat_r)

    # Volumetric Stadium Spotlight Shaft over Hero
    top_xyz = (p_w[0] + 2.0, p_w[1] - 2.8, 14.2)
    mid_xyz = (0.5 * (p_w[0] + top_xyz[0]), 0.5 * (p_w[1] + top_xyz[1]), 0.5 * 14.2)
    aim = mathutils.Vector((p_w[0] - top_xyz[0], p_w[1] - top_xyz[1], -14.2))
    bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=2.6, radius2=0.85, depth=aim.length, location=mid_xyz)
    cone = bpy.context.active_object
    cone.name = "B2_Hero_SpotShaft"
    for poly in cone.data.polygons:
        poly.use_smooth = True
    cone.rotation_euler = aim.to_track_quat("-Z", "Y").to_euler()
    link_only(cone)
    set_ar_ray_vis(cone)

    mat_sp = bpy.data.materials.new("Mat_B2_SpotShaft")
    mat_sp.use_nodes = True
    snt = mat_sp.node_tree
    snt.nodes.clear()
    lw = snt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.50
    inv = snt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    pwr = snt.nodes.new("ShaderNodeMath")
    pwr.operation = "POWER"
    pwr.inputs[1].default_value = 3.4
    mul_sp = snt.nodes.new("ShaderNodeMath")
    mul_sp.operation = "MULTIPLY"
    _key_b2_fade(mul_sp.inputs[1], 0.045)
    n_tr_sp = snt.nodes.new("ShaderNodeBsdfTransparent")
    n_em_sp = snt.nodes.new("ShaderNodeEmission")
    n_em_sp.inputs["Color"].default_value = prim_col
    n_em_sp.inputs["Strength"].default_value = 1.45
    n_mix_sp = snt.nodes.new("ShaderNodeMixShader")
    n_out_sp = snt.nodes.new("ShaderNodeOutputMaterial")
    snt.links.new(lw.outputs["Facing"], inv.inputs[1])
    snt.links.new(inv.outputs["Value"], pwr.inputs[0])
    snt.links.new(pwr.outputs["Value"], mul_sp.inputs[0])
    snt.links.new(mul_sp.outputs["Value"], n_mix_sp.inputs["Fac"])
    snt.links.new(n_tr_sp.outputs["BSDF"], n_mix_sp.inputs[1])
    snt.links.new(n_em_sp.outputs["Emission"], n_mix_sp.inputs[2])
    snt.links.new(n_mix_sp.outputs["Shader"], n_out_sp.inputs["Surface"])
    cone.data.materials.append(mat_sp)

    # Subtle Fog-Glow Bloom inside Blender Compositor
    scn.use_nodes = True
    cnt = scn.node_tree
    cnt.nodes.clear()
    n_rl = cnt.nodes.new("CompositorNodeRLayers")
    n_gl = cnt.nodes.new("CompositorNodeGlare")
    n_gl.glare_type = "FOG_GLOW"
    n_gl.quality = "MEDIUM"
    n_gl.threshold = 1.15
    n_gl.size = 6
    n_gl.mix = 1.0
    n_add = cnt.nodes.new("CompositorNodeMixRGB")
    n_add.blend_type = "ADD"
    for fr_g, gv in ((b2_start, 0.0), (b2_start + 16, 0.22), (b2_end - 16, 0.22), (b2_end, 0.0)):
        n_add.inputs[0].default_value = gv
        n_add.inputs[0].keyframe_insert("default_value", frame=fr_g)
    n_cmp = cnt.nodes.new("CompositorNodeComposite")
    cnt.links.new(n_rl.outputs["Image"], n_gl.inputs["Image"])
    cnt.links.new(n_rl.outputs["Image"], n_add.inputs[1])
    cnt.links.new(n_gl.outputs["Image"], n_add.inputs[2])
    cnt.links.new(n_add.outputs["Image"], n_cmp.inputs["Image"])

    # 5. Export Exact Beat-2 `world_to_camera_view` Screen Anchors
    def _proj_b2(pt3: Sequence[float]) -> List[float]:
        ndc = world_to_camera_view(scn, cam_obj, mathutils.Vector((pt3[0], pt3[1], pt3[2])))
        return [round(float(ndc.x) * RES_W, 2), round((1.0 - float(ndc.y)) * RES_H, 2)]

    b2_anchors: Dict[str, Any] = {}
    imp_vec = tracks_data["impact_turf_3d"]
    for b_fr in range(b2_start, b2_end + 1):
        scn.frame_set(b_fr)
        vl.update()
        fm = frames_meta[b_fr - 1]
        b2_anchors[str(b_fr)] = {
            "primary_head": _proj_b2(fm["primary"]["head_3d"]),
            "primary_shoulder": _proj_b2(fm["primary"]["shoulder_3d"]),
            "primary_cleat": _proj_b2(fm["primary"]["cleat_3d"]),
            "secondary_head": _proj_b2(fm["secondary"]["head_3d"]),
            "secondary_shoulder": _proj_b2(fm["secondary"]["shoulder_3d"]),
            "secondary_cleat": _proj_b2(fm["secondary"]["cleat_3d"]),
            "impact_point": _proj_b2(imp_vec),
        }
    (work_dir / "b2_blender_anchors.json").write_text(json.dumps(b2_anchors, indent=2), encoding="utf-8")

    blend_path = work_dir / f"{cue_key}_v80_cinema.blend"
    scn.render.filepath = str(b2_frames_dir / "b2_")
    scn.render.use_overwrite = True
    scn.render.use_placeholder = False
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    t0 = time.time()
    bpy.ops.render.render(animation=True)
    dt = time.time() - t0
    n_done = len(list(b2_frames_dir.glob("b2_*.jpg")))
    print(f"[Blender-V8.0 {cue_key}] OPTIX Beat-2 Render complete: {n_done}/{tot_f} ({b2_end - b2_start + 1} B2 frames) in {dt:.2f}s.")


# ==============================================================================
# STAGE 3 (SYSTEM PYTHON): STITCH BEAT-2 OPTIX FRAMES, NVENC ENCODE & ANCHORS
# ==============================================================================
def stitch_encode_and_export_cue_anchors(cue_key: str) -> Dict[str, Any]:
    import cv2
    import numpy as np

    spec = HERO_CLIMAX_SPECS[cue_key]
    work_dir = CLIMAX_DIR / f"work_{cue_key}"
    b2_frames_dir = work_dir / "b2_frames"
    all_frames_dir = work_dir / "final_frames"
    out_mp4 = CLIMAX_DIR / spec["out_mp4_name"]

    tracks_data = json.loads((work_dir / "tracks_internal.json").read_text(encoding="utf-8"))
    b2_anchors = json.loads((work_dir / "b2_blender_anchors.json").read_text(encoding="utf-8"))
    frz_plate = cv2.imread(str(work_dir / "freeze_graded_1080.png"))

    b2_start = int(spec["b2_start"])
    b2_end = int(spec["b2_end"])
    tot_f = int(spec["total_frames"])
    jpeg_q = [int(cv2.IMWRITE_JPEG_QUALITY), 98]

    # Copy & 4-frame feather Beat-2 OPTIX frames into `final_frames/frame_%04d.jpg`
    for b_fr in range(b2_start, b2_end + 1):
        b2_jpg = b2_frames_dir / f"b2_{b_fr:04d}.jpg"
        if not b2_jpg.exists():
            raise FileNotFoundError(f"[{cue_key}] Missing Blender OPTIX frame: {b2_jpg}")
        b2_im = cv2.imread(str(b2_jpg))
        if frz_plate is not None:
            if b_fr < b2_start + 4:
                w = (b_fr - b2_start + 1) / 4.0
                b2_im = cv2.addWeighted(frz_plate, 1.0 - w, b2_im, w, 0)
            elif b_fr > b2_end - 4:
                w = (b2_end - b_fr + 1) / 4.0
                b2_im = cv2.addWeighted(frz_plate, 1.0 - w, b2_im, w, 0)
        cv2.imwrite(str(all_frames_dir / f"frame_{b_fr:04d}.jpg"), b2_im, jpeg_q)

    missing = [f for f in range(1, tot_f + 1) if not (all_frames_dir / f"frame_{f:04d}.jpg").exists()]
    if missing:
        raise RuntimeError(f"[{cue_key}] Missing {len(missing)} final frames (first={missing[0]})!")

    # Encode Base Cinema MP4 (`h264_nvenc -preset p5 -cq 15 -pix_fmt yuv420p` strict TV-range, ZERO grain & ZERO HUD!)
    vf_tv = "scale=in_range=pc:out_range=tv,format=yuv420p"
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(FPS),
        "-i",
        str(all_frames_dir / "frame_%04d.jpg"),
        "-vf",
        vf_tv,
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p5",
        "-cq",
        "15",
        "-g",
        "15",
        "-color_range",
        "tv",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[{cue_key}] NVENC fallback to libx264: {res.stderr[-240:]}")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                str(FPS),
                "-i",
                str(all_frames_dir / "frame_%04d.jpg"),
                "-vf",
                vf_tv,
                "-c:v",
                "libx264",
                "-crf",
                "15",
                "-g",
                "15",
                "-color_range",
                "tv",
                "-pix_fmt",
                "yuv420p",
                str(out_mp4),
            ],
            check=True,
        )

    # Build exact per-frame screen anchors across 0..tot_f-1
    def _proj_live(pt3: Sequence[float], z_val: float, cu: float, cv_pt: float) -> List[float]:
        u, v = world_to_sideline_px(pt3[0], pt3[1], pt3[2])
        if z_val > 1.0005:
            u = 960.0 + (u - cu) * z_val
            v = 540.0 + (v - cv_pt) * z_val
        return [round(float(u), 2), round(float(v), 2)]

    imp_3d = tracks_data["impact_turf_3d"]
    anchor_frames: List[Dict[str, Any]] = []
    for fm in tracks_data["frames"]:
        b_fr = int(fm["blender_frame"])
        f_idx = int(fm["frame_index"])
        beat_i = int(fm["beat"])
        z_val = float(fm["punchin"]["zoom"])
        cu = float(fm["punchin"]["cu"])
        cv_pt = float(fm["punchin"]["cv"])

        if beat_i == 2 and str(b_fr) in b2_anchors:
            ba = b2_anchors[str(b_fr)]
            ph, ps, pc = ba["primary_head"], ba["primary_shoulder"], ba["primary_cleat"]
            sh, ss_pt, sc = ba["secondary_head"], ba["secondary_shoulder"], ba["secondary_cleat"]
            imp_px = ba["impact_point"]
        else:
            ph = _proj_live(fm["primary"]["head_3d"], z_val, cu, cv_pt)
            ps = _proj_live(fm["primary"]["shoulder_3d"], z_val, cu, cv_pt)
            pc = _proj_live(fm["primary"]["cleat_3d"], z_val, cu, cv_pt)
            sh = _proj_live(fm["secondary"]["head_3d"], z_val, cu, cv_pt)
            ss_pt = _proj_live(fm["secondary"]["shoulder_3d"], z_val, cu, cv_pt)
            sc = _proj_live(fm["secondary"]["cleat_3d"], z_val, cu, cv_pt)
            imp_px = _proj_live(imp_3d, z_val, cu, cv_pt)

        # Clamp focal pixel cleanly & compute safe peripheral callout box top-left (docked y=108..204 in Beat 2!)
        fx_px = max(60.0, min(RES_W - 60.0, float(ps[0])))
        fy_px = max(80.0, min(RES_H - 140.0, float(ph[1])))
        if beat_i == 2:
            card_x = round(max(120.0, min(1380.0, fx_px - 200.0)), 1)
            card_y = 114.0
        else:
            card_x = round(max(120.0, min(1380.0, fx_px + 75.0 if fx_px < 1050.0 else fx_px - 465.0)), 1)
            card_y = round(max(106.0, min(740.0, fy_px - 48.0)), 1)

        prim_slug = str(spec["headshot_slug"])
        sec_slug = str(spec["secondary_player"]).lower().replace(" ", "_")
        focal_obj = {
            "player": spec["focus_player"],
            "jersey": spec["jersey"],
            "headshot_slug": prim_slug,
            "anchor_player_key": prim_slug,
            "x": round(fx_px, 2),
            "y": round(fy_px, 2),
            "x_px": round(fx_px, 2),
            "y_px": round(fy_px, 2),
            "x_norm": round(fx_px / float(RES_W), 5),
            "y_norm": round(fy_px / float(RES_H), 5),
            "head": ph,
            "shoulder": ps,
            "cleat": pc,
            "callout_box_top_left": [card_x, card_y],
        }
        sec_obj = {
            "player": spec["secondary_player"],
            "jersey": spec["secondary_jersey"],
            "anchor_player_key": sec_slug,
            "x": round(float(ss_pt[0]), 2),
            "y": round(float(sh[1]), 2),
            "x_px": round(float(ss_pt[0]), 2),
            "y_px": round(float(sh[1]), 2),
            "x_norm": round(float(ss_pt[0]) / float(RES_W), 5),
            "y_norm": round(float(sh[1]) / float(RES_H), 5),
            "head": sh,
            "shoulder": ss_pt,
            "cleat": sc,
        }

        anchor_frames.append(
            {
                "frame_index": f_idx,
                "frame": f_idx,
                "blender_frame": b_fr,
                "time_sec": round(f_idx / float(FPS), 4),
                "beat": beat_i,
                "src_frame": float(fm["src_frame"]),
                "camera_zoom": z_val,
                "x": round(fx_px, 2),
                "y": round(fy_px, 2),
                "x_px": round(fx_px, 2),
                "y_px": round(fy_px, 2),
                "x_norm": round(fx_px / float(RES_W), 5),
                "y_norm": round(fy_px / float(RES_H), 5),
                "callout_box_xy": [card_x, card_y],
                "focal_anchor": focal_obj,
                "secondary_anchor": sec_obj,
                "players": {
                    prim_slug: focal_obj,
                    sec_slug: sec_obj,
                },
                prim_slug: focal_obj,
                "impact_point": imp_px,
                "impact_norm": [round(imp_px[0] / float(RES_W), 5), round(imp_px[1] / float(RES_H), 5)],
            }
        )

    cue_anchor_doc = {
        "cue_id": spec["pilot_cue_id"],
        "short_id": spec["short_id"],
        "act_index": spec["act_index"],
        "title": spec["title"],
        "video_path": str(out_mp4).replace("\\", "/"),
        "width": RES_W,
        "height": RES_H,
        "fps": FPS,
        "total_frames": tot_f,
        "duration_sec": float(spec["duration_sec"]),
        "focus_player": spec["focus_player"],
        "jersey": spec["jersey"],
        "headshot_slug": spec["headshot_slug"],
        "golden_breath": spec["golden_breath"],
        "beats": {
            "beat1_live_ar": {
                "start_frame": 0,
                "end_frame": int(spec["b1_end"]) - 1,
                "pre_snap_hold_end_frame": int(spec["b1_hold_end"]) - 1,
            },
            "beat2_real_freeze_parallax": {
                "start_frame": b2_start - 1,
                "end_frame": b2_end - 1,
                "freeze_src_frame": int(spec["freeze_src_frame"]),
            },
            "beat3_punchin_impact": {
                "start_frame": int(spec["b3_start"]) - 1,
                "end_frame": tot_f - 1,
                "impact_frame": int(spec["impact_out_frame"]) - 1,
                "impact_sec": round((int(spec["impact_out_frame"]) - 1) / float(FPS), 3),
                "max_zoom": float(spec["max_zoom"]),
            },
        },
        "frames": anchor_frames,
    }
    (work_dir / "cue_anchors.json").write_text(json.dumps(cue_anchor_doc, indent=2), encoding="utf-8")
    print(f"[{cue_key}] Encoded {out_mp4.name} ({out_mp4.stat().st_size:,} bytes, {tot_f} frames @ 30fps).")
    return cue_anchor_doc


def invoke_blender_subprocess_for_cue(cue_key: str) -> None:
    blender_exe = resolve_blender_exe()
    script_path = Path(__file__).resolve()
    cmd = [
        str(blender_exe),
        "-b",
        "--factory-startup",
        "-P",
        str(script_path),
        "--",
        "--blender-beat2",
        "--cue",
        cue_key,
    ]
    with GPUHeavyLock(f"{cue_key}_blender_optix"):
        print(f"[{cue_key}] Launching Headless Blender 4.2.8 LTS OPTIX Beat-2 render...")
        res = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
        if res.returncode != 0:
            print(res.stdout[-1200:])
            print(res.stderr[-1200:])
            raise RuntimeError(f"Blender OPTIX failed on {cue_key} with exit code {res.returncode}")
        for ln in res.stdout.splitlines():
            if "[Blender-V8.0" in ln:
                print(" ", ln)


def export_combined_anchors_and_proof_grid(cue_keys: Sequence[str]) -> None:
    import cv2
    import numpy as np

    cues_dict: Dict[str, Any] = {}
    top_aliases: Dict[str, Any] = {}
    for ck in cue_keys:
        p = CLIMAX_DIR / f"work_{ck}" / "cue_anchors.json"
        if not p.exists():
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        cues_dict[doc["cue_id"]] = doc
        cues_dict[doc["short_id"]] = doc
        top_aliases[doc["cue_id"]] = doc
        top_aliases[doc["short_id"]] = doc

    master_anchors = {
        "schema": "nfl_ai_v80_climax_anchors_v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "width": RES_W,
        "height": RES_H,
        "fps": FPS,
        "cues": cues_dict,
        **top_aliases,
    }
    ANCHORS_OUT_JSON.write_text(json.dumps(master_anchors, indent=2), encoding="utf-8")
    print(f"[V8.0-Climax] Exported combined screen anchors -> {ANCHORS_OUT_JSON}")

    # Build 4x3 HD Contact Sheet (`climax_3d_proof_grid.jpg`: 4 plays x [Beat 1 | Beat 2 Blender 3D | Beat 3 Punch-In])
    rows = []
    for ck in ("cue_012", "cue_014", "cue_018", "cue_028"):
        all_f_dir = CLIMAX_DIR / f"work_{ck}" / "final_frames"
        if not all_f_dir.exists():
            continue
        spec = HERO_CLIMAX_SPECS[ck]
        f_b1 = int(round(0.62 * spec["b1_end"]))
        f_b2 = int(round(0.50 * (spec["b2_start"] + spec["b2_end"])))
        f_b3 = int(spec["impact_out_frame"]) + 3

        row_tiles = []
        for f_num, beat_tag in (
            (f_b1, "BEAT 1: LUT/CAS + UNDER-MATTE TURF AR"),
            (f_b2, "BEAT 2: BLENDER 4.2 OPTIX 3D REAL-PLAYER PARALLAX"),
            (f_b3, "BEAT 3: 1.60X PUNCH-IN + RIFE 0.38X + RAZOR RIPPLE"),
        ):
            im = cv2.imread(str(all_f_dir / f"frame_{f_num:04d}.jpg"))
            if im is None:
                im = np.zeros((RES_H, RES_W, 3), dtype=np.uint8)
            tile = cv2.resize(im, (800, 450), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (800, 34), (6, 16, 12), -1)
            hdr = f"{ck.upper()} ({spec['focus_player']} {spec['jersey']}) | F{f_num:04d} | {beat_tag}"
            cv2.putText(tile, hdr, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (95, 248, 208), 1, cv2.LINE_AA)
            row_tiles.append(tile)
        rows.append(np.hstack(row_tiles))

    if rows:
        grid = np.vstack(rows)
        cv2.imwrite(str(PROOF_GRID_OUT_JPG), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        print(f"[V8.0-Climax] Wrote 4x3 HD Proof Grid -> {PROOF_GRID_OUT_JPG} ({grid.shape[1]}x{grid.shape[0]})")


def main() -> None:
    argv = sys.argv[1:]
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1 :]

    parser = argparse.ArgumentParser(description="NFL AI V8.0 Multi-Climax 3D Freeze-Parallax Engine")
    parser.add_argument("--cue", default="all", choices=["all", "cue_012", "cue_014", "cue_018", "cue_028"])
    parser.add_argument("--blender-beat2", action="store_true", help="Internal flag executed inside blender.exe -b -P")
    parser.add_argument("--skip-prep", action="store_true")
    parser.add_argument("--skip-blender", action="store_true")
    args = parser.parse_args(argv)

    if "bpy" in sys.modules or args.blender_beat2:
        if args.cue == "all":
            raise ValueError("--blender-beat2 requires a specific --cue key")
        run_inside_blender_beat2(args.cue)
        return

    target_cues = ["cue_012", "cue_014", "cue_018", "cue_028"] if args.cue == "all" else [args.cue]
    t_all = time.time()
    for ck in target_cues:
        if not args.skip_prep:
            prepare_cue_assets_and_live_beats(ck)
        if not args.skip_blender:
            invoke_blender_subprocess_for_cue(ck)
        stitch_encode_and_export_cue_anchors(ck)

    export_combined_anchors_and_proof_grid(["cue_012", "cue_014", "cue_018", "cue_028"])
    print(f"[V8.0-Climax] ALL TARGET CUES ({target_cues}) COMPLETED IN {time.time() - t_all:.1f}s!")


if __name__ == "__main__":
    main()
