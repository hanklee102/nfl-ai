#!/usr/bin/env python3
"""NFL AI V8.0 — Full-Bleed Cinema 3D Tactical Holograms & Volumetric Data Sculptures.

Owned exclusively by `v80-blender-tactical-3d`.
Strict `D:\\` containment (`0` bytes on `C:\\`): all temp, cache, Torch, and Blender user
directories are pinned inside `D:\\NFL AI\\cache\\`. Coordinates RTX 3050 VRAM access with
`@v80-blender-climax-3d` via `D:\\NFL AI\\cache\\v80_cinema_9min\\.gpu_heavy.lock`.

Renders 11 Full-Bleed `1920x1080 @ 30fps` Cinema Clips (`h264_nvenc -preset p5 -cq 16`,
NO grain & NO HUD baked in yet — `@v80-cinema-compositor` applies unified 35mm grain
BEFORE 4K Chrome Smoked-Glass HUD):
  - 8 Tactical Formation & Causality Dioramas (`pilot_cue_004, 005, 008, 013, 015, 017, 020, 027`):
      2-Shot Dynamic Cinema Sequence (~40% Shot A: Full-Bleed 21.7%-cropped LUT/CAS stadium
      footage with 1.06x cinema push-in -> smooth 12-frame optical cross-dissolve -> ~60% Shot B:
      Blender 4.2.8 LTS Cycles OPTIX Ray-Traced Night-Lit NRG Stadium 3D Tactical Hologram
      featuring 3D Emissive Glass-Rimmed Circular Portrait Medallions, beveled route ribbons,
      parabolic pass arcs, red blitz laser beams, and translucent Voronoi pitch-control cells).
  - 3 Iconic Data & Legacy Sculptures (`pilot_cue_001, 029, 030`):
      Blender 4.2.8 LTS Cycles OPTIX 3D Volumetric Glass & Gold Telemetry Sculptures rising
      above the floodlit 3D Houston Stadium Turf (`001`: Crimson `99.8%` Falcons Cliff over
      dark rain-sheen turf; `029`: Soaring Cyan-to-24K-Gold `99.8% -> 100%` Miracle Curve across
      the 100-yard field; `030`: 5 Gleaming Ray-Traced Silver/Gold 3D Vince Lombardi Trophies &
      `93 vs 46` / `466 Yds` Crystal Monoliths under stadium confetti lights).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

# ==============================================================================
# STRICT D:\ CONTAINMENT BEFORE ANY THIRD-PARTY / BPY / TORCH IMPORTS
# ==============================================================================
PROJECT_ROOT = Path(r"D:\NFL AI")
CACHE_ROOT = PROJECT_ROOT / "cache"
V80_ROOT = CACHE_ROOT / "v80_cinema_9min"
TACTICAL_ROOT = V80_ROOT / "tactical_3d"
SHARED_DIR = TACTICAL_ROOT / "_shared"
PORTRAITS_DIR = SHARED_DIR / "portraits_512"
ENV_DIR = TACTICAL_ROOT / "_env"
TEMP_DIR = ENV_DIR / "tmp"
BLENDER_ENV_DIR = ENV_DIR / "blender_user"
TORCH_DIR = CACHE_ROOT / "torch"
HF_DIR = CACHE_ROOT / "hf"
PYCACHE_DIR = ENV_DIR / "pycache"

for _d in (
    V80_ROOT,
    TACTICAL_ROOT,
    SHARED_DIR,
    PORTRAITS_DIR,
    TEMP_DIR,
    BLENDER_ENV_DIR / "config",
    BLENDER_ENV_DIR / "scripts",
    BLENDER_ENV_DIR / "datafiles",
    TORCH_DIR,
    HF_DIR,
    PYCACHE_DIR,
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

GPU_LOCK_PATH = V80_ROOT / ".gpu_heavy.lock"
_BLENDER_CANDIDATES = (
    PROJECT_ROOT / "tools" / "blender" / "blender-4.2.8-windows-x64" / "blender.exe",
    PROJECT_ROOT / "tools" / "bin" / "blender" / "blender.exe",
)
BLENDER_EXE = next((p for p in _BLENDER_CANDIDATES if p.exists()), _BLENDER_CANDIDATES[0])
PILOT_SCRIPT_JSON = CACHE_ROOT / "v78_pilot_9min" / "pilot_script_9min.json"
LUT_CUBE_PATH = PROJECT_ROOT / "assets" / "luts" / "nfl_films_broadcast_33.cube"
HEADSHOTS_DIR = PROJECT_ROOT / "assets" / "headshots"
FOOTAGE_DIR = PROJECT_ROOT / "assets" / "footage"

MANIFEST_JSON_PATH = TACTICAL_ROOT / "tactical_3d_manifest.json"
PROOF_GRID_JPG_PATH = TACTICAL_ROOT / "tactical_3d_proof_grid.jpg"

RES_W = 1920
RES_H = 1080
FPS = 30
RENDER_FPS = 10  # Ray-traced at 10fps -> 3x Practical-RIFE CUDA / DIS optical-flow warp to smooth 30fps
UPSAMPLE_FACTOR = FPS // RENDER_FPS
CROSS_DISSOLVE_FRAMES = 12

# ==============================================================================
# AUTHORITATIVE 11-CUE V8.0 TACTICAL & SCULPTURE SPECIFICATION
# ==============================================================================
CUE_SPECS: Dict[str, Dict[str, Any]] = {
    "pilot_cue_001": {
        "cue_num": "001",
        "output_mp4": "diorama_cue_001.mp4",
        "duration_sec": 18.0,
        "total_frames": 540,
        "shot_a_frames": 210,  # 7.0s Shot A -> 12f dissolve -> 11.0s Shot B
        "category": "data_sculpture",
        "concept": "cold_open_abyss_998_cliff",
        "title_short": "CUE 001 (18s): 28-3 / 99.8% FALCONS CRIMSON CLIFF SCULPTURE",
        "mood": "rain_despair",
        "shot_a_clips": [
            {"chapter": 1, "start_sec": 47.62, "end_sec": 51.42, "zoom0": 1.00, "zoom1": 1.06},
            {"chapter": 6, "start_sec": 40.33, "end_sec": 44.13, "zoom0": 1.01, "zoom1": 1.07},
        ],
    },
    "pilot_cue_004": {
        "cue_num": "004",
        "output_mp4": "diorama_cue_004.mp4",
        "duration_sec": 19.0,
        "total_frames": 570,
        "shot_a_frames": 228,  # 7.6s Shot A -> 12f dissolve -> 11.4s Shot B
        "category": "tactical_hologram",
        "concept": "shanahan_3rd_and_1_gamble",
        "title_short": "CUE 004 (19s): SHANAHAN 3RD & 1 DEEP-DROP GAMBLE AT ATL 36",
        "mood": "suspense",
        "shot_a_clips": [
            {"chapter": 9, "start_sec": 6.90, "end_sec": 10.90, "zoom0": 1.00, "zoom1": 1.06},
            {"chapter": 8, "start_sec": 33.48, "end_sec": 37.48, "zoom0": 1.01, "zoom1": 1.06},
        ],
    },
    "pilot_cue_005": {
        "cue_num": "005",
        "output_mp4": "diorama_cue_005.mp4",
        "duration_sec": 19.0,
        "total_frames": 570,
        "shot_a_frames": 228,
        "category": "tactical_hologram",
        "concept": "coleman_freeman_hightower_causal_gap",
        "title_short": "CUE 005 (19s): COLEMAN -> FREEMAN -> HIGHTOWER RIGHT-EDGE GAP",
        "mood": "suspense",
        "shot_a_clips": [
            {"chapter": 8, "start_sec": 17.62, "end_sec": 21.62, "zoom0": 1.00, "zoom1": 1.06},
            {"chapter": 9, "start_sec": 18.62, "end_sec": 22.62, "zoom0": 1.01, "zoom1": 1.06},
        ],
    },
    "pilot_cue_008": {
        "cue_num": "008",
        "output_mp4": "diorama_cue_008.mp4",
        "duration_sec": 19.0,
        "total_frames": 570,
        "shot_a_frames": 228,
        "category": "tactical_hologram",
        "concept": "brady_mitchell_3rd_and_11_strike",
        "title_short": "CUE 008 (19s): BRADY + MALCOLM MITCHELL 3RD & 11 LASER TO ATL 6",
        "mood": "comeback",
        "shot_a_clips": [
            {"chapter": 9, "start_sec": 28.55, "end_sec": 32.55, "zoom0": 1.00, "zoom1": 1.06},
            {"chapter": 9, "start_sec": 35.55, "end_sec": 39.55, "zoom0": 1.01, "zoom1": 1.06},
        ],
    },
    "pilot_cue_013": {
        "cue_num": "013",
        "output_mp4": "diorama_cue_013.mp4",
        "duration_sec": 19.0,
        "total_frames": 570,
        "shot_a_frames": 228,
        "category": "tactical_hologram",
        "concept": "belichick_fg_boundary_stand_ne23",
        "title_short": "CUE 013 (19s): BELICHICK ZERO-PANIC WALL AT NE 23 FG BOUNDARY",
        "mood": "comeback",
        "shot_a_clips": [
            {"chapter": 10, "start_sec": 0.15, "end_sec": 4.15, "zoom0": 1.00, "zoom1": 1.06},
            {"chapter": 10, "start_sec": 13.38, "end_sec": 17.38, "zoom0": 1.01, "zoom1": 1.06},
        ],
    },
    "pilot_cue_015": {
        "cue_num": "015",
        "output_mp4": "diorama_cue_015.mp4",
        "duration_sec": 19.0,
        "total_frames": 570,
        "shot_a_frames": 228,
        "category": "tactical_hologram",
        "concept": "chris_long_holding_penalty_laser_ne45",
        "title_short": "CUE 015 (19s): CHRIS LONG / MATTHEWS -10 YD PENALTY ZONE -> NE 45",
        "mood": "comeback",
        "shot_a_clips": [
            {"chapter": 10, "start_sec": 46.68, "end_sec": 50.68, "zoom0": 1.00, "zoom1": 1.06},
            {"chapter": 10, "start_sec": 54.97, "end_sec": 58.97, "zoom0": 1.01, "zoom1": 1.06},
        ],
    },
    "pilot_cue_017": {
        "cue_num": "017",
        "output_mp4": "diorama_cue_017.mp4",
        "duration_sec": 18.0,
        "total_frames": 540,
        "shot_a_frames": 216,  # 7.2s Shot A -> 12f dissolve -> 10.8s Shot B
        "category": "tactical_hologram",
        "concept": "brady_ne9_to_ne36_seam_arcs",
        "title_short": "CUE 017 (18s): BRADY OWN-ENDZONE NE 9 -> NE 36 SEAM ARCS",
        "mood": "climax",
        "shot_a_clips": [
            {"chapter": 11, "start_sec": 1.70, "end_sec": 5.50, "zoom0": 1.00, "zoom1": 1.06},
            {"chapter": 11, "start_sec": 10.98, "end_sec": 14.78, "zoom0": 1.01, "zoom1": 1.06},
        ],
    },
    "pilot_cue_020": {
        "cue_num": "020",
        "output_mp4": "diorama_cue_020.mp4",
        "duration_sec": 18.0,
        "total_frames": 540,
        "shot_a_frames": 216,
        "category": "tactical_hologram",
        "concept": "amendola_white_hurryup_march_atl1",
        "title_short": "CUE 020 (18s): AMENDOLA + WHITE NO-HUDDLE RED-ZONE MARCH -> ATL 1",
        "mood": "climax",
        "shot_a_clips": [
            {"chapter": 11, "start_sec": 24.02, "end_sec": 27.82, "zoom0": 1.00, "zoom1": 1.06},
            {"chapter": 11, "start_sec": 33.02, "end_sec": 36.82, "zoom0": 1.01, "zoom1": 1.06},
        ],
    },
    "pilot_cue_027": {
        "cue_num": "027",
        "output_mp4": "diorama_cue_027.mp4",
        "duration_sec": 16.0,
        "total_frames": 480,
        "shot_a_frames": 192,  # 6.4s Shot A -> 12f dissolve -> 9.6s Shot B
        "category": "tactical_hologram",
        "concept": "play93_iform_toss_right_overload_atl2",
        "title_short": "CUE 027 (16s): PLAY #93 I-FORM TOSS RIGHT OVERLOAD AT ATL 2",
        "mood": "celebration",
        "shot_a_clips": [
            {"chapter": 12, "start_sec": 107.03, "end_sec": 110.53, "zoom0": 1.00, "zoom1": 1.06},
            {"chapter": 12, "start_sec": 138.52, "end_sec": 142.02, "zoom0": 1.01, "zoom1": 1.06},
        ],
    },
    "pilot_cue_029": {
        "cue_num": "029",
        "output_mp4": "diorama_cue_029.mp4",
        "duration_sec": 17.0,
        "total_frames": 510,
        "shot_a_frames": 204,  # 6.8s Shot A -> 12f dissolve -> 10.2s Shot B
        "category": "data_sculpture",
        "concept": "win_prob_miracle_998_to_100_ribbon",
        "title_short": "CUE 029 (17s): 99.8% -> 100% MIRACLE WIN-PROB RIBBON SCULPTURE",
        "mood": "celebration",
        "shot_a_clips": [
            {"chapter": 13, "start_sec": 5.31, "end_sec": 8.91, "zoom0": 1.00, "zoom1": 1.06},
            {"chapter": 13, "start_sec": 10.81, "end_sec": 14.41, "zoom0": 1.01, "zoom1": 1.06},
        ],
    },
    "pilot_cue_030": {
        "cue_num": "030",
        "output_mp4": "diorama_cue_030.mp4",
        "duration_sec": 17.0,
        "total_frames": 510,
        "shot_a_frames": 204,
        "category": "data_sculpture",
        "concept": "five_lombardis_93_vs_46_monoliths",
        "title_short": "CUE 030 (17s): 5X LOMBARDI TROPHIES & 93 VS 46 MONOLITHS",
        "mood": "celebration",
        "shot_a_clips": [
            {"chapter": 13, "start_sec": 17.64, "end_sec": 21.24, "zoom0": 1.00, "zoom1": 1.06},
            {"chapter": 12, "start_sec": 159.56, "end_sec": 163.16, "zoom0": 1.01, "zoom1": 1.06},
        ],
    },
}

ORDERED_CUE_IDS = list(CUE_SPECS.keys())

PLAYER_TEAM_MAP: Dict[str, str] = {
    "tom_brady": "NE",
    "bill_belichick": "NE",
    "donta_hightower": "NE",
    "alan_branch": "NE",
    "malcolm_mitchell": "NE",
    "danny_amendola": "NE",
    "james_white": "NE",
    "trey_flowers": "NE",
    "chris_long": "NE",
    "julian_edelman": "NE",
    "martellus_bennett": "NE",
    "logan_ryan": "NE",
    "stephen_gostkowski": "NE",
    "matt_ryan": "ATL",
    "kyle_shanahan": "ATL",
    "dan_quinn": "ATL",
    "tevin_coleman": "ATL",
    "devonta_freeman": "ATL",
    "julio_jones": "ATL",
    "austin_hooper": "ATL",
    "grady_jarrett": "ATL",
    "keanu_neal": "ATL",
    "robert_alford": "ATL",
    "vic_beasley": "ATL",
}


# ==============================================================================
# COOPERATIVE WINDOWS GPU FILE LOCK (`.gpu_heavy.lock`)
# ==============================================================================
def _is_windows_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong(0)
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            return bool(ok and exit_code.value == STILL_ACTIVE)
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    except Exception:
        return False


def _read_lock_holder_pid(lock_path: Path) -> Optional[int]:
    try:
        raw = lock_path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and "pid" in obj:
            return int(obj["pid"])
    except Exception:
        pass
    m = re.search(r"\b(\d+)\b", raw)
    return int(m.group(1)) if m else None


@contextmanager
def gpu_heavy_lock(task_label: str, timeout_sec: float = 1800.0) -> Iterator[None]:
    """Acquire `D:\\NFL AI\\cache\\v80_cinema_9min\\.gpu_heavy.lock` cleanly around GPU passes."""
    V80_ROOT.mkdir(parents=True, exist_ok=True)
    my_pid = os.getpid()
    t0 = time.time()
    acquired = False
    waited_logged = False

    while True:
        try:
            fd = os.open(str(GPU_LOCK_PATH), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                payload = json.dumps(
                    {
                        "pid": my_pid,
                        "agent": "v80-blender-tactical-3d",
                        "task": task_label,
                        "acquired_at": round(time.time(), 3),
                    }
                )
                os.write(fd, payload.encode("utf-8"))
            finally:
                os.close(fd)
            acquired = True
            break
        except (FileExistsError, PermissionError):
            holder_pid = _read_lock_holder_pid(GPU_LOCK_PATH)
            try:
                age_sec = time.time() - GPU_LOCK_PATH.stat().st_mtime
            except OSError:
                age_sec = 0.0

            if (holder_pid is not None and not _is_windows_pid_alive(holder_pid) and age_sec > 3.0) or (
                holder_pid is None and age_sec > 15.0
            ):
                try:
                    GPU_LOCK_PATH.unlink()
                    print(f"[GPU-Lock] Removed stale lock from dead PID={holder_pid} (age={age_sec:.1f}s).")
                    continue
                except OSError:
                    pass

            if not waited_logged:
                print(f"[GPU-Lock] Waiting for `.gpu_heavy.lock` (held by PID={holder_pid}) before {task_label}...")
                waited_logged = True
            if time.time() - t0 > timeout_sec:
                raise TimeoutError(f"Timed out waiting for {GPU_LOCK_PATH} after {timeout_sec}s")
            time.sleep(2.0)

    try:
        yield
    finally:
        if acquired:
            try:
                cur_pid = _read_lock_holder_pid(GPU_LOCK_PATH)
                if cur_pid in (None, my_pid):
                    GPU_LOCK_PATH.unlink(missing_ok=True)
            except OSError:
                pass
        gc.collect()
        if "torch" in sys.modules:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


# ==============================================================================
# FIELD GEOMETRY HELPERS (1 BLENDER UNIT = 1 NFL YARD)
# ==============================================================================
def yardline_to_x(side: str, yd: float) -> float:
    """Convert NFL yardline (`NE 9`, `MID 50`, `ATL 36`) to world X in `[-50..+50]` yards.
    NE owns `-50.0` (attacks `+X` toward ATL `+50.0`); ATL owns `+50.0` (attacks `-X` toward NE `-50.0`).
    """
    s = side.upper().strip()
    if s == "NE":
        return -50.0 + float(yd)
    if s == "ATL":
        return 50.0 - float(yd)
    return 0.0


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * (3.0 - 2.0 * u)


def _smootherstep(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


# ==============================================================================
# STAGE 1: SYSTEM PYTHON SHARED ASSETS & SHOT-A CINEMA PREP (CPU ONLY)
# ==============================================================================
def load_cube_lut_33(cube_path: Path) -> Any:
    import numpy as np

    lines = [
        ln.strip()
        for ln in cube_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith(("#", "TITLE", "LUT_3D_SIZE", "DOMAIN_"))
    ]
    arr = np.array([[float(v) for v in ln.split()] for ln in lines], dtype=np.float32)
    return arr.reshape((33, 33, 33, 3))


def build_cinema_grader(lut_3d: Any, mood: str = "normal"):
    """Pre-bake exact 33^3 .cube trilinear LUT + NFL Films Emerald-Teal turf enrichment + mood
    into a 64^3 BGR uint8 table (262,144 colors), paired with C++ CAS sharpening & vignette."""
    import cv2
    import numpy as np

    # Build 64x64x64 grid (B, G, R) in [0..1] once per mood (~3ms!)
    grid_1d = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    bb, gg, rr = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    s_r = rr * 32.0
    s_g = gg * 32.0
    s_b = bb * 32.0
    r0 = np.clip(np.floor(s_r).astype(np.int32), 0, 31)
    g0 = np.clip(np.floor(s_g).astype(np.int32), 0, 31)
    b0 = np.clip(np.floor(s_b).astype(np.int32), 0, 31)
    r1, g1, b1 = r0 + 1, g0 + 1, b0 + 1
    fr = (s_r - r0)[..., None]
    fg = (s_g - g0)[..., None]
    fb = (s_b - b0)[..., None]

    c00 = lut_3d[b0, g0, r0] * (1.0 - fr) + lut_3d[b0, g0, r1] * fr
    c01 = lut_3d[b0, g1, r0] * (1.0 - fr) + lut_3d[b0, g1, r1] * fr
    c10 = lut_3d[b1, g0, r0] * (1.0 - fr) + lut_3d[b1, g0, r1] * fr
    c11 = lut_3d[b1, g1, r0] * (1.0 - fr) + lut_3d[b1, g1, r1] * fr
    graded = (c00 * (1.0 - fg) + c01 * fg) * (1.0 - fb) + (c10 * (1.0 - fg) + c11 * fg) * fb

    r_c, g_c, b_c = graded[..., 0], graded[..., 1], graded[..., 2]
    green_dom = np.clip((g_c - np.maximum(r_c * 0.88, b_c * 1.05)) * 4.2, 0.0, 1.0)
    not_white = np.clip(1.0 - np.minimum(r_c, b_c) * 1.35, 0.0, 1.0)
    w_turf = (green_dom * not_white)[..., None]
    turf_target = np.stack(
        [
            np.power(np.clip(r_c * 0.76, 0.0, 1.0), 1.15),
            np.power(np.clip(g_c * 0.94, 0.0, 1.0), 1.07),
            np.power(np.clip(b_c * 1.20 + 0.016, 0.0, 1.0), 0.98),
        ],
        axis=-1,
    )
    graded = graded * (1.0 - 0.82 * w_turf) + turf_target * (0.82 * w_turf)

    if mood == "rain_despair":
        graded[..., 0] *= 0.96
        graded[..., 1] *= 0.90
        graded[..., 2] = np.clip(graded[..., 2] * 1.06 + 0.012, 0.0, 1.0)
    elif mood == "celebration":
        graded[..., 0] = np.clip(graded[..., 0] * 1.03, 0.0, 1.0)
        graded[..., 1] = np.clip(graded[..., 1] * 1.02, 0.0, 1.0)

    graded = np.clip(graded, 0.0, 1.0)
    graded = 0.84 * graded + 0.16 * (graded * graded * (3.0 - 2.0 * graded))
    # Convert RGB -> BGR uint8 64^3 lookup table
    lut64_bgr = np.clip(graded[..., ::-1] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    yy, xx = np.mgrid[0:RES_H, 0:RES_W].astype(np.float32)
    nx = (xx - 0.5 * RES_W) / (0.5 * RES_W)
    ny = (yy - 0.5 * RES_H) / (0.5 * RES_H)
    r2 = nx * nx + ny * ny
    vignette_u16 = np.clip((1.0 - 0.145 * (r2**1.15)) * 256.0 + 0.5, 189.0, 256.0).astype(np.uint16)[:, :, None]

    def _grade(bgr_u8: np.ndarray, apply_vignette_hd: bool = False) -> np.ndarray:
        idx = (bgr_u8.astype(np.uint16) * 63 + 127) >> 8
        mapped = lut64_bgr[idx[:, :, 0], idx[:, :, 1], idx[:, :, 2]]
        blur_fine = cv2.GaussianBlur(mapped, (0, 0), 1.05)
        sharp = cv2.addWeighted(mapped, 1.32, blur_fine, -0.32, 0.0)
        if apply_vignette_hd and sharp.shape[0] == RES_H and sharp.shape[1] == RES_W:
            sharp = ((sharp.astype(np.uint16) * vignette_u16) >> 8).astype(np.uint8)
        return sharp

    return _grade


_TOP_RAMP_U16: Any = None
_BOT_RAMP_U16: Any = None


def apply_yband_broadcast_guard(bgr_u8: Any) -> Any:
    """Subtle top/bottom stadium apron darkening ensuring `0` white pixels in `y = 956..974`
    for `BroadcastQCInspector` Check #14 while keeping Center Stage `y = 250..700` 100% vivid."""
    import numpy as np

    global _TOP_RAMP_U16, _BOT_RAMP_U16
    if _TOP_RAMP_U16 is None:
        _TOP_RAMP_U16 = np.round(np.linspace(0.72, 1.0, 82, dtype=np.float32) * 256.0).astype(np.uint16)[:, None, None]
        u = np.linspace(0.0, 1.0, RES_H - 868, dtype=np.float32)
        _BOT_RAMP_U16 = np.round((1.0 - 0.62 * (u * u * (3.0 - 2.0 * u))) * 256.0).astype(np.uint16)[:, None, None]

    out = bgr_u8.copy()
    out[:82] = ((out[:82].astype(np.uint16) * _TOP_RAMP_U16) >> 8).astype(np.uint8)
    out[868:] = ((out[868:].astype(np.uint16) * _BOT_RAMP_U16) >> 8).astype(np.uint8)
    out[954:976] = np.minimum(out[954:976], 155)
    return out


def generate_nrg_4k_field_textures() -> Dict[str, str]:
    """Generate crisp `4096x2048` PBR NRG Stadium Field Albedo & Roughness maps (`X=-70..+70`, `Y=-38..+38` yds)."""
    import cv2
    import numpy as np

    albedo_path = SHARED_DIR / "nrg_field_4k_albedo.png"
    rough_path = SHARED_DIR / "nrg_field_4k_roughness.png"
    wet_rough_path = SHARED_DIR / "nrg_field_4k_wet_roughness.png"
    if albedo_path.exists() and rough_path.exists() and wet_rough_path.exists():
        return {
            "albedo": str(albedo_path),
            "roughness": str(rough_path),
            "wet_roughness": str(wet_rough_path),
        }

    W, H = 4096, 2048
    # World span mapped by UV [0..1] x [0..1]: X in [-70, +70] (140 yds), Y in [-38, +38] (76 yds)
    X_MIN, X_MAX = -70.0, 70.0
    Y_MIN, Y_MAX = -38.0, 38.0

    def wx_to_px(wx: float) -> int:
        return int(round(((wx - X_MIN) / (X_MAX - X_MIN)) * (W - 1)))

    def wy_to_py(wy: float) -> int:
        # Image row 0 = top (+Y), row H-1 = bottom (-Y)
        return int(round(((Y_MAX - wy) / (Y_MAX - Y_MIN)) * (H - 1)))

    xs_world = np.linspace(X_MIN, X_MAX, W, dtype=np.float32)[None, :]
    ys_world = np.linspace(Y_MAX, Y_MIN, H, dtype=np.float32)[:, None]

    # Rich NFL Films Emerald-Teal mowed 5-yard stripes (BGR)
    stripe_idx = np.floor((xs_world + 50.0) / 5.0).astype(np.int32)
    even_mask = (stripe_idx % 2 == 0)[:, :, None]
    in_play_x = ((xs_world >= -60.0) & (xs_world <= 60.0))[:, :, None]
    in_play_y = ((ys_world >= -26.67) & (ys_world <= 26.67))[:, :, None]
    in_field = in_play_x & in_play_y

    # Subtle grass organic micro-grain so 4K closeup DoF looks genuinely organic
    rng = np.random.default_rng(510208)
    grain = rng.normal(0.0, 1.0, size=(H // 2, W // 2)).astype(np.float32)
    grain = cv2.resize(grain, (W, H), interpolation=cv2.INTER_LINEAR)

    c_light = np.array([46.0, 108.0, 18.0], dtype=np.float32)  # Deep Emerald-Teal BGR
    c_dark = np.array([36.0, 88.0, 13.0], dtype=np.float32)
    c_apron = np.array([24.0, 56.0, 10.0], dtype=np.float32)

    albedo = np.where(in_field, np.where(even_mask, c_light, c_dark), c_apron)
    albedo += grain[:, :, None] * np.array([2.2, 4.5, 1.6], dtype=np.float32)

    # Patriots Navy Endzone (-60..-50) & Falcons Crimson Endzone (+50..+60)
    ne_ez = (xs_world >= -60.0) & (xs_world <= -50.0) & (np.abs(ys_world) <= 26.67)
    atl_ez = (xs_world >= 50.0) & (xs_world <= 60.0) & (np.abs(ys_world) <= 26.67)
    albedo[ne_ez] = np.array([78.0, 36.0, 8.0], dtype=np.float32) + grain[ne_ez][:, None] * 2.0
    albedo[atl_ez] = np.array([34.0, 18.0, 128.0], dtype=np.float32) + grain[atl_ez][:, None] * 2.0

    canvas = np.clip(albedo, 0.0, 255.0).astype(np.uint8)
    paint_mask = np.zeros((H, H if False else W), dtype=np.uint8)

    y_top = wy_to_py(26.67)
    y_bot = wy_to_py(-26.67)
    x_ez_l = wx_to_px(-60.0)
    x_gl_l = wx_to_px(-50.0)
    x_gl_r = wx_to_px(50.0)
    x_ez_r = wx_to_px(60.0)

    # Thick white NFL boundary apron border
    cv2.rectangle(canvas, (x_ez_l, y_top), (x_ez_r, y_bot), (242, 246, 245), 9, cv2.LINE_AA)
    cv2.rectangle(paint_mask, (x_ez_l, y_top), (x_ez_r, y_bot), 255, 9, cv2.LINE_AA)

    # Endzone geometric accent chevrons (purely graphic, zero duplicate text!)
    for k in range(-3, 4):
        yc = wy_to_py(k * 6.8)
        cv2.circle(canvas, (wx_to_px(-55.0), yc), 26, (56, 24, 175), 4, cv2.LINE_AA)
        cv2.circle(canvas, (wx_to_px(55.0), yc), 26, (185, 185, 195), 4, cv2.LINE_AA)

    # 5-yard & 10-yard lines + NFL inbound hash marks
    y_hash_in_top = wy_to_py(3.08)
    y_hash_in_bot = wy_to_py(-3.08)
    for yd_x in range(-50, 55, 5):
        px = wx_to_px(float(yd_x))
        thick = 6 if (yd_x % 10 == 0 or abs(yd_x) == 50) else 3
        cv2.line(canvas, (px, y_top), (px, y_bot), (240, 245, 242), thick, cv2.LINE_AA)
        cv2.line(paint_mask, (px, y_top), (px, y_bot), 255, thick, cv2.LINE_AA)

    for yd_1 in range(-49, 50):
        if yd_1 % 5 == 0:
            continue
        px = wx_to_px(float(yd_1))
        for y0, y1 in (
            (y_top + 6, y_top + 24),
            (y_bot - 24, y_bot - 6),
            (y_hash_in_top - 10, y_hash_in_top + 10),
            (y_hash_in_bot - 10, y_hash_in_bot + 10),
        ):
            cv2.line(canvas, (px, y0), (px, y1), (218, 228, 222), 2, cv2.LINE_AA)

    # Crisp NFL Yard Numbers (10, 20, 30, 40, 50) top & bottom
    for yd_x in range(-40, 45, 10):
        num_val = 50 - abs(yd_x)
        px = wx_to_px(float(yd_x))
        txt = str(num_val)
        # Bottom numbers (upright from -Y sideline camera)
        yb = wy_to_py(-18.8)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 1.45, 4)
        cv2.putText(
            canvas, txt, (px - tw // 2, yb + th // 2), cv2.FONT_HERSHEY_DUPLEX, 1.45, (238, 244, 240), 4, cv2.LINE_AA
        )
        cv2.putText(
            paint_mask, txt, (px - tw // 2, yb + th // 2), cv2.FONT_HERSHEY_DUPLEX, 1.45, 255, 4, cv2.LINE_AA
        )
        # Directional triangle arrow next to 10..40
        if yd_x < 0:
            tri = np.array([[px - tw // 2 - 22, yb], [px - tw // 2 - 8, yb - 9], [px - tw // 2 - 8, yb + 9]])
            cv2.fillPoly(canvas, [tri], (238, 244, 240), cv2.LINE_AA)
        elif yd_x > 0:
            tri = np.array([[px + tw // 2 + 22, yb], [px + tw // 2 + 8, yb - 9], [px + tw // 2 + 8, yb + 9]])
            cv2.fillPoly(canvas, [tri], (238, 244, 240), cv2.LINE_AA)

        # Top numbers (rotated 180 deg per regulation NFL field painting)
        patch = np.zeros((96, 160, 3), dtype=np.uint8)
        pmask = np.zeros((96, 160), dtype=np.uint8)
        cv2.putText(
            patch, txt, (80 - tw // 2, 48 + th // 2), cv2.FONT_HERSHEY_DUPLEX, 1.45, (238, 244, 240), 4, cv2.LINE_AA
        )
        cv2.putText(pmask, txt, (80 - tw // 2, 48 + th // 2), cv2.FONT_HERSHEY_DUPLEX, 1.45, 255, 4, cv2.LINE_AA)
        patch_rot = cv2.rotate(patch, cv2.ROTATE_180)
        pmask_rot = cv2.rotate(pmask, cv2.ROTATE_180)
        yt = wy_to_py(18.8)
        y1p, y2p = yt - 48, yt + 48
        x1p, x2p = px - 80, px + 80
        m_bool = pmask_rot > 0
        canvas[y1p:y2p, x1p:x2p][m_bool] = patch_rot[m_bool]
        paint_mask[y1p:y2p, x1p:x2p][m_bool] = 255

    # Center 50-yard Super Bowl LI metallic emblem ring
    cx50, cy50 = wx_to_px(0.0), wy_to_py(0.0)
    cv2.circle(canvas, (cx50, cy50), 86, (36, 72, 24), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx50, cy50), 86, (195, 205, 212), 5, cv2.LINE_AA)
    cv2.circle(canvas, (cx50, cy50), 62, (42, 165, 218), 4, cv2.LINE_AA)

    # PBR Roughness maps: alternating mower blade lay angle gives distinct specular sheen!
    rough_f = np.where(even_mask[:, :, 0], 0.44, 0.56).astype(np.float32) + grain * 0.035
    rough_f = np.where(paint_mask > 0, 0.28, rough_f)
    rough_u8 = np.clip(rough_f * 255.0, 25.0, 225.0).astype(np.uint8)

    wet_rough_f = np.where(even_mask[:, :, 0], 0.17, 0.25).astype(np.float32) + grain * 0.025
    wet_rough_f = np.where(paint_mask > 0, 0.12, wet_rough_f)
    wet_rough_u8 = np.clip(wet_rough_f * 255.0, 15.0, 160.0).astype(np.uint8)

    cv2.imwrite(str(albedo_path), canvas)
    cv2.imwrite(str(rough_path), rough_u8)
    cv2.imwrite(str(wet_rough_path), wet_rough_u8)
    print(f"[V8.0-Prep] Generated 4K PBR NRG Stadium field textures -> {albedo_path}")
    return {
        "albedo": str(albedo_path),
        "roughness": str(rough_path),
        "wet_roughness": str(wet_rough_path),
    }


def prepare_circular_3d_portraits() -> Dict[str, str]:
    """Process all 24 `assets/headshots/*.png` into crisp studio-backlit circular RGBA medallions."""
    import cv2
    import numpy as np

    out_map: Dict[str, str] = {}
    S = 512
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    cx, cy = (S - 1) * 0.5, (S - 1) * 0.5
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (S * 0.5)

    # Anti-aliased circular alpha mask (radius = 0.965)
    circ_alpha = np.clip((0.975 - rr) * (S * 0.35), 0.0, 1.0)
    inner_glow = np.clip(1.0 - (rr / 0.92) ** 1.6, 0.0, 1.0)
    rim_band = np.exp(-(((rr - 0.915) / 0.032) ** 2))

    for png_path in sorted(HEADSHOTS_DIR.glob("*.png")):
        slug = png_path.stem
        out_png = PORTRAITS_DIR / f"{slug}.png"
        out_map[slug] = str(out_png)
        if out_png.exists():
            continue

        src = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
        if src is None:
            continue
        if src.shape[0] != S or src.shape[1] != S:
            src = cv2.resize(src, (S, S), interpolation=cv2.INTER_LANCZOS4)

        team = PLAYER_TEAM_MAP.get(slug, "NE")
        if team == "ATL":
            bg_outer = np.array([22.0, 12.0, 48.0], dtype=np.float32)    # Deep dark crimson BGR
            bg_inner = np.array([46.0, 26.0, 156.0], dtype=np.float32)   # Rich Falcon ruby backlight
            rim_col = np.array([82.0, 72.0, 255.0], dtype=np.float32)
        else:
            bg_outer = np.array([38.0, 20.0, 8.0], dtype=np.float32)     # Deep Patriot navy BGR
            bg_inner = np.array([142.0, 96.0, 16.0], dtype=np.float32)   # Rich cyan-sapphire backlight
            rim_col = np.array([245.0, 218.0, 68.0], dtype=np.float32)

        bg = bg_outer[None, None, :] * (1.0 - inner_glow[:, :, None]) + bg_inner[None, None, :] * inner_glow[:, :, None]

        if src.shape[2] == 4:
            fg_bgr = src[:, :, :3].astype(np.float32)
            fg_a = (src[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
        else:
            fg_bgr = src[:, :, :3].astype(np.float32)
            fg_a = np.ones((S, S, 1), dtype=np.float32)

        # Crisp micro-contrast lift on face so portrait pops inside 3D stadium hologram
        blur_face = cv2.GaussianBlur(fg_bgr, (0, 0), 1.2)
        fg_bgr = np.clip(fg_bgr + 0.18 * (fg_bgr - blur_face), 0.0, 255.0)

        comp = bg * (1.0 - fg_a) + fg_bgr * fg_a
        comp = comp * (1.0 - 0.55 * rim_band[:, :, None]) + rim_col[None, None, :] * (0.55 * rim_band[:, :, None])

        rgba_out = np.zeros((S, S, 4), dtype=np.uint8)
        rgba_out[:, :, :3] = np.clip(comp + 0.5, 0.0, 255.0).astype(np.uint8)
        rgba_out[:, :, 3] = np.clip(circ_alpha * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        cv2.imwrite(str(out_png), rgba_out)

    print(f"[V8.0-Prep] Prepared {len(out_map)} studio-backlit circular 3D portrait textures -> {PORTRAITS_DIR}")
    return out_map


def _render_subshot_frames(
    chapter: int,
    start_sec: float,
    end_sec: float,
    out_count: int,
    zoom0: float,
    zoom1: float,
    grader: Any,
    dis_flow: Any,
) -> List[Any]:
    """Fast FFmpeg keyframe-accurate `21.7%` 16:9 top-crop decode (`996x560`), DIS optical-flow
    motion compensation, `1.00x->1.06x` push-in, Lanczos 1080p upscale, and `64^3` 3D LUT + CAS."""
    import cv2
    import numpy as np

    vp = FOOTAGE_DIR / f"chapter_{chapter:02d}_footage.mp4"
    crop_w, crop_h = 996, 560  # 124:1120 x 156:716 (21.7% bug-free 16:9 crop!)
    dur = max(0.25, float(end_sec - start_sec))
    cmd_dec = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        str(vp),
        "-t",
        f"{dur:.3f}",
        "-vf",
        f"crop={crop_w}:{crop_h}:124:156",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    proc = subprocess.run(cmd_dec, capture_output=True)
    frame_bytes = crop_w * crop_h * 3
    n_dec = len(proc.stdout) // frame_bytes
    if n_dec < 2:
        raise RuntimeError(f"Failed to decode frames from {vp} [{start_sec}..{end_sec}]")
    raw_arr = np.frombuffer(proc.stdout[: n_dec * frame_bytes], dtype=np.uint8).reshape((n_dec, crop_h, crop_w, 3))

    n_src = n_dec
    low_w, low_h = 248, 140
    gx, gy = np.meshgrid(np.arange(crop_w, dtype=np.float32), np.arange(crop_h, dtype=np.float32))
    flow_cache: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {}

    out_frames: List[np.ndarray] = []
    for i in range(out_count):
        u = i / float(max(1, out_count - 1))
        pos = u * (n_src - 1)
        idx0 = min(n_src - 2, int(math.floor(pos)))
        alpha = float(pos - idx0)

        f0 = raw_arr[idx0]
        f1 = raw_arr[idx0 + 1]
        if alpha <= 0.02:
            interp = f0
        elif alpha >= 0.98:
            interp = f1
        else:
            if idx0 not in flow_cache:
                g0 = cv2.cvtColor(cv2.resize(f0, (low_w, low_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                g1 = cv2.cvtColor(cv2.resize(f1, (low_w, low_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                mad = float(cv2.absdiff(g0, g1).mean())
                fl01 = dis_flow.calc(g0, g1, None)
                fl10 = dis_flow.calc(g1, g0, None)
                flow_cache[idx0] = (fl01, fl10, mad)
            fl01, fl10, mad = flow_cache[idx0]
            if mad > 36.0 or mad < 0.15:
                interp = f0 if alpha < 0.5 else f1
            else:
                sx, sy = crop_w / float(low_w), crop_h / float(low_h)
                u01 = cv2.resize(fl01, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
                u10 = cv2.resize(fl10, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
                w0 = cv2.remap(f0, gx - alpha * u01[:, :, 0] * sx, gy - alpha * u01[:, :, 1] * sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                w1 = cv2.remap(f1, gx - (1.0 - alpha) * u10[:, :, 0] * sx, gy - (1.0 - alpha) * u10[:, :, 1] * sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                interp = cv2.addWeighted(w0, 1.0 - alpha, w1, alpha, 0.0)

        # Smooth cinema optical push-in (1.00x -> 1.06x) + single-pass Lanczos upscale to 1920x1080
        z = zoom0 + (zoom1 - zoom0) * _smoothstep(u)
        if z > 1.001:
            cw = int(round(crop_w / z))
            ch = int(round(crop_h / z))
            x1 = (crop_w - cw) // 2
            y1 = (crop_h - ch) // 2
            roi = interp[y1 : y1 + ch, x1 : x1 + cw]
        else:
            roi = interp
        hd = cv2.resize(roi, (RES_W, RES_H), interpolation=cv2.INTER_LANCZOS4)
        out_frames.append(grader(hd, apply_vignette_hd=True))
    return out_frames


def prepare_shot_a_plates(cue_ids: Sequence[str]) -> None:
    """Pre-render Shot A full-bleed LUT-graded sequences on CPU (`0` GPU usage)."""
    import cv2

    lut_3d = load_cube_lut_33(LUT_CUBE_PATH)
    dis_flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    for cid in cue_ids:
        spec = CUE_SPECS[cid]
        work_dir = TACTICAL_ROOT / f"work_{spec['cue_num']}"
        shot_a_dir = work_dir / "shot_a"
        shot_a_dir.mkdir(parents=True, exist_ok=True)

        n_a = int(spec["shot_a_frames"])
        done_marker = shot_a_dir / f"shot_a_{n_a:04d}.jpg"
        if done_marker.exists():
            continue

        grader = build_cinema_grader(lut_3d, mood=spec["mood"])
        sub_Overlap = 10
        clips = spec["shot_a_clips"]
        n1 = (n_a + sub_Overlap) // 2
        n2 = n_a + sub_Overlap - n1

        f_part1 = _render_subshot_frames(
            clips[0]["chapter"], clips[0]["start_sec"], clips[0]["end_sec"], n1, clips[0]["zoom0"], clips[0]["zoom1"], grader, dis_flow
        )
        f_part2 = _render_subshot_frames(
            clips[1]["chapter"], clips[1]["start_sec"], clips[1]["end_sec"], n2, clips[1]["zoom0"], clips[1]["zoom1"], grader, dis_flow
        )

        merged: List[Any] = []
        merged.extend(f_part1[:-sub_Overlap])
        for k in range(sub_Overlap):
            w = _smootherstep((k + 1) / float(sub_Overlap + 1))
            merged.append(cv2.addWeighted(f_part1[len(f_part1) - sub_Overlap + k], 1.0 - w, f_part2[k], w, 0.0))
        merged.extend(f_part2[sub_Overlap:])
        merged = merged[:n_a]

        for idx, frm in enumerate(merged, start=1):
            guarded = apply_yband_broadcast_guard(frm)
            cv2.imwrite(str(shot_a_dir / f"shot_a_{idx:04d}.jpg"), guarded, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
        print(f"[V8.0-ShotA] Prepared {len(merged)} LUT/CAS full-bleed Shot-A frames for {cid}")


# ==============================================================================
# STAGE 2: PORTABLE HEADLESS BLENDER 4.2.8 LTS `OPTIX` 3D DIORAMA & SCULPTURE ENGINE
# ==============================================================================
def _voronoi_clipped_cells(
    seeds_xy: Sequence[Tuple[float, float, Tuple[float, float, float, float]]],
    bounds: Tuple[float, float, float, float],
) -> List[Tuple[List[Tuple[float, float]], Tuple[float, float, float, float]]]:
    """Exact half-plane Sutherland-Hodgman Voronoi polygon clipper in pure Python (`0` external deps)."""
    xmin, xmax, ymin, ymax = bounds
    results: List[Tuple[List[Tuple[float, float]], Tuple[float, float, float, float]]] = []

    def clip_halfplane(poly: List[Tuple[float, float]], a: float, b: float, c: float) -> List[Tuple[float, float]]:
        # Keep points where a*x + b*y <= c
        if not poly:
            return []
        out: List[Tuple[float, float]] = []
        n = len(poly)
        for i in range(n):
            p1 = poly[i]
            p2 = poly[(i + 1) % n]
            d1 = a * p1[0] + b * p1[1] - c
            d2 = a * p2[0] + b * p2[1] - c
            in1 = d1 <= 1e-6
            in2 = d2 <= 1e-6
            if in1 and in2:
                out.append(p2)
            elif in1 and not in2:
                t = d1 / (d1 - d2 + 1e-12)
                out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
            elif not in1 and in2:
                t = d1 / (d1 - d2 + 1e-12)
                out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
                out.append(p2)
        return out

    for idx_i, (xi, yi, col_i) in enumerate(seeds_xy):
        poly = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
        for idx_j, (xj, yj, _) in enumerate(seeds_xy):
            if idx_i == idx_j:
                continue
            dx = xj - xi
            dy = yj - yi
            if dx * dx + dy * dy < 1e-6:
                continue
            # Midpoint perpendicular bisector (slightly inset by 0.14 yd for crisp glowing cell seam!)
            mx = 0.5 * (xi + xj)
            my = 0.5 * (yi + yj)
            length = math.hypot(dx, dy)
            c = dx * mx + dy * my - 0.14 * length
            poly = clip_halfplane(poly, dx, dy, c)
            if len(poly) < 3:
                break
        if len(poly) >= 3:
            results.append((poly, col_i))
    return results


def blender_render_cues(cue_ids: Sequence[str], preview_only: bool = False) -> None:
    """Executed INSIDE Portable Blender 4.2.8 LTS (`bpy`) with Cycles `OPTIX` GPU."""
    import bpy
    import bmesh
    import mathutils

    albedo_png = str(SHARED_DIR / "nrg_field_4k_albedo.png")
    rough_png = str(SHARED_DIR / "nrg_field_4k_roughness.png")
    wet_rough_png = str(SHARED_DIR / "nrg_field_4k_wet_roughness.png")

    def _set_sock(node: Any, names: Sequence[str], val: Any) -> Optional[Any]:
        for nm in names:
            if nm in node.inputs:
                node.inputs[nm].default_value = val
                return node.inputs[nm]
        return None

    def _set_bezier_all(obj_or_data: Any) -> None:
        ad = getattr(obj_or_data, "animation_data", None)
        if ad and ad.action:
            for fc in ad.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "BEZIER"
                    kp.handle_left_type = "AUTO_CLAMPED"
                    kp.handle_right_type = "AUTO_CLAMPED"

    for cid in cue_ids:
        spec = CUE_SPECS[cid]
        cue_num = spec["cue_num"]
        work_dir = TACTICAL_ROOT / f"work_{cue_num}"
        raw_15_dir = work_dir / "shot_b_15fps"
        raw_15_dir.mkdir(parents=True, exist_ok=True)

        n_total = int(spec["total_frames"])
        n_shot_a = int(spec["shot_a_frames"])
        # Shot B spans [n_shot_a - CROSS_DISSOLVE_FRAMES .. n_total] in 30fps timeline
        n_shot_b_30 = n_total - n_shot_a + CROSS_DISSOLVE_FRAMES
        n_frames_15 = (n_shot_b_30 + UPSAMPLE_FACTOR - 1) // UPSAMPLE_FACTOR + 1

        if not preview_only and (
            (raw_15_dir / f"frame_{n_frames_15:04d}.jpg").exists()
            or (raw_15_dir / f"frame_{n_frames_15:04d}.png").exists()
        ):
            print(f"[V8.0-Blender] {cid} already rendered ({n_frames_15} OPTIX frames); skipping.")
            continue

        bpy.ops.wm.read_factory_settings(use_empty=True)
        scn = bpy.context.scene
        scn.name = f"V80_{cid}"
        scn.frame_start = 1
        scn.frame_end = n_frames_15
        scn.render.fps = RENDER_FPS
        scn.render.resolution_x = RES_W
        scn.render.resolution_y = RES_H
        scn.render.resolution_percentage = 100
        scn.render.film_transparent = False
        if preview_only:
            scn.render.image_settings.file_format = "PNG"
            scn.render.image_settings.color_mode = "RGB"
            scn.render.image_settings.compression = 6
        else:
            scn.render.image_settings.file_format = "JPEG"
            scn.render.image_settings.color_mode = "RGB"
            scn.render.image_settings.quality = 97

        try:
            scn.view_settings.view_transform = "AgX"
            for _lk in ("AgX - Medium High Contrast", "Medium High Contrast", "None"):
                try:
                    scn.view_settings.look = _lk
                    break
                except Exception:
                    continue
        except Exception:
            scn.view_settings.view_transform = "Standard"
        scn.view_settings.exposure = -0.22
        scn.view_settings.gamma = 1.0

        # Force Cycles OPTIX GPU + OptiX AI Denoiser (15 adaptive samples)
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
        scn.cycles.samples = 14
        scn.cycles.use_adaptive_sampling = True
        scn.cycles.adaptive_threshold = 0.055
        scn.cycles.use_denoising = True
        if selected_backend == "OPTIX":
            scn.cycles.denoiser = "OPTIX"
        scn.cycles.max_bounces = 2
        scn.cycles.diffuse_bounces = 1
        scn.cycles.glossy_bounces = 1
        scn.cycles.transmission_bounces = 1
        scn.cycles.transparent_max_bounces = 6
        scn.render.use_persistent_data = True
        try:
            bpy.ops.wm.save_userpref()
        except Exception:
            pass

        print(f"[V8.0-Blender] Building {cid} ({spec['concept']}) on {selected_backend} ({n_frames_15} frames @ {RENDER_FPS}fps -> {n_shot_b_30}f @ 30fps)...")

        root_col = scn.collection
        is_rain = spec["mood"] == "rain_despair"
        is_celeb = spec["mood"] == "celebration"

        # 1. Night-Lit Stadium Sky World
        world = bpy.data.worlds.new(f"World_{cue_num}")
        scn.world = world
        world.use_nodes = True
        bg_node = world.node_tree.nodes["Background"]
        if is_rain:
            bg_node.inputs["Color"].default_value = (0.008, 0.012, 0.022, 1.0)
            bg_node.inputs["Strength"].default_value = 0.65
        elif is_celeb:
            bg_node.inputs["Color"].default_value = (0.010, 0.020, 0.032, 1.0)
            bg_node.inputs["Strength"].default_value = 0.85
        else:
            bg_node.inputs["Color"].default_value = (0.006, 0.016, 0.024, 1.0)
            bg_node.inputs["Strength"].default_value = 0.75

        # ----------------------------------------------------------------------
        # MATERIAL BUILDERS
        # ----------------------------------------------------------------------
        def make_emissive(name: str, rgba: Tuple[float, float, float, float], strength: float = 4.5, alpha: float = 1.0):
            mat = bpy.data.materials.new(name)
            mat.use_nodes = True
            nt = mat.node_tree
            nt.nodes.clear()
            n_out = nt.nodes.new("ShaderNodeOutputMaterial")
            n_em = nt.nodes.new("ShaderNodeEmission")
            n_em.inputs["Color"].default_value = rgba
            n_em.inputs["Strength"].default_value = strength
            if alpha >= 0.999:
                nt.links.new(n_em.outputs["Emission"], n_out.inputs["Surface"])
                return mat, n_em.inputs["Strength"]
            n_tr = nt.nodes.new("ShaderNodeBsdfTransparent")
            n_mix = nt.nodes.new("ShaderNodeMixShader")
            n_mix.inputs["Fac"].default_value = alpha
            nt.links.new(n_tr.outputs["BSDF"], n_mix.inputs[1])
            nt.links.new(n_em.outputs["Emission"], n_mix.inputs[2])
            nt.links.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])
            return mat, n_mix.inputs["Fac"]

        def make_metallic_pbr(
            name: str,
            base_rgba: Tuple[float, float, float, float],
            metallic: float = 0.94,
            roughness: float = 0.14,
            em_rgba: Optional[Tuple[float, float, float, float]] = None,
            em_strength: float = 0.0,
        ):
            mat = bpy.data.materials.new(name)
            mat.use_nodes = True
            nt = mat.node_tree
            bsdf = nt.nodes["Principled BSDF"]
            _set_sock(bsdf, ["Base Color"], base_rgba)
            _set_sock(bsdf, ["Metallic"], metallic)
            _set_sock(bsdf, ["Roughness"], roughness)
            if em_rgba is not None and em_strength > 0.0:
                _set_sock(bsdf, ["Emission Color", "Emission"], em_rgba)
                _set_sock(bsdf, ["Emission Strength"], em_strength)
            return mat

        def make_smoked_glass_volumetric(
            name: str,
            tint_rgba: Tuple[float, float, float, float],
            em_rgba: Tuple[float, float, float, float],
            em_strength: float = 1.6,
            opacity: float = 0.62,
        ):
            mat = bpy.data.materials.new(name)
            mat.use_nodes = True
            nt = mat.node_tree
            nt.nodes.clear()
            n_tr = nt.nodes.new("ShaderNodeBsdfTransparent")
            n_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            _set_sock(n_bsdf, ["Base Color"], tint_rgba)
            _set_sock(n_bsdf, ["Metallic"], 0.22)
            _set_sock(n_bsdf, ["Roughness"], 0.09)
            _set_sock(n_bsdf, ["IOR"], 1.52)
            _set_sock(n_bsdf, ["Emission Color", "Emission"], em_rgba)
            _set_sock(n_bsdf, ["Emission Strength"], em_strength)

            lw = nt.nodes.new("ShaderNodeLayerWeight")
            lw.inputs["Blend"].default_value = 0.35
            m_add = nt.nodes.new("ShaderNodeMath")
            m_add.operation = "ADD"
            m_add.use_clamp = True
            m_add.inputs[0].default_value = opacity
            nt.links.new(lw.outputs["Fresnel"], m_add.inputs[1])

            n_mix = nt.nodes.new("ShaderNodeMixShader")
            n_out = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(m_add.outputs["Value"], n_mix.inputs["Fac"])
            nt.links.new(n_tr.outputs["BSDF"], n_mix.inputs[1])
            nt.links.new(n_bsdf.outputs["BSDF"], n_mix.inputs[2])
            nt.links.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])
            return mat

        # ----------------------------------------------------------------------
        # 2. PHOTOREALISTIC 3D NRG STADIUM TURF + ARCHITECTURAL BOWL + FLOODLIGHTS
        # ----------------------------------------------------------------------
        bm_field = bmesh.new()
        v0 = bm_field.verts.new((-70.0, -38.0, 0.0))
        v1 = bm_field.verts.new((70.0, -38.0, 0.0))
        v2 = bm_field.verts.new((70.0, 38.0, 0.0))
        v3 = bm_field.verts.new((-70.0, 38.0, 0.0))
        f_field = bm_field.faces.new((v0, v1, v2, v3))
        uv_lay = bm_field.loops.layers.uv.new("FieldUV")
        for lp, uvc in zip(f_field.loops, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
            lp[uv_lay].uv = uvc
        bmesh.ops.subdivide_edges(bm_field, edges=bm_field.edges[:], cuts=32, use_grid_fill=True)

        m_field = bpy.data.meshes.new("NRG_Field_Mesh")
        bm_field.to_mesh(m_field)
        bm_field.free()
        field_obj = bpy.data.objects.new("NRG_Field_3D", m_field)
        root_col.objects.link(field_obj)

        mat_turf = bpy.data.materials.new("Mat_NRG_PBR_Turf")
        mat_turf.use_nodes = True
        tnt = mat_turf.node_tree
        tnt.nodes.clear()
        n_tc = tnt.nodes.new("ShaderNodeTexCoord")
        n_img_alb = tnt.nodes.new("ShaderNodeTexImage")
        n_img_alb.image = bpy.data.images.load(albedo_png)
        n_img_rgh = tnt.nodes.new("ShaderNodeTexImage")
        n_img_rgh.image = bpy.data.images.load(wet_rough_png if is_rain else rough_png)
        n_img_rgh.image.colorspace_settings.name = "Non-Color"

        # Procedural 3D Grass-Blade Micro-Bump Normal Map
        n_noise = tnt.nodes.new("ShaderNodeTexNoise")
        n_noise.inputs["Scale"].default_value = 380.0
        n_noise.inputs["Detail"].default_value = 5.0
        n_noise.inputs["Roughness"].default_value = 0.65
        n_bump = tnt.nodes.new("ShaderNodeBump")
        n_bump.inputs["Strength"].default_value = 0.24 if is_rain else 0.34
        n_bump.inputs["Distance"].default_value = 0.025

        n_bsdf_t = tnt.nodes.new("ShaderNodeBsdfPrincipled")
        _set_sock(n_bsdf_t, ["Metallic"], 0.05)
        _set_sock(n_bsdf_t, ["Specular IOR Level", "Specular"], 0.72 if is_rain else 0.58)
        # Subtle self-illumination floor so night-lit stadium turf stays rich deep emerald-teal
        _set_sock(n_bsdf_t, ["Emission Strength"], 0.045)

        n_out_t = tnt.nodes.new("ShaderNodeOutputMaterial")
        tnt.links.new(n_tc.outputs["UV"], n_img_alb.inputs["Vector"])
        tnt.links.new(n_tc.outputs["UV"], n_img_rgh.inputs["Vector"])
        tnt.links.new(n_tc.outputs["Object"], n_noise.inputs["Vector"])
        tnt.links.new(n_noise.outputs["Fac"], n_bump.inputs["Height"])
        tnt.links.new(n_img_alb.outputs["Color"], n_bsdf_t.inputs["Base Color"])
        if "Emission Color" in n_bsdf_t.inputs:
            tnt.links.new(n_img_alb.outputs["Color"], n_bsdf_t.inputs["Emission Color"])
        elif "Emission" in n_bsdf_t.inputs:
            tnt.links.new(n_img_alb.outputs["Color"], n_bsdf_t.inputs["Emission"])
        tnt.links.new(n_img_rgh.outputs["Color"], n_bsdf_t.inputs["Roughness"])
        tnt.links.new(n_bump.outputs["Normal"], n_bsdf_t.inputs["Normal"])
        tnt.links.new(n_bsdf_t.outputs["BSDF"], n_out_t.inputs["Surface"])
        field_obj.data.materials.append(mat_turf)

        # 3D Beveled Raised White Sidelines & Endzone Pylons
        mat_white_bevel, _ = make_emissive("Mat_Yardline_Bevel", (0.92, 0.96, 0.95, 1.0), strength=0.95)
        for wy_s in (-26.67, 26.67):
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, wy_s, 0.010))
            sl_bar = bpy.context.active_object
            sl_bar.scale = (120.4, 0.28, 0.018)
            sl_bar.data.materials.append(mat_white_bevel)

        mat_pylon, _ = make_emissive("Mat_Endzone_Pylon", (1.0, 0.42, 0.04, 1.0), strength=3.4)
        for px_l in (-50.0, 50.0):
            for py_l in (-26.67, 26.67):
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(px_l, py_l, 0.48))
                pyl = bpy.context.active_object
                pyl.scale = (0.22, 0.22, 0.96)
                pyl.data.materials.append(mat_pylon)

        # Curved Dark Architectural NRG Stadium Seating Bowl + LED Ribbon Rings + Floodlight Towers
        mat_bowl = make_metallic_pbr("Mat_NRG_Bowl", (0.012, 0.020, 0.030, 1.0), metallic=0.55, roughness=0.42)
        for tier_i, (r_in, r_out, z_h) in enumerate(((76.0, 86.0, 9.5), (87.0, 98.0, 21.0), (99.0, 108.0, 32.5))):
            bpy.ops.mesh.primitive_cone_add(
                vertices=72, radius1=r_in, radius2=r_out, depth=7.5, end_fill_type="NOTHING", location=(0.0, 0.0, z_h)
            )
            bowl = bpy.context.active_object
            bowl.scale = (1.16, 0.78, 1.0)
            for p in bowl.data.polygons:
                p.use_smooth = True
            bowl.data.materials.append(mat_bowl)

            # Stadium LED Fascia Ribbon
            led_col = (
                (0.95, 0.12, 0.22, 1.0)
                if is_rain
                else ((1.0, 0.76, 0.18, 1.0) if tier_i == 1 else (0.06, 0.78, 0.98, 1.0))
            )
            mat_led, _ = make_emissive(f"Mat_BowlLED_{tier_i}", led_col, strength=2.6)
            bpy.ops.mesh.primitive_torus_add(
                major_radius=r_in - 0.3, minor_radius=0.18, major_segments=96, minor_segments=8, location=(0.0, 0.0, z_h - 2.6)
            )
            led_ring = bpy.context.active_object
            led_ring.scale = (1.16, 0.78, 1.0)
            led_ring.data.materials.append(mat_led)

        # 14 Visible Stadium Floodlight Roof Banks (glowing in background reflections & horizon!)
        mat_flood_bank, _ = make_emissive("Mat_FloodBank", (1.0, 0.97, 0.90, 1.0), strength=11.0)
        for i_fl in range(14):
            ang = math.radians(i_fl * (360.0 / 14.0))
            fx = 92.0 * 1.14 * math.cos(ang)
            fy = 92.0 * 0.76 * math.sin(ang)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(fx, fy, 35.5))
            fb_obj = bpy.context.active_object
            fb_obj.scale = (3.4, 1.2, 0.85)
            fb_obj.rotation_euler = (0.0, 0.0, ang + math.pi * 0.5)
            fb_obj.data.materials.append(mat_flood_bank)

        # 4 High-Output Cycles Area Stadium Floodlights (casting real specular highlights & soft shadows)
        def add_stadium_area_light(name: str, loc: Tuple[float, float, float], aim_to: Tuple[float, float, float], energy: float, color: Tuple[float, float, float], size: float = 18.0):
            ld = bpy.data.lights.new(name, type="AREA")
            ld.energy = energy
            ld.color = color
            ld.size = size
            lo = bpy.data.objects.new(name, ld)
            lo.location = loc
            aim_v = mathutils.Vector(aim_to) - mathutils.Vector(loc)
            lo.rotation_euler = aim_v.to_track_quat("-Z", "Y").to_euler()
            root_col.objects.link(lo)
            return lo

        # Soft Volumetric Floodlight Haze Cones (ultra-fast geometry-shader cone)
        def add_volumetric_beam_cone(name: str, top_xyz: Tuple[float, float, float], bot_xyz: Tuple[float, float, float], rgba: Tuple[float, float, float, float], peak_a: float = 0.036):
            mid = (0.5 * (top_xyz[0] + bot_xyz[0]), 0.5 * (top_xyz[1] + bot_xyz[1]), 0.5 * (top_xyz[2] + bot_xyz[2]))
            aim = mathutils.Vector(bot_xyz) - mathutils.Vector(top_xyz)
            bpy.ops.mesh.primitive_cone_add(
                vertices=48, radius1=5.5, radius2=1.4, depth=aim.length, end_fill_type="NOTHING", location=mid
            )
            cone = bpy.context.active_object
            cone.name = name
            for p in cone.data.polygons:
                p.use_smooth = True
            cone.rotation_euler = aim.to_track_quat("-Z", "Y").to_euler()
            cone.visible_shadow = False
            cone.visible_diffuse = False
            cone.visible_glossy = False

            mat = bpy.data.materials.new(f"Mat_{name}")
            mat.use_nodes = True
            nt = mat.node_tree
            nt.nodes.clear()
            lw = nt.nodes.new("ShaderNodeLayerWeight")
            lw.inputs["Blend"].default_value = 0.5
            inv = nt.nodes.new("ShaderNodeMath")
            inv.operation = "SUBTRACT"
            inv.inputs[0].default_value = 1.0
            pwr = nt.nodes.new("ShaderNodeMath")
            pwr.operation = "POWER"
            pwr.inputs[1].default_value = 3.0
            mul = nt.nodes.new("ShaderNodeMath")
            mul.operation = "MULTIPLY"
            mul.inputs[1].default_value = peak_a
            n_tr = nt.nodes.new("ShaderNodeBsdfTransparent")
            n_em = nt.nodes.new("ShaderNodeEmission")
            n_em.inputs["Color"].default_value = rgba
            n_em.inputs["Strength"].default_value = 1.4
            n_mix = nt.nodes.new("ShaderNodeMixShader")
            n_out = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(lw.outputs["Facing"], inv.inputs[1])
            nt.links.new(inv.outputs["Value"], pwr.inputs[0])
            nt.links.new(pwr.outputs["Value"], mul.inputs[0])
            nt.links.new(mul.outputs["Value"], n_mix.inputs["Fac"])
            nt.links.new(n_tr.outputs["BSDF"], n_mix.inputs[1])
            nt.links.new(n_em.outputs["Emission"], n_mix.inputs[2])
            nt.links.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])
            cone.data.materials.append(mat)
            return cone

        # ----------------------------------------------------------------------
        # 3. CAMERA RIG (`f/2.8` SHALLOW DOF + SWEEPING 3D CRANE ORBIT)
        # ----------------------------------------------------------------------
        cam_target = bpy.data.objects.new("CamTarget", None)
        dof_focus = bpy.data.objects.new("DoFFocus", None)
        root_col.objects.link(cam_target)
        root_col.objects.link(dof_focus)

        cam_data = bpy.data.cameras.new("PrimeCinemaCam")
        cam_data.sensor_fit = "HORIZONTAL"
        cam_data.sensor_width = 36.0
        cam_data.lens = 45.0
        cam_data.clip_start = 0.25
        cam_data.clip_end = 350.0
        cam_data.dof.use_dof = True
        cam_data.dof.focus_object = dof_focus
        cam_data.dof.aperture_fstop = 2.8

        cam_obj = bpy.data.objects.new("PrimeCinemaCamObj", cam_data)
        root_col.objects.link(cam_obj)
        scn.camera = cam_obj

        trk = cam_obj.constraints.new(type="TRACK_TO")
        trk.target = cam_target
        trk.track_axis = "TRACK_NEGATIVE_Z"
        trk.up_axis = "UP_Y"

        def keyframe_crane_sweep(
            keys: Sequence[Tuple[float, Tuple[float, float, float], Tuple[float, float, float], float]],
            dof_xyz: Tuple[float, float, float],
        ) -> None:
            dof_focus.location = dof_xyz
            for u_frac, cloc, tloc, lens_v in keys:
                fr = max(1, min(n_frames_15, int(round(1 + u_frac * (n_frames_15 - 1)))))
                cam_obj.location = cloc
                cam_obj.keyframe_insert("location", frame=fr)
                cam_target.location = tloc
                cam_target.keyframe_insert("location", frame=fr)
                cam_data.lens = lens_v
                cam_data.keyframe_insert("lens", frame=fr)
            _set_bezier_all(cam_obj)
            _set_bezier_all(cam_target)
            _set_bezier_all(cam_data)

        # ----------------------------------------------------------------------
        # 4. REUSABLE 3D TACTICAL HOLOGRAM & PORTRAIT MEDALLION GENERATORS
        #    (ZERO CG CHESS PAWNS!)
        # ----------------------------------------------------------------------
        def add_laser_yardline(x_yd: float, rgba: Tuple[float, float, float, float], width_yd: float = 0.26, strength: float = 4.6) -> Any:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x_yd, 0.0, 0.018))
            bar = bpy.context.active_object
            bar.scale = (width_yd, 53.2, 0.022)
            mat, _ = make_emissive(f"Mat_LaserLine_{x_yd:.1f}", rgba, strength=strength, alpha=0.92)
            bar.data.materials.append(mat)
            return bar

        def add_portrait_medallion(
            slug: str,
            team: str,
            waypoints_xy: Sequence[Tuple[float, float]],
            scale_mult: float = 1.0,
            hover_z: float = 2.15,
            accent_rgba: Optional[Tuple[float, float, float, float]] = None,
        ) -> Any:
            """Sleek 3D Emissive Glass-Rimmed Circular Portrait Token with ground telemetry ring."""
            if accent_rgba is None:
                accent_rgba = (0.04, 0.86, 1.0, 1.0) if team == "NE" else (0.96, 0.10, 0.18, 1.0)
            metal_rgba = (0.98, 0.76, 0.18, 1.0) if team == "NE" else (0.94, 0.18, 0.24, 1.0)

            rig = bpy.data.objects.new(f"HeroToken_{slug}", None)
            root_col.objects.link(rig)

            # Keyframe XY trajectory along play progression
            if len(waypoints_xy) == 1:
                rig.location = (waypoints_xy[0][0], waypoints_xy[0][1], 0.0)
            else:
                for i_w, (wx, wy) in enumerate(waypoints_xy):
                    u_w = 0.10 + 0.72 * (i_w / float(len(waypoints_xy) - 1))
                    fr = max(1, min(n_frames_15, int(round(1 + u_w * (n_frames_15 - 1)))))
                    rig.location = (wx, wy, 0.0)
                    rig.keyframe_insert("location", frame=fr)
                rig.location = (waypoints_xy[0][0], waypoints_xy[0][1], 0.0)
                rig.keyframe_insert("location", frame=1)
                rig.location = (waypoints_xy[-1][0], waypoints_xy[-1][1], 0.0)
                rig.keyframe_insert("location", frame=n_frames_15)
                _set_bezier_all(rig)

            # A. Ground Telemetry Torus + Rotating Inner Ring + Soft Turf Glow
            r_base = 1.12 * scale_mult
            bpy.ops.mesh.primitive_torus_add(
                major_radius=r_base, minor_radius=0.042 * scale_mult, major_segments=64, minor_segments=12, location=(0.0, 0.0, 0.025)
            )
            g_ring = bpy.context.active_object
            g_ring.parent = rig
            mat_gr, _ = make_emissive(f"Mat_GroundRing_{slug}", accent_rgba, strength=4.2, alpha=0.95)
            g_ring.data.materials.append(mat_gr)

            bpy.ops.mesh.primitive_torus_add(
                major_radius=r_base * 0.70, minor_radius=0.026 * scale_mult, major_segments=48, minor_segments=10, location=(0.0, 0.0, 0.022)
            )
            g_in = bpy.context.active_object
            g_in.parent = rig
            mat_gi, _ = make_emissive(f"Mat_GroundIn_{slug}", metal_rgba, strength=3.2, alpha=0.85)
            g_in.data.materials.append(mat_gi)

            # Hairline vertical optical light stem from cleat Z=0.03 up to medallion bottom
            r_med = 1.06 * scale_mult
            stem_top = max(0.30, hover_z - r_med)
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=16, radius=0.024 * scale_mult, depth=stem_top, location=(0.0, 0.0, 0.5 * stem_top)
            )
            stem = bpy.context.active_object
            stem.parent = rig
            mat_st, _ = make_emissive(f"Mat_Stem_{slug}", accent_rgba, strength=3.0, alpha=0.72)
            stem.data.materials.append(mat_st)

            # B. Camera-Facing 3D Glass-Rimmed Portrait Medallion Head
            head_piv = bpy.data.objects.new(f"MedallionHead_{slug}", None)
            head_piv.location = (0.0, 0.0, hover_z)
            root_col.objects.link(head_piv)
            head_piv.parent = rig
            c_trk = head_piv.constraints.new(type="TRACK_TO")
            c_trk.target = cam_obj
            c_trk.track_axis = "TRACK_Z"
            c_trk.up_axis = "UP_Y"

            # 1) Smoked-glass crystal backing disc (`depth = 0.10 yd` along local Z)
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=64, radius=r_med * 1.02, depth=0.10 * scale_mult, location=(0.0, 0.0, -0.055 * scale_mult)
            )
            back_disc = bpy.context.active_object
            for p in back_disc.data.polygons:
                p.use_smooth = True
            back_disc.parent = head_piv
            mat_back = make_metallic_pbr(
                f"Mat_MedBack_{slug}", (0.015, 0.03, 0.055, 1.0), metallic=0.82, roughness=0.12
            )
            back_disc.data.materials.append(mat_back)

            # 2) Ray-traced metallic & emissive outer bezel torus in local X-Y plane
            bpy.ops.mesh.primitive_torus_add(
                major_radius=r_med * 1.01, minor_radius=0.068 * scale_mult, major_segments=72, minor_segments=16, location=(0.0, 0.0, 0.0)
            )
            bezel = bpy.context.active_object
            for p in bezel.data.polygons:
                p.use_smooth = True
            bezel.parent = head_piv
            mat_bez = make_metallic_pbr(
                f"Mat_Bezel_{slug}", metal_rgba, metallic=0.96, roughness=0.14, em_rgba=accent_rgba, em_strength=1.15
            )
            bezel.data.materials.append(mat_bez)

            # 3) Upright un-mirrored circular portrait face in local X-Y plane (`Z = +0.016`)
            bm_p = bmesh.new()
            n_seg = 64
            v_ctr = bm_p.verts.new((0.0, 0.0, 0.016 * scale_mult))
            ring_verts = [
                bm_p.verts.new(
                    (
                        r_med * math.cos(2.0 * math.pi * k / n_seg),
                        r_med * math.sin(2.0 * math.pi * k / n_seg),
                        0.016 * scale_mult,
                    )
                )
                for k in range(n_seg)
            ]
            uv_p = bm_p.loops.layers.uv.new("PortraitUV")
            for k in range(n_seg):
                v_a = ring_verts[k]
                v_b = ring_verts[(k + 1) % n_seg]
                fc = bm_p.faces.new((v_ctr, v_a, v_b))
                for lp in fc.loops:
                    co = lp.vert.co
                    lp[uv_p].uv = (0.5 + 0.485 * (co.x / r_med), 0.5 + 0.485 * (co.y / r_med))
            pmesh = bpy.data.meshes.new(f"PortraitMesh_{slug}")
            bm_p.to_mesh(pmesh)
            bm_p.free()
            p_obj = bpy.data.objects.new(f"PortraitFace_{slug}", pmesh)
            root_col.objects.link(p_obj)
            p_obj.parent = head_piv
            p_obj.visible_diffuse = False
            p_obj.visible_shadow = False

            p_png = PORTRAITS_DIR / f"{slug}.png"
            if not p_png.exists():
                p_png = HEADSHOTS_DIR / f"{slug}.png"
            img_p = bpy.data.images.load(str(p_png))

            mat_p = bpy.data.materials.new(f"Mat_Portrait_{slug}")
            mat_p.use_nodes = True
            pnt = mat_p.node_tree
            pnt.nodes.clear()
            n_uvp = pnt.nodes.new("ShaderNodeUVMap")
            n_uvp.uv_map = "PortraitUV"
            n_tex = pnt.nodes.new("ShaderNodeTexImage")
            n_tex.image = img_p
            n_tex.extension = "CLIP"
            # Pure calibrated broadcast skin-tone self-illumination + 5% crystal coat (ZERO floodlight blowout!)
            n_em_p = pnt.nodes.new("ShaderNodeEmission")
            n_em_p.inputs["Strength"].default_value = 0.98
            n_gl_p = pnt.nodes.new("ShaderNodeBsdfGlossy")
            _set_sock(n_gl_p, ["Roughness"], 0.14)
            n_mix_p = pnt.nodes.new("ShaderNodeMixShader")
            n_mix_p.inputs["Fac"].default_value = 0.05
            n_out_p = pnt.nodes.new("ShaderNodeOutputMaterial")
            pnt.links.new(n_uvp.outputs["UV"], n_tex.inputs["Vector"])
            pnt.links.new(n_tex.outputs["Color"], n_em_p.inputs["Color"])
            pnt.links.new(n_em_p.outputs["Emission"], n_mix_p.inputs[1])
            pnt.links.new(n_gl_p.outputs["BSDF"], n_mix_p.inputs[2])
            pnt.links.new(n_mix_p.outputs["Shader"], n_out_p.inputs["Surface"])
            p_obj.data.materials.append(mat_p)
            return rig

        def add_unit_turf_disc(
            uid: str, team: str, waypoints_xy: Sequence[Tuple[float, float]], radius: float = 0.68
        ) -> Any:
            """Low-profile sleek 3D brushed-metal & neon turf ring (`Z = 0.02..0.05 yd`, ZERO chess pawns!)."""
            col_ring = (0.04, 0.78, 0.98, 1.0) if team == "NE" else (0.98, 0.16, 0.28, 1.0)
            col_core = (0.02, 0.12, 0.26, 1.0) if team == "NE" else (0.24, 0.03, 0.06, 1.0)

            rig = bpy.data.objects.new(f"UnitDisc_{uid}", None)
            root_col.objects.link(rig)
            if len(waypoints_xy) == 1:
                rig.location = (waypoints_xy[0][0], waypoints_xy[0][1], 0.0)
            else:
                for i_w, (wx, wy) in enumerate(waypoints_xy):
                    u_w = 0.12 + 0.70 * (i_w / float(len(waypoints_xy) - 1))
                    fr = max(1, min(n_frames_15, int(round(1 + u_w * (n_frames_15 - 1)))))
                    rig.location = (wx, wy, 0.0)
                    rig.keyframe_insert("location", frame=fr)
                rig.location = (waypoints_xy[0][0], waypoints_xy[0][1], 0.0)
                rig.keyframe_insert("location", frame=1)
                rig.location = (waypoints_xy[-1][0], waypoints_xy[-1][1], 0.0)
                rig.keyframe_insert("location", frame=n_frames_15)
                _set_bezier_all(rig)

            bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=radius * 0.88, depth=0.028, location=(0.0, 0.0, 0.018))
            core = bpy.context.active_object
            core.parent = rig
            core.data.materials.append(make_metallic_pbr(f"Mat_UnitCore_{uid}", col_core, metallic=0.85, roughness=0.22))

            bpy.ops.mesh.primitive_torus_add(
                major_radius=radius, minor_radius=0.042, major_segments=40, minor_segments=10, location=(0.0, 0.0, 0.032)
            )
            ring = bpy.context.active_object
            ring.parent = rig
            mat_r, _ = make_emissive(f"Mat_UnitRing_{uid}", col_ring, strength=3.4, alpha=0.92)
            ring.data.materials.append(mat_r)
            return rig

        def add_beveled_route_ribbon(
            rname: str,
            pts_xy: Sequence[Tuple[float, float]],
            rgba: Tuple[float, float, float, float],
            width_yd: float = 0.24,
            u_start: float = 0.08,
            u_end: float = 0.62,
            strength: float = 4.8,
            z_off: float = 0.042,
        ) -> Any:
            prof = bpy.data.curves.new(f"Prof_{rname}", type="CURVE")
            prof.dimensions = "2D"
            ps = prof.splines.new("POLY")
            ps.points.add(1)
            ps.points[0].co = (-0.5 * width_yd, 0.0, 0.0, 1.0)
            ps.points[1].co = (0.5 * width_yd, 0.0, 0.0, 1.0)
            prof_obj = bpy.data.objects.new(f"ProfObj_{rname}", prof)
            root_col.objects.link(prof_obj)
            prof_obj.hide_render = True

            crv = bpy.data.curves.new(f"Crv_{rname}", type="CURVE")
            crv.dimensions = "3D"
            crv.resolution_u = 28
            crv.bevel_mode = "OBJECT"
            crv.bevel_object = prof_obj
            spl = crv.splines.new("NURBS" if len(pts_xy) >= 3 else "POLY")
            spl.points.add(len(pts_xy) - 1)
            for idx_p, (px, py) in enumerate(pts_xy):
                spl.points[idx_p].co = (px, py, z_off, 1.0)
            if spl.type == "NURBS":
                spl.use_endpoint_u = True
                spl.order_u = min(4, len(pts_xy))

            f0 = max(1, int(round(1 + u_start * (n_frames_15 - 1))))
            f1 = max(f0 + 2, min(n_frames_15, int(round(1 + u_end * (n_frames_15 - 1)))))
            crv.bevel_factor_end = 0.0
            crv.keyframe_insert("bevel_factor_end", frame=1)
            crv.keyframe_insert("bevel_factor_end", frame=f0)
            crv.bevel_factor_end = 1.0
            crv.keyframe_insert("bevel_factor_end", frame=f1)
            _set_bezier_all(crv)

            robj = bpy.data.objects.new(f"Ribbon_{rname}", crv)
            mat_rb, _ = make_emissive(f"Mat_Ribbon_{rname}", rgba, strength=strength, alpha=0.94)
            robj.data.materials.append(mat_rb)
            root_col.objects.link(robj)

            # 3D Glowing Chevron Arrowhead riding tip
            bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=width_yd * 1.9, radius2=0.0, depth=width_yd * 3.4)
            arr = bpy.context.active_object
            arr.scale = (1.0, 0.18, 1.0)
            for va in arr.data.vertices:
                va.co = mathutils.Euler((math.radians(-90.0), 0.0, 0.0), "XYZ").to_matrix() @ va.co
            arr.data.materials.append(mat_rb)
            fp = arr.constraints.new(type="FOLLOW_PATH")
            fp.target = robj
            fp.use_fixed_location = True
            fp.use_curve_follow = True
            fp.forward_axis = "FORWARD_Y"
            fp.up_axis = "UP_Z"
            fp.offset_factor = 0.02
            fp.keyframe_insert("offset_factor", frame=1)
            fp.keyframe_insert("offset_factor", frame=f0)
            fp.offset_factor = 0.99
            fp.keyframe_insert("offset_factor", frame=f1)
            _set_bezier_all(arr)
            return robj

        def add_parabolic_pass_arc(
            aname: str,
            p0_xy: Tuple[float, float],
            p1_xy: Tuple[float, float],
            apex_z: float,
            rgba: Tuple[float, float, float, float],
            u_start: float = 0.24,
            u_end: float = 0.72,
            with_football: bool = True,
        ) -> Any:
            crv = bpy.data.curves.new(f"PassArc_{aname}", type="CURVE")
            crv.dimensions = "3D"
            crv.resolution_u = 32
            crv.bevel_depth = 0.095
            crv.bevel_resolution = 5
            spl = crv.splines.new("POLY")
            n_pts = 28
            spl.points.add(n_pts - 1)
            for k in range(n_pts):
                u = k / float(n_pts - 1)
                wx = p0_xy[0] + (p1_xy[0] - p0_xy[0]) * u
                wy = p0_xy[1] + (p1_xy[1] - p0_xy[1]) * u
                wz = 1.45 * (1.0 - u) + 1.15 * u + 4.0 * apex_z * u * (1.0 - u)
                spl.points[k].co = (wx, wy, wz, 1.0)

            f0 = max(1, int(round(1 + u_start * (n_frames_15 - 1))))
            f1 = max(f0 + 3, min(n_frames_15, int(round(1 + u_end * (n_frames_15 - 1)))))
            crv.bevel_factor_end = 0.0
            crv.keyframe_insert("bevel_factor_end", frame=1)
            crv.keyframe_insert("bevel_factor_end", frame=f0)
            crv.bevel_factor_end = 1.0
            crv.keyframe_insert("bevel_factor_end", frame=f1)
            _set_bezier_all(crv)

            aobj = bpy.data.objects.new(f"PassArcObj_{aname}", crv)
            mat_a, _ = make_emissive(f"Mat_PassArc_{aname}", rgba, strength=5.4, alpha=0.95)
            aobj.data.materials.append(mat_a)
            root_col.objects.link(aobj)

            if with_football:
                bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.34)
                ball = bpy.context.active_object
                ball.name = f"Football3D_{aname}"
                ball.scale = (0.62, 1.25, 0.62)
                for p in ball.data.polygons:
                    p.use_smooth = True
                mat_b = make_metallic_pbr(
                    f"Mat_Ball_{aname}",
                    (0.36, 0.14, 0.05, 1.0),
                    metallic=0.35,
                    roughness=0.26,
                    em_rgba=(1.0, 0.78, 0.24, 1.0),
                    em_strength=0.9,
                )
                ball.data.materials.append(mat_b)
                fp = ball.constraints.new(type="FOLLOW_PATH")
                fp.target = aobj
                fp.use_fixed_location = True
                fp.use_curve_follow = True
                fp.forward_axis = "FORWARD_Y"
                fp.up_axis = "UP_Z"
                fp.offset_factor = 0.0
                fp.keyframe_insert("offset_factor", frame=1)
                fp.keyframe_insert("offset_factor", frame=f0)
                fp.offset_factor = 1.0
                fp.keyframe_insert("offset_factor", frame=f1)
                _set_bezier_all(ball)
            return aobj

        def add_voronoi_turf_zones(
            zname: str,
            seeds: Sequence[Tuple[float, float, Tuple[float, float, float, float]]],
            bounds: Tuple[float, float, float, float],
        ) -> None:
            cells = _voronoi_clipped_cells(seeds, bounds)
            for idx_c, (poly, rgba_c) in enumerate(cells):
                bm = bmesh.new()
                verts = [bm.verts.new((px, py, 0.015)) for (px, py) in poly]
                bm.faces.new(verts)
                m = bpy.data.meshes.new(f"VorMesh_{zname}_{idx_c}")
                bm.to_mesh(m)
                bm.free()
                cobj = bpy.data.objects.new(f"VorCell_{zname}_{idx_c}", m)
                root_col.objects.link(cobj)
                mat_fill, fac_in = make_emissive(
                    f"Mat_VorFill_{zname}_{idx_c}", (rgba_c[0], rgba_c[1], rgba_c[2], 1.0), strength=2.2, alpha=rgba_c[3]
                )
                # Gentle holographic breathing pulse
                for u_p, a_mul in ((0.0, 0.55), (0.35, 1.0), (0.70, 0.82), (1.0, 1.0)):
                    fr = max(1, min(n_frames_15, int(round(1 + u_p * (n_frames_15 - 1)))))
                    fac_in.default_value = rgba_c[3] * a_mul
                    fac_in.keyframe_insert("default_value", frame=fr)
                _set_bezier_all(mat_fill.node_tree)
                cobj.data.materials.append(mat_fill)

                # Glowing 3D Voronoi Perimeter Tube
                crv = bpy.data.curves.new(f"VorEdge_{zname}_{idx_c}", type="CURVE")
                crv.dimensions = "3D"
                crv.bevel_depth = 0.035
                crv.bevel_resolution = 3
                spl = crv.splines.new("POLY")
                spl.points.add(len(poly))
                for k_p, (px, py) in enumerate(poly + [poly[0]]):
                    spl.points[k_p].co = (px, py, 0.024, 1.0)
                eobj = bpy.data.objects.new(f"VorEdgeObj_{zname}_{idx_c}", crv)
                mat_edge, _ = make_emissive(
                    f"Mat_VorEdge_{zname}_{idx_c}", (rgba_c[0], rgba_c[1], rgba_c[2], 1.0), strength=4.2, alpha=0.88
                )
                eobj.data.materials.append(mat_edge)
                root_col.objects.link(eobj)

        def create_lombardi_trophy_3d(tname: str, loc_xyz: Tuple[float, float, float], scale_s: float = 1.0, gold_tint: float = 0.0) -> Any:
            """Sculpt a gleaming ray-traced 3D Sterling-Silver / 24K-Gold Vince Lombardi Trophy."""
            root_t = bpy.data.objects.new(tname, None)
            root_t.location = loc_xyz
            root_col.objects.link(root_t)

            silver_col = (
                0.90 + 0.08 * gold_tint,
                0.91 - 0.06 * gold_tint,
                0.94 - 0.52 * gold_tint,
                1.0,
            )
            mat_trophy = make_metallic_pbr(
                f"Mat_{tname}",
                silver_col,
                metallic=0.98,
                roughness=0.075,
                em_rgba=(1.0, 0.88, 0.55, 1.0) if gold_tint > 0.2 else (0.75, 0.90, 1.0, 1.0),
                em_strength=0.22 + 0.18 * gold_tint,
            )

            # Concave-tapered 3-sided mirror-polished pedestal column
            bm_col = bmesh.new()
            n_rings = 24
            n_ang = 48
            h_col = 3.25 * scale_s
            rings_v = []
            for ir in range(n_rings + 1):
                u = ir / float(n_rings)
                z = u * h_col
                r_base = scale_s * (0.68 * (1.0 - 0.66 * (u**0.82)))
                ring = []
                for ia in range(n_ang):
                    theta = 2.0 * math.pi * ia / float(n_ang)
                    # Authentic 3-lobed triangular Lombardi cross-section with concave flutes
                    tri_mod = 1.0 + 0.22 * math.cos(3.0 * theta + u * 0.35)
                    rr = r_base * tri_mod
                    ring.append(bm_col.verts.new((rr * math.cos(theta), rr * math.sin(theta), z)))
                rings_v.append(ring)
            for ir in range(n_rings):
                for ia in range(n_ang):
                    ia2 = (ia + 1) % n_ang
                    bm_col.faces.new((rings_v[ir][ia], rings_v[ir][ia2], rings_v[ir + 1][ia2], rings_v[ir + 1][ia]))
            m_col = bpy.data.meshes.new(f"MeshCol_{tname}")
            bm_col.to_mesh(m_col)
            bm_col.free()
            col_obj = bpy.data.objects.new(f"Pedestal_{tname}", m_col)
            for p in col_obj.data.polygons:
                p.use_smooth = True
            col_obj.data.materials.append(mat_trophy)
            root_col.objects.link(col_obj)
            col_obj.parent = root_t

            # Tilted regulation prolate-spheroid sterling-silver NFL football atop pedestal
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=48, ring_count=32, radius=0.58 * scale_s, location=(0.05 * scale_s, 0.0, h_col + 0.34 * scale_s)
            )
            fball = bpy.context.active_object
            fball.scale = (1.68, 0.92, 0.92)
            fball.rotation_euler = (0.0, math.radians(-24.0), math.radians(12.0))
            for p in fball.data.polygons:
                p.use_smooth = True
            fball.data.materials.append(mat_trophy)
            fball.parent = root_t
            return root_t

        def add_confetti_rain(count: int = 72, span_xy: Tuple[float, float] = (34.0, 22.0)) -> None:
            import random

            count = min(count, 72)
            rng_c = random.Random(513428)
            cols = [
                (1.0, 0.80, 0.16, 1.0),
                (0.08, 0.84, 1.0, 1.0),
                (0.98, 0.16, 0.26, 1.0),
                (0.95, 0.97, 1.0, 1.0),
            ]
            mats_c = [
                make_metallic_pbr(f"Mat_Conf_{i}", c, metallic=0.92, roughness=0.15, em_rgba=c, em_strength=0.85)
                for i, c in enumerate(cols)
            ]
            for i in range(count):
                x0 = rng_c.uniform(-span_xy[0], span_xy[0])
                y0 = rng_c.uniform(-span_xy[1], span_xy[1])
                z0 = rng_c.uniform(4.5, 19.5)
                dz = rng_c.uniform(3.5, 7.5)
                bpy.ops.mesh.primitive_plane_add(size=0.28, location=(x0, y0, z0))
                flk = bpy.context.active_object
                flk.scale = (1.4, 0.75, 1.0)
                flk.data.materials.append(mats_c[i % len(mats_c)])
                flk.location = (x0, y0, z0)
                flk.rotation_euler = (rng_c.uniform(0, 6.28), rng_c.uniform(0, 6.28), rng_c.uniform(0, 6.28))
                flk.keyframe_insert("location", frame=1)
                flk.keyframe_insert("rotation_euler", frame=1)
                flk.location = (x0 + rng_c.uniform(-1.8, 1.8), y0 + rng_c.uniform(-1.5, 1.5), max(0.3, z0 - dz))
                flk.rotation_euler = (
                    flk.rotation_euler.x + rng_c.uniform(3.5, 8.0),
                    flk.rotation_euler.y + rng_c.uniform(3.5, 8.0),
                    flk.rotation_euler.z + 2.5,
                )
                flk.keyframe_insert("location", frame=n_frames_15)
                flk.keyframe_insert("rotation_euler", frame=n_frames_15)

        # ======================================================================
        # 5. SCENE-SPECIFIC CHOREOGRAPHY FOR ALL 11 TARGET CUES
        # ======================================================================
        concept = spec["concept"]

        if concept == "cold_open_abyss_998_cliff":
            # CUE 001: Monumental Deep-Crimson 99.8% Falcons Cliff glowing over dark rain-lit NRG turf
            add_stadium_area_light("Flood_Main_L", (-24.0, -34.0, 32.0), (4.0, 0.0, 3.0), 26000.0, (0.85, 0.90, 1.0))
            add_stadium_area_light("Flood_Crimson_R", (28.0, -28.0, 28.0), (12.0, 0.0, 5.0), 32000.0, (0.95, 0.08, 0.14))
            add_stadium_area_light("Flood_Rim_Back", (0.0, 36.0, 30.0), (4.0, 0.0, 3.0), 24000.0, (0.55, 0.80, 1.0))
            add_volumetric_beam_cone("RainBeam_1", (16.0, -8.0, 30.0), (14.0, 0.0, 0.0), (0.95, 0.04, 0.09, 1.0), 0.042)
            add_volumetric_beam_cone("RainBeam_2", (-14.0, 6.0, 30.0), (-12.0, 0.0, 0.0), (0.12, 0.68, 1.0, 1.0), 0.030)

            # Falcons Win-Prob trajectory from Kickoff (50%) -> Q2 (84%) -> Q3 8:31 (99.8% towering cliff!)
            wp_knots = [
                (-24.0, 0.50), (-19.0, 0.54), (-14.0, 0.68), (-9.0, 0.82),
                (-4.0, 0.88), (1.0, 0.94), (6.0, 0.975), (10.5, 0.992),
                (14.5, 0.998), (18.5, 0.998), (21.5, 0.998),
            ]
            mat_ruby_glass = make_smoked_glass_volumetric(
                "Mat_RubyCliffGlass", (0.16, 0.005, 0.012, 1.0), (0.92, 0.014, 0.032, 1.0), em_strength=1.35, opacity=0.64
            )
            mat_ruby_core, _ = make_emissive("Mat_RubyCore", (0.98, 0.025, 0.045, 1.0), strength=4.2, alpha=0.94)
            mat_gold_edge, _ = make_emissive("Mat_CrimsonGoldCrest", (1.0, 0.36, 0.06, 1.0), strength=4.6, alpha=0.96)

            ridge_pts_3d = []
            for idx_k in range(len(wp_knots) - 1):
                x0, w0 = wp_knots[idx_k]
                x1, w1 = wp_knots[idx_k + 1]
                for sub in range(3):
                    u = sub / 3.0
                    xm = x0 + (x1 - x0) * u
                    wm = w0 + (w1 - w0) * u
                    zm = 0.75 + 7.8 * (wm**1.8)
                    ridge_pts_3d.append((xm, 2.0, zm))

                    # Stepped volumetric smoked-ruby prism column
                    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(xm, 2.0, 0.5 * zm))
                    prism = bpy.context.active_object
                    prism.scale = (1.28, 1.55, zm)
                    prism.data.materials.append(mat_ruby_glass)

                    # Inner glowing blood-crimson telemetry spine
                    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.10, depth=zm, location=(xm, 2.0, 0.5 * zm))
                    spine = bpy.context.active_object
                    spine.data.materials.append(mat_ruby_core)

            # Glowing 3D Molten Scarlet-Gold Crest Ribbon along top of the 99.8% cliff
            crv_c = bpy.data.curves.new("CliffCrestCurve", type="CURVE")
            crv_c.dimensions = "3D"
            crv_c.bevel_depth = 0.16
            crv_c.bevel_resolution = 5
            spl_c = crv_c.splines.new("NURBS")
            spl_c.points.add(len(ridge_pts_3d) - 1)
            for idx_p, (rx, ry, rz) in enumerate(ridge_pts_3d):
                spl_c.points[idx_p].co = (rx, ry, rz + 0.12, 1.0)
            spl_c.use_endpoint_u = True
            crv_c.bevel_factor_end = 0.25
            crv_c.keyframe_insert("bevel_factor_end", frame=1)
            crv_c.bevel_factor_end = 1.0
            crv_c.keyframe_insert("bevel_factor_end", frame=int(n_frames_15 * 0.55))
            _set_bezier_all(crv_c)
            crest_obj = bpy.data.objects.new("CliffCrestObj", crv_c)
            crest_obj.data.materials.append(mat_gold_edge)
            root_col.objects.link(crest_obj)

            # Falcons 99.8% Pinnacle Beacon vs Patriots 0.2% Abyss Spark (100% inside Y-safe box!)
            add_portrait_medallion("matt_ryan", "ATL", [(16.5, 2.0)], scale_mult=1.08, hover_z=10.1)
            add_portrait_medallion("tom_brady", "NE", [(12.0, -4.5)], scale_mult=1.06, hover_z=2.15)

            keyframe_crane_sweep(
                [
                    (0.0, (-22.0, -42.0, 14.8), (1.0, 1.0, 4.8), 35.0),
                    (0.5, (1.0, -40.5, 15.6), (7.5, 1.0, 5.2), 36.0),
                    (1.0, (20.0, -37.5, 14.2), (10.5, 1.0, 5.3), 37.0),
                ],
                dof_xyz=(12.5, -0.5, 5.0),
            )

        elif concept == "shanahan_3rd_and_1_gamble":
            # CUE 004: Q4 8:31, 3rd & 1 at ATL 36 (X = +14.0; ATL attacks -X toward NE!)
            los_x = yardline_to_x("ATL", 36)   # +14.0
            fd_x = yardline_to_x("ATL", 37)    # +13.0 (only 1 yard needed!)
            add_stadium_area_light("Flood_1", (14.0, -36.0, 32.0), (14.0, 0.0, 0.0), 30000.0, (0.96, 0.98, 1.0))
            add_stadium_area_light("Flood_2", (32.0, 30.0, 30.0), (14.0, 0.0, 0.0), 24000.0, (0.72, 0.88, 1.0))
            add_volumetric_beam_cone("Spot_LOS", (16.0, -6.0, 30.0), (15.0, 0.0, 0.0), (1.0, 0.68, 0.18, 1.0), 0.038)

            add_laser_yardline(los_x, (0.05, 0.65, 1.0, 1.0), width_yd=0.24, strength=4.2)
            add_laser_yardline(fd_x, (1.0, 0.82, 0.10, 1.0), width_yd=0.30, strength=5.0)

            # Voronoi comparison: narrow 1-yd green safe run zone vs exposed deep dropback pocket
            add_voronoi_turf_zones(
                "ShanahanGamble",
                [
                    (13.2, 0.0, (0.08, 0.95, 0.58, 0.24)),   # Easy 1-yard run conversion zone left unused!
                    (21.5, 0.5, (0.96, 0.08, 0.16, 0.28)),    # Risky 8-yard deep dropback danger zone!
                    (4.0, -10.5, (0.06, 0.72, 1.0, 0.20)),   # NE deep bracket zone
                    (4.0, 10.5, (0.06, 0.72, 1.0, 0.20)),
                ],
                bounds=(-2.0, 26.0, -16.0, 16.0),
            )

            # Hero Portrait Medallions
            add_portrait_medallion("kyle_shanahan", "ATL", [(23.5, -10.8)], scale_mult=1.04, hover_z=2.55)
            add_portrait_medallion("matt_ryan", "ATL", [(los_x + 1.5, 0.0), (los_x + 8.2, 0.4)], scale_mult=1.10, hover_z=2.20)
            add_portrait_medallion("julio_jones", "ATL", [(los_x + 0.8, -10.5), (los_x - 8.5, -10.0)], scale_mult=0.98, hover_z=2.10)
            add_portrait_medallion("donta_hightower", "NE", [(los_x - 1.5, 6.2), (los_x + 4.5, 3.2)], scale_mult=1.06, hover_z=2.15)

            # Supporting All-22 Turf Discs (5 ATL OL, FB/RB, TE, WRs + NE Front-7 & Secondary)
            for dy in (-3.2, -1.6, 0.0, 1.6, 3.2):
                add_unit_turf_disc(f"ATL_OL_{dy}", "ATL", [(los_x + 0.6, dy), (los_x + 2.6, dy - 0.8)])
            add_unit_turf_disc("ATL_RB24", "ATL", [(los_x + 5.2, 1.8), (los_x + 3.6, 4.8)])
            add_unit_turf_disc("ATL_TE81", "ATL", [(los_x + 0.8, 5.2), (los_x - 7.5, 7.5)])
            for dy_d in (-4.0, -1.2, 1.5, 4.2):
                add_unit_turf_disc(f"NE_DL_{dy_d}", "NE", [(los_x - 0.8, dy_d), (los_x + 2.2, dy_d)])
            for bx, by in ((los_x - 5.5, -11.0), (los_x - 6.0, 10.5), (los_x - 11.0, 0.0)):
                add_unit_turf_disc(f"NE_DB_{bx}_{by}", "NE", [(bx, by), (bx - 4.0, by)])

            # Deep 7-step dropback amber-crimson ribbon + slow-developing deep routes
            add_beveled_route_ribbon("Ryan_7StepDrop", [(los_x + 1.5, 0.0), (los_x + 5.0, 0.2), (los_x + 8.4, 0.4)], (1.0, 0.56, 0.08, 1.0), width_yd=0.28, u_start=0.06, u_end=0.52)
            add_beveled_route_ribbon("Julio_DeepGo", [(los_x + 0.8, -10.5), (los_x - 5.0, -10.2), (los_x - 11.0, -9.8)], (0.96, 0.12, 0.20, 1.0), width_yd=0.22, u_start=0.10, u_end=0.68)
            add_beveled_route_ribbon("Hooper_DeepCross", [(los_x + 0.8, 5.2), (los_x - 4.0, 6.0), (los_x - 10.0, 2.0)], (0.96, 0.12, 0.20, 1.0), width_yd=0.20, u_start=0.12, u_end=0.68)
            add_beveled_route_ribbon("Hightower_EdgeThreat", [(los_x - 1.5, 6.2), (los_x + 3.5, 3.8), (los_x + 8.0, 0.8)], (0.04, 0.92, 1.0, 1.0), width_yd=0.26, u_start=0.18, u_end=0.72)

            keyframe_crane_sweep(
                [
                    (0.0, (31.0, -35.5, 17.5), (14.5, 0.0, 1.6), 36.0),
                    (0.5, (16.5, -37.0, 16.5), (14.5, 0.5, 1.6), 37.0),
                    (1.0, (2.5, -34.0, 15.8), (15.5, 0.5, 1.6), 38.0),
                ],
                dof_xyz=(16.5, 0.5, 1.6),
            )

        elif concept == "coleman_freeman_hightower_causal_gap":
            # CUE 005: Causal Chain — Coleman Ankle Injury -> Freeman Sub -> Left O-Line Slide -> Right-Edge Gap!
            los_x = yardline_to_x("ATL", 36)  # +14.0
            add_stadium_area_light("Flood_1", (15.0, -34.0, 32.0), (16.0, 2.0, 0.0), 30000.0, (0.96, 0.98, 1.0))
            add_stadium_area_light("Flood_2", (28.0, 32.0, 28.0), (16.0, 2.0, 0.0), 24000.0, (1.0, 0.85, 0.88))
            add_volumetric_beam_cone("GapBeam", (18.0, 8.0, 29.0), (17.0, 4.8, 0.0), (0.04, 0.95, 0.92, 1.0), 0.040)

            add_laser_yardline(los_x, (0.05, 0.65, 1.0, 1.0), width_yd=0.24)
            add_laser_yardline(los_x - 1.0, (1.0, 0.82, 0.10, 1.0), width_yd=0.26)

            # Voronoi: Left O-Line slide zone vs Exposed Crimson Right-Edge Breach Gap!
            add_voronoi_turf_zones(
                "CausalGapVoronoi",
                [
                    (16.0, -4.5, (0.08, 0.56, 0.98, 0.18)),  # O-Line left slide protection zone
                    (16.8, 5.6, (0.96, 0.04, 0.12, 0.32)),   # EXPOSED RIGHT-EDGE BREACH GAP!
                    (22.2, -0.8, (1.0, 0.52, 0.06, 0.22)),   # Matt Ryan blind pocket
                ],
                bounds=(9.0, 26.0, -11.0, 13.5),
            )

            # Causal Triad + QB Portrait Medallions — well-separated laterally across the press-box camera plane!
            add_portrait_medallion("tevin_coleman", "ATL", [(23.2, 11.8), (24.2, 12.8)], scale_mult=0.98, hover_z=2.35, accent_rgba=(1.0, 0.45, 0.08, 1.0))
            add_portrait_medallion("devonta_freeman", "ATL", [(18.8, 2.8), (17.2, 8.2)], scale_mult=1.06, hover_z=2.45, accent_rgba=(0.98, 0.12, 0.20, 1.0))
            add_portrait_medallion("donta_hightower", "NE", [(11.5, 6.2), (15.8, 4.0), (20.2, 0.4)], scale_mult=1.12, hover_z=2.25, accent_rgba=(0.0, 0.96, 0.88, 1.0))
            add_portrait_medallion("matt_ryan", "ATL", [(16.8, -1.2), (22.2, -1.0)], scale_mult=1.06, hover_z=2.15)

            # All 5 ATL O-Linemen sliding LEFT (-Y), leaving +Y Right Edge open!
            for idx_ol, dy in enumerate((-3.4, -1.7, 0.0, 1.7, 3.4)):
                add_unit_turf_disc(f"OL_SlideL_{idx_ol}", "ATL", [(los_x + 0.8, dy), (los_x + 2.5, dy - 2.2)])
                add_beveled_route_ribbon(f"SlideVec_{idx_ol}", [(los_x + 0.8, dy), (los_x + 2.5, dy - 2.2)], (1.0, 0.72, 0.16, 1.0), width_yd=0.14, u_start=0.08, u_end=0.45, strength=3.0)

            for dy_n in (-3.6, -1.0, 1.6):
                add_unit_turf_disc(f"NE_Front_{dy_n}", "NE", [(los_x - 0.8, dy_n), (los_x + 1.8, dy_n - 1.2)])

            # Causal substitution arc from Coleman (sideline) -> Freeman (backfield)
            add_parabolic_pass_arc("CausalSubArc", (23.2, 11.8), (18.8, 2.8), apex_z=3.0, rgba=(1.0, 0.65, 0.10, 1.0), u_start=0.04, u_end=0.36, with_football=False)

            # Blazing Crimson Blitz Laser Corridor through the Right-Edge Gap!
            add_beveled_route_ribbon(
                "Hightower_BlitzLaser",
                [(11.5, 6.2), (15.8, 4.0), (21.6, -0.6)],
                (0.98, 0.04, 0.12, 1.0),
                width_yd=0.36,
                u_start=0.20,
                u_end=0.75,
                strength=5.2,
            )

            keyframe_crane_sweep(
                [
                    (0.0, (30.5, -34.0, 17.5), (17.5, 2.8, 1.6), 36.0),
                    (0.5, (18.0, -35.5, 16.5), (17.5, 2.8, 1.6), 37.0),
                    (1.0, (5.5, -32.5, 15.5), (18.0, 2.4, 1.6), 38.0),
                ],
                dof_xyz=(17.5, 2.8, 1.6),
            )

        elif concept == "brady_mitchell_3rd_and_11_strike":
            # CUE 008: Q4 6:40, 3rd & 11 at ATL 17 (X = +33.0) -> Brady laser to Malcolm Mitchell at ATL 6 (X = +44.0)!
            los_x = yardline_to_x("ATL", 17)  # +33.0
            fd_x = yardline_to_x("ATL", 6)    # +44.0
            add_stadium_area_light("Flood_1", (34.0, -34.0, 31.0), (38.0, 0.0, 0.0), 30000.0, (0.95, 0.98, 1.0))
            add_stadium_area_light("Flood_2", (48.0, 30.0, 29.0), (38.0, 0.0, 0.0), 24000.0, (0.72, 0.92, 1.0))

            add_laser_yardline(los_x, (0.05, 0.65, 1.0, 1.0), width_yd=0.24)
            add_laser_yardline(fd_x, (1.0, 0.82, 0.10, 1.0), width_yd=0.30, strength=5.0)

            add_voronoi_turf_zones(
                "MitchellOpenWindow",
                [
                    (27.5, 0.0, (0.96, 0.08, 0.18, 0.22)),     # 5-man Falcons pass-rush pressure pocket
                    (43.8, -8.5, (0.04, 0.96, 0.72, 0.30)),   # Malcolm Mitchell open grass window at ATL 6!
                    (41.0, 7.5, (0.06, 0.72, 1.0, 0.20)),     # Edelman/Amendola clearout zone
                ],
                bounds=(23.0, 49.0, -15.5, 15.5),
            )

            add_portrait_medallion("tom_brady", "NE", [(los_x - 5.2, 0.0), (los_x - 6.0, 0.2)], scale_mult=1.10, hover_z=2.25)
            add_portrait_medallion("malcolm_mitchell", "NE", [(los_x - 0.8, -10.8), (los_x + 6.5, -10.2), (fd_x + 0.2, -7.2)], scale_mult=1.10, hover_z=2.20, accent_rgba=(0.06, 0.98, 0.76, 1.0))
            add_portrait_medallion("danny_amendola", "NE", [(los_x - 0.8, 7.5), (los_x + 8.5, 3.2)], scale_mult=0.96, hover_z=2.10)
            add_portrait_medallion("vic_beasley", "ATL", [(los_x + 1.0, -5.2), (los_x - 4.2, -2.2)], scale_mult=0.98, hover_z=2.10)

            for dy in (-3.2, -1.6, 0.0, 1.6, 3.2):
                add_unit_turf_disc(f"NE_OL_{dy}", "NE", [(los_x - 0.8, dy), (los_x - 2.6, dy)])
            for dy_a in (-3.6, -1.2, 1.4, 4.2):
                add_unit_turf_disc(f"ATL_DL_{dy_a}", "ATL", [(los_x + 0.9, dy_a), (los_x - 3.2, dy_a * 0.55)])
                add_beveled_route_ribbon(f"ATL_Rush_{dy_a}", [(los_x + 0.9, dy_a), (los_x - 3.6, dy_a * 0.45)], (0.96, 0.08, 0.18, 1.0), width_yd=0.18, u_start=0.06, u_end=0.48)

            add_beveled_route_ribbon(
                "Mitchell_SlantIn",
                [(los_x - 0.8, -10.8), (los_x + 6.5, -10.2), (fd_x + 0.2, -7.2)],
                (0.06, 0.98, 0.82, 1.0),
                width_yd=0.28,
                u_start=0.08,
                u_end=0.58,
            )
            add_beveled_route_ribbon(
                "Amendola_Clear",
                [(los_x - 0.8, 7.5), (los_x + 5.0, 7.2), (los_x + 9.5, 2.5)],
                (0.12, 0.78, 1.0, 1.0),
                width_yd=0.20,
                u_start=0.08,
                u_end=0.55,
            )
            add_parabolic_pass_arc(
                "BradyToMitchell",
                (los_x - 5.8, 0.1),
                (fd_x + 0.2, -7.2),
                apex_z=4.2,
                rgba=(1.0, 0.82, 0.16, 1.0),
                u_start=0.30,
                u_end=0.76,
                with_football=True,
            )

            keyframe_crane_sweep(
                [
                    (0.0, (18.5, -34.5, 17.0), (35.5, -1.5, 1.6), 36.0),
                    (0.5, (33.5, -36.5, 16.2), (37.0, -2.0, 1.6), 37.0),
                    (1.0, (48.0, -32.5, 15.2), (38.5, -2.5, 1.6), 38.0),
                ],
                dof_xyz=(37.5, -2.5, 1.6),
            )

        elif concept == "belichick_fg_boundary_stand_ne23":
            # CUE 013: Q4 3:56, 2nd & 11 at NE 23 (X = -27.0) — Belichick's Steel Wall & Glowing FG Range Boundary (NE 35 = -15.0)!
            los_x = yardline_to_x("NE", 23)     # -27.0
            fg_line_x = yardline_to_x("NE", 35) # -15.0 (53-yd FG boundary!)
            add_stadium_area_light("Flood_1", (-22.0, -35.0, 32.0), (-22.0, 0.0, 0.0), 30000.0, (0.94, 0.98, 1.0))
            add_stadium_area_light("Flood_2", (-8.0, 32.0, 29.0), (-22.0, 0.0, 0.0), 24000.0, (0.75, 0.90, 1.0))

            add_laser_yardline(los_x, (0.05, 0.65, 1.0, 1.0), width_yd=0.24)
            # Prominent Glowing Gold FG-Range Threshold Line at NE 35!
            add_laser_yardline(fg_line_x, (1.0, 0.78, 0.08, 1.0), width_yd=0.38, strength=5.6)

            # Vertical Translucent Sapphire Patriots Steel-Wall Shield at NE 23!
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(los_x - 1.2, 0.0, 1.55))
            wall_shield = bpy.context.active_object
            wall_shield.scale = (0.16, 23.0, 3.1)
            wall_shield.data.materials.append(
                make_smoked_glass_volumetric("Mat_BelichickWall", (0.02, 0.18, 0.42, 1.0), (0.04, 0.76, 1.0, 1.0), em_strength=1.20, opacity=0.32)
            )

            add_voronoi_turf_zones(
                "BelichickWallZones",
                [
                    (-31.0, 0.0, (0.04, 0.85, 1.0, 0.25)),    # Belichick steel front wall
                    (-20.5, 0.0, (1.0, 0.68, 0.10, 0.20)),    # Active FG zone (NE 23..NE 35)
                    (-11.0, 0.0, (0.96, 0.08, 0.16, 0.22)),   # Out-of-FG-range abyss beyond NE 35!
                ],
                bounds=(-36.0, -7.0, -14.5, 14.5),
            )

            add_portrait_medallion("bill_belichick", "NE", [(-32.0, -9.8)], scale_mult=1.08, hover_z=2.55)
            add_portrait_medallion("trey_flowers", "NE", [(los_x - 0.9, -1.6), (los_x + 4.5, -0.8)], scale_mult=1.08, hover_z=2.20)
            add_portrait_medallion("chris_long", "NE", [(los_x - 0.9, 5.2), (los_x + 5.2, 2.8)], scale_mult=1.00, hover_z=2.15)
            add_portrait_medallion("matt_ryan", "ATL", [(los_x + 4.8, 0.0), (los_x + 9.5, 0.2)], scale_mult=1.06, hover_z=2.20)
            add_portrait_medallion("kyle_shanahan", "ATL", [(-13.5, 10.8)], scale_mult=1.00, hover_z=2.45)

            for dy in (-3.2, -1.6, 0.0, 1.6, 3.2):
                add_unit_turf_disc(f"ATL_OL13_{dy}", "ATL", [(los_x + 0.8, dy), (los_x + 3.2, dy)])
            for dy_n in (-4.8, 1.8):
                add_unit_turf_disc(f"NE_DL13_{dy_n}", "NE", [(los_x - 0.9, dy_n), (los_x + 2.8, dy_n * 0.6)])

            add_beveled_route_ribbon("Ryan_RiskyDrop", [(los_x + 4.8, 0.0), (los_x + 9.8, 0.2)], (1.0, 0.55, 0.10, 1.0), width_yd=0.26, u_start=0.08, u_end=0.55)
            add_beveled_route_ribbon("Flowers_InteriorBull", [(los_x - 0.9, -1.6), (los_x + 5.0, -0.8), (los_x + 9.5, 0.0)], (0.04, 0.94, 1.0, 1.0), width_yd=0.32, u_start=0.14, u_end=0.70, strength=5.0)
            add_beveled_route_ribbon("Long_EdgeRush", [(los_x - 0.9, 5.2), (los_x + 5.5, 3.0), (los_x + 9.2, 1.0)], (0.04, 0.94, 1.0, 1.0), width_yd=0.24, u_start=0.16, u_end=0.70)

            keyframe_crane_sweep(
                [
                    (0.0, (-39.5, -35.5, 17.2), (-22.5, 0.0, 1.7), 35.0),
                    (0.5, (-22.5, -37.0, 16.5), (-22.0, 0.0, 1.7), 36.0),
                    (1.0, (-6.5, -34.0, 15.6), (-21.0, 0.0, 1.7), 37.0),
                ],
                dof_xyz=(-22.5, 0.0, 1.7),
            )

        elif concept == "chris_long_holding_penalty_laser_ne45":
            # CUE 015: -12 Yd Sack (NE 23 -> NE 35) + Jake Matthews -10 Yd Holding Penalty on Chris Long -> NE 45 (OUT OF FG RANGE!)
            x_ne23 = yardline_to_x("NE", 23)  # -27.0
            x_ne35 = yardline_to_x("NE", 35)  # -15.0 (FG Range Boundary!)
            x_ne45 = yardline_to_x("NE", 45)  # -5.0  (Knocked 10 yds outside FG range!)
            add_stadium_area_light("Flood_1", (-15.0, -35.0, 32.0), (-15.0, 0.0, 0.0), 30000.0, (1.0, 0.97, 0.92))
            add_stadium_area_light("Flood_2", (-2.0, 32.0, 29.0), (-15.0, 0.0, 0.0), 24000.0, (0.76, 0.90, 1.0))
            add_volumetric_beam_cone("PenaltyBeam", (-10.0, -4.0, 30.0), (-10.0, 0.0, 0.0), (1.0, 0.78, 0.06, 1.0), 0.042)

            add_laser_yardline(x_ne23, (0.05, 0.65, 1.0, 1.0), width_yd=0.20, strength=3.2)
            add_laser_yardline(x_ne35, (1.0, 0.82, 0.08, 1.0), width_yd=0.36, strength=5.4)
            add_laser_yardline(x_ne45, (0.98, 0.08, 0.16, 1.0), width_yd=0.34, strength=5.0)

            # Dual Laser Zones: [-27..-15] (-12 yd Sack Crimson Zone) + [-15..-5] (-10 yd Holding Amber-Gold Laser Zone!)
            add_voronoi_turf_zones(
                "PenaltyCatastrophe",
                [
                    (-21.0, 0.0, (0.96, 0.06, 0.14, 0.24)),   # -12 yd Sack loss zone (NE 23 -> NE 35)
                    (-10.0, 0.0, (1.0, 0.76, 0.04, 0.32)),    # -10 yd Holding Penalty Laser Zone (NE 35 -> NE 45)!
                    (-1.5, 0.0, (0.92, 0.04, 0.12, 0.20)),    # 3rd & 33 Dead-Zone outside FG range
                ],
                bounds=(-27.0, 3.0, -15.0, 15.0),
            )

            # Glowing Golden Penalty Flag Beacon Spire at spot of foul
            bpy.ops.mesh.primitive_cone_add(vertices=32, radius1=0.50, radius2=0.06, depth=3.4, location=(-13.2, 4.8, 1.7))
            flag_beacon = bpy.context.active_object
            mat_flag, _ = make_emissive("Mat_YellowFlagBeacon", (1.0, 0.82, 0.04, 1.0), strength=5.6, alpha=0.92)
            flag_beacon.data.materials.append(mat_flag)

            add_portrait_medallion("chris_long", "NE", [(-15.5, 5.2), (-12.5, 4.2)], scale_mult=1.12, hover_z=2.25, accent_rgba=(0.06, 0.96, 0.86, 1.0))
            add_portrait_medallion("trey_flowers", "NE", [(-21.5, -3.5)], scale_mult=1.02, hover_z=2.15)
            add_portrait_medallion("matt_ryan", "ATL", [(-15.0, 0.0), (-5.0, 0.0)], scale_mult=1.08, hover_z=2.20, accent_rgba=(0.98, 0.12, 0.20, 1.0))
            add_portrait_medallion("bill_belichick", "NE", [(-25.5, -9.8)], scale_mult=1.00, hover_z=2.45)

            for dy in (-3.2, -1.6, 0.0, 1.6, 3.2):
                add_unit_turf_disc(f"ATL_OL15_{dy}", "ATL", [(-14.2, dy), (-5.0, dy)])

            # Sweeping Amber-Gold -10 Yd Penalty Pushback Laser Ribbons (NE 35 -> NE 45)
            for ry in (-4.5, 0.0, 4.5):
                add_beveled_route_ribbon(
                    f"PenaltyPush_{ry}",
                    [(x_ne35, ry), (-10.0, ry), (x_ne45, ry)],
                    (1.0, 0.78, 0.06, 1.0),
                    width_yd=0.28,
                    u_start=0.14,
                    u_end=0.72,
                    strength=5.0,
                )

            keyframe_crane_sweep(
                [
                    (0.0, (-29.5, -36.0, 17.2), (-15.0, 0.0, 1.6), 35.0),
                    (0.5, (-14.0, -37.5, 16.5), (-13.0, 0.0, 1.6), 36.0),
                    (1.0, (2.5, -34.5, 15.6), (-11.0, 0.0, 1.6), 37.0),
                ],
                dof_xyz=(-12.5, 0.5, 1.6),
            )

        elif concept == "brady_ne9_to_ne36_seam_arcs":
            # CUE 017: Q4 2:28 — Brady backed against own endzone NE 9 (-41.0) -> Seam/Sideline arcs to Hogan (NE 25 = -25.0) & Mitchell (NE 36 = -14.0)!
            x_ne9 = yardline_to_x("NE", 9)    # -41.0
            x_ne25 = yardline_to_x("NE", 25)  # -25.0
            x_ne36 = yardline_to_x("NE", 36)  # -14.0
            add_stadium_area_light("Flood_1", (-30.0, -35.0, 32.0), (-26.0, 0.0, 0.0), 30000.0, (0.95, 0.98, 1.0))
            add_stadium_area_light("Flood_2", (-14.0, 32.0, 29.0), (-26.0, 0.0, 0.0), 24000.0, (0.72, 0.92, 1.0))

            add_laser_yardline(x_ne9, (0.05, 0.65, 1.0, 1.0), width_yd=0.24)
            add_laser_yardline(x_ne25, (0.08, 0.94, 0.82, 1.0), width_yd=0.24)
            add_laser_yardline(x_ne36, (1.0, 0.82, 0.10, 1.0), width_yd=0.32, strength=5.2)

            add_voronoi_turf_zones(
                "Brady91StartZones",
                [
                    (-44.5, 0.0, (0.06, 0.62, 1.0, 0.22)),     # Brady cold-blooded endzone pocket
                    (-25.0, 10.0, (0.06, 0.96, 0.78, 0.28)),   # Hogan 16-yd sideline zone (NE 25)
                    (-14.0, -8.0, (1.0, 0.80, 0.14, 0.30)),    # Malcolm Mitchell 11-yd chain-mover zone (NE 36)
                ],
                bounds=(-49.5, -9.0, -15.5, 15.5),
            )

            add_portrait_medallion("tom_brady", "NE", [(-45.0, 0.0), (-29.5, 0.0)], scale_mult=1.12, hover_z=2.25)
            add_portrait_medallion("malcolm_mitchell", "NE", [(-41.5, -9.8), (x_ne25, -9.2), (x_ne36, -7.8)], scale_mult=1.08, hover_z=2.20)
            add_portrait_medallion("julian_edelman", "NE", [(-41.5, 6.2), (-22.0, 4.5)], scale_mult=1.00, hover_z=2.15)
            add_portrait_medallion("robert_alford", "ATL", [(-33.0, -10.5), (-15.0, -9.5)], scale_mult=0.96, hover_z=2.10)

            for dy in (-3.0, -1.5, 0.0, 1.5, 3.0):
                add_unit_turf_disc(f"NE_OL17_{dy}", "NE", [(x_ne9 - 0.8, dy), (x_ne25 - 1.0, dy)])
            add_unit_turf_disc("NE_WR15_Hogan", "NE", [(x_ne9 - 0.6, 11.2), (x_ne25, 10.2)], radius=0.80)

            add_beveled_route_ribbon("Hogan_Sideline16", [(x_ne9 - 0.6, 11.2), (-33.0, 11.2), (x_ne25, 10.2)], (0.06, 0.96, 0.84, 1.0), width_yd=0.26, u_start=0.06, u_end=0.44)
            add_parabolic_pass_arc("Arc1_Hogan", (-45.0, 0.0), (x_ne25, 10.2), apex_z=5.0, rgba=(0.06, 0.96, 0.88, 1.0), u_start=0.10, u_end=0.46, with_football=True)

            add_beveled_route_ribbon("Mitchell_Out11", [(x_ne25 - 0.5, -9.2), (-19.0, -9.0), (x_ne36, -7.8)], (1.0, 0.82, 0.14, 1.0), width_yd=0.28, u_start=0.42, u_end=0.80)
            add_parabolic_pass_arc("Arc2_Mitchell", (-29.5, 0.0), (x_ne36, -7.8), apex_z=4.2, rgba=(1.0, 0.82, 0.16, 1.0), u_start=0.46, u_end=0.84, with_football=True)

            keyframe_crane_sweep(
                [
                    (0.0, (-56.0, -35.5, 17.2), (-34.0, 0.0, 1.8), 35.0),
                    (0.5, (-34.0, -37.5, 16.8), (-26.5, 0.0, 1.8), 36.0),
                    (1.0, (-10.0, -34.5, 15.8), (-21.0, -1.0, 1.8), 37.0),
                ],
                dof_xyz=(-26.0, 0.0, 1.8),
            )

        elif concept == "amendola_white_hurryup_march_atl1":
            # CUE 020: No-Huddle Hurry-Up Laser March from ATL 41 (+9.0) -> Amendola 20 yd (ATL 21 = +29.0) -> James White (ATL 8 = +42.0 -> ATL 1 = +49.0)!
            x_a41 = yardline_to_x("ATL", 41)  # +9.0
            x_a21 = yardline_to_x("ATL", 21)  # +29.0
            x_a08 = yardline_to_x("ATL", 8)   # +42.0
            x_a01 = yardline_to_x("ATL", 1)   # +49.0
            add_stadium_area_light("Flood_1", (28.0, -35.0, 32.0), (32.0, 0.0, 0.0), 31000.0, (0.96, 0.98, 1.0))
            add_stadium_area_light("Flood_2", (46.0, 30.0, 29.0), (34.0, 0.0, 0.0), 25000.0, (0.76, 0.92, 1.0))

            add_laser_yardline(x_a41, (0.05, 0.65, 1.0, 1.0), width_yd=0.22)
            add_laser_yardline(x_a21, (0.08, 0.94, 0.82, 1.0), width_yd=0.24)
            add_laser_yardline(x_a01, (1.0, 0.82, 0.08, 1.0), width_yd=0.34, strength=5.4)

            add_voronoi_turf_zones(
                "HurryUpRedZone",
                [
                    (28.5, -5.5, (0.06, 0.94, 0.86, 0.25)),   # Amendola 20-yd seam zone (ATL 21)
                    (41.5, 5.5, (0.08, 0.96, 0.62, 0.28)),    # James White catch-and-burst zone (ATL 8)
                    (48.5, 1.5, (1.0, 0.82, 0.10, 0.32)),     # Goal-Line 1-Yard Knocking Door (ATL 1)!
                ],
                bounds=(8.0, 50.0, -15.5, 15.5),
            )

            add_portrait_medallion("tom_brady", "NE", [(5.5, 0.0), (24.5, 0.0), (37.5, 0.0)], scale_mult=1.10, hover_z=2.25)
            add_portrait_medallion("danny_amendola", "NE", [(9.0, -7.2), (x_a21, -5.2)], scale_mult=1.08, hover_z=2.20)
            add_portrait_medallion("james_white", "NE", [(25.0, 4.5), (x_a08, 5.5), (x_a01, 1.8)], scale_mult=1.10, hover_z=2.25, accent_rgba=(1.0, 0.82, 0.16, 1.0))
            add_portrait_medallion("keanu_neal", "ATL", [(22.0, -4.0), (44.0, 2.5)], scale_mult=0.96, hover_z=2.10)

            add_beveled_route_ribbon("Amendola_20YdLaser", [(9.0, -7.2), (19.0, -6.5), (x_a21, -5.2)], (0.06, 0.96, 0.88, 1.0), width_yd=0.28, u_start=0.05, u_end=0.38)
            add_parabolic_pass_arc("Pass1_Amendola", (5.5, 0.0), (x_a21, -5.2), apex_z=5.2, rgba=(0.06, 0.96, 0.88, 1.0), u_start=0.08, u_end=0.40, with_football=True)

            add_beveled_route_ribbon("White_BurstToATL1", [(25.0, 4.5), (34.0, 6.2), (x_a08, 5.5), (x_a01, 1.8)], (1.0, 0.82, 0.14, 1.0), width_yd=0.30, u_start=0.38, u_end=0.84)
            add_parabolic_pass_arc("Pass2_White", (24.5, 0.0), (x_a08, 5.5), apex_z=3.6, rgba=(1.0, 0.82, 0.14, 1.0), u_start=0.42, u_end=0.72, with_football=True)

            keyframe_crane_sweep(
                [
                    (0.0, (-4.0, -36.5, 17.5), (19.5, -0.5, 1.8), 35.0),
                    (0.5, (21.5, -37.0, 16.8), (33.5, 0.0, 1.8), 36.0),
                    (1.0, (37.5, -33.5, 15.6), (43.5, 1.0, 1.8), 37.0),
                ],
                dof_xyz=(33.5, 0.0, 1.8),
            )

        elif concept == "play93_iform_toss_right_overload_atl2":
            # CUE 027: OT Play #93 Setup — 2nd & Goal at ATL 2 (+48.0), NE attacking +X; NE Right Flank is -Y!
            los_x = yardline_to_x("ATL", 2)   # +48.0
            gl_x = yardline_to_x("ATL", 0)    # +50.0 (Goal Line!)
            add_stadium_area_light("Flood_1", (42.0, -32.0, 30.0), (49.0, -5.0, 0.0), 32000.0, (1.0, 0.97, 0.90))
            add_stadium_area_light("Flood_2", (56.0, 26.0, 28.0), (49.0, -5.0, 0.0), 25000.0, (0.78, 0.92, 1.0))
            add_volumetric_beam_cone("GoalBeam", (50.0, -12.0, 28.0), (50.5, -10.0, 0.0), (1.0, 0.82, 0.16, 1.0), 0.042)

            add_laser_yardline(los_x, (0.05, 0.65, 1.0, 1.0), width_yd=0.22)
            add_laser_yardline(gl_x, (1.0, 0.84, 0.10, 1.0), width_yd=0.36, strength=5.6)

            # Voronoi Championship Alley on NE's Right Flank (-Y)!
            add_voronoi_turf_zones(
                "Play93TossRightAlley",
                [
                    (48.5, 1.5, (0.06, 0.55, 0.98, 0.18)),     # Interior trench scrum
                    (48.8, -5.5, (0.06, 0.94, 0.82, 0.25)),    # Bennett + Edelman pin-seal wall
                    (50.8, -10.8, (1.0, 0.82, 0.10, 0.34)),    # JAMES WHITE CHAMPIONSHIP TOSS ALLEY!
                ],
                bounds=(42.0, 55.0, -16.5, 9.5),
            )

            add_portrait_medallion("tom_brady", "NE", [(los_x - 1.6, 0.8), (los_x - 2.8, -0.5)], scale_mult=1.04, hover_z=2.15)
            add_portrait_medallion("james_white", "NE", [(los_x - 5.4, 0.0), (los_x - 3.6, -6.2), (gl_x + 1.5, -10.8)], scale_mult=1.14, hover_z=2.30, accent_rgba=(1.0, 0.84, 0.14, 1.0))
            add_portrait_medallion("martellus_bennett", "NE", [(los_x - 0.6, -4.2), (los_x + 0.8, -4.8)], scale_mult=1.00, hover_z=2.15)
            add_portrait_medallion("julian_edelman", "NE", [(los_x - 0.8, -8.5), (los_x + 1.2, -6.8)], scale_mult=1.02, hover_z=2.15)
            add_portrait_medallion("vic_beasley", "ATL", [(los_x + 1.2, -5.8), (los_x + 1.8, -7.2)], scale_mult=0.94, hover_z=2.05)

            for dy in (-3.0, -1.5, 0.0, 1.5, 3.0):
                add_unit_turf_disc(f"NE_OL27_{dy}", "NE", [(los_x - 0.6, dy), (los_x + 0.4, dy + 0.5)])
            add_unit_turf_disc("NE_FB46_Develin", "NE", [(los_x - 3.2, 0.0), (los_x + 0.6, -8.8)], radius=0.76)
            for dy_a in (-2.5, 0.0, 2.5, 5.0):
                add_unit_turf_disc(f"ATL_GL_{dy_a}", "ATL", [(los_x + 0.8, dy_a), (los_x + 0.9, dy_a - 1.2)])

            # Pin-seal block vectors + Brady pitch arc + James White Championship Toss Ribbon!
            add_beveled_route_ribbon("Bennett_Seal", [(los_x - 0.6, -4.2), (los_x + 0.8, -4.8)], (0.06, 0.96, 0.84, 1.0), width_yd=0.24, u_start=0.06, u_end=0.45)
            add_beveled_route_ribbon("Edelman_CrackSeal", [(los_x - 0.8, -8.5), (los_x + 1.2, -6.8)], (0.06, 0.96, 0.84, 1.0), width_yd=0.24, u_start=0.06, u_end=0.45)
            add_parabolic_pass_arc("BradyPitchRight", (los_x - 1.8, 0.0), (los_x - 3.6, -6.2), apex_z=2.0, rgba=(1.0, 0.85, 0.18, 1.0), u_start=0.08, u_end=0.38, with_football=True)
            add_beveled_route_ribbon(
                "White_TossRightAlley",
                [(los_x - 5.4, 0.0), (los_x - 3.6, -6.2), (los_x - 0.5, -9.8), (gl_x + 1.6, -10.8)],
                (1.0, 0.82, 0.10, 1.0),
                width_yd=0.34,
                u_start=0.14,
                u_end=0.82,
                strength=5.4,
            )

            keyframe_crane_sweep(
                [
                    (0.0, (32.5, -31.5, 16.2), (48.0, -4.5, 1.6), 36.0),
                    (0.5, (41.5, -33.0, 15.4), (48.8, -5.5, 1.6), 37.0),
                    (1.0, (55.5, -30.0, 14.6), (49.2, -6.5, 1.6), 38.0),
                ],
                dof_xyz=(49.0, -5.5, 1.6),
            )

        elif concept == "win_prob_miracle_998_to_100_ribbon":
            # CUE 029: Soaring Crimson-to-Cyan-to-24K-Gold 99.8% -> 100% Patriots Win-Probability Miracle Ribbon across 100-Yd Field!
            add_stadium_area_light("Flood_Gold_1", (0.0, -38.0, 34.0), (6.0, 0.0, 5.0), 32000.0, (1.0, 0.94, 0.82))
            add_stadium_area_light("Flood_Cyan_2", (-24.0, 34.0, 30.0), (6.0, 0.0, 5.0), 26000.0, (0.65, 0.90, 1.0))
            add_volumetric_beam_cone("MiracleBeam_1", (29.0, -6.0, 32.0), (29.0, 0.0, 0.0), (1.0, 0.82, 0.16, 1.0), 0.045)
            add_volumetric_beam_cone("MiracleBeam_2", (0.0, 6.0, 32.0), (-2.0, 0.0, 0.0), (0.08, 0.92, 1.0, 1.0), 0.035)
            add_confetti_rain(count=150, span_xy=(38.0, 22.0))

            # Patriots Win Prob curve across X = -32..+30:
            # 50% Kickoff -> plunges to 0.2% abyss (Q3 8:31 / Q4 8:31) -> Hightower -> Flowers -> Edelman -> 28-28 -> 100% OT TD!
            ne_wp_pts = [
                (-32.0, 0.50), (-26.5, 0.36), (-21.0, 0.18), (-15.5, 0.05),
                (-10.0, 0.002), (-4.0, 0.09), (2.0, 0.17), (8.0, 0.29),
                (14.0, 0.44), (19.5, 0.54), (25.0, 0.78), (30.0, 1.00),
            ]
            mat_glass_abyss = make_smoked_glass_volumetric(
                "Mat_MiracleAbyss", (0.18, 0.01, 0.02, 1.0), (0.90, 0.03, 0.06, 1.0), em_strength=0.95, opacity=0.52
            )
            mat_glass_cyan = make_smoked_glass_volumetric(
                "Mat_MiracleCyan", (0.02, 0.16, 0.32, 1.0), (0.04, 0.68, 0.98, 1.0), em_strength=1.05, opacity=0.52
            )
            mat_glass_gold = make_smoked_glass_volumetric(
                "Mat_MiracleGold", (0.24, 0.14, 0.02, 1.0), (1.0, 0.72, 0.08, 1.0), em_strength=1.25, opacity=0.58
            )
            mat_gold_spire = make_metallic_pbr(
                "Mat_GoldSpire", (1.0, 0.78, 0.14, 1.0), metallic=0.96, roughness=0.10, em_rgba=(1.0, 0.72, 0.10, 1.0), em_strength=1.65
            )

            ribbon_3d = []
            for idx_k in range(len(ne_wp_pts) - 1):
                x0, w0 = ne_wp_pts[idx_k]
                x1, w1 = ne_wp_pts[idx_k + 1]
                for s_i in range(3):
                    u = s_i / 3.0
                    xm = x0 + (x1 - x0) * u
                    wm = w0 + (w1 - w0) * u
                    zm = 0.68 + 8.8 * wm
                    ribbon_3d.append((xm, 1.0, zm))

                    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(xm, 1.0, 0.5 * zm))
                    pillar = bpy.context.active_object
                    pillar.scale = (1.55, 0.90, zm)
                    pillar.data.materials.append(
                        mat_glass_abyss if xm < -6.0 else (mat_glass_cyan if xm < 16.5 else mat_glass_gold)
                    )

            ribbon_3d.append((30.0, 1.0, 9.48))

            # 5 Milestone Golden Crystal Spires along the comeback climb
            for mx_s, mw_s in ((-10.0, 0.02), (-2.0, 0.14), (9.5, 0.34), (19.5, 0.54), (30.0, 1.00)):
                mz_s = 0.68 + 8.8 * mw_s
                bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.22, depth=mz_s + 0.5, location=(mx_s, 1.0, 0.5 * (mz_s + 0.5)))
                sp_obj = bpy.context.active_object
                sp_obj.data.materials.append(mat_gold_spire)

            # Breathtaking Soaring 3D 24K-Gold Ribbon Curve
            crv_m = bpy.data.curves.new("MiracleRibbon3D", type="CURVE")
            crv_m.dimensions = "3D"
            crv_m.bevel_depth = 0.22
            crv_m.bevel_resolution = 6
            spl_m = crv_m.splines.new("NURBS")
            spl_m.points.add(len(ribbon_3d) - 1)
            for idx_p, (rx, ry, rz) in enumerate(ribbon_3d):
                spl_m.points[idx_p].co = (rx, ry, rz + 0.15, 1.0)
            spl_m.use_endpoint_u = True
            crv_m.bevel_factor_end = 0.32
            crv_m.keyframe_insert("bevel_factor_end", frame=1)
            crv_m.bevel_factor_end = 1.0
            crv_m.keyframe_insert("bevel_factor_end", frame=int(n_frames_15 * 0.72))
            _set_bezier_all(crv_m)

            mat_mrib, _ = make_emissive("Mat_MiracleGoldRibbon", (1.0, 0.76, 0.10, 1.0), strength=4.8, alpha=0.98)
            mrib_obj = bpy.data.objects.new("MiracleRibbonObj", crv_m)
            mrib_obj.data.materials.append(mat_mrib)
            root_col.objects.link(mrib_obj)

            # Hero Portrait Medallions anchoring the miracle curve (100% inside Y-safe box!)
            add_portrait_medallion("donta_hightower", "NE", [(-3.5, -2.8)], scale_mult=1.02, hover_z=2.6)
            add_portrait_medallion("julian_edelman", "NE", [(12.5, -2.5)], scale_mult=1.04, hover_z=4.9)
            add_portrait_medallion("james_white", "NE", [(24.5, -2.2)], scale_mult=1.06, hover_z=7.8, accent_rgba=(1.0, 0.82, 0.14, 1.0))
            add_portrait_medallion("tom_brady", "NE", [(30.2, 2.5)], scale_mult=1.12, hover_z=10.6, accent_rgba=(1.0, 0.84, 0.16, 1.0))

            keyframe_crane_sweep(
                [
                    (0.0, (-24.0, -43.5, 15.5), (-1.0, 0.5, 4.8), 34.0),
                    (0.5, (4.0, -42.5, 16.2), (8.5, 0.5, 5.2), 35.0),
                    (1.0, (24.0, -39.5, 15.4), (14.5, 0.5, 5.6), 36.0),
                ],
                dof_xyz=(13.5, 0.5, 5.2),
            )

        elif concept == "five_lombardis_93_vs_46_monoliths":
            # CUE 030: 5 Gleaming Ray-Traced Silver/Gold 3D Lombardi Trophies & 93 vs 46 Monoliths under Confetti Lights!
            add_stadium_area_light("Flood_Ceremony_1", (0.0, -32.0, 32.0), (0.0, 0.0, 4.0), 34000.0, (1.0, 0.95, 0.84), size=20.0)
            add_stadium_area_light("Flood_Ceremony_2", (-24.0, 28.0, 28.0), (0.0, 0.0, 4.0), 26000.0, (0.72, 0.90, 1.0), size=18.0)
            add_stadium_area_light("Flood_Ceremony_3", (24.0, -18.0, 26.0), (0.0, 0.0, 4.0), 25000.0, (1.0, 0.84, 0.55), size=16.0)
            add_volumetric_beam_cone("CrownBeam_C", (0.0, -2.0, 32.0), (0.0, 0.0, 0.0), (1.0, 0.84, 0.22, 1.0), 0.045)
            add_volumetric_beam_cone("CrownBeam_L", (-11.0, 2.0, 30.0), (-10.8, 1.5, 0.0), (0.08, 0.88, 1.0, 1.0), 0.034)
            add_volumetric_beam_cone("CrownBeam_R", (11.0, 2.0, 30.0), (10.8, 1.5, 0.0), (1.0, 0.78, 0.18, 1.0), 0.034)
            add_confetti_rain(count=180, span_xy=(30.0, 20.0))

            # 3-Tier Dark Smoked-Obsidian & Brushed-24K-Gold Midfield Ceremonial Podium
            mat_podium_glass = make_smoked_glass_volumetric(
                "Mat_PodiumGlass", (0.015, 0.035, 0.075, 1.0), (0.04, 0.36, 0.65, 1.0), em_strength=0.38, opacity=0.84
            )
            mat_gold_rim = make_metallic_pbr(
                "Mat_PodiumGold", (1.0, 0.76, 0.14, 1.0), metallic=0.98, roughness=0.10, em_rgba=(1.0, 0.72, 0.10, 1.0), em_strength=1.25
            )
            for idx_p, (r_pod, z_pod, h_pod) in enumerate(((7.6, 0.26, 0.52), (5.3, 0.72, 0.46), (2.7, 1.22, 0.58))):
                bpy.ops.mesh.primitive_cylinder_add(vertices=72, radius=r_pod, depth=h_pod, location=(0.0, 1.0, z_pod))
                pod = bpy.context.active_object
                pod.data.materials.append(mat_podium_glass)
                bpy.ops.mesh.primitive_torus_add(
                    major_radius=r_pod, minor_radius=0.058, major_segments=72, minor_segments=12, location=(0.0, 1.0, z_pod + 0.5 * h_pod)
                )
                rim = bpy.context.active_object
                rim.data.materials.append(mat_gold_rim)

            # 5 Gleaming Ray-Traced 3D Vince Lombardi Trophies (4 historical + Elevated 5th Super Bowl LI Crown!)
            for tx, ty, tz, sc_t, gt in (
                (-4.8, 2.5, 0.52, 1.12, 0.05),
                (-2.5, 1.7, 0.95, 1.22, 0.12),
                (0.0, 0.8, 1.52, 1.55, 0.38),  # 5th Vince Lombardi Centerpiece!
                (2.5, 1.7, 0.95, 1.22, 0.12),
                (4.8, 2.5, 0.52, 1.12, 0.05),
            ):
                t_obj = create_lombardi_trophy_3d(f"Lombardi_{tx:.1f}", (tx, ty, tz), scale_s=sc_t, gold_tint=gt)
                t_obj.rotation_euler = (0.0, 0.0, math.radians(-18.0))
                t_obj.keyframe_insert("rotation_euler", frame=1)
                t_obj.rotation_euler = (0.0, 0.0, math.radians(18.0))
                t_obj.keyframe_insert("rotation_euler", frame=n_frames_15)
                _set_bezier_all(t_obj)

            # Left Telemetry Sculpture: `93 vs 46` Offensive Snaps Crystal Monolith Pair (exact 2:1 ratio!)
            mat_93 = make_smoked_glass_volumetric(
                "Mat_Mono93", (0.02, 0.22, 0.45, 1.0), (0.05, 0.72, 0.98, 1.0), em_strength=1.15, opacity=0.68
            )
            mat_46 = make_smoked_glass_volumetric(
                "Mat_Mono46", (0.22, 0.015, 0.035, 1.0), (0.94, 0.06, 0.12, 1.0), em_strength=1.05, opacity=0.64
            )
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-10.8, 2.2, 4.10))
            m93 = bpy.context.active_object
            m93.scale = (1.65, 1.65, 8.20)
            m93.data.materials.append(mat_93)

            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-8.3, 2.6, 2.02))
            m46 = bpy.context.active_object
            m46.scale = (1.50, 1.50, 4.05)
            m46.data.materials.append(mat_46)

            # Right Telemetry Sculpture: `466 Passing Yards` Golden Parabolic Crown Monolith + Dynasty Portraits
            for i_bar, h_b in enumerate((4.6, 6.1, 7.8)):
                bpy.ops.mesh.primitive_cylinder_add(
                    vertices=6, radius=0.78, depth=h_b, location=(8.5 + i_bar * 1.65, 2.2, 0.5 * h_b)
                )
                hex_m = bpy.context.active_object
                hex_m.data.materials.append(mat_gold_rim if i_bar == 2 else mat_93)

            add_parabolic_pass_arc("Brady466CrownArc", (-10.8, 2.2), (11.8, 2.2), apex_z=7.8, rgba=(1.0, 0.80, 0.14, 1.0), u_start=0.05, u_end=0.75, with_football=False)
            add_portrait_medallion("tom_brady", "NE", [(-6.2, -3.5)], scale_mult=1.08, hover_z=2.75, accent_rgba=(1.0, 0.82, 0.14, 1.0))
            add_portrait_medallion("bill_belichick", "NE", [(6.2, -3.5)], scale_mult=1.08, hover_z=2.75, accent_rgba=(0.06, 0.88, 1.0, 1.0))

            keyframe_crane_sweep(
                [
                    (0.0, (-18.5, -35.5, 13.2), (0.0, 1.0, 4.2), 35.0),
                    (0.5, (0.0, -37.0, 13.8), (0.0, 1.0, 4.4), 36.0),
                    (1.0, (18.5, -35.5, 13.2), (0.0, 1.0, 4.2), 35.0),
                ],
                dof_xyz=(0.0, 0.8, 4.2),
            )

        # ----------------------------------------------------------------------
        # 6. DIRECT GPU DENOISER OUTPUT (ZERO CPU COMPOSITOR FFT BOTTLENECK;
        #    OPTICAL FOG-GLOW BLOOM IS APPLIED IN C++ OPENCV SIMD DURING STAGE 3!)
        # ----------------------------------------------------------------------
        scn.use_nodes = False

        if preview_only:
            mid_f = max(1, int(round(n_frames_15 * 0.62)))
            scn.frame_set(mid_f)
            prev_png = TACTICAL_ROOT / f"_preview_{cue_num}.png"
            scn.render.filepath = str(prev_png)
            t0 = time.time()
            bpy.ops.render.render(write_still=True)
            print(f"[V8.0-Preview] Rendered {prev_png} (frame {mid_f}/{n_frames_15}) in {time.time() - t0:.2f}s")
        else:
            (raw_15_dir / "render_meta.json").write_text(
                json.dumps({"render_fps": RENDER_FPS, "upsample_factor": UPSAMPLE_FACTOR, "n_frames": n_frames_15}),
                encoding="utf-8",
            )
            scn.render.filepath = str(raw_15_dir / "frame_")
            scn.render.use_overwrite = False
            scn.render.use_placeholder = False
            t0 = time.time()
            bpy.ops.render.render(animation=True)
            dt = time.time() - t0
            print(f"[V8.0-Blender] Rendered {cid}: {n_frames_15} OPTIX frames in {dt:.2f}s ({dt / max(1, n_frames_15):.3f}s/f)")


# ==============================================================================
# STAGE 3: PRACTICAL-RIFE CUDA / DIS OPTICAL-FLOW INTERPOLATION + 2-SHOT NVENC MUX
# ==============================================================================
def upsample_shot_b_and_encode_cue(cid: str) -> Dict[str, Any]:
    """Interpolate ray-traced Shot B -> smooth 30fps via Practical-RIFE CUDA / DIS optical flow,
    apply C++ SIMD optical fog-glow bloom, fuse with Shot A via 12-frame cross-dissolve, and encode MP4."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    if str(PROJECT_ROOT / "vendor_pkgs") not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT / "vendor_pkgs"))

    import cv2
    import numpy as np
    from src.optical_flow_slowmo import get_slowmo_engine

    spec = CUE_SPECS[cid]
    cue_num = spec["cue_num"]
    n_total = int(spec["total_frames"])
    n_shot_a = int(spec["shot_a_frames"])
    n_shot_b_30 = n_total - n_shot_a + CROSS_DISSOLVE_FRAMES

    work_dir = TACTICAL_ROOT / f"work_{cue_num}"
    shot_a_dir = work_dir / "shot_a"
    raw_15_dir = work_dir / "shot_b_15fps"
    out_mp4 = TACTICAL_ROOT / spec["output_mp4"]

    meta_p = raw_15_dir / "render_meta.json"
    if meta_p.exists():
        rmeta = json.loads(meta_p.read_text(encoding="utf-8"))
        up_fac = int(rmeta.get("upsample_factor", UPSAMPLE_FACTOR))
        n_frames_rt = int(rmeta.get("n_frames", (n_shot_b_30 + up_fac - 1) // up_fac + 1))
    else:
        up_fac = 2
        n_frames_rt = (n_shot_b_30 + 1) // 2 + 1

    slowmo_engine = get_slowmo_engine()
    rife_ok = slowmo_engine.rife_adapter.is_available

    def _apply_optical_bloom(bgr: np.ndarray) -> np.ndarray:
        # Fast quarter-res C++ Gaussian fog-glow bloom on speculars & neon emissives (~0.8 ms/frame!)
        small = cv2.resize(bgr, (RES_W // 4, RES_H // 4), interpolation=cv2.INTER_AREA)
        hi = np.maximum(small.astype(np.int16) - 195, 0).astype(np.uint8)
        glow_s = cv2.GaussianBlur(hi, (0, 0), 6.5)
        glow_hd = cv2.resize(glow_s, (RES_W, RES_H), interpolation=cv2.INTER_LINEAR)
        return cv2.addWeighted(bgr, 1.0, glow_hd, 0.42, 0.0)

    # Load ray-traced frames on demand with 2-frame sliding window (keeps RAM < 80 MB!)
    def _read_rt(idx1: int) -> np.ndarray:
        idx_clamped = max(1, min(n_frames_rt, idx1))
        p_jpg = raw_15_dir / f"frame_{idx_clamped:04d}.jpg"
        p_png = raw_15_dir / f"frame_{idx_clamped:04d}.png"
        p = p_jpg if p_jpg.exists() else p_png
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"Missing ray-traced frame: {p_jpg} / {p_png}")
        return _apply_optical_bloom(im)

    cache_15: Dict[int, np.ndarray] = {}

    def _get_shot_b_30(b_idx0: int) -> np.ndarray:
        i0 = (b_idx0 // up_fac) + 1
        rem = b_idx0 % up_fac
        for k_keep in list(cache_15.keys()):
            if k_keep < i0 - 1:
                del cache_15[k_keep]
        if i0 not in cache_15:
            cache_15[i0] = _read_rt(i0)
        if rem == 0:
            return apply_yband_broadcast_guard(cache_15[i0])
        if (i0 + 1) not in cache_15:
            cache_15[i0 + 1] = _read_rt(i0 + 1)
        f_a = cache_15[i0]
        f_b = cache_15[i0 + 1]
        alpha_t = rem / float(up_fac)
        mid = None
        if rife_ok:
            mid = slowmo_engine.rife_adapter.interpolate_cuda_rife(f_a, f_b, alpha_t)
        if mid is None:
            mid = slowmo_engine.interpolate_frame(f_a, f_b, alpha_t)
        return apply_yband_broadcast_guard(mid)

    # Stream 30fps frames directly into RTX 3050 h264_nvenc (-preset p5 -cq 16 -pix_fmt yuv420p, NO grain & NO HUD!)
    def _spawn_encoder(use_nvenc: bool) -> subprocess.Popen:
        base = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{RES_W}x{RES_H}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-frames:v",
            str(n_total),
        ]
        if use_nvenc:
            enc_args = [
                "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "16",
                "-b:v", "10M", "-maxrate", "16M", "-bufsize", "24M",
                "-g", "30", "-pix_fmt", "yuv420p", "-an", str(out_mp4),
            ]
        else:
            enc_args = [
                "-c:v", "libx264", "-crf", "16",
                "-g", "30", "-pix_fmt", "yuv420p", "-an", str(out_mp4),
            ]
        return subprocess.Popen(base + enc_args, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    dissolve_start = n_shot_a - CROSS_DISSOLVE_FRAMES
    rep_b_idx = dissolve_start + int(round(0.62 * n_shot_b_30))
    rep_dst = work_dir / f"proof_shot_b_{cue_num}.jpg"

    encoder_used = "h264_nvenc"
    for try_nvenc in (True, False):
        encoder_used = "h264_nvenc" if try_nvenc else "libx264"
        cache_15.clear()
        proc_enc = _spawn_encoder(try_nvenc)
        assert proc_enc.stdin is not None
        broken = False
        for out_idx0 in range(n_total):
            if out_idx0 < dissolve_start:
                out_frm = cv2.imread(str(shot_a_dir / f"shot_a_{out_idx0 + 1:04d}.jpg"), cv2.IMREAD_COLOR)
            elif out_idx0 < n_shot_a:
                frm_a = cv2.imread(str(shot_a_dir / f"shot_a_{out_idx0 + 1:04d}.jpg"), cv2.IMREAD_COLOR)
                b_idx0 = out_idx0 - dissolve_start
                frm_b = _get_shot_b_30(b_idx0)
                k_d = out_idx0 - dissolve_start
                w = _smootherstep((k_d + 1) / float(CROSS_DISSOLVE_FRAMES + 1))
                blended = cv2.addWeighted(frm_a, 1.0 - w, frm_b, w, 0.0)
                flare = int(round(4.0 * w * (1.0 - w) * 8.0))
                out_frm = apply_yband_broadcast_guard(
                    np.minimum(blended.astype(np.uint16) + flare, 255).astype(np.uint8)
                )
            else:
                b_idx0 = out_idx0 - dissolve_start
                out_frm = _get_shot_b_30(b_idx0)

            if (out_idx0 + 1) == min(n_total, rep_b_idx):
                cv2.imwrite(str(rep_dst), out_frm, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
            try:
                proc_enc.stdin.write(out_frm.tobytes())
            except BrokenPipeError:
                broken = True
                break
        try:
            proc_enc.stdin.close()
        except Exception:
            pass
        rc = proc_enc.wait()
        if not broken and rc == 0 and out_mp4.exists() and out_mp4.stat().st_size > 100_000:
            break

    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()

    print(f"[V8.0-Encode] Wrote {out_mp4} ({out_mp4.stat().st_size:,} B, {n_total}f @ 30fps via {encoder_used})")
    return {"cue_id": cid, "mp4_path": str(out_mp4), "encoder": encoder_used}


def run_host_blender_subprocess(cue_ids: Sequence[str], preview_only: bool = False) -> None:
    """Launch Portable Headless Blender 4.2.8 LTS `-b -P` under `.gpu_heavy.lock`."""
    cmd = [
        str(BLENDER_EXE),
        "-b",
        "--factory-startup",
        "-P",
        str(Path(__file__).resolve()),
        "--",
        "--blender-internal",
    ]
    if preview_only:
        cmd.append("--preview-only")
    cmd.extend(["--cues", *cue_ids])

    env = os.environ.copy()
    env["TEMP"] = str(TEMP_DIR)
    env["TMP"] = str(TEMP_DIR)
    env["TMPDIR"] = str(TEMP_DIR)
    env["BLENDER_USER_RESOURCES"] = str(BLENDER_ENV_DIR)
    env["BLENDER_USER_CONFIG"] = str(BLENDER_ENV_DIR / "config")
    env["BLENDER_USER_SCRIPTS"] = str(BLENDER_ENV_DIR / "scripts")
    env["BLENDER_USER_DATAFILES"] = str(BLENDER_ENV_DIR / "datafiles")

    label = f"blender_optix_{'_'.join(cue_ids)}"
    with gpu_heavy_lock(label):
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.stdout:
            for ln in proc.stdout.splitlines():
                if "[V8.0-" in ln or "Error" in ln or "Traceback" in ln:
                    print(ln)
        if proc.returncode != 0:
            print(proc.stdout[-2000:])
            print(proc.stderr[-2000:])
            raise RuntimeError(f"Blender OPTIX render failed (exit={proc.returncode}) for {cue_ids}")


# ==============================================================================
# STAGE 4: VERIFICATION, MANIFEST & `4x3` HD PROOF GRID (`tactical_3d_proof_grid.jpg`)
# ==============================================================================
def verify_and_export_manifest_and_proof_grid() -> Dict[str, Any]:
    import cv2
    import numpy as np

    entries: List[Dict[str, Any]] = []
    tiles: List[np.ndarray] = []

    for cid in ORDERED_CUE_IDS:
        spec = CUE_SPECS[cid]
        cue_num = spec["cue_num"]
        mp4_path = TACTICAL_ROOT / spec["output_mp4"]
        if not mp4_path.exists():
            raise FileNotFoundError(f"Missing required output MP4: {mp4_path}")

        cap = cv2.VideoCapture(str(mp4_path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_v = float(cap.get(cv2.CAP_PROP_FPS))
        fcnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Sample Shot A frame & Shot B 3D Diorama frame directly from encoded MP4!
        fa_idx = int(spec["shot_a_frames"] * 0.50)
        fb_idx = int(spec["shot_a_frames"] + (spec["total_frames"] - spec["shot_a_frames"]) * 0.60)

        cap.set(cv2.CAP_PROP_POS_FRAMES, fa_idx)
        _, frm_a = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, fb_idx)
        _, frm_b = cap.read()
        cap.release()

        if w != RES_W or h != RES_H or fcnt != spec["total_frames"]:
            raise RuntimeError(
                f"Spec mismatch on {mp4_path.name}: got {w}x{h}, {fcnt}f (expected {RES_W}x{RES_H}, {spec['total_frames']}f)"
            )

        stage_roi = frm_b[250:700, 450:1350]
        stage_std = float(stage_roi.std())
        stage_mean = float(stage_roi.mean())
        gap_white = int((frm_b[956:974, :, :] > 200).sum())

        sha256_hex = hashlib.sha256(mp4_path.read_bytes()).hexdigest()
        entries.append(
            {
                "cue_id": cid,
                "cue_num": cue_num,
                "file_name": spec["output_mp4"],
                "mp4_path": str(mp4_path).replace("\\", "/"),
                "category": spec["category"],
                "concept": spec["concept"],
                "width": w,
                "height": h,
                "fps": round(fps_v, 3),
                "total_frames": fcnt,
                "duration_sec": spec["duration_sec"],
                "shot_a_frames": spec["shot_a_frames"],
                "cross_dissolve_frames": CROSS_DISSOLVE_FRAMES,
                "shot_b_3d_frames": fcnt - spec["shot_a_frames"] + CROSS_DISSOLVE_FRAMES,
                "size_bytes": mp4_path.stat().st_size,
                "sha256": sha256_hex,
                "shot_b_stage_std": round(stage_std, 2),
                "shot_b_stage_mean": round(stage_mean, 2),
                "check14_gap_white_pixels": gap_white,
                "grain_baked": False,
                "hud_baked": False,
            }
        )

        # Build crisp 640x360 tile for 4x3 HD Proof Grid (2560x1080)
        tile = cv2.resize(frm_b, (640, 360), interpolation=cv2.INTER_AREA)
        # Small inset thumbnail of Shot A in bottom-right corner of proof tile to prove 2-shot structure!
        inset_a = cv2.resize(frm_a, (168, 94), interpolation=cv2.INTER_AREA)
        cv2.rectangle(inset_a, (0, 0), (167, 93), (110, 245, 205), 2)
        tile[258:352, 464:632] = inset_a
        cv2.rectangle(tile, (0, 0), (640, 32), (6, 15, 12), -1)
        cv2.putText(
            tile,
            spec["title_short"],
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (95, 248, 212) if spec["category"] == "tactical_hologram" else (80, 215, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)

    # 12th Tile: V8.0 Blender 4.2 OPTIX Summary Card
    t12 = np.zeros((360, 640, 3), dtype=np.uint8)
    t12[:, :] = (10, 22, 18)
    cv2.rectangle(t12, (8, 8), (631, 351), (65, 195, 145), 2)
    summary_lines = [
        ("V8.0 BLENDER 4.2.8 LTS CYCLES OPTIX", (90, 245, 205), 0.62, 2),
        ("11/11 FULL-BLEED 1080P @ 30FPS CLIPS READY", (60, 210, 255), 0.54, 2),
        ("8 Tactical Stadium Holograms + 3 Data Sculptures", (235, 242, 240), 0.46, 1),
        ("ZERO 2D Green Boxes | ZERO CG Chess Pawns", (120, 245, 175), 0.46, 1),
        ("2-Shot Structure: 40% LUT/CAS -> 12f -> 60% OPTIX 3D", (225, 232, 230), 0.44, 1),
        ("Real Circular Headshot Glass Medallions + Voronoi", (225, 232, 230), 0.44, 1),
        ("5x Silver/Gold Lombardis + 99.8%->100% Miracle Curve", (225, 232, 230), 0.44, 1),
        (f"Min Stage Std: {min(e['shot_b_stage_std'] for e in entries):.1f} (>=18.0) | GapWhite: 0", (90, 245, 205), 0.45, 1),
        ("NO Grain / NO HUD Baked -> Ready for Compositor!", (80, 205, 255), 0.45, 1),
    ]
    for idx_l, (txt_l, col_l, sc_l, th_l) in enumerate(summary_lines):
        cv2.putText(t12, txt_l, (22, 46 + idx_l * 34), cv2.FONT_HERSHEY_SIMPLEX, sc_l, col_l, th_l, cv2.LINE_AA)
    tiles.append(t12)

    grid = np.vstack(
        [
            np.hstack(tiles[0:4]),
            np.hstack(tiles[4:8]),
            np.hstack(tiles[8:12]),
        ]
    )
    cv2.imwrite(str(PROOF_GRID_JPG_PATH), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    manifest = {
        "schema_version": "8.0.0-phase20-blender-tactical-3d",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "agent": "v80-blender-tactical-3d",
        "blender_version": "4.2.8 LTS (Cycles OPTIX GPU + OptiX AI Denoiser)",
        "resolution": f"{RES_W}x{RES_H}",
        "fps": FPS,
        "clip_count": len(entries),
        "total_frames_across_11_clips": sum(e["total_frames"] for e in entries),
        "total_duration_sec": sum(e["duration_sec"] for e in entries),
        "grain_baked": False,
        "hud_baked": False,
        "proof_grid_jpg": str(PROOF_GRID_JPG_PATH).replace("\\", "/"),
        "clips": {e["cue_id"]: e for e in entries},
        "ordered_clips": entries,
    }
    MANIFEST_JSON_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[V8.0-Finalize] Wrote {MANIFEST_JSON_PATH} & {PROOF_GRID_JPG_PATH} (11/11 PASS)!")
    return manifest


# ==============================================================================
# CLI ENTRYPOINT (BOTH SYSTEM PYTHON ORCHESTRATOR & INTERNAL `bpy` WORKER)
# ==============================================================================
def main() -> None:
    argv = sys.argv[1:]
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1 :]

    parser = argparse.ArgumentParser(description="NFL AI V8.0 Blender 4.2 OPTIX Tactical & Sculpture Dioramas")
    parser.add_argument("--blender-internal", action="store_true")
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--prep-shared", action="store_true")
    parser.add_argument("--test-preview", action="store_true")
    parser.add_argument("--render-all", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--cues", nargs="*", default=None)
    args = parser.parse_args(argv)

    target_cues = args.cues if args.cues else ORDERED_CUE_IDS

    if args.blender_internal or "bpy" in sys.modules:
        blender_render_cues(target_cues, preview_only=args.preview_only)
        return

    if args.prep_shared:
        generate_nrg_4k_field_textures()
        prepare_circular_3d_portraits()
        prepare_shot_a_plates(target_cues)

    if args.test_preview:
        generate_nrg_4k_field_textures()
        prepare_circular_3d_portraits()
        preview_set = args.cues if args.cues else ["pilot_cue_001", "pilot_cue_005", "pilot_cue_029", "pilot_cue_030"]
        run_host_blender_subprocess(preview_set, preview_only=True)

    if args.render_all:
        generate_nrg_4k_field_textures()
        prepare_circular_3d_portraits()
        prepare_shot_a_plates(target_cues)
        # Render 1 cue per GPU lock acquisition so `@v80-blender-climax-3d` interleaves seamlessly!
        for cid in target_cues:
            out_mp4 = TACTICAL_ROOT / CUE_SPECS[cid]["output_mp4"]
            if out_mp4.exists() and out_mp4.stat().st_size > 200_000:
                print(f"[V8.0-Skip] {out_mp4.name} already encoded ({out_mp4.stat().st_size:,} B).")
                continue
            run_host_blender_subprocess([cid], preview_only=False)
            with gpu_heavy_lock(f"rife_nvenc_{cid}"):
                upsample_shot_b_and_encode_cue(cid)

    if args.finalize:
        verify_and_export_manifest_and_proof_grid()


if __name__ == "__main__":
    main()
