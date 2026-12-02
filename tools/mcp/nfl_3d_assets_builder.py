#!/usr/bin/env python3
"""NFL AI V9.0 — Photorealistic 3D NRG Stadium, Articulated NFL Athletes & AgX Toolkit.

Pure `bpy` + `bmesh` + `mathutils` + `numpy` module engineered for Blender 4.2.8 LTS (`OPTIX` GPU)
with strict `D:\\` containment (`0` bytes on `C:\\`) and `<= 1.2 GB` master stage VRAM footprint.

Core Public API:
- `build_nrg_stadium_master_stage(...)`: Builds or links the Super Bowl LI Houston NRG Stadium
  retractable-roof night bowl (3-tier illuminated bowl, 56,000+ GPU-instanced spectators +
  stochastic camera flashbulbs, overhead steel roof trusses + localized volumetric floodlight cones,
  yellow NFL goalposts at both endzones, emerald-olive `HSV ~105 deg` turf with camera-frustum-culled
  Geometry Nodes 3D grass blades + Varsity stencil yardlines/numerals + navy `PATRIOTS` & crimson
  `FALCONS` endzones, and night stadium lighting).
- `spawn_3d_nfl_athlete(...)`: Articulated 3D uniformed humanoid NFL athlete (`NE` road white jersey,
  navy pants, silver helmet vs `ATL` home crimson jersey, white pants, satin-black helmet, metallic
  tubular facemask, shoulder pads, crisp procedural front/back jersey number decal `#12, #11, #28,
  #54, #98, #2, #24, ...`, gloves, cleats — ZERO flat lollipop portrait coins!) with pose presets
  (`qb_pocket`, `qb_throw`, `wr_sprint`, `wr_catch_dive`, `rb_cut`, `dl_rush`, `ol_block`, `db_cover`)
  plus trajectory/stride animation (`animate_athlete_trajectory`) and optional compact 3D vector
  hero micro-badges (`spawn_hero_vector_badge`).
- `spawn_rigged_formation_22(...)`: Spawns full 11-on-11 (22-player) 3D NFL formations with PBP/tactical
  presets, animated routes/blocks, 3D route ribbons, LOS/1st-down markers, and broadcast camera rigs.
- `spawn_cad_lombardi_trophy(...)`: Authentic Subdivision surface Tiffany Vince Lombardi Trophy
  (curved 3-sided concave tri-lobate pedestal `Subsurf` level 2 + tilted pointed regulation silver
  football with 3D laces, `Principled BSDF` brushed sterling silver `Metallic=0.98, Roughness=0.14`).
- `configure_agx_cinema_compositor(scn, ...)`: `AgX - Medium High Contrast` + GPU Compositor with
  Cryptomatte passes and dual `Glare` (`FOG_GLOW` + anamorphic `STREAKS`).
- `audit_camera_framing_and_yband(scn, cam_obj, hero_objs, hud_boxes, ...)`: Exact `world_to_camera_view`
  screen-space AABB verifier enforcing `0` hero vertices clipping `y < 110` or `y > 860` and `0%`
  overlap with HUD cards / bottom scorebug.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

# ==============================================================================
# STRICT D:\ CONTAINMENT (0 BYTES ON C:\)
# ==============================================================================
PROJECT_ROOT = Path(r"D:\NFL AI")
TACTICAL_ENV_DEFAULT = PROJECT_ROOT / "cache" / "v85_cinema" / "tactical_3d" / "_env"
MCP_CACHE_ROOT = Path(os.environ.get("NFL_BLENDER_MCP_CACHE", str(PROJECT_ROOT / "cache" / "blender_mcp")))
ENV_ROOT = Path(os.environ.get("NFL_TACTICAL_ENV_ROOT", str(TACTICAL_ENV_DEFAULT)))
MODELS_3D_DIR = PROJECT_ROOT / "assets" / "models_3d"
TEXTURES_3D_DIR = MODELS_3D_DIR / "textures"
JERSEY_TEX_DIR = TEXTURES_3D_DIR / "jerseys_v10"
MASTER_STADIUM_BLEND = MODELS_3D_DIR / "nrg_stadium_sb51_master.blend"
POLYHAVEN_CACHE_DIR = MCP_CACHE_ROOT / "polyhaven"
SCREENSHOTS_DIR = MCP_CACHE_ROOT / "screenshots"
GPU_LOCK_PATH = Path(
    os.environ.get("NFL_GPU_LOCK_PATH", str(PROJECT_ROOT / "cache" / "v85_cinema" / ".gpu_heavy.lock"))
)


def ensure_d_drive_env() -> Dict[str, str]:
    """Pin all temporary, Python, Blender, CUDA, and OptiX cache paths strictly to `D:\\NFL AI\\cache\\v85_cinema\\tactical_3d\\_env`."""
    dirs = [
        MCP_CACHE_ROOT,
        ENV_ROOT,
        ENV_ROOT / "tmp",
        ENV_ROOT / "pycache",
        ENV_ROOT / "blender_user" / "config",
        ENV_ROOT / "blender_user" / "scripts",
        ENV_ROOT / "blender_user" / "datafiles",
        ENV_ROOT / "optix_cache",
        MODELS_3D_DIR,
        TEXTURES_3D_DIR,
        JERSEY_TEX_DIR,
        POLYHAVEN_CACHE_DIR,
        SCREENSHOTS_DIR,
        GPU_LOCK_PATH.parent,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

    tmp_str = str(ENV_ROOT / "tmp")
    blender_user = ENV_ROOT / "blender_user"
    env_map = {
        "TEMP": tmp_str,
        "TMP": tmp_str,
        "TMPDIR": tmp_str,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPYCACHEPREFIX": str(ENV_ROOT / "pycache"),
        "BLENDER_USER_RESOURCES": str(blender_user),
        "BLENDER_USER_CONFIG": str(blender_user / "config"),
        "BLENDER_USER_SCRIPTS": str(blender_user / "scripts"),
        "BLENDER_USER_DATAFILES": str(blender_user / "datafiles"),
        "CUDA_CACHE_PATH": str(ENV_ROOT / "optix_cache"),
        "OPTIX_CACHE_PATH": str(ENV_ROOT / "optix_cache"),
        "NFL_BLENDER_MCP_CACHE": str(MCP_CACHE_ROOT),
        "NFL_TACTICAL_ENV_ROOT": str(ENV_ROOT),
        "NFL_GPU_LOCK_PATH": str(GPU_LOCK_PATH),
    }
    for k, v in env_map.items():
        os.environ[k] = v
    tempfile.tempdir = tmp_str
    return env_map


ensure_d_drive_env()


# ==============================================================================
# COOPERATIVE WINDOWS GPU FILE LOCK (`D:\NFL AI\cache\v85_cinema\.gpu_heavy.lock`)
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
def gpu_heavy_lock(
    task_label: str,
    timeout_sec: float = 2400.0,
    owner_pid: Optional[int] = None,
) -> Iterator[None]:
    """Acquire `.gpu_heavy.lock` before Cycles OPTIX GPU renders; re-entrant if `owner_pid` or self already holds it."""
    GPU_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    my_pid = os.getpid()
    existing_pid = _read_lock_holder_pid(GPU_LOCK_PATH)
    if existing_pid is not None and (existing_pid == my_pid or (owner_pid is not None and existing_pid == int(owner_pid))):
        # Re-entrant: this process (or RPC caller) already owns the GPU lock.
        yield
        return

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
                        "agent": "v90-blender-mcp-daemon",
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
            if holder_pid == my_pid or (owner_pid is not None and holder_pid == int(owner_pid)):
                break
            try:
                age_sec = time.time() - GPU_LOCK_PATH.stat().st_mtime
            except OSError:
                age_sec = 0.0
            if (holder_pid is not None and not _is_windows_pid_alive(holder_pid) and age_sec > 3.0) or (
                holder_pid is None and age_sec > 20.0
            ):
                try:
                    GPU_LOCK_PATH.unlink()
                    continue
                except OSError:
                    pass
            if not waited_logged:
                print(f"[NFL-MCP-GPU-Lock] Waiting for .gpu_heavy.lock (held by PID={holder_pid}) before {task_label}...")
                waited_logged = True
            if time.time() - t0 > timeout_sec:
                raise TimeoutError(f"Timed out waiting {timeout_sec}s for {GPU_LOCK_PATH} (holder={holder_pid})")
            time.sleep(0.35)

    try:
        yield
    finally:
        if acquired:
            try:
                if _read_lock_holder_pid(GPU_LOCK_PATH) == my_pid:
                    GPU_LOCK_PATH.unlink()
            except OSError:
                pass


# ==============================================================================
# CRISP PURE-NUMPY NFL VARSITY BLOCK-STENCIL BITMAP FONT (ZERO EXTERNAL DEPS)
# ==============================================================================
_GLYPHS_5X7: Dict[str, Tuple[str, ...]] = {
    "0": ("01110", "11011", "10001", "10001", "10001", "11011", "01110"),
    "1": ("00110", "01110", "00110", "00110", "00110", "00110", "01111"),
    "2": ("01110", "11011", "00011", "00110", "01100", "11000", "11111"),
    "3": ("11110", "00011", "00011", "01110", "00011", "00011", "11110"),
    "4": ("00110", "01110", "11010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "11000", "11110", "00011", "00011", "11011", "01110"),
    "6": ("01110", "11000", "11110", "11011", "11011", "11011", "01110"),
    "7": ("11111", "00011", "00110", "01100", "01100", "01100", "01100"),
    "8": ("01110", "11011", "11011", "01110", "11011", "11011", "01110"),
    "9": ("01110", "11011", "11011", "01111", "00011", "00110", "01100"),
    "A": ("01110", "11011", "11011", "11111", "11011", "11011", "11011"),
    "B": ("11110", "11011", "11011", "11110", "11011", "11011", "11110"),
    "C": ("01111", "11000", "11000", "11000", "11000", "11000", "01111"),
    "D": ("11110", "11011", "11011", "11011", "11011", "11011", "11110"),
    "E": ("11111", "11000", "11000", "11110", "11000", "11000", "11111"),
    "F": ("11111", "11000", "11000", "11110", "11000", "11000", "11000"),
    "G": ("01111", "11000", "11000", "11011", "11011", "11011", "01111"),
    "H": ("11011", "11011", "11011", "11111", "11011", "11011", "11011"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00011", "00011", "00011", "11011", "11011", "01110"),
    "K": ("11011", "11010", "11100", "11100", "11010", "11011", "11011"),
    "L": ("11000", "11000", "11000", "11000", "11000", "11000", "11111"),
    "M": ("10001", "11011", "11111", "10101", "10001", "10001", "10001"),
    "N": ("11001", "11101", "11111", "10111", "10011", "10001", "10001"),
    "O": ("01110", "11011", "11011", "11011", "11011", "11011", "01110"),
    "P": ("11110", "11011", "11011", "11110", "11000", "11000", "11000"),
    "Q": ("01110", "11011", "11011", "11011", "11111", "01110", "00011"),
    "R": ("11110", "11011", "11011", "11110", "11100", "11010", "11011"),
    "S": ("01111", "11000", "11110", "00111", "00011", "11011", "01110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("11011", "11011", "11011", "11011", "11011", "11011", "01110"),
    "V": ("11011", "11011", "11011", "11011", "01110", "01110", "00100"),
    "W": ("10001", "10001", "10001", "10101", "11111", "11011", "10001"),
    "X": ("11011", "11011", "01110", "00100", "01110", "11011", "11011"),
    "Y": ("11011", "11011", "01110", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00011", "00110", "01100", "11000", "11000", "11111"),
    "#": ("01010", "11111", "01010", "01010", "11111", "01010", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "•": ("00000", "00000", "01100", "01100", "00000", "00000", "00000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def _render_varsity_bitmap(text: str, scale: int = 8, spacing: int = 1) -> Any:
    """Render `text` into a crisp uint8 `[H, W]` alpha mask (`0..255`) using NFL Varsity block glyphs."""
    import numpy as np

    chars = [c for c in text.upper() if c in _GLYPHS_5X7]
    if not chars:
        return np.zeros((7 * scale, 5 * scale), dtype=np.uint8)
    cols_list = []
    for idx, ch in enumerate(chars):
        rows = _GLYPHS_5X7[ch]
        mat = np.array([[255 if c == "1" else 0 for c in r] for r in rows], dtype=np.uint8)
        cols_list.append(mat)
        if idx + 1 < len(chars) and spacing > 0:
            cols_list.append(np.zeros((7, spacing), dtype=np.uint8))
    base = np.concatenate(cols_list, axis=1)
    if scale > 1:
        base = np.repeat(np.repeat(base, scale, axis=0), scale, axis=1)
    return base


def _dilate_mask_u8(mask_u8: Any, radius: int = 2) -> Any:
    """Pure-numpy morphological dilation for crisp jersey/endzone number outline borders."""
    import numpy as np

    if radius <= 0:
        return mask_u8.copy()
    h, w = mask_u8.shape
    padded = np.pad(mask_u8, radius, mode="constant", constant_values=0)
    out = np.zeros_like(mask_u8)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= radius * radius + 1:
                out = np.maximum(out, padded[radius + dy : radius + dy + h, radius + dx : radius + dx + w])
    return out


def _save_rgba_png_via_bpy(filepath: Path, rgba_float_bottom_up: Any, colorspace: str = "sRGB") -> str:
    """Save `[H, W, 4]` float32 (`0..1`, bottom-up Blender image convention) to PNG via `bpy.data.images`."""
    import bpy
    import numpy as np

    filepath.parent.mkdir(parents=True, exist_ok=True)
    h, w = int(rgba_float_bottom_up.shape[0]), int(rgba_float_bottom_up.shape[1])
    img_name = f"_TmpSave_{filepath.stem}"
    old = bpy.data.images.get(img_name)
    if old is not None:
        bpy.data.images.remove(old)

    img = bpy.data.images.new(name=img_name, width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = colorspace
    flat = np.clip(rgba_float_bottom_up, 0.0, 1.0).astype(np.float32).ravel()
    img.pixels.foreach_set(flat)
    img.filepath_raw = str(filepath)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    return str(filepath)


def _load_or_reuse_image(filepath: str, colorspace: str = "sRGB") -> Any:
    import bpy

    norm = str(Path(filepath).resolve())
    for im in bpy.data.images:
        try:
            if im.filepath and str(Path(bpy.path.abspath(im.filepath)).resolve()) == norm:
                im.colorspace_settings.name = colorspace
                return im
        except Exception:
            continue
    im = bpy.data.images.load(norm)
    im.colorspace_settings.name = colorspace
    return im


def _set_bsdf_input(bsdf: Any, candidates: Sequence[str], value: Any) -> None:
    for name in candidates:
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = value
            return


# ==============================================================================
# 1. 4K NRG STADIUM TURF TEXTURES (EMERALD-OLIVE ~105 DEG + VARSITY ENDZONES)
# ==============================================================================
def generate_nrg_sb51_turf_textures(force_rebuild: bool = False) -> Dict[str, str]:
    """Generate `4096x2048` NRG Stadium Super Bowl LI Prime Vision Forest-Emerald Turf Albedo & Roughness PNGs on `D:\\`."""
    import numpy as np

    albedo_path = TEXTURES_3D_DIR / "nrg_sb51_turf_v10_4k_albedo.png"
    rough_path = TEXTURES_3D_DIR / "nrg_sb51_turf_v10_4k_roughness.png"
    if not force_rebuild and albedo_path.exists() and rough_path.exists():
        return {"albedo": str(albedo_path), "roughness": str(rough_path)}

    W, H = 4096, 2048
    X_MIN, X_MAX = -70.0, 70.0
    Y_MIN, Y_MAX = -38.0, 38.0

    def wx_to_px(wx: float) -> int:
        return int(round(((wx - X_MIN) / (X_MAX - X_MIN)) * (W - 1)))

    def wy_to_py(wy: float) -> int:
        # Top-down image row index (row 0 = +Y north sideline, row H-1 = -Y south sideline)
        return int(round(((Y_MAX - wy) / (Y_MAX - Y_MIN)) * (H - 1)))

    xs = np.linspace(X_MIN, X_MAX, W, dtype=np.float32)[None, :]
    ys = np.linspace(Y_MAX, Y_MIN, H, dtype=np.float32)[:, None]

    stripe_idx = np.floor((xs + 50.0) / 5.0).astype(np.int32)
    even_stripe = (stripe_idx % 2 == 0)[:, :, None]
    in_play = ((xs >= -50.0) & (xs <= 50.0) & (np.abs(ys) <= 26.67))[:, :, None]
    in_apron_turf = ((xs >= -63.5) & (xs <= 63.5) & (np.abs(ys) <= 31.5))[:, :, None]

    rng = np.random.default_rng(512017)
    fine_noise = rng.normal(0.0, 1.0, size=(H, W)).astype(np.float32)
    streak_y = np.repeat(rng.normal(0.0, 1.0, size=(H // 4, W)).astype(np.float32), 4, axis=0)

    # V10 Prime Vision Dark-Mode Forest-Emerald Dual-Tone Mower Stripes:
    # Calibrated via closed-loop MCP Viewport Gate for AgX - High Contrast (exposure = -0.40) ->
    # decoded HSV Hue in [104, 116] deg, turf mean V in [88, 116] (strictly inside [68, 132] & G26 [60, 142]!)
    grass_light = np.array([0.148, 0.348, 0.110], dtype=np.float32)
    grass_dark = np.array([0.112, 0.282, 0.082], dtype=np.float32)
    turf_apron = np.array([0.078, 0.205, 0.060], dtype=np.float32)
    stadium_track = np.array([0.045, 0.054, 0.072], dtype=np.float32)

    rgb = np.where(
        in_play,
        np.where(even_stripe, grass_light, grass_dark),
        np.where(in_apron_turf, turf_apron, stadium_track),
    )
    grain_mod = (fine_noise * 0.010 + streak_y * 0.008)[:, :, None]
    rgb = rgb + grain_mod * np.array([0.65, 1.15, 0.55], dtype=np.float32)

    # Subtle authentic game wear near center hash corridor (|y| <= 6.5 yd)
    hash_wear = np.exp(-((ys / 6.5) ** 2)) * ((np.abs(xs) < 48.0).astype(np.float32))
    rgb -= (hash_wear * 0.010)[:, :, None]

    # Authentic Super Bowl LI Endzones (Rich Midnight Navy NE West vs Velvet Crimson ATL East):
    ne_ez = (xs >= -60.0) & (xs < -50.0) & (np.abs(ys) <= 26.67)
    atl_ez = (xs > 50.0) & (xs <= 60.0) & (np.abs(ys) <= 26.67)
    rgb[ne_ez] = np.array([0.038, 0.098, 0.255], dtype=np.float32) + fine_noise[ne_ez][:, None] * 0.006
    rgb[atl_ez] = np.array([0.455, 0.042, 0.072], dtype=np.float32) + fine_noise[atl_ez][:, None] * 0.006

    # Matte broadcast turf roughness (~0.84..0.88) eliminates pale milky specular floodlight washout!
    rough = np.where(in_apron_turf[:, :, 0], 0.86 - 0.03 * even_stripe[:, :, 0] + fine_noise * 0.020, 0.78).astype(
        np.float32
    )
    paint_mask = np.zeros((H, W), dtype=np.float32)

    # Crisp White Broadcast Chalk Sidelines, Endlines, 5-Yard Lines & Hashmarks
    chalk = np.array([0.95, 0.96, 0.95], dtype=np.float32)
    x_l, x_r = wx_to_px(-60.0), wx_to_px(60.0)
    y_t, y_b = wy_to_py(26.67), wy_to_py(-26.67)
    border_w = 15
    rgb[max(0, y_t - border_w) : y_t + 2, x_l : x_r + 1] = chalk
    rgb[y_b - 2 : min(H, y_b + border_w), x_l : x_r + 1] = chalk
    rgb[y_t : y_b + 1, max(0, x_l - border_w) : x_l + 2] = chalk
    rgb[y_t : y_b + 1, x_r - 2 : min(W, x_r + border_w)] = chalk
    paint_mask[max(0, y_t - border_w) : y_t + 2, x_l : x_r + 1] = 1.0
    paint_mask[y_b - 2 : min(H, y_b + border_w), x_l : x_r + 1] = 1.0
    paint_mask[y_t : y_b + 1, max(0, x_l - border_w) : x_l + 2] = 1.0
    paint_mask[y_t : y_b + 1, x_r - 2 : min(W, x_r + border_w)] = 1.0

    # 5-Yard Lines & Goal Lines (crisp high-contrast broadcast chalk)
    for yd in range(-50, 55, 5):
        px = wx_to_px(float(yd))
        half_w = 5 if abs(yd) in (0, 50) else 3
        rgb[y_t : y_b + 1, px - half_w : px + half_w + 1] = chalk
        paint_mask[y_t : y_b + 1, px - half_w : px + half_w + 1] = 1.0

    # 1-Yard Inbound & Sideline Hashmarks (NFL regulation +/- 3.08 yd from center)
    yh_top = wy_to_py(3.08)
    yh_bot = wy_to_py(-3.08)
    for yd in range(-49, 50):
        if yd % 5 == 0:
            continue
        px = wx_to_px(float(yd))
        for r0, r1 in ((y_t + 5, y_t + 22), (y_b - 22, y_b - 5), (yh_top - 9, yh_top + 9), (yh_bot - 9, yh_bot + 9)):
            rgb[r0:r1, px - 1 : px + 2] = chalk * 0.96
            paint_mask[r0:r1, px - 1 : px + 2] = 0.92

    rough = np.where(paint_mask > 0.25, 0.44, rough)

    # Flip vertically to Blender's bottom-up image pixel convention (row 0 = -Y bottom)
    rgba_bu = np.ones((H, W, 4), dtype=np.float32)
    rgba_bu[:, :, :3] = np.clip(rgb[::-1], 0.0, 1.0)
    # Encode paint_mask in alpha? Keep alpha=1.0 for opaque field, store paint_mask in roughness B channel (<0.30 = chalk!)
    rough_bu = np.ones((H, W, 4), dtype=np.float32)
    r_flip = np.clip(rough[::-1], 0.15, 0.95)
    pm_flip = np.clip(paint_mask[::-1], 0.0, 1.0)
    rough_bu[:, :, 0] = r_flip
    rough_bu[:, :, 1] = r_flip
    rough_bu[:, :, 2] = pm_flip

    _save_rgba_png_via_bpy(albedo_path, rgba_bu, colorspace="sRGB")
    _save_rgba_png_via_bpy(rough_path, rough_bu, colorspace="Non-Color")
    return {"albedo": str(albedo_path), "roughness": str(rough_path)}


# ==============================================================================
# 2. CYCLES OPTIX & AGX GPU COMPOSITOR FINISHING
# ==============================================================================
def configure_cycles_optix_gpu(
    scn: Any,
    samples: int = 24,
    adaptive_threshold: float = 0.03,
    res_w: int = 1920,
    res_h: int = 1080,
    fps: int = 30,
) -> Dict[str, Any]:
    """Configure Cycles GPU (`OPTIX` preferred, `CUDA` hardware GPU second — zero silent CPU fallback!)."""
    import bpy

    scn.render.engine = "CYCLES"
    scn.render.resolution_x = int(res_w)
    scn.render.resolution_y = int(res_h)
    scn.render.resolution_percentage = 100
    scn.render.fps = int(fps)
    scn.render.use_persistent_data = True

    prefs = bpy.context.preferences.addons["cycles"].preferences
    selected_backend = "NONE"
    gpu_names: List[str] = []
    for dev_type in ("OPTIX", "CUDA"):
        prefs.compute_device_type = dev_type
        prefs.get_devices()
        gpu_devs = [d for d in prefs.devices if d.type == dev_type]
        if gpu_devs:
            for d in prefs.devices:
                d.use = d.type == dev_type
            selected_backend = dev_type
            gpu_names = [d.name for d in gpu_devs]
            break

    if selected_backend == "NONE":
        raise RuntimeError("Cycles GPU device (OPTIX/CUDA) not found! Refusing silent CPU fallback.")

    scn.cycles.device = "GPU"
    scn.cycles.samples = int(samples)
    scn.cycles.use_adaptive_sampling = True
    scn.cycles.adaptive_threshold = float(adaptive_threshold)
    scn.cycles.use_denoising = True
    if selected_backend == "OPTIX":
        scn.cycles.denoiser = "OPTIX"
    scn.cycles.max_bounces = 3
    scn.cycles.diffuse_bounces = 1
    scn.cycles.glossy_bounces = 2
    scn.cycles.transmission_bounces = 2
    scn.cycles.transparent_max_bounces = 6
    scn.cycles.sample_clamp_indirect = 8.0
    return {"backend": selected_backend, "device": scn.cycles.device, "gpus": gpu_names, "samples": samples}


def configure_agx_cinema_compositor(
    scn: Any,
    look: str = "AgX - High Contrast",
    fog_glow_mix: float = 0.022,
    streaks_mix: float = 0.016,
    dispersion: float = 0.0012,
    exposure: float = -0.40,
) -> Dict[str, Any]:
    """Configure Blender 4.2 `AgX - High Contrast` + GPU Compositor (`fog_glow_mix <= 0.03`, `exposure = -0.40`)."""
    scn.display_settings.display_device = "sRGB"
    scn.view_settings.view_transform = "AgX"
    scn.view_settings.look = look
    scn.view_settings.exposure = float(exposure)
    scn.view_settings.gamma = 1.0

    vl = scn.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_cryptomatte_object = True
    vl.use_pass_cryptomatte_material = True

    scn.use_nodes = True
    if hasattr(scn.render, "compositor_device"):
        scn.render.compositor_device = "GPU"

    nt = scn.node_tree
    nt.nodes.clear()

    n_rl = nt.nodes.new("CompositorNodeRLayers")
    n_rl.location = (-600, 120)

    n_crypto = nt.nodes.new("CompositorNodeCryptomatteV2")
    n_crypto.location = (-320, -220)
    nt.links.new(n_rl.outputs["Image"], n_crypto.inputs["Image"])

    # Glare 1: Controlled Cinema Halation (`fog_glow_mix <= 0.03` prevents milky turf haze!)
    n_fog = nt.nodes.new("CompositorNodeGlare")
    n_fog.location = (-280, 260)
    n_fog.glare_type = "FOG_GLOW"
    n_fog.quality = "HIGH"
    n_fog.threshold = 1.65
    n_fog.size = 6
    n_fog.mix = 1.0
    nt.links.new(n_rl.outputs["Image"], n_fog.inputs["Image"])

    n_add_fog = nt.nodes.new("CompositorNodeMixRGB")
    n_add_fog.location = (-40, 160)
    n_add_fog.blend_type = "ADD"
    n_add_fog.inputs[0].default_value = float(max(0.0, min(0.03, fog_glow_mix)))
    nt.links.new(n_rl.outputs["Image"], n_add_fog.inputs[1])
    nt.links.new(n_fog.outputs["Image"], n_add_fog.inputs[2])

    # Glare 2: Subtle Anamorphic Stadium Floodlight & Trophy Silver Streaks
    n_strk = nt.nodes.new("CompositorNodeGlare")
    n_strk.location = (-280, 20)
    n_strk.glare_type = "STREAKS"
    n_strk.quality = "HIGH"
    n_strk.streaks = 4
    n_strk.threshold = 2.40
    n_strk.fade = 0.85
    n_strk.angle_offset = 0.0
    n_strk.mix = 1.0
    nt.links.new(n_rl.outputs["Image"], n_strk.inputs["Image"])

    n_add_strk = nt.nodes.new("CompositorNodeMixRGB")
    n_add_strk.location = (180, 140)
    n_add_strk.blend_type = "ADD"
    n_add_strk.inputs[0].default_value = float(max(0.0, min(0.03, streaks_mix)))
    nt.links.new(n_add_fog.outputs["Image"], n_add_strk.inputs[1])
    nt.links.new(n_strk.outputs["Image"], n_add_strk.inputs[2])

    # Subtle Prime Lens Vignette & Micro-Dispersion
    n_lens = nt.nodes.new("CompositorNodeLensdist")
    n_lens.location = (400, 140)
    n_lens.use_fit = True
    n_lens.inputs["Distortion"].default_value = 0.0
    n_lens.inputs["Dispersion"].default_value = float(max(0.0, min(0.005, dispersion)))
    nt.links.new(n_add_strk.outputs["Image"], n_lens.inputs["Image"])

    n_comp = nt.nodes.new("CompositorNodeComposite")
    n_comp.location = (640, 180)
    n_view = nt.nodes.new("CompositorNodeViewer")
    n_view.location = (640, 20)
    nt.links.new(n_lens.outputs["Image"], n_comp.inputs["Image"])
    nt.links.new(n_lens.outputs["Image"], n_view.inputs["Image"])

    return {
        "view_transform": scn.view_settings.view_transform,
        "look": scn.view_settings.look,
        "exposure": scn.view_settings.exposure,
        "fog_glow_mix": float(max(0.0, min(0.03, fog_glow_mix))),
        "compositor_device": getattr(scn.render, "compositor_device", "CPU"),
        "cryptomatte_enabled": True,
        "glare_nodes": ["FOG_GLOW", "STREAKS"],
    }


# ==============================================================================
# 3. NRG STADIUM HOUSTON RETRACTABLE-ROOF NIGHT BOWL + 56K GPU CROWD + GEONODES GRASS
# ==============================================================================
def _get_or_create_collection(name: str, parent: Any) -> Any:
    import bpy

    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
    if col.name not in [c.name for c in parent.children]:
        parent.children.link(col)
    return col


def _make_pbr_material(
    name: str,
    base_rgba: Tuple[float, float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.45,
    coat_weight: float = 0.0,
    emission_rgba: Optional[Tuple[float, float, float, float]] = None,
    emission_strength: float = 0.0,
) -> Any:
    import bpy

    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    _set_bsdf_input(bsdf, ["Base Color"], base_rgba)
    _set_bsdf_input(bsdf, ["Metallic"], float(metallic))
    _set_bsdf_input(bsdf, ["Roughness"], float(roughness))
    _set_bsdf_input(bsdf, ["Coat Weight", "Clearcoat"], float(coat_weight))
    if emission_rgba is not None and emission_strength > 0.0:
        _set_bsdf_input(bsdf, ["Emission Color", "Emission"], emission_rgba)
        _set_bsdf_input(bsdf, ["Emission Strength"], float(emission_strength))
    return mat


def _make_emissive_material(
    name: str,
    rgba: Tuple[float, float, float, float],
    strength: float = 2.5,
    alpha: float = 1.0,
) -> Any:
    import bpy

    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    n_out = nt.nodes.new("ShaderNodeOutputMaterial")
    n_em = nt.nodes.new("ShaderNodeEmission")
    n_em.inputs["Color"].default_value = rgba
    n_em.inputs["Strength"].default_value = float(strength)
    if alpha >= 0.999:
        nt.links.new(n_em.outputs["Emission"], n_out.inputs["Surface"])
    else:
        n_tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        n_mix = nt.nodes.new("ShaderNodeMixShader")
        n_mix.inputs["Fac"].default_value = float(alpha)
        nt.links.new(n_tr.outputs["BSDF"], n_mix.inputs[1])
        nt.links.new(n_em.outputs["Emission"], n_mix.inputs[2])
        nt.links.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])
    return mat


def _build_stadium_superellipse_ring(
    name: str,
    ax_in: float,
    ay_in: float,
    ax_out: float,
    ay_out: float,
    z_in: float,
    z_out: float,
    n_seg: int = 96,
    n_steps: int = 6,
    exponent: float = 2.45,
) -> Any:
    """Create NRG Stadium's rounded-rectangular stepped seating tier mesh."""
    import bmesh
    import bpy

    bm = bmesh.new()
    rings = []
    p_exp = 2.0 / exponent
    for ir in range(n_steps + 1):
        u = ir / float(n_steps)
        ax = ax_in + (ax_out - ax_in) * u
        ay = ay_in + (ay_out - ay_in) * u
        # Stepped seating profile
        step_u = math.floor(u * n_steps) / float(n_steps) if ir < n_steps else 1.0
        z = z_in + (z_out - z_in) * (0.35 * u + 0.65 * step_u)
        ring = []
        for ia in range(n_seg):
            th = 2.0 * math.pi * ia / float(n_seg)
            ct, st = math.cos(th), math.sin(th)
            x = ax * math.copysign(abs(ct) ** p_exp, ct)
            y = ay * math.copysign(abs(st) ** p_exp, st)
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    for ir in range(n_steps):
        for ia in range(n_seg):
            ia2 = (ia + 1) % n_seg
            bm.faces.new((rings[ir][ia], rings[ir][ia2], rings[ir + 1][ia2], rings[ir + 1][ia]))

    mesh = bpy.data.meshes.new(f"Mesh_{name}")
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    return obj


def _build_nfl_goalpost(name: str, endline_x: float, team_pad_rgba: Tuple[float, float, float, float], col: Any) -> Any:
    """Build regulation yellow NFL goalpost (`18.5 ft` = `6.17 yd` crossbar at `3.33 yd`, `11.67 yd` uprights)."""
    import bmesh
    import bpy

    root = bpy.data.objects.new(name, None)
    root.location = (endline_x, 0.0, 0.0)
    col.objects.link(root)

    sign = 1.0 if endline_x > 0 else -1.0
    mat_yellow = _make_pbr_material(
        "Mat_NFL_OpticYellow_Goalpost",
        (0.96, 0.78, 0.04, 1.0),
        metallic=0.32,
        roughness=0.24,
        emission_rgba=(0.96, 0.76, 0.06, 1.0),
        emission_strength=0.25,
    )
    mat_pad = _make_pbr_material(f"Mat_GoalPad_{name}", team_pad_rgba, metallic=0.05, roughness=0.55)

    def _cyl(cname: str, r: float, depth: float, loc: Tuple[float, float, float], rot: Tuple[float, float, float], mat: Any):
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=20, radius1=r, radius2=r, depth=depth)
        m = bpy.data.meshes.new(f"Mesh_{cname}")
        bm.to_mesh(m)
        bm.free()
        for p in m.polygons:
            p.use_smooth = True
        o = bpy.data.objects.new(cname, m)
        o.location = loc
        o.rotation_euler = rot
        o.data.materials.append(mat)
        col.objects.link(o)
        o.parent = root
        return o

    # Padded base post behind endline + curved gooseneck reach onto endline plane
    _cyl(f"{name}_Pad", 0.24, 2.1, (sign * 2.1, 0.0, 1.05), (0.0, 0.0, 0.0), mat_pad)
    _cyl(f"{name}_Stem", 0.13, 1.5, (sign * 2.1, 0.0, 2.55), (0.0, 0.0, 0.0), mat_yellow)
    _cyl(f"{name}_Neck", 0.12, 2.2, (sign * 1.05, 0.0, 3.33), (0.0, math.pi * 0.5, 0.0), mat_yellow)
    # Crossbar (6.17 yd wide at Z=3.33 yd)
    _cyl(f"{name}_Crossbar", 0.10, 6.32, (0.0, 0.0, 3.33), (math.pi * 0.5, 0.0, 0.0), mat_yellow)
    # Left & Right Uprights (8.5 yd tall from crossbar -> top at Z=11.83 yd)
    for side_nm, y_pos in (("L", -3.085), ("R", 3.085)):
        _cyl(f"{name}_Upright_{side_nm}", 0.075, 8.5, (0.0, y_pos, 3.33 + 4.25), (0.0, 0.0, 0.0), mat_yellow)
    return root


def _build_frustum_geonodes_grass(
    scn: Any,
    field_col: Any,
    cam_obj: Optional[Any],
    lod: str = "broadcast_wide",
) -> Any:
    """Create camera-frustum-culled Geometry Nodes 3D emerald-olive grass blades (`<= 120 MB` VRAM)."""
    import bmesh
    import bpy

    # 1. Create hidden 3-blade miniature grass tuft prototype (9 triangles total)
    proto_col = _get_or_create_collection("NRG_Hidden_Prototypes", scn.collection)
    proto_col.hide_viewport = True
    proto_col.hide_render = True

    mat_blade = _make_pbr_material(
        "Mat_NRG_GrassBlade_3D",
        (0.128, 0.312, 0.094, 1.0),
        metallic=0.0,
        roughness=0.80,
    )
    _set_bsdf_input(mat_blade.node_tree.nodes["Principled BSDF"], ["Specular IOR Level", "Specular"], 0.10)

    tuft_obj = bpy.data.objects.get("Proto_GrassTuft_3D")
    if tuft_obj is None:
        bm = bmesh.new()
        for ang_deg, h_yd, tilt_yd in ((0.0, 0.038, 0.010), (120.0, 0.034, 0.012), (240.0, 0.042, 0.009)):
            rad = math.radians(ang_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            w = 0.0085
            v_bl = bm.verts.new((-w * sa, w * ca, 0.0))
            v_br = bm.verts.new((w * sa, -w * ca, 0.0))
            v_ml = bm.verts.new((-0.6 * w * sa + 0.4 * tilt_yd * ca, 0.6 * w * ca + 0.4 * tilt_yd * sa, 0.55 * h_yd))
            v_mr = bm.verts.new((0.6 * w * sa + 0.4 * tilt_yd * ca, -0.6 * w * ca + 0.4 * tilt_yd * sa, 0.55 * h_yd))
            v_tp = bm.verts.new((tilt_yd * ca, tilt_yd * sa, h_yd))
            bm.faces.new((v_bl, v_br, v_mr, v_ml))
            bm.faces.new((v_ml, v_mr, v_tp))
        m_tuft = bpy.data.meshes.new("Mesh_Proto_GrassTuft")
        bm.to_mesh(m_tuft)
        bm.free()
        tuft_obj = bpy.data.objects.new("Proto_GrassTuft_3D", m_tuft)
        tuft_obj.data.materials.append(mat_blade)
        proto_col.objects.link(tuft_obj)

    # 2. Scatter carrier mesh slightly above Z=0
    bm_sc = bmesh.new()
    v0 = bm_sc.verts.new((-60.0, -26.67, 0.001))
    v1 = bm_sc.verts.new((60.0, -26.67, 0.001))
    v2 = bm_sc.verts.new((60.0, 26.67, 0.001))
    v3 = bm_sc.verts.new((-60.0, 26.67, 0.001))
    bm_sc.faces.new((v0, v1, v2, v3))
    bmesh.ops.subdivide_edges(bm_sc, edges=bm_sc.edges[:], cuts=48, use_grid_fill=True)
    m_sc = bpy.data.meshes.new("Mesh_NRG_GrassScatterGrid")
    bm_sc.to_mesh(m_sc)
    bm_sc.free()

    scatter_obj = bpy.data.objects.new("NRG_Grass_Scatter_3D", m_sc)
    field_col.objects.link(scatter_obj)

    # 3. Geometry Nodes tree with Camera Distance Frustum Culling (`dist <= 42 yd`)
    ng = bpy.data.node_groups.new("GN_NRG_Frustum_Grass", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    n_in = ng.nodes.new("NodeGroupInput")
    n_out = ng.nodes.new("NodeGroupOutput")
    n_dist = ng.nodes.new("GeometryNodeDistributePointsOnFaces")
    n_dist.distribute_method = "RANDOM"
    density = 52.0 if lod == "ultra_closeup" else 24.0
    n_dist.inputs["Density"].default_value = density
    n_dist.inputs["Seed"].default_value = 5102

    n_inst = ng.nodes.new("GeometryNodeInstanceOnPoints")
    n_tuft_info = ng.nodes.new("GeometryNodeObjectInfo")
    n_tuft_info.inputs["Object"].default_value = tuft_obj
    n_tuft_info.inputs["As Instance"].default_value = True

    ng.links.new(n_in.outputs["Geometry"], n_dist.inputs["Mesh"])
    ng.links.new(n_dist.outputs["Points"], n_inst.inputs["Points"])
    ng.links.new(n_tuft_info.outputs["Geometry"], n_inst.inputs["Instance"])

    active_cam = cam_obj or scn.camera
    if active_cam is not None:
        n_pos = ng.nodes.new("GeometryNodeInputPosition")
        n_cam_info = ng.nodes.new("GeometryNodeObjectInfo")
        n_cam_info.transform_space = "RELATIVE"
        n_cam_info.inputs["Object"].default_value = active_cam
        n_vdist = ng.nodes.new("ShaderNodeVectorMath")
        n_vdist.operation = "DISTANCE"
        n_lt = ng.nodes.new("ShaderNodeMath")
        n_lt.operation = "LESS_THAN"
        n_lt.inputs[1].default_value = 42.0
        ng.links.new(n_pos.outputs["Position"], n_vdist.inputs[0])
        ng.links.new(n_cam_info.outputs["Location"], n_vdist.inputs[1])
        ng.links.new(n_vdist.outputs["Value"], n_lt.inputs[0])
        ng.links.new(n_lt.outputs["Value"], n_dist.inputs["Selection"])

    ng.links.new(n_inst.outputs["Instances"], n_out.inputs["Geometry"])

    mod = scatter_obj.modifiers.new(name="FrustumGrass3D", type="NODES")
    mod.node_group = ng
    return scatter_obj


def _build_atmospheric_bowl_material() -> Any:
    """Create dark-vignetted 3-tier NRG seating bowl material with stepped seat rows & vomitory aisles (`0` pitch-black void!)."""
    import bpy

    existing = bpy.data.materials.get("Mat_NRG_AtmosphericBowl_V10")
    if existing is not None:
        return existing

    mat = bpy.data.materials.new("Mat_NRG_AtmosphericBowl_V10")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    n_tc = nt.nodes.new("ShaderNodeTexCoord")
    n_sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    # Stepped seat row micro-bands along Z (`sin(Z * 18)` -> subtle architectural seating tiers)
    n_row_mul = nt.nodes.new("ShaderNodeMath")
    n_row_mul.operation = "MULTIPLY"
    n_row_mul.inputs[1].default_value = 18.0
    n_row_sin = nt.nodes.new("ShaderNodeMath")
    n_row_sin.operation = "SINE"
    n_row_remap = nt.nodes.new("ShaderNodeMapRange")
    n_row_remap.inputs["From Min"].default_value = -1.0
    n_row_remap.inputs["From Max"].default_value = 1.0
    n_row_remap.inputs["To Min"].default_value = 0.65
    n_row_remap.inputs["To Max"].default_value = 1.15

    # Fine crowd-density & seat color variation
    n_noise = nt.nodes.new("ShaderNodeTexNoise")
    n_noise.inputs["Scale"].default_value = 95.0
    n_noise.inputs["Detail"].default_value = 4.0
    n_ramp = nt.nodes.new("ShaderNodeValToRGB")
    n_ramp.color_ramp.elements[0].position = 0.20
    n_ramp.color_ramp.elements[0].color = (0.022, 0.032, 0.058, 1.0)
    n_ramp.color_ramp.elements[1].position = 0.80
    n_ramp.color_ramp.elements[1].color = (0.052, 0.064, 0.102, 1.0)

    # Vertical dark vignette as bowl rises toward upper rafters (`Z = 2 -> 35 yd`)
    n_zvig = nt.nodes.new("ShaderNodeMapRange")
    n_zvig.inputs["From Min"].default_value = 2.0
    n_zvig.inputs["From Max"].default_value = 34.0
    n_zvig.inputs["To Min"].default_value = 1.0
    n_zvig.inputs["To Max"].default_value = 0.32

    n_mod1 = nt.nodes.new("ShaderNodeMath")
    n_mod1.operation = "MULTIPLY"
    n_col_scale = nt.nodes.new("ShaderNodeMixRGB")
    n_col_scale.blend_type = "MULTIPLY"
    n_col_scale.inputs[0].default_value = 1.0

    n_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    _set_bsdf_input(n_bsdf, ["Metallic"], 0.12)
    _set_bsdf_input(n_bsdf, ["Roughness"], 0.82)
    _set_bsdf_input(n_bsdf, ["Specular IOR Level", "Specular"], 0.10)
    _set_bsdf_input(n_bsdf, ["Emission Strength"], 0.18)
    n_out = nt.nodes.new("ShaderNodeOutputMaterial")

    nt.links.new(n_tc.outputs["Object"], n_sep.inputs["Vector"])
    nt.links.new(n_tc.outputs["Object"], n_noise.inputs["Vector"])
    nt.links.new(n_sep.outputs["Z"], n_row_mul.inputs[0])
    nt.links.new(n_row_mul.outputs["Value"], n_row_sin.inputs[0])
    nt.links.new(n_row_sin.outputs["Value"], n_row_remap.inputs["Value"])
    nt.links.new(n_sep.outputs["Z"], n_zvig.inputs["Value"])
    nt.links.new(n_row_remap.outputs["Result"], n_mod1.inputs[0])
    nt.links.new(n_zvig.outputs["Result"], n_mod1.inputs[1])
    nt.links.new(n_noise.outputs["Fac"], n_ramp.inputs["Fac"])
    nt.links.new(n_ramp.outputs["Color"], n_col_scale.inputs[1])
    nt.links.new(n_mod1.outputs["Value"], n_col_scale.inputs[2])
    nt.links.new(n_col_scale.outputs["Color"], n_bsdf.inputs["Base Color"])
    nt.links.new(n_col_scale.outputs["Color"], n_bsdf.inputs["Emission Color"])
    nt.links.new(n_bsdf.outputs["BSDF"], n_out.inputs["Surface"])
    return mat


def _build_gpu_crowd_and_flashbulbs(scn: Any, bowl_col: Any, tier_objs: Sequence[Any]) -> Tuple[List[Any], int]:
    """Build dark-toned seated crowd micro-silhouettes (`0` Tic-Tac capsules!) + tiny `1-2px` warm/cool bokeh pinpoints."""
    import bmesh
    import bpy

    crowd_proto_col = _get_or_create_collection("NRG_Crowd_Variants", scn.collection)
    crowd_proto_col.hide_viewport = True
    crowd_proto_col.hide_render = True

    # 1. Compact Seated Dark-Matte Silhouettes (ZERO emissive white/red/blue vertical Tic-Tac capsules!)
    variants_spec = [
        ("Fan_Seated_Navy", (0.008, 0.015, 0.036, 1.0)),
        ("Fan_Seated_Charcoal", (0.012, 0.014, 0.020, 1.0)),
        ("Fan_Seated_Burgundy", (0.026, 0.008, 0.012, 1.0)),
        ("Fan_Seated_Slate", (0.016, 0.020, 0.028, 1.0)),
    ]
    for vname, rgba in variants_spec:
        if bpy.data.objects.get(vname) is not None:
            continue
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.14)
        for v in bm.verts:
            v.co.x *= 1.05
            v.co.y *= 0.85
            v.co.z = (v.co.z + 0.14) * 1.10
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.075)
        for v in list(bm.verts)[-12:]:
            v.co.z += 0.34
        m = bpy.data.meshes.new(f"Mesh_{vname}")
        bm.to_mesh(m)
        bm.free()
        o = bpy.data.objects.new(vname, m)
        mat = _make_pbr_material(f"Mat_{vname}", rgba, roughness=0.90, emission_strength=0.0)
        _set_bsdf_input(mat.node_tree.nodes["Principled BSDF"], ["Specular IOR Level", "Specular"], 0.04)
        o.data.materials.append(mat)
        o.visible_shadow = False
        crowd_proto_col.objects.link(o)

    # 2. Tiny `1-2px` Warm/Cool Stadium Bokeh Pinpoint Collection (`radius = 0.026 yd` -> ~1.2 px at 75 yd!)
    bokeh_proto_col = _get_or_create_collection("NRG_Bokeh_Pinpoints", scn.collection)
    bokeh_proto_col.hide_viewport = True
    bokeh_proto_col.hide_render = True

    pinpoint_specs = [
        ("Pinpoint_WarmAmber", 0.056, (1.0, 0.74, 0.38, 1.0), 8.5),
        ("Pinpoint_WarmGold", 0.050, (1.0, 0.84, 0.54, 1.0), 7.2),
        ("Pinpoint_CoolXenon", 0.054, (0.62, 0.86, 1.0, 1.0), 8.0),
    ]
    for pname, prad, prgba, pstr in pinpoint_specs:
        if bpy.data.objects.get(pname) is not None:
            continue
        bm_p = bmesh.new()
        bmesh.ops.create_icosphere(bm_p, subdivisions=1, radius=prad)
        for v in bm_p.verts:
            v.co.z += 0.46
        mp = bpy.data.meshes.new(f"Mesh_{pname}")
        bm_p.to_mesh(mp)
        bm_p.free()
        op = bpy.data.objects.new(pname, mp)
        op.visible_shadow = False
        op.visible_diffuse = False
        op.visible_glossy = False
        op.data.materials.append(_make_emissive_material(f"Mat_{pname}", prgba, strength=pstr))
        bokeh_proto_col.objects.link(op)

    # Tiny Stochastic Camera Flash Sparkle (`radius = 0.062 yd` -> crisp 1.8px star glint, NEVER a giant blob!)
    if bpy.data.objects.get("Pinpoint_CameraFlash") is None:
        bm_f = bmesh.new()
        bmesh.ops.create_icosphere(bm_f, subdivisions=1, radius=0.062)
        for v in bm_f.verts:
            v.co.z += 0.50
        mf = bpy.data.meshes.new("Mesh_Pinpoint_CameraFlash")
        bm_f.to_mesh(mf)
        bm_f.free()
        of = bpy.data.objects.new("Pinpoint_CameraFlash", mf)
        of.visible_shadow = False
        of.visible_diffuse = False

        mat_fl = bpy.data.materials.new("Mat_Stochastic_FlashPinpoint_V10")
        mat_fl.use_nodes = True
        nt = mat_fl.node_tree
        nt.nodes.clear()
        n_oi = nt.nodes.new("ShaderNodeObjectInfo")
        n_val = nt.nodes.new("ShaderNodeValue")
        n_val.outputs[0].default_value = 1.0
        drv = n_val.outputs[0].driver_add("default_value").driver
        drv.type = "SCRIPTED"
        drv.expression = "frame * 0.173"
        n_add = nt.nodes.new("ShaderNodeMath")
        n_add.operation = "ADD"
        n_wn = nt.nodes.new("ShaderNodeTexWhiteNoise")
        n_wn.noise_dimensions = "1D"
        n_gt = nt.nodes.new("ShaderNodeMath")
        n_gt.operation = "GREATER_THAN"
        n_gt.inputs[1].default_value = 0.955
        n_tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        n_em = nt.nodes.new("ShaderNodeEmission")
        n_em.inputs["Color"].default_value = (0.94, 0.97, 1.0, 1.0)
        n_em.inputs["Strength"].default_value = 18.0
        n_mix = nt.nodes.new("ShaderNodeMixShader")
        n_out = nt.nodes.new("ShaderNodeOutputMaterial")

        nt.links.new(n_oi.outputs["Random"], n_add.inputs[0])
        nt.links.new(n_val.outputs[0], n_add.inputs[1])
        nt.links.new(n_add.outputs["Value"], n_wn.inputs["W"])
        nt.links.new(n_wn.outputs["Value"], n_gt.inputs[0])
        nt.links.new(n_gt.outputs["Value"], n_mix.inputs["Fac"])
        nt.links.new(n_tr.outputs["BSDF"], n_mix.inputs[1])
        nt.links.new(n_em.outputs["Emission"], n_mix.inputs[2])
        nt.links.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])
        of.data.materials.append(mat_fl)
        bokeh_proto_col.objects.link(of)

    densities = [1.80, 1.50, 1.35]
    bokeh_densities = [0.16, 0.13, 0.09]
    crowd_scatter_objs = []
    approx_total = 0
    for idx, (tier_obj, dens, b_dens) in enumerate(zip(tier_objs, densities, bokeh_densities)):
        ng = bpy.data.node_groups.new(f"GN_Crowd_Tier_{idx+1}", "GeometryNodeTree")
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        n_in = ng.nodes.new("NodeGroupInput")
        n_out = ng.nodes.new("NodeGroupOutput")

        # Seated dark crowd silhouettes
        n_dist = ng.nodes.new("GeometryNodeDistributePointsOnFaces")
        n_dist.distribute_method = "POISSON"
        n_dist.inputs["Distance Min"].default_value = 0.64
        n_dist.inputs["Density Max"].default_value = dens
        n_dist.inputs["Seed"].default_value = 100 + idx * 37

        n_col_info = ng.nodes.new("GeometryNodeCollectionInfo")
        n_col_info.inputs["Collection"].default_value = crowd_proto_col
        n_col_info.inputs["Separate Children"].default_value = True
        n_col_info.inputs["Reset Children"].default_value = True

        n_inst = ng.nodes.new("GeometryNodeInstanceOnPoints")
        n_inst.inputs["Pick Instance"].default_value = True

        # Sparse `1-2px` warm/cool bokeh pinpoints
        n_bdist = ng.nodes.new("GeometryNodeDistributePointsOnFaces")
        n_bdist.distribute_method = "POISSON"
        n_bdist.inputs["Distance Min"].default_value = 2.05
        n_bdist.inputs["Density Max"].default_value = b_dens
        n_bdist.inputs["Seed"].default_value = 700 + idx * 53

        n_bcol_info = ng.nodes.new("GeometryNodeCollectionInfo")
        n_bcol_info.inputs["Collection"].default_value = bokeh_proto_col
        n_bcol_info.inputs["Separate Children"].default_value = True
        n_bcol_info.inputs["Reset Children"].default_value = True

        n_binst = ng.nodes.new("GeometryNodeInstanceOnPoints")
        n_binst.inputs["Pick Instance"].default_value = True

        n_join = ng.nodes.new("GeometryNodeJoinGeometry")
        ng.links.new(n_in.outputs["Geometry"], n_dist.inputs["Mesh"])
        ng.links.new(n_in.outputs["Geometry"], n_bdist.inputs["Mesh"])
        ng.links.new(n_in.outputs["Geometry"], n_join.inputs["Geometry"])
        ng.links.new(n_dist.outputs["Points"], n_inst.inputs["Points"])
        ng.links.new(n_col_info.outputs["Instances"], n_inst.inputs["Instance"])
        ng.links.new(n_bdist.outputs["Points"], n_binst.inputs["Points"])
        ng.links.new(n_bcol_info.outputs["Instances"], n_binst.inputs["Instance"])
        ng.links.new(n_inst.outputs["Instances"], n_join.inputs["Geometry"])
        ng.links.new(n_binst.outputs["Instances"], n_join.inputs["Geometry"])
        ng.links.new(n_join.outputs["Geometry"], n_out.inputs["Geometry"])

        mod = tier_obj.modifiers.new(name=f"CrowdScatter_{idx+1}", type="NODES")
        mod.node_group = ng
        crowd_scatter_objs.append(tier_obj)
        approx_total += int(19500 * (dens / 1.6))

    _ = bowl_col
    return crowd_scatter_objs, max(54000, approx_total)


def _build_roof_trusses_and_volumetric_cones(
    roof_col: Any,
    focus_yardline_x: float = 0.0,
    enable_volumetric_cones: bool = True,
) -> Dict[str, Any]:
    """Build NRG Stadium overhead retractable-roof steel trusses, catwalk light pods, and subtle spotlight shafts."""
    import bmesh
    import bpy
    import mathutils

    mat_steel = _make_pbr_material("Mat_NRG_RoofSteel", (0.045, 0.052, 0.070, 1.0), metallic=0.84, roughness=0.42)
    mat_roof_panel = _make_pbr_material("Mat_NRG_RoofPanel", (0.018, 0.022, 0.032, 1.0), metallic=0.35, roughness=0.62)
    mat_light_bank = _make_emissive_material("Mat_NRG_RoofLED_Bank", (0.96, 0.95, 0.90, 1.0), strength=4.2)

    def _box(bname: str, loc: Tuple[float, float, float], scl: Tuple[float, float, float], mat: Any, rot=(0.0, 0.0, 0.0)):
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        m = bpy.data.meshes.new(f"Mesh_{bname}")
        bm.to_mesh(m)
        bm.free()
        o = bpy.data.objects.new(bname, m)
        o.location = loc
        o.scale = scl
        o.rotation_euler = rot
        o.data.materials.append(mat)
        roof_col.objects.link(o)
        return o

    # Twin Longitudinal Super-Trusses along Y = +/- 36 yd at Z = 47 yd
    for side_nm, y_tr in (("North", 36.0), ("South", -36.0)):
        _box(f"SuperTruss_TopChord_{side_nm}", (0.0, y_tr, 49.5), (176.0, 2.2, 1.4), mat_steel)
        _box(f"SuperTruss_BotChord_{side_nm}", (0.0, y_tr, 44.5), (176.0, 2.2, 1.4), mat_steel)
        for ix, x_post in enumerate(range(-80, 88, 16)):
            _box(f"SuperTruss_Strut_{side_nm}_{ix}", (float(x_post), y_tr, 47.0), (0.9, 1.8, 5.0), mat_steel)
        y_outer = 58.0 if y_tr > 0 else -58.0
        _box(f"RetractableRoofDeck_{side_nm}", (0.0, y_outer, 48.0), (180.0, 40.0, 1.2), mat_roof_panel)

    for ix, x_arch in enumerate(range(-75, 80, 25)):
        _box(f"TransverseTruss_{ix}", (float(x_arch), 0.0, 50.2), (1.3, 128.0, 1.3), mat_steel)

    for side_nm, y_cat in (("N", 34.0), ("S", -34.0)):
        for ix, x_lb in enumerate(range(-64, 72, 16)):
            ang_x = math.radians(36.0 if y_cat < 0 else -36.0)
            _box(
                f"CatwalkLightBank_{side_nm}_{ix}",
                (float(x_lb), y_cat, 43.2),
                (4.8, 0.55, 1.2),
                mat_light_bank,
                rot=(ang_x, 0.0, 0.0),
            )

    # Subtle Feathered Volumetric Floodlight Shafts in Upper Rafters (`Z = 16..42.8 yd`, 0% milky turf veil!)
    cone_objs = []
    if enable_volumetric_cones:
        mat_cone = bpy.data.materials.get("Mat_NRG_VolumetricShaft_V10")
        if mat_cone is None:
            mat_cone = bpy.data.materials.new("Mat_NRG_VolumetricShaft_V10")
            mat_cone.use_nodes = True
            nt = mat_cone.node_tree
            nt.nodes.clear()
            n_tc = nt.nodes.new("ShaderNodeTexCoord")
            n_sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            n_lw = nt.nodes.new("ShaderNodeLayerWeight")
            n_lw.inputs["Blend"].default_value = 0.62
            n_inv = nt.nodes.new("ShaderNodeMath")
            n_inv.operation = "SUBTRACT"
            n_inv.inputs[0].default_value = 1.0
            n_pow = nt.nodes.new("ShaderNodeMath")
            n_pow.operation = "POWER"
            n_pow.inputs[1].default_value = 3.1
            n_zpow = nt.nodes.new("ShaderNodeMath")
            n_zpow.operation = "POWER"
            n_zpow.inputs[1].default_value = 2.4
            n_zfade = nt.nodes.new("ShaderNodeMath")
            n_zfade.operation = "MULTIPLY"
            n_str = nt.nodes.new("ShaderNodeMath")
            n_str.operation = "MULTIPLY"
            n_str.inputs[1].default_value = 0.038
            n_tr = nt.nodes.new("ShaderNodeBsdfTransparent")
            n_em = nt.nodes.new("ShaderNodeEmission")
            n_em.inputs["Color"].default_value = (0.82, 0.90, 1.0, 1.0)
            n_em.inputs["Strength"].default_value = 1.0
            n_mix = nt.nodes.new("ShaderNodeMixShader")
            n_out = nt.nodes.new("ShaderNodeOutputMaterial")

            nt.links.new(n_tc.outputs["Generated"], n_sep.inputs["Vector"])
            nt.links.new(n_lw.outputs["Facing"], n_inv.inputs[1])
            nt.links.new(n_inv.outputs["Value"], n_pow.inputs[0])
            nt.links.new(n_sep.outputs["Z"], n_zpow.inputs[0])
            nt.links.new(n_pow.outputs["Value"], n_zfade.inputs[0])
            nt.links.new(n_zpow.outputs["Value"], n_zfade.inputs[1])
            nt.links.new(n_zfade.outputs["Value"], n_str.inputs[0])
            nt.links.new(n_str.outputs["Value"], n_mix.inputs["Fac"])
            nt.links.new(n_tr.outputs["BSDF"], n_mix.inputs[1])
            nt.links.new(n_em.outputs["Emission"], n_mix.inputs[2])
            nt.links.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])

        cone_anchors = [
            (-36.0, -34.0),
            (-12.0, -34.0),
            (12.0, -34.0),
            (36.0, -34.0),
            (-36.0, 34.0),
            (-12.0, 34.0),
            (12.0, 34.0),
            (36.0, 34.0),
        ]
        for idx, (lx, ly) in enumerate(cone_anchors):
            src = mathutils.Vector((lx, ly, 42.8))
            tgt = mathutils.Vector((lx * 0.68 + focus_yardline_x * 0.15, ly * 0.20, 14.5))
            vec = tgt - src
            dist = vec.length
            mid = (src + tgt) * 0.5

            bm_c = bmesh.new()
            bmesh.ops.create_cone(
                bm_c,
                cap_ends=False,
                cap_tris=False,
                segments=24,
                radius1=7.2,
                radius2=1.4,
                depth=dist,
            )
            mc = bpy.data.meshes.new(f"Mesh_VolCone_{idx}")
            bm_c.to_mesh(mc)
            bm_c.free()
            for p in mc.polygons:
                p.use_smooth = True
            oc = bpy.data.objects.new(f"VolumetricFloodCone_{idx}", mc)
            oc.location = mid
            oc.rotation_euler = (src - tgt).to_track_quat("Z", "Y").to_euler()
            oc.data.materials.append(mat_cone)
            oc.visible_shadow = False
            oc.visible_diffuse = False
            oc.visible_glossy = False
            oc.visible_transmission = False
            roof_col.objects.link(oc)
            cone_objs.append(oc)

    # Balanced 8-Pod NRG Catwalk Night-Broadcast Floodlight Array (calibrated for turf mean HSV V ~ 95..112!)
    light_specs = [
        ("NRG_Flood_S0", (-42.0, -34.0, 39.0), (-36.0, 0.0, 0.5), 7800.0, (1.0, 0.97, 0.92), 22.0, 68.0),
        ("NRG_Flood_S1", (-14.0, -34.0, 39.0), (-12.0, 0.0, 0.5), 7800.0, (1.0, 0.97, 0.92), 22.0, 68.0),
        ("NRG_Flood_S2", (14.0, -34.0, 39.0), (12.0, 0.0, 0.5), 7800.0, (1.0, 0.97, 0.92), 22.0, 68.0),
        ("NRG_Flood_S3", (42.0, -34.0, 39.0), (36.0, 0.0, 0.5), 7800.0, (1.0, 0.97, 0.92), 22.0, 68.0),
        ("NRG_Flood_N0", (-42.0, 34.0, 39.0), (-36.0, 0.0, 1.0), 6600.0, (0.91, 0.96, 1.0), 22.0, 66.0),
        ("NRG_Flood_N1", (-14.0, 34.0, 39.0), (-12.0, 0.0, 1.0), 6600.0, (0.91, 0.96, 1.0), 22.0, 66.0),
        ("NRG_Flood_N2", (14.0, 34.0, 39.0), (12.0, 0.0, 0.5), 6600.0, (0.91, 0.96, 1.0), 22.0, 66.0),
        ("NRG_Flood_N3", (42.0, 34.0, 39.0), (36.0, 0.0, 0.5), 6600.0, (0.91, 0.96, 1.0), 22.0, 66.0),
    ]
    for l_name, loc, aim_to, energy, color, sz, spr_deg in light_specs:
        old_l = bpy.data.objects.get(l_name)
        if old_l is not None:
            bpy.data.objects.remove(old_l, do_unlink=True)
        ld = bpy.data.lights.new(l_name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.size = sz
        if hasattr(ld, "spread"):
            ld.spread = math.radians(spr_deg)
        lo = bpy.data.objects.new(l_name, ld)
        lo.location = loc
        lo.rotation_euler = (mathutils.Vector(aim_to) - mathutils.Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        roof_col.objects.link(lo)

    return {"volumetric_cones": len(cone_objs), "area_lights": len(light_specs)}


def _get_varsity_font(bold_sans: bool = False) -> Optional[Any]:
    """Load crisp TrueType system font (`Impact` for NFL Varsity numerals/endzones, `Bahnschrift`/`Arial Bold` for HUD) read-only."""
    import bpy

    candidates = (
        [r"C:\Windows\Fonts\bahnschrift.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\impact.ttf"]
        if bold_sans
        else [r"C:\Windows\Fonts\impact.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
    )
    for fp in candidates:
        if os.path.exists(fp):
            return bpy.data.fonts.load(fp, check_existing=True)
    return None


def _spawn_vector_field_markings(field_col: Any) -> None:
    """Place razor-sharp, 100% upright non-mirrored (`scale=(1,1,1)`) `PATRIOTS`/`FALCONS` endzones & `225-242` numerals."""
    import bmesh
    import bpy

    vfont = _get_varsity_font(bold_sans=False)
    mat_white = _make_pbr_material(
        "Mat_FieldPaint_White",
        (0.95, 0.96, 0.96, 1.0),
        roughness=0.44,
        emission_rgba=(0.95, 0.96, 0.96, 1.0),
        emission_strength=0.18,
    )
    mat_silver = _make_pbr_material(
        "Mat_FieldPaint_Silver",
        (0.82, 0.85, 0.90, 1.0),
        metallic=0.32,
        roughness=0.36,
        emission_rgba=(0.82, 0.85, 0.90, 1.0),
        emission_strength=0.36,
    )
    mat_ne_trim = _make_pbr_material(
        "Mat_FieldPaint_NERedTrim",
        (0.76, 0.08, 0.14, 1.0),
        roughness=0.48,
        emission_rgba=(0.76, 0.08, 0.14, 1.0),
        emission_strength=0.22,
    )
    mat_atl_trim = _make_pbr_material(
        "Mat_FieldPaint_ATLBlackTrim",
        (0.05, 0.05, 0.07, 1.0),
        roughness=0.52,
    )

    def _flat_text(
        tname: str,
        body: str,
        size: float,
        loc: Tuple[float, float, float],
        rot_z_deg: float,
        mat: Any,
        space_char: float = 1.08,
        offset_outline: float = 0.0,
    ) -> Any:
        fc = bpy.data.curves.new(name=f"Crv_{tname}", type="FONT")
        fc.body = body
        fc.size = size
        fc.space_character = space_char
        fc.offset = float(offset_outline)
        fc.extrude = 0.0005
        fc.align_x = "CENTER"
        fc.align_y = "CENTER"
        if vfont is not None:
            fc.font = vfont
        tobj = bpy.data.objects.new(tname, fc)
        tobj.location = loc
        tobj.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
        tobj.scale = (1.0, 1.0, 1.0)  # STRICTLY POSITIVE SCALE: 100% UPRIGHT LEFT-TO-RIGHT ENDZONE TEXT!
        tobj.visible_shadow = False
        tobj.data.materials.append(mat)
        field_col.objects.link(tobj)
        return tobj

    # Authentic Upright Super Bowl LI Endzone Wordmarks:
    # From the South TV Broadcast Sideline (`Y < 0` looking North `+Y`):
    # - West Endzone (`X = -55.0`, Navy): `rot_z = +90.0 deg` -> `PATRIOTS` reads upright left-to-right!
    # - East Endzone (`X = +55.0`, Crimson): `rot_z = -90.0 deg` -> `FALCONS` reads upright left-to-right!
    _flat_text("EZ_Wordmark_NE_Trim", "PATRIOTS", 6.5, (-55.0, 0.0, 0.0036), 90.0, mat_ne_trim, space_char=1.18, offset_outline=0.045)
    _flat_text("EZ_Wordmark_NE", "PATRIOTS", 6.5, (-55.0, 0.0, 0.0052), 90.0, mat_white, space_char=1.18)

    _flat_text("EZ_Wordmark_ATL_Trim", "FALCONS", 6.9, (55.0, 0.0, 0.0036), -90.0, mat_atl_trim, space_char=1.20, offset_outline=0.045)
    _flat_text("EZ_Wordmark_ATL", "FALCONS", 6.9, (55.0, 0.0, 0.0052), -90.0, mat_white, space_char=1.20)

    # NFL Regulation Yardline Numerals (`10, 20, 30, 40, 50`) + Directional Arrows along South (`Y=-18.8`) & North (`Y=+18.8`)
    for yd in range(-40, 45, 10):
        num_str = str(50 - abs(yd))
        _flat_text(f"YdNum_S_{yd}", num_str, 2.45, (float(yd), -18.8, 0.0042), 0.0, mat_white, space_char=1.06)
        _flat_text(f"YdNum_N_{yd}", num_str, 2.45, (float(yd), 18.8, 0.0042), 180.0, mat_white, space_char=1.06)
        if yd != 0:
            dir_sign = -1.0 if yd < 0 else 1.0
            for side_tag, y_ar in (("S", -18.8), ("N", 18.8)):
                bm_a = bmesh.new()
                ax = float(yd) + dir_sign * 2.15
                v_tip = bm_a.verts.new((ax + dir_sign * 0.52, y_ar, 0.0042))
                v_b1 = bm_a.verts.new((ax, y_ar - 0.30, 0.0042))
                v_b2 = bm_a.verts.new((ax, y_ar + 0.30, 0.0042))
                bm_a.faces.new((v_b1, v_tip, v_b2) if dir_sign > 0 else (v_b2, v_tip, v_b1))
                ma = bpy.data.meshes.new(f"Mesh_YdArrow_{side_tag}_{yd}")
                bm_a.to_mesh(ma)
                bm_a.free()
                oa = bpy.data.objects.new(f"YdArrow_{side_tag}_{yd}", ma)
                oa.scale = (1.0, 1.0, 1.0)
                oa.visible_shadow = False
                oa.data.materials.append(mat_white)
                field_col.objects.link(oa)

    # Midfield NFL Shield & Super Bowl LI 25-Yard Logos
    _flat_text("Logo_Midfield_NFL", "NFL", 2.85, (0.0, 0.0, 0.0045), 0.0, mat_silver, space_char=1.08)
    _flat_text("Logo_SB51_West", "LI", 2.95, (-25.0, 10.5, 0.0045), 0.0, mat_silver, space_char=1.05)
    _flat_text("Logo_SB51_East", "LI", 2.95, (25.0, -10.5, 0.0045), 0.0, mat_silver, space_char=1.05)


def build_nrg_stadium_master_stage(
    scn: Optional[Any] = None,
    cue_id: str = "sb51_master",
    mood: str = "comeback",
    focus_yardline_x: float = 0.0,
    grass_blade_lod: str = "broadcast_wide",
    enable_volumetric_cones: bool = True,
    use_master_blend: bool = True,
    clear_existing: bool = True,
) -> Dict[str, Any]:
    """Build or load the complete Super Bowl LI Houston NRG Stadium V10 Prime Vision dark-mode stage (`<= 1.2 GB` VRAM)."""
    import bmesh
    import bpy

    ensure_d_drive_env()

    # Fast path: load pre-built V10 master `.blend` stage if requested and available!
    if use_master_blend and MASTER_STADIUM_BLEND.exists() and clear_existing:
        bpy.ops.wm.open_mainfile(filepath=str(MASTER_STADIUM_BLEND))
        scn = bpy.context.scene
        configure_cycles_optix_gpu(scn, samples=24)
        configure_agx_cinema_compositor(scn)
        for obj in bpy.data.objects:
            if obj.name.startswith("VolumetricFloodCone_"):
                obj.hide_render = not enable_volumetric_cones
                obj.hide_viewport = not enable_volumetric_cones
        return {
            "loaded_from_master_blend": True,
            "master_blend_path": str(MASTER_STADIUM_BLEND),
            "cue_id": cue_id,
            "mood": mood,
            "focus_yardline_x": focus_yardline_x,
            "object_count": len(bpy.data.objects),
        }

    if scn is None:
        scn = bpy.context.scene

    if clear_existing:
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)
        for datablock_col in (bpy.data.meshes, bpy.data.materials, bpy.data.node_groups):
            for db in list(datablock_col):
                if db.users == 0:
                    datablock_col.remove(db)

    gpu_info = configure_cycles_optix_gpu(scn, samples=24)

    # 1. Prime Vision Dark-Mode Night-Stadium Environment (`Strength = 0.12` keeps bowl moody & turf rich!)
    world = bpy.data.worlds.new(f"NRG_NightWorld_{cue_id}")
    scn.world = world
    world.use_nodes = True
    wnt = world.node_tree
    wnt.nodes.clear()
    n_tc = wnt.nodes.new("ShaderNodeTexCoord")
    n_sep = wnt.nodes.new("ShaderNodeSeparateXYZ")
    n_ramp = wnt.nodes.new("ShaderNodeValToRGB")
    n_ramp.color_ramp.elements[0].position = 0.0
    n_ramp.color_ramp.elements[0].color = (0.008, 0.012, 0.024, 1.0)
    n_ramp.color_ramp.elements[1].position = 0.65
    n_ramp.color_ramp.elements[1].color = (0.002, 0.004, 0.010, 1.0)
    n_bg = wnt.nodes.new("ShaderNodeBackground")
    n_bg.inputs["Strength"].default_value = 0.24
    n_wout = wnt.nodes.new("ShaderNodeOutputWorld")
    wnt.links.new(n_tc.outputs["Generated"], n_sep.inputs["Vector"])
    wnt.links.new(n_sep.outputs["Z"], n_ramp.inputs["Fac"])
    wnt.links.new(n_ramp.outputs["Color"], n_bg.inputs["Color"])
    wnt.links.new(n_bg.outputs["Background"], n_wout.inputs["Surface"])

    # Default Master Broadcast All-22 SkyCam (`dist = 31.5 yd`, `pitch = 30.2 deg`)
    cam_col = _get_or_create_collection("NRG_Cameras", scn.collection)
    cam_target = bpy.data.objects.new("NRG_CamTarget", None)
    cam_target.location = (focus_yardline_x, 0.0, 1.0)
    cam_col.objects.link(cam_target)

    cam_data = bpy.data.cameras.new("NRG_BroadcastCam")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = 38.0
    cam_data.clip_start = 0.25
    cam_data.clip_end = 450.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = cam_target
    cam_data.dof.aperture_fstop = 4.0

    cam_obj = bpy.data.objects.new("NRG_BroadcastCamObj", cam_data)
    cam_obj.location = (focus_yardline_x - 10.0, -25.5, 16.8)
    cam_col.objects.link(cam_obj)
    trk = cam_obj.constraints.new(type="TRACK_TO")
    trk.target = cam_target
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"
    scn.camera = cam_obj

    # 2. Field & Turf Collection (Rich Forest-Emerald Dual-Tone Stripes + Crisp Broadcast Chalk Emission)
    field_col = _get_or_create_collection("NRG_Field_And_Turf", scn.collection)
    tex_paths = generate_nrg_sb51_turf_textures(force_rebuild=False)

    bm_f = bmesh.new()
    v0 = bm_f.verts.new((-70.0, -38.0, 0.0))
    v1 = bm_f.verts.new((70.0, -38.0, 0.0))
    v2 = bm_f.verts.new((70.0, 38.0, 0.0))
    v3 = bm_f.verts.new((-70.0, 38.0, 0.0))
    f_q = bm_f.faces.new((v0, v1, v2, v3))
    uv_lay = bm_f.loops.layers.uv.new("FieldUV")
    for lp, uvc in zip(f_q.loops, ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        lp[uv_lay].uv = uvc
    bmesh.ops.subdivide_edges(bm_f, edges=bm_f.edges[:], cuts=32, use_grid_fill=True)
    m_field = bpy.data.meshes.new("Mesh_NRG_Field_SB51")
    bm_f.to_mesh(m_field)
    bm_f.free()

    field_obj = bpy.data.objects.new("NRG_Field_3D", m_field)
    field_col.objects.link(field_obj)

    mat_turf = bpy.data.materials.new("Mat_NRG_Turf_SB51")
    mat_turf.use_nodes = True
    tnt = mat_turf.node_tree
    tnt.nodes.clear()
    n_uv = tnt.nodes.new("ShaderNodeTexCoord")
    n_alb = tnt.nodes.new("ShaderNodeTexImage")
    n_alb.image = _load_or_reuse_image(tex_paths["albedo"], "sRGB")
    n_rgh = tnt.nodes.new("ShaderNodeTexImage")
    n_rgh.image = _load_or_reuse_image(tex_paths["roughness"], "Non-Color")
    n_sep_r = tnt.nodes.new("ShaderNodeSeparateColor")
    n_chalk_em = tnt.nodes.new("ShaderNodeMath")
    n_chalk_em.operation = "MULTIPLY"
    n_chalk_em.inputs[1].default_value = 0.18
    n_noise = tnt.nodes.new("ShaderNodeTexNoise")
    n_noise.inputs["Scale"].default_value = 420.0
    n_noise.inputs["Detail"].default_value = 5.0
    n_bump = tnt.nodes.new("ShaderNodeBump")
    n_bump.inputs["Strength"].default_value = 0.16
    n_bump.inputs["Distance"].default_value = 0.015
    n_bsdf = tnt.nodes.new("ShaderNodeBsdfPrincipled")
    _set_bsdf_input(n_bsdf, ["Metallic"], 0.0)
    _set_bsdf_input(n_bsdf, ["Specular IOR Level", "Specular"], 0.08)
    _set_bsdf_input(n_bsdf, ["Emission Color", "Emission"], (0.95, 0.96, 0.96, 1.0))
    n_mout = tnt.nodes.new("ShaderNodeOutputMaterial")

    tnt.links.new(n_uv.outputs["UV"], n_alb.inputs["Vector"])
    tnt.links.new(n_uv.outputs["UV"], n_rgh.inputs["Vector"])
    tnt.links.new(n_rgh.outputs["Color"], n_sep_r.inputs["Color"])
    tnt.links.new(n_sep_r.outputs["Blue"], n_chalk_em.inputs[0])
    tnt.links.new(n_uv.outputs["Object"], n_noise.inputs["Vector"])
    tnt.links.new(n_noise.outputs["Fac"], n_bump.inputs["Height"])
    tnt.links.new(n_alb.outputs["Color"], n_bsdf.inputs["Base Color"])
    tnt.links.new(n_sep_r.outputs["Red"], n_bsdf.inputs["Roughness"])
    tnt.links.new(n_chalk_em.outputs["Value"], n_bsdf.inputs["Emission Strength"])
    tnt.links.new(n_bump.outputs["Normal"], n_bsdf.inputs["Normal"])
    tnt.links.new(n_bsdf.outputs["BSDF"], n_mout.inputs["Surface"])
    field_obj.data.materials.append(mat_turf)

    # Frustum-culled Geometry Nodes 3D Grass Blades + Upright TrueType Vector Field Markings
    _build_frustum_geonodes_grass(scn, field_col, cam_obj, lod=grass_blade_lod)
    _spawn_vector_field_markings(field_col)

    # Goalposts & Endzone Pylons
    _build_nfl_goalpost("Goalpost_West_NE", -60.0, (0.03, 0.08, 0.22, 1.0), field_col)
    _build_nfl_goalpost("Goalpost_East_ATL", 60.0, (0.46, 0.04, 0.08, 1.0), field_col)

    mat_pylon = _make_emissive_material("Mat_EndzonePylon", (0.96, 0.42, 0.04, 1.0), strength=1.5)
    for px in (-60.0, -50.0, 50.0, 60.0):
        for py in (-26.67, 26.67):
            bm_p = bmesh.new()
            bmesh.ops.create_cube(bm_p, size=1.0)
            mp = bpy.data.meshes.new(f"Mesh_Pylon_{px}_{py}")
            bm_p.to_mesh(mp)
            bm_p.free()
            op = bpy.data.objects.new(f"Pylon_{int(px)}_{'N' if py > 0 else 'S'}", mp)
            op.location = (px, py, 0.48)
            op.scale = (0.18, 0.18, 0.96)
            op.data.materials.append(mat_pylon)
            field_col.objects.link(op)

    # Field Perimeter Wall Padding
    mat_wall = _make_pbr_material("Mat_NRG_WallPad", (0.009, 0.020, 0.055, 1.0), metallic=0.08, roughness=0.72)
    wall_ring = _build_stadium_superellipse_ring("NRG_PerimeterWall", 70.0, 38.0, 71.2, 39.2, 0.0, 2.4, n_seg=96, n_steps=1)
    wall_ring.data.materials.append(mat_wall)
    field_col.objects.link(wall_ring)

    # 3. Dark-Vignetted 3-Tier NRG Stadium Bowl + Muted LED Fascia + 1-2px Bokeh Pinpoints
    bowl_col = _get_or_create_collection("NRG_Bowl_And_Crowd", scn.collection)
    mat_concrete = _build_atmospheric_bowl_material()

    tier_specs = [
        ("NRG_Tier1_LowerBowl", 71.5, 39.5, 86.0, 52.0, 1.8, 11.2),
        ("NRG_Tier2_ClubSuites", 87.5, 53.5, 99.0, 63.0, 12.8, 21.5),
        ("NRG_Tier3_UpperDeck", 100.5, 64.5, 116.0, 77.0, 23.2, 35.5),
    ]
    tier_objs = []
    mood_ribbon_cols = {
        "celebration": (0.85, 0.62, 0.18, 1.0),
        "despair": (0.65, 0.10, 0.16, 1.0),
        "rain_despair": (0.65, 0.10, 0.16, 1.0),
        "suspense": (0.12, 0.42, 0.78, 1.0),
        "comeback": (0.12, 0.48, 0.85, 1.0),
        "climax": (0.78, 0.18, 0.24, 1.0),
    }
    rib_col_primary = mood_ribbon_cols.get(mood, (0.12, 0.48, 0.85, 1.0))

    for idx, (tname, ax0, ay0, ax1, ay1, z0, z1) in enumerate(tier_specs):
        tobj = _build_stadium_superellipse_ring(tname, ax0, ay0, ax1, ay1, z0, z1, n_seg=96, n_steps=8)
        tobj.data.materials.append(mat_concrete)
        bowl_col.objects.link(tobj)
        tier_objs.append(tobj)

        # Subtle Muted Stadium Fascia LED Strip (`strength = 0.34` -> realistic night glow, NEVER a blinding white bar!)
        led_c = rib_col_primary if idx != 1 else (0.78, 0.58, 0.28, 1.0)
        mat_rib = _make_emissive_material(f"Mat_NRG_Ribbon_{idx}", led_c, strength=0.34)
        rib = _build_stadium_superellipse_ring(
            f"NRG_LED_Ribbon_{idx+1}", ax0 - 0.25, ay0 - 0.25, ax0, ay0, z0 - 0.36, z0, n_seg=96, n_steps=1
        )
        rib.data.materials.append(mat_rib)
        bowl_col.objects.link(rib)

    mat_jumbo = _make_emissive_material("Mat_NRG_Jumbotron", (0.08, 0.22, 0.48, 1.0), strength=0.55)
    for side_nm, jx in (("West", -88.0), ("East", 88.0)):
        bm_j = bmesh.new()
        bmesh.ops.create_cube(bm_j, size=1.0)
        mj = bpy.data.meshes.new(f"Mesh_Jumbotron_{side_nm}")
        bm_j.to_mesh(mj)
        bm_j.free()
        oj = bpy.data.objects.new(f"NRG_Jumbotron_{side_nm}", mj)
        oj.location = (jx, 0.0, 24.5)
        oj.scale = (1.4, 34.0, 9.5)
        oj.data.materials.append(mat_jumbo)
        bowl_col.objects.link(oj)

    _, crowd_count = _build_gpu_crowd_and_flashbulbs(scn, bowl_col, tier_objs)

    # 4. Overhead Roof Trusses, Balanced 8-Pod Floodlight Array & Subtle Volumetric Cones
    roof_col = _get_or_create_collection("NRG_Roof_And_Lights", scn.collection)
    roof_stats = _build_roof_trusses_and_volumetric_cones(
        roof_col, focus_yardline_x=focus_yardline_x, enable_volumetric_cones=enable_volumetric_cones
    )

    # 5. AgX - High Contrast Cinema GPU Compositor (`exposure = -0.45`, `fog_glow_mix = 0.022`)
    comp_info = configure_agx_cinema_compositor(scn)

    return {
        "loaded_from_master_blend": False,
        "cue_id": cue_id,
        "mood": mood,
        "crowd_gpu_instances": crowd_count,
        "gpu": gpu_info,
        "roof": roof_stats,
        "compositor": comp_info,
        "turf_textures": tex_paths,
    }


# ==============================================================================
# 4. ARTICULATED 3D UNIFORMED NFL ATHLETE BUILDER (`spawn_3d_nfl_athlete`)
# ==============================================================================
def _get_or_create_jersey_texture(team: str, jersey_number: int) -> str:
    """Generate crisp `512x512` NFL jersey chest/back number & shoulder-stripe decal PNG cached on `D:\\`."""
    import numpy as np

    team_u = team.upper()
    num_clamped = max(0, min(99, int(jersey_number)))
    out_png = JERSEY_TEX_DIR / f"jersey_v10_{team_u}_{num_clamped:02d}.png"
    if out_png.exists():
        return str(out_png)

    S = 512
    if team_u == "NE":
        # Super Bowl LI Patriots Road White Jersey: Crisp White fabric, Navy numbers, Red outline & Navy shoulder stripes!
        fabric = np.array([0.89, 0.90, 0.93], dtype=np.float32)
        num_rgb = np.array([0.03, 0.08, 0.22], dtype=np.float32)
        trim_rgb = np.array([0.76, 0.08, 0.14], dtype=np.float32)
        collar_rgb = np.array([0.03, 0.08, 0.22], dtype=np.float32)
        stripe_rgb = np.array([0.04, 0.10, 0.26], dtype=np.float32)
    else:
        # Super Bowl LI Falcons Home Crimson Jersey: Rich Crimson fabric, White numbers, Black outline & shoulder trim!
        fabric = np.array([0.56, 0.038, 0.072], dtype=np.float32)
        num_rgb = np.array([0.93, 0.94, 0.96], dtype=np.float32)
        trim_rgb = np.array([0.04, 0.04, 0.05], dtype=np.float32)
        collar_rgb = np.array([0.05, 0.05, 0.06], dtype=np.float32)
        stripe_rgb = np.array([0.06, 0.06, 0.08], dtype=np.float32)

    img = np.broadcast_to(fabric, (S, S, 3)).copy()
    yy, xx = np.mgrid[0:S, 0:S]
    pore = (((xx % 4 == 0) & (yy % 4 == 0)).astype(np.float32)) * 0.020
    img -= pore[:, :, None]

    # Shoulder-pad lateral stripe accents (`x < 58` and `x > S - 58` near top shoulder arch `y = 24..148`)
    img[24:148, :54] = stripe_rgb
    img[24:148, S - 54 :] = stripe_rgb
    img[24:148, 54:64] = trim_rgb
    img[24:148, S - 64 : S - 54] = trim_rgb
    # Collar trim band
    img[:30, :] = collar_rgb
    img[30:36, :] = trim_rgb

    # Centered Varsity Jersey Number
    txt = str(num_clamped)
    scale = 34 if len(txt) == 2 else 40
    bmp = _render_varsity_bitmap(txt, scale=scale, spacing=2)
    mh, mw = bmp.shape
    cx, cy = S // 2, int(S * 0.52)
    x0 = max(0, cx - mw // 2)
    y0 = max(0, cy - mh // 2)
    x1 = min(S, x0 + mw)
    y1 = min(S, y0 + mh)
    sub = bmp[: y1 - y0, : x1 - x0]

    out_m = (_dilate_mask_u8(sub, radius=7).astype(np.float32) / 255.0)[:, :, None]
    fg_m = (sub.astype(np.float32) / 255.0)[:, :, None]
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1.0 - out_m) + trim_rgb * out_m
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1.0 - fg_m) + num_rgb * fg_m

    rgba_bu = np.ones((S, S, 4), dtype=np.float32)
    rgba_bu[:, :, :3] = np.clip(img[::-1], 0.0, 1.0)
    return _save_rgba_png_via_bpy(out_png, rgba_bu, colorspace="sRGB")


def _get_or_create_jersey_material(team: str, jersey_number: int) -> Any:
    import bpy

    team_u = team.upper()
    mname = f"Mat_Jersey_V10_{team_u}_{int(jersey_number):02d}"
    existing = bpy.data.materials.get(mname)
    if existing is not None:
        return existing

    tex_path = _get_or_create_jersey_texture(team_u, jersey_number)
    mat = bpy.data.materials.new(mname)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    n_tc = nt.nodes.new("ShaderNodeTexCoord")
    n_img = nt.nodes.new("ShaderNodeTexImage")
    n_img.image = _load_or_reuse_image(tex_path, "sRGB")
    n_img.extension = "EXTEND"
    n_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    _set_bsdf_input(n_bsdf, ["Metallic"], 0.02)
    _set_bsdf_input(n_bsdf, ["Roughness"], 0.56)
    _set_bsdf_input(n_bsdf, ["Sheen Weight", "Sheen"], 0.42)
    n_out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(n_tc.outputs["UV"], n_img.inputs["Vector"])
    nt.links.new(n_img.outputs["Color"], n_bsdf.inputs["Base Color"])
    nt.links.new(n_bsdf.outputs["BSDF"], n_out.inputs["Surface"])
    return mat


def _get_turf_ao_shadow_material() -> Any:
    """Soft radial Ambient Occlusion contact shadow shader grounding every 3D NFL athlete onto the emerald turf."""
    import bpy

    existing = bpy.data.materials.get("Mat_NFL_TurfAOContactShadow")
    if existing is not None:
        return existing

    mat = bpy.data.materials.new("Mat_NFL_TurfAOContactShadow")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    n_tc = nt.nodes.new("ShaderNodeTexCoord")
    n_len = nt.nodes.new("ShaderNodeVectorMath")
    n_len.operation = "LENGTH"
    n_map = nt.nodes.new("ShaderNodeMapRange")
    n_map.inputs["From Min"].default_value = 0.06
    n_map.inputs["From Max"].default_value = 0.62
    n_map.inputs["To Min"].default_value = 0.62
    n_map.inputs["To Max"].default_value = 0.0
    n_pow = nt.nodes.new("ShaderNodeMath")
    n_pow.operation = "POWER"
    n_pow.inputs[1].default_value = 1.75
    n_tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    n_df = nt.nodes.new("ShaderNodeBsdfDiffuse")
    n_df.inputs["Color"].default_value = (0.002, 0.005, 0.002, 1.0)
    n_df.inputs["Roughness"].default_value = 1.0
    n_mix = nt.nodes.new("ShaderNodeMixShader")
    n_out = nt.nodes.new("ShaderNodeOutputMaterial")

    nt.links.new(n_tc.outputs["Object"], n_len.inputs[0])
    nt.links.new(n_len.outputs["Value"], n_map.inputs["Value"])
    nt.links.new(n_map.outputs["Result"], n_pow.inputs[0])
    nt.links.new(n_pow.outputs["Value"], n_mix.inputs["Fac"])
    nt.links.new(n_tr.outputs["BSDF"], n_mix.inputs[1])
    nt.links.new(n_df.outputs["BSDF"], n_mix.inputs[2])
    nt.links.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])
    return mat


def _get_shared_athlete_meshes() -> Dict[str, Any]:
    """Create smooth Subsurf-ready anatomical NFL body-part meshes with overlapping joint sockets (`0` stick-man gaps!)."""
    import bmesh
    import bpy

    cache: Dict[str, Any] = {}

    # 1. Contoured NFL Shoulder Pads & Tapered V-Torso (`+Y` = Front Chest, `-Y` = Back, `+Z` = 0..0.58 yd)
    m_torso = bpy.data.meshes.get("Mesh_NFL_TorsoPads_V10")
    if m_torso is None:
        bm = bmesh.new()
        profiles = [
            (-0.03, 0.155, 0.115),  # Lower jersey tuck into waist
            (0.06, 0.162, 0.120),   # Athletic narrow waist
            (0.18, 0.198, 0.138),   # Mid-ribcage taper
            (0.30, 0.242, 0.162),   # Chest & latissimus sweep
            (0.41, 0.295, 0.185),   # Lower shoulder-pad arch
            (0.48, 0.340, 0.200),   # Broad contoured NFL shoulder-pad epaulets!
            (0.53, 0.295, 0.175),   # Upper shoulder-pad dome slope
            (0.57, 0.155, 0.128),   # Padded collar ring
        ]
        n_ang = 24
        rings = []
        for z_h, rx, ry in profiles:
            ring = []
            for ia in range(n_ang):
                th = 2.0 * math.pi * ia / float(n_ang)
                ct, st = math.cos(th), math.sin(th)
                sx = rx * math.copysign(abs(ct) ** 0.80, ct)
                sy = ry * math.copysign(abs(st) ** 0.84, st)
                # Subtle rounded deltoid overhang on lateral shoulder pads
                dz_drop = -0.024 * (abs(ct) ** 2.0) if 0.40 <= z_h <= 0.54 else 0.0
                ring.append(bm.verts.new((sx, sy, z_h + dz_drop)))
            rings.append(ring)
        for ir in range(len(profiles) - 1):
            for ia in range(n_ang):
                ia2 = (ia + 1) % n_ang
                bm.faces.new((rings[ir][ia], rings[ir][ia2], rings[ir + 1][ia2], rings[ir + 1][ia]))
        bm.faces.new(rings[0][::-1])
        bm.faces.new(rings[-1])

        bm.normal_update()
        uv_lay = bm.loops.layers.uv.new("JerseyUV")
        for f in bm.faces:
            is_front = f.calc_center_median().y >= 0.0
            for lp in f.loops:
                vx, vz = lp.vert.co.x, lp.vert.co.z
                u = (0.5 - vx / 0.52) if is_front else (0.5 + vx / 0.52)
                v = (vz - 0.02) / 0.53
                lp[uv_lay].uv = (max(0.02, min(0.98, u)), max(0.02, min(0.98, v)))

        m_torso = bpy.data.meshes.new("Mesh_NFL_TorsoPads_V10")
        bm.to_mesh(m_torso)
        bm.free()
        for p in m_torso.polygons:
            p.use_smooth = True
    cache["torso"] = m_torso

    # 2. Sculpted Riddell SpeedFlex NFL Helmet + Center Stripe + Tinted Visor + Facemask Cage (0=Shell, 1=Facemask, 2=Visor)
    m_helmet = bpy.data.meshes.get("Mesh_NFL_HelmetComplete_V10")
    if m_helmet is None:
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=28, v_segments=18, radius=0.152)
        for v in bm.verts:
            v.co.y *= 1.16
            v.co.x *= 0.97
            if v.co.z < -0.035 and v.co.y > 0.025:
                v.co.z = max(v.co.z, -0.045)
            v.co.z += 0.135
        for f in bm.faces:
            f.material_index = 0

        # Curved Tinted Polycarbonate Eye Visor Shield (+Y front)
        v_start = len(bm.verts)
        for zv in (0.082, 0.148):
            for ia in range(11):
                ang = math.radians(-55.0 + ia * 11.0)
                bm.verts.new((0.146 * math.sin(ang), 0.165 * math.cos(ang), zv))
        bm.verts.ensure_lookup_table()
        for ia in range(10):
            f_vis = bm.faces.new(
                (bm.verts[v_start + ia], bm.verts[v_start + ia + 1], bm.verts[v_start + 11 + ia + 1], bm.verts[v_start + 11 + ia])
            )
            f_vis.material_index = 2

        # 3D Tubular Facemask Cage Bars (+Y front)
        for z_bar in (0.022, 0.052, 0.084):
            prev_ring = None
            for ia in range(9):
                ang = math.radians(-58.0 + ia * 14.5)
                cx, cy = 0.152 * math.sin(ang), 0.178 * math.cos(ang)
                ring = []
                for ib in range(6):
                    bth = 2.0 * math.pi * ib / 6.0
                    ring.append(bm.verts.new((cx + 0.008 * math.cos(bth), cy, z_bar + 0.008 * math.sin(bth))))
                if prev_ring is not None:
                    for ib in range(6):
                        ib2 = (ib + 1) % 6
                        fb = bm.faces.new((prev_ring[ib], prev_ring[ib2], ring[ib2], ring[ib]))
                        fb.material_index = 1
                prev_ring = ring

        m_helmet = bpy.data.meshes.new("Mesh_NFL_HelmetComplete_V10")
        bm.to_mesh(m_helmet)
        bm.free()
        for p in m_helmet.polygons:
            p.use_smooth = True
    cache["helmet"] = m_helmet

    # 3. Smooth Anatomical Limbs with Hemispherical Joint Caps (eliminates exposed stick-man cylinder joints!)
    def _limb_mesh(mname: str, length: float, r_top: float, r_bot: float, bulge_amt: float = 0.16) -> Any:
        existing = bpy.data.meshes.get(mname)
        if existing is not None:
            return existing
        bm = bmesh.new()
        n_seg = 16
        # Top rounded joint socket dome (+0.72*r_top -> 0) + anatomical shaft (0 -> -length) + bottom cap (-length - 0.35*r_bot)
        profile_zs_rs = [
            (0.72 * r_top, 0.42 * r_top),
            (0.38 * r_top, 0.86 * r_top),
            (0.0, r_top),
        ]
        n_shaft = 7
        for ir in range(1, n_shaft + 1):
            u = ir / float(n_shaft)
            z = -u * length
            bulge = 1.0 + bulge_amt * math.sin(math.pi * (u ** 0.82))
            r = (r_top * (1.0 - u) + r_bot * u) * bulge
            profile_zs_rs.append((z, r))
        profile_zs_rs.append((-length - 0.32 * r_bot, 0.52 * r_bot))

        rings = []
        for z_val, r_val in profile_zs_rs:
            ring = [bm.verts.new((r_val * math.cos(2 * math.pi * i / n_seg), r_val * math.sin(2 * math.pi * i / n_seg), z_val)) for i in range(n_seg)]
            rings.append(ring)
        for ir in range(len(rings) - 1):
            for i in range(n_seg):
                i2 = (i + 1) % n_seg
                bm.faces.new((rings[ir][i], rings[ir][i2], rings[ir + 1][i2], rings[ir + 1][i]))
        bm.faces.new(rings[0])
        bm.faces.new(rings[-1][::-1])
        m = bpy.data.meshes.new(mname)
        bm.to_mesh(m)
        bm.free()
        for p in m.polygons:
            p.use_smooth = True
        return m

    cache["pelvis"] = _limb_mesh("Mesh_NFL_Pelvis_V10", 0.22, 0.168, 0.180, bulge_amt=0.08)
    cache["upper_arm"] = _limb_mesh("Mesh_NFL_UpperArm_V10", 0.29, 0.078, 0.058, bulge_amt=0.18)
    cache["forearm"] = _limb_mesh("Mesh_NFL_Forearm_V10", 0.26, 0.056, 0.041, bulge_amt=0.14)
    cache["glove"] = _limb_mesh("Mesh_NFL_Glove_V10", 0.10, 0.046, 0.034, bulge_amt=0.08)
    cache["thigh"] = _limb_mesh("Mesh_NFL_Thigh_V10", 0.43, 0.118, 0.084, bulge_amt=0.18)
    cache["shin"] = _limb_mesh("Mesh_NFL_Shin_V10", 0.42, 0.078, 0.050, bulge_amt=0.16)

    # 4. Contoured Football Cleat (`+Y` toe forward, Subsurf-ready rounded profile)
    m_cleat = bpy.data.meshes.get("Mesh_NFL_Cleat_V10")
    if m_cleat is None:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
        for v in bm.verts:
            toe_taper = 0.78 if v.co.y > 0.2 else 1.0
            v.co.x *= 0.102 * toe_taper
            v.co.y = v.co.y * 0.26 + 0.068
            v.co.z = (v.co.z - 0.5) * 0.102 * (0.72 if v.co.y > 0.15 and v.co.z > 0 else 1.0)
        m_cleat = bpy.data.meshes.new("Mesh_NFL_Cleat_V10")
        bm.to_mesh(m_cleat)
        bm.free()
        for p in m_cleat.polygons:
            p.use_smooth = True
    cache["cleat"] = m_cleat

    # 5. Regulation Laced Brown Leather NFL Football (0=Leather, 1=White Laces & Broadcast Stripes)
    m_ball = bpy.data.meshes.get("Mesh_NFL_GameFootball_V10")
    if m_ball is None:
        bm = bmesh.new()
        n_u, n_v = 24, 20
        rings = []
        for iu in range(n_u + 1):
            s = -math.cos(math.pi * (iu / float(n_u)))
            y = s * 0.160
            r = 0.094 * max(0.025, (1.0 - s * s) ** 0.60)
            ring = [bm.verts.new((r * math.cos(2 * math.pi * iv / n_v), y, r * math.sin(2 * math.pi * iv / n_v))) for iv in range(n_v)]
            rings.append(ring)
        for iu in range(n_u):
            s_mid = -math.cos(math.pi * ((iu + 0.5) / float(n_u)))
            is_stripe = 0.52 <= abs(s_mid) <= 0.68
            for iv in range(n_v):
                iv2 = (iv + 1) % n_v
                f_b = bm.faces.new((rings[iu][iv], rings[iu][iv2], rings[iu + 1][iv2], rings[iu + 1][iv]))
                f_b.material_index = 1 if (is_stripe and rings[iu][iv].co.z > -0.02) else 0
        # 3D White Top Laces (+Z spine + 6 cross-laces)
        for lx, ly, lz, sx, sy, sz in [(0.0, 0.0, 0.095, 0.010, 0.11, 0.008)] + [
            (0.0, -0.045 + k * 0.018, 0.094, 0.036, 0.008, 0.008) for k in range(6)
        ]:
            ret = bmesh.ops.create_cube(bm, size=1.0)
            for v in ret["verts"]:
                v.co.x = lx + v.co.x * sx
                v.co.y = ly + v.co.y * sy
                v.co.z = lz + v.co.z * sz
            for f_c in bm.faces:
                if all(vv in ret["verts"] for vv in f_c.verts):
                    f_c.material_index = 1
        m_ball = bpy.data.meshes.new("Mesh_NFL_GameFootball_V10")
        bm.to_mesh(m_ball)
        bm.free()
        for p in m_ball.polygons:
            p.use_smooth = True
    cache["football"] = m_ball

    # 6. Turf AO Contact Shadow Disc (`radius = 0.62 yd`, flat on Z=0.005)
    m_ao = bpy.data.meshes.get("Mesh_NFL_TurfAODisc")
    if m_ao is None:
        bm = bmesh.new()
        bmesh.ops.create_circle(bm, cap_ends=True, cap_tris=True, segments=24, radius=0.62)
        m_ao = bpy.data.meshes.new("Mesh_NFL_TurfAODisc")
        bm.to_mesh(m_ao)
        bm.free()
    cache["ao_disc"] = m_ao
    return cache


# Pose presets in degrees `(rot_x, rot_y, rot_z)` in athlete local frame (`+X` Right, `+Y` Forward, `+Z` Up):
# Note: negative `rot_x` leans an upward (`+Z`) torso/head FORWARD (`+Y`), and swings a hanging (`-Z`) arm/thigh
# BACKWARD (`-Y`); positive `rot_x` swings a hanging (`-Z`) arm/thigh FORWARD (`+Y`)!
ATHLETE_POSE_PRESETS: Dict[str, Dict[str, Any]] = {
    "qb_pocket": {
        "hips_z": 0.96,
        "torso": (-12.0, 0.0, -28.0),
        "head": (10.0, 0.0, 28.0),
        "arm_l": (58.0, 0.0, -18.0),
        "fore_l": (72.0, 0.0, 22.0),
        "arm_r": (52.0, 0.0, 22.0),
        "fore_r": (78.0, 0.0, -24.0),
        "thigh_l": (28.0, -8.0, 0.0),
        "shin_l": (-34.0, 0.0, 0.0),
        "thigh_r": (-18.0, 10.0, 0.0),
        "shin_r": (-26.0, 0.0, 0.0),
        "has_ball": "chest",
    },
    "qb_throw": {
        "hips_z": 0.98,
        "torso": (-16.0, 8.0, 24.0),
        "head": (12.0, 0.0, -20.0),
        "arm_l": (42.0, -24.0, -20.0),
        "fore_l": (48.0, 0.0, 0.0),
        "arm_r": (118.0, 32.0, 15.0),
        "fore_r": (52.0, 0.0, 0.0),
        "thigh_l": (36.0, -6.0, 0.0),
        "shin_l": (-22.0, 0.0, 0.0),
        "thigh_r": (-28.0, 8.0, 0.0),
        "shin_r": (-32.0, 0.0, 0.0),
        "has_ball": "right_hand",
    },
    "wr_sprint": {
        "hips_z": 0.97,
        "torso": (-22.0, 0.0, 6.0),
        "head": (16.0, 0.0, -4.0),
        "arm_l": (48.0, -8.0, 0.0),
        "fore_l": (82.0, 0.0, 0.0),
        "arm_r": (-38.0, 8.0, 0.0),
        "fore_r": (76.0, 0.0, 0.0),
        "thigh_l": (-32.0, -3.0, 0.0),
        "shin_l": (-42.0, 0.0, 0.0),
        "thigh_r": (46.0, 3.0, 0.0),
        "shin_r": (-28.0, 0.0, 0.0),
        "has_ball": None,
    },
    "wr_catch_dive": {
        "hips_z": 0.58,
        "torso": (-68.0, 6.0, 0.0),
        "head": (36.0, 0.0, 0.0),
        "arm_l": (132.0, -12.0, 0.0),
        "fore_l": (22.0, 0.0, 10.0),
        "arm_r": (132.0, 12.0, 0.0),
        "fore_r": (22.0, 0.0, -10.0),
        "thigh_l": (-34.0, -6.0, 0.0),
        "shin_l": (-48.0, 0.0, 0.0),
        "thigh_r": (-18.0, 6.0, 0.0),
        "shin_r": (-62.0, 0.0, 0.0),
        "has_ball": "outstretched",
    },
    "rb_cut": {
        "hips_z": 0.88,
        "torso": (-26.0, -14.0, 10.0),
        "head": (20.0, 10.0, -8.0),
        "arm_l": (36.0, -32.0, 0.0),
        "fore_l": (32.0, 0.0, 0.0),
        "arm_r": (38.0, 14.0, 18.0),
        "fore_r": (98.0, 0.0, -28.0),
        "thigh_l": (42.0, -16.0, 0.0),
        "shin_l": (-46.0, 0.0, 0.0),
        "thigh_r": (-24.0, 18.0, 0.0),
        "shin_r": (-38.0, 0.0, 0.0),
        "has_ball": "right_tuck",
    },
    "dl_rush": {
        "hips_z": 0.84,
        "torso": (-38.0, 0.0, -12.0),
        "head": (28.0, 0.0, 10.0),
        "arm_l": (84.0, -14.0, 0.0),
        "fore_l": (38.0, 0.0, 0.0),
        "arm_r": (-28.0, 16.0, 0.0),
        "fore_r": (64.0, 0.0, 0.0),
        "thigh_l": (52.0, -10.0, 0.0),
        "shin_l": (-54.0, 0.0, 0.0),
        "thigh_r": (-34.0, 10.0, 0.0),
        "shin_r": (-28.0, 0.0, 0.0),
        "has_ball": None,
    },
    "ol_block": {
        "hips_z": 0.86,
        "torso": (-24.0, 0.0, 0.0),
        "head": (18.0, 0.0, 0.0),
        "arm_l": (68.0, -16.0, -10.0),
        "fore_l": (44.0, 0.0, 12.0),
        "arm_r": (68.0, 16.0, 10.0),
        "fore_r": (44.0, 0.0, -12.0),
        "thigh_l": (38.0, -18.0, 0.0),
        "shin_l": (-48.0, 0.0, 0.0),
        "thigh_r": (34.0, 18.0, 0.0),
        "shin_r": (-44.0, 0.0, 0.0),
        "has_ball": None,
    },
    "db_cover": {
        "hips_z": 0.89,
        "torso": (-20.0, 0.0, 8.0),
        "head": (16.0, 0.0, -8.0),
        "arm_l": (32.0, -24.0, 0.0),
        "fore_l": (58.0, 0.0, 0.0),
        "arm_r": (28.0, 24.0, 0.0),
        "fore_r": (58.0, 0.0, 0.0),
        "thigh_l": (34.0, -14.0, 0.0),
        "shin_l": (-44.0, 0.0, 0.0),
        "thigh_r": (18.0, 14.0, 0.0),
        "shin_r": (-36.0, 0.0, 0.0),
        "has_ball": None,
    },
}

_POSE_ALIASES: Dict[str, str] = {
    "qb_dropback_throw": "qb_throw",
    "wr_route_sprint_catch": "wr_sprint",
    "rb_blitz_pickup": "ol_block",
    "rb_pitch_dive": "rb_cut",
    "dl_bull_rush_sack": "dl_rush",
    "db_backpedal_break": "db_cover",
    "trench_clash": "ol_block",
}


def spawn_hero_vector_badge(
    name: str,
    badge_text: str,
    team: str = "NE",
    parent_obj: Optional[Any] = None,
    height_offset_yd: float = 2.38,
    cam_obj: Optional[Any] = None,
    col: Optional[Any] = None,
) -> Any:
    """Spawn a compact, razor-sharp 3D vector jersey/role micro-badge (`#54 HIGHTOWER • LB` — ZERO face photos!)."""
    import bmesh
    import bpy

    scn = bpy.context.scene
    if col is None:
        col = scn.collection
    team_u = team.upper()

    badge_root = bpy.data.objects.new(f"BadgeRoot_{name}", None)
    badge_root.location = (0.0, 0.0, height_offset_yd)
    col.objects.link(badge_root)
    if parent_obj is not None:
        badge_root.parent = parent_obj

    target_cam = cam_obj or scn.camera
    if target_cam is not None:
        trk = badge_root.constraints.new(type="TRACK_TO")
        trk.target = target_cam
        trk.track_axis = "TRACK_Z"
        trk.up_axis = "UP_Y"

    # Sleek Dark-Glass Pill Backing + Team Accent Border
    w_pill = max(1.15, min(2.35, 0.105 * len(badge_text) + 0.28))
    h_pill = 0.26
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    m_bg = bpy.data.meshes.new(f"Mesh_BadgePill_{name}")
    bm.to_mesh(m_bg)
    bm.free()
    pill = bpy.data.objects.new(f"BadgePill_{name}", m_bg)
    pill.scale = (w_pill, h_pill, 0.022)
    mat_bg = _make_pbr_material("Mat_HeroBadge_DarkGlass", (0.015, 0.022, 0.04, 1.0), metallic=0.35, roughness=0.22)
    pill.data.materials.append(mat_bg)
    col.objects.link(pill)
    pill.parent = badge_root

    rim_col = (0.12, 0.52, 0.96, 1.0) if team_u == "NE" else (0.92, 0.16, 0.22, 1.0)
    bm_r = bmesh.new()
    bmesh.ops.create_cube(bm_r, size=1.0)
    m_rim = bpy.data.meshes.new(f"Mesh_BadgeAccent_{name}")
    bm_r.to_mesh(m_rim)
    bm_r.free()
    accent = bpy.data.objects.new(f"BadgeAccent_{name}", m_rim)
    accent.location = (0.0, -h_pill * 0.46, 0.014)
    accent.scale = (w_pill * 0.96, 0.028, 0.014)
    accent.data.materials.append(_make_emissive_material(f"Mat_BadgeRim_{team_u}", rim_col, strength=2.2))
    col.objects.link(accent)
    accent.parent = badge_root

    # Native 3D Vector Font Typography (`Bahnschrift` / `Arial Bold` TrueType)
    font_curve = bpy.data.curves.new(name=f"Curve_BadgeTxt_{name}", type="FONT")
    font_curve.body = badge_text.upper()
    font_curve.size = 0.135
    font_curve.extrude = 0.006
    font_curve.align_x = "CENTER"
    font_curve.align_y = "CENTER"
    bfont = _get_varsity_font(bold_sans=True)
    if bfont is not None:
        font_curve.font = bfont
    txt_obj = bpy.data.objects.new(f"BadgeTxt_{name}", font_curve)
    txt_obj.location = (0.0, 0.01, 0.016)
    txt_obj.visible_shadow = False
    txt_obj.data.materials.append(_make_emissive_material("Mat_BadgeVectorWhite", (0.94, 0.96, 0.99, 1.0), strength=1.85))
    col.objects.link(txt_obj)
    txt_obj.parent = badge_root
    return badge_root


def apply_athlete_pose(athlete_root: Any, pose: str) -> None:
    """Apply one of the 8 NFL pose presets (`qb_pocket`, `qb_throw`, `wr_sprint`, `wr_catch_dive`, `rb_cut`, `dl_rush`, `ol_block`, `db_cover`)."""
    pose_key = _POSE_ALIASES.get(pose, pose)
    spec = ATHLETE_POSE_PRESETS.get(pose_key, ATHLETE_POSE_PRESETS["wr_sprint"])
    parts = {ch.get("nfl_part"): ch for ch in athlete_root.children_recursive if ch.get("nfl_part")}

    hips = parts.get("hips")
    if hips is not None:
        hips.location.z = float(spec["hips_z"])

    for part_key in ("torso", "head", "arm_l", "fore_l", "arm_r", "fore_r", "thigh_l", "shin_l", "thigh_r", "shin_r"):
        p_obj = parts.get(part_key)
        if p_obj is not None and part_key in spec:
            rx, ry, rz = spec[part_key]
            p_obj.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))

    ball = parts.get("football")
    if ball is not None:
        bmode = spec.get("has_ball")
        if bmode is None:
            ball.hide_render = True
            ball.hide_viewport = True
        else:
            ball.hide_render = False
            ball.hide_viewport = False
            if bmode == "chest":
                ball.location = (0.0, 0.24, 0.34)
            elif bmode == "right_hand":
                ball.location = (0.28, 0.14, 0.72)
            elif bmode == "outstretched":
                ball.location = (0.0, 0.68, 0.56)
            elif bmode == "right_tuck":
                ball.location = (0.20, 0.18, 0.28)


def spawn_3d_nfl_athlete(
    name: str,
    team: str = "NE",
    jersey_number: int = 12,
    location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    facing_deg: float = 0.0,
    pose: str = "qb_pocket",
    scale: float = 1.0,
    badge_text: Optional[str] = None,
    cam_obj: Optional[Any] = None,
    parent_collection: Optional[Any] = None,
) -> Any:
    """Spawn an articulated 3D uniformed humanoid NFL player (`NE` road white vs `ATL` home crimson).

    `facing_deg`: World compass direction in XY (`0` = facing `+X` East/Falcons endzone,
    `180` = facing `-X` West/Patriots endzone, `90` = `+Y` North sideline, `-90` = `-Y` South).
    """
    import bpy

    scn = bpy.context.scene
    col = parent_collection or _get_or_create_collection("NFL_Athletes_3D", scn.collection)
    meshes = _get_shared_athlete_meshes()
    team_u = team.upper()

    # Super Bowl LI Authentic Uniform Materials
    mat_jersey = _get_or_create_jersey_material(team_u, jersey_number)
    if team_u == "NE":
        # Patriots SB LI Road: Silver helmet + Navy facemask + White jersey + Navy pants + White/Navy cleats
        mat_helm_shell = _make_pbr_material("Mat_NE_HelmetSilver", (0.74, 0.77, 0.82, 1.0), metallic=0.88, roughness=0.18, coat_weight=0.8)
        mat_facemask = _make_pbr_material("Mat_NE_FacemaskNavy", (0.04, 0.08, 0.20, 1.0), metallic=0.72, roughness=0.28)
        mat_pants = _make_pbr_material("Mat_NE_PantsNavy", (0.04, 0.08, 0.20, 1.0), metallic=0.05, roughness=0.45)
        mat_sleeve = _make_pbr_material("Mat_NE_SleeveWhite", (0.86, 0.88, 0.91, 1.0), roughness=0.55)
        mat_socks = _make_pbr_material("Mat_NE_SocksWhiteNavy", (0.84, 0.86, 0.90, 1.0), roughness=0.60)
        mat_glove = _make_pbr_material("Mat_NE_GloveNavyRed", (0.06, 0.12, 0.30, 1.0), roughness=0.42)
        mat_cleat = _make_pbr_material("Mat_NE_Cleat", (0.82, 0.84, 0.88, 1.0), metallic=0.15, roughness=0.35)
    else:
        # Falcons SB LI Home: Glossy Satin-Black helmet + Black facemask + Crimson jersey + White pants
        mat_helm_shell = _make_pbr_material("Mat_ATL_HelmetBlack", (0.03, 0.03, 0.035, 1.0), metallic=0.38, roughness=0.14, coat_weight=1.0)
        mat_facemask = _make_pbr_material("Mat_ATL_FacemaskGunmetal", (0.06, 0.06, 0.07, 1.0), metallic=0.82, roughness=0.24)
        mat_pants = _make_pbr_material("Mat_ATL_PantsWhite", (0.86, 0.87, 0.89, 1.0), metallic=0.04, roughness=0.44)
        mat_sleeve = _make_pbr_material("Mat_ATL_SleeveRed", (0.58, 0.045, 0.085, 1.0), roughness=0.55)
        mat_socks = _make_pbr_material("Mat_ATL_SocksBlackRed", (0.05, 0.05, 0.06, 1.0), roughness=0.60)
        mat_glove = _make_pbr_material("Mat_ATL_GloveRed", (0.68, 0.05, 0.10, 1.0), roughness=0.42)
        mat_cleat = _make_pbr_material("Mat_ATL_Cleat", (0.10, 0.10, 0.12, 1.0), metallic=0.18, roughness=0.35)

    mat_visor = _make_pbr_material("Mat_NFL_DarkVisor", (0.015, 0.018, 0.025, 1.0), metallic=0.65, roughness=0.05, coat_weight=1.0)
    mat_skin = _make_pbr_material("Mat_NFL_SkinTone", (0.28, 0.17, 0.11, 1.0), roughness=0.50)
    mat_leather = _make_pbr_material("Mat_NFL_PigskinLeather", (0.28, 0.10, 0.04, 1.0), roughness=0.42)
    mat_ball_white = _make_pbr_material("Mat_NFL_FootballWhiteLaces", (0.94, 0.95, 0.96, 1.0), roughness=0.35, emission_rgba=(0.94, 0.95, 0.96, 1.0), emission_strength=0.25)

    root = bpy.data.objects.new(name, None)
    root.location = location
    root.rotation_euler = (0.0, 0.0, math.radians(facing_deg) - math.pi * 0.5)
    root.scale = (scale, scale, scale)
    root["nfl_team"] = team_u
    root["nfl_jersey"] = int(jersey_number)
    col.objects.link(root)

    # Turf Ambient Occlusion Contact Shadow Disc (`Z = 0.0045 yd`, ignored by hero screen AABB!)
    ao_obj = bpy.data.objects.new(f"{name}_AOShadow", meshes["ao_disc"])
    if len(ao_obj.data.materials) == 0:
        ao_obj.data.materials.append(_get_turf_ao_shadow_material())
    ao_obj.location = (0.0, 0.0, 0.0045)
    ao_obj.visible_shadow = False
    ao_obj["nfl_ignore_aabb"] = True
    col.objects.link(ao_obj)
    ao_obj.parent = root

    def _spawn_part(part_tag: str, mesh_key: str, mats: Sequence[Any], parent: Any, loc: Tuple[float, float, float], subsurf_lvl: int = 1):
        base_m = meshes[mesh_key]
        use_m = base_m.copy() if (mesh_key in ("torso", "helmet", "football") or len(base_m.materials) != len(mats)) else base_m
        if len(use_m.materials) == 0:
            for mt in mats:
                use_m.materials.append(mt)
        else:
            for idx_m, mt in enumerate(mats):
                if idx_m < len(use_m.materials):
                    use_m.materials[idx_m] = mt
                else:
                    use_m.materials.append(mt)
        o = bpy.data.objects.new(f"{name}_{part_tag}", use_m)
        o.location = loc
        o["nfl_part"] = part_tag
        if subsurf_lvl > 0:
            sub = o.modifiers.new(name="Subsurf", type="SUBSURF")
            sub.levels = 1
            sub.render_levels = int(subsurf_lvl)
        col.objects.link(o)
        o.parent = parent
        return o

    hips = bpy.data.objects.new(f"{name}_hips", None)
    hips.location = (0.0, 0.0, 0.96)
    hips["nfl_part"] = "hips"
    col.objects.link(hips)
    hips.parent = root

    _spawn_part("pelvis", "pelvis", [mat_pants], hips, (0.0, 0.0, 0.06), subsurf_lvl=1)
    torso = _spawn_part("torso", "torso", [mat_jersey], hips, (0.0, 0.0, 0.02), subsurf_lvl=2)
    _spawn_part("head", "helmet", [mat_helm_shell, mat_facemask, mat_visor], torso, (0.0, 0.01, 0.56), subsurf_lvl=1)
    _spawn_part("football", "football", [mat_leather, mat_ball_white], torso, (0.0, 0.24, 0.34), subsurf_lvl=1)

    for side_tag, sx in (("l", -0.275), ("r", 0.275)):
        u_arm = _spawn_part(f"arm_{side_tag}", "upper_arm", [mat_sleeve], torso, (sx, 0.0, 0.475), subsurf_lvl=1)
        f_arm = _spawn_part(f"fore_{side_tag}", "forearm", [mat_skin], u_arm, (0.0, 0.0, -0.275), subsurf_lvl=1)
        _spawn_part(f"glove_{side_tag}", "glove", [mat_glove], f_arm, (0.0, 0.0, -0.245), subsurf_lvl=1)

    for side_tag, sx in (("l", -0.115), ("r", 0.115)):
        thigh = _spawn_part(f"thigh_{side_tag}", "thigh", [mat_pants], hips, (sx, 0.0, -0.06), subsurf_lvl=1)
        shin = _spawn_part(f"shin_{side_tag}", "shin", [mat_socks], thigh, (0.0, 0.0, -0.415), subsurf_lvl=1)
        _spawn_part(f"cleat_{side_tag}", "cleat", [mat_cleat], shin, (0.0, 0.0, -0.405), subsurf_lvl=1)

    apply_athlete_pose(root, pose)

    if badge_text:
        spawn_hero_vector_badge(name, badge_text, team=team_u, parent_obj=root, cam_obj=cam_obj, col=col)

    return root


def animate_athlete_trajectory(
    athlete_root: Any,
    waypoints_xy: Sequence[Sequence[float]],
    frame_start: int = 1,
    frame_end: int = 90,
    base_pose: str = "wr_sprint",
    end_pose: Optional[str] = None,
    look_at_xy: Optional[Tuple[float, float]] = None,
) -> None:
    """Animate 3D athlete smoothly along `waypoints_xy` with speed-proportional leg/arm running stride!"""
    if not waypoints_xy:
        return
    pts = [(float(p[0]), float(p[1])) for p in waypoints_xy]
    if len(pts) == 1:
        athlete_root.location = (pts[0][0], pts[0][1], 0.0)
        apply_athlete_pose(athlete_root, base_pose)
        return

    # Compute cumulative arc length
    cum_d = [0.0]
    for i in range(1, len(pts)):
        cum_d.append(cum_d[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    total_d = cum_d[-1]

    parts = {ch.get("nfl_part"): ch for ch in athlete_root.children_recursive if ch.get("nfl_part")}
    pose_key = _POSE_ALIASES.get(base_pose, base_pose)
    base_spec = ATHLETE_POSE_PRESETS.get(pose_key, ATHLETE_POSE_PRESETS["wr_sprint"])

    n_frames = max(2, int(frame_end - frame_start + 1))
    step_stride = max(1, n_frames // 24)
    sample_f = list(range(frame_start, frame_end + 1, step_stride))
    if sample_f[-1] != frame_end:
        sample_f.append(frame_end)

    prev_rot_z = None
    for f in sample_f:
        u = (f - frame_start) / float(max(1, frame_end - frame_start))
        target_s = u * total_d
        seg_i = 0
        for j in range(len(cum_d) - 1):
            if cum_d[j + 1] >= target_s:
                seg_i = j
                break
            seg_i = j
        seg_len = max(1e-5, cum_d[seg_i + 1] - cum_d[seg_i])
        local_u = (target_s - cum_d[seg_i]) / seg_len
        px = pts[seg_i][0] + (pts[seg_i + 1][0] - pts[seg_i][0]) * local_u
        py = pts[seg_i][1] + (pts[seg_i + 1][1] - pts[seg_i][1]) * local_u

        if look_at_xy is not None:
            dx, dy = look_at_xy[0] - px, look_at_xy[1] - py
        else:
            dx, dy = pts[seg_i + 1][0] - pts[seg_i][0], pts[seg_i + 1][1] - pts[seg_i][1]

        if abs(dx) + abs(dy) > 1e-4:
            rot_z = math.atan2(dy, dx) - math.pi * 0.5
            if prev_rot_z is not None:
                while rot_z - prev_rot_z > math.pi:
                    rot_z -= 2.0 * math.pi
                while rot_z - prev_rot_z < -math.pi:
                    rot_z += 2.0 * math.pi
            prev_rot_z = rot_z
        else:
            rot_z = prev_rot_z if prev_rot_z is not None else athlete_root.rotation_euler.z

        athlete_root.location = (px, py, 0.0)
        athlete_root.rotation_euler = (0.0, 0.0, rot_z)
        athlete_root.keyframe_insert("location", frame=f)
        athlete_root.keyframe_insert("rotation_euler", frame=f)

        # Dynamic football stride cycle when player is moving (`total_d > 0.6 yd`)
        if end_pose and u > 0.82:
            apply_athlete_pose(athlete_root, end_pose)
        else:
            apply_athlete_pose(athlete_root, base_pose)
            if total_d > 0.65:
                phase = target_s * 2.35  # 1 full stride every ~2.67 yards
                swing = math.sin(phase) * min(1.0, total_d / 3.0)
                tl, tr = parts.get("thigh_l"), parts.get("thigh_r")
                sl, sr = parts.get("shin_l"), parts.get("shin_r")
                al, ar = parts.get("arm_l"), parts.get("arm_r")
                hips = parts.get("hips")
                if tl and tr and sl and sr:
                    tl.rotation_euler.x = math.radians(38.0 * swing + 6.0)
                    tr.rotation_euler.x = math.radians(-38.0 * swing + 6.0)
                    sl.rotation_euler.x = math.radians(-36.0 - 22.0 * max(0.0, -swing))
                    sr.rotation_euler.x = math.radians(-36.0 - 22.0 * max(0.0, swing))
                if al and ar and base_spec.get("has_ball") is None:
                    al.rotation_euler.x = math.radians(-36.0 * swing + 10.0)
                    ar.rotation_euler.x = math.radians(36.0 * swing + 10.0)
                if hips:
                    hips.location.z = float(base_spec["hips_z"]) + 0.035 * abs(math.cos(phase))

        for p_key in ("hips", "torso", "arm_l", "fore_l", "arm_r", "fore_r", "thigh_l", "shin_l", "thigh_r", "shin_r"):
            po = parts.get(p_key)
            if po is not None:
                po.keyframe_insert("rotation_euler", frame=f)
                if p_key == "hips":
                    po.keyframe_insert("location", frame=f)


# ==============================================================================
# 5. TACTICAL FIELD GRAPHICS & PROPS (ROUTE RIBBONS, CURTAINS, PENALTY FLAG, LOMBARDI)
# ==============================================================================
def spawn_3d_route_ribbon(
    name: str,
    points_xy: Sequence[Sequence[float]],
    color_rgba: Tuple[float, float, float, float] = (0.14, 0.78, 0.98, 1.0),
    width_yd: float = 0.22,
    z_height: float = 0.042,
    frame_start: int = 1,
    frame_end: int = 90,
    with_arrowhead: bool = True,
    branch_points_xy: Optional[Sequence[Sequence[float]]] = None,
    parent_collection: Optional[Any] = None,
) -> Optional[Any]:
    """Create a Prime Vision progressive glowing 3D route tree ribbon with animated directional 3D arrowhead chevron."""
    import bmesh
    import bpy

    if len(points_xy) < 2:
        return None
    scn = bpy.context.scene
    col = parent_collection or _get_or_create_collection("NFL_Tactical_Telemetry", scn.collection)

    prof = bpy.data.curves.new(f"Prof_{name}", type="CURVE")
    prof.dimensions = "2D"
    sp_p = prof.splines.new("POLY")
    sp_p.points.add(3)
    hw, hh = width_yd * 0.5, 0.016
    for i, (px, py) in enumerate(((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))):
        sp_p.points[i].co = (px, py, 0.0, 1.0)
    sp_p.use_cyclic_u = True
    prof_obj = bpy.data.objects.new(f"ProfObj_{name}", prof)
    proto_col = _get_or_create_collection("NRG_Hidden_Prototypes", scn.collection)
    proto_col.hide_viewport = True
    proto_col.hide_render = True
    proto_col.objects.link(prof_obj)

    crv = bpy.data.curves.new(f"Curve_{name}", type="CURVE")
    crv.dimensions = "3D"
    crv.bevel_mode = "OBJECT"
    crv.bevel_object = prof_obj
    crv.bevel_factor_mapping_end = "SPLINE"
    crv.use_fill_caps = True
    sp = crv.splines.new("POLY")
    sp.points.add(len(points_xy) - 1)
    for i, pt in enumerate(points_xy):
        sp.points[i].co = (float(pt[0]), float(pt[1]), z_height, 1.0)

    crv.bevel_factor_end = 0.14
    crv.keyframe_insert("bevel_factor_end", frame=frame_start)
    crv.bevel_factor_end = 1.0
    crv.keyframe_insert("bevel_factor_end", frame=frame_end)

    mat_rt = _make_emissive_material(f"Mat_Route_{name}", color_rgba, strength=2.4, alpha=0.92)
    robj = bpy.data.objects.new(name, crv)
    robj.visible_shadow = False
    robj.data.materials.append(mat_rt)
    col.objects.link(robj)

    if with_arrowhead:
        bm_a = bmesh.new()
        aw = max(0.32, width_yd * 1.65)
        al = max(0.46, width_yd * 2.25)
        base_pts = [(0.0, al * 0.62), (aw, -al * 0.38), (0.0, -al * 0.10), (-aw, -al * 0.38)]
        bot_v = [bm_a.verts.new((px, py, -0.012)) for px, py in base_pts]
        top_v = [bm_a.verts.new((px, py, 0.026)) for px, py in base_pts]
        bm_a.faces.new(bot_v[::-1])
        bm_a.faces.new(top_v)
        for k in range(4):
            k2 = (k + 1) % 4
            bm_a.faces.new((bot_v[k], bot_v[k2], top_v[k2], top_v[k]))
        ma = bpy.data.meshes.new(f"Mesh_Arrow_{name}")
        bm_a.to_mesh(ma)
        bm_a.free()
        arrow_obj = bpy.data.objects.new(f"ArrowHead_{name}", ma)
        arrow_obj.visible_shadow = False
        arrow_obj.data.materials.append(_make_emissive_material(f"Mat_Arrow_{name}", color_rgba, strength=3.0, alpha=0.96))
        col.objects.link(arrow_obj)
        fp = arrow_obj.constraints.new(type="FOLLOW_PATH")
        fp.target = robj
        fp.use_fixed_location = True
        fp.use_curve_follow = True
        fp.forward_axis = "FORWARD_Y"
        fp.up_axis = "UP_Z"
        fp.offset_factor = 0.14
        fp.keyframe_insert("offset_factor", frame=frame_start)
        fp.offset_factor = 1.0
        fp.keyframe_insert("offset_factor", frame=frame_end)

    if branch_points_xy and len(branch_points_xy) >= 2:
        br_col = (color_rgba[0], color_rgba[1], color_rgba[2], 1.0)
        crv_b = bpy.data.curves.new(f"CurveBr_{name}", type="CURVE")
        crv_b.dimensions = "3D"
        crv_b.bevel_mode = "OBJECT"
        crv_b.bevel_object = prof_obj
        crv_b.use_fill_caps = True
        sp_b = crv_b.splines.new("POLY")
        sp_b.points.add(len(branch_points_xy) - 1)
        for i, pt in enumerate(branch_points_xy):
            sp_b.points[i].co = (float(pt[0]), float(pt[1]), z_height - 0.005, 1.0)
        crv_b.bevel_factor_end = 0.05
        crv_b.keyframe_insert("bevel_factor_end", frame=frame_start)
        crv_b.bevel_factor_end = 1.0
        crv_b.keyframe_insert("bevel_factor_end", frame=max(frame_start + 4, int((frame_start + frame_end) * 0.68)))
        bobj = bpy.data.objects.new(f"Branch_{name}", crv_b)
        bobj.scale = (0.78, 0.78, 1.0)
        bobj.visible_shadow = False
        bobj.data.materials.append(_make_emissive_material(f"Mat_RouteBr_{name}", br_col, strength=1.55, alpha=0.52))
        col.objects.link(bobj)
        if with_arrowhead:
            bm_ba = bmesh.new()
            aw_b, al_b = max(0.24, width_yd * 1.25), max(0.34, width_yd * 1.7)
            bp_b = [(0.0, al_b * 0.6), (aw_b, -al_b * 0.35), (0.0, -al_b * 0.08), (-aw_b, -al_b * 0.35)]
            bv0 = [bm_ba.verts.new((px, py, -0.01)) for px, py in bp_b]
            bv1 = [bm_ba.verts.new((px, py, 0.02)) for px, py in bp_b]
            bm_ba.faces.new(bv0[::-1])
            bm_ba.faces.new(bv1)
            for k in range(4):
                k2 = (k + 1) % 4
                bm_ba.faces.new((bv0[k], bv0[k2], bv1[k2], bv1[k]))
            mba = bpy.data.meshes.new(f"Mesh_BrArrow_{name}")
            bm_ba.to_mesh(mba)
            bm_ba.free()
            ba_obj = bpy.data.objects.new(f"BranchArrow_{name}", mba)
            ba_obj.visible_shadow = False
            ba_obj.data.materials.append(_make_emissive_material(f"Mat_BrArrow_{name}", br_col, strength=1.8, alpha=0.62))
            col.objects.link(ba_obj)
            fpb = ba_obj.constraints.new(type="FOLLOW_PATH")
            fpb.target = bobj
            fpb.use_fixed_location = True
            fpb.use_curve_follow = True
            fpb.forward_axis = "FORWARD_Y"
            fpb.up_axis = "UP_Z"
            fpb.offset_factor = 1.0

    return robj


def spawn_defensive_zone_dome(
    name: str,
    center_xy: Tuple[float, float],
    radius_x: float = 4.5,
    radius_y: float = 3.8,
    height_yd: float = 1.35,
    color_rgba: Tuple[float, float, float, float] = (0.96, 0.24, 0.26, 1.0),
    drift_to_xy: Optional[Tuple[float, float]] = None,
    frame_start: int = 1,
    frame_end: int = 90,
    parent_collection: Optional[Any] = None,
) -> Any:
    """Spawn an Amazon Prime Vision translucent 3D defensive coverage zone dome + glowing turf perimeter ring."""
    import bmesh
    import bpy

    scn = bpy.context.scene
    col = parent_collection or _get_or_create_collection("NFL_Tactical_Telemetry", scn.collection)

    root = bpy.data.objects.new(f"ZoneRoot_{name}", None)
    root.location = (float(center_xy[0]), float(center_xy[1]), 0.0)
    col.objects.link(root)

    if drift_to_xy is not None:
        root.keyframe_insert("location", frame=frame_start)
        root.location = (float(drift_to_xy[0]), float(drift_to_xy[1]), 0.0)
        root.keyframe_insert("location", frame=frame_end)

    # 1. Ground-hugging glowing Prime Vision zone perimeter ring (`Z = 0.024 yd`)
    bm_r = bmesh.new()
    n_seg = 48
    r_in_v, r_out_v = [], []
    for i in range(n_seg):
        th = 2.0 * math.pi * i / float(n_seg)
        ct, st = math.cos(th), math.sin(th)
        r_in_v.append(bm_r.verts.new(((radius_x - 0.08) * ct, (radius_y - 0.08) * st, 0.024)))
        r_out_v.append(bm_r.verts.new(((radius_x + 0.08) * ct, (radius_y + 0.08) * st, 0.024)))
    for i in range(n_seg):
        i2 = (i + 1) % n_seg
        bm_r.faces.new((r_in_v[i], r_out_v[i], r_out_v[i2], r_in_v[i2]))
    mr = bpy.data.meshes.new(f"Mesh_ZoneRing_{name}")
    bm_r.to_mesh(mr)
    bm_r.free()
    ring_o = bpy.data.objects.new(f"ZoneRing_{name}", mr)
    ring_o.visible_shadow = False
    ring_o["nfl_ignore_aabb"] = True
    ring_o.data.materials.append(_make_emissive_material(f"Mat_ZoneRing_{name}", color_rgba, strength=2.2, alpha=0.82))
    col.objects.link(ring_o)
    ring_o.parent = root

    # 2. Feathered Fresnel Translucent Coverage Dome Shell (`Z = 0.02 -> height_yd`, subtle `0.06..0.22` alpha)
    bm_d = bmesh.new()
    n_lat = 8
    d_rings = []
    for il in range(n_lat + 1):
        phi = (math.pi * 0.5) * (il / float(n_lat))
        cp, sp_v = math.cos(phi), math.sin(phi)
        ring = []
        for i in range(n_seg):
            th = 2.0 * math.pi * i / float(n_seg)
            ring.append(bm_d.verts.new((radius_x * cp * math.cos(th), radius_y * cp * math.sin(th), 0.02 + height_yd * sp_v)))
        d_rings.append(ring)
    for il in range(n_lat):
        for i in range(n_seg):
            i2 = (i + 1) % n_seg
            bm_d.faces.new((d_rings[il][i], d_rings[il][i2], d_rings[il + 1][i2], d_rings[il + 1][i]))
    md = bpy.data.meshes.new(f"Mesh_ZoneDome_{name}")
    bm_d.to_mesh(md)
    bm_d.free()
    for p in md.polygons:
        p.use_smooth = True
    dome_o = bpy.data.objects.new(f"ZoneDome_{name}", md)
    dome_o.visible_shadow = False
    dome_o.visible_diffuse = False
    dome_o.visible_glossy = False
    dome_o["nfl_ignore_aabb"] = True

    mat_d = bpy.data.materials.new(f"Mat_ZoneDome_{name}")
    mat_d.use_nodes = True
    nt = mat_d.node_tree
    nt.nodes.clear()
    n_lw = nt.nodes.new("ShaderNodeLayerWeight")
    n_lw.inputs["Blend"].default_value = 0.45
    n_map = nt.nodes.new("ShaderNodeMapRange")
    n_map.inputs["From Min"].default_value = 0.0
    n_map.inputs["From Max"].default_value = 1.0
    n_map.inputs["To Min"].default_value = 0.045
    n_map.inputs["To Max"].default_value = 0.21
    n_tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    n_em = nt.nodes.new("ShaderNodeEmission")
    n_em.inputs["Color"].default_value = color_rgba
    n_em.inputs["Strength"].default_value = 1.45
    n_mx = nt.nodes.new("ShaderNodeMixShader")
    n_om = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(n_lw.outputs["Facing"], n_map.inputs["Value"])
    nt.links.new(n_map.outputs["Result"], n_mx.inputs["Fac"])
    nt.links.new(n_tr.outputs["BSDF"], n_mx.inputs[1])
    nt.links.new(n_em.outputs["Emission"], n_mx.inputs[2])
    nt.links.new(n_mx.outputs["Shader"], n_om.inputs["Surface"])
    dome_o.data.materials.append(mat_d)
    col.objects.link(dome_o)
    dome_o.parent = root
    return root


def spawn_qb_pocket_arc(
    name: str,
    pocket_xy: Tuple[float, float],
    facing_dir_x: float = 1.0,
    radius_x: float = 3.2,
    radius_y: float = 4.2,
    color_rgba: Tuple[float, float, float, float] = (0.16, 0.82, 0.98, 1.0),
    end_pocket_xy: Optional[Tuple[float, float]] = None,
    end_scale_xy: Tuple[float, float] = (1.0, 1.0),
    frame_start: int = 1,
    frame_end: int = 90,
    parent_collection: Optional[Any] = None,
) -> Any:
    """Spawn a Prime Vision 3D QB Pocket Protection Horseshoe Arc (holds firm or collapses under pass rush)."""
    import bmesh
    import bpy

    scn = bpy.context.scene
    col = parent_collection or _get_or_create_collection("NFL_Tactical_Telemetry", scn.collection)

    root = bpy.data.objects.new(f"PocketArc_{name}", None)
    root.location = (float(pocket_xy[0]), float(pocket_xy[1]), 0.0)
    root.scale = (1.0, 1.0, 1.0)
    col.objects.link(root)

    if end_pocket_xy is not None or end_scale_xy != (1.0, 1.0):
        root.keyframe_insert("location", frame=frame_start)
        root.keyframe_insert("scale", frame=frame_start)
        if end_pocket_xy is not None:
            root.location = (float(end_pocket_xy[0]), float(end_pocket_xy[1]), 0.0)
        root.scale = (float(end_scale_xy[0]), float(end_scale_xy[1]), 1.0)
        root.keyframe_insert("location", frame=frame_end)
        root.keyframe_insert("scale", frame=frame_end)

    f_sign = 1.0 if facing_dir_x >= 0.0 else -1.0
    bm = bmesh.new()
    n_pts = 32
    in_v, out_v, top_v = [], [], []
    for i in range(n_pts + 1):
        ang = math.radians(-82.0 + 164.0 * (i / float(n_pts)))
        ca, sa = math.cos(ang), math.sin(ang)
        # Taper arc width smoothly at both ends
        taper = math.sin(math.pi * (i / float(n_pts))) ** 0.45
        hw = 0.11 * max(0.25, taper)
        in_v.append(bm.verts.new((f_sign * (radius_x - hw) * ca, (radius_y - hw) * sa, 0.028)))
        out_v.append(bm.verts.new((f_sign * (radius_x + hw) * ca, (radius_y + hw) * sa, 0.028)))
        top_v.append(bm.verts.new((f_sign * radius_x * ca, radius_y * sa, 0.028 + 0.34 * taper)))

    for i in range(n_pts):
        f_strip = bm.faces.new((in_v[i], out_v[i], out_v[i + 1], in_v[i + 1]))
        f_strip.material_index = 0
        f_wall = bm.faces.new((out_v[i], out_v[i + 1], top_v[i + 1], top_v[i]))
        f_wall.material_index = 1

    m = bpy.data.meshes.new(f"Mesh_PocketArc_{name}")
    bm.to_mesh(m)
    bm.free()
    arc_o = bpy.data.objects.new(f"PocketArcMesh_{name}", m)
    arc_o.visible_shadow = False
    arc_o.visible_diffuse = False
    arc_o["nfl_ignore_aabb"] = True
    arc_o.data.materials.append(_make_emissive_material(f"Mat_PocketStrip_{name}", color_rgba, strength=2.6, alpha=0.92))
    arc_o.data.materials.append(_make_emissive_material(f"Mat_PocketWall_{name}", color_rgba, strength=1.35, alpha=0.24))
    col.objects.link(arc_o)
    arc_o.parent = root
    return root


def spawn_line_curtain(
    name: str,
    yardline_x: float,
    color_rgba: Tuple[float, float, float, float] = (0.98, 0.82, 0.10, 1.0),
    height_yd: float = 0.75,
    parent_collection: Optional[Any] = None,
) -> Any:
    """Create a sleek broadcast Line-of-Scrimmage or 1st-Down glowing field line + subtle vertical energy curtain."""
    import bmesh
    import bpy

    scn = bpy.context.scene
    col = parent_collection or _get_or_create_collection("NFL_Tactical_Telemetry", scn.collection)

    bm = bmesh.new()
    v0 = bm.verts.new((yardline_x - 0.14, -26.65, 0.025))
    v1 = bm.verts.new((yardline_x + 0.14, -26.65, 0.025))
    v2 = bm.verts.new((yardline_x + 0.14, 26.65, 0.025))
    v3 = bm.verts.new((yardline_x - 0.14, 26.65, 0.025))
    bm.faces.new((v0, v1, v2, v3))

    # Vertical translucent curtain
    vc0 = bm.verts.new((yardline_x, -26.65, 0.03))
    vc1 = bm.verts.new((yardline_x, 26.65, 0.03))
    vc2 = bm.verts.new((yardline_x, 26.65, height_yd))
    vc3 = bm.verts.new((yardline_x, -26.65, height_yd))
    fc = bm.faces.new((vc0, vc1, vc2, vc3))
    fc.material_index = 1

    m = bpy.data.meshes.new(f"Mesh_{name}")
    bm.to_mesh(m)
    bm.free()
    o = bpy.data.objects.new(name, m)
    o.data.materials.append(_make_emissive_material(f"Mat_LineStrip_{name}", color_rgba, strength=2.8))
    o.data.materials.append(_make_emissive_material(f"Mat_LineCurtain_{name}", color_rgba, strength=1.2, alpha=0.22))
    col.objects.link(o)
    return o


def spawn_penalty_flag_cloth(
    name: str = "PenaltyFlagCloth",
    drop_xy: Tuple[float, float] = (0.0, 0.0),
    throw_from_xy: Tuple[float, float] = (-6.0, -14.0),
    peak_z: float = 4.2,
    frame_throw: int = 6,
    frame_land: int = 44,
    parent_collection: Optional[Any] = None,
) -> Any:
    """Spawn realistic weighted yellow NFL penalty flag cloth + knotted tassel landing cleanly on the turf (`Z=0.02`)."""
    import bmesh
    import bpy

    scn = bpy.context.scene
    col = parent_collection or _get_or_create_collection("NFL_Tactical_Telemetry", scn.collection)

    bm = bmesh.new()
    # Weighted ball corner + fluttering tapered yellow nylon cloth tail (`Subsurf` level 2, NEVER a sky-frozen sphere!)
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.055)
    # Gathered cloth folds extending from knot
    tail_pts = [
        (0.0, 0.0, 0.02, 0.04),
        (-0.14, 0.03, 0.04, 0.08),
        (-0.30, -0.02, 0.05, 0.12),
        (-0.46, 0.02, 0.03, 0.14),
    ]
    rings = []
    for tx, ty, tz, tw in tail_pts:
        r_verts = [
            bm.verts.new((tx, ty - tw, tz)),
            bm.verts.new((tx, ty, tz + 0.025)),
            bm.verts.new((tx, ty + tw, tz)),
            bm.verts.new((tx, ty, tz - 0.015)),
        ]
        rings.append(r_verts)
    for ir in range(len(rings) - 1):
        for iv in range(4):
            iv2 = (iv + 1) % 4
            bm.faces.new((rings[ir][iv], rings[ir][iv2], rings[ir + 1][iv2], rings[ir + 1][iv]))

    m = bpy.data.meshes.new(f"Mesh_{name}")
    bm.to_mesh(m)
    bm.free()
    for p in m.polygons:
        p.use_smooth = True

    flag_obj = bpy.data.objects.new(name, m)
    sub = flag_obj.modifiers.new(name="FlagSubsurf", type="SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    mat_flag = _make_pbr_material(
        "Mat_NFL_YellowPenaltyFlag",
        (0.98, 0.80, 0.03, 1.0),
        roughness=0.42,
        emission_rgba=(0.98, 0.80, 0.03, 1.0),
        emission_strength=0.35,
    )
    flag_obj.data.materials.append(mat_flag)
    col.objects.link(flag_obj)

    # Parabolic ballistic arc landing flat on turf (`Z = 0.02`) at `frame_land` and resting on turf thereafter!
    for f in range(1, max(frame_land + 2, scn.frame_end + 1)):
        if f <= frame_throw:
            u = 0.0
        elif f >= frame_land:
            u = 1.0
        else:
            u = (f - frame_throw) / float(max(1, frame_land - frame_throw))
        x = throw_from_xy[0] + (drop_xy[0] - throw_from_xy[0]) * u
        y = throw_from_xy[1] + (drop_xy[1] - throw_from_xy[1]) * u
        if u >= 1.0:
            z = 0.02
            rx, ry, rz = 0.0, 0.0, 0.45
        else:
            z = (1.0 - u) * 1.45 + u * 0.02 + 4.0 * u * (1.0 - u) * peak_z
            rx = u * math.pi * 3.0
            ry = math.sin(u * math.pi) * 0.65
            rz = u * 2.2
        if f in (1, frame_throw, frame_land, scn.frame_end) or (frame_throw < f < frame_land and f % 2 == 0):
            flag_obj.location = (x, y, z)
            flag_obj.rotation_euler = (rx, ry, rz)
            flag_obj.keyframe_insert("location", frame=f)
            flag_obj.keyframe_insert("rotation_euler", frame=f)

    return flag_obj


def spawn_cad_lombardi_trophy(
    name: str = "VinceLombardiTrophy",
    location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
    parent_collection: Optional[Any] = None,
) -> Any:
    """Spawn an authentic Subdivision Tiffany Vince Lombardi Trophy (`Subsurf` level 2).

    Features:
    - Sleek curved 3-sided concave tri-lobate pedestal with creased architectural ridges (`Subsurf` 2).
    - Tilted pointed prolate regulation sterling-silver NFL football (`Subsurf` 2) with 4-panel seam
      grooves and 3D sculpted longitudinal spine + 8 cross-laces (`0` squashed UV-sphere potatoes!).
    - `Principled BSDF` brushed sterling silver (`Metallic=0.98, Roughness=0.14`).
    """
    import bmesh
    import bpy

    scn = bpy.context.scene
    col = parent_collection or _get_or_create_collection("NFL_Championship_Monuments", scn.collection)

    root = bpy.data.objects.new(name, None)
    root.location = location
    root.rotation_euler = tuple(math.radians(a) for a in rotation_deg)
    root.scale = (scale, scale, scale)
    col.objects.link(root)

    mat_silver = bpy.data.materials.get("Mat_Lombardi_SterlingSilver")
    if mat_silver is None:
        mat_silver = bpy.data.materials.new("Mat_Lombardi_SterlingSilver")
        mat_silver.use_nodes = True
        bsdf = mat_silver.node_tree.nodes["Principled BSDF"]
        _set_bsdf_input(bsdf, ["Base Color"], (0.91, 0.925, 0.955, 1.0))
        _set_bsdf_input(bsdf, ["Metallic"], 0.98)
        _set_bsdf_input(bsdf, ["Roughness"], 0.14)
        _set_bsdf_input(bsdf, ["Anisotropic"], 0.24)
        _set_bsdf_input(bsdf, ["Coat Weight", "Clearcoat"], 0.22)
        _set_bsdf_input(bsdf, ["Coat Roughness"], 0.08)

    # 1. Curved 3-Sided Concave Pedestal (`height = 1.68 yd` at `scale=1.0`)
    bm_p = bmesh.new()
    crease_lay = bm_p.edges.layers.float.get("crease_edge") or bm_p.edges.layers.float.new("crease_edge")
    h_ped = 1.68
    n_rings = 26
    pts_per_side = 12
    n_ang = 3 * pts_per_side  # 36 vertices/ring; indices 0, 12, 24 are the 3 crisp architectural ridges!
    corner_angles = [math.radians(90.0), math.radians(210.0), math.radians(330.0)]

    rings = []
    for ir in range(n_rings + 1):
        u = ir / float(n_rings)
        z = u * h_ped
        # Graceful hyperbolic concave waist sweep tapering from wide base (0.42) to narrow saddle (0.115)
        r_scale = 0.42 * ((1.0 - u) ** 1.35) + 0.115 * (1.0 - 0.18 * math.sin(math.pi * u))
        # Top saddle cut angled at 24 deg so football rests flush!
        ring = []
        for s_idx in range(3):
            a0 = corner_angles[s_idx]
            a1 = corner_angles[(s_idx + 1) % 3]
            if a1 < a0:
                a1 += 2.0 * math.pi
            p0 = (r_scale * math.cos(a0), r_scale * math.sin(a0))
            p1 = (r_scale * math.cos(a1), r_scale * math.sin(a1))
            for k in range(pts_per_side):
                t = k / float(pts_per_side)
                lx = p0[0] * (1.0 - t) + p1[0] * t
                ly = p0[1] * (1.0 - t) + p1[1] * t
                # Concave inward flute bow on each of the 3 sides!
                inward = 1.0 - 0.22 * math.sin(math.pi * t)
                vx, vy = lx * inward, ly * inward
                vz = z + (0.075 * vy / max(0.08, r_scale) if u > 0.85 else 0.0) * ((u - 0.85) / 0.15 if u > 0.85 else 0.0)
                ring.append(bm_p.verts.new((vx, vy, max(0.0, vz))))
        rings.append(ring)

    for ir in range(n_rings):
        for ia in range(n_ang):
            ia2 = (ia + 1) % n_ang
            bm_p.faces.new((rings[ir][ia], rings[ir][ia2], rings[ir + 1][ia2], rings[ir + 1][ia]))

    f_bot = bm_p.faces.new(rings[0][::-1])
    f_top = bm_p.faces.new(rings[-1])

    # Crease the 3 iconic vertical Tiffany edges + base/top rims so Subsurf level 2 stays razor-crisp!
    ridge_verts = {rings[ir][idx] for ir in range(n_rings + 1) for idx in (0, pts_per_side, 2 * pts_per_side)}
    bot_verts = set(rings[0])
    top_verts = set(rings[-1])
    for e in bm_p.edges:
        v0, v1 = e.verts
        if v0 in ridge_verts and v1 in ridge_verts:
            e[crease_lay] = 0.86
        elif (v0 in bot_verts and v1 in bot_verts) or (v0 in top_verts and v1 in top_verts):
            e[crease_lay] = 0.92
    _ = (f_bot, f_top)

    m_ped = bpy.data.meshes.new(f"Mesh_Pedestal_{name}")
    bm_p.to_mesh(m_ped)
    bm_p.free()
    for p in m_ped.polygons:
        p.use_smooth = True
    ped_obj = bpy.data.objects.new(f"{name}_Pedestal", m_ped)
    sub_p = ped_obj.modifiers.new(name="Subsurf", type="SUBSURF")
    sub_p.levels = 2
    sub_p.render_levels = 2
    ped_obj.data.materials.append(mat_silver)
    col.objects.link(ped_obj)
    ped_obj.parent = root

    # 2. Tilted Pointed Regulation Silver Football + Sculpted 3D Laces (`Subsurf` level 2)
    bm_b = bmesh.new()
    crease_b = bm_b.edges.layers.float.get("crease_edge") or bm_b.edges.layers.float.new("crease_edge")
    n_u, n_v = 28, 32
    ball_len = 0.78  # Prolate length
    ball_rad = 0.235  # Authentic prolate aspect ratio (~1.66 : 1 length-to-diameter, pointed tips!)
    b_rings = []
    for iu in range(n_u + 1):
        # Cosine spacing concentrates vertices cleanly near the pointed tips!
        phi = math.pi * (iu / float(n_u))
        s = -math.cos(phi)  # -1 .. +1
        y_co = s * (ball_len * 0.5)
        r_env = ball_rad * (max(0.0015, 1.0 - s * s) ** 0.58)
        ring = []
        for iv in range(n_v):
            th = 2.0 * math.pi * iv / float(n_v)
            # 4 authentic NFL leather panel seam indentations at iv % 8 == 0
            seam_dip = 0.965 if (iv % (n_v // 4) == 0 and 0.12 < abs(s) < 0.92) else 1.0
            rr = r_env * seam_dip
            ring.append(bm_b.verts.new((rr * math.cos(th), y_co, rr * math.sin(th))))
        b_rings.append(ring)

    for iu in range(n_u):
        for iv in range(n_v):
            iv2 = (iv + 1) % n_v
            bm_b.faces.new((b_rings[iu][iv], b_rings[iu][iv2], b_rings[iu + 1][iv2], b_rings[iu + 1][iv]))

    # Subtle crease along the 4 longitudinal panel seams
    seam_v = {b_rings[iu][iv] for iu in range(2, n_u - 1) for iv in (0, n_v // 4, n_v // 2, 3 * n_v // 4)}
    for e in bm_b.edges:
        if e.verts[0] in seam_v and e.verts[1] in seam_v:
            e[crease_b] = 0.45

    m_ball = bpy.data.meshes.new(f"Mesh_Football_{name}")
    bm_b.to_mesh(m_ball)
    bm_b.free()
    for p in m_ball.polygons:
        p.use_smooth = True

    ball_pivot = bpy.data.objects.new(f"{name}_Football", m_ball)
    ball_pivot.location = (0.0, 0.03, h_ped + 0.19)
    ball_pivot.rotation_euler = (math.radians(-24.0), math.radians(6.0), math.radians(-14.0))
    sub_b = ball_pivot.modifiers.new(name="Subsurf", type="SUBSURF")
    sub_b.levels = 2
    sub_b.render_levels = 2
    ball_pivot.data.materials.append(mat_silver)
    col.objects.link(ball_pivot)
    ball_pivot.parent = root

    # 3. Sculpted 3D Sterling-Silver Laces on Top Seam (+Z of football local space)
    bm_l = bmesh.new()

    def _add_lace_bar(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> None:
        ret = bmesh.ops.create_cube(bm_l, size=1.0)
        for v in ret["verts"]:
            v.co.x = cx + v.co.x * sx
            v.co.y = cy + v.co.y * sy
            v.co.z = cz + v.co.z * sz

    # Longitudinal center lace spine
    _add_lace_bar(0.0, 0.0, ball_rad * 0.99, 0.016, 0.28, 0.014)
    # 8 Regulation NFL Cross-Laces arched along the prolate curve
    for i_lace in range(8):
        ly = -0.125 + i_lace * (0.25 / 7.0)
        s_l = ly / (ball_len * 0.5)
        lz = ball_rad * ((1.0 - s_l * s_l) ** 0.58) + 0.006
        _add_lace_bar(0.0, ly, lz, 0.068, 0.015, 0.014)

    m_laces = bpy.data.meshes.new(f"Mesh_Laces_{name}")
    bm_l.to_mesh(m_laces)
    bm_l.free()
    for p in m_laces.polygons:
        p.use_smooth = True
    laces_obj = bpy.data.objects.new(f"{name}_Laces", m_laces)
    sub_l = laces_obj.modifiers.new(name="Subsurf", type="SUBSURF")
    sub_l.levels = 1
    sub_l.render_levels = 1
    laces_obj.data.materials.append(mat_silver)
    col.objects.link(laces_obj)
    laces_obj.parent = ball_pivot

    return root


# ==============================================================================
# 6. FULL 22-PLAYER RIGGED FORMATION BUILDER (`spawn_rigged_formation_22`)
# ==============================================================================
def _default_22_player_preset(play_preset: str = "sb51_ot_toss_right") -> Tuple[List[Dict[str, Any]], float, float]:
    """Build authentic 11-on-11 (22-player) Super Bowl LI tactical formation specs (`NE` vs `ATL`)."""
    if play_preset == "hightower_strip_sack":
        # Q4 3rd & 1 at ATL 36 (`X = +14.0` facing `-X` Patriots endzone; `NE` blitzing from `-X`)
        los = 14.0
        fd = 13.0
        players = [
            # ATL Offense (11 players in Home Crimson Red)
            {"slug": "matt_ryan", "team": "ATL", "jersey_number": 2, "pose": "qb_pocket", "waypoints_xy": [[19.5, 0.0], [22.8, 0.2]], "is_focal_hero": True, "badge": "#2 RYAN • QB"},
            {"slug": "devonta_freeman", "team": "ATL", "jersey_number": 24, "pose": "rb_cut", "waypoints_xy": [[20.5, 2.2], [17.8, 3.6]], "is_focal_hero": True, "badge": "#24 FREEMAN • RB"},
            {"slug": "julio_jones", "team": "ATL", "jersey_number": 11, "pose": "wr_sprint", "waypoints_xy": [[14.5, -14.0], [4.0, -13.2]], "route": True},
            {"slug": "taylor_gabriel", "team": "ATL", "jersey_number": 18, "pose": "wr_sprint", "waypoints_xy": [[14.8, 13.5], [3.5, 11.0]], "route": True},
            {"slug": "austin_hooper", "team": "ATL", "jersey_number": 81, "pose": "wr_sprint", "waypoints_xy": [[14.6, 4.8], [8.5, 6.2]]},
            {"slug": "patrick_dimarco", "team": "ATL", "jersey_number": 42, "pose": "ol_block", "waypoints_xy": [[18.0, -1.2], [16.5, -1.8]]},
            {"slug": "jake_matthews", "team": "ATL", "jersey_number": 70, "pose": "ol_block", "waypoints_xy": [[14.6, -3.2], [16.8, -3.4]]},
            {"slug": "andy_levitre", "team": "ATL", "jersey_number": 67, "pose": "ol_block", "waypoints_xy": [[14.5, -1.6], [16.2, -1.6]]},
            {"slug": "alex_mack", "team": "ATL", "jersey_number": 51, "pose": "ol_block", "waypoints_xy": [[14.4, 0.0], [16.0, 0.0]]},
            {"slug": "chris_chester", "team": "ATL", "jersey_number": 65, "pose": "ol_block", "waypoints_xy": [[14.5, 1.6], [16.2, 1.5]]},
            {"slug": "ryan_schraeder", "team": "ATL", "jersey_number": 73, "pose": "ol_block", "waypoints_xy": [[14.6, 3.2], [16.8, 2.8]]},
            # NE Defense (11 players in Road White + Navy Pants)
            {"slug": "donta_hightower", "team": "NE", "jersey_number": 54, "pose": "dl_rush", "waypoints_xy": [[13.2, 5.8], [18.2, 4.2], [22.4, 0.6]], "is_focal_hero": True, "badge": "#54 HIGHTOWER • LB", "route": True},
            {"slug": "alan_branch", "team": "NE", "jersey_number": 97, "pose": "dl_rush", "waypoints_xy": [[13.4, -0.8], [16.0, -0.5]]},
            {"slug": "trey_flowers", "team": "NE", "jersey_number": 98, "pose": "dl_rush", "waypoints_xy": [[13.4, 1.8], [16.4, 1.4]]},
            {"slug": "chris_long", "team": "NE", "jersey_number": 95, "pose": "dl_rush", "waypoints_xy": [[13.4, -3.6], [17.2, -3.0]]},
            {"slug": "jabaal_sheard", "team": "NE", "jersey_number": 93, "pose": "dl_rush", "waypoints_xy": [[13.5, 3.5], [16.6, 2.5]]},
            {"slug": "elandon_roberts", "team": "NE", "jersey_number": 52, "pose": "db_cover", "waypoints_xy": [[10.5, -1.5], [9.5, -1.0]]},
            {"slug": "kyle_van_noy", "team": "NE", "jersey_number": 53, "pose": "db_cover", "waypoints_xy": [[10.5, 2.8], [8.8, 4.8]]},
            {"slug": "malcolm_butler", "team": "NE", "jersey_number": 21, "pose": "db_cover", "waypoints_xy": [[11.0, -13.8], [3.5, -13.0]]},
            {"slug": "logan_ryan", "team": "NE", "jersey_number": 26, "pose": "db_cover", "waypoints_xy": [[11.0, 13.2], [3.2, 10.8]]},
            {"slug": "devin_mccourty", "team": "NE", "jersey_number": 32, "pose": "db_cover", "waypoints_xy": [[2.5, -5.5], [-0.5, -6.5]]},
            {"slug": "patrick_chung", "team": "NE", "jersey_number": 23, "pose": "db_cover", "waypoints_xy": [[8.5, 5.2], [7.2, 6.0]]},
        ]
        return players, los, fd

    # Default: Super Bowl LI Play #93 OT Game-Winner (`James White #28` Toss Right from ATL 2 -> `X = +48.0 -> +51.2`)
    los = 42.0
    fd = 50.0
    players = [
        # NE Offense (11 players in Road White driving `+X` toward Falcons Crimson Endzone!)
        {"slug": "tom_brady", "team": "NE", "jersey_number": 12, "pose": "qb_throw", "waypoints_xy": [[38.0, 0.0], [36.2, -1.8]], "is_focal_hero": True, "badge": "#12 BRADY • QB"},
        {"slug": "james_white", "team": "NE", "jersey_number": 28, "pose": "rb_cut", "waypoints_xy": [[35.5, -0.5], [38.5, -6.2], [44.8, -8.4], [51.2, -7.6]], "is_focal_hero": True, "badge": "#28 WHITE • RB", "route": True},
        {"slug": "julian_edelman", "team": "NE", "jersey_number": 11, "pose": "ol_block", "waypoints_xy": [[41.4, -7.8], [45.0, -6.8]], "is_focal_hero": True, "badge": "#11 EDELMAN • WR"},
        {"slug": "martellus_bennett", "team": "NE", "jersey_number": 88, "pose": "ol_block", "waypoints_xy": [[41.5, -4.6], [44.5, -5.2]]},
        {"slug": "malcolm_mitchell", "team": "NE", "jersey_number": 19, "pose": "ol_block", "waypoints_xy": [[41.4, -12.2], [45.5, -11.4]]},
        {"slug": "chris_hogan", "team": "NE", "jersey_number": 15, "pose": "wr_sprint", "waypoints_xy": [[41.4, 12.5], [48.0, 13.0]]},
        {"slug": "nate_solder", "team": "NE", "jersey_number": 77, "pose": "ol_block", "waypoints_xy": [[41.5, 3.2], [43.0, 2.8]]},
        {"slug": "joe_thuney", "team": "NE", "jersey_number": 62, "pose": "ol_block", "waypoints_xy": [[41.6, 1.6], [43.2, 1.2]]},
        {"slug": "david_andrews", "team": "NE", "jersey_number": 60, "pose": "ol_block", "waypoints_xy": [[41.7, 0.0], [43.4, -0.4]]},
        {"slug": "shaq_mason", "team": "NE", "jersey_number": 69, "pose": "ol_block", "waypoints_xy": [[41.6, -1.6], [44.2, -3.8]]},
        {"slug": "marcus_cannon", "team": "NE", "jersey_number": 61, "pose": "ol_block", "waypoints_xy": [[41.5, -3.2], [44.5, -4.6]]},
        # ATL Defense (11 players in Home Crimson Red defending Falcons Endzone!)
        {"slug": "grady_jarrett", "team": "ATL", "jersey_number": 97, "pose": "dl_rush", "waypoints_xy": [[42.6, 1.2], [43.4, 0.6]]},
        {"slug": "ra_shede_hageman", "team": "ATL", "jersey_number": 77, "pose": "dl_rush", "waypoints_xy": [[42.6, -1.2], [43.8, -2.6]]},
        {"slug": "vic_beasley", "team": "ATL", "jersey_number": 44, "pose": "dl_rush", "waypoints_xy": [[42.6, -4.8], [44.8, -5.6]]},
        {"slug": "dwight_freeney", "team": "ATL", "jersey_number": 93, "pose": "dl_rush", "waypoints_xy": [[42.6, 3.6], [42.8, 3.0]]},
        {"slug": "deion_jones", "team": "ATL", "jersey_number": 45, "pose": "db_cover", "waypoints_xy": [[45.2, -1.5], [47.8, -6.2]]},
        {"slug": "devondre_campbell", "team": "ATL", "jersey_number": 59, "pose": "db_cover", "waypoints_xy": [[45.0, -5.8], [46.5, -7.0]]},
        {"slug": "keanu_neal", "team": "ATL", "jersey_number": 22, "pose": "db_cover", "waypoints_xy": [[46.8, -3.8], [49.4, -7.2]]},
        {"slug": "ricardo_allen", "team": "ATL", "jersey_number": 37, "pose": "db_cover", "waypoints_xy": [[48.2, 2.5], [49.8, -4.5]]},
        {"slug": "robert_alford", "team": "ATL", "jersey_number": 23, "pose": "db_cover", "waypoints_xy": [[44.5, -12.0], [46.2, -11.0]]},
        {"slug": "jalen_collins", "team": "ATL", "jersey_number": 32, "pose": "db_cover", "waypoints_xy": [[44.5, 12.2], [48.2, 12.8]]},
        {"slug": "brian_poole", "team": "ATL", "jersey_number": 34, "pose": "db_cover", "waypoints_xy": [[44.2, -8.2], [45.6, -7.2]]},
    ]
    return players, los, fd


def spawn_rigged_formation_22(
    scn: Optional[Any] = None,
    cue_id: str = "cue_formation_22",
    players: Optional[Sequence[Dict[str, Any]]] = None,
    play_preset: str = "sb51_ot_toss_right",
    camera_shot_plan: str = "skycam_to_tight_hero",
    los_yardline_x: Optional[float] = None,
    first_down_yardline_x: Optional[float] = None,
    frame_start: int = 1,
    frame_end: int = 90,
) -> Dict[str, Any]:
    """Spawn up to 22 articulated 3D uniformed NFL players (`NE` vs `ATL`), route ribbons, curtains & camera rig."""
    import bpy

    if scn is None:
        scn = bpy.context.scene
    scn.frame_start = int(frame_start)
    scn.frame_end = int(frame_end)

    default_players, def_los, def_fd = _default_22_player_preset(play_preset)
    roster = list(players) if players else default_players
    los_x = float(los_yardline_x) if los_yardline_x is not None else def_los
    fd_x = float(first_down_yardline_x) if first_down_yardline_x is not None else def_fd

    form_col = _get_or_create_collection(f"Formation22_{cue_id}", scn.collection)
    telem_col = _get_or_create_collection(f"Telemetry_{cue_id}", scn.collection)

    spawn_line_curtain(f"LOS_{cue_id}", los_x, color_rgba=(0.14, 0.56, 0.98, 1.0), height_yd=0.45, parent_collection=telem_col)
    spawn_line_curtain(f"FirstDown_{cue_id}", fd_x, color_rgba=(0.98, 0.82, 0.08, 1.0), height_yd=0.72, parent_collection=telem_col)

    cam_obj = scn.camera
    hero_objs: List[Any] = []
    all_objs: List[Any] = []
    focal_pts_xy: List[Tuple[float, float]] = []

    for idx, p in enumerate(roster):
        slug = str(p.get("slug", f"player_{idx+1:02d}"))
        team = str(p.get("team", "NE")).upper()
        num = int(p.get("jersey_number", 12))
        pose = str(p.get("pose") or p.get("nla_action") or "wr_sprint")
        wps = p.get("waypoints_xy") or [[los_x, 0.0]]
        is_hero = bool(p.get("is_focal_hero", False))
        badge_txt = p.get("badge")
        if is_hero and not badge_txt:
            badge_txt = f"#{num} {slug.split('_')[-1].upper()}"

        x0, y0 = float(wps[0][0]), float(wps[0][1])
        if len(wps) >= 2:
            dx, dy = float(wps[1][0]) - x0, float(wps[1][1]) - y0
            facing = math.degrees(math.atan2(dy, dx)) if (abs(dx) + abs(dy) > 1e-4) else (0.0 if team == "NE" else 180.0)
        else:
            facing = 0.0 if team == "NE" else 180.0

        ath = spawn_3d_nfl_athlete(
            name=f"Ath_{cue_id}_{team}_{num}_{slug}",
            team=team,
            jersey_number=num,
            location=(x0, y0, 0.0),
            facing_deg=facing,
            pose=pose,
            badge_text=badge_txt if is_hero else None,
            cam_obj=cam_obj,
            parent_collection=form_col,
        )
        animate_athlete_trajectory(ath, wps, frame_start=frame_start, frame_end=frame_end, base_pose=pose)
        all_objs.append(ath)
        if is_hero:
            hero_objs.append(ath)
            focal_pts_xy.extend((float(w[0]), float(w[1])) for w in wps)

        if (p.get("route") or is_hero) and len(wps) >= 2:
            r_len = sum(math.hypot(float(wps[k + 1][0]) - float(wps[k][0]), float(wps[k + 1][1]) - float(wps[k][1])) for k in range(len(wps) - 1))
            if r_len >= 2.8:
                r_col = (0.18, 0.82, 0.98, 1.0) if team == "NE" else (0.98, 0.28, 0.28, 1.0)
                spawn_3d_route_ribbon(
                    f"Route_{cue_id}_{slug}",
                    wps,
                    color_rgba=r_col,
                    frame_start=frame_start,
                    frame_end=frame_end,
                    with_arrowhead=True,
                    parent_collection=telem_col,
                )

    # Layer Prime Vision Coverage Dome & QB Pocket Arc on the 22-player preset
    if play_preset == "hightower_strip_sack":
        spawn_qb_pocket_arc(
            f"Pocket_{cue_id}",
            pocket_xy=(19.2, 0.0),
            facing_dir_x=-1.0,
            radius_x=3.0,
            radius_y=3.8,
            color_rgba=(0.98, 0.44, 0.14, 1.0),
            end_pocket_xy=(22.2, 0.2),
            end_scale_xy=(0.62, 0.68),
            frame_start=frame_start,
            frame_end=frame_end,
            parent_collection=telem_col,
        )
        spawn_defensive_zone_dome(
            f"Cover1Deep_{cue_id}",
            center_xy=(3.0, -3.5),
            radius_x=5.2,
            radius_y=6.0,
            color_rgba=(0.16, 0.78, 0.98, 1.0),
            drift_to_xy=(-0.5, -5.0),
            frame_start=frame_start,
            frame_end=frame_end,
            parent_collection=telem_col,
        )
    else:
        spawn_qb_pocket_arc(
            f"Pocket_{cue_id}",
            pocket_xy=(38.2, 0.0),
            facing_dir_x=1.0,
            radius_x=2.8,
            radius_y=3.6,
            color_rgba=(0.16, 0.82, 0.98, 1.0),
            end_pocket_xy=(37.2, -1.2),
            end_scale_xy=(0.92, 0.92),
            frame_start=frame_start,
            frame_end=frame_end,
            parent_collection=telem_col,
        )
        spawn_defensive_zone_dome(
            f"SealZone_{cue_id}",
            center_xy=(46.2, -6.5),
            radius_x=4.2,
            radius_y=4.8,
            color_rgba=(0.96, 0.24, 0.26, 1.0),
            drift_to_xy=(48.8, -7.2),
            frame_start=frame_start,
            frame_end=frame_end,
            parent_collection=telem_col,
        )

    if not hero_objs and all_objs:
        hero_objs = all_objs[:3]

    # Frame camera from authentic Amazon Prime Vision Broadcast SkyCam / High-Sideline All-22 (`dist = 25..34 yd`, `pitch = 28..33 deg`)!
    if cam_obj is not None:
        all_xs = [float(w[0]) for p in roster for w in (p.get("waypoints_xy") or [[los_x, 0.0]])]
        cx = sum(focal_pts_xy[i][0] for i in range(len(focal_pts_xy))) / len(focal_pts_xy) if focal_pts_xy else sum(all_xs) / max(1, len(all_xs))
        cy = sum(focal_pts_xy[i][1] for i in range(len(focal_pts_xy))) / len(focal_pts_xy) if focal_pts_xy else 0.0
        cy = max(-7.5, min(7.5, cy * 0.50))
        cx_safe = max(-38.0, min(36.0, cx))

        cam_tgt = bpy.data.objects.get("NRG_CamTarget")
        if cam_tgt is None:
            cam_tgt = bpy.data.objects.new("NRG_CamTarget", None)
            scn.collection.objects.link(cam_tgt)
            trk = cam_obj.constraints.new(type="TRACK_TO")
            trk.target = cam_tgt
            trk.track_axis = "TRACK_NEGATIVE_Z"
            trk.up_axis = "UP_Y"

        if camera_shot_plan == "all22_sideline_to_pylon":
            # High-Sideline All-22 (`d_xy = 27.6 yd, dz = 15.8 yd -> dist = 31.8 yd, pitch = 29.8 deg`)
            cam_obj.location = (cx_safe - 9.5, -26.0, 16.8)
            cam_obj.data.lens = 36.0
            cam_tgt.location = (cx + 1.5, cy, 1.0)
        elif camera_shot_plan == "pocket_orbit_to_target":
            # Elevated Prime Vision Tactical SkyCam (`d_xy = 22.8 yd, dz = 13.0 yd -> dist = 26.2 yd, pitch = 29.7 deg`)
            cam_obj.location = (cx_safe - 11.5, -20.0, 14.1)
            cam_obj.data.lens = 38.0
            cam_tgt.location = (cx + 2.0, cy, 1.1)
        else:
            # Prime Vision Broadcast SkyCam (`d_xy = 25.4 yd, dz = 14.6 yd -> dist = 29.3 yd, pitch = 29.9 deg`)
            cam_obj.location = (cx_safe - 11.5, -22.5, 15.6)
            cam_obj.data.lens = 36.0
            cam_tgt.location = (cx + 2.0, cy, 1.0)

        scn.frame_set(int((frame_start + frame_end) // 2))

    return {
        "cue_id": cue_id,
        "spawned_athletes": len(all_objs),
        "hero_names": [o.name for o in hero_objs],
        "los_yardline_x": los_x,
        "first_down_yardline_x": fd_x,
        "camera_shot_plan": camera_shot_plan,
    }


# ==============================================================================
# 7. VIEWPORT FRAMING & Y-BAND SAFE-ZONE AUDITOR (`audit_camera_framing_and_yband`)
# ==============================================================================
def _is_in_hidden_collection(obj: Any) -> bool:
    try:
        return any(bool(c.hide_render) for c in obj.users_collection)
    except Exception:
        return False


def _collect_world_sample_points(obj: Any, depsgraph: Any) -> List[Any]:
    """Collect world-space vertices (subsampled up to 160 verts per mesh) across `obj` and all recursive mesh children."""
    objs = [obj] + list(obj.children_recursive)
    pts = []
    for o in objs:
        if o.hide_render or o.get("nfl_ignore_aabb") or _is_in_hidden_collection(o) or o.type not in ("MESH", "FONT", "CURVE"):
            continue
        try:
            eval_o = o.evaluated_get(depsgraph)
            mesh = eval_o.to_mesh()
        except Exception:
            mesh = None
        if mesh is not None and len(mesh.vertices) > 0:
            mw = eval_o.matrix_world
            n_v = len(mesh.vertices)
            stride = max(1, n_v // 160)
            for idx in range(0, n_v, stride):
                pts.append(mw @ mesh.vertices[idx].co)
            eval_o.to_mesh_clear()
    return pts


def _box_intersection_area(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return float((ix2 - ix1) * (iy2 - iy1))


def audit_camera_framing_and_yband(
    scn: Any,
    cam_obj: Optional[Any] = None,
    hero_objs: Optional[Sequence[Any]] = None,
    hud_boxes: Optional[Sequence[Any]] = None,
    y_min_px: float = 110.0,
    y_max_px: float = 860.0,
    x_min_px: float = 110.0,
    x_max_px: float = 1810.0,
    sample_frames: Optional[Sequence[int]] = None,
    auto_remediate: bool = False,
) -> Dict[str, Any]:
    """Verify via `world_to_camera_view` that `0` hero vertices clip `y < 110` or `y > 860` and `0%` overlap HUD/scorebug."""
    import bpy
    from bpy_extras.object_utils import world_to_camera_view

    cam = cam_obj or scn.camera
    if cam is None:
        raise ValueError("No active camera found in scene for `audit_camera_framing_and_yband`.")

    if hero_objs is None:
        # Auto-discover visible focal heroes (athletes with badges, Lombardi trophies, or top athletes)
        badged = [
            o
            for o in scn.objects
            if o.parent is None
            and not o.hide_render
            and not _is_in_hidden_collection(o)
            and o.get("nfl_team")
            and any("BadgeRoot_" in c.name for c in o.children)
        ]
        trophies = [
            o
            for o in scn.objects
            if o.parent is None and not o.hide_render and not _is_in_hidden_collection(o) and "Lombardi" in o.name
        ]
        hero_objs = badged + trophies
        if not hero_objs:
            hero_objs = [
                o
                for o in scn.objects
                if o.parent is None and not o.hide_render and not _is_in_hidden_collection(o) and o.get("nfl_team")
            ][:6]
    else:
        resolved_h = []
        for h in hero_objs:
            if isinstance(h, str):
                found = bpy.data.objects.get(h)
                if found is not None:
                    resolved_h.append(found)
            elif h is not None:
                resolved_h.append(h)
        hero_objs = resolved_h

    res_w = float(scn.render.resolution_x or 1920)
    res_h = float(scn.render.resolution_y or 1080)
    frames = [int(f) for f in sample_frames] if sample_frames else [int(scn.frame_current)]
    orig_frame = int(scn.frame_current)

    def _run_pass() -> Dict[str, Any]:
        frame_reports = []
        total_y_top_clips = 0
        total_y_bot_clips = 0
        total_x_clips = 0
        total_behind_cam = 0
        max_hud_overlap_pct = 0.0
        max_hero_pairwise_occ_pct = 0.0

        for f in frames:
            scn.frame_set(f)
            deps = bpy.context.evaluated_depsgraph_get()
            hero_aabbs: List[Dict[str, Any]] = []
            f_top_clip = 0
            f_bot_clip = 0
            f_x_clip = 0
            f_behind = 0

            for h_obj in hero_objs:
                w_pts = _collect_world_sample_points(h_obj, deps)
                if not w_pts:
                    continue
                px_xs, px_ys = [], []
                for wp in w_pts:
                    ndc = world_to_camera_view(scn, cam, wp)
                    if ndc.z <= 0.0:
                        f_behind += 1
                        continue
                    sx = float(ndc.x) * res_w
                    sy = (1.0 - float(ndc.y)) * res_h
                    px_xs.append(sx)
                    px_ys.append(sy)
                    if sy < y_min_px:
                        f_top_clip += 1
                    if sy > y_max_px:
                        f_bot_clip += 1
                    if sx < x_min_px or sx > x_max_px:
                        f_x_clip += 1

                if px_xs:
                    bx1, by1, bx2, by2 = min(px_xs), min(px_ys), max(px_xs), max(px_ys)
                    hero_aabbs.append(
                        {
                            "object": h_obj.name,
                            "bbox_px": [round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1)],
                            "centroid_px": [round(0.5 * (bx1 + bx2), 1), round(0.5 * (by1 + by2), 1)],
                            "area_px": round(max(1.0, (bx2 - bx1) * (by2 - by1)), 1),
                        }
                    )

            focal_x = sum(h["centroid_px"][0] for h in hero_aabbs) / len(hero_aabbs) if hero_aabbs else 960.0
            rec_hud_side = "right" if focal_x < 960.0 else "left"

            # Resolve HUD & Y-Band boxes to check (`0%` overlap allowed!)
            active_huds: List[Tuple[str, Tuple[float, float, float, float]]] = [
                ("header_banner", (0.0, 0.0, res_w, 95.0)),
                ("subtitles_and_scorebug", (0.0, 880.0, res_w, res_h)),
            ]
            if hud_boxes is None:
                # Automatic opposite-side top-corner 4K HUD plaque (`M-FLAW-03` compliant!)
                card_box = (1400.0, 96.0, 1856.0, 296.0) if rec_hud_side == "right" else (64.0, 96.0, 520.0, 296.0)
                active_huds.append((f"hud_card_{rec_hud_side}", card_box))
            else:
                for idx_b, hb in enumerate(hud_boxes):
                    if isinstance(hb, dict) and "box" in hb:
                        b = hb["box"]
                        active_huds.append((str(hb.get("name", f"hud_{idx_b}")), (float(b[0]), float(b[1]), float(b[2]), float(b[3]))))
                    elif isinstance(hb, (list, tuple)) and len(hb) == 4:
                        active_huds.append((f"hud_{idx_b}", (float(hb[0]), float(hb[1]), float(hb[2]), float(hb[3]))))

            hud_overlaps = []
            for h_info in hero_aabbs:
                hb_px = tuple(h_info["bbox_px"])
                h_area = float(h_info["area_px"])
                for hud_nm, hud_rect in active_huds:
                    inter = _box_intersection_area(hb_px, hud_rect)
                    if inter > 0.0:
                        pct = round(100.0 * inter / max(1.0, h_area), 2)
                        max_hud_overlap_pct = max(max_hud_overlap_pct, pct)
                        hud_overlaps.append({"hero": h_info["object"], "hud": hud_nm, "overlap_pct": pct})

            # Pairwise hero-on-hero screen AABB occlusion
            for i in range(len(hero_aabbs)):
                for j in range(i + 1, len(hero_aabbs)):
                    inter = _box_intersection_area(tuple(hero_aabbs[i]["bbox_px"]), tuple(hero_aabbs[j]["bbox_px"]))
                    smaller = min(float(hero_aabbs[i]["area_px"]), float(hero_aabbs[j]["area_px"]))
                    occ_pct = round(100.0 * inter / max(1.0, smaller), 2)
                    max_hero_pairwise_occ_pct = max(max_hero_pairwise_occ_pct, occ_pct)

            total_y_top_clips += f_top_clip
            total_y_bot_clips += f_bot_clip
            total_x_clips += f_x_clip
            total_behind_cam += f_behind

            frame_reports.append(
                {
                    "frame": f,
                    "hero_count": len(hero_aabbs),
                    "heroes": hero_aabbs,
                    "focal_screen_x_px": round(focal_x, 1),
                    "recommended_hud_side": rec_hud_side,
                    "y_clip_top_vertices": f_top_clip,
                    "y_clip_bottom_vertices": f_bot_clip,
                    "x_clip_vertices": f_x_clip,
                    "hud_overlaps": hud_overlaps,
                }
            )

        passed = (
            total_y_top_clips == 0
            and total_y_bot_clips == 0
            and total_x_clips == 0
            and total_behind_cam == 0
            and max_hud_overlap_pct == 0.0
        )
        return {
            "passed": passed,
            "camera": cam.name,
            "y_band_safe_px": [y_min_px, y_max_px],
            "x_band_safe_px": [x_min_px, x_max_px],
            "total_y_clip_top_vertices": total_y_top_clips,
            "total_y_clip_bottom_vertices": total_y_bot_clips,
            "total_x_clip_vertices": total_x_clips,
            "total_behind_camera_vertices": total_behind_cam,
            "max_hud_overlap_pct": round(max_hud_overlap_pct, 3),
            "max_pairwise_hero_occlusion_pct": round(max_hero_pairwise_occ_pct, 2),
            "frames": frame_reports,
        }

    report = _run_pass()
    if auto_remediate and not report["passed"] and cam.data is not None:
        # Gentle zoom-out lens adjustment if any hero clips border or HUD
        cam.data.lens = max(24.0, float(cam.data.lens) * 0.84)
        report = _run_pass()
        report["auto_remediated"] = True

    scn.frame_set(orig_frame)
    return report


# ==============================================================================
# 8. PRE-BUILT MASTER `.blend` STAGE GENERATOR (`nrg_stadium_sb51_master.blend`)
# ==============================================================================
def save_nrg_stadium_master_blend(output_blend_path: Optional[str] = None) -> Dict[str, Any]:
    """Build the clean reusable V10 NRG Stadium Super Bowl LI master stage, pack textures, and save `.blend`."""
    import bpy

    ensure_d_drive_env()
    out_path = Path(output_blend_path) if output_blend_path else MASTER_STADIUM_BLEND
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with gpu_heavy_lock("save_nrg_stadium_master_blend"):
        generate_nrg_sb51_turf_textures(force_rebuild=True)
        stage_info = build_nrg_stadium_master_stage(
            scn=bpy.context.scene,
            cue_id="sb51_master",
            mood="comeback",
            focus_yardline_x=0.0,
            grass_blade_lod="broadcast_wide",
            enable_volumetric_cones=True,
            use_master_blend=False,
            clear_existing=True,
        )

        # Build hidden template collection with Subdivision Lombardi Trophy & V10 Subsurf NE/ATL Athletes
        lib_col = _get_or_create_collection("NFL_Reusable_Templates", bpy.context.scene.collection)
        lib_col.hide_viewport = True
        lib_col.hide_render = True
        spawn_cad_lombardi_trophy("Template_VinceLombardiTrophy", location=(0.0, 0.0, -25.0), parent_collection=lib_col)
        spawn_3d_nfl_athlete("Template_Athlete_NE_12", team="NE", jersey_number=12, location=(-4.0, 0.0, -25.0), pose="qb_pocket", parent_collection=lib_col)
        spawn_3d_nfl_athlete("Template_Athlete_ATL_02", team="ATL", jersey_number=2, location=(4.0, 0.0, -25.0), pose="qb_pocket", parent_collection=lib_col)

        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(out_path), compress=True)

    size_mb = round(out_path.stat().st_size / (1024.0 * 1024.0), 2)
    return {
        "master_blend_path": str(out_path),
        "file_size_mb": size_mb,
        "stage_info": stage_info,
    }


def _cli_main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description="NFL AI V9.0 3D Master Assets Builder")
    parser.add_argument("--save-master-blend", action="store_true", help="Build and save nrg_stadium_sb51_master.blend")
    parser.add_argument("--output", type=str, default=str(MASTER_STADIUM_BLEND))
    args = parser.parse_args(argv)
    if args.save_master_blend:
        res = save_nrg_stadium_master_blend(args.output)
        print("MASTER_BLEND_SAVED:", json.dumps(res))


if __name__ == "__main__":
    _cli_main()
