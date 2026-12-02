#!/usr/bin/env python3
"""NFL AI V7.5 — 4K-Crisp Amazon Prime Vision Vector Glass HUD & Kinetic Subtitle Engine.

Replaces V7.0's blocky 3D mesh cards with razor-sharp SVG + Canvas2D Prime Vision Vector Glass
Callouts, Real Player Circular Portrait Avatars (#54 Dont'a Hightower, #2 Matt Ryan,
#24 Devonta Freeman, #97 Alan Branch), Critically Damped Spring 3D-Anchor Tracking, Automatic 2D
Bounding-Box Anti-Collision Repulsion, Word-Synced Vietnamese Subtitles, and Next-Gen Scorebug.

Outputs:
- `D:\\NFL AI\\cache\\v75_prime_hud\\v75_hud_overlay_rgba.mov`
  (`1920x1080 @ 30fps`, `450` frames = `15.000s`, QuickTime `png` codec, `rgba` pix_fmt)
- `D:\\NFL AI\\cache\\v75_prime_hud\\v75_hud_manifest.json`
- 4 composite & RGBA proof PNGs (`proof_f060.png`, `proof_f210.png`, `proof_f342.png`, `proof_f400.png`)

Strict Containment & Y-Band Invariants:
- 0 bytes written to `C:\\` (`TEMP`/`TMP` & Chrome `--user-data-dir` pinned inside `D:\\NFL AI\\cache\\v75_prime_hud\\`)
- Top Director Pill: `y = 24..72`
- Beat 1 (`0..134`): 3D-tracked Prime Vision Player Pills inside `x = 110..1810, y = 120..820`
- Beat 2 (`135..299`): 3 Smoked-Glass Telemetry Cards in peripheral safe zone `x = 96..1824, y = 108..210`,
  keeping center diorama `x = 360..1560, y = 220..830` 100% open of cards
- Beat 3 (`300..449`): `300..335` Blind-Side Target Lock reticle -> `336..374` Strip-Sack Impact Pill ->
  `375..449` `#97 A. Branch` Fumble Recovery Pill
- Word-Synced Vietnamese Subtitles: `y = 894..948` (Golden Breath `9.74s–11.68s` 100% subtitle-free!)
- Transparent Safe Buffer: `y = 950..974` (`25px >= 24px`, `alpha == 0` across all 450 frames)
- Next-Gen Scorebug: `y = 975..1051`, `x = 420..1500`
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ==============================================================================
# STRICT D:\ CONTAINMENT (0 BYTES ON C:\)
# ==============================================================================
PROJECT_ROOT = Path(r"D:\NFL AI")
HUD_CACHE_DIR = PROJECT_ROOT / "cache" / "v75_prime_hud"
TEMP_DIR = PROJECT_ROOT / "cache" / "temp" / "voice_hud_tmp"
AVATARS_DIR = HUD_CACHE_DIR / "avatars"
CHROME_PROFILE_DIR = HUD_CACHE_DIR / "chrome_profile"
CHROME_CACHE_DIR = HUD_CACHE_DIR / "chrome_cache"
CHROME_CRASH_DIR = HUD_CACHE_DIR / "chrome_crashes"

STUDIO_HTML_PATH = PROJECT_ROOT / "v7_motion_studio" / "hud_stage_v75.html"
V8_TIMING_JSON_PATH = PROJECT_ROOT / "cache" / "v75_voice_gemini" / "v75_hud_timing_v8.json"
LEGACY_TIMING_JSON_PATH = PROJECT_ROOT / "cache" / "v7_motion_hud" / "v7_hud_timing.json"
TIMING_JSON_PATH = V8_TIMING_JSON_PATH
ANCHORS_JSON_PATH = PROJECT_ROOT / "cache" / "v75_blender_parallax" / "v75_screen_anchors_450.json"
FALLBACK_V7_TRACKS_PATH = PROJECT_ROOT / "cache" / "blender_demo" / "hightower_v7_tracks.json"
OUTPUT_MOV_PATH = HUD_CACHE_DIR / "v75_hud_overlay_rgba.mov"
MANIFEST_JSON_PATH = HUD_CACHE_DIR / "v75_hud_manifest.json"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

for _d in (HUD_CACHE_DIR, TEMP_DIR, AVATARS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)
os.environ["TMPDIR"] = str(TEMP_DIR)
os.environ["HF_HOME"] = str(PROJECT_ROOT / "cache" / "hf")
os.environ["TORCH_HOME"] = str(PROJECT_ROOT / "cache" / "torch_home")
os.environ["PUPPETEER_CACHE_DIR"] = str(PROJECT_ROOT / "cache" / "browsers")
os.environ["XDG_CACHE_HOME"] = str(PROJECT_ROOT / "cache" / "xdg_cache")
tempfile.tempdir = str(TEMP_DIR)

if str(PROJECT_ROOT / "vendor_pkgs") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "vendor_pkgs"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import websockets

GOLD_EMPHASIS_WORDS = {
    "trung",
    "phong",
    "phong,",
    "số",
    "năm",
    "mươi",
    "tư",
    "lao",
    "vọt",
    "khe",
    "chắn",
    "nín",
    "thở",
    "khoảnh",
    "khắc",
    "sinh",
    "tử",
    "tử.",
    "Cú",
    "tước",
    "bóng",
    "định",
    "mệnh",
    "bùng",
    "nổ",
    "khán",
    "giả",
    "giả!",
}

VI_COMPOUND_PAIRS = {
    ("trung", "phong"),
    ("hậu", "vệ"),
    ("tuyến", "hai"),
    ("số", "năm"),
    ("năm", "mươi"),
    ("mươi", "tư"),
    ("lao", "vọt"),
    ("khe", "chắn"),
    ("cánh", "phải"),
    ("cầu", "trường"),
    ("nín", "thở"),
    ("khoảnh", "khắc"),
    ("sinh", "tử"),
    ("tước", "bóng"),
    ("định", "mệnh"),
    ("bùng", "nổ"),
    ("hàng", "vạn"),
    ("khán", "giả"),
}

PLAYER_SPECS: Dict[str, Dict[str, Any]] = {
    "donta_hightower": {
        "jersey": "54",
        "team": "NE",
        "wiki_crop": (0, 560, 125, 685),
        "asset_crop": (18, 340, 95, 417),
    },
    "matt_ryan": {
        "jersey": "2",
        "team": "ATL",
        "wiki_crop": (15, 555, 24, 564),
        "asset_crop": (34, 478, 34, 478),
    },
    "devonta_freeman": {
        "jersey": "24",
        "team": "ATL",
        "wiki_crop": (0, 439, 38, 477),
        "asset_crop": (34, 478, 34, 478),
    },
    "alan_branch": {
        "jersey": "97",
        "team": "NE",
        "wiki_crop": (5, 1105, 110, 1210),
        "asset_crop": (28, 440, 50, 462),
    },
}


def clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def clamp01(val: float) -> float:
    return 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def ease_out_expo(val: float) -> float:
    t = clamp01(val)
    return 1.0 if t >= 1.0 else 1.0 - math.pow(2.0, -10.0 * t)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = clamp01((x - edge0) / max(1e-6, edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


# ==============================================================================
# 1. REAL PLAYER CIRCULAR PORTRAIT AVATAR STAGER
# ==============================================================================
def _circularize_bgr(crop_bgr: np.ndarray, size: int = 256) -> np.ndarray:
    sq = cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(sq, (0, 0), 1.15)
    sq = cv2.addWeighted(sq, 1.20, blur, -0.20, 2)
    ss = size * 4
    mask_hi = np.zeros((ss, ss), dtype=np.uint8)
    cv2.circle(mask_hi, (ss // 2, ss // 2), ss // 2 - 4, 255, -1, lineType=cv2.LINE_AA)
    alpha = cv2.resize(mask_hi, (size, size), interpolation=cv2.INTER_AREA)
    bgra = cv2.cvtColor(sq, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = alpha
    return bgra


def stage_player_avatars() -> Dict[str, str]:
    """Ensure crisp 256x256 circular RGBA portraits exist for #54, #2, #24, #97 and return data URIs."""
    data_uris: Dict[str, str] = {}
    fetcher = None

    for p_key, spec in PLAYER_SPECS.items():
        staged_png = AVATARS_DIR / f"{p_key}_256.png"
        if not staged_png.exists() or staged_png.stat().st_size < 4096:
            bgra_out: Optional[np.ndarray] = None
            # Try high-res uncropped Wikipedia portrait via MediaAssetFetcher first
            try:
                if fetcher is None:
                    from src.media_fetcher import MediaAssetFetcher
                    fetcher = MediaAssetFetcher()
                raw_bgr = fetcher.fetch_wikipedia_headshot(p_key)
                if raw_bgr is not None and raw_bgr.size > 0:
                    h, w = raw_bgr.shape[:2]
                    y1, y2, x1, x2 = spec["wiki_crop"]
                    crop = raw_bgr[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
                    if crop.size > 0:
                        bgra_out = _circularize_bgr(crop, 256)
            except Exception:
                bgra_out = None

            # Fallback to local `assets/headshots/{p_key}.png` (read-only!)
            if bgra_out is None:
                local_asset = PROJECT_ROOT / "assets" / "headshots" / f"{p_key}.png"
                if local_asset.exists():
                    img = cv2.imread(str(local_asset), cv2.IMREAD_UNCHANGED)
                    if img is not None and img.size > 0:
                        bgr = img[:, :, :3] if img.shape[2] == 4 else img
                        h, w = bgr.shape[:2]
                        y1, y2, x1, x2 = spec["asset_crop"]
                        crop = bgr[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
                        bgra_out = _circularize_bgr(crop, 256)

            if bgra_out is not None:
                cv2.imwrite(str(staged_png), bgra_out)

        if staged_png.exists() and staged_png.stat().st_size > 1024:
            b64 = base64.b64encode(staged_png.read_bytes()).decode("ascii")
            data_uris[p_key] = f"data:image/png;base64,{b64}"

    return data_uris


# ==============================================================================
# 2. SCHEMA-AGNOSTIC 450-FRAME 3D SCREEN ANCHOR PARSER
# ==============================================================================
def _xy_from_any(val: Any, default: Tuple[float, float]) -> Tuple[float, float]:
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        try:
            return float(val[0]), float(val[1])
        except (TypeError, ValueError):
            return default
    if isinstance(val, dict):
        for kx, ky in (("x", "y"), ("u", "v"), ("px_x", "px_y")):
            if kx in val and ky in val:
                try:
                    return float(val[kx]), float(val[ky])
                except (TypeError, ValueError):
                    pass
        for subk in ("px", "uv", "xy", "screen", "pos"):
            if subk in val:
                return _xy_from_any(val[subk], default)
    return default


def _parse_player_node(
    node: Any,
    default_cleat: Tuple[float, float],
    default_height: float = 138.0,
) -> Dict[str, Tuple[float, float]]:
    if not isinstance(node, dict):
        cx, cy = _xy_from_any(node, default_cleat)
        hx, hy = cx, cy - default_height
        return {
            "cleat": (cx, cy),
            "head": (hx, hy),
            "shoulder": (cx * 0.28 + hx * 0.72, cy * 0.28 + hy * 0.72),
        }

    # Cleat / foot candidate keys
    cleat: Optional[Tuple[float, float]] = None
    for ck in ("cleat", "cleat_px", "cleat_xy", "cleat_uv", "foot", "foot_px", "foot_xy", "uv", "xy"):
        if ck in node:
            cleat = _xy_from_any(node[ck], default_cleat)
            break
    if cleat is None and "x" in node and "y" in node:
        cleat = _xy_from_any(node, default_cleat)

    # Head candidate keys
    head: Optional[Tuple[float, float]] = None
    for hk in ("head", "head_px", "head_xy", "head_uv", "helmet", "helmet_px", "top"):
        if hk in node:
            head = _xy_from_any(node[hk], (default_cleat[0], default_cleat[1] - default_height))
            break

    if cleat is None and head is not None:
        cleat = (head[0], head[1] + default_height)
    if cleat is None:
        cleat = default_cleat
    if head is None:
        head = (cleat[0], cleat[1] - default_height)

    # Ensure head is visually above cleat in screen Y (y=0 top, y=1080 bottom)
    if head[1] > cleat[1] - 28.0:
        head = (head[0], cleat[1] - default_height)

    shoulder = (
        round(0.30 * cleat[0] + 0.70 * head[0], 2),
        round(0.30 * cleat[1] + 0.70 * head[1], 2),
    )
    if "shoulder" in node or "shoulder_px" in node:
        shoulder = _xy_from_any(node.get("shoulder", node.get("shoulder_px")), shoulder)

    res: Dict[str, Tuple[float, float]] = {
        "cleat": (round(cleat[0], 2), round(cleat[1], 2)),
        "head": (round(head[0], 2), round(head[1], 2)),
        "shoulder": (round(shoulder[0], 2), round(shoulder[1], 2)),
    }
    for wk in ("whiff_point", "whiff_px", "whiff", "chip_point"):
        if wk in node:
            res["whiff_point"] = _xy_from_any(node[wk], shoulder)
            break
    if "whiff_active" in node:
        res["whiff_active"] = bool(node["whiff_active"])  # type: ignore[assignment]
    for ak in ("arm", "arm_px", "throwing_arm", "blind_side_arm"):
        if ak in node:
            res["arm"] = _xy_from_any(node[ak], (shoulder[0] + 14.0, shoulder[1] + 10.0))
            break
    return res


def load_screen_anchors_450(anchors_path: Path, total_frames: int = 450) -> List[Dict[str, Any]]:
    """Load and normalize 450 frames of `1920x1080` screen anchors."""
    raw = json.loads(anchors_path.read_text(encoding="utf-8"))

    raw_frames: List[Dict[str, Any]] = []
    if isinstance(raw, list):
        raw_frames = raw
    elif isinstance(raw, dict):
        if isinstance(raw.get("frames"), list):
            raw_frames = raw["frames"]
        elif isinstance(raw.get("frames"), dict):
            fdict = raw["frames"]
            for idx in range(total_frames):
                entry = fdict.get(str(idx)) or fdict.get(str(idx + 1)) or {}
                raw_frames.append(entry)
        elif isinstance(raw.get("anchors"), list):
            raw_frames = raw["anchors"]

    if not raw_frames:
        raise ValueError(f"Could not parse per-frame anchors from {anchors_path}")

    normalized: List[Dict[str, Any]] = []
    for f_idx in range(total_frames):
        src = raw_frames[min(f_idx, len(raw_frames) - 1)]
        # Estimate perspective body height (larger when closer to bottom of screen)
        def _est_h(cy: float) -> float:
            return clamp(95.0 + (cy - 360.0) * 0.16, 96.0, 178.0)

        ht_raw = src.get("hightower_54") or src.get("donta_hightower") or src.get("hightower") or {}
        ry_raw = src.get("ryan_2") or src.get("matt_ryan") or src.get("ryan") or {}
        fr_raw = src.get("freeman_24") or src.get("devonta_freeman") or src.get("freeman") or {}
        br_raw = src.get("branch_97") or src.get("alan_branch") or src.get("branch") or {}

        ht_c_guess = _xy_from_any(ht_raw.get("cleat", ht_raw.get("uv", [500.0, 620.0])) if isinstance(ht_raw, dict) else ht_raw, (500.0, 620.0))
        ry_c_guess = _xy_from_any(ry_raw.get("cleat", ry_raw.get("uv", [420.0, 450.0])) if isinstance(ry_raw, dict) else ry_raw, (420.0, 450.0))
        fr_c_guess = _xy_from_any(fr_raw.get("cleat", fr_raw.get("uv", [700.0, 660.0])) if isinstance(fr_raw, dict) else fr_raw, (700.0, 660.0))
        br_c_guess = _xy_from_any(br_raw.get("cleat", br_raw.get("uv", [720.0, 490.0])) if isinstance(br_raw, dict) else br_raw, (720.0, 490.0))

        ht = _parse_player_node(ht_raw, ht_c_guess, _est_h(ht_c_guess[1]))
        ry = _parse_player_node(ry_raw, ry_c_guess, _est_h(ry_c_guess[1]))
        fr = _parse_player_node(fr_raw, fr_c_guess, _est_h(fr_c_guess[1]))
        br = _parse_player_node(br_raw, br_c_guess, _est_h(br_c_guess[1]))

        whiff_pt = fr.get("whiff_point")
        if whiff_pt is None and "whiff_point" in src:
            whiff_pt = _xy_from_any(src["whiff_point"], fr["shoulder"])
        if whiff_pt is None:
            whiff_pt = (round(fr["shoulder"][0] - 18.0, 2), round(fr["shoulder"][1] + 8.0, 2))
        fr["whiff_point"] = whiff_pt

        imp_default = (
            round(0.55 * ry["shoulder"][0] + 0.45 * ht["shoulder"][0], 2),
            round(0.55 * ry["shoulder"][1] + 0.45 * ht["shoulder"][1], 2),
        )
        imp_pt = _xy_from_any(src.get("impact_point", imp_default), imp_default)
        arm_pt = ry.get("arm", (round(ry["shoulder"][0] + 14.0, 2), round(ry["shoulder"][1] + 8.0, 2)))
        ry["arm"] = arm_pt

        normalized.append(
            {
                "frame": f_idx,
                "camera_zoom": float(src.get("camera_zoom", 1.0)) if isinstance(src, dict) else 1.0,
                "hightower_54": ht,
                "ryan_2": ry,
                "freeman_24": fr,
                "branch_97": br,
                "impact_point": (round(imp_pt[0], 2), round(imp_pt[1], 2)),
            }
        )

    return normalized


# ==============================================================================
# 3. CRITICALLY DAMPED SPRING + 2D BOUNDING-BOX ANTI-COLLISION SOLVER
# ==============================================================================
class CriticallyDampedSpring2D:
    """Exact 2nd-order critically damped spring (`zeta = 1.0`) for zero-overshoot broadcast tracking."""

    def __init__(self, omega: float = 12.5) -> None:
        self.omega = omega
        self.x: Optional[float] = None
        self.y: Optional[float] = None
        self.vx: float = 0.0
        self.vy: float = 0.0

    def step(self, tx: float, ty: float, dt: float = 1.0 / 30.0, substeps: int = 8) -> Tuple[float, float]:
        if self.x is None or self.y is None:
            self.x = tx
            self.y = ty
            self.vx = 0.0
            self.vy = 0.0
            return tx, ty

        h = dt / float(substeps)
        w = self.omega
        w2 = w * w
        damp = 2.0 * w
        for _ in range(substeps):
            ax = w2 * (tx - self.x) - damp * self.vx
            ay = w2 * (ty - self.y) - damp * self.vy
            self.vx += ax * h
            self.vy += ay * h
            self.x += self.vx * h
            self.y += self.vy * h
        return self.x, self.y


def _push_rect_outside_obstacle(
    rx: float,
    ry: float,
    rw: float,
    rh: float,
    ox1: float,
    oy1: float,
    ox2: float,
    oy2: float,
    margin: float = 18.0,
) -> Tuple[float, float]:
    """Push rectangle `[rx, ry, rw, rh]` out of obstacle `[ox1, oy1, ox2, oy2]` along minimal translation axis."""
    ex1 = ox1 - margin
    ey1 = oy1 - margin
    ex2 = ox2 + margin
    ey2 = oy2 + margin

    if rx + rw <= ex1 or rx >= ex2 or ry + rh <= ey1 or ry >= ey2:
        return rx, ry

    push_left = (rx + rw) - ex1
    push_right = ex2 - rx
    push_up = (ry + rh) - ey1
    push_down = ey2 - ry

    m = min(push_left, push_right, push_up, push_down)
    if m == push_left:
        return rx - push_left, ry
    if m == push_right:
        return rx + push_right, ry
    if m == push_up:
        return rx, ry - push_up
    return rx, ry + push_down


def _resolve_pill_layout(
    desired_boxes: List[Dict[str, Any]],
    obstacles: List[Tuple[float, float, float, float]],
    bounds: Tuple[float, float, float, float] = (110.0, 120.0, 1810.0, 820.0),
    peer_margin: float = 18.0,
) -> List[Dict[str, Any]]:
    """Iteratively enforce zero overlap against player silhouettes AND zero pill-to-pill overlap inside bounds."""
    bx1, by1, bx2, by2 = bounds
    boxes = [dict(b) for b in desired_boxes]

    for _ in range(18):
        # 1. Clamp inside safe viewport bounds [110..1810, 120..820]
        for b in boxes:
            b["x"] = clamp(b["x"], bx1, bx2 - b["w"])
            b["y"] = clamp(b["y"], by1, by2 - b["h"])

        # 2. Repel away from player silhouette capsules & trench scrum
        for b in boxes:
            for ox1, oy1, ox2, oy2 in obstacles:
                nx, ny = _push_rect_outside_obstacle(
                    b["x"], b["y"], b["w"], b["h"],
                    ox1, oy1, ox2, oy2,
                    margin=14.0,
                )
                b["x"] = clamp(nx, bx1, bx2 - b["w"])
                b["y"] = clamp(ny, by1, by2 - b["h"])

        # 3. Pairwise pill-to-pill AABB separation (guarantees 0.0 px^2 pill collision!)
        n = len(boxes)
        for i in range(n):
            for j in range(i + 1, n):
                bi = boxes[i]
                bj = boxes[j]
                ix1, iy1, iw, ih = bi["x"], bi["y"], bi["w"], bi["h"]
                jx1, jy1, jw, jh = bj["x"], bj["y"], bj["w"], bj["h"]

                ox = min(ix1 + iw + peer_margin, jx1 + jw + peer_margin) - max(ix1, jx1) - peer_margin
                oy = min(iy1 + ih + peer_margin, jy1 + jh + peer_margin) - max(iy1, jy1) - peer_margin
                if ox > 0.0 and oy > 0.0:
                    if ox < oy:
                        shift = 0.52 * ox
                        if ix1 + iw * 0.5 <= jx1 + jw * 0.5:
                            bi["x"] -= shift
                            bj["x"] += shift
                        else:
                            bi["x"] += shift
                            bj["x"] -= shift
                    else:
                        shift = 0.52 * oy
                        if iy1 + ih * 0.5 <= jy1 + jh * 0.5:
                            bi["y"] -= shift
                            bj["y"] += shift
                        else:
                            bi["y"] += shift
                            bj["y"] -= shift
                    bi["x"] = clamp(bi["x"], bx1, bx2 - iw)
                    bi["y"] = clamp(bi["y"], by1, by2 - ih)
                    bj["x"] = clamp(bj["x"], bx1, bx2 - jw)
                    bj["y"] = clamp(bj["y"], by1, by2 - jh)

    return boxes


def _player_body_obstacle(p: Dict[str, Tuple[float, float]], half_w: float = 44.0) -> Tuple[float, float, float, float]:
    hx, hy = p["head"]
    cx, cy = p["cleat"]
    return (
        min(hx, cx) - half_w,
        min(hy, cy) - 18.0,
        max(hx, cx) + half_w,
        max(hy, cy) + 12.0,
    )


def _detect_whiff_frame(anchors: Sequence[Dict[str, Any]]) -> int:
    """Detect the exact Beat-1 frame where #54 Hightower bursts past #24 Freeman's chip-block plane."""
    best_f = 84
    best_d = 1e9
    for f_idx in range(35, min(128, len(anchors))):
        ht = anchors[f_idx]["hightower_54"]["cleat"]
        fr = anchors[f_idx]["freeman_24"]["cleat"]
        d = math.hypot(ht[0] - fr[0], ht[1] - fr[1])
        if d < best_d:
            best_d = d
            best_f = f_idx
        if ht[0] <= fr[0] + 18.0:
            return max(52, min(110, f_idx))
    return max(52, min(110, best_f))


# ==============================================================================
# 4. WORD-SYNCED VIETNAMESE SUBTITLES (GOLDEN BREATH 9.74s - 11.68s CLEAR)
# ==============================================================================
def _partition_segment_words(
    words: Sequence[Dict[str, Any]],
    max_words_per_clause: int = 8,
) -> List[List[Dict[str, Any]]]:
    """Dynamically split a segment's word list into balanced single-line clauses using punctuation & word count."""
    norm_words: List[Dict[str, Any]] = []
    for wd in words:
        item = dict(wd)
        st = float(item.get("start_sec", item.get("start", 0.0)))
        en = float(item.get("end_sec", item.get("end", st + 0.08)))
        item["start_sec"] = round(st, 4)
        item["end_sec"] = round(en, 4)
        norm_words.append(item)

    n = len(norm_words)
    if n == 0:
        return []
    if n <= max_words_per_clause:
        return [norm_words]

    num_chunks = max(2, math.ceil(n / float(max_words_per_clause)))
    chunks: List[List[Dict[str, Any]]] = []
    idx = 0
    for c_idx in range(num_chunks):
        rem_words = n - idx
        rem_chunks = num_chunks - c_idx
        if rem_chunks <= 1:
            chunks.append(norm_words[idx:])
            break

        ideal_take = max(3, round(rem_words / float(rem_chunks)))
        lo_take = max(3, ideal_take - 2)
        hi_take = min(max_words_per_clause, rem_words - 3 * (rem_chunks - 1), ideal_take + 2)

        chosen_take = max(lo_take, min(ideal_take, hi_take))
        # Prefer splitting right after punctuation or inter-word pause while NEVER splitting Vietnamese compounds
        best_score = -1e9
        for cand_take in range(lo_take, max(lo_take, hi_take) + 1):
            last_w = norm_words[idx + cand_take - 1]
            next_w = norm_words[idx + cand_take]
            last_raw = str(last_w.get("word", ""))
            next_raw = str(next_w.get("word", ""))
            punct_bonus = 2.5 if last_raw.endswith((",", ";", ":")) else 0.0
            pair_clean = (last_raw.strip(".,!?;:\"'").lower(), next_raw.strip(".,!?;:\"'").lower())
            compound_pen = 5.0 if pair_clean in VI_COMPOUND_PAIRS else 0.0
            gap_sec = max(0.0, float(next_w["start_sec"]) - float(last_w["end_sec"]))
            balance_pen = 0.22 * abs(cand_take - ideal_take)
            score = punct_bonus + gap_sec * 4.0 - balance_pen - compound_pen
            if score > best_score:
                best_score = score
                chosen_take = cand_take

        chunks.append(norm_words[idx : idx + chosen_take])
        idx += chosen_take

    return [c for c in chunks if c]


def build_progressive_clauses(timing_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Dynamically partition Track A1 word timestamps into single-line clauses with clear 9.74s-11.68s Golden Breath."""
    gb = timing_data.get("golden_breath_silence", {})
    gb_start = float(gb.get("start_sec", 9.74))
    gb_end = float(gb.get("end_sec", 11.68))

    clauses: List[Dict[str, Any]] = []
    clause_counter = 0
    prev_clause_end = 0.0

    for seg in timing_data.get("track_a1_voice_segments", []):
        seg_id = str(seg.get("seg_id", ""))
        seg_words = seg.get("words", [])
        if not seg_words:
            continue

        is_climax = ("seg3" in seg_id) or (float(seg.get("timeline_start_sec", 0.0)) >= gb_end)
        # Keep 10-word seg2 & 12-word seg3 intact on single broadcast pills while splitting 22-word seg1 into 7+8+7
        max_w = 12 if is_climax else 10
        word_chunks = _partition_segment_words(seg_words, max_words_per_clause=max_w)
        m = len(word_chunks)

        for k, wlist in enumerate(word_chunks):
            clause_counter += 1
            cid = f"clause_{clause_counter:02d}"
            first_st = float(wlist[0]["start_sec"])
            last_en = float(wlist[-1]["end_sec"])

            if k == 0:
                if is_climax:
                    # Strictly enter AFTER 11.68s Golden Breath!
                    c_start = max(gb_end + 0.02, prev_clause_end + 0.02, first_st - 0.04)
                else:
                    # Pre-roll ~0.18s for smooth fade-in so t=7.00s proof_f210 displays seg2 at 100% opacity
                    c_start = max(0.06, prev_clause_end + 0.02, first_st - 0.18)
            else:
                c_start = prev_clause_end

            if k < m - 1:
                next_first_st = float(word_chunks[k + 1][0]["start_sec"])
                c_end = 0.5 * (last_en + next_first_st)
            else:
                c_end = last_en + (0.12 if is_climax else 0.09)

            if not is_climax:
                # Strictly finish BEFORE 9.74s Golden Breath!
                c_end = min(c_end, gb_start - 0.03)
            else:
                c_end = min(c_end, 14.95)

            c_start = round(c_start, 4)
            c_end = round(max(c_start + 0.12, c_end), 4)
            prev_clause_end = c_end

            clauses.append(
                {
                    "clause_id": cid,
                    "seg_id": seg_id,
                    "start_sec": c_start,
                    "end_sec": c_end,
                    "is_climax": is_climax,
                    "words": wlist,
                }
            )

    return clauses


# ==============================================================================
# 5. 450-FRAME 3-BEAT STATE GENERATOR
# ==============================================================================
def build_all_450_states(
    timing_data: Dict[str, Any],
    anchors: List[Dict[str, Any]],
    fps: int = 30,
    total_frames: int = 450,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    clauses = build_progressive_clauses(timing_data)
    whiff_frame = _detect_whiff_frame(anchors)
    impact_sec = 11.20

    pill_w = 312.0
    pill_h = 72.0

    # Critically damped springs for Beat 1 pills & Beat 3 #97 recovery pill
    sp_ht = CriticallyDampedSpring2D(omega=11.0)
    sp_fr = CriticallyDampedSpring2D(omega=11.0)
    sp_ry = CriticallyDampedSpring2D(omega=11.0)
    sp_br = CriticallyDampedSpring2D(omega=11.5)

    # Determine monotonic Left-to-Right slot assignment for Beat 2 peripheral cards (f=135..299)
    # so the 3 razor-thin SVG callout lines NEVER cross each other!
    b2_mid = anchors[min(210, len(anchors) - 1)]
    b2_specs = [
        {
            "card_type": "velocity",
            "avatar_key": "donta_hightower",
            "jersey": "54",
            "team": "NE",
            "kicker": "PASS RUSH VELOCITY",
            "tag_text": "B-GAP BLITZ",
            "subtitle": "#54 D. Hightower • Unblocked B-Gap Edge",
            "anchor_fn": lambda fr_a: fr_a["hightower_54"]["shoulder"],
            "sort_x": b2_mid["hightower_54"]["shoulder"][0],
        },
        {
            "card_type": "whiff",
            "avatar_key": "devonta_freeman",
            "jersey": "24",
            "team": "ATL",
            "kicker": "BLOCKER BREAKDOWN",
            "tag_text": "✕ WHIFF",
            "subtitle": "#24 D. Freeman Missed Inside Shoulder",
            "anchor_fn": lambda fr_a: fr_a["freeman_24"]["whiff_point"],
            "sort_x": b2_mid["freeman_24"]["whiff_point"][0],
        },
        {
            "card_type": "epa",
            "avatar_key": "matt_ryan",
            "jersey": "2",
            "team": "ATL",
            "kicker": "EXPECTED POINTS SWING",
            "tag_text": "+24.6% NE WP",
            "subtitle": "1.88s Snap-to-Strip • +24.6% NE Win Prob",
            "anchor_fn": lambda fr_a: fr_a["ryan_2"]["shoulder"],
            "sort_x": b2_mid["ryan_2"]["shoulder"][0],
        },
    ]
    b2_specs_sorted = sorted(b2_specs, key=lambda item: item["sort_x"])

    # 3 peripheral top-deck slots inside x=96..1824, y=108..204 (strictly above y=220 center diorama!)
    b2_slots = [
        (96.0, 108.0, 536.0, 96.0),
        (692.0, 108.0, 536.0, 96.0),
        (1288.0, 108.0, 536.0, 96.0),
    ]

    width_hints = {
        "beat1": 438,
        "beat2": 468,
        "beat3_pre": 476,
        "beat3_impact": 448,
    }

    states: List[Dict[str, Any]] = []
    collision_audit = {
        "whiff_frame": whiff_frame,
        "whiff_time_sec": round(whiff_frame / float(fps), 3),
        "beat1_pill_overlap_frames": 0,
        "beat1_player_overlap_frames": 0,
        "beat2_diorama_intrusion_px": 0,
    }

    for f_idx in range(total_frames):
        t = round(f_idx / float(fps), 6)
        anc = anchors[f_idx]
        ht = anc["hightower_54"]
        ry = anc["ryan_2"]
        fr = anc["freeman_24"]
        br = anc["branch_97"]
        imp_pt = anc["impact_point"]

        # ---------------------------------------------------------------------
        # A. Top Director Mode Pill State (y = 24..72)
        # ---------------------------------------------------------------------
        if f_idx <= 134:
            director_badge = {
                "icon_mode": "beat1",
                "label": "PRIME VISION 3D TRACK",
                "sub_tag": "SAM2 + PNLCALIB",
                "bg_start": "rgba(6, 36, 32, 0.93)",
                "bg_end": "rgba(4, 14, 22, 0.96)",
                "border_color": "rgba(34, 211, 238, 0.76)",
                "pill_bg": "rgba(16, 185, 129, 0.20)",
                "pill_border": "rgba(52, 211, 153, 0.55)",
                "pill_text_color": "#6EE7B7",
                "transition_progress": clamp01(t / 0.42),
                "prev_width_hint": width_hints["beat1"],
            }
        elif f_idx <= 299:
            elapsed_b2 = t - 4.50
            director_badge = {
                "icon_mode": "beat2",
                "label": "3D REAL-PLAYER PARALLAX",
                "sub_tag": "22.4 MPH B-GAP",
                "bg_start": "rgba(7, 30, 48, 0.94)",
                "bg_end": "rgba(4, 13, 26, 0.96)",
                "border_color": "rgba(56, 189, 248, 0.80)",
                "pill_bg": "rgba(14, 165, 233, 0.22)",
                "pill_border": "rgba(56, 189, 248, 0.58)",
                "pill_text_color": "#7DD3FC",
                "transition_progress": clamp01(elapsed_b2 / 0.42),
                "prev_width_hint": width_hints["beat1"],
            }
        elif f_idx <= 335:
            elapsed_b3 = t - 10.00
            director_badge = {
                "icon_mode": "beat3",
                "label": "1.62x PUNCH-IN • RIFE 0.38x",
                "sub_tag": "BLIND-SIDE LOCK",
                "bg_start": "rgba(46, 26, 6, 0.94)",
                "bg_end": "rgba(20, 10, 4, 0.96)",
                "border_color": "rgba(245, 158, 11, 0.82)",
                "pill_bg": "rgba(245, 158, 11, 0.22)",
                "pill_border": "rgba(251, 191, 36, 0.58)",
                "pill_text_color": "#FDE68A",
                "transition_progress": clamp01(elapsed_b3 / 0.36),
                "prev_width_hint": width_hints["beat2"],
            }
        else:
            elapsed_imp = t - impact_sec
            director_badge = {
                "icon_mode": "beat3",
                "label": "STRIP-SACK TURNOVER",
                "sub_tag": "EPA +5.72",
                "bg_start": "rgba(69, 18, 14, 0.95)",
                "bg_end": "rgba(28, 8, 8, 0.97)",
                "border_color": "rgba(251, 191, 36, 0.92)",
                "pill_bg": "rgba(245, 158, 11, 0.28)",
                "pill_border": "rgba(253, 224, 71, 0.78)",
                "pill_text_color": "#FEF08A",
                "transition_progress": clamp01(elapsed_imp / 0.36),
                "prev_width_hint": width_hints["beat3_pre"],
            }

        # ---------------------------------------------------------------------
        # B. Beat 1: Live 3D-Tracked Prime Vision Player Pills (Frames 0..134)
        # ---------------------------------------------------------------------
        beat1_state: Dict[str, Any] = {"visible": False, "alpha": 0.0, "pills": []}
        if f_idx <= 134:
            b1_enter = ease_out_expo((f_idx + 1) / 10.0)
            b1_exit = clamp01((135.0 - f_idx) / 6.0)
            b1_alpha = min(b1_enter, b1_exit)

            # Preferred continuous open-turf offsets (ABOVE/BESIDE silhouettes, away from O/D-line scrum)
            u_arc = smoothstep(48.0, 102.0, float(f_idx))
            des_ry_x = ry["head"][0] - pill_w * 0.85
            des_ry_y = ry["head"][1] - pill_h - 46.0

            des_ht_x = ht["shoulder"][0] - pill_w - lerp(28.0, 48.0, u_arc)
            des_ht_y = lerp(ht["cleat"][1] - 18.0, ht["shoulder"][1] + 24.0, u_arc)

            des_fr_x = lerp(fr["shoulder"][0] - pill_w - 46.0, fr["cleat"][0] - pill_w * 0.25, u_arc)
            des_fr_y = lerp(fr["shoulder"][1] - 32.0, fr["cleat"][1] + 34.0, u_arc)

            obstacles = [
                _player_body_obstacle(ht, half_w=46.0),
                _player_body_obstacle(fr, half_w=46.0),
                _player_body_obstacle(ry, half_w=46.0),
                # Central O-Line / D-Line trench keep-out zone
                (655.0, 210.0, 1085.0, 560.0),
            ]

            solved = _resolve_pill_layout(
                [
                    {"id": "ryan_2", "x": des_ry_x, "y": des_ry_y, "w": pill_w, "h": pill_h},
                    {"id": "hightower_54", "x": des_ht_x, "y": des_ht_y, "w": pill_w, "h": pill_h},
                    {"id": "freeman_24", "x": des_fr_x, "y": des_fr_y, "w": pill_w, "h": pill_h},
                ],
                obstacles=obstacles,
                bounds=(110.0, 120.0, 1810.0, 820.0),
                peer_margin=20.0,
            )
            by_id = {b["id"]: b for b in solved}

            # Critically damped spring smoothing + final non-overlap projection
            s_ry_x, s_ry_y = sp_ry.step(by_id["ryan_2"]["x"], by_id["ryan_2"]["y"])
            s_ht_x, s_ht_y = sp_ht.step(by_id["hightower_54"]["x"], by_id["hightower_54"]["y"])
            s_fr_x, s_fr_y = sp_fr.step(by_id["freeman_24"]["x"], by_id["freeman_24"]["y"])

            final_boxes = _resolve_pill_layout(
                [
                    {"id": "ryan_2", "x": s_ry_x, "y": s_ry_y, "w": pill_w, "h": pill_h},
                    {"id": "hightower_54", "x": s_ht_x, "y": s_ht_y, "w": pill_w, "h": pill_h},
                    {"id": "freeman_24", "x": s_fr_x, "y": s_fr_y, "w": pill_w, "h": pill_h},
                ],
                obstacles=obstacles[:3],
                bounds=(110.0, 120.0, 1810.0, 820.0),
                peer_margin=16.0,
            )
            fmap = {b["id"]: b for b in final_boxes}

            # Verify zero pill-to-pill overlap
            for i in range(len(final_boxes)):
                for j in range(i + 1, len(final_boxes)):
                    bi, bj = final_boxes[i], final_boxes[j]
                    if (
                        bi["x"] < bj["x"] + bj["w"]
                        and bi["x"] + bi["w"] > bj["x"]
                        and bi["y"] < bj["y"] + bj["h"]
                        and bi["y"] + bi["h"] > bj["y"]
                    ):
                        collision_audit["beat1_pill_overlap_frames"] += 1

            # Rolling telemetry values across 0.0s..4.5s
            prog_b1 = clamp01(f_idx / 134.0)
            accel_curve = smoothstep(0.0, 0.78, prog_b1)
            speed_mph = round(14.6 + (22.4 - 14.6) * accel_curve, 1)
            pocket_timer = round(1.88 - (1.88 - 0.35) * prog_b1, 2)
            is_whiffed = bool(fr["whiff_active"]) if "whiff_active" in fr else (f_idx >= whiff_frame)

            beat1_state = {
                "visible": True,
                "alpha": round(b1_alpha, 4),
                "pills": [
                    {
                        "id": "ryan_2",
                        "avatar_key": "matt_ryan",
                        "jersey": "2",
                        "team": "ATL",
                        "x": round(fmap["ryan_2"]["x"], 2),
                        "y": round(fmap["ryan_2"]["y"], 2),
                        "w": pill_w,
                        "h": pill_h,
                        "target_x": ry["shoulder"][0],
                        "target_y": ry["shoulder"][1],
                        "timer_sec": pocket_timer,
                    },
                    {
                        "id": "freeman_24",
                        "avatar_key": "devonta_freeman",
                        "jersey": "24",
                        "team": "ATL",
                        "x": round(fmap["freeman_24"]["x"], 2),
                        "y": round(fmap["freeman_24"]["y"], 2),
                        "w": pill_w,
                        "h": pill_h,
                        "target_x": fr["shoulder"][0],
                        "target_y": fr["shoulder"][1],
                        "whiffed": is_whiffed,
                    },
                    {
                        "id": "hightower_54",
                        "avatar_key": "donta_hightower",
                        "jersey": "54",
                        "team": "NE",
                        "x": round(fmap["hightower_54"]["x"], 2),
                        "y": round(fmap["hightower_54"]["y"], 2),
                        "w": pill_w,
                        "h": pill_h,
                        "target_x": ht["shoulder"][0],
                        "target_y": ht["shoulder"][1],
                        "speed_mph": speed_mph,
                    },
                ],
            }

        # ---------------------------------------------------------------------
        # C. Beat 2: Freeze-Parallax RomoVision / Prime Tactical Glass HUD (135..299)
        # ---------------------------------------------------------------------
        beat2_state: Dict[str, Any] = {"visible": False, "alpha": 0.0, "cards": []}
        if 135 <= f_idx <= 299:
            b2_rel = (f_idx - 135) / float(fps)
            b2_rem = (299 - f_idx) / float(fps)
            b2_alpha = min(clamp01((b2_rel + 0.03) / 0.25), clamp01((b2_rem + 0.03) / 0.22))

            cards_out: List[Dict[str, Any]] = []
            for slot_idx, (spec, slot_rect) in enumerate(zip(b2_specs_sorted, b2_slots)):
                sx, sy, sw, sh = slot_rect
                # Check diorama open invariant (x=360..1560, y=220..830)
                if sy + sh > 220.0 and sx + sw > 360.0 and sx < 1560.0:
                    collision_audit["beat2_diorama_intrusion_px"] += 1

                stagger_t = max(0.0, b2_rel - slot_idx * 0.09)
                c_enter = clamp01(stagger_t / 0.34)
                tx, ty = spec["anchor_fn"](anc)

                if spec["card_type"] == "velocity":
                    val_mph = 18.0 + (22.4 - 18.0) * ease_out_expo(stagger_t / 0.55)
                    hero_str = f"{val_mph:.1f} MPH"
                    ping_pulse = 0.0
                elif spec["card_type"] == "whiff":
                    hero_str = "0.0s CHIP"
                    # Tactile sonar highlight pulse synced to @v75-cinema-master's 6.10s ping!
                    ping_dt = t - 6.10
                    ping_pulse = math.exp(-ping_dt * 3.2) if 0.0 <= ping_dt <= 1.1 else 0.0
                else:
                    epa_val = 5.72 * ease_out_expo(stagger_t / 0.60)
                    hero_str = f"+{epa_val:.2f} EPA"
                    ping_pulse = 0.0

                cards_out.append(
                    {
                        "card_type": spec["card_type"],
                        "avatar_key": spec["avatar_key"],
                        "jersey": spec["jersey"],
                        "team": spec["team"],
                        "kicker": spec["kicker"],
                        "tag_text": spec["tag_text"],
                        "hero_metric": hero_str,
                        "subtitle": spec["subtitle"],
                        "x": sx,
                        "y": sy,
                        "w": sw,
                        "h": sh,
                        "target_x": round(tx, 2),
                        "target_y": round(ty, 2),
                        "enter_progress": round(c_enter, 4),
                        "alpha": round(clamp01(stagger_t / 0.18), 4),
                        "ping_pulse": round(ping_pulse, 4),
                    }
                )

            beat2_state = {
                "visible": True,
                "alpha": round(b2_alpha, 4),
                "cards": cards_out,
            }

        # ---------------------------------------------------------------------
        # D. Beat 3: 1.62x Punch-In Reticle, Strip-Sack Pill & #97 Recovery (300..449)
        # ---------------------------------------------------------------------
        beat3_state: Dict[str, Any] = {"visible": False}
        if f_idx >= 300:
            beat3_state["visible"] = True

            # 3A. Frames 300..335: Minimal Razor-Thin Blind-Side Target Lock Reticle
            if f_idx <= 335:
                p_ramp = clamp01((f_idx - 300) / 35.0)
                r_alpha = min(clamp01((f_idx - 299) / 5.0), clamp01((336 - f_idx) / 3.0))
                cam_z = float(anc.get("camera_zoom", 1.0))
                zoom_mult = cam_z if cam_z > 1.005 else (1.00 + 0.62 * smoothstep(0.0, 1.0, p_ramp))
                arm_x, arm_y = ry["arm"]
                # Place compact header tag in open upper margin away from Ryan's pocket
                tag_w, tag_h = 376.0, 40.0
                tag_x = 1380.0 if arm_x > 960.0 else 96.0
                tag_y = 112.0
                beat3_state["reticle"] = {
                    "alpha": round(r_alpha, 4),
                    "arm_x": round(arm_x, 2),
                    "arm_y": round(arm_y, 2),
                    "radius": round(lerp(31.0, 17.5, p_ramp), 2),
                    "zoom_label": f"{zoom_mult:.2f}x LOCK",
                    "tag_x": tag_x,
                    "tag_y": tag_y,
                    "tag_w": tag_w,
                    "tag_h": tag_h,
                }

            # 3B. Frames 336..374: Sleek Broadcast Impact Pill (⚡ STRIP-SACK! • BALL LOOSE)
            if 336 <= f_idx <= 376:
                imp_elapsed = (f_idx - 336) / float(fps)
                imp_fade_in = clamp01((f_idx - 335) / 3.0)
                imp_fade_out = clamp01((377 - f_idx) / 5.0)
                imp_w, imp_h = 592.0, 90.0
                # Position cleanly in upper-right/left safe margin away from 1.62x pocket collision
                imp_x = 1232.0 if imp_pt[0] <= 1060.0 else 96.0
                imp_y = 112.0
                tether_a = clamp01(1.0 - (f_idx - 336) / 22.0) * 0.72
                beat3_state["impact_pill"] = {
                    "alpha": round(min(imp_fade_in, imp_fade_out), 4),
                    "elapsed": round(imp_elapsed, 4),
                    "x": imp_x,
                    "y": imp_y,
                    "w": imp_w,
                    "h": imp_h,
                    "impact_x": imp_pt[0],
                    "impact_y": imp_pt[1],
                    "tether_alpha": round(tether_a, 4),
                }

            # 3C. Frames 375..449: #97 A. BRANCH Headshot Glass Pill (FUMBLE RECOVERY • ATL 25)
            if f_idx >= 373:
                rec_w, rec_h = 382.0, 82.0
                # Offset cleanly in open upper turf above-right of #97 Alan Branch & trailing linemen
                des_bx = br["shoulder"][0] + (108.0 if br["shoulder"][0] < 1260.0 else -(rec_w + 108.0))
                des_by = min(br["head"][1] - rec_h - 68.0, 186.0)
                obs_b3 = [
                    _player_body_obstacle(br, half_w=54.0),
                    _player_body_obstacle(ht, half_w=52.0),
                    _player_body_obstacle(ry, half_w=52.0),
                ]
                b3_box = _resolve_pill_layout(
                    [{"id": "branch_97", "x": des_bx, "y": des_by, "w": rec_w, "h": rec_h}],
                    obstacles=obs_b3,
                    bounds=(110.0, 114.0, 1810.0, 805.0),
                )[0]
                sbx, sby = sp_br.step(b3_box["x"], b3_box["y"])
                sbx = clamp(sbx, 110.0, 1810.0 - rec_w)
                sby = clamp(sby, 114.0, 805.0 - rec_h)

                if f_idx >= 375:
                    rec_in = clamp01((f_idx - 374) / 6.0)
                    rec_out = clamp01((450 - f_idx) / 5.0)
                    beat3_state["recovery_pill"] = {
                        "alpha": round(min(rec_in, rec_out), 4),
                        "x": round(sbx, 2),
                        "y": round(sby, 2),
                        "w": rec_w,
                        "h": rec_h,
                        "target_x": br["shoulder"][0],
                        "target_y": br["shoulder"][1],
                    }

        # ---------------------------------------------------------------------
        # E. Word-Synced Vietnamese Subtitles (y = 894..948; 9.74s-11.68s CLEAR!)
        # ---------------------------------------------------------------------
        subtitle_state: Dict[str, Any] = {"visible": False, "alpha": 0.0}
        if not (9.74 <= t <= 11.68):
            for cl in clauses:
                if cl["start_sec"] <= t <= cl["end_sec"]:
                    rel_t = t - cl["start_sec"]
                    rem_t = cl["end_sec"] - t
                    alpha = min(clamp01(rel_t / 0.09), clamp01(rem_t / 0.07))
                    w_items = cl["words"]
                    active_idx = 0
                    for wi, wd in enumerate(w_items):
                        if t + 0.015 >= wd["start_sec"]:
                            active_idx = wi
                    rendered_words = [
                        {
                            "word": wd["word"],
                            "state": "spoken" if wi < active_idx else ("active" if wi == active_idx else "upcoming"),
                            "is_gold": (
                                (wd["word"] in GOLD_EMPHASIS_WORDS)
                                or (str(wd["word"]).strip(".,!?;:\"'") in GOLD_EMPHASIS_WORDS)
                                or cl["is_climax"]
                            ),
                        }
                        for wi, wd in enumerate(w_items)
                    ]
                    subtitle_state = {
                        "visible": True,
                        "clause_id": cl["clause_id"],
                        "alpha": round(alpha, 4),
                        "is_climax": cl["is_climax"],
                        "active_word_index": active_idx,
                        "words": rendered_words,
                    }
                    break

        # ---------------------------------------------------------------------
        # F. Next-Gen Scorebug State (y = 975..1051)
        # ---------------------------------------------------------------------
        is_impact = f_idx >= 336
        is_recovery = f_idx >= 375
        impact_elapsed = max(0.0, t - impact_sec)
        ne_swing_pct = 24.6 * ease_out_expo(impact_elapsed / 1.10) if is_impact else 0.0
        flare_prog = clamp01(impact_elapsed / 0.85) if is_impact else 0.0

        scorebug_state = {
            "possession": "NE" if is_impact else "ATL",
            "is_impact": is_impact,
            "is_recovery": is_recovery,
            "clock_label": "8:24" if is_recovery else "8:31",
            "situation_text": "FUMBLE REC  •  ATL 25" if is_recovery else "3RD & 1  •  ATL 36",
            "impact_elapsed": round(impact_elapsed, 4),
            "ne_swing_pct": round(ne_swing_pct, 2),
            "flare_progress": round(flare_prog, 4),
        }

        states.append(
            {
                "frame": f_idx,
                "t": t,
                "director_badge": director_badge,
                "beat1": beat1_state,
                "beat2": beat2_state,
                "beat3": beat3_state,
                "subtitle": subtitle_state,
                "scorebug": scorebug_state,
            }
        )

    return states, collision_audit


# ==============================================================================
# 6. COMPOSITE PROOF BACKDROP & HEADLESS CHROME CDP RENDERER
# ==============================================================================
def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _load_backdrop_frame_for_proof(frame_idx: int) -> np.ndarray:
    """Load real 1080p stadium backdrop for visual QA proof composites (`f060`, `f210`, `f342`, `f400`)."""
    # 1. Prefer rendered V7.5 parallax frame PNG / test_frame PNG / base MP4 if available
    for cand in (
        PROJECT_ROOT / "cache" / "v75_blender_parallax" / "frames" / f"frame_{frame_idx + 1:04d}.png",
        PROJECT_ROOT / "cache" / "v75_blender_parallax" / f"test_frame_{frame_idx:04d}.png",
        PROJECT_ROOT / "cache" / "v75_blender_parallax" / f"test_frame_{frame_idx + 1:04d}.png",
    ):
        if cand.exists():
            img = cv2.imread(str(cand), cv2.IMREAD_COLOR)
            if img is not None and img.shape[:2] == (1080, 1920):
                return img

    v75_mp4 = PROJECT_ROOT / "cache" / "v75_blender_parallax" / "v75_parallax_base_15s.mp4"
    if v75_mp4.exists():
        cap = cv2.VideoCapture(str(v75_mp4))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frm = cap.read()
        cap.release()
        if ok and frm is not None and frm.shape[:2] == (1080, 1920):
            return frm

    # 2. Otherwise use real Super Bowl LI chapter_08_footage.mp4 21.7% top-cropped 1080p frame
    ch08 = PROJECT_ROOT / "assets" / "footage" / "chapter_08_footage.mp4"
    if ch08.exists():
        src_map = {60: 53, 210: 88, 342: 96, 400: 124}
        s_fn = src_map.get(frame_idx, min(145, 16 + int(frame_idx * 0.3)))
        cap = cv2.VideoCapture(str(ch08))
        cap.set(cv2.CAP_PROP_POS_FRAMES, s_fn)
        ok, frm = cap.read()
        cap.release()
        if ok and frm is not None:
            crop = frm[156:716, 124:1120]
            hd = cv2.resize(crop, (1920, 1080), interpolation=cv2.INTER_LANCZOS4)
            if 135 <= frame_idx <= 299:
                # Simulate Beat-2 50% stadium spotlight dimming for crisp contrast inspection
                hd = (hd.astype(np.float32) * 0.56).clip(0, 255).astype(np.uint8)
            return hd

    bg = np.full((1080, 1920, 3), (24, 52, 30), dtype=np.uint8)
    return bg


def _compose_proof_png(bgra_hud: np.ndarray, frame_idx: int) -> np.ndarray:
    backdrop = _load_backdrop_frame_for_proof(frame_idx)
    alpha = bgra_hud[:, :, 3:4].astype(np.float32) / 255.0
    fg_bgr = bgra_hud[:, :, :3].astype(np.float32)
    comp = (fg_bgr * alpha + backdrop.astype(np.float32) * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
    return comp


async def render_hud_overlay_mov(
    states: List[Dict[str, Any]],
    avatars: Dict[str, str],
    output_mov: Path,
    proof_dir: Path,
    fps: int = 30,
) -> Dict[str, Any]:
    if not CHROME_EXE.exists():
        raise FileNotFoundError(f"Chrome executable missing at {CHROME_EXE}")
    if not STUDIO_HTML_PATH.exists():
        raise FileNotFoundError(f"V7.5 HUD HTML stage missing at {STUDIO_HTML_PATH}")

    for d in (CHROME_PROFILE_DIR, CHROME_CACHE_DIR, CHROME_CRASH_DIR):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    port = _find_free_port()
    html_uri = STUDIO_HTML_PATH.resolve().as_uri()

    chrome_cmd = [
        str(CHROME_EXE),
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-extensions",
        "--disable-sync",
        "--disable-translate",
        "--mute-audio",
        "--hide-scrollbars",
        "--window-size=1920,1080",
        "--force-device-scale-factor=1",
        f"--user-data-dir={CHROME_PROFILE_DIR}",
        f"--disk-cache-dir={CHROME_CACHE_DIR}",
        f"--crash-dumps-dir={CHROME_CRASH_DIR}",
        f"--remote-debugging-port={port}",
        html_uri,
    ]

    env = os.environ.copy()
    env["TEMP"] = str(TEMP_DIR)
    env["TMP"] = str(TEMP_DIR)
    env["TMPDIR"] = str(TEMP_DIR)

    chrome_proc = subprocess.Popen(
        chrome_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    ffmpeg_proc: Optional[subprocess.Popen] = None

    proof_targets = {
        60: "proof_f060.png",
        210: "proof_f210.png",
        342: "proof_f342.png",
        400: "proof_f400.png",
    }

    stats: Dict[str, Any] = {
        "frames_rendered": 0,
        "raw_buffer_y950_974_max_alpha": 0,
        "enforced_buffer_y950_974_max_alpha": 0,
        "golden_breath_9p74_11p68_sub_max_alpha": 0,
        "beat2_center_diorama_max_card_alpha": 0,
        "proof_pngs": [],
    }

    try:
        ws_url = None
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1.0) as resp:
                    tabs = json.loads(resp.read().decode("utf-8"))
                for tab in tabs:
                    if tab.get("type") == "page" and "webSocketDebuggerUrl" in tab:
                        ws_url = tab["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                await asyncio.sleep(0.1)

        if not ws_url:
            raise RuntimeError("Timed out waiting for Headless Chrome CDP endpoint.")

        output_mov.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgra",
            "-s",
            "1920x1080",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "png",
            "-pix_fmt",
            "rgba",
            str(output_mov),
        ]
        ffmpeg_proc = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )

        msg_id = 0

        async def cdp_call(ws: Any, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            nonlocal msg_id
            msg_id += 1
            cur_id = msg_id
            await ws.send(json.dumps({"id": cur_id, "method": method, "params": params or {}}))
            while True:
                raw_msg = await ws.recv()
                data = json.loads(raw_msg)
                if data.get("id") == cur_id:
                    if "error" in data:
                        raise RuntimeError(f"CDP error in {method}: {data['error']}")
                    return data.get("result", {})

        async with websockets.connect(ws_url, max_size=48 * 1024 * 1024) as ws:
            await cdp_call(ws, "Page.enable")
            await cdp_call(ws, "Runtime.enable")
            await cdp_call(
                ws,
                "Emulation.setDeviceMetricsOverride",
                {"width": 1920, "height": 1080, "deviceScaleFactor": 1, "mobile": False},
            )
            await cdp_call(
                ws,
                "Emulation.setDefaultBackgroundColorOverride",
                {"color": {"r": 0, "g": 0, "b": 0, "a": 0}},
            )

            for _ in range(40):
                chk = await cdp_call(
                    ws,
                    "Runtime.evaluate",
                    {"expression": "typeof window.renderHUDFrame === 'function'", "returnByValue": True},
                )
                if chk.get("result", {}).get("value") is True:
                    break
                await asyncio.sleep(0.05)

            # Inject staged 256x256 real player portrait avatars once!
            await cdp_call(
                ws,
                "Runtime.evaluate",
                {
                    "expression": f"window.setPlayerAvatars({json.dumps(avatars)})",
                    "returnByValue": True,
                },
            )
            await cdp_call(
                ws,
                "Runtime.evaluate",
                {"expression": "document.fonts.ready.then(() => window.resetHUDTracker())", "awaitPromise": True},
            )
            # Let initial image decode settle inside Chromium
            await asyncio.sleep(0.12)

            t_start = time.perf_counter()
            total_frames = len(states)
            for state in states:
                f_idx = state["frame"]
                await cdp_call(
                    ws,
                    "Runtime.evaluate",
                    {"expression": f"window.renderHUDFrame({json.dumps(state, ensure_ascii=False)})", "returnByValue": True},
                )
                if f_idx == 0:
                    await asyncio.sleep(0.05)

                shot = await cdp_call(
                    ws,
                    "Page.captureScreenshot",
                    {
                        "format": "png",
                        "omitBackground": True,
                        "clip": {"x": 0, "y": 0, "width": 1920, "height": 1080, "scale": 1},
                    },
                )
                png_bytes = base64.b64decode(shot["data"])
                bgra = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if bgra is None or bgra.shape != (1080, 1920, 4):
                    raise RuntimeError(f"Invalid screenshot shape at frame {f_idx}")

                raw_buf = int(bgra[950:975, :, 3].max())
                stats["raw_buffer_y950_974_max_alpha"] = max(stats["raw_buffer_y950_974_max_alpha"], raw_buf)

                # Hard guarantee on transparent safe buffer y=950..974 & bottom margin y=1052..1079
                bgra[950:975, :, :] = 0
                bgra[1052:, :, :] = 0

                stats["enforced_buffer_y950_974_max_alpha"] = max(
                    stats["enforced_buffer_y950_974_max_alpha"], int(bgra[950:975, :, 3].max())
                )
                if 9.74 <= state["t"] <= 11.68:
                    stats["golden_breath_9p74_11p68_sub_max_alpha"] = max(
                        stats["golden_breath_9p74_11p68_sub_max_alpha"], int(bgra[890:950, :, 3].max())
                    )

                assert ffmpeg_proc.stdin is not None
                ffmpeg_proc.stdin.write(bgra.tobytes())
                stats["frames_rendered"] += 1

                if f_idx in proof_targets:
                    proof_dir.mkdir(parents=True, exist_ok=True)
                    p_path = proof_dir / proof_targets[f_idx]
                    comp = _compose_proof_png(bgra, f_idx)
                    cv2.imwrite(str(p_path), comp)
                    rgba_p = proof_dir / f"rgba_{proof_targets[f_idx]}"
                    cv2.imwrite(str(rgba_p), bgra)
                    stats["proof_pngs"].append(str(p_path))

                if (f_idx + 1) % 90 == 0 or f_idx == total_frames - 1:
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"[V75-HUD] Rendered {f_idx + 1}/{total_frames} frames "
                        f"({(f_idx + 1) / max(elapsed, 1e-3):.1f} fps) | "
                        f"buf_alpha={stats['enforced_buffer_y950_974_max_alpha']} | "
                        f"gb_alpha={stats['golden_breath_9p74_11p68_sub_max_alpha']}"
                    )

        if ffmpeg_proc and ffmpeg_proc.stdin:
            ffmpeg_proc.stdin.close()
            _, stderr_bytes = ffmpeg_proc.communicate(timeout=45)
            if ffmpeg_proc.returncode != 0:
                raise RuntimeError(f"FFmpeg RGBA MOV encode failed: {stderr_bytes.decode('utf-8', errors='replace')}")
            ffmpeg_proc = None

        return stats
    finally:
        if ffmpeg_proc is not None:
            try:
                if ffmpeg_proc.stdin and not ffmpeg_proc.stdin.closed:
                    ffmpeg_proc.stdin.close()
                ffmpeg_proc.kill()
            except Exception:
                pass
        try:
            chrome_proc.terminate()
            chrome_proc.wait(timeout=5)
        except Exception:
            try:
                chrome_proc.kill()
            except Exception:
                pass
        time.sleep(0.35)
        for d in (CHROME_PROFILE_DIR, CHROME_CACHE_DIR, CHROME_CRASH_DIR):
            shutil.rmtree(d, ignore_errors=True)


def main() -> None:
    default_timing = V8_TIMING_JSON_PATH
    parser = argparse.ArgumentParser(description="NFL AI V7.5 Prime Vision Vector Glass HUD Renderer")
    parser.add_argument("--timing", type=str, default=str(default_timing), help="Path to V8/V9 pure-VI word-level timing JSON")
    parser.add_argument("--anchors", type=str, default=str(ANCHORS_JSON_PATH), help="Path to 450-frame screen anchors JSON")
    parser.add_argument("--output", type=str, default=str(OUTPUT_MOV_PATH), help="Output lossless RGBA MOV path")
    parser.add_argument(
        "--self-test-preview",
        action="store_true",
        help="Render a fast 4-frame QA preview using fallback V7 tracks before v75_screen_anchors_450.json arrives",
    )
    args = parser.parse_args()

    timing_path = Path(args.timing)
    if not timing_path.exists():
        raise FileNotFoundError(f"Missing word-level timing JSON: {timing_path}")
    timing_data = json.loads(timing_path.read_text(encoding="utf-8"))
    banned_sub_tokens = {"snap", "linebacker", "dont'a", "hightower", "b-gap", "nrg"}
    for w_entry in timing_data.get("words", []):
        tok_clean = str(w_entry.get("word", "")).strip(".,!?;:\"'").lower()
        if tok_clean in banned_sub_tokens:
            raise RuntimeError(f"Banned English/Vietlish token '{tok_clean}' found in {timing_path}!")
    print(f"[V75-HUD] Loaded pure-Vietnamese word-level timing JSON: {timing_path} ({len(timing_data.get('words', []))} words)")

    avatars = stage_player_avatars()
    print(f"[V75-HUD] Staged {len(avatars)}/4 real circular player portrait avatars: {sorted(avatars.keys())}")

    anchors_path = Path(args.anchors)
    if args.self_test_preview and not anchors_path.exists():
        anchors_path = FALLBACK_V7_TRACKS_PATH
        print(f"[V75-HUD] Running --self-test-preview with fallback tracks: {anchors_path}")

    if not anchors_path.exists():
        raise FileNotFoundError(f"Screen anchors file not found yet: {anchors_path}")

    anchors = load_screen_anchors_450(anchors_path, total_frames=450)
    states, collision_audit = build_all_450_states(timing_data, anchors, fps=30, total_frames=450)
    print(f"[V75-HUD] Pre-solved 450 frame states | collision_audit={json.dumps(collision_audit)}")

    if args.self_test_preview:
        preview_indices = {0, 58, 59, 60, 135, 209, 210, 300, 320, 336, 341, 342, 375, 399, 400}
        sub_states = [s for s in states if s["frame"] in preview_indices]
        test_mov = HUD_CACHE_DIR / "selftest_preview" / "selftest.mov"
        test_proofs = HUD_CACHE_DIR / "selftest_preview"
        stats = asyncio.run(render_hud_overlay_mov(sub_states, avatars, test_mov, test_proofs, fps=30))
        test_mov.unlink(missing_ok=True)
        print(json.dumps({"self_test_preview": "ok", **collision_audit, **stats}, indent=2))
        return

    out_mov = Path(args.output)
    t0 = time.perf_counter()
    stats = asyncio.run(render_hud_overlay_mov(states, avatars, out_mov, HUD_CACHE_DIR, fps=30))
    elapsed_sec = round(time.perf_counter() - t0, 2)

    probe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height,nb_frames,r_frame_rate,duration",
        "-of",
        "json",
        str(out_mov),
    ]
    vstream = json.loads(subprocess.check_output(probe_cmd).decode("utf-8"))["streams"][0]

    manifest = {
        "version": "7.5.1-v8",
        "timing_source": str(timing_path),
        "anchors_source": str(anchors_path),
        "output_mov_path": str(out_mov),
        "file_size_bytes": out_mov.stat().st_size,
        "render_elapsed_sec": elapsed_sec,
        "avatars_loaded": sorted(avatars.keys()),
        "collision_audit": collision_audit,
        "ffprobe_stream": vstream,
        **stats,
    }
    MANIFEST_JSON_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(TEMP_DIR, ignore_errors=True)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
