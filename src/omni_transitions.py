"""Gemini Omni Flash Cold-Open First-and-Last-Frame Transition Engine.

Standalone optional module integrating the official `google-genai` SDK (Interactions API +
Files API per `gemini-omni-flash-api/SKILL.md`) to synthesize smooth first-and-last-frame
transitions between a real NFL stadium turf broadcast frame (starting keyframe) and an
All-22 22-player tactical X/O chalkboard frame (ending keyframe) for the first 30-second
Cold Open.

Key Capabilities:
  - Configurable `model_name: str = "gemini-omni-1.1-flash"` with automatic model-not-found
    fallback to `"gemini-omni-1.2-flash"` (the active model in `gemini-omni-flash-api/SKILL.md`).
  - Integrated `.env` key pool rotation via `GoogleKeyPoolManager` (`src/api_key_manager.py`).
  - FFmpeg pre-processing helper (`<=15s` trimming, proportional `1280x720`/`1920x1080` scaling,
    and `--strip-audio` for full sound regeneration).
  - Zero-crash local OpenCV fallback renderer (tactical laser-grid scanline sweep + smoothstep
    morph transition MP4) for `--dry-run` and offline environments.
  - Strict `D:\\NFL AI\\cache\\omni_transitions\\` containment (0 bytes written to `C:\\`).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# =============================================================================
# STRICT D: DRIVE CONTAINMENT (EXECUTED BEFORE ANY THIRD-PARTY IMPORTS)
# =============================================================================
PROJECT_ROOT = Path(os.environ.get("NFL_PROJECT_ROOT", r"D:\NFL AI")).resolve()
CACHE_ROOT = Path(os.environ.get("NFL_CACHE_DIR", str(PROJECT_ROOT / "cache"))).resolve()


def enforce_d_drive_containment(cache_root: Path = CACHE_ROOT) -> dict[str, str]:
    """Redirect OS temp and ML caches strictly to `D:\\NFL AI\\cache\\` (0 bytes on `C:\\`)."""
    temp_dir = cache_root / "temp"
    hf_dir = cache_root / "hf"
    torch_dir = cache_root / "torch"
    easyocr_dir = cache_root / "easyocr"
    mpl_dir = cache_root / "matplotlib"
    fc_dir = cache_root / "fontconfig"

    for directory in (cache_root, temp_dir, hf_dir, torch_dir, easyocr_dir, mpl_dir, fc_dir):
        directory.mkdir(parents=True, exist_ok=True)

    env_vars = {
        "TEMP": str(temp_dir),
        "TMP": str(temp_dir),
        "TMPDIR": str(temp_dir),
        "HF_HOME": str(hf_dir),
        "HUGGINGFACE_HUB_CACHE": str(hf_dir / "hub"),
        "TORCH_HOME": str(torch_dir),
        "EASYOCR_MODULE_PATH": str(easyocr_dir),
        "MODULE_PATH": str(easyocr_dir),
        "MPLCONFIGDIR": str(mpl_dir),
        "FONTCONFIG_PATH": str(fc_dir),
        "PYTHONIOENCODING": "utf-8",
    }
    for k, v in env_vars.items():
        os.environ[k] = v

    tempfile.tempdir = str(temp_dir)
    return env_vars


enforce_d_drive_containment()

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
import mimetypes
import re
import shutil
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import urllib.parse

import cv2
import numpy as np

try:
    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types as genai_types
    HAS_GOOGLE_GENAI = True
except ImportError:  # pragma: no cover
    genai = None  # type: ignore
    genai_errors = None  # type: ignore
    genai_types = None  # type: ignore
    HAS_GOOGLE_GENAI = False

try:
    from src.api_key_manager import AllKeysExhaustedError, GoogleKeyPoolManager, is_rate_limit_error
except ImportError:  # pragma: no cover
    GoogleKeyPoolManager = None  # type: ignore
    AllKeysExhaustedError = RuntimeError  # type: ignore

    def is_rate_limit_error(exc: BaseException) -> bool:  # type: ignore
        return "429" in str(exc) or "quota" in str(exc).lower()

logger = logging.getLogger("nfl_pipeline.omni_transitions")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

DEFAULT_PRIMARY_MODEL = "gemini-omni-1.1-flash"
DEFAULT_FALLBACK_MODEL = "gemini-omni-1.2-flash"
DEFAULT_TRANSITIONS_DIR = CACHE_ROOT / "omni_transitions"

MIN_DURATION_SECONDS = 3
MAX_INTERPOLATION_SECONDS = 10
MAX_COLD_OPEN_TOTAL_SECONDS = 30
VALID_RESOLUTIONS = {"360p", "720p", "1080p", "4k"}
VALID_ASPECT_RATIOS = {"16:9", "9:16"}

DEFAULT_COLD_OPEN_PROMPT = (
    "In a single continuous shot with no scene cuts, smoothly transition from live NFL stadium "
    "emerald turf broadcast footage into an overhead All-22 22-player tactical X-and-O chalkboard "
    "diagram as glowing emerald and gold laser scanlines trace offensive pass routes and defensive "
    "coverage zones. Sound design: deep cinematic broadcast sub-bass whoosh and subtle tactical "
    "telemetry pulse. No dialogue."
)


# =============================================================================
# SECURITY SANITIZATION & MODEL-FALLBACK HELPERS
# =============================================================================

def strip_query_params(url: Optional[str]) -> str:
    """Strip query parameters from File API URIs for clean logging and security."""
    if not url:
        return ""
    parsed = urllib.parse.urlparse(str(url))
    return urllib.parse.urlunparse(parsed._replace(query=""))


def normalize_file_uri(uri: Optional[str]) -> Optional[str]:
    """Normalize any Gemini Files API reference to `https://generativelanguage.googleapis.com/files/<id>`."""
    if not uri:
        return None
    match = re.search(r"files/([a-zA-Z0-9_-]+)", str(uri))
    if match:
        return f"https://generativelanguage.googleapis.com/files/{match.group(1)}"
    return strip_query_params(uri)


def sanitize_sdk_error(err: Any, active_key: Optional[str] = None) -> str:
    """Redact API keys, OAuth tokens, and query secrets from SDK error messages."""
    if not err:
        return ""
    if HAS_GOOGLE_GENAI and genai_errors is not None and isinstance(err, genai_errors.APIError):
        parts = []
        if getattr(err, "code", None):
            parts.append(str(err.code))
        if getattr(err, "status", None):
            parts.append(f"({err.status})")
        if getattr(err, "message", None):
            parts.append(f": {err.message}")
        err_str = " ".join(parts) if parts else str(err)
    else:
        err_str = str(err)

    if active_key and len(active_key) >= 8:
        err_str = err_str.replace(active_key, "[REDACTED_KEY]")
    err_str = re.sub(r"AIza[0-9A-Za-z_\-]{30,}", "[REDACTED_KEY]", err_str)
    err_str = re.sub(r"AQ\.[0-9A-Za-z_\-]{20,}", "[REDACTED_KEY]", err_str)
    err_str = re.sub(r"ya29\.[0-9A-Za-z_\-]+", "[REDACTED_TOKEN]", err_str)
    err_str = re.sub(
        r"([?&](?:key|api_key|apiKey|access_token|auth|signature)=)[^&\s\"'<>()]+",
        r"\1[REDACTED]",
        err_str,
    )
    err_str = re.sub(r"\s+", " ", err_str).strip()
    return err_str[:497] + "..." if len(err_str) > 500 else err_str


def is_model_not_found_error(exc: BaseException) -> bool:
    """Detect whether an exception indicates a model ID is unavailable / 404 NOT_FOUND.

    Used to fall back cleanly from `gemini-omni-1.1-flash` to `gemini-omni-1.2-flash`
    per `gemini-omni-flash-api/SKILL.md`.
    """
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    status = str(getattr(exc, "status", "") or "").upper()
    msg = str(exc).lower()

    if code in (404, "404") or status == "NOT_FOUND":
        return True
    not_found_phrases = (
        "not found",
        "not_found",
        "is not supported",
        "unknown model",
        "model does not exist",
        "unsupported model",
    )
    return any(phrase in msg for phrase in not_found_phrases)


def detect_mime_type(file_path: Union[str, Path]) -> str:
    """Determine standard MIME type for Files API uploads."""
    ext = Path(file_path).suffix.lower()
    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".mp4": "video/mp4",
    }
    if ext in mime_map:
        return mime_map[ext]
    guessed, _ = mimetypes.guess_type(str(file_path))
    return guessed or "application/octet-stream"


# =============================================================================
# CONFIGURATION & RESULT DATACLASSES
# =============================================================================

@dataclass
class OmniTransitionConfig:
    """Validated configuration for Cold-Open first-and-last-frame transitions."""
    model_name: str = DEFAULT_PRIMARY_MODEL
    fallback_model_name: str = DEFAULT_FALLBACK_MODEL
    duration_sec: int = 6
    cold_open_window_sec: int = MAX_COLD_OPEN_TOTAL_SECONDS
    aspect_ratio: str = "16:9"
    resolution: str = "1080p"
    fps: int = 30
    strip_audio: bool = False
    timeout_sec: int = 600
    prompt: str = DEFAULT_COLD_OPEN_PROMPT

    def validate(self) -> str:
        """Validate transition parameters against Gemini Omni Flash SDK constraints."""
        if not isinstance(self.duration_sec, int) or isinstance(self.duration_sec, bool):
            raise ValueError(f"duration_sec must be an integer (got {self.duration_sec!r}).")
        if not (MIN_DURATION_SECONDS <= self.duration_sec <= MAX_INTERPOLATION_SECONDS):
            raise ValueError(
                f"First-and-last-frame transitions support {MIN_DURATION_SECONDS}s to "
                f"{MAX_INTERPOLATION_SECONDS}s per clip (got {self.duration_sec}s)."
            )
        if not (self.duration_sec <= self.cold_open_window_sec <= MAX_COLD_OPEN_TOTAL_SECONDS):
            raise ValueError(
                f"cold_open_window_sec must be between {self.duration_sec}s and "
                f"{MAX_COLD_OPEN_TOTAL_SECONDS}s (got {self.cold_open_window_sec}s)."
            )
        if self.resolution not in VALID_RESOLUTIONS:
            raise ValueError(f"Invalid resolution '{self.resolution}'. Supported: {sorted(VALID_RESOLUTIONS)}")
        if self.aspect_ratio not in VALID_ASPECT_RATIOS:
            raise ValueError(f"Invalid aspect_ratio '{self.aspect_ratio}'. Supported: {sorted(VALID_ASPECT_RATIOS)}")
        if self.timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be > 0 (got {self.timeout_sec}).")
        return f"{self.duration_sec}s"

    def target_dimensions(self) -> Tuple[int, int]:
        """Map `(resolution, aspect_ratio)` to exact `(width, height)` pixel dimensions."""
        landscape_dims = {
            "360p": (640, 360),
            "720p": (1280, 720),
            "1080p": (1920, 1080),
            "4k": (3840, 2160),
        }
        w, h = landscape_dims[self.resolution]
        return (w, h) if self.aspect_ratio == "16:9" else (h, w)


@dataclass
class OmniTransitionResult:
    """Structured output manifest for a synthesized Cold-Open transition."""
    status: str
    backend: str  # "google_genai_interactions" | "opencv_laser_morph_fallback"
    requested_model: str
    resolved_model: str
    fallback_triggered: bool
    first_frame_path: str
    last_frame_path: str
    output_video_path: str
    duration_sec: int
    resolution: str
    aspect_ratio: str
    frame_count: int
    file_size_bytes: int
    interaction_id: Optional[str] = None
    request_preview: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# =============================================================================
# AUTHENTIC 1080p NFL TURF & ALL-22 22-PLAYER CHALKBOARD KEYFRAME SYNTHESIZERS
# =============================================================================

def render_nfl_turf_broadcast_frame(
    output_path: Path,
    width: int = 1920,
    height: int = 1080,
) -> Path:
    """Synthesize a crisp 16:9 NFL stadium turf broadcast starting keyframe (`first_frame`)."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    # 1. Alternating mowed stadium emerald turf stripes
    num_stripes = 12
    stripe_w = max(1, width // num_stripes)
    for s_idx in range(num_stripes + 1):
        x0 = s_idx * stripe_w
        x1 = min(width, (s_idx + 1) * stripe_w)
        bgr = (34, 128, 38) if s_idx % 2 == 0 else (28, 110, 31)
        canvas[:, x0:x1] = bgr

    # 2. Yard lines, hash marks, and protected yard numbers (aligned safely around y=895)
    for s_idx in range(1, num_stripes):
        x = s_idx * stripe_w
        cv2.line(canvas, (x, int(height * 0.08)), (x, int(height * 0.94)), (225, 232, 225), 2, cv2.LINE_AA)

    for hx in range(40, width - 40, max(16, stripe_w // 5)):
        cv2.line(canvas, (hx, int(height * 0.36)), (hx, int(height * 0.38)), (200, 215, 200), 2)
        cv2.line(canvas, (hx, int(height * 0.62)), (hx, int(height * 0.64)), (200, 215, 200), 2)

    yard_labels = ["20", "30", "40", "50", "40", "30", "20"]
    y_num = int(round(height * (895.0 / 1080.0)))
    for idx, yd_txt in enumerate(yard_labels):
        lx = int(width * (0.16 + idx * 0.11))
        cv2.putText(
            canvas,
            yd_txt,
            (lx - 22, y_num),
            cv2.FONT_HERSHEY_DUPLEX,
            0.95 * (height / 1080.0),
            (218, 228, 218),
            2,
            cv2.LINE_AA,
        )

    # 3. Broadcast TV Line of Scrimmage (blue) & 1st-Down Line (gold)
    los_x = int(width * 0.44)
    fd_x = int(width * 0.60)
    overlay = canvas.copy()
    cv2.line(overlay, (los_x, int(height * 0.08)), (los_x, int(height * 0.94)), (225, 120, 25), 5, cv2.LINE_AA)
    cv2.line(overlay, (fd_x, int(height * 0.08)), (fd_x, int(height * 0.94)), (25, 215, 248), 5, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)

    # 4. Live broadcast 22-player pre-snap silhouette & jersey markers (11 NE offense vs 11 ATL defense)
    cy = height // 2
    offense_coords = [
        (los_x - 32, cy - 110), (los_x - 32, cy - 55), (los_x - 32, cy),
        (los_x - 32, cy + 55), (los_x - 32, cy + 110),  # 5 OL
        (los_x - 105, cy),                               # QB #12
        (los_x - 148, cy + 48),                          # RB #28
        (los_x - 36, cy + 158),                          # TE #87
        (los_x - 42, cy - 225), (los_x - 58, cy - 155), (los_x - 42, cy + 235),  # 3 WR
    ]
    defense_coords = [
        (los_x + 34, cy - 92), (los_x + 34, cy - 30), (los_x + 34, cy + 30), (los_x + 34, cy + 92),  # 4 DL
        (los_x + 108, cy - 38), (los_x + 108, cy + 42), (los_x + 86, cy - 148),                      # 3 LB/NB
        (los_x + 78, cy - 225), (los_x + 78, cy + 235),                                              # 2 CB
        (los_x + 195, cy - 105), (los_x + 250, cy + 60),                                             # 2 S
    ]

    scale = max(0.65, height / 1080.0)
    r_p = max(10, int(14 * scale))
    for px, py in offense_coords:
        cv2.circle(canvas, (px, py + 4), r_p + 2, (12, 38, 12), -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), r_p, (75, 36, 6), -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), r_p, (245, 245, 245), 2, cv2.LINE_AA)

    for px, py in defense_coords:
        cv2.circle(canvas, (px, py + 4), r_p + 2, (12, 38, 12), -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), r_p, (42, 22, 175), -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), r_p, (220, 220, 220), 2, cv2.LINE_AA)

    # 5. Subtle stadium floodlight radial vignette
    yy, xx = np.ogrid[:height, :width]
    norm_r2 = ((xx - width * 0.5) / (width * 0.62)) ** 2 + ((yy - height * 0.5) / (height * 0.62)) ** 2
    vignette = np.clip(1.0 - 0.28 * norm_r2, 0.62, 1.0).astype(np.float32)
    canvas = np.clip(canvas.astype(np.float32) * vignette[..., None], 0, 255).astype(np.uint8)

    # 6. Top safe-band Cold Open broadcast slate (strictly inside y=30..75 equivalent)
    top_y0, top_y1 = int(height * (30.0 / 1080.0)), int(height * (74.0 / 1080.0))
    hud = canvas.copy()
    cv2.rectangle(hud, (int(width * 0.04), top_y0), (int(width * 0.46), top_y1), (22, 18, 14), -1)
    cv2.addWeighted(hud, 0.85, canvas, 0.15, 0, canvas)
    cv2.rectangle(canvas, (int(width * 0.04), top_y0), (int(width * 0.46), top_y1), (24, 191, 245), 2)
    cv2.putText(
        canvas,
        "COLD OPEN // LIVE BROADCAST TURF CAM (11v11 PRE-SNAP)",
        (int(width * 0.055), top_y1 - max(10, int(13 * scale))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62 * scale,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )

    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return output_path


def render_all22_chalkboard_frame(
    output_path: Path,
    width: int = 1920,
    height: int = 1080,
) -> Path:
    """Synthesize an authentic All-22 22-player X/O tactical chalkboard keyframe (`last_frame`)."""
    canvas = np.full((height, width, 3), (18, 22, 16), dtype=np.uint8)
    scale = max(0.65, height / 1080.0)

    # 1. Tactical micro-grid & yardlines
    grid_step = max(24, int(40 * scale))
    for gx in range(0, width, grid_step):
        cv2.line(canvas, (gx, 0), (gx, height), (28, 38, 28), 1)
    for gy in range(0, height, grid_step):
        cv2.line(canvas, (0, gy), (width, gy), (28, 38, 28), 1)

    num_stripes = 12
    stripe_w = max(1, width // num_stripes)
    for s_idx in range(1, num_stripes):
        x = s_idx * stripe_w
        cv2.line(canvas, (x, int(height * 0.08)), (x, int(height * 0.94)), (62, 86, 68), 2, cv2.LINE_AA)

    los_x = int(width * 0.44)
    fd_x = int(width * 0.60)
    cy = height // 2

    # 2. Translucent defensive Cover-1 Robber / Deep-Third coverage shells
    zone_layer = canvas.copy()
    cv2.ellipse(
        zone_layer,
        (los_x + int(220 * scale), cy - int(185 * scale)),
        (int(135 * scale), int(75 * scale)),
        -10,
        0,
        360,
        (68, 52, 185),
        -1,
        cv2.LINE_AA,
    )
    cv2.ellipse(
        zone_layer,
        (los_x + int(275 * scale), cy + int(20 * scale)),
        (int(150 * scale), int(95 * scale)),
        0,
        0,
        360,
        (195, 165, 35),
        -1,
        cv2.LINE_AA,
    )
    cv2.addWeighted(zone_layer, 0.24, canvas, 0.76, 0, canvas)

    # 3. LOS & First-Down tactical lasers
    cv2.line(canvas, (los_x, int(height * 0.08)), (los_x, int(height * 0.94)), (240, 145, 35), 3, cv2.LINE_AA)
    cv2.line(canvas, (fd_x, int(height * 0.08)), (fd_x, int(height * 0.94)), (30, 220, 250), 3, cv2.LINE_AA)

    # 4. Offensive Pass Route Vectors (gold/emerald) & Defensive Blitz Vector (crimson)
    routes = [
        [(los_x - 42, cy - int(225 * scale)), (los_x + int(150 * scale), cy - int(225 * scale)), (los_x + int(285 * scale), cy - int(170 * scale))],
        [(los_x - 58, cy - int(155 * scale)), (los_x + int(115 * scale), cy - int(150 * scale)), (los_x + int(230 * scale), cy - int(45 * scale))],
        [(los_x - 36, cy + int(158 * scale)), (los_x + int(130 * scale), cy + int(145 * scale)), (los_x + int(250 * scale), cy + int(55 * scale))],
        [(los_x - 148, cy + int(48 * scale)), (los_x - int(60 * scale), cy + int(125 * scale)), (los_x + int(85 * scale), cy + int(185 * scale))],
    ]
    for pts in routes:
        for i in range(len(pts) - 1):
            if i == len(pts) - 2:
                cv2.arrowedLine(canvas, pts[i], pts[i + 1], (36, 224, 252), 3, cv2.LINE_AA, tipLength=0.18)
            else:
                cv2.line(canvas, pts[i], pts[i + 1], (36, 224, 252), 3, cv2.LINE_AA)

    # Crimson linebacker pressure vector
    cv2.arrowedLine(
        canvas,
        (los_x + int(86 * scale), cy - int(148 * scale)),
        (los_x - int(72 * scale), cy - int(25 * scale)),
        (48, 48, 245),
        3,
        cv2.LINE_AA,
        tipLength=0.22,
    )

    # 5. Exact 22-Player Tactical Nodes (11 Offense 'O' circles + 11 Defense 'X' markers)
    offense_nodes = [
        ("LT", los_x - 32, cy - int(110 * scale)),
        ("LG", los_x - 32, cy - int(55 * scale)),
        ("C",  los_x - 32, cy),
        ("RG", los_x - 32, cy + int(55 * scale)),
        ("RT", los_x - 32, cy + int(110 * scale)),
        ("12", los_x - 105, cy),
        ("28", los_x - 148, cy + int(48 * scale)),
        ("87", los_x - 36, cy + int(158 * scale)),
        ("15", los_x - 42, cy - int(225 * scale)),
        ("11", los_x - 58, cy - int(155 * scale)),
        ("19", los_x - 42, cy + int(235 * scale)),
    ]
    defense_nodes = [
        ("DE", los_x + 34, cy - int(92 * scale)),
        ("DT", los_x + 34, cy - int(30 * scale)),
        ("DT", los_x + 34, cy + int(30 * scale)),
        ("DE", los_x + 34, cy + int(92 * scale)),
        ("45", los_x + int(108 * scale), cy - int(38 * scale)),
        ("59", los_x + int(108 * scale), cy + int(42 * scale)),
        ("34", los_x + int(86 * scale), cy - int(148 * scale)),
        ("23", los_x + int(78 * scale), cy - int(225 * scale)),
        ("29", los_x + int(78 * scale), cy + int(235 * scale)),
        ("22", los_x + int(195 * scale), cy - int(105 * scale)),
        ("37", los_x + int(250 * scale), cy + int(60 * scale)),
    ]

    r_node = max(12, int(17 * scale))
    for lbl, px, py in offense_nodes:
        cv2.circle(canvas, (px, py), r_node, (85, 42, 10), -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), r_node, (180, 245, 95), 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            lbl,
            (px - int(9 * scale), py + int(5 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42 * scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    x_arm = max(8, int(11 * scale))
    for _lbl, px, py in defense_nodes:
        cv2.line(canvas, (px - x_arm, py - x_arm), (px + x_arm, py + x_arm), (80, 95, 250), 3, cv2.LINE_AA)
        cv2.line(canvas, (px - x_arm, py + x_arm), (px + x_arm, py - x_arm), (80, 95, 250), 3, cv2.LINE_AA)

    # 6. Top safe-band All-22 Tactical Header (strictly inside y=30..75 equivalent)
    top_y0, top_y1 = int(height * (30.0 / 1080.0)), int(height * (74.0 / 1080.0))
    cv2.rectangle(canvas, (int(width * 0.04), top_y0), (int(width * 0.54), top_y1), (12, 18, 14), -1)
    cv2.rectangle(canvas, (int(width * 0.04), top_y0), (int(width * 0.54), top_y1), (129, 185, 16), 2)
    cv2.putText(
        canvas,
        "ALL-22 TACTICAL CHALKBOARD // 22-PLAYER ROUTE & SHELL TELEMETRY",
        (int(width * 0.055), top_y1 - max(10, int(13 * scale))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58 * scale,
        (190, 252, 160),
        2,
        cv2.LINE_AA,
    )

    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return output_path


# =============================================================================
# FFMPEG PRE-PROCESSING & LOCAL OPENCV LASER-SCANLINE MORPH FALLBACK
# =============================================================================

def prep_cold_open_source_video(
    source_video: Union[str, Path],
    output_dir: Path = DEFAULT_TRANSITIONS_DIR,
    start_sec: float = 0.0,
    duration_sec: int = 10,
    target_resolution: str = "1280x720",
    strip_audio: bool = False,
) -> Path:
    """Normalize, trim (`<=15s`), scale, and optionally strip audio per `gemini-omni-flash-api/SKILL.md`."""
    src = Path(source_video).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Source video not found: {src}")
    if duration_sec > 15:
        raise ValueError("Gemini Omni Flash source editing clips must be <= 15s.")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found in PATH for video pre-processing.")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"prepped_{src.stem}_{duration_sec}s.mp4"

    w_str, h_str = target_resolution.lower().split("x")
    w_even = (int(w_str) // 2) * 2
    h_even = (int(h_str) // 2) * 2

    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", str(src),
        "-t", str(duration_sec),
        "-vf", f"scale={w_even}:{h_even}",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
    ]
    if strip_audio:
        cmd.append("-an")
    else:
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-ac", "2"])
    cmd.append(str(out_path))

    proc = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg pre-processing failed: {sanitize_sdk_error(proc.stderr)}")
    return out_path


def render_local_opencv_transition(
    first_frame_path: Path,
    last_frame_path: Path,
    output_video_path: Path,
    duration_sec: int = 6,
    fps: int = 30,
    target_size: Tuple[int, int] = (1920, 1080),
) -> Tuple[Path, int]:
    """Synthesize a smooth tactical laser-grid scanline + morph transition MP4 locally on D: drive."""
    img_first = cv2.imread(str(first_frame_path), cv2.IMREAD_COLOR)
    img_last = cv2.imread(str(last_frame_path), cv2.IMREAD_COLOR)
    if img_first is None:
        raise ValueError(f"Failed to read first_frame image: {first_frame_path}")
    if img_last is None:
        raise ValueError(f"Failed to read last_frame image: {last_frame_path}")

    width, height = target_size
    width = (width // 2) * 2
    height = (height // 2) * 2

    f1 = cv2.resize(img_first, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32)
    f2 = cv2.resize(img_last, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32)

    output_video_path = Path(output_video_path).resolve()
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    raw_mp4_path = output_video_path.parent / f"_raw_{output_video_path.stem}.mp4"

    total_frames = max(MIN_DURATION_SECONDS * fps, int(duration_sec * fps))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_mp4_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV VideoWriter failed to open output stream at {raw_mp4_path}")

    y_indices = np.arange(height, dtype=np.float32)[:, None, None]
    band_half = max(18.0, height * 0.045)

    try:
        for idx in range(total_frames):
            u = idx / max(1, total_frames - 1)
            # Hold turf briefly (0..0.12), sweep tactical laser & smoothstep morph (0.12..0.88), hold chalkboard (0.88..1.0)
            t_norm = min(1.0, max(0.0, (u - 0.10) / 0.80))
            alpha_global = t_norm * t_norm * (3.0 - 2.0 * t_norm)

            # Spatial laser scanline wave sweeping top -> bottom
            scan_y = -band_half + (height + 2.0 * band_half) * alpha_global
            spatial_mask = np.clip((scan_y - y_indices + band_half) / (2.0 * band_half), 0.0, 1.0)
            blend_w = 0.65 * spatial_mask + 0.35 * alpha_global

            blended = f1 * (1.0 - blend_w) + f2 * blend_w

            # Add glowing emerald/gold laser scanline beam during active transition
            if 0.02 < t_norm < 0.98:
                dist = np.abs(y_indices[:, 0, 0] - scan_y)
                glow = np.exp(-0.5 * (dist / max(4.0, height * 0.012)) ** 2)[:, None]
                beam_bgr = np.array([120.0, 245.0, 195.0], dtype=np.float32)[None, :]
                blended += (glow * beam_bgr * 0.85)[:, None, :]

            frame_u8 = np.clip(blended, 0.0, 255.0).astype(np.uint8)

            # Subtle cinematic push-in zoom (1.00 -> 1.03 -> 1.00)
            zoom = 1.0 + 0.025 * math.sin(math.pi * u)
            if zoom > 1.001:
                m_mat = cv2.getRotationMatrix2D((width * 0.5, height * 0.5), 0.0, zoom)
                frame_u8 = cv2.warpAffine(frame_u8, m_mat, (width, height), flags=cv2.INTER_LINEAR)

            writer.write(frame_u8)
    finally:
        writer.release()

    # Re-mux to universal H.264 yuv420p if ffmpeg is available; otherwise keep mp4v directly
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        proc = subprocess.run(
            [
                ffmpeg_bin, "-y",
                "-i", str(raw_mp4_path),
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "21",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(output_video_path),
            ],
            capture_output=True,
            text=True,
            env=os.environ.copy(),
        )
        if proc.returncode == 0 and output_video_path.exists() and output_video_path.stat().st_size > 0:
            raw_mp4_path.unlink(missing_ok=True)
            return output_video_path, total_frames

    if raw_mp4_path != output_video_path:
        shutil.move(str(raw_mp4_path), str(output_video_path))
    return output_video_path, total_frames


# =============================================================================
# GEMINI OMNI FLASH INTERACTIONS API ENGINE
# =============================================================================

class OmniColdOpenTransitionEngine:
    """Synthesizes Cold-Open Turf -> All-22 Chalkboard transitions via `google-genai` Interactions API."""

    def __init__(
        self,
        config: Optional[OmniTransitionConfig] = None,
        output_dir: Union[str, Path] = DEFAULT_TRANSITIONS_DIR,
        key_manager: Optional[Any] = None,
        env_path: Optional[Union[str, Path]] = None,
    ):
        self.config = config or OmniTransitionConfig()
        self.config.validate()
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.key_manager = key_manager
        if self.key_manager is None and GoogleKeyPoolManager is not None:
            try:
                self.key_manager = GoogleKeyPoolManager(env_path=env_path)
            except Exception as exc:
                logger.warning(f"GoogleKeyPoolManager initialization deferred: {exc}")

    @staticmethod
    def format_natural_language_prompt(prompt: str, same_keyframes: bool = False) -> str:
        """Bind uploaded first & last frames using natural language per `gemini-omni-flash-api/SKILL.md`.

        Explicitly avoids deprecated `<FIRST_FRAME>` / `<LAST_FRAME>` tags.
        """
        clean = (prompt or DEFAULT_COLD_OPEN_PROMPT).strip()
        lower = clean.lower()
        if "starting frame" not in lower and "first frame" not in lower:
            sep = "" if clean.endswith((".", "!", "?")) else "."
            if same_keyframes:
                clean = f"{clean}{sep} Use this image as both the starting frame and the final frame."
            else:
                clean = f"{clean}{sep} Use the first image as the starting frame and the second image as the final frame."
        return clean

    def build_interaction_request(
        self,
        first_frame_uri: str,
        last_frame_uri: str,
        first_mime: str = "image/png",
        last_mime: str = "image/png",
        model_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Construct the exact `client.interactions.create(**kwargs)` payload per `SKILL.md`."""
        if not first_frame_uri or not last_frame_uri:
            raise ValueError("Both first_frame_uri and last_frame_uri are required for keyframe transition.")

        duration_str = self.config.validate()
        prompt_text = self.format_natural_language_prompt(
            self.config.prompt,
            same_keyframes=(first_frame_uri == last_frame_uri),
        )

        input_parts = [
            {"type": "image", "uri": first_frame_uri, "mime_type": first_mime},
            {"type": "image", "uri": last_frame_uri, "mime_type": last_mime},
            {"type": "text", "text": prompt_text},
        ]

        response_format = {
            "type": "video",
            "delivery": "uri",
            "aspect_ratio": self.config.aspect_ratio,
            "duration": duration_str,
            "resolution": self.config.resolution,
        }

        return {
            "model": model_override or self.config.model_name,
            "input": input_parts,
            "response_format": response_format,
        }

    def execute_with_model_fallback(
        self,
        create_fn: Callable[[str], Any],
    ) -> Tuple[Any, str, bool]:
        """Invoke `create_fn(model_id)` with `gemini-omni-1.1-flash` -> `gemini-omni-1.2-flash` 404 fallback."""
        primary = self.config.model_name
        fallback = self.config.fallback_model_name
        try:
            return create_fn(primary), primary, False
        except Exception as exc:
            if fallback and fallback != primary and is_model_not_found_error(exc):
                logger.warning(
                    f"Model '{primary}' returned not-found ({sanitize_sdk_error(exc)}). "
                    f"Falling back automatically to '{fallback}' per gemini-omni-flash-api/SKILL.md."
                )
                return create_fn(fallback), fallback, True
            raise

    def _upload_and_wait_active(self, client: Any, local_path: Path, poll_timeout: int = 300) -> Tuple[str, str]:
        """Upload keyframe image via Files API and poll until `FileState.ACTIVE`."""
        mime_type = detect_mime_type(local_path)
        upload_cfg = genai_types.UploadFileConfig(display_name=local_path.name, mime_type=mime_type)
        uploaded = client.files.upload(file=str(local_path), config=upload_cfg)

        file_name = getattr(uploaded, "name", None)
        state = getattr(uploaded, "state", None)
        state_str = state.name if hasattr(state, "name") else str(state or "")

        deadline = time.time() + poll_timeout
        interval = 2.0
        while state_str not in ("ACTIVE", "FileState.ACTIVE") and time.time() < deadline:
            if state_str in ("FAILED", "FileState.FAILED"):
                raise RuntimeError(f"Gemini Files API processing failed for {local_path.name}")
            time.sleep(interval)
            interval = min(interval * 1.3, 12.0)
            uploaded = client.files.get(name=file_name)
            state = getattr(uploaded, "state", None)
            state_str = state.name if hasattr(state, "name") else str(state or "")

        norm_uri = normalize_file_uri(getattr(uploaded, "uri", None))
        if not norm_uri:
            raise RuntimeError(f"Files API returned empty URI for {local_path.name}")
        return norm_uri, getattr(uploaded, "mime_type", None) or mime_type

    @staticmethod
    def _extract_output_video_ref(interaction: Any) -> Any:
        """Extract video URI/file object from `interaction.output_video` (2.30+) or `interaction.outputs`."""
        out_vid = getattr(interaction, "output_video", None)
        if out_vid and getattr(out_vid, "uri", None):
            return out_vid
        for item in getattr(interaction, "outputs", None) or []:
            if getattr(item, "type", None) == "video" and getattr(item, "uri", None):
                return item
        return None

    def prepare_keyframes(
        self,
        first_frame: Optional[Union[str, Path]] = None,
        last_frame: Optional[Union[str, Path]] = None,
        source_video: Optional[Union[str, Path]] = None,
    ) -> Tuple[Path, Path]:
        """Prepare or synthesize 16:9 NFL Turf (`first_frame`) and All-22 Chalkboard (`last_frame`) PNGs."""
        width, height = self.config.target_dimensions()

        if first_frame is not None:
            f1_path = Path(first_frame).resolve()
            if not f1_path.exists():
                raise FileNotFoundError(f"Starting frame not found: {f1_path}")
        elif source_video is not None:
            src_v = Path(source_video).resolve()
            cap = cv2.VideoCapture(str(src_v))
            ok, frame = cap.read()
            cap.release()
            if not ok or frame is None:
                raise ValueError(f"Could not decode opening turf frame from {src_v}")
            f1_path = self.output_dir / "cold_open_first_frame_turf.png"
            cv2.imwrite(str(f1_path), frame)
        else:
            f1_path = render_nfl_turf_broadcast_frame(
                self.output_dir / "cold_open_first_frame_turf.png",
                width=width,
                height=height,
            )

        if last_frame is not None:
            f2_path = Path(last_frame).resolve()
            if not f2_path.exists():
                raise FileNotFoundError(f"Final frame not found: {f2_path}")
        else:
            f2_path = render_all22_chalkboard_frame(
                self.output_dir / "cold_open_last_frame_chalkboard.png",
                width=width,
                height=height,
            )

        return f1_path, f2_path

    def synthesize_cold_open_transition(
        self,
        first_frame: Optional[Union[str, Path]] = None,
        last_frame: Optional[Union[str, Path]] = None,
        source_video: Optional[Union[str, Path]] = None,
        output_path: Optional[Union[str, Path]] = None,
        dry_run: bool = False,
        allow_local_fallback: bool = True,
    ) -> OmniTransitionResult:
        """Generate the Cold-Open Turf -> All-22 Chalkboard transition via Gemini Omni Flash or local fallback."""
        f1_path, f2_path = self.prepare_keyframes(
            first_frame=first_frame,
            last_frame=last_frame,
            source_video=source_video,
        )
        dest_mp4 = (
            Path(output_path).resolve()
            if output_path is not None
            else (self.output_dir / "cold_open_omni_transition.mp4")
        )
        dest_mp4.parent.mkdir(parents=True, exist_ok=True)

        preview_payload = self.build_interaction_request(
            first_frame_uri="https://generativelanguage.googleapis.com/files/previewfirstframe",
            last_frame_uri="https://generativelanguage.googleapis.com/files/previewlastframe",
        )

        # Offline / Dry-Run path: skip live network calls, synthesize local laser-scanline morph MP4
        if dry_run or not HAS_GOOGLE_GENAI:
            out_file, n_frames = render_local_opencv_transition(
                first_frame_path=f1_path,
                last_frame_path=f2_path,
                output_video_path=dest_mp4,
                duration_sec=self.config.duration_sec,
                fps=self.config.fps,
                target_size=self.config.target_dimensions(),
            )
            return OmniTransitionResult(
                status="success",
                backend="opencv_laser_morph_fallback",
                requested_model=self.config.model_name,
                resolved_model=self.config.model_name,
                fallback_triggered=False,
                first_frame_path=str(f1_path),
                last_frame_path=str(f2_path),
                output_video_path=str(out_file),
                duration_sec=self.config.duration_sec,
                resolution=self.config.resolution,
                aspect_ratio=self.config.aspect_ratio,
                frame_count=n_frames,
                file_size_bytes=out_file.stat().st_size,
                interaction_id=None,
                request_preview=preview_payload,
            )

        # Live google-genai SDK path with GoogleKeyPoolManager rotation + 1.1 -> 1.2 model fallback
        def _invoke_with_key(api_key: str) -> Tuple[str, str, bool]:
            client = genai.Client(
                api_key=api_key,
                http_options=genai_types.HttpOptions(timeout=self.config.timeout_sec * 1000),
            )
            f1_uri, f1_mime = self._upload_and_wait_active(client, f1_path)
            f2_uri, f2_mime = self._upload_and_wait_active(client, f2_path)

            def _call_model(target_model: str) -> Any:
                req_kwargs = self.build_interaction_request(
                    first_frame_uri=f1_uri,
                    last_frame_uri=f2_uri,
                    first_mime=f1_mime,
                    last_mime=f2_mime,
                    model_override=target_model,
                )
                return client.interactions.create(**req_kwargs)

            interaction, used_model, did_fallback = self.execute_with_model_fallback(_call_model)
            vid_ref = self._extract_output_video_ref(interaction)
            if vid_ref is None:
                raise RuntimeError("Interactions API response contained no video output URI.")

            download_target = getattr(vid_ref, "uri", vid_ref)
            video_bytes = client.files.download(file=download_target)
            dest_mp4.write_bytes(video_bytes)
            return getattr(interaction, "id", None), used_model, did_fallback

        try:
            if self.key_manager is not None and getattr(self.key_manager, "total_keys", 0) > 0:
                inter_id, resolved_m, fb_used = self.key_manager.execute_with_failover(_invoke_with_key)
            else:
                env_key = os.environ.get("GEMINI_API_KEY", "").strip()
                if not env_key:
                    raise AllKeysExhaustedError("No GEMINI_API_KEY or .env key pool configured.")
                inter_id, resolved_m, fb_used = _invoke_with_key(env_key)

            cap = cv2.VideoCapture(str(dest_mp4))
            f_cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or (self.config.duration_sec * self.config.fps)
            cap.release()
            return OmniTransitionResult(
                status="success",
                backend="google_genai_interactions",
                requested_model=self.config.model_name,
                resolved_model=resolved_m,
                fallback_triggered=fb_used,
                first_frame_path=str(f1_path),
                last_frame_path=str(f2_path),
                output_video_path=str(dest_mp4),
                duration_sec=self.config.duration_sec,
                resolution=self.config.resolution,
                aspect_ratio=self.config.aspect_ratio,
                frame_count=f_cnt,
                file_size_bytes=dest_mp4.stat().st_size,
                interaction_id=inter_id,
                request_preview=preview_payload,
            )
        except Exception as api_exc:
            logger.warning(f"Gemini Omni Flash live call unavailable ({sanitize_sdk_error(api_exc)}).")
            if not allow_local_fallback:
                raise
            out_file, n_frames = render_local_opencv_transition(
                first_frame_path=f1_path,
                last_frame_path=f2_path,
                output_video_path=dest_mp4,
                duration_sec=self.config.duration_sec,
                fps=self.config.fps,
                target_size=self.config.target_dimensions(),
            )
            return OmniTransitionResult(
                status="success_fallback",
                backend="opencv_laser_morph_fallback",
                requested_model=self.config.model_name,
                resolved_model=self.config.fallback_model_name,
                fallback_triggered=True,
                first_frame_path=str(f1_path),
                last_frame_path=str(f2_path),
                output_video_path=str(out_file),
                duration_sec=self.config.duration_sec,
                resolution=self.config.resolution,
                aspect_ratio=self.config.aspect_ratio,
                frame_count=n_frames,
                file_size_bytes=out_file.stat().st_size,
                interaction_id=None,
                request_preview=preview_payload,
            )


# =============================================================================
# SELF-VERIFICATION & CLI ENTRYPOINT (`python -m src.omni_transitions --dry-run`)
# =============================================================================

def verify_dry_run_suite(
    output_dir: Path = DEFAULT_TRANSITIONS_DIR,
    model_name: str = DEFAULT_PRIMARY_MODEL,
    fallback_model_name: str = DEFAULT_FALLBACK_MODEL,
    duration_sec: int = 4,
    resolution: str = "720p",
) -> Dict[str, Any]:
    """Verify keyframe synthesis, Interactions API payload, 1.1->1.2 fallback logic, and MP4 output."""
    cfg = OmniTransitionConfig(
        model_name=model_name,
        fallback_model_name=fallback_model_name,
        duration_sec=duration_sec,
        resolution=resolution,
        aspect_ratio="16:9",
    )
    engine = OmniColdOpenTransitionEngine(config=cfg, output_dir=output_dir)

    # 1. Deterministically verify `gemini-omni-1.1-flash` -> `gemini-omni-1.2-flash` model-not-found fallback
    attempted_models: List[str] = []

    def _simulated_404_on_1_1(m_id: str) -> Dict[str, str]:
        attempted_models.append(m_id)
        if m_id == "gemini-omni-1.1-flash":
            raise RuntimeError("404 (NOT_FOUND): models/gemini-omni-1.1-flash is not found for API version")
        return {"id": "sim_interaction_omni_1_2", "model": m_id}

    sim_resp, resolved_model, did_fallback = engine.execute_with_model_fallback(_simulated_404_on_1_1)

    # 2. Synthesize keyframes + local OpenCV laser-grid transition clip in D:\NFL AI\cache\omni_transitions\
    result = engine.synthesize_cold_open_transition(dry_run=True)

    # 3. Verify output MP4 readability via OpenCV
    mp4_path = Path(result.output_video_path)
    cap = cv2.VideoCapture(str(mp4_path))
    opened = cap.isOpened()
    w_actual = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_actual = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames_actual = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if not opened or mp4_path.stat().st_size == 0 or frames_actual <= 0:
        raise RuntimeError(f"Dry-run transition video verification failed for {mp4_path}")

    manifest = {
        "status": "PASS",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "google_genai_sdk_installed": HAS_GOOGLE_GENAI,
        "key_pool_keys_available": getattr(engine.key_manager, "total_keys", 0) if engine.key_manager else 0,
        "d_drive_containment": {
            "TEMP": os.environ.get("TEMP"),
            "HF_HOME": os.environ.get("HF_HOME"),
            "TORCH_HOME": os.environ.get("TORCH_HOME"),
        },
        "model_fallback_self_test": {
            "attempted_models": attempted_models,
            "resolved_model": resolved_model,
            "fallback_triggered": did_fallback,
            "simulated_response": sim_resp,
        },
        "transition_result": result.to_dict(),
        "video_stream_probe": {
            "opened": opened,
            "width": w_actual,
            "height": h_actual,
            "frame_count": frames_actual,
            "size_bytes": mp4_path.stat().st_size,
        },
    }

    manifest_path = Path(output_dir).resolve() / "omni_transition_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="NFL AI Cold-Open First-and-Last-Frame Transition Engine (Gemini Omni Flash + OpenCV Fallback)"
    )
    parser.add_argument("--first-frame", type=Path, default=None, help="Optional starting NFL turf frame PNG/JPG.")
    parser.add_argument("--last-frame", type=Path, default=None, help="Optional ending All-22 chalkboard PNG/JPG.")
    parser.add_argument("--source-video", type=Path, default=None, help="Optional broadcast video to extract turf frame.")
    parser.add_argument("--output", type=Path, default=None, help="Explicit output MP4 path.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_TRANSITIONS_DIR,
        help=f"Cache output directory on D: drive (default: {DEFAULT_TRANSITIONS_DIR})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_PRIMARY_MODEL,
        help=f"Primary Gemini Omni model ID (default: {DEFAULT_PRIMARY_MODEL})",
    )
    parser.add_argument(
        "--fallback-model",
        type=str,
        default=DEFAULT_FALLBACK_MODEL,
        help=f"Fallback Gemini Omni model ID if primary returns 404 (default: {DEFAULT_FALLBACK_MODEL})",
    )
    parser.add_argument("--duration", type=int, default=4, help="Transition clip duration in seconds (3..10).")
    parser.add_argument("--resolution", type=str, default="720p", choices=sorted(VALID_RESOLUTIONS))
    parser.add_argument("--aspect-ratio", type=str, default="16:9", choices=sorted(VALID_ASPECT_RATIOS))
    parser.add_argument("--strip-audio", action="store_true", help="Strip source audio for full sound regeneration.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare frames, validate Interactions API config + 1.1->1.2 fallback, and synthesize local transition MP4.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.dry_run:
            report = verify_dry_run_suite(
                output_dir=args.output_dir,
                model_name=args.model,
                fallback_model_name=args.fallback_model,
                duration_sec=args.duration,
                resolution=args.resolution,
            )
            print(json.dumps(report, indent=2))
            return 0

        cfg = OmniTransitionConfig(
            model_name=args.model,
            fallback_model_name=args.fallback_model,
            duration_sec=args.duration,
            resolution=args.resolution,
            aspect_ratio=args.aspect_ratio,
            strip_audio=args.strip_audio,
        )
        engine = OmniColdOpenTransitionEngine(config=cfg, output_dir=args.output_dir)
        res = engine.synthesize_cold_open_transition(
            first_frame=args.first_frame,
            last_frame=args.last_frame,
            source_video=args.source_video,
            output_path=args.output,
            dry_run=False,
        )
        print(json.dumps(res.to_dict(), indent=2))
        return 0
    except Exception as exc:
        logger.error(f"omni_transitions failed: {sanitize_sdk_error(exc)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
