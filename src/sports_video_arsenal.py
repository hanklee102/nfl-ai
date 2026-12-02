"""Unified Open-Source Sports Video Editing, Homography, Annotation & Audio Metering Arsenal.

Integrates top-starred open-source sports computer vision and broadcast video libraries
installed onto ``D:\\NFL AI\\vendor_pkgs`` and ``D:\\NFL AI\\tools\\vendor``:
  - ``Breakthrough/PySceneDetect`` (``scenedetect``): Frame-accurate shot & replay-wipe detection.
  - ``roboflow/sports`` (``sports``): ``ViewTransformer`` 4-point field homography & Voronoi radar.
  - ``roboflow/supervision`` (``supervision``): ``EllipseAnnotator``, ``TriangleAnnotator``, ``TraceAnnotator``.
  - ``WyattBlue/auto-editor`` & ``kkroening/ffmpeg-python``: Action pacing, dead-huddle stripping & DAG filtergraphs.
  - ``csteinmetz1/pyloudnorm`` (``pyloudnorm``): Precision ITU-R BS.1770-4 LUFS & vocal uniformity metering.

Guarantees 0 bytes written to ``C:\\`` by redirecting all runtime caches and ``sys.path``
exclusively to ``D:\\NFL AI\\`` at import time.

CLI Self-Test:
    python -m src.sports_video_arsenal --self-test
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import gc
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# =============================================================================
# 1. STRICT D:\ CONTAINMENT & VENDOR SYS.PATH BOOTSTRAP (AT IMPORT TIME)
# =============================================================================

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_CACHE_DIR = _PROJECT_ROOT / "cache"
_TEMP_DIR = _CACHE_DIR / "temp"
_PIP_CACHE_DIR = _CACHE_DIR / "pip"
_MPL_CACHE_DIR = _CACHE_DIR / "matplotlib"
_FONTCONFIG_CACHE_DIR = _CACHE_DIR / "fontconfig"
_PYCACHE_DIR = _CACHE_DIR / "pycache"

VENDOR_PKGS_DIR = _PROJECT_ROOT / "vendor_pkgs"
TOOLS_VENDOR_DIR = _PROJECT_ROOT / "tools" / "vendor"
ROBOFLOW_SPORTS_DIR = TOOLS_VENDOR_DIR / "roboflow_sports"
ARSENAL_MANIFEST_PATH = TOOLS_VENDOR_DIR / "arsenal_manifest.json"


def _bootstrap_d_drive_and_vendor_paths() -> None:
    """Enforce D:\\ cache redirection and prepend D:\\ vendor directories to sys.path."""
    torch_cache_dir = _CACHE_DIR / "torch"
    hf_cache_dir = _CACHE_DIR / "hf"
    nflverse_cache_dir = _CACHE_DIR / "nflverse"
    for d in (
        _TEMP_DIR,
        _MPL_CACHE_DIR,
        _FONTCONFIG_CACHE_DIR,
        _PYCACHE_DIR,
        torch_cache_dir,
        hf_cache_dir,
        nflverse_cache_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    temp_str = str(_TEMP_DIR)
    os.environ["TORCH_HOME"] = str(torch_cache_dir)
    os.environ["HF_HOME"] = str(hf_cache_dir)
    os.environ.setdefault("NFLREADPY_CACHE_DIR", str(nflverse_cache_dir))
    os.environ.setdefault("SAM2_BUILD_CUDA", "0")
    os.environ.setdefault("TEMP", temp_str)
    os.environ.setdefault("TMP", temp_str)
    os.environ.setdefault("TMPDIR", temp_str)
    if not str(tempfile.gettempdir()).upper().startswith("D:\\"):
        os.environ["TEMP"] = temp_str
        os.environ["TMP"] = temp_str
        os.environ["TMPDIR"] = temp_str
        tempfile.tempdir = temp_str

    os.environ["MPLCONFIGDIR"] = str(_MPL_CACHE_DIR)
    os.environ["FONTCONFIG_PATH"] = str(_FONTCONFIG_CACHE_DIR)
    os.environ["PIP_CACHE_DIR"] = str(_PIP_CACHE_DIR)
    os.environ.setdefault("PYTHONPYCACHEPREFIX", str(_PYCACHE_DIR))

    # Apply centralized project settings redirection as well
    try:
        from config.settings import settings

        settings.apply_environment_redirection()
    except Exception:
        pass

    # Prepend D:\NFL AI\vendor_pkgs ahead of D:\NFL AI\tools\vendor without touching C:\
    for vendor_dir in (TOOLS_VENDOR_DIR, ROBOFLOW_SPORTS_DIR, VENDOR_PKGS_DIR):
        if vendor_dir.exists():
            v_str = str(vendor_dir)
            if v_str in sys.path:
                sys.path.remove(v_str)
            sys.path.insert(0, v_str)


_bootstrap_d_drive_and_vendor_paths()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import ffmpeg  # type: ignore  # noqa: E402
import pyloudnorm as pyln  # type: ignore  # noqa: E402
from scenedetect import AdaptiveDetector, ContentDetector, SceneManager, open_video  # type: ignore  # noqa: E402
from sports.annotators.soccer import draw_pitch_voronoi_diagram  # type: ignore  # noqa: E402
from sports.common.view import ViewTransformer  # type: ignore  # noqa: E402
from sports.configs.soccer import SoccerPitchConfiguration  # type: ignore  # noqa: E402
import supervision as sv  # type: ignore  # noqa: E402

try:
    import auto_editor  # type: ignore  # noqa: E402
except ImportError:
    auto_editor = None  # type: ignore

logger = logging.getLogger("nfl_pipeline.sports_video_arsenal")


# =============================================================================
# AUTHORITATIVE NFL BROADCAST GEOMETRY & FAIR-USE CONSTANTS (AGENTS.md)
# =============================================================================

CANVAS_WIDTH: int = 1920
CANVAS_HEIGHT: int = 1080

# Y-Band Coordinate Segregation (AGENTS.md §3.1)
TITLE_BANNER_Y_MAX: int = 75
TURF_SIDELINE_TOP_Y: int = 90
TURF_SIDELINE_BOT_Y: int = 940
PLAYER_MARKER_MIN_Y: int = 158   # Strictly > 155 (top yardline numerals)
PLAYER_MARKER_MAX_Y: int = 888   # Strictly < 895 (bottom yardline numerals)
SUBTITLE_BAND_TOP_Y: int = 880
SCOREBUG_BAND_TOP_Y: int = 975

ALL22_FIELD_LEFT_X: int = 120
ALL22_FIELD_RIGHT_X: int = 1800

# Standard NFL Gridiron Dimensions (120 yards including both 10-yd endzones x 53.333 yards)
NFL_FIELD_LENGTH_YARDS: float = 120.0
NFL_FIELD_WIDTH_YARDS: float = 53.3333

# Content ID / Fair-Use & Broadcast Audio Standards
FAIR_USE_MAX_CLIP_SEC: float = 5.5
NETWORK_BUG_SAFE_CROP_TOP_RATIO: float = 0.125
EBU_R128_TARGET_LUFS: float = -16.0
EBU_R128_TOLERANCE_LU: float = 1.0
MAX_TRUE_PEAK_DBFS: float = -1.5
MAX_INTER_CUE_LUFS_STD: float = 0.40


_PNLCALIB_HELPERS_CACHE: Optional[Dict[str, Any]] = None


def _load_pnlcalib_rotation_helpers() -> Dict[str, Any]:
    """Load ``mguti97/PnLCalib`` camera pan/tilt/roll & line helpers with isolated sys.modules.

    Prevents top-level ``utils.*`` namespace collisions with ``Practical-RIFE`` or ``UniVTG``
    inside ``tools/vendor/``.
    """
    global _PNLCALIB_HELPERS_CACHE
    if _PNLCALIB_HELPERS_CACHE is not None:
        return _PNLCALIB_HELPERS_CACHE

    pnl_dir = TOOLS_VENDOR_DIR / "PnLCalib"
    fallback: Dict[str, Any] = {"loaded": False, "origin": None}
    if not (pnl_dir / "utils" / "utils_calib.py").exists():
        _PNLCALIB_HELPERS_CACHE = fallback
        return fallback

    saved_utils = {k: v for k, v in sys.modules.items() if k == "utils" or k.startswith("utils.")}
    for k in list(saved_utils.keys()):
        sys.modules.pop(k, None)

    pnl_str = str(pnl_dir)
    inserted = False
    if pnl_str not in sys.path:
        sys.path.insert(0, pnl_str)
        inserted = True
    try:
        import importlib

        mod_calib = importlib.import_module("utils.utils_calib")
        mod_opt = importlib.import_module("utils.utils_optimize")
        _PNLCALIB_HELPERS_CACHE = {
            "loaded": True,
            "origin": str((pnl_dir / "utils" / "utils_calib.py").resolve()),
            "pan_tilt_roll_to_orientation": getattr(mod_calib, "pan_tilt_roll_to_orientation", None),
            "rotation_matrix_to_pan_tilt_roll": getattr(mod_calib, "rotation_matrix_to_pan_tilt_roll", None),
            "point_to_line_distance": getattr(mod_opt, "point_to_line_distance", None),
        }
    except Exception as exc:
        logger.debug("PnLCalib helper import fallback (%s)", exc)
        _PNLCALIB_HELPERS_CACHE = fallback
    finally:
        if inserted and pnl_str in sys.path:
            sys.path.remove(pnl_str)
        for k in [m for m in list(sys.modules.keys()) if m == "utils" or m.startswith("utils.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_utils)

    return _PNLCALIB_HELPERS_CACHE


def bootstrap_sports_arsenal() -> Dict[str, Any]:
    """Return verified runtime metadata and disk origins for all vendored libraries."""
    _bootstrap_d_drive_and_vendor_paths()
    try:
        import nflreadpy as _nflreadpy  # type: ignore
    except Exception:
        _nflreadpy = None  # type: ignore
    try:
        import sam2 as _sam2  # type: ignore
    except Exception:
        _sam2 = None  # type: ignore

    modules = {
        "supervision": sv,
        "scenedetect": sys.modules.get("scenedetect"),
        "sports": sys.modules.get("sports"),
        "ffmpeg": ffmpeg,
        "pyloudnorm": pyln,
        "auto_editor": auto_editor,
        "nflreadpy": _nflreadpy,
        "sam2": _sam2,
    }
    report: Dict[str, Any] = {}
    for name, mod in modules.items():
        if mod is None:
            report[name] = {"loaded": False, "path": None}
            continue
        mod_file = getattr(mod, "__file__", None)
        if mod_file is None and hasattr(mod, "__path__"):
            paths = list(mod.__path__)
            mod_file = paths[0] if paths else None
        report[name] = {
            "loaded": True,
            "version": getattr(mod, "__version__", "vendored"),
            "path": str(Path(mod_file).resolve()) if mod_file else None,
        }
    pnl = _load_pnlcalib_rotation_helpers()
    report["PnLCalib"] = {
        "loaded": bool(pnl.get("loaded")),
        "version": "vendored",
        "path": pnl.get("origin"),
    }
    return report


# =============================================================================
# 2. SHOT BOUNDARY ANALYZER (PySceneDetect + ffmpeg-python Safe Subclipper)
# =============================================================================


@dataclass(frozen=True)
class ShotSegment:
    """Represents a single continuous camera shot bounded by detected cuts."""

    shot_index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    start_frame: int
    end_frame: int
    motion_score: float = 0.0
    turf_ratio: float = 0.0
    bug_crop_safe: bool = True
    excitement_score: float = 0.0


@dataclass(frozen=True)
class SubclipCandidate:
    """Fair-Use bounded (<= 5.5s), zero-mid-cut-flash action subclip candidate."""

    shot_index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    max_duration_cap_sec: float
    motion_score: float
    turf_ratio: float
    excitement_score: float
    fair_use_compliant: bool
    zero_mid_cut_flash: bool


class ShotBoundaryAnalyzer:
    """Detects exact camera cuts & replay wipes and extracts clean <= 5.5s action subclips.

    Wraps ``Breakthrough/PySceneDetect`` (``AdaptiveDetector`` & ``ContentDetector``)
    alongside ``ffmpeg-python`` to ensure:
      1. Zero mid-cut flashes or network replay wipe bleeds inside selected clips.
      2. Continuous live broadcast burst strictly <= ``5.5s`` (Fair-Use Section 107 cap).
      3. ``0.0%`` source broadcast audio bleed (``-an``) + top ``12.5%`` scorebug safe-crop.
    """

    def __init__(
        self,
        detector_mode: str = "adaptive",
        adaptive_threshold: float = 2.8,
        content_threshold: float = 26.0,
        min_scene_len_frames: int = 15,
        downscale_factor: int = 2,
    ) -> None:
        if detector_mode not in ("adaptive", "content"):
            raise ValueError(f"Unsupported detector_mode: {detector_mode!r}")
        self.detector_mode = detector_mode
        self.adaptive_threshold = float(adaptive_threshold)
        self.content_threshold = float(content_threshold)
        self.min_scene_len_frames = max(1, int(min_scene_len_frames))
        self.downscale_factor = max(1, int(downscale_factor))

    def detect_shots(
        self,
        video_path: Union[str, Path],
        max_analyze_sec: Optional[float] = None,
        score_visuals: bool = True,
    ) -> List[ShotSegment]:
        """Run PySceneDetect on ``video_path`` and return frame-accurate ``ShotSegment``s."""
        vid_path = Path(video_path).resolve()
        if not vid_path.exists():
            raise FileNotFoundError(f"Video file not found: {vid_path}")

        video = open_video(str(vid_path))
        fps = float(video.frame_rate or 30.0)
        if video.duration:
            total_frames = int(
                video.duration.frame_num
                if hasattr(video.duration, "frame_num")
                else video.duration.get_frames()
            )
        else:
            total_frames = 0

        scene_manager = SceneManager()
        if self.downscale_factor > 1:
            scene_manager.auto_downscale = False
            scene_manager.downscale = self.downscale_factor
        if self.detector_mode == "adaptive":
            detector = AdaptiveDetector(
                adaptive_threshold=self.adaptive_threshold,
                min_scene_len=self.min_scene_len_frames,
            )
        else:
            detector = ContentDetector(
                threshold=self.content_threshold,
                min_scene_len=self.min_scene_len_frames,
            )
        scene_manager.add_detector(detector)

        if max_analyze_sec is not None and max_analyze_sec > 0:
            end_frame_limit = max(1, int(round(max_analyze_sec * fps)))
            scene_manager.detect_scenes(video=video, duration=end_frame_limit, show_progress=False)
            effective_end_frame = min(total_frames, end_frame_limit) if total_frames > 0 else end_frame_limit
        else:
            scene_manager.detect_scenes(video=video, show_progress=False)
            effective_end_frame = total_frames

        raw_scenes = scene_manager.get_scene_list(start_in_scene=True)
        segments: List[ShotSegment] = []

        if not raw_scenes and effective_end_frame > 0:
            end_s = effective_end_frame / fps
            motion, turf, bug_ok = (
                self._score_segment_visuals(vid_path, 0.0, end_s, fps)
                if score_visuals
                else (0.0, 0.0, True)
            )
            excitement = float(0.65 * motion + 0.35 * turf)
            segments.append(
                ShotSegment(
                    shot_index=0,
                    start_sec=0.0,
                    end_sec=round(end_s, 4),
                    duration_sec=round(end_s, 4),
                    start_frame=0,
                    end_frame=effective_end_frame,
                    motion_score=round(motion, 4),
                    turf_ratio=round(turf, 4),
                    bug_crop_safe=bug_ok,
                    excitement_score=round(excitement, 4),
                )
            )
            return segments

        for idx, (start_tc, end_tc) in enumerate(raw_scenes):
            s_sec = float(start_tc.seconds if hasattr(start_tc, "seconds") else start_tc.get_seconds())
            e_sec = float(end_tc.seconds if hasattr(end_tc, "seconds") else end_tc.get_seconds())
            if e_sec <= s_sec:
                continue
            dur = e_sec - s_sec
            if score_visuals:
                motion, turf, bug_ok = self._score_segment_visuals(vid_path, s_sec, e_sec, fps)
            else:
                motion, turf, bug_ok = (0.0, 0.0, True)
            excitement = float(0.65 * motion + 0.35 * turf)
            s_frm = int(start_tc.frame_num if hasattr(start_tc, "frame_num") else start_tc.get_frames())
            e_frm = int(end_tc.frame_num if hasattr(end_tc, "frame_num") else end_tc.get_frames())
            segments.append(
                ShotSegment(
                    shot_index=idx,
                    start_sec=round(s_sec, 4),
                    end_sec=round(e_sec, 4),
                    duration_sec=round(dur, 4),
                    start_frame=s_frm,
                    end_frame=e_frm,
                    motion_score=round(motion, 4),
                    turf_ratio=round(turf, 4),
                    bug_crop_safe=bug_ok,
                    excitement_score=round(excitement, 4),
                )
            )

        return segments

    def select_clean_action_subclips(
        self,
        video_path: Union[str, Path],
        max_duration_sec: float = FAIR_USE_MAX_CLIP_SEC,
        min_duration_sec: float = 1.5,
        safety_margin_sec: float = 0.12,
        top_k: int = 10,
        max_analyze_sec: Optional[float] = None,
    ) -> List[SubclipCandidate]:
        """Select ranked, single-camera action subclips bounded at ``<= 5.5s`` with zero cut bleed."""
        max_cap = min(float(max_duration_sec), FAIR_USE_MAX_CLIP_SEC)
        shots = self.detect_shots(
            video_path=video_path,
            max_analyze_sec=max_analyze_sec,
            score_visuals=True,
        )

        candidates: List[SubclipCandidate] = []
        for shot in shots:
            safe_start = shot.start_sec + safety_margin_sec
            safe_end = shot.end_sec - safety_margin_sec
            usable_dur = safe_end - safe_start
            if usable_dur < min_duration_sec:
                continue

            # Center-bias or peak-bias window strictly <= max_cap (<= 5.5s)
            if usable_dur > max_cap:
                # Favor action culmination (last 70% of play before whistle/cut)
                offset = max(0.0, (usable_dur - max_cap) * 0.55)
                clip_start = safe_start + offset
                clip_end = clip_start + max_cap
            else:
                clip_start = safe_start
                clip_end = safe_end

            clip_dur = round(clip_end - clip_start, 4)
            candidates.append(
                SubclipCandidate(
                    shot_index=shot.shot_index,
                    start_sec=round(clip_start, 4),
                    end_sec=round(clip_end, 4),
                    duration_sec=clip_dur,
                    max_duration_cap_sec=max_cap,
                    motion_score=shot.motion_score,
                    turf_ratio=shot.turf_ratio,
                    excitement_score=shot.excitement_score,
                    fair_use_compliant=(clip_dur <= FAIR_USE_MAX_CLIP_SEC + 1e-6),
                    zero_mid_cut_flash=(
                        clip_start >= shot.start_sec + safety_margin_sec - 1e-6
                        and clip_end <= shot.end_sec - safety_margin_sec + 1e-6
                    ),
                )
            )

        candidates.sort(key=lambda c: c.excitement_score, reverse=True)
        return candidates[: max(1, int(top_k))]

    @staticmethod
    def build_silent_safe_crop_ffmpeg_args(
        video_path: Union[str, Path],
        output_path: Union[str, Path],
        start_sec: float,
        duration_sec: float,
        crop_top_ratio: float = NETWORK_BUG_SAFE_CROP_TOP_RATIO,
        output_wh: Tuple[int, int] = (CANVAS_WIDTH, CANVAS_HEIGHT),
    ) -> List[str]:
        """Synthesize a video-only (``-an``), top-12.5%-cropped FFmpeg command via ``ffmpeg-python``."""
        capped_dur = min(float(duration_sec), FAIR_USE_MAX_CLIP_SEC)
        crop_r = max(0.125, min(0.30, float(crop_top_ratio)))
        out_w, out_h = int(output_wh[0]), int(output_wh[1])

        in_stream = ffmpeg.input(
            str(Path(video_path).resolve()),
            ss=round(max(0.0, float(start_sec)), 3),
            t=round(max(0.1, capped_dur), 3),
        )
        vid = (
            in_stream.video.filter(
                "crop",
                "iw",
                f"ih*(1-{crop_r:.4f})",
                "0",
                f"ih*{crop_r:.4f}",
            )
            .filter("scale", out_w, out_h, flags="lanczos")
            .filter("fps", fps=30)
        )
        out_stream = ffmpeg.output(
            vid,
            str(Path(output_path).resolve()),
            an=None,
            vcodec="libx264",
            preset="fast",
            crf=20,
            pix_fmt="yuv420p",
        ).overwrite_output()
        return list(ffmpeg.compile(out_stream))

    @staticmethod
    def _score_segment_visuals(
        video_path: Path,
        start_sec: float,
        end_sec: float,
        fps: float,
        sample_count: int = 5,
    ) -> Tuple[float, float, bool]:
        """Sample a handful of frames in [start_sec, end_sec] for motion & green-turf visibility."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return (0.0, 0.0, True)
        try:
            dur = max(0.05, end_sec - start_sec)
            timestamps = np.linspace(
                start_sec + 0.08 * dur,
                end_sec - 0.08 * dur,
                num=max(2, sample_count),
            )
            prev_gray: Optional[np.ndarray] = None
            motion_vals: List[float] = []
            turf_vals: List[float] = []
            valid_h = 0

            for ts in timestamps:
                cap.set(cv2.CAP_PROP_POS_MSEC, float(ts * 1000.0))
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    continue
                h, w = frame.shape[:2]
                valid_h = h
                # Crop top 12.5% (network scorebug zone) & bottom 12%
                y0 = int(round(h * NETWORK_BUG_SAFE_CROP_TOP_RATIO))
                y1 = int(round(h * 0.88))
                roi = frame[y0:y1, :]
                if roi.size == 0:
                    continue
                small = cv2.resize(roi, (320, 180), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    diff = float(np.mean(cv2.absdiff(gray, prev_gray))) / 45.0
                    motion_vals.append(min(1.0, diff))
                prev_gray = gray

                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                # Stadium turf hue range (emerald / natural / dome turf)
                turf_mask = cv2.inRange(hsv, (28, 30, 30), (92, 255, 255))
                turf_vals.append(float(np.count_nonzero(turf_mask)) / float(turf_mask.size))

            motion_score = float(np.mean(motion_vals)) if motion_vals else 0.15
            turf_ratio = float(np.mean(turf_vals)) if turf_vals else 0.25
            bug_crop_safe = valid_h >= 360
            return (motion_score, turf_ratio, bug_crop_safe)
        finally:
            cap.release()


# =============================================================================
# 3. FIELD HOMOGRAPHY TRANSFORMER (roboflow/sports ViewTransformer + Voronoi)
# =============================================================================


class FieldHomographyTransformer:
    """Projects broadcast NFL camera pixels <-> 120-yd Gridiron & ``1920x1080`` All-22 Radar.

    Wraps ``roboflow/sports`` ``ViewTransformer`` (``cv2.findHomography``) and Voronoi
    pitch control synthesis while strictly enforcing ``AGENTS.md`` §3.1 Y-band rules:
      - Turf sidelines: ``y = 90..940`` (``x = 120..1800``)
      - All-22 player markers clamped inside ``155 < y < 895`` (``158..888``) so bottom
        yardline numerals (``y = 895``), Vietnamese subtitles (``y = 880..960``), and
        ``BroadcastScorebugHUD`` (``y = 975..1051``) are never collided.
    """

    def __init__(
        self,
        source_camera_px: np.ndarray,
        target_field_yards: np.ndarray,
        canvas_wh: Tuple[int, int] = (CANVAS_WIDTH, CANVAS_HEIGHT),
    ) -> None:
        src = np.asarray(source_camera_px, dtype=np.float32)
        tgt = np.asarray(target_field_yards, dtype=np.float32)
        if src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 4:
            raise ValueError(f"source_camera_px must have shape (N>=4, 2), got {src.shape}")
        if tgt.shape != src.shape:
            raise ValueError(f"target_field_yards shape {tgt.shape} != source {src.shape}")

        self.source_camera_px = src
        self.target_field_yards = tgt
        self.canvas_wh = (int(canvas_wh[0]), int(canvas_wh[1]))

        # Forward (Broadcast Camera -> 120x53.33 yd NFL Field) & Inverse ViewTransformers
        self.forward_transformer = ViewTransformer(source=src, target=tgt)
        self.inverse_transformer = ViewTransformer(source=tgt, target=src)

        # Direct Camera -> 1920x1080 All-22 Canvas ViewTransformer
        canvas_targets = self.field_yards_to_all22_canvas(tgt, clamp=False)
        self.canvas_transformer = ViewTransformer(source=src, target=canvas_targets)

    @classmethod
    def from_yardline_quad(
        cls,
        camera_quad_px: Sequence[Sequence[float]],
        yardline_left: float = 30.0,
        yardline_right: float = 50.0,
        canvas_wh: Tuple[int, int] = (CANVAS_WIDTH, CANVAS_HEIGHT),
    ) -> "FieldHomographyTransformer":
        """Construct homography from 4 broadcast points: [top-left, top-right, bot-right, bot-left].

        ``yardline_left`` and ``yardline_right`` are in ``0..120`` absolute gridiron yards
        (where ``10.0`` is the left goal line, ``60.0`` is the 50-yard midfield line, and
        ``110.0`` is the right goal line).
        """
        src = np.asarray(camera_quad_px, dtype=np.float32)
        tgt = np.array(
            [
                [yardline_left, 0.0],
                [yardline_right, 0.0],
                [yardline_right, NFL_FIELD_WIDTH_YARDS],
                [yardline_left, NFL_FIELD_WIDTH_YARDS],
            ],
            dtype=np.float32,
        )
        return cls(source_camera_px=src, target_field_yards=tgt, canvas_wh=canvas_wh)

    @classmethod
    def estimate_live_turf_homography(
        cls,
        frame_bgr: np.ndarray,
        yardline_center: float = 60.0,
        canvas_wh: Tuple[int, int] = (CANVAS_WIDTH, CANVAS_HEIGHT),
    ) -> Tuple["FieldHomographyTransformer", Dict[str, Any]]:
        """Estimate live broadcast planar homography ``H(t)`` from white yard-lines & sidelines.

        Inspired by ``mguti97/PnLCalib`` line/keypoint calibration:
          1. Isolates stadium turf in HSV and extracts 4-inch white painted yard-lines via
             morphological white top-hat + low-saturation luminance gating.
          2. Detects line segments with ``cv2.HoughLinesP``, separating lateral 5-yard lines
             (``28°..90°`` acute slant) from sideline/hash rows (``<= 22°``).
          3. Solves vanishing-point convergence ``(vx, vy)``, inter-yardline spacing
             (``px_per_yard``), and ``PnLCalib`` camera pan/tilt/roll Euler orientation.
          4. Constructs a calibrated ``FieldHomographyTransformer`` wrapping ``ViewTransformer``.
        """
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim < 3:
            default_quad = [[420.0, 260.0], [1500.0, 260.0], [1820.0, 860.0], [100.0, 860.0]]
            tf = cls.from_yardline_quad(
                camera_quad_px=default_quad,
                yardline_left=max(5.0, float(yardline_center) - 12.0),
                yardline_right=min(115.0, float(yardline_center) + 12.0),
                canvas_wh=canvas_wh,
            )
            return tf, {
                "calibrated": False,
                "calibration_confidence": 0.0,
                "turf_ratio": 0.0,
                "yardline_count": 0,
                "sideline_count": 0,
                "theta_deg": 72.0,
                "lean_from_vertical_deg": 0.0,
                "sideline_angle_deg": 0.0,
                "px_per_yard": 48.0,
                "vanishing_point_px": [960.0, -720.0],
                "pnlcalib_euler_deg": {"pan": 0.0, "tilt": 70.0, "roll": 0.0},
            }

        fh, fw = frame_bgr.shape[:2]
        sw, sh = 480, 270
        sx = float(fw) / float(sw)
        sy = float(fh) / float(sh)

        small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # Green turf mask + morphological interior fill so painted white lines stay inside turf
        turf_raw = cv2.inRange(hsv, (26, 26, 26), (92, 255, 250))
        turf_ratio = float(np.count_nonzero(turf_raw)) / float(sw * sh)
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        turf_interior = cv2.erode(cv2.morphologyEx(turf_raw, cv2.MORPH_CLOSE, close_k), erode_k)

        # White top-hat isolates thin painted yard-lines/hashes while rejecting wide white jerseys
        tophat_k = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, tophat_k)
        white_cand = (
            (tophat > 18)
            & (hsv[:, :, 1] < 96)
            & (hsv[:, :, 2] > 128)
            & (turf_interior > 0)
        )
        # Ignore top 10% (scorebug / upper deck) and bottom 4%
        line_mask = (white_cand.astype(np.uint8)) * 255
        line_mask[: int(0.10 * sh), :] = 0
        line_mask[int(0.96 * sh) :, :] = 0

        edges = cv2.Canny(line_mask, 45, 135)
        raw_lines = cv2.HoughLinesP(
            edges,
            rho=1.0,
            theta=np.pi / 180.0,
            threshold=20,
            minLineLength=22,
            maxLineGap=10,
        )

        yard_segs: List[Tuple[float, float, float, float, float, float]] = []
        side_angles: List[Tuple[float, float]] = []

        if raw_lines is not None:
            for entry in raw_lines.reshape(-1, 4):
                x1, y1, x2, y2 = float(entry[0]), float(entry[1]), float(entry[2]), float(entry[3])
                seg_len = float(math.hypot(x2 - x1, y2 - y1))
                if seg_len < 20.0:
                    continue
                # Normalize left-to-right angle for horizontal sideline check
                if x2 < x1:
                    lx1, ly1, lx2, ly2 = x2, y2, x1, y1
                else:
                    lx1, ly1, lx2, ly2 = x1, y1, x2, y2
                horiz_deg = math.degrees(math.atan2(ly2 - ly1, max(1e-5, lx2 - lx1)))
                acute_horiz = abs(horiz_deg)

                if acute_horiz <= 22.0:
                    side_angles.append((horiz_deg, seg_len))
                elif 28.0 <= acute_horiz <= 90.0:
                    # Orient top -> bottom (dy > 0)
                    if y1 <= y2:
                        tx, ty, bx, by = x1, y1, x2, y2
                    else:
                        tx, ty, bx, by = x2, y2, x1, y1
                    dy = max(1e-4, by - ty)
                    dx = bx - tx
                    lean_deg = math.degrees(math.atan2(dx, dy))  # [-62, +62]
                    yard_segs.append((tx, ty, bx, by, lean_deg, seg_len))

        # Sideline camera roll / tilt angle in [-15, +15] deg
        if side_angles:
            weights_s = np.array([w for _, w in side_angles], dtype=np.float64)
            vals_s = np.array([a for a, _ in side_angles], dtype=np.float64)
            sideline_angle_deg = float(np.clip(np.average(vals_s, weights=weights_s), -15.0, 15.0))
        else:
            sideline_angle_deg = 0.0

        y_mid_s = (
            float(np.clip(np.median([0.5 * (seg[1] + seg[3]) for seg in yard_segs]), 0.35 * sh, 0.72 * sh))
            if yard_segs
            else 0.62 * sh
        )
        x_intercepts_s: List[Tuple[float, float, float]] = []  # (x_at_mid, lean_deg, weight)

        if yard_segs:
            weights_y = np.array([seg[5] for seg in yard_segs], dtype=np.float64)
            leans_y = np.array([seg[4] for seg in yard_segs], dtype=np.float64)
            mean_lean_deg = float(np.clip(np.average(leans_y, weights=weights_y), -58.0, 58.0))
            theta_deg = float(90.0 - abs(mean_lean_deg))

            for tx, ty, bx, by, lean_deg, seg_len in yard_segs:
                slope_x_per_y = (bx - tx) / max(1e-4, by - ty)
                x_mid = tx + (y_mid_s - ty) * slope_x_per_y
                if -0.45 * sw <= x_mid <= 1.45 * sw:
                    x_intercepts_s.append((x_mid, lean_deg, seg_len))
        else:
            mean_lean_deg = 0.0
            theta_deg = 72.0

        # Cluster yard-line intercepts at y_mid_s (merge double-edges of the same 4-inch line)
        clusters: List[Tuple[float, float, float]] = []
        if x_intercepts_s:
            x_intercepts_s.sort(key=lambda t: t[0])
            cur_xs = [x_intercepts_s[0][0]]
            cur_ls = [x_intercepts_s[0][1]]
            cur_ws = [x_intercepts_s[0][2]]
            for xm, ld, wt in x_intercepts_s[1:]:
                if abs(xm - float(np.mean(cur_xs))) <= 16.0:
                    cur_xs.append(xm)
                    cur_ls.append(ld)
                    cur_ws.append(wt)
                else:
                    w_arr = np.array(cur_ws, dtype=np.float64)
                    clusters.append(
                        (
                            float(np.average(cur_xs, weights=w_arr)),
                            float(np.average(cur_ls, weights=w_arr)),
                            float(np.sum(w_arr)),
                        )
                    )
                    cur_xs, cur_ls, cur_ws = [xm], [ld], [wt]
            w_arr = np.array(cur_ws, dtype=np.float64)
            clusters.append(
                (
                    float(np.average(cur_xs, weights=w_arr)),
                    float(np.average(cur_ls, weights=w_arr)),
                    float(np.sum(w_arr)),
                )
            )

        # Solve vanishing point (vx_s, vy_s) above frame from clustered yard-lines
        vx_s = 0.50 * sw - math.tan(math.radians(mean_lean_deg)) * (1.45 * sh)
        vy_s = -0.85 * sh
        if len(clusters) >= 2:
            pair_vxs: List[float] = []
            pair_vys: List[float] = []
            pair_ws: List[float] = []
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    x_i, l_i, w_i = clusters[i]
                    x_j, l_j, w_j = clusters[j]
                    m_i = math.tan(math.radians(l_i))
                    m_j = math.tan(math.radians(l_j))
                    # x(y) = x_mid + m * (y - y_mid_s); intersect when x_i + m_i*dy = x_j + m_j*dy
                    dm = m_i - m_j
                    if abs(dm) > 0.035:
                        dy_int = (x_j - x_i) / dm
                        y_int = y_mid_s + dy_int
                        if -4.5 * sh <= y_int <= -0.06 * sh:
                            x_int = x_i + m_i * dy_int
                            if -2.5 * sw <= x_int <= 3.5 * sw:
                                pair_vxs.append(x_int)
                                pair_vys.append(y_int)
                                pair_ws.append(w_i + w_j)
            if pair_ws:
                pw = np.array(pair_ws, dtype=np.float64)
                vx_s = float(np.average(pair_vxs, weights=pw))
                vy_s = float(np.average(pair_vys, weights=pw))
        elif len(clusters) == 1:
            x_0, l_0, _ = clusters[0]
            vy_s = -0.88 * sh
            vx_s = x_0 + math.tan(math.radians(l_0)) * (vy_s - y_mid_s)

        # Estimate 5-yard solid line spacing -> pixels_per_yard at y_mid
        spacings_5yd: List[float] = []
        if len(clusters) >= 2:
            for idx in range(len(clusters) - 1):
                dx_c = clusters[idx + 1][0] - clusters[idx][0]
                if 36.0 <= dx_c <= 210.0:
                    spacings_5yd.append(dx_c)

        if spacings_5yd:
            dx_5yd_px = float(np.median(spacings_5yd)) * sx
            px_per_yard = float(np.clip(dx_5yd_px / 5.0, fw / 46.0, fw / 9.5))
        else:
            # Smooth zoom heuristic from green turf coverage (tight replay ~15 yds, wide ~30 yds)
            est_visible_yards = 13.5 + 24.0 * float(np.clip(turf_ratio, 0.08, 0.85))
            px_per_yard = float(fw) / est_visible_yards

        vx_full = float(vx_s * sx)
        vy_full = float(min(-0.12 * fh, vy_s * sy))
        y_mid_full = 0.62 * fh

        # Construct perspective-exact 4-point quad in full frame coordinates
        x_left_mid = 0.18 * fw
        x_right_mid = 0.82 * fw
        yard_span = max(6.0, (x_right_mid - x_left_mid) / max(8.0, px_per_yard))
        yl_center = float(np.clip(yardline_center, 12.0, 108.0))
        yardline_left = max(2.0, yl_center - 0.5 * yard_span)
        yardline_right = min(118.0, yl_center + 0.5 * yard_span)

        side_slope = math.tan(math.radians(sideline_angle_deg))
        y_top_center = 0.24 * fh
        y_bot_center = 0.88 * fh

        def _ray_intersect_sideline(x_anchor: float, y_center_line: float) -> List[float]:
            # Ray: x(y) = vx + r_m * (y - vy); Sideline: y(x) = y_c + side_slope * (x - 0.5*fw)
            r_m = (x_anchor - vx_full) / max(24.0, y_mid_full - vy_full)
            denom = 1.0 - r_m * side_slope
            if abs(denom) < 1e-3:
                denom = 1e-3
            y_val = (y_center_line + side_slope * (vx_full - r_m * vy_full - 0.5 * fw)) / denom
            x_val = vx_full + r_m * (y_val - vy_full)
            return [float(x_val), float(y_val)]

        quad_px = np.array(
            [
                _ray_intersect_sideline(x_left_mid, y_top_center),
                _ray_intersect_sideline(x_right_mid, y_top_center),
                _ray_intersect_sideline(x_right_mid, y_bot_center),
                _ray_intersect_sideline(x_left_mid, y_bot_center),
            ],
            dtype=np.float32,
        )
        # Map visible quad to interior gridiron band [6.0 .. 47.33 yd] across width
        quad_yd = np.array(
            [
                [yardline_left, 6.0],
                [yardline_right, 6.0],
                [yardline_right, NFL_FIELD_WIDTH_YARDS - 6.0],
                [yardline_left, NFL_FIELD_WIDTH_YARDS - 6.0],
            ],
            dtype=np.float32,
        )
        transformer = cls(source_camera_px=quad_px, target_field_yards=quad_yd, canvas_wh=canvas_wh)

        # Compute PnLCalib Euler orientation decomposition (pan, tilt, roll)
        pan_rad = math.atan2(vx_full - 0.5 * fw, 1.35 * fw)
        tilt_rad = math.radians(float(np.clip(74.0 - 12.0 * turf_ratio, 54.0, 78.0)))
        roll_rad = math.radians(sideline_angle_deg)
        pnl_helpers = _load_pnlcalib_rotation_helpers()
        if pnl_helpers.get("loaded") and callable(pnl_helpers.get("pan_tilt_roll_to_orientation")):
            try:
                rot_mtx = pnl_helpers["pan_tilt_roll_to_orientation"](pan_rad, tilt_rad, roll_rad)
                rec_pan, rec_tilt, rec_roll = pnl_helpers["rotation_matrix_to_pan_tilt_roll"](rot_mtx)
                euler_deg = {
                    "pan": round(math.degrees(float(rec_pan)), 2),
                    "tilt": round(math.degrees(float(rec_tilt)), 2),
                    "roll": round(math.degrees(float(rec_roll)), 2),
                }
            except Exception:
                euler_deg = {
                    "pan": round(math.degrees(pan_rad), 2),
                    "tilt": round(math.degrees(tilt_rad), 2),
                    "roll": round(math.degrees(roll_rad), 2),
                }
        else:
            euler_deg = {
                "pan": round(math.degrees(pan_rad), 2),
                "tilt": round(math.degrees(tilt_rad), 2),
                "roll": round(math.degrees(roll_rad), 2),
            }

        conf = float(
            np.clip(
                0.25 * min(1.0, turf_ratio / 0.25)
                + 0.50 * min(1.0, len(clusters) / 3.0)
                + 0.25 * (1.0 if spacings_5yd else 0.35),
                0.0,
                1.0,
            )
        )
        meta: Dict[str, Any] = {
            "calibrated": len(clusters) >= 1 and turf_ratio >= 0.10,
            "calibration_confidence": round(conf, 3),
            "turf_ratio": round(turf_ratio, 4),
            "yardline_count": len(clusters),
            "sideline_count": len(side_angles),
            "theta_deg": round(theta_deg, 2),
            "lean_from_vertical_deg": round(mean_lean_deg, 2),
            "sideline_angle_deg": round(sideline_angle_deg, 2),
            "px_per_yard": round(px_per_yard, 2),
            "vanishing_point_px": [round(vx_full, 1), round(vy_full, 1)],
            "pnlcalib_euler_deg": euler_deg,
        }
        return transformer, meta

    def compute_local_ring_geometry(
        self,
        foot_cx: float,
        foot_y: float,
        box_w: float,
        frame_h: int,
        scale_x: float = 1.0,
        homography_meta: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, float, float]:
        """Project a 1-yard circular grass ring at ``(foot_cx, foot_y)`` to ``(rx, ry, angle_deg)``.

        Uses local Jacobian/SVD of ``H_field_to_cam`` plus yard-line/sideline skew so turf
        halos subtly rotate and foreshorten with real 3D camera perspective instead of rigid ``0°``.
        """
        rx = max(20.0 * scale_x, min(68.0 * scale_x, 0.50 * float(box_w)))
        depth_norm = max(0.0, min(1.0, float(foot_y) / max(1.0, float(frame_h))))
        fallback_aspect = 0.26 + 0.14 * depth_norm
        meta = homography_meta or {}
        lean_deg = float(meta.get("lean_from_vertical_deg", 0.0))
        side_deg = float(meta.get("sideline_angle_deg", 0.0))

        try:
            center_yd = self.camera_to_field_yards(np.array([[foot_cx, foot_y]], dtype=np.float32))[0]
            angles = np.linspace(0.0, 2.0 * np.pi, num=16, endpoint=False, dtype=np.float32)
            circle_yd = np.column_stack(
                [center_yd[0] + 0.85 * np.cos(angles), center_yd[1] + 0.85 * np.sin(angles)]
            ).astype(np.float32)
            circle_px = self.field_yards_to_camera_px(circle_yd)
            centered = circle_px - np.mean(circle_px, axis=0, keepdims=True)
            _, singular_vals, vt = np.linalg.svd(centered, full_matrices=False)
            if singular_vals.shape[0] >= 2 and singular_vals[0] > 1e-3:
                svd_aspect = float(singular_vals[1] / singular_vals[0])
                aspect = float(np.clip(0.55 * svd_aspect + 0.45 * fallback_aspect, 0.24, 0.44))
                major_vec = vt[0]
                raw_ang = math.degrees(math.atan2(float(major_vec[1]), float(major_vec[0])))
                while raw_ang > 90.0:
                    raw_ang -= 180.0
                while raw_ang <= -90.0:
                    raw_ang += 180.0
                # Blend homography Jacobian tilt with sideline roll & subtle yard-line perspective shear
                blended_ang = 0.45 * raw_ang + 0.65 * side_deg - 0.18 * lean_deg
                angle_deg = float(np.clip(blended_ang, -16.0, 16.0))
                return (round(rx, 2), round(rx * aspect, 2), round(angle_deg, 2))
        except Exception:
            pass

        angle_fallback = float(np.clip(0.75 * side_deg - 0.18 * lean_deg, -15.0, 15.0))
        return (round(rx, 2), round(rx * fallback_aspect, 2), round(angle_fallback, 2))

    def camera_to_field_yards(self, points_px: np.ndarray) -> np.ndarray:
        """Project ``(N, 2)`` camera pixel points onto ``(N, 2)`` NFL gridiron yards."""
        pts = np.asarray(points_px, dtype=np.float32)
        if pts.size == 0:
            return pts.reshape(0, 2)
        projected = self.forward_transformer.transform_points(pts.reshape(-1, 2))
        projected[:, 0] = np.clip(projected[:, 0], 0.0, NFL_FIELD_LENGTH_YARDS)
        projected[:, 1] = np.clip(projected[:, 1], 0.0, NFL_FIELD_WIDTH_YARDS)
        return projected

    def field_yards_to_camera_px(self, field_points_yd: np.ndarray) -> np.ndarray:
        """Project ``(N, 2)`` 2D NFL gridiron yard coordinates back onto camera pixels."""
        pts = np.asarray(field_points_yd, dtype=np.float32)
        if pts.size == 0:
            return pts.reshape(0, 2)
        return self.inverse_transformer.transform_points(pts.reshape(-1, 2))

    @staticmethod
    def field_yards_to_all22_canvas(
        field_points_yd: np.ndarray,
        clamp: bool = True,
    ) -> np.ndarray:
        """Map ``(yard_x in 0..120, lateral_y in 0..53.33)`` onto ``1920x1080`` Y-band safe canvas."""
        pts = np.asarray(field_points_yd, dtype=np.float32).reshape(-1, 2)
        if pts.size == 0:
            return pts.reshape(0, 2)

        field_span_x = float(ALL22_FIELD_RIGHT_X - ALL22_FIELD_LEFT_X)
        field_span_y = float(TURF_SIDELINE_BOT_Y - TURF_SIDELINE_TOP_Y)

        canvas_x = ALL22_FIELD_LEFT_X + (pts[:, 0] / NFL_FIELD_LENGTH_YARDS) * field_span_x
        canvas_y = TURF_SIDELINE_TOP_Y + (pts[:, 1] / NFL_FIELD_WIDTH_YARDS) * field_span_y

        if clamp:
            canvas_x = np.clip(canvas_x, float(ALL22_FIELD_LEFT_X), float(ALL22_FIELD_RIGHT_X))
            canvas_y = np.clip(canvas_y, float(PLAYER_MARKER_MIN_Y), float(PLAYER_MARKER_MAX_Y))

        return np.stack([canvas_x, canvas_y], axis=1).astype(np.float32)

    def camera_to_all22_canvas(self, points_px: np.ndarray, clamp: bool = True) -> np.ndarray:
        """Project broadcast camera pixels onto the ``1920x1080`` All-22 canvas (``155 < y < 895``)."""
        field_yd = self.camera_to_field_yards(points_px)
        return self.field_yards_to_all22_canvas(field_yd, clamp=clamp)

    def warp_broadcast_to_birdseye(
        self,
        frame_bgr: np.ndarray,
        output_wh: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """Warp an angled broadcast frame into a top-down bird's-eye view via ``ViewTransformer``."""
        wh = output_wh or self.canvas_wh
        return self.canvas_transformer.transform_image(frame_bgr, resolution_wh=wh)

    def render_voronoi_space_control(
        self,
        team_ne_camera_px: np.ndarray,
        team_atl_camera_px: np.ndarray,
        canvas_bgr: Optional[np.ndarray] = None,
        opacity: float = 0.42,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Synthesize a 2D All-22 Voronoi team space-control overlay & radar minimap.

        Uses ``roboflow/sports`` ``draw_pitch_voronoi_diagram`` on normalized pitch space
        and composites the Voronoi control field strictly within the ``1920x1080`` turf band
        (``x = 120..1800``, ``y = 90..940``) while clamping player markers to ``158..888``.
        """
        ne_yd = self.camera_to_field_yards(team_ne_camera_px)
        atl_yd = self.camera_to_field_yards(team_atl_camera_px)
        if ne_yd.shape[0] == 0 or atl_yd.shape[0] == 0:
            raise ValueError("Both teams must provide at least 1 player coordinate for Voronoi.")

        # Map NFL 120x53.33 yards to roboflow/sports pitch config centimeters (12000 x 7000)
        pitch_cfg = SoccerPitchConfiguration()
        ne_pitch_cm = np.column_stack(
            [
                (ne_yd[:, 0] / NFL_FIELD_LENGTH_YARDS) * pitch_cfg.length,
                (ne_yd[:, 1] / NFL_FIELD_WIDTH_YARDS) * pitch_cfg.width,
            ]
        ).astype(np.float32)
        atl_pitch_cm = np.column_stack(
            [
                (atl_yd[:, 0] / NFL_FIELD_LENGTH_YARDS) * pitch_cfg.length,
                (atl_yd[:, 1] / NFL_FIELD_WIDTH_YARDS) * pitch_cfg.width,
            ]
        ).astype(np.float32)

        # Render roboflow/sports Voronoi radar diagram (Patriots Navy/Royal vs Falcons Crimson)
        ne_sv_color = sv.Color(r=28, g=92, b=214)
        atl_sv_color = sv.Color(r=214, g=34, b=46)
        voronoi_radar = draw_pitch_voronoi_diagram(
            config=pitch_cfg,
            team_1_xy=ne_pitch_cm,
            team_2_xy=atl_pitch_cm,
            team_1_color=ne_sv_color,
            team_2_color=atl_sv_color,
            opacity=float(np.clip(opacity, 0.15, 0.75)),
            padding=20,
            scale=0.08,
        )

        # Compute exact gridiron Voronoi space-control share
        grid_y, grid_x = np.mgrid[0:54:1, 0:120:1].astype(np.float32)
        dist_ne = np.min(
            np.hypot(
                ne_yd[:, 0][:, None, None] - grid_x[None, :, :],
                ne_yd[:, 1][:, None, None] - grid_y[None, :, :],
            ),
            axis=0,
        )
        dist_atl = np.min(
            np.hypot(
                atl_yd[:, 0][:, None, None] - grid_x[None, :, :],
                atl_yd[:, 1][:, None, None] - grid_y[None, :, :],
            ),
            axis=0,
        )
        ne_share = float(np.mean(dist_ne < dist_atl))
        atl_share = 1.0 - ne_share

        # Prepare 1920x1080 canvas respecting Y-bands
        if canvas_bgr is None:
            out_canvas = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), (18, 42, 24), dtype=np.uint8)
        else:
            out_canvas = canvas_bgr.copy()

        # Blit resized Voronoi turf control strictly inside turf band (x=120..1800, y=90..940)
        turf_w = ALL22_FIELD_RIGHT_X - ALL22_FIELD_LEFT_X
        turf_h = TURF_SIDELINE_BOT_Y - TURF_SIDELINE_TOP_Y
        trimmed_voronoi = voronoi_radar[20:-20, 20:-20]
        resized_voronoi = cv2.resize(trimmed_voronoi, (turf_w, turf_h), interpolation=cv2.INTER_LINEAR)

        roi = out_canvas[TURF_SIDELINE_TOP_Y:TURF_SIDELINE_BOT_Y, ALL22_FIELD_LEFT_X:ALL22_FIELD_RIGHT_X]
        cv2.addWeighted(resized_voronoi, float(opacity), roi, float(1.0 - opacity), 0.0, dst=roi)

        # Draw yardline grid every 10 yards inside turf ROI
        for yd in range(10, 111, 10):
            x_px = int(round(ALL22_FIELD_LEFT_X + (yd / NFL_FIELD_LENGTH_YARDS) * turf_w))
            cv2.line(
                out_canvas,
                (x_px, TURF_SIDELINE_TOP_Y),
                (x_px, TURF_SIDELINE_BOT_Y),
                (215, 225, 215),
                1,
                cv2.LINE_AA,
            )

        # Draw clamped All-22 player markers (strictly 158 <= y <= 888, protecting y=895)
        ne_canvas_pts = self.field_yards_to_all22_canvas(ne_yd, clamp=True)
        atl_canvas_pts = self.field_yards_to_all22_canvas(atl_yd, clamp=True)

        for pt in ne_canvas_pts:
            center = (int(round(pt[0])), int(round(pt[1])))
            cv2.circle(out_canvas, center, 11, (214, 92, 28), -1, cv2.LINE_AA)
            cv2.circle(out_canvas, center, 11, (245, 245, 250), 2, cv2.LINE_AA)

        for pt in atl_canvas_pts:
            center = (int(round(pt[0])), int(round(pt[1])))
            cv2.circle(out_canvas, center, 11, (46, 34, 214), -1, cv2.LINE_AA)
            cv2.circle(out_canvas, center, 11, (245, 245, 250), 2, cv2.LINE_AA)

        telemetry = {
            "ne_space_control_pct": round(ne_share * 100.0, 2),
            "atl_space_control_pct": round(atl_share * 100.0, 2),
            "ne_all22_canvas_pts": ne_canvas_pts.tolist(),
            "atl_all22_canvas_pts": atl_canvas_pts.tolist(),
            "y_band_clamped_range": [PLAYER_MARKER_MIN_Y, PLAYER_MARKER_MAX_Y],
            "voronoi_radar_shape": list(voronoi_radar.shape),
        }
        return out_canvas, telemetry


# =============================================================================
# 4. SUPERVISION BROADCAST ANNOTATOR (Ellipse + Triangle + Trace Overlays)
# =============================================================================


class SupervisionBroadcastAnnotator:
    """Renders ESPN/CBS Next-Gen Stats style player halos, ball-carrier pointers & route trails.

    Uses ``roboflow/supervision``:
      - ``sv.EllipseAnnotator``: Perspective turf rings at players' feet.
      - ``sv.TriangleAnnotator``: Active ball-carrier / primary target golden overhead pointer.
      - ``sv.TraceAnnotator``: Multi-frame historical route/motion trails per ``tracker_id``.
    """

    # Patriots Navy/Cyan, Falcons Crimson, Officials White/Silver, Ball-Carrier Gold
    DEFAULT_HEX_PALETTE: Tuple[str, ...] = ("#1E88E5", "#E53935", "#ECEFF1", "#F5BF18")

    def __init__(
        self,
        trace_length: int = 32,
        ellipse_thickness: int = 3,
        trace_thickness: int = 3,
        clamp_y_bands: bool = True,
    ) -> None:
        self.clamp_y_bands = bool(clamp_y_bands)
        self.palette = sv.ColorPalette.from_hex(list(self.DEFAULT_HEX_PALETTE))

        self.ellipse_annotator = sv.EllipseAnnotator(
            color=self.palette,
            thickness=int(ellipse_thickness),
            start_angle=-42,
            end_angle=222,
        )
        self.carrier_triangle_annotator = sv.TriangleAnnotator(
            color=sv.Color.from_hex("#F5BF18"),
            base=24,
            height=20,
            outline_thickness=2,
            outline_color=sv.Color.BLACK,
        )
        self.trace_annotator = sv.TraceAnnotator(
            color=self.palette,
            position=sv.Position.BOTTOM_CENTER,
            trace_length=int(trace_length),
            thickness=int(trace_thickness),
        )

    def reset_traces(self) -> None:
        """Reset historical player route trails between separate plays or chapters."""
        self.trace_annotator = sv.TraceAnnotator(
            color=self.palette,
            position=sv.Position.BOTTOM_CENTER,
            trace_length=self.trace_annotator.trace_set.max_size
            if hasattr(self.trace_annotator, "trace_set")
            else 32,
            thickness=3,
        )

    def build_detections(
        self,
        xyxy: np.ndarray,
        team_ids: Optional[ np.ndarray ] = None,
        tracker_ids: Optional[ np.ndarray ] = None,
        confidences: Optional[ np.ndarray ] = None,
    ) -> sv.Detections:
        """Construct a validated ``sv.Detections`` container with optional Y-band clamping."""
        boxes = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4).copy()
        if boxes.shape[0] == 0:
            return sv.Detections.empty()

        if self.clamp_y_bands:
            # Keep player boxes strictly clear of Title Banner (y<75) and Subtitles/Scorebug (y>878)
            boxes[:, 1] = np.clip(boxes[:, 1], float(TURF_SIDELINE_TOP_Y), float(SUBTITLE_BAND_TOP_Y - 24))
            boxes[:, 3] = np.clip(boxes[:, 3], boxes[:, 1] + 12.0, float(SUBTITLE_BAND_TOP_Y - 4))

        n = boxes.shape[0]
        cls_arr = (
            np.asarray(team_ids, dtype=int)
            if team_ids is not None
            else np.zeros(n, dtype=int)
        )
        trk_arr = (
            np.asarray(tracker_ids, dtype=int)
            if tracker_ids is not None
            else np.arange(1, n + 1, dtype=int)
        )
        conf_arr = (
            np.asarray(confidences, dtype=np.float32)
            if confidences is not None
            else np.ones(n, dtype=np.float32)
        )
        return sv.Detections(
            xyxy=boxes,
            class_id=cls_arr,
            tracker_id=trk_arr,
            confidence=conf_arr,
        )

    def annotate_broadcast_frame(
        self,
        frame_bgr: np.ndarray,
        xyxy: np.ndarray,
        team_ids: Optional[np.ndarray] = None,
        tracker_ids: Optional[np.ndarray] = None,
        ball_carrier_index: Optional[int] = None,
        bezier_route_pts: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> np.ndarray:
        """Render route traces, broadcast player turf rings, and ball-carrier pointer onto ``frame_bgr``."""
        annotated = frame_bgr.copy()
        detections = self.build_detections(
            xyxy=xyxy,
            team_ids=team_ids,
            tracker_ids=tracker_ids,
        )
        if len(detections) == 0:
            return annotated

        # 1. Historical route motion trails (TraceAnnotator)
        annotated = self.trace_annotator.annotate(scene=annotated, detections=detections)

        # 2. Perspective broadcast turf rings (EllipseAnnotator)
        annotated = self.ellipse_annotator.annotate(scene=annotated, detections=detections)

        # 3. Optional Cubic Bezier Telestrator vector overlay
        if bezier_route_pts is not None and len(bezier_route_pts) >= 4:
            curve = self._evaluate_cubic_bezier(bezier_route_pts, num_samples=48)
            pts_i32 = curve.reshape(-1, 1, 2).astype(np.int32)
            cv2.polylines(annotated, [pts_i32], False, (16, 20, 24), 7, cv2.LINE_AA)
            cv2.polylines(annotated, [pts_i32], False, (24, 191, 245), 3, cv2.LINE_AA)
            tip = tuple(int(round(v)) for v in curve[-1])
            prev = tuple(int(round(v)) for v in curve[-4])
            cv2.arrowedLine(annotated, prev, tip, (24, 191, 245), 3, cv2.LINE_AA, tipLength=0.45)

        # 4. Active ball-carrier / target spotlight pointer (TriangleAnnotator)
        if ball_carrier_index is not None and 0 <= int(ball_carrier_index) < len(detections):
            idx = int(ball_carrier_index)
            carrier_det = detections[idx : idx + 1]
            annotated = self.carrier_triangle_annotator.annotate(
                scene=annotated,
                detections=carrier_det,
            )

        return annotated

    @staticmethod
    def _evaluate_cubic_bezier(
        control_pts: Sequence[Tuple[float, float]],
        num_samples: int = 48,
    ) -> np.ndarray:
        """Evaluate a smooth 4-point Cubic Bezier route vector for Telestrator isolation."""
        p0, p1, p2, p3 = [np.asarray(p, dtype=np.float32) for p in control_pts[:4]]
        t = np.linspace(0.0, 1.0, max(8, int(num_samples)), dtype=np.float32)[:, None]
        u = 1.0 - t
        pts = (u**3) * p0 + 3.0 * (u**2) * t * p1 + 3.0 * u * (t**2) * p2 + (t**3) * p3
        return pts


class _KalmanBoxTrack:
    """8-state constant-velocity Kalman track ``[cx, cy, w, h, vx, vy, vw, vh]`` for ByteTrack."""

    def __init__(self, track_id: int, xyxy: np.ndarray, score: float, cls_id: int = 0) -> None:
        self.track_id: int = int(track_id)
        self.score: float = float(score)
        self.cls_id: int = int(cls_id)
        self.hits: int = 1
        self.age: int = 0
        self.time_since_update: int = 0

        cx, cy, w, h = self._xyxy_to_cxcywh(xyxy)
        self.state = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.cov = np.diag([16.0, 16.0, 25.0, 25.0, 120.0, 120.0, 100.0, 100.0]).astype(np.float64)

        self._F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._F[i, i + 4] = 1.0
        self._H = np.eye(4, 8, dtype=np.float64)
        self._Q = np.diag([2.5, 2.5, 3.0, 3.0, 12.0, 12.0, 8.0, 8.0]).astype(np.float64)
        self._R = np.diag([6.0, 6.0, 10.0, 10.0]).astype(np.float64)

    @staticmethod
    def _xyxy_to_cxcywh(xyxy: np.ndarray) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = [float(v) for v in xyxy[:4]]
        w = max(4.0, x2 - x1)
        h = max(4.0, y2 - y1)
        return x1 + 0.5 * w, y1 + 0.5 * h, w, h

    def predict(self) -> np.ndarray:
        self.age += 1
        self.time_since_update += 1
        if self.time_since_update > 1:
            self.state[6:] *= 0.5
        self.state = self._F @ self.state
        self.state[2] = max(4.0, self.state[2])
        self.state[3] = max(4.0, self.state[3])
        self.cov = self._F @ self.cov @ self._F.T + self._Q
        return self.to_xyxy()

    def update(self, xyxy: np.ndarray, score: float, cls_id: int = 0) -> None:
        z = np.array(self._xyxy_to_cxcywh(xyxy), dtype=np.float64)
        y = z - (self._H @ self.state)
        S = self._H @ self.cov @ self._H.T + self._R
        K = self.cov @ self._H.T @ np.linalg.inv(S)
        self.state = self.state + K @ y
        self.state[2] = max(4.0, self.state[2])
        self.state[3] = max(4.0, self.state[3])
        I_mat = np.eye(8, dtype=np.float64)
        self.cov = (I_mat - K @ self._H) @ self.cov
        self.score = float(score)
        self.cls_id = int(cls_id)
        self.hits += 1
        self.time_since_update = 0

    def to_xyxy(self) -> np.ndarray:
        cx, cy, w, h = self.state[:4]
        w = max(4.0, float(w))
        h = max(4.0, float(h))
        return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32)


class BroadcastByteTrack:
    """Two-stage Kalman + Hungarian ByteTrack implementation compatible with ``supervision.ByteTrack``.

    In ``supervision >= 0.27`` (including vendored ``0.31.7``), ``sv.ByteTrack`` was moved out of core
    ``supervision``. This class provides the exact ``sv.ByteTrack.update_with_detections(detections)``
    contract using 8-state Kalman filtering and 2-stage high/low confidence Hungarian IoU + foot-anchor
    association (via ``scipy.optimize.linear_sum_assignment``), and registers ``sv.ByteTrack``.
    """

    def __init__(
        self,
        track_activation_threshold: float = 0.55,
        lost_track_buffer: int = 24,
        minimum_matching_threshold: float = 0.20,
        frame_rate: int = 30,
        minimum_consecutive_frames: int = 1,
    ) -> None:
        self.track_activation_threshold = float(track_activation_threshold)
        self.low_conf_threshold = max(0.20, float(track_activation_threshold) * 0.50)
        self.lost_track_buffer = max(1, int(lost_track_buffer))
        self.minimum_matching_threshold = float(minimum_matching_threshold)
        self.frame_rate = max(1, int(frame_rate))
        self.minimum_consecutive_frames = max(1, int(minimum_consecutive_frames))
        self._tracks: List[_KalmanBoxTrack] = []
        self._next_id: int = 1
        self._frame_idx: int = 0

    def reset(self) -> None:
        """Reset all active Kalman tracks and tracker ID counter."""
        self._tracks.clear()
        self._next_id = 1
        self._frame_idx = 0

    @staticmethod
    def _association_affinity(track_boxes: np.ndarray, det_boxes: np.ndarray) -> np.ndarray:
        """Hybrid IoU + bottom-center foot-proximity affinity matrix ``[N_tracks, M_dets]`` in ``[0, 1]``."""
        if track_boxes.shape[0] == 0 or det_boxes.shape[0] == 0:
            return np.zeros((track_boxes.shape[0], det_boxes.shape[0]), dtype=np.float32)

        tb = track_boxes[:, None, :]  # (N, 1, 4)
        db = det_boxes[None, :, :]    # (1, M, 4)

        ix1 = np.maximum(tb[..., 0], db[..., 0])
        iy1 = np.maximum(tb[..., 1], db[..., 1])
        ix2 = np.minimum(tb[..., 2], db[..., 2])
        iy2 = np.minimum(tb[..., 3], db[..., 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)

        area_t = np.maximum(1.0, (tb[..., 2] - tb[..., 0]) * (tb[..., 3] - tb[..., 1]))
        area_d = np.maximum(1.0, (db[..., 2] - db[..., 0]) * (db[..., 3] - db[..., 1]))
        iou = inter / np.maximum(1.0, area_t + area_d - inter)

        # Bottom-center (cleat/ankle) proximity bonus to preserve IDs across fast NFL cuts
        t_fx = 0.5 * (tb[..., 0] + tb[..., 2])
        t_fy = tb[..., 3]
        d_fx = 0.5 * (db[..., 0] + db[..., 2])
        d_fy = db[..., 3]
        diag = np.maximum(24.0, np.hypot(tb[..., 2] - tb[..., 0], tb[..., 3] - tb[..., 1]))
        foot_dist = np.hypot(t_fx - d_fx, t_fy - d_fy) / diag
        foot_sim = np.exp(-1.35 * foot_dist)

        return (0.62 * iou + 0.38 * foot_sim).astype(np.float32)

    @staticmethod
    def _hungarian_match(
        affinity: np.ndarray,
        min_affinity: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        n_t, n_d = affinity.shape
        if n_t == 0 or n_d == 0:
            return [], list(range(n_t)), list(range(n_d))

        try:
            from scipy.optimize import linear_sum_assignment

            row_ind, col_ind = linear_sum_assignment(1.0 - affinity)
            pairs = list(zip(row_ind.tolist(), col_ind.tolist()))
        except Exception:
            # Greedy deterministic fallback if scipy is unavailable
            pairs = []
            used_r, used_c = set(), set()
            flat_order = np.argsort(-affinity, axis=None)
            for flat_idx in flat_order:
                r = int(flat_idx // n_d)
                c = int(flat_idx % n_d)
                if r in used_r or c in used_c:
                    continue
                if affinity[r, c] < min_affinity:
                    break
                pairs.append((r, c))
                used_r.add(r)
                used_c.add(c)

        matched: List[Tuple[int, int]] = []
        matched_t, matched_d = set(), set()
        for r, c in pairs:
            if float(affinity[r, c]) >= min_affinity:
                matched.append((r, c))
                matched_t.add(r)
                matched_d.add(c)

        unmatched_t = [i for i in range(n_t) if i not in matched_t]
        unmatched_d = [j for j in range(n_d) if j not in matched_d]
        return matched, unmatched_t, unmatched_d

    def update_with_detections(self, detections: sv.Detections) -> sv.Detections:
        """Associate ``detections`` across frames and return ``sv.Detections`` with stable ``tracker_id``."""
        self._frame_idx += 1
        if detections is None or len(detections) == 0:
            for trk in self._tracks:
                trk.predict()
            self._tracks = [t for t in self._tracks if t.time_since_update <= self.lost_track_buffer]
            return sv.Detections.empty()

        boxes = np.asarray(detections.xyxy, dtype=np.float32).reshape(-1, 4)
        n_det = boxes.shape[0]
        confs = (
            np.asarray(detections.confidence, dtype=np.float32).reshape(-1)
            if detections.confidence is not None
            else np.ones(n_det, dtype=np.float32)
        )
        clss = (
            np.asarray(detections.class_id, dtype=int).reshape(-1)
            if detections.class_id is not None
            else np.zeros(n_det, dtype=int)
        )

        # Predict all active/lost tracks forward 1 step
        pred_boxes = (
            np.stack([trk.predict() for trk in self._tracks], axis=0)
            if self._tracks
            else np.zeros((0, 4), dtype=np.float32)
        )

        high_det_indices = [i for i in range(n_det) if confs[i] >= self.track_activation_threshold]
        low_det_indices = [
            i for i in range(n_det) if self.low_conf_threshold <= confs[i] < self.track_activation_threshold
        ]

        det_to_track_id: Dict[int, int] = {}
        det_to_smoothed_box: Dict[int, np.ndarray] = {}

        # Stage 1: Match all existing tracks against high-confidence detections
        high_boxes = boxes[high_det_indices] if high_det_indices else np.zeros((0, 4), dtype=np.float32)
        aff_1 = self._association_affinity(pred_boxes, high_boxes)
        matched_1, unmatched_trk_1, unmatched_high = self._hungarian_match(
            aff_1, self.minimum_matching_threshold
        )

        for t_idx, h_sub_idx in matched_1:
            d_idx = high_det_indices[h_sub_idx]
            trk = self._tracks[t_idx]
            trk.update(boxes[d_idx], float(confs[d_idx]), int(clss[d_idx]))
            if trk.hits >= self.minimum_consecutive_frames or self._frame_idx <= self.minimum_consecutive_frames:
                det_to_track_id[d_idx] = trk.track_id
                det_to_smoothed_box[d_idx] = trk.to_xyxy()

        # Stage 2: Match remaining recently-seen tracks against low-confidence detections (occlusion recovery)
        rem_trk_indices = [t_idx for t_idx in unmatched_trk_1 if self._tracks[t_idx].time_since_update <= 4]
        rem_pred_boxes = (
            np.stack([pred_boxes[t_idx] for t_idx in rem_trk_indices], axis=0)
            if rem_trk_indices
            else np.zeros((0, 4), dtype=np.float32)
        )
        low_boxes = boxes[low_det_indices] if low_det_indices else np.zeros((0, 4), dtype=np.float32)
        aff_2 = self._association_affinity(rem_pred_boxes, low_boxes)
        matched_2, _, _ = self._hungarian_match(aff_2, max(0.24, self.minimum_matching_threshold))

        for r_sub_idx, l_sub_idx in matched_2:
            t_idx = rem_trk_indices[r_sub_idx]
            d_idx = low_det_indices[l_sub_idx]
            trk = self._tracks[t_idx]
            trk.update(boxes[d_idx], float(confs[d_idx]), int(clss[d_idx]))
            if trk.hits >= self.minimum_consecutive_frames:
                det_to_track_id[d_idx] = trk.track_id
                det_to_smoothed_box[d_idx] = trk.to_xyxy()

        # Spawn new tracks for unmatched high-confidence detections
        for h_sub_idx in unmatched_high:
            d_idx = high_det_indices[h_sub_idx]
            new_trk = _KalmanBoxTrack(
                track_id=self._next_id,
                xyxy=boxes[d_idx],
                score=float(confs[d_idx]),
                cls_id=int(clss[d_idx]),
            )
            self._next_id += 1
            self._tracks.append(new_trk)
            if self.minimum_consecutive_frames <= 1 or self._frame_idx == 1:
                det_to_track_id[d_idx] = new_trk.track_id
                det_to_smoothed_box[d_idx] = new_trk.to_xyxy()

        # Purge expired tracks
        self._tracks = [t for t in self._tracks if t.time_since_update <= self.lost_track_buffer]

        kept_indices = sorted(det_to_track_id.keys())
        if not kept_indices:
            return sv.Detections.empty()

        out = detections[kept_indices]
        out.xyxy = np.stack([det_to_smoothed_box[i] for i in kept_indices], axis=0).astype(np.float32)
        out.tracker_id = np.array([det_to_track_id[i] for i in kept_indices], dtype=int)
        return out


if not hasattr(sv, "ByteTrack"):
    sv.ByteTrack = BroadcastByteTrack  # type: ignore[attr-defined]


# =============================================================================
# 5. ACTION PACING & ITU-R BS.1770-4 LOUDNESS ANALYZER (auto-editor + pyloudnorm)
# =============================================================================


class ActionPacingAnalyzer:
    """Computes motion + audio RMS excitement curves to strip dead huddles & meters BS.1770-4 LUFS.

    Combines ``WyattBlue/auto-editor`` motion/audio activity thresholding concepts with
    ``csteinmetz1/pyloudnorm`` ITU-R BS.1770-4 integrated loudness and inter-cue vocal
    uniformity verification (``std < 0.40 LU``, ``-16.0 ± 1.0 LUFS``, ``TP <= -1.5 dBFS``).
    """

    def __init__(
        self,
        sample_fps: float = 6.0,
        huddle_motion_threshold: float = 0.032,
        target_lufs: float = EBU_R128_TARGET_LUFS,
    ) -> None:
        self.sample_fps = max(1.0, float(sample_fps))
        self.huddle_motion_threshold = float(huddle_motion_threshold)
        self.target_lufs = float(target_lufs)

    def analyze_video_pacing(
        self,
        video_path: Union[str, Path],
        audio_waveform: Optional[np.ndarray] = None,
        audio_sr: int = 48000,
        max_window_sec: float = FAIR_USE_MAX_CLIP_SEC,
        max_analyze_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute visual motion + optional audio RMS excitement curve and strip dead huddles."""
        vid_path = Path(video_path).resolve()
        if not vid_path.exists():
            raise FileNotFoundError(f"Video file not found: {vid_path}")

        cap = cv2.VideoCapture(str(vid_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {vid_path}")

        try:
            native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            total_dur = total_frames / native_fps if total_frames > 0 else 0.0
            limit_sec = (
                min(total_dur, float(max_analyze_sec))
                if (max_analyze_sec is not None and total_dur > 0)
                else (float(max_analyze_sec) if max_analyze_sec is not None else total_dur)
            )

            step_frames = max(1, int(round(native_fps / self.sample_fps)))
            max_frame_idx = int(round(limit_sec * native_fps)) if limit_sec > 0 else total_frames

            times_sec: List[float] = []
            motion_curve: List[float] = []
            prev_gray: Optional[np.ndarray] = None

            frame_idx = 0
            while frame_idx <= max_frame_idx:
                ok = cap.grab()
                if not ok:
                    break
                if frame_idx % step_frames == 0:
                    ok_ret, frame = cap.retrieve()
                    if ok_ret and frame is not None and frame.size > 0:
                        h, _ = frame.shape[:2]
                        roi = frame[int(h * NETWORK_BUG_SAFE_CROP_TOP_RATIO) : int(h * 0.88), :]
                        small = cv2.resize(roi, (256, 144), interpolation=cv2.INTER_AREA)
                        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                        if prev_gray is not None:
                            flux = float(np.mean(cv2.absdiff(gray, prev_gray))) / 40.0
                            motion_curve.append(min(1.0, flux))
                        else:
                            motion_curve.append(0.0)
                        prev_gray = gray
                        times_sec.append(round(frame_idx / native_fps, 4))
                frame_idx += 1
        finally:
            cap.release()

        if not times_sec:
            return {
                "analyzed_duration_sec": 0.0,
                "active_play_Windows": [],
                "dead_huddle_ratio": 0.0,
                "peak_action_windows": [],
                "auto_editor_available": auto_editor is not None,
            }

        motion_arr = np.asarray(motion_curve, dtype=np.float32)
        if motion_arr.size >= 3:
            motion_arr[0] = motion_arr[1]

        # Optional audio RMS fusion when companion narration/SFX stem is provided
        if audio_waveform is not None and audio_waveform.size > 0:
            mono = (
                np.mean(audio_waveform, axis=1)
                if audio_waveform.ndim == 2
                else audio_waveform.astype(np.float32)
            )
            rms_vals: List[float] = []
            win_samples = max(1, int(round(audio_sr / self.sample_fps)))
            for t in times_sec:
                s0 = int(round(t * audio_sr))
                chunk = mono[s0 : s0 + win_samples]
                rms = float(np.sqrt(np.mean(np.square(chunk)) + 1e-12)) if chunk.size > 0 else 0.0
                rms_vals.append(min(1.0, rms * 4.0))
            rms_arr = np.asarray(rms_vals, dtype=np.float32)
            excitement_arr = 0.70 * motion_arr + 0.30 * rms_arr
        else:
            excitement_arr = motion_arr.copy()

        active_mask = excitement_arr >= self.huddle_motion_threshold
        dead_huddle_ratio = float(1.0 - np.mean(active_mask))

        # Group contiguous active intervals & extract top non-overlapping <= 5.5s windows
        dt_step = 1.0 / self.sample_fps
        active_windows: List[Dict[str, float]] = []
        in_run = False
        run_start = 0.0
        for idx, is_active in enumerate(active_mask):
            t_cur = times_sec[idx]
            if is_active and not in_run:
                in_run = True
                run_start = t_cur
            elif not is_active and in_run:
                in_run = False
                if t_cur - run_start >= 1.0:
                    active_windows.append(
                        {"start_sec": round(run_start, 3), "end_sec": round(t_cur, 3)}
                    )
        if in_run and (times_sec[-1] + dt_step - run_start) >= 1.0:
            active_windows.append(
                {
                    "start_sec": round(run_start, 3),
                    "end_sec": round(times_sec[-1] + dt_step, 3),
                }
            )

        # Sliding-window peak ranking (strictly <= 5.5s Fair-Use cap)
        win_cap = min(float(max_window_sec), FAIR_USE_MAX_CLIP_SEC)
        win_steps = max(2, int(round(win_cap * self.sample_fps)))
        peak_windows: List[Dict[str, Any]] = []
        if excitement_arr.size >= win_steps:
            kernel = np.ones(win_steps, dtype=np.float32) / float(win_steps)
            rolling = np.convolve(excitement_arr, kernel, mode="valid")
            order = np.argsort(rolling)[::-1]
            used_starts: List[float] = []
            for start_i in order:
                s_t = times_sec[int(start_i)]
                if any(abs(s_t - u) < win_cap * 0.85 for u in used_starts):
                    continue
                used_starts.append(s_t)
                e_t = min(times_sec[-1] + dt_step, s_t + win_cap)
                peak_windows.append(
                    {
                        "start_sec": round(s_t, 3),
                        "end_sec": round(e_t, 3),
                        "duration_sec": round(e_t - s_t, 3),
                        "excitement_score": round(float(rolling[int(start_i)]), 4),
                    }
                )
                if len(peak_windows) >= 5:
                    break
        else:
            e_t = min(times_sec[-1] + dt_step, times_sec[0] + win_cap)
            peak_windows.append(
                {
                    "start_sec": round(times_sec[0], 3),
                    "end_sec": round(e_t, 3),
                    "duration_sec": round(e_t - times_sec[0], 3),
                    "excitement_score": round(float(np.mean(excitement_arr)), 4),
                }
            )

        return {
            "analyzed_duration_sec": round(times_sec[-1] + dt_step, 3),
            "sample_count": len(times_sec),
            "mean_motion_score": round(float(np.mean(motion_arr)), 4),
            "dead_huddle_ratio": round(dead_huddle_ratio, 4),
            "active_play_windows": active_windows,
            "peak_action_windows": peak_windows,
            "auto_editor_available": auto_editor is not None,
            "auto_editor_version": getattr(auto_editor, "__version__", None),
        }

    def measure_itu_bs1770_loudness(
        self,
        audio_input: Union[str, Path, np.ndarray],
        sample_rate: int = 48000,
    ) -> Dict[str, Any]:
        """Measure precision ITU-R BS.1770-4 integrated LUFS, LRA & peak dBFS via ``pyloudnorm``."""
        waveform, sr = self._load_waveform(audio_input, default_sr=sample_rate)
        meter = pyln.Meter(sr)  # ITU-R BS.1770-4 K-weighted loudness meter
        integrated_lufs = float(meter.integrated_loudness(waveform))

        peak_lin = float(np.max(np.abs(waveform))) if waveform.size > 0 else 0.0
        sample_peak_dbfs = 20.0 * math.log10(max(peak_lin, 1e-12))

        # 2x oversampled True Peak approximation
        if waveform.shape[0] >= 32:
            mono_check = np.mean(waveform, axis=1) if waveform.ndim == 2 else waveform
            x_idx = np.arange(mono_check.shape[0], dtype=np.float64)
            x_up = np.linspace(0.0, float(mono_check.shape[0] - 1), mono_check.shape[0] * 2)
            tp_lin = max(peak_lin, float(np.max(np.abs(np.interp(x_up, x_idx, mono_check)))))
        else:
            tp_lin = peak_lin
        true_peak_dbfs = 20.0 * math.log10(max(tp_lin, 1e-12))

        # 3.0s sliding short-term loudness distribution for LRA estimate
        win_len = int(3.0 * sr)
        hop_len = int(1.0 * sr)
        st_lufs: List[float] = []
        if waveform.shape[0] >= win_len:
            for start in range(0, waveform.shape[0] - win_len + 1, hop_len):
                val = float(meter.integrated_loudness(waveform[start : start + win_len]))
                if math.isfinite(val) and val > -70.0:
                    st_lufs.append(val)
        lra_lu = (
            float(np.percentile(st_lufs, 95) - np.percentile(st_lufs, 10))
            if len(st_lufs) >= 2
            else 0.0
        )

        lufs_in_band = (
            abs(integrated_lufs - self.target_lufs) <= EBU_R128_TOLERANCE_LU
            if math.isfinite(integrated_lufs)
            else False
        )
        tp_compliant = true_peak_dbfs <= MAX_TRUE_PEAK_DBFS + 1e-6

        return {
            "sample_rate_hz": sr,
            "duration_sec": round(waveform.shape[0] / float(sr), 4),
            "integrated_lufs": round(integrated_lufs, 4) if math.isfinite(integrated_lufs) else -70.0,
            "loudness_range_lu": round(lra_lu, 4),
            "sample_peak_dbfs": round(sample_peak_dbfs, 4),
            "true_peak_dbfs": round(true_peak_dbfs, 4),
            "target_lufs": self.target_lufs,
            "ebu_r128_lufs_compliant": lufs_in_band,
            "true_peak_compliant": tp_compliant,
            "broadcast_compliant": bool(lufs_in_band and tp_compliant),
        }

    def audit_cue_vocal_uniformity(
        self,
        cue_audio_inputs: Sequence[Union[str, Path, np.ndarray]],
        sample_rate: int = 48000,
        max_lufs_std: float = MAX_INTER_CUE_LUFS_STD,
    ) -> Dict[str, Any]:
        """Verify inter-cue vocal loudness std dev ``< 0.40 LU`` across narration cues."""
        cue_lufs: List[float] = []
        for item in cue_audio_inputs:
            res = self.measure_itu_bs1770_loudness(item, sample_rate=sample_rate)
            if res["integrated_lufs"] > -65.0:
                cue_lufs.append(float(res["integrated_lufs"]))

        if not cue_lufs:
            raise ValueError("No valid non-silent audio cues provided for uniformity audit.")

        arr = np.asarray(cue_lufs, dtype=np.float64)
        std_lu = float(np.std(arr))
        mean_lufs = float(np.mean(arr))
        return {
            "cue_count": len(cue_lufs),
            "mean_cue_lufs": round(mean_lufs, 4),
            "inter_cue_lufs_std": round(std_lu, 5),
            "max_allowed_std_lu": float(max_lufs_std),
            "uniformity_compliant": bool(std_lu < float(max_lufs_std)),
            "cue_lufs_values": [round(v, 4) for v in cue_lufs],
        }

    @staticmethod
    def _load_waveform(
        audio_input: Union[str, Path, np.ndarray],
        default_sr: int = 48000,
    ) -> Tuple[np.ndarray, int]:
        """Load audio from NumPy array, WAV/FLAC/OGG via soundfile, or MP3/MP4 via FFmpeg pipe."""
        if isinstance(audio_input, np.ndarray):
            arr = np.asarray(audio_input, dtype=np.float64)
            return (arr, int(default_sr))

        p = Path(audio_input).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Audio file not found: {p}")

        try:
            data, sr = sf.read(str(p), dtype="float64", always_2d=True)
            return (data, int(sr))
        except Exception:
            # Decode compressed container (MP4/AAC/MP3) into memory via FFmpeg f64le pipe (0 temp files)
            cmd = [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(p),
                "-vn",
                "-ac",
                "2",
                "-ar",
                str(int(default_sr)),
                "-f",
                "f32le",
                "pipe:1",
            ]
            proc = subprocess.run(cmd, capture_output=True, check=True)
            pcm = np.frombuffer(proc.stdout, dtype=np.float32).astype(np.float64)
            if pcm.size % 2 == 0:
                pcm = pcm.reshape(-1, 2)
            return (pcm, int(default_sr))


# =============================================================================
# 6. END-TO-END SELF-TEST HARNESS (CLI: python -m src.sports_video_arsenal --self-test)
# =============================================================================


def run_self_test() -> Dict[str, Any]:
    """Run an end-to-end test of all 4 classes on ``chapter_01_footage.mp4`` inside ``test_tmp``."""
    _bootstrap_d_drive_and_vendor_paths()

    footage_path = _PROJECT_ROOT / "assets" / "footage" / "chapter_01_footage.mp4"
    if not footage_path.exists():
        # Fallback search across assets/footage
        candidates = sorted((_PROJECT_ROOT / "assets" / "footage").glob("*.mp4"))
        if not candidates:
            raise FileNotFoundError("No chapter footage MP4 found in D:\\NFL AI\\assets\\footage\\")
        footage_path = candidates[0]

    test_tmp_root = _PROJECT_ROOT / "test_tmp"
    test_tmp_root.mkdir(parents=True, exist_ok=True)
    scratch_dir = Path(tempfile.mkdtemp(prefix="arsenal_selftest_", dir=str(test_tmp_root)))

    try:
        arsenal_meta = bootstrap_sports_arsenal()
        for req_pkg in ("supervision", "scenedetect", "sports", "ffmpeg", "pyloudnorm"):
            info = arsenal_meta.get(req_pkg, {})
            if not info.get("loaded") or not str(info.get("path", "")).upper().startswith("D:\\"):
                raise AssertionError(
                    f"Required library {req_pkg!r} not loaded from D:\\: {info}"
                )

        # 1. Test ShotBoundaryAnalyzer on first 25s of chapter_01_footage.mp4
        shot_analyzer = ShotBoundaryAnalyzer(detector_mode="adaptive", downscale_factor=2)
        shots = shot_analyzer.detect_shots(footage_path, max_analyze_sec=25.0, score_visuals=True)
        assert len(shots) >= 1, "Expected >= 1 shot detected in chapter_01_footage.mp4"

        subclips = shot_analyzer.select_clean_action_subclips(
            footage_path,
            max_duration_sec=5.5,
            min_duration_sec=1.0,
            max_analyze_sec=25.0,
        )
        assert all(c.duration_sec <= 5.5 + 1e-6 and c.fair_use_compliant for c in subclips)

        # Verify programmatic silent safe-crop FFmpeg DAG compilation + render 1.5s test clip
        sample_cut_out = scratch_dir / "safe_crop_silent_subclip.mp4"
        ffmpeg_cmd = shot_analyzer.build_silent_safe_crop_ffmpeg_args(
            video_path=footage_path,
            output_path=sample_cut_out,
            start_sec=subclips[0].start_sec if subclips else 1.0,
            duration_sec=1.5,
        )
        assert "-an" in ffmpeg_cmd, "FFmpeg command must strip source broadcast audio (-an)"
        subprocess.run(ffmpeg_cmd, capture_output=True, check=True)
        assert sample_cut_out.exists() and sample_cut_out.stat().st_size > 1024

        # Grab a real 1080p frame from chapter_01_footage.mp4 for CV & Homography tests
        cap = cv2.VideoCapture(str(footage_path))
        cap.set(cv2.CAP_PROP_POS_MSEC, 3000.0)
        ok, raw_frame = cap.read()
        cap.release()
        assert ok and raw_frame is not None
        frame_1080p = cv2.resize(raw_frame, (CANVAS_WIDTH, CANVAS_HEIGHT), interpolation=cv2.INTER_LINEAR)

        # 2. Test FieldHomographyTransformer (4-point broadcast yardline quad -> All-22 & Voronoi)
        homography = FieldHomographyTransformer.from_yardline_quad(
            camera_quad_px=[
                [420.0, 260.0],
                [1500.0, 260.0],
                [1820.0, 860.0],
                [100.0, 860.0],
            ],
            yardline_left=35.0,
            yardline_right=65.0,
        )
        ne_cam_pts = np.array(
            [[680.0, 480.0], [740.0, 540.0], [820.0, 620.0], [610.0, 560.0], [900.0, 430.0]],
            dtype=np.float32,
        )
        atl_cam_pts = np.array(
            [[980.0, 470.0], [1040.0, 545.0], [1120.0, 610.0], [1220.0, 510.0], [950.0, 640.0]],
            dtype=np.float32,
        )
        all22_pts = homography.camera_to_all22_canvas(ne_cam_pts, clamp=True)
        assert np.all(all22_pts[:, 1] > 155.0) and np.all(all22_pts[:, 1] < 895.0)

        voronoi_frame, voronoi_meta = homography.render_voronoi_space_control(
            team_ne_camera_px=ne_cam_pts,
            team_atl_camera_px=atl_cam_pts,
        )
        assert voronoi_frame.shape == (CANVAS_HEIGHT, CANVAS_WIDTH, 3)
        assert abs(
            voronoi_meta["ne_space_control_pct"] + voronoi_meta["atl_space_control_pct"] - 100.0
        ) < 0.05
        voronoi_png = scratch_dir / "voronoi_all22_test.png"
        cv2.imwrite(str(voronoi_png), voronoi_frame)
        assert voronoi_png.exists()

        # 2b. Test V6 Live Yard-Line Hough + PnLCalib Homography H(t) & Perspective Ring Geometry
        live_h, live_h_meta = FieldHomographyTransformer.estimate_live_turf_homography(
            frame_1080p,
            yardline_center=55.0,
        )
        rx_p, ry_p, ang_p = live_h.compute_local_ring_geometry(
            foot_cx=920.0,
            foot_y=640.0,
            box_w=88.0,
            frame_h=CANVAS_HEIGHT,
            scale_x=1.0,
            homography_meta=live_h_meta,
        )
        assert rx_p >= 20.0 and ry_p >= 5.0 and -18.0 <= ang_p <= 18.0
        proj_yd = live_h.camera_to_field_yards(np.array([[920.0, 640.0]], dtype=np.float32))
        assert proj_yd.shape == (1, 2) and 0.0 <= float(proj_yd[0, 0]) <= NFL_FIELD_LENGTH_YARDS

        # 3. Test SupervisionBroadcastAnnotator + sv.ByteTrack across 6 sequential frames
        annotator = SupervisionBroadcastAnnotator(trace_length=24)
        byte_tracker = sv.ByteTrack(track_activation_threshold=0.50, frame_rate=30)
        base_boxes = np.array(
            [
                [650.0, 410.0, 710.0, 540.0],  # NE QB/WR (ball carrier)
                [790.0, 460.0, 850.0, 590.0],  # NE WR
                [960.0, 420.0, 1020.0, 555.0], # ATL CB
                [1090.0, 470.0, 1150.0, 605.0],# ATL S
            ],
            dtype=np.float32,
        )
        teams = np.array([0, 0, 1, 1], dtype=int)
        annotated_frame = frame_1080p
        first_ids: Optional[np.ndarray] = None
        for step in range(6):
            shifted = base_boxes.copy()
            shifted[:, [0, 2]] += step * 14.0
            shifted[:, [1, 3]] -= step * 4.0
            raw_dets = sv.Detections(
                xyxy=shifted,
                confidence=np.array([0.94, 0.89, 0.91, 0.87], dtype=np.float32),
                class_id=teams,
            )
            tracked_dets = byte_tracker.update_with_detections(raw_dets)
            assert len(tracked_dets) == 4 and tracked_dets.tracker_id is not None
            if first_ids is None:
                first_ids = tracked_dets.tracker_id.copy()
            else:
                assert np.array_equal(tracked_dets.tracker_id, first_ids), "ByteTrack IDs must remain locked!"
            annotated_frame = annotator.annotate_broadcast_frame(
                frame_bgr=frame_1080p,
                xyxy=tracked_dets.xyxy,
                team_ids=tracked_dets.class_id,
                tracker_ids=tracked_dets.tracker_id,
                ball_carrier_index=0,
                bezier_route_pts=[(680.0, 540.0), (760.0, 490.0), (860.0, 440.0), (960.0, 410.0)],
            )
        assert annotated_frame.shape == (CANVAS_HEIGHT, CANVAS_WIDTH, 3)
        assert float(np.mean(cv2.absdiff(annotated_frame, frame_1080p))) > 0.05
        annot_png = scratch_dir / "supervision_annotated_test.png"
        cv2.imwrite(str(annot_png), annotated_frame)
        assert annot_png.exists()

        # 4. Test ActionPacingAnalyzer + pyloudnorm ITU-R BS.1770-4 Metering
        pacing_analyzer = ActionPacingAnalyzer(sample_fps=5.0)
        pacing_report = pacing_analyzer.analyze_video_pacing(
            video_path=footage_path,
            max_window_sec=5.5,
            max_analyze_sec=20.0,
        )
        assert pacing_report["sample_count"] > 0
        assert all(w["duration_sec"] <= 5.5 + 1e-6 for w in pacing_report["peak_action_windows"])

        # Synthesize calibrated -16.0 LUFS 48kHz stereo test cues & verify BS.1770-4 compliance
        sr = 48000
        t_axis = np.arange(sr * 2, dtype=np.float64) / float(sr)
        raw_tone = 0.25 * np.sin(2.0 * np.pi * 220.0 * t_axis) + 0.12 * np.sin(
            2.0 * np.pi * 440.0 * t_axis
        )
        stereo_raw = np.column_stack([raw_tone, raw_tone])
        meter = pyln.Meter(sr)
        raw_lufs = meter.integrated_loudness(stereo_raw)
        calibrated = pyln.normalize.loudness(stereo_raw, raw_lufs, EBU_R128_TARGET_LUFS)

        wav_path = scratch_dir / "calibrated_ebu_r128.wav"
        sf.write(str(wav_path), calibrated, sr)
        loudness_report = pacing_analyzer.measure_itu_bs1770_loudness(wav_path, sample_rate=sr)
        assert loudness_report["broadcast_compliant"], f"Expected compliant LUFS: {loudness_report}"

        cue_2 = pyln.normalize.loudness(stereo_raw, raw_lufs, -16.08)
        cue_3 = pyln.normalize.loudness(stereo_raw, raw_lufs, -15.94)
        uniformity_report = pacing_analyzer.audit_cue_vocal_uniformity(
            [calibrated, cue_2, cue_3],
            sample_rate=sr,
        )
        assert uniformity_report["uniformity_compliant"], f"Uniformity failed: {uniformity_report}"

        return {
            "status": "PASS",
            "footage_tested": str(footage_path),
            "arsenal_loaded": arsenal_meta,
            "shots_detected": len(shots),
            "clean_subclips_selected": len(subclips),
            "voronoi_space_control": {
                "ne_pct": voronoi_meta["ne_space_control_pct"],
                "atl_pct": voronoi_meta["atl_space_control_pct"],
            },
            "live_hough_homography": {
                "theta_deg": live_h_meta["theta_deg"],
                "px_per_yard": live_h_meta["px_per_yard"],
                "ring_angle_deg": ang_p,
                "pnlcalib_euler_deg": live_h_meta["pnlcalib_euler_deg"],
            },
            "pacing_peak_windows": len(pacing_report["peak_action_windows"]),
            "bs1770_integrated_lufs": loudness_report["integrated_lufs"],
            "inter_cue_lufs_std": uniformity_report["inter_cue_lufs_std"],
        }
    finally:
        # Deterministically purge scratch directory inside test_tmp
        shutil.rmtree(scratch_dir, ignore_errors=True)
        gc.collect()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified NFL AI Sports Video Arsenal CLI & Self-Test."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run end-to-end verification of all 4 sports arsenal classes on chapter_01_footage.mp4.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        summary = run_self_test()
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
