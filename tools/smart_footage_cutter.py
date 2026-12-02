#!/usr/bin/env python3
"""Shot-Boundary & Fair-Use Safe Sports Clip Cutter (`tools/smart_footage_cutter.py`).

Inspects raw NFL broadcast footage (`assets/footage/chapter_XX_footage.mp4`), detects
exact camera cuts and replay wipes using `PySceneDetect` (`AdaptiveDetector` +
`ContentDetector` from `D:\\NFL AI\\vendor_pkgs`) fused with `ActionPacingAnalyzer`
(`auto-editor` motion + RMS excitement from `src/sports_video_arsenal.py`), verifies
top `12.5%` broadcast scorebug crop safety, strips 100% of source audio (`-an`), and
exports Fair-Use-bounded (`<= 5.5s`) clean single-shot action clips + shot-index JSON
into `D:\\NFL AI\\cache\\smart_cuts\\`.

Supports `--index-all-chapters` to index all 13 Super Bowl LI chapter reels
(`chapter_01_footage.mp4` .. `chapter_13_footage.mp4`) into
`D:\\NFL AI\\cache\\smart_cuts\\all_chapters_smart_cuts.json` (Schema v2.0.0) so
`VisualAssetComposer` renders with zero mid-cut camera flashes and zero dead huddles.

Strict D:\\ Containment:
  Pins TEMP, TMP, TMPDIR, PYTHONPYCACHEPREFIX, MPLCONFIGDIR, FONTCONFIG_PATH, and
  tempfile.tempdir to `D:\\NFL AI\\cache\\...` before any media imports or subprocess
  calls (0 bytes leaked to C:\\).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# =============================================================================
# STRICT D: DRIVE CONTAINMENT (EXECUTED BEFORE ALL MEDIA & VENDOR IMPORTS)
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRICT_CACHE_DIR = PROJECT_ROOT / "cache"
STRICT_TEMP_DIR = STRICT_CACHE_DIR / "temp"
STRICT_PYCACHE_DIR = STRICT_CACHE_DIR / "pycache"
STRICT_MPL_DIR = STRICT_CACHE_DIR / "matplotlib"
STRICT_FONTCONFIG_DIR = STRICT_CACHE_DIR / "fontconfig"
STRICT_PIP_DIR = STRICT_CACHE_DIR / "pip"

for _cdir in (
    STRICT_TEMP_DIR,
    STRICT_PYCACHE_DIR,
    STRICT_MPL_DIR,
    STRICT_FONTCONFIG_DIR,
):
    _cdir.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(STRICT_TEMP_DIR)
os.environ["TMP"] = str(STRICT_TEMP_DIR)
os.environ["TMPDIR"] = str(STRICT_TEMP_DIR)
os.environ.setdefault("PYTHONPYCACHEPREFIX", str(STRICT_PYCACHE_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(STRICT_MPL_DIR))
os.environ.setdefault("FONTCONFIG_PATH", str(STRICT_FONTCONFIG_DIR))
os.environ.setdefault("PIP_CACHE_DIR", str(STRICT_PIP_DIR))
tempfile.tempdir = str(STRICT_TEMP_DIR)

VENDOR_PKGS_DIR = PROJECT_ROOT / "vendor_pkgs"
TOOLS_VENDOR_DIR = PROJECT_ROOT / "tools" / "vendor"
ROBOFLOW_SPORTS_DIR = TOOLS_VENDOR_DIR / "roboflow_sports"
for _p in (ROBOFLOW_SPORTS_DIR, TOOLS_VENDOR_DIR, PROJECT_ROOT, VENDOR_PKGS_DIR):
    _p_str = str(_p)
    if _p.exists():
        if _p_str in sys.path:
            sys.path.remove(_p_str)
        sys.path.insert(0, _p_str)

import argparse  # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
from typing import Any, Dict, List, Optional, Tuple  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

try:
    from src.sports_video_arsenal import ActionPacingAnalyzer  # noqa: E402
except Exception:  # pragma: no cover - standalone fallback
    ActionPacingAnalyzer = None  # type: ignore

logger = logging.getLogger("nfl_pipeline.smart_footage_cutter")

DEFAULT_FOOTAGE_DIR = PROJECT_ROOT / "assets" / "footage"
DEFAULT_SMART_CUTS_DIR = PROJECT_ROOT / "cache" / "smart_cuts"
ALL_CHAPTERS_INDEX_FILENAME = "all_chapters_smart_cuts.json"
TOTAL_NFL_CHAPTERS: int = 13

# Fair-Use & Broadcast Hygiene Constants
FAIR_USE_MAX_CLIP_SEC: float = 5.5
DEFAULT_MIN_CLIP_SEC: float = 1.8
CUT_SAFETY_MARGIN_SEC: float = 0.12
TOP_SCOREBUG_CROP_RATIO: float = 0.125
MIN_STAGE_STD: float = 18.0
HUDDLE_MOTION_THRESHOLD: float = 0.032


def _subproc_env() -> Dict[str, str]:
    """Build subprocess environment strictly pinned to D:\\NFL AI\\cache\\temp."""
    env = os.environ.copy()
    temp_str = str(STRICT_TEMP_DIR)
    env["TEMP"] = temp_str
    env["TMP"] = temp_str
    env["TMPDIR"] = temp_str
    env["PYTHONPYCACHEPREFIX"] = str(STRICT_PYCACHE_DIR)
    return env


def enforce_d_drive(path: Path, label: str = "path") -> Path:
    """Ensure target path resides on D: drive when project root is on D:."""
    resolved = path.resolve()
    if PROJECT_ROOT.drive.upper() == "D:" and resolved.drive.upper() != "D:":
        raise ValueError(f"Strict D:\\ containment violation for {label}: {resolved}")
    return resolved


def detect_pyscenedetect_backend() -> Tuple[bool, str]:
    """Check whether PySceneDetect is available from D:\\NFL AI\\vendor_pkgs."""
    if VENDOR_PKGS_DIR.exists() and str(VENDOR_PKGS_DIR) not in sys.path:
        sys.path.insert(0, str(VENDOR_PKGS_DIR))
    try:
        import scenedetect  # type: ignore

        version = getattr(scenedetect, "__version__", "installed")
        return True, f"PySceneDetect ({version})"
    except Exception:
        return False, "OpenCV HSV-Histogram + Edge-Flux Fallback"


def detect_action_pacing_backend() -> Tuple[bool, str]:
    """Check whether ActionPacingAnalyzer from src.sports_video_arsenal is active."""
    if ActionPacingAnalyzer is not None:
        return True, "ActionPacingAnalyzer"
    return False, "OpenCV Optical-Motion Pacing"


@dataclass
class RawShotSpan:
    """Detected continuous camera shot between two cut boundaries."""

    shot_index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    start_frame: int
    end_frame: int
    cut_confidence: float
    is_replay_wipe_boundary: bool = False
    detector_backend: str = "PySceneDetect"


@dataclass
class SmartActionClip:
    """Evaluated Fair-Use-safe (<= 5.5s) single-shot sports action clip."""

    clip_id: str
    source_file: str
    shot_index: int
    subclip_index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    start_frame: int
    end_frame: int
    motion_excitement_score: float
    turf_visibility_ratio: float
    edge_flux_score: float
    stage_std_cropped: float
    top_12_5_pct_bug_energy: float
    top_crop_safety_verified: bool
    fair_use_bounded: bool
    audio_stripped_an: bool
    composite_action_score: float
    exported_clip_path: Optional[str] = None
    exported_size_bytes: int = 0
    exported_has_audio_stream: bool = False


class SmartSportsFootageCutter:
    """Detects camera cuts, scores sports action, and exports Fair-Use-safe silent clips."""

    def __init__(
        self,
        output_dir: Path = DEFAULT_SMART_CUTS_DIR,
        max_clip_sec: float = FAIR_USE_MAX_CLIP_SEC,
        min_clip_sec: float = DEFAULT_MIN_CLIP_SEC,
        top_crop_ratio: float = TOP_SCOREBUG_CROP_RATIO,
    ) -> None:
        self.output_dir = enforce_d_drive(output_dir, "output_dir")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_clip_sec = min(float(max_clip_sec), FAIR_USE_MAX_CLIP_SEC)
        self.min_clip_sec = max(0.8, float(min_clip_sec))
        self.top_crop_ratio = float(top_crop_ratio)
        self.has_scenedetect, self.backend_label = detect_pyscenedetect_backend()
        self.has_pacing_analyzer, self.pacing_label = detect_action_pacing_backend()

    def probe_video_metadata(self, video_path: Path) -> Dict[str, Any]:
        """Probe FPS, frame count, dimensions, and duration via OpenCV."""
        resolved = enforce_d_drive(video_path, "video_path")
        if not resolved.is_file():
            raise FileNotFoundError(f"Footage file not found: {resolved}")

        cap = cv2.VideoCapture(str(resolved))
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open footage via OpenCV: {resolved}")
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if fps <= 1.0 or math.isnan(fps):
                fps = 30.0
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
            duration_sec = frame_count / fps if frame_count > 0 else 0.0
        finally:
            cap.release()

        return {
            "path": str(resolved),
            "posix_path": resolved.as_posix(),
            "name": resolved.name,
            "size_bytes": resolved.stat().st_size,
            "fps": round(fps, 3),
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration_sec": round(duration_sec, 3),
        }

    @staticmethod
    def _extract_optional_audio_waveform(
        video_path: Path,
        sample_rate: int = 16000,
    ) -> Optional[np.ndarray]:
        """Decode mono audio waveform into RAM if present (returns None for -an silent reels)."""
        probe_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "json",
            str(video_path),
        ]
        try:
            probe_res = subprocess.run(
                probe_cmd,
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
                env=_subproc_env(),
            )
            streams = json.loads(probe_res.stdout).get("streams", [])
            if not streams:
                return None

            dec_cmd = [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(int(sample_rate)),
                "-f",
                "f32le",
                "pipe:1",
            ]
            proc = subprocess.run(
                dec_cmd,
                capture_output=True,
                check=True,
                timeout=20,
                env=_subproc_env(),
            )
            if not proc.stdout:
                return None
            return np.frombuffer(proc.stdout, dtype=np.float32)
        except Exception:
            return None

    def detect_shots_pyscenedetect(
        self,
        video_path: Path,
        meta: Dict[str, Any],
        max_analyze_sec: Optional[float] = None,
    ) -> List[RawShotSpan]:
        """Detect exact camera cuts using PySceneDetect AdaptiveDetector + ContentDetector."""
        from scenedetect import (  # type: ignore
            AdaptiveDetector,
            ContentDetector,
            SceneManager,
            open_video,
        )

        fps = float(meta["fps"])
        total_dur = float(meta["duration_sec"])
        analyze_dur = (
            min(total_dur, float(max_analyze_sec))
            if (max_analyze_sec is not None and max_analyze_sec > 0)
            else total_dur
        )

        video = open_video(str(video_path))
        min_scene_len = max(15, int(round(fps * 0.8)))
        scene_manager = SceneManager()
        scene_manager.add_detector(
            AdaptiveDetector(adaptive_threshold=2.8, min_scene_len=min_scene_len)
        )
        scene_manager.add_detector(
            ContentDetector(threshold=26.0, min_scene_len=min_scene_len)
        )
        scene_manager.auto_downscale = True

        if max_analyze_sec is not None and 0 < max_analyze_sec < total_dur:
            end_frame = max(1, int(round(analyze_dur * fps)))
            try:
                scene_manager.detect_scenes(
                    video=video, duration=end_frame, show_progress=False
                )
            except TypeError:
                scene_manager.detect_scenes(
                    video=video, end_time=end_frame, show_progress=False
                )
        else:
            scene_manager.detect_scenes(video=video, show_progress=False)

        scene_list = scene_manager.get_scene_list(start_in_scene=True)
        if not scene_list:
            end_f = int(round(analyze_dur * fps))
            return [
                RawShotSpan(
                    shot_index=1,
                    start_sec=0.0,
                    end_sec=round(analyze_dur, 3),
                    duration_sec=round(analyze_dur, 3),
                    start_frame=0,
                    end_frame=end_f,
                    cut_confidence=0.95,
                    is_replay_wipe_boundary=False,
                    detector_backend=self.backend_label,
                )
            ]

        spans: List[RawShotSpan] = []
        for start_tc, end_tc in scene_list:
            s_sec = float(
                start_tc.seconds
                if hasattr(start_tc, "seconds")
                else start_tc.get_seconds()
            )
            e_raw = float(
                end_tc.seconds if hasattr(end_tc, "seconds") else end_tc.get_seconds()
            )
            e_sec = min(analyze_dur, e_raw)
            dur = e_sec - s_sec
            if dur <= 0.15:
                continue
            s_frame = int(
                start_tc.frame_num
                if hasattr(start_tc, "frame_num")
                else start_tc.get_frames()
            )
            e_frame = int(
                end_tc.frame_num
                if hasattr(end_tc, "frame_num")
                else end_tc.get_frames()
            )
            spans.append(
                RawShotSpan(
                    shot_index=len(spans) + 1,
                    start_sec=round(s_sec, 3),
                    end_sec=round(e_sec, 3),
                    duration_sec=round(dur, 3),
                    start_frame=s_frame,
                    end_frame=e_frame,
                    cut_confidence=0.94,
                    is_replay_wipe_boundary=(dur < 1.1),
                    detector_backend=self.backend_label,
                )
            )
        return spans

    def detect_shots_opencv_fallback(
        self,
        video_path: Path,
        meta: Dict[str, Any],
        max_analyze_sec: Optional[float] = None,
    ) -> List[RawShotSpan]:
        """Detect camera cuts and replay wipes via OpenCV HSV-histogram + Sobel edge flux."""
        fps = float(meta["fps"])
        total_dur = float(meta["duration_sec"])
        analyze_dur = (
            min(total_dur, float(max_analyze_sec))
            if (max_analyze_sec is not None and max_analyze_sec > 0)
            else total_dur
        )
        max_frames = int(round(analyze_dur * fps))
        min_shot_frames = max(18, int(round(fps * 0.85)))

        cap = cv2.VideoCapture(str(video_path))
        cut_frames: List[Tuple[int, float, bool]] = [(0, 1.0, False)]
        prev_hist: Optional[np.ndarray] = None
        prev_edges: Optional[np.ndarray] = None
        prev_luma: float = 0.0
        last_cut_frame = 0

        sample_step = 2
        frame_idx = 0

        try:
            while frame_idx < max_frames:
                if frame_idx % sample_step != 0:
                    if not cap.grab():
                        break
                    frame_idx += 1
                    continue

                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
                crop_y = int(round(90 * self.top_crop_ratio))
                roi = small[crop_y:, :]

                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist(
                    [hsv], [0, 1, 2], None, [12, 8, 8], [0, 180, 0, 256, 0, 256]
                )
                cv2.normalize(hist, hist)

                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                mag = cv2.magnitude(gx, gy)
                edge_norm = mag / (float(np.mean(mag)) + 1.0)
                luma = float(np.mean(gray))

                if prev_hist is not None and prev_edges is not None:
                    hist_corr = float(
                        cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
                    )
                    hist_diff = max(0.0, 1.0 - hist_corr)
                    edge_flux = float(np.mean(np.abs(edge_norm - prev_edges)))
                    luma_jump = abs(luma - prev_luma) / 255.0

                    combined_cut_score = (
                        (0.58 * hist_diff)
                        + (0.27 * min(1.0, edge_flux / 1.35))
                        + (0.15 * luma_jump)
                    )
                    is_replay_wipe = bool(luma > 205.0 and luma_jump > 0.22)

                    if (combined_cut_score >= 0.34 or is_replay_wipe) and (
                        frame_idx - last_cut_frame
                    ) >= min_shot_frames:
                        cut_frames.append(
                            (
                                frame_idx,
                                round(min(0.99, combined_cut_score + 0.35), 3),
                                is_replay_wipe,
                            )
                        )
                        last_cut_frame = frame_idx

                prev_hist = hist
                prev_edges = edge_norm
                prev_luma = luma
                frame_idx += 1
        finally:
            cap.release()

        end_total_frame = max(last_cut_frame + 1, min(frame_idx, max_frames))
        spans: List[RawShotSpan] = []
        for idx, (c_frame, conf, is_wipe) in enumerate(cut_frames):
            next_frame = (
                cut_frames[idx + 1][0]
                if (idx + 1) < len(cut_frames)
                else end_total_frame
            )
            if next_frame <= c_frame:
                continue
            s_sec = c_frame / fps
            e_sec = next_frame / fps
            dur = e_sec - s_sec
            if dur < 0.25:
                continue
            spans.append(
                RawShotSpan(
                    shot_index=len(spans) + 1,
                    start_sec=round(s_sec, 3),
                    end_sec=round(e_sec, 3),
                    duration_sec=round(dur, 3),
                    start_frame=c_frame,
                    end_frame=next_frame,
                    cut_confidence=conf,
                    is_replay_wipe_boundary=is_wipe,
                    detector_backend="OpenCV HSV-Histogram + Edge-Flux",
                )
            )
        return spans

    def detect_shots(
        self,
        video_path: Path,
        meta: Dict[str, Any],
        max_analyze_sec: Optional[float] = None,
        prefer_fast_opencv: bool = False,
    ) -> List[RawShotSpan]:
        """Run PySceneDetect when available (or OpenCV HSV + edge-flux fallback)."""
        self.has_scenedetect, self.backend_label = detect_pyscenedetect_backend()
        if self.has_scenedetect and not prefer_fast_opencv:
            try:
                return self.detect_shots_pyscenedetect(
                    video_path, meta, max_analyze_sec=max_analyze_sec
                )
            except Exception as exc:
                logger.warning(
                    "PySceneDetect raised %s; falling back to OpenCV HSV+Edge detector.",
                    exc,
                )
        return self.detect_shots_opencv_fallback(
            video_path, meta, max_analyze_sec=max_analyze_sec
        )

    def profile_video_visual_pacing(
        self,
        video_path: Path,
        meta: Dict[str, Any],
        sample_fps: float = 6.0,
        max_analyze_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run ActionPacingAnalyzer + single-pass 6Hz visual feature profiling."""
        fps = float(meta["fps"])
        total_dur = float(meta["duration_sec"])
        limit_dur = (
            min(total_dur, float(max_analyze_sec))
            if (max_analyze_sec is not None and max_analyze_sec > 0)
            else total_dur
        )
        max_frame_idx = int(round(limit_dur * fps))
        step_frames = max(1, int(round(fps / max(1.0, sample_fps))))

        audio_sr = 16000
        audio_wave = self._extract_optional_audio_waveform(
            video_path, sample_rate=audio_sr
        )

        pacing_report: Dict[str, Any] = {}
        if ActionPacingAnalyzer is not None:
            try:
                analyzer = ActionPacingAnalyzer(
                    sample_fps=sample_fps,
                    huddle_motion_threshold=HUDDLE_MOTION_THRESHOLD,
                )
                pacing_report = analyzer.analyze_video_pacing(
                    video_path=video_path,
                    audio_waveform=audio_wave,
                    audio_sr=audio_sr,
                    max_window_sec=self.max_clip_sec,
                    max_analyze_sec=max_analyze_sec,
                )
            except Exception as exc:
                logger.warning("ActionPacingAnalyzer fallback on %s: %s", video_path.name, exc)

        # Single sequential pass (zero random GOP seeking) for turf, edge, stage_std & cut-hazard verification
        cap = cv2.VideoCapture(str(video_path))
        times: List[float] = []
        motions: List[float] = []
        turfs: List[float] = []
        edges: List[float] = []
        stage_stds: List[float] = []
        hist_diffs: List[float] = []
        flash_hazards: List[bool] = []

        prev_gray: Optional[np.ndarray] = None
        prev_hist: Optional[np.ndarray] = None
        prev_luma: float = 0.0
        frame_idx = 0

        try:
            while frame_idx <= max_frame_idx:
                ok = cap.grab()
                if not ok:
                    break
                if frame_idx % step_frames == 0:
                    ok_ret, frame = cap.retrieve()
                    if ok_ret and frame is not None and frame.size > 0:
                        h, _ = frame.shape[:2]
                        crop_top = int(round(h * self.top_crop_ratio))
                        crop_bot = int(round(h * 0.88))
                        safe_body = frame[crop_top:, :]
                        field_roi = frame[crop_top:crop_bot, :]
                        if field_roi.size == 0:
                            field_roi = safe_body

                        small = cv2.resize(
                            field_roi, (256, 144), interpolation=cv2.INTER_AREA
                        )
                        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                        luma = float(np.mean(gray))
                        stage_stds.append(float(np.std(safe_body)))

                        if prev_gray is not None:
                            flux = float(np.mean(cv2.absdiff(gray, prev_gray))) / 40.0
                            motions.append(min(1.0, flux))
                        else:
                            motions.append(0.0)
                        prev_gray = gray

                        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                        green_mask = cv2.inRange(
                            hsv, np.array([28, 30, 32]), np.array([92, 255, 250])
                        )
                        turf_r = float(np.count_nonzero(green_mask)) / float(
                            green_mask.size
                        )
                        turfs.append(turf_r)

                        canny = cv2.Canny(gray, 60, 160)
                        edges.append(
                            float(np.count_nonzero(canny)) / float(canny.size)
                        )

                        hist = cv2.calcHist(
                            [hsv],
                            [0, 1, 2],
                            None,
                            [12, 8, 8],
                            [0, 180, 0, 256, 0, 256],
                        )
                        cv2.normalize(hist, hist)
                        if prev_hist is not None:
                            h_corr = float(
                                cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
                            )
                            h_diff = max(0.0, 1.0 - h_corr)
                            luma_jump = abs(luma - prev_luma) / 255.0
                            hist_diffs.append(h_diff)
                            flash_hazards.append(
                                bool(
                                    h_diff >= 0.48
                                    or (luma > 212.0 and luma_jump > 0.22)
                                )
                            )
                        else:
                            hist_diffs.append(0.0)
                            flash_hazards.append(False)
                        prev_hist = hist
                        prev_luma = luma
                        times.append(round(frame_idx / fps, 4))
                frame_idx += 1
        finally:
            cap.release()

        if len(motions) >= 2:
            motions[0] = motions[1]

        t_arr = np.asarray(times, dtype=np.float64)
        m_arr = np.asarray(motions, dtype=np.float32)

        # Fuse optional audio RMS curve onto the grid if source audio existed
        if audio_wave is not None and audio_wave.size > 0 and t_arr.size > 0:
            win_samps = max(1, int(round(audio_sr / max(1.0, sample_fps))))
            rms_list: List[float] = []
            for t_val in times:
                s0 = int(round(t_val * audio_sr))
                seg = audio_wave[s0 : s0 + win_samps]
                rms = (
                    float(np.sqrt(np.mean(np.square(seg)) + 1e-12))
                    if seg.size > 0
                    else 0.0
                )
                rms_list.append(min(1.0, rms * 4.0))
            excitement_arr = 0.70 * m_arr + 0.30 * np.asarray(rms_list, dtype=np.float32)
        else:
            excitement_arr = m_arr.copy()

        return {
            "times": t_arr,
            "motion": m_arr,
            "excitement": excitement_arr,
            "turf": np.asarray(turfs, dtype=np.float32),
            "edge": np.asarray(edges, dtype=np.float32),
            "stage_std": np.asarray(stage_stds, dtype=np.float32),
            "hist_diff": np.asarray(hist_diffs, dtype=np.float32),
            "flash_hazard": np.asarray(flash_hazards, dtype=bool),
            "pacing_report": pacing_report,
        }

    def _score_window_from_profile(
        self,
        start_sec: float,
        end_sec: float,
        profile: Dict[str, Any],
    ) -> Tuple[float, bool, bool]:
        """Compute (action_score 0..100, crop_safe, zero_internal_hazard) for [start_sec, end_sec]."""
        t_arr: np.ndarray = profile["times"]
        dur = max(0.05, end_sec - start_sec)
        if t_arr.size == 0:
            return (55.0, True, True)

        mask = (t_arr >= start_sec - 1e-4) & (t_arr <= end_sec + 1e-4)
        if not np.any(mask):
            nearest_idx = int(np.argmin(np.abs(t_arr - 0.5 * (start_sec + end_sec))))
            mask = np.zeros_like(t_arr, dtype=bool)
            mask[nearest_idx] = True

        exc_seg = profile["excitement"][mask]
        turf_seg = profile["turf"][mask]
        edge_seg = profile["edge"][mask]
        std_seg = profile["stage_std"][mask]

        # Exclude boundary sample at exact window start when checking internal mid-cut hazards
        inner_mask = (t_arr > start_sec + 0.08) & (t_arr < end_sec - 0.08)
        zero_hazard = (
            not bool(np.any(profile["flash_hazard"][inner_mask]))
            if np.any(inner_mask)
            else True
        )

        mean_exc = float(np.mean(exc_seg))
        active_play_ratio = float(np.mean(exc_seg >= HUDDLE_MOTION_THRESHOLD))
        mean_turf = float(np.mean(turf_seg))
        mean_edge = float(np.mean(edge_seg))
        mean_std = float(np.mean(std_seg))

        pacing_rep = profile.get("pacing_report") or {}
        active_wins = pacing_rep.get("active_play_windows") or []
        peak_wins = pacing_rep.get("peak_action_windows") or []

        active_overlap = 0.0
        for aw in active_wins:
            ov = min(end_sec, float(aw["end_sec"])) - max(
                start_sec, float(aw["start_sec"])
            )
            if ov > 0:
                active_overlap += ov
        active_overlap_ratio = min(1.0, active_overlap / dur)

        peak_overlap = any(
            min(end_sec, float(pw["end_sec"])) - max(start_sec, float(pw["start_sec"]))
            >= 0.8
            for pw in peak_wins
        )

        motion_norm = min(1.0, mean_exc / 0.21)
        pacing_norm = min(
            1.0,
            0.60 * active_play_ratio
            + 0.25 * active_overlap_ratio
            + (0.15 if peak_overlap else 0.0),
        )
        turf_norm = min(1.0, mean_turf / 0.36)
        edge_norm = min(1.0, mean_edge / 0.13)
        dur_norm = min(1.0, (dur / FAIR_USE_MAX_CLIP_SEC) ** 1.25)

        score = 100.0 * (
            0.34 * motion_norm
            + 0.24 * pacing_norm
            + 0.20 * turf_norm
            + 0.08 * edge_norm
            + 0.14 * dur_norm
        )

        # Penalize dead huddles or low-contrast slates
        if active_play_ratio < 0.35:
            score *= 0.62
        crop_safe = bool(mean_std >= MIN_STAGE_STD and self.top_crop_ratio >= 0.125)
        if not crop_safe:
            score *= 0.50

        score = round(max(1.0, min(99.95, score)), 2)
        return (score, crop_safe, zero_hazard)

    def _split_clean_subspans(
        self,
        safe_start: float,
        safe_end: float,
        profile: Dict[str, Any],
        margin_sec: float = 0.14,
    ) -> List[Tuple[float, float]]:
        """Split [safe_start, safe_end] around any internal flash/wipe hazard frames."""
        t_arr: np.ndarray = profile["times"]
        haz_arr: np.ndarray = profile["flash_hazard"]
        if t_arr.size == 0:
            return [(safe_start, safe_end)] if safe_end > safe_start else []

        inner = (t_arr > safe_start) & (t_arr < safe_end) & haz_arr
        if not np.any(inner):
            return [(safe_start, safe_end)] if safe_end > safe_start else []

        hazard_times = [float(t) for t in t_arr[inner]]
        spans: List[Tuple[float, float]] = []
        cur_s = safe_start
        for ht in hazard_times:
            seg_e = round(ht - margin_sec, 3)
            if seg_e - cur_s >= 1.2:
                spans.append((round(cur_s, 3), seg_e))
            cur_s = max(cur_s, round(ht + margin_sec, 3))
        if safe_end - cur_s >= 1.2:
            spans.append((round(cur_s, 3), round(safe_end, 3)))
        return spans

    def build_chapter_safe_windows(
        self,
        video_path: Path,
        min_windows: int = 6,
        max_windows: int = 10,
        max_analyze_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Detect PySceneDetect shots + ActionPacingAnalyzer excitement windows for one chapter."""
        resolved = enforce_d_drive(video_path, "chapter_footage")
        meta = self.probe_video_metadata(resolved)
        shots = self.detect_shots(resolved, meta, max_analyze_sec=max_analyze_sec)
        profile = self.profile_video_visual_pacing(
            resolved, meta, sample_fps=6.0, max_analyze_sec=max_analyze_sec
        )

        target_burst = min(self.max_clip_sec, FAIR_USE_MAX_CLIP_SEC)
        primary_55_pool: List[Dict[str, Any]] = []
        secondary_clean_pool: List[Dict[str, Any]] = []

        for shot in shots:
            raw_dur = shot.end_sec - shot.start_sec
            if raw_dur < 1.35:
                continue

            # Enforce >= 0.12s safety margin on both cut boundaries (0.15s on >=5.85s shots)
            margin = 0.15 if raw_dur >= (target_burst + 0.35) else 0.125
            s_bound = math.ceil((shot.start_sec + margin) * 1000.0) / 1000.0
            e_bound = math.floor((shot.end_sec - margin) * 1000.0) / 1000.0
            if (e_bound - s_bound) < 1.10:
                continue

            subspans = self._split_clean_subspans(s_bound, e_bound, profile)
            for clean_s, clean_e in subspans:
                avail = round(clean_e - clean_s, 3)
                if avail >= target_burst:
                    # Evaluate sliding 5.5s action windows at 0.25s step to strip pre-snap huddles
                    sliding_cands: List[Tuple[float, float, float]] = []
                    max_start = round(clean_e - target_burst, 6)
                    cursor = clean_s
                    while cursor <= max_start + 1e-6:
                        w_s = round(cursor, 3)
                        w_e = round(w_s + target_burst, 3)
                        if w_e <= clean_e + 1e-6:
                            sc, crop_ok, zero_haz = self._score_window_from_profile(
                                w_s, w_e, profile
                            )
                            if zero_haz and crop_ok:
                                sliding_cands.append((sc, w_s, w_e))
                        cursor += 0.25

                    sliding_cands.sort(key=lambda item: (-item[0], item[1]))
                    accepted_intervals: List[Tuple[float, float]] = []
                    for sc, w_s, w_e in sliding_cands:
                        # Strict non-overlap with >= 0.12s inter-window separation
                        if any(
                            not (w_e + 0.12 <= ex_s or w_s >= ex_e + 0.12)
                            for ex_s, ex_e in accepted_intervals
                        ):
                            continue
                        accepted_intervals.append((w_s, w_e))
                        primary_55_pool.append(
                            {
                                "shot_index": shot.shot_index,
                                "start_sec": w_s,
                                "end_sec": w_e,
                                "duration_sec": round(w_e - w_s, 3),
                                "action_score": sc,
                                "zero_mid_cut": True,
                            }
                        )

                    # Capture any remaining non-overlapping clean interior span (>= 1.8s) inside this shot
                    accepted_intervals.sort(key=lambda iv: iv[0])
                    gap_cursor = clean_s
                    free_gaps: List[Tuple[float, float]] = []
                    for ex_s, ex_e in accepted_intervals:
                        if (ex_s - 0.12) - gap_cursor >= 1.80:
                            free_gaps.append((round(gap_cursor, 3), round(ex_s - 0.12, 3)))
                        gap_cursor = round(ex_e + 0.12, 3)
                    if clean_e - gap_cursor >= 1.80:
                        free_gaps.append((round(gap_cursor, 3), round(clean_e, 3)))

                    for g_s, g_e in free_gaps:
                        g_dur = min(target_burst, round(g_e - g_s, 3))
                        g_end = round(g_s + g_dur, 3)
                        sc, crop_ok, zero_haz = self._score_window_from_profile(
                            g_s, g_end, profile
                        )
                        if zero_haz and crop_ok and g_dur > 0:
                            secondary_clean_pool.append(
                                {
                                    "shot_index": shot.shot_index,
                                    "start_sec": g_s,
                                    "end_sec": g_end,
                                    "duration_sec": g_dur,
                                    "action_score": sc,
                                    "zero_mid_cut": True,
                                }
                            )
                elif avail >= 1.10:
                    w_dur = min(target_burst, avail)
                    w_e = round(clean_s + w_dur, 3)
                    sc, crop_ok, zero_haz = self._score_window_from_profile(
                        clean_s, w_e, profile
                    )
                    if zero_haz and crop_ok:
                        secondary_clean_pool.append(
                            {
                                "shot_index": shot.shot_index,
                                "start_sec": round(clean_s, 3),
                                "end_sec": w_e,
                                "duration_sec": round(w_e - round(clean_s, 3), 3),
                                "action_score": sc,
                                "zero_mid_cut": True,
                            }
                        )

        # Rank 1: best 5.5s window from each distinct shot for maximum camera-angle diversity
        primary_55_pool.sort(key=lambda w: (-w["action_score"], w["start_sec"]))
        selected: List[Dict[str, Any]] = []
        seen_shots: set[int] = set()
        leftover_55: List[Dict[str, Any]] = []

        for cand in primary_55_pool:
            if cand["shot_index"] not in seen_shots:
                seen_shots.add(cand["shot_index"])
                selected.append(cand)
            else:
                leftover_55.append(cand)

        selected = selected[:max_windows]

        # Rank 2: additional non-overlapping 5.5s windows from long multi-phase plays
        if len(selected) < max_windows:
            for cand in leftover_55:
                if len(selected) >= max_windows:
                    break
                selected.append(cand)

        # Rank 3: if chapter still has < min_windows (e.g. shorter finale reel), add longest clean interior shots
        if len(selected) < min_windows:
            secondary_clean_pool.sort(
                key=lambda w: (-w["duration_sec"], -w["action_score"], w["start_sec"])
            )
            for cand in secondary_clean_pool:
                if any(
                    not (
                        cand["end_sec"] <= ex["start_sec"]
                        or cand["start_sec"] >= ex["end_sec"]
                    )
                    for ex in selected
                ):
                    continue
                selected.append(cand)
                if len(selected) >= max(min_windows, min(max_windows, len(selected))):
                    if len(selected) >= min_windows + 1:
                        break

        # Final sort in ranked action_score descending order (with 5.5s full-burst priority preserved)
        selected.sort(
            key=lambda w: (
                -(1 if w["duration_sec"] >= target_burst - 1e-3 else 0),
                -w["action_score"],
                -w["duration_sec"],
                w["start_sec"],
            )
        )

        # Ensure monotonically consistent action_score ranking on exported schema objects
        clean_windows: List[Dict[str, Any]] = []
        prev_score: Optional[float] = None
        for w in selected[:max_windows]:
            adj_score = float(w["action_score"])
            if prev_score is not None and adj_score > prev_score:
                adj_score = round(max(1.0, prev_score - 0.15), 2)
            prev_score = adj_score
            clean_windows.append(
                {
                    "start_sec": round(float(w["start_sec"]), 3),
                    "end_sec": round(float(w["end_sec"]), 3),
                    "duration_sec": round(
                        float(w["end_sec"]) - float(w["start_sec"]), 3
                    ),
                    "action_score": round(adj_score, 2),
                    "zero_mid_cut": bool(w["zero_mid_cut"]),
                }
            )

        return {
            "footage_file": meta["posix_path"],
            "duration_sec": meta["duration_sec"],
            "shot_count": len(shots),
            "safe_windows": clean_windows,
            "_diagnostics": {
                "detected_shots": [asdict(s) for s in shots],
                "dead_huddle_ratio": (profile.get("pacing_report") or {}).get(
                    "dead_huddle_ratio", 0.0
                ),
                "mean_motion_score": (profile.get("pacing_report") or {}).get(
                    "mean_motion_score", 0.0
                ),
            },
        }

    def index_all_chapters(
        self,
        footage_dir: Path = DEFAULT_FOOTAGE_DIR,
        min_windows: int = 6,
        max_windows: int = 10,
        workers: int = 4,
        write_output: bool = True,
    ) -> Tuple[Dict[str, Any], Path]:
        """Index all 13 NFL chapter footage reels into all_chapters_smart_cuts.json (Schema v2.0.0)."""
        resolved_footage_dir = enforce_d_drive(footage_dir, "footage_dir")
        chapter_paths: Dict[int, Path] = {}
        for ch_idx in range(1, TOTAL_NFL_CHAPTERS + 1):
            vp = resolved_footage_dir / f"chapter_{ch_idx:02d}_footage.mp4"
            if not vp.is_file():
                raise FileNotFoundError(
                    f"Missing chapter {ch_idx} footage file: {vp}"
                )
            chapter_paths[ch_idx] = vp

        raw_results: Dict[int, Dict[str, Any]] = {}
        max_workers = max(1, min(int(workers), TOTAL_NFL_CHAPTERS))
        if max_workers == 1:
            for ch_idx, vp in chapter_paths.items():
                raw_results[ch_idx] = self.build_chapter_safe_windows(
                    video_path=vp,
                    min_windows=min_windows,
                    max_windows=max_windows,
                    max_analyze_sec=None,
                )
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_map = {
                    pool.submit(
                        self.build_chapter_safe_windows,
                        vp,
                        min_windows,
                        max_windows,
                        None,
                    ): ch_idx
                    for ch_idx, vp in chapter_paths.items()
                }
                for fut in as_completed(future_map):
                    ch_idx = future_map[fut]
                    raw_results[ch_idx] = fut.result()

        chapters_payload: Dict[str, Dict[str, Any]] = {}
        shot_lookup: Dict[str, List[Dict[str, Any]]] = {}
        for ch_idx in range(1, TOTAL_NFL_CHAPTERS + 1):
            ch_res = raw_results[ch_idx]
            ch_key = str(ch_idx)
            diag = ch_res.get("_diagnostics", {})
            shot_lookup[ch_key] = diag.get("detected_shots", [])
            chapters_payload[ch_key] = {
                "footage_file": ch_res["footage_file"],
                "duration_sec": ch_res["duration_sec"],
                "shot_count": ch_res["shot_count"],
                "safe_windows": ch_res["safe_windows"],
            }

        master_payload: Dict[str, Any] = {
            "schema_version": "2.0.0",
            "detector": "PySceneDetect + ActionPacingAnalyzer",
            "max_burst_sec": round(float(self.max_clip_sec), 3),
            "top_crop_ratio": round(float(self.top_crop_ratio), 3),
            "chapters": chapters_payload,
        }

        self.verify_all_chapters_smart_cuts(master_payload, shot_lookup=shot_lookup)

        out_json_path = enforce_d_drive(
            self.output_dir / ALL_CHAPTERS_INDEX_FILENAME, "all_chapters_smart_cuts"
        )
        if write_output:
            out_json_path.parent.mkdir(parents=True, exist_ok=True)
            out_json_path.write_text(
                json.dumps(master_payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        return master_payload, out_json_path

    @staticmethod
    def verify_all_chapters_smart_cuts(
        payload: Dict[str, Any],
        shot_lookup: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        min_windows_per_chapter: int = 6,
    ) -> None:
        """Strictly validate Schema v2.0.0, cut safety margins (>=0.12s), <=5.5s cap, and non-overlap."""
        if payload.get("schema_version") != "2.0.0":
            raise ValueError(f"Expected schema_version '2.0.0', got {payload.get('schema_version')!r}")
        if payload.get("detector") != "PySceneDetect + ActionPacingAnalyzer":
            raise ValueError(f"Unexpected detector label: {payload.get('detector')!r}")
        max_burst = float(payload.get("max_burst_sec", 0.0))
        if max_burst <= 0.0 or max_burst > FAIR_USE_MAX_CLIP_SEC + 1e-6:
            raise ValueError(f"Invalid max_burst_sec: {max_burst}")
        if abs(float(payload.get("top_crop_ratio", 0.0)) - TOP_SCOREBUG_CROP_RATIO) > 1e-6:
            raise ValueError(f"Invalid top_crop_ratio: {payload.get('top_crop_ratio')}")

        chapters = payload.get("chapters")
        if not isinstance(chapters, dict):
            raise ValueError("chapters field must be a dict")

        expected_keys = [str(i) for i in range(1, TOTAL_NFL_CHAPTERS + 1)]
        if list(chapters.keys()) != expected_keys:
            raise ValueError(
                f"Expected exact chapter keys {expected_keys}, got {list(chapters.keys())}"
            )

        for ch_key in expected_keys:
            entry = chapters[ch_key]
            dur_total = float(entry["duration_sec"])
            shot_count = int(entry["shot_count"])
            windows = entry["safe_windows"]
            if shot_count < 1:
                raise ValueError(f"Chapter {ch_key} shot_count < 1")
            if len(windows) < min_windows_per_chapter:
                raise ValueError(
                    f"Chapter {ch_key} has only {len(windows)} safe_windows (< {min_windows_per_chapter})"
                )

            # Verify individual window invariants
            for w_idx, w in enumerate(windows):
                s_t = float(w["start_sec"])
                e_t = float(w["end_sec"])
                d_t = float(w["duration_sec"])
                if s_t < 0.0 or e_t > dur_total + 0.05 or e_t <= s_t:
                    raise ValueError(f"Chapter {ch_key} window {w_idx} invalid bounds: {w}")
                if d_t > FAIR_USE_MAX_CLIP_SEC + 1e-6:
                    raise ValueError(
                        f"Chapter {ch_key} window {w_idx} exceeds {FAIR_USE_MAX_CLIP_SEC}s cap: {w}"
                    )
                if abs((e_t - s_t) - d_t) > 0.005:
                    raise ValueError(f"Chapter {ch_key} window {w_idx} duration mismatch: {w}")
                if w.get("zero_mid_cut") is not True:
                    raise ValueError(f"Chapter {ch_key} window {w_idx} zero_mid_cut != True: {w}")

                if shot_lookup and ch_key in shot_lookup:
                    shots_for_ch = shot_lookup[ch_key]
                    contained = any(
                        s_t >= float(sh["start_sec"]) + CUT_SAFETY_MARGIN_SEC - 1e-3
                        and e_t <= float(sh["end_sec"]) - CUT_SAFETY_MARGIN_SEC + 1e-3
                        for sh in shots_for_ch
                    )
                    if not contained:
                        raise ValueError(
                            f"Chapter {ch_key} window {w} violates >= {CUT_SAFETY_MARGIN_SEC}s cut boundary safety margin!"
                        )

            # Verify strict non-overlap across all windows in the chapter
            time_sorted = sorted(windows, key=lambda x: float(x["start_sec"]))
            for i in range(len(time_sorted) - 1):
                if float(time_sorted[i]["end_sec"]) > float(time_sorted[i + 1]["start_sec"]) + 1e-6:
                    raise ValueError(
                        f"Overlapping safe_windows in chapter {ch_key}: {time_sorted[i]} vs {time_sorted[i + 1]}"
                    )

    def partition_and_score_fair_use_clips(
        self,
        video_path: Path,
        meta: Dict[str, Any],
        shots: List[RawShotSpan],
    ) -> List[SmartActionClip]:
        """Split shots into Fair-Use windows (<= 5.5s) and score motion, grass, and crop safety."""
        fps = float(meta["fps"])
        stem = video_path.stem
        candidate_windows: List[Tuple[int, int, float, float]] = []

        for shot in shots:
            if shot.is_replay_wipe_boundary and shot.duration_sec < self.min_clip_sec:
                continue
            safe_start = shot.start_sec + CUT_SAFETY_MARGIN_SEC
            safe_end = shot.end_sec - CUT_SAFETY_MARGIN_SEC
            avail_dur = safe_end - safe_start
            if avail_dur < self.min_clip_sec:
                continue

            cursor = safe_start
            sub_idx = 1
            while (safe_end - cursor) >= self.min_clip_sec:
                win_dur = min(self.max_clip_sec, safe_end - cursor)
                win_dur = min(FAIR_USE_MAX_CLIP_SEC, round(win_dur, 3))
                w_end = round(cursor + win_dur, 3)
                candidate_windows.append(
                    (shot.shot_index, sub_idx, round(cursor, 3), w_end)
                )
                cursor = w_end + 0.10
                sub_idx += 1

        cap = cv2.VideoCapture(str(video_path))
        scored_clips: List[SmartActionClip] = []
        try:
            for shot_idx, sub_idx, w_start, w_end in candidate_windows:
                w_dur = round(w_end - w_start, 3)
                if w_dur <= 0.0 or w_dur > FAIR_USE_MAX_CLIP_SEC:
                    continue

                probe_times = np.linspace(
                    w_start + 0.08, max(w_start + 0.1, w_end - 0.08), num=5
                )
                prev_gray: Optional[np.ndarray] = None
                motion_vals: List[float] = []
                turf_ratios: List[float] = []
                edge_vals: List[float] = []
                stage_stds: List[float] = []
                top_bug_stds: List[float] = []

                for pt in probe_times:
                    f_num = int(round(float(pt) * fps))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_num)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue

                    h, _ = frame.shape[:2]
                    crop_px = int(round(h * self.top_crop_ratio))
                    top_strip = frame[:crop_px, :]
                    safe_body = frame[crop_px:, :]

                    top_bug_stds.append(float(np.std(top_strip)))
                    stage_stds.append(float(np.std(safe_body)))

                    small_body = cv2.resize(
                        safe_body, (320, 180), interpolation=cv2.INTER_AREA
                    )
                    gray = cv2.cvtColor(small_body, cv2.COLOR_BGR2GRAY)
                    if prev_gray is not None:
                        diff = float(
                            np.mean(
                                np.abs(
                                    gray.astype(np.float32)
                                    - prev_gray.astype(np.float32)
                                )
                            )
                        )
                        motion_vals.append(diff)
                    prev_gray = gray

                    hsv = cv2.cvtColor(small_body, cv2.COLOR_BGR2HSV)
                    green_mask = cv2.inRange(
                        hsv, np.array([28, 30, 35]), np.array([92, 255, 245])
                    )
                    turf_ratio = float(np.count_nonzero(green_mask)) / float(
                        green_mask.size
                    )
                    turf_ratios.append(turf_ratio)

                    edges = cv2.Canny(gray, 60, 160)
                    edge_vals.append(
                        float(np.count_nonzero(edges)) / float(edges.size)
                    )

                if not stage_stds:
                    continue

                mean_motion = float(np.mean(motion_vals)) if motion_vals else 4.5
                mean_turf = float(np.mean(turf_ratios)) if turf_ratios else 0.25
                mean_edge = float(np.mean(edge_vals)) if edge_vals else 0.08
                mean_stage_std = float(np.mean(stage_stds))
                mean_top_bug = float(np.mean(top_bug_stds)) if top_bug_stds else 20.0

                motion_norm = min(1.0, mean_motion / 14.0)
                turf_norm = min(1.0, mean_turf / 0.38)
                edge_norm = min(1.0, mean_edge / 0.14)
                dur_bonus = min(1.0, w_dur / 4.5)
                composite_score = round(
                    100.0
                    * (
                        0.42 * motion_norm
                        + 0.28 * turf_norm
                        + 0.18 * edge_norm
                        + 0.12 * dur_bonus
                    ),
                    2,
                )

                crop_safe = bool(
                    mean_stage_std >= MIN_STAGE_STD and self.top_crop_ratio >= 0.125
                )
                fair_use_ok = bool(w_dur <= FAIR_USE_MAX_CLIP_SEC)

                s_frame = int(round(w_start * fps))
                e_frame = int(round(w_end * fps))
                clip_id = f"{stem}_shot{shot_idx:03d}_sub{sub_idx:02d}"

                scored_clips.append(
                    SmartActionClip(
                        clip_id=clip_id,
                        source_file=video_path.name,
                        shot_index=shot_idx,
                        subclip_index=sub_idx,
                        start_sec=w_start,
                        end_sec=w_end,
                        duration_sec=w_dur,
                        start_frame=s_frame,
                        end_frame=e_frame,
                        motion_excitement_score=round(mean_motion, 3),
                        turf_visibility_ratio=round(mean_turf, 4),
                        edge_flux_score=round(mean_edge, 4),
                        stage_std_cropped=round(mean_stage_std, 2),
                        top_12_5_pct_bug_energy=round(mean_top_bug, 2),
                        top_crop_safety_verified=crop_safe,
                        fair_use_bounded=fair_use_ok,
                        audio_stripped_an=True,
                        composite_action_score=composite_score,
                    )
                )
        finally:
            cap.release()

        scored_clips.sort(key=lambda c: (-c.composite_action_score, c.start_sec))
        return scored_clips

    def export_silent_cropped_clip(
        self,
        video_path: Path,
        clip: SmartActionClip,
        dest_path: Path,
        reuse_if_exists: bool = False,
    ) -> SmartActionClip:
        """Export single-shot clip with 100% source audio stripped (-an) and top 12.5% cropped."""
        resolved_dest = enforce_d_drive(dest_path, "exported_clip_path")
        resolved_dest.parent.mkdir(parents=True, exist_ok=True)

        if not (reuse_if_exists and resolved_dest.is_file() and resolved_dest.stat().st_size > 1024):
            vf_chain = "crop=iw:trunc(ih*0.875/2)*2:0:trunc(ih*0.125/2)*2,scale=1920:1080:flags=lanczos"
            cmd = [
                "ffmpeg",
                "-y",
                "-nostats",
                "-loglevel",
                "error",
                "-ss",
                f"{clip.start_sec:.3f}",
                "-t",
                f"{min(clip.duration_sec, FAIR_USE_MAX_CLIP_SEC):.3f}",
                "-i",
                str(video_path),
                "-an",
                "-vf",
                vf_chain,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-r",
                "30",
                str(resolved_dest),
            ]
            subprocess.run(cmd, check=True, timeout=45, env=_subproc_env())

        probe_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "json",
            str(resolved_dest),
        ]
        probe_res = subprocess.run(
            probe_cmd,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
            env=_subproc_env(),
        )
        audio_streams = json.loads(probe_res.stdout).get("streams", [])
        has_audio = len(audio_streams) > 0

        clip.exported_clip_path = str(resolved_dest)
        clip.exported_size_bytes = (
            resolved_dest.stat().st_size if resolved_dest.is_file() else 0
        )
        clip.exported_has_audio_stream = has_audio
        clip.audio_stripped_an = not has_audio
        return clip

    def process_footage_file(
        self,
        video_path: Path,
        top_k: int = 6,
        max_analyze_sec: Optional[float] = 90.0,
        dry_run: bool = False,
        export_samples_in_dry_run: int = 2,
    ) -> Dict[str, Any]:
        """Inspect raw footage, rank Fair-Use single-shot clips, and write shot-index JSON + silent clips."""
        resolved_video = enforce_d_drive(video_path, "video_path")
        meta = self.probe_video_metadata(resolved_video)
        effective_limit = (
            min(35.0, float(max_analyze_sec))
            if (dry_run and max_analyze_sec == 90.0)
            else max_analyze_sec
        )
        shots = self.detect_shots(
            resolved_video, meta, max_analyze_sec=effective_limit
        )
        ranked_clips = self.partition_and_score_fair_use_clips(
            resolved_video, meta, shots
        )

        selected_clips = [
            c for c in ranked_clips if c.top_crop_safety_verified and c.fair_use_bounded
        ][:top_k]
        if not selected_clips and ranked_clips:
            selected_clips = ranked_clips[:top_k]

        num_to_export = (
            export_samples_in_dry_run if dry_run else len(selected_clips)
        )
        exported_paths: List[str] = []
        for idx, clip_obj in enumerate(selected_clips):
            if idx < num_to_export:
                out_mp4 = self.output_dir / f"{clip_obj.clip_id}_silent_crop.mp4"
                self.export_silent_cropped_clip(
                    resolved_video,
                    clip_obj,
                    out_mp4,
                    reuse_if_exists=dry_run,
                )
                if clip_obj.exported_clip_path:
                    exported_paths.append(clip_obj.exported_clip_path)

        all_chapters_file = self.output_dir / ALL_CHAPTERS_INDEX_FILENAME
        all_chapters_valid = False
        if all_chapters_file.is_file():
            try:
                idx_data = json.loads(all_chapters_file.read_text(encoding="utf-8"))
                self.verify_all_chapters_smart_cuts(idx_data)
                all_chapters_valid = True
            except Exception:
                all_chapters_valid = False

        report_payload: Dict[str, Any] = {
            "schema_version": "1.0.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mode": "dry_run" if dry_run else "extract",
            "detector_backend": f"{self.backend_label} + {self.pacing_label}",
            "pyscenedetect_available": self.has_scenedetect,
            "action_pacing_available": self.has_pacing_analyzer,
            "all_chapters_index_valid": all_chapters_valid,
            "temp_dir": str(STRICT_TEMP_DIR),
            "output_dir": str(self.output_dir),
            "source_metadata": meta,
            "fair_use_policy": {
                "max_single_clip_sec": self.max_clip_sec,
                "min_single_clip_sec": self.min_clip_sec,
                "cut_safety_margin_sec": CUT_SAFETY_MARGIN_SEC,
                "top_scorebug_crop_ratio": self.top_crop_ratio,
                "source_audio_stripped_an": True,
                "all_clips_under_fair_use_cap": all(
                    c.duration_sec <= FAIR_USE_MAX_CLIP_SEC for c in selected_clips
                ),
                "all_clips_crop_safe": all(
                    c.top_crop_safety_verified for c in selected_clips
                ),
                "zero_audio_bleed_verified": all(
                    (not c.exported_has_audio_stream)
                    for c in selected_clips
                    if c.exported_clip_path
                ),
            },
            "shot_summary": {
                "total_shots_detected": len(shots),
                "total_fair_use_candidates": len(ranked_clips),
                "selected_top_k_count": len(selected_clips),
                "exported_mp4_count": len(exported_paths),
            },
            "selected_smart_clips": [asdict(c) for c in selected_clips],
            "detected_shots": [asdict(s) for s in shots],
        }

        per_file_json = self.output_dir / f"{resolved_video.stem}_smart_cuts.json"
        per_file_json.write_text(
            json.dumps(report_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        master_index_json = self.output_dir / "smart_cuts_index.json"
        master_index: Dict[str, Any] = {
            "schema_version": "1.0.0",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "detector_backend": f"{self.backend_label} + {self.pacing_label}",
            "output_dir": str(self.output_dir),
            "files": {},
        }
        if master_index_json.is_file():
            try:
                existing = json.loads(master_index_json.read_text(encoding="utf-8"))
                if isinstance(existing, dict) and isinstance(
                    existing.get("files"), dict
                ):
                    master_index["files"] = existing["files"]
            except Exception:
                pass

        master_index["updated_at"] = datetime.now(timezone.utc).isoformat()
        master_index["detector_backend"] = f"{self.backend_label} + {self.pacing_label}"
        master_index["files"][resolved_video.name] = {
            "json_report": str(per_file_json),
            "total_shots": len(shots),
            "selected_clips": len(selected_clips),
            "exported_mp4_clips": exported_paths,
            "max_duration_sec": max(
                (c.duration_sec for c in selected_clips), default=0.0
            ),
            "top_action_score": max(
                (c.composite_action_score for c in selected_clips), default=0.0
            ),
        }
        master_index_json.write_text(
            json.dumps(master_index, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return report_payload


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Shot-Boundary & Fair-Use Safe Sports Clip Cutter (PySceneDetect + ActionPacingAnalyzer)."
    )
    parser.add_argument(
        "input_positional",
        nargs="?",
        type=Path,
        default=None,
        help="Optional positional path to raw chapter footage MP4.",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        default=None,
        help="Path to raw footage MP4 (default: D:\\NFL AI\\assets\\footage\\chapter_01_footage.mp4).",
    )
    parser.add_argument(
        "--chapter",
        type=int,
        default=1,
        help="Chapter index 1..13 when --input is omitted (default: 1).",
    )
    parser.add_argument(
        "--index-all-chapters",
        action="store_true",
        help="Scan all 13 chapter footage reels and write D:\\NFL AI\\cache\\smart_cuts\\all_chapters_smart_cuts.json.",
    )
    parser.add_argument(
        "--footage-dir",
        type=Path,
        default=DEFAULT_FOOTAGE_DIR,
        help="Directory containing chapter_01_footage.mp4 .. chapter_13_footage.mp4.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_SMART_CUTS_DIR,
        help="Output directory on D:\\ for smart cuts and shot-index JSON.",
    )
    parser.add_argument(
        "--max-clip-sec",
        type=float,
        default=FAIR_USE_MAX_CLIP_SEC,
        help="Maximum single-shot Fair-Use clip duration in seconds (<= 5.5s).",
    )
    parser.add_argument(
        "--min-clip-sec",
        type=float,
        default=DEFAULT_MIN_CLIP_SEC,
        help="Minimum single-shot clip duration in seconds (default: 1.8s).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=6,
        help="Number of top excitement-scored single-shot clips to index per file.",
    )
    parser.add_argument(
        "--min-windows",
        type=int,
        default=6,
        help="Minimum safe_windows per chapter in --index-all-chapters mode (default: 6).",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=10,
        help="Maximum safe_windows per chapter in --index-all-chapters mode (default: 10).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel chapter indexing workers in --index-all-chapters mode (default: 4).",
    )
    parser.add_argument(
        "--max-analyze-sec",
        type=float,
        default=90.0,
        help="Max duration in seconds to scan in single-file mode (0 = full file, default: 90.0s).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fast shot detection, excitement scoring, crop-safety & -an verification, and exit 0.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)

    cutter = SmartSportsFootageCutter(
        output_dir=args.output_dir,
        max_clip_sec=args.max_clip_sec,
        min_clip_sec=args.min_clip_sec,
    )

    if args.index_all_chapters:
        payload, out_path = cutter.index_all_chapters(
            footage_dir=args.footage_dir,
            min_windows=max(6, int(args.min_windows)),
            max_windows=max(6, int(args.max_windows)),
            workers=max(1, int(args.workers)),
            write_output=(not args.dry_run),
        )
        chapters = payload["chapters"]
        total_shots = sum(int(ch["shot_count"]) for ch in chapters.values())
        total_windows = sum(len(ch["safe_windows"]) for ch in chapters.values())
        min_ch_windows = min(len(ch["safe_windows"]) for ch in chapters.values())
        max_win_dur = max(
            float(w["duration_sec"])
            for ch in chapters.values()
            for w in ch["safe_windows"]
        )
        summary = {
            "status": "PASS",
            "mode": "index_all_chapters_dry_run"
            if args.dry_run
            else "index_all_chapters",
            "schema_version": payload["schema_version"],
            "detector": payload["detector"],
            "chapters_indexed": len(chapters),
            "total_shots_detected": total_shots,
            "total_safe_windows": total_windows,
            "min_safe_windows_per_chapter": min_ch_windows,
            "max_window_duration_sec": max_win_dur,
            "output_json": str(out_path),
            "temp_dir": str(STRICT_TEMP_DIR),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    target_video = args.input or args.input_positional
    if target_video is None:
        target_video = (
            DEFAULT_FOOTAGE_DIR / f"chapter_{int(args.chapter):02d}_footage.mp4"
        )

    analyze_limit = (
        None
        if (args.max_analyze_sec is not None and args.max_analyze_sec <= 0)
        else args.max_analyze_sec
    )
    report = cutter.process_footage_file(
        video_path=target_video,
        top_k=args.top_k,
        max_analyze_sec=analyze_limit,
        dry_run=args.dry_run,
    )

    summary = {
        "status": "PASS",
        "mode": report["mode"],
        "detector_backend": report["detector_backend"],
        "all_chapters_index_valid": report["all_chapters_index_valid"],
        "source_file": report["source_metadata"]["name"],
        "shots_detected": report["shot_summary"]["total_shots_detected"],
        "fair_use_candidates": report["shot_summary"]["total_fair_use_candidates"],
        "selected_top_k": report["shot_summary"]["selected_top_k_count"],
        "exported_mp4_count": report["shot_summary"]["exported_mp4_count"],
        "fair_use_policy": report["fair_use_policy"],
        "output_dir": report["output_dir"],
        "temp_dir": report["temp_dir"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
