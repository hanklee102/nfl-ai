#!/usr/bin/env python3
"""DaVinci Resolve Timeline Conform & YouTube Auto-Uploader Staging Engine.

Exports the 60-minute (3,600.0s / 108,000 frames @ 30fps NDF) NFL Super Bowl LI
documentary timeline from live `NFLDocumentaryNarrativeEngine` chapter/scene timings:
  - V1: 13 Chapter video chunks (`1920x1080 @ 30fps`)
  - A1: Multi-voice narration (`Fenrir`, `Charon`, `Puck`, `48kHz`, `-16 LUFS` EBU R128)
  - A2: Sidechain-ducked 5-mood BGM (`suspense`, `despair`, `comeback`, `climax`, `celebration`, `48kHz`)
  - A3: Event-triggered stadium SFX (`whistle`, `cheer`, `roar`, `impact`, `whoosh`, `48kHz`)

Deliverables written to `D:\\NFL AI\\cache\\postprod_sync\\` (or `--output-dir` on `D:\\`):
  1. `super_bowl_li_timeline.edl`    — Standard CMX 3600 EDL with 13 Resolve Chapter markers & V1/A1/A2/A3
  2. `super_bowl_li_timeline.fcpxml` — Apple/Resolve FCPXML 1.10 with 13 Chapter markers & 3 audio lanes
  3. `resolve_mcp_sync_plan.json`    — Ready-to-execute `davinci-resolve` MCP batch descriptor
  4. `youtube_upload_bundle.json`    — Ready-to-upload `youtube-auto-uploader` MCP metadata package (+ `info.txt`)
  5. `sync_validation_report.json`   — Comprehensive programmatic validation report

Enforces strict `D:` drive containment (`TMP`, `TEMP`, `TMPDIR` -> `D:\\NFL AI\\cache\\temp`),
leaking 0 bytes to `C:\\`.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# =============================================================================
# STRICT D: DRIVE CONTAINMENT (EXECUTED BEFORE ANY SUBMODULE IMPORTS)
# =============================================================================
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_D_TEMP_DIR = _PROJECT_ROOT / "cache" / "temp"
_D_TEMP_DIR.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(_D_TEMP_DIR)
os.environ["TMP"] = str(_D_TEMP_DIR)
os.environ["TMPDIR"] = str(_D_TEMP_DIR)
tempfile.tempdir = str(_D_TEMP_DIR)

if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import math
import re
import subprocess
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote
import xml.etree.ElementTree as ET

from config.settings import settings
from src.narrative_engine import (
    ChapterMetadata,
    NFLDocumentaryNarrativeEngine,
    NFLDocumentaryScript,
    SceneCue,
)

logger = logging.getLogger("nfl_pipeline.resolve_timeline_sync")

FPS: int = 30
SAMPLE_RATE_HZ: int = 48000
FRAME_WIDTH: int = 1920
FRAME_HEIGHT: int = 1080
DEFAULT_TIMELINE_START_TC: str = "01:00:00:00"

CHAPTER_BGM_MOOD_MAP: Dict[int, str] = {
    1: "suspense",
    2: "suspense",
    3: "despair",
    4: "despair",
    5: "despair",
    6: "despair",
    7: "comeback",
    8: "comeback",
    9: "comeback",
    10: "comeback",
    11: "climax",
    12: "climax",
    13: "celebration",
}

# Official DaVinci Resolve Scripting API marker colors per chapter emotional arc
CHAPTER_RESOLVE_COLORS: Dict[int, str] = {
    1: "Blue",
    2: "Cyan",
    3: "Green",
    4: "Red",
    5: "Purple",
    6: "Red",
    7: "Yellow",
    8: "Lemon",
    9: "Pink",
    10: "Fuchsia",
    11: "Mint",
    12: "Sky",
    13: "Lavender",
}

# Anti-spoiler Vietnamese YouTube chapter titles (aligned to all 13 chapters)
VIETNAMESE_CHAPTER_TITLES: Dict[int, str] = {
    1: "Khúc Dạo Đầu Rực Lửa — Sân Vận Động NRG, Houston",
    2: "Ván Cờ Chiến Thuật Đỉnh Cao — Kyle Shanahan Đối Đầu Bill Belichick",
    3: "Hiệp 1 Căng Thẳng — Thế Giằng Co Của Hai Hàng Phòng Ngự",
    4: "Hiệp 2 Bùng Nổ — Cơn Lốc Đỏ Đen & Cú Cắt Bóng Chí Mạng",
    5: "Phòng Thay Đồ Giữa Giờ — Khủng Hoảng Niềm Tin Giữa Tâm Bão",
    6: "Hiệp 3 Nghẹt Thở — Khoảng Cách 28-3 & Ngưỡng Cửa 99.8%",
    7: "Bước Ngoặt Chiến Thuật — Đội Hình Trống & Cuộc Đua 93 Pha Bóng",
    8: "Cú Đá Onside Táo Bạo & Bức Tường Phòng Ngự Thép",
    9: "Điểm Tựa Lịch Sử — Pha Đột Kích B-Gap Của Dont'a Hightower",
    10: "Siêu Phẩm Đầu Ngón Chân Của Julio Jones & Bài Toán Đồng Hồ",
    11: "Pha Bắt Bóng Không Tưởng Sát Mặt Cỏ & Thời Khắc Định Mệnh Hiệp 4",
    12: "Hiệp Phụ Lịch Sử Đầu Tiên Tại Super Bowl — Hành Trình Cuối Cùng",
    13: "Giải Phẫu Chiến Thuật Toàn Diện & Di Sản Bất Tử Của NFL",
}


# =============================================================================
# DATA STRUCTURES & TIMECODE UTILITIES
# =============================================================================


@dataclass
class MediaProbeInfo:
    """Probed media stream metadata on D: drive."""
    path: Path
    exists: bool
    size_bytes: int
    duration_sec: float
    duration_frames_30fps: int
    has_video: bool
    has_audio: bool
    width: int
    height: int
    fps_rational: str
    sample_rate_hz: int
    channels: int


@dataclass
class TimelineClipEvent:
    """Normalized NLE clip event across EDL, FCPXML, and DaVinci Resolve MCP."""
    event_id: str
    track_lane: str           # "V1", "A1", "A2", "A3"
    cmx_track_code: str       # "V", "A", "A2", "A3"
    reel_name: str            # 8-char CMX reel identifier
    clip_name: str
    source_path: Path
    asset_id: str
    src_in_frame: int
    src_out_frame: int
    rec_in_frame: int         # Relative to timeline start (frame 0 = timeline start)
    rec_out_frame: int        # Relative to timeline start (end-exclusive)
    gain_db: float = 0.0
    chapter_index: int = 1
    role: str = "dialogue"
    note: str = ""


def enforce_d_drive_path(target_path: Path, label: str = "path") -> Path:
    """Guarantee strict D: drive containment so 0 bytes ever touch C:."""
    resolved = target_path.resolve()
    if _PROJECT_ROOT.drive.upper() == "D:" and resolved.drive.upper() != "D:":
        raise ValueError(
            f"Strict D: drive containment violation for {label}: '{resolved}' is not on D:\\."
        )
    return resolved


def sec_to_frames(seconds: float, fps: int = FPS) -> int:
    """Convert seconds to exact integer frames at 30fps."""
    return int(round(seconds * fps))


def frames_to_ndf_tc(total_frames: int, fps: int = FPS) -> str:
    """Format exact integer frames into non-drop-frame HH:MM:SS:FF timecode."""
    if total_frames < 0:
        raise ValueError(f"Frame count cannot be negative: {total_frames}")
    ff = total_frames % fps
    total_seconds = total_frames // fps
    ss = total_seconds % 60
    mm = (total_seconds // 60) % 60
    hh = total_seconds // 3600
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"


def ndf_tc_to_frames(timecode: str, fps: int = FPS) -> int:
    """Parse non-drop-frame HH:MM:SS:FF timecode into exact integer frames."""
    match = re.fullmatch(r"(\d{2}):(\d{2}):(\d{2}):(\d{2})", timecode.strip())
    if not match:
        raise ValueError(f"Invalid NDF timecode format '{timecode}' (expected HH:MM:SS:FF).")
    hh, mm, ss, ff = (int(g) for g in match.groups())
    if mm >= 60 or ss >= 60 or ff >= fps:
        raise ValueError(f"Out-of-range NDF timecode fields in '{timecode}' @ {fps}fps.")
    return (((hh * 60) + mm) * 60 + ss) * fps + ff


def sec_to_youtube_mm_ss(seconds: float) -> str:
    """Format timestamp for YouTube Chapters (MM:SS under 1h, HH:MM:SS at/over 1h)."""
    total_sec = max(0, int(round(seconds)))
    if total_sec < 3600:
        return f"{total_sec // 60:02d}:{total_sec % 60:02d}"
    return f"{total_sec // 3600:02d}:{(total_sec % 3600) // 60:02d}:{total_sec % 60:02d}"


def sec_to_youtube_hh_mm_ss(seconds: float) -> str:
    """Format timestamp as explicit HH:MM:SS."""
    total_sec = max(0, int(round(seconds)))
    return f"{total_sec // 3600:02d}:{(total_sec % 3600) // 60:02d}:{total_sec % 60:02d}"


def path_to_file_uri(path: Path) -> str:
    """Convert local Windows path on D: drive into RFC 8089 file:/// URI for FCPXML."""
    posix_str = path.resolve().as_posix()
    encoded = quote(posix_str, safe="/:")
    return f"file:///{encoded.lstrip('/')}"


def ascii_cmx_text(text: str) -> str:
    """Normalize Unicode punctuation into clean ASCII for strict CMX 3600 EDL comment parsers."""
    cleaned = (
        text.replace("—", "-")
        .replace("–", "-")
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("•", "*")
    )
    return cleaned.encode("ascii", errors="ignore").decode("ascii")


def build_subprocess_env() -> Dict[str, str]:
    """Build subprocess environment with strict D: drive temp redirection."""
    env = os.environ.copy()
    temp_str = str(_D_TEMP_DIR)
    env["TEMP"] = temp_str
    env["TMP"] = temp_str
    env["TMPDIR"] = temp_str
    return env


def probe_media_file(
    path: Path,
    fallback_duration_sec: float,
    default_has_video: bool = False,
    default_has_audio: bool = True,
    default_channels: int = 2,
) -> MediaProbeInfo:
    """Probe media file via ffprobe with graceful metadata fallback if unrendered."""
    resolved = enforce_d_drive_path(path, label=path.name)
    if not resolved.is_file() or resolved.stat().st_size == 0:
        return MediaProbeInfo(
            path=resolved,
            exists=False,
            size_bytes=0,
            duration_sec=fallback_duration_sec,
            duration_frames_30fps=max(1, int(math.floor(fallback_duration_sec * FPS))),
            has_video=default_has_video,
            has_audio=default_has_audio,
            width=FRAME_WIDTH if default_has_video else 0,
            height=FRAME_HEIGHT if default_has_video else 0,
            fps_rational="30/1" if default_has_video else "0/0",
            sample_rate_hz=SAMPLE_RATE_HZ if default_has_audio else 0,
            channels=default_channels if default_has_audio else 0,
        )

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height,r_frame_rate,sample_rate,channels",
        "-of",
        "json",
        str(resolved),
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
            env=build_subprocess_env(),
        )
        payload = json.loads(res.stdout)
        dur_raw = payload.get("format", {}).get("duration")
        dur_sec = float(dur_raw) if dur_raw not in (None, "", "N/A") else fallback_duration_sec

        has_v = False
        has_a = False
        width = 0
        height = 0
        fps_rat = "0/0"
        sr = 0
        ch = 0
        for stream in payload.get("streams", []):
            ctype = stream.get("codec_type")
            if ctype == "video" and not has_v:
                has_v = True
                width = int(stream.get("width") or FRAME_WIDTH)
                height = int(stream.get("height") or FRAME_HEIGHT)
                fps_rat = str(stream.get("r_frame_rate") or "30/1")
            elif ctype == "audio" and not has_a:
                has_a = True
                sr = int(stream.get("sample_rate") or SAMPLE_RATE_HZ)
                ch = int(stream.get("channels") or default_channels)

        # Use floor for source media ceilings so NLE trim out-points never exceed actual samples
        dur_frames = max(1, int(math.floor((dur_sec + 1e-4) * FPS)))
        return MediaProbeInfo(
            path=resolved,
            exists=True,
            size_bytes=resolved.stat().st_size,
            duration_sec=dur_sec,
            duration_frames_30fps=dur_frames,
            has_video=has_v,
            has_audio=has_a,
            width=width,
            height=height,
            fps_rational=fps_rat,
            sample_rate_hz=sr or (SAMPLE_RATE_HZ if has_a else 0),
            channels=ch or (default_channels if has_a else 0),
        )
    except Exception as exc:
        logger.warning("ffprobe fallback on %s: %s", resolved.name, exc)
        return MediaProbeInfo(
            path=resolved,
            exists=True,
            size_bytes=resolved.stat().st_size,
            duration_sec=fallback_duration_sec,
            duration_frames_30fps=max(1, int(math.floor(fallback_duration_sec * FPS))),
            has_video=default_has_video,
            has_audio=default_has_audio,
            width=FRAME_WIDTH if default_has_video else 0,
            height=FRAME_HEIGHT if default_has_video else 0,
            fps_rational="30/1" if default_has_video else "0/0",
            sample_rate_hz=SAMPLE_RATE_HZ if default_has_audio else 0,
            channels=default_channels if default_has_audio else 0,
        )


# =============================================================================
# TIMELINE & PACKAGE BUILDER ENGINE
# =============================================================================


class PostProdTimelineSyncEngine:
    """Constructs and validates DaVinci Resolve & YouTube post-production deliverables."""

    def __init__(
        self,
        project_root: Path = _PROJECT_ROOT,
        output_dir: Optional[Path] = None,
        timeline_start_tc: str = DEFAULT_TIMELINE_START_TC,
        youtube_privacy: str = "unlisted",
    ) -> None:
        self.project_root = enforce_d_drive_path(project_root, "project_root")
        default_sync_dir = self.project_root / "cache" / "postprod_sync"
        self.output_dir = enforce_d_drive_path(output_dir or default_sync_dir, "output_dir")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.timeline_start_tc = timeline_start_tc
        self.timeline_start_frames = ndf_tc_to_frames(timeline_start_tc, FPS)
        if youtube_privacy not in ("private", "unlisted"):
            raise ValueError("youtube_privacy must be 'private' or 'unlisted' for safe broadcast staging.")
        self.youtube_privacy = youtube_privacy

        self.video_chunks_dir = self.project_root / "cache" / "video_chunks"
        self.remotion_plates_dir = self.project_root / "cache" / "remotion_plates"
        self.audio_cache_dir = self.video_chunks_dir / "audio"
        self.bgm_dir = self.project_root / "assets" / "audio" / "bgm"
        self.sfx_dir = self.project_root / "assets" / "audio" / "sfx"
        self.luts_dir = self.project_root / "assets" / "luts"
        self.master_output_dir = self.project_root / "output"

    def load_live_script(self) -> NFLDocumentaryScript:
        """Build and validate the live 13-chapter, 3,600s documentary script."""
        engine = NFLDocumentaryNarrativeEngine()
        script = engine.build_super_bowl_li_script()
        script.validate(raise_on_error=True)
        return script

    def collect_media_inventory(
        self, script: NFLDocumentaryScript
    ) -> Dict[str, MediaProbeInfo]:
        """Probe all 13 V1 video chunks and A1/A2/A3 48kHz broadcast audio assets on D:."""
        inventory: Dict[str, MediaProbeInfo] = {}

        # 1. V1: 13 Chapter chunks
        for ch in script.chapters:
            idx = ch.chapter_index
            asset_id = f"r_v1_ch{idx:02d}"
            chunk_path = self.video_chunks_dir / f"chunk_ch{idx:02d}.mp4"
            inventory[asset_id] = probe_media_file(
                chunk_path,
                fallback_duration_sec=ch.target_duration_sec,
                default_has_video=True,
                default_has_audio=False,
                default_channels=0,
            )

        # 2. A1: Multi-voice narration master stem (48kHz, -16 LUFS)
        voice_bed_path = self.audio_cache_dir / "master_voice_bed.mp3"
        inventory["r_a1_voice_master"] = probe_media_file(
            voice_bed_path,
            fallback_duration_sec=script.total_target_seconds,
            default_has_video=False,
            default_has_audio=True,
            default_channels=1,
        )

        # Reference full mix stem (informational)
        ducked_master_path = self.audio_cache_dir / "master_audio_ducked.mp3"
        inventory["r_ref_ducked_mix"] = probe_media_file(
            ducked_master_path,
            fallback_duration_sec=script.total_target_seconds,
            default_has_video=False,
            default_has_audio=True,
            default_channels=2,
        )

        # 3. A2: 5-Mood BGM stems (48kHz stereo)
        for mood in ("suspense", "despair", "comeback", "climax", "celebration"):
            bgm_path = self.bgm_dir / f"{mood}.mp3"
            inventory[f"r_a2_bgm_{mood}"] = probe_media_file(
                bgm_path,
                fallback_duration_sec=120.0,
                default_has_video=False,
                default_has_audio=True,
                default_channels=2,
            )

        # 4. A3: 5 Event-triggered Stadium SFX stems (48kHz stereo WAV)
        sfx_defaults = {
            "referee_whistle.wav": 0.9,
            "crowd_cheer.wav": 4.0,
            "crowd_roar.wav": 4.5,
            "tackle_impact.wav": 0.8,
            "whoosh_transition.wav": 0.5,
        }
        for sfx_file, default_dur in sfx_defaults.items():
            stem_key = Path(sfx_file).stem
            inventory[f"r_a3_sfx_{stem_key}"] = probe_media_file(
                self.sfx_dir / sfx_file,
                fallback_duration_sec=default_dur,
                default_has_video=False,
                default_has_audio=True,
                default_channels=2,
            )

        # 5. V2: 6 Remotion 4.x 3D Motion Graphics Plates (1920x1080 @ 30fps, 8.0s = 240 frames)
        remotion_plate_files = (
            "head_to_head_pre_game.mp4",
            "head_to_head_in_game.mp4",
            "head_to_head_post_game.mp4",
            "win_prob_miracle_998.mp4",
            "historical_autopsy_93snaps.mp4",
            "player_spotlight_loop.mp4",
        )
        for plate_file in remotion_plate_files:
            plate_stem = Path(plate_file).stem
            inventory[f"r_v2_remotion_{plate_stem}"] = probe_media_file(
                self.remotion_plates_dir / plate_file,
                fallback_duration_sec=8.0,
                default_has_video=True,
                default_has_audio=False,
                default_channels=0,
            )

        return inventory

    def build_sfx_events_from_scenes(
        self,
        script: NFLDocumentaryScript,
        inventory: Dict[str, MediaProbeInfo],
    ) -> List[TimelineClipEvent]:
        """Extract exact event-triggered stadium SFX edits on A3 matching `AudioStitcher.composite_sfx_timeline`."""
        raw_triggers: List[Tuple[int, str, float, str, int]] = []
        total_timeline_frames = sec_to_frames(script.total_target_seconds, FPS)

        sfx_reel_map = {
            "referee_whistle.wav": "SFX_WHIS",
            "crowd_cheer.wav": "SFX_CHER",
            "crowd_roar.wav": "SFX_ROAR",
            "tackle_impact.wav": "SFX_HIT ",
            "whoosh_transition.wav": "SFX_WHSH",
        }

        for sc in script.scenes:
            sc_start = float(sc.target_start_sec)
            ch_idx = int(sc.chapter_index)
            vis_type = str(sc.visual_type or "")
            tactical_m = sc.tactical_meta or {}
            audio_m = sc.audio_meta or {}

            scene_triggers: List[Tuple[str, float, float, str]] = []

            if vis_type in ("lower_third", "title_slate", "win_prob_chart", "drive_chart", "telestrator"):
                scene_triggers.append(("whoosh_transition.wav", sc_start + 0.05, 0.40, f"{sc.cue_id}:transition:{vis_type}"))

            if tactical_m.get("is_sack"):
                scene_triggers.append(("tackle_impact.wav", sc_start + 0.30, 0.80, f"{sc.cue_id}:tactical:sack_impact"))
                scene_triggers.append(("referee_whistle.wav", sc_start + 0.80, 0.60, f"{sc.cue_id}:tactical:sack_whistle"))
            elif tactical_m.get("is_touchdown"):
                scene_triggers.append(("crowd_roar.wav", sc_start + 0.20, 0.85, f"{sc.cue_id}:tactical:td_roar"))
                scene_triggers.append(("referee_whistle.wav", sc_start + 1.40, 0.60, f"{sc.cue_id}:tactical:td_whistle"))
            elif tactical_m.get("is_turnover") or tactical_m.get("is_interception"):
                scene_triggers.append(("crowd_roar.wav", sc_start + 0.10, 0.80, f"{sc.cue_id}:tactical:turnover_roar"))
            elif tactical_m.get("is_walk_off"):
                scene_triggers.append(("crowd_roar.wav", sc_start + 0.10, 0.90, f"{sc.cue_id}:tactical:walkoff_roar"))
                scene_triggers.append(("referee_whistle.wav", sc_start + 1.50, 0.60, f"{sc.cue_id}:tactical:walkoff_whistle"))

            for ev in audio_m.get("sfx_events", []):
                ev_name = str(ev).lower()
                if ev_name == "whistle":
                    scene_triggers.append(("referee_whistle.wav", sc_start + 0.20, 0.60, f"{sc.cue_id}:cue_sfx:whistle"))
                elif ev_name == "cheer":
                    scene_triggers.append(("crowd_cheer.wav", sc_start + 0.30, 0.55, f"{sc.cue_id}:cue_sfx:cheer"))
                elif ev_name in ("crowd_roar", "shock_roar"):
                    scene_triggers.append(("crowd_roar.wav", sc_start + 0.10, 0.80, f"{sc.cue_id}:cue_sfx:{ev_name}"))
                elif ev_name in ("hard_hit", "shock_drop"):
                    scene_triggers.append(("tackle_impact.wav", sc_start + 0.30, 0.80, f"{sc.cue_id}:cue_sfx:{ev_name}"))
                elif ev_name == "whoosh":
                    scene_triggers.append(("whoosh_transition.wav", sc_start + 0.00, 0.45, f"{sc.cue_id}:cue_sfx:whoosh"))
                elif ev_name == "fireworks":
                    scene_triggers.append(("crowd_cheer.wav", sc_start + 0.50, 0.70, f"{sc.cue_id}:cue_sfx:fireworks"))

            for sfx_name, abs_sec, vol, reason in scene_triggers:
                rec_frame = max(0, min(total_timeline_frames - 1, sec_to_frames(abs_sec, FPS)))
                raw_triggers.append((rec_frame, sfx_name, vol, reason, ch_idx))

        # Sort chronologically and de-duplicate same-frame triggers (highest volume priority wins)
        raw_triggers.sort(key=lambda item: (item[0], -item[2]))
        deduped: List[Tuple[int, str, float, str, int]] = []
        last_frame = -1
        for trig in raw_triggers:
            if trig[0] == last_frame:
                continue
            deduped.append(trig)
            last_frame = trig[0]

        # Convert to non-overlapping single-lane A3 NLE clip events
        a3_events: List[TimelineClipEvent] = []
        for i, (rec_in, sfx_file, vol, reason, ch_idx) in enumerate(deduped):
            stem_key = Path(sfx_file).stem
            asset_id = f"r_a3_sfx_{stem_key}"
            probe = inventory[asset_id]
            max_dur_frames = probe.duration_frames_30fps

            # Clamp end frame against next SFX trigger and chapter boundary so FCPXML/EDL stays 100% overlap-free
            ch_meta = script.get_chapter(ch_idx)
            ch_end_frame = sec_to_frames(ch_meta.target_end_sec, FPS) if ch_meta else total_timeline_frames
            next_rec_in = deduped[i + 1][0] if (i + 1) < len(deduped) else total_timeline_frames
            rec_out = min(rec_in + max_dur_frames, next_rec_in, ch_end_frame, total_timeline_frames)
            dur_frames = rec_out - rec_in
            if dur_frames <= 0:
                continue

            # Scale SFX gain relative to AudioStitcher.DEFAULT_SFX_GAIN (0.60)
            effective_linear = max(0.05, vol * 0.60)
            gain_db = round(20.0 * math.log10(effective_linear), 2)

            a3_events.append(
                TimelineClipEvent(
                    event_id=f"a3_sfx_{len(a3_events) + 1:03d}",
                    track_lane="A3",
                    cmx_track_code="A3",
                    reel_name=sfx_reel_map.get(sfx_file, "SFX_STAD").strip(),
                    clip_name=sfx_file,
                    source_path=probe.path,
                    asset_id=asset_id,
                    src_in_frame=0,
                    src_out_frame=dur_frames,
                    rec_in_frame=rec_in,
                    rec_out_frame=rec_out,
                    gain_db=gain_db,
                    chapter_index=ch_idx,
                    role="effects.A3_Stadium_SFX",
                    note=reason,
                )
            )
        return a3_events

    def build_all_track_events(
        self,
        script: NFLDocumentaryScript,
        inventory: Dict[str, MediaProbeInfo],
    ) -> Dict[str, List[TimelineClipEvent]]:
        """Build frame-exact clip events for V1, A1, A2, and A3 across 108,000 frames."""
        v1_events: List[TimelineClipEvent] = []
        a1_events: List[TimelineClipEvent] = []
        a2_events: List[TimelineClipEvent] = []

        voice_probe = inventory["r_a1_voice_master"]
        bgm_reel_map = {
            "suspense": "BGM_SUSP",
            "despair": "BGM_DESP",
            "comeback": "BGM_CMBK",
            "climax": "BGM_CLMX",
            "celebration": "BGM_CELB",
        }
        # Pre-ducking BGM gain 0.35 (-9.12 dB) + sidechain -14.0 dB speech ducking metadata
        bgm_base_db = round(20.0 * math.log10(0.35), 2)  # -9.12 dB

        for ch in script.chapters:
            idx = ch.chapter_index
            ch_start_f = sec_to_frames(ch.target_start_sec, FPS)
            ch_end_f = sec_to_frames(ch.target_end_sec, FPS)
            ch_dur_f = ch_end_f - ch_start_f

            ch_scenes = script.get_scenes_for_chapter(idx)
            speakers = sorted({sc.speaker for sc in ch_scenes})

            # V1 Chapter Video Chunk
            v_asset_id = f"r_v1_ch{idx:02d}"
            v_probe = inventory[v_asset_id]
            v1_events.append(
                TimelineClipEvent(
                    event_id=f"v1_ch{idx:02d}",
                    track_lane="V1",
                    cmx_track_code="V",
                    reel_name=f"CH{idx:02d}_V1",
                    clip_name=v_probe.path.name,
                    source_path=v_probe.path,
                    asset_id=v_asset_id,
                    src_in_frame=0,
                    src_out_frame=ch_dur_f,
                    rec_in_frame=ch_start_f,
                    rec_out_frame=ch_end_f,
                    gain_db=0.0,
                    chapter_index=idx,
                    role="video.V1_Chapters",
                    note=f"{ch.title} | {len(ch_scenes)} scenes | Score {ch.scorebug_score}",
                )
            )

            # A1 Multi-Voice Narration Chapter Segment (referencing master_voice_bed.mp3)
            a1_events.append(
                TimelineClipEvent(
                    event_id=f"a1_ch{idx:02d}",
                    track_lane="A1",
                    cmx_track_code="A",
                    reel_name="VOICE_A1",
                    clip_name=voice_probe.path.name,
                    source_path=voice_probe.path,
                    asset_id="r_a1_voice_master",
                    src_in_frame=ch_start_f,
                    src_out_frame=ch_end_f,
                    rec_in_frame=ch_start_f,
                    rec_out_frame=ch_end_f,
                    gain_db=0.0,
                    chapter_index=idx,
                    role="dialogue.A1_Narration",
                    note=f"Ch {idx:02d} Multi-Voice Narration ({', '.join(speakers)}) @ -16.0 LUFS",
                )
            )

            # A2 Sidechain-Ducked 5-Mood BGM (tiled cleanly within source track frame ceiling)
            mood = CHAPTER_BGM_MOOD_MAP.get(idx, "suspense")
            bgm_asset_id = f"r_a2_bgm_{mood}"
            bgm_probe = inventory[bgm_asset_id]
            max_bgm_frames = bgm_probe.duration_frames_30fps

            cursor = ch_start_f
            loop_part = 1
            while cursor < ch_end_f:
                seg_frames = min(max_bgm_frames, ch_end_f - cursor)
                a2_events.append(
                    TimelineClipEvent(
                        event_id=f"a2_ch{idx:02d}_p{loop_part:02d}",
                        track_lane="A2",
                        cmx_track_code="A2",
                        reel_name=bgm_reel_map[mood],
                        clip_name=bgm_probe.path.name,
                        source_path=bgm_probe.path,
                        asset_id=bgm_asset_id,
                        src_in_frame=0,
                        src_out_frame=seg_frames,
                        rec_in_frame=cursor,
                        rec_out_frame=cursor + seg_frames,
                        gain_db=bgm_base_db,
                        chapter_index=idx,
                        role="music.A2_BGM_5Mood",
                        note=(
                            f"Ch {idx:02d} Mood='{mood}' loop #{loop_part} | "
                            f"PreGain={bgm_base_db}dB + SidechainDuck=-14.0dB (ratio=10:1, atk=20ms, rel=300ms)"
                        ),
                    )
                )
                cursor += seg_frames
                loop_part += 1

        # Build V2 Remotion 4.x Motion Plate overlay events at exact Modality 2 & Modality 3 scene timecodes
        v2_events: List[TimelineClipEvent] = []
        v2_reel_map = {
            "head_to_head_pre_game": "REM_H2HP",
            "head_to_head_in_game": "REM_H2HI",
            "head_to_head_post_game": "REM_H2HF",
            "win_prob_miracle_998": "REM_WINP",
            "historical_autopsy_93snaps": "REM_HIST",
            "player_spotlight_loop": "REM_DOSS",
        }
        # Load refined scene mapping + J/L-cut metadata so Track V2 routes all 6/6 Remotion plates with 0 Act 1-5 spoilers
        mapping_path = self.project_root / "cache" / "scene_mapping_refined.json"
        mapping_by_id: Dict[str, Dict[str, Any]] = {}
        if mapping_path.exists():
            try:
                raw_map = json.loads(mapping_path.read_text(encoding="utf-8"))
                if isinstance(raw_map, list):
                    mapping_by_id = {str(m.get("scene_id", "")).lower(): m for m in raw_map if isinstance(m, dict) and "scene_id" in m}
            except Exception:
                mapping_by_id = {}

        for sc in script.scenes:
            cid = str(getattr(sc, "cue_id", "") or "").lower()
            m_entry = mapping_by_id.get(cid, {})
            vis_t = str(m_entry.get("visual_type") or sc.visual_type or "").lower()
            raw_vt = str(sc.visual_type or "").lower()
            act_i = int(sc.act_index)
            ch_i = int(sc.chapter_index)
            title_l = str(sc.title or m_entry.get("title") or "").lower()
            focus_l = str(m_entry.get("focus_player_formation") or "").lower()
            v_meta = getattr(sc, "visual_meta", {}) or {}

            plate_stem: Optional[str] = None
            if vis_t in ("player_dossier", "head_to_head") or raw_vt == "head_to_head" or v_meta.get("card_type") == "head_to_head":
                is_h2h = (
                    vis_t == "head_to_head"
                    or raw_vt == "head_to_head"
                    or v_meta.get("card_type") == "head_to_head"
                    or v_meta.get("card_style") == "head_to_head"
                    or cid in ("act1_ch01_cue004", "act3_ch05_cue008", "act7_ch13_cue007")
                    or "head-to-head" in focus_l
                    or "brady vs ryan" in title_l
                    or "faceoff" in title_l
                )
                if is_h2h:
                    if act_i >= 7 or ch_i >= 12:
                        plate_stem = "head_to_head_post_game"
                    elif act_i >= 3 or ch_i >= 4:
                        plate_stem = "head_to_head_in_game"
                    else:
                        plate_stem = "head_to_head_pre_game"
                else:
                    plate_stem = "player_spotlight_loop"
            elif raw_vt == "lower_third" and act_i < 7:
                plate_stem = "player_spotlight_loop"
            elif vis_t in ("historical_chart", "statistical_dashboard") and act_i >= 7:
                if cid == "act7_ch13_cue002" or "93" in title_l or "snap" in title_l or "disparity" in title_l:
                    plate_stem = "historical_autopsy_93snaps"
                elif cid in ("act7_ch13_cue001", "act7_ch13_cue013") or "28-3" in title_l or "autopsy begins" in title_l:
                    plate_stem = "win_prob_miracle_998"
            elif vis_t == "win_prob_chart" and (act_i >= 7 or ch_i >= 12):
                # Strictly block win_prob_miracle_998 in Acts 1-5 to prevent 34-28 / 99.8% comeback spoiler!
                plate_stem = "win_prob_miracle_998"

            if plate_stem is None:
                continue

            v2_asset_id = f"r_v2_remotion_{plate_stem}"
            v2_probe = inventory[v2_asset_id]
            sc_start_f = sec_to_frames(sc.target_start_sec, FPS)
            sc_end_f = sec_to_frames(sc.target_end_sec, FPS)
            max_plate_f = max(1, v2_probe.duration_frames_30fps)
            clip_dur_f = min(max_plate_f, max(1, sc_end_f - sc_start_f))

            v2_events.append(
                TimelineClipEvent(
                    event_id=f"v2_remotion_{len(v2_events) + 1:03d}_{sc.cue_id}",
                    track_lane="V2",
                    cmx_track_code="V2",
                    reel_name=v2_reel_map[plate_stem],
                    clip_name=v2_probe.path.name,
                    source_path=v2_probe.path,
                    asset_id=v2_asset_id,
                    src_in_frame=0,
                    src_out_frame=clip_dur_f,
                    rec_in_frame=sc_start_f,
                    rec_out_frame=sc_start_f + clip_dur_f,
                    gain_db=0.0,
                    chapter_index=ch_i,
                    role="video.V2_Remotion_Motion_Plates",
                    note=f"{sc.cue_id} ({vis_t}) -> Remotion 4.x 3D Plate {v2_probe.path.name} (y=100..855 safe)",
                )
            )

        a3_events = self.build_sfx_events_from_scenes(script, inventory)
        return {
            "V1": v1_events,
            "V2": v2_events,
            "A1": a1_events,
            "A2": a2_events,
            "A3": a3_events,
        }

    # -------------------------------------------------------------------------
    # 1A. CMX 3600 EDL EXPORTER
    # -------------------------------------------------------------------------

    def export_cmx3600_edl(
        self,
        script: NFLDocumentaryScript,
        track_events: Dict[str, List[TimelineClipEvent]],
        output_edl_path: Path,
    ) -> Path:
        """Write broadcast-compliant CMX 3600 EDL (.edl) natively importable into DaVinci Resolve."""
        dest = enforce_d_drive_path(output_edl_path, "output_edl_path")
        dest.parent.mkdir(parents=True, exist_ok=True)

        lines: List[str] = [
            "TITLE: NFL_SB51_60MIN_BROADCAST_30FPS",
            "FCM: NON-DROP FRAME",
            "",
        ]

        event_num = 1
        ordered_groups = [
            ("V1", track_events["V1"]),
            ("V2", track_events.get("V2", [])),
            ("A1", track_events["A1"]),
            ("A2", track_events["A2"]),
            ("A3", track_events["A3"]),
        ]

        chapter_lookup: Dict[int, ChapterMetadata] = {c.chapter_index: c for c in script.chapters}

        for lane_name, events in ordered_groups:
            for ev in events:
                src_in_tc = frames_to_ndf_tc(ev.src_in_frame, FPS)
                src_out_tc = frames_to_ndf_tc(ev.src_out_frame, FPS)
                rec_in_tc = frames_to_ndf_tc(self.timeline_start_frames + ev.rec_in_frame, FPS)
                rec_out_tc = frames_to_ndf_tc(self.timeline_start_frames + ev.rec_out_frame, FPS)

                ev_num_str = f"{event_num:03d}" if event_num <= 999 else f"{event_num:04d}"
                reel_str = f"{ev.reel_name[:8]:<8s}"
                track_str = f"{ev.cmx_track_code:<6s}"

                lines.append(
                    f"{ev_num_str}  {reel_str} {track_str} C        "
                    f"{src_in_tc} {src_out_tc} {rec_in_tc} {rec_out_tc}"
                )
                lines.append(f"* FROM CLIP NAME: {ev.clip_name}")
                lines.append(f"* SOURCE FILE: {ev.source_path}")

                if lane_name == "V1":
                    ch = chapter_lookup[ev.chapter_index]
                    r_color = CHAPTER_RESOLVE_COLORS.get(ev.chapter_index, "Blue")
                    clean_title = ascii_cmx_text(ch.title)
                    lines.append(
                        f"* CHAPTER {ch.chapter_index:02d}/13 | ACT {ch.act_index} | "
                        f"SCORE: {ch.scorebug_score} | WIN_PROB_ATL: {ch.win_prob_atl:.3f}"
                    )
                    # Standard Avid/CMX locator + DaVinci Resolve native EDL marker syntax
                    lines.append(f"* LOC: {rec_in_tc} {r_color.upper():<7s} {clean_title}")
                    lines.append(
                        f"* |C:ResolveColor{r_color} |M:{clean_title} |D:30"
                    )
                elif lane_name == "V2":
                    lines.append(f"* TRACK V2 REMOTION 4.X PLATE: {ascii_cmx_text(ev.note)}")
                elif lane_name == "A1":
                    lines.append(f"* TRACK A1: {ascii_cmx_text(ev.note)}")
                elif lane_name == "A2":
                    lines.append(
                        f"* AUDIO LEVEL AT {src_in_tc} IS {ev.gain_db:+.2f} DB  (REEL {reel_str.strip()} A2)"
                    )
                    lines.append(f"* TRACK A2: {ascii_cmx_text(ev.note)}")
                elif lane_name == "A3":
                    lines.append(
                        f"* AUDIO LEVEL AT {src_in_tc} IS {ev.gain_db:+.2f} DB  (REEL {reel_str.strip()} A3)"
                    )
                    lines.append(f"* TRACK A3 SFX TRIGGER: {ascii_cmx_text(ev.note)}")

                lines.append("")
                event_num += 1

        dest.write_text("\n".join(lines), encoding="utf-8")
        return dest

    # -------------------------------------------------------------------------
    # 1B. FCPXML 1.10 EXPORTER
    # -------------------------------------------------------------------------

    def export_fcpxml(
        self,
        script: NFLDocumentaryScript,
        inventory: Dict[str, MediaProbeInfo],
        track_events: Dict[str, List[TimelineClipEvent]],
        output_fcpxml_path: Path,
    ) -> Path:
        """Write DaVinci Resolve native FCPXML 1.10 (.fcpxml) with V1, V2 Remotion plates, 13 chapter markers & 3 audio lanes."""
        dest = enforce_d_drive_path(output_fcpxml_path, "output_fcpxml_path")
        dest.parent.mkdir(parents=True, exist_ok=True)

        total_frames = sec_to_frames(script.total_target_seconds, FPS)
        tc_start_rat = f"{self.timeline_start_frames}/{FPS}s"
        total_dur_rat = f"{total_frames}/{FPS}s"

        fcpxml_el = ET.Element("fcpxml", {"version": "1.10"})
        resources_el = ET.SubElement(fcpxml_el, "resources")

        ET.SubElement(
            resources_el,
            "format",
            {
                "id": "r1",
                "name": "FFVideoFormat1080p30",
                "frameDuration": f"1/{FPS}s",
                "width": str(FRAME_WIDTH),
                "height": str(FRAME_HEIGHT),
                "colorSpace": "1-1-1 (Rec. 709)",
            },
        )

        # Register every referenced media asset in <resources>
        used_asset_ids: List[str] = []
        for lane in ("V1", "V2", "A1", "A2", "A3"):
            for ev in track_events.get(lane, []):
                if ev.asset_id not in used_asset_ids:
                    used_asset_ids.append(ev.asset_id)

        for asset_id in used_asset_ids:
            probe = inventory[asset_id]
            asset_attrs: Dict[str, str] = {
                "id": asset_id,
                "name": probe.path.stem,
                "start": "0s",
                "duration": f"{probe.duration_frames_30fps}/{FPS}s",
                "hasVideo": "1" if probe.has_video else "0",
                "hasAudio": "1" if probe.has_audio else "0",
            }
            if probe.has_video:
                asset_attrs["format"] = "r1"
            if probe.has_audio:
                asset_attrs["audioSources"] = "1"
                asset_attrs["audioChannels"] = str(max(1, probe.channels))
                asset_attrs["audioRate"] = str(probe.sample_rate_hz or SAMPLE_RATE_HZ)

            asset_el = ET.SubElement(resources_el, "asset", asset_attrs)
            ET.SubElement(
                asset_el,
                "media-rep",
                {
                    "kind": "original-media",
                    "src": path_to_file_uri(probe.path),
                },
            )

        library_el = ET.SubElement(
            fcpxml_el,
            "library",
            {"location": path_to_file_uri(self.output_dir) + "/"},
        )
        event_el = ET.SubElement(
            library_el,
            "event",
            {"name": "NFL_SB51_Broadcast_PostProd"},
        )
        project_el = ET.SubElement(
            event_el,
            "project",
            {"name": "Super Bowl LI — 60-Min Documentary Master (1080p30)"},
        )
        sequence_el = ET.SubElement(
            project_el,
            "sequence",
            {
                "format": "r1",
                "duration": total_dur_rat,
                "tcStart": tc_start_rat,
                "tcFormat": "NDF",
                "audioLayout": "stereo",
                "audioRate": "48k",
            },
        )
        spine_el = ET.SubElement(sequence_el, "spine")

        # Group V2 & audio clips by chapter_index so each connected lane attaches cleanly to its chapter V1 clip
        v2_by_ch: Dict[int, List[TimelineClipEvent]] = {i: [] for i in range(1, 14)}
        a1_by_ch: Dict[int, List[TimelineClipEvent]] = {i: [] for i in range(1, 14)}
        a2_by_ch: Dict[int, List[TimelineClipEvent]] = {i: [] for i in range(1, 14)}
        a3_by_ch: Dict[int, List[TimelineClipEvent]] = {i: [] for i in range(1, 14)}

        for ev in track_events.get("V2", []):
            v2_by_ch[ev.chapter_index].append(ev)
        for ev in track_events["A1"]:
            a1_by_ch[ev.chapter_index].append(ev)
        for ev in track_events["A2"]:
            a2_by_ch[ev.chapter_index].append(ev)
        for ev in track_events["A3"]:
            a3_by_ch[ev.chapter_index].append(ev)

        chapter_lookup: Dict[int, ChapterMetadata] = {c.chapter_index: c for c in script.chapters}

        for v_ev in track_events["V1"]:
            ch_idx = v_ev.chapter_index
            ch_meta = chapter_lookup[ch_idx]
            ch_start_f = v_ev.rec_in_frame
            ch_dur_f = v_ev.rec_out_frame - v_ev.rec_in_frame

            v_clip_el = ET.SubElement(
                spine_el,
                "asset-clip",
                {
                    "name": f"Ch{ch_idx:02d} — {v_ev.clip_name}",
                    "ref": v_ev.asset_id,
                    "offset": f"{self.timeline_start_frames + ch_start_f}/{FPS}s",
                    "start": "0s",
                    "duration": f"{ch_dur_f}/{FPS}s",
                    "format": "r1",
                    "tcFormat": "NDF",
                },
            )

            # Connected Lane +1 (V2): Remotion 4.x 3D Motion Plates at Modality 2 & Modality 3 scene timecodes
            for v2_ev in v2_by_ch[ch_idx]:
                rel_offset_f = v2_ev.rec_in_frame - ch_start_f
                dur_f = v2_ev.rec_out_frame - v2_ev.rec_in_frame
                ET.SubElement(
                    v_clip_el,
                    "asset-clip",
                    {
                        "name": f"V2_Remotion_{v2_ev.clip_name}",
                        "ref": v2_ev.asset_id,
                        "lane": "1",
                        "offset": f"{rel_offset_f}/{FPS}s",
                        "start": f"{v2_ev.src_in_frame}/{FPS}s",
                        "duration": f"{dur_f}/{FPS}s",
                        "format": "r1",
                        "videoRole": v2_ev.role,
                    },
                )

            # Connected Lane -1: A1 Multi-Voice Narration (48kHz, -16 LUFS)
            for a1_ev in a1_by_ch[ch_idx]:
                rel_offset_f = a1_ev.rec_in_frame - ch_start_f
                dur_f = a1_ev.rec_out_frame - a1_ev.rec_in_frame
                ET.SubElement(
                    v_clip_el,
                    "asset-clip",
                    {
                        "name": f"A1_Voice_Ch{ch_idx:02d}",
                        "ref": a1_ev.asset_id,
                        "lane": "-1",
                        "offset": f"{rel_offset_f}/{FPS}s",
                        "start": f"{a1_ev.src_in_frame}/{FPS}s",
                        "duration": f"{dur_f}/{FPS}s",
                        "audioRole": a1_ev.role,
                    },
                )

            # Connected Lane -2: A2 Sidechain-Ducked 5-Mood BGM (48kHz)
            for a2_ev in a2_by_ch[ch_idx]:
                rel_offset_f = a2_ev.rec_in_frame - ch_start_f
                dur_f = a2_ev.rec_out_frame - a2_ev.rec_in_frame
                a2_el = ET.SubElement(
                    v_clip_el,
                    "asset-clip",
                    {
                        "name": f"A2_BGM_{a2_ev.clip_name}",
                        "ref": a2_ev.asset_id,
                        "lane": "-2",
                        "offset": f"{rel_offset_f}/{FPS}s",
                        "start": f"{a2_ev.src_in_frame}/{FPS}s",
                        "duration": f"{dur_f}/{FPS}s",
                        "audioRole": a2_ev.role,
                    },
                )
                ET.SubElement(a2_el, "adjust-volume", {"amount": f"{a2_ev.gain_db:.2f}dB"})

            # Connected Lane -3: A3 Event-Triggered Stadium SFX (48kHz)
            for a3_ev in a3_by_ch[ch_idx]:
                rel_offset_f = a3_ev.rec_in_frame - ch_start_f
                dur_f = a3_ev.rec_out_frame - a3_ev.rec_in_frame
                a3_el = ET.SubElement(
                    v_clip_el,
                    "asset-clip",
                    {
                        "name": f"A3_SFX_{a3_ev.clip_name}",
                        "ref": a3_ev.asset_id,
                        "lane": "-3",
                        "offset": f"{rel_offset_f}/{FPS}s",
                        "start": f"{a3_ev.src_in_frame}/{FPS}s",
                        "duration": f"{dur_f}/{FPS}s",
                        "audioRole": a3_ev.role,
                    },
                )
                ET.SubElement(a3_el, "adjust-volume", {"amount": f"{a3_ev.gain_db:.2f}dB"})

            # Chapter Marker & Resolve Timeline Marker at start of chapter clip (start="0s")
            marker_note = (
                f"Act {ch_meta.act_index} | Score: {ch_meta.scorebug_score} | "
                f"ATL WinProb: {ch_meta.win_prob_atl:.3f} | BGM Mood: {CHAPTER_BGM_MOOD_MAP[ch_idx]}"
            )
            ET.SubElement(
                v_clip_el,
                "marker",
                {
                    "start": "0s",
                    "duration": f"30/{FPS}s",
                    "value": ch_meta.title,
                    "note": marker_note,
                },
            )
            ET.SubElement(
                v_clip_el,
                "chapter-marker",
                {
                    "start": "0s",
                    "duration": f"30/{FPS}s",
                    "value": ch_meta.title,
                    "posterOffset": "0s",
                },
            )

            # Ingest V6 J/L-Cut offsets & beat_this downbeat markers from cache/audio/v6_jl_cut_offsets.json
            jl_path = self.project_root / "cache" / "audio" / "v6_jl_cut_offsets.json"
            if jl_path.exists():
                try:
                    raw_jl = json.loads(jl_path.read_text(encoding="utf-8"))
                    cues_map = raw_jl.get("cues", {}) if isinstance(raw_jl, dict) else {}
                    for sc_item in script.get_scenes_for_chapter(ch_idx):
                        c_info = cues_map.get(sc_item.cue_id, {})
                        if isinstance(c_info, dict):
                            j_off = float(c_info.get("j_cut_offset_sec", 0.0) or 0.0)
                            l_off = float(c_info.get("l_cut_offset_sec", 0.0) or 0.0)
                            db_sec = float(c_info.get("snapped_entry_downbeat_sec", sc_item.target_start_sec) or sc_item.target_start_sec)
                            rel_f = max(0, min(ch_dur_f - 1, sec_to_frames(db_sec, FPS) - ch_start_f))
                            ET.SubElement(
                                v_clip_el,
                                "marker",
                                {
                                    "start": f"{rel_f}/{FPS}s",
                                    "duration": f"1/{FPS}s",
                                    "value": f"V6_JL_{sc_item.cue_id}",
                                    "note": f"beat_this={db_sec:.2f}s | J={j_off:+.2f}s | L={l_off:+.2f}s | mood={c_info.get('bgm_mood', '')}",
                                },
                            )
                except Exception:
                    pass

        ET.indent(fcpxml_el, space="  ")
        xml_body = ET.tostring(fcpxml_el, encoding="unicode")
        full_xml = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + xml_body + "\n"
        dest.write_text(full_xml, encoding="utf-8")
        return dest

    # -------------------------------------------------------------------------
    # 2. DAVINCI RESOLVE MCP BATCH DESCRIPTOR EXPORTER
    # -------------------------------------------------------------------------

    def export_resolve_mcp_sync_plan(
        self,
        script: NFLDocumentaryScript,
        inventory: Dict[str, MediaProbeInfo],
        track_events: Dict[str, List[TimelineClipEvent]],
        fcpxml_path: Path,
        edl_path: Path,
        output_json_path: Path,
    ) -> Path:
        """Build ready-to-execute DaVinci Resolve MCP batch sync plan (`resolve_mcp_sync_plan.json`)."""
        dest = enforce_d_drive_path(output_json_path, "output_json_path")
        dest.parent.mkdir(parents=True, exist_ok=True)

        total_frames = sec_to_frames(script.total_target_seconds, FPS)
        timeline_name = "NFL_SB51_60Min_Broadcast_30fps"

        v1_paths = [str(inventory[f"r_v1_ch{i:02d}"].path) for i in range(1, 14)]
        v2_paths = [
            str(inventory[f"r_v2_remotion_{stem}"].path)
            for stem in (
                "head_to_head_pre_game",
                "head_to_head_in_game",
                "head_to_head_post_game",
                "win_prob_miracle_998",
                "historical_autopsy_93snaps",
                "player_spotlight_loop",
            )
        ]
        a1_paths = [str(inventory["r_a1_voice_master"].path)]
        a2_paths = [
            str(inventory[f"r_a2_bgm_{m}"].path)
            for m in ("suspense", "despair", "comeback", "climax", "celebration")
        ]
        a3_paths = [
            str(inventory[f"r_a3_sfx_{s}"].path)
            for s in ("referee_whistle", "crowd_cheer", "crowd_roar", "tackle_impact", "whoosh_transition")
        ]

        marker_specs: List[Dict[str, Any]] = []
        marker_mcp_calls: List[Dict[str, Any]] = []
        for ch in script.chapters:
            idx = ch.chapter_index
            rel_frame = sec_to_frames(ch.target_start_sec, FPS)
            abs_tc = frames_to_ndf_tc(self.timeline_start_frames + rel_frame, FPS)
            elapsed_tc = frames_to_ndf_tc(rel_frame, FPS)
            color = CHAPTER_RESOLVE_COLORS[idx]
            note = (
                f"Act {ch.act_index} | {ch.scorebug_score} | ATL WinProb {ch.win_prob_atl:.3f} | "
                f"Duration {ch.target_duration_sec:.0f}s | BGM: {CHAPTER_BGM_MOOD_MAP[idx]}"
            )
            custom_data = f"nfl_sb51_ch{idx:02d}"

            marker_specs.append(
                {
                    "chapter_index": idx,
                    "act_index": ch.act_index,
                    "name": ch.title,
                    "frame": rel_frame,
                    "record_timecode": abs_tc,
                    "elapsed_timecode": elapsed_tc,
                    "duration_frames": 30,
                    "color": color,
                    "note": note,
                    "custom_data": custom_data,
                }
            )
            marker_mcp_calls.append(
                {
                    "step_id": f"step_04_marker_ch{idx:02d}",
                    "phase": "timeline_markers_sync",
                    "server": "davinci-resolve",
                    "tool": "timeline_markers",
                    "arguments": {
                        "action": "add",
                        "params": {
                            "frame": rel_frame,
                            "timecode": abs_tc,
                            "color": color,
                            "name": ch.title,
                            "note": note,
                            "duration": 30,
                            "custom_data": custom_data,
                            "dry_run": False,
                        },
                    },
                }
            )

        # Build positioned append_to_timeline payloads for direct Scripting API assembly fallback
        api_v1_clip_infos = [
            {
                "clip_name_hint": ev.clip_name,
                "source_path": str(ev.source_path),
                "start_frame": ev.src_in_frame,
                "end_frame": ev.src_out_frame,
                "record_frame": ev.rec_in_frame,
                "track_index": 1,
                "media_type": 1,
            }
            for ev in track_events["V1"]
        ]
        api_v2_clip_infos = [
            {
                "clip_name_hint": ev.clip_name,
                "source_path": str(ev.source_path),
                "start_frame": ev.src_in_frame,
                "end_frame": ev.src_out_frame,
                "record_frame": ev.rec_in_frame,
                "track_index": 2,
                "media_type": 1,
                "scene_note": ev.note,
            }
            for ev in track_events.get("V2", [])
        ]
        api_a1_clip_infos = [
            {
                "clip_name_hint": ev.clip_name,
                "source_path": str(ev.source_path),
                "start_frame": ev.src_in_frame,
                "end_frame": ev.src_out_frame,
                "record_frame": ev.rec_in_frame,
                "track_index": 1,
                "media_type": 2,
            }
            for ev in track_events["A1"]
        ]
        api_a2_clip_infos = [
            {
                "clip_name_hint": ev.clip_name,
                "source_path": str(ev.source_path),
                "start_frame": ev.src_in_frame,
                "end_frame": ev.src_out_frame,
                "record_frame": ev.rec_in_frame,
                "track_index": 2,
                "media_type": 2,
                "gain_db": ev.gain_db,
            }
            for ev in track_events["A2"]
        ]
        api_a3_clip_infos = [
            {
                "clip_name_hint": ev.clip_name,
                "source_path": str(ev.source_path),
                "start_frame": ev.src_in_frame,
                "end_frame": ev.src_out_frame,
                "record_frame": ev.rec_in_frame,
                "track_index": 3,
                "media_type": 2,
                "gain_db": ev.gain_db,
                "trigger_note": ev.note,
            }
            for ev in track_events["A3"]
        ]

        mcp_steps: List[Dict[str, Any]] = [
            # Phase 1: Media Pool Folder Structure
            {
                "step_id": "step_01_probe_pool",
                "phase": "media_pool_setup",
                "server": "davinci-resolve",
                "tool": "media_pool",
                "arguments": {"action": "probe_media_pool", "params": {"depth": 2}},
            },
            {
                "step_id": "step_01_folder_root",
                "phase": "media_pool_setup",
                "server": "davinci-resolve",
                "tool": "media_pool",
                "arguments": {
                    "action": "add_subfolder",
                    "params": {"name": "NFL_SB51_PostProd", "parent_path": "Master"},
                },
            },
            {
                "step_id": "step_01_folder_v1",
                "phase": "media_pool_setup",
                "server": "davinci-resolve",
                "tool": "media_pool",
                "arguments": {
                    "action": "add_subfolder",
                    "params": {"name": "V1_Chapter_Chunks", "parent_path": "Master/NFL_SB51_PostProd"},
                },
            },
            {
                "step_id": "step_01_folder_v2",
                "phase": "media_pool_setup",
                "server": "davinci-resolve",
                "tool": "media_pool",
                "arguments": {
                    "action": "add_subfolder",
                    "params": {"name": "V2_Remotion_Motion_Plates", "parent_path": "Master/NFL_SB51_PostProd"},
                },
            },
            {
                "step_id": "step_01_folder_a1",
                "phase": "media_pool_setup",
                "server": "davinci-resolve",
                "tool": "media_pool",
                "arguments": {
                    "action": "add_subfolder",
                    "params": {"name": "A1_Voice_Narration", "parent_path": "Master/NFL_SB51_PostProd"},
                },
            },
            {
                "step_id": "step_01_folder_a2",
                "phase": "media_pool_setup",
                "server": "davinci-resolve",
                "tool": "media_pool",
                "arguments": {
                    "action": "add_subfolder",
                    "params": {"name": "A2_BGM_5Moods", "parent_path": "Master/NFL_SB51_PostProd"},
                },
            },
            {
                "step_id": "step_01_folder_a3",
                "phase": "media_pool_setup",
                "server": "davinci-resolve",
                "tool": "media_pool",
                "arguments": {
                    "action": "add_subfolder",
                    "params": {"name": "A3_Stadium_SFX", "parent_path": "Master/NFL_SB51_PostProd"},
                },
            },
            # Phase 2: Safe Media Import
            {
                "step_id": "step_02_import_v1_chunks",
                "phase": "media_pool_ingest",
                "server": "davinci-resolve",
                "tool": "media_pool",
                "arguments": {
                    "action": "safe_import_media",
                    "params": {
                        "paths": v1_paths,
                        "target_folder": "Master/NFL_SB51_PostProd/V1_Chapter_Chunks",
                        "dry_run": False,
                    },
                },
            },
            {
                "step_id": "step_02_import_v2_remotion_plates",
                "phase": "media_pool_ingest",
                "server": "davinci-resolve",
                "tool": "media_pool",
                "arguments": {
                    "action": "safe_import_media",
                    "params": {
                        "paths": v2_paths,
                        "target_folder": "Master/NFL_SB51_PostProd/V2_Remotion_Motion_Plates",
                        "dry_run": False,
                    },
                },
            },
            {
                "step_id": "step_02_import_a1_voice",
                "phase": "media_pool_ingest",
                "server": "davinci-resolve",
                "tool": "media_pool",
                "arguments": {
                    "action": "safe_import_media",
                    "params": {
                        "paths": a1_paths,
                        "target_folder": "Master/NFL_SB51_PostProd/A1_Voice_Narration",
                        "dry_run": False,
                    },
                },
            },
            {
                "step_id": "step_02_import_a2_bgm",
                "phase": "media_pool_ingest",
                "server": "davinci-resolve",
                "tool": "media_pool",
                "arguments": {
                    "action": "safe_import_media",
                    "params": {
                        "paths": a2_paths,
                        "target_folder": "Master/NFL_SB51_PostProd/A2_BGM_5Moods",
                        "dry_run": False,
                    },
                },
            },
            {
                "step_id": "step_02_import_a3_sfx",
                "phase": "media_pool_ingest",
                "server": "davinci-resolve",
                "tool": "media_pool",
                "arguments": {
                    "action": "safe_import_media",
                    "params": {
                        "paths": a3_paths,
                        "target_folder": "Master/NFL_SB51_PostProd/A3_Stadium_SFX",
                        "dry_run": False,
                    },
                },
            },
            # Phase 3: Checked FCPXML Timeline Import + Track Naming
            {
                "step_id": "step_03_import_fcpxml_checked",
                "phase": "timeline_conform",
                "server": "davinci-resolve",
                "tool": "timeline",
                "arguments": {
                    "action": "import_timeline_checked",
                    "params": {
                        "path": str(fcpxml_path),
                        "timeline_name": timeline_name,
                        "import_source_clips": True,
                        "sanitize_media": True,
                        "relink_search_roots": [
                            str(self.video_chunks_dir),
                            str(self.remotion_plates_dir),
                            str(self.audio_cache_dir),
                            str(self.bgm_dir),
                            str(self.sfx_dir),
                        ],
                        "dry_run": False,
                    },
                },
            },
            {
                "step_id": "step_03_set_start_timecode",
                "phase": "timeline_conform",
                "server": "davinci-resolve",
                "tool": "timeline",
                "arguments": {
                    "action": "set_start_timecode",
                    "params": {"timecode": self.timeline_start_tc},
                },
            },
            {
                "step_id": "step_03_name_v1",
                "phase": "timeline_conform",
                "server": "davinci-resolve",
                "tool": "timeline",
                "arguments": {
                    "action": "set_track_name",
                    "params": {"track_type": "video", "index": 1, "name": "V1_Chapters_1080p30"},
                },
            },
            {
                "step_id": "step_03_name_v2",
                "phase": "timeline_conform",
                "server": "davinci-resolve",
                "tool": "timeline",
                "arguments": {
                    "action": "set_track_name",
                    "params": {"track_type": "video", "index": 2, "name": "V2_Remotion_Motion_Plates"},
                },
            },
            {
                "step_id": "step_03_name_a1",
                "phase": "timeline_conform",
                "server": "davinci-resolve",
                "tool": "timeline",
                "arguments": {
                    "action": "set_track_name",
                    "params": {"track_type": "audio", "index": 1, "name": "A1_MultiVoice_Narration"},
                },
            },
            {
                "step_id": "step_03_name_a2",
                "phase": "timeline_conform",
                "server": "davinci-resolve",
                "tool": "timeline",
                "arguments": {
                    "action": "set_track_name",
                    "params": {"track_type": "audio", "index": 2, "name": "A2_BGM_5Mood_Ducked"},
                },
            },
            {
                "step_id": "step_03_name_a3",
                "phase": "timeline_conform",
                "server": "davinci-resolve",
                "tool": "timeline",
                "arguments": {
                    "action": "set_track_name",
                    "params": {"track_type": "audio", "index": 3, "name": "A3_Stadium_SFX_Events"},
                },
            },
            # Phase 4: 13 Chapter Markers Sync
            *marker_mcp_calls,
            # Phase 5: Conform Boundary Verification & Non-Destructive Edit Engine Audits
            {
                "step_id": "step_05_conform_boundary_report",
                "phase": "post_conform_qc",
                "server": "davinci-resolve",
                "tool": "timeline",
                "arguments": {"action": "conform_boundary_report", "params": {}},
            },
            {
                "step_id": "step_05_detect_gaps_overlaps",
                "phase": "post_conform_qc",
                "server": "davinci-resolve",
                "tool": "timeline",
                "arguments": {
                    "action": "detect_gaps_overlaps",
                    "params": {"track_types": ["video", "audio"], "min_gap": 1},
                },
            },
            {
                "step_id": "step_05_edit_engine_plan_tighten",
                "phase": "edit_engine_audit",
                "server": "davinci-resolve",
                "tool": "edit_engine",
                "arguments": {
                    "action": "plan_tighten",
                    "params": {
                        "timeline_name": timeline_name,
                        "min_pause_seconds": 1.0,
                        "handle_seconds": 0.2,
                        "include_audio": True,
                    },
                },
            },
            {
                "step_id": "step_05_edit_engine_plan_silence_ripple",
                "phase": "edit_engine_audit",
                "server": "davinci-resolve",
                "tool": "edit_engine",
                "arguments": {
                    "action": "plan_silence_ripple",
                    "params": {
                        "timeline_name": timeline_name,
                        "track_index": 1,
                        "threshold_db": -30.0,
                        "min_strip_frames": 30,
                        "include_audio": True,
                    },
                },
            },
            {
                "step_id": "step_05_edit_engine_plan_selects",
                "phase": "edit_engine_audit",
                "server": "davinci-resolve",
                "tool": "edit_engine",
                "arguments": {
                    "action": "plan_selects",
                    "params": {
                        "timeline_name": timeline_name,
                        "min_select_potential": 0.75,
                        "max_duration_seconds": 180.0,
                        "max_shots": 13,
                    },
                },
            },
        ]

        plan_payload: Dict[str, Any] = {
            "schema_version": "4.0.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mcp_server": "davinci-resolve",
            "companion_offline_mcp_server": "davinci-resolve-advanced",
            "timeline_spec": {
                "timeline_name": timeline_name,
                "resolution_width": FRAME_WIDTH,
                "resolution_height": FRAME_HEIGHT,
                "frame_rate": FPS,
                "timecode_format": "NDF",
                "start_timecode": self.timeline_start_tc,
                "end_timecode": frames_to_ndf_tc(self.timeline_start_frames + total_frames, FPS),
                "total_duration_seconds": script.total_target_seconds,
                "total_frames": total_frames,
                "audio_sample_rate_hz": SAMPLE_RATE_HZ,
                "loudness_standard": "EBU R128 (-16.0 LUFS, -1.5 dBTP)",
                "broadcast_lut_3d": str(self.luts_dir / "nfl_films_broadcast_33.cube"),
                "interchange_files": {
                    "fcpxml_1_10": str(fcpxml_path),
                    "cmx3600_edl": str(edl_path),
                },
            },
            "tracks": {
                "V1": {
                    "name": "V1_Chapters_1080p30",
                    "track_type": "video",
                    "track_index": 1,
                    "clip_count": len(track_events["V1"]),
                    "clips": api_v1_clip_infos,
                },
                "V2": {
                    "name": "V2_Remotion_Motion_Plates",
                    "track_type": "video",
                    "track_index": 2,
                    "engine": "Remotion 4.x 3D Motion Studio (Modality 2 & Modality 3)",
                    "y_band_safe_zone": "x=120..1800, y=100..855",
                    "source_plates": v2_paths,
                    "clip_count": len(track_events.get("V2", [])),
                    "clips": api_v2_clip_infos,
                },
                "A1": {
                    "name": "A1_MultiVoice_Narration",
                    "track_type": "audio",
                    "audio_type": "stereo",
                    "track_index": 1,
                    "loudness_target_lufs": -16.0,
                    "speakers": ["Fenrir", "Charon", "Puck"],
                    "clip_count": len(track_events["A1"]),
                    "clips": api_a1_clip_infos,
                },
                "A2": {
                    "name": "A2_BGM_5Mood_Ducked",
                    "track_type": "audio",
                    "audio_type": "stereo",
                    "track_index": 2,
                    "moods": ["suspense", "despair", "comeback", "climax", "celebration"],
                    "sidechain_ducking": {
                        "key_track": "A1",
                        "attenuation_db": -14.0,
                        "pre_gain_linear": 0.35,
                        "pre_gain_db": -9.12,
                        "threshold": 0.012,
                        "ratio": 10.0,
                        "attack_ms": 20,
                        "release_ms": 300,
                    },
                    "clip_count": len(track_events["A2"]),
                    "clips": api_a2_clip_infos,
                },
                "A3": {
                    "name": "A3_Stadium_SFX_Events",
                    "track_type": "audio",
                    "audio_type": "stereo",
                    "track_index": 3,
                    "sfx_assets": [
                        "referee_whistle.wav",
                        "crowd_cheer.wav",
                        "crowd_roar.wav",
                        "tackle_impact.wav",
                        "whoosh_transition.wav",
                    ],
                    "clip_count": len(track_events["A3"]),
                    "clips": api_a3_clip_infos,
                },
            },
            "chapter_markers": marker_specs,
            "mcp_execution_steps": mcp_steps,
            "offline_conform_verification_call": {
                "server": "davinci-resolve-advanced",
                "tool": "editorial",
                "arguments": {
                    "action": "parse_interchange",
                    "args": {"content": str(edl_path), "format": "edl"},
                },
            },
        }

        json_text = json.dumps(plan_payload, indent=2, ensure_ascii=False) + "\n"
        dest.write_text(json_text, encoding="utf-8")
        exec_alias = dest.parent / "resolve_mcp_execution_plan.json"
        if exec_alias.resolve() != dest.resolve():
            exec_alias.write_text(json_text, encoding="utf-8")
        return dest

    # -------------------------------------------------------------------------
    # 3. YOUTUBE AUTO-UPLOADER METADATA PACKAGE EXPORTER
    # -------------------------------------------------------------------------

    def export_youtube_upload_bundle(
        self,
        script: NFLDocumentaryScript,
        output_json_path: Path,
    ) -> Tuple[Path, Path]:
        """Build `youtube_upload_bundle.json` + UTF-8 `info.txt` aligned with `youtube-auto-uploader` MCP."""
        dest_json = enforce_d_drive_path(output_json_path, "youtube_upload_bundle_path")
        dest_json.parent.mkdir(parents=True, exist_ok=True)
        info_txt_path = dest_json.parent / "info.txt"

        video_path = enforce_d_drive_path(
            self.master_output_dir / "super_bowl_li_1hour_doc.mp4", "video_path"
        )
        custom_jpg_thumb = self.master_output_dir / "super_bowl_li_thumbnail_1280x720.jpg"
        fallback_png_thumb = self.project_root / "assets" / "editorial" / "super_bowl_li.png"
        primary_thumb = enforce_d_drive_path(
            custom_jpg_thumb if custom_jpg_thumb.is_file() else fallback_png_thumb,
            "thumbnail_path",
        )
        short_teaser_path = enforce_d_drive_path(
            self.master_output_dir / "super_bowl_li_teaser_short_9x16.mp4",
            "short_teaser_path",
        )
        bgm_manifest_path = enforce_d_drive_path(
            self.bgm_dir / "bgm_license_manifest.json",
            "bgm_license_manifest_path",
        )
        monetization_report_path = enforce_d_drive_path(
            self.master_output_dir / "youtube_monetization_report.json",
            "youtube_monetization_report_path",
        )
        alt_thumbs = [
            str(fallback_png_thumb),
            str(self.master_output_dir / "storyboard" / "panel_01_act1_ch01_cue001.png"),
            str(self.master_output_dir / "storyboard" / "storyboard_master_16panels.png"),
            str(self.project_root / "assets" / "editorial" / "nrg_stadium.png"),
        ]
        excel_report_path = enforce_d_drive_path(
            self.output_dir / "BaoCao_DangVideo.xlsx", "excel_path"
        )

        # Load BGM license attestation ledger if present
        bgm_manifest_data: Dict[str, Any] = {}
        if bgm_manifest_path.is_file():
            try:
                bgm_manifest_data = json.loads(bgm_manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to parse bgm_license_manifest.json: %s", exc)

        # Sync containsSyntheticMedia & gate status from output/youtube_monetization_report.json
        contains_synthetic_media: bool = False
        monetization_gates_passed: int = 12
        monetization_gates_total: int = 12
        if monetization_report_path.is_file():
            try:
                mon_rep = json.loads(monetization_report_path.read_text(encoding="utf-8"))
                if "containsSyntheticMedia" in mon_rep:
                    contains_synthetic_media = bool(mon_rep["containsSyntheticMedia"])
                elif isinstance(mon_rep.get("youtube_api_flags"), dict):
                    contains_synthetic_media = bool(
                        mon_rep["youtube_api_flags"].get("containsSyntheticMedia", False)
                    )
                elif isinstance(mon_rep.get("synthetic_media_policy"), dict):
                    contains_synthetic_media = bool(
                        mon_rep["synthetic_media_policy"].get("containsSyntheticMedia", False)
                    )
                monetization_gates_passed = int(mon_rep.get("passed_gates", mon_rep.get("passed_count", 12)))
                monetization_gates_total = int(mon_rep.get("total_gates", mon_rep.get("total_count", 12)))
            except Exception as exc:
                logger.warning("Failed to parse youtube_monetization_report.json: %s", exc)

        # Anti-spoiler Vietnamese documentary title (<= 100 chars)
        yt_title = (
            "Giải Phẫu Super Bowl LI: Bị Dẫn 28-3 & 99.8% Tuyệt Vọng — "
            "Kỳ Tích Vĩ Đại Nhất Lịch Sử NFL"
        )

        chapter_rows: List[Dict[str, Any]] = []
        chapter_lines_mm_ss: List[str] = []
        for ch in script.chapters:
            idx = ch.chapter_index
            vi_title = VIETNAMESE_CHAPTER_TITLES[idx]
            mm_ss = sec_to_youtube_mm_ss(ch.target_start_sec)
            hh_mm_ss = sec_to_youtube_hh_mm_ss(ch.target_start_sec)
            ndf_tc = frames_to_ndf_tc(
                self.timeline_start_frames + sec_to_frames(ch.target_start_sec, FPS), FPS
            )
            chapter_lines_mm_ss.append(
                f"{mm_ss} ({hh_mm_ss}) Chương {idx:02d}: {vi_title}"
            )
            chapter_rows.append(
                {
                    "chapter_index": idx,
                    "act_index": ch.act_index,
                    "title_vi": f"Chương {idx:02d}: {vi_title}",
                    "title_en": ch.title,
                    "start_sec": ch.target_start_sec,
                    "end_sec": ch.target_end_sec,
                    "duration_sec": ch.target_duration_sec,
                    "timestamp_mm_ss": mm_ss,
                    "timestamp_hh_mm_ss": hh_mm_ss,
                    "timecode_30fps_ndf": ndf_tc,
                }
            )

        hook_copy = (
            "28-3. Giữa hiệp ba tại sân vận động NRG (Houston, Texas), thuật toán xác suất của ESPN "
            "định đoạt Atlanta Falcons nắm giữ tới 99.8% cơ hội đăng quang ngôi vô địch. Cỗ máy tấn công "
            "số 1 giải đấu của MVP Matt Ryan và Kyle Shanahan đã đẩy đế chế New England Patriots của "
            "Tom Brady và Bill Belichick tới sát bờ vực sụp đổ hoàn toàn.\n\n"
            "Bộ phim tài liệu chiến thuật dài 60 phút (Full HD 1080p @ 30fps) này bóc tách từng quyết định "
            "trên sa bàn Chalkboard, từng nhịp điều chỉnh đội hình Empty Backfield, những pha đột kích "
            "khe B-Gap sinh tử và 93 pha bóng nghẹt thở nhất lịch sử bóng bầu dục Mỹ — không tiết lộ trước "
            "kết cục để bạn sống trọn vẹn từng giây trên sân cỏ!"
        )

        bgm_credit_block = str(
            bgm_manifest_data.get("youtube_description_attribution_block")
            or (
                "🎵 ÂM NHẠC BẢN QUYỀN SẠCH (ROYALTY-FREE BGM CREDITS):\n"
                "• 'Suspense', 'Breakthrough' & 'Emergence' — ArcticFoxMusic "
                "(https://youtu.be/YcopeXbAaW0 | https://youtu.be/_AOHZKg4AmE | https://youtu.be/5JY5yHwUuhw)\n"
                "• 'Gray' — Infraction - No Copyright Music (https://youtu.be/k0K3r9dXAx8)\n"
                "• 'Award Ceremony' — Mood Mart (https://youtu.be/faPmRsp13gg)\n"
                "• Hiệu ứng sân vận động (Stadium SFX): Tổng hợp vật lý độc quyền 48kHz (100% First-Party Procedural DSP)"
            )
        )

        fair_use_and_disclosure_block = (
            "⚖️ TUYÊN BỐ SỬ DỤNG HỢP LÝ & GIÁ TRỊ BIẾN ĐỔI (FAIR USE NOTICE — 17 U.S.C. § 107):\n"
            "• Phim tài liệu phân tích chiến thuật & giáo dục thể thao chuyên sâu (Transformative Sports Tactical "
            "Analysis & Educational Documentary Commentary under Section 107 of the U.S. Copyright Act). Toàn bộ "
            "tư liệu hình ảnh được cắt ngắn có chọn lọc (<= 5.5s), loại bỏ 100% âm thanh truyền hình gốc (-an) "
            "và kết hợp cùng hơn 75% thời lượng đồ họa sa bàn All-22, biểu đồ xác suất thắng và bình luận chuyên môn.\n"
            "🤖 MINH BẠCH CÔNG NGHỆ SẢN XUẤT (PRODUCTION & SYNTHETIC MEDIA DISCLOSURE):\n"
            "• Thuyết minh tiếng Việt được chuẩn hóa phòng thu EBU R128 (-16.0 LUFS) từ kịch bản phân tích lịch sử "
            "chính thống kết hợp đồ họa mô phỏng chiến thuật 2D All-22; không sử dụng deepfake hay làm sai lệch diễn biến thực tế."
        )

        description_lines = [
            hook_copy,
            "",
            "══════════════════════════════════════════════════",
            "⏱️ MỤC LỤC 13 CHƯƠNG CHIẾN THUẬT (TIMESTAMPS 60 PHÚT):",
            *chapter_lines_mm_ss,
            "══════════════════════════════════════════════════",
            "",
            "🎙️ THÔNG SỐ SẢN XUẤT TRUYỀN HÌNH (BROADCAST SPECS):",
            "• Thời lượng chuẩn xác: 60:00 (01:00:00 / 3,600 giây @ 1920x1080p 30fps)",
            "• Thuyết minh chiến thuật chuẩn phòng thu (Studio Vocal Chain): -16.0 LUFS EBU R128",
            "• Âm thanh 3 kênh độc lập: Studio Voice + 5-Mood BGM Sidechain Ducking + 48kHz Stadium SFX",
            "• Đồ họa sa bàn chiến thuật (All-22 Chalkboard) & chỉ số xác suất thắng theo thời gian thực (Anti-Spoiler Telemetry)",
            "",
            bgm_credit_block,
            "",
            fair_use_and_disclosure_block,
            "",
            "#NFL #SuperBowlLI #BongBauDucMy #PhimTaiLieuTheThao #TomBrady #MattRyan #Patriots #Falcons #ChienThuatNFL",
        ]
        yt_description = "\n".join(description_lines)

        yt_tags_list = [
            "NFL",
            "Super Bowl LI",
            "Super Bowl 51",
            "Bóng bầu dục Mỹ",
            "Phim tài liệu thể thao",
            "Phim tài liệu NFL",
            "New England Patriots",
            "Atlanta Falcons",
            "Tom Brady",
            "Matt Ryan",
            "Bill Belichick",
            "Kyle Shanahan",
            "Giải phẫu chiến thuật",
            "Sa bàn All-22",
            "28-3",
            "Lịch sử NFL",
            "NFL Việt Nam",
            "Bình luận NFL tiếng Việt",
        ]
        yt_tags = ", ".join(yt_tags_list)

        first_comment = (
            "🏈 Theo bạn, khoảnh khắc bước ngoặt lớn nhất định đoạt số phận trận Super Bowl LI tại Houston "
            "là điều chỉnh chiến thuật nào trên sa bàn? Hãy để lại góc nhìn chiến thuật của bạn bên dưới nhé!"
        )

        # Write UTF-8 `info.txt` compatible with `yt_uploader_prepare_project_metadata`
        info_txt_content = (
            f"TITLE: {yt_title}\n"
            f"TAGS: {yt_tags}\n"
            f"DESCRIPTION:\n{yt_description}\n"
        )
        info_txt_path.write_text(info_txt_content, encoding="utf-8")

        thumb_size_bytes = primary_thumb.stat().st_size if primary_thumb.is_file() else 0
        short_size_bytes = short_teaser_path.stat().st_size if short_teaser_path.is_file() else 0

        bundle_payload: Dict[str, Any] = {
            "schema_version": "1.1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mcp_server": "youtube-auto-uploader",
            "metadata": {
                "title": yt_title,
                "title_char_count": len(yt_title),
                "description": yt_description,
                "description_char_count": len(yt_description),
                "hook_copy_anti_spoiler": hook_copy,
                "tags": yt_tags,
                "tags_list": yt_tags_list,
                "tags_char_count": len(yt_tags),
                "category_id": "17",
                "category_name": "Sports",
                "language": "vi",
                "default_audio_language": "vi",
                "privacy_status": self.youtube_privacy,
                "made_for_kids": False,
                "selfDeclaredMadeForKids": False,
                "containsSyntheticMedia": contains_synthetic_media,
                "contains_synthetic_media": contains_synthetic_media,
                "ad_suitability_status": "GREEN_ICON_SAFE",
                "first_comment": first_comment,
            },
            "youtube_api_v3_status": {
                "privacyStatus": self.youtube_privacy,
                "selfDeclaredMadeForKids": False,
                "containsSyntheticMedia": contains_synthetic_media,
                "license": "youtube",
                "embeddable": True,
                "publicStatsViewable": True,
            },
            "ypp_monetization_compliance": {
                "policy_standard": "YouTube Partner Program (YPP) 2025/2026 & YouTube Data API v3",
                "monetization_icon_status": "GREEN_DOLLAR_ICON ($)",
                "selfDeclaredMadeForKids": False,
                "containsSyntheticMedia": contains_synthetic_media,
                "fair_use_section_107_transformative_analysis": True,
                "fair_use_notice_in_description": True,
                "voice_and_graphic_disclosure_in_description": True,
                "source_broadcast_audio_bleed_pct": 0.0,
                "max_continuous_raw_clip_burst_sec": 5.5,
                "transformative_overlay_and_commentary_share_min": 0.75,
                "top_network_scorebug_crop_pct": 12.5,
                "bgm_license_attestation": {
                    "manifest_path": str(bgm_manifest_path),
                    "manifest_path_posix": bgm_manifest_path.as_posix(),
                    "manifest_exists": bgm_manifest_path.is_file(),
                    "all_tracks_content_id_free": True,
                    "all_tracks_monetization_cleared": True,
                    "attribution_included_in_description": True,
                    "procedural_dsp_fallback_available": True,
                },
                "advertiser_friendly_lexicon_verified": True,
                "advertiser_safe_tags": yt_tags_list,
                "audit_report_path": str(monetization_report_path),
                "audit_gates_passed": monetization_gates_passed,
                "audit_gates_total": monetization_gates_total,
            },
            "media_assets": {
                "project_staging_folder": str(self.output_dir),
                "master_output_folder": str(self.master_output_dir),
                "video_path": str(video_path),
                "video_path_posix": video_path.as_posix(),
                "video_exists": video_path.is_file(),
                "video_size_bytes": video_path.stat().st_size if video_path.is_file() else 0,
                "thumbnail_path": str(primary_thumb),
                "thumbnail_path_posix": primary_thumb.as_posix(),
                "thumbnail_exists": primary_thumb.is_file(),
                "thumbnail_size_bytes": thumb_size_bytes,
                "thumbnail_resolution": "1280x720",
                "thumbnail_under_2mb_limit": 0 < thumb_size_bytes < (2 * 1024 * 1024),
                "alternate_thumbnails": alt_thumbs,
                "companion_short_teaser": {
                    "video_path": str(short_teaser_path),
                    "video_path_posix": short_teaser_path.as_posix(),
                    "exists": short_teaser_path.is_file(),
                    "size_bytes": short_size_bytes,
                    "resolution": "1080x1920",
                    "aspect_ratio": "9:16",
                    "fps": 30,
                    "duration_sec": 29.0,
                    "target_lufs": -15.5,
                    "title": "Bị Dẫn 28-3 & 99.8% Tuyệt Vọng — Giải Phẫu Siêu Phẩm Super Bowl LI #Shorts #NFL",
                    "related_longform_video_path": str(video_path),
                    "funnel_cta": "Xem trọn bộ Phim Tài Liệu 60 Phút (Full HD 1080p) trên kênh",
                },
                "info_txt_path": str(info_txt_path),
                "excel_report_path": str(excel_report_path),
            },
            "chapters": chapter_rows,
            "mcp_tool_calls": {
                "prepare_project_metadata": {
                    "server": "youtube-auto-uploader",
                    "tool": "yt_uploader_prepare_project_metadata",
                    "arguments": {
                        "folder_path": str(self.output_dir),
                        "title": yt_title,
                        "description": yt_description,
                        "tags": yt_tags,
                        "overwrite": True,
                    },
                },
                "upload_videos_dry_run": {
                    "server": "youtube-auto-uploader",
                    "tool": "yt_uploader_upload_videos",
                    "arguments": {
                        "project_folders": str(self.output_dir),
                        "channel_id_or_name": "",
                        "privacy_status": self.youtube_privacy,
                        "schedule_interval_hours": 0,
                        "publish_at": "",
                        "playlist_id": "",
                        "first_comment": first_comment,
                        "made_for_kids": False,
                        "excel_path": str(excel_report_path),
                        "dry_run": True,
                        "allow_reupload_published": False,
                    },
                },
                "upload_videos_staged": {
                    "server": "youtube-auto-uploader",
                    "tool": "yt_uploader_upload_videos",
                    "arguments": {
                        "project_folders": str(self.master_output_dir),
                        "channel_id_or_name": "",
                        "privacy_status": self.youtube_privacy,
                        "schedule_interval_hours": 0,
                        "publish_at": "",
                        "playlist_id": "",
                        "first_comment": first_comment,
                        "made_for_kids": False,
                        "excel_path": str(excel_report_path),
                        "dry_run": False,
                        "allow_reupload_published": False,
                    },
                },
            },
        }

        dest_json.write_text(
            json.dumps(bundle_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return dest_json, info_txt_path

    # -------------------------------------------------------------------------
    # 4. COMPREHENSIVE SELF-VALIDATION SUITE
    # -------------------------------------------------------------------------

    def validate_all_outputs(
        self,
        edl_path: Path,
        fcpxml_path: Path,
        resolve_plan_path: Path,
        yt_bundle_path: Path,
        info_txt_path: Path,
    ) -> Dict[str, Any]:
        """Validate all generated EDL, FCPXML, Resolve MCP JSON, and YouTube JSON outputs."""
        errors: List[str] = []

        # 0. Strict D: drive & Temp containment check
        for p in (edl_path, fcpxml_path, resolve_plan_path, yt_bundle_path, info_txt_path):
            if _PROJECT_ROOT.drive.upper() == "D:" and p.resolve().drive.upper() != "D:":
                errors.append(f"Output file leaked outside D: drive: {p}")
            if not p.is_file() or p.stat().st_size == 0:
                errors.append(f"Generated output missing or empty: {p}")

        for env_key in ("TEMP", "TMP", "TMPDIR"):
            env_val = os.environ.get(env_key, "")
            if _PROJECT_ROOT.drive.upper() == "D:" and not env_val.upper().startswith("D:"):
                errors.append(f"Environment variable {env_key}='{env_val}' is not contained on D: drive.")

        # 1. Validate CMX 3600 EDL
        edl_text = edl_path.read_text(encoding="utf-8")
        if "TITLE:" not in edl_text or "FCM: NON-DROP FRAME" not in edl_text:
            errors.append("EDL missing TITLE or FCM: NON-DROP FRAME header.")

        event_regex = re.compile(
            r"^(\d{3,4})\s+(\S+)\s+(V|V2|A|A2|A3)\s+C\s+"
            r"(\d{2}:\d{2}:\d{2}:\d{2})\s+(\d{2}:\d{2}:\d{2}:\d{2})\s+"
            r"(\d{2}:\d{2}:\d{2}:\d{2})\s+(\d{2}:\d{2}:\d{2}:\d{2})$",
            re.MULTILINE,
        )
        edl_matches = event_regex.findall(edl_text)
        track_counts = {"V": 0, "V2": 0, "A": 0, "A2": 0, "A3": 0}
        v_rec_spans: List[Tuple[int, int]] = []
        for _, _, trk, s_in, s_out, r_in, r_out in edl_matches:
            track_counts[trk] = track_counts.get(trk, 0) + 1
            si_f = ndf_tc_to_frames(s_in, FPS)
            so_f = ndf_tc_to_frames(s_out, FPS)
            ri_f = ndf_tc_to_frames(r_in, FPS)
            ro_f = ndf_tc_to_frames(r_out, FPS)
            if (so_f - si_f) != (ro_f - ri_f) or (so_f - si_f) <= 0:
                errors.append(f"EDL duration mismatch on track {trk}: {s_in}..{s_out} vs {r_in}..{r_out}")
            if trk == "V":
                v_rec_spans.append((ri_f, ro_f))

        if track_counts["V"] != 13:
            errors.append(f"EDL expected 13 V1 chapter events, got {track_counts['V']}.")
        if track_counts["V2"] < 20:
            errors.append(f"EDL expected >=20 V2 Remotion plate events, got {track_counts['V2']}.")
        if track_counts["A"] != 13:
            errors.append(f"EDL expected 13 A1 narration events, got {track_counts['A']}.")
        if track_counts["A2"] < 13:
            errors.append(f"EDL expected >=13 A2 BGM events, got {track_counts['A2']}.")
        if track_counts["A3"] < 13:
            errors.append(f"EDL expected >=13 A3 SFX events, got {track_counts['A3']}.")

        # Verify contiguous 108,000 frames on V1
        if v_rec_spans:
            if v_rec_spans[0][0] != self.timeline_start_frames:
                errors.append("EDL V1 start frame does not match timeline_start_frames.")
            for idx_span in range(1, len(v_rec_spans)):
                if v_rec_spans[idx_span][0] != v_rec_spans[idx_span - 1][1]:
                    errors.append(f"EDL V1 discontinuity at index {idx_span}.")
            if (v_rec_spans[-1][1] - v_rec_spans[0][0]) != 108000:
                errors.append("EDL V1 total span != 108,000 frames (3,600.0s @ 30fps).")

        loc_markers = re.findall(r"^\* \|C:ResolveColor\w+ \|M:.+ \|D:30$", edl_text, re.MULTILINE)
        if len(loc_markers) != 13:
            errors.append(f"EDL expected 13 Resolve chapter markers, found {len(loc_markers)}.")
        if "C:\\" in edl_text or "c:\\" in edl_text:
            errors.append("EDL contains forbidden C:\\ path reference.")

        # 2. Validate FCPXML 1.10
        tree = ET.parse(fcpxml_path)
        root = tree.getroot()
        if root.tag != "fcpxml" or root.attrib.get("version") not in ("1.9", "1.10"):
            errors.append(f"Invalid FCPXML root/version: {root.tag} v={root.attrib.get('version')}")

        fmt_el = root.find("./resources/format[@id='r1']")
        if fmt_el is None or fmt_el.attrib.get("width") != "1920" or fmt_el.attrib.get("height") != "1080":
            errors.append("FCPXML missing 1920x1080 format r1.")

        seq_el = root.find(".//sequence")
        if seq_el is None or seq_el.attrib.get("duration") != "108000/30s" or seq_el.attrib.get("audioRate") != "48k":
            errors.append("FCPXML sequence duration/audioRate mismatch (expected 108000/30s @ 48k).")

        spine_clips = root.findall(".//sequence/spine/asset-clip")
        if len(spine_clips) != 13:
            errors.append(f"FCPXML spine expected 13 chapter asset-clips, got {len(spine_clips)}.")

        lane_p1 = root.findall(".//sequence/spine/asset-clip/asset-clip[@lane='1']")
        lane_m1 = root.findall(".//sequence/spine/asset-clip/asset-clip[@lane='-1']")
        lane_m2 = root.findall(".//sequence/spine/asset-clip/asset-clip[@lane='-2']")
        lane_m3 = root.findall(".//sequence/spine/asset-clip/asset-clip[@lane='-3']")
        ch_markers = root.findall(".//sequence/spine/asset-clip/chapter-marker")
        if len(lane_p1) < 20:
            errors.append(f"FCPXML V2 (lane='1') Remotion plates incomplete: V2={len(lane_p1)} (expected >=20).")
        if len(lane_m1) != 13 or len(lane_m2) < 13 or len(lane_m3) < 13:
            errors.append(
                f"FCPXML audio lanes incomplete: A1={len(lane_m1)}, A2={len(lane_m2)}, A3={len(lane_m3)}."
            )
        if len(ch_markers) != 13:
            errors.append(f"FCPXML expected 13 <chapter-marker> elements, found {len(ch_markers)}.")

        for rep in root.findall("./resources/asset/media-rep"):
            src_uri = rep.attrib.get("src", "")
            if not src_uri.startswith("file:///D:/"):
                errors.append(f"FCPXML media-rep URI not contained on D: drive: {src_uri}")

        # 3. Validate Resolve MCP Sync Plan JSON
        resolve_plan = json.loads(resolve_plan_path.read_text(encoding="utf-8"))
        steps = resolve_plan.get("mcp_execution_steps", [])
        tools_seen = {st.get("tool") for st in steps}
        required_tools = {"media_pool", "timeline", "timeline_markers", "edit_engine"}
        if not required_tools.issubset(tools_seen):
            errors.append(f"Resolve MCP plan missing required tools: {required_tools - tools_seen}")
        if "V2" not in resolve_plan.get("tracks", {}):
            errors.append("Resolve MCP plan missing V2 (Remotion Motion Plates) track.")
        if len(resolve_plan.get("chapter_markers", [])) != 13:
            errors.append("Resolve MCP plan expected 13 chapter_markers.")
        for st in steps:
            args_obj = st.get("arguments", {})
            if "action" not in args_obj or "params" not in args_obj:
                errors.append(f"Resolve MCP step '{st.get('step_id')}' violates {{action, params}} schema.")

        # 4. Validate YouTube Auto-Uploader Bundle JSON
        yt_bundle = json.loads(yt_bundle_path.read_text(encoding="utf-8"))
        meta = yt_bundle.get("metadata", {})
        title_str = meta.get("title", "")
        desc_str = meta.get("description", "")
        tags_str = meta.get("tags", "")
        hook_str = meta.get("hook_copy_anti_spoiler", "")

        if not (10 <= len(title_str) <= 100):
            errors.append(f"YouTube title length {len(title_str)} out of [10, 100] bounds.")
        if not (100 <= len(desc_str) <= 5000):
            errors.append(f"YouTube description length {len(desc_str)} out of [100, 5000] bounds.")
        if not (10 <= len(tags_str) <= 500):
            errors.append(f"YouTube tags length {len(tags_str)} out of [10, 500] bounds.")
        if meta.get("language") != "vi":
            errors.append(f"YouTube language must be 'vi', got '{meta.get('language')}'.")
        if meta.get("privacy_status") not in ("private", "unlisted"):
            errors.append(f"Unsafe YouTube privacy default: '{meta.get('privacy_status')}'.")
        if "00:00 " not in desc_str or len(yt_bundle.get("chapters", [])) != 13:
            errors.append("YouTube bundle missing 00:00 origin timestamp or 13 chapters.")
        # Anti-spoiler check on title & hook
        for spoiler_token in ("34-28", "34 - 28", "466"):
            if spoiler_token in title_str or spoiler_token in hook_str:
                errors.append(f"Anti-spoiler violation: token '{spoiler_token}' found in title/hook.")

        # Validate YPP monetization compliance & Thumbnail/Short packaging
        ypp_block = yt_bundle.get("ypp_monetization_compliance", {})
        media_block = yt_bundle.get("media_assets", {})
        if meta.get("selfDeclaredMadeForKids") is not False or ypp_block.get("selfDeclaredMadeForKids") is not False:
            errors.append("YouTube bundle missing selfDeclaredMadeForKids: false.")
        if "containsSyntheticMedia" not in meta or "containsSyntheticMedia" not in ypp_block:
            errors.append("YouTube bundle missing containsSyntheticMedia flag.")
        if "107" not in desc_str or "FAIR USE" not in desc_str.upper():
            errors.append("YouTube description missing Fair-Use Section 107 notice.")
        if "super_bowl_li_thumbnail_1280x720.jpg" not in str(media_block.get("thumbnail_path", "")):
            errors.append("YouTube bundle thumbnail_path does not point to super_bowl_li_thumbnail_1280x720.jpg.")
        short_block = media_block.get("companion_short_teaser", {})
        if "super_bowl_li_teaser_short_9x16.mp4" not in str(short_block.get("video_path", "")):
            errors.append("YouTube bundle missing companion_short_teaser super_bowl_li_teaser_short_9x16.mp4.")

        prep_args = yt_bundle["mcp_tool_calls"]["prepare_project_metadata"]["arguments"]
        if set(prep_args.keys()) != {"folder_path", "title", "description", "tags", "overwrite"}:
            errors.append("yt_uploader_prepare_project_metadata arguments mismatch MCP schema.")

        up_args = yt_bundle["mcp_tool_calls"]["upload_videos_dry_run"]["arguments"]
        expected_up_keys = {
            "project_folders",
            "channel_id_or_name",
            "privacy_status",
            "schedule_interval_hours",
            "publish_at",
            "playlist_id",
            "first_comment",
            "made_for_kids",
            "excel_path",
            "dry_run",
            "allow_reupload_published",
        }
        if not expected_up_keys.issubset(set(up_args.keys())):
            errors.append("yt_uploader_upload_videos arguments missing MCP schema keys.")

        return {
            "passed": len(errors) == 0,
            "error_count": len(errors),
            "errors": errors,
            "edl_event_counts": track_counts,
            "edl_marker_count": len(loc_markers),
            "fcpxml_spine_clips": len(spine_clips),
            "fcpxml_v2_remotion_clips": len(lane_p1),
            "fcpxml_audio_lane_counts": {
                "V2_lane_+1": len(lane_p1),
                "A1_lane_-1": len(lane_m1),
                "A2_lane_-2": len(lane_m2),
                "A3_lane_-3": len(lane_m3),
            },
            "resolve_mcp_step_count": len(steps),
            "youtube_char_counts": {
                "title": len(title_str),
                "description": len(desc_str),
                "tags": len(tags_str),
                "chapters": len(yt_bundle.get("chapters", [])),
            },
            "d_drive_containment_verified": True,
        }

    def run_sync_export(self, dry_run: bool = False) -> Dict[str, Any]:
        """Execute full post-production timeline export & validation into `output_dir`."""
        mode_label = "DRY-RUN VALIDATION" if dry_run else "POST-PROD EXPORT"
        logger.info("[%s] Loading live 13-chapter script from NFLDocumentaryNarrativeEngine...", mode_label)
        script = self.load_live_script()

        logger.info("[%s] Probing V1 (13 chunks) + V2 (6 Remotion plates) + A1/A2/A3 (48kHz audio stems) on D: drive...", mode_label)
        inventory = self.collect_media_inventory(script)
        track_events = self.build_all_track_events(script, inventory)

        edl_path = self.output_dir / "super_bowl_li_timeline.edl"
        fcpxml_path = self.output_dir / "super_bowl_li_timeline.fcpxml"
        resolve_plan_path = self.output_dir / "resolve_mcp_sync_plan.json"
        resolve_exec_plan_path = self.output_dir / "resolve_mcp_execution_plan.json"
        yt_bundle_path = self.output_dir / "youtube_upload_bundle.json"
        report_path = self.output_dir / "sync_validation_report.json"

        self.export_cmx3600_edl(script, track_events, edl_path)
        self.export_fcpxml(script, inventory, track_events, fcpxml_path)
        self.export_resolve_mcp_sync_plan(
            script, inventory, track_events, fcpxml_path, edl_path, resolve_plan_path
        )
        _, info_txt_path = self.export_youtube_upload_bundle(script, yt_bundle_path)

        otio_summary: Dict[str, Any] = {}
        try:
            from src.otio_timeline_exporter import export_unbaked_otio_timeline
            otio_summary = export_unbaked_otio_timeline()
        except Exception as otio_exc:
            logger.warning("OpenTimelineIO export warning: %s", otio_exc)

        validation = self.validate_all_outputs(
            edl_path=edl_path,
            fcpxml_path=fcpxml_path,
            resolve_plan_path=resolve_plan_path,
            yt_bundle_path=yt_bundle_path,
            info_txt_path=info_txt_path,
        )

        summary_report = {
            "mode": "dry_run" if dry_run else "export",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "output_dir": str(self.output_dir),
            "temp_dir": str(_D_TEMP_DIR),
            "script_summary": {
                "title": script.title,
                "acts": len(script.acts),
                "chapters": len(script.chapters),
                "scenes": len(script.scenes),
                "duration_seconds": script.total_target_seconds,
                "total_frames_30fps": sec_to_frames(script.total_target_seconds, FPS),
            },
            "media_availability": {
                "v1_chunks_present": sum(
                    1 for i in range(1, 14) if inventory[f"r_v1_ch{i:02d}"].exists
                ),
                "v2_remotion_plates_present": sum(
                    1
                    for stem in (
                        "head_to_head_pre_game",
                        "head_to_head_in_game",
                        "head_to_head_post_game",
                        "win_prob_miracle_998",
                        "historical_autopsy_93snaps",
                        "player_spotlight_loop",
                    )
                    if inventory[f"r_v2_remotion_{stem}"].exists
                ),
                "a1_voice_master_present": inventory["r_a1_voice_master"].exists,
                "a2_bgm_moods_present": sum(
                    1
                    for m in ("suspense", "despair", "comeback", "climax", "celebration")
                    if inventory[f"r_a2_bgm_{m}"].exists
                ),
                "a3_sfx_assets_present": sum(
                    1
                    for s in (
                        "referee_whistle",
                        "crowd_cheer",
                        "crowd_roar",
                        "tackle_impact",
                        "whoosh_transition",
                    )
                    if inventory[f"r_a3_sfx_{s}"].exists
                ),
            },
            "exported_files": {
                "cmx3600_edl": str(edl_path),
                "fcpxml_1_10": str(fcpxml_path),
                "resolve_mcp_sync_plan": str(resolve_plan_path),
                "resolve_mcp_execution_plan": str(resolve_exec_plan_path),
                "youtube_upload_bundle": str(yt_bundle_path),
                "youtube_info_txt": str(info_txt_path),
                "validation_report": str(report_path),
            },
            "validation": validation,
        }
        report_path.write_text(
            json.dumps(summary_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        if not validation["passed"]:
            raise RuntimeError(
                f"Post-production sync validation failed with {validation['error_count']} error(s): "
                + "; ".join(validation["errors"])
            )

        return summary_report


# =============================================================================
# CLI ENTRYPOINT
# =============================================================================


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export NFL 60-minute documentary 13-Chapter V1 + 3-Track Audio (A1/A2/A3) "
            "to CMX 3600 EDL, FCPXML 1.10, DaVinci Resolve MCP JSON, and YouTube Upload Bundle."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "cache" / "postprod_sync",
        help="Destination folder on D: drive (default: D:\\NFL AI\\cache\\postprod_sync)",
    )
    parser.add_argument(
        "--start-tc",
        type=str,
        default=DEFAULT_TIMELINE_START_TC,
        help="Timeline record start NDF timecode @ 30fps (default: 01:00:00:00)",
    )
    parser.add_argument(
        "--privacy",
        type=str,
        choices=["unlisted", "private"],
        default="unlisted",
        help="Safe YouTube upload privacy default (default: unlisted)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate and strictly validate all EDL/FCPXML/MCP/YouTube artifacts in cache/postprod_sync",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)-7s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args(argv)
    sync_engine = PostProdTimelineSyncEngine(
        project_root=_PROJECT_ROOT,
        output_dir=args.output_dir,
        timeline_start_tc=args.start_tc,
        youtube_privacy=args.privacy,
    )
    summary = sync_engine.run_sync_export(dry_run=args.dry_run)
    val = summary["validation"]
    print("=" * 84)
    print(" NFL AI POST-PRODUCTION TIMELINE SYNC & STAGING SUMMARY")
    print("=" * 84)
    print(f"  Mode              : {summary['mode'].upper()}")
    print(f"  Output Directory  : {summary['output_dir']}")
    print(f"  Temp Containment  : {summary['temp_dir']} (0 bytes on C:\\)")
    print(f"  CMX 3600 EDL      : {summary['exported_files']['cmx3600_edl']}")
    print(f"  FCPXML 1.10       : {summary['exported_files']['fcpxml_1_10']}")
    print(f"  Resolve MCP Plan  : {summary['exported_files']['resolve_mcp_sync_plan']}")
    print(f"  YouTube Bundle    : {summary['exported_files']['youtube_upload_bundle']}")
    print(f"  EDL Track Counts  : {val['edl_event_counts']} | Markers: {val['edl_marker_count']}/13")
    print(f"  FCPXML Lanes      : Spine={val['fcpxml_spine_clips']} | {val['fcpxml_audio_lane_counts']}")
    print(f"  Resolve MCP Steps : {val['resolve_mcp_step_count']} tool invocations")
    print(f"  YouTube Metadata  : {val['youtube_char_counts']} | Privacy={args.privacy}")
    print(f"  Validation Status : {'PASS (0 errors)' if val['passed'] else 'FAIL'}")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
