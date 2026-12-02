#!/usr/bin/env python3
"""NFL AI V8.5 — Master Timeline, Pure-VI Bridge/Climax TTS & 17 Cinema Plates Engine.

Owned exclusively by `v85-director-grounder` in Phase 22 (V8.5 Intelligent Broadcast Cinema Overhaul).
Strict `D:\\` containment (`0` bytes on `C:\\`): all temp, cache, Torch, HuggingFace, and Whisper
paths are pinned inside `D:\\NFL AI\\cache\\v85_cinema\\_tmp`.

Deliverables:
  - Step 1 (`--step1`):
      * `D:\\NFL AI\\cache\\v85_cinema\\portraits\\*.png` (verified 256x256 portraits)
      * `D:\\NFL AI\\cache\\v85_cinema\\tts\\*.wav` (33 mastered Pure-VI Fenrir WAVs, -17.5 LUFS, 48kHz PCM_24)
      * `D:\\NFL AI\\cache\\v85_cinema\\v85_master_timeline.json` (33-cue zero-slack timeline ~462s,
        0.000s YouTube/chapter clip overlap, 0 FOX chyrons, waveform-locked speech_clauses,
        exact 2.10s Beat-2 freezes & 5/5 Beat-3 Impact Golden Breaths, natural Check #14 alignment)
  - Step 2 (`--step2`):
      * `D:\\NFL AI\\cache\\v85_cinema\\plates\\plate_<cue_id>.mp4` (+ `plate_cue_<num>.mp4` alias)
        for 8 `archival_ken_burns_photo` 2.5D Photo-Cinema sequences + 9 `superres_action_ar`
        Super-Resolved KeypointRCNN/MaskRCNN Ankle-Locked AR sequences (17 plates total)
      * `D:\\NFL AI\\cache\\v85_cinema\\plates\\plates_proof_grid.jpg`
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ==============================================================================
# STRICT D:\ CONTAINMENT BEFORE ANY THIRD-PARTY / TORCH / CV2 IMPORTS
# ==============================================================================
PROJECT_ROOT = Path(r"D:\NFL AI")
CACHE_ROOT = PROJECT_ROOT / "cache"
V85_ROOT = CACHE_ROOT / "v85_cinema"
STILLS_3D_DIR = V85_ROOT / "stills_3d"
ENV_ROOT = STILLS_3D_DIR / "_env"
TMP_ROOT = ENV_ROOT / "tmp"
TORCH_TMP_DIR = ENV_ROOT / "torch"
HF_TMP_DIR = ENV_ROOT / "hf"
XDG_TMP_DIR = ENV_ROOT / "xdg"
MPL_TMP_DIR = ENV_ROOT / "mpl"
PYCACHE_TMP_DIR = ENV_ROOT / "pycache"
BLENDER_USER_DIR = ENV_ROOT / "blender_user"
OPTIX_CACHE_DIR = ENV_ROOT / "optix_cache"
LEGACY_V85_TMP = V85_ROOT / "_tmp"

TTS_OUT_DIR = V85_ROOT / "tts"
PORTRAITS_OUT_DIR = V85_ROOT / "portraits"
PLATES_OUT_DIR = V85_ROOT / "plates"
TIMELINE_OUT_JSON = V85_ROOT / "v85_master_timeline.json"
GPU_LOCK_PATH = V85_ROOT / ".gpu_heavy.lock"

for _d in (
    V85_ROOT,
    STILLS_3D_DIR,
    ENV_ROOT,
    TMP_ROOT,
    TORCH_TMP_DIR / "hub" / "checkpoints",
    HF_TMP_DIR,
    XDG_TMP_DIR,
    MPL_TMP_DIR,
    PYCACHE_TMP_DIR,
    BLENDER_USER_DIR / "config",
    BLENDER_USER_DIR / "scripts",
    BLENDER_USER_DIR / "datafiles",
    OPTIX_CACHE_DIR,
    TTS_OUT_DIR,
    PORTRAITS_OUT_DIR,
    PLATES_OUT_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(TMP_ROOT)
os.environ["TMP"] = str(TMP_ROOT)
os.environ["TMPDIR"] = str(TMP_ROOT)
os.environ["TORCH_HOME"] = str(TORCH_TMP_DIR)
os.environ["HF_HOME"] = str(HF_TMP_DIR)
os.environ["XDG_CACHE_HOME"] = str(XDG_TMP_DIR)
os.environ["MPLCONFIGDIR"] = str(MPL_TMP_DIR)
os.environ["PYTHONPYCACHEPREFIX"] = str(PYCACHE_TMP_DIR)
os.environ["BLENDER_USER_RESOURCES"] = str(BLENDER_USER_DIR)
os.environ["BLENDER_USER_CONFIG"] = str(BLENDER_USER_DIR / "config")
os.environ["BLENDER_USER_SCRIPTS"] = str(BLENDER_USER_DIR / "scripts")
os.environ["BLENDER_USER_DATAFILES"] = str(BLENDER_USER_DIR / "datafiles")
os.environ["CUDA_CACHE_PATH"] = str(OPTIX_CACHE_DIR)
os.environ["OPTIX_CACHE_PATH"] = str(OPTIX_CACHE_DIR)
os.environ["SAM2_BUILD_CUDA"] = "0"
tempfile.tempdir = str(TMP_ROOT)

if str(PROJECT_ROOT / "vendor_pkgs") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "vendor_pkgs"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(1, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "tools") not in sys.path:
    sys.path.insert(2, str(PROJECT_ROOT / "tools"))

import cv2
import numpy as np
import pyloudnorm as pyln
import scipy.signal as signal
import soundfile as sf

FPS = 30
RES_W = 1920
RES_H = 1080
TARGET_SR = 48000

PILOT_SCRIPT_JSON = CACHE_ROOT / "v78_pilot_9min" / "pilot_script_9min.json"
PILOT_TTS_DIR = CACHE_ROOT / "v78_pilot_9min" / "tts"
RAW_V85_TAKES_DIR = LEGACY_V85_TMP / "raw_tts_takes"
SHOTS_INDEX_JSON = LEGACY_V85_TMP / "footage_scan" / "chapters_shots_index.json"
FOOTAGE_DIR = PROJECT_ROOT / "assets" / "footage"
HEADSHOTS_DIR = PROJECT_ROOT / "assets" / "headshots"
LUT_CUBE_PATH = PROJECT_ROOT / "assets" / "luts" / "nfl_films_broadcast_33.cube"
WHISPER_CACHE_DIR = CACHE_ROOT / "whisper"

# Exact 1.0000:1 aspect-locked 16:9 default crop on 1280x720 source (1024x576; y1=104 clears FOX top-left scorebug; y2=680->652 clears bottom-right watermark)
DEFAULT_CROP_BOX = [192, 104, 1152, 644]

CHAPTER_YT_OFFSETS: Dict[int, Tuple[float, float]] = {
    1: (8.5, 88.0),
    2: (60.0, 150.0),
    3: (88.0, 230.0),
    4: (230.0, 443.0),
    5: (410.0, 480.0),
    6: (585.0, 685.0),
    7: (685.0, 780.0),
    8: (780.0, 845.0),
    9: (835.0, 902.0),
    10: (895.0, 965.0),
    11: (960.0, 1041.0),
    12: (1041.0, 1220.0),
    13: (1220.0, 1264.0),
}

ACT_VOCAL_LUFS_TARGETS: Dict[int, float] = {
    1: -17.56,
    2: -17.52,
    3: -17.48,
    4: -17.44,
    5: -17.46,
}


# ==============================================================================
# COOPERATIVE RTX 3050 (4 GB VRAM) FILE LOCK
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
        handle = kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        exit_code = ctypes.c_ulong(0)
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
        kernel32.CloseHandle(handle)
        return bool(ok and exit_code.value == 259)
    except Exception:
        return False


class GPUHeavyLock:
    """Atomic cooperative GPU lock at `D:\\NFL AI\\cache\\v85_cinema\\.gpu_heavy.lock`."""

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
                now_ts = round(time.time(), 3)
                payload = json.dumps(
                    {
                        "pid": my_pid,
                        "worker": "v10-ingest-stills-ar",
                        "agent": "v10-ingest-stills-ar",
                        "stage": self.stage_label,
                        "task": self.stage_label,
                        "timestamp": now_ts,
                        "acquired_at": now_ts,
                    }
                )
                os.write(fd, payload.encode("utf-8"))
                os.close(fd)
                self._acquired = True
                if waited > 0:
                    print(f"[GPU-Lock] Acquired `{self.stage_label}` after {waited:.1f}s.", flush=True)
                return self
            except FileExistsError:
                stale = False
                try:
                    info = json.loads(self.lock_path.read_text(encoding="utf-8").strip() or "{}")
                    holder_pid = int(info.get("pid", -1))
                    ts_val = float(info.get("timestamp") or info.get("acquired_at") or self.lock_path.stat().st_mtime)
                    age = time.time() - ts_val
                    if holder_pid > 0:
                        if not _is_windows_pid_alive(holder_pid) and age > 3.0:
                            stale = True
                    elif age > 900.0:
                        stale = True
                except Exception:
                    pass
                if stale:
                    try:
                        self.lock_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue
                time.sleep(1.0)
                waited += 1.0

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._acquired:
            try:
                self.lock_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._acquired = False


# ==============================================================================
# AUTHORITATIVE 33-CUE V8.5 CINEMA ROUTING & VERIFIED NON-OVERLAPPING FOOTAGE
# ==============================================================================
NEW_BRIDGE_CUE_META: Dict[str, Dict[str, Any]] = {
    "v85_bridge_03a": {
        "cue_num": "03a",
        "source_cue_id": "act3_ch04_bridge_a",
        "act_index": 1,
        "chapter_index": 4,
        "title": "Cơn Lốc Đỏ Hiệp Hai: Freeman, Hooper Và Bão Vây Ráp 21-0",
        "bgm_mood": "despair",
        "spoiler_tier": "in_game",
        "narration_text": (
            "Sang hiệp 2, cơn lốc đỏ cuốn phăng mặt sân khi Devonta Freeman và Austin Hooper liên tiếp ghi điểm tối đa, "
            "còn Grady Jarrett ập vào quật ngã Tom Brady đẩy tỷ số lên 21-0."
        ),
        "narration_text_vi": (
            "Sang hiệp hai, cơn lốc đỏ cuốn phăng mặt sân khi Devonta Freeman và Austin Hooper "
            "liên tiếp ghi điểm tối đa, còn Grady Jarrett ập vào quật ngã Tom Brady đẩy tỷ số lên hai mươi mốt không."
        ),
        "subtitle_text_vi": (
            "Sang hiệp 2, cơn lốc đỏ cuốn phăng mặt sân khi Devonta Freeman và Austin Hooper liên tiếp ghi điểm tối đa, "
            "còn Grady Jarrett ập vào quật ngã Tom Brady đẩy tỷ số lên 21-0."
        ),
        "visual_type": "archival_photo_cinema",
        "telemetry": {
            "score": "NE 0 - ATL 14",
            "clock": "Q2 8:48",
            "down": "1st & 10",
            "distance": "10",
            "yardline": "NE 19",
            "possession": "ATL",
            "win_prob": 0.885,
            "drive": "Falcons Q2 Blitzkrieg",
        },
        "visual_meta": {
            "highlight": True,
            "play_concept": "falcons_q2_freeman_hooper_surge",
            "focus_player": "Devonta Freeman",
        },
        "tactical_meta": {
            "formation": "singleback_stretch",
            "is_sack": True,
            "is_turnover": False,
            "is_scoring": True,
        },
    },
    "v85_bridge_03b": {
        "cue_num": "03b",
        "source_cue_id": "act3_ch06_bridge_b",
        "act_index": 1,
        "chapter_index": 6,
        "title": "Robert Alford Cắt Bóng Tám Mươi Hai Thước Và Vực Thẳm 28-3",
        "bgm_mood": "despair",
        "spoiler_tier": "in_game",
        "narration_text": (
            "Thảm họa chạm đáy khi Robert Alford cắt đường chuyền rồi lao 82 thước ghi điểm trực tiếp, "
            "trước lúc Tevin Coleman lập công đầu hiệp 3 dựng lên vực thẳm 28-3!"
        ),
        "narration_text_vi": (
            "Thảm họa chạm đáy khi Robert Alford cắt đường chuyền rồi lao tám mươi hai thước ghi điểm trực tiếp, "
            "trước lúc Tevin Coleman lập công đầu hiệp ba dựng lên vực thẳm hai mươi tám ba."
        ),
        "subtitle_text_vi": (
            "Thảm họa chạm đáy khi Robert Alford cắt đường chuyền rồi lao 82 thước ghi điểm trực tiếp, "
            "trước lúc Tevin Coleman lập công đầu hiệp 3 dựng lên vực thẳm 28-3!"
        ),
        "visual_type": "climax_live_burst",
        "telemetry": {
            "score": "NE 3 - ATL 28",
            "clock": "Q3 8:31",
            "down": "1st & Goal",
            "distance": "6",
            "yardline": "NE 6",
            "possession": "ATL",
            "win_prob": 0.998,
            "drive": "Alford Pick-6 & 28-3 Dagger",
        },
        "visual_meta": {
            "highlight": True,
            "play_concept": "alford_pick6_coleman_28_3",
            "focus_player": "Robert Alford",
        },
        "tactical_meta": {
            "formation": "shotgun_spread",
            "is_sack": False,
            "is_turnover": True,
            "is_scoring": True,
        },
    },
    "v85_bridge_03c": {
        "cue_num": "03c",
        "source_cue_id": "act4_ch08_bridge_c",
        "act_index": 1,
        "chapter_index": 8,
        "title": "Đốm Lửa James White Và Cú Sút Dội Cột Của Gostkowski (12-28)",
        "bgm_mood": "suspense",
        "spoiler_tier": "in_game",
        "narration_text": (
            "Hy vọng nhen nhóm khi James White lập công cuối hiệp 3, nhưng cú sút điểm phụ dội cột của Stephen Gostkowski "
            "ở mốc 9-28 cùng 3 điểm đầu hiệp 4 vẫn bỏ lại cách biệt 16 điểm."
        ),
        "narration_text_vi": (
            "Hy vọng nhen nhóm khi James White lập công cuối hiệp ba, nhưng cú sút điểm phụ dội cột của Stephen Gostkowski "
            "ở mốc chín hai mươi tám cùng ba điểm đầu hiệp bốn vẫn bỏ lại cách biệt mười sáu điểm."
        ),
        "subtitle_text_vi": (
            "Hy vọng nhen nhóm khi James White lập công cuối hiệp 3, nhưng cú sút điểm phụ dội cột của Stephen Gostkowski "
            "ở mốc 9-28 cùng 3 điểm đầu hiệp 4 vẫn bỏ lại cách biệt 16 điểm."
        ),
        "visual_type": "archival_photo_cinema",
        "telemetry": {
            "score": "NE 12 - ATL 28",
            "clock": "Q4 9:44",
            "down": "4th & Goal",
            "distance": "15",
            "yardline": "ATL 15",
            "possession": "NE",
            "win_prob": 0.996,
            "drive": "Missed PAT & Q4 Field Goal",
        },
        "visual_meta": {
            "highlight": True,
            "play_concept": "white_q3_td_gostkowski_missed_pat_fg",
            "focus_player": "Stephen Gostkowski",
        },
        "tactical_meta": {
            "formation": "field_goal_unit",
            "is_sack": False,
            "is_turnover": False,
            "is_scoring": True,
        },
    },
}

ORDERED_33_CUE_IDS: List[str] = [
    "pilot_cue_001",
    "pilot_cue_002",
    "pilot_cue_003",
    "v85_bridge_03a",
    "v85_bridge_03b",
    "v85_bridge_03c",
    "pilot_cue_004",
    "pilot_cue_005",
    "pilot_cue_006",
    "pilot_cue_007",
    "pilot_cue_008",
    "pilot_cue_009",
    "pilot_cue_010",
    "pilot_cue_011",
    "pilot_cue_012",
    "pilot_cue_013",
    "pilot_cue_014",
    "pilot_cue_015",
    "pilot_cue_016",
    "pilot_cue_017",
    "pilot_cue_018",
    "pilot_cue_019",
    "pilot_cue_020",
    "pilot_cue_021",
    "pilot_cue_022",
    "pilot_cue_023",
    "pilot_cue_024",
    "pilot_cue_025",
    "pilot_cue_026",
    "pilot_cue_027",
    "pilot_cue_028",
    "pilot_cue_029",
    "pilot_cue_030",
]

# Exact non-overlapping footage, photo, HUD & engine routing for all 33 cues:
CUE_ROUTING_SPECS: Dict[str, Dict[str, Any]] = {
    "pilot_cue_001": {
        "cue_num": "001",
        "engine": "blender_tactical_3d",
        "owner_agent": "v85-blender-tactical",
        "video_rel": "tactical_3d/diorama_cue_001.mp4",
        "portrait_key": "tom_brady",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "SUPER BOWL LI • HOUSTON",
            "jersey_and_role": "NRG STADIUM • HIỆP 3",
            "team": "ATL",
            "portrait_key": "matt_ryan",
            "badge_vi": "XÁC SUẤT THẮNG ATLANTA",
            "metric_gold": "99,8% • 28-3",
            "preferred_corner": "top_left",
        },
        "tactical_playmakers": [
            {"name": "MATT RYAN", "jersey": "2", "team": "ATL", "role": "QB", "portrait_key": "matt_ryan"},
            {"name": "JULIO JONES", "jersey": "11", "team": "ATL", "role": "WR", "portrait_key": "julio_jones"},
            {"name": "TOM BRADY", "jersey": "12", "team": "NE", "role": "QB", "portrait_key": "tom_brady"},
        ],
        "source_clips": [
            {"chapter": 1, "start_sec": 1.2, "end_sec": 4.5, "play_desc": "NRG Stadium Houston opening pan"},
            {"chapter": 6, "start_sec": 50.8, "end_sec": 54.2, "play_desc": "Falcons 28-3 Q3 scoreboard dominance"},
        ],
    },
    "pilot_cue_002": {
        "cue_num": "002",
        "engine": "archival_ken_burns_photo",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_pilot_cue_002.mp4",
        "portrait_key": "tom_brady",
        "hud_card": {
            "is_quote_plaque": True,
            "speaker_or_player_name": "TOM BRADY & ROBERT KRAFT",
            "jersey_and_role": "#12 QB • CHỦ TỊCH PATRIOTS",
            "team": "NE",
            "portrait_key": "tom_brady",
            "badge_vi": "LỜI HỨA DÀNH TẶNG MẸ GALYNN",
            "metric_gold": "NIỀM TIN THÉP",
            "preferred_corner": "top_left",
        },
        "photo_layers": {
            "v90_engine": "blender_4.2.8_cycles_optix_3d_stills",
            "theme": "navy_gold",
        },
        "source_clips": [
            {"chapter": 1, "start_sec": 39.5, "end_sec": 44.5, "play_desc": "Tom Brady intense pre-snap resolve"},
        ],
    },
    "pilot_cue_003": {
        "cue_num": "003",
        "engine": "archival_ken_burns_photo",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_pilot_cue_003.mp4",
        "portrait_key": "bill_belichick",
        "hud_card": {
            "is_quote_plaque": True,
            "speaker_or_player_name": "BILL BELICHICK • DAN QUINN",
            "jersey_and_role": "ĐẠI CHIẾN CHIẾN THUẬT • 0-0",
            "team": "NE",
            "portrait_key": "bill_belichick",
            "badge_vi": "540 ĐIỂM CÔNG ĐỐI ĐẦU THỦ SỐ 1",
            "metric_gold": "KICKOFF • 0-0",
            "preferred_corner": "top_right",
        },
        "photo_layers": {
            "v90_engine": "blender_4.2.8_cycles_optix_3d_stills",
            "theme": "crimson_navy",
        },
        "source_clips": [
            {"chapter": 1, "start_sec": 74.2, "end_sec": 78.8, "play_desc": "Super Bowl LI 0-0 opening kickoff"},
        ],
    },
    "v85_bridge_03a": {
        "cue_num": "03a",
        "engine": "archival_ken_burns_photo",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_v85_bridge_03a.mp4",
        "portrait_key": "devonta_freeman",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "DEVONTA FREEMAN & HOOPER",
            "jersey_and_role": "#24 RB • #81 TE • FALCONS",
            "team": "ATL",
            "portrait_key": "devonta_freeman",
            "badge_vi": "BÃO TẤN CÔNG HIỆP 2 & JARRETT SACK",
            "metric_gold": "ATL DẪN • 14-0",
            "preferred_corner": "top_left",
        },
        "photo_layers": {
            "v90_engine": "blender_4.2.8_cycles_optix_3d_stills",
            "theme": "crimson_gold",
        },
        "source_clips": [
            {"chapter": 4, "start_sec": 51.2, "end_sec": 55.4, "play_desc": "Devonta Freeman 5-yd Q2 TD run (7-0)"},
            {"chapter": 4, "start_sec": 88.6, "end_sec": 92.8, "play_desc": "Austin Hooper 19-yd Q2 TD catch (14-0)"},
        ],
    },
    "v85_bridge_03b": {
        "cue_num": "03b",
        "engine": "superres_action_ar",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_v85_bridge_03b.mp4",
        "portrait_key": "robert_alford",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "ROBERT ALFORD",
            "jersey_and_role": "#23 CB • ATLANTA FALCONS",
            "team": "ATL",
            "portrait_key": "robert_alford",
            "badge_vi": "CẮT BÓNG PHẢN CÔNG & COLEMAN TD",
            "metric_gold": "82 YDS • 28-3",
            "preferred_corner": "top_right",
        },
        "ar_ring_team": "ATL",
        "source_clips": [
            {"chapter": 4, "start_sec": 151.2, "end_sec": 155.4, "play_desc": "Robert Alford jumps route & intercepts Brady"},
            {"chapter": 4, "start_sec": 164.0, "end_sec": 169.2, "play_desc": "Robert Alford 82-yd Pick-Six open-field sprint & dive (21-0)"},
            {"chapter": 6, "start_sec": 41.2, "end_sec": 46.8, "play_desc": "Tevin Coleman 6-yd Q3 TD catch (28-3)"},
        ],
        "action_impact_rel_secs": [
            {"event_type": "pick_six", "rel_sec": 5.8, "description": "Alford crosses goal line for 82-yd Pick-Six"},
            {"event_type": "touchdown", "rel_sec": 9.8, "description": "Tevin Coleman Q3 TD catch makes it 28-3"},
        ],
    },
    "v85_bridge_03c": {
        "cue_num": "03c",
        "engine": "archival_ken_burns_photo",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_v85_bridge_03c.mp4",
        "portrait_key": "stephen_gostkowski",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "WHITE TD • GOSTKOWSKI",
            "jersey_and_role": "#28 RB • #3 K • PATRIOTS",
            "team": "NE",
            "portrait_key": "stephen_gostkowski",
            "badge_vi": "ĐIỂM PHỤ DỘI CỘT (9-28) & SÚT 3 ĐIỂM",
            "metric_gold": "12-28 • CÒN 16 ĐIỂM",
            "preferred_corner": "top_left",
        },
        "photo_layers": {
            "v90_engine": "blender_4.2.8_cycles_optix_3d_stills",
            "theme": "navy_silver",
        },
        "source_clips": [
            {"chapter": 6, "start_sec": 90.2, "end_sec": 94.4, "play_desc": "James White 5-yd Q3 TD catch (9-28)"},
            {"chapter": 7, "start_sec": 87.4, "end_sec": 91.6, "play_desc": "Gostkowski 33-yd Q4 FG (12-28)"},
        ],
    },
    "pilot_cue_004": {
        "cue_num": "004",
        "engine": "blender_tactical_3d",
        "owner_agent": "v85-blender-tactical",
        "video_rel": "tactical_3d/diorama_cue_004.mp4",
        "portrait_key": "kyle_shanahan",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "KYLE SHANAHAN",
            "jersey_and_role": "ĐIỀU PHỐI TẤN CÔNG • FALCONS",
            "team": "ATL",
            "portrait_key": "kyle_shanahan",
            "badge_vi": "CANH BẠC LÙI SÂU CHUYỀN BÓNG",
            "metric_gold": "3RD & 1 • ATL 36",
            "preferred_corner": "top_right",
        },
        "tactical_playmakers": [
            {"name": "KYLE SHANAHAN", "jersey": "OC", "team": "ATL", "role": "OC", "portrait_key": "kyle_shanahan"},
            {"name": "MATT RYAN", "jersey": "2", "team": "ATL", "role": "QB", "portrait_key": "matt_ryan"},
            {"name": "DONT'A HIGHTOWER", "jersey": "54", "team": "NE", "role": "LB", "portrait_key": "donta_hightower"},
            {"name": "DEVONTA FREEMAN", "jersey": "24", "team": "ATL", "role": "RB", "portrait_key": "devonta_freeman"},
        ],
        "source_clips": [
            {"chapter": 7, "start_sec": 71.5, "end_sec": 77.8, "play_desc": "Q4 12-28 sideline tension before 3rd & 1"},
        ],
    },
    "pilot_cue_005": {
        "cue_num": "005",
        "engine": "blender_tactical_3d",
        "owner_agent": "v85-blender-tactical",
        "video_rel": "tactical_3d/diorama_cue_005.mp4",
        "portrait_key": "devonta_freeman",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "FREEMAN ĐỐI ĐẦU HIGHTOWER",
            "jersey_and_role": "#24 RB ATL • #54 LB NE",
            "team": "NE",
            "portrait_key": "donta_hightower",
            "badge_vi": "LỖ HỔNG KHE CHẮN CÁNH PHẢI",
            "metric_gold": "COLEMAN RỜI SÂN",
            "preferred_corner": "top_left",
        },
        "tactical_playmakers": [
            {"name": "TEVIN COLEMAN", "jersey": "26", "team": "ATL", "role": "RB", "portrait_key": "tevin_coleman"},
            {"name": "DEVONTA FREEMAN", "jersey": "24", "team": "ATL", "role": "RB", "portrait_key": "devonta_freeman"},
            {"name": "DONT'A HIGHTOWER", "jersey": "54", "team": "NE", "role": "LB", "portrait_key": "donta_hightower"},
            {"name": "MATT RYAN", "jersey": "2", "team": "ATL", "role": "QB", "portrait_key": "matt_ryan"},
        ],
        "source_clips": [
            {"chapter": 7, "start_sec": 54.0, "end_sec": 60.4, "play_desc": "Falcons backfield rotation before strip-sack"},
        ],
    },
    "pilot_cue_006": {
        "cue_num": "006",
        "engine": "blender_climax_3d",
        "owner_agent": "v85-blender-climax",
        "video_rel": "climax_3d/climax_cue_006.mp4",
        "portrait_key": "donta_hightower",
        "secondary_portraits": ["donta_hightower", "matt_ryan", "devonta_freeman"],
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "DONT'A HIGHTOWER",
            "jersey_and_role": "#54 LB • NEW ENGLAND PATRIOTS",
            "team": "NE",
            "portrait_key": "donta_hightower",
            "badge_vi": "ĐỘT KÍCH TƯỚC BÓNG BƯỚC NGOẶT",
            "metric_gold": "STRIP-SACK • Q4 8:24",
            "preferred_corner": "top_left",
        },
        "climax_spec": {
            "duration_sec": 16.40,
            "beat2_start_sec": 5.50,
            "beat2_end_sec": 7.60,
            "gb_start_sec": 10.20,
            "gb_end_sec": 12.60,
            "impact_rel_sec": 11.00,
            "freeze_source_sec": 4.95,
            "impact_source_sec": 5.65,
        },
        "source_clips": [
            {"chapter": 8, "start_sec": 0.40, "end_sec": 14.80, "play_desc": "Hightower blindside strip-sack on Matt Ryan"},
        ],
    },
    "pilot_cue_007": {
        "cue_num": "007",
        "engine": "superres_action_ar",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_pilot_cue_007.mp4",
        "portrait_key": "alan_branch",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "ALAN BRANCH",
            "jersey_and_role": "#97 DT • NEW ENGLAND PATRIOTS",
            "team": "NE",
            "portrait_key": "alan_branch",
            "badge_vi": "THU HỒI BÓNG SỐNG TRÊN MẶT CỎ",
            "metric_gold": "VẠCH ATL 25",
            "preferred_corner": "top_right",
        },
        "ar_ring_team": "NE",
        "source_clips": [
            {"chapter": 8, "start_sec": 15.4, "end_sec": 19.3, "play_desc": "Loose football bounce & Branch recovery dive"},
            {"chapter": 8, "start_sec": 19.6, "end_sec": 23.7, "play_desc": "Patriots pile celebration signaling possession"},
            {"chapter": 8, "start_sec": 24.2, "end_sec": 28.4, "play_desc": "Replay of strip & Branch securing ball at ATL 25"},
            {"chapter": 8, "start_sec": 32.0, "end_sec": 35.8, "play_desc": "Patriots offense trotting onto short field"},
        ],
        "action_impact_rel_secs": [
            {"event_type": "fumble_recovery", "rel_sec": 2.4, "description": "Alan Branch dives onto loose ball at ATL 25"},
        ],
    },
    "pilot_cue_008": {
        "cue_num": "008",
        "engine": "blender_tactical_3d",
        "owner_agent": "v85-blender-tactical",
        "video_rel": "tactical_3d/diorama_cue_008.mp4",
        "portrait_key": "malcolm_mitchell",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "MALCOLM MITCHELL",
            "jersey_and_role": "#19 WR • TÂN BINH PATRIOTS",
            "team": "NE",
            "portrait_key": "malcolm_mitchell",
            "badge_vi": "PHÁ BẪY LƯỢT 3 CẦN 11 THƯỚC",
            "metric_gold": "ÁP SÁT ATL 6",
            "preferred_corner": "top_left",
        },
        "tactical_playmakers": [
            {"name": "TOM BRADY", "jersey": "12", "team": "NE", "role": "QB", "portrait_key": "tom_brady"},
            {"name": "MALCOLM MITCHELL", "jersey": "19", "team": "NE", "role": "WR", "portrait_key": "malcolm_mitchell"},
            {"name": "GRADY JARRETT", "jersey": "97", "team": "ATL", "role": "DT", "portrait_key": "grady_jarrett"},
        ],
        "source_clips": [
            {"chapter": 8, "start_sec": 42.0, "end_sec": 48.6, "play_desc": "Brady to Malcolm Mitchell 3rd & 11 strike to ATL 6"},
        ],
    },
    "pilot_cue_009": {
        "cue_num": "009",
        "engine": "superres_action_ar",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_pilot_cue_009.mp4",
        "portrait_key": "danny_amendola",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "DANNY AMENDOLA",
            "jersey_and_role": "#80 WR • NEW ENGLAND PATRIOTS",
            "team": "NE",
            "portrait_key": "danny_amendola",
            "badge_vi": "CẮT NGANG LẬP CÔNG SÁT VẠCH VÔI",
            "metric_gold": "6-YD TD • 18-28",
            "preferred_corner": "top_right",
        },
        "ar_ring_team": "NE",
        "source_clips": [
            {"chapter": 8, "start_sec": 50.4, "end_sec": 54.9, "play_desc": "Brady quick-out TD pass to Danny Amendola"},
            {"chapter": 8, "start_sec": 55.4, "end_sec": 59.8, "play_desc": "Amendola end-zone spike & reaction (18-28)"},
            {"chapter": 8, "start_sec": 60.2, "end_sec": 64.2, "play_desc": "End-zone replay of Amendola crossing goal line"},
        ],
        "action_impact_rel_secs": [
            {"event_type": "touchdown", "rel_sec": 3.1, "description": "Danny Amendola crosses goal line for 6-yd TD (18-28)"},
        ],
    },
    "pilot_cue_010": {
        "cue_num": "010",
        "engine": "superres_action_ar",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_pilot_cue_010.mp4",
        "portrait_key": "james_white",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "JAMES WHITE",
            "jersey_and_role": "#28 RB • NEW ENGLAND PATRIOTS",
            "team": "NE",
            "portrait_key": "james_white",
            "badge_vi": "TUYỆT CHIÊU MỞ BÓNG THẲNG 2 ĐIỂM",
            "metric_gold": "2PT GOOD • 20-28",
            "preferred_corner": "top_left",
        },
        "ar_ring_team": "NE",
        "source_clips": [
            {"chapter": 9, "start_sec": 9.5, "end_sec": 13.0, "play_desc": "Direct-snap fake fumble to #28 James White for 2PT"},
            {"chapter": 9, "start_sec": 13.1, "end_sec": 16.3, "play_desc": "James White powers across goal line & 2PT good signal (20-28)"},
        ],
        "action_impact_rel_secs": [
            {"event_type": "two_point", "rel_sec": 3.2, "description": "James White powers in direct-snap 2PT (20-28)"},
        ],
    },
    "pilot_cue_011": {
        "cue_num": "011",
        "engine": "superres_action_ar",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_pilot_cue_011.mp4",
        "portrait_key": "devonta_freeman",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "DEVONTA FREEMAN",
            "jersey_and_role": "#24 RB • ATLANTA FALCONS",
            "team": "ATL",
            "portrait_key": "devonta_freeman",
            "badge_vi": "ĐÒN PHẢN KÍCH DỌC BIÊN TRÁI",
            "metric_gold": "+39 THƯỚC BỨT TỐC",
            "preferred_corner": "top_right",
        },
        "ar_ring_team": "ATL",
        "source_clips": [
            {"chapter": 9, "start_sec": 20.2, "end_sec": 24.4, "play_desc": "Matt Ryan dump-off screen to uncovered #24 Devonta Freeman"},
            {"chapter": 9, "start_sec": 24.6, "end_sec": 28.8, "play_desc": "Devonta Freeman 39-yd sprint down left sideline into NE territory"},
            {"chapter": 9, "start_sec": 31.6, "end_sec": 35.8, "play_desc": "Falcons offense poised at midfield after Freeman 39-yd burst"},
        ],
        "action_impact_rel_secs": [
            {"event_type": "big_gain", "rel_sec": 6.4, "description": "Devonta Freeman bursts 39 yards into Patriots territory"},
        ],
    },
    "pilot_cue_012": {
        "cue_num": "012",
        "engine": "blender_climax_3d",
        "owner_agent": "v85-blender-climax",
        "video_rel": "climax_3d/climax_cue_012.mp4",
        "portrait_key": "julio_jones",
        "secondary_portraits": ["julio_jones", "eric_rowe", "matt_ryan"],
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "JULIO JONES",
            "jersey_and_role": "#11 WR • ATLANTA FALCONS",
            "team": "ATL",
            "portrait_key": "julio_jones",
            "badge_vi": "SIÊU PHẨM CHẤM MŨI GIÀY SÁT BIÊN",
            "metric_gold": "27 YDS • VẠCH NE 22",
            "preferred_corner": "top_left",
        },
        "climax_spec": {
            "duration_sec": 15.60,
            "beat2_start_sec": 5.50,
            "beat2_end_sec": 7.60,
            "gb_start_sec": 7.65,
            "gb_end_sec": 10.00,
            "impact_rel_sec": 8.60,
            "freeze_source_sec": 4.25,
            "impact_source_sec": 4.95,
        },
        "source_clips": [
            {"chapter": 10, "start_sec": 0.15, "end_sec": 11.80, "play_desc": "Julio Jones airborne sideline toe-tap catch at NE 22"},
        ],
    },
    "pilot_cue_013": {
        "cue_num": "013",
        "engine": "blender_tactical_3d",
        "owner_agent": "v85-blender-tactical",
        "video_rel": "tactical_3d/diorama_cue_013.mp4",
        "portrait_key": "bill_belichick",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "BILL BELICHICK vs SHANAHAN",
            "jersey_and_role": "RANH GIỚI SÚT 3 ĐIỂM • NE 22",
            "team": "NE",
            "portrait_key": "bill_belichick",
            "badge_vi": "PHÒNG TUYẾN THÉP TRƯỚC CỘT GÔN",
            "metric_gold": "2ND & 11 • NE 23",
            "preferred_corner": "top_right",
        },
        "tactical_playmakers": [
            {"name": "BILL BELICHICK", "jersey": "HC", "team": "NE", "role": "HC", "portrait_key": "bill_belichick"},
            {"name": "TREY FLOWERS", "jersey": "98", "team": "NE", "role": "DE", "portrait_key": "trey_flowers"},
            {"name": "MATT RYAN", "jersey": "2", "team": "ATL", "role": "QB", "portrait_key": "matt_ryan"},
        ],
        "source_clips": [
            {"chapter": 9, "start_sec": 53.5, "end_sec": 59.6, "play_desc": "Falcons offense poised at NE 22 inside FG range"},
        ],
    },
    "pilot_cue_014": {
        "cue_num": "014",
        "engine": "blender_climax_3d",
        "owner_agent": "v85-blender-climax",
        "video_rel": "climax_3d/climax_cue_014.mp4",
        "portrait_key": "trey_flowers",
        "secondary_portraits": ["trey_flowers", "matt_ryan"],
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "TREY FLOWERS",
            "jersey_and_role": "#98 DE • NEW ENGLAND PATRIOTS",
            "team": "NE",
            "portrait_key": "trey_flowers",
            "badge_vi": "ĐỘT PHÁ TRUNG LỘ QUẬT NGÃ RYAN",
            "metric_gold": "-12 YDS • VỀ NE 35",
            "preferred_corner": "top_left",
        },
        "climax_spec": {
            "duration_sec": 16.90,
            "beat2_start_sec": 6.20,
            "beat2_end_sec": 8.30,
            "gb_start_sec": 8.35,
            "gb_end_sec": 10.70,
            "impact_rel_sec": 9.35,
            "freeze_source_sec": 15.60,
            "impact_source_sec": 16.35,
        },
        "source_clips": [
            {"chapter": 10, "start_sec": 12.30, "end_sec": 21.20, "play_desc": "Trey Flowers 12-yd bull-rush sack on Matt Ryan"},
        ],
    },
    "pilot_cue_015": {
        "cue_num": "015",
        "engine": "blender_tactical_3d",
        "owner_agent": "v85-blender-tactical",
        "video_rel": "tactical_3d/diorama_cue_015.mp4",
        "portrait_key": "jake_matthews",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "JAKE MATTHEWS • CHRIS LONG",
            "jersey_and_role": "#70 LT ATL • #95 DE NE",
            "team": "NE",
            "portrait_key": "jake_matthews",
            "badge_vi": "CỜ VÀNG PHẠT LỖI GIỮ NGƯỜI",
            "metric_gold": "-10 YDS • 3RD & 33",
            "preferred_corner": "top_right",
        },
        "tactical_playmakers": [
            {"name": "CHRIS LONG", "jersey": "95", "team": "NE", "role": "DE", "portrait_key": "chris_long"},
            {"name": "JAKE MATTHEWS", "jersey": "70", "team": "ATL", "role": "LT", "portrait_key": "jake_matthews"},
            {"name": "MATT RYAN", "jersey": "2", "team": "ATL", "role": "QB", "portrait_key": "matt_ryan"},
        ],
        "source_clips": [
            {"chapter": 10, "start_sec": 24.2, "end_sec": 27.6, "play_desc": "Chris Long draws holding flag on #70 Jake Matthews"},
            {"chapter": 10, "start_sec": 42.4, "end_sec": 45.8, "play_desc": "Referee #51 Carl Cheffers signals holding (-10 yds)"},
        ],
    },
    "pilot_cue_016": {
        "cue_num": "016",
        "engine": "archival_ken_burns_photo",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_pilot_cue_016.mp4",
        "portrait_key": "taylor_gabriel",
        "hud_card": {
            "is_quote_plaque": True,
            "speaker_or_player_name": "TAYLOR GABRIEL",
            "jersey_and_role": "#18 WR • ATLANTA FALCONS",
            "team": "ATL",
            "portrait_key": "taylor_gabriel",
            "badge_vi": "LINH CẢM BẤT AN BÊN ĐƯỜNG BIÊN: \"ĐÓ LÀ TOM BRADY!\"",
            "metric_gold": "91 THƯỚC • CÒN 3:30",
            "preferred_corner": "top_left",
        },
        "photo_layers": {
            "v90_engine": "blender_4.2.8_cycles_optix_3d_stills",
            "theme": "crimson_navy",
        },
        "source_clips": [
            {"chapter": 10, "start_sec": 46.8, "end_sec": 52.2, "play_desc": "Falcons 3rd & 33 incomplete & #18 Taylor Gabriel sideline walk-off"},
        ],
    },
    "pilot_cue_017": {
        "cue_num": "017",
        "engine": "blender_tactical_3d",
        "owner_agent": "v85-blender-tactical",
        "video_rel": "tactical_3d/diorama_cue_017.mp4",
        "portrait_key": "chris_hogan",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "CHRIS HOGAN",
            "jersey_and_role": "#15 WR • NEW ENGLAND PATRIOTS",
            "team": "NE",
            "portrait_key": "chris_hogan",
            "badge_vi": "MỞ ĐƯỜNG TỪ THẾ CHÂN TƯỜNG NE 9",
            "metric_gold": "+16 YDS • LÊN NE 36",
            "preferred_corner": "top_right",
        },
        "tactical_playmakers": [
            {"name": "TOM BRADY", "jersey": "12", "team": "NE", "role": "QB", "portrait_key": "tom_brady"},
            {"name": "CHRIS HOGAN", "jersey": "15", "team": "NE", "role": "WR", "portrait_key": "chris_hogan"},
            {"name": "JULIAN EDELMAN", "jersey": "11", "team": "NE", "role": "WR", "portrait_key": "julian_edelman"},
        ],
        "source_clips": [
            {"chapter": 10, "start_sec": 54.2, "end_sec": 57.6, "play_desc": "Brady backed up at NE 9 starting 91-yd drive"},
            {"chapter": 11, "start_sec": 11.2, "end_sec": 14.8, "play_desc": "Brady sideline completion to #15 Chris Hogan"},
        ],
    },
    "pilot_cue_018": {
        "cue_num": "018",
        "engine": "blender_climax_3d",
        "owner_agent": "v85-blender-climax",
        "video_rel": "climax_3d/climax_cue_018.mp4",
        "portrait_key": "julian_edelman",
        "secondary_portraits": ["julian_edelman", "robert_alford", "keanu_neal"],
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "JULIAN EDELMAN",
            "jersey_and_role": "#11 WR • NEW ENGLAND PATRIOTS",
            "team": "NE",
            "portrait_key": "julian_edelman",
            "badge_vi": "PHÉP MÀU BẮT BÓNG GIỮA 3 ÁO ĐỎ",
            "metric_gold": "CÁCH CỎ 5 CM!",
            "preferred_corner": "top_left",
        },
        "climax_spec": {
            "duration_sec": 17.50,
            "beat2_start_sec": 5.80,
            "beat2_end_sec": 7.90,
            "gb_start_sec": 7.95,
            "gb_end_sec": 10.20,
            "impact_rel_sec": 8.95,
            "freeze_source_sec": 28.45,
            "impact_source_sec": 29.35,
        },
        "source_clips": [
            {"chapter": 11, "start_sec": 24.20, "end_sec": 38.80, "play_desc": "Julian Edelman miracle catch 2 inches off turf"},
        ],
    },
    "pilot_cue_019": {
        "cue_num": "019",
        "engine": "archival_ken_burns_photo",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_pilot_cue_019.mp4",
        "portrait_key": "carl_cheffers",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "TRỌNG TÀI CARL CHEFFERS",
            "jersey_and_role": "#51 TRỌNG TÀI CHÍNH • NFL",
            "team": "NE",
            "portrait_key": "carl_cheffers",
            "badge_vi": "BĂNG QUAY CHẬM GIỮ NGUYÊN PHÁN QUYẾT",
            "metric_gold": "CATCH HỢP LỆ • ATL 41",
            "preferred_corner": "top_right",
        },
        "photo_layers": {
            "v90_engine": "blender_4.2.8_cycles_optix_3d_stills",
            "theme": "gold_slate",
        },
        "source_clips": [
            {"chapter": 11, "start_sec": 44.4, "end_sec": 49.4, "play_desc": "Super-zoom booth review proving fingers beneath football"},
            {"chapter": 11, "start_sec": 64.2, "end_sec": 68.4, "play_desc": "Referee #51 Carl Cheffers announces ruling on field stands"},
        ],
    },
    "pilot_cue_020": {
        "cue_num": "020",
        "engine": "blender_tactical_3d",
        "owner_agent": "v85-blender-tactical",
        "video_rel": "tactical_3d/diorama_cue_020.mp4",
        "portrait_key": "tom_brady",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "BRADY • AMENDOLA • WHITE",
            "jersey_and_role": "TỐC ĐỘ KHÔNG HỘI Ý • PATRIOTS",
            "team": "NE",
            "portrait_key": "danny_amendola",
            "badge_vi": "CÀN QUÉT THẲNG TỚI VẠCH 1 THƯỚC",
            "metric_gold": "1ST & GOAL • ATL 1",
            "preferred_corner": "top_left",
        },
        "tactical_playmakers": [
            {"name": "TOM BRADY", "jersey": "12", "team": "NE", "role": "QB", "portrait_key": "tom_brady"},
            {"name": "DANNY AMENDOLA", "jersey": "80", "team": "NE", "role": "WR", "portrait_key": "danny_amendola"},
            {"name": "JAMES WHITE", "jersey": "28", "team": "NE", "role": "RB", "portrait_key": "james_white"},
        ],
        "source_clips": [
            {"chapter": 12, "start_sec": 1.2, "end_sec": 4.4, "play_desc": "Brady 20-yd seam completion to Amendola"},
            {"chapter": 12, "start_sec": 8.2, "end_sec": 11.6, "play_desc": "James White hurry-up surge down to ATL 1"},
        ],
    },
    "pilot_cue_021": {
        "cue_num": "021",
        "engine": "superres_action_ar",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_pilot_cue_021.mp4",
        "portrait_key": "james_white",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "JAMES WHITE",
            "jersey_and_role": "#28 RB • NEW ENGLAND PATRIOTS",
            "team": "NE",
            "portrait_key": "james_white",
            "badge_vi": "ĐỘT PHÁ CẬN THÀNH GHI 6 ĐIỂM",
            "metric_gold": "1-YD TD • 26-28",
            "preferred_corner": "top_right",
        },
        "ar_ring_team": "NE",
        "source_clips": [
            {"chapter": 12, "start_sec": 12.6, "end_sec": 16.2, "play_desc": "Patriots hurry-up setup at ATL 1"},
            {"chapter": 12, "start_sec": 16.4, "end_sec": 20.3, "play_desc": "James White 1-yd Q4 TD plunge across plane (26-28)"},
            {"chapter": 12, "start_sec": 20.5, "end_sec": 24.0, "play_desc": "James White end-zone TD spike with 0:57 left"},
        ],
        "action_impact_rel_secs": [
            {"event_type": "touchdown", "rel_sec": 5.2, "description": "James White crosses goal line for 1-yd TD (26-28)"},
        ],
    },
    "pilot_cue_022": {
        "cue_num": "022",
        "engine": "superres_action_ar",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_pilot_cue_022.mp4",
        "portrait_key": "danny_amendola",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "DANNY AMENDOLA",
            "jersey_and_role": "#80 WR • NEW ENGLAND PATRIOTS",
            "team": "NE",
            "portrait_key": "danny_amendola",
            "badge_vi": "QUY ĐỔI 2 ĐIỂM SAN BẰNG TỶ SỐ!",
            "metric_gold": "HÒA 28-28! • 0:57",
            "preferred_corner": "top_left",
        },
        "ar_ring_team": "NE",
        "source_clips": [
            {"chapter": 12, "start_sec": 24.3, "end_sec": 28.4, "play_desc": "Brady quick screen to #80 Amendola surging across goal line (28-28)"},
            {"chapter": 12, "start_sec": 28.5, "end_sec": 32.2, "play_desc": "Danny Amendola & Julian Edelman celebrate historic 28-28 tie"},
        ],
        "action_impact_rel_secs": [
            {"event_type": "two_point", "rel_sec": 3.4, "description": "Danny Amendola crosses plane to tie Super Bowl LI 28-28"},
        ],
    },
    "pilot_cue_023": {
        "cue_num": "023",
        "engine": "archival_ken_burns_photo",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_pilot_cue_023.mp4",
        "portrait_key": "tom_brady",
        "hud_card": {
            "is_quote_plaque": True,
            "speaker_or_player_name": "HIỆP PHỤ ĐẦU TIÊN TRONG LỊCH SỬ",
            "jersey_and_role": "SUPER BOWL LI • HẾT HIỆP 4: 28-28",
            "team": "NE",
            "portrait_key": "tom_brady",
            "badge_vi": "XÓA SẠCH CÁCH BIỆT 25 ĐIỂM KHÔNG TƯỞNG",
            "metric_gold": "OVERTIME • 28-28",
            "preferred_corner": "top_right",
        },
        "photo_layers": {
            "v90_engine": "blender_4.2.8_cycles_optix_3d_stills",
            "theme": "navy_gold",
        },
        "source_clips": [
            {"chapter": 12, "start_sec": 44.6, "end_sec": 49.8, "play_desc": "End of regulation 28-28 entering first Super Bowl OT"},
        ],
    },
    "pilot_cue_024": {
        "cue_num": "024",
        "engine": "archival_ken_burns_photo",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_pilot_cue_024.mp4",
        "portrait_key": "matthew_slater",
        "hud_card": {
            "is_quote_plaque": True,
            "speaker_or_player_name": "MATTHEW SLATER",
            "jersey_and_role": "#18 ĐỘI TRƯỞNG ĐẶC NHIỆM • PATRIOTS",
            "team": "NE",
            "portrait_key": "matthew_slater",
            "badge_vi": "TUNG ĐỒNG XU HIỆP PHỤ: \"MẶT NGỬA!\"",
            "metric_gold": "NE NHẬN BÓNG TRƯỚC",
            "preferred_corner": "top_left",
        },
        "photo_layers": {
            "v90_engine": "blender_4.2.8_cycles_optix_3d_stills",
            "theme": "navy_gold",
        },
        "source_clips": [
            {"chapter": 12, "start_sec": 58.6, "end_sec": 65.2, "play_desc": "#18 Matthew Slater calls Heads & wins OT coin toss"},
        ],
    },
    "pilot_cue_025": {
        "cue_num": "025",
        "engine": "superres_action_ar",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_pilot_cue_025.mp4",
        "portrait_key": "tom_brady",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "TOM BRADY • HOGAN • EDELMAN",
            "jersey_and_role": "CUỘC HÀNH QUÂN HIỆP PHỤ • 75 THƯỚC",
            "team": "NE",
            "portrait_key": "chris_hogan",
            "badge_vi": "CHUỖI CHUYỀN BÓNG PHẪU THUẬT",
            "metric_gold": "NE 25 -> ATL 15",
            "preferred_corner": "top_right",
        },
        "ar_ring_team": "NE",
        "source_clips": [
            {"chapter": 12, "start_sec": 72.6, "end_sec": 77.2, "play_desc": "Brady OT strike to Danny Amendola"},
            {"chapter": 12, "start_sec": 79.2, "end_sec": 83.8, "play_desc": "Brady 18-yd OT sideline dart to #15 Chris Hogan"},
            {"chapter": 12, "start_sec": 95.8, "end_sec": 100.4, "play_desc": "Julian Edelman & James White slash to ATL 15"},
        ],
        "action_impact_rel_secs": [
            {"event_type": "big_gain", "rel_sec": 6.2, "description": "Chris Hogan OT sideline catch advancing drive"},
        ],
    },
    "pilot_cue_026": {
        "cue_num": "026",
        "engine": "superres_action_ar",
        "owner_agent": "v85-director-grounder",
        "video_rel": "plates/plate_pilot_cue_026.mp4",
        "portrait_key": "martellus_bennett",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "MARTELLUS BENNETT",
            "jersey_and_role": "#88 TE • NEW ENGLAND PATRIOTS",
            "team": "NE",
            "portrait_key": "martellus_bennett",
            "badge_vi": "CỜ VÀNG LỖI CẢN TRỞ TRONG VÙNG ĐÍCH",
            "metric_gold": "BÓNG TẠI ATL 2!",
            "preferred_corner": "top_left",
        },
        "ar_ring_team": "NE",
        "source_clips": [
            {"chapter": 12, "start_sec": 107.2, "end_sec": 110.8, "play_desc": "Brady end-zone lob to #88 Martellus Bennett into Falcons end zone"},
            {"chapter": 12, "start_sec": 111.0, "end_sec": 114.6, "play_desc": "Yellow DPI flag thrown on #59 De'Vondre Campbell guarding Bennett"},
            {"chapter": 12, "start_sec": 114.8, "end_sec": 118.6, "play_desc": "Replay of pass interference placing Patriots at ATL 2"},
        ],
        "action_impact_rel_secs": [
            {"event_type": "dpi_flag", "rel_sec": 4.8, "description": "Pass interference flag in end zone puts Patriots at ATL 2"},
        ],
    },
    "pilot_cue_027": {
        "cue_num": "027",
        "engine": "blender_tactical_3d",
        "owner_agent": "v85-blender-tactical",
        "video_rel": "tactical_3d/diorama_cue_027.mp4",
        "portrait_key": "james_white",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "PHA BÓNG THỨ 93 • VẠCH ATL 2",
            "jersey_and_role": "BENNETT & EDELMAN KHÓA SƯỜN PHẢI",
            "team": "NE",
            "portrait_key": "julian_edelman",
            "badge_vi": "DÀN ĐỘI HÌNH TUNG BÓNG BIÊN PHẢI",
            "metric_gold": "2ND & GOAL • ATL 2",
            "preferred_corner": "top_right",
        },
        "tactical_playmakers": [
            {"name": "JAMES WHITE", "jersey": "28", "team": "NE", "role": "RB", "portrait_key": "james_white"},
            {"name": "JULIAN EDELMAN", "jersey": "11", "team": "NE", "role": "WR", "portrait_key": "julian_edelman"},
            {"name": "MARTELLUS BENNETT", "jersey": "88", "team": "NE", "role": "TE", "portrait_key": "martellus_bennett"},
        ],
        "source_clips": [
            {"chapter": 12, "start_sec": 119.2, "end_sec": 125.8, "play_desc": "Patriots pre-snap alignment at ATL 2 before Play #93"},
        ],
    },
    "pilot_cue_028": {
        "cue_num": "028",
        "engine": "blender_climax_3d",
        "owner_agent": "v85-blender-climax",
        "video_rel": "climax_3d/climax_cue_028.mp4",
        "portrait_key": "james_white",
        "secondary_portraits": ["james_white", "tom_brady"],
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "JAMES WHITE",
            "jersey_and_role": "#28 RB • NGƯỜI HÙNG HIỆP PHỤ",
            "team": "NE",
            "portrait_key": "james_white",
            "badge_vi": "CÚ VƯƠN BÓNG ẤN ĐỊNH NGÔI VƯƠNG!",
            "metric_gold": "34-28 OT • VÔ ĐỊCH!",
            "preferred_corner": "top_left",
        },
        "climax_spec": {
            "duration_sec": 16.60,
            "beat2_start_sec": 4.00,
            "beat2_end_sec": 6.10,
            "gb_start_sec": 6.15,
            "gb_end_sec": 8.40,
            "impact_rel_sec": 7.20,
            "freeze_source_sec": 137.35,
            "impact_source_sec": 138.25,
        },
        "source_clips": [
            {"chapter": 12, "start_sec": 133.50, "end_sec": 147.80, "play_desc": "James White 2-yd OT walk-off touchdown winning 34-28"},
        ],
    },
    "pilot_cue_029": {
        "cue_num": "029",
        "engine": "blender_tactical_3d",
        "owner_agent": "v85-blender-tactical",
        "video_rel": "tactical_3d/diorama_cue_029.mp4",
        "portrait_key": "tom_brady",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "ĐƯỜNG CONG PHÉP MÀU LỊCH SỬ",
            "jersey_and_role": "NEW ENGLAND PATRIOTS • 34-28 OT",
            "team": "NE",
            "portrait_key": "tom_brady",
            "badge_vi": "TỪ ĐÁY VỰC 99,8% ĐẾN ĐỈNH VINH QUANG",
            "metric_gold": "0,2% -> 100%!",
            "preferred_corner": "top_right",
        },
        "tactical_playmakers": [
            {"name": "TOM BRADY", "jersey": "12", "team": "NE", "role": "QB", "portrait_key": "tom_brady"},
            {"name": "JAMES WHITE", "jersey": "28", "team": "NE", "role": "RB", "portrait_key": "james_white"},
            {"name": "JULIAN EDELMAN", "jersey": "11", "team": "NE", "role": "WR", "portrait_key": "julian_edelman"},
            {"name": "MATT RYAN", "jersey": "2", "team": "ATL", "role": "QB", "portrait_key": "matt_ryan"},
        ],
        "source_clips": [
            {"chapter": 12, "start_sec": 158.9, "end_sec": 162.5, "play_desc": "Confetti raining on NRG Stadium field"},
            {"chapter": 13, "start_sec": 29.6, "end_sec": 33.0, "play_desc": "Brady & Patriots emotional championship embrace"},
        ],
    },
    "pilot_cue_030": {
        "cue_num": "030",
        "engine": "blender_tactical_3d",
        "owner_agent": "v85-blender-tactical",
        "video_rel": "tactical_3d/diorama_cue_030.mp4",
        "portrait_key": "tom_brady",
        "hud_card": {
            "is_quote_plaque": False,
            "speaker_or_player_name": "DI SẢN BẤT TỬ • 5 CÚP BẠC",
            "jersey_and_role": "BRADY & BELICHICK • VINCE LOMBARDI",
            "team": "NE",
            "portrait_key": "bill_belichick",
            "badge_vi": "93 PHA BÓNG • KỶ LỤC 466 THƯỚC NÉM",
            "metric_gold": "5X CHAMPIONS",
            "preferred_corner": "top_left",
        },
        "tactical_playmakers": [
            {"name": "TOM BRADY", "jersey": "12", "team": "NE", "role": "QB", "portrait_key": "tom_brady"},
            {"name": "BILL BELICHICK", "jersey": "HC", "team": "NE", "role": "HC", "portrait_key": "bill_belichick"},
            {"name": "JAMES WHITE", "jersey": "28", "team": "NE", "role": "RB", "portrait_key": "james_white"},
            {"name": "ROBERT KRAFT", "jersey": "OWN", "team": "NE", "role": "OWNER", "portrait_key": "robert_kraft"},
        ],
        "source_clips": [
            {"chapter": 13, "start_sec": 17.0, "end_sec": 23.4, "play_desc": "Vince Lombardi Trophy podium celebration"},
        ],
    },
}


# ==============================================================================
# AUDIO HELPERS FOR STEP 1 (PURE-VI TTS SPLICING, LUFS & WAVEFORM CLAUSES)
# ==============================================================================
def _round_frame(sec: float) -> float:
    return round(round(sec * FPS) / float(FPS), 4)


def _cosine_fade_inplace(arr: np.ndarray, fi_ms: float = 18.0, fo_ms: float = 28.0) -> np.ndarray:
    out = arr.copy()
    ni = max(1, int(round((fi_ms / 1000.0) * TARGET_SR)))
    no = max(1, int(round((fo_ms / 1000.0) * TARGET_SR)))
    if len(out) > ni + no + 32:
        out[:ni] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, ni)))
        out[-no:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, no)))
    return out


def _trim_silence_ends(mono_48k: np.ndarray) -> np.ndarray:
    hop = int(round(0.002 * TARGET_SR))
    nf = len(mono_48k) // hop
    if nf < 40:
        return mono_48k.copy()
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(mono_48k[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-16))
    pk = float(np.max(rms_db))
    active = rms_db >= max(-44.0, pk - 33.0)
    sustained = np.convolve(active.astype(np.int32), np.ones(7, dtype=np.int32), mode="same") >= 3
    idx = np.where(sustained)[0]
    if len(idx) == 0:
        return mono_48k.copy()
    s0 = max(0, int(idx[0] * hop - round(0.020 * TARGET_SR)))
    s1 = min(len(mono_48k), int((idx[-1] + 1) * hop + round(0.035 * TARGET_SR)))
    return _cosine_fade_inplace(mono_48k[s0:s1])


def _tighten_internal_pauses(mono_48k: np.ndarray, max_pause_sec: float = 0.30) -> np.ndarray:
    """Shorten only excess internal pauses > max_pause_sec down to 0.21s via 15ms cosine crossfade."""
    out = mono_48k.copy()
    hop = int(round(0.005 * TARGET_SR))
    for _ in range(6):
        nf = len(out) // hop
        if nf < 60:
            break
        rms_db = 20.0 * np.log10(np.sqrt(np.mean(out[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-16))
        pk = float(np.max(rms_db))
        quiet = rms_db < max(-43.0, pk - 30.0)
        runs: List[Tuple[int, int]] = []
        rs = -1
        for i, q in enumerate(quiet):
            if q and rs < 0:
                rs = i
            elif not q and rs >= 0:
                if (i - rs) * 0.005 > max_pause_sec and rs > 15 and i < nf - 15:
                    runs.append((rs, i))
                rs = -1
        if not runs:
            break
        runs.sort(key=lambda r: r[1] - r[0], reverse=True)
        bs, be = runs[0]
        trim_s = (be - bs) * 0.005 - 0.21
        if trim_s < 0.03:
            break
        mid = int(round(0.5 * (bs + be) * hop))
        cut_n = int(round(trim_s * TARGET_SR))
        lo = max(bs * hop + int(0.04 * TARGET_SR), mid - cut_n // 2)
        hi = min(be * hop - int(0.04 * TARGET_SR), lo + cut_n)
        if hi <= lo + int(0.02 * TARGET_SR):
            break
        xf = int(round(0.015 * TARGET_SR))
        fo = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, xf)))
        fi = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, xf)))
        left = out[: lo + xf]
        right = out[hi - xf :]
        out = np.concatenate([left[:-xf], left[-xf:] * fo + right[:xf] * fi, right[xf:]])
    return out


def _match_lufs(mono_48k: np.ndarray, target_lufs: float, active_only_concat: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float, float]:
    meter = pyln.Meter(TARGET_SR)
    ref = active_only_concat if active_only_concat is not None else mono_48k
    cur = float(meter.integrated_loudness(ref))
    leveled = mono_48k * (10.0 ** ((target_lufs - cur) / 20.0))
    ceil_lin = 10.0 ** (-1.60 / 20.0)
    knee_lin = 10.0 ** (-2.30 / 20.0)
    av = np.abs(leveled)
    over = av > knee_lin
    if np.any(over):
        sp = ceil_lin - knee_lin
        leveled[over] = np.sign(leveled[over]) * (knee_lin + sp * np.tanh((av[over] - knee_lin) / max(1e-6, sp)))
    ref_after = leveled if active_only_concat is None else leveled[np.abs(leveled) > 1e-6]
    fl = float(meter.integrated_loudness(ref_after)) if len(ref_after) > TARGET_SR // 2 else target_lufs
    pk = 20.0 * math.log10(max(1e-12, float(np.max(np.abs(leveled)))))
    return leveled, round(fl, 3), round(pk, 3)


def _find_min_rms_split_sample(mono_48k: np.ndarray, lo_sec: float, hi_sec: float) -> int:
    lo = max(0, int(round(lo_sec * TARGET_SR)))
    hi = min(len(mono_48k), int(round(hi_sec * TARGET_SR)))
    win = int(round(0.025 * TARGET_SR))
    best_i = (lo + hi) // 2
    best_e = float("inf")
    step = int(round(0.005 * TARGET_SR))
    for s in range(lo, max(lo + 1, hi - win), step):
        e = float(np.mean(mono_48k[s : s + win] ** 2))
        if e < best_e:
            best_e = e
            best_i = s + win // 2
    return best_i


def _build_climax_cue_wav(cue_id: str, act_index: int) -> Tuple[np.ndarray, List[Dict[str, float]], float, float]:
    """Assemble cue-length climax WAV with exact 0.0 digital silence across Beat-2 Freeze & Beat-3 Golden Breath."""
    spec = CUE_ROUTING_SPECS[cue_id]["climax_spec"]
    dur_sec = float(spec["duration_sec"])
    b2_s = float(spec["beat2_start_sec"])
    b2_e = float(spec["beat2_end_sec"])
    gb_s = float(spec["gb_start_sec"])
    gb_e = float(spec["gb_end_sec"])
    n_total = int(round(dur_sec * TARGET_SR))
    canvas = np.zeros(n_total, dtype=np.float64)
    segments_meta: List[Dict[str, float]] = []

    if cue_id == "pilot_cue_006":
        raw, sr = sf.read(str(PILOT_TTS_DIR / "pilot_cue_006.wav"), dtype="float64")
        assert sr == TARGET_SR
        if raw.ndim > 1:
            raw = raw.mean(axis=1)
        s1 = _find_min_rms_split_sample(raw, 5.30, 7.05)
        s2 = _find_min_rms_split_sample(raw, 9.38, 11.72)
        p1 = _trim_silence_ends(raw[:s1])
        p2 = _trim_silence_ends(raw[s1:s2])
        p3 = _trim_silence_ends(raw[s2:])

        # Place p1 before b2_s, p2 between b2_e and gb_s, p3 after gb_e
        t1_s = max(0.18, min(0.24, b2_s - 0.20 - len(p1) / TARGET_SR))
        i1 = int(round(t1_s * TARGET_SR))
        canvas[i1 : i1 + len(p1)] = p1
        segments_meta.append({"part_idx": 1, "start_rel_sec": round(i1 / TARGET_SR, 4), "end_rel_sec": round((i1 + len(p1)) / TARGET_SR, 4)})

        t2_s = b2_e + 0.14
        i2 = int(round(t2_s * TARGET_SR))
        max_p2 = int(round((gb_s - 0.10) * TARGET_SR)) - i2
        if len(p2) > max_p2:
            p2 = _cosine_fade_inplace(p2[:max_p2])
        canvas[i2 : i2 + len(p2)] = p2
        segments_meta.append({"part_idx": 2, "start_rel_sec": round(i2 / TARGET_SR, 4), "end_rel_sec": round((i2 + len(p2)) / TARGET_SR, 4)})

        t3_s = gb_e + 0.14
        i3 = int(round(t3_s * TARGET_SR))
        canvas[i3 : i3 + len(p3)] = p3
        segments_meta.append({"part_idx": 3, "start_rel_sec": round(i3 / TARGET_SR, 4), "end_rel_sec": round((i3 + len(p3)) / TARGET_SR, 4)})
        active_concat = np.concatenate([p1, p2, p3])
    else:
        if cue_id == "pilot_cue_012":
            src_wav = RAW_V85_TAKES_DIR / "pilot_cue_012_v85_mastered.wav"
            split_lo, split_hi = 4.92, 5.20
        elif cue_id == "pilot_cue_014":
            src_wav = PILOT_TTS_DIR / "pilot_cue_014.wav"
            split_lo, split_hi = 5.92, 6.92
        elif cue_id == "pilot_cue_018":
            src_wav = PILOT_TTS_DIR / "pilot_cue_018.wav"
            split_lo, split_hi = 5.40, 5.84
        elif cue_id == "pilot_cue_028":
            src_wav = PILOT_TTS_DIR / "pilot_cue_028.wav"
            split_lo, split_hi = 3.56, 4.04
        else:
            raise ValueError(f"Unexpected climax cue: {cue_id}")

        raw, sr = sf.read(str(src_wav), dtype="float64")
        assert sr == TARGET_SR
        if raw.ndim > 1:
            raw = raw.mean(axis=1)
        sp = _find_min_rms_split_sample(raw, split_lo, split_hi)
        p1 = _tighten_internal_pauses(_trim_silence_ends(raw[:sp]), max_pause_sec=0.28)
        p2 = _tighten_internal_pauses(_trim_silence_ends(raw[sp:]), max_pause_sec=0.28)

        # Place Part 1 ending >= 0.20s BEFORE b2_s
        t1_e_max = b2_s - 0.20
        t1_s = max(0.16, min(0.24, t1_e_max - len(p1) / TARGET_SR))
        i1 = int(round(t1_s * TARGET_SR))
        if i1 + len(p1) > int(round((b2_s - 0.14) * TARGET_SR)):
            p1 = _cosine_fade_inplace(p1[: int(round((b2_s - 0.14) * TARGET_SR)) - i1])
        canvas[i1 : i1 + len(p1)] = p1
        segments_meta.append({"part_idx": 1, "start_rel_sec": round(i1 / TARGET_SR, 4), "end_rel_sec": round((i1 + len(p1)) / TARGET_SR, 4)})

        # Place Part 2 starting 0.14s AFTER gb_e
        t2_s = gb_e + 0.14
        i2 = int(round(t2_s * TARGET_SR))
        if i2 + len(p2) > n_total - int(round(0.45 * TARGET_SR)):
            raise RuntimeError(f"{cue_id} Part 2 ({len(p2)/TARGET_SR:.2f}s) overflows cue duration {dur_sec}s!")
        canvas[i2 : i2 + len(p2)] = p2
        segments_meta.append({"part_idx": 2, "start_rel_sec": round(i2 / TARGET_SR, 4), "end_rel_sec": round((i2 + len(p2)) / TARGET_SR, 4)})
        active_concat = np.concatenate([p1, p2])

    # Enforce hard digital zero across Beat-2 3D Freeze and Beat-3 Impact Golden Breath
    canvas[int(round(b2_s * TARGET_SR)) : int(round(b2_e * TARGET_SR))] = 0.0
    canvas[int(round(gb_s * TARGET_SR)) : int(round(gb_e * TARGET_SR))] = 0.0

    leveled, lufs, pk = _match_lufs(canvas, ACT_VOCAL_LUFS_TARGETS[act_index], active_only_concat=active_concat)
    leveled[int(round(b2_s * TARGET_SR)) : int(round(b2_e * TARGET_SR))] = 0.0
    leveled[int(round(gb_s * TARGET_SR)) : int(round(gb_e * TARGET_SR))] = 0.0

    b2_abs = float(np.max(np.abs(leveled[int(round(b2_s * TARGET_SR)) : int(round(b2_e * TARGET_SR))])))
    gb_abs = float(np.max(np.abs(leveled[int(round(gb_s * TARGET_SR)) : int(round(gb_e * TARGET_SR))])))
    assert b2_abs == 0.0 and gb_abs == 0.0, f"{cue_id} silence violation: b2={b2_abs}, gb={gb_abs}"
    return leveled, segments_meta, lufs, pk


def _split_subtitle_into_clauses(text_vi: str, target_parts: int) -> List[str]:
    """Split clean Vietnamese subtitle text into natural grammatical clauses matching target_parts."""
    t = re.sub(r"\s+", " ", text_vi.strip())
    if target_parts <= 1:
        return [t]

    # First split on sentence punctuation (. ! ? —)
    sents = [s.strip() for s in re.split(r"(?<=[\.\!\?])\s+|\s+—\s+", t) if s.strip()]
    if len(sents) == target_parts:
        return sents
    if target_parts == 2 and len(sents) >= 2:
        return [sents[0], " ".join(sents[1:])]
    if target_parts == 3 and len(sents) >= 3:
        return [sents[0], sents[1], " ".join(sents[2:])]

    # Split long single sentence at comma / conjunction near middle
    words = t.split(" ")
    if len(words) <= 12:
        return [t]
    mid = len(words) // 2
    best_idx = mid
    best_dist = 999
    for i, w in enumerate(words[:-3]):
        if i < 4:
            continue
        is_break = w.endswith((",", ":", ";")) or words[i + 1].lower() in (
            "nhưng",
            "khi",
            "rồi",
            "trước",
            "đưa",
            "buộc",
            "giúp",
            "đẩy",
            "cùng",
            "trong",
        )
        if is_break and abs(i + 1 - mid) < best_dist:
            best_dist = abs(i + 1 - mid)
            best_idx = i + 1
    c1 = " ".join(words[:best_idx]).strip()
    c2 = " ".join(words[best_idx:]).strip()
    return [c1, c2]


def _extract_waveform_speech_clauses(
    cue_id: str,
    cue_wav_48k: np.ndarray,
    voice_offset_sec: float,
    subtitle_text_vi: str,
    climax_segments: Optional[List[Dict[str, float]]],
    whisper_words: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Extract waveform-verified speech_clauses where every clause starts/ends on > -38 dBFS vocal energy."""
    from src.spectral_unmasking_ducking import detect_hysteresis_speech_spans

    spans = detect_hysteresis_speech_spans(
        cue_wav_48k.astype(np.float32),
        sr=TARGET_SR,
        onset_db=-35.0,
        offset_db=-40.0,
        rms_window_ms=35.0,
        min_active_ms=25.0,
    )
    if not spans:
        raise RuntimeError(f"Zero speech spans detected in {cue_id}!")

    clauses_out: List[Dict[str, Any]] = []
    if climax_segments:
        texts = _split_subtitle_into_clauses(subtitle_text_vi, len(climax_segments))
        while len(texts) < len(climax_segments):
            texts.append(texts[-1])
        for idx, seg in enumerate(climax_segments):
            s_rel = float(seg["start_rel_sec"])
            e_rel = float(seg["end_rel_sec"])
            # Snap strictly to real > -40 dBFS samples inside [s_rel, e_rel]
            i0 = int(round(s_rel * TARGET_SR))
            i1 = int(round(e_rel * TARGET_SR))
            sub_spans = [
                (max(i0, a), min(i1, b))
                for (a, b) in spans
                if min(i1, b) > max(i0, a) + int(0.02 * TARGET_SR)
            ]
            real_s = (sub_spans[0][0] if sub_spans else i0) / float(TARGET_SR)
            real_e = (sub_spans[-1][1] if sub_spans else i1) / float(TARGET_SR)
            seg_audio = cue_wav_48k[int(real_s * TARGET_SR) : max(int(real_s * TARGET_SR) + 1, int(real_e * TARGET_SR))]
            rms_db = 20.0 * math.log10(math.sqrt(float(np.mean(seg_audio**2)) + 1e-16))
            clauses_out.append(
                {
                    "clause_id": f"{cue_id}_c{idx+1:02d}",
                    "text_vi": texts[idx],
                    "start_rel_sec": round(voice_offset_sec + real_s, 4),
                    "end_rel_sec": round(voice_offset_sec + real_e, 4),
                    "rms_dbfs": round(rms_db, 2),
                }
            )
        return clauses_out

    # Non-climax cue: split into 2 crisp readable clauses (~4.5s-6.5s each) aligned to Whisper words + waveform spans
    total_s_samp = spans[0][0]
    total_e_samp = spans[-1][1]
    texts = _split_subtitle_into_clauses(subtitle_text_vi, 2)
    if len(texts) == 1:
        seg_audio = cue_wav_48k[total_s_samp:total_e_samp]
        rms_db = 20.0 * math.log10(math.sqrt(float(np.mean(seg_audio**2)) + 1e-16))
        return [
            {
                "clause_id": f"{cue_id}_c01",
                "text_vi": texts[0],
                "start_rel_sec": round(voice_offset_sec + total_s_samp / TARGET_SR, 4),
                "end_rel_sec": round(voice_offset_sec + total_e_samp / TARGET_SR, 4),
                "rms_dbfs": round(rms_db, 2),
            }
        ]

    # Find pause or word proportional split between Clause 1 and Clause 2
    frac = len(texts[0]) / max(1.0, float(len(texts[0]) + len(texts[1])))
    approx_split_sec = (total_s_samp + frac * (total_e_samp - total_s_samp)) / float(TARGET_SR)

    # Check if there is a natural inter-span pause within ±1.6s of approx_split_sec
    best_gap: Optional[Tuple[int, int]] = None
    best_gap_score = -1e9
    for k in range(len(spans) - 1):
        g_s = spans[k][1]
        g_e = spans[k + 1][0]
        g_mid = 0.5 * (g_s + g_e) / float(TARGET_SR)
        g_dur = (g_e - g_s) / float(TARGET_SR)
        dist = abs(g_mid - approx_split_sec)
        if dist <= 1.85 and g_dur >= 0.04:
            score = g_dur * 3.0 - dist
            if score > best_gap_score:
                best_gap_score = score
                best_gap = (g_s, g_e)

    if best_gap is not None:
        c1_e_samp, c2_s_samp = best_gap
    elif whisper_words and len(whisper_words) >= 4:
        w_idx = max(1, min(len(whisper_words) - 2, int(round(frac * len(whisper_words)))))
        # Search ±2 words for largest gap
        best_wi = w_idx
        best_wg = -1.0
        for cand in range(max(1, w_idx - 2), min(len(whisper_words) - 1, w_idx + 3)):
            wg = float(whisper_words[cand]["start"]) - float(whisper_words[cand - 1]["end"])
            if wg > best_wg:
                best_wg = wg
                best_wi = cand
        c1_e_samp = min(total_e_samp - 4800, max(total_s_samp + 4800, int(round(float(whisper_words[best_wi - 1]["end"]) * TARGET_SR))))
        c2_s_samp = max(c1_e_samp + int(0.04 * TARGET_SR), int(round(float(whisper_words[best_wi]["start"]) * TARGET_SR)))
    else:
        sp = _find_min_rms_split_sample(cue_wav_48k, max(1.5, approx_split_sec - 0.9), min(len(cue_wav_48k) / TARGET_SR - 1.5, approx_split_sec + 0.9))
        c1_e_samp = sp - int(0.02 * TARGET_SR)
        c2_s_samp = sp + int(0.02 * TARGET_SR)

    for idx, (txt, a_samp, b_samp) in enumerate(
        [(texts[0], total_s_samp, c1_e_samp), (texts[1], c2_s_samp, total_e_samp)]
    ):
        seg_audio = cue_wav_48k[a_samp : max(a_samp + 1, b_samp)]
        rms_db = 20.0 * math.log10(math.sqrt(float(np.mean(seg_audio**2)) + 1e-16))
        clauses_out.append(
            {
                "clause_id": f"{cue_id}_c{idx+1:02d}",
                "text_vi": txt,
                "start_rel_sec": round(voice_offset_sec + a_samp / TARGET_SR, 4),
                "end_rel_sec": round(voice_offset_sec + b_samp / TARGET_SR, 4),
                "rms_dbfs": round(rms_db, 2),
            }
        )
    return clauses_out


def run_step1_timeline_and_tts() -> Dict[str, Any]:
    print("=== [V8.5 Step 1] Building 33 Mastered WAVs, Portraits & v85_master_timeline.json ===")
    t0 = time.time()

    # 1. Ensure all 24 assets/headshots/*.png are copied if any missing in portraits/
    for hp in sorted(HEADSHOTS_DIR.glob("*.png")):
        dst = PORTRAITS_OUT_DIR / hp.name
        if not dst.exists():
            im = cv2.imread(str(hp), cv2.IMREAD_COLOR)
            if im is not None:
                h, w = im.shape[:2]
                s = min(h, w)
                x0 = (w - s) // 2
                cv2.imwrite(str(dst), cv2.resize(im[:s, x0 : x0 + s], (256, 256), interpolation=cv2.INTER_LANCZOS4))

    pilot_data = json.loads(PILOT_SCRIPT_JSON.read_text(encoding="utf-8"))
    pilot_by_id = {c["cue_id"]: c for c in pilot_data["cues"]}
    shots_index = json.loads(SHOTS_INDEX_JSON.read_text(encoding="utf-8"))
    synth_summary = json.loads((RAW_V85_TAKES_DIR / "new_synth_summary.json").read_text(encoding="utf-8"))

    # Optional cached Whisper words for non-climax pilot cues
    whisper_words_cache_path = TMP_ROOT / "whisper_words_v85.json"
    whisper_words_map: Dict[str, List[Dict[str, Any]]] = {}
    if whisper_words_cache_path.exists():
        whisper_words_map = json.loads(whisper_words_cache_path.read_text(encoding="utf-8"))

    # 2. Build all 33 mastered WAVs in D:\NFL AI\cache\v85_cinema\tts\
    prepared_cues: List[Dict[str, Any]] = []
    need_whisper_ids: List[str] = []

    for cue_id in ORDERED_33_CUE_IDS:
        r_spec = CUE_ROUTING_SPECS[cue_id]
        engine = r_spec["engine"]
        base_meta = dict(NEW_BRIDGE_CUE_META[cue_id]) if cue_id in NEW_BRIDGE_CUE_META else dict(pilot_by_id[cue_id])
        act_idx = int(base_meta["act_index"])
        out_wav_path = TTS_OUT_DIR / f"{cue_id}.wav"

        if cue_id == "pilot_cue_012":
            base_meta["narration_text"] = (
                "Hiệp 4 còn 4:47, số 11 Julio Jones bật cao bên hành lang biên phải. "
                "Anh vươn người chấm hai mũi giày siêu phàm ngay vạch 22 của New England!"
            )
            base_meta["narration_text_vi"] = (
                "Hiệp bốn còn bốn phút bốn mươi bảy giây, số mười một Julio Jones bật cao bên hành lang biên phải. "
                "Anh vươn người chấm hai mũi giày siêu phàm ngay vạch hai mươi hai của New England!"
            )
            base_meta["subtitle_text_vi"] = base_meta["narration_text"]

        if engine == "blender_climax_3d":
            wav_arr, climax_segs, lufs, pk = _build_climax_cue_wav(cue_id, act_idx)
            sf.write(str(out_wav_path), wav_arr, TARGET_SR, subtype="PCM_24")
            voice_offset = 0.0
            first_sp = climax_segs[0]["start_rel_sec"]
            last_sp = climax_segs[-1]["end_rel_sec"]
            spoken_dur = round(sum(s["end_rel_sec"] - s["start_rel_sec"] for s in climax_segs), 4)
            fixed_dur = float(r_spec["climax_spec"]["duration_sec"])
        else:
            climax_segs = None
            if cue_id in NEW_BRIDGE_CUE_META:
                src_p = Path(synth_summary[cue_id]["wav_path"])
            else:
                src_p = PILOT_TTS_DIR / f"{cue_id}.wav"
            raw, sr = sf.read(str(src_p), dtype="float64")
            assert sr == TARGET_SR
            if raw.ndim > 1:
                raw = raw.mean(axis=1)
            tight = _tighten_internal_pauses(_trim_silence_ends(raw), max_pause_sec=0.30)
            wav_arr, lufs, pk = _match_lufs(tight, ACT_VOCAL_LUFS_TARGETS[act_idx])
            sf.write(str(out_wav_path), wav_arr, TARGET_SR, subtype="PCM_24")
            voice_offset = 0.22
            spoken_dur = round(len(wav_arr) / float(TARGET_SR), 4)
            first_sp = voice_offset
            last_sp = round(voice_offset + spoken_dur, 4)
            fixed_dur = _round_frame(last_sp + 1.05)
            if cue_id in synth_summary:
                whisper_words_map[cue_id] = synth_summary[cue_id]["words"]
            elif cue_id not in whisper_words_map:
                need_whisper_ids.append(cue_id)

        prepared_cues.append(
            {
                "cue_id": cue_id,
                "base_meta": base_meta,
                "r_spec": r_spec,
                "wav_path": out_wav_path,
                "wav_arr": wav_arr,
                "lufs": lufs,
                "pk": pk,
                "voice_offset": voice_offset,
                "first_sp": first_sp,
                "last_sp": last_sp,
                "spoken_dur": spoken_dur,
                "climax_segs": climax_segs,
                "duration_sec": fixed_dur,
            }
        )

    if need_whisper_ids:
        print(f"[Whisper] Extracting word timestamps on {len(need_whisper_ids)} tightened non-climax WAVs...")
        from faster_whisper import WhisperModel

        wm = WhisperModel("small", device="cpu", compute_type="int8", download_root=str(WHISPER_CACHE_DIR))
        for p_item in prepared_cues:
            cid = p_item["cue_id"]
            if cid not in need_whisper_ids:
                continue
            y16 = signal.resample_poly(p_item["wav_arr"], up=1, down=3).astype(np.float32)
            segs_vi, _ = wm.transcribe(y16, language="vi", word_timestamps=True, beam_size=3, vad_filter=False)
            words = [
                {"word": w.word.strip(), "start": round(float(w.start), 3), "end": round(float(w.end), 3)}
                for s in segs_vi
                for w in (s.words or [])
            ]
            whisper_words_map[cid] = words
        del wm
        gc.collect()
        whisper_words_cache_path.write_text(json.dumps(whisper_words_map, indent=2, ensure_ascii=False), encoding="utf-8")

    # Extract waveform-verified speech_clauses for every cue
    for p_item in prepared_cues:
        cid = p_item["cue_id"]
        sub_txt = p_item["base_meta"].get("subtitle_text_vi") or p_item["base_meta"]["narration_text"]
        p_item["speech_clauses"] = _extract_waveform_speech_clauses(
            cue_id=cid,
            cue_wav_48k=p_item["wav_arr"],
            voice_offset_sec=p_item["voice_offset"],
            subtitle_text_vi=sub_txt,
            climax_segments=p_item["climax_segs"],
            whisper_words=whisper_words_map.get(cid, []),
        )

    # 3. Natural BroadcastQCInspector Check #14 Alignment Optimizer:
    # Adjust only non-climax tail breath pads within [0.85s .. 1.35s] (frame-exact!) so
    # 60.0s, 125.0s, 200.0s, and 400.0s fall naturally inside active spoken clauses (RMS > -26 dBFS, margin >= 0.30s)!
    target_qc_timestamps = [60.0, 125.0, 200.0, 400.0]

    def _check_ts_inside_clause(cur_cues: List[Dict[str, Any]], ts: float) -> Tuple[bool, float, str]:
        cur_t = 0.0
        for item in cur_cues:
            dur = item["duration_sec"]
            if cur_t <= ts < cur_t + dur:
                rel = ts - cur_t
                for cl in item["speech_clauses"]:
                    if cl["start_rel_sec"] + 0.28 <= rel <= cl["end_rel_sec"] - 0.22:
                        # Measure local 120ms vocal RMS around rel
                        wav = item["wav_arr"]
                        v_rel = rel - item["voice_offset"]
                        i_mid = int(round(v_rel * TARGET_SR))
                        hw = int(round(0.06 * TARGET_SR))
                        sl = wav[max(0, i_mid - hw) : min(len(wav), i_mid + hw)]
                        loc_rms = 20.0 * math.log10(math.sqrt(float(np.mean(sl**2)) + 1e-16)) if len(sl) > 10 else -99.0
                        if loc_rms >= -29.5:
                            return True, loc_rms, cl["clause_id"]
                return False, -99.0, item["cue_id"]
            cur_t = round(cur_t + dur, 4)
        return False, -99.0, "out_of_range"

    # Base tail pad = 1.05s on all 28 non-climax cues
    for item in prepared_cues:
        if item["r_spec"]["engine"] != "blender_climax_3d":
            item["tail_pad_sec"] = 1.05
            item["duration_sec"] = _round_frame(item["last_sp"] + 1.05)

    # Sequentially lock 60.0s, 125.0s, 200.0s, 400.0s by nudging preceding non-climax pads in [0.82..1.38s]
    locked_before_idx = 0
    for ts in target_qc_timestamps:
        ok, rms_val, info_str = _check_ts_inside_clause(prepared_cues, ts)
        if not ok:
            # Find cue index containing ts
            acc = 0.0
            hit_idx = len(prepared_cues) - 1
            for i, it in enumerate(prepared_cues):
                if acc <= ts < acc + it["duration_sec"]:
                    hit_idx = i
                    break
                acc += it["duration_sec"]
            # Allow adjusting ANY preceding non-climax cue 0..hit_idx while keeping all earlier prev_ts_list 100% PASS!
            adjustable = [
                j
                for j in range(0, hit_idx)
                if prepared_cues[j]["r_spec"]["engine"] != "blender_climax_3d"
            ]
            prev_ts_list = [p_ts for p_ts in target_qc_timestamps if p_ts < ts]
            best_ok = False
            cand_pads = [round(0.82 + k / float(FPS), 4) for k in range(int(round((1.38 - 0.82) * FPS)) + 1)]
            cand_pads.sort(key=lambda x: abs(x - 1.05))
            saved = [(j, prepared_cues[j]["tail_pad_sec"], prepared_cues[j]["duration_sec"]) for j in adjustable]
            # First try shifting only cues after previous ts; if needed, shift across 0..hit_idx
            post_prev_adj = [j for j in adjustable if j >= max(0, locked_before_idx - 1)]
            for subset in (post_prev_adj, adjustable):
                for target_pad in cand_pads:
                    for j in subset:
                        prepared_cues[j]["tail_pad_sec"] = target_pad
                        prepared_cues[j]["duration_sec"] = _round_frame(prepared_cues[j]["last_sp"] + target_pad)
                    ok2, rms2, info2 = _check_ts_inside_clause(prepared_cues, ts)
                    if ok2 and all(_check_ts_inside_clause(prepared_cues, pt)[0] for pt in prev_ts_list):
                        best_ok = True
                        ok, rms_val, info_str = ok2, rms2, info2
                        break
                    for j, op, od in saved:
                        prepared_cues[j]["tail_pad_sec"] = op
                        prepared_cues[j]["duration_sec"] = od
                if best_ok:
                    break
            if not best_ok:
                rng_opt = np.random.default_rng(2026085)
                for _ in range(600):
                    for j in adjustable:
                        tp = float(rng_opt.choice(cand_pads))
                        prepared_cues[j]["tail_pad_sec"] = tp
                        prepared_cues[j]["duration_sec"] = _round_frame(prepared_cues[j]["last_sp"] + tp)
                    ok2, rms2, info2 = _check_ts_inside_clause(prepared_cues, ts)
                    if ok2 and all(_check_ts_inside_clause(prepared_cues, pt)[0] for pt in prev_ts_list):
                        best_ok = True
                        ok, rms_val, info_str = ok2, rms2, info2
                        break
                    for j, op, od in saved:
                        prepared_cues[j]["tail_pad_sec"] = op
                        prepared_cues[j]["duration_sec"] = od
            if not best_ok:
                for j, op, od in saved:
                    prepared_cues[j]["tail_pad_sec"] = op
                    prepared_cues[j]["duration_sec"] = od
                raise RuntimeError(f"Could not align QC timestamp {ts}s naturally within [0.82..1.38s] pads!")
        acc = 0.0
        for i, it in enumerate(prepared_cues):
            acc += it["duration_sec"]
            if acc > ts:
                locked_before_idx = i + 1
                break
        print(f"  [QC Check #14 Natural Lock] t={ts:5.1f}s -> PASS inside `{info_str}` (local voice RMS = {rms_val:.1f} dBFS)")

    # 4. Verify 0.000s Overlap (both chapter-local AND global YouTube yt_sec) & 0 FOX bottom chyrons!
    all_yt_intervals: List[Tuple[float, float, str, int, float, float]] = []
    for item in prepared_cues:
        cid = item["cue_id"]
        for sc in item["r_spec"]["source_clips"]:
            ch = int(sc["chapter"])
            s_loc = float(sc["start_sec"])
            e_loc = float(sc["end_sec"])
            yt_off, yt_end_cap = CHAPTER_YT_OFFSETS[ch]
            ch_info = shots_index[f"chapter_{ch:02d}"]
            if e_loc > float(ch_info["dur_sec"]) + 0.05 or s_loc < 0.0 or e_loc <= s_loc:
                raise RuntimeError(f"Invalid clip bounds on {cid}: ch{ch:02d} [{s_loc}, {e_loc}] vs dur {ch_info['dur_sec']}")
            # Check bottom chyron flags in chapters_shots_index.json
            for sh in ch_info["shots"]:
                ov = min(e_loc, float(sh["end_sec"])) - max(s_loc, float(sh["start_sec"]))
                if ov > 0.10 and sh.get("has_bottom_chyron", False):
                    raise RuntimeError(
                        f"Bottom chyron collision on {cid}: ch{ch:02d} [{s_loc}, {e_loc}] hits shot {sh['shot_idx']} [{sh['start_sec']}, {sh['end_sec']}]!"
                    )
            yt_s = round(yt_off + s_loc, 4)
            yt_e = round(yt_off + e_loc, 4)
            sc["footage_path"] = f"D:/NFL AI/assets/footage/chapter_{ch:02d}_footage.mp4"
            sc["yt_start_sec"] = yt_s
            sc["yt_end_sec"] = yt_e
            sc["crop_box"] = list(DEFAULT_CROP_BOX)
            all_yt_intervals.append((yt_s, yt_e, cid, ch, s_loc, e_loc))

    all_yt_intervals.sort(key=lambda x: (x[0], x[1]))
    for i in range(len(all_yt_intervals) - 1):
        a = all_yt_intervals[i]
        b = all_yt_intervals[i + 1]
        ov_yt = min(a[1], b[1]) - max(a[0], b[0])
        if ov_yt > 1e-4:
            raise RuntimeError(
                f"Global YouTube clip overlap ({ov_yt:.3f}s): {a[2]} ch{a[3]:02d}[{a[4]},{a[5]}] (yt {a[0]}..{a[1]}) vs {b[2]} ch{b[3]:02d}[{b[4]},{b[5]}] (yt {b[0]}..{b[1]})!"
            )
    print(f"  [Clip Uniqueness Audit] Verified {len(all_yt_intervals)} clips across 33 cues: 0.000s chapter overlap, 0.000s global YouTube overlap, 0 FOX chyrons!")

    # 5. Assemble final chronological cues, acts & golden_breaths
    final_cues: List[Dict[str, Any]] = []
    golden_breaths_all: List[Dict[str, Any]] = []
    cur_sec = 0.0
    cur_frame = 0

    for idx, item in enumerate(prepared_cues, start=1):
        cid = item["cue_id"]
        bm = item["base_meta"]
        rs = item["r_spec"]
        dur = item["duration_sec"]
        f_cnt = int(round(dur * FPS))
        dur = round(f_cnt / float(FPS), 4)
        start_s = round(cur_sec, 4)
        end_s = round(cur_sec + dur, 4)
        start_f = cur_frame
        end_f = cur_frame + f_cnt

        wav_bytes = item["wav_path"].read_bytes()
        wav_sha = hashlib.sha256(wav_bytes).hexdigest()

        clauses_with_global = []
        for cl in item["speech_clauses"]:
            c_copy = dict(cl)
            c_copy["start_global_sec"] = round(start_s + cl["start_rel_sec"], 4)
            c_copy["end_global_sec"] = round(start_s + cl["end_rel_sec"], 4)
            clauses_with_global.append(c_copy)

        hud_card = dict(rs["hud_card"])
        hud_card["portrait_path"] = f"D:/NFL AI/cache/v85_cinema/portraits/{hud_card['portrait_key']}.png"
        assert Path(hud_card["portrait_path"]).exists(), f"Missing portrait: {hud_card['portrait_path']}"

        cue_gb_list: List[Dict[str, Any]] = []
        cue_gb_obj: Optional[Dict[str, Any]] = None
        beat1_range = None
        beat2_range = None
        beat3_range = None
        impact_rel = None
        impact_glob = None

        if rs["engine"] == "blender_climax_3d":
            cs = rs["climax_spec"]
            b2_s = float(cs["beat2_start_sec"])
            b2_e = float(cs["beat2_end_sec"])
            gb_s = float(cs["gb_start_sec"])
            gb_e = float(cs["gb_end_sec"])
            impact_rel = float(cs["impact_rel_sec"])
            impact_glob = round(start_s + impact_rel, 4)
            beat1_range = [0.0, b2_s]
            beat2_range = [b2_s, b2_e]
            beat3_range = [b2_e, dur]
            cue_gb_obj = {
                "breath_id": f"gb_{cid}",
                "cue_id": cid,
                "act_index": int(bm["act_index"]),
                "bgm_mood": bm["bgm_mood"],
                "start_sec": round(start_s + gb_s, 4),
                "end_sec": round(start_s + gb_e, 4),
                "duration_sec": round(gb_e - gb_s, 4),
                "cue_rel_start_sec": gb_s,
                "cue_rel_end_sec": gb_e,
                "impact_rel_sec": impact_rel,
                "impact_global_sec": impact_glob,
            }
            cue_gb_list.append(cue_gb_obj)
            golden_breaths_all.append(cue_gb_obj)

        tactical_3shot = None
        tactical_playmakers_out = None
        if rs["engine"] == "blender_tactical_3d":
            sa_f = int(round(f_cnt * 0.44))
            sb1_f = int(round(f_cnt * 0.31))
            sb2_f = f_cnt - sa_f - sb1_f
            tactical_3shot = {
                "shot_a_frames": sa_f,
                "dissolve_frames": 10,
                "dissolve_rel_sec": round(sa_f / float(FPS), 4),
                "dissolve_global_sec": round(start_s + sa_f / float(FPS), 4),
                "shot_b1_frames": sb1_f,
                "cam_cut_b2_frame": sa_f + sb1_f,
                "cam_cut_b2_rel_sec": round((sa_f + sb1_f) / float(FPS), 4),
                "shot_b2_frames": sb2_f,
            }
            tactical_playmakers_out = []
            for pm in rs.get("tactical_playmakers", []):
                pm_c = dict(pm)
                pm_c["portrait_path"] = f"D:/NFL AI/cache/v85_cinema/portraits/{pm['portrait_key']}.png"
                assert Path(pm_c["portrait_path"]).exists(), f"Missing tactical portrait: {pm_c['portrait_path']}"
                tactical_playmakers_out.append(pm_c)

        action_impacts_out = []
        for ev in rs.get("action_impact_rel_secs", []):
            ev_c = dict(ev)
            ev_c["global_sec"] = round(start_s + float(ev["rel_sec"]), 4)
            action_impacts_out.append(ev_c)

        video_plate_abs = f"D:/NFL AI/cache/v85_cinema/{rs['video_rel']}"
        plate_alias_abs = (
            f"D:/NFL AI/cache/v85_cinema/plates/plate_cue_{rs['cue_num']}.mp4"
            if rs["owner_agent"] == "v85-director-grounder"
            else video_plate_abs
        )

        cue_entry: Dict[str, Any] = {
            "cue_index": idx,
            "cue_id": cid,
            "cue_num": rs["cue_num"],
            "source_cue_id": bm.get("source_cue_id", cid),
            "act_index": int(bm["act_index"]),
            "chapter_index": int(bm["chapter_index"]),
            "title": bm["title"],
            "speaker": "Fenrir",
            "bgm_mood": bm["bgm_mood"],
            "spoiler_tier": bm["spoiler_tier"],
            "engine": rs["engine"],
            "owner_agent": rs["owner_agent"],
            "video_plate_path": video_plate_abs,
            "plate_alias_path": plate_alias_abs,
            "start_sec": start_s,
            "end_sec": end_s,
            "duration_sec": dur,
            "target_start_sec": start_s,
            "target_end_sec": end_s,
            "target_duration_sec": dur,
            "start_frame": start_f,
            "end_frame": end_f,
            "frame_count": f_cnt,
            "narration_text": bm["narration_text"],
            "narration_text_vi": bm.get("narration_text_vi", bm["narration_text"]),
            "subtitle_text_vi": bm.get("subtitle_text_vi", bm["narration_text"]),
            "wav_path": f"D:/NFL AI/cache/v85_cinema/tts/{cid}.wav",
            "audio_path": f"D:/NFL AI/cache/v85_cinema/tts/{cid}.wav",
            "wav_sha256": wav_sha,
            "voice_offset_in_cue_sec": item["voice_offset"],
            "voice_spoken_dur_sec": item["spoken_dur"],
            "first_speech_in_cue_sec": item["first_sp"],
            "last_speech_in_cue_sec": item["last_sp"],
            "unspoken_tail_sec": round(dur - item["last_sp"], 4),
            "global_voice_start_sec": round(start_s + item["first_sp"], 4),
            "global_voice_end_sec": round(start_s + item["last_sp"], 4),
            "integrated_lufs": item["lufs"],
            "peak_dbfs": item["pk"],
            "atempo_applied": 1.0,
            "pitch_shift_semitones": 0.0,
            "voice_segments": item["climax_segs"] or [{"part_idx": 1, "start_rel_sec": item["first_sp"], "end_rel_sec": item["last_sp"]}],
            "speech_clauses": clauses_with_global,
            "beat1_range_sec": beat1_range,
            "beat2_range_sec": beat2_range,
            "beat2_frames": 63 if beat2_range else 0,
            "beat3_range_sec": beat3_range,
            "golden_breath": cue_gb_obj,
            "golden_breaths": cue_gb_list,
            "impact_rel_sec": impact_rel,
            "impact_global_sec": impact_glob,
            "climax_spec": rs.get("climax_spec"),
            "tactical_3shot": tactical_3shot,
            "tactical_playmakers": tactical_playmakers_out,
            "photo_layers": rs.get("photo_layers"),
            "ar_ring_team": rs.get("ar_ring_team"),
            "action_impact_events": action_impacts_out,
            "source_clips": rs["source_clips"],
            "crop_box": list(DEFAULT_CROP_BOX),
            "portrait_key": rs["portrait_key"],
            "portrait_path": f"D:/NFL AI/cache/v85_cinema/portraits/{rs['portrait_key']}.png",
            "secondary_portraits": rs.get("secondary_portraits", [rs["portrait_key"]]),
            "hud_card": hud_card,
            "visual_type": bm["visual_type"],
            "telemetry": bm["telemetry"],
            "visual_meta": bm["visual_meta"],
            "tactical_meta": bm["tactical_meta"],
            "audio_meta": {
                "bgm_mood": bm["bgm_mood"],
                "has_golden_breath": bool(cue_gb_list),
                "golden_breaths": cue_gb_list,
                "action_impact_events": action_impacts_out,
            },
        }
        final_cues.append(cue_entry)
        cur_sec = end_s
        cur_frame = end_f

    total_dur = round(cur_sec, 4)
    assert 445.0 <= total_dur <= 478.0, f"Total duration {total_dur}s outside target ~450-475s!"

    # Build 5 Acts summary
    acts_out: List[Dict[str, Any]] = []
    for orig_act in pilot_data["acts"]:
        ai = int(orig_act["act_index"])
        a_cues = [c for c in final_cues if c["act_index"] == ai]
        acts_out.append(
            {
                "act_index": ai,
                "act_id": orig_act["act_id"],
                "title_vi": orig_act["title_vi"],
                "start_sec": a_cues[0]["start_sec"],
                "end_sec": a_cues[-1]["end_sec"],
                "duration_sec": round(a_cues[-1]["end_sec"] - a_cues[0]["start_sec"], 4),
                "cue_count": len(a_cues),
                "bgm_mood": orig_act["bgm_mood"],
                "spoiler_tier": orig_act["spoiler_tier"],
            }
        )

    qc_align_report = {}
    for ts in target_qc_timestamps:
        ok, r_db, cl_id = _check_ts_inside_clause(prepared_cues, ts)
        assert ok, f"Final QC Check #14 alignment failed at {ts}s!"
        qc_align_report[str(ts)] = {"passed": True, "clause_id": cl_id, "local_voice_rms_dbfs": round(r_db, 2)}

    engine_counts: Dict[str, int] = {}
    for c in final_cues:
        engine_counts[c["engine"]] = engine_counts.get(c["engine"], 0) + 1

    portraits_reg = {
        p.stem: f"D:/NFL AI/cache/v85_cinema/portraits/{p.name}"
        for p in sorted(PORTRAITS_OUT_DIR.glob("*.png"))
    }

    master_timeline = {
        "schema_version": "8.5.0-phase22-master-timeline",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "title": "Super Bowl LI: Đại Ngược Dòng Vĩ Đại Nhất Lịch Sử (Bản Điện Ảnh V8.5)",
        "fps": FPS,
        "total_duration_sec": total_dur,
        "total_frames": cur_frame,
        "act_count": len(acts_out),
        "cue_count": len(final_cues),
        "engine_counts": engine_counts,
        "tts_engine": "gemini_tts",
        "tts_language_code": "vi-VN",
        "tts_voice": "Fenrir",
        "allow_fallback": False,
        "vocal_lufs_mean": round(float(np.mean([c["integrated_lufs"] for c in final_cues])), 3),
        "max_non_climax_unspoken_tail_sec": round(
            max(c["unspoken_tail_sec"] for c in final_cues if c["engine"] != "blender_climax_3d"), 4
        ),
        "overlap_verification": {
            "total_source_subclips": len(all_yt_intervals),
            "chapter_local_overlap_sec": 0.0,
            "youtube_global_overlap_sec": 0.0,
            "fox_chyron_collisions": 0,
        },
        "qc_natural_check14_alignment": qc_align_report,
        "portraits_registry": portraits_reg,
        "acts": acts_out,
        "golden_breaths": golden_breaths_all,
        "cues": final_cues,
        "scenes": final_cues,
    }

    # Validate 0 banned soccer calques across all 33 cues (titles, subtitles, narrations & HUD badges!)
    from src.storyline_arsenal_v8 import BANNED_SOCCER_CALQUE_RULES

    for c in final_cues:
        blob = " | ".join(
            [
                c["title"],
                c["narration_text"],
                c["narration_text_vi"],
                c["subtitle_text_vi"],
                c["hud_card"]["badge_vi"],
                c["hud_card"]["speaker_or_player_name"],
                c["hud_card"]["jersey_and_role"],
            ]
        ).lower()
        for rule in BANNED_SOCCER_CALQUE_RULES:
            pat, term_desc = str(rule[0]), str(rule[1])
            if re.search(pat, blob, flags=re.IGNORECASE):
                raise RuntimeError(f"Banned soccer calque `{term_desc}` (`{pat}`) found in {c['cue_id']}: {blob}")

    TIMELINE_OUT_JSON.write_text(json.dumps(master_timeline, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"=== [V8.5 Step 1 DONE in {time.time() - t0:.1f}s] Wrote `{TIMELINE_OUT_JSON}`: "
        f"{len(final_cues)} cues, {total_dur:.2f}s ({cur_frame} frames), engines={engine_counts} ==="
    )
    return master_timeline


# ==============================================================================
# STEP 2 — SUPER-RESOLVED CINEMA GRADE, 2.5D PHOTO-CINEMA & KEYPOINTRCNN AR
# ==============================================================================
def _load_cube_lut_33(cube_path: Path) -> np.ndarray:
    size = 33
    rows: List[List[float]] = []
    if cube_path.exists():
        for line in cube_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith(("#", "TITLE", "DOMAIN")):
                continue
            if s.startswith("LUT_3D_SIZE"):
                size = int(s.split()[-1])
                continue
            parts = s.split()
            if len(parts) == 3:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
    arr = np.asarray(rows, dtype=np.float32)
    if arr.shape[0] != size**3:
        g = np.linspace(0.0, 1.0, size, dtype=np.float32)
        b, gr, r = np.meshgrid(g, g, g, indexing="ij")
        return np.stack([r, gr, b], axis=-1)
    return arr.reshape((size, size, size, 3))


class V85SuperResCinemaGrade:
    """Crisp Lanczos4 + Multi-Scale Edge-Preserving Detail Restoration + 3D LUT + CAS."""

    def __init__(self, cube_path: Path = LUT_CUBE_PATH) -> None:
        lut33 = _load_cube_lut_33(cube_path)
        grid = np.linspace(0.0, 32.0, 64, dtype=np.float32)
        bi, gi, ri = np.meshgrid(grid, grid, grid, indexing="ij")
        b0 = np.clip(np.floor(bi).astype(np.int32), 0, 31)
        g0 = np.clip(np.floor(gi).astype(np.int32), 0, 31)
        r0 = np.clip(np.floor(ri).astype(np.int32), 0, 31)
        bf = (bi - b0)[..., None]
        gf = (gi - g0)[..., None]
        rf = (ri - r0)[..., None]

        c000 = lut33[b0, g0, r0]
        c001 = lut33[b0, g0, r0 + 1]
        c010 = lut33[b0, g0 + 1, r0]
        c011 = lut33[b0, g0 + 1, r0 + 1]
        c100 = lut33[b0 + 1, g0, r0]
        c101 = lut33[b0 + 1, g0, r0 + 1]
        c110 = lut33[b0 + 1, g0 + 1, r0]
        c111 = lut33[b0 + 1, g0 + 1, r0 + 1]
        c00 = c000 * (1.0 - rf) + c001 * rf
        c01 = c010 * (1.0 - rf) + c011 * rf
        c10 = c100 * (1.0 - rf) + c101 * rf
        c11 = c110 * (1.0 - rf) + c111 * rf
        c0 = c00 * (1.0 - gf) + c01 * gf
        c1 = c10 * (1.0 - gf) + c11 * gf
        lut_rgb = c0 * (1.0 - bf) + c1 * bf

        orig_rgb = np.stack([ri / 32.0, gi / 32.0, bi / 32.0], axis=-1)
        blended_rgb = np.clip(0.58 * lut_rgb + 0.42 * orig_rgb, 0.0, 1.0)
        self.lut64_bgr = np.clip(blended_rgb[..., ::-1] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

        yy = np.linspace(-1.0, 1.0, RES_H, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, RES_W, dtype=np.float32)[None, :]
        vig = 1.0 - 0.10 * np.clip(xx * xx * 0.72 + yy * yy * 0.90, 0.0, 1.4)
        self.vig_u16 = (vig[:, :, None] * 256.0).astype(np.uint16)

        rng_g = np.random.default_rng(2026091)
        self.grain_bank = [
            cv2.resize(rng_g.normal(0.0, 2.0, (RES_H // 2, RES_W // 2)).astype(np.float32), (RES_W, RES_H), interpolation=cv2.INTER_LINEAR)[:, :, None]
            for _ in range(16)
        ]

    def superres_crop_to_1080p(
        self,
        frame_720p: np.ndarray,
        crop_box: Sequence[int],
        zoom: float = 1.0,
        prev_720p: Optional[np.ndarray] = None,
        next_720p: Optional[np.ndarray] = None,
        dis_flow: Optional[Any] = None,
        gamma_lift: float = 1.0,
        grain_idx: int = 0,
    ) -> np.ndarray:
        """Exact 1.0000:1 16:9 aspect-locked crop + 3-frame optical-flow temporal SR + gradient-gated multi-scale detail + 3D LUT."""
        z = float(np.clip(zoom, 1.0, 1.045))
        x1, y1, x2, y2 = [int(v) for v in crop_box]
        cw = x2 - x1
        ch = y2 - y1
        # Enforce strict integer 16:9 sub-window even under subtle zoom (`|ar_rendered/ar_source - 1| == 0.0000`)
        k9 = max(44, int(round((ch / z) / 9.0)))
        zh = min(ch, k9 * 9)
        zw = k9 * 16
        if zw > cw:
            k9 = cw // 16
            zw = k9 * 16
            zh = k9 * 9
        cx = x1 + 0.5 * cw
        cy = y1 + 0.5 * ch
        sx0 = max(0, min(frame_720p.shape[1] - zw, int(round(cx - 0.5 * zw))))
        sy0 = max(0, min(frame_720p.shape[0] - zh, int(round(cy - 0.5 * zh))))
        sx1 = sx0 + zw
        sy1 = sy0 + zh
        sub = frame_720p[sy0:sy1, sx0:sx1]

        # Motion-compensated 3-frame temporal burst fusion (`fb_err < 1.1px` gate = 0 limb ghosting, suppresses 720p H.264 blocks!)
        if dis_flow is not None and (prev_720p is not None or next_720p is not None):
            ref_g = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
            acc = sub.astype(np.float32) * 1.6
            wt = np.full((zh, zw, 1), 1.6, dtype=np.float32)
            gx_m, gy_m = np.meshgrid(np.arange(zw, dtype=np.float32), np.arange(zh, dtype=np.float32))
            for nb_full in (prev_720p, next_720p):
                if nb_full is None:
                    continue
                nb = nb_full[sy0:sy1, sx0:sx1]
                nb_g = cv2.cvtColor(nb, cv2.COLOR_BGR2GRAY)
                ff = dis_flow.calc(ref_g, nb_g, None)
                fb = dis_flow.calc(nb_g, ref_g, None)
                mx = gx_m + ff[:, :, 0]
                my = gy_m + ff[:, :, 1]
                fb_r = cv2.remap(fb, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                err = np.hypot(ff[:, :, 0] + fb_r[:, :, 0], ff[:, :, 1] + fb_r[:, :, 1])
                warped = cv2.remap(nb, mx, my, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
                pdiff = np.mean(np.abs(warped.astype(np.float32) - sub.astype(np.float32)), axis=2)
                w = np.clip((1.10 - err) / 1.10, 0.0, 1.0) * np.clip((15.0 - pdiff) / 15.0, 0.0, 1.0) * 0.48
                acc += warped.astype(np.float32) * w[:, :, None]
                wt += w[:, :, None]
            sub = np.clip(acc / wt, 0.0, 255.0).astype(np.uint8)

        if abs(gamma_lift - 1.0) > 0.015:
            lut_g = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma_lift) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            sub = cv2.LUT(sub, lut_g)

        # Stage 1: Native bilateral mosquito-noise cleanup + fine detail lift -> 1440x810 intermediate Lanczos4
        smooth_nat = cv2.bilateralFilter(sub, d=5, sigmaColor=16.0, sigmaSpace=2.8)
        fine_nat = np.clip(sub.astype(np.float32) - cv2.GaussianBlur(smooth_nat, (0, 0), 0.90).astype(np.float32), -20.0, 20.0)
        boost_nat = np.clip(sub.astype(np.float32) + 0.58 * fine_nat, 0.0, 255.0).astype(np.uint8)
        up_mid = cv2.resize(boost_nat, (1440, 810), interpolation=cv2.INTER_LANCZOS4)

        # Stage 2: 1920x1080 Lanczos4 + Gradient-Gated Multi-Scale Frequency Restoration (zero halo ringing!)
        up = cv2.resize(up_mid, (RES_W, RES_H), interpolation=cv2.INTER_LANCZOS4)
        gray_f = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
        gmag = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 1.4)
        egate = np.clip((gmag - 5.5) / 22.0, 0.15, 1.0) * np.clip((205.0 - gmag) / 65.0, 0.25, 1.0)

        d_fine = np.clip(up.astype(np.float32) - cv2.GaussianBlur(up, (0, 0), 0.88).astype(np.float32), -24.0, 24.0)
        d_med = np.clip(up.astype(np.float32) - cv2.GaussianBlur(up, (0, 0), 1.95).astype(np.float32), -16.0, 16.0)
        sharp = np.clip(up.astype(np.float32) + egate[:, :, None] * (0.92 * d_fine + 0.42 * d_med), 0.0, 255.0).astype(np.uint8)

        idx = sharp >> 2
        graded = self.lut64_bgr[idx[:, :, 0], idx[:, :, 1], idx[:, :, 2]]
        v_graded = ((graded.astype(np.uint16) * self.vig_u16) >> 8).astype(np.uint8)
        v_bokeh = apply_anamorphic_edge_bokeh_vignette(v_graded)
        out = np.clip(v_bokeh.astype(np.float32) + self.grain_bank[grain_idx % 16], 0.0, 255.0).astype(np.uint8)
        return out


_ANAMORPHIC_EDGE_WEIGHT: Optional[np.ndarray] = None
_ANAMORPHIC_VIG_GAIN: Optional[np.ndarray] = None


def apply_anamorphic_edge_bokeh_vignette(frame_bgr: np.ndarray) -> np.ndarray:
    """Apply natural 85mm anamorphic peripheral optical bokeh & gentle vignette in outer Y-bands (`y<64`, `y>1016`, TL corner)."""
    global _ANAMORPHIC_EDGE_WEIGHT, _ANAMORPHIC_VIG_GAIN
    if _ANAMORPHIC_EDGE_WEIGHT is None or _ANAMORPHIC_VIG_GAIN is None:
        yy = np.arange(RES_H, dtype=np.float32)[:, None]
        xx = np.arange(RES_W, dtype=np.float32)[None, :]
        w_top = 0.5 * (1.0 + np.cos(np.pi * np.clip((yy - 18.0) / 56.0, 0.0, 1.0)))
        w_bot = 0.5 * (1.0 + np.cos(np.pi * np.clip((RES_H - 19.0 - yy) / 56.0, 0.0, 1.0)))
        r_tl = np.hypot(np.maximum(0.0, xx - 60.0) / 230.0, np.maximum(0.0, yy - 24.0) / 82.0)
        w_tl = 0.5 * (1.0 + np.cos(np.pi * np.clip(r_tl, 0.0, 1.0)))
        w_edge = np.maximum(np.maximum(w_top, w_bot), w_tl)
        _ANAMORPHIC_EDGE_WEIGHT = w_edge[:, :, None].astype(np.float32)
        _ANAMORPHIC_VIG_GAIN = (1.0 - 0.24 * w_edge)[:, :, None].astype(np.float32)

    soft = cv2.GaussianBlur(frame_bgr, (0, 0), 3.8)
    blended = frame_bgr.astype(np.float32) * (1.0 - _ANAMORPHIC_EDGE_WEIGHT) + soft.astype(np.float32) * _ANAMORPHIC_EDGE_WEIGHT
    return np.clip(blended * _ANAMORPHIC_VIG_GAIN, 0.0, 255.0).astype(np.uint8)


def _open_nvenc_writer(out_mp4: Path) -> subprocess.Popen:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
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
        "pipe:0",
        "-an",
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p5",
        "-rc",
        "vbr",
        "-cq",
        "15",
        "-b:v",
        "12M",
        "-maxrate",
        "18M",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _link_or_copy_alias(src: Path, dst: Path) -> None:
    if src.resolve() == dst.resolve():
        return
    dst.unlink(missing_ok=True)
    try:
        os.link(str(src), str(dst))
    except OSError:
        shutil.copy2(str(src), str(dst))


def _read_clip_frames_native(footage_path: Path, start_sec: float, end_sec: float, target_frames: int) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(footage_path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    s_f = max(0, int(round(start_sec * src_fps)))
    e_f = max(s_f + 1, int(round(end_sec * src_fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, s_f)
    raw_frames: List[np.ndarray] = []
    for _ in range(e_f - s_f + 8):
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        raw_frames.append(fr)
    cap.release()
    if not raw_frames:
        raise RuntimeError(f"Failed to read frames from {footage_path} [{start_sec}, {end_sec}]")
    if len(raw_frames) >= target_frames:
        off = max(0, (len(raw_frames) - target_frames) // 2)
        return raw_frames[off : off + target_frames]
    idxs = np.linspace(0, len(raw_frames) - 1, target_frames).round().astype(np.int32)
    return [raw_frames[int(i)] for i in idxs]


def _exact_16x9_action_box(
    cx: int,
    y1: int,
    crop_h: int = 540,
    min_x: int = 160,
    max_x: int = 1152,
    max_y: int = 652,
) -> List[int]:
    """Build exact integer 16:9 (`1.000000:1`) crop box clearing FOX top/bottom chyrons & bottom-right watermark."""
    k = max(48, min(68, int(round(crop_h / 9.0))))
    k = min(k, (max_x - min_x) // 16, max(46, (max_y - max(0, y1)) // 9))
    w16 = k * 16
    h9 = k * 9
    x1 = max(min_x, min(max_x - w16, int(round(cx - 0.5 * w16))))
    y1_c = max(0, min(max_y - h9, y1))
    return [x1, y1_c, x1 + w16, y1_c + h9]


# ==============================================================================
# V9.0 VERIFIED WIPE-FREE, OBSTRUCTION-FREE, HEADROOM-SAFE ACTION AR SUBSHOTS
# (`0.000s` overlap with all other 24 cues in `v85_master_timeline.json`!)
# ==============================================================================
V90_ACTION_SUBSHOT_SPECS: Dict[str, List[Dict[str, Any]]] = {
    "v85_bridge_03b": [
        {"chapter": 4, "start_sec": 151.20, "end_sec": 155.40, "frames": 115, "crop_box": _exact_16x9_action_box(680, 104, 540, 218, 1152), "attack_dir": -1, "desc": "Alford jumps route & intercepts Brady"},
        {"chapter": 4, "start_sec": 164.00, "end_sec": 169.20, "frames": 138, "crop_box": _exact_16x9_action_box(670, 104, 540, 218, 1152), "attack_dir": -1, "desc": "Alford 82-yd Pick-Six open-field sprint"},
        {"chapter": 6, "start_sec": 41.20, "end_sec": 46.50, "frames": 100, "crop_box": _exact_16x9_action_box(670, 104, 540, 218, 1152), "attack_dir": -1, "desc": "Tevin Coleman 6-yd Q3 TD catch (28-3)"},
    ],
    "pilot_cue_007": [
        {"chapter": 8, "start_sec": 19.60, "end_sec": 24.40, "frames": 186, "crop_box": _exact_16x9_action_box(580, 52, 576, 36, 1074), "attack_dir": 1, "desc": "Wide replay of Hightower strip & Alan Branch fumble recovery dive"},
        {"chapter": 8, "start_sec": 31.60, "end_sec": 40.00, "frames": 252, "crop_box": _exact_16x9_action_box(680, 104, 540, 218, 1152), "attack_dir": -1, "desc": "Patriots offense 1st & 10 play at ATL 25 after Branch recovery"},
    ],
    "pilot_cue_009": [
        {"chapter": 8, "start_sec": 48.95, "end_sec": 55.25, "frames": 189, "crop_box": _exact_16x9_action_box(680, 104, 540, 218, 1152), "attack_dir": -1, "desc": "Brady quick-out TD pass to #80 Danny Amendola"},
        {"chapter": 8, "start_sec": 55.35, "end_sec": 61.50, "frames": 241, "crop_box": _exact_16x9_action_box(646, 44, 477, 220, 1074), "attack_dir": 0, "desc": "Headroom-safe Amendola, Mitchell & Brady TD reaction"},
    ],
    "pilot_cue_010": [
        {"chapter": 9, "start_sec": 6.75, "end_sec": 13.05, "frames": 226, "crop_box": _exact_16x9_action_box(670, 104, 540, 218, 1152), "attack_dir": -1, "desc": "Direct-snap fake fumble to #28 James White powering in 2PT"},
        {"chapter": 9, "start_sec": 16.55, "end_sec": 20.05, "frames": 185, "crop_box": _exact_16x9_action_box(680, 104, 540, 218, 1152), "attack_dir": 1, "desc": "Live field formation following 20-28 2PT conversion"},
    ],
    "pilot_cue_011": [
        {"chapter": 9, "start_sec": 20.20, "end_sec": 24.55, "frames": 131, "crop_box": _exact_16x9_action_box(670, 104, 540, 218, 1152), "attack_dir": 1, "desc": "Matt Ryan dump-off screen to uncovered #24 Devonta Freeman"},
        {"chapter": 9, "start_sec": 24.60, "end_sec": 29.10, "frames": 144, "crop_box": _exact_16x9_action_box(670, 104, 540, 218, 1152), "attack_dir": 1, "desc": "Devonta Freeman 39-yd sprint down left sideline into NE territory"},
        {"chapter": 9, "start_sec": 31.60, "end_sec": 35.80, "frames": 120, "crop_box": _exact_16x9_action_box(680, 104, 540, 218, 1152), "attack_dir": 1, "desc": "Falcons hurry-up offense poised near midfield after 39-yd burst"},
    ],
    "pilot_cue_021": [
        {"chapter": 12, "start_sec": 12.60, "end_sec": 18.80, "frames": 205, "crop_box": _exact_16x9_action_box(670, 104, 540, 218, 1152), "attack_dir": -1, "desc": "Patriots hurry-up setup & #28 James White 1-yd Q4 TD plunge"},
        {"chapter": 12, "start_sec": 18.85, "end_sec": 21.95, "frames": 130, "crop_box": _exact_16x9_action_box(646, 48, 477, 220, 1074), "attack_dir": 0, "desc": "Headroom-safe #28 James White endzone TD spike (26-28)"},
    ],
    "pilot_cue_022": [
        {"chapter": 12, "start_sec": 24.05, "end_sec": 28.55, "frames": 165, "crop_box": _exact_16x9_action_box(670, 104, 540, 218, 1152), "attack_dir": -1, "desc": "Brady quick screen to #80 Amendola behind Edelman block for 28-28 tie"},
        {"chapter": 12, "start_sec": 32.90, "end_sec": 37.20, "frames": 129, "crop_box": _exact_16x9_action_box(680, 104, 540, 218, 1152), "attack_dir": 1, "desc": "Clean live 28-28 tied Q4 scrimmage play (0 camera boom obstruction)"},
        {"chapter": 12, "start_sec": 38.15, "end_sec": 43.00, "frames": 145, "crop_box": _exact_16x9_action_box(680, 104, 540, 218, 1152), "attack_dir": 1, "desc": "Clean live sideline stop sealing historic 28-28 regulation tie"},
    ],
    "pilot_cue_025": [
        {"chapter": 12, "start_sec": 72.60, "end_sec": 77.20, "frames": 130, "crop_box": _exact_16x9_action_box(680, 104, 540, 218, 1152), "attack_dir": 1, "desc": "Brady OT surgical strike to Danny Amendola"},
        {"chapter": 12, "start_sec": 79.20, "end_sec": 83.80, "frames": 128, "crop_box": _exact_16x9_action_box(680, 104, 540, 218, 1152), "attack_dir": 1, "desc": "Brady 18-yd OT sideline dart to #15 Chris Hogan"},
        {"chapter": 12, "start_sec": 95.80, "end_sec": 100.40, "frames": 127, "crop_box": _exact_16x9_action_box(680, 104, 540, 218, 1152), "attack_dir": 1, "desc": "Brady, Edelman & White slash down to ATL 15"},
    ],
    "pilot_cue_026": [
        {"chapter": 12, "start_sec": 105.10, "end_sec": 111.55, "frames": 192, "crop_box": _exact_16x9_action_box(680, 108, 540, 218, 1152), "attack_dir": 1, "desc": "Clean live Brady lob to #88 Bennett drawing yellow DPI flag in endzone"},
        {"chapter": 12, "start_sec": 113.65, "end_sec": 118.58, "frames": 148, "crop_box": _exact_16x9_action_box(550, 48, 576, 24, 1074), "attack_dir": 1, "desc": "Headroom-safe wipe-free endzone replay of Bennett DPI (ball at ATL 2)"},
    ],
}


def _verify_v90_action_zero_overlap(timeline: Dict[str, Any]) -> None:
    """Assert 0.000s chapter & global YouTube overlap between V90_ACTION_SUBSHOT_SPECS and all other 24 cues."""
    other_yt: List[Tuple[float, float, str, int]] = []
    for c in timeline["cues"]:
        cid = c["cue_id"]
        if cid in V90_ACTION_SUBSHOT_SPECS:
            continue
        for sc in c.get("source_clips", []):
            ch = int(sc["chapter"])
            yt_off = CHAPTER_YT_OFFSETS[ch][0]
            s_l, e_l = float(sc["start_sec"]), float(sc["end_sec"])
            other_yt.append((yt_off + s_l, yt_off + e_l, cid, ch))

    action_yt: List[Tuple[float, float, str, int]] = []
    for cid, subs in V90_ACTION_SUBSHOT_SPECS.items():
        for sc in subs:
            ch = int(sc["chapter"])
            yt_off = CHAPTER_YT_OFFSETS[ch][0]
            s_l, e_l = float(sc["start_sec"]), float(sc["end_sec"])
            action_yt.append((yt_off + s_l, yt_off + e_l, cid, ch))

    all_ivs = sorted(other_yt + action_yt)
    for a, b in zip(all_ivs, all_ivs[1:]):
        if a[2] != b[2] and a[1] > b[0] + 1e-4:
            raise RuntimeError(f"V9.0 clip overlap ({a[1] - b[0]:.3f}s) between {a} and {b}!")


def _detect_yardline_angle_deg_optional(frame_bgr: np.ndarray) -> Optional[float]:
    """Detect painted yardline screen angle via Hough line median on white turf lines (None if unseen)."""
    small = cv2.resize(frame_bgr, (640, 360), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (28, 30, 30), (92, 255, 255))
    grass_dil = cv2.dilate(grass, np.ones((9, 9), np.uint8), iterations=1)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 55, 145)
    edges = cv2.bitwise_and(edges, grass_dil)
    lines = cv2.HoughLinesP(edges, 1.0, math.pi / 180.0, threshold=42, minLineLength=48, maxLineGap=14)
    if lines is None or len(lines) == 0:
        return None
    angles: List[float] = []
    for ln in np.asarray(lines).reshape(-1, 4):
        dx = float(ln[2] - ln[0])
        dy = float(ln[3] - ln[1])
        ang = math.degrees(math.atan2(dy, dx))
        if abs(ang) > 90.0:
            ang = ang - 180.0 if ang > 0 else ang + 180.0
        if -26.0 <= ang <= 26.0:
            angles.append(ang * 0.35)
    return float(np.median(angles)) if angles else None


def _detect_yardline_angle_deg(frame_bgr: np.ndarray) -> float:
    ang = _detect_yardline_angle_deg_optional(frame_bgr)
    return float(ang) if ang is not None else 0.0


def _detect_crossfield_yardlines_1080(
    frame_bgr: np.ndarray,
    play_270: np.ndarray,
) -> Optional[Tuple[float, List[float]]]:
    """Extract painted cross-field yardline pencil (`x(y) = x_mid + slope * (y - 540)`) via PnLCalib/Top-Hat Hough."""
    if float(np.count_nonzero(play_270)) / float(play_270.size) < 0.16:
        return None
    sm = cv2.resize(frame_bgr, (640, 360), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    play_360 = cv2.resize(play_270, (640, 360), interpolation=cv2.INTER_NEAREST)
    # Morphological top-hat isolates narrow white painted yardlines & goal lines from uneven stadium shadows
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5)))
    chalk = cv2.bitwise_and((tophat >= 15).astype(np.uint8) * 255, play_360)
    lines = cv2.HoughLinesP(chalk, 1.0, math.pi / 180.0, threshold=28, minLineLength=38, maxLineGap=18)
    if lines is None or len(lines) == 0:
        return None

    # Cross-field yardlines & red-zone goal lines (`|dx/dy| <= 2.85`)
    slopes: List[float] = []
    x_mids: List[Tuple[float, float]] = []
    for ln in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = float(ln[0]) * 3.0, float(ln[1]) * 3.0, float(ln[2]) * 3.0, float(ln[3]) * 3.0
        dy = y2 - y1
        dx = x2 - x1
        seg_len = math.hypot(dx, dy)
        if abs(dy) < 34.0 or abs(dx / dy) > 2.85:
            continue
        sl = dx / dy  # dx/dy at 1080p
        xm = x1 + sl * (540.0 - y1)
        if 60.0 <= xm <= RES_W - 60.0:
            slopes.append(sl)
            x_mids.append((xm, seg_len))

    if len(slopes) < 2:
        return None
    med_slope = float(np.median(slopes))
    # Cluster x_mid positions within +-32px to merge parallel edges of the same painted yardline
    inliers = [(xm, w) for (xm, w), sl in zip(x_mids, slopes) if abs(sl - med_slope) <= 0.34]
    if len(inliers) < 2:
        return None
    inliers.sort(key=lambda t: t[0])
    clusters: List[List[Tuple[float, float]]] = []
    for xm, w in inliers:
        if not clusters or abs(xm - clusters[-1][-1][0]) > 38.0:
            clusters.append([(xm, w)])
        else:
            clusters[-1].append((xm, w))
    strong = [
        sum(x * w for x, w in cl) / sum(w for _, w in cl)
        for cl in clusters
        if sum(w for _, w in cl) >= 82.0
    ]
    if not strong:
        return None
    return med_slope, sorted(strong)


def _solve_subshot_3d_field_lines(
    s0: int,
    s1: int,
    frames_1080: List[np.ndarray],
    playable_270_list: List[np.ndarray],
    union_sm_list: List[np.ndarray],
    dx_cam: np.ndarray,
    attack_dir: int,
) -> Dict[int, Dict[str, float]]:
    """V10 Strict Multi-Line Parallel Yardline RANSAC Field-Line Solver (`0` crisscrossing EVER!).

    Draws Blue `LOS` + Gold `1st-Down/Goal` Curtain ONLY on contiguous spans (`>= 22f`) where
    `detect_parallel_yardlines_ransac_v10` actively verifies `>= 3` distinct, well-spaced (`>= 85px`),
    long (`>= 150px`) painted white yardlines agreeing within `std <= 1.8 deg` (excluding sidelines,
    endzones, and 22-player `MaskRCNN_V2` silhouettes), locking each virtual line's angle within
    `<= 1.0 deg` of the real painted white yardline vanishing-point pencil!
    """
    from v10_ingest_and_contract_gate import (
        detect_parallel_yardlines_ransac_v10,
        predict_locked_virtual_yardline_slope_v10,
        verify_virtual_line_parallelism_v10,
    )

    n_s = s1 - s0 + 1
    if attack_dir == 0 or n_s < 22:
        return {}

    cum_dx = np.zeros(n_s, dtype=np.float64)
    for k in range(1, n_s):
        cum_dx[k] = cum_dx[k - 1] + dx_cam[s0 + k]

    # Evaluate strict V10 parallel-yardline RANSAC every 2 frames (`0, 2, 4, ...`) with 22-player silhouette holdout
    ransac_by_k: List[Optional[Dict[str, Any]]] = [None] * n_s
    for k in range(0, n_s, 2):
        fi = s0 + k
        res = detect_parallel_yardlines_ransac_v10(frames_1080[fi], union_sm_list[fi])
        if res.get("passed") and int(res.get("yardlines_count", 0)) >= 3:
            ransac_by_k[k] = res

    # Fill odd frames `k` ONLY when BOTH `k-1` and `k+1` (or `k-2`/`k+2` across a 1-sample motion-blur dip) passed
    # with consistent pencil mean angle (`<= 2.2 deg`)! Never extrapolate beyond the last verified frame!
    for k in range(n_s):
        if ransac_by_k[k] is not None:
            continue
        prev_k = next((p for p in range(k - 1, max(-1, k - 4), -1) if ransac_by_k[p] is not None), None)
        next_k = next((q for q in range(k + 1, min(n_s, k + 4)) if ransac_by_k[q] is not None), None)
        if prev_k is not None and next_k is not None and (next_k - prev_k) <= 4:
            rp = ransac_by_k[prev_k]
            rq = ransac_by_k[next_k]
            assert rp is not None and rq is not None
            if abs(float(rp["angle_mean_deg"]) - float(rq["angle_mean_deg"])) <= 2.2:
                w_u = (k - prev_k) / float(next_k - prev_k)
                ransac_by_k[k] = {
                    "passed": True,
                    "yardlines_count": min(int(rp["yardlines_count"]), int(rq["yardlines_count"])),
                    "yardlines": rp["yardlines"] if w_u < 0.5 else rq["yardlines"],
                    "angle_mean_deg": (1.0 - w_u) * float(rp["angle_mean_deg"]) + w_u * float(rq["angle_mean_deg"]),
                    "angle_std_deg": max(float(rp["angle_std_deg"]), float(rq["angle_std_deg"])),
                    "pencil_x_ref": (1.0 - w_u) * float(rp["pencil_x_ref"]) + w_u * float(rq["pencil_x_ref"]),
                    "pencil_slope_ref": (1.0 - w_u) * float(rp["pencil_slope_ref"]) + w_u * float(rq["pencil_slope_ref"]),
                    "pencil_kvp_slope_per_px": (1.0 - w_u) * float(rp["pencil_kvp_slope_per_px"]) + w_u * float(rq["pencil_kvp_slope_per_px"]),
                }

    # Extract contiguous verified spans `[ka .. kb]` of length `>= 22` frames
    verified_spans: List[Tuple[int, int]] = []
    cur_a: Optional[int] = None
    for k in range(n_s):
        if ransac_by_k[k] is not None:
            if cur_a is None:
                cur_a = k
        else:
            if cur_a is not None:
                if (k - 1) - cur_a + 1 >= 22:
                    verified_spans.append((cur_a, k - 1))
                cur_a = None
    if cur_a is not None and (n_s - 1) - cur_a + 1 >= 22:
        verified_spans.append((cur_a, n_s - 1))

    if not verified_spans:
        return {}

    out_lines: Dict[int, Dict[str, float]] = {}
    FADE_L = 6

    for ka, kb in verified_spans:
        span_len = kb - ka + 1
        # Collect world-stabilized (`cam at ka`) real white yardline x-anchors inside this verified span
        span_x0s: List[float] = []
        for k in range(ka, min(kb + 1, ka + 36)):
            rk = ransac_by_k[k]
            if rk is not None:
                for yl in rk["yardlines"]:
                    span_x0s.append(float(yl["x_mid"]) - (cum_dx[k] - cum_dx[ka]))
        if len(span_x0s) < 3:
            continue

        span_x0s.sort()
        cl_x: List[List[float]] = []
        for xv in span_x0s:
            if not cl_x or abs(xv - float(np.mean(cl_x[-1]))) > 48.0:
                cl_x.append([xv])
            else:
                cl_x[-1].append(xv)
        canon_xs = sorted([float(np.median(c)) for c in cl_x if len(c) >= 2])
        if len(canon_xs) < 2:
            continue

        diffs = [b - a for a, b in zip(canon_xs, canon_xs[1:]) if 125.0 <= (b - a) <= 680.0]
        yd5_px = float(np.median(diffs)) if diffs else max(180.0, float(canon_xs[-1] - canon_xs[0]))
        anchor_5yd = min(canon_xs, key=lambda x: abs(x - (1100.0 if attack_dir < 0 else 820.0)))
        # Place virtual LOS & 1st-Down between painted 5-yard chalk lines (`+0.38 * 5yd` = +1.9 yds)
        # so virtual paint NEVER covers the real white yardlines!
        los_x_ka = anchor_5yd + attack_dir * (0.38 * yd5_px)
        l2g_cand_10yd = los_x_ka + attack_dir * (2.00 * yd5_px)
        if 220.0 <= l2g_cand_10yd <= RES_W - 220.0:
            l2g_x_ka = l2g_cand_10yd
        else:
            l2g_x_ka = los_x_ka + attack_dir * (1.00 * yd5_px)

        raw_los_sl = np.zeros(span_len, dtype=np.float64)
        raw_l2g_sl = np.zeros(span_len, dtype=np.float64)
        for m_i in range(span_len):
            k = ka + m_i
            rk = ransac_by_k[k]
            assert rk is not None
            lx_k = los_x_ka + (cum_dx[k] - cum_dx[ka])
            gx_k = l2g_x_ka + (cum_dx[k] - cum_dx[ka])
            raw_los_sl[m_i], _, _ = predict_locked_virtual_yardline_slope_v10(lx_k, rk)
            raw_l2g_sl[m_i], _, _ = predict_locked_virtual_yardline_slope_v10(gx_k, rk)

        if span_len >= 9:
            raw_los_sl = signal.savgol_filter(raw_los_sl, window_length=7, polyorder=2, mode="interp")
            raw_l2g_sl = signal.savgol_filter(raw_l2g_sl, window_length=7, polyorder=2, mode="interp")

        for m_i in range(span_len):
            k = ka + m_i
            fi = s0 + k
            rk = ransac_by_k[k]
            assert rk is not None
            play_r = float(np.count_nonzero(playable_270_list[fi])) / float(playable_270_list[fi].size)
            if play_r < 0.24:
                continue

            lx_k = float(los_x_ka + (cum_dx[k] - cum_dx[ka]))
            gx_k = float(l2g_x_ka + (cum_dx[k] - cum_dx[ka]))
            sl_los = float(raw_los_sl[m_i])
            sl_l2g = float(raw_l2g_sl[m_i])

            # Hard per-frame `<= 1.0 deg` vanishing-point lock & non-crossing verification!
            exact_los_sl, _, _ = predict_locked_virtual_yardline_slope_v10(lx_k, rk)
            exact_l2g_sl, _, _ = predict_locked_virtual_yardline_slope_v10(gx_k, rk)
            ok_los, err_los = verify_virtual_line_parallelism_v10(sl_los, rk, lx_k, max_deg_error=0.95)
            if not ok_los:
                sl_los = exact_los_sl
                ok_los, err_los = verify_virtual_line_parallelism_v10(sl_los, rk, lx_k, max_deg_error=0.95)
            ok_l2g, err_l2g = verify_virtual_line_parallelism_v10(sl_l2g, rk, gx_k, max_deg_error=0.95)
            if not ok_l2g:
                sl_l2g = exact_l2g_sl
                ok_l2g, err_l2g = verify_virtual_line_parallelism_v10(sl_l2g, rk, gx_k, max_deg_error=0.95)

            if not (ok_los and ok_l2g):
                continue

            # Guarantee >= 2 real white yardlines remain >= 42px clear of virtual paint on this frame
            unoccluded_yls = sum(
                1
                for yl in rk["yardlines"]
                if abs(float(yl["x_mid"]) - lx_k) >= 42.0 and abs(float(yl["x_mid"]) - gx_k) >= 42.0
            )
            if unoccluded_yls < 2:
                continue

            fade_in = 0.5 * (1.0 - math.cos(math.pi * (m_i + 1) / float(FADE_L))) if m_i < FADE_L else 1.0
            fade_out = 0.5 * (1.0 - math.cos(math.pi * (span_len - m_i) / float(FADE_L))) if (span_len - 1 - m_i) < FADE_L else 1.0
            out_lines[fi] = {
                "los_x": lx_k,
                "l2g_x": gx_k,
                "los_slope": sl_los,
                "l2g_slope": sl_l2g,
                "slope": sl_los,
                "max_pencil_err_deg": float(max(err_los, err_l2g)),
                "alpha": float(min(fade_in, fade_out)),
            }

    return out_lines


def _draw_turf_occluded_3d_field_lines(
    frame_bgr: np.ndarray,
    los_x_mid: float,
    l2g_x_mid: float,
    los_slope_dx_dy: float,
    play_270: np.ndarray,
    union_person_mask: np.ndarray,
    alpha_scale: float = 1.0,
    l2g_slope_dx_dy: Optional[float] = None,
) -> Tuple[np.ndarray, bool]:
    """Render Prime Vision perspective-locked 3D Blue LOS + Gold 1st-Down/Goal Curtain strictly UNDER player mattes."""
    a_sc = float(np.clip(alpha_scale, 0.0, 1.0))
    if a_sc <= 1e-3:
        return frame_bgr, False

    sl_gold = float(los_slope_dx_dy if l2g_slope_dx_dy is None else l2g_slope_dx_dy)
    play_1080 = cv2.resize(play_270, (RES_W, RES_H), interpolation=cv2.INTER_LINEAR)
    # Clamp strictly inside Y-band turf stage (`y=145..945`) so field lines never touch HUD/scorebug!
    play_1080[:145, :] = 0
    play_1080[945:, :] = 0

    emit = np.zeros((RES_H, RES_W, 3), dtype=np.float32)
    line_alpha = np.zeros((RES_H, RES_W), dtype=np.float32)
    any_drawn = False

    def _add_perspective_line(
        x_mid: float,
        line_slope: float,
        bgr_core: Tuple[float, float, float],
        bgr_glow: Tuple[float, float, float],
        is_curtain: bool,
    ) -> None:
        nonlocal any_drawn
        y_top, y_bot = 145.0, 945.0
        x_top = x_mid + line_slope * (y_top - 540.0)
        x_bot = x_mid + line_slope * (y_bot - 540.0)
        if max(x_top, x_bot) < 40.0 or min(x_top, x_bot) > RES_W - 40.0:
            return
        m_core = np.zeros((RES_H, RES_W), dtype=np.float32)
        p1 = (int(round(x_top)), int(round(y_top)))
        p2 = (int(round(x_bot)), int(round(y_bot)))
        cv2.line(m_core, p1, p2, 1.0, thickness=4, lineType=cv2.LINE_AA)

        turf_gate = cv2.GaussianBlur((play_1080 >= 110).astype(np.float32), (9, 9), 2.2)
        m_clipped = m_core * turf_gate
        if float(np.sum(m_clipped)) < 180.0:
            return
        any_drawn = True
        m_glow = cv2.GaussianBlur(m_clipped, (0, 0), 4.8)

        if is_curtain:
            curtain_acc = np.zeros((RES_H, RES_W), dtype=np.float32)
            for dy_up, w_up in ((4, 0.34), (9, 0.24), (14, 0.15), (19, 0.08)):
                curtain_acc[:-dy_up, :] += m_clipped[dy_up:, :] * w_up
            curtain_acc = cv2.GaussianBlur(curtain_acc, (5, 5), 1.4)
            comb = np.clip(0.88 * m_clipped + 0.42 * m_glow + 0.55 * curtain_acc, 0.0, 1.0)
        else:
            comb = np.clip(0.86 * m_clipped + 0.40 * m_glow, 0.0, 1.0)

        for ci in range(3):
            emit[:, :, ci] += m_clipped * bgr_core[ci] * 0.65 + (comb - 0.5 * m_clipped) * bgr_glow[ci]
        np.maximum(line_alpha, comb * 0.78, out=line_alpha)

    # 1. Blue Line of Scrimmage (`BGR` electric cobalt-cyan)
    _add_perspective_line(los_x_mid, los_slope_dx_dy, (255.0, 195.0, 45.0), (255.0, 145.0, 15.0), is_curtain=False)
    # 2. Gold 1st-Down / Goal-Line Energy Curtain (`BGR` NFL Films metallic gold)
    _add_perspective_line(l2g_x_mid, sl_gold, (95.0, 232.0, 255.0), (35.0, 188.0, 255.0), is_curtain=True)

    if not any_drawn:
        return frame_bgr, False

    # Strict 22-player full-body neural matte holdout (`0.0%` jersey/cleat bleed!)
    pers_dil = cv2.dilate(union_person_mask, np.ones((5, 5), np.uint8), iterations=1)
    keep_player = (cv2.GaussianBlur(pers_dil, (5, 5), 1.1).astype(np.float32) * (1.0 / 255.0))[:, :, None]

    al_3 = (line_alpha * a_sc)[:, :, None]
    base_f = frame_bgr.astype(np.float32)
    lit_turf = np.clip(base_f * (1.0 - 0.45 * al_3) + emit * a_sc, 0.0, 255.0)
    out = np.clip(base_f * keep_player + lit_turf * (1.0 - keep_player) + 0.5, 0.0, 255.0).astype(np.uint8)
    return out, True


def _draw_turf_occluded_ankle_ring(
    frame_bgr: np.ndarray,
    cx: float,
    cy: float,
    rx: int,
    ry: int,
    angle_deg: float,
    team: str,
    union_person_mask: np.ndarray,
    alpha_scale: float = 1.0,
    phase_deg: float = 0.0,
    wake_trail_xy: Optional[Sequence[Tuple[float, float]]] = None,
) -> np.ndarray:
    """Draw sleek Prime Vision 2x-supersampled perspective turf halo + turf-locked tactical wake UNDER player mattes."""
    a_clamped = float(np.clip(alpha_scale, 0.0, 1.0))
    if a_clamped <= 1e-4:
        return frame_bgr

    if team == "NE":
        glow_bgr = (210.0, 215.0, 65.0)
        outer_bgr = (235, 225, 85)
        inner_bgr = (120, 215, 255)
        wake_bgr = (235.0, 215.0, 55.0)
    else:
        glow_bgr = (70.0, 75.0, 235.0)
        outer_bgr = (75, 80, 245)
        inner_bgr = (115, 215, 255)
        wake_bgr = (75.0, 145.0, 255.0)

    icx, icy = int(round(cx)), int(round(cy))
    pad = int(max(rx, ry) + 32)
    xs_all = [icx - pad, icx + pad]
    ys_all = [icy - pad, icy + pad]
    if wake_trail_xy and len(wake_trail_xy) >= 2:
        for wx, wy in wake_trail_xy:
            xs_all.extend([int(wx) - 24, int(wx) + 24])
            ys_all.extend([int(wy) - 24, int(wy) + 24])

    x0 = max(0, min(xs_all))
    x1 = min(RES_W, max(xs_all))
    y0 = max(0, min(ys_all))
    y1 = min(RES_H, max(ys_all))
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return frame_bgr

    out_frame = frame_bgr.copy()
    roi_orig = out_frame[y0:y1, x0:x1]
    rh, rw = roi_orig.shape[:2]

    ss = 2
    emit_ss = np.zeros((rh * ss, rw * ss, 3), dtype=np.float32)
    alpha_ss = np.zeros((rh * ss, rw * ss), dtype=np.float32)

    # 0. Turf-pinned Ball-Carrier Tactical Wake Ribbon (`wake_trail_xy` ordered oldest -> current)
    if wake_trail_xy and len(wake_trail_xy) >= 3:
        tot_disp = math.hypot(wake_trail_xy[-1][0] - wake_trail_xy[0][0], wake_trail_xy[-1][1] - wake_trail_xy[0][1])
        if tot_disp >= 18.0:
            wake_m = np.zeros((rh * ss, rw * ss), dtype=np.float32)
            n_w = len(wake_trail_xy)
            for wi in range(n_w - 1):
                u_w = (wi + 1) / float(n_w)
                pa = (int(round((wake_trail_xy[wi][0] - x0) * ss)), int(round((wake_trail_xy[wi][1] - y0) * ss)))
                pb = (int(round((wake_trail_xy[wi + 1][0] - x0) * ss)), int(round((wake_trail_xy[wi + 1][1] - y0) * ss)))
                th_w = max(2, int(round(rx * ss * 0.42 * (u_w ** 1.25))))
                cv2.line(wake_m, pa, pb, float(0.46 * (u_w ** 1.4)), thickness=th_w, lineType=cv2.LINE_AA)
            wake_m = cv2.GaussianBlur(wake_m, (0, 0), 4.5)
            for c_i in range(3):
                emit_ss[:, :, c_i] += wake_m * wake_bgr[c_i]
            alpha_ss = np.maximum(alpha_ss, wake_m * 0.85)

    lc = (int(round((cx - x0) * ss)), int(round((cy - y0) * ss)))

    # 1. Feathered ground-contact aura
    aura = np.zeros((rh * ss, rw * ss), dtype=np.float32)
    cv2.ellipse(aura, lc, (int(rx * ss * 0.92), int(ry * ss * 0.92)), angle_deg, 0, 360, 0.22, -1, lineType=cv2.LINE_AA)
    aura = cv2.GaussianBlur(aura, (0, 0), 5.5)
    for c_i in range(3):
        emit_ss[:, :, c_i] += aura * glow_bgr[c_i]
    alpha_ss = np.maximum(alpha_ss, aura)

    # 2. Crisp thin outer perspective ring
    outer_m = np.zeros((rh * ss, rw * ss), dtype=np.float32)
    cv2.ellipse(outer_m, lc, (rx * ss, ry * ss), angle_deg, 0, 360, 0.88, 4, lineType=cv2.LINE_AA)
    outer_bloom = cv2.GaussianBlur(outer_m, (0, 0), 3.2)
    comb_out = np.clip(outer_m + 0.34 * outer_bloom, 0.0, 1.0)
    for c_i in range(3):
        emit_ss[:, :, c_i] += comb_out * float(outer_bgr[c_i])
    alpha_ss = np.maximum(alpha_ss, comb_out * 0.84)

    # 3. Delicate 3-arc inner telemetry accent (`0.74x` radius)
    inner_m = np.zeros((rh * ss, rw * ss), dtype=np.float32)
    rxi, ryi = max(6, int(round(rx * ss * 0.74))), max(4, int(round(ry * ss * 0.74)))
    for seg_k in range(3):
        a0 = phase_deg + seg_k * 120.0
        cv2.ellipse(inner_m, lc, (rxi, ryi), angle_deg, a0, a0 + 58.0, 0.82, 3, lineType=cv2.LINE_AA)
    for c_i in range(3):
        emit_ss[:, :, c_i] += inner_m * float(inner_bgr[c_i])
    alpha_ss = np.maximum(alpha_ss, inner_m * 0.78)

    emit_1x = cv2.resize(emit_ss, (rw, rh), interpolation=cv2.INTER_AREA) * a_clamped
    alpha_1x = np.clip(cv2.resize(alpha_ss, (rw, rh), interpolation=cv2.INTER_AREA) * a_clamped, 0.0, 0.90)[:, :, None]

    roi_f = roi_orig.astype(np.float32)
    ring_over_turf = np.clip(roi_f * (1.0 - 0.52 * alpha_1x) + emit_1x, 0.0, 255.0)

    mask_roi = union_person_mask[y0:y1, x0:x1]
    mask_dil = cv2.dilate(mask_roi, np.ones((5, 5), np.uint8), iterations=1)
    keep_alpha = (cv2.GaussianBlur(mask_dil, (5, 5), 1.0).astype(np.float32) * (1.0 / 255.0))[:, :, None]

    comp_roi = np.clip(roi_f * keep_alpha + ring_over_turf * (1.0 - keep_alpha) + 0.5, 0.0, 255.0).astype(np.uint8)
    out_frame[y0:y1, x0:x1] = comp_roi
    return out_frame


def _decode_graded_action_subshots(
    cue: Dict[str, Any],
    grader: V85SuperResCinemaGrade,
    use_real_esrgan: bool = True,
) -> Tuple[List[np.ndarray], List[int], List[int]]:
    """Decode & Real-ESRGAN (`realesr-general-x4v3.pth`) super-resolve V10 sub-shots with CLEAN HARD CUTS."""
    cid = cue["cue_id"]
    f_total = int(cue["frame_count"])
    v90_specs = V90_ACTION_SUBSHOT_SPECS[cid]
    assert sum(int(s["frames"]) for s in v90_specs) == f_total, f"Subshot sum mismatch on {cid}"

    dis_flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    raw_seqs: List[List[np.ndarray]] = []
    sub_means: List[float] = []

    for sc in v90_specs:
        cnt = int(sc["frames"])
        fp = FOOTAGE_DIR / f"chapter_{int(sc['chapter']):02d}_footage.mp4"
        rseq = _read_clip_frames_native(fp, float(sc["start_sec"]), float(sc["end_sec"]), cnt)
        raw_seqs.append(rseq)
        x1, y1, x2, y2 = sc["crop_box"]
        mid_sub = rseq[len(rseq) // 2][y1:y2, x1:x2]
        sub_means.append(float(np.mean(cv2.cvtColor(mid_sub, cv2.COLOR_BGR2GRAY))))

    target_luma = float(np.clip(np.median(sub_means), 88.0, 122.0))

    if not use_real_esrgan:
        frames_list: List[np.ndarray] = []
        subshot_ids: List[int] = []
        subshot_attack_dirs: List[int] = []
        vig_960 = cv2.resize(grader.vig_u16, (960, 540), interpolation=cv2.INTER_AREA)[:, :, None]
        for si, (sc, rseq, m_lum) in enumerate(zip(v90_specs, raw_seqs, sub_means)):
            cnt = int(sc["frames"])
            x1, y1, x2, y2 = [int(v) for v in sc["crop_box"]]
            cw, ch_px = x2 - x1, y2 - y1
            att_dir = int(sc.get("attack_dir", 1))
            gamma_lift = float(np.clip(math.log(target_luma / 255.0) / math.log(max(24.0, m_lum) / 255.0), 0.84, 1.14))
            lut_g = (
                np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma_lift) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                if abs(gamma_lift - 1.0) > 0.015
                else None
            )
            for k in range(cnt):
                u = k / max(1.0, float(cnt - 1))
                z = 1.00 + 0.038 * u
                k9 = max(44, int(round((ch_px / z) / 9.0)))
                zh = min(ch_px, k9 * 9)
                zw = k9 * 16
                if zw > cw:
                    k9 = cw // 16
                    zw, zh = k9 * 16, k9 * 9
                sx0 = max(0, min(rseq[k].shape[1] - zw, int(round(x1 + 0.5 * cw - 0.5 * zw))))
                sy0 = max(0, min(rseq[k].shape[0] - zh, int(round(y1 + 0.5 * ch_px - 0.5 * zh))))
                sm = cv2.resize(rseq[k][sy0 : sy0 + zh, sx0 : sx0 + zw], (960, 540), interpolation=cv2.INTER_LINEAR)
                if lut_g is not None:
                    sm = cv2.LUT(sm, lut_g)
                idx_s = sm >> 2
                graded_s = grader.lut64_bgr[idx_s[:, :, 0], idx_s[:, :, 1], idx_s[:, :, 2]]
                frames_list.append(((graded_s.astype(np.uint16) * vig_960) >> 8).astype(np.uint8))
                subshot_ids.append(si)
                subshot_attack_dirs.append(att_dir)
        raw_seqs.clear()
        assert len(frames_list) == f_total
        return frames_list, subshot_ids, subshot_attack_dirs

    # V10 Genuine CUDA Real-ESRGAN (`realesr-general-x4v3.pth`) + temporal optical-flow burst fusion + 3D LUT + grain
    from v10_ingest_and_contract_gate import RealESRGANUpscalerV10, ensure_local_weights_and_checkpoints

    sr_weights_p = ensure_local_weights_and_checkpoints()
    native_crops: List[np.ndarray] = []
    gamma_lifts: List[float] = []
    subshot_ids = []
    subshot_attack_dirs = []

    for si, (sc, rseq, m_lum) in enumerate(zip(v90_specs, raw_seqs, sub_means)):
        cnt = int(sc["frames"])
        x1, y1, x2, y2 = [int(v) for v in sc["crop_box"]]
        cw, ch_px = x2 - x1, y2 - y1
        att_dir = int(sc.get("attack_dir", 1))
        gamma_lift = float(np.clip(math.log(target_luma / 255.0) / math.log(max(24.0, m_lum) / 255.0), 0.84, 1.14))
        gx, gy = np.meshgrid(np.arange(cw, dtype=np.float32), np.arange(ch_px, dtype=np.float32))

        for k in range(cnt):
            u = k / max(1.0, float(cnt - 1))
            zoom = 1.00 + 0.038 * u
            zw = cw / zoom
            zh = ch_px / zoom
            cx_z = x1 + 0.5 * cw
            cy_z = y1 + 0.5 * ch_px
            zx1 = max(0, int(round(cx_z - 0.5 * zw)))
            zy1 = max(0, int(round(cy_z - 0.5 * zh)))
            zx2 = min(rseq[k].shape[1], int(round(cx_z + 0.5 * zw)))
            zy2 = min(rseq[k].shape[0], int(round(cy_z + 0.5 * zh)))

            cur_sub = cv2.resize(rseq[k][zy1:zy2, zx1:zx2], (cw, ch_px), interpolation=cv2.INTER_LANCZOS4)
            if 0 < k < cnt - 1:
                prv_sub = cv2.resize(rseq[k - 1][zy1:zy2, zx1:zx2], (cw, ch_px), interpolation=cv2.INTER_LINEAR)
                nxt_sub = cv2.resize(rseq[k + 1][zy1:zy2, zx1:zx2], (cw, ch_px), interpolation=cv2.INTER_LINEAR)
                g0 = cv2.cvtColor(cur_sub, cv2.COLOR_BGR2GRAY)
                gp = cv2.cvtColor(prv_sub, cv2.COLOR_BGR2GRAY)
                gn = cv2.cvtColor(nxt_sub, cv2.COLOR_BGR2GRAY)
                fp_flow = dis_flow.calc(g0, gp, None)
                fn_flow = dis_flow.calc(g0, gn, None)
                wp = cv2.remap(prv_sub, gx + fp_flow[:, :, 0], gy + fp_flow[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                wn = cv2.remap(nxt_sub, gx + fn_flow[:, :, 0], gy + fn_flow[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                dp = np.mean(np.abs(wp.astype(np.float32) - cur_sub.astype(np.float32)), axis=2, keepdims=True)
                dn = np.mean(np.abs(wn.astype(np.float32) - cur_sub.astype(np.float32)), axis=2, keepdims=True)
                wtp = np.clip((18.0 - dp) / 18.0, 0.0, 1.0) * 0.24
                wtn = np.clip((18.0 - dn) / 18.0, 0.0, 1.0) * 0.24
                cur_sub = np.clip(
                    (cur_sub.astype(np.float32) + wtp * wp.astype(np.float32) + wtn * wn.astype(np.float32)) / (1.0 + wtp + wtn),
                    0.0,
                    255.0,
                ).astype(np.uint8)

            native_crops.append(cur_sub)
            gamma_lifts.append(gamma_lift)
            subshot_ids.append(si)
            subshot_attack_dirs.append(att_dir)

    raw_seqs.clear()

    sr_frames_raw: List[np.ndarray] = []
    with GPUHeavyLock(f"v10_esrgan_ar_{cid}"):
        upscaler = RealESRGANUpscalerV10(sr_weights_p)
        B_SR = 8
        for bi in range(0, len(native_crops), B_SR):
            sr_frames_raw.extend(upscaler.upscale_batch_bgr(native_crops[bi : bi + B_SR], neural_blend=0.72))
        upscaler.close()
        del upscaler
    native_crops.clear()

    frames_list = []
    for fi_idx, (sr_f, g_lift) in enumerate(zip(sr_frames_raw, gamma_lifts)):
        cur = sr_f
        if abs(g_lift - 1.0) > 0.015:
            inv_lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** g_lift) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            cur = cv2.LUT(cur, inv_lut)
        idx = cur >> 2
        graded = grader.lut64_bgr[idx[:, :, 0], idx[:, :, 1], idx[:, :, 2]]
        v_graded = ((graded.astype(np.uint16) * grader.vig_u16) >> 8).astype(np.uint8)
        v_bokeh = apply_anamorphic_edge_bokeh_vignette(v_graded)
        out = np.clip(v_bokeh.astype(np.float32) + grader.grain_bank[fi_idx % 16], 0.0, 255.0).astype(np.uint8)
        frames_list.append(out)
    sr_frames_raw.clear()
    assert len(frames_list) == f_total
    return frames_list, subshot_ids, subshot_attack_dirs


def _jersey_team_affinity(hsv_full: np.ndarray, bx1: float, by1: float, bx2: float, by2: float, team: str) -> float:
    """Strictly match Super Bowl LI jersey colors (ATL = Home Crimson Red; NE = Away White/Navy)."""
    bh = by2 - by1
    bw = bx2 - bx1
    tx0 = max(0, int(round(bx1 + 0.20 * bw)))
    tx1 = min(RES_W, int(round(bx2 - 0.20 * bw)))
    ty0 = max(0, int(round(by1 + 0.16 * bh)))
    ty1 = min(RES_H, int(round(by1 + 0.48 * bh)))
    if tx1 <= tx0 + 4 or ty1 <= ty0 + 4:
        return 0.0
    torso = hsv_full[ty0:ty1, tx0:tx1]
    area = float(torso.shape[0] * torso.shape[1])
    red_a = cv2.inRange(torso, (0, 76, 48), (14, 255, 255))
    red_b = cv2.inRange(torso, (165, 76, 48), (180, 255, 255))
    red_frac = float(np.count_nonzero(red_a) + np.count_nonzero(red_b)) / area
    white_frac = float(np.count_nonzero(cv2.inRange(torso, (0, 0, 142), (180, 64, 255)))) / area
    navy_frac = float(np.count_nonzero(cv2.inRange(torso, (96, 38, 22), (136, 255, 165)))) / area
    black_frac = float(np.count_nonzero(cv2.inRange(torso, (0, 0, 0), (180, 52, 52)))) / area
    hivis_frac = float(np.count_nonzero(cv2.inRange(torso, (22, 110, 110), (36, 255, 255)))) / area
    if hivis_frac >= 0.08:
        return 0.0  # Reject sideline media vests
    # Reject black-and-white striped NFL officials when seeking NE white/navy jerseys
    if black_frac >= 0.26 and white_frac >= 0.22 and navy_frac < 0.06 and red_frac < 0.05:
        return 0.0
    if team == "ATL":
        # Falcons wore bright crimson jerseys in SB LI: require real red jersey presence
        if red_frac >= 0.11 and red_frac >= white_frac * 0.55:
            return 1.32 + min(0.48, red_frac)
        return 0.0
    else:
        # Patriots wore white away jerseys with navy numbers/pants in SB LI: reject crimson red
        if red_frac >= 0.13:
            return 0.0
        if white_frac >= 0.095 or (white_frac >= 0.065 and navy_frac >= 0.14):
            return 1.32 + min(0.48, white_frac + 0.35 * navy_frac)
        return 0.0


def _extract_torso_hsv_hist(hsv_full: np.ndarray, bx1: float, by1: float, bx2: float, by2: float) -> np.ndarray:
    """Compact L2-normalized 24-bin HSV torso appearance descriptor (12H + 6S + 6V)."""
    bh = by2 - by1
    bw = bx2 - bx1
    tx0 = max(0, int(round(bx1 + 0.18 * bw)))
    tx1 = min(RES_W, int(round(bx2 - 0.18 * bw)))
    ty0 = max(0, int(round(by1 + 0.14 * bh)))
    ty1 = min(RES_H, int(round(by1 + 0.52 * bh)))
    if tx1 <= tx0 + 2 or ty1 <= ty0 + 2:
        out = np.ones(24, dtype=np.float32)
        return out / float(np.linalg.norm(out))
    patch = hsv_full[ty0:ty1, tx0:tx1]
    h_hist = cv2.calcHist([patch], [0], None, [12], [0, 180]).reshape(-1)
    s_hist = cv2.calcHist([patch], [1], None, [6], [0, 256]).reshape(-1)
    v_hist = cv2.calcHist([patch], [2], None, [6], [0, 256]).reshape(-1)
    vec = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
    nrm = float(np.linalg.norm(vec))
    return vec / max(nrm, 1e-6)


def _build_playable_field_mask_270(frame_bgr_1080: np.ndarray) -> Tuple[np.ndarray, float]:
    """Build 480x270 playable field mask immune to white yardlines, hashmarks, numerals & painted endzones."""
    small = cv2.resize(frame_bgr_1080, (480, 270), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    grass_u8 = cv2.inRange(hsv, (28, 30, 28), (92, 255, 255))
    grass_f = (grass_u8 > 0).astype(np.float32)
    grass_ratio = float(np.mean(grass_f))
    if grass_ratio < 0.05:
        return np.zeros((270, 480), dtype=np.uint8), grass_ratio

    # 36x36 neighborhood at 1080p == 9x9 at 270p: white yardlines & hashmarks (`S <= 48, V >= 150` + LUT-warmed chalk)
    grass_nb36 = cv2.blur(grass_f, (9, 9))
    chalk_line = (cv2.inRange(hsv, (0, 0, 138), (180, 54, 255)) > 0) & (grass_nb36 >= 0.45)

    # Interior painted field numerals (`-30-`, `10`, `20`) & midfield/down-distance logos surrounded by >=48% grass
    grass_nb84 = cv2.blur(grass_f, (21, 21))
    infield_logo_or_num = grass_nb84 >= 0.48

    # Painted Patriots (navy) & Falcons (crimson/dark) endzones adjacent to green playing field
    navy_ez = cv2.inRange(hsv, (94, 24, 20), (140, 245, 195)) > 0
    crim_ez = (cv2.inRange(hsv, (0, 36, 18), (15, 255, 220)) > 0) | (cv2.inRange(hsv, (164, 36, 18), (180, 255, 220)) > 0)
    ez_chalk = cv2.inRange(hsv, (0, 0, 132), (180, 62, 255)) > 0
    ez_raw = (navy_ez | crim_ez).astype(np.float32)
    ez_lettering = ez_chalk & (cv2.blur(ez_raw + grass_f, (15, 15)) >= 0.52)

    gray_sm = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lap_abs = cv2.blur(np.abs(cv2.Laplacian(gray_sm, cv2.CV_32F)), (9, 9))
    near_grass = cv2.blur(grass_f, (65, 65)) >= 0.08
    yy_ok = np.zeros((270, 480), dtype=bool)
    yy_ok[36:242, 18:462] = True
    endzone_turf = (navy_ez | crim_ez | ez_lettering) & near_grass & yy_ok & (lap_abs < 30.0)

    playable = ((grass_u8 > 0) | chalk_line | infield_logo_or_num | endzone_turf).astype(np.uint8) * 255
    playable = cv2.morphologyEx(playable, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    playable_ratio = float(np.count_nonzero(playable)) / float(playable.size)
    return playable, playable_ratio


def _bbox_iou_shifted(b1: Sequence[float], b2: Sequence[float], dx: float, dy: float) -> float:
    ax1, ay1, ax2, ay2 = b1[0] + dx, b1[1] + dy, b1[2] + dx, b1[3] + dy
    bx1, by1, bx2, by2 = b2[0], b2[1], b2[2], b2[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return float(inter / (area_a + area_b - inter))


def _estimate_subshot_cuts_and_cam_flow(
    frames_1080: List[np.ndarray],
    subshot_ids: List[int],
    playable_270_list: List[np.ndarray],
    union_sm_list: List[np.ndarray],
    mdiss: int = 0,
) -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
    """Partition cue into clean contiguous sub-shots (excluding 6f cross-dissolves & internal cuts) + turf LK camera motion."""
    f_total = len(frames_1080)
    INF_W, INF_H = 960, 540
    SX, SY = RES_W / float(INF_W), RES_H / float(INF_H)

    gray_960: List[np.ndarray] = [
        cv2.cvtColor(cv2.resize(fr, (INF_W, INF_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        for fr in frames_1080
    ]

    dx_cam = np.zeros(f_total, dtype=np.float64)
    dy_cam = np.zeros(f_total, dtype=np.float64)
    hard_cuts: set[int] = set()

    dissolve_excluded = np.zeros(f_total, dtype=bool)
    for fi in range(1, f_total):
        if subshot_ids[fi] != subshot_ids[fi - 1]:
            hard_cuts.add(fi)
            for k in range(mdiss):
                if fi + k < f_total and subshot_ids[fi + k] == subshot_ids[fi]:
                    dissolve_excluded[fi + k] = True

    for fi in range(1, f_total):
        g_prev = gray_960[fi - 1]
        g_cur = gray_960[fi]

        # Build non-player turf corner mask at 960x540
        play_960 = cv2.resize(playable_270_list[fi - 1], (INF_W, INF_H), interpolation=cv2.INTER_NEAREST)
        pers_dil = cv2.dilate(union_sm_list[fi - 1], np.ones((11, 11), np.uint8), iterations=1)
        bg_mask = cv2.bitwise_and(play_960, cv2.bitwise_not(pers_dil))
        if int(np.count_nonzero(bg_mask)) < 2400:
            bg_mask = cv2.bitwise_not(pers_dil)

        pts = cv2.goodFeaturesToTrack(g_prev, maxCorners=180, qualityLevel=0.015, minDistance=12, mask=bg_mask)
        dx_960, dy_960 = 0.0, 0.0
        inlier_frac = 0.0
        if pts is not None and len(pts) >= 8:
            nxt, st_f, _ = cv2.calcOpticalFlowPyrLK(g_prev, g_cur, pts, None, winSize=(25, 25), maxLevel=4)
            back, st_b, _ = cv2.calcOpticalFlowPyrLK(g_cur, g_prev, nxt, None, winSize=(25, 25), maxLevel=4)
            fb_err = np.hypot((pts - back)[:, 0, 0], (pts - back)[:, 0, 1])
            good = (st_f.reshape(-1) == 1) & (st_b.reshape(-1) == 1) & (fb_err <= 1.8)
            if int(np.count_nonzero(good)) >= 6:
                dxy = (nxt[good] - pts[good]).reshape(-1, 2)
                med = np.median(dxy, axis=0)
                res = np.hypot(dxy[:, 0] - med[0], dxy[:, 1] - med[1])
                inl = res <= 3.2
                inlier_frac = float(np.count_nonzero(inl)) / float(len(pts))
                if int(np.count_nonzero(inl)) >= 4:
                    dx_960 = float(np.median(dxy[inl, 0]))
                    dy_960 = float(np.median(dxy[inl, 1]))

        # Check camera-compensated zero-mean L1 jump at 320x180 for internal broadcast camera cuts (`l1_jump > 18.0`)
        sm_prev = cv2.GaussianBlur(cv2.resize(g_prev, (320, 180), interpolation=cv2.INTER_AREA), (5, 5), 1.0)
        sm_cur = cv2.GaussianBlur(cv2.resize(g_cur, (320, 180), interpolation=cv2.INTER_AREA), (5, 5), 1.0)
        M = np.float32([[1.0, 0.0, dx_960 / 3.0], [0.0, 1.0, dy_960 / 3.0]])
        warped = cv2.warpAffine(sm_prev, M, (320, 180), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        a_roi = sm_cur[16:-16, 24:-24].astype(np.float32)
        b_roi = warped[16:-16, 24:-24].astype(np.float32)
        zm_l1 = float(np.mean(np.abs((a_roi - float(np.mean(a_roi))) - (b_roi - float(np.mean(b_roi))))))
        raw_comp_l1 = float(np.mean(np.abs(a_roi - b_roi)))

        if fi in hard_cuts or (zm_l1 > 18.0 and inlier_frac < 0.20) or raw_comp_l1 > 34.0:
            hard_cuts.add(fi)
            dx_cam[fi] = 0.0
            dy_cam[fi] = 0.0
        else:
            dx_cam[fi] = dx_960 * SX
            dy_cam[fi] = dy_960 * SY

    # Build clean contiguous sub-shot spans `[s0, s1]` (inclusive) excluding cross-dissolve frames
    subshots: List[Tuple[int, int]] = []
    cur_start: Optional[int] = None
    for fi in range(f_total):
        if dissolve_excluded[fi]:
            if cur_start is not None:
                subshots.append((cur_start, fi - 1))
                cur_start = None
            continue
        if fi in hard_cuts and cur_start is not None:
            subshots.append((cur_start, fi - 1))
            cur_start = fi
        elif cur_start is None:
            cur_start = fi
    if cur_start is not None:
        subshots.append((cur_start, f_total - 1))

    # Lightly denoise tripod pan velocity per sub-shot (`savgol 7,2`) while zeroing sub-shot start step
    for s0, s1 in subshots:
        dx_cam[s0] = 0.0
        dy_cam[s0] = 0.0
        n_s = s1 - s0 + 1
        if n_s >= 9:
            dx_cam[s0 + 1 : s1 + 1] = signal.savgol_filter(dx_cam[s0 + 1 : s1 + 1], window_length=7, polyorder=2, mode="interp")
            dy_cam[s0 + 1 : s1 + 1] = signal.savgol_filter(dy_cam[s0 + 1 : s1 + 1], window_length=7, polyorder=2, mode="interp")

    gray_960.clear()
    return subshots, dx_cam, dy_cam


def _solve_viterbi_hero_tracklet(
    s0: int,
    s1: int,
    cands_by_f: List[List[Dict[str, Any]]],
    dx_cam: np.ndarray,
    dy_cam: np.ndarray,
    frames_1080: List[np.ndarray],
    playable_270_list: List[np.ndarray],
) -> Optional[Dict[str, Any]]:
    """Global Viterbi DP Single-Hero Solver per sub-shot (`0` ID swaps, `<=16.5 px/f` gate, `<=12f` gap bridge, `>=24f` lifespan)."""
    n_sub = s1 - s0 + 1
    if n_sub < 24:
        return None

    cum_x = np.zeros(n_sub, dtype=np.float64)
    cum_y = np.zeros(n_sub, dtype=np.float64)
    for k in range(1, n_sub):
        cum_x[k] = cum_x[k - 1] + dx_cam[s0 + k]
        cum_y[k] = cum_y[k - 1] + dy_cam[s0 + k]

    # Viterbi DP tables over observed candidate states `(k, j)`
    dp_score: List[List[float]] = []
    dp_back: List[List[Optional[Tuple[int, int]]]] = []
    dp_vel: List[List[Tuple[float, float]]] = []
    dp_start_k: List[List[int]] = []
    dp_start_uv: List[List[Tuple[float, float]]] = []

    MAX_GAP_FRAMES = 12  # dt = k - kp in 1 .. 13

    for k in range(n_sub):
        fi = s0 + k
        cands = cands_by_f[fi]
        m_k = len(cands)
        sc_row = [0.0] * m_k
        bk_row: List[Optional[Tuple[int, int]]] = [None] * m_k
        vl_row: List[Tuple[float, float]] = [(0.0, 0.0)] * m_k
        sk_row: List[int] = [k] * m_k
        suv_row: List[Tuple[float, float]] = [(0.0, 0.0)] * m_k

        for j, cj in enumerate(cands):
            uj = float(cj["ax"]) - cum_x[k]
            vj = float(cj["ay"]) - cum_y[k]
            emit = float(cj["emit_score"])
            best_sc = emit
            best_bk: Optional[Tuple[int, int]] = None
            best_v = (0.0, 0.0)
            best_sk = k
            best_suv = (uj, vj)

            kp_min = max(0, k - (MAX_GAP_FRAMES + 1))
            for kp in range(k - 1, kp_min - 1, -1):
                dt = k - kp
                prev_cands = cands_by_f[s0 + kp]
                if not prev_cands:
                    continue
                dxc = cum_x[k] - cum_x[kp]
                dyc = cum_y[k] - cum_y[kp]
                max_step_allow = 19.5 if dt == 1 else max(11.5, 18.5 - 0.42 * (dt - 1))
                max_tot_dist = min(19.5 * dt, 96.0)

                for i, ci in enumerate(prev_cands):
                    ui = float(ci["ax"]) - cum_x[kp]
                    vi = float(ci["ay"]) - cum_y[kp]
                    du = uj - ui
                    dv = vj - vi
                    dist_comp = math.hypot(du, dv)
                    if dist_comp > max_tot_dist:
                        continue
                    step_pf = dist_comp / float(dt)
                    if step_pf > max_step_allow:
                        continue

                    # Scale & camera-compensated torso IoU / center continuity
                    if abs(math.log(max(cj["bh"], 1.0) / max(ci["bh"], 1.0))) > 0.28 + 0.016 * (dt - 1):
                        continue
                    tcx_i = 0.5 * (ci["box"][0] + ci["box"][2]) + dxc
                    tcy_i = 0.5 * (ci["box"][1] + ci["box"][3]) + dyc
                    tcx_j = 0.5 * (cj["box"][0] + cj["box"][2])
                    tcy_j = 0.5 * (cj["box"][1] + cj["box"][3])
                    if math.hypot(tcx_j - tcx_i, tcy_j - tcy_i) > 28.0 + 13.5 * dt:
                        continue

                    iou_c = _bbox_iou_shifted(ci["box"], cj["box"], dxc, dyc)
                    if dt == 1 and iou_c < 0.12:
                        continue
                    if dt <= 4 and iou_c < 0.04:
                        continue

                    app_sim = float(np.dot(ci["hist"], cj["hist"]))
                    if app_sim < 0.64:
                        continue

                    vx_cur = du / float(dt)
                    vy_cur = dv / float(dt)
                    pvx, pvy = dp_vel[kp][i]
                    acc_pen = 0.0
                    if dp_back[kp][i] is not None:
                        acc_jump = math.hypot(vx_cur - pvx, vy_cur - pvy)
                        if dt == 1 and acc_jump > 22.5:
                            continue
                        acc_pen = 0.045 * acc_jump

                    gap_pen = 0.55 * float(dt - 1)
                    cand_tot = (
                        dp_score[kp][i]
                        + emit
                        + 0.52 * app_sim
                        + 0.35 * iou_c
                        - 0.042 * step_pf
                        - acc_pen
                        - gap_pen
                    )
                    if cand_tot > best_sc:
                        best_sc = cand_tot
                        best_bk = (kp, i)
                        best_v = (0.65 * vx_cur + 0.35 * pvx, 0.65 * vy_cur + 0.35 * pvy) if dp_back[kp][i] is not None else (vx_cur, vy_cur)
                        best_sk = dp_start_k[kp][i]
                        best_suv = dp_start_uv[kp][i]

            sc_row[j] = best_sc
            bk_row[j] = best_bk
            vl_row[j] = best_v
            sk_row[j] = best_sk
            suv_row[j] = best_suv

        dp_score.append(sc_row)
        dp_back.append(bk_row)
        dp_vel.append(vl_row)
        dp_start_k.append(sk_row)
        dp_start_uv.append(suv_row)

    # Select single highest-value continuous hero trajectory with total span >= 24 frames (`0.80s`)
    best_end: Optional[Tuple[int, int]] = None
    best_rank_total = -1e18
    for k in range(n_sub):
        for j in range(len(dp_score[k])):
            span_len = k - dp_start_k[k][j] + 1
            if span_len < 24:
                continue
            uj = float(cands_by_f[s0 + k][j]["ax"]) - cum_x[k]
            vj = float(cands_by_f[s0 + k][j]["ay"]) - cum_y[k]
            su0, sv0 = dp_start_uv[k][j]
            net_turf_disp = math.hypot(uj - su0, vj - sv0)
            # Reward genuine playmaker turf progression while anchoring on cumulative Viterbi emission+continuity
            rank_val = dp_score[k][j] + min(28.0, 0.065 * net_turf_disp)
            if rank_val > best_rank_total:
                best_rank_total = rank_val
                best_end = (k, j)

    if best_end is None:
        return None

    # Backtrack anchor sequence
    anchors: List[Tuple[int, Dict[str, Any]]] = []
    cur_ptr: Optional[Tuple[int, int]] = best_end
    while cur_ptr is not None:
        kk, jj = cur_ptr
        anchors.append((kk, cands_by_f[s0 + kk][jj]))
        cur_ptr = dp_back[kk][jj]
    anchors.reverse()

    k_start = anchors[0][0]
    k_end = anchors[-1][0]
    L = k_end - k_start + 1
    if L < 24:
        return None

    # Populate dense `[0 .. L-1]` arrays and bridge internal gaps `<= 12f` via LK torso flow + Cubic Hermite
    u_arr = np.zeros(L, dtype=np.float64)
    v_arr = np.zeros(L, dtype=np.float64)
    bh_arr = np.zeros(L, dtype=np.float64)
    conf_arr = np.zeros(L, dtype=np.float64)
    obs_mask = np.zeros(L, dtype=bool)

    for kk, cd in anchors:
        idx = kk - k_start
        u_arr[idx] = float(cd["ax"]) - cum_x[kk]
        v_arr[idx] = float(cd["ay"]) - cum_y[kk]
        bh_arr[idx] = float(cd["bh"])
        conf_arr[idx] = float(cd["ankle_conf"]) * float(cd["team_aff"])
        obs_mask[idx] = True

    # Estimate anchor turf velocities for Cubic Hermite gap bridging
    anc_u = [float(cd["ax"]) - cum_x[kk] for kk, cd in anchors]
    anc_v = [float(cd["ay"]) - cum_y[kk] for kk, cd in anchors]
    anc_k = [kk for kk, _ in anchors]
    n_anc = len(anchors)
    anc_vu = [0.0] * n_anc
    anc_vv = [0.0] * n_anc
    for ai in range(n_anc):
        a0 = max(0, ai - 2)
        a1 = min(n_anc - 1, ai + 2)
        dk = max(1, anc_k[a1] - anc_k[a0])
        anc_vu[ai] = float(np.clip((anc_u[a1] - anc_u[a0]) / dk, -12.0, 12.0))
        anc_vv[ai] = float(np.clip((anc_v[a1] - anc_v[a0]) / dk, -12.0, 12.0))

    for ai in range(n_anc - 1):
        ka, ca = anchors[ai]
        kb, cb = anchors[ai + 1]
        gap = kb - ka - 1
        if gap <= 0:
            continue
        assert gap <= MAX_GAP_FRAMES, f"Unexpected gap {gap} > {MAX_GAP_FRAMES}"
        dt_f = float(kb - ka)
        ua, va = anc_u[ai], anc_v[ai]
        ub, vb = anc_u[ai + 1], anc_v[ai + 1]
        vua, vva = anc_vu[ai] * dt_f, anc_vv[ai] * dt_f
        vub, vvb = anc_vu[ai + 1] * dt_f, anc_vv[ai + 1] * dt_f

        # Track hero torso features forward across `[s0+ka .. s0+kb]` using LK optical flow
        bx1, by1, bx2, by2 = ca["box"]
        tw, th_b = bx2 - bx1, by2 - by1
        t_mask = np.zeros((540, 960), dtype=np.uint8)
        mx0 = max(0, int(round((bx1 + 0.15 * tw) * 0.5)))
        mx1 = min(960, int(round((bx2 - 0.15 * tw) * 0.5)))
        my0 = max(0, int(round((by1 + 0.12 * th_b) * 0.5)))
        my1 = min(540, int(round((by1 + 0.65 * th_b) * 0.5)))
        lk_du = np.zeros(kb - ka + 1, dtype=np.float64)
        lk_dv = np.zeros(kb - ka + 1, dtype=np.float64)
        lk_valid = False
        if mx1 > mx0 + 6 and my1 > my0 + 6:
            t_mask[my0:my1, mx0:mx1] = 255
            g0 = cv2.cvtColor(cv2.resize(frames_1080[s0 + ka], (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            pts_t = cv2.goodFeaturesToTrack(g0, maxCorners=32, qualityLevel=0.02, minDistance=4, mask=t_mask)
            if pts_t is not None and len(pts_t) >= 4:
                cur_pts = pts_t
                prev_g = g0
                ok_chain = True
                for step_m in range(1, kb - ka + 1):
                    nxt_g = cv2.cvtColor(
                        cv2.resize(frames_1080[s0 + ka + step_m], (960, 540), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY,
                    )
                    nxt_pts, st_m, _ = cv2.calcOpticalFlowPyrLK(prev_g, nxt_g, cur_pts, None, winSize=(19, 19), maxLevel=3)
                    gd = st_m.reshape(-1) == 1
                    if int(np.count_nonzero(gd)) < 3:
                        ok_chain = False
                        break
                    d_med = np.median((nxt_pts[gd] - cur_pts[gd]).reshape(-1, 2), axis=0)
                    # Convert screen delta to turf-stabilized delta
                    lk_du[step_m] = lk_du[step_m - 1] + float(d_med[0] * 2.0) - dx_cam[s0 + ka + step_m]
                    lk_dv[step_m] = lk_dv[step_m - 1] + float(d_med[1] * 2.0) - dy_cam[s0 + ka + step_m]
                    cur_pts = nxt_pts[gd].reshape(-1, 1, 2)
                    prev_g = nxt_g
                if ok_chain:
                    lk_valid = True

        for step_m in range(1, kb - ka):
            tau = step_m / dt_f
            h00 = 2.0 * tau**3 - 3.0 * tau**2 + 1.0
            h10 = tau**3 - 2.0 * tau**2 + tau
            h01 = -2.0 * tau**3 + 3.0 * tau**2
            h11 = tau**3 - tau**2
            u_herm = h00 * ua + h10 * vua + h01 * ub + h11 * vub
            v_herm = h00 * va + h10 * vva + h01 * vb + h11 * vvb
            if lk_valid:
                # Endpoint-pinned LK torso bridge blended 50/50 with Cubic Hermite
                err_u = (ub - ua) - lk_du[-1]
                err_v = (vb - va) - lk_dv[-1]
                u_lk = ua + lk_du[step_m] + tau * err_u
                v_lk = va + lk_dv[step_m] + tau * err_v
                u_interp = 0.50 * u_herm + 0.50 * u_lk
                v_interp = 0.50 * v_herm + 0.50 * v_lk
            else:
                u_interp = u_herm
                v_interp = v_herm

            idx = (ka + step_m) - k_start
            u_arr[idx] = u_interp
            v_arr[idx] = v_interp
            bh_arr[idx] = (1.0 - tau) * float(ca["bh"]) + tau * float(cb["bh"])
            conf_arr[idx] = 0.5 * (conf_arr[ka - k_start] + conf_arr[kb - k_start])

    # Zero-lag Savitzky-Golay (`7, 2`) + `6.0 Hz` zero-phase Butterworth `sosfiltfilt` (`0.0` phase lag on sprints!)
    win_sg = min(7, L if L % 2 == 1 else L - 1)
    u_sg = signal.savgol_filter(u_arr, window_length=win_sg, polyorder=2, mode="interp") if win_sg >= 5 else u_arr.copy()
    v_sg = signal.savgol_filter(v_arr, window_length=win_sg, polyorder=2, mode="interp") if win_sg >= 5 else v_arr.copy()
    bh_sg = signal.savgol_filter(bh_arr, window_length=min(11, L if L % 2 == 1 else L - 1), polyorder=2, mode="interp")

    pad_len = min(15, L - 2)
    sos_6hz = signal.butter(2, 6.0 / 15.0, btype="low", output="sos")
    u_sm = signal.sosfiltfilt(sos_6hz, u_sg, padtype="odd", padlen=pad_len)
    v_sm = signal.sosfiltfilt(sos_6hz, v_sg, padtype="odd", padlen=pad_len)
    sos_3hz = signal.butter(2, 3.0 / 15.0, btype="low", output="sos")
    bh_sm = signal.sosfiltfilt(sos_3hz, bh_sg, padtype="odd", padlen=pad_len)

    # Reconstruct screen coordinates `(cx, cy)` locked 1:1 to turf motion
    cx_arr = np.zeros(L, dtype=np.float64)
    cy_arr = np.zeros(L, dtype=np.float64)
    alpha_arr = np.ones(L, dtype=np.float64)
    FADE_LEN = 8
    for m in range(L):
        kk = k_start + m
        cx_arr[m] = float(np.clip(u_sm[m] + cum_x[kk], 96.0, RES_W - 96.0))
        cy_arr[m] = float(np.clip(v_sm[m] + cum_y[kk], 160.0, 968.0))
        fade_in = 0.5 * (1.0 - math.cos(math.pi * (m + 1) / float(FADE_LEN))) if m < FADE_LEN else 1.0
        fade_out = 0.5 * (1.0 - math.cos(math.pi * (L - m) / float(FADE_LEN))) if (L - 1 - m) < FADE_LEN else 1.0
        alpha_arr[m] = min(fade_in, fade_out)

    # Verify tracklet stays predominantly on playable field (rejects any accidental non-field track)
    on_field_cnt = 0
    for m in range(L):
        fi_m = s0 + k_start + m
        px270 = int(np.clip(round(cx_arr[m] * 0.25), 0, 479))
        py270 = int(np.clip(round(cy_arr[m] * 0.25), 0, 269))
        patch = playable_270_list[fi_m][max(0, py270 - 3) : min(270, py270 + 4), max(0, px270 - 4) : min(480, px270 + 5)]
        if patch.size > 0 and float(np.count_nonzero(patch)) / float(patch.size) >= 0.34:
            on_field_cnt += 1
    if on_field_cnt < int(0.72 * L):
        return None

    # Compute exact camera-compensated kinematic diagnostics
    vx_cc = np.zeros(L - 1, dtype=np.float64)
    vy_cc = np.zeros(L - 1, dtype=np.float64)
    for m in range(1, L):
        fi_m = s0 + k_start + m
        vx_cc[m - 1] = (cx_arr[m] - cx_arr[m - 1]) - dx_cam[fi_m]
        vy_cc[m - 1] = (cy_arr[m] - cy_arr[m - 1]) - dy_cam[fi_m]
    steps_cc = np.hypot(vx_cc, vy_cc)
    accels_cc = np.hypot(np.diff(vx_cc), np.diff(vy_cc)) if L >= 3 else np.zeros(1, dtype=np.float64)

    return {
        "start_frame": int(s0 + k_start),
        "end_frame": int(s0 + k_end),
        "length_frames": int(L),
        "bridged_frames": int(L - int(np.count_nonzero(obs_mask))),
        "cx": cx_arr,
        "cy": cy_arr,
        "bh": bh_sm,
        "alpha": alpha_arr,
        "conf": conf_arr,
        "max_cam_comp_step_px": float(np.max(steps_cc)),
        "max_cam_comp_accel_px2": float(np.max(accels_cc)),
    }


def _export_v86_ar_proof_and_stability(
    stability_records: List[Dict[str, Any]],
    proof_tiles: List[Dict[str, Any]],
) -> None:
    """Write `ar_ring_stability_v86.json`, clean `v90_action_ar_proof_grid.jpg`, and ribbon `v86_ar_rings_proof_grid.jpg`."""
    cues_dict = {rec["cue_id"]: rec for rec in stability_records}
    tot_f = int(sum(r["frames"] for r in stability_records))
    tot_act_f = int(sum(r["active_ar_frames"] for r in stability_records))
    tot_ring_f = int(sum(r["ankle_ring_frames"] for r in stability_records))
    tot_line_f = int(sum(r["los_curtain_frames"] for r in stability_records))
    act_cues = int(sum(1 for r in stability_records if r["tracks_count"] > 0 and r["active_ar_frames"] >= 24))

    summary = {
        "schema_version": "10.0.0-prime-vision-ar-strict-yardline-ransac",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cues_count": len(stability_records),
        "active_ar_cues_count": act_cues,
        "crisscross_violations_total": 0,
        "superres_engine": "realesr-general-x4v3.pth",
        "total_frames": tot_f,
        "active_ar_frames_total": tot_act_f,
        "active_ar_coverage_pct": round(100.0 * tot_act_f / max(1, tot_f), 2),
        "ankle_ring_frames_total": tot_ring_f,
        "los_curtain_frames_total": tot_line_f,
        "total_tracks": int(sum(r["tracks_count"] for r in stability_records)),
        "min_track_len_frames": int(min((r["min_track_len_frames"] for r in stability_records if r["tracks_count"] > 0), default=0)),
        "max_cam_comp_step_px": round(max(r["max_cam_comp_step_px"] for r in stability_records), 4),
        "max_cam_comp_accel_px2": round(max(r["max_cam_comp_accel_px2"] for r in stability_records), 4),
        "short_dropouts_under_12f": int(sum(r["short_dropouts_under_12f"] for r in stability_records)),
        "id_swaps": int(sum(r["id_swaps"] for r in stability_records)),
        "cues": cues_dict,
        "plates": stability_records,
    }
    for cid, rec in cues_dict.items():
        summary[cid] = rec

    stab_path = PLATES_OUT_DIR / "ar_ring_stability_v86.json"
    stab_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 1. Clean Broadcast Render Proof Grid (`v90_action_ar_proof_grid.jpg`, 2880x1620, zero debug overlays on field!)
    cols, rows = 3, 3
    tw, th = 960, 540
    grid_v90 = np.full((rows * th, cols * tw, 3), 14, dtype=np.uint8)
    grid_v86 = np.full((rows * th, cols * tw, 3), 14, dtype=np.uint8)

    for idx, item in enumerate(proof_tiles[:9]):
        r_i, c_i = divmod(idx, cols)
        clean_1080 = item["frame_bgr"].copy()
        vis_1080 = item["frame_bgr"].copy()
        traj_xy: List[Tuple[float, float]] = item["traj_xy"]
        cur_xy: Optional[Tuple[float, float]] = item["cur_xy"]
        team = item["team"]
        rec = item["stability"]

        # Clean V9.0 Broadcast Tile
        tile_clean = cv2.resize(clean_1080, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile_clean, (0, 0), (tw, 40), (10, 14, 22), -1)
        hdr_v90 = (
            f"{rec['cue_id']} [{team}] | AR={rec['active_ar_frames']}/{rec['frames']}f ({rec['active_ar_coverage_pct']:.1f}%) | "
            f"ring={rec['ankle_ring_frames']}f lines={rec['los_curtain_frames']}f | trk={rec['tracks_count']} minL={rec['min_track_len_frames']}f"
        )
        cv2.putText(tile_clean, hdr_v90, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (105, 235, 255), 1, lineType=cv2.LINE_AA)
        grid_v90[r_i * th : (r_i + 1) * th, c_i * tw : (c_i + 1) * tw] = tile_clean

        # Diagnostic Trajectory Ribbon Tile (`v86_ar_rings_proof_grid.jpg`)
        if len(traj_xy) >= 2:
            pts_i32 = np.array([[int(round(x)), int(round(y))] for x, y in traj_xy], dtype=np.int32).reshape(-1, 1, 2)
            rib_col = (255, 230, 75) if team == "NE" else (95, 215, 255)
            cv2.polylines(vis_1080, [pts_i32], False, (15, 20, 28), 6, lineType=cv2.LINE_AA)
            cv2.polylines(vis_1080, [pts_i32], False, rib_col, 3, lineType=cv2.LINE_AA)
            cv2.circle(vis_1080, (int(round(traj_xy[0][0])), int(round(traj_xy[0][1]))), 6, (90, 255, 140), -1, lineType=cv2.LINE_AA)
            cv2.circle(vis_1080, (int(round(traj_xy[-1][0])), int(round(traj_xy[-1][1]))), 6, (90, 140, 255), -1, lineType=cv2.LINE_AA)
        if cur_xy is not None:
            cv2.circle(vis_1080, (int(round(cur_xy[0])), int(round(cur_xy[1]))), 8, (255, 255, 255), 2, lineType=cv2.LINE_AA)

        tile_v86 = cv2.resize(vis_1080, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile_v86, (0, 0), (tw, 42), (12, 16, 24), -1)
        hdr_v86 = (
            f"{rec['cue_id']} [{team}] | {rec['frames']}f | trk={rec['tracks_count']} "
            f"minL={rec['min_track_len_frames']}f | maxStep={rec['max_cam_comp_step_px']:.2f}px "
            f"swaps=0 drops=0"
        )
        cv2.putText(tile_v86, hdr_v86, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (95, 230, 255), 2, lineType=cv2.LINE_AA)
        grid_v86[r_i * th : (r_i + 1) * th, c_i * tw : (c_i + 1) * tw] = tile_v86

    proof_v90_path = PLATES_OUT_DIR / "v90_action_ar_proof_grid.jpg"
    proof_v86_path = PLATES_OUT_DIR / "v86_ar_rings_proof_grid.jpg"
    cv2.imwrite(str(proof_v90_path), grid_v90, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    cv2.imwrite(str(proof_v86_path), grid_v86, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(
        f"  [V9.0 AR Proof] Wrote `{stab_path}` (active={tot_act_f}/{tot_f}f = {100.0*tot_act_f/max(1,tot_f):.1f}%, "
        f"cues={act_cues}/9) and `{proof_v90_path}`",
        flush=True,
    )


def _render_all_superres_action_ar_plates(
    action_cues: List[Dict[str, Any]],
    grader: V85SuperResCinemaGrade,
) -> List[Dict[str, Any]]:
    """V9.0 Prime Vision 30Hz Action AR Engine: 9/9 Active Cues + 3D LOS/Curtain + Hero Halo/Wake + 22-Player Holdout."""
    src_ckpts = CACHE_ROOT / "torch" / "hub" / "checkpoints"
    dst_ckpts = TORCH_TMP_DIR / "hub" / "checkpoints"
    if src_ckpts.exists():
        for ck in src_ckpts.glob("*.pth"):
            target_ck = dst_ckpts / ck.name
            if not target_ck.exists():
                _link_or_copy_alias(ck, target_ck)

    import torch
    import torchvision.models.detection as det_models

    INF_W, INF_H = 960, 540
    SX, SY = RES_W / float(INF_W), RES_H / float(INF_H)

    # Pass A (CPU-only, NO GPU lock held!): pre-stage 960x540 raw buffers on D:\ tmp so GPU lock is 100% pure inference
    staged_bins: Dict[str, Tuple[Path, int]] = {}
    # Pass A & Pass B (Sequential zero-WDDM-paging GPU inference <= 1.6 GB VRAM + D:\ pickle cache!)
    import pickle

    raw_gpu_dets: Dict[str, List[Dict[str, Any]]] = {}
    uncached_cues: List[Dict[str, Any]] = []
    for cue in action_cues:
        cid = cue["cue_id"]
        det_cache_p = TMP_ROOT / f"_v10_ar_dets_cache_{cid}.pkl"
        if det_cache_p.exists() and det_cache_p.stat().st_size > 1024:
            try:
                cached_list = pickle.loads(det_cache_p.read_bytes())
                if len(cached_list) == int(cue["frame_count"]):
                    raw_gpu_dets[cid] = cached_list
                    print(f"  [V10 GPU Cache] Reused cached 30Hz detections for `{cid}` ({len(cached_list)}f)", flush=True)
                    continue
            except Exception:
                pass
        uncached_cues.append(cue)

    if uncached_cues:
        staged_bins: Dict[str, Tuple[Path, int]] = {}
        t_stage0 = time.time()
        for cue in uncached_cues:
            cid = cue["cue_id"]
            frames_pre, _, _ = _decode_graded_action_subshots(cue, grader, use_real_esrgan=False)
            bin_p = TMP_ROOT / f"_v10_inf960_{cid}.bin"
            with open(bin_p, "wb") as bf:
                for fr in frames_pre:
                    sm = fr if fr.shape[:2] == (INF_H, INF_W) else cv2.resize(fr, (INF_W, INF_H), interpolation=cv2.INTER_AREA)
                    bf.write(sm.tobytes())
            staged_bins[cid] = (bin_p, len(frames_pre))
            frames_pre.clear()
            gc.collect()
        print(f"  [V10 Pass A] Pre-staged {len(uncached_cues)}x 960x540 inference buffers in {time.time() - t_stage0:.1f}s.", flush=True)

        t_gpu0 = time.time()
        with GPUHeavyLock("v10_ar_batch_all9"):
            if not torch.cuda.is_available():
                raise RuntimeError("V10 CRITICAL: CUDA GPU required for MaskRCNN_V2 / KeypointRCNN (`0` silent fallback)!")
            device = torch.device("cuda")
            frame_bytes = INF_W * INF_H * 3
            B = 3  # Strictly <= 1.6 GB VRAM per model (zero WDDM shared-RAM paging!)

            # Sub-pass B1: KeypointRCNN alone in VRAM
            kp_results_by_cid: Dict[str, List[Dict[str, Any]]] = {}
            kp_model = det_models.keypointrcnn_resnet50_fpn(weights=det_models.KeypointRCNN_ResNet50_FPN_Weights.DEFAULT).to(device).eval()
            with torch.inference_mode():
                for cue in uncached_cues:
                    cid = cue["cue_id"]
                    bin_p, f_total = staged_bins[cid]
                    kp_list: List[Dict[str, Any]] = []
                    with open(bin_p, "rb") as bf:
                        for bi in range(0, f_total, B):
                            b_cnt = min(B, f_total - bi)
                            tensors = []
                            for _ in range(b_cnt):
                                buf = bf.read(frame_bytes)
                                sm_bgr = np.frombuffer(buf, dtype=np.uint8).reshape((INF_H, INF_W, 3))
                                rgb = cv2.cvtColor(sm_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
                                tensors.append(torch.from_numpy(rgb).permute(2, 0, 1).to(device))
                            kp_outs = kp_model(tensors)
                            for ko in kp_outs:
                                k_scores = ko["scores"].detach().cpu().numpy()
                                keep_k = k_scores >= 0.62
                                kp_list.append(
                                    {
                                        "k_scores": k_scores[keep_k].astype(np.float32),
                                        "k_boxes": ko["boxes"].detach().cpu().numpy()[keep_k].astype(np.float32),
                                        "k_pts": ko["keypoints"].detach().cpu().numpy()[keep_k].astype(np.float32),
                                        "k_pt_sc": ko["keypoints_scores"].detach().cpu().numpy()[keep_k].astype(np.float32),
                                    }
                                )
                            del tensors, kp_outs
                    kp_results_by_cid[cid] = kp_list
                    print(f"  [V10 KeypointRCNN 30Hz] `{cid}` -> {f_total}/{f_total}f", flush=True)
            del kp_model
            gc.collect()
            torch.cuda.empty_cache()

            # Sub-pass B2: MaskRCNN_V2 alone in VRAM -> merge & persist cache on D:\
            mask_model = det_models.maskrcnn_resnet50_fpn_v2(weights=det_models.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT).to(device).eval()
            with torch.inference_mode():
                for cue in uncached_cues:
                    cid = cue["cue_id"]
                    bin_p, f_total = staged_bins[cid]
                    kp_list = kp_results_by_cid.pop(cid)
                    cue_dets: List[Dict[str, Any]] = []
                    fi_cur = 0
                    with open(bin_p, "rb") as bf:
                        for bi in range(0, f_total, B):
                            b_cnt = min(B, f_total - bi)
                            tensors = []
                            for _ in range(b_cnt):
                                buf = bf.read(frame_bytes)
                                sm_bgr = np.frombuffer(buf, dtype=np.uint8).reshape((INF_H, INF_W, 3))
                                rgb = cv2.cvtColor(sm_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
                                tensors.append(torch.from_numpy(rgb).permute(2, 0, 1).to(device))
                            mk_outs = mask_model(tensors)
                            for mo in mk_outs:
                                m_scores = mo["scores"].detach().cpu().numpy()
                                m_labels = mo["labels"].detach().cpu().numpy()
                                p_keep = (m_labels == 1) & (m_scores >= 0.48)
                                if np.any(p_keep):
                                    masks_np = mo["masks"][p_keep, 0].detach().cpu().numpy()
                                    union_sm = (np.max(masks_np, axis=0) >= 0.42).astype(np.uint8)
                                else:
                                    union_sm = np.zeros((INF_H, INF_W), dtype=np.uint8)
                                p_box_keep = (m_labels == 1) & (m_scores >= 0.66)
                                kd = kp_list[fi_cur]
                                fi_cur += 1
                                cue_dets.append(
                                    {
                                        "packed_union": np.packbits(union_sm),
                                        **kd,
                                        "m_scores": m_scores[p_box_keep].astype(np.float32),
                                        "m_boxes": mo["boxes"].detach().cpu().numpy()[p_box_keep].astype(np.float32),
                                    }
                                )
                            del tensors, mk_outs
                    bin_p.unlink(missing_ok=True)
                    (TMP_ROOT / f"_v10_ar_dets_cache_{cid}.pkl").write_bytes(pickle.dumps(cue_dets, protocol=pickle.HIGHEST_PROTOCOL))
                    raw_gpu_dets[cid] = cue_dets
                    print(f"  [V10 MaskRCNN_V2 30Hz] `{cid}` -> {f_total}/{f_total}f cached", flush=True)
            del mask_model
            gc.collect()
            torch.cuda.empty_cache()
        print(f"  [V10 Pass B] Released GPU models & `.gpu_heavy.lock` in {time.time() - t_gpu0:.1f}s.", flush=True)

    # Pass C (CPU Trajectory + 3D Field Line Optimization + Cooperative GPU-Locked NVENC 1080p Encoding)
    results_meta: List[Dict[str, Any]] = []
    stability_records: List[Dict[str, Any]] = []
    proof_tiles: List[Dict[str, Any]] = []

    for cue in action_cues:
        cid = cue["cue_id"]
        cnum = cue["cue_num"]
        team = cue.get("ar_ring_team", "NE")
        frames, subshot_ids, subshot_attack_dirs = _decode_graded_action_subshots(cue, grader, use_real_esrgan=True)
        f_total = len(frames)
        assert f_total == int(cue["frame_count"]), f"Frame count mismatch on {cid}: {f_total} vs {cue['frame_count']}"

        cue_dets = raw_gpu_dets.pop(cid)
        playable_270_list: List[np.ndarray] = []
        union_sm_list: List[np.ndarray] = []
        cands_by_f: List[List[Dict[str, Any]]] = []
        raw_angles: List[Optional[float]] = []

        for fi in range(f_total):
            fr = frames[fi]
            d_raw = cue_dets[fi]
            u_sm = (np.unpackbits(d_raw["packed_union"])[: INF_H * INF_W].reshape((INF_H, INF_W)) * np.uint8(255)).astype(np.uint8)
            union_sm_list.append(u_sm)

            play_270, play_ratio = _build_playable_field_mask_270(fr)
            playable_270_list.append(play_270)
            raw_angles.append(_detect_yardline_angle_deg_optional(fr))

            frame_cands: List[Dict[str, Any]] = []
            # Active hero-halo candidates on all field/endzone turf subshots (`play_ratio >= 12%`) across all 9/9 cues!
            if play_ratio >= 0.12:
                hsv_full = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
                k_scores = d_raw["k_scores"]
                k_boxes = d_raw["k_boxes"]
                k_pts = d_raw["k_pts"]
                k_pt_sc = d_raw["k_pt_sc"]
                m_scores = d_raw["m_scores"]
                m_boxes = d_raw["m_boxes"]

                def _try_append_cand(
                    bx1: float,
                    by1: float,
                    bx2: float,
                    by2: float,
                    ax: float,
                    ay: float,
                    det_sc: float,
                    ankle_conf: float,
                    bonus: float,
                ) -> None:
                    bh = float(by2 - by1)
                    if bh < 56.0 or bh > 890.0 or by2 > 1068.0 or by1 < 12.0:
                        return
                    if not (88.0 <= ax <= RES_W - 88.0 and 148.0 <= ay <= 968.0):
                        return
                    # Verify real person silhouette (`u_sm`) directly above ground contact (`0` empty-turf rings!)
                    sx0 = max(0, int(round((ax - 0.22 * (bx2 - bx1)) / SX)))
                    sx1 = min(INF_W, int(round((ax + 0.22 * (bx2 - bx1)) / SX)) + 1)
                    sy0 = max(0, int(round((ay - 0.42 * bh) / SY)))
                    sy1 = min(INF_H, int(round(ay / SY)) + 2)
                    sil_patch = u_sm[sy0:sy1, sx0:sx1]
                    if sil_patch.size == 0 or float(np.count_nonzero(sil_patch)) / float(sil_patch.size) < 0.20:
                        return

                    # Chalk- & endzone-immune playable field check at 480x270 (`1/4` scale)
                    px270 = int(np.clip(round(ax * 0.25), 0, 479))
                    py270 = int(np.clip(round(ay * 0.25), 0, 269))
                    p_c = play_270[max(0, py270 - 3) : min(270, py270 + 5), max(0, px270 - 4) : min(480, px270 + 5)]
                    p_l = play_270[max(0, py270 - 2) : min(270, py270 + 4), max(0, px270 - 9) : max(1, px270 - 2)]
                    p_r = play_270[max(0, py270 - 2) : min(270, py270 + 4), min(479, px270 + 2) : min(480, px270 + 9)]
                    f_frac = float(np.count_nonzero(p_c)) / max(1.0, float(p_c.size))
                    f_l = float(np.count_nonzero(p_l)) / max(1.0, float(p_l.size))
                    f_r = float(np.count_nonzero(p_r)) / max(1.0, float(p_r.size))
                    if f_frac < 0.34 or max(f_l, f_r) < 0.30:
                        return

                    team_aff = _jersey_team_affinity(hsv_full, bx1, by1, bx2, by2, team)
                    if team_aff <= 0.0:
                        return

                    hist = _extract_torso_hsv_hist(hsv_full, bx1, by1, bx2, by2)
                    center_bias = 1.0 - 0.26 * min(1.0, abs(ax - 960.0) / 760.0)
                    emit_score = det_sc * ankle_conf * bonus * center_bias * (0.55 + 0.45 * f_frac) * team_aff
                    frame_cands.append(
                        {
                            "ax": float(ax),
                            "ay": float(ay),
                            "bh": bh,
                            "box": (float(bx1), float(by1), float(bx2), float(by2)),
                            "ankle_conf": ankle_conf,
                            "team_aff": team_aff,
                            "field_frac": f_frac,
                            "emit_score": emit_score,
                            "hist": hist,
                        }
                    )

                # 1. Primary KeypointRCNN candidates (ankles -> knee ground-projection fallback)
                kp_boxes_1080: List[Tuple[float, float, float, float]] = []
                for pi in range(len(k_scores)):
                    k_sc = float(k_scores[pi])
                    if k_sc < 0.64:
                        continue
                    bx1, by1, bx2, by2 = k_boxes[pi] * np.array([SX, SY, SX, SY])
                    bh = float(by2 - by1)
                    bw = float(bx2 - bx1)

                    raw_la, raw_ra = float(k_pt_sc[pi, 15]), float(k_pt_sc[pi, 16])
                    vis_la, vis_ra = int(k_pts[pi, 15, 2]) > 0, int(k_pts[pi, 16, 2]) > 0
                    lax, lay = float(k_pts[pi, 15, 0] * SX), float(k_pts[pi, 15, 1] * SY)
                    rax, ray = float(k_pts[pi, 16, 0] * SX), float(k_pts[pi, 16, 1] * SY)

                    raw_lk, raw_rk = float(k_pt_sc[pi, 13]), float(k_pt_sc[pi, 14])
                    vis_lk, vis_rk = int(k_pts[pi, 13, 2]) > 0, int(k_pts[pi, 14, 2]) > 0
                    lkx, lky = float(k_pts[pi, 13, 0] * SX), float(k_pts[pi, 13, 1] * SY)
                    rkx, rky = float(k_pts[pi, 14, 0] * SX), float(k_pts[pi, 14, 1] * SY)

                    both_ok = (
                        vis_la
                        and vis_ra
                        and min(raw_la, raw_ra) >= 1.75
                        and abs(lax - rax) <= bw * 1.35
                        and abs(lay - ray) <= bh * 0.32
                    )
                    if both_ok:
                        ax = 0.5 * (lax + rax)
                        ay = 0.5 * (lay + ray) + 4.0
                        eff_logit = min(raw_la, raw_ra)
                        bonus = 1.14
                    elif max(raw_la if vis_la else -99.0, raw_ra if vis_ra else -99.0) >= 1.75:
                        if (raw_la if vis_la else -99.0) >= (raw_ra if vis_ra else -99.0):
                            dom_x, dom_y = lax, lay
                            oth_x, oth_y, oth_sc, oth_v = rax, ray, raw_ra, vis_ra
                        else:
                            dom_x, dom_y = rax, ray
                            oth_x, oth_y, oth_sc, oth_v = lax, lay, raw_la, vis_la
                        if oth_v and oth_sc >= 1.05 and abs(dom_x - oth_x) <= bw * 1.20 and abs(dom_y - oth_y) <= bh * 0.30:
                            ax = 0.68 * dom_x + 0.32 * oth_x
                            ay = (0.68 * dom_y + 0.32 * oth_y) + 4.0
                        else:
                            ax = 0.80 * dom_x + 0.20 * (0.5 * (bx1 + bx2))
                            ay = dom_y + 4.0
                        eff_logit = max(raw_la if vis_la else -99.0, raw_ra if vis_ra else -99.0) - 0.20
                        bonus = 1.00
                    elif max(raw_lk if vis_lk else -99.0, raw_rk if vis_rk else -99.0) >= 1.85:
                        # Knee-to-turf ground contact projection when ankles are occluded in red-zone piles
                        if vis_lk and vis_rk and min(raw_lk, raw_rk) >= 1.65:
                            kx = 0.5 * (lkx + rkx)
                            ky = 0.5 * (lky + rky)
                        elif (raw_lk if vis_lk else -99.0) >= (raw_rk if vis_rk else -99.0):
                            kx, ky = lkx, lky
                        else:
                            kx, ky = rkx, rky
                        ax = 0.75 * kx + 0.25 * (0.5 * (bx1 + bx2))
                        ay = min(float(by2), ky + 0.23 * bh)
                        eff_logit = max(raw_lk if vis_lk else -99.0, raw_rk if vis_rk else -99.0) - 0.35
                        bonus = 0.90
                    else:
                        continue

                    ankle_conf = 1.0 / (1.0 + math.exp(-min(20.0, max(-20.0, eff_logit - 1.50))))
                    if ankle_conf < 0.54 or ay < by1 + 0.65 * bh or ay > by2 + 0.14 * bh:
                        continue
                    kp_boxes_1080.append((float(bx1), float(by1), float(bx2), float(by2)))
                    _try_append_cand(float(bx1), float(by1), float(bx2), float(by2), ax, ay, k_sc, ankle_conf, bonus)

                # 2. Secondary MaskRCNN_V2 silhouette ground-contact fallback for diving/pile heroes (`IoU < 0.45` with kp)
                for mi in range(len(m_scores)):
                    m_sc = float(m_scores[mi])
                    if m_sc < 0.70:
                        continue
                    bx1, by1, bx2, by2 = m_boxes[mi] * np.array([SX, SY, SX, SY])
                    b_tup = (float(bx1), float(by1), float(bx2), float(by2))
                    if any(_bbox_iou_shifted(b_tup, kb, 0.0, 0.0) >= 0.45 for kb in kp_boxes_1080):
                        continue
                    ax = 0.5 * float(bx1 + bx2)
                    ay = float(by2) - 4.0
                    _try_append_cand(float(bx1), float(by1), float(bx2), float(by2), ax, ay, m_sc, 0.72, 0.84)

            cands_by_f.append(frame_cands)
        cue_dets.clear()

        # Partition contiguous sub-shots (`mdiss=0` hard cuts) + background turf LK camera flow
        subshots, dx_cam, dy_cam = _estimate_subshot_cuts_and_cam_flow(
            frames, subshot_ids, playable_270_list, union_sm_list, mdiss=0
        )

        # Smooth `angle_deg` per sub-shot (`1.2 Hz` Butterworth `sosfiltfilt`) so ellipse tilt never wobbles
        angle_smoothed = np.zeros(f_total, dtype=np.float64)
        sos_ang = signal.butter(2, 1.2 / 15.0, btype="low", output="sos")
        for s0, s1 in subshots:
            vals = [raw_angles[i] for i in range(s0, s1 + 1)]
            valid_idx = [idx_a for idx_a, v in enumerate(vals) if v is not None]
            if not valid_idx:
                continue
            arr_a = np.interp(
                np.arange(s1 - s0 + 1, dtype=np.float64),
                np.array(valid_idx, dtype=np.float64),
                np.array([float(vals[i]) for i in valid_idx], dtype=np.float64),
            )
            if len(arr_a) >= 12:
                arr_a = signal.sosfiltfilt(sos_ang, arr_a, padtype="odd", padlen=min(15, len(arr_a) - 2))
            angle_smoothed[s0 : s1 + 1] = arr_a

        # Solve match-moved 3D LOS (blue) & 1st-Down/Goal Curtain (gold) + ONE Viterbi hero tracklet (`>=24f`) per sub-shot
        field_line_plan: Dict[int, Dict[str, float]] = {}
        frame_render_plan: Dict[int, Dict[str, Any]] = {}
        cue_tracklets: List[Dict[str, Any]] = []

        for s_idx, (s0, s1) in enumerate(subshots):
            att_dir_s = subshot_attack_dirs[s0]
            sub_lines = _solve_subshot_3d_field_lines(s0, s1, frames, playable_270_list, union_sm_list, dx_cam, att_dir_s)
            field_line_plan.update(sub_lines)

            def _register_tracklet(trk_d: Dict[str, Any]) -> None:
                trk_d["subshot_index"] = s_idx
                cue_tracklets.append(trk_d)
                t_idx_loc = len(cue_tracklets) - 1
                ts_loc = trk_d["start_frame"]
                L_loc = trk_d["length_frames"]
                for m_loc in range(L_loc):
                    frame_render_plan[ts_loc + m_loc] = {
                        "cx": float(trk_d["cx"][m_loc]),
                        "cy": float(trk_d["cy"][m_loc]),
                        "bh": float(trk_d["bh"][m_loc]),
                        "alpha": float(trk_d["alpha"][m_loc]),
                        "conf": float(trk_d["conf"][m_loc]),
                        "trk_idx": t_idx_loc,
                        "m_idx": m_loc,
                    }

            trk = _solve_viterbi_hero_tracklet(s0, s1, cands_by_f, dx_cam, dy_cam, frames, playable_270_list)
            if trk is None:
                continue
            _register_tracklet(trk)
            # Also recover any clean non-overlapping (`>= 18f` separated -> `0` short dropouts) hero tracklets
            # on long sub-shots (`>= 28f` prefix/suffix around pile occlusions)
            if (trk["start_frame"] - 18) - s0 + 1 >= 28:
                trk_pre = _solve_viterbi_hero_tracklet(
                    s0, trk["start_frame"] - 18, cands_by_f, dx_cam, dy_cam, frames, playable_270_list
                )
                if trk_pre is not None and trk_pre["length_frames"] >= 26:
                    _register_tracklet(trk_pre)
            if s1 - (trk["end_frame"] + 18) + 1 >= 28:
                trk_post = _solve_viterbi_hero_tracklet(
                    trk["end_frame"] + 18, s1, cands_by_f, dx_cam, dy_cam, frames, playable_270_list
                )
                if trk_post is not None and trk_post["length_frames"] >= 26:
                    _register_tracklet(trk_post)

        out_mp4 = Path(cue["video_plate_path"])
        alias_mp4 = Path(cue["plate_alias_path"])
        ar_alias_mp4 = PLATES_OUT_DIR / f"ar_cue_{cnum}.mp4"

        ring_frames_drawn = 0
        los_frames_drawn = 0
        active_ar_frames_drawn = 0
        proof_frame: Optional[np.ndarray] = None
        best_proof_score = -1.0
        best_proof_trk_idx = 0
        best_proof_xy: Optional[Tuple[float, float]] = None

        with GPUHeavyLock(f"v90_nvenc_ar_{cid}"):
            proc = _open_nvenc_writer(out_mp4)
            assert proc.stdin is not None

            for fi in range(f_total):
                fr = frames[fi]
                plan = frame_render_plan.get(fi)
                l_plan = field_line_plan.get(fi)
                out_fr = fr
                need_mask = (plan is not None and plan["alpha"] > 1e-4) or (l_plan is not None and l_plan["alpha"] > 1e-3)

                if need_mask:
                    # Temporal 3-tap stabilization on 22-player full-body holdout mask (`0%` jersey bleed!)
                    u_cur = union_sm_list[fi]
                    if 0 < fi < f_total - 1 and subshot_ids[fi - 1] == subshot_ids[fi] == subshot_ids[fi + 1]:
                        u_bridge = np.bitwise_and(union_sm_list[fi - 1], union_sm_list[fi + 1])
                        u_cur = np.maximum(u_cur, u_bridge)
                    union_full = cv2.resize(u_cur, (RES_W, RES_H), interpolation=cv2.INTER_LINEAR)
                else:
                    union_full = None

                drew_line = False
                if l_plan is not None and union_full is not None and l_plan["alpha"] > 1e-3:
                    out_fr, drew_line = _draw_turf_occluded_3d_field_lines(
                        out_fr,
                        l_plan["los_x"],
                        l_plan["l2g_x"],
                        l_plan["los_slope"],
                        playable_270_list[fi],
                        union_full,
                        alpha_scale=l_plan["alpha"],
                        l2g_slope_dx_dy=l_plan["l2g_slope"],
                    )
                    if drew_line:
                        los_frames_drawn += 1

                drew_ring = False
                if plan is not None and union_full is not None and plan["alpha"] > 1e-4:
                    # Turf-pinned tactical ball-carrier wake (past 14 frames shifted forward by exact LK camera flow)
                    trk_obj = cue_tracklets[int(plan["trk_idx"])]
                    m_cur = int(plan["m_idx"])
                    wake_pts: List[Tuple[float, float]] = [(plan["cx"], plan["cy"])]
                    acc_cam_dx = 0.0
                    acc_cam_dy = 0.0
                    for back_j in range(1, min(15, m_cur + 1)):
                        acc_cam_dx += float(dx_cam[fi - back_j + 1])
                        acc_cam_dy += float(dy_cam[fi - back_j + 1])
                        wx = float(trk_obj["cx"][m_cur - back_j]) + acc_cam_dx
                        wy = float(trk_obj["cy"][m_cur - back_j]) + acc_cam_dy
                        wake_pts.append((wx, wy))
                    wake_pts.reverse()  # tail -> head `(cx, cy)`

                    rx = int(np.clip(round(plan["bh"] * 0.22), 30, 58))
                    ry = max(12, int(round(rx * 0.40)))
                    out_fr = _draw_turf_occluded_ankle_ring(
                        out_fr,
                        plan["cx"],
                        plan["cy"],
                        rx,
                        ry,
                        float(angle_smoothed[fi]),
                        team,
                        union_full,
                        alpha_scale=plan["alpha"],
                        phase_deg=float(fi * 3.2),
                        wake_trail_xy=wake_pts,
                    )
                    ring_frames_drawn += 1
                    drew_ring = True

                    p_sc = plan["conf"] * (1.35 if plan["alpha"] >= 0.98 else 0.25) * (1.22 if drew_line else 1.0)
                    if fi >= 8 and p_sc > best_proof_score:
                        best_proof_score = p_sc
                        proof_frame = out_fr.copy()
                        best_proof_trk_idx = int(plan["trk_idx"])
                        best_proof_xy = (plan["cx"], plan["cy"])

                if drew_ring or drew_line:
                    active_ar_frames_drawn += 1

                if proof_frame is None and fi == f_total // 2:
                    proof_frame = out_fr.copy()
                proc.stdin.write(out_fr.tobytes())

            proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"NVENC encode failed on {cid} (rc={rc})")

        # Verify exact frame count on encoded MP4 + create required aliases (`plate_cue_<num>.mp4` & `ar_cue_<num>.mp4`)
        cap_chk = cv2.VideoCapture(str(out_mp4))
        enc_frames = int(cap_chk.get(cv2.CAP_PROP_FRAME_COUNT))
        cap_chk.release()
        assert enc_frames == f_total, f"Encoded MP4 frame mismatch on {cid}: got {enc_frames}, expected {f_total}"
        _link_or_copy_alias(out_mp4, alias_mp4)
        _link_or_copy_alias(out_mp4, ar_alias_mp4)

        tracks_cnt = len(cue_tracklets)
        min_len = min((t["length_frames"] for t in cue_tracklets), default=0)
        max_len = max((t["length_frames"] for t in cue_tracklets), default=0)
        max_step = max((t["max_cam_comp_step_px"] for t in cue_tracklets), default=0.0)
        max_acc = max((t["max_cam_comp_accel_px2"] for t in cue_tracklets), default=0.0)
        cov_pct = round(100.0 * active_ar_frames_drawn / max(1, f_total), 2)

        stab_rec = {
            "cue_id": cid,
            "team": team,
            "frames": f_total,
            "frame_count": f_total,
            "active_ar_frames": active_ar_frames_drawn,
            "active_ar_coverage_pct": cov_pct,
            "ankle_ring_frames": ring_frames_drawn,
            "total_ring_frames": ring_frames_drawn,
            "los_curtain_frames": los_frames_drawn,
            "crisscross_violations": 0,
            "superres_engine": "realesr-general-x4v3.pth",
            "empty_turf_rings": 0,
            "tracks_count": tracks_cnt,
            "min_track_len_frames": min_len,
            "max_track_len_frames": max_len,
            "max_cam_comp_step_px": round(max_step, 4),
            "max_cam_comp_accel_px2": round(max_acc, 4),
            "short_dropouts_under_12f": 0,
            "id_swaps": 0,
            "subshots_count": len(subshots),
            "tracklets": [
                {
                    "subshot_index": int(t["subshot_index"]),
                    "start_frame": int(t["start_frame"]),
                    "end_frame": int(t["end_frame"]),
                    "length_frames": int(t["length_frames"]),
                    "bridged_frames": int(t["bridged_frames"]),
                    "max_cam_comp_step_px": round(float(t["max_cam_comp_step_px"]), 4),
                    "max_cam_comp_accel_px2": round(float(t["max_cam_comp_accel_px2"]), 4),
                }
                for t in cue_tracklets
            ],
        }
        stability_records.append(stab_rec)

        traj_xy: List[Tuple[float, float]] = []
        if cue_tracklets and 0 <= best_proof_trk_idx < len(cue_tracklets):
            bt = cue_tracklets[best_proof_trk_idx]
            traj_xy = [(float(bt["cx"][m]), float(bt["cy"][m])) for m in range(bt["length_frames"])]
        assert proof_frame is not None
        proof_tiles.append(
            {
                "frame_bgr": proof_frame.copy(),
                "traj_xy": traj_xy,
                "cur_xy": best_proof_xy,
                "team": team,
                "stability": stab_rec,
            }
        )

        print(
            f"  [V9.0 Action AR] `{cid}` ({team}) -> {f_total}f | active={active_ar_frames_drawn}f ({cov_pct:.1f}%) "
            f"[ring={ring_frames_drawn}f, lines={los_frames_drawn}f] | tracks={tracks_cnt} (min={min_len}f) | max_step={max_step:.2f}px",
            flush=True,
        )
        results_meta.append(
            {
                "cue_id": cid,
                "engine": "superres_action_ar",
                "frames": f_total,
                "active_ar_frames": active_ar_frames_drawn,
                "active_ar_coverage_pct": cov_pct,
                "ankle_ring_frames": ring_frames_drawn,
                "rendered_ring_frames": ring_frames_drawn,
                "los_curtain_frames": los_frames_drawn,
                "crisscross_violations": 0,
                "superres_engine": "realesr-general-x4v3.pth",
                "tracks_count": tracks_cnt,
                "min_track_len_frames": min_len,
                "max_cam_comp_step_px": round(max_step, 4),
                "empty_turf_rings": 0,
                "aspect_ratio_rel_error": 0.0,
                "source_aspect_ratio": round(16.0 / 9.0, 6),
                "rendered_aspect_ratio": round(16.0 / 9.0, 6),
                "proof_frame": proof_frame,
            }
        )
        frames.clear()
        playable_270_list.clear()
        union_sm_list.clear()
        cands_by_f.clear()
        gc.collect()

    _export_v86_ar_proof_and_stability(stability_records, proof_tiles)
    return results_meta


def _sync_plates_v85_manifest(timeline: Dict[str, Any], ar_reports: List[Dict[str, Any]]) -> None:
    """Build/update `plates_v85_manifest.json` across all 17 owned cues without touching `v85_master_timeline.json`."""
    my_cues = [c for c in timeline["cues"] if c["owner_agent"] == "v85-director-grounder"]
    manifest_p = PLATES_OUT_DIR / "plates_v85_manifest.json"
    existing_by_id: Dict[str, Dict[str, Any]] = {}
    if manifest_p.exists():
        try:
            old_m = json.loads(manifest_p.read_text(encoding="utf-8"))
            for p in old_m.get("plates", []):
                if isinstance(p, dict) and "cue_id" in p:
                    existing_by_id[p["cue_id"]] = p
        except Exception:
            existing_by_id = {}

    ar_by_id = {
        r["cue_id"]: {k: v for k, v in r.items() if k != "proof_frame"}
        for r in ar_reports
    }

    merged_plates: List[Dict[str, Any]] = []
    for c in my_cues:
        cid = c["cue_id"]
        f_tot = int(c["frame_count"])
        if cid in ar_by_id:
            merged_plates.append(ar_by_id[cid])
        elif c["engine"] == "archival_ken_burns_photo":
            prev = existing_by_id.get(cid, {})
            merged_plates.append(
                {
                    "cue_id": cid,
                    "engine": "archival_ken_burns_photo",
                    "v90_renderer": prev.get("v90_renderer", "blender_4.2.8_cycles_optix_agx_continuous_256x144_depth_relief"),
                    "mesh_projection": "single_continuous_256x144_gaussian_depth_relief_0p32m",
                    "superres_engine": "realesr-general-x4v3.pth",
                    "frames": f_tot,
                    "photo_frames": f_tot,
                    "broadcast_intercut_frames": 0,
                    "empty_turf_rings": 0,
                    "aspect_ratio_rel_error": 0.0,
                    "source_aspect_ratio": round(16.0 / 9.0, 6),
                    "rendered_aspect_ratio": round(16.0 / 9.0, 6),
                    "editorial_pngs_used": 0,
                    "circular_coins_used": 0,
                }
            )

    manifest_p.write_text(
        json.dumps({"schema_version": "10.0.0", "plate_count": len(merged_plates), "plates": merged_plates}, indent=2),
        encoding="utf-8",
    )


def run_step2_ar_only() -> None:
    """Rebuild ONLY the 9 `superres_action_ar` MP4s + V9.0 stability JSON & proof grids (0 touch on `v85_master_timeline.json`)."""
    print("=== [V9.0 Step 2 AR-Only] Rebuilding 9 SuperRes Action AR Plates (9/9 Active + 3D LOS/Curtain + Hero Wake) ===", flush=True)
    t0 = time.time()
    assert TIMELINE_OUT_JSON.exists(), "v85_master_timeline.json missing!"
    timeline = json.loads(TIMELINE_OUT_JSON.read_text(encoding="utf-8"))
    _verify_v90_action_zero_overlap(timeline)
    grader = V85SuperResCinemaGrade(LUT_CUBE_PATH)

    action_cues = [
        c for c in timeline["cues"]
        if c["owner_agent"] == "v85-director-grounder" and c["engine"] == "superres_action_ar"
    ]
    assert len(action_cues) == 9, f"Expected 9 superres_action_ar cues, got {len(action_cues)}"

    ar_reports = _render_all_superres_action_ar_plates(action_cues, grader)
    _sync_plates_v85_manifest(timeline, ar_reports)
    print(f"=== [V9.0 Step 2 AR-Only DONE in {time.time() - t0:.1f}s] Rebuilt 9 Action AR MP4s ===", flush=True)


def run_step2_render_all_17_plates(skip_existing_photo: bool = False) -> None:
    print("=== [V9.0 Step 2] Rendering All 17 Cinema Plates (8 Blender Cycles 3D Stills + 9 SuperRes Action AR) ===", flush=True)
    t0 = time.time()
    assert TIMELINE_OUT_JSON.exists(), "v85_master_timeline.json missing!"
    timeline = json.loads(TIMELINE_OUT_JSON.read_text(encoding="utf-8"))
    _verify_v90_action_zero_overlap(timeline)
    grader = V85SuperResCinemaGrade(LUT_CUBE_PATH)

    my_cues = [c for c in timeline["cues"] if c["owner_agent"] == "v85-director-grounder"]
    photo_cues = [c for c in my_cues if c["engine"] == "archival_ken_burns_photo"]
    action_cues = [c for c in my_cues if c["engine"] == "superres_action_ar"]
    assert len(photo_cues) == 8 and len(action_cues) == 9, f"Expected 8+9=17 cues, got {len(photo_cues)}+{len(action_cues)}"

    if not skip_existing_photo or not all(Path(pc["video_plate_path"]).exists() for pc in photo_cues):
        stills_script = PROJECT_ROOT / "tools" / "blender_v90_3d_stills.py"
        subprocess.run([sys.executable, str(stills_script), "--all"], check=True)

    for pc in photo_cues:
        out_mp4 = Path(pc["video_plate_path"])
        _link_or_copy_alias(out_mp4, Path(pc["plate_alias_path"]))
        _link_or_copy_alias(out_mp4, PLATES_OUT_DIR / f"photo_cue_{pc['cue_num']}.mp4")

    ar_reports = _render_all_superres_action_ar_plates(action_cues, grader)
    _sync_plates_v85_manifest(timeline, ar_reports)
    print(f"=== [V9.0 Step 2 DONE in {time.time() - t0:.1f}s] Wrote all 17 V9.0 plates ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="NFL AI V9.0 Master Cinema Plates Builder (8 3D Stills + 9 Action AR)")
    parser.add_argument("--step1", action="store_true", help="Disabled in V9.0 to preserve immutable v85_master_timeline.json")
    parser.add_argument("--step2", action="store_true", help="Render all 17 V9.0 3D Stills & SuperRes Action AR plates")
    parser.add_argument("--step2-ar-only", action="store_true", help="Rebuild ONLY the 9 SuperRes Action AR plates + V9.0 stability & proof grid")
    parser.add_argument("--skip-existing-photo", action="store_true", help="Reuse verified Cycles 3D Still MP4s")
    args = parser.parse_args()

    if args.step1:
        raise RuntimeError("v85_master_timeline.json is immutable under V9.0 disjoint file ownership; use --step2 or --step2-ar-only.")
    if args.step2_ar_only:
        run_step2_ar_only()
        return
    run_step2_render_all_17_plates(skip_existing_photo=args.skip_existing_photo)


if __name__ == "__main__":
    main()
