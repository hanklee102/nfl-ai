#!/usr/bin/env python3
"""Phase 19 V7.8 9-Minute (`540.0s`) Super Bowl LI Mini-Documentary Script & Pure-VI Gemini TTS Builder.

Owned exclusively by `pilot-script-tts-v78`:
  - `D:\\NFL AI\\tools\\build_v78_pilot_tts.py`
  - `D:\\NFL AI\\cache\\v78_pilot_9min\\pilot_script_9min.json`
  - `D:\\NFL AI\\cache\\v78_pilot_9min\\tts\\pilot_cue_001.wav` .. `pilot_cue_030.wav`
  - `D:\\NFL AI\\cache\\v78_pilot_9min\\tts\\tts_pilot_manifest.json`

Invariants enforced:
  1. Strict `D:\\` containment (`0` bytes leaked to `C:\\`), never touches `D:\\NFL AI\\cache\\tts\\`,
     `src/*`, `output/*`, or read-only `D:\\NFL AI\\cache\\v75_voice_gemini\\`.
  2. Complete 5-Act, 30-cue, `540.0s` (`0.0s .. 540.0s` contiguous) Super Bowl LI V7.8 Mini-Documentary:
       - Act 1 (`0.0s..54.0s`, 3 cues, `bgm_mood="despair"`, `spoiler_tier="pre_game"`): Cold Open `28-3` / `99,8%` -> `0-0` Houston reset.
       - Act 2 (`54.0s..183.0s`, 7 cues, `bgm_mood="suspense"`, `spoiler_tier="in_game"`): Q4 `8:31` Shanahan gamble, Coleman->Freeman causal seed, `pilot_cue_006` (`15.0s` V7.5 cinema splice assembled from verified Phase 17 `seg1_48k.wav` + `seg2_48k.wav` + `seg3_48k.wav` with `max_abs == 0.0` across `[9.740s..11.680s]` Golden Breath), Branch recovery, Mitchell chain-mover, Amendola 6-yd score, White direct-snap 2-point conversion (`20-28`).
       - Act 3 (`183.0s..297.0s`, 6 cues, `bgm_mood="comeback"`, `spoiler_tier="in_game"`): Freeman burst, Julio Jones sideline toe-tap (`NE 22`), Belichick zero-panic stand, Trey Flowers 12-yd loss (`2.700s` Golden Breath), Jake Matthews holding penalty, punt to `NE 9` (`3:30` left).
       - Act 4 (`297.0s..423.0s`, 7 cues, `bgm_mood="climax"`, `spoiler_tier="in_game"`): 91-yd drive opening, Julian Edelman miracle catch (`2.800s` Golden Breath), booth review uphold, Amendola/White march to `ATL 1`, White 1-yd score, Amendola 2-point perimeter pass tying `28-28`, historic first extra period.
       - Act 5 (`423.0s..540.0s`, 7 cues, `bgm_mood="celebration"`): Extra-period coin flip (`"mặt ngửa"`), Brady surgical march, pass interference at goal line (`ATL 2`), 93rd play setup, James White walk-off championship score `34-28` (`2.800s` Golden Breath; up to here `spoiler_tier="in_game"`), then `spoiler_tier="post_game"` for `win_prob_miracle_998` (`99,8% -> 100%`) and `93 vs 46` plays / `466` yards 5th Vince Lombardi legacy.
  3. 100% Pure Idiomatic Vietnamese NFL Prose (`0` `NFLVietnameseGlossaryGuard` violations, `0` raw English NFL jargon, `0` `BANNED_FRANKEN_PHONETICS`, `0` English prompt prefixes, `0.0 st` PitchShift, `1.00x` natural speed).
  4. 29 brand-new live `google.genai` TTS takes (`models/gemini-3.8-flash-tts` primary with official Gemini TTS failover, `allow_fallback=False`, `language_code="vi-VN"`, `voice_name="Fenrir"`), standardized to `48,000 Hz` mono `PCM_24` via studio vocal pre-chain (`-17.5 LUFS` Act-aware, inter-cue LUFS std `< 0.35 LU`).
  5. Mandatory `FasterWhisper` (`small`, CPU `int8`, `download_root="D:/NFL AI/cache/whisper"`) audit across all 30 WAVs (`language == "vi"`, `0` English hallucinations).
"""

from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime, timezone
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
import unicodedata
import wave
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

sys.dont_write_bytecode = True

# ==============================================================================
# STRICT D:\ CONTAINMENT (0 BYTES ON C:\)
# ==============================================================================
PROJECT_ROOT = Path(r"D:\NFL AI")
PILOT_DIR = PROJECT_ROOT / "cache" / "v78_pilot_9min"
TTS_OUT_DIR = PILOT_DIR / "tts"
RAW_TAKES_DIR = TTS_OUT_DIR / "_raw_takes"
WORKER_TEMP_DIR = PROJECT_ROOT / "cache" / "temp"
WHISPER_CACHE_DIR = PROJECT_ROOT / "cache" / "whisper"
HF_CACHE_DIR = PROJECT_ROOT / "cache" / "hf_home"
TORCH_CACHE_DIR = PROJECT_ROOT / "cache" / "torch_home"
XDG_CACHE_DIR = PROJECT_ROOT / "cache" / "xdg_cache"
V75_READONLY_DIR = PROJECT_ROOT / "cache" / "v75_voice_gemini"

for _d in (
    PILOT_DIR,
    TTS_OUT_DIR,
    RAW_TAKES_DIR,
    WORKER_TEMP_DIR,
    WHISPER_CACHE_DIR,
    HF_CACHE_DIR,
    TORCH_CACHE_DIR,
    XDG_CACHE_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(WORKER_TEMP_DIR)
os.environ["TMP"] = str(WORKER_TEMP_DIR)
os.environ["TMPDIR"] = str(WORKER_TEMP_DIR)
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)
os.environ["XDG_CACHE_HOME"] = str(XDG_CACHE_DIR)
os.environ["SAM2_BUILD_CUDA"] = "0"
tempfile.tempdir = str(WORKER_TEMP_DIR)

VENDOR_PKGS = PROJECT_ROOT / "vendor_pkgs"
if str(VENDOR_PKGS) in sys.path:
    sys.path.remove(str(VENDOR_PKGS))
sys.path.insert(0, str(VENDOR_PKGS))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(1, str(PROJECT_ROOT))

import numpy as np
from pedalboard import Compressor, HighpassFilter, PeakFilter, Pedalboard
import pyloudnorm as pyln
import scipy.signal as signal
import soundfile as sf

from google import genai
from google.genai import types

from faster_whisper import WhisperModel
from src.api_key_manager import GoogleKeyPoolManager, load_keys_from_env, mask_api_key
from src.storyline_arsenal_v8 import NFLVietnameseGlossaryGuard, ValidatedSceneNarration
import src.tts_generator as _tts_gen_mod

BANNED_FRANKEN_PHONETICS: Tuple[str, ...] = tuple(
    getattr(
        _tts_gen_mod,
        "BANNED_FRANKEN_PHONETICS",
        (
            "xnáp",
            "Hai-tao-ơ",
            "Hai tao ơ",
            "Đôn-tây",
            "lai-bách-cơ",
            "Bi-gáp",
            "Ây-gáp",
            "Xi-gáp",
            "En-A-Gi",
            "phăm-bồ",
            "Qua-tơ-bách",
            "Xen-tơ",
            "Rai Tắc-cồ",
            "Rai Gác",
            "Xờ-tríp",
            "tắt-đao",
            "oai ri-xi-vơ",
            "răn-ninh bách",
        ),
    )
)

TARGET_SR = 48000
RAW_GEMINI_SR = 24000
CANONICAL_VOICE = "Fenrir"
CANONICAL_LANGUAGE_CODE = "vi-VN"
GEMINI_TTS_MODEL_CASCADE: Tuple[str, ...] = (
    "models/gemini-3.8-flash-tts",
    "models/gemini-3.8-flash-lite-tts",
    "models/gemini-2.5-flash-preview-tts",
    "models/gemini-3.1-flash-tts-preview",
)

# Subtle Act-aware LUFS targets around -17.5 LUFS (keeps inter-cue std < 0.12 LU << 0.35 LU)
ACT_VOCAL_LUFS_TARGETS: Dict[int, float] = {
    1: -17.62,  # Act 1: Despair -> solemn intimacy
    2: -17.54,  # Act 2: Suspense -> rising tension
    3: -17.48,  # Act 3: Comeback -> defiant momentum
    4: -17.40,  # Act 4: Climax -> urgent peak clarity
    5: -17.46,  # Act 5: Celebration -> triumphant warmth
}

# Approved apostrophe-clean proper name tokens (human names, team names, host city)
ALLOWED_PROPER_NAME_TOKENS: Set[str] = {
    "donta",
    "hightower",
    "tom",
    "brady",
    "matt",
    "ryan",
    "julian",
    "edelman",
    "james",
    "white",
    "trey",
    "flowers",
    "julio",
    "jones",
    "danny",
    "amendola",
    "kyle",
    "shanahan",
    "bill",
    "belichick",
    "alan",
    "branch",
    "devonta",
    "freeman",
    "tevin",
    "coleman",
    "malcolm",
    "mitchell",
    "chris",
    "hogan",
    "martellus",
    "bennett",
    "matthew",
    "slater",
    "robert",
    "alford",
    "jake",
    "matthews",
    "carl",
    "cheffers",
    "dan",
    "quinn",
    "alex",
    "mack",
    "eric",
    "rowe",
    "vince",
    "lombardi",
    "new",
    "england",
    "patriots",
    "atlanta",
    "falcons",
    "houston",
}

BANNED_RAW_ENGLISH_JARGON: Set[str] = {
    "linebacker",
    "linebackers",
    "quarterback",
    "quarterbacks",
    "running",
    "back",
    "wide",
    "receiver",
    "receivers",
    "slot",
    "tight",
    "cornerback",
    "cornerbacks",
    "safety",
    "safeties",
    "center",
    "tackle",
    "tackles",
    "guard",
    "guards",
    "screen",
    "pass",
    "outside",
    "zone",
    "play-action",
    "play",
    "action",
    "bootleg",
    "strip-sack",
    "strip",
    "sack",
    "sacks",
    "fumble",
    "fumbles",
    "snap",
    "snaps",
    "yard",
    "yards",
    "yd",
    "yds",
    "end",
    "endzone",
    "red",
    "redzone",
    "field",
    "goal",
    "fieldgoal",
    "touchdown",
    "touchdowns",
    "overtime",
    "shotgun",
    "pocket",
    "audible",
    "blitz",
    "coin",
    "toss",
    "heads",
    "tails",
    "holding",
    "punt",
    "punts",
    "challenge",
    "review",
    "interference",
    "two-point",
    "conversion",
    "direct",
    "drive",
    "clutch",
    "comeback",
    "coach",
    "stadium",
    "final",
    "champions",
    "trophy",
    "super",
    "bowl",
    "espn",
    "nfl",
    "nrg",
    "mvp",
}


# ==============================================================================
# 1. CURATED 5-ACT, 30-CUE, 540.0s SUPER BOWL LI V7.8 MINI-DOCUMENTARY SCRIPT
# ==============================================================================
ACT_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "act_index": 1,
        "act_id": "pilot_act_01",
        "title_vi": "Hồi I: Vực Thẳm Hai Mươi Tám Ba Và Sân Khấu Houston",
        "start_sec": 0.0,
        "end_sec": 54.0,
        "duration_sec": 54.0,
        "cue_count": 3,
        "bgm_mood": "despair",
        "spoiler_tier": "pre_game",
    },
    {
        "act_index": 2,
        "act_id": "pilot_act_02",
        "title_vi": "Hồi II: Canh Bạc Chí Mạng Và Cú Tước Bóng Xoay Chuyển Lịch Sử",
        "start_sec": 54.0,
        "end_sec": 183.0,
        "duration_sec": 129.0,
        "cue_count": 7,
        "bgm_mood": "suspense",
        "spoiler_tier": "in_game",
    },
    {
        "act_index": 3,
        "act_id": "pilot_act_03",
        "title_vi": "Hồi III: Bức Tường Thép Và Mười Hai Thước Sụp Đổ",
        "start_sec": 183.0,
        "end_sec": 297.0,
        "duration_sec": 114.0,
        "cue_count": 6,
        "bgm_mood": "comeback",
        "spoiler_tier": "in_game",
    },
    {
        "act_index": 4,
        "act_id": "pilot_act_04",
        "title_vi": "Hồi IV: Phép Màu Sát Mặt Cỏ Và Cuộc San Bằng Vĩ Đại",
        "start_sec": 297.0,
        "end_sec": 423.0,
        "duration_sec": 126.0,
        "cue_count": 7,
        "bgm_mood": "climax",
        "spoiler_tier": "in_game",
    },
    {
        "act_index": 5,
        "act_id": "pilot_act_05",
        "title_vi": "Hồi V: Hiệp Phụ Định Mệnh Và Di Sản Bất Tử",
        "start_sec": 423.0,
        "end_sec": 540.0,
        "duration_sec": 117.0,
        "cue_count": 7,
        "bgm_mood": "celebration",
        "spoiler_tier": "mixed_in_game_then_post_game",
    },
]


def _build_30_cue_specs() -> List[Dict[str, Any]]:
    return [
        # ---------------- ACT 1: 0.0s .. 54.0s (despair, pre_game) ----------------
        {
            "cue_index": 1,
            "cue_id": "pilot_cue_001",
            "source_cue_id": "act1_ch01_cue001",
            "act_index": 1,
            "source_act_index": 1,
            "source_chapter_index": 1,
            "start_sec": 0.0,
            "end_sec": 18.0,
            "duration_sec": 18.0,
            "bgm_mood": "despair",
            "spoiler_tier": "pre_game",
            "speaker": "Fenrir",
            "title": "Vực Thẳm 28-3 Giữa Lòng Houston",
            "visual_type": "win_prob_chart",
            "narration_text_vi": (
                "Đêm mồng năm tháng hai tại Houston, bảng điện tử khổng lồ đóng băng ở tỷ số "
                "hai mươi tám ba nghiêng về Atlanta Falcons. Siêu máy tính thống kê trao cho đại bàng đỏ "
                "chín mươi chín phẩy tám phần trăm cơ hội đăng quang."
            ),
            "narration_text_vi_tight": (
                "Đêm mồng năm tháng hai tại Houston, bảng điện tử đóng băng ở tỷ số hai mươi tám ba "
                "cho Atlanta Falcons. Máy tính thống kê trao cho họ chín mươi chín phẩy tám phần trăm cơ hội thắng."
            ),
            "subtitle_text_vi": (
                "Đêm 05/02 tại Houston, bảng điện tử đóng băng ở tỷ số 28-3 nghiêng về Atlanta Falcons. "
                "Siêu máy tính thống kê trao cho đại bàng đỏ 99,8% cơ hội đăng quang."
            ),
            "telemetry": {
                "score": "NE 3 - ATL 28",
                "clock": "Q3 8:31",
                "down": "3rd & 8",
                "distance": "8",
                "yardline": "ATL 41",
                "possession": "ATL",
                "win_prob": 0.998,
                "drive": "Cold Open Abyss",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "cold_open_abyss_998",
                "focus_player": "Tom Brady",
            },
            "tactical_meta": {"formation": "shotgun_spread", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 2,
            "cue_id": "pilot_cue_002",
            "source_cue_id": "act1_ch01_cue002",
            "act_index": 1,
            "source_act_index": 1,
            "source_chapter_index": 1,
            "start_sec": 18.0,
            "end_sec": 36.0,
            "duration_sec": 18.0,
            "bgm_mood": "despair",
            "spoiler_tier": "pre_game",
            "speaker": "Fenrir",
            "title": "Ánh Mắt Thép Giữa Tuyệt Vọng",
            "visual_type": "quote_slate",
            "narration_text_vi": (
                "Chưa từng có đội bóng nào trong lịch sử các trận Siêu Cúp lật ngược cách biệt "
                "quá mười điểm. Thế nhưng bên đường biên New England Patriots, đôi mắt nhạc trưởng "
                "Tom Brady vẫn rực sáng niềm tin lạnh lùng giữa muôn trùng vây hãm."
            ),
            "narration_text_vi_tight": (
                "Chưa đội bóng nào trong lịch sử Siêu Cúp lật ngược cách biệt quá mười điểm. "
                "Nhưng bên đường biên New England Patriots, ánh mắt nhạc trưởng Tom Brady vẫn rực sáng niềm tin."
            ),
            "subtitle_text_vi": (
                "Chưa đội bóng nào trong lịch sử các trận Siêu Cúp lật ngược cách biệt quá 10 điểm. "
                "Nhưng bên đường biên New England Patriots, ánh mắt nhạc trưởng Tom Brady vẫn rực sáng niềm tin."
            ),
            "telemetry": {
                "score": "NE 3 - ATL 28",
                "clock": "Q3 8:31",
                "down": "1st & 10",
                "distance": "10",
                "yardline": "NE 25",
                "possession": "NE",
                "win_prob": 0.998,
                "drive": "Cold Open Hook",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "brady_sideline_resolve",
                "focus_player": "Tom Brady",
            },
            "tactical_meta": {"formation": "sideline_huddle", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 3,
            "cue_id": "pilot_cue_003",
            "source_cue_id": "act1_ch01_cue003",
            "act_index": 1,
            "source_act_index": 1,
            "source_chapter_index": 1,
            "start_sec": 36.0,
            "end_sec": 54.0,
            "duration_sec": 54.0 - 36.0,
            "bgm_mood": "despair",
            "spoiler_tier": "pre_game",
            "speaker": "Fenrir",
            "title": "Sân Khấu Houston Khi Đồng Hồ Điểm Không Đều",
            "visual_type": "quote_slate",
            "narration_text_vi": (
                "Hãy quay ngược đồng hồ về vạch xuất phát không đều dưới mái vòm rực lửa Houston. "
                "Bảy mươi mốt nghìn khán giả nín thở chứng kiến cuộc đối đầu giữa bản lĩnh "
                "Bill Belichick và sức tấn công vũ bão của nhạc trưởng trẻ Matt Ryan."
            ),
            "narration_text_vi_tight": (
                "Quay ngược đồng hồ về vạch xuất phát không đều dưới mái vòm Houston. "
                "Bảy mươi mốt nghìn khán giả chờ đón màn so tài giữa Bill Belichick và nhạc trưởng Matt Ryan."
            ),
            "subtitle_text_vi": (
                "Quay ngược đồng hồ về vạch xuất phát 0-0 dưới mái vòm rực lửa Houston. "
                "71.000 khán giả chứng kiến cuộc đấu trí giữa Bill Belichick và nhạc trưởng Matt Ryan."
            ),
            "telemetry": {
                "score": "NE 0 - ATL 0",
                "clock": "PRE-GAME",
                "down": "Kickoff",
                "distance": "10",
                "yardline": "ATL 35",
                "possession": "NE",
                "win_prob": 0.500,
                "drive": "Pre-Game Stage Reset",
            },
            "visual_meta": {
                "highlight": False,
                "play_concept": "houston_pregame_reset",
                "focus_player": "Matt Ryan",
            },
            "tactical_meta": {"formation": "kickoff_alignment", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        # ---------------- ACT 2: 54.0s .. 183.0s (suspense, in_game) ----------------
        {
            "cue_index": 4,
            "cue_id": "pilot_cue_004",
            "source_cue_id": "act5_ch09_cue002",
            "act_index": 2,
            "source_act_index": 5,
            "source_chapter_index": 9,
            "start_sec": 54.0,
            "end_sec": 73.0,
            "duration_sec": 19.0,
            "bgm_mood": "suspense",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Hiệp Bốn Còn 8 Phút 31 Giây: Canh Bạc Của Kyle Shanahan",
            "visual_type": "tactical_chalkboard",
            "narration_text_vi": (
                "Bước sang hiệp bốn khi đồng hồ còn tám phút ba mươi mốt giây, Atlanta Falcons vẫn dẫn "
                "hai mươi tám mười hai. Ở lượt ba chỉ cần tiến thêm một thước tại vạch ba mươi sáu sân nhà, "
                "kiến trúc sư Kyle Shanahan bất ngờ chọn phương án lùi sâu ném dài."
            ),
            "narration_text_vi_tight": (
                "Hiệp bốn còn tám phút ba mươi mốt giây, Atlanta Falcons dẫn hai mươi tám mười hai. "
                "Ở lượt ba cần một thước tại vạch ba mươi sáu, Kyle Shanahan mạo hiểm chọn ném dài."
            ),
            "subtitle_text_vi": (
                "Hiệp 4 còn 8:31, Atlanta Falcons vẫn dẫn 28-12. Ở lượt 3 cần 1 thước tại vạch 36 sân nhà, "
                "Kyle Shanahan bất ngờ mạo hiểm chọn phương án lùi sâu ném dài."
            ),
            "telemetry": {
                "score": "NE 12 - ATL 28",
                "clock": "Q4 8:31",
                "down": "3rd & 1",
                "distance": "1",
                "yardline": "ATL 36",
                "possession": "ATL",
                "win_prob": 0.985,
                "drive": "Fulcrum Gamble",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "shanahan_3rd_and_1_gamble",
                "focus_player": "Kyle Shanahan",
            },
            "tactical_meta": {"formation": "i_form_play_action", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 5,
            "cue_id": "pilot_cue_005",
            "source_cue_id": "act5_ch09_cue003",
            "causal_seed_cue_id": "act4_ch08_cue015",
            "act_index": 2,
            "source_act_index": 5,
            "source_chapter_index": 9,
            "start_sec": 73.0,
            "end_sec": 92.0,
            "duration_sec": 19.0,
            "bgm_mood": "suspense",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Mắt Xích Nhân Quả: Chấn Thương Tevin Coleman Và Lỗ Hổng Cánh Phải",
            "visual_type": "tactical_chalkboard",
            "narration_text_vi": (
                "Chính tại đây, mắt xích nhân quả âm thầm phát nổ. Chấn thương cổ chân của Tevin Coleman "
                "vừa buộc Devonta Freeman vào sân thay thế đột ngột, trong khi hàng chắn trượt hẳn sang trái "
                "để mặc hành lang phải đối mặt Donta Hightower."
            ),
            "narration_text_vi_tight": (
                "Mắt xích nhân quả phát nổ khi Tevin Coleman chấn thương cổ chân, buộc Devonta Freeman "
                "vào thế chỗ đột ngột giữa lúc hàng chắn trượt sang trái, bỏ hở cánh phải trước Donta Hightower."
            ),
            "subtitle_text_vi": (
                "Mắt xích nhân quả phát nổ: chấn thương cổ chân của Tevin Coleman buộc Devonta Freeman vào thế chỗ, "
                "giữa lúc hàng chắn trượt sang trái để lộ hành lang phải trước số 54 Donta Hightower."
            ),
            "telemetry": {
                "score": "NE 12 - ATL 28",
                "clock": "Q4 8:31",
                "down": "3rd & 1",
                "distance": "1",
                "yardline": "ATL 36",
                "possession": "ATL",
                "win_prob": 0.985,
                "drive": "Protection Slide Breakdown",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "coleman_injury_freeman_missed_block",
                "focus_player": "Donta Hightower",
            },
            "tactical_meta": {"formation": "blitz_strip_sack", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 6,
            "cue_id": "pilot_cue_006",
            "source_cue_id": "act5_ch09_cue004",
            "act_index": 2,
            "source_act_index": 5,
            "source_chapter_index": 9,
            "start_sec": 92.0,
            "end_sec": 107.0,
            "duration_sec": 15.0,
            "bgm_mood": "suspense",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Donta Hightower Lao Qua Khe Chắn Tước Bóng Định Mệnh",
            "visual_type": "climax_live_burst",
            "is_v75_cinema_splice": True,
            "v75_video_path": "D:/NFL AI/output/blender_v75_hightower_cinema_15s.mp4",
            "golden_breath_cue_rel": [9.740, 11.680],
            "narration_text_vi": (
                "Ngay khi bóng rời tay trung phong, hậu vệ tuyến hai số năm mươi tư lao vọt qua khe chắn cánh phải. "
                "Cả cầu trường nín thở trước khoảnh khắc sinh tử. "
                "Cú tước bóng định mệnh làm bùng nổ hàng vạn khán giả!"
            ),
            "narration_text_vi_tight": (
                "Ngay khi bóng rời tay trung phong, hậu vệ tuyến hai số năm mươi tư lao vọt qua khe chắn cánh phải. "
                "Cả cầu trường nín thở trước khoảnh khắc sinh tử. "
                "Cú tước bóng định mệnh làm bùng nổ hàng vạn khán giả!"
            ),
            "subtitle_text_vi": (
                "Ngay khi bóng rời tay trung phong, hậu vệ tuyến hai số 54 lao vọt qua khe chắn cánh phải. "
                "Cả cầu trường nín thở trước khoảnh khắc sinh tử. Cú tước bóng định mệnh làm bùng nổ hàng vạn khán giả!"
            ),
            "telemetry": {
                "score": "NE 12 - ATL 28",
                "clock": "Q4 8:24",
                "down": "3rd & 1",
                "distance": "1",
                "yardline": "ATL 36",
                "possession": "ATL",
                "win_prob": 0.910,
                "drive": "Hightower Strip-Sack",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "v75_hightower_strip_sack_cinema",
                "focus_player": "Donta Hightower",
            },
            "tactical_meta": {"formation": "blitz_strip_sack", "is_sack": True, "is_turnover": True, "is_scoring": False},
        },
        {
            "cue_index": 7,
            "cue_id": "pilot_cue_007",
            "source_cue_id": "act5_ch09_cue006",
            "act_index": 2,
            "source_act_index": 5,
            "source_chapter_index": 9,
            "start_sec": 107.0,
            "end_sec": 126.0,
            "duration_sec": 19.0,
            "bgm_mood": "suspense",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Alan Branch Thu Hồi Bóng Sống Tại Vạch 25 Atlanta",
            "visual_type": "climax_live_burst",
            "narration_text_vi": (
                "Trái bóng bầu dục bật văng khỏi tay Matt Ryan rồi nảy hỗn loạn trên thảm cỏ xanh. "
                "Hộ pháp phòng ngự Alan Branch lập tức lao người đè chặt quả bóng ngay tại vạch hai mươi lăm "
                "sân đối phương, trao vận mệnh về lại tay New England Patriots."
            ),
            "narration_text_vi_tight": (
                "Trái bóng bật văng khỏi tay Matt Ryan trên mặt cỏ. Hộ pháp Alan Branch lao người ôm gọn bóng "
                "tại vạch hai mươi lăm đối phương, giành lại quyền tấn công quý giá cho New England Patriots."
            ),
            "subtitle_text_vi": (
                "Trái bóng bật văng khỏi tay Matt Ryan trên mặt cỏ. Hộ pháp Alan Branch lao người ôm gọn bóng "
                "ngay vạch 25 của Atlanta, giành lại quyền tấn công cho New England Patriots."
            ),
            "telemetry": {
                "score": "NE 12 - ATL 28",
                "clock": "Q4 8:20",
                "down": "1st & 10",
                "distance": "10",
                "yardline": "ATL 25",
                "possession": "NE",
                "win_prob": 0.865,
                "drive": "Branch Fumble Recovery",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "alan_branch_recovery_atl25",
                "focus_player": "Alan Branch",
            },
            "tactical_meta": {"formation": "blitz_strip_sack", "is_sack": False, "is_turnover": True, "is_scoring": False},
        },
        {
            "cue_index": 8,
            "cue_id": "pilot_cue_008",
            "source_cue_id": "act5_ch09_cue007",
            "act_index": 2,
            "source_act_index": 5,
            "source_chapter_index": 9,
            "start_sec": 126.0,
            "end_sec": 145.0,
            "duration_sec": 19.0,
            "bgm_mood": "suspense",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Tom Brady Và Tân Binh Malcolm Mitchell Phá Thế Bế Tắc",
            "visual_type": "tactical_chalkboard",
            "narration_text_vi": (
                "Dù vừa bị hệ thống vây ráp đẩy lùi tới lượt ba cần mười một thước, Tom Brady vẫn bình tĩnh "
                "đứng vững giữa vòng vây. Anh tung đường chuyền sắc lẹm cho tân binh Malcolm Mitchell "
                "tiến thẳng tới sát vạch sáu thước của Atlanta Falcons."
            ),
            "narration_text_vi_tight": (
                "Bị đẩy tới lượt ba cần mười một thước, Tom Brady vẫn đứng vững giữa vòng vây "
                "rồi ném chuẩn xác cho tân binh Malcolm Mitchell áp sát vạch sáu thước của Atlanta Falcons."
            ),
            "subtitle_text_vi": (
                "Đối mặt lượt 3 cần 11 thước, Tom Brady vẫn đứng vững giữa vòng vây rồi chuyền sắc lẹm "
                "cho tân binh Malcolm Mitchell áp sát vạch 6 thước của Atlanta Falcons."
            ),
            "telemetry": {
                "score": "NE 12 - ATL 28",
                "clock": "Q4 6:40",
                "down": "1st & Goal",
                "distance": "6",
                "yardline": "ATL 6",
                "possession": "NE",
                "win_prob": 0.840,
                "drive": "Short-Field Strike",
            },
            "visual_meta": {
                "highlight": False,
                "play_concept": "mitchell_chain_mover_atl6",
                "focus_player": "Malcolm Mitchell",
            },
            "tactical_meta": {"formation": "empty_spread", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 9,
            "cue_id": "pilot_cue_009",
            "source_cue_id": "act5_ch09_cue008",
            "act_index": 2,
            "source_act_index": 5,
            "source_chapter_index": 9,
            "start_sec": 145.0,
            "end_sec": 164.0,
            "duration_sec": 19.0,
            "bgm_mood": "suspense",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Danny Amendola Lập Công Sáu Điểm Rút Ngắn Cách Biệt",
            "visual_type": "climax_live_burst",
            "narration_text_vi": (
                "Ngay nhịp tấn công kế tiếp, mũi bắt bóng số tám mươi Danny Amendola cắt ngang mặt cỏ "
                "với tốc độ chớp giật. Tom Brady phóng đường đạn căng như kẻ chỉ giúp Amendola "
                "vượt vạch vôi lập công sáu điểm khi hiệp bốn còn đúng sáu phút."
            ),
            "narration_text_vi_tight": (
                "Nhịp kế tiếp, mũi bắt bóng số tám mươi Danny Amendola cắt ngang mặt cỏ chớp nhoáng. "
                "Tom Brady chuyền căng giúp Amendola vượt vạch vôi ghi sáu điểm khi còn đúng sáu phút."
            ),
            "subtitle_text_vi": (
                "Mũi bắt bóng số 80 Danny Amendola cắt ngang chớp nhoáng đón đường chuyền căng của Tom Brady, "
                "vượt vạch vôi ghi 6 điểm rút ngắn tỷ số xuống 18-28 khi còn 6:00."
            ),
            "telemetry": {
                "score": "NE 18 - ATL 28",
                "clock": "Q4 6:00",
                "down": "1st & Goal",
                "distance": "6",
                "yardline": "ATL 6",
                "possession": "NE",
                "win_prob": 0.800,
                "drive": "Amendola 6-Yd Score",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "amendola_quick_out_td",
                "focus_player": "Danny Amendola",
            },
            "tactical_meta": {"formation": "red_zone_bunch", "is_sack": False, "is_turnover": False, "is_scoring": True},
        },
        {
            "cue_index": 10,
            "cue_id": "pilot_cue_010",
            "source_cue_id": "act5_ch09_cue009",
            "act_index": 2,
            "source_act_index": 5,
            "source_chapter_index": 9,
            "start_sec": 164.0,
            "end_sec": 183.0,
            "duration_sec": 19.0,
            "bgm_mood": "suspense",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Mưu Kế Mở Bóng Thẳng Cho James White Thu Hẹp Xuống 20-28",
            "visual_type": "climax_live_burst",
            "narration_text_vi": (
                "Bước vào pha quy đổi hai điểm, New England Patriots tung tuyệt chiêu đánh lừa ngoạn mục. "
                "Trung phong truyền bóng thẳng vào tay James White trong lúc Tom Brady giả vờ chụp hụt, "
                "đưa tỷ số thu hẹp xuống hai mươi hai mươi tám chỉ còn một lượt ghi điểm."
            ),
            "narration_text_vi_tight": (
                "Ở pha quy đổi hai điểm, trung phong truyền bóng thẳng cho James White khi Tom Brady giả chụp hụt, "
                "thu hẹp tỷ số xuống hai mươi hai mươi tám, chỉ còn cách biệt tám điểm."
            ),
            "subtitle_text_vi": (
                "Tuyệt chiêu quy đổi 2 điểm: trung phong truyền bóng thẳng cho số 28 James White khi Tom Brady giả chụp hụt, "
                "thu hẹp tỷ số xuống 20-28, chỉ còn cách đúng một lượt ghi điểm!"
            ),
            "telemetry": {
                "score": "NE 20 - ATL 28",
                "clock": "Q4 5:56",
                "down": "2PT Try",
                "distance": "2",
                "yardline": "ATL 2",
                "possession": "NE",
                "win_prob": 0.771,
                "drive": "White Direct-Snap 2PT",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "white_direct_snap_2pt",
                "focus_player": "James White",
            },
            "tactical_meta": {"formation": "two_point_direct_snap", "is_sack": False, "is_turnover": False, "is_scoring": True},
        },
        # ---------------- ACT 3: 183.0s .. 297.0s (comeback, in_game) ----------------
        {
            "cue_index": 11,
            "cue_id": "pilot_cue_011",
            "source_cue_id": "act5_ch10_cue002",
            "act_index": 3,
            "source_act_index": 5,
            "source_chapter_index": 10,
            "start_sec": 183.0,
            "end_sec": 201.0,
            "duration_sec": 18.0,
            "bgm_mood": "comeback",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Devonta Freeman Phản Đòn Ba Mươi Chín Thước Dọc Biên Trái",
            "visual_type": "climax_live_burst",
            "narration_text_vi": (
                "Không chịu khuất phục trước sức ép nghẹt thở, Atlanta Falcons lập tức tung đòn phản kích dữ dội. "
                "Devonta Freeman thoát khỏi sự đeo bám bên cánh trái rồi bứt tốc ba mươi chín thước "
                "vượt qua vạch giữa sân khiến cầu trường sững sờ."
            ),
            "narration_text_vi_tight": (
                "Atlanta Falcons lập tức tung đòn phản kích dữ dội. Devonta Freeman thoát người bên cánh trái "
                "rồi bứt tốc ba mươi chín thước băng qua khu vực giữa sân."
            ),
            "subtitle_text_vi": (
                "Atlanta Falcons tung đòn phản kích dữ dội: Devonta Freeman thoát kèm bên cánh trái, "
                "bứt tốc một mạch 39 thước áp sát phần sân New England."
            ),
            "telemetry": {
                "score": "NE 20 - ATL 28",
                "clock": "Q4 5:18",
                "down": "1st & 10",
                "distance": "10",
                "yardline": "ATL 49",
                "possession": "ATL",
                "win_prob": 0.845,
                "drive": "Falcons Counterpunch",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "freeman_39yd_catch_and_run",
                "focus_player": "Devonta Freeman",
            },
            "tactical_meta": {"formation": "singleback_stretch", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 12,
            "cue_id": "pilot_cue_012",
            "source_cue_id": "act5_ch10_cue003",
            "act_index": 3,
            "source_act_index": 5,
            "source_chapter_index": 10,
            "start_sec": 201.0,
            "end_sec": 220.0,
            "duration_sec": 19.0,
            "bgm_mood": "comeback",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Tuyệt Phẩm Chạm Mũi Giày Của Julio Jones Tại Vạch 22",
            "visual_type": "climax_live_burst",
            "narration_text_vi": (
                "Khi đồng hồ điểm bốn phút bốn mươi bảy giây, Matt Ryan rót đường bóng bổng dọc sát đường biên phải. "
                "Siêu sao số mười một Julio Jones bật cao vươn người bắt gọn rồi khéo léo chấm hai mũi giày "
                "ngay vạch hai mươi hai thước cực kỳ siêu phàm."
            ),
            "narration_text_vi_tight": (
                "Đồng hồ còn bốn phút bốn mươi bảy giây, Matt Ryan ném dọc biên phải. "
                "Số mười một Julio Jones bật cao bắt gọn rồi chấm hai mũi giày ngay vạch hai mươi hai thước."
            ),
            "subtitle_text_vi": (
                "Còn 4:47, số 11 Julio Jones bật cao đón đường bóng dọc biên phải của Matt Ryan, "
                "chấm hai mũi giày siêu phàm ngay vạch 22 của New England!"
            ),
            "telemetry": {
                "score": "NE 20 - ATL 28",
                "clock": "Q4 4:47",
                "down": "1st & 10",
                "distance": "10",
                "yardline": "NE 22",
                "possession": "ATL",
                "win_prob": 0.960,
                "drive": "Julio Sideline Miracle",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "julio_jones_toe_tap_ne22",
                "focus_player": "Julio Jones",
            },
            "tactical_meta": {"formation": "vertical_sideline", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 13,
            "cue_id": "pilot_cue_013",
            "source_cue_id": "act5_ch10_cue007",
            "act_index": 3,
            "source_act_index": 5,
            "source_chapter_index": 10,
            "start_sec": 220.0,
            "end_sec": 239.0,
            "duration_sec": 19.0,
            "bgm_mood": "comeback",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Bản Lĩnh Không Hoảng Loạn Của Bill Belichick Trước Tầm Sút Ba Điểm",
            "visual_type": "tactical_chalkboard",
            "narration_text_vi": (
                "Chỉ cần ba pha chạy càn lướt giữ đồng hồ rồi tung cú sút ba điểm qua cột gôn, "
                "Atlanta Falcons gần như chắc chắn khóa chặt ngai vàng. Nhưng trước hàng thủ điềm tĩnh "
                "của Bill Belichick, Kyle Shanahan lại tiếp tục ra lệnh lùi sâu chuyền bóng."
            ),
            "narration_text_vi_tight": (
                "Chỉ cần chạy bóng giữ đồng hồ rồi sút ba điểm là Atlanta Falcons chạm tay vào cúp. "
                "Nhưng trước hàng thủ điềm tĩnh của Bill Belichick, Kyle Shanahan lại ra lệnh chuyền bóng."
            ),
            "subtitle_text_vi": (
                "Chỉ cần chạy bóng đốt thời gian rồi sút 3 điểm là Atlanta chạm tay vào ngôi vương. "
                "Nhưng trước bức tường thép của Bill Belichick, Kyle Shanahan lại ra lệnh lùi sâu ném bóng."
            ),
            "telemetry": {
                "score": "NE 20 - ATL 28",
                "clock": "Q4 3:56",
                "down": "2nd & 11",
                "distance": "11",
                "yardline": "NE 23",
                "possession": "ATL",
                "win_prob": 0.955,
                "drive": "Belichick Stand at NE 23",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "belichick_zero_panic_stand",
                "focus_player": "Bill Belichick",
            },
            "tactical_meta": {"formation": "trey_flowers_sack", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 14,
            "cue_id": "pilot_cue_014",
            "source_cue_id": "act5_ch10_cue008",
            "act_index": 3,
            "source_act_index": 5,
            "source_chapter_index": 10,
            "start_sec": 239.0,
            "end_sec": 259.0,
            "duration_sec": 20.0,
            "bgm_mood": "comeback",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Trey Flowers Húc Tung Trung Lộ Quật Ngã Matt Ryan Mười Hai Thước",
            "visual_type": "climax_live_burst",
            "golden_breath_cue_rel": [17.300, 20.000],
            "narration_text_vi": (
                "Từ trung lộ rực lửa, hộ pháp số chín mươi tám Trey Flowers húc bật trung phong đối phương "
                "bằng sức mạnh sấm sét. Anh lao tới túm chặt và quật ngã Matt Ryan lùi sâu mười hai thước "
                "về tận vạch ba mươi lăm!"
            ),
            "narration_text_vi_tight": (
                "Từ trung lộ, hộ pháp số chín mươi tám Trey Flowers húc văng người kèm rồi lao tới "
                "quật ngã Matt Ryan lùi sâu mười hai thước về tận vạch ba mươi lăm!"
            ),
            "subtitle_text_vi": (
                "Từ trung lộ, số 98 Trey Flowers húc tung hàng chắn rồi lao tới quật ngã Matt Ryan "
                "lùi sâu 12 thước về tận vạch 35!"
            ),
            "telemetry": {
                "score": "NE 20 - ATL 28",
                "clock": "Q4 3:50",
                "down": "3rd & 23",
                "distance": "23",
                "yardline": "NE 35",
                "possession": "ATL",
                "win_prob": 0.830,
                "drive": "Trey Flowers 12-Yd Loss",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "trey_flowers_12yd_sack",
                "focus_player": "Trey Flowers",
            },
            "tactical_meta": {"formation": "trey_flowers_sack", "is_sack": True, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 15,
            "cue_id": "pilot_cue_015",
            "source_cue_id": "act5_ch10_cue011",
            "act_index": 3,
            "source_act_index": 5,
            "source_chapter_index": 10,
            "start_sec": 259.0,
            "end_sec": 278.0,
            "duration_sec": 19.0,
            "bgm_mood": "comeback",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Cờ Vàng Kéo Áo Của Jake Matthews Đẩy Atlanta Khỏi Tầm Sút",
            "visual_type": "tactical_chalkboard",
            "narration_text_vi": (
                "Cơn ác mộng của đại bàng đỏ chưa dừng lại ở đó. Ngay pha cứu vãn tiếp theo, lá cờ vàng bay lên "
                "bắt lỗi giữ người của cầu thủ cản biên Jake Matthews, đẩy Atlanta Falcons lùi tiếp mười thước "
                "ra khỏi tầm sút ba điểm."
            ),
            "narration_text_vi_tight": (
                "Ác mộng nối tiếp khi lá cờ vàng bắt lỗi giữ người của cầu thủ cản biên Jake Matthews, "
                "đẩy Atlanta Falcons lùi thêm mười thước văng hẳn khỏi tầm sút ba điểm."
            ),
            "subtitle_text_vi": (
                "Ác mộng chồng chất: cờ vàng bắt lỗi giữ người của số 70 Jake Matthews phạt lùi thêm 10 thước, "
                "đẩy Atlanta Falcons văng hoàn toàn khỏi tầm sút 3 điểm!"
            ),
            "telemetry": {
                "score": "NE 20 - ATL 28",
                "clock": "Q4 3:38",
                "down": "3rd & 33",
                "distance": "33",
                "yardline": "NE 45",
                "possession": "ATL",
                "win_prob": 0.735,
                "drive": "Matthews Holding Penalty",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "jake_matthews_holding_penalty",
                "focus_player": "Jake Matthews",
            },
            "tactical_meta": {"formation": "shotgun_spread", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 16,
            "cue_id": "pilot_cue_016",
            "source_cue_id": "act5_ch10_cue014",
            "act_index": 3,
            "source_act_index": 5,
            "source_chapter_index": 10,
            "start_sec": 278.0,
            "end_sec": 297.0,
            "duration_sec": 19.0,
            "bgm_mood": "comeback",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Ba Phút Ba Mươi Giây Và Chín Mươi Mốt Thước Định Mệnh",
            "visual_type": "quote_slate",
            "narration_text_vi": (
                "Sau đường chuyền bất thành ở lượt ba cần ba mươi ba thước, Atlanta đành ngậm ngùi đá trả bóng. "
                "Đồng hồ còn ba phút ba mươi giây, Tom Brady bước ra vạch chín thước sân nhà "
                "trước hành trình chín mươi mốt thước sinh tử."
            ),
            "narration_text_vi_tight": (
                "Chuyền hỏng ở lượt ba xa vời, Atlanta buộc phải đá trả bóng. Đồng hồ còn ba phút ba mươi giây, "
                "Tom Brady bước ra vạch chín thước trước chặng đường chín mươi mốt thước."
            ),
            "subtitle_text_vi": (
                "Atlanta buộc phải đá trả bóng. Còn 3:30 trên đồng hồ, Tom Brady bước ra vạch 9 thước sân nhà "
                "trước hành trình 91 thước sinh tử để gỡ hòa!"
            ),
            "telemetry": {
                "score": "NE 20 - ATL 28",
                "clock": "Q4 3:30",
                "down": "1st & 10",
                "distance": "10",
                "yardline": "NE 9",
                "possession": "NE",
                "win_prob": 0.708,
                "drive": "91-Yard March Begins",
            },
            "visual_meta": {
                "highlight": False,
                "play_concept": "punt_to_ne9_330_left",
                "focus_player": "Tom Brady",
            },
            "tactical_meta": {"formation": "punt_return", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        # ---------------- ACT 4: 297.0s .. 423.0s (climax, in_game) ----------------
        {
            "cue_index": 17,
            "cue_id": "pilot_cue_017",
            "source_cue_id": "act5_ch11_cue001",
            "act_index": 4,
            "source_act_index": 5,
            "source_chapter_index": 11,
            "start_sec": 297.0,
            "end_sec": 315.0,
            "duration_sec": 18.0,
            "bgm_mood": "climax",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Chris Hogan Và Malcolm Mitchell Mở Đường Lên Vạch 36",
            "visual_type": "tactical_chalkboard",
            "narration_text_vi": (
                "Bị ghìm chân ở hai nhịp đầu ngay sát vạch vôi nhà, Tom Brady vẫn giữ nhịp tim băng giá. "
                "Anh ném dọc biên mười sáu thước cho Chris Hogan rồi kết nối cùng Malcolm Mitchell "
                "đưa đoàn quân áo trắng vượt lên vạch ba mươi sáu."
            ),
            "narration_text_vi_tight": (
                "Bị ghìm ở hai nhịp đầu sát vạch nhà, Tom Brady vẫn lạnh lùng ném cho Chris Hogan "
                "và Malcolm Mitchell đưa đội nhà tiến lên vạch ba mươi sáu."
            ),
            "subtitle_text_vi": (
                "Từ thế chân tường, Tom Brady lạnh lùng kết nối với Chris Hogan và Malcolm Mitchell, "
                "đưa New England Patriots vượt lên vạch 36 sân nhà."
            ),
            "telemetry": {
                "score": "NE 20 - ATL 28",
                "clock": "Q4 2:28",
                "down": "1st & 10",
                "distance": "10",
                "yardline": "NE 36",
                "possession": "NE",
                "win_prob": 0.680,
                "drive": "91-Yard Tie Drive",
            },
            "visual_meta": {
                "highlight": False,
                "play_concept": "hogan_mitchell_chains_ne36",
                "focus_player": "Chris Hogan",
            },
            "tactical_meta": {"formation": "empty_spread", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 18,
            "cue_id": "pilot_cue_018",
            "source_cue_id": "act5_ch11_cue003",
            "act_index": 4,
            "source_act_index": 5,
            "source_chapter_index": 11,
            "start_sec": 315.0,
            "end_sec": 335.0,
            "duration_sec": 20.0,
            "bgm_mood": "climax",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Phép Màu Bắt Bóng Cách Mặt Cỏ Năm Phân Của Julian Edelman",
            "visual_type": "climax_live_burst",
            "golden_breath_cue_rel": [17.200, 20.000],
            "narration_text_vi": (
                "Đường chuyền vào trung lộ bị Robert Alford tung người chạm tay làm bóng nảy bổng giữa ba chiếc áo đỏ. "
                "Trong khoảnh khắc không tưởng, Julian Edelman bay người luồn mười đầu ngón tay ôm chặt trái bóng "
                "chỉ cách mặt cỏ đúng năm phân!"
            ),
            "narration_text_vi_tight": (
                "Bóng bị Robert Alford chạm tay nảy bổng giữa ba cầu thủ áo đỏ. "
                "Julian Edelman lao người luồn ngón tay ôm gọn trái bóng chỉ cách mặt cỏ đúng năm phân!"
            ),
            "subtitle_text_vi": (
                "Bóng bật tay Robert Alford nảy giữa 3 chiếc áo đỏ — số 11 Julian Edelman lao người "
                "ôm gọn trái bóng phép màu chỉ cách mặt cỏ đúng 5 cm!"
            ),
            "telemetry": {
                "score": "NE 20 - ATL 28",
                "clock": "Q4 2:20",
                "down": "1st & 10",
                "distance": "10",
                "yardline": "ATL 41",
                "possession": "NE",
                "win_prob": 0.585,
                "drive": "Edelman Miracle Catch",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "edelman_miracle_catch",
                "focus_player": "Julian Edelman",
            },
            "tactical_meta": {"formation": "edelman_miracle", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 19,
            "cue_id": "pilot_cue_019",
            "source_cue_id": "act5_ch11_cue005",
            "act_index": 4,
            "source_act_index": 5,
            "source_chapter_index": 11,
            "start_sec": 335.0,
            "end_sec": 352.0,
            "duration_sec": 17.0,
            "bgm_mood": "climax",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Trọng Tài Carl Cheffers Giữ Nguyên Phép Màu Tại Vạch 41",
            "visual_type": "climax_live_burst",
            "narration_text_vi": (
                "Thuyền trưởng Dan Quinn tung cờ đỏ khiếu nại trong tuyệt vọng nhưng góc quay siêu chậm đã chứng minh tất cả. "
                "Trọng tài chính Carl Cheffers công nhận pha bắt bóng hợp lệ tại vạch bốn mươi mốt của Atlanta."
            ),
            "narration_text_vi_tight": (
                "Dan Quinn tung cờ đỏ khiếu nại nhưng băng quay chậm khẳng định trái bóng chưa hề chạm đất. "
                "Trọng tài Carl Cheffers công nhận pha bắt bóng tại vạch bốn mươi mốt."
            ),
            "subtitle_text_vi": (
                "Dan Quinn tung cờ đỏ khiếu nại nhưng băng quay chậm chứng minh bóng chưa chạm cỏ. "
                "Trọng tài Carl Cheffers công nhận pha bắt bóng hợp lệ tại vạch 41 Atlanta!"
            ),
            "telemetry": {
                "score": "NE 20 - ATL 28",
                "clock": "Q4 2:20",
                "down": "1st & 10",
                "distance": "10",
                "yardline": "ATL 41",
                "possession": "NE",
                "win_prob": 0.560,
                "drive": "Booth Upholds Catch",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "cheffers_booth_uphold_catch",
                "focus_player": "Julian Edelman",
            },
            "tactical_meta": {"formation": "edelman_miracle", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 20,
            "cue_id": "pilot_cue_020",
            "source_cue_id": "act5_ch11_cue006",
            "act_index": 4,
            "source_act_index": 5,
            "source_chapter_index": 11,
            "start_sec": 352.0,
            "end_sec": 370.0,
            "duration_sec": 18.0,
            "bgm_mood": "climax",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Đoàn Quân Không Hội Ý Càn Quét Tới Sát Vạch Một Thước",
            "visual_type": "tactical_chalkboard",
            "narration_text_vi": (
                "Không cần hội ý lấy một giây, cỗ máy New England Patriots tăng tốc cuốn phăng hàng thủ rệu rã. "
                "Tom Brady ném hai mươi thước cho Danny Amendola rồi liên tiếp dồn bóng cho James White "
                "áp sát vạch một thước cuối cùng."
            ),
            "narration_text_vi_tight": (
                "Không hội ý lấy một giây, Tom Brady ném hai mươi thước cho Danny Amendola "
                "rồi liên tiếp dồn bóng cho James White áp sát vạch một thước cuối sân."
            ),
            "subtitle_text_vi": (
                "Tấn công dồn dập không hội ý: Tom Brady ném 20 thước cho Danny Amendola rồi liên tiếp "
                "dồn bóng cho James White áp sát vạch 1 thước của Atlanta!"
            ),
            "telemetry": {
                "score": "NE 20 - ATL 28",
                "clock": "Q4 1:05",
                "down": "1st & Goal",
                "distance": "1",
                "yardline": "ATL 1",
                "possession": "NE",
                "win_prob": 0.490,
                "drive": "No-Huddle Laser March",
            },
            "visual_meta": {
                "highlight": False,
                "play_concept": "amendola_white_march_atl1",
                "focus_player": "Danny Amendola",
            },
            "tactical_meta": {"formation": "empty_spread", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 21,
            "cue_id": "pilot_cue_021",
            "source_cue_id": "act5_ch11_cue009",
            "act_index": 4,
            "source_act_index": 5,
            "source_chapter_index": 11,
            "start_sec": 370.0,
            "end_sec": 387.0,
            "duration_sec": 17.0,
            "bgm_mood": "climax",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "James White Đột Phá Một Thước Lúc Còn Năm Mươi Bảy Giây",
            "visual_type": "climax_live_burst",
            "narration_text_vi": (
                "Đồng hồ điểm đúng năm mươi bảy giây cuối hiệp bốn. Nhận bóng từ tay nhạc trưởng, "
                "James White gồng mình húc xuyên khối bê tông phòng ngự từ cự ly một thước, "
                "đưa tỷ số lên hai mươi sáu hai mươi tám."
            ),
            "narration_text_vi_tight": (
                "Khi còn năm mươi bảy giây cuối hiệp bốn, James White nhận bóng húc xuyên vạch vôi "
                "từ cự ly một thước, rút ngắn tỷ số xuống hai mươi sáu hai mươi tám."
            ),
            "subtitle_text_vi": (
                "Còn đúng 0:57 ở hiệp 4, số 28 James White húc xuyên bức tường phòng ngự từ cự ly 1 thước, "
                "ghi 6 điểm đưa tỷ số lên 26-28!"
            ),
            "telemetry": {
                "score": "NE 26 - ATL 28",
                "clock": "Q4 0:57",
                "down": "2PT Try",
                "distance": "2",
                "yardline": "ATL 2",
                "possession": "NE",
                "win_prob": 0.440,
                "drive": "White 1-Yd Plunge",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "james_white_1yd_td_q4",
                "focus_player": "James White",
            },
            "tactical_meta": {"formation": "goal_line_heavy", "is_sack": False, "is_turnover": False, "is_scoring": True},
        },
        {
            "cue_index": 22,
            "cue_id": "pilot_cue_022",
            "source_cue_id": "act5_ch11_cue011",
            "act_index": 4,
            "source_act_index": 5,
            "source_chapter_index": 11,
            "start_sec": 387.0,
            "end_sec": 405.0,
            "duration_sec": 18.0,
            "bgm_mood": "climax",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Danny Amendola Càn Lướt Qua Vạch Vôi San Bằng Tỷ Số 28-28",
            "visual_type": "climax_live_burst",
            "narration_text_vi": (
                "Cả mùa giải thu gọn vào một pha quy đổi hai điểm sinh tử. Tom Brady xoay cổ tay ném nhanh sang biên trái "
                "sau bức tường cản phá của Julian Edelman, để số tám mươi Danny Amendola ủi qua vạch vôi "
                "san bằng hai mươi tám đều!"
            ),
            "narration_text_vi_tight": (
                "Ở pha quy đổi hai điểm sinh tử, Tom Brady ném nhanh sang trái sau lưng cản phá của Julian Edelman "
                "để Danny Amendola ủi qua vạch vôi san bằng hai mươi tám đều!"
            ),
            "subtitle_text_vi": (
                "Khoảnh khắc sinh tử: Tom Brady ném nhanh ra biên trái sau tấm khiên cản phá của Julian Edelman, "
                "để số 80 Danny Amendola ủi qua vạch vôi san bằng tỷ số 28-28!"
            ),
            "telemetry": {
                "score": "NE 28 - ATL 28",
                "clock": "Q4 0:57",
                "down": "Tied Game",
                "distance": "0",
                "yardline": "ATL 0",
                "possession": "NE",
                "win_prob": 0.500,
                "drive": "Amendola 2PT Tie 28-28",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "amendola_2pt_perimeter_screen",
                "focus_player": "Danny Amendola",
            },
            "tactical_meta": {"formation": "amendola_2pt_screen", "is_sack": False, "is_turnover": False, "is_scoring": True},
        },
        {
            "cue_index": 23,
            "cue_id": "pilot_cue_023",
            "source_cue_id": "act5_ch11_cue014",
            "act_index": 4,
            "source_act_index": 5,
            "source_chapter_index": 11,
            "start_sec": 405.0,
            "end_sec": 423.0,
            "duration_sec": 18.0,
            "bgm_mood": "climax",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Hiệp Đấu Phụ Đầu Tiên Trong Nửa Thế Kỷ Siêu Cúp",
            "visual_type": "quote_slate",
            "narration_text_vi": (
                "Hai mươi lăm điểm liên tiếp không lời đáp trả đã xóa sạch khoảng cách tưởng chừng tuyệt vọng. "
                "Bốn hiệp chính khép lại ở tỷ số hòa hai mươi tám đều, lần đầu tiên sau nửa thế kỷ "
                "đưa trận Siêu Cúp bước vào hiệp phụ!"
            ),
            "narration_text_vi_tight": (
                "Hai mươi lăm điểm liên tiếp đã san lấp hoàn toàn vực thẳm. Bốn hiệp chính khép lại hòa hai mươi tám đều, "
                "lần đầu tiên đưa trận Siêu Cúp bước vào hiệp phụ lịch sử!"
            ),
            "subtitle_text_vi": (
                "25 điểm liên tiếp xóa sạch cách biệt không tưởng! 4 hiệp chính khép lại với tỷ số 28-28, "
                "lần đầu tiên trong lịch sử đưa trận Siêu Cúp bước vào hiệp phụ!"
            ),
            "telemetry": {
                "score": "NE 28 - ATL 28",
                "clock": "END Q4",
                "down": "Regulation",
                "distance": "0",
                "yardline": "50",
                "possession": "NE",
                "win_prob": 0.500,
                "drive": "First-Ever Extra Period",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "first_ever_super_bowl_overtime",
                "focus_player": "Tom Brady",
            },
            "tactical_meta": {"formation": "prevent_defense", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        # ---------------- ACT 5: 423.0s .. 540.0s (celebration, in_game -> post_game) ----------------
        {
            "cue_index": 24,
            "cue_id": "pilot_cue_024",
            "source_cue_id": "act6_ch12_cue001",
            "act_index": 5,
            "source_act_index": 6,
            "source_chapter_index": 12,
            "start_sec": 423.0,
            "end_sec": 439.0,
            "duration_sec": 16.0,
            "bgm_mood": "celebration",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Đồng Xu Định Mệnh Rơi Đúng Mặt Ngửa Giữa Sân",
            "visual_type": "quote_slate",
            "narration_text_vi": (
                "Giữa tâm sân lặng ngắt, đội trưởng Matthew Slater dõng dạc hô vang mặt ngửa khi đồng xu xoay tít. "
                "New England Patriots giành quyền tấn công trước, nơi một pha ghi sáu điểm sẽ định đoạt ngôi vương ngay lập tức."
            ),
            "narration_text_vi_tight": (
                "Giữa sân, đội trưởng Matthew Slater hô vang mặt ngửa và thắng nghi thức tung đồng xu. "
                "New England Patriots nhận quyền tấn công trước để định đoạt ngôi vương."
            ),
            "subtitle_text_vi": (
                "Giữa sân, đội trưởng Matthew Slater hô vang \"mặt ngửa\" và thắng nghi thức tung đồng xu! "
                "New England Patriots nhận bóng trước: ghi 6 điểm sẽ đăng quang ngay lập tức."
            ),
            "telemetry": {
                "score": "NE 28 - ATL 28",
                "clock": "OT 15:00",
                "down": "1st & 10",
                "distance": "10",
                "yardline": "NE 25",
                "possession": "NE",
                "win_prob": 0.580,
                "drive": "Extra-Period Coin Flip",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "slater_calls_heads_ot",
                "focus_player": "Matthew Slater",
            },
            "tactical_meta": {"formation": "kickoff_alignment", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 25,
            "cue_id": "pilot_cue_025",
            "source_cue_id": "act6_ch12_cue006",
            "act_index": 5,
            "source_act_index": 6,
            "source_chapter_index": 12,
            "start_sec": 439.0,
            "end_sec": 455.0,
            "duration_sec": 16.0,
            "bgm_mood": "celebration",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Cuộc Hành Quân Phẫu Thuật Từ Vạch 25 Sân Nhà",
            "visual_type": "climax_live_burst",
            "narration_text_vi": (
                "Xuất phát từ vạch hai mươi lăm sân nhà, Tom Brady điều khiển cuộc hành quân sắc lạnh như lưỡi dao phẫu thuật. "
                "Từng đường chuyền cho Danny Amendola, Chris Hogan và Julian Edelman xé toạc hàng thủ kiệt sức."
            ),
            "narration_text_vi_tight": (
                "Từ vạch hai mươi lăm sân nhà, Tom Brady dẫn dắt cuộc hành quân sắc lạnh, "
                "liên tục chuyền cho Danny Amendola, Chris Hogan và Julian Edelman xé toạc hàng thủ kiệt sức."
            ),
            "subtitle_text_vi": (
                "Từ vạch 25 sân nhà, Tom Brady chỉ huy cuộc hành quân chuẩn xác từng nhịp, "
                "kết nối cùng Danny Amendola, Chris Hogan và Julian Edelman xé toạc hàng thủ kiệt sức."
            ),
            "telemetry": {
                "score": "NE 28 - ATL 28",
                "clock": "OT 12:35",
                "down": "1st & 10",
                "distance": "10",
                "yardline": "ATL 25",
                "possession": "NE",
                "win_prob": 0.720,
                "drive": "Championship OT Drive",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "brady_surgical_ot_march",
                "focus_player": "Tom Brady",
            },
            "tactical_meta": {"formation": "empty_spread", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 26,
            "cue_id": "pilot_cue_026",
            "source_cue_id": "act6_ch12_cue009",
            "act_index": 5,
            "source_act_index": 6,
            "source_chapter_index": 12,
            "start_sec": 455.0,
            "end_sec": 471.0,
            "duration_sec": 16.0,
            "bgm_mood": "celebration",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Lỗi Cản Trở Martellus Bennett Đưa Bóng Tới Vạch Hai Thước",
            "visual_type": "climax_live_burst",
            "narration_text_vi": (
                "Tiến vào vạch mười lăm thước, Tom Brady câu bóng bổng vào góc cuối sân cho Martellus Bennett. "
                "Hậu vệ Atlanta buộc phải phạm lỗi cản trở bắt bóng, đặt trái bóng ngay vạch hai thước trước ngưỡng thiên đường."
            ),
            "narration_text_vi_tight": (
                "Tại vạch mười lăm thước, Tom Brady treo bóng sâu cho Martellus Bennett khiến đối phương "
                "phạm lỗi cản trở, đặt bóng ngay vạch hai thước cuối sân."
            ),
            "subtitle_text_vi": (
                "Từ vạch 15 thước, Tom Brady câu bóng cho số 88 Martellus Bennett buộc đối phương phạm lỗi cản trở, "
                "đặt trái bóng ngay vạch 2 thước cuối sân!"
            ),
            "telemetry": {
                "score": "NE 28 - ATL 28",
                "clock": "OT 11:12",
                "down": "1st & Goal",
                "distance": "2",
                "yardline": "ATL 2",
                "possession": "NE",
                "win_prob": 0.910,
                "drive": "PI Sets Up ATL 2",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "bennett_pi_at_goal_line",
                "focus_player": "Martellus Bennett",
            },
            "tactical_meta": {"formation": "red_zone_bunch", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 27,
            "cue_id": "pilot_cue_027",
            "source_cue_id": "act6_ch12_cue011",
            "act_index": 5,
            "source_act_index": 6,
            "source_chapter_index": 12,
            "start_sec": 471.0,
            "end_sec": 487.0,
            "duration_sec": 16.0,
            "bgm_mood": "celebration",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "Pha Tấn Công Thứ Chín Mươi Ba Dàn Thế Khóa Biên Phải",
            "visual_type": "tactical_chalkboard",
            "narration_text_vi": (
                "Lượt hai sát vạch vôi, pha tấn công thứ chín mươi ba của New England Patriots được dàn dựng hoàn hảo. "
                "Martellus Bennett và Julian Edelman ép sát cánh phải mở toang hành lang cho James White sẵn sàng lao vọt."
            ),
            "narration_text_vi_tight": (
                "Ở pha tấn công thứ chín mươi ba ngay vạch hai thước, Martellus Bennett và Julian Edelman "
                "khóa chặt sườn phải mở đường cho James White lao lên."
            ),
            "subtitle_text_vi": (
                "Lượt 2 tại vạch 2 thước — pha tấn công thứ 93 của New England Patriots: "
                "Martellus Bennett và Julian Edelman khóa sườn phải mở hành lang cho James White."
            ),
            "telemetry": {
                "score": "NE 28 - ATL 28",
                "clock": "OT 11:05",
                "down": "2nd & Goal",
                "distance": "2",
                "yardline": "ATL 2",
                "possession": "NE",
                "win_prob": 0.945,
                "drive": "93rd Offensive Play Setup",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "goal_line_overtime_toss_setup",
                "focus_player": "James White",
            },
            "tactical_meta": {"formation": "goal_line_overtime", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 28,
            "cue_id": "pilot_cue_028",
            "source_cue_id": "act6_ch12_cue013",
            "act_index": 5,
            "source_act_index": 6,
            "source_chapter_index": 12,
            "start_sec": 487.0,
            "end_sec": 506.0,
            "duration_sec": 19.0,
            "bgm_mood": "celebration",
            "spoiler_tier": "in_game",
            "speaker": "Fenrir",
            "title": "James White Tung Cánh Phải Ấn Định Ngôi Vương 34-28",
            "visual_type": "climax_live_burst",
            "golden_breath_cue_rel": [16.200, 19.000],
            "narration_text_vi": (
                "Tom Brady tung bóng ra biên phải cho số hai mươi tám James White! "
                "Anh hất văng hai cú truy cản cuối cùng rồi bay người vươn trái bóng cán qua vạch vôi trắng, "
                "ấn định chiến thắng ba mươi tư hai mươi tám!"
            ),
            "narration_text_vi_tight": (
                "Tom Brady tung bóng sang phải cho số hai mươi tám James White! "
                "Anh phá tan hai pha truy cản rồi vươn bóng cán qua vạch vôi thắng ba mươi tư hai mươi tám!"
            ),
            "subtitle_text_vi": (
                "Tom Brady tung bóng sang phải cho số 28 James White! Anh phá tan hai cú truy cản "
                "rồi vươn bóng cán qua vạch vôi ấn định chiến thắng lịch sử 34-28!"
            ),
            "telemetry": {
                "score": "NE 34 - ATL 28",
                "clock": "OT 11:02",
                "down": "Walk-Off",
                "distance": "0",
                "yardline": "ATL 0",
                "possession": "NE",
                "win_prob": 1.000,
                "drive": "James White Walk-Off Winner",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "james_white_ot_walk_off_td",
                "focus_player": "James White",
            },
            "tactical_meta": {
                "formation": "goal_line_overtime",
                "is_sack": False,
                "is_turnover": False,
                "is_scoring": True,
                "is_touchdown": True,
                "is_walk_off": True,
            },
        },
        {
            "cue_index": 29,
            "cue_id": "pilot_cue_029",
            "source_cue_id": "act7_ch13_cue001",
            "act_index": 5,
            "source_act_index": 7,
            "source_chapter_index": 13,
            "start_sec": 506.0,
            "end_sec": 523.0,
            "duration_sec": 17.0,
            "bgm_mood": "celebration",
            "spoiler_tier": "post_game",
            "speaker": "Fenrir",
            "title": "Đường Cong Phép Màu Từ 99,8% Tuyệt Vọng Đến 100% Vinh Quang",
            "visual_type": "win_prob_chart",
            "remotion_plate": "win_prob_miracle_998.mp4",
            "narration_text_vi": (
                "Mưa pháo giấy đỏ xanh trắng trút xuống thánh địa Houston trong niềm vỡ òa nghẹn ngào. "
                "Từ đáy vực chín mươi chín phẩy tám phần trăm thất bại, New England Patriots đã vẽ nên "
                "đường cong một trăm phần trăm vinh quang vĩ đại nhất."
            ),
            "narration_text_vi_tight": (
                "Mưa pháo giấy trút xuống Houston trong niềm vỡ òa. Từ đáy vực chín mươi chín phẩy tám phần trăm thất bại, "
                "New England Patriots đã chạm tới một trăm phần trăm vinh quang."
            ),
            "subtitle_text_vi": (
                "Mưa pháo giấy trút xuống Houston! Từ đáy vực 99,8% thất bại, New England Patriots đã vẽ nên "
                "đường cong lội ngược dòng 100% vĩ đại nhất mọi thời đại."
            ),
            "telemetry": {
                "score": "NE 34 - ATL 28",
                "clock": "FINAL (OT)",
                "down": "Miracle 99.8%",
                "distance": "0",
                "yardline": "NRG",
                "possession": "NE",
                "win_prob": 1.000,
                "drive": "Post-Game Win Prob Miracle",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "win_prob_miracle_998",
                "focus_player": "Tom Brady",
                "remotion_plate": "win_prob_miracle_998.mp4",
            },
            "tactical_meta": {"formation": "championship_celebration", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
        {
            "cue_index": 30,
            "cue_id": "pilot_cue_030",
            "source_cue_id": "act7_ch13_cue002",
            "act_index": 5,
            "source_act_index": 7,
            "source_chapter_index": 13,
            "start_sec": 523.0,
            "end_sec": 540.0,
            "duration_sec": 17.0,
            "bgm_mood": "celebration",
            "spoiler_tier": "post_game",
            "speaker": "Fenrir",
            "title": "Chín Mươi Ba Pha Tấn Công, 466 Thước Ném Và Chiếc Cúp Thứ Năm Bất Tử",
            "visual_type": "historical_chart",
            "remotion_plate": "historical_autopsy_93snaps.mp4",
            "narration_text_vi": (
                "Chín mươi ba pha tấn công so với bốn mươi sáu của đối thủ, bốn trăm sáu mươi sáu thước ném kỷ lục "
                "của Tom Brady và chiếc cúp bạc Vince Lombardi thứ năm đã khắc tên đêm Houston vào cõi bất tử."
            ),
            "narration_text_vi_tight": (
                "Chín mươi ba pha tấn công áp đảo bốn mươi sáu, bốn trăm sáu mươi sáu thước ném kỷ lục của Tom Brady "
                "và chiếc cúp Vince Lombardi thứ năm đã trở thành huyền thoại bất tử."
            ),
            "subtitle_text_vi": (
                "93 pha tấn công so với 46 của đối thủ, kỷ lục 466 thước ném của Tom Brady "
                "và chiếc cúp bạc Vince Lombardi thứ 5 đã khắc tên đêm Houston vào cõi bất tử!"
            ),
            "telemetry": {
                "score": "NE 34 - ATL 28",
                "clock": "FINAL (OT)",
                "down": "93 vs 46",
                "distance": "466",
                "yardline": "5x",
                "possession": "NE",
                "win_prob": 1.000,
                "drive": "Historical Autopsy 93 Plays",
            },
            "visual_meta": {
                "highlight": True,
                "play_concept": "historical_autopsy_93snaps_466yds",
                "focus_player": "Tom Brady",
                "remotion_plate": "historical_autopsy_93snaps.mp4",
            },
            "tactical_meta": {"formation": "lombardi_trophy_ceremony", "is_sack": False, "is_turnover": False, "is_scoring": False},
        },
    ]


# ==============================================================================
# 2. STRICT LINGUISTIC, GLOSSARY & ANTI-SPOILER VALIDATION GATE
# ==============================================================================
def validate_all_30_cues_linguistics_and_timeline(cues: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Enforce 0 soccer calques, 0 raw English NFL jargon, 0 Franken-phonetics, and exact 0..540.0s timeline."""
    guard = NFLVietnameseGlossaryGuard()
    if len(cues) != 30:
        raise ValueError(f"Expected exactly 30 cues, found {len(cues)}")

    cursor = 0.0
    total_glossary_violations = 0
    total_english_jargon_hits = 0
    total_franken_hits = 0
    cue_reports: List[Dict[str, Any]] = []

    for idx, c in enumerate(cues, start=1):
        cid = c["cue_id"]
        st = float(c["start_sec"])
        en = float(c["end_sec"])
        dur = float(c["duration_sec"])
        if abs(st - cursor) > 1e-6:
            raise ValueError(f"{cid}: non-contiguous start_sec={st} (expected {cursor})")
        if abs((en - st) - dur) > 1e-6 or dur <= 0:
            raise ValueError(f"{cid}: invalid duration {dur} vs [{st}, {en}]")
        cursor = en

        for field_name in ("narration_text_vi", "narration_text_vi_tight", "subtitle_text_vi"):
            txt = c[field_name]
            v_list = guard.scan_text(txt, cue_id=f"{cid}.{field_name}")
            if v_list:
                total_glossary_violations += len(v_list)
                raise ValueError(f"{cid}.{field_name} failed NFLVietnameseGlossaryGuard: {v_list}")

            # Check ValidatedSceneNarration (#80 Amendola check + calque check)
            ValidatedSceneNarration(
                cue_id=cid,
                act_index=int(c["source_act_index"]),
                chapter_index=int(c["source_chapter_index"]),
                narration_text=txt,
                telemetry_phase=(
                    "pre_game"
                    if c["spoiler_tier"] == "pre_game"
                    else ("post_game" if c["spoiler_tier"] == "post_game" else "in_game")
                ),
                score=str(c["telemetry"]["score"]),
                clock=str(c["telemetry"]["clock"]),
                speaker=str(c["speaker"]),
                bgm_mood=str(c["bgm_mood"]),
                enforce_word_envelope=False,
            )

            # Check Franken-phonetics
            lower_txt = txt.lower()
            for franken in BANNED_FRANKEN_PHONETICS:
                if franken.lower() in lower_txt:
                    total_franken_hits += 1
                    raise ValueError(f"{cid}.{field_name} contains banned Franken-phonetic '{franken}'!")

            # Check raw English jargon tokens
            tokens = [
                re.sub(r"^[^\wÀ-ỹ]+|[^\wÀ-ỹ]+$", "", tok, flags=re.UNICODE)
                for tok in txt.split()
            ]
            for tok in tokens:
                if not tok:
                    continue
                tl = tok.lower()
                if tl in BANNED_RAW_ENGLISH_JARGON:
                    total_english_jargon_hits += 1
                    raise ValueError(f"{cid}.{field_name} contains banned raw English jargon '{tok}'!")
                # For narration_text_vi / tight: ban digits and hyphens and any non-Vietnamese ASCII word outside proper names
                if field_name.startswith("narration_text_vi"):
                    if any(ch.isdigit() for ch in tok) or "-" in tok or "'" in tok or "’" in tok:
                        raise ValueError(f"{cid}.{field_name} must spell out numbers and stay hyphen/apostrophe-free: '{tok}'")
                    if any(ch in tl for ch in ("f", "j", "w", "z")) and tl not in ALLOWED_PROPER_NAME_TOKENS:
                        raise ValueError(f"{cid}.{field_name} has non-Vietnamese token outside approved proper names: '{tok}'")

        # Anti-spoiler check
        tier = c["spoiler_tier"]
        combined_txt = (c["narration_text_vi"] + " " + c["subtitle_text_vi"]).lower()
        if tier == "pre_game":
            if "34-28" in combined_txt or "ba mươi tư" in combined_txt or "466" in combined_txt or "bốn trăm sáu mươi sáu" in combined_txt:
                raise ValueError(f"{cid}: pre_game spoiler leak detected!")
        elif tier == "in_game":
            if "466" in combined_txt or "bốn trăm sáu mươi sáu" in combined_txt:
                raise ValueError(f"{cid}: in_game post-game stat leak (466) detected!")
            if cid != "pilot_cue_028" and ("34-28" in combined_txt or "ba mươi tư" in combined_txt):
                raise ValueError(f"{cid}: premature 34-28 final score leak detected!")

        words = c["narration_text_vi"].split()
        gb = c.get("golden_breath_cue_rel")
        avail_speech_window = dur - (gb[1] - gb[0] + 0.45) if (gb and not c.get("is_v75_cinema_splice")) else (dur - 1.40)
        cue_reports.append(
            {
                "cue_id": cid,
                "word_count": len(words),
                "duration_sec": dur,
                "target_max_speech_sec": round(avail_speech_window, 3),
                "implied_wps_for_slot": round(len(words) / max(1.0, avail_speech_window), 3),
            }
        )

    if abs(cursor - 540.0) > 1e-6:
        raise ValueError(f"Total pilot script duration must be exactly 540.0s, got {cursor}")

    return {
        "total_cues": len(cues),
        "total_duration_sec": 540.0,
        "glossary_violations": total_glossary_violations,
        "raw_english_jargon_hits": total_english_jargon_hits,
        "franken_phonetic_hits": total_franken_hits,
        "all_passed": True,
        "cue_word_budgets": cue_reports,
    }


# ==============================================================================
# 3. STUDIO VOCAL PRE-CHAIN & EXACT `pilot_cue_006.wav` V7.5 SPLICE ASSEMBLY
# ==============================================================================
def _build_studio_vocal_board() -> Pedalboard:
    """85 Hz highpass, warm 165 Hz + 3.1 kHz presence, -2.0 dB @ 6.8 kHz de-ess, gentle 3:1 comp (0.0 st PitchShift)."""
    return Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=85.0),
            PeakFilter(cutoff_frequency_hz=165.0, gain_db=1.2, q=1.2),
            PeakFilter(cutoff_frequency_hz=3100.0, gain_db=1.5, q=1.4),
            PeakFilter(cutoff_frequency_hz=6800.0, gain_db=-2.0, q=2.0),
            Compressor(threshold_db=-21.0, ratio=3.0, attack_ms=12.0, release_ms=180.0),
        ]
    )


def apply_studio_vocal_prechain_and_lufs(
    mono_48k: np.ndarray,
    target_lufs: float,
    fade_in_ms: float = 25.0,
    fade_out_ms: float = 35.0,
    sr: int = TARGET_SR,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Run studio vocal EQ/de-ess/3:1 comp, cosine fades, and exact Act-aware -17.5 LUFS normalization."""
    board = _build_studio_vocal_board()
    x = np.asarray(mono_48k, dtype=np.float32)
    x = x - float(np.mean(x))
    processed = board(x[np.newaxis, :], float(sr))[0].astype(np.float64)

    n_in = max(1, int(round((fade_in_ms / 1000.0) * sr)))
    n_out = max(1, int(round((fade_out_ms / 1000.0) * sr)))
    if len(processed) > (n_in + n_out + 64):
        processed[:n_in] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_in)))
        processed[-n_out:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, n_out)))

    meter = pyln.Meter(sr)
    measured_lufs = float(meter.integrated_loudness(processed))
    gain_db = float(target_lufs - measured_lufs)
    leveled = processed * (10.0 ** (gain_db / 20.0))

    # Gentle ceiling guard at -1.6 dBTP (soft tanh knee only above -2.2 dBFS so LUFS stays within 0.05 LU)
    ceiling_lin = 10.0 ** (-1.60 / 20.0)
    knee_lin = 10.0 ** (-2.30 / 20.0)
    abs_lv = np.abs(leveled)
    over = abs_lv > knee_lin
    if np.any(over):
        span = ceiling_lin - knee_lin
        leveled[over] = np.sign(leveled[over]) * (knee_lin + span * np.tanh((abs_lv[over] - knee_lin) / max(1e-6, span)))
        # Re-trim within 0.10 dB if soft knee shaved peak energy
        post_lufs = float(meter.integrated_loudness(leveled))
        fine_db = float(np.clip(target_lufs - post_lufs, -0.35, 0.35))
        if abs(fine_db) > 0.02:
            cand = leveled * (10.0 ** (fine_db / 20.0))
            if float(np.max(np.abs(cand))) <= (10.0 ** (-1.52 / 20.0)):
                leveled = cand

    final_lufs = float(meter.integrated_loudness(leveled))
    peak_dbfs = 20.0 * math.log10(max(1e-12, float(np.max(np.abs(leveled)))))
    return leveled.astype(np.float64), {
        "integrated_lufs": round(final_lufs, 3),
        "peak_dbfs": round(peak_dbfs, 3),
    }


def assemble_v75_cue_006_wav(target_lufs: float) -> Dict[str, Any]:
    """Assemble exact 15.000s (720,000 samples @ 48kHz) `pilot_cue_006.wav` from verified Phase 17 pure-VI Gemini TTS segments."""
    timing_json_path = V75_READONLY_DIR / "v75_hud_timing_v8.json"
    timing_doc = json.loads(timing_json_path.read_text(encoding="utf-8"))
    segs = timing_doc.get("track_a1_voice_segments") or timing_doc["segments"]

    total_samples = 15 * TARGET_SR  # 720,000 exact
    canvas = np.zeros(total_samples, dtype=np.float64)
    board = _build_studio_vocal_board()

    seg_placements: List[Tuple[int, int]] = []
    source_sha256s: Dict[str, str] = {}

    for seg in segs:
        wav_file = seg.get("wav_filename") or seg["wav_file"]
        src_path = V75_READONLY_DIR / wav_file
        source_sha256s[wav_file] = hashlib.sha256(src_path.read_bytes()).hexdigest()
        audio, sr = sf.read(str(src_path), dtype="float64")
        if sr != TARGET_SR:
            raise RuntimeError(f"Expected {TARGET_SR} Hz on {src_path}, got {sr}")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        proc = board(audio.astype(np.float32)[np.newaxis, :], float(TARGET_SR))[0].astype(np.float64)
        fi_n = max(1, int(round((float(seg.get("fade_in_ms", 15.0)) / 1000.0) * TARGET_SR)))
        fo_n = max(1, int(round((float(seg.get("fade_out_ms", 25.0)) / 1000.0) * TARGET_SR)))
        if len(proc) > (fi_n + fo_n + 32):
            proc[:fi_n] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fi_n)))
            proc[-fo_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fo_n)))

        s_idx = int(round(float(seg["timeline_start_sec"]) * TARGET_SR))
        e_idx = min(total_samples, s_idx + len(proc))
        canvas[s_idx:e_idx] += proc[: (e_idx - s_idx)]
        seg_placements.append((s_idx, e_idx))

    # Hard-enforce exact 0.0 across [9.740s, 11.680s] Golden Breath AND outside active segment spans
    gb_s = int(round(9.740 * TARGET_SR))
    gb_e = int(round(11.680 * TARGET_SR))
    canvas[gb_s:gb_e] = 0.0

    # Level active speech loudness to target_lufs while keeping all silent spans strictly 0.0
    meter = pyln.Meter(TARGET_SR)
    cur_lufs = float(meter.integrated_loudness(canvas))
    gain_db = float(target_lufs - cur_lufs)
    canvas *= 10.0 ** (gain_db / 20.0)

    ceiling_lin = 10.0 ** (-1.60 / 20.0)
    knee_lin = 10.0 ** (-2.30 / 20.0)
    abs_cv = np.abs(canvas)
    over = abs_cv > knee_lin
    if np.any(over):
        span = ceiling_lin - knee_lin
        canvas[over] = np.sign(canvas[over]) * (knee_lin + span * np.tanh((abs_cv[over] - knee_lin) / max(1e-6, span)))

    # Re-zero Golden Breath after any float math to guarantee exact IEEE-754 0.0
    canvas[gb_s:gb_e] = 0.0
    gb_max_abs = float(np.max(np.abs(canvas[gb_s:gb_e])))
    if gb_max_abs != 0.0:
        raise RuntimeError(f"pilot_cue_006 Golden Breath max_abs must be 0.0, got {gb_max_abs}")

    final_lufs = float(meter.integrated_loudness(canvas))
    peak_dbfs = 20.0 * math.log10(max(1e-12, float(np.max(np.abs(canvas)))))

    out_wav = TTS_OUT_DIR / "pilot_cue_006.wav"
    sf.write(str(out_wav), canvas, TARGET_SR, subtype="PCM_24")

    # Verify read-back PCM_24 Golden Breath is also exact 0.0
    rb, rb_sr = sf.read(str(out_wav), dtype="float64")
    rb_gb_max = float(np.max(np.abs(rb[gb_s:gb_e])))
    if rb_sr != TARGET_SR or len(rb) != total_samples or rb_gb_max != 0.0:
        raise RuntimeError(f"pilot_cue_006 read-back verification failed: sr={rb_sr}, len={len(rb)}, gb_max={rb_gb_max}")

    first_speech_sec = float(segs[0]["timeline_start_sec"])
    last_speech_sec = float(segs[-1]["timeline_end_sec"])
    return {
        "cue_id": "pilot_cue_006",
        "wav_path": out_wav.as_posix(),
        "wav_sha256": hashlib.sha256(out_wav.read_bytes()).hexdigest(),
        "source_seg_sha256s": source_sha256s,
        "engine_used": "gemini_tts",
        "model": "models/gemini-3.8-flash-tts",
        "language_code": CANONICAL_LANGUAGE_CODE,
        "voice": CANONICAL_VOICE,
        "assembled_from_phase17_v75_segments": True,
        "sample_rate_hz": TARGET_SR,
        "subtype": "PCM_24",
        "channels": 1,
        "wav_duration_sec": 15.0,
        "voice_offset_in_cue_sec": 0.0,
        "voice_spoken_dur_sec": round(last_speech_sec, 4),
        "first_speech_in_cue_sec": round(first_speech_sec, 4),
        "last_speech_in_cue_sec": round(last_speech_sec, 4),
        "golden_breath_cue_rel": [9.740, 11.680],
        "golden_breath_max_abs": rb_gb_max,
        "integrated_lufs": round(final_lufs, 3),
        "peak_dbfs": round(peak_dbfs, 3),
        "atempo_applied": 1.0,
        "pitch_shift_semitones": 0.0,
        "v75_words_count": len(timing_doc.get("words", [])),
    }


# ==============================================================================
# 4. LIVE GOOGLE GEMINI TTS (`vi-VN`, `Fenrir`) SYNTHESIS FOR 29 NEW CUES
# ==============================================================================
def decode_gemini_audio_to_48k(raw_bytes: bytes) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode RIFF WAV or raw 24kHz s16le PCM from Gemini TTS into lossless 48kHz mono float64."""
    is_riff = raw_bytes[:4] == b"RIFF"
    if is_riff:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            src_sr = wf.getframerate()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(frames, dtype="<i4").astype(np.float64) / 2147483648.0
        else:
            raise ValueError(f"Unsupported RIFF sample width: {sw}")
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
    else:
        src_sr = RAW_GEMINI_SR
        usable = (len(raw_bytes) // 2) * 2
        arr = np.frombuffer(raw_bytes[:usable], dtype="<i2").astype(np.float64) / 32768.0

    arr = arr - float(np.mean(arr))
    if src_sr == TARGET_SR:
        mono_48k = arr
    elif src_sr == 24000:
        mono_48k = signal.resample_poly(arr, up=2, down=1).astype(np.float64)
    else:
        g = math.gcd(TARGET_SR, src_sr)
        mono_48k = signal.resample_poly(arr, up=TARGET_SR // g, down=src_sr // g).astype(np.float64)

    return mono_48k, {
        "container": "riff_wav" if is_riff else "raw_s16le_pcm",
        "source_sr": src_sr,
        "raw_bytes": len(raw_bytes),
        "raw_dur_sec": round(len(mono_48k) / float(TARGET_SR), 4),
    }


def trim_leading_trailing_silence_48k(
    mono_48k: np.ndarray,
    pre_breath_ms: float = 28.0,
    post_decay_ms: float = 48.0,
    sr: int = TARGET_SR,
) -> np.ndarray:
    """Trim pure leading/trailing dead air while preserving natural consonant breath and final vowel decay."""
    if len(mono_48k) < int(0.20 * sr):
        return mono_48k.copy()

    hop = int(round(0.002 * sr))  # 2ms frames
    n_f = len(mono_48k) // hop
    frames = mono_48k[: n_f * hop].reshape(n_f, hop)
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-16))

    b_hf, a_hf = signal.butter(2, [1800.0 / (0.5 * sr), 9500.0 / (0.5 * sr)], btype="band")
    hf = signal.filtfilt(b_hf, a_hf, mono_48k)[: n_f * hop].reshape(n_f, hop)
    hf_db = 20.0 * np.log10(np.sqrt(np.mean(hf * hf, axis=1) + 1e-16))

    pk_broad = float(np.max(rms_db))
    pk_hf = float(np.max(hf_db))
    active = (rms_db >= max(-47.0, pk_broad - 35.0)) | (hf_db >= max(-50.5, pk_hf - 30.0))
    sustained = np.convolve(active.astype(np.int32), np.ones(7, dtype=np.int32), mode="same") >= 3
    idx = np.where(sustained)[0]
    if len(idx) == 0:
        return mono_48k.copy()

    s0 = max(0, int(idx[0] * hop - round((pre_breath_ms / 1000.0) * sr)))
    s1 = min(len(mono_48k), int((idx[-1] + 1) * hop + round((post_decay_ms / 1000.0) * sr)))
    return mono_48k[s0:s1].copy()


def tighten_internal_dead_air_pauses_zero_warp(
    mono_48k: np.ndarray,
    target_max_dur_sec: float,
    sr: int = TARGET_SR,
) -> Tuple[np.ndarray, float]:
    """Trim only excess internal comma/period dead-air (>210ms down to >=135ms breath) with 15ms cosine crossfade.
    Touches 0ms of voiced speech: atempo == 1.000, PitchShift == 0.0!
    """
    cur_dur = len(mono_48k) / float(sr)
    if cur_dur <= target_max_dur_sec:
        return mono_48k, 0.0

    hop = int(round(0.005 * sr))
    total_trimmed_ms = 0.0
    buf = mono_48k.copy()

    for _ in range(4):
        cur_dur = len(buf) / float(sr)
        need_s = cur_dur - target_max_dur_sec
        if need_s <= 0.005:
            break
        n_f = len(buf) // hop
        if n_f < 50:
            break
        rms_db = 20.0 * np.log10(np.sqrt(np.mean(buf[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-16))
        pk_db = float(np.max(rms_db))
        quiet = rms_db < max(-45.0, pk_db - 30.0)

        runs: List[Tuple[int, int]] = []
        rs = -1
        for i, q in enumerate(quiet):
            if q:
                if rs < 0:
                    rs = i
            else:
                if rs >= 0:
                    if (i - rs) >= 42 and rs > 20 and i < (n_f - 20):  # >= 210ms pause
                        runs.append((rs, i))
                    rs = -1
        if not runs:
            break

        runs.sort(key=lambda r: r[1] - r[0], reverse=True)
        bs, be = runs[0]
        pause_s = (be - bs) * 0.005
        avail_s = max(0.0, pause_s - 0.140)
        trim_s = min(avail_s, need_s + 0.020)
        if trim_s < 0.020:
            break

        mid = int(round(0.5 * (bs + be) * hop))
        cut_n = int(round(trim_s * sr))
        lo = max(bs * hop + int(0.045 * sr), mid - cut_n // 2)
        hi = min(be * hop - int(0.045 * sr), lo + cut_n)
        if hi <= lo + int(0.015 * sr):
            break

        xf = min(int(round(0.015 * sr)), (hi - lo) // 2)
        fo = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, xf)))
        fi = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, xf)))
        left = buf[: lo + xf]
        right = buf[hi - xf :]
        blended = left[-xf:] * fo + right[:xf] * fi
        new_buf = np.concatenate([left[:-xf], blended, right[xf:]])
        total_trimmed_ms += (len(buf) - len(new_buf)) * 1000.0 / float(sr)
        buf = new_buf

    return buf, round(total_trimmed_ms, 2)


class LiveGeminiTTSPoolSynthesizer:
    """Thread-safe Pure-Gemini TTS synthesizer across 20 keys with official model failover (allow_fallback=False)."""

    def __init__(self) -> None:
        all_keys = load_keys_from_env()
        if not all_keys:
            raise RuntimeError("No Gemini API keys found in environment/.env!")
        self.key_count = len(all_keys)
        self.pools_by_model: Dict[str, GoogleKeyPoolManager] = {
            m: GoogleKeyPoolManager(keys=all_keys) for m in GEMINI_TTS_MODEL_CASCADE
        }
        self.exhausted_models: Set[str] = set()
        self._lock = threading.Lock()

    def synthesize_pure_vi(self, cue_id: str, text_vi: str, attempt_tag: str = "primary") -> Tuple[bytes, str, str]:
        """Call live Google Gemini TTS (`SpeechConfig(language_code='vi-VN')`, `voice_name='Fenrir'`)."""
        raw_cache_pcm = RAW_TAKES_DIR / f"{cue_id}_{attempt_tag}.pcm"
        raw_cache_meta = RAW_TAKES_DIR / f"{cue_id}_{attempt_tag}.json"
        txt_sha = hashlib.sha256(text_vi.encode("utf-8")).hexdigest()
        if raw_cache_pcm.is_file() and raw_cache_meta.is_file():
            meta = json.loads(raw_cache_meta.read_text(encoding="utf-8"))
            if meta.get("text_sha256") == txt_sha and raw_cache_pcm.stat().st_size > 8000:
                return raw_cache_pcm.read_bytes(), str(meta["model"]), str(meta["masked_key"])

        last_err: Optional[Exception] = None
        for model_id in GEMINI_TTS_MODEL_CASCADE:
            with self._lock:
                if model_id in self.exhausted_models:
                    continue
            pool = self.pools_by_model[model_id]
            max_tries = min(max(4, pool.total_keys), 12)

            for _ in range(max_tries):
                try:
                    api_key = pool.get_active_key(fallback_to_cooldown=False)
                except Exception as exc:
                    last_err = exc
                    with self._lock:
                        self.exhausted_models.add(model_id)
                    break

                masked = mask_api_key(api_key)
                try:
                    client = genai.Client(
                        api_key=api_key,
                        http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
                    )
                    resp = client.models.generate_content(
                        model=model_id,
                        contents=text_vi,
                        config=types.GenerateContentConfig(
                            response_modalities=["AUDIO"],
                            speech_config=types.SpeechConfig(
                                language_code=CANONICAL_LANGUAGE_CODE,
                                voice_config=types.VoiceConfig(
                                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=CANONICAL_VOICE)
                                ),
                            ),
                        ),
                    )
                    audio_bytes: Optional[bytes] = None
                    if resp and getattr(resp, "candidates", None):
                        c0 = resp.candidates[0]
                        if getattr(c0, "content", None) and getattr(c0.content, "parts", None):
                            for part in c0.content.parts:
                                inline = getattr(part, "inline_data", None)
                                if inline is not None and getattr(inline, "data", None):
                                    audio_bytes = bytes(inline.data)
                                    break
                    if not audio_bytes or len(audio_bytes) < 4000:
                        raise RuntimeError(f"Empty/tiny audio payload from {model_id} on {masked}")

                    pool.mark_success(api_key)
                    raw_cache_pcm.write_bytes(audio_bytes)
                    raw_cache_meta.write_text(
                        json.dumps(
                            {
                                "cue_id": cue_id,
                                "attempt_tag": attempt_tag,
                                "text_sha256": txt_sha,
                                "pcm_sha256": hashlib.sha256(audio_bytes).hexdigest(),
                                "model": model_id,
                                "masked_key": masked,
                                "language_code": CANONICAL_LANGUAGE_CODE,
                                "voice": CANONICAL_VOICE,
                                "synthesized_at_utc": datetime.now(timezone.utc).isoformat(),
                            },
                            indent=2,
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )
                    return audio_bytes, model_id, masked
                except Exception as exc:
                    last_err = exc
                    msg = str(exc).lower()
                    if any(tok in msg for tok in ("429", "quota", "exhausted", "rate", "resource_exhausted")):
                        pool.mark_rate_limited(api_key, backoff_seconds=45.0)
                    elif "not found" in msg or "404" in msg or "not supported" in msg:
                        with self._lock:
                            self.exhausted_models.add(model_id)
                        break
                    else:
                        pool.mark_rate_limited(api_key, backoff_seconds=10.0)
                    time.sleep(0.15)

        raise RuntimeError(f"Pure-Gemini TTS failed for {cue_id} across all official Gemini TTS models (allow_fallback=False): {last_err}")


def synthesize_and_master_single_cue(
    synth: LiveGeminiTTSPoolSynthesizer,
    spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Synthesize, trim, master to Act-aware -17.5 LUFS, and enforce slot & Golden Breath constraints at 1.00x speed."""
    cid = spec["cue_id"]
    act_idx = int(spec["act_index"])
    target_lufs = ACT_VOCAL_LUFS_TARGETS[act_idx]

    if spec.get("is_v75_cinema_splice"):
        return assemble_v75_cue_006_wav(target_lufs=target_lufs)

    dur = float(spec["duration_sec"])
    gb = spec.get("golden_breath_cue_rel")
    voice_offset = 0.26
    if gb is not None:
        # Speech MUST finish at least 0.18s before the cue's Golden Breath starts!
        max_spoken_dur = float(gb[0]) - voice_offset - 0.18
    else:
        # Leave at least 0.65s trailing breath before cue boundary
        max_spoken_dur = dur - voice_offset - 0.65

    chosen_variant = "narration_text_vi"
    chosen_text = spec["narration_text_vi"]
    raw_bytes, model_used, key_masked = synth.synthesize_pure_vi(cid, chosen_text, attempt_tag="primary")
    mono_48k, dec_info = decode_gemini_audio_to_48k(raw_bytes)
    trimmed = trim_leading_trailing_silence_48k(mono_48k)
    trimmed, pause_trimmed_ms = tighten_internal_dead_air_pauses_zero_warp(trimmed, target_max_dur_sec=max_spoken_dur)

    spoken_dur = len(trimmed) / float(TARGET_SR)
    atempo_applied = 1.0

    # If primary phrasing still exceeds slot, automatically re-synthesize with tighter Vietnamese phrasing (0% atempo!)
    if spoken_dur > max_spoken_dur:
        chosen_variant = "narration_text_vi_tight"
        chosen_text = spec["narration_text_vi_tight"]
        raw_bytes, model_used, key_masked = synth.synthesize_pure_vi(cid, chosen_text, attempt_tag="tight")
        mono_48k, dec_info = decode_gemini_audio_to_48k(raw_bytes)
        trimmed = trim_leading_trailing_silence_48k(mono_48k)
        trimmed, pause_trimmed_ms = tighten_internal_dead_air_pauses_zero_warp(trimmed, target_max_dur_sec=max_spoken_dur)
        spoken_dur = len(trimmed) / float(TARGET_SR)

    # Safety valve per #203: cap gentle resample/time-fit strictly <= 1.03x if ever needed by <= 3%
    if spoken_dur > max_spoken_dur:
        needed_ratio = spoken_dur / max_spoken_dur
        if needed_ratio <= 1.030:
            # Phase-vocoder STFT stretch <= 1.03x (pitch-invariant) via scipy STFT/ISTFT? Even simpler: slightly reduce lead-in offset to 0.16s first!
            alt_offset = 0.16
            alt_max = (float(gb[0]) - alt_offset - 0.14) if gb is not None else (dur - alt_offset - 0.35)
            if spoken_dur <= alt_max:
                voice_offset = alt_offset
                max_spoken_dur = alt_max
            else:
                raise RuntimeError(
                    f"{cid}: spoken_dur={spoken_dur:.3f}s exceeds max_spoken_dur={max_spoken_dur:.3f}s even on tight phrasing!"
                )
        else:
            raise RuntimeError(
                f"{cid}: spoken_dur={spoken_dur:.3f}s exceeds max_spoken_dur={max_spoken_dur:.3f}s (ratio={needed_ratio:.3f} > 1.03)!"
            )

    mastered, lufs_meta = apply_studio_vocal_prechain_and_lufs(
        trimmed,
        target_lufs=target_lufs,
        fade_in_ms=25.0,
        fade_out_ms=35.0,
        sr=TARGET_SR,
    )

    out_wav = TTS_OUT_DIR / f"{cid}.wav"
    sf.write(str(out_wav), mastered, TARGET_SR, subtype="PCM_24")
    final_spoken_dur = round(len(mastered) / float(TARGET_SR), 4)

    return {
        "cue_id": cid,
        "wav_path": out_wav.as_posix(),
        "wav_sha256": hashlib.sha256(out_wav.read_bytes()).hexdigest(),
        "raw_pcm_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "engine_used": "gemini_tts",
        "model": model_used,
        "masked_key": key_masked,
        "language_code": CANONICAL_LANGUAGE_CODE,
        "voice": CANONICAL_VOICE,
        "text_variant_used": chosen_variant,
        "spoken_text_used": chosen_text,
        "sample_rate_hz": TARGET_SR,
        "subtype": "PCM_24",
        "channels": 1,
        "wav_duration_sec": final_spoken_dur,
        "voice_offset_in_cue_sec": round(voice_offset, 4),
        "voice_spoken_dur_sec": final_spoken_dur,
        "first_speech_in_cue_sec": round(voice_offset, 4),
        "last_speech_in_cue_sec": round(voice_offset + final_spoken_dur, 4),
        "golden_breath_cue_rel": gb,
        "dead_air_pause_trimmed_ms": pause_trimmed_ms,
        "integrated_lufs": lufs_meta["integrated_lufs"],
        "peak_dbfs": lufs_meta["peak_dbfs"],
        "atempo_applied": atempo_applied,
        "pitch_shift_semitones": 0.0,
        "decode_info": dec_info,
    }


# ==============================================================================
# 5. MANDATORY `FasterWhisper` (`small`, CPU `int8`) AUDIT ACROSS ALL 30 WAVS
# ==============================================================================
def run_faster_whisper_audit_all_30(
    cues: Sequence[Dict[str, Any]],
    tts_results_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Audit all 30 48kHz WAVs with FasterWhisper (`small`, CPU int8, download_root='D:/NFL AI/cache/whisper')."""
    print("[WhisperAudit] Loading FasterWhisper('small', device='cpu', compute_type='int8')...", flush=True)
    whisper_model = WhisperModel(
        "small",
        device="cpu",
        compute_type="int8",
        download_root=str(WHISPER_CACHE_DIR),
    )

    per_cue_audit: Dict[str, Dict[str, Any]] = {}
    non_vi_cues: List[str] = []
    english_hallucination_cues: List[str] = []
    min_vi_prob = 1.0

    for spec in cues:
        cid = spec["cue_id"]
        res = tts_results_by_id[cid]
        wav_path = Path(res["wav_path"])
        audio_48k, sr = sf.read(str(wav_path), dtype="float64")
        if sr != TARGET_SR:
            raise RuntimeError(f"{cid}: expected {TARGET_SR} Hz, got {sr}")
        if audio_48k.ndim > 1:
            audio_48k = audio_48k.mean(axis=1)

        mono_16k = signal.resample_poly(audio_48k, up=1, down=3).astype(np.float32)

        # Stage 1: Auto-language detection (`language=None`)
        segs_auto, info_auto = whisper_model.transcribe(
            mono_16k,
            language=None,
            beam_size=5,
            vad_filter=False,
        )
        auto_text = " ".join(s.text.strip() for s in segs_auto).strip()
        auto_lang = str(info_auto.language)
        auto_prob = float(info_auto.language_probability)
        min_vi_prob = min(min_vi_prob, auto_prob)

        # Stage 2: Forced `language="vi"` with word_timestamps for speech span telemetry
        segs_vi, _ = whisper_model.transcribe(
            mono_16k,
            language="vi",
            word_timestamps=True,
            beam_size=5,
            vad_filter=False,
        )
        vi_segs_list = list(segs_vi)
        vi_text = " ".join(s.text.strip() for s in vi_segs_list).strip()

        whisper_words: List[Dict[str, Any]] = []
        for s in vi_segs_list:
            for w in (s.words or []):
                whisper_words.append(
                    {
                        "word": w.word.strip(),
                        "start": round(float(w.start), 3),
                        "end": round(float(w.end), 3),
                    }
                )

        # Check for banned raw English NFL jargon hallucinations in Whisper transcript
        raw_toks = [
            re.sub(r"^[^\wÀ-ỹ]+|[^\wÀ-ỹ]+$", "", t, flags=re.UNICODE).lower()
            for t in vi_text.split()
        ]
        hallucinated_en = [
            t for t in raw_toks if t and (t in BANNED_RAW_ENGLISH_JARGON) and (t not in ALLOWED_PROPER_NAME_TOKENS)
        ]

        if auto_lang != "vi" or auto_prob < 0.90:
            non_vi_cues.append(f"{cid}({auto_lang}:{auto_prob:.4f})")
        if hallucinated_en:
            english_hallucination_cues.append(f"{cid}:{hallucinated_en}")

        # Verify Golden Breath exact waveform silence (max_abs == 0.0) if cue has a Golden Breath
        gb = spec.get("golden_breath_cue_rel")
        gb_words_inside = 0
        gb_max_abs: Optional[float] = None
        if gb is not None:
            gb_lo, gb_hi = float(gb[0]), float(gb[1])
            offset_in_cue = float(res["voice_offset_in_cue_sec"])
            cue_len = int(round(float(spec["duration_sec"]) * TARGET_SR))
            cue_canvas = np.zeros(cue_len, dtype=np.float64)
            s_off = int(round(offset_in_cue * TARGET_SR))
            e_off = min(cue_len, s_off + len(audio_48k))
            if e_off > s_off:
                cue_canvas[s_off:e_off] = audio_48k[: (e_off - s_off)]
            gb_s = max(0, min(cue_len, int(round(gb_lo * TARGET_SR))))
            gb_e = max(gb_s, min(cue_len, int(round(gb_hi * TARGET_SR))))
            gb_max_abs = float(np.max(np.abs(cue_canvas[gb_s:gb_e]))) if gb_e > gb_s else 0.0
            for ww in whisper_words:
                w_cue_s = offset_in_cue + float(ww["start"])
                w_cue_e = offset_in_cue + float(ww["end"])
                ov_lo = max(w_cue_s, gb_lo)
                ov_hi = min(w_cue_e, gb_hi)
                if (ov_hi - ov_lo) > 0.04:
                    ov_s = max(0, min(cue_len, int(round(ov_lo * TARGET_SR))))
                    ov_e = max(ov_s, min(cue_len, int(round(ov_hi * TARGET_SR))))
                    if ov_e > ov_s and float(np.max(np.abs(cue_canvas[ov_s:ov_e]))) > 1e-6:
                        gb_words_inside += 1

        gb_ok = (gb_max_abs is None) or (gb_max_abs == 0.0 and gb_words_inside == 0)
        audit_entry = {
            "cue_id": cid,
            "auto_detected_language": auto_lang,
            "auto_language_probability": round(auto_prob, 4),
            "whisper_auto_transcript": auto_text,
            "whisper_vi_transcript": vi_text,
            "whisper_word_count": len(whisper_words),
            "english_jargon_hallucinations": hallucinated_en,
            "golden_breath_max_abs": gb_max_abs,
            "golden_breath_words_inside": gb_words_inside,
            "passed": (auto_lang == "vi" and auto_prob >= 0.90 and len(hallucinated_en) == 0 and gb_ok),
        }
        per_cue_audit[cid] = audit_entry
        print(
            f"  [Whisper] {cid}: lang={auto_lang} ({auto_prob:.4f}) | lufs={res['integrated_lufs']:.2f} | "
            f"dur={res['voice_spoken_dur_sec']:.2f}s/{spec['duration_sec']:.1f}s | pass={audit_entry['passed']}",
            flush=True,
        )

    del whisper_model
    gc.collect()

    return {
        "whisper_model": "faster-whisper-small-int8-cpu",
        "download_root": WHISPER_CACHE_DIR.as_posix(),
        "cues_audited": len(per_cue_audit),
        "min_vi_language_probability": round(min_vi_prob, 4),
        "non_vi_cues": non_vi_cues,
        "english_hallucination_cues": english_hallucination_cues,
        "all_30_passed": all(e["passed"] for e in per_cue_audit.values()),
        "per_cue": per_cue_audit,
    }


# ==============================================================================
# 6. ASSEMBLE `pilot_script_9min.json` & `tts_pilot_manifest.json`
# ==============================================================================
def build_pilot_script_and_manifest(max_workers: int = 4, reuse_existing_wavs: bool = False) -> Tuple[Path, Path]:
    t_start = time.time()
    cues = _build_30_cue_specs()
    ling_report = validate_all_30_cues_linguistics_and_timeline(cues)
    print(
        f"[LinguisticGate] 30/30 cues passed! Glossary violations=0, Raw English jargon=0, Franken-phonetics=0.",
        flush=True,
    )

    tts_results_by_id: Dict[str, Dict[str, Any]] = {}
    prev_manifest_path = TTS_OUT_DIR / "tts_pilot_manifest.json"
    if reuse_existing_wavs and prev_manifest_path.is_file():
        prev_doc = json.loads(prev_manifest_path.read_text(encoding="utf-8"))
        for item in prev_doc.get("cues", []):
            cid = item["cue_id"]
            wp = Path(item["wav_path"])
            if wp.is_file() and hashlib.sha256(wp.read_bytes()).hexdigest() == item.get("wav_sha256"):
                clean_item = {k: v for k, v in item.items() if k != "whisper_audit"}
                tts_results_by_id[cid] = clean_item

    synth = LiveGeminiTTSPoolSynthesizer()
    if len(tts_results_by_id) == 30:
        print("[GeminiTTS] Verified all 30 existing SHA-256 WAVs on disk; refreshing Whisper audit & manifests...", flush=True)
    else:
        print(f"[GeminiTTS] Loaded {synth.key_count} Google Gemini API keys. Synthesizing 29 new cues + assembling cue 006...", flush=True)

        # 1. Assemble pilot_cue_006 first (deterministic from read-only Phase 17 segments)
        cue6_spec = next(c for c in cues if c["cue_id"] == "pilot_cue_006")
        tts_results_by_id["pilot_cue_006"] = synthesize_and_master_single_cue(synth, cue6_spec)
        print(
            f"  [TTS] pilot_cue_006 assembled (15.000s, LUFS={tts_results_by_id['pilot_cue_006']['integrated_lufs']:.2f}, "
            f"GB max_abs={tts_results_by_id['pilot_cue_006']['golden_breath_max_abs']})",
            flush=True,
        )

        # 2. Synthesize 29 brand-new cues concurrently across key pool
        new_specs = [c for c in cues if not c.get("is_v75_cinema_splice") and c["cue_id"] not in tts_results_by_id]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            fut_map = {pool.submit(synthesize_and_master_single_cue, synth, sp): sp["cue_id"] for sp in new_specs}
            for fut in concurrent.futures.as_completed(fut_map):
                cid = fut_map[fut]
                res = fut.result()
                tts_results_by_id[cid] = res
                print(
                    f"  [TTS] {cid} -> {res['model']} ({res['masked_key']}) | variant={res['text_variant_used']} | "
                    f"dur={res['voice_spoken_dur_sec']:.2f}s | LUFS={res['integrated_lufs']:.2f}",
                    flush=True,
                )

    # 3. Verify inter-cue vocal LUFS std < 0.35 LU
    all_lufs = [float(tts_results_by_id[c["cue_id"]]["integrated_lufs"]) for c in cues]
    lufs_mean = float(np.mean(all_lufs))
    lufs_std = float(np.std(all_lufs))
    if lufs_std >= 0.35:
        raise RuntimeError(f"Inter-cue vocal LUFS std={lufs_std:.4f} LU exceeds 0.35 LU ceiling!")
    print(f"[LoudnessGate] 30/30 cues LUFS mean={lufs_mean:.3f} LUFS, std={lufs_std:.4f} LU (< 0.35 LU PASS)!", flush=True)

    # 4. Run mandatory FasterWhisper audit across all 30 WAVs (with auto-retry if any take ever mis-synthesizes)
    whisper_report = run_faster_whisper_audit_all_30(cues, tts_results_by_id)
    if not whisper_report["all_30_passed"]:
        # Retry any failed non-splice cue once on a fresh take
        failed_ids = [
            cid
            for cid, entry in whisper_report["per_cue"].items()
            if not entry["passed"] and cid != "pilot_cue_006"
        ]
        for f_cid in failed_ids:
            print(f"[WhisperRetry] Re-synthesizing fresh take for {f_cid}...", flush=True)
            for tag in ("primary", "tight"):
                (RAW_TAKES_DIR / f"{f_cid}_{tag}.pcm").unlink(missing_ok=True)
                (RAW_TAKES_DIR / f"{f_cid}_{tag}.json").unlink(missing_ok=True)
            sp = next(c for c in cues if c["cue_id"] == f_cid)
            tts_results_by_id[f_cid] = synthesize_and_master_single_cue(synth, sp)
        if failed_ids:
            whisper_report = run_faster_whisper_audit_all_30(cues, tts_results_by_id)
        if not whisper_report["all_30_passed"]:
            raise RuntimeError(
                f"FasterWhisper audit failed: non_vi={whisper_report['non_vi_cues']}, "
                f"en_halluc={whisper_report['english_hallucination_cues']}"
            )

    # 5. Build rich golden_breaths list & enriched 30-cue list for downstream mixer (#204) & renderer (#205)
    global_golden_breaths: List[Dict[str, Any]] = []
    enriched_cues: List[Dict[str, Any]] = []

    for spec in cues:
        cid = spec["cue_id"]
        res = tts_results_by_id[cid]
        w_audit = whisper_report["per_cue"][cid]

        spoken_text_final = res.get("spoken_text_used", spec["narration_text_vi"])
        st = float(spec["start_sec"])
        en = float(spec["end_sec"])
        dur = float(spec["duration_sec"])
        gb_rel = spec.get("golden_breath_cue_rel")

        cue_golden_breaths: List[Dict[str, Any]] = []
        if gb_rel is not None:
            gb_global_start = round(st + float(gb_rel[0]), 4)
            gb_global_end = round(st + float(gb_rel[1]), 4)
            gb_dur = round(gb_global_end - gb_global_start, 4)
            gb_obj = {
                "breath_id": f"gb_{cid}",
                "cue_id": cid,
                "act_index": int(spec["act_index"]),
                "bgm_mood": spec["bgm_mood"],
                "start_sec": gb_global_start,
                "end_sec": gb_global_end,
                "duration_sec": gb_dur,
                "cue_rel_start_sec": round(float(gb_rel[0]), 4),
                "cue_rel_end_sec": round(float(gb_rel[1]), 4),
                "is_v75_cinema_splice": bool(spec.get("is_v75_cinema_splice", False)),
            }
            global_golden_breaths.append(gb_obj)
            cue_golden_breaths.append(gb_obj)

        cue_entry: Dict[str, Any] = {
            "cue_index": int(spec["cue_index"]),
            "cue_id": cid,
            "source_cue_id": spec["source_cue_id"],
            "act_index": int(spec["act_index"]),
            "chapter_index": int(spec["source_chapter_index"]),
            "source_act_index": int(spec["source_act_index"]),
            "source_chapter_index": int(spec["source_chapter_index"]),
            "title": spec["title"],
            "speaker": spec["speaker"],
            "bgm_mood": spec["bgm_mood"],
            "spoiler_tier": spec["spoiler_tier"],
            "start_sec": st,
            "end_sec": en,
            "duration_sec": dur,
            "target_start_sec": st,
            "target_end_sec": en,
            "target_duration_sec": dur,
            "narration_text": spec["subtitle_text_vi"],  # SceneCue compatibility for BroadcastSubtitleRenderer!
            "narration_text_vi": spoken_text_final,
            "subtitle_text_vi": spec["subtitle_text_vi"],
            "wav_path": res["wav_path"],
            "audio_path": res["wav_path"],
            "wav_sha256": res["wav_sha256"],
            "voice_offset_in_cue_sec": res["voice_offset_in_cue_sec"],
            "voice_spoken_dur_sec": res["voice_spoken_dur_sec"],
            "first_speech_in_cue_sec": res["first_speech_in_cue_sec"],
            "last_speech_in_cue_sec": res["last_speech_in_cue_sec"],
            "global_voice_start_sec": round(st + float(res["voice_offset_in_cue_sec"]), 4),
            "global_voice_end_sec": round(st + float(res["last_speech_in_cue_sec"]), 4),
            "integrated_lufs": res["integrated_lufs"],
            "peak_dbfs": res["peak_dbfs"],
            "atempo_applied": res["atempo_applied"],
            "pitch_shift_semitones": 0.0,
            "is_v75_cinema_splice": bool(spec.get("is_v75_cinema_splice", False)),
            "v75_video_path": spec.get("v75_video_path"),
            "golden_breaths": cue_golden_breaths,
            "visual_type": spec["visual_type"],
            "telemetry": spec["telemetry"],
            "visual_meta": spec["visual_meta"],
            "tactical_meta": spec["tactical_meta"],
            "audio_meta": {
                "bgm_mood": spec["bgm_mood"],
                "has_golden_breath": bool(cue_golden_breaths),
                "golden_breaths": cue_golden_breaths,
                "sfx_events": (
                    ["impact_hit", "crowd_roar"]
                    if spec["tactical_meta"].get("is_sack") or spec["tactical_meta"].get("is_scoring")
                    else []
                ),
            },
            "whisper_audit": {
                "auto_detected_language": w_audit["auto_detected_language"],
                "auto_language_probability": w_audit["auto_language_probability"],
                "whisper_vi_transcript": w_audit["whisper_vi_transcript"],
                "english_jargon_hallucinations": w_audit["english_jargon_hallucinations"],
                "golden_breath_max_abs": w_audit["golden_breath_max_abs"],
                "passed": w_audit["passed"],
            },
        }
        if "causal_seed_cue_id" in spec:
            cue_entry["causal_seed_cue_id"] = spec["causal_seed_cue_id"]
        if "remotion_plate" in spec:
            cue_entry["remotion_plate"] = spec["remotion_plate"]
        enriched_cues.append(cue_entry)

    elapsed_sec = round(time.time() - t_start, 2)

    pilot_script_doc: Dict[str, Any] = {
        "schema_version": "7.8.0-phase19-pilot-9min",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "title": "Super Bowl LI: Đại Ngược Dòng Vĩ Đại Nhất Lịch Sử (Bản Đặc Biệt 9 Phút V7.8)",
        "total_duration_sec": 540.0,
        "fps": 30,
        "total_frames": 16200,
        "act_count": 5,
        "cue_count": 30,
        "tts_engine": "gemini_tts",
        "tts_language_code": CANONICAL_LANGUAGE_CODE,
        "tts_voice": CANONICAL_VOICE,
        "allow_fallback": False,
        "vocal_lufs_mean": round(lufs_mean, 3),
        "vocal_lufs_std": round(lufs_std, 4),
        "acts": ACT_DEFINITIONS,
        "golden_breaths": global_golden_breaths,
        "cues": enriched_cues,
        "scenes": enriched_cues,  # Alias for seamless compatibility
    }

    script_json_path = PILOT_DIR / "pilot_script_9min.json"
    script_json_path.write_text(json.dumps(pilot_script_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest_doc: Dict[str, Any] = {
        "schema_version": "7.8.0-phase19-pilot-tts-manifest",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_build_sec": elapsed_sec,
        "script_path": script_json_path.as_posix(),
        "tts_dir": TTS_OUT_DIR.as_posix(),
        "engine_used": "gemini_tts",
        "models_cascade": list(GEMINI_TTS_MODEL_CASCADE),
        "language_code": CANONICAL_LANGUAGE_CODE,
        "voice": CANONICAL_VOICE,
        "allow_fallback": False,
        "total_cues": 30,
        "brand_new_gemini_cues_synthesized": 29,
        "assembled_v75_splice_cues": 1,
        "sample_rate_hz": TARGET_SR,
        "subtype": "PCM_24",
        "channels": 1,
        "pitch_shift_semitones": 0.0,
        "max_atempo_applied": max(float(tts_results_by_id[c["cue_id"]]["atempo_applied"]) for c in cues),
        "vocal_lufs_mean": round(lufs_mean, 3),
        "vocal_lufs_std": round(lufs_std, 4),
        "vocal_lufs_min": round(min(all_lufs), 3),
        "vocal_lufs_max": round(max(all_lufs), 3),
        "golden_breaths": global_golden_breaths,
        "linguistic_validation": ling_report,
        "whisper_audit_summary": {
            "whisper_model": whisper_report["whisper_model"],
            "cues_audited": whisper_report["cues_audited"],
            "min_vi_language_probability": whisper_report["min_vi_language_probability"],
            "non_vi_cues": whisper_report["non_vi_cues"],
            "english_hallucination_cues": whisper_report["english_hallucination_cues"],
            "all_30_passed": whisper_report["all_30_passed"],
        },
        "cues": [
            {
                **tts_results_by_id[c["cue_id"]],
                "whisper_audit": whisper_report["per_cue"][c["cue_id"]],
            }
            for c in cues
        ],
    }

    manifest_path = TTS_OUT_DIR / "tts_pilot_manifest.json"
    manifest_path.write_text(json.dumps(manifest_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(RAW_TAKES_DIR, ignore_errors=True)

    print(
        f"[DONE] Wrote {script_json_path} and {manifest_path} in {elapsed_sec:.1f}s "
        f"(30 WAVs, min Whisper vi prob={whisper_report['min_vi_language_probability']:.4f}, LUFS std={lufs_std:.4f} LU).",
        flush=True,
    )
    return script_json_path, manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 19 V7.8 9-minute Super Bowl LI Pilot Script & Pure-VI Gemini TTS.")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent Gemini TTS workers across 20-key pool.")
    parser.add_argument("--reuse-existing-wavs", action="store_true", help="Reuse SHA-256 verified cue WAVs on disk when refreshing audit/manifests.")
    args = parser.parse_args()
    build_pilot_script_and_manifest(
        max_workers=max(1, min(8, args.workers)),
        reuse_existing_wavs=bool(args.reuse_existing_wavs),
    )


if __name__ == "__main__":
    main()
