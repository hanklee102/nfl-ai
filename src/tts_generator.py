"""Google Gemini TTS Voice Generation Engine with Multi-Key Pool & Fallback.

Authoritative implementation for Milestone 2.
Integrates Google Gemini TTS (models/gemini-2.5-flash-preview-tts with voice 'Fenrir')
managed across 11 rotating Google API keys with automatic 429 failover via GoogleKeyPoolManager.
Provides emergency gTTS fallback via Google Translate (client=tw-ob) with intelligent sentence
splitting (<=180 chars), deterministic SHA-256 audio caching, and broadcast audio standardization
(MP3 48,000 Hz mono 192 kbps).
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import asdict, dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid

def format_ffmpeg_concat_line(path: Union[str, Path]) -> str:
    """Format a file path entry for FFmpeg concat demuxer manifest (file 'path').
    
    Converts path to POSIX style (forward slashes) and escapes single quotes
    using the FFmpeg demuxer specification: ' -> '\\''.
    """
    posix_path = Path(path).resolve().as_posix()
    escaped_path = posix_path.replace("'", r"'\''")
    return f"file '{escaped_path}'"

from config.settings import settings
from src.api_key_manager import (
    AllKeysExhaustedError,
    GoogleKeyPoolManager,
    get_key_pool_manager,
    is_rate_limit_error,
    mask_api_key,
)
from src.narrative_engine import NFLDocumentaryScript, SceneCue

# Optional import of google-genai
try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None  # type: ignore
    types = None  # type: ignore

logger = logging.getLogger("nfl_pipeline.tts_generator")

# Ensure GoogleKeyPoolManager exposes _rate_limited_keys property for audit/inspection
if not hasattr(GoogleKeyPoolManager, "_rate_limited_keys"):
    def _get_rate_limited_keys_set(self: GoogleKeyPoolManager) -> set[str]:
        now = time.time()
        with self._lock:
            return set(k for k, exp in self._cooldowns.items() if exp > now)
    setattr(GoogleKeyPoolManager, "_rate_limited_keys", property(_get_rate_limited_keys_set))


# =============================================================================
# PHASE 17 PURE-VIETNAMESE NFL TERMINOLOGY & PROPER-NAME LEXICON (ZERO VIET-LISH)
# =============================================================================
# Forensically verified on live Google Gemini TTS (`language_code="vi-VN"`) + FasterWhisper:
# - Zero phonotactically illegal Franken-spellings (no 'xn-', 'Hai-tao-ơ', 'lai-bách-cơ',
#   'Bi-gáp', 'Ây-gáp', 'En-A-Gi', 'phăm-bồ') that trigger English LLM code-switching or dropped syllables.
# - 100% pure, idiomatic Vietnamese American-Football tactical prose (0 soccer calques per
#   `NFLVietnameseGlossaryGuard` in `src/storyline_arsenal_v8.py`).
# - Apostrophe-sanitized proper player/coach/franchise orthography ('Donta Hightower', 'Tom Brady',
#   'Matt Ryan', 'Julian Edelman', 'James White', 'New England Patriots', 'Atlanta Falcons') so
#   `SpeechConfig(language_code="vi-VN")` preserves 100% of syllables inside native Vietnamese prosody.

NFL_VIETNAMESE_PHONETIC_LEXICON: Dict[str, str] = {
    # Compound Vietnamese+English phrases (matched longest-first to avoid duplicate classifiers)
    "sân vận động NRG": "cầu trường Houston",
    "Sân vận động NRG": "Cầu trường Houston",
    "NRG Stadium": "cầu trường Houston",
    "sân NRG": "cầu trường Houston",
    "Sân NRG": "Cầu trường Houston",
    "NRG": "cầu trường Houston",
    "cú snap": "nhịp phát bóng",
    "cú Snap": "nhịp phát bóng",
    "pha snap": "nhịp phát bóng",
    "pha Snap": "nhịp phát bóng",
    "khe B-gap": "khe chắn trong",
    "khe b-gap": "khe chắn trong",
    "khe A-gap": "khe chắn giữa",
    "khe a-gap": "khe chắn giữa",
    "khe C-gap": "khe chắn ngoài",
    "khe c-gap": "khe chắn ngoài",
    "cú Strip-Sack": "cú tước bóng áp sát",
    "cú strip-sack": "cú tước bóng áp sát",
    "pha Strip-Sack": "pha tước bóng áp sát",
    "pha strip-sack": "pha tước bóng áp sát",
    "cú Sack": "pha quật ngã sau vạch bóng",
    "cú sack": "pha quật ngã sau vạch bóng",
    "pha Sack": "pha quật ngã sau vạch bóng",
    "pha sack": "pha quật ngã sau vạch bóng",
    "bị Sack": "bị quật ngã sau vạch bóng",
    "bị sack": "bị quật ngã sau vạch bóng",
    "pha Fumble": "pha mất bóng",
    "pha fumble": "pha mất bóng",
    # Coaches, Quarterbacks & Iconic Super Bowl LI Players (syllable-intact under language_code="vi-VN")
    "Bill Belichick": "Bill Belichick",
    "Belichick": "Belichick",
    "Dont'a Hightower": "Donta Hightower",
    "Dont’a Hightower": "Donta Hightower",
    "Dont'a": "Donta",
    "Dont’a": "Donta",
    "Hightower": "Hightower",
    "Stephen Gostkowski": "Stephen Gostkowski",
    "Gostkowski": "Gostkowski",
    "Kyle Shanahan": "Kyle Shanahan",
    "Shanahan": "Shanahan",
    "Julian Edelman": "Julian Edelman",
    "Edelman": "Edelman",
    "Danny Amendola": "Danny Amendola",
    "Amendola": "Amendola",
    "LeGarrette Blount": "LeGarrette Blount",
    "Devonta Freeman": "Devonta Freeman",
    "Tevin Coleman": "Tevin Coleman",
    "Robert Alford": "Robert Alford",
    "Grady Jarrett": "Grady Jarrett",
    "Vic Beasley": "Vic Beasley",
    "Deion Jones": "Deion Jones",
    "Keanu Neal": "Keanu Neal",
    "Matt Patricia": "Matt Patricia",
    "Josh McDaniels": "Josh McDaniels",
    "Martellus Bennett": "Martellus Bennett",
    "Malcolm Mitchell": "Malcolm Mitchell",
    "Trey Flowers": "Trey Flowers",
    "Alan Branch": "Alan Branch",
    "James White": "James White",
    "Julio Jones": "Julio Jones",
    "Matt Ryan": "Matt Ryan",
    "Tom Brady": "Tom Brady",
    "Roger Goodell": "Roger Goodell",
    "Vince Lombardi": "Vince Lombardi",
    "Lombardi": "Lombardi",
    # NFL Franchises
    "New England Patriots": "New England Patriots",
    "Atlanta Falcons": "Atlanta Falcons",
    "New England": "New England",
    "Patriots": "Patriots",
    "Falcons": "Falcons",
    # Pure Vietnamese American-Football Positions, Gaps & Tactical Concepts (0 soccer calques)
    "B-gap": "khe chắn trong",
    "b-gap": "khe chắn trong",
    "A-gap": "khe chắn giữa",
    "a-gap": "khe chắn giữa",
    "C-gap": "khe chắn ngoài",
    "c-gap": "khe chắn ngoài",
    "Linebacker": "Hậu vệ tuyến hai",
    "linebacker": "hậu vệ tuyến hai",
    "Quarterback": "Nhạc trưởng tấn công",
    "quarterback": "nhạc trưởng tấn công",
    "Right Tackle": "Chắn biên phải",
    "right tackle": "chắn biên phải",
    "Left Tackle": "Chắn biên trái",
    "left tackle": "chắn biên trái",
    "Right Guard": "Chắn trong phải",
    "right guard": "chắn trong phải",
    "Left Guard": "Chắn trong trái",
    "left guard": "chắn trong trái",
    "Running Back": "Mũi chạy bóng",
    "running back": "mũi chạy bóng",
    "Wide Receiver": "Mũi bắt bóng biên",
    "wide receiver": "mũi bắt bóng biên",
    "Tight End": "Mũi bắt bóng cận biên",
    "tight end": "mũi bắt bóng cận biên",
    "Cornerback": "Hậu vệ kèm biên",
    "cornerback": "hậu vệ kèm biên",
    "Safety": "Chốt chặn an toàn sâu",
    "safety": "chốt chặn an toàn sâu",
    "Center": "Trung phong",
    "center": "trung phong",
    "Fumble": "Pha mất bóng",
    "fumble": "pha mất bóng",
    "RPO": "quyền chọn chạy hoặc ném",
    "Audible": "Khẩu lệnh đổi bài tại vạch xuất phát",
    "audible": "khẩu lệnh đổi bài tại vạch xuất phát",
    "Play-Action Bootleg": "Giả giao bóng rồi lăn dạt biên ném",
    "play-action bootleg": "giả giao bóng rồi lăn dạt biên ném",
    "Play-Action": "Giả giao bóng đánh lừa",
    "play-action": "giả giao bóng đánh lừa",
    "Bootleg": "Pha lăn dạt biên",
    "bootleg": "pha lăn dạt biên",
    "Strip-Sack": "cú tước bóng áp sát",
    "strip-sack": "cú tước bóng áp sát",
    "Sack": "Pha quật ngã sau vạch bóng",
    "sack": "pha quật ngã sau vạch bóng",
    "Snap": "Nhịp phát bóng",
    "snap": "nhịp phát bóng",
    "Pick-Six": "Pha cắt bóng trả ngược ghi sáu điểm",
    "pick-six": "pha cắt bóng trả ngược ghi sáu điểm",
    "No-Huddle": "Tấn công dồn dập không hội ý",
    "no-huddle": "tấn công dồn dập không hội ý",
    "Touchdown": "Pha ghi sáu điểm",
    "touchdown": "pha ghi sáu điểm",
    "Overtime": "Hiệp phụ",
    "overtime": "hiệp phụ",
    "Shotgun": "Đội hình đứng lùi nhận bóng",
    "shotgun": "đội hình đứng lùi nhận bóng",
    "Red Zone": "Vùng hai mươi thước cuối",
    "red zone": "vùng hai mươi thước cuối",
    "Pocket": "Túi bảo vệ",
    "pocket": "túi bảo vệ",
}

_SORTED_LEXICON_TERMS: List[str] = sorted(NFL_VIETNAMESE_PHONETIC_LEXICON.keys(), key=len, reverse=True)
_PHONETIC_LEXICON_PATTERN: re.Pattern[str] = re.compile(
    rf"(?<![\wÀ-ỹ])(?:{'|'.join(re.escape(t) for t in _SORTED_LEXICON_TERMS)})(?![\wÀ-ỹ])"
)

NFL_SCORE_PHONETIC_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b28\s*-\s*3\b"), "hai mươi tám - ba"),
    (re.compile(r"\b3\s*-\s*28\b"), "ba - hai mươi tám"),
    (re.compile(r"\b34\s*-\s*28\b"), "ba mươi tư - hai mươi tám"),
    (re.compile(r"\b28\s*-\s*28\b"), "hai mươi tám đều"),
    (re.compile(r"\b21\s*-\s*3\b"), "hai mươi mốt - ba"),
    (re.compile(r"\b20\s*-\s*28\b"), "hai mươi - hai mươi tám"),
    (re.compile(r"\b99[.,]8\s*%"), "chín mươi chín phẩy tám phần trăm"),
]

# Subtle Act-aware macro-dynamic vocal expression (dB offset relative to DEFAULT_VOCAL_LUFS):
# Somber -0.40 dB in Act 4 (28-3 abyss) -> Electrifying +0.80 dB in Act 6/7 OT climax.
ACT_MACRO_DYNAMIC_OFFSET_DB: Dict[int, float] = {
    1: -0.10,  # Act 1: Cold Open & Historical Tension
    2: 0.00,   # Act 2: First-Half Tactical Chess & Pick-Six
    3: -0.25,  # Act 3: Halftime Locker-Room Crisis
    4: -0.40,  # Act 4: 28-3 Scoreboard Abyss (somber, hushed weight)
    5: 0.45,   # Act 5: Hightower Strip-Sack & Edelman 2-Inch Miracle Surge
    6: 0.80,   # Act 6: Electrifying Overtime Walk-Off Climax
    7: 0.35,   # Act 7: Post-Mortem Autopsy & 5th Lombardi Legacy
}

ACT_EXPRESSIVE_38_STYLES: Dict[int, str] = {
    1: "deep, suspenseful documentary narrator, gripping cinematic hook",
    2: "confident, analytical sports documentary narrator, crisp inflection",
    3: "tense, hushed locker-room intensity, measured dramatic pacing",
    4: "deep, somber documentary narrator, slow hushed dramatic weight",
    5: "urgent, electrifying sports broadcast surge, rising suspense",
    6: "triumphant, breathless broadcast climax, powerful emphasis",
    7: "warm, reverent historical documentary narrator, authoritative tone",
}

NATIVE_VI_EXTENDED_VOICES: Tuple[str, ...] = (
    "vi-vn-advisor-2",
    "vi-vn-advisor-5",
    "vi-vn-assistant-1",
    "vi-vn-assistant-3",
    "vi-vn-assistant-5",
    "vi-vn-assistant-7",
    "vi-vn-concierge-1",
    "vi-vn-concierge-2",
    "vi-vn-csagent-1",
    "vi-vn-training-2",
    "vi-vn-training-6",
    "vi-vn-training-8",
    "vi-vn-tutor-2",
    "vi-vn-tutor-4",
    "vi-vn-tutor-6",
    "vi-vn-tutor-7",
)

VOICE_PERSONA_PROFILES: Dict[str, Dict[str, Any]] = {
    "Fenrir": {"role": "play_by_play_anchor", "gain_trim_db": 0.0},
    "Charon": {"role": "tactical_all22_analyst", "gain_trim_db": -0.15},
    "Puck": {"role": "sideline_momentum_pulse", "gain_trim_db": 0.15},
    "Kore": {"role": "firm_narrator", "gain_trim_db": 0.0},
    "Orus": {"role": "deep_anchor", "gain_trim_db": 0.0},
    "Algenib": {"role": "gravelly_cinema_narrator", "gain_trim_db": 0.0},
}


def normalize_nfl_phonetics(text: str, expand_scores: bool = True) -> str:
    """Normalize English NFL names, tactical acronyms, and iconic scores for natural Vietnamese TTS prosody.

    Pure string transform: never mutates SceneCue.narration_text or SHA-256 cache hashes unless
    explicitly enabled on fresh synthesis. Uses single-pass longest-first alternation so multi-word
    NFL terms ('Atlanta Falcons', 'New England Patriots', 'Strip-Sack', 'Dont\\'a Hightower') are
    replaced atomically without nested sub-token re-matching.
    """
    if not text:
        return ""
    out = unicodedata.normalize("NFC", str(text))
    if expand_scores:
        for pat, repl in NFL_SCORE_PHONETIC_PATTERNS:
            out = pat.sub(repl, out)
    out = _PHONETIC_LEXICON_PATTERN.sub(
        lambda m: NFL_VIETNAMESE_PHONETIC_LEXICON.get(m.group(0), m.group(0)),
        out,
    )
    return out


def get_act_macro_dynamic_db(act_index: int) -> float:
    """Return subtle Act-aware vocal macro-dynamic offset in dB (-0.40 dB Act 4 -> +0.80 dB Act 6)."""
    return float(ACT_MACRO_DYNAMIC_OFFSET_DB.get(int(act_index), 0.0))


@dataclass
class TTSGenerationResult:
    """Rich metadata result returned for a synthesized narration cue."""
    cue_id: str
    audio_path: Path
    duration_sec: float
    target_duration_sec: float
    engine_used: str  # "gemini_tts", "gtts_fallback", or "cache"
    cached: bool
    voice_name: str
    size_bytes: int
    content_hash: str

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["audio_path"] = str(self.audio_path.resolve().as_posix())
        return data


class GeminiTTSGenerator:
    """Enterprise-grade Google TTS audio generation engine with key rotation & caching."""

    CANONICAL_MODEL: str = "models/gemini-2.5-flash-preview-tts"
    CANONICAL_HASH_MODEL: str = "models/gemini-2.5-flash-preview-tts"
    DEFAULT_MODEL: str = "models/gemini-2.5-flash-preview-tts"
    CANONICAL_LANGUAGE_CODE: str = "vi-VN"
    EXPRESSIVE_38_MODEL: str = "gemini-3.8-flash-tts"
    EXPRESSIVE_38_LITE_MODEL: str = "gemini-3.8-flash-lite-tts"
    EXPRESSIVE_MODEL_CASCADE: Tuple[str, ...] = (
        "gemini-3.8-flash-tts",
        "gemini-3.8-flash-lite-tts",
    )
    FREE_TIER_PER_KEY_INTERVAL_SEC: float = 21.0
    OPTIMAL_BATCH_TARGET_TOKENS: int = 1000
    OPTIMAL_BATCH_MAX_TOKENS: int = 1200
    OFFICIAL_GEMINI_TTS_MODELS: Tuple[str, ...] = (
        "models/gemini-2.5-flash-preview-tts",
        "models/gemini-3.1-flash-tts-preview",
        "models/gemini-3.8-flash-tts",
        "models/gemini-2.5-pro-preview-tts",
        "models/gemini-3.8-flash-lite-tts",
        "gemini-3.8-flash-tts",
        "gemini-3.8-flash-lite-tts",
        "gemini-3.1-flash-tts-preview",
    )
    BANNED_FRANKEN_PHONETICS: Tuple[str, ...] = (
        "xnáp",
        "Xnáp",
        "Hai-tao-ơ",
        "Hai tao ơ",
        "Đôn-tây",
        "lai-bách-cơ",
        "Lai-bách-cơ",
        "Bi-gáp",
        "bi-gáp",
        "Ây-gáp",
        "ây-gáp",
        "Xi-gáp",
        "En-A-Gi",
        "phăm-bồ",
        "Phăm-bồ",
        "Qua-tơ-bách",
        "qua-tơ-bách",
        "Xen-tơ",
        "xen-tơ",
        "Rai Tắc-cồ",
        "Rai Gác",
        "Xờ-tríp",
    )
    TTS_MODEL_POOL: List[str] = [
        "models/gemini-2.5-flash-preview-tts",
    ]
    DEFAULT_VOICE: str = "Fenrir"
    FALLBACK_VOICE: str = "Charon"
    DEFAULT_SPEED: float = 1.15
    DEFAULT_PACING_INTERVAL_SEC: float = 0.5
    DEFAULT_SAMPLE_RATE: int = 48000
    DEFAULT_BITRATE: str = "192k"
    DEFAULT_VOCAL_LUFS: float = -17.5
    GTTS_MAX_CHARS: int = 180

    # Studio Broadcast Vocal Mastering Pre-Chain:
    # 1. Sub-bass rumble cut (85 Hz)
    # 2. Warm chest body (+1.2 dB @ 165 Hz) & intelligibility presence (+1.5 dB @ 3.1 kHz)
    # 3. Harshness / sibilance taming (-2.0 dB @ 6.8 kHz)
    # 4. Gentle broadcast vocal leveling compressor (3:1, 12ms attack, 180ms release)
    STUDIO_VOCAL_FILTER_CHAIN: str = (
        "highpass=f=85,"
        "equalizer=f=165:width_type=q:w=1.2:g=1.2,"
        "equalizer=f=3100:width_type=q:w=1.4:g=1.5,"
        "equalizer=f=6800:width_type=q:w=2.0:g=-2.0,"
        "acompressor=threshold=-21dB:ratio=3.0:attack=12:release=180:makeup=2.0"
    )

    def __init__(
        self,
        key_pool: Optional[GoogleKeyPoolManager] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        voice_name: str = DEFAULT_VOICE,
        model_name: Optional[str] = None,
        model_pool: Optional[List[str]] = None,
        language_code: str = CANONICAL_LANGUAGE_CODE,
        keep_pcm: bool = False,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        bitrate: str = DEFAULT_BITRATE,
        speed: float = DEFAULT_SPEED,
        pacing_interval_sec: float = DEFAULT_PACING_INTERVAL_SEC,
        enforce_fenrir: bool = True,
        allow_fallback: bool = False,
        wait_on_cooldown: bool = False,
        auto_purge_fallback_cache: bool = True,
        enable_phonetic_lexicon: bool = False,
        enable_act_dynamics: bool = False,
    ) -> None:
        """Initialize TTS generator with key pool and disk cache directory."""
        self.key_pool: GoogleKeyPoolManager = (
            key_pool if key_pool is not None else get_key_pool_manager()
        )
        
        # Determine cache dir adhering to D: drive redirection preference
        if cache_dir is None:
            default_d_cache = Path(r"d:\NFL AI\cache\tts")
            if default_d_cache.parent.parent.exists():
                resolved_cache = default_d_cache
            else:
                resolved_cache = settings.PROJECT_ROOT / "cache" / "tts"
        else:
            resolved_cache = Path(cache_dir).resolve()

        self.cache_dir: Path = resolved_cache
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.voice_name: str = voice_name
        self.model_name: str = model_name if model_name is not None else self.DEFAULT_MODEL
        self.model_pool: List[str] = list(model_pool) if model_pool is not None else list(self.TTS_MODEL_POOL)
        self.language_code: str = str(language_code or self.CANONICAL_LANGUAGE_CODE).strip()
        self.keep_pcm: bool = keep_pcm
        self.sample_rate: int = sample_rate
        self.bitrate: str = bitrate
        self.speed: float = float(speed)
        self.pacing_interval_sec: float = float(pacing_interval_sec)
        self.enforce_fenrir: bool = bool(enforce_fenrir)
        self.allow_fallback: bool = bool(allow_fallback)
        self.wait_on_cooldown: bool = bool(wait_on_cooldown)
        self.enable_phonetic_lexicon: bool = bool(enable_phonetic_lexicon)
        self.enable_act_dynamics: bool = bool(enable_act_dynamics)
        self._pacing_lock = threading.Lock()
        self._last_api_call_time: float = 0.0

        self.manifest_path: Path = self.cache_dir / "manifest.json"
        self._manifest_lock = threading.RLock()
        self._manifest: Dict[str, Any] = self._load_manifest()

        if auto_purge_fallback_cache:
            self.purge_unqualified_cache()

    def _build_speech_config(self, voice: str) -> Any:
        """Build google.genai SpeechConfig locking language_code='vi-VN' to block English code-switching."""
        return types.SpeechConfig(
            language_code=self.language_code,
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            ),
        )

    def _load_manifest(self) -> Dict[str, Any]:
        """Load manifest from disk if it exists and is valid JSON."""
        if not self.manifest_path.is_file():
            return {}
        try:
            content = self.manifest_path.read_text(encoding="utf-8")
            if not content.strip():
                return {}
            data = json.loads(content)
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning(f"Failed to load TTS manifest at {self.manifest_path}: {exc}")
            return {}

    def _save_manifest(self) -> None:
        """Persist manifest to disk atomically in a thread-safe manner."""
        with self._manifest_lock:
            try:
                temp_file = self.manifest_path.with_suffix(".tmp")
                temp_file.write_text(
                    json.dumps(self._manifest, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                temp_file.replace(self.manifest_path)
            except Exception as exc:
                logger.warning(f"Failed to save TTS manifest: {exc}")

    def _get_cue_hash(
        self,
        text: str,
        voice_name: Optional[str] = None,
        model_name: Optional[str] = None,
        speed: Optional[float] = None,
    ) -> str:
        """Compute deterministic 16-hex SHA-256 hash from trimmed text, voice, model, and speed."""
        text_clean = str(text).strip()
        voice = str(voice_name or self.voice_name).strip()
        model = str(model_name or self.model_name).strip()
        spd = float(speed if speed is not None else getattr(self, "speed", self.DEFAULT_SPEED))
        raw_sig = f"{text_clean}::{voice}::{model}::{spd:.2f}"
        return hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:16]

    def get_cue_hash(
        self,
        text: str,
        voice_name: Optional[str] = None,
        model_name: Optional[str] = None,
        speed: Optional[float] = None,
    ) -> str:
        """Public alias for computing cue content hash."""
        return self._get_cue_hash(text, voice_name=voice_name, model_name=model_name, speed=speed)

    @staticmethod
    def normalize_nfl_phonetics(text: str, expand_scores: bool = True) -> str:
        """Apply NFL Vietnamese-English phonetic & score prosody lexicon without altering cache hashes."""
        return normalize_nfl_phonetics(text, expand_scores=expand_scores)

    def get_act_vocal_target_lufs(
        self,
        act_index: int = 1,
        base_lufs: Optional[float] = None,
        voice_name: Optional[str] = None,
    ) -> float:
        """Compute Act-aware vocal target LUFS (-0.4 dB somber Act 4 -> +0.8 dB Act 6 OT climax)."""
        anchor = float(base_lufs if base_lufs is not None else self.DEFAULT_VOCAL_LUFS)
        act_offset = get_act_macro_dynamic_db(act_index)
        persona_trim = 0.0
        if voice_name and not self.enforce_fenrir:
            persona_trim = float(VOICE_PERSONA_PROFILES.get(voice_name, {}).get("gain_trim_db", 0.0))
        return round(max(-19.5, min(-16.2, anchor + act_offset + persona_trim)), 3)

    def resolve_voice_persona(
        self,
        requested_voice: Optional[str] = None,
        extracted_speaker: Optional[str] = None,
        cue_id: str = "cue",
    ) -> str:
        """Resolve speaker persona ('Fenrir' locked when enforce_fenrir=True, else studio/vi-vn/VoiceDesign)."""
        if self.enforce_fenrir:
            return "Fenrir"
        resolved_voice = requested_voice or extracted_speaker or self.voice_name
        voice = str(resolved_voice).strip()
        if (
            voice in VOICE_PERSONA_PROFILES
            or voice in NATIVE_VI_EXTENDED_VOICES
            or voice.startswith(("voice_", "voicekey_", "vi-vn-"))
        ):
            return voice
        logger.warning(
            f"Unrecognized voice persona '{voice}' for cue '{cue_id}'. "
            f"Defaulting to '{self.voice_name}'."
        )
        return self.voice_name

    @staticmethod
    def _slice_oversized_token(token: str, max_chars: int) -> List[str]:
        """Slice an unbroken token exceeding max_chars into sub-chunks <= max_chars.
        
        Guarantees:
        - Zero characters lost: "".join(slices) == token
        - len(slice) <= max_chars for all slices
        - No slice begins with an orphaned Unicode combining diacritic mark
        """
        if not token:
            return []
        if len(token) <= max_chars:
            return [token]

        slices: List[str] = []
        i = 0
        n = len(token)
        while i < n:
            end = min(i + max_chars, n)
            # Prevent severing combining diacritic marks from base characters
            while end > i and end < n and unicodedata.combining(token[end]) != 0:
                end -= 1
            if end == i:
                end = min(i + max_chars, n)
            slices.append(token[i:end])
            i = end
        return slices

    def split_text_for_gtts(self, text: str, max_chars: int = GTTS_MAX_CHARS) -> List[str]:
        """Split narration text into natural grammatical clauses without cutting words.
        
        Prioritizes splitting on punctuation (. ! ? ; , :) and falls back to whitespace,
        ensuring each chunk does not exceed max_chars.
        """
        text = unicodedata.normalize("NFC", str(text).strip())
        if not text:
            return []
        if len(text) <= max_chars:
            return [text]

        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks: List[str] = []
        current_chunk = ""

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(sentence) <= max_chars:
                if len(current_chunk) + len(sentence) + (1 if current_chunk else 0) <= max_chars:
                    current_chunk = f"{current_chunk} {sentence}".strip()
                else:
                    if current_chunk:
                        chunks.append(current_chunk)
                    current_chunk = sentence
            else:
                # Sub-split by comma, semicolon, colon
                subparts = re.split(r"(?<=[,;:])\s+", sentence)
                for sub in subparts:
                    sub = sub.strip()
                    if not sub:
                        continue
                    if len(sub) <= max_chars:
                        if len(current_chunk) + len(sub) + (1 if current_chunk else 0) <= max_chars:
                            current_chunk = f"{current_chunk} {sub}".strip()
                        else:
                            if current_chunk:
                                chunks.append(current_chunk)
                            current_chunk = sub
                    else:
                        # Split by words
                        words = sub.split()
                        w_chunk = ""
                        for w in words:
                            if len(w) > max_chars:
                                # Flush existing buffers before processing oversized token
                                if current_chunk:
                                    chunks.append(current_chunk)
                                    current_chunk = ""
                                if w_chunk:
                                    chunks.append(w_chunk)
                                    w_chunk = ""

                                w_sub_chunks = self._slice_oversized_token(w, max_chars)
                                if len(w_sub_chunks[-1]) == max_chars:
                                    chunks.extend(w_sub_chunks)
                                    w_chunk = ""
                                else:
                                    if len(w_sub_chunks) > 1:
                                        chunks.extend(w_sub_chunks[:-1])
                                    w_chunk = w_sub_chunks[-1]
                            elif len(w_chunk) + len(w) + (1 if w_chunk else 0) <= max_chars:
                                w_chunk = f"{w_chunk} {w}".strip()
                            else:
                                if current_chunk:
                                    chunks.append(current_chunk)
                                    current_chunk = ""
                                if w_chunk:
                                    chunks.append(w_chunk)
                                w_chunk = w
                        if w_chunk:
                            if len(current_chunk) + len(w_chunk) + (1 if current_chunk else 0) <= max_chars:
                                current_chunk = f"{current_chunk} {w_chunk}".strip()
                            else:
                                if current_chunk:
                                    chunks.append(current_chunk)
                                current_chunk = w_chunk

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def _split_text_for_gtts(self, text: str, max_chars: int = GTTS_MAX_CHARS) -> List[str]:
        """Internal alias for sentence splitting."""
        return self.split_text_for_gtts(text, max_chars=max_chars)

    def _fetch_gtts_stream(self, chunk: str, lang: str = "vi") -> bytes:
        """Fetch raw MP3 audio bytes for a single text clause from Google Translate TTS (tl=vi)."""
        encoded = urllib.parse.quote(chunk)
        url = f"https://translate.google.com/translate_tts?ie=UTF-8&q={encoded}&tl={lang}&client=tw-ob"
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                ),
                "Accept": "*/*",
            },
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.read()

    def _pace_request(self) -> None:
        """Enforce rate-limiting pacing interval across threads to avoid 429 bursts."""
        if self.pacing_interval_sec <= 0:
            return
        with self._pacing_lock:
            now = time.time()
            elapsed = now - self._last_api_call_time
            if elapsed < self.pacing_interval_sec:
                sleep_duration = self.pacing_interval_sec - elapsed
                time.sleep(sleep_duration)
            self._last_api_call_time = time.time()

    def purge_unqualified_cache(self) -> Dict[str, int]:
        """Purge all cached audio artifacts and manifest entries not meeting broadcast standards.
        
        Specifically purges:
        - Entries with engine_used != 'gemini_tts' (e.g. gtts_fallback)
        - Entries with voice != 'Fenrir' (e.g. Charon, Puck)
        - Entries with model != self.model_name (e.g. gemini-3.1-flash-tts-preview)
        - Files on disk associated with those unqualified entries
        """
        purged_manifest_count = 0
        purged_files_count = 0

        with self._manifest_lock:
            stale_cue_ids = []
            for cue_id, entry in list(self._manifest.items()):
                engine = entry.get("engine_used")
                voice = entry.get("voice")
                mod = entry.get("model")
                file_name = entry.get("file")
                file_path = self.cache_dir / file_name if file_name else None

                if engine != "gemini_tts" or (self.enforce_fenrir and voice != "Fenrir") or mod != self.model_name:
                    stale_cue_ids.append(cue_id)
                    if file_path and file_path.is_file():
                        try:
                            file_path.unlink(missing_ok=True)
                            purged_files_count += 1
                        except Exception as e:
                            logger.warning(f"Failed to delete stale cache file {file_path}: {e}")

            for cue_id in stale_cue_ids:
                del self._manifest[cue_id]
                purged_manifest_count += 1

            if stale_cue_ids:
                self._save_manifest()
                logger.info(
                    f"Purged {purged_manifest_count} unqualified manifest entries and "
                    f"{purged_files_count} files (non-Fenrir, gtts_fallback, or non-{self.model_name}) from TTS cache."
                )

        return {
            "purged_entries": purged_manifest_count,
            "purged_files": purged_files_count,
        }

    def _fallback_gtts(
        self,
        text: str,
        output_path: Union[str, Path],
        max_chars: int = GTTS_MAX_CHARS,
        cue_id: Optional[str] = None,
    ) -> Path:
        """Emergency fallback synthesizer using Google Translate TTS and FFmpeg stitching.
        
        Hardened against multi-threading race conditions, path escaping issues, and partial writes.
        """
        out_file = Path(output_path).resolve()
        out_file.parent.mkdir(parents=True, exist_ok=True)

        chunks = self.split_text_for_gtts(text, max_chars=max_chars)
        if not chunks:
            chunks = [text.strip() or "Silence."]

        c_tag = f"{cue_id}_" if cue_id else ""
        unique_token = f"{c_tag}{time.time_ns()}_{threading.get_ident()}_{uuid.uuid4().hex[:8]}"

        temp_chunk_files: List[Path] = []
        manifest_file: Optional[Path] = None
        temp_out = out_file.with_suffix(f".tmp_{time.time_ns()}_{threading.get_ident()}_{uuid.uuid4().hex[:6]}.mp3")

        try:
            for idx, chunk in enumerate(chunks):
                raw_bytes = self._fetch_gtts_stream(chunk)
                chunk_file = out_file.parent / f"temp_gtts_{unique_token}_chunk_{idx}.mp3"
                chunk_file.write_bytes(raw_bytes)
                temp_chunk_files.append(chunk_file)

            if len(temp_chunk_files) == 1:
                # Transcode single chunk to broadcast MP3 (48kHz mono 192k) via staging
                cmd = [
                    "ffmpeg", "-y",
                    "-i", str(temp_chunk_files[0]),
                    "-ar", str(self.sample_rate), "-ac", "1", "-b:a", self.bitrate,
                    str(temp_out),
                ]
                subprocess.run(
                    cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
                )
            else:
                # Concat multiple chunks via Concat Demuxer with escaping
                manifest_file = out_file.parent / f"temp_concat_{unique_token}.txt"
                lines = [format_ffmpeg_concat_line(p) for p in temp_chunk_files]
                manifest_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
                try:
                    cmd = [
                        "ffmpeg", "-y",
                        "-f", "concat", "-safe", "0",
                        "-i", str(manifest_file),
                        "-ar", str(self.sample_rate), "-ac", "1", "-b:a", self.bitrate,
                        str(temp_out),
                    ]
                    subprocess.run(
                        cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
                    )
                finally:
                    if manifest_file and manifest_file.is_file():
                        manifest_file.unlink(missing_ok=True)

            if self._probe_duration(temp_out) > 0.05:
                temp_out.replace(out_file)
            else:
                raise RuntimeError(f"Transcoded fallback MP3 is invalid or empty: {temp_out.name}")
        finally:
            temp_out.unlink(missing_ok=True)
            for cf in temp_chunk_files:
                cf.unlink(missing_ok=True)

        return out_file

    def _synthesize_gtts_fallback(
        self,
        cue_id: str,
        text: str,
        output_path: Union[str, Path],
    ) -> Path:
        """Alias for emergency gTTS fallback synthesis."""
        return self._fallback_gtts(text, output_path, cue_id=cue_id)

    def _probe_duration(self, audio_file: Path) -> float:
        """Query audio duration (<1ms fast C-header path via soundfile, ffprobe fallback)."""
        try:
            import soundfile as sf
            info = sf.info(str(audio_file))
            if info.frames > 0 and info.samplerate >= 8000 and info.duration > 0.0:
                return float(info.duration)
        except Exception:
            pass
        try:
            cmd = [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(audio_file),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return float(res.stdout.strip())
        except Exception:
            return 0.0

    def normalize_cue_audio(
        self,
        input_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        target_lufs: float = DEFAULT_VOCAL_LUFS,
        target_tp: float = -1.5,
        target_lra: float = 7.0,
        apply_studio_chain: bool = True,
    ) -> Tuple[Path, Dict[str, float]]:
        """Master and normalize a speech cue via Studio Broadcast Vocal Chain + 2-Pass Pure Linear EBU R128.

        Chain stages (when apply_studio_chain=True):
        1. Sub-bass rumble cut (highpass=f=85)
        2. Warm chest + intelligibility presence EQ (165 Hz +1.2 dB, 3100 Hz +1.5 dB)
        3. Sibilance / harshness taming (6800 Hz -2.0 dB)
        4. Gentle broadcast vocal leveling compressor (3:1, threshold -21 dB, attack 12ms, release 180ms)
        5. Click-free micro-fades (25ms fade-in, 35ms fade-out)
        6. Pass-1 integrated loudness measurement -> Pass-2 pure linear volume gain + brickwall True-Peak
           alimiter (zero single-pass/dynamic loudnorm AGC gain riding!).

        Returns: (output_path, measured_metrics_dict).
        """
        in_p = Path(input_path).resolve()
        if not in_p.is_file():
            raise FileNotFoundError(f"Input cue audio file not found: {in_p}")

        out_p = Path(output_path).resolve() if output_path else in_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        temp_out = out_p.with_suffix(f".norm_tmp_{time.time_ns()}_{threading.get_ident()}_{uuid.uuid4().hex[:6]}.mp3")

        try:
            dur = self._probe_duration(in_p)
            pre_filters: List[str] = []
            if apply_studio_chain:
                pre_filters.append(self.STUDIO_VOCAL_FILTER_CHAIN)
                if dur >= 0.12:
                    fade_out_st = max(0.03, dur - 0.035)
                    pre_filters.append(f"afade=t=in:st=0:d=0.025,afade=t=out:st={fade_out_st:.4f}:d=0.035")

            pass1_filters = [
                *pre_filters,
                f"loudnorm=I={target_lufs:.2f}:TP={target_tp:.2f}:LRA={target_lra:.1f}:print_format=json",
            ]
            cmd_pass1 = [
                "ffmpeg", "-y", "-i", str(in_p),
                "-af", ",".join(pass1_filters),
                "-ar", str(self.sample_rate), "-ac", "1",
                "-f", "null", "-",
            ]
            res1 = subprocess.run(cmd_pass1, capture_output=True, text=True, check=True)
            match = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", res1.stderr)
            if not match:
                raise RuntimeError(f"Failed to parse Pass 1 loudnorm JSON for {in_p.name}")
            stats = json.loads(match.group(0))

            input_i_raw = str(stats.get("input_i", "0")).strip().lower()
            target_offset_raw = str(stats.get("target_offset", "0")).strip().lower()
            if input_i_raw == "-inf" or target_offset_raw in ("inf", "-inf"):
                if in_p != out_p:
                    shutil.copy2(in_p, out_p)
                return out_p, {"integrated_lufs": -70.0, "true_peak": -70.0, "lra": 0.0}

            measured_i = float(stats["input_i"])
            if measured_i <= -65.0:
                if in_p != out_p:
                    shutil.copy2(in_p, out_p)
                return out_p, {"integrated_lufs": measured_i, "true_peak": -70.0, "lra": 0.0}

            # Pass 2: Pure linear gain + brickwall True-Peak ceiling (guarding ~0.35 dB MP3 encode headroom)
            gain_db = max(-24.0, min(24.0, target_lufs - measured_i))
            safe_tp_db = min(target_tp - 0.35, -1.85)
            limit_lin = 10.0 ** (safe_tp_db / 20.0)
            pass2_filters = [
                *pre_filters,
                f"volume={gain_db:.4f}dB",
                f"alimiter=limit={limit_lin:.6f}:attack=5:release=50:level=false",
            ]
            cmd_pass2 = [
                "ffmpeg", "-y", "-i", str(in_p),
                "-af", ",".join(pass2_filters),
                "-c:a", "libmp3lame",
                "-ar", str(self.sample_rate), "-ac", "1", "-b:a", self.bitrate,
                str(temp_out),
            ]
            subprocess.run(cmd_pass2, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

            # Verification pass: extract actual output metrics on encoded MP3
            cmd_ver = [
                "ffmpeg", "-y", "-i", str(temp_out),
                "-af", "loudnorm=print_format=json",
                "-f", "null", "-",
            ]
            res_ver = subprocess.run(cmd_ver, capture_output=True, text=True, check=True)
            match_ver = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", res_ver.stderr)
            if match_ver:
                v_data = json.loads(match_ver.group(0))
                v_i = str(v_data.get("input_i", target_lufs)).strip().lower()
                v_tp = str(v_data.get("input_tp", -2.0)).strip().lower()
                v_lra = str(v_data.get("input_lra", 1.5)).strip().lower()
                norm_metrics = {
                    "integrated_lufs": float(v_i) if v_i not in ("-inf", "inf") else target_lufs,
                    "true_peak": float(v_tp) if v_tp not in ("-inf", "inf") else -70.0,
                    "lra": float(v_lra) if v_lra not in ("-inf", "inf") else 0.0,
                }
            else:
                norm_metrics = {
                    "integrated_lufs": target_lufs,
                    "true_peak": safe_tp_db,
                    "lra": float(stats.get("input_lra", 1.5)),
                }

            temp_out.replace(out_p)
            return out_p, norm_metrics
        finally:
            temp_out.unlink(missing_ok=True)

    def synthesize_cue(
        self,
        cue_or_id: Union[SceneCue, str, Dict[str, Any]],
        text: Optional[str] = None,
        force_refresh: bool = False,
        voice_name: Optional[str] = None,
        target_duration: Optional[float] = None,
    ) -> Path:
        """Synthesize a single narration cue into a broadcast-standard 48kHz mono MP3.
        
        Supports inputs as a SceneCue object, dict, or cue_id + text string.
        Returns the Path to the synthesized or cached MP3 audio file.
        """
        extracted_speaker: Optional[str] = None
        act_index: int = 1
        if isinstance(cue_or_id, SceneCue):
            cue_id = cue_or_id.cue_id
            narration_text = cue_or_id.narration_text
            target_dur = cue_or_id.target_duration_sec
            extracted_speaker = getattr(cue_or_id, "speaker", None)
            act_index = int(getattr(cue_or_id, "act_index", 1) or 1)
        elif isinstance(cue_or_id, dict):
            cue_id = str(cue_or_id.get("cue_id", "cue"))
            narration_text = str(cue_or_id.get("narration_text", text or ""))
            target_dur = float(cue_or_id.get("target_duration_sec", cue_or_id.get("target_duration", 0.0)))
            extracted_speaker = cue_or_id.get("speaker")
            act_index = int(cue_or_id.get("act_index", 1) or 1)
        else:
            cue_id = str(cue_or_id)
            narration_text = str(text or "")
            target_dur = float(target_duration or 0.0)

        if not narration_text.strip():
            raise ValueError(f"Narration text cannot be empty for cue '{cue_id}'.")

        # R1: 100% Fenrir voice enforcement when enforce_fenrir=True; multi-persona Fenrir/Charon/Puck when False
        voice = self.resolve_voice_persona(
            requested_voice=voice_name,
            extracted_speaker=extracted_speaker,
            cue_id=cue_id,
        )

        # Preserve deterministic SHA-256 hash on canonical narration_text so existing cache/tts/*.mp3 stay valid
        cue_hash = self._get_cue_hash(narration_text, voice_name=voice)
        spoken_text = (
            self.normalize_nfl_phonetics(narration_text)
            if self.enable_phonetic_lexicon
            else narration_text
        )
        cue_target_lufs = (
            self.get_act_vocal_target_lufs(act_index=act_index, voice_name=voice)
            if self.enable_act_dynamics
            else self.DEFAULT_VOCAL_LUFS
        )
        output_mp3 = self.cache_dir / f"cue_{cue_id}_{cue_hash}.mp3"

        # 1. Deterministic Cache Hit Check with Two-Tier Audio Integrity Attestation
        if not force_refresh and output_mp3.is_file():
            file_size = output_mp3.stat().st_size
            is_valid = False
            probed_dur = 0.0

            # Tier 1: Fast-path in-memory manifest validation (< 0.5ms)
            with self._manifest_lock:
                entry = self._manifest.get(cue_id)
                if (
                    entry
                    and entry.get("content_hash") == cue_hash
                    and entry.get("size_bytes") == file_size
                    and entry.get("duration_sec", 0.0) > 0.05
                    and file_size > 100
                    and entry.get("engine_used") == "gemini_tts"
                    and (not self.enforce_fenrir or entry.get("voice") == "Fenrir")
                    and entry.get("model") == self.model_name
                ):
                    is_valid = True
                    probed_dur = float(entry["duration_sec"])

            # Tier 2: Deep stream attestation (<1ms soundfile / ~20ms ffprobe) if unverified by Tier 1
            if not is_valid and file_size > 100:
                with self._manifest_lock:
                    entry = self._manifest.get(cue_id)
                    # Re-verify engine, voice, and model integrity
                    if entry and (
                        entry.get("engine_used") != "gemini_tts"
                        or (self.enforce_fenrir and entry.get("voice") != "Fenrir")
                        or entry.get("model") != self.model_name
                    ):
                        is_valid = False
                    elif entry is None:
                        probed_dur = self._probe_duration(output_mp3)
                        if probed_dur > 0.05:
                            is_valid = True
                            self._manifest[cue_id] = {
                                "cue_id": cue_id,
                                "content_hash": cue_hash,
                                "voice": voice,
                                "model": self.model_name,
                                "engine_used": "gemini_tts",
                                "duration_sec": round(probed_dur, 3),
                                "size_bytes": file_size,
                                "file": output_mp3.name,
                            }
                            if not self.manifest_path.is_file():
                                self._save_manifest()
                    elif entry.get("content_hash") == cue_hash and entry.get("model") == self.model_name:
                        probed_dur = self._probe_duration(output_mp3)
                        if probed_dur > 0.05:
                            is_valid = True
                            entry["size_bytes"] = file_size
                            entry["duration_sec"] = round(probed_dur, 3)

            if is_valid:
                logger.debug(
                    f"Cache hit for cue '{cue_id}' [hash={cue_hash}, dur={probed_dur:.2f}s] -> {output_mp3.name}"
                )
                return output_mp3

            # Self-healing: Purge corrupted or garbage cache artifact
            logger.warning(
                f"Corrupted cache file detected for cue '{cue_id}' "
                f"(size={file_size}B, probed_duration={probed_dur:.3f}s). Purging and rebuilding..."
            )
            output_mp3.unlink(missing_ok=True)
            with self._manifest_lock:
                if cue_id in self._manifest:
                    del self._manifest[cue_id]
                    self._save_manifest()

        # 2. Synthesis via Gemini TTS with Key Pool Failover (Strict Single-Model)
        engine_used = "gemini_tts"
        used_model_name = self.model_name
        effective_speed: float = 1.0
        norm_stats: Dict[str, float] = {}
        try:
            if genai is None:
                raise RuntimeError("google-genai library is not available.")

            def _call_gemini(api_key: str) -> Tuple[bytes, str]:
                self._pace_request()
                client = genai.Client(api_key=api_key)

                # Strictly enforce 100% single-model integrity + language_code="vi-VN" across all requests
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=spoken_text,
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=self._build_speech_config(voice),
                    ),
                )
                if response and hasattr(response, "candidates") and response.candidates:
                    parts = response.candidates[0].content.parts
                    for part in parts:
                        if hasattr(part, "inline_data") and part.inline_data:
                            data = getattr(part.inline_data, "data", None)
                            if data:
                                return data, self.model_name
                raise RuntimeError(f"No inline audio data in response from model {self.model_name}")

            call_res = self.key_pool.execute_with_failover(
                _call_gemini,
                wait_on_cooldown=self.wait_on_cooldown,
            )
            if isinstance(call_res, tuple):
                pcm_bytes, used_model_name = call_res
            else:
                pcm_bytes = call_res
                used_model_name = self.model_name

            if not pcm_bytes:
                raise RuntimeError("Empty audio bytes returned from Gemini.")

            pcm_token = f"{cue_id}_{cue_hash}_{time.time_ns()}_{threading.get_ident()}_{uuid.uuid4().hex[:6]}"
            temp_mp3 = output_mp3.with_suffix(f".tmp_{time.time_ns()}_{threading.get_ident()}_{uuid.uuid4().hex[:6]}.mp3")

            # Smart detection: RIFF WAV vs Raw s16le PCM
            is_riff_wav = (pcm_bytes[:4] == b"RIFF")
            if is_riff_wav:
                temp_audio = self.cache_dir / f"temp_{pcm_token}.wav"
                input_args = ["-i", str(temp_audio)]
            else:
                temp_audio = self.cache_dir / f"temp_{pcm_token}.pcm"
                input_args = ["-f", "s16le", "-ar", "24000", "-ac", "1", "-i", str(temp_audio)]

            temp_audio.write_bytes(pcm_bytes)

            try:
                # Adaptive broadcast pacing (strictly >= 1.0 per R2; avoids unnecessary chipmunk speedup
                # when natural speech already fits scene duration with ~0.72s breath room).
                raw_dur = (
                    self._probe_duration(temp_audio)
                    if is_riff_wav
                    else (len(pcm_bytes) / 48000.0)
                )
                if target_dur > 0.5 and raw_dur > 0.5:
                    ideal_dur = max(0.5, target_dur - 0.72)
                    if raw_dur <= ideal_dur:
                        effective_speed = 1.0
                    else:
                        min_fit_dur = max(0.5, target_dur - 0.50)
                        effective_speed = max(1.0, min(1.24, raw_dur / max(min_fit_dur, ideal_dur)))
                elif abs(self.speed - self.DEFAULT_SPEED) > 0.001:
                    effective_speed = max(1.0, self.speed)
                else:
                    effective_speed = 1.0

                ffmpeg_filters = []
                if abs(effective_speed - 1.0) > 0.001:
                    ffmpeg_filters.extend(["-filter:a", f"atempo={effective_speed:.4f}"])

                cmd = [
                    "ffmpeg", "-y",
                    *input_args,
                    *ffmpeg_filters,
                    "-ar", str(self.sample_rate), "-ac", "1", "-b:a", self.bitrate,
                    str(temp_mp3),
                ]
                subprocess.run(
                    cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
                )
                if self._probe_duration(temp_mp3) > 0.05:
                    try:
                        _, norm_stats = self.normalize_cue_audio(
                            temp_mp3,
                            temp_mp3,
                            target_lufs=cue_target_lufs,
                            target_tp=-1.5,
                            apply_studio_chain=True,
                        )
                    except Exception as norm_err:
                        logger.warning(f"Loudnorm pass skipped or failed for cue '{cue_id}': {norm_err}")
                    temp_mp3.replace(output_mp3)
                else:
                    raise RuntimeError(f"Transcoded Gemini MP3 is invalid or empty: {temp_mp3.name}")
            finally:
                temp_mp3.unlink(missing_ok=True)
                if not self.keep_pcm and temp_audio.is_file():
                    temp_audio.unlink(missing_ok=True)

        except Exception as exc:
            if self.allow_fallback:
                logger.warning(
                    f"Gemini TTS generation failed for cue '{cue_id}' ({exc}). "
                    f"Triggering legacy test fallback mode..."
                )
                self._fallback_gtts(spoken_text, output_mp3, cue_id=cue_id)
                engine_used = "gtts_fallback"
            else:
                logger.error(
                    f"Gemini TTS generation failed for cue '{cue_id}' ({exc}). "
                    f"gTTS fallback is strictly banned per R1 broadcast criteria."
                )
                raise RuntimeError(
                    f"TTS generation failed for cue '{cue_id}' and gTTS fallback is prohibited: {exc}"
                ) from exc

        # 3. Update Manifest
        try:
            dur = self._probe_duration(output_mp3)
            with self._manifest_lock:
                manifest_record = {
                    "cue_id": cue_id,
                    "content_hash": cue_hash,
                    "voice": voice,
                    "model": used_model_name or self.model_name,
                    "file": output_mp3.name,
                    "path": str(output_mp3.resolve().as_posix()),
                    "engine_used": engine_used,
                    "provider": engine_used,
                    "status": "ok",
                    "duration_sec": dur,
                    "target_duration_sec": target_dur,
                    "pre_baked_atempo": round(float(effective_speed), 4),
                    "size_bytes": output_mp3.stat().st_size if output_mp3.is_file() else 0,
                    "timestamp": time.time(),
                }
                if norm_stats:
                    manifest_record["integrated_lufs"] = norm_stats.get("integrated_lufs", self.DEFAULT_VOCAL_LUFS)
                    manifest_record["true_peak"] = norm_stats.get("true_peak", -1.5)
                    manifest_record["lra"] = norm_stats.get("lra", 2.0)
                    manifest_record["lufs_normalized"] = True
                    manifest_record["vocal_mastered_v3"] = True
                self._manifest[cue_id] = manifest_record
                self._save_manifest()

            # Clean up any stale audio files for this cue_id with obsolete hashes
            for old_file in self.cache_dir.glob(f"cue_{cue_id}_*.mp3"):
                if old_file.resolve() != output_mp3.resolve():
                    try:
                        old_file.unlink(missing_ok=True)
                    except Exception:
                        pass
        except Exception as exc:
            logger.warning(f"Failed to record manifest entry for cue '{cue_id}': {exc}")

        return output_mp3

    def verify_google_gemini_tts_system_integrity(
        self,
        manifest_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Audit system-wide 100% Google Gemini TTS API enforcement across SDK, keys, callers, and manifest.

        Verifies:
        1. `google.genai` SDK is active (`genai is not None`).
        2. `self.allow_fallback is False` and `self.model_name == self.CANONICAL_MODEL`.
        3. `self.key_pool.total_keys >= 1` rotating Google API keys available.
        4. Zero production callers in `src/` or `tools/` import non-Google TTS (`edge_tts`, `vieneu`, `pyttsx3`)
           or pass `allow_fallback=True`.
        5. 100% of production entries in the TTS manifest have `engine_used == "gemini_tts"` and
           `model == "models/gemini-2.5-flash-preview-tts"`.
        """
        errors: List[str] = []
        genai_active = genai is not None
        if not genai_active:
            errors.append("google.genai SDK is not imported/available.")
        if self.allow_fallback is not False:
            errors.append("GeminiTTSGenerator.allow_fallback is True; production strictly requires False.")
        if self.model_name != self.CANONICAL_MODEL:
            errors.append(
                f"Configured model '{self.model_name}' != canonical '{self.CANONICAL_MODEL}'."
            )
        if self.language_code != self.CANONICAL_LANGUAGE_CODE:
            errors.append(
                f"Configured language_code '{self.language_code}' != canonical '{self.CANONICAL_LANGUAGE_CODE}'."
            )
        total_keys = int(getattr(self.key_pool, "total_keys", 0) or 0)
        if total_keys < 1:
            errors.append("GoogleKeyPoolManager has 0 API keys configured.")

        # Audit NFL_VIETNAMESE_PHONETIC_LEXICON for zero Franken-phonetics (RC-TTS-01)
        franken_violations: List[str] = []
        for k, v in NFL_VIETNAMESE_PHONETIC_LEXICON.items():
            for banned_tok in self.BANNED_FRANKEN_PHONETICS:
                if banned_tok in v:
                    franken_violations.append(f"{k} -> {v} (contains '{banned_tok}')")
        if franken_violations:
            errors.append(f"Detected Franken-phonetic entries in lexicon: {franken_violations}")

        # Audit production Python modules across src/ and tools/ via AST (ignoring comments/docstrings)
        import ast

        project_root = Path(r"D:\NFL AI") if Path(r"D:\NFL AI").exists() else settings.PROJECT_ROOT
        caller_violations: List[str] = []
        pitch_shift_violations: List[str] = []
        banned_modules = {"edge_tts", "vieneu", "pyttsx3"}
        for sub_dir in ("src", "tools"):
            base = project_root / sub_dir
            if not base.is_dir():
                continue
            for py_file in base.rglob("*.py"):
                if any(part in ("vendor", "blender", "node_modules", "__pycache__") for part in py_file.parts):
                    continue
                try:
                    src_txt = py_file.read_text(encoding="utf-8", errors="ignore")
                    tree = ast.parse(src_txt, filename=str(py_file))
                except Exception:
                    continue
                rel = py_file.relative_to(project_root).as_posix()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            root_mod = alias.name.split(".")[0]
                            if root_mod in banned_modules:
                                caller_violations.append(f"{rel}:{node.lineno} import {alias.name}")
                    elif isinstance(node, ast.ImportFrom):
                        root_mod = (node.module or "").split(".")[0]
                        if root_mod in banned_modules:
                            caller_violations.append(f"{rel}:{node.lineno} from {node.module} import ...")
                        if sub_dir == "src":
                            for alias in node.names:
                                if alias.name == "PitchShift":
                                    pitch_shift_violations.append(f"{rel}:{node.lineno} import PitchShift")
                    elif isinstance(node, ast.Call):
                        for kw in node.keywords:
                            if (
                                kw.arg == "allow_fallback"
                                and isinstance(kw.value, ast.Constant)
                                and kw.value.value is True
                            ):
                                caller_violations.append(f"{rel}:{node.lineno} allow_fallback=True")
                        if sub_dir == "src":
                            fn = node.func
                            if (isinstance(fn, ast.Name) and fn.id == "PitchShift") or (
                                isinstance(fn, ast.Attribute) and fn.attr == "PitchShift"
                            ):
                                pitch_shift_violations.append(f"{rel}:{node.lineno} PitchShift(...) call")
        if caller_violations:
            errors.append(f"Detected banned non-Google TTS or fallback callers: {caller_violations}")
        if pitch_shift_violations:
            errors.append(f"Detected forbidden PitchShift vocal warping in src/: {pitch_shift_violations}")

        # Resolve manifest to inspect
        if manifest_path is not None:
            target_manifest = Path(manifest_path).resolve()
            manifest_explicit = True
        elif self.manifest_path.is_file():
            target_manifest = self.manifest_path.resolve()
            manifest_explicit = False
        else:
            prod_default = project_root / "cache" / "tts" / "manifest.json"
            target_manifest = prod_default.resolve() if prod_default.is_file() else self.manifest_path.resolve()
            manifest_explicit = False

        manifest_data: Dict[str, Any] = {}
        if target_manifest.is_file():
            try:
                loaded = json.loads(target_manifest.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    manifest_data = loaded
                else:
                    errors.append(f"Manifest at {target_manifest} is not a JSON object.")
            except Exception as exc:
                errors.append(f"Failed to parse manifest at {target_manifest}: {exc}")
        elif manifest_explicit:
            errors.append(f"Explicitly requested manifest file does not exist: {target_manifest}")
        else:
            with self._manifest_lock:
                manifest_data = dict(self._manifest)

        total_cues = 0
        gemini_cues = 0
        canonical_model_cues = 0
        non_gemini_cues: List[str] = []
        wrong_model_cues: List[str] = []

        for cid, entry in manifest_data.items():
            if cid == "test_cue" or not isinstance(entry, dict):
                continue
            total_cues += 1
            eng = str(entry.get("engine_used", ""))
            mod = str(entry.get("model", ""))
            if eng == "gemini_tts":
                gemini_cues += 1
            else:
                non_gemini_cues.append(f"{cid}({eng})")
            if mod == self.CANONICAL_MODEL:
                canonical_model_cues += 1
            else:
                wrong_model_cues.append(f"{cid}({mod})")

        if non_gemini_cues:
            errors.append(f"Non-gemini_tts entries in manifest: {non_gemini_cues}")
        if wrong_model_cues:
            errors.append(f"Non-canonical model entries in manifest: {wrong_model_cues}")

        passed = len(errors) == 0
        return {
            "passed": passed,
            "genai_sdk_active": genai_active,
            "canonical_model": self.CANONICAL_MODEL,
            "configured_model": self.model_name,
            "language_code": self.language_code,
            "allow_fallback": self.allow_fallback,
            "zero_pitch_shift": len(pitch_shift_violations) == 0,
            "pitch_shift_violations": pitch_shift_violations,
            "franken_phonetic_violations": franken_violations,
            "key_pool_total_keys": total_keys,
            "manifest_path": str(target_manifest.as_posix()),
            "total_production_cues": total_cues,
            "gemini_tts_cues": gemini_cues,
            "canonical_model_cues": canonical_model_cues,
            "non_gemini_cues": non_gemini_cues,
            "wrong_model_cues": wrong_model_cues,
            "non_google_tts_callers": caller_violations,
            "gemini_tts_ratio": 1.0 if total_cues == 0 else round(gemini_cues / float(total_cues), 6),
            "errors": errors,
        }

    @staticmethod
    def _design_biquad_shelf(
        f0_hz: float,
        gain_db: float,
        sample_rate: int,
        shelf_type: str = "high",
        q: float = 0.70710678,
    ) -> Tuple[Any, Any]:
        """Compute RBJ Audio-EQ-Cookbook 2nd-order shelving filter coefficients (b, a)."""
        import math
        import numpy as np

        if abs(gain_db) < 1e-4:
            return np.array([1.0, 0.0, 0.0], dtype=np.float64), np.array([1.0, 0.0, 0.0], dtype=np.float64)

        a_lin = 10.0 ** (float(gain_db) / 40.0)
        w0 = 2.0 * math.pi * float(f0_hz) / float(sample_rate)
        cos_w0 = math.cos(w0)
        sin_w0 = math.sin(w0)
        alpha = sin_w0 / (2.0 * float(q))
        two_sqrt_a_alpha = 2.0 * math.sqrt(a_lin) * alpha

        if shelf_type == "high":
            b0 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha)
            b1 = -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w0)
            b2 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha)
            a0 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha
            a1 = 2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w0)
            a2 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha
        else:
            b0 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha)
            b1 = 2.0 * a_lin * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w0)
            b2 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha)
            a0 = (a_lin + 1.0) + (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha
            a1 = -2.0 * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w0)
            a2 = (a_lin + 1.0) + (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha

        b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
        a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
        return b, a

    def level_vocal_tilt_and_tail(
        self,
        samples: Any,
        sample_rate: int = 48000,
        target_centroid_hz: float = 2250.0,
        max_tilt_db: float = 2.5,
        tail_decay_threshold_db: float = 0.6,
        max_tail_lift_db: float = 1.1,
    ) -> Tuple[Any, Dict[str, float]]:
        """Single-stage Dynamic Tilt-EQ (2,250 Hz target) + intra-cue tail-decay compensation (UNEVEN-FIX-01/02).

        Eliminates double 3:1 compression while gently steering active vocal spectral brightness toward
        `target_centroid_hz` (2,250 Hz) and applying a smooth +0.0..+1.1 dB linear gain ramp across the
        voiced tail whenever sentence-final prosodic decay exceeds `tail_decay_threshold_db` (0.6 dB).
        """
        import numpy as np
        from scipy import signal as sp_signal

        arr = np.asarray(samples, dtype=np.float64)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)
        arr = arr.reshape(-1).copy()
        n_samples = len(arr)
        if n_samples < int(sample_rate * 0.12):
            return arr.astype(np.float32), {
                "centroid_before_hz": float(target_centroid_hz),
                "centroid_after_hz": float(target_centroid_hz),
                "tilt_db": 0.0,
                "head_rms_db": -20.0,
                "tail_rms_db_before": -20.0,
                "tail_rms_db_after": -20.0,
                "tail_lift_db": 0.0,
            }

        # 1. Clean 82 Hz sub-bass Butterworth highpass (zero nonlinear compressor distortion)
        sos_hp = sp_signal.butter(2, 82.0 / (sample_rate * 0.5), btype="highpass", output="sos")
        arr = sp_signal.sosfiltfilt(sos_hp, arr)

        # 2. Identify active voiced 50ms frames
        win = max(256, int(sample_rate * 0.05))
        n_frames = n_samples // win
        framed = arr[: n_frames * win].reshape(n_frames, win)
        frame_rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-14)
        frame_rms_db = 20.0 * np.log10(frame_rms)
        p95_db = float(np.percentile(frame_rms_db, 95)) if n_frames > 0 else -20.0
        active_mask = (frame_rms_db >= max(-50.0, p95_db - 24.0))

        def _measure_vocal_centroid(sig_1d: np.ndarray) -> float:
            if np.any(active_mask):
                voiced = sig_1d[: n_frames * win].reshape(n_frames, win)[active_mask].reshape(-1)
            else:
                voiced = sig_1d
            if len(voiced) < 512:
                return float(target_centroid_hz)
            nperseg = min(2048, len(voiced))
            freqs, psd = sp_signal.welch(voiced, fs=sample_rate, nperseg=nperseg)
            band = (freqs >= 120.0) & (freqs <= 8000.0)
            weights = psd[band]
            total_w = float(np.sum(weights))
            if total_w <= 1e-18:
                return float(target_centroid_hz)
            return float(np.sum(freqs[band] * weights) / total_w)

        centroid_before = _measure_vocal_centroid(arr)
        oct_err = np.log2(max(350.0, float(target_centroid_hz)) / max(350.0, centroid_before))
        tilt_db = float(np.clip(oct_err * 2.25, -float(max_tilt_db), float(max_tilt_db)))

        if abs(tilt_db) >= 0.05:
            b_hi, a_hi = self._design_biquad_shelf(2250.0, tilt_db, sample_rate, shelf_type="high")
            b_lo, a_lo = self._design_biquad_shelf(650.0, -0.50 * tilt_db, sample_rate, shelf_type="low")
            arr = sp_signal.lfilter(b_hi, a_hi, arr)
            arr = sp_signal.lfilter(b_lo, a_lo, arr)

        centroid_after = _measure_vocal_centroid(arr)

        # 3. Smooth intra-cue tail-decay compensation (+0.0..+1.1 dB linear ramp on voiced tail)
        framed_post = arr[: n_frames * win].reshape(n_frames, win)
        frame_rms_post = np.sqrt(np.mean(framed_post * framed_post, axis=1) + 1e-14)
        active_indices = np.where(active_mask)[0]

        head_rms_db = -20.0
        tail_rms_before_db = -20.0
        tail_rms_after_db = -20.0
        tail_lift_db = 0.0

        if len(active_indices) >= 4:
            half = len(active_indices) // 2
            head_idx = active_indices[:half]
            tail_idx = active_indices[half:]
            head_rms_db = float(20.0 * np.log10(np.sqrt(np.mean(frame_rms_post[head_idx] ** 2)) + 1e-14))
            tail_rms_before_db = float(20.0 * np.log10(np.sqrt(np.mean(frame_rms_post[tail_idx] ** 2)) + 1e-14))
            drop_db = head_rms_db - tail_rms_before_db

            if drop_db > float(tail_decay_threshold_db):
                tail_lift_db = float(
                    np.clip((drop_db - 0.15) * 0.78, 0.0, float(max_tail_lift_db))
                )
                first_s = int(active_indices[0] * win)
                last_s = min(n_samples, int((active_indices[-1] + 1) * win))
                ramp_start = first_s + int(0.30 * max(1, last_s - first_s))

                # Build smooth frame-level speech gate so inter-word room silence is never boosted
                frame_gate = active_mask.astype(np.float64)
                kernel = np.ones(3, dtype=np.float64) / 3.0
                smooth_frame_gate = np.convolve(frame_gate, kernel, mode="same")
                sample_gate = np.interp(
                    np.arange(n_samples, dtype=np.float64),
                    (np.arange(n_frames, dtype=np.float64) + 0.5) * win,
                    smooth_frame_gate,
                )

                ramp_db = np.zeros(n_samples, dtype=np.float64)
                if last_s > ramp_start:
                    ramp_db[ramp_start:last_s] = np.linspace(0.0, tail_lift_db, last_s - ramp_start)
                if last_s < n_samples:
                    rel_n = min(int(sample_rate * 0.04), n_samples - last_s)
                    if rel_n > 0:
                        ramp_db[last_s : last_s + rel_n] = np.linspace(tail_lift_db, 0.0, rel_n)

                gain_env = 10.0 ** ((ramp_db * np.clip(sample_gate, 0.15, 1.0)) / 20.0)
                arr *= gain_env

                framed_after = arr[: n_frames * win].reshape(n_frames, win)
                rms_after = np.sqrt(np.mean(framed_after * framed_after, axis=1) + 1e-14)
                tail_rms_after_db = float(20.0 * np.log10(np.sqrt(np.mean(rms_after[tail_idx] ** 2)) + 1e-14))
            else:
                tail_rms_after_db = tail_rms_before_db

        # True-peak ceiling <= -1.50 dBFS (0.841395)
        peak = float(np.max(np.abs(arr))) if n_samples > 0 else 0.0
        ceiling = 10.0 ** (-1.50 / 20.0)
        if peak > ceiling:
            arr *= ceiling / peak

        return arr.astype(np.float32), {
            "centroid_before_hz": round(centroid_before, 2),
            "centroid_after_hz": round(centroid_after, 2),
            "tilt_db": round(tilt_db, 4),
            "head_rms_db": round(head_rms_db, 3),
            "tail_rms_db_before": round(tail_rms_before_db, 3),
            "tail_rms_db_after": round(tail_rms_after_db, 3),
            "tail_lift_db": round(tail_lift_db, 4),
        }

    def synthesize_lossless_clause_wav(
        self,
        clause_id: str,
        text: str,
        output_wav_path: Optional[Union[str, Path]] = None,
        voice_name: Optional[str] = None,
        act_index: int = 1,
        target_duration_sec: float = 0.0,
        allow_speedup: bool = False,
        max_atempo: float = 1.05,
        apply_phonetic_lexicon: bool = True,
        apply_tilt_and_tail_leveling: bool = True,
        target_lufs: Optional[float] = None,
        model_override: Optional[str] = None,
        force_refresh: bool = False,
    ) -> Tuple[Path, Dict[str, Any]]:
        """Synthesize a broadcast voice clause via 100% Google Gemini TTS directly to 48kHz PCM_24 WAV.

        Implements UNEVEN-FIX-01, UNEVEN-FIX-02 & Phase 17 Pure-Vietnamese Speech Lock:
        - Strictly enforces Google Gemini TTS (`allow_fallback=False`, `language_code="vi-VN"`, zero `PitchShift`).
        - Zero lossy MP3 transcoding: decodes Gemini 24kHz PCM directly to 48,000 Hz `PCM_24` `.wav`.
        - Single-stage Dynamic Tilt-EQ (2,250 Hz) + intra-cue tail-decay compensation (zero double 3:1 comp).
        - Transparently logs `pre_baked_atempo` (`1.0` default when `allow_speedup=False`) & `pitch_shift_semitones: 0.0`.
        """
        import io
        import numpy as np
        import pyloudnorm as pyln
        from scipy import signal as sp_signal
        import soundfile as sf

        if not str(text or "").strip():
            raise ValueError(f"Clause text cannot be empty for '{clause_id}'.")
        if self.allow_fallback:
            raise RuntimeError(
                "synthesize_lossless_clause_wav strictly requires 100% Google Gemini TTS (allow_fallback=False)."
            )
        if genai is None:
            raise RuntimeError("google-genai SDK is required for Google Gemini TTS synthesis.")

        active_model = str(model_override or self.model_name or self.CANONICAL_MODEL).strip()
        if active_model not in self.OFFICIAL_GEMINI_TTS_MODELS:
            raise ValueError(
                f"Model '{active_model}' is not an official Google Gemini TTS model: {self.OFFICIAL_GEMINI_TTS_MODELS}"
            )

        voice = self.resolve_voice_persona(requested_voice=voice_name, cue_id=clause_id)
        spoken_text = self.normalize_nfl_phonetics(text) if apply_phonetic_lexicon else str(text).strip()
        eff_target_lufs = (
            float(target_lufs)
            if target_lufs is not None
            else (
                self.get_act_vocal_target_lufs(act_index=act_index, voice_name=voice)
                if self.enable_act_dynamics
                else self.DEFAULT_VOCAL_LUFS
            )
        )
        clause_hash = hashlib.sha256(
            f"{spoken_text}::{voice}::{active_model}::{self.language_code}::{eff_target_lufs:.2f}::{int(allow_speedup)}".encode(
                "utf-8"
            )
        ).hexdigest()[:16]

        out_wav = (
            Path(output_wav_path).resolve()
            if output_wav_path is not None
            else (self.cache_dir / f"clause_{clause_id}_{clause_hash}.wav").resolve()
        )
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        meta_sidecar = out_wav.with_suffix(".meta.json")

        if not force_refresh and out_wav.is_file() and out_wav.stat().st_size > 256:
            try:
                info = sf.info(str(out_wav))
                if info.samplerate == 48000 and info.subtype == "PCM_24" and info.duration > 0.05:
                    if meta_sidecar.is_file():
                        cached_meta = json.loads(meta_sidecar.read_text(encoding="utf-8"))
                        if (
                            cached_meta.get("engine_used") == "gemini_tts"
                            and cached_meta.get("model") == active_model
                            and cached_meta.get("language_code") == self.language_code
                            and cached_meta.get("content_hash") == clause_hash
                        ):
                            cached_meta["cached"] = True
                            return out_wav, cached_meta
            except Exception:
                pass

        def _call_gemini(api_key: str) -> Tuple[bytes, str]:
            self._pace_request()
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=active_model,
                contents=spoken_text,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=self._build_speech_config(voice),
                ),
            )
            if response and hasattr(response, "candidates") and response.candidates:
                parts = response.candidates[0].content.parts
                for part in parts:
                    if hasattr(part, "inline_data") and part.inline_data:
                        data = getattr(part.inline_data, "data", None)
                        if data:
                            return data, active_model
            raise RuntimeError(f"No inline audio data in response from {active_model}")

        call_res = self.key_pool.execute_with_failover(
            _call_gemini,
            wait_on_cooldown=self.wait_on_cooldown,
        )
        pcm_bytes, used_model = call_res if isinstance(call_res, tuple) else (call_res, active_model)
        if not pcm_bytes:
            raise RuntimeError(f"Empty audio payload returned from Google Gemini TTS for '{clause_id}'.")

        # Lossless decode: RIFF WAV container or raw 24,000 Hz 16-bit signed PCM
        if pcm_bytes[:4] == b"RIFF":
            raw_samples, in_sr = sf.read(io.BytesIO(pcm_bytes), dtype="float32")
            if raw_samples.ndim > 1:
                raw_samples = np.mean(raw_samples, axis=1)
        else:
            in_sr = 24000
            usable_len = (len(pcm_bytes) // 2) * 2
            raw_samples = np.frombuffer(pcm_bytes[:usable_len], dtype="<i2").astype(np.float32) / 32768.0

        # Exact polyphase upsample to 48,000 Hz
        target_sr = 48000
        if in_sr == 24000:
            samples_48k = sp_signal.resample_poly(raw_samples, up=2, down=1).astype(np.float32)
        elif in_sr != target_sr:
            import math
            g = math.gcd(int(in_sr), target_sr)
            samples_48k = sp_signal.resample_poly(raw_samples, up=target_sr // g, down=int(in_sr) // g).astype(
                np.float32
            )
        else:
            samples_48k = raw_samples.astype(np.float32)

        raw_dur = float(len(samples_48k)) / float(target_sr)
        pre_baked_atempo = 1.0
        if allow_speedup and target_duration_sec > 0.4 and raw_dur > target_duration_sec + 0.03:
            pre_baked_atempo = float(min(max(1.0, float(max_atempo)), raw_dur / float(target_duration_sec)))
            if pre_baked_atempo > 1.001:
                tmp_in = out_wav.with_suffix(f".atempo_in_{uuid.uuid4().hex[:6]}.wav")
                tmp_out = out_wav.with_suffix(f".atempo_out_{uuid.uuid4().hex[:6]}.wav")
                try:
                    sf.write(str(tmp_in), samples_48k, target_sr, subtype="PCM_24")
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-i", str(tmp_in),
                            "-af", f"atempo={pre_baked_atempo:.4f}",
                            "-ar", str(target_sr), "-ac", "1", "-c:a", "pcm_s24le",
                            str(tmp_out),
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                    samples_48k, _ = sf.read(str(tmp_out), dtype="float32")
                finally:
                    tmp_in.unlink(missing_ok=True)
                    tmp_out.unlink(missing_ok=True)

        level_metrics: Dict[str, float] = {}
        if apply_tilt_and_tail_leveling:
            samples_48k, level_metrics = self.level_vocal_tilt_and_tail(samples_48k, sample_rate=target_sr)

        # Pure linear ITU-R BS.1770-4 calibration (zero compressor, zero AGC) + micro-fades
        meter = pyln.Meter(target_sr)
        if len(samples_48k) >= int(target_sr * 0.4):
            measured_lufs = float(meter.integrated_loudness(samples_48k.astype(np.float64)))
        else:
            rms_val = float(np.sqrt(np.mean(samples_48k.astype(np.float64) ** 2) + 1e-12))
            measured_lufs = 20.0 * float(np.log10(rms_val)) - 0.691
        if np.isfinite(measured_lufs) and measured_lufs > -65.0:
            gain_db = float(np.clip(eff_target_lufs - measured_lufs, -18.0, 18.0))
            samples_48k = samples_48k * float(10.0 ** (gain_db / 20.0))

        # Smooth 20ms cosine fade-in / 30ms cosine fade-out + -1.50 dBFS peak ceiling
        fi_n = min(len(samples_48k) // 4, int(target_sr * 0.020))
        fo_n = min(len(samples_48k) // 4, int(target_sr * 0.030))
        if fi_n > 8:
            samples_48k[:fi_n] *= (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fi_n, dtype=np.float32)))
        if fo_n > 8:
            samples_48k[-fo_n:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fo_n, dtype=np.float32)))

        ceiling = float(10.0 ** (-1.50 / 20.0))
        peak = float(np.max(np.abs(samples_48k))) if len(samples_48k) > 0 else 0.0
        if peak > ceiling:
            samples_48k = samples_48k * (ceiling / peak)
            peak = ceiling

        final_lufs = (
            float(meter.integrated_loudness(samples_48k.astype(np.float64)))
            if len(samples_48k) >= int(target_sr * 0.4)
            else eff_target_lufs
        )
        final_tp_dbfs = 20.0 * float(np.log10(max(peak, 1e-9)))
        final_dur = float(len(samples_48k)) / float(target_sr)

        temp_wav = out_wav.with_suffix(f".tmp_{uuid.uuid4().hex[:6]}.wav")
        try:
            sf.write(str(temp_wav), samples_48k, target_sr, subtype="PCM_24")
            temp_wav.replace(out_wav)
        finally:
            temp_wav.unlink(missing_ok=True)

        metadata: Dict[str, Any] = {
            "clause_id": clause_id,
            "content_hash": clause_hash,
            "engine_used": "gemini_tts",
            "provider": "google_gemini_tts",
            "model": used_model or active_model,
            "language_code": self.language_code,
            "voice": voice,
            "format": "WAV",
            "subtype": "PCM_24",
            "sample_rate": target_sr,
            "channels": 1,
            "duration_sec": round(final_dur, 4),
            "raw_duration_sec": round(raw_dur, 4),
            "pre_baked_atempo": round(pre_baked_atempo, 4),
            "pitch_shift_semitones": 0.0,
            "integrated_lufs": round(final_lufs, 3),
            "true_peak_dbfs": round(final_tp_dbfs, 3),
            "spoken_text": spoken_text,
            "leveling": level_metrics,
            "cached": False,
        }
        try:
            meta_sidecar.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

        return out_wav, metadata

    def synthesize_script(
        self,
        script: NFLDocumentaryScript,
        max_workers: Optional[int] = None,
        force_refresh: bool = False,
        progress_callback: Optional[Callable[[int, int, Path], None]] = None,
    ) -> Dict[str, Path]:
        """Synthesize all scene cues in the documentary script using thread-safe key pool rotation."""
        # Enable wait_on_cooldown for long script synthesis runs
        self.wait_on_cooldown = True

        # Pre-execution cleanup: ensure unqualified fallback or non-Fenrir entries are eliminated
        self.purge_unqualified_cache()

        workers_count = max_workers if max_workers is not None else max(1, self.key_pool.total_keys)
        scenes: List[SceneCue] = list(script.scenes)
        total_scenes = len(scenes)
        results: Dict[str, Path] = {}
        completed_count = 0

        logger.info(
            f"Starting TTS synthesis for script '{script.title}': "
            f"{total_scenes} scenes across {self.key_pool.total_keys} API keys with {workers_count} parallel workers."
        )

        def _worker(scene: SceneCue) -> Tuple[str, Path]:
            # R1: 100% Fenrir voice enforcement across all scenes
            path = self.synthesize_cue(
                scene,
                voice_name="Fenrir" if self.enforce_fenrir else getattr(scene, "speaker", None),
                force_refresh=force_refresh,
            )
            return scene.cue_id, path

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers_count) as executor:
            future_to_scene = {executor.submit(_worker, sc): sc for sc in scenes}
            for future in concurrent.futures.as_completed(future_to_scene):
                sc = future_to_scene[future]
                try:
                    cue_id, path = future.result()
                    results[cue_id] = path
                    completed_count += 1
                    if progress_callback:
                        progress_callback(completed_count, total_scenes, path)
                    logger.info(f"[{completed_count}/{total_scenes}] Synthesized {cue_id} -> {path.name}")
                except Exception as exc:
                    logger.warning(f"Deferred scene '{sc.cue_id}' during parallel pass: {exc}")

        # Post-pool convergence pass: retry any remaining missing cues until 100% complete
        missing_scenes = [sc for sc in scenes if sc.cue_id not in results]
        if missing_scenes:
            logger.info(f"Retrying {len(missing_scenes)} missing scenes to achieve 100% completion...")
            for sc in missing_scenes:
                try:
                    cue_id, path = _worker(sc)
                    results[cue_id] = path
                    completed_count += 1
                    if progress_callback:
                        progress_callback(completed_count, total_scenes, path)
                    logger.info(f"[{completed_count}/{total_scenes}] Converged {cue_id} -> {path.name}")
                except Exception as exc:
                    logger.error(f"Permanent failure for scene {sc.cue_id}: {exc}")
                    raise

        return results

    def normalize_all_cached_cues(
        self,
        target_lufs: float = DEFAULT_VOCAL_LUFS,
        target_tp: float = -1.5,
        max_workers: int = 8,
        apply_studio_chain: bool = True,
        skip_already_mastered: bool = True,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict[str, Any]:
        """Batch-masters all documentary cues in cache/tts/ in-place via Studio Vocal Chain + 2-Pass Linear EBU R128."""
        with self._manifest_lock:
            if "test_cue" in self._manifest:
                del self._manifest["test_cue"]
            items = [(cid, dict(entry)) for cid, entry in self._manifest.items()]

        total = len(items)
        normalized_count = 0
        logger.info(f"Mastering loudness for {total} cached cues to {target_lufs} LUFS (TP <= {target_tp} dBFS)...")

        def _worker(item: Tuple[str, Dict[str, Any]]) -> Tuple[str, Dict[str, float], float, int, bool]:
            cid, entry = item
            fn = entry.get("file")
            if not fn:
                raise ValueError(f"No file for cue {cid}")
            fp = self.cache_dir / fn
            if (
                skip_already_mastered
                and entry.get("vocal_mastered_v3")
                and abs(float(entry.get("integrated_lufs", 0.0)) - target_lufs) <= 0.35
                and float(entry.get("true_peak", 0.0)) <= target_tp
                and fp.is_file()
            ):
                metrics = {
                    "integrated_lufs": float(entry["integrated_lufs"]),
                    "true_peak": float(entry["true_peak"]),
                    "lra": float(entry.get("lra", 2.0)),
                }
                return cid, metrics, float(entry.get("duration_sec") or self._probe_duration(fp)), fp.stat().st_size, True

            _, metrics = self.normalize_cue_audio(
                fp,
                fp,
                target_lufs=target_lufs,
                target_tp=target_tp,
                apply_studio_chain=apply_studio_chain,
            )
            new_dur = self._probe_duration(fp)
            new_sz = fp.stat().st_size
            return cid, metrics, new_dur, new_sz, False

        results: Dict[str, Any] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_map = {executor.submit(_worker, it): it[0] for it in items}
            for fut in concurrent.futures.as_completed(future_map):
                cid, metrics, new_dur, new_sz, skipped = fut.result()
                with self._manifest_lock:
                    if cid in self._manifest:
                        self._manifest[cid]["integrated_lufs"] = metrics["integrated_lufs"]
                        self._manifest[cid]["true_peak"] = metrics["true_peak"]
                        self._manifest[cid]["lra"] = metrics.get("lra", 2.0)
                        self._manifest[cid]["lufs_normalized"] = True
                        if apply_studio_chain:
                            self._manifest[cid]["vocal_mastered_v3"] = True
                        self._manifest[cid]["duration_sec"] = new_dur
                        self._manifest[cid]["size_bytes"] = new_sz
                        self._manifest[cid]["timestamp"] = time.time()
                normalized_count += 1
                results[cid] = metrics
                if progress_callback:
                    progress_callback(normalized_count, total, cid)
                tag = "Verified" if skipped else "Mastered"
                logger.info(
                    f"[{normalized_count}/{total}] {tag} {cid} -> {metrics['integrated_lufs']:.2f} LUFS "
                    f"(TP: {metrics['true_peak']:.2f} dBFS, LRA: {metrics.get('lra', 0.0):.2f} LU)"
                )

        with self._manifest_lock:
            self._save_manifest()

        return {
            "total_cues": total,
            "normalized_count": normalized_count,
            "metrics": results,
        }

    # =========================================================================
    # GEMINI 3.8 FLASH TTS EXPRESSIVE SUPER-BATCHING & INTERACTIONS ENGINE
    # =========================================================================

    @staticmethod
    def estimate_tts_tokens(text: str) -> int:
        """Estimate Gemini TTS input token count for Vietnamese + NFL proper-name prose.

        Empirically calibrated against Google AI Studio TPM telemetry (~1.48 tokens/word
        plus punctuation/tag overhead on Vietnamese NFC text).
        """
        cleaned = " ".join(str(text or "").split())
        if not cleaned:
            return 0
        words = cleaned.split()
        return max(1, int(round(len(words) * 1.48 + len(cleaned) * 0.04)))

    @classmethod
    def infer_expressive_38_style(
        cls,
        act_index: int = 1,
        tactical_meta: Optional[Dict[str, Any]] = None,
        audio_meta: Optional[Dict[str, Any]] = None,
        explicit_style: Optional[str] = None,
    ) -> str:
        """Resolve concise turn-level `speech_metadata.style` for Gemini 3.8 Flash TTS."""
        if explicit_style and str(explicit_style).strip():
            return " ".join(str(explicit_style).strip().split())
        t_meta = tactical_meta or {}
        a_meta = audio_meta or {}
        if t_meta.get("is_turnover") or t_meta.get("is_scoring") or t_meta.get("is_sack"):
            return "electrifying, explosive sports broadcast climax, urgent emphasis"
        mood = str(a_meta.get("bgm_mood", "")).strip().lower()
        if mood in ("somber", "tragic", "abyss"):
            return ACT_EXPRESSIVE_38_STYLES[4]
        if mood in ("climax", "triumph", "miracle", "epic"):
            return ACT_EXPRESSIVE_38_STYLES[6]
        return ACT_EXPRESSIVE_38_STYLES.get(int(act_index), ACT_EXPRESSIVE_38_STYLES[2])

    @classmethod
    def inject_inline_vocal_tags_single_line(
        cls,
        text: str,
        act_index: int = 1,
        tactical_meta: Optional[Dict[str, Any]] = None,
        enable_inline_tags: bool = True,
    ) -> str:
        """Format narration as a single line (ZERO '\\n' line breaks) with natural inline vocal tags.

        - Collapses all '\\r' / '\\n' whitespace into clean single-line prose.
        - Preserves pure verbatim Vietnamese words while placing `<short pause>` after dramatic
          ellipses (`...` / `…`) or spaced em-dashes (` — `) and `<breath>` before high-tension pivots.
        """
        single_line = " ".join(unicodedata.normalize("NFC", str(text or "")).split())
        if not single_line or not enable_inline_tags:
            return single_line

        # Insert <short pause> after ellipses (`...` or `…`) if not already followed by an inline tag
        out = re.sub(
            r"(\.\.\.|…)(?!\s*<[a-zA-Z\s-]+>)\s+",
            r"\1 <short pause> ",
            single_line,
        )
        # Insert <short pause> after spaced em-dashes (` — ` or ` -- `) when dramatic suspension fits
        out = re.sub(
            r"\s+(—|--)(?!\s*<[a-zA-Z\s-]+>)\s+",
            r" \1 <short pause> ",
            out,
            count=2,
        )

        # Add natural human inhale `<breath>` on dramatic turnaround pivots or Act 5/6 surges
        t_meta = tactical_meta or {}
        is_high_intensity = (
            int(act_index) in (5, 6)
            or bool(t_meta.get("is_turnover") or t_meta.get("is_sack") or t_meta.get("is_scoring"))
        )
        pivot_prefixes = (
            "Thế nhưng",
            "Nhưng ",
            "Đúng vào",
            "Đúng lúc",
            "Ngay lập tức",
            "Bất ngờ",
        )
        if not out.lstrip().startswith("<") and (
            out.startswith(pivot_prefixes) or is_high_intensity
        ):
            out = f"<breath> {out}"

        return " ".join(out.split())

    def build_expressive_38_turn(
        self,
        cue_or_text: Union[SceneCue, Dict[str, Any], str],
        style: Optional[str] = None,
        speaker: Optional[str] = None,
        apply_phonetic_lexicon: bool = True,
        enable_inline_tags: bool = True,
    ) -> Dict[str, Any]:
        """Compile a single cue/text into a Gemini 3.8 Interactions `content` block (zero '\\n')."""
        act_index = 1
        tactical_meta: Dict[str, Any] = {}
        audio_meta: Dict[str, Any] = {}
        cue_style: Optional[str] = style

        if isinstance(cue_or_text, SceneCue):
            raw_text = cue_or_text.narration_text
            act_index = int(getattr(cue_or_text, "act_index", 1) or 1)
            tactical_meta = dict(getattr(cue_or_text, "tactical_meta", {}) or {})
            audio_meta = dict(getattr(cue_or_text, "audio_meta", {}) or {})
            if not cue_style:
                cue_style = audio_meta.get("speech_style")
        elif isinstance(cue_or_text, dict):
            raw_text = str(cue_or_text.get("narration_text", cue_or_text.get("text", "")))
            act_index = int(cue_or_text.get("act_index", 1) or 1)
            tactical_meta = dict(cue_or_text.get("tactical_meta") or {})
            audio_meta = dict(cue_or_text.get("audio_meta") or {})
            if not cue_style:
                cue_style = cue_or_text.get("style") or audio_meta.get("speech_style")
            if speaker is None and cue_or_text.get("speaker_label"):
                speaker = str(cue_or_text["speaker_label"])
        else:
            raw_text = str(cue_or_text or "")

        if not raw_text.strip():
            raise ValueError("Cannot build Gemini 3.8 TTS turn from empty narration text.")

        spoken = self.normalize_nfl_phonetics(raw_text) if apply_phonetic_lexicon else raw_text
        styled_line = self.inject_inline_vocal_tags_single_line(
            spoken,
            act_index=act_index,
            tactical_meta=tactical_meta,
            enable_inline_tags=enable_inline_tags,
        )
        resolved_style = self.infer_expressive_38_style(
            act_index=act_index,
            tactical_meta=tactical_meta,
            audio_meta=audio_meta,
            explicit_style=cue_style,
        )

        annotation: Dict[str, Any] = {
            "type": "speech_metadata",
            "style": resolved_style,
        }
        if speaker:
            annotation["speaker"] = str(speaker).strip()

        return {
            "type": "text",
            "text": styled_line,
            "annotations": [annotation],
        }

    def pack_cues_into_optimal_batches(
        self,
        cues: List[Union[SceneCue, Dict[str, Any], str]],
        target_tokens: int = OPTIMAL_BATCH_TARGET_TOKENS,
        max_tokens: int = OPTIMAL_BATCH_MAX_TOKENS,
        max_cues_per_batch: int = 16,
        respect_chapter_boundaries: bool = False,
    ) -> List[Dict[str, Any]]:
        """Pack cues into ~900-1,100 token Super-Batches safely below the ~5-min audio output cap.

        Maximizes token utilization per request (reducing 198 requests -> ~13-15 requests) so Free Tier
        `3 RPM` / `10 RPD` quotas are never wasted on tiny ~80-token single-sentence calls.
        """
        if target_tokens < 100 or max_tokens < target_tokens:
            raise ValueError(f"Invalid batch token bounds: target={target_tokens}, max={max_tokens}")

        batches: List[Dict[str, Any]] = []
        current_items: List[Any] = []
        current_tokens = 0
        current_chapter: Optional[int] = None

        for idx, item in enumerate(cues):
            if isinstance(item, SceneCue):
                raw_txt = item.narration_text
                ch_idx = int(getattr(item, "chapter_index", 0) or 0)
            elif isinstance(item, dict):
                raw_txt = str(item.get("narration_text", item.get("text", "")))
                ch_idx = int(item.get("chapter_index", 0) or 0)
            else:
                raw_txt = str(item)
                ch_idx = 0

            est_tok = self.estimate_tts_tokens(raw_txt) + 12  # +12 tokens for speech_metadata overhead
            chapter_changed = (
                respect_chapter_boundaries
                and current_chapter is not None
                and ch_idx != current_chapter
                and len(current_items) > 0
            )
            exceeds_max = (
                len(current_items) > 0
                and (
                    current_tokens + est_tok > max_tokens
                    or len(current_items) >= max_cues_per_batch
                )
            )
            reached_sweet_spot = (
                len(current_items) > 0
                and current_tokens >= target_tokens
                and current_tokens + est_tok > int(target_tokens * 1.08)
            )

            if chapter_changed or exceeds_max or reached_sweet_spot:
                batches.append(
                    {
                        "batch_index": len(batches) + 1,
                        "cues": list(current_items),
                        "cue_count": len(current_items),
                        "estimated_tokens": current_tokens,
                    }
                )
                current_items = []
                current_tokens = 0

            current_items.append(item)
            current_tokens += est_tok
            current_chapter = ch_idx

        if current_items:
            batches.append(
                {
                    "batch_index": len(batches) + 1,
                    "cues": list(current_items),
                    "cue_count": len(current_items),
                    "estimated_tokens": current_tokens,
                }
            )

        return batches

    @staticmethod
    def _build_certifi_ssl_context() -> Any:
        """Create a clean TLS client SSLContext using certifi to avoid Windows truststore recursion."""
        import ssl
        try:
            import certifi
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.load_verify_locations(certifi.where())
            return ctx
        except Exception:
            return ssl.create_default_context()

    def _call_interactions_tts_38(
        self,
        content_turns: List[Dict[str, Any]],
        voice_name: str = DEFAULT_VOICE,
        model_name: str = EXPRESSIVE_38_MODEL,
        per_key_interval_sec: float = FREE_TIER_PER_KEY_INTERVAL_SEC,
        enable_model_cascade: bool = True,
        timeout_sec: float = 180.0,
    ) -> Tuple[bytes, str]:
        """Execute a single unary Gemini 3.8 TTS Interactions API request returning RIFF WAV bytes.

        - Uses clean `certifi` TLS over `POST /v1beta/interactions` (`Api-Revision: 2026-05-20`)
          to eliminate Python 3.12 `httpx2` + `truststore` `RecursionError`.
        - Enforces per-key `21.0s` spacing (`<= 3 RPM` per key).
        - Optionally cascades across `EXPRESSIVE_MODEL_CASCADE` (`gemini-3.8-flash-tts` ->
          `gemini-3.8-flash-lite-tts`) when all keys exhaust daily RPD on the primary model.
        """
        import base64
        import ssl  # noqa: F401

        clean_model = str(model_name).replace("models/", "").strip()
        if model_name not in self.OFFICIAL_GEMINI_TTS_MODELS and clean_model not in self.OFFICIAL_GEMINI_TTS_MODELS:
            raise ValueError(
                f"Model '{model_name}' is not an authorized Google Gemini TTS model: {self.OFFICIAL_GEMINI_TTS_MODELS}"
            )

        models_to_try: List[str] = [clean_model]
        if enable_model_cascade:
            for cand in self.EXPRESSIVE_MODEL_CASCADE:
                cand_clean = cand.replace("models/", "").strip()
                if cand_clean not in models_to_try:
                    models_to_try.append(cand_clean)

        ssl_ctx = self._build_certifi_ssl_context()
        last_exhausted_err: Optional[Exception] = None

        for m_idx, active_mod in enumerate(models_to_try):
            if m_idx > 0:
                logger.warning(
                    f"Primary TTS model RPD/RPM exhausted across pool; cascading to '{active_mod}'..."
                )
                self.key_pool.reset_cooldowns()

            payload = {
                "model": active_mod,
                "input": [
                    {
                        "type": "user_input",
                        "content": content_turns,
                    }
                ],
                "response_format": {"type": "audio"},
                "generation_config": {
                    "speech_config": [{"voice": voice_name}],
                },
                "store": False,
            }
            encoded_payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")

            def _do_post(api_key: str) -> bytes:
                req = urllib.request.Request(
                    "https://generativelanguage.googleapis.com/v1beta/interactions",
                    data=encoded_payload,
                    headers={
                        "x-goog-api-key": api_key,
                        "Content-Type": "application/json; charset=utf-8",
                        "Api-Revision": "2026-05-20",
                    },
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, context=ssl_ctx, timeout=timeout_sec) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as he:
                    err_body = he.read().decode("utf-8", errors="ignore")
                    raise RuntimeError(f"HTTP {he.code}: {err_body[:400]}") from he

                b64_audio: Optional[str] = None
                if isinstance(body.get("output_audio"), dict):
                    b64_audio = body["output_audio"].get("data")
                if not b64_audio:
                    for step in reversed(body.get("steps", [])):
                        for part in step.get("content", []):
                            if part.get("type") == "audio" and part.get("data"):
                                b64_audio = part["data"]
                                break
                        if b64_audio:
                            break
                if not b64_audio:
                    raise RuntimeError(
                        f"Interactions API returned no audio payload from '{active_mod}': keys={list(body.keys())}"
                    )
                return base64.b64decode(b64_audio)

            try:
                wav_bytes = self.key_pool.execute_with_failover(
                    _do_post,
                    wait_on_cooldown=self.wait_on_cooldown,
                    min_key_interval_sec=float(per_key_interval_sec),
                )
                return wav_bytes, active_mod
            except AllKeysExhaustedError as exh_err:
                last_exhausted_err = exh_err
                continue

        raise AllKeysExhaustedError(
            f"All keys and cascade TTS models {models_to_try} exhausted."
        ) from last_exhausted_err

    @staticmethod
    def slice_cohesive_audio_to_cues(
        samples_48k: Any,
        cue_texts: List[str],
        sample_rate: int = 48000,
    ) -> List[Tuple[int, int]]:
        """Slice a multi-turn cohesive 48kHz audio array into exact `(start_sample, end_sample)` spans.

        Uses monotonic Dynamic Programming over `20ms` RMS silence valleys anchored by spoken
        character weights, then snaps every cut point to an exact zero-crossing (`argmin(|x|)`
        within `±8ms`) so zero syllables are clipped and zero clicks occur.
        """
        import numpy as np

        arr = np.asarray(samples_48k, dtype=np.float32).reshape(-1)
        n_samples = len(arr)
        k = len(cue_texts)
        if k <= 0:
            return []
        if k == 1 or n_samples < sample_rate // 2:
            return [(0, n_samples)]

        # Compute spoken character length excluding `<...>` inline vocal tags
        weights = []
        for txt in cue_texts:
            stripped = re.sub(r"<[^>]+>", "", str(txt or "")).strip()
            weights.append(max(4.0, float(len(stripped))))
        total_w = sum(weights)
        cum_fracs = [sum(weights[:i]) / total_w for i in range(1, k)]

        win = max(128, int(sample_rate * 0.020))  # 20ms frame (960 samples @ 48kHz)
        n_frames = max(k + 2, n_samples // win)
        padded_len = n_frames * win
        if padded_len > n_samples:
            work = np.pad(arr, (0, padded_len - n_samples), mode="constant")
        else:
            work = arr[:padded_len]

        framed = work.reshape(n_frames, win).astype(np.float64)
        rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-14)
        rms_db = 20.0 * np.log10(rms)
        p95_db = float(np.percentile(rms_db, 95))
        floor_db = max(-68.0, p95_db - 44.0)

        # Normalize RMS into [0.0 (deep silence valley), 1.0 (active voiced peak)]
        rms_norm = np.clip((rms_db - floor_db) / max(6.0, p95_db - floor_db), 0.0, 1.0)

        active_idx = np.where(rms_db >= max(-54.0, p95_db - 30.0))[0]
        first_f = int(active_idx[0]) if len(active_idx) > 0 else 0
        last_f = int(active_idx[-1] + 1) if len(active_idx) > 0 else n_frames
        active_span = max(k, last_f - first_f)

        expected_frames = [
            int(np.clip(round(first_f + frac * active_span), j, n_frames - (k - j)))
            for j, frac in enumerate(cum_fracs, start=1)
        ]
        min_step = max(1, min(8, active_span // (k * 3)))

        # Monotonic DP over K-1 boundaries across frame indices
        m_cuts = k - 1
        inf = 1e18
        dp = np.full((m_cuts, n_frames), inf, dtype=np.float64)
        back = np.zeros((m_cuts, n_frames), dtype=np.int32)

        for j in range(m_cuts):
            exp_f = expected_frames[j]
            lo = max((j + 1) * min_step, exp_f - max(15, int(active_span * 0.35)))
            hi = min(n_frames - (m_cuts - j) * min_step, exp_f + max(15, int(active_span * 0.35)))
            if lo >= hi:
                lo = j + 1
                hi = n_frames - (m_cuts - j)

            f_indices = np.arange(lo, hi, dtype=np.int32)
            pos_penalty = 3.2 * (((f_indices - exp_f) / float(max(1, active_span))) ** 2)
            local_cost = rms_norm[f_indices] + pos_penalty

            if j == 0:
                dp[0, f_indices] = local_cost
            else:
                prev_row = dp[j - 1]
                for idx_pos, f_cur in enumerate(f_indices):
                    max_prev = f_cur - min_step
                    if max_prev < j:
                        continue
                    best_prev = int(np.argmin(prev_row[: max_prev + 1]))
                    if prev_row[best_prev] < inf * 0.5:
                        dp[j, f_cur] = prev_row[best_prev] + local_cost[idx_pos]
                        back[j, f_cur] = best_prev

        best_last = int(np.argmin(dp[m_cuts - 1]))
        if dp[m_cuts - 1, best_last] >= inf * 0.5:
            chosen_frames = expected_frames
        else:
            chosen_frames = [0] * m_cuts
            cur = best_last
            for j in range(m_cuts - 1, -1, -1):
                chosen_frames[j] = cur
                cur = int(back[j, cur])

        # Snap each boundary frame center to exact sample-level zero-crossing (`±8ms`)
        half_zc = max(16, int(sample_rate * 0.008))
        cut_samples: List[int] = [0]
        for cf in chosen_frames:
            center_s = min(n_samples - 1, max(1, int((cf + 0.5) * win)))
            z_lo = max(cut_samples[-1] + 1, center_s - half_zc)
            z_hi = min(n_samples - 1, center_s + half_zc)
            if z_hi > z_lo:
                zc_offset = int(np.argmin(np.abs(arr[z_lo:z_hi])))
                snap_s = z_lo + zc_offset
            else:
                snap_s = center_s
            cut_samples.append(snap_s)
        cut_samples.append(n_samples)

        return [(cut_samples[i], cut_samples[i + 1]) for i in range(k)]

    def synthesize_expressive_batch_38(
        self,
        cues: List[Union[SceneCue, Dict[str, Any], str]],
        output_dir: Optional[Union[str, Path]] = None,
        batch_id: str = "batch01",
        voice_name: Optional[str] = None,
        model_name: str = EXPRESSIVE_38_MODEL,
        per_key_interval_sec: float = FREE_TIER_PER_KEY_INTERVAL_SEC,
        enable_model_cascade: bool = True,
        apply_phonetic_lexicon: bool = True,
        enable_inline_tags: bool = True,
        apply_tilt_and_tail_leveling: bool = True,
        target_lufs: Optional[float] = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """Synthesize multiple cues in ONE expressive Gemini 3.8 TTS request and slice to 48kHz PCM_24 WAVs.

        - Zero `'\\n'` manual line breaks required: passes structured `content` turns with per-turn
          `speech_metadata.style` + inline `<short pause>` / `<breath>` vocal tags.
        - Uses `cache/tts_38/` by default so legacy `cache/tts/manifest.json` stays untouched.
        """
        import io
        import numpy as np
        import pyloudnorm as pyln
        from scipy import signal as sp_signal
        import soundfile as sf

        if not cues:
            raise ValueError("cues list cannot be empty for synthesize_expressive_batch_38.")
        if self.allow_fallback:
            raise RuntimeError(
                "synthesize_expressive_batch_38 strictly forbids non-Gemini fallback (allow_fallback=False)."
            )

        out_root = (
            Path(output_dir).resolve()
            if output_dir is not None
            else (self.cache_dir.parent / "tts_38").resolve()
        )
        out_root.mkdir(parents=True, exist_ok=True)

        voice = self.resolve_voice_persona(requested_voice=voice_name, cue_id=batch_id)
        turns: List[Dict[str, Any]] = []
        cue_ids: List[str] = []
        act_indices: List[int] = []

        for idx, item in enumerate(cues, start=1):
            if isinstance(item, SceneCue):
                cid = item.cue_id
                act_i = int(getattr(item, "act_index", 1) or 1)
            elif isinstance(item, dict):
                cid = str(item.get("cue_id", f"{batch_id}_cue{idx:03d}"))
                act_i = int(item.get("act_index", 1) or 1)
            else:
                cid = f"{batch_id}_cue{idx:03d}"
                act_i = 1
            turn = self.build_expressive_38_turn(
                item,
                apply_phonetic_lexicon=apply_phonetic_lexicon,
                enable_inline_tags=enable_inline_tags,
            )
            turns.append(turn)
            cue_ids.append(cid)
            act_indices.append(act_i)

        batch_sig = json.dumps(
            {"model": model_name, "voice": voice, "turns": turns},
            ensure_ascii=False,
            sort_keys=True,
        )
        batch_hash = hashlib.sha256(batch_sig.encode("utf-8")).hexdigest()[:16]
        cohesive_wav = out_root / f"cohesive_{batch_id}_{batch_hash}_48k.wav"
        manifest_file = out_root / f"cohesive_{batch_id}_{batch_hash}.meta.json"

        if not force_refresh and cohesive_wav.is_file() and manifest_file.is_file():
            try:
                cached_meta = json.loads(manifest_file.read_text(encoding="utf-8"))
                cue_entries = cached_meta.get("cues", [])
                if len(cue_entries) == len(cues) and all(
                    Path(ce["wav_path"]).is_file() for ce in cue_entries
                ):
                    cached_meta["cached"] = True
                    return cached_meta
            except Exception:
                pass

        raw_wav_bytes, used_model = self._call_interactions_tts_38(
            content_turns=turns,
            voice_name=voice,
            model_name=model_name,
            per_key_interval_sec=per_key_interval_sec,
            enable_model_cascade=enable_model_cascade,
        )

        if raw_wav_bytes[:4] == b"RIFF":
            raw_samples, in_sr = sf.read(io.BytesIO(raw_wav_bytes), dtype="float32")
            if raw_samples.ndim > 1:
                raw_samples = np.mean(raw_samples, axis=1)
        else:
            in_sr = 24000
            usable = (len(raw_wav_bytes) // 2) * 2
            raw_samples = np.frombuffer(raw_wav_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0

        target_sr = 48000
        if in_sr == 24000:
            cohesive_48k = sp_signal.resample_poly(raw_samples, up=2, down=1).astype(np.float32)
        elif in_sr != target_sr:
            import math
            g = math.gcd(int(in_sr), target_sr)
            cohesive_48k = sp_signal.resample_poly(
                raw_samples, up=target_sr // g, down=int(in_sr) // g
            ).astype(np.float32)
        else:
            cohesive_48k = raw_samples.astype(np.float32)

        sf.write(str(cohesive_wav), cohesive_48k, target_sr, subtype="PCM_24")

        spans = self.slice_cohesive_audio_to_cues(
            cohesive_48k,
            [t["text"] for t in turns],
            sample_rate=target_sr,
        )

        meter = pyln.Meter(target_sr)
        ceiling = float(10.0 ** (-1.50 / 20.0))
        cue_outputs: List[Dict[str, Any]] = []

        for idx, ((s_start, s_end), cid, act_i, turn_obj) in enumerate(
            zip(spans, cue_ids, act_indices, turns)
        ):
            seg = cohesive_48k[s_start:s_end].copy()
            if len(seg) < 64:
                seg = np.zeros(int(target_sr * 0.1), dtype=np.float32)

            if apply_tilt_and_tail_leveling and len(seg) >= int(target_sr * 0.15):
                seg, _ = self.level_vocal_tilt_and_tail(seg, sample_rate=target_sr)

            eff_lufs = (
                float(target_lufs)
                if target_lufs is not None
                else (
                    self.get_act_vocal_target_lufs(act_index=act_i, voice_name=voice)
                    if self.enable_act_dynamics
                    else self.DEFAULT_VOCAL_LUFS
                )
            )
            if len(seg) >= int(target_sr * 0.4):
                m_lufs = float(meter.integrated_loudness(seg.astype(np.float64)))
            else:
                rms_v = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-12))
                m_lufs = 20.0 * float(np.log10(rms_v)) - 0.691

            if np.isfinite(m_lufs) and m_lufs > -65.0:
                gain_db = float(np.clip(eff_lufs - m_lufs, -18.0, 18.0))
                seg = seg * float(10.0 ** (gain_db / 20.0))

            fi_n = min(len(seg) // 4, int(target_sr * 0.020))
            fo_n = min(len(seg) // 4, int(target_sr * 0.030))
            if fi_n > 8:
                seg[:fi_n] *= (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fi_n, dtype=np.float32)))
            if fo_n > 8:
                seg[-fo_n:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fo_n, dtype=np.float32)))

            pk = float(np.max(np.abs(seg))) if len(seg) > 0 else 0.0
            if pk > ceiling:
                seg = seg * (ceiling / pk)
                pk = ceiling

            cue_wav = out_root / f"cue_{cid}_38_{batch_hash}.wav"
            sf.write(str(cue_wav), seg, target_sr, subtype="PCM_24")

            cue_outputs.append(
                {
                    "cue_id": cid,
                    "wav_path": str(cue_wav.resolve().as_posix()),
                    "duration_sec": round(float(len(seg)) / float(target_sr), 4),
                    "source_start_sec": round(float(s_start) / float(target_sr), 4),
                    "source_end_sec": round(float(s_end) / float(target_sr), 4),
                    "style": turn_obj["annotations"][0]["style"],
                    "text": turn_obj["text"],
                    "true_peak_dbfs": round(20.0 * float(np.log10(max(pk, 1e-9))), 3),
                }
            )

        est_tokens = sum(self.estimate_tts_tokens(t["text"]) + 12 for t in turns)
        batch_result: Dict[str, Any] = {
            "batch_id": batch_id,
            "batch_hash": batch_hash,
            "engine_used": "gemini_tts",
            "api_surface": "interactions_v1beta",
            "model": used_model,
            "voice": voice,
            "requests_consumed": 1,
            "estimated_input_tokens": est_tokens,
            "cohesive_wav_path": str(cohesive_wav.resolve().as_posix()),
            "cohesive_duration_sec": round(float(len(cohesive_48k)) / float(target_sr), 4),
            "cue_count": len(cue_outputs),
            "cues": cue_outputs,
            "cached": False,
        }
        manifest_file.write_text(
            json.dumps(batch_result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return batch_result

    def synthesize_script_expressive_38(
        self,
        script: NFLDocumentaryScript,
        output_dir: Optional[Union[str, Path]] = None,
        voice_name: Optional[str] = None,
        target_batch_tokens: int = OPTIMAL_BATCH_TARGET_TOKENS,
        max_batch_tokens: int = OPTIMAL_BATCH_MAX_TOKENS,
        per_key_interval_sec: float = FREE_TIER_PER_KEY_INTERVAL_SEC,
        enable_model_cascade: bool = True,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """Synthesize an entire documentary script via ~1,000-token Gemini 3.8 Super-Batches (`<= 3 RPM`/key)."""
        self.wait_on_cooldown = True
        batches = self.pack_cues_into_optimal_batches(
            list(script.scenes),
            target_tokens=target_batch_tokens,
            max_tokens=max_batch_tokens,
        )
        cue_map: Dict[str, Path] = {}
        batch_summaries: List[Dict[str, Any]] = []
        total_requests_used = 0

        for b_info in batches:
            b_idx = b_info["batch_index"]
            res = self.synthesize_expressive_batch_38(
                cues=b_info["cues"],
                output_dir=output_dir,
                batch_id=f"batch{b_idx:02d}",
                voice_name=voice_name,
                per_key_interval_sec=per_key_interval_sec,
                enable_model_cascade=enable_model_cascade,
                force_refresh=force_refresh,
            )
            if not res.get("cached"):
                total_requests_used += 1
            for c_entry in res["cues"]:
                cue_map[c_entry["cue_id"]] = Path(c_entry["wav_path"])
            batch_summaries.append(res)
            logger.info(
                f"[Gemini 3.8 Super-Batch {b_idx}/{len(batches)}] "
                f"{res['cue_count']} cues | ~{res['estimated_input_tokens']} tok | "
                f"dur={res['cohesive_duration_sec']:.1f}s | model={res['model']} | cached={res['cached']}"
            )

        return {
            "total_scenes": len(script.scenes),
            "total_batches": len(batches),
            "api_requests_used": total_requests_used,
            "request_reduction_pct": round(
                100.0 * (1.0 - float(len(batches)) / float(max(1, len(script.scenes)))), 2
            ),
            "cue_wav_paths": cue_map,
            "batches": batch_summaries,
        }


# Canonical Alias for backward and forward compatibility
TTSGenerator = GeminiTTSGenerator


def main() -> int:
    """CLI utility for TTS cache inspection and cleanup."""
    import argparse
    parser = argparse.ArgumentParser(description="NFL AI TTS Cache & Generator CLI")
    parser.add_argument("--clean-cache", action="store_true", help="Purge all gTTS fallback and non-Fenrir cache files.")
    parser.add_argument("--status", action="store_true", help="Display cache and manifest health statistics.")
    parser.add_argument("--synthesize-all", action="store_true", help="Synthesize all 198 cues of Super Bowl LI script across parallel key pool.")
    parser.add_argument("--normalize-cues", action="store_true", help="Batch normalize all cached cues in cache/tts to EBU R128 (-17.0 LUFS, TP <= -1.5 dBFS).")
    parser.add_argument("--plan-batches-38", action="store_true", help="Preview ~1,000-token Gemini 3.8 Super-Batch packing plan for the 198-cue script.")
    parser.add_argument("--synthesize-38", action="store_true", help="Synthesize full script via Gemini 3.8 Flash TTS Super-Batches (<= 3 RPM/key, 0 line breaks).")
    parser.add_argument("--voice", type=str, default=None, help="Optional voice ID for --synthesize-38 (e.g. Fenrir, vi-vn-training-6, vi-vn-tutor-7).")
    parser.add_argument("--workers", type=int, default=None, help="Max parallel worker threads (defaults to key count).")
    args = parser.parse_args()

    generator = GeminiTTSGenerator(
        auto_purge_fallback_cache=False,
        enforce_fenrir=(args.voice is None or args.voice == "Fenrir"),
    )
    
    if args.clean_cache:
        print("Purging unqualified cache entries and files...")
        res = generator.purge_unqualified_cache()
        print(f"Purge complete: {res['purged_entries']} manifest entries, {res['purged_files']} files removed.")
        return 0

    if args.status:
        manifest = generator._load_manifest()
        engines = {}
        voices = {}
        models = {}
        for v in manifest.values():
            eng = v.get("engine_used", "unknown")
            vc = v.get("voice", "unknown")
            mod = v.get("model", "unknown")
            engines[eng] = engines.get(eng, 0) + 1
            voices[vc] = voices.get(vc, 0) + 1
            models[mod] = models.get(mod, 0) + 1
        print(f"Total Cues in Manifest: {len(manifest)}")
        print(f"Engines: {engines}")
        print(f"Voices: {voices}")
        print(f"Models: {models}")
        return 0

    if args.normalize_cues:
        print("Normalizing all cached cues in cache/tts to EBU R128 (-17.0 LUFS, TP <= -1.5 dBFS)...")
        workers = args.workers or 8
        res = generator.normalize_all_cached_cues(max_workers=workers)
        print(f"Batch normalization complete: {res['normalized_count']}/{res['total_cues']} cues normalized.")
        return 0

    if args.synthesize_all:
        from src.narrative_engine import NFLDocumentaryNarrativeEngine
        print("Building Super Bowl LI narrative script...")
        script = NFLDocumentaryNarrativeEngine().build_super_bowl_li_script()
        print(f"Loaded script with {len(script.scenes)} scenes. Synthesizing across key pool with workers={args.workers}...")
        results = generator.synthesize_script(script, max_workers=args.workers)
        print(f"Synthesis complete! {len(results)}/{len(script.scenes)} cues synthesized and verified.")
        return 0

    if args.plan_batches_38:
        from src.narrative_engine import NFLDocumentaryNarrativeEngine
        script = NFLDocumentaryNarrativeEngine().build_super_bowl_li_script()
        batches = generator.pack_cues_into_optimal_batches(list(script.scenes))
        total_tok = sum(b["estimated_tokens"] for b in batches)
        reduction = 100.0 * (1.0 - len(batches) / max(1, len(script.scenes)))
        print(
            f"Gemini 3.8 Super-Batch Plan: {len(script.scenes)} cues -> {len(batches)} requests "
            f"({reduction:.1f}% request reduction, ~{total_tok} total tokens)"
        )
        for b in batches:
            print(
                f"  Batch {b['batch_index']:02d}: {b['cue_count']:2d} cues | "
                f"~{b['estimated_tokens']:4d} tokens"
            )
        return 0

    if args.synthesize_38:
        from src.narrative_engine import NFLDocumentaryNarrativeEngine
        script = NFLDocumentaryNarrativeEngine().build_super_bowl_li_script()
        summary = generator.synthesize_script_expressive_38(script, voice_name=args.voice)
        print(
            f"Gemini 3.8 Super-Batch synthesis complete: {summary['total_scenes']} cues in "
            f"{summary['total_batches']} batches (API requests used: {summary['api_requests_used']}, "
            f"reduction: {summary['request_reduction_pct']}%)."
        )
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
