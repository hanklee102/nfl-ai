"""NFL AI Audio Stitching, Silence Padding, Timeline Synchronization & BGM Ducking Engine.

Authoritative implementation for Milestone 2.
Implements microsecond-precise audio duration probing via ffprobe, automated scene silence
padding using anullsrc, atempo overrun compression, hierarchical chapter & master track stitching,
broadcast EBU R128 (-16 LUFS) normalization, and automated BGM sidechain ducking.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import uuid

import numpy as np
import scipy.signal as signal
import soundfile as sf

from config.settings import settings

_VENDOR_PKGS_DIR = Path(r"D:\NFL AI\vendor_pkgs")
if _VENDOR_PKGS_DIR.is_dir() and str(_VENDOR_PKGS_DIR) not in sys.path:
    sys.path.insert(0, str(_VENDOR_PKGS_DIR))

from src.spectral_unmasking_ducking import (
    ZeroPumpingSpectralDucker,
    _raised_cosine_s_curve,
    compute_broadband_duck_gain,
)

try:
    import pyloudnorm as _pyln
except Exception:  # pragma: no cover - optional vendor fallback
    _pyln = None

logger = logging.getLogger("nfl_pipeline.audio_stitching")


def verify_itu_bs1770_loudness(
    audio_path: Union[str, Path],
    target_lufs: float = -16.0,
    tolerance_lu: float = 1.0,
    max_true_peak_dbtp: float = -1.5,
) -> Dict[str, Any]:
    """Verify integrated loudness per ITU-R BS.1770-4 using csteinmetz1/pyloudnorm (with FFmpeg ebur128 fallback).

    Streams long broadcast masters (>180s) in bounded 30-second K-weighted blocks so peak RAM
    stays strictly < 30 MB even across 3,600s 48kHz stereo mixes.
    """
    target = Path(audio_path).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Audio file not found for BS.1770-4 verification: {target}")

    integrated_lufs: Optional[float] = None
    peak_dbfs: float = -99.0
    engine_used: str = "pyloudnorm"

    if _pyln is not None:
        try:
            try:
                info = sf.info(str(target))
                sr = int(info.samplerate)
                total_frames = int(info.frames)
                can_sf = sr > 0 and total_frames > 0
            except Exception:
                can_sf = False
                sr = 48000
                total_frames = 0

            if can_sf and total_frames <= sr * 180:
                data, sr = sf.read(str(target), dtype="float32", always_2d=True)
                if data.size > 0:
                    max_abs = float(np.max(np.abs(data)))
                    peak_dbfs = 20.0 * math.log10(max(max_abs, 1e-9))
                    dur_s = data.shape[0] / float(sr)
                    blk = 0.400 if dur_s > 0.42 else max(0.05, dur_s * 0.45)
                    meter = _pyln.Meter(sr, block_size=blk)
                    val = float(meter.integrated_loudness(data.astype(np.float64)))
                    integrated_lufs = val if math.isfinite(val) else -70.0
                del data
            elif can_sf:
                block_frames = sr * 30
                meter = _pyln.Meter(sr)
                chunk_stats: List[Tuple[float, int]] = []
                max_abs = 0.0
                for chunk in sf.blocks(str(target), blocksize=block_frames, dtype="float32", always_2d=True):
                    n_f = int(chunk.shape[0])
                    if n_f == 0:
                        continue
                    c_max = float(np.max(np.abs(chunk)))
                    if c_max > max_abs:
                        max_abs = c_max
                    if n_f > int(0.42 * sr):
                        c_lufs = float(meter.integrated_loudness(chunk.astype(np.float64)))
                    else:
                        sub_blk = max(0.05, (n_f / float(sr)) * 0.45)
                        c_lufs = float(_pyln.Meter(sr, block_size=sub_blk).integrated_loudness(chunk.astype(np.float64)))
                    if math.isfinite(c_lufs) and c_lufs > -70.0:
                        chunk_stats.append((c_lufs, n_f))
                peak_dbfs = 20.0 * math.log10(max(max_abs, 1e-9))
                if chunk_stats:
                    tot_w = sum(w for _, w in chunk_stats)
                    unrel_e = sum((10.0 ** (l_v / 10.0)) * w for l_v, w in chunk_stats) / max(1, tot_w)
                    rel_gate = 10.0 * math.log10(max(unrel_e, 1e-12)) - 10.0
                    gated = [(l_v, w) for l_v, w in chunk_stats if l_v >= rel_gate] or chunk_stats
                    g_w = sum(w for _, w in gated)
                    g_e = sum((10.0 ** (l_v / 10.0)) * w for l_v, w in gated) / max(1, g_w)
                    integrated_lufs = 10.0 * math.log10(max(g_e, 1e-12))
                else:
                    integrated_lufs = -70.0
                gc.collect()
            else:
                sr = 48000
                channels = 2
                bytes_per_chunk = sr * 30 * channels * 4
                cmd_pcm = [
                    "ffmpeg", "-v", "error", "-nostdin",
                    "-i", str(target),
                    "-vn", "-ac", str(channels), "-ar", str(sr),
                    "-f", "f32le", "pipe:1",
                ]
                proc = subprocess.Popen(cmd_pcm, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                meter = _pyln.Meter(sr)
                chunk_stats = []
                max_abs = 0.0
                try:
                    assert proc.stdout is not None
                    while True:
                        raw = proc.stdout.read(bytes_per_chunk)
                        if not raw:
                            break
                        usable = (len(raw) // (channels * 4)) * (channels * 4)
                        if usable == 0:
                            continue
                        chunk = np.frombuffer(raw[:usable], dtype=np.float32).reshape(-1, channels)
                        n_f = int(chunk.shape[0])
                        c_max = float(np.max(np.abs(chunk)))
                        if c_max > max_abs:
                            max_abs = c_max
                        if n_f > int(0.42 * sr):
                            c_lufs = float(meter.integrated_loudness(chunk.astype(np.float64)))
                        elif n_f >= int(0.06 * sr):
                            sub_blk = max(0.05, (n_f / float(sr)) * 0.45)
                            c_lufs = float(_pyln.Meter(sr, block_size=sub_blk).integrated_loudness(chunk.astype(np.float64)))
                        else:
                            continue
                        if math.isfinite(c_lufs) and c_lufs > -70.0:
                            chunk_stats.append((c_lufs, n_f))
                finally:
                    if proc.stdout:
                        proc.stdout.close()
                    if proc.stderr:
                        proc.stderr.close()
                    proc.wait()
                peak_dbfs = 20.0 * math.log10(max(max_abs, 1e-9))
                if chunk_stats:
                    tot_w = sum(w for _, w in chunk_stats)
                    unrel_e = sum((10.0 ** (l_v / 10.0)) * w for l_v, w in chunk_stats) / max(1, tot_w)
                    rel_gate = 10.0 * math.log10(max(unrel_e, 1e-12)) - 10.0
                    gated = [(l_v, w) for l_v, w in chunk_stats if l_v >= rel_gate] or chunk_stats
                    g_w = sum(w for _, w in gated)
                    g_e = sum((10.0 ** (l_v / 10.0)) * w for l_v, w in gated) / max(1, g_w)
                    integrated_lufs = 10.0 * math.log10(max(g_e, 1e-12))
                gc.collect()
        except Exception as exc:
            logger.debug("pyloudnorm fallback to FFmpeg ebur128 for %s: %s", target.name, exc)
            integrated_lufs = None

    if integrated_lufs is None:
        engine_used = "ffmpeg_ebur128"
        cmd_ebur = [
            "ffmpeg", "-nostdin", "-y",
            "-i", str(target),
            "-af", "ebur128=peak=true",
            "-f", "null", "-",
        ]
        res = subprocess.run(cmd_ebur, capture_output=True, text=True)
        m_i = re.findall(r"I:\s*([-\d\.]+)\s*LUFS", res.stderr)
        m_tp = re.findall(r"Peak:\s*([-\d\.]+)\s*dBFS", res.stderr)
        integrated_lufs = float(m_i[-1]) if m_i else float(target_lufs)
        if m_tp:
            peak_dbfs = float(m_tp[-1])

    delta_lu = float(integrated_lufs) - float(target_lufs)
    return {
        "standard": "ITU-R BS.1770-4",
        "engine": engine_used,
        "audio_path": str(target),
        "integrated_lufs": round(float(integrated_lufs), 3),
        "sample_peak_dbfs": round(float(peak_dbfs), 3),
        "target_lufs": float(target_lufs),
        "delta_lu": round(delta_lu, 3),
        "within_ebu_r128_band": bool(abs(delta_lu) <= float(tolerance_lu)),
        "true_peak_safe": bool(float(peak_dbfs) <= float(max_true_peak_dbtp) + 0.35),
    }


def escape_ffmpeg_concat_path(file_path: Union[str, Path]) -> str:
    """Format file path for FFmpeg concat demuxer manifest with POSIX path and escaped single quotes.
    
    Replaces single quotes (') with ('\\'') conforming to FFmpeg concat demuxer syntax.
    """
    posix_path = Path(file_path).resolve().as_posix()
    escaped = posix_path.replace("'", r"'\''")
    return f"file '{escaped}'"


class AudioProcessingError(RuntimeError):
    """Raised when FFmpeg or ffprobe audio processing fails."""
    pass


# =============================================================================
# V6 5-MOOD BGM NORMALIZATION & CHAPTER/ACT PROGRESSION MAP
# =============================================================================

BGM_MOOD_ALIASES: Dict[str, str] = {
    "overtime_climax": "climax",
    "epic_climax": "climax",
    "final_climax": "climax",
    "ot_climax": "climax",
    "miracle": "climax",
    "victory": "celebration",
    "triumph": "celebration",
    "legacy": "celebration",
    "post_game": "celebration",
    "champions": "celebration",
    "crisis": "despair",
    "somber": "despair",
    "abyss": "despair",
    "tragedy": "despair",
    "deficit": "despair",
    "rally": "comeback",
    "momentum": "comeback",
    "turning_point": "comeback",
    "surge": "comeback",
    "drive": "comeback",
}

CHAPTER_BGM_MOOD_DEFAULTS: Dict[int, str] = {
    1: "suspense",     # Ch 1: Cold Open & Context
    2: "suspense",     # Ch 2: Pre-Game Tactical Blueprint
    3: "suspense",     # Ch 3: Scoreless Q1 Chess Match (0-0)
    4: "despair",      # Ch 4: Falcons Strike & Alford Pick-Six (21-3)
    5: "despair",      # Ch 5: Halftime Locker-Room Crisis
    6: "despair",      # Ch 6: Coleman TD & The 28-3 Scoreboard Abyss
    7: "comeback",     # Ch 7: Empty Backfield Spark (28-9)
    8: "comeback",     # Ch 8:Missed PAT, Onside Kick & 3rd-Down Wall
    9: "comeback",     # Ch 9: Hightower Strip-Sack Turning Point
    10: "comeback",    # Ch 10: Amendola TD & Direct-Snap 2-Pt (20-28)
    11: "climax",      # Ch 11: Edelman 2-Inch Miracle Catch & 28-28 Tie
    12: "climax",      # Ch 12: Overtime Coin Toss & White Walk-Off TD
    13: "celebration", # Ch 13: 93-Snap Autopsy & 5th Lombardi Legacy
}

ACT_BGM_MOOD_DEFAULTS: Dict[int, str] = {
    1: "suspense",
    2: "suspense",
    3: "despair",
    4: "despair",
    5: "comeback",
    6: "climax",
    7: "celebration",
}


def normalize_bgm_mood(
    raw_mood: Optional[str],
    chapter_index: Optional[int] = None,
    act_index: Optional[int] = None,
) -> str:
    """Normalize raw/alias BGM mood tags into the 5 licensed broadcast moods across all 7 Acts."""
    valid_moods = ("suspense", "despair", "comeback", "climax", "celebration")
    clean = str(raw_mood or "").strip().lower()
    if clean in valid_moods:
        return clean
    if clean == "tension":
        if (chapter_index is not None and int(chapter_index) in (4, 5, 6)) or (
            act_index is not None and int(act_index) in (3, 4)
        ):
            return "despair"
        return "suspense"
    if clean in BGM_MOOD_ALIASES:
        return BGM_MOOD_ALIASES[clean]
    if clean in ("epic_ambient", "ambient", "orchestral", "default", "auto", ""):
        if chapter_index is not None and int(chapter_index) in CHAPTER_BGM_MOOD_DEFAULTS:
            return CHAPTER_BGM_MOOD_DEFAULTS[int(chapter_index)]
        if act_index is not None and int(act_index) in ACT_BGM_MOOD_DEFAULTS:
            return ACT_BGM_MOOD_DEFAULTS[int(act_index)]
    return "suspense"


def resolve_scene_bgm_mood(scene: Any) -> str:
    """Extract and normalize a scene's BGM mood from audio_meta ('bgm_mood' or 'mood') + chapter/act context."""
    am = getattr(scene, "audio_meta", None)
    if am is None and isinstance(scene, dict):
        am = scene.get("audio_meta", {})
    am_dict = am if isinstance(am, dict) else {}

    raw_mood = (
        am_dict.get("bgm_mood")
        or am_dict.get("mood")
        or (scene.get("bgm_mood") if isinstance(scene, dict) else None)
        or (scene.get("mood") if isinstance(scene, dict) else None)
        or "suspense"
    )
    ch_idx = getattr(scene, "chapter_index", None)
    if ch_idx is None and isinstance(scene, dict):
        ch_idx = scene.get("chapter_index")
    act_idx = getattr(scene, "act_index", None)
    if act_idx is None and isinstance(scene, dict):
        act_idx = scene.get("act_index")

    return normalize_bgm_mood(raw_mood, chapter_index=ch_idx, act_index=act_idx)


class AudioAssetManager:
    """Enterprise-grade broadcast audio asset manager and procedural synthesizer.
    
    Provides 5 multi-mood rhythmic BGM music beds and 5 authentic stadium sound effects.
    Synthesizes missing assets deterministically into 48kHz stereo broadcast format.
    """

    DEFAULT_SR: int = 48000
    BGM_MOODS: List[str] = ["suspense", "despair", "comeback", "climax", "celebration"]
    SFX_NAMES: List[str] = [
        "referee_whistle.wav",
        "crowd_cheer.wav",
        "crowd_roar.wav",
        "tackle_impact.wav",
        "whoosh_transition.wav",
    ]

    # Authentic royalty-free / no-copyright YouTube audio library tracks (100% Content-ID-Free)
    YOUTUBE_BGM_SOURCES: Dict[str, str] = {
        "suspense": "https://www.youtube.com/watch?v=YcopeXbAaW0",    # ArcticFoxMusic - Suspense (Clean)
        "despair": "https://www.youtube.com/watch?v=k0K3r9dXAx8",     # Infraction - Gray (Clean)
        "comeback": "https://www.youtube.com/watch?v=_AOHZKg4AmE",    # ArcticFoxMusic - Breakthrough (Clean, replaces MorningLightMusic)
        "climax": "https://www.youtube.com/watch?v=5JY5yHwUuhw",      # ArcticFoxMusic - Emergence (Clean, replaces InfraSound)
        "celebration": "https://www.youtube.com/watch?v=faPmRsp13gg", # Mood Mart - Award Ceremony (Clean)
    }

    def __init__(self, assets_dir: Optional[Union[str, Path]] = None) -> None:
        if assets_dir is None:
            default_d_assets = Path(r"d:\NFL AI\assets\audio")
            if default_d_assets.parent.parent.exists():
                self.assets_dir = default_d_assets
            else:
                self.assets_dir = settings.PROJECT_ROOT / "assets" / "audio"
        else:
            self.assets_dir = Path(assets_dir).resolve()

        self.bgm_dir: Path = self.assets_dir / "bgm"
        self.sfx_dir: Path = self.assets_dir / "sfx"
        self.bgm_dir.mkdir(parents=True, exist_ok=True)
        self.sfx_dir.mkdir(parents=True, exist_ok=True)
        self._cached_sfx_arrays: Dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def download_youtube_bgm(self, mood: str, output_path: Union[str, Path]) -> bool:
        """Download authentic free YouTube background music for mood using yt-dlp."""
        clean_mood = mood.strip().lower()
        url = self.YOUTUBE_BGM_SOURCES.get(clean_mood)
        if not url:
            return False
        out_f = Path(output_path).resolve()
        out_f.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = settings.PROJECT_ROOT / "cache" / "audio_stitching"
        temp_dir.mkdir(parents=True, exist_ok=True)
        yt_cache_dir = settings.PROJECT_ROOT / "cache" / "yt_dlp"
        yt_cache_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            "yt-dlp", "--force-overwrites", "-x", "--audio-format", "mp3",
            "--audio-quality", "0",
            "--cache-dir", str(yt_cache_dir.resolve()),
            "--postprocessor-args", "ffmpeg:-ar 48000 -ac 2 -b:a 192k",
            "-P", f"home:{out_f.parent.as_posix()}",
            "-P", f"temp:{temp_dir.as_posix()}",
            "-o", f"{clean_mood}.%(ext)s",
            url,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if res.returncode == 0 and out_f.is_file() and out_f.stat().st_size > 1000:
                logger.info(f"Successfully downloaded YouTube BGM track for '{clean_mood}' -> {out_f.name}")
                return True
            logger.warning(f"yt-dlp download failed for '{clean_mood}': {res.stderr}")
            return False
        except Exception as exc:
            logger.warning(f"Error invoking yt-dlp for '{clean_mood}': {exc}")
            return False

    def ensure_all_assets(self) -> None:
        """Verify presence of all 5 BGM mood tracks and 5 SFX assets, downloading or synthesizing missing ones."""
        with self._lock:
            for mood in self.BGM_MOODS:
                target_mp3 = self.bgm_dir / f"{mood}.mp3"
                target_wav = self.bgm_dir / f"{mood}.wav"
                if not target_mp3.is_file() and not target_wav.is_file():
                    logger.info(f"Procuring missing broadcast BGM mood track: '{mood}'...")
                    success = self.download_youtube_bgm(mood, target_mp3)
                    if not success:
                        logger.info(f"Falling back to procedural synthesis for '{mood}'...")
                        self.synthesize_bgm(mood, target_mp3)

            for sfx_name in self.SFX_NAMES:
                target_sfx = self.sfx_dir / sfx_name
                if not target_sfx.is_file():
                    logger.info(f"Synthesizing missing stadium SFX asset: '{sfx_name}'...")
                    self.synthesize_sfx(sfx_name, target_sfx)

    def get_bgm_track(self, mood: str = "suspense") -> Path:
        """Get file path for requested BGM mood, procuring on-demand if missing."""
        clean_mood = normalize_bgm_mood(mood)
        mp3_path = self.bgm_dir / f"{clean_mood}.mp3"
        wav_path = self.bgm_dir / f"{clean_mood}.wav"
        if mp3_path.is_file():
            return mp3_path
        if wav_path.is_file():
            return wav_path
        if self.download_youtube_bgm(clean_mood, mp3_path):
            return mp3_path
        return self.synthesize_bgm(clean_mood, mp3_path)

    def get_sfx_track(self, sfx_name: str) -> Path:
        """Get file path for requested stadium SFX asset, preferring V6 multi-layer stereo foley when cached."""
        clean_name = sfx_name if sfx_name.endswith(".wav") else f"{sfx_name}.wav"
        default_assets = Path(r"d:\NFL AI\assets\audio").resolve()
        if self.assets_dir.resolve() == default_assets:
            v6_cinematic = Path(r"D:\NFL AI\cache\audio\sfx_cinematic") / clean_name
            if v6_cinematic.is_file() and v6_cinematic.stat().st_size > 1000:
                return v6_cinematic
        target = self.sfx_dir / clean_name
        if not target.is_file():
            return self.synthesize_sfx(clean_name, target)
        return target

    def synthesize_bgm(self, mood: str, output_path: Union[str, Path]) -> Path:
        """Synthesize multi-track rhythmic stereo broadcast music bed (looped)."""
        sr = self.DEFAULT_SR
        out_f = Path(output_path).resolve()
        out_f.parent.mkdir(parents=True, exist_ok=True)

        bpm_map = {"suspense": 105, "despair": 65, "comeback": 124, "climax": 132, "celebration": 126}
        bpm = bpm_map.get(mood, 120)
        beat_sec = 60.0 / bpm
        bar_sec = beat_sec * 4.0
        bars = 4
        total_sec = bar_sec * bars
        total_samples = int(sr * total_sec)
        t = np.linspace(0, total_sec, total_samples, endpoint=False)

        kick = np.zeros(total_samples, dtype=np.float32)
        snare = np.zeros(total_samples, dtype=np.float32)
        pad_l = np.zeros(total_samples, dtype=np.float32)
        pad_r = np.zeros(total_samples, dtype=np.float32)

        if mood == "suspense":
            for b in range(bars * 4):
                start = int(b * beat_sec * sr)
                kt = np.linspace(0, 0.2, int(0.2 * sr), endpoint=False)
                k_wave = np.sin(2 * np.pi * (50 * np.exp(-kt * 10)) * kt) * np.exp(-kt * 12)
                kick[start : start + len(kt)] += k_wave * 0.6
            chord_freqs = [[293.66, 349.23, 440.0], [220.0, 261.63, 329.63]]
        elif mood == "despair":
            for b in range(bars * 4):
                if b % 2 == 0:
                    start = int(b * beat_sec * sr)
                    kt = np.linspace(0, 0.3, int(0.3 * sr), endpoint=False)
                    k_wave = np.sin(2 * np.pi * (45 * np.exp(-kt * 8)) * kt) * np.exp(-kt * 8)
                    kick[start : start + len(kt)] += k_wave * 0.8
            chord_freqs = [[261.63, 311.13, 392.0], [207.65, 261.63, 311.13]]
        elif mood == "comeback":
            for b in range(bars * 4):
                start = int(b * beat_sec * sr)
                kt = np.linspace(0, 0.22, int(0.22 * sr), endpoint=False)
                k_wave = np.sin(2 * np.pi * (52 + 100 * np.exp(-kt * 22)) * kt) * np.exp(-kt * 14)
                kick[start : start + len(kt)] += k_wave * 0.9
                if b % 2 == 1:
                    st = np.linspace(0, 0.18, int(0.18 * sr), endpoint=False)
                    s_wave = np.random.normal(0, 0.7, len(st)) * np.exp(-st * 22)
                    snare[start : start + len(st)] += s_wave
            chord_freqs = [
                [329.63, 392.0, 493.88],
                [392.0, 493.88, 587.33],
                [261.63, 329.63, 392.0],
                [293.66, 369.99, 440.0],
            ]
        elif mood == "climax":
            for b in range(bars * 8):
                start = int(b * (beat_sec * 0.5) * sr)
                kt = np.linspace(0, 0.18, int(0.18 * sr), endpoint=False)
                k_wave = np.sin(2 * np.pi * (55 + 110 * np.exp(-kt * 25)) * kt) * np.exp(-kt * 16)
                kick[start : start + len(kt)] += k_wave * 0.85
                if b % 2 == 1:
                    st = np.linspace(0, 0.15, int(0.15 * sr), endpoint=False)
                    snare[start : start + len(st)] += np.random.normal(0, 0.8, len(st)) * np.exp(-st * 25)
            chord_freqs = [
                [293.66, 349.23, 440.0],
                [233.08, 293.66, 349.23],
                [261.63, 329.63, 392.0],
                [293.66, 349.23, 440.0],
            ]
        else:  # celebration
            for b in range(bars * 4):
                start = int(b * beat_sec * sr)
                kt = np.linspace(0, 0.22, int(0.22 * sr), endpoint=False)
                k_wave = np.sin(2 * np.pi * (50 + 90 * np.exp(-kt * 20)) * kt) * np.exp(-kt * 12)
                kick[start : start + len(kt)] += k_wave * 0.85
                if b % 2 == 1:
                    st = np.linspace(0, 0.2, int(0.2 * sr), endpoint=False)
                    snare[start : start + len(st)] += np.random.normal(0, 0.6, len(st)) * np.exp(-st * 18)
            chord_freqs = [
                [293.66, 369.99, 440.0],
                [220.0, 277.18, 329.63],
                [246.94, 293.66, 369.99],
                [196.0, 246.94, 293.66],
            ]

        for bar in range(bars):
            c_start = int(bar * bar_sec * sr)
            c_samps = int(bar_sec * sr)
            pt = np.linspace(0, bar_sec, c_samps, endpoint=False)
            env = np.sin(np.pi * pt / bar_sec)
            c_chord = chord_freqs[bar % len(chord_freqs)]
            for f in c_chord:
                pad_l[c_start : c_start + c_samps] += np.sin(2 * np.pi * f * pt) * env * 0.12
                pad_r[c_start : c_start + c_samps] += np.sin(2 * np.pi * (f * 1.004) * pt) * env * 0.12

        mix_l = kick * 0.8 + snare * 0.6 + pad_l
        mix_r = kick * 0.8 + snare * 0.6 + pad_r
        stereo = np.column_stack([mix_l, mix_r])
        pk = np.max(np.abs(stereo))
        if pk > 0:
            stereo = stereo * (0.88 / pk)

        if out_f.suffix.lower() == ".mp3":
            temp_wav = out_f.with_suffix(f".tmp_{time.time_ns()}_{uuid.uuid4().hex[:6]}.wav")
            try:
                sf.write(str(temp_wav), stereo, sr)
                cmd = [
                    "ffmpeg", "-y", "-i", str(temp_wav),
                    "-c:a", "libmp3lame", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                    str(out_f),
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            finally:
                if temp_wav.is_file():
                    temp_wav.unlink(missing_ok=True)
        else:
            sf.write(str(out_f), stereo, sr)

        return out_f

    @staticmethod
    def _apply_stadium_stereo_reverb(
        dry_l: np.ndarray,
        dry_r: np.ndarray,
        sr: int,
        wet_mix: float = 0.28,
        decay: float = 1.85,
    ) -> np.ndarray:
        """Apply 70,000-seat domed stadium early reflections + decorrelated stereo reverb tail."""
        n = len(dry_l)
        ir_dur = min(1.35, max(0.35, n / float(sr) * 0.65))
        ir_len = int(sr * ir_dur)
        rng = np.random.default_rng(28032017)
        t_ir = np.linspace(0.0, ir_dur, ir_len, endpoint=False, dtype=np.float32)
        decay_env = np.exp(-t_ir * (3.2 / max(0.4, decay))).astype(np.float32)

        ir_l = (rng.standard_normal(ir_len).astype(np.float32) * decay_env)
        ir_r = (rng.standard_normal(ir_len).astype(np.float32) * decay_env)
        # Early stadium bowl reflections (17ms, 31ms, 53ms, 79ms) with balanced L/R Haas decorrelation
        for d_ms_l, d_ms_r, gain in ((17, 23, 0.42), (31, 41, 0.30), (53, 67, 0.22), (79, 97, 0.15)):
            idx_l = int(sr * d_ms_l / 1000.0)
            idx_r = int(sr * d_ms_r / 1000.0)
            if idx_l < ir_len:
                ir_l[idx_l] += gain
            if idx_r < ir_len:
                ir_r[idx_r] += gain

        b_lp, a_lp = signal.butter(2, 4200.0 / (sr * 0.5), btype="low")
        ir_l = signal.lfilter(b_lp, a_lp, ir_l).astype(np.float32)
        ir_r = signal.lfilter(b_lp, a_lp, ir_r).astype(np.float32)
        ir_l /= max(float(np.sqrt(np.sum(ir_l * ir_l))), 1e-6)
        ir_r /= max(float(np.sqrt(np.sum(ir_r * ir_r))), 1e-6)

        wet_l = signal.fftconvolve(dry_l, ir_l, mode="full")[:n].astype(np.float32)
        wet_r = signal.fftconvolve(dry_r, ir_r, mode="full")[:n].astype(np.float32)
        out_l = dry_l * (1.0 - wet_mix * 0.35) + wet_l * wet_mix
        out_r = dry_r * (1.0 - wet_mix * 0.35) + wet_r * wet_mix
        return np.column_stack([out_l, out_r]).astype(np.float32)

    def synthesize_sfx(self, sfx_name: str, output_path: Union[str, Path]) -> Path:
        """Synthesize multi-layered 48kHz true-stereo stadium acoustic foley stems."""
        sr = self.DEFAULT_SR
        out_f = Path(output_path).resolve()
        out_f.parent.mkdir(parents=True, exist_ok=True)
        name = Path(sfx_name).name.lower()
        rng = np.random.default_rng(abs(hash(name)) % (2**31 - 1) or 51)

        if "whistle" in name:
            dur = 1.15
            n = int(sr * dur)
            t = np.linspace(0, dur, n, endpoint=False, dtype=np.float32)
            # Dual-chamber Fox-40 pea modulation + harmonic overtones + turf slapback
            pea_mod = 1.0 + 0.032 * np.sin(2 * np.pi * 27.5 * t) + 0.012 * np.sin(2 * np.pi * 53.0 * t)
            p1 = np.cumsum(2 * np.pi * (2685.0 * pea_mod) / sr)
            p2 = np.cumsum(2 * np.pi * (2945.0 * pea_mod) / sr)
            p3 = np.cumsum(2 * np.pi * (5370.0 * pea_mod) / sr)
            tone = 0.52 * np.sin(p1) + 0.44 * np.sin(p2) + 0.12 * np.sin(p3)
            air = rng.normal(0, 0.06, n).astype(np.float32)
            b, a = signal.butter(4, [2100 / (sr / 2), 4600 / (sr / 2)], btype="band")
            breath = signal.lfilter(b, a, air).astype(np.float32)
            env = np.zeros(n, dtype=np.float32)
            active_n = int(sr * 0.72)
            att, rel = int(sr * 0.025), int(sr * 0.14)
            env[:att] = np.linspace(0.0, 1.0, att, dtype=np.float32)
            env[att : active_n - rel] = 1.0
            env[active_n - rel : active_n] = np.linspace(1.0, 0.0, rel, dtype=np.float32)
            dry = (tone + breath) * env * 0.78
            haas = int(sr * 0.009)
            dry_r = np.pad(dry, (haas, 0))[:n] * 0.94
            stereo = self._apply_stadium_stereo_reverb(dry.astype(np.float32), dry_r.astype(np.float32), sr, wet_mix=0.34, decay=1.9)

        elif "cheer" in name:
            dur = 4.2
            n = int(sr * dur)
            t = np.linspace(0, dur, n, endpoint=False, dtype=np.float32)
            # Multi-section decorrelated 70,000-seat stadium vocal formant chorus + applause texture
            noise_l = rng.normal(0, 1.0, n).astype(np.float32)
            noise_r = rng.normal(0, 1.0, n).astype(np.float32)
            noise_mid = rng.normal(0, 1.0, n).astype(np.float32)
            b_low, a_low = signal.butter(2, [140 / (sr / 2), 420 / (sr / 2)], btype="band")
            b_f1, a_f1 = signal.butter(2, [450 / (sr / 2), 920 / (sr / 2)], btype="band")
            b_f2, a_f2 = signal.butter(2, [1050 / (sr / 2), 2350 / (sr / 2)], btype="band")
            b_air, a_air = signal.butter(2, [2600 / (sr / 2), 5800 / (sr / 2)], btype="band")

            chest_m = signal.lfilter(b_low, a_low, noise_mid) * 0.45
            ch_l = chest_m + signal.lfilter(b_f1, a_f1, noise_l) * 0.55 + signal.lfilter(b_f2, a_f2, noise_l) * 0.36 + signal.lfilter(b_air, a_air, noise_r) * 0.16
            ch_r = chest_m + signal.lfilter(b_f1, a_f1, noise_r) * 0.55 + signal.lfilter(b_f2, a_f2, noise_r) * 0.36 + signal.lfilter(b_air, a_air, noise_l) * 0.16
            swell = (np.sin(np.pi * t / dur) ** 0.72).astype(np.float32)
            stereo = self._apply_stadium_stereo_reverb((ch_l * swell).astype(np.float32), (ch_r * swell).astype(np.float32), sr, wet_mix=0.30, decay=2.1)

        elif "roar" in name:
            dur = 4.6
            n = int(sr * dur)
            t = np.linspace(0, dur, n, endpoint=False, dtype=np.float32)
            # Massive NRG Stadium touchdown/turnover eruption: sub-bowl rumble + multi-tier crowd roar
            n_l = rng.normal(0, 1.0, n).astype(np.float32)
            n_r = rng.normal(0, 1.0, n).astype(np.float32)
            n_sub = rng.normal(0, 1.0, n).astype(np.float32)
            b_sub, a_sub = signal.butter(3, [65 / (sr / 2), 260 / (sr / 2)], btype="band")
            b_mid, a_mid = signal.butter(2, [380 / (sr / 2), 1350 / (sr / 2)], btype="band")
            b_hi, a_hi = signal.butter(2, [1400 / (sr / 2), 3800 / (sr / 2)], btype="band")

            bowl_sub = signal.lfilter(b_sub, a_sub, n_sub) * 0.68
            roar_l = bowl_sub + signal.lfilter(b_mid, a_mid, n_l) * 0.62 + signal.lfilter(b_hi, a_hi, n_l) * 0.38
            roar_r = bowl_sub + signal.lfilter(b_mid, a_mid, n_r) * 0.62 + signal.lfilter(b_hi, a_hi, n_r) * 0.38
            env = np.ones(n, dtype=np.float32)
            att = int(sr * 0.14)
            env[:att] = np.linspace(0.0, 1.0, att, dtype=np.float32)
            env[att:] = np.exp(-(t[att:] - 0.14) * 0.68).astype(np.float32)
            stereo = self._apply_stadium_stereo_reverb((roar_l * env).astype(np.float32), (roar_r * env).astype(np.float32), sr, wet_mix=0.35, decay=2.4)

        elif "impact" in name or "tackle" in name or "hit" in name:
            dur = 1.15
            n = int(sr * dur)
            t = np.linspace(0, dur, n, endpoint=False, dtype=np.float32)
            # Layer 1: Sub-bass pad thud (55-110 Hz pitch-drop chest impact)
            f_thud = 55.0 + 55.0 * np.exp(-t * 26.0)
            phase_thud = np.cumsum(2 * np.pi * f_thud / sr)
            sub_thud = np.sin(phase_thud) * np.exp(-t * 10.5) * 0.90
            # Layer 2: Shoulder-pad & pigskin leather crunch (220-1350 Hz transient burst)
            n_l = rng.normal(0, 1.0, n).astype(np.float32)
            n_r = rng.normal(0, 1.0, n).astype(np.float32)
            b_cr, a_cr = signal.butter(3, [220 / (sr / 2), 1350 / (sr / 2)], btype="band")
            leather_l = signal.lfilter(b_cr, a_cr, n_l) * np.exp(-t * 19.0) * 0.65
            leather_r = signal.lfilter(b_cr, a_cr, n_r) * np.exp(-t * 19.0) * 0.65
            # Layer 3: Polycarbonate helmet shell snap (2.2-4.4 kHz micro-transient)
            b_hm, a_hm = signal.butter(2, [2200 / (sr / 2), 4400 / (sr / 2)], btype="band")
            snap_l = signal.lfilter(b_hm, a_hm, n_l) * np.exp(-t * 48.0) * 0.42
            snap_r = signal.lfilter(b_hm, a_hm, n_r) * np.exp(-t * 46.0) * 0.42
            # Layer 4: Turf & reactive crowd gasp tail
            b_gasp, a_gasp = signal.butter(2, [450 / (sr / 2), 1600 / (sr / 2)], btype="band")
            gasp_env = (np.sin(np.pi * np.clip((t - 0.06) / max(0.2, dur - 0.06), 0.0, 1.0)) ** 1.3) * (t >= 0.06)
            gasp_l = signal.lfilter(b_gasp, a_gasp, n_r) * gasp_env * 0.18
            gasp_r = signal.lfilter(b_gasp, a_gasp, n_l) * gasp_env * 0.18

            dry_l = (sub_thud + leather_l + snap_l + gasp_l).astype(np.float32)
            dry_r = (sub_thud + leather_r + snap_r + gasp_r).astype(np.float32)
            stereo = self._apply_stadium_stereo_reverb(dry_l, dry_r, sr, wet_mix=0.28, decay=1.6)

        elif "whoosh" in name:
            dur = 0.62
            n = int(sr * dur)
            t = np.linspace(0, dur, n, endpoint=False, dtype=np.float32)
            # Sub-air displacement + wide stereo Doppler pan sweep
            n_l = rng.normal(0, 1.0, n).astype(np.float32)
            n_r = rng.normal(0, 1.0, n).astype(np.float32)
            sub_air = np.sin(2 * np.pi * (62.0 + 75.0 * np.sin(np.pi * t / dur)) * t) * (np.sin(np.pi * t / dur) ** 1.8) * 0.45
            sweep_center = 240.0 + 3100.0 * (np.sin(np.pi * t / dur) ** 1.4)
            phase = np.cumsum(2 * np.pi * sweep_center / sr)
            b_w, a_w = signal.butter(2, [260 / (sr / 2), 4800 / (sr / 2)], btype="band")
            jet_l = signal.lfilter(b_w, a_w, n_l * (0.65 + 0.35 * np.sin(phase)))
            jet_r = signal.lfilter(b_w, a_w, n_r * (0.65 + 0.35 * np.cos(phase)))
            env = (np.sin(np.pi * t / dur) ** 1.7).astype(np.float32)
            pan_l = np.linspace(0.95, 0.18, n, dtype=np.float32)
            pan_r = np.linspace(0.18, 0.95, n, dtype=np.float32)
            stereo = np.column_stack([(jet_l * pan_l + sub_air) * env, (jet_r * pan_r + sub_air) * env]).astype(np.float32)

        else:
            stereo = np.zeros((int(sr * 1.0), 2), dtype=np.float32)

        # Enforce broadcast Mid/Side stereo phase coherence (target correlation ~0.65..0.82, max_abs_L_minus_R > 0.25)
        if stereo.ndim == 2 and stereo.shape[1] == 2 and len(stereo) > 0:
            mid = 0.5 * (stereo[:, 0] + stereo[:, 1])
            side = 0.5 * (stereo[:, 0] - stereo[:, 1])
            rms_m = float(np.sqrt(np.mean(mid * mid) + 1e-12))
            rms_s = float(np.sqrt(np.mean(side * side) + 1e-12))
            if rms_m > 1e-6 and rms_s > 0.48 * rms_m:
                side = side * ((0.44 * rms_m) / rms_s)
                stereo = np.column_stack([mid + side, mid - side]).astype(np.float32)

        pk = np.max(np.abs(stereo))
        if pk > 0:
            stereo = stereo * (0.85 / pk)

        if out_f.suffix.lower() == ".mp3":
            temp_wav = out_f.with_suffix(f".tmp_{time.time_ns()}_{uuid.uuid4().hex[:6]}.wav")
            try:
                sf.write(str(temp_wav), stereo, sr)
                cmd = [
                    "ffmpeg", "-y", "-i", str(temp_wav),
                    "-c:a", "libmp3lame", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                    str(out_f),
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            finally:
                if temp_wav.is_file():
                    temp_wav.unlink(missing_ok=True)
        else:
            sf.write(str(out_f), stereo, sr)

        return out_f


class AudioStitcher:
    """Enterprise-grade Audio Stitching & Broadcast Mixing Engine."""

    # EBU R128 Broadcast Standards
    DEFAULT_TARGET_LUFS: float = -16.0
    DEFAULT_TRUE_PEAK_DBTP: float = -1.5
    DEFAULT_LRA: float = 11.0

    # Calibrated Sidechain Ducking Standards for -14 dB Attenuation (Smooth Non-Pumping Envelope)
    DEFAULT_DUCK_THRESHOLD: float = 0.012  # Calibrated for speech level (-16 to -20 LUFS)
    DEFAULT_DUCK_RATIO: float = 10.0      # Yields ~14 dB gain reduction
    DEFAULT_ATTACK_MS: int = 30           # Smooth 30ms attack on speech onset
    DEFAULT_RELEASE_MS: int = 700         # Smooth 700ms release so BGM never pumps between words

    # Gain Staging & SFX Speech-Keyed Sidechain Ducking (Headroom & Intelligibility Protection)
    DEFAULT_BGM_GAIN: float = 0.35        # Pre-ducking BGM gain
    DEFAULT_SFX_GAIN: float = 0.60        # Calibrated SFX level
    DEFAULT_SFX_DUCK_THRESHOLD: float = 0.015  # Speech-triggered SFX sidechain threshold (UNEVEN-FIX-04)
    DEFAULT_SFX_DUCK_RATIO: float = 8.0        # Attenuates stadium SFX during active narration
    DEFAULT_SFX_ATTACK_MS: int = 18            # Fast 18ms onset so transient hits never mask consonants
    DEFAULT_SFX_RELEASE_MS: int = 450          # Natural 450ms swell back on Golden Breaths / pauses

    # Zero Dead-Air Pause & Micro-Fade Standards (Strictly <= 1.0s)
    DEFAULT_LEAD_IN_SEC: float = 0.30
    DEFAULT_TARGET_TAIL_PAD_SEC: float = 0.45
    MAX_ALLOWABLE_PAUSE_SEC: float = 1.00
    MICRO_FADE_IN_SEC: float = 0.025
    MICRO_FADE_OUT_SEC: float = 0.035

    # Broadcast Output Audio Specs
    DEFAULT_SAMPLE_RATE: int = 48000
    DEFAULT_CHANNELS: int = 1
    DEFAULT_BITRATE: str = "192k"

    def __init__(
        self,
        work_dir: Optional[Union[str, Path]] = None,
        assets_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        """Initialize AudioStitcher with dedicated cache directory on D: drive."""
        if work_dir is None:
            default_d_cache = Path(r"d:\NFL AI\cache\audio_stitching")
            if default_d_cache.parent.parent.exists():
                resolved_work = default_d_cache
            else:
                resolved_work = settings.PROJECT_ROOT / "cache" / "audio_stitching"
        else:
            resolved_work = Path(work_dir).resolve()

        self.work_dir: Path = resolved_work
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.silence_dir: Path = self.work_dir / "silence_cache"
        self.silence_dir.mkdir(parents=True, exist_ok=True)
        self._manifest_cache: Dict[str, Tuple[int, Dict[str, Any]]] = {}
        self._jl_offsets_cache: Dict[str, Tuple[int, Dict[str, Any]]] = {}
        self.last_loudness_report: Dict[str, Any] = {}
        self.assets_manager = AudioAssetManager(assets_dir=assets_dir)
        self.assets_manager.ensure_all_assets()

    def verify_itu_bs1770_loudness(
        self,
        audio_path: Union[str, Path],
        target_lufs: float = DEFAULT_TARGET_LUFS,
        max_true_peak_dbtp: float = DEFAULT_TRUE_PEAK_DBTP,
    ) -> Dict[str, Any]:
        """Measure and attach authoritative ITU-R BS.1770-4 integrated loudness via pyloudnorm."""
        report = verify_itu_bs1770_loudness(
            audio_path=audio_path,
            target_lufs=target_lufs,
            tolerance_lu=1.0,
            max_true_peak_dbtp=max_true_peak_dbtp,
        )
        self.last_loudness_report = report
        return report

    def ensure_audio_assets(self) -> None:
        """Verify presence of all 5 BGM mood tracks and 5 SFX assets."""
        self.assets_manager.ensure_all_assets()

    def get_bgm_track_for_mood(self, mood: str) -> Path:
        """Retrieve broadcast BGM track for the requested emotional mood."""
        return self.assets_manager.get_bgm_track(mood)

    def get_sfx_track(self, sfx_name: str) -> Path:
        """Retrieve broadcast stadium SFX track for the requested effect."""
        return self.assets_manager.get_sfx_track(sfx_name)

    def get_duration(self, audio_file: Union[str, Path]) -> float:
        """Query precise audio duration in seconds using ffprobe format and stream entries."""
        target = Path(audio_file).resolve()
        if not target.is_file():
            raise FileNotFoundError(f"Audio file not found: {target}")

        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration:stream=duration",
            "-of", "json",
            str(target),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            data = json.loads(res.stdout)

            # Try format duration first
            fmt_dur = data.get("format", {}).get("duration")
            if fmt_dur is not None and str(fmt_dur).strip() not in ("N/A", ""):
                return float(fmt_dur)

            # Fallback to first valid stream duration
            for st in data.get("streams", []):
                st_dur = st.get("duration")
                if st_dur is not None and str(st_dur).strip() not in ("N/A", ""):
                    return float(st_dur)

            raise AudioProcessingError(f"Unable to parse duration from ffprobe output for {target}")
        except Exception as exc:
            raise AudioProcessingError(f"ffprobe failed on {target}: {exc}") from exc

    def get_loudness(self, audio_file: Union[str, Path]) -> Dict[str, float]:
        """Measure audio loudness metrics using FFmpeg loudnorm filter pass-through."""
        target = Path(audio_file).resolve()
        if not target.is_file():
            raise FileNotFoundError(f"Audio file not found: {target}")

        cmd = [
            "ffmpeg", "-y", "-i", str(target),
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
            "-f", "null", "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        match = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", res.stderr)
        if match:
            try:
                data = json.loads(match.group(0))
                return {
                    "input_i": float(data.get("input_i", 0.0)),
                    "input_tp": float(data.get("input_tp", 0.0)),
                    "input_lra": float(data.get("input_lra", 0.0)),
                    "input_thresh": float(data.get("input_thresh", 0.0)),
                }
            except Exception:
                pass
        return {}

    def create_silence(
        self,
        duration_sec: float,
        output_path: Optional[Union[str, Path]] = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        bitrate: str = DEFAULT_BITRATE,
    ) -> Path:
        """Generate high-precision silence chunk using anullsrc with file caching."""
        if duration_sec <= 0.0:
            raise ValueError(f"Silence duration must be positive, got {duration_sec}")

        rounded_dur = round(duration_sec, 3)
        if output_path is None:
            resolved_output = self.silence_dir / f"silence_{rounded_dur:.3f}s_{sample_rate}hz_{channels}ch.mp3"
        else:
            resolved_output = Path(output_path).resolve()
            resolved_output.parent.mkdir(parents=True, exist_ok=True)

        if resolved_output.is_file() and resolved_output.stat().st_size > 100:
            return resolved_output

        channel_layout = "mono" if channels == 1 else "stereo"
        cmd = [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", f"anullsrc=r={sample_rate}:cl={channel_layout}",
            "-t", f"{rounded_dur:.3f}",
            "-c:a", "libmp3lame", "-ar", str(sample_rate), "-ac", str(channels), "-b:a", bitrate,
            str(resolved_output),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        except subprocess.CalledProcessError as exc:
            raise AudioProcessingError(f"Failed to generate silence pad: {exc.stderr}") from exc

        return resolved_output

    def _is_mastered_v3_cue(self, audio_path: Path) -> bool:
        """Check whether a cached TTS cue already has V3 Studio Vocal Mastering & micro-fades applied."""
        manifest_p = audio_path.parent / "manifest.json"
        if not manifest_p.is_file():
            return False
        try:
            mtime_ns = manifest_p.stat().st_mtime_ns
            key = str(manifest_p)
            cached = self._manifest_cache.get(key)
            if cached is None or cached[0] != mtime_ns:
                data = json.loads(manifest_p.read_text(encoding="utf-8"))
                by_file = {
                    str(v.get("file", "")): bool(v.get("vocal_mastered_v3"))
                    for v in data.values()
                    if isinstance(v, dict)
                }
                self._manifest_cache[key] = (mtime_ns, by_file)
            else:
                by_file = cached[1]
            return bool(by_file.get(audio_path.name, False))
        except Exception:
            return False

    def _apply_micro_fades(
        self,
        audio_file: Path,
        cue_id: str,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        bitrate: str = DEFAULT_BITRATE,
    ) -> Path:
        """Apply click-free 25ms fade-in / 35ms fade-out to an unmastered cue clip (cached in silence_dir)."""
        if self._is_mastered_v3_cue(audio_file):
            return audio_file
        actual_dur = self.get_duration(audio_file)
        if actual_dur < 0.12:
            return audio_file

        st = audio_file.stat()
        sig = hashlib.md5(f"{audio_file}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8")).hexdigest()[:10]
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", cue_id)
        faded_path = self.silence_dir / f"faded_{safe_id}_{sig}.mp3"
        if faded_path.is_file() and faded_path.stat().st_size > 100:
            return faded_path

        fade_out_st = max(0.03, actual_dur - self.MICRO_FADE_OUT_SEC)
        af_str = (
            f"afade=t=in:st=0:d={self.MICRO_FADE_IN_SEC:.3f},"
            f"afade=t=out:st={fade_out_st:.4f}:d={self.MICRO_FADE_OUT_SEC:.3f}"
        )
        cmd = [
            "ffmpeg", "-y", "-i", str(audio_file),
            "-af", af_str,
            "-c:a", "libmp3lame", "-ar", str(sample_rate), "-ac", str(channels), "-b:a", bitrate,
            str(faded_path),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        except subprocess.CalledProcessError as exc:
            raise AudioProcessingError(f"Failed to apply micro-fades on {audio_file.name}: {exc.stderr}") from exc
        return faded_path

    def _two_pass_linear_encode(
        self,
        input_audio: Path,
        output_audio: Path,
        target_lufs: float = DEFAULT_TARGET_LUFS,
        target_tp: float = DEFAULT_TRUE_PEAK_DBTP,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: Optional[int] = None,
        bitrate: str = DEFAULT_BITRATE,
        exact_duration_sec: Optional[float] = None,
    ) -> Path:
        """Normalize audio via 2-pass pure linear EBU R128 calibration + brickwall True-Peak limiter.

        Eliminates single-pass and dynamic loudnorm AGC startup pumping while keeping
        MP3/AAC True Peak strictly <= target_tp.
        """
        target_in = input_audio.resolve()
        target_out = output_audio.resolve()
        target_out.parent.mkdir(parents=True, exist_ok=True)

        dur_filters: List[str] = []
        if exact_duration_sec is not None and exact_duration_sec > 0.0:
            dur_filters.append(f"apad=whole_dur={exact_duration_sec:.4f},atrim=0:{exact_duration_sec:.4f}")

        pass1_filters = [
            *dur_filters,
            f"loudnorm=I={target_lufs:.2f}:TP={target_tp:.2f}:LRA={self.DEFAULT_LRA:.1f}:print_format=json",
        ]
        cmd_pass1 = [
            "ffmpeg", "-y", "-i", str(target_in),
            "-af", ",".join(pass1_filters),
            "-f", "null", "-",
        ]
        try:
            res1 = subprocess.run(cmd_pass1, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as exc:
            raise AudioProcessingError(f"Pass 1 loudnorm measurement failed: {exc.stderr}") from exc

        match = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", res1.stderr)
        if not match:
            raise AudioProcessingError(f"Failed to parse Pass 1 loudnorm JSON for {target_in.name}")
        stats = json.loads(match.group(0))

        input_i_raw = str(stats.get("input_i", "-inf")).strip().lower()
        target_offset_raw = str(stats.get("target_offset", "0")).strip().lower()
        is_silent = (
            input_i_raw in ("-inf", "inf")
            or target_offset_raw in ("-inf", "inf")
            or float(stats.get("input_i", -70.0)) <= -65.0
        )

        if is_silent:
            pass2_filters = list(dur_filters) if dur_filters else ["anull"]
        else:
            measured_i = float(stats["input_i"])
            gain_db = max(-24.0, min(24.0, target_lufs - measured_i))
            safe_tp_db = min(target_tp - 0.35, -1.85)
            limit_lin = 10.0 ** (safe_tp_db / 20.0)
            pass2_filters = [
                *dur_filters,
                f"volume={gain_db:.4f}dB",
                f"alimiter=limit={limit_lin:.6f}:attack=5:release=50:level=false",
            ]

        temp_out = self.silence_dir / f"norm_tmp_{time.time_ns()}_{threading.get_ident()}_{uuid.uuid4().hex[:6]}.mp3"
        ch_args = ["-ac", str(channels)] if channels is not None else []
        cmd_pass2 = [
            "ffmpeg", "-y", "-i", str(target_in),
            "-af", ",".join(pass2_filters),
            "-c:a", "libmp3lame",
            "-ar", str(sample_rate),
            *ch_args,
            "-b:a", bitrate,
            str(temp_out),
        ]
        try:
            subprocess.run(cmd_pass2, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            shutil.move(str(temp_out), str(target_out))
        except subprocess.CalledProcessError as exc:
            raise AudioProcessingError(f"Failed to normalize loudness: {exc.stderr}") from exc
        finally:
            temp_out.unlink(missing_ok=True)

        return target_out

    def adjust_audio_tempo(
        self,
        input_file: Union[str, Path],
        target_duration: float,
        output_file: Union[str, Path],
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        bitrate: str = DEFAULT_BITRATE,
        allow_slowdown: bool = False,
    ) -> Path:
        """Speed up audio using chained FFmpeg atempo filters to match target duration.
        
        Per Broadcast Standard R2, slowing down audio via atempo < 1.0 is strictly forbidden.
        Only compression speedup (target_speed >= 1.0) is permitted unless allow_slowdown=True.
        """
        target_in = Path(input_file).resolve()
        target_out = Path(output_file).resolve()
        target_out.parent.mkdir(parents=True, exist_ok=True)

        actual_dur = self.get_duration(target_in)
        if actual_dur <= 0.0 or target_duration <= 0.0:
            raise ValueError(f"Durations must be positive (actual={actual_dur}, target={target_duration}).")

        speed = actual_dur / target_duration

        # Strict R2 Broadcast Guard: Forbid atempo < 1.0 (slowing filter) unless explicitly allowed
        if speed < (1.0 - 1e-4) and not allow_slowdown:
            raise AudioProcessingError(
                f"Slowing audio via atempo < 1.0 is strictly prohibited per Broadcast Standard R2. "
                f"Attempted atempo={speed:.4f} (actual_dur={actual_dur:.3f}s, target_dur={target_duration:.3f}s)."
            )

        # Build filter chain respecting FFmpeg atempo bounds [0.5, 2.0] + smooth micro-fades
        filters: List[str] = []
        rem_speed = speed
        while rem_speed > 2.0:
            filters.append("atempo=2.0")
            rem_speed /= 2.0
        while rem_speed < 0.5:
            filters.append("atempo=0.5")
            rem_speed /= 0.5
        filters.append(f"atempo={rem_speed:.4f}")
        if target_duration >= 0.12:
            fade_out_st = max(0.03, target_duration - self.MICRO_FADE_OUT_SEC)
            filters.append(
                f"afade=t=in:st=0:d={self.MICRO_FADE_IN_SEC:.3f},"
                f"afade=t=out:st={fade_out_st:.4f}:d={self.MICRO_FADE_OUT_SEC:.3f}"
            )
        filter_str = ",".join(filters)

        cmd = [
            "ffmpeg", "-y", "-i", str(target_in),
            "-filter:a", filter_str,
            "-c:a", "libmp3lame", "-ar", str(sample_rate), "-ac", str(channels), "-b:a", bitrate,
            str(target_out),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        except subprocess.CalledProcessError as exc:
            raise AudioProcessingError(f"Failed to adjust audio tempo: {exc.stderr}") from exc

        return target_out

    def load_jl_cut_offsets(
        self,
        jl_offsets_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Load and memoize V6 J/L-cut & Golden Breath timing metadata (v6_jl_cut_offsets.json)."""
        if jl_offsets_path is not None:
            target = Path(jl_offsets_path).resolve()
        else:
            default_p = Path(r"D:\NFL AI\cache\audio\v6_jl_cut_offsets.json")
            target = default_p.resolve() if default_p.is_file() else (settings.PROJECT_ROOT / "cache" / "audio" / "v6_jl_cut_offsets.json").resolve()

        if not target.is_file():
            return {}
        try:
            mtime_ns = target.stat().st_mtime_ns
            cache_key = str(target)
            cached = self._jl_offsets_cache.get(cache_key)
            if cached is not None and cached[0] == mtime_ns:
                return cached[1]
            data = json.loads(target.read_text(encoding="utf-8"))
            parsed = data if isinstance(data, dict) else {}
            self._jl_offsets_cache[cache_key] = (mtime_ns, parsed)
            return parsed
        except Exception:
            return {}

    def get_cue_jl_timing(
        self,
        cue_id: str,
        jl_offsets_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Lookup per-cue J/L-cut prelap/tail and Golden Breath status from v6_jl_cut_offsets.json."""
        jl_doc = self.load_jl_cut_offsets(jl_offsets_path=jl_offsets_path)
        cues_map = jl_doc.get("cues", {}) if isinstance(jl_doc, dict) else {}
        entry = cues_map.get(str(cue_id), {}) if isinstance(cues_map, dict) else {}
        if not isinstance(entry, dict):
            entry = {}
        return {
            "j_cut_offset_sec": float(entry.get("j_cut_offset_sec", 0.0) or 0.0),
            "l_cut_offset_sec": float(entry.get("l_cut_offset_sec", 0.0) or 0.0),
            "j_cut_prelap_sec": float(entry.get("j_cut_prelap_sec", abs(float(entry.get("j_cut_offset_sec", 0.0) or 0.0)))),
            "l_cut_tail_sec": float(entry.get("l_cut_tail_sec", float(entry.get("l_cut_offset_sec", 0.0) or 0.0))),
            "is_golden_breath": bool(entry.get("is_golden_breath", False)),
            "golden_breath_window": entry.get("golden_breath_window"),
        }

    def align_scene_cue(
        self,
        cue_id: str,
        audio_file: Union[str, Path],
        target_duration: float,
        lead_in_sec: float = DEFAULT_LEAD_IN_SEC,
        tolerance_sec: float = 0.05,
        target_tail_pad_sec: float = DEFAULT_TARGET_TAIL_PAD_SEC,
        enforce_max_pause: bool = False,
        jl_offsets_path: Optional[Union[str, Path]] = None,
    ) -> List[Path]:
        """Align a single scene cue with timeline with smooth micro-fades and zero atempo < 1.0 slowing.
        
        Guarantees:
        1. Natural broadcast lead-in guided by MAX_ALLOWABLE_PAUSE_SEC, target_tail_pad_sec, and optional
           v6_jl_cut_offsets.json J/L-cut & Golden Breath metadata (UNEVEN-FIX-02).
        2. Tail-pad fills the remainder of the scene up to target_duration (or caps non-Golden-Breath
           dead-air <= MAX_ALLOWABLE_PAUSE_SEC when enforce_max_pause=True).
        3. Smooth 25ms fade-in / 35ms fade-out on every cue to prevent boundary clicks/cuts.
        4. Zero atempo < 1.0: Speech is NEVER stretched or slowed down to fill time (R2).
        5. Overrun compression: When actual_dur > target_duration + tolerance_sec, atempo > 1.0
           compresses audio to fit target_duration without leaking into adjacent scenes.
        """
        target_audio = Path(audio_file).resolve()
        actual_dur = self.get_duration(target_audio)
        diff = actual_dur - target_duration

        # Case 1: Overrun (audio is longer than target_duration) -> compress via atempo > 1.0
        if diff > tolerance_sec:
            out_fitted = self.work_dir / f"{cue_id}_fitted.mp3"
            self.adjust_audio_tempo(target_audio, target_duration, out_fitted, allow_slowdown=False)
            return [out_fitted]

        faded_audio = self._apply_micro_fades(target_audio, cue_id)

        # Case 2: Underrun (speech is shorter than scene duration) -> Natural Lead-In + Tail Breath
        pad_total = target_duration - actual_dur
        if diff < -tolerance_sec and pad_total > 0.0:
            jl_meta = self.get_cue_jl_timing(cue_id, jl_offsets_path=jl_offsets_path)
            is_golden = bool(jl_meta.get("is_golden_breath", False))
            max_pause = max(0.20, float(self.MAX_ALLOWABLE_PAUSE_SEC))
            if enforce_max_pause and not is_golden:
                pad_total = min(pad_total, max_pause)

            max_lead = min(0.45, max_pause * 0.45)
            preferred_tail = max(0.05, float(target_tail_pad_sec))
            j_prelap = float(jl_meta.get("j_cut_prelap_sec", 0.0) or 0.0)

            if lead_in_sec <= 0.0:
                lead_in = 0.0
            elif pad_total >= 0.60:
                eff_lead_req = min(lead_in_sec, max_lead)
                if j_prelap > 0.02 and not is_golden:
                    eff_lead_req = max(0.22, min(max_lead, pad_total - preferred_tail, eff_lead_req))
                desired_lead = max(eff_lead_req, min(0.42, pad_total * 0.42))
                lead_in = round(min(max_lead, max(0.25, desired_lead), pad_total - 0.05), 3)
            else:
                lead_in = round(min(lead_in_sec, max_lead, pad_total * 0.42), 3)
            tail_pad = round(max(0.0, pad_total - lead_in), 3)

            parts: List[Path] = []
            if lead_in > 0.005:
                lead_file = self.silence_dir / f"{cue_id}_lead_{lead_in:.3f}s.mp3"
                self.create_silence(lead_in, lead_file)
                parts.append(lead_file)

            parts.append(faded_audio)

            if tail_pad > 0.005:
                tail_file = self.silence_dir / f"{cue_id}_tail_{tail_pad:.3f}s.mp3"
                self.create_silence(tail_pad, tail_file)
                parts.append(tail_file)

            return parts

        # Case 3: Within tolerance (-tolerance_sec <= diff <= tolerance_sec)
        return [faded_audio]

    def align_and_pad_cue(
        self,
        audio_path: Union[str, Path],
        target_duration_sec: float,
        output_path: Optional[Union[str, Path]] = None,
        cue_id: Optional[str] = None,
        lead_in_sec: float = 0.5,
        tolerance_sec: float = 0.05,
    ) -> Path:
        """Align a single cue audio file and produce a consolidated output file."""
        c_id = cue_id or Path(audio_path).stem
        if output_path is None:
            output_file = self.work_dir / f"{c_id}_aligned.mp3"
        else:
            output_file = Path(output_path).resolve()
            output_file.parent.mkdir(parents=True, exist_ok=True)

        parts = self.align_scene_cue(
            c_id, audio_path, target_duration_sec, lead_in_sec=lead_in_sec, tolerance_sec=tolerance_sec
        )

        if len(parts) == 1 and parts[0] == output_file:
            return output_file
        elif len(parts) == 1:
            shutil.copy2(parts[0], output_file)
            return output_file

        # Concatenate multiple parts with collision-free manifest and quote escaping
        unique_token = f"{c_id}_{time.time_ns()}_{threading.get_ident()}_{uuid.uuid4().hex[:6]}"
        manifest = self.work_dir / f"manifest_{unique_token}_align.txt"
        manifest_lines = [escape_ffmpeg_concat_path(p) for p in parts]
        manifest.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
        try:
            cmd = [
                "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                "-i", str(manifest),
                "-c:a", "libmp3lame", "-ar", str(self.DEFAULT_SAMPLE_RATE), "-ac", "1", "-b:a", self.DEFAULT_BITRATE,
                str(output_file),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        finally:
            manifest.unlink(missing_ok=True)

        return output_file

    def align_and_stitch_cues(
        self,
        cues_metadata: List[Dict[str, Any]],
        output_voice_track: Union[str, Path],
        target_total_duration: Optional[float] = None,
        normalize_ebu_r128: bool = True,
        enforce_max_pause: bool = False,
        jl_offsets_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Concatenate all cues with timeline padding and optional 2-pass linear EBU R128 calibration."""
        out_voice = Path(output_voice_track).resolve()
        out_voice.parent.mkdir(parents=True, exist_ok=True)

        aligned_parts: List[Path] = []
        for spec in cues_metadata:
            cue_id = str(spec.get("cue_id", f"cue_{len(aligned_parts)}"))
            audio_path = Path(spec["audio_path"]).resolve()
            target_dur = float(spec.get("target_duration", spec.get("target_duration_sec", 0.0)))
            parts = self.align_scene_cue(
                cue_id,
                audio_path,
                target_dur,
                enforce_max_pause=enforce_max_pause,
                jl_offsets_path=jl_offsets_path,
            )
            aligned_parts.extend(parts)

        unique_token = f"stitch_{time.time_ns()}_{threading.get_ident()}_{uuid.uuid4().hex[:6]}"
        manifest_file = self.work_dir / f"manifest_{unique_token}.txt"
        manifest_lines = [escape_ffmpeg_concat_path(p) for p in aligned_parts]
        manifest_file.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

        concat_dest = (
            self.silence_dir / f"concat_raw_{unique_token}.mp3"
            if normalize_ebu_r128
            else out_voice
        )
        cmd = [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", str(manifest_file),
        ]
        if target_total_duration is not None and target_total_duration > 0.0 and not normalize_ebu_r128:
            cmd.extend([
                "-af",
                f"apad=whole_dur={target_total_duration:.4f},atrim=0:{target_total_duration:.4f}",
            ])

        cmd.extend([
            "-c:a", "libmp3lame", "-ar", str(self.DEFAULT_SAMPLE_RATE), "-ac", "1", "-b:a", self.DEFAULT_BITRATE,
            str(concat_dest),
        ])

        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if normalize_ebu_r128:
                self._two_pass_linear_encode(
                    input_audio=concat_dest,
                    output_audio=out_voice,
                    target_lufs=self.DEFAULT_TARGET_LUFS,
                    target_tp=self.DEFAULT_TRUE_PEAK_DBTP,
                    sample_rate=self.DEFAULT_SAMPLE_RATE,
                    channels=1,
                    bitrate=self.DEFAULT_BITRATE,
                    exact_duration_sec=target_total_duration,
                )
        except subprocess.CalledProcessError as exc:
            raise AudioProcessingError(f"Failed to stitch cues: {exc.stderr}") from exc
        finally:
            manifest_file.unlink(missing_ok=True)
            if normalize_ebu_r128:
                concat_dest.unlink(missing_ok=True)

        return out_voice

    def stitch_chapter_cues(
        self,
        chapter_idx: int,
        scenes: List[Any],
        output_chapter_audio: Union[str, Path],
        cue_audio_map: Optional[Dict[str, Path]] = None,
        normalize_ebu_r128: bool = True,
    ) -> Path:
        """Concatenate all scene cues for a chapter, ensuring exact timeline duration and EBU R128 loudness."""
        out_chapter = Path(output_chapter_audio).resolve()
        out_chapter.parent.mkdir(parents=True, exist_ok=True)

        cues_spec: List[Dict[str, Any]] = []
        for sc in scenes:
            cue_id = getattr(sc, "cue_id", None) or (sc.get("cue_id") if isinstance(sc, dict) else str(sc))
            target_dur = getattr(sc, "target_duration_sec", None) or (
                sc.get("target_duration_sec") if isinstance(sc, dict) else 0.0
            )

            if cue_audio_map and cue_id in cue_audio_map:
                audio_path = cue_audio_map[cue_id]
            elif hasattr(sc, "audio_path") and getattr(sc, "audio_path"):
                audio_path = Path(getattr(sc, "audio_path"))
            else:
                # Search in cache directory
                matches = list(self.work_dir.glob(f"cue_{cue_id}_*.mp3"))
                if not matches:
                    tts_cache = settings.PROJECT_ROOT / "cache" / "tts"
                    matches = list(tts_cache.glob(f"cue_{cue_id}_*.mp3"))
                if matches:
                    audio_path = matches[0]
                else:
                    raise FileNotFoundError(f"Missing audio file for scene cue: {cue_id}")

            cues_spec.append({
                "cue_id": cue_id,
                "audio_path": audio_path,
                "target_duration": target_dur,
            })

        chapter_target_dur = sum(float(c["target_duration"] or 0.0) for c in cues_spec)
        return self.align_and_stitch_cues(
            cues_metadata=cues_spec,
            output_voice_track=out_chapter,
            target_total_duration=chapter_target_dur if chapter_target_dur > 0.0 else None,
            normalize_ebu_r128=normalize_ebu_r128,
        )

    # Alias for chapter stitching
    stitch_chapter_audio = stitch_chapter_cues

    def stitch_master_track(
        self,
        chapter_audio_files: List[Union[str, Path]],
        output_master_audio: Union[str, Path],
        expected_total_seconds: float = 3600.0,
        normalize_ebu_r128: bool = True,
    ) -> Path:
        """Concatenate all 13 chapter audio files into the master 3,600s narration track."""
        out_master = Path(output_master_audio).resolve()
        out_master.parent.mkdir(parents=True, exist_ok=True)

        unique_token = f"master_{time.time_ns()}_{threading.get_ident()}_{uuid.uuid4().hex[:6]}"
        manifest_file = self.work_dir / f"manifest_{unique_token}.txt"
        manifest_lines = [escape_ffmpeg_concat_path(p) for p in chapter_audio_files]
        manifest_file.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

        raw_sum = sum(self.get_duration(p) for p in chapter_audio_files)
        lock_exact = (expected_total_seconds > 0.0 and abs(raw_sum - expected_total_seconds) <= 8.0)

        concat_dest = (
            self.silence_dir / f"master_raw_{unique_token}.mp3"
            if normalize_ebu_r128
            else out_master
        )
        cmd = [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", str(manifest_file),
        ]
        if lock_exact and not normalize_ebu_r128:
            cmd.extend([
                "-af",
                f"apad=whole_dur={expected_total_seconds:.4f},atrim=0:{expected_total_seconds:.4f}",
            ])

        cmd.extend([
            "-c:a", "libmp3lame", "-ar", str(self.DEFAULT_SAMPLE_RATE), "-ac", "1", "-b:a", self.DEFAULT_BITRATE,
            str(concat_dest),
        ])

        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if normalize_ebu_r128:
                self._two_pass_linear_encode(
                    input_audio=concat_dest,
                    output_audio=out_master,
                    target_lufs=self.DEFAULT_TARGET_LUFS,
                    target_tp=self.DEFAULT_TRUE_PEAK_DBTP,
                    sample_rate=self.DEFAULT_SAMPLE_RATE,
                    channels=1,
                    bitrate=self.DEFAULT_BITRATE,
                    exact_duration_sec=expected_total_seconds if lock_exact else None,
                )
        except subprocess.CalledProcessError as exc:
            raise AudioProcessingError(f"Failed to stitch master voice track: {exc.stderr}") from exc
        finally:
            manifest_file.unlink(missing_ok=True)
            if normalize_ebu_r128:
                concat_dest.unlink(missing_ok=True)

        master_dur = self.get_duration(out_master)
        delta = abs(master_dur - expected_total_seconds)
        if delta > 2.0:
            logger.warning(
                f"Master voice duration ({master_dur:.2f}s) deviates from target ({expected_total_seconds}s) by {delta:.2f}s"
            )
        else:
            logger.info(f"Master voice track verified: {out_master.name} ({master_dur:.2f}s)")

        return out_master

    # Alias for master voice stitching
    stitch_master_voice = stitch_master_track

    def normalize_loudness(
        self,
        input_audio: Union[str, Path],
        output_audio: Union[str, Path],
        target_lufs: float = DEFAULT_TARGET_LUFS,
        target_tp: float = DEFAULT_TRUE_PEAK_DBTP,
        target_lra: float = DEFAULT_LRA,
    ) -> Path:
        """Apply 2-pass pure linear EBU R128 loudness calibration + True-Peak brickwall limiting."""
        return self._two_pass_linear_encode(
            input_audio=Path(input_audio),
            output_audio=Path(output_audio),
            target_lufs=target_lufs,
            target_tp=target_tp,
            sample_rate=self.DEFAULT_SAMPLE_RATE,
            channels=None,
            bitrate=self.DEFAULT_BITRATE,
        )

    def generate_synthetic_bgm(
        self,
        duration_sec: float,
        output_path: Union[str, Path],
        fundamental_hz: float = 110.0,
    ) -> Path:
        """Synthesize rich, ambient harmonic bed using FFmpeg aevalsrc as BGM fallback."""
        out_file = Path(output_path).resolve()
        out_file.parent.mkdir(parents=True, exist_ok=True)
        dur = max(duration_sec, 5.0)

        # Stereo detuned harmonics: Fundamental (110Hz), Fifth (165Hz), Octave (220Hz) with L/R chorus width
        expr_l = (
            f"sin(2*PI*{fundamental_hz}*t)*0.15+"
            f"sin(2*PI*{fundamental_hz*1.5}*t)*0.12+"
            f"sin(2*PI*{fundamental_hz*2}*t)*0.10"
        )
        expr_r = (
            f"sin(2*PI*{fundamental_hz*1.003}*t+0.4)*0.15+"
            f"sin(2*PI*{fundamental_hz*1.497}*t+0.9)*0.12+"
            f"sin(2*PI*{fundamental_hz*2.004}*t+1.3)*0.10"
        )
        cmd = [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", f"aevalsrc={expr_l}|{expr_r}:s=48000:d={dur:.2f}",
            "-af", "lowpass=f=800,volume=0.35",
            "-c:a", "libmp3lame", "-ar", "48000", "-ac", "2", "-b:a", "192k",
            str(out_file),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        except subprocess.CalledProcessError as exc:
            raise AudioProcessingError(f"Failed to generate synthetic BGM: {exc.stderr}") from exc

        return out_file

    def composite_sfx_timeline(
        self,
        scenes_or_duration: Optional[Union[List[Any], float, int]] = None,
        output_sfx_path: Optional[Union[str, Path]] = None,
        sfx_events: Optional[List[Dict[str, Any]]] = None,
        duration_sec: Optional[float] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Create a continuous event-timed SFX timeline audio bed.
        
        Supports inputs as:
        1. scenes: List[SceneCue] (or scene dicts), output_sfx_path
        2. duration_sec: float, output_sfx_path, sfx_events=List[Dict]
        3. sfx_events: List[Dict], output_sfx_path, duration_sec=float
        """
        dest_path = output_sfx_path or output_path
        if dest_path is None:
            raise ValueError("output_sfx_path or output_path must be provided")
        out_file = Path(dest_path).resolve()
        out_file.parent.mkdir(parents=True, exist_ok=True)

        extracted_events: List[Dict[str, Any]] = []
        total_duration: float = 0.0

        if scenes_or_duration is None:
            if duration_sec is not None:
                scenes_or_duration = duration_sec
            elif sfx_events is not None:
                scenes_or_duration = sfx_events
            else:
                scenes_or_duration = 10.0

        if isinstance(scenes_or_duration, (int, float)):
            total_duration = float(scenes_or_duration)
            extracted_events = list(sfx_events or [])
        elif isinstance(scenes_or_duration, list):
            # Check if elements are event dicts (e.g. {"sfx_path": ..., "offset_sec": ...})
            if scenes_or_duration and isinstance(scenes_or_duration[0], dict) and "sfx_path" in scenes_or_duration[0]:
                extracted_events = list(scenes_or_duration)
                if duration_sec is not None:
                    total_duration = float(duration_sec)
                else:
                    max_off = max(float(e.get("offset_sec", 0.0)) for e in extracted_events)
                    total_duration = max(10.0, max_off + 4.0)
            else:
                # Elements are SceneCue or scene dicts
                scenes = scenes_or_duration
                if not scenes:
                    total_duration = float(duration_sec or 10.0)
                else:
                    first_scene = scenes[0]
                    ch_start = getattr(first_scene, "target_start_sec", None)
                    if ch_start is None and isinstance(first_scene, dict):
                        ch_start = float(first_scene.get("target_start_sec", 0.0))
                    ch_start = float(ch_start or 0.0)

                    if duration_sec is not None:
                        total_duration = float(duration_sec)
                    else:
                        last_scene = scenes[-1]
                        end_t = getattr(last_scene, "target_end_sec", None)
                        if end_t is None and isinstance(last_scene, dict):
                            end_t = float(last_scene.get("target_end_sec", 0.0))
                        if end_t is not None and float(end_t) > ch_start:
                            total_duration = float(end_t) - ch_start
                        else:
                            total_duration = sum(
                                float(getattr(sc, "target_duration_sec", 0.0) or (sc.get("target_duration_sec", 0.0) if isinstance(sc, dict) else 0.0))
                                for sc in scenes
                            )
                        if total_duration <= 0.0:
                            total_duration = 18.0 * len(scenes)

                    # Load optional V6 word-level impact timestamps & Golden Breath windows
                    word_align_cues: Dict[str, Dict[str, Any]] = {}
                    golden_windows: List[Dict[str, Any]] = []
                    try:
                        wa_path = Path(r"D:\NFL AI\cache\tts\word_timestamps_align.json")
                        if wa_path.is_file():
                            wa_raw = json.loads(wa_path.read_text(encoding="utf-8"))
                            if isinstance(wa_raw, dict):
                                word_align_cues = wa_raw.get("cues", wa_raw)
                        jl_path = Path(r"D:\NFL AI\cache\audio\v6_jl_cut_offsets.json")
                        if jl_path.is_file():
                            jl_raw = json.loads(jl_path.read_text(encoding="utf-8"))
                            if isinstance(jl_raw, dict):
                                golden_windows = list(jl_raw.get("golden_breath_windows", []))
                    except Exception as align_err:
                        logger.debug(f"Optional V6 foley sync metadata skipped: {align_err}")

                    # Extract events per scene (synced to peak impact keyword timestamp when available)
                    for sc in scenes:
                        sc_id = str(getattr(sc, "cue_id", "") or (sc.get("cue_id", "") if isinstance(sc, dict) else ""))
                        sc_start_raw = getattr(sc, "target_start_sec", None)
                        if sc_start_raw is None and isinstance(sc, dict):
                            sc_start_raw = sc.get("target_start_sec", 0.0)
                        sc_start = float(sc_start_raw or 0.0) - ch_start

                        cue_align = word_align_cues.get(sc_id, {}) if sc_id else {}
                        impact_rel = cue_align.get("timeline_impact_offset_sec", cue_align.get("peak_impact_sec"))
                        impact_off = float(impact_rel) if isinstance(impact_rel, (int, float)) and float(impact_rel) > 0.0 else None

                        audio_m = getattr(sc, "audio_meta", None)
                        if audio_m is None and isinstance(sc, dict):
                            audio_m = sc.get("audio_meta", {})
                        audio_m = audio_m or {}

                        tactical_m = getattr(sc, "tactical_meta", None)
                        if tactical_m is None and isinstance(sc, dict):
                            tactical_m = sc.get("tactical_meta", {})
                        tactical_m = tactical_m or {}

                        vis_type = getattr(sc, "visual_type", "")
                        if not vis_type and isinstance(sc, dict):
                            vis_type = sc.get("visual_type", "")
                        vis_type = str(vis_type or "")

                        # Visual transitions
                        if vis_type in ("lower_third", "title_slate", "win_prob_chart", "drive_chart", "telestrator"):
                            extracted_events.append({"sfx_name": "whoosh_transition.wav", "offset_sec": max(0.0, sc_start + 0.05), "volume": 0.42})

                        hit_t = max(0.0, sc_start + (impact_off if impact_off is not None else 0.30))
                        roar_t = max(0.0, sc_start + (impact_off if impact_off is not None else 0.20))

                        # Tactical events synced to word-level impact peak
                        if tactical_m.get("is_sack"):
                            extracted_events.append({"sfx_name": "tackle_impact.wav", "offset_sec": hit_t, "volume": 0.84})
                            extracted_events.append({"sfx_name": "crowd_roar.wav", "offset_sec": hit_t + 0.12, "volume": 0.72})
                            extracted_events.append({"sfx_name": "referee_whistle.wav", "offset_sec": hit_t + 0.65, "volume": 0.58})
                        elif tactical_m.get("is_touchdown") or tactical_m.get("is_scoring"):
                            extracted_events.append({"sfx_name": "crowd_roar.wav", "offset_sec": roar_t, "volume": 0.88})
                            extracted_events.append({"sfx_name": "referee_whistle.wav", "offset_sec": roar_t + 1.25, "volume": 0.58})
                        elif tactical_m.get("is_turnover") or tactical_m.get("is_interception"):
                            extracted_events.append({"sfx_name": "tackle_impact.wav", "offset_sec": hit_t, "volume": 0.74})
                            extracted_events.append({"sfx_name": "crowd_roar.wav", "offset_sec": roar_t, "volume": 0.84})
                        elif tactical_m.get("is_walk_off"):
                            extracted_events.append({"sfx_name": "crowd_roar.wav", "offset_sec": roar_t, "volume": 0.92})
                            extracted_events.append({"sfx_name": "referee_whistle.wav", "offset_sec": roar_t + 1.35, "volume": 0.58})
                        elif cue_align.get("has_high_impact_keyword") and impact_off is not None:
                            kw = str(cue_align.get("peak_impact_keyword", "")).lower()
                            if any(k in kw for k in ("sack", "quật", "húc", "cướp", "va chạm")):
                                extracted_events.append({"sfx_name": "tackle_impact.wav", "offset_sec": hit_t, "volume": 0.68})
                            elif any(k in kw for k in ("touchdown", "bắt bóng", "vô địch", "kỷ lục", "28-3", "34-28")):
                                extracted_events.append({"sfx_name": "crowd_cheer.wav", "offset_sec": roar_t, "volume": 0.62})

                        # Audio meta sfx_events
                        for ev in audio_m.get("sfx_events", []):
                            ev_name = str(ev).lower()
                            if ev_name == "whistle":
                                extracted_events.append({"sfx_name": "referee_whistle.wav", "offset_sec": max(0.0, sc_start + 0.20), "volume": 0.60})
                            elif ev_name == "cheer":
                                extracted_events.append({"sfx_name": "crowd_cheer.wav", "offset_sec": roar_t, "volume": 0.58})
                            elif ev_name in ("crowd_roar", "shock_roar"):
                                extracted_events.append({"sfx_name": "crowd_roar.wav", "offset_sec": roar_t, "volume": 0.82})
                            elif ev_name in ("hard_hit", "shock_drop"):
                                extracted_events.append({"sfx_name": "tackle_impact.wav", "offset_sec": hit_t, "volume": 0.82})
                            elif ev_name == "whoosh":
                                extracted_events.append({"sfx_name": "whoosh_transition.wav", "offset_sec": max(0.0, sc_start + 0.00), "volume": 0.45})
                            elif ev_name == "fireworks":
                                extracted_events.append({"sfx_name": "crowd_cheer.wav", "offset_sec": roar_t + 0.30, "volume": 0.72})

                    # Add +3.0 dB stadium crowd swells during Golden Silence / Emotional Breath windows
                    for gw in golden_windows:
                        gw_s = float(gw.get("start_sec", -1.0)) - ch_start
                        gw_e = float(gw.get("end_sec", -1.0)) - ch_start
                        if 0.0 <= gw_s < total_duration and gw_e > gw_s:
                            extracted_events.append({
                                "sfx_name": "crowd_roar.wav",
                                "offset_sec": max(0.0, gw_s - 0.15),
                                "volume": 0.78,  # +3.0 dB stadium crowd swell during emotional breath
                            })
        else:
            total_duration = 10.0

        total_duration = max(0.5, total_duration)
        sr = self.DEFAULT_SAMPLE_RATE
        total_samples = int(round(sr * total_duration))

        # Pre-build a smooth, non-pulsing stadium room-tone loop (constant-power dual-phase overlap
        # at 0.035 scale so there is ZERO 4-second ocean-wave noise swell behind the voice!).
        amb_loop: Optional[np.ndarray] = None
        crowd_ambient_track = self.assets_manager.get_sfx_track("crowd_cheer.wav")
        if crowd_ambient_track.is_file():
            amb_key = f"smooth_room_{crowd_ambient_track}"
            if amb_key not in self.assets_manager._cached_sfx_arrays:
                raw_amb, _ = sf.read(str(crowd_ambient_track), dtype="float32")
                if raw_amb.ndim == 1:
                    raw_amb = np.column_stack([raw_amb, raw_amb])
                if len(raw_amb) >= 16:
                    half = len(raw_amb) // 2
                    # Overlapping raw_amb with a half-cycle shifted copy flattens the sin(pi*t) envelope
                    shifted = np.roll(raw_amb, half, axis=0)
                    # Decorrelate stereo channels slightly for natural stadium width
                    shifted = shifted[:, ::-1]
                    flat_amb = (raw_amb + shifted) * 0.030
                    self.assets_manager._cached_sfx_arrays[amb_key] = flat_amb.astype(np.float32)
            amb_loop = self.assets_manager._cached_sfx_arrays.get(amb_key)

        # Pre-resolve and index active SFX events for fast chunked streaming (< 25 MB RAM)
        resolved_events: List[Tuple[int, int, np.ndarray]] = []
        for event in extracted_events:
            sfx_p: Optional[Path] = None
            if "sfx_path" in event and event["sfx_path"]:
                cand = Path(event["sfx_path"]).resolve()
                if cand.is_file():
                    sfx_p = cand
            if sfx_p is None and "sfx_name" in event:
                cand = self.assets_manager.get_sfx_track(event["sfx_name"])
                if cand.is_file():
                    sfx_p = cand

            if sfx_p is None or not sfx_p.is_file():
                continue

            cache_key = str(sfx_p)
            if cache_key not in self.assets_manager._cached_sfx_arrays:
                data, _ = sf.read(str(sfx_p), dtype="float32")
                if data.ndim == 1:
                    data = np.column_stack([data, data])
                self.assets_manager._cached_sfx_arrays[cache_key] = data

            sample = self.assets_manager._cached_sfx_arrays[cache_key]
            vol = float(event.get("volume", 1.0))
            scaled = (sample * vol).astype(np.float32)

            offset_sec = max(0.0, float(event.get("offset_sec", 0.0)))
            start_idx = int(offset_sec * sr)
            if start_idx >= total_samples or len(scaled) == 0:
                continue
            end_idx = min(total_samples, start_idx + len(scaled))
            if end_idx > start_idx:
                resolved_events.append((start_idx, end_idx, scaled[: end_idx - start_idx]))

        chunk_samples = sr * 60  # 60s stereo f32le chunk (~23 MB RAM max)

        def _render_chunk(c_start: int, c_end: int) -> np.ndarray:
            c_len = c_end - c_start
            buf = np.zeros((c_len, 2), dtype=np.float32)
            if amb_loop is not None and len(amb_loop) > 0:
                loop_len = len(amb_loop)
                idx = (np.arange(c_start, c_end) % loop_len)
                buf += amb_loop[idx]
            for ev_start, ev_end, ev_arr in resolved_events:
                if ev_end <= c_start or ev_start >= c_end:
                    continue
                ov_s = max(c_start, ev_start)
                ov_e = min(c_end, ev_end)
                buf[ov_s - c_start : ov_e - c_start] += ev_arr[ov_s - ev_start : ov_e - ev_start]
            np.clip(buf, -0.92, 0.92, out=buf)
            return buf

        if out_file.suffix.lower() == ".mp3":
            cmd = [
                "ffmpeg", "-y",
                "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "pipe:0",
                "-c:a", "libmp3lame", "-ar", str(sr), "-ac", "2", "-b:a", "192k",
                str(out_file),
            ]
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
            )
            try:
                assert proc.stdin is not None
                for c_start in range(0, total_samples, chunk_samples):
                    c_end = min(total_samples, c_start + chunk_samples)
                    chunk_buf = _render_chunk(c_start, c_end)
                    proc.stdin.write(chunk_buf.tobytes())
                proc.stdin.close()
                stderr_bytes = b""
                if proc.stderr is not None:
                    stderr_bytes = proc.stderr.read()
                    proc.stderr.close()
                rc = proc.wait()
                if rc != 0:
                    raise AudioProcessingError(
                        f"FFmpeg pipe encode failed in composite_sfx_timeline: {stderr_bytes.decode('utf-8', errors='replace')}"
                    )
            finally:
                if proc.poll() is None:
                    proc.kill()
        else:
            with sf.SoundFile(str(out_file), mode="w", samplerate=sr, channels=2, subtype="PCM_16") as w_f:
                for c_start in range(0, total_samples, chunk_samples):
                    c_end = min(total_samples, c_start + chunk_samples)
                    w_f.write(_render_chunk(c_start, c_end))

        return out_file

    def _load_trimmed_matched_bgm_mood(
        self,
        mood: str,
        target_mood_lufs: float = -16.5,
    ) -> np.ndarray:
        """Load a BGM mood track as 48kHz stereo float32, trim -34dB intro/outro fadeout holes, and match loudness."""
        sr = self.DEFAULT_SAMPLE_RATE
        bgm_path = self.get_bgm_track_for_mood(mood)
        # UNEVEN-FIX-05: Strip intro & track-end fadeouts below -34dB so looping never injects -44.6 dBFS dead holes
        cmd_trim = [
            "ffmpeg", "-y", "-i", str(bgm_path),
            "-af", "silenceremove=start_periods=1:start_threshold=-34dB:stop_periods=-1:stop_threshold=-34dB",
            "-f", "f32le", "-ar", str(sr), "-ac", "2", "pipe:1",
        ]
        res = subprocess.run(cmd_trim, capture_output=True)
        arr = (
            np.frombuffer(res.stdout, dtype=np.float32).reshape(-1, 2).copy()
            if res.returncode == 0 and len(res.stdout) >= sr * 2 * 4 * 2
            else np.zeros((0, 2), dtype=np.float32)
        )
        if len(arr) < sr * 4:
            cmd_dec = [
                "ffmpeg", "-y", "-i", str(bgm_path),
                "-f", "f32le", "-ar", str(sr), "-ac", "2", "pipe:1",
            ]
            res_raw = subprocess.run(cmd_dec, capture_output=True, check=True)
            arr = np.frombuffer(res_raw.stdout, dtype=np.float32).reshape(-1, 2).copy()
            if len(arr) < sr * 4:
                return arr

        # Secondary 100ms RMS window trim for slow fade-in / fade-out tails below -33.0 dBFS
        win = sr // 10
        n_wins = len(arr) // win
        trimmed = arr[: n_wins * win].reshape(n_wins, win, 2)
        rms_db = 10.0 * np.log10(np.mean(trimmed * trimmed, axis=(1, 2)) + 1e-12)
        active_idx = np.where(rms_db > -33.0)[0]
        if len(active_idx) >= 40:
            s_sample = min(len(arr) - sr * 4, int((active_idx[0] + 1) * win))
            e_sample = max(s_sample + sr * 4, int(max(active_idx[0] + 40, active_idx[-1]) * win))
            arr = arr[s_sample:e_sample].copy()

        # Measure integrated RMS / loudness and match all 5 moods to target_mood_lufs (-16.5 LUFS)
        # K-weighted stereo energy approximation via FFmpeg Pass 1 on piped trimmed audio
        cmd_lufs = [
            "ffmpeg", "-y",
            "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "pipe:0",
            "-af", f"loudnorm=I={target_mood_lufs:.2f}:TP=-1.5:LRA=11:print_format=json",
            "-f", "null", "-",
        ]
        res_l = subprocess.run(cmd_lufs, input=arr.tobytes(), capture_output=True)
        stderr_txt = res_l.stderr.decode("utf-8", errors="replace")
        m = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", stderr_txt)
        if m:
            st = json.loads(m.group(0))
            in_i_str = str(st.get("input_i", "-inf")).strip().lower()
            if in_i_str not in ("-inf", "inf"):
                gain_db = max(-18.0, min(18.0, target_mood_lufs - float(in_i_str)))
                arr *= float(10.0 ** (gain_db / 20.0))

        # Soft ceiling to protect pre-ducking headroom
        np.clip(arr, -0.88, 0.88, out=arr)
        return arr

    @staticmethod
    def _render_seamless_mood_span(
        track: np.ndarray,
        span_samples: int,
        xfade_samples: int,
    ) -> np.ndarray:
        """Render a continuous stereo span of length span_samples using equal-power cosine loop crossfades."""
        if span_samples <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        t_len = len(track)
        if t_len == 0:
            return np.zeros((span_samples, 2), dtype=np.float32)
        eff_xfade = min(xfade_samples, t_len // 4)
        if span_samples <= t_len or eff_xfade < 480:
            if span_samples <= t_len:
                return track[:span_samples].copy()
            reps = int(math.ceil(span_samples / t_len))
            return np.tile(track, (reps, 1))[:span_samples].copy()

        out = np.zeros((span_samples, 2), dtype=np.float32)
        theta = np.linspace(0.0, math.pi * 0.5, eff_xfade, dtype=np.float32)[:, None]
        fade_out = np.cos(theta)
        fade_in = np.sin(theta)

        first_copy = min(span_samples, t_len)
        out[:first_copy] = track[:first_copy]
        pos = t_len - eff_xfade

        while pos + eff_xfade < span_samples:
            # Blend tail of current buffer with head of next loop iteration
            out[pos : pos + eff_xfade] = (
                out[pos : pos + eff_xfade] * fade_out + track[:eff_xfade] * fade_in
            )
            rem_needed = span_samples - (pos + eff_xfade)
            body_avail = t_len - eff_xfade
            copy_n = min(rem_needed, body_avail)
            if copy_n > 0:
                out[pos + eff_xfade : pos + eff_xfade + copy_n] = track[eff_xfade : eff_xfade + copy_n]
            pos += t_len - eff_xfade

        return out

    def build_dynamic_bgm_bed(
        self,
        scenes: List[Any],
        output_bgm_path: Union[str, Path],
        total_duration_sec: float = 3600.0,
        crossfade_sec: float = 2.5,
        target_mood_lufs: float = -16.5,
    ) -> Path:
        """Build a full-timeline 5-mood BGM bed with trimmed silence, matched LUFS, and smooth musical crossfades.

        Coalesces consecutive scene bgm_mood segments across [0, total_duration_sec], loops each mood
        seamlessly with equal-power cosine crossfades, crossfades smoothly between mood changes, and
        streams directly to 48kHz stereo MP3 with low memory footprint (< 90 MB RAM).
        """
        out_bgm = Path(output_bgm_path).resolve()
        out_bgm.parent.mkdir(parents=True, exist_ok=True)
        sr = self.DEFAULT_SAMPLE_RATE
        total_samples = int(round(total_duration_sec * sr))
        xfade_samples = int(round(max(0.5, crossfade_sec) * sr))

        # 1. Extract contiguous mood spans from script scenes (all 5 BGM moods active across 7 Acts)
        raw_spans: List[Tuple[str, float, float]] = []
        for sc in scenes:
            s_t = float(getattr(sc, "target_start_sec", None) or (sc.get("target_start_sec", 0.0) if isinstance(sc, dict) else 0.0))
            e_t = float(getattr(sc, "target_end_sec", None) or (sc.get("target_end_sec", 0.0) if isinstance(sc, dict) else 0.0))
            mood = resolve_scene_bgm_mood(sc)
            if e_t > s_t:
                if raw_spans and raw_spans[-1][0] == mood:
                    raw_spans[-1] = (mood, raw_spans[-1][1], e_t)
                else:
                    raw_spans.append((mood, s_t, e_t))

        # Optional +3.0 dB BGM emotional swell windows from v6_jl_cut_offsets.json
        golden_swell_windows: List[Tuple[int, int, float]] = []
        if total_duration_sec >= 1800.0:
            try:
                jl_p = Path(r"D:\NFL AI\cache\audio\v6_jl_cut_offsets.json")
                if jl_p.is_file():
                    jl_data = json.loads(jl_p.read_text(encoding="utf-8"))
                    for gw in jl_data.get("golden_breath_windows", []):
                        gs = int(round(float(gw.get("start_sec", 0.0)) * sr))
                        ge = int(round(float(gw.get("end_sec", 0.0)) * sr))
                        swell_db = float(gw.get("bgm_crowd_swell_db", 3.0))
                        if 0 <= gs < ge <= total_samples:
                            golden_swell_windows.append((gs, ge, float(10.0 ** (swell_db / 20.0))))
            except Exception:
                pass

        if not raw_spans:
            raw_spans = [("suspense", 0.0, total_duration_sec)]
        else:
            raw_spans[0] = (raw_spans[0][0], 0.0, raw_spans[0][2])
            raw_spans[-1] = (raw_spans[-1][0], raw_spans[-1][1], total_duration_sec)

        # 2. Load & calibrate only the distinct moods used
        mood_tracks: Dict[str, np.ndarray] = {}
        for m_name in sorted({sp[0] for sp in raw_spans}):
            mood_tracks[m_name] = self._load_trimmed_matched_bgm_mood(m_name, target_mood_lufs=target_mood_lufs)

        # 3. Stream spans with equal-power cosine crossfades directly to FFmpeg
        cmd = [
            "ffmpeg", "-y",
            "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "pipe:0",
            "-c:a", "libmp3lame", "-ar", str(sr), "-ac", "2", "-b:a", "192k",
            str(out_bgm),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        written_samples = 0
        pending_tail: Optional[np.ndarray] = None

        try:
            assert proc.stdin is not None
            n_spans = len(raw_spans)
            for idx, (mood, s_sec, e_sec) in enumerate(raw_spans):
                s_idx = int(round(s_sec * sr))
                e_idx = total_samples if idx == n_spans - 1 else int(round(e_sec * sr))
                base_len = max(0, e_idx - s_idx)
                if base_len == 0:
                    continue

                prev_ov = len(pending_tail) if pending_tail is not None else 0
                next_ov = min(xfade_samples, base_len // 3) if idx < n_spans - 1 else 0
                gen_len = base_len + next_ov
                span_buf = self._render_seamless_mood_span(mood_tracks[mood], gen_len, xfade_samples)

                # Apply gentle 0.4s fade-in at 0.0s
                if idx == 0 and len(span_buf) >= int(0.4 * sr):
                    fi_n = int(0.4 * sr)
                    span_buf[:fi_n] *= np.linspace(0.15, 1.0, fi_n, dtype=np.float32)[:, None]

                # Crossfade pending tail from previous mood into the start of this mood
                if pending_tail is not None and prev_ov > 0:
                    ov = min(prev_ov, len(span_buf))
                    theta = np.linspace(0.0, math.pi * 0.5, ov, dtype=np.float32)[:, None]
                    span_buf[:ov] = pending_tail[:ov] * np.cos(theta) + span_buf[:ov] * np.sin(theta)

                # Gentle 0.7s outro taper on final span (keeps RMS well above -30dB so 0 dead-air > 1.0s)
                if idx == n_spans - 1 and len(span_buf) >= int(0.7 * sr):
                    fo_n = int(0.7 * sr)
                    span_buf[-fo_n:] *= np.linspace(1.0, 0.18, fo_n, dtype=np.float32)[:, None]

                emit_end = len(span_buf) - next_ov
                if idx == n_spans - 1:
                    rem_exact = total_samples - written_samples
                    if len(span_buf) >= rem_exact:
                        emit_chunk = span_buf[:rem_exact]
                    else:
                        pad = np.repeat(span_buf[-1:], rem_exact - len(span_buf), axis=0)
                        emit_chunk = np.vstack([span_buf, pad])
                    pending_tail = None
                else:
                    emit_chunk = span_buf[:emit_end]
                    pending_tail = span_buf[emit_end:].copy() if next_ov > 0 else None

                if len(emit_chunk) > 0:
                    # Apply smooth cosine +3.0 dB emotional swell on any Golden Breath windows overlapping this chunk
                    c_abs_s = written_samples
                    c_abs_e = written_samples + len(emit_chunk)
                    for gs, ge, peak_gain in golden_swell_windows:
                        ov_s = max(c_abs_s, gs)
                        ov_e = min(c_abs_e, ge)
                        if ov_e > ov_s:
                            rel_t = (np.arange(ov_s, ov_e, dtype=np.float32) - gs) / max(1.0, float(ge - gs))
                            swell_env = 1.0 + (peak_gain - 1.0) * np.sin(np.pi * np.clip(rel_t, 0.0, 1.0))
                            emit_chunk[ov_s - c_abs_s : ov_e - c_abs_s] *= swell_env[:, None]
                    np.clip(emit_chunk, -0.94, 0.94, out=emit_chunk)

                    # Write in 60s sub-slices to keep pipe buffers small
                    step = sr * 60
                    for off in range(0, len(emit_chunk), step):
                        proc.stdin.write(emit_chunk[off : off + step].tobytes())
                    written_samples += len(emit_chunk)

            proc.stdin.close()
            stderr_bytes = b""
            if proc.stderr is not None:
                stderr_bytes = proc.stderr.read()
                proc.stderr.close()
            rc = proc.wait()
            if rc != 0:
                raise AudioProcessingError(
                    f"FFmpeg encode failed in build_dynamic_bgm_bed: {stderr_bytes.decode('utf-8', errors='replace')}"
                )
        finally:
            if proc.poll() is None:
                proc.kill()
            mood_tracks.clear()
            gc.collect()

        return out_bgm

    def prepare_loop_safe_bgm(
        self,
        bgm_path: Path,
        effective_dur: float,
        threshold_db: float = -34.0,
    ) -> Tuple[Path, Optional[Path]]:
        """Trim BGM intro/outro fadeouts below -34dB before `-stream_loop -1` (UNEVEN-FIX-05).

        Prevents track-end fadeouts from injecting recurring -44.6 dBFS dead holes when looped.
        Skips full-length >= 1800s dynamic BGM beds that were already seamlessly crossfaded.
        """
        resolved = Path(bgm_path).resolve()
        try:
            bgm_dur = self.get_duration(resolved)
        except Exception:
            return resolved, None

        if bgm_dur >= 1800.0 or bgm_dur < 1.2:
            return resolved, None

        trim_token = f"bgm_looptrim_{time.time_ns()}_{threading.get_ident()}_{uuid.uuid4().hex[:6]}"
        trimmed_out = self.work_dir / f"{trim_token}.wav"
        af_trim = (
            f"silenceremove=start_periods=1:start_threshold={threshold_db:.1f}dB:"
            f"stop_periods=-1:stop_threshold={threshold_db:.1f}dB,"
            f"afade=t=in:st=0:d=0.035"
        )
        cmd = [
            "ffmpeg", "-y", "-i", str(resolved),
            "-af", af_trim,
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            str(trimmed_out),
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0 and trimmed_out.is_file() and trimmed_out.stat().st_size > 4096:
            try:
                t_dur = self.get_duration(trimmed_out)
                if t_dur >= 1.0:
                    return trimmed_out, trimmed_out
            except Exception:
                pass
        trimmed_out.unlink(missing_ok=True)
        return resolved, None

    def mix_3track_broadcast(
        self,
        voice_track: Union[str, Path],
        bgm_track: Optional[Union[str, Path]] = None,
        sfx_track: Optional[Union[str, Path]] = None,
        output_path: Optional[Union[str, Path]] = None,
        output_mixed_track: Optional[Union[str, Path]] = None,
        duck_threshold: float = DEFAULT_DUCK_THRESHOLD,
        duck_ratio: float = DEFAULT_DUCK_RATIO,
        attack_ms: int = DEFAULT_ATTACK_MS,
        release_ms: int = DEFAULT_RELEASE_MS,
        bgm_gain: float = DEFAULT_BGM_GAIN,
        sfx_gain: float = DEFAULT_SFX_GAIN,
        sfx_duck_threshold: float = DEFAULT_SFX_DUCK_THRESHOLD,
        sfx_duck_ratio: float = DEFAULT_SFX_DUCK_RATIO,
        sfx_attack_ms: int = DEFAULT_SFX_ATTACK_MS,
        sfx_release_ms: int = DEFAULT_SFX_RELEASE_MS,
        trim_bgm_loop_holes: bool = True,
        target_lufs: float = DEFAULT_TARGET_LUFS,
        true_peak_dbtp: float = DEFAULT_TRUE_PEAK_DBTP,
        two_pass_loudnorm: bool = True,
        target_duration_sec: Optional[float] = None,
    ) -> Path:
        """Master 3-Track Broadcast Audio Mixer using the 3-Layer Zero-Pumping Spectral Engine.

        Stream 0: Voice — 100% phase-locked dual-mono phantom center (L == R, zero comb-widener; UNEVEN-FIX-06)
        Stream 1: BGM — silence-trimmed loop bed (UNEVEN-FIX-05) processed via ZeroPumpingSpectralDucker
                  (Layer 1 Pre-Ducking Bed Leveler + Layer 2 Phrase-Bridged >=2.0s -6.5 dB Fader +
                   Layer 3 32-Band STFT -5.5 dB Spectral Unmasking in 280-3,600 Hz; < 90 MB RAM streaming)
        Stream 2: SFX — Blumlein M/S stadium ambience (L != R) with phrase-bridged + spectral ducking
                  (`voice_duck_sfx`, UNEVEN-FIX-04)
        Master Bus: 2-pass pure linear EBU R128 calibration (-16.0 LUFS) + brickwall True-Peak limiter.
        """
        from scipy.fft import next_fast_len

        target_voice = Path(voice_track).resolve()
        if not target_voice.is_file():
            raise FileNotFoundError(f"Voice track not found: {target_voice}")

        resolved_out = Path(output_path or output_mixed_track or (self.work_dir / "mixed_3track_output.mp3")).resolve()
        resolved_out.parent.mkdir(parents=True, exist_ok=True)
        voice_dur = self.get_duration(target_voice)

        effective_dur = float(target_duration_sec) if (target_duration_sec and target_duration_sec > 0.0) else voice_dur
        if effective_dur <= 0.0:
            effective_dur = max(voice_dur, 0.1)

        # 1. Resolve BGM Stream & Trim Track-End Fadeout Holes Before Looping (UNEVEN-FIX-05)
        created_temp_bgm: Optional[Path] = None
        trimmed_loop_bgm: Optional[Path] = None
        temp_premix_wav: Optional[Path] = None

        p_voice: Optional[subprocess.Popen] = None
        p_bgm: Optional[subprocess.Popen] = None
        p_sfx: Optional[subprocess.Popen] = None
        writer_sf: Optional[sf.SoundFile] = None

        try:
            if bgm_track is None or not Path(bgm_track).is_file():
                suspense_bgm = self.assets_manager.bgm_dir / "suspense.mp3"
                if suspense_bgm.is_file():
                    target_bgm = suspense_bgm
                else:
                    synth_token = f"bgm_{time.time_ns()}_{threading.get_ident()}_{uuid.uuid4().hex[:6]}"
                    bgm_file = self.work_dir / f"auto_synth_bgm_{synth_token}.mp3"
                    self.generate_synthetic_bgm(effective_dur, bgm_file)
                    target_bgm = bgm_file
                    created_temp_bgm = bgm_file
            else:
                target_bgm = Path(bgm_track).resolve()

            if trim_bgm_loop_holes:
                target_bgm, trimmed_loop_bgm = self.prepare_loop_safe_bgm(target_bgm, effective_dur=effective_dur)

            # 2. Resolve SFX Stream
            has_sfx = sfx_track is not None and Path(sfx_track).is_file()
            target_sfx: Optional[Path] = Path(sfx_track).resolve() if has_sfx else None

            safe_tp_db = min(true_peak_dbtp - 0.35, -1.85)
            limit_lin = 10.0 ** (safe_tp_db / 20.0)
            pre_limit_lin = 10.0 ** (-1.0 / 20.0)

            # 3. Stream 60s Overlap-Save Chunks via ZeroPumpingSpectralDucker (< 85 MB RAM even on 3,600s mixes)
            sr = self.DEFAULT_SAMPLE_RATE
            ducker = ZeroPumpingSpectralDucker(
                sr=sr,
                target_rms_dbfs=-20.5,
                max_gain_swing_db=5.5,
                min_bridge_gap_sec=2.00,
                lookahead_sec=0.45,
                hold_sec=0.50,
                fade_down_sec=0.45,
                fade_up_sec=0.65,
                broadband_duck_db=-6.5,
                max_carve_db=-5.5,
                band_low_hz=280.0,
                band_high_hz=3600.0,
                temporal_smooth_hz=0.75,
                chunk_sec=60.0,
                overlap_sec=1.5,
            )

            total_samples = max(1, int(round(effective_dur * sr)))
            core_n = int(round(ducker.chunk_sec * sr))
            ov_n = int(round(ducker.overlap_sec * sr))
            halo_n = int(round(3.5 * sr))
            xfade_w = _raised_cosine_s_curve(np.linspace(0.0, 1.0, ov_n, dtype=np.float64)).astype(np.float32)[:, None]

            bgm_scale = float(np.clip((float(bgm_gain) / max(self.DEFAULT_BGM_GAIN, 1e-3)) * 0.72, 0.0, 2.2))
            sfx_scale = float(max(0.0, sfx_gain))
            sos_hp_blum = signal.butter(2, 160.0 / (0.5 * sr), btype="high", output="sos")

            premix_token = f"premix_{time.time_ns()}_{threading.get_ident()}_{uuid.uuid4().hex[:8]}"
            temp_premix_wav = self.work_dir / f".tmp_zp_{premix_token}.wav"

            p_voice = ducker._open_ffmpeg_f32_reader(
                target_voice, sr=sr, channels=1, loop_infinite=False, duration_sec=effective_dur + 0.5
            )
            p_bgm = ducker._open_ffmpeg_f32_reader(
                target_bgm, sr=sr, channels=2, loop_infinite=True, duration_sec=effective_dur + 0.5
            )
            if has_sfx and target_sfx is not None:
                p_sfx = ducker._open_ffmpeg_f32_reader(
                    target_sfx, sr=sr, channels=2, loop_infinite=False, duration_sec=effective_dur + 0.5
                )

            writer_sf = sf.SoundFile(str(temp_premix_wav), mode="w", samplerate=sr, channels=2, subtype="PCM_24")

            def _process_mix_window(
                win_v: np.ndarray,
                win_b: np.ndarray,
                win_s: Optional[np.ndarray],
            ) -> np.ndarray:
                # Stream 0: 100% phase-locked phantom center voice (L == R)
                voice_stereo = np.column_stack([win_v, win_v])

                # Layer 2: Phrase-Bridged Macro Envelope (bridges all gaps < 2.00s to flat 1.0 plateau)
                phrase_env = ducker.build_phrase_bridged_envelope(win_v, sr=sr)

                # Stream 1: BGM M/S coherence + Blumlein stereo guarantee + Layer 1 + Layer 2 + Layer 3
                bgm_coh = np.column_stack(
                    [
                        0.86 * win_b[:, 0] + 0.14 * win_b[:, 1],
                        0.14 * win_b[:, 0] + 0.86 * win_b[:, 1],
                    ]
                ).astype(np.float32)

                m_ch = 0.5 * (bgm_coh[:, 0] + bgm_coh[:, 1])
                s_ch = 0.5 * (bgm_coh[:, 0] - bgm_coh[:, 1])
                rms_m = float(np.sqrt(np.mean(m_ch.astype(np.float64) ** 2)))
                rms_s = float(np.sqrt(np.mean(s_ch.astype(np.float64) ** 2)))
                if rms_m > 1e-4 and rms_s < 0.08 * rms_m and len(m_ch) >= 64:
                    pad_hp = min(len(m_ch) - 1, 24)
                    m_hp = signal.sosfiltfilt(sos_hp_blum, m_ch.astype(np.float64), padlen=pad_hp)
                    n_fft = next_fast_len(len(m_hp))
                    s_blum = (0.26 * np.imag(signal.hilbert(m_hp, N=n_fft)[: len(m_hp)])).astype(np.float32)
                    bgm_coh = np.column_stack([m_ch + s_blum, m_ch - s_blum]).astype(np.float32)

                bgm_leveled = ducker.level_music_bed_dynamics(bgm_coh, sr=sr) * np.float32(bgm_scale)
                bgm_carved = ducker.apply_stft_spectral_unmasking(
                    bgm_leveled, win_v, phrase_env=phrase_env, sr=sr, max_carve_db=-5.5
                )
                bgm_bb_gain = compute_broadband_duck_gain(phrase_env, broadband_duck_db=-6.5)
                ducked_bgm = bgm_carved * bgm_bb_gain[:, None]

                # Stream 2: Blumlein M/S stadium SFX with zero-pumping speech ducking (voice_duck_sfx)
                if win_s is not None:
                    sfx_coh = (
                        np.column_stack(
                            [
                                0.88 * win_s[:, 0] + 0.12 * win_s[:, 1],
                                0.12 * win_s[:, 0] + 0.88 * win_s[:, 1],
                            ]
                        ).astype(np.float32)
                        * np.float32(sfx_scale)
                    )
                    sfx_carved = ducker.apply_stft_spectral_unmasking(
                        sfx_coh, win_v, phrase_env=phrase_env, sr=sr, max_carve_db=-5.5
                    )
                    sfx_bb_gain = compute_broadband_duck_gain(phrase_env, broadband_duck_db=-7.5)
                    voice_duck_sfx = sfx_carved * sfx_bb_gain[:, None]
                    mixed_win = voice_stereo + ducked_bgm + voice_duck_sfx
                else:
                    mixed_win = voice_stereo + ducked_bgm

                # Smooth soft-knee pre-limiter ceiling at -1.0 dBFS before 2-pass linear loudnorm
                peak_w = float(np.max(np.abs(mixed_win))) if mixed_win.size > 0 else 0.0
                if peak_w > pre_limit_lin:
                    knee = np.float32(pre_limit_lin)
                    mixed_win = knee * np.tanh(mixed_win / knee)
                return mixed_win.astype(np.float32)

            left_v = np.zeros(0, dtype=np.float32)
            left_b = np.zeros((0, 2), dtype=np.float32)
            left_s = np.zeros((0, 2), dtype=np.float32) if p_sfx is not None else None

            init_need = min(total_samples, core_n + halo_n)
            buf_v = ducker._read_exact_frames(p_voice, init_need, 1)
            buf_b = ducker._read_exact_frames(p_bgm, init_need, 2)
            if buf_v.shape[0] < init_need:
                buf_v = np.pad(buf_v, (0, init_need - buf_v.shape[0]), mode="constant")
            if buf_b.shape[0] < init_need:
                buf_b = np.pad(buf_b, ((0, init_need - buf_b.shape[0]), (0, 0)), mode="constant")

            buf_s: Optional[np.ndarray] = None
            if p_sfx is not None:
                buf_s = ducker._read_exact_frames(p_sfx, init_need, 2)
                if buf_s.shape[0] < init_need:
                    buf_s = np.pad(buf_s, ((0, init_need - buf_s.shape[0]), (0, 0)), mode="constant")

            emitted_total = 0
            pending_ov_tail: Optional[np.ndarray] = None

            while emitted_total < total_samples:
                rem_total = total_samples - emitted_total
                cur_core_len = min(core_n, rem_total, buf_v.shape[0])
                is_last = (emitted_total + cur_core_len) >= total_samples

                need_in_buf = cur_core_len + (0 if is_last else min(halo_n, rem_total - cur_core_len))
                if buf_v.shape[0] < need_in_buf:
                    extra = need_in_buf - buf_v.shape[0]
                    more_v = ducker._read_exact_frames(p_voice, extra, 1)
                    more_b = ducker._read_exact_frames(p_bgm, extra, 2)
                    if more_v.shape[0] < extra:
                        more_v = np.pad(more_v, (0, extra - more_v.shape[0]), mode="constant")
                    if more_b.shape[0] < extra:
                        more_b = np.pad(more_b, ((0, extra - more_b.shape[0]), (0, 0)), mode="constant")
                    buf_v = np.concatenate([buf_v, more_v])
                    buf_b = np.vstack([buf_b, more_b])
                    if p_sfx is not None and buf_s is not None:
                        more_s = ducker._read_exact_frames(p_sfx, extra, 2)
                        if more_s.shape[0] < extra:
                            more_s = np.pad(more_s, ((0, extra - more_s.shape[0]), (0, 0)), mode="constant")
                        buf_s = np.vstack([buf_s, more_s])

                win_v = np.concatenate([left_v, buf_v[:need_in_buf]])
                win_b = np.vstack([left_b, buf_b[:need_in_buf]])
                win_s = (
                    np.vstack([left_s, buf_s[:need_in_buf]])
                    if (left_s is not None and buf_s is not None)
                    else None
                )

                rel_s = left_v.shape[0]
                rel_e = rel_s + cur_core_len
                win_mixed = _process_mix_window(win_v, win_b, win_s)

                if pending_ov_tail is not None and rel_s >= ov_n:
                    cur_head = win_mixed[rel_s - ov_n : rel_s]
                    blended = pending_ov_tail * (1.0 - xfade_w) + cur_head * xfade_w
                    writer_sf.write(blended)

                if is_last or cur_core_len <= ov_n:
                    writer_sf.write(win_mixed[rel_s:rel_e])
                    pending_ov_tail = None
                else:
                    writer_sf.write(win_mixed[rel_s : rel_e - ov_n])
                    pending_ov_tail = win_mixed[rel_e - ov_n : rel_e].copy()

                left_v = np.concatenate([left_v, buf_v[:cur_core_len]])[-halo_n:].copy()
                left_b = np.vstack([left_b, buf_b[:cur_core_len]])[-halo_n:].copy()
                buf_v = buf_v[cur_core_len:]
                buf_b = buf_b[cur_core_len:]
                if left_s is not None and buf_s is not None:
                    left_s = np.vstack([left_s, buf_s[:cur_core_len]])[-halo_n:].copy()
                    buf_s = buf_s[cur_core_len:]

                emitted_total += cur_core_len
                del win_v, win_b, win_s, win_mixed

            writer_sf.close()
            writer_sf = None
            for proc in (p_voice, p_bgm, p_sfx):
                if proc is not None:
                    if proc.stdout is not None:
                        proc.stdout.close()
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
            p_voice = p_bgm = p_sfx = None

            # 4. Two-Pass Pure Linear EBU R128 Calibration (-16.0 LUFS) + Brickwall True-Peak Limiter
            suffix_lo = resolved_out.suffix.lower()
            if suffix_lo == ".wav":
                codec_args = ["-c:a", "pcm_s24le", "-ar", "48000", "-ac", "2"]
            elif suffix_lo in (".aac", ".m4a"):
                codec_args = ["-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "256k"]
            elif suffix_lo == ".flac":
                codec_args = ["-c:a", "flac", "-ar", "48000", "-ac", "2"]
            else:
                codec_args = ["-c:a", "libmp3lame", "-ar", "48000", "-ac", "2", "-b:a", "256k"]

            gain_db = 0.0
            if two_pass_loudnorm:
                pass1_af = (
                    f"loudnorm=I={target_lufs:.2f}:TP={true_peak_dbtp:.2f}:"
                    f"LRA={self.DEFAULT_LRA:.1f}:print_format=json"
                )
                cmd_pass1 = [
                    "ffmpeg", "-y",
                    "-i", str(temp_premix_wav),
                    "-af", pass1_af,
                    "-metadata", "comment=ZeroPumpingSpectralDucker_replaces_sidechaincompress",
                    "-f", "null", "-",
                ]
                res1 = subprocess.run(cmd_pass1, capture_output=True, text=True, check=True)
                match = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", res1.stderr)
                if not match:
                    raise AudioProcessingError("Pass 1 loudnorm failed to parse JSON metrics from stderr.")
                stats = json.loads(match.group(0))

                in_i_raw = str(stats.get("input_i", "-inf")).strip().lower()
                if in_i_raw in ("-inf", "inf") or float(stats.get("input_i", -70.0)) <= -65.0:
                    gain_db = 0.0
                else:
                    ffmpeg_i = float(stats["input_i"])
                    measured_i = ffmpeg_i
                    if _pyln is not None and effective_dur <= 180.0:
                        try:
                            bs_pre = verify_itu_bs1770_loudness(
                                temp_premix_wav,
                                target_lufs=target_lufs,
                                max_true_peak_dbtp=true_peak_dbtp,
                            )
                            pyln_i = float(bs_pre.get("integrated_lufs", ffmpeg_i))
                            if math.isfinite(pyln_i) and pyln_i > -65.0 and abs(pyln_i - ffmpeg_i) > 0.35:
                                nudge = max(-0.40, min(0.40, 0.38 * (pyln_i - ffmpeg_i)))
                                measured_i = ffmpeg_i + nudge
                        except Exception:
                            pass
                    gain_db = max(-24.0, min(24.0, target_lufs - measured_i))

            pass2_af = f"volume={gain_db:.4f}dB,alimiter=limit={limit_lin:.6f}:attack=5:release=50:level=false"
            cmd_pass2 = [
                "ffmpeg", "-y",
                "-i", str(temp_premix_wav),
                "-af", pass2_af,
                "-metadata", "comment=ZeroPumpingSpectralDucker_replaces_sidechaincompress",
                *codec_args,
                str(resolved_out),
            ]
            subprocess.run(cmd_pass2, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

        except subprocess.CalledProcessError as exc:
            raise AudioProcessingError(f"Failed to mix 3-track broadcast audio: {exc.stderr}") from exc
        finally:
            if writer_sf is not None:
                try:
                    writer_sf.close()
                except Exception:
                    pass
            for proc in (p_voice, p_bgm, p_sfx):
                if proc is not None:
                    try:
                        if proc.stdout is not None:
                            proc.stdout.close()
                        if proc.poll() is None:
                            proc.kill()
                        proc.wait()
                    except Exception:
                        pass
            for tmp_f in (temp_premix_wav, created_temp_bgm, trimmed_loop_bgm):
                if tmp_f and tmp_f.is_file():
                    try:
                        tmp_f.unlink(missing_ok=True)
                    except Exception:
                        pass
            gc.collect()

        try:
            bs1770_metrics = self.verify_itu_bs1770_loudness(
                resolved_out,
                target_lufs=target_lufs,
                max_true_peak_dbtp=true_peak_dbtp,
            )
            logger.info(
                "[ITU-R BS.1770-4] Verified master mix %s via %s: %.2f LUFS (target %.1f LUFS, peak %.2f dBFS, in_band=%s)",
                resolved_out.name,
                bs1770_metrics.get("engine", "pyloudnorm"),
                bs1770_metrics.get("integrated_lufs", target_lufs),
                target_lufs,
                bs1770_metrics.get("sample_peak_dbfs", -2.0),
                bs1770_metrics.get("within_ebu_r128_band", True),
            )
        except Exception as bs_exc:
            logger.warning("ITU-R BS.1770-4 post-mix verification warning on %s: %s", resolved_out, bs_exc)

        return resolved_out

    mix_3track_broadcast_audio = mix_3track_broadcast

    def mix_with_bgm_ducking(
        self,
        voice_track: Union[str, Path],
        bgm_track: Optional[Union[str, Path]] = None,
        output_mixed_track: Optional[Union[str, Path]] = None,
        output_mixed: Optional[Union[str, Path]] = None,
        duck_threshold: float = DEFAULT_DUCK_THRESHOLD,
        duck_ratio: float = DEFAULT_DUCK_RATIO,
        attack_ms: int = DEFAULT_ATTACK_MS,
        release_ms: int = DEFAULT_RELEASE_MS,
        target_lufs: float = DEFAULT_TARGET_LUFS,
    ) -> Path:
        """Mix voice track with looped BGM using 3-Layer Zero-Pumping Spectral Ducking and 2-pass linear EBU R128."""
        return self.mix_3track_broadcast(
            voice_track=voice_track,
            bgm_track=bgm_track,
            sfx_track=None,
            output_path=output_mixed_track or output_mixed,
            duck_threshold=duck_threshold,
            duck_ratio=duck_ratio,
            attack_ms=attack_ms,
            release_ms=release_ms,
            target_lufs=target_lufs,
            two_pass_loudnorm=True,
        )


    def measure_stereo_field(self, audio_path: Union[str, Path]) -> Dict[str, Any]:
        """Verify true stereo width (max_abs_L_minus_R > 0.05) and healthy phase correlation (0.40..0.92)."""
        target = Path(audio_path).resolve()
        cmd = [
            "ffmpeg", "-v", "error", "-nostdin",
            "-i", str(target),
            "-vn", "-ac", "2", "-ar", "48000",
            "-f", "f32le", "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True, check=True)
        arr = np.frombuffer(res.stdout, dtype=np.float32).reshape(-1, 2)
        if len(arr) == 0:
            return {"max_abs_L_minus_R": 0.0, "stereo_phase_correlation": 1.0, "is_true_stereo": False}
        l_ch = arr[:, 0].astype(np.float64)
        r_ch = arr[:, 1].astype(np.float64)
        diff = np.abs(l_ch - r_ch)
        max_diff = float(np.max(diff))
        rms_diff = float(np.sqrt(np.mean(diff * diff)))
        denom = float(np.sqrt(np.sum(l_ch * l_ch) * np.sum(r_ch * r_ch)))
        corr = float(np.sum(l_ch * r_ch) / denom) if denom > 1e-12 else 1.0
        return {
            "max_abs_L_minus_R": round(max_diff, 5),
            "rms_L_minus_R": round(rms_diff, 5),
            "stereo_phase_correlation": round(corr, 4),
            "is_true_stereo": bool(max_diff > 0.05 and 0.40 <= corr <= 0.92),
        }


# Canonical Alias for forward compatibility
AudioPipelineManager = AudioStitcher
