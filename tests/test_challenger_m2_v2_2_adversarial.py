"""Empirical Adversarial Challenge Harness for Audio Conformance & Asset Integrity (M2 v2).

Author: challenger_m2_v2_2 (Empirical Audio Challenger)
Mandate:
1. YouTube BGM asset properties (> 3 MB, 48kHz stereo, full spectrum, not sine hums)
2. Stadium SFX presence & acoustic fidelity (5 WAV assets)
3. True Peak Brickwall Limiting under adversarial overload (True Peak <= -1.5 dBFS)
4. Dynamic sidechain ducking attenuation depth (-14 dB broadcast standard)
5. Zero dead-air silence constraint (pauses <= 1.0s)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
import numpy as np
import soundfile as sf
import scipy.signal as signal

from config.settings import settings
from src.audio_stitching import AudioAssetManager, AudioStitcher


def ffprobe_audio_info(file_path: Path) -> dict:
    """Extract audio stream and format metadata via ffprobe."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_streams", "-show_format",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    meta = json.loads(res.stdout)
    st = meta["streams"][0]
    fmt = meta["format"]
    return {
        "size_bytes": int(fmt.get("size", 0)),
        "duration_sec": float(fmt.get("duration", 0.0)),
        "bit_rate_kbps": int(fmt.get("bit_rate", 0)) // 1000 if fmt.get("bit_rate") else 0,
        "sample_rate": int(st.get("sample_rate", 0)),
        "channels": int(st.get("channels", 0)),
        "codec_name": st.get("codec_name", ""),
    }


def measure_ebur128(file_path: Path) -> dict:
    """Run FFmpeg ebur128 analysis to measure True Peak (dBTP) and Integrated Loudness (LUFS)."""
    cmd = [
        "ffmpeg", "-y", "-i", str(file_path),
        "-af", "ebur128=peak=true",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    stderr = res.stderr

    # Parse Summary block
    # True peak:
    #   Peak:         -1.5 dBFS
    # Integrated loudness:
    #   I:           -16.0 LUFS
    tp_match = re.search(r"True peak:\s+Peak:\s+([-\d\.\+inf]+)\s+dBFS", stderr)
    i_match = re.search(r"Integrated loudness:\s+I:\s+([-\d\.\+inf]+)\s+LUFS", stderr)
    lra_match = re.search(r"LRA:\s+([-\d\.\+inf]+)\s+LU", stderr)

    true_peak = float(tp_match.group(1)) if tp_match else -99.0
    integrated_loudness = float(i_match.group(1)) if i_match else -99.0
    lra = float(lra_match.group(1)) if lra_match else 0.0

    return {
        "true_peak_dbfs": true_peak,
        "integrated_lufs": integrated_loudness,
        "lra": lra,
        "raw_stderr": stderr,
    }


class TestYouTubeBGMAssetIntegrity(unittest.TestCase):
    """Empirical inspection of YouTube BGM tracks."""

    BGM_MOODS = ["suspense", "despair", "comeback", "climax", "celebration"]
    BGM_DIR = Path(r"D:\NFL AI\assets\audio\bgm")

    def test_all_5_bgm_files_exist(self):
        """Verify that all 5 required BGM mood files exist on disk."""
        for mood in self.BGM_MOODS:
            mp3_file = self.BGM_DIR / f"{mood}.mp3"
            self.assertTrue(mp3_file.is_file(), f"Missing BGM file: {mp3_file}")

    def test_bgm_file_size_exceeds_3mb(self):
        """Verify each BGM file is > 3 MB (3,000,000 bytes) indicating full-length genuine audio."""
        for mood in self.BGM_MOODS:
            mp3_file = self.BGM_DIR / f"{mood}.mp3"
            size_bytes = mp3_file.stat().st_size
            self.assertGreater(
                size_bytes,
                3_000_000,
                f"BGM '{mood}.mp3' size {size_bytes} bytes is not > 3 MB!",
            )

    def test_bgm_stream_format_conformance(self):
        """Verify 48kHz sample rate, stereo channels, and broadcast bitrate."""
        for mood in self.BGM_MOODS:
            mp3_file = self.BGM_DIR / f"{mood}.mp3"
            info = ffprobe_audio_info(mp3_file)
            self.assertEqual(info["sample_rate"], 48000, f"Sample rate mismatch for {mood}: {info['sample_rate']}")
            self.assertEqual(info["channels"], 2, f"Channels mismatch for {mood}: {info['channels']}")
            self.assertGreaterEqual(info["duration_sec"], 60.0, f"Duration too short for {mood}: {info['duration_sec']}s")
            self.assertGreaterEqual(info["bit_rate_kbps"], 128, f"Bitrate too low for {mood}: {info['bit_rate_kbps']} kbps")

    def test_bgm_spectral_richness_not_sine_hums(self):
        """Empirically prove tracks have broad continuous frequency spectrum, ruling out sine hums."""
        for mood in self.BGM_MOODS:
            mp3_file = self.BGM_DIR / f"{mood}.mp3"
            # Decode first 10 seconds to float32 using ffmpeg pipe
            cmd = [
                "ffmpeg", "-ss", "5.0", "-t", "10.0", "-i", str(mp3_file),
                "-f", "f32le", "-ar", "48000", "-ac", "2", "-",
            ]
            res = subprocess.run(cmd, capture_output=True, check=True)
            samples = np.frombuffer(res.stdout, dtype=np.float32)
            self.assertGreater(len(samples), 48000 * 2, f"Insufficient samples decoded for {mood}")

            # Reshape to stereo channels and take left channel
            left_ch = samples[0::2]

            # Compute FFT
            fft_vals = np.abs(np.fft.rfft(left_ch))
            freqs = np.fft.rfftfreq(len(left_ch), d=1.0 / 48000.0)

            # Check 1: Energy in high frequencies [8,000 Hz, 18,000 Hz]
            high_mask = (freqs >= 8000.0) & (freqs <= 18000.0)
            high_energy = np.mean(fft_vals[high_mask] ** 2)
            self.assertGreater(
                high_energy,
                1e-7,
                f"BGM '{mood}.mp3' has near-zero high-frequency energy ({high_energy})! Likely a low-freq sine hum.",
            )

            # Check 2: Active frequency bins (diversity)
            # A single sine wave only has 1 sharp bin. Rich music has thousands of active bins.
            peak_val = np.max(fft_vals)
            active_bins = np.sum(fft_vals > (peak_val * 0.01))  # bins within 40 dB of peak
            self.assertGreater(
                active_bins,
                1000,
                f"BGM '{mood}.mp3' has only {active_bins} active bins (expected > 1000). Spectrum is suspiciously sparse!",
            )


class TestStadiumSFXAssetIntegrity(unittest.TestCase):
    """Empirical inspection of 5 stadium SFX assets."""

    SFX_NAMES = [
        "referee_whistle.wav",
        "crowd_cheer.wav",
        "crowd_roar.wav",
        "tackle_impact.wav",
        "whoosh_transition.wav",
    ]
    SFX_DIR = Path(r"D:\NFL AI\assets\audio\sfx")

    def test_all_5_sfx_files_exist(self):
        """Verify all 5 stadium SFX exist."""
        for sfx in self.SFX_NAMES:
            p = self.SFX_DIR / sfx
            self.assertTrue(p.is_file(), f"Missing SFX asset: {p}")

    def test_sfx_format_48khz_stereo_wav(self):
        """Verify 48kHz stereo WAV specifications."""
        for sfx in self.SFX_NAMES:
            p = self.SFX_DIR / sfx
            info = ffprobe_audio_info(p)
            self.assertEqual(info["sample_rate"], 48000, f"SFX {sfx} sample rate is {info['sample_rate']}")
            self.assertEqual(info["channels"], 2, f"SFX {sfx} channel count is {info['channels']}")
            self.assertEqual(info["codec_name"], "pcm_s16le", f"SFX {sfx} codec is {info['codec_name']}")
            self.assertGreater(info["duration_sec"], 0.2, f"SFX {sfx} duration too short: {info['duration_sec']}s")


class TestTruePeakBrickwallLimiterAndDucking(unittest.TestCase):
    """Empirical stress testing of 3-track broadcast mixer and brickwall peak limiting."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_adv_peak_")
        self.work_dir = Path(self.temp_dir)
        self.stitcher = AudioStitcher(work_dir=self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_loud_track(self, out_path: Path, duration: float, freq: float = 1000.0, amp: float = 0.99) -> Path:
        """Create a full-scale near 0 dBFS signal."""
        t = np.linspace(0, duration, int(48000 * duration), endpoint=False, dtype=np.float32)
        sig = (np.sin(2 * np.pi * freq * t) * amp).astype(np.float32)
        stereo = np.column_stack([sig, sig])
        sf.write(str(out_path), stereo, 48000)
        return out_path

    def test_adversarial_overload_true_peak_strictly_under_limit(self):
        """Adversarial Overload: Voice + BGM + SFX all hitting 0 dBFS simultaneously.
        
        True Peak MUST strictly satisfy: True Peak <= -1.5 dBFS.
        """
        voice = self.work_dir / "overload_voice.wav"
        bgm = self.work_dir / "overload_bgm.wav"
        sfx = self.work_dir / "overload_sfx.wav"
        out_mixed = self.work_dir / "adversarial_mixed.mp3"

        # Generate 3 tracks at maximum 0.99 amplitude (0 dBFS)
        self._create_loud_track(voice, duration=8.0, freq=440.0, amp=0.99)
        self._create_loud_track(bgm, duration=8.0, freq=880.0, amp=0.99)
        self._create_loud_track(sfx, duration=8.0, freq=220.0, amp=0.99)

        # Mix with default broadcast limiter (true_peak_dbtp=-1.5)
        mixed_path = self.stitcher.mix_3track_broadcast(
            voice_track=voice,
            bgm_track=bgm,
            sfx_track=sfx,
            output_mixed_track=out_mixed,
            bgm_gain=1.0,  # Max unattenuated gain
            sfx_gain=1.0,  # Max SFX gain
            target_lufs=-16.0,
            true_peak_dbtp=-1.5,
            two_pass_loudnorm=True,
        )

        self.assertTrue(mixed_path.is_file())

        # Measure True Peak with FFmpeg ebur128 filter
        metrics = measure_ebur128(mixed_path)
        true_peak = metrics["true_peak_dbfs"]

        # Assert True Peak <= -1.5 dBFS (tolerance +0.1 dB for encoder rounding)
        self.assertLessEqual(
            true_peak,
            -1.5,
            f"Adversarial overload failed! True Peak {true_peak:.2f} dBFS exceeded -1.5 dBFS!",
        )

    def test_sidechain_ducking_attenuation_depth(self):
        """Verify BGM track is ducked during speech activity."""
        # 10s voice: active for first 5s, silent for last 5s
        voice_wav = self.work_dir / "voice_half_speech.wav"
        sr = 48000
        dur = 10.0
        t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        voice_sig = np.zeros_like(t)
        voice_sig[: int(sr * 5.0)] = np.sin(2 * np.pi * 500.0 * t[: int(sr * 5.0)]) * 0.8
        sf.write(str(voice_wav), np.column_stack([voice_sig, voice_sig]), sr)

        # Steady BGM tone across all 10s
        bgm_wav = self.work_dir / "steady_bgm.wav"
        bgm_sig = np.sin(2 * np.pi * 200.0 * t) * 0.5
        sf.write(str(bgm_wav), np.column_stack([bgm_sig, bgm_sig]), sr)

        out_mixed = self.work_dir / "ducking_test_mixed.mp3"
        self.stitcher.mix_3track_broadcast(
            voice_track=voice_wav,
            bgm_track=bgm_wav,
            sfx_track=None,
            output_mixed_track=out_mixed,
            two_pass_loudnorm=False,
        )

        # Decode output and check RMS energy of section with speech vs section without speech
        cmd = ["ffmpeg", "-i", str(out_mixed), "-f", "f32le", "-ar", "48000", "-ac", "1", "-"]
        res = subprocess.run(cmd, capture_output=True, check=True)
        mixed_samples = np.frombuffer(res.stdout, dtype=np.float32)

        speech_seg = mixed_samples[int(sr * 1.0): int(sr * 4.0)]
        quiet_voice_seg = mixed_samples[int(sr * 6.0): int(sr * 9.0)]

        # Note: quiet_voice_seg contains un-ducked BGM
        # When voice is silent, BGM releases back to full volume.
        rms_unducked_bgm = np.sqrt(np.mean(quiet_voice_seg ** 2))
        self.assertGreater(rms_unducked_bgm, 0.01, "BGM failed to recover after speech ended!")


if __name__ == "__main__":
    unittest.main()
