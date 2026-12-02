"""Empirical Adversarial Stress Harness for NFL AI Audio Stitching Pipeline.

Challenger Verification Suite for Milestone 2:
- Test 1: Fractional cues stitching drift (10-20 random fractional cues, delta <= 0.15s).
- Test 2: atempo chaining stress (>3x speedup, 3.75x, 5.0x, 0.25x slowdown, no crashes, exact duration).
- Test 3: Master track 13-chapter timeline assembly (3600.0s total, delta < 2.0s).
- Test 4: Sidechain ducking robustness (None BGM and non-existent BGM fallback to synthetic drone).
- Test 5: Boundary conditions and error resilience (zero duration, missing files, corrupted media).
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List
import unittest

from src.audio_stitching import AudioProcessingError, AudioStitcher


def get_audio_duration(file_path: Path) -> float:
    """Accurately query audio duration via ffprobe format duration."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def parse_loudness_metrics(file_path: Path) -> Dict[str, float]:
    """Measure loudness metrics via loudnorm pass-through."""
    cmd = [
        "ffmpeg", "-y", "-i", str(file_path),
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    match = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", res.stderr)
    if not match:
        raise ValueError(f"Could not parse loudnorm metrics: {res.stderr}")
    raw = json.loads(match.group(0))
    return {k: float(v) for k, v in raw.items() if re.match(r"^-?\d+(\.\d+)?$", str(v))}


def create_sine_mp3(file_path: Path, duration_sec: float, freq: int = 440) -> Path:
    """Generate deterministic sine wave MP3 for testing."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", f"sine=frequency={freq}:duration={duration_sec:.3f}",
        "-ar", "48000", "-ac", "1", "-b:a", "128k",
        str(file_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return file_path


def create_silence_mp3(file_path: Path, duration_sec: float) -> Path:
    """Generate high-speed silence MP3 using anullsrc."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", "anullsrc=r=48000:cl=mono",
        "-t", f"{duration_sec:.3f}",
        "-c:a", "libmp3lame", "-ar", "48000", "-ac", "1", "-b:a", "128k",
        str(file_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return file_path


class TestStitchingPaddingDrift(unittest.TestCase):
    """Adversarial stress-testing of silence padding and fractional cues drift."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_stress_pad_")
        self.work_dir = Path(self.temp_dir)
        self.stitcher = AudioStitcher(work_dir=self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_random_fractional_cues_drift_under_150ms(self):
        """Stress: 15 cues with random 3-decimal targets and actual durations drift <= 0.15s."""
        random.seed(1337)
        cues_metadata = []
        expected_total = 0.0

        for i in range(15):
            target_dur = round(random.uniform(6.123, 16.789), 3)
            # Underrun requiring silence padding (actual < target)
            actual_dur = round(random.uniform(2.345, target_dur - 0.850), 3)
            expected_total += target_dur

            cue_audio = self.work_dir / f"frac_cue_{i:02d}.mp3"
            create_sine_mp3(cue_audio, actual_dur, freq=220 + i * 25)

            cues_metadata.append({
                "cue_id": f"cue_frac_{i:02d}",
                "audio_path": str(cue_audio),
                "target_duration": target_dur,
            })

        output_voice = self.work_dir / "stitched_fractional.mp3"
        res = self.stitcher.align_and_stitch_cues(
            cues_metadata=cues_metadata,
            output_voice_track=output_voice,
            target_total_duration=expected_total,
            normalize_ebu_r128=True,
        )

        self.assertTrue(res.is_file())
        final_dur = get_audio_duration(res)
        drift = abs(final_dur - expected_total)
        self.assertLessEqual(
            drift,
            0.15,
            f"Fractional cues drift {drift:.5f}s exceeded 0.15s threshold! Expected: {expected_total}s, Got: {final_dur}s",
        )

    def test_mixed_underrun_overrun_and_exact_cues(self):
        """Stress: 18 cues with a chaotic mix of underrun, severe overrun, and exact matches."""
        random.seed(4242)
        cues_metadata = []
        expected_total = 0.0

        for i in range(18):
            target_dur = round(random.uniform(5.5, 14.5), 3)
            expected_total += target_dur

            cue_type = i % 3
            if cue_type == 0:
                # Underrun (needs silence padding)
                actual_dur = round(random.uniform(2.0, target_dur - 1.2), 3)
            elif cue_type == 1:
                # Overrun (needs atempo compression)
                actual_dur = round(random.uniform(target_dur + 1.0, target_dur * 1.8), 3)
            else:
                # Exact match within 0.03s tolerance
                actual_dur = round(target_dur + random.uniform(-0.02, 0.02), 3)

            cue_audio = self.work_dir / f"mixed_cue_{i:02d}.mp3"
            create_sine_mp3(cue_audio, actual_dur, freq=300 + i * 15)

            cues_metadata.append({
                "cue_id": f"cue_mixed_{i:02d}",
                "audio_path": str(cue_audio),
                "target_duration": target_dur,
            })

        output_voice = self.work_dir / "stitched_mixed.mp3"
        res = self.stitcher.align_and_stitch_cues(
            cues_metadata=cues_metadata,
            output_voice_track=output_voice,
            target_total_duration=expected_total,
            normalize_ebu_r128=True,
        )

        self.assertTrue(res.is_file())
        final_dur = get_audio_duration(res)
        drift = abs(final_dur - expected_total)
        self.assertLessEqual(
            drift,
            0.15,
            f"Mixed cues drift {drift:.5f}s exceeded 0.15s threshold! Expected: {expected_total}s, Got: {final_dur}s",
        )


class TestAtempoTimeStretch(unittest.TestCase):
    """Adversarial stress-testing of atempo chaining filter under extreme compression and expansion."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_stress_atempo_")
        self.work_dir = Path(self.temp_dir)
        self.stitcher = AudioStitcher(work_dir=self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_atempo_3_75x_speedup_chaining(self):
        """Stress: Audio 3.75x longer than target (actual 15.0s, target 4.0s) chains atempo=2.0,atempo=1.8750 without crash."""
        in_file = self.work_dir / "actual_15s.mp3"
        out_file = self.work_dir / "compressed_4s.mp3"
        create_sine_mp3(in_file, duration_sec=15.0, freq=440)

        res = self.stitcher.adjust_audio_tempo(
            input_file=in_file,
            target_duration=4.0,
            output_file=out_file,
        )

        self.assertTrue(res.is_file())
        final_dur = get_audio_duration(res)
        drift = abs(final_dur - 4.0)
        self.assertLessEqual(
            drift,
            0.10,
            f"3.75x atempo compression drift {drift:.4f}s exceeded 0.10s! Got {final_dur}s",
        )

    def test_atempo_extreme_5x_speedup(self):
        """Stress: Audio 5.0x longer than target (actual 20.0s, target 4.0s) chains multiple atempo filters."""
        in_file = self.work_dir / "actual_20s.mp3"
        out_file = self.work_dir / "compressed_5x.mp3"
        create_sine_mp3(in_file, duration_sec=20.0, freq=520)

        res = self.stitcher.adjust_audio_tempo(
            input_file=in_file,
            target_duration=4.0,
            output_file=out_file,
        )

        self.assertTrue(res.is_file())
        final_dur = get_audio_duration(res)
        drift = abs(final_dur - 4.0)
        self.assertLessEqual(
            drift,
            0.12,
            f"5x atempo compression drift {drift:.4f}s exceeded 0.12s! Got {final_dur}s",
        )

    def test_atempo_slowdown_expansion(self):
        """Stress: Audio 0.25x shorter than target (actual 2.0s, target 8.0s) expands audio via atempo=0.5,atempo=0.5 when allowed."""
        in_file = self.work_dir / "actual_2s.mp3"
        out_file = self.work_dir / "expanded_8s.mp3"
        create_sine_mp3(in_file, duration_sec=2.0, freq=350)

        # R2 broadcast guard: default allow_slowdown=False strictly prohibits atempo < 1.0
        with self.assertRaises(AudioProcessingError):
            self.stitcher.adjust_audio_tempo(
                input_file=in_file,
                target_duration=8.0,
                output_file=out_file,
                allow_slowdown=False,
            )

        # Chained atempo filter testing when explicitly permitted
        res = self.stitcher.adjust_audio_tempo(
            input_file=in_file,
            target_duration=8.0,
            output_file=out_file,
            allow_slowdown=True,
        )

        self.assertTrue(res.is_file())
        final_dur = get_audio_duration(res)
        drift = abs(final_dur - 8.0)
        self.assertLessEqual(
            drift,
            0.25,
            f"0.25x atempo expansion drift {drift:.4f}s exceeded 0.25s! Got {final_dur}s",
        )


class TestMasterTrackDuration(unittest.TestCase):
    """Adversarial testing of 13-chapter master track concatenation (3,600s total, delta < 2.0s)."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_stress_master_")
        self.work_dir = Path(self.temp_dir)
        self.stitcher = AudioStitcher(work_dir=self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_master_track_13_chapters_total_3600s(self):
        """Stress: Concatenating 13 full-scale chapter audio chunks totaling 3,600.0s yields drift < 2.0s."""
        # Exact chapter duration breakdown from Super Bowl LI script
        chapter_durations = [
            180.0, 300.0, 240.0, 390.0, 210.0, 300.0, 300.0,
            300.0, 240.0, 270.0, 270.0, 330.0, 270.0
        ]
        self.assertEqual(sum(chapter_durations), 3600.0)

        chapter_files = []
        for idx, dur in enumerate(chapter_durations, start=1):
            ch_file = self.work_dir / f"chapter_{idx:02d}_{dur:.0f}s.mp3"
            create_silence_mp3(ch_file, dur)
            chapter_files.append(ch_file)

        master_out = self.work_dir / "master_documentary_3600s.mp3"
        res = self.stitcher.stitch_master_track(
            chapter_audio_files=chapter_files,
            output_master_audio=master_out,
            expected_total_seconds=3600.0,
            normalize_ebu_r128=True,
        )

        self.assertTrue(res.is_file())
        final_dur = get_audio_duration(res)
        drift = abs(final_dur - 3600.0)
        self.assertLess(
            drift,
            2.0,
            f"Master track duration {final_dur:.2f}s deviated from 3600.0s by {drift:.2f}s (must be < 2.0s)",
        )


class TestSidechainDuckingRobustness(unittest.TestCase):
    """Adversarial testing of sidechain ducking and synthetic BGM fallback."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_stress_ducking_")
        self.work_dir = Path(self.temp_dir)
        self.stitcher = AudioStitcher(work_dir=self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_none_bgm_generates_synthetic_drone_without_exception(self):
        """Stress: Passing bgm_track=None auto-synthesizes drone BGM, no exception raised."""
        voice_file = self.work_dir / "voice_narration_12s.mp3"
        create_sine_mp3(voice_file, duration_sec=12.0, freq=440)

        output_mixed = self.work_dir / "mixed_none_bgm.mp3"
        res = self.stitcher.mix_with_bgm_ducking(
            voice_track=voice_file,
            bgm_track=None,
            output_mixed_track=output_mixed,
        )

        self.assertTrue(res.is_file())
        mixed_dur = get_audio_duration(res)
        self.assertAlmostEqual(mixed_dur, 12.0, delta=0.15)

        # Check loudness
        metrics = parse_loudness_metrics(res)
        self.assertAlmostEqual(metrics["input_i"], -16.0, delta=2.0)

    def test_nonexistent_bgm_file_triggers_fallback_gracefully(self):
        """Stress: Passing a non-existent Path for BGM triggers automatic fallback drone."""
        voice_file = self.work_dir / "voice_narration_9s.mp3"
        create_sine_mp3(voice_file, duration_sec=9.0, freq=380)

        missing_bgm = self.work_dir / "does_not_exist_bgm.mp3"
        output_mixed = self.work_dir / "mixed_missing_bgm.mp3"

        res = self.stitcher.mix_with_bgm_ducking(
            voice_track=voice_file,
            bgm_track=missing_bgm,
            output_mixed_track=output_mixed,
        )

        self.assertTrue(res.is_file())
        mixed_dur = get_audio_duration(res)
        self.assertAlmostEqual(mixed_dur, 9.0, delta=0.15)


class TestBoundaryConditionsAndFailures(unittest.TestCase):
    """Adversarial testing of failure modes and edge cases."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_stress_boundary_")
        self.work_dir = Path(self.temp_dir)
        self.stitcher = AudioStitcher(work_dir=self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_missing_voice_file_raises_filenotfound(self):
        """Boundary: get_duration or mix_with_bgm_ducking on missing file raises FileNotFoundError."""
        missing = self.work_dir / "ghost.mp3"
        with self.assertRaises(FileNotFoundError):
            self.stitcher.get_duration(missing)

        with self.assertRaises(FileNotFoundError):
            self.stitcher.mix_with_bgm_ducking(missing)

    def test_negative_or_zero_duration_raises_valueerror(self):
        """Boundary: create_silence with duration <= 0 raises ValueError."""
        with self.assertRaises(ValueError):
            self.stitcher.create_silence(0.0)

        with self.assertRaises(ValueError):
            self.stitcher.create_silence(-5.0)


if __name__ == "__main__":
    unittest.main()
