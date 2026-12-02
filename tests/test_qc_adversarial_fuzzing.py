"""Empirical Adversarial Test Suite for Broadcast QC Inspector & Audio Seam Drift Muxing.

Independent Verification Test Suite for Milestone 4 (Instance 2 Challenger).
Adversarially fuzzes, stress-tests, and verifies:
  1. Broadcast QC Error Traps:
     a. Duration Mismatch: 10s clip tested against 3600.0s -> MUST FAIL duration_check.
     b. Black Screen Defect: 3.0s black segment in clip -> MUST FAIL black_frame_detection.
     c. Freeze Frame Defect: 4.0s frozen screen segment in clip -> MUST FAIL freeze_frame_detection.
     d. Freeze Frame extending to EOF: Frozen screen until video end -> MUST FAIL freeze_frame_detection.
     e. Loudness Out-of-Bounds: -25 LUFS (too quiet) and -8 LUFS (too loud) -> MUST FAIL ebu_r128_loudness.
     f. Clean Broadcast Reference Clip: 1080p, 30fps, -16 LUFS -> MUST PASS 12/12 checks.
  2. Audio Seam Drift & Master AV Muxing:
     a. Audio shorter than video (10.0s video vs 8.5s audio) -> apad pads silence to 10.0s (delta <= 0.05s).
     b. Audio longer than video (10.0s video vs 11.5s audio) -> -shortest clamps to 10.0s (delta <= 0.05s).
     c. Excessive timeline drift (> 0.1s) -> MUST RAISE AVMuxingError.
     d. Strict D: drive containment and zero file leakage to C: drive.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional
import unittest

from src.qc_inspector import BroadcastQCInspector, QCReport, QCCheckItem
from src.video_composer import (
    LosslessVideoAssembler,
    VideoComposer,
    AVMuxingError,
    VideoConcatError,
    probe_hardware_encoder,
)


class TestBroadcastQCAdversarialTraps(unittest.TestCase):
    """Adversarial stress-testing of BroadcastQCInspector against deliberate defect clips."""

    @classmethod
    def setUpClass(cls):
        cls.work_dir = Path(r"d:\NFL AI\cache\adversarial_qc_test")
        cls.work_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.work_dir, ignore_errors=True)

    def _generate_synthetic_video(
        self,
        filename: str,
        duration: float,
        width: int = 1920,
        height: int = 1080,
        fps: int = 30,
        black_segment: Optional[tuple[float, float]] = None,
        freeze_segment: Optional[tuple[float, float]] = None,
        freeze_to_eof: Optional[float] = None,
        target_lufs: Optional[float] = -16.0,
        with_audio: bool = True,
    ) -> Path:
        """Create a targeted synthetic MP4 clip with precise visual/audio defects."""
        dest = self.work_dir / filename
        cmd = ["ffmpeg", "-y", "-v", "error"]

        filter_str = None
        if freeze_to_eof is not None:
            # Moving testsrc up to freeze_to_eof, then static color until duration
            t_moving = max(0.2, freeze_to_eof)
            t_static = max(0.2, duration - freeze_to_eof)
            filter_str = (
                f"testsrc=d={t_moving}:s={width}x{height}:r={fps}[v0];"
                f"color=c=darkgreen:s={width}x{height}:d={t_static}:r={fps}[v1];"
                f"[v0][v1]concat=n=2:v=1[v]"
            )
        elif freeze_segment is not None:
            # Three parts: moving -> static -> moving
            f_start, f_dur = freeze_segment
            t_pre = max(0.2, f_start)
            t_post = max(0.2, duration - (f_start + f_dur))
            filter_str = (
                f"testsrc=d={t_pre}:s={width}x{height}:r={fps}[v0];"
                f"color=c=navy:s={width}x{height}:d={f_dur}:r={fps}[v1];"
                f"testsrc=d={t_post}:s={width}x{height}:r={fps}[v2];"
                f"[v0][v1][v2]concat=n=3:v=1[v]"
            )
        elif black_segment is not None:
            # Three parts: moving -> black -> moving
            b_start, b_dur = black_segment
            t_pre = max(0.2, b_start)
            t_post = max(0.2, duration - (b_start + b_dur))
            filter_str = (
                f"testsrc=d={t_pre}:s={width}x{height}:r={fps}[v0];"
                f"color=c=black:s={width}x{height}:d={b_dur}:r={fps}[v1];"
                f"testsrc=d={t_post}:s={width}x{height}:r={fps}[v2];"
                f"[v0][v1][v2]concat=n=3:v=1[v]"
            )
        else:
            # Clean moving clip
            cmd.extend(["-f", "lavfi", "-i", f"testsrc=duration={duration}:size={width}x{height}:rate={fps}"])

        if with_audio:
            # Audio with target LUFS
            cmd.extend([
                "-f", "lavfi",
                "-i", f"sine=frequency=1000:duration={duration}:sample_rate=48000",
            ])

        if filter_str is not None:
            cmd.extend(["-filter_complex", filter_str, "-map", "[v]"])
            if with_audio:
                cmd.extend(["-map", "0:a"])
        else:
            if with_audio:
                cmd.extend(["-map", "0:v", "-map", "1:a"])

        if with_audio:
            if target_lufs is not None:
                # Use loudnorm to force exact integrated loudness
                cmd.extend(["-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11"])
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"])

        cmd.extend([
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-t", str(duration),
            str(dest),
        ])

        subprocess.run(cmd, check=True)
        return dest

    def test_qc_trap_01_duration_mismatch(self):
        """TRAP 1: 10s clip tested against 3600.0s expected duration MUST fail duration_check."""
        clip = self._generate_synthetic_video("trap_dur_10s.mp4", duration=10.0)

        # 1. Broad broadcast standard test (10s vs 3600s)
        inspector_3600 = BroadcastQCInspector(expected_duration_sec=3600.0, duration_tolerance_sec=2.0)
        report_3600 = inspector_3600.inspect(clip)
        self.assertFalse(report_3600.passed, "10s clip against 3600s expectation MUST fail QC.")
        self.assertEqual(report_3600.overall_status, "FAIL")
        self.assertFalse(report_3600.checks["duration_check"]["passed"])
        self.assertEqual(report_3600.checks["duration_check"]["status"], "FAIL")
        self.assertAlmostEqual(report_3600.checks["duration_check"]["value"], 10.0, delta=0.1)

        # 2. Strict tolerance delta test (10s vs 10.8s with tol=0.5s -> delta 0.8s > 0.5s)
        inspector_strict = BroadcastQCInspector(expected_duration_sec=10.8, duration_tolerance_sec=0.5)
        report_strict = inspector_strict.inspect(clip)
        self.assertFalse(report_strict.passed)
        self.assertFalse(report_strict.checks["duration_check"]["passed"])

        # 3. Inside tolerance test (10s vs 10.2s with tol=0.5s -> delta 0.2s <= 0.5s)
        inspector_pass = BroadcastQCInspector(expected_duration_sec=10.2, duration_tolerance_sec=0.5)
        report_pass = inspector_pass.inspect(clip)
        self.assertTrue(report_pass.checks["duration_check"]["passed"])

    def test_qc_trap_02_black_frame_segment(self):
        """TRAP 2: 3.0s black frame segment MUST trigger black_frame_detection FAIL (> 2.0s)."""
        # 6s clip with 3.0s black segment from 1.5s to 4.5s
        clip_black = self._generate_synthetic_video(
            "trap_black_3s.mp4",
            duration=6.0,
            black_segment=(1.5, 3.0),
        )

        inspector = BroadcastQCInspector(
            expected_duration_sec=6.0,
            duration_tolerance_sec=0.5,
            max_black_duration_sec=2.0,
        )
        report = inspector.inspect(clip_black)
        self.assertFalse(report.passed, "Clip with 3.0s black screen MUST fail broadcast QC.")
        self.assertFalse(report.checks["black_frame_detection"]["passed"])
        self.assertEqual(report.checks["black_frame_detection"]["status"], "FAIL")
        self.assertGreater(len(report.black_segments), 0, "Inspector must record black segments.")
        # Check that detected black duration is >= 2.9s
        detected_black_dur = max(b["duration"] for b in report.black_segments)
        self.assertGreaterEqual(detected_black_dur, 2.8, "Detected black duration should be ~3.0s.")

        # Invariant: A short black screen of 1.2s (< 2.0s) MUST PASS (allowed for transitions)
        clip_short_black = self._generate_synthetic_video(
            "short_black_1s.mp4",
            duration=4.0,
            black_segment=(1.0, 1.2),
        )
        inspector_short = BroadcastQCInspector(
            expected_duration_sec=4.0,
            duration_tolerance_sec=0.5,
            max_black_duration_sec=2.0,
        )
        report_short = inspector_short.inspect(clip_short_black)
        self.assertTrue(report_short.checks["black_frame_detection"]["passed"], "1.2s black screen <= 2.0s must pass.")

    def test_qc_trap_03_freeze_frame_segment(self):
        """TRAP 3: 4.0s frozen screen segment MUST trigger freeze_frame_detection FAIL (> 3.0s)."""
        # 7s clip with 4.0s freeze from 1.5s to 5.5s
        clip_freeze = self._generate_synthetic_video(
            "trap_freeze_4s.mp4",
            duration=7.0,
            freeze_segment=(1.5, 4.0),
        )

        inspector = BroadcastQCInspector(
            expected_duration_sec=7.0,
            duration_tolerance_sec=0.5,
            max_freeze_duration_sec=3.0,
        )
        report = inspector.inspect(clip_freeze)
        self.assertFalse(report.passed, "Clip with 4.0s freeze frame MUST fail broadcast QC.")
        self.assertFalse(report.checks["freeze_frame_detection"]["passed"])
        self.assertEqual(report.checks["freeze_frame_detection"]["status"], "FAIL")
        self.assertGreater(len(report.freeze_segments), 0, "Inspector must record freeze segments.")
        detected_freeze_dur = max(f["duration"] for f in report.freeze_segments)
        self.assertGreaterEqual(detected_freeze_dur, 3.8, "Detected freeze duration should be ~4.0s.")

        # Invariant: Short freeze of 2.0s (< 3.0s) MUST PASS
        clip_short_freeze = self._generate_synthetic_video(
            "short_freeze_2s.mp4",
            duration=5.0,
            freeze_segment=(1.5, 2.0),
        )
        report_short = inspector.inspect(clip_short_freeze)
        # Note: Freeze detect threshold is 3.0s, so FFmpeg won't even flag intervals < 3.0s
        self.assertTrue(report_short.checks["freeze_frame_detection"]["passed"], "2.0s freeze frame must pass.")

    def test_qc_trap_04_freeze_frame_extending_to_eof(self):
        """TRAP 4: Static frame from 2.0s to EOF (6.0s total) where FFmpeg emits no freeze_end MUST FAIL."""
        # 6s clip with 4.0s freeze from 2.0s to EOF
        clip_eof_freeze = self._generate_synthetic_video(
            "trap_freeze_eof_4s.mp4",
            duration=6.0,
            freeze_to_eof=2.0,
        )

        inspector = BroadcastQCInspector(
            expected_duration_sec=6.0,
            duration_tolerance_sec=0.5,
            max_freeze_duration_sec=3.0,
        )
        report = inspector.inspect(clip_eof_freeze)
        self.assertFalse(report.passed, "Clip frozen until EOF MUST fail freeze_frame_detection.")
        self.assertFalse(report.checks["freeze_frame_detection"]["passed"])
        self.assertEqual(report.checks["freeze_frame_detection"]["status"], "FAIL")
        self.assertGreater(len(report.freeze_segments), 0, "EOF freeze must be detected.")
        eof_seg = report.freeze_segments[0]
        self.assertAlmostEqual(eof_seg["start"], 2.0, delta=0.2)
        self.assertAlmostEqual(eof_seg["end"], 6.0, delta=0.2)
        self.assertGreaterEqual(eof_seg["duration"], 3.8)

    def test_qc_trap_05_audio_loudness_too_quiet(self):
        """TRAP 5: Audio with Integrated Loudness -25.0 LUFS (-9 LUFS below target) MUST FAIL ebu_r128_loudness."""
        clip_quiet = self._generate_synthetic_video(
            "trap_quiet_neg25lufs.mp4",
            duration=4.0,
            target_lufs=-25.0,
        )

        inspector = BroadcastQCInspector(
            expected_duration_sec=4.0,
            duration_tolerance_sec=0.5,
            target_lufs=-16.0,
            lufs_tolerance=1.0,  # [-17.0, -15.0]
        )
        report = inspector.inspect(clip_quiet)
        self.assertFalse(report.passed, "Audio at -25 LUFS MUST fail broadcast QC.")
        self.assertFalse(report.checks["ebu_r128_loudness"]["passed"])
        self.assertEqual(report.checks["ebu_r128_loudness"]["status"], "FAIL")
        meas_lufs = report.loudness_metrics.get("integrated_lufs")
        self.assertIsNotNone(meas_lufs)
        self.assertLess(meas_lufs, -23.0, f"Measured LUFS should be around -25, got {meas_lufs}")

    def test_qc_trap_06_audio_loudness_too_loud(self):
        """TRAP 6: Audio with Integrated Loudness -8.0 LUFS (+8 LUFS above target) MUST FAIL ebu_r128_loudness."""
        clip_loud = self._generate_synthetic_video(
            "trap_loud_neg8lufs.mp4",
            duration=4.0,
            target_lufs=-8.0,
        )

        inspector = BroadcastQCInspector(
            expected_duration_sec=4.0,
            duration_tolerance_sec=0.5,
            target_lufs=-16.0,
            lufs_tolerance=1.0,  # [-17.0, -15.0]
        )
        report = inspector.inspect(clip_loud)
        self.assertFalse(report.passed, "Audio at -8 LUFS MUST fail broadcast QC.")
        self.assertFalse(report.checks["ebu_r128_loudness"]["passed"])
        self.assertEqual(report.checks["ebu_r128_loudness"]["status"], "FAIL")
        meas_lufs = report.loudness_metrics.get("integrated_lufs")
        self.assertIsNotNone(meas_lufs)
        self.assertGreater(meas_lufs, -10.0, f"Measured LUFS should be around -8, got {meas_lufs}")

    def test_qc_trap_07_clean_broadcast_clip_perfect_12_of_12(self):
        """TRAP 7: Clean 1080p, 30fps, -16 LUFS clip MUST PASS 12/12 checks."""
        clip_clean = self._generate_synthetic_video(
            "clean_reference_clip.mp4",
            duration=5.0,
            target_lufs=-16.0,
        )

        inspector = BroadcastQCInspector(
            expected_duration_sec=5.0,
            duration_tolerance_sec=0.5,
            target_lufs=-16.0,
            lufs_tolerance=1.0,
            max_true_peak_dbfs=-1.0,
        )
        report = inspector.inspect(clip_clean)
        self.assertTrue(report.passed, f"Clean reference clip must pass all checks. Failures: {report.checks}")
        self.assertEqual(report.overall_status, "PASS")
        self.assertEqual(report.failed_checks, 0)
        self.assertEqual(report.warning_checks, 0)
        self.assertEqual(report.passed_checks, 12, "All 12 broadcast criteria must pass.")

    def test_qc_trap_08_no_audio_stream_fails_cleanly(self):
        """TRAP 8: Video file missing audio stream MUST fail audio_stream_present."""
        clip_silent = self._generate_synthetic_video(
            "silent_video.mp4",
            duration=3.0,
            with_audio=False,
        )
        inspector = BroadcastQCInspector(expected_duration_sec=3.0, duration_tolerance_sec=0.5)
        report = inspector.inspect(clip_silent)
        self.assertFalse(report.passed)
        self.assertIn("audio_stream_present", report.checks)
        self.assertFalse(report.checks["audio_stream_present"]["passed"])
        self.assertEqual(report.checks["audio_stream_present"]["status"], "FAIL")

    def test_qc_trap_09_audio_only_container_fails_cleanly(self):
        """TRAP 9: Media file missing video stream MUST fail video_stream_present."""
        dest = self.work_dir / "audio_only.mp4"
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "sine=frequency=1000:duration=3.0:sample_rate=48000",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            str(dest),
        ]
        subprocess.run(cmd, check=True)

        inspector = BroadcastQCInspector(expected_duration_sec=3.0, duration_tolerance_sec=0.5)
        report = inspector.inspect(dest)
        self.assertFalse(report.passed)
        self.assertIn("video_stream_present", report.checks)
        self.assertFalse(report.checks["video_stream_present"]["passed"])
        self.assertEqual(report.checks["video_stream_present"]["status"], "FAIL")

    def test_qc_trap_10_nonstandard_framerate_fails(self):
        """TRAP 10: Video encoded at 24.0 fps MUST fail video_framerate check."""
        clip_24fps = self._generate_synthetic_video(
            "clip_24fps.mp4",
            duration=3.0,
            fps=24,
        )
        inspector = BroadcastQCInspector(expected_duration_sec=3.0, duration_tolerance_sec=0.5, expected_fps=30.0)
        report = inspector.inspect(clip_24fps)
        self.assertFalse(report.passed)
        self.assertFalse(report.checks["video_framerate"]["passed"])
        self.assertEqual(report.checks["video_framerate"]["status"], "FAIL")
        self.assertAlmostEqual(report.checks["video_framerate"]["value"], 24.0, delta=0.5)

    def test_qc_trap_11_audio_samplerate_44100_fails(self):
        """TRAP 11: Video with 44,100 Hz audio MUST fail audio_sample_rate check."""
        dest = self.work_dir / "clip_44100hz.mp4"
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=3.0:size=1920x1080:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=1000:duration=3.0:sample_rate=44100",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-t", "3.0",
            str(dest),
        ]
        subprocess.run(cmd, check=True)

        inspector = BroadcastQCInspector(expected_duration_sec=3.0, duration_tolerance_sec=0.5, expected_sample_rate=48000)
        report = inspector.inspect(dest)
        self.assertFalse(report.passed)
        self.assertFalse(report.checks["audio_sample_rate"]["passed"])
        self.assertEqual(report.checks["audio_sample_rate"]["status"], "FAIL")



class TestAudioSeamDriftAndAVMuxingStress(unittest.TestCase):
    """Adversarial stress-testing of Master AV Muxing (mux_master_audio_video)."""

    @classmethod
    def setUpClass(cls):
        cls.work_dir = Path(r"d:\NFL AI\cache\adversarial_mux_test")
        cls.work_dir.mkdir(parents=True, exist_ok=True)
        cls.output_dir = Path(r"d:\NFL AI\output\adversarial_mux_test")
        cls.output_dir.mkdir(parents=True, exist_ok=True)
        cls.assembler = LosslessVideoAssembler(cache_dir=cls.work_dir, output_dir=cls.output_dir)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.work_dir, ignore_errors=True)
        shutil.rmtree(cls.output_dir, ignore_errors=True)

    def _create_raw_video(self, filename: str, duration: float) -> Path:
        """Create a silent raw video clip."""
        out = self.work_dir / filename
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"testsrc=duration={duration}:size=1920x1080:rate=30",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-t", str(duration),
            str(out),
        ]
        subprocess.run(cmd, check=True)
        return out

    def _create_raw_audio(self, filename: str, duration: float) -> Path:
        """Create an audio-only AAC file."""
        out = self.work_dir / filename
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"sine=frequency=1000:duration={duration}:sample_rate=48000",
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-t", str(duration),
            str(out),
        ]
        subprocess.run(cmd, check=True)
        return out

    def test_seam_drift_01_audio_shorter_than_video_padded_by_apad(self):
        """Case 2a: Audio shorter than video (10.0s video vs 8.5s audio) padded to 10.0s via apad."""
        video_10s = self._create_raw_video("video_10s.mp4", duration=10.0)
        audio_8_5s = self._create_raw_audio("audio_8_5s.aac", duration=8.5)
        out_master = self.output_dir / "muxed_padded_10s.mp4"

        # Expected duration is 10.0s, tolerance is 0.05s
        res_master = self.assembler.mux_master_audio_video(
            video_path=video_10s,
            audio_path=audio_8_5s,
            output_master_path=out_master,
            expected_duration_sec=10.0,
            tolerance_sec=0.05,
        )

        self.assertTrue(res_master.is_file())
        final_dur = self.assembler.get_duration(res_master)
        delta = abs(final_dur - 10.0)
        self.assertLessEqual(
            delta, 0.05,
            f"Output duration ({final_dur:.4f}s) must be within 0.05s of 10.0s (delta={delta:.4f}s)",
        )

        # Inspect stream durations via ffprobe
        info = self.assembler.probe_media_info(res_master)
        audio_stream = next(s for s in info["streams"] if s["codec_type"] == "audio")
        a_dur = float(audio_stream.get("duration", 0.0))
        self.assertGreaterEqual(
            a_dur, 9.9,
            f"Audio stream duration ({a_dur:.3f}s) must have been padded near 10.0s by apad.",
        )

    def test_seam_drift_02_audio_longer_than_video_clamped_by_shortest(self):
        """Case 2b: Audio longer than video (10.0s video vs 11.5s audio) clamped to 10.0s via -shortest."""
        video_10s = self._create_raw_video("video_10s_for_clamp.mp4", duration=10.0)
        audio_11_5s = self._create_raw_audio("audio_11_5s.aac", duration=11.5)
        out_master = self.output_dir / "muxed_clamped_10s.mp4"

        # Expected duration is 10.0s, tolerance is 0.05s
        res_master = self.assembler.mux_master_audio_video(
            video_path=video_10s,
            audio_path=audio_11_5s,
            output_master_path=out_master,
            expected_duration_sec=10.0,
            tolerance_sec=0.05,
        )

        self.assertTrue(res_master.is_file())
        final_dur = self.assembler.get_duration(res_master)
        delta = abs(final_dur - 10.0)
        self.assertLessEqual(
            delta, 0.05,
            f"Output duration ({final_dur:.4f}s) must be clamped to 10.0s within 0.05s tolerance (delta={delta:.4f}s)",
        )

        # Verify that audio does not spill past video duration
        info = self.assembler.probe_media_info(res_master)
        audio_stream = next(s for s in info["streams"] if s["codec_type"] == "audio")
        a_dur = float(audio_stream.get("duration", 0.0))
        self.assertLessEqual(
            a_dur, 10.05,
            f"Audio stream duration ({a_dur:.3f}s) should not exceed video container duration.",
        )

    def test_seam_drift_03_duration_drift_exceeding_tolerance_raises_avmuxingerror(self):
        """Case 2d: When duration deviation exceeds tolerance (>0.1s), muxing MUST raise AVMuxingError."""
        # 10.5s video and audio muxed with expected_duration=10.0s, tol=0.1s (delta=0.5s > 0.1s)
        video_10_5s = self._create_raw_video("video_10_5s.mp4", duration=10.5)
        audio_10_5s = self._create_raw_audio("audio_10_5s.aac", duration=10.5)
        out_master = self.output_dir / "muxed_fail_drift.mp4"

        with self.assertRaises(AVMuxingError) as ctx:
            self.assembler.mux_master_audio_video(
                video_path=video_10_5s,
                audio_path=audio_10_5s,
                output_master_path=out_master,
                expected_duration_sec=10.0,
                tolerance_sec=0.1,
            )

        err_msg = str(ctx.exception)
        self.assertIn("deviates from target", err_msg)
        self.assertIn("exceeding tolerance", err_msg)

    def test_seam_drift_04_missing_or_corrupted_inputs(self):
        """Robustness: Missing input video or audio must raise FileNotFoundError."""
        valid_video = self._create_raw_video("valid_v.mp4", duration=2.0)
        non_existent = self.work_dir / "non_existent_file.xyz"

        with self.assertRaises(FileNotFoundError):
            self.assembler.mux_master_audio_video(
                video_path=non_existent,
                audio_path=valid_video,
                expected_duration_sec=2.0,
            )

        with self.assertRaises(FileNotFoundError):
            self.assembler.mux_master_audio_video(
                video_path=valid_video,
                audio_path=non_existent,
                expected_duration_sec=2.0,
            )

    def test_seam_drift_05_strict_d_drive_containment(self):
        """Verify that all cache and output directories are on D: drive, 0 leaked to C:."""
        self.assertTrue(str(self.work_dir).lower().startswith("d:"))
        self.assertTrue(str(self.output_dir).lower().startswith("d:"))
        for f in self.work_dir.glob("**/*"):
            if f.is_file():
                self.assertTrue(str(f.resolve()).lower().startswith("d:"))
        for f in self.output_dir.glob("**/*"):
            if f.is_file():
                self.assertTrue(str(f.resolve()).lower().startswith("d:"))

    def test_seam_drift_06_concat_chunks_with_quotes_and_spaces(self):
        """Stress: Concatenate chunks containing spaces and single quotes in filename."""
        chunk1 = self._create_raw_video("test's chunk 01.mp4", duration=2.0)
        chunk2 = self._create_raw_video("test's chunk 02.mp4", duration=3.0)
        out_concat = self.output_dir / "concatenated_quotes.mp4"

        res = self.assembler.concatenate_chunks_lossless(
            chunk_paths=[chunk1, chunk2],
            output_raw_path=out_concat,
        )

        self.assertTrue(res.is_file())
        final_dur = self.assembler.get_duration(res)
        self.assertAlmostEqual(final_dur, 5.0, delta=0.1)

    def test_seam_drift_07_empty_chunk_list_or_empty_file_fails(self):
        """Robustness: Concatenating empty chunk list or 0-byte file must raise VideoConcatError."""
        with self.assertRaises(VideoConcatError):
            self.assembler.concatenate_chunks_lossless([])

        empty_file = self.work_dir / "zero_bytes.mp4"
        empty_file.write_bytes(b"")

        with self.assertRaises(VideoConcatError):
            self.assembler.concatenate_chunks_lossless([empty_file])


if __name__ == "__main__":
    unittest.main()
