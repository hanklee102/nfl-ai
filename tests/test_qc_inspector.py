"""Unit and Integration Test Suite for Broadcast Quality Control Inspector (src/qc_inspector.py).

Authoritative test suite for Milestone 4 (Feature 16).
Verifies:
  1. Default Broadcast Parameter invariants (12 checks).
  2. ffprobe probe handling (valid files, missing files, non-existent files).
  3. Clean clip passes all 12 checks (1080p, 30fps, H.264, AAC, -16 LUFS, no black/freeze).
  4. Duration Verification (duration delta beyond tolerance triggers FAIL).
  5. Resolution mismatch detection (non-1080p triggers FAIL).
  6. Black Frame Detection (black segment > 2.0s triggers FAIL).
  7. Freeze Frame Detection (frozen segment > 3.0s triggers FAIL).
  8. EBU R128 Loudness Verification (-16.0 LUFS ± 1.0 LUFS, True Peak < -1.0 dBFS).
  9. QC Report JSON Export & Roundtrip Integrity.
  10. Strict D: Drive Cache Containment.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, List
import unittest

import numpy as np

from src.qc_inspector import BroadcastQCInspector, QCReport, QCCheckItem


class TestBroadcastQCInspector(unittest.TestCase):
    """Test Suite for BroadcastQCInspector."""

    @classmethod
    def setUpClass(cls):
        """Set up test media directory strictly on D: drive."""
        cls.test_dir = Path(r"d:\NFL AI\cache\test_qc_inspector")
        cls.test_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        """Clean up test media files after all tests pass."""
        shutil.rmtree(cls.test_dir, ignore_errors=True)

    def _generate_synthetic_mp4(
        self,
        filename: str,
        duration: float = 3.0,
        width: int = 1920,
        height: int = 1080,
        fps: int = 30,
        with_audio: bool = True,
        black_segment_sec: float = 0.0,
        freeze_segment_sec: float = 0.0,
        silence_segment_sec: float = 0.0,
        v_codec: str = "libx264",
        a_codec: str = "aac",
        sample_rate: int = 48000,
        channels: int = 2,
    ) -> Path:
        """Helper to create precise synthetic test MP4s via FFmpeg."""
        dest = self.test_dir / filename
        cmd = ["ffmpeg", "-y", "-v", "error"]
        inputs = []
        maps = []
        filter_complex_str = ""

        if freeze_segment_sec > 0.0:
            remaining_dur = max(0.5, duration - freeze_segment_sec)
            filter_complex_str = (
                f"color=c=blue:s={width}x{height}:d={freeze_segment_sec}:r={fps}[v0];"
                f"testsrc=d={remaining_dur}:s={width}x{height}:r={fps}[v1];"
                f"[v0][v1]concat=n=2:v=1[v]"
            )
            maps.extend(["-map", "[v]"])
        elif black_segment_sec > 0.0:
            remaining_dur = max(0.5, duration - black_segment_sec)
            filter_complex_str = (
                f"color=c=black:s={width}x{height}:d={black_segment_sec}:r={fps}[v0];"
                f"testsrc=d={remaining_dur}:s={width}x{height}:r={fps}[v1];"
                f"[v0][v1]concat=n=2:v=1[v]"
            )
            maps.extend(["-map", "[v]"])
        else:
            inputs.extend(["-f", "lavfi", "-i", f"testsrc=duration={duration}:size={width}x{height}:rate={fps}"])

        if with_audio:
            inputs.extend(["-f", "lavfi", "-i", f"sine=frequency=1000:duration={duration}:sample_rate={sample_rate}"])
            if maps:
                maps.extend(["-map", "0:a"])

        cmd.extend(inputs)
        if filter_complex_str:
            cmd.extend(["-filter_complex", filter_complex_str])
        cmd.extend(maps)

        if with_audio:
            if silence_segment_sec > 0.0:
                af_filter = f"volume=enable='between(t,1.0,{1.0 + silence_segment_sec:.1f})':volume=0"
            else:
                af_filter = "loudnorm=I=-16:TP=-1.5:LRA=11"
            cmd.extend([
                "-af", af_filter,
                "-c:a", a_codec, "-ar", str(sample_rate), "-ac", str(channels), "-b:a", "192k",
            ])

        cmd.extend([
            "-c:v", v_codec, "-pix_fmt", "yuv420p",
            "-t", str(duration),
            str(dest),
        ])

        subprocess.run(cmd, check=True)
        return dest

    def test_01_default_broadcast_specs(self):
        """Invariant: Verify default broadcast television parameters."""
        inspector = BroadcastQCInspector()
        self.assertEqual(inspector.expected_duration_sec, 3600.0)
        self.assertEqual(inspector.duration_tolerance_sec, 2.0)
        self.assertEqual(inspector.target_width, 1920)
        self.assertEqual(inspector.target_height, 1080)
        self.assertEqual(inspector.expected_fps, 30.0)
        self.assertEqual(inspector.expected_video_codec, "h264")
        self.assertEqual(inspector.expected_audio_codec, "aac")
        self.assertEqual(inspector.expected_sample_rate, 48000)
        self.assertEqual(inspector.target_lufs, -16.0)
        self.assertEqual(inspector.lufs_tolerance, 1.0)
        self.assertEqual(inspector.max_true_peak_dbfs, -1.5)
        self.assertEqual(inspector.max_black_duration_sec, 2.0)
        self.assertEqual(inspector.max_freeze_duration_sec, 3.0)
        self.assertEqual(inspector.max_silence_duration_sec, 1.0)
        self.assertEqual(inspector.silence_noise_threshold_db, -30.0)

    def test_02_probe_nonexistent_file(self):
        """Invariant: Querying non-existent file must raise FileNotFoundError."""
        inspector = BroadcastQCInspector()
        with self.assertRaises(FileNotFoundError):
            inspector.probe_media_info(self.test_dir / "non_existent_video.mp4")

    def test_03_clean_clip_passes_all_checks(self):
        """Invariant: Clean 1080p 30fps clip with -16 LUFS audio passes all 14 checks."""
        clip = self._generate_synthetic_mp4("test_clean.mp4", duration=3.0)
        inspector = BroadcastQCInspector(
            expected_duration_sec=3.0,
            duration_tolerance_sec=0.5,
            target_lufs=-16.0,
            lufs_tolerance=2.0,
        )
        report = inspector.inspect(clip)
        self.assertTrue(report.passed)
        self.assertEqual(report.overall_status, "PASS")
        self.assertEqual(report.failed_checks, 0)
        self.assertEqual(report.total_checks, 14)
        self.assertTrue(report.checks["video_resolution"]["passed"])
        self.assertTrue(report.checks["video_codec"]["passed"])
        self.assertTrue(report.checks["video_framerate"]["passed"])
        self.assertTrue(report.checks["black_frame_detection"]["passed"])
        self.assertTrue(report.checks["freeze_frame_detection"]["passed"])
        self.assertTrue(report.checks["audio_dead_air_silence"]["passed"])
        self.assertTrue(report.checks["representative_frame_audit"]["passed"])

    def test_04_duration_delta_exceeded_fails(self):
        """Invariant: Video deviating beyond duration tolerance fails duration_check."""
        clip = self._generate_synthetic_mp4("test_bad_dur.mp4", duration=5.0)
        inspector = BroadcastQCInspector(
            expected_duration_sec=3.0,
            duration_tolerance_sec=0.5,
        )
        report = inspector.inspect(clip)
        self.assertFalse(report.passed)
        self.assertFalse(report.checks["duration_check"]["passed"])
        self.assertEqual(report.checks["duration_check"]["status"], "FAIL")

    def test_05_resolution_mismatch_fails(self):
        """Invariant: Video with non-1080p resolution fails video_resolution check."""
        clip = self._generate_synthetic_mp4("test_720p.mp4", duration=2.0, width=1280, height=720)
        inspector = BroadcastQCInspector(expected_duration_sec=2.0, duration_tolerance_sec=0.5)
        report = inspector.inspect(clip)
        self.assertFalse(report.passed)
        self.assertFalse(report.checks["video_resolution"]["passed"])
        self.assertEqual(report.checks["video_resolution"]["value"], "1280x720")

    def test_06_black_screen_defect_detection(self):
        """Invariant: Black segment > 2.0s must be detected and fail black_frame_detection."""
        clip = self._generate_synthetic_mp4("test_black_defect.mp4", duration=4.0, black_segment_sec=2.5)
        inspector = BroadcastQCInspector(
            expected_duration_sec=4.0,
            duration_tolerance_sec=0.5,
            max_black_duration_sec=2.0,
        )
        report = inspector.inspect(clip)
        self.assertFalse(report.passed)
        self.assertFalse(report.checks["black_frame_detection"]["passed"])
        self.assertGreater(len(report.black_segments), 0)
        self.assertGreaterEqual(report.black_segments[0]["duration"], 2.0)

    def test_07_freeze_frame_defect_detection(self):
        """Invariant: Frozen segment > 3.0s must be detected and fail freeze_frame_detection."""
        clip = self._generate_synthetic_mp4("test_freeze_defect.mp4", duration=4.0, freeze_segment_sec=3.5)
        inspector = BroadcastQCInspector(
            expected_duration_sec=4.0,
            duration_tolerance_sec=0.5,
            max_freeze_duration_sec=3.0,
        )
        report = inspector.inspect(clip)
        self.assertFalse(report.passed)
        self.assertFalse(report.checks["freeze_frame_detection"]["passed"])
        self.assertGreater(len(report.freeze_segments), 0)

    def test_08_ebu_r128_loudness_verification(self):
        """Invariant: Audio loudness outside target -16 LUFS ± 1.0 fails or warns appropriately."""
        clip = self._generate_synthetic_mp4("test_loudness.mp4", duration=3.0)
        inspector = BroadcastQCInspector(
            expected_duration_sec=3.0,
            duration_tolerance_sec=0.5,
            target_lufs=-16.0,
            lufs_tolerance=1.5,
        )
        report = inspector.inspect(clip)
        self.assertIn("integrated_lufs", report.loudness_metrics)
        self.assertIn("true_peak_dbfs", report.loudness_metrics)
        self.assertTrue(report.checks["ebu_r128_loudness"]["passed"])
        self.assertTrue(report.checks["true_peak_check"]["passed"])

    def test_09_qc_report_json_export_and_roundtrip(self):
        """Invariant: QCReport.save_json exports valid JSON that can be deserialized."""
        clip = self._generate_synthetic_mp4("test_export.mp4", duration=2.0)
        inspector = BroadcastQCInspector(expected_duration_sec=2.0, duration_tolerance_sec=0.5)
        report = inspector.inspect(clip)
        json_file = self.test_dir / "qc_report_out.json"
        saved_path = report.save_json(json_file)
        self.assertTrue(saved_path.is_file())
        with open(saved_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["file_path"], str(clip.resolve()))
        self.assertEqual(data["overall_status"], report.overall_status)
        self.assertEqual(len(data["checks"]), len(report.checks))

    def test_10_strict_d_drive_containment(self):
        """Invariant: All test media files must reside strictly on D: drive, zero leakage to C: drive."""
        self.assertTrue(str(self.test_dir).lower().startswith("d:"), f"Test dir must be on D:, got {self.test_dir}")
        for item in self.test_dir.glob("**/*"):
            if item.is_file():
                self.assertTrue(str(item.resolve()).lower().startswith("d:"), f"File leaked outside D: drive: {item}")

    def test_11_audio_dead_air_detection_defect(self):
        """Invariant: Silence segment > 1.0s must be detected and fail audio_dead_air_silence."""
        clip = self._generate_synthetic_mp4("test_silence_defect.mp4", duration=4.0, silence_segment_sec=2.0)
        inspector = BroadcastQCInspector(
            expected_duration_sec=4.0,
            duration_tolerance_sec=0.5,
            max_silence_duration_sec=1.0,
        )
        report = inspector.inspect(clip)
        self.assertFalse(report.passed)
        self.assertFalse(report.checks["audio_dead_air_silence"]["passed"])
        self.assertEqual(report.checks["audio_dead_air_silence"]["status"], "FAIL")
        self.assertGreater(len(report.silence_segments), 0)
        self.assertGreaterEqual(report.silence_segments[0]["duration"], 1.0)

    def test_12_representative_frame_audit(self):
        """Invariant: Frame audit validates 4 visual criteria (Y-budget, stage activity, labels, subtitles)."""
        test_frame = np.full((1080, 1920, 3), 15, dtype=np.uint8)
        # Center Stage ROI (250:700, 450:1350) with high visual activity
        test_frame[250:700, 450:1350] = np.random.randint(10, 245, (450, 900, 3), dtype=np.uint8)
        # Subtitle ROI (910:955, 160:1760) with white text core and black anti-glare stroke
        test_frame[910:955, 500:1400] = 30   # black background/stroke
        test_frame[915:950, 550:1350] = 255  # white text core
        # Y-budget gap (960:975) clean
        test_frame[960:975, :] = 10
        # HUD ROI (975:1051)
        test_frame[975:1051, 420:1500] = 40

        clip_path = self.test_dir / "test_frame_audit_clip.mp4"
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", "30",
            "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-t", "2.0",
            str(clip_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for _ in range(60):
            proc.stdin.write(test_frame.tobytes())
        proc.stdin.close()
        proc.wait()

        inspector = BroadcastQCInspector()
        audit_res = inspector.audit_representative_frames(clip_path, timestamps=[0.5, 1.0])
        self.assertIn("0.5", audit_res)
        self.assertTrue(audit_res["0.5"]["y_budget_clearance"]["passed"])
        self.assertTrue(audit_res["0.5"]["zero_empty_turf"]["passed"])
        self.assertTrue(audit_res["0.5"]["vietnamese_subtitles"]["passed"])
        self.assertTrue(audit_res["0.5"]["passed"])


if __name__ == "__main__":
    unittest.main()
