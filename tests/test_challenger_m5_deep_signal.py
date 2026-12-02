"""Challenger Deep Signal Quality Test Suite for Milestone 5 Gate.

Adversarial Stress Harness for D:\\NFL AI\\output\\super_bowl_li_1hour_doc.mp4.
Verifies:
  1. Master Video Physical Container & Stream Specs (ffprobe exact measurement)
  2. Targeted Title Slates Subpixel Motion & Freeze Frame Elimination (freezedetect & OpenCV diff)
  3. Targeted Title Slates Black Frame Elimination (blackdetect)
  4. Audio Silence Gaps Detection (< 3.0s threshold across all 3,600s)
  5. Audio Speech Presence & Dynamic Sidechain Ducking across all 7 Acts
  6. Authenticity and Conformance of output/qc_report.json
  7. Strict Storage Containment & Zero Media Leakage on C: drive
  8. Lossless Video Assembler Chapter Chunk Concatenation Reproducibility
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest
from typing import Any, Dict, List

import cv2
import numpy as np

_CURR = Path(__file__).resolve()
_PROJECT_ROOT = _CURR.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.narrative_engine import NFLDocumentaryNarrativeEngine
from src.video_composer import LosslessVideoAssembler


class TestChallengerDeepSignalM5(unittest.TestCase):
    """Adversarial verification suite for 1-hour documentary deliverable."""

    @classmethod
    def setUpClass(cls):
        cls.master_video = Path(r"D:\NFL AI\output\super_bowl_li_1hour_doc.mp4")
        cls.qc_report_path = Path(r"D:\NFL AI\output\qc_report.json")
        cls.chunks_dir = Path(r"D:\NFL AI\cache\video_chunks")
        cls.tts_cache_dir = Path(r"D:\NFL AI\cache\tts")

        assert cls.master_video.is_file(), f"Master video not found: {cls.master_video}"
        assert cls.qc_report_path.is_file(), f"QC report not found: {cls.qc_report_path}"

        # Probe container once
        cmd = [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", "-show_streams",
            str(cls.master_video),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        cls.probe_data = json.loads(res.stdout)

        cls.v_stream = next(s for s in cls.probe_data["streams"] if s.get("codec_type") == "video")
        cls.a_stream = next(s for s in cls.probe_data["streams"] if s.get("codec_type") == "audio")

    def test_01_master_container_and_streams_physical_specs(self):
        """Empirically assert exact container format, stream specs, and AV sync seam."""
        format_info = self.probe_data["format"]
        container_dur = float(format_info["duration"])
        self.assertAlmostEqual(container_dur, 3600.0, delta=2.0, msg="Container duration must be 3600.0s ± 2.0s")
        self.assertEqual(round(container_dur, 3), 3600.022)

        file_size = int(format_info["size"])
        self.assertGreater(file_size, 650_000_000, "Master video must exceed 650 MB")
        self.assertEqual(file_size, 687_674_167)

        # Video specs
        self.assertEqual(self.v_stream["codec_name"], "h264")
        self.assertEqual(int(self.v_stream["width"]), 1920)
        self.assertEqual(int(self.v_stream["height"]), 1080)
        self.assertEqual(self.v_stream["pix_fmt"], "yuv420p")
        self.assertEqual(self.v_stream["r_frame_rate"], "30/1")
        self.assertEqual(int(self.v_stream["nb_frames"]), 108000)
        v_dur = float(self.v_stream["duration"])
        self.assertAlmostEqual(v_dur, 3600.0, delta=0.01)

        # Audio specs
        self.assertEqual(self.a_stream["codec_name"], "aac")
        self.assertEqual(int(self.a_stream["sample_rate"]), 48000)
        self.assertEqual(int(self.a_stream["channels"]), 2)
        a_dur = float(self.a_stream["duration"])
        self.assertAlmostEqual(a_dur, 3600.0, delta=2.0)

        # AV Seam Alignment
        av_seam_delta = abs(v_dur - a_dur)
        self.assertLessEqual(av_seam_delta, 0.05, f"AV sync mismatch {av_seam_delta:.4f}s exceeds 0.05s")

    def test_02_targeted_title_slates_subpixel_motion_and_no_freezes(self):
        """Stress-test all 4 Title Slate scenes for subpixel drift and ambient sweep."""
        eng = NFLDocumentaryNarrativeEngine()
        script = eng.build_super_bowl_li_script()
        title_scenes = [s for s in script.scenes if s.visual_type == "title_slate"][:4]
        self.assertEqual(len(title_scenes), 4, "Must test 4 Title Slate scenes")

        for scene in title_scenes:
            # 1. Run freezedetect with tight threshold (d=2.5s)
            start = scene.target_start_sec
            dur = min(scene.target_duration_sec, 60.0)
            cmd = [
                "ffmpeg", "-nostats", "-y",
                "-ss", str(start), "-t", str(dur),
                "-i", str(self.master_video),
                "-vf", "freezedetect=n=0.003:d=2.5",
                "-f", "null", "-",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            freeze_matches = re.findall(r"freeze_start:\s*([0-9.]+)", res.stderr or "")
            self.assertEqual(
                len(freeze_matches), 0,
                f"Freeze detected in {scene.cue_id} ({scene.title}) at {start}s-{start+dur}s: {freeze_matches}",
            )

            # 2. Empirically verify cumulative motion across 1.0 second window
            cap = cv2.VideoCapture(str(self.master_video))
            cap.set(cv2.CAP_PROP_POS_MSEC, int((start + 2.0) * 1000))
            ret, frame_start = cap.read()
            self.assertTrue(ret, f"Failed to read frame at {start + 2.0}s")

            diffs: List[float] = []
            prev_frame = frame_start
            frame_end = None
            for _ in range(30):  # 1 second of frames @ 30fps
                ret, curr_frame = cap.read()
                if not ret:
                    break
                diff = float(np.mean(cv2.absdiff(prev_frame, curr_frame)))
                diffs.append(diff)
                prev_frame = curr_frame
                frame_end = curr_frame
            cap.release()

            self.assertGreater(len(diffs), 20)
            avg_diff = np.mean(diffs)
            cumulative_diff = float(np.mean(cv2.absdiff(frame_start, frame_end)))

            self.assertGreater(
                cumulative_diff, 0.05,
                f"Static frame found in {scene.cue_id}! 1-second cumulative diff was {cumulative_diff:.4f}",
            )
            self.assertGreater(
                avg_diff, 0.02,
                f"Insufficient visual animation in {scene.cue_id}! Avg adjacent diff was {avg_diff:.4f}",
            )

    def test_03_targeted_title_slates_no_black_frames(self):
        """Stress-test all 4 Title Slate scenes for absence of black frames."""
        eng = NFLDocumentaryNarrativeEngine()
        script = eng.build_super_bowl_li_script()
        title_scenes = [s for s in script.scenes if s.visual_type == "title_slate"]

        for scene in title_scenes:
            start = scene.target_start_sec
            dur = min(scene.target_duration_sec, 60.0)
            cmd = [
                "ffmpeg", "-nostats", "-y",
                "-ss", str(start), "-t", str(dur),
                "-i", str(self.master_video),
                "-vf", "blackdetect=d=2.0:pic_th=0.98",
                "-f", "null", "-",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            black_matches = re.findall(r"black_start:([0-9.]+)", res.stderr or "")
            self.assertEqual(
                len(black_matches), 0,
                f"Black frame detected in {scene.cue_id} at {start}s: {black_matches}",
            )

    def test_04_full_timeline_audio_silencedetect(self):
        """Scan entire 3,600s audio track for silence intervals exceeding 3.0s threshold."""
        cmd = [
            "ffmpeg", "-nostats", "-y",
            "-vn",
            "-i", str(self.master_video),
            "-af", "silencedetect=noise=-50dB:d=3.0",
            "-f", "null", "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        silence_matches = re.findall(r"silence_duration:\s*([0-9.]+)", res.stderr or "")
        excessive_silences = [float(s) for s in silence_matches if float(s) > 3.0]
        self.assertEqual(
            len(excessive_silences), 0,
            f"Detected excessive silence intervals > 3.0s in master audio: {excessive_silences}",
        )

    def test_05_audio_speech_and_ducking_across_all_7_acts(self):
        """Empirically test voice presence in all 7 Acts and verify dynamic sidechain ducking."""
        act_sample_points = [
            (1, 10.0),    # Act 1 active narration
            (2, 490.0),   # Act 2 active narration
            (3, 1120.0),  # Act 3 active narration
            (4, 1630.0),  # Act 4 active narration
            (5, 2230.0),  # Act 5 active narration
            (6, 3010.0),  # Act 6 active narration
            (7, 3340.0),  # Act 7 active narration
        ]

        for act_idx, t_sec in act_sample_points:
            cmd = [
                "ffmpeg", "-nostats", "-y",
                "-ss", str(t_sec), "-t", "5.0",
                "-vn", "-i", str(self.master_video),
                "-af", "volumedetect",
                "-f", "null", "-",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            mean_vol_match = re.search(r"mean_volume:\s*([-0-9.]+)\s*dB", res.stderr or "")
            max_vol_match = re.search(r"max_volume:\s*([-0-9.]+)\s*dB", res.stderr or "")

            self.assertIsNotNone(mean_vol_match, f"Failed to parse mean volume for Act {act_idx}")
            self.assertIsNotNone(max_vol_match, f"Failed to parse max volume for Act {act_idx}")

            mean_vol = float(mean_vol_match.group(1))
            max_vol = float(max_vol_match.group(1))

            self.assertGreater(mean_vol, -22.0, f"Act {act_idx} volume too low ({mean_vol} dB)")
            self.assertGreater(max_vol, -10.0, f"Act {act_idx} peak volume too low ({max_vol} dB)")

        # Verify sidechain ducking dynamic contrast:
        # 10s-15s (voice active) vs 35s-40s (voice paused, pure BGM bed)
        res_active = subprocess.run(
            ["ffmpeg", "-nostats", "-y", "-ss", "10.0", "-t", "5.0", "-vn", "-i", str(self.master_video), "-af", "volumedetect", "-f", "null", "-"],
            capture_output=True, text=True,
        )
        res_bgm = subprocess.run(
            ["ffmpeg", "-nostats", "-y", "-ss", "35.0", "-t", "5.0", "-vn", "-i", str(self.master_video), "-af", "volumedetect", "-f", "null", "-"],
            capture_output=True, text=True,
        )
        mean_active = float(re.search(r"mean_volume:\s*([-0-9.]+)", res_active.stderr).group(1))
        mean_bgm = float(re.search(r"mean_volume:\s*([-0-9.]+)", res_bgm.stderr).group(1))
        max_active = float(re.search(r"max_volume:\s*([-0-9.]+)", res_active.stderr).group(1))
        max_bgm = float(re.search(r"max_volume:\s*([-0-9.]+)", res_bgm.stderr).group(1))

        # Peak of speech should be noticeably higher than pure ambient BGM
        peak_delta = max_active - max_bgm
        self.assertGreater(peak_delta, 5.0, f"Ducking dynamic contrast too low: peak delta = {peak_delta:.2f} dB")
        # Pure BGM must remain audible (not silence)
        self.assertGreater(mean_bgm, -35.0, f"BGM bed is muted during voice pause: {mean_bgm:.2f} dB")

    def test_06_broadcast_qc_report_authenticity_and_verification(self):
        """Validate output/qc_report.json authenticity against actual physical measurements."""
        with open(self.qc_report_path, "r", encoding="utf-8") as f:
            qc_data = json.load(f)

        self.assertTrue(qc_data["passed"])
        self.assertEqual(qc_data["overall_status"], "PASS")
        self.assertIn(qc_data["total_checks"], (12, 14))
        self.assertIn(qc_data["passed_checks"], (12, 14))
        self.assertEqual(qc_data["failed_checks"], 0)
        self.assertEqual(qc_data["warning_checks"], 0)

        # Cross-reference values
        self.assertEqual(qc_data["checks"]["duration_check"]["value"], 3600.022)
        self.assertEqual(qc_data["checks"]["video_resolution"]["value"], "1920x1080")
        self.assertEqual(qc_data["checks"]["video_codec"]["value"], "h264")
        self.assertEqual(qc_data["checks"]["video_framerate"]["value"], 30.0)
        self.assertEqual(qc_data["checks"]["video_pixel_format"]["value"], "yuv420p")
        self.assertEqual(qc_data["checks"]["audio_codec"]["value"], "aac")
        self.assertEqual(qc_data["checks"]["audio_sample_rate"]["value"], "48000 Hz")
        self.assertEqual(qc_data["checks"]["audio_channels"]["value"], "2 ch")

        # Zero-defect checks
        self.assertEqual(len(qc_data["black_segments"]), 0)
        self.assertEqual(len(qc_data["freeze_segments"]), 0)

        # Audio loudness
        lufs = qc_data["loudness_metrics"]["integrated_lufs"]
        tp = qc_data["loudness_metrics"]["true_peak_dbfs"]
        self.assertAlmostEqual(lufs, -16.57, places=1)
        self.assertAlmostEqual(tp, -2.21, places=1)
        self.assertGreaterEqual(lufs, -17.0)
        self.assertLessEqual(lufs, -15.0)
        self.assertLess(tp, -1.0)

    def test_07_c_drive_and_temp_storage_containment(self):
        """Verify absolute storage hygiene with zero media file leakage to C: drive."""
        temp_dirs = [
            r"C:\Users\Admin\AppData\Local\Temp",
            r"C:\Windows\Temp",
        ]
        if os.environ.get("TEMP", "").upper().startswith("C:"):
            temp_dirs.append(os.environ.get("TEMP"))

        leaked_media: List[str] = []
        media_patterns = ["*.mp4", "*.wav", "*.mp3", "*.aac", "*.flv", "*.mkv"]
        for tdir in set(temp_dirs):
            p = Path(tdir)
            if p.exists() and str(p).upper().startswith("C:"):
                for pat in media_patterns:
                    for f in p.glob(pat):
                        leaked_media.append(str(f))

        self.assertEqual(
            len(leaked_media), 0,
            f"Detected {len(leaked_media)} temporary media files leaked to C: drive: {leaked_media}",
        )

        # Check free disk space
        c_usage = shutil.disk_usage("C:")
        self.assertGreater(c_usage.free, 20 * (1024 ** 3), "C: drive free space below 20 GB safety threshold")

        # Verify all 13 chapter chunks exist in D: cache
        chunks = sorted(list(self.chunks_dir.glob("chunk_ch*.mp4")))
        self.assertEqual(len(chunks), 13, f"Expected 13 chapter chunks in cache, found {len(chunks)}")

    def test_08_chapter_chunk_reproducibility(self):
        """Verify that cached chapter chunks assemble losslessly in < 2.0s."""
        chunks = sorted(list(self.chunks_dir.glob("chunk_ch*.mp4")))
        self.assertGreaterEqual(len(chunks), 2)

        assembler = LosslessVideoAssembler(cache_dir=self.chunks_dir)
        temp_out = self.chunks_dir / "temp_repro_challenger_test.mp4"

        try:
            import time
            t0 = time.time()
            assembler.concatenate_chunks_lossless(chunks[:2], temp_out)
            elapsed = time.time() - t0
            self.assertLess(elapsed, 2.0, f"Lossless concat exceeded 2.0s limit: took {elapsed:.3f}s")
            self.assertTrue(temp_out.is_file())
        finally:
            temp_out.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
