"""Empirical Adversarial Challenge Suite: Milestone M5 Master Video & Stream Integrity.

Author: Challenger 1 (Milestone M5 - Master Video Container & Stream Adversarial Challenger)
Target: D:\\NFL AI\\output\\super_bowl_li_1hour_doc.mp4
Storyboard: D:\\NFL AI\\output\\storyboard\\

Scope:
1. Container & Video Stream Integrity:
   - Duration (3600.0s ± 2.0s)
   - Frame count (108,000 ± 60 frames)
   - Strict CFR 30.0 fps progressive
   - Video Bitrate > 5.0 Mbps
2. Glitch & Continuity Stress Test:
   - Black frame detection (> 2.0s, > 60 frames)
   - Freeze frame detection (> 3.0s, > 90 frames)
   - Audio silence detection (RMS < -50 dBFS, duration > 1.0s)
3. Storyboard Synchronization & Visual Alignment:
   - Manifest JSON schema & 100% asset existence
   - Multi-chapter SSIM alignment across all 13 chapters (target SSIM >= 0.85)
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


class TestMasterVideoContainerStreamAdversarial(unittest.TestCase):
    """Adversarial challenge for container, stream, continuity, and storyboard sync."""

    MASTER_VIDEO = Path(r"D:\NFL AI\output\super_bowl_li_1hour_doc.mp4")
    STORYBOARD_DIR = Path(r"D:\NFL AI\output\storyboard")
    MANIFEST_PATH = STORYBOARD_DIR / "storyboard_manifest.json"

    EXPECTED_DURATION = 3600.0
    DURATION_TOLERANCE = 2.0
    EXPECTED_FRAMES = 108000
    FRAME_TOLERANCE = 60
    MIN_VIDEO_BITRATE_BPS = 5_000_000  # 5.0 Mbps

    @classmethod
    def setUpClass(cls):
        assert cls.MASTER_VIDEO.is_file(), f"Master video deliverable not found: {cls.MASTER_VIDEO}"
        assert cls.MANIFEST_PATH.is_file(), f"Storyboard manifest not found: {cls.MANIFEST_PATH}"

        # Run ffprobe to get complete container metadata
        cmd = [
            "ffprobe", "-v", "error",
            "-show_format", "-show_streams",
            "-of", "json",
            str(cls.MASTER_VIDEO),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        cls.probe_data = json.loads(res.stdout)

        cls.v_stream = next((s for s in cls.probe_data["streams"] if s.get("codec_type") == "video"), None)
        cls.a_stream = next((s for s in cls.probe_data["streams"] if s.get("codec_type") == "audio"), None)
        cls.fmt = cls.probe_data["format"]

        assert cls.v_stream is not None, "Missing video stream in master video"
        assert cls.a_stream is not None, "Missing audio stream in master video"

    # =========================================================================
    # 1. Container & Video Stream Integrity
    # =========================================================================

    def test_01_container_duration_broadcast_standard(self):
        """Assert exact duration: 3600.0s ± 2.0s."""
        dur = float(self.fmt.get("duration", 0.0))
        delta = abs(dur - self.EXPECTED_DURATION)
        print(f"\n[CONTAINER] Measured Duration: {dur:.6f}s (Delta: {delta:+.6f}s)")
        self.assertLessEqual(
            delta,
            self.DURATION_TOLERANCE,
            f"Container duration ({dur:.3f}s) outside tolerance ({self.EXPECTED_DURATION} ± {self.DURATION_TOLERANCE}s)",
        )

    def test_02_video_frame_count_exactness(self):
        """Assert frame count is 108,000 ± 60 frames."""
        nb_frames = int(self.v_stream.get("nb_frames", 0))
        delta_frames = abs(nb_frames - self.EXPECTED_FRAMES)
        print(f"[STREAM] Measured Frame Count: {nb_frames} frames (Delta: {delta_frames:+d} frames)")
        self.assertLessEqual(
            delta_frames,
            self.FRAME_TOLERANCE,
            f"Frame count ({nb_frames}) outside tolerance ({self.EXPECTED_FRAMES} ± {self.FRAME_TOLERANCE})",
        )

    def test_03_strict_cfr_30fps_progressive(self):
        """Assert strict Constant Frame Rate (CFR) 30.0 fps progressive."""
        r_fps = self.v_stream.get("r_frame_rate", "")
        avg_fps = self.v_stream.get("avg_frame_rate", "")
        field_order = self.v_stream.get("field_order", "")

        print(f"[STREAM] r_frame_rate: {r_fps}, avg_frame_rate: {avg_fps}, field_order: {field_order}")
        self.assertEqual(r_fps, "30/1", f"Expected r_frame_rate '30/1', got: {r_fps}")
        self.assertEqual(avg_fps, "30/1", f"Expected avg_frame_rate '30/1', got: {avg_fps}")
        self.assertEqual(field_order, "progressive", f"Expected progressive field order, got: {field_order}")

    def test_04_video_bitrate_exceeds_threshold(self):
        """Assert video bitrate > 5.0 Mbps."""
        v_bitrate = int(self.v_stream.get("bit_rate", 0))
        bitrate_mbps = v_bitrate / 1_000_000.0
        print(f"[STREAM] Video Bitrate: {v_bitrate:,} bps ({bitrate_mbps:.3f} Mbps)")
        self.assertGreater(
            v_bitrate,
            self.MIN_VIDEO_BITRATE_BPS,
            f"Video bitrate ({bitrate_mbps:.2f} Mbps) below required 5.0 Mbps",
        )

    def test_05_audio_video_sync_seam_alignment(self):
        """Assert AV sync seam duration delta <= 0.05s."""
        v_dur = float(self.v_stream.get("duration", 0.0))
        a_dur = float(self.a_stream.get("duration", 0.0))
        seam_delta = abs(v_dur - a_dur)
        print(f"[SYNC] Video Dur: {v_dur:.6f}s, Audio Dur: {a_dur:.6f}s, Seam Delta: {seam_delta:.6f}s")
        self.assertLessEqual(
            seam_delta,
            0.05,
            f"AV duration mismatch {seam_delta:.4f}s exceeds 0.05s broadcast sync seam limit",
        )

    # =========================================================================
    # 2. Glitch & Continuity Stress Test
    # =========================================================================

    def test_06_audio_silence_detection_full_file(self):
        """Assert 0 silence gaps (RMS < -50 dBFS, duration > 1.0s) across full 3,600s."""
        cmd = [
            "ffmpeg", "-vn", "-i", str(self.MASTER_VIDEO),
            "-af", "silencedetect=noise=-50dB:d=1.0",
            "-f", "null", "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        silence_events = [line for line in res.stderr.splitlines() if "silence_start" in line]
        print(f"\n[CONTINUITY] Audio Silence Events Detected: {len(silence_events)}")
        self.assertEqual(
            len(silence_events),
            0,
            f"Audio silence detected in master deliverable: {silence_events[:5]}",
        )

    def test_07_black_frames_stress_sample(self):
        """Sample video across all 13 chapters and test for black frames > 2.0s (> 60 frames)."""
        cap = cv2.VideoCapture(str(self.MASTER_VIDEO))
        self.assertTrue(cap.isOpened(), "Could not open video with OpenCV")

        # 26 sampled test points (2 points per chapter, including early and late segments)
        sample_timestamps = [
            5.0, 90.0,      # Ch 1
            220.0, 410.0,   # Ch 2
            520.0, 680.0,   # Ch 3
            760.0, 1020.0,  # Ch 4
            1150.0, 1280.0, # Ch 5
            1350.0, 1580.0, # Ch 6
            1650.0, 1880.0, # Ch 7
            1950.0, 2180.0, # Ch 8
            2250.0, 2410.0, # Ch 9
            2490.0, 2690.0, # Ch 10
            2760.0, 2960.0, # Ch 11
            3030.0, 3290.0, # Ch 12
            3360.0, 3570.0, # Ch 13
        ]

        black_violations = []
        try:
            for t in sample_timestamps:
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                consecutive_black = 0
                max_consecutive_black = 0

                # Read 75 consecutive frames (2.5 seconds at 30 fps)
                for _ in range(75):
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    # Mean luminance across frame
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    mean_luma = float(np.mean(gray))
                    if mean_luma < 5.0:
                        consecutive_black += 1
                        max_consecutive_black = max(max_consecutive_black, consecutive_black)
                    else:
                        consecutive_black = 0

                # > 2.0s = > 60 consecutive frames
                if max_consecutive_black > 60:
                    black_violations.append((t, max_consecutive_black))
        finally:
            cap.release()

        print(f"[CONTINUITY] Black frame violations (> 60 frames): {len(black_violations)}")
        self.assertEqual(
            len(black_violations),
            0,
            f"Black frame glitch detected (> 2.0s): {black_violations}",
        )

    def test_08_freeze_frames_stress_sample(self):
        """Sample video across all 13 chapter transitions and test for frozen frames > 3.0s (> 90 frames)."""
        cap = cv2.VideoCapture(str(self.MASTER_VIDEO))
        self.assertTrue(cap.isOpened(), "Could not open video with OpenCV")

        # 13 chapter start points + midpoints
        sample_timestamps = [
            10.0, 185.0, 480.0, 720.0, 1110.0, 1320.0,
            1620.0, 1920.0, 2220.0, 2460.0, 2730.0, 3000.0, 3330.0
        ]

        freeze_violations = []
        try:
            for t in sample_timestamps:
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                prev_gray = None
                consecutive_freeze = 0
                max_consecutive_freeze = 0

                # Read 100 consecutive frames (3.33 seconds at 30 fps)
                for _ in range(100):
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180))
                    if prev_gray is not None:
                        diff = float(np.mean(np.abs(small.astype(np.float32) - prev_gray.astype(np.float32))))
                        # If frame difference is virtually zero (exact identical freeze)
                        if diff < 0.05:
                            consecutive_freeze += 1
                            max_consecutive_freeze = max(max_consecutive_freeze, consecutive_freeze)
                        else:
                            consecutive_freeze = 0
                    prev_gray = small

                # > 3.0s = > 90 consecutive frozen frames
                if max_consecutive_freeze > 90:
                    freeze_violations.append((t, max_consecutive_freeze))
        finally:
            cap.release()

        print(f"[CONTINUITY] Freeze frame violations (> 90 frames): {len(freeze_violations)}")
        self.assertEqual(
            len(freeze_violations),
            0,
            f"Freeze frame glitch detected (> 3.0s): {freeze_violations}",
        )

    # =========================================================================
    # 3. Storyboard Synchronization & Visual Alignment
    # =========================================================================

    def test_09_storyboard_manifest_schema_and_file_existence(self):
        """Assert manifest JSON schema and 100% existence of all referenced files."""
        data = json.loads(self.MANIFEST_PATH.read_text(encoding="utf-8"))

        self.assertEqual(data.get("total_scenes"), 198, "Expected 198 total scenes")
        self.assertEqual(data.get("total_panels"), 16, "Expected 16 total panels")
        self.assertEqual(len(data.get("contact_sheets", [])), 3, "Expected 3 contact sheets")

        scenes = data.get("scenes", [])
        panels = data.get("panels", [])
        contact_sheets = data.get("contact_sheets", [])

        self.assertEqual(len(scenes), 198)
        self.assertEqual(len(panels), 16)

        missing_files = []
        # Check contact sheets
        for cs in contact_sheets:
            f = self.STORYBOARD_DIR / cs
            if not f.is_file() or f.stat().st_size < 100_000:
                missing_files.append(str(f))

        # Check scenes
        for sc in scenes:
            fn = sc["filename"]
            f1 = self.STORYBOARD_DIR / "scenes" / fn
            f2 = self.STORYBOARD_DIR / "frames" / fn
            if not f1.is_file() or f1.stat().st_size == 0:
                missing_files.append(str(f1))
            if not f2.is_file() or f2.stat().st_size == 0:
                missing_files.append(str(f2))

        # Check panels
        for p in panels:
            fn = p["filename"]
            f1 = self.STORYBOARD_DIR / "acts" / fn
            f2 = self.STORYBOARD_DIR / "frames" / fn
            if not f1.is_file() or f1.stat().st_size == 0:
                missing_files.append(str(f1))
            if not f2.is_file() or f2.stat().st_size == 0:
                missing_files.append(str(f2))

        print(f"\n[STORYBOARD] Manifest integrity check: {len(scenes)} scenes, {len(panels)} panels, {len(contact_sheets)} sheets")
        print(f"[STORYBOARD] Missing or zero-byte files: {len(missing_files)}")
        self.assertEqual(len(missing_files), 0, f"Missing storyboard files: {missing_files[:10]}")

    def test_10_extended_multi_chapter_ssim_alignment(self):
        """Stress-test SSIM alignment across 39 scenes (3 scenes per chapter in all 13 chapters)."""
        data = json.loads(self.MANIFEST_PATH.read_text(encoding="utf-8"))
        scenes = data.get("scenes", [])

        # Group scenes by chapter
        by_chapter: dict[int, list[dict]] = {}
        for sc in scenes:
            ch = sc.get("chapter", 1)
            by_chapter.setdefault(ch, []).append(sc)

        # Select 3 scenes per chapter: first, middle, last
        sampled_scenes = []
        for ch, sc_list in sorted(by_chapter.items()):
            n = len(sc_list)
            indices = [0, n // 2, n - 1]
            for idx in indices:
                sampled_scenes.append(sc_list[idx])

        print(f"\n[SSIM] Testing SSIM alignment on {len(sampled_scenes)} scenes across 13 chapters...")

        cap = cv2.VideoCapture(str(self.MASTER_VIDEO))
        self.assertTrue(cap.isOpened(), "Could not open video with OpenCV")

        ssim_records = []
        low_ssim_violations = []

        try:
            for sc in sampled_scenes:
                idx = sc["index"]
                cue_id = sc["cue_id"]
                fn = sc["filename"]
                t = float(sc["keyframe_timestamp_sec"])

                sb_path = self.STORYBOARD_DIR / "frames" / fn
                if not sb_path.is_file():
                    continue

                sb_img = cv2.imread(str(sb_path))
                if sb_img is None:
                    continue

                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                ret, vframe = cap.read()
                if not ret or vframe is None:
                    continue

                gray_v = cv2.cvtColor(vframe, cv2.COLOR_BGR2GRAY)
                gray_sb = cv2.cvtColor(sb_img, cv2.COLOR_BGR2GRAY)

                small_v = cv2.resize(gray_v, (480, 270), interpolation=cv2.INTER_AREA)
                small_sb = cv2.resize(gray_sb, (480, 270), interpolation=cv2.INTER_AREA)

                score = float(ssim(small_v, small_sb))
                ssim_records.append((idx, cue_id, t, score))

                if score < 0.85:
                    low_ssim_violations.append((idx, cue_id, t, round(score, 4)))
        finally:
            cap.release()

        scores = [r[3] for r in ssim_records]
        mean_score = float(np.mean(scores))
        min_score = float(np.min(scores))
        max_score = float(np.max(scores))

        print(f"[SSIM] Sampled {len(ssim_records)} pairs: Mean SSIM = {mean_score:.4f}, Min = {min_score:.4f}, Max = {max_score:.4f}")
        print(f"[SSIM] Violations (SSIM < 0.85): {len(low_ssim_violations)}")

        self.assertGreaterEqual(mean_score, 0.90, f"Mean SSIM ({mean_score:.4f}) should exceed 0.90")
        self.assertEqual(
            len(low_ssim_violations),
            0,
            f"Scenes failed SSIM alignment threshold (>= 0.85): {low_ssim_violations}",
        )


if __name__ == "__main__":
    unittest.main()
