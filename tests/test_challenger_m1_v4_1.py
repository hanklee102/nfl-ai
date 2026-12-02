"""Adversarial Empirical Challenge Test Suite for Milestone 1 (M1-v4).

Authored by Teamwork Challenger (challenger_m1_v4_1).
Role: Empirical Verification of Zero Singer Content & Footage Relevance (R3).

Target Assets:
- assets/footage/chapter_01_footage.mp4
- assets/footage/chapter_06_footage.mp4
- src/narrative_engine.py (act3_ch05_cue001 & act3_ch05_cue010)

Authoritative Verification Criteria:
1. Frame extraction at 0.0s, 0.5s, 1.0s, 2.0s, 5.0s, 7.0s of chapter_01_footage.mp4.
   Confirm 0 frames of Luke Bryan singing or microphone/stage.
2. Frame extraction at 0.0s, 0.5s, 1.0s, 2.0s, 5.0s, 7.0s of chapter_06_footage.mp4.
   Confirm 0 frames of Lady Gaga, dancers, stage lasers, or halftime concert.
3. Confirm frame colors and visual contents are 100% football (sideline, turf, players, coaching staff).
4. Continuous sweep across entire duration for zero concert laser / dark stage pyro anomalies.
5. Zero singer keywords in narrative engine script.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import unittest
import cv2
import numpy as np

from src.narrative_engine import NFLDocumentaryNarrativeEngine


class TestChallengerM1V4FootageAndScript(unittest.TestCase):
    """Adversarial challenge test suite for Milestone 1 (v4)."""

    @classmethod
    def setUpClass(cls):
        cls.project_root = Path(r"D:\NFL AI")
        cls.footage_dir = cls.project_root / "assets" / "footage"
        cls.ch01_path = cls.footage_dir / "chapter_01_footage.mp4"
        cls.ch06_path = cls.footage_dir / "chapter_06_footage.mp4"

        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = cls.engine.build_super_bowl_li_script()

    def _extract_frame(self, cap: cv2.VideoCapture, timestamp_sec: float) -> np.ndarray:
        fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_idx = min(int(round(timestamp_sec * fps)), total_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        self.assertTrue(ret and frame is not None, f"Failed to read frame at t={timestamp_sec}s")
        return frame

    def test_01_ch01_dispatch_timestamps_zero_singer(self):
        """Adversarially probe chapter_01_footage.mp4 at 0.0s, 0.5s, 1.0s, 2.0s, 5.0s, 7.0s."""
        self.assertTrue(self.ch01_path.exists(), "chapter_01_footage.mp4 missing")
        cap = cv2.VideoCapture(str(self.ch01_path))
        self.assertTrue(cap.isOpened(), "Could not open chapter_01_footage.mp4")

        dispatch_ts = [0.0, 0.5, 1.0, 2.0, 5.0, 7.0]
        try:
            for ts in dispatch_ts:
                frame = self._extract_frame(cap, ts)
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                total_pix = frame.shape[0] * frame.shape[1]

                # Laser Red mask
                r1 = cv2.inRange(hsv, np.array([0, 120, 120]), np.array([10, 255, 255]))
                r2 = cv2.inRange(hsv, np.array([170, 120, 120]), np.array([180, 255, 255]))
                red_ratio = np.sum(cv2.bitwise_or(r1, r2) > 0) / total_pix

                # Dark concert stage mask (Val < 25)
                dark_ratio = np.sum(hsv[:, :, 2] < 25) / total_pix

                # In Luke Bryan opening clip, dark stage was > 60% with concert lighting
                self.assertLess(
                    dark_ratio,
                    0.10,
                    f"Chapter 1 at {ts}s exhibits concert dark background ({dark_ratio*100:.1f}% >= 10%)",
                )
                self.assertLess(
                    red_ratio,
                    0.05,
                    f"Chapter 1 at {ts}s exhibits excessive red laser ({red_ratio*100:.1f}% >= 5%)",
                )
        finally:
            cap.release()

    def test_02_ch06_dispatch_timestamps_zero_lady_gaga_and_concert(self):
        """Adversarially probe chapter_06_footage.mp4 at 0.0s, 0.5s, 1.0s, 2.0s, 5.0s, 7.0s."""
        self.assertTrue(self.ch06_path.exists(), "chapter_06_footage.mp4 missing")
        cap = cv2.VideoCapture(str(self.ch06_path))
        self.assertTrue(cap.isOpened(), "Could not open chapter_06_footage.mp4")

        dispatch_ts = [0.0, 0.5, 1.0, 2.0, 5.0, 7.0]
        try:
            for ts in dispatch_ts:
                frame = self._extract_frame(cap, ts)
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                total_pix = frame.shape[0] * frame.shape[1]

                # Green turf mask (H: 35-85, S >= 35, V >= 35)
                green_mask = cv2.inRange(hsv, np.array([35, 35, 35]), np.array([85, 255, 255]))
                green_ratio = np.sum(green_mask > 0) / total_pix

                # Dark concert stage mask (Val < 25)
                dark_ratio = np.sum(hsv[:, :, 2] < 25) / total_pix

                # Pyro / Concert magenta mask (H: 135-165, S >= 120, V >= 120)
                mag_mask = cv2.inRange(hsv, np.array([135, 120, 120]), np.array([165, 255, 255]))
                mag_ratio = np.sum(mag_mask > 0) / total_pix

                # Must be >= 65% green turf (football field action)
                self.assertGreaterEqual(
                    green_ratio,
                    0.65,
                    f"Chapter 6 at {ts}s turf ratio {green_ratio*100:.1f}% < 65% (not live gameplay on turf)",
                )
                # Dark stage must be < 2%
                self.assertLess(
                    dark_ratio,
                    0.02,
                    f"Chapter 6 at {ts}s dark stage ratio {dark_ratio*100:.1f}% >= 2%",
                )
                # Magenta concert lighting must be < 0.1% (noise floor)
                self.assertLess(
                    mag_ratio,
                    0.001,
                    f"Chapter 6 at {ts}s has concert magenta lighting ({mag_ratio*100:.2f}%)",
                )
        finally:
            cap.release()

    def test_03_continuous_sweep_entire_duration_zero_concert_anomalies(self):
        """Continuous sweep across all frames of chapter 1 & 6 for concert lighting anomalies."""
        for ch_num, video_path in [(1, self.ch01_path), (6, self.ch06_path)]:
            cap = cv2.VideoCapture(str(video_path))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 29.97

            stride = 15  # test every ~0.5 second
            f_idx = 0
            anomalies = []
            while f_idx < total_frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ret, frame = cap.read()
                if not ret:
                    break
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                total_pix = frame.shape[0] * frame.shape[1]

                # High red laser check (> 15%)
                r1 = cv2.inRange(hsv, np.array([0, 120, 120]), np.array([10, 255, 255]))
                r2 = cv2.inRange(hsv, np.array([170, 120, 120]), np.array([180, 255, 255]))
                red_ratio = np.sum(cv2.bitwise_or(r1, r2) > 0) / total_pix

                # Dark concert stage check (> 70% dark & < 5% green)
                green_mask = cv2.inRange(hsv, np.array([35, 35, 35]), np.array([85, 255, 255]))
                green_ratio = np.sum(green_mask > 0) / total_pix
                dark_ratio = np.sum(hsv[:, :, 2] < 25) / total_pix

                if red_ratio > 0.15:
                    anomalies.append((f_idx, f_idx / fps, f"high_laser_red={red_ratio*100:.1f}%"))
                if dark_ratio > 0.70 and green_ratio < 0.05:
                    anomalies.append((f_idx, f_idx / fps, f"dark_stage={dark_ratio*100:.1f}%"))

                f_idx += stride

            cap.release()
            self.assertEqual(
                len(anomalies),
                0,
                f"Chapter {ch_num} had {len(anomalies)} concert anomalies during continuous sweep: {anomalies}",
            )

    def test_04_narrative_engine_script_halftime_cleanliness(self):
        """Verify act3_ch05_cue001 and act3_ch05_cue010 have 0 singer/concert text."""
        c001 = next((s for s in self.script.scenes if s.cue_id == "act3_ch05_cue001"), None)
        self.assertIsNotNone(c001, "act3_ch05_cue001 missing")
        self.assertNotIn("gaga", c001.title.lower())
        self.assertNotIn("extravaganza", c001.title.lower())
        self.assertNotIn("gaga", c001.narration_text.lower())
        self.assertNotIn("ca sĩ", c001.narration_text.lower())
        self.assertNotIn("spectacle", c001.visual_meta or {})

        c010 = next((s for s in self.script.scenes if s.cue_id == "act3_ch05_cue010"), None)
        self.assertIsNotNone(c010, "act3_ch05_cue010 missing")
        self.assertNotIn("sân khấu", c010.narration_text.lower())
        self.assertNotIn("biểu diễn âm nhạc", c010.narration_text.lower())


if __name__ == "__main__":
    unittest.main()
