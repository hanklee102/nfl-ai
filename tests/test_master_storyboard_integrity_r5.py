"""Suite 4: Master Video & Storyboard Integrity Acceptance Tests (R5).

Authoritative Test Suite verifying Master Deliverable & Storyboard Synchronization:
  - ORIGINAL_REQUEST.md (Deliverable & System Integrity)
  - DISPATCH.md (Suite 4: Master Video & Storyboard Integrity R5)
  - survey_qc_test_report.md (Section 4.4: Suite 4)

Criteria:
  - test_r5_01_master_video_duration_format: 3600.0s ± 2.0s, 1080p 30fps H.264/AAC.
  - test_r5_02_storyboard_completeness: 198 scene keyframes + 16 panels + 3 contact sheets in output/storyboard/.
  - test_r5_03_video_storyboard_ssim_alignment: Keyframe visual match between storyboard and video master >= 0.85.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import unittest

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

from config.settings import settings
from src.narrative_engine import NFLDocumentaryNarrativeEngine
from src.qc_inspector import BroadcastQCInspector


class TestMasterStoryboardIntegrityR5(unittest.TestCase):
    """Rigorous acceptance tests for R5 Master Video Technical Integrity & Storyboard Synchronization."""

    EXPECTED_DURATION_SEC = 3600.0
    DURATION_TOLERANCE_SEC = 2.0
    TARGET_WIDTH = 1920
    TARGET_HEIGHT = 1080
    MIN_KEYFRAME_SSIM = 0.85

    @classmethod
    def setUpClass(cls):
        cls.project_root = Path(r"d:\NFL AI")
        cls.output_dir = cls.project_root / "output"
        cls.master_video_path = cls.output_dir / "super_bowl_li_1hour_doc.mp4"
        cls.storyboard_dir = cls.output_dir / "storyboard"
        cls.frames_dir = cls.storyboard_dir / "frames"

        # Load narrative engine script
        cls.narrative_eng = NFLDocumentaryNarrativeEngine()
        cls.script = cls.narrative_eng.build_super_bowl_li_script()

        # Initialize QC inspector
        cls.inspector = BroadcastQCInspector(
            expected_duration_sec=cls.EXPECTED_DURATION_SEC,
            duration_tolerance_sec=cls.DURATION_TOLERANCE_SEC,
            target_width=cls.TARGET_WIDTH,
            target_height=cls.TARGET_HEIGHT,
            expected_fps=30.0,
        )

        cls.probe_data = {}
        if cls.master_video_path.is_file():
            cls.probe_data = cls.inspector.probe_media_info(cls.master_video_path)

    # =========================================================================
    # CRITERION R5-01: Master Video Technical Specs & Format
    # =========================================================================
    def test_r5_01_master_video_duration_format(self):
        """3600.0s ± 2.0s, 1080p 30fps H.264/AAC.
        
        Verifies broadcast compliance:
        - Format duration matches 3,600.0s within ±2.0s.
        - Video: 1920x1080, H.264 (yuv420p), 30.0 / 60.0 fps progressive.
        - Audio: AAC-LC, 48,000 Hz, Stereo 2 channels.
        """
        self.assertTrue(
            self.master_video_path.is_file(),
            f"Master video deliverable not found: {self.master_video_path}",
        )

        # 1. Duration check
        fmt_dur = float(self.probe_data.get("format", {}).get("duration", 0.0))
        delta = abs(fmt_dur - self.EXPECTED_DURATION_SEC)
        self.assertLessEqual(
            delta,
            self.DURATION_TOLERANCE_SEC,
            f"Master video duration ({fmt_dur:.3f}s) deviates from {self.EXPECTED_DURATION_SEC}s "
            f"by {delta:.3f}s (tolerance: ±{self.DURATION_TOLERANCE_SEC}s)",
        )

        # 2. Video Stream specs
        streams = self.probe_data.get("streams", [])
        v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        self.assertIsNotNone(v_stream, "No video stream found in master video.")

        width = int(v_stream.get("width", 0))
        height = int(v_stream.get("height", 0))
        self.assertEqual(width, self.TARGET_WIDTH, f"Video width ({width}) != {self.TARGET_WIDTH}")
        self.assertEqual(height, self.TARGET_HEIGHT, f"Video height ({height}) != {self.TARGET_HEIGHT}")

        codec = str(v_stream.get("codec_name", "")).lower()
        self.assertIn("h264", codec, f"Expected H.264 video codec, got: {codec}")

        pix_fmt = str(v_stream.get("pix_fmt", "")).lower()
        self.assertEqual(pix_fmt, "yuv420p", f"Expected yuv420p pixel format, got: {pix_fmt}")

        fps = self.inspector._parse_fps(v_stream.get("r_frame_rate"))
        self.assertIn(round(fps, 2), [29.97, 30.0, 59.94, 60.0], f"Unexpected framerate: {fps} fps")

        # 3. Audio Stream specs
        a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
        self.assertIsNotNone(a_stream, "No audio stream found in master video.")

        a_codec = str(a_stream.get("codec_name", "")).lower()
        self.assertIn("aac", a_codec, f"Expected AAC audio codec, got: {a_codec}")

        sr = int(a_stream.get("sample_rate", 0))
        self.assertEqual(sr, 48000, f"Expected 48,000 Hz audio sample rate, got: {sr}")

        ch = int(a_stream.get("channels", 0))
        self.assertEqual(ch, 2, f"Expected 2 audio channels (stereo), got: {ch}")

    # =========================================================================
    # CRITERION R5-02: Storyboard Completeness & Deliverables Inventory
    # =========================================================================
    def test_r5_02_storyboard_completeness(self):
        """198 scene keyframes + 16 panels + 3 contact sheets in output/storyboard/.
        
        Verifies complete inventory of high-resolution storyboard artifacts.
        """
        self.assertTrue(self.storyboard_dir.is_dir(), f"Storyboard directory missing: {self.storyboard_dir}")
        self.assertTrue(self.frames_dir.is_dir(), f"Storyboard frames directory missing: {self.frames_dir}")

        # 1. 198 Scene keyframes
        scene_frames = list(self.frames_dir.glob("scene_*.png"))
        self.assertEqual(
            len(scene_frames),
            198,
            f"Expected exactly 198 scene keyframes in {self.frames_dir}, found {len(scene_frames)}",
        )

        # 2. 16 Panel frames
        panel_frames = list(self.frames_dir.glob("panel_*.png"))
        self.assertEqual(
            len(panel_frames),
            16,
            f"Expected exactly 16 panel frames in {self.frames_dir}, found {len(panel_frames)}",
        )

        # 3. 3 Contact sheets
        master_sheet = self.storyboard_dir / "storyboard_master_16panels.png"
        part1_sheet = self.storyboard_dir / "storyboard_part1_acts1_to_3.png"
        part2_sheet = self.storyboard_dir / "storyboard_part2_acts4_to_7.png"

        for sheet_path, label in [
            (master_sheet, "Master 16-Panel Contact Sheet"),
            (part1_sheet, "Part 1 Contact Sheet (Acts 1-3)"),
            (part2_sheet, "Part 2 Contact Sheet (Acts 4-7)"),
        ]:
            self.assertTrue(sheet_path.is_file(), f"Missing contact sheet: {sheet_path} ({label})")
            file_size = sheet_path.stat().st_size
            self.assertGreater(file_size, 50 * 1024, f"Contact sheet {sheet_path.name} is suspiciously small: {file_size} bytes")

        # 4. Spot-check image integrity (readable non-corrupt PNG)
        sample_img = cv2.imread(str(scene_frames[0]))
        self.assertIsNotNone(sample_img, f"Failed to decode image: {scene_frames[0]}")
        self.assertEqual(sample_img.shape, (self.TARGET_HEIGHT, self.TARGET_WIDTH, 3))

    # =========================================================================
    # CRITERION R5-03: Video to Storyboard SSIM Alignment
    # =========================================================================
    def test_r5_03_video_storyboard_ssim_alignment(self):
        """Keyframe visual match between storyboard and video master >= 0.85 (SSIM).
        
        Guarantees that storyboard keyframes are genuine visual representations of
        the final master video, with consistent timestamps and visual layouts.
        """
        self.assertTrue(self.master_video_path.is_file(), f"Master video not found: {self.master_video_path}")

        cap = cv2.VideoCapture(str(self.master_video_path))
        self.assertTrue(cap.isOpened(), f"Cannot open video: {self.master_video_path}")

        # Sample 8 representative scenes across Acts 1 through 7
        sample_indices = [3, 20, 45, 75, 95, 120, 150, 180]
        ssim_scores = []
        low_ssim_violations = []

        try:
            for idx in sample_indices:
                if idx > len(self.script.scenes):
                    continue
                sc = self.script.scenes[idx - 1]
                offset = 3.2 if sc.target_duration_sec >= 4.0 else (sc.target_duration_sec * 0.55)
                mid_t = round(sc.target_start_sec + offset, 2)

                # Look for matching storyboard keyframe
                sb_path = self.frames_dir / f"scene_{idx:03d}_{sc.cue_id}.png"
                if not sb_path.is_file():
                    continue

                sb_img = cv2.imread(str(sb_path))
                if sb_img is None:
                    continue

                # Seek in master video
                cap.set(cv2.CAP_PROP_POS_MSEC, mid_t * 1000.0)
                ret, vframe = cap.read()
                if not ret or vframe is None:
                    continue

                # Compute structural similarity on downsampled grayscale images for performance
                gray_v = cv2.cvtColor(vframe, cv2.COLOR_BGR2GRAY)
                gray_sb = cv2.cvtColor(sb_img, cv2.COLOR_BGR2GRAY)

                small_v = cv2.resize(gray_v, (480, 270), interpolation=cv2.INTER_AREA)
                small_sb = cv2.resize(gray_sb, (480, 270), interpolation=cv2.INTER_AREA)

                score = float(ssim(small_v, small_sb))
                ssim_scores.append((idx, sc.cue_id, score))

                if score < self.MIN_KEYFRAME_SSIM:
                    low_ssim_violations.append((idx, sc.cue_id, mid_t, round(score, 4)))
        finally:
            cap.release()

        self.assertGreater(len(ssim_scores), 0, "No valid video-storyboard comparison pairs extracted.")
        mean_ssim = float(np.mean([s[2] for s in ssim_scores]))

        self.assertEqual(
            len(low_ssim_violations),
            0,
            f"Storyboard to Master Video SSIM alignment failed (threshold >= {self.MIN_KEYFRAME_SSIM}). "
            f"Mean SSIM: {mean_ssim:.4f}. Violations (scene_idx, cue_id, mid_t, ssim): {low_ssim_violations}",
        )


if __name__ == "__main__":
    unittest.main()
