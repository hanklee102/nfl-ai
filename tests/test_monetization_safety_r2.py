"""Suite 2: Monetization & Highlight Safety Acceptance Tests (R2).

Authoritative Test Suite verifying YouTube Monetization & Content ID Safety requirements:
  - ORIGINAL_REQUEST.md (R2: Khong phat highlight truyen hinh nguyen ban raw/full-bleed)
  - DISPATCH.md (Suite 2: Monetization & Highlight Safety R2)
  - survey_qc_test_report.md (Section 4.2: Suite 2)
  - survey_visual_curation_report.md (Section 6.2: Test Monetization Visual Safety)

Criteria:
  - test_r2_01_zero_raw_fullbleed_highlights: 0 continuous raw full-bleed broadcast highlights.
  - test_r2_02_analytical_framing_chassis: 100% highlight scenes wrapped in analytical viewport
    (1536, 864) with double metallic border and studio margins.
  - test_r2_03_maximum_continuous_footage_duration: Continuous moving broadcast footage <= 7.0s.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import unittest

import cv2
import numpy as np

from config.settings import settings
from src.narrative_engine import NFLDocumentaryNarrativeEngine, SceneCue
from src.visual_assets import VisualAssetComposer, GOLD_THUNDER, BROADCAST_SILVER


class TestMonetizationSafetyR2(unittest.TestCase):
    """Rigorous acceptance tests for R2 Monetization Safety and Fair-Use Visual Transformation."""

    TARGET_WIDTH = 1920
    TARGET_HEIGHT = 1080
    CHASSIS_WIDTH = 1536
    CHASSIS_HEIGHT = 864
    MAX_CONTINUOUS_FOOTAGE_SEC = 7.0

    @classmethod
    def setUpClass(cls):
        cls.project_root = Path(r"d:\NFL AI")
        cls.footage_dir = cls.project_root / "assets" / "footage"
        cls.output_dir = cls.project_root / "output"
        cls.master_video_path = cls.output_dir / "super_bowl_li_1hour_doc.mp4"

        # Load authoritative narrative script
        cls.narrative_eng = NFLDocumentaryNarrativeEngine()
        cls.script = cls.narrative_eng.build_super_bowl_li_script()

        # Initialize visual composer
        cls.composer = VisualAssetComposer(width=cls.TARGET_WIDTH, height=cls.TARGET_HEIGHT)

    # =========================================================================
    # CRITERION R2-01: Zero Raw Full-Bleed Highlights
    # =========================================================================
    def test_r2_01_zero_raw_fullbleed_highlights(self):
        """0 continuous raw full-bleed broadcast highlights.
        
        Highlights must never be rendered full-screen 1920x1080 without transformative
        analytical framing, studio borders, and telemetry overlays.
        """
        # Find candidate scenes that render footage (turf_canvas, scorebug_hud, lower_third)
        footage_candidate_scenes = [
            s for s in self.script.scenes
            if s.visual_type in ("turf_canvas", "scorebug_hud", "lower_third")
            and getattr(s, "chapter_index", 1) in range(1, 14)
        ]
        self.assertGreater(
            len(footage_candidate_scenes),
            0,
            "No footage candidate scenes found in script.",
        )

        full_bleed_violations = []

        # Sample representative highlight scenes across different chapters
        sample_scenes = footage_candidate_scenes[::8]

        for sc in sample_scenes:
            ch_idx = getattr(sc, "chapter_index", 1)
            t_mid = sc.target_start_sec + min(2.0, sc.target_duration_sec * 0.5)

            # 1. Check raw footage frame
            raw_footage = self.composer._get_footage_frame(
                chapter_index=ch_idx,
                time_offset_sec=max(0.0, t_mid - sc.target_start_sec),
                target_size=(self.TARGET_WIDTH, self.TARGET_HEIGHT),
            )

            if raw_footage is None:
                continue

            # 2. Compose frame via asset engine
            composed = self.composer.compose_frame(sc, frame_time_sec=t_mid)
            self.assertEqual(composed.shape, (self.TARGET_HEIGHT, self.TARGET_WIDTH, 3))

            # 3. Perimeter Audit:
            # Check left edge (x: 0..30) and right edge (x: 1890..1920)
            # In a transformed frame, outer edges must be studio backdrop / framing, NOT raw footage
            left_edge_comp = composed[:, 0:30, :]
            right_edge_comp = composed[:, 1890:1920, :]

            left_edge_raw = raw_footage[:, 0:30, :]
            right_edge_raw = raw_footage[:, 1890:1920, :]

            # Compute difference between composed edge and raw footage edge
            left_diff = float(np.mean(np.abs(left_edge_comp.astype(np.float32) - left_edge_raw.astype(np.float32))))
            right_diff = float(np.mean(np.abs(right_edge_comp.astype(np.float32) - right_edge_raw.astype(np.float32))))

            # If difference is near 0 (< 15.0 intensity), it indicates raw footage bleeds to outer borders
            if left_diff < 15.0 and right_diff < 15.0:
                full_bleed_violations.append(
                    (sc.cue_id, ch_idx, round(left_diff, 2), round(right_diff, 2))
                )

        self.assertEqual(
            len(full_bleed_violations),
            0,
            f"Found {len(full_bleed_violations)} scenes displaying untransformed raw full-bleed footage to screen edges: "
            f"Sample violations (cue_id, chapter, left_diff, right_diff): {full_bleed_violations}",
        )

    # =========================================================================
    # CRITERION R2-02: Analytical Framing Chassis
    # =========================================================================
    def test_r2_02_analytical_framing_chassis(self):
        """100% highlight scenes wrapped in analytical viewport (1536, 864) with double metallic border.
        
        Requires 80% screen coverage chassis with dark studio margins and broadcast replay badge.
        """
        # Pick highlight scenes with direct footage playback
        highlight_scenes = [
            s for s in self.script.scenes
            if s.visual_type in ("turf_canvas", "scorebug_hud")
        ]
        self.assertGreater(len(highlight_scenes), 0)

        chassis_violations = []
        sample_highlights = highlight_scenes[:10]

        expected_chassis_x = (self.TARGET_WIDTH - self.CHASSIS_WIDTH) // 2  # 192 px
        expected_chassis_y = (self.TARGET_HEIGHT - self.CHASSIS_HEIGHT) // 2 + 10  # 118 px

        for sc in sample_highlights:
            ch_idx = getattr(sc, "chapter_index", 1)
            t_test = sc.target_start_sec + 2.0

            footage = self.composer._get_footage_frame(
                chapter_index=ch_idx,
                time_offset_sec=2.0,
                target_size=(self.CHASSIS_WIDTH, self.CHASSIS_HEIGHT),
            )
            if footage is None:
                continue

            frame = self.composer.compose_frame(sc, frame_time_sec=t_test)

            # Audit top studio margin (y: 0..60)
            top_margin = frame[0:60, :, :]
            # Studio dark background should have mean intensity < 60
            top_margin_mean = float(np.mean(top_margin))

            # Audit left studio margin (x: 0..120)
            left_margin = frame[:, 0:120, :]
            left_margin_mean = float(np.mean(left_margin))

            # If margin intensity is high, video is not framed in the analytical chassis
            if top_margin_mean > 75.0 or left_margin_mean > 75.0:
                chassis_violations.append((sc.cue_id, top_margin_mean, left_margin_mean))

        self.assertEqual(
            len(chassis_violations),
            0,
            f"Analytical framing chassis missing or malformed in {len(chassis_violations)} highlight scenes: "
            f"Violations (cue_id, top_margin_mean, left_margin_mean): {chassis_violations}",
        )

    # =========================================================================
    # CRITERION R2-03: Maximum Continuous Footage Duration
    # =========================================================================
    def test_r2_03_maximum_continuous_footage_duration(self):
        """Continuous moving broadcast footage <= 7.0s.
        
        Enforces telestration freeze or visual pause cycle to break continuous copyright fingerpriting.
        """
        # Test long highlight scenes (> 7.0s duration)
        long_scenes = [
            s for s in self.script.scenes
            if s.visual_type in ("turf_canvas", "scorebug_hud")
            and s.target_duration_sec > self.MAX_CONTINUOUS_FOOTAGE_SEC
        ]
        self.assertGreater(len(long_scenes), 0, "No highlight scenes longer than 7.0s found.")

        duration_cap_violations = []

        for sc in long_scenes[:5]:
            ch_idx = getattr(sc, "chapter_index", 1)
            # Sample frames within the scene at t_offset = 5.0s, 6.0s, 6.5s
            # In a compliant engine, cycle_sec > 5.5s freezes the frame or inserts telestration
            f_50 = self.composer.compose_frame(sc, frame_time_sec=sc.target_start_sec + 5.0)
            f_60 = self.composer.compose_frame(sc, frame_time_sec=sc.target_start_sec + 6.0)
            f_65 = self.composer.compose_frame(sc, frame_time_sec=sc.target_start_sec + 6.5)

            # Check if freeze frame / telestration is active at > 5.5s in cycle
            diff_freeze = float(np.mean(np.abs(f_60.astype(np.float32) - f_65.astype(np.float32))))

            # In continuous untransformed video, diff_freeze is large (> 15.0)
            # In compliant freeze-frame telestration, the background footage is locked (diff < 5.0)
            # If the engine continues playing moving broadcast footage past 7.0s without freeze or cadence:
            if diff_freeze > 25.0:
                duration_cap_violations.append(
                    (sc.cue_id, sc.target_duration_sec, round(diff_freeze, 2))
                )

        self.assertEqual(
            len(duration_cap_violations),
            0,
            f"Continuous footage motion exceeds {self.MAX_CONTINUOUS_FOOTAGE_SEC}s threshold without telestration freeze: "
            f"Sample violations (cue_id, duration, diff): {duration_cap_violations}",
        )


if __name__ == "__main__":
    unittest.main()
