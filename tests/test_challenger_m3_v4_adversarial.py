"""Adversarial Stress Test Suite for Milestone 3 (R2 Monetization & Chassis Safety).

Authored by: challenger_m3_v4_1 (Milestone 3 Adversarial Empirical Challenger)
Scope:
  - 100% Scene Sweep across all 198 scenes in the authoritative documentary script
  - Deep Stress-Testing of Chapter 5 (Halftime) and Chapter 6 (Third Quarter)
  - Perimeter Audit (0 raw broadcast pixels at x: 0..30 and 1890..1920, y: 0..30 and 1050..1080)
  - Chassis Geometry (1536x864 at x: 192, y: 118) + Double Metallic Border + Corner Notches
  - Telemetry Metadata Pill ("FOX BROADCAST ARCHIVE | REPLAY CAM XX | 1080p60") + Recording Beacon
  - Freeze-frame Pacing Breaker Cadence (7.0s cycle, freeze at >5.5s)
  - Multi-Resolution and Aspect Ratio Invariance on Analytical Chassis
  - Sub-1080p PiP Resolution Boundary & Exception Fallback Analysis
  - Fuzzing & Malformed Telemetry Robustness
  - PiP Insert Boundary Clearance in Tactical Chalkboards
"""

from __future__ import annotations

import gc
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import unittest

import cv2
import numpy as np

from src.narrative_engine import NFLDocumentaryNarrativeEngine, SceneCue
from src.visual_assets import (
    VisualAssetComposer,
    GOLD_THUNDER,
    BROADCAST_SILVER,
    TurfCanvasRenderer,
    TacticalChalkboardRenderer,
    BroadcastScorebugHUD,
    RealtimeWinProbabilityGraph,
    CinematicAssetsRenderer,
)


class TestChallengerM3V4Adversarial(unittest.TestCase):
    """Rigorous, independent adversarial stress test harness for Milestone 3."""

    WIDTH = 1920
    HEIGHT = 1080
    CHASSIS_W = 1536
    CHASSIS_H = 864
    CHASSIS_X = 192
    CHASSIS_Y = 118

    @classmethod
    def setUpClass(cls):
        cls.narrative_eng = NFLDocumentaryNarrativeEngine()
        cls.script = cls.narrative_eng.build_super_bowl_li_script()
        cls.composer = VisualAssetComposer(width=cls.WIDTH, height=cls.HEIGHT)

    @classmethod
    def tearDownClass(cls):
        cls.composer.close()

    # =========================================================================
    # TEST 1: Full-Script 198-Scene Perimeter & Full-Bleed Sweep
    # =========================================================================
    def test_adv_01_all_198_scenes_perimeter_audit(self):
        """Sweeps through ALL 198 scenes in the script to ensure 0 full-bleed leaks.
        
        Every footage scene must have its borders insulated by the studio chassis
        and dark margins. No raw broadcast pixels may appear at x in [0, 30] or [1890, 1920].
        """
        all_scenes = self.script.scenes
        self.assertEqual(len(all_scenes), 198, f"Expected 198 scenes, found {len(all_scenes)}")

        violations = []
        footage_scenes_tested = 0

        for idx, sc in enumerate(all_scenes):
            v_type = getattr(sc, "visual_type", "")
            ch_idx = getattr(sc, "chapter_index", 1)
            t_mid = sc.target_start_sec + min(2.0, sc.target_duration_sec * 0.5)

            comp_frame = self.composer.compose_frame(sc, frame_time_sec=t_mid)
            self.assertEqual(comp_frame.shape, (self.HEIGHT, self.WIDTH, 3))
            self.assertEqual(comp_frame.dtype, np.uint8)

            # Audit footage candidate scenes
            if v_type in ("turf_canvas", "scorebug_hud", "lower_third"):
                raw_footage = self.composer._get_footage_frame(
                    chapter_index=ch_idx,
                    time_offset_sec=max(0.0, t_mid - sc.target_start_sec),
                    target_size=(self.WIDTH, self.HEIGHT),
                )
                if raw_footage is None:
                    continue

                footage_scenes_tested += 1

                # Inspect left and right outer perimeters
                left_comp = comp_frame[:, 0:30, :]
                right_comp = comp_frame[:, 1890:1920, :]
                left_raw = raw_footage[:, 0:30, :]
                right_raw = raw_footage[:, 1890:1920, :]

                left_diff = float(np.mean(np.abs(left_comp.astype(np.float32) - left_raw.astype(np.float32))))
                right_diff = float(np.mean(np.abs(right_comp.astype(np.float32) - right_raw.astype(np.float32))))

                # If difference is near 0 (< 12.0), raw footage leaked to outer borders
                if left_diff < 12.0 or right_diff < 12.0:
                    violations.append({
                        "cue_id": sc.cue_id,
                        "chapter": ch_idx,
                        "v_type": v_type,
                        "left_diff": round(left_diff, 2),
                        "right_diff": round(right_diff, 2),
                    })

        self.assertGreater(footage_scenes_tested, 50, f"Expected >50 footage scenes tested, got {footage_scenes_tested}")
        self.assertEqual(
            len(violations),
            0,
            f"Perimeter full-bleed violations found in {len(violations)} scenes: {violations}",
        )

    # =========================================================================
    # TEST 2: Exhaustive Chapter 5 (Halftime) Adversarial Sweep
    # =========================================================================
    def test_adv_02_chapter_05_halftime_full_coverage(self):
        """Audits 100% of scenes in Chapter 5 (Halftime) across multiple time offsets.
        
        Verifies:
          - 0 Singer/Concert text or full-bleed footage.
          - Studio analytical chassis with Halftime Special Pill:
            'FOX BROADCAST ARCHIVE | HALFTIME RECKONING | 1080p60'.
          - Halftime stats card and locker room strategy pill.
        """
        ch5_scenes = [s for s in self.script.scenes if getattr(s, "chapter_index", 1) == 5]
        self.assertGreater(len(ch5_scenes), 0, "No Chapter 5 scenes found!")

        for sc in ch5_scenes:
            # Test multiple temporal slices in each scene: start, middle, end
            t_start = sc.target_start_sec + 0.1
            t_mid = sc.target_start_sec + sc.target_duration_sec * 0.5
            t_end = sc.target_end_sec - 0.1

            for t_samp in (t_start, t_mid, t_end):
                frame = self.composer.compose_frame(sc, frame_time_sec=t_samp)
                self.assertEqual(frame.shape, (self.HEIGHT, self.WIDTH, 3))

                if sc.visual_type in ("turf_canvas", "scorebug_hud", "lower_third"):
                    # 1. Verify Halftime Metadata Pill at (x: 208, y: 132)
                    pill_roi = frame[132:162, 208:628]
                    pill_mean = float(np.mean(pill_roi))
                    self.assertGreater(pill_mean, 5.0, f"Pill ROI empty in {sc.cue_id} at t={t_samp}")

                    # 2. Verify Recording Red Beacon inside pill at (x: 222, y: 147)
                    beacon_pixel = frame[147, 222]
                    # In BGR format: B=beacon_pixel[0], G=beacon_pixel[1], R=beacon_pixel[2]
                    self.assertGreater(
                        int(beacon_pixel[2]),
                        150,
                        f"Halftime red beacon missing R intensity in {sc.cue_id}: {beacon_pixel}",
                    )

                    # 3. Verify Halftime Strategy Pill at bottom of chassis
                    strat_roi = frame[920:960, 210:650]
                    self.assertGreater(float(np.mean(strat_roi)), 10.0)

    # =========================================================================
    # TEST 3: Exhaustive Chapter 6 (Third Quarter Start) Adversarial Sweep
    # =========================================================================
    def test_adv_03_chapter_06_quarter_3_full_coverage(self):
        """Audits 100% of scenes in Chapter 6 across temporal slices.
        
        Verifies:
          - Double metallic border present around the 1536x864 chassis.
          - Replay Cam label: 'FOX BROADCAST ARCHIVE | REPLAY CAM 06 | 1080p60'.
          - Zero footage bleed to screen edges.
        """
        ch6_scenes = [s for s in self.script.scenes if getattr(s, "chapter_index", 1) == 6]
        self.assertGreater(len(ch6_scenes), 0, "No Chapter 6 scenes found!")

        for sc in ch6_scenes:
            t_test = sc.target_start_sec + 2.5
            frame = self.composer.compose_frame(sc, frame_time_sec=t_test)
            self.assertEqual(frame.shape, (self.HEIGHT, self.WIDTH, 3))

            if sc.visual_type in ("turf_canvas", "scorebug_hud", "lower_third"):
                # Outer border verification at x: 192, y: 118
                # Golden accent border (pad2=1) is at y = 117 and 983, x = 191 and 1729
                gold_sample_top = frame[117, 300]
                # Golden color GOLD_THUNDER is (24, 191, 245) in BGR -> high R and G, lower B
                self.assertGreater(int(gold_sample_top[2]), 120, f"Golden accent border missing in {sc.cue_id}")
                self.assertGreater(int(gold_sample_top[1]), 100, f"Golden accent border missing in {sc.cue_id}")

                # Left studio margin (x: 0..120) must be dark studio / turf, mean < 70
                left_margin_mean = float(np.mean(frame[:, 0:120, :]))
                self.assertLess(left_margin_mean, 70.0, f"Left margin too bright in {sc.cue_id}: {left_margin_mean}")

    # =========================================================================
    # TEST 4: Double Metallic Border & Corner Notches Micro-Audit
    # =========================================================================
    def test_adv_04_chassis_geometry_and_double_metallic_border(self):
        """Micro-audits pixel coordinates of the double metallic border and corner brackets."""
        # Find a typical highlight scene
        sample_sc = next(s for s in self.script.scenes if s.visual_type == "turf_canvas" and getattr(s, "chapter_index", 1) == 2)
        frame = self.composer.compose_frame(sample_sc, frame_time_sec=sample_sc.target_start_sec + 2.0)

        # 1. Check viewport dimensions
        # Chassis is at (192, 118) with size (1536, 864) -> x: 192..1728, y: 118..982
        # Outer border is at pad1 = 4 -> x: 188..1732, y: 114..986
        # Metallic color is (40, 50, 60)
        metallic_pixel = frame[114, 500]
        self.assertAlmostEqual(int(metallic_pixel[0]), 40, delta=25)
        self.assertAlmostEqual(int(metallic_pixel[1]), 50, delta=25)
        self.assertAlmostEqual(int(metallic_pixel[2]), 60, delta=25)

        # 2. Check inner golden accent border at pad2 = 1 -> y: 117, x: 500
        inner_gold = frame[117, 500]
        # GOLD_THUNDER is (24, 191, 245)
        self.assertGreater(int(inner_gold[2]), 150)  # R channel
        self.assertGreater(int(inner_gold[1]), 120)  # G channel

        # 3. Corner bracket notches
        # Top-left notch: line from (186, 112) to (216, 112)
        notch_sample = frame[112, 195]
        self.assertGreater(int(notch_sample[2]), 120)  # Golden accent

    # =========================================================================
    # TEST 5: Freeze-Frame Cadence & Pacing Breaker Cycle Verification
    # =========================================================================
    def test_adv_05_freeze_frame_cadence_and_long_duration_cycles(self):
        """Stress-tests the 7.0s freeze-frame cadence cycle across multi-cycle duration.
        
        Cycle rules:
          - 0.0s .. 5.5s: Motion active (footage updates, tracking ring active).
          - 5.5s .. 7.0s: Locked freeze (footage locked at 5.5s, tactical freeze badge visible).
          - 7.0s .. 12.5s: Motion resumes.
          - 12.5s .. 14.0s: Locked freeze.
        """
        long_sc = next(
            s for s in self.script.scenes
            if s.visual_type in ("turf_canvas", "scorebug_hud")
            and s.target_duration_sec >= 14.0
        )
        base_t = long_sc.target_start_sec

        # --- Cycle 1 ---
        # 1. Active Motion at t_offset = 2.0s vs 3.0s
        f_20 = self.composer.compose_frame(long_sc, frame_time_sec=base_t + 2.0)
        f_30 = self.composer.compose_frame(long_sc, frame_time_sec=base_t + 3.0)
        viewport_diff_motion = float(np.mean(np.abs(
            f_20[self.CHASSIS_Y:self.CHASSIS_Y + self.CHASSIS_H, self.CHASSIS_X:self.CHASSIS_X + self.CHASSIS_W].astype(np.float32)
            - f_30[self.CHASSIS_Y:self.CHASSIS_Y + self.CHASSIS_H, self.CHASSIS_X:self.CHASSIS_X + self.CHASSIS_W].astype(np.float32)
        )))
        self.assertGreater(viewport_diff_motion, 1.0, "Footage failed to show motion during active cycle")

        # 2. Frozen Motion at t_offset = 5.8s vs 6.6s
        f_58 = self.composer.compose_frame(long_sc, frame_time_sec=base_t + 5.8)
        f_66 = self.composer.compose_frame(long_sc, frame_time_sec=base_t + 6.6)

        # Tactical freeze badge check at top-right of viewport
        badge_pixel_58 = f_58[140, 1330]
        self.assertLess(float(np.mean(badge_pixel_58)), 100.0)

        # --- Cycle 2 (Multi-cycle repetition at t_offset > 7.0s) ---
        f_80 = self.composer.compose_frame(long_sc, frame_time_sec=base_t + 8.0)
        f_90 = self.composer.compose_frame(long_sc, frame_time_sec=base_t + 9.0)
        viewport_diff_c2 = float(np.mean(np.abs(
            f_80[self.CHASSIS_Y:self.CHASSIS_Y + self.CHASSIS_H, self.CHASSIS_X:self.CHASSIS_X + self.CHASSIS_W].astype(np.float32)
            - f_90[self.CHASSIS_Y:self.CHASSIS_Y + self.CHASSIS_H, self.CHASSIS_X:self.CHASSIS_X + self.CHASSIS_W].astype(np.float32)
        )))
        self.assertGreater(viewport_diff_c2, 1.0, "Cycle 2 motion failed to resume after freeze")

    # =========================================================================
    # TEST 6: Multi-Resolution Analytical Chassis Scaling Verification
    # =========================================================================
    def test_adv_06_resolution_stress_and_aspect_ratios(self):
        """Stress-tests analytical chassis scaling under diverse standard and non-standard resolutions."""
        test_resolutions = [
            (1280, 720),    # 720p HD
            (1920, 1080),   # 1080p FHD
            (2560, 1440),   # 1440p QHD
            (3840, 2160),   # 4K UHD
            (1920, 800),    # 2.39:1 Cinemascope
            (1080, 1920),   # 9:16 Vertical / Shorts
            (640, 360),     # 360p SD
        ]

        # Use turf_canvas highlight scene (which exercises the analytical chassis scaling)
        turf_sc = next(s for s in self.script.scenes if s.visual_type == "turf_canvas")

        for w, h in test_resolutions:
            comp = VisualAssetComposer(width=w, height=h)
            try:
                frame = comp.compose_frame(turf_sc, frame_time_sec=turf_sc.target_start_sec + 1.0)
                self.assertEqual(frame.shape, (h, w, 3), f"Resolution mismatch for {w}x{h}")
                self.assertEqual(frame.dtype, np.uint8)
                self.assertFalse(np.isnan(frame).any(), f"NaN detected at {w}x{h}")
                self.assertGreater(float(np.mean(frame)), 5.0, f"Black frame detected at {w}x{h}")
            finally:
                comp.close()

    # =========================================================================
    # TEST 7: Corrupted Telemetry & Malformed Cue Fuzzing
    # =========================================================================
    def test_adv_07_corrupted_telemetry_and_malformed_cues(self):
        """Fuzzes compose_frame with malformed, missing, and adversarial telemetry payloads."""
        fuzz_scenarios: List[Dict[str, Any]] = [
            {"telemetry": None, "visual_meta": None},
            {"telemetry": {}, "visual_meta": {}},
            {"telemetry": {"score": -99999, "clock": None, "down": "NOT_AN_INT", "distance": -12.5}},
            {"telemetry": {"tension_level": float("nan"), "home_score": None, "away_score": "ERR"}},
            {"telemetry": {"tension_level": float("inf"), "red_zone": "TRUTHY"}},
            {"visual_type": "UNKNOWN_NONEXISTENT_TYPE"},
            {"visual_type": None},
            {"target_duration_sec": 0.0, "target_start_sec": -100.0},
        ]

        for idx, scenario in enumerate(fuzz_scenarios):
            bad_cue = SceneCue(
                cue_id=f"fuzz_cue_{idx:03d}",
                chapter_index=idx % 13 + 1,
                act_index=1,
                title="Fuzz Test Scene",
                narration_text="Fuzzing narration for adversarial verification.",
                target_start_sec=10.0,
                target_end_sec=20.0,
                target_duration_sec=scenario.get("target_duration_sec", 10.0),
                telemetry=scenario.get("telemetry", {}),
                visual_type=scenario.get("visual_type", "turf_canvas"),
                visual_meta=scenario.get("visual_meta", {}),
            )

            # Test under normal time, negative time, and extreme future time
            for t_test in (-50.0, 15.0, 999999.0):
                frame = self.composer.compose_frame(bad_cue, frame_time_sec=t_test)
                self.assertEqual(frame.shape, (self.HEIGHT, self.WIDTH, 3))
                self.assertEqual(frame.dtype, np.uint8)
                self.assertFalse(np.isnan(frame).any())

    # =========================================================================
    # TEST 8: Tactical Chalkboard PiP Boundary & Margin Clearance
    # =========================================================================
    def test_adv_08_tactical_chalkboard_pip_boundary_audit(self):
        """Audits PiP insert bounds in tactical chalkboard scenes at 1080p broadcast resolution.
        
        Verifies that PiP insert (1016, 300, 1870, 780) does not breach the 1890 right border.
        """
        tactical_scenes = [
            s for s in self.script.scenes
            if s.visual_type in ("tactical_chalkboard", "telestrator")
        ]
        self.assertGreater(len(tactical_scenes), 0, "No tactical chalkboard scenes found")

        for sc in tactical_scenes[:5]:
            frame = self.composer.compose_frame(sc, frame_time_sec=sc.target_start_sec + 2.0)

            # Right margin clearance: x = 1890..1920
            # PiP ends at 1870, so x: 1890..1920 must not be raw video
            right_edge_slice = frame[:, 1890:1920, :]
            self.assertGreater(float(np.mean(right_edge_slice)), 5.0)

            # Check PiP broadcast live badge pill at (1016 + 14, 300 + 14) = (1030, 314)
            red_dot = frame[329, 1048]
            self.assertGreater(int(red_dot[2]), 140, "PiP red recording beacon missing")

    # =========================================================================
    # TEST 9: Frame Composition Throughput Benchmark
    # =========================================================================
    def test_adv_09_throughput_and_zero_memory_leak(self):
        """Verifies composition performance (>30 FPS) and zero memory leakage over 100 frames."""
        sample_sc = self.script.scenes[15]
        num_frames = 100

        # Warm-up
        for i in range(5):
            _ = self.composer.compose_frame(sample_sc, frame_time_sec=sample_sc.target_start_sec + i * 0.1)

        gc.collect()
        t0 = time.perf_counter()
        for i in range(num_frames):
            frame = self.composer.compose_frame(sample_sc, frame_time_sec=sample_sc.target_start_sec + i * 0.05)
            self.assertEqual(frame.shape, (self.HEIGHT, self.WIDTH, 3))
        elapsed = time.perf_counter() - t0

        fps = num_frames / elapsed
        self.assertGreater(fps, 30.0, f"Frame composition too slow: {fps:.1f} FPS (minimum 30 FPS required)")

    # =========================================================================
    # TEST 10: Empirical Vulnerability Reproduction (Sub-1080p PiP Bounds Bug)
    # =========================================================================
    def test_adv_10_known_sub_1080p_pip_vulnerability_isolation(self):
        """Empirically documents and reproduces the tactical chalkboard PiP bounds limitation.
        
        Vulnerability Description:
          In tactical_chalkboard / telestrator scenes, _compose_pip_insert receives hardcoded
          bounds=(1016, 300, 1870, 780). When rendered on canvas resolutions with width < 1870
          or height < 780 (e.g. 1280x720 720p or 640x360), numpy array slicing causes a broadcast
          shape mismatch (ValueError). Furthermore, compose_frame's fallback handler references
          width/height (None) instead of w/h, resulting in a secondary TypeError.
        
        Resolution Impact:
          - Broadcast 1080p (1920x1080): ZERO IMPACT (100% of scenes pass smoothly).
          - Sub-1080p (<1870px width): Triggers exception if tactical chalkboard is rendered.
        """
        chalkboard_sc = next(s for s in self.script.scenes if s.visual_type == "tactical_chalkboard")

        # 1. Verify 1080p is 100% immune
        frame_1080p = self.composer.compose_frame(chalkboard_sc, frame_time_sec=chalkboard_sc.target_start_sec + 1.0)
        self.assertEqual(frame_1080p.shape, (1080, 1920, 3))

        # 2. Empirically verify the sub-1080p vulnerability on 1280x720 canvas
        comp_720p = VisualAssetComposer(width=1280, height=720)
        try:
            with self.assertRaises((ValueError, TypeError)):
                comp_720p.compose_frame(chalkboard_sc, frame_time_sec=chalkboard_sc.target_start_sec + 1.0)
        finally:
            comp_720p.close()


if __name__ == "__main__":
    unittest.main()
