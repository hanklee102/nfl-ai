"""Milestone 3 Iteration 2 Adversarial Empirical Re-Verification Test Suite.

Author: challenger_m3_r2_2 (Empirical Challenger 2 — Scorebug OCR & Fusion Re-verification)
Target Modules:
- src.scorebug_ocr (ScorebugOCREngine, ScorebugState)
- src.play_boundary (PlayBoundaryFusionEngine, PlayBoundary)

Verification Scope:
1. Re-verification of all 5 previous Challenger 2 defects:
   - Score leakage into yardline when HUD has no yardline ("SF 31 PHI 7")
   - Temporal overlap in multimodal fusion (delayed OCR update & rapid whistle collisions)
   - Stale down transition state leakage across Touchdown/PAT breaks
   - Play clock obscured by score or substring masked by game clock
   - Sub-minute game clock parsing (":45", ":12", ":02")
2. Stress testing & boundary conditions:
   - Adversarial OCR ordinals, quarters, and character confusions (l/I -> 1)
   - Multi-play rapid whistles, overlapping interval deduplication, and clamp bounds
   - High-throughput scale and temporal consistency invariants
"""

from __future__ import annotations

import unittest
from typing import List

from src.acoustic_detector import AcousticEvent
from src.play_boundary import PlayBoundary, PlayBoundaryFusionEngine
from src.scorebug_ocr import ScorebugOCREngine, ScorebugState


class TestReverifyScorebugDefects(unittest.TestCase):
    """Re-verification of specific defects identified in previous round."""

    def setUp(self):
        self.ocr_engine = ScorebugOCREngine(gpu=False)

    def test_reverify_score_yardline_leakage_prevented(self):
        """Re-verify: Score leakage into yardline is completely eliminated."""
        # 1. No yardline present: "SF 31 PHI 7"
        yl1 = self.ocr_engine.parse_yardline("SF 31 PHI 7", scores=(31, 7))
        self.assertIsNone(
            yl1,
            "FAILED: 'SF 31 PHI 7' must return None, not leak away score as yardline",
        )

        # 2. No yardline present with down & distance: "KC 24 SF 21 2nd & 4 08:30"
        yl2 = self.ocr_engine.parse_yardline("KC 24 SF 21 2nd & 4 08:30", scores=(24, 21))
        self.assertIsNone(
            yl2,
            "FAILED: 'KC 24 SF 21 2nd & 4 08:30' must return None",
        )

        # 3. Score is 0-0 with no yardline: "KC 0 SF 0 1st & 10"
        yl3 = self.ocr_engine.parse_yardline("KC 0 SF 0 1st & 10", scores=(0, 0))
        self.assertIsNone(
            yl3,
            "FAILED: 'KC 0 SF 0 1st & 10' must return None",
        )

        # 3b. When scores argument is omitted (default None), parse_yardline must not leak scores
        yl3b = self.ocr_engine.parse_yardline("SF 31 PHI 7")
        self.assertIsNone(
            yl3b,
            "FAILED: parse_yardline('SF 31 PHI 7') without scores argument leaked away score",
        )

        # 4. Legitimate yardline present after down & distance: "KC 24 SF 21 2nd & 4 KC 35"
        yl4 = self.ocr_engine.parse_yardline("KC 24 SF 21 2nd & 4 KC 35", scores=(24, 21))
        self.assertEqual(
            yl4,
            "KC 35",
            "Legitimate yardline 'KC 35' following down & distance must be correctly parsed",
        )

        # 5. Legitimate yardline with explicit keyword: "ball on SF 25"
        yl5 = self.ocr_engine.parse_yardline("ball on SF 25", scores=(14, 10))
        self.assertEqual(
            yl5,
            "SF 25",
            "Explicit yardline 'ball on SF 25' must be correctly parsed",
        )

        # 6. Midfield yardline: "50 yd"
        yl6 = self.ocr_engine.parse_yardline("KC 14 SF 10 3rd & 1 50 yd", scores=(14, 10))
        self.assertEqual(
            yl6,
            "50",
            "Midfield '50' must be correctly parsed",
        )

    def test_reverify_play_clock_obscuration_and_substring_masking(self):
        """Re-verify: Play clock extraction is immune to score collisions and clock substring masking."""
        # 1. Score 24, game clock 14:25, play clock 4
        # In flawed version: 24 captured as play clock or 4 masked by "4" in "14:25"
        text1 = "KC 24 SF 17 2nd & 4 Q2 14:25 4"
        pc1 = self.ocr_engine.parse_play_clock(text1, game_clock="14:25")
        self.assertEqual(
            pc1,
            4,
            f"Expected play clock 4, got {pc1}. Substring masking or score collision detected!",
        )

        # 2. No scores, down & distance 2nd & 10, game clock 14:25, play clock 4
        # Distance 10 must not be chosen over play clock 4
        text2 = "2nd & 10 Q2 14:25 4"
        pc2 = self.ocr_engine.parse_play_clock(text2, game_clock="14:25")
        self.assertEqual(
            pc2,
            4,
            f"Expected play clock 4, got {pc2}. Distance 10 was captured as play clock!",
        )

        # 3. Game clock 02:15, play clock 2 (single digit present in minutes and seconds)
        text3 = "KC 35 SF 28 3rd & 5 Q4 02:15 2"
        pc3 = self.ocr_engine.parse_play_clock(text3, game_clock="02:15")
        self.assertEqual(
            pc3,
            2,
            f"Expected play clock 2, got {pc3}. Masked by game clock '02:15'!",
        )

        # 4. Game clock 15:00, play clock 1 (single digit 1 present in 15)
        text4 = "1st & 10 Q1 15:00 1"
        pc4 = self.ocr_engine.parse_play_clock(text4, game_clock="15:00")
        self.assertEqual(
            pc4,
            1,
            f"Expected play clock 1, got {pc4}. Masked by game clock '15:00'!",
        )

        # 5. Play clock at maximum 40
        text5 = "KC 10 SF 7 1st & 10 12:00 40"
        pc5 = self.ocr_engine.parse_play_clock(text5, game_clock="12:00")
        self.assertEqual(
            pc5,
            40,
            f"Expected play clock 40, got {pc5}",
        )

    def test_reverify_sub_minute_game_clock_parsing(self):
        """Re-verify: Broadcast clocks under 1 minute without minute digit are accurately parsed."""
        test_cases = [
            (":45", "00:45"),
            (":12", "00:12"),
            (":02", "00:02"),
            (":00", "00:00"),
            ("Q4 :45", "00:45"),
            ("4TH :10 2nd & 3", "00:10"),
            ("OT :59", "00:59"),
        ]
        for raw, expected in test_cases:
            with self.subTest(raw=raw):
                parsed = self.ocr_engine.parse_game_clock(raw)
                self.assertEqual(
                    parsed,
                    expected,
                    f"Sub-minute clock {raw!r} failed: expected {expected}, got {parsed}",
                )

    def test_reverify_stale_down_transition_reset_on_none(self):
        """Re-verify: Down dropping to None during TD/PAT resets state and prevents delayed phantom transitions."""
        states = [
            # End of drive 1
            ScorebugState(3, "Goal", "SF 2", "KC", 4, "02:00", 10, 21, 24, "3rd & Goal", 50.0),
            # Touchdown celebration (down is None)
            ScorebugState(None, None, None, "KC", 4, "01:50", None, 27, 24, "TOUCHDOWN KC", 60.0),
            # Extra point attempt / commercial (down is None)
            ScorebugState(None, None, None, "KC", 4, "01:50", None, 28, 24, "PAT GOOD", 75.0),
            # Kickoff / next drive start (down is 1st & 10 at 95.0s)
            ScorebugState(1, "10", "SF 25", "SF", 4, "01:45", 25, 28, 24, "1st & 10", 95.0),
            # Subsequent play on drive 2 (down is 2nd & 6 at 120.0s)
            ScorebugState(2, "6", "SF 29", "SF", 4, "01:10", 15, 28, 24, "2nd & 6", 120.0),
        ]

        transitions = self.ocr_engine.detect_down_transitions(states)
        # There should be exactly 1 transition: from 1st & 10 (95.0s) to 2nd & 6 (120.0s)
        self.assertEqual(
            len(transitions),
            1,
            f"Expected exactly 1 transition (at 120.0s). Got {len(transitions)}: {transitions}",
        )
        t = transitions[0]
        self.assertEqual(t["timestamp"], 120.0)
        self.assertEqual(t["prev_down"], 1)
        self.assertEqual(t["new_down"], 2)
        self.assertEqual(t["new_dist"], "6")


class TestReverifyFusionDefects(unittest.TestCase):
    """Re-verification of multimodal play boundary fusion defects."""

    def setUp(self):
        self.fusion_engine = PlayBoundaryFusionEngine()

    def test_reverify_temporal_overlap_whistles_close_together(self):
        """Re-verify: Whistles 3.5s apart do not produce overlapping play windows."""
        # Whistle 1 at 20.0s (snap 14.0s - whistle 20.0s)
        # Whistle 2 at 23.5s (snap 17.5s - whistle 23.5s)
        # Without temporal overlap check (cand.snap_ts < last.whistle_ts), both survived.
        whistles = [
            AcousticEvent("referee_whistle", 20.0, 0.4, 0.85, -10.0),
            AcousticEvent("referee_whistle", 23.5, 0.4, 0.85, -10.0),
        ]

        fused = self.fusion_engine.fuse_boundaries(
            ocr_down_changes=[],
            acoustic_events=whistles,
            video_duration=100.0,
        )

        self.assertEqual(
            len(fused),
            1,
            f"Temporal overlap violation: expected 1 merged boundary, got {len(fused)}",
        )
        self.assertTrue(fused[0].is_valid)

    def test_reverify_delayed_ocr_pairing_and_no_duplicate_strategy2(self):
        """Re-verify: OCR down change delayed by 9.0s pairs with whistle and does not duplicate."""
        whistle = AcousticEvent("referee_whistle", 25.0, 0.4, 0.85, -10.0)
        # Broadcast delay: HUD updates down 9.0s after whistle (at 34.0s)
        down_change = {
            "timestamp": 34.0,
            "prev_down": 1,
            "new_down": 2,
            "prev_dist": "10",
            "new_dist": "6",
        }

        fused = self.fusion_engine.fuse_boundaries(
            ocr_down_changes=[down_change],
            acoustic_events=[whistle],
            video_duration=100.0,
        )

        self.assertEqual(
            len(fused),
            1,
            f"Expected exactly 1 fused boundary for whistle + 9.0s delayed OCR update, got {len(fused)}",
        )
        b = fused[0]
        self.assertEqual(b.whistle_ts, 25.0)
        self.assertIn("referee_whistle", b.trigger_signals)
        self.assertIn("ocr_down_change", b.trigger_signals)
        self.assertGreaterEqual(b.confidence, 0.85)

    def test_reverify_multi_whistle_cadence_deduplication(self):
        """Re-verify: 5 rapid whistle blasts within 1.5s are collapsed into 1 boundary."""
        whistles = [
            AcousticEvent("referee_whistle", 50.0, 0.2, 0.80, -12.0),
            AcousticEvent("referee_whistle", 50.3, 0.3, 0.88, -10.0),
            AcousticEvent("referee_whistle", 50.6, 0.25, 0.92, -9.0),
            AcousticEvent("referee_whistle", 50.9, 0.2, 0.85, -11.0),
            AcousticEvent("referee_whistle", 51.2, 0.2, 0.78, -13.0),
        ]

        fused = self.fusion_engine.fuse_boundaries([], whistles, video_duration=200.0)
        self.assertEqual(
            len(fused),
            1,
            f"Expected 1 boundary for 5 rapid whistles, got {len(fused)}",
        )
        self.assertEqual(fused[0].whistle_ts, 50.6)
        self.assertEqual(fused[0].confidence, 0.92)


class TestAdversarialStressScenarios(unittest.TestCase):
    """Adversarial stress testing of edge cases and boundary conditions."""

    def setUp(self):
        self.ocr_engine = ScorebugOCREngine(gpu=False)
        self.fusion_engine = PlayBoundaryFusionEngine()

    def test_ocr_ordinals_and_period_graphics_stress(self):
        """Adversarial test: Quarter, Half, and Period banners are never misparsed as downs."""
        period_texts = [
            "4TH QUARTER 12:00",
            "1ST QUARTER 15:00",
            "2ND QUARTER 08:30",
            "3RD QUARTER 04:15",
            "1ST QTR",
            "2ND QTR",
            "3RD QTR",
            "4TH QTR",
            "2ND HALF",
            "1ST HALF",
        ]
        for t in period_texts:
            with self.subTest(t=t):
                down, dist = self.ocr_engine.parse_down_and_distance(t)
                self.assertIsNone(
                    down,
                    f"Period graphic {t!r} wrongly parsed as down {down}",
                )

    def test_ocr_character_confusion_stress(self):
        """Adversarial test: EasyOCR confusion of 1 as 'l', 'I', or 'L'."""
        confusions = [
            ("lst & 10", (1, "10")),
            ("Ist & 10", (1, "10")),
            ("lst & Goal", (1, "Goal")),
            ("Ist & Goal", (1, "Goal")),
            ("lst and 10", (1, "10")),
            ("lst - 5", (1, "5")),
        ]
        for raw, expected in confusions:
            with self.subTest(raw=raw):
                res = self.ocr_engine.parse_down_and_distance(raw)
                self.assertEqual(
                    res,
                    expected,
                    f"Character confusion {raw!r} failed: expected {expected}, got {res}",
                )

    def test_fusion_temporal_invariants(self):
        """Verify strict temporal ordering invariant: pre_snap <= snap < whistle <= post_play."""
        whistles = [
            AcousticEvent("referee_whistle", 10.0, 0.4, 0.85, -10.0),
            AcousticEvent("referee_whistle", 40.0, 0.4, 0.85, -10.0),
            AcousticEvent("referee_whistle", 80.0, 0.4, 0.85, -10.0),
        ]
        fused = self.fusion_engine.fuse_boundaries([], whistles, video_duration=100.0)

        self.assertEqual(len(fused), 3)
        for i, b in enumerate(fused):
            self.assertTrue(b.is_valid, f"Boundary {i} marked invalid")
            self.assertLessEqual(b.pre_snap_start_ts, b.snap_ts, f"Boundary {i}: pre_snap > snap")
            self.assertLess(b.snap_ts, b.whistle_ts, f"Boundary {i}: snap >= whistle")
            self.assertLessEqual(b.whistle_ts, b.post_play_end_ts, f"Boundary {i}: whistle > post_play")
            self.assertGreaterEqual(b.duration, 2.0, f"Boundary {i}: duration < 2.0s")

        # Invariant between successive plays: play N whistle must not precede play N-1 whistle
        for i in range(1, len(fused)):
            self.assertGreaterEqual(
                fused[i].snap_ts,
                fused[i - 1].whistle_ts,
                f"Overlap invariant violated between play {i-1} and play {i}",
            )


if __name__ == "__main__":
    unittest.main()
