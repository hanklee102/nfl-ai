"""Milestone 3 Iteration 3 Adversarial Empirical Final Verification Test Suite.

Author: challenger_m3_r3_2 (Milestone 3 Iteration 3 Empirical Challenger 2 - Scorebug OCR & Fusion Final Verification)
Target Modules:
- src.scorebug_ocr (ScorebugOCREngine, ScorebugState)
- src.play_boundary (PlayBoundaryFusionEngine, PlayBoundary)

Verification Scope:
1. Re-verification of 2 defects from Iteration 2:
   - parse_play_clock preservation when play clock equals minute or second of game clock
   - parse_yardline immunity to score leakage when called without scores argument
2. Reflection type hints safety (typing.get_type_hints)
3. Exhaustive matrix stress testing for play clock, yardline, and multimodal fusion invariants
"""

from __future__ import annotations

import typing
import unittest
from typing import List, Optional, Tuple

from src.acoustic_detector import AcousticEvent
from src.play_boundary import PlayBoundary, PlayBoundaryFusionEngine
from src.scorebug_ocr import ScorebugOCREngine, ScorebugState


class TestPlayClockExhaustiveAdversarial(unittest.TestCase):
    """Exhaustive stress testing for ScorebugOCREngine.parse_play_clock."""

    def setUp(self):
        self.ocr_engine = ScorebugOCREngine(gpu=False)

    def test_type_hint_reflection_no_name_error(self):
        """Verify typing.get_type_hints on parse_play_clock works without NameError."""
        hints = typing.get_type_hints(ScorebugOCREngine.parse_play_clock)
        self.assertIn("return", hints)
        self.assertIn("distance", hints)

    def test_play_clock_minute_collision_matrix(self):
        """Verify play clock 1..15 is NEVER swallowed when matching game clock minute (e.g. 02:15 with pc=2)."""
        for m in range(1, 16):
            gc = f"{m:02d}:45"
            text = f"KC 49 SF 45 3rd & 5 Q4 {gc} {m}"
            res = self.ocr_engine.parse_play_clock(text, game_clock=gc)
            self.assertEqual(
                res,
                m,
                f"Play clock {m} was swallowed by game clock minute in {gc}!",
            )

    def test_play_clock_second_collision_matrix(self):
        """Verify play clock 1..40 is NEVER swallowed when matching game clock second (e.g. 05:25 with pc=25)."""
        for s in range(1, 41):
            gc = f"05:{s:02d}"
            text = f"KC 49 SF 45 3rd & 5 Q4 {gc} {s}"
            res = self.ocr_engine.parse_play_clock(text, game_clock=gc)
            self.assertEqual(
                res,
                s,
                f"Play clock {s} was swallowed by game clock second in {gc}!",
            )

    def test_play_clock_implicit_game_clock(self):
        """Verify play clock is correctly extracted when game_clock argument is None."""
        test_cases = [
            ("KC 35 SF 28 3rd & 5 Q4 02:15 2", 2),
            ("KC 24 SF 17 2nd & 4 Q2 14:25 4", 4),
            ("1st & 10 Q1 15:00 1", 1),
            ("4TH :10 2nd & 3 :10 10", 10),
            ("3rd & 10 00:05 5", 5),
            ("KC 10 SF 7 1st & 10 12:00 40", 40),
            ("OT :45 25", 25),
        ]
        for text, expected in test_cases:
            with self.subTest(text=text):
                res = self.ocr_engine.parse_play_clock(text, game_clock=None)
                self.assertEqual(
                    res,
                    expected,
                    f"Implicit game clock stripping failed for {text!r}: expected {expected}, got {res}",
                )

    def test_no_phantom_play_clock_when_absent(self):
        """Verify that when no play clock is displayed, parse_play_clock returns None."""
        absent_cases = [
            "KC 24 SF 17 2nd & 4 Q2 14:25",
            "SF 31 PHI 7 1st & 10 Q3 08:30",
            "BAL 10 PIT 10 3rd & 8 02:00",
            "DAL 3 NYG 0 4th & 2 00:45",
            "TOUCHDOWN KC",
            "COMMERCIAL BREAK",
        ]
        for text in absent_cases:
            with self.subTest(text=text):
                res = self.ocr_engine.parse_play_clock(text, game_clock="14:25")
                self.assertIsNone(
                    res,
                    f"Phantom play clock {res} generated from text without play clock: {text!r}",
                )

    def test_down_and_distance_not_confused_with_play_clock(self):
        """Verify down and distance (e.g. 2nd & 10, 3rd & 2) is never captured as play clock."""
        cases = [
            ("2nd & 10 Q2 14:25 4", 4),
            ("3rd & 2 Q1 10:00 25", 25),
            ("1st & 5 Q3 06:30 15", 15),
            ("4th & 1 Q4 01:15 7", 7),
            ("lst & 10 Q2 12:00 5", 5),
            ("Ist & Goal Q4 02:00 3", 3),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                res = self.ocr_engine.parse_play_clock(text)
                self.assertEqual(
                    res,
                    expected,
                    f"Distance was wrongly captured as play clock in {text!r}: expected {expected}, got {res}",
                )


class TestYardlineExhaustiveAdversarial(unittest.TestCase):
    """Exhaustive stress testing for ScorebugOCREngine.parse_yardline."""

    def setUp(self):
        self.ocr_engine = ScorebugOCREngine(gpu=False)

    def test_score_leakage_omitted_scores_parameter(self):
        """Verify that omitting scores parameter does not leak away scores as yardline."""
        leak_cases = [
            "SF 31 PHI 7",
            "KC 24 SF 17",
            "BAL 10 PIT 10",
            "DAL 3 NYG 0",
            "KC 0 SF 0",
            "MIA 28 BUF 24 05:30",
        ]
        for text in leak_cases:
            with self.subTest(text=text):
                res = self.ocr_engine.parse_yardline(text)
                self.assertIsNone(
                    res,
                    f"Score leaked as yardline in {text!r}: got {res!r}",
                )

    def test_score_leakage_explicit_scores_parameter(self):
        """Verify that passing explicit scores parameter prevents leakage."""
        self.assertIsNone(self.ocr_engine.parse_yardline("SF 31 PHI 7", scores=(31, 7)))
        self.assertIsNone(self.ocr_engine.parse_yardline("KC 24 SF 17", scores=(24, 17)))
        self.assertIsNone(self.ocr_engine.parse_yardline("KC 0 SF 0", scores=(0, 0)))

    def test_valid_yardlines_with_or_without_scores(self):
        """Verify that valid yardlines are correctly parsed even when scores are present."""
        cases = [
            ("SF 31 PHI 7 1st & 10 SF 25", None, "SF 25"),
            ("SF 31 PHI 7 1st & 10 PHI 40", None, "PHI 40"),
            ("SF 31 PHI 7 SF 25", None, "SF 25"),
            ("SF 31 PHI 7 50", None, "50"),
            ("KC 0 SF 0 1st & 10 KC 30", None, "KC 30"),
            ("KC 24 SF 21 2nd & 4 KC 24", None, "KC 24"),
            ("KC 24 SF 21 2nd & 4 SF 21", None, "SF 21"),
            ("KC 35 1st & 10", None, "KC 35"),
            ("1st & 10 KC 35", None, "KC 35"),
            ("ball on NYG 15", None, "NYG 15"),
            ("at DAL 42", None, "DAL 42"),
            ("KC 14 SF 10 3rd & 1 50 yd", (14, 10), "50"),
        ]
        for text, scores, expected in cases:
            with self.subTest(text=text):
                res = self.ocr_engine.parse_yardline(text, scores=scores)
                self.assertEqual(
                    res,
                    expected,
                    f"Valid yardline parsing failed for {text!r}: expected {expected!r}, got {res!r}",
                )

    def test_yardline_empty_and_garbage_resilience(self):
        """Verify resilience against empty, whitespace, and non-football garbage text."""
        garbage_cases = [
            "",
            "   ",
            "ABC 99 XYZ 88",
            "NFL ON CBS",
            "HALFTIME REPORT",
            "1234567890",
            "!@#$%^&*()",
        ]
        for text in garbage_cases:
            with self.subTest(text=text):
                res = self.ocr_engine.parse_yardline(text)
                self.assertIsNone(res, f"Garbage text produced unexpected yardline {res!r}")


class TestBoundaryFusionAdversarialInvariants(unittest.TestCase):
    """Adversarial stress testing for PlayBoundaryFusionEngine."""

    def setUp(self):
        self.fusion_engine = PlayBoundaryFusionEngine()

    def test_strict_temporal_ordering_invariants(self):
        """Verify invariant: pre_snap <= snap < whistle <= post_play and duration >= min_duration."""
        whistles = [
            AcousticEvent("referee_whistle", 15.0, 0.3, 0.85, -10.0),
            AcousticEvent("referee_whistle", 45.0, 0.3, 0.90, -9.0),
            AcousticEvent("referee_whistle", 85.0, 0.3, 0.78, -12.0),
        ]
        surges = [
            AcousticEvent("crowd_surge", 16.0, 1.5, 0.80, -11.0),
            AcousticEvent("crowd_surge", 46.0, 2.0, 0.85, -10.0),
        ]
        down_changes = [
            {"timestamp": 22.0, "prev_down": 1, "new_down": 2, "prev_dist": "10", "new_dist": "6"},
            {"timestamp": 53.0, "prev_down": 2, "new_down": 3, "prev_dist": "6", "new_dist": "2"},
        ]

        boundaries = self.fusion_engine.fuse_boundaries(
            ocr_down_changes=down_changes,
            acoustic_events=whistles + surges,
            video_duration=120.0,
        )

        self.assertEqual(len(boundaries), 3)
        for idx, b in enumerate(boundaries):
            self.assertTrue(b.is_valid, f"Play {idx} marked invalid")
            self.assertLessEqual(b.pre_snap_start_ts, b.snap_ts)
            self.assertLess(b.snap_ts, b.whistle_ts)
            self.assertLessEqual(b.whistle_ts, b.post_play_end_ts)
            self.assertGreaterEqual(b.duration, self.fusion_engine.min_play_duration)
            self.assertLessEqual(b.duration, self.fusion_engine.max_play_duration)
            self.assertEqual(b.play_id, f"play_{idx + 1:03d}")

    def test_idempotence_and_determinism(self):
        """Verify that running fusion twice on identical input produces identical output."""
        whistles = [AcousticEvent("referee_whistle", 30.0, 0.3, 0.88, -10.0)]
        downs = [{"timestamp": 35.0, "prev_down": 1, "new_down": 2}]

        run1 = self.fusion_engine.fuse_boundaries(downs, whistles, video_duration=100.0)
        run2 = self.fusion_engine.fuse_boundaries(downs, whistles, video_duration=100.0)

        self.assertEqual(len(run1), len(run2))
        self.assertEqual(run1[0].to_dict(), run2[0].to_dict())

    def test_empty_and_zero_duration_edge_cases(self):
        """Verify behavior on empty inputs and zero/tiny video durations."""
        empty_res = self.fusion_engine.fuse_boundaries([], [], video_duration=0.0)
        self.assertEqual(empty_res, [])

        whistle = [AcousticEvent("referee_whistle", 0.5, 0.2, 0.85, -10.0)]
        res = self.fusion_engine.fuse_boundaries([], whistle, video_duration=1.0)
        # Should either filter out or clamp without crashing
        for b in res:
            self.assertGreaterEqual(b.snap_ts, 0.0)
            self.assertLessEqual(b.post_play_end_ts, 1.0)


if __name__ == "__main__":
    unittest.main()
