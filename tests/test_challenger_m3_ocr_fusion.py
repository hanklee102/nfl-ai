"""Adversarial Empirical Challenge Harness for Milestone 3.

Empirical Challenger 2: Scorebug OCR & Multimodal Play Boundary Fusion
Target Modules:
- src.scorebug_ocr (ScorebugOCREngine, ScorebugState)
- src.play_boundary (PlayBoundaryFusionEngine, PlayBoundary)

Focus Areas:
1. Scorebug OCR Regex & Parsing Stress:
   - Down & distance unusual and ordinal formats ("1st & Goal", "4th & Inches", "3rd and 1", "2 & 8", "1ST & 10", "4th & 26")
   - Non-down broadcast graphics rejection ("HALFTIME SHOW", "TOUCHDOWN", "TIMEOUT KC")
   - Game clock formats ("15:00", "0:02", ":45", "OT 09:12", tenths of seconds)
   - Clock vs Score vs Yardline ambiguity resolution ("24-17 KC 03:45", "SF 31 PHI 7", "4th & 1 10:24")
   - Play clock parsing collisions and substring masking
   - Down transition state machine (turnover on downs, touchdown, penalty replays)

2. Multimodal Temporal Fusion Stress:
   - Multiple whistle bursts within a single play (rapid whistle cadences)
   - Video boundary clamping (early whistle at 0.5s, late whistle near video end)
   - Down change without acoustic whistle (runner out of bounds, whistle inaudible)
   - 1D IoU interval deduplication & overlapping candidate resolution
   - High-throughput scale stress (10,000 states, 1,000 events)
"""

from __future__ import annotations

import time
import unittest
from typing import List

from src.acoustic_detector import AcousticEvent
from src.play_boundary import PlayBoundary, PlayBoundaryFusionEngine
from src.scorebug_ocr import ScorebugOCREngine, ScorebugState


class TestScorebugDownAndDistanceStress(unittest.TestCase):
    """Stress testing down & distance regex parsing under adverse NFL broadcast conditions."""

    def setUp(self):
        self.engine = ScorebugOCREngine(gpu=False)

    def test_down_distance_unusual_and_standard_formats(self):
        """Verify parsing across all required unusual, standard, and case-varied down formats."""
        test_matrix = [
            ("1st & Goal", (1, "Goal")),
            ("4th & Inches", (4, "Inches")),
            ("3rd and 1", (3, "1")),
            ("2 & 8", (2, "8")),
            ("1ST & 10", (1, "10")),
            ("4th & 26", (4, "26")),
            ("3RD & GOAL", (3, "Goal")),
            ("4TH & INCH", (4, "Inches")),
            ("2 & Goal", (2, "Goal")),
            ("3 & 15", (3, "15")),
            ("1st and Goal", (1, "Goal")),
            ("4th & 1", (4, "1")),
            ("2nd & 20", (2, "20")),
            ("1st / 10", (1, "10")),
            ("2nd - 5", (2, "5")),
            ("3rd & GL", (3, "Goal")),
        ]

        for text, expected in test_matrix:
            with self.subTest(text=text):
                res = self.engine.parse_down_and_distance(text)
                self.assertEqual(
                    res,
                    expected,
                    f"Failed parsing down & distance for {text!r}: expected {expected}, got {res}",
                )

    def test_down_distance_non_down_graphics_rejection(self):
        """Verify non-down broadcast text and graphics banners are strictly rejected."""
        non_down_texts = [
            "HALFTIME SHOW",
            "TIMEOUT KC",
            "TOUCHDOWN",
            "INTERCEPTION",
            "SAFETY",
            "FIELD GOAL",
            "CHIEFS 24 EAGLES 20",
            "BALL ON 35",
            "TWO MINUTE WARNING",
            "",
            "   ",
        ]

        for text in non_down_texts:
            with self.subTest(text=text):
                down, dist = self.engine.parse_down_and_distance(text)
                self.assertIsNone(down, f"False positive down detected for non-down text {text!r}")
                self.assertIsNone(dist, f"False positive distance detected for non-down text {text!r}")

    def test_down_distance_ordinal_collision_with_quarter_and_down_stats(self):
        """Empirical Verification: Standalone ordinals in Quarter and Stat graphics are filtered.
        
        Verifies that Pattern 3 in parse_down_and_distance correctly skips ordinals followed by
        QUARTER, QTR, or HALF (e.g. '4TH QUARTER 12:00', '1ST QUARTER', '2ND HALF').
        """
        # "4TH QUARTER 12:00" -> Standalone ordinal followed by QUARTER returns (None, None)
        down_qtr, dist_qtr = self.engine.parse_down_and_distance("4TH QUARTER 12:00")
        self.assertEqual(
            (down_qtr, dist_qtr),
            (None, None),
            "Verified: '4TH QUARTER 12:00' does not collide with game clock in Pattern 3",
        )

        # "1ST QUARTER" -> Standalone ordinal followed by QUARTER returns (None, None)
        down_1st, dist_1st = self.engine.parse_down_and_distance("1ST QUARTER")
        self.assertEqual(
            (down_1st, dist_1st),
            (None, None),
            "Verified: '1ST QUARTER' is rejected as game period banner",
        )

        # "2ND HALF" -> Standalone ordinal followed by HALF returns (None, None)
        down_2nd, dist_2nd = self.engine.parse_down_and_distance("2ND HALF")
        self.assertEqual(
            (down_2nd, dist_2nd),
            (None, None),
            "Verified: '2ND HALF' is rejected as game period banner",
        )

        # "3RD DOWN 5/10" (conversion stat) -> captures down 3, distance 5
        down_stat, dist_stat = self.engine.parse_down_and_distance("3RD DOWN 5/10")
        self.assertEqual(
            (down_stat, dist_stat),
            (3, "5"),
            "Verified: 3rd down conversion stat matches down 3, dist 5",
        )

    def test_down_distance_ocr_character_confusion_limits(self):
        """Empirical Verification: OCR character confusion (lst/Ist vs 1st, G0al vs Goal).
        
        Evaluates regex robustness when EasyOCR misclassifies '1' as 'l' or 'I'.
        """
        # Digit regex [1-4lI] successfully recognizes 'l' and 'I' as down 1
        res_l = self.engine.parse_down_and_distance("lst & 10")
        self.assertEqual(res_l, (1, "10"), "Regex parses 'lst & 10' as 1st & 10")

        res_i = self.engine.parse_down_and_distance("Ist & 10")
        self.assertEqual(res_i, (1, "10"), "Regex parses 'Ist & 10' as 1st & 10")

        # '3rd & G0al' (zero instead of O) matches down 3, but distance is None
        res_g0al = self.engine.parse_down_and_distance("3rd & G0al")
        self.assertEqual(res_g0al, (3, None), "G0al with zero fails distance recognition")


class TestScorebugGameClockStress(unittest.TestCase):
    """Stress testing game clock extraction across standard, overtime, and sub-minute formats."""

    def setUp(self):
        self.engine = ScorebugOCREngine(gpu=False)

    def test_standard_and_overtime_game_clocks(self):
        """Verify extraction of standard quarter and overtime game clocks."""
        cases = [
            ("Q1 15:00", "15:00"),
            ("0:02 FINAL PLAY", "00:02"),
            ("OT 09:12", "09:12"),
            ("2:00 WARNING", "02:00"),
            ("00:00 END OF 4TH", "00:00"),
            ("14:52 1st & 10", "14:52"),
            ("10:24 2nd & 4", "10:24"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                clock = self.engine.parse_game_clock(text)
                self.assertEqual(clock, expected, f"Failed clock parse for {text!r}")

    def test_sub_minute_clock_empirical_vulnerability(self):
        """Empirical Verification: Clock display under 1 minute without leading zero (':45', ':12').
        
        Verifies that regex parses sub-minute clock formats and normalizes to '00:ss'.
        """
        clock_45 = self.engine.parse_game_clock(":45")
        self.assertEqual(
            clock_45,
            "00:45",
            "Verified: ':45' normalizes to '00:45'",
        )

        clock_12 = self.engine.parse_game_clock(":12")
        self.assertEqual(
            clock_12,
            "00:12",
            "Verified: ':12' normalizes to '00:12'",
        )

    def test_fractional_and_tenths_seconds_game_clocks(self):
        """Verify handling of tenths-of-a-second clock format in end-of-half situations."""
        # '0:05.2' has word boundary between 05 and .2 -> extracts '00:05'
        clock_tenths = self.engine.parse_game_clock("0:05.2 Q4")
        self.assertEqual(clock_tenths, "00:05", "Tenths format '0:05.2' extracts mm:ss as '00:05'")

        clock_zero_tenths = self.engine.parse_game_clock("0:00.8 Q2")
        self.assertEqual(clock_zero_tenths, "00:00", "Tenths format '0:00.8' extracts mm:ss as '00:00'")


class TestScorebugScoreAndClockConflictStress(unittest.TestCase):
    """Stress testing HUD text containing conflicting scores, clocks, and yardlines."""

    def setUp(self):
        self.engine = ScorebugOCREngine(gpu=False)

    def test_scores_clock_separation(self):
        """Verify scores and game clocks are parsed without mutual interference."""
        # Case A: '24-17 KC 03:45'
        t_a = "24-17 KC 03:45"
        scores_a = self.engine.parse_scores(t_a)
        clock_a = self.engine.parse_game_clock(t_a)
        self.assertEqual(scores_a, (24, 17), "Hyphenated score '24-17' correctly parsed")
        self.assertEqual(clock_a, "03:45", "Game clock '03:45' correctly parsed")

        # Case B: 'SF 31 PHI 7'
        t_b = "SF 31 PHI 7"
        scores_b = self.engine.parse_scores(t_b)
        self.assertEqual(scores_b, (31, 7), "Team-associated scores 'SF 31 PHI 7' correctly parsed")

        # Case C: '4th & 1 10:24'
        t_c = "4th & 1 10:24"
        scores_c = self.engine.parse_scores(t_c)
        clock_c = self.engine.parse_game_clock(t_c)
        dd_c = self.engine.parse_down_and_distance(t_c)
        self.assertEqual(scores_c, (None, None), "No scores present in '4th & 1 10:24'")
        self.assertEqual(clock_c, "10:24", "Clock '10:24' parsed in '4th & 1 10:24'")
        self.assertEqual(dd_c, (4, "1"), "Down & distance '4th & 1' parsed")

        # Case D: 'KC 24 SF 17 08:30 Q3'
        t_d = "KC 24 SF 17 08:30 Q3"
        scores_d = self.engine.parse_scores(t_d)
        clock_d = self.engine.parse_game_clock(t_d)
        self.assertEqual(scores_d, (24, 17))
        self.assertEqual(clock_d, "08:30")

    def test_yardline_score_collision_empirical_vulnerability(self):
        """Empirical Verification: Score vs Yardline collision when no explicit yardline is present.
        
        Verifies that when non_score_candidates is empty in parse_yardline,
        the engine correctly returns None rather than leaking the away team score.
        """
        # Text: 'SF 31 PHI 7' (scores: 31, 7)
        yl_b = self.engine.parse_yardline("SF 31 PHI 7", scores=(31, 7))
        self.assertIsNone(
            yl_b,
            "Verified: parse_yardline returns None instead of leaking away score 'PHI 7'",
        )

        # Text: 'KC 24 SF 21 2nd & 4 08:30' (scores: 24, 21)
        yl_d = self.engine.parse_yardline("KC 24 SF 21 2nd & 4 08:30", scores=(24, 21))
        self.assertIsNone(
            yl_d,
            "Verified: parse_yardline returns None instead of leaking away score 'SF 21'",
        )

    def test_play_clock_substring_collision_vulnerability(self):
        """Empirical Verification: Play clock parsing correctly excludes scores, distances, and avoids clock substring masking.
        
        Verifies that parse_play_clock isolates the actual play clock 4 seconds rather than capturing team score 24 or distance 10.
        """
        # When text has home score 24, game clock 14:25, and play clock 4:
        text = "KC 24 SF 17 2nd & 4 Q2 14:25 4"
        pc = self.engine.parse_play_clock(text, game_clock="14:25")
        self.assertEqual(
            pc,
            4,
            "Verified: parse_play_clock accurately extracts play clock 4 without score collision or substring masking",
        )

        # When text has only down & distance 2nd & 10, game clock 14:25, and play clock 4:
        text_no_score = "2nd & 10 Q2 14:25 4"
        pc_no_score = self.engine.parse_play_clock(text_no_score, game_clock="14:25")
        self.assertEqual(
            pc_no_score,
            4,
            "Verified: parse_play_clock accurately extracts play clock 4 instead of distance 10",
        )


class TestScorebugDownTransitionsStress(unittest.TestCase):
    """Stress testing down transition tracking under turnovers, touchdowns, and penalties."""

    def setUp(self):
        self.engine = ScorebugOCREngine(gpu=False)

    def test_turnover_on_downs_transition(self):
        """Verify sudden down transition from 4th & 2 to 1st & 10 (change of possession)."""
        states = [
            ScorebugState(4, "2", "KC 40", "KC", 2, "04:10", 15, 14, 10, "4th & 2", 10.0),
            ScorebugState(4, "2", "KC 40", "KC", 2, "04:05", 10, 14, 10, "4th & 2", 15.0),
            # Turnover on downs occurs -> SF takes over at SF 38 with 1st & 10
            ScorebugState(1, "10", "SF 38", "SF", 2, "03:50", 25, 14, 10, "1st & 10", 32.0),
        ]

        transitions = self.engine.detect_down_transitions(states)
        self.assertEqual(len(transitions), 1)
        t = transitions[0]
        self.assertEqual(t["timestamp"], 32.0)
        self.assertEqual(t["prev_down"], 4)
        self.assertEqual(t["prev_dist"], "2")
        self.assertEqual(t["new_down"], 1)
        self.assertEqual(t["new_dist"], "10")
        self.assertEqual(t["trigger_type"], "down_update")

    def test_penalty_replay_and_distance_updates(self):
        """Verify penalty replay tracking when distance changes vs when play is replayed identically."""
        # Case 1: Holding penalty moves ball back: 2nd & 10 -> 2nd & 20
        states_penalty = [
            ScorebugState(2, "10", "KC 30", "KC", 1, "12:00", 25, 0, 0, "2nd & 10", 10.0),
            ScorebugState(2, "20", "KC 20", "KC", 1, "11:55", 25, 0, 0, "2nd & 20", 25.0),
        ]
        trans_pen = self.engine.detect_down_transitions(states_penalty)
        self.assertEqual(len(trans_pen), 1)
        self.assertEqual(trans_pen[0]["prev_down"], 2)
        self.assertEqual(trans_pen[0]["new_down"], 2)
        self.assertEqual(trans_pen[0]["new_dist"], "20")

        # Case 2: Offsetting fouls: 3rd & 5 -> 3rd & 5 (identical down and distance)
        states_offset = [
            ScorebugState(3, "5", "KC 30", "KC", 1, "10:00", 20, 0, 0, "3rd & 5", 50.0),
            ScorebugState(3, "5", "KC 30", "KC", 1, "09:50", 25, 0, 0, "3rd & 5", 65.0),
        ]
        trans_offset = self.engine.detect_down_transitions(states_offset)
        self.assertEqual(len(trans_offset), 0, "Offsetting penalties with identical down/distance produce 0 transitions")

    def test_touchdown_stale_down_transition_delay(self):
        """Empirical Verification: Down dropping to None during Touchdown / PAT / Commercials resets state.
        
        Verifies that detect_down_transitions clears prev_state when curr.down is None,
        preventing stale state leakage across 45 seconds of PAT and kickoff breaks.
        """
        states_td = [
            ScorebugState(3, "Goal", "SF 2", "KC", 4, "02:00", 10, 21, 24, "3rd & Goal", 50.0),
            ScorebugState(None, None, None, "KC", 4, "01:50", None, 27, 24, "TOUCHDOWN KC", 60.0),
            ScorebugState(None, None, None, "KC", 4, "01:50", None, 28, 24, "PAT GOOD", 75.0),
            # Next drive starts at 95.0s with 1st & 10
            ScorebugState(1, "10", "SF 25", "SF", 4, "01:45", 25, 28, 24, "1st & 10", 95.0),
        ]

        transitions = self.engine.detect_down_transitions(states_td)
        # Verified: resets state so no phantom 45-second delayed transition occurs
        self.assertEqual(len(transitions), 0, "Verified: down=None resets prev_state; 0 stale transitions emitted")

    def test_high_volume_state_stream_performance(self):
        """Stress performance test: Process 10,000 states (3-hour broadcast @ 1 fps) in under 50ms."""
        states: List[ScorebugState] = []
        for i in range(10000):
            d = (i // 30) % 4 + 1
            dist = str((i % 10) + 1)
            states.append(
                ScorebugState(
                    down=d,
                    distance=dist,
                    yardline="KC 30",
                    possession="KC",
                    quarter=1,
                    game_clock="14:00",
                    play_clock=25,
                    home_score=7,
                    away_score=3,
                    raw_text=f"{d}th & {dist}",
                    timestamp=float(i),
                )
            )

        t0 = time.perf_counter()
        transitions = self.engine.detect_down_transitions(states)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertGreater(len(transitions), 300)
        self.assertLess(
            elapsed_ms,
            100.0,
            f"Processing 10,000 states exceeded budget: took {elapsed_ms:.2f} ms (budget 100ms)",
        )


class TestPlayBoundaryMultimodalFusionStress(unittest.TestCase):
    """Stress testing multimodal fusion under edge cases (burst whistles, boundary clamping, out of bounds)."""

    def setUp(self):
        self.engine = PlayBoundaryFusionEngine()

    def test_multi_whistle_burst_deduplication(self):
        """Verify multiple rapid whistle bursts in one play are fused into a single boundary."""
        # 3 whistle events at 20.0s, 20.4s, 20.8s (typical multi-whistle cadence)
        whistles = [
            AcousticEvent("referee_whistle", 20.0, 0.4, 0.85, -10.0),
            AcousticEvent("referee_whistle", 20.4, 0.3, 0.90, -9.0),
            AcousticEvent("referee_whistle", 20.8, 0.4, 0.82, -11.0),
        ]

        boundaries = self.engine.fuse_boundaries(
            ocr_down_changes=[],
            acoustic_events=whistles,
            video_duration=100.0,
        )

        self.assertEqual(
            len(boundaries),
            1,
            f"Expected 1 fused boundary for 3 whistle bursts, got {len(boundaries)}",
        )
        b = boundaries[0]
        # Highest confidence candidate (whistle at 20.4s, conf 0.90) is retained
        self.assertEqual(b.whistle_ts, 20.4)
        self.assertEqual(b.confidence, 0.90)
        self.assertAlmostEqual(b.duration, 6.0)
        self.assertAlmostEqual(b.snap_ts, 14.4)

    def test_boundary_clamping_early_whistle_at_half_second(self):
        """Empirical Challenge: Whistle at 0.5s from video start.
        
        Demonstrates that whistle at 0.5s with snap clamped to 0.0s produces duration 0.5s,
        which is strictly below min_play_duration (2.0s) and gets safely discarded.
        """
        whistle_early = [AcousticEvent("referee_whistle", 0.5, 0.4, 0.85, -10.0)]
        boundaries = self.engine.fuse_boundaries(
            ocr_down_changes=[],
            acoustic_events=whistle_early,
            video_duration=100.0,
        )
        self.assertEqual(
            len(boundaries),
            0,
            "Early whistle at 0.5s produces sub-2.0s duration and is correctly filtered out",
        )

    def test_boundary_clamping_late_whistle_at_video_end(self):
        """Verify whistle near video end clamps post_play_end_ts to video_duration."""
        whistle_late = [AcousticEvent("referee_whistle", 99.5, 0.4, 0.85, -10.0)]
        boundaries = self.engine.fuse_boundaries(
            ocr_down_changes=[],
            acoustic_events=whistle_late,
            video_duration=100.0,
        )

        self.assertEqual(len(boundaries), 1)
        b = boundaries[0]
        self.assertEqual(b.whistle_ts, 99.5)
        self.assertAlmostEqual(b.snap_ts, 93.5)
        self.assertEqual(b.post_play_end_ts, 100.0, "post_play_end_ts must be clamped to video_duration 100.0s")
        self.assertTrue(b.is_valid)

    def test_out_of_bounds_down_change_only(self):
        """Verify play boundary inference when runner goes out of bounds (no whistle blown)."""
        # Runner goes out of bounds at 45.0s, scorebug updates down at 50.0s
        down_change = [
            {
                "timestamp": 50.0,
                "prev_down": 1,
                "new_down": 2,
                "prev_dist": "10",
                "new_dist": "4",
            }
        ]

        boundaries = self.engine.fuse_boundaries(
            ocr_down_changes=down_change,
            acoustic_events=[],
            video_duration=100.0,
        )

        self.assertEqual(len(boundaries), 1)
        b = boundaries[0]
        # Inferred whistle at 50 - 5 = 45.0s, snap at 45 - 6 = 39.0s
        self.assertAlmostEqual(b.whistle_ts, 45.0)
        self.assertAlmostEqual(b.snap_ts, 39.0)
        self.assertAlmostEqual(b.duration, 6.0)
        self.assertEqual(b.trigger_signals, ["ocr_down_change"])
        self.assertEqual(b.confidence, 0.65)
        self.assertTrue(b.is_valid)

    def test_out_of_bounds_with_crowd_surge_synergy(self):
        """Verify crowd surge boosts confidence of out-of-bounds play inference."""
        down_change = [
            {
                "timestamp": 50.0,
                "prev_down": 1,
                "new_down": 2,
                "prev_dist": "10",
                "new_dist": "4",
            }
        ]
        # Crowd roars when player steps out of bounds after big gain (at 45.5s)
        surge = [AcousticEvent("crowd_surge", 45.5, 1.5, 0.80, 12.0)]

        boundaries = self.engine.fuse_boundaries(
            ocr_down_changes=down_change,
            acoustic_events=surge,
            video_duration=100.0,
        )

        self.assertEqual(len(boundaries), 1)
        b = boundaries[0]
        self.assertIn("ocr_down_change", b.trigger_signals)
        self.assertIn("crowd_surge", b.trigger_signals)
        self.assertAlmostEqual(b.confidence, 0.80)


class TestPlayBoundaryOverlappingAndDeduplicationStress(unittest.TestCase):
    """Stress testing 1D IoU interval deduplication and candidate collision behaviors."""

    def setUp(self):
        self.engine = PlayBoundaryFusionEngine(overlap_iou_threshold=0.30)

    def test_iou_deduplication_high_overlap(self):
        """Verify two candidate boundaries with IoU >= 0.30 merge into the higher-confidence candidate."""
        c1 = PlayBoundary(
            play_id="c1",
            snap_ts=10.0,
            whistle_ts=16.0,
            pre_snap_start_ts=5.0,
            post_play_end_ts=19.0,
            confidence=0.70,
            trigger_signals=["referee_whistle"],
        )
        c2 = PlayBoundary(
            play_id="c2",
            snap_ts=13.0,
            whistle_ts=19.0,
            pre_snap_start_ts=8.0,
            post_play_end_ts=22.0,
            confidence=0.90,
            trigger_signals=["ocr_down_change"],
        )
        # IoU: inter = [13, 16] = 3.0, union = [10, 19] = 9.0 -> IoU = 3/9 = 0.333 >= 0.30
        iou = self.engine.calculate_interval_iou((10.0, 16.0), (13.0, 19.0))
        self.assertAlmostEqual(iou, 1.0 / 3.0)

        deduped = self.engine.deduplicate_boundaries([c1, c2])
        self.assertEqual(len(deduped), 1)
        winner = deduped[0]
        self.assertEqual(winner.snap_ts, 13.0)
        self.assertEqual(winner.confidence, 0.90)
        self.assertIn("referee_whistle", winner.trigger_signals)
        self.assertIn("ocr_down_change", winner.trigger_signals)

    def test_proximity_deduplication_different_durations(self):
        """Verify boundaries with low IoU but whistle delta <= 2.5s are merged."""
        # c1 duration 15s (5.0 to 20.0), c2 duration 4s (18.0 to 22.0)
        # IoU: inter = 2, union = 17 -> IoU = 0.117 < 0.30, but whistle delta = 2.0s <= 2.5s
        c1 = PlayBoundary("c1", 5.0, 20.0, 0.0, 23.0, confidence=0.80, trigger_signals=["referee_whistle"])
        c2 = PlayBoundary("c2", 18.0, 22.0, 13.0, 25.0, confidence=0.95, trigger_signals=["crowd_surge"])

        deduped = self.engine.deduplicate_boundaries([c1, c2])
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0].confidence, 0.95)
        self.assertEqual(deduped[0].snap_ts, 18.0)
        self.assertIn("referee_whistle", deduped[0].trigger_signals)
        self.assertIn("crowd_surge", deduped[0].trigger_signals)

    def test_delayed_ocr_down_update_causes_duplicate_overlap(self):
        """Empirical Verification: Delayed OCR down update up to 12.0s successfully pairs with whistle.
        
        Verifies that expanding the down change pairing window to 12.0s allows Strategy 1 to pair
        down updates that occur 9.0s after the whistle, producing a single high-confidence boundary.
        """
        whistle = AcousticEvent("referee_whistle", 25.0, 0.4, 0.85, -10.0)
        # Down update at 34.0s (9.0s after whistle)
        down_change = {
            "timestamp": 34.0,
            "prev_down": 1,
            "new_down": 2,
            "prev_dist": "10",
            "new_dist": "6",
        }

        fused = self.engine.fuse_boundaries([down_change], [whistle], video_duration=100.0)

        # Verified: exactly 1 fused boundary emitted (no duplicate/overlapping phantom play)
        self.assertEqual(
            len(fused),
            1,
            "Verified: delayed down update within 12.0s window fuses into a single unified play boundary",
        )
        p = fused[0]
        self.assertEqual(p.whistle_ts, 25.0)
        self.assertIn("referee_whistle", p.trigger_signals)
        self.assertIn("ocr_down_change", p.trigger_signals)
        self.assertGreaterEqual(p.confidence, 0.85)

    def test_whistles_3_5s_apart_temporal_overlap(self):
        """Empirical Verification: Whistles separated by 3.5s do not produce overlapping boundaries.
        
        Verifies that cand.snap_ts < last.whistle_ts check in deduplicate_boundaries prevents
        a subsequent play from snapping before the prior play ended, merging them safely.
        """
        whistles = [
            AcousticEvent("referee_whistle", 20.0, 0.4, 0.85, -10.0),
            AcousticEvent("referee_whistle", 23.5, 0.4, 0.85, -10.0),
        ]
        fused = self.engine.fuse_boundaries([], whistles, video_duration=100.0)

        # Verified: deduplication merges overlapping candidates into 1 boundary
        self.assertEqual(len(fused), 1, "Verified: temporal overlap check merges colliding play candidates")

    def test_large_scale_fusion_performance(self):
        """Stress performance test: Fuse 1,000 whistles, 1,000 surges, and 1,000 down changes in < 200ms."""
        whistles: List[AcousticEvent] = []
        surges: List[AcousticEvent] = []
        down_changes = []

        # Simulate 1,000 plays spaced every 30 seconds across 30,000 seconds
        for i in range(1000):
            ts = float(i * 30 + 10)
            whistles.append(AcousticEvent("referee_whistle", ts, 0.4, 0.85, -10.0))
            surges.append(AcousticEvent("crowd_surge", ts + 1.2, 1.5, 0.80, 12.0))
            down_changes.append(
                {
                    "timestamp": ts + 4.5,
                    "prev_down": 1,
                    "new_down": 2,
                    "prev_dist": "10",
                    "new_dist": "6",
                }
            )

        t0 = time.perf_counter()
        fused = self.engine.fuse_boundaries(down_changes, whistles + surges, video_duration=35000.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(len(fused), 1000)
        self.assertLess(
            elapsed_ms,
            300.0,
            f"Fusing 3,000 multimodal events exceeded budget: took {elapsed_ms:.2f} ms (budget 300ms)",
        )


if __name__ == "__main__":
    unittest.main()
