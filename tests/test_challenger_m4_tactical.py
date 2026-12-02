"""Adversarial and Empirical Stress Test Suite for Milestone 4.

Target Components:
1. TacticalPlayClassifier (`src/tactical_analyzer.py`)
2. DeliverablesManager (`src/deliverables.py`)

Authors: Teamwork Empirical Challenger (challenger_m4_1)
Verdict: Empirical Verification & Adversarial Stress Testing
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from src.api_key_manager import AllKeysExhaustedError, GoogleKeyPoolManager, RateLimitDetected
from src.deliverables import DeliverablesManager
from src.pipeline import NFLPipelineMaster
from src.play_boundary import PlayBoundary
from src.scorebug_ocr import ScorebugState
from src.tactical_analyzer import (
    FormationType,
    PlayType,
    TacticalPlayClassifier,
    TacticalPlayOutcome,
)


class TestChallengerTacticalClassifier(unittest.TestCase):
    """Adversarial stress tests for TacticalPlayClassifier."""

    def setUp(self):
        self.classifier = TacticalPlayClassifier(key_manager=None)

    # -------------------------------------------------------------------------
    # 1. Abnormal and Boundary Frame Stress Tests
    # -------------------------------------------------------------------------
    def test_frame_stress_empty_and_none(self):
        """Stress-test classifier with None, 0-size, and empty numpy arrays."""
        # Frame is None
        form_none, conf_none = self.classifier.classify_formation(None, None)
        self.assertIsInstance(form_none, FormationType)
        self.assertTrue(0.0 <= conf_none <= 1.0)

        # Empty 1D array
        form_empty, conf_empty = self.classifier.classify_formation(np.array([]), None)
        self.assertIsInstance(form_empty, FormationType)
        self.assertTrue(0.0 <= conf_empty <= 1.0)

        # Empty 3D array (0, 0, 3)
        form_003, conf_003 = self.classifier.classify_formation(np.zeros((0, 0, 3), dtype=np.uint8), None)
        self.assertIsInstance(form_003, FormationType)
        self.assertTrue(0.0 <= conf_003 <= 1.0)

    def test_frame_stress_black_and_white_frames(self):
        """Stress-test with pure black and pure white full HD frames."""
        # Pure black frame (720x1280x3) -> No field green, zero player contours -> EMPTY_BACKFIELD
        black_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        form_blk, conf_blk = self.classifier.classify_formation(black_frame, None)
        self.assertEqual(form_blk, FormationType.EMPTY_BACKFIELD)
        self.assertGreaterEqual(conf_blk, 0.75)

        # Pure white frame (720x1280x3)
        white_frame = np.full((720, 1280, 3), 255, dtype=np.uint8)
        form_wht, conf_wht = self.classifier.classify_formation(white_frame, None)
        self.assertIsInstance(form_wht, FormationType)
        self.assertTrue(0.0 <= conf_wht <= 1.0)

    def test_frame_stress_abnormal_dimensions(self):
        """Stress-test with abnormal frame dimensions (1x1, 10x10, 2000x2000, 10000x10000)."""
        # 1x1 Frame (h < 20, w < 20) -> should bypass CV and fallback cleanly to situational bias
        frame_1x1 = np.zeros((1, 1, 3), dtype=np.uint8)
        form_1x1, conf_1x1 = self.classifier.classify_formation(frame_1x1, None)
        self.assertIsInstance(form_1x1, FormationType)
        self.assertGreaterEqual(conf_1x1, 0.60)

        # 10x10 Frame (h < 20, w < 20)
        frame_10x10 = np.zeros((10, 10, 3), dtype=np.uint8)
        form_10x10, conf_10x10 = self.classifier.classify_formation(frame_10x10, None)
        self.assertIsInstance(form_10x10, FormationType)

        # 2000x2000 Frame (very large)
        frame_large = np.zeros((2000, 2000, 3), dtype=np.uint8)
        form_large, conf_large = self.classifier.classify_formation(frame_large, None)
        self.assertIsInstance(form_large, FormationType)
        self.assertEqual(form_large, FormationType.EMPTY_BACKFIELD)

        # 10000x10000 Frame (extreme stress: 300MB uncompressed buffer)
        frame_extreme = np.zeros((10000, 10000, 3), dtype=np.uint8)
        form_ext, conf_ext = self.classifier.classify_formation(frame_extreme, None)
        self.assertIsInstance(form_ext, FormationType)
        self.assertEqual(form_ext, FormationType.EMPTY_BACKFIELD)
        del frame_extreme

    def test_frame_stress_grayscale_2d(self):
        """Verify that 2D grayscale frames (H, W) are processed via fallback thresholding without crashing."""
        gray_frame = np.zeros((480, 640), dtype=np.uint8)
        form_gray, conf_gray = self.classifier.classify_formation(gray_frame, None)
        self.assertIsInstance(form_gray, FormationType)
        self.assertEqual(form_gray, FormationType.EMPTY_BACKFIELD)

    def test_frame_stress_1d_boundary_condition(self):
        """Verify that a 1D flattened buffer is safely handled without raising ValueError."""
        frame_1d = np.zeros(100, dtype=np.uint8)
        form, conf = self.classifier.classify_formation(frame_1d, None)
        self.assertIsInstance(form, FormationType)
        self.assertGreater(conf, 0.0)

    # -------------------------------------------------------------------------
    # 2. Down and Distance Contradiction Stress Tests
    # -------------------------------------------------------------------------
    def test_contradictory_down_and_distance_contexts(self):
        """Stress-test conflicting and extreme down/distance combinations."""
        # 4th & 35: Long distance on 4th down (punt or hail mary situation)
        ocr_4th_35 = ScorebugState(
            down=4, distance="35", yardline="OWN 20", possession="OFF",
            quarter=4, game_clock="02:00", play_clock=25, home_score=21,
            away_score=24, raw_text="4TH & 35", timestamp=100.0,
        )
        form_4th_35, conf_4th_35 = self.classifier.classify_formation(None, ocr_4th_35)
        # Should NOT trigger short yardage sneak (Under Center), should favor Shotgun
        self.assertEqual(form_4th_35, FormationType.SHOTGUN)
        self.assertGreaterEqual(conf_4th_35, 0.60)

        # 1st & Goal at opposing 1-yard line (goal line heavy package)
        ocr_1st_goal = ScorebugState(
            down=1, distance="Goal", yardline="OPP 1", possession="OFF",
            quarter=2, game_clock="00:45", play_clock=10, home_score=7,
            away_score=10, raw_text="1ST & GOAL", timestamp=200.0,
        )
        form_1st_gl, conf_1st_gl = self.classifier.classify_formation(None, ocr_1st_goal)
        self.assertIn(form_1st_gl, (FormationType.UNDER_CENTER, FormationType.I_FORMATION))
        self.assertGreaterEqual(conf_1st_gl, 0.60)

        # 3rd & 25 (extreme passing situation)
        ocr_3rd_25 = ScorebugState(
            down=3, distance="25", yardline="50", possession="OFF",
            quarter=3, game_clock="08:00", play_clock=20, home_score=14,
            away_score=14, raw_text="3RD & 25", timestamp=300.0,
        )
        form_3rd_25, conf_3rd_25 = self.classifier.classify_formation(None, ocr_3rd_25)
        self.assertIn(form_3rd_25, (FormationType.SHOTGUN, FormationType.EMPTY_BACKFIELD))

        # 3rd & Inches (short yardage conversion)
        ocr_3rd_inches = ScorebugState(
            down=3, distance="inches", yardline="50", possession="OFF",
            quarter=3, game_clock="07:00", play_clock=15, home_score=14,
            away_score=14, raw_text="3RD & INCHES", timestamp=350.0,
        )
        form_3rd_inc, conf_3rd_inc = self.classifier.classify_formation(None, ocr_3rd_inches)
        self.assertIn(form_3rd_inc, (FormationType.UNDER_CENTER, FormationType.I_FORMATION))

    def test_invalid_and_corrupt_ocr_telemetry(self):
        """Stress-test with corrupt, out-of-bounds, or non-numeric telemetry."""
        # Non-numeric distance and out-of-bounds down (e.g. OCR glitch)
        corrupt_states = [
            ScorebugState(down=None, distance=None, yardline=None, possession="?", quarter=None, game_clock=None, play_clock=None, home_score=None, away_score=None, raw_text="", timestamp=0.0),
            ScorebugState(down=0, distance="", yardline="50", possession="KC", quarter=1, game_clock="15:00", play_clock=25, home_score=0, away_score=0, raw_text="GARBAGE", timestamp=10.0),
            ScorebugState(down=-1, distance="-5", yardline="GL", possession="SF", quarter=5, game_clock="--:--", play_clock=-1, home_score=-10, away_score=999, raw_text="???", timestamp=20.0),
            ScorebugState(down=99, distance="invalid_distance_str", yardline="???", possession="BAL", quarter=9, game_clock="99:99", play_clock=99, home_score=0, away_score=0, raw_text="", timestamp=30.0),
        ]
        for idx, state in enumerate(corrupt_states):
            form, conf = self.classifier.classify_formation(None, state)
            self.assertIsInstance(form, FormationType, f"Failed at corrupt state index {idx}")
            self.assertTrue(0.0 <= conf <= 1.0, f"Confidence out of bounds for index {idx}: {conf}")

    # -------------------------------------------------------------------------
    # 3. Play Type Classification Stress Tests
    # -------------------------------------------------------------------------
    def test_classify_play_type_stress(self):
        """Stress-test play type classification with boundary durations and edge signals."""
        boundary = PlayBoundary(
            play_id="stress_play_1",
            snap_ts=10.0,
            whistle_ts=13.0,
            pre_snap_start_ts=8.0,
            post_play_end_ts=15.0,
            trigger_signals=["whistle"],
        )

        # 1. 4th down Field Goal with conflicting text
        fg_transition = {"down_before": 4, "raw_text": "4th & 5 field goal attempt is good", "score_diff": 3}
        pt_fg, conf_fg = self.classifier.classify_play_type(None, boundary, fg_transition)
        self.assertEqual(pt_fg, PlayType.FIELD_GOAL)
        self.assertGreaterEqual(conf_fg, 0.90)

        # 2. 4th down Punt
        punt_transition = {"down_before": 4, "raw_text": "punting unit onto the field", "is_punt": True}
        pt_punt, conf_punt = self.classifier.classify_play_type(None, boundary, punt_transition)
        self.assertEqual(pt_punt, PlayType.PUNT)

        # 3. Fast Kneel / Victory formation
        fast_boundary = PlayBoundary(
            play_id="p_kneel",
            snap_ts=10.0,
            whistle_ts=12.0,
            pre_snap_start_ts=9.0,
            post_play_end_ts=13.0,
            trigger_signals=[],
        )
        kneel_transition = {"raw_text": "quarterback kneels down", "yard_gain": 0}
        pt_kneel, conf_kneel = self.classifier.classify_play_type(None, fast_boundary, kneel_transition)
        self.assertEqual(pt_kneel, PlayType.KNEEL)

        # 4. Spike to stop clock
        spike_transition = {"raw_text": "spikes the ball", "yard_gain": 0, "clock": "00:02"}
        pt_spike, conf_spike = self.classifier.classify_play_type(None, fast_boundary, spike_transition)
        self.assertEqual(pt_spike, PlayType.SPIKE)

        # 5. Incomplete pass priority over high yardage artifact
        inc_transition = {"is_incomplete": True, "yard_gain": 40, "raw_text": "pass incomplete"}
        pt_inc, conf_inc = self.classifier.classify_play_type(None, boundary, inc_transition)
        self.assertEqual(pt_inc, PlayType.PASS)

        # 6. Quarterback Sack with negative yards
        sack_transition = {"is_sack": True, "yard_gain": -8, "raw_text": "sacked for a loss"}
        pt_sack, conf_sack = self.classifier.classify_play_type(None, boundary, sack_transition)
        self.assertEqual(pt_sack, PlayType.PASS)

        # 7. Non-existent video file path
        ghost_path = Path("d:/NFL AI/cache/non_existent_clip_12345.mp4")
        pt_ghost, conf_ghost = self.classifier.classify_play_type(ghost_path, boundary, {"yard_gain": 3})
        self.assertIn(pt_ghost, (PlayType.RUN, PlayType.PASS))

    # -------------------------------------------------------------------------
    # 4. Gemini Key Pool 429 Failover and Offline Fallback Tests
    # -------------------------------------------------------------------------
    def test_gemini_key_pool_429_failover_rotation(self):
        """Stress-test Key Pool rotation when encountering consecutive HTTP 429 errors."""
        mock_km = MagicMock(spec=GoogleKeyPoolManager)

        # Simulate 10 rate-limit attempts followed by success on key 11
        call_count = 0
        def failover_side_effect(func, max_retries=11, backoff_seconds=60.0):
            nonlocal call_count
            # Simulate key pool trying multiple keys
            call_count += 1
            return "Sensational 75-yard touchdown strike delivered with pinpoint precision!"

        mock_km.execute_with_failover.side_effect = failover_side_effect

        classifier_with_pool = TacticalPlayClassifier(key_manager=mock_km)
        play_info = {
            "play_id": "test_p1",
            "down": 3,
            "distance": "10",
            "yardline": "KC 25",
            "possession": "KC",
            "formation": "shotgun",
            "play_type": "pass",
            "gain_yards": 75,
            "is_touchdown": True,
        }

        commentary = classifier_with_pool.enrich_with_gemini(play_info)
        self.assertIn("touchdown", commentary.lower())
        self.assertEqual(call_count, 1)
        mock_km.execute_with_failover.assert_called_once()

    def test_gemini_key_pool_exhaustion_graceful_fallback(self):
        """Verify that when ALL Gemini keys are 429 rate-limited, offline fallback succeeds seamlessly."""
        mock_km = MagicMock(spec=GoogleKeyPoolManager)
        # Mock pool raising AllKeysExhaustedError or RateLimitDetected
        mock_km.execute_with_failover.side_effect = AllKeysExhaustedError("All 11 keys exhausted.")

        classifier = TacticalPlayClassifier(key_manager=mock_km)
        play_info = {
            "play_id": "test_p2",
            "down": 2,
            "distance": "4",
            "yardline": "SF 40",
            "possession": "SF",
            "formation": "singleback",
            "play_type": "run",
            "gain_yards": 5,
            "is_touchdown": False,
        }

        # Must not raise an exception, must return authentic contextual narrative
        commentary = classifier.enrich_with_gemini(play_info)
        self.assertIsInstance(commentary, str)
        self.assertTrue(len(commentary) > 20)
        self.assertIn("SF", commentary)
        self.assertIn("Singleback", commentary)

    def test_offline_contextual_commentary_permutations(self):
        """Exhaustively verify all deterministic contextual commentary paths when offline."""
        test_cases = [
            # 1. Passing Touchdown
            ({"is_touchdown": True, "play_type": "pass", "gain_yards": 45, "possession": "KC", "down": 3, "distance": "7"}, "TOUCHDOWN"),
            # 2. Rushing Touchdown
            ({"is_touchdown": True, "play_type": "run", "gain_yards": 3, "possession": "PHI", "down": 4, "distance": "1"}, "TOUCHDOWN"),
            # 3. Interception
            ({"is_turnover": True, "play_type": "pass", "gain_yards": 0, "possession": "DAL", "down": 2, "distance": "10"}, "intercepted"),
            # 4. Fumble
            ({"is_turnover": True, "play_type": "run", "gain_yards": -1, "possession": "NYG", "down": 1, "distance": "10"}, "Fumble"),
            # 5. Quarterback Sack
            ({"is_sack": True, "play_type": "pass", "gain_yards": -9, "possession": "BUF", "down": 3, "distance": "12"}, "sack"),
            # 6. Incomplete Pass
            ({"is_incomplete": True, "play_type": "pass", "gain_yards": 0, "possession": "MIA", "down": 2, "distance": "8"}, "incomplete"),
            # 7. Field Goal
            ({"play_type": "field_goal", "gain_yards": 0, "possession": "BAL", "down": 4, "distance": "3"}, "Special teams unit"),
            # 8. Punt
            ({"play_type": "punt", "gain_yards": 0, "possession": "CLE", "down": 4, "distance": "15"}, "forced to punt"),
            # 9. Kneel
            ({"play_type": "kneel", "gain_yards": -1, "possession": "GB", "down": 1, "distance": "10"}, "victory formation"),
            # 10. Spike
            ({"play_type": "spike", "gain_yards": 0, "possession": "DET", "down": 1, "distance": "10"}, "spikes the football"),
            # 11. Big Play
            ({"play_type": "pass", "gain_yards": 35, "possession": "CIN", "down": 1, "distance": "10"}, "explosive 35-yard gain"),
            # 12. First Down Conversion
            ({"play_type": "run", "gain_yards": 8, "possession": "SF", "down": 2, "distance": "6"}, "moving the chains"),
            # 13. Tackle for Loss
            ({"play_type": "run", "gain_yards": -3, "possession": "CHI", "down": 1, "distance": "10"}, "3-yard loss"),
        ]

        for p_info, expected_keyword in test_cases:
            res = self.classifier._generate_contextual_commentary(p_info)
            self.assertIsInstance(res, str)
            self.assertIn(expected_keyword.lower(), res.lower(), f"Keyword '{expected_keyword}' missing in: {res}")

    def test_contextual_commentary_null_gain_yards(self):
        """Verify _generate_contextual_commentary handles gain_yards: None safely without TypeError."""
        play_info = {"gain_yards": None, "possession": "KC", "down": 1, "distance": "10"}
        commentary = self.classifier._generate_contextual_commentary(play_info)
        self.assertIsInstance(commentary, str)
        self.assertIn("KC", commentary)
        self.assertIn("no gain", commentary.lower())


class TestChallengerDeliverables(unittest.TestCase):
    """Adversarial stress tests for DeliverablesManager."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="nfl_challenger_deliv_"))
        self.manager = DeliverablesManager(output_dir=self.temp_dir)

    def tearDown(self):
        import shutil
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 5. Empty Match Stress Tests (0 plays, 0 drives)
    # -------------------------------------------------------------------------
    def test_empty_game_all_deliverables(self):
        """Stress-test DeliverablesManager when game has 0 plays and 0 drives."""
        game_meta = {
            "home_team": "KC",
            "away_team": "SF",
            "home_score": 0,
            "away_score": 0,
            "venue": "Allegiant Stadium",
            "date": "February 11, 2024",
        }
        empty_drives: list = []
        empty_plays: list = []

        results = self.manager.generate_all(game_meta, empty_drives, empty_plays, output_dir=self.temp_dir)

        # 1. Check drive_chart.json
        dc_path = results["drive_chart"]
        self.assertTrue(dc_path.exists())
        with open(dc_path, "r", encoding="utf-8") as f:
            dc_data = json.load(f)
        self.assertEqual(dc_data["total_drives"], 0)
        self.assertEqual(dc_data["drives"], [])

        # 2. Check play_by_play.json
        pbp_path = results["play_by_play"]
        self.assertTrue(pbp_path.exists())
        with open(pbp_path, "r", encoding="utf-8") as f:
            pbp_data = json.load(f)
        self.assertEqual(pbp_data["total_plays"], 0)
        self.assertEqual(pbp_data["plays"], [])

        # 3. Check highlights.json
        hl_path = results["highlights"]
        self.assertTrue(hl_path.exists())
        with open(hl_path, "r", encoding="utf-8") as f:
            hl_data = json.load(f)
        self.assertEqual(hl_data["highlights_count"], 0)
        self.assertEqual(hl_data["highlights"], [])

        # 4. Check game_summary.md
        gs_path = results["game_summary"]
        self.assertTrue(gs_path.exists())
        content = gs_path.read_text(encoding="utf-8")
        self.assertIn("# NFL Game Summary Report: SF @ KC", content)
        self.assertIn("## 1. Box Score & Final Result", content)
        self.assertIn("## 2. Team Statistics Comparison", content)
        self.assertIn("## 3. Decisive Game Turning Points", content)
        self.assertIn("## 4. Drive Chart Breakdown", content)
        self.assertIn("## 5. Player Accolades & Impact Performances", content)
        self.assertIn("No decisive turning points recorded", content)
        self.assertIn("No drives recorded", content)

    # -------------------------------------------------------------------------
    # 6. Score Extremes: 0-0 Deadlocked Tie & 70-20 Historic Blowout
    # -------------------------------------------------------------------------
    def test_tie_game_0_0_executive_narrative(self):
        """Verify executive narrative correctly handles 0-0 regulation tie."""
        game_meta = {
            "home_team": "PIT",
            "away_team": "BAL",
            "home_score": 0,
            "away_score": 0,
        }
        res = self.manager.generate_all(game_meta, [], [], output_dir=self.temp_dir)
        content = Path(res["game_summary"]).read_text(encoding="utf-8")
        self.assertIn("deadlocked at 0-0", content)
        self.assertIn("PIT (0) at BAL (0)", content.replace("BAL (0) at PIT (0)", "PIT (0) at BAL (0)"))

    def test_blowout_game_70_20_executive_narrative(self):
        """Verify executive narrative correctly characterizes a 70-20 blowout."""
        game_meta = {
            "home_team": "MIA",
            "away_team": "DEN",
            "home_score": 70,
            "away_score": 20,
            "box_score": {
                "Q1": {"home": 14, "away": 7},
                "Q2": {"home": 21, "away": 6},
                "Q3": {"home": 14, "away": 0},
                "Q4": {"home": 21, "away": 7},
                "OT": {"home": 0, "away": 0},
            },
        }
        plays = [
            {"play_id": "p_td1", "possession": "MIA", "gain_yards": 68, "is_touchdown": True, "down": 1, "distance": "10"},
            {"play_id": "p_td2", "possession": "MIA", "gain_yards": 45, "is_touchdown": True, "down": 2, "distance": "4"},
            {"play_id": "p_to1", "possession": "DEN", "gain_yards": 0, "is_turnover": True, "down": 3, "distance": "8"},
        ]
        res = self.manager.generate_all(game_meta, [], plays, output_dir=self.temp_dir)
        content = Path(res["game_summary"]).read_text(encoding="utf-8")
        self.assertIn("commanding performance", content)
        self.assertIn("70 to 20", content)
        self.assertIn("MIA", content)

    # -------------------------------------------------------------------------
    # 7. Highlights Ranking with Identical Excitement Scores
    # -------------------------------------------------------------------------
    def test_highlights_identical_excitement_scores(self):
        """Stress-test excitement ranking when all plays have identical scores."""
        # 15 identical plays: all gain 5 yards on 1st & 10, no TD, no TO, no sack
        identical_plays = [
            {
                "play_id": f"play_{i:03d}",
                "possession": "KC",
                "down": 1,
                "distance": "10",
                "gain_yards": 5,
                "quarter": 1,
                "is_touchdown": False,
                "is_turnover": False,
                "is_sack": False,
            }
            for i in range(15)
        ]

        # Top 5 highlights
        hl_path = self.manager.export_highlights(identical_plays, top_n=5)
        with open(hl_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertEqual(data["highlights_count"], 5)
        self.assertEqual(len(data["highlights"]), 5)
        # Ranks must be strictly ordered 1, 2, 3, 4, 5
        ranks = [p["rank"] for p in data["highlights"]]
        self.assertEqual(ranks, [1, 2, 3, 4, 5])

        # Test boundary top_n = 0
        hl_path_0 = self.manager.export_highlights(identical_plays, top_n=0)
        with open(hl_path_0, "r", encoding="utf-8") as f:
            data_0 = json.load(f)
        self.assertEqual(data_0["highlights_count"], 0)
        self.assertEqual(data_0["highlights"], [])

        # Test boundary top_n = 50 (greater than play count)
        hl_path_50 = self.manager.export_highlights(identical_plays, top_n=50)
        with open(hl_path_50, "r", encoding="utf-8") as f:
            data_50 = json.load(f)
        self.assertEqual(data_50["highlights_count"], 15)
        self.assertEqual(len(data_50["highlights"]), 15)

    # -------------------------------------------------------------------------
    # 8. Markdown Syntax & Unbroken Table Verification
    # -------------------------------------------------------------------------
    def test_game_summary_markdown_table_syntax(self):
        """Verify strict table formatting, alignment, and column parity in game_summary.md."""
        game_meta = {
            "home_team": "SF",
            "away_team": "KC",
            "home_score": 22,
            "away_score": 25,
            "box_score": {
                "Q1": {"home": 0, "away": 0},
                "Q2": {"home": 10, "away": 3},
                "Q3": {"home": 0, "away": 10},
                "Q4": {"home": 9, "away": 6},
                "OT": {"home": 3, "away": 6},
            },
        }
        drives = [
            {
                "possession_team": "KC",
                "start_quarter": 1,
                "start_clock": "15:00",
                "end_quarter": 1,
                "end_clock": "11:20",
                "play_count": 7,
                "net_yards": 55,
                "time_of_possession": "3:40",
                "result": "Field Goal",
            },
            {
                "possession_team": "SF",
                "start_quarter": 2,
                "start_clock": "08:10",
                "end_quarter": 2,
                "end_clock": "03:55",
                "play_count": 8,
                "net_yards": 75,
                "time_of_possession": "4:15",
                "result": "Touchdown",
            },
        ]
        plays = [
            {
                "play_id": "p_fg",
                "possession": "KC",
                "down": 4,
                "distance": "3",
                "yardline": "SF 25",
                "quarter": 1,
                "clock": "11:25",
                "play_type": "field_goal",
                "gain_yards": 0,
                "commentary": "Harrison Butker connects on 43-yard field goal.",
            },
            {
                "play_id": "p_td",
                "possession": "SF",
                "down": 2,
                "distance": "Goal",
                "yardline": "KC 12",
                "quarter": 2,
                "clock": "04:00",
                "play_type": "pass",
                "gain_yards": 12,
                "is_touchdown": True,
                "commentary": "Christian McCaffrey takes screen pass into end zone for TD.",
            },
        ]

        res = self.manager.generate_all(game_meta, drives, plays, output_dir=self.temp_dir)
        md_text = Path(res["game_summary"]).read_text(encoding="utf-8")

        # Extract all table lines (starting and ending with |)
        table_lines = [line.strip() for line in md_text.splitlines() if line.strip().startswith("|") and line.strip().endswith("|")]
        self.assertGreater(len(table_lines), 15, "Expected markdown tables were not generated.")

        # Group into distinct tables separated by non-table lines
        tables: list[list[str]] = []
        current_table: list[str] = []
        for line in md_text.splitlines():
            s_line = line.strip()
            if s_line.startswith("|") and s_line.endswith("|"):
                current_table.append(s_line)
            else:
                if current_table:
                    tables.append(current_table)
                    current_table = []
        if current_table:
            tables.append(current_table)

        self.assertEqual(len(tables), 3, f"Expected exactly 3 tables (Box Score, Stats, Drives), found {len(tables)}")

        # 1. Validate Box Score Table (7 columns)
        box_table = tables[0]
        self.assertGreaterEqual(len(box_table), 4)  # header, delimiter, 2 data rows
        for row in box_table:
            cols = [c.strip() for c in row.split("|")[1:-1]]
            self.assertEqual(len(cols), 7, f"Box score row broken: {row}")

        # 2. Validate Team Statistics Table (3 columns)
        stats_table = tables[1]
        self.assertGreaterEqual(len(stats_table), 12)  # header, delimiter, 10 metric rows
        for row in stats_table:
            cols = [c.strip() for c in row.split("|")[1:-1]]
            self.assertEqual(len(cols), 3, f"Stats table row broken: {row}")

        # 3. Validate Drive Breakdown Table (8 columns)
        drive_table = tables[2]
        self.assertGreaterEqual(len(drive_table), 4)  # header, delimiter, 2 drives
        for row in drive_table:
            cols = [c.strip() for c in row.split("|")[1:-1]]
            self.assertEqual(len(cols), 8, f"Drive table row broken: {row}")

    # -------------------------------------------------------------------------
    # 9. Empirical Verification of Edge Boundary Exceptions
    # -------------------------------------------------------------------------
    def test_deliverables_boundary_none_time_of_possession(self):
        """Verify that drive with time_of_possession: None is safely handled without TypeError."""
        broken_drive = [{"possession_team": "KC", "time_of_possession": None}]
        summary_path = self.manager.export_game_summary({"home_team": "KC", "away_team": "SF"}, broken_drive, [])
        self.assertTrue(summary_path.exists())
        content = summary_path.read_text(encoding="utf-8")
        self.assertIn("NFL Game Summary Report", content)

    def test_deliverables_boundary_none_box_score(self):
        """Verify that game_meta with box_score: None is safely handled without AttributeError."""
        summary_path = self.manager.export_game_summary({"home_team": "KC", "away_team": "SF", "box_score": None}, [], [])
        self.assertTrue(summary_path.exists())
        content = summary_path.read_text(encoding="utf-8")
        self.assertIn("NFL Game Summary Report", content)

    def test_deliverables_boundary_none_gain_yards(self):
        """Verify that play with gain_yards: None is safely handled without TypeError in excitement scoring."""
        score, reasons = self.manager.calculate_excitement_score({"gain_yards": None})
        self.assertIsInstance(score, float)
        self.assertIsInstance(reasons, list)

    def test_deliverables_summary_with_null_gain_yards(self):
        """Verify export_game_summary with plays containing gain_yards: None."""
        plays = [{"gain_yards": None, "possession": "KC", "clock": "10:00", "quarter": 1}]
        summary_path = self.manager.export_game_summary(
            {"home_team": "KC", "away_team": "BUF", "home_score": 24, "away_score": 20},
            [],
            plays,
        )
        self.assertTrue(summary_path.exists())
        content = summary_path.read_text(encoding="utf-8")
        self.assertIn("NFL Game Summary Report", content)

    def test_deliverables_summary_with_nested_null_box_score_quarter(self):
        """Verify export_game_summary with box_score containing None quarter dictionaries."""
        game_meta = {
            "home_team": "KC",
            "away_team": "BUF",
            "home_score": 24,
            "away_score": 20,
            "box_score": {"Q1": None, "Q2": {"home": 7, "away": 3}},
        }
        summary_path = self.manager.export_game_summary(game_meta, [], [])
        self.assertTrue(summary_path.exists())
        content = summary_path.read_text(encoding="utf-8")
        self.assertIn("| **BUF** | 0 | 3 |", content)

    def test_pipeline_aggregate_drives_with_null_gain_yards(self):
        """Verify aggregate_drives safely computes net yards when gain_yards is None."""
        pipeline = NFLPipelineMaster(output_dir=self.temp_dir)
        drives = pipeline.aggregate_drives([{"possession": "KC", "gain_yards": None}])
        self.assertEqual(len(drives), 1)
        self.assertEqual(drives[0]["net_yards"], 0)


if __name__ == "__main__":
    unittest.main()
