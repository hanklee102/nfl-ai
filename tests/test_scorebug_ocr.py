"""Unit and Integration Tests for Scorebug OCR & Down Transition State Machine."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np

from config.settings import settings
from src.scorebug_ocr import ScorebugOCREngine, ScorebugState


class TestScorebugOCR(unittest.TestCase):
    """Test suite for ScorebugState, ScorebugOCREngine, and regex parsers."""

    def setUp(self):
        self.engine = ScorebugOCREngine(
            gpu=False,
            cache_dir=settings.EASYOCR_CACHE_DIR,
            confidence_threshold=0.35,
        )

    def test_scorebug_state_dataclass(self):
        """Verify ScorebugState fields and formatted down_distance_str."""
        state = ScorebugState(
            down=3,
            distance="Goal",
            yardline="KC 5",
            possession="KC",
            quarter=4,
            game_clock="01:45",
            play_clock=12,
            home_score=27,
            away_score=24,
            raw_text="KC 27 SF 24 3rd & Goal Q4 01:45",
            timestamp=125.4,
        )
        self.assertEqual(state.down_distance_str, "3rd & Goal")
        d = state.to_dict()
        self.assertEqual(d["down"], 3)
        self.assertEqual(d["distance"], "Goal")
        self.assertEqual(d["home_score"], 27)

        none_state = ScorebugState(
            down=None,
            distance=None,
            yardline=None,
            possession=None,
            quarter=None,
            game_clock=None,
            play_clock=None,
            home_score=None,
            away_score=None,
            raw_text="",
            timestamp=0.0,
        )
        self.assertIsNone(none_state.down_distance_str)

    def test_cache_directory_redirection(self):
        """Verify EasyOCR module path is directed to D: cache."""
        self.assertEqual(os.environ.get("EASYOCR_MODULE_PATH"), str(settings.EASYOCR_CACHE_DIR))

    def test_parse_down_and_distance_variations(self):
        """Verify parsing across various standard broadcast down & distance notations."""
        cases = [
            ("1st & 10", (1, "10")),
            ("2nd & 4", (2, "4")),
            ("3rd & Goal", (3, "Goal")),
            ("3RD & GL", (3, "Goal")),
            ("4th & Inches", (4, "Inches")),
            ("4th & Inch", (4, "Inches")),
            ("1st and 10", (1, "10")),
            ("2ND & 5", (2, "5")),
            ("3rd & 12", (3, "12")),
            ("4TH & 1", (4, "1")),
            ("1 & 10", (1, "10")),
            ("Just team logos and stats", (None, None)),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                res = self.engine.parse_down_and_distance(text)
                self.assertEqual(res, expected)

    def test_parse_game_clock(self):
        """Verify parsing game clock in mm:ss format."""
        self.assertEqual(self.engine.parse_game_clock("Q2 14:52 3rd & 2"), "14:52")
        self.assertEqual(self.engine.parse_game_clock("2:00 TWO MINUTE WARNING"), "02:00")
        self.assertEqual(self.engine.parse_game_clock("FINAL SECONDS 0:03"), "00:03")
        self.assertIsNone(self.engine.parse_game_clock("NO CLOCK DISPLAYED"))

    def test_parse_quarter(self):
        """Verify quarter recognition from Q1 through OT."""
        self.assertEqual(self.engine.parse_quarter("Q1 15:00"), 1)
        self.assertEqual(self.engine.parse_quarter("1st Qtr 10:20"), 1)
        self.assertEqual(self.engine.parse_quarter("Q2 04:15"), 2)
        self.assertEqual(self.engine.parse_quarter("3rd Quarter"), 3)
        self.assertEqual(self.engine.parse_quarter("Q4 00:30"), 4)
        self.assertEqual(self.engine.parse_quarter("OT 12:00"), 5)
        self.assertIsNone(self.engine.parse_quarter("PREGAME"))

    def test_parse_play_clock(self):
        """Verify play clock parsing."""
        self.assertEqual(self.engine.parse_play_clock("14:52 25", game_clock="14:52"), 25)
        self.assertEqual(self.engine.parse_play_clock("40", game_clock=None), 40)
        self.assertEqual(self.engine.parse_play_clock("7", game_clock=None), 7)

    def test_parse_yardline(self):
        """Verify yardline detection."""
        self.assertEqual(self.engine.parse_yardline("KC 35 1st & 10"), "KC 35")
        self.assertEqual(self.engine.parse_yardline("SF 42 2nd & 8"), "SF 42")
        self.assertEqual(self.engine.parse_yardline("BALL ON 50 YARD"), "50")
        self.assertIsNone(self.engine.parse_yardline("NO YARDLINE HERE"))

    def test_parse_scores(self):
        """Verify score extraction."""
        self.assertEqual(self.engine.parse_scores("KC 24 SF 21"), (24, 21))
        self.assertEqual(self.engine.parse_scores("27 - 20"), (27, 20))

    def test_detect_scorebug_region(self):
        """Verify bounding box calculation for 1080p frame."""
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        ymin, xmin, ymax, xmax = self.engine.detect_scorebug_region(frame, region_type="bottom")
        self.assertEqual(ymin, int(0.80 * 1080))
        self.assertEqual(ymax, int(0.98 * 1080))
        self.assertEqual(xmin, int(0.04 * 1920))
        self.assertEqual(xmax, int(0.96 * 1920))

        ymin_top, xmin_top, ymax_top, xmax_top = self.engine.detect_scorebug_region(frame, region_type="top")
        self.assertEqual(ymin_top, int(0.02 * 1080))
        self.assertEqual(ymax_top, int(0.18 * 1080))

    def test_preprocess_roi(self):
        """Verify ROI enhancement produces single-channel enhanced image."""
        roi = np.full((100, 300, 3), 120, dtype=np.uint8)
        enhanced = self.engine.preprocess_roi(roi)
        self.assertEqual(len(enhanced.shape), 2)
        self.assertEqual(enhanced.shape, (100, 300))

    def test_extract_scorebug_state_with_mock_reader(self):
        """Verify end-to-end state extraction using a mocked EasyOCR reader output."""
        mock_reader = MagicMock()
        mock_reader.readtext.return_value = [
            ([[0, 0], [50, 0], [50, 20], [0, 20]], "KC 24", 0.98),
            ([[60, 0], [110, 0], [110, 20], [60, 20]], "SF 21", 0.97),
            ([[120, 0], [200, 0], [200, 20], [120, 20]], "2nd & 4", 0.95),
            ([[210, 0], [280, 0], [280, 20], [210, 20]], "Q3 08:30", 0.92),
            ([[290, 0], [350, 0], [350, 20], [290, 20]], "KC 38", 0.89),
        ]

        engine = ScorebugOCREngine(
            gpu=False,
            reader=mock_reader,
            confidence_threshold=0.35,
        )

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        state = engine.extract_scorebug_state(frame, timestamp=45.2)

        self.assertIsNotNone(state)
        self.assertEqual(state.down, 2)
        self.assertEqual(state.distance, "4")
        self.assertEqual(state.down_distance_str, "2nd & 4")
        self.assertEqual(state.quarter, 3)
        self.assertEqual(state.game_clock, "08:30")
        self.assertEqual(state.possession, "KC")
        self.assertEqual(state.yardline, "KC 38")
        self.assertEqual(state.home_score, 24)
        self.assertEqual(state.away_score, 21)
        self.assertEqual(state.timestamp, 45.2)

    def test_detect_down_transitions(self):
        """Verify down transition tracking detects snap candidates accurately."""
        states = [
            ScorebugState(1, "10", "KC 25", "KC", 1, "15:00", 25, 0, 0, "1st & 10", 5.0),
            ScorebugState(1, "10", "KC 25", "KC", 1, "14:55", 20, 0, 0, "1st & 10", 10.0),
            ScorebugState(2, "4", "KC 31", "KC", 1, "14:20", 30, 0, 0, "2nd & 4", 22.0),
            ScorebugState(3, "1", "KC 34", "KC", 1, "13:50", 15, 0, 0, "3rd & 1", 45.0),
            ScorebugState(1, "10", "KC 37", "KC", 1, "13:10", 40, 0, 0, "1st & 10", 68.0),
        ]

        transitions = self.engine.detect_down_transitions(states)
        self.assertEqual(len(transitions), 3)

        # Transition 1: 1st & 10 -> 2nd & 4 at 22.0s
        self.assertEqual(transitions[0]["timestamp"], 22.0)
        self.assertEqual(transitions[0]["prev_down"], 1)
        self.assertEqual(transitions[0]["new_down"], 2)

        # Transition 2: 2nd & 4 -> 3rd & 1 at 45.0s
        self.assertEqual(transitions[1]["timestamp"], 45.0)
        self.assertEqual(transitions[1]["prev_down"], 2)
        self.assertEqual(transitions[1]["new_down"], 3)

        # Transition 3: 3rd & 1 -> 1st & 10 at 68.0s
        self.assertEqual(transitions[2]["timestamp"], 68.0)
        self.assertEqual(transitions[2]["prev_down"], 3)
        self.assertEqual(transitions[2]["new_down"], 1)


if __name__ == "__main__":
    unittest.main()
