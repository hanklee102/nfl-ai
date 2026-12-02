"""Unit and Integration Tests for Tactical Play Analysis Engine."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from src.api_key_manager import GoogleKeyPoolManager, RateLimitDetected
from src.play_boundary import PlayBoundary
from src.scorebug_ocr import ScorebugState
from src.tactical_analyzer import (
    FormationType,
    PlayType,
    TacticalPlayClassifier,
    TacticalPlayOutcome,
)


class TestTacticalAnalyzer(unittest.TestCase):
    """Test suite for TacticalPlayClassifier, Enums, and Telemetry Outcomes."""

    def setUp(self):
        self.classifier = TacticalPlayClassifier(key_manager=None)

    def test_enums_and_values(self):
        """Verify FormationType and PlayType enum integrity."""
        self.assertEqual(FormationType.SHOTGUN.value, "shotgun")
        self.assertEqual(FormationType.UNDER_CENTER.value, "under_center")
        self.assertEqual(FormationType.PISTOL.value, "pistol")
        self.assertEqual(FormationType.EMPTY_BACKFIELD.value, "empty_backfield")
        self.assertEqual(FormationType.SINGLEBACK.value, "singleback")
        self.assertEqual(FormationType.I_FORMATION.value, "i_formation")
        self.assertEqual(FormationType.UNKNOWN.value, "unknown")

        self.assertEqual(PlayType.RUN.value, "run")
        self.assertEqual(PlayType.PASS.value, "pass")
        self.assertEqual(PlayType.PLAY_ACTION.value, "play_action")
        self.assertEqual(PlayType.SCREEN.value, "screen")
        self.assertEqual(PlayType.FIELD_GOAL.value, "field_goal")
        self.assertEqual(PlayType.PUNT.value, "punt")
        self.assertEqual(PlayType.KNEEL.value, "kneel")
        self.assertEqual(PlayType.SPIKE.value, "spike")
        self.assertEqual(PlayType.UNKNOWN.value, "unknown")

    def test_tactical_play_outcome_dataclass(self):
        """Verify TacticalPlayOutcome dataclass serialization and properties."""
        outcome = TacticalPlayOutcome(
            play_id="play_001",
            formation=FormationType.SHOTGUN,
            play_type=PlayType.PASS,
            gain_yards=25,
            is_turnover=False,
            is_touchdown=True,
            is_incomplete=False,
            is_sack=False,
            penalty_yards=0,
            commentary="Stunning 25-yard touchdown strike.",
            confidence=0.92,
        )

        self.assertEqual(outcome.play_id, "play_001")
        self.assertTrue(outcome.is_scoring_play)
        self.assertTrue(outcome.is_big_play)

        d = outcome.to_dict()
        self.assertEqual(d["play_id"], "play_001")
        self.assertEqual(d["formation"], "shotgun")
        self.assertEqual(d["play_type"], "pass")
        self.assertEqual(d["gain_yards"], 25)
        self.assertTrue(d["is_touchdown"])
        self.assertFalse(d["is_turnover"])

        # Non-scoring, turnover test
        to_outcome = TacticalPlayOutcome(
            play_id="play_002",
            formation=FormationType.I_FORMATION,
            play_type=PlayType.RUN,
            gain_yards=-2,
            is_turnover=True,
            is_touchdown=False,
        )
        self.assertFalse(to_outcome.is_scoring_play)
        self.assertFalse(to_outcome.is_big_play)

    def test_classify_formation_situational_context(self):
        """Verify formation classification responds to down & distance situations."""
        # 3rd & 10 (Long) -> Strongly favors Shotgun / Empty Backfield
        ocr_3rd_long = ScorebugState(
            down=3, distance="10", yardline="KC 35", possession="KC",
            quarter=2, game_clock="05:30", play_clock=15, home_score=14,
            away_score=10, raw_text="3RD & 10", timestamp=100.0,
        )
        form, conf = self.classifier.classify_formation(None, ocr_3rd_long)
        self.assertIn(form, (FormationType.SHOTGUN, FormationType.EMPTY_BACKFIELD))
        self.assertGreater(conf, 0.60)

        # 4th & Inches / Short yardage -> Favors Under Center or I-Formation
        ocr_4th_short = ScorebugState(
            down=4, distance="1", yardline="SF 49", possession="SF",
            quarter=4, game_clock="01:15", play_clock=8, home_score=21,
            away_score=20, raw_text="4TH & 1", timestamp=200.0,
        )
        form_short, conf_short = self.classifier.classify_formation(None, ocr_4th_short)
        self.assertIn(form_short, (FormationType.UNDER_CENTER, FormationType.I_FORMATION))
        self.assertGreater(conf_short, 0.60)

        # Inconclusive/None inputs -> Returns a valid formation with reasonable confidence
        form_none, conf_none = self.classifier.classify_formation(None, None)
        self.assertIsInstance(form_none, FormationType)
        self.assertGreaterEqual(conf_none, 0.50)

    def test_classify_formation_vision_heuristics(self):
        """Verify formation visual analysis with synthetic green field and player blobs."""
        # Create a synthetic 360x640 green field frame (HSV green in BGR is approximately (34, 139, 34))
        frame_green = np.zeros((360, 640, 3), dtype=np.uint8)
        frame_green[:, :] = (34, 139, 34)

        # Empty backfield: no players drawn in backfield
        form_empty, conf_empty = self.classifier.classify_formation(frame_green, None)
        self.assertEqual(form_empty, FormationType.EMPTY_BACKFIELD)
        self.assertGreaterEqual(conf_empty, 0.70)

        # Shotgun formation: 1 player blob deep in backfield (white jersey: (255, 255, 255))
        frame_shotgun = frame_green.copy()
        # Draw a QB blob at (x=320, y=240, w=20, h=30)
        cv2.rectangle(frame_shotgun, (310, 220), (330, 255), (255, 255, 255), -1)
        form_shotgun, conf_shotgun = self.classifier.classify_formation(frame_shotgun, None)
        self.assertIn(form_shotgun, (FormationType.SHOTGUN, FormationType.UNDER_CENTER))
        self.assertGreater(conf_shotgun, 0.65)

        # I-Formation: 2 player blobs stacked vertically in backfield
        frame_i = frame_green.copy()
        # QB near center (y=160), RB deeper (y=240)
        cv2.rectangle(frame_i, (310, 150), (330, 180), (255, 255, 255), -1)
        cv2.rectangle(frame_i, (310, 225), (330, 255), (255, 255, 255), -1)
        form_i, conf_i = self.classifier.classify_formation(frame_i, None)
        self.assertIn(form_i, (FormationType.I_FORMATION, FormationType.PISTOL))
        self.assertGreater(conf_i, 0.70)

    def test_classify_play_type_special_teams(self):
        """Verify special teams classification (Field Goal, Punt, Kneel, Spike)."""
        boundary = PlayBoundary(
            play_id="p_fg", snap_ts=10.0, whistle_ts=15.0, pre_snap_start_ts=5.0, post_play_end_ts=18.0,
            confidence=0.9, trigger_signals=["referee_whistle"],
        )

        # Field Goal on 4th down
        ptype, conf = self.classifier.classify_play_type(
            None, boundary, {"down_before": 4, "raw_text": "4TH & 5 FIELD GOAL ATTEMPT", "score_diff": 3}
        )
        self.assertEqual(ptype, PlayType.FIELD_GOAL)
        self.assertGreater(conf, 0.90)

        # Punt on 4th down with deep yardline delta
        ptype_punt, conf_punt = self.classifier.classify_play_type(
            None, PlayBoundary(play_id="p_punt", snap_ts=10.0, whistle_ts=19.5, pre_snap_start_ts=5.0, post_play_end_ts=22.0),
            {"down_before": 4, "raw_text": "4TH & 12 PUNT", "yardline_delta": 45}
        )
        self.assertEqual(ptype_punt, PlayType.PUNT)
        self.assertGreater(conf_punt, 0.85)

        # Kneel out of victory formation
        ptype_kneel, conf_kneel = self.classifier.classify_play_type(
            None, PlayBoundary(play_id="p_kneel", snap_ts=10.0, whistle_ts=12.2, pre_snap_start_ts=5.0, post_play_end_ts=14.0),
            {"yard_gain": -1, "raw_text": "KNEEL", "is_kneel": True}
        )
        self.assertEqual(ptype_kneel, PlayType.KNEEL)
        self.assertGreater(conf_kneel, 0.85)

        # Spike to stop clock
        ptype_spike, conf_spike = self.classifier.classify_play_type(
            None, PlayBoundary(play_id="p_spike", snap_ts=10.0, whistle_ts=11.8, pre_snap_start_ts=5.0, post_play_end_ts=13.0),
            {"yard_gain": 0, "raw_text": "SPIKE", "is_spike": True}
        )
        self.assertEqual(ptype_spike, PlayType.SPIKE)
        self.assertGreater(conf_spike, 0.85)

    def test_classify_play_type_pass_vs_run(self):
        """Verify Pass vs Run classification across durations and telemetry cues."""
        boundary = PlayBoundary(
            play_id="p_std", snap_ts=10.0, whistle_ts=14.5, pre_snap_start_ts=5.0, post_play_end_ts=17.0,
        )

        # Incomplete pass
        ptype_inc, _ = self.classifier.classify_play_type(
            None, boundary, {"is_incomplete": True, "raw_text": "PASS INCOMPLETE"}
        )
        self.assertEqual(ptype_inc, PlayType.PASS)

        # Quarterback sack
        ptype_sack, _ = self.classifier.classify_play_type(
            None, boundary, {"is_sack": True, "yard_gain": -7}
        )
        self.assertEqual(ptype_sack, PlayType.PASS)

        # Screen pass
        ptype_screen, _ = self.classifier.classify_play_type(
            None, boundary, {"is_screen": True, "raw_text": "SCREEN PASS TO RB"}
        )
        self.assertEqual(ptype_screen, PlayType.SCREEN)

        # Play action
        ptype_pa, _ = self.classifier.classify_play_type(
            None, boundary, {"is_play_action": True, "raw_text": "PLAY ACTION FAKE"}
        )
        self.assertEqual(ptype_pa, PlayType.PLAY_ACTION)

        # Standard rush (modest gain, compact duration)
        ptype_run, _ = self.classifier.classify_play_type(
            None, boundary, {"yard_gain": 4, "down_before": 1}
        )
        self.assertEqual(ptype_run, PlayType.RUN)

        # Deep pass (>20 yard gain)
        ptype_deep, _ = self.classifier.classify_play_type(
            None, boundary, {"yard_gain": 24, "down_before": 2}
        )
        self.assertEqual(ptype_deep, PlayType.PASS)

    def test_enrich_with_gemini_fallback(self):
        """Verify deterministic contextual fallback commentary produces broadcast-grade narrative."""
        # Touchdown pass
        play_td = {
            "possession": "KC", "down": 3, "distance": "7", "formation": "shotgun",
            "play_type": "pass", "gain_yards": 28, "is_touchdown": True,
            "is_turnover": False, "yardline": "SF 28",
        }
        commentary_td = self.classifier.enrich_with_gemini(play_td, key_manager=None)
        self.assertIn("TOUCHDOWN", commentary_td)
        self.assertIn("KC", commentary_td)
        self.assertIn("Shotgun", commentary_td)

        # Turnover interception
        play_to = {
            "possession": "SF", "down": 2, "distance": "10", "formation": "shotgun",
            "play_type": "pass", "gain_yards": 0, "is_touchdown": False,
            "is_turnover": True, "yardline": "KC 42",
        }
        commentary_to = self.classifier.enrich_with_gemini(play_to, key_manager=None)
        self.assertIn("turnover", commentary_to.lower())
        self.assertIn("SF", commentary_to)

        # Sack
        play_sack = {
            "possession": "DAL", "down": 3, "distance": "8", "formation": "shotgun",
            "play_type": "pass", "gain_yards": -6, "is_sack": True,
        }
        commentary_sack = self.classifier.enrich_with_gemini(play_sack, key_manager=None)
        self.assertIn("sack", commentary_sack.lower())
        self.assertIn("6", commentary_sack)

    def test_enrich_with_gemini_key_pool_failover(self):
        """Verify GoogleKeyPoolManager integration with failover handling."""
        mock_km = MagicMock(spec=GoogleKeyPoolManager)

        # Simulate failover returning AI text
        mock_km.execute_with_failover.return_value = "Sensational touchdown connection over the boundary."
        result = self.classifier.enrich_with_gemini({"possession": "BAL"}, key_manager=mock_km)
        self.assertEqual(result, "Sensational touchdown connection over the boundary.")
        self.assertTrue(mock_km.execute_with_failover.called)

        # Simulate exception during execute_with_failover -> falls back cleanly without crashing
        mock_km.execute_with_failover.side_effect = RuntimeError("All keys rate limited")
        fallback_result = self.classifier.enrich_with_gemini(
            {"possession": "BAL", "is_touchdown": True, "gain_yards": 15}, key_manager=mock_km
        )
        self.assertIn("TOUCHDOWN", fallback_result)

    def test_analyze_play_end_to_end(self):
        """Verify full individual play analysis output."""
        boundary = PlayBoundary(
            play_id="play_42", snap_ts=15.0, whistle_ts=21.0, pre_snap_start_ts=10.0, post_play_end_ts=24.0,
            confidence=0.9, trigger_signals=["referee_whistle"],
        )
        ocr = ScorebugState(
            down=2, distance="6", yardline="BUF 30", possession="BUF",
            quarter=3, game_clock="08:45", play_clock=12, home_score=17,
            away_score=14, raw_text="2ND & 6", timestamp=15.0,
        )

        outcome = self.classifier.analyze_play(
            play_id="play_42",
            pre_snap_frame=None,
            play_clip_path=None,
            boundary=boundary,
            ocr_state=ocr,
            gain_yards=8,
            is_touchdown=False,
        )

        self.assertEqual(outcome.play_id, "play_42")
        self.assertIsInstance(outcome.formation, FormationType)
        self.assertIsInstance(outcome.play_type, PlayType)
        self.assertEqual(outcome.gain_yards, 8)
        self.assertGreater(len(outcome.commentary), 10)
        self.assertGreater(outcome.confidence, 0.5)


if __name__ == "__main__":
    unittest.main()
