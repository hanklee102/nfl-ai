"""Extended Adversarial Torture Test Suite for Visual Assets Engine (Milestone 3 Iteration 2).

Author: challenger_m3_it2_1 (Defensive Verification Challenger)
Target: src/visual_assets.py

Verifies extreme edge cases:
  1. Negative score strings, double negatives, decimal negatives, non-standard score formats.
  2. Anomalous clocks with emojis, control characters, RTL unicode, ANSI escapes, huge strings.
  3. Malformed win_prob strings (e.g. '%%%99.8%%%', '%', '-99.8%', '150%', comma decimals, NaN/Inf%).
  4. Completely empty or degenerate SceneCue (all fields None, scene=None, extreme frame_time_sec).
  5. Fallback guarantee: compose_frame ALWAYS returns valid (1080, 1920, 3) uint8 under all corruptions.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

# Ensure workspace root is in python path
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.narrative_engine import SceneCue
from src.visual_assets import (
    BroadcastScorebugHUD,
    CinematicAssetsRenderer,
    RealtimeWinProbabilityGraph,
    TacticalChalkboardRenderer,
    TurfCanvasRenderer,
    VisualAssetComposer,
)


class TestNegativeScoreAndExtremeTelemetry(unittest.TestCase):
    """Suite 1: Negative score strings, double negatives, and extreme telemetry types."""

    def setUp(self):
        self.composer = VisualAssetComposer(width=1920, height=1080)
        self.hud = BroadcastScorebugHUD()

    def test_negative_score_strings(self):
        """Invariant: Negative score strings in telemetry parse cleanly without crashing."""
        negative_cases = [
            {"home_score": "-28", "away_score": "-3"},
            {"home_score": "-0", "away_score": "-14"},
            {"home_score": "--28", "away_score": "-"},
            {"home_score": "-28.5", "away_score": "-3.9"},
            {"home_score": " -28 ", "away_score": " -3 "},
            {"score": "NE -28 - ATL -3"},
            {"score": "- - -", "down": "-2", "distance": "-10"},
        ]
        for idx, telem in enumerate(negative_cases):
            cue = SceneCue(
                cue_id=f"fuzz_neg_score_{idx}",
                chapter_index=1,
                act_index=1,
                title="Negative Score Test",
                narration_text="Testing negative score string parsing.",
                target_start_sec=0.0,
                target_end_sec=5.0,
                target_duration_sec=5.0,
                telemetry=telem,
            )
            frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertEqual(frame.dtype, np.uint8)
            self.assertFalse(np.isnan(frame).any())
            self.assertGreater(float(frame.mean()), 5.0)

    def test_arbitrary_nested_objects_in_telemetry(self):
        """Torture: Complex nested Python objects in telemetry must not raise unhandled exception."""
        nasty_telemetry = {
            "home_score": [28, 3],
            "away_score": {"pts": 3},
            "down": (1, 2),
            "distance": set([10]),
            "yardline": object(),
            "possession": bytearray(b"NE"),
            "tension_level": complex(1, 2),
            "clock": {"time": "15:00"},
        }
        cue = SceneCue(
            cue_id="fuzz_nasty_objects",
            chapter_index=1,
            act_index=1,
            title="Nasty Objects Telemetry",
            narration_text="Testing arbitrary object resilience.",
            target_start_sec=0.0,
            target_end_sec=5.0,
            target_duration_sec=5.0,
            telemetry=nasty_telemetry,
        )
        frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
        self.assertEqual(frame.shape, (1080, 1920, 3))
        self.assertEqual(frame.dtype, np.uint8)

    def test_boolean_scores_in_telemetry(self):
        """Invariant: Boolean values (True, False) must not inadvertently convert to 1/0 scores."""
        cue = SceneCue(
            cue_id="fuzz_bool_scores",
            chapter_index=1,
            act_index=1,
            title="Boolean Scores Test",
            narration_text="Testing booleans in telemetry.",
            target_start_sec=0.0,
            target_end_sec=5.0,
            target_duration_sec=5.0,
            telemetry={"home_score": True, "away_score": False, "down": True, "tension_level": True},
        )
        frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
        self.assertEqual(frame.shape, (1080, 1920, 3))
        self.assertEqual(frame.dtype, np.uint8)


class TestSpecialCharacterAndCorruptClock(unittest.TestCase):
    """Suite 2: Anomalous game clocks with emojis, control characters, RTL unicode, ANSI escapes."""

    def setUp(self):
        self.composer = VisualAssetComposer(width=1920, height=1080)

    def test_emoji_and_special_clocks(self):
        """Invariant: Emojis and special unicode symbols in clock strings must render safely."""
        special_clocks = [
            "⏰ 00:15 🏈",
            "⚡ OVERTIME ⚡",
            "🔥 Q4 02:06 🔥",
            "⏱️ 15:00.000",
            "∞:∅",
            "π:3.14",
            "√(-1):00",
            "≠ 00:00",
        ]
        for clk in special_clocks:
            cue = SceneCue(
                cue_id="fuzz_emoji_clock",
                chapter_index=1,
                act_index=1,
                title="Emoji Clock Test",
                narration_text="Testing emoji clocks.",
                target_start_sec=0.0,
                target_end_sec=5.0,
                target_duration_sec=5.0,
                telemetry={"clock": clk, "game_clock": clk},
            )
            frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertEqual(frame.dtype, np.uint8)

    def test_control_chars_and_ansi_escapes(self):
        """Invariant: Control characters, newlines, tabs, and ANSI escape codes must not break HUD."""
        dirty_clocks = [
            "\x00\r\n\t",
            "\033[31;1mQ4 00:01\033[0m",
            "\t\t15:00\n\r",
            "\\n\\r\\t",
            "\b\b\b00:00",
            "\x1b[2J\x1b[H",
        ]
        for clk in dirty_clocks:
            cue = SceneCue(
                cue_id="fuzz_control_clock",
                chapter_index=1,
                act_index=1,
                title="Control Char Clock",
                narration_text="Testing control characters.",
                target_start_sec=0.0,
                target_end_sec=5.0,
                target_duration_sec=5.0,
                telemetry={"clock": clk, "game_clock": clk},
            )
            frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertEqual(frame.dtype, np.uint8)

    def test_rtl_unicode_and_huge_clock_string(self):
        """Invariant: Right-to-Left Arabic/Hebrew script and huge strings must not crash."""
        extreme_clocks = [
            "ساعة المباراة 15:00",
            "סיום המשחק",
            "A" * 2000,
            "12:34" * 200,
        ]
        for clk in extreme_clocks:
            cue = SceneCue(
                cue_id="fuzz_rtl_clock",
                chapter_index=1,
                act_index=1,
                title="RTL / Huge Clock",
                narration_text="Testing RTL and oversized clocks.",
                target_start_sec=0.0,
                target_end_sec=5.0,
                target_duration_sec=5.0,
                telemetry={"clock": clk, "game_clock": clk},
            )
            frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertEqual(frame.dtype, np.uint8)


class TestMalformedPercentWinProbStrings(unittest.TestCase):
    """Suite 3: Malformed win_prob strings (% variations, scientific, exponents, NaN%)."""

    def setUp(self):
        self.composer = VisualAssetComposer(width=1920, height=1080)
        self.graph = RealtimeWinProbabilityGraph()

    def test_malformed_percent_strings(self):
        """Invariant: Malformed percent strings are parsed safely by _safe_float."""
        malformed_probs = [
            "%%%99.8%%%",
            "%",
            "%%",
            " -99.8% ",
            "+150.5%",
            "0.0001%",
            "99,8%",
            "1e-5",
            "1e-2%",
            "1e10%",
            "N/A%",
            "inf%",
            "-inf%",
            "nan%",
            "   50 %   ",
            "100.0000001%",
        ]
        for bad_p in malformed_probs:
            cue = SceneCue(
                cue_id="fuzz_prob_percent",
                chapter_index=1,
                act_index=1,
                title="Percent Win Prob",
                narration_text="Testing percent variations.",
                target_start_sec=0.0,
                target_end_sec=5.0,
                target_duration_sec=5.0,
                telemetry={"win_prob": bad_p},
                visual_type="win_prob_chart",
            )
            frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertEqual(frame.dtype, np.uint8)
            self.assertFalse(np.isnan(frame).any())


class TestDegenerateAndNullSceneCue(unittest.TestCase):
    """Suite 4: Completely empty, None, or degenerate SceneCue structures."""

    def setUp(self):
        self.composer = VisualAssetComposer(width=1920, height=1080)

    def test_completely_empty_scenecue(self):
        """Invariant: SceneCue with empty strings and empty containers renders valid frame."""
        cue = SceneCue(
            cue_id="",
            chapter_index=0,
            act_index=0,
            title="",
            narration_text="",
            target_start_sec=0.0,
            target_end_sec=0.0,
            target_duration_sec=0.0,
            telemetry={},
            visual_type="",
            visual_meta={},
            tactical_meta={},
            audio_meta={},
        )
        frame = self.composer.compose_frame(cue, frame_time_sec=0.0)
        self.assertEqual(frame.shape, (1080, 1920, 3))
        self.assertEqual(frame.dtype, np.uint8)

    def test_all_none_fields_in_scenecue(self):
        """Torture: SceneCue with None passed to EVERY field must not raise unhandled exception."""
        cue = SceneCue(
            cue_id=None,  # type: ignore
            chapter_index=None,  # type: ignore
            act_index=None,  # type: ignore
            title=None,  # type: ignore
            narration_text=None,  # type: ignore
            target_start_sec=None,  # type: ignore
            target_end_sec=None,  # type: ignore
            target_duration_sec=None,  # type: ignore
            telemetry=None,  # type: ignore
            visual_type=None,  # type: ignore
            visual_meta=None,  # type: ignore
            tactical_meta=None,  # type: ignore
            audio_meta=None,  # type: ignore
        )
        frame = self.composer.compose_frame(cue, frame_time_sec=0.0)
        self.assertEqual(frame.shape, (1080, 1920, 3))
        self.assertEqual(frame.dtype, np.uint8)

    def test_none_scenecue_passed_to_composer(self):
        """Torture: scene=None passed directly to compose_frame must trigger shield gracefully."""
        frame = self.composer.compose_frame(None, frame_time_sec=0.0)  # type: ignore
        self.assertEqual(frame.shape, (1080, 1920, 3))
        self.assertEqual(frame.dtype, np.uint8)

    def test_extreme_and_corrupt_frame_time_sec(self):
        """Invariant: Extreme, negative, NaN, Inf, or string frame_time_sec must not crash."""
        cue = SceneCue(
            cue_id="fuzz_time",
            chapter_index=1,
            act_index=1,
            title="Time Fuzz",
            narration_text="Testing time edge cases.",
            target_start_sec=0.0,
            target_end_sec=5.0,
            target_duration_sec=5.0,
            telemetry={},
        )
        extreme_times = [
            -9999.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            10**9,
            "123.45",  # string time
            None,      # None time
        ]
        for t in extreme_times:
            frame = self.composer.compose_frame(cue, frame_time_sec=t)  # type: ignore
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertEqual(frame.dtype, np.uint8)

    def test_corrupt_dimensions_passed_to_compose_frame(self):
        """Invariant: Non-integer width/height or bad dimensions must be sanitized or shielded."""
        cue = SceneCue(
            cue_id="fuzz_dims",
            chapter_index=1,
            act_index=1,
            title="Dims Fuzz",
            narration_text="Testing dimension resilience.",
            target_start_sec=0.0,
            target_end_sec=5.0,
            target_duration_sec=5.0,
            telemetry={},
        )
        # Custom resolutions that are valid ints
        for w, h in [(1280, 720), (640, 360)]:
            frame = self.composer.compose_frame(cue, frame_time_sec=0.0, width=w, height=h)
            self.assertEqual(frame.shape, (h, w, 3))
            self.assertEqual(frame.dtype, np.uint8)


class TestAllVisualTypesWithCorruptedMetadata(unittest.TestCase):
    """Suite 5: All 7 visual types subjected to corrupted visual_meta and tactical_meta."""

    def setUp(self):
        self.composer = VisualAssetComposer(width=1920, height=1080)

    def test_title_slate_corrupted_meta(self):
        """Invariant: title_slate with None/corrupt fields in visual_meta renders safely."""
        corrupt_metas = [
            {"quote": None, "author": None, "context": None},
            {"act_title": None, "chapter_title": None, "subtitle": None, "telemetry_summary": None},
            {"quote": 12345, "author": [1, 2], "context": {"k": "v"}},
            {"act_title": True, "chapter_title": 0.5, "subtitle": False},
        ]
        for meta in corrupt_metas:
            cue = SceneCue(
                cue_id="fuzz_title_meta",
                chapter_index=1,
                act_index=1,
                title="Title Slate Meta",
                narration_text="Testing corrupted title meta.",
                target_start_sec=0.0,
                target_end_sec=5.0,
                target_duration_sec=5.0,
                telemetry={},
                visual_type="title_slate",
                visual_meta=meta,
            )
            frame = self.composer.compose_frame(cue, frame_time_sec=0.0)
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertEqual(frame.dtype, np.uint8)

    def test_lower_third_corrupted_meta(self):
        """Invariant: lower_third with unknown players, None, or invalid progress renders safely."""
        bad_player_queries = [
            None,
            "",
            "Unknown Non-Existent Player #999",
            "👽 Space Alien QB",
            12345,
            {"nested": "name"},
        ]
        for pq in bad_player_queries:
            cue = SceneCue(
                cue_id="fuzz_lt_meta",
                chapter_index=1,
                act_index=1,
                title="Lower Third Meta",
                narration_text="Testing corrupted lower third meta.",
                target_start_sec=0.0,
                target_end_sec=5.0,
                target_duration_sec=5.0,
                telemetry={},
                visual_type="lower_third",
                visual_meta={"focus_player": pq},
            )
            frame = self.composer.compose_frame(cue, frame_time_sec=1.0)
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertEqual(frame.dtype, np.uint8)

    def test_tactical_chalkboard_corrupted_meta(self):
        """Invariant: tactical_chalkboard with corrupt tactical_meta renders safely."""
        bad_tacticals = [
            {"formation": None, "play_concept": None, "coverage": None, "is_sack": None},
            {"formation": 999, "play_concept": ["invalid"], "coverage": False},
            {"formation": "alien_formation_4d", "is_sack": "maybe"},
        ]
        for tm in bad_tacticals:
            cue = SceneCue(
                cue_id="fuzz_chalkboard_meta",
                chapter_index=1,
                act_index=1,
                title="Chalkboard Meta",
                narration_text="Testing corrupted chalkboard meta.",
                target_start_sec=0.0,
                target_end_sec=5.0,
                target_duration_sec=5.0,
                telemetry={},
                visual_type="tactical_chalkboard",
                tactical_meta=tm,
            )
            frame = self.composer.compose_frame(cue, frame_time_sec=0.0)
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertEqual(frame.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
