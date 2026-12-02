"""Adversarial Fuzzing & Boundary Stress Test Suite for Visual Assets (Milestone 3).

Author: challenger_m3_it1_1 (Visual Fuzzing & Telemetry Boundary Challenger)
Target: src/visual_assets.py

Torture Scenarios:
  - Case 1: Empty telemetry ({}), telemetry None, extreme numeric values (999-999, down 5, distance -10,
            huge numbers, negative numbers, non-numeric strings 'N/A', None field values).
  - Case 2: Anomalous game clock representations ('OT 00:00.1', 'HALFTIME', 'FINAL/OT', '', '2ND OT 15:00', None).
  - Case 3: Boundary win probability values (< 0.0, > 1.0, NaN, Inf, non-numeric string, None).
  - Case 4: Extreme length NFC Vietnamese text (> 500 characters) across title cards, slates, HUD, and lower-thirds.
  - Case 5: Null / undefined visual_type and None metadata containers (visual_meta, tactical_meta).
  - Case 6: Continuous combinatorial torture matrix verifying the (1080, 1920, 3) np.uint8 non-crash invariant.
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


class TestTelemetryBoundaryFuzzing(unittest.TestCase):
    """Case 1: Telemetry boundary fuzzing & extreme value stress testing."""

    def setUp(self):
        self.composer = VisualAssetComposer(width=1920, height=1080)
        self.hud = BroadcastScorebugHUD()

    def test_empty_telemetry_dict(self):
        """Invariant: Empty telemetry dictionary must render safely with fallback defaults."""
        cue = SceneCue(
            cue_id="fuzz_empty",
            chapter_index=1,
            act_index=1,
            title="Empty Telemetry Test",
            narration_text="Testing empty telemetry dict.",
            target_start_sec=0.0,
            target_end_sec=5.0,
            target_duration_sec=5.0,
            telemetry={},
        )
        frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
        self.assertEqual(frame.shape, (1080, 1920, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertGreater(float(frame.mean()), 5.0)

    def test_none_telemetry(self):
        """Invariant: telemetry=None must NOT crash determine_mood or compose_frame."""
        cue = SceneCue(
            cue_id="fuzz_none_telemetry",
            chapter_index=1,
            act_index=1,
            title="None Telemetry Test",
            narration_text="Testing telemetry as None.",
            target_start_sec=0.0,
            target_end_sec=5.0,
            target_duration_sec=5.0,
            telemetry=None,  # type: ignore
        )
        frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
        self.assertEqual(frame.shape, (1080, 1920, 3))
        self.assertEqual(frame.dtype, np.uint8)

    def test_extreme_numeric_scores_and_downs(self):
        """Invariant: Extreme numeric values (scores 999-999, down 5, distance -10, huge ints) render cleanly."""
        telemetries = [
            {"home_score": 999, "away_score": 999, "down": 5, "distance": -10, "yardline": "50"},
            {"home_score": -7, "away_score": -3, "down": -1, "distance": -100, "yardline": "OWN -20"},
            {"home_score": 10**12, "away_score": 10**12, "down": 999, "distance": 99999, "yardline": "ATL 999"},
        ]
        for idx, telem in enumerate(telemetries):
            cue = SceneCue(
                cue_id=f"fuzz_extreme_num_{idx}",
                chapter_index=1,
                act_index=1,
                title="Extreme Numbers",
                narration_text="Extreme number fuzzing.",
                target_start_sec=0.0,
                target_end_sec=5.0,
                target_duration_sec=5.0,
                telemetry=telem,
            )
            frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertEqual(frame.dtype, np.uint8)

    def test_numeric_strings_in_telemetry(self):
        """Invariant: Numeric strings ('999', '5', '-10') parse without crashing."""
        cue = SceneCue(
            cue_id="fuzz_num_strings",
            chapter_index=1,
            act_index=1,
            title="Numeric Strings",
            narration_text="Numeric strings in telemetry.",
            target_start_sec=0.0,
            target_end_sec=5.0,
            target_duration_sec=5.0,
            telemetry={"home_score": "999", "away_score": "999", "down": "5", "distance": "-10"},
        )
        frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
        self.assertEqual(frame.shape, (1080, 1920, 3))
        self.assertEqual(frame.dtype, np.uint8)

    def test_malformed_non_numeric_strings_in_telemetry(self):
        """Torture: Non-numeric strings ('N/A', '?', 'none', '') must not raise ValueError."""
        for bad_val in ("N/A", "?", "none", "", "UNKNOWN"):
            cue = SceneCue(
                cue_id=f"fuzz_malformed_{bad_val}",
                chapter_index=1,
                act_index=1,
                title="Malformed String Telemetry",
                narration_text="Malformed string test.",
                target_start_sec=0.0,
                target_end_sec=5.0,
                target_duration_sec=5.0,
                telemetry={"home_score": bad_val, "away_score": bad_val, "down": bad_val, "distance": bad_val},
            )
            frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertEqual(frame.dtype, np.uint8)

    def test_none_field_values_in_telemetry(self):
        """Torture: None values inside telemetry dict must not raise TypeError."""
        cue = SceneCue(
            cue_id="fuzz_none_fields",
            chapter_index=1,
            act_index=1,
            title="None Field Values",
            narration_text="Testing None field values inside dict.",
            target_start_sec=0.0,
            target_end_sec=5.0,
            target_duration_sec=5.0,
            telemetry={
                "home_score": None,
                "away_score": None,
                "down": None,
                "distance": None,
                "yardline": None,
                "possession": None,
                "tension_level": None,
            },
        )
        frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
        self.assertEqual(frame.shape, (1080, 1920, 3))
        self.assertEqual(frame.dtype, np.uint8)


class TestAnomalousGameClockFuzzing(unittest.TestCase):
    """Case 2: Game clock edge cases and anomalous string representations."""

    def setUp(self):
        self.composer = VisualAssetComposer(width=1920, height=1080)

    def test_anomalous_clocks(self):
        """Invariant: Unusual clock strings ('OT 00:00.1', 'HALFTIME', 'FINAL/OT', '', None) render safely."""
        test_clocks = [
            "OT 00:00.1",
            "HALFTIME",
            "FINAL/OT",
            "",
            "2ND OT 15:00",
            "FINAL (2OT)",
            "0:00.00",
            "Q3 00:00",
            "END OF 3RD",
            "WARMUP",
            None,
        ]
        for clk in test_clocks:
            cue = SceneCue(
                cue_id="fuzz_clock",
                chapter_index=1,
                act_index=1,
                title="Clock Test",
                narration_text="Clock test.",
                target_start_sec=0.0,
                target_end_sec=5.0,
                target_duration_sec=5.0,
                telemetry={"clock": clk, "game_clock": clk},
            )
            frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertEqual(frame.dtype, np.uint8)
            self.assertGreater(float(frame.mean()), 5.0)


class TestWinProbabilityBoundaryFuzzing(unittest.TestCase):
    """Case 3: Win probability boundary values (< 0.0, > 1.0, NaN, Inf, string, None)."""

    def setUp(self):
        self.composer = VisualAssetComposer(width=1920, height=1080)
        self.graph = RealtimeWinProbabilityGraph()

    def test_win_probability_out_of_bounds(self):
        """Invariant: Win prob < 0.0 or > 1.0 clamps cleanly between 0.0 and 1.0."""
        for p_val in (-0.5, -99.9, 1.5, 100.0):
            cue = SceneCue(
                cue_id="fuzz_prob_bound",
                chapter_index=1,
                act_index=1,
                title="Win Prob Clamping",
                narration_text="Testing clamping.",
                target_start_sec=0.0,
                target_end_sec=5.0,
                target_duration_sec=5.0,
                telemetry={"win_prob": p_val},
            )
            frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertEqual(frame.dtype, np.uint8)

    def test_win_probability_nan_and_inf(self):
        """Invariant: NaN, Inf, -Inf in win_prob must not crash with ValueError or OverflowError."""
        for special_val in (float("nan"), float("inf"), float("-inf")):
            cue = SceneCue(
                cue_id="fuzz_prob_nan_inf",
                chapter_index=1,
                act_index=1,
                title="Win Prob Special Floats",
                narration_text="Testing NaN/Inf.",
                target_start_sec=0.0,
                target_end_sec=5.0,
                target_duration_sec=5.0,
                telemetry={"win_prob": special_val},
            )
            frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertEqual(frame.dtype, np.uint8)

    def test_win_probability_string_and_none(self):
        """Torture: String ('high', '99.8%', 'invalid', 'N/A') and None must not raise exception."""
        for bad_p in ("high", "99.8%", "invalid", "N/A", "", None):
            cue = SceneCue(
                cue_id="fuzz_prob_str_none",
                chapter_index=1,
                act_index=1,
                title="Win Prob Bad Strings/None",
                narration_text="Testing string/None win_prob.",
                target_start_sec=0.0,
                target_end_sec=5.0,
                target_duration_sec=5.0,
                telemetry={"win_prob": bad_p},
            )
            frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertEqual(frame.dtype, np.uint8)


class TestExtremeLengthVietnameseTextFuzzing(unittest.TestCase):
    """Case 4: Extreme length NFC Vietnamese text (> 500 characters) without buffer overflow."""

    def setUp(self):
        self.composer = VisualAssetComposer(width=1920, height=1080)
        self.long_vn_text = (
            "Trận cầu lịch sử Super Bowl LI giữa New England Patriots và Atlanta Falcons là một trong những "
            "màn lội ngược dòng vĩ đại nhất lịch sử thể thao nhân loại. Dù bị dẫn trước 28-3 trong hiệp ba, "
            "Tom Brady cùng các đồng đội đã chiến đấu kiên cường đến từng giây cuối cùng để đưa trận đấu vào hiệp phụ "
            "và giành chiến thắng ngoạn mục 34-28 tại sân vận động NRG Stadium, Houston, Texas. Đây là minh chứng hùng hồn "
            "cho tinh thần kỷ luật gang thép, không bao giờ bỏ cuộc của các chiến binh áo xanh đỏ New England dưới sự chỉ huy "
            "thiên tài của vị tổng tư lệnh Bill Belichick."
        )
        assert len(self.long_vn_text) > 500

    def test_long_text_in_title_slate(self):
        """Invariant: Title slate with > 500 chars Vietnamese text must not overflow or crash."""
        cue = SceneCue(
            cue_id="fuzz_long_title",
            chapter_index=1,
            act_index=1,
            title=self.long_vn_text,
            narration_text="Testing long Vietnamese title.",
            target_start_sec=0.0,
            target_end_sec=5.0,
            target_duration_sec=5.0,
            telemetry={},
            visual_type="title_slate",
            visual_meta={
                "chapter_title": self.long_vn_text,
                "subtitle": self.long_vn_text,
                "telemetry_summary": self.long_vn_text,
            },
        )
        frame = self.composer.compose_frame(cue, frame_time_sec=0.0)
        self.assertEqual(frame.shape, (1080, 1920, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertGreater(float(frame.mean()), 5.0)

    def test_long_text_in_historical_quote_slate(self):
        """Invariant: Quote slate with > 500 chars Vietnamese quote must not overflow or crash."""
        cue = SceneCue(
            cue_id="fuzz_long_quote",
            chapter_index=1,
            act_index=1,
            title="Long Quote Slate",
            narration_text="Testing long Vietnamese quote.",
            target_start_sec=0.0,
            target_end_sec=5.0,
            target_duration_sec=5.0,
            telemetry={},
            visual_type="title_slate",
            visual_meta={
                "quote": self.long_vn_text,
                "author": self.long_vn_text,
                "context": self.long_vn_text,
            },
        )
        frame = self.composer.compose_frame(cue, frame_time_sec=0.0)
        self.assertEqual(frame.shape, (1080, 1920, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertGreater(float(frame.mean()), 5.0)

    def test_long_text_in_lower_third_and_hud(self):
        """Invariant: Lower third and HUD with long Vietnamese text render without crash."""
        cue = SceneCue(
            cue_id="fuzz_long_lower_third",
            chapter_index=1,
            act_index=1,
            title="Long Lower Third",
            narration_text="Testing long player lower third.",
            target_start_sec=0.0,
            target_end_sec=5.0,
            target_duration_sec=5.0,
            telemetry={"yardline": self.long_vn_text[:60], "game_clock": self.long_vn_text[:40]},
            visual_type="lower_third",
            visual_meta={"focus_player": self.long_vn_text},
        )
        frame = self.composer.compose_frame(cue, frame_time_sec=2.0)
        self.assertEqual(frame.shape, (1080, 1920, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertGreater(float(frame.mean()), 5.0)


class TestVisualTypeFallbackAndNullFuzzing(unittest.TestCase):
    """Case 5: Visual type null, empty, unknown, and None metadata containers."""

    def setUp(self):
        self.composer = VisualAssetComposer(width=1920, height=1080)

    def test_null_and_unknown_visual_types(self):
        """Invariant: None or unrecognized visual_type must safely fall back to turf canvas composite."""
        bad_types = [None, "", "unknown_mode_999", "3d_hologram", "quantum_telestrator"]
        for vt in bad_types:
            cue = SceneCue(
                cue_id="fuzz_vt",
                chapter_index=1,
                act_index=1,
                title="Unknown Visual Type",
                narration_text="Testing unknown visual type.",
                target_start_sec=0.0,
                target_end_sec=5.0,
                target_duration_sec=5.0,
                telemetry={},
                visual_type=vt,  # type: ignore
            )
            frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertEqual(frame.dtype, np.uint8)
            self.assertGreater(float(frame.mean()), 5.0)

    def test_none_metadata_containers(self):
        """Torture: visual_meta=None or tactical_meta=None must not raise AttributeError."""
        cue = SceneCue(
            cue_id="fuzz_none_containers",
            chapter_index=1,
            act_index=1,
            title="None Containers",
            narration_text="Testing None containers.",
            target_start_sec=0.0,
            target_end_sec=5.0,
            target_duration_sec=5.0,
            telemetry={},
            visual_type="tactical_chalkboard",
            visual_meta=None,  # type: ignore
            tactical_meta=None,  # type: ignore
        )
        frame = self.composer.compose_frame(cue, frame_time_sec=10.0)
        self.assertEqual(frame.shape, (1080, 1920, 3))
        self.assertEqual(frame.dtype, np.uint8)


class TestCompositeFrameInvariantUnderTortureMatrix(unittest.TestCase):
    """Case 6: Combinatorial torture matrix ensuring 100% invariant preservation."""

    def setUp(self):
        self.composer = VisualAssetComposer(width=1920, height=1080)

    def test_torture_matrix_invariants(self):
        """Invariant: Across 30 varied corrupt/boundary cues, frame is ALWAYS valid (1080, 1920, 3) uint8."""
        corrupt_telemetries = [
            {},
            {"home_score": 28, "away_score": 3, "tension_level": 0.95},
            {"home_score": -1, "away_score": 9999, "clock": "FINAL/OT"},
            {"win_prob": 1.2, "clock": "OT 00:00.1"},
            {"win_prob": -0.1, "clock": "HALFTIME"},
            {"win_prob": float("nan")},
            {"win_prob": float("inf")},
            {"home_score": "28", "away_score": "3", "down": "4", "distance": "GOAL"},
            {"score": "NE 34 - ATL 28", "clock": "OT 11:02"},
            {"yardline": "ATL 2", "possession": "NE"},
        ]

        visual_types = [
            "turf_canvas",
            "tactical_chalkboard",
            "win_prob_chart",
            "lower_third",
            "title_slate",
            "unknown_type",
        ]

        cue_idx = 0
        for vt in visual_types:
            for telem in corrupt_telemetries:
                cue_idx += 1
                cue = SceneCue(
                    cue_id=f"matrix_{cue_idx}",
                    chapter_index=(cue_idx % 14) + 1,
                    act_index=(cue_idx % 5) + 1,
                    title=f"Torture Matrix Cue {cue_idx}",
                    narration_text="Torture test execution.",
                    target_start_sec=float(cue_idx * 10),
                    target_end_sec=float(cue_idx * 10 + 5),
                    target_duration_sec=5.0,
                    telemetry=telem,
                    visual_type=vt,
                    visual_meta={"focus_player": "Tom Brady" if vt == "lower_third" else ""},
                )
                frame = self.composer.compose_frame(cue, frame_time_sec=float(cue_idx * 10))

                self.assertIsInstance(frame, np.ndarray, f"Failed at cue {cue_idx}")
                self.assertEqual(frame.shape, (1080, 1920, 3), f"Wrong shape at cue {cue_idx}")
                self.assertEqual(frame.dtype, np.uint8, f"Wrong dtype at cue {cue_idx}")
                self.assertFalse(np.isnan(frame).any(), f"NaN in frame at cue {cue_idx}")
                self.assertFalse(np.isinf(frame).any(), f"Inf in frame at cue {cue_idx}")
                self.assertGreater(float(frame.mean()), 5.0, f"All-black frame at cue {cue_idx}")


if __name__ == "__main__":
    unittest.main()
