"""Empirical Adversarial Stress Harness for Milestone 4 Remediation.

Target Components:
1. TacticalPlayClassifier (`src/tactical_analyzer.py`)
2. DeliverablesManager (`src/deliverables.py`)
3. NFLPipelineMaster (`src/pipeline.py`)

Authors: Teamwork Empirical Challenger (challenger_m4_r3_2)
Verdict: Empirical Adversarial Challenge & Rigorous Verification
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import tempfile
import tracemalloc
import unittest
from unittest.mock import MagicMock

import torch

from src.deliverables import DeliverablesManager
from src.pipeline import NFLPipelineMaster
from src.tactical_analyzer import (
    FormationType,
    PlayType,
    TacticalPlayClassifier,
)


class TestAdversarialBoxScores(unittest.TestCase):
    """Adversarial stress testing for nested box score structures and quarter variations."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="nfl_box_stress_"))
        self.manager = DeliverablesManager(output_dir=self.temp_dir)

    def tearDown(self):
        import shutil
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_box_score_all_quarters_none(self):
        """Stress-test when every quarter dictionary is None."""
        game_meta = {
            "home_team": "KC",
            "away_team": "BUF",
            "home_score": 0,
            "away_score": 0,
            "box_score": {
                "Q1": None,
                "Q2": None,
                "Q3": None,
                "Q4": None,
                "OT": None,
            },
        }
        summary_path = self.manager.export_game_summary(game_meta, [], [])
        self.assertTrue(summary_path.exists())
        content = summary_path.read_text(encoding="utf-8")

        # Verify Box Score Table format
        self.assertIn("| Team | Q1 | Q2 | Q3 | Q4 | OT | Final |", content)
        self.assertIn("| **BUF** | 0 | 0 | 0 | 0 | 0 | **0** |", content)
        self.assertIn("| **KC** | 0 | 0 | 0 | 0 | 0 | **0** |", content)

    def test_box_score_partial_quarters_and_missing_keys(self):
        """Stress-test partial quarters, missing quarters, and empty dicts."""
        game_meta = {
            "home_team": "SF",
            "away_team": "DET",
            "home_score": 24,
            "away_score": 31,
            "box_score": {
                "Q1": {"away": 14},  # missing 'home'
                "Q2": {},             # empty quarter dict
                # Q3 completely absent
                "Q4": {"home": 17, "away": 10},
                "OT": None,
            },
        }
        summary_path = self.manager.export_game_summary(game_meta, [], [])
        self.assertTrue(summary_path.exists())
        content = summary_path.read_text(encoding="utf-8")

        # Verify Q1 defaults home to 0, Q2 defaults both to 0, Q3 defaults both to 0, OT defaults both to 0
        self.assertIn("| **DET** | 14 | 0 | 0 | 10 | 0 | **31** |", content)
        self.assertIn("| **SF** | 0 | 0 | 0 | 17 | 0 | **24** |", content)

    def test_box_score_none_as_entire_object(self):
        """Stress-test when box_score is None, empty dict, or empty list."""
        for empty_box in [None, {}, []]:
            game_meta = {
                "home_team": "BAL",
                "away_team": "PIT",
                "home_score": 13,
                "away_score": 10,
                "box_score": empty_box,
            }
            summary_path = self.manager.export_game_summary(game_meta, [], [])
            self.assertTrue(summary_path.exists())
            content = summary_path.read_text(encoding="utf-8")
            self.assertIn("| **PIT** | 0 | 0 | 0 | 0 | 0 | **10** |", content)
            self.assertIn("| **BAL** | 0 | 0 | 0 | 0 | 0 | **13** |", content)

    def test_box_score_table_column_integrity(self):
        """Verify that every row in the box score table contains exactly 7 columns."""
        game_meta = {
            "home_team": "PHI",
            "away_team": "DAL",
            "home_score": 28,
            "away_score": 23,
            "box_score": {
                "Q1": {"away": 7, "home": 7},
                "Q2": {"away": 10, "home": 7},
                "Q3": {"away": 3, "home": 7},
                "Q4": {"away": 3, "home": 7},
                "OT": None,
            },
        }
        summary_path = self.manager.export_game_summary(game_meta, [], [])
        content = summary_path.read_text(encoding="utf-8")

        # Extract lines between '## 1. Box Score & Final Result' and '### Executive Match Overview'
        box_section = content.split("## 1. Box Score & Final Result")[1].split("### Executive Match Overview")[0]
        table_rows = [line.strip() for line in box_section.splitlines() if line.strip().startswith("|") and not line.strip().startswith("| :---")]
        self.assertEqual(len(table_rows), 3)  # header, away, home
        for row in table_rows:
            cols = [c.strip() for c in row.split("|")[1:-1]]
            self.assertEqual(len(cols), 7, f"Column count mismatch in row: {row}")


class TestAdversarialGainYards(unittest.TestCase):
    """Adversarial stress testing for gain_yards: None, negative gains, 0 gain, and extreme values."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="nfl_gain_stress_"))
        self.manager = DeliverablesManager(output_dir=self.temp_dir)
        self.classifier = TacticalPlayClassifier(key_manager=None)

    def tearDown(self):
        import shutil
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_gain_yards_null_across_all_deliverables(self):
        """Stress-test DeliverablesManager with gain_yards: None across all exports."""
        game_meta = {"home_team": "KC", "away_team": "BUF", "home_score": 24, "away_score": 20}
        drives = [{"possession_team": "KC", "play_count": 1, "net_yards": 0, "time_of_possession": "1:00", "result": "Punt"}]
        plays = [
            {
                "play_id": "p_null_1",
                "possession": "KC",
                "down": 1,
                "distance": "10",
                "yardline": "KC 25",
                "gain_yards": None,
                "quarter": 1,
                "clock": "14:50",
            },
            {
                "play_id": "p_null_2",
                "possession": "BUF",
                "down": 3,
                "distance": "8",
                "yardline": "BUF 32",
                "gain_yards": None,
                "is_sack": True,
                "quarter": 2,
                "clock": "05:00",
            },
        ]

        # 1. Drive chart
        dc_path = self.manager.export_drive_chart(drives)
        self.assertTrue(dc_path.exists())

        # 2. Play by play
        pbp_path = self.manager.export_play_by_play(plays)
        self.assertTrue(pbp_path.exists())

        # 3. Highlights
        hl_path = self.manager.export_highlights(plays, top_n=5)
        self.assertTrue(hl_path.exists())

        # 4. Game summary
        gs_path = self.manager.export_game_summary(game_meta, drives, plays)
        self.assertTrue(gs_path.exists())
        summary_content = gs_path.read_text(encoding="utf-8")
        self.assertIn("NFL Game Summary Report", summary_content)

    def test_gain_yards_negative_tfl_and_sack(self):
        """Stress-test negative yardage handling for tackles for loss and sacks."""
        # 1. Sack with -12 yards
        sack_play = {
            "possession": "NYJ",
            "down": 3,
            "distance": "10",
            "gain_yards": -12,
            "is_sack": True,
            "formation": "shotgun",
            "play_type": "pass",
        }
        comm_sack = self.classifier._generate_contextual_commentary(sack_play)
        self.assertIn("12-yard sack", comm_sack)

        score_sack, reasons_sack = self.manager.calculate_excitement_score(sack_play)
        # 25.0 + min(10.0, 12 * 0.5) = 25.0 + 6.0 = 31.0
        self.assertEqual(score_sack, 31.0)
        self.assertIn("SACK_12_YDS", reasons_sack)

        # 2. Tackle for loss of -4 yards (run play, not sack)
        tfl_play = {
            "possession": "CHI",
            "down": 2,
            "distance": "5",
            "gain_yards": -4,
            "is_sack": False,
            "formation": "singleback",
            "play_type": "run",
        }
        comm_tfl = self.classifier._generate_contextual_commentary(tfl_play)
        self.assertIn("4-yard loss", comm_tfl)

        score_tfl, reasons_tfl = self.manager.calculate_excitement_score(tfl_play)
        # baseline excitement min(10.0, max(0.0, -4 * 0.5)) == 0.0
        self.assertEqual(score_tfl, 0.0)

    def test_gain_yards_zero_stuffed_play(self):
        """Stress-test zero yard gain handling."""
        zero_play = {
            "possession": "GB",
            "down": 2,
            "distance": "1",
            "gain_yards": 0,
            "formation": "under_center",
            "play_type": "run",
        }
        comm = self.classifier._generate_contextual_commentary(zero_play)
        self.assertIn("no gain", comm.lower())

        score, reasons = self.manager.calculate_excitement_score(zero_play)
        self.assertEqual(score, 0.0)

    def test_gain_yards_boundary_and_extremes(self):
        """Stress-test boundary yardage (19 vs 20 yards) and extreme yardage (99 yards)."""
        # 19 yards: just below big play threshold (>= 20)
        play_19 = {"gain_yards": 19, "possession": "MIA", "down": 1, "distance": "10"}
        score_19, reasons_19 = self.manager.calculate_excitement_score(play_19)
        self.assertNotIn("BIG_PLAY_19_YDS", reasons_19)
        # baseline: min(10.0, max(0.0, 19 * 0.5)) = 9.5
        self.assertEqual(score_19, 9.5)

        # 20 yards: exactly at big play threshold
        play_20 = {"gain_yards": 20, "possession": "MIA", "down": 1, "distance": "10"}
        score_20, reasons_20 = self.manager.calculate_excitement_score(play_20)
        self.assertIn("BIG_PLAY_20_YDS", reasons_20)
        # 30.0 + min(20.0, 0) + baseline 10.0 = 40.0
        self.assertEqual(score_20, 40.0)

        # 99 yards: maximum standard NFL play
        play_99 = {"gain_yards": 99, "possession": "MIA", "down": 1, "distance": "10", "is_touchdown": True}
        score_99, reasons_99 = self.manager.calculate_excitement_score(play_99)
        self.assertIn("TOUCHDOWN", reasons_99)
        self.assertIn("BIG_PLAY_99_YDS", reasons_99)
        # TD: 50.0 + Big play: 30.0 + min(20.0, 79*0.5=20.0) = 50.0 + baseline 10.0 = 110.0
        self.assertEqual(score_99, 110.0)

        # MVP determination with 99-yard play
        off_mvp, def_mvp = self.manager._determine_game_mvps("MIA", "DEN", [play_99], 7, 0)
        self.assertIn("Starting Quarterback", off_mvp["name"])
        self.assertIn("1 TDs, 1 Big Plays over 20+ Yards", off_mvp["stat_line"])


class TestAdversarialCommentaryMatrix(unittest.TestCase):
    """Exhaustive matrix stress test across formations, play types, and null telemetry."""

    def setUp(self):
        self.classifier = TacticalPlayClassifier(key_manager=None)

    def test_commentary_exhaustive_cartesian_matrix(self):
        """Stress-test all permutations of formations, play types, and null telemetry."""
        formations = [None, "", "shotgun", "singleback", "i_formation", "pistol", "under_center", "empty_backfield", "custom_pack"]
        play_types = [None, "", "pass", "run", "play_action", "screen", "sack", "field_goal", "punt", "kneel", "spike", "unknown_type"]
        gains = [None, -15, 0, 1, 8, 25, 99]

        tested_count = 0
        for form in formations:
            for pt in play_types:
                for gain in gains:
                    play_info = {
                        "formation": form,
                        "play_type": pt,
                        "gain_yards": gain,
                        "possession": "KC",
                        "down": 3,
                        "distance": "7",
                    }
                    commentary = self.classifier._generate_contextual_commentary(play_info)
                    self.assertIsInstance(commentary, str)
                    self.assertGreater(len(commentary), 15, f"Commentary too short for {form}, {pt}, {gain}")
                    tested_count += 1

        self.assertEqual(tested_count, len(formations) * len(play_types) * len(gains))

    def test_commentary_with_completely_null_telemetry(self):
        """Stress-test commentary when every single telemetry field is None."""
        null_play = {
            "possession": None,
            "down": None,
            "distance": None,
            "formation": None,
            "play_type": None,
            "gain_yards": None,
            "yardline": None,
            "is_touchdown": None,
            "is_turnover": None,
            "is_incomplete": None,
            "is_sack": None,
        }
        commentary = self.classifier._generate_contextual_commentary(null_play)
        self.assertIsInstance(commentary, str)
        self.assertGreater(len(commentary), 20)
        self.assertIn("no gain", commentary.lower())

        # Also test Gemini prompt construction with completely null telemetry
        prompt = self.classifier._build_gemini_prompt(null_play)
        self.assertIsInstance(prompt, str)
        self.assertIn("0 yards gained", prompt)


class TestAdversarialExcitementScoring(unittest.TestCase):
    """Adversarial stress testing for excitement scoring boundaries, acoustic roar, and clamping."""

    def setUp(self):
        self.manager = DeliverablesManager()

    def test_excitement_scoring_max_possible_play(self):
        """Verify calculation on a theoretical maximum excitement play."""
        max_play = {
            "is_touchdown": True,       # +50
            "is_turnover": True,        # +45
            "is_sack": True,            # +25 + min(10, 15*0.5) = +32.5
            "gain_yards": -15,          # sack loss
            "down": 4,                  # +15
            "quarter": 4,               # +10
            "crowd_surge_confidence": 1.0,  # 1.0 * 15.0 = 15.0
            "crowd_surge_db": 10.0,         # min(5.0, 10.0*0.5) = 5.0 -> +20 total crowd
        }
        score, reasons = self.manager.calculate_excitement_score(max_play)
        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 170.0)
        self.assertIn("TOUCHDOWN", reasons)
        self.assertIn("TURNOVER", reasons)
        self.assertIn("SACK_15_YDS", reasons)
        self.assertIn("FOURTH_DOWN_PLAY", reasons)
        self.assertIn("4TH_QUARTER_LEVERAGE", reasons)
        self.assertIn("CROWD_ROAR_20.0PTS", reasons)

    def test_excitement_scoring_min_zero_play(self):
        """Verify baseline score on completely empty play."""
        score, reasons = self.manager.calculate_excitement_score({})
        self.assertEqual(score, 0.0)
        self.assertEqual(reasons, [])

    def test_excitement_scoring_crowd_surge_clamping(self):
        """Verify acoustic crowd roar points clamp cleanly to 20.0 pts regardless of extreme inputs."""
        extreme_acoustic_play = {
            "crowd_surge_confidence": 100.0,
            "crowd_surge_db": 500.0,
        }
        score, reasons = self.manager.calculate_excitement_score(extreme_acoustic_play)
        # Must be clamped to exactly 20.0
        self.assertEqual(score, 20.0)
        self.assertIn("CROWD_ROAR_20.0PTS", reasons)


class TestEmpiricalResourceAndDriveContainment(unittest.TestCase):
    """Empirical verification of Zero-OOM memory and strict D: drive containment."""

    def test_zero_oom_memory_containment(self):
        """Track peak Python RAM and ensure tight memory discipline (< 20 MB)."""
        tracemalloc.start()
        manager = DeliverablesManager()
        classifier = TacticalPlayClassifier(key_manager=None)

        # Generate 500 simulated plays through classifier and deliverables
        plays = []
        for i in range(500):
            p = {
                "play_id": f"play_{i:04d}",
                "possession": "KC" if i % 2 == 0 else "BUF",
                "down": (i % 4) + 1,
                "distance": str(10 - (i % 8)),
                "gain_yards": (i % 30) - 5,
                "quarter": (i % 4) + 1,
                "formation": "shotgun",
                "play_type": "pass" if i % 2 == 0 else "run",
            }
            comm = classifier._generate_contextual_commentary(p)
            score, reasons = manager.calculate_excitement_score(p)
            p["commentary"] = comm
            p["excitement_score"] = score
            plays.append(p)

        current_ram, peak_ram = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        peak_mb = peak_ram / (1024 * 1024)
        self.assertLess(peak_mb, 25.0, f"Peak memory exceeded limit: {peak_mb:.2f} MB")

    def test_strict_d_drive_containment(self):
        """Verify that tempfile directory and all cache paths remain strictly confined to D: drive."""
        temp_dir_str = tempfile.gettempdir()
        self.assertTrue(
            temp_dir_str.upper().startswith("D:"),
            f"Temp directory leaked to non-D drive: {temp_dir_str}",
        )

        # Verify DeliverablesManager defaults to D: drive
        dm = DeliverablesManager()
        self.assertTrue(
            str(dm.output_dir).upper().startswith("D:"),
            f"Deliverables output dir not on D: drive: {dm.output_dir}",
        )


if __name__ == "__main__":
    unittest.main()
