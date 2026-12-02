"""Unit and Integration Tests for NFL Deliverables Manager."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from src.deliverables import DeliverablesManager


class TestDeliverables(unittest.TestCase):
    """Test suite for DeliverablesManager, JSON exports, and Markdown Game Summary."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="nfl_test_deliv_"))
        self.manager = DeliverablesManager(output_dir=self.temp_dir)

        # Sample test telemetry
        self.sample_plays = [
            {
                "play_id": "play_001",
                "snap_ts": 12.0,
                "whistle_ts": 17.5,
                "quarter": 1,
                "clock": "14:45",
                "possession": "KC",
                "down": 1,
                "distance": "10",
                "yardline": "KC 25",
                "formation": "singleback",
                "play_type": "run",
                "gain_yards": 4,
                "is_turnover": False,
                "is_touchdown": False,
                "is_incomplete": False,
                "is_sack": False,
                "commentary": "Solid 4-yard run between the tackles.",
                "confidence": 0.88,
            },
            {
                "play_id": "play_002",
                "snap_ts": 45.0,
                "whistle_ts": 52.0,
                "quarter": 1,
                "clock": "13:20",
                "possession": "KC",
                "down": 2,
                "distance": "6",
                "yardline": "KC 29",
                "formation": "shotgun",
                "play_type": "pass",
                "gain_yards": 71,
                "is_turnover": False,
                "is_touchdown": True,
                "is_incomplete": False,
                "is_sack": False,
                "crowd_surge_confidence": 0.95,
                "crowd_surge_db": 11.2,
                "commentary": "Explosive 71-yard touchdown reception over the secondary!",
                "confidence": 0.94,
            },
            {
                "play_id": "play_003",
                "snap_ts": 110.0,
                "whistle_ts": 115.0,
                "quarter": 1,
                "clock": "12:00",
                "possession": "SF",
                "down": 3,
                "distance": "8",
                "yardline": "SF 22",
                "formation": "shotgun",
                "play_type": "pass",
                "gain_yards": -7,
                "is_turnover": False,
                "is_touchdown": False,
                "is_incomplete": False,
                "is_sack": True,
                "commentary": "Defensive end blows past the tackle for a 7-yard sack.",
                "confidence": 0.90,
            },
            {
                "play_id": "play_004",
                "snap_ts": 180.0,
                "whistle_ts": 185.0,
                "quarter": 2,
                "clock": "08:15",
                "possession": "SF",
                "down": 2,
                "distance": "10",
                "yardline": "SF 45",
                "formation": "shotgun",
                "play_type": "pass",
                "gain_yards": 0,
                "is_turnover": True,
                "is_touchdown": False,
                "is_incomplete": False,
                "is_sack": False,
                "commentary": "Intercepted at midfield by the free safety!",
                "confidence": 0.92,
            },
        ]

        self.sample_drives = [
            {
                "drive_id": 1,
                "possession_team": "KC",
                "start_quarter": 1,
                "start_clock": "15:00",
                "start_yardline": "KC 25",
                "end_quarter": 1,
                "end_clock": "13:20",
                "end_yardline": "SF 0",
                "play_count": 2,
                "net_yards": 75,
                "time_of_possession": "1:40",
                "result": "Touchdown",
                "play_ids": ["play_001", "play_002"],
            },
            {
                "drive_id": 2,
                "possession_team": "SF",
                "start_quarter": 1,
                "start_clock": "13:20",
                "start_yardline": "SF 20",
                "end_quarter": 1,
                "end_clock": "11:30",
                "end_yardline": "SF 15",
                "play_count": 3,
                "net_yards": -5,
                "time_of_possession": "1:50",
                "result": "Punt",
                "play_ids": ["play_003"],
            },
        ]

        self.sample_meta = {
            "home_team": "KC",
            "away_team": "SF",
            "home_score": 24,
            "away_score": 17,
            "venue": "Arrowhead Stadium",
            "date": "2026-11-07",
            "box_score": {
                "Q1": {"away": 0, "home": 7},
                "Q2": {"away": 10, "home": 7},
                "Q3": {"away": 0, "home": 3},
                "Q4": {"away": 7, "home": 7},
                "OT": {"away": 0, "home": 0},
            },
        }

    def tearDown(self):
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_export_drive_chart(self):
        """Verify export_drive_chart writes valid, properly formatted JSON."""
        out_file = self.manager.export_drive_chart(self.sample_drives)
        self.assertTrue(out_file.exists())
        self.assertEqual(out_file.name, "drive_chart.json")

        with open(out_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertEqual(data["version"], "1.0")
        self.assertEqual(data["total_drives"], 2)
        self.assertEqual(len(data["drives"]), 2)
        self.assertEqual(data["drives"][0]["result"], "Touchdown")
        self.assertEqual(data["drives"][1]["result"], "Punt")

    def test_export_play_by_play(self):
        """Verify export_play_by_play writes complete telemetry ledger."""
        out_file = self.manager.export_play_by_play(self.sample_plays)
        self.assertTrue(out_file.exists())
        self.assertEqual(out_file.name, "play_by_play.json")

        with open(out_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertEqual(data["version"], "1.0")
        self.assertEqual(data["total_plays"], 4)
        self.assertEqual(data["plays"][1]["gain_yards"], 71)
        self.assertTrue(data["plays"][1]["is_touchdown"])

    def test_calculate_excitement_score(self):
        """Verify excitement score calculations for touchdowns, turnovers, sacks, and crowd roar."""
        # Touchdown play (play_002: gain 71, TD, crowd surge)
        score_td, reasons_td = self.manager.calculate_excitement_score(self.sample_plays[1])
        self.assertGreater(score_td, 90.0)
        self.assertIn("TOUCHDOWN", reasons_td)
        self.assertTrue(any("BIG_PLAY" in r for r in reasons_td))
        self.assertTrue(any("CROWD_ROAR" in r for r in reasons_td))

        # Turnover play (play_004)
        score_to, reasons_to = self.manager.calculate_excitement_score(self.sample_plays[3])
        self.assertGreater(score_to, 40.0)
        self.assertIn("TURNOVER", reasons_to)

        # Sack play (play_003)
        score_sack, reasons_sack = self.manager.calculate_excitement_score(self.sample_plays[2])
        self.assertGreater(score_sack, 25.0)
        self.assertTrue(any("SACK" in r for r in reasons_sack))

    def test_export_highlights(self):
        """Verify export_highlights ranks plays descending and limits to top_n."""
        out_file = self.manager.export_highlights(self.sample_plays, top_n=2)
        self.assertTrue(out_file.exists())

        with open(out_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertEqual(data["highlights_count"], 2)
        highlights = data["highlights"]
        self.assertEqual(len(highlights), 2)
        # 1st rank should be the touchdown play (play_002)
        self.assertEqual(highlights[0]["play_id"], "play_002")
        self.assertEqual(highlights[0]["rank"], 1)
        self.assertGreater(highlights[0]["excitement_score"], highlights[1]["excitement_score"])

    def test_export_game_summary_markdown(self):
        """Verify export_game_summary writes a comprehensive NFL broadcast recap."""
        out_file = self.manager.export_game_summary(self.sample_meta, self.sample_drives, self.sample_plays)
        self.assertTrue(out_file.exists())
        self.assertEqual(out_file.name, "game_summary.md")

        content = out_file.read_text(encoding="utf-8")
        self.assertIn("# NFL Game Summary Report: SF @ KC", content)
        self.assertIn("## 1. Box Score & Final Result", content)
        self.assertIn("## 2. Team Statistics Comparison", content)
        self.assertIn("## 3. Decisive Game Turning Points", content)
        self.assertIn("## 4. Drive Chart Breakdown", content)
        self.assertIn("## 5. Player Accolades & Impact Performances", content)
        self.assertIn("Arrowhead Stadium", content)
        self.assertIn("Touchdown", content)

    def test_generate_all(self):
        """Verify generate_all produces all 4 deliverables and returns valid paths."""
        res = self.manager.generate_all(
            game_meta=self.sample_meta,
            drives=self.sample_drives,
            plays=self.sample_plays,
        )

        self.assertIn("drive_chart", res)
        self.assertIn("play_by_play", res)
        self.assertIn("highlights", res)
        self.assertIn("game_summary", res)

        for name, p in res.items():
            self.assertTrue(p.exists(), f"Deliverable {name} not found at {p}")
            self.assertGreater(p.stat().st_size, 0, f"Deliverable {name} is empty")

    def test_empty_deliverables_handling(self):
        """Verify DeliverablesManager handles empty drives and plays gracefully without exceptions."""
        empty_dir = self.temp_dir / "empty_test"
        mgr = DeliverablesManager(output_dir=empty_dir)

        res = mgr.generate_all(game_meta={}, drives=[], plays=[])
        for name, p in res.items():
            self.assertTrue(p.exists())


if __name__ == "__main__":
    unittest.main()
