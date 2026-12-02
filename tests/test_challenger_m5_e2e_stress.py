"""Adversarial Stress & Verification Harness for Milestone 5 (Challenger M5-2).

Empirically tests:
1. Deliverable file integrity and deep schema contracts in output/challenger_e2e.
2. DeliverablesManager adversarial resilience (empty datasets, missing attributes, zero-division immunity, 500+ plays scale).
3. Memory discipline & Zero-OOM guardrails (RAM peak < 300MB, active VRAM < 1.5GB).
4. Strict D: drive containment and zero byte leakage to C: drive.
5. CLI robustness with adversarial arguments (missing video, corrupt inputs, edge limits).
6. Multi-key failover and rate-limiting resilience under aggressive request simulation.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import tracemalloc
import unittest
from unittest.mock import MagicMock, patch

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch

from config.settings import Settings, settings
from run_nfl_pipeline import main as cli_main
from src.api_key_manager import AllKeysExhaustedError, GoogleKeyPoolManager
from src.deliverables import DeliverablesManager
from src.hardware_profile import HardwareInspector
from src.pipeline import NFLPipelineMaster


class TestChallengerM5E2EStress(unittest.TestCase):
    """Adversarial stress and verification test suite for Milestone 5."""

    @classmethod
    def setUpClass(cls):
        """Locate challenger_e2e output directory and verify base artifacts."""
        cls.output_dir = _PROJECT_ROOT / "output" / "challenger_e2e"
        cls.mock_video = _PROJECT_ROOT / "samples" / "sample_match_60s.mp4"
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="challenger_m5_stress_"))

    @classmethod
    def tearDownClass(cls):
        """Cleanup temporary testing artifacts."""
        if cls.temp_dir.exists():
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_01_challenger_e2e_deliverables_deep_contract(self):
        """Verify all 4 production deliverables generated in output/challenger_e2e."""
        dc_path = self.output_dir / "drive_chart.json"
        pbp_path = self.output_dir / "play_by_play.json"
        hl_path = self.output_dir / "highlights.json"
        summary_path = self.output_dir / "game_summary.md"

        # Check all 4 files exist and are non-empty
        for p in [dc_path, pbp_path, hl_path, summary_path]:
            self.assertTrue(p.exists(), f"Deliverable {p.name} does not exist in {self.output_dir}")
            self.assertGreater(p.stat().st_size, 100, f"Deliverable {p.name} unexpectedly tiny ({p.stat().st_size} bytes)")

        # 1. Deep Contract: drive_chart.json
        with open(dc_path, "r", encoding="utf-8") as f:
            dc = json.load(f)
        self.assertEqual(dc.get("version"), "1.0")
        self.assertIn("generated_at", dc)
        self.assertEqual(dc.get("total_drives"), len(dc.get("drives", [])))
        self.assertGreaterEqual(len(dc["drives"]), 1)
        for drive in dc["drives"]:
            self.assertIn("drive_id", drive)
            self.assertIn("possession_team", drive)
            self.assertIn("start_yardline", drive)
            self.assertIn("end_yardline", drive)
            self.assertIn("play_count", drive)
            self.assertIn("net_yards", drive)
            self.assertIn("result", drive)
            self.assertIsInstance(drive["play_ids"], list)

        # 2. Deep Contract: play_by_play.json
        with open(pbp_path, "r", encoding="utf-8") as f:
            pbp = json.load(f)
        self.assertEqual(pbp.get("version"), "1.0")
        self.assertEqual(pbp.get("total_plays"), len(pbp.get("plays", [])))
        self.assertGreaterEqual(len(pbp["plays"]), 1)
        for play in pbp["plays"]:
            self.assertIn("play_id", play)
            self.assertIsInstance(play["snap_ts"], (int, float))
            self.assertIsInstance(play["whistle_ts"], (int, float))
            self.assertGreater(play["whistle_ts"], play["snap_ts"])
            self.assertIn("down", play)
            self.assertIn("distance", play)
            self.assertIn("formation", play)
            self.assertIn("play_type", play)
            self.assertIn("commentary", play)
            self.assertIsInstance(play["commentary"], str)
            self.assertGreater(len(play["commentary"]), 10)

        # 3. Deep Contract: highlights.json
        with open(hl_path, "r", encoding="utf-8") as f:
            hl = json.load(f)
        self.assertEqual(hl.get("version"), "1.0")
        self.assertEqual(hl.get("highlights_count"), len(hl.get("highlights", [])))
        self.assertGreaterEqual(len(hl["highlights"]), 1)
        prev_score = float("inf")
        for i, h in enumerate(hl["highlights"], start=1):
            self.assertEqual(h["rank"], i)
            self.assertIn("play_id", h)
            self.assertIn("excitement_score", h)
            self.assertIn("highlight_reasons", h)
            self.assertIsInstance(h["highlight_reasons"], list)
            # Verify descending order of excitement scores
            score = h["excitement_score"]
            self.assertLessEqual(score, prev_score, f"Highlight ranking invariant violated: {score} > {prev_score}")
            prev_score = score

        # 4. Deep Contract: game_summary.md
        with open(summary_path, "r", encoding="utf-8") as f:
            summary_text = f.read()
        self.assertIn("# NFL Game Summary Report", summary_text)
        self.assertIn("## 1. Box Score & Final Result", summary_text)
        self.assertIn("## 2. Team Statistics Comparison", summary_text)
        self.assertIn("## 3. Decisive Game Turning Points", summary_text)
        self.assertIn("## 4. Drive Chart Breakdown", summary_text)
        self.assertIn("## 5. Player Accolades & Impact Performances", summary_text)
        # Verify no unformatted template stubs
        self.assertNotIn("{{", summary_text)
        self.assertNotIn("}}", summary_text)

    def test_02_deliverables_manager_adversarial_empty_and_corrupt_data(self):
        """Stress-test DeliverablesManager with empty, partial, and corrupt inputs."""
        manager = DeliverablesManager(output_dir=self.temp_dir / "edge_deliverables")

        # Case A: 0 drives and 0 plays
        dc_file = manager.export_drive_chart(drives=[])
        self.assertTrue(dc_file.exists())
        with open(dc_file, "r", encoding="utf-8") as f:
            dc_json = json.load(f)
        self.assertEqual(dc_json["total_drives"], 0)
        self.assertEqual(dc_json["drives"], [])

        pbp_file = manager.export_play_by_play(plays=[])
        self.assertTrue(pbp_file.exists())
        with open(pbp_file, "r", encoding="utf-8") as f:
            pbp_json = json.load(f)
        self.assertEqual(pbp_json["total_plays"], 0)
        self.assertEqual(pbp_json["plays"], [])

        hl_file = manager.export_highlights(plays=[], top_n=5)
        self.assertTrue(hl_file.exists())
        with open(hl_file, "r", encoding="utf-8") as f:
            hl_json = json.load(f)
        self.assertEqual(hl_json["highlights_count"], 0)
        self.assertEqual(hl_json["highlights"], [])

        game_meta = {"home_team": "KC", "away_team": "BUF", "home_score": 24, "away_score": 21}
        summary_file = manager.export_game_summary(game_meta=game_meta, drives=[], plays=[])
        self.assertTrue(summary_file.exists())
        with open(summary_file, "r", encoding="utf-8") as f:
            summary_content = f.read()
        self.assertIn("# NFL Game Summary Report", summary_content)

        # Case B: Partial play dictionaries with missing fields (null safety)
        corrupted_play = {
            "play_id": "corrupt_01",
            # missing snap_ts, whistle_ts, gain_yards, formation
        }
        score, reasons = manager.calculate_excitement_score(corrupted_play)
        self.assertIsInstance(score, float)
        self.assertIsInstance(reasons, list)

    def test_03_deliverables_manager_scale_stress_500_plays(self):
        """Stress test DeliverablesManager scalability with 500 synthesized plays."""
        manager = DeliverablesManager(output_dir=self.temp_dir / "scale_deliverables")
        synthesized_plays = []
        for i in range(500):
            synthesized_plays.append({
                "play_id": f"play_{i:04d}",
                "snap_ts": float(i * 30),
                "whistle_ts": float(i * 30 + 6),
                "quarter": (i // 125) + 1,
                "clock": f"{15 - (i % 15):02d}:00",
                "possession": "KC" if (i % 2 == 0) else "BUF",
                "down": (i % 4) + 1,
                "distance": "10",
                "yardline": f"KC {20 + (i % 60)}",
                "formation": "shotgun",
                "play_type": "pass" if (i % 2 == 0) else "rush",
                "gain_yards": (i % 25) - 3,
                "is_turnover": (i % 50 == 0),
                "is_touchdown": (i % 75 == 0),
                "is_sack": (i % 20 == 0),
                "crowd_surge_db": 5.0 + (i % 10) * 0.5,
                "confidence": 0.85,
                "commentary": f"Play description for index {i}",
            })

        # Measure export time and memory
        tracemalloc.start()
        hl_file = manager.export_highlights(synthesized_plays, top_n=20)
        pbp_file = manager.export_play_by_play(synthesized_plays)
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.assertTrue(hl_file.exists())
        self.assertTrue(pbp_file.exists())
        with open(hl_file, "r", encoding="utf-8") as f:
            hl_data = json.load(f)
        self.assertEqual(len(hl_data["highlights"]), 20)
        # Ensure peak memory during 500-play compilation is minimal (< 20MB)
        self.assertLess(peak / (1024 * 1024), 20.0)

    def test_04_cli_adversarial_arguments(self):
        """Verify CLI error handling on invalid, nonexistent, or boundary arguments."""
        # A: Missing video argument without --hw-check
        stdout_cap = io.StringIO()
        with patch("sys.stdout", stdout_cap):
            code = cli_main([])
        self.assertEqual(code, 1)

        # B: Nonexistent video file in dry-run mode
        code_bogus = cli_main(["--video", "D:\\NFL AI\\nonexistent_video_path.mp4", "--dry-run"])
        self.assertEqual(code_bogus, 1)

        # C: Hardware check flag execution
        stdout_cap = io.StringIO()
        with patch("sys.stdout", stdout_cap):
            code_hw = cli_main(["--hw-check"])
        self.assertEqual(code_hw, 0)
        self.assertIn("SYSTEM HARDWARE PROFILE", stdout_cap.getvalue())

    def test_05_strict_d_drive_containment_adversarial_check(self):
        """Adversarial audit verifying no runtime temporary artifacts pollute C: drive."""
        cache_specs = HardwareInspector.get_cache_specs()

        # Cache specs must indicate D: drive usage
        self.assertTrue(cache_specs["protected_from_c_exhaustion"])
        for key in ["cache_dir", "temp_dir", "easyocr_dir"]:
            path_val = str(cache_specs[key]).upper()
            self.assertTrue(
                path_val.startswith("D:"),
                f"Cache specification {key} ({path_val}) points outside D: drive!",
            )

        # Verify active temp directory in Python process
        active_temp = tempfile.gettempdir().upper()
        self.assertTrue(active_temp.startswith("D:"), f"Active temp dir {active_temp} is not on D:")

    def test_06_memory_bounds_and_zero_oom_verification(self):
        """Verify active VRAM stays well within the 1.5GB budget and RAM < 300MB."""
        tracemalloc.start()
        master = NFLPipelineMaster(output_dir=self.temp_dir / "mem_audit")
        master.isolate_memory("Stress Test Phase Isolation")

        current_ram, peak_ram = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        peak_ram_mb = peak_ram / (1024 * 1024)
        self.assertLess(peak_ram_mb, 300.0, f"RAM peak {peak_ram_mb:.2f} MB exceeds 300MB budget")

        if torch.cuda.is_available():
            active_vram_gb = torch.cuda.memory_allocated() / (1024**3)
            self.assertLess(active_vram_gb, 1.50, f"Active VRAM {active_vram_gb:.2f} GB exceeds 1.5GB budget")

    def test_07_api_key_pool_exhaustion_failover_simulation(self):
        """Simulate persistent 429 rate limit across all keys and confirm failover handling."""
        km = GoogleKeyPoolManager()
        self.assertGreaterEqual(km.total_keys, 1)

        # Simulate failover with mock function raising 429-like error
        call_count = 0

        def _failing_api_call(key: str):
            nonlocal call_count
            call_count += 1
            raise RuntimeError("ResourceExhausted: 429 Quota Exceeded")

        # Must cleanly raise AllKeysExhaustedError without hanging or crashing Python runtime
        with self.assertRaises(AllKeysExhaustedError):
            km.execute_with_failover(_failing_api_call, max_retries=3)

        self.assertEqual(call_count, 3)


if __name__ == "__main__":
    unittest.main()
