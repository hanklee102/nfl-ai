"""Empirical Challenger Adversarial Stress Suite for Milestone 4.

Written by challenger_m4_r3_1 to empirically probe:
1. Exhaustive drive aggregation null/missing field permutation stress test.
2. Deliverables manager extreme null and malformed telemetry stress test.
3. Concurrency stress of mkdtemp on D: drive cache.
4. Video without audio track end-to-end integration verification.
5. Zero C: drive leakage and memory limit audit under load.
"""

from __future__ import annotations

import concurrent.futures
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import tracemalloc
import unittest

import torch

from config.settings import settings
from src.deliverables import DeliverablesManager
from src.pipeline import NFLPipelineMaster
from src.tactical_analyzer import TacticalPlayClassifier


class TestMilestone4AdversarialStress(unittest.TestCase):
    """Stress tests and boundary condition mining for M4."""

    @classmethod
    def setUpClass(cls):
        temp_dir = Path("D:/NFL AI/cache/temp")
        temp_dir.mkdir(parents=True, exist_ok=True)
        cls.test_root = Path(tempfile.mkdtemp(prefix="challenger_adv_stress_", dir=str(temp_dir)))
        cls.ffmpeg_bin = shutil.which("ffmpeg")

        # Create 2-second silent test video (0 audio channels)
        cls.silent_video = cls.test_root / "silent_test_2s.mp4"
        if cls.ffmpeg_bin:
            cmd = [
                cls.ffmpeg_bin, "-y",
                "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=10",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(cls.silent_video),
            ]
            subprocess.run(cmd, capture_output=True, check=True)

    @classmethod
    def tearDownClass(cls):
        if cls.test_root.exists():
            shutil.rmtree(cls.test_root, ignore_errors=True)

    def test_drive_aggregation_null_and_missing_field_permutations(self):
        """Stress test aggregate_drives across extreme edge cases: None, missing keys, negatives."""
        pipeline = NFLPipelineMaster(output_dir=self.test_root / "dummy_out")

        # Case 1: Empty plays list
        self.assertEqual(pipeline.aggregate_drives([]), [])

        # Case 2: Plays with missing or None attributes
        adversarial_plays = [
            # Drive 1 (KC)
            {"possession": "KC", "gain_yards": None, "quarter": None, "clock": None, "yardline": None},
            {"possession": "KC", "gain_yards": 0, "quarter": 1, "clock": "14:20", "yardline": "OWN 25"},
            {"possession": "KC", "gain_yards": None, "quarter": 1, "is_turnover": True},
            # Drive 2 (SF)
            {"possession": "SF", "gain_yards": -8, "quarter": 1, "is_sack": True},
            {"possession": "SF", "gain_yards": 22, "quarter": 1},
            {"possession": "SF", "gain_yards": None, "quarter": 1, "is_touchdown": True},
            # Drive 3 (Unknown team)
            {"gain_yards": None},  # No possession specified! Defaults to "TEAM"
            {"possession": "TEAM", "gain_yards": 5, "play_type": "field_goal"},
            # Drive 4 (KC) with negative net yards
            {"possession": "KC", "gain_yards": -3},
            {"possession": "KC", "gain_yards": None},
            {"possession": "KC", "gain_yards": -4, "play_type": "punt"},
        ]

        drives = pipeline.aggregate_drives(adversarial_plays)
        self.assertEqual(len(drives), 4, f"Expected 4 distinct drives, got {len(drives)}")

        # Audit Drive 1
        d1 = drives[0]
        self.assertEqual(d1["possession_team"], "KC")
        self.assertEqual(d1["play_count"], 3)
        self.assertEqual(d1["net_yards"], 0)
        self.assertEqual(d1["result"], "Turnover")
        self.assertEqual(d1["start_quarter"], 1)
        self.assertEqual(d1["start_clock"], "15:00")
        self.assertEqual(d1["start_yardline"], "OWN 25")

        # Audit Drive 2
        d2 = drives[1]
        self.assertEqual(d2["possession_team"], "SF")
        self.assertEqual(d2["play_count"], 3)
        self.assertEqual(d2["net_yards"], 14)  # -8 + 22 + 0 = 14
        self.assertEqual(d2["result"], "Touchdown")

        # Audit Drive 3
        d3 = drives[2]
        self.assertEqual(d3["possession_team"], "TEAM")
        self.assertEqual(d3["net_yards"], 5)
        self.assertEqual(d3["result"], "Field Goal")

        # Audit Drive 4
        d4 = drives[3]
        self.assertEqual(d4["possession_team"], "KC")
        self.assertEqual(d4["net_yards"], -7)
        self.assertEqual(d4["result"], "Punt")

    def test_drive_aggregation_large_scale_stress(self):
        """Stress aggregate_drives with 2,000 plays of randomly interleaved None/integers."""
        pipeline = NFLPipelineMaster(output_dir=self.test_root / "dummy_out")
        plays = []
        for i in range(2000):
            pos = "TEAM_A" if (i // 5) % 2 == 0 else "TEAM_B"
            gain = None if i % 3 == 0 else (i % 25 - 5)
            plays.append({"possession": pos, "gain_yards": gain, "quarter": 1 + (i // 500)})

        drives = pipeline.aggregate_drives(plays)
        self.assertEqual(len(drives), 400)
        for d in drives:
            self.assertIsInstance(d["net_yards"], int)
            self.assertEqual(d["play_count"], 5)

    def test_deliverables_manager_malformed_box_score_and_plays(self):
        """Adversarial challenge on DeliverablesManager with malformed inputs."""
        dm = DeliverablesManager()
        out_dir = self.test_root / "deliv_stress"
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Severely degenerate game_meta (box_score with None, empty dicts, missing scores)
        degenerate_meta = {
            "home_team": "KC",
            "away_team": "SF",
            "home_score": 10,
            "away_score": 7,
            "box_score": {
                "Q1": None,
                "Q2": {},
                "Q3": {"away": None, "home": None},
                "Q4": {"away": 7, "home": 10},
                "OT": None,
            },
        }

        # 2. Plays with None for gain_yards, missing fields
        degenerate_plays = [
            {"play_id": "p1", "possession": "KC", "gain_yards": None, "quarter": None},
            {"play_id": "p2", "possession": "KC", "gain_yards": 25, "quarter": 4, "is_touchdown": True},
            {"play_id": "p3", "possession": "SF", "gain_yards": None},
        ]

        # 3. Empty drives
        degenerate_drives = []

        delivs = dm.generate_all(
            game_meta=degenerate_meta,
            drives=degenerate_drives,
            plays=degenerate_plays,
            output_dir=out_dir,
        )

        for key, p in delivs.items():
            path_obj = Path(p)
            self.assertTrue(path_obj.exists(), f"File {p} must exist")
            self.assertGreater(path_obj.stat().st_size, 0, f"File {p} cannot be empty")

        # Inspect generated game summary markdown
        summary_text = Path(delivs["game_summary"]).read_text(encoding="utf-8")
        self.assertIn("KC", summary_text)
        self.assertIn("SF", summary_text)
        self.assertIn("Box Score", summary_text)
        self.assertIn("Player Accolades", summary_text)
        self.assertIn("Offensive Player of the Game", summary_text)

    def test_concurrent_mkdtemp_scratch_isolation(self):
        """Test multi-threaded concurrent creation and teardown of mkdtemp dirs on D: drive."""
        temp_base = Path("D:/NFL AI/cache/temp")
        temp_base.mkdir(parents=True, exist_ok=True)

        def worker_task(thread_id: int):
            dir_path = Path(tempfile.mkdtemp(prefix=f"concurrency_test_{thread_id}_", dir=str(temp_base)))
            self.assertTrue(dir_path.exists())
            self.assertEqual(dir_path.resolve().drive.upper(), "D:")
            # Write a scratch file
            test_file = dir_path / "scratch.txt"
            test_file.write_text(f"thread_{thread_id}_payload", encoding="utf-8")
            self.assertEqual(test_file.read_text(encoding="utf-8"), f"thread_{thread_id}_payload")
            # Teardown
            shutil.rmtree(dir_path, ignore_errors=True)
            return True

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(worker_task, i) for i in range(20)]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]

        self.assertEqual(len(results), 20)
        self.assertTrue(all(results))

    def test_pipeline_on_silent_video_complete_integration(self):
        """Execute full NFLPipelineMaster on silent video (0 audio channels) and assert results."""
        out_dir = self.test_root / "silent_pipeline_out"
        pipeline = NFLPipelineMaster(output_dir=out_dir)

        result = pipeline.run(
            video_path=self.silent_video,
            output_dir=out_dir,
            chunk_duration_sec=2.0,
            max_plays=1,
        )

        self.assertEqual(result["status"], "success")
        self.assertIsNone(result.get("audio_path"), "audio_path must be strictly None when video has no audio")
        self.assertEqual(result["metadata"]["audio_channels"], 0)
        self.assertGreaterEqual(len(result["deliverables"]), 4)

        for name, deliv_path in result["deliverables"].items():
            p = Path(deliv_path)
            self.assertTrue(p.exists())
            self.assertGreater(p.stat().st_size, 0)
            self.assertEqual(p.resolve().drive.upper(), "D:", "Deliverable leaked off D: drive")

    def test_c_drive_leakage_and_memory_limits(self):
        """Empirically audit environment, tempfiles, EasyOCR paths, and memory usage."""
        tracemalloc.start()

        # Check drive mappings
        self.assertTrue(os.environ.get("TEMP", "").upper().startswith("D:"), "TEMP must be on D:")
        self.assertTrue(os.environ.get("TMP", "").upper().startswith("D:"), "TMP must be on D:")
        self.assertTrue(tempfile.gettempdir().upper().startswith("D:"), "tempfile dir must be on D:")
        self.assertTrue(str(settings.CACHE_DIR).upper().startswith("D:"), "CACHE_DIR must be on D:")

        # Probe memory footprint of tactical analyzer & deliverables
        t = TacticalPlayClassifier()
        dm = DeliverablesManager()

        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        peak_mb = peak / (1024 * 1024)
        print(f"\n[EMPIRICAL STRESS TRACEMALLOC] Peak RAM: {peak_mb:.2f} MB")
        self.assertLess(peak_mb, 300.0, f"Peak RAM exceeded 300MB limit: {peak_mb:.2f} MB")

        if torch.cuda.is_available():
            cuda_alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            print(f"[EMPIRICAL STRESS CUDA] Active VRAM: {cuda_alloc_mb:.2f} MB")
            self.assertLess(cuda_alloc_mb, 1500.0, f"CUDA VRAM exceeded 1500MB limit: {cuda_alloc_mb:.2f} MB")


if __name__ == "__main__":
    unittest.main()
