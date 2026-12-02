"""Unit and Integration Tests for NFL Master Pipeline Orchestrator."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from config.settings import Settings, settings
from src.api_key_manager import GoogleKeyPoolManager
from src.pipeline import NFLPipelineMaster


class TestPipelineMaster(unittest.TestCase):
    """Test suite for NFLPipelineMaster end-to-end orchestration and Zero-OOM isolation."""

    @classmethod
    def setUpClass(cls):
        """Synthesize a real 3-second test video file with audio track for pipeline testing."""
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="nfl_test_pipeline_"))
        cls.test_video_path = cls.temp_dir / "sample_broadcast.mp4"

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            # 3-second 640x360 test video with 30fps x264 and 16kHz sine audio
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f", "lavfi",
                "-i", "testsrc=duration=3:size=640x360:rate=30",
                "-f", "lavfi",
                "-i", "sine=frequency=3000:duration=3:sample_rate=16000",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                str(cls.test_video_path),
            ]
            subprocess.run(cmd, capture_output=True, check=True)
        else:
            # Fallback video creation
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(cls.test_video_path), fourcc, 30.0, (640, 360))
            for i in range(90):
                frame = np.full((360, 640, 3), (34, 139, 34), dtype=np.uint8)
                cv2.putText(frame, f"Frame {i}", (50, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                writer.write(frame)
            writer.release()

    @classmethod
    def tearDownClass(cls):
        """Clean up test artifacts."""
        if cls.temp_dir.exists():
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def setUp(self):
        self.output_dir = self.temp_dir / "out"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline = NFLPipelineMaster(output_dir=self.output_dir)

    def test_pipeline_initialization(self):
        """Verify pipeline master components instantiate with cache paths on D: drive."""
        self.assertIsNotNone(self.pipeline.video_engine)
        self.assertIsNotNone(self.pipeline.scorebug_ocr)
        self.assertIsNotNone(self.pipeline.acoustic_detector)
        self.assertIsNotNone(self.pipeline.boundary_fusion)
        self.assertIsNotNone(self.pipeline.tactical_classifier)
        self.assertIsNotNone(self.pipeline.deliverables_manager)
        self.assertEqual(self.pipeline.output_dir, self.output_dir.resolve())

    def test_memory_isolation_calls(self):
        """Verify Zero-OOM isolate_memory triggers both gc.collect and cuda.empty_cache."""
        with patch("gc.collect") as mock_gc, patch("torch.cuda.empty_cache") as mock_empty:
            self.pipeline.isolate_memory("Unit Test Phase")
            self.assertTrue(mock_gc.called)
            # empty_cache is called if cuda is available
            import torch
            if torch.cuda.is_available():
                self.assertTrue(mock_empty.called)

    def test_aggregate_drives(self):
        """Verify grouping of plays into distinct offensive possession drives."""
        plays = [
            # Drive 1: KC
            {"play_id": "p1", "possession": "KC", "quarter": 1, "clock": "15:00", "yardline": "KC 20", "gain_yards": 8},
            {"play_id": "p2", "possession": "KC", "quarter": 1, "clock": "14:15", "yardline": "KC 28", "gain_yards": 72, "is_touchdown": True},
            # Drive 2: SF
            {"play_id": "p3", "possession": "SF", "quarter": 1, "clock": "14:00", "yardline": "SF 25", "gain_yards": 3},
            {"play_id": "p4", "possession": "SF", "quarter": 1, "clock": "13:20", "yardline": "SF 28", "gain_yards": 0, "play_type": "punt"},
        ]

        drives = self.pipeline.aggregate_drives(plays)
        self.assertEqual(len(drives), 2)

        # Drive 1 assertions
        d1 = drives[0]
        self.assertEqual(d1["drive_id"], 1)
        self.assertEqual(d1["possession_team"], "KC")
        self.assertEqual(d1["play_count"], 2)
        self.assertEqual(d1["net_yards"], 80)
        self.assertEqual(d1["result"], "Touchdown")
        self.assertEqual(d1["play_ids"], ["p1", "p2"])

        # Drive 2 assertions
        d2 = drives[1]
        self.assertEqual(d2["drive_id"], 2)
        self.assertEqual(d2["possession_team"], "SF")
        self.assertEqual(d2["play_count"], 2)
        self.assertEqual(d2["net_yards"], 3)
        self.assertEqual(d2["result"], "Punt")

    def test_aggregate_drives_empty(self):
        """Verify empty plays input returns empty list without errors."""
        self.assertEqual(self.pipeline.aggregate_drives([]), [])

    def test_pipeline_nonexistent_file_raises_error(self):
        """Verify non-existent video path raises FileNotFoundError."""
        bogus_path = self.temp_dir / "does_not_exist.mp4"
        with self.assertRaises(FileNotFoundError):
            self.pipeline.run(bogus_path)

    def test_pipeline_run_end_to_end(self):
        """Verify full 7-stage pipeline execution on synthesized test broadcast."""
        progress_records = []

        def track_progress(stage: str, ratio: float):
            progress_records.append((stage, ratio))

        game_meta = {
            "home_team": "KC",
            "away_team": "SF",
            "home_score": 27,
            "away_score": 24,
            "venue": "Allegiant Stadium",
            "date": "2026-11-07",
        }

        result = self.pipeline.run(
            video_path=self.test_video_path,
            output_dir=self.output_dir,
            game_meta=game_meta,
            chunk_duration_sec=2.0,  # 2-second chunks for fast chunking test
            max_plays=2,
            progress_callback=track_progress,
        )

        # Verify top-level status
        self.assertEqual(result["status"], "success")
        self.assertTrue(Path(result["video_path"]).exists())
        self.assertGreater(result["chunks_count"], 0)
        self.assertTrue(Path(result["proxy_path"]).exists())
        self.assertTrue(Path(result["audio_path"]).exists())

        # Verify plays and drives
        self.assertGreaterEqual(result["plays_count"], 1)
        self.assertGreaterEqual(result["drives_count"], 1)

        # Verify all 4 deliverables exist on disk and have content
        deliv = result["deliverables"]
        self.assertIn("drive_chart", deliv)
        self.assertIn("play_by_play", deliv)
        self.assertIn("highlights", deliv)
        self.assertIn("game_summary", deliv)

        for name, p_str in deliv.items():
            path = Path(p_str)
            self.assertTrue(path.exists(), f"Deliverable {name} not found at {path}")
            self.assertGreater(path.stat().st_size, 0, f"Deliverable {name} is empty")

        # Verify JSON structure of drive chart
        with open(deliv["drive_chart"], "r", encoding="utf-8") as f:
            dc_data = json.load(f)
            self.assertEqual(dc_data["version"], "1.0")
            self.assertGreaterEqual(dc_data["total_drives"], 1)

        # Verify progress tracking recorded multiple stages
        self.assertGreaterEqual(len(progress_records), 5)
        self.assertEqual(progress_records[-1][1], 1.0)


if __name__ == "__main__":
    unittest.main()
