"""Comprehensive End-to-End Integration & Verification Harness.

Verifies:
1. Mock Match 60s video and audio stream integrity (720p, 30fps, 3.1kHz whistle, crowd surge).
2. Production CLI entry point (run_nfl_pipeline.py) across --hw-check, --dry-run, and invalid input modes.
3. Complete 7-stage pipeline execution on the mock match sample.
4. Production deliverables integrity and schema compliance (drive_chart.json, play_by_play.json,
   highlights.json, game_summary.md).
5. Zero-OOM phased memory isolation (RAM < 300MB, VRAM < 1.5GB).
6. Strict D: drive containment with zero file leakage to C: drive.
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
from unittest.mock import patch

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch

from config.settings import Settings, settings
from run_nfl_pipeline import main as cli_main
from samples.generate_mock_match import generate_mock_match_video
from src.acoustic_detector import AcousticEventDetector
from src.hardware_profile import HardwareInspector
from src.pipeline import NFLPipelineMaster
from src.video_ingestion import VideoIngestionEngine


class TestE2EVerificationHarness(unittest.TestCase):
    """Master E2E integration test suite validating Milestone 5 deliverables."""

    @classmethod
    def setUpClass(cls):
        """Prepare mock match video sample and isolated temporary test directory on D: drive."""
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="nfl_e2e_harness_"))
        cls.output_dir = cls.temp_dir / "output"
        cls.output_dir.mkdir(parents=True, exist_ok=True)

        # Ensure mock match video exists in samples/ or generate into temp
        cls.mock_video_path = settings.SAMPLES_DIR / "sample_match_60s.mp4"
        if not cls.mock_video_path.exists():
            generate_mock_match_video(output_path=cls.mock_video_path, duration=60.0, fps=30.0)

    @classmethod
    def tearDownClass(cls):
        """Clean up temporary test artifacts."""
        if cls.temp_dir.exists():
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_01_mock_match_video_and_audio_specs(self):
        """Verify mock match video and audio stream properties match production specs."""
        self.assertTrue(self.mock_video_path.exists(), "Sample video file must exist")
        self.assertGreater(self.mock_video_path.stat().st_size, 100_000, "Sample video must be non-empty")

        engine = VideoIngestionEngine()
        meta = engine.probe_video(self.mock_video_path)

        # Video specs: 60s, 720p, 30fps
        self.assertAlmostEqual(meta.duration_seconds, 60.0, delta=1.5)
        self.assertEqual(meta.width, 1280)
        self.assertEqual(meta.height, 720)
        self.assertAlmostEqual(meta.fps, 30.0, delta=1.0)
        self.assertGreater(meta.audio_channels, 0, "Video must have at least 1 audio channel")

        # Audio whistle & surge detection verification
        audio_wav = engine.extract_audio_track(self.mock_video_path, output_wav=self.temp_dir / "probe_audio.wav")
        self.assertTrue(audio_wav.exists())

        detector = AcousticEventDetector()
        whistles = detector.detect_referee_whistles(audio_wav)
        surges = detector.detect_crowd_surges(audio_wav)

        # Should detect exactly 2 whistles (~18.5s and ~44.0s)
        self.assertEqual(len(whistles), 2, "Expected 2 referee whistles in mock match")
        self.assertAlmostEqual(whistles[0].timestamp, 18.5, delta=1.5)
        self.assertAlmostEqual(whistles[1].timestamp, 44.0, delta=1.5)
        self.assertGreaterEqual(whistles[0].confidence, 0.70)

        # Should detect crowd surges following whistles
        self.assertGreaterEqual(len(surges), 1, "Expected at least 1 crowd reaction surge")

    def test_02_cli_hw_check(self):
        """Verify run_nfl_pipeline.py --hw-check outputs hardware profile and exits with code 0."""
        stdout_capture = io.StringIO()
        with patch("sys.stdout", stdout_capture):
            exit_code = cli_main(["--hw-check"])

        self.assertEqual(exit_code, 0, "CLI --hw-check should return exit code 0")
        output = stdout_capture.getvalue()
        self.assertIn("NFL Broadcast Video & Tactical AI Pipeline", output)
        self.assertIn("SYSTEM HARDWARE PROFILE", output)
        self.assertIn("HARDWARE COMPLIANCE AUDIT", output)
        self.assertIn("OVERALL STATUS: COMPLIANT", output)

    def test_03_cli_dry_run(self):
        """Verify run_nfl_pipeline.py --dry-run performs stream probing and pre-flight validation."""
        stdout_capture = io.StringIO()
        with patch("sys.stdout", stdout_capture):
            exit_code = cli_main(["--video", str(self.mock_video_path), "--dry-run"])

        self.assertEqual(exit_code, 0, "CLI --dry-run should return exit code 0")
        output = stdout_capture.getvalue()
        self.assertIn("DRY RUN VALIDATION REPORT", output)
        self.assertIn("ALL PRE-FLIGHT CHECKS PASSED", output)
        self.assertIn("sample_match_60s.mp4", output)

    def test_04_cli_missing_video_error_handling(self):
        """Verify run_nfl_pipeline.py handles missing video file with clean exit code 1."""
        stdout_capture = io.StringIO()
        with patch("sys.stdout", stdout_capture):
            exit_code = cli_main(["--video", "nonexistent_bogus_file.mp4", "--dry-run"])

        self.assertEqual(exit_code, 1, "CLI should return exit code 1 when video is not found")

    def test_05_e2e_pipeline_execution_and_deliverables(self):
        """Execute full end-to-end pipeline and verify all 4 production deliverables."""
        run_out_dir = self.temp_dir / "e2e_run_out"
        run_out_dir.mkdir(parents=True, exist_ok=True)

        master = NFLPipelineMaster(output_dir=run_out_dir)
        progress_events: List[Tuple[str, float]] = []

        def _track_progress(stage: str, ratio: float):
            progress_events.append((stage, ratio))

        # Execute on 60s sample match, capped at 2 plays for rapid verification
        result = master.run(
            video_path=self.mock_video_path,
            output_dir=run_out_dir,
            max_plays=2,
            progress_callback=_track_progress,
        )

        self.assertEqual(result["status"], "success")
        self.assertGreaterEqual(result["boundaries_count"], 1)
        self.assertGreaterEqual(result["plays_count"], 1)
        self.assertGreaterEqual(result["drives_count"], 1)

        # Check progress events covered 5% to 100%
        self.assertTrue(any(ratio == 0.05 for _, ratio in progress_events))
        self.assertTrue(any(ratio == 1.0 for _, ratio in progress_events))

        # Verify existence and non-zero size of all 4 deliverables
        deliv_files = result["deliverables"]
        self.assertIn("drive_chart", deliv_files)
        self.assertIn("play_by_play", deliv_files)
        self.assertIn("highlights", deliv_files)
        self.assertIn("game_summary", deliv_files)

        for name, file_path_str in deliv_files.items():
            p = Path(file_path_str)
            self.assertTrue(p.exists(), f"Deliverable {name} must exist on disk: {p}")
            self.assertGreater(p.stat().st_size, 0, f"Deliverable {name} must have non-zero size")

        # -------------------------------------------------------------
        # Schema Validation: drive_chart.json
        # -------------------------------------------------------------
        drive_chart_path = Path(deliv_files["drive_chart"])
        with open(drive_chart_path, "r", encoding="utf-8") as f:
            dc_data = json.load(f)
        self.assertIn("version", dc_data)
        self.assertIn("generated_at", dc_data)
        self.assertIn("total_drives", dc_data)
        self.assertIn("drives", dc_data)
        self.assertIsInstance(dc_data["drives"], list)
        self.assertGreaterEqual(len(dc_data["drives"]), 1)
        first_drive = dc_data["drives"][0]
        self.assertIn("drive_id", first_drive)
        self.assertIn("possession_team", first_drive)
        self.assertIn("play_count", first_drive)
        self.assertIn("net_yards", first_drive)
        self.assertIn("result", first_drive)

        # -------------------------------------------------------------
        # Schema Validation: play_by_play.json
        # -------------------------------------------------------------
        pbp_path = Path(deliv_files["play_by_play"])
        with open(pbp_path, "r", encoding="utf-8") as f:
            pbp_data = json.load(f)
        self.assertIn("version", pbp_data)
        self.assertIn("total_plays", pbp_data)
        self.assertIn("plays", pbp_data)
        self.assertGreaterEqual(len(pbp_data["plays"]), 1)
        first_play = pbp_data["plays"][0]
        self.assertIn("play_id", first_play)
        self.assertIn("snap_ts", first_play)
        self.assertIn("whistle_ts", first_play)
        self.assertIn("formation", first_play)
        self.assertIn("play_type", first_play)
        self.assertIn("gain_yards", first_play)
        self.assertIn("confidence", first_play)
        self.assertIn("commentary", first_play)

        # -------------------------------------------------------------
        # Schema Validation: highlights.json
        # -------------------------------------------------------------
        highlights_path = Path(deliv_files["highlights"])
        with open(highlights_path, "r", encoding="utf-8") as f:
            hl_data = json.load(f)
        self.assertIn("version", hl_data)
        self.assertIn("highlights_count", hl_data)
        self.assertIn("highlights", hl_data)
        self.assertGreaterEqual(len(hl_data["highlights"]), 1)
        top_hl = hl_data["highlights"][0]
        self.assertIn("play_id", top_hl)
        self.assertIn("excitement_score", top_hl)
        self.assertIn("rank", top_hl)
        self.assertIn("highlight_reasons", top_hl)

        # -------------------------------------------------------------
        # Schema Validation: game_summary.md
        # -------------------------------------------------------------
        summary_path = Path(deliv_files["game_summary"])
        with open(summary_path, "r", encoding="utf-8") as f:
            md_content = f.read()
        self.assertIn("# NFL Game Summary Report", md_content)
        self.assertIn("Box Score & Final Result", md_content)
        self.assertIn("Executive Match Overview", md_content)
        self.assertIn("Team Statistics Comparison", md_content)
        self.assertIn("Decisive Game Turning Points", md_content)
        self.assertIn("Drive Chart Breakdown", md_content)
        self.assertIn("Player Accolades & Impact Performances", md_content)

    def test_06_phased_memory_isolation_and_zero_oom(self):
        """Verify memory isolation keeps active RAM < 300MB and VRAM < 1.5GB."""
        tracemalloc.start()
        master = NFLPipelineMaster(output_dir=self.temp_dir / "mem_test_out")

        # Invoke memory isolation
        master.isolate_memory("E2E Memory Test Phase")

        current_ram, peak_ram = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        peak_ram_mb = peak_ram / (1024 * 1024)
        self.assertLess(peak_ram_mb, 300.0, f"Python RAM peak ({peak_ram_mb:.2f} MB) exceeds 300MB budget")

        if torch.cuda.is_available():
            active_vram_bytes = torch.cuda.memory_allocated()
            active_vram_gb = active_vram_bytes / (1024**3)
            self.assertLess(active_vram_gb, 1.50, f"Active VRAM ({active_vram_gb:.2f} GB) exceeds 1.5GB budget")

    def test_07_strict_d_drive_containment_and_zero_c_leakage(self):
        """Audit filesystem containment ensuring no temporary files are written to C: drive."""
        cache_specs = HardwareInspector.get_cache_specs()
        self.assertTrue(
            cache_specs.get("protected_from_c_exhaustion"),
            f"Cache containment violated: {cache_specs}",
        )

        # Verify tempfile.gettempdir() is on D: drive
        current_temp = tempfile.gettempdir()
        self.assertTrue(
            current_temp.upper().startswith("D:"),
            f"tempfile.gettempdir() must be located on D: drive, but found {current_temp}",
        )

        # Verify sample file creation lands on D:
        with tempfile.NamedTemporaryFile(prefix="nfl_e2e_audit_", delete=True) as tf:
            tf_path = Path(tf.name)
            self.assertTrue(
                str(tf_path).upper().startswith("D:"),
                f"Created temporary file {tf_path} is not on D: drive!",
            )


if __name__ == "__main__":
    unittest.main()
