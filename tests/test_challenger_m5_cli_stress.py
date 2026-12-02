"""Adversarial stress-testing suite for the NFL AI Master CLI (run_nfl_pipeline.py).

Rigorous empirical challenge validating:
1. Missing, 0-byte, and corrupt video inputs (graceful rejection, code != 0).
2. Missing and empty Gemini API key environments (seamless fallback to tactical engine).
3. Extreme parameters (--max-plays 0, --max-plays 1, --chunk-duration 5, --chunk-duration 7200).
4. Custom non-existent output and cache directory auto-creation on D: drive.
5. CLI flag precedence and interaction (--hw-check vs --dry-run).
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from run_nfl_pipeline import main as cli_main
from src.video_ingestion import VideoIngestionEngine


class TestChallengerM5CliStress(unittest.TestCase):
    """Empirical adversarial stress harness for run_nfl_pipeline.py."""

    @classmethod
    def setUpClass(cls):
        cls.project_root = Path(__file__).resolve().parent.parent
        cls.sample_video = cls.project_root / "samples" / "sample_match_60s.mp4"
        if not cls.sample_video.exists():
            raise FileNotFoundError(f"Required test sample video missing: {cls.sample_video}")

    def setUp(self):
        self._orig_tempdir = tempfile.tempdir
        self._orig_env_temp = os.environ.get("TEMP")
        self._orig_env_tmp = os.environ.get("TMP")
        self._orig_env_tmpdir = os.environ.get("TMPDIR")
        # Ensure base temp dir exists before calling mkdtemp
        if tempfile.tempdir and not Path(tempfile.tempdir).exists():
            from config.settings import settings as default_settings
            tempfile.tempdir = str(default_settings.TEMP_DIR)
        self.temp_dir = Path(tempfile.mkdtemp(prefix="nfl_stress_"))

    def tearDown(self):
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)
        # Restore original tempdir and env vars to prevent global pollution
        tempfile.tempdir = self._orig_tempdir
        if self._orig_env_temp is not None:
            os.environ["TEMP"] = self._orig_env_temp
        if self._orig_env_tmp is not None:
            os.environ["TMP"] = self._orig_env_tmp
        if self._orig_env_tmpdir is not None:
            os.environ["TMPDIR"] = self._orig_env_tmpdir

    # -------------------------------------------------------------------------
    # Scenario 1: Missing Video Inputs
    # -------------------------------------------------------------------------
    def test_01_cli_missing_video_dry_run(self):
        """Verify non-existent video path in dry-run returns exit code 1 with clean error."""
        nonexistent = self.temp_dir / "does_not_exist.mp4"
        capture = io.StringIO()
        with patch("sys.stdout", capture):
            code = cli_main(["--video", str(nonexistent), "--dry-run"])

        self.assertEqual(code, 1, "CLI should return exit code 1 for non-existent video")
        output = capture.getvalue()
        self.assertIn("[FAIL]", output)
        self.assertIn("does not exist", output)

    def test_02_cli_missing_video_full_pipeline(self):
        """Verify non-existent video path in full pipeline returns exit code 1 without unhandled crash."""
        nonexistent = self.temp_dir / "does_not_exist.mp4"
        capture = io.StringIO()
        with patch("sys.stdout", capture):
            code = cli_main(["--video", str(nonexistent)])

        self.assertEqual(code, 1, "CLI should return exit code 1 for non-existent video in normal mode")

    def test_03_cli_missing_video_flag(self):
        """Verify CLI invocation without --video returns exit code 1 and prints usage."""
        capture = io.StringIO()
        with patch("sys.stdout", capture):
            code = cli_main([])

        self.assertEqual(code, 1, "CLI without --video and without --hw-check should exit 1")
        output = capture.getvalue()
        self.assertIn("Argument --video is required unless --hw-check is specified", output)

    # -------------------------------------------------------------------------
    # Scenario 2: 0-Byte and Corrupted Video Files
    # -------------------------------------------------------------------------
    def test_04_cli_zero_byte_video_dry_run(self):
        """Verify 0-byte video file is rejected in dry-run with code 1 and descriptive error."""
        zero_byte_file = self.temp_dir / "empty.mp4"
        zero_byte_file.write_bytes(b"")

        capture = io.StringIO()
        with patch("sys.stdout", capture):
            code = cli_main(["--video", str(zero_byte_file), "--dry-run"])

        self.assertEqual(code, 1, "0-byte video must be rejected with exit code 1")
        output = capture.getvalue()
        self.assertIn("[FAIL]", output)
        self.assertIn("empty (0 bytes)", output)

    def test_05_cli_zero_byte_video_full_pipeline(self):
        """Verify 0-byte video file is trapped in full pipeline with code 1."""
        zero_byte_file = self.temp_dir / "empty.mp4"
        zero_byte_file.write_bytes(b"")

        capture = io.StringIO()
        with patch("sys.stdout", capture):
            code = cli_main(["--video", str(zero_byte_file)])

        self.assertEqual(code, 1, "0-byte video must be trapped with exit code 1 in full pipeline")

    def test_06_cli_corrupted_video_file_dry_run(self):
        """Verify corrupted pseudo-video binary stream is caught and rejected in dry-run with code 1."""
        corrupt_file = self.temp_dir / "corrupted_garbage.mp4"
        # 1024 bytes of non-decodable pseudo-random binary data
        corrupt_file.write_bytes(b"\x00\xff\xfe\xfd\x01\x02\x03\x04" * 128)

        capture = io.StringIO()
        with patch("sys.stdout", capture):
            code = cli_main(["--video", str(corrupt_file), "--dry-run"])

        self.assertEqual(code, 1, "Corrupted video container must be rejected with exit code 1")
        output = capture.getvalue()
        self.assertIn("[FAIL]", output)

    # -------------------------------------------------------------------------
    # Scenario 3: Flag Precedence & Interactions
    # -------------------------------------------------------------------------
    def test_07_cli_hw_check_and_dry_run_precedence(self):
        """Verify --hw-check takes priority when combined with --dry-run and exits 0."""
        capture = io.StringIO()
        with patch("sys.stdout", capture):
            code = cli_main(["--hw-check", "--dry-run"])

        self.assertEqual(code, 0, "CLI with --hw-check should succeed with exit code 0")
        output = capture.getvalue()
        self.assertIn("HARDWARE COMPLIANCE AUDIT", output)
        self.assertIn("OVERALL STATUS: COMPLIANT", output)

    def test_08_cli_dry_run_without_video(self):
        """Verify --dry-run without --video is rejected with exit code 1."""
        capture = io.StringIO()
        with patch("sys.stdout", capture):
            code = cli_main(["--dry-run"])

        self.assertEqual(code, 1, "Dry run without video must exit 1")
        output = capture.getvalue()
        self.assertIn("Argument --video is required unless --hw-check is specified", output)

    # -------------------------------------------------------------------------
    # Scenario 4: Missing or Empty API Key Environments
    # -------------------------------------------------------------------------
    def test_09_cli_missing_env_path_dry_run(self):
        """Verify dry-run rejects missing .env file with exit code 1."""
        missing_env = self.temp_dir / "nonexistent.env"
        capture = io.StringIO()
        with patch("sys.stdout", capture):
            code = cli_main([
                "--video", str(self.sample_video),
                "--env-path", str(missing_env),
                "--dry-run",
            ])

        self.assertEqual(code, 1, "Dry run with missing .env must exit 1")
        output = capture.getvalue()
        self.assertIn("[FAIL]", output)
        self.assertIn("No API keys found", output)

    def test_10_cli_empty_env_path_dry_run(self):
        """Verify dry-run rejects empty .env file with exit code 1."""
        empty_env = self.temp_dir / "empty.env"
        empty_env.write_text("# Only comments\n\n", encoding="utf-8")

        capture = io.StringIO()
        with patch("sys.stdout", capture):
            code = cli_main([
                "--video", str(self.sample_video),
                "--env-path", str(empty_env),
                "--dry-run",
            ])

        self.assertEqual(code, 1, "Dry run with empty .env must exit 1")
        output = capture.getvalue()
        self.assertIn("[FAIL]", output)
        self.assertIn("No API keys found", output)

    # -------------------------------------------------------------------------
    # Scenario 5: Non-existent Custom Output and Cache Directories
    # -------------------------------------------------------------------------
    def test_11_cli_custom_directories_auto_creation(self):
        """Verify custom non-existent output-dir and cache-dir handle gracefully in dry-run and are created in full run."""
        custom_out = self.temp_dir / "custom_output_dir"
        custom_cache = self.temp_dir / "custom_cache_dir"
        self.assertFalse(custom_out.exists())
        self.assertFalse(custom_cache.exists())

        # 1. Dry run handles non-existent custom directories gracefully without error
        capture = io.StringIO()
        with patch("sys.stdout", capture):
            code = cli_main([
                "--video", str(self.sample_video),
                "--output-dir", str(custom_out),
                "--cache-dir", str(custom_cache),
                "--dry-run",
            ])
        self.assertEqual(code, 0, "Dry run with custom dirs should succeed gracefully")

        # 2. Full pipeline run auto-creates custom directories on disk
        from config.settings import Settings
        from src.pipeline import NFLPipelineMaster
        pipeline_settings = Settings(cache_dir=custom_cache)
        NFLPipelineMaster(pipeline_settings=pipeline_settings, output_dir=custom_out)

        self.assertTrue(custom_out.exists(), "Output directory must be created")
        self.assertTrue(custom_cache.exists(), "Cache directory must be created")

    # -------------------------------------------------------------------------
    # Scenario 6: Extreme Chunk Duration Parameters
    # -------------------------------------------------------------------------
    def test_12_video_engine_extreme_chunk_duration_large(self):
        """Verify lossless chunking handles chunk_duration=7200s (2 hrs) without failing."""
        engine = VideoIngestionEngine(cache_dir=self.temp_dir / "cache")
        chunk_out = self.temp_dir / "chunks_7200s"

        chunks = engine.chunk_video(
            video_path=self.sample_video,
            chunk_duration_sec=7200.0,
            output_dir=chunk_out,
        )

        self.assertEqual(len(chunks), 1, "A 60s video chunked with duration 7200s should produce exactly 1 chunk")
        self.assertTrue(chunks[0].exists())
        self.assertGreater(chunks[0].stat().st_size, 0)

    def test_13_video_engine_extreme_chunk_duration_small(self):
        """Verify lossless chunking handles chunk_duration=5.0s (12 chunks) without failing."""
        engine = VideoIngestionEngine(cache_dir=self.temp_dir / "cache")
        chunk_out = self.temp_dir / "chunks_5s"

        chunks = engine.chunk_video(
            video_path=self.sample_video,
            chunk_duration_sec=5.0,
            output_dir=chunk_out,
        )

        # 60.0s / 5.0s = 12 chunks
        self.assertEqual(len(chunks), 12, "A 60s video chunked with duration 5.0s should produce 12 chunks")
        for chunk in chunks:
            self.assertTrue(chunk.exists())
            self.assertGreater(chunk.stat().st_size, 0)

    # -------------------------------------------------------------------------
    # Scenario 7: Extreme Max-Plays Capping & Clean Fallback In Full Pipeline
    # -------------------------------------------------------------------------
    def test_14_cli_full_pipeline_max_plays_1_and_empty_env_fallback(self):
        """Verify full pipeline execution with --max-plays 1 and empty .env produces valid deliverables with narrative fallback."""
        empty_env = self.temp_dir / "empty.env"
        empty_env.write_text("# Empty env file\n", encoding="utf-8")
        run_out = self.temp_dir / "run_out_max_plays_1"

        capture = io.StringIO()
        with patch("sys.stdout", capture):
            code = cli_main([
                "--video", str(self.sample_video),
                "--env-path", str(empty_env),
                "--max-plays", "1",
                "--output-dir", str(run_out),
            ])

        self.assertEqual(code, 0, "Full pipeline with --max-plays 1 and empty env should succeed")
        output = capture.getvalue()
        self.assertIn("PIPELINE EXECUTION SUCCESSFUL", output)
        self.assertIn("1 plays extracted & classified", output)

        # Verify all 4 deliverables exist on disk
        drive_chart = run_out / "drive_chart.json"
        play_by_play = run_out / "play_by_play.json"
        highlights = run_out / "highlights.json"
        game_summary = run_out / "game_summary.md"

        self.assertTrue(drive_chart.exists() and drive_chart.stat().st_size > 0)
        self.assertTrue(play_by_play.exists() and play_by_play.stat().st_size > 0)
        self.assertTrue(highlights.exists() and highlights.stat().st_size > 0)
        self.assertTrue(game_summary.exists() and game_summary.stat().st_size > 0)

        # Verify play_by_play contains exactly 1 play with fallback narrative commentary
        pbp_data = json.loads(play_by_play.read_text(encoding="utf-8"))
        self.assertEqual(pbp_data.get("total_plays"), 1)
        commentary = pbp_data["plays"][0].get("commentary", "")
        self.assertGreater(len(commentary), 10, "Commentary must be populated via fallback engine")

    def test_15_cli_extreme_max_plays_zero_behavior(self):
        """Verify --max-plays 0 parses cleanly without unhandled exception."""
        # Test CLI argument parsing when max-plays 0 is supplied
        parser = patch("run_nfl_pipeline.NFLPipelineMaster.run")
        with parser as mock_run:
            mock_run.return_value = {
                "deliverables": {},
                "plays_count": 0,
                "drives_count": 0,
            }
            capture = io.StringIO()
            with patch("sys.stdout", capture):
                code = cli_main([
                    "--video", str(self.sample_video),
                    "--max-plays", "0",
                    "--output-dir", str(self.temp_dir / "out_0"),
                ])

            self.assertEqual(code, 0)
            mock_run.assert_called_once()
            # Verify max_plays=0 was forwarded to master.run
            call_kwargs = mock_run.call_args[1]
            self.assertEqual(call_kwargs.get("max_plays"), 0)


if __name__ == "__main__":
    unittest.main()
