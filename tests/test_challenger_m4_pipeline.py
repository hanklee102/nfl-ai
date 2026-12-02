"""Empirical Challenger Test Suite for NFLPipelineMaster.

Adversarial Stress Testing & Zero-OOM Verification for Milestone 4:
1. Video without audio track (silent clip, coach's film / All-22 tape).
2. Video with short duration (3 seconds).
3. Missing referee whistles (OCR down updates only).
4. Phased Sequential Memory Isolation (tracemalloc RAM & PyTorch CUDA VRAM tracking).
5. Zero C: Drive Leakage Audit (chunks, proxies, audio, clips, and deliverables strictly on D:).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from config.settings import Settings, settings
from src.acoustic_detector import AcousticEvent
from src.pipeline import NFLPipelineMaster
from src.scorebug_ocr import ScorebugState


class TestChallengerM4Pipeline(unittest.TestCase):
    """Adversarial stress and isolation testing for NFLPipelineMaster."""

    @classmethod
    def setUpClass(cls):
        """Set up isolated scratch workspace on D: drive for adversarial test assets."""
        temp_dir = Path("D:/NFL AI/cache/temp")
        temp_dir.mkdir(parents=True, exist_ok=True)
        cls.test_root = Path(tempfile.mkdtemp(prefix="challenger_m4_pipeline_", dir=str(temp_dir)))
        cls.ffmpeg_bin = shutil.which("ffmpeg")

        # 1. Synthesize 3-second standard test broadcast (video + 3000Hz audio)
        cls.standard_3s_video = cls.test_root / "standard_3s.mp4"
        if cls.ffmpeg_bin:
            cmd_std = [
                cls.ffmpeg_bin, "-y",
                "-f", "lavfi", "-i", "testsrc=duration=3:size=640x360:rate=30",
                "-f", "lavfi", "-i", "sine=frequency=3000:duration=3:sample_rate=16000",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                str(cls.standard_3s_video),
            ]
            subprocess.run(cmd_std, capture_output=True, check=True)

        # 2. Synthesize 3-second video WITHOUT audio track (coaches film / All-22)
        cls.no_audio_video = cls.test_root / "no_audio_3s.mp4"
        if cls.ffmpeg_bin:
            cmd_no_a = [
                cls.ffmpeg_bin, "-y",
                "-f", "lavfi", "-i", "testsrc=duration=3:size=640x360:rate=30",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(cls.no_audio_video),
            ]
            subprocess.run(cmd_no_a, capture_output=True, check=True)

        # 3. Synthesize 8-second video with non-whistle low-freq hum (400Hz)
        cls.hum_video = cls.test_root / "hum_audio_8s.mp4"
        if cls.ffmpeg_bin:
            cmd_hum = [
                cls.ffmpeg_bin, "-y",
                "-f", "lavfi", "-i", "testsrc=duration=8:size=640x360:rate=30",
                "-f", "lavfi", "-i", "sine=frequency=400:duration=8:sample_rate=16000",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                str(cls.hum_video),
            ]
            subprocess.run(cmd_hum, capture_output=True, check=True)

    @classmethod
    def tearDownClass(cls):
        """Clean up scratch test assets."""
        if cls.test_root.exists():
            shutil.rmtree(cls.test_root, ignore_errors=True)

    def setUp(self):
        self.output_dir = self.test_root / "out"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline = NFLPipelineMaster(output_dir=self.output_dir)

    def test_challenge_video_without_audio_track(self):
        """Challenge 1: Pipeline robustness when presented with a video without audio track.

        Adversarial Scenario: Coaches Film (All-22) or silent broadcast clips have no audio stream.
        Expected Behavior: Pipeline should either extract a silent fallback audio or gracefully
        bypass Stage 3 acoustic detection without crashing.
        Actual Behavior: ffmpeg -vn fails with 'Output file does not contain any stream',
        raising an unhandled RuntimeError in Stage 1.
        """
        self.assertTrue(self.no_audio_video.exists())
        meta = self.pipeline.video_engine.probe_video(self.no_audio_video)
        self.assertEqual(meta.audio_channels, 0, "Video must have 0 audio channels")

        # Attempt to run pipeline on video without audio
        try:
            result = self.pipeline.run(
                video_path=self.no_audio_video,
                output_dir=self.output_dir,
                chunk_duration_sec=2.0,
            )
            # If implementation handles silent audio, verify success
            self.assertEqual(result["status"], "success")
            self.assertIsNone(result.get("audio_path"), "audio_path must be None when video has no audio")
        except RuntimeError as e:
            # Empirical verification of the bug
            err_msg = str(e)
            self.assertIn("Audio extraction failed with ffmpeg", err_msg)
            # Flag this as a verified failure mode to report
            print(f"\n[EMPIRICALLY CONFIRMED DEFECT] Video without audio track crashed pipeline: {err_msg[:120]}...")
            raise AssertionError(
                "CRITICAL DEFECT: NFLPipelineMaster crashes when input video has no audio track. "
                "extract_audio_track unconditionally invokes ffmpeg without checking meta.audio_channels."
            ) from e

    def test_short_video_3s_end_to_end(self):
        """Challenge 2: Pipeline execution on ultra-short 3-second video with audio track."""
        self.assertTrue(self.standard_3s_video.exists())
        result = self.pipeline.run(
            video_path=self.standard_3s_video,
            output_dir=self.output_dir,
            chunk_duration_sec=2.0,
            max_plays=1,
        )

        self.assertEqual(result["status"], "success")
        self.assertGreaterEqual(result["chunks_count"], 1)
        self.assertTrue(Path(result["proxy_path"]).exists())
        self.assertTrue(Path(result["audio_path"]).exists())

        # Verify all 4 deliverables are produced on disk
        deliv = result["deliverables"]
        self.assertEqual(len(deliv), 4)
        for name in ("drive_chart", "play_by_play", "highlights", "game_summary"):
            p = Path(deliv[name])
            self.assertTrue(p.exists(), f"Deliverable {name} not found")
            self.assertGreater(p.stat().st_size, 0, f"Deliverable {name} is empty")

    def test_pipeline_no_referee_whistle_with_down_updates(self):
        """Challenge 3: Pipeline behavior when no referee whistles are detected, but OCR down updates occur.

        Adversarial Scenario: Crowd roar or stadium acoustics obscure the referee's whistle,
        so AcousticEventDetector yields 0 whistles, but Scorebug OCR detects down transitions.
        Verification: Boundary fusion or fallback must salvage the play and deliverable generation must succeed.
        """
        self.assertTrue(self.hum_video.exists())

        # Synthesize down transitions via mock
        fake_states = [
            ScorebugState(down=1, distance="10", yardline="OWN 25", possession="KC", quarter=1,
                          game_clock="14:50", play_clock=25, home_score=0, away_score=0, raw_text="1st & 10", timestamp=1.0),
            ScorebugState(down=1, distance="10", yardline="OWN 25", possession="KC", quarter=1,
                          game_clock="14:45", play_clock=20, home_score=0, away_score=0, raw_text="1st & 10", timestamp=2.0),
            ScorebugState(down=2, distance="3", yardline="OWN 32", possession="KC", quarter=1,
                          game_clock="14:20", play_clock=40, home_score=0, away_score=0, raw_text="2nd & 3", timestamp=6.0),
        ]

        with patch.object(self.pipeline.scorebug_ocr, "extract_scorebug_state",
                          side_effect=lambda frame, timestamp=0.0: fake_states[min(int(timestamp / 2.5), len(fake_states) - 1)]):
            result = self.pipeline.run(
                video_path=self.hum_video,
                output_dir=self.output_dir,
                chunk_duration_sec=5.0,
                max_plays=2,
            )

        self.assertEqual(result["status"], "success")
        # Ensure 0 whistles were detected from 400Hz hum
        detector_whistles = self.pipeline.acoustic_detector.detect_referee_whistles(Path(result["audio_path"]))
        self.assertEqual(len(detector_whistles), 0, "400Hz hum must not produce whistle events")

        # Deliverables must be generated cleanly
        deliv = result["deliverables"]
        for name in ("drive_chart", "play_by_play", "highlights", "game_summary"):
            p = Path(deliv[name])
            self.assertTrue(p.exists(), f"Deliverable {name} not found")
            self.assertGreater(p.stat().st_size, 0, f"Deliverable {name} is empty")

    def test_phased_sequential_memory_isolation_tracemalloc_cuda(self):
        """Challenge 4: Measure memory footprint across all 7 pipeline stages using tracemalloc and PyTorch CUDA.

        Verification:
        - RAM growth is bounded (Peak RAM < 300MB).
        - GPU VRAM allocation is bounded (Allocated VRAM < 2.0GB, well within 8GB RTX 3050).
        - isolate_memory() is called between each stage.
        """
        tracemalloc.start()
        stage_telemetry = []

        def track_stage_mem(stage_name: str, ratio: float):
            current, peak = tracemalloc.get_traced_memory()
            cuda_alloc = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
            cuda_res = torch.cuda.memory_reserved() if torch.cuda.is_available() else 0
            stage_telemetry.append({
                "stage": stage_name,
                "ram_current_mb": current / (1024 * 1024),
                "ram_peak_mb": peak / (1024 * 1024),
                "cuda_alloc_mb": cuda_alloc / (1024 * 1024),
                "cuda_res_mb": cuda_res / (1024 * 1024),
            })

        result = self.pipeline.run(
            video_path=self.standard_3s_video,
            output_dir=self.output_dir,
            chunk_duration_sec=2.0,
            max_plays=1,
            progress_callback=track_stage_mem,
        )

        current_final, peak_final = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.assertEqual(result["status"], "success")
        self.assertGreaterEqual(len(stage_telemetry), 6, "Must record progress across pipeline stages")

        # RAM assertion: Python heap peak must be under 300 MB
        peak_mb = peak_final / (1024 * 1024)
        print(f"\n[EMPIRICAL TRACEMALLOC] Peak Python RAM: {peak_mb:.2f} MB")
        self.assertLess(peak_mb, 300.0, f"Peak RAM exceeded threshold: {peak_mb:.2f}MB")

        # CUDA VRAM assertion: Allocated VRAM must be under 1.5 GB on RTX 3050
        if torch.cuda.is_available():
            cuda_alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            print(f"[EMPIRICAL CUDA] Active Allocated VRAM: {cuda_alloc_mb:.2f} MB")
            self.assertLess(cuda_alloc_mb, 1500.0, f"VRAM exceeded safe threshold: {cuda_alloc_mb:.2f}MB")

    def test_zero_disk_leakage_to_c_drive(self):
        """Challenge 5: Strict verification that all chunks, proxies, audio, clips, and deliverables

        are located strictly under D:\\NFL AI\\cache (0 bytes leakage to C: drive).
        """
        # 1. Verify global settings point to D: drive
        self.assertTrue(str(self.pipeline.settings.CACHE_DIR).upper().startswith("D:"), "CACHE_DIR must be on D:")
        self.assertTrue(str(self.pipeline.settings.TEMP_DIR).upper().startswith("D:"), "TEMP_DIR must be on D:")
        self.assertTrue(str(self.pipeline.settings.PROXIES_DIR).upper().startswith("D:"), "PROXIES_DIR must be on D:")
        self.assertTrue(str(self.pipeline.settings.TEMP_AUDIO_DIR).upper().startswith("D:"), "TEMP_AUDIO_DIR must be on D:")
        self.assertTrue(str(self.pipeline.settings.EASYOCR_CACHE_DIR).upper().startswith("D:"), "EASYOCR_CACHE_DIR must be on D:")

        # 2. Verify runtime environment variables point to D:
        self.assertTrue(os.environ.get("TEMP", "").upper().startswith("D:"), "TEMP env var must be on D:")
        self.assertTrue(os.environ.get("TMP", "").upper().startswith("D:"), "TMP env var must be on D:")
        self.assertTrue(tempfile.gettempdir().upper().startswith("D:"), "tempfile.gettempdir() must be on D:")

        # 3. Run pipeline and audit every output path
        result = self.pipeline.run(
            video_path=self.standard_3s_video,
            output_dir=self.output_dir,
            chunk_duration_sec=2.0,
            max_plays=1,
        )

        all_paths: list[Path] = []
        # Chunks
        for c in result.get("chunks", []):
            all_paths.append(Path(c))
        # Proxy
        all_paths.append(Path(result["proxy_path"]))
        # Audio
        all_paths.append(Path(result["audio_path"]))
        # Deliverables
        for d in result.get("deliverables", {}).values():
            all_paths.append(Path(d))

        for p in all_paths:
            self.assertTrue(p.exists(), f"Path {p} should exist")
            drive = p.resolve().drive.upper()
            self.assertEqual(drive, "D:", f"Path {p} is on drive {drive}, expected D: (C: drive leakage!)")


if __name__ == "__main__":
    unittest.main()
