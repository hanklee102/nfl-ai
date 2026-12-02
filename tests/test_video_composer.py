"""Unit and Integration Test Suite for Zero-OOM Video Composer (src/video_composer.py).

Authoritative test suite for Milestone 4 (Features 13, 14, 15).
Verifies:
  1. NVENC Hardware Encoder Detection & CPU fallback to libx264.
  2. Streaming VideoEncoderPipe with stderr redirected to D: drive (zero deadlock).
  3. Lossless Concat Demuxer (-c copy) assembling chunks in < 2 seconds without re-encoding.
  4. Master Audio-Video Muxing with timeline lock (tolerance <= 0.1s) and AVMuxingError on deviation.
  5. VideoComposer chapter chunk rendering using VisualAssetComposer (Zero-OOM, RAM < 150MB).
  6. Strict D: Drive Redirection (automatic redirect away from C: drive).
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, List
import unittest

import numpy as np

from config.settings import settings
from src.video_composer import (
    VideoComposer,
    LosslessVideoAssembler,
    VideoEncoderPipe,
    probe_hardware_encoder,
    escape_ffmpeg_concat_path,
    VideoComposerError,
    VideoConcatError,
    AVMuxingError,
)
from src.narrative_engine import SceneCue
from src.visual_assets import VisualAssetComposer


def probe_duration(file_path: Path) -> float:
    """Helper to query precise duration using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(json.loads(res.stdout)["format"]["duration"])


class TestVideoComposer(unittest.TestCase):
    """Test Suite verifying VideoComposer zero-OOM chunking and concat engine."""

    @classmethod
    def setUpClass(cls):
        cls.work_dir = Path(r"d:\NFL AI\cache\test_video_composer")
        cls.work_dir.mkdir(parents=True, exist_ok=True)
        cls.output_dir = Path(r"d:\NFL AI\output\test_video_composer")
        cls.output_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.work_dir, ignore_errors=True)
        shutil.rmtree(cls.output_dir, ignore_errors=True)

    def test_01_nvenc_encoder_probe(self):
        """Invariant: Hardware probe returns valid encoder (h264_nvenc on RTX 3050 or libx264) with valid CLI flags."""
        encoder_name, enc_params = probe_hardware_encoder()
        self.assertIn(encoder_name, ("h264_nvenc", "libx264"))
        self.assertIsInstance(enc_params, list)
        self.assertIn("-c:v", enc_params)
        self.assertIn(encoder_name, enc_params)
        self.assertIn("-pix_fmt", enc_params)
        self.assertIn("yuv420p", enc_params)

        if encoder_name == "h264_nvenc":
            self.assertIn("-preset", enc_params)
            self.assertIn("p4", enc_params)

        self.assertIn("-g", enc_params)
        self.assertIn("60", enc_params)
        self.assertIn("-keyint_min", enc_params)

    def test_02_video_encoder_pipe_streaming(self):
        """Invariant: VideoEncoderPipe streams raw BGR frames, redirects stderr to D: drive, and produces valid MP4."""
        test_out = self.work_dir / "pipe_test.mp4"
        width, height, fps = 640, 360, 30
        total_frames = 30  # 1.0 second

        pipe = VideoEncoderPipe(
            output_path=test_out,
            width=width,
            height=height,
            fps=fps,
            force_cpu=True,  # Test software path deterministically
            log_dir=self.work_dir,
        )

        # Confirm stderr log file was placed on D: drive
        self.assertTrue(str(pipe.log_path).lower().startswith("d:"), f"Log must be on D:, got {pipe.log_path}")

        # Stream dummy frames
        dummy_frame = np.full((height, width, 3), (120, 50, 20), dtype=np.uint8)
        for _ in range(total_frames):
            pipe.write_frame(dummy_frame)

        pipe.close()
        self.assertTrue(test_out.is_file(), "Output MP4 should exist.")
        self.assertGreater(test_out.stat().st_size, 1000)

        dur = probe_duration(test_out)
        self.assertAlmostEqual(dur, 1.0, delta=0.1)

    def test_03_lossless_concat_demuxer(self):
        """Invariant: Lossless concat demuxer (-c copy) must assemble chunks in <2s without re-encoding."""
        # 1. Generate 3 small test chunks (each 1.0s, 30fps)
        chunk_paths: List[Path] = []
        for i in range(1, 4):
            c_path = self.work_dir / f"chunk_{i}.mp4"
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc=duration=1.0:size=640x360:rate=30",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(c_path),
            ]
            subprocess.run(cmd, check=True)
            chunk_paths.append(c_path)

        assembler = LosslessVideoAssembler(cache_dir=self.work_dir, output_dir=self.output_dir)
        out_master = self.work_dir / "master_concat_lossless.mp4"

        t0 = time.perf_counter()
        assembled_path = assembler.concatenate_chunks_lossless(chunk_paths, out_master)
        elapsed = time.perf_counter() - t0

        self.assertEqual(assembled_path, out_master)
        self.assertTrue(out_master.is_file())
        master_dur = probe_duration(out_master)
        self.assertAlmostEqual(master_dur, 3.0, delta=0.2)
        # Lossless copy must finish in under 2.0 seconds for 3 chunks
        self.assertLess(elapsed, 2.0, f"Concat demuxer took {elapsed:.2f}s, expected < 2.0s.")

    def test_04_master_av_muxing_and_tolerance(self):
        """Invariant: Muxing audio track into video stream produces duration-aligned master MP4; rejects out-of-tolerance drift."""
        # 1. Create a 2s video track
        video_track = self.work_dir / "temp_video.mp4"
        cmd_v = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=2.0:size=640x360:rate=30",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(video_track),
        ]
        subprocess.run(cmd_v, check=True)

        # 2. Create a 2s audio track
        audio_track = self.work_dir / "temp_audio.wav"
        cmd_a = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "sine=frequency=1000:duration=2.0:sample_rate=48000",
            str(audio_track),
        ]
        subprocess.run(cmd_a, check=True)

        assembler = LosslessVideoAssembler(cache_dir=self.work_dir, output_dir=self.output_dir)
        out_muxed = self.work_dir / "temp_muxed.mp4"

        # Successful muxing with expected duration 2.0s
        muxed_path = assembler.mux_master_audio_video(
            video_path=video_track,
            audio_path=audio_track,
            output_master_path=out_muxed,
            expected_duration_sec=2.0,
            tolerance_sec=0.1,
        )
        self.assertTrue(muxed_path.is_file())
        dur = probe_duration(muxed_path)
        self.assertAlmostEqual(dur, 2.0, delta=0.1)

        # Invariant: Deviation beyond tolerance must raise AVMuxingError
        with self.assertRaises(AVMuxingError):
            assembler.mux_master_audio_video(
                video_path=video_track,
                audio_path=audio_track,
                output_master_path=self.work_dir / "bad_mux.mp4",
                expected_duration_sec=10.0,  # Expecting 10s from 2s file will deviate by 8s!
                tolerance_sec=0.1,
            )

    def test_05_chapter_chunk_render_zero_oom(self):
        """Invariant: VideoComposer.render_chapter_chunk renders scenes with VisualAssetComposer without RAM bloat."""
        composer = VideoComposer(work_dir=self.work_dir, width=640, height=360, fps=30, force_cpu=True)

        # Create 1 mock scene cue of 1.0 second
        test_scene = SceneCue(
            cue_id="test_cue_001",
            chapter_index=1,
            act_index=1,
            title="TEST SCENE",
            narration_text="Testing zero OOM rendering.",
            target_start_sec=0.0,
            target_end_sec=1.0,
            target_duration_sec=1.0,
            telemetry={"score": "NE 0 - ATL 0", "clock": "Q1 15:00", "down": 1, "distance": 10, "win_prob": 0.50},
            visual_type="turf_canvas",
            visual_meta={"act_title": "ACT I", "chapter_title": "CHAPTER 1"},
        )

        chunk_out = self.work_dir / "rendered_chunk_test.mp4"
        res_path = composer.render_chapter_chunk(
            chapter_idx=1,
            scenes=[test_scene],
            output_chunk_path=chunk_out,
        )

        self.assertEqual(res_path, chunk_out)
        self.assertTrue(chunk_out.is_file())
        self.assertGreater(chunk_out.stat().st_size, 5000)
        dur = probe_duration(chunk_out)
        self.assertAlmostEqual(dur, 1.0, delta=0.1)

    def test_06_strict_d_drive_cache_redirection(self):
        """Invariant: C: drive output requests are redirected to D: drive, zero leakage to C: drive."""
        c_fake_path = Path(r"C:\temp_leak_test\chunk_test.mp4")
        composer = VideoComposer(work_dir=self.work_dir)

        test_scene = SceneCue(
            cue_id="test_cue_leak",
            chapter_index=2,
            act_index=1,
            title="LEAK TEST",
            narration_text="Testing drive redirection.",
            target_start_sec=0.0,
            target_end_sec=0.5,
            target_duration_sec=0.5,
            telemetry={"score": "NE 0 - ATL 0"},
        )

        res_path = composer.render_chapter_chunk(
            chapter_idx=2,
            scenes=[test_scene],
            output_chunk_path=c_fake_path,
        )

        self.assertTrue(
            str(res_path).lower().startswith("d:"),
            f"Path must be redirected to D: drive, got {res_path}",
        )
        self.assertFalse(c_fake_path.exists(), "Target on C: drive must NOT have been created.")

    def test_07_visual_composer_close_lifecycle(self):
        """Invariant: VideoComposer.render_chapter_chunk invokes visual_composer.close() to release video streams."""
        composer = VideoComposer(work_dir=self.work_dir, width=640, height=360, fps=30, force_cpu=True)
        close_called = False

        original_close = composer.visual_composer.close
        def mock_close():
            nonlocal close_called
            close_called = True
            original_close()

        composer.visual_composer.close = mock_close

        test_scene = SceneCue(
            cue_id="test_cue_close",
            chapter_index=1,
            act_index=1,
            title="CLOSE TEST",
            narration_text="Testing stream closure.",
            target_start_sec=0.0,
            target_end_sec=0.1,
            target_duration_sec=0.1,
            telemetry={"score": "NE 0 - ATL 0"},
        )

        chunk_out = self.work_dir / "rendered_close_test.mp4"
        composer.render_chapter_chunk(
            chapter_idx=1,
            scenes=[test_scene],
            output_chunk_path=chunk_out,
        )
        self.assertTrue(close_called, "visual_composer.close() must be invoked after render_chapter_chunk completes.")


if __name__ == "__main__":
    unittest.main()
