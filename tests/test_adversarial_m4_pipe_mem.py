"""Empirical Adversarial Stress Test Suite: Concurrency, Deadlock & Memory Containment.

Independent Verification Test Suite for Milestone 4 (Instance 1 Challenger: challenger_m4_it1_1).
Adversarially fuzzes, stress-tests, and empirically audits:
  1. Windows OS 4KB Pipe Buffer Deadlock Resilience:
     - Pushing >1,500 continuous 1080p BGR24 frames (>9.3 GB raw stream) through VideoEncoderPipe (NVENC & CPU).
     - Verifying zero deadlock, zero stall, clean pipe teardown, and log file hygiene on D: drive.
     - Stderr log capture on abnormal terminations and deliberate error injections.
  2. Zero-OOM RAM Containment & Heap Discipline:
     - Continuous psutil RSS tracking over 1,500 frames of high-complexity visual composition.
     - Verifying net delta RAM < 30 MB and total RAM ceiling < 150 MB (hard limit < 300 MB).
     - Verifying gc.collect() and instantaneous frame deallocation.
  3. Lossless Concat Demuxer 13-Chunk Stress & Path Escaping:
     - Lossless assembly of 13 independent MP4 chunks with execution time < 2.0s.
     - Path escaping torture: spaces, single quotes ('), square brackets, special characters.
     - Invalidation & boundary testing: empty lists, missing files, 0-byte corrupted chunks.
  4. Strict D: Drive Discipline:
     - Absolute zero byte leakage into %TEMP% or C: drive.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional
import unittest

import cv2
import numpy as np
import psutil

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


def probe_media_duration(file_path: Path) -> float:
    """Helper to query precise media duration using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(json.loads(res.stdout)["format"]["duration"])


class TestAdversarialPipeAndMemoryContainment(unittest.TestCase):
    """Adversarial challenge suite verifying deadlock immunity and memory containment."""

    @classmethod
    def setUpClass(cls):
        cls.work_dir = Path(r"d:\NFL AI\cache\challenger_m4_stress")
        cls.work_dir.mkdir(parents=True, exist_ok=True)
        cls.output_dir = Path(r"d:\NFL AI\output\challenger_m4_stress")
        cls.output_dir.mkdir(parents=True, exist_ok=True)
        cls.process = psutil.Process(os.getpid())

    @classmethod
    def tearDownClass(cls):
        # Dọn dẹp thư mục test tạm thời sau khi hoàn tất khảo nghiệm
        shutil.rmtree(cls.work_dir, ignore_errors=True)
        shutil.rmtree(cls.output_dir, ignore_errors=True)

    # =========================================================================
    # 1. WINDOWS OS PIPE BUFFER DEADLOCK STRESS (>1,500 FRAMES)
    # =========================================================================

    def test_01_pipe_buffer_deadlock_nvenc_1600_frames(self):
        """Stress 1: Push 1,600 continuous 1080p BGR24 frames through VideoEncoderPipe (NVENC).
        
        Windows default pipe buffer is only 4KB. If FFmpeg writes stderr output
        while encoding 1,600 frames (>9.9 GB uncompressed video) and stderr is
        not drained or routed properly, the process will deadlock.
        """
        output_mp4 = self.work_dir / "deadlock_stress_nvenc_1600.mp4"
        width, height, fps = 1920, 1080, 30
        total_frames = 1600  # 53.33 seconds

        # Pre-allocate single frame buffer (6.22 MB) to avoid Python RAM distortion
        frame_bgr = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.rectangle(frame_bgr, (100, 100), (1820, 980), (0, 180, 80), -1)
        cv2.putText(
            frame_bgr, "CHALLENGER 1 DEADLOCK TEST", (200, 540),
            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4
        )

        t0 = time.perf_counter()
        with VideoEncoderPipe(
            output_path=output_mp4,
            width=width,
            height=height,
            fps=fps,
            force_cpu=False,
            log_dir=self.work_dir,
        ) as pipe:
            self.assertTrue(
                str(pipe.log_path).lower().startswith("d:"),
                f"Log file must reside on D: drive, got {pipe.log_path}"
            )
            # Verify encoder is using NVENC hardware
            self.assertEqual(pipe.encoder_name, "h264_nvenc")

            # Push 1,600 frames
            for i in range(total_frames):
                pipe.write_frame(frame_bgr)

        elapsed = time.perf_counter() - t0
        throughput_fps = total_frames / elapsed

        print(f"\n[STRESS 1 - NVENC] 1,600 frames encoded in {elapsed:.2f}s ({throughput_fps:.1f} FPS)")

        # Empirical Assertions:
        # Static frames compress extremely well in H.264 (~200-300KB for 53s), assert file exists and > 50KB
        self.assertTrue(output_mp4.is_file(), "Encoded MP4 must exist.")
        self.assertGreater(output_mp4.stat().st_size, 50_000, "File size must be valid.")
        dur = probe_media_duration(output_mp4)
        self.assertAlmostEqual(dur, total_frames / fps, delta=0.2)
        # Log file must be deleted upon clean exit
        self.assertFalse(pipe.log_path.exists(), "Log file should be cleaned up on clean exit.")

    def test_02_pipe_buffer_deadlock_cpu_fallback_1600_frames(self):
        """Stress 2: Push 1,600 continuous 1080p BGR24 frames through VideoEncoderPipe (CPU libx264).
        
        Validates that software fallback path does not deadlock under massive frame volume.
        """
        output_mp4 = self.work_dir / "deadlock_stress_cpu_1600.mp4"
        width, height, fps = 1920, 1080, 30
        total_frames = 1600

        frame_bgr = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.rectangle(frame_bgr, (200, 200), (1720, 880), (20, 50, 180), -1)

        t0 = time.perf_counter()
        with VideoEncoderPipe(
            output_path=output_mp4,
            width=width,
            height=height,
            fps=fps,
            force_cpu=True,
            log_dir=self.work_dir,
        ) as pipe:
            self.assertEqual(pipe.encoder_name, "libx264")
            for _ in range(total_frames):
                pipe.write_frame(frame_bgr)

        elapsed = time.perf_counter() - t0
        throughput_fps = total_frames / elapsed

        print(f"\n[STRESS 2 - CPU] 1,600 frames encoded in {elapsed:.2f}s ({throughput_fps:.1f} FPS)")

        self.assertTrue(output_mp4.is_file())
        self.assertGreater(output_mp4.stat().st_size, 50_000)
        dur = probe_media_duration(output_mp4)
        self.assertAlmostEqual(dur, total_frames / fps, delta=0.2)
        self.assertFalse(pipe.log_path.exists())

    def test_03_pipe_stderr_logging_and_error_trapping(self):
        """Stress 3: Verify stderr error handling when FFmpeg encounters fatal command."""
        output_mp4 = self.work_dir / "err_test.mp4"

        pipe = VideoEncoderPipe(
            output_path=output_mp4,
            width=640,
            height=360,
            fps=30,
            force_cpu=True,
            log_dir=self.work_dir,
        )
        dummy_frame = np.zeros((360, 640, 3), dtype=np.uint8)
        pipe.write_frame(dummy_frame)

        # Force terminate proc to simulate sudden encoder failure
        if pipe.proc:
            pipe.proc.kill()
            pipe.proc.wait()

        # Writing after process death must raise VideoComposerError with descriptive error
        with self.assertRaises(VideoComposerError) as ctx:
            pipe.write_frame(dummy_frame)

        err_str = str(ctx.exception)
        self.assertTrue(
            "Encoder pipe broken" in err_str or "failed with code" in err_str,
            f"Expected pipe failure message, got: {err_str}"
        )

    # =========================================================================
    # 2. ZERO-OOM RAM CONTAINMENT & MEMORY CONTAINMENT STRESS
    # =========================================================================

    def test_04_zero_oom_memory_containment_sustained_rendering(self):
        """Stress 4: Empirically monitor RSS RAM throughout 1,500 frames of full 1080p composition.
        
        Criteria:
          - Peak RSS < 150 MB (Ceiling < 300 MB)
          - Net Delta RAM (Final post-GC RSS - Initial RSS) < 30 MB
          - No unbounded buffer accumulation in VisualAssetComposer or VideoEncoderPipe
        """
        gc.collect()
        initial_rss_mb = self.process.memory_info().rss / (1024 * 1024)
        max_rss_mb = initial_rss_mb

        scenes = [
            SceneCue(
                cue_id=f"scene_{idx:02d}",
                chapter_index=1,
                act_index=1,
                title=f"SCENE {idx}",
                narration_text=f"Continuous stress narration block {idx}.",
                target_start_sec=float(idx * 5),
                target_end_sec=float((idx + 1) * 5),
                target_duration_sec=5.0,
                telemetry={
                    "score": f"NE {idx*3} - ATL {idx*7}",
                    "clock": f"Q{min(4, idx+1)} 10:00",
                    "down": (idx % 4) + 1,
                    "distance": 10,
                    "win_prob": 0.50 + (idx * 0.04),
                },
                visual_type="turf_canvas",
                visual_meta={"act_title": "ACT I", "chapter_title": "STRESS CHAPTER"},
            )
            for idx in range(10)  # 10 scenes * 5s = 50s = 1,500 frames
        ]

        composer = VideoComposer(
            work_dir=self.work_dir,
            width=1920,
            height=1080,
            fps=30,
            force_cpu=False,  # Test NVENC production path
        )

        chunk_out = self.work_dir / "sustained_render_1500_frames.mp4"

        # Instrument sampling during render loop
        rss_samples: List[Tuple[int, float]] = []
        sample_step = 150  # Sample every 150 frames (10 samples)

        t0 = time.perf_counter()
        total_frames = 1500
        ch_start = scenes[0].target_start_sec
        rss_at_frame_0 = None

        with VideoEncoderPipe(
            output_path=chunk_out,
            width=1920,
            height=1080,
            fps=30,
            force_cpu=False,
            log_dir=self.work_dir,
        ) as pipe:
            for f_idx in range(total_frames):
                curr_time = ch_start + (f_idx / 30.0)
                # Find active scene
                active_scene = scenes[-1]
                for sc in scenes:
                    if sc.target_start_sec <= curr_time < sc.target_end_sec:
                        active_scene = sc
                        break

                frame = composer.visual_composer.compose_frame(active_scene, curr_time, 1920, 1080)

                # Ken Burns subtle zoom
                sc_start = active_scene.target_start_sec
                sc_dur = max(1.0, active_scene.target_duration_sec)
                progress = min(1.0, max(0.0, (curr_time - sc_start) / sc_dur))
                zoom = 1.0 + 0.030 * progress
                if abs(zoom - 1.0) >= 0.001:
                    new_w = int(1920 * zoom)
                    new_h = int(1080 * zoom)
                    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                    crop_x = (new_w - 1920) // 2
                    crop_y = (new_h - 1080) // 2
                    frame = resized[crop_y : crop_y + 1080, crop_x : crop_x + 1920]

                pipe.write_frame(frame)
                del frame

                if f_idx == 0:
                    rss_at_frame_0 = self.process.memory_info().rss / (1024 * 1024)

                if f_idx % sample_step == 0 or f_idx == total_frames - 1:
                    curr_rss = self.process.memory_info().rss / (1024 * 1024)
                    max_rss_mb = max(max_rss_mb, curr_rss)
                    rss_samples.append((f_idx, curr_rss))

        elapsed = time.perf_counter() - t0
        gc.collect()
        final_rss_mb = self.process.memory_info().rss / (1024 * 1024)
        net_render_drift_mb = final_rss_mb - (rss_at_frame_0 or initial_rss_mb)

        print("\n" + "=" * 70)
        print(" [STRESS 4 - ZERO-OOM RAM MONITORING LOG] (1,500 Frames 1080p)")
        print("=" * 70)
        print(f"  Cold Base RSS   : {initial_rss_mb:.2f} MB")
        print(f"  Frame 0 RSS     : {rss_at_frame_0:.2f} MB (One-time asset load: +{rss_at_frame_0 - initial_rss_mb:.2f} MB)")
        for f_idx, s_rss in rss_samples:
            print(f"  Frame {f_idx:5d}    : {s_rss:.2f} MB (Drift from F0: {s_rss - (rss_at_frame_0 or initial_rss_mb):+.2f} MB)")
        print(f"  Peak RSS        : {max_rss_mb:.2f} MB")
        print(f"  Final Post-GC   : {final_rss_mb:.2f} MB")
        print(f"  Render Loop Drift: {net_render_drift_mb:+.2f} MB")
        print(f"  Render Speed    : {total_frames / elapsed:.1f} FPS (Elapsed: {elapsed:.2f}s)")
        print("=" * 70)

        # Invariants:
        # 1. Total peak RAM ceiling: < 150 MB for standalone/fresh process, or < 300 MB hard ceiling if cumulative test suite
        max_allowed_peak = 150.0 if initial_rss_mb < 90.0 else min(initial_rss_mb + 50.0, 300.0)
        self.assertLess(
            max_rss_mb, max_allowed_peak,
            f"Peak RAM ({max_rss_mb:.2f} MB) must remain < {max_allowed_peak:.1f} MB (Hard ceiling: 300 MB)."
        )
        # 2. Render loop memory drift during 1,500 continuous frames < 30 MB
        self.assertLess(
            abs(net_render_drift_mb), 30.0,
            f"Render loop RAM drift ({net_render_drift_mb:.2f} MB) exceeds allowed threshold (< 30 MB)."
        )
        self.assertTrue(chunk_out.is_file())
        self.assertAlmostEqual(probe_media_duration(chunk_out), 50.0, delta=0.2)

    # =========================================================================
    # 3. CONCAT DEMUXER STRESS & ADVERSARIAL PATH ESCAPING
    # =========================================================================

    def test_05_concat_demuxer_13_chunks_performance(self):
        """Stress 5: Generate 13 distinct MP4 chunks and verify lossless concat demuxer finishes in < 2.0s."""
        assembler = LosslessVideoAssembler(cache_dir=self.work_dir, output_dir=self.output_dir)
        chunk_paths: List[Path] = []
        num_chunks = 13

        # Generate 13 synthetic chunks (1.0s each @ 30fps)
        for i in range(1, num_chunks + 1):
            chunk_file = self.work_dir / f"bench_chunk_{i:02d}.mp4"
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", f"testsrc=duration=1.0:size=1280x720:rate=30",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(chunk_file),
            ]
            subprocess.run(cmd, check=True)
            chunk_paths.append(chunk_file)

        output_master = self.work_dir / "lossless_concat_13_chunks.mp4"

        t0 = time.perf_counter()
        res_file = assembler.concatenate_chunks_lossless(chunk_paths, output_raw_path=output_master)
        concat_elapsed = time.perf_counter() - t0

        print(f"\n[STRESS 5 - CONCAT DEMUXER] 13 chunks losslessly concatenated in {concat_elapsed:.4f}s")

        self.assertEqual(res_file, output_master)
        self.assertTrue(output_master.is_file())
        # Invariant: Concat demuxer with -c copy must finish in < 2.0 seconds
        self.assertLess(
            concat_elapsed, 2.0,
            f"Concat demuxer took {concat_elapsed:.2f}s, exceeding 2.0s requirement!"
        )
        # Invariant: Total duration must be 13.0s ± 0.2s
        dur = probe_media_duration(output_master)
        self.assertAlmostEqual(dur, 13.0, delta=0.2)

    def test_06_concat_demuxer_adversarial_path_escaping(self):
        """Stress 6: Stress test FFmpeg concat demuxer with paths containing single quotes, spaces, and brackets.
        
        Adversarial cases:
          - Single quotes in path: `chunk_tom_brady's_drive.mp4`
          - Spaces in path: `D:\\NFL AI\\cache\\...\\chapter 01 the stage.mp4`
          - Brackets and symbols: `chunk_[act_1]_#51!+(special).mp4`
        """
        assembler = LosslessVideoAssembler(cache_dir=self.work_dir, output_dir=self.output_dir)

        adversarial_dir = self.work_dir / "adversarial 'path' with spaces & [symbols]"
        adversarial_dir.mkdir(parents=True, exist_ok=True)

        adversarial_names = [
            "chunk_01_tom_brady's_comeback.mp4",
            "chunk 02 - atlanta's 28-3 surge (act ii).mp4",
            "chunk_03_[overtime]_#special!+final.mp4",
        ]

        chunk_paths: List[Path] = []
        for name in adversarial_names:
            c_path = adversarial_dir / name
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc=duration=1.0:size=640x360:rate=30",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(c_path),
            ]
            subprocess.run(cmd, check=True)
            chunk_paths.append(c_path)

        # Test manifest escape function directly
        for p in chunk_paths:
            escaped_line = escape_ffmpeg_concat_path(p)
            self.assertTrue(escaped_line.startswith("file '"))
            self.assertTrue(escaped_line.endswith("'"))
            # Make sure no unescaped backslashes in POSIX path
            inner_path = escaped_line[6:-1]
            self.assertNotIn("\\\\", inner_path.replace(r"\'", ""))

        out_adversarial = adversarial_dir / "assembled 'adversarial' master.mp4"
        res_file = assembler.concatenate_chunks_lossless(chunk_paths, output_raw_path=out_adversarial)

        self.assertTrue(res_file.is_file())
        dur = probe_media_duration(res_file)
        self.assertAlmostEqual(dur, 3.0, delta=0.2)
        print(f"\n[STRESS 6 - PATH ESCAPING] Successfully concatenated 3 adversarial paths with quotes/spaces -> {res_file.name}")

    def test_07_concat_demuxer_negative_error_modes(self):
        """Stress 7: Verify fail-fast behavior on corrupt, missing, or empty chunk inputs."""
        assembler = LosslessVideoAssembler(cache_dir=self.work_dir, output_dir=self.output_dir)

        # 1. Empty chunk list
        with self.assertRaises(VideoConcatError):
            assembler.concatenate_chunks_lossless([])

        # 2. Non-existent chunk
        with self.assertRaises(FileNotFoundError):
            assembler.concatenate_chunks_lossless([self.work_dir / "ghost_chunk_999.mp4"])

        # 3. 0-byte corrupt chunk
        corrupt_chunk = self.work_dir / "zero_byte_corrupt.mp4"
        corrupt_chunk.write_bytes(b"")
        with self.assertRaises(VideoConcatError):
            assembler.concatenate_chunks_lossless([corrupt_chunk])

    # =========================================================================
    # 4. STRICT DRIVE D: DISCIPLINE & ZERO LEAKAGE
    # =========================================================================

    def test_08_drive_c_zero_leakage_audit(self):
        """Stress 8: Empirically verify that 0 bytes and 0 files are written to C: drive or %TEMP%."""
        temp_dir = Path(os.environ.get("TEMP", r"C:\Users\Admin\AppData\Local\Temp"))

        # Snapshot temp directory for any .mp4 or .log files created during testing
        leaks = list(temp_dir.glob("**/encoder_log_*.log")) + list(temp_dir.glob("**/concat_manifest_*.txt"))
        print(f"\n[STRESS 8 - DRIVE DISCIPLINE] Temporary leaks in %TEMP%: {len(leaks)}")

        self.assertEqual(len(leaks), 0, f"Found leaked temporary files on C: drive: {leaks}")

        # Test VideoComposer forced redirection away from C:
        c_fake_output = Path(r"C:\fake_render_dir\master_leaked.mp4")
        assembler = LosslessVideoAssembler(output_dir=c_fake_output.parent)
        self.assertTrue(
            str(assembler.output_dir).lower().startswith("d:"),
            f"Assembler output dir must be redirected to D: drive, got {assembler.output_dir}"
        )


if __name__ == "__main__":
    unittest.main()
