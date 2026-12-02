"""Adversarial & Empirical Stress Harness for M2 Iteration 2 (Audio & TTS Pipeline).

Author: challenger_m2_it2_2 (Empirical Challenger)
Target: src.audio_stitching (AudioStitcher, escape_ffmpeg_concat_path)
        src.tts_generator (GeminiTTSGenerator, format_ffmpeg_concat_line)

Focus:
1. Single quote escaping in FFmpeg Concat Demuxer with adversarial filenames/paths
   (e.g., Tom_Brady's_greatest_drive.mp3, Patriots'_legendary_comeback.mp3, directories with spaces & quotes).
2. High-concurrency multi-threading (8 to 16 threads) stress tests on _fallback_gtts,
   align_and_pad_cue, align_and_stitch_cues, mix_with_bgm_ducking, and synthesize_script.
3. Resource leakage audit: complete cleanup of temp_concat_*, temp_gtts_*,
   auto_synth_bgm_*, manifest_*, and .tmp_* files during normal and exception paths.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Dict, List
import unittest
from unittest.mock import MagicMock, patch

from config.settings import settings
from src.audio_stitching import AudioStitcher, AudioProcessingError, escape_ffmpeg_concat_path
from src.tts_generator import GeminiTTSGenerator, format_ffmpeg_concat_line
from src.narrative_engine import NFLDocumentaryScript, SceneCue, ActMetadata


def create_sine_mp3(file_path: Path, duration_sec: float = 1.0, freq: int = 440) -> Path:
    """Helper to generate a lightweight valid MP3 file using FFmpeg."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", f"sine=frequency={freq}:duration={duration_sec}",
        "-ar", "48000", "-ac", "1", "-b:a", "128k",
        str(file_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return file_path


def probe_duration(file_path: Path) -> float:
    """Helper to query duration via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


class TestAdversarialQuoteEscaping(unittest.TestCase):
    """Khảo nghiệm 1: Quote Escaping in FFmpeg Concat Demuxer."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_adv_quote_")
        self.work_dir = Path(self.temp_dir)
        # Create a directory path that itself contains single quotes and spaces
        self.quote_dir = self.work_dir / "Super_Bowl_'LI'_Special_Edition"
        self.quote_dir.mkdir(parents=True, exist_ok=True)
        self.stitcher = AudioStitcher(work_dir=self.quote_dir)
        self.tts = GeminiTTSGenerator(cache_dir=self.quote_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_quote_escaping_helper_functions_equivalence(self):
        """Verify escape_ffmpeg_concat_path and format_ffmpeg_concat_line produce conforming syntax."""
        test_path = Path("D:/NFL AI/Tom_Brady's_greatest_drive.mp3")
        line1 = escape_ffmpeg_concat_path(test_path)
        line2 = format_ffmpeg_concat_line(test_path)

        self.assertEqual(line1, line2)
        self.assertTrue(line1.startswith("file '"))
        self.assertTrue(line1.endswith("'"))
        # In FFmpeg concat demuxer, single quote inside single-quoted string must be escaped as '\''
        self.assertIn(r"Tom_Brady'\''s_greatest_drive.mp3", line1)

    def test_audio_stitcher_with_adversarial_single_quote_filenames(self):
        """Khảo nghiệm 1.1: AudioStitcher handles single quotes, spaces, and brackets without FFmpeg error."""
        p1 = self.quote_dir / "Tom_Brady's_greatest_drive.mp3"
        p2 = self.quote_dir / "Patriots'_legendary_comeback.mp3"
        p3 = self.quote_dir / "Atlanta's_coach_'Dan_Quinn'_timeout.mp3"
        p4 = self.quote_dir / "What's_at_stake_in_OT's_first_play.mp3"

        create_sine_mp3(p1, duration_sec=1.5, freq=300)
        create_sine_mp3(p2, duration_sec=2.0, freq=400)
        create_sine_mp3(p3, duration_sec=1.2, freq=500)
        create_sine_mp3(p4, duration_sec=1.8, freq=600)

        # 1. Test align_and_pad_cue on single file with single quotes
        aligned_out = self.quote_dir / "Tom_Brady's_padded_aligned.mp3"
        res_pad = self.stitcher.align_and_pad_cue(
            audio_path=p1,
            target_duration_sec=3.0,
            output_path=aligned_out,
            cue_id="brady's_cue",
            lead_in_sec=0.5,
        )
        self.assertTrue(res_pad.is_file(), f"Aligned file not created: {res_pad}")
        dur_pad = probe_duration(res_pad)
        self.assertAlmostEqual(dur_pad, 3.0, delta=0.2)

        # 2. Test align_and_stitch_cues on list of files with single quotes
        cues_spec = [
            {"cue_id": "c1's", "audio_path": p1, "target_duration": 2.0},
            {"cue_id": "c2's", "audio_path": p2, "target_duration": 2.5},
            {"cue_id": "c3's", "audio_path": p3, "target_duration": 1.5},
            {"cue_id": "c4's", "audio_path": p4, "target_duration": 2.0},
        ]
        stitched_cues = self.quote_dir / "all_cues_stitched'output.mp3"
        res_cues = self.stitcher.align_and_stitch_cues(
            cues_metadata=cues_spec,
            output_voice_track=stitched_cues,
            normalize_ebu_r128=False,
        )
        self.assertTrue(res_cues.is_file())
        dur_cues = probe_duration(res_cues)
        self.assertAlmostEqual(dur_cues, 8.0, delta=0.3)

        # 3. Test stitch_master_track with quotes in chapter filenames
        master_out = self.quote_dir / "master_track_'final'_mix.mp3"
        res_master = self.stitcher.stitch_master_track(
            chapter_audio_files=[p1, p2, p3, p4],
            output_master_audio=master_out,
            expected_total_seconds=6.5,
            normalize_ebu_r128=False,
        )
        self.assertTrue(res_master.is_file())
        dur_master = probe_duration(res_master)
        self.assertAlmostEqual(dur_master, 6.5, delta=0.25)

    def test_fallback_gtts_with_adversarial_single_quote_path_and_multi_chunks(self):
        """Khảo nghiệm 1.2: GeminiTTSGenerator._fallback_gtts handles single quotes in destination & chunks."""
        # Long text that splits into 3+ chunks, requiring temp_concat manifest
        long_narration = (
            "Tom Brady's pass is caught by Julian Edelman off Atlanta's defender's foot! "
            "It is an impossible catch that defies football's conventional laws of physics. "
            "The Patriots' sideline erupts into absolute pandemonium as Bill Belichick's headset nearly falls off. "
            "Meanwhile, Dan Quinn's defense looks completely exhausted, unable to stop New England's ferocious tempo."
        )
        self.assertGreater(len(long_narration), 250)

        target_file = self.quote_dir / "Tom_Brady's_greatest_drive.mp3"

        # Mock _fetch_gtts_stream to return valid MP3 sine audio bytes quickly without external network dependency
        dummy_chunk_source = self.work_dir / "source_chunk.mp3"
        create_sine_mp3(dummy_chunk_source, duration_sec=1.5, freq=440)
        chunk_mp3_bytes = dummy_chunk_source.read_bytes()

        with patch.object(self.tts, "_fetch_gtts_stream", return_value=chunk_mp3_bytes) as mock_fetch:
            res_path = self.tts._fallback_gtts(
                text=long_narration,
                output_path=target_file,
                cue_id="brady's_drive",
            )
            self.assertEqual(res_path, target_file)
            self.assertTrue(target_file.is_file())
            dur = probe_duration(target_file)
            self.assertGreater(dur, 0.5)
            # Verify multiple chunks were processed via Concat Demuxer
            self.assertGreater(mock_fetch.call_count, 1)


class TestAdversarialMultiThreadingConcurrency(unittest.TestCase):
    """Khảo nghiệm 2: Multi-threading Concurrency Stress Test (8-16 threads)."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_adv_concurrency_")
        self.work_dir = Path(self.temp_dir)
        self.stitcher = AudioStitcher(work_dir=self.work_dir)
        self.tts = GeminiTTSGenerator(cache_dir=self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_concurrent_fallback_gtts_16_threads(self):
        """Khảo nghiệm 2.1: 16 concurrent threads calling _fallback_gtts with multi-chunk texts."""
        num_threads = 16
        # Multi-chunk text (> 200 chars) ensuring Concat Demuxer is triggered in every thread
        narration_template = (
            "Thread {idx}: In Super Bowl LI, Brady's relentless passing attack drove 91 yards. "
            "James White's dive into the end zone sealed the greatest comeback in NFL history, "
            "overcoming Atlanta's 28-3 lead with zero seconds remaining on the clock."
        )

        dummy_chunk = self.work_dir / "dummy_chunk.mp3"
        create_sine_mp3(dummy_chunk, duration_sec=1.0, freq=440)
        chunk_bytes = dummy_chunk.read_bytes()

        output_paths: List[Path] = []
        errors: List[Exception] = []

        def worker(thread_idx: int) -> Path:
            text = narration_template.format(idx=thread_idx)
            out_file = self.work_dir / f"thread_{thread_idx:02d}_voice's_result.mp3"
            # Each thread uses patched fetcher returning real MP3 bytes
            return self.tts._fallback_gtts(
                text=text,
                output_path=out_file,
                cue_id=f"cue_th_{thread_idx}",
            )

        with patch.object(self.tts, "_fetch_gtts_stream", return_value=chunk_bytes):
            with ThreadPoolExecutor(max_workers=num_threads) as pool:
                futures = {pool.submit(worker, i): i for i in range(num_threads)}
                for fut in as_completed(futures):
                    idx = futures[fut]
                    try:
                        p = fut.result()
                        output_paths.append(p)
                    except Exception as exc:
                        errors.append(exc)

        self.assertEqual(len(errors), 0, f"Errors occurred during 16-thread _fallback_gtts: {errors}")
        self.assertEqual(len(output_paths), num_threads)

        # Verify all output files exist, have non-zero size, and probe valid duration
        for p in output_paths:
            self.assertTrue(p.is_file(), f"Output file missing: {p}")
            self.assertGreater(p.stat().st_size, 1000)
            self.assertGreater(probe_duration(p), 0.5)

    def test_concurrent_audio_stitcher_align_pad_and_stitch_16_threads(self):
        """Khảo nghiệm 2.2: 16 concurrent threads executing align_and_pad_cue and align_and_stitch_cues."""
        num_threads = 16
        # Pre-create base audio clips
        base_clips: List[Path] = []
        for i in range(4):
            clip = self.work_dir / f"base_clip_{i}'s.mp3"
            create_sine_mp3(clip, duration_sec=1.5 + 0.3 * i, freq=300 + 50 * i)
            base_clips.append(clip)

        errors: List[Exception] = []
        completed_results: List[Path] = []

        def stitch_worker(thread_idx: int) -> Path:
            # Step A: align_and_pad_cue
            pad_out = self.work_dir / f"pad_out_th{thread_idx:02d}'s.mp3"
            aligned = self.stitcher.align_and_pad_cue(
                audio_path=base_clips[thread_idx % 4],
                target_duration_sec=3.5,
                output_path=pad_out,
                cue_id=f"pad_cue_{thread_idx}",
                lead_in_sec=0.5,
            )

            # Step B: align_and_stitch_cues
            cues = [
                {"cue_id": f"th{thread_idx}_c1", "audio_path": base_clips[0], "target_duration": 2.0},
                {"cue_id": f"th{thread_idx}_c2", "audio_path": aligned, "target_duration": 3.5},
            ]
            final_out = self.work_dir / f"stitch_final_th{thread_idx:02d}'s.mp3"
            res = self.stitcher.align_and_stitch_cues(
                cues_metadata=cues,
                output_voice_track=final_out,
                normalize_ebu_r128=False,
            )
            return res

        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            futures = [pool.submit(stitch_worker, i) for i in range(num_threads)]
            for fut in as_completed(futures):
                try:
                    res = fut.result()
                    completed_results.append(res)
                except Exception as exc:
                    errors.append(exc)

        self.assertEqual(len(errors), 0, f"Errors occurred during 16-thread stitching: {errors}")
        self.assertEqual(len(completed_results), num_threads)
        for p in completed_results:
            self.assertTrue(p.is_file())
            dur = probe_duration(p)
            self.assertAlmostEqual(dur, 5.5, delta=0.3)

    def test_concurrent_synthetic_bgm_ducking_16_threads(self):
        """Khảo nghiệm 2.3: 16 concurrent threads calling mix_with_bgm_ducking with synthetic BGM generation."""
        num_threads = 16
        voice_clips: List[Path] = []
        for i in range(num_threads):
            clip = self.work_dir / f"voice_input_{i:02d}'s.mp3"
            create_sine_mp3(clip, duration_sec=5.0, freq=350 + i * 10)
            voice_clips.append(clip)

        errors: List[Exception] = []
        mixed_outputs: List[Path] = []

        def ducking_worker(thread_idx: int) -> Path:
            voice = voice_clips[thread_idx]
            out_mixed = self.work_dir / f"ducked_mixed_{thread_idx:02d}'s.mp3"
            return self.stitcher.mix_with_bgm_ducking(
                voice_track=voice,
                bgm_track=None,  # Forces synthetic BGM generation concurrently
                output_mixed_track=out_mixed,
            )

        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            futures = [pool.submit(ducking_worker, i) for i in range(num_threads)]
            for fut in as_completed(futures):
                try:
                    p = fut.result()
                    mixed_outputs.append(p)
                except Exception as exc:
                    errors.append(exc)

        self.assertEqual(len(errors), 0, f"Errors occurred during concurrent ducking: {errors}")
        self.assertEqual(len(mixed_outputs), num_threads)
        for p in mixed_outputs:
            self.assertTrue(p.is_file())
            dur = probe_duration(p)
            self.assertAlmostEqual(dur, 5.0, delta=0.2)

    def test_synthesize_script_16_workers_manifest_integrity(self):
        """Khảo nghiệm 2.4: synthesize_script with max_workers=16 verifies thread-safe manifest persistence."""
        total_cues = 32
        scenes: List[SceneCue] = []
        for i in range(total_cues):
            scenes.append(
                SceneCue(
                    cue_id=f"scene_{i:03d}",
                    chapter_index=(i // 4) + 1,
                    act_index=(i // 8) + 1,
                    title=f"Scene Title {i}'s Moment",
                    narration_text=f"Narration text for scene {i} explaining Brady's drive number {i}.",
                    target_start_sec=float(i * 10),
                    target_end_sec=float((i + 1) * 10),
                    target_duration_sec=10.0,
                    telemetry={},
                )
            )

        script = NFLDocumentaryScript(
            title="Super Bowl LI 16-Worker Concurrency Test",
            total_target_seconds=320.0,
            acts=[],
            scenes=scenes,
        )

        dummy_chunk = self.work_dir / "dummy_cue_sample.mp3"
        create_sine_mp3(dummy_chunk, duration_sec=2.0, freq=440)
        chunk_bytes = dummy_chunk.read_bytes()

        with patch.object(self.tts, "_fetch_gtts_stream", return_value=chunk_bytes):
            results = self.tts.synthesize_script(script, max_workers=16, force_refresh=True)

        self.assertEqual(len(results), total_cues)
        for cue_id, p in results.items():
            self.assertTrue(p.is_file(), f"Output file missing for cue {cue_id}")

        # Check manifest file integrity
        manifest_file = self.tts.manifest_path
        self.assertTrue(manifest_file.is_file(), "manifest.json does not exist")
        raw_content = manifest_file.read_text(encoding="utf-8")
        manifest_data = json.loads(raw_content)

        # Must have exactly total_cues entries
        self.assertEqual(len(manifest_data), total_cues)
        for i in range(total_cues):
            cid = f"scene_{i:03d}"
            self.assertIn(cid, manifest_data)
            self.assertGreater(manifest_data[cid]["duration_sec"], 0.0)


class TestAdversarialResourceLeakage(unittest.TestCase):
    """Khảo nghiệm 3: Resource Leakage & Lingering Temporary Files Audit."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_adv_leak_")
        self.work_dir = Path(self.temp_dir)
        self.stitcher = AudioStitcher(work_dir=self.work_dir)
        self.tts = GeminiTTSGenerator(cache_dir=self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _find_lingering_temp_files(self, directory: Path) -> List[Path]:
        """Scan directory and subdirectories for any lingering temp artifacts."""
        patterns = [
            "temp_concat_*",
            "temp_gtts_*",
            "auto_synth_bgm_*",
            "manifest_*_align.txt",
            "manifest_stitch_*.txt",
            "manifest_master_*.txt",
            "*.tmp*",
            "temp_*.pcm",
        ]
        leaks: List[Path] = []
        for pat in patterns:
            leaks.extend(directory.rglob(pat))
        return leaks

    def test_clean_up_after_successful_operations(self):
        """Khảo nghiệm 3.1: Zero temporary files left after successful operations."""
        # 1. Run _fallback_gtts with multi-chunks
        dummy_chunk = self.work_dir / "clean_chunk.mp3"
        create_sine_mp3(dummy_chunk, duration_sec=1.0, freq=440)
        chunk_bytes = dummy_chunk.read_bytes()

        out_tts = self.work_dir / "clean_tts_out.mp3"
        with patch.object(self.tts, "_fetch_gtts_stream", return_value=chunk_bytes):
            self.tts._fallback_gtts(
                text="This is a very long text chunk that will definitely get sliced into multiple chunks. " * 3,
                output_path=out_tts,
                cue_id="clean_cue",
            )

        # 2. Run align_and_pad_cue
        out_pad = self.work_dir / "clean_pad_out.mp3"
        self.stitcher.align_and_pad_cue(
            audio_path=out_tts,
            target_duration_sec=5.0,
            output_path=out_pad,
            cue_id="clean_pad",
        )

        # 3. Run align_and_stitch_cues
        out_stitch = self.work_dir / "clean_stitched_out.mp3"
        self.stitcher.align_and_stitch_cues(
            cues_metadata=[
                {"cue_id": "c1", "audio_path": out_tts, "target_duration": 4.0},
                {"cue_id": "c2", "audio_path": out_pad, "target_duration": 5.0},
            ],
            output_voice_track=out_stitch,
            normalize_ebu_r128=False,
        )

        # 4. Run mix_with_bgm_ducking (with synthetic BGM)
        out_mix = self.work_dir / "clean_mixed_out.mp3"
        self.stitcher.mix_with_bgm_ducking(
            voice_track=out_stitch,
            bgm_track=None,
            output_mixed_track=out_mix,
        )

        # Audit directory
        leaks = self._find_lingering_temp_files(self.work_dir)
        self.assertEqual(
            len(leaks), 0,
            f"Found {len(leaks)} lingering temporary files after successful runs: {[p.name for p in leaks]}"
        )

    def test_clean_up_after_exception_in_fallback_gtts(self):
        """Khảo nghiệm 3.2: Verify cleanup when FFmpeg fails during _fallback_gtts concat."""
        dummy_chunk = self.work_dir / "err_chunk.mp3"
        create_sine_mp3(dummy_chunk, duration_sec=1.0, freq=440)
        chunk_bytes = dummy_chunk.read_bytes()

        out_err = self.work_dir / "failing_gtts.mp3"

        # Simulate subprocess.run error during ffmpeg execution
        original_run = subprocess.run

        def failing_run(*args, **kwargs):
            cmd = args[0] if args else kwargs.get("args", [])
            if isinstance(cmd, list) and "ffmpeg" in cmd:
                raise subprocess.CalledProcessError(returncode=1, cmd=cmd, stderr="Simulated FFmpeg OOM Crash")
            return original_run(*args, **kwargs)

        with patch.object(self.tts, "_fetch_gtts_stream", return_value=chunk_bytes):
            with patch("subprocess.run", side_effect=failing_run):
                with self.assertRaises(Exception):
                    self.tts._fallback_gtts(
                        text="Multi-chunk sentence that will be split. " * 4,
                        output_path=out_err,
                        cue_id="failing_cue",
                    )

        # Audit directory: all temp_gtts_* and temp_concat_* and .tmp_* MUST be unlinked
        leaks = self._find_lingering_temp_files(self.work_dir)
        self.assertEqual(
            len(leaks), 0,
            f"Lingering files found after exception in _fallback_gtts: {[p.name for p in leaks]}"
        )

    def test_clean_up_after_exception_in_synthetic_bgm_ducking(self):
        """Khảo nghiệm 3.3: Verify auto_synth_bgm_* is cleaned up even if sidechaincompress fails."""
        voice = self.work_dir / "voice_for_crash.mp3"
        create_sine_mp3(voice, duration_sec=3.0, freq=400)
        out_mix = self.work_dir / "crash_mix.mp3"

        original_run = subprocess.run

        def failing_ducking(*args, **kwargs):
            cmd = args[0] if args else kwargs.get("args", [])
            # Allow synthetic bgm creation (aevalsrc), fail on sidechaincompress
            if isinstance(cmd, list) and "sidechaincompress" in str(cmd):
                raise subprocess.CalledProcessError(returncode=1, cmd=cmd, stderr="Simulated sidechain filter failure")
            return original_run(*args, **kwargs)

        with patch("subprocess.run", side_effect=failing_ducking):
            with self.assertRaises(AudioProcessingError):
                self.stitcher.mix_with_bgm_ducking(
                    voice_track=voice,
                    bgm_track=None,
                    output_mixed_track=out_mix,
                )

        # Verify auto_synth_bgm_* was removed by the finally block
        leaks = self._find_lingering_temp_files(self.work_dir)
        self.assertEqual(
            len(leaks), 0,
            f"Lingering synthetic BGM or temp files after failed ducking: {[p.name for p in leaks]}"
        )


if __name__ == "__main__":
    unittest.main()
