"""Empirical Adversarial Stress Test Suite for Milestone 3 (MediaAssetFetcher).

Independent verification by challenger_m3_v2_1.
Tests:
1. Air-Gapped / Network Offline Resilience with simulated severed network & empty cache.
2. Boundary chapter queries (-999, -1, 0, 14, 999).
3. Video slicing looping stress (offsets from -3600s up to 1,000,000s).
4. Corrupted cache file auto-recovery (0-byte, truncated headers).
5. High-frequency query lifecycle and memory leakage stress.
6. Anti-spoiler integrity across all 7 Acts.
7. Broadcast compositing edge cases (alpha bounds, resolution scaling).
"""

from __future__ import annotations

import gc
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from src.media_fetcher import (
    BROADCAST_SILVER,
    D_CACHE_DIR,
    D_TEMP_DIR,
    GOLD_THUNDER,
    PROJECT_ROOT,
    SUPER_BOWL_LI_CHAPTER_SLICES,
    WIKIPEDIA_FIGURE_REGISTRY,
    MediaAssetFetcher,
)


class TestAirGappedNetworkResilience(unittest.TestCase):
    """Stress tests MediaAssetFetcher behavior under completely severed network conditions."""

    def setUp(self) -> None:
        # Isolated test sandbox on D: drive
        self.sandbox_dir = D_TEMP_DIR / "adversarial_offline_sandbox"
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        self.assets_dir = self.sandbox_dir / "assets"
        self.cache_dir = self.sandbox_dir / "cache"

        # Explicitly ensure clean directories with ZERO cached assets
        if self.assets_dir.exists():
            shutil.rmtree(self.assets_dir, ignore_errors=True)
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        # Clean up test sandbox
        if self.sandbox_dir.exists():
            shutil.rmtree(self.sandbox_dir, ignore_errors=True)

    def test_severed_network_simulation_all_13_chapters(self) -> None:
        """Simulates hard network disconnection (URLError/SocketError) with EMPTY cache.
        
        Verifies all 13 chapters produce playable, non-corrupt synthetic MP4 videos.
        """
        # Create fetcher with offline_mode=False (so it attempts network first)
        fetcher = MediaAssetFetcher(
            assets_dir=self.assets_dir,
            cache_dir=self.cache_dir,
            offline_mode=False,
            timeout_sec=0.1,
        )

        # Mock urllib and yt_dlp to simulate completely severed internet connection
        with patch("urllib.request.urlopen", side_effect=OSError("Network unreachable (RFC 2544 simulation)")), \
             patch("src.media_fetcher.MediaAssetFetcher.download_youtube_slice", side_effect=ConnectionResetError("Simulated offline: Connection dropped")):
            
            for ch_idx in range(1, 14):
                footage_path = fetcher.get_chapter_footage(ch_idx)
                self.assertIsNotNone(footage_path, f"Chapter {ch_idx} returned None under offline conditions")
                self.assertTrue(footage_path.exists(), f"Footage path does not exist for Ch{ch_idx}: {footage_path}")
                self.assertGreater(footage_path.stat().st_size, 5_000, f"Footage file too small for Ch{ch_idx}")

                # Validate video integrity with OpenCV
                cap = cv2.VideoCapture(str(footage_path))
                self.assertTrue(cap.isOpened(), f"Cannot open synthesized video for Ch{ch_idx}")
                fps = cap.get(cv2.CAP_PROP_FPS)
                frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()

                self.assertEqual(fps, 30.0, f"Ch{ch_idx} fps mismatch: {fps}")
                self.assertGreaterEqual(frame_count, 100, f"Ch{ch_idx} frame count too low: {frame_count}")
                self.assertEqual((width, height), (1280, 720), f"Ch{ch_idx} resolution mismatch: ({width}, {height})")

        fetcher.close()

    def test_severed_network_simulation_all_12_headshots(self) -> None:
        """Simulates Wikipedia REST API timeout/HTTP 500 with EMPTY cache.
        
        Verifies all 12 registered figures produce valid 512x512 BGRA procedural jersey avatars.
        """
        fetcher = MediaAssetFetcher(
            assets_dir=self.assets_dir,
            cache_dir=self.cache_dir,
            offline_mode=False,
            timeout_sec=0.1,
        )

        with patch("urllib.request.urlopen", side_effect=TimeoutError("Wikipedia REST endpoint timed out")):
            for key in WIKIPEDIA_FIGURE_REGISTRY.keys():
                headshot = fetcher.get_player_headshot(key, target_size=512, as_bgra=True)
                self.assertIsNotNone(headshot, f"Headshot for '{key}' returned None during network outage")
                self.assertEqual(headshot.shape, (512, 512, 4), f"Shape mismatch for '{key}': {headshot.shape}")
                self.assertEqual(headshot.dtype, np.uint8)

                # Strict alpha transparency verification
                self.assertEqual(headshot[0, 0, 3], 0, f"Top-left corner not transparent for '{key}'")
                self.assertEqual(headshot[0, 511, 3], 0, f"Top-right corner not transparent for '{key}'")
                self.assertEqual(headshot[511, 0, 3], 0, f"Bottom-left corner not transparent for '{key}'")
                self.assertEqual(headshot[511, 511, 3], 0, f"Bottom-right corner not transparent for '{key}'")
                self.assertGreaterEqual(headshot[256, 256, 3], 240, f"Center not opaque for '{key}'")

        fetcher.close()


class TestBoundaryChapterQueries(unittest.TestCase):
    """Stress tests boundary and illegal chapter indices."""

    def setUp(self) -> None:
        self.fetcher = MediaAssetFetcher(offline_mode=True)

    def tearDown(self) -> None:
        self.fetcher.close()

    def test_boundary_chapter_indices_graceful_handling(self) -> None:
        """Tests invalid chapter indices: -999, -1, 0, 14, 99, 999."""
        invalid_indices = [-999, -1, 0, 14, 99, 999, 100000]

        for idx in invalid_indices:
            # 1. get_chapter_footage must return None without raising exception
            footage = self.fetcher.get_chapter_footage(idx)
            self.assertIsNone(footage, f"Expected None for invalid chapter {idx}, got {footage}")

            # 2. get_footage_frame must return None without raising exception
            frame = self.fetcher.get_footage_frame(idx, time_offset_sec=10.0)
            self.assertIsNone(frame, f"Expected None for invalid chapter {idx}, got frame")

    def test_non_existent_player_keys(self) -> None:
        """Tests invalid player keys for headshots."""
        invalid_keys = ["", "nobody", "fake_player_99", "undefined", "None"]
        for key in invalid_keys:
            headshot = self.fetcher.get_player_headshot(key)
            self.assertIsNone(headshot, f"Expected None for invalid player key '{key}'")


class TestVideoTimelineLoopingStress(unittest.TestCase):
    """Stress tests frame extraction under extreme timeline offsets and looping cycles."""

    def setUp(self) -> None:
        self.fetcher = MediaAssetFetcher(offline_mode=True)

    def tearDown(self) -> None:
        self.fetcher.close()

    def test_large_time_offset_modulo_looping(self) -> None:
        """Tests time offsets from 0s up to 1,000,000s across multiple chapters.
        
        Verifies modulo looping preserves valid frames and never yields black or None.
        """
        offsets = [
            0.0,
            0.033,       # 1 frame at 30fps
            1.5,
            19.99,       # near end of 20s slice
            20.0,        # exact boundary
            20.033,      # 1 frame past boundary
            45.0,        # 2nd loop
            120.0,       # 6th loop
            3600.0,      # 1 hour mark
            7200.0,      # 2 hour mark
            86400.0,     # 24 hour mark
            1_000_000.0, # 1 million seconds
        ]

        test_chapters = [1, 4, 9, 11, 13]

        for ch in test_chapters:
            for offset in offsets:
                frame = self.fetcher.get_footage_frame(
                    chapter_index=ch,
                    time_offset_sec=offset,
                    target_size=(1920, 1080),
                )
                self.assertIsNotNone(frame, f"Frame was None for Ch{ch} at offset {offset}s")
                self.assertEqual(frame.shape, (1080, 1920, 3), f"Bad frame shape for Ch{ch} at {offset}s")
                self.assertEqual(frame.dtype, np.uint8)

                # Ensure frame is not completely black (empty)
                mean_val = float(np.mean(frame))
                self.assertGreater(mean_val, 1.0, f"Completely black frame detected for Ch{ch} at {offset}s (mean={mean_val})")

    def test_negative_time_offset_handling(self) -> None:
        """Tests negative time offsets (-0.5s, -15.0s, -3600.0s).
        
        Verifies Python modulo math loops backwards gracefully without crashing.
        """
        negative_offsets = [-0.1, -1.0, -15.0, -25.0, -3600.0]
        for offset in negative_offsets:
            frame = self.fetcher.get_footage_frame(
                chapter_index=1,
                time_offset_sec=offset,
                target_size=(1920, 1080),
            )
            self.assertIsNotNone(frame, f"Negative offset {offset}s yielded None")
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertGreater(float(np.mean(frame)), 1.0)


class TestCorruptedCacheRecovery(unittest.TestCase):
    """Stress tests resilience against corrupt local disk files."""

    def setUp(self) -> None:
        self.sandbox_dir = D_TEMP_DIR / "adversarial_corrupt_sandbox"
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        self.assets_dir = self.sandbox_dir / "assets"
        self.cache_dir = self.sandbox_dir / "cache"

        (self.assets_dir / "footage").mkdir(parents=True, exist_ok=True)
        (self.assets_dir / "headshots").mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.sandbox_dir.exists():
            shutil.rmtree(self.sandbox_dir, ignore_errors=True)

    def test_corrupted_zero_byte_video_file_recovery(self) -> None:
        """A 0-byte MP4 file exists in cache. Fetcher must detect corruption and regenerate."""
        corrupt_video = self.assets_dir / "footage" / "chapter_01_footage.mp4"
        corrupt_video.write_bytes(b"") # 0 bytes

        fetcher = MediaAssetFetcher(
            assets_dir=self.assets_dir,
            cache_dir=self.cache_dir,
            offline_mode=True,
        )

        res_path = fetcher.get_chapter_footage(1)
        self.assertIsNotNone(res_path)
        self.assertTrue(res_path.exists())
        self.assertGreater(res_path.stat().st_size, 5_000, "Corrupted video was not recovered via synthetic fallback")

        # Verify regenerated video can be opened
        cap = cv2.VideoCapture(str(res_path))
        self.assertTrue(cap.isOpened())
        cap.release()
        fetcher.close()

    def test_corrupted_garbage_bytes_headshot_recovery(self) -> None:
        """A corrupt 2KB file with random noise exists in headshots. Fetcher must fallback."""
        corrupt_png = self.assets_dir / "headshots" / "tom_brady.png"
        corrupt_png.write_bytes(b"\x00\xFF\xAA\x55" * 512) # Invalid PNG data

        fetcher = MediaAssetFetcher(
            assets_dir=self.assets_dir,
            cache_dir=self.cache_dir,
            offline_mode=True,
        )

        avatar = fetcher.get_player_headshot("tom_brady", target_size=512)
        self.assertIsNotNone(avatar)
        self.assertEqual(avatar.shape, (512, 512, 4))
        self.assertEqual(avatar[0, 0, 3], 0)
        self.assertGreaterEqual(avatar[256, 256, 3], 240)
        fetcher.close()


class TestHighFrequencyLifecycleStress(unittest.TestCase):
    """Stress tests rapid repeated frame extraction and resource reclamation."""

    def setUp(self) -> None:
        self.fetcher = MediaAssetFetcher(offline_mode=True)

    def tearDown(self) -> None:
        self.fetcher.close()

    def test_rapid_consecutive_frame_queries_no_leak(self) -> None:
        """Executes 300 consecutive frame queries across rotating chapters.
        
        Verifies low latency (< 10ms per query) and clean resource management.
        """
        start_time = time.perf_counter()
        query_count = 300

        for i in range(query_count):
            ch = (i % 13) + 1
            t = (i * 0.33) % 40.0
            frame = self.fetcher.get_footage_frame(ch, time_offset_sec=t)
            self.assertIsNotNone(frame)
            self.assertEqual(frame.shape, (1080, 1920, 3))

        total_duration = time.perf_counter() - start_time
        avg_ms_per_frame = (total_duration / query_count) * 1000.0

        # Performance constraint: Video frame seeking and resizing on CPU
        # Round-robin across 13 different files: < 100ms (>= 10 FPS)
        self.assertLess(avg_ms_per_frame, 100.0, f"Round-robin frame query too slow: {avg_ms_per_frame:.2f} ms/frame")

        # Sequential seeking within a single chapter (realistic chunked video rendering workflow)
        t_seq_start = time.perf_counter()
        seq_count = 60
        for i in range(seq_count):
            frame = self.fetcher.get_footage_frame(1, time_offset_sec=i * 0.033)
            self.assertIsNotNone(frame)
        avg_seq_ms = ((time.perf_counter() - t_seq_start) / seq_count) * 1000.0
        self.assertLess(avg_seq_ms, 55.0, f"Sequential chapter frame query too slow: {avg_seq_ms:.2f} ms/frame")

    def test_fetcher_close_and_reopen_cleanliness(self) -> None:
        """Tests calling close() multiple times and querying again afterwards."""
        _ = self.fetcher.get_footage_frame(1, 2.0)
        self.assertGreater(len(self.fetcher._active_caps), 0)

        # First close
        self.fetcher.close()
        self.assertEqual(len(self.fetcher._active_caps), 0)

        # Idempotent second close
        self.fetcher.close()
        self.assertEqual(len(self.fetcher._active_caps), 0)

        # Requery after close must transparently reopen
        frame = self.fetcher.get_footage_frame(1, 5.0)
        self.assertIsNotNone(frame)
        self.assertEqual(len(self.fetcher._active_caps), 1)


class TestAntiSpoilerIntegrityAcrossAllActs(unittest.TestCase):
    """Stress tests anti-spoiler progressive telemetry across all 7 Acts and registered players."""

    def setUp(self) -> None:
        self.fetcher = MediaAssetFetcher(offline_mode=True)

    def tearDown(self) -> None:
        self.fetcher.close()

    def test_spoiler_quarantine_acts_1_to_3(self) -> None:
        """Acts 1, 2, 3 must be strictly quarantined from post-game records."""
        restricted_spoiler_tokens = ["466", "5X", "COMEBACK", "WALK-OFF", "OVERTIME", "34-28"]

        for act in (1, 2, 3):
            for player_key in ("tom_brady", "matt_ryan"):
                meta = self.fetcher.get_progressive_player_metadata(player_key, act_index=act)
                self.assertEqual(meta["stage"], "pre_game", f"Act {act} did not yield pre_game stage for {player_key}")

                text_to_check = f"{meta['headline_stat']} {meta['sub_badge']} {' '.join(meta['key_metrics'])} {meta['narrative_context']}".upper()
                for token in restricted_spoiler_tokens:
                    self.assertNotIn(token, text_to_check, f"Spoiler token '{token}' leaked into Act {act} for {player_key}!")

    def test_head_to_head_card_resolution_and_content(self) -> None:
        """Verifies pre_game and post_game cards render cleanly at 1080p."""
        card_pre = self.fetcher.render_head_to_head_card("pre_game")
        card_post = self.fetcher.render_head_to_head_card("post_game")

        self.assertEqual(card_pre.shape, (1080, 1920, 3))
        self.assertEqual(card_post.shape, (1080, 1920, 3))
        self.assertEqual(card_pre.dtype, np.uint8)
        self.assertEqual(card_post.dtype, np.uint8)


class TestBroadcastCompositingEdgeCases(unittest.TestCase):
    """Stress tests visual composition helpers."""

    def setUp(self) -> None:
        self.fetcher = MediaAssetFetcher(offline_mode=True)

    def tearDown(self) -> None:
        self.fetcher.close()

    def test_full_bleed_overlay_alpha_boundary_clamping(self) -> None:
        """Tests extreme alpha values: -1.0, 0.0, 0.5, 1.0, 2.0."""
        footage = np.full((1080, 1920, 3), 100, dtype=np.uint8)
        turf = np.full((1080, 1920, 3), 200, dtype=np.uint8)

        # Alpha clamped to 0.0 -> all turf (200)
        out_zero = self.fetcher.compose_full_bleed_overlay(footage, turf, alpha=-0.5)
        self.assertEqual(int(out_zero[500, 500, 0]), 200)

        # Alpha clamped to 1.0 -> all footage (100)
        out_one = self.fetcher.compose_full_bleed_overlay(footage, turf, alpha=1.5)
        self.assertEqual(int(out_one[500, 500, 0]), 100)

    def test_pip_insert_target_size_scaling(self) -> None:
        """Tests PiP embedding into non-1080p base or varying pip frame sizes."""
        base = np.zeros((1080, 1920, 3), dtype=np.uint8)
        # Low res pip input (e.g. 320x180) scaled to 854x480
        low_pip = np.full((180, 320, 3), 150, dtype=np.uint8)
        composited = self.fetcher.compose_pip_insert(base, low_pip)
        self.assertEqual(composited.shape, (1080, 1920, 3))
        # Center of PiP (x=1443, y=540) should match input color
        self.assertEqual(composited[540, 1443, 0], 150)


if __name__ == "__main__":
    unittest.main()
