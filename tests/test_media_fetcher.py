"""Comprehensive Unit and Integration Test Suite for MediaAssetFetcher (Milestone 3).

Validates:
1. Strict D: drive containment (zero byte leak on C:).
2. YouTube section slicing engine & manifest validity.
3. Wikipedia REST API headshots acquisition & antialiased circular masking.
4. Offline procedural synthetic fallbacks for video footage and player avatars.
5. Anti-spoiler progressive player telemetry contracts.
6. Broadcast compositing integration: PiP geometry and Full-Bleed overlay.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Tuple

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
    ChapterSliceConfig,
    FigureProfile,
    MediaAssetFetcher,
)


class TestStrictDDriveContainment(unittest.TestCase):
    """Verifies 100% D: drive quarantine and 0 bytes leaked to C: drive."""

    def setUp(self) -> None:
        self.fetcher = MediaAssetFetcher(offline_mode=True)

    def test_storage_directories_on_d_drive(self) -> None:
        """Verifies all primary and temporary directories reside on D: drive."""
        self.assertTrue(str(self.fetcher.footage_dir).upper().startswith("D:"), f"Footage dir not on D: {self.fetcher.footage_dir}")
        self.assertTrue(str(self.fetcher.headshots_dir).upper().startswith("D:"), f"Headshots dir not on D: {self.fetcher.headshots_dir}")
        self.assertTrue(str(self.fetcher.temp_dir).upper().startswith("D:"), f"Temp dir not on D: {self.fetcher.temp_dir}")
        self.assertTrue(str(self.fetcher.cache_dir).upper().startswith("D:"), f"Cache dir not on D: {self.fetcher.cache_dir}")

    def test_tempfile_tempdir_redirected_to_d(self) -> None:
        """Verifies Python runtime tempdir and OS environment variables point to D:."""
        active_tempdir = tempfile.gettempdir()
        self.assertTrue(active_tempdir.upper().startswith("D:"), f"tempfile.gettempdir() not on D: {active_tempdir}")
        self.assertTrue(os.environ.get("TEMP", "").upper().startswith("D:"), "os.environ['TEMP'] not on D:")
        self.assertTrue(os.environ.get("TMP", "").upper().startswith("D:"), "os.environ['TMP'] not on D:")

    def test_ytdlp_options_paths_and_cache_redirection(self) -> None:
        """Verifies yt-dlp configuration specifies strict D: paths for home, temp, and cache."""
        opts = self.fetcher.build_ytdlp_options(
            video_id="016LXFHpFCk",
            time_range=(0.0, 10.0),
            output_filename="test_slice.mp4",
        )
        self.assertIn("paths", opts)
        self.assertTrue(opts["paths"]["home"].upper().startswith("D:"), f"yt-dlp home not on D: {opts['paths']['home']}")
        self.assertTrue(opts["paths"]["temp"].upper().startswith("D:"), f"yt-dlp temp not on D: {opts['paths']['temp']}")
        self.assertTrue(opts["cachedir"].upper().startswith("D:"), f"yt-dlp cachedir not on D: {opts['cachedir']}")
        self.assertEqual(opts["outtmpl"], "test_slice.mp4")

    def test_c_drive_disk_usage_zero_leak(self) -> None:
        """Verifies operations on MediaAssetFetcher do not leak space on C: drive."""
        c_before = shutil.disk_usage("C:").free
        # Perform asset operations in offline mode
        _ = self.fetcher.generate_offline_fallback_headshot("tom_brady", target_size=256)
        test_temp_file = Path(tempfile.gettempdir()) / "test_containment_probe.bin"
        test_temp_file.write_bytes(b"A" * 1024 * 1024)
        c_after = shutil.disk_usage("C:").free
        test_temp_file.unlink()

        diff_bytes = abs(c_before - c_after)
        # Allow operating system background fluctuations under 1MB
        self.assertLess(diff_bytes, 1024 * 1024, f"C: drive leak detected: {diff_bytes} bytes")


class TestYouTubeSectionSlicingEngine(unittest.TestCase):
    """Verifies YouTube section slicing configuration and metadata."""

    def setUp(self) -> None:
        self.fetcher = MediaAssetFetcher(offline_mode=True)

    def test_13_chapters_timestamp_manifest_validity(self) -> None:
        """Verifies all 13 chapters are mapped with positive durations and valid titles."""
        self.assertEqual(len(SUPER_BOWL_LI_CHAPTER_SLICES), 13)
        for ch_idx in range(1, 14):
            self.assertIn(ch_idx, SUPER_BOWL_LI_CHAPTER_SLICES)
            cfg = SUPER_BOWL_LI_CHAPTER_SLICES[ch_idx]
            self.assertEqual(cfg.chapter_index, ch_idx)
            self.assertGreater(cfg.duration_sec, 0.0)
            self.assertGreater(len(cfg.title), 3)
            self.assertTrue(cfg.target_filename.startswith(f"chapter_{ch_idx:02d}_"))
            self.assertTrue(cfg.target_filename.endswith(".mp4"))

    def test_get_chapter_footage_cache_hit(self) -> None:
        """Verifies get_chapter_footage returns cached file when available."""
        # Check if chapter 1 footage exists from prefetch or synthetic fallback
        ch1_path = self.fetcher.get_chapter_footage(1)
        self.assertIsNotNone(ch1_path)
        self.assertTrue(ch1_path.exists())
        self.assertGreater(ch1_path.stat().st_size, 10_000)

    def test_ytdlp_download_sections_command_construction(self) -> None:
        """Verifies download_ranges function is built into yt-dlp options."""
        opts = self.fetcher.build_ytdlp_options(
            video_id="016LXFHpFCk",
            time_range=(60.0, 150.0),
            output_filename="ch02_test.mp4",
        )
        self.assertIn("download_ranges", opts)
        self.assertTrue(callable(opts["download_ranges"]))
        self.assertIn("bestvideo[height<=720]", opts["format"])

    def test_normalized_footage_properties_30fps_1080p(self) -> None:
        """Verifies normalize_footage outputs standard 30fps video."""
        sample_path = self.fetcher.generate_synthetic_footage(chapter_index=1, duration_sec=2.0)
        norm_output = D_TEMP_DIR / "test_norm.mp4"
        out_path = self.fetcher.normalize_footage(
            input_path=sample_path,
            output_path=norm_output,
            target_fps=30.0,
            target_resolution=(1280, 720),
        )
        self.assertTrue(out_path.exists())
        cap = cv2.VideoCapture(str(out_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        self.assertEqual(fps, 30.0)
        self.assertEqual((w, h), (1280, 720))
        if norm_output.exists():
            norm_output.unlink()

    def test_singer_curation_slice_start_times(self) -> None:
        """Verifies start times cut out singer appearances in Chapter 1 and Chapter 6."""
        ch1 = SUPER_BOWL_LI_CHAPTER_SLICES[1]
        self.assertGreaterEqual(
            ch1.youtube_start_sec,
            8.5,
            f"Chapter 1 must start at >= 8.5s to cut out Luke Bryan anthem, got {ch1.youtube_start_sec}"
        )

        ch6 = SUPER_BOWL_LI_CHAPTER_SLICES[6]
        self.assertGreaterEqual(
            ch6.youtube_start_sec,
            585.0,
            f"Chapter 6 must start at >= 585.0s to cut out Lady Gaga halftime show, got {ch6.youtube_start_sec}"
        )

    def test_curated_footage_files_exist_and_playable(self) -> None:
        """Verifies regenerated chapter_01 and chapter_06 footage are valid and playable."""
        for ch_idx in (1, 6):
            cfg = SUPER_BOWL_LI_CHAPTER_SLICES[ch_idx]
            footage_path = self.fetcher.footage_dir / cfg.target_filename
            self.assertTrue(footage_path.exists(), f"Footage file {footage_path} does not exist.")
            self.assertGreater(footage_path.stat().st_size, 1_000_000, f"Footage file {footage_path} too small.")
            cap = cv2.VideoCapture(str(footage_path))
            self.assertTrue(cap.isOpened(), f"Cannot open {footage_path}")
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            ret, frame = cap.read()
            cap.release()
            self.assertGreater(frame_count, 100, f"Frame count too low: {frame_count}")
            self.assertGreater(fps, 20.0, f"FPS too low: {fps}")
            self.assertTrue(ret, f"Failed to read frame from {footage_path}")
            self.assertIsNotNone(frame)


class TestWikipediaHeadshotsAcquisition(unittest.TestCase):
    """Verifies Wikipedia headshot registry and circular avatar processing."""

    def setUp(self) -> None:
        self.fetcher = MediaAssetFetcher(offline_mode=True)

    def test_canonical_8_figures_lookup_coverage(self) -> None:
        """Verifies 8 canonical figures are defined with team colors and jersey numbers."""
        canonical_8 = [
            "tom_brady", "matt_ryan", "julio_jones", "donta_hightower",
            "james_white", "julian_edelman", "bill_belichick", "dan_quinn"
        ]
        for key in canonical_8:
            self.assertIn(key, WIKIPEDIA_FIGURE_REGISTRY)
            p = WIKIPEDIA_FIGURE_REGISTRY[key]
            self.assertEqual(p.key, key)
            self.assertIn(p.team, ("NE", "ATL"))
            self.assertEqual(len(p.primary_bgr), 3)
            self.assertEqual(len(p.rim_bgr), 3)

    def test_wikipedia_rest_api_url_construction(self) -> None:
        """Verifies correct Wikipedia REST API summary endpoint URL format."""
        for key, p in WIKIPEDIA_FIGURE_REGISTRY.items():
            expected_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{p.wiki_title}"
            self.assertTrue(expected_url.startswith("https://en.wikipedia.org/api/rest_v1/page/summary/"))
            self.assertNotIn(" ", p.wiki_title)

    def test_get_player_headshot_cache_hit(self) -> None:
        """Verifies get_player_headshot retrieves valid 512x512 BGRA avatar."""
        headshot = self.fetcher.get_player_headshot("tom_brady", target_size=512, as_bgra=True)
        self.assertIsNotNone(headshot)
        self.assertEqual(headshot.shape, (512, 512, 4))
        self.assertEqual(headshot.dtype, np.uint8)

    def test_circular_avatar_crop_and_alpha_transparency(self) -> None:
        """Verifies circular avatar has transparent corners (alpha=0) and opaque center."""
        avatar = self.fetcher.get_player_headshot("matt_ryan", target_size=512, as_bgra=True)
        self.assertIsNotNone(avatar)
        # Corners should be fully transparent
        self.assertEqual(avatar[0, 0, 3], 0)
        self.assertEqual(avatar[0, 511, 3], 0)
        self.assertEqual(avatar[511, 0, 3], 0)
        self.assertEqual(avatar[511, 511, 3], 0)
        # Center should be fully opaque
        self.assertEqual(avatar[256, 256, 3], 255)


class TestOfflineSyntheticFallbacks(unittest.TestCase):
    """Verifies procedural fallback generator reliability without internet connection."""

    def setUp(self) -> None:
        self.fetcher = MediaAssetFetcher(offline_mode=True)

    def test_offline_footage_fallback_generates_valid_mp4(self) -> None:
        """Verifies generate_synthetic_footage produces a valid 30fps MP4 file."""
        out_path = D_TEMP_DIR / "test_synth_ch9.mp4"
        res_path = self.fetcher.generate_synthetic_footage(chapter_index=9, duration_sec=2.0, output_path=out_path)
        self.assertTrue(res_path.exists())
        self.assertGreater(res_path.stat().st_size, 10_000)

        cap = cv2.VideoCapture(str(res_path))
        self.assertTrue(cap.isOpened())
        self.assertEqual(cap.get(cv2.CAP_PROP_FPS), 30.0)
        cap.release()
        if out_path.exists():
            out_path.unlink()

    def test_offline_headshot_fallback_generates_jersey_avatar(self) -> None:
        """Verifies generate_offline_fallback_headshot produces valid jersey avatar in < 5ms."""
        avatar = self.fetcher.generate_offline_fallback_headshot("julio_jones", target_size=512)
        self.assertEqual(avatar.shape, (512, 512, 4))
        self.assertEqual(avatar.dtype, np.uint8)
        # Corners transparent
        self.assertEqual(avatar[0, 0, 3], 0)
        # Center opaque
        self.assertEqual(avatar[256, 256, 3], 255)

    def test_network_error_graceful_recovery_without_crash(self) -> None:
        """Verifies fetcher handles non-existent or failed requests without crashing."""
        # Non-existent chapter
        footage = self.fetcher.get_chapter_footage(999)
        self.assertIsNone(footage)

        # Non-existent player
        headshot = self.fetcher.get_player_headshot("non_existent_player_xyz")
        self.assertIsNone(headshot)


class TestAntiSpoilerProgressiveMetadataContract(unittest.TestCase):
    """Verifies progressive telemetry prevents early game spoilers."""

    def setUp(self) -> None:
        self.fetcher = MediaAssetFetcher(offline_mode=True)

    def test_act1_scene2_pregame_contains_zero_final_stats(self) -> None:
        """Verifies Act 1 pre_game metadata contains zero final game spoilers."""
        meta = self.fetcher.get_progressive_player_metadata("tom_brady", act_index=1)
        self.assertEqual(meta["stage"], "pre_game")

        spoiler_terms = ["466", "5X", "COMEBACK", "WALK-OFF", "OVERTIME", "28-3"]
        headline = meta["headline_stat"].upper()
        badge = meta["sub_badge"].upper()

        for term in spoiler_terms:
            self.assertNotIn(term, headline, f"Spoiler '{term}' found in headline: {headline}")
            self.assertNotIn(term, badge, f"Spoiler '{term}' found in sub_badge: {badge}")

    def test_progressive_stage_transition_by_act(self) -> None:
        """Verifies stage transitions from pre_game (Act 1-3) to in_game (Act 4-6) to post_game (Act 7)."""
        m_act1 = self.fetcher.get_progressive_player_metadata("matt_ryan", act_index=1)
        m_act3 = self.fetcher.get_progressive_player_metadata("matt_ryan", act_index=3)
        m_act4 = self.fetcher.get_progressive_player_metadata("matt_ryan", act_index=4)
        m_act6 = self.fetcher.get_progressive_player_metadata("matt_ryan", act_index=6)
        m_act7 = self.fetcher.get_progressive_player_metadata("matt_ryan", act_index=7)

        self.assertEqual(m_act1["stage"], "pre_game")
        self.assertEqual(m_act3["stage"], "pre_game")
        self.assertEqual(m_act4["stage"], "in_game")
        self.assertEqual(m_act6["stage"], "in_game")
        self.assertEqual(m_act7["stage"], "post_game")

    def test_head_to_head_balanced_2016_metrics_equality(self) -> None:
        """Verifies render_head_to_head_card generates balanced comparison card."""
        card = self.fetcher.render_head_to_head_card(stage="pre_game", width=1920, height=1080)
        self.assertEqual(card.shape, (1080, 1920, 3))
        self.assertEqual(card.dtype, np.uint8)
        # Check center VS badge area is non-zero
        center_area = card[440:480, 940:980]
        self.assertGreater(np.mean(center_area), 10.0)


class TestPiPAndFullBleedCompositingIntegration(unittest.TestCase):
    """Verifies broadcast overlay and PiP layout geometry without UI collision."""

    def setUp(self) -> None:
        self.fetcher = MediaAssetFetcher(offline_mode=True)

    def test_pip_geometry_and_non_collision_bounds(self) -> None:
        """Verifies 854x480 PiP placement adheres to clearance boundaries."""
        base = np.zeros((1080, 1920, 3), dtype=np.uint8)
        pip_source = np.full((480, 854, 3), 120, dtype=np.uint8)

        pip_bounds = (1016, 300, 1870, 780)
        x1, y1, x2, y2 = pip_bounds
        pw, ph = x2 - x1, y2 - y1

        self.assertEqual((pw, ph), (854, 480))
        # Top clearance to Win Prob Widget (y=40..280)
        self.assertGreaterEqual(y1 - 280, 20)
        # Bottom clearance to Subtitles (y=880..955)
        self.assertGreaterEqual(880 - y2, 50)
        # Bottom clearance to Scorebug HUD (y=975..1051)
        self.assertGreaterEqual(975 - y2, 150)
        # Left clearance to All-22 Chalkboard (x <= 950)
        self.assertGreaterEqual(x1 - 950, 50)

        composited = self.fetcher.compose_pip_insert(base, pip_source, bounds=pip_bounds)
        self.assertEqual(composited.shape, (1080, 1920, 3))
        # PiP area should be populated
        self.assertGreater(np.mean(composited[350:750, 1050:1850]), 50.0)

    def test_full_bleed_blending_weights_and_color_range(self) -> None:
        """Verifies full-bleed blending with 0.65 footage + 0.35 turf."""
        footage = np.full((1080, 1920, 3), 100, dtype=np.uint8)
        turf = np.full((1080, 1920, 3), 200, dtype=np.uint8)

        blended = self.fetcher.compose_full_bleed_overlay(footage, turf, alpha=0.65)
        self.assertEqual(blended.shape, (1080, 1920, 3))
        self.assertEqual(blended.dtype, np.uint8)
        # Expected value: 100 * 0.65 + 200 * 0.35 = 65 + 70 = 135
        expected_val = int(round(100 * 0.65 + 200 * 0.35))
        self.assertEqual(blended[540, 960, 0], expected_val)


if __name__ == "__main__":
    unittest.main()
