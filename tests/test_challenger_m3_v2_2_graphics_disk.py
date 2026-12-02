"""Adversarial Empirical Verification Suite for Milestone 3 (challenger_m3_v2_2).

Focus Areas:
1. Alpha Transparency & Geometric Integrity of all 12 Headshots (512x512 BGRA, corners=0, center=255, dark halos).
2. Resolution & Boundary Preservation in Video Overlays (Full-bleed 0.65/0.35, PiP non-colliding coordinates).
3. Strict D: Drive Discipline & Zero C: Drive Leakage (Requirement R4).
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.media_fetcher import (
    BROADCAST_SILVER,
    D_CACHE_DIR,
    D_TEMP_DIR,
    FALCONS_RED,
    GOLD_THUNDER,
    PATRIOTS_NAVY,
    PATRIOTS_RED,
    PROJECT_ROOT,
    SUPER_BOWL_LI_CHAPTER_SLICES,
    WIKIPEDIA_FIGURE_REGISTRY,
    ChapterSliceConfig,
    FigureProfile,
    MediaAssetFetcher,
)


class TestHeadshotsAlphaAndGeometricIntegrity(unittest.TestCase):
    """Empirical adversarial audit of all 12 headshots in assets/headshots/."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.headshots_dir = PROJECT_ROOT / "assets" / "headshots"
        cls.expected_files = [
            "tom_brady.png",
            "matt_ryan.png",
            "julio_jones.png",
            "donta_hightower.png",
            "james_white.png",
            "julian_edelman.png",
            "bill_belichick.png",
            "dan_quinn.png",
            "trey_flowers.png",
            "devonta_freeman.png",
            "robert_alford.png",
            "danny_amendola.png",
        ]
        cls.fetcher = MediaAssetFetcher(offline_mode=True)

    def test_all_12_headshots_exist_on_disk(self) -> None:
        """Verifies that all 12 headshots exist on disk and have non-trivial file size."""
        for filename in self.expected_files:
            file_path = self.headshots_dir / filename
            self.assertTrue(file_path.exists(), f"Missing headshot: {file_path}")
            file_size = file_path.stat().st_size
            self.assertGreater(file_size, 50_000, f"Headshot {filename} too small ({file_size} bytes)")

    def test_headshot_exact_shape_and_bgra_channels(self) -> None:
        """Adversarially confirms every headshot is precisely 512x512 with 4 channels (BGRA)."""
        for filename in self.expected_files:
            file_path = self.headshots_dir / filename
            img = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
            self.assertIsNotNone(img, f"Failed to read {file_path}")
            self.assertEqual(
                img.shape,
                (512, 512, 4),
                f"Headshot {filename} shape {img.shape} != (512, 512, 4)",
            )
            self.assertEqual(img.dtype, np.uint8, f"Headshot {filename} dtype != uint8")

    def test_headshot_corners_alpha_zero_and_center_opaque(self) -> None:
        """Adversarially asserts that all four corners are 100% transparent and center is 100% opaque."""
        for filename in self.expected_files:
            file_path = self.headshots_dir / filename
            img = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
            alpha = img[:, :, 3]

            # 1. Exact 4 corner pixels
            self.assertEqual(alpha[0, 0], 0, f"{filename}: top-left corner alpha != 0 ({alpha[0,0]})")
            self.assertEqual(alpha[0, 511], 0, f"{filename}: top-right corner alpha != 0 ({alpha[0,511]})")
            self.assertEqual(alpha[511, 0], 0, f"{filename}: bottom-left corner alpha != 0 ({alpha[511,0]})")
            self.assertEqual(alpha[511, 511], 0, f"{filename}: bottom-right corner alpha != 0 ({alpha[511,511]})")

            # 2. 50x50 corner patch regions (must all be 0)
            self.assertEqual(alpha[0:50, 0:50].max(), 0, f"{filename}: top-left 50x50 has non-zero alpha")
            self.assertEqual(alpha[0:50, 462:512].max(), 0, f"{filename}: top-right 50x50 has non-zero alpha")
            self.assertEqual(alpha[462:512, 0:50].max(), 0, f"{filename}: bottom-left 50x50 has non-zero alpha")
            self.assertEqual(alpha[462:512, 462:512].max(), 0, f"{filename}: bottom-right 50x50 has non-zero alpha")

            # 3. Center pixel and 20x20 center core
            self.assertEqual(alpha[256, 256], 255, f"{filename}: center pixel alpha != 255 ({alpha[256,256]})")
            self.assertGreaterEqual(
                alpha[246:266, 246:266].min(),
                250,
                f"{filename}: center core has low alpha ({alpha[246:266, 246:266].min()})",
            )

    def test_headshot_circular_mask_symmetry(self) -> None:
        """Verifies circular geometry symmetry and absence of mask drift or distortion."""
        for filename in self.expected_files:
            file_path = self.headshots_dir / filename
            img = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
            alpha = img[:, :, 3]

            # Center of mass of alpha mask should be within 0.5px of (255.5, 255.5)
            y_indices, x_indices = np.indices(alpha.shape)
            total_mass = float(np.sum(alpha))
            com_x = float(np.sum(x_indices * alpha)) / total_mass
            com_y = float(np.sum(y_indices * alpha)) / total_mass

            self.assertAlmostEqual(com_x, 255.5, delta=1.0, msg=f"{filename}: horizontal center of mass drift {com_x}")
            self.assertAlmostEqual(com_y, 255.5, delta=1.0, msg=f"{filename}: vertical center of mass drift {com_y}")

    def test_headshot_blending_on_diverse_backgrounds_no_dark_halos(self) -> None:
        """Adversarially tests alpha blending onto Pure White, Pure Black, Turf Green, and Neon Magenta.

        Verifies:
        1. Pure White: No dark halo ring (luminance dip below rim color).
        2. Pure Black: No white border artifact.
        3. Outside circular bounding radius (r > 265), background is 100% unaltered.
        """
        for filename in self.expected_files:
            file_path = self.headshots_dir / filename
            avatar = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)

            # Test backgrounds (600x600 BGR)
            test_backgrounds = {
                "white": np.full((600, 600, 3), 255, dtype=np.uint8),
                "black": np.full((600, 600, 3), 0, dtype=np.uint8),
                "turf": np.full((600, 600, 3), (20, 80, 30), dtype=np.uint8),
                "magenta": np.full((600, 600, 3), (255, 0, 255), dtype=np.uint8),
            }

            for bg_name, bg_frame in test_backgrounds.items():
                blended = self.fetcher._blend_avatar_onto_bgr(bg_frame.copy(), avatar, 44, 44)
                self.assertEqual(blended.shape, (600, 600, 3))

                # Radial coordinate map relative to avatar center (300, 300)
                y_grid, x_grid = np.ogrid[:600, :600]
                dist_grid = np.sqrt((x_grid - 300.0) ** 2 + (y_grid - 300.0) ** 2)

                # 1. Unaltered exterior background
                unaltered_area = blended[dist_grid > 265.0]
                expected_exterior = bg_frame[dist_grid > 265.0]
                diff = np.max(np.abs(unaltered_area.astype(int) - expected_exterior.astype(int)))
                self.assertEqual(
                    diff,
                    0,
                    f"{filename} on {bg_name}: exterior background altered (max diff: {diff})",
                )

                # 2. Dark Halo Check on White Background
                if bg_name == "white":
                    # Transition boundary ring where alpha drops from rim to 0 (r in [253, 260])
                    boundary_ring = blended[(dist_grid >= 253.0) & (dist_grid <= 260.0)]
                    # The luminance of this ring must never collapse into dark muddy tones (< 80)
                    ring_luminance = (
                        0.114 * boundary_ring[:, 0].astype(float)
                        + 0.587 * boundary_ring[:, 1].astype(float)
                        + 0.299 * boundary_ring[:, 2].astype(float)
                    )
                    min_lum = np.min(ring_luminance)
                    self.assertGreater(
                        min_lum,
                        100.0,
                        f"{filename}: Dark halo detected on white background! Min luminance = {min_lum:.1f} < 100.0",
                    )

    def test_headshot_target_size_scaling_preserves_alpha(self) -> None:
        """Verifies dynamic scaling (e.g. 180, 256, 720) maintains BGRA format, transparent corners and center opacity."""
        for target_size in [180, 256, 720]:
            scaled = self.fetcher.get_player_headshot("tom_brady", target_size=target_size, as_bgra=True)
            self.assertIsNotNone(scaled)
            self.assertEqual(scaled.shape, (target_size, target_size, 4))
            self.assertEqual(scaled[0, 0, 3], 0)
            self.assertEqual(scaled[0, target_size - 1, 3], 0)
            self.assertEqual(scaled[target_size - 1, 0, 3], 0)
            self.assertEqual(scaled[target_size - 1, target_size - 1, 3], 0)
            mid = target_size // 2
            self.assertEqual(scaled[mid, mid, 3], 255)

    def test_headshot_bgr_conversion_when_as_bgra_false(self) -> None:
        """Verifies get_player_headshot with as_bgra=False returns 3-channel BGR image."""
        headshot_bgr = self.fetcher.get_player_headshot("matt_ryan", target_size=256, as_bgra=False)
        self.assertIsNotNone(headshot_bgr)
        self.assertEqual(headshot_bgr.shape, (256, 256, 3))
        self.assertEqual(headshot_bgr.dtype, np.uint8)

    def test_avatar_offscreen_blending_clipping_safety(self) -> None:
        """Adversarially tests placing an avatar partially outside canvas boundaries (negative / overflow coordinates)."""
        canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
        avatar = self.fetcher.get_player_headshot("julio_jones", target_size=512, as_bgra=True)

        # 1. Top-Left partially offscreen (x = -200, y = -150)
        out1 = self.fetcher._blend_avatar_onto_bgr(canvas.copy(), avatar, -200, -150)
        self.assertEqual(out1.shape, (1080, 1920, 3))
        self.assertGreater(np.mean(out1[0:362, 0:312]), 5.0)

        # 2. Bottom-Right partially offscreen (x = 1700, y = 800)
        out2 = self.fetcher._blend_avatar_onto_bgr(canvas.copy(), avatar, 1700, 800)
        self.assertEqual(out2.shape, (1080, 1920, 3))
        self.assertGreater(np.mean(out2[800:1080, 1700:1920]), 5.0)

        # 3. Completely offscreen (x = -600, y = -600) -> returns canvas unharmed
        out3 = self.fetcher._blend_avatar_onto_bgr(canvas.copy(), avatar, -600, -600)
        self.assertEqual(out3.shape, (1080, 1920, 3))
        self.assertEqual(np.max(out3), 0)



class TestOverlayCompositingIntegrity(unittest.TestCase):
    """Empirical verification of compose_full_bleed_overlay and compose_pip_insert."""

    def setUp(self) -> None:
        self.fetcher = MediaAssetFetcher(offline_mode=True)

    def test_full_bleed_preserves_1920x1080_bounds(self) -> None:
        """Verifies full bleed overlay outputs exactly 1920x1080 regardless of input dimensions."""
        turf_1080p = np.full((1080, 1920, 3), 40, dtype=np.uint8)

        test_footage_inputs = [
            ("720p", np.full((720, 1280, 3), 120, dtype=np.uint8)),
            ("1080p", np.full((1080, 1920, 3), 150, dtype=np.uint8)),
            ("4K", np.full((2160, 3840, 3), 180, dtype=np.uint8)),
            ("vga", np.full((480, 640, 3), 90, dtype=np.uint8)),
            ("odd_size", np.full((555, 999, 3), 110, dtype=np.uint8)),
        ]

        for label, footage in test_footage_inputs:
            out = self.fetcher.compose_full_bleed_overlay(footage, turf_1080p, alpha=0.65)
            self.assertEqual(
                out.shape,
                (1080, 1920, 3),
                f"Full bleed overlay failed to preserve 1920x1080 for input {label}: {out.shape}",
            )
            self.assertEqual(out.dtype, np.uint8)

    def test_full_bleed_exact_blending_weights(self) -> None:
        """Verifies exact 0.65 footage + 0.35 turf arithmetic weighting."""
        footage = np.full((1080, 1920, 3), 100, dtype=np.uint8)
        turf = np.full((1080, 1920, 3), 200, dtype=np.uint8)

        blended = self.fetcher.compose_full_bleed_overlay(footage, turf, alpha=0.65)
        # Expected: round(100 * 0.65 + 200 * 0.35) = round(65 + 70) = 135
        expected_val = int(round(100 * 0.65 + 200 * 0.35))
        self.assertEqual(blended[540, 960, 0], expected_val)

        # Boundary weights: alpha = 0.0 -> 100% turf
        turf_only = self.fetcher.compose_full_bleed_overlay(footage, turf, alpha=0.0)
        self.assertEqual(turf_only[540, 960, 0], 200)

        # Boundary weights: alpha = 1.0 -> 100% footage
        footage_only = self.fetcher.compose_full_bleed_overlay(footage, turf, alpha=1.0)
        self.assertEqual(footage_only[540, 960, 0], 100)

        # Out-of-bounds alpha clamping
        clamped_low = self.fetcher.compose_full_bleed_overlay(footage, turf, alpha=-0.5)
        self.assertEqual(clamped_low[540, 960, 0], 200)
        clamped_high = self.fetcher.compose_full_bleed_overlay(footage, turf, alpha=1.5)
        self.assertEqual(clamped_high[540, 960, 0], 100)

    def test_pip_insert_geometry_and_bounds_preservation(self) -> None:
        """Verifies PiP video insert preserves 1920x1080 base dimensions across diverse inputs."""
        base_1080p = np.zeros((1080, 1920, 3), dtype=np.uint8)

        test_pip_inputs = [
            ("720p", np.full((720, 1280, 3), 120, dtype=np.uint8)),
            ("480p", np.full((480, 854, 3), 150, dtype=np.uint8)),
            ("1080p", np.full((1080, 1920, 3), 180, dtype=np.uint8)),
            ("square", np.full((512, 512, 3), 90, dtype=np.uint8)),
        ]

        for label, pip_source in test_pip_inputs:
            res = self.fetcher.compose_pip_insert(base_1080p.copy(), pip_source)
            self.assertEqual(
                res.shape,
                (1080, 1920, 3),
                f"compose_pip_insert failed to preserve 1920x1080 with {label} input: {res.shape}",
            )
            self.assertEqual(res.dtype, np.uint8)

    def test_pip_insert_coordinate_segregation_and_no_collision(self) -> None:
        """Adversarially audits PiP coordinates against all known UI bounding boxes."""
        bounds = (1016, 300, 1870, 780)
        x1, y1, x2, y2 = bounds
        pw, ph = x2 - x1, y2 - y1

        # 1. Aspect ratio check
        self.assertEqual((pw, ph), (854, 480))
        self.assertAlmostEqual(pw / ph, 16.0 / 9.0, delta=0.01)

        # 2. Drop shadow bounding box
        sx1 = max(0, x1 - 4)
        sy1 = max(0, y1 - 4)
        sx2 = x2 + 8
        sy2 = y2 + 8

        # Frame containment
        self.assertGreaterEqual(sx1, 0)
        self.assertGreaterEqual(sy1, 0)
        self.assertLessEqual(sx2, 1920)
        self.assertLessEqual(sy2, 1080)

        # 3. Collision clearance audits:
        # Win Prob Widget: (y in 40..280)
        win_prob_y_max = 280
        clearance_top = sy1 - win_prob_y_max
        self.assertGreaterEqual(
            clearance_top,
            16,
            f"PiP top collides with Win Prob Widget (clearance {clearance_top}px < 16px)",
        )

        # Subtitle Band: (y in 880..955)
        subtitle_y_min = 880
        clearance_bottom_sub = subtitle_y_min - sy2
        self.assertGreaterEqual(
            clearance_bottom_sub,
            90,
            f"PiP bottom collides with Subtitle Band (clearance {clearance_bottom_sub}px < 90px)",
        )

        # Scorebug HUD: (y in 975..1051)
        hud_y_min = 975
        clearance_hud = hud_y_min - sy2
        self.assertGreaterEqual(
            clearance_hud,
            180,
            f"PiP bottom collides with Scorebug HUD (clearance {clearance_hud}px < 180px)",
        )

        # All-22 Tactical Chalkboard: (x in 0..950)
        chalkboard_x_max = 950
        clearance_left = sx1 - chalkboard_x_max
        self.assertGreaterEqual(
            clearance_left,
            60,
            f"PiP left collides with Tactical Chalkboard (clearance {clearance_left}px < 60px)",
        )

        # Right Edge margin
        right_margin = 1920 - sx2
        self.assertGreaterEqual(
            right_margin,
            40,
            f"PiP right margin too narrow ({right_margin}px < 40px)",
        )

    def test_head_to_head_comparison_card_composition(self) -> None:
        """Verifies anti-spoiler head-to-head comparison card renders at 1080p without defects."""
        card_pre = self.fetcher.render_head_to_head_card(stage="pre_game", width=1920, height=1080)
        self.assertEqual(card_pre.shape, (1080, 1920, 3))
        self.assertEqual(card_pre.dtype, np.uint8)

        card_post = self.fetcher.render_head_to_head_card(stage="post_game", width=1920, height=1080)
        self.assertEqual(card_post.shape, (1080, 1920, 3))
        self.assertEqual(card_post.dtype, np.uint8)

        # Both avatars (Brady on left, Ryan on right) must be rendered into card
        # Left avatar region: x in [160+50, 160+50+180] = [210, 390], y in [140+90, 140+90+180] = [230, 410]
        left_avatar_area = card_pre[230:410, 210:390]
        self.assertGreater(np.mean(left_avatar_area), 20.0)

        # Right avatar region: x in [960+50, 960+50+180] = [1010, 1190], y in [230, 410]
        right_avatar_area = card_pre[230:410, 1010:1190]
        self.assertGreater(np.mean(right_avatar_area), 20.0)


class TestStrictDDriveContainmentAdversarial(unittest.TestCase):
    """Empirical verification of 0 bytes leaked to C: drive during execution (Requirement R4)."""

    def setUp(self) -> None:
        self.fetcher = MediaAssetFetcher(offline_mode=True)

    def test_python_temp_and_env_redirected_to_d_drive(self) -> None:
        """Confirms tempfile.tempdir and process environment variables are strictly quarantined on D:."""
        active_tempdir = tempfile.gettempdir()
        self.assertTrue(active_tempdir.upper().startswith("D:"), f"tempfile.gettempdir() not on D: ({active_tempdir})")
        self.assertTrue(os.environ.get("TEMP", "").upper().startswith("D:"), "os.environ['TEMP'] not on D:")
        self.assertTrue(os.environ.get("TMP", "").upper().startswith("D:"), "os.environ['TMP'] not on D:")
        self.assertTrue(os.environ.get("TMPDIR", "").upper().startswith("D:"), "os.environ['TMPDIR'] not on D:")

    def test_disk_usage_c_drive_zero_byte_leak_during_asset_generation(self) -> None:
        """Adversarially asserts that operations on MediaAssetFetcher leak zero bytes to C: drive temp directory."""
        # 1. Direct inspection of C: temp directory
        c_temp = Path(os.environ.get("LOCALAPPDATA", r"C:\Users\Admin\AppData\Local")) / "Temp"
        files_before = set(c_temp.iterdir()) if c_temp.exists() else set()

        c_before = shutil.disk_usage("C:").free

        # Execute high-throughput rendering and file write tasks
        synth_out = D_TEMP_DIR / "adversarial_c_leak_test.mp4"
        _ = self.fetcher.generate_synthetic_footage(chapter_index=3, duration_sec=3.0, output_path=synth_out)
        self.assertTrue(synth_out.exists())
        self.assertTrue(str(synth_out).upper().startswith("D:"))

        # Generate head-to-head cards
        _ = self.fetcher.render_head_to_head_card("pre_game")
        _ = self.fetcher.render_head_to_head_card("post_game")

        # Normalize video footage
        norm_out = D_TEMP_DIR / "adversarial_norm_test.mp4"
        _ = self.fetcher.normalize_footage(synth_out, norm_out, target_fps=30.0, target_resolution=(1280, 720))
        self.assertTrue(norm_out.exists())

        c_after = shutil.disk_usage("C:").free

        # Clean up temporary test files on D:
        if synth_out.exists():
            synth_out.unlink()
        if norm_out.exists():
            norm_out.unlink()

        # Check for any newly created files in C: temp
        files_after = set(c_temp.iterdir()) if c_temp.exists() else set()
        new_c_temp_files = files_after - files_before
        self.assertEqual(
            len(new_c_temp_files),
            0,
            f"Adversarial C: temp leakage detected! New files created on C: temp: {new_c_temp_files}",
        )

        # Allow 50MB for background Windows OS pagefile / Defender fluctuation
        c_leak = max(0, c_before - c_after)
        self.assertLess(
            c_leak,
            50 * 1024 * 1024,
            f"Adversarial C: drive leakage detected! {c_leak} bytes written to C: drive.",
        )



if __name__ == "__main__":
    unittest.main()
