import os
import re
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import cv2
import pytest

# Ensure project root is on sys.path
PROJECT_ROOT = Path(r"D:\NFL AI")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.visual_assets import (
    VisualAssetComposer,
    TacticalChalkboardRenderer,
    BroadcastScorebugHUD,
    RealtimeWinProbabilityGraph,
    CinematicAssetsRenderer,
    DriveChartRenderer,
    SceneCue,
    GOLD_THUNDER,
    BroadcastPalette,
    _apply_broadcast_safe_crop,
)
from src.video_composer import VideoComposer


class TestMilestone2Adversarial:
    """Empirical Adversarial Stress Suite for Milestone 2 Remaster."""

    @classmethod
    def setup_class(cls):
        cls.composer = VisualAssetComposer(width=1920, height=1080)
        cls.out_dir = PROJECT_ROOT / "cache" / "test_render_m2"
        cls.out_dir.mkdir(parents=True, exist_ok=True)
        with open(PROJECT_ROOT / "cache" / "scene_mapping_refined.json", "r", encoding="utf-8") as f:
            cls.scene_mapping = json.load(f)

    # -------------------------------------------------------------------------
    # TEST 1: PIXEL INJECTION IN PIP (BUG A STRESS HARNESS)
    # -------------------------------------------------------------------------
    def test_pip_pixel_values_adversarial_injection(self):
        """Injects extreme synthetic FOX scorebugs and watermarks into input frame
        and asserts that 0 mock scorebug pixels survive in the top 12.5% crop or
        under the 38px telemetry header bar."""
        base_frame = np.full((1080, 1920, 3), (25, 30, 35), dtype=np.uint8)

        # 1. Adversarial raw broadcast frame with hostile artifacts:
        # Top 12.5% band = y in [0..135]
        fake_fox_frame = np.full((1080, 1920, 3), (35, 35, 35), dtype=np.uint8)
        # Saturated Red FOX scorebug
        fake_fox_frame[0:90, 150:750] = (0, 0, 255)
        # Saturated Yellow FOX logo
        fake_fox_frame[0:90, 1650:1880] = (0, 255, 255)
        # Pure Neon Green banner covering entire top 12.5% band (y: 0..135)
        fake_fox_frame[0:135, :] = (0, 255, 0)
        # Put red scorebug right at the 12.5% edge (y: 100..134)
        fake_fox_frame[100:135, 200:800] = (0, 0, 255)

        pip_bounds = (1016, 300, 1870, 780)
        x1, y1, x2, y2 = pip_bounds
        pw, ph = x2 - x1, y2 - y1

        # Direct safe-crop oracle test
        cropped_direct = _apply_broadcast_safe_crop(fake_fox_frame, pw, ph, zoom_factor=1.15)
        # In cropped_direct, neon green was in y=0..135 of raw frame (12.5% of 1080 = 135)
        # It must be 100% eliminated by crop_top = int(0.125 * fh) = 135
        green_survivors = np.sum((cropped_direct[:, :, 1] > 240) & (cropped_direct[:, :, 0] < 50) & (cropped_direct[:, :, 2] < 50))
        assert green_survivors == 0, f"Neon green top 12.5% band survived crop: {green_survivors} pixels!"

        # PiP insert test
        pip_res = self.composer._compose_pip_insert(
            base_frame=base_frame.copy(),
            pip_frame=fake_fox_frame,
            bounds=pip_bounds,
            label="ADVERSARIAL STRESS",
            chapter_title="ZERO SCOREBUG LEAK TEST",
        )

        # Header bar is at y1:y1+38, x1:x2
        header_slice = pip_res[y1:y1 + 38, x1:x2]
        
        # Check that 0 mock neon green pixels survive in the entire PiP viewport
        pip_viewport = pip_res[y1:y2, x1:x2]
        green_pip_pixels = np.sum((pip_viewport[:, :, 1] > 240) & (pip_viewport[:, :, 0] < 50) & (pip_viewport[:, :, 2] < 50))
        assert green_pip_pixels == 0, f"Injected green mock scorebug pixels survived in PiP: {green_pip_pixels}"

        # Check that 0 yellow pixels survive in the top header or top 50px
        yellow_header_pixels = np.sum((pip_viewport[:50, :, 1] > 240) & (pip_viewport[:50, :, 2] > 240) & (pip_viewport[:50, :, 0] < 50))
        assert yellow_header_pixels == 0, f"Yellow mock scorebug pixels survived in PiP: {yellow_header_pixels}"

        # Check red pixels in header (only REC dot is allowed, radius=5+7 -> area < 100)
        red_header_pixels = np.sum((header_slice[:, :, 2] > 220) & (header_slice[:, :, 0] < 60) & (header_slice[:, :, 1] < 60))
        assert red_header_pixels < 120, f"Red mock scorebug survived in header: {red_header_pixels} pixels (REC dot is ~78)"

        # Check solid header background sample at (y1+2, x1+60)
        bg_sample = pip_res[y1 + 2, x1 + 60]
        assert abs(int(bg_sample[0]) - 14) <= 6, f"Header bar background not (14, 18, 22), got {bg_sample}"
        assert abs(int(bg_sample[1]) - 18) <= 6, f"Header bar background not (14, 18, 22), got {bg_sample}"
        assert abs(int(bg_sample[2]) - 22) <= 6, f"Header bar background not (14, 18, 22), got {bg_sample}"

        cv2.imwrite(str(self.out_dir / "adversarial_pip_injection_verified.png"), pip_res)

    # -------------------------------------------------------------------------
    # TEST 2: CHALKBOARD BOUNDING BOXES & CLEARANCE (BUG B STRESS HARNESS)
    # -------------------------------------------------------------------------
    def test_chalkboard_bounding_boxes_all_formations(self):
        """Evaluates all 15 authentic formations in both full-canvas and PiP mode,
        measuring exact player and element coordinates and clearance from PiP box (x=1016)."""
        chalkboard_renderer = TacticalChalkboardRenderer(width=1920, height=1080)
        formations = [
            "base_43_cover3", "singleback_stretch", "falcons_12_hooper_td",
            "alford_pick_six", "halftime_adjustments", "coleman_wheel_td",
            "cover_1_robber", "white_short_pass_td", "blitz_strip_sack",
            "two_point_direct_snap", "trey_flowers_sack", "edelman_miracle",
            "amendola_2pt_screen", "empty_5wide", "goal_line_overtime",
        ]

        # Case 2A: Full-canvas dedicated mode (is_pip_mode=False)
        for f_key in formations:
            play = chalkboard_renderer.get_preset_formation(f_key, is_pip_mode=False)
            assert len(play.players) == 22, f"Formation {f_key} does not have exactly 22 players!"
            # Formations with centered balance have los_x in [800, 1100]
            assert play.los_x in (800, 960, 1100), f"Unexpected full canvas LOS for {f_key}: {play.los_x}"

        # Case 2B: PiP mode (is_pip_mode=True)
        # Assert: max element X <= 960 across ALL formations
        for f_key in formations:
            play = chalkboard_renderer.get_preset_formation(f_key, is_pip_mode=True)
            assert len(play.players) == 22, f"PiP formation {f_key} does not have 22 players!"
            assert play.los_x in (450, 540), f"PiP mode LOS not clamped to left deck for {f_key}: {play.los_x}"

            # Check every player node
            for p in play.players:
                assert p.x <= 960, f"Player {p.player_id} in {f_key} X={p.x} > 960"

            # Check player trajectories
            for p in play.players:
                for pt in getattr(p, "trajectory", []) or []:
                    assert pt[0] <= 960, f"Trajectory in {f_key} ({p.player_id}) X={pt[0]} > 960"

            # Check routes
            for r in play.routes:
                for pt in r.waypoints:
                    assert pt[0] <= 960, f"Route in {f_key} ({r.player_id}) X={pt[0]} > 960"

            # Check blitzes
            for b in play.blitzes:
                assert b.start_pos[0] <= 960, f"Blitz start in {f_key} X={b.start_pos[0]} > 960"
                assert b.target[0] <= 960, f"Blitz target in {f_key} X={b.target[0]} > 960"

            # Check ball trajectory
            for pt in getattr(play, "ball_trajectory", []) or []:
                assert pt[0] <= 960, f"Ball trajectory in {f_key} X={pt[0]} > 960"

            # Check impact point
            if play.impact_point:
                assert play.impact_point[0] <= 960, f"Impact point in {f_key} X={play.impact_point[0]} > 960"

        # Dedicated check on Trey Flowers Sack in PiP mode (as specified in handoff)
        flowers_pip = chalkboard_renderer.get_preset_formation("trey_flowers_sack", is_pip_mode=True)
        max_p_x = max(p.x for p in flowers_pip.players)
        clearance_p = 1016 - max_p_x
        assert max_p_x <= 760, f"Flowers sack player node exceeded 760: {max_p_x}"
        assert clearance_p >= 150, f"Flowers sack player clearance < 150px: {clearance_p}px"

        # Render test frame for Trey Flowers Sack in both modes
        canvas_a = np.full((1080, 1920, 3), (28, 45, 32), dtype=np.uint8)
        rendered_full = chalkboard_renderer.render(canvas_a, formation_key="trey_flowers_sack", is_pip_mode=False)
        cv2.imwrite(str(self.out_dir / "adversarial_flowers_full_canvas.png"), rendered_full)

        canvas_b = np.full((1080, 1920, 3), (28, 45, 32), dtype=np.uint8)
        rendered_pip = chalkboard_renderer.render(canvas_b, formation_key="trey_flowers_sack", is_pip_mode=True)
        cv2.imwrite(str(self.out_dir / "adversarial_flowers_pip_mode.png"), rendered_pip)

    # -------------------------------------------------------------------------
    # TEST 3: EDGE-CASE SCENE RENDERS
    # -------------------------------------------------------------------------
    def test_edge_case_scene_renders(self):
        """Renders the required 6 edge-case scenes and asserts dimensional, visual,
        and semantic fidelity without crashes or overlaps."""
        edge_scenes = [
            # 1. Q1 Pre-game: Cold Open
            {
                "cue_id": "act1_ch01_cue001",
                "act": 1, "ch": 1,
                "title": "Cold Open: The 28-3 Abyss",
                "time_sec": 5.0,
                "clock": "Q1 15:00",
                "score": "NE 0 - ATL 0",
                "expected_vtype": "win_prob_chart",
                "expected_form": "base_43_cover3",
            },
            # 2. Ch4 Alford Pick-6: Climax live burst + frozen telestrator
            {
                "cue_id": "act2_ch04_cue014",
                "act": 2, "ch": 4,
                "title": "Robert Alford 82-Yard Pick-Six",
                "time_sec": 1002.0,  # live burst
                "clock": "Q2 2:21",
                "score": "NE 0 - ATL 21",
                "expected_vtype": "climax_live_burst",
                "expected_form": "alford_pick_six",
            },
            {
                "cue_id": "act2_ch04_cue014",
                "act": 2, "ch": 4,
                "title": "Robert Alford 82-Yard Pick-Six",
                "time_sec": 1018.0,  # frozen telestrator breakdown
                "clock": "Q2 2:21",
                "score": "NE 0 - ATL 21",
                "expected_vtype": "climax_live_burst",
                "expected_form": "alford_pick_six",
            },
            # 3. Ch5 Halftime: 21-3 Locker Room Reckoning
            {
                "cue_id": "act3_ch05_cue001",
                "act": 3, "ch": 5,
                "title": "Halftime: The 21-3 Locker Room Reckoning",
                "time_sec": 1115.0,
                "clock": "HALF 0:00",
                "score": "NE 3 - ATL 21",
                "expected_vtype": "tactical_chalkboard",
                "expected_form": "halftime_adjustments",
            },
            # 4A. Ch10 Flowers Sack
            {
                "cue_id": "act5_ch10_cue010",
                "act": 5, "ch": 10,
                "title": "Trey Flowers 12-Yard Drive-Killer Sack",
                "time_sec": 2605.0,
                "clock": "Q4 3:30",
                "score": "NE 20 - ATL 28",
                "expected_vtype": "tactical_chalkboard",
                "expected_form": "trey_flowers_sack",
            },
            # 4B. Ch10 Julio Jones Toe-Tap Catch
            {
                "cue_id": "act5_ch10_cue004",
                "act": 5, "ch": 10,
                "title": "The Impossibility of the Toe-Tap",
                "time_sec": 2520.0,
                "clock": "Q4 4:40",
                "score": "NE 20 - ATL 28",
                "expected_vtype": "climax_live_burst",
                "expected_form": "empty_5wide",
            },
            # 5. Ch12 White Overtime Walk-Off TD
            {
                "cue_id": "act6_ch12_cue011",
                "act": 6, "ch": 12,
                "title": "Incomplete Fade on First Down",
                "time_sec": 3203.0,
                "clock": "OT 11:02",
                "score": "NE 34 - ATL 28",
                "expected_vtype": "tactical_chalkboard",
                "expected_form": "goal_line_overtime",
            },
            # 6. Ch13 93 vs 46 Snap Comparison
            {
                "cue_id": "act7_ch13_cue002",
                "act": 7, "ch": 13,
                "title": "93 Snaps vs 46 Snaps Disparity",
                "time_sec": 3350.0,
                "clock": "FINAL",
                "score": "NE 34 - ATL 28",
                "expected_vtype": "historical_chart",
                "expected_form": "base_43_cover3",
            },
        ]

        for s_idx, item in enumerate(edge_scenes):
            sc_start = item["time_sec"] - 2.0
            sc = SceneCue(
                cue_id=item["cue_id"],
                chapter_index=item["ch"],
                act_index=item["act"],
                title=item["title"],
                narration_text="Dưới áp lực nghẹt thở, Tom Brady và hàng công Patriots kiên cường thực hiện điều không tưởng.",
                target_start_sec=sc_start,
                target_end_sec=sc_start + 20.0,
                target_duration_sec=20.0,
                telemetry={"score": item["score"], "clock": item["clock"], "down": 3, "distance": 10},
                visual_type=item["expected_vtype"],
            )

            # Test formation resolution
            resolved_form = self.composer.determine_formation(sc)
            assert resolved_form == item["expected_form"], f"Formation mismatch for {item['cue_id']}: got {resolved_form}, expected {item['expected_form']}"
            if item["ch"] == 1:
                assert resolved_form != "empty_5wide", f"CRITICAL: Q1 scene resolved to empty_5wide!"

            frame = self.composer.compose_frame(sc, frame_time_sec=item["time_sec"])
            assert frame is not None, f"Frame was None for {item['cue_id']}"
            assert frame.shape == (1080, 1920, 3), f"Frame shape mismatch: {frame.shape}"
            assert frame.dtype == np.uint8, f"Frame dtype mismatch: {frame.dtype}"

            # Verify no black frames
            mean_val = np.mean(frame)
            assert mean_val > 10.0, f"Frame appears black / empty: mean luminance = {mean_val}"

            out_name = f"edge_scene_{s_idx:02d}_{item['cue_id']}.png"
            cv2.imwrite(str(self.out_dir / out_name), frame)

    # -------------------------------------------------------------------------
    # TEST 4: FOOTAGE MATH ACROSS ALL 198 SCENES
    # -------------------------------------------------------------------------
    def test_footage_math_198_scenes(self):
        """Calculates total live motion footage across all 198 scenes and verifies
        strict adherence to the <= 540.0s (15.0%) monetization cap."""
        assert len(self.scene_mapping) == 198, f"Expected 198 scenes, got {len(self.scene_mapping)}"

        total_live_sec = 0.0
        burst_durations = []
        climax_count = 0
        non_climax_live_count = 0

        for item in self.scene_mapping:
            vtype = item.get("visual_type", "")
            raw_dur = item.get("live_footage_dur", "0.0s")
            m = re.search(r"([\d\.]+)s", str(raw_dur))
            dur = float(m.group(1)) if m else 0.0

            if vtype == "climax_live_burst":
                climax_count += 1
                total_live_sec += dur
                burst_durations.append(dur)
                assert 4.0 <= dur <= 6.5, f"Burst duration {dur}s outside valid range [4.0, 6.5] for {item.get('scene_id')}"
            else:
                if dur > 0.0:
                    non_climax_live_count += 1

        live_pct = (total_live_sec / 3600.0) * 100.0
        print(f"Footage calculation: {climax_count} climax scenes, {total_live_sec:.1f}s total ({live_pct:.2f}%)")

        assert climax_count == 34, f"Expected 34 climax scenes, got {climax_count}"
        assert non_climax_live_count == 0, f"Found {non_climax_live_count} non-climax scenes with live footage!"
        assert total_live_sec <= 540.0, f"Total live motion {total_live_sec:.1f}s exceeds 540.0s (15.0%)!"
        assert abs(total_live_sec - 173.0) < 5.0, f"Total live motion deviates from 173.0s target: {total_live_sec:.1f}s"

    # -------------------------------------------------------------------------
    # TEST 5: AUDIO IMMUTABILITY & HASH INTEGRITY
    # -------------------------------------------------------------------------
    def test_audio_immutability(self):
        """Verifies that master_voice_bed.mp3 and cache/tts files remain bit-exact
        and were neither modified nor re-encoded during Milestone 2."""
        master_voice = PROJECT_ROOT / "cache" / "video_chunks" / "audio" / "master_voice_bed.mp3"
        assert master_voice.exists(), "master_voice_bed.mp3 is missing!"
        mvb_size = master_voice.stat().st_size
        assert mvb_size == 86401772, f"master_voice_bed.mp3 size changed! Expected 86401772, got {mvb_size}"

        # SHA-256 check
        h = hashlib.sha256(master_voice.read_bytes()).hexdigest()
        assert h == "9b899d1d6180d2d8c84603475ce4254d19dc90877eab391f75ce8495d54a2fc9", f"master_voice_bed.mp3 hash changed: {h}"

        tts_dir = PROJECT_ROOT / "cache" / "tts"
        assert tts_dir.exists(), "cache/tts directory missing!"
        audio_files = [f for f in tts_dir.glob("*.*") if f.suffix in (".wav", ".mp3")]
        assert len(audio_files) == 199, f"Expected 199 audio files in cache/tts, found {len(audio_files)}"

        total_tts_size = sum(f.stat().st_size for f in audio_files)
        assert total_tts_size == 71570420, f"cache/tts total size changed! Expected 71570420, got {total_tts_size}"

        manifest = tts_dir / "manifest.json"
        assert manifest.exists(), "manifest.json is missing!"
        assert manifest.stat().st_size == 124830, f"manifest.json size changed: {manifest.stat().st_size}"

    # -------------------------------------------------------------------------
    # TEST 6: ROCK-STEADY UI (ZERO OUTER WARPAFFINE JITTER)
    # -------------------------------------------------------------------------
    def test_rock_steady_ui_video_composer(self):
        """Asserts that VideoComposer has eliminated outer warpAffine jitter,
        ensuring scorebug HUD and broadcast borders are stationary."""
        vc = VideoComposer()
        import inspect
        src = inspect.getsource(vc.render_chapter_chunk)
        assert "warpAffine" not in src, "CRITICAL FLAW: Outer warpAffine found in VideoComposer.render_chapter_chunk!"

        # Render 2 consecutive frames of the same scene with 0.5s time difference
        sc = SceneCue(
            cue_id="act1_ch01_cue002",
            chapter_index=1,
            act_index=1,
            title="Belichick Pre-Game Philosophy",
            narration_text="Kỷ luật và kiên nhẫn là chìa khóa dẫn tới chiến thắng.",
            target_start_sec=20.0,
            target_end_sec=40.0,
            target_duration_sec=20.0,
            telemetry={"score": "NE 0 - ATL 0", "clock": "Q1 15:00"},
            visual_type="quote_slate",
        )

        f1 = self.composer.compose_frame(sc, frame_time_sec=22.0)
        f2 = self.composer.compose_frame(sc, frame_time_sec=22.5)

        # In quote_slate, check border corner pixels (0..10, 0..10)
        corner1 = f1[:10, :10]
        corner2 = f2[:10, :10]
        mse_corner = np.mean((corner1.astype(np.float32) - corner2.astype(np.float32)) ** 2)
        assert mse_corner == 0.0, f"Outer border is moving / jittering! MSE = {mse_corner}"


if __name__ == "__main__":
    pytest.main(["-v", __file__])
