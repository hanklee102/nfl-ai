"""Empirical Adversarial Stress Test & Dynamic Verification for Milestone 4.

Author: challenger_m4_v2_1 (4-Phase Animation Dynamics & Performance FPS Challenger)
Mission:
  1. Verify smooth continuous movement of 22 players and football across smoothstep curves without teleportation jumps.
  2. Stress test modulo 10.0s timeline cycling at extreme timestamps (t=10s, 20s, 100s, 3600s, negative offsets, NaNs).
  3. Verify exactly 22 players across all 5 schemes (plus 2 baseline presets).
  4. Benchmark empirical rendering throughput:
     - VisualAssetComposer.compose_frame (must be >= 60 FPS)
     - DriveChartRenderer (>150 FPS)
     - BroadcastSubtitleRenderer (>150 FPS)
"""

from __future__ import annotations

import gc
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple
import unittest

import cv2
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.narrative_engine import SceneCue
from src.visual_assets import (
    BroadcastPalette,
    BroadcastScorebugHUD,
    BroadcastSubtitleRenderer,
    CinematicAssetsRenderer,
    DriveChartRenderer,
    FastFootageStream,
    FormationPlay,
    PlayerNode,
    RealtimeWinProbabilityGraph,
    TacticalChalkboardRenderer,
    TurfCanvasRenderer,
    VisualAssetComposer,
)


class TestAdversarialDynamicsContinuity(unittest.TestCase):
    """Stress Test 1: Verify smooth continuous movement without teleportation jumps."""

    SCHEMES = [
        "blitz_strip_sack",
        "trey_flowers_sack",
        "singleback_stretch",
        "edelman_miracle",
        "goal_line_overtime",
        "cover_1_robber",
        "empty_5wide",
    ]

    def setUp(self):
        self.chalkboard = TacticalChalkboardRenderer(width=1920, height=1080)

    def _get_player_position(self, p: PlayerNode, tau: float) -> Tuple[int, int]:
        """Calculates exact player position at normalized cycle tau [0.0, 1.0]."""
        if tau < 0.45:
            e_move = 0.0
        elif tau < 0.80:
            p_play = max(0.0, min(1.0, (tau - 0.45) / 0.35))
            e_move = 3.0 * (p_play ** 2) - 2.0 * (p_play ** 3)
        else:
            e_move = 1.0

        if p.trajectory and len(p.trajectory) > 1 and e_move > 0.0:
            return self.chalkboard._interpolate_polyline(p.trajectory, e_move)
        return (p.x, p.y)

    def _get_ball_position(self, play: FormationPlay, tau: float) -> Tuple[int, int]:
        """Calculates exact football position at normalized cycle tau [0.0, 1.0]."""
        if not play.ball_trajectory:
            return (0, 0)
        if tau < 0.45:
            return play.ball_trajectory[0]
        elif tau < 0.80:
            p_play = max(0.0, min(1.0, (tau - 0.45) / 0.35))
            e_move = 3.0 * (p_play ** 2) - 2.0 * (p_play ** 3)
            return self.chalkboard._interpolate_polyline(play.ball_trajectory, e_move)
        else:
            return play.ball_trajectory[-1]

    def test_smooth_continuous_movement_no_teleportation(self):
        """Displacement between consecutive frames at dt=0.0333s within a play cycle must be smooth."""
        dt = 0.03333333333333333  # 30 FPS step
        # Evaluate 298 consecutive frame steps within a 10.0s play cycle (0.0s to 9.933s)
        n_steps = int(9.933 / dt)

        # In 1080p, max sprint is Freeman (37-yd run, ~530 px in 3.5s -> ~12 px/frame).
        # Any genuine teleportation bug would cause sudden multi-dozen or hundreds pixel jumps.
        MAX_ALLOWED_PLAYER_DISPLACEMENT_PER_FRAME = 15.0  # px/frame
        MAX_ALLOWED_BALL_DISPLACEMENT_PER_FRAME = 20.0    # px/frame

        for scheme_key in self.SCHEMES:
            play = self.chalkboard.get_preset_formation(scheme_key)
            self.assertEqual(len(play.players), 22, f"Scheme {scheme_key} does not have 22 players!")

            prev_player_positions = {p.player_id: self._get_player_position(p, 0.0) for p in play.players}
            prev_ball_pos = self._get_ball_position(play, 0.0)

            max_observed_player_jump = 0.0
            max_jumping_player = None
            max_observed_ball_jump = 0.0

            for step in range(1, n_steps + 1):
                t = step * dt
                tau = (t % 10.0) / 10.0

                # Check all 22 players
                for p in play.players:
                    curr_pos = self._get_player_position(p, tau)
                    prev_pos = prev_player_positions[p.player_id]
                    dist = math.hypot(curr_pos[0] - prev_pos[0], curr_pos[1] - prev_pos[1])

                    if dist > max_observed_player_jump:
                        max_observed_player_jump = dist
                        max_jumping_player = (p.player_id, p.player_name, t, dist)

                    self.assertLessEqual(
                        dist,
                        MAX_ALLOWED_PLAYER_DISPLACEMENT_PER_FRAME,
                        f"Discontinuous teleportation detected in {scheme_key} for {p.player_id} ({p.player_name}) "
                        f"at t={t:.3f}s (tau={tau:.3f}): jump={dist:.2f}px > limit={MAX_ALLOWED_PLAYER_DISPLACEMENT_PER_FRAME}px!",
                    )
                    prev_player_positions[p.player_id] = curr_pos

                # Check football
                if play.ball_trajectory:
                    curr_ball_pos = self._get_ball_position(play, tau)
                    ball_dist = math.hypot(curr_ball_pos[0] - prev_ball_pos[0], curr_ball_pos[1] - prev_ball_pos[1])
                    if ball_dist > max_observed_ball_jump:
                        max_observed_ball_jump = ball_dist

                    self.assertLessEqual(
                        ball_dist,
                        MAX_ALLOWED_BALL_DISPLACEMENT_PER_FRAME,
                        f"Discontinuous ball teleportation in {scheme_key} at t={t:.3f}s: "
                        f"jump={ball_dist:.2f}px > limit={MAX_ALLOWED_BALL_DISPLACEMENT_PER_FRAME}px!",
                    )
                    prev_ball_pos = curr_ball_pos

            # Verify that moving players actually exhibited positive displacement
            players_with_traj = [p for p in play.players if p.trajectory and len(p.trajectory) > 1]
            if players_with_traj:
                self.assertGreater(
                    max_observed_player_jump,
                    0.5,
                    f"Scheme {scheme_key} has trajectory players, but max player displacement was only {max_observed_player_jump:.3f}px!",
                )

    def test_phase_boundary_continuity(self):
        """Positions must be continuous across phase boundaries: t=2.0s, 4.5s, 8.0s."""
        eps = 1e-6
        # Integer pixel discretization threshold is 2.0 px (sqrt(1^2 + 1^2) = 1.414 px due to int() floor truncation)
        RASTER_PIXEL_TOLERANCE = 2.0

        for scheme_key in self.SCHEMES:
            play = self.chalkboard.get_preset_formation(scheme_key)

            # Check boundary t=2.0s (tau = 0.20)
            tau_before = 0.20 - eps
            tau_after = 0.20 + eps
            for p in play.players:
                pos1 = self._get_player_position(p, tau_before)
                pos2 = self._get_player_position(p, tau_after)
                self.assertEqual(pos1, pos2, f"Discontinuity at t=2.0s boundary for {p.player_id} in {scheme_key}!")

            # Check boundary t=4.5s (tau = 0.45)
            tau_before = 0.45 - eps
            tau_after = 0.45 + eps
            for p in play.players:
                pos1 = self._get_player_position(p, tau_before)
                pos2 = self._get_player_position(p, tau_after)
                dist = math.hypot(pos2[0] - pos1[0], pos2[1] - pos1[1])
                self.assertLessEqual(
                    dist,
                    RASTER_PIXEL_TOLERANCE,
                    f"Discontinuity at t=4.5s boundary for {p.player_id} in {scheme_key}: dist={dist:.2f}px!",
                )

            # Check boundary t=8.0s (tau = 0.80)
            tau_before = 0.80 - eps
            tau_after = 0.80 + eps
            for p in play.players:
                pos1 = self._get_player_position(p, tau_before)
                pos2 = self._get_player_position(p, tau_after)
                dist = math.hypot(pos2[0] - pos1[0], pos2[1] - pos1[1])
                self.assertLessEqual(
                    dist,
                    RASTER_PIXEL_TOLERANCE,
                    f"Discontinuity at t=8.0s boundary for {p.player_id} in {scheme_key}: dist={dist:.2f}px!",
                )


class TestAdversarialTimelineModuloCycling(unittest.TestCase):
    """Stress Test 2: Stress test modulo 10.0s timeline cycling at extreme timestamps."""

    def setUp(self):
        self.chalkboard = TacticalChalkboardRenderer(width=1920, height=1080)
        self.composer = VisualAssetComposer(width=1920, height=1080)
        self.scene = SceneCue(
            cue_id="act5_ch10_cue042_strip_sack",
            chapter_index=10,
            act_index=5,
            title="Dont'a Hightower B-Gap Strip-Sack Fumble",
            narration_text="Dont'a Hightower lao thẳng qua khe B, đánh bật quả bóng khỏi tay Matt Ryan! New England giành lại quyền kiểm soát bóng!",
            target_start_sec=2450.0,
            target_end_sec=2465.0,
            target_duration_sec=15.0,
            telemetry={"score": "NE 12 - ATL 28", "clock": "Q4 8:31", "down": 3, "distance": 1, "possession": "ATL"},
            visual_type="tactical_chalkboard",
            tactical_meta={"formation": "blitz_strip_sack", "is_sack": True, "is_fumble": True, "is_turnover": True},
            visual_meta={"focus_player": "Dont'a Hightower", "highlight": "Hightower Strip Sack"},
        )

    def test_extreme_timestamps_no_exceptions(self):
        """Chalkboard and compose_frame must cleanly handle extreme timestamps."""
        extreme_timestamps = [
            0.0,
            10.0,
            20.0,
            30.0,
            100.0,
            3600.0,
            7200.0,
            86400.0,
            1e6,
            -0.001,
            -0.033,
            -1.0,
            -10.0,
            -3600.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            None,
        ]

        base_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        for t in extreme_timestamps:
            with self.subTest(timestamp=t):
                # 1. Chalkboard render
                try:
                    out_cb = self.chalkboard.render(
                        base_frame.copy(),
                        formation_key="blitz_strip_sack",
                        frame_time_sec=t if isinstance(t, (int, float)) and not math.isnan(t) else 0.0,
                    )
                    self.assertEqual(out_cb.shape, (1080, 1920, 3))
                    self.assertEqual(out_cb.dtype, np.uint8)
                    self.assertFalse(np.isnan(out_cb).any())
                except Exception as exc:
                    self.fail(f"TacticalChalkboardRenderer crashed on timestamp t={t}: {exc}")

                # 2. Master compose_frame
                try:
                    out_comp = self.composer.compose_frame(self.scene, frame_time_sec=t if t is not None else 0.0)
                    self.assertEqual(out_comp.shape, (1080, 1920, 3))
                    self.assertEqual(out_comp.dtype, np.uint8)
                    self.assertFalse(np.isnan(out_comp).any())
                    self.assertGreater(out_comp.mean(), 5.0, f"compose_frame produced black screen at t={t}!")
                except Exception as exc:
                    self.fail(f"VisualAssetComposer.compose_frame crashed on timestamp t={t}: {exc}")

    def test_boundary_modulo_transition_stability(self):
        """Micro-step transition across boundary t=9.90 -> 10.10 must be rock-solid."""
        base_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        boundary_steps = np.linspace(9.90, 10.10, 41)  # step = 0.005s

        for t in boundary_steps:
            out = self.chalkboard.render(base_frame.copy(), formation_key="trey_flowers_sack", frame_time_sec=t)
            self.assertEqual(out.shape, (1080, 1920, 3))
            self.assertEqual(out.dtype, np.uint8)
            self.assertFalse(np.isnan(out).any())


class TestAdversarialPlayerCountAll5Schemes(unittest.TestCase):
    """Stress Test 3: Exhaustively verify exactly 22 players and team balance across all schemes."""

    SCHEMES = [
        ("blitz_strip_sack", "ATL", "NE", "LB_54"),
        ("trey_flowers_sack", "ATL", "NE", "DL_98"),
        ("singleback_stretch", "ATL", "NE", "RB_24"),
        ("edelman_miracle", "NE", "ATL", "WR_11"),
        ("goal_line_overtime", "NE", "ATL", "RB_28"),
        ("cover_1_robber", "ATL", "NE", "WR_11"),
        ("empty_5wide", "NE", "ATL", "QB_12"),
    ]

    def setUp(self):
        self.chalkboard = TacticalChalkboardRenderer(width=1920, height=1080)

    def test_all_schemes_have_exactly_22_players(self):
        """Every tactical scheme MUST have exactly 22 players: 11 offense and 11 defense."""
        for scheme_key, expected_off_team, expected_def_team, expected_focus_id in self.SCHEMES:
            with self.subTest(scheme=scheme_key):
                play = self.chalkboard.get_preset_formation(scheme_key)

                # Total count
                self.assertEqual(
                    len(play.players),
                    22,
                    f"Scheme '{scheme_key}' has {len(play.players)} players (expected exactly 22)!",
                )

                # Offense / Defense division
                offense_players = [p for p in play.players if p.role == "offense"]
                defense_players = [p for p in play.players if p.role == "defense"]

                self.assertEqual(
                    len(offense_players),
                    11,
                    f"Scheme '{scheme_key}' has {len(offense_players)} offense players (expected 11)!",
                )
                self.assertEqual(
                    len(defense_players),
                    11,
                    f"Scheme '{scheme_key}' has {len(defense_players)} defense players (expected 11)!",
                )

                # Team assignment checks
                for p in offense_players:
                    self.assertEqual(p.team, expected_off_team, f"Offense player {p.player_id} has wrong team in {scheme_key}")
                for p in defense_players:
                    self.assertEqual(p.team, expected_def_team, f"Defense player {p.player_id} has wrong team in {scheme_key}")

                # Unique player IDs within scheme
                player_ids = [p.player_id for p in play.players]
                self.assertEqual(len(player_ids), len(set(player_ids)), f"Duplicate player_ids in {scheme_key}!")

                # Focus player must exist
                self.assertIn(
                    expected_focus_id,
                    player_ids,
                    f"Expected focus player {expected_focus_id} missing from scheme {scheme_key}!",
                )

                # Ball trajectory must be valid if present
                if play.ball_trajectory:
                    self.assertGreaterEqual(len(play.ball_trajectory), 2)
                    for pt in play.ball_trajectory:
                        self.assertEqual(len(pt), 2)
                        self.assertTrue(0 <= pt[0] <= 1920, f"Ball x {pt[0]} out of canvas in {scheme_key}")
                        self.assertTrue(0 <= pt[1] <= 1080, f"Ball y {pt[1]} out of canvas in {scheme_key}")


class TestAdversarialRenderingThroughputBenchmarks(unittest.TestCase):
    """Stress Test 4: Rigorous empirical FPS throughput benchmarks."""

    def setUp(self):
        self.composer = VisualAssetComposer(width=1920, height=1080)
        self.drive_chart = DriveChartRenderer(width=1920, height=1080)
        self.subtitle = BroadcastSubtitleRenderer(width=1920, height=1080)
        self.scene = SceneCue(
            cue_id="act5_ch10_cue042_strip_sack",
            chapter_index=10,
            act_index=5,
            title="Dont'a Hightower B-Gap Strip-Sack Fumble",
            narration_text="Dont'a Hightower lao thẳng qua khe B, đánh bật quả bóng khỏi tay Matt Ryan! New England giành lại quyền kiểm soát bóng!",
            target_start_sec=2450.0,
            target_end_sec=2465.0,
            target_duration_sec=15.0,
            telemetry={"score": "NE 12 - ATL 28", "clock": "Q4 8:31", "down": 3, "distance": 1, "possession": "ATL"},
            visual_type="tactical_chalkboard",
            tactical_meta={"formation": "blitz_strip_sack", "is_sack": True, "is_fumble": True, "is_turnover": True},
            visual_meta={"focus_player": "Dont'a Hightower", "highlight": "Hightower Strip Sack"},
        )
        self.base_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    def test_benchmark_compose_frame_throughput(self):
        """compose_frame must exceed >= 60.0 FPS under realistic 7-layer tactical chalkboard."""
        # Warmup
        for i in range(10):
            _ = self.composer.compose_frame(self.scene, frame_time_sec=2450.0 + i * 0.033)

        n_frames = 150
        durations = []
        start_t = time.perf_counter()

        for i in range(n_frames):
            f_start = time.perf_counter()
            _ = self.composer.compose_frame(self.scene, frame_time_sec=2450.0 + (i % 300) * 0.033)
            f_end = time.perf_counter()
            durations.append(f_end - f_start)

        total_elapsed = time.perf_counter() - start_t
        fps = n_frames / total_elapsed
        mean_ms = (total_elapsed / n_frames) * 1000.0
        p95_ms = np.percentile(durations, 95) * 1000.0

        print(f"\n[BENCHMARK] VisualAssetComposer.compose_frame: {fps:.2f} FPS (mean: {mean_ms:.2f} ms, P95: {p95_ms:.2f} ms)")
        self.assertGreaterEqual(
            fps,
            60.0,
            f"compose_frame throughput {fps:.2f} FPS failed requirement of >= 60.0 FPS!",
        )

    def test_benchmark_drive_chart_renderer_throughput(self):
        """DriveChartRenderer must exceed > 150.0 FPS."""
        drive_data = {
            "plays": 10,
            "yards": 91,
            "time_of_possession": "3:14",
            "start_yardline": "NE 9",
            "end_yardline": "ATL Endzone",
            "result": "Touchdown",
            "possession": "NE",
        }
        telemetry = {"score": "NE 28 - ATL 28", "clock": "Q4 0:57", "possession": "NE"}

        # Warmup
        for _ in range(20):
            _ = self.drive_chart.render(self.base_frame.copy(), drive_data, telemetry, progress=0.8)

        n_frames = 250
        durations = []
        start_t = time.perf_counter()

        for i in range(n_frames):
            prog = (i % 100) / 100.0
            f_start = time.perf_counter()
            _ = self.drive_chart.render(self.base_frame.copy(), drive_data, telemetry, progress=prog)
            f_end = time.perf_counter()
            durations.append(f_end - f_start)

        total_elapsed = time.perf_counter() - start_t
        fps = n_frames / total_elapsed
        mean_ms = (total_elapsed / n_frames) * 1000.0
        p95_ms = np.percentile(durations, 95) * 1000.0

        print(f"\n[BENCHMARK] DriveChartRenderer.render: {fps:.2f} FPS (mean: {mean_ms:.2f} ms, P95: {p95_ms:.2f} ms)")
        self.assertGreater(
            fps,
            150.0,
            f"DriveChartRenderer throughput {fps:.2f} FPS failed requirement of > 150.0 FPS!",
        )

    def test_benchmark_broadcast_subtitle_renderer_throughput(self):
        """BroadcastSubtitleRenderer must exceed > 150.0 FPS."""
        # Warmup
        for i in range(20):
            _ = self.subtitle.render(self.base_frame.copy(), self.scene, frame_time_sec=2450.0 + i * 0.1)

        n_frames = 500
        durations = []
        start_t = time.perf_counter()

        for i in range(n_frames):
            t_sec = 2450.0 + (i % 150) * 0.1
            f_start = time.perf_counter()
            _ = self.subtitle.render(self.base_frame.copy(), self.scene, frame_time_sec=t_sec)
            f_end = time.perf_counter()
            durations.append(f_end - f_start)

        total_elapsed = time.perf_counter() - start_t
        fps = n_frames / total_elapsed
        mean_ms = (total_elapsed / n_frames) * 1000.0
        p95_ms = np.percentile(durations, 95) * 1000.0

        print(f"\n[BENCHMARK] BroadcastSubtitleRenderer.render: {fps:.2f} FPS (mean: {mean_ms:.2f} ms, P95: {p95_ms:.2f} ms)")
        self.assertGreater(
            fps,
            150.0,
            f"BroadcastSubtitleRenderer throughput {fps:.2f} FPS failed requirement of > 150.0 FPS!",
        )


if __name__ == "__main__":
    unittest.main()
