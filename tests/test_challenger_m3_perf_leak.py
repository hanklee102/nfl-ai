"""Empirical Adversarial Test Harness for Milestone 3 (Rendering Performance & Memory Leakage).

Author: challenger_m3_it1_2
Archetype: Empirical Challenger (Critic & Specialist)
Target: src/visual_assets.py (VisualAssetComposer, TurfCanvasRenderer, CinematicAssetsRenderer, etc.)

Adversarial Verification Suite:
  1. test_benchmark_500_frames_across_7_scene_types:
     500 consecutive frames on each of the 7 SceneCue types (>= 60.0 FPS required on CPU).
  2. test_multi_threaded_concurrent_rendering_safety:
     4 concurrent worker threads on single VisualAssetComposer instance (thread safety & race condition check).
  3. test_memory_leakage_and_cache_invariance_steady_state:
     1,000 frames using actual 60-minute Super Bowl LI documentary script (verifies steady-state memory invariance).
  4. test_adversarial_memory_leakage_under_dynamic_scene_variation:
     1,000 frames with continuously varying scene metadata (exposes unbounded cache growth in _title_cache).
"""

from __future__ import annotations

import concurrent.futures
import ctypes
from ctypes import wintypes
import gc
import math
import os
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Tuple
import unittest

import numpy as np

# Ensure workspace root is in path
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.narrative_engine import NFLDocumentaryNarrativeEngine, SceneCue
from src.visual_assets import (
    BroadcastPalette,
    BroadcastScorebugHUD,
    CinematicAssetsRenderer,
    RealtimeWinProbabilityGraph,
    TacticalChalkboardRenderer,
    TurfCanvasRenderer,
    VisualAssetComposer,
)


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def get_os_working_set_bytes() -> int:
    """Retrieve Windows process working set (RSS) memory in bytes."""
    try:
        psapi = ctypes.windll.psapi
        kernel32 = ctypes.windll.kernel32
        GetProcessMemoryInfo = psapi.GetProcessMemoryInfo
        GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
            wintypes.DWORD,
        ]
        GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
        handle = kernel32.GetCurrentProcess()
        if GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize)
    except Exception:
        pass
    return 0


class TestMilestone3PerformanceAndMemoryChallenger(unittest.TestCase):
    """Empirical adversarial stress testing for VisualAssetComposer."""

    def setUp(self):
        self.composer = VisualAssetComposer(width=1920, height=1080)
        self.benchmark_frames = 500

    def _create_7_scene_types(self) -> List[Tuple[str, SceneCue]]:
        """Instantiate 7 distinct SceneCue types covering full visual catalog."""
        scenes = [
            (
                "1_turf_canvas",
                SceneCue(
                    cue_id="cue_perf_turf",
                    chapter_index=1,
                    act_index=1,
                    title="The Stadium Overture",
                    narration_text="Turf background test.",
                    target_start_sec=0.0,
                    target_end_sec=16.67,
                    target_duration_sec=16.67,
                    telemetry={"score": "NE 0 - ATL 0", "down": 1, "distance": 10, "game_clock": "Q1 15:00", "win_prob": 0.50},
                    visual_type="turf_canvas",
                ),
            ),
            (
                "2_tactical_chalkboard",
                SceneCue(
                    cue_id="cue_perf_chalkboard",
                    chapter_index=4,
                    act_index=2,
                    title="The Strip Sack Blitzkrieg",
                    narration_text="All-22 chalkboard tactical scheme.",
                    target_start_sec=720.0,
                    target_end_sec=736.67,
                    target_duration_sec=16.67,
                    telemetry={"score": "NE 3 - ATL 21", "down": 3, "distance": 1, "yardline": "ATL 36", "possession": "ATL", "win_prob": 0.880},
                    visual_type="tactical_chalkboard",
                    visual_meta={"play_concept": "Hightower Strip-Sack Fumble", "focus_player": "Dont'a Hightower"},
                    tactical_meta={"formation": "blitz_strip_sack"},
                ),
            ),
            (
                "3_telestrator_drive_chart",
                SceneCue(
                    cue_id="cue_perf_telestrator",
                    chapter_index=10,
                    act_index=5,
                    title="Edelman Miracle Catch",
                    narration_text="Telestrator tactical breakdown.",
                    target_start_sec=2730.0,
                    target_end_sec=2746.67,
                    target_duration_sec=16.67,
                    telemetry={"score": "NE 20 - ATL 28", "down": 1, "distance": 10, "yardline": "ATL 43", "possession": "NE", "win_prob": 0.620},
                    visual_type="telestrator",
                    visual_meta={"play_concept": "Edelman Shoe-Top Miracle Catch", "focus_player": "Julian Edelman"},
                    tactical_meta={"formation": "edelman_miracle"},
                ),
            ),
            (
                "4_scorebug_hud",
                SceneCue(
                    cue_id="cue_perf_scorebug",
                    chapter_index=6,
                    act_index=3,
                    title="Halftime Deficit Scorebug",
                    narration_text="Scorebug HUD telemetry check.",
                    target_start_sec=1110.0,
                    target_end_sec=1126.67,
                    target_duration_sec=16.67,
                    telemetry={"score": "NE 3 - ATL 28", "down": 2, "distance": 8, "yardline": "NE 45", "possession": "NE", "win_prob": 0.998},
                    visual_type="scorebug_hud",
                ),
            ),
            (
                "5_win_prob_chart",
                SceneCue(
                    cue_id="cue_perf_winprob",
                    chapter_index=7,
                    act_index=4,
                    title="Analytical Win Probability Collapse",
                    narration_text="Fullscreen stage chart tracking the 99.8% collapse.",
                    target_start_sec=1320.0,
                    target_end_sec=1336.67,
                    target_duration_sec=16.67,
                    telemetry={"score": "NE 3 - ATL 28", "down": 3, "distance": 10, "yardline": "ATL 2", "possession": "ATL", "win_prob": 0.998},
                    visual_type="win_prob_chart",
                ),
            ),
            (
                "6_lower_third",
                SceneCue(
                    cue_id="cue_perf_lowerthird",
                    chapter_index=13,
                    act_index=7,
                    title="James White Walk-Off Infocard",
                    narration_text="Player lower-third spotlight card.",
                    target_start_sec=3210.0,
                    target_end_sec=3226.67,
                    target_duration_sec=16.67,
                    telemetry={"score": "NE 34 - ATL 28", "down": 1, "distance": 2, "yardline": "ATL 2", "possession": "NE", "win_prob": 1.00},
                    visual_type="lower_third",
                    visual_meta={"focus_player": "James White"},
                ),
            ),
            (
                "7_title_slate",
                SceneCue(
                    cue_id="cue_perf_titleslate",
                    chapter_index=9,
                    act_index=5,
                    title="Act 5 Chapter Title Card",
                    narration_text="Cinematic title slate card.",
                    target_start_sec=2220.0,
                    target_end_sec=2236.67,
                    target_duration_sec=16.67,
                    telemetry={"score": "NE 12 - ATL 28", "game_clock": "Q4 8:31"},
                    visual_type="title_slate",
                    visual_meta={
                        "act_title": "ACT V: THE FOURTH QUARTER MIRACLE",
                        "chapter_title": "CHAPTER 9: THE HISTORICAL FULCRUM",
                        "subtitle": "Down 12-28 with 8:31 remaining in regulation.",
                    },
                ),
            ),
        ]
        return scenes

    # =========================================================================
    # TASK 1: 500-FRAME RENDERING THROUGHPUT BENCHMARK (>= 60 FPS REQUIREMENT)
    # =========================================================================

    def test_benchmark_500_frames_across_7_scene_types(self):
        """Adversarial Benchmark: 500 consecutive frames on each of the 7 SceneCue types.
        
        Requirement:
          - Each individual SceneCue type must render at >= 60.0 FPS.
          - The aggregate multi-scene composite stream must exceed 60.0 FPS.
        """
        scenes = self._create_7_scene_types()
        results: Dict[str, float] = {}

        print("\n" + "=" * 80)
        print("EMPIRICAL BENCHMARK: 500 CONSECUTIVE FRAMES ACROSS 7 SCENECUE TYPES")
        print("Target: >= 60.0 FPS on CPU for each individual scene type")
        print("=" * 80)

        for label, cue in scenes:
            # 1. Warmup single frame
            _ = self.composer.compose_frame(cue, frame_time_sec=cue.target_start_sec)

            # 2. Benchmark 500 frames
            t0 = time.perf_counter()
            for f in range(self.benchmark_frames):
                t_sec = cue.target_start_sec + f * 0.0333  # ~30fps step
                frame = self.composer.compose_frame(cue, frame_time_sec=t_sec)
                # Verify frame integrity
                if f == 0:
                    self.assertEqual(frame.shape, (1080, 1920, 3))
                    self.assertEqual(frame.dtype, np.uint8)
                    self.assertGreater(float(np.mean(frame)), 5.0, f"Frame was black for {label}")

            dt = time.perf_counter() - t0
            fps = self.benchmark_frames / dt
            ms_frame = (dt / self.benchmark_frames) * 1000.0
            results[label] = fps

            print(f"  [{label.ljust(26)}] {self.benchmark_frames} frames in {dt:.3f}s -> {fps:6.1f} FPS ({ms_frame:5.2f} ms/frame)")
            self.assertGreaterEqual(
                fps, 60.0,
                f"FAILURE: Scene '{label}' rendered at {fps:.1f} FPS, below required 60.0 FPS!"
            )

        # 3. Benchmark sequential 500-frame stream cycling across all 7 types
        t0 = time.perf_counter()
        for f in range(self.benchmark_frames):
            _, cue = scenes[f % len(scenes)]
            t_sec = cue.target_start_sec + (f % 50) * 0.0333
            _ = self.composer.compose_frame(cue, frame_time_sec=t_sec)
        dt_cycle = time.perf_counter() - t0
        fps_cycle = self.benchmark_frames / dt_cycle
        print(f"  [aggregate_7scene_cycling ] {self.benchmark_frames} frames in {dt_cycle:.3f}s -> {fps_cycle:6.1f} FPS ({(dt_cycle/self.benchmark_frames)*1000.0:5.2f} ms/frame)")
        print("=" * 80)

        self.assertGreaterEqual(
            fps_cycle, 60.0,
            f"FAILURE: Aggregate 7-scene cycling stream rendered at {fps_cycle:.1f} FPS, below 60.0 FPS!"
        )

    # =========================================================================
    # TASK 2: MULTI-THREADING SAFETY (4 CONCURRENT THREADS)
    # =========================================================================

    def test_multi_threaded_concurrent_rendering_safety(self):
        """Adversarial Concurrency Test: 4 concurrent threads invoking compose_frame on same instance.
        
        Validates:
          1. Thread-safety: No race condition, deadlock, or exception when mutating/reading caches.
          2. Signal integrity: All output frames from all 4 threads have correct shape and are non-black.
          3. Total rendered frame count equals expected across all worker threads.
        """
        print("\n" + "=" * 80)
        print("EMPIRICAL CONCURRENCY TEST: 4 CONCURRENT WORKER THREADS ON SINGLE INSTANCE")
        print("=" * 80)

        num_threads = 4
        frames_per_thread = 125  # Total 500 frames concurrently
        scenes = self._create_7_scene_types()

        def worker_task(thread_id: int) -> Dict[str, Any]:
            thread_frames = 0
            mean_pixels = []
            for i in range(frames_per_thread):
                cue_idx = (thread_id * 10 + i) % len(scenes)
                _, cue = scenes[cue_idx]
                t_sec = cue.target_start_sec + i * 0.0333

                frame = self.composer.compose_frame(cue, frame_time_sec=t_sec)

                # Strict frame invariants
                if frame.shape != (1080, 1920, 3) or frame.dtype != np.uint8:
                    raise ValueError(f"Thread {thread_id} produced corrupted frame: shape={frame.shape}, dtype={frame.dtype}")
                
                m = float(np.mean(frame))
                if m <= 5.0:
                    raise ValueError(f"Thread {thread_id} produced black frame: mean={m}")
                
                mean_pixels.append(m)
                thread_frames += 1

            return {
                "thread_id": thread_id,
                "frames_rendered": thread_frames,
                "avg_mean_pixel": sum(mean_pixels) / len(mean_pixels),
            }

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [executor.submit(worker_task, tid) for tid in range(num_threads)]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]
        dt = time.perf_counter() - t0

        total_frames = sum(r["frames_rendered"] for r in results)
        effective_concurrent_fps = total_frames / dt

        print(f"  Threads Executed       : {num_threads}")
        print(f"  Total Frames Rendered  : {total_frames}")
        print(f"  Wall Time              : {dt:.3f} s")
        print(f"  Concurrent Throughput  : {effective_concurrent_fps:6.1f} FPS")
        for r in sorted(results, key=lambda x: x["thread_id"]):
            print(f"    - Worker Thread {r['thread_id']}: {r['frames_rendered']} frames, avg pixel mean = {r['avg_mean_pixel']:.2f}")
        print("=" * 80)

        self.assertEqual(total_frames, num_threads * frames_per_thread)
        self.assertGreaterEqual(effective_concurrent_fps, 60.0, "Concurrent rendering throughput should exceed 60 FPS.")

    # =========================================================================
    # TASK 3A: SUSTAINED 1,000-FRAME STEADY-STATE MEMORY INVARIANCE
    # =========================================================================

    def test_memory_leakage_and_cache_invariance_steady_state(self):
        """Verifies steady-state memory invariance across 1,000 frames using full Super Bowl script.
        
        Ensures that during actual production documentary playback, memory remains stable (< 80 MB active heap).
        """
        print("\n" + "=" * 80)
        print("EMPIRICAL TEST: 1,000 FRAMES SUSTAINED DOCUMENTARY PLAYBACK MEMORY INVARIANCE")
        print("=" * 80)

        engine = NFLDocumentaryNarrativeEngine()
        script = engine.build_super_bowl_li_script()
        composer = VisualAssetComposer(width=1920, height=1080)

        gc.collect()
        tracemalloc.start()
        os_mem_start = get_os_working_set_bytes() / (1024 * 1024)

        for f in range(1000):
            sc = script.scenes[f % len(script.scenes)]
            _ = composer.compose_frame(sc, frame_time_sec=float(f) * 0.0333)

        gc.collect()
        current_heap, peak_heap = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        os_mem_end = get_os_working_set_bytes() / (1024 * 1024)
        os_delta = os_mem_end - os_mem_start

        turf_cache_len = len(composer.turf_renderer._cached_turfs)
        title_cache_len = len(composer.cinematic_renderer._title_cache)

        print(f"  OS Working Set Initial : {os_mem_start:7.2f} MB")
        print(f"  OS Working Set Final   : {os_mem_end:7.2f} MB (Delta: {os_delta:+6.2f} MB)")
        print(f"  Tracemalloc Current    : {current_heap / (1024 * 1024):7.2f} MB")
        print(f"  Tracemalloc Peak       : {peak_heap / (1024 * 1024):7.2f} MB")
        print(f"  Turf Cache Size        : {turf_cache_len} (Must be 3)")
        print(f"  Title Cache Size       : {title_cache_len} (Must be <= 10)")
        print("=" * 80)

        self.assertEqual(turf_cache_len, 3)
        self.assertLessEqual(title_cache_len, 10)
        self.assertLess(current_heap / (1024 * 1024), 80.0, "Steady state heap should remain under 80 MB.")

    # =========================================================================
    # TASK 3B: ADVERSARIAL MEMORY STRESS TEST (UNBOUNDED CACHE EXPOSURE)
    # =========================================================================

    def test_adversarial_memory_leakage_under_dynamic_scene_variation(self):
        """Adversarial Memory Test: Render 1,000 frames with continuously varying scene metadata.
        
        Evaluates whether _title_cache or other internal caches have bounded eviction.
        Target:
          - Cache must have an LRU or bounded eviction policy (e.g. <= 32 entries).
          - Heap delta must remain bounded (< 250 MB).
        """
        print("\n" + "=" * 80)
        print("EMPIRICAL ADVERSARIAL STRESS: DYNAMIC SCENE VARIATION & UNBOUNDED CACHE CHECK")
        print("=" * 80)

        gc.collect()
        tracemalloc.start()
        os_mem_start = get_os_working_set_bytes() / (1024 * 1024)

        composer = VisualAssetComposer(width=1920, height=1080)

        num_frames = 1000
        for f in range(num_frames):
            possession = "NE" if (f // 25) % 2 == 0 else "ATL"
            score_ne = min(34, f // 30)
            score_atl = min(28, 28 - (f // 200))
            tension = 0.5 + 0.45 * math.sin(f * 0.02)
            win_prob = max(0.01, min(0.99, 0.5 + 0.48 * math.cos(f * 0.01)))

            v_types = [
                "turf_canvas",
                "tactical_chalkboard",
                "telestrator",
                "scorebug_hud",
                "win_prob_chart",
                "lower_third",
                "title_slate",
            ]
            chosen_vtype = v_types[f % len(v_types)]
            players = ["Tom Brady", "Matt Ryan", "James White", "Julian Edelman", "Dont'a Hightower", "Robert Alford", "Trey Flowers"]
            formations = ["empty_5wide", "blitz_strip_sack", "cover_1_robber", "edelman_miracle", "singleback_stretch", "goal_line_overtime"]

            cue = SceneCue(
                cue_id=f"dyn_cue_{f}",
                chapter_index=(f % 13) + 1,
                act_index=(f % 7) + 1,
                title=f"Dynamic Scene Frame {f}",
                narration_text="Adversarial stress narration.",
                target_start_sec=float(f * 3.6),
                target_end_sec=float((f + 1) * 3.6),
                target_duration_sec=3.6,
                telemetry={
                    "score": f"NE {score_ne} - ATL {score_atl}",
                    "game_clock": f"Q{(f//250)%4 + 1} {15 - (f%15):02d}:00",
                    "down": (f % 4) + 1,
                    "distance": (f % 10) + 1,
                    "yardline": f"{possession} {(f*3)%50 + 1}",
                    "possession": possession,
                    "tension_level": tension,
                    "win_prob": win_prob,
                },
                visual_type=chosen_vtype,
                visual_meta={
                    "focus_player": players[f % len(players)],
                    "act_title": f"ACT {(f % 7) + 1}: THE COLLAPSE & COMEBACK",
                    "chapter_title": f"CHAPTER {(f % 13) + 1}: MOMENTUM SHIFT",
                    "subtitle": f"Timeline marker at frame {f}.",
                },
                tactical_meta={"formation": formations[f % len(formations)]},
            )

            _ = composer.compose_frame(cue, frame_time_sec=float(f) * 0.0333)

        gc.collect()
        current_py_mem, peak_py_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        os_mem_end = get_os_working_set_bytes() / (1024 * 1024)
        os_delta = os_mem_end - os_mem_start

        turf_cache_len = len(composer.turf_renderer._cached_turfs)
        title_cache_len = len(composer.cinematic_renderer._title_cache)
        quote_cache_attr = getattr(composer.cinematic_renderer, "_quote_cache", None)

        print(f"  OS Working Set Initial : {os_mem_start:7.2f} MB")
        print(f"  OS Working Set Final   : {os_mem_end:7.2f} MB (Delta: {os_delta:+6.2f} MB)")
        print(f"  Tracemalloc Current    : {current_py_mem / (1024 * 1024):7.2f} MB")
        print(f"  Tracemalloc Peak       : {peak_py_mem / (1024 * 1024):7.2f} MB")
        print(f"  Turf Cache Size        : {turf_cache_len} (Must be exactly 3)")
        print(f"  Title Cache Size       : {title_cache_len} (Must be bounded, <= 32 recommended)")
        print(f"  Quote Cache Present    : {quote_cache_attr is not None}")
        print("=" * 80)

        self.assertEqual(turf_cache_len, 3, "Turf cache size must remain exactly 3.")
        
        # Bounded cache requirement:
        # A professional broadcast graphics engine must enforce LRU/FIFO bounding on cached frames.
        # An unbounded dictionary where each entry is 6.22 MB causes catastrophic OOM on long renders.
        self.assertLessEqual(
            title_cache_len, 32,
            f"VULNERABILITY CONFIRMED: _title_cache is unbounded! Accumulated {title_cache_len} entries "
            f"({title_cache_len * 6.22:.1f} MB RAM). Must enforce bounded eviction (e.g. maxsize=32)."
        )
        self.assertLess(
            current_py_mem / (1024 * 1024), 250.0,
            f"VULNERABILITY CONFIRMED: Active heap leaked {current_py_mem / (1024 * 1024):.2f} MB after GC!"
        )


if __name__ == "__main__":
    unittest.main()
