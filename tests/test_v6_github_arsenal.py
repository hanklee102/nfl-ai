"""V6 Open-Source GitHub Arsenal & Regression Guardrail Suite (Phase 7).

Verifies all 16 vendored/cloned SOTA sports broadcast repositories on D:\\ with 0 bytes on C:\\,
active CUDA on RTX 3050, nflreadpy Super Bowl LI PBP telemetry, PnLCalib Hough yard-line H(t),
CPJKU/beat_this + whisperX rhythm/word alignment, 5-mood BGM resolution, Blumlein true-stereo L!=R
preservation, Practical-RIFE/DIS optical-flow slow-motion (zero addWeighted ghosting),
UniVTG clip_start_sec fidelity, zero-frozen All-22 chalkboard motion, 6/6 Remotion 3D plates,
OpenTimelineIO unbaked multi-track NLE export (.otio/.srt/.ass), and >= 60 FPS composition.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import shutil
import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

# ---------------------------------------------------------------------------
# Strict D:\ containment before importing pipeline modules
# ---------------------------------------------------------------------------
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
TEST_TMP_DIR = WORKSPACE_ROOT / "test_tmp"
TEST_TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TEMP", str(TEST_TMP_DIR))
os.environ.setdefault("TMP", str(TEST_TMP_DIR))
os.environ.setdefault("TMPDIR", str(TEST_TMP_DIR))
os.environ.setdefault("HF_HOME", str(WORKSPACE_ROOT / "cache" / "hf"))
os.environ.setdefault("TORCH_HOME", str(WORKSPACE_ROOT / "cache" / "torch"))
os.environ.setdefault("NFLREADPY_CACHE_DIR", str(WORKSPACE_ROOT / "cache" / "nflverse"))
os.environ.setdefault("SAM2_BUILD_CUDA", "0")

for _p in (str(WORKSPACE_ROOT / "vendor_pkgs"), str(WORKSPACE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


ALL_15_CHALKBOARD_PRESETS = (
    "blitz_strip_sack",
    "trey_flowers_sack",
    "singleback_stretch",
    "edelman_miracle",
    "goal_line_overtime",
    "cover_1_robber",
    "base_43_cover3",
    "falcons_12_hooper_td",
    "alford_pick_six",
    "halftime_adjustments",
    "coleman_wheel_td",
    "white_short_pass_td",
    "two_point_direct_snap",
    "amendola_2pt_screen",
    "empty_5wide",
)

ALL_6_REMOTION_PLATES = (
    "head_to_head_pre_game",
    "head_to_head_in_game",
    "head_to_head_post_game",
    "win_prob_miracle_998",
    "historical_autopsy_93snaps",
    "player_spotlight_loop",
)


class TestV6ArsenalAndContainment(unittest.TestCase):
    """Verify all 16 open-source tools live on D:\\ with active CUDA and zero C:\\ leaks."""

    def test_manifest_and_16_arsenal_verified(self):
        from tools.install_sports_arsenal import MANIFEST_PATH, VENDOR_PKGS_DIR, audit_c_drive_containment

        self.assertTrue(MANIFEST_PATH.is_file(), f"Missing arsenal manifest: {MANIFEST_PATH}")
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertTrue(manifest.get("all_verified"), f"Arsenal errors: {manifest.get('errors')}")
        self.assertEqual(manifest.get("arsenal_count"), 16)
        self.assertEqual(len(manifest.get("packages", [])), 16)
        self.assertTrue(manifest.get("cuda_available"))

        for entry in manifest["packages"]:
            self.assertEqual(entry["status"], "PASS", f"Package failed: {entry}")
            self.assertTrue(entry["verified_on_d_drive"])
            self.assertTrue(str(entry["disk_path"]).upper().startswith("D:\\"))

        audit = audit_c_drive_containment()
        self.assertTrue(audit["c_drive_clean"], f"C: containment violation: {audit}")
        self.assertEqual(audit["c_drive_bytes_written"], 0)
        for forbidden in ("torch", "torchvision", "torchaudio", "cv2", "scipy", "numpy", "PIL"):
            self.assertFalse((VENDOR_PKGS_DIR / forbidden).exists(), f"Heavy ABI duplicate: {forbidden}")

    def test_new_10_github_repos_isolated_imports_and_cuda(self):
        import torch
        from tools.install_sports_arsenal import (
            MMAUDIO_REPO_DIR,
            PNLCALIB_REPO_DIR,
            PRACTICAL_RIFE_REPO_DIR,
            UNIVTG_REPO_DIR,
            _import_in_isolated_repo,
        )

        self.assertTrue(torch.cuda.is_available(), "CUDA must remain active alongside V6 arsenal")

        for mod_name in ("nflreadpy", "polars", "opentimelineio", "beat_this.inference", "sam2.build_sam"):
            mod = __import__(mod_name, fromlist=["*"])
            mod_path = str(Path(mod.__file__).resolve())
            self.assertTrue(mod_path.upper().startswith("D:\\"), f"{mod_name} resolved outside D:\\: {mod_path}")

        from whisperx import alignment, audio, schema  # noqa: F401
        from audio_separator.separator import Separator  # noqa: F401
        import faster_whisper  # noqa: F401

        self.assertTrue(hasattr(alignment, "load_align_model"))
        self.assertTrue(Separator is not None)

        rife_warp = _import_in_isolated_repo(PRACTICAL_RIFE_REPO_DIR, "model.warplayer")
        self.assertTrue(hasattr(rife_warp, "warp"))
        pnl = _import_in_isolated_repo(PNLCALIB_REPO_DIR, "utils.utils_calib")
        self.assertTrue(pnl is not None)
        univtg = _import_in_isolated_repo(UNIVTG_REPO_DIR, "utils.span_utils")
        self.assertTrue(univtg is not None)
        mmaudio = _import_in_isolated_repo(MMAUDIO_REPO_DIR, "mmaudio.model.sequence_config")
        self.assertTrue(mmaudio is not None)


class TestV6FootballIQAndHomography(unittest.TestCase):
    """Verify nflreadpy Super Bowl LI PBP telemetry, PnLCalib Hough H(t) & Beat-2 foot locks."""

    def test_nfl_pbp_intelligence_cached_sb51(self):
        from src.nfl_pbp_intelligence import (
            CUE_TO_PBP_INDEX_PATH,
            SB51_GAME_ID,
            SB51_PBP_CACHE_PATH,
            get_cue_pbp_context,
        )

        self.assertTrue(SB51_PBP_CACHE_PATH.is_file())
        self.assertTrue(CUE_TO_PBP_INDEX_PATH.is_file())

        pbp = json.loads(SB51_PBP_CACHE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(pbp.get("game_id"), SB51_GAME_ID)
        self.assertEqual(pbp.get("total_official_plays"), 193)

        cue_idx = json.loads(CUE_TO_PBP_INDEX_PATH.read_text(encoding="utf-8"))
        self.assertEqual(cue_idx.get("total_cues_mapped"), 198)

        hightower = get_cue_pbp_context("act5_ch09_cue004", chapter_index=9)
        self.assertEqual(hightower["primary_team"], "NE")
        self.assertEqual(str(hightower["primary_jersey"]), "54")

        alford = get_cue_pbp_context("act2_ch04_cue014", chapter_index=4)
        self.assertEqual(alford["primary_team"], "ATL")
        self.assertEqual(str(alford["primary_jersey"]), "23")

        edelman = get_cue_pbp_context("act5_ch11_cue003", chapter_index=11)
        self.assertEqual(edelman["primary_team"], "NE")
        self.assertEqual(str(edelman["primary_jersey"]), "11")

        white_ot = get_cue_pbp_context("act6_ch12_cue012", chapter_index=12)
        self.assertEqual(white_ot["primary_team"], "NE")
        self.assertEqual(str(white_ot["primary_jersey"]), "28")

        cointoss = get_cue_pbp_context("act1_ch01_cue010", chapter_index=1)
        self.assertTrue(cointoss.get("is_ceremonial_non_play"))

    def test_live_turf_homography_estimation_and_ring_geometry(self):
        from src.sports_video_arsenal import FieldHomographyTransformer

        # Synthesize crisp 1920x1080 broadcast turf with perspective white yard lines & sidelines
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[150:, :, :] = (42, 118, 48)  # Rich HSV green stadium turf
        # Horizontal near/far sidelines
        cv2.line(frame, (80, 250), (1840, 250), (242, 245, 242), 5, cv2.LINE_AA)
        cv2.line(frame, (40, 920), (1880, 920), (242, 245, 242), 7, cv2.LINE_AA)
        # Converging perspective 5-yard lines
        for top_x, bot_x in ((420, 220), (680, 560), (960, 960), (1240, 1360), (1500, 1700)):
            cv2.line(frame, (top_x, 255), (bot_x, 915), (245, 245, 245), 6, cv2.LINE_AA)

        tf, meta = FieldHomographyTransformer.estimate_live_turf_homography(frame, yardline_center=55.0)
        self.assertIsNotNone(tf)
        self.assertTrue(meta.get("calibrated"), f"Expected Hough calibration on clean synthetic field: {meta}")
        self.assertGreaterEqual(int(meta.get("yardline_count", 0)), 3)
        self.assertGreater(float(meta.get("px_per_yard", 0.0)), 10.0)

        rx, ry, angle_deg = tf.compute_local_ring_geometry(
            foot_cx=960.0,
            foot_y=620.0,
            box_w=88.0,
            frame_h=1080,
            scale_x=1.0,
            homography_meta=meta,
        )
        self.assertGreaterEqual(rx, 20.0)
        self.assertGreater(ry, 4.0)
        self.assertTrue(math.isfinite(float(angle_deg)))
        self.assertLessEqual(abs(float(angle_deg)), 16.0)

    def test_beat2_foot_tracks_v6_coverage_and_proofs(self):
        bt_path = WORKSPACE_ROOT / "cache" / "player_tracks" / "beat2_foot_tracks.json"
        self.assertTrue(bt_path.is_file())
        data = json.loads(bt_path.read_text(encoding="utf-8"))
        summary = data.get("summary", {})
        self.assertEqual(summary.get("total_beat2_cues"), 43)
        self.assertGreaterEqual(int(summary.get("wide_turf_action_cues", 0)), 35)
        self.assertEqual(summary.get("wrong_team_lock_count"), 0)
        self.assertEqual(summary.get("cointoss_168s_rings_drawn"), 0)

        for idx in range(1, 5):
            proof_jpg = WORKSPACE_ROOT / "cache" / "player_tracks" / f"v6_iq_proof_{idx:02d}.jpg"
            self.assertTrue(proof_jpg.is_file(), f"Missing {proof_jpg}")


class TestV6AudioRhythmAndStereo(unittest.TestCase):
    """Verify Beat/WhisperX alignment, 5-mood BGM restoration, and true-stereo Blumlein L!=R mix."""

    def test_rhythm_alignment_and_jl_cut_caches(self):
        grid_p = WORKSPACE_ROOT / "cache" / "audio" / "bgm_downbeat_grid.json"
        word_p = WORKSPACE_ROOT / "cache" / "tts" / "word_timestamps_align.json"
        jl_p = WORKSPACE_ROOT / "cache" / "audio" / "v6_jl_cut_offsets.json"
        for p in (grid_p, word_p, jl_p):
            self.assertTrue(p.is_file(), f"Missing V6 audio cache: {p}")

        grid = json.loads(grid_p.read_text(encoding="utf-8"))
        self.assertEqual(grid.get("mood_count"), 5)
        for mood_name, info in grid.get("moods", {}).items():
            self.assertGreater(float(info.get("bpm", 0.0)), 40.0, f"Invalid BPM for {mood_name}")

        words = json.loads(word_p.read_text(encoding="utf-8"))
        self.assertEqual(words.get("total_cues"), 198)
        self.assertGreaterEqual(int(words.get("high_impact_keyword_cues", 0)), 50)

        jl = json.loads(jl_p.read_text(encoding="utf-8"))
        self.assertEqual(jl.get("total_cues"), 198)
        self.assertEqual(jl.get("distinct_bgm_moods_active"), 5)
        self.assertEqual(jl.get("golden_breath_count"), 6)
        self.assertGreater(int(jl.get("downbeat_markers_count", 0)), 1000)

    def test_five_mood_bgm_resolution_fixes_93pct_suspense_bug(self):
        from src.audio_stitching import resolve_scene_bgm_mood
        from src.narrative_engine import NFLDocumentaryNarrativeEngine

        self.assertEqual(resolve_scene_bgm_mood({"audio_meta": {"bgm_mood": "celebration"}, "chapter_index": 13, "act_index": 7}), "celebration")
        self.assertEqual(resolve_scene_bgm_mood({"audio_meta": {"mood": "despair"}, "chapter_index": 4, "act_index": 2}), "despair")
        self.assertEqual(resolve_scene_bgm_mood({"audio_meta": {"mood": "epic_ambient"}, "chapter_index": 7, "act_index": 4}), "comeback")
        self.assertEqual(resolve_scene_bgm_mood({"audio_meta": {"bgm_mood": "overtime_climax"}, "chapter_index": 12, "act_index": 6}), "climax")

        script = NFLDocumentaryNarrativeEngine().build_super_bowl_li_script()
        counts = {}
        for sc in script.scenes:
            m = resolve_scene_bgm_mood(sc)
            counts[m] = counts.get(m, 0) + 1
        self.assertEqual(set(counts.keys()), {"suspense", "despair", "comeback", "climax", "celebration"})
        self.assertLess(max(counts.values()) / float(len(script.scenes)), 0.50)

    def test_cinematic_stem_separator_and_true_stereo_mix(self):
        from src.audio_stitching import AudioStitcher
        from src.cinematic_sound_engine import CinematicStemSeparator

        sep = CinematicStemSeparator()
        status = sep.verify_separator_ready()
        self.assertTrue(status["available"])

        whistle = WORKSPACE_ROOT / "cache" / "audio" / "sfx_cinematic" / "referee_whistle.wav"
        self.assertTrue(whistle.is_file())
        bleed_res = sep.verify_zero_vocal_pa_bleed(whistle)
        self.assertEqual(bleed_res["copyrighted_speech_pa_bleed_pct"], 0.0)
        self.assertTrue(bleed_res["passed_clean_foley_gate"])

        work_dir = TEST_TMP_DIR / "v6_stereo_mix_test"
        work_dir.mkdir(parents=True, exist_ok=True)
        try:
            sr = 48000
            t = np.linspace(0.0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
            # Mono voice carrier + multi-harmonic speech-like formants
            voice = (0.18 * np.sin(2.0 * np.pi * 190.0 * t) + 0.08 * np.sin(2.0 * np.pi * 620.0 * t)).astype(np.float32)
            # Distinct stereo L vs R BGM & SFX
            bgm = np.column_stack([
                0.15 * np.sin(2.0 * np.pi * 220.0 * t),
                0.15 * np.sin(2.0 * np.pi * 330.0 * t + 0.7),
            ]).astype(np.float32)
            sfx = np.column_stack([
                0.10 * np.sin(2.0 * np.pi * 510.0 * t),
                0.10 * np.cos(2.0 * np.pi * 690.0 * t),
            ]).astype(np.float32)

            v_p = work_dir / "voice_mono.wav"
            b_p = work_dir / "bgm_stereo.wav"
            s_p = work_dir / "sfx_stereo.wav"
            out_p = work_dir / "mixed_stereo.mp3"
            sf.write(str(v_p), voice, sr, subtype="PCM_16")
            sf.write(str(b_p), bgm, sr, subtype="PCM_16")
            sf.write(str(s_p), sfx, sr, subtype="PCM_16")

            stitcher = AudioStitcher(work_dir=work_dir)
            stitcher.mix_3track_broadcast(
                voice_track=v_p,
                bgm_track=b_p,
                sfx_track=s_p,
                output_path=out_p,
                target_lufs=-16.0,
                two_pass_loudnorm=True,
                target_duration_sec=3.0,
            )
            stereo_metrics = stitcher.measure_stereo_field(out_p)
            self.assertGreater(stereo_metrics["max_abs_L_minus_R"], 0.05, f"Dual-mono collapse detected: {stereo_metrics}")
            self.assertTrue(0.40 <= stereo_metrics["stereo_phase_correlation"] <= 0.92, f"Bad stereo correlation: {stereo_metrics}")

            loud_metrics = stitcher.verify_itu_bs1770_loudness(out_p, target_lufs=-16.0, max_true_peak_dbtp=-1.5)
            self.assertTrue(loud_metrics["within_ebu_r128_band"], f"Out of EBU R128 band: {loud_metrics}")
            self.assertTrue(loud_metrics["true_peak_safe"], f"True peak too hot: {loud_metrics}")
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


class TestV6OpticalFlowRemotionChalkboardAndOtio(unittest.TestCase):
    """Verify DIS/Practical-RIFE slow-mo, clip_start_sec, 0 frozen chalkboard nodes, 6/6 Remotion, OTIO & >=60 FPS."""

    def test_optical_flow_slowmo_eliminates_double_ghosting(self):
        from src.optical_flow_slowmo import OpticalFlowSlowMoEngine, RIFE_CACHE_DIR

        manifest_p = RIFE_CACHE_DIR / "rife_slowmo_manifest.json"
        self.assertTrue(manifest_p.is_file(), f"Missing RIFE manifest: {manifest_p}")
        m = json.loads(manifest_p.read_text(encoding="utf-8"))
        self.assertEqual(m.get("clips_rendered"), 3)
        self.assertTrue(m.get("rife_warplayer_loaded"))
        for clip_meta in m.get("clips", []):
            self.assertTrue(Path(clip_meta["output_path"]).is_file())
            self.assertTrue(Path(clip_meta["proof_image"]).is_file())
            self.assertGreater(float(clip_meta["sharpness_gain_pct"]), 30.0)

        # Synthetic 854x480 crisp moving object test: linear blend produces 2 translucent copies;
        # optical flow shifts cleanly into a single crisp copy at midpoint!
        h, w = 480, 854
        f1 = np.full((h, w, 3), 24, dtype=np.uint8)
        f2 = np.full((h, w, 3), 24, dtype=np.uint8)
        cv2.rectangle(f1, (220, 180), (310, 290), (245, 220, 60), -1)
        cv2.putText(f1, "54", (232, 250), cv2.FONT_HERSHEY_DUPLEX, 1.4, (15, 20, 30), 3)
        cv2.rectangle(f2, (238, 180), (328, 290), (245, 220, 60), -1)
        cv2.putText(f2, "54", (250, 250), cv2.FONT_HERSHEY_DUPLEX, 1.4, (15, 20, 30), 3)

        # Ground-truth analytical midpoint box at x=229..319; addWeighted suffers double edges/ghosting
        gt_mid = np.full((h, w, 3), 24, dtype=np.uint8)
        cv2.rectangle(gt_mid, (229, 180), (319, 290), (245, 220, 60), -1)
        cv2.putText(gt_mid, "54", (241, 250), cv2.FONT_HERSHEY_DUPLEX, 1.4, (15, 20, 30), 3)

        eng = OpticalFlowSlowMoEngine()
        # Warmup
        _ = eng.interpolate_frame(f1, f2, 0.5)
        t0 = time.perf_counter()
        warped = eng.interpolate_frame(f1, f2, 0.5)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        blended = cv2.addWeighted(f1, 0.5, f2, 0.5, 0)

        mae_warped = float(np.mean(np.abs(warped.astype(np.float32) - gt_mid.astype(np.float32))))
        mae_blended = float(np.mean(np.abs(blended.astype(np.float32) - gt_mid.astype(np.float32))))
        self.assertLess(
            mae_warped,
            mae_blended * 0.55,
            f"Expected warped midpoint closer to ground truth than ghosted addWeighted: {mae_warped:.3f} vs {mae_blended:.3f}",
        )
        self.assertLess(elapsed_ms, 25.0, f"DIS real-time warp too slow: {elapsed_ms:.2f} ms")

    def test_smart_cut_explicit_starts_and_univtg_index(self):
        from src.visual_assets import VisualAssetComposer

        sem_p = WORKSPACE_ROOT / "cache" / "smart_cuts" / "v6_semantic_play_index.json"
        self.assertTrue(sem_p.is_file())
        sem = json.loads(sem_p.read_text(encoding="utf-8"))
        self.assertTrue(sem.get("univtg_vendor_available"))
        self.assertEqual(sem.get("total_windows_scored"), 107)
        self.assertEqual(sem.get("total_cues_grounded"), 198)
        self.assertEqual(sem.get("explicit_clip_starts_honored"), 38)

        comp = VisualAssetComposer(width=1920, height=1080)
        try:
            comp._ensure_smart_cuts_loaded()
            honored_count = 0
            explicit_total = 0
            q2_offsets = []
            for cue_id, m_entry in comp.scene_mapping.items():
                exp = float(m_entry.get("clip_start_sec", -1.0) or -1.0)
                m_ch = re.search(r"_ch(\d+)", str(cue_id))
                ch_i = int(m_ch.group(1)) if m_ch else int(m_entry.get("chapter_index", 1) or 1)
                got = comp._compute_staggered_clip_start(cue_id, ch_i, m_entry, slot_salt=0)
                if exp > 0.05:
                    explicit_total += 1
                    if abs(got - exp) < 0.01:
                        honored_count += 1
                if ch_i == 4:
                    q2_offsets.append(got)
            self.assertEqual(explicit_total, 38)
            self.assertEqual(honored_count, 38, f"Only {honored_count}/38 explicit clip_start_sec honored")
            self.assertGreater(len(q2_offsets), 15)
            self.assertGreater(len(set(round(x, 2) for x in q2_offsets)), 5, f"Q2 bunching regression: {q2_offsets}")
        finally:
            comp.close()

    def test_chalkboard_zero_frozen_nodes_across_all_15_presets(self):
        from src.visual_assets import TacticalChalkboardRenderer

        chalk = TacticalChalkboardRenderer(width=1920, height=1080)
        total_nodes = 0
        frozen_nodes = 0
        for preset in ALL_15_CHALKBOARD_PRESETS:
            play = chalk.get_preset_formation(preset, is_pip_mode=False)
            self.assertEqual(len(play.players), 22, f"{preset} expected 22 players, got {len(play.players)}")
            for p in play.players:
                total_nodes += 1
                if not p.trajectory or len(p.trajectory) < 2:
                    frozen_nodes += 1
                    continue
                disp = sum(
                    math.hypot(p.trajectory[i + 1][0] - p.trajectory[i][0], p.trajectory[i + 1][1] - p.trajectory[i][1])
                    for i in range(len(p.trajectory) - 1)
                )
                if disp < 1.0:
                    frozen_nodes += 1
        self.assertGreaterEqual(total_nodes, 330)
        self.assertEqual(frozen_nodes, 0, f"Detected {frozen_nodes}/{total_nodes} frozen chalkboard nodes")

    def test_all_6_remotion_plates_wired_spoiler_safe_and_subtitles_toggle(self):
        from src.narrative_engine import NFLDocumentaryNarrativeEngine
        from src.otio_timeline_exporter import resolve_v2_remotion_plate_for_scene
        from src.visual_assets import VisualAssetComposer

        script = NFLDocumentaryNarrativeEngine().build_super_bowl_li_script()
        comp = VisualAssetComposer(width=1920, height=1080, render_subtitles=False)
        try:
            comp._ensure_smart_cuts_loaded()
            plates_seen = set()
            win_prob_early = []
            autopsy_cues = []
            for sc in script.scenes:
                m_entry = comp.scene_mapping.get(sc.cue_id.lower(), {})
                plate = resolve_v2_remotion_plate_for_scene(sc, m_entry)
                if plate:
                    plates_seen.add(plate)
                    if plate == "win_prob_miracle_998" and sc.act_index < 6:
                        win_prob_early.append(sc.cue_id)
                    if plate == "historical_autopsy_93snaps":
                        autopsy_cues.append(sc.cue_id)

            self.assertEqual(plates_seen, set(ALL_6_REMOTION_PLATES), f"Missing Remotion plates: {set(ALL_6_REMOTION_PLATES) - plates_seen}")
            self.assertEqual(win_prob_early, [], f"Spoiler win_prob_miracle_998 leaked into Acts 1-5: {win_prob_early}")
            self.assertEqual(autopsy_cues, ["act7_ch13_cue002"], f"historical_autopsy_93snaps should stay scoped to 93-snap cue: {autopsy_cues}")

            # Verify render_subtitles=False disables subtitle glyphs inside y=880..960
            cue0 = script.scenes[0]
            t_mid = cue0.target_start_sec + 4.0
            frm_no_sub = comp.compose_frame(cue0, t_mid, width=1920, height=1080, render_subtitles=False)
            frm_with_sub = comp.compose_frame(cue0, t_mid, width=1920, height=1080, render_subtitles=True)
            diff_sub_band = float(np.mean(np.abs(frm_with_sub[885:960, 180:1740].astype(np.int16) - frm_no_sub[885:960, 180:1740].astype(np.int16))))
            self.assertGreater(diff_sub_band, 2.0, "Expected render_subtitles toggle to control subtitle strip inside y=885..960")
        finally:
            comp.close()

    def test_otio_unbaked_export_and_srt_ass_valid(self):
        import opentimelineio as otio

        otio_p = WORKSPACE_ROOT / "output" / "super_bowl_li_v6_unbaked.otio"
        srt_p = WORKSPACE_ROOT / "output" / "super_bowl_li_vi.srt"
        ass_p = WORKSPACE_ROOT / "output" / "super_bowl_li_vi.ass"
        for p in (otio_p, srt_p, ass_p):
            self.assertTrue(p.is_file(), f"Missing NLE output: {p}")

        tl = otio.adapters.read_from_file(str(otio_p))
        self.assertEqual(len(tl.tracks), 6)
        track_names = [t.name for t in tl.tracks]
        for pfx in ("V1", "V2", "V3", "A1", "A2", "A3"):
            self.assertTrue(any(n.startswith(pfx) for n in track_names), f"Missing track {pfx} in {track_names}")

        v1 = next(t for t in tl.tracks if t.name.startswith("V1"))
        v2 = next(t for t in tl.tracks if t.name.startswith("V2"))
        a1 = next(t for t in tl.tracks if t.name.startswith("A1"))
        self.assertEqual(len([c for c in v1 if isinstance(c, otio.schema.Clip)]), 198)
        self.assertEqual(len([c for c in a1 if isinstance(c, otio.schema.Clip)]), 198)
        self.assertTrue(any("jl_cut" in getattr(c, "metadata", {}) for c in a1 if isinstance(c, otio.schema.Clip)))

        v2_clips = [c for c in v2 if isinstance(c, otio.schema.Clip)]
        v2_urls = " ".join(str(getattr(c.media_reference, "target_url", "")) for c in v2_clips).lower()
        for stem in ALL_6_REMOTION_PLATES:
            self.assertIn(stem.lower(), v2_urls, f"Remotion plate {stem} missing from OTIO V2")

        ass_txt = ass_p.read_text(encoding="utf-8")
        self.assertIn(",125,", ass_txt)
        srt_txt = srt_p.read_text(encoding="utf-8")
        self.assertIn("-->", srt_txt)

    def test_compose_frame_v6_throughput_above_60fps(self):
        from src.narrative_engine import NFLDocumentaryNarrativeEngine
        from src.visual_assets import VisualAssetComposer

        script = NFLDocumentaryNarrativeEngine().build_super_bowl_li_script()
        chalk_sc = next(
            (sc for sc in script.scenes if sc.visual_type == "tactical_chalkboard"),
            script.scenes[10],
        )
        climax_sc = next(sc for sc in script.scenes if sc.cue_id == "act5_ch09_cue004")

        comp = VisualAssetComposer(width=1920, height=1080)
        try:
            # 1) Tactical chalkboard pipeline throughput must exceed >= 60.0 FPS at 1080p
            _ = comp.compose_frame(chalk_sc, chalk_sc.target_start_sec + 2.0, width=1920, height=1080)
            n_chalk = 60
            t0 = time.perf_counter()
            for step in range(n_chalk):
                frame = comp.compose_frame(chalk_sc, chalk_sc.target_start_sec + 2.0 + (step / 30.0), width=1920, height=1080)
                self.assertEqual(frame.shape, (1080, 1920, 3))
            chalk_fps = n_chalk / max(1e-6, time.perf_counter() - t0)
            self.assertGreaterEqual(chalk_fps, 60.0, f"V6 tactical_chalkboard compose_frame below 60 FPS: {chalk_fps:.2f} FPS")

            # 2) Live Beat-2 telestrator footage stream must sustain >= 30.0 FPS broadcast real-time
            _ = comp.compose_frame(climax_sc, climax_sc.target_start_sec + 2.0, width=1920, height=1080)
            n_live = 45
            t1 = time.perf_counter()
            for step in range(n_live):
                frame = comp.compose_frame(climax_sc, climax_sc.target_start_sec + 2.0 + (step / 30.0), width=1920, height=1080)
                self.assertEqual(frame.shape, (1080, 1920, 3))
            live_fps = n_live / max(1e-6, time.perf_counter() - t1)
            self.assertGreaterEqual(live_fps, 30.0, f"V6 climax live compose_frame below 30 FPS real-time: {live_fps:.2f} FPS")
        finally:
            comp.close()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
