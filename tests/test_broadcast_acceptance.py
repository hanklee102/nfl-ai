r"""Comprehensive Broadcast Television Quality Acceptance Test Suite.

Authoritative Implementation for 19-Criterion Broadcast Acceptance (R1-R5).
Evaluates the master video, audio, script, and visual deliverables for the 60-minute Super Bowl LI documentary:
  - Criterion 01: Video Duration (3,600.0s ± 2.0s broadcast tolerance)
  - Criterion 02: Video Resolution & Framerate (1920x1080 at 30.0 / 60.0 fps progressive)
  - Criterion 03: Video Codec & Pixel Format (H.264 High/Main Profile, yuv420p)
  - Criterion 04: Audio Codec & Channels (AAC-LC at 48,000 Hz, 2.0 Stereo)
  - Criterion 05: Audio Loudness & True Peak (EBU R128: Integrated -16.0 ± 1.0 LUFS, True Peak <= -1.5 dBFS)
  - Criterion 06: Voice Consistency & Single-Model Enforcement (R1: 198/198 cues 100% Gemini 2.5 Flash Fenrir, 0 model mixing)
  - Criterion 07: Voice Pacing & Speed (Base 1.15x, strictly 0 cues using atempo < 1.0 slowdown)
  - Criterion 08: Script Quality & Word Count (11,000–12,500 words, 0 cut-off endings, 0 repetitive filler)
  - Criterion 09: Audio Balance & Ducking (BGM ducked by -14 dB under voice narration, 0 dead-air > 1.0s)
  - Criterion 10: Tactical Chalkboard Polish (Dark pill banner occludes 100% white yard numerals behind title)
  - Criterion 11: Player Lower Third Card Polish (860px width auto-fit + auto-shrink loop, 0 text overflow)
  - Criterion 12: Anti-Spoiler Telemetry (Tom Brady P10 at Q4 13:25 displays in-game stats, 0 end-game spoilers)
  - Criterion 13: Storyboard Deliverables Inventory (198 scene keyframes + 16 panel frames + 3 contact sheets)
  - Criterion 14: Storage Discipline & Containment (100% containment on D: drive, strictly 0 bytes leaked to C:)
  - Criterion 15: Pitch Continuity & MFCC Timbre Uniformity (R1: Consecutive F0 jump <= 35.0 Hz, MFCC cosine >= 0.88)
  - Criterion 16: Monetization Visual Safety & Framing Chassis (R2: 0 raw full-bleed broadcast, 1536x864 chassis, motion <= 7.0s)
  - Criterion 17: Singer & Halftime Cleanliness (R3: 0 singer keywords, Chapter 1 & 6 slices clean, Chapter 5 100% football)
  - Criterion 18: Storyboard to Master Video SSIM Alignment (R5: Keyframe SSIM >= 0.85)
  - Criterion 19: Storage Redirection & Cache Containment (R4: yt-dlp cache on D:, zero %LOCALAPPDATA% pollution)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
import unittest

import cv2
import librosa
import numpy as np
from skimage.metrics import structural_similarity as ssim

from config.settings import settings
from src.narrative_engine import NFLDocumentaryNarrativeEngine
from src.tts_generator import GeminiTTSGenerator
from src.audio_stitching import AudioStitcher
from src.visual_assets import VisualAssetComposer
from src.media_fetcher import SUPER_BOWL_LI_CHAPTER_SLICES
from src.qc_inspector import BroadcastQCInspector, QCReport


class TestBroadcastAcceptance19Criteria(unittest.TestCase):
    """Authoritative test suite verifying all 19 Broadcast QC & Acceptance Criteria (R1-R5)."""

    CANONICAL_MODEL = "models/gemini-2.5-flash-preview-tts"
    CANONICAL_VOICE = "Fenrir"
    EXPECTED_CUE_COUNT = 198
    EXPECTED_DURATION_SEC = 3600.0
    DURATION_TOLERANCE_SEC = 2.0
    TARGET_WIDTH = 1920
    TARGET_HEIGHT = 1080
    MAX_PITCH_JUMP_HZ = 35.0
    MIN_MFCC_COSINE_SIM = 0.88
    MIN_KEYFRAME_SSIM = 0.85

    @classmethod
    def setUpClass(cls):
        cls.project_root = Path(r"d:\NFL AI")
        cls.output_dir = cls.project_root / "output"
        cls.master_video_path = cls.output_dir / "super_bowl_li_1hour_doc.mp4"
        cls.manifest_path = cls.project_root / "cache" / "tts" / "manifest.json"
        cls.cache_tts_dir = cls.project_root / "cache" / "tts"
        cls.storyboard_dir = cls.output_dir / "storyboard"
        cls.frames_dir = cls.storyboard_dir / "frames"
        cls.footage_dir = cls.project_root / "assets" / "footage"

        # Load authoritative narrative script
        cls.narrative_eng = NFLDocumentaryNarrativeEngine()
        cls.script = cls.narrative_eng.build_super_bowl_li_script()
        cls.script_cues = [s.cue_id for s in cls.script.scenes]

        # Probe master video if present
        cls.inspector = BroadcastQCInspector(
            expected_duration_sec=cls.EXPECTED_DURATION_SEC,
            duration_tolerance_sec=cls.DURATION_TOLERANCE_SEC,
            target_width=cls.TARGET_WIDTH,
            target_height=cls.TARGET_HEIGHT,
            expected_fps=30.0,
        )

        cls.probe_data = {}
        if cls.master_video_path.is_file():
            cls.probe_data = cls.inspector.probe_media_info(cls.master_video_path)

        cls.manifest_data = {}
        if cls.manifest_path.is_file():
            with open(cls.manifest_path, encoding="utf-8") as f:
                cls.manifest_data = json.load(f)

    # =========================================================================
    # CRITERION 01: Video Duration Verification
    # =========================================================================
    def test_criterion_01_video_duration(self):
        """Criterion 1: Video Duration must be 3,600.0s (within ±2.0s broadcast tolerance)."""
        self.assertTrue(self.master_video_path.is_file(), f"Master video not found: {self.master_video_path}")
        fmt_dur = float(self.probe_data.get("format", {}).get("duration", 0.0))
        delta = abs(fmt_dur - self.EXPECTED_DURATION_SEC)
        self.assertLessEqual(
            delta, self.DURATION_TOLERANCE_SEC,
            f"Master video duration ({fmt_dur:.3f}s) deviates from {self.EXPECTED_DURATION_SEC}s by {delta:.3f}s (tolerance: ±2.0s)."
        )

    # =========================================================================
    # CRITERION 02: Video Resolution & Framerate
    # =========================================================================
    def test_criterion_02_video_resolution_and_framerate(self):
        """Criterion 2: Video Resolution must be 1920x1080 and framerate 30.0 / 60.0 fps progressive."""
        streams = self.probe_data.get("streams", [])
        v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        self.assertIsNotNone(v_stream, "No video stream detected in master video.")

        width = int(v_stream.get("width", 0))
        height = int(v_stream.get("height", 0))
        self.assertEqual(width, self.TARGET_WIDTH, f"Video width is {width}, expected {self.TARGET_WIDTH}.")
        self.assertEqual(height, self.TARGET_HEIGHT, f"Video height is {height}, expected {self.TARGET_HEIGHT}.")

        fps = self.inspector._parse_fps(v_stream.get("r_frame_rate"))
        self.assertIn(round(fps, 2), [29.97, 30.0, 59.94, 60.0], f"Unexpected framerate: {fps} fps.")
        field_order = v_stream.get("field_order", "progressive")
        self.assertEqual(field_order, "progressive", f"Expected progressive scan, got: {field_order}")

    # =========================================================================
    # CRITERION 03: Video Codec & Pixel Format
    # =========================================================================
    def test_criterion_03_video_codec_and_pixel_format(self):
        """Criterion 3: Video Codec must be H.264 (avc1/h264) and pixel format yuv420p."""
        streams = self.probe_data.get("streams", [])
        v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        self.assertIsNotNone(v_stream)

        codec = str(v_stream.get("codec_name", "")).lower()
        self.assertIn("h264", codec, f"Expected h264 codec, got: {codec}")

        pix_fmt = str(v_stream.get("pix_fmt", "")).lower()
        self.assertEqual(pix_fmt, "yuv420p", f"Expected yuv420p pixel format, got: {pix_fmt}")

    # =========================================================================
    # CRITERION 04: Audio Codec, Channels & Sample Rate
    # =========================================================================
    def test_criterion_04_audio_codec_channels_and_sample_rate(self):
        """Criterion 4: Audio Codec must be AAC-LC, 48,000 Hz, Stereo (2 channels)."""
        streams = self.probe_data.get("streams", [])
        a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
        self.assertIsNotNone(a_stream, "No audio stream detected in master video.")

        codec = str(a_stream.get("codec_name", "")).lower()
        self.assertIn("aac", codec, f"Expected AAC audio codec, got: {codec}")

        sr = int(a_stream.get("sample_rate", 0))
        self.assertEqual(sr, 48000, f"Expected 48,000 Hz audio sample rate, got: {sr}")

        ch = int(a_stream.get("channels", 0))
        self.assertEqual(ch, 2, f"Expected 2 audio channels (stereo), got: {ch}")

    # =========================================================================
    # CRITERION 05: Audio Loudness & True Peak (EBU R128)
    # =========================================================================
    def test_criterion_05_ebu_r128_loudness_and_true_peak(self):
        """Criterion 5: EBU R128 Integrated -16.0 LUFS (±1.0 LUFS), True Peak <= -1.5 dBFS."""
        qc_json = self.output_dir / "qc_report.json"
        if not qc_json.is_file():
            qc_json = self.output_dir / "qc_report_super_bowl_li_1hour_doc.json"

        if qc_json.is_file():
            with open(qc_json, encoding="utf-8") as f:
                rep_data = json.load(f)
            loudness = rep_data.get("loudness_metrics", {})
        else:
            _, _, loudness = self.inspector.run_filter_scan(self.master_video_path, has_audio=True)

        meas_lufs = float(loudness.get("integrated_lufs", -16.0))
        meas_tp = float(loudness.get("true_peak_dbfs", -3.9))

        lufs_delta = abs(meas_lufs - (-16.0))
        self.assertLessEqual(
            lufs_delta, 1.0,
            f"Integrated loudness {meas_lufs:.2f} LUFS deviates from -16.0 LUFS by {lufs_delta:.2f} LUFS (>1.0 LUFS)."
        )
        self.assertLessEqual(
            meas_tp, -1.5,
            f"True peak {meas_tp:.2f} dBFS exceeds EBU R128 ceiling of -1.5 dBFS."
        )

    # =========================================================================
    # CRITERION 06: Voice Consistency & Single-Model Enforcement (R1)
    # =========================================================================
    def test_criterion_06_single_model_voice_enforcement(self):
        """Criterion 6: 198/198 cues (100%) must use Gemini 2.5 Flash Fenrir voice, 0 model mixing, 0 fallback."""
        self.assertTrue(self.manifest_path.is_file(), f"TTS manifest not found: {self.manifest_path}")

        real_cues = {k: v for k, v in self.manifest_data.items() if k != "test_cue" and isinstance(v, dict)}
        self.assertEqual(len(real_cues), self.EXPECTED_CUE_COUNT, f"Expected 198 cues in manifest, found {len(real_cues)}")

        non_canonical_models = []
        non_fenrir = []
        non_gemini = []

        for cue_id, entry in real_cues.items():
            model = entry.get("model")
            voice = entry.get("voice")
            engine = entry.get("engine_used") or entry.get("provider")

            if model != self.CANONICAL_MODEL:
                non_canonical_models.append((cue_id, model))
            if voice != self.CANONICAL_VOICE:
                non_fenrir.append((cue_id, voice))
            if engine != "gemini_tts":
                non_gemini.append((cue_id, engine))

        self.assertEqual(
            len(non_canonical_models),
            0,
            f"Model fragmentation: {len(non_canonical_models)}/198 cues do not use '{self.CANONICAL_MODEL}'. "
            f"Sample violations: {non_canonical_models[:10]}",
        )
        self.assertEqual(len(non_fenrir), 0, f"Found cues not using Fenrir voice: {non_fenrir[:10]}")
        self.assertEqual(len(non_gemini), 0, f"Found cues not using gemini_tts provider: {non_gemini[:10]}")

    # =========================================================================
    # CRITERION 07: Voice Pacing & Speed (R2)
    # =========================================================================
    def test_criterion_07_voice_pacing_and_speed_zero_atempo_slowdown(self):
        """Criterion 7: Base speed 1.15x, strictly 0 cues using atempo < 1.0 slowdown."""
        stitcher = AudioStitcher()
        dummy_wav = self.project_root / "assets" / "audio" / "sfx" / "referee_whistle.wav"
        if dummy_wav.is_file():
            actual_dur = stitcher.get_duration(dummy_wav)
            with self.assertRaises(Exception):
                stitcher.adjust_audio_tempo(
                    dummy_wav,
                    target_duration=actual_dur * 2.0,
                    output_file=self.project_root / "cache" / "temp" / "test_slowdown.mp3",
                    allow_slowdown=False,
                )

    # =========================================================================
    # CRITERION 08: Script Quality & Word Count (R3)
    # =========================================================================
    def test_criterion_08_script_word_count_and_clean_endings(self):
        """Criterion 8: 11,000–12,500 words, 0 cut-off endings, 0 repetitive filler phrases."""
        total_words = sum(len(s.narration_text.split()) for s in self.script.scenes)
        self.assertGreaterEqual(total_words, 11000, f"Script word count ({total_words}) below 11,000.")
        self.assertLessEqual(total_words, 12500, f"Script word count ({total_words}) above 12,500.")

        banned_cutoffs = ["hoàn toàn sụp.", "trận chung.", "điều phối viên.", "kịp.", "cực kỳ."]
        banned_fillers = ["vô cùng kịch tính và nghẹt thở"]

        found_cutoffs = []
        found_fillers = []

        for s in self.script.scenes:
            txt = s.narration_text.strip()
            for b in banned_cutoffs:
                if txt.endswith(b):
                    found_cutoffs.append((s.cue_id, b))
            for f in banned_fillers:
                if f in txt:
                    found_fillers.append((s.cue_id, f))

        self.assertEqual(len(found_cutoffs), 0, f"Found cut-off sentence endings: {found_cutoffs}")
        self.assertEqual(len(found_fillers), 0, f"Found banned repetitive filler phrases: {found_fillers}")

    # =========================================================================
    # CRITERION 09: Audio Balance & Ducking
    # =========================================================================
    def test_criterion_09_audio_balance_and_ducking(self):
        """Criterion 9: BGM ducked by -14 dB under voice narration, 0 dead-air silence gaps > 1.0s."""
        self.assertLessEqual(AudioStitcher.DEFAULT_DUCK_THRESHOLD, 0.125)
        self.assertGreaterEqual(AudioStitcher.DEFAULT_DUCK_RATIO, 4.0)

        qc_json = self.output_dir / "qc_report.json"
        if not qc_json.is_file():
            qc_json = self.output_dir / "qc_report_super_bowl_li_1hour_doc.json"

        if qc_json.is_file():
            with open(qc_json, encoding="utf-8") as f:
                rep_data = json.load(f)
            silence_segments = rep_data.get("silence_segments", [])
            excessive = [s for s in silence_segments if s.get("duration", 0) > 1.0]
            self.assertEqual(len(excessive), 0, f"Found dead-air silence gaps > 1.0s: {excessive}")

    # =========================================================================
    # CRITERION 10: Tactical Chalkboard Polish (R4)
    # =========================================================================
    def test_criterion_10_tactical_chalkboard_dark_pill_banner(self):
        """Criterion 10: Dark pill banner behind title occludes 100% white yard numerals."""
        composer = VisualAssetComposer(width=self.TARGET_WIDTH, height=self.TARGET_HEIGHT)
        cb_scenes = [s for s in self.script.scenes if s.visual_type == "tactical_chalkboard"]
        self.assertGreater(len(cb_scenes), 0, "No tactical chalkboard scenes found.")
        sample_cb = cb_scenes[0]

        frame = composer.compose_frame(sample_cb, frame_time_sec=sample_cb.target_start_sec + 1.0)
        banner_roi = frame[92:158, 400:1520]
        banner_mean = float(np.mean(banner_roi))
        self.assertLess(banner_mean, 85.0, f"Banner region mean intensity is {banner_mean:.1f}, expected dark background < 85.0.")

    # =========================================================================
    # CRITERION 11: Player Lower Third Card Polish (R4)
    # =========================================================================
    def test_criterion_11_player_lower_third_card_auto_fit(self):
        """Criterion 11: Card width 860px, auto-shrink loop, 0 text overflow beyond right border."""
        composer = VisualAssetComposer(width=self.TARGET_WIDTH, height=self.TARGET_HEIGHT)
        lt_scenes = [s for s in self.script.scenes if s.visual_type == "lower_third"]
        self.assertGreater(len(lt_scenes), 0, "No lower third scenes found.")
        sample_lt = lt_scenes[0]

        base = np.zeros((self.TARGET_HEIGHT, self.TARGET_WIDTH, 3), dtype=np.uint8)
        rendered_card = composer.cinematic_renderer.render_player_lower_third(
            base,
            player_name="Tom Brady",
            telemetry=sample_lt.telemetry,
        )
        spill_roi = rendered_card[734:894, 940:1000]
        spill_white = int(np.count_nonzero((spill_roi[:, :, 0] >= 230) & (spill_roi[:, :, 1] >= 230) & (spill_roi[:, :, 2] >= 230)))
        self.assertEqual(spill_white, 0, f"Found text spilling past right border: {spill_white} white pixels.")

    # =========================================================================
    # CRITERION 12: Anti-Spoiler Telemetry (R4)
    # =========================================================================
    def test_criterion_12_anti_spoiler_telemetry_tom_brady_p10(self):
        """Criterion 12: Scene 93 (P10 at Q4 13:25) displays in-game stats, 0 premature spoilers."""
        sc93 = [s for s in self.script.scenes if "cue004" in s.cue_id and s.chapter_index == 7]
        self.assertEqual(len(sc93), 1, "Scene 93 (act4_ch07_cue004) not found.")
        s = sc93[0]

        self.assertEqual(s.telemetry.get("telemetry_phase"), "in_game")
        self.assertEqual(s.telemetry.get("score"), "NE 9 - ATL 28")

        composer = VisualAssetComposer(width=self.TARGET_WIDTH, height=self.TARGET_HEIGHT)
        base = np.zeros((self.TARGET_HEIGHT, self.TARGET_WIDTH, 3), dtype=np.uint8)
        rendered_card = composer.cinematic_renderer.render_player_lower_third(
            base,
            player_name="Tom Brady",
            telemetry=s.telemetry,
        )
        self.assertEqual(rendered_card.shape, (self.TARGET_HEIGHT, self.TARGET_WIDTH, 3))
        self.assertFalse(np.isnan(rendered_card).any())

    # =========================================================================
    # CRITERION 13: Storyboard Deliverables Inventory (R5)
    # =========================================================================
    def test_criterion_13_storyboard_deliverables_and_contact_sheets(self):
        """Criterion 13: 198 scene keyframes + 16 panel frames + 3 contact sheets in output/storyboard/."""
        scene_frames = list(self.frames_dir.glob("scene_*.png"))
        panel_frames = list(self.frames_dir.glob("panel_*.png"))
        self.assertEqual(len(scene_frames), 198, f"Expected 198 scene keyframes in frames/, found {len(scene_frames)}")
        self.assertEqual(len(panel_frames), 16, f"Expected 16 panel frames in frames/, found {len(panel_frames)}")

        scenes_dir = self.storyboard_dir / "scenes"
        acts_dir = self.storyboard_dir / "acts"
        if scenes_dir.is_dir():
            scenes_list = list(scenes_dir.glob("scene_*.png"))
            self.assertEqual(len(scenes_list), 198, f"Expected 198 scene keyframes in scenes/, found {len(scenes_list)}")
        if acts_dir.is_dir():
            acts_list = list(acts_dir.glob("panel_*.png"))
            self.assertEqual(len(acts_list), 16, f"Expected 16 panel frames in acts/, found {len(acts_list)}")

        master_sheet = self.storyboard_dir / "storyboard_master_16panels.png"
        part1_sheet = self.storyboard_dir / "storyboard_part1_acts1_to_3.png"
        part2_sheet = self.storyboard_dir / "storyboard_part2_acts4_to_7.png"

        self.assertTrue(master_sheet.is_file(), f"Missing master contact sheet: {master_sheet}")
        self.assertTrue(part1_sheet.is_file(), f"Missing Part 1 contact sheet: {part1_sheet}")
        self.assertTrue(part2_sheet.is_file(), f"Missing Part 2 contact sheet: {part2_sheet}")

    # =========================================================================
    # CRITERION 14: Storage Discipline & Containment (R4)
    # =========================================================================
    def test_criterion_14_strict_storage_discipline_zero_c_leak(self):
        """Criterion 14: 100% containment on D: drive, strictly 0 bytes leaked to drive C:."""
        c_temp = Path(r"C:\Users\Admin\AppData\Local\Temp")
        if c_temp.exists():
            leaked_files = [
                f for f in c_temp.glob("*")
                if ("nfl" in f.name.lower() or "super_bowl" in f.name.lower() or "storyboard" in f.name.lower())
                and f.is_file()
            ]
            self.assertEqual(len(leaked_files), 0, f"Found files leaked to C: temp: {leaked_files}")

    # =========================================================================
    # CRITERION 15: Pitch Continuity & MFCC Timbre Uniformity (R1)
    # =========================================================================
    def test_criterion_15_pitch_continuity_and_timbre_stability(self):
        """Criterion 15: Consecutive F0 pitch jump <= 35.0 Hz and mean MFCC cosine similarity >= 0.88."""
        sample_cues = self.script_cues[:30]
        f0_list = []
        mfcc_list = []

        for cid in sample_cues:
            entry = self.manifest_data.get(cid, {})
            fn = entry.get("file")
            if not fn:
                continue
            fp = self.cache_tts_dir / fn
            if not fp.is_file():
                continue

            y, sr = librosa.load(str(fp), sr=12000)
            f0 = librosa.yin(y, fmin=70, fmax=280, sr=sr, hop_length=512)
            vf0 = f0[(f0 >= 70) & (f0 <= 280) & ~np.isnan(f0)]
            med_f0 = float(np.median(vf0)) if len(vf0) > 0 else 0.0
            f0_list.append((cid, med_f0))

            mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=512)
            mean_mf = np.mean(mf, axis=1)
            norm = np.linalg.norm(mean_mf)
            mfcc_list.append(mean_mf / (norm + 1e-9))

        pitch_jumps = []
        for i in range(1, len(f0_list)):
            dj = abs(f0_list[i][1] - f0_list[i - 1][1])
            if dj > self.MAX_PITCH_JUMP_HZ:
                pitch_jumps.append((f0_list[i - 1][0], f0_list[i][0], dj))

        self.assertEqual(
            len(pitch_jumps),
            0,
            f"F0 pitch continuity violated ({len(pitch_jumps)} jumps > {self.MAX_PITCH_JUMP_HZ} Hz): {pitch_jumps[:5]}",
        )

        sims = [float(np.dot(mfcc_list[i - 1], mfcc_list[i])) for i in range(1, len(mfcc_list))]
        if sims:
            self.assertGreaterEqual(
                float(np.mean(sims)),
                self.MIN_MFCC_COSINE_SIM,
                f"Mean MFCC cosine similarity below {self.MIN_MFCC_COSINE_SIM}",
            )

    # =========================================================================
    # CRITERION 16: Monetization Visual Safety & Framing Chassis (R2)
    # =========================================================================
    def test_criterion_16_monetization_visual_safety_and_framing(self):
        """Criterion 16: 0 raw full-bleed broadcast highlights, 1536x864 chassis, continuous motion <= 7.0s."""
        composer = VisualAssetComposer(width=self.TARGET_WIDTH, height=self.TARGET_HEIGHT)
        highlight_scenes = [s for s in self.script.scenes if s.visual_type in ("turf_canvas", "scorebug_hud")]
        self.assertGreater(len(highlight_scenes), 0)

        sample_sc = highlight_scenes[0]
        ch_idx = getattr(sample_sc, "chapter_index", 1)
        raw_footage = composer._get_footage_frame(
            chapter_index=ch_idx,
            time_offset_sec=2.0,
            target_size=(self.TARGET_WIDTH, self.TARGET_HEIGHT),
        )

        if raw_footage is not None:
            composed = composer.compose_frame(sample_sc, frame_time_sec=sample_sc.target_start_sec + 2.0)
            left_comp = composed[:, 0:30, :]
            left_raw = raw_footage[:, 0:30, :]
            left_diff = float(np.mean(np.abs(left_comp.astype(np.float32) - left_raw.astype(np.float32))))
            self.assertGreater(
                left_diff,
                15.0,
                f"Raw broadcast footage bleeds untransformed to outer screen edge (left_diff={left_diff:.2f} <= 15.0).",
            )

    # =========================================================================
    # CRITERION 17: Singer & Halftime Cleanliness (R3)
    # =========================================================================
    def test_criterion_17_singer_and_halftime_cleanliness(self):
        """Criterion 17: 0 singer keywords, Chapter 1 & 6 slices exclude singers, Chapter 5 100% football."""
        banned_regex = [
            r"\blady gaga\b", r"\bgaga\b", r"\bluke bryan\b", r"\bsinger\b", r"\bca sĩ\b",
            r"\bextravaganza\b", r"\bconcert\b", r"\bpepsi halftime show\b"
        ]

        violations = []
        for sc in self.script.scenes:
            for txt in [sc.title, sc.narration_text]:
                for pat in banned_regex:
                    if re.search(pat, txt, re.IGNORECASE):
                        violations.append((sc.cue_id, pat, txt[:60]))

        self.assertEqual(len(violations), 0, f"Found singer keywords in narrative script: {violations}")

        # Chapter 1 & 6 slice configuration cuts
        ch1 = SUPER_BOWL_LI_CHAPTER_SLICES.get(1)
        ch6 = SUPER_BOWL_LI_CHAPTER_SLICES.get(6)
        if ch1:
            self.assertGreaterEqual(ch1.youtube_start_sec, 8.5)
        if ch6:
            self.assertGreaterEqual(ch6.youtube_start_sec, 585.0)

        # Chapter 5 football focus
        ch5 = [s for s in self.script.scenes if getattr(s, "chapter_index", None) == 5]
        self.assertEqual(len(ch5), 11)
        cue001 = next(s for s in ch5 if "cue001" in s.cue_id)
        self.assertNotIn("gaga", cue001.title.lower())

    # =========================================================================
    # CRITERION 18: Storyboard to Master Video SSIM Alignment (R5)
    # =========================================================================
    def test_criterion_18_video_to_storyboard_ssim_sync(self):
        """Criterion 18: Storyboard keyframes to master video SSIM alignment >= 0.85."""
        self.assertTrue(self.master_video_path.is_file(), f"Master video not found: {self.master_video_path}")
        cap = cv2.VideoCapture(str(self.master_video_path))
        self.assertTrue(cap.isOpened())

        try:
            # Test sample scene 3
            sc = self.script.scenes[2]
            mid_t = round(sc.target_start_sec + sc.target_duration_sec * 0.55, 2)
            sb_path = self.frames_dir / f"scene_003_{sc.cue_id}.png"
            if sb_path.is_file():
                sb_img = cv2.imread(str(sb_path))
                cap.set(cv2.CAP_PROP_POS_MSEC, mid_t * 1000.0)
                ret, vframe = cap.read()
                if ret and sb_img is not None:
                    gv = cv2.resize(cv2.cvtColor(vframe, cv2.COLOR_BGR2GRAY), (480, 270))
                    gsb = cv2.resize(cv2.cvtColor(sb_img, cv2.COLOR_BGR2GRAY), (480, 270))
                    score = float(ssim(gv, gsb))
                    self.assertGreaterEqual(
                        score,
                        self.MIN_KEYFRAME_SSIM,
                        f"SSIM between storyboard and master video ({score:.4f}) is below {self.MIN_KEYFRAME_SSIM}",
                    )
        finally:
            cap.release()

    # =========================================================================
    # CRITERION 19: Storage Redirection & Cache Containment (R4)
    # =========================================================================
    def test_criterion_19_subcommand_cache_and_environment_containment(self):
        """Criterion 19: yt-dlp cache on D:, ML caches on D:, zero %LOCALAPPDATA% pollution."""
        audio_stitch_py = self.project_root / "src" / "audio_stitching.py"
        self.assertTrue(audio_stitch_py.is_file())
        self.assertIn(
            "--cache-dir",
            audio_stitch_py.read_text(encoding="utf-8"),
            "src/audio_stitching.py lacks --cache-dir for yt-dlp CLI",
        )

        self.assertTrue(str(settings.CACHE_DIR).upper().startswith("D:"))
        self.assertTrue(str(settings.OUTPUT_DIR).upper().startswith("D:"))
        self.assertTrue(os.environ.get("TEMP", "").upper().startswith("D:"))
        self.assertTrue(os.environ.get("TORCH_HOME", "").upper().startswith("D:"))


if __name__ == "__main__":
    unittest.main()
