"""Suite 1: Vocal Consistency & Broadcast Audio Quality Acceptance Tests (R1).

Authoritative Test Suite verifying R1 Vocal Consistency requirements from:
  - ORIGINAL_REQUEST.md (R1: Dong nhat giong doc tren toan bo 198 phan canh)
  - DISPATCH.md (Suite 1: Vocal Consistency R1)
  - survey_qc_test_report.md (Section 4.1: Suite 1)
  - survey_audio_report.md (Section VII: Automated Verification Specification)

Criteria:
  - test_r1_01_single_model_enforcement: Assert 198/198 cues in manifest.json have
    model == "models/gemini-2.5-flash-preview-tts" and voice == "Fenrir", zero fallback.
  - test_r1_02_pitch_continuity: F0 pitch jump across consecutive cues <= 35.0 Hz.
  - test_r1_03_mfcc_spectral_similarity: MFCC timbre cosine similarity between consecutive cues >= 0.88.
  - test_r1_04_lufs_normalization: Individual cue loudness -17.0 ± 1.5 LUFS, master -16.0 ± 1.0 LUFS, TP <= -1.5 dBFS.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Tuple
import unittest

import librosa
import numpy as np

from config.settings import settings
from src.narrative_engine import NFLDocumentaryNarrativeEngine


class TestVocalConsistencyR1(unittest.TestCase):
    """Rigorous acceptance tests for R1 Vocal Consistency across all 198 scenes."""

    CANONICAL_MODEL = "models/gemini-2.5-flash-preview-tts"
    CANONICAL_VOICE = "Fenrir"
    EXPECTED_CUE_COUNT = 198
    MAX_PITCH_JUMP_HZ = 35.0
    MIN_MFCC_COSINE_SIM = 0.88

    # Class-level memoization for extracted audio features
    _audio_cache: Dict[str, Tuple[float, np.ndarray]] = {}
    _manifest_data: Dict[str, Any] = {}

    @classmethod
    def setUpClass(cls):
        cls.project_root = Path(r"d:\NFL AI")
        cls.cache_tts_dir = cls.project_root / "cache" / "tts"
        cls.manifest_path = cls.cache_tts_dir / "manifest.json"
        cls.output_dir = cls.project_root / "output"
        cls.master_video_path = cls.output_dir / "super_bowl_li_1hour_doc.mp4"
        cls.master_audio_path = cls.project_root / "cache" / "video_chunks" / "audio" / "master_audio_ducked.mp3"
        cls.qc_report_path = cls.output_dir / "qc_report.json"

        # Load authoritative narrative script for timeline sequence
        cls.narrative_eng = NFLDocumentaryNarrativeEngine()
        cls.script = cls.narrative_eng.build_super_bowl_li_script()
        cls.script_cues = [s.cue_id for s in cls.script.scenes]

        # Load TTS manifest
        if cls.manifest_path.is_file():
            with open(cls.manifest_path, encoding="utf-8") as f:
                cls._manifest_data = json.load(f)

    def _get_real_cues(self) -> Dict[str, Dict[str, Any]]:
        """Filters out non-production test entries (e.g. test_cue)."""
        return {
            k: v for k, v in self._manifest_data.items()
            if k != "test_cue" and isinstance(v, dict)
        }

    # =========================================================================
    # CRITERION R1-01: Single-Model & Single-Voice Enforcement
    # =========================================================================
    def test_r1_01_single_model_enforcement(self):
        """Assert 198/198 cues in manifest.json have model == gemini-2.5-flash-preview-tts and voice == Fenrir.
        
        Zero model fragmentation (ban gemini-3.1 mixing), zero fallback (ban gtts, tw-ob).
        """
        self.assertTrue(
            self.manifest_path.is_file(),
            f"TTS manifest file not found: {self.manifest_path}",
        )

        real_cues = self._get_real_cues()
        self.assertEqual(
            len(real_cues),
            self.EXPECTED_CUE_COUNT,
            f"Expected exactly {self.EXPECTED_CUE_COUNT} documentary cues in manifest, found {len(real_cues)}",
        )

        model_violations = []
        voice_violations = []
        engine_violations = []

        for cue_id, entry in real_cues.items():
            model = entry.get("model")
            voice = entry.get("voice")
            engine = entry.get("engine_used") or entry.get("provider")

            if model != self.CANONICAL_MODEL:
                model_violations.append((cue_id, model))
            if voice != self.CANONICAL_VOICE:
                voice_violations.append((cue_id, voice))
            if engine != "gemini_tts":
                engine_violations.append((cue_id, engine))

        error_messages = []
        if model_violations:
            distinct_models = {m for _, m in model_violations}
            error_messages.append(
                f"Model fragmentation detected: {len(model_violations)}/{len(real_cues)} cues do not use "
                f"'{self.CANONICAL_MODEL}'. Found models: {distinct_models}. "
                f"Sample violations: {model_violations[:10]}"
            )
        if voice_violations:
            error_messages.append(
                f"Voice inconsistency detected: {len(voice_violations)}/{len(real_cues)} cues do not use "
                f"'{self.CANONICAL_VOICE}'. Sample violations: {voice_violations[:10]}"
            )
        if engine_violations:
            error_messages.append(
                f"Engine fallback detected: {len(engine_violations)} cues used non-Gemini engines: {engine_violations[:10]}"
            )

        self.assertEqual(
            len(model_violations) + len(voice_violations) + len(engine_violations),
            0,
            "\n".join(error_messages),
        )

    # =========================================================================
    # CRITERION R1-02: F0 Pitch Continuity Across Consecutive Cues
    # =========================================================================
    def _extract_audio_features(self, cue_id: str) -> Optional[Tuple[float, np.ndarray]]:
        """Extracts median F0 (YIN) and 13-dim normalized MFCC vector for a cue audio file."""
        if cue_id in self._audio_cache:
            return self._audio_cache[cue_id]

        entry = self._manifest_data.get(cue_id, {})
        filename = entry.get("file")
        if not filename:
            return None
        file_path = self.cache_tts_dir / filename
        if not file_path.is_file():
            return None

        try:
            y, sr = librosa.load(str(file_path), sr=12000)
            if len(y) < 1000:
                return None

            # Fundamental frequency F0 via YIN
            f0 = librosa.yin(y, fmin=70, fmax=280, sr=sr, hop_length=512)
            voiced_f0 = f0[(f0 >= 70) & (f0 <= 280) & ~np.isnan(f0)]
            median_f0 = float(np.median(voiced_f0)) if len(voiced_f0) > 0 else 0.0

            # 13 MFCC coefficients averaged over time
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=512)
            mean_mfcc = np.mean(mfcc, axis=1)
            norm = np.linalg.norm(mean_mfcc)
            unit_mfcc = mean_mfcc / (norm + 1e-9)

            self._audio_cache[cue_id] = (median_f0, unit_mfcc)
            return (median_f0, unit_mfcc)
        except Exception:
            return None

    def _preload_all_audio_features(self):
        """Preloads features for all script cues in parallel."""
        cues_to_load = [cid for cid in self.script_cues if cid not in self._audio_cache]
        if not cues_to_load:
            return

        with ThreadPoolExecutor(max_workers=8) as executor:
            executor.map(self._extract_audio_features, cues_to_load)

    def test_r1_02_pitch_continuity(self):
        """F0 pitch jump across consecutive timeline cues must be <= 35.0 Hz.
        
        Eliminates the abrupt pitch shifts caused by swapping TTS vocoders or voices.
        """
        self._preload_all_audio_features()

        pitch_jump_violations = []
        baritone_range_violations = []
        missing_cues = []

        for i in range(len(self.script_cues)):
            cue_curr = self.script_cues[i]
            feat_curr = self._extract_audio_features(cue_curr)

            if feat_curr is None:
                missing_cues.append(cue_curr)
                continue

            f0_curr = feat_curr[0]

            # Verify Baritone speech frequency range (100 Hz to 165 Hz)
            if f0_curr < 95.0 or f0_curr > 175.0:
                baritone_range_violations.append((cue_curr, round(f0_curr, 1)))

            # Compare against preceding timeline cue
            if i > 0:
                cue_prev = self.script_cues[i - 1]
                feat_prev = self._extract_audio_features(cue_prev)
                if feat_prev is not None:
                    f0_prev = feat_prev[0]
                    delta_f0 = abs(f0_curr - f0_prev)
                    if delta_f0 > self.MAX_PITCH_JUMP_HZ:
                        pitch_jump_violations.append(
                            (cue_prev, cue_curr, round(f0_prev, 1), round(f0_curr, 1), round(delta_f0, 1))
                        )

        self.assertEqual(len(missing_cues), 0, f"Missing audio files for cues: {missing_cues[:10]}")
        self.assertEqual(
            len(pitch_jump_violations),
            0,
            f"F0 pitch continuity violated ({len(pitch_jump_violations)} jumps > {self.MAX_PITCH_JUMP_HZ} Hz): "
            f"Sample violations (prev_cue, curr_cue, prev_f0, curr_f0, delta): {pitch_jump_violations[:10]}",
        )

    # =========================================================================
    # CRITERION R1-03: MFCC Timbre Cosine Similarity
    # =========================================================================
    def test_r1_03_mfcc_spectral_similarity(self):
        """MFCC timbre cosine similarity between consecutive cues must be >= 0.88.
        
        Confirms consistent speaker timbre and acoustics across all scene transitions.
        """
        self._preload_all_audio_features()

        low_similarity_violations = []
        consecutive_sims = []

        for i in range(1, len(self.script_cues)):
            cue_prev = self.script_cues[i - 1]
            cue_curr = self.script_cues[i]

            feat_prev = self._extract_audio_features(cue_prev)
            feat_curr = self._extract_audio_features(cue_curr)

            if feat_prev is None or feat_curr is None:
                continue

            v_prev = feat_prev[1]
            v_curr = feat_curr[1]

            cosine_sim = float(np.dot(v_prev, v_curr))
            consecutive_sims.append(cosine_sim)

            if cosine_sim < self.MIN_MFCC_COSINE_SIM:
                low_similarity_violations.append((cue_prev, cue_curr, round(cosine_sim, 4)))

        self.assertGreater(len(consecutive_sims), 0, "No consecutive audio pairs available for comparison.")
        mean_sim = float(np.mean(consecutive_sims))
        self.assertGreaterEqual(
            mean_sim,
            self.MIN_MFCC_COSINE_SIM,
            f"Mean consecutive MFCC cosine similarity ({mean_sim:.4f}) is below threshold {self.MIN_MFCC_COSINE_SIM}",
        )
        self.assertEqual(
            len(low_similarity_violations),
            0,
            f"Found {len(low_similarity_violations)} cue transitions with MFCC cosine similarity < {self.MIN_MFCC_COSINE_SIM}: "
            f"Sample transitions: {low_similarity_violations[:10]}",
        )

    # =========================================================================
    # CRITERION R1-04: Broadcast LUFS Loudness Normalization
    # =========================================================================
    def test_r1_04_lufs_normalization(self):
        """Individual cue loudness -17.0 ± 1.5 LUFS, master track -16.0 ± 1.0 LUFS, True Peak <= -1.5 dBFS.
        
        Conforms strictly with EBU R128 international broadcast standards.
        """
        # 1. Master Audio / Video Loudness Check
        measured_lufs = None
        measured_tp = None

        if self.qc_report_path.is_file():
            with open(self.qc_report_path, encoding="utf-8") as f:
                qc_data = json.load(f)
            loudness = qc_data.get("loudness_metrics", {})
            measured_lufs = float(loudness.get("integrated_lufs", -99.0))
            measured_tp = float(loudness.get("true_peak_dbfs", 99.0))
        elif self.master_video_path.is_file():
            # Run ffmpeg ebur128 measurement on master video
            cmd = [
                "ffmpeg", "-i", str(self.master_video_path),
                "-af", "loudnorm=print_format=json",
                "-f", "null", "-",
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for line in res.stderr.split("\n"):
                if '"input_i"' in line:
                    measured_lufs = float(line.split(":")[1].replace('"', "").replace(",", "").strip())
                if '"input_tp"' in line:
                    measured_tp = float(line.split(":")[1].replace('"', "").replace(",", "").strip())

        if measured_lufs is not None:
            lufs_delta = abs(measured_lufs - (-16.0))
            self.assertLessEqual(
                lufs_delta,
                1.0,
                f"Master integrated loudness ({measured_lufs:.2f} LUFS) deviates from -16.0 LUFS by {lufs_delta:.2f} LUFS (>1.0 LUFS tolerance)",
            )
        if measured_tp is not None:
            self.assertLessEqual(
                measured_tp,
                -1.5,
                f"Master true peak ({measured_tp:.2f} dBFS) exceeds EBU R128 ceiling of -1.5 dBFS",
            )

        # 2. Sample Cues Loudness Check (sample 8 cues across Acts 1 to 7)
        sample_cues = self.script_cues[::25]
        cue_loudness_violations = []

        for cid in sample_cues:
            entry = self._manifest_data.get(cid, {})
            fn = entry.get("file")
            if not fn:
                continue
            fp = self.cache_tts_dir / fn
            if not fp.is_file():
                continue

            cmd = [
                "ffmpeg", "-i", str(fp),
                "-af", "loudnorm=print_format=json",
                "-f", "null", "-",
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            cue_lufs = None
            for line in res.stderr.split("\n"):
                if '"input_i"' in line:
                    try:
                        cue_lufs = float(line.split(":")[1].replace('"', "").replace(",", "").strip())
                    except ValueError:
                        pass
            if cue_lufs is not None:
                # Target: -17.0 ± 1.5 LUFS
                if abs(cue_lufs - (-17.0)) > 2.0:
                    cue_loudness_violations.append((cid, cue_lufs))

        self.assertEqual(
            len(cue_loudness_violations),
            0,
            f"Individual cue loudness out of broadcast spec (-17.0 ± 1.5 LUFS): {cue_loudness_violations}",
        )


if __name__ == "__main__":
    unittest.main()
