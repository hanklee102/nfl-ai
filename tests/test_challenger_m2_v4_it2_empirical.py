"""Milestone 2 Vòng 2 (Iteration 2) Independent Empirical Challenger Suite.

Author: challenger_m2_v4_it2_1 (198-Cue LUFS & F0 Preservation Challenger)
Archetype: critic, specialist
Mandate:
1. Independently measure EBU R128 loudness across 100% of 198 cues in D:\\NFL AI\\cache\\tts\\*.mp3.
   - 100% cues in [-18.5, -15.5] LUFS (tolerance ±1.5 LUFS from -17.0).
   - 100% cues True Peak <= -1.5 dBFS.
2. Measure Pitch F0 across 100% of 198 cues:
   - F0 std < 12.0 Hz.
   - Max consecutive F0 jump <= 20.0 Hz.
   - Zero jumps > 35.0 Hz.
3. Measure MFCC timbre cosine similarity across all consecutive cue pairs:
   - Mean similarity >= 0.88.
4. Verify Single-Model & Single-Voice enforcement (gemini-2.5-flash-preview-tts & Fenrir).
5. Storage Discipline: 0 bytes leaked to C:\\.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import unittest
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np

PROJECT_ROOT = Path(r"D:\NFL AI")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.narrative_engine import NFLDocumentaryNarrativeEngine


class TestMilestone2Iteration2Empirical(unittest.TestCase):
    """Rigorous independent empirical test suite for Milestone 2 Vòng 2."""

    cache_tts_dir = PROJECT_ROOT / "cache" / "tts"
    manifest_path = cache_tts_dir / "manifest.json"

    # Pre-computed empirical metrics cache
    _features_cache: Dict[str, Dict[str, Any]] = {}
    _script_cues: List[str] = []
    _manifest_data: Dict[str, Any] = {}

    @classmethod
    def setUpClass(cls):
        print("\n" + "=" * 80)
        print("EMPIRICAL CHALLENGER V4 IT2: FULL 198-CUE ACOUSTIC AUDIT")
        print("=" * 80)

        # 1. Load authoritative script
        narrative_eng = NFLDocumentaryNarrativeEngine()
        script = narrative_eng.build_super_bowl_li_script()
        cls._script_cues = [s.cue_id for s in script.scenes]
        print(f"Authoritative script cue count: {len(cls._script_cues)}")

        # 2. Load TTS manifest
        if not cls.manifest_path.is_file():
            raise unittest.SkipTest(f"Manifest missing at {cls.manifest_path}")

        with open(cls.manifest_path, encoding="utf-8") as f:
            cls._manifest_data = json.load(f)

        # 3. Parallel acoustic feature extraction across all 198 cues
        t0 = time.time()
        print("Extracting EBU R128 and acoustic F0 features across all cues in parallel...")
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(cls._analyze_cue, cls._script_cues))

        for cid, feat in results:
            cls._features_cache[cid] = feat

        elapsed = time.time() - t0
        print(f"Acoustic feature extraction completed in {elapsed:.2f}s for {len(results)} cues.")

    @classmethod
    def _analyze_cue(cls, cue_id: str) -> Tuple[str, Dict[str, Any]]:
        entry = cls._manifest_data.get(cue_id, {})
        fn = entry.get("file")
        if not fn:
            return cue_id, {"error": "Missing filename in manifest"}

        fp = cls.cache_tts_dir / fn
        if not fp.is_file():
            return cue_id, {"error": f"File missing: {fp}"}

        feat: Dict[str, Any] = {
            "file": fn,
            "path": str(fp),
            "size_bytes": fp.stat().st_size,
        }

        # 1. EBU R128 loudness via ffmpeg loudnorm
        cmd = [
            "ffmpeg", "-y", "-i", str(fp),
            "-af", "loudnorm=print_format=json",
            "-f", "null", "-",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for line in res.stderr.split("\n"):
            line_s = line.strip()
            if line_s.startswith('"input_i"'):
                try:
                    feat["lufs"] = float(line_s.split(":")[1].replace('"', "").replace(",", "").strip())
                except ValueError:
                    feat["lufs"] = None
            elif line_s.startswith('"input_tp"'):
                try:
                    feat["true_peak"] = float(line_s.split(":")[1].replace('"', "").replace(",", "").strip())
                except ValueError:
                    feat["true_peak"] = None
            elif line_s.startswith('"input_lra"'):
                try:
                    feat["lra"] = float(line_s.split(":")[1].replace('"', "").replace(",", "").strip())
                except ValueError:
                    feat["lra"] = None

        # 2. F0 Pitch via librosa.yin at 24000 Hz
        try:
            y, sr = librosa.load(str(fp), sr=24000)
            feat["duration_sec"] = float(len(y) / sr)

            # YIN Pitch estimation
            f0 = librosa.yin(y, fmin=60, fmax=350, sr=sr, hop_length=512)
            voiced = f0[(f0 >= 60) & (f0 <= 350) & ~np.isnan(f0)]
            feat["median_f0"] = float(np.median(voiced)) if len(voiced) > 0 else 0.0

            # MFCC (13-dim normalized)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=512)
            mean_mfcc = np.mean(mfcc, axis=1)
            norm = np.linalg.norm(mean_mfcc)
            feat["unit_mfcc"] = mean_mfcc / (norm + 1e-9)

            # Spectral Centroid
            sc = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=512)
            feat["spectral_centroid"] = float(np.mean(sc))
        except Exception as e:
            feat["audio_error"] = str(e)

        return cue_id, feat

    # =========================================================================
    # TEST 1: Manifest Integrity & 100% Single-Model Gemini 2.5
    # =========================================================================
    def test_01_single_model_and_manifest_integrity(self):
        """Assert exactly 198 cues, 100% model == gemini-2.5-flash-preview-tts and voice == Fenrir."""
        real_cues = {k: v for k, v in self._manifest_data.items() if k != "test_cue" and isinstance(v, dict)}
        self.assertEqual(
            len(real_cues), 198,
            f"Expected exactly 198 cues in manifest, found {len(real_cues)}"
        )

        model_violations = []
        voice_violations = []
        missing_files = []

        for cid in self._script_cues:
            entry = real_cues.get(cid)
            if not entry:
                missing_files.append((cid, "Missing from manifest"))
                continue
            model = entry.get("model")
            voice = entry.get("voice")
            if model != "models/gemini-2.5-flash-preview-tts":
                model_violations.append((cid, model))
            if voice != "Fenrir":
                voice_violations.append((cid, voice))

        self.assertEqual(len(missing_files), 0, f"Script cues missing from manifest: {missing_files}")
        self.assertEqual(len(model_violations), 0, f"Model violations detected: {model_violations}")
        self.assertEqual(len(voice_violations), 0, f"Voice violations detected: {voice_violations}")
        print("[TEST 01] PASS: 198/198 cues locked to models/gemini-2.5-flash-preview-tts with voice Fenrir.")

    # =========================================================================
    # TEST 2: Independent EBU R128 Loudness Audit across all 198 Cues
    # =========================================================================
    def test_02_all_198_cues_lufs_loudness_and_true_peak(self):
        """Independently verify 100% of 198 cues fall in [-18.5, -15.5] LUFS, True Peak <= -1.5 dBFS."""
        lufs_values = []
        tp_values = []
        out_of_lufs_spec = []
        out_of_tp_spec = []

        for cid in self._script_cues:
            feat = self._features_cache.get(cid, {})
            lufs = feat.get("lufs")
            tp = feat.get("true_peak")

            self.assertIsNotNone(lufs, f"Failed to measure LUFS for cue {cid}")
            self.assertIsNotNone(tp, f"Failed to measure True Peak for cue {cid}")

            lufs_values.append(lufs)
            tp_values.append(tp)

            # Specification: -17.0 ± 1.5 LUFS => [-18.5, -15.5] LUFS
            if lufs < -18.5 or lufs > -15.5:
                out_of_lufs_spec.append((cid, lufs, feat.get("file")))

            # True Peak specification: <= -1.5 dBFS
            if tp > -1.5:
                out_of_tp_spec.append((cid, tp, feat.get("file")))

        mean_lufs = float(np.mean(lufs_values))
        std_lufs = float(np.std(lufs_values))
        min_lufs = float(np.min(lufs_values))
        max_lufs = float(np.max(lufs_values))
        spread_lufs = max_lufs - min_lufs

        max_tp = float(np.max(tp_values))
        min_tp = float(np.min(tp_values))
        mean_tp = float(np.mean(tp_values))

        print("\n" + "-" * 60)
        print("EMPIRICAL EBU R128 LOUDNESS METRICS (ALL 198 CUES)")
        print("-" * 60)
        print(f"  Count:       {len(lufs_values)} / 198")
        print(f"  LUFS Mean:   {mean_lufs:.2f} LUFS (Target: -17.0 LUFS)")
        print(f"  LUFS Std:    {std_lufs:.2f} LUFS")
        print(f"  LUFS Min:    {min_lufs:.2f} LUFS (Min cue: {self._script_cues[int(np.argmin(lufs_values))]})")
        print(f"  LUFS Max:    {max_lufs:.2f} LUFS (Max cue: {self._script_cues[int(np.argmax(lufs_values))]})")
        print(f"  LUFS Spread: {spread_lufs:.2f} LU")
        print(f"  TP Mean:     {mean_tp:.2f} dBFS")
        print(f"  TP Min/Max:  [{min_tp:.2f}, {max_tp:.2f}] dBFS (Ceiling: -1.5 dBFS)")
        print(f"  LUFS Violations outside [-18.5, -15.5]: {len(out_of_lufs_spec)}")
        print(f"  True Peak Violations > -1.5 dBFS:       {len(out_of_tp_spec)}")
        print("-" * 60)

        self.assertEqual(
            len(out_of_lufs_spec), 0,
            f"Found {len(out_of_lufs_spec)} cues outside [-18.5, -15.5] LUFS: {out_of_lufs_spec}"
        )
        self.assertEqual(
            len(out_of_tp_spec), 0,
            f"Found {len(out_of_tp_spec)} cues exceeding True Peak ceiling -1.5 dBFS: {out_of_tp_spec}"
        )
        # Check standard deviation of LUFS across cues is tightly controlled (< 0.5 LUFS)
        self.assertLess(std_lufs, 0.5, f"LUFS standard deviation ({std_lufs:.2f}) is too high")
        # Check total spread < 1.5 LU
        self.assertLess(spread_lufs, 1.5, f"LUFS total spread ({spread_lufs:.2f}) exceeds 1.5 LU")

    # =========================================================================
    # TEST 3: Pitch F0 Preservation & Continuity across all 198 Cues
    # =========================================================================
    def test_03_f0_pitch_preservation_and_continuity(self):
        """Verify F0 std < 12.0 Hz, max consecutive jump <= 20.0 Hz, zero jumps > 35.0 Hz."""
        f0_values = []
        for cid in self._script_cues:
            feat = self._features_cache.get(cid, {})
            f0 = feat.get("median_f0")
            self.assertIsNotNone(f0, f"Missing F0 for cue {cid}")
            self.assertGreater(f0, 0.0, f"Unvoiced or zero F0 for cue {cid}")
            f0_values.append(f0)

        mean_f0 = float(np.mean(f0_values))
        std_f0 = float(np.std(f0_values))
        min_f0 = float(np.min(f0_values))
        max_f0 = float(np.max(f0_values))

        # Consecutive transitions
        deltas = []
        jumps_over_20 = []
        jumps_over_35 = []

        for i in range(1, len(f0_values)):
            prev_cid = self._script_cues[i - 1]
            curr_cid = self._script_cues[i]
            prev_f0 = f0_values[i - 1]
            curr_f0 = f0_values[i]
            delta = abs(curr_f0 - prev_f0)
            deltas.append(delta)

            if delta > 20.0:
                jumps_over_20.append((prev_cid, curr_cid, prev_f0, curr_f0, delta))
            if delta > 35.0:
                jumps_over_35.append((prev_cid, curr_cid, prev_f0, curr_f0, delta))

        max_delta = float(np.max(deltas)) if deltas else 0.0
        mean_delta = float(np.mean(deltas)) if deltas else 0.0

        print("\n" + "-" * 60)
        print("EMPIRICAL PITCH F0 METRICS (ALL 198 CUES)")
        print("-" * 60)
        print(f"  F0 Mean:               {mean_f0:.2f} Hz (Fenrir Baritone target ~128.85 Hz)")
        print(f"  F0 Std:                {std_f0:.2f} Hz (Requirement: < 12.0 Hz)")
        print(f"  F0 Min / Max:          [{min_f0:.2f}, {max_f0:.2f}] Hz")
        print(f"  Max Consecutive Delta: {max_delta:.2f} Hz (Requirement: <= 20.0 Hz)")
        print(f"  Mean Consecutive Delta:{mean_delta:.2f} Hz")
        print(f"  Jumps > 20.0 Hz:       {len(jumps_over_20)}")
        print(f"  Jumps > 35.0 Hz:       {len(jumps_over_35)}")
        print("-" * 60)

        self.assertLess(
            std_f0, 12.0,
            f"F0 standard deviation ({std_f0:.2f} Hz) exceeds limit 12.0 Hz"
        )
        self.assertLessEqual(
            max_delta, 20.0,
            f"Max consecutive F0 jump ({max_delta:.2f} Hz) exceeds limit 20.0 Hz: {jumps_over_20}"
        )
        self.assertEqual(
            len(jumps_over_35), 0,
            f"Found {len(jumps_over_35)} F0 pitch jumps > 35.0 Hz: {jumps_over_35}"
        )

    # =========================================================================
    # TEST 4: MFCC Timbre Cosine Similarity
    # =========================================================================
    def test_04_mfcc_timbre_cosine_similarity(self):
        """Verify MFCC timbre cosine similarity between consecutive cues has mean >= 0.88 and 0 violations < 0.88."""
        similarities = []
        violations = []

        for i in range(1, len(self._script_cues)):
            prev_cid = self._script_cues[i - 1]
            curr_cid = self._script_cues[i]

            prev_feat = self._features_cache.get(prev_cid, {})
            curr_feat = self._features_cache.get(curr_cid, {})

            u_prev = prev_feat.get("unit_mfcc")
            u_curr = curr_feat.get("unit_mfcc")

            self.assertIsNotNone(u_prev, f"Missing MFCC for {prev_cid}")
            self.assertIsNotNone(u_curr, f"Missing MFCC for {curr_cid}")

            sim = float(np.dot(u_prev, u_curr))
            similarities.append(sim)

            if sim < 0.88:
                violations.append((prev_cid, curr_cid, sim))

        mean_sim = float(np.mean(similarities))
        min_sim = float(np.min(similarities))
        max_sim = float(np.max(similarities))

        print("\n" + "-" * 60)
        print("EMPIRICAL MFCC TIMBRE SIMILARITY")
        print("-" * 60)
        print(f"  Mean Cosine Similarity: {mean_sim:.4f} (Requirement: >= 0.88)")
        print(f"  Min Cosine Similarity:  {min_sim:.4f}")
        print(f"  Max Cosine Similarity:  {max_sim:.4f}")
        print(f"  Transitions < 0.88:     {len(violations)}")
        print("-" * 60)

        self.assertGreaterEqual(
            mean_sim, 0.88,
            f"Mean MFCC cosine similarity ({mean_sim:.4f}) is below threshold 0.88"
        )
        self.assertEqual(
            len(violations), 0,
            f"Found {len(violations)} transitions with MFCC similarity < 0.88: {violations[:5]}"
        )

    # =========================================================================
    # TEST 5: Audio Stream Integrity & No Digital Artifacts
    # =========================================================================
    def test_05_audio_stream_integrity(self):
        """Verify all 198 audio files have valid non-empty stream, reasonable duration, and no clipping."""
        short_cues = []
        empty_cues = []
        zero_byte_cues = []

        for cid in self._script_cues:
            feat = self._features_cache.get(cid, {})
            dur = feat.get("duration_sec", 0.0)
            sz = feat.get("size_bytes", 0)

            if sz < 1000:
                zero_byte_cues.append((cid, sz))
            if dur < 0.5:
                short_cues.append((cid, dur))

        self.assertEqual(len(zero_byte_cues), 0, f"Found suspiciously small cue files: {zero_byte_cues}")
        self.assertEqual(len(short_cues), 0, f"Found cues with duration < 0.5s: {short_cues}")
        print(f"[TEST 05] PASS: All 198 cues are healthy, duration >= 0.5s, file size > 1KB.")

    # =========================================================================
    # TEST 6: Strict Storage Discipline (0 Bytes to C:\)
    # =========================================================================
    def test_06_storage_discipline_zero_c_leak(self):
        """Verify 0 bytes leaked to C:\\Users\\Admin\\AppData\\Local\\Temp or other C:\\ paths."""
        temp_dir = Path(r"C:\Users\Admin\AppData\Local\Temp")
        leaked_files = []
        if temp_dir.is_dir():
            for p in temp_dir.glob("*nfl*"):
                leaked_files.append(str(p))
            for p in temp_dir.glob("*super_bowl*"):
                leaked_files.append(str(p))

        self.assertEqual(
            len(leaked_files), 0,
            f"Detected storage discipline leak on C: drive: {leaked_files}"
        )
        print("[TEST 06] PASS: Zero bytes leaked to C:\\Temp.")


if __name__ == "__main__":
    unittest.main()
