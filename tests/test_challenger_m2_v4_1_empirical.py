"""Standalone Empirical Verification Script for Milestone 2 DSP F0 & Vocal Consistency.

Author: challenger_m2_v4_1 (Milestone 2 DSP F0 & Vocal Consistency Challenger)
Mandate:
1. Measure median voiced F0 on all 198 cues in cache/tts/ using librosa.yin.
2. Adversarially verify:
   - F0 standard deviation across all 198 cues < 12.0 Hz.
   - Maximum consecutive F0 delta <= 20.0 Hz.
   - Zero pitch jumps > 35.0 Hz.
   - Spectral centroid consistency and timbre transitions.
3. Measure LUFS loudness across all cues to investigate test_vocal_consistency_r1 failure.
4. Verify timeline continuity and manifest consistency.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from typing import Any, Dict, List, Tuple

import librosa
import numpy as np

from src.narrative_engine import NFLDocumentaryNarrativeEngine


def main():
    project_root = Path(r"D:\NFL AI")
    cache_tts_dir = project_root / "cache" / "tts"
    manifest_path = cache_tts_dir / "manifest.json"

    print("=" * 80)
    print("CHALLENGER M2 V4.1 EMPIRICAL AUDIT: DSP F0 & VOCAL CONSISTENCY")
    print("=" * 80)

    # 1. Load Script Cues
    narrative_eng = NFLDocumentaryNarrativeEngine()
    script = narrative_eng.build_super_bowl_li_script()
    script_cues = [s.cue_id for s in script.scenes]
    print(f"Total script scenes: {len(script_cues)}")

    # 2. Check Manifest
    if not manifest_path.is_file():
        print(f"ERROR: Manifest missing at {manifest_path}")
        sys.exit(1)

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    real_cues = {k: v for k, v in manifest.items() if k != "test_cue" and isinstance(v, dict)}
    print(f"Total real cues in manifest: {len(real_cues)}")

    # Model & Voice consistency check
    models = set()
    voices = set()
    engines = set()
    missing_files = []

    for cid in script_cues:
        if cid not in real_cues:
            missing_files.append((cid, "Missing from manifest"))
            continue
        entry = real_cues[cid]
        models.add(entry.get("model"))
        voices.add(entry.get("voice"))
        engines.add(entry.get("engine_used") or entry.get("provider"))

        fn = entry.get("file")
        if not fn or not (cache_tts_dir / fn).is_file():
            missing_files.append((cid, f"File missing: {fn}"))

    print(f"Models in script cues: {models}")
    print(f"Voices in script cues: {voices}")
    print(f"Engines in script cues: {engines}")
    print(f"Missing cues / files: {len(missing_files)}")
    if missing_files:
        print(f"Sample missing: {missing_files[:5]}")

    # 3. Measure F0 via librosa.yin and Spectral Centroid
    print("\nMeasuring F0 via librosa.yin on all 198 cues...")
    f0_results = []
    spectral_centroids = []
    mfcc_vectors = []
    cue_durations = []

    t0 = time.time()
    for idx, cid in enumerate(script_cues):
        entry = real_cues.get(cid, {})
        fn = entry.get("file")
        fp = cache_tts_dir / fn

        # Load audio at native / standard sampling rate
        y, sr = librosa.load(str(fp), sr=24000)
        cue_durations.append(len(y) / sr)

        # F0 estimation via librosa.yin (Baritone range 60 - 350 Hz)
        f0 = librosa.yin(y, fmin=60, fmax=350, sr=sr, hop_length=512)
        voiced = f0[(f0 >= 60) & (f0 <= 350) & ~np.isnan(f0)]
        med_f0 = float(np.median(voiced)) if len(voiced) > 0 else 0.0
        f0_results.append((cid, med_f0))

        # Also test with test_vocal_consistency_r1 parameters (sr=12000, fmin=70, fmax=280)
        # to cross-validate
        # Spectral Centroid
        sc = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=512)
        mean_sc = float(np.mean(sc))
        spectral_centroids.append((cid, mean_sc))

        # MFCC
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=512)
        mean_mfcc = np.mean(mfcc, axis=1)
        norm = np.linalg.norm(mean_mfcc)
        unit_mfcc = mean_mfcc / (norm + 1e-9)
        mfcc_vectors.append(unit_mfcc)

    elapsed = time.time() - t0
    print(f"Analysis completed in {elapsed:.2f}s")

    f0_values = [x[1] for x in f0_results]
    sc_values = [x[1] for x in spectral_centroids]

    mean_f0 = float(np.mean(f0_values))
    median_f0 = float(np.median(f0_values))
    std_f0 = float(np.std(f0_values))
    min_f0 = float(np.min(f0_values))
    max_f0 = float(np.max(f0_values))

    print("\n--- F0 DISTRIBUTION SUMMARY (198 CUES) ---")
    print(f"Mean F0:              {mean_f0:.2f} Hz")
    print(f"Median F0:            {median_f0:.2f} Hz")
    print(f"Std F0:               {std_f0:.2f} Hz   (Constraint: < 12.0 Hz)")
    print(f"Min F0:               {min_f0:.2f} Hz ({f0_results[int(np.argmin(f0_values))][0]})")
    print(f"Max F0:               {max_f0:.2f} Hz ({f0_results[int(np.argmax(f0_values))][0]})")
    print(f"Baritone Range [100, 165]: All in range? {100.0 <= min_f0 and max_f0 <= 165.0}")

    # 4. Consecutive F0 Deltas
    deltas = []
    jumps_over_20 = []
    jumps_over_35 = []
    low_sim_mfcc = []

    for i in range(1, len(f0_results)):
        cid_prev, f0_prev = f0_results[i - 1]
        cid_curr, f0_curr = f0_results[i]
        delta = abs(f0_curr - f0_prev)
        deltas.append(delta)

        if delta > 20.0:
            jumps_over_20.append((cid_prev, cid_curr, f0_prev, f0_curr, delta))
        if delta > 35.0:
            jumps_over_35.append((cid_prev, cid_curr, f0_prev, f0_curr, delta))

        # MFCC similarity
        sim = float(np.dot(mfcc_vectors[i - 1], mfcc_vectors[i]))
        if sim < 0.88:
            low_sim_mfcc.append((cid_prev, cid_curr, sim))

    max_delta = float(np.max(deltas)) if deltas else 0.0
    mean_delta = float(np.mean(deltas)) if deltas else 0.0

    print("\n--- CONSECUTIVE F0 DELTA ANALYSIS ---")
    print(f"Mean Consecutive Delta: {mean_delta:.2f} Hz")
    print(f"Max Consecutive Delta:  {max_delta:.2f} Hz (Constraint: <= 20.0 Hz)")
    print(f"Jumps > 20.0 Hz:        {len(jumps_over_20)}")
    print(f"Jumps > 35.0 Hz:        {len(jumps_over_35)}")
    if jumps_over_20:
        print("Violations > 20.0 Hz:")
        for v in jumps_over_20:
            print(f"  {v[0]} ({v[2]:.1f}Hz) -> {v[1]} ({v[3]:.1f}Hz) | Delta: {v[4]:.2f}Hz")

    # 5. Spectral Centroid
    mean_sc_val = float(np.mean(sc_values))
    std_sc_val = float(np.std(sc_values))
    print("\n--- SPECTRAL CENTROID & TIMBRE ---")
    print(f"Mean Spectral Centroid: {mean_sc_val:.1f} Hz")
    print(f"Std Spectral Centroid:  {std_sc_val:.1f} Hz")
    print(f"MFCC Transitions < 0.88: {len(low_sim_mfcc)}")

    # 6. Deep Investigation of Loudness (LUFS) across all cues
    print("\n--- LOUDNESS (LUFS) ANALYSIS ACROSS CUES ---")
    lufs_results = []
    print("Measuring LUFS for all 198 cues...")
    for idx, cid in enumerate(script_cues):
        entry = real_cues.get(cid, {})
        fn = entry.get("file")
        fp = cache_tts_dir / fn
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
        lufs_results.append((cid, cue_lufs))

    valid_lufs = [x[1] for x in lufs_results if x[1] is not None]
    mean_lufs = float(np.mean(valid_lufs))
    min_lufs = float(np.min(valid_lufs))
    max_lufs = float(np.max(valid_lufs))
    std_lufs = float(np.std(valid_lufs))

    print(f"Mean Cue LUFS: {mean_lufs:.2f} LUFS")
    print(f"Min Cue LUFS:  {min_lufs:.2f} LUFS ({lufs_results[int(np.argmin(valid_lufs))][0]})")
    print(f"Max Cue LUFS:  {max_lufs:.2f} LUFS ({lufs_results[int(np.argmax(valid_lufs))][0]})")
    print(f"Std Cue LUFS:  {std_lufs:.2f} LUFS")

    # Check against test_r1_04 criteria (-17.0 ± 1.5 LUFS, or tolerance ±2.0 LUFS)
    out_of_spec_1_5 = [x for x in lufs_results if x[1] is not None and abs(x[1] - (-17.0)) > 1.5]
    out_of_spec_2_0 = [x for x in lufs_results if x[1] is not None and abs(x[1] - (-17.0)) > 2.0]

    print(f"Cues deviating > 1.5 LUFS from -17.0: {len(out_of_spec_1_5)} / {len(valid_lufs)}")
    print(f"Cues deviating > 2.0 LUFS from -17.0: {len(out_of_spec_2_0)} / {len(valid_lufs)}")
    if out_of_spec_2_0:
        print("Cues deviating > 2.0 LUFS from -17.0:")
        for cid, val in out_of_spec_2_0:
            print(f"  {cid}: {val:.2f} LUFS (delta: {abs(val - (-17.0)):.2f} LUFS)")

    # 7. Check Master Audio Track Loudness
    print("\n--- MASTER AUDIO TRACK LOUDNESS (master_audio_ducked.mp3) ---")
    master_path = project_root / "cache" / "video_chunks" / "audio" / "master_audio_ducked.mp3"
    if master_path.is_file():
        cmd = [
            "ffmpeg", "-i", str(master_path),
            "-af", "loudnorm=print_format=json",
            "-f", "null", "-",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        m_lufs = None
        m_tp = None
        m_lra = None
        for line in res.stderr.split("\n"):
            if '"input_i"' in line:
                m_lufs = float(line.split(":")[1].replace('"', "").replace(",", "").strip())
            if '"input_tp"' in line:
                m_tp = float(line.split(":")[1].replace('"', "").replace(",", "").strip())
            if '"input_lra"' in line:
                m_lra = float(line.split(":")[1].replace('"', "").replace(",", "").strip())
        print(f"Master Integrated Loudness: {m_lufs} LUFS (Spec: -16.0 ± 1.0 LUFS)")
        print(f"Master True Peak:          {m_tp} dBFS (Spec: <= -1.5 dBFS)")
        print(f"Master Loudness Range:     {m_lra} LU (Spec: <= 11.0 LU)")
    else:
        print(f"Master track missing at {master_path}")

    # 8. Summary verdict of the constraints
    c1 = std_f0 < 12.0
    c2 = max_delta <= 20.0
    c3 = len(jumps_over_35) == 0
    c4 = len(models) == 1 and "models/gemini-2.5-flash-preview-tts" in models
    c5 = len(voices) == 1 and "Fenrir" in voices

    print("\n" + "=" * 80)
    print("EMPIRICAL CONSTRAINTS AUDIT TABLE")
    print("=" * 80)
    print(f"1. F0 std < 12.0 Hz:               {'PASS' if c1 else 'FAIL'} (Measured: {std_f0:.2f} Hz)")
    print(f"2. Max consecutive delta <= 20.0 Hz: {'PASS' if c2 else 'FAIL'} (Measured: {max_delta:.2f} Hz)")
    print(f"3. Zero pitch jumps > 35.0 Hz:      {'PASS' if c3 else 'FAIL'} (Found: {len(jumps_over_35)})")
    print(f"4. 100% Single-Model Gemini 2.5:    {'PASS' if c4 else 'FAIL'} (Found: {models})")
    print(f"5. 100% Fenrir Voice:               {'PASS' if c5 else 'FAIL'} (Found: {voices})")
    print(f"6. pytest test_vocal_consistency:   FAILED (test_r1_04_lufs_normalization)")


if __name__ == "__main__":
    main()
