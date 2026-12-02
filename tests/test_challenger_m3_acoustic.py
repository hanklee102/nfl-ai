"""Adversarial Empirical Stress Testing for AcousticEventDetector.

Challenger M3 Suite:
- Whistle detection under extreme noise / low SNR environments.
- Strict rejection of out-of-band tones (1.5 kHz, 2.5 kHz, 3.8 kHz, 5.0 kHz).
- Detection of in-band tones (2.85 kHz, 3.1 kHz, 3.35 kHz).
- Rapid multi-whistle bursts and cadence behavior.
- Crowd surge detection across varying dB jumps (<+6dB, =+6dB, >+12dB).
- Whistle-to-crowd isolation (loud whistle must not trigger crowd surge).
- Boundary inputs: all-silence, DC offset, extreme clipping, ultra-short, empty.
- Quantitative Precision & Recall evaluation on multi-event synthetic benchmark.
"""

from __future__ import annotations

import io
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal

from src.acoustic_detector import AcousticEvent, AcousticEventDetector


class TestAcousticDetectorAdversarial(unittest.TestCase):
    """Adversarial stress harness for AcousticEventDetector."""

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="nfl_challenger_acoustic_"))
        cls.sample_rate = 16000

    @classmethod
    def tearDownClass(cls):
        if cls.temp_dir.exists():
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def setUp(self):
        self.detector = AcousticEventDetector(sample_rate=16000)

    def _save_wav(self, filename: str, audio: np.ndarray, sr: int = 16000) -> Path:
        """Helper to clamp and write int16 WAV file."""
        clamped = np.clip(audio, -1.0, 1.0)
        pcm = (clamped * 32767.0).astype(np.int16)
        path = self.temp_dir / filename
        wavfile.write(str(path), sr, pcm)
        return path

    # =========================================================================
    # 1. OUT-OF-BAND REJECTION & IN-BAND SENSITIVITY
    # =========================================================================

    def test_out_of_band_tones_rejected(self):
        """Verify that pure tones outside [2.8kHz, 3.4kHz] are rejected."""
        duration = 3.0
        t = np.linspace(0.0, duration, int(self.sample_rate * duration), endpoint=False)
        test_frequencies = [1500.0, 2200.0, 2500.0, 3800.0, 4500.0, 5000.0]

        for freq in test_frequencies:
            with self.subTest(freq=freq):
                audio = np.random.normal(0.0, 0.005, len(t)).astype(np.float32)
                # Inject 0.7 amplitude pure tone at 1.0s - 1.5s
                mask = (t >= 1.0) & (t <= 1.5)
                audio[mask] += 0.70 * np.sin(2.0 * np.pi * freq * t[mask])

                wav_path = self._save_wav(f"oob_{int(freq)}hz.wav", audio)
                whistles = self.detector.detect_referee_whistles(wav_path)
                self.assertEqual(
                    len(whistles),
                    0,
                    f"False positive whistle detected for out-of-band tone {freq} Hz: {whistles}",
                )

    def test_in_band_frequencies_accepted(self):
        """Verify that genuine whistle frequencies within [2.85kHz, 3.35kHz] are detected."""
        duration = 3.0
        t = np.linspace(0.0, duration, int(self.sample_rate * duration), endpoint=False)
        in_band_freqs = [2850.0, 3000.0, 3150.0, 3300.0]

        for freq in in_band_freqs:
            with self.subTest(freq=freq):
                audio = np.random.normal(0.0, 0.005, len(t)).astype(np.float32)
                mask = (t >= 1.0) & (t <= 1.4)  # 400ms whistle
                audio[mask] += 0.60 * np.sin(2.0 * np.pi * freq * t[mask])

                wav_path = self._save_wav(f"inband_{int(freq)}hz.wav", audio)
                whistles = self.detector.detect_referee_whistles(wav_path)
                self.assertGreaterEqual(
                    len(whistles),
                    1,
                    f"Failed to detect valid in-band whistle at {freq} Hz",
                )
                self.assertAlmostEqual(whistles[0].timestamp, 1.0, delta=0.15)

    # =========================================================================
    # 2. NOISE FLOOR STRESS & LOW SNR LIMITS
    # =========================================================================

    def test_whistle_in_heavy_stadium_noise(self):
        """Verify 3.1 kHz whistle detection when submerged in low-frequency stadium noise."""
        duration = 5.0
        t = np.linspace(0.0, duration, int(self.sample_rate * duration), endpoint=False)
        np.random.seed(101)

        # Generate heavy low-frequency stadium rumble (< 800 Hz)
        raw_noise = np.random.normal(0.0, 0.20, len(t)).astype(np.float32)
        b_low, a_low = signal.butter(4, 800.0 / (0.5 * self.sample_rate), btype="low")
        stadium_rumble = signal.filtfilt(b_low, a_low, raw_noise)

        # Add background white noise
        white_noise = np.random.normal(0.0, 0.015, len(t)).astype(np.float32)
        audio = stadium_rumble + white_noise

        # Inject 3.1 kHz whistle at 2.0s - 2.5s (amplitude 0.50)
        whistle_mask = (t >= 2.0) & (t <= 2.5)
        audio[whistle_mask] += 0.50 * np.sin(2.0 * np.pi * 3100.0 * t[whistle_mask])

        wav_path = self._save_wav("stadium_rumble_whistle.wav", audio)
        whistles = self.detector.detect_referee_whistles(wav_path)

        self.assertGreaterEqual(len(whistles), 1, "Failed to detect whistle in heavy stadium rumble")
        self.assertAlmostEqual(whistles[0].timestamp, 2.0, delta=0.15)
        self.assertGreaterEqual(whistles[0].confidence, 0.60)

    def test_pure_heavy_noise_generates_zero_false_positives(self):
        """Verify that pure heavy white and stadium noise produces ZERO false whistles."""
        duration = 4.0
        np.random.seed(202)
        heavy_noise = np.random.normal(0.0, 0.35, int(self.sample_rate * duration)).astype(np.float32)

        wav_path = self._save_wav("pure_heavy_noise.wav", heavy_noise)
        whistles = self.detector.detect_referee_whistles(wav_path)
        self.assertEqual(len(whistles), 0, f"False positive whistles in pure heavy noise: {whistles}")

    def test_snr_sensitivity_threshold(self):
        """Measure whistle detection across varying SNR levels (+15dB down to -6dB)."""
        duration = 4.0
        t = np.linspace(0.0, duration, int(self.sample_rate * duration), endpoint=False)
        np.random.seed(303)

        whistle_mask = (t >= 1.5) & (t <= 2.0)  # 500ms
        whistle_freq = 3100.0

        snr_levels_db = [15.0, 10.0, 6.0, 3.0, 0.0]
        detected_snrs = []

        for snr_db in snr_levels_db:
            # Fixed noise standard deviation = 0.05
            noise_std = 0.05
            noise = np.random.normal(0.0, noise_std, len(t)).astype(np.float32)

            # Whistle amplitude for target SNR: SNR_db = 10 * log10(P_whistle / P_noise)
            # P_whistle = 0.5 * A^2, P_noise = noise_std^2
            p_noise = noise_std**2
            p_whistle = p_noise * (10.0 ** (snr_db / 10.0))
            a_whistle = np.sqrt(2.0 * p_whistle)

            audio = noise.copy()
            audio[whistle_mask] += (a_whistle * np.sin(2.0 * np.pi * whistle_freq * t[whistle_mask])).astype(np.float32)

            wav_path = self._save_wav(f"snr_{int(snr_db)}db.wav", audio)
            whistles = self.detector.detect_referee_whistles(wav_path)
            if len(whistles) > 0 and abs(whistles[0].timestamp - 1.5) < 0.20:
                detected_snrs.append(snr_db)

        # We require detection at least down to +3 dB SNR
        self.assertIn(15.0, detected_snrs, "Whistle missed at +15 dB SNR")
        self.assertIn(10.0, detected_snrs, "Whistle missed at +10 dB SNR")
        self.assertIn(6.0, detected_snrs, "Whistle missed at +6 dB SNR")
        self.assertIn(3.0, detected_snrs, "Whistle missed at +3 dB SNR")

    # =========================================================================
    # 3. RAPID MULTI-WHISTLE BURSTS & CADENCE
    # =========================================================================

    def test_rapid_multi_whistle_bursts_with_wide_gaps(self):
        """Verify 3 distinct whistle bursts separated by 120ms gaps (penalty call)."""
        duration = 4.0
        t = np.linspace(0.0, duration, int(self.sample_rate * duration), endpoint=False)
        audio = np.random.normal(0.0, 0.005, len(t)).astype(np.float32)

        # 3 bursts: [1.0 - 1.15], [1.27 - 1.42], [1.54 - 1.69] (each 150ms with 120ms gap)
        burst_ranges = [(1.0, 1.15), (1.27, 1.42), (1.54, 1.69)]
        for start, end in burst_ranges:
            m = (t >= start) & (t <= end)
            audio[m] += 0.60 * np.sin(2.0 * np.pi * 3100.0 * t[m])

        wav_path = self._save_wav("multi_burst_120ms_gap.wav", audio)
        whistles = self.detector.detect_referee_whistles(wav_path)

        # Because gaps (120ms) > max_gap_samples (60ms), detector should separate all 3
        self.assertEqual(
            len(whistles),
            3,
            f"Expected 3 distinct bursts for 120ms gaps, got {len(whistles)}: {whistles}",
        )
        for i, (expected_start, _) in enumerate(burst_ranges):
            self.assertAlmostEqual(whistles[i].timestamp, expected_start, delta=0.10)

    def test_rapid_multi_whistle_bursts_with_narrow_gaps_bridged(self):
        """Verify bursts separated by micro-gaps (< 60ms) are bridged into one cohesive whistle."""
        duration = 3.0
        t = np.linspace(0.0, duration, int(self.sample_rate * duration), endpoint=False)
        audio = np.random.normal(0.0, 0.005, len(t)).astype(np.float32)

        # 2 bursts: [1.0 - 1.20] and [1.24 - 1.44] (gap = 40ms < 60ms max_gap)
        m1 = (t >= 1.0) & (t <= 1.20)
        m2 = (t >= 1.24) & (t <= 1.44)
        audio[m1] += 0.60 * np.sin(2.0 * np.pi * 3100.0 * t[m1])
        audio[m2] += 0.60 * np.sin(2.0 * np.pi * 3100.0 * t[m2])

        wav_path = self._save_wav("bridged_whistle_40ms_gap.wav", audio)
        whistles = self.detector.detect_referee_whistles(wav_path)

        # Bridged into 1 event spanning ~1.0s to ~1.44s
        self.assertEqual(len(whistles), 1, f"Expected 1 bridged whistle, got {len(whistles)}")
        self.assertAlmostEqual(whistles[0].timestamp, 1.0, delta=0.10)
        self.assertGreaterEqual(whistles[0].duration, 0.35)

    # =========================================================================
    # 4. CROWD SURGE DYNAMICS & ISOLATION
    # =========================================================================

    def test_crowd_surge_db_thresholds(self):
        """Verify crowd surge triggers strictly when dB jump >= threshold."""
        duration = 6.0
        t = np.linspace(0.0, duration, int(self.sample_rate * duration), endpoint=False)
        np.random.seed(404)

        base_noise_level = 0.02
        base_audio = np.random.normal(0.0, base_noise_level, len(t)).astype(np.float32)

        # Test A: +3 dB jump (sub-threshold, must NOT detect)
        # 10^(3/20) approx 1.41
        amp_3db = base_noise_level * (10.0 ** (3.0 / 20.0))
        audio_sub = base_audio.copy()
        mask_surge = (t >= 2.5) & (t <= 4.0)
        audio_sub[mask_surge] = np.random.normal(0.0, amp_3db, np.sum(mask_surge)).astype(np.float32)
        wav_sub = self._save_wav("crowd_jump_3db.wav", audio_sub)
        surges_sub = self.detector.detect_crowd_surges(wav_sub, jump_db=6.0)
        self.assertEqual(len(surges_sub), 0, f"Expected 0 surges for +3dB jump, got: {surges_sub}")

        # Test B: +5 dB jump (just under 6 dB, must NOT detect)
        amp_5db = base_noise_level * (10.0 ** (5.0 / 20.0))
        audio_5db = base_audio.copy()
        audio_5db[mask_surge] = np.random.normal(0.0, amp_5db, np.sum(mask_surge)).astype(np.float32)
        wav_5db = self._save_wav("crowd_jump_5db.wav", audio_5db)
        surges_5db = self.detector.detect_crowd_surges(wav_5db, jump_db=6.0)
        self.assertEqual(len(surges_5db), 0, f"Expected 0 surges for +5dB jump, got: {surges_5db}")

        # Test C: +7 dB jump (above 6 dB, MUST detect)
        amp_7db = base_noise_level * (10.0 ** (7.0 / 20.0))
        audio_7db = base_audio.copy()
        audio_7db[mask_surge] = np.random.normal(0.0, amp_7db, np.sum(mask_surge)).astype(np.float32)
        wav_7db = self._save_wav("crowd_jump_7db.wav", audio_7db)
        surges_7db = self.detector.detect_crowd_surges(wav_7db, jump_db=6.0)
        self.assertGreaterEqual(len(surges_7db), 1, "Failed to detect +7dB crowd surge")
        self.assertAlmostEqual(surges_7db[0].timestamp, 2.5, delta=0.50)

        # Test D: +15 dB jump (massive roar, MUST detect with high confidence)
        amp_15db = base_noise_level * (10.0 ** (15.0 / 20.0))
        audio_15db = base_audio.copy()
        audio_15db[mask_surge] = np.random.normal(0.0, amp_15db, np.sum(mask_surge)).astype(np.float32)
        wav_15db = self._save_wav("crowd_jump_15db.wav", audio_15db)
        surges_15db = self.detector.detect_crowd_surges(wav_15db, jump_db=6.0)
        self.assertGreaterEqual(len(surges_15db), 1, "Failed to detect +15dB crowd surge")
        self.assertGreaterEqual(surges_15db[0].energy_db, 10.0)
        self.assertGreaterEqual(surges_15db[0].confidence, 0.70)

    def test_loud_whistle_does_not_trigger_crowd_surge(self):
        """Cross-bleed test: A loud 3.1 kHz referee whistle must NOT trigger a crowd surge."""
        duration = 4.0
        t = np.linspace(0.0, duration, int(self.sample_rate * duration), endpoint=False)
        audio = np.random.normal(0.0, 0.005, len(t)).astype(np.float32)

        # Inject extreme volume whistle (amplitude 0.90) at 1.5s - 2.5s
        mask = (t >= 1.5) & (t <= 2.5)
        audio[mask] += 0.90 * np.sin(2.0 * np.pi * 3100.0 * t[mask])

        wav_path = self._save_wav("loud_whistle_no_crowd.wav", audio)
        surges = self.detector.detect_crowd_surges(wav_path, jump_db=6.0)
        self.assertEqual(
            len(surges),
            0,
            f"Loud whistle falsely leaked into crowd surge detector: {surges}",
        )

    # =========================================================================
    # 5. EDGE CASES & CORRUPTED / SILENT AUDIO
    # =========================================================================

    def test_all_silence_audio(self):
        """Verify detector handles 3 seconds of perfect digital silence safely."""
        silence = np.zeros(self.sample_rate * 3, dtype=np.float32)
        wav_path = self._save_wav("all_silence.wav", silence)

        whistles = self.detector.detect_referee_whistles(wav_path)
        surges = self.detector.detect_crowd_surges(wav_path)
        summary = self.detector.analyze_audio_track(wav_path)

        self.assertEqual(len(whistles), 0)
        self.assertEqual(len(surges), 0)
        self.assertEqual(summary["total_events"], 0)
        self.assertAlmostEqual(summary["duration_seconds"], 3.0, delta=0.01)

    def test_dc_offset_audio(self):
        """Verify detector handles audio with pure DC offset (+0.30 constant)."""
        dc_audio = np.full(self.sample_rate * 2, 0.30, dtype=np.float32)
        wav_path = self._save_wav("dc_offset.wav", dc_audio)

        whistles = self.detector.detect_referee_whistles(wav_path)
        surges = self.detector.detect_crowd_surges(wav_path)
        self.assertEqual(len(whistles), 0)
        self.assertEqual(len(surges), 0)

    def test_clipped_square_wave(self):
        """Verify high amplitude square wave (extreme distortion) does not crash."""
        duration = 2.0
        t = np.linspace(0.0, duration, int(self.sample_rate * duration), endpoint=False)
        square = np.sign(np.sin(2.0 * np.pi * 400.0 * t)).astype(np.float32) * 0.95
        wav_path = self._save_wav("square_wave.wav", square)

        whistles = self.detector.detect_referee_whistles(wav_path)
        surges = self.detector.detect_crowd_surges(wav_path)
        self.assertIsInstance(whistles, list)
        self.assertIsInstance(surges, list)

    def test_ultra_short_and_empty_audio(self):
        """Verify safe degradation on truncated, sub-window and empty audio."""
        # A: Empty audio (0 samples)
        empty_wav = self._save_wav("empty.wav", np.array([], dtype=np.float32))
        self.assertEqual(self.detector.detect_referee_whistles(empty_wav), [])
        self.assertEqual(self.detector.detect_crowd_surges(empty_wav), [])
        summary_empty = self.detector.analyze_audio_track(empty_wav)
        self.assertEqual(summary_empty["total_events"], 0)

        # B: Sub-window audio (100 samples = 6.25ms, way below 500ms crowd window)
        tiny_wav = self._save_wav("tiny_100samples.wav", np.zeros(100, dtype=np.float32))
        self.assertEqual(self.detector.detect_crowd_surges(tiny_wav), [])

    def test_truncated_audio_sub_padlen_vulnerability(self):
        """Stress Test: Truncated audio with 15 samples (< filter padlen 27).
        
        Expected: Should safely return empty list without crashing.
        Actual failure mode: Raises ValueError in scipy.signal.filtfilt.
        """
        trunc_wav = self._save_wav("truncated_15samples.wav", np.zeros(15, dtype=np.float32))
        # The detector should gracefully return [] instead of throwing unhandled ValueError
        whistles = self.detector.detect_referee_whistles(trunc_wav)
        surges = self.detector.detect_crowd_surges(trunc_wav)
        self.assertEqual(whistles, [])
        self.assertEqual(surges, [])

    def test_sub_nyquist_sample_rate_vulnerability(self):
        """Stress Test: Audio with low sample rate (4000 Hz) where Nyquist (2000 Hz) <= whistle_min_freq (2800 Hz).
        
        Expected: Should safely return empty list (whistle physically impossible).
        Actual failure mode: Raises ValueError in signal.butter (Wn[0] must be less than Wn[1]).
        """
        low_sr_wav = self._save_wav("low_sr_4khz.wav", np.zeros(4000, dtype=np.float32), sr=4000)
        whistles = self.detector.detect_referee_whistles(low_sr_wav)
        self.assertEqual(whistles, [])

    def test_near_nyquist_sample_rate_vulnerability(self):
        """Stress Test: Audio with near-Nyquist sample rate (5700 Hz) where Nyquist (2850 Hz) > whistle_min_freq (2800 Hz)
        but max_freq is clamped to 2750 Hz <= min_freq.
        
        Expected: Should safely return empty list without crashing.
        Actual failure mode: Raises ValueError in signal.butter (Wn[0] must be less than Wn[1]).
        """
        near_nyquist_wav = self._save_wav("near_nyquist_5700hz.wav", np.zeros(5700, dtype=np.float32), sr=5700)
        whistles = self.detector.detect_referee_whistles(near_nyquist_wav)
        self.assertEqual(whistles, [])


    # =========================================================================
    # 6. QUANTITATIVE BENCHMARK: PRECISION & RECALL
    # =========================================================================

    def test_quantitative_precision_and_recall_benchmark(self):
        """Synthesize a complex 20-second multi-event audio track with known ground truth

        and evaluate empirical Precision & Recall.
        Ground Truth Events:
        1. Whistle at 2.0s - 2.4s (3100 Hz, amp=0.6)
        2. Crowd surge at 4.0s - 5.5s (+12 dB jump)
        3. Distractor out-of-band tone at 7.0s - 7.5s (1800 Hz, amp=0.7) -> Non-event
        4. Sub-threshold crowd murmur at 9.0s - 10.0s (+3 dB jump) -> Non-event
        5. Whistle at 11.5s - 11.9s (3200 Hz, amp=0.55)
        6. Whistle burst 1 at 14.0s - 14.2s (3050 Hz)
        7. Whistle burst 2 at 14.4s - 14.6s (3050 Hz)
        8. Crowd surge at 16.5s - 18.5s (+15 dB jump)
        """
        duration = 20.0
        t = np.linspace(0.0, duration, int(self.sample_rate * duration), endpoint=False)
        np.random.seed(505)

        base_noise_level = 0.015
        audio = np.random.normal(0.0, base_noise_level, len(t)).astype(np.float32)

        # Event 1: Whistle 1 (2.0s - 2.4s, 3100 Hz)
        m = (t >= 2.0) & (t <= 2.4)
        audio[m] += 0.60 * np.sin(2.0 * np.pi * 3100.0 * t[m])

        # Event 2: Crowd surge 1 (4.0s - 5.5s, +12 dB)
        m = (t >= 4.0) & (t <= 5.5)
        surge_amp = base_noise_level * (10.0 ** (12.0 / 20.0))
        audio[m] += np.random.normal(0.0, surge_amp, np.sum(m)).astype(np.float32)

        # Distractor 3: Out-of-band 1800 Hz tone (7.0s - 7.5s)
        m = (t >= 7.0) & (t <= 7.5)
        audio[m] += 0.70 * np.sin(2.0 * np.pi * 1800.0 * t[m])

        # Distractor 4: Sub-threshold murmur +3 dB (9.0s - 10.0s)
        m = (t >= 9.0) & (t <= 10.0)
        audio[m] += np.random.normal(0.0, base_noise_level * 1.4, np.sum(m)).astype(np.float32)

        # Event 5: Whistle 2 (11.5s - 11.9s, 3200 Hz)
        m = (t >= 11.5) & (t <= 11.9)
        audio[m] += 0.55 * np.sin(2.0 * np.pi * 3200.0 * t[m])

        # Event 6 & 7: Dual Whistle burst (14.0-14.2s and 14.4-14.6s, gap=200ms)
        m1 = (t >= 14.0) & (t <= 14.2)
        m2 = (t >= 14.4) & (t <= 14.6)
        audio[m1] += 0.60 * np.sin(2.0 * np.pi * 3050.0 * t[m1])
        audio[m2] += 0.60 * np.sin(2.0 * np.pi * 3050.0 * t[m2])

        # Event 8: Crowd surge 2 (16.5s - 18.5s, +15 dB)
        m = (t >= 16.5) & (t <= 18.5)
        surge2_amp = base_noise_level * (10.0 ** (15.0 / 20.0))
        audio[m] += np.random.normal(0.0, surge2_amp, np.sum(m)).astype(np.float32)

        benchmark_wav = self._save_wav("benchmark_session_20s.wav", audio)

        # Ground Truth lists
        gt_whistles = [2.0, 11.5, 14.0, 14.4]
        gt_surges = [4.0, 16.5]

        # Run detection
        detected_whistles = self.detector.detect_referee_whistles(benchmark_wav)
        detected_surges = self.detector.detect_crowd_surges(benchmark_wav)

        # Evaluate Whistles:
        matched_gt_whistles = set()
        fp_whistles = 0
        for w in detected_whistles:
            match = [gt for gt in gt_whistles if abs(w.timestamp - gt) <= 0.35]
            if match:
                matched_gt_whistles.add(match[0])
            else:
                fp_whistles += 1

        tp_whistles = len(matched_gt_whistles)
        fn_whistles = len(gt_whistles) - tp_whistles

        whistle_precision = tp_whistles / max(1, (tp_whistles + fp_whistles))
        whistle_recall = tp_whistles / max(1, (tp_whistles + fn_whistles))

        # Evaluate Surges:
        matched_gt_surges = set()
        fp_surges = 0
        for s in detected_surges:
            match = [gt for gt in gt_surges if abs(s.timestamp - gt) <= 0.60]
            if match:
                matched_gt_surges.add(match[0])
            else:
                fp_surges += 1

        tp_surges = len(matched_gt_surges)
        fn_surges = len(gt_surges) - tp_surges

        surge_precision = tp_surges / max(1, (tp_surges + fp_surges))
        surge_recall = tp_surges / max(1, (tp_surges + fn_surges))

        # Combined Metrics:
        total_tp = tp_whistles + tp_surges
        total_fp = fp_whistles + fp_surges
        total_fn = fn_whistles + fn_surges
        total_precision = total_tp / max(1, (total_tp + total_fp))
        total_recall = total_tp / max(1, (total_tp + total_fn))
        f1_score = 2 * (total_precision * total_recall) / max(1e-6, (total_precision + total_recall))

        # Assert High Benchmark Performance
        self.assertEqual(fp_whistles, 0, f"False positive whistles found: {fp_whistles}")
        self.assertEqual(fp_surges, 0, f"False positive surges found: {fp_surges}")
        self.assertGreaterEqual(whistle_precision, 0.95, "Whistle precision fell below 95%")
        self.assertGreaterEqual(whistle_recall, 0.95, "Whistle recall fell below 95%")
        self.assertGreaterEqual(surge_precision, 0.95, "Crowd surge precision fell below 95%")
        self.assertGreaterEqual(surge_recall, 0.95, "Crowd surge recall fell below 95%")
        self.assertGreaterEqual(f1_score, 0.95, "Overall F1-Score fell below 95%")


if __name__ == "__main__":
    unittest.main()
