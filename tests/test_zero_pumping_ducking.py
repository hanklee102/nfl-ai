"""Phase 18 Acceptance Test Suite: 3-Layer Zero-Pumping Broadcast Music Ducking Engine.

Verifies:
  1. Intra-sentence & inter-clause gaps `< 2.0s` (`0.35s` comma, `0.85s` breath, `1.65s` pause)
     produce `0.000 dB` envelope dip/jump (`phrase_env == 1.0` flat across the entire bridged span).
  2. Golden Breath gaps `>= 2.2s` transition smoothly with slew rate `<= 16.0 dB/s` and zero clicks.
  3. 32-band STFT spectral unmasking attenuates `300-3,400 Hz` by `4.0..6.0 dB` during speech while
     preserving `< 140 Hz` sub-bass and `> 6,500 Hz` air within `<= 0.6 dB`, with COLA roundtrip
     error `< 1e-5`.
  4. Pre-ducking music bed leveler (`level_music_bed_dynamics`) reduces synthetic spiky BGM
     short-term (`400ms`) RMS std to `<= 1.3 dB`.
  5. `AudioStitcher.mix_3track_broadcast` produces `-16.0 +/- 1.0 LUFS`, `L != R` true stereo,
     and zero inter-word / inter-clause BGM pumping.
  6. `ZeroPumpingSpectralDucker.process_files_or_arrays` chunked overlap-save streaming preserves
     bridged plateaus across chunk boundaries within `< 85 MB` RAM.
"""

from __future__ import annotations

import gc
import math
import os
from pathlib import Path
import shutil
import tempfile
import tracemalloc
import unittest

# Strictly pin all temp/cache directories to D:\ (0 bytes on C:\)
_env_tmp = os.environ.get("TEMP", "")
TEST_TMP_ROOT = (
    Path(_env_tmp)
    if _env_tmp.upper().startswith("D:")
    else Path(r"D:\NFL AI\test_tmp")
)
TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TEST_TMP_ROOT)
os.environ["TMP"] = str(TEST_TMP_ROOT)
os.environ["TMPDIR"] = str(TEST_TMP_ROOT)
tempfile.tempdir = str(TEST_TMP_ROOT)

import numpy as np
import scipy.signal as signal
import soundfile as sf

from src.audio_stitching import AudioStitcher, verify_itu_bs1770_loudness
from src.spectral_unmasking_ducking import (
    ZeroPumpingSpectralDucker,
    apply_stft_spectral_unmasking,
    build_phrase_bridged_envelope,
    compute_broadband_duck_gain,
    level_music_bed_dynamics,
    verify_stft_cola_roundtrip,
)


def _synthesize_harmonic_speech(t: np.ndarray) -> np.ndarray:
    """Synthesize realistic multi-formant Vietnamese baritone speech harmonic carrier."""
    sig = (
        0.24 * np.sin(2.0 * np.pi * 155.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 465.0 * t)
        + 0.16 * np.sin(2.0 * np.pi * 1180.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 2350.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 3150.0 * t)
    )
    return sig.astype(np.float32)


def _apply_short_cosine_edges(seg: np.ndarray, sr: int = 48000, edge_ms: float = 12.0) -> np.ndarray:
    """Apply click-free 12ms cosine syllable fade-in/out."""
    out = seg.copy()
    k = min(len(out) // 3, max(4, int(round(sr * edge_ms / 1000.0))))
    if k > 0:
        ramp = (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, k, dtype=np.float32)))).astype(np.float32)
        out[:k] *= ramp
        out[-k:] *= ramp[::-1]
    return out


class TestZeroPumpingDuckingEngine(unittest.TestCase):
    """Comprehensive verification of the 3-Layer Zero-Pumping Broadcast Music Engine."""

    SR = 48000

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="p18_zeropump_", dir=str(TEST_TMP_ROOT)))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        gc.collect()

    def test_01_sub_2sec_gaps_bridged_with_zero_db_dip(self) -> None:
        """1. Gaps < 2.0s (0.35s comma, 0.85s breath, 1.65s clause pause) produce 0.000 dB dip."""
        dur = 12.5
        n = int(self.SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float64)
        carrier = _synthesize_harmonic_speech(t)
        voice = np.zeros(n, dtype=np.float32)

        # Clause segments separated by:
        #   - 0.35s comma gap:       [1.20s .. 2.30s] -> (0.35s) -> [2.65s .. 3.85s]
        #   - 0.85s breath gap:      [2.65s .. 3.85s] -> (0.85s) -> [4.70s .. 6.00s]
        #   - 1.65s inter-clause:    [4.70s .. 6.00s] -> (1.65s) -> [7.65s .. 9.20s]
        spans_sec = [
            (1.20, 2.30),
            (2.65, 3.85),
            (4.70, 6.00),
            (7.65, 9.20),
        ]
        for s_sec, e_sec in spans_sec:
            s_i, e_i = int(round(s_sec * self.SR)), int(round(e_sec * self.SR))
            voice[s_i:e_i] = _apply_short_cosine_edges(carrier[s_i:e_i], sr=self.SR)

        phrase_env = build_phrase_bridged_envelope(voice, sr=self.SR, min_bridge_gap_sec=2.00)
        self.assertEqual(phrase_env.shape, (n,))

        # Across the entire bridged span [1.25s .. 9.15s], phrase_env must be identically 1.0!
        s_check = int(round(1.25 * self.SR))
        e_check = int(round(9.15 * self.SR))
        bridged_plateau = phrase_env[s_check:e_check]

        min_val = float(np.min(bridged_plateau))
        max_val = float(np.max(bridged_plateau))
        self.assertEqual(min_val, 1.0, f"Expected exact 1.0 minimum across bridged gaps, got {min_val:.8f}")
        self.assertEqual(max_val, 1.0, f"Expected exact 1.0 maximum across bridged gaps, got {max_val:.8f}")

        bb_gain = compute_broadband_duck_gain(bridged_plateau, broadband_duck_db=-6.5)
        gain_swing_db = 20.0 * math.log10(float(np.max(bb_gain)) / max(float(np.min(bb_gain)), 1e-12))
        self.assertAlmostEqual(gain_swing_db, 0.0, places=6)

    def test_02_golden_breath_smooth_s_curve_slew_and_zero_clicks(self) -> None:
        """2. Gaps >= 2.2s (Golden Breath) transition smoothly with slew rate <= 16 dB/s and zero clicks."""
        for gap_sec in (2.20, 2.80):
            dur = 12.0
            n = int(self.SR * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float64)
            carrier = _synthesize_harmonic_speech(t)
            voice = np.zeros(n, dtype=np.float32)

            # Phrase 1: [1.50s .. 4.00s], Golden Breath gap `gap_sec`, Phrase 2: [4.00 + gap_sec .. 9.50s]
            p1_s, p1_e = 1.50, 4.00
            p2_s, p2_e = 4.00 + gap_sec, 9.50
            for s_sec, e_sec in ((p1_s, p1_e), (p2_s, p2_e)):
                s_i, e_i = int(round(s_sec * self.SR)), int(round(e_sec * self.SR))
                voice[s_i:e_i] = _apply_short_cosine_edges(carrier[s_i:e_i], sr=self.SR)

            phrase_env = build_phrase_bridged_envelope(voice, sr=self.SR, min_bridge_gap_sec=2.00)

            # Confirm Golden Breath blooms down toward 0.0 in the midpoint of the gap
            mid_idx = int(round((p1_e + 0.5 * gap_sec) * self.SR))
            self.assertLessEqual(
                float(phrase_env[mid_idx]),
                0.05,
                f"Expected Golden Breath release near 0.0 for gap={gap_sec}s, got {phrase_env[mid_idx]:.4f}",
            )

            # Check instantaneous sample-by-sample slew rate in dB/s (for default -6.5 dB broadband ducking)
            gain_db = -6.5 * phrase_env.astype(np.float64)
            inst_slew_db_per_sec = float(np.max(np.abs(np.diff(gain_db)) * self.SR))
            self.assertLessEqual(
                inst_slew_db_per_sec,
                16.0,
                f"Slew rate {inst_slew_db_per_sec:.3f} dB/s exceeded 16.0 dB/s on gap={gap_sec}s",
            )

            # Verify zero clicks when modulating a clean pure sub-bass sine wave (second difference continuity)
            pure_tone = (0.5 * np.sin(2.0 * np.pi * 100.0 * t)).astype(np.float64)
            gain_lin = 10.0 ** (gain_db / 20.0)
            modulated = pure_tone * gain_lin
            # Pure 100 Hz tone max 2nd derivative is 0.5 * (2*pi*100/sr)^2 = 8.56e-5; clicks cause > 5e-3 spikes
            max_d2_env = float(np.max(np.abs(np.diff(gain_lin, n=2))))
            max_d2_mod = float(np.max(np.abs(np.diff(modulated, n=2))))
            self.assertLess(max_d2_env, 1e-5, f"Envelope C^1 discontinuity / click detected: {max_d2_env:.3e}")
            self.assertLess(max_d2_mod, 2.5e-4, f"Click artifact detected in modulated wave: {max_d2_mod:.3e}")

    def test_03_stft_32band_spectral_unmasking_and_cola_roundtrip(self) -> None:
        """3. STFT attenuates 300-3,400 Hz by 4.0..6.0 dB, preserves <140 Hz & >6,500 Hz within <=0.6 dB, COLA <1e-5."""
        rng = np.random.default_rng(2026)
        noise_stereo = (rng.standard_normal((self.SR * 4, 2)) * 0.22).astype(np.float32)
        cola_err = verify_stft_cola_roundtrip(noise_stereo, sr=self.SR, nperseg=2048, noverlap=1536)
        self.assertLess(cola_err, 1e-5, f"STFT COLA roundtrip error {cola_err:.2e} exceeded 1e-5")

        # Multi-band test bed spanning sub-bass (<140 Hz), vocal formants (300-3,400 Hz), and air (>6,500 Hz)
        dur = 5.0
        n = int(self.SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float64)

        low_freqs = [65.0, 95.0, 130.0]
        mid_freqs = [320.0, 650.0, 1250.0, 2200.0, 3300.0]
        high_freqs = [6800.0, 9200.0, 12500.0]
        all_freqs = low_freqs + mid_freqs + high_freqs

        bed = np.zeros((n, 2), dtype=np.float32)
        for idx, f_hz in enumerate(all_freqs):
            bed[:, 0] += (0.06 * np.sin(2.0 * np.pi * f_hz * t + 0.17 * idx)).astype(np.float32)
            bed[:, 1] += (0.06 * np.sin(2.0 * np.pi * f_hz * t + 0.53 + 0.17 * idx)).astype(np.float32)

        voice = _synthesize_harmonic_speech(t)
        phrase_env = np.ones(n, dtype=np.float32)

        carved = apply_stft_spectral_unmasking(
            bed_stereo=bed,
            voice_mono=voice,
            phrase_env=phrase_env,
            sr=self.SR,
            max_carve_db=-5.5,
            band_low_hz=280.0,
            band_high_hz=3600.0,
            temporal_smooth_hz=0.75,
        )

        # Measure steady-state spectral attenuation in [1.0s .. 4.0s]
        s_i, e_i = int(1.0 * self.SR), int(4.0 * self.SR)
        spec_in = np.abs(np.fft.rfft(bed[s_i:e_i, 0].astype(np.float64)))
        spec_out = np.abs(np.fft.rfft(carved[s_i:e_i, 0].astype(np.float64)))
        fft_freqs = np.fft.rfftfreq(e_i - s_i, d=1.0 / self.SR)

        def _attenuation_at(f_target: float) -> float:
            b_i = int(np.argmin(np.abs(fft_freqs - f_target)))
            return 20.0 * math.log10(float(spec_in[b_i]) / max(float(spec_out[b_i]), 1e-12))

        for f_lo in low_freqs:
            att = abs(_attenuation_at(f_lo))
            self.assertLessEqual(att, 0.6, f"Sub-bass {f_lo} Hz changed by {att:.3f} dB (> 0.6 dB)")

        for f_mid in mid_freqs:
            att = _attenuation_at(f_mid)
            self.assertGreaterEqual(att, 4.0, f"Vocal band {f_mid} Hz attenuated only {att:.3f} dB (< 4.0 dB)")
            self.assertLessEqual(att, 6.0, f"Vocal band {f_mid} Hz attenuated {att:.3f} dB (> 6.0 dB)")

        for f_hi in high_freqs:
            att = abs(_attenuation_at(f_hi))
            self.assertLessEqual(att, 0.6, f"Air band {f_hi} Hz changed by {att:.3f} dB (> 0.6 dB)")

    def test_04_pre_ducking_bed_leveler_tames_spiky_bgm(self) -> None:
        """4. Pre-ducking bed leveler reduces synthetic spiky BGM short-term RMS std to <= 1.3 dB."""
        dur = 14.0
        n = int(self.SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float64)

        # Rich orchestral-like stereo bed modulated by harsh +7 dB drum swells & -7 dB quiet drops
        base_l = (
            0.14 * np.sin(2.0 * np.pi * 110.0 * t)
            + 0.11 * np.sin(2.0 * np.pi * 277.18 * t)
            + 0.08 * np.sin(2.0 * np.pi * 554.37 * t)
        )
        base_r = (
            0.14 * np.sin(2.0 * np.pi * 110.5 * t + 0.4)
            + 0.11 * np.sin(2.0 * np.pi * 278.0 * t + 0.9)
            + 0.08 * np.sin(2.0 * np.pi * 555.0 * t + 1.3)
        )
        # Alternating macro blocks + slow sinusoidal swell -> ~5.5 dB short-term RMS std before leveling
        env_db_raw = 5.2 * np.sin(2.0 * np.pi * 0.22 * t) + np.where((t % 3.5) < 1.1, 3.2, -2.4)
        mod_lin = 10.0 ** (env_db_raw / 20.0)
        spiky_bgm = np.column_stack([base_l * mod_lin, base_r * mod_lin]).astype(np.float32)

        leveled_bgm = level_music_bed_dynamics(
            spiky_bgm,
            sr=self.SR,
            target_rms_dbfs=-20.5,
            max_gain_swing_db=5.5,
        )

        win = int(0.40 * self.SR)
        hop = win // 2
        rms_before = [
            10.0 * math.log10(float(np.mean(spiky_bgm[i : i + win].astype(np.float64) ** 2)) + 1e-12)
            for i in range(0, n - win + 1, hop)
        ]
        rms_after = [
            10.0 * math.log10(float(np.mean(leveled_bgm[i : i + win].astype(np.float64) ** 2)) + 1e-12)
            for i in range(0, n - win + 1, hop)
        ]

        std_before = float(np.std(rms_before))
        std_after = float(np.std(rms_after))
        self.assertGreater(std_before, 3.5, f"Synthetic spiky test input not spiky enough: {std_before:.2f} dB")
        self.assertLessEqual(
            std_after,
            1.30,
            f"Leveled BGM short-term 400ms RMS std {std_after:.3f} dB exceeded 1.30 dB!",
        )

    def test_05_mix_3track_broadcast_lufs_stereo_and_zero_interword_pumping(self) -> None:
        """5. AudioStitcher.mix_3track_broadcast produces -16.0 +/- 1.0 LUFS, L != R, and 0 inter-word pumping."""
        stitcher = AudioStitcher(work_dir=self.tmp_dir)
        dur = 14.0
        n = int(self.SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float64)

        # Voice strictly above 500 Hz (600 Hz + 1200 Hz + 2400 Hz) with:
        #   - 0.40s comma pause: [1.00..2.40s] -> [2.80..4.20s]
        #   - 0.90s breath pause: [2.80..4.20s] -> [5.10..6.50s]
        #   - 1.60s clause pause: [5.10..6.50s] -> [8.10..9.60s]
        #   - 4.40s Golden Breath outro: [9.60..14.00s]
        # Because voice has ZERO energy < 300 Hz, low-pass filtering the final mix at 220 Hz isolates
        # the pure BGM bass foundation inside the rendered master mix!
        v_carrier = (
            0.28 * np.sin(2.0 * np.pi * 620.0 * t)
            + 0.20 * np.sin(2.0 * np.pi * 1240.0 * t)
            + 0.12 * np.sin(2.0 * np.pi * 2480.0 * t)
        ).astype(np.float32)
        voice = np.zeros(n, dtype=np.float32)
        for s_sec, e_sec in ((1.00, 2.40), (2.80, 4.20), (5.10, 6.50), (8.10, 9.60)):
            s_i, e_i = int(round(s_sec * self.SR)), int(round(e_sec * self.SR))
            voice[s_i:e_i] = _apply_short_cosine_edges(v_carrier[s_i:e_i], sr=self.SR)

        # True-stereo orchestral-like BGM with clean 110 Hz bass + harmonic pad
        bgm_l = (
            0.18 * np.sin(2.0 * np.pi * 110.0 * t)
            + 0.12 * np.sin(2.0 * np.pi * 330.0 * t)
            + 0.08 * np.sin(2.0 * np.pi * 880.0 * t)
        )
        bgm_r = (
            0.18 * np.sin(2.0 * np.pi * 110.0 * t + 0.35)
            + 0.12 * np.sin(2.0 * np.pi * 333.0 * t + 0.90)
            + 0.08 * np.sin(2.0 * np.pi * 884.0 * t + 1.40)
        )
        bgm_stereo = np.column_stack([bgm_l, bgm_r]).astype(np.float32)

        voice_wav = self.tmp_dir / "voice_clauses.wav"
        bgm_wav = self.tmp_dir / "bgm_stereo.wav"
        out_mp3 = self.tmp_dir / "broadcast_master.mp3"
        sf.write(str(voice_wav), voice, self.SR, subtype="PCM_24")
        sf.write(str(bgm_wav), bgm_stereo, self.SR, subtype="PCM_24")

        res_path = stitcher.mix_3track_broadcast(
            voice_track=voice_wav,
            bgm_track=bgm_wav,
            sfx_track=None,
            output_path=out_mp3,
            trim_bgm_loop_holes=False,
            target_lufs=-16.0,
            true_peak_dbtp=-1.5,
            two_pass_loudnorm=True,
        )
        self.assertTrue(res_path.is_file())

        # Verify -16.0 +/- 1.0 LUFS & True Peak safe
        bs1770 = verify_itu_bs1770_loudness(res_path, target_lufs=-16.0, tolerance_lu=1.0, max_true_peak_dbtp=-1.5)
        self.assertTrue(bs1770["within_ebu_r128_band"], f"LUFS out of -16.0 +/- 1.0 band: {bs1770}")
        self.assertTrue(bs1770["true_peak_safe"], f"True peak unsafe: {bs1770}")

        # Verify L != R true stereo
        stereo_info = stitcher.measure_stereo_field(res_path)
        self.assertGreater(stereo_info["max_abs_L_minus_R"], 0.02, f"Expected L != R stereo: {stereo_info}")

        # Verify ZERO inter-word / inter-clause BGM pumping across [1.20s .. 9.40s]
        mix_pcm, _ = sf.read(str(res_path), dtype="float32", always_2d=True)
        sos_lp = signal.butter(6, 210.0 / (0.5 * self.SR), btype="low", output="sos")
        bgm_low_band = signal.sosfiltfilt(sos_lp, np.mean(mix_pcm.astype(np.float64), axis=1))

        win = int(0.30 * self.SR)
        hop = int(0.10 * self.SR)
        speech_span = bgm_low_band[int(1.25 * self.SR) : int(9.35 * self.SR)]
        rms_trace_db = [
            10.0 * math.log10(float(np.mean(speech_span[i : i + win] ** 2)) + 1e-12)
            for i in range(0, len(speech_span) - win + 1, hop)
        ]
        peak_to_trough_db = float(np.max(rms_trace_db) - np.min(rms_trace_db))
        self.assertLessEqual(
            peak_to_trough_db,
            0.65,
            f"Inter-word BGM pumping detected! Peak-to-trough across 3 pauses = {peak_to_trough_db:.3f} dB",
        )

        # Also confirm BGM gently blooms back up during the 4.4s Golden Breath [11.2s .. 13.5s]
        breath_rms_db = 10.0 * math.log10(
            float(np.mean(bgm_low_band[int(11.2 * self.SR) : int(13.5 * self.SR)] ** 2)) + 1e-12
        )
        speech_rms_db = float(np.mean(rms_trace_db))
        swell_db = breath_rms_db - speech_rms_db
        self.assertGreater(swell_db, 4.5, f"Expected smooth Golden Breath bloom, got {swell_db:.2f} dB")
        self.assertLessEqual(swell_db, 8.0, f"Golden Breath swell too aggressive: {swell_db:.2f} dB")

    def test_06_chunked_overlap_save_streaming_low_memory_and_boundary_bridge(self) -> None:
        """6. Chunked overlap-save processor bridges <2.0s pauses across chunk seams in <85 MB RAM."""
        ducker = ZeroPumpingSpectralDucker(sr=self.SR, chunk_sec=10.0, overlap_sec=1.5)
        dur = 26.0
        n = int(self.SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float64)

        # Place a 1.45s (< 2.0s) inter-clause pause straddling the 10.0s chunk seam: [8.0..9.3s] & [10.75..12.5s]
        carrier = _synthesize_harmonic_speech(t)
        voice = np.zeros(n, dtype=np.float32)
        for s_sec, e_sec in ((2.0, 9.30), (10.75, 18.0)):
            s_i, e_i = int(round(s_sec * self.SR)), int(round(e_sec * self.SR))
            voice[s_i:e_i] = _apply_short_cosine_edges(carrier[s_i:e_i], sr=self.SR)

        bed = np.column_stack(
            [
                (0.15 * np.sin(2.0 * np.pi * 120.0 * t)).astype(np.float32),
                (0.15 * np.sin(2.0 * np.pi * 120.0 * t + 0.5)).astype(np.float32),
            ]
        )
        v_wav = self.tmp_dir / "stream_voice.wav"
        b_wav = self.tmp_dir / "stream_bed.wav"
        o_wav = self.tmp_dir / "stream_out.wav"
        sf.write(str(v_wav), voice, self.SR, subtype="PCM_24")
        sf.write(str(b_wav), bed, self.SR, subtype="PCM_24")

        tracemalloc.start()
        out_path = ducker.process_files_or_arrays(
            bed_source=b_wav,
            voice_source=v_wav,
            output_path=o_wav,
            chunk_sec=10.0,
            overlap_sec=1.5,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        peak_mb = peak_bytes / (1024.0 * 1024.0)
        self.assertLess(peak_mb, 85.0, f"Streaming peak memory {peak_mb:.2f} MB exceeded 85 MB!")
        self.assertTrue(Path(out_path).is_file())

        out_pcm, _ = sf.read(str(out_path), dtype="float32", always_2d=True)
        self.assertEqual(out_pcm.shape, (n, 2))

        # Across [8.2s .. 12.2s] (straddling the 10.0s chunk seam AND the 1.45s gap!), RMS must stay rock-flat!
        seam_span = out_pcm[int(8.2 * self.SR) : int(12.2 * self.SR), 0].astype(np.float64)
        win = int(0.25 * self.SR)
        seam_rms_db = [
            10.0 * math.log10(float(np.mean(seam_span[i : i + win] ** 2)) + 1e-12)
            for i in range(0, len(seam_span) - win + 1, win // 2)
        ]
        seam_ripple_db = float(np.max(seam_rms_db) - np.min(seam_rms_db))
        self.assertLessEqual(seam_ripple_db, 0.25, f"Chunk seam ripple {seam_ripple_db:.3f} dB exceeded 0.25 dB!")


if __name__ == "__main__":
    unittest.main()
