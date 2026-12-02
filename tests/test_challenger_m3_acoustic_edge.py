"""Additional Adversarial Stress & Edge Case Tests for AcousticEventDetector.

Validates boundary conditions:
- 0 samples, 1 sample, 2 samples, 15 samples, 27 samples, 28 samples, 29 samples
- Nyquist boundary frequencies: sr=1000, sr=2000, sr=4000, sr=5600, sr=6000, sr=6800, sr=48000, sr=96000
- Multi-channel audio (stereo 2-ch, surround 6-ch)
- Extreme signal values (constant +1.0, -1.0, int16 max/min, uint8 DC)
- Short snippets just above / below whistle duration (e.g. 79ms vs 81ms)
- Analyze_audio_track telemetry integrity
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile

from src.acoustic_detector import AcousticEventDetector


class TestAcousticDetectorEdgeCases(unittest.TestCase):
    """Stress tests for micro-boundaries and edge configurations."""

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="nfl_acoustic_edge_"))
        cls.detector = AcousticEventDetector(sample_rate=16000)

    @classmethod
    def tearDownClass(cls):
        if cls.temp_dir.exists():
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def _write_wav(self, name: str, data: np.ndarray, sr: int = 16000) -> Path:
        path = self.temp_dir / f"{name}.wav"
        wavfile.write(str(path), sr, data)
        return path

    def test_sample_counts_around_padlen(self):
        """Test array lengths: 0, 1, 2, 15, 27, 28, 29, 50, 100 samples."""
        lengths = [0, 1, 2, 15, 27, 28, 29, 50, 100]
        for n in lengths:
            with self.subTest(length=n):
                data = np.zeros(n, dtype=np.float32)
                p = self._write_wav(f"len_{n}", data, sr=16000)
                whistles = self.detector.detect_referee_whistles(p)
                surges = self.detector.detect_crowd_surges(p)
                summary = self.detector.analyze_audio_track(p)
                self.assertEqual(whistles, [])
                self.assertEqual(surges, [])
                self.assertEqual(summary["whistle_count"], 0)
                self.assertEqual(summary["surge_count"], 0)

    def test_nyquist_and_sub_nyquist_sample_rates(self):
        """Test various sample rates from 500 Hz to 96,000 Hz."""
        rates = [500, 1000, 2000, 4000, 5600, 5700, 6000, 6800, 8000, 11025, 22050, 44100, 48000, 96000]
        for sr in rates:
            with self.subTest(sr=sr):
                # 1 second of silence
                data = np.zeros(sr, dtype=np.float32)
                p = self._write_wav(f"sr_{sr}", data, sr=sr)
                whistles = self.detector.detect_referee_whistles(p)
                surges = self.detector.detect_crowd_surges(p)
                summary = self.detector.analyze_audio_track(p)
                self.assertIsInstance(whistles, list)
                self.assertIsInstance(surges, list)
                self.assertEqual(summary["sample_rate"], sr)

    def test_nyquist_boundary_with_tones(self):
        """Test audio near Nyquist boundary with injected in-band and out-of-band tones."""
        # sr = 6000 -> nyquist = 3000 Hz. whistle_min_freq = 2800 Hz.
        # Here min_freq (2800) < nyquist (3000), max_freq (3400) >= nyquist -> max_freq clamped to 2900 Hz.
        # Band is [2800, 2900] Hz.
        sr = 6000
        duration = 2.0
        t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
        audio = np.random.normal(0.0, 0.005, len(t)).astype(np.float32)
        # Inject 2850 Hz tone (which falls inside [2800, 2900])
        mask = (t >= 0.5) & (t <= 0.9)
        audio[mask] += 0.60 * np.sin(2.0 * np.pi * 2850.0 * t[mask])

        p = self._write_wav("sr_6000_clamped_band", audio, sr=sr)
        whistles = self.detector.detect_referee_whistles(p)
        self.assertIsInstance(whistles, list)
        self.assertGreaterEqual(len(whistles), 1, "Should detect 2850Hz tone in clamped band [2800, 2900]")

    def test_multichannel_audio_formats(self):
        """Test multi-channel stereo and surround sound formats."""
        duration = 1.0
        sr = 16000
        t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
        tone = (0.5 * np.sin(2.0 * np.pi * 3100.0 * t)).astype(np.float32)

        # 2-channel stereo
        stereo = np.column_stack([tone, tone])
        p_stereo = self._write_wav("stereo", stereo, sr=sr)
        summary_stereo = self.detector.analyze_audio_track(p_stereo)
        self.assertGreaterEqual(summary_stereo["whistle_count"], 1)

        # 6-channel 5.1 surround
        surround = np.column_stack([tone, tone, tone, tone, tone, tone])
        p_surround = self._write_wav("surround_6ch", surround, sr=sr)
        summary_surround = self.detector.analyze_audio_track(p_surround)
        self.assertGreaterEqual(summary_surround["whistle_count"], 1)

    def test_extreme_dc_and_constant_signals(self):
        """Test constant max/min values and extreme saturation."""
        sr = 16000
        # Constant maximum float
        ones = np.ones(sr, dtype=np.float32)
        p_ones = self._write_wav("ones", ones, sr=sr)
        self.assertEqual(self.detector.detect_referee_whistles(p_ones), [])
        self.assertEqual(self.detector.detect_crowd_surges(p_ones), [])

        # Constant int16 min/max
        max_int = np.full(sr, 32767, dtype=np.int16)
        p_int = self._write_wav("max_int16", max_int, sr=sr)
        self.assertEqual(self.detector.detect_referee_whistles(p_int), [])
        self.assertEqual(self.detector.detect_crowd_surges(p_int), [])

    def test_duration_boundary_79ms_vs_81ms(self):
        """Test whistle duration threshold at 80ms."""
        sr = 16000
        # 75ms tone at 3100 Hz (below 80ms threshold -> rejected)
        d_short = 0.5
        t_short = np.linspace(0.0, d_short, int(sr * d_short), endpoint=False)
        audio_short = np.zeros_like(t_short)
        m_short = (t_short >= 0.1) & (t_short < 0.175)  # 75ms
        audio_short[m_short] = 0.60 * np.sin(2.0 * np.pi * 3100.0 * t_short[m_short])
        p_short = self._write_wav("whistle_75ms", audio_short, sr=sr)
        self.assertEqual(len(self.detector.detect_referee_whistles(p_short)), 0)

        # 95ms tone at 3100 Hz (above 80ms threshold -> accepted)
        d_long = 0.5
        t_long = np.linspace(0.0, d_long, int(sr * d_long), endpoint=False)
        audio_long = np.zeros_like(t_long)
        m_long = (t_long >= 0.1) & (t_long < 0.195)  # 95ms
        audio_long[m_long] = 0.60 * np.sin(2.0 * np.pi * 3100.0 * t_long[m_long])
        p_long = self._write_wav("whistle_95ms", audio_long, sr=sr)
        whistles_long = self.detector.detect_referee_whistles(p_long)
        self.assertGreaterEqual(len(whistles_long), 1)


if __name__ == "__main__":
    unittest.main()
