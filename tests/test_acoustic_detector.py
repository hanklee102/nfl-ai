"""Unit and Integration Tests for Acoustic Event Detector (Whistles & Crowd Surges)."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile

from src.acoustic_detector import AcousticEvent, AcousticEventDetector


class TestAcousticDetector(unittest.TestCase):
    """Test suite for AcousticEvent and AcousticEventDetector."""

    @classmethod
    def setUpClass(cls):
        """Synthesize test audio WAV files with genuine acoustic signatures."""
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="nfl_test_audio_"))
        cls.sample_rate = 16000

        # Audio 1: Synthetic 5-second track with 1 whistle and 1 crowd surge
        # 0.0s - 1.5s: quiet noise (std=0.005)
        # 1.5s - 1.9s: 3100 Hz pure tone whistle burst (amplitude=0.6)
        # 1.9s - 3.2s: quiet noise
        # 3.2s - 4.2s: crowd surge (broadband noise with amplitude=0.35, +18 dB above noise floor)
        # 4.2s - 5.0s: quiet noise
        duration = 5.0
        num_samples = int(cls.sample_rate * duration)
        t = np.linspace(0.0, duration, num_samples, endpoint=False)

        np.random.seed(42)
        base_noise = np.random.normal(0.0, 0.004, num_samples).astype(np.float32)

        # Inject 3100 Hz whistle at 1.5s - 1.9s
        whistle_mask = (t >= 1.5) & (t <= 1.9)
        whistle_wave = 0.60 * np.sin(2.0 * np.pi * 3100.0 * t)
        base_noise[whistle_mask] += whistle_wave[whistle_mask].astype(np.float32)

        # Inject crowd surge at 3.2s - 4.2s
        surge_mask = (t >= 3.2) & (t <= 4.2)
        surge_noise = np.random.normal(0.0, 0.25, np.sum(surge_mask)).astype(np.float32)
        base_noise[surge_mask] += surge_noise

        # Clamp to [-1.0, 1.0] and convert to 16-bit PCM
        audio_int16 = np.clip(base_noise * 32767.0, -32768.0, 32767.0).astype(np.int16)
        cls.test_wav_path = cls.temp_dir / "synthetic_game_audio.wav"
        wavfile.write(str(cls.test_wav_path), cls.sample_rate, audio_int16)

        # Audio 2: Out-of-band noise track (1000 Hz and 5500 Hz tones, no whistle in 2.8-3.4kHz)
        oob_noise = np.random.normal(0.0, 0.004, num_samples).astype(np.float32)
        oob_mask = (t >= 1.0) & (t <= 1.5)
        tone_1000 = 0.50 * np.sin(2.0 * np.pi * 1000.0 * t)
        oob_noise[oob_mask] += tone_1000[oob_mask].astype(np.float32)
        cls.oob_wav_path = cls.temp_dir / "out_of_band_audio.wav"
        oob_int16 = np.clip(oob_noise * 32767.0, -32768.0, 32767.0).astype(np.int16)
        wavfile.write(str(cls.oob_wav_path), cls.sample_rate, oob_int16)

    @classmethod
    def tearDownClass(cls):
        """Clean up temporary directory."""
        if cls.temp_dir.exists():
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def setUp(self):
        self.detector = AcousticEventDetector(sample_rate=16000)

    def test_acoustic_event_dataclass(self):
        """Verify AcousticEvent fields and dictionary serialization."""
        event = AcousticEvent(
            event_type="referee_whistle",
            timestamp=14.52,
            duration=0.45,
            confidence=0.92,
            energy_db=-12.4,
        )
        self.assertEqual(event.event_type, "referee_whistle")
        self.assertEqual(event.timestamp, 14.52)
        as_dict = event.to_dict()
        self.assertEqual(as_dict["event_type"], "referee_whistle")
        self.assertEqual(as_dict["duration"], 0.45)

    def test_load_audio_file(self):
        """Verify load_audio returns normalized float32 array."""
        sr, audio = self.detector.load_audio(self.test_wav_path)
        self.assertEqual(sr, 16000)
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(len(audio), 16000 * 5)
        self.assertLessEqual(np.max(audio), 1.0)
        self.assertGreaterEqual(np.min(audio), -1.0)

    def test_load_audio_file_not_found(self):
        """Verify FileNotFoundError for missing file."""
        with self.assertRaises(FileNotFoundError):
            self.detector.load_audio(self.temp_dir / "non_existent.wav")

    def test_detect_referee_whistle_accurate(self):
        """Verify 3.1 kHz referee whistle is detected at expected timestamp."""
        whistles = self.detector.detect_referee_whistles(self.test_wav_path)
        self.assertGreaterEqual(len(whistles), 1)

        primary_whistle = whistles[0]
        self.assertEqual(primary_whistle.event_type, "referee_whistle")
        # Whistle was injected at 1.50s - 1.90s
        self.assertAlmostEqual(primary_whistle.timestamp, 1.5, delta=0.15)
        self.assertGreaterEqual(primary_whistle.duration, 0.20)
        self.assertGreaterEqual(primary_whistle.confidence, 0.60)

    def test_detect_referee_whistle_rejects_out_of_band(self):
        """Verify 1000 Hz tone is not falsely identified as a whistle."""
        whistles = self.detector.detect_referee_whistles(self.oob_wav_path)
        self.assertEqual(len(whistles), 0)

    def test_detect_crowd_surges(self):
        """Verify crowd reaction surge (>+6 dB jump) is detected around 3.2s."""
        surges = self.detector.detect_crowd_surges(self.test_wav_path, jump_db=6.0)
        self.assertGreaterEqual(len(surges), 1)

        primary_surge = surges[0]
        self.assertEqual(primary_surge.event_type, "crowd_surge")
        # Surge was injected at 3.2s
        self.assertAlmostEqual(primary_surge.timestamp, 3.2, delta=0.35)
        self.assertGreaterEqual(primary_surge.energy_db, 6.0)

    def test_analyze_audio_track(self):
        """Verify analyze_audio_track returns complete summary dictionary."""
        summary = self.detector.analyze_audio_track(self.test_wav_path)
        self.assertEqual(summary["sample_rate"], 16000)
        self.assertAlmostEqual(summary["duration_seconds"], 5.0, delta=0.1)
        self.assertGreaterEqual(summary["whistle_count"], 1)
        self.assertGreaterEqual(summary["surge_count"], 1)
        self.assertGreaterEqual(summary["total_events"], 2)


if __name__ == "__main__":
    unittest.main()
