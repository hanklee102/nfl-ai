"""Acoustic Event Detection Module for NFL Broadcasts.

Detects referee whistle acoustic spikes via Butterworth bandpass filtering (2.8-3.4 kHz)
and sudden crowd surges / roars via short-time RMS energy jump analysis.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal

from config.settings import settings

logger = logging.getLogger("nfl_pipeline.acoustic_detector")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


@dataclass
class AcousticEvent:
    """Acoustic landmark detected in the broadcast audio track."""
    event_type: str  # "referee_whistle" | "crowd_surge"
    timestamp: float
    duration: float
    confidence: float
    energy_db: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert acoustic event to dictionary."""
        return asdict(self)


class AcousticEventDetector:
    """Engine for detecting referee whistles and crowd reaction surges in NFL audio."""

    def __init__(
        self,
        sample_rate: int = 16000,
        whistle_min_freq: float = 2800.0,
        whistle_max_freq: float = 3400.0,
        whistle_threshold_sigma: float = 3.5,
        crowd_window_ms: float = 500.0,
        crowd_jump_db: float = 6.0,
    ):
        self.target_sample_rate = sample_rate
        self.whistle_min_freq = whistle_min_freq
        self.whistle_max_freq = whistle_max_freq
        self.whistle_threshold_sigma = whistle_threshold_sigma
        self.crowd_window_ms = crowd_window_ms
        self.crowd_jump_db = crowd_jump_db

    def load_audio(self, wav_path: Path) -> Tuple[int, np.ndarray]:
        """Load WAV audio file and convert to normalized mono float32 array.

        Args:
            wav_path: Path to WAV audio file.

        Returns:
            Tuple of (sample_rate, mono_float32_audio).
        """
        wav_path = Path(wav_path).resolve()
        if not wav_path.exists():
            raise FileNotFoundError(f"Audio file not found: {wav_path}")

        sr, data = wavfile.read(str(wav_path))

        # Convert to float32
        if data.dtype == np.int16:
            audio = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            audio = data.astype(np.float32) / 2147483648.0
        elif data.dtype == np.uint8:
            audio = (data.astype(np.float32) - 128.0) / 128.0
        else:
            audio = data.astype(np.float32)

        # Convert stereo to mono
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)

        return sr, audio

    def detect_referee_whistles(
        self,
        wav_path: Path,
        min_freq: Optional[float] = None,
        max_freq: Optional[float] = None,
        threshold_sigma: Optional[float] = None,
    ) -> List[AcousticEvent]:
        """Detect referee whistle sound bursts using a 4th-order Butterworth bandpass filter

        tuned to the 2.8 kHz - 3.4 kHz frequency range.

        Args:
            wav_path: Path to 16kHz WAV file.
            min_freq: Bandpass lower cutoff in Hz (default: 2800 Hz).
            max_freq: Bandpass upper cutoff in Hz (default: 3400 Hz).
            threshold_sigma: Envelope multiplier above mean noise (default: 3.5 sigma).

        Returns:
            List of detected referee whistle AcousticEvent instances.
        """
        min_freq = min_freq or self.whistle_min_freq
        max_freq = max_freq or self.whistle_max_freq
        threshold_sigma = threshold_sigma or self.whistle_threshold_sigma

        sr, audio = self.load_audio(wav_path)
        min_samples = int(sr * 0.08)
        if len(audio) < max(28, min_samples):
            return []

        nyquist = 0.5 * sr
        if min_freq >= nyquist:
            return []
        if max_freq >= nyquist:
            max_freq = nyquist - 100.0
        if min_freq >= max_freq:
            return []
        low = min_freq / nyquist
        high = max_freq / nyquist
        if low >= high or low >= 1.0:
            return []

        # 4th-order Butterworth bandpass filter
        b, a = signal.butter(4, [low, high], btype="bandpass")
        filtered = signal.filtfilt(b, a, audio)

        # Compute analytic signal amplitude envelope via Hilbert transform
        analytic = signal.hilbert(filtered)
        envelope = np.abs(analytic)

        # Robust noise floor estimation via Median Absolute Deviation (MAD)
        med_env = float(np.median(envelope))
        mad_env = float(np.median(np.abs(envelope - med_env)))
        robust_std = max(1.4826 * mad_env, 1e-6)
        threshold = med_env + (threshold_sigma * robust_std)

        # Minimum absolute floor to avoid noise bursts in silent audio
        abs_min_threshold = 0.015
        active_threshold = max(threshold, abs_min_threshold)

        above_thresh = envelope > active_threshold

        # Cluster contiguous peaks
        events: List[AcousticEvent] = []
        in_event = False
        start_idx = 0
        min_samples = int(sr * 0.08)  # at least 80ms whistle burst
        max_gap_samples = int(sr * 0.06)  # bridge micro-dips < 60ms
        gap_count = 0

        for idx, val in enumerate(above_thresh):
            if val:
                if not in_event:
                    in_event = True
                    start_idx = idx
                gap_count = 0
            else:
                if in_event:
                    gap_count += 1
                    if gap_count > max_gap_samples or idx == len(above_thresh) - 1:
                        end_idx = idx - gap_count
                        event_len = end_idx - start_idx
                        if event_len >= min_samples:
                            segment_raw = audio[start_idx:end_idx]
                            segment_filt = filtered[start_idx:end_idx]
                            # Purity ratio: energy concentrated in 2.8-3.4 kHz band vs total broadband energy
                            band_ratio = float(np.sum(segment_filt**2) / (np.sum(segment_raw**2) + 1e-12))
                            if band_ratio >= 0.20:
                                segment = envelope[start_idx:end_idx]
                                peak_amp = float(np.max(segment))
                                peak_db = float(20.0 * np.log10(peak_amp + 1e-9))
                                duration = float(event_len / sr)
                                ts = float(start_idx / sr)

                                # Confidence calculation based on relative height above noise floor
                                sigma_dist = (peak_amp - med_env) / max(robust_std, 1e-6)
                                confidence = min(0.99, max(0.50, float(sigma_dist / (threshold_sigma * 2.0))))

                                events.append(
                                    AcousticEvent(
                                        event_type="referee_whistle",
                                        timestamp=round(ts, 3),
                                        duration=round(duration, 3),
                                        confidence=round(confidence, 3),
                                        energy_db=round(peak_db, 2),
                                    )
                                )
                        in_event = False
                        gap_count = 0

        # Close pending event at end of audio
        if in_event:
            end_idx = len(above_thresh)
            event_len = end_idx - start_idx
            if event_len >= min_samples:
                segment_raw = audio[start_idx:end_idx]
                segment_filt = filtered[start_idx:end_idx]
                band_ratio = float(np.sum(segment_filt**2) / (np.sum(segment_raw**2) + 1e-12))
                if band_ratio >= 0.20:
                    segment = envelope[start_idx:end_idx]
                    peak_amp = float(np.max(segment))
                    peak_db = float(20.0 * np.log10(peak_amp + 1e-9))
                    duration = float(event_len / sr)
                    ts = float(start_idx / sr)
                    sigma_dist = (peak_amp - med_env) / max(robust_std, 1e-6)
                    confidence = min(0.99, max(0.50, float(sigma_dist / (threshold_sigma * 2.0))))
                    events.append(
                        AcousticEvent(
                            event_type="referee_whistle",
                            timestamp=round(ts, 3),
                            duration=round(duration, 3),
                            confidence=round(confidence, 3),
                            energy_db=round(peak_db, 2),
                        )
                    )

        logger.info(f"Detected {len(events)} referee whistles in {wav_path.name}")
        return events

    def detect_crowd_surges(
        self,
        wav_path: Path,
        window_ms: Optional[float] = None,
        jump_db: Optional[float] = None,
    ) -> List[AcousticEvent]:
        """Detect sudden crowd reaction surges (>+6 dB RMS jump) following key play events.

        Args:
            wav_path: Path to WAV audio file.
            window_ms: RMS window length in milliseconds (default: 500ms).
            jump_db: Minimum dB increase over rolling baseline (default: 6.0 dB).

        Returns:
            List of detected crowd surge AcousticEvent instances.
        """
        window_ms = window_ms or self.crowd_window_ms
        jump_db = jump_db or self.crowd_jump_db

        sr, audio = self.load_audio(wav_path)
        win_samples = int(sr * (window_ms / 1000.0))
        hop_samples = max(1, win_samples // 4)

        if len(audio) < max(28, win_samples):
            return []

        # Low-pass filter below 1000 Hz to isolate crowd roar from referee whistles
        nyquist = 0.5 * sr
        lp_cutoff = min(1000.0, nyquist - 100.0)
        if lp_cutoff <= 0:
            return []
        b_lp, a_lp = signal.butter(6, lp_cutoff / nyquist, btype="low")
        low_audio = signal.filtfilt(b_lp, a_lp, audio)

        # Calculate Short-Time RMS energy
        num_frames = (len(low_audio) - win_samples) // hop_samples + 1
        rms_vals = np.zeros(num_frames, dtype=np.float32)

        for i in range(num_frames):
            idx = i * hop_samples
            frame = low_audio[idx : idx + win_samples]
            rms_vals[i] = np.sqrt(np.mean(frame**2) + 1e-12)

        rms_db = 20.0 * np.log10(rms_vals + 1e-9)

        # Baseline: rolling median or smooth baseline across ~4 seconds
        baseline_frames = max(3, int((4000.0 / window_ms) * 4))
        surges: List[AcousticEvent] = []

        in_surge = False
        start_frame = 0
        min_surge_frames = max(2, int(0.30 / (hop_samples / sr)))

        for i in range(num_frames):
            b_start = max(0, i - baseline_frames)
            b_end = max(1, i - 2)
            if b_end > b_start:
                baseline_val = float(np.median(rms_db[b_start:b_end]))
            else:
                baseline_val = float(np.median(rms_db[: max(1, i + 1)]))

            diff = rms_db[i] - baseline_val

            if diff >= jump_db:
                if not in_surge:
                    in_surge = True
                    start_frame = i
            else:
                if in_surge:
                    end_frame = i
                    surge_len = end_frame - start_frame
                    if surge_len >= min_surge_frames:
                        # Window center timestamp represents surge onset
                        ts = float((start_frame * hop_samples + win_samples // 2) / sr)
                        duration = float((surge_len * hop_samples) / sr)
                        max_jump = float(np.max(rms_db[start_frame:end_frame] - baseline_val))
                        conf = min(0.95, max(0.40, float(max_jump / (jump_db * 2.5))))
                        surges.append(
                            AcousticEvent(
                                event_type="crowd_surge",
                                timestamp=round(ts, 3),
                                duration=round(duration, 3),
                                confidence=round(conf, 3),
                                energy_db=round(max_jump, 2),
                            )
                        )
                    in_surge = False

        if in_surge:
            end_frame = num_frames
            surge_len = end_frame - start_frame
            if surge_len >= min_surge_frames:
                ts = float((start_frame * hop_samples + win_samples // 2) / sr)
                duration = float((surge_len * hop_samples) / sr)
                max_jump = float(np.max(rms_db[start_frame:end_frame] - baseline_val))
                conf = min(0.95, max(0.40, float(max_jump / (jump_db * 2.5))))
                surges.append(
                    AcousticEvent(
                        event_type="crowd_surge",
                        timestamp=round(ts, 3),
                        duration=round(duration, 3),
                        confidence=round(conf, 3),
                        energy_db=round(max_jump, 2),
                    )
                )

        logger.info(f"Detected {len(surges)} crowd reaction surges in {wav_path.name}")
        return surges

    def analyze_audio_track(self, wav_path: Path) -> Dict[str, Any]:
        """Run full acoustic analysis (whistles and crowd surges) on an audio track.

        Args:
            wav_path: Audio track path.

        Returns:
            Structured dictionary with detected landmarks and duration telemetry.
        """
        wav_path = Path(wav_path).resolve()
        sr, audio = self.load_audio(wav_path)
        total_duration = round(len(audio) / max(1, sr), 3)

        whistles = self.detect_referee_whistles(wav_path)
        surges = self.detect_crowd_surges(wav_path)

        return {
            "file": wav_path.name,
            "sample_rate": sr,
            "duration_seconds": total_duration,
            "referee_whistles": [w.to_dict() for w in whistles],
            "crowd_surges": [s.to_dict() for s in surges],
            "whistle_count": len(whistles),
            "surge_count": len(surges),
            "total_events": len(whistles) + len(surges),
        }
