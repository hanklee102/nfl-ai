"""Realistic Mock NFL Match Broadcast Video & Audio Generator.

Synthesizes a broadcast-quality 60-second 720p 30fps NFL video clip
(samples/sample_match_60s.mp4) complete with:
  1. Synthetic playing field backdrop with yard lines, numbers, and animated players.
  2. Broadcast Scorebug HUD overlay with OCR-trackable team scores, game clock,
     down & distance transitions ('1st & 10' -> '2nd & 4' -> '1st & 10'), and yardlines.
  3. High-fidelity audio track featuring ambient crowd murmur, realistic referee whistle
     bursts at ~3.1 kHz (matching AudioModelConfig bandpass), and post-play crowd excitement
     surges (>+6 dB RMS).
  4. Strict D: drive containment for all intermediate cache and rendered files.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal

from config.settings import settings
from src.video_ingestion import VideoIngestionEngine

logger = logging.getLogger("nfl_pipeline.mock_generator")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def generate_synthetic_audio(
    duration: float = 60.0,
    sample_rate: int = 16000,
    whistle_times: Tuple[float, float] = (18.5, 44.0),
    surge_offsets: Tuple[float, float] = (0.5, 0.5),
) -> np.ndarray:
    """Generate 16kHz broadcast audio track with stadium crowd and referee whistles.

    Args:
        duration: Total audio length in seconds.
        sample_rate: Sampling frequency in Hz (default: 16000).
        whistle_times: Exact start timestamps for referee whistle bursts.
        surge_offsets: Delay after whistle start when crowd surge peaks.

    Returns:
        Mono float32 numpy array with values in [-1.0, 1.0].
    """
    total_samples = int(duration * sample_rate)
    t = np.linspace(0, duration, total_samples, endpoint=False)

    # 1. Base stadium crowd murmur (low-pass filtered white noise below 800 Hz)
    rng = np.random.default_rng(2026)
    noise_raw = rng.normal(0, 0.035, total_samples).astype(np.float32)
    nyquist = 0.5 * sample_rate
    b_lp, a_lp = signal.butter(4, min(800.0, nyquist - 50.0) / nyquist, btype="low")
    crowd_audio = signal.filtfilt(b_lp, a_lp, noise_raw).astype(np.float32)

    # 2. Add crowd reaction surges (>+6 dB RMS jump) following play conclusions
    for w_time, s_offset in zip(whistle_times, surge_offsets):
        surge_start = w_time + s_offset
        surge_end = min(duration, surge_start + 5.0)
        surge_mask = (t >= surge_start) & (t <= surge_end)
        count = int(np.sum(surge_mask))
        if count > 0:
            # Create smooth Hann-like surge envelope
            surge_env = np.hanning(count).astype(np.float32)
            # Add powerful low-frequency roar
            surge_noise = rng.normal(0, 0.16, count).astype(np.float32) * surge_env
            crowd_audio[surge_mask] += surge_noise

    # Smooth the combined crowd audio
    crowd_audio = signal.filtfilt(b_lp, a_lp, crowd_audio).astype(np.float32)

    # 3. Add referee whistle bursts at 3.1 kHz (3,100 Hz bandpass)
    audio = crowd_audio.copy()
    whistle_duration = 0.60  # 600ms burst

    for w_start in whistle_times:
        w_mask = (t >= w_start) & (t <= w_start + whistle_duration)
        w_t = t[w_mask]
        count = len(w_t)
        if count > 0:
            # Dual-tone referee whistle (3100 Hz primary + 3160 Hz secondary flutter)
            whistle_tone = (
                0.65 * np.sin(2 * np.pi * 3100.0 * w_t)
                + 0.20 * np.sin(2 * np.pi * 3160.0 * w_t)
            ).astype(np.float32)
            # Window to avoid harsh clicks at boundaries
            env = np.hanning(count).astype(np.float32)
            audio[w_mask] += whistle_tone * env

    # Normalize audio to prevent clipping
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max(1.0, max_val * 1.05)

    return audio.astype(np.float32)


def render_broadcast_frame(
    frame_idx: int,
    total_frames: int,
    fps: float = 30.0,
    width: int = 1280,
    height: int = 720,
) -> np.ndarray:
    """Render a single 720p broadcast NFL video frame with field and Scorebug HUD.

    Args:
        frame_idx: 0-based frame index.
        total_frames: Total number of frames in video.
        fps: Video frame rate (default: 30.0).
        width: Frame width in pixels (1280).
        height: Frame height in pixels (720).

    Returns:
        BGR numpy ndarray of shape (height, width, 3).
    """
    t = frame_idx / fps
    frame = np.zeros((height, width, 3), dtype=np.uint8)

    # -------------------------------------------------------------
    # 1. Football Field Backdrop
    # -------------------------------------------------------------
    # Grass gradient base (deep emerald green with subtle horizontal stripes)
    grass_dark = np.array([32, 118, 32], dtype=np.uint8)
    grass_light = np.array([38, 138, 38], dtype=np.uint8)
    stripe_w = 120

    for x in range(0, width, stripe_w):
        c = grass_light if ((x // stripe_w) % 2 == 0) else grass_dark
        frame[:, x : min(width, x + stripe_w)] = c

    # Yard lines every 120 pixels
    yard_numbers = ["30", "40", "50", "40", "30", "20", "10", "G"]
    for i, x in enumerate(range(100, width - 100, 120)):
        # White yardline
        cv2.line(frame, (x, 40), (x, 560), (255, 255, 255), 2)
        # Hash marks
        cv2.line(frame, (x, 240), (x + 8, 240), (255, 255, 255), 2)
        cv2.line(frame, (x, 360), (x + 8, 360), (255, 255, 255), 2)
        # Yard numbers painted on field
        if i < len(yard_numbers):
            num_str = yard_numbers[i]
            cv2.putText(
                frame,
                num_str,
                (x - 22, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (230, 240, 230),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                num_str,
                (x - 22, 480),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (230, 240, 230),
                2,
                cv2.LINE_AA,
            )

    # Scrimmage & First Down Markers
    # Play 1: Line of Scrimmage at BUF 40 (x = 340), 1st Down line at BUF 30 (x = 460)
    # Play 2: Line of Scrimmage at BUF 34 (x = 412), 1st Down line at BUF 30 (x = 460)
    if t < 19.5:
        los_x = 340
        fd_x = 460
    elif t < 45.0:
        los_x = 412
        fd_x = 460
    else:
        los_x = 600
        fd_x = 720

    # Line of Scrimmage (Blue)
    cv2.line(frame, (los_x, 40), (los_x, 560), (220, 100, 20), 3)
    # First Down Line (Bright Yellow)
    cv2.line(frame, (fd_x, 40), (fd_x, 560), (0, 230, 240), 3)

    # -------------------------------------------------------------
    # 2. Simulated Player Contours (Animated for Tactical Vision)
    # -------------------------------------------------------------
    # Offense: Kansas City Chiefs (Red/Gold jerseys)
    # Defense: Buffalo Bills (Blue/White jerseys)
    off_color = (20, 20, 200)      # Red in BGR
    off_trim = (30, 215, 255)      # Gold trim
    def_color = (200, 60, 20)      # Blue in BGR
    def_trim = (245, 245, 245)     # White trim

    # Compute tactical movement offset during plays
    # Play 1: Snap at 8.0s, action until whistle at 18.5s
    # Play 2: Snap at 35.0s, action until whistle at 44.0s
    p1_active = 8.0 <= t <= 18.5
    p2_active = 35.0 <= t <= 44.0

    move_x = 0.0
    move_y = 0.0
    if p1_active:
        dt = t - 8.0
        move_x = min(120.0, dt * 11.5)
        move_y = math.sin(dt * 2.0) * 15.0
    elif p2_active:
        dt = t - 35.0
        move_x = min(180.0, dt * 20.0)
        move_y = math.sin(dt * 1.5) * 10.0

    # Offensive Line (5 players at LOS)
    for dy in (-60, -30, 0, 30, 60):
        ox = los_x - 18
        oy = 300 + dy
        cv2.circle(frame, (int(ox), int(oy)), 8, off_color, -1)
        cv2.circle(frame, (int(ox), int(oy)), 8, off_trim, 1)

    # Defensive Line (4 players across LOS)
    for dy in (-45, -15, 15, 45):
        dx = los_x + 18
        dy_pos = 300 + dy
        cv2.circle(frame, (int(dx), int(dy_pos)), 8, def_color, -1)
        cv2.circle(frame, (int(dx), int(dy_pos)), 8, def_trim, 1)

    # Quarterback & Ball Carrier
    qb_x = los_x - 45 + (move_x * 0.3 if (p1_active or p2_active) else 0)
    qb_y = 300 + move_y
    cv2.circle(frame, (int(qb_x), int(qb_y)), 9, off_color, -1)
    cv2.circle(frame, (int(qb_x), int(qb_y)), 9, off_trim, 2)

    # Running Back
    rb_x = los_x - 70 + (move_x if p2_active else 0)
    rb_y = 300 + (move_y if p2_active else 0)
    cv2.circle(frame, (int(rb_x), int(rb_y)), 9, off_color, -1)
    cv2.circle(frame, (int(rb_x), int(rb_y)), 9, off_trim, 1)

    # Wide Receivers (running routes downfield during play)
    wr1_x = los_x + (move_x * 1.5 if p1_active else 0)
    wr1_y = 180 + (move_y * 0.5 if p1_active else 0)
    cv2.circle(frame, (int(wr1_x), int(wr1_y)), 8, off_color, -1)

    # Defensive Backs covering receivers
    db1_x = wr1_x + 20
    db1_y = wr1_y
    cv2.circle(frame, (int(db1_x), int(db1_y)), 8, def_color, -1)

    # -------------------------------------------------------------
    # 3. Broadcast HUD (Scorebug Overlay)
    # -------------------------------------------------------------
    # Bottom banner located between y = 580 and y = 695
    # Detected by ScorebugOCREngine: bottom 80%-98% of frame
    ymin, ymax = 580, 695
    xmin, xmax = 50, 1230

    # Semi-transparent dark background slate
    sub_slate = frame[ymin:ymax, xmin:xmax]
    slate_bg = np.full_like(sub_slate, (18, 22, 28))
    # Blend 85% slate with 15% grass
    cv2.addWeighted(slate_bg, 0.90, sub_slate, 0.10, 0, sub_slate)
    frame[ymin:ymax, xmin:xmax] = sub_slate

    # Outer border
    cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (210, 215, 220), 2)
    # Top golden accent line
    cv2.line(frame, (xmin, ymin + 3), (xmax, ymin + 3), (0, 215, 255), 2)

    # Determine Telemetry based on timestamp
    if t < 19.5:
        dd_str = "1st & 10"
        yard_str = "BUF 40"
        # Clock ticking down from 02:15 to 02:00
        sec_rem = max(120, int(135 - t))
        m, s = divmod(sec_rem, 60)
        clock_str = f"{m:02d}:{s:02d}"
        play_clk = str(max(8, int(25 - t))) if t < 8.0 else ""
    elif t < 45.0:
        dd_str = "2nd & 4"
        yard_str = "BUF 34"
        # Clock ticking down from 02:00 to 01:47
        sec_rem = max(107, int(120 - (t - 19.5) * 0.5))
        m, s = divmod(sec_rem, 60)
        clock_str = f"{m:02d}:{s:02d}"
        play_clk = str(max(10, int(40 - (t - 19.5)))) if (19.5 <= t < 35.0) else ""
    else:
        dd_str = "1st & 10"
        yard_str = "BUF 15"
        clock_str = "01:45"
        play_clk = "25"

    # Draw Section Chips & Text
    # 1. Team 1: KC 24 (Red background chip)
    cv2.rectangle(frame, (xmin + 15, ymin + 14), (xmin + 165, ymax - 14), (20, 20, 160), -1)
    cv2.putText(
        frame,
        "KC 24",
        (xmin + 30, ymin + 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )

    # 2. Team 2: BUF 20 (Blue background chip)
    cv2.rectangle(frame, (xmin + 175, ymin + 14), (xmin + 335, ymax - 14), (160, 40, 20), -1)
    cv2.putText(
        frame,
        "BUF 20",
        (xmin + 190, ymin + 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )

    # 3. Down & Distance: 1st & 10 / 2nd & 4 (Yellow accent text)
    cv2.putText(
        frame,
        dd_str,
        (xmin + 370, ymin + 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 220, 255),
        3,
        cv2.LINE_AA,
    )

    # 4. Ball On / Yardline: BUF 40 / BUF 34 / BUF 15
    cv2.putText(
        frame,
        yard_str,
        (xmin + 580, ymin + 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )

    # 5. Quarter: 4th QTR
    cv2.putText(
        frame,
        "4th QTR",
        (xmin + 770, ymin + 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )

    # 6. Game Clock: 02:15 -> 02:00 -> 01:45
    cv2.putText(
        frame,
        clock_str,
        (xmin + 950, ymin + 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )

    # 7. Play Clock: 25 / 40
    if play_clk:
        cv2.putText(
            frame,
            play_clk,
            (xmin + 1090, ymin + 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )

    return frame


def generate_mock_match_video(
    output_path: Optional[Path] = None,
    duration: float = 60.0,
    fps: float = 30.0,
    resolution: str = "720p",
    force: bool = False,
) -> Path:
    """Generate realistic 60s sample NFL broadcast video and multiplex with audio.

    Args:
        output_path: Destination path for sample MP4.
        duration: Video duration in seconds (default: 60.0).
        fps: Frame rate (default: 30.0).
        resolution: Video resolution '720p' (1280x720) or '1080p' (1920x1080).
        force: Overwrite existing file if true.

    Returns:
        Path to generated video file.
    """
    if output_path is None:
        target_path = settings.SAMPLES_DIR / "sample_match_60s.mp4"
    else:
        target_path = Path(output_path).resolve()

    target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.exists() and not force:
        logger.info(f"Target sample video already exists: {target_path} (use --force to overwrite)")
        return target_path

    width, height = (1280, 720) if resolution == "720p" else (1920, 1080)
    total_frames = int(duration * fps)

    logger.info(f"Generating realistic NFL sample match: {duration:.1f}s @ {fps}fps ({width}x{height})")
    logger.info("Synthesizing broadcast audio track (stadium crowd, 3.1kHz whistle, crowd surge)...")

    # Audio synthesis (16kHz mono)
    sample_rate = 16000
    audio_data = generate_synthetic_audio(
        duration=duration,
        sample_rate=sample_rate,
        whistle_times=(18.5, 44.0),
        surge_offsets=(0.5, 0.5),
    )

    # Save audio temporarily to D: drive temp directory
    temp_dir = Path(settings.CACHE_DIR) / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_wav = temp_dir / f"mock_audio_{os.getpid()}.wav"
    audio_int16 = np.clip(audio_data * 32767.0, -32768.0, 32767.0).astype(np.int16)
    wavfile.write(str(temp_wav), sample_rate, audio_int16)

    # Check for ffmpeg binary
    ffmpeg_bin = shutil.which("ffmpeg")

    if ffmpeg_bin:
        # Stream raw frames directly into ffmpeg pipe for maximum speed & quality
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
            "-pix_fmt", "bgr24",
            "-r", str(fps),
            "-i", "pipe:0",
            "-i", str(temp_wav),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "ultrafast",
            "-c:a", "aac",
            "-b:a", "128k",
            "-shortest",
            str(target_path),
        ]

        logger.info("Encoding video stream via ffmpeg subprocess...")
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        try:
            for idx in range(total_frames):
                frame = render_broadcast_frame(idx, total_frames, fps, width, height)
                proc.stdin.write(frame.tobytes())
                if (idx + 1) % 300 == 0:
                    pct = int(((idx + 1) / total_frames) * 100)
                    logger.info(f"Rendering frames: {pct}% complete ({idx + 1}/{total_frames})")
            proc.stdin.close()
            proc.wait(timeout=60)
        except Exception as e:
            proc.kill()
            raise RuntimeError(f"FFmpeg encoding failed: {e}")
    else:
        # Fallback to OpenCV VideoWriter
        logger.warning("ffmpeg not found in PATH; falling back to OpenCV VideoWriter")
        temp_avi = temp_dir / f"mock_video_{os.getpid()}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(temp_avi), fourcc, fps, (width, height))
        for idx in range(total_frames):
            frame = render_broadcast_frame(idx, total_frames, fps, width, height)
            writer.write(frame)
        writer.release()
        shutil.move(temp_avi, target_path)

    # Clean up temporary audio
    temp_wav.unlink(missing_ok=True)

    # Verify generated video with VideoIngestionEngine
    engine = VideoIngestionEngine()
    meta = engine.probe_video(target_path)
    logger.info(
        f"Successfully generated mock match video: {target_path} "
        f"({meta.duration_seconds:.1f}s, {meta.width}x{meta.height}, {meta.size_bytes / (1024*1024):.2f} MB)"
    )

    return target_path


def main() -> int:
    """CLI entrypoint for realistic NFL match mock video generator."""
    parser = argparse.ArgumentParser(
        description="Generate realistic 60s broadcast NFL mock match video (720p/30fps with audio)."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(settings.SAMPLES_DIR),
        help=f"Target directory for output video (default: {settings.SAMPLES_DIR})",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="sample_match_60s.mp4",
        help="Target video filename (default: sample_match_60s.mp4)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
        help="Duration of match clip in seconds (default: 60.0)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Frame rate in fps (default: 30.0)",
    )
    parser.add_argument(
        "--resolution",
        type=str,
        default="720p",
        choices=["720p", "1080p"],
        help="Video resolution (default: 720p)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing sample if already present",
    )
    args = parser.parse_args()

    out_path = Path(args.output_dir) / args.output_name
    try:
        generate_mock_match_video(
            output_path=out_path,
            duration=args.duration,
            fps=args.fps,
            resolution=args.resolution,
            force=args.force,
        )
        return 0
    except Exception as e:
        logger.error(f"Failed to generate mock match video: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
