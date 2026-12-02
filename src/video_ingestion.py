"""NFL Video Ingestion, Stream Probing, Chunking & Proxy Generation Module.

Implements lossless 2-tier video decoding and chunking to guarantee Zero-OOM on
broadcast video files (1-2 hours) while strictly routing cached artifacts to D: drive.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

from config.settings import settings

logger = logging.getLogger("nfl_pipeline.video_ingestion")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


@dataclass
class VideoMetadata:
    """Detailed media container and stream metadata."""
    duration_seconds: float
    width: int
    height: int
    fps: float
    bitrate: int
    audio_channels: int
    sample_rate: int
    codec: str
    format_name: str = ""
    size_bytes: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to dictionary format."""
        return asdict(self)

    @property
    def aspect_ratio(self) -> float:
        """Return frame aspect ratio (width / height)."""
        if self.height <= 0:
            return 0.0
        return self.width / self.height

    @property
    def is_valid(self) -> bool:
        """Check if metadata indicates a valid video file."""
        return self.duration_seconds > 0.0 and self.width > 0 and self.height > 0


class VideoIngestionEngine:
    """Engine for video probing, proxy stream rendering, audio track extraction,

    and lossless chunking of broadcast football matches.
    """

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        proxies_dir: Optional[Path] = None,
        temp_audio_dir: Optional[Path] = None,
    ):
        self.cache_dir = Path(cache_dir or settings.CACHE_DIR)
        self.proxies_dir = Path(proxies_dir or settings.PROXIES_DIR)
        self.temp_audio_dir = Path(temp_audio_dir or settings.TEMP_AUDIO_DIR)

        # Guarantee directory existence on D: drive
        self.proxies_dir.mkdir(parents=True, exist_ok=True)
        self.temp_audio_dir.mkdir(parents=True, exist_ok=True)

        self._ffmpeg_bin = shutil.which("ffmpeg")
        self._ffprobe_bin = shutil.which("ffprobe")

    @property
    def ffmpeg_available(self) -> bool:
        """Check whether ffmpeg binary is discoverable in PATH."""
        return self._ffmpeg_bin is not None

    @property
    def ffprobe_available(self) -> bool:
        """Check whether ffprobe binary is discoverable in PATH."""
        return self._ffprobe_bin is not None

    def probe_video(self, video_path: Path) -> VideoMetadata:
        """Probe media container and streams via ffprobe with OpenCV fallback.

        Args:
            video_path: Absolute or relative Path to video file.

        Returns:
            VideoMetadata object.

        Raises:
            FileNotFoundError: If video file does not exist.
            ValueError: If file is not a valid video stream.
        """
        video_path = Path(video_path).resolve()
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        file_size = video_path.stat().st_size
        if file_size == 0:
            raise ValueError(f"Video file is empty (0 bytes): {video_path}")

        # Try ffprobe first for rich audio/video stream details
        if self._ffprobe_bin:
            try:
                cmd = [
                    self._ffprobe_bin,
                    "-v", "quiet",
                    "-print_format", "json",
                    "-show_format",
                    "-show_streams",
                    str(video_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
                probe_data = json.loads(proc.stdout)
                streams = probe_data.get("streams", [])
                format_info = probe_data.get("format", {})

                # Find primary video stream
                video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
                audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

                if video_stream is not None:
                    width = int(video_stream.get("width", 0))
                    height = int(video_stream.get("height", 0))
                    codec = str(video_stream.get("codec_name", "unknown"))

                    # Compute FPS from fraction
                    fps_str = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate", "30/1")
                    fps = 30.0
                    if "/" in fps_str:
                        num, den = fps_str.split("/")
                        if float(den) > 0:
                            fps = float(num) / float(den)
                    else:
                        fps = float(fps_str)

                    # Duration
                    duration = float(format_info.get("duration", 0.0))
                    if duration == 0.0 and "duration" in video_stream:
                        duration = float(video_stream.get("duration", 0.0))

                    bitrate = int(format_info.get("bit_rate", 0))
                    format_name = str(format_info.get("format_name", ""))

                    audio_channels = 0
                    sample_rate = 0
                    if audio_stream:
                        audio_channels = int(audio_stream.get("channels", 1))
                        sample_rate = int(audio_stream.get("sample_rate", 16000))

                    return VideoMetadata(
                        duration_seconds=round(duration, 3),
                        width=width,
                        height=height,
                        fps=round(fps, 3),
                        bitrate=bitrate,
                        audio_channels=audio_channels,
                        sample_rate=sample_rate,
                        codec=codec,
                        format_name=format_name,
                        size_bytes=file_size,
                    )
            except Exception as e:
                logger.warning(f"ffprobe probing failed on {video_path}: {e}. Falling back to OpenCV.")

        # OpenCV Fallback
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file with OpenCV: {video_path}")

        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
            frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0.0
            duration = (frame_count / fps) if fps > 0 else 0.0
            fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
            codec = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]).strip() or "mp4v"

            return VideoMetadata(
                duration_seconds=round(duration, 3),
                width=width,
                height=height,
                fps=round(fps, 3),
                bitrate=0,
                audio_channels=0,
                sample_rate=0,
                codec=codec,
                format_name="cv2_fallback",
                size_bytes=file_size,
            )
        finally:
            cap.release()

    def generate_proxy_stream(
        self,
        video_path: Path,
        output_dir: Optional[Path] = None,
        target_height: int = 360,
        fps: float = 2.0,
    ) -> Path:
        """Generate low-resolution proxy video (e.g. 360p @ 2fps) for rapid scanning.

        Args:
            video_path: Source video path.
            output_dir: Destination directory (defaults to settings.PROXIES_DIR).
            target_height: Target vertical resolution (default: 360).
            fps: Target sampling frame rate (default: 2.0 fps).

        Returns:
            Path to generated proxy mp4.
        """
        video_path = Path(video_path).resolve()
        target_dir = Path(output_dir or self.proxies_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        proxy_filename = f"{video_path.stem}_proxy_{target_height}p_{int(fps)}fps.mp4"
        output_path = target_dir / proxy_filename

        # If ffmpeg is available, use fast native transcode
        if self._ffmpeg_bin:
            cmd = [
                self._ffmpeg_bin,
                "-y",
                "-i", str(video_path),
                "-vf", f"scale=-2:{target_height},fps={fps}",
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-crf", "28",
                "-an",
                str(output_path),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0:
                logger.info(f"Generated proxy stream via ffmpeg: {output_path}")
                return output_path
            else:
                logger.warning(f"ffmpeg proxy creation failed: {result.stderr}. Falling back to OpenCV.")

        # OpenCV Fallback proxy generation
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot read video for proxy creation: {video_path}")

        src_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0

        if src_height <= 0:
            cap.release()
            raise ValueError(f"Invalid frame height {src_height} in {video_path}")

        target_width = int(src_width * (target_height / src_height))
        # Ensure dimensions are even numbers for x264/mp4v
        target_width = target_width - (target_width % 2)
        target_height = target_height - (target_height % 2)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (target_width, target_height))

        step = max(1, int(round(src_fps / fps)))
        frame_idx = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % step == 0:
                    resized = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)
                    writer.write(resized)
                frame_idx += 1
        finally:
            cap.release()
            writer.release()

        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError(f"Proxy file generation failed: {output_path}")

        logger.info(f"Generated proxy stream via OpenCV: {output_path}")
        return output_path

    def extract_audio_track(
        self,
        video_path: Path,
        output_wav: Optional[Path] = None,
    ) -> Path:
        """Extract 16kHz mono 16-bit PCM WAV audio track for acoustic detection and STT.

        Args:
            video_path: Source video path.
            output_wav: Optional target WAV path. Defaults to settings.TEMP_AUDIO_DIR / stem.wav.

        Returns:
            Path to extracted WAV audio file.
        """
        video_path = Path(video_path).resolve()
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        if output_wav is None:
            output_wav = self.temp_audio_dir / f"{video_path.stem}.wav"
        else:
            output_wav = Path(output_wav).resolve()

        output_wav.parent.mkdir(parents=True, exist_ok=True)

        if not self._ffmpeg_bin:
            raise RuntimeError("ffmpeg binary is required to extract audio tracks.")

        cmd = [
            self._ffmpeg_bin,
            "-y",
            "-i", str(video_path),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ac", "1",
            "-ar", "16000",
            str(output_wav),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0 or not output_wav.exists() or output_wav.stat().st_size == 0:
            raise RuntimeError(f"Audio extraction failed with ffmpeg: {result.stderr}")

        logger.info(f"Extracted 16kHz audio track: {output_wav} ({output_wav.stat().st_size} bytes)")
        return output_wav

    def chunk_video(
        self,
        video_path: Path,
        chunk_duration_sec: float = 300.0,
        output_dir: Optional[Path] = None,
    ) -> List[Path]:
        """Losslessly chunk long broadcast video (1-2 hours) into segments (e.g. 5 mins each)

        to guarantee Zero-OOM during downstream vision and OCR processing.

        Args:
            video_path: Source video path.
            chunk_duration_sec: Duration per chunk in seconds (default: 300.0s = 5 mins).
            output_dir: Destination directory. Defaults to cache/chunks/<stem>.

        Returns:
            List of Path objects for all chunk files created.
        """
        video_path = Path(video_path).resolve()
        meta = self.probe_video(video_path)
        total_duration = meta.duration_seconds

        if output_dir is None:
            target_dir = self.cache_dir / "chunks" / video_path.stem
        else:
            target_dir = Path(output_dir).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        if total_duration <= 0.0:
            raise ValueError(f"Invalid video duration {total_duration}s for chunking.")

        num_chunks = max(1, math.ceil(total_duration / chunk_duration_sec))
        chunks: List[Path] = []

        if not self._ffmpeg_bin:
            raise RuntimeError("ffmpeg binary is required for lossless video chunking.")

        for i in range(num_chunks):
            start_ts = i * chunk_duration_sec
            chunk_file = target_dir / f"chunk_{i:04d}_{int(start_ts)}s.mp4"

            cmd = [
                self._ffmpeg_bin,
                "-y",
                "-ss", str(start_ts),
                "-i", str(video_path),
                "-t", str(chunk_duration_sec),
                "-c", "copy",
                "-avoid_negative_ts", "1",
                str(chunk_file),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0 and chunk_file.exists() and chunk_file.stat().st_size > 0:
                chunks.append(chunk_file)
            else:
                logger.warning(f"Chunking slice {i} failed: {res.stderr}")

        if not chunks:
            raise RuntimeError(f"No video chunks could be produced for {video_path}")

        logger.info(f"Chunked {video_path.name} into {len(chunks)} segments in {target_dir}")
        return chunks

    def extract_play_clip(
        self,
        video_path: Path,
        start_ts: float,
        end_ts: float,
        output_path: Path,
    ) -> Path:
        """Extract a high-precision candidate play clip between start_ts and end_ts.

        Args:
            video_path: Source broadcast video.
            start_ts: Start timestamp in seconds.
            end_ts: End timestamp in seconds.
            output_path: Destination path for extracted play clip.

        Returns:
            Path to extracted play clip.
        """
        video_path = Path(video_path).resolve()
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if end_ts <= start_ts:
            raise ValueError(f"Invalid play clip boundary: start_ts={start_ts} >= end_ts={end_ts}")

        duration = end_ts - start_ts

        if self._ffmpeg_bin:
            cmd = [
                self._ffmpeg_bin,
                "-y",
                "-ss", str(max(0.0, start_ts)),
                "-to", str(end_ts),
                "-i", str(video_path),
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "22",
                "-c:a", "aac",
                "-avoid_negative_ts", "make_zero",
                str(output_path),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0:
                logger.info(f"Extracted play clip via ffmpeg: {output_path} ({duration:.2f}s)")
                return output_path
            else:
                logger.warning(f"ffmpeg play clip extraction failed: {result.stderr}. Trying OpenCV.")

        # OpenCV Fallback
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open {video_path} for clip extraction.")

        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        start_frame = int(max(0.0, start_ts) * fps)
        end_frame = int(end_ts * fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        curr_frame = start_frame
        try:
            while curr_frame <= end_frame:
                ret, frame = cap.read()
                if not ret:
                    break
                writer.write(frame)
                curr_frame += 1
        finally:
            cap.release()
            writer.release()

        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError(f"Failed to generate play clip at {output_path}")

        logger.info(f"Extracted play clip via OpenCV: {output_path} ({duration:.2f}s)")
        return output_path
