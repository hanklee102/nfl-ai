"""Unit and Integration Tests for Video Ingestion, Probing & Chunking Engine."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from config.settings import settings
from src.video_ingestion import VideoIngestionEngine, VideoMetadata


class TestVideoIngestion(unittest.TestCase):
    """Test suite for VideoMetadata and VideoIngestionEngine."""

    @classmethod
    def setUpClass(cls):
        """Synthesize a real test video file with both video and audio streams via ffmpeg or OpenCV."""
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="nfl_test_video_"))
        cls.test_video_path = cls.temp_dir / "sample_match.mp4"

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            # Generate a 4-second 640x360 test video with 30fps x264 and 16kHz sine audio
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f", "lavfi",
                "-i", "testsrc=duration=4:size=640x360:rate=30",
                "-f", "lavfi",
                "-i", "sine=frequency=1000:duration=4:sample_rate=16000",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                str(cls.test_video_path),
            ]
            subprocess.run(cmd, capture_output=True, check=True)
        else:
            # OpenCV fallback video creation
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(cls.test_video_path), fourcc, 30.0, (640, 360))
            for i in range(120):  # 4 seconds at 30fps
                frame = np.full((360, 640, 3), (i % 255, 100, 200), dtype=np.uint8)
                cv2.putText(frame, f"Frame {i}", (50, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                writer.write(frame)
            writer.release()

    @classmethod
    def tearDownClass(cls):
        """Clean up test artifacts."""
        if cls.temp_dir.exists():
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def setUp(self):
        self.engine = VideoIngestionEngine(
            cache_dir=self.temp_dir / "cache",
            proxies_dir=self.temp_dir / "proxies",
            temp_audio_dir=self.temp_dir / "audio",
        )

    def test_video_metadata_dataclass(self):
        """Verify VideoMetadata attributes, aspect ratio, and validity checks."""
        meta = VideoMetadata(
            duration_seconds=120.5,
            width=1920,
            height=1080,
            fps=59.94,
            bitrate=8000000,
            audio_channels=2,
            sample_rate=48000,
            codec="h264",
            format_name="mov,mp4,m4a,3gp,3g2,mj2",
            size_bytes=120000000,
        )
        self.assertTrue(meta.is_valid)
        self.assertAlmostEqual(meta.aspect_ratio, 1920 / 1080, places=3)
        as_dict = meta.to_dict()
        self.assertEqual(as_dict["width"], 1920)
        self.assertEqual(as_dict["codec"], "h264")

        invalid_meta = VideoMetadata(
            duration_seconds=0.0,
            width=0,
            height=0,
            fps=0.0,
            bitrate=0,
            audio_channels=0,
            sample_rate=0,
            codec="",
        )
        self.assertFalse(invalid_meta.is_valid)

    def test_probe_video_on_real_sample(self):
        """Verify probe_video accurately reads stream parameters."""
        meta = self.engine.probe_video(self.test_video_path)
        self.assertTrue(meta.is_valid)
        self.assertEqual(meta.width, 640)
        self.assertEqual(meta.height, 360)
        self.assertAlmostEqual(meta.fps, 30.0, delta=1.0)
        self.assertGreaterEqual(meta.duration_seconds, 3.8)
        self.assertLessEqual(meta.duration_seconds, 4.2)
        self.assertGreater(meta.size_bytes, 0)

    def test_probe_video_file_not_found(self):
        """Verify probe_video raises FileNotFoundError on missing file."""
        non_existent = self.temp_dir / "missing_file_xyz.mp4"
        with self.assertRaises(FileNotFoundError):
            self.engine.probe_video(non_existent)

    def test_probe_video_empty_file(self):
        """Verify probe_video raises ValueError on empty 0-byte file."""
        empty_file = self.temp_dir / "empty.mp4"
        empty_file.touch()
        with self.assertRaises(ValueError):
            self.engine.probe_video(empty_file)

    def test_generate_proxy_stream(self):
        """Verify proxy generation creates 360p @ 2fps video in designated cache."""
        proxy_path = self.engine.generate_proxy_stream(
            self.test_video_path,
            target_height=360,
            fps=2.0,
        )
        self.assertTrue(proxy_path.exists())
        self.assertGreater(proxy_path.stat().st_size, 0)

        # Probe generated proxy to verify resolution
        proxy_meta = self.engine.probe_video(proxy_path)
        self.assertEqual(proxy_meta.height, 360)
        self.assertAlmostEqual(proxy_meta.fps, 2.0, delta=0.5)

    def test_extract_audio_track(self):
        """Verify extraction of 16kHz mono WAV audio track."""
        if not self.engine.ffmpeg_available:
            self.skipTest("ffmpeg binary not available in PATH.")

        out_wav = self.temp_dir / "audio_out" / "sample.wav"
        extracted_wav = self.engine.extract_audio_track(self.test_video_path, output_wav=out_wav)
        self.assertTrue(extracted_wav.exists())
        self.assertGreater(extracted_wav.stat().st_size, 0)

        # Read back WAV header to verify 16kHz
        import wave
        with wave.open(str(extracted_wav), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getframerate(), 16000)
            self.assertEqual(wf.getsampwidth(), 2)  # 16-bit PCM

    def test_chunk_video_lossless(self):
        """Verify chunk_video creates segments for multi-minute/hour broadcasts."""
        if not self.engine.ffmpeg_available:
            self.skipTest("ffmpeg binary not available in PATH.")

        # Chunk the 4-second video into 2-second segments (should produce 2 chunks)
        chunk_dir = self.temp_dir / "chunks_test"
        chunks = self.engine.chunk_video(
            self.test_video_path,
            chunk_duration_sec=2.0,
            output_dir=chunk_dir,
        )
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertTrue(chunk.exists())
            self.assertGreater(chunk.stat().st_size, 0)

    def test_extract_play_clip(self):
        """Verify high-precision play clip extraction between start_ts and end_ts."""
        clip_path = self.temp_dir / "clips" / "play_01.mp4"
        extracted = self.engine.extract_play_clip(
            self.test_video_path,
            start_ts=1.0,
            end_ts=2.5,
            output_path=clip_path,
        )
        self.assertTrue(extracted.exists())
        self.assertGreater(extracted.stat().st_size, 0)

        clip_meta = self.engine.probe_video(extracted)
        self.assertAlmostEqual(clip_meta.duration_seconds, 1.5, delta=0.5)

    def test_extract_play_clip_invalid_bounds(self):
        """Verify ValueError when end_ts <= start_ts."""
        clip_path = self.temp_dir / "clips" / "bad.mp4"
        with self.assertRaises(ValueError):
            self.engine.extract_play_clip(self.test_video_path, start_ts=3.0, end_ts=2.0, output_path=clip_path)


if __name__ == "__main__":
    unittest.main()
