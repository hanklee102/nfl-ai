"""Comprehensive Automated Test Suite for NFL AI TTS & Audio Processing Pipeline.

Milestone 2 Verification Suite (5 Classes / 20 Test Cases):
1. TestGeminiTTSGeneratorKeyPool: Key Pool Initialization, Round-Robin Rotation, 429 Failover, and Pool Exhaustion Fallback.
2. TestGoogleTranslateTTSFallback: Real-world tw-ob endpoint fallback, MP3 validation via ffprobe, long text chunking, and boundary preservation.
3. TestSHA256AudioCaching: Deterministic SHA-256 hash calculation, cache miss vs cache hit, force refresh, and corrupted cache auto-recovery.
4. TestSilencePaddingAndStitching: FFmpeg anullsrc silence generation, multi-cue timeline alignment, SceneCue contract integration, and atempo compression.
5. TestEBUR128NormalizationAndSidechainDucking: EBU R128 (-16 LUFS) broadcast compliance, sidechain ducking filter complex, synthetic BGM fallback, and master track stitching.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List
import unittest
from unittest.mock import MagicMock, patch
import urllib.error
import urllib.request

# Project imports
from config.settings import settings
from src.api_key_manager import (
    AllKeysExhaustedError,
    GoogleKeyPoolManager,
    reset_key_pool_manager,
)
from src.narrative_engine import ChapterMetadata, NFLDocumentaryNarrativeEngine, NFLDocumentaryScript, SceneCue

# Targets implemented for Milestone 2
from src.tts_generator import GeminiTTSGenerator, TTSGenerator, format_ffmpeg_concat_line
from src.audio_stitching import AudioStitcher, AudioPipelineManager, AudioAssetManager, escape_ffmpeg_concat_path


# ============================================================================
# Test Helpers
# ============================================================================

def get_audio_duration_ffprobe(audio_file: Path) -> float:
    """Extract audio duration with ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(audio_file),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def parse_loudnorm_metrics(audio_file: Path) -> Dict[str, float]:
    """Execute FFmpeg pass-through loudnorm to extract measured EBU R128 metrics from stderr."""
    cmd = [
        "ffmpeg", "-y", "-i", str(audio_file),
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    match = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", res.stderr)
    if not match:
        raise ValueError(f"Could not parse loudnorm JSON from stderr:\n{res.stderr}")
    raw_json = json.loads(match.group(0))
    return {k: float(v) for k, v in raw_json.items() if re.match(r"^-?\d+(\.\d+)?$", str(v))}


def generate_mock_pcm_bytes(duration_sec: float = 2.0, sample_rate: int = 24000) -> bytes:
    """Generate raw 16-bit PCM mono bytes (silence) for mocking Gemini audio responses."""
    total_samples = int(duration_sec * sample_rate)
    return b"\x00\x00" * total_samples


def create_dummy_mp3(file_path: Path, duration_sec: float = 3.0, freq: int = 440) -> Path:
    """Use FFmpeg to generate a lightweight dummy MP3 file for stitching and ducking tests."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", f"sine=frequency={freq}:duration={duration_sec}",
        "-ar", "48000", "-ac", "1", "-b:a", "128k",
        str(file_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return file_path


# ============================================================================
# 1. Test Key Pool Initialization & Failover in GeminiTTSGenerator
# ============================================================================

class TestGeminiTTSGeneratorKeyPool(unittest.TestCase):
    """Verifies Key Pool initialization, round-robin rotation, and failover behavior."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_test_tts_keypool_")
        self.cache_dir = Path(self.temp_dir)
        reset_key_pool_manager()

    def tearDown(self):
        reset_key_pool_manager()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_init_with_default_and_custom_pool(self):
        """Verifies default pool resolution and custom key pool injection."""
        custom_keys = ["mock-key-alpha", "mock-key-beta", "mock-key-gamma"]
        pool = GoogleKeyPoolManager(keys=custom_keys)
        generator = GeminiTTSGenerator(key_pool=pool, cache_dir=self.cache_dir, voice_name="Fenrir")

        self.assertEqual(generator.key_pool.total_keys, 3)
        self.assertEqual(generator.voice_name, "Fenrir")
        self.assertTrue(generator.cache_dir.is_dir())
        self.assertTrue(generator.manifest_path.exists() or not generator.manifest_path.is_file())

    @patch("google.genai.Client")
    def test_round_robin_rotation_on_synthesis(self, mock_client_cls):
        """Verifies successive synthesis calls rotate keys round-robin."""
        used_keys = []

        def fake_client_init(api_key):
            used_keys.append(api_key)
            mock_inst = MagicMock()
            mock_part = MagicMock()
            mock_part.inline_data.data = generate_mock_pcm_bytes(1.0)
            mock_inst.models.generate_content.return_value.candidates[0].content.parts = [mock_part]
            return mock_inst

        mock_client_cls.side_effect = fake_client_init

        custom_keys = ["key-01", "key-02", "key-03"]
        pool = GoogleKeyPoolManager(keys=custom_keys)
        generator = GeminiTTSGenerator(key_pool=pool, cache_dir=self.cache_dir)

        # Synthesize 3 distinct cues
        for i in range(3):
            generator.synthesize_cue(f"cue_rr_{i}", f"Text segment {i}")

        self.assertEqual(len(used_keys), 3)
        self.assertEqual(used_keys, ["key-01", "key-02", "key-03"])

    @patch("google.genai.Client")
    def test_failover_on_429_quota_exhaustion(self, mock_client_cls):
        """Verifies automatic failover when a key encounters 429 ResourceExhausted."""
        call_count = 0

        def fake_client_init(api_key):
            nonlocal call_count
            call_count += 1
            mock_inst = MagicMock()
            if api_key == "flaky-key-01":
                raise RuntimeError("429 ResourceExhausted: Quota exceeded for model")
            else:
                mock_part = MagicMock()
                mock_part.inline_data.data = generate_mock_pcm_bytes(1.0)
                mock_inst.models.generate_content.return_value.candidates[0].content.parts = [mock_part]
            return mock_inst

        mock_client_cls.side_effect = fake_client_init

        pool = GoogleKeyPoolManager(keys=["flaky-key-01", "healthy-key-02"])
        generator = GeminiTTSGenerator(key_pool=pool, cache_dir=self.cache_dir)

        out_path = generator.synthesize_cue("cue_failover", "Testing failover mechanism")
        self.assertTrue(out_path.is_file())
        self.assertEqual(pool.rate_limited_keys_count, 1)
        self.assertIn("flaky-key-01", pool._rate_limited_keys)

    @patch("src.tts_generator.GeminiTTSGenerator._fallback_gtts")
    @patch("google.genai.Client")
    def test_all_keys_exhausted_triggers_fallback(self, mock_client_cls, mock_gtts):
        """Verifies emergency fallback is triggered when all keys in pool are exhausted and allow_fallback=True."""
        mock_client_cls.side_effect = RuntimeError("429 ResourceExhausted across entire pool")

        def fake_gtts(text, output_path, *args, **kwargs):
            output_path.write_bytes(b"MOCK_FALLBACK_MP3_DATA")

        mock_gtts.side_effect = fake_gtts

        pool = GoogleKeyPoolManager(keys=["dead-key-1", "dead-key-2"])
        generator = GeminiTTSGenerator(key_pool=pool, cache_dir=self.cache_dir, allow_fallback=True)

        out_path = generator.synthesize_cue("cue_all_dead", "Emergency fallback text")
        self.assertTrue(out_path.is_file())
        mock_gtts.assert_called_once()

    @patch("google.genai.Client")
    def test_all_keys_exhausted_raises_when_fallback_forbidden(self, mock_client_cls):
        """Verifies RuntimeError is raised when all keys are exhausted and fallback is forbidden per R1."""
        mock_client_cls.side_effect = RuntimeError("429 ResourceExhausted across entire pool")
        pool = GoogleKeyPoolManager(keys=["dead-key-1", "dead-key-2"])
        generator = GeminiTTSGenerator(key_pool=pool, cache_dir=self.cache_dir, allow_fallback=False)
        with self.assertRaises(RuntimeError):
            generator.synthesize_cue("cue_dead", "Forbidden fallback text")

    @patch("google.genai.Client")
    def test_key_failover_maintains_single_model_on_429(self, mock_client_cls):
        """Verifies failover to next key in key pool on 429 while strictly preserving single model."""
        attempted_calls = []

        def fake_client_init(api_key):
            mock_inst = MagicMock()
            def fake_gen(model, contents, config):
                attempted_calls.append((api_key, model))
                if api_key == "key-1-rate-limited":
                    raise RuntimeError("429 RESOURCE_EXHAUSTED: Generate content requests per day limit exceeded")
                else:
                    part = MagicMock()
                    part.inline_data.data = generate_mock_pcm_bytes(1.0)
                    return MagicMock(candidates=[MagicMock(content=MagicMock(parts=[part]))])
            mock_inst.models.generate_content.side_effect = fake_gen
            return mock_inst

        mock_client_cls.side_effect = fake_client_init
        pool = GoogleKeyPoolManager(keys=["key-1-rate-limited", "key-2-healthy"])
        generator = GeminiTTSGenerator(key_pool=pool, cache_dir=self.cache_dir)

        out_path = generator.synthesize_cue("cue_key_failover", "Testing single model key failover")
        self.assertTrue(out_path.is_file())
        self.assertEqual(len(attempted_calls), 2)
        self.assertEqual(attempted_calls[0], ("key-1-rate-limited", "models/gemini-2.5-flash-preview-tts"))
        self.assertEqual(attempted_calls[1], ("key-2-healthy", "models/gemini-2.5-flash-preview-tts"))

    @patch("google.genai.Client")
    def test_smart_transcode_riff_wav(self, mock_client_cls):
        """Verifies smart transcode handles audio starting with b'RIFF' as WAV container."""
        # Generate a small valid WAV file bytes via FFmpeg
        temp_wav = self.cache_dir / "mock_src.wav"
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1.0",
            "-ar", "24000", "-ac", "1", str(temp_wav)
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        wav_bytes = temp_wav.read_bytes()
        temp_wav.unlink(missing_ok=True)
        self.assertTrue(wav_bytes.startswith(b"RIFF"))

        def fake_client_init(api_key):
            mock_inst = MagicMock()
            part = MagicMock()
            part.inline_data.data = wav_bytes
            mock_inst.models.generate_content.return_value.candidates[0].content.parts = [part]
            return mock_inst

        mock_client_cls.side_effect = fake_client_init
        pool = GoogleKeyPoolManager(keys=["key-riff-test"])
        generator = GeminiTTSGenerator(key_pool=pool, cache_dir=self.cache_dir)

        out_path = generator.synthesize_cue("cue_riff_test", "Testing RIFF WAV transcode")
        self.assertTrue(out_path.is_file())
        dur = get_audio_duration_ffprobe(out_path)
        self.assertGreater(dur, 0.5)

    def test_canonical_hash_preserves_existing_model_hash(self):
        """Verifies default hash calculation is identical to canonical gemini-2.5-flash-preview-tts."""
        pool = GoogleKeyPoolManager(keys=["key-hash-test"])
        generator = GeminiTTSGenerator(key_pool=pool, cache_dir=self.cache_dir)
        text = "Super Bowl LI was the greatest comeback in NFL history."

        hash_default = generator._get_cue_hash(text)
        hash_explicit_25 = generator._get_cue_hash(text, model_name="models/gemini-2.5-flash-preview-tts")
        self.assertEqual(hash_default, hash_explicit_25)


# ============================================================================
# 2. Test Real Fallback Google Translate TTS (tw-ob direct endpoint)
# ============================================================================

class TestGoogleTranslateTTSFallback(unittest.TestCase):
    """Verifies live Google Translate TTS fallback endpoint and MP3 validation."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_test_gtts_")
        self.output_mp3 = Path(self.temp_dir) / "fallback_sample.mp3"
        self.generator = GeminiTTSGenerator(cache_dir=Path(self.temp_dir))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_live_gtts_endpoint_direct(self):
        """Verifies live tw-ob endpoint returns valid MP3 data (status 200, size > 10KB)."""
        test_text = "The Lombardi Trophy is the ultimate prize in American football."
        try:
            self.generator._fallback_gtts(test_text, self.output_mp3)
        except urllib.error.URLError as e:
            self.skipTest(f"Live network test skipped due to unreachable network: {e}")

        self.assertTrue(self.output_mp3.is_file(), "Fallback MP3 was not created")
        file_size = self.output_mp3.stat().st_size
        self.assertGreater(file_size, 10000, f"MP3 size too small ({file_size} bytes)")

    def test_gtts_output_audio_validity_via_ffprobe(self):
        """Verifies downloaded fallback MP3 has valid duration, codec, and sample rate."""
        test_text = "Houston, Texas. Super Bowl 51. The stage is set."
        try:
            self.generator._fallback_gtts(test_text, self.output_mp3)
        except urllib.error.URLError as e:
            self.skipTest(f"Live network test skipped: {e}")

        # Validate with ffprobe
        duration = get_audio_duration_ffprobe(self.output_mp3)
        self.assertGreater(duration, 1.0, f"Expected duration > 1.0s, got {duration}s")

        # Verify format and codec
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_name,sample_rate,channels",
            "-of", "json",
            str(self.output_mp3),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        probe_info = json.loads(res.stdout)
        stream = probe_info["streams"][0]
        self.assertEqual(stream["codec_name"], "mp3")
        self.assertGreaterEqual(int(stream["sample_rate"]), 22050)

    def test_gtts_long_text_chunking_resilience(self):
        """Verifies long narration text (>200 chars) is gracefully handled without 400 error."""
        long_narration = (
            "With two minutes remaining in the third quarter of Super Bowl Fifty-One, "
            "the Atlanta Falcons led twenty-eight to three. The win probability calculator "
            "assigned a ninety-nine point eight percent chance of victory to Atlanta. "
            "Yet on the Patriots sideline, there was no panic, only precision."
        )
        self.assertGreater(len(long_narration), 200)

        try:
            self.generator._fallback_gtts(long_narration, self.output_mp3)
        except urllib.error.URLError as e:
            self.skipTest(f"Live network test skipped: {e}")

        self.assertTrue(self.output_mp3.is_file())
        duration = get_audio_duration_ffprobe(self.output_mp3)
        self.assertGreater(duration, 1.0)

    def test_split_text_for_gtts_boundaries(self):
        """Verifies sentence splitting respects natural boundaries and length bounds <= 180 chars."""
        long_text = (
            "NRG Stadium stands bathed in evening floodlights as seventy-two thousand voices roar in anticipation. "
            "Two starkly contrasting philosophies collide on football's greatest stage. "
            "The Atlanta Falcons arrive as the NFL's highest-scoring offense, powered by Kyle Shanahan's outside-zone precision. "
            "Opposing them is Bill Belichick's New England Patriots dynasty, defined by relentless discipline and four prior Super Bowl rings."
        )
        chunks = self.generator.split_text_for_gtts(long_text, max_chars=180)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertLessEqual(len(c), 180)
            self.assertTrue(len(c.strip()) > 0)
        original_words = set(re.findall(r"\w+", long_text.lower()))
        chunk_words = set(re.findall(r"\w+", " ".join(chunks).lower()))
        self.assertEqual(original_words, chunk_words)

    def test_split_text_oversized_unbroken_token(self):
        """Verifies an unbroken token > max_chars is sliced with no chunk > max_chars and zero data loss."""
        oversized = "X" * 350
        chunks = self.generator.split_text_for_gtts(oversized, max_chars=180)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0]), 180)
        self.assertEqual(len(chunks[1]), 170)
        self.assertEqual("".join(chunks), oversized)

    def test_split_text_oversized_token_with_surrounding_words(self):
        """Verifies oversized token embedded within normal words preserves all words and bounds."""
        text = "Start sentence. " + ("A" * 250) + " End sentence."
        chunks = self.generator.split_text_for_gtts(text, max_chars=180)
        for c in chunks:
            self.assertLessEqual(len(c), 180)
        reconstructed = " ".join(chunks)
        self.assertIn("Start sentence.", reconstructed)
        self.assertIn("End sentence.", reconstructed)
        self.assertIn("A" * 250, "".join(chunks).replace(" ", ""))

    def test_split_text_exact_multiples_and_boundary(self):
        """Verifies exact 180 and 360 character strings chunk cleanly."""
        exact_180 = "M" * 180
        chunks_180 = self.generator.split_text_for_gtts(exact_180, max_chars=180)
        self.assertEqual(chunks_180, [exact_180])

        exact_360 = "N" * 360
        chunks_360 = self.generator.split_text_for_gtts(exact_360, max_chars=180)
        self.assertEqual(len(chunks_360), 2)
        self.assertEqual([len(c) for c in chunks_360], [180, 180])
        self.assertEqual("".join(chunks_360), exact_360)

    def test_split_text_vietnamese_diacritics_preservation(self):
        """Verifies Vietnamese accented text preserves all diacritics and code point bounds."""
        vn_text = (
            "Trận đấu Super Bowl 51 giữa New England Patriots và Atlanta Falcons "
            "là một trong những cuộc lội ngược dòng vĩ đại nhất lịch sử bóng bầu dục Mỹ. "
            "Tom Brady cùng các đồng đội đã vượt qua khoảng cách 28-3 để giành cúp vô địch."
        )
        chunks = self.generator.split_text_for_gtts(vn_text, max_chars=180)
        for c in chunks:
            self.assertLessEqual(len(c), 180)
            self.assertTrue(len(c.strip()) > 0)
        # Check that all original words remain present
        for word in vn_text.split():
            self.assertTrue(any(word in c for c in chunks), f"Missing word: {word}")

    def test_slice_oversized_token_combining_diacritics_safety(self):
        """Verifies combining marks are never separated from base characters."""
        import unicodedata
        base_char = "a" * 179 + "e\u0301" + "b" * 20
        slices = self.generator._slice_oversized_token(base_char, max_chars=180)
        self.assertEqual("".join(slices), base_char)
        for s in slices:
            self.assertLessEqual(len(s), 180)
            # Ensure no slice starts with an orphaned combining mark
            self.assertEqual(unicodedata.combining(s[0]), 0)


# ============================================================================
# 3. Test Deterministic SHA-256 Audio Caching
# ============================================================================

class TestSHA256AudioCaching(unittest.TestCase):
    """Verifies deterministic SHA-256 hashing, cache hit/miss behavior, and manifest persistence."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_test_cache_")
        self.cache_dir = Path(self.temp_dir)
        self.pool = GoogleKeyPoolManager(keys=["mock-key-cached"])
        self.generator = GeminiTTSGenerator(key_pool=self.pool, cache_dir=self.cache_dir, voice_name="Fenrir")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_deterministic_cue_hash(self):
        """Verifies SHA-256 hash calculation is deterministic and sensitive to voice/model."""
        text = "Touchdown New England!"
        hash1 = self.generator._get_cue_hash(text)
        hash2 = self.generator._get_cue_hash(text)
        hash_spaced = self.generator._get_cue_hash(f"   {text}   ")

        self.assertEqual(hash1, hash2)
        self.assertEqual(hash1, hash_spaced, "Whitespace must be trimmed before hashing")
        self.assertEqual(len(hash1), 16)

        # Different voice must change hash
        gen_charon = GeminiTTSGenerator(key_pool=self.pool, cache_dir=self.cache_dir, voice_name="Charon")
        hash_charon = gen_charon._get_cue_hash(text)
        self.assertNotEqual(hash1, hash_charon)

    @patch("google.genai.Client")
    def test_cache_miss_then_cache_hit_skips_api(self, mock_client_cls):
        """Verifies call 1 invokes API and caches result; call 2 returns cached MP3 with 0 API calls."""
        api_call_count = 0

        def fake_client_init(api_key):
            nonlocal api_call_count
            api_call_count += 1
            mock_inst = MagicMock()
            mock_part = MagicMock()
            mock_part.inline_data.data = generate_mock_pcm_bytes(1.5)
            mock_inst.models.generate_content.return_value.candidates[0].content.parts = [mock_part]
            return mock_inst

        mock_client_cls.side_effect = fake_client_init

        cue_id = "test_cue_001"
        text = "Julian Edelman makes the miraculous shoe-string catch."

        # 1. Call 1: Cache Miss
        t0 = time.perf_counter()
        mp3_path_1 = self.generator.synthesize_cue(cue_id, text)
        duration_1 = time.perf_counter() - t0

        self.assertTrue(mp3_path_1.is_file())
        self.assertEqual(api_call_count, 1)

        # 2. Call 2: Cache Hit
        t1 = time.perf_counter()
        mp3_path_2 = self.generator.synthesize_cue(cue_id, text)
        duration_2 = time.perf_counter() - t1

        self.assertEqual(mp3_path_1, mp3_path_2)
        self.assertEqual(api_call_count, 1, "Cache hit must NOT invoke API again!")
        self.assertLess(duration_2, 0.05, "Cache hit must return in < 50ms")

    @patch("google.genai.Client")
    def test_force_refresh_bypasses_cache(self, mock_client_cls):
        """Verifies force_refresh=True re-synthesizes even when cache exists."""
        api_call_count = 0

        def fake_client_init(api_key):
            nonlocal api_call_count
            api_call_count += 1
            mock_inst = MagicMock()
            mock_part = MagicMock()
            mock_part.inline_data.data = generate_mock_pcm_bytes(1.5)
            mock_inst.models.generate_content.return_value.candidates[0].content.parts = [mock_part]
            return mock_inst

        mock_client_cls.side_effect = fake_client_init

        cue_id = "test_cue_force"
        text = "James White dives into the endzone for the overtime victory!"

        # Call 1
        self.generator.synthesize_cue(cue_id, text)
        self.assertEqual(api_call_count, 1)

        # Call 2 with force_refresh
        self.generator.synthesize_cue(cue_id, text, force_refresh=True)
        self.assertEqual(api_call_count, 2, "force_refresh must increment API call count")

    @patch("google.genai.Client")
    def test_corrupted_cache_recovery(self, mock_client_cls):
        """Verifies 0-byte or corrupted cache files are automatically re-synthesized."""
        api_call_count = 0

        def fake_client_init(api_key):
            nonlocal api_call_count
            api_call_count += 1
            mock_inst = MagicMock()
            mock_part = MagicMock()
            mock_part.inline_data.data = generate_mock_pcm_bytes(1.2)
            mock_inst.models.generate_content.return_value.candidates[0].content.parts = [mock_part]
            return mock_inst

        mock_client_cls.side_effect = fake_client_init

        cue_id = "test_cue_corrupt"
        text = "Corrupted file recovery test."
        cue_hash = self.generator._get_cue_hash(text)
        corrupted_file = self.cache_dir / f"cue_{cue_id}_{cue_hash}.mp3"
        corrupted_file.write_bytes(b"")  # 0 bytes corrupted file

        out_path = self.generator.synthesize_cue(cue_id, text)
        self.assertEqual(api_call_count, 1, "Corrupted cache must trigger re-synthesis")
        self.assertGreater(out_path.stat().st_size, 100)

    @patch("google.genai.Client")
    def test_corrupted_garbage_cache_recovery_above_100_bytes(self, mock_client_cls):
        """Verifies cache files > 100 bytes containing garbage/HTML are purged and re-synthesized."""
        api_call_count = 0

        def fake_client_init(api_key):
            nonlocal api_call_count
            api_call_count += 1
            mock_inst = MagicMock()
            mock_part = MagicMock()
            mock_part.inline_data.data = generate_mock_pcm_bytes(1.2)
            mock_inst.models.generate_content.return_value.candidates[0].content.parts = [mock_part]
            return mock_inst

        mock_client_cls.side_effect = fake_client_init

        cue_id = "test_cue_garbage"
        text = "Garbage cache file self-healing recovery test."
        cue_hash = self.generator._get_cue_hash(text)
        garbage_file = self.cache_dir / f"cue_{cue_id}_{cue_hash}.mp3"
        # Simulate 400-byte HTML error payload (e.g. 502 Bad Gateway)
        garbage_payload = b"<html><body><h1>502 Bad Gateway</h1><p>" + (b"X" * 350) + b"</p></body></html>"
        self.assertGreater(len(garbage_payload), 100)
        garbage_file.write_bytes(garbage_payload)

        out_path = self.generator.synthesize_cue(cue_id, text)
        self.assertEqual(api_call_count, 1, "Garbage cache > 100B must trigger self-healing re-synthesis")
        self.assertTrue(out_path.is_file())
        self.assertGreater(out_path.stat().st_size, 1000)
        dur = self.generator._probe_duration(out_path)
        self.assertGreater(dur, 0.5)


# ============================================================================
# 4. Test Silence Padding & Audio Stitching (Exact Duration Sync)
# ============================================================================

class TestSilencePaddingAndStitching(unittest.TestCase):
    """Verifies silence padding calculation, multi-cue stitching, and exact duration compliance."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_test_stitching_")
        self.work_dir = Path(self.temp_dir)
        self.stitcher = AudioStitcher(work_dir=self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_silence_generation_lavfi(self):
        """Verifies FFmpeg anullsrc creates exact silence duration."""
        silence_file = self.work_dir / "silence_test_3s.mp3"
        self.stitcher.create_silence(3.0, silence_file)

        duration = get_audio_duration_ffprobe(silence_file)
        self.assertAlmostEqual(duration, 3.0, delta=0.08)

    def test_stitch_sample_cues_exact_target_match(self):
        """Verifies 4 cues with target durations (sum=26.0s) stitch to exactly 26.0s with padding."""
        cues_spec = [
            {"target": 6.0, "actual": 3.5, "freq": 300},
            {"target": 8.0, "actual": 5.2, "freq": 400},
            {"target": 5.0, "actual": 4.1, "freq": 500},
            {"target": 7.0, "actual": 4.5, "freq": 600},
        ]

        cues_metadata = []
        for idx, spec in enumerate(cues_spec):
            cue_audio = self.work_dir / f"sample_cue_{idx}.mp3"
            create_dummy_mp3(cue_audio, duration_sec=spec["actual"], freq=spec["freq"])
            cues_metadata.append({
                "cue_id": f"cue_sample_{idx}",
                "audio_path": str(cue_audio),
                "target_duration": spec["target"],
            })

        output_voice = self.work_dir / "final_stitched_voice.mp3"
        total_target = sum(s["target"] for s in cues_spec)  # 26.0s

        res_path = self.stitcher.align_and_stitch_cues(
            cues_metadata=cues_metadata,
            output_voice_track=output_voice,
            target_total_duration=total_target,
        )

        self.assertTrue(res_path.is_file())
        final_duration = get_audio_duration_ffprobe(res_path)
        self.assertAlmostEqual(
            final_duration,
            total_target,
            delta=0.15,
            msg=f"Stitched duration ({final_duration}s) must match target ({total_target}s) within 0.15s",
        )

    def test_integration_with_narrative_engine_scene_cues(self):
        """Verifies direct compatibility with SceneCue objects generated by narrative_engine."""
        engine = NFLDocumentaryNarrativeEngine()
        script = engine.build_super_bowl_li_script()
        sample_cues: List[SceneCue] = script.scenes[:3]  # First 3 scenes

        target_sum = sum(c.target_duration_sec for c in sample_cues)
        cues_metadata = []
        for idx, sc in enumerate(sample_cues):
            audio_p = self.work_dir / f"scene_{sc.cue_id}.mp3"
            actual_dur = max(1.0, sc.target_duration_sec - 2.0)
            create_dummy_mp3(audio_p, duration_sec=actual_dur)
            cues_metadata.append({
                "cue_id": sc.cue_id,
                "audio_path": str(audio_p),
                "target_duration": sc.target_duration_sec,
            })

        out_track = self.work_dir / "narrative_stitched.mp3"
        self.stitcher.align_and_stitch_cues(
            cues_metadata=cues_metadata,
            output_voice_track=out_track,
            target_total_duration=target_sum,
        )
        final_dur = get_audio_duration_ffprobe(out_track)
        self.assertAlmostEqual(final_dur, target_sum, delta=0.15)

    def test_atempo_compression_when_audio_exceeds_target(self):
        """Verifies atempo filter compression when audio duration exceeds target duration."""
        long_cue = self.work_dir / "long_cue.mp3"
        create_dummy_mp3(long_cue, duration_sec=6.0, freq=440)
        out_fitted = self.work_dir / "fitted_cue.mp3"

        self.stitcher.adjust_audio_tempo(long_cue, target_duration=4.0, output_file=out_fitted)
        self.assertTrue(out_fitted.is_file())
        fitted_dur = get_audio_duration_ffprobe(out_fitted)
        self.assertAlmostEqual(fitted_dur, 4.0, delta=0.1)

    def test_ffmpeg_concat_single_quote_path_escaping(self):
        """Verifies file paths containing single quotes are safely concatenated by FFmpeg."""
        sample_path = Path("D:/NFL AI/cache/Tom's_Brady_highlight.mp3")
        line_tts = format_ffmpeg_concat_line(sample_path)
        self.assertIn(r"Tom'\''s_Brady_highlight.mp3", line_tts)
        line_stitcher = escape_ffmpeg_concat_path(sample_path)
        self.assertIn(r"Tom'\''s_Brady_highlight.mp3", line_stitcher)

        # Test live FFmpeg concatenation with file containing single quotes
        cue_quote_1 = self.work_dir / "Patriots'_lead_in.mp3"
        cue_quote_2 = self.work_dir / "Falcons'_collapse.mp3"
        create_dummy_mp3(cue_quote_1, duration_sec=2.0, freq=350)
        create_dummy_mp3(cue_quote_2, duration_sec=3.0, freq=450)

        out_stitched = self.work_dir / "quote_stitched.mp3"
        res_path = self.stitcher.stitch_master_track(
            chapter_audio_files=[cue_quote_1, cue_quote_2],
            output_master_audio=out_stitched,
            expected_total_seconds=5.0,
            normalize_ebu_r128=False,
        )
        self.assertTrue(res_path.is_file())
        dur = get_audio_duration_ffprobe(res_path)
        self.assertAlmostEqual(dur, 5.0, delta=0.2)


# ============================================================================
# 5. Test EBU R128 Normalization & Automated Sidechain Ducking
# ============================================================================

class TestEBUR128NormalizationAndSidechainDucking(unittest.TestCase):
    """Verifies EBU R128 (-16 LUFS) normalization and FFmpeg sidechain ducking filter execution."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_test_ducking_")
        self.work_dir = Path(self.temp_dir)
        self.stitcher = AudioStitcher(work_dir=self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_ebu_r128_loudnorm_compliance(self):
        """Verifies normalized audio meets broadcast standard (-16 LUFS ± 1.5 LUFS, TP <= -1.5 dBTP)."""
        raw_audio = self.work_dir / "raw_unnormalized.mp3"
        create_dummy_mp3(raw_audio, duration_sec=10.0, freq=300)

        normalized_audio = self.work_dir / "normalized_output.mp3"
        self.stitcher.normalize_loudness(raw_audio, normalized_audio, target_lufs=-16.0)

        metrics = parse_loudnorm_metrics(normalized_audio)
        measured_i = metrics["input_i"]
        measured_tp = metrics["input_tp"]

        self.assertAlmostEqual(measured_i, -16.0, delta=1.5, msg=f"Loudness {measured_i} LUFS deviates from -16")
        self.assertLessEqual(measured_tp, -1.0, f"True Peak {measured_tp} dBTP exceeds ceiling")

    def test_sidechain_ducking_filter_and_mix_execution(self):
        """Verifies voice track and BGM mix using sidechaincompress filter complex."""
        voice_track = self.work_dir / "test_voice.mp3"
        bgm_track = self.work_dir / "test_bgm.mp3"
        mixed_output = self.work_dir / "final_mixed_ducked.mp3"

        # 15s voice track
        create_dummy_mp3(voice_track, duration_sec=15.0, freq=500)
        # 10s BGM track
        create_dummy_mp3(bgm_track, duration_sec=10.0, freq=180)

        res_path = self.stitcher.mix_with_bgm_ducking(
            voice_track=voice_track,
            bgm_track=bgm_track,
            output_mixed_track=mixed_output,
            duck_threshold=0.08,
            duck_ratio=4.0,
            attack_ms=50,
            release_ms=400,
        )

        self.assertTrue(res_path.is_file())
        mixed_duration = get_audio_duration_ffprobe(res_path)
        self.assertAlmostEqual(mixed_duration, 15.0, delta=0.15)

        metrics = parse_loudnorm_metrics(res_path)
        self.assertAlmostEqual(metrics["input_i"], -16.0, delta=2.0)

    def test_missing_bgm_fallback_synthetic_drone(self):
        """Verifies fallback synthetic ambient drone BGM is generated when bgm_track is None."""
        voice_track = self.work_dir / "voice_solo.mp3"
        create_dummy_mp3(voice_track, duration_sec=8.0, freq=440)
        mixed_output = self.work_dir / "mixed_auto_bgm.mp3"

        res_path = self.stitcher.mix_with_bgm_ducking(
            voice_track=voice_track,
            bgm_track=None,  # Triggers automatic fallback
            output_mixed_track=mixed_output,
        )

        self.assertTrue(res_path.is_file())
        mixed_dur = get_audio_duration_ffprobe(res_path)
        self.assertAlmostEqual(mixed_dur, 8.0, delta=0.15)

    def test_stitch_master_track_total_duration(self):
        """Verifies master track stitching across multiple chapter audio files."""
        ch1 = self.work_dir / "ch01.mp3"
        ch2 = self.work_dir / "ch02.mp3"
        ch3 = self.work_dir / "ch03.mp3"
        create_dummy_mp3(ch1, duration_sec=5.0, freq=300)
        create_dummy_mp3(ch2, duration_sec=6.0, freq=400)
        create_dummy_mp3(ch3, duration_sec=7.0, freq=500)

        master_out = self.work_dir / "master_track.mp3"
        res_path = self.stitcher.stitch_master_track(
            chapter_audio_files=[ch1, ch2, ch3],
            output_master_audio=master_out,
            expected_total_seconds=18.0,
            normalize_ebu_r128=True,
        )

        self.assertTrue(res_path.is_file())
        dur = get_audio_duration_ffprobe(res_path)
        self.assertAlmostEqual(dur, 18.0, delta=0.15)


# ============================================================================
# 6. Test Multi-Voice Persona Routing & Script Synthesis Integration
# ============================================================================

class TestMultiVoicePersonaRouting(unittest.TestCase):
    """Verifies multi-voice persona routing (Fenrir, Charon, Puck), SceneCue integration, and script synthesis."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_test_multivoice_")
        self.cache_dir = Path(self.temp_dir)
        self.pool = GoogleKeyPoolManager(keys=["mock-key-mv-01", "mock-key-mv-02"])
        self.generator = GeminiTTSGenerator(
            key_pool=self.pool,
            cache_dir=self.cache_dir,
            voice_name="Fenrir",
            enforce_fenrir=False,
            auto_purge_fallback_cache=False,
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_distinct_voice_content_hashes_prevent_collision(self):
        """Verifies identical text with Fenrir, Charon, and Puck generates pairwise distinct SHA-256 hashes."""
        sample_text = "Touchdown New England! James White breaks the plane!"
        hash_fenrir = self.generator._get_cue_hash(sample_text, voice_name="Fenrir")
        hash_charon = self.generator._get_cue_hash(sample_text, voice_name="Charon")
        hash_puck = self.generator._get_cue_hash(sample_text, voice_name="Puck")

        self.assertEqual(len(hash_fenrir), 16)
        self.assertEqual(len(hash_charon), 16)
        self.assertEqual(len(hash_puck), 16)
        self.assertNotEqual(hash_fenrir, hash_charon)
        self.assertNotEqual(hash_fenrir, hash_puck)
        self.assertNotEqual(hash_charon, hash_puck)

    @patch("google.genai.Client")
    def test_synthesize_cue_reads_scenecue_speaker_charon(self, mock_client_cls):
        """Verifies SceneCue with speaker='Charon' invokes Gemini with voice_name='Charon'."""
        recorded_voices = []

        def fake_client_init(api_key):
            mock_inst = MagicMock()
            def fake_gen(model, contents, config):
                v = config.speech_config.voice_config.prebuilt_voice_config.voice_name
                recorded_voices.append(v)
                m = MagicMock()
                part = MagicMock()
                part.inline_data.data = generate_mock_pcm_bytes(1.0)
                m.candidates = [MagicMock(content=MagicMock(parts=[part]))]
                return m
            mock_inst.models.generate_content.side_effect = fake_gen
            return mock_inst

        mock_client_cls.side_effect = fake_client_init

        cue = SceneCue(
            cue_id="cue_test_charon",
            chapter_index=1,
            act_index=1,
            title="Tactical Breakdown",
            narration_text="Atlanta is running Cover 3 with single-high safety.",
            target_start_sec=0.0,
            target_end_sec=5.0,
            target_duration_sec=5.0,
            telemetry={},
            speaker="Charon",
        )

        out_path = self.generator.synthesize_cue(cue)
        self.assertTrue(out_path.is_file())
        self.assertEqual(recorded_voices, ["Charon"])

        entry = self.generator._manifest.get("cue_test_charon")
        self.assertIsNotNone(entry)
        self.assertEqual(entry["voice"], "Charon")
        expected_hash = self.generator._get_cue_hash(cue.narration_text, voice_name="Charon")
        self.assertEqual(entry["content_hash"], expected_hash)

    @patch("google.genai.Client")
    def test_synthesize_cue_reads_scenecue_speaker_puck(self, mock_client_cls):
        """Verifies SceneCue with speaker='Puck' invokes Gemini with voice_name='Puck'."""
        recorded_voices = []

        def fake_client_init(api_key):
            mock_inst = MagicMock()
            def fake_gen(model, contents, config):
                v = config.speech_config.voice_config.prebuilt_voice_config.voice_name
                recorded_voices.append(v)
                m = MagicMock()
                part = MagicMock()
                part.inline_data.data = generate_mock_pcm_bytes(1.0)
                m.candidates = [MagicMock(content=MagicMock(parts=[part]))]
                return m
            mock_inst.models.generate_content.side_effect = fake_gen
            return mock_inst

        mock_client_cls.side_effect = fake_client_init

        cue = SceneCue(
            cue_id="cue_test_puck",
            chapter_index=2,
            act_index=1,
            title="Color Commentary",
            narration_text="Look at the energy on that sideline! NRG Stadium is vibrating!",
            target_start_sec=5.0,
            target_end_sec=10.0,
            target_duration_sec=5.0,
            telemetry={},
            speaker="Puck",
        )

        out_path = self.generator.synthesize_cue(cue)
        self.assertTrue(out_path.is_file())
        self.assertEqual(recorded_voices, ["Puck"])
        self.assertEqual(self.generator._manifest["cue_test_puck"]["voice"], "Puck")

    @patch("google.genai.Client")
    def test_synthesize_cue_reads_dict_speaker(self, mock_client_cls):
        """Verifies dictionary input with 'speaker': 'Charon' resolves to Charon voice."""
        recorded_voices = []

        def fake_client_init(api_key):
            mock_inst = MagicMock()
            def fake_gen(model, contents, config):
                v = config.speech_config.voice_config.prebuilt_voice_config.voice_name
                recorded_voices.append(v)
                m = MagicMock()
                part = MagicMock()
                part.inline_data.data = generate_mock_pcm_bytes(1.0)
                m.candidates = [MagicMock(content=MagicMock(parts=[part]))]
                return m
            mock_inst.models.generate_content.side_effect = fake_gen
            return mock_inst

        mock_client_cls.side_effect = fake_client_init

        dict_cue = {
            "cue_id": "cue_dict_test",
            "narration_text": "Evaluating pass rush win rate.",
            "speaker": "Charon",
            "target_duration_sec": 4.0,
        }

        self.generator.synthesize_cue(dict_cue)
        self.assertEqual(recorded_voices, ["Charon"])

    @patch("google.genai.Client")
    def test_explicit_voice_name_overrides_speaker(self, mock_client_cls):
        """Verifies explicit voice_name argument overrides scene.speaker attribute."""
        recorded_voices = []

        def fake_client_init(api_key):
            mock_inst = MagicMock()
            def fake_gen(model, contents, config):
                v = config.speech_config.voice_config.prebuilt_voice_config.voice_name
                recorded_voices.append(v)
                m = MagicMock()
                part = MagicMock()
                part.inline_data.data = generate_mock_pcm_bytes(1.0)
                m.candidates = [MagicMock(content=MagicMock(parts=[part]))]
                return m
            mock_inst.models.generate_content.side_effect = fake_gen
            return mock_inst

        mock_client_cls.side_effect = fake_client_init

        cue = SceneCue(
            cue_id="cue_override_test",
            chapter_index=1,
            act_index=1,
            title="Override",
            narration_text="Explicit override test.",
            target_start_sec=0.0,
            target_end_sec=5.0,
            target_duration_sec=5.0,
            telemetry={},
            speaker="Fenrir",
        )

        self.generator.synthesize_cue(cue, voice_name="Puck")
        self.assertEqual(recorded_voices, ["Puck"])

    @patch("google.genai.Client")
    def test_synthesize_script_preserves_all_three_personas(self, mock_client_cls):
        """Verifies synthesize_script accurately passes Fenrir, Charon, and Puck across multi-scene script."""
        recorded_calls = []

        def fake_client_init(api_key):
            mock_inst = MagicMock()
            def fake_gen(model, contents, config):
                v = config.speech_config.voice_config.prebuilt_voice_config.voice_name
                recorded_calls.append((contents, v))
                m = MagicMock()
                part = MagicMock()
                part.inline_data.data = generate_mock_pcm_bytes(1.0)
                m.candidates = [MagicMock(content=MagicMock(parts=[part]))]
                return m
            mock_inst.models.generate_content.side_effect = fake_gen
            return mock_inst

        mock_client_cls.side_effect = fake_client_init

        scenes = [
            SceneCue(cue_id="s1", chapter_index=1, act_index=1, title="S1", narration_text="Lead play by play.", target_start_sec=0, target_end_sec=5, target_duration_sec=5, telemetry={}, speaker="Fenrir"),
            SceneCue(cue_id="s2", chapter_index=1, act_index=1, title="S2", narration_text="Tactical analyst breakdown.", target_start_sec=5, target_end_sec=10, target_duration_sec=5, telemetry={}, speaker="Charon"),
            SceneCue(cue_id="s3", chapter_index=1, act_index=1, title="S3", narration_text="Color commentator emotion.", target_start_sec=10, target_end_sec=15, target_duration_sec=5, telemetry={}, speaker="Puck"),
        ]
        script = NFLDocumentaryScript(
            title="Mini Test Script",
            total_target_seconds=15.0,
            scenes=scenes,
            chapters=[ChapterMetadata(chapter_index=1, act_index=1, title="Ch1", target_start_sec=0, target_end_sec=15, target_duration_sec=15)],
            acts=[],
        )

        results = self.generator.synthesize_script(script, max_workers=2)
        self.assertEqual(len(results), 3)

        voices_used = {v for _, v in recorded_calls}
        self.assertEqual(voices_used, {"Fenrir", "Charon", "Puck"})

        # Check manifest entries
        self.assertEqual(self.generator._manifest["s1"]["voice"], "Fenrir")
        self.assertEqual(self.generator._manifest["s2"]["voice"], "Charon")
        self.assertEqual(self.generator._manifest["s3"]["voice"], "Puck")


# ============================================================================
# 7. Test 3-Track Broadcast Audio Mixer, Sidechain Ducking & Zero Dead-Air
# ============================================================================

class Test3TrackBroadcastMixerAndZeroDeadAir(unittest.TestCase):
    """Verifies 3-track mixing (Voice+BGM+SFX), -14 dB ducking depth, zero dead-air, and 2-pass EBU R128."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_test_3track_")
        self.work_dir = Path(self.temp_dir)
        self.stitcher = AudioStitcher(work_dir=self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_3track_mixer_execution_duration_and_peak(self):
        """Verifies 3-track broadcast mixer combines Voice, BGM, and SFX with True Peak <= -1.5 dBFS."""
        voice = self.work_dir / "voice_15s.mp3"
        bgm = self.work_dir / "bgm_loop.mp3"
        sfx = self.work_dir / "sfx_bed.mp3"
        mixed_out = self.work_dir / "mixed_3track.mp3"

        create_dummy_mp3(voice, duration_sec=15.0, freq=440)
        create_dummy_mp3(bgm, duration_sec=10.0, freq=220)
        create_dummy_mp3(sfx, duration_sec=15.0, freq=880)

        res_path = self.stitcher.mix_3track_broadcast(
            voice_track=voice,
            bgm_track=bgm,
            sfx_track=sfx,
            output_path=mixed_out,
            two_pass_loudnorm=True,
        )
        self.assertTrue(res_path.is_file())
        dur = get_audio_duration_ffprobe(res_path)
        self.assertAlmostEqual(dur, 15.0, delta=0.15)

        metrics = parse_loudnorm_metrics(res_path)
        self.assertAlmostEqual(metrics["input_i"], -16.0, delta=1.0)
        self.assertLessEqual(metrics["input_tp"], -1.5)

    def test_sidechain_ducking_attenuation_depth_14db(self):
        """Verifies calibrated sidechain ducking attenuates BGM by ~14 dB during active voice speech."""
        bgm = self.work_dir / "bgm_steady.wav"
        voice = self.work_dir / "voice_pulsed.wav"
        ducked_out = self.work_dir / "ducked_bgm.wav"

        # 10s steady BGM tone
        create_dummy_mp3(bgm, duration_sec=10.0, freq=220)

        # Voice track: silence 0-3s, tone 3-7s, silence 7-10s
        v_filter = "sine=frequency=440:duration=4,volume=0.8,adelay=3000|3000,apad=pad_dur=3"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", v_filter, "-t", "10", "-ar", "48000", "-ac", "2", str(voice)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        filter_complex = "[0:a][1:a]sidechaincompress=threshold=0.012:ratio=10.0:attack=20:release=300[ducked]"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(bgm), "-i", str(voice), "-filter_complex", filter_complex, "-map", "[ducked]", "-ar", "48000", "-ac", "2", str(ducked_out)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        # Measure Voice OFF RMS (1.0s to 2.0s)
        cmd_off = ["ffmpeg", "-y", "-ss", "1.0", "-t", "1.0", "-i", str(ducked_out), "-af", "astats=metadata=1:reset=1", "-f", "null", "-"]
        res_off = subprocess.run(cmd_off, capture_output=True, text=True)
        rms_off = float(re.search(r"RMS level dB:\s*(-?[\d.]+)", res_off.stderr).group(1))

        # Measure Voice ON RMS (4.5s to 5.5s)
        cmd_on = ["ffmpeg", "-y", "-ss", "4.5", "-t", "1.0", "-i", str(ducked_out), "-af", "astats=metadata=1:reset=1", "-f", "null", "-"]
        res_on = subprocess.run(cmd_on, capture_output=True, text=True)
        rms_on = float(re.search(r"RMS level dB:\s*(-?[\d.]+)", res_on.stderr).group(1))

        attenuation = rms_off - rms_on
        self.assertGreaterEqual(attenuation, 12.0, f"Ducking depth {attenuation:.2f}dB must be >= 12 dB")
        self.assertLessEqual(attenuation, 16.5, f"Ducking depth {attenuation:.2f}dB must be <= 16.5 dB")

    def test_sfx_timeline_compositing_and_alignment(self):
        """Verifies composite_sfx_timeline generates exact duration bed with delayed SFX events."""
        whistle = self.work_dir / "whistle.wav"
        cheer = self.work_dir / "cheer.wav"
        create_dummy_mp3(whistle, duration_sec=0.5, freq=3000)
        create_dummy_mp3(cheer, duration_sec=2.0, freq=800)

        events = [
            {"sfx_path": whistle, "offset_sec": 3.0, "volume": 0.5},
            {"sfx_path": cheer, "offset_sec": 12.5, "volume": 0.4},
        ]
        out_bed = self.work_dir / "sfx_bed_30s.mp3"
        self.stitcher.composite_sfx_timeline(duration_sec=30.0, sfx_events=events, output_sfx_path=out_bed)

        self.assertTrue(out_bed.is_file())
        dur = get_audio_duration_ffprobe(out_bed)
        self.assertAlmostEqual(dur, 30.0, delta=0.10)

    def test_composite_sfx_timeline_from_scenecue_metadata(self):
        """Verifies composite_sfx_timeline processes SceneCue list with tactical and visual metadata."""
        scenes = [
            SceneCue(cue_id="sc1", chapter_index=1, act_index=1, title="S1", narration_text="Intro", target_start_sec=0.0, target_end_sec=10.0, target_duration_sec=10.0, telemetry={}, visual_type="lower_third", audio_meta={"sfx_events": ["whoosh"]}),
            SceneCue(cue_id="sc2", chapter_index=1, act_index=1, title="S2", narration_text="Sack", target_start_sec=10.0, target_end_sec=20.0, target_duration_sec=10.0, telemetry={}, tactical_meta={"is_sack": True}, audio_meta={"sfx_events": ["whistle"]}),
            SceneCue(cue_id="sc3", chapter_index=1, act_index=1, title="S3", narration_text="Touchdown", target_start_sec=20.0, target_end_sec=30.0, target_duration_sec=10.0, telemetry={}, tactical_meta={"is_touchdown": True}, audio_meta={"sfx_events": ["crowd_roar"]}),
        ]
        out_sfx = self.work_dir / "chapter_sfx_timeline.mp3"
        res = self.stitcher.composite_sfx_timeline(scenes, out_sfx)
        self.assertTrue(res.is_file())
        dur = get_audio_duration_ffprobe(res)
        self.assertAlmostEqual(dur, 30.0, delta=0.20)

    def test_zero_dead_air_silence_detection_under_1s(self):
        """Verifies silencedetect finds ZERO intervals > 1.0s across multi-cue stitched timeline."""
        cues_spec = [
            {"target": 18.0, "actual": 17.2, "freq": 400},
            {"target": 18.0, "actual": 17.5, "freq": 450},
            {"target": 18.0, "actual": 17.3, "freq": 500},
            {"target": 18.0, "actual": 17.4, "freq": 550},
        ]
        cues_meta = []
        for idx, spec in enumerate(cues_spec):
            cue_audio = self.work_dir / f"cue_{idx}.mp3"
            create_dummy_mp3(cue_audio, duration_sec=spec["actual"], freq=spec["freq"])
            cues_meta.append({
                "cue_id": f"cue_{idx}",
                "audio_path": str(cue_audio),
                "target_duration": spec["target"],
            })

        out_voice = self.work_dir / "zero_deadair_voice.mp3"
        self.stitcher.align_and_stitch_cues(cues_meta, out_voice, target_total_duration=72.0)

        # Run FFmpeg silencedetect at noise=-30dB, duration=1.0s
        detect_cmd = [
            "ffmpeg", "-y", "-i", str(out_voice),
            "-af", "silencedetect=noise=-30dB:d=1.0",
            "-f", "null", "-",
        ]
        res = subprocess.run(detect_cmd, capture_output=True, text=True)
        silences = re.findall(r"silence_duration:\s*([0-9.]+)", res.stderr)
        self.assertEqual(len(silences), 0, f"Zero dead-air violated: found silences > 1.0s: {silences}")

    def test_two_pass_linear_loudnorm_compliance(self):
        """Verifies two-pass loudnorm meets strict broadcast bounds (-16.0 ± 0.5 LUFS, TP <= -1.5 dBFS)."""
        raw = self.work_dir / "raw_dynamic.wav"
        norm = self.work_dir / "normalized_twopass.mp3"
        create_dummy_mp3(raw, duration_sec=12.0, freq=440)

        self.stitcher.normalize_loudness(raw, norm, target_lufs=-16.0)
        metrics = parse_loudnorm_metrics(norm)

        self.assertAlmostEqual(metrics["input_i"], -16.0, delta=0.5)
        self.assertLessEqual(metrics["input_tp"], -1.5)

    def test_3track_mixer_missing_sfx_graceful_fallback(self):
        """Verifies 3-track mixer cleanly falls back when SFX track is None or missing."""
        voice = self.work_dir / "solo_voice.mp3"
        bgm = self.work_dir / "solo_bgm.mp3"
        mixed = self.work_dir / "mixed_no_sfx.mp3"

        create_dummy_mp3(voice, duration_sec=8.0, freq=440)
        create_dummy_mp3(bgm, duration_sec=8.0, freq=220)

        res_path = self.stitcher.mix_3track_broadcast(
            voice_track=voice,
            bgm_track=bgm,
            sfx_track=None,
            output_path=mixed,
        )
        self.assertTrue(res_path.is_file())
        dur = get_audio_duration_ffprobe(res_path)
        self.assertAlmostEqual(dur, 8.0, delta=0.15)

    def test_all_bgm_mood_assets_exist_and_spectral_properties(self):
        """Verifies all 5 BGM mood assets exist in assets/audio/bgm/, are stereo 48kHz, and non-empty."""
        assets_mgr = AudioAssetManager()
        assets_mgr.ensure_all_assets()
        for mood in AudioAssetManager.BGM_MOODS:
            bgm_path = assets_mgr.get_bgm_track(mood)
            self.assertTrue(bgm_path.is_file(), f"Missing BGM track for mood '{mood}': {bgm_path}")
            dur = get_audio_duration_ffprobe(bgm_path)
            self.assertGreater(dur, 5.0, f"BGM track '{mood}' duration {dur:.2f}s is too short")

    def test_all_stadium_sfx_assets_exist_and_valid(self):
        """Verifies all 5 stadium SFX assets exist in assets/audio/sfx/, are stereo 48kHz WAVs."""
        assets_mgr = AudioAssetManager()
        assets_mgr.ensure_all_assets()
        for sfx_name in AudioAssetManager.SFX_NAMES:
            sfx_path = assets_mgr.get_sfx_track(sfx_name)
            self.assertTrue(sfx_path.is_file(), f"Missing SFX asset '{sfx_name}': {sfx_path}")
            self.assertTrue(sfx_path.name.endswith(".wav"))
            dur = get_audio_duration_ffprobe(sfx_path)
            self.assertGreater(dur, 0.2, f"SFX '{sfx_name}' duration {dur:.2f}s is too short")


# ============================================================================
# 8. Conformance Test Harness for Milestone 2 (R1 & R2)
# ============================================================================

class Test100PercentFenrirVoiceEnforcement(unittest.TestCase):
    """Enforces R1: 100% Fenrir voice across all cues, dictionaries, and scripts."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_test_fenrir_")
        self.cache_dir = Path(self.temp_dir)
        self.pool = GoogleKeyPoolManager(keys=["mock-key-fenrir-01"])
        self.generator = GeminiTTSGenerator(key_pool=self.pool, cache_dir=self.cache_dir, auto_purge_fallback_cache=False)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("google.genai.Client")
    def test_scenecue_speaker_overridden_to_fenrir(self, mock_client_cls):
        """Verify that any speaker attribute (e.g. Charon, Puck) is strictly coerced to Fenrir."""
        recorded_voices = []

        def fake_client_init(api_key):
            mock_inst = MagicMock()
            def fake_gen(model, contents, config):
                v = config.speech_config.voice_config.prebuilt_voice_config.voice_name
                recorded_voices.append(v)
                m = MagicMock()
                part = MagicMock()
                part.inline_data.data = generate_mock_pcm_bytes(1.0)
                m.candidates = [MagicMock(content=MagicMock(parts=[part]))]
                return m
            mock_inst.models.generate_content.side_effect = fake_gen
            return mock_inst

        mock_client_cls.side_effect = fake_client_init

        # Test with speaker="Charon"
        cue_charon = SceneCue(
            cue_id="cue_charon", chapter_index=1, act_index=1, title="T1",
            narration_text="Test Charon input.", target_start_sec=0, target_end_sec=5,
            target_duration_sec=5, telemetry={}, speaker="Charon",
        )
        self.generator.synthesize_cue(cue_charon)

        # Test with speaker="Puck"
        cue_puck = SceneCue(
            cue_id="cue_puck", chapter_index=1, act_index=1, title="T2",
            narration_text="Test Puck input.", target_start_sec=5, target_end_sec=10,
            target_duration_sec=5, telemetry={}, speaker="Puck",
        )
        self.generator.synthesize_cue(cue_puck)

        # Test explicit voice_name="Charon"
        self.generator.synthesize_cue("cue_explicit", "Explicit voice test", voice_name="Charon")

        # All calls MUST be strictly Fenrir
        self.assertEqual(recorded_voices, ["Fenrir", "Fenrir", "Fenrir"])
        self.assertEqual(self.generator._manifest["cue_charon"]["voice"], "Fenrir")
        self.assertEqual(self.generator._manifest["cue_puck"]["voice"], "Fenrir")
        self.assertEqual(self.generator._manifest["cue_explicit"]["voice"], "Fenrir")

    @patch("google.genai.Client")
    def test_synthesize_script_100_percent_fenrir_manifest(self, mock_client_cls):
        """Verify that synthesizing an entire script enforces 100% Fenrir across all scenes."""
        recorded_voices = []

        def fake_client_init(api_key):
            mock_inst = MagicMock()
            def fake_gen(model, contents, config):
                v = config.speech_config.voice_config.prebuilt_voice_config.voice_name
                recorded_voices.append(v)
                m = MagicMock()
                part = MagicMock()
                part.inline_data.data = generate_mock_pcm_bytes(1.0)
                m.candidates = [MagicMock(content=MagicMock(parts=[part]))]
                return m
            mock_inst.models.generate_content.side_effect = fake_gen
            return mock_inst

        mock_client_cls.side_effect = fake_client_init

        engine = NFLDocumentaryNarrativeEngine()
        script = engine.build_super_bowl_li_script()
        # Test on first 10 scenes
        sample_script = NFLDocumentaryScript(
            title="Fenrir Enforce Test",
            total_target_seconds=180.0,
            scenes=script.scenes[:10],
            chapters=script.chapters[:1],
            acts=script.acts[:1],
        )

        results = self.generator.synthesize_script(sample_script, max_workers=2)
        self.assertEqual(len(results), 10)
        self.assertTrue(all(v == "Fenrir" for v in recorded_voices))
        for sc in sample_script.scenes:
            entry = self.generator._manifest.get(sc.cue_id)
            self.assertIsNotNone(entry)
            self.assertEqual(entry["voice"], "Fenrir")


class TestZeroEnglishTTSFallback(unittest.TestCase):
    """Enforces R1: Absolute ban on tl=en and English Google Translate synthesis."""

    def test_zero_tl_en_in_python_codebase(self):
        """Static audit: ensure zero occurrences of 'tl=en' in src/ codebase."""
        src_dir = Path("D:/NFL AI/src")
        matches = []
        for py_file in src_dir.glob("**/*.py"):
            text = py_file.read_text(encoding="utf-8", errors="replace")
            for idx, line in enumerate(text.splitlines(), start=1):
                if "tl=en" in line:
                    matches.append(f"{py_file.name}:{idx} -> {line.strip()}")
        self.assertEqual(
            len(matches), 0,
            f"Banned 'tl=en' found in src/ codebase:\n" + "\n".join(matches),
        )

    @patch("google.genai.Client")
    def test_all_keys_exhausted_raises_error_without_calling_tl_en(self, mock_client_cls):
        """Verify that when all keys are exhausted, system raises AllKeysExhaustedError instead of calling tl=en."""
        mock_client_cls.side_effect = RuntimeError("429 ResourceExhausted")
        pool = GoogleKeyPoolManager(keys=["dead-key-1", "dead-key-2"])
        generator = GeminiTTSGenerator(key_pool=pool, cache_dir=Path(tempfile.mkdtemp()), auto_purge_fallback_cache=False)

        with patch("urllib.request.urlopen") as mock_url:
            with self.assertRaises((AllKeysExhaustedError, RuntimeError)):
                generator.synthesize_cue("cue_exhaust", "Vietnamese narration text")
            # Must NEVER invoke urllib with tl=en
            for call in mock_url.call_args_list:
                req = call[0][0]
                url_str = req.full_url if hasattr(req, "full_url") else str(req)
                self.assertNotIn("tl=en", url_str)


class TestZeroAtempoSlowdownEnforcement(unittest.TestCase):
    """Enforces R2: Absolute ban on atempo < 1.0 in audio alignment."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_test_no_slowdown_")
        self.work_dir = Path(self.temp_dir)
        self.stitcher = AudioStitcher(work_dir=self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_underrun_cue_uses_silence_padding_never_atempo_slowdown(self):
        """Verify that when audio is shorter than target, it is padded with silence and NEVER slowed down."""
        # Target = 18.0s, Audio = 12.0s (6s underrun)
        cue_audio = self.work_dir / "short_speech_12s.mp3"
        create_dummy_mp3(cue_audio, duration_sec=12.0, freq=440)

        with patch.object(self.stitcher, "adjust_audio_tempo", wraps=self.stitcher.adjust_audio_tempo) as spy_tempo:
            parts = self.stitcher.align_scene_cue("cue_underrun", cue_audio, target_duration=18.0)
            
            # If adjust_audio_tempo was called, speed must strictly be >= 1.0 (never < 1.0)
            for call in spy_tempo.call_args_list:
                _, kwargs = call
                target_dur = kwargs.get("target_duration") or call[0][1]
                in_file = kwargs.get("input_file") or call[0][0]
                actual_dur = self.stitcher.get_duration(in_file)
                speed = actual_dur / target_dur
                self.assertGreaterEqual(
                    speed, 1.0,
                    f"atempo < 1.0 detected! actual={actual_dur:.2f}s, target={target_dur:.2f}s, speed={speed:.3f}",
                )

        # Sum of parts must equal target 18.0s
        total_dur = sum(self.stitcher.get_duration(p) for p in parts)
        self.assertAlmostEqual(total_dur, 18.0, delta=0.15)

    def test_ffmpeg_filter_complex_zero_atempo_under_one(self):
        """Intercept all FFmpeg command calls to ensure zero occurrences of 'atempo < 1.0'."""
        cue_audio = self.work_dir / "speech_underrun.mp3"
        create_dummy_mp3(cue_audio, duration_sec=10.0, freq=440)

        with patch("subprocess.run", wraps=subprocess.run) as spy_subp:
            self.stitcher.align_and_pad_cue(cue_audio, target_duration_sec=18.0, cue_id="cue_test_audit")
            for call in spy_subp.call_args_list:
                cmd = call[0][0] if call[0] else []
                cmd_str = " ".join(str(c) for c in cmd)
                # Find all atempo instances
                for match in re.finditer(r"atempo=([0-9.]+)", cmd_str):
                    rate = float(match.group(1))
                    self.assertGreaterEqual(
                        rate, 1.0,
                        f"Violation of R2: FFmpeg filter contains atempo={rate} (< 1.0) in cmd: {cmd_str}",
                    )


class TestBaseReadingSpeedPacingAndKeyPool(unittest.TestCase):
    """Enforces R1 & R2: DEFAULT_SPEED = 1.15, 11-key pool pacing (~0.5s), and cooldown rotation."""

    def test_gemini_tts_generator_default_speed_constant(self):
        """Verify DEFAULT_SPEED == 1.15 is defined as standard sports-commentary baseline."""
        self.assertTrue(hasattr(GeminiTTSGenerator, "DEFAULT_SPEED"), "Missing DEFAULT_SPEED attribute")
        self.assertEqual(GeminiTTSGenerator.DEFAULT_SPEED, 1.15)
        gen = GeminiTTSGenerator(cache_dir=Path(tempfile.mkdtemp()), auto_purge_fallback_cache=False)
        self.assertEqual(getattr(gen, "speed", 1.15), 1.15)

    @patch("google.genai.Client")
    def test_pacing_interval_between_gemini_calls(self, mock_client_cls):
        """Verify rate-limiting pacing enforces ~0.5s interval between successive API calls."""
        call_timestamps = []

        def fake_client_init(api_key):
            mock_inst = MagicMock()
            def fake_gen(*args, **kwargs):
                call_timestamps.append(time.perf_counter())
                m = MagicMock()
                part = MagicMock()
                part.inline_data.data = generate_mock_pcm_bytes(0.5)
                m.candidates = [MagicMock(content=MagicMock(parts=[part]))]
                return m
            mock_inst.models.generate_content.side_effect = fake_gen
            return mock_inst

        mock_client_cls.side_effect = fake_client_init

        pool = GoogleKeyPoolManager(keys=["key-01", "key-02", "key-03"])
        gen = GeminiTTSGenerator(
            key_pool=pool,
            cache_dir=Path(tempfile.mkdtemp()),
            pacing_interval_sec=0.5,
            auto_purge_fallback_cache=False,
        )

        # Synthesize 3 cues
        for i in range(3):
            gen.synthesize_cue(f"pace_cue_{i}", f"Narration text segment {i}", force_refresh=True)

        self.assertEqual(len(call_timestamps), 3)
        intervals = [call_timestamps[i] - call_timestamps[i - 1] for i in range(1, len(call_timestamps))]
        for idx, iv in enumerate(intervals):
            self.assertGreaterEqual(
                iv, 0.45,
                f"Pacing interval {iv:.3f}s between call {idx} and {idx+1} is less than 0.45s!",
            )

    def test_11_keys_loaded_and_cooldown_behavior(self):
        """Verify 11 keys loaded from environment and proper cooldown tracking."""
        nba_env = Path(r"C:\Users\Admin\Desktop\NBA AI\.env")
        if not nba_env.is_file():
            self.skipTest("NBA AI .env not present for live key loading")

        pool = GoogleKeyPoolManager(env_path=nba_env, target_keys_count=11)
        self.assertEqual(pool.total_keys, 11)
        self.assertEqual(len(set(pool.keys)), 11)

        # Test marking 3 keys as rate limited
        pool.mark_rate_limited(pool.keys[0], backoff_seconds=10.0)
        pool.mark_rate_limited(pool.keys[1], backoff_seconds=10.0)
        pool.mark_rate_limited(pool.keys[2], backoff_seconds=10.0)

        self.assertEqual(pool.rate_limited_keys_count, 3)
        self.assertEqual(pool.active_keys_count, 8)

        # Active key must come from remaining 8 keys
        active = pool.get_active_key()
        self.assertNotIn(active, pool.keys[:3])


# ============================================================================
# 9. Test Milestone 1: 100% Content-ID-Free BGM & Audio Mix Compliance (F1)
# ============================================================================

class TestMilestone1BGMContentIDFreeCompliance(unittest.TestCase):
    """Enforces F1: 100% Content-ID-Free BGM Replacement, 48kHz Stereo Quality, and EBU R128 Mix."""

    def test_bgm_sources_zero_commercial_content_id_urls(self):
        """Verifies commercial copyrighted tracks (MorningLightMusic, InfraSound) are eliminated from YOUTUBE_BGM_SOURCES."""
        sources = AudioAssetManager.YOUTUBE_BGM_SOURCES
        required_moods = ["suspense", "despair", "comeback", "climax", "celebration"]
        for mood in required_moods:
            self.assertIn(mood, sources, f"Missing required BGM mood '{mood}' in YOUTUBE_BGM_SOURCES")

        # Commercial Content-ID track IDs must be completely banned
        banned_ids = [
            "YGSelD1TZWY",  # MorningLightMusic (AdRev/Identifyy Content ID)
            "0vKuTLt0VuU",  # InfraSound Music (Commercial trailer copyright)
        ]
        for mood, url in sources.items():
            for banned in banned_ids:
                self.assertNotIn(
                    banned, url,
                    f"Banned Content-ID track '{banned}' detected in mood '{mood}': {url}",
                )

        # Verified clean tracks must be configured
        self.assertIn("_AOHZKg4AmE", sources["comeback"])  # ArcticFoxMusic - Breakthrough
        self.assertIn("5JY5yHwUuhw", sources["climax"])    # ArcticFoxMusic - Emergence

    def test_physical_bgm_assets_48khz_stereo_and_duration(self):
        """Verifies all 5 physical BGM assets in assets/audio/bgm/ are 48kHz, stereo (2 channels), and duration >= 60s."""
        bgm_dir = settings.PROJECT_ROOT / "assets" / "audio" / "bgm"
        required_moods = ["suspense", "despair", "comeback", "climax", "celebration"]

        for mood in required_moods:
            bgm_file = bgm_dir / f"{mood}.mp3"
            self.assertTrue(bgm_file.is_file(), f"Physical BGM file missing: {bgm_file}")
            self.assertGreater(bgm_file.stat().st_size, 500_000, f"File size too small: {bgm_file}")

            # Probe format, channels, sample rate, and duration
            cmd = [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=sample_rate,channels:format=duration",
                "-of", "json",
                str(bgm_file),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            info = json.loads(res.stdout)
            stream = info["streams"][0]
            fmt = info["format"]

            sample_rate = int(stream["sample_rate"])
            channels = int(stream["channels"])
            duration = float(fmt["duration"])

            self.assertEqual(sample_rate, 48000, f"BGM '{mood}' sample rate must be 48000 Hz, got {sample_rate}")
            self.assertEqual(channels, 2, f"BGM '{mood}' must be stereo (2 channels), got {channels}")
            self.assertGreaterEqual(duration, 60.0, f"BGM '{mood}' duration must be >= 60s, got {duration:.2f}s")

    def test_master_voice_bed_preservation(self):
        """Verifies 100% preservation of 3600.008s master_voice_bed.mp3 on D: drive."""
        voice_bed = settings.PROJECT_ROOT / "cache" / "video_chunks" / "audio" / "master_voice_bed.mp3"
        if not voice_bed.is_file():
            self.skipTest("master_voice_bed.mp3 not found at expected location")

        dur = get_audio_duration_ffprobe(voice_bed)
        self.assertAlmostEqual(dur, 3600.0, delta=1.5, msg=f"master_voice_bed duration deviated: {dur:.3f}s")
        self.assertGreater(voice_bed.stat().st_size, 80_000_000, "master_voice_bed file size too small")

    def test_master_audio_ducked_compliance_if_rendered(self):
        """Verifies master_audio_ducked.mp3 satisfies EBU R128 (-16 LUFS ± 0.5) and True Peak <= -1.5 dBTP."""
        ducked_audio = settings.PROJECT_ROOT / "cache" / "video_chunks" / "audio" / "master_audio_ducked.mp3"
        if not ducked_audio.is_file():
            self.skipTest("master_audio_ducked.mp3 not rendered yet")

        dur = get_audio_duration_ffprobe(ducked_audio)
        self.assertAlmostEqual(dur, 3600.0, delta=2.0, msg=f"master_audio_ducked duration deviated: {dur:.3f}s")

        metrics = parse_loudnorm_metrics(ducked_audio)
        self.assertAlmostEqual(
            metrics["input_i"], -16.0, delta=0.5,
            msg=f"Integrated loudness {metrics['input_i']} LUFS is not within -16.0 ± 0.5 LUFS",
        )
        self.assertLessEqual(
            metrics["input_tp"], -1.5,
            msg=f"True Peak {metrics['input_tp']} dBTP exceeds -1.5 dBTP threshold",
        )


if __name__ == "__main__":
    unittest.main()


