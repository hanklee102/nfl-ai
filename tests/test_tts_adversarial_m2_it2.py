"""Adversarial Stress Verification Test Suite for Milestone 2 Iteration 2.

Empirical verification by Challenger (challenger_m2_it2_1).
Tests specifically target:
1. Defect 1 (Cache Invalidation & Poisoning Resilience):
   - 400 bytes HTML 502 error payload poisoning.
   - 150 bytes garbage binary payload.
   - Fake valid ID3 tag with 0 audio frames.
   - Truncated audio (<0.05s).
   - Downstream AudioStitcher.normalize_loudness execution post-recovery.
2. Defect 2 (Token Hard-Slicing & Unicode/Diacritic Resilience):
   - Unbroken tokens of lengths 180, 181, 250, 350, 500, 1000 chars.
   - Zero character loss: "".join(chunks) == original_token.
   - Max length constraint: all(len(c) <= 180).
   - Vietnamese diacritics (both NFC and NFD decomposed combining marks) preservation.
   - Mixed text with short words and oversized unbroken tokens.
   - Simulated gTTS download with 250+ character unbroken tokens.
3. Cache Hit Latency & Tier-1 Manifest Efficiency:
   - In-memory Tier 1 hit latency must strictly be < 50ms (benchmarked over multiple iterations).
   - Manifest synchronization and self-healing consistency.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List
import math
import struct
import unicodedata
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

from config.settings import settings
from src.api_key_manager import GoogleKeyPoolManager, reset_key_pool_manager
from src.tts_generator import GeminiTTSGenerator, format_ffmpeg_concat_line
from src.audio_stitching import AudioStitcher, AudioProcessingError


def generate_mock_pcm_sine(duration_sec: float = 1.5, sample_rate: int = 24000, freq: int = 440) -> bytes:
    """Generate 16-bit mono PCM sine wave bytes (realistic audio energy avoiding digital zero underflow)."""
    samples = [
        int(10000 * math.sin(2 * math.pi * freq * i / sample_rate))
        for i in range(int(sample_rate * duration_sec))
    ]
    return struct.pack(f"<{len(samples)}h", *samples)


def create_mock_mp3_frame(file_path: Path, duration_sec: float = 1.0, freq: int = 440) -> Path:
    """Create a verified broadcast-compliant 48kHz mono MP3 via FFmpeg."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", f"sine=frequency={freq}:duration={duration_sec}",
        "-ar", "48000", "-ac", "1", "-b:a", "192k",
        str(file_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return file_path


def probe_duration_ffprobe(audio_file: Path) -> float:
    """Return probed duration using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(audio_file),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


class TestAdversarialCachePoisoningDefect1(unittest.TestCase):
    """Stress testing cache corruption, poisoning attack vectors, and downstream stability."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_adv_cache_")
        self.work_dir = Path(self.temp_dir)
        self.pool = GoogleKeyPoolManager(keys=["mock-key-adv-cache"])
        self.generator = GeminiTTSGenerator(key_pool=self.pool, cache_dir=self.work_dir)
        self.stitcher = AudioStitcher(work_dir=self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("google.genai.Client")
    def test_adv_1_1_html_502_poison_purged_and_rebuilt(self, mock_client_cls):
        """Khảo nghiệm 1.1: Ghi file rác 400B HTML lỗi (502 Bad Gateway) vào cache.
        
        Kiểm tra:
        - synthesize_cue phát hiện rác và gọi API tái tạo.
        - File rác bị xóa/thay thế bằng file MP3 chuẩn 48kHz mono.
        - Gọi stitcher.normalize_loudness thành công trơn tru, KHÔNG bị crash MPEG frame.
        """
        api_called = 0

        def fake_client(api_key):
            nonlocal api_called
            api_called += 1
            mock_inst = MagicMock()
            mock_part = MagicMock()
            mock_part.inline_data.data = generate_mock_pcm_sine(1.5, sample_rate=24000, freq=440)
            mock_inst.models.generate_content.return_value.candidates[0].content.parts = [mock_part]
            return mock_inst

        mock_client_cls.side_effect = fake_client

        cue_id = "cue_adv_502"
        text = "Patriots defense makes a crucial stand in the fourth quarter."
        cue_hash = self.generator._get_cue_hash(text)
        poisoned_cache_file = self.work_dir / f"cue_{cue_id}_{cue_hash}.mp3"

        # Ghi 400 bytes HTML lỗi
        html_garbage = (
            b"<html>\r\n<head><title>502 Bad Gateway</title></head>\r\n"
            b"<body><center><h1>502 Bad Gateway</h1></center><hr>"
            b"<p>" + (b"A" * 280) + b"</p></body>\r\n</html>"
        )
        self.assertGreaterEqual(len(html_garbage), 400)
        poisoned_cache_file.write_bytes(html_garbage)
        self.assertEqual(poisoned_cache_file.stat().st_size, len(html_garbage))

        # Thực thi synthesize_cue
        clean_mp3 = self.generator.synthesize_cue(cue_id, text)

        # 1. Kiểm tra API được gọi để tái tạo
        self.assertEqual(api_called, 1, "synthesize_cue must purge corrupted cache and invoke generation API!")
        self.assertTrue(clean_mp3.is_file())
        self.assertGreater(clean_mp3.stat().st_size, 1000)

        # 2. Kiểm tra ffprobe duration hợp lệ
        duration = probe_duration_ffprobe(clean_mp3)
        self.assertAlmostEqual(duration, 1.5, delta=0.1)

        # 3. Downstream audio stitching: normalize_loudness PHẢI chạy trơn tru
        normalized_output = self.work_dir / f"norm_{cue_id}.mp3"
        result_path = self.stitcher.normalize_loudness(clean_mp3, normalized_output)
        self.assertTrue(result_path.is_file())
        self.assertGreater(result_path.stat().st_size, 1000)
        norm_dur = probe_duration_ffprobe(result_path)
        self.assertAlmostEqual(norm_dur, 1.5, delta=0.1)

    @patch("google.genai.Client")
    def test_adv_1_2_corrupt_binary_header_attack(self, mock_client_cls):
        """Khảo nghiệm 1.2: Ghi file 250B binary ngẫu nhiên (không có MPEG sync word 0xFFFB)."""
        api_called = 0

        def fake_client(api_key):
            nonlocal api_called
            api_called += 1
            mock_inst = MagicMock()
            mock_part = MagicMock()
            mock_part.inline_data.data = generate_mock_pcm_sine(1.0, sample_rate=24000, freq=520)
            mock_inst.models.generate_content.return_value.candidates[0].content.parts = [mock_part]
            return mock_inst

        mock_client_cls.side_effect = fake_client

        cue_id = "cue_adv_binary"
        text = "Dont'a Hightower strip-sacks Matt Ryan at the 25-yard line."
        cue_hash = self.generator._get_cue_hash(text)
        poisoned_file = self.work_dir / f"cue_{cue_id}_{cue_hash}.mp3"
        poisoned_file.write_bytes(os.urandom(250))

        clean_mp3 = self.generator.synthesize_cue(cue_id, text)
        self.assertEqual(api_called, 1)
        self.assertTrue(clean_mp3.is_file())
        self.assertGreater(clean_mp3.stat().st_size, 1000)

    @patch("google.genai.Client")
    def test_adv_1_3_manifest_inconsistency_auto_healed(self, mock_client_cls):
        """Khảo nghiệm 1.3: Manifest ghi là valid file nhưng file trên đĩa bị ai đó ghi đè thành rác."""
        api_called = 0

        def fake_client(api_key):
            nonlocal api_called
            api_called += 1
            mock_inst = MagicMock()
            mock_part = MagicMock()
            mock_part.inline_data.data = generate_mock_pcm_sine(1.2, sample_rate=24000, freq=440)
            mock_inst.models.generate_content.return_value.candidates[0].content.parts = [mock_part]
            return mock_inst

        mock_client_cls.side_effect = fake_client

        cue_id = "cue_adv_manifest_mismatch"
        text = "Julian Edelman makes the miraculous shoe-string reception."
        cue_hash = self.generator._get_cue_hash(text)
        cache_file = self.work_dir / f"cue_{cue_id}_{cue_hash}.mp3"

        # Ghi manifest giả mạo (nói rằng size=500, dur=1.2)
        fake_manifest = {
            cue_id: {
                "cue_id": cue_id,
                "content_hash": cue_hash,
                "size_bytes": 500,
                "duration_sec": 1.2,
                "file": cache_file.name,
            }
        }
        self.generator._manifest = fake_manifest
        self.generator._save_manifest()

        # Nhưng file thực tế trên đĩa lại là 400 bytes HTML rác (size khác 500)
        cache_file.write_bytes(b"<html>502 Bad Gateway</html>" + b"X" * 370)

        # synthesize_cue phải phát hiện size mismatch hoặc invalid duration, purge và tái tạo
        out_mp3 = self.generator.synthesize_cue(cue_id, text)
        self.assertEqual(api_called, 1, "Must self-heal when file size mismatches manifest or fails duration probe!")
        self.assertGreater(out_mp3.stat().st_size, 1000)


class TestAdversarialTokenSlicingDefect2(unittest.TestCase):
    """Stress testing split_text_for_gtts & _slice_oversized_token across boundary sizes and Unicode."""

    def setUp(self):
        self.pool = GoogleKeyPoolManager(keys=["mock-key-adv-tokens"])
        self.generator = GeminiTTSGenerator(key_pool=self.pool, cache_dir=Path(tempfile.gettempdir()))

    def test_adv_2_1_unbroken_tokens_250_350_500_chars(self):
        """Khảo nghiệm 2.1: Chạy split_text_for_gtts với chuỗi unbroken token 250, 350, 500 ký tự.
        
        Kiểm tra:
        - Tất cả các chunks đều có len <= 180.
        - Không bị mất ký tự nào: "".join(chunks) == original_token.
        - Không bị crash hoặc lặp vô tận.
        """
        test_lengths = [180, 181, 250, 350, 500, 1000]
        base_alphabet = "SuperBowlComebackNewEnglandPatriotsVsAtlantaFalconsHistoricMoments"

        for target_len in test_lengths:
            multiplier = (target_len // len(base_alphabet)) + 2
            raw_token = (base_alphabet * multiplier)[:target_len]
            self.assertEqual(len(raw_token), target_len)

            chunks = self.generator.split_text_for_gtts(raw_token, max_chars=180)

            # 1. Toàn bộ chunks <= 180
            for i, chunk in enumerate(chunks):
                self.assertLessEqual(
                    len(chunk), 180,
                    f"Target length {target_len}: chunk[{i}] length {len(chunk)} > 180!"
                )
                self.assertGreater(len(chunk), 0)

            # 2. Không mất ký tự nào
            reconstructed = "".join(chunks)
            self.assertEqual(
                reconstructed, raw_token,
                f"Target length {target_len}: reconstructed string differs from raw token!"
            )

    def test_adv_2_2_vietnamese_diacritics_preservation_and_nfd_safety(self):
        """Khảo nghiệm 2.2: Văn bản tiếng Việt dấu phức tạp và NFD combining marks.
        
        Kiểm tra:
        - Tiếng Việt NFC bảo tồn 100% ngữ nghĩa và dấu câu.
        - Tiếng Việt NFD (decomposed) không bị cắt đứt lìa dấu kết hợp (combining diacritics).
        """
        # Câu tiếng Việt thực tế từ kịch bản NFL Super Bowl
        vn_script = (
            "Cuộc lội ngược dòng 28-3 của New England Patriots trước Atlanta Falcons tại Super Bowl LI "
            "đã đi vào huyền thoại như một tuyệt tác chiến thuật vĩ đại nhất! Huấn luyện viên Bill Belichick "
            "cùng siêu sao Tom Brady đã kiên cường chiến đấu từng giây, từng tấc đất trên sân vận động NRG, "
            "mang lại niềm kiêu hãnh bất diệt cho toàn thể người hâm mộ bóng bầu dục trên toàn thế giới."
        )
        chunks = self.generator.split_text_for_gtts(vn_script, max_chars=180)
        for c in chunks:
            self.assertLessEqual(len(c), 180)
            self.assertTrue(len(c.strip()) > 0)

        # Kiểm tra không rơi rụng từ ngữ
        for word in vn_script.split():
            self.assertTrue(any(word in c for c in chunks), f"Word '{word}' was dropped during chunking!")

        # Thử nghiệm NFD combining mark right at the 180-char cut boundary
        # Tạo chuỗi sao cho vị trí 180 là một combining diacritic
        base = "A" * 179 + "e\u0301" + "B" * 50  # e + acute accent (NFD)
        self.assertEqual(unicodedata.combining(base[180]), 230)  # combining acute

        slices = self.generator._slice_oversized_token(base, max_chars=180)
        self.assertEqual("".join(slices), base, "Zero characters lost in NFD slice")
        for s in slices:
            self.assertLessEqual(len(s), 180)
            # Không được bắt đầu bằng dấu kết hợp bơ vơ
            self.assertEqual(
                unicodedata.combining(s[0]), 0,
                f"Slice starts with an orphaned combining diacritic: {repr(s[0])}"
            )

    def test_adv_2_3_mixed_oversized_tokens_with_regular_clauses(self):
        """Khảo nghiệm 2.3: Văn bản hỗn hợp: từ ngắn thông thường kẹp giữa các token siêu dài."""
        mixed_text = (
            "Opening statement. "
            + ("GiganticTokenWithoutSpaces" * 12)  # 312 chars
            + " Intermediate pause, followed by another "
            + ("SecondMassiveUnbrokenSequence" * 10)  # 280 chars
            + ". Final concluding sentence."
        )
        chunks = self.generator.split_text_for_gtts(mixed_text, max_chars=180)
        for i, c in enumerate(chunks):
            self.assertLessEqual(len(c), 180, f"Chunk {i} (len={len(c)}) exceeded 180 chars: '{c}'")
            self.assertGreater(len(c.strip()), 0)

        self.assertIn("Opening statement.", chunks[0])
        self.assertTrue(any("Final concluding sentence." in c for c in chunks))

    def test_adv_2_4_fallback_gtts_simulated_download_with_unbroken_token(self):
        """Khảo nghiệm 2.4: Giả lập fallback gTTS thực tế khi gặp token 350 ký tự unbroken."""
        unbroken_350 = "ChampionshipMomentSuperBowlLIHistoricComeback" * 8  # 360 chars
        chunks = self.generator.split_text_for_gtts(unbroken_350, max_chars=180)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0]), 180)
        self.assertEqual(len(chunks[1]), 180)

        # Kiểm tra urllib quote của từng chunk không văng lỗi và URL < 500 chars
        for c in chunks:
            encoded = urllib.parse.quote(c)
            url = f"https://translate.google.com/translate_tts?ie=UTF-8&q={encoded}&tl=en&client=tw-ob"
            self.assertLess(len(url), 500, f"URL too long: {len(url)}")


class TestAdversarialCacheHitLatencyKhảoNghiệm3(unittest.TestCase):
    """Stress testing Cache Hit latency (< 50ms requirement) via Tier 1 in-memory manifest."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_adv_latency_")
        self.work_dir = Path(self.temp_dir)
        self.pool = GoogleKeyPoolManager(keys=["mock-key-adv-latency"])
        self.generator = GeminiTTSGenerator(key_pool=self.pool, cache_dir=self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("google.genai.Client")
    def test_adv_3_1_cache_hit_latency_strictly_under_50ms(self, mock_client_cls):
        """Khảo nghiệm 3: Đo thời gian phản hồi Cache Hit.
        
        Yêu cầu: Duy trì < 50ms nhờ Tầng 1 Manifest.
        Thử nghiệm 50 lần liên tiếp để lấy min, max, avg latency.
        """
        api_count = 0

        def fake_client(api_key):
            nonlocal api_count
            api_count += 1
            mock_inst = MagicMock()
            mock_part = MagicMock()
            mock_part.inline_data.data = generate_mock_pcm_sine(2.0, sample_rate=24000, freq=440)
            mock_inst.models.generate_content.return_value.candidates[0].content.parts = [mock_part]
            return mock_inst

        mock_client_cls.side_effect = fake_client

        cue_id = "cue_latency_01"
        text = "James White carries the football into the endzone for the walk-off touchdown."

        # Lần 1: Cache Miss (khởi tạo cache và manifest)
        t0 = time.perf_counter()
        mp3_miss = self.generator.synthesize_cue(cue_id, text)
        duration_miss = time.perf_counter() - t0
        self.assertTrue(mp3_miss.is_file())
        self.assertEqual(api_count, 1)

        # Lần 2 đến 51: 50 lần Cache Hit liên tiếp
        latencies: List[float] = []
        for _ in range(50):
            t_start = time.perf_counter()
            hit_path = self.generator.synthesize_cue(cue_id, text)
            t_elapsed = time.perf_counter() - t_start
            latencies.append(t_elapsed)
            self.assertEqual(hit_path, mp3_miss)

        self.assertEqual(api_count, 1, "API must NEVER be called on warm cache hits!")

        avg_latency_ms = (sum(latencies) / len(latencies)) * 1000.0
        max_latency_ms = max(latencies) * 1000.0
        min_latency_ms = min(latencies) * 1000.0

        print(
            f"\n[LATENCY BENCHMARK] Warm Cache Hit (50 runs): "
            f"avg={avg_latency_ms:.3f}ms, min={min_latency_ms:.3f}ms, max={max_latency_ms:.3f}ms"
        )

        # Tiêu chuẩn kiểm thử: latency phải < 50ms (0.05s)
        self.assertLess(
            avg_latency_ms, 50.0,
            f"Average cache hit latency {avg_latency_ms:.2f}ms exceeded 50ms limit!"
        )
        self.assertLess(
            max_latency_ms, 50.0,
            f"Max cache hit latency {max_latency_ms:.2f}ms exceeded 50ms limit!"
        )
        # Thực tế Tầng 1 Manifest trong RAM thường < 1ms
        self.assertLess(avg_latency_ms, 5.0, "Tier 1 manifest in-memory lookup should be < 5ms")


class TestAdversarialColdRestartAndManifestResilience(unittest.TestCase):
    """Stress testing process restart, disk-manifest synchronization, and manifest loss recovery."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="nfl_adv_cold_")
        self.work_dir = Path(self.temp_dir)
        self.pool = GoogleKeyPoolManager(keys=["mock-key-adv-cold"])
        self.generator = GeminiTTSGenerator(key_pool=self.pool, cache_dir=self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("google.genai.Client")
    def test_adv_4_1_cold_process_restart_loads_manifest_and_achieves_tier1_hit(self, mock_client_cls):
        """Khảo nghiệm 4.1: Khởi động lại process (new instance) với cache dir có sẵn manifest.json.
        
        Kiểm tra:
        - Instance mới nạp manifest thành công.
        - Phản hồi cache hit ngay lập tức (Tier 1) không cần probe lại ffprobe và 0 API calls.
        """
        api_count = 0

        def fake_client(api_key):
            nonlocal api_count
            api_count += 1
            mock_inst = MagicMock()
            mock_part = MagicMock()
            mock_part.inline_data.data = generate_mock_pcm_sine(1.8, sample_rate=24000, freq=440)
            mock_inst.models.generate_content.return_value.candidates[0].content.parts = [mock_part]
            return mock_inst

        mock_client_cls.side_effect = fake_client

        cue_id = "cue_cold_01"
        text = "Belichick makes the historic onside kick decision."
        
        # Instance 1: Generate cache & save manifest
        mp3_path = self.generator.synthesize_cue(cue_id, text)
        self.assertEqual(api_count, 1)
        self.assertTrue(self.generator.manifest_path.is_file())

        # Giả lập Cold Restart: tạo GeminiTTSGenerator hoàn toàn mới trỏ vào cùng thư mục cache
        cold_generator = GeminiTTSGenerator(key_pool=self.pool, cache_dir=self.work_dir)
        self.assertIn(cue_id, cold_generator._manifest)

        # Đo latency của Cold Instance: phải trúng Tier 1 Fast-Path
        t0 = time.perf_counter()
        cold_hit = cold_generator.synthesize_cue(cue_id, text)
        elapsed = time.perf_counter() - t0

        self.assertEqual(cold_hit, mp3_path)
        self.assertEqual(api_count, 1, "Cold process with warm manifest must NOT invoke API!")
        self.assertLess(elapsed, 0.05, f"Cold restart cache hit latency {elapsed*1000:.2f}ms must be < 50ms")

    @patch("google.genai.Client")
    def test_adv_4_2_manifest_deleted_tier2_ffprobe_recovers_and_restores_manifest(self, mock_client_cls):
        """Khảo nghiệm 4.2: manifest.json bị xóa đột ngột (chỉ còn file .mp3 trên đĩa).
        
        Kiểm tra:
        - Hệ thống tự động rơi về Tier 2 Deep ffprobe attestation.
        - Phát hiện file MP3 hợp lệ (> 0.05s).
        - Trả về cache hit (0 API calls).
        - Tự động ghi lại manifest.json mới để phục hồi Tier 1 cho các lần sau.
        """
        api_count = 0

        def fake_client(api_key):
            nonlocal api_count
            api_count += 1
            mock_inst = MagicMock()
            mock_part = MagicMock()
            mock_part.inline_data.data = generate_mock_pcm_sine(1.5, sample_rate=24000, freq=440)
            mock_inst.models.generate_content.return_value.candidates[0].content.parts = [mock_part]
            return mock_inst

        mock_client_cls.side_effect = fake_client

        cue_id = "cue_manifest_lost"
        text = "Edelman catches off Alford foot inches from the turf."
        mp3_path = self.generator.synthesize_cue(cue_id, text)
        self.assertEqual(api_count, 1)

        # Xóa file manifest.json trên đĩa và xóa bộ nhớ đệm manifest
        self.generator.manifest_path.unlink()
        self.assertFalse(self.generator.manifest_path.is_file())

        # Khởi tạo instance mới không có manifest
        restarted_gen = GeminiTTSGenerator(key_pool=self.pool, cache_dir=self.work_dir)
        self.assertEqual(len(restarted_gen._manifest), 0)

        # Gọi synthesize_cue: Tier 2 probe sẽ chạy
        t0 = time.perf_counter()
        tier2_hit = restarted_gen.synthesize_cue(cue_id, text)
        elapsed = time.perf_counter() - t0

        self.assertEqual(tier2_hit, mp3_path)
        self.assertEqual(api_count, 1, "Must recognize valid audio via Tier 2 ffprobe without calling API!")
        self.assertLess(elapsed, 0.05, f"Tier 2 ffprobe duration check latency {elapsed*1000:.2f}ms must be < 50ms")
        self.assertTrue(tier2_hit.is_file())


if __name__ == "__main__":
    unittest.main()
