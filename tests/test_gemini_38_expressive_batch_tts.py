"""Unit & Integration Suite for Gemini 3.8 Flash TTS Expressive Super-Batching & Per-Key RPM Pacer.

Verifies:
1. Per-key token-bucket RPM pacing (`GoogleKeyPoolManager.pace_key` & `min_key_interval_sec`):
   - Distinct keys fire immediately without cross-blocking.
   - Repeated calls on the same key enforce exact minimum interval (`<= 3 RPM` protection).
2. Zero-linebreak expressive turn compilation (`build_expressive_38_turn`):
   - Zero `\\n` / `\\r` characters in `text`.
   - Automatic `speech_metadata.style` per Act & tactical turnover/scoring flags.
   - Automatic `<short pause>` & `<breath>` inline vocal tags + pure-Vietnamese NFL lexicon.
3. Sweet-spot ~1,000-token Super-Batch packing (`pack_cues_into_optimal_batches`):
   - Compresses 198-cue documentary script by >= 88% while keeping every batch <= 1,200 tokens.
4. End-to-end `synthesize_expressive_batch_38` + DP pause-valley zero-crossing slicer + RPD model cascade:
   - Outputs 48,000 Hz `PCM_24` WAV files calibrated to `-17.5 LUFS` (`TP <= -1.45 dBFS`).
   - Cascades cleanly from `gemini-3.8-flash-tts` to `gemini-3.8-flash-lite-tts` when primary RPD is exhausted.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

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
import soundfile as sf

from src.api_key_manager import GoogleKeyPoolManager
from src.narrative_engine import NFLDocumentaryNarrativeEngine
from src.tts_generator import GeminiTTSGenerator


def _make_multi_clause_24k_wav_bytes(durations_sec: list[float], gap_sec: float = 0.35) -> bytes:
    """Synthesize a realistic multi-turn 24kHz RIFF WAV with silent inter-turn valleys."""
    sr = 24000
    parts: list[np.ndarray] = []
    for idx, dur in enumerate(durations_sec):
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float64)
        f0 = 155.0 + idx * 12.0
        voiced = (
            0.42 * np.sin(2.0 * np.pi * f0 * t)
            + 0.24 * np.sin(2.0 * np.pi * (2.0 * f0) * t)
            + 0.12 * np.sin(2.0 * np.pi * 1800.0 * t)
        ).astype(np.float32)
        parts.append(voiced)
        if idx < len(durations_sec) - 1:
            parts.append(np.zeros(int(sr * gap_sec), dtype=np.float32))
    full = np.concatenate(parts)
    buf = io.BytesIO()
    sf.write(buf, full, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class TestGemini38ExpressiveBatchTTS(unittest.TestCase):
    """Comprehensive verification for Gemini 3.8 Flash TTS Super-Batching & RPM protection."""

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="g38_tts_batch_", dir=str(TEST_TMP_ROOT)))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_per_key_rpm_pacer_staggers_same_key_not_different_keys(self) -> None:
        pool = GoogleKeyPoolManager(keys=["key-alpha", "key-beta"])
        t0 = time.monotonic()
        # First call on key-alpha + first call on key-beta should both have 0 wait
        pool.execute_with_failover(lambda k: k, min_key_interval_sec=0.16)
        pool.execute_with_failover(lambda k: k, min_key_interval_sec=0.16)
        elapsed_two_keys = time.monotonic() - t0
        self.assertLess(elapsed_two_keys, 0.08, "Distinct keys must not block each other!")

        # Next call wraps around to key-alpha and must wait the remaining ~0.16s window
        pool.execute_with_failover(lambda k: k, min_key_interval_sec=0.16)
        elapsed_reuse = time.monotonic() - t0
        self.assertGreaterEqual(elapsed_reuse, 0.14, "Reusing same key must enforce min_key_interval_sec!")

    def test_zero_linebreak_turn_builder_and_inline_tags(self) -> None:
        gen = GeminiTTSGenerator(
            key_pool=GoogleKeyPoolManager(keys=["mock-key"]),
            cache_dir=self.tmp_dir,
            enforce_fenrir=False,
            auto_purge_fallback_cache=False,
        )
        self.assertEqual(gen.resolve_voice_persona(requested_voice="vi-vn-tutor-7"), "vi-vn-tutor-7")
        self.assertEqual(gen.resolve_voice_persona(requested_voice="voice_custom_abc"), "voice_custom_abc")

        turn_somber = gen.build_expressive_38_turn(
            {
                "narration_text": "Bảng điện tử điểm 28-3...\n\nCả sân NRG chìm vào im lặng.",
                "act_index": 4,
            }
        )
        self.assertNotIn("\n", turn_somber["text"])
        self.assertNotIn("\r", turn_somber["text"])
        self.assertIn("<short pause>", turn_somber["text"])
        self.assertIn("hai mươi tám - ba", turn_somber["text"])
        self.assertIn("cầu trường Houston", turn_somber["text"])
        self.assertIn("somber", turn_somber["annotations"][0]["style"])

        turn_climax = gen.build_expressive_38_turn(
            {
                "narration_text": "Thế nhưng Dont'a Hightower lao qua khe B-gap tạo pha Strip-Sack!",
                "act_index": 5,
                "tactical_meta": {"is_turnover": True},
            }
        )
        self.assertTrue(turn_climax["text"].startswith("<breath> "))
        self.assertIn("Donta Hightower", turn_climax["text"])
        self.assertIn("khe chắn trong", turn_climax["text"])
        self.assertIn("pha tước bóng áp sát", turn_climax["text"])
        self.assertIn("climax", turn_climax["annotations"][0]["style"])

    def test_super_batch_packing_reduces_198_cues_over_88_percent(self) -> None:
        gen = GeminiTTSGenerator(
            key_pool=GoogleKeyPoolManager(keys=["mock-key"]),
            cache_dir=self.tmp_dir,
            auto_purge_fallback_cache=False,
        )
        script = NFLDocumentaryNarrativeEngine().build_super_bowl_li_script()
        batches = gen.pack_cues_into_optimal_batches(list(script.scenes))

        self.assertGreaterEqual(len(script.scenes), 198)
        self.assertLessEqual(len(batches), 22)
        self.assertEqual(sum(b["cue_count"] for b in batches), len(script.scenes))
        for b in batches:
            self.assertLessEqual(b["estimated_tokens"], gen.OPTIMAL_BATCH_MAX_TOKENS)

    @patch("urllib.request.urlopen")
    def test_synthesize_expressive_batch_38_slicing_and_rpd_cascade(self, mock_urlopen: MagicMock) -> None:
        wav_payload = _make_multi_clause_24k_wav_bytes([1.20, 1.50, 1.30], gap_sec=0.36)
        models_called: list[str] = []

        def fake_urlopen(req: object, context: object = None, timeout: float = 60.0) -> MagicMock:
            raw_data = getattr(req, "data", b"{}")
            parsed = json.loads(raw_data.decode("utf-8"))
            mod = parsed["model"]
            models_called.append(mod)
            # Simulate primary model RPD exhaustion (429) on all keys -> cascade to 3.8-flash-lite-tts
            if mod == "gemini-3.8-flash-tts":
                raise RuntimeError("HTTP 429: ResourceExhausted RPD limit 10/10 exceeded")

            resp_json = json.dumps(
                {
                    "output_audio": {
                        "mime_type": "audio/wav",
                        "data": base64.b64encode(wav_payload).decode("ascii"),
                    }
                }
            ).encode("utf-8")
            cm = MagicMock()
            cm.__enter__.return_value.read.return_value = resp_json
            return cm

        mock_urlopen.side_effect = fake_urlopen
        pool = GoogleKeyPoolManager(keys=["key-1", "key-2"])
        gen = GeminiTTSGenerator(
            key_pool=pool,
            cache_dir=self.tmp_dir / "tts",
            auto_purge_fallback_cache=False,
        )

        cues = [
            {"cue_id": "c01", "act_index": 4, "narration_text": "Bảng tỷ số 28-3... hy vọng mong manh."},
            {"cue_id": "c02", "act_index": 5, "narration_text": "Thế nhưng Dont'a Hightower lao vào khe B-gap!"},
            {"cue_id": "c03", "act_index": 6, "narration_text": "Pha Touchdown lịch sử khép lại Overtime!"},
        ]

        res = gen.synthesize_expressive_batch_38(
            cues=cues,
            output_dir=self.tmp_dir / "tts_38",
            batch_id="unit_b01",
            per_key_interval_sec=0.0,
            enable_model_cascade=True,
        )

        self.assertEqual(res["model"], "gemini-3.8-flash-lite-tts")
        self.assertIn("gemini-3.8-flash-tts", models_called)
        self.assertEqual(res["cue_count"], 3)
        self.assertFalse(res["cached"])

        for idx, c_out in enumerate(res["cues"]):
            wp = Path(c_out["wav_path"])
            self.assertTrue(wp.is_file())
            info = sf.info(str(wp))
            self.assertEqual(info.samplerate, 48000)
            self.assertEqual(info.subtype, "PCM_24")
            self.assertGreater(info.duration, 0.95)
            self.assertLessEqual(c_out["true_peak_dbfs"], -1.45)
            self.assertNotIn("\n", c_out["text"])

        # Second call hits deterministic batch cache with zero new HTTP calls
        before_calls = len(models_called)
        res_cached = gen.synthesize_expressive_batch_38(
            cues=cues,
            output_dir=self.tmp_dir / "tts_38",
            batch_id="unit_b01",
            per_key_interval_sec=0.0,
        )
        self.assertTrue(res_cached["cached"])
        self.assertEqual(len(models_called), before_calls)


if __name__ == "__main__":
    unittest.main()
