"""Phase 16 & Phase 17 Conformance Suite: 100% Google Gemini TTS Enforcement, Pure-Vietnamese Speech Lock & UNEVEN-FIX-01..06.

Verifies:
(a) 100% Google Gemini TTS enforcement (`allow_fallback=False`, `CANONICAL_MODEL`,
    `language_code="vi-VN"` in `types.SpeechConfig`, `0` `PitchShift` vocal warping in `src/tts_generator.py`,
    `verify_google_gemini_tts_system_integrity()`, `synthesize_lossless_clause_wav()` 48kHz PCM_24 WAV,
    and `level_vocal_tilt_and_tail()` single-stage tilt-EQ + tail-decay ramp).
(b) Phase 17 Pure-Vietnamese `normalize_nfl_phonetics` lexicon (`0` Franken-phonetics such as `xnáp`,
    `Hai-tao-ơ`, `lai-bách-cơ`, `Bi-gáp`, `En-A-Gi`, `phăm-bồ`; `0` soccer calques per
    `NFLVietnameseGlossaryGuard`; pure Vietnamese tactical NFL prose + apostrophe-clean proper names).
(c) `UNEVEN-FIX-03`: Pass-1/Pass-2 `TP=-1.5` + pre-`alimiter=limit=0.841` in
    `tools/render_remotion_plates.py` and `tools/generate_thumbnail_and_shorts.py`,
    confirming FFmpeg `loudnorm` Pass-2 `normalization_type == "linear"`.
(d) `UNEVEN-FIX-04`: `src/video_composer.py` `mux_master_audio_video` no longer clamping peaks
    at `-4.44 dBFS` (`limit=0.60`), preserving natural `-2.0 dBFS` speech peaks under `-1.5 dBFS` ceiling.
(e) `UNEVEN-FIX-02, 04, 05, 06` in `src/audio_stitching.py`:
    - Phantom-center `[0:a]` (`L == R` on isolated voice, zero 12ms `adelay` comb-widener) + Blumlein `L != R` mix.
    - Speech-triggered `sidechaincompress` ducking on `[2:a]` stadium SFX.
    - BGM `-34dB` track-end fadeout hole trimming before looping (`prepare_loop_safe_bgm`).
    - `MAX_ALLOWABLE_PAUSE_SEC` & `v6_jl_cut_offsets.json` Golden Breath / J-L cut wiring.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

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
import soundfile as sf

from src.api_key_manager import GoogleKeyPoolManager
from src.audio_stitching import AudioStitcher
from src.storyline_arsenal_v8 import NFLVietnameseGlossaryGuard
from src.tts_generator import (
    NFL_VIETNAMESE_PHONETIC_LEXICON,
    GeminiTTSGenerator,
    normalize_nfl_phonetics,
)
from src.video_composer import LosslessVideoAssembler
from tools.generate_thumbnail_and_shorts import VerticalShortTeaserGenerator
from tools.render_remotion_plates import encode_two_pass_linear_loudnorm_aac


def _generate_synthetic_gemini_pcm24k(duration_sec: float = 1.6, tail_drop_db: float = 1.8) -> bytes:
    """Create realistic 24kHz 16-bit PCM voice-like harmonic signal with sentence-final decay."""
    sr = 24000
    n = int(sr * duration_sec)
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float64)
    # Fundamental + warm harmonics (dark tilt ~ 900 Hz so Dynamic Tilt-EQ lifts highs toward 2,250 Hz)
    sig = (
        0.48 * np.sin(2.0 * np.pi * 185.0 * t)
        + 0.28 * np.sin(2.0 * np.pi * 370.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 740.0 * t)
        + 0.05 * np.sin(2.0 * np.pi * 2400.0 * t)
    )
    # Apply prosodic decay on second half so tail RMS drops below head RMS
    env = np.ones(n, dtype=np.float64)
    half = n // 2
    tail_gain = 10.0 ** (-abs(tail_drop_db) / 20.0)
    env[half:] = np.linspace(1.0, tail_gain, n - half)
    pcm_i16 = np.clip(sig * env * 14000.0, -32767, 32767).astype("<i2")
    return pcm_i16.tobytes()


class TestGoogleGeminiTTSSystemEnforcement(unittest.TestCase):
    """(a) Verifies 100% Google Gemini TTS enforcement & lossless PCM_24 synthesis."""

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="p16_gemini_tts_", dir=str(TEST_TMP_ROOT)))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_strict_defaults_and_production_system_integrity(self) -> None:
        gen = GeminiTTSGenerator(auto_purge_fallback_cache=False)
        self.assertEqual(gen.CANONICAL_MODEL, "models/gemini-2.5-flash-preview-tts")
        self.assertEqual(gen.model_name, "models/gemini-2.5-flash-preview-tts")
        self.assertEqual(gen.CANONICAL_LANGUAGE_CODE, "vi-VN")
        self.assertEqual(gen.language_code, "vi-VN")
        self.assertFalse(gen.allow_fallback)

        report = gen.verify_google_gemini_tts_system_integrity()
        self.assertTrue(report["passed"], f"System integrity check failed: {report['errors']}")
        self.assertTrue(report["genai_sdk_active"])
        self.assertFalse(report["allow_fallback"])
        self.assertEqual(report["language_code"], "vi-VN")
        self.assertTrue(report["zero_pitch_shift"])
        self.assertEqual(report["pitch_shift_violations"], [])
        self.assertEqual(report["franken_phonetic_violations"], [])
        self.assertGreaterEqual(report["key_pool_total_keys"], 1)
        self.assertEqual(report["non_google_tts_callers"], [])
        self.assertEqual(report["non_gemini_cues"], [])
        self.assertEqual(report["wrong_model_cues"], [])
        self.assertGreaterEqual(report["total_production_cues"], 198)
        self.assertEqual(report["gemini_tts_cues"], report["total_production_cues"])
        self.assertEqual(report["canonical_model_cues"], report["total_production_cues"])

    def test_zero_pitch_shift_in_tts_generator_ast(self) -> None:
        """Phase 17 (RC-TTS-03): Forbid any PitchShift import, attribute, or call in src/tts_generator.py."""
        tts_py = Path(r"D:\NFL AI\src\tts_generator.py")
        src_text = tts_py.read_text(encoding="utf-8")
        tree = ast.parse(src_text, filename=str(tts_py))
        violations = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if "PitchShift" in alias.name or "pitch_shift" in alias.name:
                        violations.append(f"line {node.lineno}: import {alias.name}")
            elif isinstance(node, ast.Name) and node.id == "PitchShift":
                violations.append(f"line {node.lineno}: Name PitchShift")
            elif isinstance(node, ast.Attribute) and node.attr in ("PitchShift", "pitch_shift"):
                violations.append(f"line {node.lineno}: Attribute {node.attr}")
        self.assertEqual(violations, [], f"Forbidden PitchShift found in src/tts_generator.py: {violations}")

    def test_integrity_gate_rejects_fallback_or_non_canonical_manifest(self) -> None:
        bad_manifest = self.tmp_dir / "bad_manifest.json"
        bad_manifest.write_text(
            json.dumps(
                {
                    "act1_ch01_cue001": {
                        "cue_id": "act1_ch01_cue001",
                        "engine_used": "gtts_fallback",
                        "model": "models/gemini-2.5-flash-preview-tts",
                    },
                    "act1_ch01_cue002": {
                        "cue_id": "act1_ch01_cue002",
                        "engine_used": "gemini_tts",
                        "model": "edge-tts-vi",
                    },
                }
            ),
            encoding="utf-8",
        )
        pool = GoogleKeyPoolManager(keys=["mock-key-01"])
        gen = GeminiTTSGenerator(
            key_pool=pool,
            cache_dir=self.tmp_dir,
            auto_purge_fallback_cache=False,
        )
        report = gen.verify_google_gemini_tts_system_integrity(manifest_path=bad_manifest)
        self.assertFalse(report["passed"])
        self.assertEqual(len(report["non_gemini_cues"]), 1)
        self.assertEqual(len(report["wrong_model_cues"]), 1)

    @patch("google.genai.Client")
    def test_synthesize_lossless_clause_wav_and_vocal_tilt_tail_leveling(self, mock_client_cls: MagicMock) -> None:
        recorded_payloads = []

        def fake_client_init(api_key: str) -> MagicMock:
            inst = MagicMock()

            def fake_generate(model: str, contents: str, config: object) -> MagicMock:
                recorded_payloads.append((model, contents, config))
                resp = MagicMock()
                part = MagicMock()
                part.inline_data.data = _generate_synthetic_gemini_pcm24k(duration_sec=1.8, tail_drop_db=2.2)
                resp.candidates = [MagicMock(content=MagicMock(parts=[part]))]
                return resp

            inst.models.generate_content.side_effect = fake_generate
            return inst

        mock_client_cls.side_effect = fake_client_init
        pool = GoogleKeyPoolManager(keys=["mock-gemini-key-a"])
        gen = GeminiTTSGenerator(
            key_pool=pool,
            cache_dir=self.tmp_dir,
            enable_phonetic_lexicon=True,
            auto_purge_fallback_cache=False,
        )

        wav_path, meta = gen.synthesize_lossless_clause_wav(
            clause_id="v75_clause_01",
            text="Dont'a Hightower lao qua khe B-gap của Atlanta Falcons tại sân NRG!",
        )
        self.assertTrue(wav_path.is_file())
        info = sf.info(str(wav_path))
        self.assertEqual(info.samplerate, 48000)
        self.assertEqual(info.subtype, "PCM_24")
        self.assertEqual(info.channels, 1)

        self.assertEqual(meta["engine_used"], "gemini_tts")
        self.assertEqual(meta["model"], "models/gemini-2.5-flash-preview-tts")
        self.assertEqual(meta["language_code"], "vi-VN")
        self.assertEqual(meta["pitch_shift_semitones"], 0.0)
        self.assertEqual(meta["pre_baked_atempo"], 1.0)
        self.assertLessEqual(meta["true_peak_dbfs"], -1.45)
        self.assertGreater(meta["leveling"]["tail_lift_db"], 0.0)
        self.assertGreater(
            meta["leveling"]["centroid_after_hz"],
            meta["leveling"]["centroid_before_hz"],
        )
        self.assertEqual(recorded_payloads[0][0], "models/gemini-2.5-flash-preview-tts")
        # RC-TTS-02: Verify SpeechConfig explicitly locks language_code="vi-VN" on lossless WAV path
        cfg_clause = recorded_payloads[0][2]
        self.assertEqual(cfg_clause.speech_config.language_code, "vi-VN")
        self.assertEqual(
            cfg_clause.speech_config.voice_config.prebuilt_voice_config.voice_name,
            "Fenrir",
        )
        # RC-TTS-01 & RC-TTS-04: Verify pure-Vietnamese terminology & apostrophe-clean proper names
        self.assertIn("Donta Hightower", recorded_payloads[0][1])
        self.assertIn("khe chắn trong", recorded_payloads[0][1])
        self.assertIn("cầu trường Houston", recorded_payloads[0][1])
        self.assertNotIn("Hai-tao-ơ", recorded_payloads[0][1])
        self.assertNotIn("Bi-gáp", recorded_payloads[0][1])
        self.assertNotIn("En-A-Gi", recorded_payloads[0][1])

        # Also verify synthesize_cue passes language_code="vi-VN" in SpeechConfig
        mp3_path = gen.synthesize_cue(
            "v75_mp3_cue_01",
            "Ngay cú snap của Center, linebacker Dont'a Hightower tạo cú Strip-Sack!",
        )
        self.assertTrue(mp3_path.is_file())
        cfg_mp3 = recorded_payloads[1][2]
        self.assertEqual(cfg_mp3.speech_config.language_code, "vi-VN")
        self.assertIn("nhịp phát bóng", recorded_payloads[1][1])
        self.assertIn("hậu vệ tuyến hai", recorded_payloads[1][1])
        self.assertIn("cú tước bóng áp sát", recorded_payloads[1][1])
        self.assertNotIn("xnáp", recorded_payloads[1][1].lower())

        # Verify non-Google model_override is rejected
        with self.assertRaises(ValueError):
            gen.synthesize_lossless_clause_wav("v75_bad_model", "Test", model_override="edge-tts-vi")

        # Verify fallback=True is strictly rejected on lossless clause synthesis
        gen_fb = GeminiTTSGenerator(
            key_pool=pool,
            cache_dir=self.tmp_dir,
            allow_fallback=True,
            auto_purge_fallback_cache=False,
        )
        with self.assertRaises(RuntimeError):
            gen_fb.synthesize_lossless_clause_wav("v75_clause_bad", "Test text")


class TestExpandedNFLPhoneticLexicon(unittest.TestCase):
    """(b) Verifies Phase 17 Pure-Vietnamese NFL broadcast lexicon (0 Franken-phonetics, 0 soccer calques)."""

    FORBIDDEN_FRANKEN_SUBSTRINGS = (
        "xnáp",
        "Xnáp",
        "tao ơ",
        "tao-ơ",
        "Hai-tao-ơ",
        "Đôn-tây",
        "lai-bách-cơ",
        "Lai-bách-cơ",
        "Bi-gáp",
        "bi-gáp",
        "Ây-gáp",
        "ây-gáp",
        "Xi-gáp",
        "En-A-Gi",
        "phăm-bồ",
        "Phăm-bồ",
        "Qua-tơ-bách",
        "qua-tơ-bách",
        "Xen-tơ",
        "xen-tơ",
        "Rai Tắc-cồ",
        "Rai Gác",
        "Xờ-tríp",
    )

    def test_zero_franken_phonetics_and_zero_soccer_calques(self) -> None:
        # 1. Zero forbidden Franken-spellings anywhere in NFL_VIETNAMESE_PHONETIC_LEXICON values
        for k, val in NFL_VIETNAMESE_PHONETIC_LEXICON.items():
            for bad in self.FORBIDDEN_FRANKEN_SUBSTRINGS:
                self.assertNotIn(
                    bad,
                    val,
                    f"Forbidden Franken-phonetic '{bad}' still present in lexicon entry '{k}' -> '{val}'",
                )

        # 2. Zero soccer calques per NFLVietnameseGlossaryGuard across all lexicon values
        guard = NFLVietnameseGlossaryGuard()
        for k, val in NFL_VIETNAMESE_PHONETIC_LEXICON.items():
            violations = guard.scan_text(val, cue_id=f"lexicon::{k}")
            self.assertEqual(
                violations,
                [],
                f"Lexicon value for '{k}' -> '{val}' violated NFLVietnameseGlossaryGuard: {violations}",
            )

    def test_all_required_nfl_phonetic_mappings(self) -> None:
        required_pairs = {
            "Dont'a Hightower": "Donta Hightower",
            "Tom Brady": "Tom Brady",
            "Matt Ryan": "Matt Ryan",
            "Julian Edelman": "Julian Edelman",
            "James White": "James White",
            "Atlanta Falcons": "Atlanta Falcons",
            "New England Patriots": "New England Patriots",
            "NRG Stadium": "cầu trường Houston",
            "sân NRG": "cầu trường Houston",
            "NRG": "cầu trường Houston",
            "B-gap": "khe chắn trong",
            "b-gap": "khe chắn trong",
            "A-gap": "khe chắn giữa",
            "Linebacker": "Hậu vệ tuyến hai",
            "linebacker": "hậu vệ tuyến hai",
            "Quarterback": "Nhạc trưởng tấn công",
            "quarterback": "nhạc trưởng tấn công",
            "Center": "Trung phong",
            "center": "trung phong",
            "Right Tackle": "Chắn biên phải",
            "right tackle": "chắn biên phải",
            "Right Guard": "Chắn trong phải",
            "right guard": "chắn trong phải",
            "Strip-Sack": "cú tước bóng áp sát",
            "strip-sack": "cú tước bóng áp sát",
            "Fumble": "Pha mất bóng",
            "fumble": "pha mất bóng",
            "Sack": "Pha quật ngã sau vạch bóng",
            "sack": "pha quật ngã sau vạch bóng",
            "Snap": "Nhịp phát bóng",
            "snap": "nhịp phát bóng",
        }
        for term, expected in required_pairs.items():
            self.assertEqual(NFL_VIETNAMESE_PHONETIC_LEXICON.get(term), expected, f"Mismatch for {term}")

        raw_sentence = (
            "Tại sân NRG, linebacker Dont'a Hightower của New England Patriots đâm xuyên khe B-gap "
            "giữa Right Guard và Right Tackle sau cú snap của Center, tạo cú Strip-Sack và pha fumble "
            "trước quarterback Matt Ryan của Atlanta Falcons ở tỷ số 28-3!"
        )
        normalized = normalize_nfl_phonetics(raw_sentence)
        for expected_tok in (
            "cầu trường Houston",
            "hậu vệ tuyến hai",
            "Donta Hightower",
            "New England Patriots",
            "khe chắn trong",
            "Chắn trong phải",
            "Chắn biên phải",
            "nhịp phát bóng",
            "Trung phong",
            "cú tước bóng áp sát",
            "pha mất bóng",
            "nhạc trưởng tấn công",
            "Matt Ryan",
            "Atlanta Falcons",
            "hai mươi tám - ba",
        ):
            self.assertIn(expected_tok, normalized)
        for bad_tok in self.FORBIDDEN_FRANKEN_SUBSTRINGS:
            self.assertNotIn(bad_tok, normalized)

        guard_violations = NFLVietnameseGlossaryGuard().scan_text(normalized, cue_id="normalized_probe")
        self.assertEqual(guard_violations, [], f"Glossary guard failed: {guard_violations}")


class TestUnevenFix03LinearLoudnorm(unittest.TestCase):
    """(c) Verifies Pass-1/Pass-2 TP=-1.5 + pre-alimiter guarantees normalization_type == 'linear'."""

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="p16_loudnorm_", dir=str(TEST_TMP_ROOT)))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_short_loudnorm_stays_strictly_linear_in_both_tools(self) -> None:
        # Source audit: neither tool may contain the old TP=-1.8 Pass-2 mismatch
        src_remotion = inspect.getsource(encode_two_pass_linear_loudnorm_aac)
        src_shorts = inspect.getsource(VerticalShortTeaserGenerator._encode_two_pass_linear_loudnorm_aac)
        self.assertNotIn("TP=-1.8", src_remotion)
        self.assertNotIn("TP=-1.8", src_shorts)
        self.assertIn("limit=0.841", src_remotion)
        self.assertIn("limit=0.841", src_shorts)

        # Live FFmpeg verification on a high-crest-factor mix (quiet speech bed + -0.6 dBFS impact transient)
        sr = 48000
        dur = 5.0
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        bed = 0.075 * np.sin(2.0 * np.pi * 240.0 * t) * (0.55 + 0.45 * np.sin(2.0 * np.pi * 2.2 * t))
        bed[sr * 2 : sr * 2 + 600] += 0.85 * np.sin(2.0 * np.pi * 880.0 * np.arange(600) / sr)
        stereo = np.column_stack([bed, bed * 0.97]).astype(np.float32)

        raw_wav = self.tmp_dir / "dynamic_raw_mix.wav"
        sf.write(str(raw_wav), stereo, sr, subtype="PCM_16")

        aac_remotion = self.tmp_dir / "remotion_master.aac"
        p2_remotion = encode_two_pass_linear_loudnorm_aac(
            raw_mix_wav=raw_wav,
            master_aac=aac_remotion,
            duration_sec=dur,
            target_lufs=-15.5,
            target_tp=-1.5,
        )
        self.assertEqual(p2_remotion.get("normalization_type"), "linear")
        self.assertLessEqual(float(p2_remotion.get("output_tp", 0.0)), -1.45)

        shorts_gen = VerticalShortTeaserGenerator(project_root=Path(r"D:\NFL AI"))
        aac_shorts = self.tmp_dir / "shorts_master.aac"
        p2_shorts = shorts_gen._encode_two_pass_linear_loudnorm_aac(
            raw_mix_path=raw_wav,
            master_audio_path=aac_shorts,
            duration_sec=dur,
            target_lufs=-15.5,
            target_tp=-1.5,
        )
        self.assertEqual(p2_shorts.get("normalization_type"), "linear")
        self.assertLessEqual(float(p2_shorts.get("output_tp", 0.0)), -1.45)


class TestUnevenFix04VideoComposerCeiling(unittest.TestCase):
    """(d) Verifies video_composer.py mux_master_audio_video no longer clamps audio at -4.44 dBFS (limit=0.60)."""

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="p16_vcomposer_", dir=str(TEST_TMP_ROOT)))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_mux_master_audio_video_preserves_speech_peaks_above_minus_3dbfs(self) -> None:
        mux_src = inspect.getsource(LosslessVideoAssembler.mux_master_audio_video)
        self.assertNotIn("limit=0.60", mux_src)
        self.assertIn("limit=0.841", mux_src)

        vid_path = self.tmp_dir / "silent_2s.mp4"
        aud_path = self.tmp_dir / "speech_peak_minus2db.wav"
        out_mp4 = self.tmp_dir / "muxed_master.mp4"

        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=black:s=640x360:r=30:d=2.0",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(vid_path),
            ],
            check=True,
        )

        # -2.0 dBFS sine wave (amplitude 0.7943): previously crushed to -4.44 dBFS by limit=0.60!
        sr = 48000
        t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        amp = float(10.0 ** (-2.0 / 20.0))
        sig = (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        sf.write(str(aud_path), np.column_stack([sig, sig]), sr, subtype="PCM_16")

        assembler = LosslessVideoAssembler(cache_dir=self.tmp_dir, output_dir=self.tmp_dir)
        assembler.mux_master_audio_video(
            video_path=vid_path,
            audio_path=aud_path,
            output_master_path=out_mp4,
            expected_duration_sec=2.0,
            tolerance_sec=0.15,
        )

        dec = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(out_mp4), "-f", "f32le", "-ar", "48000", "-ac", "2", "pipe:1"],
            capture_output=True,
            check=True,
        )
        muxed_pcm = np.frombuffer(dec.stdout, dtype=np.float32)
        peak_dbfs = 20.0 * float(np.log10(max(float(np.max(np.abs(muxed_pcm))), 1e-9)))
        self.assertGreater(peak_dbfs, -2.8, f"Speech peak was unexpectedly clamped to {peak_dbfs:.2f} dBFS!")
        self.assertLessEqual(peak_dbfs, -1.2)


class TestUnevenFixesAudioStitching(unittest.TestCase):
    """(e) Verifies phantom-center [0:a], [2:a] SFX sidechain ducking, BGM hole trim, and J/L pause caps."""

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="p16_stitcher_", dir=str(TEST_TMP_ROOT)))
        self.stitcher = AudioStitcher(work_dir=self.tmp_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_phantom_center_narrator_and_sfx_sidechain_ducking(self) -> None:
        mix_src = inspect.getsource(AudioStitcher.mix_3track_broadcast)
        self.assertNotIn("adelay=12|12", mix_src)
        self.assertNotIn("-0.30*c1", mix_src)
        self.assertIn("voice_duck_sfx", mix_src)

        sr = 48000
        dur = 5.0
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)

        # 1. Verify isolated voice through mix_3track_broadcast stays 100% phantom center (L == R)
        voice_only = np.zeros(n, dtype=np.float32)
        active = slice(int(0.5 * sr), int(2.5 * sr))
        voice_only[active] = 0.35 * np.sin(2.0 * np.pi * 320.0 * t[active])
        voice_wav = self.tmp_dir / "voice_mono.wav"
        silent_stereo_wav = self.tmp_dir / "silent_stereo.wav"
        sf.write(str(voice_wav), voice_only, sr, subtype="PCM_16")
        sf.write(str(silent_stereo_wav), np.zeros((n, 2), dtype=np.float32), sr, subtype="PCM_16")

        isolated_mix = self.tmp_dir / "isolated_voice_mix.mp3"
        self.stitcher.mix_3track_broadcast(
            voice_track=voice_wav,
            bgm_track=silent_stereo_wav,
            sfx_track=silent_stereo_wav,
            output_path=isolated_mix,
            trim_bgm_loop_holes=False,
        )
        iso_pcm, _ = sf.read(str(isolated_mix), dtype="float32")
        max_lr_diff = float(np.max(np.abs(iso_pcm[:, 0] - iso_pcm[:, 1])))
        self.assertLess(max_lr_diff, 1e-3, f"Expected phantom-center L == R on isolated voice, got diff={max_lr_diff}")

        # 2. Verify [2:a] SFX sidechain ducking during active speech + Blumlein L != R width
        # Voice speaks 0.6s..2.2s (1000 Hz); silent 3.2s..4.6s while stereo broadband SFX roars continuously
        voice_1k = np.zeros(n, dtype=np.float32)
        sp_slice = slice(int(0.6 * sr), int(2.2 * sr))
        voice_1k[sp_slice] = 0.42 * np.sin(2.0 * np.pi * 1000.0 * t[sp_slice])
        voice_1k_wav = self.tmp_dir / "voice_1k.wav"
        sf.write(str(voice_1k_wav), voice_1k, sr, subtype="PCM_16")

        # Decorrelated low-band stadium rumble SFX (130 Hz L / 145 Hz R) so we can measure SFX band cleanly
        sfx_l = 0.55 * np.sin(2.0 * np.pi * 130.0 * t)
        sfx_r = 0.55 * np.sin(2.0 * np.pi * 145.0 * t + 0.7)
        sfx_wav = self.tmp_dir / "stadium_sfx.wav"
        sf.write(str(sfx_wav), np.column_stack([sfx_l, sfx_r]).astype(np.float32), sr, subtype="PCM_16")

        full_mix = self.tmp_dir / "full_ducked_mix.mp3"
        self.stitcher.mix_3track_broadcast(
            voice_track=voice_1k_wav,
            bgm_track=silent_stereo_wav,
            sfx_track=sfx_wav,
            output_path=full_mix,
            trim_bgm_loop_holes=False,
        )
        mix_pcm, _ = sf.read(str(full_mix), dtype="float32")
        # Full mix with Blumlein SFX must have true stereo separation (L != R)
        self.assertGreater(float(np.max(np.abs(mix_pcm[:, 0] - mix_pcm[:, 1]))), 0.02)

        # Measure low-band (< 300 Hz, pure SFX) RMS during speech (1.0..2.0s) vs Golden Breath silence (3.5..4.5s)
        from scipy import signal as sp_signal

        sos_lp = sp_signal.butter(4, 260.0 / (sr * 0.5), btype="low", output="sos")
        sfx_band = sp_signal.sosfiltfilt(sos_lp, np.mean(mix_pcm, axis=1))
        rms_during_speech = float(np.sqrt(np.mean(sfx_band[int(1.0 * sr) : int(2.0 * sr)] ** 2) + 1e-12))
        rms_during_breath = float(np.sqrt(np.mean(sfx_band[int(3.5 * sr) : int(4.5 * sr)] ** 2) + 1e-12))
        ducking_db = 20.0 * float(np.log10(rms_during_breath / max(rms_during_speech, 1e-9)))
        self.assertGreater(
            ducking_db,
            6.0,
            f"Expected >= 6 dB speech-triggered SFX ducking, measured {ducking_db:.2f} dB",
        )

    def test_bgm_fadeout_hole_trimmed_before_looping(self) -> None:
        sr = 48000
        # 4.2s BGM: 2.6s musical tone (-16 dBFS) followed by 1.6s -50 dBFS dead fadeout hole
        t_active = np.linspace(0.0, 2.6, int(sr * 2.6), endpoint=False, dtype=np.float32)
        tone = 0.16 * np.sin(2.0 * np.pi * 220.0 * t_active)
        hole = np.full(int(sr * 1.6), 10.0 ** (-50.0 / 20.0), dtype=np.float32)
        bgm_arr = np.concatenate([tone, hole])
        bgm_with_hole = self.tmp_dir / "bgm_with_fadeout_hole.wav"
        sf.write(str(bgm_with_hole), np.column_stack([bgm_arr, bgm_arr]), sr, subtype="PCM_16")

        loop_safe_path, temp_created = self.stitcher.prepare_loop_safe_bgm(bgm_with_hole, effective_dur=10.0)
        try:
            self.assertIsNotNone(temp_created)
            trimmed_dur = self.stitcher.get_duration(loop_safe_path)
            self.assertGreaterEqual(trimmed_dur, 2.4)
            self.assertLessEqual(trimmed_dur, 2.85, f"Expected 1.6s -50dBFS hole trimmed, got {trimmed_dur:.2f}s")
        finally:
            if temp_created and temp_created.is_file():
                temp_created.unlink(missing_ok=True)

    def test_max_allowable_pause_cap_and_jl_offsets_lookup(self) -> None:
        jl_doc = self.stitcher.load_jl_cut_offsets()
        self.assertIsInstance(jl_doc, dict)
        if jl_doc.get("cues"):
            first_cid = next(iter(jl_doc["cues"].keys()))
            timing = self.stitcher.get_cue_jl_timing(first_cid)
            self.assertIn("is_golden_breath", timing)
            self.assertIn("j_cut_prelap_sec", timing)

        # Create a 2.0s spoken cue placed in a 5.0s target slot:
        # - Default fixed-slot mode preserves 5.0s total duration
        # - enforce_max_pause=True caps non-Golden-Breath padding <= MAX_ALLOWABLE_PAUSE_SEC (1.00s)
        sr = 48000
        t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        cue_wav = self.tmp_dir / "short_2s_cue.wav"
        sf.write(str(cue_wav), 0.25 * np.sin(2.0 * np.pi * 330.0 * t), sr, subtype="PCM_16")

        parts_capped = self.stitcher.align_scene_cue(
            "custom_non_golden_cue",
            cue_wav,
            target_duration=5.0,
            enforce_max_pause=True,
        )
        total_capped_dur = sum(self.stitcher.get_duration(p) for p in parts_capped)
        self.assertLessEqual(total_capped_dur, 2.0 + self.stitcher.MAX_ALLOWABLE_PAUSE_SEC + 0.12)


if __name__ == "__main__":
    unittest.main()
