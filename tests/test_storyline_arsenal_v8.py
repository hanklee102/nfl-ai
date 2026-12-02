"""Unit & Integration Test Suite for Phase 15 Storyline & Documentary Research V8 Arsenal.

Verifies:
1. All 11 Phase 15 Storyline OSS packages & ``verify_storyline_oss_arsenal()`` under strict
   D:\\ containment (0 bytes written to C:\\) and Pure-Gemini model configuration.
2. ``NFLVietnameseGlossaryGuard`` (Pydantic v2 + Instructor + PydanticAI): blocks 42+ soccer
   calques & #81 Amendola jersey errors, and certifies 0/198 violations on the live script.
3. ``TemporalCausalStoryGraph`` (Graphiti bi-temporal entities + LightRAG + NetworkX DAG):
   tracks 46->93 defensive snap attrition and Tevin Coleman's Q4 9:00 ankle injury domino
   with strict ``pre_game`` / ``in_game`` / ``post_game`` anti-spoiler clock gating.
4. ``DocumentaryQuoteAndResearchEngine`` (Crawl4AI + Stanford STORM + GPT-Researcher +
   verified NFL Films Mic'd Up quote corpus ``sb51_verified_quotes.json``).
5. ``WritersRoomStateGraph`` (LangGraph cyclic 4-role state machine + DSPy Signature +
   MetaGPT SOP plan): critiques & scrubs injected soccer calques automatically.
6. ``narrative_engine.py`` & ``nfl_pbp_intelligence.py`` V8 remediations:
   - 0/198 soccer calques
   - #23 Robert Alford, #80 Danny Amendola, #97 Grady Jarrett (3.0 sacks), #98 Trey Flowers (2.5 sacks)
   - Act 6 OT ``in_game`` anti-spoiler fix
   - Ch8 Drive 18 Tevin Coleman Q4 9:00 injury domino (zero phantom Bosher punt)
   - Ch9–12 scorebug/telemetry phase-shift alignment (zero premature TD / 34-28 spoilers)
   - 3-voice casting (``Fenrir`` / ``Charon`` / ``Puck``) & all 5 BGM moods (< 50% max share)
   - ``build_super_bowl_li_script()`` runtime < 0.5s
"""

from __future__ import annotations

from collections import Counter
import gc
import json
import os
from pathlib import Path
import sys
import time
import unittest

from pydantic import ValidationError

WORKSPACE_ROOT = Path(r"D:\NFL AI")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.narrative_engine import (
    NFLDocumentaryNarrativeEngine,
    SUPER_BOWL_LI_PLAYERS_PROGRESSIVE,
    get_progressive_player_telemetry,
)
from src.nfl_pbp_intelligence import (
    build_dramatic_leverage_curve,
    get_cue_pbp_context,
    get_drive18_coleman_injury_context,
)
from src.storyline_arsenal_v8 import (
    CAUSAL_GRAPH_CACHE_PATH,
    DEFAULT_GEMINI_CRITIC_MODEL,
    DEFAULT_GEMINI_FLASH_MODEL,
    DEFAULT_GEMINI_WRITER_MODEL,
    VERIFIED_QUOTES_PATH,
    DocumentaryQuoteAndResearchEngine,
    NFLVietnameseGlossaryGuard,
    TemporalCausalStoryGraph,
    ValidatedSceneNarration,
    WritersRoomStateGraph,
    bind_metagpt_writers_room_sop,
    build_dspy_cue_signature,
    verify_storyline_oss_arsenal,
)


class TestStorylineOSSArsenalIntegration(unittest.TestCase):
    """Verifies real OSS bindings, Pure-Gemini config, and strict D:\\ containment."""

    @classmethod
    def tearDownClass(cls) -> None:
        gc.collect()

    def test_verify_storyline_oss_arsenal_end_to_end(self) -> None:
        report = verify_storyline_oss_arsenal()
        serialized = json.dumps(report, ensure_ascii=False)
        self.assertTrue(len(serialized) > 200)
        self.assertTrue(report["all_passed"], f"OSS arsenal check failed: {report}")
        self.assertGreaterEqual(report["pydantic_glossary_rules"], 42)
        self.assertTrue(report["pydantic_ai_agent_ready"])
        self.assertGreaterEqual(report["graphiti_episodes"], 12)
        self.assertGreaterEqual(report["graphiti_bitemporal_edges"], 10)
        self.assertEqual(report["lightrag"]["query_mode"], "hybrid")
        self.assertTrue(str(report["lightrag"]["working_dir"]).upper().startswith("D:"))
        self.assertGreaterEqual(report["research_stack"]["verified_quotes_loaded"], 8)
        self.assertEqual(report["metagpt_sop"]["sop_task_count"], 4)
        self.assertTrue(report["langgraph_sample_approved"])
        self.assertGreaterEqual(report["langgraph_sample_revisions"], 1)

    def test_pure_gemini_models_and_d_drive_containment(self) -> None:
        for model_name in (
            DEFAULT_GEMINI_WRITER_MODEL,
            DEFAULT_GEMINI_CRITIC_MODEL,
            DEFAULT_GEMINI_FLASH_MODEL,
        ):
            self.assertTrue(model_name.startswith("gemini-"), model_name)
            self.assertNotIn("claude", model_name.lower())
            self.assertNotIn("gpt-", model_name.lower())

        for env_key in ("TEMP", "TMP", "TMPDIR", "HF_HOME", "TORCH_HOME", "NFLREADPY_CACHE_DIR"):
            val = os.environ.get(env_key, "")
            self.assertTrue(val.upper().startswith("D:"), f"{env_key}={val} leaked outside D:\\")


class TestNFLVietnameseGlossaryGuard(unittest.TestCase):
    """Verifies deterministic soccer-calque blocking, sanitization, and Pydantic/Instructor schemas."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.guard = NFLVietnameseGlossaryGuard()
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = cls.engine.build_super_bowl_li_script()

    def test_blocks_and_sanitizes_soccer_calques_and_amendola_jersey(self) -> None:
        contaminated = (
            "Trung vệ Dont'a Hightower phối hợp cùng tiền vệ phòng ngự Trey Flowers chặn đứng "
            "hậu vệ cánh Devonta Freeman trước vùng cấm địa, giữ sạch lưới khung thành và giúp "
            "tiền đạo số tám mươi mốt Danny Amendola ghi bàn thắng vàng sau cú đá phạt."
        )
        violations = self.guard.scan_text(contaminated, cue_id="test_cue")
        self.assertGreaterEqual(len(violations), 8)

        cleaned = self.guard.sanitize_text(contaminated, cue_id="test_cue")
        residual = self.guard.scan_text(cleaned, cue_id="test_cue")
        self.assertEqual(residual, [], f"Residual calques after sanitize_text: {residual} in '{cleaned}'")
        self.assertIn("số tám mươi Danny Amendola", cleaned)
        self.assertNotIn("trung vệ", cleaned.lower())
        self.assertNotIn("vùng cấm địa", cleaned.lower())
        self.assertNotIn("bàn thắng vàng", cleaned.lower())

    def test_pydantic_field_validator_and_instructor_schema(self) -> None:
        # Bad input with soccer calques must raise Pydantic ValidationError
        bad_words = " ".join(["Trung vệ Dont'a Hightower bảo vệ khung thành"] + ["trên mặt cỏ"] * 17) + "."
        with self.assertRaises(ValidationError):
            ValidatedSceneNarration(
                cue_id="act2_ch03_cue001",
                narration_text=bad_words,
                speaker="Fenrir",
                bgm_mood="suspense",
            )

        # Authentic Vietnamese NFL input (58-64 words) must validate cleanly
        valid_text = (
            "Linebacker thủ lĩnh số năm mươi tư Dont'a Hightower bùng nổ lao thẳng qua rìa phải tuyến "
            "cản phá của Atlanta Falcons trên mặt cỏ sân NRG. Bằng cú chém tay chuẩn xác vào cổ tay "
            "quarterback Matt Ryan tại vạch ba mươi sáu yard, Hightower tạo nên pha strip-sack lịch sử "
            "xoay chuyển hoàn toàn cục diện trận chung kết Super Bowl."
        )
        validated = ValidatedSceneNarration(
            cue_id="act5_ch09_cue004",
            act_index=5,
            chapter_index=9,
            narration_text=valid_text,
            speaker="Fenrir",
            bgm_mood="climax",
        )
        self.assertEqual(validated.speaker, "Fenrir")
        bundle = self.guard.build_instructor_schema_bundle()
        self.assertEqual(bundle["response_model"], "ValidatedSceneNarration")

    def test_live_198_cue_script_has_zero_glossary_violations(self) -> None:
        report = self.guard.audit_script(self.script.scenes, enforce_word_envelope=True, raise_on_violation=False)
        self.assertEqual(report.checked_cues, 198)
        self.assertEqual(report.violation_count, 0, f"Violations: {report.violations}")
        self.assertEqual(report.amendola_jersey_errors, [])
        self.assertEqual(report.spoiler_errors, [])
        self.assertTrue(report.passed)


class TestTemporalCausalStoryGraph(unittest.TestCase):
    """Verifies bi-temporal causal seed->payoff graph and anti-spoiler clock gating."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.causal = TemporalCausalStoryGraph(persist_cache=True)

    def test_causal_dag_and_coleman_to_strip_sack_chain(self) -> None:
        self.assertTrue(CAUSAL_GRAPH_CACHE_PATH.is_file())
        chain = self.causal.trace_seed_to_payoff_chain("payoff_white_ot_walkoff_93_snaps")
        chain_ids = [n.node_id for n in chain]
        self.assertIn("seed_empty_5wide_snap_attrition", chain_ids)
        self.assertIn("climax_edelman_miracle_and_28_28_tie", chain_ids)
        self.assertIn("payoff_white_ot_walkoff_93_snaps", chain_ids)

        strip_chain = self.causal.trace_seed_to_payoff_chain("climax_hightower_54_bgap_strip_sack")
        strip_ids = [n.node_id for n in strip_chain]
        self.assertIn("domino_coleman_q4_900_ankle_injury", strip_ids)
        self.assertIn("climax_hightower_54_bgap_strip_sack", strip_ids)
        self.assertLess(
            strip_ids.index("domino_coleman_q4_900_ankle_injury"),
            strip_ids.index("climax_hightower_54_bgap_strip_sack"),
        )

    def test_strict_bi_temporal_anti_spoiler_gating(self) -> None:
        # Pre-game cue004 must never leak in-game turnovers or overtime walk-off
        ctx_pre = self.causal.query_active_causal_context(
            clock_str="Q1 15:00", act_index=1, telemetry_phase="pre_game", cue_id="act1_ch01_cue004"
        )
        for forbidden in (
            "event_alford_82yd_pick_six_zero_rest",
            "climax_hightower_54_bgap_strip_sack",
            "payoff_white_ot_walkoff_93_snaps",
        ):
            self.assertNotIn(forbidden, ctx_pre["active_node_ids"])

        # At Q4 9:00 (Coleman injury, 3060s elapsed), Coleman injury is active, but Q4 8:31 strip-sack is NOT yet active!
        ctx_q4_900 = self.causal.query_active_causal_context(
            clock_str="Q4 9:00", act_index=4, telemetry_phase="in_game", cue_id="act4_ch08_cue009"
        )
        self.assertIn("domino_coleman_q4_900_ankle_injury", ctx_q4_900["active_node_ids"])
        self.assertNotIn("climax_hightower_54_bgap_strip_sack", ctx_q4_900["active_node_ids"])
        self.assertNotIn("climax_edelman_miracle_and_28_28_tie", ctx_q4_900["active_node_ids"])
        self.assertNotIn("payoff_white_ot_walkoff_93_snaps", ctx_q4_900["active_node_ids"])

        # At Post-Game Act 7, full 93-snap fatigue & post-game legacy unlock
        ctx_post = self.causal.query_active_causal_context(
            clock_str="FINAL", act_index=7, telemetry_phase="post_game", cue_id="act7_ch13_cue001"
        )
        self.assertEqual(ctx_post["cumulative_falcons_def_snaps"], 93)
        self.assertIn("payoff_white_ot_walkoff_93_snaps", ctx_post["active_node_ids"])


class TestDocumentaryQuoteAndWritersRoom(unittest.TestCase):
    """Verifies NFL Films quote grounding and LangGraph cyclic 4-role writers' room."""

    def test_verified_quotes_corpus_and_anti_spoiler_filtering(self) -> None:
        self.assertTrue(VERIFIED_QUOTES_PATH.is_file())
        engine = DocumentaryQuoteAndResearchEngine()
        self.assertGreaterEqual(len(engine.quotes), 8)

        # In-game Q2 2:15 allows Taylor Gabriel 'It's Tom Brady, though', blocks Shanahan post-game presser
        q2_quotes = engine.get_quotes_for_cue(
            "act2_ch04_cue017", clock_str="Q2 2:15", act_index=2, telemetry_phase="in_game"
        )
        self.assertTrue(any("Brady" in q["english_verbatim"] for q in q2_quotes))

        premature_post = engine.search_verified_quotes("Shanahan blew", allow_post_game=False)
        self.assertEqual(premature_post, [])
        unlocked_post = engine.search_verified_quotes("Shanahan blew", allow_post_game=True)
        self.assertGreaterEqual(len(unlocked_post), 1)

    def test_langgraph_writers_room_cyclic_revision_and_metagpt_dspy(self) -> None:
        room = WritersRoomStateGraph()
        dirty_state = {
            "cue_id": "act5_ch09_cue004",
            "act_index": 5,
            "chapter_index": 9,
            "visual_type": "telestrator",
            "title": "The Strip-Sack",
            "clock": "Q4 8:31",
            "score": "NE 12 - ATL 28",
            "telemetry_phase": "in_game",
            "wpa_delta": 0.14,
            "narration_text": (
                "Trung vệ Dont'a Hightower lao qua vùng cấm địa quật ngã Matt Ryan trước khung thành, "
                "mở đường cho tiền đạo số tám mươi mốt Danny Amendola ghi điểm rút ngắn tỷ số."
            ),
        }
        out = room.invoke_cue(dirty_state)
        self.assertTrue(out["approved"])
        self.assertEqual(out["violations"], [])
        self.assertEqual(out["revision_count"], 1)
        self.assertIn("số tám mươi Danny Amendola", out["narration_text"])

        sig_cls = build_dspy_cue_signature()
        self.assertIn("vietnamese_narration", sig_cls.model_fields)
        sop = bind_metagpt_writers_room_sop()
        self.assertEqual(sop["sop_task_count"], 4)


class TestV8NarrativeAndPBPRemediations(unittest.TestCase):
    """Verifies all script, roster, Ch8 Coleman injury, Ch9-12 scorebug, voice, and BGM upgrades."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = NFLDocumentaryNarrativeEngine()
        t0 = time.perf_counter()
        cls.script = cls.engine.build_super_bowl_li_script()
        cls.build_elapsed_sec = time.perf_counter() - t0
        cls.mv_script = cls.engine.build_v8_writers_room_script()
        cls.cue_map = {c.cue_id: c for c in cls.script.scenes}

    def test_script_build_speed_under_half_second(self) -> None:
        self.assertLess(
            self.build_elapsed_sec,
            0.5,
            f"build_super_bowl_li_script() took {self.build_elapsed_sec:.3f}s (>= 0.5s ceiling)",
        )
        self.assertEqual(len(self.script.scenes), 198)

    def test_player_jerseys_records_and_act6_anti_spoiler_gate(self) -> None:
        self.assertEqual(SUPER_BOWL_LI_PLAYERS_PROGRESSIVE["robert_alford"]["jersey"], "23")
        self.assertEqual(SUPER_BOWL_LI_PLAYERS_PROGRESSIVE["danny_amendola"]["jersey"], "80")
        self.assertEqual(SUPER_BOWL_LI_PLAYERS_PROGRESSIVE["grady_jarrett"]["jersey"], "97")
        self.assertIn("TIED", SUPER_BOWL_LI_PLAYERS_PROGRESSIVE["grady_jarrett"]["post_game"]["sub_badge"])
        self.assertNotIn("TIED", SUPER_BOWL_LI_PLAYERS_PROGRESSIVE["trey_flowers"]["post_game"]["sub_badge"])
        self.assertIn("3RD NFL SEASON", SUPER_BOWL_LI_PLAYERS_PROGRESSIVE["james_white"]["pre_game"]["key_metrics"])

        # Act 6 (Overtime in progress) MUST resolve to in_game, never leaking post_game 34-28 / 466 YDS
        act6_brady = get_progressive_player_telemetry("tom_brady", stage="auto", act_index=6)
        self.assertEqual(act6_brady["stage"], "in_game")
        self.assertNotIn("466", act6_brady["headline_stat"])
        act7_brady = get_progressive_player_telemetry("tom_brady", stage="auto", act_index=7)
        self.assertEqual(act7_brady["stage"], "post_game")
        self.assertIn("466", act7_brady["headline_stat"])

    def test_ch8_drive18_coleman_injury_replaces_phantom_punt_drive(self) -> None:
        ch8_cues = [c for c in self.script.scenes if c.chapter_index == 8]
        self.assertEqual(len(ch8_cues), 17)
        ch8_text = " ".join(c.narration_text.lower() for c in ch8_cues)
        self.assertNotIn("bosher", ch8_text, "Phantom Matt Bosher punt must be eliminated from Chapter 8")
        self.assertIn("tevin coleman", ch8_text)
        self.assertIn("cổ chân", ch8_text)
        self.assertIn("devonta freeman", ch8_text)

        # Verify PBP ground-truth alignment on Coleman injury play (Play ID 3365, Q4 9:00)
        pbp_c009 = get_cue_pbp_context("act4_ch08_cue009")
        self.assertEqual(int(pbp_c009["play_id"]), 3365)
        self.assertEqual(pbp_c009["primary_actor"], "T.Coleman")
        self.assertEqual(pbp_c009["primary_jersey"], "26")

        d18 = get_drive18_coleman_injury_context()
        self.assertEqual(d18["coleman_injury_play_id"], 3365)
        self.assertEqual(d18["strip_sack_play_id"], 3386)

        curve = build_dramatic_leverage_curve(top_k=10)
        self.assertGreaterEqual(curve["total_plays"], 170)
        self.assertEqual(len(curve["top_wpa_leverage_spikes"]), 10)

    def test_ch9_to_ch12_zero_scorebug_phase_shift_spoilers(self) -> None:
        # Ch9: Amendola TD (18-28) narrated on cue008; White 2PT (20-28) narrated on cue009
        self.assertEqual(self.cue_map["act5_ch09_cue007"].telemetry["score"], "NE 12 - ATL 28")
        self.assertIn("mitchell", self.cue_map["act5_ch09_cue007"].narration_text.lower())
        self.assertEqual(self.cue_map["act5_ch09_cue008"].telemetry["score"], "NE 18 - ATL 28")
        self.assertIn("amendola", self.cue_map["act5_ch09_cue008"].narration_text.lower())
        self.assertEqual(self.cue_map["act5_ch09_cue009"].telemetry["score"], "NE 20 - ATL 28")
        self.assertIn("direct snap", self.cue_map["act5_ch09_cue009"].narration_text.lower())

        # Ch11: White 1-yd TD (26-28) narrated on cue009; Amendola 2PT (28-28) narrated on cue011
        self.assertEqual(self.cue_map["act5_ch11_cue008"].telemetry["score"], "NE 20 - ATL 28")
        self.assertEqual(self.cue_map["act5_ch11_cue009"].telemetry["score"], "NE 26 - ATL 28")
        self.assertIn("hai mươi sáu", self.cue_map["act5_ch11_cue009"].narration_text.lower())
        self.assertEqual(self.cue_map["act5_ch11_cue010"].telemetry["score"], "NE 26 - ATL 28")
        self.assertEqual(self.cue_map["act5_ch11_cue011"].telemetry["score"], "NE 28 - ATL 28")
        self.assertIn("hai mươi tám đều", self.cue_map["act5_ch11_cue011"].narration_text.lower())

        # Ch12: cue012 is pre-snap 2nd & Goal at ATL 2 (28-28, non-zero ATL WP, is_touchdown=False); cue013 is walk-off 34-28
        c12 = self.cue_map["act6_ch12_cue012"]
        c13 = self.cue_map["act6_ch12_cue013"]
        self.assertEqual(c12.telemetry["score"], "NE 28 - ATL 28")
        self.assertGreater(c12.telemetry["win_prob"], 0.0)
        self.assertFalse(c12.tactical_meta.get("is_touchdown", False))
        self.assertNotIn("WALK-OFF TOUCHDOWN", str(c12.visual_meta.get("card_title", "")).upper())
        self.assertEqual(c13.telemetry["score"], "NE 34 - ATL 28")
        self.assertIn("ba mươi tư", c13.narration_text.lower())

    def test_three_voice_casting_and_five_bgm_moods_distribution(self) -> None:
        # Default mode preserves legacy Fenrir speaker field while populating voice_role metadata
        default_speakers = Counter(c.speaker for c in self.script.scenes)
        self.assertEqual(default_speakers, Counter({"Fenrir": 198}))
        voice_roles = Counter(c.audio_meta.get("voice_role") for c in self.script.scenes)
        for role in ("Fenrir", "Charon", "Puck"):
            self.assertGreaterEqual(voice_roles[role], 15, f"Insufficient cues for voice_role={role}: {voice_roles}")

        # Multi-voice writers' room script activates Fenrir, Charon, and Puck directly on SceneCue.speaker
        mv_speakers = Counter(c.speaker for c in self.mv_script.scenes)
        self.assertEqual(mv_speakers, voice_roles)

        # All 5 canonical BGM moods active with < 50% max share
        moods = Counter(c.audio_meta.get("bgm_mood") for c in self.script.scenes)
        expected_moods = {"suspense", "despair", "comeback", "climax", "celebration"}
        self.assertEqual(set(moods.keys()), expected_moods)
        for m in expected_moods:
            self.assertGreaterEqual(moods[m], 10, f"Mood {m} under-represented: {moods}")
            self.assertLess(moods[m], 99, f"Mood {m} exceeds 50% share: {moods}")


if __name__ == "__main__":
    unittest.main()
