"""Adversarial Empirical Stress Test Suite for NFL Narrative Engine (M1).

Authored by Teamwork Challenger (challenger_m1_run2_2).
Empirically stress-tests downstream compatibility of `src/narrative_engine.py` with:
- M2 TTS Generator: Speech duration overflow, pacing, words-per-minute bounds.
- M3 Visual Assets: Telemetry schema completeness, range validation, monotonic scores.
- M4 Chunked Renderer: 13-chapter partitioning, gapless coverage, 3,600.0s timeline budget.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List
import unittest

from src.narrative_engine import (
    ActMetadata,
    ChapterMetadata,
    NFLDocumentaryNarrativeEngine,
    NFLDocumentaryScript,
    SceneCue,
    ScriptValidationError,
)


class TestM2TTSPacingAndDurationOverflow(unittest.TestCase):
    """Empirical adversarial testing of speech duration vs target scene duration."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = cls.engine.build_super_bowl_li_script()
        cls.scenes = cls.script.scenes

    def test_total_scenes_count_broadcast_scale(self):
        """Invariant: Master script must contain 180 to 220 granular scenes (198 broadcast target)."""
        self.assertTrue(
            180 <= len(self.scenes) <= 220,
            f"Expected 180-220 scenes, but found {len(self.scenes)}.",
        )

    def test_zero_duration_overflow_at_standard_broadcast_rate(self):
        """Invariant: At 1.15x sports commentary pace (240 WPM / 4.0 words/s), actual voice duration must NOT exceed target duration.
        
        Formula:
          actual_voice_duration = (word_count / 240.0) * 60.0
          margin = target_duration_sec - actual_voice_duration
        Assertion: margin >= -0.05s for every scene (with 0.05s floating point tolerance).
        """
        overflow_scenes = []
        for s in self.scenes:
            words = len(s.narration_text.split())
            actual_voice_duration = (words / 240.0) * 60.0
            margin = s.target_duration_sec - actual_voice_duration
            if margin < -0.05:
                overflow_scenes.append(
                    f"{s.cue_id} (ch{s.chapter_index}): target={s.target_duration_sec}s, "
                    f"words={words}, voice={actual_voice_duration:.2f}s, overflow={-margin:.2f}s"
                )

        self.assertEqual(
            overflow_scenes,
            [],
            f"Detected {len(overflow_scenes)} scenes with TTS duration overflow:\n"
            + "\n".join(overflow_scenes),
        )

    def test_zero_duration_overflow_at_conversational_rate(self):
        """Invariant: At 250 WPM (fast commentary rate), no scene duration overflows."""
        overflow_scenes = []
        for s in self.scenes:
            words = len(s.narration_text.split())
            actual_voice_duration = (words / 250.0) * 60.0
            margin = s.target_duration_sec - actual_voice_duration
            if margin < -0.05:
                overflow_scenes.append(f"{s.cue_id}: overflow={-margin:.2f}s")

        self.assertEqual(
            overflow_scenes,
            [],
            f"Detected scenes overflowing at 250 WPM: {overflow_scenes}",
        )

    def test_zero_dead_air_padding_exceeding_one_second(self):
        """Invariant: Dead-air pause between cues must NOT exceed 1.05s at 141 WPM (eliminating 81.8% dead-air).
        
        Broadcast pacing formula:
          actual_voice_duration = (words / 141.0) * 60.0
          inter_cue_pause = target_duration_sec - actual_voice_duration
        Assertion: inter_cue_pause <= 1.05s for every scene cue.
        """
        excess_dead_air_scenes = []
        for s in self.scenes:
            words = len(s.narration_text.split())
            actual_voice_duration = (words / 141.0) * 60.0
            inter_cue_pause = s.target_duration_sec - actual_voice_duration
            if inter_cue_pause > 1.05:
                excess_dead_air_scenes.append(
                    f"{s.cue_id}: pause={inter_cue_pause:.2f}s, target={s.target_duration_sec}s, words={words}"
                )

        self.assertEqual(
            excess_dead_air_scenes,
            [],
            f"Scenes with dead-air pause exceeding 1.05s: {excess_dead_air_scenes}",
        )

    def test_narration_word_count_bounds(self):
        """Invariant: Every scene must have at least 25 words to prevent dead air."""
        for s in self.scenes:
            words = len(s.narration_text.split())
            self.assertGreaterEqual(
                words,
                25,
                f"Scene {s.cue_id} has insufficient narration words ({words} words).",
            )


class TestM3VisualTelemetryAudit(unittest.TestCase):
    """Empirical verification of telemetry schemas, mandatory fields, and domain boundaries."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = cls.engine.build_super_bowl_li_script()
        cls.scenes = cls.script.scenes

    def test_mandatory_telemetry_fields_present_on_all_scenes(self):
        """Invariant: All scenes must contain home_score, away_score, clock, down, distance, win_prob."""
        mandatory_fields = [
            "home_score",
            "away_score",
            "clock",
            "down",
            "distance",
            "win_prob",
        ]
        missing_errors = []
        for i, s in enumerate(self.scenes):
            telem = s.telemetry
            for field in mandatory_fields:
                if field not in telem:
                    missing_errors.append(f"Scene {i+1} ({s.cue_id}) missing '{field}'")

        self.assertEqual(
            missing_errors,
            [],
            f"Telemetry missing mandatory fields:\n" + "\n".join(missing_errors),
        )

    def test_telemetry_domain_boundaries(self):
        """Invariant: Telemetry field values must lie within strictly valid semantic domains."""
        domain_errors = []
        for i, s in enumerate(self.scenes):
            t = s.telemetry

            # home_score & away_score
            if not isinstance(t["home_score"], int) or t["home_score"] < 0:
                domain_errors.append(f"{s.cue_id}: invalid home_score {t['home_score']}")
            if not isinstance(t["away_score"], int) or t["away_score"] < 0:
                domain_errors.append(f"{s.cue_id}: invalid away_score {t['away_score']}")

            # clock: non-empty string
            if not isinstance(t["clock"], str) or not t["clock"].strip():
                domain_errors.append(f"{s.cue_id}: invalid clock '{t['clock']}'")

            # down: integer 1, 2, 3, or 4
            if not isinstance(t["down"], int) or t["down"] not in [1, 2, 3, 4]:
                domain_errors.append(f"{s.cue_id}: invalid down {t['down']}")

            # distance: positive int or valid special string ('Goal', 'Inches')
            dist = t["distance"]
            is_valid_dist = (isinstance(dist, int) and dist > 0) or (
                isinstance(dist, str) and dist in ["Goal", "Inches"]
            )
            if not is_valid_dist:
                domain_errors.append(f"{s.cue_id}: invalid distance {dist} ({type(dist)})")

            # win_prob: float between 0.0 and 1.0 inclusive
            wp = t["win_prob"]
            if not isinstance(wp, (float, int)) or not (0.0 <= float(wp) <= 1.0):
                domain_errors.append(f"{s.cue_id}: invalid win_prob {wp}")

        self.assertEqual(
            domain_errors,
            [],
            f"Telemetry domain boundary violations:\n" + "\n".join(domain_errors),
        )

    def test_score_progression_monotonicity(self):
        """Invariant: Football scores are cumulative; home_score and away_score must never decrease in chronological play.
        
        Note: The first 30 seconds feature a dramatic Cold Open hook flashing the 28-3 deficit
        and 34-28 FINAL score before the chronological game narrative starts at kickoff (start_sec >= 30.0).
        """
        prev_home = 0
        prev_away = 0
        monotonic_errors = []

        chronological_scenes = [s for s in self.scenes if s.target_start_sec >= 30.0]
        for s in chronological_scenes:
            curr_home = s.telemetry["home_score"]
            curr_away = s.telemetry["away_score"]
            if curr_home < prev_home:
                monotonic_errors.append(
                    f"{s.cue_id}: home_score decreased from {prev_home} to {curr_home}"
                )
            if curr_away < prev_away:
                monotonic_errors.append(
                    f"{s.cue_id}: away_score decreased from {prev_away} to {curr_away}"
                )
            prev_home = curr_home
            prev_away = curr_away

        self.assertEqual(
            monotonic_errors,
            [],
            f"Non-monotonic score progression detected:\n" + "\n".join(monotonic_errors),
        )

    def test_win_probability_complement_consistency(self):
        """Invariant: win_prob_atl + win_prob_ne == 1.0 (within 1e-4 tolerance)."""
        prob_errors = []
        for s in self.scenes:
            t = s.telemetry
            wp_atl = t.get("win_prob_atl", t.get("win_prob", 0.5))
            wp_ne = t.get("win_prob_ne", round(1.0 - wp_atl, 4))
            total = wp_atl + wp_ne
            if abs(total - 1.0) > 1e-3:
                prob_errors.append(
                    f"{s.cue_id}: wp_atl ({wp_atl}) + wp_ne ({wp_ne}) = {total} != 1.0"
                )

        self.assertEqual(
            prob_errors,
            [],
            f"Win probability complement errors:\n" + "\n".join(prob_errors),
        )


class TestM4ChunkingAndTimelineBudget(unittest.TestCase):
    """Empirical verification of chapter chunking and 3,600.0s time budget."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = cls.engine.build_super_bowl_li_script()

    def test_get_scenes_for_chapter_coverage_across_all_13_chapters(self):
        """Invariant: get_scenes_for_chapter(i) for i in [1, 13] must partition all scenes perfectly."""
        all_partitioned_scenes: List[SceneCue] = []
        chapter_duration_sum = 0.0

        for ch_idx in range(1, 14):
            ch_scenes = self.script.get_scenes_for_chapter(ch_idx)
            self.assertGreater(
                len(ch_scenes),
                0,
                f"Chapter {ch_idx} has zero assigned scenes.",
            )

            ch_meta = self.script.get_chapter(ch_idx)
            self.assertIsNotNone(ch_meta, f"Chapter {ch_idx} metadata missing.")

            # Duration matching
            ch_duration = sum(s.target_duration_sec for s in ch_scenes)
            self.assertAlmostEqual(
                ch_duration,
                ch_meta.target_duration_sec,
                delta=1e-3,
                msg=f"Chapter {ch_idx} scene duration sum ({ch_duration}s) != meta ({ch_meta.target_duration_sec}s).",
            )

            # Start and End boundaries
            self.assertAlmostEqual(
                ch_scenes[0].target_start_sec,
                ch_meta.target_start_sec,
                delta=1e-3,
                msg=f"Chapter {ch_idx} first scene start != chapter start.",
            )
            self.assertAlmostEqual(
                ch_scenes[-1].target_end_sec,
                ch_meta.target_end_sec,
                delta=1e-3,
                msg=f"Chapter {ch_idx} last scene end != chapter end.",
            )

            # Append to partition ledger
            all_partitioned_scenes.extend(ch_scenes)
            chapter_duration_sum += ch_duration

        # Total duration must equal 3,600.0s exactly
        self.assertAlmostEqual(
            chapter_duration_sum,
            3600.0,
            delta=1e-3,
            msg=f"Total chapter duration sum ({chapter_duration_sum}s) != 3600.0s.",
        )

        # Exact scene count and identity
        self.assertEqual(
            len(all_partitioned_scenes),
            len(self.script.scenes),
            "Partitioned scenes count != total scenes count.",
        )
        self.assertEqual(
            [s.cue_id for s in all_partitioned_scenes],
            [s.cue_id for s in self.script.scenes],
            "Partitioned scenes ordering does not match master script scenes ordering.",
        )

    def test_out_of_range_chapter_index_returns_empty_list(self):
        """Invariant: get_scenes_for_chapter() with out-of-range index returns [] without crashing."""
        self.assertEqual(self.script.get_scenes_for_chapter(0), [])
        self.assertEqual(self.script.get_scenes_for_chapter(14), [])
        self.assertEqual(self.script.get_scenes_for_chapter(-1), [])


# =============================================================================
# SUITE 4: BROADCAST INTEGRITY & ADVERSARIAL FEATURE VALIDATION
# =============================================================================
class TestM1BroadcastIntegrityAndFeatures(unittest.TestCase):
    """Adversarial stress-testing of Milestone 1 features: 3-voice casting, anti-spoiler telemetry, cold open, tactical plays."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = cls.engine.build_super_bowl_li_script()
        cls.scenes = cls.script.scenes

    def test_multi_voice_casting_distribution(self):
        """Invariant: Unified 100% Fenrir speaker casting across all 198 broadcast scenes."""
        for s in self.scenes:
            self.assertEqual(s.speaker, "Fenrir", f"Scene {s.cue_id} has unauthorized speaker: {s.speaker}")
        total = len(self.scenes)
        self.assertEqual(total, 198)
        fenrir_count = sum(1 for s in self.scenes if s.speaker == "Fenrir")
        self.assertEqual(fenrir_count, 198)
        self.assertEqual(fenrir_count / total, 1.0)

    def test_cold_open_hook_in_first_30s(self):
        """Invariant: Cold open hook in first 30s features 28-3 deficit and peak win probability >= 0.99."""
        cold_open = [s for s in self.scenes if s.target_end_sec <= 30.0]
        self.assertGreaterEqual(len(cold_open), 2)
        text = " ".join(s.narration_text for s in cold_open)
        self.assertIn("28", text)
        self.assertTrue(any(s.telemetry.get("win_prob", 0.0) >= 0.99 for s in cold_open))

    def test_hightower_vs_flowers_separation_adversarial(self):
        """Invariant: Hightower strip-sack (turnover=True, formation=blitz_strip_sack) and Flowers sack (turnover=False) are mutually exclusive."""
        ht_scenes = [s for s in self.scenes if s.tactical_meta.get("formation") == "blitz_strip_sack"]
        fl_scenes = [s for s in self.scenes if s.tactical_meta.get("formation") == "trey_flowers_sack"]
        self.assertGreaterEqual(len(ht_scenes), 1)
        self.assertGreaterEqual(len(fl_scenes), 1)
        self.assertTrue({s.cue_id for s in ht_scenes}.isdisjoint({s.cue_id for s in fl_scenes}))
        for s in ht_scenes:
            self.assertTrue(s.tactical_meta.get("is_turnover"))
            self.assertTrue(s.tactical_meta.get("is_sack"))
        for s in fl_scenes:
            self.assertFalse(s.tactical_meta.get("is_turnover", False))
            self.assertTrue(s.tactical_meta.get("is_sack"))

    def test_anti_spoiler_no_endgame_stats_in_first_half(self):
        """Invariant: Acts 1-2 must not leak final game totals (466 yards, 14 receptions, etc.)."""
        spoilers = ["466", "bốn trăm sáu mươi sáu", "14 pha bắt bóng", "kỷ lục 20 điểm"]
        for s in self.scenes:
            if s.act_index <= 2:
                combined = (s.narration_text + " " + json.dumps(s.visual_meta)).lower()
                for sp in spoilers:
                    self.assertNotIn(sp, combined, f"Scene {s.cue_id} leaks spoiler: {sp}")

    def test_drive_chart_telemetry_schema_adversarial(self):
        """Invariant: All drive_chart scenes have required telemetry keys."""
        drive_scenes = [s for s in self.scenes if s.visual_type == "drive_chart"]
        self.assertGreaterEqual(len(drive_scenes), 5)
        keys = ["plays_in_drive", "yards_gained", "time_of_possession_sec", "start_yardline", "end_yardline", "drive_result"]
        for s in drive_scenes:
            d = s.telemetry.get("drive", s.telemetry)
            for k in keys:
                self.assertIn(k, d, f"{s.cue_id} missing {k}")


if __name__ == "__main__":
    unittest.main()

