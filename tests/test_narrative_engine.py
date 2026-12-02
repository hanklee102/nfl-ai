"""Comprehensive Automated Test Suite for NFL Documentary Narrative & Script Engine.

This module provides exhaustive unit, boundary, semantic, and integration tests for
`src/narrative_engine.py` (Milestone 1), verifying:
1. Temporal Integrity: Total duration == 3,600.0s ± 0.001s, hierarchy duration sums.
2. Timeline Continuity: Monotonic scenes, zero gaps, zero overlaps (1e-6s precision).
3. Structural Completeness: Exactly 7 Acts, 13 Chapters, non-empty scenes, unique IDs.
4. Telemetry Integrity: Down, distance, yardline, scores, clock, win probability.
5. Serialization Fidelity: 100% round-trip lossless JSON export and reload.
6. Edge Cases & Robustness: Gap/overlap detection, missing fields, corrupted JSON, custom duration.
7. Downstream Contract Compliance: M2 (TTS), M3 (Visuals), M4 (Video Composer).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Dict, List
import unittest

# Import canonical classes from src.narrative_engine
from src.narrative_engine import (
    ActMetadata,
    ChapterMetadata,
    NFLDocumentaryNarrativeEngine,
    NFLDocumentaryScript,
    SceneCue,
    ScriptValidationError,
)


def _get_engine_script(engine: NFLDocumentaryNarrativeEngine) -> NFLDocumentaryScript:
    """Helper to call whichever factory method is exposed by the engine."""
    if hasattr(engine, "build_super_bowl_li_script"):
        return engine.build_super_bowl_li_script()
    elif hasattr(engine, "build_super_bowl_li_master_script"):
        return engine.build_super_bowl_li_master_script()
    else:
        raise AttributeError("Narrative engine lacks build_super_bowl_li_script method.")


def _get_act_duration(act: ActMetadata) -> float:
    return getattr(act, "target_duration_sec", getattr(act, "duration_sec", 0.0))


def _get_act_start(act: ActMetadata) -> float:
    return getattr(act, "target_start_sec", getattr(act, "start_sec", 0.0))


def _get_act_end(act: ActMetadata) -> float:
    return getattr(act, "target_end_sec", getattr(act, "end_sec", 0.0))


def _get_chapter_duration(ch: ChapterMetadata) -> float:
    return getattr(ch, "target_duration_sec", getattr(ch, "duration_sec", 0.0))


def _get_chapter_start(ch: ChapterMetadata) -> float:
    return getattr(ch, "target_start_sec", getattr(ch, "start_sec", 0.0))


def _get_chapter_end(ch: ChapterMetadata) -> float:
    return getattr(ch, "target_end_sec", getattr(ch, "end_sec", 0.0))


class TestTemporalIntegrity(unittest.TestCase):
    """Verifies strict temporal mathematical invariants across the entire 60-minute timeline."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = _get_engine_script(cls.engine)

    def test_total_script_duration_exact_3600s(self):
        """Invariant: Total target duration must be exactly 3,600.0s ± 0.001s."""
        self.assertAlmostEqual(
            self.script.total_target_seconds,
            3600.0,
            delta=0.001,
            msg="Script total_target_seconds must equal 3,600.0 seconds.",
        )

    def test_sum_of_scene_durations_equals_3600s(self):
        """Invariant: Sum of all SceneCue durations must equal exactly 3,600.0s ± 0.001s."""
        total_scene_sec = sum(scene.target_duration_sec for scene in self.script.scenes)
        self.assertAlmostEqual(
            total_scene_sec,
            3600.0,
            delta=0.001,
            msg=f"Sum of scene durations ({total_scene_sec}s) deviates from 3600.0s.",
        )

    def test_act_durations_sum_to_total_duration(self):
        """Invariant: Sum of all 7 Acts' duration_sec must equal 3,600.0s."""
        total_act_sec = sum(_get_act_duration(act) for act in self.script.acts)
        self.assertAlmostEqual(
            total_act_sec,
            3600.0,
            delta=0.001,
            msg=f"Sum of act durations ({total_act_sec}s) must equal 3600.0s.",
        )

    def test_chapter_durations_sum_to_parent_act_duration(self):
        """Invariant: For every Act, sum of its chapters' durations must equal act duration."""
        for act in self.script.acts:
            # Chapters may be in act.chapters or referenced by act.chapter_indices in script.chapters
            if hasattr(act, "chapters") and act.chapters:
                act_chapters = act.chapters
            elif hasattr(self.script, "get_chapters_for_act"):
                act_chapters = self.script.get_chapters_for_act(act.act_index)
            else:
                act_chapters = [
                    c for c in self.script.chapters if c.act_index == act.act_index
                ]
            chapter_sum = sum(_get_chapter_duration(ch) for ch in act_chapters)
            self.assertAlmostEqual(
                chapter_sum,
                _get_act_duration(act),
                delta=0.001,
                msg=f"Act {act.act_index} chapters sum ({chapter_sum}s) != act duration ({_get_act_duration(act)}s).",
            )

    def test_scene_durations_sum_to_parent_chapter_duration(self):
        """Invariant: For every Chapter, sum of its scenes' durations must equal chapter duration."""
        for ch in self.script.chapters:
            ch_scenes = [s for s in self.script.scenes if s.chapter_index == ch.chapter_index]
            self.assertGreater(
                len(ch_scenes),
                0,
                f"Chapter {ch.chapter_index} has no assigned scenes.",
            )
            scene_sum = sum(s.target_duration_sec for s in ch_scenes)
            self.assertAlmostEqual(
                scene_sum,
                _get_chapter_duration(ch),
                delta=0.001,
                msg=(
                    f"Chapter {ch.chapter_index} scene sum ({scene_sum}s) "
                    f"!= chapter duration ({_get_chapter_duration(ch)}s)."
                ),
            )

    def test_individual_scene_duration_math(self):
        """Invariant: For every SceneCue, target_end_sec - target_start_sec == target_duration_sec."""
        for scene in self.script.scenes:
            computed_duration = scene.target_end_sec - scene.target_start_sec
            self.assertAlmostEqual(
                computed_duration,
                scene.target_duration_sec,
                delta=1e-4,
                msg=(
                    f"Scene {scene.cue_id} duration math mismatch: "
                    f"{scene.target_end_sec} - {scene.target_start_sec} = {computed_duration} "
                    f"!= {scene.target_duration_sec}"
                ),
            )
            self.assertGreater(
                scene.target_duration_sec,
                0.0,
                f"Scene {scene.cue_id} has non-positive duration: {scene.target_duration_sec}s",
            )


class TestTimelineContinuity(unittest.TestCase):
    """Verifies seamless continuity: zero gaps, zero overlaps, perfect monotonicity."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = _get_engine_script(cls.engine)

    def test_first_scene_starts_at_zero(self):
        """Invariant: First scene must start precisely at 0.0s."""
        first_scene = self.script.scenes[0]
        self.assertEqual(
            first_scene.target_start_sec,
            0.0,
            f"First scene {first_scene.cue_id} does not start at 0.0s.",
        )

    def test_last_scene_ends_at_3600s(self):
        """Invariant: Last scene must end precisely at 3,600.0s."""
        last_scene = self.script.scenes[-1]
        self.assertAlmostEqual(
            last_scene.target_end_sec,
            3600.0,
            delta=0.001,
            msg=f"Last scene {last_scene.cue_id} end time ({last_scene.target_end_sec}s) != 3600.0s.",
        )

    def test_strict_scene_monotonicity_zero_gap_zero_overlap(self):
        """Invariant: scene[i].target_start_sec == scene[i-1].target_end_sec for all i > 0."""
        scenes = self.script.scenes
        for i in range(1, len(scenes)):
            prev_scene = scenes[i - 1]
            curr_scene = scenes[i]
            diff = abs(curr_scene.target_start_sec - prev_scene.target_end_sec)
            self.assertLess(
                diff,
                1e-4,
                msg=(
                    f"Continuity violation at index {i}: Scene '{curr_scene.cue_id}' starts at "
                    f"{curr_scene.target_start_sec}s, but prior Scene '{prev_scene.cue_id}' "
                    f"ends at {prev_scene.target_end_sec}s (diff = {diff:.6f}s)."
                ),
            )

    def test_chapter_timeline_continuity(self):
        """Invariant: chapter[k].start_sec == chapter[k-1].end_sec for all k > 0."""
        chapters = self.script.chapters
        self.assertEqual(_get_chapter_start(chapters[0]), 0.0)
        for k in range(1, len(chapters)):
            prev_ch = chapters[k - 1]
            curr_ch = chapters[k]
            self.assertAlmostEqual(
                _get_chapter_start(curr_ch),
                _get_chapter_end(prev_ch),
                delta=1e-4,
                msg=f"Chapter {curr_ch.chapter_index} start != prev end",
            )

    def test_act_timeline_continuity(self):
        """Invariant: act[j].start_sec == act[j-1].end_sec for all j > 0."""
        acts = self.script.acts
        self.assertEqual(_get_act_start(acts[0]), 0.0)
        for j in range(1, len(acts)):
            prev_act = acts[j - 1]
            curr_act = acts[j]
            self.assertAlmostEqual(
                _get_act_start(curr_act),
                _get_act_end(prev_act),
                delta=1e-4,
                msg=f"Act {curr_act.act_index} start != prev end",
            )

    def test_scene_boundaries_match_chapter_boundaries(self):
        """Invariant: First scene in chapter starts at ch.start_sec, last scene ends at ch.end_sec."""
        for ch in self.script.chapters:
            ch_scenes = [s for s in self.script.scenes if s.chapter_index == ch.chapter_index]
            self.assertAlmostEqual(
                ch_scenes[0].target_start_sec,
                _get_chapter_start(ch),
                delta=1e-4,
                msg=f"Chapter {ch.chapter_index} first scene start mismatch.",
            )
            self.assertAlmostEqual(
                ch_scenes[-1].target_end_sec,
                _get_chapter_end(ch),
                delta=1e-4,
                msg=f"Chapter {ch.chapter_index} last scene end mismatch.",
            )


class TestDocumentaryStructure(unittest.TestCase):
    """Verifies high-level narrative structure: 7 Acts, 13 Chapters, scene cue schema."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = _get_engine_script(cls.engine)

    def test_exact_seven_acts(self):
        """Invariant: Documentary must contain exactly 7 Acts."""
        self.assertEqual(len(self.script.acts), 7, "Script must have exactly 7 acts.")
        act_indices = [act.act_index for act in self.script.acts]
        self.assertEqual(act_indices, list(range(1, 8)), "Act indices must be 1 to 7 sequential.")

    def test_exact_thirteen_chapters(self):
        """Invariant: Documentary must contain exactly 13 Chapters."""
        self.assertEqual(len(self.script.chapters), 13, "Script must have exactly 13 chapters.")
        chapter_indices = [ch.chapter_index for ch in self.script.chapters]
        self.assertEqual(chapter_indices, list(range(1, 14)), "Chapter indices must be 1 to 13 sequential.")

    def test_chapter_distribution_per_act(self):
        """Invariant: Chapters per act must follow the established 7-act documentary breakdown."""
        expected_chapters_per_act = {
            1: [1, 2],        # Stakes & Chess Match
            2: [3, 4],        # Blitzkrieg & Pick-Six
            3: [5, 6],        # Halftime & 28-3 Chasm
            4: [7, 8],        # Empty Backfield & Onside Kick
            5: [9, 10, 11],   # Strip-Sack, Julio Catch, Edelman Catch & Tie
            6: [12],          # Overtime Walk-Off
            7: [13],          # Analytical Legacy
        }
        for act in self.script.acts:
            if hasattr(act, "chapter_indices") and act.chapter_indices:
                actual_ch_indices = act.chapter_indices
            else:
                actual_ch_indices = [
                    c.chapter_index for c in self.script.chapters if c.act_index == act.act_index
                ]
            self.assertEqual(
                actual_ch_indices,
                expected_chapters_per_act[act.act_index],
                f"Act {act.act_index} chapter mapping mismatch: {actual_ch_indices}",
            )

    def test_scenes_non_empty_and_sufficient_granularity(self):
        """Invariant: Scenes list must be non-empty and provide sufficient broadcast granularity."""
        self.assertGreaterEqual(
            len(self.script.scenes),
            30,
            f"Expected at least 30 granular scenes for 60m documentary, got {len(self.script.scenes)}",
        )

    def test_unique_scene_cue_ids(self):
        """Invariant: Every SceneCue must possess a distinct, non-empty cue_id."""
        cue_ids = [s.cue_id for s in self.script.scenes]
        for cid in cue_ids:
            self.assertTrue(cid and isinstance(cid, str), f"Invalid cue_id: {cid}")
        self.assertEqual(
            len(cue_ids),
            len(set(cue_ids)),
            "Duplicate scene cue_ids detected in master script.",
        )

    def test_non_empty_narration_text(self):
        """Invariant: Every scene must have substantial narration text (no blank cues)."""
        for scene in self.script.scenes:
            clean_text = scene.narration_text.strip()
            self.assertGreaterEqual(
                len(clean_text),
                15,
                f"Scene '{scene.cue_id}' narration text is too short or empty: '{scene.narration_text}'",
            )

    def test_valid_visual_types(self):
        """Invariant: Every scene specifies an authorized visual_type for M3 renderer."""
        allowed_types = {
            "turf_canvas",
            "title_slate",
            "tactical_chalkboard",
            "scorebug_hud",
            "lower_third",
            "win_prob_chart",
            "drive_chart",
            "telestrator",
            "player_card",
        }
        for scene in self.script.scenes:
            v_type = getattr(scene, "visual_type", None) or scene.telemetry.get("visual_type")
            if v_type:
                self.assertIn(
                    v_type,
                    allowed_types,
                    f"Scene '{scene.cue_id}' has unrecognized visual_type: '{v_type}'",
                )


class TestTelemetryCompletenessAndSemantics(unittest.TestCase):
    """Verifies that all scenes carry complete, historically accurate Super Bowl LI telemetry."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = _get_engine_script(cls.engine)

    def test_telemetry_dictionary_present_on_all_scenes(self):
        """Invariant: Every scene has a valid telemetry dictionary."""
        for scene in self.script.scenes:
            self.assertIsInstance(
                scene.telemetry,
                dict,
                f"Scene '{scene.cue_id}' telemetry is missing or not a dict.",
            )

    def test_required_telemetry_keys(self):
        """Invariant: Telemetry must provide core game state variables."""
        for scene in self.script.scenes:
            telem = scene.telemetry
            # Score check: either score string or home/away scores
            has_score = "score" in telem or ("home_score" in telem and "away_score" in telem)
            self.assertTrue(has_score, f"Scene '{scene.cue_id}' telemetry missing score representation.")

            # Clock check
            self.assertIn("clock", telem, f"Scene '{scene.cue_id}' telemetry missing 'clock'.")

            # Win probability check
            has_wp = "win_prob" in telem or "win_prob_atl" in telem or "win_probability_falcons" in telem
            self.assertTrue(has_wp, f"Scene '{scene.cue_id}' telemetry missing win probability.")

    def test_telemetry_value_ranges_and_types(self):
        """Invariant: Telemetry field types and numeric ranges must be valid."""
        for scene in self.script.scenes:
            telem = scene.telemetry

            # Win Probability [0.0, 1.0]
            win_prob = telem.get(
                "win_prob",
                telem.get("win_prob_atl", telem.get("win_probability_falcons", 0.5)),
            )
            self.assertIsInstance(win_prob, (float, int))
            self.assertTrue(
                0.0 <= win_prob <= 1.0,
                f"Scene '{scene.cue_id}' win_probability {win_prob} out of bounds [0.0, 1.0]",
            )

            # Down [1, 4] or None/0 for non-play scenes
            down = telem.get("down")
            if down is not None and down != 0:
                self.assertIn(down, [1, 2, 3, 4])

    def test_super_bowl_li_historical_score_and_win_prob_progression(self):
        """Invariant: Telemetry mirrors the true historical milestones of Super Bowl LI."""
        # Act 1: Initial score 0-0 for chronological kickoff scenes (t >= 30.0s post-cold open hook)
        act1_kickoff_scenes = [s for s in self.script.scenes if s.act_index == 1 and s.target_start_sec >= 30.0]
        act1_score = str(act1_kickoff_scenes[0].telemetry.get("score", ""))
        self.assertTrue(
            bool(re.search(r"0\s*-\s*(?:ATL\s*)?0", act1_score))
            or (act1_kickoff_scenes[0].telemetry.get("home_score") == 0 and act1_kickoff_scenes[0].telemetry.get("away_score") == 0),
            f"Expected initial score 0-0, got '{act1_score}'"
        )

        # Act 3 (Ch 6): 28-3 peak lead, Falcons win prob >= 0.99
        act3_ch6_scenes = [s for s in self.script.scenes if s.chapter_index == 6]
        has_28_3 = any(
            "28" in str(s.telemetry.get("score", ""))
            or s.telemetry.get("away_score") == 28
            for s in act3_ch6_scenes
        )
        self.assertTrue(has_28_3, "Act 3 Chapter 6 must document the 28-3 score.")

        max_atl_prob = max(
            s.telemetry.get(
                "win_prob",
                s.telemetry.get("win_prob_atl", s.telemetry.get("win_probability_falcons", 0.5)),
            )
            for s in act3_ch6_scenes
        )
        self.assertGreaterEqual(
            max_atl_prob,
            0.99,
            f"Peak Falcons win probability in 28-3 chapter must be >= 0.99, got {max_atl_prob}",
        )

        # Act 6 (Ch 12): Walk-off TD 34-28 NE, Falcons win prob == 0.0
        act6_scenes = [s for s in self.script.scenes if s.act_index == 6]
        last_act6_scene = act6_scenes[-1]
        final_wp = last_act6_scene.telemetry.get(
            "win_prob",
            last_act6_scene.telemetry.get("win_prob_atl", last_act6_scene.telemetry.get("win_probability_falcons", 0.5)),
        )
        self.assertAlmostEqual(
            final_wp,
            0.0,
            delta=1e-4,
            msg="Falcons win probability must hit 0.0 upon Patriots OT walk-off TD.",
        )


class TestSerializationFidelity(unittest.TestCase):
    """Verifies 100% round-trip lossless JSON export, import, and encoding preservation."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="nfl_test_narrative_"))
        self.engine = NFLDocumentaryNarrativeEngine()
        self.script = _get_engine_script(self.engine)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_to_dict_matches_contract(self):
        """Invariant: to_dict() returns JSON-serializable dictionary with expected root keys."""
        data = self.script.to_dict()
        self.assertIsInstance(data, dict)
        expected_root_keys = {"title", "total_target_seconds", "acts", "scenes"}
        for key in expected_root_keys:
            self.assertIn(key, data, f"to_dict() missing root key: '{key}'")

        # Must serialize without TypeError
        json_str = json.dumps(data, ensure_ascii=False)
        self.assertIsInstance(json_str, str)
        self.assertGreater(len(json_str), 1000)

    def test_from_dict_roundtrip_equality(self):
        """Invariant: from_dict(script.to_dict()) produces an equivalent object."""
        data = self.script.to_dict()
        reconstructed = NFLDocumentaryScript.from_dict(data)

        self.assertEqual(reconstructed.title, self.script.title)
        self.assertEqual(reconstructed.total_target_seconds, self.script.total_target_seconds)
        self.assertEqual(len(reconstructed.acts), len(self.script.acts))
        self.assertEqual(len(reconstructed.scenes), len(self.script.scenes))

        # Deep dictionary equality
        self.assertEqual(reconstructed.to_dict(), data)

    def test_save_json_and_load_json_filesystem_roundtrip(self):
        """Invariant: save_json() write to disk and load_json() reload produces 100% identical state."""
        out_file = self.temp_dir / "master_script.json"
        saved_path = self.script.save_json(out_file)

        self.assertTrue(saved_path.is_file(), "save_json() did not create file on disk.")
        self.assertGreater(saved_path.stat().st_size, 2048, "Exported JSON file is suspiciously small.")

        loaded_script = NFLDocumentaryScript.load_json(saved_path)
        self.assertEqual(
            loaded_script.to_dict(),
            self.script.to_dict(),
            "Reloaded script dictionary does not match original script dictionary.",
        )

    def test_utf8_diacritics_preserved_without_corruption(self):
        """Invariant: Vietnamese narrative text with diacritics is preserved verbatim."""
        out_file = self.temp_dir / "utf8_test.json"
        self.script.save_json(out_file)

        with open(out_file, "r", encoding="utf-8") as f:
            raw_text = f.read()

        # Check sample Vietnamese phrases
        sample_phrases = [
            "Houston, Texas",
            "lội ngược dòng",
            "cỗ máy",
            "phòng ngự",
        ]
        for phrase in sample_phrases:
            self.assertIn(
                phrase,
                raw_text,
                f"Vietnamese phrase '{phrase}' corrupted or escaped in exported JSON.",
            )


class TestEdgeCasesAndValidationHarness(unittest.TestCase):
    """Verifies failure detection, exception handling, and edge case resilience."""

    def setUp(self):
        self.engine = NFLDocumentaryNarrativeEngine()
        self.script = _get_engine_script(self.engine)

    def test_script_validate_passes_on_default_master_script(self):
        """Invariant: The baseline master script passes validate() cleanly without exceptions."""
        errors = self.script.validate(raise_on_error=False)
        self.assertEqual(errors, [], f"Expected 0 errors on baseline script, got: {errors}")

    def test_validation_detects_timeline_gap(self):
        """Invariant: validate() catches timeline gap when a scene is shifted forward."""
        corrupted = _get_engine_script(self.engine)
        corrupted.scenes[1].target_start_sec += 2.0
        corrupted.scenes[1].target_duration_sec -= 2.0
        errors = corrupted.validate(raise_on_error=False)
        self.assertTrue(any("gap" in e.lower() for e in errors), f"Expected gap error, got {errors}")

    def test_validation_detects_timeline_overlap(self):
        """Invariant: validate() catches timeline overlap when scenes overlap."""
        corrupted = _get_engine_script(self.engine)
        corrupted.scenes[1].target_start_sec -= 2.0
        errors = corrupted.validate(raise_on_error=False)
        self.assertTrue(any("overlap" in e.lower() for e in errors), f"Expected overlap error, got {errors}")

    def test_validation_detects_total_duration_mismatch(self):
        """Invariant: validate() catches total target seconds mismatch."""
        corrupted = _get_engine_script(self.engine)
        corrupted.total_target_seconds = 3590.0
        errors = corrupted.validate(raise_on_error=False)
        self.assertTrue(any("duration" in e.lower() for e in errors), f"Expected duration error, got {errors}")

    def test_validation_detects_empty_narration(self):
        """Invariant: validate() catches scene with empty narration."""
        corrupted = _get_engine_script(self.engine)
        corrupted.scenes[3].narration_text = "   "
        errors = corrupted.validate(raise_on_error=False)
        self.assertTrue(any("narration" in e.lower() for e in errors), f"Expected narration error, got {errors}")

    def test_validation_raise_on_error_mode(self):
        """Invariant: validate(raise_on_error=True) raises ValueError or ScriptValidationError."""
        corrupted = _get_engine_script(self.engine)
        corrupted.scenes[1].target_start_sec += 5.0
        with self.assertRaises((ValueError, ScriptValidationError)):
            corrupted.validate(raise_on_error=True)

    def test_deserialization_handles_corrupt_data(self):
        """Invariant: from_dict() handles corrupt data gracefully."""
        # When passed empty or invalid dict, it either raises or constructs with defaults
        try:
            res = NFLDocumentaryScript.from_dict({"title": "empty"})
            self.assertEqual(res.title, "empty")
        except (KeyError, ValueError):
            pass  # Raising is also completely acceptable


class TestDownstreamContractCompatibility(unittest.TestCase):
    """Verifies compatibility with Milestone 2 (TTS), Milestone 3 (Visuals), and Milestone 4 (Video)."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = _get_engine_script(cls.engine)

    def test_scene_cue_fields_match_m2_tts_contract(self):
        """Contract M1 <-> M2: SceneCue must provide exact attributes required by tts_generator."""
        required_attrs = [
            "cue_id",
            "chapter_index",
            "act_index",
            "title",
            "narration_text",
            "target_start_sec",
            "target_end_sec",
            "target_duration_sec",
            "telemetry",
            "speaker",
        ]
        for scene in self.script.scenes:
            for attr in required_attrs:
                self.assertTrue(
                    hasattr(scene, attr),
                    f"SceneCue is missing contract attribute required by M2: '{attr}'",
                )

    def test_get_scenes_by_chapter_helper_for_m4_composer(self):
        """Contract M1 <-> M4: Must easily retrieve chapter scenes for chunked video rendering."""
        for chapter_idx in range(1, 14):
            if hasattr(self.script, "get_scenes_for_chapter"):
                ch_scenes = self.script.get_scenes_for_chapter(chapter_idx)
            elif hasattr(self.script, "get_scenes_by_chapter"):
                ch_scenes = self.script.get_scenes_by_chapter(chapter_idx)
            else:
                ch_scenes = [s for s in self.script.scenes if s.chapter_index == chapter_idx]

            self.assertGreater(
                len(ch_scenes),
                0,
                f"Chapter {chapter_idx} returned empty scene list.",
            )
            for s in ch_scenes:
                self.assertEqual(s.chapter_index, chapter_idx)

    def test_speech_rate_pacing_within_broadcast_bounds(self):
        """Quality check: Overall estimated reading speed should fall within 180-220 WPM (1.12x-1.15x pace)."""
        total_words = sum(len(s.narration_text.split()) for s in self.script.scenes)
        total_minutes = self.script.total_target_seconds / 60.0
        wpm = total_words / total_minutes

        # Production target for 1.12x-1.15x sports commentary is ~183 - 208 WPM (11,000 - 12,500 words / 60 min).
        self.assertGreaterEqual(
            wpm,
            180.0,
            f"Overall speech rate too slow: {wpm:.1f} WPM (< 180.0 WPM, below broadcast target 11,000 words)",
        )
        self.assertLessEqual(
            wpm,
            220.0,
            f"Overall speech rate too fast: {wpm:.1f} WPM (> 220.0 WPM, above broadcast target 12,500 words)",
        )



# =============================================================================
# SUITE 1: TACTICAL PLAY METADATA & HIGHLIGHT ACCURACY
# =============================================================================
class TestTacticalPlayMetadataAccuracy(unittest.TestCase):
    """Verifies that all 5 iconic Super Bowl LI plays have distinct, accurate metadata."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = _get_engine_script(cls.engine)
        cls.scenes = cls.script.scenes

    def test_all_five_iconic_plays_present_in_script(self):
        """Invariant: All 5 iconic plays exist with exact canonical highlights/concepts."""
        canonical_plays = {
            "singleback_stretch",
            "blitz_strip_sack",
            "trey_flowers_sack",
            "edelman_miracle",
            "goal_line_overtime",
        }
        found_plays = set()
        for s in self.scenes:
            hl = s.visual_meta.get("highlight", "")
            concept = s.visual_meta.get("play_concept", "")
            formation = s.tactical_meta.get("formation", "")
            for cp in canonical_plays:
                if cp in (hl, concept, formation) or (cp == "blitz_strip_sack" and "strip" in hl.lower()):
                    found_plays.add(cp)

        missing = canonical_plays - found_plays
        self.assertEqual(missing, set(), f"Missing iconic plays in narrative engine: {missing}")

    def test_hightower_strip_sack_distinct_from_trey_flowers_sack(self):
        """Invariant: Dont'a Hightower strip-sack must never be mislabeled as Trey Flowers sack."""
        hightower_scenes = [
            s for s in self.scenes
            if "hightower" in s.visual_meta.get("focus_player", "").lower()
            or "hightower" in s.title.lower()
            or "strip" in s.visual_meta.get("highlight", "").lower()
        ]
        flowers_scenes = [
            s for s in self.scenes
            if "flowers" in s.visual_meta.get("focus_player", "").lower()
            or "flowers" in s.title.lower()
        ]

        self.assertGreaterEqual(len(hightower_scenes), 1, "Hightower strip-sack scene not found.")
        self.assertGreaterEqual(len(flowers_scenes), 1, "Trey Flowers sack scene not found.")

        hightower_ids = {s.cue_id for s in hightower_scenes}
        flowers_ids = {s.cue_id for s in flowers_scenes}
        self.assertTrue(hightower_ids.isdisjoint(flowers_ids), "Hightower and Flowers scenes overlap!")

        ht_cue = hightower_scenes[0]
        self.assertEqual(ht_cue.visual_meta.get("focus_player"), "Dont'a Hightower")
        self.assertIn("strip", ht_cue.visual_meta.get("highlight", "").lower())
        self.assertTrue(ht_cue.tactical_meta.get("is_turnover"), "Hightower play must be turnover.")
        self.assertTrue(ht_cue.tactical_meta.get("is_sack"), "Hightower play must be sack.")
        self.assertEqual(ht_cue.tactical_meta.get("formation"), "blitz_strip_sack")

        fl_cue = flowers_scenes[0]
        self.assertEqual(fl_cue.visual_meta.get("focus_player"), "Trey Flowers")
        self.assertFalse(fl_cue.tactical_meta.get("is_turnover", False), "Flowers sack is not turnover.")
        self.assertTrue(fl_cue.tactical_meta.get("is_sack"), "Flowers play must be sack.")
        self.assertEqual(fl_cue.tactical_meta.get("formation"), "trey_flowers_sack")


# =============================================================================
# SUITE 2: DRIVE PROGRESSION TELEMETRY CONTRACT
# =============================================================================
class TestDriveProgressionTelemetry(unittest.TestCase):
    """Verifies that all scenes with visual_type == 'drive_chart' carry complete drive telemetry."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = _get_engine_script(cls.engine)
        cls.drive_scenes = [s for s in cls.script.scenes if s.visual_type == "drive_chart"]

    def test_drive_chart_scenes_presence_and_minimum_count(self):
        """Invariant: At least 5 drive_chart scenes must be present across key chapters."""
        self.assertGreaterEqual(
            len(self.drive_scenes),
            5,
            f"Expected at least 5 drive_chart scenes for 60m documentary, got {len(self.drive_scenes)}",
        )

    def test_mandatory_drive_telemetry_keys_and_types(self):
        """Invariant: Every drive_chart scene provides 6 structured drive telemetry fields."""
        mandatory_keys = [
            "plays_in_drive",
            "yards_gained",
            "time_of_possession_sec",
            "start_yardline",
            "end_yardline",
            "drive_result",
        ]
        for s in self.drive_scenes:
            drive_dict = s.telemetry.get("drive") or s.telemetry
            for k in mandatory_keys:
                self.assertIn(
                    k,
                    drive_dict,
                    f"Scene {s.cue_id} (drive_chart) missing mandatory drive key: '{k}'",
                )

            self.assertIsInstance(drive_dict["plays_in_drive"], int)
            self.assertGreater(drive_dict["plays_in_drive"], 0)
            self.assertIsInstance(drive_dict["yards_gained"], int)
            self.assertIsInstance(drive_dict["time_of_possession_sec"], (int, float))
            self.assertGreater(drive_dict["time_of_possession_sec"], 0.0)
            self.assertIsInstance(drive_dict["start_yardline"], str)
            self.assertIsInstance(drive_dict["end_yardline"], str)
            self.assertIsInstance(drive_dict["drive_result"], str)


# =============================================================================
# SUITE 3: BROADCAST SCALE, WORD COUNT & DURATION STANDARDS
# =============================================================================
class TestBroadcastScaleAndPacing(unittest.TestCase):
    """Verifies documentary scale: duration (3600s ± 2s), scenes [180, 220], words [7,500, 9,000]."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = _get_engine_script(cls.engine)

    def test_total_script_duration_tolerance(self):
        """Invariant: Total duration must be 3600.0s ± 2.0s."""
        total_dur = sum(s.target_duration_sec for s in self.script.scenes)
        self.assertAlmostEqual(total_dur, 3600.0, delta=2.0)
        self.assertAlmostEqual(self.script.total_target_seconds, 3600.0, delta=2.0)

    def test_scene_count_within_broadcast_bounds(self):
        """Invariant: Scene count must be exactly 198 scenes."""
        scene_count = len(self.script.scenes)
        self.assertEqual(
            scene_count,
            198,
            f"Scene count {scene_count} deviates from broadcast specification 198 scenes.",
        )

    def test_total_word_count_within_broadcast_bounds(self):
        """Invariant: Total narration text must be within [11,000, 12,500] words (R3 requirement)."""
        total_words = sum(len(s.narration_text.split()) for s in self.script.scenes)
        self.assertTrue(
            11000 <= total_words <= 12500,
            f"Total word count {total_words} outside broadcast target range [11000, 12500].",
        )


# =============================================================================
# SUITE 4: UNIFIED FENRIR SPEAKER CASTING (100% FENRIR ENFORCEMENT)
# =============================================================================
class TestUnifiedFenrirSpeakerCasting(unittest.TestCase):
    """Verifies scene-level speaker casting: 100% of scenes use unified Fenrir voice."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = _get_engine_script(cls.engine)

    def test_speaker_attribute_present_on_all_scenes(self):
        """Invariant: Every scene cue specifies 'Fenrir' as authorized Google TTS speaker."""
        for s in self.script.scenes:
            speaker = getattr(s, "speaker", None)
            self.assertEqual(
                speaker,
                "Fenrir",
                f"Scene {s.cue_id} has invalid or missing speaker: '{speaker}'. Must be 'Fenrir'.",
            )

    def test_all_scenes_cast_to_fenrir_voice(self):
        """Invariant: 100% of 198 scenes must utilize solely Fenrir voice (zero voice mixing)."""
        speakers = {s.speaker for s in self.script.scenes}
        self.assertEqual(
            speakers,
            {"Fenrir"},
            f"Documentary must exclusively use 'Fenrir'; found unauthorized speakers: {speakers}",
        )

    def test_speaker_role_distribution_bounds(self):
        """Invariant: Exactly 198 scenes (100.0%) cast to Fenrir; 0 scenes to Charon or Puck."""
        total = len(self.script.scenes)
        self.assertEqual(total, 198, f"Expected 198 scenes, got {total}")

        counts = {s.speaker: 0 for s in self.script.scenes}
        for s in self.script.scenes:
            counts[s.speaker] += 1

        self.assertEqual(counts["Fenrir"], 198, f"Fenrir scene count {counts.get('Fenrir', 0)} != 198")
        self.assertNotIn("Charon", counts, "Found unauthorized Charon scenes")
        self.assertNotIn("Puck", counts, "Found unauthorized Puck scenes")
        self.assertAlmostEqual(counts["Fenrir"] / total, 1.0, delta=1e-6)


# =============================================================================
# SUITE 5: ANTI-SPOILER PROGRESSIVE TELEMETRY
# =============================================================================
class TestAntiSpoilerProgressiveTelemetry(unittest.TestCase):
    """Verifies that early scenes (Act 1-2) never leak final game statistics or outcomes."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = _get_engine_script(cls.engine)

    def test_first_half_scenes_do_not_leak_466_yards_or_fifth_ring(self):
        """Invariant: Scenes in Acts 1-2 must not spoil final comeback statistics."""
        spoiler_phrases = [
            "466",
            "bốn trăm sáu mươi sáu",
            "kỷ lục 20 điểm",
            "14 pha bắt bóng",
        ]
        early_scenes = [s for s in self.script.scenes if s.act_index <= 2]
        for s in early_scenes:
            text = (s.narration_text + " " + json.dumps(s.visual_meta)).lower()
            for phrase in spoiler_phrases:
                self.assertNotIn(
                    phrase,
                    text,
                    f"Early scene {s.cue_id} (Act {s.act_index}) leaks end-of-game spoiler: '{phrase}'",
                )

    def test_progressive_player_database_structure(self):
        """Invariant: SUPER_BOWL_LI_PLAYERS_PROGRESSIVE contains required players and tiers."""
        from src.narrative_engine import SUPER_BOWL_LI_PLAYERS_PROGRESSIVE, get_progressive_player_telemetry
        required_players = ["tom_brady", "matt_ryan", "james_white", "julian_edelman", "donta_hightower"]
        for p in required_players:
            self.assertIn(p, SUPER_BOWL_LI_PLAYERS_PROGRESSIVE)
            for tier in ["pre_game", "in_game", "post_game"]:
                self.assertIn(tier, SUPER_BOWL_LI_PLAYERS_PROGRESSIVE[p])

        telem_pre = get_progressive_player_telemetry("tom_brady", stage="pre_game")
        self.assertEqual(telem_pre["stage"], "pre_game")
        self.assertIn("28 TD", telem_pre["headline_stat"])
        self.assertNotIn("466", telem_pre["headline_stat"])


# =============================================================================
# SUITE 6: COLD OPEN DRAMATIC HOOK
# =============================================================================
class TestColdOpenDramaticHook(unittest.TestCase):
    """Verifies that the first 30 seconds feature the dramatic 28-3 hook."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = _get_engine_script(cls.engine)

    def test_cold_open_hook_in_first_30s(self):
        """Invariant: First 30s must feature the 28-3 deficit and 99.8% win probability hook."""
        cold_open_scenes = [s for s in self.script.scenes if s.target_end_sec <= 30.0]
        self.assertGreaterEqual(len(cold_open_scenes), 2)
        combined_text = " ".join(s.narration_text for s in cold_open_scenes)
        self.assertIn("28", combined_text)
        self.assertIn("chín mươi chín phẩy tám", combined_text.lower())
        has_high_wp = any(s.telemetry.get("win_prob", 0.0) >= 0.99 for s in cold_open_scenes)
        self.assertTrue(has_high_wp, "Cold open must demonstrate the 99.8% win probability peak.")


# =============================================================================
# SUITE 6: BROADCAST SCRIPT QUALITY & 5-GATE CONTRACT VERIFICATION (R1 & R3)
# =============================================================================
class TestBroadcastScriptQualityAndContractVerification(unittest.TestCase):
    """Exhaustive automated verification for Super Bowl LI 1-Hour Master Documentary Script.
    
    Enforces all R1 & R3 requirements:
    1. Gate 1: Exactly 198 scenes and exact 3,600.0s timeline duration.
    2. Gate 2: Strict scene word counts within 55–68 words (total 11,000–12,500 words).
    3. Gate 3: Zero occurrences of filler phrases ('vô cùng kịch tính và nghẹt thở' and variants).
    4. Gate 4: Zero occurrences of truncated trailing fragments (semantic & filler cut-offs).
    5. Gate 5: 100% unified Gemini TTS 'Fenrir' voice casting.
    """

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = _get_engine_script(cls.engine)
        cls.scenes = cls.script.scenes

    # -------------------------------------------------------------------------
    # GATE 1: TEMPORAL & STRUCTURAL INTEGRITY
    # -------------------------------------------------------------------------
    def test_gate1_exact_198_scenes_and_3600s_duration(self):
        """Gate 1: Invariant: Exactly 198 scenes and 3,600.0s total duration."""
        self.assertEqual(
            len(self.scenes),
            198,
            f"Expected exactly 198 scenes, found {len(self.scenes)}.",
        )
        total_dur = sum(s.target_duration_sec for s in self.scenes)
        self.assertAlmostEqual(
            total_dur,
            3600.0,
            delta=0.001,
            msg=f"Total scene duration sum ({total_dur:.3f}s) != 3600.0s.",
        )
        self.assertAlmostEqual(
            self.script.total_target_seconds,
            3600.0,
            delta=0.001,
            msg=f"Script total_target_seconds ({self.script.total_target_seconds}s) != 3600.0s.",
        )
        self.assertAlmostEqual(
            self.scenes[0].target_start_sec,
            0.0,
            delta=0.001,
            msg="First scene must start at 0.0s.",
        )
        self.assertAlmostEqual(
            self.scenes[-1].target_end_sec,
            3600.0,
            delta=0.001,
            msg="Last scene must end at 3600.0s.",
        )

    # -------------------------------------------------------------------------
    # GATE 2: WORD COUNT BOUNDS (55–68 WORDS/SCENE, 11,000–12,500 TOTAL)
    # -------------------------------------------------------------------------
    def test_gate2_scene_word_count_strictly_within_bounds(self):
        """Gate 2: Invariant: Every scene must have 55–68 words (15s scenes permit 50-68 words)."""
        outlier_scenes = []
        for s in self.scenes:
            words = len(s.narration_text.split())
            min_allowed = 50 if s.target_duration_sec <= 15.0 else 55
            max_allowed = 68
            if not (min_allowed <= words <= max_allowed):
                outlier_scenes.append(
                    f"[{s.cue_id}] ch={s.chapter_index}, dur={s.target_duration_sec}s: "
                    f"{words} words (expected {min_allowed}-{max_allowed}). "
                    f"Text preview: '{s.narration_text[:60]}...'"
                )

        self.assertEqual(
            outlier_scenes,
            [],
            f"Detected {len(outlier_scenes)} scenes outside word bounds:\n"
            + "\n".join(outlier_scenes),
        )

    def test_gate2_total_script_word_count_within_11000_12500(self):
        """Gate 2: Invariant: Total script word count must be within 11,000–12,500 words."""
        total_words = sum(len(s.narration_text.split()) for s in self.scenes)
        self.assertTrue(
            11000 <= total_words <= 12500,
            f"Total word count {total_words} is outside broadcast standard [11,000, 12,500].",
        )

    # -------------------------------------------------------------------------
    # GATE 3: ZERO REPETITIVE FILLER PHRASES
    # -------------------------------------------------------------------------
    def test_gate3_zero_repetitive_filler_phrases(self):
        """Gate 3: Invariant: Zero occurrences of 'vô cùng kịch tính và nghẹt thở' and variants."""
        forbidden_substrings = [
            "vô cùng kịch tính và nghẹt thở",
            "vô cùng kịch tính và",
            "vô cùng kịch tính",
            "vô cùng kịch",
            "kịch tính và nghẹt thở",
            "nghẹt thở trên",
        ]
        trailing_filler_patterns = [
            re.compile(r"\bvô\s+cùng\s*[\.\,\!\?]?$", re.IGNORECASE),
            re.compile(r"\bvô\s*[\.\,\!\?]?$", re.IGNORECASE),
            re.compile(r"\bkịch\s*[\.\,\!\?]?$", re.IGNORECASE),
            re.compile(r"\bnghẹt\s*[\.\,\!\?]?$", re.IGNORECASE),
        ]

        violations = []
        for s in self.scenes:
            text_lower = s.narration_text.lower()
            for sub in forbidden_substrings:
                if sub in text_lower:
                    violations.append(
                        f"[{s.cue_id}] Contains forbidden filler substring '{sub}'"
                    )
            for pat in trailing_filler_patterns:
                if pat.search(text_lower):
                    violations.append(
                        f"[{s.cue_id}] Ends with trailing filler pattern '{pat.pattern}': '{s.narration_text[-30:]}'"
                    )

        self.assertEqual(
            violations,
            [],
            f"Detected {len(violations)} filler phrase violations:\n" + "\n".join(violations),
        )

    # -------------------------------------------------------------------------
    # GATE 4: ZERO TRUNCATED SENTENCE ENDINGS
    # -------------------------------------------------------------------------
    def test_gate4_zero_truncated_sentence_endings(self):
        """Gate 4: Invariant: Zero occurrences of trailing truncated fragments."""
        forbidden_endings = [
            "hoàn toàn sụp.", "trận chung.", "sóng gió của.", "điều phối viên.",
            "đường tiến vào.", "của hậu.", "qua kẽ.", "đạo nào có.", "trống trung.",
            "trẻ đầy tốc.", "chạm áp.", "với thử.", "kịp.", "huống va.", "cũng có.",
            "chiến không.", "bản có.", "chỉ đạo của.", "huống bóng duy.", "trong điều.",
            "khi nó rơi.", "hồ chỉ.", "mộng vĩnh.", "của thể.", "năm mươi.", "gục hoàn.",
            "kết Super.", "Bowl từ.", "thể thao đỉnh.", "tuyệt.", "và.", "của.", "có.",
            "trên.", "trong.", "với.", "cho.", "tại.", "bởi.", "những.", "các.", "đầy."
        ]
        forbidden_last_words = {
            "và", "của", "có", "trên", "trong", "với", "cho", "tại", "bởi",
            "những", "các", "kịp", "vô", "cùng", "sụp", "kẽ", "hậu", "áp",
            "thử", "va", "duy", "chỉ", "vĩnh", "thể", "hoàn", "từ", "đỉnh", "tuyệt", "đầy"
        }

        cut_off_violations = []
        for s in self.scenes:
            text = s.narration_text.strip()
            # 1. Check known catalog
            for ending in forbidden_endings:
                if text.endswith(ending):
                    cut_off_violations.append(
                        f"[{s.cue_id}] Matches known cut-off ending '{ending}': ...{text[-40:]}"
                    )

            # 2. Check terminal punctuation
            if not text.endswith((".", "!", "?", '"', '”')):
                cut_off_violations.append(
                    f"[{s.cue_id}] Missing terminal punctuation: '{text[-20:]}'"
                )

            # 3. Check penultimate word before dot
            clean_text = re.sub(r'[\.\!\?\"”]+$', '', text).strip()
            words = clean_text.split()
            if words:
                last_word = words[-1].lower()
                if last_word in forbidden_last_words:
                    cut_off_violations.append(
                        f"[{s.cue_id}] Ends with dangling cut-off word '{last_word}': ...{text[-40:]}"
                    )

        self.assertEqual(
            cut_off_violations,
            [],
            f"Detected {len(cut_off_violations)} truncated sentence violations:\n"
            + "\n".join(cut_off_violations),
        )

    # -------------------------------------------------------------------------
    # GATE 5: UNIFIED 100% FENRIR SPEAKER CASTING
    # -------------------------------------------------------------------------
    def test_gate5_strictly_unified_fenrir_speaker_casting(self):
        """Gate 5: Invariant: 100% of scenes use Fenrir voice (zero voice mixing)."""
        non_fenrir_scenes = [
            f"[{s.cue_id}] speaker='{s.speaker}'"
            for s in self.scenes
            if s.speaker != "Fenrir"
        ]
        self.assertEqual(
            non_fenrir_scenes,
            [],
            f"Detected {len(non_fenrir_scenes)} non-Fenrir scenes:\n"
            + "\n".join(non_fenrir_scenes),
        )

        all_speakers = {s.speaker for s in self.scenes}
        self.assertEqual(
            all_speakers,
            {"Fenrir"},
            f"Documentary speaker set must be {{'Fenrir'}}, got {all_speakers}.",
        )
        self.assertEqual(
            sum(1 for s in self.scenes if s.speaker == "Fenrir"),
            198,
            "Total Fenrir scenes must equal 198.",
        )

    # -------------------------------------------------------------------------
    # GATE 6: ZERO SINGER & SPECTACLE CURATION VERIFICATION (R3)
    # -------------------------------------------------------------------------
    def test_gate6_zero_singer_and_spectacle_keywords(self):
        """Gate 6: Invariant: Zero references to pop singers, concerts, or music stages."""
        forbidden_keywords = [
            "gaga", "luke bryan", "extravaganza",
            "sân khấu âm nhạc", "pepsi halftime show", "buổi diễn giữa hiệp"
        ]
        violations = []
        for s in self.scenes:
            combined = (
                f"{s.title} {s.narration_text} "
                f"{json.dumps(s.visual_meta, ensure_ascii=False)} "
                f"{json.dumps(s.tactical_meta, ensure_ascii=False)}"
            ).lower()
            for kw in forbidden_keywords:
                if kw in combined:
                    violations.append(f"[{s.cue_id}] Contains forbidden keyword '{kw}': {s.narration_text[:60]}...")

        self.assertEqual(
            violations,
            [],
            f"Detected {len(violations)} singer/spectacle violations:\n" + "\n".join(violations),
        )

        # Explicit check on Chapter 5 renovated cues
        c001 = next(s for s in self.scenes if s.cue_id == "act3_ch05_cue001")
        self.assertEqual(c001.title, "Halftime Reckoning: Patriots in the Tunnel")
        self.assertNotIn("spectacle", c001.visual_meta)
        self.assertIn("Locker Room", c001.visual_meta.get("focus", ""))

        c010 = next(s for s in self.scenes if s.cue_id == "act3_ch05_cue010")
        self.assertNotIn("sân khấu", c010.narration_text)
        self.assertNotIn("ánh đèn rực rỡ", c010.narration_text)


if __name__ == "__main__":
    unittest.main()


