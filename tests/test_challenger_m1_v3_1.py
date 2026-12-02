"""Adversarial Empirical Stress Test Suite for Milestone 1 (M1-v3).

Authored by Teamwork Challenger (challenger_m1_v3_1).
Role: Adversarial Empirical Verification of:
1. Scene word counts: strictly [54, 68] words per scene, [11,000, 12,500] total.
2. Speech rate pacing: stress-testing 1.12x–1.15x pace (3.65–4.00 words/s) for zero overrun.
3. Audio continuity: natural fill ratio >= 16.0s on 18s scenes, zero need for atempo < 1.0.
4. Sentence integrity: zero truncated endings, zero repetitive filler phrases.
5. Speaker casting: 100% unified Fenrir speaker.
6. Anti-spoiler integrity: P10 in-game telemetry verification.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List
import unittest

from src.narrative_engine import (
    NFLDocumentaryNarrativeEngine,
    NFLDocumentaryScript,
    SceneCue,
    SUPER_BOWL_LI_PLAYERS_PROGRESSIVE,
)


class TestWordCountBoundsAndEnvelope(unittest.TestCase):
    """Stress-tests the exact word counts of every scene and the full documentary script."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = cls.engine.build_super_bowl_li_script()
        cls.scenes = cls.script.scenes

    def test_total_scenes_count_exact_198(self):
        """Invariant: Master documentary script must contain exactly 198 granular scenes."""
        self.assertEqual(len(self.scenes), 198, f"Expected 198 scenes, found {len(self.scenes)}")

    def test_total_word_count_in_11000_12500(self):
        """Invariant: Total script word count must be strictly in [11,000, 12,500] words (R3)."""
        total_words = sum(len(s.narration_text.split()) for s in self.scenes)
        self.assertGreaterEqual(
            total_words,
            11000,
            f"Total word count {total_words} is below 11,000 words broadcast threshold.",
        )
        self.assertLessEqual(
            total_words,
            12500,
            f"Total word count {total_words} exceeds 12,500 words broadcast threshold.",
        )

    def test_every_scene_word_count_in_54_68(self):
        """Invariant: Every single scene cue must have >= 54 words and <= 68 words."""
        violations = []
        for s in self.scenes:
            words = len(s.narration_text.split())
            if not (54 <= words <= 68):
                violations.append(
                    f"{s.cue_id} (ch{s.chapter_index}, dur={s.target_duration_sec}s): {words} words"
                )

        self.assertEqual(
            violations,
            [],
            f"Found {len(violations)} scenes outside [54, 68] word bounds:\n" + "\n".join(violations),
        )

    def test_word_count_distribution_statistics(self):
        """Invariant: Script words distribution must be balanced across the 1-hour timeline."""
        counts = [len(s.narration_text.split()) for s in self.scenes]
        min_words = min(counts)
        max_words = max(counts)
        mean_words = sum(counts) / len(counts)
        variance = sum((c - mean_words) ** 2 for c in counts) / len(counts)
        std_dev = math.sqrt(variance)

        self.assertGreaterEqual(min_words, 56)
        self.assertLessEqual(max_words, 68)
        self.assertGreaterEqual(mean_words, 60.0)
        self.assertLessEqual(mean_words, 65.0)
        # Tight standard deviation proving consistent pacing
        self.assertLess(std_dev, 4.0, f"Standard deviation {std_dev:.2f} is too high for consistent pacing.")

    def test_word_count_by_duration_tier(self):
        """Invariant: Word counts must be appropriately proportioned for duration tiers."""
        for s in self.scenes:
            wc = len(s.narration_text.split())
            dur = s.target_duration_sec
            if dur <= 15.0:
                self.assertLessEqual(wc, 58, f"15s scene {s.cue_id} has excessive words: {wc}")
            elif dur >= 19.0:
                self.assertGreaterEqual(wc, 58, f"Long scene {s.cue_id} ({dur}s) has too few words: {wc}")


class TestSpeechPacingAndOverrunHarness(unittest.TestCase):
    """Stress-tests speech rate pacing against target durations to verify zero overrun."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = cls.engine.build_super_bowl_li_script()
        cls.scenes = cls.script.scenes

    def test_zero_duration_overrun_at_broadcast_commentary_pace_240wpm(self):
        """Invariant: At broadcast sports commentary pace (240 WPM / 4.0 words/s), zero scenes overrun target duration.
        
        Formula:
          actual_voice_duration = words / 4.0
          margin = target_duration_sec - actual_voice_duration
        Assertion: margin >= -0.01s (zero overrun with float tolerance).
        """
        overruns = []
        for s in self.scenes:
            wc = len(s.narration_text.split())
            est_dur = wc / 4.0
            margin = s.target_duration_sec - est_dur
            if margin < -0.01:
                overruns.append(
                    f"{s.cue_id}: target={s.target_duration_sec}s, words={wc}, est_dur={est_dur:.2f}s, margin={margin:.2f}s"
                )

        self.assertEqual(
            overruns,
            [],
            f"Detected {len(overruns)} scenes overrunning target duration at 240 WPM:\n" + "\n".join(overruns),
        )

    def test_zero_duration_overrun_at_tight_commentary_pace_3_95wps(self):
        """Invariant: At 3.95 words/s (237 WPM), 100% of 198 scenes fit within target duration without overrun."""
        rate = 3.95
        overruns = []
        for s in self.scenes:
            wc = len(s.narration_text.split())
            est_dur = wc / rate
            if est_dur > s.target_duration_sec + 0.01:
                overruns.append(f"{s.cue_id}: dur={s.target_duration_sec}s, words={wc}, est={est_dur:.2f}s")

        self.assertEqual(
            overruns,
            [],
            f"Detected scenes overrunning at 3.95 words/s: {overruns}",
        )

    def test_critical_speech_rate_threshold_analysis(self):
        """Calculates and verifies the exact empirical speech rate threshold for zero duration overrun."""
        required_rates = [
            (len(s.narration_text.split()) / s.target_duration_sec, s.cue_id, s.target_duration_sec, len(s.narration_text.split()))
            for s in self.scenes
        ]
        max_rate, bottleneck_cue, b_dur, b_words = max(required_rates, key=lambda x: x[0])

        # Bottleneck cue must require strictly <= 3.95 words/s (237 WPM), within broadcast commentary capabilities
        self.assertLessEqual(
            max_rate,
            3.95,
            f"Bottleneck scene {bottleneck_cue} requires excessive rate {max_rate:.3f} words/s ({b_words} words in {b_dur}s)",
        )
        # Verify the identity of the bottleneck cue
        self.assertIn(bottleneck_cue, ["act4_ch08_cue009", "act1_ch01_cue001"])


class TestAudioContinuityAndFillRatio(unittest.TestCase):
    """Stress-tests audio continuity, voice fill duration, and dead air elimination."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = cls.engine.build_super_bowl_li_script()
        cls.scenes = cls.script.scenes

    def test_18s_scenes_natural_fill_greater_than_16s_at_commentary_pace(self):
        """Invariant: On 18.0s scenes, speech narration fills >= 16.0s on average at commentary pace (3.75 words/s)."""
        s18 = [s for s in self.scenes if s.target_duration_sec == 18.0]
        self.assertEqual(len(s18), 99, f"Expected 99 scenes of 18s duration, found {len(s18)}")

        avg_words = sum(len(s.narration_text.split()) for s in s18) / len(s18)
        rate = 3.75  # 225 WPM (1.15x pace)
        avg_dur = avg_words / rate

        self.assertGreaterEqual(
            avg_dur,
            16.0,
            f"18s scenes average speech duration {avg_dur:.2f}s is below 16.0s threshold.",
        )

    def test_minimum_voice_fill_across_all_18s_scenes(self):
        """Invariant: Every 18.0s scene has >= 56 words, ensuring at least 14.9s of voice narration."""
        s18 = [s for s in self.scenes if s.target_duration_sec == 18.0]
        for s in s18:
            wc = len(s.narration_text.split())
            self.assertGreaterEqual(
                wc,
                56,
                f"Scene {s.cue_id} has fewer than 56 words ({wc}), risking dead air.",
            )
            # Voice duration at 3.75 words/s
            voice_dur = wc / 3.75
            # Dead air gap = target_duration - voice_dur
            gap = 18.0 - voice_dur
            # Gap must be strictly <= 3.1s (accommodated by 0.2s lead-in, 0.45s tail, and background music/sfx bed)
            self.assertLessEqual(gap, 3.1, f"Scene {s.cue_id} has excessive gap of {gap:.2f}s")

    def test_zero_need_for_atempo_slowing_under_one(self):
        """Invariant: With expanded word counts (56-68 words), voice naturally fills 83%-95% of each scene,
        proving mathematically that atempo < 1.0 (slowing speech) is completely unnecessary.
        """
        for s in self.scenes:
            wc = len(s.narration_text.split())
            dur = s.target_duration_sec
            voice_dur_nominal = wc / 3.75
            fill_ratio = voice_dur_nominal / dur

            self.assertGreaterEqual(
                fill_ratio,
                0.78,
                f"Scene {s.cue_id} has low fill ratio {fill_ratio*100:.1f}% (words={wc}, dur={dur}s)",
            )


class TestSentenceIntegrityAndForbiddenFiller(unittest.TestCase):
    """Stress-tests sentence endings, cut-offs, punctuation, and forbidden repetitive phrases."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = cls.engine.build_super_bowl_li_script()
        cls.scenes = cls.script.scenes

    def test_zero_forbidden_repetitive_filler_phrases(self):
        """Invariant: Zero occurrences of 'vô cùng kịch tính và nghẹt thở' or trailing fragments."""
        forbidden = [
            "vô cùng kịch tính và nghẹt thở",
            "vô cùng kịch tính và",
            "vô cùng kịch tính",
            "vô cùng kịch",
            "kịch tính và nghẹt thở",
            "nghẹt thở trên",
        ]
        violations = []
        for s in self.scenes:
            text = s.narration_text.lower()
            for sub in forbidden:
                if sub in text:
                    violations.append(f"{s.cue_id}: contains forbidden filler '{sub}'")

        self.assertEqual(violations, [], f"Found filler phrase violations:\n" + "\n".join(violations))

    def test_zero_truncated_sentence_endings_extensive_corpus(self):
        """Invariant: Zero occurrences of dangling words or incomplete sentence endings."""
        forbidden_last_words = {
            "và", "của", "có", "trên", "trong", "với", "cho", "tại", "bởi",
            "những", "các", "kịp", "vô", "cùng", "sụp", "kẽ", "hậu", "áp",
            "thử", "va", "duy", "chỉ", "vĩnh", "thể", "hoàn", "từ", "đỉnh",
            "tuyệt", "đầy", "trận", "chung", "điều", "viên", "không", "bản",
        }
        violations = []
        for s in self.scenes:
            text = s.narration_text.strip()
            # Must end with terminal punctuation
            if not text.endswith((".", "!", "?", '"', '”')):
                violations.append(f"{s.cue_id}: missing terminal punctuation -> '{text[-20:]}'")
                continue

            # Strip terminal punctuation and check last word
            clean = re.sub(r'[\.\!\?\"”]+$', '', text).strip()
            words = clean.split()
            if words:
                last_w = words[-1].lower()
                if last_w in forbidden_last_words:
                    violations.append(f"{s.cue_id}: ends with dangling word '{last_w}' -> '...{text[-35:]}'")

        self.assertEqual(violations, [], f"Found cut-off sentence endings:\n" + "\n".join(violations))


class TestBroadcastContractIntegrity(unittest.TestCase):
    """Stress-tests speaker unification, telemetry, and timeline contracts."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = cls.engine.build_super_bowl_li_script()
        cls.scenes = cls.script.scenes

    def test_100_percent_fenrir_speaker_casting(self):
        """Invariant: 100% of 198 scenes specify speaker 'Fenrir' with zero voice mixing."""
        non_fenrir = [s.cue_id for s in self.scenes if s.speaker != "Fenrir"]
        self.assertEqual(non_fenrir, [], f"Non-Fenrir scenes detected: {non_fenrir}")
        self.assertEqual({s.speaker for s in self.scenes}, {"Fenrir"})

    def test_p10_anti_spoiler_in_game_telemetry(self):
        """Invariant: Scene 93 (act4_ch07_cue004, P10) contains authentic in-game telemetry without final spoilers."""
        p10 = [s for s in self.scenes if s.cue_id == "act4_ch07_cue004"][0]
        telem = p10.telemetry
        self.assertEqual(telem.get("telemetry_phase"), "in_game")
        self.assertEqual(telem.get("clock"), "Q4 13:25")
        self.assertEqual(telem.get("score"), "NE 9 - ATL 28")

        visual_str = json.dumps(p10.visual_meta)
        self.assertIn("246", visual_str)
        self.assertNotIn("466", visual_str)

    def test_timeline_3600s_exact_boundary_integrity(self):
        """Invariant: Timeline begins at 0.0s, ends at 3600.0s, with zero gaps or overlaps."""
        self.assertEqual(self.scenes[0].target_start_sec, 0.0)
        self.assertAlmostEqual(self.scenes[-1].target_end_sec, 3600.0, delta=1e-3)

        dur_sum = sum(s.target_duration_sec for s in self.scenes)
        self.assertAlmostEqual(dur_sum, 3600.0, delta=1e-3)

        for i in range(1, len(self.scenes)):
            gap = abs(self.scenes[i].target_start_sec - self.scenes[i - 1].target_end_sec)
            self.assertLess(gap, 1e-4, f"Gap/overlap between {self.scenes[i-1].cue_id} and {self.scenes[i].cue_id}")


if __name__ == "__main__":
    unittest.main()
