"""Challenger M1 v3.2 Empirical Stress-Test Suite.

Audits:
1. Sentence terminations across all 198 scenes (every sentence, not just scene-ending).
2. Dangling words, prepositions, conjunctions, truncated syllables.
3. Repetitive filler phrases ("vô cùng", "nghẹt thở", "kịch tính", etc.).
4. Speaker casting purity: exactly 100% Fenrir across all scenes.
5. P10 Scene 93 (act4_ch07_cue004) anti-spoiler in_game telemetry & narration.
"""

from __future__ import annotations

import json
import re
import unittest

from src.narrative_engine import (
    NFLDocumentaryNarrativeEngine,
    SUPER_BOWL_LI_PLAYERS_PROGRESSIVE,
    get_progressive_player_telemetry,
)


class ChallengerM1V32StressTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script = cls.engine.build_super_bowl_li_script()
        cls.scenes = cls.script.scenes

    def test_total_scenes_and_speaker_fenrir(self):
        """100% Fenrir speaker casting with 0 other speakers."""
        self.assertEqual(len(self.scenes), 198, f"Expected 198 scenes, got {len(self.scenes)}")
        speakers = {s.speaker for s in self.scenes}
        self.assertEqual(speakers, {"Fenrir"}, f"Unauthorized speakers detected: {speakers}")
        for s in self.scenes:
            self.assertEqual(s.speaker, "Fenrir", f"Scene {s.cue_id} has speaker {s.speaker}")

    def test_p10_scene_93_anti_spoiler_and_telemetry(self):
        """P10 Scene 93 (act4_ch07_cue004) telemetry and narration anti-spoiler audit."""
        scene_93 = [s for s in self.scenes if s.cue_id == "act4_ch07_cue004"]
        self.assertEqual(len(scene_93), 1, "act4_ch07_cue004 not found")
        s = scene_93[0]

        # 1. Verify in-game state
        self.assertEqual(s.telemetry.get("telemetry_phase"), "in_game")
        self.assertEqual(s.telemetry.get("clock"), "Q4 13:25")
        self.assertEqual(s.telemetry.get("home_score"), 9)
        self.assertEqual(s.telemetry.get("away_score"), 28)
        self.assertIn("NE 9 - ATL 28", s.telemetry.get("score", ""))

        # 2. Verify 93 snaps presence
        self.assertIn("93", s.title)
        self.assertIn("chín mươi ba lượt tấn công", s.narration_text.lower())
        self.assertIn("93", str(s.visual_meta))

        # 3. Check narration text & visual meta for spoilers
        combined_text = (s.narration_text + " " + json.dumps(s.visual_meta)).lower()
        spoiler_terms = [
            "466",
            "bốn trăm sáu mươi sáu",
            "5x champion",
            "5 lần vô địch",
            "năm lần vô địch",
            "chiếc nhẫn thứ năm",
            "chiếc nhẫn thứ 5",
            "vô địch lần thứ 5",
            "vô địch lần thứ năm",
            "lội ngược dòng thành công",
            "hoàn tất cuộc lội ngược dòng",
            "giành chiếc cúp lombardi",
            "giành chức vô địch",
        ]
        for term in spoiler_terms:
            self.assertNotIn(term, combined_text, f"Scene 93 leaks spoiler: '{term}'")

        # 4. Verify progressive player database
        p10_data = get_progressive_player_telemetry("tom_brady", stage="in_game")
        self.assertEqual(p10_data["stage"], "in_game")
        self.assertIn("246 YDS", p10_data["headline_stat"])
        self.assertNotIn("466", p10_data["headline_stat"])
        self.assertNotIn("5X", p10_data.get("role_label", "").upper())

    def test_filler_phrases_frequency_and_patterns(self):
        """Scan for repetitive template fillers across all 198 scenes."""
        exact_forbidden = [
            "vô cùng kịch tính và nghẹt thở",
            "vô cùng kịch tính",
            "kịch tính và nghẹt thở",
            "vô cùng kịch",
            "nghẹt thở trên",
        ]
        for s in self.scenes:
            text_lower = s.narration_text.lower()
            for f in exact_forbidden:
                self.assertNotIn(f, text_lower, f"Scene {s.cue_id} contains filler '{f}'")

        # Verify that 'vô cùng', 'nghẹt thở', 'kịch tính' are not overused as repetitive templates
        # Broadcast standard: < 10 occurrences across 198 scenes each
        vo_cung_count = sum(1 for s in self.scenes if "vô cùng" in s.narration_text.lower())
        nghet_tho_count = sum(1 for s in self.scenes if "nghẹt thở" in s.narration_text.lower())
        kich_tinh_count = sum(1 for s in self.scenes if "kịch tính" in s.narration_text.lower())

        self.assertLessEqual(vo_cung_count, 10, f"'vô cùng' occurs too frequently: {vo_cung_count}x")
        self.assertLessEqual(nghet_tho_count, 10, f"'nghẹt thở' occurs too frequently: {nghet_tho_count}x")
        self.assertLessEqual(kich_tinh_count, 10, f"'kịch tính' occurs too frequently: {kich_tinh_count}x")

    def test_sentence_endings_and_dangling_fragments(self):
        """Stress-test terminations of EVERY sentence in narration text across all 198 scenes."""
        # 1. Known catalog of pre-fix truncated fragments (34 semantic + trailing cut-offs)
        forbidden_endings = [
            "hoàn toàn sụp.", "trận chung.", "sóng gió của.", "điều phối viên.",
            "đường tiến vào.", "của hậu.", "qua kẽ.", "đạo nào có.", "trống trung.",
            "trẻ đầy tốc.", "chạm áp.", "với thử.", "kịp.", "huống va.", "cũng có.",
            "chiến không.", "bản có.", "chỉ đạo của.", "huống bóng duy.", "trong điều.",
            "khi nó rơi.", "hồ chỉ.", "mộng vĩnh.", "của thể.", "năm mươi.", "gục hoàn.",
            "kết Super.", "Bowl từ.", "thể thao đỉnh.", "tuyệt.", "và.", "của.", "có.",
            "trên.", "trong.", "với.", "cho.", "tại.", "bởi.", "những.", "các.", "đầy."
        ]
        for s in self.scenes:
            for ending in forbidden_endings:
                self.assertFalse(
                    s.narration_text.strip().endswith(ending),
                    f"Scene {s.cue_id} ends with known cut-off ending: '{ending}'"
                )

        # 2. Verify all scenes end with valid terminal punctuation
        for s in self.scenes:
            text = s.narration_text.strip()
            self.assertTrue(
                text.endswith((".", "!", "?", '"', '”')),
                f"Scene {s.cue_id} missing terminal sentence punctuation: '{text[-20:]}'"
            )

        # 3. Analyze all sentences in each scene for grammatical dangling words before punctuation
        # Words that CANNOT grammatically terminate a complete sentence in Vietnamese:
        strictly_dangling_tokens = {
            # Dangling prepositions
            "của", "ở", "cho", "về", "vào", "từ", "trong", "trên", "tại", "bởi",
            # Dangling coordinating conjunctions
            "và", "nhưng", "mà", "hoặc", "hay", "rằng", "là",
            # Dangling subordinating conjunctions
            "khi", "nếu", "để", "vì", "do",
            # Dangling standalone degree adverbs
            "rất", "quá", "khá",
            # Dangling grammatical markers
            "đang", "sẽ", "đã",
            # Dangling quantifier prefixes
            "những", "các", "mọi", "mỗi",
            # Truncated word roots
            "sụp", "kịp", "kẽ", "áp", "va", "duy", "chỉ", "vĩnh", "hoàn"
        }

        # Regex for word immediately preceding terminal punctuation (. ! ? ;)
        punct_regex = re.compile(r'([A-Za-zÀ-ỹ0-9_]+)\s*[\.\!\?\;]+(?:\s+|$)')

        violations = []
        for s in self.scenes:
            matches = list(punct_regex.finditer(s.narration_text))
            for m in matches:
                word = m.group(1).lower()
                if word in strictly_dangling_tokens:
                    # Exceptions check (e.g. compound words where token is valid):
                    # "chỉ" can be "chỉ số" or "chỉ" (dangling), at sentence end "chỉ." is dangling.
                    # "vào" in "đi vào." (valid verb) vs preposition "vào."
                    start = max(0, m.start() - 25)
                    end = min(len(s.narration_text), m.end() + 10)
                    snippet = s.narration_text[start:end]
                    violations.append((s.cue_id, word, snippet))

        self.assertEqual(
            violations,
            [],
            f"Found {len(violations)} strictly dangling sentence terminations:\n"
            + "\n".join(f"{v[0]}: dangling '{v[1]}' -> '{v[2]}'" for v in violations),
        )


if __name__ == "__main__":
    unittest.main()
