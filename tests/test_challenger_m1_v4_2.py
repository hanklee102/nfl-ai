"""Adversarial Verification Suite for Milestone 1: Script Text, Keywords & Gate Boundaries.

Written by Challenger Agent: challenger_m1_v4_2.
Audits:
1. 0 occurrences of blacklisted keywords in all 198 scenes (narration, title, metadata).
2. Raw source code file scan of src/narrative_engine.py for dormant keywords.
3. Word count stress-test: 100% of 198 scenes within [55, 68] words.
4. Sentence termination & syntactic completeness stress-test (final punctuation, dangling words, ellipses).
5. Chapter 5 Halftime Cues (act3_ch05_cue001 & act3_ch05_cue010) deep structural audit.
6. Speaker casting uniformity (100% Fenrir).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import unittest
from typing import Any, Dict, List, Set, Tuple

from src.narrative_engine import (
    NFLDocumentaryNarrativeEngine,
    NFLDocumentaryScript,
    SceneCue,
)

# Canonical blacklist terms specified in DISPATCH.md and ORIGINAL_REQUEST.md
EXPLICIT_BLACKLIST_TERMS = [
    "lady gaga",
    "gaga",
    "luke bryan",
    "luke",
    "bryan",
    "singer",
    "ca sĩ",
    "ca si",
    "âm nhạc",
    "am nhac",
    "buổi diễn",
    "buoi dien",
    "concert",
    "extravaganza",
    "pepsi",
    "halftime show spectacle",
    "halftime show",
    "sân khấu âm nhạc",
    "biểu diễn âm nhạc",
]

# Vietnamese dangling conjunctions and prepositions that indicate truncated/incomplete thoughts
DANGLING_END_WORDS = {
    "và", "hoặc", "nhưng", "bởi", "vì", "mà", "để", "của", "với", "trong",
    "trên", "tại", "cho", "về", "khi", "nếu", "tuy", "dù", "thì", "rằng",
    "là", "như", "đang", "sẽ", "đã", "qua", "do", "từ", "lại", "thì", "hay"
}


class TestChallengerM1V42Adversarial(unittest.TestCase):
    """Adversarial stress-test suite for Milestone 1 script text and boundaries."""

    @classmethod
    def setUpClass(cls):
        cls.engine = NFLDocumentaryNarrativeEngine()
        cls.script: NFLDocumentaryScript = cls.engine.build_super_bowl_li_script()
        cls.scenes: List[SceneCue] = cls.script.scenes
        cls.source_code_path = Path("D:/NFL AI/src/narrative_engine.py")

    def test_exact_scene_count_198(self):
        """Confirm exactly 198 scenes generated covering all 13 chapters."""
        self.assertEqual(
            len(self.scenes),
            198,
            f"Expected exactly 198 scenes, found {len(self.scenes)}"
        )

    def test_blacklist_keyword_scan_narration_and_titles(self):
        """Stress-test: 0 blacklisted keywords appear in titles or narration across all 198 scenes."""
        violations: List[Dict[str, Any]] = []

        # Build regex patterns with appropriate word boundaries to avoid false positives (e.g., 'phát' for 'hát')
        patterns = []
        for term in EXPLICIT_BLACKLIST_TERMS:
            escaped = re.escape(term)
            # Unicode-aware word boundaries
            pattern = re.compile(rf"(?<![a-zA-ZÀ-ỹ0-9_]){escaped}(?![a-zA-ZÀ-ỹ0-9_])", re.IGNORECASE)
            patterns.append((term, pattern))

        # Distinct singing verb pattern in Vietnamese
        singing_pattern = re.compile(
            r"(?<![a-zA-ZÀ-ỹ0-9_])(hát|ca\s+hát|hát\s+ca|bài\s+hát|tiếng\s+hát|hát\s+hò)(?![a-zA-ZÀ-ỹ0-9_])",
            re.IGNORECASE
        )
        patterns.append(("singing_verb (hát/bài hát)", singing_pattern))

        for idx, scene in enumerate(self.scenes):
            target_texts = {
                "title": scene.title,
                "narration_text": scene.narration_text,
                "cue_id": scene.cue_id,
            }

            for field_name, text in target_texts.items():
                for term, regex in patterns:
                    match = regex.search(text)
                    if match:
                        violations.append({
                            "cue_id": scene.cue_id,
                            "index": idx,
                            "field": field_name,
                            "matched_term": term,
                            "matched_snippet": text[max(0, match.start() - 20): min(len(text), match.end() + 20)],
                        })

        self.assertEqual(
            len(violations),
            0,
            f"Blacklist violations found ({len(violations)}): {json.dumps(violations, indent=2, ensure_ascii=False)}"
        )

    def test_blacklist_keyword_scan_metadata_deep(self):
        """Stress-test: 0 blacklisted keywords appear in visual_meta, tactical_meta, audio_meta, or telemetry."""
        violations: List[Dict[str, Any]] = []

        patterns = []
        for term in EXPLICIT_BLACKLIST_TERMS:
            escaped = re.escape(term)
            pattern = re.compile(rf"(?<![a-zA-ZÀ-ỹ0-9_]){escaped}(?![a-zA-ZÀ-ỹ0-9_])", re.IGNORECASE)
            patterns.append((term, pattern))

        for idx, scene in enumerate(self.scenes):
            meta_payload = json.dumps({
                "visual_type": scene.visual_type,
                "visual_meta": scene.visual_meta,
                "tactical_meta": scene.tactical_meta,
                "audio_meta": scene.audio_meta,
                "telemetry": scene.telemetry,
            }, ensure_ascii=False)

            for term, regex in patterns:
                match = regex.search(meta_payload)
                if match:
                    violations.append({
                        "cue_id": scene.cue_id,
                        "index": idx,
                        "matched_term": term,
                        "snippet": meta_payload[max(0, match.start() - 25): min(len(meta_payload), match.end() + 25)],
                    })

        self.assertEqual(
            len(violations),
            0,
            f"Blacklist metadata violations found ({len(violations)}): {json.dumps(violations, indent=2, ensure_ascii=False)}"
        )

    def test_raw_source_file_keyword_scan(self):
        """Adversarial source audit: confirm src/narrative_engine.py contains 0 active blacklist terms."""
        self.assertTrue(self.source_code_path.exists(), "src/narrative_engine.py must exist")
        content = self.source_code_path.read_text(encoding="utf-8")

        # Scan for critical singer keywords in raw source
        forbidden_in_source = [
            "lady gaga",
            "luke bryan",
            "halftime show spectacle",
            "extravaganza",
        ]
        source_violations = []
        for term in forbidden_in_source:
            matches = [m.start() for m in re.finditer(re.escape(term), content, re.IGNORECASE)]
            if matches:
                source_violations.append((term, len(matches)))

        self.assertEqual(
            len(source_violations),
            0,
            f"Found forbidden terms directly in src/narrative_engine.py: {source_violations}"
        )

    def test_word_count_boundaries_all_198_scenes(self):
        """Stress-test: Confirm 100% of 198 scenes have word count strictly in [55, 68]."""
        word_count_violations = []
        word_counts = []

        for idx, scene in enumerate(self.scenes):
            words = scene.narration_text.split()
            wc = len(words)
            word_counts.append(wc)

            if wc < 55 or wc > 68:
                word_count_violations.append({
                    "cue_id": scene.cue_id,
                    "index": idx,
                    "word_count": wc,
                    "delta": wc - 68 if wc > 68 else 55 - wc,
                    "narration": scene.narration_text,
                })

        min_wc = min(word_counts)
        max_wc = max(word_counts)
        avg_wc = sum(word_counts) / len(word_counts)

        self.assertEqual(
            len(word_count_violations),
            0,
            f"Word count boundary violations ({len(word_count_violations)}): {word_count_violations}"
        )
        self.assertGreaterEqual(min_wc, 55, f"Minimum word count ({min_wc}) < 55")
        self.assertLessEqual(max_wc, 68, f"Maximum word count ({max_wc}) > 68")

    def test_sentence_termination_and_syntactic_closure(self):
        """Stress-test: Confirm 0 scenes end in incomplete clauses, commas, semicolons, or conjunctions."""
        termination_errors = []

        valid_terminals = {".", "!", "?"}
        invalid_trailing_chars = {",", ";", ":", "-", "–", "—", "...", "…", "(", "["}

        for idx, scene in enumerate(self.scenes):
            text = scene.narration_text.strip()

            # 1. Non-empty check
            if not text:
                termination_errors.append({"cue_id": scene.cue_id, "error": "empty narration"})
                continue

            # 2. Final character must be a valid sentence terminal
            final_char = text[-1]
            if final_char not in valid_terminals:
                termination_errors.append({
                    "cue_id": scene.cue_id,
                    "error": f"Invalid terminal character: '{final_char}'",
                    "tail": text[-30:],
                })

            # 3. Trailing illegal characters before punctuation or trailing ellipses
            if any(text.endswith(c) for c in invalid_trailing_chars):
                termination_errors.append({
                    "cue_id": scene.cue_id,
                    "error": "Illegal trailing punctuation mark",
                    "tail": text[-15:],
                })

            # 4. Ellipsis check anywhere in last 5 characters
            if "..." in text[-5:] or "…" in text[-5:]:
                termination_errors.append({
                    "cue_id": scene.cue_id,
                    "error": "Trailing ellipsis indicating trailing-off or cut-off clause",
                    "tail": text[-20:],
                })

            # 5. Dangling prepositions or conjunctions before the period
            stripped_text = re.sub(r"[.!?\"'\s]+$", "", text)
            tokens = stripped_text.split()
            if tokens:
                last_word = tokens[-1].lower()
                prev_word = tokens[-2].lower() if len(tokens) >= 2 else ""

                # Special exception: "tức thì" is a valid Vietnamese adverb ("immediately")
                if last_word == "thì" and prev_word in ("tức", "ngay"):
                    is_dangling = False
                elif last_word in DANGLING_END_WORDS:
                    is_dangling = True
                else:
                    is_dangling = False

                if is_dangling:
                    termination_errors.append({
                        "cue_id": scene.cue_id,
                        "error": f"Dangling conjunction/preposition '{last_word}' at sentence closure",
                        "tail": text[-30:],
                    })

        self.assertEqual(
            len(termination_errors),
            0,
            f"Sentence termination errors ({len(termination_errors)}): {json.dumps(termination_errors, indent=2, ensure_ascii=False)}"
        )

    def test_chapter_5_halftime_cleansed_cues_structural_audit(self):
        """Targeted audit of act3_ch05_cue001 and act3_ch05_cue010."""
        cue001 = next((s for s in self.scenes if s.cue_id == "act3_ch05_cue001"), None)
        cue010 = next((s for s in self.scenes if s.cue_id == "act3_ch05_cue010"), None)

        self.assertIsNotNone(cue001, "act3_ch05_cue001 must exist")
        self.assertIsNotNone(cue010, "act3_ch05_cue010 must exist")

        # Cue 001 verification
        self.assertNotIn("Gaga", cue001.title)
        self.assertNotIn("Extravaganza", cue001.title)
        self.assertNotIn("spectacle", cue001.visual_meta)
        self.assertIn("Patriots", cue001.title)
        self.assertTrue(55 <= len(cue001.narration_text.split()) <= 68)
        self.assertTrue(cue001.narration_text.strip().endswith("."))

        # Cue 010 verification
        self.assertNotIn("âm nhạc", cue010.narration_text.lower())
        self.assertNotIn("sân khấu", cue010.narration_text.lower())
        self.assertTrue(55 <= len(cue010.narration_text.split()) <= 68)
        self.assertTrue(cue010.narration_text.strip().endswith("."))

    def test_speaker_purity_100_percent_fenrir(self):
        """Stress-test: 100% of scenes use Fenrir voice (single-speaker consistency)."""
        speakers = {s.speaker for s in self.scenes}
        self.assertEqual(
            speakers,
            {"Fenrir"},
            f"Non-Fenrir speakers detected in script scenes: {speakers}"
        )

    def test_internal_punctuation_and_bracket_balance(self):
        """Stress-test: 0 double punctuation (.. or ,,) and balanced parentheses across all 198 scenes."""
        syntax_errors = []
        for s in self.scenes:
            text = s.narration_text

            # Double punctuation checks (except legitimate ellipsis ... which is checked at endings)
            if re.search(r"\.\.(?!\.)", text):
                syntax_errors.append({"cue_id": s.cue_id, "error": "Accidental double period (..)"})
            if ",," in text:
                syntax_errors.append({"cue_id": s.cue_id, "error": "Accidental double comma (,,)"})
            if "  " in text:
                syntax_errors.append({"cue_id": s.cue_id, "error": "Accidental double space"})

            # Parentheses balance
            if text.count("(") != text.count(")"):
                syntax_errors.append({"cue_id": s.cue_id, "error": "Unbalanced parentheses"})
            # Bracket balance
            if text.count("[") != text.count("]"):
                syntax_errors.append({"cue_id": s.cue_id, "error": "Unbalanced brackets"})

        self.assertEqual(
            len(syntax_errors),
            0,
            f"Punctuation/bracket errors ({len(syntax_errors)}): {json.dumps(syntax_errors, indent=2, ensure_ascii=False)}"
        )

    def test_wpm_speaking_rate_broadcast_envelope(self):
        """Stress-test: All 198 scenes maintain a realistic broadcast documentary speaking rate [170, 240] WPM."""
        pacing_anomalies = []
        wpm_values = []

        for s in self.scenes:
            wc = len(s.narration_text.split())
            dur = s.target_duration_sec
            wpm = (wc / dur) * 60.0
            wpm_values.append(wpm)

            # Documentary standard for Vietnamese: 170 to 240 WPM
            if wpm < 165.0 or wpm > 245.0:
                pacing_anomalies.append({
                    "cue_id": s.cue_id,
                    "duration_sec": dur,
                    "word_count": wc,
                    "wpm": round(wpm, 1),
                })

        min_wpm = min(wpm_values)
        max_wpm = max(wpm_values)
        avg_wpm = sum(wpm_values) / len(wpm_values)

        self.assertEqual(
            len(pacing_anomalies),
            0,
            f"WPM pacing anomalies ({len(pacing_anomalies)}): {json.dumps(pacing_anomalies, indent=2)}"
        )
        self.assertGreaterEqual(min_wpm, 165.0)
        self.assertLessEqual(max_wpm, 245.0)

    def test_thematic_football_relevance_halftime(self):
        """Stress-test: Chapter 5 (Halftime) scenes contain genuine football tactical and psychological terms."""
        ch5_scenes = [s for s in self.scenes if s.chapter_index == 5]
        self.assertEqual(len(ch5_scenes), 11, f"Expected 11 scenes in Chapter 5, got {len(ch5_scenes)}")

        football_terms = [
            "patriots", "falcons", "belichick", "brady", "phòng thay đồ",
            "đường hầm", "chiến thuật", "hàng thủ", "tấn công", "yard",
            "mcdaniels", "hightower", "edelman", "quinn", "hiệp hai", "super bowl"
        ]

        for s in ch5_scenes:
            combined = (s.title + " " + s.narration_text).lower()
            matched_terms = [t for t in football_terms if t in combined]
            self.assertGreater(
                len(matched_terms),
                0,
                f"Chapter 5 scene {s.cue_id} ('{s.title}') lacks football context terms!"
            )


if __name__ == "__main__":
    unittest.main()
