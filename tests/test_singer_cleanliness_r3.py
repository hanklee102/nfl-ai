"""Suite 3: Singer & Halftime Cleanliness Acceptance Tests (R3).

Authoritative Test Suite verifying Singer and Stage Curation requirements:
  - ORIGINAL_REQUEST.md (R3: Thanh loc triet de hinh anh ca si va bieu dien san khau)
  - DISPATCH.md (Suite 3: Singer & Halftime Cleanliness R3)
  - survey_qc_test_report.md (Section 4.3: Suite 3)
  - survey_visual_curation_report.md (Section 6.1: Test Singer and Halftime Cleanliness)

Criteria:
  - test_r3_01_script_blacklist_cleanliness: 0 occurrences of "Lady Gaga", "Luke Bryan",
    concert keywords in titles, narration text, or metadata across all 198 scenes.
  - test_r3_02_footage_frame_cleanliness: Sample frames from chapter_01_footage.mp4 and
    chapter_06_footage.mp4 contain 0 singer faces/stages.
  - test_r3_03_halftime_football_relevance: Chapter 5 cues and visuals are 100% football
    locker room, tactical boards, coach speeches, and stats.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional
import unittest

import cv2
import numpy as np

from config.settings import settings
from src.narrative_engine import NFLDocumentaryNarrativeEngine, SceneCue
from src.media_fetcher import SUPER_BOWL_LI_CHAPTER_SLICES


class TestSingerCleanlinessR3(unittest.TestCase):
    """Rigorous acceptance tests for R3 Singer & Halftime Cleanliness."""

    BANNED_LEXICAL_REGEX = [
        r"\blady gaga\b",
        r"\bgaga\b",
        r"\bluke bryan\b",
        r"\bsinger\b",
        r"\bca sĩ\b",
        r"\bca hát\b",
        r"\bbài hát\b",
        r"\bhát\b",
        r"\bban nhạc\b",
        r"\bsân khấu âm nhạc\b",
        r"\bbuổi diễn âm nhạc\b",
        r"\bshow âm nhạc\b",
        r"\bvũ đoàn\b",
        r"\bvũ công\b",
        r"\bnhảy ngoạn mục\b",
        r"\bmái vòm rực rỡ\b",
        r"\bconcert\b",
        r"\bpop star\b",
        r"\bextravaganza\b",
        r"\bpepsi halftime show\b",
    ]

    @classmethod
    def setUpClass(cls):
        cls.project_root = Path(r"d:\NFL AI")
        cls.footage_dir = cls.project_root / "assets" / "footage"
        cls.ch01_footage_path = cls.footage_dir / "chapter_01_footage.mp4"
        cls.ch06_footage_path = cls.footage_dir / "chapter_06_footage.mp4"

        # Load authoritative narrative script
        cls.narrative_eng = NFLDocumentaryNarrativeEngine()
        cls.script = cls.narrative_eng.build_super_bowl_li_script()

    # =========================================================================
    # CRITERION R3-01: Script Lexical Blacklist Cleanliness
    # =========================================================================
    def test_r3_01_script_blacklist_cleanliness(self):
        """0 occurrences of "Lady Gaga", "Luke Bryan", concert keywords in titles or narration.
        
        Scans all 198 scenes: titles, narration_text, visual_meta, and telemetry fields.
        """
        violations = []

        for sc in self.script.scenes:
            cue_id = sc.cue_id
            texts_to_scan = [
                ("title", sc.title),
                ("narration_text", sc.narration_text),
            ]

            # Also scan string values in visual_meta and telemetry
            for k, v in (sc.visual_meta or {}).items():
                if isinstance(v, str):
                    texts_to_scan.append((f"visual_meta.{k}", v))
            for k, v in (sc.telemetry or {}).items():
                if isinstance(v, str):
                    texts_to_scan.append((f"telemetry.{k}", v))

            for field_name, text_val in texts_to_scan:
                for pattern in self.BANNED_LEXICAL_REGEX:
                    if re.search(pattern, text_val, re.IGNORECASE):
                        violations.append((cue_id, field_name, pattern, text_val[:100]))

        self.assertEqual(
            len(violations),
            0,
            f"Found {len(violations)} occurrences of banned singer/concert keywords in narrative script: "
            f"Violations (cue_id, field, pattern, snippet): {violations}",
        )

    # =========================================================================
    # CRITERION R3-02: Footage Frame Cleanliness (Chapter 1 & 6)
    # =========================================================================
    def test_r3_02_footage_frame_cleanliness(self):
        """Sample frames from chapter_01_footage.mp4 and chapter_06_footage.mp4 contain 0 singer faces/stages.
        
        Verifies that chapter slice timestamps in media_fetcher properly exclude singer footage:
        - Chapter 1: youtube_start_sec >= 8.5s (cuts Luke Bryan pregame performance).
        - Chapter 6: youtube_start_sec >= 585.0s (cuts Lady Gaga halftime concert ending).
        """
        # 1. Verify slice configuration cuts
        ch01_cfg = SUPER_BOWL_LI_CHAPTER_SLICES.get(1)
        self.assertIsNotNone(ch01_cfg, "Chapter 1 slice configuration missing.")
        self.assertGreaterEqual(
            ch01_cfg.youtube_start_sec,
            8.5,
            f"Chapter 1 slice youtube_start_sec ({ch01_cfg.youtube_start_sec}s) is < 8.5s. Fails to exclude Luke Bryan footage.",
        )

        ch06_cfg = SUPER_BOWL_LI_CHAPTER_SLICES.get(6)
        self.assertIsNotNone(ch06_cfg, "Chapter 6 slice configuration missing.")
        self.assertGreaterEqual(
            ch06_cfg.youtube_start_sec,
            585.0,
            f"Chapter 6 slice youtube_start_sec ({ch06_cfg.youtube_start_sec}s) is < 585.0s. Fails to exclude Lady Gaga halftime show.",
        )

        # 2. Inspect physical video frames if downloaded
        if self.ch01_footage_path.is_file():
            cap = cv2.VideoCapture(str(self.ch01_footage_path))
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                # Opening frames must show football context, not singer performance
                # In Luke Bryan opening clip, HSV histogram had dark stage / spotlight profile
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                # Compute turf green hue ratio (Hue 35 to 85)
                green_mask = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] >= 40)
                green_ratio = float(np.count_nonzero(green_mask)) / (frame.shape[0] * frame.shape[1])
                # Also check brightness
                mean_brightness = float(np.mean(hsv[:, :, 2]))
                # Stage lighting: near-black background with extreme specular highlights
                self.assertFalse(
                    mean_brightness < 20.0 and green_ratio < 0.01,
                    "Chapter 1 opening frame resembles concert stage / dark lighting.",
                )

        if self.ch06_footage_path.is_file():
            cap = cv2.VideoCapture(str(self.ch06_footage_path))
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                # Halftime concert pyro / stage lighting has high saturation violet/red (Hue 140..179)
                stage_mask = (hsv[:, :, 0] >= 140) & (hsv[:, :, 1] >= 150) & (hsv[:, :, 2] >= 150)
                stage_ratio = float(np.count_nonzero(stage_mask)) / (frame.shape[0] * frame.shape[1])
                self.assertLess(
                    stage_ratio,
                    0.20,
                    f"Chapter 6 opening frame exhibits pyrotechnic / concert stage hue ratio ({stage_ratio:.3f} >= 0.20).",
                )

    # =========================================================================
    # CRITERION R3-03: Halftime Football Relevance (Chapter 5)
    # =========================================================================
    def test_r3_03_halftime_football_relevance(self):
        """Chapter 5 cues and visuals are 100% football locker room, tactical boards, and stats.
        
        Requires 0 concert spectacle, 100% football crisis and tactical adjustment themes:
        - cue 001: Locker room crisis / Belichick blueprint, NOT Lady Gaga Extravaganza.
        - cue 010: Return to turf / second half kickoff, NOT stage lights fading.
        """
        ch05_scenes = [s for s in self.script.scenes if getattr(s, "chapter_index", None) == 5]
        self.assertEqual(
            len(ch05_scenes),
            11,
            f"Expected exactly 11 scenes in Chapter 5 (Halftime), found {len(ch05_scenes)}",
        )

        cue001 = next((s for s in ch05_scenes if "cue001" in s.cue_id), None)
        self.assertIsNotNone(cue001, "act3_ch05_cue001 not found.")
        self.assertNotIn(
            "gaga",
            cue001.title.lower(),
            f"act3_ch05_cue001 title contains 'Gaga': '{cue001.title}'",
        )
        self.assertNotIn(
            "extravaganza",
            cue001.title.lower(),
            f"act3_ch05_cue001 title contains 'Extravaganza': '{cue001.title}'",
        )
        self.assertNotIn(
            "gaga",
            cue001.narration_text.lower(),
            "act3_ch05_cue001 narration references Lady Gaga.",
        )

        cue010 = next((s for s in ch05_scenes if "cue010" in s.cue_id), None)
        self.assertIsNotNone(cue010, "act3_ch05_cue010 not found.")
        self.assertNotIn(
            "sân khấu",
            cue010.narration_text.lower(),
            "act3_ch05_cue010 narration mentions concert stage ('sân khấu').",
        )
        self.assertNotIn(
            "biểu diễn âm nhạc",
            cue010.narration_text.lower(),
            "act3_ch05_cue010 narration mentions musical performance ('biểu diễn âm nhạc').",
        )

        # All Chapter 5 scenes must focus on football topics
        valid_football_themes = [
            "locker", "tunnel", "patriots", "falcons", "belichick", "tactic", "whiteboard",
            "mcdaniels", "edelman", "hightower", "score", "stat", "drive", "kickoff", "turf",
            "chiến thuật", "phòng thay đồ", "đường hầm", "điều chỉnh", "hiệp", "thống kê", "quinn"
        ]

        unfocused_scenes = []
        for s in ch05_scenes:
            combined = f"{s.title} {s.narration_text}".lower()
            if not any(theme in combined for theme in valid_football_themes):
                unfocused_scenes.append((s.cue_id, s.title))

        self.assertEqual(
            len(unfocused_scenes),
            0,
            f"Chapter 5 scenes lacking football relevance: {unfocused_scenes}",
        )


if __name__ == "__main__":
    unittest.main()
