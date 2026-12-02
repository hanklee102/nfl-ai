"""Scoreboard HUD OCR Tracking & Down-Change State Machine.

Extracts real-time down, distance, yardline, possession, quarter, game clock, and score
from broadcast football scorebugs with EasyOCR GPU acceleration and D: cache routing.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from config.settings import settings

logger = logging.getLogger("nfl_pipeline.scorebug_ocr")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


@dataclass
class ScorebugState:
    """Structured telemetry extracted from broadcast scorebug HUD."""
    down: Optional[int]
    distance: Optional[str]
    yardline: Optional[str]
    possession: Optional[str]
    quarter: Optional[int]
    game_clock: Optional[str]
    play_clock: Optional[int]
    home_score: Optional[int]
    away_score: Optional[int]
    raw_text: str
    timestamp: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert state to dictionary."""
        return asdict(self)

    @property
    def down_distance_str(self) -> Optional[str]:
        """Return formatted down & distance string (e.g. '1st & 10', '3rd & Goal')."""
        if self.down is None or self.distance is None:
            return None
        ordinals = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}
        d_ord = ordinals.get(self.down, f"{self.down}th")
        return f"{d_ord} & {self.distance.title()}"


class ScorebugOCREngine:
    """EasyOCR HUD reader with robust regex parsing for NFL broadcasts."""

    # Standard NFL team codes
    NFL_TEAMS = {
        "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE",
        "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAX", "KC",
        "LAC", "LAR", "LV", "MIA", "MIN", "NE", "NO", "NYG",
        "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS"
    }

    def __init__(
        self,
        gpu: Optional[bool] = None,
        cache_dir: Optional[Path] = None,
        confidence_threshold: float = 0.35,
        reader: Any = None,
    ):
        self.cache_dir = Path(cache_dir or settings.EASYOCR_CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.confidence_threshold = confidence_threshold

        # Strictly enforce EasyOCR model storage on D: drive
        os.environ["EASYOCR_MODULE_PATH"] = str(self.cache_dir)
        os.environ["MODULE_PATH"] = str(self.cache_dir)

        if gpu is None:
            import torch
            self.use_gpu = torch.cuda.is_available()
        else:
            self.use_gpu = gpu

        self._reader = reader

    def get_reader(self) -> Any:
        """Lazily initialize EasyOCR reader with strict cache redirection."""
        if self._reader is None:
            import easyocr
            easyocr.config.MODULE_PATH = str(self.cache_dir)
            logger.info(f"Initializing EasyOCR Reader (gpu={self.use_gpu}, cache={self.cache_dir})")
            self._reader = easyocr.Reader(
                ["en"],
                gpu=self.use_gpu,
                model_storage_directory=str(self.cache_dir),
                user_network_directory=str(self.cache_dir),
                verbose=False,
            )
        return self._reader

    def detect_scorebug_region(
        self,
        frame: np.ndarray,
        region_type: str = "bottom",
    ) -> Tuple[int, int, int, int]:
        """Detect and return scorebug bounding box (ymin, xmin, ymax, xmax).

        In standard NFL broadcasts:
        - 'bottom' banner (CBS, NBC, FOX, ESPN): bottom 15-22% of frame.
        - 'top' banner / corner (some FOX/Amazon feeds): top 12-18% of frame.
        """
        if frame is None or len(frame.shape) < 2:
            raise ValueError("Invalid frame for scorebug region detection.")

        height, width = frame.shape[:2]

        if region_type == "top":
            ymin = int(0.02 * height)
            ymax = int(0.18 * height)
            xmin = int(0.02 * width)
            xmax = int(0.98 * width)
        else:
            # Bottom banner (default)
            ymin = int(0.80 * height)
            ymax = int(0.98 * height)
            xmin = int(0.04 * width)
            xmax = int(0.96 * width)

        return (ymin, xmin, ymax, xmax)

    def preprocess_roi(self, roi: np.ndarray) -> np.ndarray:
        """Enhance HUD text legibility for EasyOCR via contrast optimization."""
        if roi is None or roi.size == 0:
            return roi

        if len(roi.shape) == 3:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi

        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        return enhanced

    def parse_down_and_distance(self, text: str) -> Tuple[Optional[int], Optional[str]]:
        """Parse Down & Distance from OCR text using robust multi-pattern regex.

        Matches:
        - '1st & 10', '2nd & 4', '3rd & Goal', '4th & Inches', '1st and Goal'
        - '1ST & 10', '2ND & 5', '3RD & GL', '4TH & 1'
        - '1 & 10', '2 & 6', '3 & GOAL'
        """
        # Pattern 1: Ordinal (1st, 2nd, 3rd, 4th) with optional separator
        p1 = re.compile(
            r"\b(?P<down>[1-4lI])(?:st|nd|rd|th)\s*(?:&|and|-|\/)?\s*(?P<dist>goal|gl|inches|inch|\d+)\b",
            re.IGNORECASE,
        )
        # Pattern 2: Single digit 1-4 with MANDATORY separator (&, and, /)
        p2 = re.compile(
            r"\b(?P<down>[1-4])\s*(?:&|and|\/)\s*(?P<dist>goal|gl|inches|inch|\d+)\b",
            re.IGNORECASE,
        )

        m = p1.search(text) or p2.search(text)
        if m:
            down_raw = m.group("down")
            down = 1 if down_raw in ("l", "I", "L") else int(down_raw)
            dist_raw = m.group("dist").lower()
            if dist_raw in ("goal", "gl"):
                dist = "Goal"
            elif dist_raw in ("inches", "inch"):
                dist = "Inches"
            else:
                dist = str(int(dist_raw))
            return (down, dist)

        # Pattern 3: Standalone ordinal '1st', '2nd', '3rd', '4th', 'lst', 'Ist'
        p3 = re.compile(r"\b(?P<down>[1-4lI])(?:ST|ND|RD|TH)\b", re.IGNORECASE)
        for m3 in p3.finditer(text):
            post_text = text[m3.end():]
            # Disallow matching if immediately followed by QUARTER, QTR, or HALF
            if re.match(r"^\s*(?:QUARTER|QTR|HALF)\b", post_text, re.IGNORECASE):
                continue

            down_raw = m3.group("down")
            down = 1 if down_raw in ("l", "I", "L") else int(down_raw)
            # Search for neighboring distance number or 'Goal'
            dist_match = re.search(r"\b(goal|inches|\d{1,2})\b", post_text, re.IGNORECASE)
            if dist_match:
                d_val = dist_match.group(1).lower()
                dist = "Goal" if d_val in ("goal", "gl") else ("Inches" if "inch" in d_val else str(int(d_val)))
                return (down, dist)
            return (down, None)

        return (None, None)

    def parse_game_clock(self, text: str) -> Optional[str]:
        """Parse game clock (e.g. '14:52', '2:00', '0:03', ':45')."""
        match = re.search(r"(?:(?<=\b)([0-1]?[0-9])|(?<!\S)):([0-5][0-9])\b", text)
        if match:
            minutes = int(match.group(1)) if match.group(1) is not None else 0
            seconds = int(match.group(2))
            return f"{minutes:02d}:{seconds:02d}"
        return None

    def parse_quarter(self, text: str) -> Optional[int]:
        """Parse game quarter (1, 2, 3, 4, or 5 for OT)."""
        # Match 'Q1', 'Q2', 'Q3', 'Q4' or '1st Qtr', 'OT'
        if re.search(r"\bOT\b", text, re.IGNORECASE):
            return 5
        m = re.search(r"\b(?:Q([1-4])|([1-4])(?:st|nd|rd|th)?\s*(?:QTR|Quarter))\b", text, re.IGNORECASE)
        if m:
            val = m.group(1) or m.group(2)
            return int(val)
        return None

    def parse_play_clock(
        self,
        text: str,
        game_clock: Optional[str] = None,
        scores: Optional[Tuple[Optional[int], Optional[int]]] = None,
        distance: Optional[Union[str, int]] = None,
    ) -> Optional[int]:
        """Parse play clock (typically 1 to 40 seconds)."""
        score_set = set()
        if scores is not None:
            for s in scores:
                if s is not None:
                    score_set.add(s)
        else:
            s1, s2 = self.parse_scores(text)
            if s1 is not None:
                score_set.add(s1)
            if s2 is not None:
                score_set.add(s2)

        cleaned_text = text
        if game_clock:
            cleaned_text = cleaned_text.replace(game_clock, " ")
        cleaned_text = re.sub(r"(?:(?<=\b)([0-1]?[0-9])|(?<!\S)):([0-5][0-9])\b", " ", cleaned_text)

        # Remove down & distance
        p_dd1 = re.compile(
            r"\b[1-4lI](?:st|nd|rd|th)\s*(?:&|and|-|\/)?\s*(?:goal|gl|inches|inch|\d+)\b",
            re.IGNORECASE,
        )
        p_dd2 = re.compile(
            r"\b[1-4]\s*(?:&|and|\/)\s*(?:goal|gl|inches|inch|\d+)\b",
            re.IGNORECASE,
        )
        cleaned_text = p_dd1.sub(" ", cleaned_text)
        cleaned_text = p_dd2.sub(" ", cleaned_text)

        # Remove quarters / OT
        cleaned_text = re.sub(
            r"\b(?:Q[1-4]|[1-4](?:st|nd|rd|th)?\s*(?:QTR|Quarter)|OT)\b",
            " ",
            cleaned_text,
            flags=re.IGNORECASE,
        )

        # Remove team scores (e.g. KC 24, SF 17) and recognized scores
        cleaned_text = re.sub(r"\b[A-Z]{2,3}\s*\d+\b", " ", cleaned_text)
        for s in score_set:
            cleaned_text = re.sub(rf"\b{s}\b", " ", cleaned_text)

        candidates = re.findall(r"\b([0-3]?[0-9]|40)\b", cleaned_text)
        for c in candidates:
            val = int(c)
            if val in score_set:
                continue
            if 1 <= val <= 40:
                return val

        return None

    def parse_yardline(
        self,
        text: str,
        scores: Optional[Tuple[Optional[int], Optional[int]]] = None,
    ) -> Optional[str]:
        """Parse yardline location (e.g. 'KC 35', 'SF 42', '50')."""
        # 1. Look for explicit 'at', 'on', 'ball on'
        m_explicit = re.search(r"\b(?:at|on|ball\s*on)\s*([A-Z]{2,3})\s*([1-4]?[0-9]|50)\b", text, re.IGNORECASE)
        if m_explicit:
            team, yard = m_explicit.group(1).upper(), m_explicit.group(2)
            if team in self.NFL_TEAMS:
                return f"{team} {yard}"

        # 2. Search after down & distance if down & distance is present
        # In broadcast HUDs: [KC 24 SF 21] [2nd & 4] [KC 38]
        p_dd1 = re.compile(r"\b[1-4](?:st|nd|rd|th)\s*(?:&|and|-|\/)?\s*(?:goal|gl|inches|inch|\d+)\b", re.IGNORECASE)
        p_dd2 = re.compile(r"\b[1-4]\s*(?:&|and|\/)\s*(?:goal|gl|inches|inch|\d+)\b", re.IGNORECASE)
        dd_match = p_dd1.search(text) or p_dd2.search(text)
        if dd_match:
            search_region = text[dd_match.end():]
            m_after = re.search(r"\b([A-Z]{2,3})\s*([1-4]?[0-9]|50)\b", search_region)
            if m_after:
                team, yard = m_after.group(1).upper(), m_after.group(2)
                if team in self.NFL_TEAMS:
                    return f"{team} {yard}"

        # 3. Find all candidate matches across full text, avoiding score collision
        score_set = set()
        if scores is not None:
            for s in scores:
                if s is not None:
                    score_set.add(s)
        else:
            s1, s2 = self.parse_scores(text)
            if s1 is not None and s2 is not None:
                score_set.add(s1)
                score_set.add(s2)

        candidates = []
        for m in re.finditer(r"\b([A-Z]{2,3})\s*([1-4]?[0-9]|50)\b", text):
            team, yard = m.group(1).upper(), m.group(2)
            if team in self.NFL_TEAMS:
                candidates.append((m.start(), team, yard))

        non_score_candidates = [c for c in candidates if int(c[2]) not in score_set]
        if non_score_candidates:
            return f"{non_score_candidates[-1][1]} {non_score_candidates[-1][2]}"

        # Midfield 50
        if re.search(r"\b50\s*(?:yd|yard)?\b", text, re.IGNORECASE):
            return "50"

        return None

    def parse_scores(self, text: str) -> Tuple[Optional[int], Optional[int]]:
        """Parse home and away scores from scorebug text."""
        # 1. First look for scores directly following recognized team codes (e.g. 'KC 24 SF 21')
        scores: List[int] = []
        words = text.split()
        for i, w in enumerate(words):
            clean_w = re.sub(r"[^A-Za-z]", "", w).upper()
            if clean_w in self.NFL_TEAMS and i + 1 < len(words):
                next_w = re.sub(r"[^0-9]", "", words[i + 1])
                if next_w and 0 <= int(next_w) <= 99:
                    scores.append(int(next_w))

        if len(scores) >= 2:
            return (scores[0], scores[1])
        elif len(scores) == 1:
            return (scores[0], None)

        # 2. Look for score pairs with hyphen (e.g. '24 - 21', '24-21') — never colon (which is game clock)
        m = re.search(r"\b([0-9]{1,2})\s*-\s*([0-9]{1,2})\b", text)
        if m:
            return (int(m.group(1)), int(m.group(2)))

        return (None, None)

    def parse_possession(self, text: str, yardline: Optional[str] = None) -> Optional[str]:
        """Detect possessing team based on possession indicator, yardline, or HUD layout."""
        # 1. Check for explicit possession symbol (e.g. "> KC", "KC >", "• KC", "* KC")
        for team in self.NFL_TEAMS:
            if re.search(rf"(?:[>•*►\u25BA]|\bpos\b)\s*{team}\b|\b{team}\s*(?:[<•*◄\u25C4]|\bpos\b)", text, re.IGNORECASE):
                return team

        # 2. If yardline is present and starts with a team (e.g. "KC 38")
        if yardline:
            parts = yardline.split()
            if len(parts) >= 2 and parts[0] in self.NFL_TEAMS:
                return parts[0]

        # 3. Order teams by their first appearance in the HUD text
        team_matches: List[Tuple[int, str]] = []
        for team in self.NFL_TEAMS:
            m = re.search(rf"\b{team}\b", text)
            if m:
                team_matches.append((m.start(), team))

        if team_matches:
            team_matches.sort(key=lambda x: x[0])
            return team_matches[0][1]

        return None

    def extract_scorebug_state(
        self,
        frame: np.ndarray,
        timestamp: float = 0.0,
        roi_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[ScorebugState]:
        """Extract structured scorebug state from a video frame.

        Args:
            frame: Video frame as numpy ndarray.
            timestamp: Frame timestamp in seconds.
            roi_bbox: Optional manual (ymin, xmin, ymax, xmax) crop.

        Returns:
            ScorebugState or None if frame is invalid.
        """
        if frame is None or frame.size == 0:
            return None

        if roi_bbox is None:
            ymin, xmin, ymax, xmax = self.detect_scorebug_region(frame)
        else:
            ymin, xmin, ymax, xmax = roi_bbox

        roi = frame[ymin:ymax, xmin:xmax]
        if roi.size == 0:
            roi = frame

        preprocessed = self.preprocess_roi(roi)

        reader = self.get_reader()
        # Read text from preprocessed ROI
        try:
            results = reader.readtext(preprocessed, detail=1)
        except Exception as e:
            logger.warning(f"EasyOCR readtext failed: {e}")
            results = []

        # Filter by confidence
        detected_texts: List[str] = []
        for res in results:
            # EasyOCR detail=1 returns (bbox, text, conf)
            if len(res) >= 3:
                _, text, conf = res[0], res[1], res[2]
                if conf >= self.confidence_threshold:
                    detected_texts.append(text)
            elif len(res) == 2:
                _, text = res[0], res[1]
                detected_texts.append(text)

        combined_text = " ".join(detected_texts).strip()

        down, distance = self.parse_down_and_distance(combined_text)
        game_clock = self.parse_game_clock(combined_text)
        quarter = self.parse_quarter(combined_text)
        score1, score2 = self.parse_scores(combined_text)
        play_clock = self.parse_play_clock(combined_text, game_clock, scores=(score1, score2), distance=distance)
        yardline = self.parse_yardline(combined_text, scores=(score1, score2))
        possession = self.parse_possession(combined_text, yardline)

        return ScorebugState(
            down=down,
            distance=distance,
            yardline=yardline,
            possession=possession,
            quarter=quarter,
            game_clock=game_clock,
            play_clock=play_clock,
            home_score=score1,
            away_score=score2,
            raw_text=combined_text,
            timestamp=round(timestamp, 3),
        )

    def detect_down_transitions(
        self,
        states: List[ScorebugState],
    ) -> List[Dict[str, Any]]:
        """Track state transitions across successive frames to identify snap triggers.

        When the down or distance updates (e.g. 1st & 10 -> 2nd & 6), this marks
        the post-play HUD resolution landmark.
        """
        transitions: List[Dict[str, Any]] = []
        if not states:
            return transitions

        prev_state: Optional[ScorebugState] = None

        for curr in states:
            if curr.down is None:
                prev_state = None
                continue

            if prev_state is not None and prev_state.down is not None:
                # Down change occurred
                if curr.down != prev_state.down or (curr.distance != prev_state.distance and curr.distance is not None):
                    transition = {
                        "timestamp": curr.timestamp,
                        "prev_down": prev_state.down,
                        "prev_dist": prev_state.distance,
                        "new_down": curr.down,
                        "new_dist": curr.distance,
                        "prev_str": prev_state.down_distance_str,
                        "new_str": curr.down_distance_str,
                        "trigger_type": "down_update",
                    }
                    transitions.append(transition)

            prev_state = curr

        return transitions
