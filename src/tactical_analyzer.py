"""Tactical Play Analysis Engine & AI Commentary Enrichment Module.

Analyzes offensive formations, play types, yardage outcomes, and enriches play telemetry
with deep tactical broadcast commentary using Gemini LLMs with 11-key pool failover.
"""

from __future__ import annotations

from enum import Enum
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from config.settings import settings
from src.api_key_manager import GoogleKeyPoolManager
from src.play_boundary import PlayBoundary
from src.scorebug_ocr import ScorebugState

logger = logging.getLogger("nfl_pipeline.tactical_analyzer")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


class FormationType(str, Enum):
    """Offensive pre-snap formation classifications."""
    SHOTGUN = "shotgun"
    UNDER_CENTER = "under_center"
    PISTOL = "pistol"
    EMPTY_BACKFIELD = "empty_backfield"
    SINGLEBACK = "singleback"
    I_FORMATION = "i_formation"
    UNKNOWN = "unknown"


class PlayType(str, Enum):
    """Offensive and special teams play classifications."""
    RUN = "run"
    PASS = "pass"
    PLAY_ACTION = "play_action"
    SCREEN = "screen"
    FIELD_GOAL = "field_goal"
    PUNT = "punt"
    KNEEL = "kneel"
    SPIKE = "spike"
    UNKNOWN = "unknown"


@dataclass
class TacticalPlayOutcome:
    """Telemetry and tactical breakdown of an isolated NFL play."""
    play_id: str
    formation: FormationType
    play_type: PlayType
    gain_yards: int = 0
    is_turnover: bool = False
    is_touchdown: bool = False
    is_incomplete: bool = False
    is_sack: bool = False
    penalty_yards: int = 0
    commentary: str = ""
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert outcome to serializable dictionary."""
        d = asdict(self)
        d["formation"] = self.formation.value if isinstance(self.formation, FormationType) else str(self.formation)
        d["play_type"] = self.play_type.value if isinstance(self.play_type, PlayType) else str(self.play_type)
        return d

    @property
    def is_scoring_play(self) -> bool:
        """Check if play resulted in a score."""
        return self.is_touchdown or self.play_type == PlayType.FIELD_GOAL

    @property
    def is_big_play(self) -> bool:
        """Check if play gained significant yardage (>= 20 yards)."""
        return self.gain_yards >= 20 and not self.is_turnover


class TacticalPlayClassifier:
    """Engine for classifying offensive formations, play types, and generating AI commentary."""

    def __init__(self, key_manager: Optional[GoogleKeyPoolManager] = None):
        self.key_manager = key_manager

    def classify_formation(
        self,
        pre_snap_frame: Optional[np.ndarray],
        ocr_state: Optional[ScorebugState] = None,
    ) -> Tuple[FormationType, float]:
        """Classify offensive pre-snap formation using computer vision heuristics fused with game situation.

        Args:
            pre_snap_frame: Optional pre-snap RGB/BGR frame array (H, W, C).
            ocr_state: Optional ScorebugState telemetry (down, distance, yardline).

        Returns:
            Tuple of (FormationType, confidence score 0.0-1.0).
        """
        # Base situational context from down and distance
        down = ocr_state.down if ocr_state else None
        distance_str = (ocr_state.distance or "").strip().lower() if ocr_state else ""
        distance_val: Optional[int] = None
        if distance_str.isdigit():
            distance_val = int(distance_str)

        situational_bias: Dict[FormationType, float] = {
            FormationType.SHOTGUN: 0.35,
            FormationType.UNDER_CENTER: 0.20,
            FormationType.SINGLEBACK: 0.20,
            FormationType.PISTOL: 0.10,
            FormationType.I_FORMATION: 0.10,
            FormationType.EMPTY_BACKFIELD: 0.05,
        }

        # Situational heuristics based on standard NFL playcalling
        if down == 3:
            if distance_val is not None and distance_val >= 7 or distance_str in ("long", "10", "15", "20"):
                situational_bias[FormationType.SHOTGUN] += 0.35
                situational_bias[FormationType.EMPTY_BACKFIELD] += 0.20
                situational_bias[FormationType.UNDER_CENTER] -= 0.10
            elif distance_val is not None and distance_val <= 2 or distance_str in ("inches", "1", "2"):
                situational_bias[FormationType.UNDER_CENTER] += 0.35
                situational_bias[FormationType.I_FORMATION] += 0.25
        elif down == 4:
            if distance_val is not None and distance_val <= 1 or distance_str in ("inches", "1"):
                situational_bias[FormationType.UNDER_CENTER] += 0.40
                situational_bias[FormationType.I_FORMATION] += 0.20
        elif distance_str in ("goal", "inches") or (ocr_state and ocr_state.yardline and "gl" in ocr_state.yardline.lower()):
            situational_bias[FormationType.I_FORMATION] += 0.25
            situational_bias[FormationType.UNDER_CENTER] += 0.25

        # Visual frame analysis if frame is provided
        visual_detected: Optional[FormationType] = None
        visual_confidence: float = 0.50

        if pre_snap_frame is not None and isinstance(pre_snap_frame, np.ndarray) and pre_snap_frame.size > 0 and pre_snap_frame.ndim >= 2:
            h, w = pre_snap_frame.shape[:2]
            if h >= 20 and w >= 20:
                # Offensive backfield region of interest (lower center 35%-80% height, 25%-75% width)
                y1, y2 = int(h * 0.35), int(h * 0.85)
                x1, x2 = int(w * 0.25), int(w * 0.75)
                backfield_roi = pre_snap_frame[y1:y2, x1:x2]

                # Convert to HSV to separate field (green) from players/uniforms
                if len(pre_snap_frame.shape) == 3:
                    hsv = cv2.cvtColor(backfield_roi, cv2.COLOR_BGR2HSV)
                    # Green field color mask (approx Hue 35-85, Sat 40-255, Val 40-255)
                    field_mask = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255]))
                    # Non-field pixels represent players, turf markings, and ball
                    player_mask = cv2.bitwise_not(field_mask)
                else:
                    _, player_mask = cv2.threshold(backfield_roi, 100, 255, cv2.THRESH_BINARY_INV)

                # Find player clusters / contours in the backfield
                contours, _ = cv2.findContours(player_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                valid_player_blobs = []
                roi_area = (y2 - y1) * (x2 - x1)

                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    # Filter out tiny noise and gigantic field background artifacts
                    if 0.002 * roi_area < area < 0.25 * roi_area:
                        bx, by, bw, bh = cv2.boundingRect(cnt)
                        cx = bx + bw / 2.0
                        cy = by + bh / 2.0
                        valid_player_blobs.append((cx, cy, area, bh))

                # Cluster analysis: count offensive players positioned in backfield
                player_count = len(valid_player_blobs)

                if player_count == 0:
                    visual_detected = FormationType.EMPTY_BACKFIELD
                    visual_confidence = 0.85
                elif player_count == 1:
                    # One back in backfield: QB in shotgun or single running back
                    cy = valid_player_blobs[0][1]
                    relative_depth = cy / max(1.0, (y2 - y1))
                    if relative_depth > 0.5:
                        visual_detected = FormationType.SHOTGUN
                    else:
                        visual_detected = FormationType.UNDER_CENTER
                    visual_confidence = 0.75
                elif player_count == 2:
                    # Sort by vertical Y depth
                    sorted_blobs = sorted(valid_player_blobs, key=lambda b: b[1])
                    y_diff = abs(sorted_blobs[1][1] - sorted_blobs[0][1])
                    x_diff = abs(sorted_blobs[1][0] - sorted_blobs[0][0])

                    if y_diff > (y2 - y1) * 0.25 and x_diff < (x2 - x1) * 0.20:
                        # Stacked vertically behind center/QB -> I-Formation or Pistol
                        if sorted_blobs[0][1] > (y2 - y1) * 0.35:
                            visual_detected = FormationType.PISTOL
                        else:
                            visual_detected = FormationType.I_FORMATION
                        visual_confidence = 0.82
                    elif x_diff > (x2 - x1) * 0.20:
                        # Offset horizontally next to QB -> Shotgun with sidecar RB
                        visual_detected = FormationType.SHOTGUN
                        visual_confidence = 0.80
                    else:
                        visual_detected = FormationType.SINGLEBACK
                        visual_confidence = 0.75
                elif player_count >= 3:
                    # Multiple backs / heavy set
                    visual_detected = FormationType.I_FORMATION
                    visual_confidence = 0.78

        # Fuse visual detection with situational context
        if visual_detected is not None:
            if ocr_state is not None:
                fused_score = visual_confidence * 0.70 + situational_bias.get(visual_detected, 0.20) * 0.30
            else:
                fused_score = visual_confidence
            confidence = min(0.95, max(0.60, round(float(fused_score), 2)))
            return visual_detected, confidence

        # If no visual frame or inconclusive, pick the top situational candidate
        best_formation = max(situational_bias.items(), key=lambda kv: kv[1])[0]
        base_confidence = min(0.85, max(0.65, round(float(situational_bias[best_formation]), 2)))
        return best_formation, base_confidence

    def classify_play_type(
        self,
        play_clip_path: Optional[Path],
        boundary: PlayBoundary,
        ocr_transition: Optional[Dict[str, Any]] = None,
    ) -> Tuple[PlayType, float]:
        """Classify play type based on temporal duration, acoustic cues, and scorebug transitions.

        Args:
            play_clip_path: Optional path to extracted play video clip.
            boundary: Isolated Snap-to-Whistle play boundary.
            ocr_transition: Telemetry transition dict (down_before, down_after, yardline_delta, raw_text).

        Returns:
            Tuple of (PlayType, confidence score 0.0-1.0).
        """
        duration = boundary.duration
        transition = ocr_transition or {}
        raw_text = str(transition.get("raw_text", "")).lower()
        down_before = transition.get("down_before")
        down_after = transition.get("down_after")
        yard_gain = transition.get("yard_gain", 0)
        is_turnover = transition.get("is_turnover", False)
        is_incomplete = transition.get("is_incomplete", False)
        is_sack = transition.get("is_sack", False)
        clock_str = transition.get("clock", "")
        signals = boundary.trigger_signals

        # 1. Special Teams: Field Goal
        if down_before == 4 and ("field goal" in raw_text or "fg" in raw_text or transition.get("score_diff", 0) == 3):
            return PlayType.FIELD_GOAL, 0.95
        if down_before == 4 and 3.5 <= duration <= 7.0 and transition.get("is_field_goal_attempt", False):
            return PlayType.FIELD_GOAL, 0.92

        # 2. Special Teams: Punt
        if down_before == 4 and ("punt" in raw_text or transition.get("is_punt", False)):
            return PlayType.PUNT, 0.95
        if down_before == 4 and duration >= 7.5 and abs(transition.get("yardline_delta", 0)) >= 25:
            return PlayType.PUNT, 0.90

        # 3. Game Clock / End-of-Half Situations: Kneel & Spike
        if duration < 3.2 and yard_gain <= 0:
            if "kneel" in raw_text or transition.get("is_kneel", False):
                return PlayType.KNEEL, 0.96
            if "spike" in raw_text or transition.get("is_spike", False):
                return PlayType.SPIKE, 0.96
            if clock_str and any(sec in clock_str for sec in (":0", ":1", ":2")) and yard_gain == 0:
                return PlayType.SPIKE, 0.85
            if yard_gain in (0, -1) and duration <= 2.5:
                return PlayType.KNEEL, 0.80

        # 4. Incomplete Pass or Sack
        if is_incomplete or "incomplete" in raw_text or "pass incomplete" in raw_text:
            return PlayType.PASS, 0.95
        if is_sack or "sack" in raw_text:
            return PlayType.PASS, 0.90

        # 5. Screen Pass
        if "screen" in raw_text or transition.get("is_screen", False):
            return PlayType.SCREEN, 0.88

        # 6. Play Action Pass
        if "play action" in raw_text or "play-action" in raw_text or transition.get("is_play_action", False):
            return PlayType.PLAY_ACTION, 0.90

        # 7. Optical Motion / Video Clip Analysis if clip exists
        motion_dispersion = 0.0
        if play_clip_path is not None and Path(play_clip_path).exists():
            try:
                cap = cv2.VideoCapture(str(play_clip_path))
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if frame_count > 10:
                    ret1, prev_frame = cap.read()
                    if ret1 and prev_frame is not None:
                        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
                        cap.set(cv2.CAP_PROP_POS_FRAMES, min(frame_count - 1, int(frame_count * 0.6)))
                        ret2, curr_frame = cap.read()
                        if ret2 and curr_frame is not None:
                            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
                            flow = cv2.calcOpticalFlowFarneback(
                                prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                            )
                            motion_dispersion = float(np.std(flow))
                cap.release()
            except Exception as e:
                logger.debug(f"Optical motion analysis skipped: {e}")

        # 8. Standard Run vs Pass discrimination
        # Long yardage gain, deep duration (>5.5s), or high motion dispersion strongly indicates Pass
        if yard_gain >= 12 or duration > 6.0 or motion_dispersion > 2.5:
            confidence = 0.85 if yard_gain >= 12 else 0.80
            return PlayType.PASS, confidence

        # Short/medium duration (3.0s - 5.2s) with modest gain (1-7 yards) strongly indicates Run
        if 2.5 <= duration <= 5.5 and -2 <= yard_gain <= 8:
            return PlayType.RUN, 0.82

        # 3rd & long pass tendency
        if down_before == 3 and transition.get("distance_val", 0) >= 8:
            return PlayType.PASS, 0.78

        # Default fallback
        if duration > 5.0:
            return PlayType.PASS, 0.70
        return PlayType.RUN, 0.70

    def enrich_with_gemini(
        self,
        play_info: Dict[str, Any],
        key_manager: Optional[GoogleKeyPoolManager] = None,
    ) -> str:
        """Enrich play telemetry with deep tactical broadcast narrative commentary.

        Uses GoogleKeyPoolManager to execute Gemini API calls with automatic key rotation
        and HTTP 429 failover. Falls back gracefully to high-precision contextual narrative
        when offline or mocked.

        Args:
            play_info: Dictionary containing play telemetry (down, distance, yardline,
                formation, play_type, gain_yards, score, turnover, etc.).
            key_manager: Optional GoogleKeyPoolManager instance.

        Returns:
            String containing broadcast-quality tactical commentary.
        """
        km = key_manager or self.key_manager

        if km is not None:
            try:
                def _call_gemini(api_key: str) -> str:
                    from google import genai
                    client = genai.Client(api_key=api_key)
                    prompt = self._build_gemini_prompt(play_info)
                    target_model = settings.multimodal.tactical_model
                    response = client.models.generate_content(
                        model=target_model,
                        contents=prompt,
                    )
                    if response and hasattr(response, "text") and response.text:
                        return response.text.strip()
                    return ""

                enriched = km.execute_with_failover(
                    _call_gemini,
                    max_retries=settings.multimodal.max_retries_on_rate_limit,
                    backoff_seconds=settings.multimodal.rate_limit_cooldown_seconds,
                )
                if enriched:
                    return enriched
            except Exception as exc:
                logger.warning(
                    f"Gemini API enrichment bypassed ({exc.__class__.__name__}: {exc}). "
                    f"Employing contextual tactical narrative engine."
                )

        # Contextual fallback generator produces authentic NFL broadcast analysis
        return self._generate_contextual_commentary(play_info)

    def _build_gemini_prompt(self, play_info: Dict[str, Any]) -> str:
        """Construct a structured prompt for Gemini NFL tactical commentary."""
        down = play_info.get("down", "1st")
        dist = play_info.get("distance", "10")
        formation = play_info.get("formation", "Shotgun")
        play_type = play_info.get("play_type", "Pass")
        yards = play_info.get("gain_yards") or 0
        yardline = play_info.get("yardline", "50")
        possession = play_info.get("possession", "OFF")
        turnover = "Yes" if play_info.get("is_turnover") else "No"
        touchdown = "TOUCHDOWN!" if play_info.get("is_touchdown") else "No"
        incomplete = "Yes" if play_info.get("is_incomplete") else "No"
        sack = "Yes" if play_info.get("is_sack") else "No"

        return (
            "You are an expert NFL color commentator and tactical analyst (similar to Tony Romo or Cris Collinsworth). "
            "Provide a vivid, broadcast-grade tactical breakdown of the following play in 2 to 3 sentences:\n"
            f"- Situation: {possession} at {yardline}, {down} & {dist}\n"
            f"- Formation: {formation}\n"
            f"- Concept: {play_type}\n"
            f"- Outcome: {yards} yards gained | Touchdown: {touchdown} | Turnover: {turnover} | Sack: {sack} | Incomplete: {incomplete}\n"
            "Focus on offensive execution, defensive coverage alignment, and strategic significance of the play."
        )

    def _generate_contextual_commentary(self, play_info: Dict[str, Any]) -> str:
        """Generate deterministic, context-rich NFL broadcast narrative commentary."""
        possession = play_info.get("possession", "Offense")
        down = play_info.get("down", 1)
        dist = str(play_info.get("distance", "10"))
        formation = str(play_info.get("formation", "shotgun")).replace("_", " ").title()
        play_type = str(play_info.get("play_type", "pass")).replace("_", " ").title()
        gain = play_info.get("gain_yards") or 0
        is_td = play_info.get("is_touchdown", False)
        is_to = play_info.get("is_turnover", False)
        is_inc = play_info.get("is_incomplete", False)
        is_sack = play_info.get("is_sack", False)
        yardline = play_info.get("yardline", "own territory")

        ordinals = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}
        down_str = ordinals.get(down, f"{down}th")

        # 1. Scoring play: Touchdown
        if is_td:
            if play_type.lower() == "pass":
                return (
                    f"{possession} lines up in {formation} on {down_str} & {dist}. The quarterback delivers a strike "
                    f"into the endzone for a stunning {gain}-yard TOUCHDOWN! Perfect route discipline beat the secondary coverage."
                )
            return (
                f"{possession} lines up in {formation} on {down_str} & {dist}. A decisive handoff allows the running back "
                f"to power through the defensive line for a {gain}-yard TOUCHDOWN run!"
            )

        # 2. Turnover
        if is_to:
            if play_type.lower() == "pass":
                return (
                    f"{possession} sets up in {formation} facing {down_str} & {dist}. Under heavy pressure from the blitz, "
                    f"the pass is intercepted! A massive game-changing turnover by the defense at {yardline}."
                )
            return (
                f"{possession} runs out of {formation} on {down_str} & {dist}. The ball is stripped at the point of contact! "
                f"Fumble recovered by the defense in a critical momentum shift."
            )

        # 3. Quarterback Sack
        if is_sack:
            loss = abs(gain)
            return (
                f"{possession} drops back from {formation} on {down_str} & {dist}. The defensive edge rusher beats the protection "
                f"off the blind side for a devastating {loss}-yard sack, pushing them well back."
            )

        # 4. Incomplete Pass
        if is_inc:
            return (
                f"{possession} operates out of {formation} on {down_str} & {dist}. The quarterback tests the perimeter coverage, "
                f"but the pass falls incomplete with tight contest from the cornerback."
            )

        # 5. Field Goal
        if play_type.lower() == "field goal":
            return (
                f"Special teams unit onto the field on {down_str} & {dist}. The snap is clean, kick is up and good! "
                f"{possession} adds 3 crucial points to the scoreboard."
            )

        # 6. Punt
        if play_type.lower() == "punt":
            return (
                f"{possession} is forced to punt on {down_str} & {dist}. A booming kick flips field position as the returner "
                f"is tackled immediately by the gunner coverage."
            )

        # 7. Kneel / Spike
        if play_type.lower() == "kneel":
            return f"{possession} takes a knee out of victory formation, expertly bleeding the game clock."
        if play_type.lower() == "spike":
            return f"{possession} immediately spikes the football to halt the running clock and preserve valuable seconds."

        # 8. Big Play (>20 yards)
        if gain >= 20:
            if play_type.lower() == "pass":
                return (
                    f"{possession} opens up in {formation} on {down_str} & {dist}. The quarterback steps up into a clean pocket "
                    f"and connects deep over the middle for an explosive {gain}-yard gain into opposing territory!"
                )
            return (
                f"{possession} attacks from {formation} on {down_str} & {dist}. The running back finds a crease off right tackle, "
                f"breaks into the open secondary for a highlight-reel {gain}-yard rush!"
            )

        # 9. First Down or Modest Gain
        dist_num = int(dist) if dist.isdigit() else 10
        if gain >= dist_num:
            return (
                f"{possession} shows {formation} on {down_str} & {dist}. A well-designed {play_type.lower()} play gains "
                f"{gain} yards, easily moving the chains for a fresh set of downs."
            )

        # Short gain / Tackle for loss
        if gain > 0:
            return (
                f"{possession} operates in {formation} on {down_str} & {dist}. The {play_type.lower()} gains {gain} yards, "
                f"setting up a manageable down ahead."
            )
        if gain == 0:
            return (
                f"{possession} attempts a {play_type.lower()} from {formation} on {down_str} & {dist}. The defense swarms "
                f"the line of scrimmage for no gain."
            )
        return (
            f"{possession} runs {play_type.lower()} out of {formation} on {down_str} & {dist}. Penetration in the backfield "
            f"results in a {abs(gain)}-yard loss."
        )

    def analyze_play(
        self,
        play_id: str,
        pre_snap_frame: Optional[np.ndarray],
        play_clip_path: Optional[Path],
        boundary: PlayBoundary,
        ocr_state: Optional[ScorebugState] = None,
        ocr_transition: Optional[Dict[str, Any]] = None,
        gain_yards: int = 0,
        is_turnover: bool = False,
        is_touchdown: bool = False,
        is_incomplete: bool = False,
        is_sack: bool = False,
        penalty_yards: int = 0,
    ) -> TacticalPlayOutcome:
        """Full tactical pipeline for an individual isolated play."""
        formation, form_conf = self.classify_formation(pre_snap_frame, ocr_state)
        play_type, type_conf = self.classify_play_type(play_clip_path, boundary, ocr_transition)

        overall_conf = round((form_conf + type_conf) / 2.0, 2)

        play_telemetry = {
            "play_id": play_id,
            "down": ocr_state.down if ocr_state else 1,
            "distance": ocr_state.distance if ocr_state else "10",
            "yardline": ocr_state.yardline if ocr_state else "50",
            "possession": ocr_state.possession if ocr_state else "OFF",
            "formation": formation.value,
            "play_type": play_type.value,
            "gain_yards": gain_yards,
            "is_turnover": is_turnover,
            "is_touchdown": is_touchdown,
            "is_incomplete": is_incomplete,
            "is_sack": is_sack,
            "penalty_yards": penalty_yards,
        }

        commentary = self.enrich_with_gemini(play_telemetry, self.key_manager)

        return TacticalPlayOutcome(
            play_id=play_id,
            formation=formation,
            play_type=play_type,
            gain_yards=gain_yards,
            is_turnover=is_turnover,
            is_touchdown=is_touchdown,
            is_incomplete=is_incomplete,
            is_sack=is_sack,
            penalty_yards=penalty_yards,
            commentary=commentary,
            confidence=overall_conf,
        )
