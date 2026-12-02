"""Multimodal Play Boundary Fusion Engine for NFL Broadcasts.

Fuses OCR Scorebug down-and-distance transitions with referee whistle acoustic spikes
and crowd reaction surges to isolate high-precision Snap-to-Whistle play intervals.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.acoustic_detector import AcousticEvent

logger = logging.getLogger("nfl_pipeline.play_boundary")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


@dataclass
class PlayBoundary:
    """Isolated NFL play interval with pre-snap and post-play telemetry."""
    play_id: str
    snap_ts: float
    whistle_ts: float
    pre_snap_start_ts: float
    post_play_end_ts: float
    confidence: float = 1.0
    trigger_signals: List[str] = field(default_factory=list)
    duration: float = 0.0

    def __post_init__(self) -> None:
        if self.duration == 0.0 and self.whistle_ts >= self.snap_ts:
            self.duration = round(self.whistle_ts - self.snap_ts, 3)

    def to_dict(self) -> Dict[str, Any]:
        """Convert boundary to dictionary."""
        return asdict(self)

    @property
    def is_valid(self) -> bool:
        """Check if boundary falls within standard football play duration bounds."""
        return 1.5 <= self.duration <= 30.0 and self.snap_ts >= 0.0 and self.whistle_ts > self.snap_ts


class PlayBoundaryFusionEngine:
    """Multimodal fusion engine aligning vision, OCR, and acoustic cues."""

    def __init__(
        self,
        min_play_duration: float = 2.0,
        max_play_duration: float = 25.0,
        default_play_duration: float = 6.0,
        pre_snap_buffer: float = 5.0,
        post_play_buffer: float = 3.0,
        overlap_iou_threshold: float = 0.30,
    ):
        self.min_play_duration = min_play_duration
        self.max_play_duration = max_play_duration
        self.default_play_duration = default_play_duration
        self.pre_snap_buffer = pre_snap_buffer
        self.post_play_buffer = post_play_buffer
        self.overlap_iou_threshold = overlap_iou_threshold

    def calculate_interval_iou(
        self,
        int1: Tuple[float, float],
        int2: Tuple[float, float],
    ) -> float:
        """Calculate Intersection over Union (IoU) between two 1D time intervals."""
        s1, e1 = int1
        s2, e2 = int2

        inter_start = max(s1, s2)
        inter_end = min(e1, e2)
        inter = max(0.0, inter_end - inter_start)

        union_start = min(s1, s2)
        union_end = max(e1, e2)
        union = max(1e-6, union_end - union_start)

        return inter / union

    def deduplicate_boundaries(
        self,
        candidates: List[PlayBoundary],
    ) -> List[PlayBoundary]:
        """Deduplicate overlapping candidate play boundaries, keeping the highest confidence."""
        if not candidates:
            return []

        # Sort chronologically by snap timestamp
        sorted_candidates = sorted(candidates, key=lambda b: (b.snap_ts, -b.confidence))
        merged: List[PlayBoundary] = []

        for cand in sorted_candidates:
            if not merged:
                merged.append(cand)
                continue

            last = merged[-1]
            iou = self.calculate_interval_iou(
                (last.snap_ts, last.whistle_ts),
                (cand.snap_ts, cand.whistle_ts),
            )

            # If overlapping significantly or candidate snaps before previous play concluded
            if (
                iou >= self.overlap_iou_threshold
                or abs(last.whistle_ts - cand.whistle_ts) <= 2.5
                or cand.snap_ts < last.whistle_ts
            ):
                # Merge into higher confidence or union trigger signals
                if cand.confidence > last.confidence:
                    combined_triggers = list(set(last.trigger_signals + cand.trigger_signals))
                    cand.trigger_signals = combined_triggers
                    merged[-1] = cand
                else:
                    for sig in cand.trigger_signals:
                        if sig not in last.trigger_signals:
                            last.trigger_signals.append(sig)
            else:
                merged.append(cand)

        return merged

    def fuse_boundaries(
        self,
        ocr_down_changes: List[Dict[str, Any]],
        acoustic_events: List[AcousticEvent],
        video_duration: float = 3600.0,
    ) -> List[PlayBoundary]:
        """Perform multimodal fusion combining OCR down changes, whistles, and crowd surges.

        Args:
            ocr_down_changes: List of down transition dicts from ScorebugOCREngine.
            acoustic_events: List of AcousticEvent instances (whistles, crowd surges).
            video_duration: Total video length in seconds for boundary clamping.

        Returns:
            Deduplicated, sorted list of verified PlayBoundary instances.
        """
        whistles = [e for e in acoustic_events if e.event_type == "referee_whistle"]
        surges = [e for e in acoustic_events if e.event_type == "crowd_surge"]

        candidates: List[PlayBoundary] = []

        # Strategy 1: Anchor on referee whistles (highest fidelity play conclusion signal)
        for w in whistles:
            w_ts = w.timestamp
            triggers = ["referee_whistle"]
            conf = w.confidence

            # Look for corroborating crowd surge within 2 seconds of whistle
            has_surge = any(abs(s.timestamp - w_ts) <= 2.5 for s in surges)
            if has_surge:
                triggers.append("crowd_surge")
                conf = min(0.99, conf + 0.15)

            # Look for corroborating OCR down change within [w_ts, w_ts + 12.0s]
            matching_down = next(
                (d for d in ocr_down_changes if 0.0 <= (d.get("timestamp", 0.0) - w_ts) <= 12.0),
                None,
            )
            if matching_down:
                triggers.append("ocr_down_change")
                conf = min(0.99, conf + 0.20)

            # Snap estimation: typically 4-8s prior to whistle
            # If a prior down change or whistle occurred recently, respect the separation
            estimated_duration = self.default_play_duration
            snap_ts = max(0.0, w_ts - estimated_duration)

            pre_snap_start = max(0.0, snap_ts - self.pre_snap_buffer)
            post_play_end = min(video_duration, w_ts + self.post_play_buffer)

            cand = PlayBoundary(
                play_id="",
                snap_ts=round(snap_ts, 3),
                whistle_ts=round(w_ts, 3),
                pre_snap_start_ts=round(pre_snap_start, 3),
                post_play_end_ts=round(post_play_end, 3),
                confidence=round(conf, 3),
                trigger_signals=triggers,
            )
            candidates.append(cand)

        # Strategy 2: For OCR down changes that had no whistle (e.g. whistle obscured by stadium roar)
        for down_event in ocr_down_changes:
            down_ts = float(down_event.get("timestamp", 0.0))

            # Check if this down change is already paired with an existing whistle candidate
            already_paired = any(
                0.0 <= (down_ts - c.whistle_ts) <= 12.0
                for c in candidates
                if "referee_whistle" in c.trigger_signals
            )

            if not already_paired:
                # Down changes typically display on HUD ~5.0s after play ends
                inferred_whistle_ts = max(1.0, down_ts - 5.0)
                inferred_snap_ts = max(0.0, inferred_whistle_ts - self.default_play_duration)

                triggers = ["ocr_down_change"]
                conf = 0.65  # lower baseline confidence without acoustic whistle

                # Check for nearby crowd surge
                has_surge = any(abs(s.timestamp - inferred_whistle_ts) <= 3.0 for s in surges)
                if has_surge:
                    triggers.append("crowd_surge")
                    conf += 0.15

                pre_snap_start = max(0.0, inferred_snap_ts - self.pre_snap_buffer)
                post_play_end = min(video_duration, inferred_whistle_ts + self.post_play_buffer)

                cand = PlayBoundary(
                    play_id="",
                    snap_ts=round(inferred_snap_ts, 3),
                    whistle_ts=round(inferred_whistle_ts, 3),
                    pre_snap_start_ts=round(pre_snap_start, 3),
                    post_play_end_ts=round(post_play_end, 3),
                    confidence=round(conf, 3),
                    trigger_signals=triggers,
                )
                candidates.append(cand)

        # Deduplicate overlapping candidates
        deduped = self.deduplicate_boundaries(candidates)

        # Filter invalid durations
        valid_boundaries: List[PlayBoundary] = []
        for b in deduped:
            if self.min_play_duration <= b.duration <= self.max_play_duration:
                valid_boundaries.append(b)

        # Assign sequential play IDs
        final_boundaries: List[PlayBoundary] = []
        for idx, b in enumerate(valid_boundaries, start=1):
            b.play_id = f"play_{idx:03d}"
            final_boundaries.append(b)

        logger.info(
            f"Fused {len(final_boundaries)} verified play boundaries from "
            f"{len(whistles)} whistles, {len(surges)} surges, and {len(ocr_down_changes)} down updates."
        )
        return final_boundaries
