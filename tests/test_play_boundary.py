"""Unit and Integration Tests for Multimodal Play Boundary Fusion Engine."""

from __future__ import annotations

import unittest

from src.acoustic_detector import AcousticEvent
from src.play_boundary import PlayBoundary, PlayBoundaryFusionEngine


class TestPlayBoundary(unittest.TestCase):
    """Test suite for PlayBoundary and PlayBoundaryFusionEngine."""

    def setUp(self):
        self.engine = PlayBoundaryFusionEngine(
            min_play_duration=2.0,
            max_play_duration=25.0,
            default_play_duration=6.0,
            pre_snap_buffer=5.0,
            post_play_buffer=3.0,
            overlap_iou_threshold=0.30,
        )

    def test_play_boundary_dataclass_and_duration_computation(self):
        """Verify PlayBoundary initializes duration and dictionary conversion."""
        boundary = PlayBoundary(
            play_id="play_001",
            snap_ts=10.0,
            whistle_ts=16.5,
            pre_snap_start_ts=5.0,
            post_play_end_ts=19.5,
            confidence=0.95,
            trigger_signals=["referee_whistle", "ocr_down_change"],
        )
        self.assertEqual(boundary.play_id, "play_001")
        self.assertAlmostEqual(boundary.duration, 6.5)
        self.assertTrue(boundary.is_valid)

        d = boundary.to_dict()
        self.assertEqual(d["play_id"], "play_001")
        self.assertEqual(d["duration"], 6.5)
        self.assertIn("referee_whistle", d["trigger_signals"])

        # Invalid boundary (duration > 30s)
        invalid = PlayBoundary(
            play_id="invalid",
            snap_ts=10.0,
            whistle_ts=55.0,
            pre_snap_start_ts=5.0,
            post_play_end_ts=58.0,
        )
        self.assertFalse(invalid.is_valid)

    def test_calculate_interval_iou(self):
        """Verify 1D IoU calculation logic."""
        # Exact match
        self.assertAlmostEqual(self.engine.calculate_interval_iou((0.0, 10.0), (0.0, 10.0)), 1.0)
        # Disjoint
        self.assertAlmostEqual(self.engine.calculate_interval_iou((0.0, 5.0), (10.0, 15.0)), 0.0)
        # Partial overlap: [0, 10] and [5, 15] -> inter=5, union=15 -> 1/3
        self.assertAlmostEqual(self.engine.calculate_interval_iou((0.0, 10.0), (5.0, 15.0)), 5.0 / 15.0, places=3)

    def test_deduplicate_boundaries(self):
        """Verify overlapping candidate boundaries are deduplicated to the best candidate."""
        cand1 = PlayBoundary(
            play_id="cand1",
            snap_ts=10.0,
            whistle_ts=16.0,
            pre_snap_start_ts=5.0,
            post_play_end_ts=19.0,
            confidence=0.80,
            trigger_signals=["referee_whistle"],
        )
        cand2 = PlayBoundary(
            play_id="cand2",
            snap_ts=10.5,
            whistle_ts=16.2,
            pre_snap_start_ts=5.5,
            post_play_end_ts=19.2,
            confidence=0.95,
            trigger_signals=["ocr_down_change"],
        )
        cand3 = PlayBoundary(
            play_id="cand3",
            snap_ts=50.0,
            whistle_ts=56.0,
            pre_snap_start_ts=45.0,
            post_play_end_ts=59.0,
            confidence=0.85,
            trigger_signals=["referee_whistle"],
        )

        deduped = self.engine.deduplicate_boundaries([cand1, cand2, cand3])
        self.assertEqual(len(deduped), 2)
        # First group merged into cand2 because higher confidence, triggers combined
        self.assertEqual(deduped[0].confidence, 0.95)
        self.assertIn("referee_whistle", deduped[0].trigger_signals)
        self.assertIn("ocr_down_change", deduped[0].trigger_signals)
        # Second boundary remains distinct
        self.assertEqual(deduped[1].snap_ts, 50.0)

    def test_multimodal_fusion_full_triad(self):
        """Verify fusion when Whistle + Down update + Crowd surge all align."""
        whistle_event = AcousticEvent(
            event_type="referee_whistle",
            timestamp=25.0,
            duration=0.4,
            confidence=0.85,
            energy_db=-10.5,
        )
        surge_event = AcousticEvent(
            event_type="crowd_surge",
            timestamp=26.2,
            duration=1.2,
            confidence=0.80,
            energy_db=12.0,
        )
        down_change = {
            "timestamp": 29.5,
            "prev_down": 1,
            "new_down": 2,
            "prev_dist": "10",
            "new_dist": "6",
        }

        boundaries = self.engine.fuse_boundaries(
            ocr_down_changes=[down_change],
            acoustic_events=[whistle_event, surge_event],
            video_duration=300.0,
        )

        self.assertEqual(len(boundaries), 1)
        b = boundaries[0]
        self.assertEqual(b.play_id, "play_001")
        self.assertEqual(b.whistle_ts, 25.0)
        self.assertAlmostEqual(b.snap_ts, 19.0)  # default duration = 6s
        self.assertAlmostEqual(b.pre_snap_start_ts, 14.0)  # 19 - 5s buffer
        self.assertAlmostEqual(b.post_play_end_ts, 28.0)  # 25 + 3s buffer
        self.assertIn("referee_whistle", b.trigger_signals)
        self.assertIn("crowd_surge", b.trigger_signals)
        self.assertIn("ocr_down_change", b.trigger_signals)
        self.assertGreater(b.confidence, 0.90)

    def test_multimodal_fusion_whistle_only(self):
        """Verify play boundary inference from referee whistle without OCR update."""
        whistle_event = AcousticEvent(
            event_type="referee_whistle",
            timestamp=100.0,
            duration=0.35,
            confidence=0.82,
            energy_db=-14.0,
        )
        boundaries = self.engine.fuse_boundaries(
            ocr_down_changes=[],
            acoustic_events=[whistle_event],
            video_duration=300.0,
        )
        self.assertEqual(len(boundaries), 1)
        self.assertEqual(boundaries[0].whistle_ts, 100.0)
        self.assertIn("referee_whistle", boundaries[0].trigger_signals)

    def test_multimodal_fusion_down_change_only(self):
        """Verify play boundary inference from OCR down update when whistle is obscured."""
        down_change = {
            "timestamp": 75.0,
            "prev_down": 2,
            "new_down": 3,
            "prev_dist": "6",
            "new_dist": "1",
        }
        boundaries = self.engine.fuse_boundaries(
            ocr_down_changes=[down_change],
            acoustic_events=[],
            video_duration=300.0,
        )
        self.assertEqual(len(boundaries), 1)
        b = boundaries[0]
        # Inferred whistle = 75 - 5 = 70.0
        self.assertAlmostEqual(b.whistle_ts, 70.0)
        self.assertAlmostEqual(b.snap_ts, 64.0)
        self.assertIn("ocr_down_change", b.trigger_signals)

    def test_multimodal_fusion_chronological_ordering_and_ids(self):
        """Verify multiple plays across a broadcast are ordered chronologically with play_001, play_002, etc."""
        whistles = [
            AcousticEvent("referee_whistle", 150.0, 0.4, 0.85, -12.0),
            AcousticEvent("referee_whistle", 30.0, 0.4, 0.85, -12.0),
            AcousticEvent("referee_whistle", 90.0, 0.4, 0.85, -12.0),
        ]
        boundaries = self.engine.fuse_boundaries(
            ocr_down_changes=[],
            acoustic_events=whistles,
            video_duration=500.0,
        )
        self.assertEqual(len(boundaries), 3)
        self.assertEqual(boundaries[0].play_id, "play_001")
        self.assertEqual(boundaries[0].whistle_ts, 30.0)
        self.assertEqual(boundaries[1].play_id, "play_002")
        self.assertEqual(boundaries[1].whistle_ts, 90.0)
        self.assertEqual(boundaries[2].play_id, "play_003")
        self.assertEqual(boundaries[2].whistle_ts, 150.0)


if __name__ == "__main__":
    unittest.main()
