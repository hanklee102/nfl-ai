r"""Empirical Verification & Adversarial Stress Suite for Milestone 4.
Author: challenger_m4_v3_1 (Empirical Challenger)
Target: D:\NFL AI\output\super_bowl_li_1hour_doc.mp4
"""

import json
import os
from pathlib import Path
import re
import subprocess
import unittest
import cv2
import numpy as np

class ChallengerM4V3EmpiricalTest(unittest.TestCase):
    MASTER_VIDEO = Path(r"D:\NFL AI\output\super_bowl_li_1hour_doc.mp4")
    MANIFEST_FILE = Path(r"D:\NFL AI\cache\tts\manifest.json")
    QC_REPORT_FILE = Path(r"D:\NFL AI\output\qc_report.json")
    AUDIO_BED_DIR = Path(r"D:\NFL AI\cache\video_chunks\audio")

    @classmethod
    def setUpClass(cls):
        assert cls.MASTER_VIDEO.is_file(), f"Master video not found at {cls.MASTER_VIDEO}"
        assert cls.MANIFEST_FILE.is_file(), f"TTS manifest not found at {cls.MANIFEST_FILE}"

    def test_01_probe_container_and_streams_duration(self):
        """Probe master video container, video stream, and audio stream durations."""
        cmd = [
            "ffprobe", "-v", "quiet", "-print_format", "json",
            "-show_format", "-show_streams",
            str(self.MASTER_VIDEO)
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(res.stdout)

        fmt = data["format"]
        streams = data["streams"]
        v_stream = next(s for s in streams if s["codec_type"] == "video")
        a_stream = next(s for s in streams if s["codec_type"] == "audio")

        fmt_dur = float(fmt["duration"])
        v_dur = float(v_stream["duration"])
        a_dur = float(a_stream["duration"])

        print(f"\n[PROBE 1] Durations: Container={fmt_dur:.4f}s, Video={v_dur:.4f}s, Audio={a_dur:.4f}s")
        print(f"[PROBE 1] Deltas from 3600.0s: Container={abs(fmt_dur - 3600.0):.4f}s, Video={abs(v_dur - 3600.0):.4f}s, Audio={abs(a_dur - 3600.0):.4f}s")
        print(f"[PROBE 1] AV Sync delta: {abs(v_dur - a_dur):.6f}s")

        # Confirm delta <= 0.5s from 3600.0s
        self.assertLessEqual(abs(fmt_dur - 3600.0), 0.5, f"Container duration delta exceeds 0.5s: {abs(fmt_dur - 3600.0):.4f}s")
        self.assertLessEqual(abs(v_dur - 3600.0), 0.5, f"Video stream duration delta exceeds 0.5s: {abs(v_dur - 3600.0):.4f}s")
        self.assertLessEqual(abs(a_dur - 3600.0), 0.5, f"Audio stream duration delta exceeds 0.5s: {abs(a_dur - 3600.0):.4f}s")
        self.assertLessEqual(abs(v_dur - a_dur), 0.1, f"AV desync exceeds 0.1s: {abs(v_dur - a_dur):.4f}s")

        # Stream specs
        self.assertEqual(int(v_stream["width"]), 1920)
        self.assertEqual(int(v_stream["height"]), 1080)
        self.assertEqual(v_stream["codec_name"], "h264")
        self.assertEqual(v_stream["pix_fmt"], "yuv420p")
        self.assertEqual(a_stream["codec_name"], "aac")
        self.assertEqual(int(a_stream["sample_rate"]), 48000)
        self.assertEqual(int(a_stream["channels"]), 2)

    def test_02_ebur128_loudness_and_true_peak(self):
        """Execute empirical EBU R128 loudness measurement using FFmpeg ebur128 filter."""
        # Using ebur128 filter directly via FFmpeg with -vn for fast audio-only decoding
        cmd = [
            "ffmpeg", "-nostats", "-vn", "-i", str(self.MASTER_VIDEO),
            "-filter_complex", "ebur128=peak=true",
            "-f", "null", "-"
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        stderr = res.stderr

        # Extract Summary from stderr
        summary_match = re.search(
            r"Summary:\s+Integrated loudness:\s+I:\s+([-\d.]+)\s+LUFS.*?"
            r"Threshold:\s+([-\d.]+)\s+LUFS.*?"
            r"Loudness range:\s+LRA:\s+([-\d.]+)\s+LU.*?"
            r"True peak:\s+Peak:\s+([-\d.]+)\s+dBFS",
            stderr, re.DOTALL
        )
        self.assertIsNotNone(summary_match, f"Failed to parse EBU R128 summary from FFmpeg output:\n{stderr[-1000:]}")
        integrated_lufs = float(summary_match.group(1))
        threshold_lufs = float(summary_match.group(2))
        lra_lu = float(summary_match.group(3))
        true_peak_dbfs = float(summary_match.group(4))

        print(f"\n[PROBE 2] EBU R128 Empirical Measurement:")
        print(f"  Integrated Loudness: {integrated_lufs:.2f} LUFS (Target: -16.0 +/- 1.0 LUFS)")
        print(f"  True Peak: {true_peak_dbfs:.2f} dBFS (Ceiling: <= -1.5 dBFS)")
        print(f"  Loudness Range (LRA): {lra_lu:.2f} LU")
        print(f"  Threshold: {threshold_lufs:.2f} LUFS")

        # Verify broadcast acceptance
        self.assertGreaterEqual(integrated_lufs, -17.0, f"Audio too quiet: {integrated_lufs:.2f} LUFS < -17.0")
        self.assertLessEqual(integrated_lufs, -15.0, f"Audio too loud: {integrated_lufs:.2f} LUFS > -15.0")
        self.assertLessEqual(true_peak_dbfs, -1.5, f"True peak clips ceiling: {true_peak_dbfs:.2f} dBFS > -1.5")

    def test_03_silence_dead_air_detection_all_3600s(self):
        """Execute empirical silence/dead-air scan across all 3,600s using silencedetect filter."""
        # Detect any silence with noise <= -45dB and duration > 1.0s, with -vn for fast audio decoding
        cmd = [
            "ffmpeg", "-nostats", "-vn", "-i", str(self.MASTER_VIDEO),
            "-af", "silencedetect=noise=-45dB:d=1.0",
            "-f", "null", "-"
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        stderr = res.stderr

        # Extract silence intervals: silence_start, silence_end, silence_duration
        starts = [float(m) for m in re.findall(r"silence_start:\s+([-\d.]+)", stderr)]
        ends = [float(m) for m in re.findall(r"silence_end:\s+([-\d.]+)", stderr)]
        durs = [float(m) for m in re.findall(r"silence_duration:\s+([-\d.]+)", stderr)]

        excessive_gaps = [d for d in durs if d > 1.0]

        print(f"\n[PROBE 3] Silence Detection (-45dB, d > 1.0s) across 3600s:")
        print(f"  Total silence intervals detected: {len(durs)}")
        print(f"  Total gaps exceeding 1.0s dead-air threshold: {len(excessive_gaps)}")
        if excessive_gaps:
            print(f"  Excessive gaps list: {excessive_gaps}")

        self.assertEqual(len(excessive_gaps), 0, f"Found {len(excessive_gaps)} dead-air silence gaps > 1.0s: {excessive_gaps}")

    def test_04_manifest_tts_engines_and_atempo_checks(self):
        """Adversarial check of manifest.json for 0 tl=en fallback and 0 atempo < 1.0 slowdown."""
        with open(self.MANIFEST_FILE, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        cues = {k: v for k, v in manifest.items() if k != "test_cue"}
        self.assertEqual(len(cues), 198, f"Expected 198 scene cues, got {len(cues)}")

        non_fenrir = []
        fallback_cues = []
        short_cues = []
        raw_durations = []

        for cid, entry in cues.items():
            voice = entry.get("voice", "")
            provider = entry.get("provider", "")
            dur = float(entry.get("duration_sec", 0.0))
            raw_durations.append(dur)

            if voice != "Fenrir":
                non_fenrir.append((cid, voice))
            if provider != "gemini_tts" or "translate" in str(entry).lower() or "tl=en" in str(entry).lower() or "gtts" in str(entry).lower():
                fallback_cues.append((cid, provider, entry))
            if dur < 1.0:
                short_cues.append((cid, dur))

        print(f"\n[PROBE 4] Manifest TTS Audit:")
        print(f"  Total scene cues: {len(cues)}")
        print(f"  Non-Fenrir cues: {len(non_fenrir)}")
        print(f"  Fallback engine cues (tl=en / gtts): {len(fallback_cues)}")
        print(f"  Min cue duration: {min(raw_durations):.2f}s, Max cue duration: {max(raw_durations):.2f}s, Avg: {sum(raw_durations)/len(raw_durations):.2f}s")

        self.assertEqual(len(non_fenrir), 0, f"Found non-Fenrir cues: {non_fenrir}")
        self.assertEqual(len(fallback_cues), 0, f"Found fallback engine cues: {fallback_cues}")
        self.assertEqual(len(short_cues), 0, f"Found abnormally short cues: {short_cues}")

        # Check audio stitching code and audio bed for any slowdown
        # Read src/audio_stitching.py and verify slowdown guard
        stitcher_py = Path(r"D:\NFL AI\src\audio_stitching.py").read_text(encoding="utf-8")
        self.assertIn("allow_slowdown: bool = False", stitcher_py)
        self.assertIn("Slowing audio via atempo < 1.0 is strictly prohibited", stitcher_py)

        # Cross-reference with narrative script to check each cue's speech duration vs target scene duration
        from src.narrative_engine import NFLDocumentaryNarrativeEngine
        script = NFLDocumentaryNarrativeEngine().build_super_bowl_li_script()
        overrun_cues = []
        underrun_cues = []
        for sc in script.scenes:
            cid = sc.cue_id
            m_entry = cues.get(cid)
            if m_entry:
                speech_dur = float(m_entry.get("duration_sec", 0.0))
                scene_dur = sc.target_duration_sec
                ratio = speech_dur / scene_dur
                if ratio > 1.0:
                    overrun_cues.append((cid, speech_dur, scene_dur, ratio))
                else:
                    underrun_cues.append((cid, speech_dur, scene_dur, ratio))

        print(f"  Scenes padded with silence (underrun): {len(underrun_cues)} / {len(script.scenes)}")
        print(f"  Scenes compressed with atempo >= 1.0 (overrun): {len(overrun_cues)} / {len(script.scenes)}")
        if overrun_cues:
            max_overrun = max(overrun_cues, key=lambda x: x[3])
            print(f"  Max overrun compression: {max_overrun[0]} ratio={max_overrun[3]:.3f}x (speech={max_overrun[1]:.2f}s, target={max_overrun[2]:.2f}s)")
            # Verify no extreme compression (> 1.25x)
            for c in overrun_cues:
                self.assertLessEqual(c[3], 1.25, f"Excessive atempo compression for {c[0]}: {c[3]:.3f}x")

    def test_05_narrative_engine_198_scenes_mapping(self):
        """Verify all 198 scenes in src/narrative_engine.py are present, contiguous, and mapped."""
        from src.narrative_engine import NFLDocumentaryNarrativeEngine
        engine = NFLDocumentaryNarrativeEngine()
        script = engine.build_super_bowl_li_script()

        self.assertEqual(len(script.scenes), 198, f"Script does not have 198 scenes: {len(script.scenes)}")

        with open(self.MANIFEST_FILE, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        missing_in_manifest = []
        timeline_gaps = []
        curr_time = 0.0
        total_words = 0

        for i, sc in enumerate(script.scenes):
            cid = sc.cue_id
            if cid not in manifest:
                missing_in_manifest.append(cid)

            # Timeline check
            start = sc.target_start_sec
            dur = sc.target_duration_sec
            if abs(start - curr_time) > 1e-3:
                timeline_gaps.append((i, cid, curr_time, start))
            curr_time += dur

            # Word count
            words = len(sc.narration_text.split())
            total_words += words

        print(f"\n[PROBE 5] Narrative Engine Mapping:")
        print(f"  Script scenes: {len(script.scenes)}")
        print(f"  Total script words: {total_words}")
        print(f"  Missing in manifest: {len(missing_in_manifest)}")
        print(f"  Timeline continuity gaps: {len(timeline_gaps)}")
        print(f"  Calculated timeline end: {curr_time:.3f}s")

        self.assertEqual(len(missing_in_manifest), 0, f"Scenes missing in manifest: {missing_in_manifest}")
        self.assertEqual(len(timeline_gaps), 0, f"Timeline continuity gaps found: {timeline_gaps}")
        self.assertAlmostEqual(curr_time, 3600.0, places=1, msg=f"Timeline duration does not sum to 3600.0s: {curr_time}")
        self.assertGreaterEqual(total_words, 11000)
        self.assertLessEqual(total_words, 12500)

    def test_06_video_master_frame_extraction_audit(self):
        """Extract master frames from output/super_bowl_li_1hour_doc.mp4 and verify visual polish."""
        audit_dir = Path(r"D:\NFL AI\cache\video_chunks\challenger_audit_frames")
        audit_dir.mkdir(parents=True, exist_ok=True)

        timestamps = {
            "p02_58s": 58.0,
            "p03_190s": 190.0,
            "p10_1687s": 1687.0
        }

        frames = {}
        for name, ts in timestamps.items():
            out_img = audit_dir / f"{name}.png"
            cmd = [
                "ffmpeg", "-y", "-ss", str(ts),
                "-i", str(self.MASTER_VIDEO),
                "-vframes", "1",
                "-q:v", "2",
                str(out_img)
            ]
            subprocess.run(cmd, capture_output=True, check=True)
            self.assertTrue(out_img.is_file(), f"Failed to extract frame at {ts}s to {out_img}")
            img = cv2.imread(str(out_img))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape, (1080, 1920, 3))
            frames[name] = img

        # 1. P02 (58s): Chalkboard title banner ROI (y: 92..158, x: 400..1520)
        p02 = frames["p02_58s"]
        banner_roi = p02[92:158, 400:1520]
        banner_mean = float(np.mean(banner_roi))
        print(f"\n[PROBE 6] Visual Frame Audit:")
        print(f"  P02 (58s) Banner ROI Mean Intensity: {banner_mean:.2f} (Threshold: < 85.0)")
        self.assertLess(banner_mean, 85.0, f"P02 title banner mean {banner_mean} >= 85.0 (white yard numerals not occluded)")

        # 2. P03 (190s): Lower third right spill (y: 734..894, x: 940..1000)
        p03 = frames["p03_190s"]
        spill_roi = p03[734:894, 940:1000]
        white_pixels = int(np.count_nonzero((spill_roi[:, :, 0] >= 230) & (spill_roi[:, :, 1] >= 230) & (spill_roi[:, :, 2] >= 230)))
        print(f"  P03 (190s) White Pixels beyond x > 940: {white_pixels} (Threshold: 0)")
        self.assertEqual(white_pixels, 0, f"P03 Player lower third text overflowing right border ({white_pixels} pixels)")

        # 3. P10 (1687s): Brady in-game telemetry
        # Check that scene 93 telemetry in narrative engine is in_game
        from src.narrative_engine import NFLDocumentaryNarrativeEngine
        engine = NFLDocumentaryNarrativeEngine()
        script = engine.build_super_bowl_li_script()
        sc93 = next(s for s in script.scenes if "cue004" in s.cue_id and s.chapter_index == 7)
        print(f"  P10 (1687s) Scene 93 telemetry phase: '{sc93.telemetry.get('telemetry_phase')}', score: '{sc93.telemetry.get('score')}'")
        self.assertEqual(sc93.telemetry.get("telemetry_phase"), "in_game")
        self.assertEqual(sc93.telemetry.get("score"), "NE 9 - ATL 28")

    def test_07_drive_c_leakage(self):
        """Confirm 0 leaked files or bytes on drive C:."""
        c_temp = Path(r"C:\Users\Admin\AppData\Local\Temp")
        leaked = []
        if c_temp.is_dir():
            for f in c_temp.glob("*"):
                name = f.name.lower()
                if any(k in name for k in ["nfl", "super_bowl", "storyboard"]):
                    leaked.append(str(f))

        print(f"\n[PROBE 7] Drive C: Leakage Audit: {len(leaked)} files found")
        self.assertEqual(len(leaked), 0, f"Found files leaked to C: {leaked}")

if __name__ == "__main__":
    unittest.main()
