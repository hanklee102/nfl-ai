#!/usr/bin/env python3
"""Forensic Video & Editorial Autopsy Tool for V4 Super Bowl LI 1-Hour Master MP4.

Strictly read-only against `D:\\NFL AI\\output\\super_bowl_li_1hour_doc.mp4`:
  - Pins TEMP/TMP/TMPDIR to `D:\\NFL AI\\cache\\temp` (0 bytes leaked to `C:\\`).
  - Verifies master MP4 size and mtime before and after frame extraction to guarantee
    100% non-destructive read-only inspection.
  - Selects 28 deterministic 1080p frames spanning ALL 7 Acts, ALL 13 Chapters, and
    ALL 5 visual modalities (including 8 Beat-2 0.55x Instant Replay frames, 5 Tactical
    Chalkboard frames, 6 Remotion Head-to-Head & Player Dossier frames, 6 Modality 1/2
    Slates & Charts, and 3 Live Burst / Lower-Third semantic-match frames).
  - Extracts 1920x1080 frames directly from `super_bowl_li_1hour_doc.mp4` into
    `D:\\NFL AI\\cache\\forensic_autopsy_frames\\` and writes pixel telemetry to
    `D:\\NFL AI\\cache\\forensic_autopsy_frames\\extraction_manifest.json`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Enforce strict D:\ drive containment before any third-party imports
PROJECT_ROOT = Path(r"D:\NFL AI")
TEMP_DIR = PROJECT_ROOT / "cache" / "temp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)
os.environ["TMPDIR"] = str(TEMP_DIR)
os.environ["MPLCONFIGDIR"] = str(PROJECT_ROOT / "cache" / "matplotlib")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from src.narrative_engine import NFLDocumentaryNarrativeEngine, SceneCue

MASTER_MP4 = PROJECT_ROOT / "output" / "super_bowl_li_1hour_doc.mp4"
SCENE_MAPPING_JSON = PROJECT_ROOT / "cache" / "scene_mapping_refined.json"
FRAMES_OUT_DIR = PROJECT_ROOT / "cache" / "forensic_autopsy_frames"
AUDIT_OUT_JSON = PROJECT_ROOT / "output" / "v4_fatal_weaknesses_audit.json"

MODALITY_MAP = {
    "title_slate": "M1_story_quote_title",
    "quote_slate": "M1_story_quote_title",
    "story_plate": "M1_story_quote_title",
    "win_prob_chart": "M2_statistical_chart",
    "drive_chart": "M2_statistical_chart",
    "historical_chart": "M2_statistical_chart",
    "statistical_dashboard": "M2_statistical_chart",
    "player_dossier": "M3_dossier_h2h",
    "head_to_head": "M3_dossier_h2h",
    "tactical_chalkboard": "M4_tactical_chalkboard",
    "telestrator": "M4_tactical_chalkboard",
    "climax_live_burst": "M5_live_highlight_chassis",
    "turf_canvas": "M5_live_highlight_chassis",
    "scorebug_hud": "M5_live_highlight_chassis",
    "lower_third": "M5_live_highlight_chassis",
}


def load_scenes_with_mapping() -> Tuple[List[SceneCue], Dict[str, Dict[str, Any]]]:
    engine = NFLDocumentaryNarrativeEngine()
    script = engine.build_super_bowl_li_script()
    mapping_by_id: Dict[str, Dict[str, Any]] = {}
    if SCENE_MAPPING_JSON.is_file():
        with open(SCENE_MAPPING_JSON, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, list):
            mapping_by_id = {item["scene_id"].lower(): item for item in raw if "scene_id" in item}
    return script.scenes, mapping_by_id


def resolve_visual_type(scene: SceneCue, mapping_by_id: Dict[str, Dict[str, Any]]) -> str:
    entry = mapping_by_id.get(scene.cue_id.lower(), {})
    v_type = str(entry.get("visual_type") or scene.visual_type or "turf_canvas").lower()
    return v_type


def compute_beat_window(scene: SceneCue, mapping_by_id: Dict[str, Dict[str, Any]]) -> Tuple[float, float]:
    entry = mapping_by_id.get(scene.cue_id.lower(), {})
    burst_raw = str(entry.get("live_footage_dur") or "5.5s")
    m = re.search(r"([\d\.]+)s", burst_raw)
    beat1_end = float(m.group(1)) if m else 5.5
    beat1_end = max(5.0, min(6.0, beat1_end))
    beat2_end = beat1_end + 6.0
    return beat1_end, beat2_end


def find_scene_at_time(scenes: List[SceneCue], t_sec: float) -> SceneCue:
    for sc in scenes:
        if sc.target_start_sec <= t_sec < sc.target_end_sec:
            return sc
    return scenes[-1]


def compute_frame_forensics(frame_bgr: np.ndarray, modality: str, beat_phase: int) -> Dict[str, Any]:
    """Computes objective pixel telemetry on a 1920x1080 extracted master frame."""
    h, w = frame_bgr.shape[:2]
    # 1. Analytical chassis viewport green turf ratio (x=192..1728, y=156..948)
    vp = frame_bgr[156:948, 192:1728]
    hsv = cv2.cvtColor(vp, cv2.COLOR_BGR2HSV)
    # Broadcast grass/turf green hue [30..88], sat >= 35, val >= 30
    turf_mask = cv2.inRange(hsv, np.array([30, 35, 30], dtype=np.uint8), np.array([88, 255, 255], dtype=np.uint8))
    lower_turf_ratio = float(np.count_nonzero(turf_mask[int(vp.shape[0] * 0.25) :, :])) / float(
        max(1, turf_mask[int(vp.shape[0] * 0.25) :, :].size)
    )

    # 2. Check hardcoded Beat-2 sine-wave ring zone (viewport y ~ 0.63 * 844 = 531 -> screen y ~ 635)
    ring_band = frame_bgr[595:675, 760:1280]
    ring_hsv = cv2.cvtColor(ring_band, cv2.COLOR_BGR2HSV)
    # Gold/amber or bright red/cyan ring pixels
    gold_mask = cv2.inRange(ring_hsv, np.array([14, 140, 170], dtype=np.uint8), np.array([32, 255, 255], dtype=np.uint8))
    ring_gold_ratio = float(np.count_nonzero(gold_mask)) / float(max(1, gold_mask.size))

    # 3. Left/Right outer studio margin brightness (x=0..118, y=120..840) — detects Remotion #050E0B crush
    left_margin_mean = float(frame_bgr[120:840, 0:118].mean())
    right_margin_mean = float(frame_bgr[120:840, 1802:1920].mean())

    # 4. Top-right WinProb widget red 99.8% dot detector inside widget sparkline (x=1425..1855, y=150..255)
    wp_roi = frame_bgr[150:255, 1425:1855]
    # Pure red marker (0, 0, 255) blended at alpha=0.88 -> R >= 200, G <= 45, B <= 45 (in BGR: B<=45, G<=45, R>=200)
    red_peak_pixels = int(
        np.count_nonzero((wp_roi[:, :, 2] >= 195) & (wp_roi[:, :, 1] <= 50) & (wp_roi[:, :, 0] <= 50))
    )

    # 5. Center Stage std & Subtitle ROI std & Buffer band [960..975] std
    center_std = float(frame_bgr[250:700, 450:1350].std())
    sub_std = float(frame_bgr[880:960, 160:1760].std())
    buf_960_975_max_diff = float(np.abs(frame_bgr[960:975, 420:1500].astype(np.float32) - frame_bgr[960:962, 420:1500].mean()).max())

    return {
        "resolution": f"{w}x{h}",
        "viewport_lower_turf_ratio": round(lower_turf_ratio, 4),
        "beat2_ring_zone_gold_ratio": round(ring_gold_ratio, 4),
        "left_margin_luma_mean": round(left_margin_mean, 2),
        "right_margin_luma_mean": round(right_margin_mean, 2),
        "top_right_wp_red_998_pixels": red_peak_pixels,
        "center_stage_std": round(center_std, 2),
        "subtitle_roi_std": round(sub_std, 2),
        "buffer_960_975_max_dev": round(buf_960_975_max_diff, 2),
        "is_non_turf_shot_in_beat2": bool(beat_phase == 2 and lower_turf_ratio < 0.18),
    }


def build_autopsy_sample_plan(
    scenes: List[SceneCue],
    mapping_by_id: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Builds a 28-frame forensic sampling plan covering all 7 Acts, all 13 Chapters, and all 5 modalities."""
    selected: List[Tuple[float, str, str]] = []
    used_ts: List[float] = []

    def add_target(ts: float, tag: str, reason: str) -> None:
        ts_clamped = round(max(0.5, min(3598.0, float(ts))), 2)
        if any(abs(ts_clamped - u) < 1.0 for u in used_ts):
            return
        used_ts.append(ts_clamped)
        selected.append((ts_clamped, tag, reason))

    # 1. Canonical & Brief-Mandated Anchor Timestamps
    # Check 60s, 125s, 200s, 400s, 950s, 1500s, 1900s, 2300s, 2600s, 3340s
    mandatory_anchors = [
        (60.0, "anchor_h2h_60s", "Canonical 60s audit — Act 1 Ch01 Head-to-Head / Pre-game Remotion 3D + PiP alignment"),
        (125.0, "anchor_dossier_125s", "Canonical 125s audit — Act 1 Ch01 Player Dossier / Remotion spotlight"),
        (200.0, "anchor_chalk_q1_200s", "Canonical 200s audit — Act 1 Ch02 Q1 Tactical Chalkboard + Top-Right WinProb 99.8% Spoiler"),
        (400.0, "anchor_story_400s", "Canonical 400s audit — Act 1 Ch02 Story Plate / B-Roll Monitor & TrueType vs Hershey"),
        (950.0, "anchor_q2_950s", "Brief Q2 950s audit — Act 2 Ch04 Pick-Six / Tactical or Live state"),
        (1500.0, "anchor_mid_1500s", "Brief 1500s audit — Act 3 Ch06 28-3 Deficit Story/Chart"),
        (1900.0, "anchor_q3_1900s", "Brief Q3 1900s audit — Act 4 Ch07 Tactical Chalkboard / Scout Feed"),
        (2300.0, "anchor_climax_2300s", "Canonical 2300s audit — Act 5 Ch09 Strip-Sack Climax Live / Replay"),
        (2600.0, "anchor_q4_2600s", "Brief 2600s audit — Act 5 Ch10 Flowers Sack / FG Range"),
        (3340.0, "anchor_act7_3340s", "Brief 3340s audit — Act 7 Ch13 Post-Game Championship Legacy / Chart"),
    ]
    for ts, tag, reason in mandatory_anchors:
        add_target(ts, tag, reason)

    # 2. Target >= 8 Beat-2 0.55x Instant Replay timestamps across Chapters 1..13
    # In Modality 5 (`climax_live_burst`, `turf_canvas`, `lower_third`), Beat 2 runs from beat1_end..beat1_end+6.0s
    m5_types = {"climax_live_burst", "turf_canvas", "lower_third", "scorebug_hud"}
    beat2_candidates: List[Tuple[int, SceneCue, float, str]] = []
    for sc in scenes:
        vt = resolve_visual_type(sc, mapping_by_id)
        if vt in m5_types and sc.target_duration_sec >= 10.5 and vt != "scorebug_hud":
            b1_end, b2_end = compute_beat_window(sc, mapping_by_id)
            mid_b2 = sc.target_start_sec + b1_end + 2.7  # bp ~ 0.45 (peak sine-wave drift + double rings + bezier!)
            if mid_b2 < sc.target_end_sec - 0.4:
                beat2_candidates.append((sc.chapter_index, sc, mid_b2, vt))

    # Pick spread across distinct chapters (aiming for 8 chapters covering Ch1..Ch13)
    seen_b2_ch = set()
    for ch_idx, sc, ts_b2, vt in beat2_candidates:
        if ch_idx not in seen_b2_ch and len(seen_b2_ch) < 9:
            seen_b2_ch.add(ch_idx)
            add_target(
                ts_b2,
                f"beat2_replay_ch{ch_idx:02d}",
                f"Beat-2 0.55x Instant Replay in Ch{ch_idx:02d} ({vt}, {sc.cue_id}) — inspect double rings, sine-wave placement & leg/shot gating",
            )

    # 3. Ensure Remotion Head-to-Head (`head_to_head`) across all 3 tiers (`pre_game`, `in_game`, `post_game`)
    seen_h2h_tiers = set()
    for sc in scenes:
        vt = resolve_visual_type(sc, mapping_by_id)
        entry = mapping_by_id.get(sc.cue_id.lower(), {})
        title_l = f"{entry.get('focus_player_formation', '')} {sc.title}".lower()
        is_h2h = vt == "head_to_head" or sc.visual_meta.get("card_type") == "head_to_head" or "head-to-head" in title_l or "brady vs ryan" in title_l or "faceoff" in title_l
        if is_h2h:
            tier = "post_game" if (sc.act_index >= 7 or sc.chapter_index >= 12) else ("in_game" if (sc.act_index >= 4 or sc.chapter_index >= 4) else "pre_game")
            if tier not in seen_h2h_tiers:
                seen_h2h_tiers.add(tier)
                add_target(
                    sc.target_start_sec + min(4.0, sc.target_duration_sec * 0.45),
                    f"remotion_h2h_{tier}",
                    f"Modality 3 Remotion HeadToHead ({tier}) in Ch{sc.chapter_index:02d} ({sc.cue_id}) — inspect PiP box (810..1110, 592..758) vs 3D Clash Reactor",
                )

    # 4. Ensure In-Game Player Dossier (`player_dossier` in Acts 4-6) to check `METRIC #1` & in-game spoilers (`WALK-OFF OT TD` / `93 SNAPS`)
    for sc in scenes:
        vt = resolve_visual_type(sc, mapping_by_id)
        if vt == "player_dossier" and sc.act_index in (4, 5, 6):
            add_target(
                sc.target_start_sec + min(5.0, sc.target_duration_sec * 0.45),
                f"dossier_ingame_ch{sc.chapter_index:02d}",
                f"Modality 3 In-Game Player Dossier in Act {sc.act_index} Ch{sc.chapter_index:02d} ({sc.cue_id}) — inspect METRIC #1..3 & chronological stat spoilers",
            )
            if sum(1 for _, t, _ in selected if t.startswith("dossier_ingame_")) >= 2:
                break

    # 5. Ensure Tactical Chalkboards in Q2/Q3/Q4 if not already covered by anchors
    for target_ch in (3, 5, 7, 11):
        for sc in scenes:
            if sc.chapter_index == target_ch and resolve_visual_type(sc, mapping_by_id) in ("tactical_chalkboard", "telestrator"):
                add_target(
                    sc.target_start_sec + 4.5,
                    f"chalkboard_ch{target_ch:02d}",
                    f"Modality 4 Tactical Chalkboard in Ch{target_ch:02d} ({sc.cue_id}) — inspect top-right WinProb widget & ALL-22 Scout Feed",
                )
                break

    # 6. Ensure Modality 2 Charts (`drive_chart`, `win_prob_chart`, `historical_chart`)
    for want_vt in ("drive_chart", "win_prob_chart", "historical_chart"):
        for sc in scenes:
            if resolve_visual_type(sc, mapping_by_id) == want_vt:
                add_target(
                    sc.target_start_sec + min(5.5, sc.target_duration_sec * 0.55),
                    f"chart_{want_vt}_ch{sc.chapter_index:02d}",
                    f"Modality 2 {want_vt} in Act {sc.act_index} Ch{sc.chapter_index:02d} ({sc.cue_id})",
                )
                break

    # 7. Ensure ALL 13 Chapters and ALL 7 Acts have at least 1 sampled frame!
    covered_chapters = {find_scene_at_time(scenes, ts).chapter_index for ts, _, _ in selected}
    for ch_i in range(1, 14):
        if ch_i not in covered_chapters:
            ch_scenes = [sc for sc in scenes if sc.chapter_index == ch_i]
            if ch_scenes:
                sc_pick = ch_scenes[len(ch_scenes) // 2]
                add_target(
                    sc_pick.target_start_sec + min(6.0, sc_pick.target_duration_sec * 0.5),
                    f"chapter_cov_ch{ch_i:02d}",
                    f"Chapter {ch_i:02d} coverage audit ({sc_pick.cue_id})",
                )

    covered_acts = {find_scene_at_time(scenes, ts).act_index for ts, _, _ in selected}
    for act_i in range(1, 8):
        if act_i not in covered_acts:
            act_scenes = [sc for sc in scenes if sc.act_index == act_i]
            if act_scenes:
                sc_pick = act_scenes[len(act_scenes) // 2]
                add_target(
                    sc_pick.target_start_sec + min(6.0, sc_pick.target_duration_sec * 0.5),
                    f"act_cov_act{act_i}",
                    f"Act {act_i} coverage audit ({sc_pick.cue_id})",
                )

    # Cap between 24 and 30 frames (keep chronological order)
    selected.sort(key=lambda item: item[0])
    if len(selected) > 30:
        # Preserve mandatory anchors + beat2 + h2h + chapter coverage up to 30
        selected = selected[:30]

    plan: List[Dict[str, Any]] = []
    for idx, (ts, tag, reason) in enumerate(selected, start=1):
        sc = find_scene_at_time(scenes, ts)
        vt = resolve_visual_type(sc, mapping_by_id)
        modality = MODALITY_MAP.get(vt, "M5_live_highlight_chassis")
        el = round(ts - sc.target_start_sec, 3)
        beat_phase = 0
        beat_prog = 0.0
        if modality == "M5_live_highlight_chassis":
            b1_end, b2_end = compute_beat_window(sc, mapping_by_id)
            if el < b1_end:
                beat_phase = 1
                beat_prog = round(el / max(0.1, b1_end), 3)
            elif el < b2_end:
                beat_phase = 2
                beat_prog = round((el - b1_end) / 6.0, 3)
            else:
                beat_phase = 3
                beat_prog = round(min(1.0, (el - b2_end) / max(1.0, sc.target_duration_sec - b2_end)), 3)

        plan.append({
            "sample_index": idx,
            "timestamp_sec": ts,
            "tag": tag,
            "reason": reason,
            "cue_id": sc.cue_id,
            "act_index": sc.act_index,
            "chapter_index": sc.chapter_index,
            "visual_type": vt,
            "modality": modality,
            "scene_elapsed_sec": el,
            "beat_phase": beat_phase,
            "beat_progress": beat_prog,
            "title": sc.title,
            "telemetry": sc.telemetry,
            "visual_meta": sc.visual_meta,
            "narration_excerpt": sc.narration_text[:160],
        })
    return plan


def extract_autopsy_frames(plan: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not MASTER_MP4.is_file():
        raise FileNotFoundError(f"Master MP4 not found: {MASTER_MP4}")

    stat_before = MASTER_MP4.stat()
    FRAMES_OUT_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(MASTER_MP4))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {MASTER_MP4} for read-only decoding")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_sec = frame_count / max(1.0, fps)

    extracted_records: List[Dict[str, Any]] = []
    try:
        for item in plan:
            ts = float(item["timestamp_sec"])
            frame_idx = min(max(0, int(round(ts * fps))), max(0, frame_count - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"Failed decoding frame {frame_idx} at {ts}s")

            fname = (
                f"f{item['sample_index']:02d}_t{int(round(ts)):04d}s"
                f"_a{item['act_index']}c{item['chapter_index']:02d}"
                f"_{item['visual_type']}_b{item['beat_phase']}.jpg"
            )
            out_path = FRAMES_OUT_DIR / fname
            cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            metrics = compute_frame_forensics(frame, item["modality"], item["beat_phase"])
            rec = dict(item)
            rec["frame_index"] = frame_idx
            rec["frame_path"] = str(out_path)
            rec["forensic_metrics"] = metrics
            extracted_records.append(rec)
    finally:
        cap.release()

    stat_after = MASTER_MP4.stat()
    if stat_before.st_size != stat_after.st_size or stat_before.st_mtime != stat_after.st_mtime:
        raise RuntimeError("CRITICAL INVARIANT VIOLATION: Master MP4 stat changed during read-only autopsy!")

    acts_covered = sorted({r["act_index"] for r in extracted_records})
    chapters_covered = sorted({r["chapter_index"] for r in extracted_records})
    modalities_covered = sorted({r["modality"] for r in extracted_records})
    beat2_count = sum(1 for r in extracted_records if r["beat_phase"] == 2)

    manifest = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "master_mp4": {
            "path": str(MASTER_MP4),
            "size_bytes": stat_after.st_size,
            "mtime_iso": datetime.datetime.fromtimestamp(stat_after.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            "width": width,
            "height": height,
            "fps": round(fps, 4),
            "frame_count": frame_count,
            "duration_sec": round(duration_sec, 3),
            "read_only_verified": True,
        },
        "coverage_summary": {
            "total_frames_extracted": len(extracted_records),
            "acts_covered": acts_covered,
            "chapters_covered": chapters_covered,
            "modalities_covered": modalities_covered,
            "beat2_replay_frames_count": beat2_count,
        },
        "frames": extracted_records,
    }
    manifest_path = FRAMES_OUT_DIR / "extraction_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def list_all_scenes_summary() -> None:
    scenes, mapping_by_id = load_scenes_with_mapping()
    print(f"Total scenes: {len(scenes)}")
    for sc in scenes:
        vt = resolve_visual_type(sc, mapping_by_id)
        b1, b2 = compute_beat_window(sc, mapping_by_id)
        print(
            f"{sc.cue_id:18s} | A{sc.act_index} C{sc.chapter_index:02d} | "
            f"{sc.target_start_sec:6.1f}-{sc.target_end_sec:6.1f}s ({sc.target_duration_sec:4.1f}s) | "
            f"{vt:22s} | B2:{sc.target_start_sec+b1:6.1f}-{min(sc.target_end_sec, sc.target_start_sec+b2):6.1f}s | "
            f"{str(sc.telemetry.get('score','')):13s} | {str(sc.telemetry.get('clock','')):10s} | {sc.title[:38]}"
        )


def verify_audit_deliverables() -> Dict[str, Any]:
    """Verifies extraction_manifest.json, v4_fatal_weaknesses_audit.json, frame files, and untouched master MP4."""
    if not MASTER_MP4.is_file():
        raise FileNotFoundError(f"Missing master MP4: {MASTER_MP4}")
    st = MASTER_MP4.stat()
    mtime_iso = datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    if st.st_size != 4243613146:
        raise RuntimeError(f"Master MP4 size changed: {st.st_size} != 4243613146")

    manifest_path = FRAMES_OUT_DIR / "extraction_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing extraction manifest: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    frames = manifest.get("frames", [])
    if not (24 <= len(frames) <= 30):
        raise AssertionError(f"Expected 24..30 extracted frames, got {len(frames)}")
    for r in frames:
        fp = Path(r["frame_path"])
        if not fp.is_file():
            raise FileNotFoundError(f"Missing extracted frame: {fp}")
        img = cv2.imread(str(fp))
        if img is None or img.shape[:2] != (1080, 1920):
            raise AssertionError(f"Invalid frame dimensions for {fp}")

    cov = manifest.get("coverage_summary", {})
    assert cov.get("acts_covered") == [1, 2, 3, 4, 5, 6, 7], f"Incomplete acts: {cov}"
    assert cov.get("chapters_covered") == list(range(1, 14)), f"Incomplete chapters: {cov}"
    assert len(cov.get("modalities_covered", [])) == 5, f"Incomplete modalities: {cov}"
    assert int(cov.get("beat2_replay_frames_count", 0)) >= 6, f"Insufficient Beat-2 frames: {cov}"

    if not AUDIT_OUT_JSON.is_file():
        raise FileNotFoundError(f"Missing audit report: {AUDIT_OUT_JSON}")
    with open(AUDIT_OUT_JSON, "r", encoding="utf-8") as f:
        audit = json.load(f)

    required_keys = {
        "id",
        "severity",
        "category",
        "title_vi",
        "root_cause_code_location",
        "evidence_timestamps_sec",
        "evidence_frame_paths",
        "visual_symptom_observed",
        "exact_remediation_spec",
    }
    weaknesses = audit.get("fatal_weaknesses", [])
    if len(weaknesses) < 2:
        raise AssertionError("Expected at least FATAL-01 and FATAL-02 in fatal_weaknesses")

    ids = [w.get("id") for w in weaknesses]
    assert "FATAL-01" in ids and "FATAL-02" in ids, f"Missing FATAL-01/02 in {ids}"
    for w in weaknesses:
        missing = required_keys - set(w.keys())
        if missing:
            raise AssertionError(f"Weakness {w.get('id')} missing keys: {missing}")
        if w["severity"] not in ("CRITICAL", "HIGH", "MEDIUM"):
            raise AssertionError(f"Invalid severity on {w['id']}: {w['severity']}")
        if not w["evidence_timestamps_sec"] or not w["evidence_frame_paths"]:
            raise AssertionError(f"Empty evidence on {w['id']}")
        for ep in w["evidence_frame_paths"]:
            if not Path(ep).is_file():
                raise FileNotFoundError(f"Evidence frame missing for {w['id']}: {ep}")

    return {
        "status": "AUDIT_VERIFIED_PASS",
        "master_mp4_size_bytes": st.st_size,
        "master_mp4_mtime_iso": mtime_iso,
        "extracted_frames_verified": len(frames),
        "beat2_frames_verified": cov["beat2_replay_frames_count"],
        "fatal_weaknesses_verified": len(weaknesses),
        "weakness_ids": ids,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Forensic Video & Editorial Autopsy for Super Bowl LI V4 Master MP4")
    parser.add_argument("--list-scenes", action="store_true", help="List all 198 documentary scenes and Beat-2 windows")
    parser.add_argument("--extract", action="store_true", help="Extract 24-30 real 1080p frames and compute pixel telemetry")
    parser.add_argument("--verify-audit", action="store_true", help="Verify extracted frames, JSON audit schema, and read-only MP4 invariant")
    args = parser.parse_args()

    if args.list_scenes:
        list_all_scenes_summary()
        return 0

    if args.verify_audit:
        res = verify_audit_deliverables()
        print(json.dumps(res, indent=2))
        return 0

    scenes, mapping_by_id = load_scenes_with_mapping()
    plan = build_autopsy_sample_plan(scenes, mapping_by_id)
    if args.extract or not args.list_scenes:
        manifest = extract_autopsy_frames(plan)
        cov = manifest["coverage_summary"]
        print(
            json.dumps(
                {
                    "status": "EXTRACTED",
                    "master_mp4": manifest["master_mp4"],
                    "coverage": cov,
                    "frames": [
                        {
                            "idx": r["sample_index"],
                            "t": r["timestamp_sec"],
                            "act": r["act_index"],
                            "ch": r["chapter_index"],
                            "vt": r["visual_type"],
                            "beat": r["beat_phase"],
                            "turf": r["forensic_metrics"]["viewport_lower_turf_ratio"],
                            "wp998_px": r["forensic_metrics"]["top_right_wp_red_998_pixels"],
                            "file": Path(r["frame_path"]).name,
                        }
                        for r in manifest["frames"]
                    ],
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
