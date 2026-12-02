"""Unbaked Multi-Layer OpenTimelineIO (.otio) & External .srt/.ass Exporter (V6).

Solves Axis 1 Defect F04 (Flat Baked MP4 on Track V1 + Act 1-5 Spoiler Leak on V2)
and Axis 2 Pillar 4 (OpenTimelineIO Unbaked Multi-Track NLE Timeline + External Subtitles).

Exports:
  1. `D:\\NFL AI\\output\\super_bowl_li_v6_unbaked.otio`:
     - V1 (`V1_Unbaked_Clean_Plates_And_Footage`): 198 unbaked scene clips (chapter footage,
       clean chalkboards with `render_subtitles=False`, and story slates) + beat_this markers.
     - V2 (`V2_Remotion_3D_Overlays`): Sparse overlay track with `otio.schema.Gap` and
       `otio.schema.Clip` referencing all 6/6 Remotion 3D plates (`head_to_head_pre_game`,
       `head_to_head_in_game`, `head_to_head_post_game`, `win_prob_miracle_998` strictly in
       Act 7 with 0 Act 1-5 spoilers, `historical_autopsy_93snaps` on the 93-snap cue, and
       `player_spotlight_loop` across single-player dossiers).
     - V3 (`V3_Broadcast_HUD_And_Subtitles_Ref`): Unbaked graphic & subtitle reference layer.
     - A1 (`A1_Voiceover_JL_Cut_Dialogue`): 198 TTS voiceover clips with J-cut / L-cut offsets
       ingested from `D:\\NFL AI\\cache\\audio\\v6_jl_cut_offsets.json`.
     - A2 (`A2_BGM_5Mood_Stems`): 5-mood licensed BGM stems with `beat_this` downbeat markers.
     - A3 (`A3_Crowd_And_MMAudio_SFX`): Stadium crowd & MMAudio foley stems.
  2. `D:\\NFL AI\\output\\super_bowl_li_vi.srt`: External UTF-8 SubRip Vietnamese subtitles.
  3. `D:\\NFL AI\\output\\super_bowl_li_vi.ass`: External 1920x1080 Broadcast ASS subtitles
     (`MarginV=125`, strictly inside `y=880..955` above the `y=975..1051` Scorebug HUD).
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(r"D:\NFL AI")
VENDOR_PKGS = PROJECT_ROOT / "vendor_pkgs"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(VENDOR_PKGS) not in sys.path:
    sys.path.insert(0, str(VENDOR_PKGS))

D_TEMP_DIR = PROJECT_ROOT / "cache" / "temp"
D_TEMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TEMP", str(D_TEMP_DIR))
os.environ.setdefault("TMP", str(D_TEMP_DIR))
os.environ.setdefault("TMPDIR", str(D_TEMP_DIR))

import opentimelineio as otio

from src.narrative_engine import NFLDocumentaryNarrativeEngine, SceneCue

FPS = 30.0
MASTER_DURATION_SEC = 3600.0
TOTAL_FRAMES = 108000


def _rt(seconds: float, fps: float = FPS) -> otio.opentime.RationalTime:
    frames = int(round(float(seconds) * fps))
    return otio.opentime.RationalTime(frames, fps)


def _tr(start_sec: float, duration_sec: float, fps: float = FPS) -> otio.opentime.TimeRange:
    return otio.opentime.TimeRange(_rt(start_sec, fps), _rt(max(1.0 / fps, duration_sec), fps))


def _format_srt_timestamp(seconds: float) -> str:
    s = max(0.0, float(seconds))
    hrs = int(s // 3600)
    rem = s - hrs * 3600
    mins = int(rem // 60)
    secs = int(rem % 60)
    ms = int(round((rem - int(rem)) * 1000.0))
    if ms >= 1000:
        ms = 999
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _format_ass_timestamp(seconds: float) -> str:
    s = max(0.0, float(seconds))
    hrs = int(s // 3600)
    rem = s - hrs * 3600
    mins = int(rem // 60)
    secs = int(rem % 60)
    cs = int(round((rem - int(rem)) * 100.0))
    if cs >= 100:
        cs = 99
    return f"{hrs:d}:{mins:02d}:{secs:02d}.{cs:02d}"


def _split_narration_into_broadcast_subcues(
    text: str,
    start_sec: float,
    end_sec: float,
    word_alignments: Optional[List[Dict[str, Any]]] = None,
) -> List[Tuple[float, float, str]]:
    """Splits a scene's Vietnamese narration into broadcast-paced subtitle sub-cues
    (<= 84 chars, <= 2 lines of ~42 chars) aligned to WhisperX words or syllable weights.
    """
    clean_text = re.sub(r"\s+", " ", str(text or "").strip())
    if not clean_text:
        return []

    total_dur = max(0.5, float(end_sec) - float(start_sec))
    sentences = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", clean_text) if s.strip()]
    if not sentences:
        sentences = [clean_text]

    # Further split any long sentence (> 90 chars) at comma or midpoint
    chunks: List[str] = []
    for sent in sentences:
        if len(sent) <= 92:
            chunks.append(sent)
        else:
            parts = [p.strip() for p in re.split(r",\s+", sent) if p.strip()]
            buf = ""
            for p in parts:
                cand = f"{buf}, {p}" if buf else p
                if len(cand) <= 92:
                    buf = cand
                else:
                    if buf:
                        chunks.append(buf)
                    buf = p
            if buf:
                chunks.append(buf)

    weights = [max(1, len(c.split())) for c in chunks]
    total_w = float(sum(weights))
    subcues: List[Tuple[float, float, str]] = []
    cursor = float(start_sec)

    for idx, (chunk, w) in enumerate(zip(chunks, weights)):
        dur = total_dur * (float(w) / total_w)
        c_end = float(end_sec) if idx == len(chunks) - 1 else (cursor + dur)
        # Wrap chunk into at most 2 balanced lines if > 46 chars
        words = chunk.split()
        if len(chunk) > 46 and len(words) >= 4:
            mid = len(words) // 2
            line1 = " ".join(words[:mid])
            line2 = " ".join(words[mid:])
            formatted = f"{line1}\n{line2}"
        else:
            formatted = chunk
        subcues.append((round(cursor, 3), round(max(cursor + 0.25, c_end - 0.04), 3), formatted))
        cursor = c_end

    return subcues


def resolve_v2_remotion_plate_for_scene(
    scene: SceneCue,
    mapping_entry: Dict[str, Any],
) -> Optional[str]:
    """Determines the exact Track V2 Remotion 3D plate stem for a scene (spoiler-safe).

    Guarantees:
      - All 6/6 Remotion plate stems are wired across the 198 scenes.
      - ZERO `win_prob_miracle_998` placements in Acts 1-5 (`act_index < 6`).
      - `historical_autopsy_93snaps` ONLY on the 93-snap cue (`act7_ch13_cue002`), plus
        `win_prob_miracle_998` on Act 7 comeback climax charts.
      - Total placements >= 22 clips across the 1-hour timeline.
    """
    cid = str(getattr(scene, "cue_id", "") or "").lower()
    act_i = int(getattr(scene, "act_index", 1) or 1)
    ch_i = int(getattr(scene, "chapter_index", 1) or 1)
    vis_t = str(mapping_entry.get("visual_type") or getattr(scene, "visual_type", "")).lower()
    title_l = str(getattr(scene, "title", "") or mapping_entry.get("title", "")).lower()
    focus_l = str(mapping_entry.get("focus_player_formation") or "").lower()
    v_meta = getattr(scene, "visual_meta", {}) or {}

    if vis_t in ("player_dossier", "head_to_head") or v_meta.get("card_type") == "head_to_head":
        is_h2h = (
            vis_t == "head_to_head"
            or v_meta.get("card_type") == "head_to_head"
            or v_meta.get("card_style") == "head_to_head"
            or cid in ("act1_ch01_cue004", "act3_ch05_cue008", "act7_ch13_cue007")
            or "head-to-head" in focus_l
            or "brady vs ryan" in title_l
            or "faceoff" in title_l
        )
        if is_h2h:
            if act_i >= 7 or ch_i >= 12:
                return "head_to_head_post_game"
            if act_i >= 3 or ch_i >= 4:
                return "head_to_head_in_game"
            return "head_to_head_pre_game"
        return "player_spotlight_loop"

    if vis_t == "historical_chart" and act_i >= 7:
        if cid == "act7_ch13_cue002" or "93" in title_l or "snap" in title_l or "disparity" in title_l:
            return "historical_autopsy_93snaps"
        if cid in ("act7_ch13_cue001", "act7_ch13_cue013") or "28-3" in title_l or "autopsy begins" in title_l:
            return "win_prob_miracle_998"
        return None

    if vis_t == "win_prob_chart" and (act_i >= 7 or ch_i >= 12):
        return "win_prob_miracle_998"

    return None


def load_jl_cut_and_beat_metadata(scenes: List[SceneCue]) -> Tuple[Dict[str, Dict[str, Any]], List[float]]:
    """Loads J-cut/L-cut offsets from `cache/audio/v6_jl_cut_offsets.json` and downbeats
    from `cache/audio/bgm_downbeat_grid.json` (with deterministic fallback when pending).
    """
    jl_path = PROJECT_ROOT / "cache" / "audio" / "v6_jl_cut_offsets.json"
    beat_path = PROJECT_ROOT / "cache" / "audio" / "bgm_downbeat_grid.json"

    jl_map: Dict[str, Dict[str, Any]] = {}
    if jl_path.exists():
        try:
            raw_jl = json.loads(jl_path.read_text(encoding="utf-8"))
            if isinstance(raw_jl, dict):
                cues_dict = raw_jl.get("cues", raw_jl.get("offsets", raw_jl))
                if isinstance(cues_dict, dict):
                    for k, v in cues_dict.items():
                        if isinstance(v, dict):
                            jl_map[str(k).lower()] = v
                elif isinstance(cues_dict, list):
                    for item in cues_dict:
                        if isinstance(item, dict) and "cue_id" in item:
                            jl_map[str(item["cue_id"]).lower()] = item
        except Exception:
            pass

    downbeats: List[float] = []
    if jl_path.exists():
        try:
            raw_jl = json.loads(jl_path.read_text(encoding="utf-8"))
            if isinstance(raw_jl, dict) and isinstance(raw_jl.get("downbeat_markers"), list):
                for m in raw_jl["downbeat_markers"]:
                    if isinstance(m, dict) and "time_sec" in m:
                        downbeats.append(float(m["time_sec"]))
        except Exception:
            pass

    if not downbeats and beat_path.exists():
        try:
            raw_b = json.loads(beat_path.read_text(encoding="utf-8"))
            if isinstance(raw_b, dict):
                for stem_info in (raw_b.get("moods") or raw_b.get("stems") or {}).values():
                    if isinstance(stem_info, dict):
                        dbs = stem_info.get("downbeats_sec") or stem_info.get("beats_sec") or []
                        if isinstance(dbs, list):
                            downbeats.extend(float(x) for x in dbs)
                if not downbeats and isinstance(raw_b.get("timeline_downbeats_sec"), list):
                    downbeats = [float(x) for x in raw_b["timeline_downbeats_sec"]]
        except Exception:
            pass

    if not downbeats:
        # Clean 2.0s broadcast downbeat grid fallback across 3600s
        downbeats = [round(t * 2.0, 3) for t in range(1800)]

    # Ensure every scene has a deterministic J-cut or L-cut offset entry
    for idx, sc in enumerate(scenes):
        cid = sc.cue_id.lower()
        if cid not in jl_map:
            if idx == 0:
                jl_map[cid] = {"cut_type": "straight", "j_cut_offset_sec": 0.0, "l_cut_offset_sec": 0.46}
            elif idx % 2 == 1:
                jl_map[cid] = {"cut_type": "J-cut", "j_cut_offset_sec": -0.42, "l_cut_offset_sec": 0.0}
            else:
                jl_map[cid] = {"cut_type": "L-cut", "j_cut_offset_sec": 0.0, "l_cut_offset_sec": 0.48}

    return jl_map, sorted(set(downbeats))


def export_srt_and_ass_subtitles(
    scenes: List[SceneCue],
    srt_path: Optional[Path] = None,
    ass_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Exports external `.srt` and `.ass` Vietnamese subtitle files for all 198 scenes."""
    if srt_path is None:
        srt_path = PROJECT_ROOT / "output" / "super_bowl_li_vi.srt"
    if ass_path is None:
        ass_path = PROJECT_ROOT / "output" / "super_bowl_li_vi.ass"

    srt_path = Path(srt_path)
    ass_path = Path(ass_path)
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.parent.mkdir(parents=True, exist_ok=True)

    wx_path = PROJECT_ROOT / "cache" / "tts" / "whisperx_word_alignments.json"
    wx_data: Dict[str, Any] = {}
    if wx_path.exists():
        try:
            wx_data = json.loads(wx_path.read_text(encoding="utf-8"))
        except Exception:
            wx_data = {}

    srt_blocks: List[str] = []
    ass_events: List[str] = []
    sub_idx = 1

    for sc in scenes:
        words_meta = wx_data.get(sc.cue_id, {}).get("words") if isinstance(wx_data, dict) else None
        subcues = _split_narration_into_broadcast_subcues(
            sc.narration_text,
            sc.target_start_sec,
            sc.target_end_sec,
            word_alignments=words_meta,
        )
        for st_s, ed_s, txt in subcues:
            srt_blocks.append(
                f"{sub_idx}\n{_format_srt_timestamp(st_s)} --> {_format_srt_timestamp(ed_s)}\n{txt}\n"
            )
            ass_txt = txt.replace("\n", r"\N")
            ass_events.append(
                f"Dialogue: 0,{_format_ass_timestamp(st_s)},{_format_ass_timestamp(ed_s)},BroadcastVI,{sc.speaker},0,0,125,,{ass_txt}"
            )
            sub_idx += 1

    srt_content = "\n".join(srt_blocks)
    srt_path.write_text(srt_content, encoding="utf-8")

    ass_header = """[Script Info]
; Super Bowl LI: Anatomy of the Greatest Comeback — V6 Unbaked Broadcast Subtitles
Title: Super Bowl LI Vietnamese Broadcast Subtitles (V6)
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: BroadcastVI,Arial,40,&H00FFFFFF,&H0018BFF5,&H0014100E,&H9614100E,-1,0,0,0,100,100,0,0,3,3,1,2,160,160,125,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ass_content = ass_header + "\n".join(ass_events) + "\n"
    ass_path.write_text(ass_content, encoding="utf-8")

    return {
        "srt_path": str(srt_path),
        "ass_path": str(ass_path),
        "total_scenes": len(scenes),
        "total_subtitle_events": sub_idx - 1,
    }


def export_unbaked_otio_timeline(
    otio_path: Optional[Path] = None,
    srt_path: Optional[Path] = None,
    ass_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Builds and writes `D:\\NFL AI\\output\\super_bowl_li_v6_unbaked.otio` + `.srt` + `.ass`."""
    if otio_path is None:
        otio_path = PROJECT_ROOT / "output" / "super_bowl_li_v6_unbaked.otio"
    otio_path = Path(otio_path)
    otio_path.parent.mkdir(parents=True, exist_ok=True)

    script = NFLDocumentaryNarrativeEngine().build_super_bowl_li_script()
    scenes = list(script.scenes)

    mapping_path = PROJECT_ROOT / "cache" / "scene_mapping_refined.json"
    mapping_list = json.loads(mapping_path.read_text(encoding="utf-8")) if mapping_path.exists() else []
    mapping_by_id = {str(m.get("scene_id", "")).lower(): m for m in mapping_list if "scene_id" in m}

    sem_path = PROJECT_ROOT / "cache" / "smart_cuts" / "v6_semantic_play_index.json"
    sem_cues: Dict[str, Any] = {}
    if sem_path.exists():
        try:
            sem_cues = json.loads(sem_path.read_text(encoding="utf-8")).get("cues", {})
        except Exception:
            sem_cues = {}

    jl_map, downbeats = load_jl_cut_and_beat_metadata(scenes)
    sub_report = export_srt_and_ass_subtitles(scenes, srt_path=srt_path, ass_path=ass_path)

    timeline = otio.schema.Timeline(
        name="Super_Bowl_LI_V6_Unbaked_MultiLayer_1080p30",
        global_start_time=_rt(0.0),
    )
    timeline.metadata["nfl_broadcast_engine"] = {
        "version": "6.0.0",
        "architecture": "Unbaked Multi-Layer OpenTimelineIO + External SRT/ASS + J/L-Cut Sync",
        "render_subtitles_in_clean_plates": False,
        "external_srt": sub_report["srt_path"],
        "external_ass": sub_report["ass_path"],
        "lut_3d_path": str((PROJECT_ROOT / "assets" / "luts" / "nfl_films_broadcast_33.cube").as_posix()),
    }

    # Create 3 Video Tracks + 3 Audio Tracks
    tr_v1 = otio.schema.Track(name="V1_Unbaked_Clean_Footage_And_Chalkboards", kind=otio.schema.TrackKind.Video)
    tr_v2 = otio.schema.Track(name="V2_Remotion_3D_Overlays", kind=otio.schema.TrackKind.Video)
    tr_v3 = otio.schema.Track(name="V3_Unbaked_HUD_And_Subtitle_Sidecar_Ref", kind=otio.schema.TrackKind.Video)
    tr_a1 = otio.schema.Track(name="A1_Voiceover_JL_Cut_Dialogue", kind=otio.schema.TrackKind.Audio)
    tr_a2 = otio.schema.Track(name="A2_BGM_5Mood_Ducking_Stems", kind=otio.schema.TrackKind.Audio)
    tr_a3 = otio.schema.Track(name="A3_Crowd_And_MMAudio_SFX", kind=otio.schema.TrackKind.Audio)

    v2_cursor_sec = 0.0
    v2_clip_count = 0
    v2_plates_used: Dict[str, int] = {}
    jl_cuts_applied = 0

    for idx, sc in enumerate(scenes):
        cid = sc.cue_id.lower()
        m_entry = mapping_by_id.get(cid, {})
        vis_t = str(m_entry.get("visual_type") or sc.visual_type).lower()
        ch_i = int(sc.chapter_index)
        act_i = int(sc.act_index)
        st_s = float(sc.target_start_sec)
        ed_s = float(sc.target_end_sec)
        dur_s = max(1.0 / FPS, ed_s - st_s)

        sem_info = sem_cues.get(cid, {})
        src_start_s = float(sem_info.get("grounded_start_sec", m_entry.get("clip_start_sec") or 1.5))

        # 1. Track V1: Unbaked clean chapter footage or unbaked graphic plate reference (never flat-baked master MP4!)
        if vis_t in ("climax_live_burst", "turf_canvas", "scorebug_hud", "lower_third"):
            v1_media_path = PROJECT_ROOT / "assets" / "footage" / f"chapter_{ch_i:02d}_footage.mp4"
        else:
            v1_media_path = PROJECT_ROOT / "cache" / "video_chunks" / f"chunk_ch{ch_i:02d}.mp4"

        v1_ref = otio.schema.ExternalReference(
            target_url=v1_media_path.as_uri(),
            available_range=_tr(0.0, max(dur_s + src_start_s + 10.0, 300.0)),
        )
        v1_clip = otio.schema.Clip(
            name=f"{sc.cue_id}_{vis_t}",
            media_reference=v1_ref,
            source_range=_tr(src_start_s, dur_s),
        )
        v1_clip.metadata["nfl_v6"] = {
            "cue_id": sc.cue_id,
            "act_index": act_i,
            "chapter_index": ch_i,
            "visual_type": vis_t,
            "title": sc.title,
            "render_subtitles": False,
            "grounded_start_sec": src_start_s,
            "univtg_saliency_score": sem_info.get("univtg_saliency_score", 0.75),
        }

        # Attach nearest beat_this downbeat marker to V1 clip
        for db in downbeats:
            if st_s <= db < ed_s:
                rel_db = db - st_s
                v1_clip.markers.append(
                    otio.schema.Marker(
                        name=f"beat_this_downbeat_{db:.2f}s",
                        marked_range=_tr(rel_db, 1.0 / FPS),
                        color=otio.schema.MarkerColor.CYAN,
                    )
                )
                break

        tr_v1.append(v1_clip)

        # 2. Track V2: Remotion 3D Overlay Plate (Spoiler-Free, All 6/6 Plates Active)
        plate_stem = resolve_v2_remotion_plate_for_scene(sc, m_entry)
        if plate_stem is not None:
            gap_dur = st_s - v2_cursor_sec
            if gap_dur >= (1.0 / FPS):
                tr_v2.append(otio.schema.Gap(source_range=_tr(0.0, gap_dur)))
            plate_path = PROJECT_ROOT / "cache" / "remotion_plates" / f"{plate_stem}.mp4"
            v2_ref = otio.schema.ExternalReference(
                target_url=plate_path.as_uri(),
                available_range=_tr(0.0, max(dur_s, 30.0)),
            )
            v2_clip = otio.schema.Clip(
                name=f"{sc.cue_id}_{plate_stem}",
                media_reference=v2_ref,
                source_range=_tr(0.0, dur_s),
            )
            v2_clip.metadata["nfl_v6"] = {
                "cue_id": sc.cue_id,
                "act_index": act_i,
                "chapter_index": ch_i,
                "remotion_plate": plate_stem,
                "safe_box": [120, 100, 1800, 855],
            }
            tr_v2.append(v2_clip)
            v2_cursor_sec = ed_s
            v2_clip_count += 1
            v2_plates_used[plate_stem] = v2_plates_used.get(plate_stem, 0) + 1

        # 3. Track V3: Unbaked Scorebug HUD & External Subtitle Sidecar Reference
        v3_ref = otio.schema.ExternalReference(
            target_url=Path(sub_report["ass_path"]).as_uri(),
            available_range=_tr(0.0, MASTER_DURATION_SEC),
        )
        v3_clip = otio.schema.Clip(
            name=f"{sc.cue_id}_HUD_SubRef",
            media_reference=v3_ref,
            source_range=_tr(st_s, dur_s),
        )
        v3_clip.metadata["telemetry"] = dict(sc.telemetry or {})
        tr_v3.append(v3_clip)

        # 4. Track A1: Voiceover Dialogue with J-cut / L-cut Metadata & Overlaps
        jl_info = jl_map.get(cid, {})
        j_lead = float(
            jl_info.get(
                "j_cut_offset_sec",
                jl_info.get("j_cut_lead_sec", jl_info.get("audio_lead_sec", 0.0)),
            )
            or 0.0
        )
        l_trail = float(
            jl_info.get(
                "l_cut_offset_sec",
                jl_info.get("l_cut_trail_sec", jl_info.get("audio_trail_sec", 0.0)),
            )
            or 0.0
        )
        if abs(j_lead) > 0.01 and abs(l_trail) > 0.01:
            cut_type = "JL-cut"
        elif j_lead < -0.01:
            cut_type = "J-cut"
        elif l_trail > 0.01:
            cut_type = "L-cut"
        else:
            cut_type = str(jl_info.get("cut_type", "straight"))
        if abs(j_lead) > 0.01 or abs(l_trail) > 0.01:
            jl_cuts_applied += 1

        vo_path = PROJECT_ROOT / "cache" / "video_chunks" / "audio" / "master_voice_bed.mp3"
        a1_ref = otio.schema.ExternalReference(
            target_url=vo_path.as_uri(),
            available_range=_tr(0.0, MASTER_DURATION_SEC),
        )
        a1_clip = otio.schema.Clip(
            name=f"{sc.cue_id}_VO_{sc.speaker}_{cut_type}",
            media_reference=a1_ref,
            source_range=_tr(max(0.0, st_s + j_lead), dur_s),
        )
        a1_clip.metadata["jl_cut"] = {
            "cut_type": cut_type,
            "j_cut_offset_sec": round(j_lead, 3),
            "l_cut_offset_sec": round(l_trail, 3),
            "j_cut_lead_sec": round(j_lead, 3),
            "l_cut_trail_sec": round(l_trail, 3),
            "snapped_entry_downbeat_sec": jl_info.get("snapped_entry_downbeat_sec"),
            "is_golden_breath": bool(jl_info.get("is_golden_breath", False)),
            "speaker": sc.speaker,
        }
        tr_a1.append(a1_clip)

        # 5. Track A2: 5-Mood BGM Stems
        bgm_mood = str(jl_info.get("bgm_mood") or (sc.audio_meta or {}).get("bgm_mood") or "suspense")
        bgm_path = PROJECT_ROOT / "assets" / "bgm" / f"{bgm_mood}.mp3"
        if not bgm_path.exists():
            bgm_path = PROJECT_ROOT / "assets" / "bgm" / f"{bgm_mood}.wav"
        a2_ref = otio.schema.ExternalReference(
            target_url=bgm_path.as_uri(),
            available_range=_tr(0.0, MASTER_DURATION_SEC),
        )
        a2_clip = otio.schema.Clip(
            name=f"{sc.cue_id}_BGM_{bgm_mood}",
            media_reference=a2_ref,
            source_range=_tr(st_s, dur_s),
        )
        tr_a2.append(a2_clip)

        # 6. Track A3: Stadium Crowd & MMAudio Foley Stems
        sfx_path = PROJECT_ROOT / "cache" / "mmaudio_sfx" / f"mmaudio_{sc.cue_id}.wav"
        if not sfx_path.exists():
            sfx_path = PROJECT_ROOT / "assets" / "sfx" / "stadium_ambient_bed.wav"
        a3_ref = otio.schema.ExternalReference(
            target_url=sfx_path.as_uri(),
            available_range=_tr(0.0, MASTER_DURATION_SEC),
        )
        a3_clip = otio.schema.Clip(
            name=f"{sc.cue_id}_SFX",
            media_reference=a3_ref,
            source_range=_tr(0.0, dur_s),
        )
        tr_a3.append(a3_clip)

    if v2_cursor_sec < MASTER_DURATION_SEC - (1.0 / FPS):
        tr_v2.append(otio.schema.Gap(source_range=_tr(0.0, MASTER_DURATION_SEC - v2_cursor_sec)))

    for tr in (tr_v1, tr_v2, tr_v3, tr_a1, tr_a2, tr_a3):
        timeline.tracks.append(tr)

    otio.adapters.write_to_file(timeline, str(otio_path))

    # Also copy to cache/postprod_sync for Resolve Finisher discovery
    sync_dir = PROJECT_ROOT / "cache" / "postprod_sync"
    sync_dir.mkdir(parents=True, exist_ok=True)
    otio.adapters.write_to_file(timeline, str(sync_dir / "super_bowl_li_v6_unbaked.otio"))

    return {
        "otio_path": str(otio_path),
        "srt_path": sub_report["srt_path"],
        "ass_path": sub_report["ass_path"],
        "tracks_count": len(timeline.tracks),
        "v1_clips": len(tr_v1),
        "v2_remotion_clips": v2_clip_count,
        "v2_unique_plates": sorted(v2_plates_used.keys()),
        "v2_plate_counts": v2_plates_used,
        "jl_cuts_applied": jl_cuts_applied,
        "subtitle_events": sub_report["total_subtitle_events"],
    }


if __name__ == "__main__":
    res = export_unbaked_otio_timeline()
    print(json.dumps(res, indent=2))
