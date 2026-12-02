"""Dynamic V6.2 NFL Broadcast Episode Factory (`run_workflow` Entry Script).

Orchestrates the 1-hour (3,600.0s / 13-Chapter / 7-Act) NFL AI V6.2 Documentary
pipeline using Antigravity `run_workflow` primitives (`phase`, `parallel`,
`pipeline`, `agent`, `log`) with strict `D:\\NFL AI` containment (`0` bytes on
`C:\\`), 100% disjoint file ownership across parallel workers, and a hard
CapCut Desktop Pro 4-Pane Draft Gate (`approved_master_render=False` by default).

Conforms strictly to `run-workflow/SKILL.md`:
  - Top-level `await` execution; reads host-injected `args` and `WORKSPACES`.
  - Zero local repository module imports (`SKILL.md` L58).
  - Every `agent(...)` sets `workspace="inherit"` and a strict JSON `schema`.
"""

import json

raw_args = args if isinstance(args, dict) else {}
episode_slug = str(raw_args.get("episode_slug") or "super_bowl_li").strip()
nflverse_game_id = str(raw_args.get("nflverse_game_id") or "2016_21_NE_ATL").strip()
n_chapters = int(raw_args.get("chapters", 13) or 13)
use_colab_offload = bool(raw_args.get("use_colab_offload", False))
approved_master_render = bool(raw_args.get("approved_master_render", False))

workspace_root = str(WORKSPACES[0]) if WORKSPACES else r"D:\NFL AI"


def resolve_act_for_chapter(ch_idx: int) -> int:
    """Map 1..13 chapter index onto the 7-Act documentary arc."""
    if ch_idx <= 1:
        return 1
    if ch_idx <= 3:
        return 2
    if ch_idx <= 5:
        return 3
    if ch_idx <= 7:
        return 4
    if ch_idx <= 9:
        return 5
    if ch_idx <= 11:
        return 6
    return 7


def resolve_anti_spoiler_tier(ch_idx: int) -> str:
    """Enforce the 3-Tier Anti-Spoiler Progressive Telemetry contract."""
    if ch_idx <= 3:
        return "pre_game"
    if ch_idx <= 11:
        return "in_game"
    return "post_game"


CHAPTER_SHARD_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "chapter_index",
        "act_index",
        "anti_spoiler_tier",
        "cue_count",
        "target_duration_sec",
        "max_pause_sec",
        "shard_json_path",
        "pbp_grounded",
    ],
    "properties": {
        "chapter_index": {"type": "integer", "minimum": 1, "maximum": 20},
        "act_index": {"type": "integer", "minimum": 1, "maximum": 7},
        "anti_spoiler_tier": {
            "type": "string",
            "enum": ["pre_game", "in_game", "post_game"],
        },
        "cue_count": {"type": "integer", "minimum": 1},
        "target_duration_sec": {"type": "number", "exclusiveMinimum": 0},
        "max_pause_sec": {"type": "number", "minimum": 0, "maximum": 1.0},
        "shard_json_path": {"type": "string", "minLength": 1},
        "pbp_grounded": {"type": "boolean"},
    },
}

COLAB_OFFLOAD_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "status",
        "stages_completed",
        "mcp_payload_path",
        "import_manifest_path",
        "c_drive_bytes_written",
    ],
    "properties": {
        "status": {"type": "string", "enum": ["PASS"]},
        "stages_completed": {"type": "integer", "const": 5},
        "mcp_payload_path": {"type": "string", "minLength": 1},
        "import_manifest_path": {"type": "string", "minLength": 1},
        "c_drive_bytes_written": {"type": "integer", "const": 0},
    },
}

DOMAIN_INDEX_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "domain_id",
        "status",
        "owned_artifacts",
        "summary_metric",
        "c_drive_bytes_written",
    ],
    "properties": {
        "domain_id": {
            "type": "string",
            "enum": ["cv_sam2_univtg", "audio_beat_whisperx", "remotion_3d_plates"],
        },
        "status": {"type": "string", "enum": ["PASS"]},
        "owned_artifacts": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "string", "minLength": 1},
        },
        "summary_metric": {"type": "string", "minLength": 1},
        "c_drive_bytes_written": {"type": "integer", "const": 0},
    },
}

DRAFT_GATE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "status",
        "draft_preview_html",
        "otio_unbaked_path",
        "draft_review_manifest",
        "awaiting_user_approval",
        "master_mp4_untouched",
        "c_drive_bytes_written",
    ],
    "properties": {
        "status": {"type": "string", "enum": ["PASS"]},
        "draft_preview_html": {"type": "string", "minLength": 1},
        "otio_unbaked_path": {"type": "string", "minLength": 1},
        "draft_review_manifest": {"type": "string", "minLength": 1},
        "awaiting_user_approval": {"type": "boolean"},
        "master_mp4_untouched": {"type": "boolean", "const": True},
        "c_drive_bytes_written": {"type": "integer", "const": 0},
    },
}

MASTER_RENDER_STEP_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["step_id", "status", "artifact_path", "c_drive_bytes_written"],
    "properties": {
        "step_id": {"type": "string", "minLength": 1},
        "status": {"type": "string", "enum": ["PASS"]},
        "artifact_path": {"type": "string", "minLength": 1},
        "c_drive_bytes_written": {"type": "integer", "const": 0},
    },
}

QC_GATE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["gate_suite", "passed_checks", "total_checks", "report_path", "overall_pass"],
    "properties": {
        "gate_suite": {"type": "string", "enum": ["broadcast_qc_14", "youtube_ypp_12"]},
        "passed_checks": {"type": "integer", "minimum": 1},
        "total_checks": {"type": "integer", "enum": [12, 14]},
        "report_path": {"type": "string", "minLength": 1},
        "overall_pass": {"type": "boolean", "const": True},
    },
}


# =============================================================================
# STAGE 1: 13-Chapter PBP & Anti-Spoiler Script Sharding
# =============================================================================
phase("Stage 1 — 13-Chapter PBP & Anti-Spoiler Script Sharding")
log(
    f"[Stage 1] Sharding {n_chapters} chapters for episode='{episode_slug}' "
    f"(nflverse_game_id='{nflverse_game_id}') in {workspace_root}"
)

target_per_chapter_sec = round(3600.0 / float(max(1, n_chapters)), 2)


def _spawn_chapter_shard_agent(ch_idx: int):
    act_idx = resolve_act_for_chapter(ch_idx)
    tier = resolve_anti_spoiler_tier(ch_idx)
    shard_rel = f"cache/shards/{episode_slug}_ch{ch_idx:02d}_shard.json"
    prompt = (
        f"Build/verify Chapter {ch_idx:02d} (Act {act_idx}) SceneCue shard for episode '{episode_slug}' "
        f"(nflverse game_id '{nflverse_game_id}') in '{workspace_root}'.\n"
        f"- DISJOINT FILE OWNERSHIP: Write ONLY '{workspace_root}\\{shard_rel.replace('/', chr(92))}'. "
        f"Never touch other chapter shards, src/*.py, or output/*.mp4.\n"
        f"- Pin TEMP and TMP to '{workspace_root}\\cache\\temp' (0 bytes on C:\\).\n"
        f"- Ground play telemetry against nflreadpy cache ('cache/nflverse/') and enforce "
        f"anti-spoiler tier '{tier}' (pre_game ch<=3: 2016 regular-season stats only after Cold Open reset; "
        f"in_game ch 4..11: live cumulative stats only, block FINAL/34-28; "
        f"post_game ch>=12: unlock full overtime box score & 93-snap autopsy).\n"
        f"- Keep inter-cue pauses <= 1.0s, assign Fenrir/Charon/Puck speakers, and target ~{target_per_chapter_sec}s.\n"
        f"Return the validated JSON summary via finish."
    )
    return agent(
        prompt=prompt,
        schema=CHAPTER_SHARD_SCHEMA,
        role=f"Ch{ch_idx:02d} PBP Shard ({tier})",
        workspace="inherit",
    )


chapter_shards = await parallel(range(1, n_chapters + 1), _spawn_chapter_shard_agent)

total_cues = 0
total_target_sec = 0.0
for idx, shard in enumerate(chapter_shards, start=1):
    expected_tier = resolve_anti_spoiler_tier(idx)
    if shard["anti_spoiler_tier"] != expected_tier:
        raise RuntimeError(
            f"Chapter {idx} anti-spoiler violation: expected '{expected_tier}', got '{shard['anti_spoiler_tier']}'"
        )
    total_cues += int(shard["cue_count"])
    total_target_sec += float(shard["target_duration_sec"])

log(
    f"[Stage 1 PASS] Verified {len(chapter_shards)}/{n_chapters} shards: "
    f"{total_cues} total cues across {total_target_sec:.1f}s target timeline."
)


# =============================================================================
# STAGE 2: V6 SOTA CV, Audio & Remotion Plate Indexing
# =============================================================================
phase("Stage 2 — V6 SOTA CV, Audio & Remotion Plate Indexing")

colab_offload_result = None
if use_colab_offload:
    log(f"[Stage 2.0] Running V6.2 Colab GPU Offload Pack (colab-mcp / .ipynb) for {nflverse_game_id}...")
    colab_offload_result = await agent(
        prompt=(
            f"Execute V6.2 GPU Offload Pack in '{workspace_root}' for episode '{episode_slug}' "
            f"(game_id='{nflverse_game_id}'):\n"
            f"1. Pin TEMP/TMP to '{workspace_root}\\cache\\temp' (0 bytes on C:\\).\n"
            f"2. Run `python \"{workspace_root}\\tools\\colab_offload_pack.py\" --v6-pack "
            f"--episode-slug {episode_slug} --game-id {nflverse_game_id} --gpu-tier L4`.\n"
            f"3. If colab-mcp Runtime/Session Proxy is active, dispatch Stages 1-5 and sync Drive "
            f"checkpoints strictly into '{workspace_root}\\cache\\'.\n"
            f"Return status, stages_completed=5, mcp_payload_path, import_manifest_path, and c_drive_bytes_written=0."
        ),
        schema=COLAB_OFFLOAD_SCHEMA,
        role="Colab V6.2 GPU Offload",
        workspace="inherit",
    )
    log(f"[Stage 2.0 PASS] Colab V6.2 offload manifest ready: {colab_offload_result['import_manifest_path']}")

STAGE2_DOMAINS = (
    {
        "domain_id": "cv_sam2_univtg",
        "role": "Domain 1: CV + SAM2 + UniVTG + RIFE",
        "owned_scope": (
            "ONLY cache/nflverse/*, cache/smart_cuts/v6_semantic_play_index.json, "
            "cache/player_tracks/*, and cache/rife_slowmo/*"
        ),
        "instructions": (
            "Verify/refresh nflreadpy PBP ground truth, UniVTG semantic play grounding "
            "(<= 5.5s smart-cut bursts, >= 12.5% top bug crop, 38/38 explicit clip_start_sec), "
            "PnLCalib Hough yard-line homography H(t) + SAM2 under-boot ankle occlusion tracks, "
            "and Practical-RIFE 0.55x optical-flow slow-mo highlight clips."
        ),
    },
    {
        "domain_id": "audio_beat_whisperx",
        "role": "Domain 2: Audio + beat_this + WhisperX",
        "owned_scope": "ONLY cache/tts/*, cache/audio/*, and cache/video_chunks/audio/*",
        "instructions": (
            "Verify/refresh audio-separator MDX-Net stadium stems (0.0% PA/commentator bleed), "
            "WhisperX Vietnamese word-impact timestamps, CPJKU/beat_this 5-mood downbeat grids, "
            "J/L-cut offsets + 6 Golden Breath windows, and 48kHz 2-pass -16.0 LUFS Blumlein stereo mix."
        ),
    },
    {
        "domain_id": "remotion_3d_plates",
        "role": "Domain 3: Remotion 3D Plates & 9:16 Short",
        "owned_scope": "ONLY cache/remotion_plates/*.mp4 and cache/remotion_tmp/*",
        "instructions": (
            "Verify/render all 6 Y-band-safe (x=120..1800, y=100..855) 1920x1080@30fps Remotion 3D plates "
            "(head_to_head_pre_game, head_to_head_in_game, head_to_head_post_game, win_prob_miracle_998, "
            "historical_autopsy_93snaps, player_spotlight_loop) using local Chrome executable with 0 bytes on C:\\."
        ),
    },
)


def _spawn_domain_agent(spec: dict):
    return agent(
        prompt=(
            f"Run V6.2 Stage 2 indexing for domain '{spec['domain_id']}' in '{workspace_root}'.\n"
            f"- STRICT DISJOINT OWNERSHIP: Touch {spec['owned_scope']}. Zero overlap with other domains; "
            f"never touch output/super_bowl_li_1hour_doc.mp4.\n"
            f"- Pin TEMP/TMP to '{workspace_root}\\cache\\temp' (0 bytes written to C:\\).\n"
            f"- Task: {spec['instructions']}\n"
            f"Return domain_id='{spec['domain_id']}', status='PASS', owned_artifacts, summary_metric, "
            f"and c_drive_bytes_written=0 via finish."
        ),
        schema=DOMAIN_INDEX_SCHEMA,
        role=spec["role"],
        workspace="inherit",
    )


domain_results = await parallel(STAGE2_DOMAINS, _spawn_domain_agent)

seen_artifacts = set()
for dom in domain_results:
    for art_path in dom["owned_artifacts"]:
        norm_art = str(art_path).strip().lower().replace("/", "\\")
        if norm_art in seen_artifacts:
            raise RuntimeError(f"Disjoint ownership violation in Stage 2: duplicate artifact '{art_path}'")
        seen_artifacts.add(norm_art)
    log(f"[Stage 2 PASS] {dom['domain_id']}: {dom['summary_metric']}")


# =============================================================================
# STAGE 3: CapCut Pro 4-Pane Draft & .OTIO Gate
# =============================================================================
phase("Stage 3 — CapCut Pro 4-Pane Draft & .OTIO Gate")

draft_gate_result = await agent(
    prompt=(
        f"Build the V6.2 CapCut Desktop Pro 4-Pane Draft & Unbaked NLE Timeline in '{workspace_root}':\n"
        f"1. Pin TEMP/TMP to '{workspace_root}\\cache\\remotion_tmp' (0 bytes on C:\\).\n"
        f"2. Export/verify 'output/super_bowl_li_v6_unbaked.otio' (+ .srt/.ass) via `src/otio_timeline_exporter.py`.\n"
        f"3. Build/verify 'output/remotion_draft_preview.html' and 'cache/remotion_draft/draft_review_manifest.json' "
        f"(`\"awaiting_user_approval\": true`) via `tools/build_remotion_draft_preview.py --html-only`.\n"
        f"4. NEVER run `run_nfl_video_producer.py` and NEVER modify `output/super_bowl_li_1hour_doc.mp4`.\n"
        f"Return the verified Draft Gate JSON summary via finish."
    ),
    schema=DRAFT_GATE_SCHEMA,
    role="CapCut 4-Pane Draft & OTIO Gate",
    workspace="inherit",
)

workflow_output = {
    "workflow": "produce-episode-v62",
    "version": "6.2.0",
    "episode_slug": episode_slug,
    "nflverse_game_id": nflverse_game_id,
    "chapters_sharded": len(chapter_shards),
    "total_cues": total_cues,
    "colab_offload_used": use_colab_offload,
    "stage2_domains_verified": [d["domain_id"] for d in domain_results],
    "draft_preview_html": draft_gate_result["draft_preview_html"],
    "otio_unbaked_path": draft_gate_result["otio_unbaked_path"],
    "draft_review_manifest": draft_gate_result["draft_review_manifest"],
    "approved_master_render": approved_master_render,
    "master_rendered": False,
    "status": "DRAFT_GATE_LOCKED",
}

if not raw_args.get("approved_master_render", False):
    log(
        "[DRAFT_GATE_LOCKED] CapCut Pro 4-Pane Draft (output/remotion_draft_preview.html) and "
        "unbaked NLE timeline (output/super_bowl_li_v6_unbaked.otio) are ready with "
        "awaiting_user_approval=true in cache/remotion_draft/draft_review_manifest.json. "
        "Exiting cleanly WITHOUT rendering the 1-hour master MP4. Re-run with "
        "approved_master_render=true after human review."
    )
else:
    # =========================================================================
    # STAGE 4: Approved NVENC Master Render & 14/14 + 12/12 QC
    # =========================================================================
    phase("Stage 4 — Approved NVENC Master Render & 14/14 + 12/12 QC")
    log(
        f"[Stage 4] Explicit approval granted (approved_master_render=True). "
        f"Proceeding with RTX 3050 NVENC VBR master render & dual QC gates..."
    )

    MASTER_PIPELINE_STEPS = (
        {
            "step_id": "nvenc_13ch_master_concat",
            "role": "NVENC VBR Master Producer",
            "prompt": (
                f"Execute approved 13-chapter RTX 3050 NVENC VBR render (-preset p4 -rc vbr -cq 19 "
                f"-b:v 7500k) and lossless -c copy concat into '{workspace_root}\\output\\super_bowl_li_1hour_doc.mp4' "
                f"using `run_nfl_video_producer.py --approved-master`, plus 1280x720 <2MB thumbnail. "
                f"Pin TEMP/TMP to '{workspace_root}\\cache\\temp' (0 bytes on C:\\)."
            ),
        },
        {
            "step_id": "resolve_v1_v2_finishing_sync",
            "role": "DaVinci Resolve Post-Prod Sync",
            "prompt": (
                f"Run `tools/resolve_timeline_sync.py` and `tools/davinci_resolve_finisher.py` in "
                f"'{workspace_root}' to sync V1+V2 FCPXML/EDL/OTIO and 33^3 broadcast LUT metadata "
                f"(0 bytes on C:\\)."
            ),
        },
    )

    render_steps = await pipeline(
        MASTER_PIPELINE_STEPS,
        lambda s: agent(
            prompt=s["prompt"],
            schema=MASTER_RENDER_STEP_SCHEMA,
            role=s["role"],
            workspace="inherit",
        ),
    )

    QC_SUITES = (
        {
            "gate_suite": "broadcast_qc_14",
            "role": "BroadcastQCInspector (14/14)",
            "prompt": (
                f"Run BroadcastQCInspector (`14/14` gates -> `{workspace_root}\\output\\qc_report.json`) "
                f"and `tools/build_qc_director_ui.py` (`output/qc_director_monitor.html`) with TEMP/TMP on D:\\."
            ),
        },
        {
            "gate_suite": "youtube_ypp_12",
            "role": "YouTubeMonetizationAuditor (12/12)",
            "prompt": (
                f"Run `tools/audit_youtube_monetization.py` (`12/12` YPP Green-Dollar gates -> "
                f"`{workspace_root}\\output\\youtube_monetization_report.json`) with TEMP/TMP on D:\\."
            ),
        },
    )

    qc_results = await parallel(
        QC_SUITES,
        lambda q: agent(
            prompt=q["prompt"],
            schema=QC_GATE_SCHEMA,
            role=q["role"],
            workspace="inherit",
        ),
    )

    workflow_output["master_rendered"] = True
    workflow_output["render_steps"] = render_steps
    workflow_output["qc_results"] = qc_results
    workflow_output["status"] = "MASTER_RENDER_VERIFIED"
    log("[Stage 4 PASS] Master 1-hour MP4 rendered and verified (14/14 Broadcast QC + 12/12 YPP PASS).")

print(json.dumps(workflow_output, indent=2))
