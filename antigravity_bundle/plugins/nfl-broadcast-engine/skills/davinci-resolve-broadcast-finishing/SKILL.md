---
name: davinci-resolve-broadcast-finishing
description: >-
  Bridges D:\NFL AI post-production artifacts (tools/resolve_timeline_sync.py, tools/davinci_resolve_finisher.py, assets/luts/nfl_films_broadcast_33.cube, .fcpxml, .edl) with the davinci-resolve and davinci-resolve-advanced MCP servers. Use when running multi-track V1/V2 + A1..A3 timeline conform, installing and refreshing 33x33x33 .cube Color Group LUTs, authoring Fusion glow/halation comps with WYSIWYG still proof, verifying Fairlight -16.0 LUFS audio buses, or executing Render Queue and deliverable_qc/loudness_qc master checks.
---

# DaVinci Resolve Broadcast Finishing & MCP Post-Production (V4 Engine 3)

Post-production finishing runbook uniting RTX 3050 `h264_nvenc` rendering (`run_nfl_video_producer.py`) with DaVinci Resolve Studio / Bridge automation via the **`davinci-resolve`** (live Scripting API) and **`davinci-resolve-advanced`** (offline interchange, Fairlight bus, `.drx`, and deliverable QC) MCP servers.

---

## 1. Pre-Flight: Resolve Bridge, `D:\` Containment & Finishing Plan

1. **Enforce Strict `D:\` Containment**: Export `$env:TEMP="D:\NFL AI\cache\temp"; $env:TMP="D:\NFL AI\cache\temp"; $env:TMPDIR="D:\NFL AI\cache\temp"` before every script or render export.
2. **Generate Interchange & MCP Execution Plans Offline**:
   ```powershell
   $env:TEMP="D:\NFL AI\cache\temp"; $env:TMP="D:\NFL AI\cache\temp"
   python "D:\NFL AI\tools\resolve_timeline_sync.py"
   python "D:\NFL AI\tools\davinci_resolve_finisher.py" --dry-run
   ```
   Outputs in `D:\NFL AI\cache\postprod_sync\`:
   - `super_bowl_li_timeline.fcpxml` & `super_bowl_li_timeline.edl` (`30fps` non-drop `01:00:00:00`, `1920x1080`, `48 kHz`)
   - `resolve_mcp_sync_plan.json` & `davinci_resolve_mcp_finishing_plan.json`
   - `youtube_upload_bundle.json` (YPP metadata + `1280x720` thumbnail + `9:16` Short reference)
   *(Supported CLI flags on `davinci_resolve_finisher.py`: `--dry-run`, `--export-plan`, and `--apply-lut-preview` generating a vectorized trilinear 3D LUT split-screen comparison at `D:\NFL AI\cache\postprod_sync\lut_preview_comparison.jpg`.)*
3. **Check Live Resolve Connection (`davinci-resolve` MCP)**:
   - Call `resolve_control(action="runtime_mode")` -> `resolve_control(action="launch", params={"headless": true})` (if not running; headless avoids modal dialogs) -> `resolve_control(action="get_version")`.
   - *Edition Note (`instructions.md`)*: External Python scripting requires Studio natively, or free Resolve `21.0.x` via in-app `Workspace > Scripts > resolve_bridge`; Resolve `21.1+` moved Python scripting to Studio only.
   - Wrap multi-step live edits with `resolve_control(action="begin_execution")` / `end_execution()` and validate risky calls with `resolve_control(action="inspect_operation")`.

---

## 2. Multi-Track `V1`/`V2` + `A1`–`A3` `.fcpxml` / `.edl` Conform

### 2.1 Canonical Track Layout (`30fps` NDF, `3,600.0s` / `108,000` Frames)

| Track | Content Source | Technical Invariant |
| :--- | :--- | :--- |
| **`V1`** | `13` Chapter CV Chunks (`chunk_ch01..13.mp4` or master segments) | `1920x1080 @ 30fps`, `yuv420p`, Broadcast HD VBR (`>= 7.5 Mbps`) |
| **`V2`** | Remotion 4.x 3D Motion Plates (`D:\NFL AI\cache\remotion_plates\*.mp4`) | Aligned at exact Modality 2 (`win_prob_chart`/`historical_chart`) & Modality 3 (`head_to_head`/`player_dossier`) timecodes |
| **`A1`** | Studio Vietnamese Voice Bed (`Fenrir`, `Charon`, `Puck`) | `48 kHz` stereo, 2-pass linear calibrated (`std < 0.4 LU`), `<= 1.0s` pause |
| **`A2`** | Sidechain-Ducked 5-Mood BGM (`suspense`, `despair`, `comeback`, `climax`, `celebration`) | `48 kHz` stereo, `30ms/700ms` ducking, `bgm_license_manifest.json` verified |
| **`A3`** | Stadium Room-Tone & Event SFX (`referee_whistle`, `crowd_cheer`, `crowd_roar`, `tackle_impact`, `whoosh_transition`) | `48 kHz` stereo triggers synced to `SceneCue.audio_meta` |
| **Markers** | `13` Chapter Markers (`timeline_markers`) | Resolve colors: `Blue`, `Cyan`, `Green`, `Red`, `Purple`, `Yellow`, `Lemon`, `Pink`, `Fuchsia`, `Mint`, `Sky`, `Lavender` |

### 2.2 Safe MCP Conform Workflow

1. **Offline Interchange Pre-Flight (`davinci-resolve-advanced`)**:
   - `editorial(action="parse_interchange", ...)` + `editorial(action="conform_manifest", ...)` to confirm zero offline media, handle starvation, or retime drops.
   - `conform(action="analyze_media", ...)` + `conform(action="snapshot", params={"action": "ingest_xml", ...})` to create a baseline snapshot.
2. **Live Project & Timeline Import (`davinci-resolve`)**:
   - `project_manager(action="safe_project_create", params={"name": "NFL_SB_LI_V4_Master", "dry_run": false})`
   - `media_pool(action="safe_import_media", ...)` -> stage footage, Remotion plates, and audio stems.
   - `timeline(action="import_timeline_checked", params={"path": "D:\\NFL AI\\cache\\postprod_sync\\super_bowl_li_timeline.fcpxml", "import_source_clips": true, "sanitize_media": true})` *(Always prefer `import_timeline_checked` over raw `import_into_timeline`.)*
   - Verify structure: `timeline(action="probe_timeline_structure")` and `timeline(action="detect_gaps_overlaps")`.
   - Attach chapter markers via `timeline_markers(action="add", params={"timecode": ..., "color": ..., "name": ...})`.

---

## 3. `33x33x33` `.cube` Color Group Grading (`nfl_films_broadcast_33.cube`)

`D:\NFL AI\assets\luts\nfl_films_broadcast_33.cube` is a calibrated `33^3` 3D LUT providing warm-gold NFL Films highlight roll-off, rich stadium emerald/navy shadow contrast, Rec.709 legal clamping, and neutral skin-tone preservation on player portraits.

### 3.1 Live LUT Install, Refresh & Color Group Application (`davinci-resolve`)

1. Inspect Resolve's master LUT directory: `lut(action="path")`.
2. Install into the writable `MCP/` subfolder:
   ```text
   lut(action="install", params={
     "name": "nfl_films_broadcast_33.cube",
     "source_path": "D:\\NFL AI\\assets\\luts\\nfl_films_broadcast_33.cube",
     "overwrite": true
   })
   ```
   Save the returned `set_lut_path` (e.g., `MCP/nfl_films_broadcast_33.cube`).
3. **CRITICAL**: Call **`project_settings(action="refresh_luts")`** immediately after `lut.install` — `Graph.SetLUT()` silently fails on newly copied LUTs without a refresh!
4. Assign Color Groups (`track_index` is 1-based, `item_index` is 0-based):
   - `project_settings(action="add_color_group", params={"name": "NFL_Broadcast_Master_Grade"})`
   - `timeline_item_color(action="assign_color_group", params={"group_name": "NFL_Broadcast_Master_Grade", "track_type": "video", "track_index": 1, "item_index": 0})` *(repeat per V1 clip; keep V2 Remotion plates separate or neutral if already Rec.709 mastered)*.
5. Inspect before grading via **`timeline_item_color(action="grade_evidence_base")`**, apply primary balance with `timeline_item_color(action="safe_set_cdl", ...)` (`NodeIndex` is 1-based), and attach the LUT on the Color Group post-clip node (`graph(action="set_lut", params={"node_index": 1, "lut_path": "<set_lut_path>", "source": "color_group_post"})`).
6. Validate Rec.709 broadcast limits offline using `davinci-resolve-advanced`: `drx(action="gamut_legal", ...)` & `drx(action="scope_read", ...)`.

---

## 4. Fusion Broadcast Glow / Halation & WYSIWYG Proof Rule

- **Offline Declarative Comp (`davinci-resolve-advanced`)**: `fusion(action="list_templates")` -> `fusion(action="generate", ...)` or `fusion(action="to_api_calls", ...)`.
- **Live Item Comp (`davinci-resolve`)**:
  - Attach comp: `timeline_item_fusion(action="add_comp", params={"track_type": "video", "track_index": 1, "item_index": 0})` (or `import_comp`).
  - Add nodes safely: `fusion_comp(action="safe_add_tool", params={"tool_type": "Glow", "name": "BroadcastGlow"})` / `"FilmGrain"` / `"ColorCorrector"`, configure with `fusion_comp(action="safe_set_inputs", ...)`, and wire with `fusion_comp(action="safe_connect_tools", ...)`.
- **CRITICAL WYSIWYG PROOF RULE**: Never claim a Fusion or Color grade worked based on `fusion_comp` readback or `timeline(action="thumbnail_contact_sheet")` (contact sheets decode source media and **exclude** Fusion/grades; Resolve `21.0.4+` can also ignore `AddFusionComp` edits at render time). Always verify on the Color page with **`gallery_stills(action="grab_and_export", params={"folder_path": "D:\\NFL AI\\test_tmp", "format": "png"})`** or an extracted rendered frame!

---

## 5. Fairlight `-16.0 LUFS` Bus Verification

1. **Live Inspection (`davinci-resolve`)**:
   - Inspect all 3 audio lanes (`1=Voice`, `2=BGM`, `3=SFX`) with `timeline(action="probe_audio_track", params={"track_index": 1..3})` and `timeline(action="fairlight_boundary_report")`.
   - Optionally load saved bus presets via `project_settings(action="apply_fairlight_preset", ...)`.
2. **Offline Fairlight Bus Patching (`davinci-resolve-advanced`)**:
   - Resolve's live scripting API lacks direct bus-routing controls. Use `fairlight(action="read_buses_from_db")` / `read_buses_from_blob` -> `fairlight(action="backup")` -> `fairlight(action="import_template")` (with `restore` rollback) to verify `A1`/`A2`/`A3` route cleanly into the `-16.0 LUFS` stereo Master Bus.

---

## 6. Master Render Queue & Automated Deliverable QC

1. **Stage Delivery Intent (`davinci-resolve`)**:
   - Inspect targets: `render(action="list_delivery_targets")` -> `render(action="resolve_delivery_target", params={"target": "youtube"})`.
   - Validate path & settings strictly on `D:\`: `render(action="validate_render_settings", params={"settings": {"TargetDir": "D:\\NFL AI\\output"}, "require_temp_target": false})`.
   - Prepare job: `render(action="prepare_delivery_job", params={"target": "youtube", "target_dir": "D:\\NFL AI\\output", "custom_name": "super_bowl_li_1hour_doc_resolve"})` (or `render(action="prepare_render_job", ...)` with explicit `from_preset`).
2. **Render & Mandatory Anti-Collapse Verification (`issue #164` Guard)**:
   - Start & poll: `render(action="start")` -> `render(action="is_rendering")` / `render(action="get_job_status", params={"job_id": "..."})`.
   - **NEVER trust `JobStatus == Complete` alone!** Before deleting the render job, run **`render(action="verify_output", params={"job_id": "...", "expected_duration_seconds": 3600.0})`** to confirm full `108,000`-frame extent and non-stub file size.
3. **Final Compliance Audit (`davinci-resolve-advanced` + YPP Shield)**:
   - `deliverable(action="spec_from_authored", ...)` -> `deliverable(action="deliverable_qc", ...)` + `deliverable(action="loudness_qc", ...)` (`-16.0 ± 1.0 LUFS`, `TP <= -1.5 dBFS`) + `deliverable(action="reframe_blanking_check", ...)`.
   - Run `python "D:\NFL AI\tools\audit_youtube_monetization.py"` (`12/12 PASS` mandatory) and `python "D:\NFL AI\run_nfl_video_producer.py" --qc-only ...` (`14/14 PASS`).
