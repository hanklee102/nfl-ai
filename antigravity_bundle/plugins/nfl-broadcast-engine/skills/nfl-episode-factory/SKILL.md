---
name: nfl-episode-factory
description: >-
  Master SOP for producing 1-hour (13-Chapter) NFL documentaries via produce_episode_v62.py or Pure-Gemini /swarm, colab-mcp GPU offload, the mandatory CapCut 4-Pane Draft Gate, V7.5 hero climax upgrades, and approved NVENC/OTIO master renders.
---

# NFL Episode Factory: V6.2 SOTA 16-Tool Hybrid & CapCut Draft-First SOP

Master SOP for executing `D:\NFL AI` (**V6.2 SOTA 16-Tool Hybrid Broadcast Architecture**) onto any classic NFL matchup (e.g., Super Bowl LI `2016_21_NE_ATL`, Super Bowl XLIX, 13 Seconds KC vs. BUF). Delivers a mandatory **CapCut Desktop Pro 4-Pane Draft** (`output/remotion_draft_preview.html` + unbaked 6-track `.otio`) before any full encode, followed upon user approval by a `1920x1080 @ 30fps`, `3,600.0s ± 2.0s` (`108,000`-frame) documentary, `< 2.0 MB` `1280x720` thumbnail, `1080x1920` `9:16` Short, **`14/14` Broadcast QC PASS**, and **`12/12` YPP Monetization PASS** (`GREEN_DOLLAR_FULL_MONETIZATION`).

---

## 0. The 5-Skill V6.2 Plugin Suite & Dual Orchestration

Every production layer maps directly to one specialized skill inside `nfl-broadcast-engine` (`v7.8.0`):

| V6.2 Layer | Companion Skill (`nfl-broadcast-engine/skills/`) | Primary Responsibility |
| :--- | :--- | :--- |
| **Orchestration & Draft Gate** | **`nfl-episode-factory`** *(this skill)* | Stages 0–4 coordination (`produce_episode_v62.py` `run_workflow` & `/swarm`), CapCut 4-Pane Draft Gate (`PreToolUse` render lock), `colab-mcp` offload, `D:\` containment |
| **Engine 1: 16-Tool CV & Audio** | **`sports-video-editing-mastery`** | `nflreadpy` PBP ground truth, `PySceneDetect`+`UniVTG` smart cuts, `SAM2`+`PnLCalib` under-boot foot-halos, `Practical-RIFE` `0.55x` slow-mo, `roboflow/sports` Voronoi, `beat_this`+`WhisperX` J/L-cuts & `-16.0 LUFS` Blumlein stereo |
| **Engine 2: Remotion 4.x Studio** | **`remotion-sports-motion-graphics`** | `remotion_studio/` 6 Y-band-safe (`y=100..855`) 16:9 3D plates, `9:16` `VerticalTeaserShort`, decluttered `74`-sequence `DocumentaryDraftTimeline.tsx`, and CapCut 4-Pane Draft (`build_remotion_draft_preview.py`) |
| **Engine 4: V7.5 Climax Cinema** | **`blender-prime-vision-cinema`** | Headless Blender 4.2 `OPTIX` 3D Real-Player Freeze Parallax on ghost-free turf, full-body 22-player turf mattes, 4K Chrome RGBA headshot HUD, `1.62x` RIFE `0.38x` punch-in, and `pedalboard` `48kHz` cinema foley |
| **Engine 3: NVENC, OTIO & Resolve** | **`davinci-resolve-broadcast-finishing`** | Approved `run_nfl_video_producer.py` (`h264_nvenc` VBR), unbaked 6-track `super_bowl_li_v6_unbaked.otio` + `.srt`/`.ass`, `V1`/`V2` `.fcpxml`/`.edl`, `nfl_films_broadcast_33.cube`, and `davinci-resolve` MCP |
| **Compliance & Revenue Shield** | **`youtube-sports-monetization`** | 12-Gate Fair-Use (§ 107), Content ID `0%` bleed (`-an` + `audio-separator`), `containsSyntheticMedia`, `$` Green lexicon (`tools/audit_youtube_monetization.py`) |

### Dual Orchestration Modes & Pure-Gemini Policy
- **Deterministic Episode Production (`run_workflow`)**: Execute `tools/workflows/produce_episode_v62.py` (`tools/workflows/workflow.json` args: `episode_slug`, `nflverse_game_id`, `chapters=13`, `use_colab_offload=false`, `approved_master_render=false`). Runs top-level `await phase(...)` & `parallel(...)` with schema-validated `agent(...)` workers and halts cleanly at **Stage 3 (`[DRAFT_GATE_LOCKED]`)** unless `approved_master_render=true`.
- **Multi-Module Engineering & QA (`/swarm`)**: Use `workspace: "inherit"` on non-Git `D:\NFL AI` with 100% disjoint file ownership. Assign Pure-Gemini models exclusively (Zero Claude / Zero GPT; avoid `Orchestrator` dynamic router on pixel/FFmpeg workers):
  - `gemini-4-carbon-high`: Coordinator & Core CV/Audio/Visuals/Remotion
  - `gemini-4-argon-high`: Cross-Variant `verifier` & NVENC/`.otio`/DaVinci Resolve MCP
  - `gemini-4-hydrogen-xhigh`: 13-Chapter `tasks` sharding & spatial frame inspection
  - `gemini-3.8-flash-high`: `monitor` watchdog & repetitive MCP batch steps

---

## Core Pipeline Contracts (M1–M5 + V6.2 16-Tool Arsenal)

| Module / Tool | Entrypoint / Cache Artifact | V6.2 Contract Invariant |
| :--- | :--- | :--- |
| **16-Tool GitHub Arsenal** (`tools/install_sports_arsenal.py`) | `--verify` -> `tools/vendor/arsenal_manifest.json` (`16/16 PASS`) | Unifies `D:\NFL AI\vendor_pkgs` (first on `sys.path`) & `tools/vendor` (`supervision`, `sports`, `scenedetect`, `auto-editor`, `ffmpeg-python`, `pyloudnorm`, `nflreadpy`, `opentimelineio`, `beat_this`, `whisperx`, `audio-separator`, `sam2`, `Practical-RIFE`, `PnLCalib`, `UniVTG`, `MMAudio`) with CUDA active and `0` bytes on `C:\`. |
| **V8 Storyline & Glossary Guard** (`src/storyline_arsenal_v8.py`) | `sb51_verified_quotes.json`, `sb51_temporal_causal_graph.json` | `NFLVietnameseGlossaryGuard` (`0` soccer calques across 42+ banned terms) + `TemporalCausalStoryGraph` (`valid_at_elapsed_sec <= game_clock_sec`) + `DocumentaryQuoteAndResearchEngine` (*Mic'd Up* primary quotes) + `WritersRoomStateGraph` (`langgraph`+`dspy` `|ΔWPA|` writers' room). |
| **V6 Football IQ** (`src/nfl_pbp_intelligence.py`) | `sb51_pbp_2016_21_NE_ATL.json`, `cue_to_pbp_index.json`, `get_cue_pbp_context` | Grounds all 198 cues in 193 official `nflreadpy` plays (EPA, WPA, exact jersey/team, `0%` wrong-team lock, ceremonial non-play gating). |
| **Smart Cuts & `UniVTG`** (`tools/smart_footage_cutter.py`) | `all_chapters_smart_cuts.json` + `v6_semantic_play_index.json` | `PySceneDetect` + `auto-editor` + `UniVTG` semantic span scoring across 13 reels (`-an`, `>= 12.5%` bug crop, `<= 5.5s` bursts, `38/38` explicit `clip_start_sec` honored). |
| **Foot-Halo & `Practical-RIFE`** (`src/player_foot_tracker.py`, `src/optical_flow_slowmo.py`) | `beat2_foot_tracks.json`, `cache/rife_slowmo/rife_slowmo_manifest.json` | `PnLCalib` Hough yard-line homography `H(t)` + `SAM2`/`MaskRCNN`/`KeypointRCNN` under-boot ankle occlusion (`0` rings on non-turf) + `Practical-RIFE` CUDA `0.55x` & `< 0.9ms` DIS flow `cv2.remap` (zero `addWeighted` ghosting). |
| **Pure-Gemini `vi-VN` TTS & Zero-Pumping Audio** (`src/tts_generator.py`, `src/spectral_unmasking_ducking.py`, `src/audio_stitching.py`) | `bgm_downbeat_grid.json`, `word_timestamps_align.json`, `v6_jl_cut_offsets.json` | `100%` Google `google.genai` `vi-VN` TTS (`allow_fallback=False`, `0` Franken-phonetics, `0.0 st` PitchShift) + `ZeroPumpingSpectralDucker` (`min_bridge_gap_sec = 2.00s`, `std <= 1.20 dB`, 32-band `280–3,600 Hz` STFT unmasking) + `beat_this`/`WhisperX` J/L-cuts & 6 Golden Breaths + Blumlein stereo (`L != R`) at **`-16.0 ± 1.0 LUFS`**, `TP <= -1.5 dBTP`. |
| **Remotion & CapCut Draft** (`remotion_studio/`, `tools/build_remotion_draft_preview.py`) | `cache/remotion_plates/*.mp4`, `output/remotion_draft_preview.html`, `draft_review_manifest.json` | 6 anti-spoiler 16:9 3D plates (`x=120..1800, y=100..855`), `9:16` Short (`-15.5 LUFS`), decluttered `74`-sequence `DocumentaryDraftTimeline.tsx`, and CapCut Pro 4-Pane Draft (`"awaiting_user_approval": true`). |
| **Unbaked `.otio` & NVENC** (`src/otio_timeline_exporter.py`, `run_nfl_video_producer.py`) | `output/super_bowl_li_v6_unbaked.otio`, `super_bowl_li_vi.{srt,ass}`, `super_bowl_li_1hour_doc.mp4` | 6-track unbaked `.otio` (`V1..V3`, `A1..A3`) + `.srt`/`.ass` (`MarginV=125`); `PreToolUse`-guarded NVENC VBR (`-cq 19 -b:v 7500k -maxrate 12000k`) + **`14/14` Broadcast QC** + **`12/12` YPP Shield**. |

---

## Stage 0: Pre-Flight `D:\` Containment, 3-Hook Shield, 16-Tool Arsenal & Colab Offload

1. **Enforce Strict `D:\` Containment (`0` Bytes on `C:\`)**:
   ```powershell
   $env:TEMP = "D:\NFL AI\cache\temp"; $env:TMP = "D:\NFL AI\cache\temp"; $env:TMPDIR = "D:\NFL AI\cache\temp"
   $env:PIP_CACHE_DIR = "D:\NFL AI\cache\pip"; $env:HF_HOME = "D:\NFL AI\cache\hf"
   $env:TORCH_HOME = "D:\NFL AI\cache\torch"; $env:NFLREADPY_CACHE_DIR = "D:\NFL AI\cache\nflverse"
   $env:SAM2_BUILD_CUDA = "0"; $env:EASYOCR_MODULE_PATH = "D:\NFL AI\cache\easyocr"
   $env:npm_config_cache = "D:\NFL AI\cache\npm"; $env:XDG_CACHE_HOME = "D:\NFL AI\cache\xdg"
   $env:PUPPETEER_CACHE_DIR = "D:\NFL AI\cache\browsers"
   ```
2. **Verify 3-Hook Workspace Shield & 16/16 GitHub Arsenal**:
   - Confirm `.agents/hooks.json` wires `PreInvocation` (`pre_invocation_guard.py`), grouped `PreToolUse` (`pre_tool_render_guard.py` locking blind renders & unverified YouTube uploads), and `Stop` (`stop_cache_guard.py` supporting `continuationActive` + Draft Review Mode).
   - Verify all 16 vendored packages and CUDA:
     ```powershell
     python "D:\NFL AI\tools\install_sports_arsenal.py" --verify
     python "D:\NFL AI\.agents\scripts\pre_tool_render_guard.py" --self-test
     ```
3. **Colab V6.2 GPU Offload (`tools/colab_offload_pack.py --v6-pack` / `colab-mcp`)**:
   - For new 3-hour raw game feeds, generate the 5-stage V6 GPU pack (`UniVTG`, `SAM2`+`PnLCalib`, `Practical-RIFE`, `audio-separator`+`WhisperX`+`beat_this`) via `python "D:\NFL AI\tools\colab_offload_pack.py" --v6-pack` or dispatch to Colab T4/L4/A100 via `googlecolab/colab-mcp` (`config/colab_mcp_setup.json`), importing checkpoints cleanly into `D:\NFL AI\cache\`.

---

## Stage 1: 13-Chapter PBP Grounding & 3-Tier Anti-Spoiler Sharding

1. **Ground Script in `nflreadpy` Play-by-Play & V8 Storyline Arsenal (`src/nfl_pbp_intelligence.py`, `src/storyline_arsenal_v8.py`, `src/narrative_engine.py`)**:
   - Map all ~198–200 `SceneCue`s across **7 Acts / 13 Chapters (`0.0s..3600.0s`)** to official `nflverse` plays (`cue_to_pbp_index.json`), validating `0` soccer calques via `NFLVietnameseGlossaryGuard` and chronological `valid_at_elapsed_sec <= game_clock_sec` seeds/payoffs via `TemporalCausalStoryGraph`.
   - Enforce chronological 3-tier anti-spoiler gating:
     - **`pre_game` (Acts 1–2 / `ch<=3` H2H)**: After Cold Open (`cue001–002` `28-3`/`99.8%` -> `cue003` reset `NE 0 - ATL 0`), show 2016 regular-season stats ONLY.
     - **`in_game` (Acts 3–6 / Chs 4–11)**: Cumulative live game stats ONLY; block `34-28`, `FINAL`, and `win_prob_miracle_998`.
     - **`post_game` (Act 7 / Chs 12–13)**: Unlock `34-28 OT`, `466 YDS`, `93` snaps, `win_prob_miracle_998.mp4`, and `historical_autopsy_93snaps.mp4`.
   - Cast `"Fenrir"` (play-by-play), `"Charon"` (All-22 analyst), and `"Puck"` (color), rotate all 5 visual modalities (`>= 75%` transformative density, 15 non-frozen All-22 presets), and pass `NFLDocumentaryScript.validate(raise_on_error=True)`.

---

## Stage 2: V6 SOTA CV, Rhythm-Synced Blumlein Audio & Remotion 3D Plates

1. **Smart Cuts, Foot-Halo & `Practical-RIFE` (`sports-video-editing-mastery`)**:
   - Index `all_chapters_smart_cuts.json` + `v6_semantic_play_index.json` (`38/38` explicit `clip_start_sec` honored, `-an`, `<= 5.5s` bursts, `>= 12.5%` crop).
   - Precompute Beat-2 `PnLCalib` + `SAM2` under-boot foot-halo tracks (`cache/player_tracks/beat2_foot_tracks.json`) and `Practical-RIFE` `0.55x` slow-mo bursts (`cache/rife_slowmo/`).
2. **Remotion 4.x Plates & `9:16` Short (`remotion-sports-motion-graphics`)**:
   - Render and verify all 6 `1920x1080 @ 30fps` 3D plates inside `x=120..1800, y=100..855` + `output/super_bowl_li_teaser_short_9x16.mp4` (`-15.5 LUFS`) via `python "D:\NFL AI\tools\render_remotion_plates.py" --render-all` and `--verify`.
3. **Neural Rhythm & 3-Track True-Stereo Audio (`src/cinematic_sound_engine.py`, `src/audio_stitching.py`)**:
   - Build `bgm_downbeat_grid.json` (`beat_this`), `word_timestamps_align.json` (`WhisperX`), and `v6_jl_cut_offsets.json` (J/L-cuts + 6 Golden Breaths).
   - Synthesize pure-Vietnamese Google Gemini TTS (`allow_fallback=False`, `language_code="vi-VN"`, `0.0 st` pitch) and mix `A1` Studio Voice + `A2` `ZeroPumpingSpectralDucker` 5-mood BGM (`< 2.0s` pauses bridged flat, 32-band STFT pocket) + `A3` `audio-separator`/`MMAudio` Blumlein stereo (`L != R`) to **`-16.0 ± 1.0 LUFS`**, `TP <= -1.5 dBTP` (`pyloudnorm` + `read_file` ear-check verified).

---

## Stage 3: Mandatory CapCut Pro 4-Pane Draft & `.otio` Gate (STOP FOR REVIEW)

> [!IMPORTANT]
> **Zero Blind Renders**: Never run `run_nfl_video_producer.py` before building and presenting the CapCut Pro 4-Pane Draft! `.agents/scripts/pre_tool_render_guard.py` enforces `"decision": "deny"` while `draft_review_manifest.json` has `"awaiting_user_approval": true`.

1. **Export Unbaked 6-Track `.otio`, `.srt` & `.ass` (`src/otio_timeline_exporter.py`)**:
   ```powershell
   python -m src.otio_timeline_exporter
   ```
   Produces `output/super_bowl_li_v6_unbaked.otio` (`V1..V3`, `A1..A3`), `output/super_bowl_li_vi.srt`, and `output/super_bowl_li_vi.ass` (`MarginV=125`).
2. **Build CapCut Desktop Pro 4-Pane Draft (`tools/build_remotion_draft_preview.py`)**:
   ```powershell
   python "D:\NFL AI\tools\build_remotion_draft_preview.py"
   ```
   Generates `output/remotion_draft_preview.html` (4-pane NLE shell, `16x` default zoom at `2300s`, V4 vs. V6 Before/After slider, `2.4x` ankle occlusion loupe), syncs the `74`-sequence `DocumentaryDraftTimeline.tsx` (`tools/launch_remotion_draft_studio.ps1`), and sets `cache/remotion_draft/draft_review_manifest.json` (`"awaiting_user_approval": true`).
3. **Pause & Request User Sign-Off**: Present `output/remotion_draft_preview.html` (or run nightly via `config/nightly_nfl_automation.sidecar.json` stopping here). Proceed to Stage 4 **only** after explicit user approval!

---

## Stage 4: Approved NVENC Master Render, Resolve MCP & 12-Gate YPP Audit

Once the user explicitly approves the CapCut Draft (or passes `approved_master_render=true` to `produce_episode_v62.py`):

1. **Approved 13-Chunk RTX 3050 NVENC Render (`run_nfl_video_producer.py`)**:
   ```powershell
   python "D:\NFL AI\run_nfl_video_producer.py" --full --force-render --workers 3 --approved-master
   ```
   Encodes `h264_nvenc` VBR (`-preset p4 -rc vbr -cq 19 -b:v 7500k -maxrate 12000k`) chunks -> `-c copy` `output/super_bowl_li_1hour_doc.mp4` + `< 2.0 MB` `1280x720` thumbnail (`tools/generate_thumbnail_and_shorts.py`).
2. **14-Check Broadcast QC & Regression Suite**:
   ```powershell
   python "D:\NFL AI\run_nfl_video_producer.py" --qc-only "D:\NFL AI\output\super_bowl_li_1hour_doc.mp4"
   $env:TEMP = "D:\NFL AI\test_tmp"; $env:TMP = "D:\NFL AI\test_tmp"
   python -m unittest discover -s "D:\NFL AI\tests" -p "test_*.py"
   ```
   Require **`14/14` QC PASS** (`output/qc_report.json`), `compose_frame >= 60 FPS`, and **0 test failures/errors**.
3. **DaVinci Resolve MCP Finishing & 12-Gate YPP Shield**:
   ```powershell
   python "D:\NFL AI\tools\resolve_timeline_sync.py"
   python "D:\NFL AI\tools\davinci_resolve_finisher.py" --dry-run
   python "D:\NFL AI\tools\audit_youtube_monetization.py"
   python "D:\NFL AI\tools\build_qc_director_ui.py"
   python "D:\NFL AI\.agents\scripts\stop_cache_guard.py"
   ```
   Require **`12/12 PASS` (`GREEN_DOLLAR_FULL_MONETIZATION`)** in `output/youtube_monetization_report.json` (checked by `pre_tool_render_guard.py` before `youtube-auto-uploader` MCP), inspect `output/qc_director_monitor.html`, and confirm `stop_cache_guard.py` returns `{"decision": "allow"}` with `0` bytes leaked to `C:\`.
