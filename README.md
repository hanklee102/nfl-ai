# NFL AI Broadcast Engine (V6.2 Hybrid · V7.5–V8.5 Prime Vision Cinema · V7.8 Pure-Gemini `vi-VN` Audio · V8 Storyline Arsenal)

End-to-end automated NFL broadcast documentary production studio engineered for **1-hour (13-Chapter, 3,600s) documentaries**, **Prime Vision × NFL Films 3D Freeze-Parallax climax sequences**, **Remotion 4.x 3D motion graphics + CapCut Pro 4-Pane Draft Gate**, **Pure-Gemini `vi-VN` multi-voice narration with 3-layer zero-pumping spectral unmasking (`-16.0 LUFS`)**, **OpenTimelineIO (`.otio`) & DaVinci Resolve finishing**, and **12-Gate YouTube Partner Program (YPP) monetization auditing**.

---

## Core Architecture & Included Tools

### 1. Core Pipeline (`src/` & Root Entrypoints)
- **`run_nfl_video_producer.py` / `run_nfl_pipeline.py`**: Master production CLI drivers (Chunked NVENC / CPU rendering, `--draft-only`, `--approved-master`, QC orchestration).
- **M1 Narrative & V8 Storyline Intelligence**:
  - `src/narrative_engine.py`: 7 Acts / 13 Chapters (~198–200 cues, ~8,000 Vietnamese words, 3-tier anti-spoiler telemetry: `pre_game`, `in_game`, `post_game`).
  - `src/storyline_arsenal_v8.py`: Vietnamese NFL Glossary Guard (0 soccer calques across 42+ banned terms), Temporal Causal Story Graph, verified quote engine, and multi-agent Writers' Room graph.
  - `src/nfl_pbp_intelligence.py`: `nflreadpy` (`polars`) play-by-play EPA/WPA ground-truth alignment.
- **M2 Pure-Gemini `vi-VN` TTS & Zero-Pumping Broadcast Audio**:
  - `src/tts_generator.py` & `src/api_key_manager.py`: Official `google-genai` multi-voice Gemini TTS (`Fenrir`, `Charon`, `Puck`) with multi-key rotation and SHA-256 caching.
  - `src/spectral_unmasking_ducking.py`: 3-layer zero-pumping music architecture (zero-phase RMS pre-leveling + phrase-bridged envelope + 32-band Hann COLA STFT vocal formant carving).
  - `src/audio_stitching.py` & `src/cinematic_sound_engine.py`: 48 kHz Blumlein stereo mixing, `-16.0 LUFS` ITU-R BS.1770-4 normalization (`pyloudnorm`), `beat_this` rhythm grids, and WhisperX alignment.
- **M3 Media, Sports CV & Optical Flow**:
  - `src/media_fetcher.py`, `src/video_ingestion.py`, `src/acoustic_detector.py`, `src/play_boundary.py`, `src/scorebug_ocr.py`.
  - `src/sports_video_arsenal.py`, `src/player_foot_tracker.py`, `src/tactical_analyzer.py`, `src/optical_flow_slowmo.py`: `PnLCalib` field homography, `SAM2` / `MaskRCNN` / `KeypointRCNN` under-boot foot-halos, Voronoi pitch control, and `Practical-RIFE` + DIS optical-flow slow-motion.
- **M4 Visuals, Engine 3 NVENC, OTIO & QC**:
  - `src/visual_assets.py`, `src/omni_transitions.py`, `src/video_composer.py`, `src/otio_timeline_exporter.py`, `src/deliverables.py`, `src/qc_inspector.py`, `src/youtube_monetization_auditor.py`, `src/hardware_profile.py`.

### 2. Full Production Toolset (`tools/`)
- **Environment & Arsenals**:
  - `tools/bootstrap_target_pc.py`: Hardware-aware installer & verifier (auto-selects CPU vs CUDA PyTorch, installs Antigravity plugin/rules/MCP configs, runs `npm.cmd ci`, runs tests).
  - `tools/install_sports_arsenal.py`: Installs & verifies the 16-tool V6 open-source sports CV/audio arsenal (`vendor_pkgs/` + `tools/vendor/` with strict `D:\` containment).
  - `tools/install_storyline_arsenal.py`: Installs & verifies the 11-tool V8 Storyline & Research arsenal (`crawl4ai`, `knowledge-storm`, `gpt-researcher`, `MetaGPT`, `langgraph`, `dspy`, `pydantic-ai`, `instructor`, `lightrag`, `graphiti-core`, `nflreadpy`).
  - `tools/package_nfl_ai_bundle.py`: Reproducible ZIP64 full-offline packager.
  - `tools/colab_offload_pack.py`: Generates Google Colab T4/L4 GPU offload notebooks & `colab-mcp` runtime payloads.
- **Blender 3D Prime Vision & Telestrator Engines**:
  - `tools/blender_espn_telestrator_demo.py`, `tools/blender_v7_hightower_ar.py`, `tools/blender_v75_cinema_parallax.py`, `tools/blender_v80_multi_climax.py`, `tools/blender_v80_tactical_dioramas.py`, `tools/blender_v85_climax_engine.py`, `tools/blender_v85_tactical_3d.py`, `tools/blender_v90_3d_stills.py`.
  - `tools/mcp/`: Headless **NFL Blender MCP Server**, Blender addon (`nfl_blender_mcp_addon.py`), and procedural 3D stadium/player builder (`nfl_3d_assets_builder.py`).
- **HUD, Audio Mastering, Remotion & Editorial Finishing**:
  - `tools/v75_prime_vision_hud.py`, `tools/v75_cinema_audio_and_mux.py`, `tools/v75_gemini_tts_15s_builder.py`, `tools/v7_canvas_story_hud.py`, `tools/v7_pedalboard_audio_master.py`, `tools/assemble_v7_demo.py`.
  - `tools/build_v78_pilot_tts.py`, `tools/build_v78_pilot_audio.py`, `tools/build_v78_pilot_video.py`.
  - `tools/build_v80_prime_hud_atlas.py`, `tools/build_v80_full_cinema_9min.py`, `tools/build_v85_hud_audio_master.py`, `tools/build_v85_timeline_and_plates.py`, `tools/verify_v85_cinema_qc.py`.
  - `tools/v10_ingest_and_contract_gate.py`, `tools/export_v10_otio_and_draft.py`, `tools/build_qc_director_ui.py`, `tools/forensic_video_autopsy.py`.
  - `tools/render_remotion_plates.py`, `tools/build_remotion_draft_preview.py`, `tools/launch_remotion_draft_studio.ps1`.
  - `tools/smart_footage_cutter.py`, `tools/resolve_timeline_sync.py`, `tools/davinci_resolve_finisher.py`, `tools/generate_thumbnail_and_shorts.py`, `tools/audit_youtube_monetization.py`.
  - `tools/workflows/produce_episode_v62.py` & `workflow.json`: Deterministic multi-stage workflow pausing at the CapCut 4-Pane Draft Gate.
  - `cache/build_storyboard.py`: 198-scene storyboard contact-sheet & keyframe generator.

### 3. Motion & HUD Studios
- **`remotion_studio/`**: Remotion 4.x studio (`src/`, `scripts/`, `public/`, `package.json`, `package-lock.json`) for 6 anti-spoiler 16:9 3D plates, 9:16 vertical teaser shorts, and the 74-sequence `DocumentaryDraftTimeline.tsx`.
- **`v7_motion_studio/`**: 4K Chrome Vector RGBA HTML HUD stages (`hud_stage_v7.html`, `hud_stage_v75.html`, `hud_cards_v80.html`, `hud_v85_clean.html`).

### 4. Antigravity Rules, Hooks, MCP & Plugin Bundle
- **`.agents/`**: Workspace rules (`rules/AGENTS.md`), 3-Hook Shield (`hooks.json` + `scripts/pre_invocation_guard.py`, `pre_tool_render_guard.py`, `stop_cache_guard.py`), Blender MCP config (`mcp_config.json`), and local skill (`skills/blender-espn-telestrator/`).
- **`antigravity_bundle/`**: Portable Antigravity plugin (`plugins/nfl-broadcast-engine/` with 6 domain skills), Pure-Gemini global rules template, global MCP server template (`colab-mcp` + `chrome-devtools`), and nightly automation sidecar template.

### 5. Included Project Assets (`assets/`)
- `assets/luts/nfl_films_broadcast_33.cube`: 33×33×33 NFL Films cinema color LUT.
- `assets/models_3d/`: NRG Stadium Super Bowl LI 3D Blender scene + 4K turf & jersey textures.
- `assets/audio/`: Royalty-free BGM stems, procedural 48 kHz stadium SFX, and `bgm/bgm_license_manifest.json` provenance ledger.
- `assets/headshots/` & `assets/editorial/`: Clean player portraits and editorial stills.
- *(Note: Raw broadcast YouTube clips in `assets/footage/`, 42 GB `cache/`, 6.9 GB `output/`, portable `tools/blender/`, `vendor_pkgs/`, `remotion_studio/node_modules/`, and third-party repos in `tools/vendor/` are intentionally excluded via `.gitignore` and restored automatically by the setup scripts.)*

---

## Quick Start (Windows — Strict `D:\` Containment)

### Prerequisites
- **Python 3.12 (x64)**
- **Node.js LTS (v20+)**
- **FFmpeg & FFprobe** on `PATH`
- **Google Chrome** (`C:\Program Files\Google\Chrome\Application\chrome.exe`)
- *(Optional for 3D Cinema/Telestrator)* **Blender 4.2.8 LTS** portable extracted under `tools/blender/blender-4.2.8-windows-x64/`

### 1. Clone & Configure API Keys
```powershell
git clone https://github.com/hanklee102/nfl-ai.git "D:\NFL AI"
cd "D:\NFL AI"
Copy-Item .env.example .env
# Edit .env and fill your GEMINI_API_KEY / GEMINI_API_KEYS
```

### 2. Run Automated Bootstrap & Arsenal Installers
```powershell
$env:TEMP="D:\NFL AI\cache\temp"; $env:TMP="D:\NFL AI\cache\temp"

# Preview hardware detection & installation plan
python "D:\NFL AI\tools\bootstrap_target_pc.py" --dry-run

# Install core Python deps, PyTorch (auto CPU/CUDA), Antigravity plugin/MCP, Remotion npm deps
python "D:\NFL AI\tools\bootstrap_target_pc.py" --install-all

# Install 16-tool V6 Sports Video Arsenal & 11-tool V8 Storyline Arsenal onto D:\NFL AI\vendor_pkgs & tools\vendor
python "D:\NFL AI\tools\install_sports_arsenal.py"
python "D:\NFL AI\tools\install_storyline_arsenal.py"
```

### 3. Verify Test Suite & Hooks
```powershell
$env:TEMP="D:\NFL AI\test_tmp"; $env:TMP="D:\NFL AI\test_tmp"
python -m unittest discover -s tests -p "test_*.py"
python -B -X utf8 ".agents\scripts\stop_cache_guard.py"
```

### 4. Draft Gate & Production Commands
```powershell
$env:TEMP="D:\NFL AI\cache\temp"; $env:TMP="D:\NFL AI\cache\temp"

# Build CapCut Pro 4-Pane Draft Preview (locks Draft Gate before any full NVENC render)
python "D:\NFL AI\tools\build_remotion_draft_preview.py" --html-only

# Run approved 1-hour master render (after inspecting output/remotion_draft_preview.html)
python "D:\NFL AI\run_nfl_video_producer.py" --full --approved-master

# Generate Google Colab T4/L4 GPU offload pack
python "D:\NFL AI\tools\colab_offload_pack.py" --v6-pack --episode-slug super_bowl_li --game-id 2016_21_NE_ATL --gpu-tier L4
```

---

## Documentation
- [PROJECT.md](PROJECT.md) — M1–M5 Architecture & Interface Contracts
- [INSTALL_FOR_ANTIGRAVITY.md](INSTALL_FOR_ANTIGRAVITY.md) — Target-PC Installation & Hardware Profile Guide
- [docs/WORKFLOW_SPEC.md](docs/WORKFLOW_SPEC.md) — Pipeline Workflow Specification
- [DEAD_ENDS.md](DEAD_ENDS.md) — Known Pitfalls & Stale-Cache Prevention Log
- [TEST_READY.md](TEST_READY.md) — Acceptance & Verification Matrix

## Security Notice
- Never commit `.env` or offline release ZIP archives (`release/`). Use `.env.example` as a template for local configuration.
