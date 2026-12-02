# NFL AI Broadcast Engine — V6.2 Hybrid, V7.5 Cinema & V7.8 Zero-Pumping Audio Rules

Authoritative invariants for `D:\NFL AI` (**V6.2 16-Tool 1-Hour Engine + V7.5 Prime Vision Cinema + V7.8 Pure-Gemini `vi-VN` TTS & Zero-Pumping Audio + V8 Storyline Arsenal**) governing M1–M5 contracts, V6–V8 modules, the CapCut Pro 4-Pane Draft Gate (`PreToolUse` render lock), `-16.0 LUFS` steady-bed Blumlein stereo, `1920x1080` Y-band geometry, 3-tier anti-spoiler telemetry, 12-Gate YPP Shield, and Pure-Gemini `/swarm` + `run_workflow` orchestration (`nfl-broadcast-engine` v7.8.0).

---

## 1. M1–M5 Contracts, V6.2 16-Tool Arsenal & Storage Invariants

### 1.1 Pipeline Module Contracts (`D:\NFL AI\src\` & `tools\`)
Preserve all method signatures, return types, and dataclass fields across M1–M5 and V6:

- **M1 Narrative (`src/narrative_engine.py`)**: `NFLDocumentaryNarrativeEngine.build_super_bowl_li_script() -> NFLDocumentaryScript` builds **7 Acts / 13 Chapters** (~198–200 cues, ~8,000 Vietnamese words, `3,600.0s`). Every cue conforms to `SceneCue`:
  ```python
  @dataclass
  class SceneCue:
      cue_id: str                   # e.g., "act1_ch01_cue001"
      chapter_index: int            # 1..13
      act_index: int                # 1..7
      title: str
      narration_text: str           # Vietnamese script for TTS + subtitles
      target_start_sec: float
      target_end_sec: float
      target_duration_sec: float
      telemetry: Dict[str, Any]     # score, clock, down, distance, yardline, possession, win_prob, drive
      speaker: str = "Fenrir"       # "Fenrir" | "Charon" | "Puck"
      visual_type: str = "turf_canvas"
      visual_meta: Dict[str, Any] = field(default_factory=dict)   # highlight, play_concept, focus_player
      tactical_meta: Dict[str, Any] = field(default_factory=dict) # formation, is_sack, is_turnover, is_scoring
      audio_meta: Dict[str, Any] = field(default_factory=dict)    # bgm_mood, sfx_events
  ```
- **V8 Storyline & Glossary Guard (`src/storyline_arsenal_v8.py`)**: `NFLVietnameseGlossaryGuard` (`0` soccer calques across 42+ banned terms like *trung vệ/tiền đạo/vùng cấm địa/thủng lưới*), `TemporalCausalStoryGraph` (`valid_at_elapsed_sec <= game_clock_sec` seed->payoff attrition), `DocumentaryQuoteAndResearchEngine` (`sb51_verified_quotes.json`), and `WritersRoomStateGraph` (`langgraph` + `dspy` `|ΔWPA|` 4-role loop).
- **V6 Football IQ (`src/nfl_pbp_intelligence.py`)**: `nflreadpy` (`polars`) 193-play ground truth (`sb51_pbp_2016_21_NE_ATL.json` + `cue_to_pbp_index.json`); `get_cue_pbp_context` enforces `0%` wrong-team locks and flags ceremonial non-plays.
- **M2 Pure-Gemini `vi-VN` TTS & Zero-Pumping Sound (`src/tts_generator.py`, `src/spectral_unmasking_ducking.py`, `src/audio_stitching.py`, `src/cinematic_sound_engine.py`)**: `GeminiTTSGenerator` strictly uses official `google.genai` Gemini TTS (`allow_fallback=False`, `auto_purge_fallback_cache=True` in production; `models/gemini-2.5-flash-preview-tts` with `models/gemini-3.8-flash-tts` RPD failover, `SpeechConfig(language_code="vi-VN")`, `0` Franken-phonetics, `0` English prompt prefixes, `0.0 st` `PitchShift`). `ZeroPumpingSpectralDucker` pairs with `beat_this`, `WhisperX`, `audio-separator` (`0.0%` PA bleed), `MMAudio` foley, and Blumlein stereo (`L != R`) at `48,000 Hz` (`pyloudnorm`).
- **M3 Media & `UniVTG` Cuts (`src/media_fetcher.py`, `tools/smart_footage_cutter.py`)**: `MediaAssetFetcher` provides `get_chapter_footage` (`yt-dlp --download-sections` -> `assets/footage/`) and `get_player_headshot` (`assets/headshots/`). `PySceneDetect` + `auto-editor` + `ffmpeg-python` (`all_chapters_smart_cuts.json`, `-an`, `<= 5.5s` bursts, `>= 12.5%` crop) pair with `UniVTG` semantic play grounding (`v6_semantic_play_index.json`, `38/38` explicit `clip_start_sec`).
- **V6 Foot-Halo & Slow-Mo (`src/sports_video_arsenal.py`, `src/player_foot_tracker.py`, `src/optical_flow_slowmo.py`)**: `FieldHomographyTransformer` (`PnLCalib` Hough yard-line homography `H(t)` + `roboflow/sports` Voronoi) + `SAM2` (`SAM2_BUILD_CUDA="0"`) + `MaskRCNN` + `KeypointRCNN` + `supervision` (`ByteTrack`/`EllipseAnnotator`/`TriangleAnnotator`/`TraceAnnotator`) render under-boot ankle-occluded foot-halos (`beat2_foot_tracks.json`; `0` rings on non-turf). `OpticalFlowSlowMoEngine` pairs `Practical-RIFE` CUDA `0.55x` (`cache/rife_slowmo/`) with `< 0.9 ms` DIS flow `cv2.remap`.
- **Engine 2 Remotion (`remotion_studio/`, `tools/render_remotion_plates.py`, `tools/build_remotion_draft_preview.py`)**: Renders 6 Y-band-safe (`x=120..1800, y=100..855`) `1920x1080 @ 30fps` 3D plates (`cache/remotion_plates/*.mp4`), `9:16` Short (`output/super_bowl_li_teaser_short_9x16.mp4`, `-15.5 LUFS`), `74`-sequence `DocumentaryDraftTimeline.tsx`, and CapCut 4-Pane Draft (`output/remotion_draft_preview.html`).
- **M4 Visuals (`src/visual_assets.py`)**: `VisualAssetComposer.compose_frame(scene, frame_time_sec, width=1920, height=1080, render_subtitles=True) -> np.ndarray` (`>= 60 FPS`) fuses smart cuts, `4 Hz` LRU Voronoi (`y=182..862`), 15 non-frozen All-22 presets (`determine_formation` separates **Hightower strip-sack** from `trey_flowers_sack`, `singleback_stretch`, `edelman_miracle`, `goal_line_overtime`), Beat-2 `0.55x` replays (excluding `scorebug_hud`), Remotion plates, `DriveChartRenderer`, and `BroadcastSubtitleRenderer`.
- **Engine 3 NVENC, `.otio`, Resolve & QC (`src/video_composer.py`, `src/otio_timeline_exporter.py`, `src/qc_inspector.py`, `run_nfl_video_producer.py`)**: `VideoComposer.render_chapter_chunk` runs RTX 3050 **NVENC VBR** (`-preset p4 -rc vbr -cq 19 -b:v 7500k -maxrate 12000k -bufsize 16000k`, `libx264 -crf 20` fallback; `>= 5 Mbps`, RAM `< 150 MB`) -> `-c copy` `output/super_bowl_li_1hour_doc.mp4` (`3,600.0s ± 2.0s`). `otio_timeline_exporter.py` writes unbaked 6-track `super_bowl_li_v6_unbaked.otio` + `.srt`/`.ass` (`MarginV=125`) alongside Resolve `.fcpxml`/`.edl` (`resolve_timeline_sync.py`, `davinci_resolve_finisher.py`, `nfl_films_broadcast_33.cube`), `BroadcastQCInspector` (`14/14` -> `output/qc_report.json`), and `YouTubeMonetizationAuditor` (`12/12` -> `output/youtube_monetization_report.json`).
- **Engine 4 V7.5 Prime Vision × NFL Films Climax Cinema (`tools/blender_v75_cinema_parallax.py`, `tools/v75_prime_vision_hud.py`, `tools/v75_cinema_audio_and_mux.py`)**: \$0 open-source hero-play stack pairing headless **Blender 4.2 LTS** (`bpy` Single-ViewLayer Cycles `OPTIX`, `-P` + `userpref.blend` GPU lock) + **4K Chrome Vector RGBA HUD** (`v75_screen_anchors_*.json` -> `png rgba` `.mov` with circular player headshots & AABB repulsion) + **Spotify `pedalboard` 48kHz DSP** (`-16.0 ± 0.5 LUFS`, `TP <= -1.5 dBTP`, Golden Breath `0.0` vocal silence across impact):
  1. **Real-Player 3D Freeze Parallax ONLY (Zero CG Chess Pawns / Zero Dark Void)**: On tactical freeze beats, recover a `100%` ghost-free real stadium turf via multi-frame (`>= 35` frames) LK-RANSAC homography temporal median and project real segmented HD players onto `Z = 0` 3D depth planes (`~15°` Bezier camera orbit, `f/2.6` DoF); **unify overlapping O-Line/D-Line trench piles onto a single depth plane** so parallax orbits never expose rectangular cutout seams.
  2. **Full-Body 22-Player Turf Holdout (`0%` Jersey Bleed & `0` Ring ID Swaps)**: Composite all 3D turf rings, landing zones, route arrows, curved velocity vapor trails, shrinking QB pocket arcs, and razor-thin (`minor_radius <= 0.015 yd`) shockwave ripples strictly **underneath full-body 22-player neural mattes** (`MaskRCNN v2` + turf-chroma + DIS flow; Blender Compositor `SetAlpha(mode='APPLY')` on premultiplied layers, never `REPLACE_ALPHA`). Cap pocket-traffic tracker snapping to `<= 28px` (720p) and verify a consecutive live-motion strip (not just single keyframes) so foot rings never jump onto crossing linemen/defenders before a throw.
  3. **Cinema Grade, Optical Punch-In & Grain Order**: Apply `>= 21.5%` 16:9 bug-free crop + `nfl_films_broadcast_33.cube` 3D LUT + CAS micro-contrast + Beat-3 `1.00x -> 1.62x` optical camera punch-in (`Practical-RIFE 0.38x` CUDA slow-mo at impact) + **35mm film grain strictly on the base video BEFORE overlaying the 4K RGBA HUD**.

### 1.2 Baseline & Strict `D:\` Containment (`0 Bytes` on `C:\`)
- Protect all 23+ test suites (`0` failures, RAM `< 300 MB`, VRAM `< 1.5 GB`, `gc.collect()` + `torch.cuda.empty_cache()`):
  ```powershell
  $env:TEMP="D:\NFL AI\test_tmp"; $env:TMP="D:\NFL AI\test_tmp"; python -m unittest discover -s tests -p "test_*.py"
  ```
- Leak **0 bytes** to `C:\`. Keep `D:\NFL AI\vendor_pkgs` before `tools/vendor` on `sys.path` (`SAM2_BUILD_CUDA="0"`), isolate `Practical-RIFE`/`PnLCalib`/`UniVTG`/`MMAudio` imports, and pin all caches to `D:\NFL AI\cache\` (`TEMP`/`TMP`/`TMPDIR`, `HF_HOME`, `TORCH_HOME`, `NFLREADPY_CACHE_DIR`, `EASYOCR_MODULE_PATH`, `MPLCONFIGDIR`, `PIP_CACHE_DIR`, `yt-dlp --cache-dir`, `npm_config_cache`, `XDG_CACHE_HOME`, `PUPPETEER_CACHE_DIR`, `DSPY_CACHEDIR`/`CRAWL4_AI_BASE_DIRECTORY`/`TIKTOKEN_CACHE_DIR` -> `cache\storyline_v8\`, `BLENDER_USER_CONFIG`/`BLENDER_USER_SCRIPTS`/`BLENDER_USER_DATAFILES` -> `cache\blender_env\`, Chrome `--browser-executable="C:\Program Files\Google\Chrome\Application\chrome.exe"`).

### 1.3 CapCut 4-Pane Draft Gate & `.agents/hooks.json` Shield
- **Draft-First Gate (Zero Blind Renders)**: Always build/update `output/remotion_draft_preview.html` + `.otio` (`build_remotion_draft_preview.py`, setting `cache/remotion_draft/draft_review_manifest.json` `"awaiting_user_approval": true`) before any full NVENC render.
- **3-Hook Shield**: (1) `PreInvocation` (`pre_invocation_guard.py`); (2) `PreToolUse` (`pre_tool_render_guard.py`, `matcher: "run_command|call_mcp_tool"`) denying unapproved `run_nfl_video_producer.py` / `output/*1hour*.mp4` renders while `"awaiting_user_approval": true` (allowing `--help`/`--dry-run`/`--draft-only`/`--approved-master`) and blocking YouTube MCP uploads without `12/12` YPP pass; (3) `Stop` (`stop_cache_guard.py`) honoring `continuationActive`, permitting fresh Draft Review Mode, blocking stale caches (`DEAD_ENDS.md`), and verifying `0` `C:\` leaks.

---

## 2. Pure-Gemini `vi-VN` TTS, 3-Layer Zero-Pumping Music & Blumlein Stereo (`-16.0 LUFS`)

1. **Pure-Gemini `vi-VN` Voice Invariant (`0%` Vietlish / `0` Non-Gemini TTS)**: Never silently fallback to `gTTS`/`edge-tts` (`allow_fallback=False`). Always pass `SpeechConfig(language_code="vi-VN")` on pure idiomatic Vietnamese NFL prose (`NFL_VIETNAMESE_PHONETIC_LEXICON`, apostrophe-clean proper names, **zero** hyphenated Franken-phonetics, **zero** English prompt stage directions, **zero** `PitchShift` `0.0 st`). Synthesize multi-clause sequences as one cohesive take sliced at natural pauses; verify via `FasterWhisper` (`autodetect_language == "vi"`, `prob >= 0.95`, `0` English words).
2. **3-Layer Zero-Pumping Music Architecture (`src/spectral_unmasking_ducking.py` — NEVER use memoryless `sidechaincompress` or stacked syllable duckers)**:
   - **Layer 1 (`level_music_bed_dynamics`)**: Pre-level raw BGM stems via zero-phase `650ms` sliding RMS (`0.85 Hz` Butterworth `sosfiltfilt`) + linked-stereo `3:1` compressor so track transitions never spike mid-sentence.
   - **Layer 2 (`build_phrase_bridged_envelope`)**: Bridge **100% of speech pauses `< 2.00s`** into a flat `1.0` plateau (`0.000 dB` intra-sentence/inter-clause ripple; BGM `400ms` RMS std during speech **`<= 1.20 dB`**, speech-span BGM range **`<= 2.60 dB`**). Swell music ONLY on intentional `>= 2.0s` Golden Breaths (**`<= +3.8 dB`** via `>= 450ms` $C^2$ raised-cosine S-curves; never `35ms` guillotine fades).
   - **Layer 3 (`apply_stft_spectral_unmasking`)**: Carve `-4.5..-5.5 dB` via 32-band `2048/1536` Hann COLA STFT strictly inside `280–3,600 Hz` vocal formants while keeping `< 170 Hz` bass/cello and `> 5,200 Hz` string air `0.000 dB` untouched (`< 85 MB` RAM in 60s chunks), hitting `[+15.0, +21.5] dB` speech-band (`200–4,000 Hz`) SNR.
3. **Master Targets & Multimodal Ear-Check**: `pyloudnorm`-verified **`-16.0 ± 0.5 LUFS`** (climax) / **`± 1.0 LUFS`** (1-hour), **`TP <= -1.5 dBTP`**, `min_0p5s_window_phase_corr >= +0.85` (`L != R` Blumlein stereo), `0.0%` source audio bleed (`-an`), and **mandatory `read_file` ear-check on BOTH the isolated BGM stem and the full master WAV** before completion.

---

## 3. `1920x1080` Y-Band Segregation & 3-Tier Anti-Spoiler Telemetry

| Y-Band (`px`) | X-Bounds (`px`) | Layer & Anti-Collision Invariant |
|---|---|---|
| **`y = 30..75`** | `0..1920` | **Title Banner / Slate Header**. Scorebug & Remotion never enter `y < 95`. |
| **`y = 90..940`** | `0..1920` | **Turf Sidelines**; Remotion safe box **`x=120..1800, y=100..855`**; Voronoi **`y=182..862`**. |
| **`y = 250..700`** | `450..1350` | **Center Stage ROI** (`stage_std >= 18.0`): `>= 12.5%` crop, `<= 5.5s` bursts, `>= 75%` transformative. |
| **`y = 895`** | `120..1860` | **Bottom Yardline Numerals**: Clamp All-22 markers inside `158 <= y <= 888`. |
| **`y = 880..960`** | `160..1760` | **Vietnamese Subtitle ROI** (`y=910..955`, `.ass` `MarginV=125`): Pillow UTF-8 (`>150 FPS`). |
| **`y = 960..975`** | `0..1920` | **`>= 15px` Buffer** above `BroadcastScorebugHUD` (`y=975..1051`, `1080x76`). |

- **Anti-Spoiler**: **`pre_game` (Acts 1–2 / `ch<=3` H2H)**: After Cold Open (`cue001–002` `28-3`/`99.8%`; `cue003` reset `NE 0 - ATL 0`), 2016 regular-season stats ONLY (block `466 YDS`, `34-28`). **`in_game` (Acts 3–6 / Chs 4–11)**: Live cumulative stats ONLY (block `FINAL`, `34-28`, `win_prob_miracle_998`). **`post_game` (Act 7 / Chs 12–13)**: Unlock `34-28 OT`, `466 YDS`, `93` snaps, `win_prob_miracle_998.mp4`, `historical_autopsy_93snaps.mp4`.

---

## 4. Dual Orchestration & Pure-Gemini Policy (`nfl-broadcast-engine` v7.8.0)

1. **Modes**: **`/swarm`** (`workspace:"inherit"`, 100% disjoint file ownership; `@mention` next peer/`@verifier` only) for engineering & QA; **`run_workflow`** (`tools/workflows/produce_episode_v62.py` + `workflow.json`) for deterministic 13-Chapter builds stopping at the Draft Gate; **`colab_offload_pack.py --v6-pack` / `colab-mcp`** (`colab_mcp_setup.json`, `nightly_nfl_automation.sidecar.json`) for 3-hour GPU offload.
2. **Pure-Gemini Allocation** (Zero Claude / Zero GPT; avoid `Orchestrator` dynamic router on pixel/FFmpeg workers): `gemini-4-carbon-high` (Coordinator & CV/Audio/Visuals/Remotion), `gemini-4-argon-high` (Cross-Variant `verifier` & NVENC/Resolve), `gemini-4-hydrogen-xhigh` (13-Chapter `tasks` sharding & spatial inspection), `gemini-3.8-flash-high` (`monitor` & batch MCP).
