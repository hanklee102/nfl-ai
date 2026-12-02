---
name: sports-video-editing-mastery
description: >-
  Runbook for the 16 vendored sports CV, audio rhythm, and OTIO tools on D:\NFL AI: nflreadpy PBP, UniVTG+PySceneDetect smart cuts, PnLCalib+SAM2 foot-halos, Practical-RIFE slow-mo, Voronoi All-22 chalkboards, and beat_this+WhisperX -16 LUFS Blumlein audio.
---

# Sports Video Editing Mastery (16-Tool V6.2 SOTA Arsenal & Live Wiring)

Engineering runbook for turning raw NFL broadcast feeds into network-grade tactical documentaries, unbaked `.otio` timelines, `9:16` Shorts, and `< 2 MB` thumbnails on `D:\NFL AI\` with **0 bytes leaked to `C:\`**.

---

## 0. Strict `D:\` Containment & 16-Tool Vendored Arsenal Bootstrap

Python 3.12 lives on `C:\`; keep every wheel, model checkpoint, and temp file strictly on `D:\NFL AI\`:

```powershell
$env:TEMP = "D:\NFL AI\cache\temp"; $env:TMP = "D:\NFL AI\cache\temp"; $env:TMPDIR = "D:\NFL AI\cache\temp"
$env:PIP_CACHE_DIR = "D:\NFL AI\cache\pip"; $env:HF_HOME = "D:\NFL AI\cache\hf"
$env:TORCH_HOME = "D:\NFL AI\cache\torch"; $env:NFLREADPY_CACHE_DIR = "D:\NFL AI\cache\nflverse"
$env:SAM2_BUILD_CUDA = "0"
python "D:\NFL AI\tools\install_sports_arsenal.py" --verify
```

All **16 GitHub OSS packages** (`tools/vendor/arsenal_manifest.json` `16/16 PASS` on RTX 3050 CUDA) reside in `D:\NFL AI\vendor_pkgs` (`supervision` `0.31.7`, `sports` `0.1.0`, `scenedetect` `0.7.3`, `auto-editor` `29.3.1`, `ffmpeg-python` `0.2.0`, `pyloudnorm` `0.2.0`, `nflreadpy` `0.1.5`, `opentimelineio` `0.18.1`, `beat_this` `1.1.0`, `whisperx` `3.8.6`, `audio-separator` `0.48.0`, `sam2` `0.1.0`) and `D:\NFL AI\tools\vendor\` (`Practical-RIFE`, `PnLCalib`, `UniVTG`, `MMAudio`):

- **Import Ordering Guard**: Prepend `D:\NFL AI\vendor_pkgs` **before** `tools/vendor` on `sys.path` (`SAM2_BUILD_CUDA="0"`) so `sam2` never hits its source-repo shadow check.
- **Namespace Isolation Guard**: `Practical-RIFE`, `PnLCalib`, and `UniVTG` share top-level `model/` & `utils/` packages; load them via `_import_in_isolated_repo(...)` (`tools/install_sports_arsenal.py`) so `sys.modules` stays collision-free.

---

## 1. Shot-Boundary Indexing & `UniVTG` Semantic Grounding (`PySceneDetect` + `auto-editor` + `UniVTG`)

1. **Dual-Detector Shot Boundaries (`ShotBoundaryAnalyzer` in `src/sports_video_arsenal.py`)**:
   - Pair `AdaptiveDetector(adaptive_threshold=2.8..3.0, min_scene_len=15)` (prevents false splits on deep-ball camera whips) with `ContentDetector(threshold=26.0..27.0, min_scene_len=15)` (catches hard cuts and replay wipes), clamping interior windows by **`>= 0.12s`** (`CUT_SAFETY_MARGIN_SEC = 0.12`).
2. **13-Chapter Smart Cuts & `UniVTG` Play Spans (`tools/smart_footage_cutter.py`)**:
   ```powershell
   $env:TEMP = "D:\NFL AI\cache\temp"; $env:TMP = "D:\NFL AI\cache\temp"
   python "D:\NFL AI\tools\smart_footage_cutter.py" --index-all-chapters
   ```
   - Produces `cache/smart_cuts/all_chapters_smart_cuts.json` (`>= 6` ranked `<= 5.5s` `safe_windows` per chapter, `-an` `0%` raw audio bleed, `>= 12.5%` top bug crop) and `cache/smart_cuts/v6_semantic_play_index.json` (`UniVTG` temporal grounding across `107` windows & `198` cues).
   - **Explicit Offset Fidelity (`38/38`)**: `VisualAssetComposer._compute_staggered_clip_start` honors every explicit `clip_start_sec > 0.05` in `scene_mapping` (`38/38` iconic plays locked to exact snap timestamps) while staggering unmapped B-roll cues cleanly across ranked `safe_windows`.

---

## 2. V6 Football IQ, Under-Boot Foot-Halo, Optical-Flow Slow-Mo & All-22 Voronoi

### 2.1 `nflreadpy` Play-by-Play Ground Truth (`src/nfl_pbp_intelligence.py`)
- Caches all **193 official Super Bowl LI plays** (`game_id == "2016_21_NE_ATL"`) into `cache/nflverse/sb51_pbp_2016_21_NE_ATL.json` and maps all `198` cues in `cache/nflverse/cue_to_pbp_index.json`.
- `get_cue_pbp_context(cue_id, chapter_index)` returns O(1) (`< 0.02 ms`) EPA, WPA, exact playmaker (`#54` Hightower, `#23` Alford, `#11` Edelman, `#28` White), and `is_ceremonial_non_play` flags (`0` rings drawn on coin-toss/crowd shots, `0` wrong-team locks across all `43` Beat-2 cues).

### 2.2 `PnLCalib` Hough Homography `H(t)` + `SAM2` Under-Boot Foot-Halo (`src/player_foot_tracker.py`)
- **Live Turf Calibration**: `FieldHomographyTransformer.estimate_live_turf_homography(frame)` (`PnLCalib` + `roboflow/sports` `ViewTransformer`) detects converging 5-yard lines & sidelines via HSV turf masking + Hough geometry to compute local foreshortened ring axes `(rx, ry, angle_deg)`.
- **4-Rule Broadcast Foot-Halo (`TurfOccludedRingRenderer` + `SupervisionBroadcastAnnotator`)**:
  1. `is_play_field_turf_shot` rejects non-turf/close-ups (`rings_drawn = 0`).
  2. `KeypointRCNN` (`left_ankle`/`right_ankle`) + `sv.ByteTrack` + Savitzky-Golay smoothing lock onto true cleat contact (`cache/player_tracks/beat2_foot_tracks.json`).
  3. Jersey classifier colors Patriots (`NE` `#00F5D4`/`#F59E0B`), Falcons (`ATL` `#EF4444`), and excludes striped officials (`REF`).
  4. `SAM2` + `MaskRCNN` foreground ankle/cleat masks composite **over** the rear ellipse arc so rings wrap naturally **behind ankles and in front of toes** (`cache/player_tracks/v6_iq_proof_01..04.jpg`).

### 2.3 Two-Tier Optical-Flow `0.55x` Slow-Motion (`src/optical_flow_slowmo.py`)
- Replaces linear frame-blending (`cv2.addWeighted` double-ghosting) with **`OpticalFlowSlowMoEngine`**:
  - **Tier 1 (Showcase Climax Cache)**: `Practical-RIFE` CUDA `model.warplayer.warp` bidirectional flow pre-renders crisp `0.55x` climax clips in `cache/rife_slowmo/` (`rife_slowmo_manifest.json`, `> 30%` sharpness gain).
  - **Tier 2 (Real-Time Compositor)**: `< 0.9 ms` `cv2.DISOpticalFlow` (`160x90` luma grid) + `cv2.remap` warps Beat-2 (`5.5..11.5s`) slow-motion frames cleanly while keeping `VisualAssetComposer.compose_frame` **`>= 60 FPS`**.

### 2.4 `4 Hz` LRU Voronoi & 15 Non-Frozen All-22 Chalkboard Presets (`src/visual_assets.py`)
- All **15 tactical chalkboard presets** (`blitz_strip_sack`, `trey_flowers_sack`, `singleback_stretch`, `edelman_miracle`, `goal_line_overtime`, `cover_1_robber`, `base_43_cover3`, `falcons_12_hooper_td`, `alford_pick_six`, `halftime_adjustments`, `coleman_wheel_td`, `white_short_pass_td`, `two_point_direct_snap`, `amendola_2pt_screen`, `empty_5wide`) animate all `22` players (`330/330` moving trajectories, **`0` frozen nodes**).
- `FieldHomographyTransformer` blends `4 Hz` LRU-cached Voronoi pitch-control polygons inside **`y = 182..862`** (`PLAYER_MARKER_MIN_Y = 158`, `PLAYER_MARKER_MAX_Y = 888`, protecting **`y = 895`** yardline numerals).

### 2.5 `1920x1080` Y-Band Anti-Collision Table

| Y-Band (`px`) | Reserved Broadcast Layer | Collision Guard |
| :--- | :--- | :--- |
| **`y = 30..75`** | Top Title Banner / Slate Header | Remotion & Scorebug never enter `y < 95` |
| **`y = 158..888`** | Active All-22 Players & Voronoi (`182..862`) | Clamped clear of `y = 155` & **`y = 895`** yardline numerals |
| **`y = 880..960`** | Vietnamese Subtitles (`y = 910..955`, `.ass` `MarginV=125`) | Toggled cleanly via `render_subtitles=False` for unbaked `.otio` plates |
| **`y = 960..975`** | Mandatory **`>= 15px` Clear Buffer** | Separates subtitles from `BroadcastScorebugHUD` (`y = 975..1051`) |

---

## 3. V6 Cinematic Sound, Rhythm J/L-Cuts & Blumlein Stereo (`-16.0 LUFS`)

1. **Neural Beat & Word Alignment (`src/cinematic_sound_engine.py`)**:
   - `CPJKU/beat_this` extracts exact downbeat grids across all 5 BGM moods (`cache/audio/bgm_downbeat_grid.json`).
   - `WhisperX` (`wav2vec2-base-vi-vlsp2020` + 10ms RMS refinement) maps word-level impact timestamps across all `198` cues (`cache/tts/word_timestamps_align.json`).
   - `v6_jl_cut_offsets.json` snaps musical J-cuts (`-0.35s..-0.65s`) and L-cuts (`+0.35s..+0.80s`) to downbeats and schedules **6 Iconic Golden Breaths** (`2.2s–3.2s` intentional pause with `+3.0 dB` BGM/crowd swell).
2. **Pure-Gemini `vi-VN` TTS, 3-Layer Zero-Pumping BGM & Blumlein Stereo (`src/tts_generator.py`, `src/spectral_unmasking_ducking.py`, `src/audio_stitching.py`)**:
   - `GeminiTTSGenerator` enforces `allow_fallback=False`, `SpeechConfig(language_code="vi-VN")`, `NFL_VIETNAMESE_PHONETIC_LEXICON` (`0` Franken-phonetics, `0.0 st` `PitchShift`), and `models/gemini-3.8-flash-tts` quota failover.
   - `CinematicStemSeparator` (`audio-separator` MDX-Net) enforces `0.0%` announcer/PA bleed on stadium stems, paired with `MMAudio` foley (`cache/audio/sfx_cinematic/*.wav`).
   - `AudioStitcher.mix_3track_broadcast` streams 5-mood BGM through `ZeroPumpingSpectralDucker` (`60s` overlap-save chunks `< 85 MB` RAM: `650ms` RMS bed leveler + `min_bridge_gap_sec = 2.00s` phrase-bridged envelope with `0.000 dB` `< 2.0s` pause ripple + 32-band `280–3,600 Hz` STFT unmasking), preserving Blumlein stereo (`L != R`, `phase_corr >= +0.85`) and 2-pass linear `-16.0 ± 1.0 LUFS`, `TP <= -1.5 dBTP`.

---

## 4. Unbaked `OpenTimelineIO` Export & Verification Checklist

Export 6-track unbaked NLE interchange (`V1` 198 clean clips, `V2` 6/6 spoiler-gated Remotion plates, `V3` HUD/subtitle ref, `A1` J/L-cut dialogue, `A2` 5-mood BGM with downbeat markers, `A3` crowd/foley) + external `.srt`/`.ass`, then run the V6 verification suite:

```powershell
$env:TEMP = "D:\NFL AI\test_tmp"; $env:TMP = "D:\NFL AI\test_tmp"; $env:TMPDIR = "D:\NFL AI\test_tmp"
python "D:\NFL AI\tools\install_sports_arsenal.py" --verify
python -m src.otio_timeline_exporter
python -m unittest tests.test_v6_github_arsenal tests.test_visual_assets tests.test_tts_audio_pipeline tests.test_zero_pumping_ducking tests.test_gemini_tts_and_uneven_fixes
```

Confirm `16/16` arsenal PASS, `compose_frame >= 60.0 FPS`, `L != R` true stereo, `0` frozen chalkboard nodes, and `0` bytes leaked to `C:\`.
