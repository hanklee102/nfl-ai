# Project: NFL 1-Hour Documentary Video & Google TTS Generation Engine (V2 Broadcast Overhaul)

## Architecture

The system transforms raw NFL game analytics, historical context, and tactical breakdowns into a broadcast-quality, 1-hour (3,600-second) documentary video with synthesized multi-voice Google TTS, dynamic multi-layer visual composition, real footage & YouTube highlights, 22-player animated tactical chalkboard, multi-track rhythmic BGM with stadium SFX, and synchronized Vietnamese subtitles.

### End-to-End Pipeline Data Flow

```
[Super Bowl LI Data / Context]
         │
         ▼
[src/narrative_engine.py] ───> 7 Acts / 13 Chapters (~200 Scenes, 8,000 words, multi-voice cues, telemetry)
         │
         ├─────────────────────────────────────────┬────────────────────────────────────────┐
         ▼                                         ▼                                        ▼
[src/tts_generator.py]                  [src/media_fetcher.py]                   [src/visual_assets.py]
  • 11 Google API Keys Pool               • yt-dlp section slicing (13 Chs)        • 7-Layer Canvas (OpenCV/Pillow)
  • Gemini TTS (Fenrir, Charon, Puck)     • Wikipedia REST API (8 headshots)       • 4-Phase Dynamic Chalkboard (All-22)
  • Fallback Google Translate TTS         • Strict D: drive containment            • Telestrator & DriveChartRenderer
  • SHA-256 Cache (D:\NFL AI\cache\tts)   • Zero empty grass frames (PiP/Inserts)  • Anti-spoiler Head-to-Head Cards
         │                                         │                               • Synchronized VN Subtitles (Pillow)
         ▼                                         │                               • Collision-Free Layouts
[src/audio_stitching.py]                           │                                        │
  • 3-Track Broadcast Audio Mixer                  │                                        │
    - Track 0: Multi-voice narration               │                                        │
    - Track 1: Multi-mood rhythmic BGM             │                                        │
    - Track 2: Event-triggered Stadium SFX         │                                        │
  • Zero dead-air padding (pauses <= 1.0s)         │                                        │
  • Automated sidechain ducking (-14 dB)           │                                        │
  • EBU R128 broadcast normalization (-16 LUFS)    │                                        │
         │                                         │                                        │
         └─────────────────────────────────────────┼────────────────────────────────────────┘
                                                   ▼
                                       [src/video_composer.py]
                                         • Zero-OOM Chunked Rendering (13 Chapter MP4s)
                                         • Real footage inserts + dynamic graphics + subtitles
                                         • NVIDIA NVENC H.264 Acceleration (RTX 3050)
                                         • Lossless Concat Demuxer (-c copy)
                                         • Strict D: Drive Cache Redirection
                                                   │
                                                   ▼
                                        [src/qc_inspector.py]
                                          • Duration Check (3600s ± 2s)
                                          • Automated ffprobe silence check (gap <= 1.0s)
                                          • Frame inspection (60s, 125s, 200s, 400s, 2300s)
                                          • Black/Freeze Frame Detection & EBU R128 QC
                                                   │
                                                   ▼
                                   [output/super_bowl_li_1hour_doc.mp4] (1080p 30fps)
```

---

## Feature Inventory

Every feature identified in Phase 0 survey is mapped to an assigned milestone.

| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| 1 | 60-Minute Master Script Generator | 7 Acts, 13 Chapters, ~200 scenes, ~8,000 words on Super Bowl LI 28-3 comeback with inter-cue pauses <= 1.0s | M1 | explorer_survey_v2_2 |
| 2 | Telemetry & Scene Metadata Provider | Down, distance, yardline, game clock, score, win probability, drive info per scene | M1 | explorer_survey_v2_3 |
| 3 | Cold Open Dramatic Hook | First 15–30s explosive hook highlighting Atlanta 99.8% win probability vs 28-3 historic collapse | M1 | explorer_survey_v2_2 |
| 4 | Multi-Voice Speaker Role Casting | Scene-level casting for `Fenrir` (Lead Play-by-Play), `Charon` (Tactical Analyst), `Puck` (Color Commentator) | M1 | explorer_survey_v2_2 |
| 5 | Anti-Spoiler Progressive Player Telemetry | Multi-tiered player metadata (`pre_game`, `in_game`, `post_game`) preventing early spoiler of final 466-yd records | M1 | explorer_survey_v2_1 |
| 6 | Multi-Voice Google TTS Synthesizer | Gemini TTS (`Fenrir`, `Charon`, `Puck`) with 11-key pool rotation + gTTS fallback + SHA-256 caching | M2 | explorer_survey_v2_2 |
| 7 | Free YouTube Background Music Pipeline | YouTube Audio Library / Royalty-Free / Creative Commons via `yt-dlp` into `d:\NFL AI\assets\audio\bgm\` for 5 moods (`ambient`, `tension`, `epic`, `comeback`, `glory`) 48kHz stereo + procedural backup | M2 | user_directive |
| 8 | Stadium Sound Effects (SFX) Pipeline | Real stadium audio events (referee whistle, crowd cheer/roar, hard tackle hit, whoosh transition) | M2 | explorer_survey_v2_2 |
| 9 | 3-Track Broadcast Audio Mixer | Master mixing of `[0:a]` Voice, `[1:a]` BGM with sidechain ducking, and `[2:a]` event-timed SFX | M2 | explorer_survey_v2_2 |
| 10 | Zero Dead-Air Timeline Alignment | Scene audio padding locking pauses between narration cues to <= 1.0s, EBU R128 (-16 LUFS, TP <= -1.5 dBFS) | M2 | explorer_survey_v2_2 |
| 11 | YouTube Highlights Section Slicing Engine | Automated `yt-dlp` download-sections of Super Bowl LI clips mapped to 13 chapters into `assets/footage/` | M3 | explorer_survey_v2_1 |
| 12 | Wikipedia REST High-Res Headshots Acquisition | Automated download of portraits for 8 key figures (Brady, Ryan, Jones, Hightower, White, Edelman, Belichick, Quinn) | M3 | explorer_survey_v2_1 |
| 13 | Strict D: Drive Storage Containment | 100% redirection of temp files, yt-dlp cache, and ffmpeg logs to `D:\NFL AI\`, 0 bytes on C: | M3 | explorer_survey_v2_1 |
| 14 | Real Footage Overlay & PiP Video Inserts | PiP (854x480) and full-bleed video overlays replacing 100% of empty turf screens in `turf_canvas`, `scorebug_hud` | M3 | explorer_survey_v2_1 |
| 15 | Anti-Spoiler Head-to-Head Comparison Card | Split-screen player/coach faceoff graphics with circular portraits and balanced pre-match stats | M3 | explorer_survey_v2_1 |
| 16 | 4-Phase Dynamic Tactical Chalkboard Engine | Dynamic animation for 22 players and ball: Spotlight -> Telestrator -> Live Movement -> Impact Callout | M4 | explorer_survey_v2_3 |
| 17 | 4 Distinct Iconic Play Movement Schemes | Custom trajectories for `singleback_stretch`, `trey_flowers_sack`, `edelman_miracle`, `goal_line_overtime` + Hightower strip-sack | M4 | explorer_survey_v2_3 |
| 18 | Accurate Formation Determination Logic | Multi-field check (`title`, `highlight`, `focus_player`, `play_concept`) correctly separating Hightower vs Trey Flowers | M4 | explorer_survey_v2_3 |
| 19 | Layout Collision Elimination | Y-band coordinate segregation preventing text overlap on yardlines and rounded pills for win-prob callouts | M4 | explorer_survey_v2_3 |
| 20 | Dedicated Drive Chart Interface | Specialized `DriveChartRenderer` tracking drive progression (plays, yards, TOP, mini-field ribbon) | M4 | explorer_survey_v2_3 |
| 21 | Broadcast-Quality Synchronized VN Subtitles | Pillow TrueType Unicode subtitle rendering on local ROI (>150 FPS) synchronized to TTS audio cue timestamps | M4 | explorer_survey_v2_3 |
| 22 | Hardware-Accelerated Zero-OOM Chunked Renderer | 1080p 30fps chunked NVENC rendering combining video inserts, animated chalkboard, subtitles, and 3-track audio | M5 | explorer_survey_v2_1 |
| 23 | Master Production CLI Entrypoint | `run_nfl_video_producer.py` executing end-to-end documentary generation and quality orchestration | M5 | explorer_survey_v2_1 |
| 24 | Complete 1-Hour Master Documentary Output | Direct production of `output/super_bowl_li_1hour_doc.mp4` (duration 3600s ± 2s, 108,000 frames) | M5 | orchestrator |
| 25 | Broadcast Quality Control (QC) Inspector | Automated verification: 0 silence > 1.0s, 0 black frames > 2s, 0 freeze frames > 3s, EBU R128 LUFS | M5 | explorer_survey_v2_2 |
| 26 | Representative Timestamp Frame Verification | Frame inspection at 60s, 125s, 200s, 400s, 2300s verifying 0 text collision, 0 wrong labels, 0 empty turf | M5 | explorer_survey_v2_3 |

---

## Milestones

| # | Name | Scope & Deliverables | Dependencies | Status |
|---|------|----------------------|--------------|--------|
| **M1** | 60-Minute Documentary Script & Telemetry Overhaul | `src/narrative_engine.py`, `tests/test_narrative_engine.py` | None | DONE |
| **M2** | Audio Engine, Multi-Voice TTS, Rhythmic BGM & Stadium SFX Pipeline | `src/tts_generator.py`, `src/audio_stitching.py`, `assets/audio/`, `tests/test_tts_audio_pipeline.py` | M1 (interface) | DONE |
| **M3** | Real Media, YouTube Highlights & Headshots Ingestion Engine | `src/media_fetcher.py`, `assets/footage/`, `assets/headshots/`, `tests/test_media_fetcher.py` | None | DONE |
| **M4** | Dynamic 4-Phase Tactical Chalkboard, Telestrator & Vietnamese Subtitles Engine | `src/visual_assets.py`, `tests/test_visual_assets.py` | M1 (interface) | DONE |
| **M5** | Zero-OOM Video Composer, 1-Hour Documentary Render & Broadcast QC Acceptance | `src/video_composer.py`, `src/qc_inspector.py`, `run_nfl_video_producer.py`, `output/super_bowl_li_1hour_doc.mp4`, `output/qc_report.json`, `tests/test_qc_inspector.py` | M1, M2, M3, M4 | DONE |
| **E2E** | Dual-Track 4-Tier E2E Broadcast Acceptance Test Suite | `tests/test_e2e_video_production.py`, `tests/test_broadcast_acceptance.py`, `output/qc_report.json` | None (parallel) | DONE |

---

## Interface Contracts

### M1 ↔ M2 (`src/narrative_engine.py` ↔ `src/tts_generator.py` & `src/audio_stitching.py`)
```python
@dataclass
class SceneCue:
    cue_id: str                   # e.g., "act1_ch01_cue001"
    chapter_index: int            # 1 to 13
    act_index: int                # 1 to 7
    title: str                    # Scene title
    narration_text: str           # Full script text in Vietnamese
    speaker: str                  # "Fenrir" (Lead), "Charon" (Analyst), "Puck" (Color)
    target_start_sec: float       # Timeline start (seconds)
    target_end_sec: float         # Timeline end (seconds)
    target_duration_sec: float    # Duration (seconds)
    telemetry: Dict[str, Any]     # score, clock, down, distance, win_prob, drive
    visual_meta: Dict[str, Any]   # highlight, play_concept, focus_player, visual_type
    tactical_meta: Dict[str, Any] # formation, is_sack, is_turnover, is_scoring
    audio_meta: Dict[str, Any]    # bgm_mood ("suspense", "comeback", etc.), sfx_events (["whistle", "cheer"])
```

### M1 ↔ M3 & M4 (`src/narrative_engine.py` ↔ `src/media_fetcher.py` & `src/visual_assets.py`)
```python
class MediaAssetFetcher:
    def get_chapter_footage(self, chapter_index: int) -> Optional[Path]:
        """Returns local path to downloaded real YouTube clip for this chapter."""
        ...
    def get_player_headshot(self, player_key: str) -> Optional[np.ndarray]:
        """Returns BGR image array for player headshot (Wikipedia REST API)."""
        ...

class VisualAssetComposer:
    def compose_frame(
        self,
        scene: SceneCue,
        frame_time_sec: float,
        width: int = 1920,
        height: int = 1080
    ) -> np.ndarray:
        """Renders 1080p BGR frame combining footage insert, dynamic chalkboard, HUD, and subtitles."""
        ...
```

### M2 + M3 + M4 ↔ M5 (`src/audio_stitching.py` + `src/visual_assets.py` ↔ `src/video_composer.py`)
```python
class VideoComposer:
    def render_chapter_chunk(
        self,
        chapter_idx: int,
        scenes: List[SceneCue],
        chapter_audio_path: Path,
        output_chunk_path: Path,
        fps: int = 30
    ) -> Path:
        """Renders independent 1080p MP4 chapter chunk using NVENC hardware acceleration."""
        ...

    def concatenate_chunks_lossless(
        self,
        chunk_paths: List[Path],
        output_master_path: Path
    ) -> Path:
        """Uses FFmpeg concat demuxer (-c copy) to assemble master 3,600s MP4 in seconds."""
        ...
```

---

## Code Layout

- `src/narrative_engine.py`: Documentary script generator (~200 scenes, 8,000 words), multi-voice casting, progressive telemetry (Owned by M1 Worker).
- `src/tts_generator.py`: Multi-voice Gemini TTS + Google Translate fallback engine (Owned by M2 Worker).
- `src/audio_stitching.py`: 3-track audio mixer (Voice + BGM + SFX), zero dead-air alignment, EBU R128 loudness normalization (Owned by M2 Worker).
- `src/media_fetcher.py`: Automated YouTube highlights slicing & Wikipedia headshot downloader with D: drive containment (Owned by M3 Worker).
- `src/visual_assets.py`: 1080p OpenCV/Pillow 7-layer canvas, 4-phase dynamic chalkboard, DriveChartRenderer, Pillow TrueType Vietnamese subtitles, layout collision prevention (Owned by M4 Worker).
- `src/video_composer.py`: Zero-OOM chunked NVENC renderer and lossless concat engine (Owned by M5 Worker).
- `src/qc_inspector.py`: Broadcast quality compliance inspector with dead-air ffprobe check and frame inspection (Owned by M5 Worker).
- `run_nfl_video_producer.py`: Production CLI driver (Owned by M5 Worker).
- `tests/test_narrative_engine.py`: Unit & contract tests for M1.
- `tests/test_tts_audio_pipeline.py`: Unit & contract tests for M2.
- `tests/test_media_fetcher.py`: Unit & contract tests for M3.
- `tests/test_visual_assets.py`: Unit & contract tests for M4.
- `tests/test_video_composer.py`: Unit tests for M5 chunked rendering.
- `tests/test_qc_inspector.py`: Unit tests for M5 QC verification.
- `tests/test_broadcast_acceptance.py`: Acceptance test harness for 60-minute broadcast standards.
- `tests/test_e2e_video_production.py`: E2E verification test for complete master video.
