#!/usr/bin/env python3
"""Master Production CLI: NFL 1-Hour Documentary Video & Google TTS Engine.

Authoritative Implementation for Milestone 4 (Feature 17).
Orchestrates the complete 60-minute broadcast video synthesis pipeline:
  Stage 1: Narrative & Script Generation (src/narrative_engine.py)
  Stage 2: Voice Narration Synthesis with 11-key Google TTS rotation & fallback (src/tts_generator.py)
  Stage 3: Timeline Silence Padding, Audio Alignment & BGM Sidechain Ducking (src/audio_stitching.py)
  Stage 4: 1080p Multi-Layer Broadcast Visual Asset Composition (src/visual_assets.py)
  Stage 5: Zero-OOM Hardware-Accelerated NVENC Chunk Rendering & Concat Demuxing (src/video_composer.py)
  Stage 6: Broadcast Quality Control (QC) Inspection & Attestation (src/qc_inspector.py)
"""

from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime, timezone
import gc
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Union

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.settings import settings

# Enforce strict D: drive containment for temporary files (0 bytes on C:)
def _enforce_d_drive_temp_env() -> None:
    if Path(r"d:\NFL AI").exists():
        safe_temp = Path(r"d:\NFL AI\cache\temp")
        safe_temp.mkdir(parents=True, exist_ok=True)
        for env_key in ("TEMP", "TMP", "TMPDIR"):
            cur_val = os.environ.get(env_key, "")
            if not cur_val or cur_val.upper().startswith("C:"):
                os.environ[env_key] = str(safe_temp)

_enforce_d_drive_temp_env()

_AUDIO_UPSTREAM_SCRIPTS = (
    "src/narrative_engine.py",
    "src/tts_generator.py",
    "src/audio_stitching.py",
    "run_nfl_video_producer.py",
)

_VIDEO_UPSTREAM_SCRIPTS = (
    "src/narrative_engine.py",
    "src/visual_assets.py",
    "src/sports_video_arsenal.py",
    "src/media_fetcher.py",
    "src/video_composer.py",
    "run_nfl_video_producer.py",
)


def _find_newer_upstream_script(
    cached_file: Path,
    rel_scripts: tuple[str, ...],
    project_root: Path = _PROJECT_ROOT,
) -> Optional[tuple[str, float]]:
    """Return (rel_script, script_mtime) if any upstream script is newer than cached_file."""
    if not cached_file.is_file():
        return None
    try:
        cache_mtime = cached_file.stat().st_mtime
    except OSError:
        return None
    newest_hit: Optional[tuple[str, float]] = None
    for rel in rel_scripts:
        src_path = project_root / Path(rel)
        try:
            if src_path.is_file():
                src_mtime = src_path.stat().st_mtime
                if src_mtime > cache_mtime + 1e-3:
                    if newest_hit is None or src_mtime > newest_hit[1]:
                        newest_hit = (rel, src_mtime)
        except OSError:
            continue
    return newest_hit
from src.narrative_engine import (
    NFLDocumentaryNarrativeEngine,
    NFLDocumentaryScript,
    SceneCue,
)
from src.tts_generator import GeminiTTSGenerator
from src.audio_stitching import AudioStitcher
from src.visual_assets import VisualAssetComposer
from src.video_composer import (
    VideoComposer,
    LosslessVideoAssembler,
    VideoEncoderPipe,
    probe_hardware_encoder,
)
from src.qc_inspector import BroadcastQCInspector, QCReport

logger = logging.getLogger("nfl_pipeline.producer_cli")

BANNER = r"""
========================================================================================
   _   _ _____ _          _    ___  __     _____ ____  _____ ___  
  | \ | |  ___| |        / \  |_ _| \ \   / /_ _|  _ \| ____/ _ \ 
  |  \| | |_  | | _____ / _ \  | |   \ \ / / | || | | |  _|| | | |
  | |\  |  _| | ||_____/ ___ \ | |    \ V /  | || |_| | |__| |_| |
  |_| \_|_|   |_____| /_/   \_\___|    \_/  |___|____/|_____\___/ 
                                                                  
      PRODUCER CLI: 60-Minute Super Bowl LI Broadcast Video Engine v1.0
========================================================================================
"""


def setup_logging(verbose: bool = False) -> None:
    """Configure structured console logging."""
    level = logging.DEBUG if verbose else logging.INFO
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)-7s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.setLevel(level)

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers = [handler]


def _render_single_chapter_worker(
    ch_idx: int,
    work_dir_str: str,
    fps: int,
    use_gpu: bool,
    force_render: bool,
) -> Path:
    """Independent worker function for GPU NVENC chapter rendering on RTX 3050."""
    _enforce_d_drive_temp_env()
    work_dir = Path(work_dir_str)
    chunk_file = work_dir / f"chunk_ch{ch_idx:02d}.mp4"
    if not force_render and chunk_file.is_file() and chunk_file.stat().st_size > 0:
        stale_hit = _find_newer_upstream_script(chunk_file, _VIDEO_UPSTREAM_SCRIPTS)
        if stale_hit is not None:
            logger.warning(
                f"Cached {chunk_file.name} is older than {stale_hit[0]} — purging stale chunk and re-rendering."
            )
            chunk_file.unlink(missing_ok=True)
        else:
            logger.info(f"Chapter {ch_idx:02d} already rendered and verified fresh: {chunk_file.name}")
            return chunk_file

    logger.info(f"[Worker] Starting render of Chapter {ch_idx:02d}...")
    narrative_eng = NFLDocumentaryNarrativeEngine()
    master_script = narrative_eng.build_super_bowl_li_script()
    scenes = master_script.get_scenes_for_chapter(ch_idx)

    composer = VideoComposer(
        work_dir=work_dir,
        width=1920,
        height=1080,
        fps=fps,
        force_cpu=(not use_gpu),
    )
    t0 = time.time()
    rendered_chunk = composer.render_chapter_chunk(
        chapter_idx=ch_idx,
        scenes=scenes,
        output_chunk_path=chunk_file,
    )
    dur = time.time() - t0
    logger.info(f"[Worker] Chapter {ch_idx:02d} completed in {dur:.1f}s -> {rendered_chunk.name}")
    return rendered_chunk


class MasterVideoProducer:
    """Master production coordinator integrating all 6 sub-engines."""

    def __init__(
        self,
        output_dir: Union[str, Path] = Path(r"d:\NFL AI\output"),
        work_dir: Union[str, Path] = Path(r"d:\NFL AI\cache\video_chunks"),
        fps: int = 30,
        use_gpu: bool = True,
        skip_tts: bool = False,
        skip_render: bool = False,
        force_render: bool = False,
        clean: bool = False,
        workers: int = 3,
        storyboard: bool = False,
        purge_audio_mix: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir).resolve()
        self.work_dir = Path(work_dir).resolve()
        self.fps = fps
        self.use_gpu = use_gpu
        self.skip_tts = skip_tts
        self.skip_render = skip_render
        self.force_render = force_render
        self.clean = clean
        self.workers = max(1, workers)
        self.storyboard = storyboard
        self.purge_audio_mix = purge_audio_mix

        # Enforce strict D: drive containment
        if str(self.output_dir).upper().startswith("C:") and Path(r"d:\NFL AI").exists():
            logger.warning(f"Output directory {self.output_dir} is on C: drive! Redirecting to D: drive.")
            self.output_dir = Path(r"d:\NFL AI\output")

        if str(self.work_dir).upper().startswith("C:") and Path(r"d:\NFL AI").exists():
            logger.warning(f"Work directory {self.work_dir} is on C: drive! Redirecting to D: drive.")
            self.work_dir = Path(r"d:\NFL AI\cache\video_chunks")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)

        if self.clean:
            self.clean_cache(purge_audio_mix=self.purge_audio_mix)

    def clean_cache(self, purge_audio_mix: bool = True) -> None:
        """Removes stale chapter chunks, raw video, master audio mix, and old master outputs.

        Per DEAD_ENDS.md & AGENTS.md §1.4, purges `master_audio_ducked.mp3` and `master_voice_bed.mp3`
        alongside `chunk_ch*.mp4` by default so Stages 2-3 never silently mux stale audio.
        When `purge_audio_mix=False`, preserves master audio beds ONLY if their MTime is newer
        than all upstream audio pipeline scripts.
        """
        logger.info(
            f"Cleaning render cache in {self.work_dir} (purge_audio_mix={purge_audio_mix})"
        )
        for old_chunk in self.work_dir.glob("chunk_ch*.mp4"):
            old_chunk.unlink(missing_ok=True)
        for manifest in self.work_dir.glob("manifest_*.txt"):
            manifest.unlink(missing_ok=True)
        for concat_m in self.work_dir.glob("concat_manifest_*.txt"):
            concat_m.unlink(missing_ok=True)
        for enc_log in self.work_dir.glob("encoder_log_*.log"):
            enc_log.unlink(missing_ok=True)
        for raw_name in ("assembled_raw_video.mp4", "output_video_raw.mp4"):
            (self.work_dir / raw_name).unlink(missing_ok=True)

        audio_dir = self.work_dir / "audio"
        if audio_dir.is_dir():
            for f in audio_dir.glob("*.mp3"):
                if f.name in ("master_voice_bed.mp3", "master_audio_ducked.mp3") and not purge_audio_mix:
                    stale_hit = _find_newer_upstream_script(f, _AUDIO_UPSTREAM_SCRIPTS)
                    if stale_hit is not None:
                        logger.warning(
                            f"Purging stale audio cache {f.name} (older than {stale_hit[0]})."
                        )
                        f.unlink(missing_ok=True)
                else:
                    f.unlink(missing_ok=True)
            for f in audio_dir.glob("*.wav"):
                f.unlink(missing_ok=True)

        old_master = self.output_dir / "super_bowl_li_1hour_doc.mp4"
        old_master.unlink(missing_ok=True)
        old_qc = self.output_dir / "qc_report.json"
        old_qc.unlink(missing_ok=True)
        old_frame_audit = self.output_dir / "frame_audit_super_bowl_li_1hour_doc.json"
        old_frame_audit.unlink(missing_ok=True)

    def run_dry_run(self) -> Path:
        """Execute fast simulation test generating a 30s preview chapter chunk.
        
        Validates all engine interfaces and executes QC in <30 seconds.
        """
        logger.info(">>> ACTIVATING DRY-RUN SIMULATION (Target: 30s sample chunk)...")
        start_time = time.time()

        # 1. Script generation
        narrative_eng = NFLDocumentaryNarrativeEngine()
        master_script = narrative_eng.build_super_bowl_li_script()
        logger.info(f"Loaded master script with {len(master_script.chapters)} chapters, {len(master_script.scenes)} scenes.")

        target_dry_run_dur = 30.0
        sample_dur = target_dry_run_dur
        sample_target_path = self.output_dir / "dry_run_sample_30s.mp4"

        # Construct 2 mock cues summing to 30.0s for multi-scene testing
        sample_scenes = [
            SceneCue(
                cue_id="dry_run_cue_01",
                chapter_index=1,
                act_index=1,
                title="PROLOGUE: THE STAGE IS SET",
                narration_text="Super Bowl fifty one. NRG Stadium, Houston Texas. The greatest comeback in NFL history is about to unfold.",
                target_start_sec=0.0,
                target_end_sec=15.0,
                target_duration_sec=15.0,
                telemetry={"score": "NE 0 - ATL 0", "clock": "Q1 15:00", "down": 1, "distance": 10, "win_prob": 0.50},
                visual_type="turf_canvas",
                visual_meta={"act_title": "ACT I: THE GATHERING STORM", "chapter_title": "THE STAGE IS SET"},
            ),
            SceneCue(
                cue_id="dry_run_cue_02",
                chapter_index=1,
                act_index=1,
                title="THE FALCONS SURGE",
                narration_text="Matt Ryan commands the field. Devonta Freeman breaks through the defensive perimeter.",
                target_start_sec=15.0,
                target_end_sec=30.0,
                target_duration_sec=15.0,
                telemetry={"score": "NE 0 - ATL 7", "clock": "Q2 12:15", "down": 2, "distance": 4, "win_prob": 0.38},
                visual_type="tactical_chalkboard",
                visual_meta={"focus_player": "Devonta Freeman"},
                tactical_meta={"formation": "i_formation"},
            ),
        ]

        # 2. Audio Stitching: Generate sample audio track matching 30.0s ducked to -16 LUFS
        audio_stitcher_dir = self.work_dir / "dry_run_audio"
        audio_stitcher_dir.mkdir(parents=True, exist_ok=True)
        stitcher = AudioStitcher(work_dir=audio_stitcher_dir)

        sample_voice_raw = audio_stitcher_dir / "sample_voice.mp3"
        # Generate tone/silence voice track
        cmd_voice = [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", f"sine=frequency=440:duration={sample_dur:.2f}:sample_rate=48000",
            "-af", "volume=0.3",
            "-c:a", "libmp3lame", "-b:a", "192k",
            str(sample_voice_raw)
        ]
        subprocess.run(cmd_voice, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        sample_ducked = stitcher.mix_with_bgm_ducking(
            voice_track=sample_voice_raw,
            output_mixed_track=audio_stitcher_dir / "sample_ducked.mp3",
            target_lufs=-16.0,
        )

        # 3. Video Rendering via VideoComposer (Zero-OOM Chapter Chunk Engine with Ken Burns drift)
        logger.info(f"Rendering dry-run visual frames to {sample_target_path}...")
        video_comp = VideoComposer(
            work_dir=self.work_dir,
            width=1920,
            height=1080,
            fps=self.fps,
            force_cpu=(not self.use_gpu),
        )

        video_comp.render_chapter_chunk(
            chapter_idx=1,
            scenes=sample_scenes,
            chapter_audio_path=sample_ducked,
            output_chunk_path=sample_target_path,
        )

        logger.info(f"Dry-run video rendered successfully in {time.time() - start_time:.2f}s: {sample_target_path}")

        # 4. Run Broadcast QC Inspector
        logger.info("Running Broadcast QC Inspector on dry-run output...")
        inspector = BroadcastQCInspector(
            expected_duration_sec=sample_dur,
            duration_tolerance_sec=1.5,
            target_width=1920,
            target_height=1080,
            expected_fps=float(self.fps),
        )
        report = inspector.inspect(sample_target_path)
        report.save_json(self.output_dir / "qc_report_dry_run.json")
        report.print_summary()

        return sample_target_path

    def run_chapter(self, chapter_num: int) -> Path:
        """Render a single chapter (1 to 13) for rapid chapter-by-chapter validation."""
        logger.info(f">>> STARTING PRODUCTION OF CHAPTER {chapter_num} (1 to 13)...")
        narrative_eng = NFLDocumentaryNarrativeEngine()
        master_script = narrative_eng.build_super_bowl_li_script()
        chapter_meta = master_script.get_chapter(chapter_num)
        if not chapter_meta:
            raise ValueError(f"Chapter index {chapter_num} not found (must be 1 to 13).")

        scenes = master_script.get_scenes_for_chapter(chapter_num)
        out_chunk_path = self.work_dir / f"chunk_ch{chapter_num:02d}.mp4"
        logger.info(f"Chapter {chapter_num}: '{chapter_meta.title}' ({chapter_meta.target_duration_sec}s, {len(scenes)} scenes)")

        composer = VideoComposer(
            work_dir=self.work_dir,
            width=1920,
            height=1080,
            fps=self.fps,
            force_cpu=(not self.use_gpu),
        )

        # Audio for chapter
        audio_stitcher_dir = self.work_dir / "chapter_audio"
        audio_stitcher_dir.mkdir(parents=True, exist_ok=True)
        chapter_audio_path = audio_stitcher_dir / f"chapter_{chapter_num:02d}.mp3"

        if not chapter_audio_path.is_file():
            stitcher = AudioStitcher(work_dir=audio_stitcher_dir)
            stitcher.create_silence(chapter_meta.target_duration_sec, output_path=chapter_audio_path)

        out_path = composer.render_chapter_chunk(
            chapter_idx=chapter_num,
            scenes=scenes,
            chapter_audio_path=chapter_audio_path,
            output_chunk_path=out_chunk_path,
        )
        logger.info(f"Chapter chunk completed: {out_path}")
        return out_path

    def _build_dynamic_bgm_bed(
        self,
        master_script: NFLDocumentaryScript,
        stitcher: AudioStitcher,
        output_path: Path,
    ) -> Path:
        """Assembles continuous 3600s BGM bed with auto-trimmed silence & cosine crossfades."""
        return stitcher.build_dynamic_bgm_bed(
            scenes=master_script.scenes,
            output_bgm_path=output_path,
            total_duration_sec=float(master_script.total_target_seconds or 3600.0),
            crossfade_sec=2.5,
            target_mood_lufs=-14.5,
        )

    def run_full(self) -> Path:
        """Execute full 60-minute (3,600.0s) master video production."""
        logger.info(">>> ACTIVATING FULL 60-MINUTE (3,600s) MASTER PRODUCTION RUN...")
        t0 = time.time()
        master_output_path = self.output_dir / "super_bowl_li_1hour_doc.mp4"
        qc_report_path = self.output_dir / "qc_report.json"

        # Stage 1: Narrative Script
        logger.info("Stage 1/6: Building Super Bowl LI Master Narrative Script...")
        narrative_eng = NFLDocumentaryNarrativeEngine()
        master_script = narrative_eng.build_super_bowl_li_script()
        master_script.validate(raise_on_error=True)
        logger.info(
            f"Master script validated: 7 Acts, 13 Chapters, {len(master_script.scenes)} Scenes, "
            f"total target {master_script.total_target_seconds}s."
        )

        # Stage 2 & 3: Audio Generation & Master Track Stitching
        logger.info("Stage 2 & 3/6: Voice Narration Synthesis & 3-Track Broadcast Audio Mixing...")
        audio_dir = self.work_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        stitcher = AudioStitcher(work_dir=audio_dir)
        master_audio_track = audio_dir / "master_audio_ducked.mp3"
        raw_voice = audio_dir / "master_voice_bed.mp3"

        # Auto-invalidate stale cached audio beds older than upstream audio pipeline scripts
        for audio_candidate in (master_audio_track, raw_voice):
            stale_audio_hit = _find_newer_upstream_script(audio_candidate, _AUDIO_UPSTREAM_SCRIPTS)
            if stale_audio_hit is not None:
                logger.warning(
                    f"Cached {audio_candidate.name} is older than {stale_audio_hit[0]} — invalidating stale audio cache."
                )
                audio_candidate.unlink(missing_ok=True)

        if not master_audio_track.is_file() or master_audio_track.stat().st_size == 0:
            if not raw_voice.is_file() or raw_voice.stat().st_size == 0:
                if not self.skip_tts:
                    logger.info("Synthesizing voice cues with GeminiTTSGenerator across 11-key pool...")
                    tts_gen = GeminiTTSGenerator(cache_dir=Path(r"d:\NFL AI\cache\tts"))
                    cues_map = tts_gen.synthesize_script(master_script, max_workers=4)

                    # Align and stitch all cues into master voice bed
                    cues_spec = [
                        {"cue_id": sc.cue_id, "audio_path": cues_map[sc.cue_id], "target_duration": sc.target_duration_sec}
                        for sc in master_script.scenes
                    ]
                    stitcher.align_and_stitch_cues(cues_spec, output_voice_track=raw_voice, normalize_ebu_r128=True)
                else:
                    logger.info("Skipping TTS: Creating 3,600s tone/silence voice bed...")
                    stitcher.create_silence(3600.0, output_path=raw_voice)
            else:
                logger.info(f"Reusing verified freshly generated master voice bed: {raw_voice}")

            # Generate Stadium SFX Timeline for all 198 scenes
            logger.info("Compositing Event-Timed Stadium SFX Timeline across 198 scenes...")
            sfx_timeline = audio_dir / "master_sfx_timeline.mp3"
            stitcher.composite_sfx_timeline(
                scenes_or_duration=master_script.scenes,
                output_sfx_path=sfx_timeline,
                duration_sec=3600.0,
            )

            # Generate Dynamic Multi-Mood BGM Bed from 5 YouTube Tracks
            logger.info("Building Dynamic Multi-Mood YouTube BGM Bed for 13 chapters...")
            bgm_bed = audio_dir / "master_bgm_bed.mp3"
            self._build_dynamic_bgm_bed(master_script, stitcher, bgm_bed)

            # 3-Track Broadcast Audio Mixing with Ducking and EBU R128 Loudness
            logger.info("Mixing 3-Track Broadcast Audio (Voice + BGM Bed + Stadium SFX) with ducking & EBU R128...")
            stitcher.mix_3track_broadcast(
                voice_track=raw_voice,
                bgm_track=bgm_bed,
                sfx_track=sfx_timeline,
                output_path=master_audio_track,
                bgm_gain=0.52,
                sfx_gain=0.72,
                duck_ratio=12.0,
                target_lufs=-16.0,
                two_pass_loudnorm=True,
                target_duration_sec=3600.0,
            )

        # Stage 4 & 5: Video Composition (Zero-OOM Chunked Rendering)
        composer = VideoComposer(
            work_dir=self.work_dir,
            width=1920,
            height=1080,
            fps=self.fps,
            force_cpu=(not self.use_gpu),
        )

        chunk_paths: List[Path] = []
        if not self.skip_render:
            if self.workers > 1:
                logger.info(f"Stage 4 & 5/6: Parallel Rendering of 13 Chapters across {self.workers} GPU NVENC workers...")
                with concurrent.futures.ProcessPoolExecutor(max_workers=self.workers) as executor:
                    future_to_ch = {
                        executor.submit(
                            _render_single_chapter_worker,
                            ch_idx,
                            str(self.work_dir),
                            self.fps,
                            self.use_gpu,
                            self.force_render,
                        ): ch_idx
                        for ch_idx in range(1, 14)
                    }
                    chunk_map: Dict[int, Path] = {}
                    for future in concurrent.futures.as_completed(future_to_ch):
                        ch_idx = future_to_ch[future]
                        chunk_path = future.result()
                        chunk_map[ch_idx] = chunk_path
                        logger.info(f"Chapter {ch_idx:02d}/13 finished: {chunk_path.name}")
                    chunk_paths = [chunk_map[i] for i in range(1, 14)]
            else:
                logger.info("Stage 4 & 5/6: Zero-OOM Sequential Rendering of 13 Chapters...")
                for ch_idx in range(1, 14):
                    scenes = master_script.get_scenes_for_chapter(ch_idx)
                    chunk_file = self.work_dir / f"chunk_ch{ch_idx:02d}.mp4"
                    if not self.force_render and chunk_file.is_file() and chunk_file.stat().st_size > 0:
                        stale_vid_hit = _find_newer_upstream_script(chunk_file, _VIDEO_UPSTREAM_SCRIPTS)
                        if stale_vid_hit is not None:
                            logger.warning(
                                f"Cached {chunk_file.name} is older than {stale_vid_hit[0]} — purging stale chunk."
                            )
                            chunk_file.unlink(missing_ok=True)
                    if self.force_render or not chunk_file.is_file() or chunk_file.stat().st_size == 0:
                        logger.info(f"Rendering chapter {ch_idx}/13 ({len(scenes)} scenes)...")
                        rendered_chunk = composer.render_chapter_chunk(
                            chapter_idx=ch_idx,
                            scenes=scenes,
                            output_chunk_path=chunk_file,
                        )
                        chunk_paths.append(rendered_chunk)
                    else:
                        logger.info(f"Chapter {ch_idx} already cached: {chunk_file}")
                        chunk_paths.append(chunk_file)

            # Assemble raw concatenated video
            logger.info("Losslessly concatenating 13 video chunks...")
            raw_video = self.work_dir / "assembled_raw_video.mp4"
            composer.concatenate_chunks_lossless(chunk_paths, raw_video)

            # Mux with master audio
            logger.info("Muxing master audio and video with timeline lock (3600.0s)...")
            composer.mux_master_audio_video(
                video_path=raw_video,
                audio_path=master_audio_track,
                output_master_path=master_output_path,
                expected_duration_sec=3600.0,
                tolerance_sec=0.1,
            )

            # Synchronize Storyboard deliverables from Master Video if enabled
            if self.storyboard:
                logger.info("Synchronizing Storyboard deliverables from Master Video...")
                storyboard_cmd = [
                    sys.executable,
                    str(_PROJECT_ROOT / "cache" / "build_storyboard.py"),
                    "--all",
                    "--from-video",
                ]
                subprocess.run(storyboard_cmd, check=True)
        else:
            logger.info("Skipping rendering as requested (--skip-render).")

        # Stage 6: Broadcast QC Inspection
        logger.info("Stage 6/6: Running Broadcast Quality Control (QC) Inspector (14 criteria)...")
        inspector = BroadcastQCInspector(
            expected_duration_sec=3600.0,
            duration_tolerance_sec=2.0,
            target_width=1920,
            target_height=1080,
            expected_fps=float(self.fps),
        )
        if master_output_path.is_file():
            report = inspector.inspect(master_output_path)
            report.save_json(qc_report_path)
            report.print_summary()

        elapsed = time.time() - t0
        logger.info(f">>> FULL PRODUCTION COMPLETED in {elapsed / 60:.2f} minutes: {master_output_path}")
        return master_output_path

    def run_qc_only(self, file_path: Union[str, Path], expected_duration_sec: float = 3600.0) -> QCReport:
        """Run standalone broadcast quality control inspection on specified file."""
        target = Path(file_path).resolve()
        logger.info(f">>> EXECUTING STANDALONE QC INSPECTION: {target}")
        inspector = BroadcastQCInspector(
            expected_duration_sec=expected_duration_sec,
            duration_tolerance_sec=2.0,
            target_width=1920,
            target_height=1080,
            expected_fps=float(self.fps),
        )
        report = inspector.inspect(target)
        report_dest = self.output_dir / f"qc_report_{target.stem}.json"
        report.save_json(report_dest)
        if target.stem == "super_bowl_li_1hour_doc" or target == (self.output_dir / "super_bowl_li_1hour_doc.mp4"):
            report.save_json(self.output_dir / "qc_report.json")
        report.print_summary()
        return report

    def run_frame_audit(self, file_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        """Run standalone representative timestamp frame audit on specified file."""
        target = Path(file_path).resolve() if file_path else (self.output_dir / "super_bowl_li_1hour_doc.mp4")
        if not target.is_file():
            raise FileNotFoundError(f"Target video file not found for frame audit: {target}")
        logger.info(f">>> EXECUTING REPRESENTATIVE TIMESTAMP FRAME AUDIT: {target}")
        inspector = BroadcastQCInspector(expected_fps=float(self.fps))
        results = inspector.audit_representative_frames(target)
        report_dest = self.output_dir / f"frame_audit_{target.stem}.json"
        with open(report_dest, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print("=" * 80)
        print(f" REPRESENTATIVE FRAME AUDIT SUMMARY: {target.name}")
        print("=" * 80)
        passed_cnt = sum(1 for r in results.values() if r.get("passed", False))
        for ts, data in results.items():
            st = "PASS" if data.get("passed") else "FAIL"
            print(f"  [{st}] Timestamp {ts:>6}s | Cue: {data.get('cue_id', 'N/A')} | Visual: {data.get('visual_type', 'N/A')}")
        print("=" * 80)
        print(f"AUDIT VERDICT: {passed_cnt}/{len(results)} timestamps passed all 4 criteria.")
        print("=" * 80)
        return results


def main() -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="NFL AI Master Video Producer: 60-Minute Broadcast Documentary Video Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dry-run", action="store_true", help="Execute rapid 30-second end-to-end simulation")
    parser.add_argument("--full", action="store_true", help="Run full 60-minute master production pipeline")
    parser.add_argument("--chapter", type=int, default=None, help="Render a specific chapter (1-13)")
    parser.add_argument("--qc-only", type=str, default=None, help="Run standalone broadcast QC on target MP4")
    parser.add_argument("--frame-audit", action="store_true", help="Run standalone representative frame audit on key timestamps")
    parser.add_argument("--clean", action="store_true", help="Clean stale chapter chunks and audio mix from cache before running")
    parser.add_argument("--keep-audio-mix", action="store_true", help="When used with --clean, retain fresh non-stale master_audio_ducked.mp3")
    parser.add_argument("--force-render", action="store_true", help="Force re-render of chapter chunks, ignoring cache")
    parser.add_argument("--expected-duration", type=float, default=3600.0, help="Expected duration for QC (default: 3600.0s)")
    parser.add_argument("--output-dir", type=str, default=r"D:\NFL AI\output", help="Output directory")
    parser.add_argument("--work-dir", type=str, default=r"D:\NFL AI\cache\video_chunks", help="Cache working directory")
    parser.add_argument("--cpu", action="store_true", help="Force libx264 CPU encoding instead of NVENC")
    parser.add_argument("--use-gpu", dest="use_gpu", action="store_true", default=True, help="Enable NVENC GPU acceleration (default: True)")
    parser.add_argument("--workers", type=int, default=3, help="Number of parallel chapter rendering workers (default: 3)")
    parser.add_argument("--parallel", type=int, default=None, help="Alias for --workers")
    parser.add_argument("--storyboard", action="store_true", default=False, help="Regenerate storyboard deliverables after render")
    parser.add_argument("--fps", type=int, default=30, choices=[30, 60], help="Target frame rate (default: 30)")
    parser.add_argument("--skip-tts", action="store_true", help="Skip Google TTS generation")
    parser.add_argument("--skip-render", action="store_true", help="Skip video rendering pass")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose debug logging")

    args = parser.parse_args()
    setup_logging(args.verbose)

    print(BANNER)

    resolved_workers = args.parallel if args.parallel is not None else args.workers
    resolved_gpu = False if args.cpu else args.use_gpu

    producer = MasterVideoProducer(
        output_dir=args.output_dir,
        work_dir=args.work_dir,
        fps=args.fps,
        use_gpu=resolved_gpu,
        skip_tts=args.skip_tts,
        skip_render=args.skip_render,
        force_render=args.force_render,
        clean=args.clean,
        workers=resolved_workers,
        storyboard=args.storyboard,
        purge_audio_mix=(not args.keep_audio_mix),
    )

    try:
        if args.frame_audit:
            target_vid = args.qc_only or (producer.output_dir / "super_bowl_li_1hour_doc.mp4")
            audit_res = producer.run_frame_audit(target_vid)
            passed_all = all(r.get("passed", False) for r in audit_res.values())
            return 0 if passed_all else 1
        elif args.qc_only:
            report = producer.run_qc_only(args.qc_only, expected_duration_sec=args.expected_duration)
            return 0 if report.passed else 1
        elif args.dry_run:
            producer.run_dry_run()
            return 0
        elif args.chapter is not None:
            producer.run_chapter(args.chapter)
            return 0
        elif args.full:
            producer.run_full()
            return 0
        else:
            parser.print_help()
            print("\nPlease specify one of: --dry-run, --full, --chapter <N>, --qc-only <path>, or --frame-audit")
            return 1
    except Exception as exc:
        logger.critical(f"Pipeline execution halted due to unhandled error: {exc}", exc_info=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
