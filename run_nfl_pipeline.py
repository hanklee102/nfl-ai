#!/usr/bin/env python3
"""Production CLI Entry Point for the NFL AI Video & Data Analysis Pipeline.

Executes the complete 7-stage broadcast NFL match analysis pipeline with
strict Zero-OOM Phased Sequential Isolation on NVIDIA RTX 3050 (8GB VRAM),
11 Google Gemini API key round-robin rotation, and full D: drive cache containment.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.settings import Settings, settings
from src.api_key_manager import GoogleKeyPoolManager
from src.hardware_profile import (
    HardwareInspector,
    evaluate_hardware_compliance,
    get_system_specs,
)
from src.pipeline import NFLPipelineMaster
from src.video_ingestion import VideoIngestionEngine

# Configure logger
logger = logging.getLogger("nfl_pipeline.cli")

BANNER = r"""
========================================================================================
   _   _ _____ _          _    ___   ____  _             _ _            
  | \ | |  ___| |        / \  |_ _| |  _ \(_)_ __   ___| (_)_ __   ___ 
  |  \| | |_  | | _____ / _ \  | |  | |_) | | '_ \ / _ \ | | '_ \ / _ \
  | |\  |  _| | ||_____/ ___ \ | |  |  __/| | |_) |  __/ | | | | |  __/
  |_| \_|_|   |_____| /_/   \_\___| |_|   |_| .__/ \___|_|_|_| |_|\___|
                                            |_|                         
                   NFL Broadcast Video & Tactical AI Pipeline v1.0
========================================================================================
"""


def setup_cli_logging(verbose: bool = False) -> None:
    """Configure console logging format and log level."""
    log_level = logging.DEBUG if verbose else logging.INFO
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)-7s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.setLevel(log_level)

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    # Remove existing handlers to avoid duplicate output
    root_logger.handlers = [handler]


def print_hardware_summary(specs: Dict[str, Any]) -> None:
    """Print clean summary box of current hardware environment."""
    gpu = specs.get("gpu", {})
    cpu = specs.get("cpu", {})
    ram = specs.get("ram", {})
    disk = specs.get("disk", {})
    cache = specs.get("cache", {})

    print("-" * 88)
    print(" SYSTEM HARDWARE PROFILE & RESOURCE GUARDRAILS")
    print("-" * 88)
    cuda_stat = f"CUDA {gpu.get('cuda_version', 'N/A')}" if gpu.get("cuda_available") else "NO CUDA"
    print(f"  GPU Accelerator : {gpu.get('device_name', 'None')} ({cuda_stat})")
    print(f"  VRAM Allocation : {gpu.get('total_vram_gb', 0.0):.2f} GB Total | {gpu.get('free_vram_gb', 0.0):.2f} GB Free (Budget: <1.5 GB Active)")
    print(f"  Host Processor  : {cpu.get('processor_name', 'Unknown CPU')} ({cpu.get('physical_cores')}C / {cpu.get('logical_threads')}T)")
    print(f"  System Memory   : {ram.get('total_ram_gb', 0.0):.2f} GB RAM ({ram.get('available_ram_gb', 0.0):.2f} GB Free, Load: {ram.get('percent_used', 0.0):.1f}%)")
    for d, dinfo in disk.items():
        role = "PRIMARY WORKSPACE" if dinfo.get("is_primary_work_disk") else "CONSTRAINED OS"
        print(f"  Disk Storage [{d:<3}]: {dinfo.get('free_gb', 0.0):.1f} GB Free / {dinfo.get('total_gb', 0.0):.1f} GB Total ({role})")
    print(f"  Cache Directory : {cache.get('cache_dir')} (Protected on D: {cache.get('protected_from_c_exhaustion')})")
    print(f"  Zero-OOM Guard  : ACTIVE (Phased Sequential Isolation & CUDA Cache Eviction)")
    print("-" * 88)


def print_key_pool_summary(key_manager: GoogleKeyPoolManager) -> None:
    """Print status of loaded Google Gemini API key pool."""
    active_count = key_manager.active_keys_count
    env_source = getattr(key_manager, "_env_path", None) or settings.multimodal.default_env_path
    print("-" * 88)
    print(" GEMINI MULTIMODAL API KEY POOL STATUS")
    print("-" * 88)
    print(f"  Env File Source : {env_source}")
    print(f"  Total Key Pool  : {key_manager.total_keys} keys loaded")
    print(f"  Active Available: {active_count} keys ready for rotation")
    print(f"  Failover Strategy: Round-robin with 60.0s rate-limit cooldown & local heuristic fallback")
    print("-" * 88)


def create_progress_bar_callback() -> Callable[[str, float], None]:
    """Create structured console progress reporter with percentage visual bar."""
    bar_width = 30

    def _callback(stage_name: str, ratio: float) -> None:
        clamped = max(0.0, min(1.0, ratio))
        filled = int(bar_width * clamped)
        bar_str = "=" * filled + (">" if filled < bar_width else "")
        bar_str = bar_str.ljust(bar_width)
        pct = int(clamped * 100)
        sys.stdout.write(f"\r  [{bar_str}] {pct:3d}% | {stage_name}\n")
        sys.stdout.flush()

    return _callback


def run_dry_run_validation(
    video_path: Path,
    env_path: Path,
    cache_dir: Path,
) -> int:
    """Execute dry-run sanity check validating video streams, API keys, and cache safety."""
    print("\n" + "=" * 88)
    print(" DRY RUN VALIDATION REPORT")
    print("=" * 88)

    # 1. Video Probe
    print("\n[Step 1/3] Probing Input Video Stream...")
    if not video_path.exists():
        print(f"  [FAIL] Input video file does not exist: {video_path}")
        return 1

    try:
        engine = VideoIngestionEngine(cache_dir=cache_dir)
        meta = engine.probe_video(video_path)
        print(f"  [PASS] File exists and probed successfully: {video_path.name}")
        print(f"         Duration: {meta.duration_seconds:.2f}s | Resolution: {meta.width}x{meta.height} @ {meta.fps:.2f}fps")
        print(f"         Video Codec: {meta.codec} | File Size: {meta.size_bytes / (1024*1024):.2f} MB")
        if meta.audio_channels > 0:
            print(f"         Audio Stream: {meta.audio_channels} channels @ {meta.sample_rate} Hz (AAC/PCM)")
        else:
            print("         Audio Stream: NONE DETECTED (acoustic features will fallback to duration heuristics)")
    except Exception as e:
        print(f"  [FAIL] Failed to probe video file: {e}")
        return 1

    # 2. Key Manager Check
    print("\n[Step 2/3] Validating Google Gemini API Key Pool...")
    try:
        km = GoogleKeyPoolManager(env_path=env_path)
        if len(km.keys) < 1:
            print(f"  [FAIL] No API keys found in {env_path}")
            return 1
        print(f"  [PASS] Successfully loaded {len(km.keys)} Google Gemini API keys from {env_path}")
    except Exception as e:
        print(f"  [FAIL] Error loading API keys: {e}")
        return 1

    # 3. Cache & D: Drive Containment Check
    print("\n[Step 3/3] Checking D: Drive Cache & Zero-Leakage Guardrails...")
    cache_specs = HardwareInspector.get_cache_specs()
    if cache_specs.get("protected_from_c_exhaustion"):
        print(f"  [PASS] All cache directories strictly routed to D: drive:")
        print(f"         CACHE_DIR : {cache_specs.get('cache_dir')}")
        print(f"         TEMP_DIR  : {cache_specs.get('temp_dir')}")
        print(f"         EASYOCR   : {cache_specs.get('easyocr_dir')}")
    else:
        print(f"  [FAIL] Cache containment compromised! Temporary artifacts targeting C: drive!")
        return 1

    print("\n" + "=" * 88)
    print(" ALL PRE-FLIGHT CHECKS PASSED: READY FOR PRODUCTION INFERENCE")
    print("=" * 88 + "\n")
    return 0


def format_file_size(size_bytes: int) -> str:
    """Format byte count into human-readable string (KB/MB)."""
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.2f} MB"
    elif size_bytes >= 1024:
        return f"{size_bytes / 1024:.2f} KB"
    return f"{size_bytes} B"


def main(argv: Optional[List[str]] = None) -> int:
    """Master CLI entry point for the NFL AI Pipeline."""
    parser = argparse.ArgumentParser(
        description="NFL Broadcast Video & Tactical AI Pipeline CLI (Production Engine)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--video",
        type=str,
        help="Path to source broadcast football video file (e.g. samples/sample_match_60s.mp4)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(settings.OUTPUT_DIR),
        help=f"Destination directory for analysis deliverables (default: {settings.OUTPUT_DIR})",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=str(settings.CACHE_DIR),
        help=f"Root directory for proxy, audio, and model caches (default: {settings.CACHE_DIR})",
    )
    parser.add_argument(
        "--chunk-duration",
        type=float,
        default=180.0,
        help="Duration in seconds for lossless video chunking (default: 180.0s)",
    )
    parser.add_argument(
        "--max-plays",
        type=int,
        default=None,
        help="Optional maximum number of plays to analyze (useful for fast verification)",
    )
    parser.add_argument(
        "--env-path",
        type=str,
        default=str(settings.multimodal.default_env_path),
        help=f"Path to .env containing GEMINI_API_KEYS (default: {settings.multimodal.default_env_path})",
    )
    parser.add_argument(
        "--hw-check",
        action="store_true",
        help="Inspect system hardware, check compliance with 8GB GPU / 32GB RAM guardrails, and exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Probe input video, verify API keys, and validate D: drive cache without full inference",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable detailed DEBUG level logging output",
    )

    args = parser.parse_args(argv)
    setup_cli_logging(verbose=args.verbose)

    # Print Header Banner
    print(BANNER)

    # Inspect Hardware Environment
    sys_specs = get_system_specs()
    is_compliant, compliance_checklist = evaluate_hardware_compliance()

    # Mode 1: Hardware Diagnostic Check
    if args.hw_check:
        print_hardware_summary(sys_specs)
        print("\nHARDWARE COMPLIANCE AUDIT:")
        for chk in compliance_checklist:
            print(f"  {chk}")
        print("\n" + "=" * 88)
        status_msg = "OVERALL STATUS: COMPLIANT WITH ALL GUARDRAILS" if is_compliant else "OVERALL STATUS: NON-COMPLIANT"
        print(f" {status_msg}")
        print("=" * 88 + "\n")
        return 0 if is_compliant else 1

    # Validate video argument for other modes
    if not args.video:
        logger.error("Argument --video is required unless --hw-check is specified.")
        parser.print_help()
        return 1

    video_path = Path(args.video).resolve()
    env_path = Path(args.env_path).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    # Print System Environment Box
    print_hardware_summary(sys_specs)

    # Mode 2: Dry Run Validation
    if args.dry_run:
        return run_dry_run_validation(
            video_path=video_path,
            env_path=env_path,
            cache_dir=cache_dir,
        )

    # Mode 3: Full Production Pipeline Execution
    print("\nINITIALIZING NFL ANALYSIS PIPELINE...")
    start_wall_time = time.time()

    # 1. Initialize API Key Pool Manager
    try:
        key_manager = GoogleKeyPoolManager(env_path=env_path)
        print_key_pool_summary(key_manager)
    except Exception as e:
        logger.warning(f"Could not load API key pool from {env_path}: {e}. Local heuristic fallback enabled.")
        key_manager = None

    # 2. Configure Settings with D: drive cache overrides
    pipeline_settings = Settings(cache_dir=cache_dir)

    # 3. Instantiate Master Orchestrator
    try:
        master = NFLPipelineMaster(
            pipeline_settings=pipeline_settings,
            key_manager=key_manager,
            output_dir=output_dir,
        )
    except Exception as e:
        logger.error(f"Failed to instantiate NFLPipelineMaster: {e}", exc_info=True)
        return 1

    # 4. Execute 7-Stage Workflow with Progress Reporting
    print("\n" + "=" * 88)
    print(" EXECUTING 7-STAGE BROADCAST ANALYSIS WORKFLOW")
    print("=" * 88)

    progress_cb = create_progress_bar_callback()

    try:
        result = master.run(
            video_path=video_path,
            output_dir=output_dir,
            chunk_duration_sec=args.chunk_duration,
            max_plays=args.max_plays,
            progress_callback=progress_cb,
        )
    except Exception as e:
        logger.error(f"Pipeline execution halted due to unhandled error: {e}", exc_info=True)
        return 1

    elapsed = time.time() - start_wall_time

    # 5. Display Production Deliverables Summary Table
    deliverables = result.get("deliverables", {})
    plays_count = result.get("plays_count", 0)
    drives_count = result.get("drives_count", 0)

    print("\n" + "=" * 88)
    print(" PIPELINE EXECUTION SUCCESSFUL -- DELIVERABLES GENERATED")
    print("=" * 88)
    print(f"  Input Video     : {video_path.name}")
    print(f"  Execution Time  : {elapsed:.2f} seconds ({elapsed / 60.0:.1f} mins)")
    print(f"  Plays Analyzed  : {plays_count} plays extracted & classified")
    print(f"  Drives Compiled : {drives_count} possession drives aggregated")
    print(f"  Output Directory: {output_dir}")
    print("-" * 88)
    print(f"  {'DELIVERABLE FILE':<24} | {'FILE SIZE':<12} | {'ABSOLUTE PATH'}")
    print("-" * 88)

    for deliv_key, deliv_str in deliverables.items():
        p = Path(deliv_str)
        size_str = format_file_size(p.stat().st_size) if p.exists() else "0 B"
        print(f"  {p.name:<24} | {size_str:<12} | {p}")

    print("=" * 88 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
