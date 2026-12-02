#!/usr/bin/env python3
"""Antigravity V6.2 Stop lifecycle hook for the NFL AI Broadcast Engine.

Prevents the stale-cache bugs documented in `D:\\NFL AI\\DEAD_ENDS.md` and enforces
zero temporary file leakage onto `C:\\` (`%LOCALAPPDATA%\\Temp`).

Conforms strictly to `agy-customizations/docs/hooks.md` (`Stop` contract):
  - Returns `{"decision": "continue", "reason": "..."}` when either:
      1. Render outputs (`cache/video_chunks/audio/master_audio_ducked.mp3` or
         episode `output/*.mp4`) have an MTime older than their upstream source
         pipeline scripts (`src/narrative_engine.py`, `src/audio_stitching.py`,
         `src/cinematic_sound_engine.py`, `src/visual_assets.py`,
         `src/player_foot_tracker.py`, `src/nfl_pbp_intelligence.py`,
         `src/optical_flow_slowmo.py`, `src/video_composer.py`,
         `run_nfl_video_producer.py`) — UNLESS CapCut/Remotion Draft Review Mode
         (`awaiting_user_approval=true` with fresh `output/remotion_draft_preview.html`)
         is active in live mode.
      2. `%LOCALAPPDATA%\\Temp` contains leaked NFL AI files/directories matching
         `nfl_ai*`, `nfl_doc*`, `ytdlp_nfl*`, `easyocr*`, or `tts_chunk*`.
  - Respects infinite-loop guards (`continuationActive` from Antigravity 2.31.x,
    legacy `stop_hook_active` / `stopHookActive`, terminal `terminationReason`
    states, `executionNum >= 3`, and repeated transcript markers).
  - Returns `{"decision": "allow"}` when clean, when CapCut Draft Review Mode is
    actively awaiting user approval with an up-to-date draft preview, or when
    loop-guard bypass applies.

Supports deterministic simulation CLI modes (`--self-test`, `--simulate-stale`,
`--simulate-leak`) operating strictly inside `D:\\NFL AI\\test_tmp\\` and cleaning up
all temporary simulation artifacts before exit.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

# Capture real %LOCALAPPDATA%\Temp BEFORE redirecting TMP/TEMP/TMPDIR to D:\.
_LOCAL_APPDATA = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
_DEFAULT_C_TEMP_DIR = Path(_LOCAL_APPDATA) / "Temp"

_SCRIPT_PATH = Path(__file__).resolve()
_PROJECT_ROOT = _SCRIPT_PATH.parents[2]
_IS_SIM_MODE = any(flag in sys.argv for flag in ("--self-test", "--simulate-stale", "--simulate-leak"))
_SAFE_TEMP_DIR = _PROJECT_ROOT / ("test_tmp" if _IS_SIM_MODE else os.path.join("cache", "temp"))
try:
    if _PROJECT_ROOT.exists():
        _SAFE_TEMP_DIR.mkdir(parents=True, exist_ok=True)
        for _var in ("TMP", "TEMP", "TMPDIR"):
            os.environ[_var] = str(_SAFE_TEMP_DIR)
except Exception:
    pass

import argparse
from datetime import datetime, timezone
import fnmatch
import json
import shutil
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

GUARD_MARKER = "[STOP_CACHE_GUARD]"

# Stage 1-3 scripts governing `cache/video_chunks/audio/master_audio_ducked.mp3`
AUDIO_PIPELINE_SCRIPTS: Tuple[str, ...] = (
    "src/narrative_engine.py",
    "src/audio_stitching.py",
    "src/cinematic_sound_engine.py",
    "run_nfl_video_producer.py",
)

# Full Stage 1-5 scripts governing rendered video chunks and `output/*.mp4`
VIDEO_PIPELINE_SCRIPTS: Tuple[str, ...] = (
    "src/narrative_engine.py",
    "src/audio_stitching.py",
    "src/cinematic_sound_engine.py",
    "src/visual_assets.py",
    "src/player_foot_tracker.py",
    "src/nfl_pbp_intelligence.py",
    "src/optical_flow_slowmo.py",
    "src/video_composer.py",
    "run_nfl_video_producer.py",
)

TEMP_LEAK_PATTERNS: Tuple[str, ...] = (
    "nfl_ai*",
    "nfl_doc*",
    "ytdlp_nfl*",
    "easyocr*",
    "tts_chunk*",
)

NON_RETRYABLE_TERMINATION_REASONS = frozenset(
    {
        "USER_CANCELED",
        "ERROR",
        "MAX_INVOCATIONS",
        "MAX_FORCED_INVOCATIONS",
        "MAX_TOKEN_BUDGET_EXCEEDED",
        "TERMINAL_CUSTOM_HOOK",
    }
)


def _configure_utf8_stdio() -> None:
    """Ensure stdout/stderr emit clean UTF-8 on Windows consoles and pipes."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _read_stdin_json(timeout_sec: float = 0.25) -> Dict[str, Any]:
    """Read optional hook JSON payload from stdin without blocking interactive shells."""
    try:
        if sys.stdin is None or sys.stdin.closed or sys.stdin.isatty():
            return {}
    except Exception:
        return {}

    holder: Dict[str, str] = {"raw": ""}

    def _reader() -> None:
        try:
            holder["raw"] = sys.stdin.read()
        except Exception:
            holder["raw"] = ""

    worker = threading.Thread(target=_reader, daemon=True)
    worker.start()
    worker.join(timeout=timeout_sec)

    raw = holder.get("raw", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _fmt_ts(epoch_sec: float) -> str:
    """Format epoch seconds as concise UTC timestamp for actionable diagnostics."""
    return datetime.fromtimestamp(epoch_sec, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _transcript_has_repeated_guard(transcript_path_str: Optional[str], max_repeats: int = 2) -> bool:
    """Check tail of transcript.jsonl to prevent infinite continuation loops."""
    if not transcript_path_str:
        return False
    try:
        tp = Path(transcript_path_str)
        if not tp.is_file():
            return False
        size = tp.stat().st_size
        with open(tp, "rb") as fh:
            if size > 65536:
                fh.seek(size - 65536)
            tail_text = fh.read().decode("utf-8", errors="ignore")
        recent_lines = [ln for ln in tail_text.splitlines() if ln.strip()][-25:]
        hits = sum(1 for ln in recent_lines if GUARD_MARKER in ln)
        return hits >= max_repeats
    except Exception:
        return False


def should_bypass_for_loop_guard(stdin_payload: Dict[str, Any]) -> bool:
    """Determine if Stop hook must allow termination to prevent infinite loops."""
    if (
        bool(stdin_payload.get("continuationActive"))
        or bool(stdin_payload.get("continuation_active"))
        or bool(stdin_payload.get("stop_hook_active"))
        or bool(stdin_payload.get("stopHookActive"))
    ):
        return True

    reason = str(stdin_payload.get("terminationReason", "") or "").strip().upper()
    if reason in NON_RETRYABLE_TERMINATION_REASONS:
        return True

    exec_num = stdin_payload.get("executionNum")
    if isinstance(exec_num, int) and exec_num >= 3:
        return True

    transcript_path = stdin_payload.get("transcriptPath") or stdin_payload.get("transcript_path")
    if _transcript_has_repeated_guard(str(transcript_path) if transcript_path else None):
        return True

    return False


def _collect_existing_mtimes(project_root: Path, rel_paths: Sequence[str]) -> List[Tuple[str, float]]:
    """Return `(relative_path, st_mtime)` for each existing source file."""
    found: List[Tuple[str, float]] = []
    for rel in rel_paths:
        p = project_root / Path(rel)
        try:
            if p.is_file():
                found.append((rel, p.stat().st_mtime))
        except OSError:
            continue
    return found


def _is_draft_review_mode_active(
    project_root: Path,
    video_sources: Sequence[Tuple[str, float]],
    ignore_sim_mode: bool = False,
) -> bool:
    """Return True when Remotion Draft Review mode intentionally pauses full MP4 rendering."""
    if _IS_SIM_MODE and not ignore_sim_mode:
        return False
    try:
        manifest_path = project_root / "cache" / "remotion_draft" / "draft_review_manifest.json"
        preview_html = project_root / "output" / "remotion_draft_preview.html"
        if not manifest_path.is_file() or not preview_html.is_file():
            return False
        if preview_html.stat().st_size <= 0:
            return False
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("awaiting_user_approval") is not True:
            return False
        html_mtime = preview_html.stat().st_mtime
        for _rel, src_mt in video_sources:
            if src_mt > html_mtime + 1e-3:
                return False
        return True
    except Exception:
        return False


def detect_stale_render_outputs(
    project_root: Path,
    ignore_sim_mode: bool = False,
) -> List[str]:
    """Detect render outputs whose MTime is older than upstream pipeline source scripts."""
    issues: List[str] = []

    audio_sources = _collect_existing_mtimes(project_root, AUDIO_PIPELINE_SCRIPTS)
    video_sources = _collect_existing_mtimes(project_root, VIDEO_PIPELINE_SCRIPTS)

    # CRITICAL (V6.2): Check CapCut/Remotion Draft Review Mode BEFORE flagging either
    # `master_audio_ducked.mp3` OR `output/*.mp4` in live mode (when `_IS_SIM_MODE` is False,
    # or when `ignore_sim_mode=True`). While `cache/remotion_draft/draft_review_manifest.json`
    # has `"awaiting_user_approval": true` and `output/remotion_draft_preview.html` is newer
    # than all `VIDEO_PIPELINE_SCRIPTS` (and `AUDIO_PIPELINE_SCRIPTS`), full master audio/video
    # rebuilds are intentionally held until explicit user approval.
    combined_sources = list({rel: mt for rel, mt in (list(audio_sources) + list(video_sources))}.items())
    if _is_draft_review_mode_active(
        project_root,
        combined_sources,
        ignore_sim_mode=ignore_sim_mode,
    ):
        return issues

    # Fallback: in minimal synthetic test trees where only a subset of VIDEO_PIPELINE_SCRIPTS
    # was created, still compare master_audio_ducked.mp3 against available pipeline scripts.
    effective_audio_sources = audio_sources if audio_sources else video_sources

    master_audio = project_root / "cache" / "video_chunks" / "audio" / "master_audio_ducked.mp3"
    master_audio_mtime: Optional[float] = None
    try:
        if master_audio.is_file():
            master_audio_mtime = master_audio.stat().st_mtime
            newer_audio_srcs = [
                (rel, src_mt)
                for rel, src_mt in effective_audio_sources
                if src_mt > master_audio_mtime + 1e-3
            ]
            if newer_audio_srcs:
                newest_rel, newest_mt = max(newer_audio_srcs, key=lambda item: item[1])
                issues.append(
                    f"Stale master audio cache `cache/video_chunks/audio/master_audio_ducked.mp3` "
                    f"(MTime {_fmt_ts(master_audio_mtime)}) is older than `{newest_rel}` "
                    f"(MTime {_fmt_ts(newest_mt)})."
                )
    except OSError:
        pass

    output_dir = project_root / "output"
    try:
        if output_dir.is_dir() and video_sources:
            all_mp4s = sorted(
                p for p in output_dir.iterdir() if p.is_file() and p.name.lower().endswith(".mp4")
            )
            # Exclude scratch `dry_run_*.mp4` samples when checking production episode outputs,
            # unless only `dry_run_*.mp4` exists and no production `.mp4` is present? No: on real
            # workspaces `dry_run_sample_30s.mp4` is an unrelated scratch clip; check episode MP4s.
            episode_mp4s = [p for p in all_mp4s if not p.name.lower().startswith("dry_run_")]

            for mp4_path in episode_mp4s:
                mp4_mtime = mp4_path.stat().st_mtime
                newer_video_srcs = [
                    (rel, src_mt)
                    for rel, src_mt in video_sources
                    if src_mt > mp4_mtime + 1e-3
                ]
                if newer_video_srcs:
                    newest_rel, newest_mt = max(newer_video_srcs, key=lambda item: item[1])
                    issues.append(
                        f"Stale video render `output/{mp4_path.name}` (MTime {_fmt_ts(mp4_mtime)}) "
                        f"is older than `{newest_rel}` (MTime {_fmt_ts(newest_mt)})."
                    )
                elif master_audio_mtime is not None and master_audio_mtime > mp4_mtime + 1e-3:
                    issues.append(
                        f"Stale muxed video `output/{mp4_path.name}` (MTime {_fmt_ts(mp4_mtime)}) "
                        f"is older than `cache/video_chunks/audio/master_audio_ducked.mp3` "
                        f"(MTime {_fmt_ts(master_audio_mtime)})."
                    )
    except OSError:
        pass

    return issues


def detect_temp_leaks(temp_scan_dir: Path) -> List[str]:
    """Scan `%LOCALAPPDATA%\\Temp` (or simulated temp dir) for leaked NFL AI artifacts."""
    leaked_names: List[str] = []
    try:
        if not temp_scan_dir.is_dir():
            return []
        for entry in os.scandir(temp_scan_dir):
            lower_name = entry.name.lower()
            if any(fnmatch.fnmatchcase(lower_name, pat) for pat in TEMP_LEAK_PATTERNS):
                suffix = "/" if entry.is_dir(follow_symlinks=False) else ""
                leaked_names.append(f"{entry.name}{suffix}")
    except OSError:
        return []
    leaked_names.sort()
    return leaked_names


def evaluate_stop_guard(
    project_root: Path = _PROJECT_ROOT,
    temp_scan_dir: Path = _DEFAULT_C_TEMP_DIR,
    stdin_payload: Optional[Dict[str, Any]] = None,
    ignore_sim_mode: bool = False,
) -> Dict[str, Any]:
    """Evaluate stale-cache and C:\\ temp-leak guards and return exact `Stop` hook JSON."""
    payload_in = stdin_payload or {}
    if should_bypass_for_loop_guard(payload_in):
        return {"decision": "allow"}

    stale_issues = detect_stale_render_outputs(
        project_root=project_root,
        ignore_sim_mode=ignore_sim_mode,
    )
    leaked_items = detect_temp_leaks(temp_scan_dir=temp_scan_dir)

    if not stale_issues and not leaked_items:
        return {"decision": "allow"}

    reasons: List[str] = [GUARD_MARKER]
    if stale_issues:
        reasons.append(
            "STALE RENDER CACHE DETECTED: "
            + " ".join(stale_issues)
            + " Rebuild `output/remotion_draft_preview.html` (if CapCut Draft Review Mode is active) "
            "or purge stale cached audio/video (`cache/video_chunks/audio/master_audio_ducked.mp3`, "
            "`cache/video_chunks/chunk_ch*.mp4`, and stale `output/*.mp4`) and run an approved render "
            "(`python run_nfl_video_producer.py --clean --force-render --approved-master`)."
        )
    if leaked_items:
        preview = ", ".join(f"`{name}`" for name in leaked_items[:8])
        more = f" (+{len(leaked_items) - 8} more)" if len(leaked_items) > 8 else ""
        reasons.append(
            f"C:\\ TEMP LEAK DETECTED in `{temp_scan_dir}` ({len(leaked_items)} item(s): {preview}{more}). "
            "Delete leaked NFL AI temp artifacts from `%LOCALAPPDATA%\\Temp` immediately and redirect "
            "`TMP`, `TEMP`, and `TMPDIR` to `D:\\NFL AI\\cache\\temp` or `D:\\NFL AI\\test_tmp`."
        )

    return {
        "decision": "continue",
        "reason": " ".join(reasons),
    }


def _build_stale_simulation_sandbox(base_tmp: Path) -> Tuple[Path, Path]:
    """Create isolated stale-cache simulation tree inside D:\\NFL AI\\test_tmp\\."""
    sim_root = base_tmp / f"stop_guard_sim_stale_{uuid.uuid4().hex[:8]}"
    proj_dir = sim_root / "project"
    temp_dir = sim_root / "empty_temp"
    (proj_dir / "src").mkdir(parents=True, exist_ok=True)
    (proj_dir / "cache" / "video_chunks" / "audio").mkdir(parents=True, exist_ok=True)
    (proj_dir / "output").mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)

    now = time.time()
    old_mtime = now - 7200.0
    new_mtime = now - 60.0

    # Older cached outputs (simulating DEAD_ENDS.md M5 Iteration 1 & Iteration 2)
    stale_audio = proj_dir / "cache" / "video_chunks" / "audio" / "master_audio_ducked.mp3"
    stale_video = proj_dir / "output" / "super_bowl_li_1hour_doc.mp4"
    stale_audio.write_bytes(b"ID3-simulated-stale-audio")
    stale_video.write_bytes(b"\x00\x00\x00\x18ftypmp42-simulated-stale-video")
    os.utime(stale_audio, (old_mtime, old_mtime))
    os.utime(stale_video, (old_mtime, old_mtime))

    # Newer pipeline source scripts
    for rel in VIDEO_PIPELINE_SCRIPTS:
        src_file = proj_dir / Path(rel)
        src_file.parent.mkdir(parents=True, exist_ok=True)
        src_file.write_text("# simulated updated pipeline script\n", encoding="utf-8")
        os.utime(src_file, (new_mtime, new_mtime))

    return sim_root, proj_dir


def _build_leak_simulation_sandbox(base_tmp: Path) -> Tuple[Path, Path, Path]:
    """Create isolated %LOCALAPPDATA%\\Temp leak simulation inside D:\\NFL AI\\test_tmp\\."""
    sim_root = base_tmp / f"stop_guard_sim_leak_{uuid.uuid4().hex[:8]}"
    proj_dir = sim_root / "clean_project"
    leak_temp_dir = sim_root / "simulated_localappdata_temp"
    proj_dir.mkdir(parents=True, exist_ok=True)
    leak_temp_dir.mkdir(parents=True, exist_ok=True)

    (leak_temp_dir / "nfl_ai_frame_scratch.tmp").write_text("leak", encoding="utf-8")
    (leak_temp_dir / "tts_chunk_ch07_004.wav").write_bytes(b"RIFF")
    (leak_temp_dir / "easyocr_craft_tmp").mkdir(parents=True, exist_ok=True)
    return sim_root, proj_dir, leak_temp_dir


def run_simulate_stale(base_tmp: Path, stdin_payload: Dict[str, Any]) -> int:
    """Execute deterministic stale-cache simulation strictly within D:\\NFL AI\\test_tmp\\."""
    base_tmp.mkdir(parents=True, exist_ok=True)
    sim_root: Optional[Path] = None
    try:
        sim_root, proj_dir = _build_stale_simulation_sandbox(base_tmp)
        result = evaluate_stop_guard(
            project_root=proj_dir,
            temp_scan_dir=sim_root / "empty_temp",
            stdin_payload=stdin_payload,
        )
        sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 0
    finally:
        if sim_root is not None:
            shutil.rmtree(sim_root, ignore_errors=True)


def run_simulate_leak(base_tmp: Path, stdin_payload: Dict[str, Any]) -> int:
    """Execute deterministic temp-leak simulation strictly within D:\\NFL AI\\test_tmp\\."""
    base_tmp.mkdir(parents=True, exist_ok=True)
    sim_root: Optional[Path] = None
    try:
        sim_root, proj_dir, leak_temp_dir = _build_leak_simulation_sandbox(base_tmp)
        result = evaluate_stop_guard(
            project_root=proj_dir,
            temp_scan_dir=leak_temp_dir,
            stdin_payload=stdin_payload,
        )
        sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 0
    finally:
        if sim_root is not None:
            shutil.rmtree(sim_root, ignore_errors=True)


def run_self_test(base_tmp: Path) -> int:
    """Verify clean pass, stale-cache block, temp-leak block, and loop-guard bypass."""
    base_tmp.mkdir(parents=True, exist_ok=True)
    stale_root: Optional[Path] = None
    leak_root: Optional[Path] = None
    try:
        # 1. Clean sandbox pass
        stale_root, stale_proj = _build_stale_simulation_sandbox(base_tmp)
        clean_res = evaluate_stop_guard(
            project_root=stale_root / "empty_temp",
            temp_scan_dir=stale_root / "empty_temp",
            stdin_payload={"executionNum": 1, "terminationReason": "NO_TOOL_CALL"},
        )
        assert clean_res == {"decision": "allow"}, f"Expected clean allow, got {clean_res}"

        # 2. Stale render cache block
        stale_res = evaluate_stop_guard(
            project_root=stale_proj,
            temp_scan_dir=stale_root / "empty_temp",
            stdin_payload={"executionNum": 1, "terminationReason": "NO_TOOL_CALL"},
        )
        assert stale_res.get("decision") == "continue", f"Expected stale continue, got {stale_res}"
        assert "master_audio_ducked.mp3" in stale_res.get("reason", ""), "Missing stale audio reason"
        assert "super_bowl_li_1hour_doc.mp4" in stale_res.get("reason", ""), "Missing stale video reason"

        # 3. %LOCALAPPDATA%\Temp leak block
        leak_root, clean_proj, leak_temp = _build_leak_simulation_sandbox(base_tmp)
        leak_res = evaluate_stop_guard(
            project_root=clean_proj,
            temp_scan_dir=leak_temp,
            stdin_payload={"executionNum": 1, "terminationReason": "NO_TOOL_CALL"},
        )
        assert leak_res.get("decision") == "continue", f"Expected leak continue, got {leak_res}"
        assert "nfl_ai_frame_scratch.tmp" in leak_res.get("reason", ""), "Missing leaked filename"

        # 4. CapCut Draft Review Mode bypass (before flagging audio OR video)
        draft_manifest = stale_proj / "cache" / "remotion_draft" / "draft_review_manifest.json"
        draft_html = stale_proj / "output" / "remotion_draft_preview.html"
        draft_manifest.parent.mkdir(parents=True, exist_ok=True)
        draft_manifest.write_text(json.dumps({"awaiting_user_approval": True}), encoding="utf-8")
        draft_html.write_text("<html><body>CapCut V6.2 Draft</body></html>", encoding="utf-8")
        fresh_html_mtime = time.time() + 10.0
        os.utime(draft_html, (fresh_html_mtime, fresh_html_mtime))

        draft_allow_res = evaluate_stop_guard(
            project_root=stale_proj,
            temp_scan_dir=stale_root / "empty_temp",
            stdin_payload={"executionNum": 1, "terminationReason": "NO_TOOL_CALL"},
            ignore_sim_mode=True,
        )
        assert draft_allow_res == {"decision": "allow"}, (
            f"Draft Review Mode with fresh preview HTML must allow even when master audio/video are older: {draft_allow_res}"
        )

        # Remove draft manifest so stale_proj remains stale for loop-guard checks below
        draft_manifest.unlink(missing_ok=True)

        # 5. Infinite-loop prevention checks (including Antigravity 2.31.x continuationActive)
        cont_active_res = evaluate_stop_guard(
            project_root=stale_proj,
            temp_scan_dir=leak_temp,
            stdin_payload={"continuationActive": True, "executionNum": 1, "terminationReason": "NO_TOOL_CALL"},
        )
        assert cont_active_res == {"decision": "allow"}, "continuationActive=True must bypass"

        loop_active_res = evaluate_stop_guard(
            project_root=stale_proj,
            temp_scan_dir=leak_temp,
            stdin_payload={"stop_hook_active": True},
        )
        assert loop_active_res == {"decision": "allow"}, "stop_hook_active=True must bypass"

        loop_camel_res = evaluate_stop_guard(
            project_root=stale_proj,
            temp_scan_dir=leak_temp,
            stdin_payload={"stopHookActive": True},
        )
        assert loop_camel_res == {"decision": "allow"}, "stopHookActive=True must bypass"

        max_exec_res = evaluate_stop_guard(
            project_root=stale_proj,
            temp_scan_dir=leak_temp,
            stdin_payload={"executionNum": 3, "terminationReason": "NO_TOOL_CALL"},
        )
        assert max_exec_res == {"decision": "allow"}, "executionNum>=3 must bypass"

        canceled_res = evaluate_stop_guard(
            project_root=stale_proj,
            temp_scan_dir=leak_temp,
            stdin_payload={"executionNum": 1, "terminationReason": "USER_CANCELED"},
        )
        assert canceled_res == {"decision": "allow"}, "USER_CANCELED must bypass"

        report = {
            "selfTestPassed": True,
            "casesVerified": [
                "clean_pass",
                "stale_cache_continue",
                "temp_leak_continue",
                "draft_review_mode_allow",
                "continuationActive_guard",
                "stop_hook_active_guard",
                "stopHookActive_camel_guard",
                "executionNum_bound_guard",
                "terminal_reason_guard",
            ],
            "sampleStaleOutput": stale_res,
            "sampleLeakOutput": leak_res,
        }
        sys.stdout.write(json.dumps(report, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 0
    finally:
        if stale_root is not None:
            shutil.rmtree(stale_root, ignore_errors=True)
        if leak_root is not None:
            shutil.rmtree(leak_root, ignore_errors=True)


def main() -> int:
    _configure_utf8_stdio()
    try:
        parser = argparse.ArgumentParser(description="NFL AI Antigravity Stop Cache & Temp-Leak Guard")
        parser.add_argument("--self-test", action="store_true", help="Run deterministic test suite inside D:\\NFL AI\\test_tmp")
        parser.add_argument("--simulate-stale", action="store_true", help="Simulate stale render cache inside D:\\NFL AI\\test_tmp")
        parser.add_argument("--simulate-leak", action="store_true", help="Simulate %LOCALAPPDATA%\\Temp leak inside D:\\NFL AI\\test_tmp")
        parser.add_argument("--project-root", type=str, default=None, help="Optional project root override for testing")
        parser.add_argument("--temp-dir", type=str, default=None, help="Optional temp directory override for testing")
        args, _ = parser.parse_known_args()

        test_tmp_root = _PROJECT_ROOT / "test_tmp"

        if args.self_test:
            return run_self_test(test_tmp_root)

        stdin_payload = _read_stdin_json()

        if args.simulate_stale:
            return run_simulate_stale(test_tmp_root, stdin_payload=stdin_payload)

        if args.simulate_leak:
            return run_simulate_leak(test_tmp_root, stdin_payload=stdin_payload)

        proj_root = Path(args.project_root).resolve() if args.project_root else _PROJECT_ROOT
        temp_dir = Path(args.temp_dir).resolve() if args.temp_dir else _DEFAULT_C_TEMP_DIR

        result = evaluate_stop_guard(
            project_root=proj_root,
            temp_scan_dir=temp_dir,
            stdin_payload=stdin_payload,
        )
        sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 0
    except Exception:
        # Never block agent termination on an unexpected internal exception
        sys.stdout.write(json.dumps({"decision": "allow"}) + "\n")
        sys.stdout.flush()
        return 0


if __name__ == "__main__":
    sys.exit(main())
