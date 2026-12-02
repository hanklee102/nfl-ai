#!/usr/bin/env python3
"""Antigravity V6.2 PreInvocation lifecycle hook for the NFL AI Broadcast Engine.

Performs a fast (<2s), zero-CUDA-VRAM pre-flight telemetry check before each model
invocation and emits an Antigravity `PreInvocation` JSON payload conforming to
`agy-customizations/docs/hooks.md`:
  - `injectSteps[0].systemMessage.systemMessage = ""` (0 permanent model tokens)
  - `injectSteps[0].systemMessage.metadata.user_markdown` (inline V6.2 UI telemetry table:
    CapCut Draft Gate `LOCKED (awaiting_user_approval=true)` vs `UNLOCKED`, V6 `16/16`
    Arsenal, `RTX 3050` VRAM, `D:\\` free GB, and `cache/video_chunks/`)
  - `injectSteps[1].ephemeralMessage` (D:\\ containment + Draft Gate + anti-spoiler guardrails)
  - `terminationBehavior = ""`
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

# Enforce strict D:\ drive containment BEFORE importing tempfile or spawning children.
_SCRIPT_PATH = Path(__file__).resolve()
_PROJECT_ROOT = _SCRIPT_PATH.parents[2]
_USE_TEST_TMP = "--self-test" in sys.argv
_SAFE_TEMP_DIR = _PROJECT_ROOT / ("test_tmp" if _USE_TEST_TMP else os.path.join("cache", "temp"))
try:
    if _PROJECT_ROOT.exists():
        _SAFE_TEMP_DIR.mkdir(parents=True, exist_ok=True)
        for _var in ("TMP", "TEMP", "TMPDIR"):
            os.environ[_var] = str(_SAFE_TEMP_DIR)
except Exception:
    pass

import argparse
from datetime import datetime, timezone
import json
import platform
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, Tuple

EXPECTED_CHAPTER_CHUNKS = 13
EXPECTED_ARSENAL_TOOLS = 16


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


def _probe_win32_gpu_fallback() -> str:
    """Zero-VRAM Win32 registry fallback when nvidia-smi is unavailable."""
    if platform.system() != "Windows":
        return "GPU (nvidia-smi unavailable)"
    try:
        import winreg

        class_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_key) as root_key:
            idx = 0
            while idx < 8:
                sub_name = f"{idx:04d}"
                try:
                    with winreg.OpenKey(root_key, sub_name) as sub_key:
                        desc, _ = winreg.QueryValueEx(sub_key, "DriverDesc")
                        if desc and "NVIDIA" in str(desc).upper():
                            return str(desc).strip()
                except OSError:
                    pass
                idx += 1
    except Exception:
        pass
    return "NVIDIA RTX 3050 (fallback)"


def probe_gpu_vram(timeout_sec: float = 1.5) -> Dict[str, Any]:
    """Query GPU name, free VRAM, and total VRAM via nvidia-smi using 0 MB CUDA VRAM."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if platform.system() == "Windows" else 0

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            creationflags=creationflags,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 3:
                gpu_name = parts[0]
                free_mib = float(parts[1])
                total_mib = float(parts[2])
                free_gb = round(free_mib / 1024.0, 2)
                total_gb = round(total_mib / 1024.0, 2)
                status = "OK" if free_mib >= 4096 else ("WARN" if free_mib >= 2048 else "LOW")
                return {
                    "available": True,
                    "name": gpu_name,
                    "free_mib": int(round(free_mib)),
                    "total_mib": int(round(total_mib)),
                    "free_gb": free_gb,
                    "total_gb": total_gb,
                    "status": status,
                    "summary": (
                        f"`{gpu_name}`: **{free_gb:.2f} / {total_gb:.2f} GB** free "
                        f"(`{int(round(free_mib)):,} / {int(round(total_mib)):,} MiB`)"
                    ),
                }
    except Exception:
        pass

    fallback_name = _probe_win32_gpu_fallback()
    return {
        "available": False,
        "name": fallback_name,
        "free_mib": 0,
        "total_mib": 0,
        "free_gb": 0.0,
        "total_gb": 0.0,
        "status": "FALLBACK",
        "summary": f"`{fallback_name}` (nvidia-smi unavailable; 0 MB CUDA probed)",
    }


def probe_d_drive_space(drive_root: str = "D:\\") -> Dict[str, Any]:
    """Query free and total capacity on D:\\ drive."""
    target = drive_root if Path(drive_root).exists() else str(_PROJECT_ROOT)
    try:
        usage = shutil.disk_usage(target)
        free_gb = round(usage.free / (1024**3), 2)
        total_gb = round(usage.total / (1024**3), 2)
        pct_free = round((usage.free / usage.total) * 100.0, 1) if usage.total > 0 else 0.0
        status = "OK" if free_gb >= 50.0 else ("WARN" if free_gb >= 40.0 else "LOW")
        return {
            "drive": drive_root,
            "free_gb": free_gb,
            "total_gb": total_gb,
            "percent_free": pct_free,
            "status": status,
            "summary": f"**{free_gb:.2f} GB** free / `{total_gb:.2f} GB` (`{pct_free:.1f}%` free)",
        }
    except Exception as exc:
        return {
            "drive": drive_root,
            "free_gb": 0.0,
            "total_gb": 0.0,
            "percent_free": 0.0,
            "status": "UNAVAILABLE",
            "summary": f"Unavailable (`{exc}`)",
        }


def _format_age(mtime_epoch: float) -> str:
    """Format file age concisely relative to current wall-clock time."""
    delta_sec = max(0.0, time.time() - mtime_epoch)
    if delta_sec < 60:
        return f"{int(delta_sec)}s ago"
    if delta_sec < 3600:
        return f"{delta_sec / 60.0:.1f}m ago"
    if delta_sec < 86400:
        return f"{delta_sec / 3600.0:.1f}h ago"
    return f"{delta_sec / 86400.0:.1f}d ago"


def probe_video_chunks_cache(project_root: Path = _PROJECT_ROOT) -> Dict[str, Any]:
    """Inspect D:\\NFL AI\\cache\\video_chunks\\ chapter chunks and master ducked audio."""
    chunks_dir = project_root / "cache" / "video_chunks"
    audio_file = chunks_dir / "audio" / "master_audio_ducked.mp3"

    chapter_chunks_ready = 0
    total_mp4_files = 0

    try:
        if chunks_dir.is_dir():
            for entry in os.scandir(chunks_dir):
                if entry.is_file() and entry.name.lower().endswith(".mp4"):
                    total_mp4_files += 1
            for ch_idx in range(1, EXPECTED_CHAPTER_CHUNKS + 1):
                ch_path = chunks_dir / f"chunk_ch{ch_idx:02d}.mp4"
                if ch_path.is_file() and ch_path.stat().st_size > 0:
                    chapter_chunks_ready += 1
    except Exception:
        pass

    audio_present = False
    audio_desc = "Missing"
    try:
        if audio_file.is_file():
            st = audio_file.stat()
            if st.st_size > 0:
                audio_present = True
                size_mb = st.st_size / (1024**2)
                mtime_iso = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                audio_desc = f"Present (`{size_mb:.1f} MB`, `{_format_age(st.st_mtime)}`, `{mtime_iso}`)"
            else:
                audio_desc = "Empty (`0 B`)"
    except Exception:
        audio_desc = "Unreadable"

    if chapter_chunks_ready == EXPECTED_CHAPTER_CHUNKS and audio_present:
        status = "READY"
    elif chapter_chunks_ready > 0 or audio_present:
        status = "PARTIAL"
    else:
        status = "EMPTY"

    summary = (
        f"**{chapter_chunks_ready}/{EXPECTED_CHAPTER_CHUNKS}** chapters "
        f"(`{total_mp4_files}` `.mp4` total) · `master_audio_ducked.mp3`: {audio_desc}"
    )
    return {
        "chapter_chunks_ready": chapter_chunks_ready,
        "expected_chapters": EXPECTED_CHAPTER_CHUNKS,
        "total_mp4_files": total_mp4_files,
        "master_audio_present": audio_present,
        "master_audio_desc": audio_desc,
        "status": status,
        "summary": summary,
    }


def probe_capcut_draft_gate(project_root: Path = _PROJECT_ROOT) -> Dict[str, Any]:
    """Inspect CapCut Draft Review Gate (`cache/remotion_draft/draft_review_manifest.json`)."""
    manifest_path = project_root / "cache" / "remotion_draft" / "draft_review_manifest.json"
    preview_path = project_root / "output" / "remotion_draft_preview.html"

    preview_ready = False
    preview_desc = "preview HTML missing"
    try:
        if preview_path.is_file() and preview_path.stat().st_size > 0:
            st = preview_path.stat()
            preview_ready = True
            size_mb = st.st_size / (1024**2)
            preview_desc = f"`output/remotion_draft_preview.html` ready (`{size_mb:.1f} MB`, `{_format_age(st.st_mtime)}`)"
    except Exception:
        pass

    try:
        if manifest_path.is_file():
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("awaiting_user_approval") is True:
                return {
                    "locked": True,
                    "awaiting_user_approval": True,
                    "preview_ready": preview_ready,
                    "gate_label": "LOCKED (awaiting_user_approval=true)",
                    "status": "LOCKED",
                    "summary": f"**LOCKED (awaiting_user_approval=true)** · {preview_desc}",
                }
            return {
                "locked": False,
                "awaiting_user_approval": False,
                "preview_ready": preview_ready,
                "gate_label": "UNLOCKED",
                "status": "UNLOCKED",
                "summary": f"**UNLOCKED** (`awaiting_user_approval=false`) · {preview_desc}",
            }
    except Exception:
        pass

    return {
        "locked": False,
        "awaiting_user_approval": False,
        "preview_ready": preview_ready,
        "gate_label": "UNLOCKED",
        "status": "UNLOCKED",
        "summary": f"**UNLOCKED** (no active draft lock) · {preview_desc}",
    }


def probe_v6_arsenal(project_root: Path = _PROJECT_ROOT) -> Dict[str, Any]:
    """Inspect V6 `16/16` GitHub Arsenal manifest on D:\\ using 0 MB CUDA VRAM."""
    manifest_path = project_root / "tools" / "vendor" / "arsenal_manifest.json"
    try:
        if manifest_path.is_file():
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                pkgs = data.get("packages")
                pkg_list = pkgs if isinstance(pkgs, list) else []
                verified_count = sum(
                    1
                    for entry in pkg_list
                    if isinstance(entry, dict)
                    and entry.get("status") == "PASS"
                    and entry.get("verified_on_d_drive") is True
                )
                target_count = int(data.get("arsenal_count") or EXPECTED_ARSENAL_TOOLS)
                c_clean = bool(
                    (data.get("containment_audit") or {}).get("c_drive_clean", True)
                )
                status = (
                    "READY"
                    if (verified_count >= EXPECTED_ARSENAL_TOOLS and c_clean)
                    else ("PARTIAL" if verified_count > 0 else "EMPTY")
                )
                c_note = "`0 B` on `C:\\`" if c_clean else "check C:\\ containment"
                return {
                    "verified_count": verified_count,
                    "expected_count": target_count,
                    "c_drive_clean": c_clean,
                    "status": status,
                    "summary": f"**{verified_count}/{target_count}** SOTA tools verified on `D:\\` ({c_note})",
                }
    except Exception:
        pass

    return {
        "verified_count": 0,
        "expected_count": EXPECTED_ARSENAL_TOOLS,
        "c_drive_clean": True,
        "status": "MISSING",
        "summary": f"**0/{EXPECTED_ARSENAL_TOOLS}** (`tools/vendor/arsenal_manifest.json` missing)",
    }


def build_pre_invocation_payload(project_root: Path = _PROJECT_ROOT) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Construct the exact Antigravity V6.2 PreInvocation JSON output and raw diagnostics."""
    draft_gate = probe_capcut_draft_gate(project_root=project_root)
    arsenal = probe_v6_arsenal(project_root=project_root)
    gpu = probe_gpu_vram()
    disk = probe_d_drive_space("D:\\")
    cache = probe_video_chunks_cache(project_root=project_root)

    user_markdown = "\n".join(
        [
            "| NFL AI V6.2 Subsystem | Telemetry | Status |",
            "| :--- | :--- | :---: |",
            f"| **CapCut Draft Gate** | {draft_gate['summary']} | `{draft_gate['status']}` |",
            f"| **V6 Arsenal (`16/16`)** | {arsenal['summary']} | `{arsenal['status']}` |",
            f"| **GPU VRAM (RTX 3050)** | {gpu['summary']} | `{gpu['status']}` |",
            f"| **Primary Drive (`D:\\`)** | {disk['summary']} | `{disk['status']}` |",
            f"| **Render Cache (`cache/video_chunks/`)** | {cache['summary']} | `{cache['status']}` |",
        ]
    )

    ephemeral_reminder = (
        "[NFL AI V6.2 Pre-Flight Guardrails] "
        "(1) STRICT D:\\ DRIVE CONTAINMENT: Force TMP, TEMP, TMPDIR, HF_HOME, TORCH_HOME, and "
        "EASYOCR_MODULE_PATH to D:\\NFL AI\\cache\\ or D:\\NFL AI\\test_tmp\\ — leak 0 bytes to "
        "C:\\ (%LOCALAPPDATA%\\Temp). "
        "(2) CAPCUT DRAFT GATE: Respect PreToolUse anti-blind-render lock while "
        "awaiting_user_approval=true in cache/remotion_draft/draft_review_manifest.json; "
        "update output/remotion_draft_preview.html before any approved master render. "
        "(3) ANTI-SPOILER PROGRESSIVE TELEMETRY: Strictly enforce 3-tier narrative progression "
        "(pre_game -> in_game -> post_game); never spoil the final 28-3 comeback outcome, "
        "34-28 OT final score, or Tom Brady's 466-yard post-game records during pre_game or early in_game scenes."
    )

    payload: Dict[str, Any] = {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": "",
                    "metadata": {
                        "user_markdown": user_markdown,
                    },
                }
            },
            {
                "ephemeralMessage": ephemeral_reminder,
            },
        ],
        "terminationBehavior": "",
    }
    diagnostics = {
        "version": "6.2",
        "draft_gate": draft_gate,
        "arsenal": arsenal,
        "gpu": gpu,
        "disk": disk,
        "cache": cache,
    }
    return payload, diagnostics


def _fallback_payload(error_note: str) -> Dict[str, Any]:
    """Guaranteed valid PreInvocation JSON even if an unexpected OS error occurs."""
    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": "",
                    "metadata": {
                        "user_markdown": (
                            "| NFL AI V6.2 Subsystem | Telemetry | Status |\n"
                            "| :--- | :--- | :---: |\n"
                            f"| **Pre-Invocation Guard** | Graceful fallback (`{error_note}`) | `FALLBACK` |"
                        ),
                    },
                }
            },
            {
                "ephemeralMessage": (
                    "[NFL AI V6.2 Pre-Flight Guardrails] Maintain Strict D:\\ Drive Containment "
                    "(D:\\NFL AI\\cache\\, D:\\NFL AI\\test_tmp\\, 0 bytes on C:\\), respect CapCut Draft Gate "
                    "(awaiting_user_approval), and enforce Anti-Spoiler Progressive Telemetry "
                    "(pre_game/in_game/post_game — never spoil final 28-3 or 466-yd records early)."
                ),
            },
        ],
        "terminationBehavior": "",
    }


def run_self_test() -> int:
    """Deterministic self-test verifying runtime (<2s) and exact V6.2 hooks.md schema."""
    t0 = time.perf_counter()
    payload, diag = build_pre_invocation_payload(_PROJECT_ROOT)
    elapsed = time.perf_counter() - t0

    steps = payload.get("injectSteps", [])
    assert isinstance(steps, list) and len(steps) == 2, "injectSteps must contain 2 step entries"
    sys_step = steps[0].get("systemMessage", {})
    assert sys_step.get("systemMessage") == "", "systemMessage text must be empty (0 permanent model tokens)"
    md = sys_step.get("metadata", {}).get("user_markdown", "")
    assert "NFL AI V6.2 Subsystem" in md, "user_markdown missing V6.2 table header"
    assert "CapCut Draft Gate" in md and ("LOCKED (awaiting_user_approval=true)" in md or "UNLOCKED" in md), (
        "user_markdown missing CapCut Draft Gate status"
    )
    assert "16/16" in md and "RTX 3050" in md and "D:\\" in md and "cache/video_chunks/" in md, (
        "user_markdown table missing required V6.2 rows"
    )
    eph = steps[1].get("ephemeralMessage", "")
    assert "D:\\" in eph and "pre_game" in eph and "28-3" in eph and "466" in eph, "ephemeralMessage incomplete"
    assert payload.get("terminationBehavior") == "", "terminationBehavior must be empty string"
    assert elapsed < 2.0, f"PreInvocation guard exceeded 2.0s budget: {elapsed:.3f}s"

    report = {
        "selfTestPassed": True,
        "elapsedSeconds": round(elapsed, 4),
        "diagnostics": diag,
        "hookOutput": payload,
    }
    sys.stdout.write(json.dumps(report, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


def main() -> int:
    _configure_utf8_stdio()
    try:
        parser = argparse.ArgumentParser(description="NFL AI Antigravity PreInvocation Guard")
        parser.add_argument("--self-test", action="store_true", help="Run deterministic schema & latency self-test")
        args, _ = parser.parse_known_args()

        if args.self_test:
            return run_self_test()

        _ = _read_stdin_json()
        payload, _ = build_pre_invocation_payload(_PROJECT_ROOT)
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps(_fallback_payload(type(exc).__name__), ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 0


if __name__ == "__main__":
    sys.exit(main())
