#!/usr/bin/env python3
"""Antigravity V6.2 PreToolUse lifecycle hook for the NFL AI Broadcast Engine.

Enforces two deterministic zero-VRAM safety shields in < 50ms conforming strictly
to `agy-customizations/docs/hooks.md` (`PreToolUse` contract, camelCase `toolCall`):

  1. Rule A — Anti-Blind-Render Hard Lock:
     Blocks `run_command` invocations of `run_nfl_video_producer.py` (unless one of
     `--help`, `-h`, `--dry-run`, `--draft-only`, or `--approved-master` is passed)
     or `ffmpeg` writing directly to `output/super_bowl_li_1hour_doc.mp4` /
     `output/*1hour*.mp4` whenever `cache/remotion_draft/draft_review_manifest.json`
     has `"awaiting_user_approval": true`.

  2. Rule B — 12-Gate YouTube Upload Shield:
     Blocks `call_mcp_tool` invocations of `yt_uploader_upload_videos`,
     `yt_uploader_run_workspace_batch`, or `yt_uploader_smart_auto_dispatch` unless
     `output/youtube_monetization_report.json` exists and passes all 12 YPP gates
     (`passed == true` / `overall_pass == true` and `passed_gates == 12`).

Maintains strict `D:\\` drive containment (`0` bytes written to `C:\\`).
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

# Redirect TMP/TEMP/TMPDIR to D:\ BEFORE any stdlib tempfile usage.
_SCRIPT_PATH = Path(__file__).resolve()
_PROJECT_ROOT = _SCRIPT_PATH.parents[2]
_IS_SELF_TEST = "--self-test" in sys.argv
_SAFE_TEMP_DIR = _PROJECT_ROOT / ("test_tmp" if _IS_SELF_TEST else os.path.join("cache", "temp"))
try:
    if _PROJECT_ROOT.exists():
        _SAFE_TEMP_DIR.mkdir(parents=True, exist_ok=True)
        for _var in ("TMP", "TEMP", "TMPDIR"):
            os.environ[_var] = str(_SAFE_TEMP_DIR)
except Exception:
    pass

import json
import re
import threading
from typing import Any, Dict, List, Optional

GUARD_MARKER = "[PRE_TOOL_RENDER_GUARD]"

BLIND_RENDER_DENY_REASON = (
    "[PRE_TOOL_RENDER_GUARD] Blocked blind full-video render while CapCut Draft Review Mode "
    "(awaiting_user_approval=true) is active. Update/review output/remotion_draft_preview.html "
    "first and wait for explicit user approval."
)

PROTECTED_YT_UPLOAD_TOOLS = frozenset(
    {
        "yt_uploader_upload_videos",
        "yt_uploader_run_workspace_batch",
        "yt_uploader_smart_auto_dispatch",
    }
)

REQUIRED_YPP_GATES = 12

_SAFE_PRODUCER_FLAGS_RE = re.compile(
    r"(?:^|[\s\"'=])(--help|-h|--dry-run|--draft-only|--approved-master)(?=$|[\s\"'])"
)
_STMT_SPLIT_RE = re.compile(r"\s*(?:;|&&|\|\||\r?\n)\s*")
_PIPE_SPLIT_RE = re.compile(r"\s*(?:;|&&|\|\||\|+|\r?\n)\s*")
_TOKEN_RE = re.compile(r'"[^"]*"|\'[^\']*\'|\S+')
_FFMPEG_BIN_RE = re.compile(r"(?:^|[\s\"'&/\\])ffmpeg(?:\.exe)?(?=$|[\s\"'])", re.IGNORECASE)
_MASTER_OUTPUT_TARGET_RE = re.compile(
    r"(?:^|/)output/(?:super_bowl_li_1hour_doc\.mp4|[^/]*1hour[^/]*\.mp4)$",
    re.IGNORECASE,
)
_PYTHON_PRODUCER_EXEC_RE = re.compile(
    r"(?:^|[\s\"'&/\\])(?:python(?:3|\d+(?:\.\d+)?)?|py|uv)(?:\.exe)?\b.*?\brun_nfl_video_producer(?:\.py)?\b",
    re.IGNORECASE,
)
_DIRECT_PRODUCER_EXEC_RE = re.compile(
    r"^\s*(?:&\s*)?[\"']?(?:[A-Za-z]:[/\\][^\"']*?|\.{0,2}[/\\])?run_nfl_video_producer\.py[\"']?(?=$|\s)",
    re.IGNORECASE,
)
_READONLY_COMPILE_RE = re.compile(
    r"(?:^|\s)-m\s+(?:py_compile|unittest|pytest|ast|tokenize)\b",
    re.IGNORECASE,
)


def _configure_utf8_stdio() -> None:
    """Ensure stdout/stderr emit clean UTF-8 on Windows consoles and pipes."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _read_stdin_json(timeout_sec: float = 0.04) -> Dict[str, Any]:
    """Read camelCase hook JSON payload from stdin without blocking interactive shells."""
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


def _command_invokes_blind_producer(cmd_line: str) -> bool:
    """Return True if CommandLine runs `run_nfl_video_producer.py` without an exempt flag."""
    if "run_nfl_video_producer" not in cmd_line.lower():
        return False
    if _SAFE_PRODUCER_FLAGS_RE.search(cmd_line):
        return False

    for stmt in _STMT_SPLIT_RE.split(cmd_line):
        stmt_stripped = stmt.strip()
        if not stmt_stripped or "run_nfl_video_producer" not in stmt_stripped.lower():
            continue
        if _READONLY_COMPILE_RE.search(stmt_stripped):
            continue
        if _SAFE_PRODUCER_FLAGS_RE.search(stmt_stripped):
            continue
        if _PYTHON_PRODUCER_EXEC_RE.search(stmt_stripped) or _DIRECT_PRODUCER_EXEC_RE.search(stmt_stripped):
            return True
    return False


def _command_invokes_ffmpeg_master_write(cmd_line: str) -> bool:
    """Return True if CommandLine invokes `ffmpeg` writing directly to 1-hour master MP4."""
    lower_cmd = cmd_line.lower()
    if "ffmpeg" not in lower_cmd:
        return False
    if "super_bowl_li_1hour_doc.mp4" not in lower_cmd and "1hour" not in lower_cmd:
        return False

    for stmt in _PIPE_SPLIT_RE.split(cmd_line):
        stmt_stripped = stmt.strip()
        if not stmt_stripped or not _FFMPEG_BIN_RE.search(stmt_stripped):
            continue
        raw_tokens = _TOKEN_RE.findall(stmt_stripped)
        cleaned: List[str] = [tok.strip("\"'").replace("\\", "/") for tok in raw_tokens]
        for idx, norm_tok in enumerate(cleaned):
            if _MASTER_OUTPUT_TARGET_RE.search(norm_tok):
                prev_tok = cleaned[idx - 1].lower() if idx > 0 else ""
                # `-i <file>` is an FFmpeg read input (e.g., loudness/QC probe), not an output write.
                if prev_tok != "-i":
                    return True
    return False


def _is_draft_approval_locked(project_root: Path) -> bool:
    """Return True when `cache/remotion_draft/draft_review_manifest.json` has awaiting_user_approval=true."""
    manifest_path = project_root / "cache" / "remotion_draft" / "draft_review_manifest.json"
    try:
        if not manifest_path.is_file():
            return False
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("awaiting_user_approval") is True
    except Exception:
        return False


def _extract_mcp_upload_tool_name(tool_name: str, tool_args: Dict[str, Any]) -> Optional[str]:
    """Return canonical protected YouTube MCP tool name if invoked, else None."""
    candidates: List[str] = []
    if tool_name.lower() == "call_mcp_tool":
        for key in ("ToolName", "toolName", "tool_name", "name"):
            val = tool_args.get(key)
            if isinstance(val, str) and val.strip():
                candidates.append(val.strip())
    elif tool_name:
        candidates.append(tool_name.strip())

    for raw_name in candidates:
        if raw_name in PROTECTED_YT_UPLOAD_TOOLS:
            return raw_name
        for protected in PROTECTED_YT_UPLOAD_TOOLS:
            if raw_name.endswith(f"_{protected}"):
                return protected
    return None


def _verify_ypp_12_gate_report(project_root: Path, mcp_tool_name: str) -> Optional[str]:
    """Return None if `output/youtube_monetization_report.json` passes 12/12 gates, else deny reason."""
    report_path = project_root / "output" / "youtube_monetization_report.json"
    if not report_path.is_file():
        return (
            f"{GUARD_MARKER} Blocked YouTube upload (`{mcp_tool_name}`): missing "
            "`output/youtube_monetization_report.json`. Run `python tools/audit_youtube_monetization.py` "
            "and verify 12/12 YPP gates pass before uploading."
        )

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return (
            f"{GUARD_MARKER} Blocked YouTube upload (`{mcp_tool_name}`): unreadable JSON in "
            f"`output/youtube_monetization_report.json` ({type(exc).__name__})."
        )

    if not isinstance(report, dict):
        return (
            f"{GUARD_MARKER} Blocked YouTube upload (`{mcp_tool_name}`): invalid root structure in "
            "`output/youtube_monetization_report.json`."
        )

    has_overall_flag = ("passed" in report) or ("overall_pass" in report)
    overall_bool_ok = (
        has_overall_flag
        and (report.get("passed", True) is True)
        and (report.get("overall_pass", True) is True)
    )
    overall_status_ok = (
        "overall_status" not in report or str(report.get("overall_status")).upper() == "PASS"
    )
    failed_gates_ok = ("failed_gates" not in report) or (report.get("failed_gates") == 0)
    passed_gates = report.get("passed_gates")
    total_gates_ok = ("total_gates" not in report) or (report.get("total_gates") == REQUIRED_YPP_GATES)

    gates_dict = report.get("gates")
    gates_entries_ok = True
    failed_gate_ids: List[str] = []
    if isinstance(gates_dict, dict) and len(gates_dict) > 0:
        if len(gates_dict) != REQUIRED_YPP_GATES:
            gates_entries_ok = False
        for gate_id, gate_obj in gates_dict.items():
            if not isinstance(gate_obj, dict) or gate_obj.get("passed") is not True:
                gates_entries_ok = False
                failed_gate_ids.append(str(gate_id))

    if (
        overall_bool_ok
        and overall_status_ok
        and failed_gates_ok
        and passed_gates == REQUIRED_YPP_GATES
        and total_gates_ok
        and gates_entries_ok
    ):
        return None

    detail = f"passed_gates={passed_gates}/{REQUIRED_YPP_GATES}"
    if failed_gate_ids:
        detail += f", failed={failed_gate_ids[:4]}"
    return (
        f"{GUARD_MARKER} Blocked YouTube upload (`{mcp_tool_name}`): "
        f"`output/youtube_monetization_report.json` has not passed all 12 YPP gates ({detail}). "
        "Resolve failing monetization gates and re-run `python tools/audit_youtube_monetization.py`."
    )


def evaluate_pre_tool_guard(
    stdin_payload: Optional[Dict[str, Any]] = None,
    project_root: Path = _PROJECT_ROOT,
) -> Dict[str, Any]:
    """Evaluate PreToolUse Rules A & B and return exact `hooks.md` JSON decision."""
    payload = stdin_payload or {}
    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, dict):
        return {"decision": "allow"}

    tool_name = str(tool_call.get("name") or "").strip()
    tool_args = tool_call.get("args")
    if not isinstance(tool_args, dict):
        tool_args = {}

    # Rule A: Anti-Blind-Render Hard Lock
    if tool_name == "run_command":
        cmd_line = str(
            tool_args.get("CommandLine")
            or tool_args.get("commandLine")
            or tool_args.get("command")
            or ""
        )
        if cmd_line and (
            _command_invokes_blind_producer(cmd_line)
            or _command_invokes_ffmpeg_master_write(cmd_line)
        ):
            if _is_draft_approval_locked(project_root):
                return {
                    "decision": "deny",
                    "reason": BLIND_RENDER_DENY_REASON,
                }
        return {"decision": "allow"}

    # Rule B: 12-Gate YouTube Upload Shield
    mcp_upload_tool = _extract_mcp_upload_tool_name(tool_name, tool_args)
    if mcp_upload_tool is not None:
        deny_reason = _verify_ypp_12_gate_report(project_root, mcp_upload_tool)
        if deny_reason is not None:
            return {
                "decision": "deny",
                "reason": deny_reason,
            }
        return {"decision": "allow"}

    return {"decision": "allow"}


def run_self_test(base_tmp: Path) -> int:
    """Deterministic self-test covering all Rule A & Rule B allow/deny transitions in <50ms."""
    import shutil
    import tempfile
    import time
    import uuid

    base_tmp.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(base_tmp)
    sim_root = base_tmp / f"pre_tool_guard_selftest_{uuid.uuid4().hex[:8]}"

    try:
        (sim_root / "cache" / "remotion_draft").mkdir(parents=True, exist_ok=True)
        (sim_root / "output").mkdir(parents=True, exist_ok=True)
        manifest_path = sim_root / "cache" / "remotion_draft" / "draft_review_manifest.json"
        ypp_path = sim_root / "output" / "youtube_monetization_report.json"

        # Lock Draft Gate (`awaiting_user_approval: true`)
        manifest_path.write_text(json.dumps({"awaiting_user_approval": True}), encoding="utf-8")

        t0 = time.perf_counter()

        # 1. Blind run_nfl_video_producer.py -> DENY
        res_blind = evaluate_pre_tool_guard(
            {
                "hookEventName": "PreToolUse",
                "toolCall": {
                    "id": "t1",
                    "name": "run_command",
                    "args": {"CommandLine": "python run_nfl_video_producer.py --clean --force-render"},
                },
            },
            project_root=sim_root,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res_blind == {"decision": "deny", "reason": BLIND_RENDER_DENY_REASON}, res_blind
        assert elapsed_ms < 50.0, f"Single guard evaluation exceeded 50ms: {elapsed_ms:.2f}ms"

        # 2. Exempt producer flags (--help, -h, --dry-run, --draft-only, --approved-master) -> ALLOW
        for safe_flag in ("--help", "-h", "--dry-run", "--draft-only", "--approved-master"):
            res_safe = evaluate_pre_tool_guard(
                {
                    "toolCall": {
                        "name": "run_command",
                        "args": {"CommandLine": f"python run_nfl_video_producer.py {safe_flag}"},
                    }
                },
                project_root=sim_root,
            )
            assert res_safe == {"decision": "allow"}, f"Flag {safe_flag} should allow, got {res_safe}"

        # 3. Direct ffmpeg write to 1-hour master -> DENY; read-only `-i` probe -> ALLOW
        res_ffmpeg_deny = evaluate_pre_tool_guard(
            {
                "toolCall": {
                    "name": "run_command",
                    "args": {
                        "CommandLine": 'ffmpeg -y -f concat -safe 0 -i list.txt -c copy "D:\\NFL AI\\output\\super_bowl_li_1hour_doc.mp4"'
                    },
                }
            },
            project_root=sim_root,
        )
        assert res_ffmpeg_deny == {"decision": "deny", "reason": BLIND_RENDER_DENY_REASON}, res_ffmpeg_deny

        res_ffmpeg_wildcard = evaluate_pre_tool_guard(
            {
                "toolCall": {
                    "name": "run_command",
                    "args": {"CommandLine": "ffmpeg -y -i clip.mp4 output/remaster_1hour_v62.mp4"},
                }
            },
            project_root=sim_root,
        )
        assert res_ffmpeg_wildcard == {"decision": "deny", "reason": BLIND_RENDER_DENY_REASON}, res_ffmpeg_wildcard

        res_ffmpeg_probe = evaluate_pre_tool_guard(
            {
                "toolCall": {
                    "name": "run_command",
                    "args": {"CommandLine": "ffmpeg -i output/super_bowl_li_1hour_doc.mp4 -af ebur128 -f null -"},
                }
            },
            project_root=sim_root,
        )
        assert res_ffmpeg_probe == {"decision": "allow"}, f"Read-only ffmpeg -i probe must allow: {res_ffmpeg_probe}"

        # 4. Unlock Draft Gate (`awaiting_user_approval: false`) -> blind producer ALLOW
        manifest_path.write_text(json.dumps({"awaiting_user_approval": False}), encoding="utf-8")
        res_unlocked = evaluate_pre_tool_guard(
            {
                "toolCall": {
                    "name": "run_command",
                    "args": {"CommandLine": "python run_nfl_video_producer.py --clean --force-render"},
                }
            },
            project_root=sim_root,
        )
        assert res_unlocked == {"decision": "allow"}, f"Unlocked draft gate should allow: {res_unlocked}"

        # 5. Rule B: Missing YPP report -> DENY for all 3 upload tools
        for yt_tool in sorted(PROTECTED_YT_UPLOAD_TOOLS):
            res_missing_ypp = evaluate_pre_tool_guard(
                {
                    "toolCall": {
                        "name": "call_mcp_tool",
                        "args": {"ServerName": "yt-uploader", "ToolName": yt_tool, "ToolArgs": {}},
                    }
                },
                project_root=sim_root,
            )
            assert res_missing_ypp.get("decision") == "deny", f"Missing YPP must deny {yt_tool}: {res_missing_ypp}"

        # 6. Rule B: Failing YPP report (11/12 gates) -> DENY
        ypp_path.write_text(
            json.dumps(
                {
                    "passed": False,
                    "overall_status": "FAIL",
                    "total_gates": 12,
                    "passed_gates": 11,
                    "failed_gates": 1,
                }
            ),
            encoding="utf-8",
        )
        res_fail_ypp = evaluate_pre_tool_guard(
            {
                "toolCall": {
                    "name": "call_mcp_tool",
                    "args": {"ToolName": "yt_uploader_upload_videos"},
                }
            },
            project_root=sim_root,
        )
        assert res_fail_ypp.get("decision") == "deny", f"11/12 YPP report must deny: {res_fail_ypp}"

        # 7. Rule B: Passing 12/12 YPP report matching real schema -> ALLOW
        gates_payload = {
            f"gate_{i:02d}": {"gate_number": i, "passed": True, "status": "PASS"}
            for i in range(1, 13)
        }
        ypp_path.write_text(
            json.dumps(
                {
                    "passed": True,
                    "overall_status": "PASS",
                    "total_gates": 12,
                    "passed_gates": 12,
                    "failed_gates": 0,
                    "gates": gates_payload,
                }
            ),
            encoding="utf-8",
        )
        for yt_tool in sorted(PROTECTED_YT_UPLOAD_TOOLS):
            res_pass_ypp = evaluate_pre_tool_guard(
                {
                    "toolCall": {
                        "name": "call_mcp_tool",
                        "args": {"ToolName": yt_tool},
                    }
                },
                project_root=sim_root,
            )
            assert res_pass_ypp == {"decision": "allow"}, f"12/12 YPP report must allow {yt_tool}: {res_pass_ypp}"

        # 8. Non-upload MCP tool -> ALLOW even without YPP report
        ypp_path.unlink(missing_ok=True)
        res_other_mcp = evaluate_pre_tool_guard(
            {
                "toolCall": {
                    "name": "call_mcp_tool",
                    "args": {"ToolName": "yt_uploader_list_channels"},
                }
            },
            project_root=sim_root,
        )
        assert res_other_mcp == {"decision": "allow"}, res_other_mcp

        report_out = {
            "selfTestPassed": True,
            "singleEvalMs": round(elapsed_ms, 3),
            "tempRedirectedTo": os.environ.get("TEMP"),
            "casesVerified": [
                "blind_producer_deny_when_draft_locked",
                "exempt_producer_flags_allow",
                "ffmpeg_master_write_deny_and_probe_allow",
                "unlocked_draft_gate_allow",
                "yt_upload_missing_report_deny",
                "yt_upload_11_of_12_deny",
                "yt_upload_12_of_12_allow",
                "non_upload_mcp_allow",
            ],
        }
        sys.stdout.write(json.dumps(report_out, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 0
    finally:
        shutil.rmtree(sim_root, ignore_errors=True)


def main() -> int:
    _configure_utf8_stdio()
    try:
        if len(sys.argv) > 1:
            import argparse

            parser = argparse.ArgumentParser(description="NFL AI V6.2 PreToolUse Render & YPP Upload Guard")
            parser.add_argument("--self-test", action="store_true", help="Run deterministic allow/deny self-test")
            parser.add_argument("--project-root", type=str, default=None, help="Optional project root override")
            args, _ = parser.parse_known_args()

            if args.self_test:
                return run_self_test(_PROJECT_ROOT / "test_tmp")

            proj_root = Path(args.project_root).resolve() if args.project_root else _PROJECT_ROOT
        else:
            proj_root = _PROJECT_ROOT

        stdin_payload = _read_stdin_json()
        result = evaluate_pre_tool_guard(stdin_payload=stdin_payload, project_root=proj_root)
        sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 0
    except Exception:
        # Fail-open only on unexpected internal script errors so unrelated dev tools never brick
        sys.stdout.write(json.dumps({"decision": "allow"}) + "\n")
        sys.stdout.flush()
        return 0


if __name__ == "__main__":
    sys.exit(main())
