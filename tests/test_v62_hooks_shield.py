"""V6.2 Antigravity Hooks Shield, PreToolUse Lock & Skills Manifest Test Suite.

Covers:
  1. `.agents/hooks.json` conformance to `agy-customizations/docs/hooks.md`
     (grouped `PreToolUse` `matcher` + `hooks` schema, flat `PreInvocation` & `Stop`).
  2. `.agents/skills.json` conformance to `agy-customizations/docs/json_configs.md`
     (clean registration of essential local/plugin skill dirs without global `exclude` bloat).
  3. `.agents/scripts/stop_cache_guard.py` V6.2 upgrades (`continuationActive` boolean,
     V6 audio/video pipeline scripts, CapCut Draft Review Mode bypass checked BEFORE
     flagging `master_audio_ducked.mp3` or `output/*.mp4`, `--self-test`, `--simulate-stale`,
     `--simulate-leak`).
  4. `.agents/scripts/pre_tool_render_guard.py` Rule A (Anti-Blind-Render Hard Lock) &
     Rule B (12-Gate YouTube Upload Shield) across live + sandbox + subprocess stdin pipes.
  5. `.agents/scripts/pre_invocation_guard.py` V6.2 telemetry table (`LOCKED` vs `UNLOCKED`
     Draft Gate, `16/16` Arsenal, `RTX 3050` VRAM, `D:\\` free GB, `0` permanent model tokens).
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import unittest
import uuid
from typing import Any

# Strict D:\ containment BEFORE importing any project/hook modules
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_TMP_ROOT = PROJECT_ROOT / "test_tmp"
TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)
for _env_key in ("TEMP", "TMP", "TMPDIR"):
    os.environ[_env_key] = str(TEST_TMP_ROOT)

AGENTS_DIR = PROJECT_ROOT / ".agents"
HOOKS_JSON_PATH = AGENTS_DIR / "hooks.json"
SKILLS_JSON_PATH = AGENTS_DIR / "skills.json"
SCRIPTS_DIR = AGENTS_DIR / "scripts"


def _load_hook_module(module_name: str, script_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(script_path))
    assert spec is not None and spec.loader is not None, f"Cannot load {script_path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


stop_guard = _load_hook_module("v62_stop_cache_guard", SCRIPTS_DIR / "stop_cache_guard.py")
pre_tool_guard = _load_hook_module("v62_pre_tool_render_guard", SCRIPTS_DIR / "pre_tool_render_guard.py")
pre_inv_guard = _load_hook_module("v62_pre_invocation_guard", SCRIPTS_DIR / "pre_invocation_guard.py")


class TestV62HooksAndSkillsJson(unittest.TestCase):
    """Validate `.agents/hooks.json` and `.agents/skills.json` against Antigravity docs."""

    def test_hooks_json_grouped_pre_tool_use_and_flat_lifecycle_schema(self) -> None:
        self.assertTrue(HOOKS_JSON_PATH.is_file(), "Missing .agents/hooks.json")
        hooks_cfg = json.loads(HOOKS_JSON_PATH.read_text(encoding="utf-8"))
        self.assertIsInstance(hooks_cfg, dict)

        for required_hook in (
            "nfl-pre-invocation-guard",
            "nfl-pre-tool-render-guard",
            "nfl-stop-cache-guard",
        ):
            self.assertIn(required_hook, hooks_cfg)
            self.assertIs(hooks_cfg[required_hook].get("enabled"), True)

        # PreToolUse MUST use grouped [{"matcher": "...", "hooks": [...]}] schema
        pre_tool_groups = hooks_cfg["nfl-pre-tool-render-guard"].get("PreToolUse")
        self.assertIsInstance(pre_tool_groups, list)
        self.assertEqual(len(pre_tool_groups), 1)
        group = pre_tool_groups[0]
        self.assertEqual(group.get("matcher"), "run_command|call_mcp_tool")

        matcher_re = re.compile(f"^(?:{group['matcher']})$")
        self.assertIsNotNone(matcher_re.match("run_command"))
        self.assertIsNotNone(matcher_re.match("call_mcp_tool"))
        self.assertIsNone(matcher_re.match("read_file"))

        handlers = group.get("hooks")
        self.assertIsInstance(handlers, list)
        self.assertEqual(len(handlers), 1)
        self.assertEqual(
            handlers[0],
            {
                "type": "command",
                "command": "python -B -X utf8 scripts/pre_tool_render_guard.py",
                "timeout": 5,
            },
        )

        # PreInvocation and Stop MUST remain flat handler arrays; all scripts must exist relative to .agents/
        pre_inv_handlers = hooks_cfg["nfl-pre-invocation-guard"].get("PreInvocation")
        stop_handlers = hooks_cfg["nfl-stop-cache-guard"].get("Stop")
        self.assertIsInstance(pre_inv_handlers, list)
        self.assertIsInstance(stop_handlers, list)
        self.assertNotIn("hooks", pre_inv_handlers[0])
        self.assertNotIn("hooks", stop_handlers[0])

        for rel_script in (
            "scripts/pre_invocation_guard.py",
            "scripts/pre_tool_render_guard.py",
            "scripts/stop_cache_guard.py",
        ):
            self.assertTrue((AGENTS_DIR / rel_script).is_file(), f"Missing hook script {rel_script}")

    def test_skills_json_clean_entries_without_global_exclude_bloat(self) -> None:
        self.assertTrue(SKILLS_JSON_PATH.is_file(), "Missing .agents/skills.json")
        skills_cfg = json.loads(SKILLS_JSON_PATH.read_text(encoding="utf-8"))
        self.assertIsInstance(skills_cfg, dict)

        entries = skills_cfg.get("entries")
        self.assertIsInstance(entries, list)
        paths = [entry.get("path") for entry in entries if isinstance(entry, dict)]

        expected_paths = [
            "~/.gemini/config/plugins/nfl-broadcast-engine/skills",
            "~/.gemini/config/plugins/gemini-api/skills",
            "~/.gemini/config/plugins/chrome-devtools-plugin/skills",
            "~/.gemini/config/plugins/pham-nhan-tu-tien/skills",
            "~/.gemini/config/plugins/google-antigravity-sdk/skills",
            "~/.gemini/config/skills",
        ]
        self.assertEqual(paths, expected_paths)

        for entry in entries:
            self.assertNotIn("exclude", entry, f"Unexpected exclude list in skills.json: {entry}")
            resolved = Path(os.path.expanduser(entry["path"]))
            self.assertTrue(resolved.is_dir(), f"Registered skills path missing on disk: {resolved}")


class TestV62StopCacheGuard(unittest.TestCase):
    """Verify V6.2 `stop_cache_guard.py` loop guards, V6 script lists, and Draft Review Mode."""

    def setUp(self) -> None:
        self.sandbox = TEST_TMP_ROOT / f"ut_stop_v62_{uuid.uuid4().hex[:8]}"
        self.sandbox.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.sandbox, ignore_errors=True)

    def test_v6_pipeline_scripts_registered(self) -> None:
        self.assertIn("src/cinematic_sound_engine.py", stop_guard.AUDIO_PIPELINE_SCRIPTS)
        for v6_script in (
            "src/cinematic_sound_engine.py",
            "src/player_foot_tracker.py",
            "src/nfl_pbp_intelligence.py",
            "src/optical_flow_slowmo.py",
        ):
            self.assertIn(v6_script, stop_guard.VIDEO_PIPELINE_SCRIPTS)

    def test_continuation_active_and_legacy_loop_guards(self) -> None:
        self.assertTrue(stop_guard.should_bypass_for_loop_guard({"continuationActive": True}))
        self.assertFalse(stop_guard.should_bypass_for_loop_guard({"continuationActive": False, "executionNum": 1}))
        self.assertTrue(stop_guard.should_bypass_for_loop_guard({"stop_hook_active": True}))
        self.assertTrue(stop_guard.should_bypass_for_loop_guard({"stopHookActive": True}))
        self.assertTrue(stop_guard.should_bypass_for_loop_guard({"executionNum": 3}))
        self.assertTrue(stop_guard.should_bypass_for_loop_guard({"terminationReason": "MAX_INVOCATIONS"}))

    def test_draft_review_mode_checked_before_audio_and_video_staleness(self) -> None:
        proj = self.sandbox / "proj"
        empty_temp = self.sandbox / "empty_temp"
        (proj / "src").mkdir(parents=True, exist_ok=True)
        (proj / "cache" / "video_chunks" / "audio").mkdir(parents=True, exist_ok=True)
        (proj / "cache" / "remotion_draft").mkdir(parents=True, exist_ok=True)
        (proj / "output").mkdir(parents=True, exist_ok=True)
        empty_temp.mkdir(parents=True, exist_ok=True)

        now = time.time()
        old_render_t = now - 3600.0
        updated_src_t = now - 120.0
        fresh_draft_t = now - 10.0

        audio_out = proj / "cache" / "video_chunks" / "audio" / "master_audio_ducked.mp3"
        video_out = proj / "output" / "super_bowl_li_1hour_doc.mp4"
        audio_out.write_bytes(b"ID3-old-master")
        video_out.write_bytes(b"ftypmp42-old-master")
        os.utime(audio_out, (old_render_t, old_render_t))
        os.utime(video_out, (old_render_t, old_render_t))

        # Touch V6 audio + video scripts newer than BOTH master_audio_ducked.mp3 and output/*.mp4
        for rel in ("src/cinematic_sound_engine.py", "src/player_foot_tracker.py", "src/optical_flow_slowmo.py"):
            p = proj / rel
            p.write_text("# updated V6 module\n", encoding="utf-8")
            os.utime(p, (updated_src_t, updated_src_t))

        # Without Draft Review Mode -> MUST flag both master_audio_ducked.mp3 and super_bowl_li_1hour_doc.mp4
        res_no_draft = stop_guard.evaluate_stop_guard(
            project_root=proj,
            temp_scan_dir=empty_temp,
            stdin_payload={"executionNum": 1, "terminationReason": "NO_TOOL_CALL", "continuationActive": False},
            ignore_sim_mode=True,
        )
        self.assertEqual(res_no_draft["decision"], "continue")
        self.assertIn("master_audio_ducked.mp3", res_no_draft["reason"])
        self.assertIn("super_bowl_li_1hour_doc.mp4", res_no_draft["reason"])

        # With continuationActive=True -> MUST bypass with allow
        res_cont = stop_guard.evaluate_stop_guard(
            project_root=proj,
            temp_scan_dir=empty_temp,
            stdin_payload={"executionNum": 1, "terminationReason": "NO_TOOL_CALL", "continuationActive": True},
            ignore_sim_mode=True,
        )
        self.assertEqual(res_cont, {"decision": "allow"})

        # Enable CapCut Draft Review Mode (`awaiting_user_approval: true`) + fresh `remotion_draft_preview.html`
        manifest = proj / "cache" / "remotion_draft" / "draft_review_manifest.json"
        preview = proj / "output" / "remotion_draft_preview.html"
        manifest.write_text(json.dumps({"awaiting_user_approval": True}), encoding="utf-8")
        preview.write_text("<html>CapCut 4-Pane Draft</html>", encoding="utf-8")
        os.utime(preview, (fresh_draft_t, fresh_draft_t))

        res_draft_ok = stop_guard.evaluate_stop_guard(
            project_root=proj,
            temp_scan_dir=empty_temp,
            stdin_payload={"executionNum": 1, "terminationReason": "NO_TOOL_CALL", "continuationActive": False},
            ignore_sim_mode=True,
        )
        self.assertEqual(res_draft_ok, {"decision": "allow"})

        # If a V6 script is edited AFTER remotion_draft_preview.html, Draft Review Mode is stale -> MUST continue
        newer_than_html_t = now + 5.0
        os.utime(proj / "src/player_foot_tracker.py", (newer_than_html_t, newer_than_html_t))
        res_draft_stale = stop_guard.evaluate_stop_guard(
            project_root=proj,
            temp_scan_dir=empty_temp,
            stdin_payload={"executionNum": 1, "terminationReason": "NO_TOOL_CALL"},
            ignore_sim_mode=True,
        )
        self.assertEqual(res_draft_stale["decision"], "continue")

    def test_cli_self_test_and_simulations_and_live_workspace(self) -> None:
        env = os.environ.copy()
        env["TEMP"] = str(TEST_TMP_ROOT)
        env["TMP"] = str(TEST_TMP_ROOT)
        script = str(SCRIPTS_DIR / "stop_cache_guard.py")

        proc_self = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", script, "--self-test"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        self_json = json.loads(proc_self.stdout)
        self.assertTrue(self_json.get("selfTestPassed"))
        self.assertIn("continuationActive_guard", self_json.get("casesVerified", []))
        self.assertIn("draft_review_mode_allow", self_json.get("casesVerified", []))

        proc_stale = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", script, "--simulate-stale"],
            input=json.dumps({"executionNum": 1, "continuationActive": False}),
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        self.assertEqual(json.loads(proc_stale.stdout).get("decision"), "continue")

        proc_leak = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", script, "--simulate-leak"],
            input=json.dumps({"executionNum": 1, "continuationActive": False}),
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        self.assertEqual(json.loads(proc_leak.stdout).get("decision"), "continue")

        proc_live = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", script],
            input=json.dumps({"executionNum": 1, "terminationReason": "NO_TOOL_CALL", "continuationActive": False}),
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        self.assertEqual(json.loads(proc_live.stdout), {"decision": "allow"})


class TestV62PreToolRenderGuard(unittest.TestCase):
    """Verify `pre_tool_render_guard.py` Rule A (Draft Lock) and Rule B (12-Gate YPP Shield)."""

    def setUp(self) -> None:
        self.sandbox = TEST_TMP_ROOT / f"ut_pretool_v62_{uuid.uuid4().hex[:8]}"
        (self.sandbox / "cache" / "remotion_draft").mkdir(parents=True, exist_ok=True)
        (self.sandbox / "output").mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.sandbox / "cache" / "remotion_draft" / "draft_review_manifest.json"
        self.ypp_path = self.sandbox / "output" / "youtube_monetization_report.json"

    def tearDown(self) -> None:
        shutil.rmtree(self.sandbox, ignore_errors=True)

    def test_rule_a_anti_blind_render_hard_lock_and_exemptions(self) -> None:
        self.manifest_path.write_text(json.dumps({"awaiting_user_approval": True}), encoding="utf-8")

        expected_deny = {
            "decision": "deny",
            "reason": (
                "[PRE_TOOL_RENDER_GUARD] Blocked blind full-video render while CapCut Draft Review Mode "
                "(awaiting_user_approval=true) is active. Update/review output/remotion_draft_preview.html "
                "first and wait for explicit user approval."
            ),
        }

        blocked_commands = [
            "python run_nfl_video_producer.py",
            '$env:TEMP="D:\\NFL AI\\cache\\temp"; python -B "D:\\NFL AI\\run_nfl_video_producer.py" --clean --force-render',
            "py -3 .\\run_nfl_video_producer.py --chapters 1-13",
            "ffmpeg -y -f concat -safe 0 -i chunks.txt -c copy output/super_bowl_li_1hour_doc.mp4",
            'ffmpeg.exe -y -i v.mp4 -i a.m4a -c copy "D:\\NFL AI\\output\\super_bowl_li_1hour_doc.mp4"',
            "ffmpeg -y -i in.mp4 output\\master_1hour_remux.mp4",
        ]
        for cmd in blocked_commands:
            t0 = time.perf_counter()
            res = pre_tool_guard.evaluate_pre_tool_guard(
                {"toolCall": {"id": "tc_1", "name": "run_command", "args": {"CommandLine": cmd}}},
                project_root=self.sandbox,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(res, expected_deny, f"Expected deny for: {cmd}")
            self.assertLess(elapsed_ms, 50.0, f"Exceeded 50ms budget ({elapsed_ms:.2f}ms) on: {cmd}")

        allowed_commands = [
            "python run_nfl_video_producer.py --help",
            "python run_nfl_video_producer.py -h",
            "python run_nfl_video_producer.py --dry-run",
            "python run_nfl_video_producer.py --draft-only",
            "python run_nfl_video_producer.py --clean --approved-master",
            "python -m unittest discover -s tests -p \"test_v62_*.py\"",
            "python -m py_compile run_nfl_video_producer.py",
            "ffmpeg -i output/super_bowl_li_1hour_doc.mp4 -af ebur128 -f null -",
            "ffmpeg -y -i in.mp4 cache/remotion_draft/v6_upgraded_draft_15s.mp4",
        ]
        for cmd in allowed_commands:
            res = pre_tool_guard.evaluate_pre_tool_guard(
                {"toolCall": {"id": "tc_2", "name": "run_command", "args": {"CommandLine": cmd}}},
                project_root=self.sandbox,
            )
            self.assertEqual(res, {"decision": "allow"}, f"Expected allow for: {cmd}")

        # Unlock draft gate -> blind render is now allowed
        self.manifest_path.write_text(json.dumps({"awaiting_user_approval": False}), encoding="utf-8")
        res_unlocked = pre_tool_guard.evaluate_pre_tool_guard(
            {"toolCall": {"name": "run_command", "args": {"CommandLine": "python run_nfl_video_producer.py"}}},
            project_root=self.sandbox,
        )
        self.assertEqual(res_unlocked, {"decision": "allow"})

    def test_rule_b_12_gate_youtube_upload_shield(self) -> None:
        upload_tools = (
            "yt_uploader_upload_videos",
            "yt_uploader_run_workspace_batch",
            "yt_uploader_smart_auto_dispatch",
        )

        # 1. Missing report -> DENY
        for tool_name in upload_tools:
            res = pre_tool_guard.evaluate_pre_tool_guard(
                {"toolCall": {"name": "call_mcp_tool", "args": {"ToolName": tool_name}}},
                project_root=self.sandbox,
            )
            self.assertEqual(res.get("decision"), "deny")

        # 2. Failing report (passed_gates=11 or single gate false) -> DENY
        self.ypp_path.write_text(
            json.dumps({"passed": True, "overall_status": "PASS", "total_gates": 12, "passed_gates": 11}),
            encoding="utf-8",
        )
        res_11 = pre_tool_guard.evaluate_pre_tool_guard(
            {"toolCall": {"name": "call_mcp_tool", "args": {"ToolName": "yt_uploader_upload_videos"}}},
            project_root=self.sandbox,
        )
        self.assertEqual(res_11.get("decision"), "deny")

        # 3. Real workspace report (`D:\NFL AI\output\youtube_monetization_report.json`) -> ALLOW
        for tool_name in upload_tools:
            res_real = pre_tool_guard.evaluate_pre_tool_guard(
                {"toolCall": {"name": "call_mcp_tool", "args": {"ToolName": tool_name}}},
                project_root=PROJECT_ROOT,
            )
            self.assertEqual(res_real, {"decision": "allow"}, f"Real 12/12 YPP report must allow {tool_name}: {res_real}")

        # 4. Synthetic `overall_pass: True, passed_gates: 12` compatibility -> ALLOW
        self.ypp_path.write_text(
            json.dumps({"overall_pass": True, "passed_gates": 12}),
            encoding="utf-8",
        )
        res_compat = pre_tool_guard.evaluate_pre_tool_guard(
            {"toolCall": {"name": "call_mcp_tool", "args": {"ToolName": "yt_uploader_smart_auto_dispatch"}}},
            project_root=self.sandbox,
        )
        self.assertEqual(res_compat, {"decision": "allow"})

    def test_cli_self_test_and_live_stdin_pipe(self) -> None:
        env = os.environ.copy()
        env["TEMP"] = str(TEST_TMP_ROOT)
        env["TMP"] = str(TEST_TMP_ROOT)
        script = str(SCRIPTS_DIR / "pre_tool_render_guard.py")

        proc_self = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", script, "--self-test"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        self.assertTrue(json.loads(proc_self.stdout).get("selfTestPassed"))

        # Verify live stdin pipe blocks blind `run_nfl_video_producer.py` while live Draft Gate is active
        live_manifest = json.loads(
            (PROJECT_ROOT / "cache" / "remotion_draft" / "draft_review_manifest.json").read_text(encoding="utf-8")
        )
        proc_live_blind = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", script],
            input=json.dumps(
                {
                    "hookEventName": "PreToolUse",
                    "toolCall": {
                        "id": "toolu_live",
                        "name": "run_command",
                        "args": {"CommandLine": "python run_nfl_video_producer.py --clean"},
                    },
                }
            ),
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        expected_decision = "deny" if live_manifest.get("awaiting_user_approval") is True else "allow"
        self.assertEqual(json.loads(proc_live_blind.stdout).get("decision"), expected_decision)


class TestV62PreInvocationGuard(unittest.TestCase):
    """Verify V6.2 `pre_invocation_guard.py` telemetry table and 0-permanent-token contract."""

    def setUp(self) -> None:
        self.sandbox = TEST_TMP_ROOT / f"ut_preinv_v62_{uuid.uuid4().hex[:8]}"
        self.sandbox.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.sandbox, ignore_errors=True)

    def test_v62_telemetry_locked_and_unlocked_states(self) -> None:
        (self.sandbox / "cache" / "remotion_draft").mkdir(parents=True, exist_ok=True)
        (self.sandbox / "output").mkdir(parents=True, exist_ok=True)
        manifest = self.sandbox / "cache" / "remotion_draft" / "draft_review_manifest.json"
        preview = self.sandbox / "output" / "remotion_draft_preview.html"
        preview.write_text("<html>draft</html>", encoding="utf-8")

        manifest.write_text(json.dumps({"awaiting_user_approval": True}), encoding="utf-8")
        gate_locked = pre_inv_guard.probe_capcut_draft_gate(self.sandbox)
        self.assertTrue(gate_locked["locked"])
        self.assertEqual(gate_locked["status"], "LOCKED")
        self.assertIn("LOCKED (awaiting_user_approval=true)", gate_locked["summary"])

        manifest.write_text(json.dumps({"awaiting_user_approval": False}), encoding="utf-8")
        gate_unlocked = pre_inv_guard.probe_capcut_draft_gate(self.sandbox)
        self.assertFalse(gate_unlocked["locked"])
        self.assertEqual(gate_unlocked["status"], "UNLOCKED")
        self.assertIn("UNLOCKED", gate_unlocked["summary"])

    def test_live_self_test_and_zero_c_drive_leaks(self) -> None:
        env = os.environ.copy()
        env["TEMP"] = str(TEST_TMP_ROOT)
        env["TMP"] = str(TEST_TMP_ROOT)
        script = str(SCRIPTS_DIR / "pre_invocation_guard.py")

        proc = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", script, "--self-test"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        out = json.loads(proc.stdout)
        self.assertTrue(out.get("selfTestPassed"))

        hook_out = out["hookOutput"]
        sys_msg = hook_out["injectSteps"][0]["systemMessage"]
        self.assertEqual(sys_msg["systemMessage"], "")
        md = sys_msg["metadata"]["user_markdown"]
        self.assertIn("NFL AI V6.2 Subsystem", md)
        self.assertIn("CapCut Draft Gate", md)
        self.assertIn("16/16", md)
        self.assertIn("RTX 3050", md)
        self.assertIn("D:\\", md)

        # Verify 0 NFL AI temp leaks in %LOCALAPPDATA%\Temp
        self.assertEqual(stop_guard.detect_temp_leaks(stop_guard._DEFAULT_C_TEMP_DIR), [])


if __name__ == "__main__":
    unittest.main()
