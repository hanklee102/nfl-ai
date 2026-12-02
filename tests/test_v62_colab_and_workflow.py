"""Unit & Integration Suite for NFL AI V6.2 Colab Offload, Dynamic `run_workflow`, & Automation Configs.

Covers:
  1. `tools/colab_offload_pack.py` V6.2 5-stage SOTA GPU offload (`V6_GPU_OFFLOAD_STAGES`,
     `build_v6_colab_notebook`, `build_colab_mcp_runtime_payload`, `--v6-pack`, `--emit-mcp-payload`,
     live execution of generated V6.2 notebook cells, strict `D:\\` containment, and 100% V4 backward compatibility).
  2. `tools/workflows/produce_episode_v62.py` + `tools/workflows/workflow.json` (`run-workflow/SKILL.md`
     top-level `await` AST compilation, zero local module imports, mocked async `phase`/`parallel`/`pipeline`/`agent`
     execution for both default `[DRAFT_GATE_LOCKED]` and `approved_master_render=True` paths).
  3. `config/nightly_nfl_automation.sidecar.json` (`automation/SKILL.md` cron sidecar contract & Draft Gate safety)
     and `config/colab_mcp_setup.json` (`googlecolab/colab-mcp`, `AGY_ACCOUNT`, and `agy -p` CLI templates).
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import io
import json
import os
import shutil
import sys
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
TEST_TMP_DIR = WORKSPACE_ROOT / "test_tmp"
TEST_TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TEST_TMP_DIR)
os.environ["TMP"] = str(TEST_TMP_DIR)
os.environ["TMPDIR"] = str(TEST_TMP_DIR)

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from tools import colab_offload_pack as cop  # noqa: E402


class _MockWorkflowAgent:
    """Async mock mirroring `run-workflow/SKILL.md` `agent(...)` primitive."""

    def __init__(
        self,
        responder: Callable[[Dict[str, Any]], Any],
        recorder: List[Dict[str, Any]],
        prompt: str | None = None,
        schema: Dict[str, Any] | None = None,
        role: str | None = None,
        type_name: str = "self",
        workspace: str = "inherit",
        model: str | None = None,
    ) -> None:
        if workspace not in ("inherit", "branch", "share"):
            raise ValueError(f"Invalid workspace mode: {workspace}")
        if not isinstance(schema, dict) or "type" not in schema:
            raise ValueError(f"Agent missing required JSON schema: {schema}")
        self._spec = {
            "prompt": prompt or "",
            "schema": schema,
            "role": role,
            "type_name": type_name,
            "workspace": workspace,
            "model": model,
        }
        self._responder = responder
        self._recorder = recorder
        self._cached_result: Any = None
        self._has_run = False

    async def _run(self) -> Any:
        if not self._has_run:
            self._recorder.append(dict(self._spec))
            self._cached_result = self._responder(self._spec)
            self._has_run = True
        return self._cached_result

    def __await__(self):
        return self._run().__await__()


def _execute_workflow_script(
    script_path: Path,
    workflow_args: Dict[str, Any],
    custom_responder: Callable[[Dict[str, Any]], Any] | None = None,
) -> Dict[str, Any]:
    """Compile a `run_workflow` script with top-level `await` and run it against mocked primitives."""
    source = script_path.read_text(encoding="utf-8")
    code_obj = compile(
        source,
        str(script_path),
        "exec",
        flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT,
    )

    phases_recorded: List[str] = []
    logs_recorded: List[str] = []
    agents_recorded: List[Dict[str, Any]] = []
    domain_counter = {"idx": 0}

    def default_responder(spec: Dict[str, Any]) -> Any:
        role = str(spec.get("role") or "")
        prompt = str(spec.get("prompt") or "")
        if "PBP Shard" in role:
            # Parse chapter index from role "Ch01 PBP Shard (pre_game)"
            ch_num = int(role[2:4])
            tier = "pre_game" if ch_num <= 3 else ("in_game" if ch_num <= 11 else "post_game")
            act_num = 1 if ch_num == 1 else (2 if ch_num <= 3 else (7 if ch_num >= 12 else 4))
            return {
                "chapter_index": ch_num,
                "act_index": act_num,
                "anti_spoiler_tier": tier,
                "cue_count": 15,
                "target_duration_sec": 276.92,
                "max_pause_sec": 0.65,
                "shard_json_path": f"D:\\NFL AI\\cache\\shards\\ep_ch{ch_num:02d}_shard.json",
                "pbp_grounded": True,
            }
        if role == "Colab V6.2 GPU Offload":
            return {
                "status": "PASS",
                "stages_completed": 5,
                "mcp_payload_path": r"D:\NFL AI\cache\colab_offload\colab_mcp_runtime_payload.json",
                "import_manifest_path": r"D:\NFL AI\cache\colab_offload\v62_cache_import_manifest.json",
                "c_drive_bytes_written": 0,
            }
        if role.startswith("Domain "):
            domain_counter["idx"] += 1
            if "cv_sam2_univtg" in prompt:
                return {
                    "domain_id": "cv_sam2_univtg",
                    "status": "PASS",
                    "owned_artifacts": [
                        r"D:\NFL AI\cache\smart_cuts\v6_semantic_play_index.json",
                        r"D:\NFL AI\cache\player_tracks\beat2_foot_tracks.json",
                    ],
                    "summary_metric": "37/43 Beat-2 locks, 38/38 clip_start_sec",
                    "c_drive_bytes_written": 0,
                }
            if "audio_beat_whisperx" in prompt:
                return {
                    "domain_id": "audio_beat_whisperx",
                    "status": "PASS",
                    "owned_artifacts": [
                        r"D:\NFL AI\cache\audio\bgm_downbeat_grid.json",
                        r"D:\NFL AI\cache\tts\word_timestamps_align.json",
                    ],
                    "summary_metric": "-16.007 LUFS true stereo, 5 moods active",
                    "c_drive_bytes_written": 0,
                }
            return {
                "domain_id": "remotion_3d_plates",
                "status": "PASS",
                "owned_artifacts": [
                    r"D:\NFL AI\cache\remotion_plates\win_prob_miracle_998.mp4",
                ],
                "summary_metric": "6/6 Y-band-safe 3D plates verified",
                "c_drive_bytes_written": 0,
            }
        if "CapCut 4-Pane Draft" in role:
            return {
                "status": "PASS",
                "draft_preview_html": r"D:\NFL AI\output\remotion_draft_preview.html",
                "otio_unbaked_path": r"D:\NFL AI\output\super_bowl_li_v6_unbaked.otio",
                "draft_review_manifest": r"D:\NFL AI\cache\remotion_draft\draft_review_manifest.json",
                "awaiting_user_approval": True,
                "master_mp4_untouched": True,
                "c_drive_bytes_written": 0,
            }
        if "NVENC VBR Master Producer" in role:
            return {
                "step_id": "nvenc_13ch_master_concat",
                "status": "PASS",
                "artifact_path": r"D:\NFL AI\output\super_bowl_li_1hour_doc.mp4",
                "c_drive_bytes_written": 0,
            }
        if "DaVinci Resolve Post-Prod Sync" in role:
            return {
                "step_id": "resolve_v1_v2_finishing_sync",
                "status": "PASS",
                "artifact_path": r"D:\NFL AI\cache\postprod_sync\resolve_mcp_sync_plan.json",
                "c_drive_bytes_written": 0,
            }
        if "BroadcastQCInspector" in role:
            return {
                "gate_suite": "broadcast_qc_14",
                "passed_checks": 14,
                "total_checks": 14,
                "report_path": r"D:\NFL AI\output\qc_report.json",
                "overall_pass": True,
            }
        if "YouTubeMonetizationAuditor" in role:
            return {
                "gate_suite": "youtube_ypp_12",
                "passed_checks": 12,
                "total_checks": 12,
                "report_path": r"D:\NFL AI\output\youtube_monetization_report.json",
                "overall_pass": True,
            }
        raise AssertionError(f"Unexpected workflow agent role: {role}")

    active_responder = custom_responder or default_responder

    def phase_fn(name: str) -> None:
        phases_recorded.append(str(name))

    def log_fn(*items: Any) -> None:
        logs_recorded.append(" ".join(str(x) for x in items))

    def agent_fn(
        prompt: str | None = None,
        schema: Dict[str, Any] | None = None,
        role: str | None = None,
        type_name: str = "self",
        workspace: str = "inherit",
        model: str | None = None,
    ) -> _MockWorkflowAgent:
        return _MockWorkflowAgent(
            responder=active_responder,
            recorder=agents_recorded,
            prompt=prompt,
            schema=schema,
            role=role,
            type_name=type_name,
            workspace=workspace,
            model=model,
        )

    async def parallel_fn(items: Iterable[Any], fn: Callable[[Any], Any]) -> List[Any]:
        aws = [fn(item) for item in items]
        return list(await asyncio.gather(*aws))

    async def pipeline_fn(items: Iterable[Any], fn: Callable[[Any], Any]) -> List[Any]:
        out: List[Any] = []
        for item in items:
            out.append(await fn(item))
        return out

    async def call_tool_fn(name: str, **kwargs: Any) -> str:
        return json.dumps({"tool": name, "kwargs": kwargs})

    globals_env: Dict[str, Any] = {
        "__builtins__": __builtins__,
        "__name__": "__workflow__",
        "args": dict(workflow_args),
        "WORKSPACES": (str(WORKSPACE_ROOT),),
        "CONVERSATION_ID": "test-conv-v62",
        "STEP_INDEX": 1,
        "phase": phase_fn,
        "log": log_fn,
        "agent": agent_fn,
        "parallel": parallel_fn,
        "pipeline": pipeline_fn,
        "call_tool": call_tool_fn,
    }

    stdout_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf):
        maybe_coro = eval(code_obj, globals_env, globals_env)
        if asyncio.iscoroutine(maybe_coro):
            asyncio.run(maybe_coro)

    printed_json = json.loads(stdout_buf.getvalue().strip())
    return {
        "phases": phases_recorded,
        "logs": logs_recorded,
        "agents": agents_recorded,
        "output": printed_json,
    }


class TestV62ColabOffloadPack(unittest.TestCase):
    """Verify V6.2 5-stage GPU Offload Pack, AST cells, MCP payloads, and V4 compatibility."""

    def setUp(self) -> None:
        self.work_dir = TEST_TMP_DIR / "ut_v62_colab_pack"
        shutil.rmtree(self.work_dir, ignore_errors=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.work_dir, ignore_errors=True)

    def test_01_v6_gpu_offload_stages_contract(self) -> None:
        self.assertEqual(len(cop.V6_GPU_OFFLOAD_STAGES), 5)
        stage_ids = [s["stage_id"] for s in cop.V6_GPU_OFFLOAD_STAGES]
        self.assertEqual(
            stage_ids,
            [
                "stage_1_pbp_univtg",
                "stage_2_sam2_pnlcalib",
                "stage_3_practical_rife",
                "stage_4_audio_whisperx_beat",
                "stage_5_drive_archive_import",
            ],
        )
        all_tools = {tool for s in cop.V6_GPU_OFFLOAD_STAGES for tool in s["tools"]}
        for required_tool in (
            "nflreadpy",
            "UniVTG",
            "SAM2",
            "PnLCalib",
            "Practical-RIFE",
            "audio-separator",
            "WhisperX",
            "beat_this",
            "colab-mcp",
        ):
            self.assertIn(required_tool, all_tools)
        for stage in cop.V6_GPU_OFFLOAD_STAGES:
            self.assertEqual(stage["target_gpus"], ["T4", "L4", "A100"])

    def test_02_build_v6_colab_notebook_ast_and_live_cell_execution(self) -> None:
        nb = cop.build_v6_colab_notebook(
            episode_slug="super_bowl_li",
            nflverse_game_id="2016_21_NE_ATL",
            gpu_tier="A100",
        )
        nb_path = self.work_dir / "v62_test.ipynb"
        nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

        ast_report = cop.verify_notebook_cells_ast(nb_path)
        self.assertTrue(ast_report["all_cells_ast_valid"])
        self.assertEqual(ast_report["code_cells_verified"], 6)

        # Execute all 6 generated Python code cells end-to-end inside isolated D:\ scratch
        drive_sim = self.work_dir / "sim_drive"
        scratch_sim = self.work_dir / "sim_scratch"
        old_drive = os.environ.get("NFL_V62_DRIVE_DIR")
        old_scratch = os.environ.get("NFL_V62_SCRATCH_DIR")
        try:
            os.environ["NFL_V62_DRIVE_DIR"] = str(drive_sim)
            os.environ["NFL_V62_SCRATCH_DIR"] = str(scratch_sim)
            ns: Dict[str, Any] = {"__name__": "__v62_colab_cell_test__"}
            with contextlib.redirect_stdout(io.StringIO()):
                for cell in nb["cells"]:
                    if cell["cell_type"] == "code":
                        exec("".join(cell["source"]), ns, ns)
                s1 = ns["run_v62_stage1_pbp_and_univtg"]()
                s2 = ns["run_v62_stage2_sam2_pnlcalib"]()
                s3 = ns["run_v62_stage3_practical_rife"]()
                s4 = ns["run_v62_stage4_audio_rhythm"]()
                s5 = ns["run_v62_stage5_checkpoint_archive"]()

            self.assertTrue(Path(s1["semantic_index_json"]).is_file())
            self.assertTrue(Path(s2["player_foot_tracks_json"]).is_file())
            self.assertTrue(Path(s3["rife_manifest_json"]).is_file())
            self.assertTrue(Path(s4["bgm_downbeat_grid_json"]).is_file())
            self.assertTrue(Path(s5["archive_bundle"]).is_file())
            ckpt = json.loads(Path(s5["checkpoint_manifest"]).read_text(encoding="utf-8"))
            self.assertEqual(ckpt["c_drive_bytes_allowed"], 0)
            self.assertGreaterEqual(len(ckpt["artifacts"]), 8)
            for art in ckpt["artifacts"]:
                self.assertTrue(art["local_d_drive_dest"].upper().startswith("D:\\NFL AI\\CACHE\\"))
        finally:
            if old_drive is None:
                os.environ.pop("NFL_V62_DRIVE_DIR", None)
            else:
                os.environ["NFL_V62_DRIVE_DIR"] = old_drive
            if old_scratch is None:
                os.environ.pop("NFL_V62_SCRATCH_DIR", None)
            else:
                os.environ["NFL_V62_SCRATCH_DIR"] = old_scratch

    def test_03_colab_mcp_runtime_payload_modes_and_c_drive_guard(self) -> None:
        for mode in ("runtime", "session_proxy", "dak_notebook"):
            payload = cop.build_colab_mcp_runtime_payload(
                episode_slug="super_bowl_li",
                nflverse_game_id="2016_21_NE_ATL",
                connection_mode=mode,
                gpu_accelerator="L4",
            )
            self.assertEqual(payload["connection_mode"], mode)
            self.assertEqual(payload["mcp_server"], "colab-mcp")
            self.assertEqual(len(payload["stages"]), 5)
            self.assertEqual(len(payload["execution_plan"]), 6)
            val = cop.validate_v6_import_manifest(payload["import_manifest"])
            self.assertTrue(val["valid"], f"Manifest invalid: {val}")

        with self.assertRaises(ValueError):
            cop.build_colab_mcp_runtime_payload(connection_mode="invalid_mode")
        with self.assertRaises(ValueError):
            cop.build_colab_mcp_runtime_payload(gpu_accelerator="V100")
        with self.assertRaises(ValueError):
            cop.build_v6_cache_import_manifest(local_cache_root=r"C:\Users\Admin\AppData\Local\Temp")

    def test_04_cli_v6_pack_emit_mcp_and_v4_backward_compatibility(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()) as buf_pack:
            rc_pack = cop.main(
                [
                    "--v6-pack",
                    "--output-dir",
                    str(self.work_dir),
                    "--colab-mode",
                    "session_proxy",
                    "--gpu-tier",
                    "T4",
                ]
            )
        self.assertEqual(rc_pack, 0)
        parsed_pack = json.loads(buf_pack.getvalue())
        self.assertEqual(parsed_pack["v6_pack"]["status"], "PASS")
        self.assertTrue(Path(parsed_pack["v6_pack"]["notebook_path"]).is_file())
        self.assertTrue(Path(parsed_pack["v6_pack"]["mcp_payload_path"]).is_file())

        explicit_mcp_file = self.work_dir / "custom_mcp.json"
        with contextlib.redirect_stdout(io.StringIO()):
            rc_mcp = cop.main(["--emit-mcp-payload", str(explicit_mcp_file)])
        self.assertEqual(rc_mcp, 0)
        self.assertTrue(explicit_mcp_file.is_file())

        # Verify 100% V4 backward compatibility via run_dry_run
        v4_dir = self.work_dir / "v4_compat"
        v4_report = cop.run_dry_run(output_dir=v4_dir)
        self.assertEqual(v4_report["status"], "PASS")
        self.assertTrue(v4_report["imported_roundtrip"]["all_play_boundaries_valid"])
        self.assertGreaterEqual(v4_report["imported_roundtrip"]["imported_count"], 1)


class TestV62ProduceEpisodeWorkflow(unittest.TestCase):
    """Verify `produce_episode_v62.py` & `workflow.json` against `run-workflow/SKILL.md`."""

    def setUp(self) -> None:
        self.workflow_dir = WORKSPACE_ROOT / "tools" / "workflows"
        self.workflow_json_path = self.workflow_dir / "workflow.json"
        self.script_path = self.workflow_dir / "produce_episode_v62.py"

    def test_05_workflow_json_schema_contract(self) -> None:
        self.assertTrue(self.workflow_json_path.is_file())
        wf = json.loads(self.workflow_json_path.read_text(encoding="utf-8"))
        self.assertEqual(wf.get("entry"), "produce_episode_v62.py")
        args_schema = wf.get("args", {})
        self.assertEqual(args_schema.get("type"), "object")
        self.assertFalse(args_schema.get("additionalProperties", True))

        props = args_schema.get("properties", {})
        self.assertEqual(props["episode_slug"]["type"], "string")
        self.assertEqual(props["nflverse_game_id"]["type"], "string")
        self.assertEqual(props["chapters"]["type"], "integer")
        self.assertEqual(props["chapters"]["default"], 13)
        self.assertEqual(props["use_colab_offload"]["type"], "boolean")
        self.assertIs(props["use_colab_offload"]["default"], False)
        self.assertEqual(props["approved_master_render"]["type"], "boolean")
        self.assertIs(props["approved_master_render"]["default"], False)

    def test_06_workflow_script_ast_and_zero_local_module_imports(self) -> None:
        self.assertTrue(self.script_path.is_file())
        source = self.script_path.read_text(encoding="utf-8")
        tree = compile(
            source,
            str(self.script_path),
            "exec",
            flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT | ast.PyCF_ONLY_AST,
        )
        forbidden_prefixes = ("src", "tools", "config", "run_nfl_video_producer")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    self.assertNotIn(
                        root_mod,
                        forbidden_prefixes,
                        f"Local module '{alias.name}' imported in run_workflow script (violates SKILL.md L58)",
                    )
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(
                    node.level,
                    0,
                    "Relative imports are forbidden in run_workflow scripts (SKILL.md L58)",
                )
                root_mod = (node.module or "").split(".")[0]
                self.assertNotIn(
                    root_mod,
                    forbidden_prefixes,
                    f"Local module '{node.module}' imported in run_workflow script (violates SKILL.md L58)",
                )

    def test_07_default_workflow_locks_at_draft_gate_without_master_render(self) -> None:
        run_res = _execute_workflow_script(
            self.script_path,
            {
                "episode_slug": "super_bowl_li",
                "nflverse_game_id": "2016_21_NE_ATL",
                "chapters": 13,
                "use_colab_offload": False,
                "approved_master_render": False,
            },
        )
        self.assertEqual(
            run_res["phases"],
            [
                "Stage 1 — 13-Chapter PBP & Anti-Spoiler Script Sharding",
                "Stage 2 — V6 SOTA CV, Audio & Remotion Plate Indexing",
                "Stage 3 — CapCut Pro 4-Pane Draft & .OTIO Gate",
            ],
        )
        # 13 chapter shards + 3 Stage-2 disjoint domains + 1 Stage-3 Draft Gate = 17 agents
        self.assertEqual(len(run_res["agents"]), 17)
        for ag in run_res["agents"]:
            self.assertEqual(ag["workspace"], "inherit")
            self.assertTrue(bool(ag["role"]))

        self.assertTrue(any("[DRAFT_GATE_LOCKED]" in line for line in run_res["logs"]))
        out = run_res["output"]
        self.assertEqual(out["status"], "DRAFT_GATE_LOCKED")
        self.assertFalse(out["master_rendered"])
        self.assertEqual(out["chapters_sharded"], 13)
        self.assertEqual(
            out["stage2_domains_verified"],
            ["cv_sam2_univtg", "audio_beat_whisperx", "remotion_3d_plates"],
        )

    def test_08_approved_master_render_and_colab_offload_execution(self) -> None:
        run_res = _execute_workflow_script(
            self.script_path,
            {
                "episode_slug": "super_bowl_li",
                "nflverse_game_id": "2016_21_NE_ATL",
                "chapters": 13,
                "use_colab_offload": True,
                "approved_master_render": True,
            },
        )
        self.assertEqual(len(run_res["phases"]), 4)
        self.assertIn("Stage 4 — Approved NVENC Master Render & 14/14 + 12/12 QC", run_res["phases"])
        # 13 shards + 1 colab + 3 domains + 1 draft + 2 render pipeline + 2 parallel QC = 22 agents
        self.assertEqual(len(run_res["agents"]), 22)
        out = run_res["output"]
        self.assertEqual(out["status"], "MASTER_RENDER_VERIFIED")
        self.assertTrue(out["master_rendered"])
        self.assertTrue(out["colab_offload_used"])
        self.assertEqual(len(out["qc_results"]), 2)

    def test_08b_workflow_rejects_anti_spoiler_and_disjoint_overlap_violations(self) -> None:
        def bad_spoiler_responder(spec: Dict[str, Any]) -> Any:
            return {
                "chapter_index": 1,
                "act_index": 1,
                "anti_spoiler_tier": "post_game",  # Illegal spoiler in Chapter 1!
                "cue_count": 12,
                "target_duration_sec": 250.0,
                "max_pause_sec": 0.5,
                "shard_json_path": r"D:\NFL AI\cache\shards\ep_ch01.json",
                "pbp_grounded": True,
            }

        with self.assertRaisesRegex(RuntimeError, "anti-spoiler violation"):
            _execute_workflow_script(
                self.script_path,
                {"episode_slug": "super_bowl_li", "nflverse_game_id": "2016_21_NE_ATL", "chapters": 3},
                custom_responder=bad_spoiler_responder,
            )

        def overlapping_domain_responder(spec: Dict[str, Any]) -> Any:
            role = str(spec.get("role") or "")
            if "PBP Shard" in role:
                ch_num = int(role[2:4])
                tier = "pre_game" if ch_num <= 3 else ("in_game" if ch_num <= 11 else "post_game")
                return {
                    "chapter_index": ch_num,
                    "act_index": 1,
                    "anti_spoiler_tier": tier,
                    "cue_count": 10,
                    "target_duration_sec": 200.0,
                    "max_pause_sec": 0.5,
                    "shard_json_path": f"D:\\NFL AI\\cache\\shards\\ep_ch{ch_num:02d}.json",
                    "pbp_grounded": True,
                }
            # Two Stage-2 domains collide on the same artifact!
            return {
                "domain_id": "cv_sam2_univtg",
                "status": "PASS",
                "owned_artifacts": [r"D:\NFL AI\cache\shared_collision.json"],
                "summary_metric": "collision",
                "c_drive_bytes_written": 0,
            }

        with self.assertRaisesRegex(RuntimeError, "Disjoint ownership violation"):
            _execute_workflow_script(
                self.script_path,
                {"episode_slug": "super_bowl_li", "nflverse_game_id": "2016_21_NE_ATL", "chapters": 2},
                custom_responder=overlapping_domain_responder,
            )


class TestV62SidecarAndColabMcpSetup(unittest.TestCase):
    """Validate `nightly_nfl_automation.sidecar.json` & `colab_mcp_setup.json` schemas."""

    def test_09_nightly_nfl_automation_sidecar_contract(self) -> None:
        sidecar_path = WORKSPACE_ROOT / "config" / "nightly_nfl_automation.sidecar.json"
        self.assertTrue(sidecar_path.is_file())
        data = json.loads(sidecar_path.read_text(encoding="utf-8"))

        self.assertEqual(data.get("builtin"), "schedule")
        self.assertEqual(data.get("restart_policy"), "always")
        self.assertTrue(bool(data.get("display_name")))
        self.assertTrue(bool(data.get("description")))

        args = data.get("args", [])
        self.assertGreaterEqual(len(args), 5)
        self.assertEqual(args[0], "CRON_TZ=Asia/Ho_Chi_Minh 0 1 * * *")
        self.assertEqual(args[1:4], ["agentapi", "new-conversation", "--"])

        prompt = str(args[4])
        self.assertIn("remotion_draft_preview.html", prompt)
        self.assertIn(".otio", prompt)
        self.assertIn("awaiting_user_approval", prompt)
        self.assertIn("D:\\NFL AI\\cache\\temp", prompt)

        perms = data.get("agent_permissions", {})
        self.assertIn("file:///D:/NFL%20AI", perms.get("workspace_uris", []))
        grants = perms.get("access_grants", [])
        self.assertGreater(len(grants), 5)
        for grant in grants:
            self.assertNotIn("*", grant, f"Forbidden wildcard permission grant in sidecar: {grant}")

    def test_10_colab_mcp_setup_json_contract(self) -> None:
        setup_path = WORKSPACE_ROOT / "config" / "colab_mcp_setup.json"
        self.assertTrue(setup_path.is_file())
        cfg = json.loads(setup_path.read_text(encoding="utf-8"))

        self.assertEqual(cfg.get("schema_version"), "6.2.0")
        servers = cfg.get("mcp_config_registration_template", {}).get("mcpServers", {})
        self.assertIn("colab-mcp", servers)
        self.assertIn("colab-mcp-session-proxy", servers)

        primary = servers["colab-mcp"]
        self.assertEqual(primary.get("command"), "uvx")
        self.assertTrue(any("googlecolab/colab-mcp" in str(a) for a in primary.get("args", [])))
        for env_key in ("TEMP", "TMP", "UV_CACHE_DIR"):
            self.assertTrue(str(primary["env"][env_key]).upper().startswith("D:\\NFL AI\\CACHE\\"))

        routing = cfg.get("agy_account_multi_channel_routing", {})
        self.assertEqual(routing.get("discovery_tool"), "list_plugin_accounts")
        self.assertIn("AGY_ACCOUNT=", routing.get("powershell_prefix_example", ""))

        cli = cfg.get("headless_agy_cli_templates", {})
        self.assertEqual(cli.get("min_antigravity_version"), "2.31.2")
        self.assertIn("agy -p", cli.get("stage_1_to_3_safe_draft_factory", ""))
        self.assertIn("produce_episode_v62.py", cli.get("stage_1_to_3_safe_draft_factory", ""))


if __name__ == "__main__":
    unittest.main()
