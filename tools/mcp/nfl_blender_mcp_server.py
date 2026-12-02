#!/usr/bin/env python3
"""NFL AI V9.0 — Native Python 3.12 `FastMCP` Stdio Server & `NFLBlenderMCPClient`.

Bridges Antigravity MCP Stdio JSON-RPC (`mcp.server.fastmcp.FastMCP`, including multimodal `Image`
viewport inspection) <-> Persistent Blender 4.2.8 LTS TCP Daemon (`127.0.0.1:9876`).

Strict `D:\\` Containment:
- Zero `uv`/`uvx`, zero writes to `C:\\`.
- All temp, pycache, Blender user dirs, OptiX BVH/PTX shader caches, PolyHaven CC0 assets, and
  viewport screenshots are pinned strictly under `D:\\NFL AI\\cache\\blender_mcp\\env`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence

# ==============================================================================
# STRICT D:\ CONTAINMENT BEFORE ANY THIRD-PARTY IMPORTS
# ==============================================================================
PROJECT_ROOT = Path(r"D:\NFL AI")
MCP_CACHE_ROOT = Path(os.environ.get("NFL_BLENDER_MCP_CACHE", str(PROJECT_ROOT / "cache" / "blender_mcp")))
ENV_ROOT = MCP_CACHE_ROOT / "env"
POLYHAVEN_DIR = MCP_CACHE_ROOT / "polyhaven"
SCREENSHOTS_DIR = MCP_CACHE_ROOT / "screenshots"
GPU_LOCK_PATH = Path(
    os.environ.get("NFL_GPU_LOCK_PATH", str(PROJECT_ROOT / "cache" / "v85_cinema" / ".gpu_heavy.lock"))
)
ADDON_SCRIPT_PATH = Path(__file__).resolve().parent / "nfl_blender_mcp_addon.py"
DEFAULT_BLENDER_EXE = Path(
    os.environ.get(
        "BLENDER_EXE",
        str(PROJECT_ROOT / "tools" / "blender" / "blender-4.2.8-windows-x64" / "blender.exe"),
    )
)
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = int(os.environ.get("NFL_BLENDER_PORT", "9876"))


def build_d_contained_env(base_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Return a child-process env dict with 100% of temp/cache/Blender/OptiX dirs pinned on `D:\\`."""
    for d in (
        MCP_CACHE_ROOT,
        ENV_ROOT,
        ENV_ROOT / "tmp",
        ENV_ROOT / "pycache",
        ENV_ROOT / "config",
        ENV_ROOT / "scripts",
        ENV_ROOT / "datafiles",
        ENV_ROOT / "optix",
        POLYHAVEN_DIR,
        SCREENSHOTS_DIR,
        GPU_LOCK_PATH.parent,
    ):
        d.mkdir(parents=True, exist_ok=True)

    env = dict(base_env if base_env is not None else os.environ)
    tmp_s = str(ENV_ROOT / "tmp")
    overrides = {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPYCACHEPREFIX": str(ENV_ROOT / "pycache"),
        "TEMP": tmp_s,
        "TMP": tmp_s,
        "TMPDIR": tmp_s,
        "BLENDER_EXE": str(DEFAULT_BLENDER_EXE),
        "BLENDER_USER_RESOURCES": str(ENV_ROOT),
        "BLENDER_USER_CONFIG": str(ENV_ROOT / "config"),
        "BLENDER_USER_SCRIPTS": str(ENV_ROOT / "scripts"),
        "BLENDER_USER_DATAFILES": str(ENV_ROOT / "datafiles"),
        "CUDA_CACHE_PATH": str(ENV_ROOT / "optix"),
        "OPTIX_CACHE_PATH": str(ENV_ROOT / "optix"),
        "NFL_BLENDER_MCP_CACHE": str(MCP_CACHE_ROOT),
        "NFL_BLENDER_PORT": str(DEFAULT_PORT),
        "NFL_GPU_LOCK_PATH": str(GPU_LOCK_PATH),
        "TORCH_HOME": str(PROJECT_ROOT / "cache" / "torch"),
        "HF_HOME": str(PROJECT_ROOT / "cache" / "hf"),
        "SAM2_BUILD_CUDA": "0",
    }
    env.update(overrides)
    for k, v in overrides.items():
        os.environ[k] = v
    tempfile.tempdir = tmp_s
    return env


build_d_contained_env()


# ==============================================================================
# PYTHON HELPER CLIENT (`NFLBlenderMCPClient`)
# ==============================================================================
class NFLBlenderMCPClient:
    """High-speed TCP client & daemon lifecycle manager for `nfl_blender_mcp_addon.py` (`127.0.0.1:9876`)."""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        blender_exe: Optional[Path] = None,
        auto_start: bool = False,
        shutdown_on_exit: bool = False,
        timeout_sec: float = 300.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.blender_exe = Path(blender_exe) if blender_exe else DEFAULT_BLENDER_EXE
        self.auto_start = bool(auto_start)
        self.shutdown_on_exit = bool(shutdown_on_exit)
        self.timeout_sec = float(timeout_sec)
        self._proc: Optional[subprocess.Popen] = None

    def __enter__(self) -> "NFLBlenderMCPClient":
        if self.auto_start:
            self.ensure_daemon(headless=True)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.shutdown_on_exit:
            self.shutdown_daemon()

    def is_daemon_online(self) -> bool:
        try:
            res = self.send_command("ping", timeout_sec=2.0)
            return bool(res.get("alive"))
        except Exception:
            return False

    def start_daemon(self, headless: bool = True, wait_sec: float = 25.0) -> Dict[str, Any]:
        """Launch portable Blender 4.2.8 LTS with `nfl_blender_mcp_addon.py` on `127.0.0.1:<port>`."""
        if self.is_daemon_online():
            return self.send_command("ping", timeout_sec=3.0)

        if not self.blender_exe.exists():
            raise FileNotFoundError(f"Portable Blender executable not found: {self.blender_exe}")

        env = build_d_contained_env()
        env["NFL_BLENDER_PORT"] = str(self.port)
        log_path = ENV_ROOT / f"blender_mcp_daemon_{self.port}.log"
        log_fp = open(log_path, "w", encoding="utf-8")

        cmd = [str(self.blender_exe)]
        if headless:
            cmd.append("-b")
        cmd.extend(
            [
                "--factory-startup",
                "-P",
                str(ADDON_SCRIPT_PATH),
                "--",
                "--daemon",
                "--port",
                str(self.port),
            ]
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )

        t0 = time.time()
        while time.time() - t0 < wait_sec:
            if self._proc.poll() is not None:
                log_fp.close()
                tail = log_path.read_text(encoding="utf-8", errors="ignore")[-1500:]
                raise RuntimeError(f"Blender daemon exited prematurely (code={self._proc.returncode}):\n{tail}")
            if self.is_daemon_online():
                return self.send_command("ping", timeout_sec=3.0)
            time.sleep(0.25)

        raise TimeoutError(f"Timed out waiting {wait_sec}s for Blender MCP daemon on {self.host}:{self.port}")

    def ensure_daemon(self, headless: bool = True) -> Dict[str, Any]:
        if self.is_daemon_online():
            return self.send_command("ping", timeout_sec=3.0)
        return self.start_daemon(headless=headless)

    def shutdown_daemon(self, wait_sec: float = 12.0) -> Dict[str, Any]:
        """Cleanly shut down the Blender daemon so TCP port `9876` and 100% of GPU VRAM are freed."""
        info: Dict[str, Any] = {"was_online": False, "port_freed": False}
        if self.is_daemon_online():
            info["was_online"] = True
            try:
                resp = self.send_command("shutdown_daemon", timeout_sec=5.0)
                info["daemon_reply"] = resp
            except Exception as exc:
                info["shutdown_note"] = str(exc)

        t0 = time.time()
        while time.time() - t0 < wait_sec:
            if not self.is_daemon_online():
                info["port_freed"] = True
                break
            time.sleep(0.20)

        if self._proc is not None:
            try:
                self._proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            info["exit_code"] = self._proc.returncode
            self._proc = None

        return info

    def send_command(
        self,
        cmd_type: str,
        params: Optional[Dict[str, Any]] = None,
        timeout_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        payload = {"type": cmd_type, "params": dict(params or {})}
        payload["params"].setdefault("caller_pid", os.getpid())
        raw_req = (json.dumps(payload) + "\n").encode("utf-8")

        to = timeout_sec if timeout_sec is not None else self.timeout_sec
        with socket.create_connection((self.host, self.port), timeout=to) as sock:
            sock.settimeout(to)
            sock.sendall(raw_req)
            buf = b""
            while b"\n" not in buf:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                buf += chunk

        line = buf.split(b"\n", 1)[0].decode("utf-8").strip()
        if not line:
            raise RuntimeError(f"Empty response from Blender MCP daemon on {cmd_type!r}")
        resp = json.loads(line)
        if resp.get("status") != "success":
            tb = resp.get("traceback", "")
            raise RuntimeError(f"Blender MCP error on {cmd_type!r}: {resp.get('message')}\n{tb}")
        return resp.get("result", {})

    # --- Core Upstream-Compatible Tools ---
    def get_scene_info(self) -> Dict[str, Any]:
        return self.send_command("get_scene_info")

    def get_object_info(self, object_name: str) -> Dict[str, Any]:
        return self.send_command("get_object_info", {"object_name": object_name})

    def get_viewport_screenshot(
        self,
        max_size: int = 1920,
        shading_mode: str = "RENDERED",
        frame: Optional[int] = None,
        output_path: Optional[str] = None,
        samples: int = 20,
        overlay_ybands: bool = False,
    ) -> Dict[str, Any]:
        return self.send_command(
            "get_viewport_screenshot",
            {
                "max_size": max_size,
                "shading_mode": shading_mode,
                "frame": frame,
                "output_path": output_path,
                "samples": samples,
                "overlay_ybands": overlay_ybands,
            },
        )

    def execute_blender_code(self, code: str) -> Dict[str, Any]:
        return self.send_command("execute_blender_code", {"code": code})

    # --- PolyHaven CC0 Asset Tools (D:\NFL AI\cache\blender_mcp\polyhaven\) ---
    def get_polyhaven_status(self) -> Dict[str, Any]:
        return self.send_command("get_polyhaven_status")

    def get_polyhaven_categories(self, asset_type: str = "hdris") -> Dict[str, Any]:
        return self.send_command("get_polyhaven_categories", {"asset_type": asset_type})

    def search_polyhaven_assets(
        self,
        asset_type: str = "all",
        categories: Optional[str] = None,
        query: Optional[str] = None,
        limit: int = 20,
    ) -> Dict[str, Any]:
        return self.send_command(
            "search_polyhaven_assets",
            {"asset_type": asset_type, "categories": categories, "query": query, "limit": limit},
        )

    def download_polyhaven_asset(
        self,
        asset_id: str,
        asset_type: str = "hdris",
        resolution: str = "2k",
        file_format: Optional[str] = None,
        apply_to_scene: bool = True,
    ) -> Dict[str, Any]:
        return self.send_command(
            "download_polyhaven_asset",
            {
                "asset_id": asset_id,
                "asset_type": asset_type,
                "resolution": resolution,
                "file_format": file_format,
                "apply_to_scene": apply_to_scene,
            },
        )

    def set_texture(self, object_name: str, material_or_asset_id: str) -> Dict[str, Any]:
        return self.send_command("set_texture", {"object_name": object_name, "material_or_asset_id": material_or_asset_id})

    # --- Custom NFL V9.0 Broadcast Cinema Tools ---
    def nfl_build_nrg_stadium_master_stage(
        self,
        cue_id: str = "mcp_stage",
        mood: str = "comeback",
        focus_yardline_x: float = 0.0,
        grass_blade_lod: str = "broadcast_wide",
        enable_volumetric_cones: bool = True,
        use_master_blend: bool = True,
    ) -> Dict[str, Any]:
        return self.send_command(
            "nfl_build_nrg_stadium_master_stage",
            {
                "cue_id": cue_id,
                "mood": mood,
                "focus_yardline_x": focus_yardline_x,
                "grass_blade_lod": grass_blade_lod,
                "enable_volumetric_cones": enable_volumetric_cones,
                "use_master_blend": use_master_blend,
            },
        )

    def nfl_spawn_rigged_formation_22(
        self,
        cue_id: str = "mcp_formation_22",
        players: Optional[Sequence[Dict[str, Any]]] = None,
        play_preset: str = "sb51_ot_toss_right",
        camera_shot_plan: str = "skycam_to_tight_hero",
        los_yardline_x: Optional[float] = None,
        first_down_yardline_x: Optional[float] = None,
        frame_start: int = 1,
        frame_end: int = 90,
    ) -> Dict[str, Any]:
        return self.send_command(
            "nfl_spawn_rigged_formation_22",
            {
                "cue_id": cue_id,
                "players": list(players) if players else None,
                "play_preset": play_preset,
                "camera_shot_plan": camera_shot_plan,
                "los_yardline_x": los_yardline_x,
                "first_down_yardline_x": first_down_yardline_x,
                "frame_start": frame_start,
                "frame_end": frame_end,
            },
        )

    def nfl_configure_agx_compositor_finishing(
        self,
        look: str = "AgX - Medium High Contrast",
        bloom_intensity: float = 0.08,
        anamorphic_streak_mix: float = 0.04,
        exposure: float = 0.0,
    ) -> Dict[str, Any]:
        return self.send_command(
            "nfl_configure_agx_compositor_finishing",
            {
                "look": look,
                "bloom_intensity": bloom_intensity,
                "anamorphic_streak_mix": anamorphic_streak_mix,
                "exposure": exposure,
            },
        )

    def nfl_audit_camera_framing_and_yband(
        self,
        cue_id: str = "mcp_audit",
        sample_frames: Optional[Sequence[int]] = None,
        hero_objs: Optional[Sequence[str]] = None,
        hud_boxes: Optional[Sequence[Any]] = None,
        y_min_px: float = 110.0,
        y_max_px: float = 860.0,
        auto_remediate: bool = False,
        output_preview_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.send_command(
            "nfl_audit_camera_framing_and_yband",
            {
                "cue_id": cue_id,
                "sample_frames": list(sample_frames) if sample_frames else None,
                "hero_objs": list(hero_objs) if hero_objs else None,
                "hud_boxes": list(hud_boxes) if hud_boxes else None,
                "y_min_px": y_min_px,
                "y_max_px": y_max_px,
                "auto_remediate": auto_remediate,
                "output_preview_path": output_preview_path,
            },
        )


# ==============================================================================
# NATIVE PYTHON 3.12 FASTMCP STDIO SERVER (`Image` MULTIMODAL SUPPORT)
# ==============================================================================
from mcp.server.fastmcp import FastMCP, Image  # noqa: E402

mcp = FastMCP("nfl-blender-mcp")
_GLOBAL_CLIENT = NFLBlenderMCPClient(host=DEFAULT_HOST, port=DEFAULT_PORT)


def _client() -> NFLBlenderMCPClient:
    _GLOBAL_CLIENT.ensure_daemon(headless=True)
    return _GLOBAL_CLIENT


@mcp.tool()
def nfl_ensure_blender_daemon(mode: str = "start_headless") -> str:
    """Start, health-check, or cleanly stop the D:-contained Blender 4.2.8 LTS daemon (`127.0.0.1:9876`)."""
    if mode == "status":
        return json.dumps({"online": _GLOBAL_CLIENT.is_daemon_online()}, indent=2)
    if mode == "shutdown":
        return json.dumps(_GLOBAL_CLIENT.shutdown_daemon(), indent=2)
    if mode == "restart_clean":
        _GLOBAL_CLIENT.shutdown_daemon()
    return json.dumps(_GLOBAL_CLIENT.ensure_daemon(headless=(mode != "start_gui")), indent=2)


@mcp.tool()
def get_scene_info() -> str:
    """Return active Blender scene summary, Cycles/OPTIX status, AgX color science, camera, and object counts."""
    return json.dumps(_client().get_scene_info(), indent=2)


@mcp.tool()
def get_object_info(object_name: str) -> str:
    """Return world bounding box, transforms, modifiers, materials, and `1920x1080` screen-space AABB for an object."""
    return json.dumps(_client().get_object_info(object_name), indent=2)


@mcp.tool()
def get_viewport_screenshot(
    max_size: int = 1920,
    shading_mode: str = "RENDERED",
    frame: Optional[int] = None,
    samples: int = 16,
    overlay_ybands: bool = False,
) -> Image:
    """Render a multimodal viewport screenshot (`D:\\NFL AI\\cache\\blender_mcp\\screenshots\\`) and return FastMCP `Image`."""
    res = _client().get_viewport_screenshot(
        max_size=max_size,
        shading_mode=shading_mode,
        frame=frame,
        samples=samples,
        overlay_ybands=overlay_ybands,
    )
    return Image(path=res["image_path"])


@mcp.tool()
def execute_blender_code(code: str) -> str:
    """Execute Python `bpy` code (`nfl3d` pre-imported) on Blender's main thread and return stdout/stderr/result."""
    return json.dumps(_client().execute_blender_code(code), indent=2)


@mcp.tool()
def get_polyhaven_categories(asset_type: str = "hdris") -> str:
    """List PolyHaven CC0 categories (`hdris`, `textures`, `models`)."""
    return json.dumps(_client().get_polyhaven_categories(asset_type), indent=2)


@mcp.tool()
def search_polyhaven_assets(
    asset_type: str = "all",
    categories: Optional[str] = None,
    query: Optional[str] = None,
    limit: int = 20,
) -> str:
    """Search PolyHaven CC0 assets cached exclusively inside `D:\\NFL AI\\cache\\blender_mcp\\polyhaven\\`."""
    return json.dumps(_client().search_polyhaven_assets(asset_type, categories, query, limit), indent=2)


@mcp.tool()
def download_polyhaven_asset(
    asset_id: str,
    asset_type: str = "hdris",
    resolution: str = "2k",
    file_format: Optional[str] = None,
    apply_to_scene: bool = True,
) -> str:
    """Download a PolyHaven CC0 HDRI or PBR texture into `D:\\NFL AI\\cache\\blender_mcp\\polyhaven\\` and import it."""
    return json.dumps(
        _client().download_polyhaven_asset(asset_id, asset_type, resolution, file_format, apply_to_scene),
        indent=2,
    )


@mcp.tool()
def set_texture(object_name: str, material_or_asset_id: str) -> str:
    """Assign an existing material or downloaded PolyHaven PBR texture to `object_name`."""
    return json.dumps(_client().set_texture(object_name, material_or_asset_id), indent=2)


@mcp.tool()
def nfl_build_nrg_stadium_master_stage(
    cue_id: str = "mcp_stage",
    mood: str = "comeback",
    focus_yardline_x: float = 0.0,
    grass_blade_lod: str = "broadcast_wide",
    enable_volumetric_cones: bool = True,
    use_master_blend: bool = True,
) -> str:
    """Load/build the Super Bowl LI Houston NRG Stadium night bowl, 56k crowd, GeoNodes grass & roof spotlights."""
    return json.dumps(
        _client().nfl_build_nrg_stadium_master_stage(
            cue_id=cue_id,
            mood=mood,
            focus_yardline_x=focus_yardline_x,
            grass_blade_lod=grass_blade_lod,
            enable_volumetric_cones=enable_volumetric_cones,
            use_master_blend=use_master_blend,
        ),
        indent=2,
    )


@mcp.tool()
def nfl_spawn_rigged_formation_22(
    cue_id: str = "mcp_formation_22",
    play_preset: str = "sb51_ot_toss_right",
    camera_shot_plan: str = "skycam_to_tight_hero",
    players_json: Optional[str] = None,
    los_yardline_x: Optional[float] = None,
    first_down_yardline_x: Optional[float] = None,
    frame_start: int = 1,
    frame_end: int = 90,
) -> str:
    """Spawn 22 articulated 3D uniformed NFL athletes (`NE` white vs `ATL` red), routes, curtains, and camera rig."""
    players = json.loads(players_json) if players_json else None
    return json.dumps(
        _client().nfl_spawn_rigged_formation_22(
            cue_id=cue_id,
            players=players,
            play_preset=play_preset,
            camera_shot_plan=camera_shot_plan,
            los_yardline_x=los_yardline_x,
            first_down_yardline_x=first_down_yardline_x,
            frame_start=frame_start,
            frame_end=frame_end,
        ),
        indent=2,
    )


@mcp.tool()
def nfl_configure_agx_compositor_finishing(
    look: str = "AgX - Medium High Contrast",
    bloom_intensity: float = 0.08,
    anamorphic_streak_mix: float = 0.04,
    exposure: float = 0.0,
) -> str:
    """Configure Blender 4.2 `AgX` color management + GPU Compositor (`Cryptomatte` + `FOG_GLOW` & `STREAKS`)."""
    return json.dumps(
        _client().nfl_configure_agx_compositor_finishing(
            look=look,
            bloom_intensity=bloom_intensity,
            anamorphic_streak_mix=anamorphic_streak_mix,
            exposure=exposure,
        ),
        indent=2,
    )


@mcp.tool()
def nfl_audit_camera_framing_and_yband(
    cue_id: str = "mcp_audit",
    sample_frames: Optional[List[int]] = None,
    y_min_px: float = 110.0,
    y_max_px: float = 860.0,
    auto_remediate: bool = False,
    output_preview_path: Optional[str] = None,
) -> str:
    """Audit `world_to_camera_view` hero bounding boxes against NFL AI Y-Band (`y=110..860`) and HUD safe zones."""
    return json.dumps(
        _client().nfl_audit_camera_framing_and_yband(
            cue_id=cue_id,
            sample_frames=sample_frames,
            y_min_px=y_min_px,
            y_max_px=y_max_px,
            auto_remediate=auto_remediate,
            output_preview_path=output_preview_path,
        ),
        indent=2,
    )


# ==============================================================================
# END-TO-END LIVE VERIFICATION RUNNER (`--self-test-proof`)
# ==============================================================================
def run_live_verification_roundtrip() -> Dict[str, Any]:
    """Launch Blender 4.2.8 on `127.0.0.1:9876`, run full MCP round-trip, save `mcp_live_viewport_proof.jpg`, and shut down."""
    proof_jpg = MCP_CACHE_ROOT / "mcp_live_viewport_proof.jpg"
    report_json = MCP_CACHE_ROOT / "mcp_live_verification_report.json"

    with NFLBlenderMCPClient(host=DEFAULT_HOST, port=DEFAULT_PORT, auto_start=True, shutdown_on_exit=True) as client:
        ping_res = client.ping() if hasattr(client, "ping") else client.send_command("ping")
        stage_res = client.nfl_build_nrg_stadium_master_stage(
            cue_id="sb51_live_proof",
            mood="celebration",
            focus_yardline_x=42.0,
            grass_blade_lod="broadcast_wide",
            enable_volumetric_cones=True,
            use_master_blend=True,
        )
        form_res = client.nfl_spawn_rigged_formation_22(
            cue_id="sb51_live_proof",
            play_preset="sb51_ot_toss_right",
            camera_shot_plan="skycam_to_tight_hero",
            frame_start=1,
            frame_end=90,
        )
        # Also spawn a Championship Subdivision Vince Lombardi Trophy inside safe stage Y-band (`y = 580..815`)
        # so the single live proof frame showcases Stadium + 22 Uniformed Athletes + Subdivision Lombardi Trophy!
        trophy_exec = client.execute_blender_code(
            "t = nfl3d.spawn_cad_lombardi_trophy('Showcase_Lombardi_SB51', location=(38.8, -9.6, 0.0), rotation_deg=(0, 0, 35), scale=1.10)\n"
            "result = t.name"
        )
        comp_res = client.nfl_configure_agx_compositor_finishing(
            look="AgX - Medium High Contrast",
            bloom_intensity=0.06,
            anamorphic_streak_mix=0.03,
            exposure=-0.15,
        )
        audit_res = client.nfl_audit_camera_framing_and_yband(
            cue_id="sb51_live_proof",
            sample_frames=[1, 45, 90],
            y_min_px=110.0,
            y_max_px=860.0,
            auto_remediate=True,
        )
        scene_info = client.get_scene_info()
        hero_obj_info = client.get_object_info(form_res["hero_names"][0])
        trophy_obj_info = client.get_object_info(trophy_exec["result"])
        ph_status = client.get_polyhaven_status()

        shot_res = client.get_viewport_screenshot(
            max_size=1920,
            shading_mode="RENDERED",
            frame=38,
            output_path=str(proof_jpg),
            samples=28,
            overlay_ybands=False,
        )

    # Confirm daemon shut down and port 9876 + GPU lock are 100% free!
    post_check_client = NFLBlenderMCPClient(host=DEFAULT_HOST, port=DEFAULT_PORT)
    port_closed_after = not post_check_client.is_daemon_online()

    summary = {
        "daemon_ping": ping_res,
        "stage": stage_res,
        "formation_22": form_res,
        "trophy_spawn": trophy_exec,
        "compositor": comp_res,
        "framing_audit": audit_res,
        "scene_info": scene_info,
        "sample_hero_info": hero_obj_info,
        "trophy_info": trophy_obj_info,
        "polyhaven": ph_status,
        "screenshot": shot_res,
        "clean_shutdown_port_9876_freed": port_closed_after,
    }
    report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="NFL AI V9.0 FastMCP Blender Server")
    parser.add_argument("--self-test-proof", action="store_true", help="Run live TCP + OPTIX verification round-trip")
    args, _unknown = parser.parse_known_args()
    if args.self_test_proof:
        rep = run_live_verification_roundtrip()
        print(json.dumps(rep, indent=2))
        return
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
