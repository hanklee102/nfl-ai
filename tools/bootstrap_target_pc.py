#!/usr/bin/env python3
"""Target-PC Bootstrap Installer & Hardware-Aware Verifier for NFL AI V7.8.

Designed to be executed on a destination Windows workstation (either manually or by
Antigravity) after extracting `NFL_AI_Full_Offline_Bundle_v78.zip` to `D:\\NFL AI`.

Features:
  - Strict D:\\ / PROJECT_ROOT cache containment BEFORE any third-party imports
    (0 bytes leaked to C:\\Temp or C:\\Users\\...\\AppData).
  - Automatic GPU & Compute Capability probing (`nvidia-smi`):
      * Selects CPU-only PyTorch wheels on GPUs lacking sm_75+ or < 5.5 GB VRAM
        (e.g., NVIDIA GeForce GTX 750 Ti 2 GB sm_50 on DESKTOP-4FEPAEL).
      * Selects CUDA PyTorch wheels on RTX / Turing+ GPUs with >= 5.5 GB VRAM.
  - Idempotent Antigravity plugin, rules, and MCP configuration installation
    without clobbering existing global user rules or unrelated MCP servers.
  - Safe Windows Node.js dependency restore (`npm.cmd ci`) inside `remotion_studio/`.
  - End-to-end verification (`install_sports_arsenal.py --verify`, unit tests,
    `.env` presence check, and `stop_cache_guard.py`).

Usage:
    python "D:\\NFL AI\\tools\\bootstrap_target_pc.py" --dry-run
    python "D:\\NFL AI\\tools\\bootstrap_target_pc.py" --install-all
    python "D:\\NFL AI\\tools\\bootstrap_target_pc.py" --install-all --force-cpu-torch
    python "D:\\NFL AI\\tools\\bootstrap_target_pc.py" --verify-only
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

# =============================================================================
# 1. STRICT PROJECT_ROOT / D:\ DRIVE CONTAINMENT BEFORE THIRD-PARTY IMPORTS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_ROOT = PROJECT_ROOT / "cache"

ENSURED_DIRS: Tuple[Path, ...] = (
    CACHE_ROOT,
    CACHE_ROOT / "temp",
    CACHE_ROOT / "pip",
    CACHE_ROOT / "npm",
    CACHE_ROOT / "hf",
    CACHE_ROOT / "torch",
    CACHE_ROOT / "xdg",
    CACHE_ROOT / "browsers",
    CACHE_ROOT / "nflverse",
    CACHE_ROOT / "matplotlib",
    CACHE_ROOT / "fontconfig",
    CACHE_ROOT / "pycache",
    CACHE_ROOT / "video_chunks",
    PROJECT_ROOT / "output",
    PROJECT_ROOT / "logs",
    PROJECT_ROOT / "test_tmp",
)


def enforce_cache_containment() -> Dict[str, str]:
    """Create required workspace directories and pin all cache/temp env vars."""
    for d in ENSURED_DIRS:
        d.mkdir(parents=True, exist_ok=True)

    temp_dir = str(CACHE_ROOT / "temp")
    env_overrides = {
        "TEMP": temp_dir,
        "TMP": temp_dir,
        "TMPDIR": temp_dir,
        "PIP_CACHE_DIR": str(CACHE_ROOT / "pip"),
        "PIP_USER": "0",
        "HF_HOME": str(CACHE_ROOT / "hf"),
        "HUGGINGFACE_HUB_CACHE": str(CACHE_ROOT / "hf" / "hub"),
        "TRANSFORMERS_CACHE": str(CACHE_ROOT / "hf" / "hub"),
        "TORCH_HOME": str(CACHE_ROOT / "torch"),
        "TORCH_EXTENSIONS_DIR": str(CACHE_ROOT / "torch" / "extensions"),
        "NFLREADPY_CACHE_DIR": str(CACHE_ROOT / "nflverse"),
        "MPLCONFIGDIR": str(CACHE_ROOT / "matplotlib"),
        "FONTCONFIG_PATH": str(CACHE_ROOT / "fontconfig"),
        "npm_config_cache": str(CACHE_ROOT / "npm"),
        "npm_config_update_notifier": "false",
        "XDG_CACHE_HOME": str(CACHE_ROOT / "xdg"),
        "PUPPETEER_CACHE_DIR": str(CACHE_ROOT / "browsers"),
        "PYTHONPYCACHEPREFIX": str(CACHE_ROOT / "pycache"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
        "SAM2_BUILD_CUDA": "0",
        "NFL_PROJECT_ROOT": str(PROJECT_ROOT),
        "NFL_CACHE_DIR": str(CACHE_ROOT),
    }
    for k, v in env_overrides.items():
        os.environ[k] = v
    tempfile.tempdir = temp_dir
    if hasattr(sys, "pycache_prefix"):
        sys.pycache_prefix = str(CACHE_ROOT / "pycache")
    return env_overrides


ENV_OVERRIDES = enforce_cache_containment()

CANONICAL_D_ROOT = Path(r"D:\NFL AI")
TORCH_CPU_INDEX_URL = "https://download.pytorch.org/whl/cpu"
CHROME_DEFAULT_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _log(msg: str) -> None:
    print(f"[NFL-BOOTSTRAP] {msg}", flush=True)


def _warn(msg: str) -> None:
    print(f"[NFL-BOOTSTRAP][WARN] {msg}", flush=True)


def _run_cmd(
    cmd: List[str],
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    timeout: int = 1800,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    merged_env.update(ENV_OVERRIDES)
    if env:
        merged_env.update(env)
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=merged_env,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        capture_output=capture,
    )


# =============================================================================
# 2. PATH, HARDWARE & PREREQUISITE INSPECTION
# =============================================================================

class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _get_system_ram_gb() -> Optional[float]:
    if os.name != "nt":
        return None
    try:
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(stat.ullTotalPhys / (1024 ** 3), 2)
    except Exception:
        return None
    return None


def _probe_tool_version(cmd: List[str]) -> Optional[str]:
    try:
        res = _run_cmd(cmd, timeout=15, capture=True)
        if res.returncode == 0:
            line = (res.stdout or res.stderr or "").strip().splitlines()
            return line[0].strip() if line else "ok"
    except Exception:
        return None
    return None


def _probe_nvidia_gpu() -> Dict[str, Any]:
    """Query NVIDIA GPU name, VRAM (MB), and compute capability via nvidia-smi."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return {"detected": False, "gpus": [], "reason": "nvidia-smi not found on PATH"}

    try:
        res = _run_cmd(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            timeout=15,
            capture=True,
        )
        if res.returncode != 0 or not (res.stdout or "").strip():
            return {
                "detected": False,
                "gpus": [],
                "reason": (res.stderr or res.stdout or "nvidia-smi failed").strip(),
            }
        gpus: List[Dict[str, Any]] = []
        for raw_line in res.stdout.strip().splitlines():
            parts = [p.strip() for p in raw_line.split(",")]
            if len(parts) < 2:
                continue
            name = parts[0]
            try:
                vram_mb = int(float(parts[1]))
            except ValueError:
                vram_mb = 0
            cap_str = parts[2] if len(parts) >= 3 else ""
            try:
                cap_float = float(cap_str)
            except ValueError:
                cap_float = 0.0
            gpus.append(
                {
                    "name": name,
                    "vram_mb": vram_mb,
                    "compute_cap": cap_str,
                    "compute_cap_num": cap_float,
                }
            )
        return {"detected": len(gpus) > 0, "gpus": gpus, "reason": "ok" if gpus else "no gpu rows"}
    except Exception as exc:
        return {"detected": False, "gpus": [], "reason": str(exc)}


def _probe_installed_torch() -> Dict[str, Any]:
    """Probe installed torch/torchvision in a child process (avoids locking DLLs on Windows)."""
    code = (
        "import json; "
        "out={'installed':False}; "
        "\ntry:\n"
        " import torch\n"
        " out={'installed':True,'version':getattr(torch,'__version__',''),'cuda':getattr(torch.version,'cuda',None),'cuda_available':bool(torch.cuda.is_available())}\n"
        "except Exception as e:\n"
        " out={'installed':False,'error':str(e)}\n"
        "print(json.dumps(out))"
    )
    try:
        res = _run_cmd([sys.executable, "-c", code], timeout=30, capture=True)
        if res.returncode == 0 and res.stdout.strip():
            return json.loads(res.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return {"installed": False, "error": str(exc)}
    return {"installed": False, "error": "probe failed"}


def detect_hardware_and_prereqs(force_cpu_torch: bool = False) -> Dict[str, Any]:
    """Inspect workspace path, drive free space, CLI tools, CPU/RAM, and GPU suitability."""
    _log("=== Step 1: Checking Paths, Prerequisites & Hardware ===")

    is_canonical_root = PROJECT_ROOT.resolve() == CANONICAL_D_ROOT.resolve()
    if not is_canonical_root:
        _warn(
            f"Workspace root is '{PROJECT_ROOT}', NOT canonical 'D:\\NFL AI'. "
            "Some legacy modules reference 'D:\\NFL AI' by default; moving/extracting to D:\\NFL AI is strongly recommended."
        )

    usage = shutil.disk_usage(str(PROJECT_ROOT))
    free_gb = round(usage.free / (1024 ** 3), 2)
    ram_gb = _get_system_ram_gb()
    cpu_cores = os.cpu_count() or 1

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 11)
    py_312 = (sys.version_info.major, sys.version_info.minor) == (3, 12)
    if not py_ok:
        _warn(f"Python {py_ver} detected; Python 3.12 (x64) is required for optimal compatibility.")
    elif not py_312:
        _warn(
            f"Python {py_ver} detected (bundled vendor_pkgs C-extensions target Python 3.12). "
            "Will re-verify/repair vendor_pkgs if needed."
        )

    node_exe = shutil.which("node")
    npm_cmd = shutil.which("npm.cmd") or shutil.which("npm")
    ffmpeg_exe = shutil.which("ffmpeg")
    ffprobe_exe = shutil.which("ffprobe")
    chrome_exe = str(CHROME_DEFAULT_PATH) if CHROME_DEFAULT_PATH.is_file() else (
        shutil.which("chrome") or shutil.which("chrome.exe") or ""
    )

    node_ver = _probe_tool_version([node_exe, "--version"]) if node_exe else None
    npm_ver = _probe_tool_version([npm_cmd, "--version"]) if npm_cmd else None
    ffmpeg_ver = _probe_tool_version([ffmpeg_exe, "-version"]) if ffmpeg_exe else None

    gpu_info = _probe_nvidia_gpu()
    primary_gpu = gpu_info["gpus"][0] if gpu_info["gpus"] else None

    if force_cpu_torch:
        torch_mode = "cpu"
        torch_reason = "--force-cpu-torch flag set"
    elif not primary_gpu:
        torch_mode = "cpu"
        torch_reason = f"No NVIDIA GPU active ({gpu_info.get('reason', 'not detected')})"
    else:
        cap = primary_gpu["compute_cap_num"]
        vram_mb = primary_gpu["vram_mb"]
        if cap < 7.5 or vram_mb < 5500:
            torch_mode = "cpu"
            torch_reason = (
                f"GPU '{primary_gpu['name']}' (VRAM={vram_mb} MB, compute_cap={primary_gpu['compute_cap'] or 'unknown'}) "
                "does not meet CUDA sm_75+ / >=5.5 GB VRAM threshold. Selecting CPU-only PyTorch."
            )
        else:
            torch_mode = "cuda"
            torch_reason = (
                f"GPU '{primary_gpu['name']}' (VRAM={vram_mb} MB, compute_cap={primary_gpu['compute_cap']}) "
                "supports modern CUDA workflows."
            )

    current_torch = _probe_installed_torch()

    report: Dict[str, Any] = {
        "project_root": str(PROJECT_ROOT),
        "is_canonical_d_root": is_canonical_root,
        "disk_free_gb": free_gb,
        "cpu_logical_cores": cpu_cores,
        "ram_gb": ram_gb,
        "python": {
            "executable": sys.executable,
            "version": py_ver,
            "ok_min_311": py_ok,
            "matches_312_vendor_pkgs": py_312,
        },
        "tools": {
            "node": {"path": node_exe, "version": node_ver},
            "npm": {"path": npm_cmd, "version": npm_ver},
            "ffmpeg": {"path": ffmpeg_exe, "version": ffmpeg_ver},
            "ffprobe": {"path": ffprobe_exe},
            "chrome": {"path": chrome_exe or None},
        },
        "gpu": gpu_info,
        "torch_mode": torch_mode,
        "torch_mode_reason": torch_reason,
        "current_torch": current_torch,
    }

    _log(f"Project Root : {PROJECT_ROOT} (canonical={is_canonical_root})")
    _log(f"Drive Free   : {free_gb} GB | CPU cores: {cpu_cores} | RAM: {ram_gb} GB")
    _log(f"Python       : {py_ver} ({sys.executable})")
    _log(f"Node / npm   : {node_ver or 'MISSING'} / {npm_ver or 'MISSING'}")
    _log(f"FFmpeg/Chrome: {'OK' if ffmpeg_exe else 'MISSING'} / {'OK' if chrome_exe else 'MISSING'}")
    _log(f"PyTorch Mode : {torch_mode.upper()} -> {torch_reason}")
    if torch_mode == "cpu":
        _warn(
            "CPU/Hybrid Mode Active: Use '--cpu --workers 2' for local 1-hour rendering "
            "(run_nfl_video_producer.py) and 'python tools/colab_offload_pack.py --v6-pack' "
            "for heavy GPU CV / Practical-RIFE / Blender Cycles workloads."
        )
    return report


# =============================================================================
# 3. ANTIGRAVITY PLUGIN, GLOBAL RULES & MCP REGISTRATION
# =============================================================================

def _replace_canonical_paths_in_obj(obj: Any, target_root: str) -> Any:
    if isinstance(obj, str):
        return obj.replace("D:\\NFL AI", target_root).replace("D:/NFL AI", target_root.replace("\\", "/"))
    if isinstance(obj, list):
        return [_replace_canonical_paths_in_obj(x, target_root) for x in obj]
    if isinstance(obj, dict):
        return {k: _replace_canonical_paths_in_obj(v, target_root) for k, v in obj.items()}
    return obj


def install_antigravity_assets(dry_run: bool = False) -> Dict[str, Any]:
    """Install bundled Antigravity plugin, rules, and non-destructively merge MCP configs."""
    _log("=== Step 2: Installing Antigravity Plugin, Rules & MCP Configs ===")
    bundle_dir = PROJECT_ROOT / "antigravity_bundle"
    gemini_cfg = Path.home() / ".gemini" / "config"
    actions: Dict[str, Any] = {
        "bundle_present": bundle_dir.is_dir(),
        "plugin_installed": False,
        "rules_action": "skipped",
        "workspace_mcp_patched": False,
        "global_mcp_merged_keys": [],
    }

    if not bundle_dir.is_dir():
        _warn(f"Bundle directory not found: {bundle_dir}. Skipping Antigravity bundle install.")
        return actions

    # 3a. Plugin: nfl-broadcast-engine
    src_plugin = bundle_dir / "plugins" / "nfl-broadcast-engine"
    dst_plugin = gemini_cfg / "plugins" / "nfl-broadcast-engine"
    if src_plugin.is_dir():
        _log(f"Plugin: {src_plugin} -> {dst_plugin}")
        if not dry_run:
            dst_plugin.parent.mkdir(parents=True, exist_ok=True)
            if dst_plugin.exists():
                shutil.rmtree(dst_plugin)
            shutil.copytree(src_plugin, dst_plugin)
        actions["plugin_installed"] = True
    else:
        _warn(f"Bundled plugin missing: {src_plugin}")

    # 3b. Global rules: AGENTS.md (non-clobbering)
    src_rules = bundle_dir / "global_rules" / "AGENTS.md"
    dst_rules_dir = gemini_cfg / "rules"
    dst_rules = dst_rules_dir / "AGENTS.md"
    dst_rules_alt = dst_rules_dir / "AGENTS_nfl_pure_gemini.md"
    if src_rules.is_file():
        if not dst_rules.exists():
            _log(f"Global Rules: {src_rules} -> {dst_rules}")
            if not dry_run:
                dst_rules_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_rules, dst_rules)
            actions["rules_action"] = f"installed:{dst_rules}"
        else:
            existing_text = dst_rules.read_text(encoding="utf-8", errors="ignore")
            new_text = src_rules.read_text(encoding="utf-8", errors="ignore")
            if existing_text.strip() == new_text.strip():
                _log(f"Global Rules already match {dst_rules}; leaving unchanged.")
                actions["rules_action"] = "already_identical"
            else:
                _warn(
                    f"Existing {dst_rules} differs; NOT overwriting! Writing {dst_rules_alt} alongside it."
                )
                if not dry_run:
                    dst_rules_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_rules, dst_rules_alt)
                actions["rules_action"] = f"side_by_side:{dst_rules_alt}"

    # 3c. Workspace .agents/mcp_config.json patch (update Python interpreter & root path)
    ws_mcp_path = PROJECT_ROOT / ".agents" / "mcp_config.json"
    if ws_mcp_path.is_file():
        try:
            ws_mcp = json.loads(ws_mcp_path.read_text(encoding="utf-8"))
            ws_mcp = _replace_canonical_paths_in_obj(ws_mcp, str(PROJECT_ROOT))
            blender_srv = ws_mcp.get("mcpServers", {}).get("nfl-blender-mcp")
            if isinstance(blender_srv, dict):
                blender_srv["command"] = sys.executable
            _log(f"Patching workspace MCP config ({ws_mcp_path}) -> python={sys.executable}")
            if not dry_run:
                ws_mcp_path.write_text(json.dumps(ws_mcp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            actions["workspace_mcp_patched"] = True
        except Exception as exc:
            _warn(f"Failed to patch {ws_mcp_path}: {exc}")

    # 3d. Non-destructive merge into ~/.gemini/config/mcp_config.json
    src_global_mcp = bundle_dir / "mcp_templates" / "global_mcp_nfl_servers.json"
    dst_global_mcp = gemini_cfg / "mcp_config.json"
    if src_global_mcp.is_file():
        try:
            tpl = json.loads(src_global_mcp.read_text(encoding="utf-8"))
            tpl = _replace_canonical_paths_in_obj(tpl, str(PROJECT_ROOT))
            tpl_servers = tpl.get("mcpServers", {})

            if dst_global_mcp.is_file():
                current_cfg = json.loads(dst_global_mcp.read_text(encoding="utf-8"))
            else:
                current_cfg = {}
            if not isinstance(current_cfg, dict):
                current_cfg = {}
            cur_servers = current_cfg.setdefault("mcpServers", {})

            added_keys: List[str] = []
            for key, srv_def in tpl_servers.items():
                if key not in cur_servers:
                    cur_servers[key] = srv_def
                    added_keys.append(key)

            if added_keys:
                _log(f"Merging missing MCP servers into {dst_global_mcp}: {added_keys}")
                if not dry_run:
                    dst_global_mcp.parent.mkdir(parents=True, exist_ok=True)
                    if dst_global_mcp.is_file():
                        shutil.copy2(dst_global_mcp, dst_global_mcp.with_suffix(".json.bak"))
                    dst_global_mcp.write_text(
                        json.dumps(current_cfg, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
            else:
                _log(f"Global MCP config ({dst_global_mcp}) already has all NFL MCP keys.")
            actions["global_mcp_merged_keys"] = added_keys
        except Exception as exc:
            _warn(f"Failed merging global MCP config: {exc}")

    return actions


# =============================================================================
# 4. PYTHON RUNTIME DEPENDENCIES & VENDORED ARSENAL
# =============================================================================

def _extract_unpinned_reqs(req_path: Path) -> List[str]:
    names: List[str] = []
    for raw in req_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        pkg = re.split(r"[=<>!~;\[]", line, maxsplit=1)[0].strip()
        if pkg:
            names.append(pkg)
    return names


def install_python_dependencies(
    hw_report: Dict[str, Any],
    dry_run: bool = False,
    skip_pip: bool = False,
) -> Dict[str, Any]:
    """Install requirements_core.txt, appropriate CPU/CUDA PyTorch, and verify arsenals."""
    _log("=== Step 3: Python Core Packages, PyTorch & Sports Arsenal ===")
    req_core = PROJECT_ROOT / "requirements_core.txt"
    torch_mode = hw_report["torch_mode"]
    current_torch = hw_report["current_torch"]
    result: Dict[str, Any] = {
        "requirements_core_installed": False,
        "torch_action": "none",
        "sports_arsenal_verified": False,
        "storyline_arsenal_verified": False,
    }

    if skip_pip:
        _log("Skipping pip package installation (--skip-pip).")
    else:
        # PyTorch CPU vs CUDA alignment FIRST so transitive deps (demucs/easyocr/lpips)
        # do not pull incompatible CUDA wheels before CPU PyTorch is installed.
        installed = bool(current_torch.get("installed"))
        cur_ver = str(current_torch.get("version") or "")
        cur_cuda = current_torch.get("cuda")

        if torch_mode == "cpu":
            needs_cpu_reinstall = (not installed) or (cur_cuda is not None) or ("+cu" in cur_ver)
            if needs_cpu_reinstall:
                cmd = [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "torch",
                    "torchvision",
                    "torchaudio",
                    "--index-url",
                    TORCH_CPU_INDEX_URL,
                ]
                if installed:
                    cmd.append("--force-reinstall")
                _log(f"Ensuring CPU-only PyTorch (current={cur_ver or 'none'}): {' '.join(cmd)}")
                if not dry_run:
                    res = _run_cmd(cmd, timeout=1800)
                    if res.returncode != 0:
                        raise RuntimeError(f"CPU PyTorch installation failed (exit={res.returncode}).")
                result["torch_action"] = "installed_cpu_reinstall" if installed else "installed_cpu"
            else:
                _log(f"Compatible CPU PyTorch already installed ({cur_ver}).")
                result["torch_action"] = f"kept_cpu:{cur_ver}"
        else:
            needs_cuda_install = (not installed) or (cur_cuda is None)
            if needs_cuda_install:
                cmd = [sys.executable, "-m", "pip", "install", "torch", "torchvision", "torchaudio"]
                _log(f"Ensuring CUDA PyTorch (current={cur_ver or 'none'}): {' '.join(cmd)}")
                if not dry_run:
                    res = _run_cmd(cmd, timeout=1800)
                    if res.returncode != 0:
                        raise RuntimeError(f"CUDA PyTorch installation failed (exit={res.returncode}).")
                result["torch_action"] = "installed_cuda"
            else:
                _log(f"CUDA PyTorch already installed ({cur_ver}, cuda={cur_cuda}).")
                result["torch_action"] = f"kept_cuda:{cur_ver}"

        if req_core.is_file():
            _log(f"Installing core packages from {req_core.name}...")
            if not dry_run:
                res = _run_cmd([sys.executable, "-m", "pip", "install", "-r", str(req_core)], timeout=1800)
                if res.returncode != 0:
                    _warn("Exact pinned pip install returned non-zero; retrying unpinned core package names...")
                    unpinned = _extract_unpinned_reqs(req_core)
                    if unpinned:
                        res2 = _run_cmd([sys.executable, "-m", "pip", "install", *unpinned], timeout=1800)
                        if res2.returncode != 0:
                            raise RuntimeError(f"pip install core requirements failed (exit={res2.returncode}).")
            result["requirements_core_installed"] = True
        else:
            _warn(f"Missing {req_core}; skipping core requirements install.")

    # Verify bundled sports & storyline arsenals
    def _verify_arsenal_script(script_path: Path, label: str) -> str:
        res = _run_cmd([sys.executable, str(script_path), "--verify"], timeout=300, capture=True)
        if res.returncode == 0:
            if res.stdout:
                print(res.stdout.strip())
            return "verified"
        combined = f"{res.stdout or ''}\n{res.stderr or ''}"
        only_cuda_error = (
            torch_mode == "cpu"
            and "CUDA verification failed: torch.cuda.is_available() is False" in combined
            and "C: drive containment violation" not in combined
            and combined.count("\n  - ") <= 1
        )
        if only_cuda_error:
            _log(f"{label}: all vendor_pkgs & D:\\ containment verified (CUDA=False expected in CPU mode).")
            return "verified_cpu_mode"
        return "failed"

    sports_installer = PROJECT_ROOT / "tools" / "install_sports_arsenal.py"
    if sports_installer.is_file():
        _log("Verifying 16-tool V6 Sports Arsenal (vendor_pkgs + tools/vendor)...")
        if not dry_run:
            status = _verify_arsenal_script(sports_installer, "Sports Arsenal")
            if status == "failed" and not skip_pip:
                _warn("Sports Arsenal --verify failed; running install_sports_arsenal.py to repair...")
                _run_cmd([sys.executable, str(sports_installer)], timeout=1800)
                status = _verify_arsenal_script(sports_installer, "Sports Arsenal")
            result["sports_arsenal_verified"] = status
            if status == "failed":
                _warn("Sports Arsenal verification reported missing/incompatible entries.")

    storyline_installer = PROJECT_ROOT / "tools" / "install_storyline_arsenal.py"
    if storyline_installer.is_file():
        _log("Verifying V8 Storyline Arsenal...")
        if not dry_run:
            status = _verify_arsenal_script(storyline_installer, "Storyline Arsenal")
            if status == "failed" and not skip_pip:
                _warn("Storyline Arsenal --verify failed; running install_storyline_arsenal.py to repair...")
                _run_cmd([sys.executable, str(storyline_installer)], timeout=1800)
                status = _verify_arsenal_script(storyline_installer, "Storyline Arsenal")
            result["storyline_arsenal_verified"] = status

    return result


# =============================================================================
# 5. REMOTION STUDIO (NODE / NPM.CMD CI)
# =============================================================================

def install_remotion_deps(dry_run: bool = False, skip_npm: bool = False) -> Dict[str, Any]:
    """Restore remotion_studio/node_modules using npm.cmd ci (bypassing npm.ps1)."""
    _log("=== Step 4: Remotion Studio Node.js Restore ===")
    studio_dir = PROJECT_ROOT / "remotion_studio"
    if skip_npm:
        _log("Skipping Remotion npm install (--skip-npm).")
        return {"status": "skipped"}
    if not (studio_dir / "package.json").is_file():
        _warn(f"Missing {studio_dir / 'package.json'}; skipping Remotion setup.")
        return {"status": "missing_package_json"}

    npm_cmd = shutil.which("npm.cmd") or shutil.which("npm")
    if not npm_cmd:
        _warn("npm.cmd not found on PATH; install Node.js LTS (>=20) and re-run.")
        return {"status": "missing_npm"}

    cmd = [npm_cmd, "ci"] if (studio_dir / "package-lock.json").is_file() else [npm_cmd, "install"]
    _log(f"Running {' '.join(cmd)} in {studio_dir} (cache={ENV_OVERRIDES['npm_config_cache']})...")
    if not dry_run:
        res = _run_cmd(cmd, cwd=studio_dir, timeout=1200)
        if res.returncode != 0:
            raise RuntimeError(f"Remotion npm restore failed (exit={res.returncode}).")
    return {"status": "ok" if not dry_run else "dry_run", "cmd": cmd}


# =============================================================================
# 6. .ENV, UNIT TESTS & STOP GUARD VERIFICATION
# =============================================================================

def _check_env_file() -> Dict[str, Any]:
    """Validate .env contains non-empty GEMINI_API_KEY/GEMINI_API_KEYS without leaking values."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return {"present": False, "has_gemini_key": False}
    keys_found: Dict[str, bool] = {}
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k in ("GEMINI_API_KEY", "GEMINI_API_KEYS"):
            keys_found[k] = bool(v) and "YOUR_" not in v.upper()
    return {
        "present": True,
        "has_gemini_key": any(keys_found.values()),
        "configured_key_names": [k for k, ok in keys_found.items() if ok],
    }


def verify_installation(dry_run: bool = False, skip_tests: bool = False) -> Dict[str, Any]:
    """Check .env, run unittest suite on D:\\ test_tmp, and verify stop_cache_guard.py."""
    _log("=== Step 5: Environment, Unit Test & Cache Guard Verification ===")
    env_status = _check_env_file()
    if not env_status["present"]:
        _warn("'.env' not found! Copy '.env.example' to '.env' and fill GEMINI_API_KEY / GEMINI_API_KEYS.")
    elif not env_status["has_gemini_key"]:
        _warn("'.env' exists but GEMINI_API_KEY / GEMINI_API_KEYS appears empty or placeholder.")
    else:
        _log(f".env verified (configured keys: {env_status['configured_key_names']}).")

    test_status: Dict[str, Any] = {"status": "skipped" if skip_tests else ("dry_run" if dry_run else "not_run")}
    if not dry_run and not skip_tests:
        test_env = {
            "TEMP": str(PROJECT_ROOT / "test_tmp"),
            "TMP": str(PROJECT_ROOT / "test_tmp"),
            "TMPDIR": str(PROJECT_ROOT / "test_tmp"),
        }
        _log("Running unit test suite (TEMP/TMP -> test_tmp)...")
        res = _run_cmd(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"],
            cwd=PROJECT_ROOT,
            env=test_env,
            timeout=1200,
        )
        test_status = {"status": "passed" if res.returncode == 0 else "failed", "returncode": res.returncode}
        if res.returncode != 0:
            _warn(f"Unit tests exited with code {res.returncode}.")

    guard_status: Dict[str, Any] = {"status": "dry_run" if dry_run else "not_run"}
    guard_script = PROJECT_ROOT / ".agents" / "scripts" / "stop_cache_guard.py"
    if guard_script.is_file() and not dry_run:
        res = _run_cmd([sys.executable, "-B", "-X", "utf8", str(guard_script)], cwd=PROJECT_ROOT, timeout=30, capture=True)
        out = (res.stdout or "").strip()
        try:
            parsed = json.loads(out) if out else {}
        except Exception:
            parsed = {"raw": out}
        guard_status = {"returncode": res.returncode, "output": parsed}
        _log(f"stop_cache_guard.py -> {parsed}")

    return {"env": env_status, "tests": test_status, "stop_cache_guard": guard_status}


def main() -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="NFL AI V7.8 Target-PC Bootstrap Installer & Verifier")
    parser.add_argument("--install-all", action="store_true", help="Run full installation & verification pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Inspect hardware and planned steps without modifying system")
    parser.add_argument("--verify-only", action="store_true", help="Run hardware, .env, arsenal, unit test, and guard checks only")
    parser.add_argument("--force-cpu-torch", action="store_true", help="Force CPU-only PyTorch regardless of GPU")
    parser.add_argument("--skip-pip", action="store_true", help="Skip pip install steps")
    parser.add_argument("--skip-npm", action="store_true", help="Skip Remotion npm.cmd ci step")
    parser.add_argument("--skip-tests", action="store_true", help="Skip unittest suite execution")
    args = parser.parse_args()

    if not (args.install_all or args.dry_run or args.verify_only):
        parser.print_help()
        print("\nSpecify one of: --dry-run, --install-all, or --verify-only")
        return 1

    hw_report = detect_hardware_and_prereqs(force_cpu_torch=args.force_cpu_torch)

    if args.verify_only:
        py_verify = install_python_dependencies(hw_report, dry_run=False, skip_pip=True)
        ver_report = verify_installation(dry_run=False, skip_tests=args.skip_tests)
        final_report = {
            "mode": "verify-only",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "hardware": hw_report,
            "python_verify": py_verify,
            "verification": ver_report,
        }
    else:
        ag_report = install_antigravity_assets(dry_run=args.dry_run)
        py_report = install_python_dependencies(hw_report, dry_run=args.dry_run, skip_pip=args.skip_pip)
        rem_report = install_remotion_deps(dry_run=args.dry_run, skip_npm=args.skip_npm)
        ver_report = verify_installation(dry_run=args.dry_run, skip_tests=args.skip_tests)
        final_report = {
            "mode": "dry-run" if args.dry_run else "install-all",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "hardware": hw_report,
            "antigravity": ag_report,
            "python": py_report,
            "remotion": rem_report,
            "verification": ver_report,
        }

    report_path = CACHE_ROOT / "target_pc_install_report.json"
    if not args.dry_run:
        report_path.write_text(json.dumps(final_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _log(f"Installation report saved to {report_path}")
    else:
        _log("Dry-run complete (no system/workspace modifications made).")

    tests_ok = final_report.get("verification", {}).get("tests", {}).get("status") in ("passed", "skipped", "dry_run")
    return 0 if tests_ok else 1


if __name__ == "__main__":
    sys.exit(main())
