#!/usr/bin/env python3
"""Reproducible ZIP64 Full-Offline Packager for NFL AI Broadcast Engine V7.8.

Creates a self-contained portable ZIP64 archive at:
    D:\\NFL AI\\release\\NFL_AI_Full_Offline_Bundle_v78.zip
along with a SHA-256 checksum file (`*.sha256`) and internal `BUNDLE_MANIFEST.json`.

Design Invariants:
  - Enforces strict D:\\ cache/temp containment (0 bytes written to C:\\).
  - Never uses PowerShell Compress-Archive (breaks > 2 GB); uses Python zipfile
    with `allowZip64=True`, `ZIP_STORED` for already-compressed media, and
    `ZIP_DEFLATED` (level 6) for code/binaries/JSON/text.
  - Excludes disposable large caches (`v85_cinema`, `video_chunks`, `v80_cinema_9min`,
    `v75_blender_parallax`, `hf`, `torch`, `whisper`, etc.), `.agents/teamwork/`,
    `remotion_studio/node_modules/`, and heavy `output/*.mp4|*.mov|*.wav` renders.
  - Excludes CUDA/Torch and vendored `vendor_pkgs` packages from `requirements_core.txt`
    so the target PC installs clean CPU-compatible or GPU-matched PyTorch without
    polluting base site-packages (`install_sports_arsenal.py` containment check).
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

# =============================================================================
# STRICT D:\ CONTAINMENT BEFORE ANY OTHER IMPORTS
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "cache"
TEMP_DIR = CACHE_DIR / "temp"
PYCACHE_DIR = CACHE_DIR / "pycache"
for _d in (CACHE_DIR, TEMP_DIR, PYCACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)
os.environ["TMPDIR"] = str(TEMP_DIR)
os.environ["PYTHONPYCACHEPREFIX"] = str(PYCACHE_DIR)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
tempfile.tempdir = str(TEMP_DIR)

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import zipfile

ARCHIVE_TOP_DIR = "NFL AI"
BUNDLE_VERSION = "7.8.0"
DEFAULT_OUTPUT_ZIP = PROJECT_ROOT / "release" / "NFL_AI_Full_Offline_Bundle_v78.zip"

STORED_EXTENSIONS: Set[str] = {
    ".mp4", ".mp3", ".jpg", ".jpeg", ".png", ".webp", ".zip", ".whl",
    ".parquet", ".gz", ".bz2", ".xz", ".7z", ".zst", ".ogg", ".m4a",
    ".aac", ".pdf", ".woff2",
}

SKIP_DIR_NAMES: Set[str] = {"__pycache__", ".pytest_cache"}
SKIP_FILE_SUFFIXES: Set[str] = {".pyc", ".pyo"}

ROOT_FILES: Tuple[str, ...] = (
    "INSTALL_FOR_ANTIGRAVITY.md",
    "PROJECT.md",
    "DEAD_ENDS.md",
    "TEST_READY.md",
    "url_audit_results.json",
    "run_nfl_pipeline.py",
    "run_nfl_video_producer.py",
    ".env",
)

FULL_DIRS: Tuple[str, ...] = (
    "src",
    "tests",
    "config",
    "docs",
    "samples",
    "v7_motion_studio",
    "assets",
    "tools",
    "vendor_pkgs",
)

CACHE_ESSENTIAL_DIRS: Tuple[str, ...] = (
    "nflverse",
    "storyline_v8",
    "player_tracks",
    "smart_cuts",
    "rife_slowmo",
    "remotion_plates",
    "remotion_draft",
    "audio",
    "tts",
    "colab_offload",
    "postprod_sync",
)

CACHE_ESSENTIAL_FILES: Tuple[str, ...] = (
    "build_storyboard.py",
)

OUTPUT_ALLOWED_EXTS: Set[str] = {
    ".html", ".otio", ".srt", ".ass", ".json", ".jpg", ".png", ".md", ".txt",
}

SKELETON_DIRS: Tuple[str, ...] = (
    f"{ARCHIVE_TOP_DIR}/cache/temp/",
    f"{ARCHIVE_TOP_DIR}/cache/pip/",
    f"{ARCHIVE_TOP_DIR}/cache/npm/",
    f"{ARCHIVE_TOP_DIR}/cache/hf/",
    f"{ARCHIVE_TOP_DIR}/cache/torch/",
    f"{ARCHIVE_TOP_DIR}/cache/video_chunks/",
    f"{ARCHIVE_TOP_DIR}/logs/",
    f"{ARCHIVE_TOP_DIR}/test_tmp/",
)

# Packages kept inside D:\NFL AI\vendor_pkgs (MUST NOT be installed into base site-packages)
VENDORED_FORBIDDEN_IN_SITE_PACKAGES: Set[str] = {
    "supervision",
    "sports",
    "pyloudnorm",
    "ffmpeg-python",
    "nflreadpy",
    "opentimelineio",
    "whisperx",
    "audio-separator",
    "beat-this",
    "sam-2",
    "sam2",
    "crawl4ai",
    "knowledge-storm",
    "gpt-researcher",
    "langgraph",
    "dspy",
    "pydantic-ai",
    "pydantic-ai-slim",
    "instructor",
    "lightrag-hku",
    "graphiti-core",
    "pedalboard",
    "scenedetect",
    "auto-editor",
    "playwright",
    "matplotlib",
    "polars",
    "polars-runtime-32",
    "transformers",
    "sentence-transformers",
    "openai",
    "tiktoken",
    "pydub",
    "samplerate",
    "torch",
    "torchvision",
    "torchaudio",
    "triton",
}

CORE_RUNTIME_ALLOWLIST: Tuple[str, ...] = (
    "google-genai",
    "google-api-core",
    "google-api-python-client",
    "google-auth",
    "google-auth-httplib2",
    "google-auth-oauthlib",
    "opencv-python",
    "opencv-python-headless",
    "numpy",
    "scipy",
    "pillow",
    "scikit-image",
    "scikit-learn",
    "shapely",
    "tifffile",
    "faster-whisper",
    "ctranslate2",
    "librosa",
    "soundfile",
    "soxr",
    "av",
    "demucs",
    "julius",
    "lameenc",
    "einops",
    "lpips",
    "speechbrain",
    "onnxruntime",
    "sherpa-onnx",
    "sherpa-onnx-core",
    "easyocr",
    "pytesseract",
    "python-bidi",
    "pyclipper",
    "ninja",
    "yt-dlp",
    "imageio",
    "pymediainfo",
    "mcp",
    "mcp-types",
    "uvicorn",
    "starlette",
    "sse-starlette",
    "httpx",
    "httpx-sse",
    "requests",
    "urllib3",
    "certifi",
    "pip-system-certs",
    "truststore",
    "websockets",
    "websocket-client",
    "pydantic",
    "pydantic-settings",
    "python-dotenv",
    "PyYAML",
    "ruamel.yaml",
    "jsonschema",
    "packaging",
    "tenacity",
    "psutil",
    "tqdm",
    "rich",
    "click",
    "typer",
    "Jinja2",
    "MarkupSafe",
    "lxml",
    "openpyxl",
    "python-docx",
    "tabulate",
    "pandas",
    "networkx",
    "sympy",
    "mpmath",
    "numba",
    "llvmlite",
    "huggingface-hub",
    "hf-xet",
    "tokenizers",
    "safetensors",
    "filelock",
    "fsspec",
    "pooch",
    "joblib",
    "threadpoolctl",
    "addict",
    "yacs",
    "HyperPyYAML",
    "sentencepiece",
    "pytest",
    "pywin32",
    "mss",
    "pywebview",
    "cryptography",
    "PyJWT",
)


def _norm_pkg(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _probe_cmd_first_line(cmd: List[str]) -> str:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if res.returncode == 0:
            lines = (res.stdout or res.stderr or "").strip().splitlines()
            return lines[0].strip() if lines else "unknown"
    except Exception:
        pass
    return "unavailable"


def build_requirements_core_text() -> str:
    """Build curated requirements_core.txt from base Python metadata without torch/vendor_pkgs."""
    installed_map: Dict[str, Tuple[str, str]] = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name") if dist.metadata else None
        if not name:
            continue
        norm = _norm_pkg(name)
        if norm.startswith("nvidia-") or norm in VENDORED_FORBIDDEN_IN_SITE_PACKAGES:
            continue
        ver = dist.version or ""
        if "+cu" in ver:
            continue
        installed_map[norm] = (name, ver)

    lines = [
        "# NFL AI V7.8 Core Base Python Requirements (excluding torch/CUDA and D:\\NFL AI\\vendor_pkgs)",
        "# PyTorch CPU/CUDA is selected automatically by tools/bootstrap_target_pc.py based on target GPU.",
        "",
    ]
    for pkg in CORE_RUNTIME_ALLOWLIST:
        norm = _norm_pkg(pkg)
        if norm in installed_map:
            real_name, ver = installed_map[norm]
            lines.append(f"{real_name}=={ver}" if ver else real_name)
        else:
            lines.append(pkg)
    return "\n".join(lines) + "\n"


def build_requirements_freeze_text() -> str:
    res = subprocess.run(
        [sys.executable, "-m", "pip", "list", "--format=freeze"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout
    return ""


def build_env_example_text(env_path: Path) -> str:
    if not env_path.is_file():
        return "GEMINI_API_KEY=YOUR_GEMINI_API_KEY_HERE\nGEMINI_API_KEYS=YOUR_KEY_1,YOUR_KEY_2\n"
    out_lines: List[str] = [
        "# Copy to .env and replace placeholder values with valid API keys.",
        "",
    ]
    for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s:
            out_lines.append("")
            continue
        if s.startswith("#"):
            out_lines.append(s)
            continue
        if "=" in s:
            key = s.split("=", 1)[0].strip()
            out_lines.append(f"{key}=YOUR_{key}_HERE")
    return "\n".join(out_lines) + "\n"


def build_global_mcp_template() -> str:
    """Build portable global MCP template (colab-mcp + chrome-devtools) from config/colab_mcp_setup.json."""
    colab_cfg_path = PROJECT_ROOT / "config" / "colab_mcp_setup.json"
    servers: Dict[str, Any] = {}
    if colab_cfg_path.is_file():
        data = json.loads(colab_cfg_path.read_text(encoding="utf-8"))
        tpl_servers = data.get("mcp_config_registration_template", {}).get("mcpServers", {})
        if "colab-mcp" in tpl_servers:
            servers["colab-mcp"] = tpl_servers["colab-mcp"]
    servers["chrome-devtools"] = {
        "command": "npx",
        "args": ["-y", "chrome-devtools-mcp@latest", "--auto-connect"],
    }
    return json.dumps({"mcpServers": servers}, indent=2, ensure_ascii=False) + "\n"


def _iter_dir_files(
    base_dir: Path,
    arc_prefix: str,
    exclude_dir_names: Set[str] = SKIP_DIR_NAMES,
    exclude_rel_prefixes: Tuple[str, ...] = (),
) -> Iterable[Tuple[Path, str]]:
    if not base_dir.is_dir():
        return
    for root, dirs, files in os.walk(base_dir):
        root_path = Path(root)
        rel_root = root_path.relative_to(base_dir).as_posix()
        if rel_root == ".":
            rel_root = ""

        # Prune excluded directories in-place
        kept_dirs: List[str] = []
        for d in sorted(dirs):
            if d in exclude_dir_names:
                continue
            rel_child = f"{rel_root}/{d}" if rel_root else d
            if any(rel_child == pfx or rel_child.startswith(pfx + "/") for pfx in exclude_rel_prefixes):
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for fn in sorted(files):
            fp = root_path / fn
            if fp.suffix.lower() in SKIP_FILE_SUFFIXES:
                continue
            rel_file = f"{rel_root}/{fn}" if rel_root else fn
            if any(rel_file == pfx or rel_file.startswith(pfx + "/") for pfx in exclude_rel_prefixes):
                continue
            yield fp, f"{arc_prefix}/{rel_file}"


def collect_file_entries() -> List[Tuple[Path, str]]:
    """Collect all disk (source_path, zip_arcname) pairs according to Full-Offline rules."""
    entries: List[Tuple[Path, str]] = []

    # 1. Root files
    for rel in ROOT_FILES:
        fp = PROJECT_ROOT / rel
        if fp.is_file():
            entries.append((fp, f"{ARCHIVE_TOP_DIR}/{rel}"))

    # 2. Full directories
    for dname in FULL_DIRS:
        entries.extend(_iter_dir_files(PROJECT_ROOT / dname, f"{ARCHIVE_TOP_DIR}/{dname}"))

    # 3. Selective .agents (rules, scripts, hooks/mcp/skills json; EXCLUDE teamwork/)
    agents_dir = PROJECT_ROOT / ".agents"
    for jf in ("hooks.json", "mcp_config.json", "skills.json"):
        fp = agents_dir / jf
        if fp.is_file():
            entries.append((fp, f"{ARCHIVE_TOP_DIR}/.agents/{jf}"))
    for sub in ("rules", "scripts"):
        entries.extend(_iter_dir_files(agents_dir / sub, f"{ARCHIVE_TOP_DIR}/.agents/{sub}"))

    # 4. Selective remotion_studio (EXCLUDE node_modules & .remotion)
    entries.extend(
        _iter_dir_files(
            PROJECT_ROOT / "remotion_studio",
            f"{ARCHIVE_TOP_DIR}/remotion_studio",
            exclude_dir_names=SKIP_DIR_NAMES | {"node_modules", ".remotion"},
        )
    )

    # 5. Selective cache (ONLY essential pre-computed artifacts)
    for sub in CACHE_ESSENTIAL_DIRS:
        entries.extend(_iter_dir_files(CACHE_DIR / sub, f"{ARCHIVE_TOP_DIR}/cache/{sub}"))
    for cf in CACHE_ESSENTIAL_FILES:
        fp = CACHE_DIR / cf
        if fp.is_file():
            entries.append((fp, f"{ARCHIVE_TOP_DIR}/cache/{cf}"))

    # 6. Selective output (non-video metadata/HTML/OTIO/subtitles/thumbs ONLY)
    output_dir = PROJECT_ROOT / "output"
    if output_dir.is_dir():
        for fp in sorted(output_dir.iterdir()):
            if fp.is_file() and fp.suffix.lower() in OUTPUT_ALLOWED_EXTS:
                entries.append((fp, f"{ARCHIVE_TOP_DIR}/output/{fp.name}"))

    # 7. Antigravity plugin & global rules from ~/.gemini/config
    gemini_cfg = Path.home() / ".gemini" / "config"
    plugin_src = gemini_cfg / "plugins" / "nfl-broadcast-engine"
    if plugin_src.is_dir():
        entries.extend(
            _iter_dir_files(
                plugin_src,
                f"{ARCHIVE_TOP_DIR}/antigravity_bundle/plugins/nfl-broadcast-engine",
            )
        )
    global_rules_src = gemini_cfg / "rules" / "AGENTS.md"
    if global_rules_src.is_file():
        entries.append((global_rules_src, f"{ARCHIVE_TOP_DIR}/antigravity_bundle/global_rules/AGENTS.md"))

    sidecar_src = PROJECT_ROOT / "config" / "nightly_nfl_automation.sidecar.json"
    if sidecar_src.is_file():
        entries.append(
            (sidecar_src, f"{ARCHIVE_TOP_DIR}/antigravity_bundle/sidecars/nightly_nfl_automation.sidecar.json")
        )

    return entries


def _write_bytes_to_zip(zf: zipfile.ZipFile, arcname: str, data: bytes) -> None:
    zi = zipfile.ZipInfo(arcname)
    now = time.localtime()
    zi.date_time = (now.tm_year, now.tm_mon, now.tm_mday, now.tm_hour, now.tm_min, now.tm_sec)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zf.writestr(zi, data)


def build_bundle(out_zip: Path) -> Dict[str, Any]:
    t0 = time.time()
    out_zip = out_zip.resolve()
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(".zip.tmp")
    if tmp_zip.exists():
        tmp_zip.unlink()

    file_entries = collect_file_entries()

    # Dynamic text artifacts
    req_core_text = build_requirements_core_text()
    req_freeze_text = build_requirements_freeze_text()
    env_example_text = build_env_example_text(PROJECT_ROOT / ".env")
    global_mcp_tpl = build_global_mcp_template()

    sentinel_hashes: Dict[str, str] = {}
    for key_rel in (
        "tools/bootstrap_target_pc.py",
        "INSTALL_FOR_ANTIGRAVITY.md",
    ):
        kp = PROJECT_ROOT / key_rel
        if kp.is_file():
            sentinel_hashes[f"{ARCHIVE_TOP_DIR}/{key_rel}"] = _sha256_file(kp)
    plugin_json = Path.home() / ".gemini" / "config" / "plugins" / "nfl-broadcast-engine" / "plugin.json"
    if plugin_json.is_file():
        sentinel_hashes[f"{ARCHIVE_TOP_DIR}/antigravity_bundle/plugins/nfl-broadcast-engine/plugin.json"] = _sha256_file(
            plugin_json
        )
    sentinel_hashes[f"{ARCHIVE_TOP_DIR}/requirements_core.txt"] = _sha256_bytes(req_core_text.encode("utf-8"))

    total_raw_bytes = 0
    written_files = 0

    with zipfile.ZipFile(
        tmp_zip,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True,
    ) as zf:
        # Skeleton dirs
        for sdir in SKELETON_DIRS:
            zi = zipfile.ZipInfo(sdir)
            now = time.localtime()
            zi.date_time = (now.tm_year, now.tm_mon, now.tm_mday, now.tm_hour, now.tm_min, now.tm_sec)
            zf.writestr(zi, b"")

        # Disk files
        for src_path, arcname in file_entries:
            ext = src_path.suffix.lower()
            comp = zipfile.ZIP_STORED if ext in STORED_EXTENSIONS else zipfile.ZIP_DEFLATED
            total_raw_bytes += src_path.stat().st_size
            zf.write(src_path, arcname=arcname, compress_type=comp)
            written_files += 1

        # Generated text files
        generated_blobs: List[Tuple[str, bytes]] = [
            (f"{ARCHIVE_TOP_DIR}/requirements_core.txt", req_core_text.encode("utf-8")),
            (f"{ARCHIVE_TOP_DIR}/requirements_freeze_source.txt", req_freeze_text.encode("utf-8")),
            (f"{ARCHIVE_TOP_DIR}/.env.example", env_example_text.encode("utf-8")),
            (
                f"{ARCHIVE_TOP_DIR}/antigravity_bundle/mcp_templates/global_mcp_nfl_servers.json",
                global_mcp_tpl.encode("utf-8"),
            ),
        ]
        for arcname, blob in generated_blobs:
            total_raw_bytes += len(blob)
            _write_bytes_to_zip(zf, arcname, blob)
            written_files += 1

        # Final manifest
        manifest: Dict[str, Any] = {
            "bundle_name": out_zip.name,
            "bundle_version": BUNDLE_VERSION,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "archive_top_dir": ARCHIVE_TOP_DIR,
            "includes_live_env": (PROJECT_ROOT / ".env").is_file(),
            "source_environment": {
                "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
                "node": _probe_cmd_first_line(["node", "--version"]),
                "ffmpeg": _probe_cmd_first_line(["ffmpeg", "-version"]),
            },
            "counts": {
                "files": written_files + 1,
                "skeleton_dirs": len(SKELETON_DIRS),
                "total_uncompressed_bytes": total_raw_bytes,
                "total_uncompressed_mb": round(total_raw_bytes / (1024 * 1024), 2),
            },
            "inclusion_policy": {
                "included_dirs": list(FULL_DIRS),
                "included_cache_subdirs": list(CACHE_ESSENTIAL_DIRS),
                "excluded_dirs": [
                    ".agents/teamwork",
                    "remotion_studio/node_modules",
                    "remotion_studio/.remotion",
                    "cache/v85_cinema",
                    "cache/video_chunks",
                    "cache/v80_cinema_9min",
                    "cache/v75_blender_parallax",
                    "cache/v78_pilot_9min",
                    "cache/blender_demo",
                    "cache/hf",
                    "cache/torch",
                    "cache/whisper",
                    "cache/huggingface",
                    "cache/pip",
                    "cache/npm",
                    "cache/pycache",
                    "cache/easyocr",
                    "cache/tts_backup*",
                    "cache/audio_separator_models",
                    "output/*.mp4|*.mov|*.wav|*.mkv|*.avi",
                ],
            },
            "sentinel_sha256": sentinel_hashes,
        }
        manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        _write_bytes_to_zip(zf, f"{ARCHIVE_TOP_DIR}/BUNDLE_MANIFEST.json", manifest_bytes)
        written_files += 1
        total_raw_bytes += len(manifest_bytes)

    os.replace(tmp_zip, out_zip)
    zip_size = out_zip.stat().st_size
    zip_sha256 = _sha256_file(out_zip)
    sha_file = out_zip.with_name(out_zip.name + ".sha256")
    sha_file.write_text(f"{zip_sha256}  {out_zip.name}\n", encoding="utf-8")

    elapsed = round(time.time() - t0, 2)
    summary = {
        "zip_path": str(out_zip),
        "sha256_path": str(sha_file),
        "sha256": zip_sha256,
        "zip_bytes": zip_size,
        "zip_gb": round(zip_size / (1024 ** 3), 3),
        "uncompressed_bytes": total_raw_bytes,
        "uncompressed_gb": round(total_raw_bytes / (1024 ** 3), 3),
        "file_count": written_files,
        "elapsed_sec": elapsed,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Full-Offline Portable ZIP64 Bundle for NFL AI V7.8")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_ZIP,
        help=f"Output ZIP path (default: {DEFAULT_OUTPUT_ZIP})",
    )
    args = parser.parse_args()
    build_bundle(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
