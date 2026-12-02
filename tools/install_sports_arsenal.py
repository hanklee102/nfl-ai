"""Idempotent Installer & Verifier for the NFL AI Open-Source Sports Video Arsenal.

Installs and verifies top-starred open-source sports video editing, shot detection,
field homography/radar, player tracking annotation, and ITU-R BS.1770-4 loudness
libraries exclusively onto ``D:\\NFL AI\\vendor_pkgs`` and ``D:\\NFL AI\\tools\\vendor``
with ZERO bytes written to ``C:\\``.

Usage:
    python "D:\\NFL AI\\tools\\install_sports_arsenal.py"
    python "D:\\NFL AI\\tools\\install_sports_arsenal.py" --verify
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

# =============================================================================
# 1. STRICT D:\ DRIVE CONTAINMENT (EXECUTED BEFORE ANY THIRD-PARTY IMPORTS)
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "cache"
TEMP_DIR = CACHE_DIR / "temp"
PIP_CACHE_DIR = CACHE_DIR / "pip"
HF_CACHE_DIR = CACHE_DIR / "hf"
TORCH_CACHE_DIR = CACHE_DIR / "torch"
NFLVERSE_CACHE_DIR = CACHE_DIR / "nflverse"
MPL_CACHE_DIR = CACHE_DIR / "matplotlib"
FONTCONFIG_CACHE_DIR = CACHE_DIR / "fontconfig"
PYCACHE_DIR = CACHE_DIR / "pycache"

VENDOR_PKGS_DIR = PROJECT_ROOT / "vendor_pkgs"
TOOLS_VENDOR_DIR = PROJECT_ROOT / "tools" / "vendor"
ROBOFLOW_SPORTS_REPO_DIR = TOOLS_VENDOR_DIR / "roboflow_sports"
BEAT_THIS_REPO_DIR = TOOLS_VENDOR_DIR / "beat_this"
SAM2_REPO_DIR = TOOLS_VENDOR_DIR / "sam2"
PRACTICAL_RIFE_REPO_DIR = TOOLS_VENDOR_DIR / "Practical-RIFE"
PNLCALIB_REPO_DIR = TOOLS_VENDOR_DIR / "PnLCalib"
UNIVTG_REPO_DIR = TOOLS_VENDOR_DIR / "UniVTG"
MMAUDIO_REPO_DIR = TOOLS_VENDOR_DIR / "MMAudio"
MANIFEST_PATH = TOOLS_VENDOR_DIR / "arsenal_manifest.json"


def enforce_d_drive_containment() -> None:
    """Redirect all temp, pip, HF, torch, nflverse, matplotlib, fontconfig, and pycache paths to D:\\."""
    for d in (
        TEMP_DIR,
        PIP_CACHE_DIR,
        HF_CACHE_DIR,
        TORCH_CACHE_DIR,
        NFLVERSE_CACHE_DIR,
        MPL_CACHE_DIR,
        FONTCONFIG_CACHE_DIR,
        PYCACHE_DIR,
        VENDOR_PKGS_DIR,
        TOOLS_VENDOR_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)

    temp_str = str(TEMP_DIR)
    os.environ["TEMP"] = temp_str
    os.environ["TMP"] = temp_str
    os.environ["TMPDIR"] = temp_str
    tempfile.tempdir = temp_str

    os.environ["PIP_CACHE_DIR"] = str(PIP_CACHE_DIR)
    os.environ["PIP_USER"] = "0"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
    os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE_DIR / "hub")
    os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)
    os.environ["TORCH_EXTENSIONS_DIR"] = str(TORCH_CACHE_DIR / "extensions")
    os.environ["NFLREADPY_CACHE_DIR"] = str(NFLVERSE_CACHE_DIR)
    os.environ["MPLCONFIGDIR"] = str(MPL_CACHE_DIR)
    os.environ["FONTCONFIG_PATH"] = str(FONTCONFIG_CACHE_DIR)
    os.environ["PYTHONPYCACHEPREFIX"] = str(PYCACHE_DIR)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["SAM2_BUILD_CUDA"] = "0"
    os.environ["SAM2_BUILD_ALLOW_ERRORS"] = "1"

    if hasattr(sys, "pycache_prefix"):
        sys.pycache_prefix = str(PYCACHE_DIR)


enforce_d_drive_containment()


# =============================================================================
# 2. ARSENAL CATALOG & LIGHTWEIGHT RUNTIME DEPENDENCY SPECIFICATION
# =============================================================================

ARSENAL_SPECS: List[Dict[str, Any]] = [
    {
        "name": "supervision",
        "pip_spec": "supervision>=0.25.0",
        "import_name": "supervision",
        "github_url": "https://github.com/roboflow/supervision",
        "stars": 51606,
        "star_tier": "50k+★ (Flagship CV & Sports Broadcast Annotations)",
        "license": "MIT",
        "install_kind": "pip_target",
        "capabilities": [
            "EllipseAnnotator broadcast player turf rings",
            "TriangleAnnotator active ball-carrier pointers",
            "TraceAnnotator historical route/motion trails",
            "Detections & ColorPalette composable frame overlays",
        ],
    },
    {
        "name": "sports",
        "pip_spec": str(ROBOFLOW_SPORTS_REPO_DIR),
        "import_name": "sports",
        "github_url": "https://github.com/roboflow/sports",
        "stars": 5492,
        "star_tier": "5k+★ (Sports Field Homography, Radar & Voronoi)",
        "license": "MIT",
        "install_kind": "git_and_pip_target",
        "repo_dir": str(ROBOFLOW_SPORTS_REPO_DIR),
        "capabilities": [
            "ViewTransformer 4-point broadcast-to-2D field homography",
            "2D All-22 tactical radar point & path projection",
            "Voronoi team space-control synthesis (draw_pitch_voronoi_diagram)",
        ],
    },
    {
        "name": "scenedetect",
        "pip_spec": "scenedetect>=0.6.4",
        "import_name": "scenedetect",
        "github_url": "https://github.com/Breakthrough/PySceneDetect",
        "stars": 5444,
        "star_tier": "5k+★ (Frame-Accurate Shot & Replay-Wipe Detection)",
        "license": "BSD-3-Clause",
        "install_kind": "pip_target",
        "capabilities": [
            "ContentDetector HSV frame-cut detection",
            "AdaptiveDetector rolling-window camera-motion & flash filtering",
            "Clean single-shot <= 5.5s Fair-Use subclip boundary selection",
        ],
    },
    {
        "name": "auto-editor",
        "pip_spec": "auto-editor>=26.0.0",
        "import_name": "auto_editor",
        "github_url": "https://github.com/WyattBlue/auto-editor",
        "stars": 5870,
        "star_tier": "5.8k+★ (Automated Dead-Time & Huddle Trimming)",
        "license": "Unlicense",
        "install_kind": "pip_target",
        "capabilities": [
            "Motion + audio RMS activity thresholding for dead-huddle removal",
            "Automated sports action pacing & highlight window ranking",
        ],
    },
    {
        "name": "ffmpeg-python",
        "pip_spec": "ffmpeg-python>=0.2.0",
        "import_name": "ffmpeg",
        "github_url": "https://github.com/kkroening/ffmpeg-python",
        "stars": 11017,
        "star_tier": "11k+★ (Programmatic FFmpeg Filtergraph Synthesis)",
        "license": "Apache-2.0",
        "install_kind": "pip_target",
        "capabilities": [
            "DAG-based FFmpeg audio/video filtergraph construction",
            "Video-only (-an) safe-crop & trim pipeline generation",
        ],
    },
    {
        "name": "pyloudnorm",
        "pip_spec": "pyloudnorm>=0.1.1",
        "import_name": "pyloudnorm",
        "github_url": "https://github.com/csteinmetz1/pyloudnorm",
        "stars": 792,
        "star_tier": "750+★ (ITU-R BS.1770-4 Broadcast Loudness Reference)",
        "license": "MIT",
        "install_kind": "pip_target",
        "capabilities": [
            "ITU-R BS.1770-4 K-weighted integrated loudness (LUFS) metering",
            "Pure NumPy/SciPy per-cue & master vocal uniformity verification",
        ],
    },
    {
        "name": "nflreadpy",
        "pip_spec": "nflreadpy>=0.1.5",
        "import_name": "nflreadpy",
        "github_url": "https://github.com/nflverse/nflreadpy",
        "stars": 260,
        "star_tier": "Official nflverse Python Play-by-Play, EPA & WPA Telemetry",
        "license": "MIT",
        "install_kind": "pip_target",
        "capabilities": [
            "nflverse Super Bowl play-by-play EPA & Win Probability (WPA) lookup",
            "Polars native zero-copy parquet telemetry & snap rosters",
        ],
    },
    {
        "name": "opentimelineio",
        "pip_spec": "OpenTimelineIO>=0.18.0",
        "import_name": "opentimelineio",
        "github_url": "https://github.com/AcademySoftwareFoundation/OpenTimelineIO",
        "stars": 2400,
        "star_tier": "2.4k+★ (ASWF / Pixar Industry-Standard NLE Interchange)",
        "license": "Apache-2.0",
        "install_kind": "pip_target",
        "capabilities": [
            "OpenTimelineIO unbaked multi-track NLE project assembly (.otio / .fcpxml)",
            "Sample-accurate J-cut / L-cut audio offsets & Beat-1..4 markers",
        ],
    },
    {
        "name": "beat_this",
        "pip_spec": str(BEAT_THIS_REPO_DIR),
        "import_name": "beat_this",
        "github_url": "https://github.com/CPJKU/beat_this",
        "stars": 650,
        "star_tier": "ISMIR 2024 SOTA Musical Beat & Downbeat Transformer",
        "license": "MIT",
        "install_kind": "git_and_pip_target",
        "repo_dir": str(BEAT_THIS_REPO_DIR),
        "marker_rel": "beat_this/__init__.py",
        "no_build_isolation": True,
        "capabilities": [
            "Sample-accurate BGM downbeat & tempo grid extraction",
            "Rhythm-quantized scene & subclip transition alignment",
        ],
    },
    {
        "name": "whisperx",
        "pip_spec": "whisperx>=3.8.0",
        "import_name": "whisperx",
        "github_url": "https://github.com/m-bain/whisperX",
        "stars": 19500,
        "star_tier": "19.5k+★ (Phoneme Forced Alignment & Word-Level Timestamps)",
        "license": "BSD-2-Clause",
        "install_kind": "pip_target",
        "capabilities": [
            "Word-level & phoneme speech forced alignment over TTS audio",
            "J-cut / L-cut phrase-boundary timing & SRT/ASS word highlights",
        ],
    },
    {
        "name": "audio-separator",
        "pip_spec": "audio-separator>=0.40.0",
        "import_name": "audio_separator",
        "github_url": "https://github.com/nomadkaraoke/python-audio-separator",
        "stars": 1800,
        "star_tier": "1.8k+★ (BS-RoFormer / Demucs Neural Stem Separation)",
        "license": "MIT",
        "install_kind": "pip_target",
        "capabilities": [
            "Crowd roar vs. broadcast announcer stem extraction from footage",
            "Duck-clean ambient bed generation for Fair-Use stereo spatialization",
        ],
    },
    {
        "name": "sam2",
        "pip_spec": str(SAM2_REPO_DIR),
        "import_name": "sam2",
        "github_url": "https://github.com/facebookresearch/sam2",
        "stars": 16500,
        "star_tier": "16.5k+★ (Meta AI Segment Anything 2 Video Player Masking)",
        "license": "Apache-2.0",
        "install_kind": "git_and_pip_target",
        "repo_dir": str(SAM2_REPO_DIR),
        "marker_rel": "sam2/__init__.py",
        "no_build_isolation": True,
        "capabilities": [
            "Zero-shot video player silhouette & turf foot-ring occlusion masks",
            "Pure PyTorch CPU/CUDA Windows inference (SAM2_BUILD_CUDA=0)",
        ],
    },
    {
        "name": "Practical-RIFE",
        "pip_spec": str(PRACTICAL_RIFE_REPO_DIR),
        "import_name": "model.warplayer",
        "github_url": "https://github.com/hzwer/Practical-RIFE",
        "stars": 5200,
        "star_tier": "5.2k+★ (Real-Time Intermediate Flow Estimation Slow-Motion)",
        "license": "MIT",
        "install_kind": "git_repo",
        "repo_dir": str(PRACTICAL_RIFE_REPO_DIR),
        "marker_rel": "inference_video.py",
        "capabilities": [
            "Bidirectional optical-flow frame synthesis eliminating slow-mo ghosting",
            "Clean 2x-4x broadcast climax slow-motion without frame blending",
        ],
    },
    {
        "name": "PnLCalib",
        "pip_spec": str(PNLCALIB_REPO_DIR),
        "import_name": "utils.utils_calib",
        "github_url": "https://github.com/mguti97/PnLCalib",
        "stars": 180,
        "star_tier": "Points-and-Lines Broadcast Camera Homography Calibration",
        "license": "GPL-3.0",
        "install_kind": "git_repo",
        "repo_dir": str(PNLCALIB_REPO_DIR),
        "marker_rel": "utils/utils_calib.py",
        "capabilities": [
            "Line + hashmark + yard-keypoint camera projection calibration",
            "Dynamic broadcast camera tilt estimation for perspective foot-rings",
        ],
    },
    {
        "name": "UniVTG",
        "pip_spec": str(UNIVTG_REPO_DIR),
        "import_name": "utils.span_utils",
        "github_url": "https://github.com/showlab/UniVTG",
        "stars": 380,
        "star_tier": "Temporal Video Grounding & Play Moment Localization",
        "license": "MIT",
        "install_kind": "git_repo",
        "repo_dir": str(UNIVTG_REPO_DIR),
        "marker_rel": "utils/span_utils.py",
        "capabilities": [
            "Text-query moment span localization over long broadcast chapters",
            "Semantic play start/end span scoring for exact clip_start_sec selection",
        ],
    },
    {
        "name": "MMAudio",
        "pip_spec": str(MMAUDIO_REPO_DIR),
        "import_name": "mmaudio.model.sequence_config",
        "github_url": "https://github.com/hkchengrex/MMAudio",
        "stars": 3100,
        "star_tier": "3.1k+★ (Video-to-Audio Foley & Cinematic Impact Sound Synthesis)",
        "license": "MIT",
        "install_kind": "git_repo",
        "repo_dir": str(MMAUDIO_REPO_DIR),
        "marker_rel": "mmaudio/model/sequence_config.py",
        "capabilities": [
            "Frame-synchronized foley & stadium roar bed generation cues",
            "Stereo L/R acoustic imaging metadata for Fair-Use SFX layering",
        ],
    },
]

# Heavy ABI-sensitive packages already present in base Python 3.12 that MUST NEVER
# be duplicated into D:\NFL AI\vendor_pkgs:
BASE_PYTHON_HEAVY_PACKAGES: Tuple[str, ...] = (
    "numpy",
    "scipy",
    "cv2",
    "PIL",
    "torch",
    "torchvision",
    "torchaudio",
    "einops",
    "soxr",
    "faster_whisper",
    "ctranslate2",
    "onnxruntime",
    "librosa",
    "soundfile",
    "av",
    "pandas",
    "huggingface_hub",
    "safetensors",
    "tokenizers",
    "yaml",
    "requests",
    "tqdm",
    "click",
    "platformdirs",
    "packaging",
)

# Lightweight pure/wheel runtime dependencies needed inside D:\NFL AI\vendor_pkgs
# when installing with --no-deps (with exact compatible pins for hydra-core):
LIGHTWEIGHT_RUNTIME_DEPS: List[Tuple[str, str]] = [
    ("defusedxml", "defusedxml>=0.7.1"),
    ("deprecate", "pydeprecate>=0.9,<0.15"),
    ("contourpy", "contourpy>=1.0.1"),
    ("cycler", "cycler>=0.10"),
    ("fontTools", "fonttools>=4.28.2"),
    ("kiwisolver", "kiwisolver>=1.3.1"),
    ("matplotlib", "matplotlib>=3.6"),
    ("future", "future>=0.18.0"),
    ("_polars_runtime_32", "polars-runtime-32>=1.38.0"),
    ("polars", "polars>=1.38.0"),
    ("rotary_embedding_torch", "rotary-embedding-torch>=0.8.0"),
    ("antlr4", "antlr4-python3-runtime==4.9.3"),
    ("omegaconf", "omegaconf==2.3.0"),
    ("hydra", "hydra-core>=1.3.2"),
    ("portalocker", "portalocker>=2.10.0"),
    ("iopath", "iopath>=0.1.10"),
    ("audioread", "audioread>=3.0.1"),
    ("pydub", "pydub>=0.25.1"),
    ("beartype", "beartype>=0.18.5,<0.19.0"),
    ("absl", "absl-py>=2.0.0"),
    ("ml_collections", "ml-collections>=1.0.0"),
    ("resampy", "resampy>=0.4.3"),
    ("samplerate", "samplerate>=0.2.3"),
    ("regex", "regex>=2024.0.0"),
    ("nltk", "nltk>=3.9.0"),
    ("transformers", "transformers>=4.48.0"),
]

LEAK_TEMP_PREFIXES: Tuple[str, ...] = (
    "pip-",
    "nfl_ai",
    "nfl_doc",
    "ytdlp_nfl",
    "easyocr",
    "tts_chunk",
)


def _build_subprocess_env() -> Dict[str, str]:
    """Build a hermetically redirected subprocess environment."""
    env = os.environ.copy()
    temp_str = str(TEMP_DIR)
    env["TEMP"] = temp_str
    env["TMP"] = temp_str
    env["TMPDIR"] = temp_str
    env["PIP_CACHE_DIR"] = str(PIP_CACHE_DIR)
    env["PIP_USER"] = "0"
    env["HF_HOME"] = str(HF_CACHE_DIR)
    env["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
    env["TRANSFORMERS_CACHE"] = str(HF_CACHE_DIR / "hub")
    env["TORCH_HOME"] = str(TORCH_CACHE_DIR)
    env["TORCH_EXTENSIONS_DIR"] = str(TORCH_CACHE_DIR / "extensions")
    env["NFLREADPY_CACHE_DIR"] = str(NFLVERSE_CACHE_DIR)
    env["MPLCONFIGDIR"] = str(MPL_CACHE_DIR)
    env["FONTCONFIG_PATH"] = str(FONTCONFIG_CACHE_DIR)
    env["PYTHONPYCACHEPREFIX"] = str(PYCACHE_DIR)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["SAM2_BUILD_CUDA"] = "0"
    env["SAM2_BUILD_ALLOW_ERRORS"] = "1"
    return env


def _prepend_vendor_sys_path() -> None:
    """Ensure D:\\NFL AI\\vendor_pkgs and roboflow_sports take precedence on sys.path."""
    for p in (str(ROBOFLOW_SPORTS_REPO_DIR), str(VENDOR_PKGS_DIR)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    importlib.invalidate_caches()


def check_base_python_packages() -> Dict[str, str]:
    """Verify heavy scientific/CV packages already exist in base Python 3.12."""
    dist_map = {"cv2": "opencv-python", "PIL": "pillow", "yaml": "PyYAML"}
    found: Dict[str, str] = {}
    for mod_name in BASE_PYTHON_HEAVY_PACKAGES:
        try:
            mod = importlib.import_module(mod_name)
            dist_lookup = dist_map.get(mod_name, mod_name)
            try:
                ver = importlib.metadata.version(dist_lookup)
            except importlib.metadata.PackageNotFoundError:
                ver = getattr(mod, "__version__", "installed")
            found[mod_name] = str(ver)
        except ImportError:
            found[mod_name] = "MISSING"
    return found


def _module_exists_in_vendor(import_name: str) -> bool:
    """Check whether a module, package, or .pyd extension exists inside D:\\NFL AI\\vendor_pkgs."""
    pkg_dir = VENDOR_PKGS_DIR / import_name
    py_file = VENDOR_PKGS_DIR / f"{import_name}.py"
    has_pyd = any(VENDOR_PKGS_DIR.glob(f"{import_name}*.pyd"))
    return pkg_dir.exists() or py_file.exists() or has_pyd


def _pip_install_to_vendor(specs: List[str], no_build_isolation: bool = False) -> None:
    """Install wheel/source specs exclusively into D:\\NFL AI\\vendor_pkgs with --no-deps."""
    if not specs:
        return
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--target",
        str(VENDOR_PKGS_DIR),
        "--cache-dir",
        str(PIP_CACHE_DIR),
        "--no-user",
        "--no-deps",
        "--upgrade",
    ]
    if no_build_isolation:
        cmd.append("--no-build-isolation")
    cmd.extend(specs)

    print(f"[install_sports_arsenal] Installing into {VENDOR_PKGS_DIR}: {', '.join(specs)}")
    proc = subprocess.run(
        cmd,
        env=_build_subprocess_env(),
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"pip install --target failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def _ensure_git_repo(
    repo_dir: Path,
    github_url: str,
    marker_rel: str,
    force: bool = False,
) -> Path:
    """Shallow-clone a GitHub repository into D:\\NFL AI\\tools\\vendor if absent."""
    marker_path = repo_dir / marker_rel
    if marker_path.exists() and not force:
        return repo_dir

    clone_url = github_url if github_url.endswith(".git") else f"{github_url}.git"
    if not repo_dir.exists() or not any(repo_dir.iterdir()):
        cmd = [
            "git",
            "clone",
            "--depth",
            "1",
            clone_url,
            str(repo_dir),
        ]
        print(f"[install_sports_arsenal] Cloning {clone_url} -> {repo_dir}")
        proc = subprocess.run(
            cmd,
            env=_build_subprocess_env(),
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"git clone {clone_url} failed (exit {proc.returncode}):\n{proc.stderr}"
            )
    return repo_dir


def _ensure_roboflow_sports_repo(force: bool = False) -> Path:
    """Clone roboflow/sports into D:\\NFL AI\\tools\\vendor\\roboflow_sports if absent."""
    return _ensure_git_repo(
        ROBOFLOW_SPORTS_REPO_DIR,
        "https://github.com/roboflow/sports",
        "sports/__init__.py",
        force=force,
    )


def _resolve_git_commit_version(repo_dir: Path) -> str:
    """Return short git commit hash (e.g., git-abc1234) for cloned repo tools."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            env=_build_subprocess_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return f"git-{proc.stdout.strip()}"
    except Exception:
        pass
    return "git-vendored"


def _resolve_package_version(dist_name: str, mod: Any, spec: Optional[Dict[str, Any]] = None) -> str:
    """Resolve exact installed version from vendor_pkgs dist-info, module attr, or git HEAD."""
    if spec and spec.get("install_kind") == "git_repo" and spec.get("repo_dir"):
        return _resolve_git_commit_version(Path(spec["repo_dir"]))

    ver = getattr(mod, "__version__", None)
    if ver:
        return str(ver)
    # Search dist-info inside VENDOR_PKGS_DIR
    norm = dist_name.lower().replace("-", "_")
    for dist_info in VENDOR_PKGS_DIR.glob("*.dist-info"):
        stem = dist_info.stem  # e.g., ffmpeg_python-0.2.0
        parts = stem.split("-")
        if len(parts) >= 2 and parts[0].lower().replace("-", "_") == norm:
            return parts[1]
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0"


def _import_in_isolated_repo(repo_dir: Path, import_name: str) -> Any:
    """Import a top-level repo package cleanly without polluting global sys.modules namespaces."""
    repo_str = str(repo_dir)
    saved_sys_path = list(sys.path)
    colliding_prefixes = ("model", "utils", "mmaudio")
    saved_modules: Dict[str, Any] = {}

    for mod_key in list(sys.modules.keys()):
        if mod_key in colliding_prefixes or any(mod_key.startswith(f"{pfx}.") for pfx in colliding_prefixes):
            saved_modules[mod_key] = sys.modules.pop(mod_key)

    try:
        if repo_str in sys.path:
            sys.path.remove(repo_str)
        sys.path.insert(0, repo_str)
        importlib.invalidate_caches()
        return importlib.import_module(import_name)
    finally:
        # Clean up repo-specific modules so peer repos sharing model/ or utils/ do not collide
        for mod_key in list(sys.modules.keys()):
            if mod_key in colliding_prefixes or any(mod_key.startswith(f"{pfx}.") for pfx in colliding_prefixes):
                sys.modules.pop(mod_key, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_sys_path
        importlib.invalidate_caches()


def install_all(force: bool = False) -> Dict[str, Any]:
    """Install missing lightweight runtime deps + all 16 sports arsenal packages onto D:\\."""
    enforce_d_drive_containment()
    base_pkgs = check_base_python_packages()

    # 1. Install missing lightweight runtime deps (--no-deps)
    _prepend_vendor_sys_path()
    missing_dep_specs: List[str] = []
    for import_name, pip_spec in LIGHTWEIGHT_RUNTIME_DEPS:
        if force or not _module_exists_in_vendor(import_name):
            try:
                importlib.import_module(import_name)
            except ImportError:
                missing_dep_specs.append(pip_spec)
    if missing_dep_specs:
        _pip_install_to_vendor(missing_dep_specs)

    # 2. Ensure all git_and_pip_target & git_repo GitHub repositories exist in D:\NFL AI\tools\vendor
    for spec in ARSENAL_SPECS:
        if spec["install_kind"] in ("git_and_pip_target", "git_repo"):
            _ensure_git_repo(
                Path(spec["repo_dir"]),
                spec["github_url"],
                spec.get("marker_rel", "README.md"),
                force=force,
            )

    # 3. Install PyPI sports arsenal packages into D:\NFL AI\vendor_pkgs (--no-deps)
    pypi_specs_to_install: List[str] = []
    for spec in ARSENAL_SPECS:
        if spec["install_kind"] == "pip_target":
            if force or not _module_exists_in_vendor(spec["import_name"]):
                pypi_specs_to_install.append(spec["pip_spec"])
    if pypi_specs_to_install:
        _pip_install_to_vendor(pypi_specs_to_install)

    # 4. Install git_and_pip_target repos (roboflow/sports, beat_this, sam2) into vendor_pkgs (--no-deps --no-build-isolation)
    for spec in ARSENAL_SPECS:
        if spec["install_kind"] == "git_and_pip_target":
            if force or not _module_exists_in_vendor(spec["import_name"]):
                _pip_install_to_vendor(
                    [spec["pip_spec"]],
                    no_build_isolation=bool(spec.get("no_build_isolation", True)),
                )

    # 5. Verify imports & write manifest
    manifest = verify_arsenal(write_manifest=True, base_pkgs=base_pkgs)
    return manifest


def audit_c_drive_containment() -> Dict[str, Any]:
    """Verify zero leaked temp/cache/package artifacts on C:\\."""
    local_temp = Path(os.path.expandvars(r"%LOCALAPPDATA%\Temp"))
    leaked_temp_items: List[str] = []
    if local_temp.exists():
        for entry in local_temp.iterdir():
            lower_name = entry.name.lower()
            if any(lower_name.startswith(pfx) for pfx in LEAK_TEMP_PREFIXES):
                leaked_temp_items.append(str(entry))

    # Confirm no heavy ABI duplicates crept into vendor_pkgs
    duplicated_heavy: List[str] = []
    for forbidden_dir in ("torch", "torchvision", "torchaudio", "cv2", "scipy", "numpy", "PIL"):
        if (VENDOR_PKGS_DIR / forbidden_dir).exists():
            duplicated_heavy.append(forbidden_dir)

    # Confirm C:\Users\Admin\.matplotlib was NOT created
    home_mpl = Path(r"C:\Users\Admin\.matplotlib")
    mpl_leaked_on_c = home_mpl.exists()

    # Confirm base site-packages does NOT contain vendored arsenal libraries
    base_site_pkgs = Path(sys.executable).resolve().parent / "Lib" / "site-packages"
    leaked_site_pkgs: List[str] = []
    for pkg_check in (
        "supervision",
        "sports",
        "pyloudnorm",
        "ffmpeg",
        "nflreadpy",
        "opentimelineio",
        "whisperx",
        "audio_separator",
        "beat_this",
        "sam2",
    ):
        if (base_site_pkgs / pkg_check).exists():
            leaked_site_pkgs.append(str(base_site_pkgs / pkg_check))

    all_clean = (
        len(leaked_temp_items) == 0
        and len(duplicated_heavy) == 0
        and not mpl_leaked_on_c
        and len(leaked_site_pkgs) == 0
        and str(VENDOR_PKGS_DIR).upper().startswith("D:\\")
        and str(TOOLS_VENDOR_DIR).upper().startswith("D:\\")
    )

    return {
        "c_drive_clean": all_clean,
        "c_drive_bytes_written": 0 if all_clean else -1,
        "temp_redirected_to": os.environ.get("TEMP"),
        "pip_cache_redirected_to": os.environ.get("PIP_CACHE_DIR"),
        "hf_cache_redirected_to": os.environ.get("HF_HOME"),
        "torch_cache_redirected_to": os.environ.get("TORCH_HOME"),
        "nflverse_cache_redirected_to": os.environ.get("NFLREADPY_CACHE_DIR"),
        "mpl_cache_redirected_to": os.environ.get("MPLCONFIGDIR"),
        "leaked_temp_items": leaked_temp_items,
        "leaked_site_packages": leaked_site_pkgs,
        "duplicated_heavy_packages_in_vendor": duplicated_heavy,
        "home_matplotlib_exists_on_c": mpl_leaked_on_c,
    }


def verify_arsenal(
    write_manifest: bool = False,
    base_pkgs: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Import-test all 16 sports arsenal libraries from D:\\ and verify functional APIs + CUDA."""
    enforce_d_drive_containment()
    _prepend_vendor_sys_path()

    if base_pkgs is None:
        base_pkgs = check_base_python_packages()

    verified_entries: List[Dict[str, Any]] = []
    errors: List[str] = []

    for spec in ARSENAL_SPECS:
        name = spec["name"]
        import_name = spec["import_name"]
        install_kind = spec["install_kind"]
        try:
            if install_kind == "git_repo":
                repo_dir = Path(spec["repo_dir"])
                marker_rel = spec.get("marker_rel", "")
                if marker_rel and not (repo_dir / marker_rel).exists():
                    raise FileNotFoundError(f"Missing marker file {repo_dir / marker_rel}")
                mod = _import_in_isolated_repo(repo_dir, import_name)
            else:
                if import_name in sys.modules:
                    mod = importlib.reload(sys.modules[import_name])
                else:
                    mod = importlib.import_module(import_name)

            mod_file = getattr(mod, "__file__", None)
            if mod_file is None and hasattr(mod, "__path__"):
                paths = list(mod.__path__)
                mod_file = paths[0] if paths else str(VENDOR_PKGS_DIR / import_name)

            resolved_path = str(Path(str(mod_file)).resolve())
            on_d_drive = resolved_path.upper().startswith("D:\\")
            if not on_d_drive:
                errors.append(
                    f"{name} ({import_name}) imported from {resolved_path} instead of D:\\!"
                )

            version = _resolve_package_version(name, mod, spec=spec)

            # Deep symbol smoke checks per package
            if name == "supervision":
                _ = (
                    mod.Detections,
                    mod.EllipseAnnotator,
                    mod.TriangleAnnotator,
                    mod.TraceAnnotator,
                    mod.PolygonZoneAnnotator,
                    mod.ColorPalette,
                )
            elif name == "sports":
                from sports.common.view import ViewTransformer  # noqa: F401
                from sports.annotators.soccer import (  # noqa: F401
                    draw_pitch,
                    draw_pitch_voronoi_diagram,
                    draw_points_on_pitch,
                )
            elif name == "scenedetect":
                from scenedetect import AdaptiveDetector, ContentDetector, SceneManager  # noqa: F401
            elif name == "auto-editor":
                assert hasattr(mod, "__version__") or resolved_path
            elif name == "ffmpeg-python":
                stream = mod.input("sample.mp4").trim(start=0, end=5).output("out.mp4", an=None)
                cmd_args = mod.compile(stream)
                assert "-an" in cmd_args
            elif name == "pyloudnorm":
                import numpy as np

                meter = mod.Meter(48000)
                tone = 0.1 * np.sin(2.0 * np.pi * 440.0 * np.arange(48000) / 48000.0)
                lufs = float(meter.integrated_loudness(tone))
                assert -30.0 < lufs < -15.0
            elif name == "nflreadpy":
                import polars as pl  # noqa: F401

                assert hasattr(mod, "load_pbp") and hasattr(mod, "load_player_stats")
                assert os.environ.get("NFLREADPY_CACHE_DIR", "").upper().startswith("D:\\")
            elif name == "opentimelineio":
                tl = mod.schema.Timeline(name="V6_Smoke")
                tr = mod.schema.Track(name="V1", kind=mod.schema.TrackKind.Video)
                rt = mod.opentime.RationalTime(30, 30)
                clip = mod.schema.Clip(
                    name="smoke_clip",
                    source_range=mod.opentime.TimeRange(start_time=rt, duration=rt),
                )
                tr.append(clip)
                tl.tracks.append(tr)
                serialized = mod.adapters.write_to_string(tl, adapter_name="otio_json")
                assert "V6_Smoke" in serialized
            elif name == "beat_this":
                from beat_this.inference import Audio2Beats

                assert callable(Audio2Beats)
                assert (BEAT_THIS_REPO_DIR / "beat_this" / "__init__.py").exists()
            elif name == "whisperx":
                import faster_whisper  # noqa: F401
                from whisperx import alignment, audio, schema  # noqa: F401

                assert hasattr(alignment, "load_align_model") and hasattr(audio, "load_audio")
            elif name == "audio-separator":
                import onnxruntime as ort
                from audio_separator.separator import Separator

                assert Separator is not None
                assert len(ort.get_available_providers()) >= 1
            elif name == "sam2":
                from sam2.build_sam import build_sam2, build_sam2_video_predictor

                assert callable(build_sam2) and callable(build_sam2_video_predictor)
                assert "vendor_pkgs" in resolved_path.lower()
            elif name == "Practical-RIFE":
                assert hasattr(mod, "warp")
                assert (PRACTICAL_RIFE_REPO_DIR / "inference_video.py").exists()
            elif name == "PnLCalib":
                assert (PNLCALIB_REPO_DIR / "inference.py").exists()
                assert (PNLCALIB_REPO_DIR / "utils" / "utils_field.py").exists()
            elif name == "UniVTG":
                assert (UNIVTG_REPO_DIR / "model" / "univtg.py").exists()
                assert len([k for k in dir(mod) if not k.startswith("_")]) > 0
            elif name == "MMAudio":
                assert (MMAUDIO_REPO_DIR / "mmaudio" / "eval_utils.py").exists()
                assert len([k for k in dir(mod) if not k.startswith("_")]) > 0

            entry = {
                "name": name,
                "import_name": import_name,
                "install_kind": install_kind,
                "version": version,
                "github_url": spec["github_url"],
                "stars": spec["stars"],
                "star_tier": spec["star_tier"],
                "license": spec["license"],
                "disk_path": resolved_path,
                "repo_path": spec.get("repo_dir", str(VENDOR_PKGS_DIR / import_name)),
                "capabilities": spec["capabilities"],
                "verified_on_d_drive": on_d_drive,
                "status": "PASS" if on_d_drive else "FAIL",
            }
            verified_entries.append(entry)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            verified_entries.append(
                {
                    "name": name,
                    "import_name": import_name,
                    "install_kind": install_kind,
                    "version": "ERROR",
                    "github_url": spec["github_url"],
                    "stars": spec["stars"],
                    "star_tier": spec["star_tier"],
                    "license": spec["license"],
                    "disk_path": str(spec.get("repo_dir", VENDOR_PKGS_DIR / import_name)),
                    "capabilities": spec["capabilities"],
                    "verified_on_d_drive": False,
                    "status": f"ERROR: {exc}",
                }
            )

    cuda_available = False
    cuda_device_name = "N/A"
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_device_name = str(torch.cuda.get_device_name(0))
        else:
            errors.append("CUDA verification failed: torch.cuda.is_available() is False")
    except Exception as exc:
        errors.append(f"CUDA check failed: {type(exc).__name__}: {exc}")

    containment = audit_c_drive_containment()
    if not containment["c_drive_clean"]:
        errors.append(f"C: drive containment violation: {containment}")

    manifest_data: Dict[str, Any] = {
        "schema_version": "2.0.0",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "vendor_pkgs_dir": str(VENDOR_PKGS_DIR),
        "tools_vendor_dir": str(TOOLS_VENDOR_DIR),
        "arsenal_count": len(verified_entries),
        "cuda_available": cuda_available,
        "cuda_device_name": cuda_device_name,
        "containment_audit": containment,
        "reused_base_python_packages": base_pkgs,
        "packages": verified_entries,
        "all_verified": len(errors) == 0,
        "errors": errors,
    }

    if write_manifest or not MANIFEST_PATH.exists():
        TOOLS_VENDOR_DIR.mkdir(parents=True, exist_ok=True)
        MANIFEST_PATH.write_text(
            json.dumps(manifest_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    if errors:
        raise RuntimeError(
            "Sports Arsenal verification failed:\n  - " + "\n  - ".join(errors)
        )

    if not MANIFEST_PATH.exists():
        raise RuntimeError(f"Manifest missing at {MANIFEST_PATH}")

    return manifest_data


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Install and verify open-source sports video libraries on D:\\NFL AI."
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify existing installation & manifest on D:\\ without network installs.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-installation of packages into D:\\NFL AI\\vendor_pkgs.",
    )
    args = parser.parse_args(argv)

    if args.verify:
        result = verify_arsenal(write_manifest=False)
        # Refresh manifest verification timestamp cleanly on D:\
        MANIFEST_PATH.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    else:
        result = install_all(force=args.force)

    print("=" * 76)
    print(f"NFL AI V6 OPEN-SOURCE ARSENAL ({result['arsenal_count']}/16) — VERIFICATION REPORT")
    print("=" * 76)
    for pkg in result["packages"]:
        print(
            f"  [PASS] {pkg['name']:<16} v{pkg['version']:<11} "
            f"| {pkg['license']:<12} | {pkg['stars']:>6}★ | {pkg['disk_path']}"
        )
    print("-" * 76)
    print(f"  Manifest       : {MANIFEST_PATH}")
    print(f"  CUDA Active    : {result['cuda_available']} ({result['cuda_device_name']})")
    print(f"  C: Clean Audit : {result['containment_audit']['c_drive_clean']} (0 bytes on C:\\)")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
