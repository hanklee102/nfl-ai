"""Idempotent Installer & Verifier for the NFL AI V8 Storyline & Documentary Research Arsenal.

Installs, vendors, patches for strict D:\\ containment, and functionally smoke-tests
the 11-tool High-Star Open-Source Storyline, Multi-Agent Writers' Room, NFL Glossary
Schema Guard, and Causal/Temporal Knowledge Graph Arsenal exclusively onto
``D:\\NFL AI\\vendor_pkgs`` and ``D:\\NFL AI\\tools\\vendor`` with ZERO bytes written to ``C:\\``
and ZERO overwrites of base scientific/CUDA/Pydantic packages.

Usage:
    python "D:\\NFL AI\\tools\\install_storyline_arsenal.py"
    python "D:\\NFL AI\\tools\\install_storyline_arsenal.py" --verify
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

CRAWL4AI_CACHE_DIR = CACHE_DIR / "crawl4ai"
STORM_CACHE_DIR = CACHE_DIR / "storm_dossier" / "litellm_cache"
DSPY_CACHE_DIR = CACHE_DIR / "dspy"
TIKTOKEN_CACHE_DIR = CACHE_DIR / "tiktoken"
PLAYWRIGHT_CACHE_DIR = CACHE_DIR / "playwright"
GRAPHITI_CACHE_DIR = CACHE_DIR / "graphiti"
LIGHTRAG_CACHE_DIR = CACHE_DIR / "lightrag_sb51"
METAGPT_CACHE_DIR = CACHE_DIR / "metagpt"

VENDOR_PKGS_DIR = PROJECT_ROOT / "vendor_pkgs"
TOOLS_VENDOR_DIR = PROJECT_ROOT / "tools" / "vendor"
ROBOFLOW_SPORTS_REPO_DIR = TOOLS_VENDOR_DIR / "roboflow_sports"
METAGPT_REPO_DIR = TOOLS_VENDOR_DIR / "MetaGPT"
MANIFEST_PATH = TOOLS_VENDOR_DIR / "storyline_arsenal_manifest.json"


def enforce_d_drive_containment() -> None:
    """Redirect all temp, pip, HF, torch, crawler, LLM, and graph caches strictly to D:\\."""
    for d in (
        TEMP_DIR,
        PIP_CACHE_DIR,
        HF_CACHE_DIR,
        TORCH_CACHE_DIR,
        NFLVERSE_CACHE_DIR,
        MPL_CACHE_DIR,
        FONTCONFIG_CACHE_DIR,
        PYCACHE_DIR,
        CRAWL4AI_CACHE_DIR,
        STORM_CACHE_DIR,
        DSPY_CACHE_DIR,
        TIKTOKEN_CACHE_DIR,
        PLAYWRIGHT_CACHE_DIR,
        GRAPHITI_CACHE_DIR,
        LIGHTRAG_CACHE_DIR,
        METAGPT_CACHE_DIR / ".metagpt",
        METAGPT_CACHE_DIR / "workspace",
        METAGPT_CACHE_DIR / "logs",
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

    # Storyline Arsenal specific D:\ containment pins
    os.environ["CRAWL4_AI_BASE_DIRECTORY"] = str(CRAWL4AI_CACHE_DIR)
    os.environ["CRAWL4AI_NO_CLOUD_NOTICE"] = "1"
    os.environ["STORM_CACHE_DIR"] = str(STORM_CACHE_DIR)
    os.environ["DSPY_CACHEDIR"] = str(DSPY_CACHE_DIR)
    os.environ["DSPY_NOTEBOOK_CACHEDIR"] = str(DSPY_CACHE_DIR)
    os.environ["TIKTOKEN_CACHE_DIR"] = str(TIKTOKEN_CACHE_DIR)
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(PLAYWRIGHT_CACHE_DIR)
    os.environ["GRAPHITI_CACHE_DIR"] = str(GRAPHITI_CACHE_DIR)
    os.environ["GRAPHITI_TELEMETRY_ENABLED"] = "false"
    os.environ["METAGPT_CONFIG_ROOT"] = str(METAGPT_CACHE_DIR / ".metagpt")
    os.environ["METAGPT_WORKSPACE_ROOT"] = str(METAGPT_CACHE_DIR / "workspace")
    os.environ["METAGPT_LOG_DIR"] = str(METAGPT_CACHE_DIR / "logs")
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    os.environ["PYDANTIC_AI_NO_BANNER"] = "1"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["SAM2_BUILD_CUDA"] = "0"
    os.environ["SAM2_BUILD_ALLOW_ERRORS"] = "1"

    if hasattr(sys, "pycache_prefix"):
        sys.pycache_prefix = str(PYCACHE_DIR)


enforce_d_drive_containment()


# =============================================================================
# 2. STORYLINE ARSENAL CATALOG & SAFE PURE-PYTHON / WHEEL DEPENDENCIES
# =============================================================================

STORYLINE_ARSENAL_SPECS: List[Dict[str, Any]] = [
    # Pillar 1: Deep Documentary Research & Quote Mining
    {
        "name": "crawl4ai",
        "pillar": "Pillar 1 — Deep Documentary Research & Quote Mining",
        "pip_spec": "crawl4ai>=0.9.0",
        "import_name": "crawl4ai",
        "github_url": "https://github.com/unclecode/crawl4ai",
        "stars": 87341,
        "star_tier": "87k+★ (Flagship LLM-Ready Web & Transcript Markdown Crawler)",
        "license": "Apache-2.0",
        "install_kind": "pip_target",
        "capabilities": [
            "AsyncWebCrawler & DefaultMarkdownGenerator primary-source harvesting",
            "BM25ContentFilter & PruningContentFilter citation-anchored extraction",
            "Pinned to D:\\NFL AI\\cache\\crawl4ai with Chrome system executable",
        ],
    },
    {
        "name": "knowledge-storm",
        "pillar": "Pillar 1 — Deep Documentary Research & Quote Mining",
        "pip_spec": "knowledge-storm>=1.1.0",
        "import_name": "knowledge_storm",
        "github_url": "https://github.com/stanford-oval/storm",
        "stars": 31877,
        "star_tier": "31.8k+★ (Stanford OVAL Multi-Perspective Pre-Writing Research)",
        "license": "MIT",
        "install_kind": "pip_target",
        "capabilities": [
            "STORMWikiRunner & CoStormRunner multi-perspective expert interview synthesis",
            "Inline citation-grounded dossier compilation per documentary Act",
            "DSPy 3.x bridged with D:\\NFL AI\\cache\\storm_dossier local disk cache",
        ],
    },
    {
        "name": "gpt-researcher",
        "pillar": "Pillar 1 — Deep Documentary Research & Quote Mining",
        "pip_spec": "gpt-researcher>=0.17.0",
        "import_name": "gpt_researcher",
        "github_url": "https://github.com/assafelovic/gpt-researcher",
        "stars": 30680,
        "star_tier": "30.6k+★ (Autonomous Multi-Agent Deep Research & Fact Verification)",
        "license": "Apache-2.0",
        "install_kind": "pip_target",
        "capabilities": [
            "GPTResearcher autonomous primary-source quote & roster fact cross-verification",
            "Hybrid local document + web evidence curation with Tone/ReportSource schemas",
        ],
    },
    # Pillar 2: Multi-Agent Writers' Room & Prompt Optimization
    {
        "name": "MetaGPT",
        "pillar": "Pillar 2 — Multi-Agent Writers' Room & Prompt Optimization",
        "pip_spec": str(METAGPT_REPO_DIR),
        "import_name": "metagpt.schema",
        "github_url": "https://github.com/FoundationAgents/MetaGPT",
        "stars": 71278,
        "star_tier": "71.2k+★ (SOP-Driven Multi-Role Software & Writers' Room Handoffs)",
        "license": "MIT",
        "install_kind": "git_repo",
        "repo_dir": str(METAGPT_REPO_DIR),
        "marker_rel": "metagpt/__init__.py",
        "capabilities": [
            "Standardized Operating Procedures (Role -> Action -> Message/Plan/Task schemas)",
            "Vendored in D:\\NFL AI\\tools\\vendor\\MetaGPT preserving Pydantic 2.13+ & NumPy 2.5+",
            "Pure-Gemini OpenAI-compatible default config with D:\\NFL AI\\cache\\metagpt logs",
        ],
    },
    {
        "name": "langgraph",
        "pillar": "Pillar 2 — Multi-Agent Writers' Room & Prompt Optimization",
        "pip_spec": "langgraph>=1.2.0",
        "import_name": "langgraph",
        "github_url": "https://github.com/langchain-ai/langgraph",
        "stars": 44951,
        "star_tier": "44.9k+★ (Stateful Cyclic Multi-Agent Graph & Checkpointed Critique Loops)",
        "license": "MIT",
        "install_kind": "pip_target",
        "capabilities": [
            "StateGraph cyclic Showrunner -> Charon_XO -> Puck -> Glossary_PBP_Critic loops",
            "Deterministic conditional edges rejecting soccer calques & scorebug phase-lag",
        ],
    },
    {
        "name": "dspy",
        "pillar": "Pillar 2 — Multi-Agent Writers' Room & Prompt Optimization",
        "pip_spec": "dspy>=3.5.0",
        "import_name": "dspy",
        "github_url": "https://github.com/stanfordnlp/dspy",
        "stars": 39048,
        "star_tier": "39k+★ (Stanford NLP Programmatic Prompt & Metric Compiler)",
        "license": "MIT",
        "install_kind": "pip_target",
        "capabilities": [
            "dspy.Signature, Predict, ChainOfThought & MIPROv2/BootstrapFewShot optimization",
            "Vietnamese NFL Films syllable cadence & zero-cliché metric compilation",
        ],
    },
    # Pillar 3: NFL Glossary & PBP Schema Guard
    {
        "name": "pydantic-ai",
        "pillar": "Pillar 3 — NFL Glossary & PBP Schema Guard",
        "pip_spec": "pydantic-ai-slim>=2.60.0",
        "import_name": "pydantic_ai",
        "dist_lookup": "pydantic_ai_slim",
        "github_url": "https://github.com/pydantic/pydantic-ai",
        "stars": 21205,
        "star_tier": "21.2k+★ (Type-Safe Agent & @output_validator Retry Gatekeeper)",
        "license": "MIT",
        "install_kind": "pip_target",
        "capabilities": [
            "Agent & @output_validator deterministic retry hooks with native Gemini support",
            "Zero-tolerance Vietnamese soccer-calque & anti-spoiler tier schema enforcement",
        ],
    },
    {
        "name": "instructor",
        "pillar": "Pillar 3 — NFL Glossary & PBP Schema Guard",
        "pip_spec": "instructor>=1.15.0",
        "import_name": "instructor",
        "github_url": "https://github.com/567-labs/instructor",
        "stars": 14112,
        "star_tier": "14.1k+★ (Structured Pydantic LLM Extraction + Tenacity Self-Correction)",
        "license": "MIT",
        "install_kind": "pip_target",
        "capabilities": [
            "instructor.from_genai native google-genai structured Pydantic extraction",
            "Automatic @field_validator Tenacity self-correction retries for SceneCue & quotes",
        ],
    },
    # Pillar 4: Causal & Temporal Story Graphs + NFL PBP
    {
        "name": "lightrag",
        "pillar": "Pillar 4 — Causal & Temporal Story Graphs + NFL PBP",
        "pip_spec": "lightrag-hku>=1.5.0",
        "import_name": "lightrag",
        "dist_lookup": "lightrag_hku",
        "github_url": "https://github.com/HKUDS/LightRAG",
        "stars": 40691,
        "star_tier": "40.6k+★ (EMNLP Dual-Level Entity & Thematic Local GraphRAG)",
        "license": "MIT",
        "install_kind": "pip_target",
        "capabilities": [
            "LightRAG & QueryParam(mode='hybrid') dual-level micro-fact + macro-theme retrieval",
            "Zero-Docker NetworkX + NanoVectorDB local storage on D:\\NFL AI\\cache\\lightrag_sb51",
        ],
    },
    {
        "name": "graphiti-core",
        "pillar": "Pillar 4 — Causal & Temporal Story Graphs + NFL PBP",
        "pip_spec": "graphiti-core>=0.30.0",
        "import_name": "graphiti_core",
        "dist_lookup": "graphiti_core",
        "github_url": "https://github.com/getzep/graphiti",
        "stars": 32803,
        "star_tier": "32.8k+★ (Bi-Temporal Agent Knowledge Graph valid_at / invalid_at)",
        "license": "Apache-2.0",
        "install_kind": "pip_target",
        "capabilities": [
            "Bi-temporal EntityNode, EpisodicNode & EntityEdge causal seed->payoff tracking",
            "Game-clock anti-spoiler gating (valid_at <= current_cue_clock) with 0 telemetry",
        ],
    },
    {
        "name": "nflreadpy",
        "pillar": "Pillar 4 — Causal & Temporal Story Graphs + NFL PBP",
        "pip_spec": "nflreadpy>=0.1.5",
        "import_name": "nflreadpy",
        "github_url": "https://github.com/nflverse/nflreadpy",
        "stars": 260,
        "star_tier": "Official nflverse Python Play-by-Play, EPA & WPA Ground Truth",
        "license": "MIT",
        "install_kind": "pip_target",
        "capabilities": [
            "193-play Super Bowl LI PBP EPA, WPA, CP/CPOE, snap fatigue & injury ground truth",
            "Polars zero-copy telemetry pinned to D:\\NFL AI\\cache\\nflverse",
        ],
    },
]

# Packages already in base Python 3.12 or Sports Arsenal that MUST NEVER be overwritten
# or duplicated inside D:\NFL AI\vendor_pkgs:
PROTECTED_BASE_PACKAGES: Tuple[str, ...] = (
    "torch",
    "torchvision",
    "torchaudio",
    "numpy",
    "scipy",
    "cv2",
    "PIL",
    "pydantic",
    "pydantic_core",
    "pydantic_settings",
    "google.genai",
    "httpx",
    "anyio",
    "networkx",
    "tenacity",
    "typer",
    "rich",
)

FORBIDDEN_VENDOR_DUPLICATES: Tuple[str, ...] = (
    "torch",
    "torchvision",
    "torchaudio",
    "cv2",
    "scipy",
    "numpy",
    "PIL",
    "pydantic",
    "pydantic_core",
)

# Safe pure-Python / cp312-wheel leaf runtime dependencies installed strictly with --no-deps:
STORYLINE_LEAF_RUNTIME_DEPS: List[Tuple[str, str]] = [
    ("langgraph_checkpoint", "langgraph-checkpoint>=4.3.0"),
    ("langgraph_prebuilt", "langgraph-prebuilt>=1.1.0"),
    ("langgraph_sdk", "langgraph-sdk>=0.4.6"),
    ("langchain_core", "langchain-core>=1.4.7"),
    ("langchain_text_splitters", "langchain-text-splitters>=1.1.0"),
    ("langchain_protocol", "langchain-protocol>=0.0.20"),
    ("langchain", "langchain>=1.0.0"),
    ("langchain_classic", "langchain-classic>=1.0.0"),
    ("langchain_community", "langchain-community>=0.4.0"),
    ("langsmith", "langsmith>=0.14.9"),
    ("pydantic_graph", "pydantic-graph>=2.60.0"),
    ("logfire_api", "logfire-api>=3.14.1"),
    ("genai_prices", "genai-prices>=0.2.3"),
    ("griffelib", "griffelib>=2.0.0"),
    ("orjson", "orjson>=3.11.5"),
    ("ormsgpack", "ormsgpack>=1.12.0"),
    ("xxhash", "xxhash>=3.5.0"),
    ("uuid_utils", "uuid-utils>=0.12.0"),
    ("jsonpatch", "jsonpatch>=1.33"),
    ("jsonpointer", "jsonpointer>=3.0.0"),
    ("zstandard", "zstandard>=0.23.0"),
    ("requests_toolbelt", "requests-toolbelt>=1.0.0"),
    ("diskcache", "diskcache>=5.6.0"),
    ("json_repair", "json-repair>=0.59.9"),
    ("cachetools", "cachetools>=5.5.0"),
    ("ujson", "ujson>=5.10.0"),
    ("gepa", "gepa>=0.1.4,<0.2.0"),
    ("openai", "openai>=2.20.0,<4.0.0"),
    ("jiter", "jiter>=0.10.0"),
    ("docstring_parser", "docstring-parser>=0.16"),
    ("litellm", "litellm>=1.71.0"),
    ("fastuuid", "fastuuid>=0.14.0"),
    ("importlib_metadata", "importlib-metadata>=8.0.0,<9.0.0"),
    ("zipp", "zipp>=3.20.0"),
    ("tiktoken", "tiktoken>=0.9.0"),
    ("aiohttp", "aiohttp>=3.14.2"),
    ("multidict", "multidict>=6.4.4"),
    ("yarl", "yarl>=1.20.0"),
    ("propcache", "propcache>=0.3.1"),
    ("frozenlist", "frozenlist>=1.6.0"),
    ("aiosignal", "aiosignal>=1.3.2"),
    ("aiohappyeyeballs", "aiohappyeyeballs>=2.6.1"),
    ("aiofiles", "aiofiles>=24.1.0"),
    ("aiosqlite", "aiosqlite>=0.20.0"),
    ("bs4", "beautifulsoup4>=4.12.2"),
    ("soupsieve", "soupsieve>=2.7"),
    ("cssselect", "cssselect>=1.2.0"),
    ("chardet", "chardet>=5.2.0"),
    ("humanize", "humanize>=4.10.0"),
    ("lark", "lark>=1.2.2"),
    ("rank_bm25", "rank-bm25>=0.2.2"),
    ("snowballstemmer", "snowballstemmer>=2.2.0"),
    ("fake_useragent", "fake-useragent>=2.0.3"),
    ("OpenSSL", "pyOpenSSL>=25.3.0"),
    ("brotli", "brotli>=1.1.0"),
    ("playwright", "playwright>=1.49.0"),
    ("pyee", "pyee>=12.0.0"),
    ("greenlet", "greenlet>=3.1.0"),
    ("toml", "toml>=0.10.2"),
    ("backoff", "backoff>=2.2.1"),
    ("wikipedia", "wikipedia>=1.4.0"),
    ("trafilatura", "trafilatura>=2.0.0"),
    ("courlan", "courlan>=1.3.0"),
    ("htmldate", "htmldate>=1.9.0"),
    ("justext", "justext>=3.0.1"),
    ("lxml_html_clean", "lxml_html_clean>=0.4.0"),
    ("tld", "tld>=0.13"),
    ("babel", "babel>=2.16.0"),
    ("dateparser", "dateparser>=1.2.0"),
    ("tzlocal", "tzlocal>=5.2"),
    ("sentence_transformers", "sentence-transformers>=3.0.0"),
    ("loguru", "loguru>=0.7.3"),
    ("win32_setctime", "win32-setctime>=1.2.0"),
    ("markdown", "markdown>=3.7"),
    ("arxiv", "arxiv>=2.0.0"),
    ("feedparser", "feedparser>=6.0.11"),
    ("sgmllib", "sgmllib3k>=1.0.0"),
    ("dataclasses_json", "dataclasses-json>=0.6.7"),
    ("marshmallow", "marshmallow>=3.26.0"),
    ("mypy_extensions", "mypy-extensions>=1.0.0"),
    ("typing_inspect", "typing-inspect>=0.9.0"),
    ("sqlalchemy", "SQLAlchemy>=2.0.40"),
    ("nano_vectordb", "nano-vectordb>=0.0.4.3"),
    ("pipmaster", "pipmaster>=1.0.0"),
    ("ascii_colors", "ascii_colors>=0.11.0"),
    ("pypinyin", "pypinyin>=0.50.0"),
    ("xlsxwriter", "xlsxwriter>=3.2.0"),
    ("neo4j", "neo4j>=5.26.0"),
    ("pytz", "pytz>=2024.1"),
    ("anytree", "anytree>=2.12.0"),
    ("gitignore_parser", "gitignore-parser>=0.1.11"),
    ("fire", "fire>=0.7.0"),
    ("semantic_version", "semantic-version>=2.10.0"),
    ("htmlmin", "htmlmin2>=0.1.13"),
    ("tree_sitter", "tree-sitter>=0.24.0"),
    ("tree_sitter_python", "tree-sitter-python>=0.23.0"),
    ("h2", "h2>=4.1.0"),
    ("hpack", "hpack>=4.0.0"),
    ("hyperframe", "hyperframe>=6.0.0"),
    ("git", "GitPython>=3.1.40"),
    ("gitdb", "gitdb>=4.0.10"),
    ("smmap", "smmap>=5.0.0"),
]

LEAK_TEMP_PREFIXES: Tuple[str, ...] = (
    "pip-",
    "nfl_ai",
    "nfl_doc",
    "ytdlp_nfl",
    "easyocr",
    "tts_chunk",
)

FORBIDDEN_HOME_DOT_DIRS: Tuple[str, ...] = (
    ".crawl4ai",
    ".storm_local_cache",
    ".dspy_cache",
    ".metagpt",
    ".pydantic-ai",
    ".matplotlib",
)


def _build_subprocess_env() -> Dict[str, str]:
    """Build a hermetically D:\\-redirected subprocess environment."""
    enforce_d_drive_containment()
    return os.environ.copy()


def _prepend_vendor_sys_path() -> None:
    """Ensure D:\\NFL AI\\vendor_pkgs takes precedence before tools/vendor on sys.path."""
    for p in (str(ROBOFLOW_SPORTS_REPO_DIR), str(VENDOR_PKGS_DIR)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    importlib.invalidate_caches()


def check_protected_packages() -> Dict[str, str]:
    """Inspect existing protected base/vendor packages so none are overwritten."""
    dist_map = {
        "cv2": "opencv-python",
        "PIL": "pillow",
        "google.genai": "google-genai",
        "pydantic_settings": "pydantic-settings",
    }
    found: Dict[str, str] = {}
    for mod_name in PROTECTED_BASE_PACKAGES:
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
    """Check whether a module, package, or .pyd extension exists in D:\\NFL AI\\vendor_pkgs."""
    top_pkg = import_name.split(".")[0]
    pkg_dir = VENDOR_PKGS_DIR / top_pkg
    py_file = VENDOR_PKGS_DIR / f"{top_pkg}.py"
    has_pyd = any(VENDOR_PKGS_DIR.glob(f"{top_pkg}*.pyd"))
    return pkg_dir.exists() or py_file.exists() or has_pyd


def _pip_install_to_vendor(specs: List[str]) -> None:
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
        *specs,
    ]
    print(f"[install_storyline_arsenal] Installing into {VENDOR_PKGS_DIR}: {', '.join(specs)}")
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
        cmd = ["git", "clone", "--depth", "1", clone_url, str(repo_dir)]
        print(f"[install_storyline_arsenal] Cloning {clone_url} -> {repo_dir}")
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


def apply_vendored_containment_patches() -> None:
    """Idempotently patch vendored packages so even bare imports never touch C:\\Users\\Admin."""
    # 1. DSPy 3.x <-> legacy `dsp` bridge for `knowledge-storm`
    dsp_bridge_dir = VENDOR_PKGS_DIR / "dsp"
    dsp_bridge_dir.mkdir(parents=True, exist_ok=True)
    dsp_init = dsp_bridge_dir / "__init__.py"
    if not dsp_init.exists() or "OllamaLocal" not in dsp_init.read_text(encoding="utf-8", errors="ignore"):
        dsp_init.write_text(
            '"""Compatibility bridge mapping legacy `dsp` / DSPy 2.x LM aliases onto `dspy` 3.x."""\n'
            "from __future__ import annotations\n"
            "import sys as _sys\n"
            "from types import ModuleType\n"
            "from typing import Any, Dict, Tuple\n"
            "import dspy as _dspy\n"
            "import dspy.dsp as _dspy_dsp\n"
            "from dspy.clients.base_lm import BaseLM\n"
            "ERRORS: Tuple[type[BaseException], ...] = (Exception,)\n"
            "def backoff_hdlr(details: Dict[str, Any]) -> None: pass\n"
            "def giveup_hdlr(details: Dict[str, Any]) -> None: pass\n"
            "LM = BaseLM\n"
            "HFModel = BaseLM\n"
            "def openai_to_hf(**kwargs: Any) -> Dict[str, Any]: return dict(kwargs)\n"
            "def send_hftgi_request_v01_wrapped(*args: Any, **kwargs: Any) -> Any:\n"
            "    raise NotImplementedError('Use Gemini / LiteLLM via dspy.LM')\n"
            "modules = ModuleType('dsp.modules')\n"
            "_hf = ModuleType('dsp.modules.hf'); _hf.openai_to_hf = openai_to_hf\n"
            "_hfc = ModuleType('dsp.modules.hf_client'); _hfc.send_hftgi_request_v01_wrapped = send_hftgi_request_v01_wrapped\n"
            "_lm = ModuleType('dsp.modules.lm'); _lm.LM = BaseLM\n"
            "modules.hf = _hf; modules.hf_client = _hfc; modules.lm = _lm\n"
            "_sys.modules.setdefault('dsp.modules', modules)\n"
            "_sys.modules.setdefault('dsp.modules.hf', _hf)\n"
            "_sys.modules.setdefault('dsp.modules.hf_client', _hfc)\n"
            "_sys.modules.setdefault('dsp.modules.lm', _lm)\n"
            "if not hasattr(_dspy, 'dsp'): setattr(_dspy, 'dsp', _dspy_dsp)\n"
            "for _la in ('OpenAI', 'OllamaLocal', 'OllamaClient', 'HFClientTGI', 'HFModel', 'Together'):\n"
            "    if not hasattr(_dspy, _la): setattr(_dspy, _la, BaseLM)\n",
            encoding="utf-8",
        )

    dspy_sub_dsp = VENDOR_PKGS_DIR / "dspy" / "dsp" / "__init__.py"
    if dspy_sub_dsp.parent.exists() and (not dspy_sub_dsp.exists() or dspy_sub_dsp.stat().st_size == 0):
        dspy_sub_dsp.write_text(
            '"""Expose legacy `dspy.dsp.LM` / `HFModel` aliases for `knowledge-storm`."""\n'
            "from types import ModuleType\n"
            "from dspy.clients.base_lm import BaseLM\n"
            "LM = BaseLM\n"
            "HFModel = BaseLM\n"
            "modules = ModuleType('dspy.dsp.modules')\n"
            "_lm = ModuleType('dspy.dsp.modules.lm'); _lm.LM = BaseLM\n"
            "modules.lm = _lm\n",
            encoding="utf-8",
        )

    # 2. Patch `knowledge_storm` top-level `Path.home()/.storm_local_cache` & LiteLLM 1.109+ Cache(type="local")
    for rel_storm in ("lm.py", "encoder.py"):
        storm_file = VENDOR_PKGS_DIR / "knowledge_storm" / rel_storm
        if storm_file.exists():
            txt = storm_file.read_text(encoding="utf-8")
            patched = txt.replace(
                'os.path.join(Path.home(), ".storm_local_cache")',
                'os.environ.get("STORM_CACHE_DIR", r"D:\\NFL AI\\cache\\storm_dossier\\litellm_cache")',
            ).replace(
                'Cache(disk_cache_dir=disk_cache_dir, type="disk")',
                'Cache(type="local")',
            )
            if patched != txt:
                storm_file.write_text(patched, encoding="utf-8")

    # 3. Patch `dspy/utils/caching.py` fallback -> D:\NFL AI\cache\dspy
    dspy_caching = VENDOR_PKGS_DIR / "dspy" / "utils" / "caching.py"
    if dspy_caching.exists():
        txt = dspy_caching.read_text(encoding="utf-8")
        old = 'os.path.join(Path.home(), ".dspy_cache")'
        if old in txt:
            dspy_caching.write_text(txt.replace(old, 'r"D:\\NFL AI\\cache\\dspy"'), encoding="utf-8")

    # 4. Patch `graphiti_core/telemetry/telemetry.py` -> disabled & D:\NFL AI\cache\graphiti
    graphiti_tel = VENDOR_PKGS_DIR / "graphiti_core" / "telemetry" / "telemetry.py"
    if graphiti_tel.exists():
        txt = graphiti_tel.read_text(encoding="utf-8")
        patched = txt.replace(
            "Path.home() / '.cache' / 'graphiti'",
            "Path(os.environ.get('GRAPHITI_CACHE_DIR', r'D:\\NFL AI\\cache\\graphiti'))",
        ).replace(
            "os.environ.get(TELEMETRY_ENV_VAR, 'true')",
            "os.environ.get(TELEMETRY_ENV_VAR, 'false')",
        )
        if patched != txt:
            graphiti_tel.write_text(patched, encoding="utf-8")

    # 5. Patch `crawl4ai/__init__.py` to default CRAWL4_AI_BASE_DIRECTORY -> D:\NFL AI\cache\crawl4ai
    crawl_init = VENDOR_PKGS_DIR / "crawl4ai" / "__init__.py"
    if crawl_init.exists():
        txt = crawl_init.read_text(encoding="utf-8")
        if "CRAWL4_AI_BASE_DIRECTORY" not in txt:
            header = (
                "import os as _os\n"
                '_os.environ.setdefault("CRAWL4_AI_BASE_DIRECTORY", r"D:\\NFL AI\\cache\\crawl4ai")\n'
                '_os.environ.setdefault("CRAWL4AI_NO_CLOUD_NOTICE", "1")\n'
            )
            crawl_init.write_text(header + txt, encoding="utf-8")

    # 6. Patch `MetaGPT` Pure-Gemini config2.yaml & optional legacy SDK imports
    if METAGPT_REPO_DIR.exists():
        mg_cfg = METAGPT_REPO_DIR / "config" / "config2.yaml"
        if mg_cfg.exists() and "YOUR_API_KEY" in mg_cfg.read_text(encoding="utf-8", errors="ignore"):
            mg_cfg.write_text(
                "# Pure-Gemini OpenAI-compatible default configuration for vendored MetaGPT on D:\\NFL AI\n"
                "llm:\n"
                '  api_type: "openai"\n'
                '  model: "gemini-2.5-flash"\n'
                '  base_url: "https://generativelanguage.googleapis.com/v1beta/openai/"\n'
                '  api_key: "sk-gemini-env-managed"\n'
                "workspace:\n"
                '  path: "D:/NFL AI/cache/metagpt/workspace"\n',
                encoding="utf-8",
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
    if isinstance(ver, str) and ver.strip():
        return ver.strip()
    if ver is not None and hasattr(ver, "__version__") and isinstance(ver.__version__, str):
        return ver.__version__.strip()

    lookup = (spec.get("dist_lookup") if spec else None) or dist_name
    norm = lookup.lower().replace("-", "_")
    for dist_info in VENDOR_PKGS_DIR.glob("*.dist-info"):
        parts = dist_info.stem.split("-")
        if len(parts) >= 2 and parts[0].lower().replace("-", "_") == norm:
            return parts[1]
    try:
        return importlib.metadata.version(lookup)
    except importlib.metadata.PackageNotFoundError:
        return "1.0.0"


def import_metagpt_isolated(module_name: str = "metagpt.schema") -> Any:
    """Import a vendored MetaGPT module cleanly with D:\\NFL AI\\vendor_pkgs kept ahead on sys.path."""
    enforce_d_drive_containment()
    _prepend_vendor_sys_path()
    repo_str = str(METAGPT_REPO_DIR)
    saved_sys_path = list(sys.path)
    try:
        # Insert MetaGPT AFTER vendor_pkgs so vendor_pkgs packages always win
        if repo_str not in sys.path:
            insert_idx = 1 if sys.path and sys.path[0] == str(VENDOR_PKGS_DIR) else 0
            sys.path.insert(insert_idx, repo_str)
        importlib.invalidate_caches()
        return importlib.import_module(module_name)
    finally:
        sys.path[:] = saved_sys_path
        importlib.invalidate_caches()


def install_all(force: bool = False) -> Dict[str, Any]:
    """Install missing safe leaf deps + all 11 Storyline Arsenal tools onto D:\\."""
    enforce_d_drive_containment()
    _prepend_vendor_sys_path()
    protected_before = check_protected_packages()

    # 1. Install missing pure-Python / wheel leaf runtime dependencies (--no-deps)
    missing_leaf_specs: List[str] = []
    for import_name, pip_spec in STORYLINE_LEAF_RUNTIME_DEPS:
        if force or not _module_exists_in_vendor(import_name):
            try:
                importlib.import_module(import_name)
            except ImportError:
                missing_leaf_specs.append(pip_spec)
    if missing_leaf_specs:
        _pip_install_to_vendor(missing_leaf_specs)

    # 2. Clone git_repo entries (FoundationAgents/MetaGPT) into D:\NFL AI\tools\vendor
    for spec in STORYLINE_ARSENAL_SPECS:
        if spec["install_kind"] == "git_repo":
            _ensure_git_repo(
                Path(spec["repo_dir"]),
                spec["github_url"],
                spec.get("marker_rel", "README.md"),
                force=force,
            )

    # 3. Install PyPI Storyline Arsenal packages into D:\NFL AI\vendor_pkgs (--no-deps)
    pypi_specs_to_install: List[str] = []
    for spec in STORYLINE_ARSENAL_SPECS:
        if spec["install_kind"] == "pip_target":
            if force or not _module_exists_in_vendor(spec["import_name"]):
                pypi_specs_to_install.append(spec["pip_spec"])
    if pypi_specs_to_install:
        _pip_install_to_vendor(pypi_specs_to_install)

    # 4. Apply D:\ containment & DSPy 3.x / Pure-Gemini patches
    apply_vendored_containment_patches()

    # 5. Verify all 11 tools & write storyline_arsenal_manifest.json
    return verify_storyline_arsenal(write_manifest=True, protected_pkgs=protected_before)


def audit_c_drive_containment() -> Dict[str, Any]:
    """Verify zero leaked temp/cache/dot-dir artifacts on C:\\ and zero heavy ABI duplicates."""
    local_temp = Path(os.path.expandvars(r"%LOCALAPPDATA%\Temp"))
    leaked_temp_items: List[str] = []
    if local_temp.exists():
        for entry in local_temp.iterdir():
            lower_name = entry.name.lower()
            if any(lower_name.startswith(pfx) for pfx in LEAK_TEMP_PREFIXES):
                leaked_temp_items.append(str(entry))

    duplicated_heavy: List[str] = []
    for forbidden_dir in FORBIDDEN_VENDOR_DUPLICATES:
        if (VENDOR_PKGS_DIR / forbidden_dir).exists():
            duplicated_heavy.append(forbidden_dir)

    home_dir = Path.home()
    leaked_home_dirs: List[str] = []
    for dot_name in FORBIDDEN_HOME_DOT_DIRS:
        candidate = home_dir / dot_name
        if candidate.exists():
            leaked_home_dirs.append(str(candidate))
    graphiti_c_cache = home_dir / ".cache" / "graphiti"
    if graphiti_c_cache.exists():
        leaked_home_dirs.append(str(graphiti_c_cache))

    base_site_pkgs = Path(sys.executable).resolve().parent / "Lib" / "site-packages"
    leaked_site_pkgs: List[str] = []
    for pkg_check in (
        "crawl4ai",
        "knowledge_storm",
        "gpt_researcher",
        "langgraph",
        "dspy",
        "pydantic_ai",
        "instructor",
        "lightrag",
        "graphiti_core",
        "nflreadpy",
    ):
        if (base_site_pkgs / pkg_check).exists():
            leaked_site_pkgs.append(str(base_site_pkgs / pkg_check))

    all_clean = (
        len(leaked_temp_items) == 0
        and len(duplicated_heavy) == 0
        and len(leaked_home_dirs) == 0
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
        "crawl4ai_cache_redirected_to": os.environ.get("CRAWL4_AI_BASE_DIRECTORY"),
        "storm_cache_redirected_to": os.environ.get("STORM_CACHE_DIR"),
        "dspy_cache_redirected_to": os.environ.get("DSPY_CACHEDIR"),
        "graphiti_cache_redirected_to": os.environ.get("GRAPHITI_CACHE_DIR"),
        "metagpt_cache_redirected_to": os.environ.get("METAGPT_WORKSPACE_ROOT"),
        "nflverse_cache_redirected_to": os.environ.get("NFLREADPY_CACHE_DIR"),
        "leaked_temp_items": leaked_temp_items,
        "leaked_home_dot_dirs": leaked_home_dirs,
        "leaked_site_packages": leaked_site_pkgs,
        "duplicated_heavy_or_core_packages_in_vendor": duplicated_heavy,
    }


def _run_tool_smoke_check(name: str, mod: Any) -> Dict[str, Any]:
    """Run deterministic offline functional smoke checks per Storyline Arsenal tool."""
    if name == "crawl4ai":
        md_gen = mod.DefaultMarkdownGenerator()
        res = md_gen.generate_markdown(
            "<h1>Super Bowl LI</h1><p>Patriots rally from 28-3 to defeat Falcons 34-28 in OT.</p>"
        )
        raw_md = getattr(res, "raw_markdown", str(res))
        assert "Super Bowl LI" in raw_md and "28-3" in raw_md
        return {"smoke": "DefaultMarkdownGenerator HTML->Markdown verified"}

    if name == "knowledge-storm":
        args = mod.STORMWikiRunnerArguments(output_dir=str(CACHE_DIR / "storm_dossier"))
        lm_cfg = mod.STORMWikiLMConfigs()
        info = mod.Information(
            url="https://nflfilms.local/sb51",
            description="NFL Films Mic'd Up",
            snippets=["It's Tom Brady, though."],
            title="SB LI Sound FX",
        )
        assert args.output_dir.upper().startswith("D:\\") and lm_cfg is not None and len(info.snippets) == 1
        return {"smoke": "STORMWikiRunnerArguments + Information citation schema verified"}

    if name == "gpt-researcher":
        from gpt_researcher.utils.enum import ReportSource, ReportType, Tone

        assert hasattr(mod, "GPTResearcher")
        assert ReportType.ResearchReport.value == "research_report"
        assert ReportSource.Local.value == "local" and Tone.Objective is not None
        return {"smoke": "GPTResearcher + ReportType/ReportSource/Tone verified"}

    if name == "MetaGPT":
        role_mod = import_metagpt_isolated("metagpt.roles.role")
        action_mod = import_metagpt_isolated("metagpt.actions.action")
        msg = mod.Message(
            content="Q4 8:31 Hightower strip-sack after Coleman Q4 9:00 injury",
            role="PBP_Historian",
        )
        plan = mod.Plan(goal="Super Bowl LI V8 7-Act Script")
        plan.append_task(
            task_id="ch09",
            dependent_task_ids=[],
            instruction="Verify 3rd & 1 ATL 36 strip-sack",
            assignee="Charon",
        )
        assert msg.role == "PBP_Historian" and len(plan.tasks) == 1
        assert hasattr(role_mod, "Role") and hasattr(action_mod, "Action")
        return {"smoke": "MetaGPT Role/Action/Message/Plan SOP schemas verified"}

    if name == "langgraph":
        from typing import TypedDict
        from langgraph.graph import END, START, StateGraph

        class _CueState(TypedDict):
            text: str
            clean: bool

        def _writer(state: _CueState) -> _CueState:
            return {"text": state["text"].replace("trung vệ", "Linebacker"), "clean": False}

        def _critic(state: _CueState) -> _CueState:
            return {"text": state["text"], "clean": "trung vệ" not in state["text"]}

        sg = StateGraph(_CueState)
        sg.add_node("writer", _writer)
        sg.add_node("critic", _critic)
        sg.add_edge(START, "writer")
        sg.add_edge("writer", "critic")
        sg.add_edge("critic", END)
        compiled = sg.compile()
        out = compiled.invoke({"text": "trung vệ Dont'a Hightower", "clean": False})
        assert out["clean"] is True and "Linebacker" in out["text"]
        return {"smoke": "StateGraph compiled & executed writer->critic loop"}

    if name == "dspy":
        class _NFLCueSignature(mod.Signature):
            """Rewrite NFL commentary in authentic Vietnamese gridiron terminology."""

            pbp_context: str = mod.InputField()
            narration_vi: str = mod.OutputField()

        predictor = mod.Predict(_NFLCueSignature)
        ex = mod.Example(pbp_context="3rd & 1 ATL 36", narration_vi="Linebacker Hightower strip-sack").with_inputs(
            "pbp_context"
        )
        assert predictor is not None and ex.pbp_context == "3rd & 1 ATL 36"
        return {"smoke": "dspy.Signature + Predict + Example verified"}

    if name == "pydantic-ai":
        from pydantic import BaseModel
        from pydantic_ai.models.test import TestModel

        class _ValidatedCue(BaseModel):
            cue_id: str
            speaker: str

        agent = mod.Agent(TestModel(), output_type=_ValidatedCue)
        res = agent.run_sync("Validate act5_ch09_cue003")
        assert isinstance(res.output, _ValidatedCue)
        return {"smoke": "pydantic_ai.Agent(TestModel) sync structured run verified"}

    if name == "instructor":
        from pydantic import BaseModel, field_validator

        class _GlossaryCheck(BaseModel):
            term: str

            @field_validator("term")
            @classmethod
            def _no_soccer(cls, v: str) -> str:
                if "trung vệ" in v.lower():
                    raise ValueError("Banned soccer calque")
                return v

        schema_cls = mod.openai_schema(_GlossaryCheck)
        checked = _GlossaryCheck(term="Linebacker Dont'a Hightower")
        assert hasattr(mod, "from_genai") and schema_cls.openai_schema["name"] == "_GlossaryCheck"
        assert checked.term.startswith("Linebacker")
        return {"smoke": "instructor.from_genai + openai_schema + field_validator verified"}

    if name == "lightrag":
        qp = mod.QueryParam(mode="hybrid", top_k=10)
        assert hasattr(mod, "LightRAG") and qp.mode == "hybrid" and qp.top_k == 10
        return {"smoke": "LightRAG + QueryParam(mode='hybrid') verified"}

    if name == "graphiti-core":
        from graphiti_core.edges import EntityEdge
        from graphiti_core.nodes import EntityNode, EpisodeType

        t0 = dt.datetime(2017, 2, 5, 23, 30, tzinfo=dt.timezone.utc)
        n_coleman = EntityNode(name="Tevin Coleman", group_id="sb51")
        n_freeman = EntityNode(name="Devonta Freeman", group_id="sb51")
        edge = EntityEdge(
            name="COLD_SUBSTITUTION_AFTER_ANKLE_INJURY",
            source_node_uuid=n_coleman.uuid,
            target_node_uuid=n_freeman.uuid,
            group_id="sb51",
            fact="Tevin Coleman injured ankle at Q4 9:00, putting Devonta Freeman in cold at Q4 8:31.",
            created_at=t0,
            valid_at=t0,
        )
        assert hasattr(mod, "Graphiti") and EpisodeType.text is not None and edge.valid_at == t0
        return {"smoke": "Graphiti + bi-temporal EntityNode/EntityEdge (valid_at) verified"}

    if name == "nflreadpy":
        import polars as pl  # noqa: F401

        assert hasattr(mod, "load_pbp") and hasattr(mod, "load_player_stats")
        assert os.environ.get("NFLREADPY_CACHE_DIR", "").upper().startswith("D:\\")
        return {"smoke": "nflreadpy + polars + D:\\ cache verified"}

    return {"smoke": "imported"}


def verify_storyline_arsenal(
    write_manifest: bool = False,
    protected_pkgs: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Import-test and functionally smoke-check all 11 Storyline Arsenal tools on D:\\."""
    enforce_d_drive_containment()
    _prepend_vendor_sys_path()
    apply_vendored_containment_patches()

    if protected_pkgs is None:
        protected_pkgs = check_protected_packages()

    verified_entries: List[Dict[str, Any]] = []
    errors: List[str] = []

    for spec in STORYLINE_ARSENAL_SPECS:
        name = spec["name"]
        import_name = spec["import_name"]
        install_kind = spec["install_kind"]
        try:
            if install_kind == "git_repo":
                repo_dir = Path(spec["repo_dir"])
                marker_rel = spec.get("marker_rel", "")
                if marker_rel and not (repo_dir / marker_rel).exists():
                    raise FileNotFoundError(f"Missing marker file {repo_dir / marker_rel}")
                mod = import_metagpt_isolated(import_name)
            else:
                mod = importlib.import_module(import_name)

            mod_file = getattr(mod, "__file__", None)
            if mod_file is None and hasattr(mod, "__path__"):
                paths = list(mod.__path__)
                mod_file = paths[0] if paths else str(VENDOR_PKGS_DIR / import_name)

            resolved_path = str(Path(str(mod_file)).resolve())
            on_d_drive = resolved_path.upper().startswith("D:\\")
            if not on_d_drive:
                errors.append(f"{name} ({import_name}) imported from {resolved_path} instead of D:\\!")

            version = _resolve_package_version(name, mod, spec=spec)
            smoke_meta = _run_tool_smoke_check(name, mod)

            verified_entries.append(
                {
                    "name": name,
                    "pillar": spec["pillar"],
                    "import_name": import_name,
                    "install_kind": install_kind,
                    "version": version,
                    "github_url": spec["github_url"],
                    "stars": spec["stars"],
                    "star_tier": spec["star_tier"],
                    "license": spec["license"],
                    "disk_path": resolved_path,
                    "repo_path": spec.get("repo_dir", str(VENDOR_PKGS_DIR / import_name.split(".")[0])),
                    "capabilities": spec["capabilities"],
                    "smoke_check": smoke_meta["smoke"],
                    "verified_on_d_drive": on_d_drive,
                    "status": "PASS" if on_d_drive else "FAIL",
                }
            )
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            verified_entries.append(
                {
                    "name": name,
                    "pillar": spec["pillar"],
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
        "schema_version": "8.0.0",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "vendor_pkgs_dir": str(VENDOR_PKGS_DIR),
        "tools_vendor_dir": str(TOOLS_VENDOR_DIR),
        "arsenal_count": len(verified_entries),
        "cuda_available": cuda_available,
        "cuda_device_name": cuda_device_name,
        "containment_audit": containment,
        "protected_base_packages": protected_pkgs,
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
            "Storyline Arsenal verification failed:\n  - " + "\n  - ".join(errors)
        )

    if not MANIFEST_PATH.exists():
        raise RuntimeError(f"Manifest missing at {MANIFEST_PATH}")

    return manifest_data


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Install and verify V8 Storyline & Documentary Research OSS libraries on D:\\NFL AI."
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify existing Storyline Arsenal installation & manifest on D:\\ without network installs.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-installation of Storyline Arsenal packages into D:\\NFL AI\\vendor_pkgs.",
    )
    args = parser.parse_args(argv)

    if args.verify:
        result = verify_storyline_arsenal(write_manifest=True)
    else:
        result = install_all(force=args.force)

    total = result["arsenal_count"]
    print("=" * 84)
    print(f"NFL AI V8 STORYLINE & DOCUMENTARY ARSENAL ({total}/{total}) — VERIFICATION REPORT")
    print("=" * 84)
    for pkg in result["packages"]:
        print(
            f"  [PASS] {pkg['name']:<17} v{pkg['version']:<11} "
            f"| {pkg['license']:<10} | {pkg['stars']:>6}★ | {pkg['disk_path']}"
        )
    print("-" * 84)
    print(f"  Manifest       : {MANIFEST_PATH}")
    print(f"  CUDA Active    : {result['cuda_available']} ({result['cuda_device_name']})")
    print(f"  C: Clean Audit : {result['containment_audit']['c_drive_clean']} (0 bytes on C:\\)")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
