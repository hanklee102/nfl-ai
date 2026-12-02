"""Centralized configuration and environment management for NFL AI Pipeline.

This module guarantees that all deep learning models, frame caches, and temporary
artifacts are directed to the high-capacity D: drive (protecting the constrained
C: drive which has only ~34GB free).
"""

from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class AudioModelConfig:
    """Configuration for commentary and acoustic transcription models."""
    model_name: str = "faster-whisper large-v3"
    hf_model_id: str = "Systran/faster-whisper-large-v3"
    device: str = "cuda"
    compute_type: str = "float16"
    beam_size: int = 5
    word_timestamps: bool = True
    vad_filter: bool = True
    whistle_lowcut_hz: float = 2800.0
    whistle_highcut_hz: float = 3400.0
    crowd_surge_rms_threshold_db: float = 6.0


@dataclass(frozen=True)
class ScorebugConfig:
    """Configuration for Scoreboard HUD OCR tracking."""
    engine: str = "easyocr"
    languages: tuple[str, ...] = ("en",)
    gpu: bool = True
    verbose: bool = False
    confidence_threshold: float = 0.40
    roi_crop_top: bool = False
    roi_crop_bottom: bool = True


@dataclass(frozen=True)
class MultimodalConfig:
    """Configuration for Gemini Multimodal LLM analysis."""
    primary_model: str = "gemini-3.5-flash"
    tactical_model: str = "gemini-3.1-pro-preview"
    fallback_model: str = "gemini-3.1-flash-lite"
    default_env_path: Path = Path(r"C:\Users\Admin\Desktop\NBA AI\.env")
    expected_api_keys_count: int = 11
    max_retries_on_rate_limit: int = 5
    rate_limit_cooldown_seconds: float = 60.0


@dataclass(frozen=True)
class HardwareThresholds:
    """Hardware requirements and guardrails."""
    min_gpu_vram_gb: float = 6.0
    recommended_gpu_vram_gb: float = 8.0
    min_system_ram_gb: float = 16.0
    recommended_system_ram_gb: float = 32.0
    min_disk_free_gb: float = 50.0
    sequential_vram_isolation: bool = True
    primary_disk_drive: str = "D:\\"
    constrained_disk_drive: str = "C:\\"


class Settings:
    """Master pipeline settings managing paths, hardware thresholds, and model defaults."""

    def __init__(self, project_root: Optional[Path] = None, cache_dir: Optional[Path] = None):
        # Resolve project root
        if project_root is not None:
            self.PROJECT_ROOT = Path(project_root).resolve()
        else:
            env_root = os.environ.get("NFL_PROJECT_ROOT")
            if env_root:
                self.PROJECT_ROOT = Path(env_root).resolve()
            else:
                self.PROJECT_ROOT = Path(__file__).resolve().parent.parent

        # Critical path definitions (Default to D: drive to protect C: drive)
        if cache_dir is not None:
            self.CACHE_DIR = Path(cache_dir).resolve()
        else:
            env_cache = os.environ.get("NFL_CACHE_DIR")
            if env_cache:
                self.CACHE_DIR = Path(env_cache).resolve()
            else:
                self.CACHE_DIR = self.PROJECT_ROOT / "cache"

        self.HF_CACHE_DIR = self.CACHE_DIR / "hf"
        self.TORCH_CACHE_DIR = self.CACHE_DIR / "torch"
        self.OUTPUT_DIR = self.PROJECT_ROOT / "output"
        self.LOGS_DIR = self.PROJECT_ROOT / "logs"
        self.SAMPLES_DIR = self.PROJECT_ROOT / "samples"
        self.PROXIES_DIR = self.CACHE_DIR / "proxies"
        self.TEMP_AUDIO_DIR = self.CACHE_DIR / "audio"
        self.TEMP_DIR = self.CACHE_DIR / "temp"
        self.EASYOCR_CACHE_DIR = self.CACHE_DIR / "easyocr"
        self.TORCH_EXTENSIONS_DIR = self.TORCH_CACHE_DIR / "extensions"
        self.MATPLOTLIB_CACHE_DIR = self.CACHE_DIR / "matplotlib"
        self.FONTCONFIG_CACHE_DIR = self.CACHE_DIR / "fontconfig"

        # Model configurations
        self.audio = AudioModelConfig()
        self.scorebug = ScorebugConfig()
        self.multimodal = MultimodalConfig()
        self.hardware = HardwareThresholds()

        # Enforce environment redirection to D: cache
        self.apply_environment_redirection()

    def apply_environment_redirection(self) -> None:
        """Point all temporary and model cache paths to D: drive to prevent C: drive exhaustion."""
        # Proactively ensure critical directories exist so tempfile open/mkstemp calls succeed
        self.TEMP_DIR.mkdir(parents=True, exist_ok=True)
        self.EASYOCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.TORCH_EXTENSIONS_DIR.mkdir(parents=True, exist_ok=True)
        self.MATPLOTLIB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.FONTCONFIG_CACHE_DIR.mkdir(parents=True, exist_ok=True)

        # 1. OS & Python runtime temporary file redirection
        temp_dir_str = str(self.TEMP_DIR)
        os.environ["TEMP"] = temp_dir_str
        os.environ["TMP"] = temp_dir_str
        os.environ["TMPDIR"] = temp_dir_str
        tempfile.tempdir = temp_dir_str

        # 2. EasyOCR model storage redirection
        easyocr_dir_str = str(self.EASYOCR_CACHE_DIR)
        os.environ["EASYOCR_MODULE_PATH"] = easyocr_dir_str
        os.environ["MODULE_PATH"] = easyocr_dir_str
        # Hot-patch in-memory EasyOCR modules in case already imported
        if "easyocr.config" in sys.modules:
            sys.modules["easyocr.config"].MODULE_PATH = easyocr_dir_str
        if "easyocr.easyocr" in sys.modules:
            sys.modules["easyocr.easyocr"].MODULE_PATH = easyocr_dir_str

        # 3. PyTorch & JIT extension caching
        os.environ["TORCH_HOME"] = str(self.TORCH_CACHE_DIR)
        os.environ["TORCH_EXTENSIONS_DIR"] = str(self.TORCH_EXTENSIONS_DIR)

        # 4. Hugging Face hub & dataset caching
        os.environ["HF_HOME"] = str(self.HF_CACHE_DIR)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(self.HF_CACHE_DIR / "hub")
        os.environ["TRANSFORMERS_CACHE"] = str(self.HF_CACHE_DIR / "hub")
        os.environ["HF_DATASETS_CACHE"] = str(self.HF_CACHE_DIR / "datasets")

        # 5. Matplotlib & Fontconfig cache redirection (prevent C: disk leaks)
        os.environ["MPLCONFIGDIR"] = str(self.MATPLOTLIB_CACHE_DIR)
        os.environ["FONTCONFIG_PATH"] = str(self.FONTCONFIG_CACHE_DIR)

        # 6. Standard console encoding
        os.environ["PYTHONIOENCODING"] = "utf-8"

    def ensure_directories(self) -> List[Path]:
        """Ensure all runtime and cache directories exist on disk."""
        created_paths: List[Path] = []
        target_dirs = [
            self.CACHE_DIR,
            self.HF_CACHE_DIR,
            self.TORCH_CACHE_DIR,
            self.TORCH_EXTENSIONS_DIR,
            self.TEMP_DIR,
            self.EASYOCR_CACHE_DIR,
            self.MATPLOTLIB_CACHE_DIR,
            self.FONTCONFIG_CACHE_DIR,
            self.OUTPUT_DIR,
            self.LOGS_DIR,
            self.SAMPLES_DIR,
            self.PROXIES_DIR,
            self.TEMP_AUDIO_DIR,
        ]
        for d in target_dirs:
            d.mkdir(parents=True, exist_ok=True)
            created_paths.append(d)
        return created_paths

    def to_dict(self) -> Dict[str, Any]:
        """Return a structured dictionary representation of the configuration."""
        return {
            "paths": {
                "project_root": str(self.PROJECT_ROOT),
                "cache_dir": str(self.CACHE_DIR),
                "hf_cache_dir": str(self.HF_CACHE_DIR),
                "torch_cache_dir": str(self.TORCH_CACHE_DIR),
                "torch_extensions_dir": str(self.TORCH_EXTENSIONS_DIR),
                "temp_dir": str(self.TEMP_DIR),
                "easyocr_cache_dir": str(self.EASYOCR_CACHE_DIR),
                "matplotlib_cache_dir": str(self.MATPLOTLIB_CACHE_DIR),
                "fontconfig_cache_dir": str(self.FONTCONFIG_CACHE_DIR),
                "output_dir": str(self.OUTPUT_DIR),
                "logs_dir": str(self.LOGS_DIR),
                "samples_dir": str(self.SAMPLES_DIR),
                "proxies_dir": str(self.PROXIES_DIR),
                "temp_audio_dir": str(self.TEMP_AUDIO_DIR),
            },
            "environment": {
                "TEMP": os.environ.get("TEMP"),
                "TMP": os.environ.get("TMP"),
                "TMPDIR": os.environ.get("TMPDIR"),
                "EASYOCR_MODULE_PATH": os.environ.get("EASYOCR_MODULE_PATH"),
                "TORCH_HOME": os.environ.get("TORCH_HOME"),
                "TORCH_EXTENSIONS_DIR": os.environ.get("TORCH_EXTENSIONS_DIR"),
                "HF_HOME": os.environ.get("HF_HOME"),
                "MPLCONFIGDIR": os.environ.get("MPLCONFIGDIR"),
                "FONTCONFIG_PATH": os.environ.get("FONTCONFIG_PATH"),
                "PYTHONIOENCODING": os.environ.get("PYTHONIOENCODING"),
            },
            "models": {
                "audio": {
                    "model_name": self.audio.model_name,
                    "hf_model_id": self.audio.hf_model_id,
                    "device": self.audio.device,
                    "compute_type": self.audio.compute_type,
                    "beam_size": self.audio.beam_size,
                    "word_timestamps": self.audio.word_timestamps,
                },
                "scorebug": {
                    "engine": self.scorebug.engine,
                    "gpu": self.scorebug.gpu,
                    "verbose": self.scorebug.verbose,
                    "confidence_threshold": self.scorebug.confidence_threshold,
                },
                "multimodal": {
                    "primary_model": self.multimodal.primary_model,
                    "tactical_model": self.multimodal.tactical_model,
                    "fallback_model": self.multimodal.fallback_model,
                    "default_env_path": str(self.multimodal.default_env_path),
                },
            },
            "hardware_thresholds": {
                "min_gpu_vram_gb": self.hardware.min_gpu_vram_gb,
                "recommended_gpu_vram_gb": self.hardware.recommended_gpu_vram_gb,
                "min_system_ram_gb": self.hardware.min_system_ram_gb,
                "min_disk_free_gb": self.hardware.min_disk_free_gb,
                "sequential_vram_isolation": self.hardware.sequential_vram_isolation,
            },
        }


# Global singleton instance initialized at import time
settings = Settings()
