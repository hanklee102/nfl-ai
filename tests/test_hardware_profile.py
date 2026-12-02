"""Unit tests for NFL AI hardware capability profiling and project settings.

Verifies:
1. Settings initialization, path routing to D: drive, and environment variable redirection.
2. Real hardware inspection on the host (GPU RTX 3050, i5-14400F, 32GB RAM, D: disk space).
3. Boundary condition handling, low-resource threshold evaluation, and C: drive protection.
4. CLI execution producing valid human-readable audits and raw JSON outputs.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from config.settings import Settings, settings
from src.hardware_profile import (
    HardwareInspector,
    evaluate_hardware_compliance,
    get_system_specs,
    validate_hardware_requirements,
)


class TestProjectSettings(unittest.TestCase):
    """Test suite for config/settings.py."""

    def test_default_paths(self):
        """Verify default project paths point to designated workspace and cache."""
        self.assertTrue(settings.PROJECT_ROOT.exists())
        self.assertEqual(settings.CACHE_DIR, settings.PROJECT_ROOT / "cache")
        self.assertEqual(settings.HF_CACHE_DIR, settings.CACHE_DIR / "hf")
        self.assertEqual(settings.TORCH_CACHE_DIR, settings.CACHE_DIR / "torch")
        self.assertEqual(settings.TEMP_DIR, settings.CACHE_DIR / "temp")
        self.assertEqual(settings.EASYOCR_CACHE_DIR, settings.CACHE_DIR / "easyocr")
        self.assertEqual(settings.OUTPUT_DIR, settings.PROJECT_ROOT / "output")
        self.assertEqual(settings.LOGS_DIR, settings.PROJECT_ROOT / "logs")
        self.assertEqual(settings.SAMPLES_DIR, settings.PROJECT_ROOT / "samples")

    def test_environment_redirection_protects_c_drive(self):
        """Verify HF_HOME, TORCH_HOME, tempfile, EasyOCR, and TEMP/TMP point to D: drive cache."""
        # HuggingFace and PyTorch
        hf_home = os.environ.get("HF_HOME")
        torch_home = os.environ.get("TORCH_HOME")
        self.assertIsNotNone(hf_home)
        self.assertIsNotNone(torch_home)
        self.assertTrue(hf_home.upper().startswith("D:"), f"HF_HOME must be on D: drive, got {hf_home}")
        self.assertTrue(torch_home.upper().startswith("D:"), f"TORCH_HOME must be on D: drive, got {torch_home}")
        self.assertEqual(os.environ.get("PYTHONIOENCODING"), "utf-8")

        # 1. tempfile.gettempdir() must point to D:\NFL AI\cache\temp
        temp_dir = tempfile.gettempdir()
        self.assertIsNotNone(temp_dir)
        self.assertTrue(temp_dir.upper().startswith("D:"), f"tempfile.gettempdir() must be on D: drive, got {temp_dir}")
        self.assertEqual(Path(temp_dir).resolve(), (settings.CACHE_DIR / "temp").resolve())

        # 2. os.environ['EASYOCR_MODULE_PATH'] must point to D:\NFL AI\cache\easyocr
        easyocr_path = os.environ.get("EASYOCR_MODULE_PATH")
        self.assertIsNotNone(easyocr_path, "EASYOCR_MODULE_PATH must be set in os.environ")
        self.assertTrue(easyocr_path.upper().startswith("D:"), f"EASYOCR_MODULE_PATH must be on D: drive, got {easyocr_path}")
        self.assertEqual(Path(easyocr_path).resolve(), (settings.CACHE_DIR / "easyocr").resolve())

        # 3. os.environ['TEMP'], 'TMP', and 'TMPDIR' must point to D: drive
        env_temp = os.environ.get("TEMP")
        env_tmp = os.environ.get("TMP")
        env_tmpdir = os.environ.get("TMPDIR")
        self.assertIsNotNone(env_temp, "TEMP must be set in os.environ")
        self.assertIsNotNone(env_tmp, "TMP must be set in os.environ")
        self.assertTrue(env_temp.upper().startswith("D:"), f"TEMP must be on D: drive, got {env_temp}")
        self.assertTrue(env_tmp.upper().startswith("D:"), f"TMP must be on D: drive, got {env_tmp}")
        self.assertEqual(Path(env_temp).resolve(), (settings.CACHE_DIR / "temp").resolve())
        self.assertEqual(Path(env_tmp).resolve(), (settings.CACHE_DIR / "temp").resolve())
        if env_tmpdir:
            self.assertTrue(env_tmpdir.upper().startswith("D:"), f"TMPDIR must be on D: drive, got {env_tmpdir}")

        # 4. Actual file creation verification: NamedTemporaryFile must reside on D: drive
        with tempfile.NamedTemporaryFile() as tf:
            tf_path = Path(tf.name)
            self.assertTrue(
                str(tf_path).upper().startswith("D:"),
                f"NamedTemporaryFile created on wrong drive: {tf_path}"
            )

    def test_ensure_directories(self):
        """Verify ensure_directories creates required directories."""
        created = settings.ensure_directories()
        self.assertIsInstance(created, list)
        for target in created:
            self.assertTrue(target.exists(), f"Directory {target} should exist")
            self.assertTrue(target.is_dir(), f"{target} should be a directory")

    def test_model_defaults(self):
        """Verify default models are configured for maximum accuracy."""
        # Audio
        self.assertEqual(settings.audio.model_name, "faster-whisper large-v3")
        self.assertEqual(settings.audio.device, "cuda")
        self.assertEqual(settings.audio.compute_type, "float16")
        self.assertEqual(settings.audio.beam_size, 5)
        self.assertTrue(settings.audio.word_timestamps)

        # Scorebug
        self.assertEqual(settings.scorebug.engine, "easyocr")
        self.assertTrue(settings.scorebug.gpu)
        self.assertFalse(settings.scorebug.verbose)
        self.assertEqual(settings.scorebug.confidence_threshold, 0.40)

        # Multimodal
        self.assertEqual(settings.multimodal.primary_model, "gemini-3.5-flash")
        self.assertEqual(settings.multimodal.tactical_model, "gemini-3.1-pro-preview")
        self.assertEqual(settings.multimodal.fallback_model, "gemini-3.1-flash-lite")
        self.assertEqual(settings.multimodal.expected_api_keys_count, 11)

    def test_settings_to_dict(self):
        """Verify settings dictionary serialization."""
        data = settings.to_dict()
        self.assertIn("paths", data)
        self.assertIn("environment", data)
        self.assertIn("models", data)
        self.assertIn("hardware_thresholds", data)
        self.assertEqual(data["hardware_thresholds"]["min_gpu_vram_gb"], 6.0)
        self.assertTrue(data["hardware_thresholds"]["sequential_vram_isolation"])


class TestHardwareInspectorReal(unittest.TestCase):
    """Test real hardware detection on the current host machine."""

    def test_gpu_specs_real(self):
        """Verify GPU inspection accurately detects NVIDIA RTX 3050 8GB."""
        gpu = HardwareInspector.get_gpu_specs()
        self.assertTrue(gpu.get("cuda_available"), f"CUDA should be available, got: {gpu}")
        self.assertIn("3050", gpu.get("device_name", ""), "GPU name should identify RTX 3050")
        self.assertGreaterEqual(gpu.get("total_vram_gb", 0.0), 7.5, "Total VRAM should be ~8GB")
        self.assertGreater(gpu.get("free_vram_gb", 0.0), 0.0, "Free VRAM must be > 0")
        self.assertEqual(gpu.get("compute_capability"), "8.6", "RTX 3050 is Ampere SM 8.6")
        self.assertIsNotNone(gpu.get("cuda_version"))

    def test_cpu_specs_real(self):
        """Verify CPU inspection detects Intel i5-14400F 10C/16T."""
        cpu = HardwareInspector.get_cpu_specs()
        self.assertIn("i5-14400F", cpu.get("processor_name", ""), "CPU name should identify i5-14400F")
        self.assertEqual(cpu.get("logical_threads"), 16, "Logical thread count should be 16")
        self.assertEqual(cpu.get("physical_cores"), 10, "Physical core count should be 10")
        self.assertEqual(cpu.get("architecture"), "AMD64")

    def test_ram_specs_real(self):
        """Verify physical system RAM is accurately queried (32GB)."""
        ram = HardwareInspector.get_ram_specs()
        self.assertGreaterEqual(ram.get("total_ram_gb", 0.0), 30.0, "Total RAM should be ~32GB")
        self.assertGreater(ram.get("available_ram_gb", 0.0), 5.0, "Available RAM should be > 5GB")
        self.assertGreater(ram.get("memory_load_percent", 0), 0)
        self.assertLess(ram.get("memory_load_percent", 100), 100)

    def test_disk_specs_real(self):
        """Verify D: has high capacity (>1TB free) and C: has low capacity (~34GB free)."""
        disk = HardwareInspector.get_disk_specs()
        self.assertIn("D:\\", disk, "Disk D: must be inspected")
        self.assertIn("C:\\", disk, "Disk C: must be inspected")

        d_drive = disk["D:\\"]
        c_drive = disk["C:\\"]

        self.assertTrue(d_drive.get("is_primary_work_disk"))
        self.assertFalse(d_drive.get("is_constrained"))
        self.assertGreater(d_drive.get("free_gb", 0.0), 1000.0, "Disk D: should have > 1000 GB free")

        self.assertTrue(c_drive.get("is_constrained"))
        self.assertLess(c_drive.get("free_gb", 100.0), 60.0, "Disk C: should be constrained (< 60 GB free)")

    def test_cache_specs_real(self):
        """Verify cache specs confirm safety from C: drive saturation for all caches and temp paths."""
        cache = HardwareInspector.get_cache_specs()

        # Boolean safety flags
        self.assertTrue(cache.get("cache_on_primary_drive"), "cache_dir must be on primary drive (D:)")
        self.assertTrue(cache.get("hf_safe_from_c_drive"), "HF_HOME must be safely routed away from C:")
        self.assertTrue(cache.get("torch_safe_from_c_drive"), "TORCH_HOME must be safely routed away from C:")
        self.assertTrue(cache.get("temp_safe_from_c_drive"), "tempfile dir must be safely routed away from C:")
        self.assertTrue(cache.get("easyocr_safe_from_c_drive"), "EASYOCR_MODULE_PATH must be safely routed away from C:")
        self.assertTrue(cache.get("protected_from_c_exhaustion"), "Overall C: drive protection must evaluate to True")

        # Specific path string validations
        temp_dir_val = cache.get("temp_dir")
        self.assertIsNotNone(temp_dir_val)
        self.assertTrue(temp_dir_val.upper().startswith("D:"), f"temp_dir must be on D: drive, got {temp_dir_val}")
        self.assertEqual(Path(temp_dir_val).resolve(), (settings.CACHE_DIR / "temp").resolve())

        easyocr_val = cache.get("easyocr_module_path")
        self.assertIsNotNone(easyocr_val)
        self.assertTrue(easyocr_val.upper().startswith("D:"), f"easyocr_module_path must be on D: drive, got {easyocr_val}")
        self.assertEqual(Path(easyocr_val).resolve(), (settings.CACHE_DIR / "easyocr").resolve())

    def test_get_system_specs_composition(self):
        """Verify master get_system_specs combines all subsystems."""
        specs = get_system_specs()
        self.assertIn("timestamp", specs)
        self.assertIn("gpu", specs)
        self.assertIn("cpu", specs)
        self.assertIn("ram", specs)
        self.assertIn("disk", specs)
        self.assertIn("cache", specs)

    def test_validate_hardware_requirements_passes_on_real_host(self):
        """Verify that current host satisfies default thresholds."""
        is_valid = validate_hardware_requirements()
        self.assertTrue(is_valid, "Current host must meet hardware requirements")

        compliant, checklist = evaluate_hardware_compliance()
        self.assertTrue(compliant)
        self.assertEqual(len(checklist), 4)
        for msg in checklist:
            self.assertTrue(msg.startswith("[PASS]"), f"Expected passing message, got: {msg}")


class TestHardwareComplianceBoundaries(unittest.TestCase):
    """Test boundary conditions, failure paths, and simulated low-resource environments."""

    @patch("src.hardware_profile.get_system_specs")
    def test_fails_when_cuda_not_available(self, mock_specs):
        """Verify compliance fails when CUDA is missing."""
        mock_specs.return_value = {
            "gpu": {"cuda_available": False, "error": "No CUDA device found"},
            "ram": {"total_ram_gb": 32.0, "available_ram_gb": 16.0},
            "disk": {"D:\\": {"is_primary_work_disk": True, "free_gb": 500.0}},
            "cache": {"protected_from_c_exhaustion": True},
        }
        compliant, checks = evaluate_hardware_compliance(require_cuda=True)
        self.assertFalse(compliant)
        self.assertTrue(any("CUDA is required but not available" in c for c in checks))

    @patch("src.hardware_profile.get_system_specs")
    def test_fails_when_vram_insufficient(self, mock_specs):
        """Verify compliance fails when total VRAM is below threshold."""
        mock_specs.return_value = {
            "gpu": {"cuda_available": True, "total_vram_gb": 4.0, "device_name": "RTX LowEnd"},
            "ram": {"total_ram_gb": 32.0, "available_ram_gb": 16.0},
            "disk": {"D:\\": {"is_primary_work_disk": True, "free_gb": 500.0}},
            "cache": {"protected_from_c_exhaustion": True},
        }
        compliant, checks = evaluate_hardware_compliance(min_vram_gb=6.0)
        self.assertFalse(compliant)
        self.assertTrue(any("Total VRAM 4.0 GB is below requirement" in c for c in checks))

    @patch("src.hardware_profile.get_system_specs")
    def test_fails_when_ram_insufficient(self, mock_specs):
        """Verify compliance fails when system RAM is below threshold."""
        mock_specs.return_value = {
            "gpu": {"cuda_available": True, "total_vram_gb": 8.0, "device_name": "RTX 3050"},
            "ram": {"total_ram_gb": 8.0, "available_ram_gb": 2.0},
            "disk": {"D:\\": {"is_primary_work_disk": True, "free_gb": 500.0}},
            "cache": {"protected_from_c_exhaustion": True},
        }
        compliant, checks = evaluate_hardware_compliance(min_ram_gb=16.0)
        self.assertFalse(compliant)
        self.assertTrue(any("System RAM 8.0 GB is below minimum" in c for c in checks))

    @patch("src.hardware_profile.get_system_specs")
    def test_fails_when_disk_d_insufficient(self, mock_specs):
        """Verify compliance fails when primary D: drive free space is below threshold."""
        mock_specs.return_value = {
            "gpu": {"cuda_available": True, "total_vram_gb": 8.0, "device_name": "RTX 3050"},
            "ram": {"total_ram_gb": 32.0, "available_ram_gb": 16.0},
            "disk": {"D:\\": {"is_primary_work_disk": True, "free_gb": 15.0}},
            "cache": {"protected_from_c_exhaustion": True},
        }
        compliant, checks = evaluate_hardware_compliance(min_disk_d_free_gb=50.0)
        self.assertFalse(compliant)
        self.assertTrue(any("free space (15.0 GB) is below 50.0 GB" in c for c in checks))

    @patch("src.hardware_profile.get_system_specs")
    def test_fails_when_cache_routes_to_c_drive(self, mock_specs):
        """Verify compliance fails if cache is mistakenly routed to C: drive."""
        mock_specs.return_value = {
            "gpu": {"cuda_available": True, "total_vram_gb": 8.0, "device_name": "RTX 3050"},
            "ram": {"total_ram_gb": 32.0, "available_ram_gb": 16.0},
            "disk": {"D:\\": {"is_primary_work_disk": True, "free_gb": 500.0}},
            "cache": {
                "cache_dir": "C:\\NFL AI\\cache",
                "hf_home": "C:\\Users\\Admin\\.cache",
                "torch_home": "C:\\Users\\Admin\\.cache",
                "protected_from_c_exhaustion": False,
            },
        }
        compliant, checks = evaluate_hardware_compliance()
        self.assertFalse(compliant)
        self.assertTrue(any("Cache redirection compromised" in c for c in checks))

    @patch("src.hardware_profile.get_system_specs")
    def test_fails_when_tempfile_routes_to_c_drive(self, mock_specs):
        """Verify compliance fails if tempfile is mistakenly routed to C: drive."""
        mock_specs.return_value = {
            "gpu": {"cuda_available": True, "total_vram_gb": 8.0, "device_name": "RTX 3050"},
            "ram": {"total_ram_gb": 32.0, "available_ram_gb": 16.0},
            "disk": {"D:\\": {"is_primary_work_disk": True, "free_gb": 500.0}},
            "cache": {
                "cache_dir": "D:\\NFL AI\\cache",
                "hf_home": "D:\\NFL AI\\cache\\hf",
                "torch_home": "D:\\NFL AI\\cache\\torch",
                "temp_dir": "C:\\Users\\Admin\\AppData\\Local\\Temp",
                "easyocr_module_path": "D:\\NFL AI\\cache\\easyocr",
                "cache_on_primary_drive": True,
                "hf_safe_from_c_drive": True,
                "torch_safe_from_c_drive": True,
                "temp_safe_from_c_drive": False,
                "easyocr_safe_from_c_drive": True,
                "protected_from_c_exhaustion": False,
            },
        }
        compliant, checks = evaluate_hardware_compliance()
        self.assertFalse(compliant)
        self.assertTrue(any("Cache redirection compromised" in c for c in checks))

    @patch("src.hardware_profile.get_system_specs")
    def test_fails_when_easyocr_routes_to_c_drive(self, mock_specs):
        """Verify compliance fails if EasyOCR model path is mistakenly routed to C: drive."""
        mock_specs.return_value = {
            "gpu": {"cuda_available": True, "total_vram_gb": 8.0, "device_name": "RTX 3050"},
            "ram": {"total_ram_gb": 32.0, "available_ram_gb": 16.0},
            "disk": {"D:\\": {"is_primary_work_disk": True, "free_gb": 500.0}},
            "cache": {
                "cache_dir": "D:\\NFL AI\\cache",
                "hf_home": "D:\\NFL AI\\cache\\hf",
                "torch_home": "D:\\NFL AI\\cache\\torch",
                "temp_dir": "D:\\NFL AI\\cache\\temp",
                "easyocr_module_path": "C:\\Users\\Admin\\.EasyOCR",
                "cache_on_primary_drive": True,
                "hf_safe_from_c_drive": True,
                "torch_safe_from_c_drive": True,
                "temp_safe_from_c_drive": True,
                "easyocr_safe_from_c_drive": False,
                "protected_from_c_exhaustion": False,
            },
        }
        compliant, checks = evaluate_hardware_compliance()
        self.assertFalse(compliant)
        self.assertTrue(any("Cache redirection compromised" in c for c in checks))


class TestHardwareProfileCLI(unittest.TestCase):
    """Test CLI execution and outputs of python -m src.hardware_profile."""

    def test_cli_standard_execution(self):
        """Verify CLI standard execution completes with exit code 0 and audit message."""
        result = subprocess.run(
            [sys.executable, "-m", "src.hardware_profile"],
            cwd=str(settings.PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, f"CLI failed: {result.stderr}")
        self.assertIn("HARDWARE MEETS ALL REQUIREMENTS", result.stdout)
        self.assertIn("RTX 3050", result.stdout)
        self.assertIn("i5-14400F", result.stdout)

    def test_cli_json_execution(self):
        """Verify CLI --json outputs parseable JSON with all required keys."""
        result = subprocess.run(
            [sys.executable, "-m", "src.hardware_profile", "--json"],
            cwd=str(settings.PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, f"CLI JSON failed: {result.stderr}")
        # Strip potential Windows powershell profile banner if piped
        stdout = result.stdout
        json_start = stdout.find("{")
        self.assertGreaterEqual(json_start, 0, "Output must contain JSON opening brace")
        payload = json.loads(stdout[json_start:])
        self.assertIn("specs", payload)
        self.assertIn("compliant", payload)
        self.assertIn("checks", payload)
        self.assertTrue(payload["compliant"])
        self.assertIn("gpu", payload["specs"])
        self.assertIn("cpu", payload["specs"])
        self.assertIn("ram", payload["specs"])
        self.assertIn("disk", payload["specs"])

    def test_cli_validate_flag(self):
        """Verify CLI --validate exits 0 on valid host."""
        result = subprocess.run(
            [sys.executable, "-m", "src.hardware_profile", "--validate"],
            cwd=str(settings.PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, f"Validation flag failed: {result.stderr}")


if __name__ == "__main__":
    unittest.main()
