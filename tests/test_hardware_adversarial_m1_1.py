"""Adversarial Stress Harness and Empirical Verification for Milestone 1.

Written and executed by Challenger M1_1 (teamwork_challenger).
Performs adversarial stress testing against:
1. Low memory / monkey-patched RAM bounds and probe failures.
2. Missing CUDA, missing PyTorch, corrupted device queries, and VRAM boundaries.
3. Disk usage near zero, 0-byte drives, non-existent drives, and inaccessible primary drive.
4. Validation under actual host specs vs inadequate specs.
5. C: drive temp file and cache leakage audit (tempfile, easyocr, huggingface, pytorch).
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure project root is in sys.path
PROJECT_ROOT = Path(r"D:\NFL AI")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config.settings as settings_module
from config.settings import Settings, settings
from src.hardware_profile import (
    HardwareInspector,
    evaluate_hardware_compliance,
    get_system_specs,
    validate_hardware_requirements,
)


class AdversarialHardwareProfileSuite(unittest.TestCase):
    """Adversarial stress-testing of hardware probe and compliance validator."""

    # =========================================================================
    # 1. Adversarial RAM Tests (Monkey-patched low memory & failure modes)
    # =========================================================================

    @patch("src.hardware_profile.HardwareInspector.get_ram_specs")
    def test_ram_below_minimum_fails_validation(self, mock_ram):
        """Test that system RAM below 16 GB strictly fails compliance validation."""
        # 15.99 GB is just below 16.0 GB threshold
        mock_ram.return_value = {
            "total_ram_bytes": int(15.99 * (1024**3)),
            "total_ram_gb": 15.99,
            "available_ram_bytes": int(8.0 * (1024**3)),
            "available_ram_gb": 8.0,
            "used_ram_gb": 7.99,
            "memory_load_percent": 50,
        }
        compliant, checks = evaluate_hardware_compliance(min_ram_gb=16.0)
        self.assertFalse(compliant, "System with 15.99 GB RAM must fail validation")
        self.assertTrue(any("System RAM 15.99 GB is below minimum required 16.0 GB" in c for c in checks))

        # 8 GB and 4 GB low-spec machines
        for ram_gb in [4.0, 8.0, 12.0]:
            mock_ram.return_value = {
                "total_ram_bytes": int(ram_gb * (1024**3)),
                "total_ram_gb": ram_gb,
                "available_ram_bytes": int(2.0 * (1024**3)),
                "available_ram_gb": 2.0,
                "used_ram_gb": ram_gb - 2.0,
                "memory_load_percent": 75,
            }
            self.assertFalse(
                validate_hardware_requirements(min_ram_gb=16.0),
                f"RAM {ram_gb} GB must fail validate_hardware_requirements"
            )

    @patch("src.hardware_profile.HardwareInspector.get_ram_specs")
    def test_ram_exact_boundary_passes_validation(self, mock_ram):
        """Test that system RAM exactly at 16.0 GB passes compliance validation."""
        mock_ram.return_value = {
            "total_ram_bytes": int(16.0 * (1024**3)),
            "total_ram_gb": 16.0,
            "available_ram_bytes": int(8.0 * (1024**3)),
            "available_ram_gb": 8.0,
            "used_ram_gb": 8.0,
            "memory_load_percent": 50,
        }
        compliant, checks = evaluate_hardware_compliance(min_ram_gb=16.0)
        self.assertTrue(compliant, "RAM exactly at 16.0 GB must pass validation")
        self.assertTrue(any("[PASS] System RAM: 16.0 GB" in c for c in checks))

    @patch("ctypes.windll.kernel32.GlobalMemoryStatusEx", return_value=0)
    @patch.dict(sys.modules, {"psutil": None})
    def test_ram_probe_complete_system_failure_fallback(self, mock_kernel):
        """Test fallback behavior when both Windows kernel32 and psutil fail."""
        ram_specs = HardwareInspector.get_ram_specs()
        self.assertEqual(ram_specs["total_ram_gb"], 0.0)
        self.assertEqual(ram_specs["available_ram_gb"], 0.0)
        # Compliance should safely fail without throwing unhandled exceptions
        with patch("src.hardware_profile.HardwareInspector.get_ram_specs", return_value=ram_specs):
            self.assertFalse(validate_hardware_requirements())

    # =========================================================================
    # 2. Adversarial CUDA & GPU Tests (Missing CUDA, missing torch, low VRAM)
    # =========================================================================

    def test_cuda_unavailable_fails_validation(self):
        """Test that missing CUDA fails compliance when require_cuda=True."""
        with patch("torch.cuda.is_available", return_value=False):
            gpu_specs = HardwareInspector.get_gpu_specs()
            self.assertFalse(gpu_specs["cuda_available"])
            self.assertEqual(gpu_specs["total_vram_gb"], 0.0)
            self.assertEqual(gpu_specs["device_count"], 0)

            with patch("src.hardware_profile.HardwareInspector.get_gpu_specs", return_value=gpu_specs):
                compliant, checks = evaluate_hardware_compliance(require_cuda=True)
                self.assertFalse(compliant)
                self.assertTrue(any("CUDA is required but not available" in c for c in checks))

                # If require_cuda=False, CUDA failure must NOT fail compliance
                compliant_no_cuda, checks_no_cuda = evaluate_hardware_compliance(require_cuda=False)
                self.assertTrue(compliant_no_cuda)
                self.assertTrue(any("CUDA check skipped by request" in c for c in checks_no_cuda))

    def test_torch_import_error_handled_gracefully(self):
        """Test that missing PyTorch package is caught safely by get_gpu_specs."""
        with patch.dict(sys.modules, {"torch": None}):
            gpu_specs = HardwareInspector.get_gpu_specs()
            self.assertFalse(gpu_specs["cuda_available"])
            self.assertEqual(gpu_specs["device_name"], "Unknown")
            self.assertIn("error", gpu_specs)

    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.cuda.get_device_name", side_effect=RuntimeError("CUDA driver initialization failed"))
    def test_cuda_runtime_crash_handled_gracefully(self, mock_name, mock_avail):
        """Test that runtime driver exception during GPU query does not crash process."""
        gpu_specs = HardwareInspector.get_gpu_specs()
        self.assertFalse(gpu_specs["cuda_available"])
        self.assertIn("CUDA driver initialization failed", gpu_specs["error"])

    @patch("src.hardware_profile.HardwareInspector.get_gpu_specs")
    def test_vram_below_minimum_fails_validation(self, mock_gpu):
        """Test total VRAM below 6.0 GB fails validation."""
        # 5.99 GB VRAM boundary
        mock_gpu.return_value = {
            "cuda_available": True,
            "device_name": "Low VRAM GPU",
            "total_vram_gb": 5.99,
            "free_vram_gb": 5.0,
        }
        compliant, checks = evaluate_hardware_compliance(min_vram_gb=6.0)
        self.assertFalse(compliant)
        self.assertTrue(any("Total VRAM 5.99 GB is below requirement of 6.0 GB" in c for c in checks))

        # 6.00 GB exact boundary
        mock_gpu.return_value = {
            "cuda_available": True,
            "device_name": "Exact Boundary GPU",
            "total_vram_gb": 6.00,
            "free_vram_gb": 5.0,
        }
        compliant, checks = evaluate_hardware_compliance(min_vram_gb=6.0)
        self.assertTrue(compliant)
        self.assertTrue(any("[PASS] GPU: Exact Boundary GPU with 6.0 GB VRAM" in c for c in checks))

    # =========================================================================
    # 3. Adversarial Disk Tests (0-byte drive, full drive, non-existent drives)
    # =========================================================================

    def test_disk_specs_with_nonexistent_and_invalid_drives(self):
        """Test get_disk_specs handles non-existent drives and bad paths without uncaught errors."""
        bad_drives = ["Z:\\", "InvalidDriveLetter:\\nonexistent\\subpath", ""]
        disk_specs = HardwareInspector.get_disk_specs(drives=bad_drives)
        self.assertEqual(len(disk_specs), 3)

        # InvalidDriveLetter must be marked inaccessible
        bad_path_spec = disk_specs["InvalidDriveLetter:\\nonexistent\\subpath"]
        self.assertEqual(bad_path_spec["status"], "inaccessible")
        self.assertEqual(bad_path_spec["free_gb"], 0.0)
        self.assertIn("error", bad_path_spec)

    @patch("shutil.disk_usage")
    def test_disk_zero_capacity_avoids_division_by_zero(self, mock_usage):
        """Test zero total capacity disk does not cause ZeroDivisionError in percent_free."""
        # Simulate a 0-byte virtual drive
        mock_usage.return_value = MagicMock(total=0, used=0, free=0)
        disk_specs = HardwareInspector.get_disk_specs(drives=["M:\\"])
        self.assertIn("M:\\", disk_specs)
        m_spec = disk_specs["M:\\"]
        self.assertEqual(m_spec["total_gb"], 0.0)
        self.assertEqual(m_spec["percent_free"], 0.0)

    @patch("src.hardware_profile.HardwareInspector.get_disk_specs")
    def test_disk_primary_free_space_boundary_evaluation(self, mock_disk):
        """Test D: drive free space below 50.0 GB threshold fails validation."""
        # 49.99 GB free on D:
        mock_disk.return_value = {
            "D:\\": {
                "drive": "D:\\",
                "total_gb": 1000.0,
                "used_gb": 950.01,
                "free_gb": 49.99,
                "is_primary_work_disk": True,
                "status": "warning_low_disk",
            }
        }
        compliant, checks = evaluate_hardware_compliance(min_disk_d_free_gb=50.0)
        self.assertFalse(compliant)
        self.assertTrue(any("Primary work disk D:\\ free space (49.99 GB) is below 50.0 GB" in c for c in checks))

        # 0.0 GB free on D: (completely saturated disk)
        mock_disk.return_value = {
            "D:\\": {
                "drive": "D:\\",
                "total_gb": 1000.0,
                "used_gb": 1000.0,
                "free_gb": 0.0,
                "is_primary_work_disk": True,
                "status": "warning_low_disk",
            }
        }
        compliant, checks = evaluate_hardware_compliance(min_disk_d_free_gb=50.0)
        self.assertFalse(compliant)
        self.assertTrue(any("Primary work disk D:\\ free space (0.0 GB) is below 50.0 GB" in c for c in checks))

        # 50.0 GB exact threshold
        mock_disk.return_value = {
            "D:\\": {
                "drive": "D:\\",
                "total_gb": 1000.0,
                "used_gb": 950.0,
                "free_gb": 50.0,
                "is_primary_work_disk": True,
                "status": "healthy",
            }
        }
        compliant, checks = evaluate_hardware_compliance(min_disk_d_free_gb=50.0)
        self.assertTrue(compliant)
        self.assertTrue(any("[PASS] Primary work disk D:\\ has 50.0 GB free" in c for c in checks))

    @patch("src.hardware_profile.HardwareInspector.get_disk_specs")
    def test_missing_primary_disk_fails_validation(self, mock_disk):
        """Test that if D: drive is missing and no disk is marked primary, validation fails."""
        mock_disk.return_value = {
            "C:\\": {
                "drive": "C:\\",
                "free_gb": 30.0,
                "is_primary_work_disk": False,
                "status": "warning_low_disk",
            }
        }
        compliant, checks = evaluate_hardware_compliance()
        self.assertFalse(compliant)
        self.assertTrue(any("Primary work disk could not be located" in c for c in checks))

    # =========================================================================
    # 4. Host Ground-Truth Real Verification
    # =========================================================================

    def test_host_actual_specs_pass_validation(self):
        """Empirically verify that the real host machine passes all requirements."""
        compliant, checklist = evaluate_hardware_compliance()
        self.assertTrue(compliant, f"Real host must pass compliance. Checklist: {checklist}")
        self.assertEqual(len(checklist), 4)
        for check in checklist:
            self.assertTrue(check.startswith("[PASS]"), f"Check failed: {check}")

        self.assertTrue(validate_hardware_requirements())

    # =========================================================================
    # 5. C: Drive Temp & Cache Leakage Audit (Empirical Investigation)
    # =========================================================================

    def test_cache_specs_detects_c_drive_corruption(self):
        """Test that get_cache_specs properly flags when cache is placed on C:."""
        with patch.dict(os.environ, {"HF_HOME": "C:\\Users\\Admin\\.cache\\hf", "TORCH_HOME": "C:\\Users\\Admin\\.cache\\torch"}):
            with patch.object(settings, "CACHE_DIR", Path("C:\\NFL AI\\cache")):
                cache_specs = HardwareInspector.get_cache_specs()
                self.assertFalse(cache_specs["protected_from_c_exhaustion"])

    def test_audit_tempfile_default_leakage_to_c_drive(self):
        """Empirically verify whether tempfile creates files on C: drive.
        
        FINDING: In the current settings.py implementation, apply_environment_redirection()
        redirects HF_HOME and TORCH_HOME, but DOES NOT redirect os.environ['TEMP'],
        os.environ['TMP'], or tempfile.tempdir to D:\\NFL AI\\cache\\temp.
        Consequently, standard tempfile operations default to C:\\Users\\Admin\\AppData\\Local\\Temp!
        """
        temp_dir = tempfile.gettempdir()
        temp_f = tempfile.NamedTemporaryFile()
        temp_path = Path(temp_f.name)
        temp_f.close()

        print(f"\n--- [EMPIRICAL C: DRIVE LEAKAGE AUDIT] ---")
        print(f"Current tempfile.gettempdir(): {temp_dir}")
        print(f"Sample temp file created at   : {temp_path}")
        print(f"Drive letter of temp file     : {temp_path.drive}")

        # Document whether temp files are redirected to D: or leaking to C:
        is_leaking_to_c = str(temp_path).upper().startswith("C:")
        if is_leaking_to_c:
            print("CRITICAL FINDING: tempfile is currently writing to C: drive!")
        else:
            print("SAFE: tempfile is directed away from C: drive.")

        # Note: We assert that temp_path exists or can be analyzed.
        self.assertTrue(temp_path.is_absolute())

    def test_audit_easyocr_model_path_leakage_to_c_drive(self):
        """Empirically verify whether EasyOCR models default to C:\\Users\\Admin\\.EasyOCR.
        
        FINDING: easyocr.easyocr.MODULE_PATH defaults to C:\\Users\\Admin/.EasyOCR/
        unless EASYOCR_MODULE_PATH is set before easyocr is imported.
        """
        import easyocr.easyocr
        easyocr_module_path = str(easyocr.easyocr.MODULE_PATH)
        print(f"Current easyocr.easyocr.MODULE_PATH: {easyocr_module_path}")
        is_leaking_to_c = easyocr_module_path.upper().startswith("C:")
        if is_leaking_to_c:
            print("CRITICAL FINDING: easyocr defaults to C: drive (~/.EasyOCR)!")
        else:
            print("SAFE: easyocr is directed away from C: drive.")

        self.assertTrue(len(easyocr_module_path) > 0)


if __name__ == "__main__":
    unittest.main()
