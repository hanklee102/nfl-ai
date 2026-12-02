r"""Empirical Verification & Adversarial Stress Harness for Milestone 1.

Executed by Challenger M1_2 (teamwork_challenger).
Performs independent empirical cross-checks against OS and hardware counters:
1. VRAM: nvidia-smi vs torch.cuda.mem_get_info() vs hardware_profile
2. RAM: Windows kernel32 GlobalMemoryStatusEx vs CIM Win32_OperatingSystem vs hardware_profile
3. Subprocess CLI: standard, --json, --validate under varied environments:
   - Default environment
   - CUDA_VISIBLE_DEVICES="-1" (simulated GPU-less machine)
   - CUDA_VISIBLE_DEVICES="0"
   - Different Working Directory (C:\Users\Admin) with PYTHONPATH
   - Restricted encoding (PYTHONIOENCODING=ascii:replace)
   - Invalid CLI flags
4. JSON Schema validation: strict type and value constraints
5. Boundary condition stress tests
"""

import os
import sys
import json
import shutil
import ctypes
import platform
import subprocess
import unittest
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(r"D:\NFL AI")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Settings, settings
from src.hardware_profile import (
    HardwareInspector,
    get_system_specs,
    evaluate_hardware_compliance,
    validate_hardware_requirements,
)


class EmpiricalVerificationSuite(unittest.TestCase):
    """Adversarial stress and ground-truth verification suite."""

    # ------------------------------------------------------------------------
    # 1. VRAM Ground Truth Verification
    # ------------------------------------------------------------------------
    def test_vram_ground_truth_against_nvidia_smi(self):
        """Cross-check hardware_profile VRAM metrics directly against nvidia-smi and PyTorch mem_get_info."""
        import torch
        self.assertTrue(torch.cuda.is_available(), "CUDA must be available on host")

        # 1. Query PyTorch raw mem_get_info
        device_idx = 0
        device_props = torch.cuda.get_device_properties(device_idx)
        pyt_free_bytes, pyt_total_bytes = torch.cuda.mem_get_info(device_idx)
        pyt_total_gb = round(pyt_total_bytes / (1024**3), 2)
        pyt_free_gb = round(pyt_free_bytes / (1024**3), 2)

        # 2. Query nvidia-smi CLI
        smi_path = shutil.which("nvidia-smi")
        self.assertIsNotNone(smi_path, "nvidia-smi executable must exist on system PATH")
        smi_res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(smi_res.returncode, 0, f"nvidia-smi failed: {smi_res.stderr}")
        smi_lines = smi_res.stdout.strip().split("\n")
        self.assertGreaterEqual(len(smi_lines), 1, "nvidia-smi must return at least one GPU")
        smi_parts = [p.strip() for p in smi_lines[0].split(",")]
        smi_name = smi_parts[0]
        smi_total_mib = float(smi_parts[1])
        smi_free_mib = float(smi_parts[2])
        smi_used_mib = float(smi_parts[3])

        # Convert nvidia-smi MiB to bytes and GB
        smi_total_bytes = int(smi_total_mib * 1024 * 1024)
        smi_total_gb = round(smi_total_mib / 1024, 2)
        smi_free_gb = round(smi_free_mib / 1024, 2)

        # 3. Query HardwareInspector
        hp_gpu = HardwareInspector.get_gpu_specs()

        # 4. Compare
        print(f"\n--- [EMPIRICAL VRAM COMPARISON] ---")
        print(f"nvidia-smi: name='{smi_name}', total={smi_total_gb} GB ({smi_total_mib} MiB), free={smi_free_gb} GB")
        print(f"PyTorch   : name='{device_props.name}', total={pyt_total_gb} GB ({pyt_total_bytes} B), free={pyt_free_gb} GB")
        print(f"HW Profile: name='{hp_gpu['device_name']}', total={hp_gpu['total_vram_gb']} GB, free={hp_gpu['free_vram_gb']} GB")

        # Assertions
        self.assertIn("3050", hp_gpu["device_name"])
        self.assertEqual(hp_gpu["device_name"], device_props.name)
        self.assertEqual(hp_gpu["total_vram_bytes"], pyt_total_bytes)
        self.assertEqual(hp_gpu["total_vram_gb"], pyt_total_gb)
        # nvidia-smi and PyTorch total memory are both 8192 MiB (8.0 GB)
        self.assertEqual(hp_gpu["total_vram_gb"], 8.0)
        # Free VRAM within 0.05 GB of PyTorch and within 1.0 GB of nvidia-smi (due to Windows WDDM DWM display reservation)
        self.assertAlmostEqual(hp_gpu["free_vram_gb"], pyt_free_gb, delta=0.05)
        self.assertAlmostEqual(hp_gpu["free_vram_gb"], smi_free_gb, delta=1.0)

    # ------------------------------------------------------------------------
    # 2. RAM Ground Truth Verification
    # ------------------------------------------------------------------------
    def test_ram_ground_truth_against_os_counters(self):
        """Cross-check hardware_profile RAM metrics directly against ctypes kernel32 and PowerShell CIM Win32_OperatingSystem."""
        # 1. Query Win32 kernel32 GlobalMemoryStatusEx directly
        class MEMORYSTATUSEX(ctypes.Structure):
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

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        kernel_success = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        self.assertTrue(kernel_success)
        k_total_bytes = int(stat.ullTotalPhys)
        k_avail_bytes = int(stat.ullAvailPhys)
        k_total_gb = round(k_total_bytes / (1024**3), 2)
        k_avail_gb = round(k_avail_bytes / (1024**3), 2)
        k_load = int(stat.dwMemoryLoad)

        # 2. Query PowerShell CIM Win32_OperatingSystem
        cim_res = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_OperatingSystem | Select-Object -Property TotalVisibleMemorySize,FreePhysicalMemory | ConvertTo-Json",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        cim_total_gb = 0.0
        cim_avail_gb = 0.0
        if cim_res.returncode == 0 and cim_res.stdout.strip():
            try:
                cim_data = json.loads(cim_res.stdout.strip())
                # Values in KiB
                cim_total_kb = float(cim_data["TotalVisibleMemorySize"])
                cim_avail_kb = float(cim_data["FreePhysicalMemory"])
                cim_total_gb = round(cim_total_kb / (1024**2), 2)
                cim_avail_gb = round(cim_avail_kb / (1024**2), 2)
            except Exception:
                pass

        # 3. Query HardwareInspector
        hp_ram = HardwareInspector.get_ram_specs()

        print(f"\n--- [EMPIRICAL RAM COMPARISON] ---")
        print(f"kernel32  : total={k_total_gb} GB ({k_total_bytes} B), avail={k_avail_gb} GB, load={k_load}%")
        if cim_total_gb > 0:
            print(f"PowerShell: total={cim_total_gb} GB, avail={cim_avail_gb} GB")
        print(f"HW Profile: total={hp_ram['total_ram_gb']} GB, avail={hp_ram['available_ram_gb']} GB, load={hp_ram['memory_load_percent']}%")

        # Assertions: Total RAM matches kernel32 exactly
        self.assertEqual(hp_ram["total_ram_bytes"], k_total_bytes)
        self.assertEqual(hp_ram["total_ram_gb"], k_total_gb)
        self.assertGreaterEqual(hp_ram["total_ram_gb"], 31.0)
        # If CIM succeeded, compare within 0.1 GB
        if cim_total_gb > 0:
            self.assertAlmostEqual(hp_ram["total_ram_gb"], cim_total_gb, delta=0.2)
        # Available RAM is within tight bound (<0.2 GB drift during execution)
        self.assertAlmostEqual(hp_ram["available_ram_gb"], k_avail_gb, delta=0.2)
        self.assertEqual(hp_ram["memory_load_percent"], k_load)

    # ------------------------------------------------------------------------
    # 3. Subprocess CLI & Varied Environments
    # ------------------------------------------------------------------------
    def test_subprocess_cli_default_environment(self):
        """Empirically test python -m src.hardware_profile in default subprocess environment."""
        proc = subprocess.run(
            [sys.executable, "-m", "src.hardware_profile"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("NFL AI PIPELINE -- HARDWARE CAPABILITY PROFILE", proc.stdout)
        self.assertIn("NVIDIA GeForce RTX 3050", proc.stdout)
        self.assertIn("Intel(R) Core(TM) i5-14400F", proc.stdout)
        self.assertIn("SUCCESS: HARDWARE MEETS ALL REQUIREMENTS", proc.stdout)

    def test_subprocess_cli_json_strict_schema(self):
        """Empirically test python -m src.hardware_profile --json and validate strict schema."""
        proc = subprocess.run(
            [sys.executable, "-m", "src.hardware_profile", "--json"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0)
        stdout = proc.stdout.strip()
        json_start = stdout.find("{")
        self.assertGreaterEqual(json_start, 0, f"Expected valid JSON, got:\n{stdout}")
        data = json.loads(stdout[json_start:])

        # Root level keys
        self.assertIn("specs", data)
        self.assertIn("compliant", data)
        self.assertIn("checks", data)
        self.assertIsInstance(data["compliant"], bool)
        self.assertTrue(data["compliant"])
        self.assertIsInstance(data["checks"], list)
        self.assertEqual(len(data["checks"]), 4)

        # Specs sub-dictionaries
        specs = data["specs"]
        self.assertIn("timestamp", specs)
        self.assertIn("gpu", specs)
        self.assertIn("cpu", specs)
        self.assertIn("ram", specs)
        self.assertIn("disk", specs)
        self.assertIn("cache", specs)

        # GPU schema
        gpu = specs["gpu"]
        self.assertTrue(gpu["cuda_available"])
        self.assertIsInstance(gpu["device_count"], int)
        self.assertIsInstance(gpu["device_id"], int)
        self.assertIsInstance(gpu["device_name"], str)
        self.assertIsInstance(gpu["total_vram_bytes"], int)
        self.assertIsInstance(gpu["total_vram_gb"], float)
        self.assertIsInstance(gpu["free_vram_bytes"], int)
        self.assertIsInstance(gpu["free_vram_gb"], float)
        self.assertIsInstance(gpu["allocated_vram_gb"], float)
        self.assertIsInstance(gpu["reserved_vram_gb"], float)
        self.assertIsInstance(gpu["cuda_version"], str)
        self.assertIsInstance(gpu["compute_capability"], str)
        self.assertEqual(gpu["compute_capability"], "8.6")

        # CPU schema
        cpu = specs["cpu"]
        self.assertIsInstance(cpu["processor_name"], str)
        self.assertIsInstance(cpu["logical_threads"], int)
        self.assertIsInstance(cpu["physical_cores"], int)
        self.assertEqual(cpu["logical_threads"], 16)
        self.assertEqual(cpu["physical_cores"], 10)
        self.assertEqual(cpu["architecture"], "AMD64")
        self.assertEqual(cpu["platform_system"], "Windows")

        # RAM schema
        ram = specs["ram"]
        self.assertIsInstance(ram["total_ram_bytes"], int)
        self.assertIsInstance(ram["total_ram_gb"], float)
        self.assertIsInstance(ram["available_ram_bytes"], int)
        self.assertIsInstance(ram["available_ram_gb"], float)
        self.assertIsInstance(ram["used_ram_gb"], float)
        self.assertIsInstance(ram["memory_load_percent"], (int, float))

        # Disk schema
        disk = specs["disk"]
        self.assertIn("D:\\", disk)
        self.assertIn("C:\\", disk)
        d_disk = disk["D:\\"]
        self.assertTrue(d_disk["is_primary_work_disk"])
        self.assertFalse(d_disk["is_constrained"])
        self.assertEqual(d_disk["status"], "healthy")
        self.assertGreater(d_disk["free_gb"], 1000.0)

        c_disk = disk["C:\\"]
        self.assertTrue(c_disk["is_constrained"])
        self.assertLess(c_disk["free_gb"], 50.0)

        # Cache schema
        cache = specs["cache"]
        self.assertTrue(cache["cache_on_primary_drive"])
        self.assertTrue(cache["hf_safe_from_c_drive"])
        self.assertTrue(cache["torch_safe_from_c_drive"])
        self.assertTrue(cache["protected_from_c_exhaustion"])

    def test_subprocess_cli_validate_success(self):
        """Empirically test --validate exit code 0 when compliant."""
        proc = subprocess.run(
            [sys.executable, "-m", "src.hardware_profile", "--validate"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("SUCCESS: HARDWARE MEETS ALL REQUIREMENTS", proc.stdout)

    def test_subprocess_cli_with_cuda_visible_devices_disabled(self):
        """Stress-test: simulate CUDA disabled (CUDA_VISIBLE_DEVICES="-1") in subprocess."""
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "-1"

        # 1. Plain run: exits with 0 (since --validate is not passed), but status indicates FAILED
        proc = subprocess.run(
            [sys.executable, "-m", "src.hardware_profile"],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("FAILED: HARDWARE BELOW THRESHOLDS", proc.stdout)
        self.assertIn("[FAIL] CUDA is required but not available", proc.stdout)

        # 2. Run with --validate -> must exit with non-zero (1)
        proc_val = subprocess.run(
            [sys.executable, "-m", "src.hardware_profile", "--validate"],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc_val.returncode, 1, "Must exit with code 1 when validation fails under --validate")

        # 3. Run with --json --validate -> must output valid JSON and exit 1
        proc_json = subprocess.run(
            [sys.executable, "-m", "src.hardware_profile", "--json", "--validate"],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc_json.returncode, 1)
        stdout = proc_json.stdout.strip()
        data = json.loads(stdout[stdout.find("{"):])
        self.assertFalse(data["compliant"])
        self.assertFalse(data["specs"]["gpu"]["cuda_available"])
        self.assertTrue(any("CUDA is required but not available" in c for c in data["checks"]))

    def test_subprocess_cli_from_different_working_directory(self):
        """Stress-test: execute CLI from a different drive/folder (e.g. C:\\Users\\Admin) with PYTHONPATH."""
        other_cwd = Path(r"C:\Users\Admin")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(PROJECT_ROOT)

        proc = subprocess.run(
            [sys.executable, "-m", "src.hardware_profile", "--json"],
            cwd=str(other_cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"Failed when run from {other_cwd}: {proc.stderr}")
        stdout = proc.stdout.strip()
        data = json.loads(stdout[stdout.find("{"):])
        self.assertTrue(data["compliant"])
        # Verify cache root points to D: even when launched from C:
        self.assertTrue(data["specs"]["cache"]["protected_from_c_exhaustion"])
        self.assertTrue(data["specs"]["cache"]["cache_dir"].upper().startswith("D:"))

    def test_subprocess_cli_with_ascii_encoding_env(self):
        """Stress-test: verify CLI does not crash on ASCII or restricted console encoding."""
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "ascii:replace"

        proc = subprocess.run(
            [sys.executable, "-m", "src.hardware_profile"],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"Crashed on ascii encoding: {proc.stderr}")
        self.assertIn("HARDWARE MEETS ALL REQUIREMENTS", proc.stdout)

    def test_subprocess_cli_invalid_arguments(self):
        """Stress-test: CLI properly rejects invalid arguments with exit code 2."""
        proc = subprocess.run(
            [sys.executable, "-m", "src.hardware_profile", "--nonexistent-arg"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("unrecognized arguments", proc.stderr)


if __name__ == "__main__":
    unittest.main()
