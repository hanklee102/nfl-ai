"""Hardware capability inspection and validation for the NFL AI Pipeline.

Inspects GPU (NVIDIA RTX 3050 8GB), CUDA status, VRAM availability,
CPU topology (Intel i5-14400F 10C/16T), system RAM (32GB), and disk storage (D: vs C:).
Guarantees hardware guardrails to prevent CUDA OOM and disk saturation on C:.
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from config.settings import settings


class HardwareInspector:
    """Hardware detection engine querying GPU, CPU, RAM, and Disk storage."""

    @staticmethod
    def get_gpu_specs() -> Dict[str, Any]:
        """Inspect GPU, CUDA availability, compute capability, and VRAM memory bounds."""
        try:
            import torch
            cuda_available = torch.cuda.is_available()
            if not cuda_available:
                return {
                    "cuda_available": False,
                    "device_count": 0,
                    "device_name": "None",
                    "total_vram_gb": 0.0,
                    "free_vram_gb": 0.0,
                    "allocated_vram_gb": 0.0,
                    "reserved_vram_gb": 0.0,
                    "cuda_version": None,
                    "compute_capability": None,
                    "error": "CUDA is not available in PyTorch runtime",
                }

            device_idx = 0
            device_name = torch.cuda.get_device_name(device_idx)
            device_props = torch.cuda.get_device_properties(device_idx)
            total_vram_bytes = device_props.total_memory
            total_vram_gb = round(total_vram_bytes / (1024**3), 2)

            free_vram_bytes, _ = torch.cuda.mem_get_info(device_idx)
            free_vram_gb = round(free_vram_bytes / (1024**3), 2)

            allocated_bytes = torch.cuda.memory_allocated(device_idx)
            allocated_vram_gb = round(allocated_bytes / (1024**3), 2)

            reserved_bytes = torch.cuda.memory_reserved(device_idx)
            reserved_vram_gb = round(reserved_bytes / (1024**3), 2)

            return {
                "cuda_available": True,
                "device_count": torch.cuda.device_count(),
                "device_id": device_idx,
                "device_name": device_name,
                "total_vram_bytes": total_vram_bytes,
                "total_vram_gb": total_vram_gb,
                "free_vram_bytes": free_vram_bytes,
                "free_vram_gb": free_vram_gb,
                "allocated_vram_gb": allocated_vram_gb,
                "reserved_vram_gb": reserved_vram_gb,
                "cuda_version": torch.version.cuda,
                "compute_capability": f"{device_props.major}.{device_props.minor}",
                "multi_processor_count": getattr(device_props, "multi_processor_count", None),
            }
        except Exception as exc:
            return {
                "cuda_available": False,
                "device_count": 0,
                "device_name": "Unknown",
                "total_vram_gb": 0.0,
                "free_vram_gb": 0.0,
                "allocated_vram_gb": 0.0,
                "reserved_vram_gb": 0.0,
                "cuda_version": None,
                "compute_capability": None,
                "error": str(exc),
            }

    @staticmethod
    def get_cpu_specs() -> Dict[str, Any]:
        """Inspect CPU processor model, physical core count, and logical thread count."""
        processor_name = platform.processor() or "Unknown"
        logical_threads = os.cpu_count() or 1
        physical_cores = logical_threads

        # On Windows, try querying the exact processor brand string from Windows Registry
        if platform.system() == "Windows":
            try:
                import winreg
                key = winreg.OpenKey(
                    winreg.HKEY_LOCAL_MACHINE,
                    r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                )
                reg_name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if reg_name and str(reg_name).strip():
                    processor_name = str(reg_name).strip()
            except Exception:
                pass

            # Try retrieving physical cores via PowerShell CimInstance
            try:
                res = subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-Command",
                        "Get-CimInstance Win32_Processor | Select-Object -ExpandProperty NumberOfCores",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                )
                if res.returncode == 0 and res.stdout.strip().isdigit():
                    physical_cores = int(res.stdout.strip())
            except Exception:
                pass

        return {
            "processor_name": processor_name,
            "logical_threads": logical_threads,
            "physical_cores": physical_cores,
            "architecture": platform.machine(),
            "platform_system": platform.system(),
            "platform_release": platform.release(),
        }

    @staticmethod
    def get_ram_specs() -> Dict[str, Any]:
        """Inspect physical and available system RAM."""
        # Use Windows kernel32 GlobalMemoryStatusEx for zero-dependency precision
        if platform.system() == "Windows":
            try:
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
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                    total_bytes = int(stat.ullTotalPhys)
                    avail_bytes = int(stat.ullAvailPhys)
                    used_bytes = total_bytes - avail_bytes
                    return {
                        "total_ram_bytes": total_bytes,
                        "total_ram_gb": round(total_bytes / (1024**3), 2),
                        "available_ram_bytes": avail_bytes,
                        "available_ram_gb": round(avail_bytes / (1024**3), 2),
                        "used_ram_gb": round(used_bytes / (1024**3), 2),
                        "memory_load_percent": int(stat.dwMemoryLoad),
                    }
            except Exception:
                pass

        # Fallback to psutil if available or generic sysconf
        try:
            import psutil
            mem = psutil.virtual_memory()
            return {
                "total_ram_bytes": mem.total,
                "total_ram_gb": round(mem.total / (1024**3), 2),
                "available_ram_bytes": mem.available,
                "available_ram_gb": round(mem.available / (1024**3), 2),
                "used_ram_gb": round(mem.used / (1024**3), 2),
                "memory_load_percent": mem.percent,
            }
        except ImportError:
            pass

        return {
            "total_ram_bytes": 0,
            "total_ram_gb": 0.0,
            "available_ram_bytes": 0,
            "available_ram_gb": 0.0,
            "used_ram_gb": 0.0,
            "memory_load_percent": 0,
        }

    @staticmethod
    def get_disk_specs(drives: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
        """Inspect disk drive usage and free capacity on primary and constrained drives."""
        if drives is None:
            if platform.system() == "Windows":
                drives = ["D:\\", "C:\\"]
            else:
                drives = [str(settings.CACHE_DIR), "/"]

        results: Dict[str, Dict[str, Any]] = {}
        for drive in drives:
            try:
                usage = shutil.disk_usage(drive)
                total_gb = round(usage.total / (1024**3), 2)
                used_gb = round(usage.used / (1024**3), 2)
                free_gb = round(usage.free / (1024**3), 2)
                pct_free = round((usage.free / usage.total) * 100, 1) if usage.total > 0 else 0.0

                is_primary = (drive.upper().startswith("D:") or drive == str(settings.CACHE_DIR))
                is_constrained = (drive.upper().startswith("C:") or (not is_primary and free_gb < 50.0))

                results[drive] = {
                    "drive": drive,
                    "total_bytes": usage.total,
                    "total_gb": total_gb,
                    "used_gb": used_gb,
                    "free_gb": free_gb,
                    "percent_free": pct_free,
                    "is_primary_work_disk": is_primary,
                    "is_constrained": is_constrained,
                    "status": "healthy" if free_gb >= 50.0 else ("warning_low_disk" if free_gb < 40.0 else "adequate"),
                }
            except Exception as exc:
                results[drive] = {
                    "drive": drive,
                    "error": str(exc),
                    "total_gb": 0.0,
                    "free_gb": 0.0,
                    "status": "inaccessible",
                }
        return results

    @staticmethod
    def get_cache_specs() -> Dict[str, Any]:
        """Verify that cache, HuggingFace, PyTorch, EasyOCR, and temp directories are redirected away from C:."""
        cache_dir_str = str(settings.CACHE_DIR)
        hf_home = os.environ.get("HF_HOME", "")
        torch_home = os.environ.get("TORCH_HOME", "")
        temp_dir = tempfile.gettempdir()
        easyocr_dir = os.environ.get("EASYOCR_MODULE_PATH", "")

        is_windows = platform.system() == "Windows"
        if is_windows:
            is_on_d = cache_dir_str.upper().startswith("D:")
            hf_safe = hf_home.upper().startswith("D:")
            torch_safe = torch_home.upper().startswith("D:")
            temp_safe = temp_dir.upper().startswith("D:")
            easyocr_safe = easyocr_dir.upper().startswith("D:")
        else:
            is_on_d = not cache_dir_str.upper().startswith("C:")
            hf_safe = bool(hf_home) and not hf_home.upper().startswith("C:")
            torch_safe = bool(torch_home) and not torch_home.upper().startswith("C:")
            temp_safe = not temp_dir.upper().startswith("C:")
            easyocr_safe = bool(easyocr_dir) and not easyocr_dir.upper().startswith("C:")

        protected = is_on_d and hf_safe and torch_safe and temp_safe and easyocr_safe

        return {
            "cache_dir": cache_dir_str,
            "hf_home": hf_home,
            "torch_home": torch_home,
            "temp_dir": temp_dir,
            "easyocr_dir": easyocr_dir,
            "easyocr_module_path": easyocr_dir,
            "cache_on_primary_drive": is_on_d,
            "hf_safe_from_c_drive": hf_safe,
            "torch_safe_from_c_drive": torch_safe,
            "temp_safe_from_c_drive": temp_safe,
            "easyocr_safe_from_c_drive": easyocr_safe,
            "protected_from_c_exhaustion": protected,
        }


def get_system_specs() -> Dict[str, Any]:
    """Retrieve complete hardware specifications for GPU, CPU, RAM, Disk, and Cache."""
    gpu = HardwareInspector.get_gpu_specs()
    cpu = HardwareInspector.get_cpu_specs()
    ram = HardwareInspector.get_ram_specs()
    disk = HardwareInspector.get_disk_specs()
    cache = HardwareInspector.get_cache_specs()

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu,
        "cpu": cpu,
        "ram": ram,
        "disk": disk,
        "cache": cache,
    }


def evaluate_hardware_compliance(
    min_vram_gb: Optional[float] = None,
    min_ram_gb: Optional[float] = None,
    min_disk_d_free_gb: Optional[float] = None,
    require_cuda: bool = True,
) -> Tuple[bool, List[str]]:
    """Detailed compliance evaluation returning (is_compliant, checklist_messages)."""
    min_vram = min_vram_gb if min_vram_gb is not None else settings.hardware.min_gpu_vram_gb
    min_ram = min_ram_gb if min_ram_gb is not None else settings.hardware.min_system_ram_gb
    min_disk = min_disk_d_free_gb if min_disk_d_free_gb is not None else settings.hardware.min_disk_free_gb

    specs = get_system_specs()
    checks: List[str] = []
    compliant = True

    # Check 1: GPU & CUDA
    gpu = specs["gpu"]
    if require_cuda:
        if not gpu.get("cuda_available"):
            compliant = False
            checks.append(f"[FAIL] CUDA is required but not available: {gpu.get('error', 'No CUDA GPU')}")
        elif gpu.get("total_vram_gb", 0.0) < min_vram:
            compliant = False
            checks.append(f"[FAIL] Total VRAM {gpu.get('total_vram_gb', 0.0)} GB is below requirement of {min_vram} GB")
        else:
            checks.append(
                f"[PASS] GPU: {gpu.get('device_name')} with {gpu.get('total_vram_gb')} GB VRAM "
                f"({gpu.get('free_vram_gb')} GB free) meets threshold of {min_vram} GB"
            )
    else:
        checks.append("[INFO] CUDA check skipped by request")

    # Check 2: System RAM
    ram = specs["ram"]
    total_ram = ram.get("total_ram_gb", 0.0)
    if total_ram < min_ram:
        compliant = False
        checks.append(f"[FAIL] System RAM {total_ram} GB is below minimum required {min_ram} GB")
    else:
        checks.append(
            f"[PASS] System RAM: {total_ram} GB physical ({ram.get('available_ram_gb')} GB available) "
            f"meets requirement of {min_ram} GB"
        )

    # Check 3: Disk Space on Primary Work Drive
    disk = specs["disk"]
    primary_drive_key = "D:\\" if "D:\\" in disk else next((k for k in disk if disk[k].get("is_primary_work_disk")), None)
    if primary_drive_key and primary_drive_key in disk:
        d_info = disk[primary_drive_key]
        free_gb = d_info.get("free_gb", 0.0)
        if free_gb < min_disk:
            compliant = False
            checks.append(f"[FAIL] Primary work disk {primary_drive_key} free space ({free_gb} GB) is below {min_disk} GB")
        else:
            checks.append(f"[PASS] Primary work disk {primary_drive_key} has {free_gb} GB free (threshold: {min_disk} GB)")
    else:
        compliant = False
        checks.append("[FAIL] Primary work disk could not be located in disk specifications")

    # Check 4: Cache Protection against C: drive saturation
    cache = specs["cache"]
    if not cache.get("protected_from_c_exhaustion"):
        compliant = False
        easyocr_val = cache.get("easyocr_dir") or cache.get("easyocr_module_path")
        checks.append(
            f"[FAIL] Cache redirection compromised: cache_dir={cache.get('cache_dir')}, "
            f"HF_HOME={cache.get('hf_home')}, TORCH_HOME={cache.get('torch_home')}, "
            f"TEMP={cache.get('temp_dir')}, EASYOCR_MODULE_PATH={easyocr_val}. "
            "Must be redirected to D: to avoid exhausting C: drive (only ~34GB free)!"
        )
    else:
        easyocr_val = cache.get("easyocr_dir") or cache.get("easyocr_module_path")
        checks.append(
            f"[PASS] Cache safely isolated to D: drive ({cache.get('cache_dir')}). "
            f"HF_HOME, TORCH_HOME, EasyOCR ({easyocr_val}), and tempfile ({cache.get('temp_dir')}) "
            "are guarded on D: drive."
        )

    return compliant, checks


def validate_hardware_requirements(
    min_vram_gb: Optional[float] = None,
    min_ram_gb: Optional[float] = None,
    min_disk_d_free_gb: Optional[float] = None,
    require_cuda: bool = True,
) -> bool:
    """Validate whether current host satisfies all pipeline requirements."""
    is_compliant, _ = evaluate_hardware_compliance(
        min_vram_gb=min_vram_gb,
        min_ram_gb=min_ram_gb,
        min_disk_d_free_gb=min_disk_d_free_gb,
        require_cuda=require_cuda,
    )
    return is_compliant


def main() -> int:
    """CLI entrypoint for running system hardware inspection."""
    parser = argparse.ArgumentParser(description="NFL AI Pipeline Hardware Profile & Validation CLI")
    parser.add_argument("--json", action="store_true", help="Output raw JSON format only")
    parser.add_argument("--validate", action="store_true", help="Exit with non-zero code if validation fails")
    args = parser.parse_args()

    specs = get_system_specs()
    is_compliant, checklist = evaluate_hardware_compliance()

    if args.json:
        payload = {
            "specs": specs,
            "compliant": is_compliant,
            "checks": checklist,
        }
        print(json.dumps(payload, indent=2))
        return 0 if (is_compliant or not args.validate) else 1

    print("=" * 72)
    print(" NFL AI PIPELINE -- HARDWARE CAPABILITY PROFILE")
    print("=" * 72)
    gpu = specs["gpu"]
    cpu = specs["cpu"]
    ram = specs["ram"]
    disk = specs["disk"]
    cache = specs["cache"]

    print(f" Timestamp       : {specs['timestamp']}")
    print(f" GPU Model       : {gpu.get('device_name')} (CUDA {gpu.get('cuda_version', 'N/A')})")
    print(f" VRAM Capacity   : {gpu.get('total_vram_gb')} GB total | {gpu.get('free_vram_gb')} GB free")
    print(f" CPU Processor   : {cpu.get('processor_name')}")
    print(f" CPU Topology    : {cpu.get('physical_cores')} Cores / {cpu.get('logical_threads')} Threads")
    print(f" Physical RAM    : {ram.get('total_ram_gb')} GB total | {ram.get('available_ram_gb')} GB available")
    for d, info in disk.items():
        print(f" Disk [{d:<6}]   : {info.get('total_gb')} GB total | {info.get('free_gb')} GB free ({info.get('status')})")
    print(f" Cache Root      : {cache.get('cache_dir')} (Protected from C: {cache.get('protected_from_c_exhaustion')})")
    print(f" Temp Directory  : {cache.get('temp_dir')} (Safe: {cache.get('temp_safe_from_c_drive')})")
    print(f" EasyOCR Model Dir: {cache.get('easyocr_dir')} (Safe: {cache.get('easyocr_safe_from_c_drive')})")
    print("-" * 72)
    print(" COMPLIANCE AUDIT:")
    for check in checklist:
        print(f"   {check}")
    print("=" * 72)

    status_str = "SUCCESS: HARDWARE MEETS ALL REQUIREMENTS" if is_compliant else "FAILED: HARDWARE BELOW THRESHOLDS"
    print(f" Status: {status_str}")
    print("=" * 72)

    return 0 if (is_compliant or not args.validate) else 1


if __name__ == "__main__":
    sys.exit(main())
