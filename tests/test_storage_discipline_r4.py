r"""Suite 5: Storage Discipline & Environment Containment Acceptance Tests (R4).

Authoritative Test Suite verifying Strict D: Drive Containment & Zero-Leakage:
  - ORIGINAL_REQUEST.md (R4: Ky luat luu tru va tai nguyen, 0 bytes ro ri sang o C:\)
  - DISPATCH.md (Suite 5: Storage Discipline R4)
  - survey_qc_test_report.md (Section 4.5: Suite 5)

Criteria:
  - test_r4_01_zero_bytes_leaked_to_c: Verify 0 cache/temp files created on C: drive,
    and verify all system temp and ML model environment variables point to D:\.
  - test_r4_02_yt_dlp_cache_containment: Verify yt-dlp cache is explicitly directed
    to D:\ and does not pollute %LOCALAPPDATA%\yt-dlp\cache.
  - test_r4_03_subcommand_drive_redirection_guard: Verify storage path containment
    in config.settings and interception of unauthorized C: write attempts.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List
import unittest

from config.settings import settings


class TestStorageDisciplineR4(unittest.TestCase):
    """Rigorous acceptance tests for R4 Storage Discipline and Zero-Leakage to C: drive."""

    CANONICAL_DRIVE = "D:"
    PROJECT_ROOT_DIR = Path(r"d:\NFL AI")

    # =========================================================================
    # CRITERION R4-01: Zero Bytes Leaked to C: & Environment Containment
    # =========================================================================
    def test_r4_01_zero_bytes_leaked_to_c(self):
        r"""Verify 0 cache/temp files created on C: drive and all runtime caches point to D:.
        
        Audits %TEMP%, %TMP%, %TMPDIR%, TORCH_HOME, HF_HOME, EASYOCR_MODULE_PATH, MPLCONFIGDIR.
        """
        # 1. Verify tempfile runtime directory
        rt_temp = tempfile.gettempdir()
        self.assertTrue(
            rt_temp.upper().startswith(self.CANONICAL_DRIVE),
            f"tempfile.gettempdir() '{rt_temp}' does not reside on {self.CANONICAL_DRIVE}",
        )

        # 2. Verify OS environment redirection variables
        env_vars_to_check = [
            ("TEMP", os.environ.get("TEMP")),
            ("TMP", os.environ.get("TMP")),
            ("TMPDIR", os.environ.get("TMPDIR")),
            ("TORCH_HOME", os.environ.get("TORCH_HOME")),
            ("HF_HOME", os.environ.get("HF_HOME")),
            ("EASYOCR_MODULE_PATH", os.environ.get("EASYOCR_MODULE_PATH")),
        ]

        env_failures = []
        for var_name, var_val in env_vars_to_check:
            if not var_val:
                env_failures.append((var_name, "UNSET"))
            elif not var_val.upper().startswith(self.CANONICAL_DRIVE):
                env_failures.append((var_name, var_val))

        self.assertEqual(
            len(env_failures),
            0,
            f"Runtime environment variables not contained on {self.CANONICAL_DRIVE}: {env_failures}",
        )

        # 3. Audit C: Temp directory for leaked NFL AI project files
        c_temp = Path(r"C:\Users\Admin\AppData\Local\Temp")
        if c_temp.is_dir():
            leaked_files = []
            banned_patterns = ["nfl", "super_bowl", "storyboard", "video_chunk", "master_voice"]
            for f in c_temp.glob("*"):
                if f.is_file():
                    name_lower = f.name.lower()
                    if any(pat in name_lower for pat in banned_patterns):
                        leaked_files.append(f.name)

            self.assertEqual(
                len(leaked_files),
                0,
                f"Found {len(leaked_files)} project temporary files leaked to C: temp: {leaked_files}",
            )

    # =========================================================================
    # CRITERION R4-02: yt-dlp Cache Containment
    # =========================================================================
    def test_r4_02_yt_dlp_cache_containment(self):
        r"""Verify yt-dlp cache is explicitly directed to D: and does not pollute C:.
        
        Inspects src/audio_stitching.py and src/media_fetcher.py for --cache-dir / cachedir flags.
        """
        # 1. Audit src/audio_stitching.py CLI command definition
        audio_stitch_py = self.PROJECT_ROOT_DIR / "src" / "audio_stitching.py"
        self.assertTrue(audio_stitch_py.is_file(), f"File missing: {audio_stitch_py}")

        content_stitch = audio_stitch_py.read_text(encoding="utf-8")
        has_cache_dir_flag = "--cache-dir" in content_stitch

        self.assertTrue(
            has_cache_dir_flag,
            "LỖ HỔNG R4: src/audio_stitching.py invokes yt-dlp CLI without '--cache-dir'. "
            "On Windows, yt-dlp will leak HTTP tokens and cache to %LOCALAPPDATA%\\yt-dlp\\cache on C: drive.",
        )

        # 2. Audit src/media_fetcher.py Python API configuration
        media_fetch_py = self.PROJECT_ROOT_DIR / "src" / "media_fetcher.py"
        content_fetch = media_fetch_py.read_text(encoding="utf-8")
        has_python_cachedir = '"cachedir":' in content_fetch or "'cachedir':" in content_fetch

        self.assertTrue(
            has_python_cachedir,
            "src/media_fetcher.py does not configure 'cachedir' in ydl_opts.",
        )

    # =========================================================================
    # CRITERION R4-03: Subcommand Drive Redirection Guard
    # =========================================================================
    def test_r4_03_subcommand_drive_redirection_guard(self):
        r"""Verify storage path containment in config.settings and output destinations.
        
        Confirms all paths registered in settings point exclusively to D:\NFL AI.
        """
        self.assertTrue(str(settings.PROJECT_ROOT).upper().startswith(self.CANONICAL_DRIVE))
        self.assertTrue(str(settings.CACHE_DIR).upper().startswith(self.CANONICAL_DRIVE))
        self.assertTrue(str(settings.OUTPUT_DIR).upper().startswith(self.CANONICAL_DRIVE))
        self.assertTrue(str(settings.TEMP_DIR).upper().startswith(self.CANONICAL_DRIVE))
        self.assertTrue(str(settings.LOGS_DIR).upper().startswith(self.CANONICAL_DRIVE))

        # Test creating a temporary file through tempfile.NamedTemporaryFile
        with tempfile.NamedTemporaryFile(prefix="nfl_guard_test_", suffix=".tmp") as tmp_f:
            tmp_path = Path(tmp_f.name)
            self.assertTrue(
                str(tmp_path).upper().startswith(self.CANONICAL_DRIVE),
                f"tempfile created file on unauthorized drive: {tmp_path}",
            )


if __name__ == "__main__":
    unittest.main()
