r"""Empirical Verification & Adversarial Challenge Harness for Milestone 2.

Author: challenger_m2_2 (teamwork_challenger)
Target: src.api_key_manager, tests.test_api_key_manager
Focus:
1. Real key loading and validation against C:\Users\Admin\Desktop\NBA AI\.env
2. CLI verification (--status, --json, --validate, --env) & JSON schema integrity
3. Edge cases:
   - Malformed .env inputs (spaces, quotes, empty values, UTF-8 BOM, comments)
   - Pool exhaustion and AllKeysExhaustedError diagnostics
   - Fallback to cooldown behavior
   - Exception typing & classification for Google API errors
   - Non-rate-limit exception immediate propagation (no unwanted retries)
4. High-concurrency round-robin thread safety stress test
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

# Ensure NFL AI root is on sys.path
PROJECT_ROOT = Path(r"D:\NFL AI")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings
from src.api_key_manager import (
    AllKeysExhaustedError,
    GoogleKeyPoolManager,
    RateLimitDetected,
    get_key_pool_manager,
    is_rate_limit_error,
    load_keys_from_env,
    mask_api_key,
    parse_keys_from_env_content,
    reset_key_pool_manager,
)


class TestM2ChallengerHarness(unittest.TestCase):
    """Empirical verification suite for M2 GoogleKeyPoolManager."""

    def setUp(self):
        reset_key_pool_manager()

    def tearDown(self):
        reset_key_pool_manager()

    # -------------------------------------------------------------------------
    # 1. Real Keys Empirical Verification
    # -------------------------------------------------------------------------
    def test_empirical_real_keys_from_nba_env(self):
        """Cross-check real keys from NBA AI .env against independent extraction."""
        nba_env = Path(r"C:\Users\Admin\Desktop\NBA AI\.env")
        self.assertTrue(nba_env.is_file(), f"Expected NBA AI .env at {nba_env}")

        # Independent extraction directly from raw text
        raw_text = nba_env.read_text(encoding="utf-8", errors="replace")
        extracted_keys: list[str] = []
        for line in raw_text.splitlines():
            line = line.strip()
            if line.startswith("GEMINI_API_KEYS="):
                val = line.split("=", 1)[1].strip()
                for part in val.split(","):
                    p = part.strip().strip('"').strip("'")
                    if p and p not in extracted_keys:
                        extracted_keys.append(p)

        self.assertGreaterEqual(
            len(extracted_keys), 11,
            f"Expected at least 11 keys in NBA AI .env, found {len(extracted_keys)}"
        )

        # Now test manager loading
        manager = GoogleKeyPoolManager(env_path=nba_env, target_keys_count=11)
        loaded_keys = manager.keys

        self.assertEqual(len(loaded_keys), 11, f"Manager must load exactly 11 keys, got {len(loaded_keys)}")
        self.assertEqual(manager.total_keys, 11)
        self.assertEqual(manager.active_keys_count, 11)
        self.assertEqual(manager.rate_limited_keys_count, 0)

        # Verify loaded keys match the first 11 independently extracted keys in exact order
        self.assertEqual(loaded_keys, extracted_keys[:11])

        # Verify every key has valid format
        for idx, k in enumerate(loaded_keys):
            self.assertTrue(k.startswith("AQ."), f"Key at index {idx} does not start with 'AQ.'")
            self.assertGreater(len(k), 30, f"Key at index {idx} appears truncated ({len(k)} chars)")
            self.assertNotIn(" ", k, f"Key at index {idx} contains whitespace")

        # Verify all 11 keys are strictly unique
        self.assertEqual(len(set(loaded_keys)), 11, "Keys must have zero duplicates")

    # -------------------------------------------------------------------------
    # 2. CLI Behavior & JSON Schema Verification
    # -------------------------------------------------------------------------
    def test_cli_status_output_contract(self):
        """Verify CLI --status produces expected human-readable table and zero exit code."""
        cmd = [sys.executable, "-m", "src.api_key_manager", "--status"]
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"CLI exited with non-zero code {proc.returncode}: {proc.stderr}")
        out = proc.stdout
        self.assertIn("NFL AI PIPELINE - GOOGLE GEMINI API KEY POOL STATUS", out)
        self.assertIn("Total Keys Loaded    : 11", out)
        self.assertIn("Active Ready Keys    : 11", out)
        self.assertIn("Rate-Limited (429)   : 0", out)
        self.assertIn("Estimated Pool RPM   : 165 RPM", out)
        for i in range(11):
            self.assertIn(f"\n{i:<4} | AQ.A...", out, f"Row for key index {i} missing from table")

    def test_cli_json_schema_conformance(self):
        """Verify CLI --json returns valid JSON matching strict schema specification."""
        cmd = [sys.executable, "-m", "src.api_key_manager", "--json"]
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"CLI exited with error: {proc.stderr}")
        data = json.loads(proc.stdout)

        # Top level schema
        self.assertIsInstance(data["total_keys"], int)
        self.assertEqual(data["total_keys"], 11)
        self.assertIsInstance(data["active_keys_count"], int)
        self.assertEqual(data["active_keys_count"], 11)
        self.assertIsInstance(data["rate_limited_keys_count"], int)
        self.assertEqual(data["rate_limited_keys_count"], 0)
        self.assertIsInstance(data["estimated_rpm"], int)
        self.assertEqual(data["estimated_rpm"], 165)

        # Key list schema
        self.assertIsInstance(data["keys"], list)
        self.assertEqual(len(data["keys"]), 11)
        for item in data["keys"]:
            self.assertIn("index", item)
            self.assertIn("key_masked", item)
            self.assertIn("status", item)
            self.assertIn("cooldown_remaining_sec", item)
            self.assertIn("calls", item)
            self.assertIn("successes", item)
            self.assertIn("rate_limits", item)

            self.assertIsInstance(item["index"], int)
            self.assertTrue(item["key_masked"].startswith("AQ.A..."))
            self.assertEqual(item["status"], "active")
            self.assertEqual(item["cooldown_remaining_sec"], 0.0)
            self.assertEqual(item["calls"], 0)
            self.assertEqual(item["successes"], 0)
            self.assertEqual(item["rate_limits"], 0)

        # Statistics schema
        stats = data["statistics"]
        self.assertEqual(stats["total_calls"], 0)
        self.assertEqual(stats["successes"], 0)
        self.assertEqual(stats["rate_limit_errors"], 0)

    def test_cli_validate_success_and_failure(self):
        """Verify --validate flag behaves correctly in pass and fail environments."""
        # Success run against real environment
        cmd_pass = [sys.executable, "-m", "src.api_key_manager", "--validate"]
        proc_pass = subprocess.run(
            cmd_pass,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc_pass.returncode, 0)
        self.assertIn("Total Keys Loaded    : 11", proc_pass.stdout)

        # Failure run against empty temporary env
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".env") as f:
            f.write("# empty env file\n")
            empty_env = f.name

        try:
            cmd_fail = [sys.executable, "-m", "src.api_key_manager", "--env", empty_env, "--validate"]
            proc_fail = subprocess.run(
                cmd_fail,
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc_fail.returncode, 1)
            self.assertIn("Production environment validation failed", proc_fail.stderr)
        finally:
            if os.path.exists(empty_env):
                os.remove(empty_env)

    # -------------------------------------------------------------------------
    # 3. Edge Cases & Robustness
    # -------------------------------------------------------------------------
    def test_malformed_env_parsing(self):
        """Test parsing .env files with edge conditions: quotes, spaces, BOM, comments, empty items."""
        # Resilient format: UTF-8 BOM, whole-quoted list, whitespace, duplicate, trailing comma
        resilient_content = (
            "\ufeff"  # UTF-8 BOM
            "# Header comment\n"
            "   \n"
            "# Whole-quoted comma-separated list with trailing comma and duplicate\n"
            'GEMINI_API_KEYS="key_alpha, key_beta, key_gamma, key_alpha,"\n'
            "GEMINI_API_KEY='key_delta'\n"
            "IRRELEVANT_VAR=something_else\n"
        )
        keys = parse_keys_from_env_content(resilient_content)
        self.assertEqual(keys, ["key_alpha", "key_beta", "key_gamma", "key_delta"])

    def test_edge_case_spaces_around_equal_and_individual_quotes(self):
        """Document empirical edge cases: spaces before '=' and individually quoted items."""
        # Edge case A: spaces before '=' are not recognized due to line.startswith('GEMINI_API_KEYS=')
        content_with_spaces = "GEMINI_API_KEYS = key1, key2\n"
        keys_a = parse_keys_from_env_content(content_with_spaces)
        self.assertEqual(keys_a, [], "Current implementation requires exact 'GEMINI_API_KEYS=' without leading spaces before '='")

        # Edge case B: individually quoted items in CSV preserve internal quotes
        content_with_quotes = 'GEMINI_API_KEYS="key1", "key2"\n'
        keys_b = parse_keys_from_env_content(content_with_quotes)
        self.assertEqual(keys_b, ['key1"', '"key2'], "Current implementation strips only outermost quotes of the full line")

    def test_empty_pool_raises_all_keys_exhausted(self):
        """Test GoogleKeyPoolManager with 0 keys raises AllKeysExhaustedError on retrieval."""
        manager = GoogleKeyPoolManager(keys=[])
        self.assertEqual(manager.total_keys, 0)
        self.assertEqual(manager.active_keys_count, 0)

        with self.assertRaises(AllKeysExhaustedError) as ctx:
            manager.get_active_key()
        self.assertIn("GoogleKeyPoolManager is empty", str(ctx.exception))

    def test_all_keys_exhausted_failover_diagnostics(self):
        """Test execute_with_failover raises AllKeysExhaustedError with retry attempt telemetry."""
        manager = GoogleKeyPoolManager(keys=["k1", "k2", "k3"])

        def failing_api(k: str):
            raise RuntimeError(f"HTTP 429 ResourceExhausted on key {k}")

        with self.assertRaises(AllKeysExhaustedError) as ctx:
            manager.execute_with_failover(
                failing_api,
                max_retries=3,
                backoff_seconds=10.0,
                retry_delay_seconds=0.001,
            )

        err_msg = str(ctx.exception)
        self.assertTrue("exhausted" in err_msg.lower() or "rate limiting" in err_msg.lower())
        self.assertEqual(manager.rate_limited_keys_count, 3)
        self.assertEqual(manager.active_keys_count, 0)

    def test_fallback_to_cooldown(self):
        """Test get_active_key(fallback_to_cooldown=True) selects key with earliest expiration."""
        manager = GoogleKeyPoolManager(keys=["key_long", "key_short", "key_medium"])
        now = time.time()
        # Mark all keys on cooldown with different durations
        manager.mark_rate_limited("key_long", backoff_seconds=100.0)
        manager.mark_rate_limited("key_short", backoff_seconds=10.0)
        manager.mark_rate_limited("key_medium", backoff_seconds=50.0)

        self.assertEqual(manager.rate_limited_keys_count, 3)
        self.assertEqual(manager.active_keys_count, 0)

        # Without fallback -> raises AllKeysExhaustedError
        with self.assertRaises(AllKeysExhaustedError):
            manager.get_active_key(fallback_to_cooldown=False)

        # With fallback -> returns key_short because it has min expiration timestamp
        earliest_key = manager.get_active_key(fallback_to_cooldown=True)
        self.assertEqual(earliest_key, "key_short")

    def test_exception_classification_comprehensive(self):
        """Test is_rate_limit_error against diverse standard, Google, and non-rate-limit exceptions."""
        # Class-name based
        class ResourceExhausted(Exception):
            pass

        class TooManyRequests(Exception):
            pass

        self.assertTrue(is_rate_limit_error(ResourceExhausted("Custom Google error")))
        self.assertTrue(is_rate_limit_error(TooManyRequests("Limit reached")))
        self.assertTrue(is_rate_limit_error(RateLimitDetected("Internal signal")))

        # Attribute-based (status_code / code)
        class CustomHttpError(Exception):
            def __init__(self, code):
                self.status_code = code

        class CustomApiError(Exception):
            def __init__(self, code):
                self.code = code

        self.assertTrue(is_rate_limit_error(CustomHttpError(429)))
        self.assertTrue(is_rate_limit_error(CustomHttpError("429")))
        self.assertTrue(is_rate_limit_error(CustomApiError(429)))

        # Substring-based
        self.assertTrue(is_rate_limit_error(RuntimeError("google.api_core.exceptions.ResourceExhausted: 429 Quota exceeded")))
        self.assertTrue(is_rate_limit_error(Exception("Rate limit reached for model gemini-1.5-pro")))
        self.assertTrue(is_rate_limit_error(Exception("RESOURCE_EXHAUSTED: Daily quota reached")))

        # Negative checks: non-rate-limit exceptions MUST return False
        self.assertFalse(is_rate_limit_error(ValueError("Invalid prompt")))
        self.assertFalse(is_rate_limit_error(TypeError("Expected str, got int")))
        self.assertFalse(is_rate_limit_error(KeyError("text")))
        self.assertFalse(is_rate_limit_error(CustomHttpError(401)))
        self.assertFalse(is_rate_limit_error(CustomHttpError(404)))
        self.assertFalse(is_rate_limit_error(CustomHttpError(500)))
        self.assertFalse(is_rate_limit_error(Exception("API_KEY_INVALID: API key not valid.")))

    def test_non_transient_error_propagates_immediately(self):
        """Verify non-transient exceptions are not retried across keys and do not mark keys as rate-limited."""
        manager = GoogleKeyPoolManager(keys=["k1", "k2", "k3"])
        attempt_keys: list[str] = []

        def bad_request(k: str):
            attempt_keys.append(k)
            raise ValueError("Prompt too long for token window")

        with self.assertRaises(ValueError):
            manager.execute_with_failover(bad_request, max_retries=3)

        # Must fail on the very first try without burning subsequent keys
        self.assertEqual(len(attempt_keys), 1)
        self.assertEqual(manager.rate_limited_keys_count, 0)
        self.assertEqual(manager.active_keys_count, 3)

    # -------------------------------------------------------------------------
    # 4. High-Concurrency Stress Test
    # -------------------------------------------------------------------------
    def test_high_concurrency_stress(self):
        """Stress-test thread safety with 20 concurrent threads and 1100 requests."""
        keys = [f"stress-key-{i:02d}" for i in range(11)]
        manager = GoogleKeyPoolManager(keys=keys)

        num_threads = 20
        requests_per_thread = 55  # 20 * 55 = 1100 requests (exactly 100 per key)
        collected_keys: list[str] = []

        import threading
        coll_lock = threading.Lock()

        def worker():
            local_keys = []
            for _ in range(requests_per_thread):
                k = manager.get_active_key()
                local_keys.append(k)
            with coll_lock:
                collected_keys.extend(local_keys)

        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            futures = [pool.submit(worker) for _ in range(num_threads)]
            for fut in as_completed(futures):
                fut.result()

        self.assertEqual(len(collected_keys), 1100)
        counts = Counter(collected_keys)
        self.assertEqual(len(counts), 11)
        for k in keys:
            self.assertEqual(counts[k], 100, f"Key {k} did not receive exactly 100 requests: {counts[k]}")


if __name__ == "__main__":
    unittest.main()
