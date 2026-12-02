"""Unit tests for src.api_key_manager.

Verifies:
1. Loading 11 distinct real keys from C:\\Users\\Admin\\Desktop\\NBA AI\\.env.
2. Round-robin rotation across all 11 keys (key 0 -> key 1 -> ... -> key 10 -> key 0).
3. Thread-safety under high concurrent load across multiple worker threads.
4. Automatic failover upon encountering HTTP 429 / ResourceExhausted exceptions.
5. Cooldown expiration and automatic key recovery.
6. Proper error handling when all 11 keys fail with 429 (AllKeysExhaustedError).
7. Non-rate-limit exceptions propagate immediately without retry.
8. CLI execution and status reporting.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from config.settings import settings
from src.api_key_manager import (
    AllKeysExhaustedError,
    GoogleKeyPoolManager,
    get_key_pool_manager,
    is_rate_limit_error,
    load_keys_from_env,
    mask_api_key,
    reset_key_pool_manager,
)


class TestApiKeyManager(unittest.TestCase):
    """Test suite for Google Gemini API key pool rotation and failover."""

    def setUp(self):
        reset_key_pool_manager()

    def tearDown(self):
        reset_key_pool_manager()

    def test_load_real_keys_from_nba_env(self):
        """Asserts that exactly 11 distinct keys are loaded from C:\\Users\\Admin\\Desktop\\NBA AI\\.env."""
        nba_env_path = Path(r"C:\Users\Admin\Desktop\NBA AI\.env")
        self.assertTrue(nba_env_path.is_file(), f"NBA AI .env not found at {nba_env_path}")

        manager = GoogleKeyPoolManager(env_path=nba_env_path, target_keys_count=11)
        keys = manager.keys

        # Exactly 11 keys
        self.assertEqual(len(keys), 11, f"Expected exactly 11 keys, got {len(keys)}")
        self.assertEqual(manager.total_keys, 11)

        # All 11 keys must be distinct (no duplicates)
        distinct_keys = set(keys)
        self.assertEqual(len(distinct_keys), 11, "Keys must be strictly distinct")

        # Each key must be non-empty and start with valid prefix
        for idx, k in enumerate(keys):
            self.assertTrue(isinstance(k, str) and len(k) > 20, f"Key at index {idx} is invalid")
            self.assertTrue(k.startswith("AQ."), f"Key at index {idx} does not start with AQ.")

        # Pool metrics initially active
        self.assertEqual(manager.active_keys_count, 11)
        self.assertEqual(manager.rate_limited_keys_count, 0)

    def test_round_robin_rotation(self):
        """Asserts sequential keys rotate predictably (key 0 -> key 1 -> ... -> key 10 -> key 0)."""
        test_keys = [f"test-key-{i:02d}" for i in range(11)]
        manager = GoogleKeyPoolManager(keys=test_keys)

        self.assertEqual(manager.total_keys, 11)

        # First full cycle (0 -> 10)
        for expected_idx in range(11):
            key = manager.get_active_key()
            self.assertEqual(
                key,
                f"test-key-{expected_idx:02d}",
                f"Expected index {expected_idx} on first cycle",
            )

        # Second full cycle (wrap-around: 0 -> 10)
        for expected_idx in range(11):
            key = manager.get_active_key()
            self.assertEqual(
                key,
                f"test-key-{expected_idx:02d}",
                f"Expected index {expected_idx} on second cycle",
            )

        # Third cycle spot check (wrap to 0 again)
        key_wrap = manager.get_active_key()
        self.assertEqual(key_wrap, "test-key-00")

    def test_thread_safety(self):
        """Asserts concurrent calls from multiple threads distribute cleanly without race conditions."""
        test_keys = [f"thread-key-{i}" for i in range(11)]
        manager = GoogleKeyPoolManager(keys=test_keys)

        total_threads = 10
        calls_per_thread = 55
        total_calls = total_threads * calls_per_thread  # 550 calls (50 per key)

        call_results: list[str] = []
        import threading
        results_lock = threading.Lock()

        def worker_task():
            thread_keys = []
            for _ in range(calls_per_thread):
                k = manager.get_active_key()
                thread_keys.append(k)
            with results_lock:
                call_results.extend(thread_keys)

        with ThreadPoolExecutor(max_workers=total_threads) as executor:
            futures = [executor.submit(worker_task) for _ in range(total_threads)]
            for f in as_completed(futures):
                f.result()

        self.assertEqual(len(call_results), total_calls)

        # All 11 keys must be represented in results
        counter = Counter(call_results)
        self.assertEqual(len(counter), 11, "All 11 keys should have been called")

        # Distribution should be perfectly balanced across 550 calls (each key called exactly 50 times)
        for k in test_keys:
            self.assertEqual(
                counter[k],
                50,
                f"Key {k} was expected to have exactly 50 calls in thread-safe round-robin, got {counter[k]}",
            )

    def test_rate_limit_failover(self):
        """Simulates 429 errors on specific keys and verifies automatic failover to available keys."""
        test_keys = ["fail-key-1", "fail-key-2", "success-key"]
        manager = GoogleKeyPoolManager(keys=test_keys)

        execution_log: list[str] = []

        def simulated_gemini_call(api_key: str) -> dict[str, str]:
            execution_log.append(api_key)
            if api_key in ("fail-key-1", "fail-key-2"):
                raise RuntimeError(
                    f"429 ResourceExhausted: Quota exceeded for project on key {api_key}"
                )
            return {"status": "SUCCESS", "analyst": "Gemini-3.5-Flash", "key_used": api_key}

        result = manager.execute_with_failover(
            simulated_gemini_call,
            max_retries=5,
            backoff_seconds=30.0,
            retry_delay_seconds=0.01,
        )

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["key_used"], "success-key")
        self.assertEqual(execution_log, ["fail-key-1", "fail-key-2", "success-key"])

        # Check that fail-key-1 and fail-key-2 are now marked as rate-limited
        status = manager.get_pool_status()
        self.assertEqual(status["rate_limited_keys_count"], 2)
        self.assertEqual(status["active_keys_count"], 1)

        # Next call to get_active_key should return success-key directly since 1 & 2 are in cooldown
        next_key = manager.get_active_key()
        self.assertEqual(next_key, "success-key")

    def test_cooldown_recovery(self):
        """Verifies that expired cooldown keys become available again."""
        test_keys = ["fast-cooldown-key", "steady-key"]
        manager = GoogleKeyPoolManager(keys=test_keys)

        # Mark fast-cooldown-key with 0.15s cooldown
        manager.mark_rate_limited("fast-cooldown-key", backoff_seconds=0.15)

        self.assertEqual(manager.rate_limited_keys_count, 1)
        self.assertEqual(manager.active_keys_count, 1)

        # While on cooldown, get_active_key MUST skip it and return steady-key
        active_key = manager.get_active_key()
        self.assertEqual(active_key, "steady-key")

        # Wait for cooldown to expire
        time.sleep(0.20)

        # After expiration, fast-cooldown-key should be eligible again
        recovered_key = manager.get_active_key()
        self.assertEqual(recovered_key, "fast-cooldown-key")
        self.assertEqual(manager.rate_limited_keys_count, 0)
        self.assertEqual(manager.active_keys_count, 2)

    def test_all_keys_exhausted(self):
        """Verifies proper error handling when all 11 keys fail with 429."""
        test_keys = [f"failing-key-{i}" for i in range(11)]
        manager = GoogleKeyPoolManager(keys=test_keys)

        def always_failing_gemini(api_key: str):
            raise RuntimeError(
                f"HTTP 429: ResourceExhausted for quota limit on {api_key}"
            )

        with self.assertRaises(AllKeysExhaustedError) as ctx:
            manager.execute_with_failover(
                always_failing_gemini,
                max_retries=11,
                backoff_seconds=30.0,
                retry_delay_seconds=0.001,
            )

        self.assertIn("exhausted", str(ctx.exception).lower())

        # All 11 keys must now be marked rate limited
        self.assertEqual(manager.rate_limited_keys_count, 11)
        self.assertEqual(manager.active_keys_count, 0)

        # Direct call to get_active_key must also raise AllKeysExhaustedError
        with self.assertRaises(AllKeysExhaustedError):
            manager.get_active_key()

    def test_non_rate_limit_exception_propagates_immediately(self):
        """Asserts non-429 exceptions (e.g. ValueError, TypeError) are not swallowed or retried."""
        manager = GoogleKeyPoolManager(keys=["key-1", "key-2", "key-3"])
        calls: list[str] = []

        def faulty_function(api_key: str):
            calls.append(api_key)
            raise ValueError("Invalid NFL tactical prompt parameter")

        with self.assertRaises(ValueError) as ctx:
            manager.execute_with_failover(faulty_function, max_retries=5)

        self.assertEqual(str(ctx.exception), "Invalid NFL tactical prompt parameter")
        # Must have attempted only once because ValueError is non-transient
        self.assertEqual(len(calls), 1)
        self.assertEqual(manager.rate_limited_keys_count, 0)

    def test_mask_api_key(self):
        """Tests API key masking for logging and security."""
        self.assertEqual(mask_api_key(""), "<EMPTY>")
        self.assertEqual(mask_api_key("12345"), "****")
        masked = mask_api_key("AQ.FakeTestKey00000000000000000000000000000000000x9Yz")
        self.assertTrue(masked.startswith("AQ.F..."))
        self.assertTrue(masked.endswith("x9Yz"))

    def test_is_rate_limit_error(self):
        """Tests error detection regex and status code matching."""
        self.assertTrue(is_rate_limit_error(RuntimeError("429 Too Many Requests")))
        self.assertTrue(is_rate_limit_error(Exception("ResourceExhausted: Quota limit reached")))
        self.assertTrue(is_rate_limit_error(Exception("Error: user quota exceeded")))
        self.assertFalse(is_rate_limit_error(ValueError("Invalid syntax")))
        self.assertFalse(is_rate_limit_error(KeyError("missing_field")))

    def test_pool_status_structure(self):
        """Asserts structure and content of get_pool_status output."""
        manager = GoogleKeyPoolManager(keys=["test-key-a", "test-key-b"])
        status = manager.get_pool_status()

        self.assertEqual(status["total_keys"], 2)
        self.assertEqual(status["active_keys_count"], 2)
        self.assertEqual(status["rate_limited_keys_count"], 0)
        self.assertEqual(status["estimated_rpm"], 30)
        self.assertEqual(len(status["keys"]), 2)
        self.assertIn("statistics", status)

    def test_cli_status_execution(self):
        """Tests executing src.api_key_manager CLI via subprocess."""
        cmd = [sys.executable, "-m", "src.api_key_manager", "--status"]
        result = subprocess.run(
            cmd,
            cwd=str(settings.PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, f"CLI exited with error: {result.stderr}")
        self.assertIn("GOOGLE GEMINI API KEY POOL STATUS", result.stdout)
        self.assertRegex(result.stdout, r"Total Keys Loaded\s*:\s*(1[1-9]|[2-9]\d)")

    def test_cli_json_execution(self):
        """Tests executing src.api_key_manager CLI with --json."""
        cmd = [sys.executable, "-m", "src.api_key_manager", "--json"]
        result = subprocess.run(
            cmd,
            cwd=str(settings.PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0)
        parsed = json.loads(result.stdout)
        self.assertGreaterEqual(parsed["total_keys"], 11)
        self.assertEqual(parsed["active_keys_count"], parsed["total_keys"])

class TestApiKeyManagerAdversarialStress(unittest.TestCase):
    """Empirical adversarial stress tests simulating burst 429s, key hopping, cooldown boundaries, and concurrency."""

    def setUp(self):
        reset_key_pool_manager()

    def tearDown(self):
        reset_key_pool_manager()

    def test_burst_429_key_hopping(self):
        """Simulate burst 429 on keys 0..3, verify instant hop to key 4 and subsequent skipping."""
        test_keys = [f"hop-key-{i:02d}" for i in range(11)]
        manager = GoogleKeyPoolManager(keys=test_keys)

        called_keys: list[str] = []

        def burst_api_call(api_key: str):
            called_keys.append(api_key)
            if api_key in ("hop-key-00", "hop-key-01", "hop-key-02", "hop-key-03"):
                raise RuntimeError(f"HTTP 429: ResourceExhausted on {api_key}")
            return f"SUCCESS-{api_key}"

        result = manager.execute_with_failover(
            burst_api_call,
            max_retries=11,
            backoff_seconds=10.0,
            retry_delay_seconds=0.001,
        )

        self.assertEqual(result, "SUCCESS-hop-key-04")
        self.assertEqual(
            called_keys,
            ["hop-key-00", "hop-key-01", "hop-key-02", "hop-key-03", "hop-key-04"],
        )
        self.assertEqual(manager.rate_limited_keys_count, 4)
        self.assertEqual(manager.active_keys_count, 7)

        # Subsequent call MUST immediately skip 00..03 without retrying them
        next_key = manager.get_active_key()
        self.assertEqual(next_key, "hop-key-05")

        expected_sequence = [
            "hop-key-06",
            "hop-key-07",
            "hop-key-08",
            "hop-key-09",
            "hop-key-10",
            "hop-key-04",
            "hop-key-05",
        ]
        for expected in expected_sequence:
            k = manager.get_active_key()
            self.assertEqual(k, expected)

    def test_cascading_exhaustion_to_single_survivor(self):
        """Knock out 10 of 11 keys with 429s, verify single survivor handles load, then knock out last key."""
        test_keys = [f"survivor-key-{i}" for i in range(11)]
        manager = GoogleKeyPoolManager(keys=test_keys)

        for i in range(10):
            manager.mark_rate_limited(f"survivor-key-{i}", backoff_seconds=30.0)

        self.assertEqual(manager.active_keys_count, 1)
        self.assertEqual(manager.rate_limited_keys_count, 10)

        for _ in range(15):
            k = manager.get_active_key()
            self.assertEqual(k, "survivor-key-10")

        def failing_survivor(api_key: str):
            raise RuntimeError(f"HTTP 429: ResourceExhausted on survivor {api_key}")

        with self.assertRaises(AllKeysExhaustedError) as ctx:
            manager.execute_with_failover(
                failing_survivor,
                max_retries=11,
                backoff_seconds=30.0,
                retry_delay_seconds=0.001,
            )

        self.assertIn("exhausted", str(ctx.exception).lower())
        self.assertEqual(manager.active_keys_count, 0)
        self.assertEqual(manager.rate_limited_keys_count, 11)

        with self.assertRaises(AllKeysExhaustedError):
            manager.get_active_key()

        fallback_key = manager.get_active_key(fallback_to_cooldown=True)
        self.assertTrue(fallback_key.startswith("survivor-key-"))

    def test_staggered_cooldown_temporal_precision(self):
        """Test staggered sub-second cooldowns: 0.05s, 0.15s, 0.30s."""
        keys = ["stagger-A", "stagger-B", "stagger-C"]
        manager = GoogleKeyPoolManager(keys=keys)

        manager.mark_rate_limited("stagger-A", backoff_seconds=0.05)
        manager.mark_rate_limited("stagger-B", backoff_seconds=0.15)
        manager.mark_rate_limited("stagger-C", backoff_seconds=0.30)

        self.assertEqual(manager.active_keys_count, 0)
        self.assertEqual(manager.rate_limited_keys_count, 3)

        with self.assertRaises(AllKeysExhaustedError):
            manager.get_active_key()

        # Wait until stagger-A expires (t ~ 0.07s)
        time.sleep(0.08)
        self.assertEqual(manager.active_keys_count, 1)
        self.assertEqual(manager.rate_limited_keys_count, 2)
        self.assertEqual(manager.get_active_key(), "stagger-A")
        self.assertEqual(manager.get_active_key(), "stagger-A")

        # Wait until stagger-B expires (t ~ 0.17s)
        time.sleep(0.10)
        self.assertEqual(manager.active_keys_count, 2)
        self.assertEqual(manager.rate_limited_keys_count, 1)
        seen = {manager.get_active_key(), manager.get_active_key()}
        self.assertEqual(seen, {"stagger-A", "stagger-B"})

        # Wait until stagger-C expires (t ~ 0.33s)
        time.sleep(0.16)
        self.assertEqual(manager.active_keys_count, 3)
        self.assertEqual(manager.rate_limited_keys_count, 0)
        all_seen = {manager.get_active_key(), manager.get_active_key(), manager.get_active_key()}
        self.assertEqual(all_seen, {"stagger-A", "stagger-B", "stagger-C"})

    def test_high_concurrency_partial_failures_failover(self):
        """Stress test 20 threads doing 400 operations where 3 of 11 keys permanently 429."""
        test_keys = [f"conc-key-{i:02d}" for i in range(11)]
        manager = GoogleKeyPoolManager(keys=test_keys)
        failing_keys = {"conc-key-02", "conc-key-05", "conc-key-08"}

        total_threads = 20
        ops_per_thread = 20
        total_ops = total_threads * ops_per_thread

        execution_counter = Counter()
        counter_lock = threading.Lock()

        def mock_api_call(api_key: str):
            if api_key in failing_keys:
                raise RuntimeError(f"HTTP 429: ResourceExhausted for quota limit on {api_key}")
            
            with counter_lock:
                execution_counter[api_key] += 1
            return {"status": "OK", "key": api_key}

        def thread_worker():
            results = []
            for _ in range(ops_per_thread):
                res = manager.execute_with_failover(
                    mock_api_call,
                    max_retries=11,
                    backoff_seconds=60.0,
                    retry_delay_seconds=0.001,
                )
                results.append(res["status"])
            return results

        with ThreadPoolExecutor(max_workers=total_threads) as executor:
            futures = [executor.submit(thread_worker) for _ in range(total_threads)]
            all_results = []
            for f in as_completed(futures):
                all_results.extend(f.result())

        self.assertEqual(len(all_results), total_ops)
        self.assertEqual(all_results.count("OK"), total_ops)

        self.assertEqual(manager.rate_limited_keys_count, 3)
        self.assertEqual(manager.active_keys_count, 8)

        status = manager.get_pool_status()
        stats = status["statistics"]
        self.assertEqual(stats["successes"], total_ops)
        self.assertGreaterEqual(stats["rate_limit_errors"], 3)
        self.assertEqual(stats["total_calls"], stats["successes"] + stats["rate_limit_errors"])

        sum_per_key_calls = sum(k["calls"] for k in status["keys"])
        sum_per_key_successes = sum(k["successes"] for k in status["keys"])
        sum_per_key_rate_limits = sum(k["rate_limits"] for k in status["keys"])

        self.assertEqual(stats["total_calls"], sum_per_key_calls)
        self.assertEqual(stats["successes"], sum_per_key_successes)
        self.assertEqual(stats["rate_limit_errors"], sum_per_key_rate_limits)

        for fk in failing_keys:
            self.assertEqual(execution_counter[fk], 0)

    def test_concurrent_pool_exhaustion_clean_exception(self):
        """Stress-test 15 threads when pool is 100% failing with 429."""
        test_keys = [f"all-fail-{i}" for i in range(5)]
        manager = GoogleKeyPoolManager(keys=test_keys)

        total_threads = 15

        def always_429(api_key: str):
            raise RuntimeError(f"HTTP 429: Too Many Requests on {api_key}")

        def thread_task():
            try:
                manager.execute_with_failover(
                    always_429,
                    max_retries=5,
                    backoff_seconds=10.0,
                    retry_delay_seconds=0.001,
                )
                return "UNEXPECTED_SUCCESS"
            except AllKeysExhaustedError:
                return "EXPECTED_EXHAUSTED"
            except Exception as e:
                return f"UNEXPECTED_EXCEPTION_{type(e).__name__}"

        with ThreadPoolExecutor(max_workers=total_threads) as executor:
            futures = [executor.submit(thread_task) for _ in range(total_threads)]
            results = [f.result() for f in as_completed(futures)]

        self.assertEqual(len(results), total_threads)
        for r in results:
            self.assertEqual(r, "EXPECTED_EXHAUSTED")

        self.assertEqual(manager.rate_limited_keys_count, 5)
        self.assertEqual(manager.active_keys_count, 0)

    def test_single_and_zero_key_pool_edge_cases(self):
        """Verify behavior on boundary conditions: 1 key and 0 keys."""
        empty_manager = GoogleKeyPoolManager(keys=[])
        self.assertEqual(empty_manager.total_keys, 0)
        self.assertEqual(empty_manager.active_keys_count, 0)
        with self.assertRaises(AllKeysExhaustedError):
            empty_manager.get_active_key()

        with self.assertRaises(AllKeysExhaustedError):
            empty_manager.execute_with_failover(lambda k: "never", max_retries=3)

        single_manager = GoogleKeyPoolManager(keys=["lone-key"])
        self.assertEqual(single_manager.total_keys, 1)
        self.assertEqual(single_manager.get_active_key(), "lone-key")
        self.assertEqual(single_manager.get_active_key(), "lone-key")

        single_manager.mark_rate_limited("lone-key", backoff_seconds=10.0)
        self.assertEqual(single_manager.active_keys_count, 0)
        self.assertEqual(single_manager.rate_limited_keys_count, 1)
        with self.assertRaises(AllKeysExhaustedError):
            single_manager.get_active_key()

        single_manager.reset_cooldowns()
        self.assertEqual(single_manager.active_keys_count, 1)
        self.assertEqual(single_manager.get_active_key(), "lone-key")

    def test_reset_cooldowns_during_concurrent_load(self):
        """Verify reset_cooldowns can be called safely during active operations without deadlock."""
        manager = GoogleKeyPoolManager(keys=[f"reset-key-{i}" for i in range(5)])

        for k in manager.keys:
            manager.mark_rate_limited(k, backoff_seconds=60.0)

        self.assertEqual(manager.active_keys_count, 0)
        self.assertEqual(manager.rate_limited_keys_count, 5)

        manager.reset_cooldowns()
        self.assertEqual(manager.active_keys_count, 5)
        self.assertEqual(manager.rate_limited_keys_count, 0)
        self.assertIn("reset-key-", manager.get_active_key())

    def test_dynamic_key_pool_mutation_thread_safety(self):
        """Verify add_key and remove_key under concurrent execution do not corrupt indices or raise IndexError."""
        manager = GoogleKeyPoolManager(keys=[f"mut-key-{i}" for i in range(5)])
        stop_event = threading.Event()

        def reader_task():
            count = 0
            while not stop_event.is_set():
                try:
                    k = manager.get_active_key()
                    self.assertIsInstance(k, str)
                    count += 1
                except AllKeysExhaustedError:
                    pass
            return count

        def mutator_task():
            for i in range(20):
                manager.add_key(f"new-key-{i}")
                time.sleep(0.002)
                manager.remove_key(f"new-key-{i}")
                time.sleep(0.002)

        with ThreadPoolExecutor(max_workers=6) as executor:
            readers = [executor.submit(reader_task) for _ in range(5)]
            mutator = executor.submit(mutator_task)
            mutator.result()
            stop_event.set()
            for r in readers:
                c = r.result()
                self.assertGreater(c, 0)

        self.assertEqual(manager.total_keys, 5)
        self.assertEqual(len(manager.keys), 5)

    def test_exception_cause_chaining(self):
        """Verify that AllKeysExhaustedError preserves the original 429 exception via __cause__."""
        manager = GoogleKeyPoolManager(keys=["chain-key-1"])
        orig_error = RuntimeError("HTTP 429: ResourceExhausted for quota limit on chain-key-1")

        def failing_call(api_key: str):
            raise orig_error

        with self.assertRaises(AllKeysExhaustedError) as ctx:
            manager.execute_with_failover(failing_call, max_retries=1)

        self.assertIsNotNone(ctx.exception.__cause__)
        self.assertEqual(ctx.exception.__cause__, orig_error)


if __name__ == "__main__":
    unittest.main()
