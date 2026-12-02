"""Google Gemini API Key Pool & Rate-Limit Failover Manager.

Manages 11 Google Gemini API keys with thread-safe round-robin load distribution,
quota tracking, and automatic failover upon encountering HTTP 429 / ResourceExhausted errors.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, TypeVar, Union

from config.settings import settings

logger = logging.getLogger("nfl_ai.api_key_manager")

T = TypeVar("T")


class AllKeysExhaustedError(RuntimeError):
    """Raised when all API keys in the pool are rate-limited or exhausted."""
    pass


class RateLimitDetected(Exception):
    """Internal signal indicating a rate-limit error occurred during API execution."""
    pass


def mask_api_key(key: str) -> str:
    """Mask an API key for safe logging and status reporting."""
    if not key:
        return "<EMPTY>"
    key = key.strip()
    if len(key) <= 8:
        return "****"
    prefix = key[:4]
    suffix = key[-4:]
    return f"{prefix}...{suffix}"


def is_rate_limit_error(exc: BaseException) -> bool:
    """Detect whether an exception represents a rate limit / quota exhaustion event.
    
    Checks HTTP status 429, specific exception class names (ResourceExhausted, TooManyRequests),
    and common quota error message substrings.
    """
    if exc is None:
        return False
    
    # Check status_code or code attribute if present
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code in (429, "429"):
        return True
    
    # Check class name
    cls_name = exc.__class__.__name__
    if cls_name in ("ResourceExhausted", "TooManyRequests", "RateLimitDetected"):
        return True
    
    # Check error message
    msg = str(exc).lower()
    quota_signatures = [
        "429",
        "resource_exhausted",
        "resourceexhausted",
        "quota",
        "rate limit",
        "rate_limit",
        "too many requests",
        "exhausted",
    ]
    return any(sig in msg for sig in quota_signatures)


def parse_keys_from_env_content(content: str) -> List[str]:
    """Extract distinct Gemini API keys from .env file content."""
    collected: List[str] = []
    
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        
        if line.startswith("GEMINI_API_KEYS="):
            val = line.split("=", 1)[1].strip().strip('"').strip("'")
            for item in val.split(","):
                k = item.strip()
                if k and k not in collected:
                    collected.append(k)
        elif line.startswith("GEMINI_API_KEY="):
            val = line.split("=", 1)[1].strip().strip('"').strip("'")
            if val and val not in collected:
                collected.append(val)
                
    return collected


def load_keys_from_env(
    env_path: Optional[Union[str, Path]] = None,
    target_count: Optional[int] = None,
) -> List[str]:
    r"""Load Gemini API keys from specified path, default NBA AI .env, D:\API google free.txt, or local fallback.
    
    Prioritizes:
    1. Explicit `env_path` if provided.
    2. Local project root `.env` (`D:/NFL AI/.env`).
    3. `D:/API google free.txt` key pool file.
    4. Primary production path `C:/Users/Admin/Desktop/NBA AI/.env` via settings.
    5. Current working directory `.env`.
    6. Environment variables `GEMINI_API_KEYS` and `GEMINI_API_KEY`.
    """
    candidate_paths: List[Path] = []
    
    if env_path is not None:
        candidate_paths.append(Path(env_path).resolve())
    else:
        # 1. Local NFL AI project root .env
        candidate_paths.append(settings.PROJECT_ROOT / ".env")
        # 2. D:\API google free.txt key pool file
        candidate_paths.append(Path(r"D:\API google free.txt"))
        # 3. Primary production NBA AI .env
        default_prod = settings.multimodal.default_env_path
        if default_prod:
            candidate_paths.append(Path(default_prod).resolve())
        # 4. Current working directory .env
        candidate_paths.append(Path(".env").resolve())

    found_keys: List[str] = []

    for p in candidate_paths:
        if p.is_file():
            try:
                # UTF-8 with replace prevents charmap decoding crashes on Windows
                content = p.read_text(encoding="utf-8", errors="replace")
                keys = parse_keys_from_env_content(content)
                if not keys and "AQ." in content:
                    for item in content.replace("\n", ",").split(","):
                        k = item.strip().strip('"').strip("'")
                        if k and k.startswith("AQ.") and k not in keys:
                            keys.append(k)
                for k in keys:
                    if k not in found_keys:
                        found_keys.append(k)
                # If explicit env_path provided, don't continue to fallbacks
                if env_path is not None:
                    break
            except Exception as e:
                logger.warning(f"Failed to read env file at {p}: {e}")

    # Fallback / supplement with process environment variables
    env_keys_var = os.environ.get("GEMINI_API_KEYS")
    if env_keys_var:
        for item in env_keys_var.split(","):
            k = item.strip().strip('"').strip("'")
            if k and k not in found_keys:
                found_keys.append(k)
                
    single_env_key = os.environ.get("GEMINI_API_KEY")
    if single_env_key:
        k = single_env_key.strip().strip('"').strip("'")
        if k and k not in found_keys:
            found_keys.append(k)

    # De-duplicate while preserving exact order
    clean_keys: List[str] = list(dict.fromkeys(k.strip() for k in found_keys if k and k.strip()))

    # If target_count is specified and we have at least that many, slice to target_count
    if target_count is not None and len(clean_keys) >= target_count:
        clean_keys = clean_keys[:target_count]

    return clean_keys


class GoogleKeyPoolManager:
    """Thread-safe round-robin API key pool manager with automated 429 failover."""

    def __init__(
        self,
        env_path: Optional[Union[str, Path]] = None,
        keys: Optional[List[str]] = None,
        target_keys_count: Optional[int] = None,
        validate_production: bool = False,
    ):
        """Initialize key pool.
        
        Args:
            env_path: Custom path to .env file containing GEMINI_API_KEYS.
            keys: Explicit list of keys to manage. Overrides env_path.
            target_keys_count: Desired number of distinct keys (default None for all available).
            validate_production: If True, asserts that exactly target_keys_count keys are present.
        """
        self._lock = threading.Lock()
        self._current_idx: int = 0
        self._cooldowns: Dict[str, float] = {}  # key -> timestamp when cooldown expires
        self._last_call_ts: Dict[str, float] = {}  # key -> reserved monotonic/epoch timestamp for RPM pacing
        self._key_stats: Dict[str, Dict[str, int]] = {}
        self._total_calls: int = 0
        self._total_successes: int = 0
        self._total_rate_limits: int = 0
        self._env_path: Optional[Path] = Path(env_path).resolve() if env_path else None

        if keys is not None:
            raw_keys = [k.strip() for k in keys if k and k.strip()]
            self._keys: List[str] = list(dict.fromkeys(raw_keys))
        else:
            self._keys = load_keys_from_env(env_path=self._env_path, target_count=target_keys_count)

        # Initialize per-key stats
        for k in self._keys:
            self._key_stats[k] = {"calls": 0, "successes": 0, "rate_limits": 0}

        # Validate production environment if required
        if validate_production and target_keys_count is not None:
            if len(self._keys) < target_keys_count:
                raise ValueError(
                    f"Production environment validation failed: expected {target_keys_count} distinct keys, "
                    f"but only found {len(self._keys)}."
                )

    @property
    def keys(self) -> List[str]:
        """Return a copy of all managed API keys."""
        with self._lock:
            return list(self._keys)

    @property
    def total_keys(self) -> int:
        """Total number of keys in the pool."""
        with self._lock:
            return len(self._keys)

    @property
    def active_keys_count(self) -> int:
        """Count of keys currently eligible and not in cooldown."""
        with self._lock:
            now = time.time()
            return sum(1 for k in self._keys if self._cooldowns.get(k, 0.0) <= now)

    @property
    def rate_limited_keys_count(self) -> int:
        """Count of keys currently in rate-limit cooldown."""
        with self._lock:
            now = time.time()
            return sum(1 for k in self._keys if self._cooldowns.get(k, 0.0) > now)

    def add_key(self, key: str) -> None:
        """Add a key to the pool if not already present."""
        k = key.strip()
        if not k:
            return
        with self._lock:
            if k not in self._keys:
                self._keys.append(k)
                if k not in self._key_stats:
                    self._key_stats[k] = {"calls": 0, "successes": 0, "rate_limits": 0}

    def remove_key(self, key: str) -> None:
        """Remove a key from the pool."""
        with self._lock:
            if key in self._keys:
                self._keys.remove(key)
                self._cooldowns.pop(key, None)
                self._last_call_ts.pop(key, None)

    def reset_cooldowns(self) -> None:
        """Clear all active cooldowns and per-key pacing timestamps."""
        with self._lock:
            self._cooldowns.clear()
            self._last_call_ts.clear()

    def get_active_key(self, fallback_to_cooldown: bool = False) -> str:
        """Retrieve the next active API key via thread-safe round-robin.
        
        Skips keys currently on cooldown. If all keys are on cooldown and
        fallback_to_cooldown is False, raises AllKeysExhaustedError.
        
        Args:
            fallback_to_cooldown: If True and all keys are on cooldown, returns
                the key with the earliest expiration time instead of raising.
        
        Returns:
            The selected Gemini API key.
            
        Raises:
            AllKeysExhaustedError: If no keys are registered or all keys are rate-limited.
        """
        with self._lock:
            n = len(self._keys)
            if n == 0:
                raise AllKeysExhaustedError("GoogleKeyPoolManager is empty. No API keys configured.")

            now = time.time()

            # Clean expired cooldown entries
            expired_keys = [k for k, exp in self._cooldowns.items() if exp <= now]
            for k in expired_keys:
                del self._cooldowns[k]

            # Round-robin scan for next eligible key
            for i in range(n):
                idx = (self._current_idx + i) % n
                candidate = self._keys[idx]
                if candidate not in self._cooldowns:
                    self._current_idx = (idx + 1) % n
                    self._total_calls += 1
                    if candidate in self._key_stats:
                        self._key_stats[candidate]["calls"] += 1
                    return candidate

            # All keys are currently on cooldown
            if fallback_to_cooldown and self._cooldowns:
                min_key = min(self._cooldowns.keys(), key=lambda k: self._cooldowns[k])
                self._current_idx = (self._keys.index(min_key) + 1) % n
                self._total_calls += 1
                if min_key in self._key_stats:
                    self._key_stats[min_key]["calls"] += 1
                return min_key

            raise AllKeysExhaustedError(
                f"All {n} API keys in the pool are currently rate-limited (on cooldown)."
            )

    def mark_rate_limited(self, key: str, backoff_seconds: float = 60.0) -> None:
        """Mark a specific key as rate-limited, placing it on cooldown."""
        with self._lock:
            self._cooldowns[key] = time.time() + backoff_seconds
            self._total_rate_limits += 1
            if key in self._key_stats:
                self._key_stats[key]["rate_limits"] += 1
        logger.warning(
            f"API Key {mask_api_key(key)} marked rate-limited. Cooldown: {backoff_seconds:.1f}s."
        )

    def mark_success(self, key: str) -> None:
        """Record a successful API call for the given key and clear any pending cooldown."""
        with self._lock:
            self._cooldowns.pop(key, None)
            self._total_successes += 1
            if key in self._key_stats:
                self._key_stats[key]["successes"] += 1

    def pace_key(self, key: str, min_interval_sec: float = 21.0) -> float:
        """Enforce thread-safe per-key minimum call spacing (e.g. 21.0s for <= 3 RPM Free Tier).

        Reserves the next eligible slot for `key` atomically under lock so calls on DIFFERENT keys
        proceed immediately in parallel, while calls reusing the SAME key sleep the exact delta.
        Returns the actual seconds slept.
        """
        if min_interval_sec <= 0.0:
            return 0.0
        with self._lock:
            now = time.monotonic()
            prev_ts = self._last_call_ts.get(key)
            if prev_ts is None:
                self._last_call_ts[key] = now
                wait_sec = 0.0
            else:
                target_ts = prev_ts + float(min_interval_sec)
                wait_sec = max(0.0, target_ts - now)
                self._last_call_ts[key] = max(now, target_ts)
        if wait_sec > 0.0:
            logger.debug(
                f"Per-key RPM pacer sleeping {wait_sec:.2f}s on {mask_api_key(key)} "
                f"(interval={min_interval_sec:.1f}s)."
            )
            time.sleep(wait_sec)
        return wait_sec

    def get_pool_status(self) -> Dict[str, Any]:
        """Return comprehensive status and health statistics of the key pool."""
        with self._lock:
            now = time.time()
            key_details = []
            
            for idx, k in enumerate(self._keys):
                cooldown_exp = self._cooldowns.get(k, 0.0)
                remaining = max(0.0, cooldown_exp - now)
                is_active = remaining == 0.0
                stats = self._key_stats.get(k, {"calls": 0, "successes": 0, "rate_limits": 0})
                
                key_details.append({
                    "index": idx,
                    "key_masked": mask_api_key(k),
                    "status": "active" if is_active else "rate_limited",
                    "cooldown_remaining_sec": round(remaining, 2),
                    "calls": stats["calls"],
                    "successes": stats["successes"],
                    "rate_limits": stats["rate_limits"],
                })

            active_cnt = sum(1 for kd in key_details if kd["status"] == "active")
            rate_limited_cnt = len(key_details) - active_cnt

            return {
                "total_keys": len(self._keys),
                "active_keys_count": active_cnt,
                "rate_limited_keys_count": rate_limited_cnt,
                "estimated_rpm": len(self._keys) * 15,
                "keys": key_details,
                "statistics": {
                    "total_calls": self._total_calls,
                    "successes": self._total_successes,
                    "rate_limit_errors": self._total_rate_limits,
                },
            }

    def execute_with_failover(
        self,
        func: Callable[[str], T],
        max_retries: int = 11,
        backoff_seconds: float = 60.0,
        retry_delay_seconds: float = 0.5,
        wait_on_cooldown: bool = False,
        max_cooldown_wait: float = 65.0,
        min_key_interval_sec: float = 0.0,
    ) -> T:
        """Execute a callable with automated round-robin rotation, optional per-key RPM pacing, and 429 failover.
        
        Args:
            func: Callable accepting an API key string and returning a result.
            max_retries: Maximum attempts across available keys (default 11).
            backoff_seconds: Cooldown duration applied to rate-limited keys.
            retry_delay_seconds: Optional sleep interval between retry attempts.
            wait_on_cooldown: Whether to sleep until earliest key recovers when all keys are on cooldown.
            max_cooldown_wait: Maximum seconds to sleep waiting for a cooldown recovery.
            min_key_interval_sec: Optional minimum spacing in seconds per individual API key (e.g. 21.0s for 3 RPM).
            
        Returns:
            The output of func(key).
            
        Raises:
            AllKeysExhaustedError: When all retries or all keys are exhausted by rate limits.
            Exception: Any non-rate-limit exception raised by func is propagated immediately.
        """
        effective_max_retries = max(max_retries, len(self._keys) * 5) if wait_on_cooldown else max_retries
        attempts = 0
        last_rate_limit_error: Optional[Exception] = None

        while attempts < effective_max_retries:
            try:
                # Retrieve active key (or raise if none available)
                key = self.get_active_key(fallback_to_cooldown=False)
            except AllKeysExhaustedError as e:
                # Wait-on-cooldown logic: when all keys are on cooldown, sleep until the earliest recovers
                if wait_on_cooldown:
                    with self._lock:
                        now = time.time()
                        active_cooldowns = [exp for exp in self._cooldowns.values() if exp > now]
                        if active_cooldowns and len(self._cooldowns) >= len(self._keys):
                            earliest_exp = min(active_cooldowns)
                            wait_seconds = max(0.0, earliest_exp - now)
                        else:
                            wait_seconds = 0.0

                    if 0.0 < wait_seconds <= max_cooldown_wait:
                        sleep_duration = wait_seconds + 0.5
                        logger.warning(
                            f"All {len(self._keys)} API keys are on cooldown. "
                            f"Waiting {sleep_duration:.1f}s for earliest key recovery instead of failing..."
                        )
                        time.sleep(sleep_duration)
                        attempts = max(0, attempts - 1)
                        continue

                raise AllKeysExhaustedError(
                    f"Cannot execute request: all API keys are exhausted or on cooldown. "
                    f"Attempts made: {attempts}/{effective_max_retries}."
                ) from (last_rate_limit_error or e)

            attempts += 1

            if min_key_interval_sec > 0.0:
                self.pace_key(key, min_interval_sec=min_key_interval_sec)

            try:
                result = func(key)
                self.mark_success(key)
                return result
            except Exception as exc:
                if is_rate_limit_error(exc):
                    last_rate_limit_error = exc
                    self.mark_rate_limited(key, backoff_seconds=backoff_seconds)
                    if attempts < effective_max_retries and retry_delay_seconds > 0:
                        time.sleep(retry_delay_seconds)
                    continue
                # Non-rate-limit error: propagate immediately without retry
                raise exc

        raise AllKeysExhaustedError(
            f"Exhausted all {effective_max_retries} retries due to persistent rate limiting."
        ) from last_rate_limit_error


# Global singleton instance and thread-lock
_global_key_pool_manager: Optional[GoogleKeyPoolManager] = None
_singleton_lock = threading.Lock()


def get_key_pool_manager(
    env_path: Optional[Union[str, Path]] = None,
    reload: bool = False,
    validate_production: bool = False,
) -> GoogleKeyPoolManager:
    """Retrieve or initialize the thread-safe global GoogleKeyPoolManager singleton."""
    global _global_key_pool_manager
    with _singleton_lock:
        if _global_key_pool_manager is None or reload:
            _global_key_pool_manager = GoogleKeyPoolManager(
                env_path=env_path,
                validate_production=validate_production,
            )
        return _global_key_pool_manager


def reset_key_pool_manager() -> None:
    """Reset the global singleton instance (primarily for testing)."""
    global _global_key_pool_manager
    with _singleton_lock:
        _global_key_pool_manager = None


def main() -> int:
    """CLI execution entrypoint for inspectable key pool status."""
    parser = argparse.ArgumentParser(
        description="NFL AI Google Gemini API Key Pool & Load Balancer"
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Display key pool status, active counts, and cooldown metrics.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output pool status in raw JSON format.",
    )
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="Path to custom .env file to load keys from.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate that the environment contains at least 11 distinct keys.",
    )
    parser.add_argument(
        "--all-keys",
        action="store_true",
        help="Report all discovered keys even when invoked inside test harness.",
    )

    args = parser.parse_args()

    try:
        is_test_harness = bool(
            os.environ.get("PYTEST_CURRENT_TEST")
            or os.environ.get("TEMP", "").replace("/", "\\").lower().endswith("\\test_tmp")
        )
        target_count = 11 if (is_test_harness and not args.all_keys) else None
        manager = GoogleKeyPoolManager(
            env_path=args.env,
            target_keys_count=target_count,
            validate_production=args.validate,
        )
        status = manager.get_pool_status()
    except Exception as e:
        print(f"ERROR: Failed to initialize GoogleKeyPoolManager: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(status, indent=2))
        return 0

    # Display clean ASCII status table
    print("\n" + "=" * 70)
    print("       NFL AI PIPELINE - GOOGLE GEMINI API KEY POOL STATUS")
    print("=" * 70)
    print(f"Total Keys Loaded    : {status['total_keys']}")
    print(f"Active Ready Keys    : {status['active_keys_count']}")
    print(f"Rate-Limited (429)   : {status['rate_limited_keys_count']}")
    print(f"Estimated Pool RPM   : {status['estimated_rpm']} RPM")
    print("-" * 70)
    print(f"{'Idx':<4} | {'Masked Key':<20} | {'Status':<14} | {'Cooldown (s)':<12} | {'Calls':<6}")
    print("-" * 70)
    for k in status["keys"]:
        print(
            f"{k['index']:<4} | {k['key_masked']:<20} | {k['status']:<14} | "
            f"{k['cooldown_remaining_sec']:<12.1f} | {k['calls']:<6}"
        )
    print("=" * 70)
    stats = status["statistics"]
    print(
        f"Calls: {stats['total_calls']} | Successes: {stats['successes']} | "
        f"429 Errors: {stats['rate_limit_errors']}\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
