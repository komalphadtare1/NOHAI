"""
net_check.py
------------
Lightweight internet connectivity probe used by all online skills.

Design decisions
----------------
- DNS probe over raw socket (not HTTP) — avoids importing requests/httpx
  and completes in < 200 ms on live connections, < socket timeout on offline.
- Three independent hosts are tried in order; success on any one = online.
  This prevents false "offline" reports due to a single CDN being down.
- Result is cached for CACHE_TTL_SEC so rapid consecutive calls (e.g. two
  skills matching the same utterance) don't each open a new socket.
- `is_online()` never raises — any unexpected exception is treated as offline
  and logged at DEBUG so it never silences real bugs.
"""

import socket
import time
import logging

logger = logging.getLogger("noha.net_check")

# Hosts to probe — DNS port 53 is almost always reachable and fast
_PROBE_HOSTS: list[tuple[str, int]] = [
    ("8.8.8.8",       53),    # Google Public DNS
    ("1.1.1.1",       53),    # Cloudflare DNS
    ("208.67.222.222", 53),   # OpenDNS
]
_TIMEOUT_SEC   = 2.0    # per-host timeout
CACHE_TTL_SEC  = 10.0   # seconds before re-probing


# Module-level cache so individual skill calls don't each open a socket
_cache_result: bool  = False
_cache_time:   float = 0.0


def is_online() -> bool:
    """
    Return True if internet connectivity is available, False otherwise.

    The result is cached for CACHE_TTL_SEC to avoid hammering DNS servers
    or adding latency to rapid successive skill executions.
    """
    global _cache_result, _cache_time

    now = time.monotonic()
    if (now - _cache_time) < CACHE_TTL_SEC:
        return _cache_result

    result = _probe()
    _cache_result = result
    _cache_time   = now

    if not result:
        logger.info("Connectivity check: OFFLINE.")
    else:
        logger.debug("Connectivity check: online.")

    return result


def _probe() -> bool:
    """Try each host; return True on first successful connect."""
    for host, port in _PROBE_HOSTS:
        try:
            sock = socket.create_connection((host, port), timeout=_TIMEOUT_SEC)
            sock.close()
            return True
        except OSError:
            continue
        except Exception as exc:
            logger.debug("Unexpected error probing %s:%d — %s", host, port, exc)
            continue
    return False
