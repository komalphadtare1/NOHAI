"""
watchdog.py
-----------
Phase 8: Thread health monitor and self-recovery for Noha.

Problem
-------
Noha runs three daemon threads continuously:
  - noha-vad-worker       (AudioListener)
  - noha-processing-pipeline (ProcessingPipeline)
  - noha-automation        (AutomationEngine)

If any of these threads dies unexpectedly (hardware error, library crash,
unhandled exception), the assistant silently stops working.  On a headless
or long-running deployment this might go unnoticed for hours.

Solution
--------
ComponentWatchdog runs its own daemon thread that wakes every
WATCH_INTERVAL_SEC seconds, checks every registered component, and calls
the component's restart() callback if it appears dead.

Design decisions
----------------
1. Component registration via dict
   Each component is registered with:
   - is_alive() callable → True while thread is running
   - restart() callable → restarts the component
   - max_restarts → hard limit to prevent restart storms
   - cooldown_sec → min time between successive restarts

2. Restart storm protection
   If a component crashes faster than cooldown_sec, successive restarts
   are skipped with a warning.  After max_restarts attempts the component
   is removed from monitoring and a CRITICAL log is emitted.

3. No strong references to thread objects
   The watchdog only interacts via the is_alive / restart callables, keeping
   it fully decoupled from the internal structure of each component.

4. Graceful shutdown
   Calling stop() sets the stop event; the background thread exits cleanly
   within WATCH_INTERVAL_SEC.

5. Exception isolation
   All restart() calls are wrapped in try/except so a broken restart
   implementation cannot crash the watchdog itself.
"""

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

logger = logging.getLogger("noha.watchdog")

WATCH_INTERVAL_SEC = 15.0   # how often to poll component health


@dataclass
class _ComponentRecord:
    name:         str
    is_alive:     Callable[[], bool]
    restart:      Callable[[], None]
    max_restarts: int   = 5
    cooldown_sec: float = 10.0
    # mutable tracking fields
    restart_count:    int   = field(default=0)
    last_restart_ts:  float = field(default=0.0)
    disabled:         bool  = field(default=False)   # True after max_restarts exceeded


class ComponentWatchdog:
    """
    Monitors registered components and auto-restarts them if their thread dies.

    Usage
    -----
        watchdog = ComponentWatchdog()

        watchdog.register(
            name       = "AudioListener",
            is_alive   = listener.is_alive,
            restart    = listener.start,
            max_restarts = 5,
            cooldown_sec = 10.0,
        )

        watchdog.start()
        # ... program runs ...
        watchdog.stop()
    """

    def __init__(self) -> None:
        self._components: dict[str, _ComponentRecord] = {}
        self._lock       = threading.Lock()
        self._stop_event = threading.Event()
        self._thread     = threading.Thread(
            target = self._run,
            name   = "noha-watchdog",
            daemon = True,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register(
        self,
        name:         str,
        is_alive:     Callable[[], bool],
        restart:      Callable[[], None],
        max_restarts: int   = 5,
        cooldown_sec: float = 10.0,
    ) -> None:
        """
        Register a component for monitoring.

        Parameters
        ----------
        name         : Human-readable label used in log messages.
        is_alive     : Callable returning True while the component is healthy.
        restart      : Callable that restarts the component (must be idempotent).
        max_restarts : Maximum number of restart attempts before giving up.
        cooldown_sec : Minimum seconds between successive restarts.
        """
        with self._lock:
            self._components[name] = _ComponentRecord(
                name         = name,
                is_alive     = is_alive,
                restart      = restart,
                max_restarts = max_restarts,
                cooldown_sec = cooldown_sec,
            )
        logger.debug("Watchdog: registered component %r.", name)

    def unregister(self, name: str) -> None:
        """Remove a component from watchdog monitoring."""
        with self._lock:
            self._components.pop(name, None)

    def start(self) -> None:
        """Start the background monitoring loop."""
        self._stop_event.clear()
        if not self._thread.is_alive():
            self._thread = threading.Thread(
                target = self._run, name="noha-watchdog", daemon=True,
            )
        self._thread.start()
        logger.info("ComponentWatchdog started (interval=%.0f s).", WATCH_INTERVAL_SEC)

    def stop(self) -> None:
        """Stop the monitoring loop cleanly."""
        self._stop_event.set()
        self._thread.join(timeout=WATCH_INTERVAL_SEC + 2)
        logger.info("ComponentWatchdog stopped.")

    def status(self) -> dict[str, dict]:
        """Return a snapshot of all component health stats."""
        with self._lock:
            return {
                name: {
                    "alive":     rec.is_alive(),
                    "restarts":  rec.restart_count,
                    "disabled":  rec.disabled,
                }
                for name, rec in self._components.items()
            }

    # ------------------------------------------------------------------
    # Background loop
    # ------------------------------------------------------------------

    def _run(self) -> None:
        logger.debug("ComponentWatchdog loop started.")
        while not self._stop_event.is_set():
            self._check_all()
            self._stop_event.wait(timeout=WATCH_INTERVAL_SEC)
        logger.debug("ComponentWatchdog loop exited.")

    def _check_all(self) -> None:
        with self._lock:
            components = list(self._components.values())

        for rec in components:
            if rec.disabled:
                continue
            try:
                alive = rec.is_alive()
            except Exception as exc:
                logger.warning("Watchdog: is_alive() failed for %r: %s", rec.name, exc)
                alive = False

            if not alive:
                self._handle_dead(rec)

    def _handle_dead(self, rec: _ComponentRecord) -> None:
        now = time.monotonic()

        # Cooldown guard
        since_last = now - rec.last_restart_ts
        if since_last < rec.cooldown_sec:
            logger.debug(
                "Watchdog: %r dead but in cooldown (%.1f s remaining).",
                rec.name, rec.cooldown_sec - since_last,
            )
            return

        # Max restarts guard
        if rec.restart_count >= rec.max_restarts:
            logger.critical(
                "Watchdog: %r has crashed %d times — giving up. "
                "Manual intervention required.",
                rec.name, rec.max_restarts,
            )
            rec.disabled = True
            return

        logger.warning(
            "Watchdog: %r thread dead — restarting (attempt %d/%d).",
            rec.name, rec.restart_count + 1, rec.max_restarts,
        )
        try:
            rec.restart()
            rec.restart_count  += 1
            rec.last_restart_ts = now
            logger.info("Watchdog: %r restarted successfully.", rec.name)
        except Exception as exc:
            logger.error(
                "Watchdog: restart of %r failed: %s",
                rec.name, exc, exc_info=True,
            )
            rec.restart_count  += 1
            rec.last_restart_ts = now


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

watchdog = ComponentWatchdog()
