"""
history_manager.py
------------------
Phase 12: Command History & Replay — stores every successful skill execution
in a rolling, persistent log and exposes replay capabilities to ReplaySkill.

Design decisions
-----------------
1. Recorded at the executor level, not inside each skill
   SkillExecutor.execute() is the single choke point.  Recording there means
   zero changes to any individual skill and guarantees every routed command is
   captured, including AI-fallback responses.

2. Persistent JSON ring buffer
   History is stored in data/command_history.json as an ordered list.
   On startup the log is restored so "do that again" works after a restart.
   Ring size is capped at MAX_HISTORY to prevent unbounded growth.

3. Safety allowlist — NOT denylist
   Rather than trying to enumerate all dangerous commands, only commands
   whose text matches an ALLOWED pattern are replayable.  Anything that is
   not explicitly allowed is silently skipped for replay.  This is the
   correct security posture for a system that may receive LLM-generated text.

4. Thread-safety
   A threading.RLock protects the in-memory list and dirty flag, consistent
   with MemoryManager and AutomationEngine.

5. HistoryEntry is a frozen dataclass
   Immutable after creation — safe to pass across threads without copying.
"""

import json
import logging
import threading
import re
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from noha.config.config_manager import config

logger = logging.getLogger("noha.history_manager")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_HISTORY_PATH = Path(__file__).parent.parent.parent / "data" / "command_history.json"
MAX_HISTORY   = 20   # rolling window size

# Commands whose normalised text matches this pattern are SAFE to replay.
# Add new safe action prefixes here.  Everything else is blocked.
_REPLAYABLE_PATTERNS = re.compile(
    r"^("
    r"play\b|"
    r"search\b|"
    r"open\b|"
    r"launch\b|"
    r"start\b|"
    r"volume\b|"
    r"set volume\b|"
    r"mute\b|"
    r"unmute\b|"
    r"pause\b|"
    r"resume\b|"
    r"next\b|"
    r"previous\b|"
    r"go to\b|"
    r"navigate\b|"
    r"visit\b"
    r")"
)

# Commands that are NEVER safe to replay, regardless of the above.
_UNSAFE_PATTERNS = re.compile(
    r"(shutdown|exit noha|stop listening|goodbye noha|quit noha|"
    r"turn off noha|delete|remove|clear all|format|install|uninstall)"
)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HistoryEntry:
    """
    One recorded command execution.

    Attributes
    ----------
    command   : Normalised (lowercased) command text as executed.
    response  : The skill response string that was returned.
    skill     : Class name of the skill that handled it (may be empty for AI).
    timestamp : ISO-8601 UTC timestamp string.
    replayable: Whether this entry may be replayed via ReplaySkill.
    """
    command:   str
    response:  str
    skill:     str
    timestamp: str
    replayable: bool

    def short_desc(self) -> str:
        """Human-readable label for TTS: 'playing relaxing music on youtube'."""
        return self.command[:80]


# ---------------------------------------------------------------------------
# HistoryManager
# ---------------------------------------------------------------------------

class HistoryManager:
    """
    Thread-safe, persistent rolling command history.

    Usage
    -----
        from noha.core.history_manager import history

        # Record an execution (called by SkillExecutor)
        history.record(command="play jazz on youtube",
                       response="Searching YouTube for jazz.",
                       skill="YouTubeSkill")

        # Retrieve entries for replay
        last = history.last()                  # most recent replayable entry
        entries = history.recent(n=5)          # last N replayable entries
        all_entries = history.all_entries()    # all (including non-replayable)
    """

    def __init__(self, path: Path = _HISTORY_PATH) -> None:
        self._path   = path
        self._lock   = threading.RLock()
        self._log:   list[HistoryEntry] = []
        self._dirty  = False
        self._timer: Optional[threading.Timer] = None
        self._load()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def record(
        self,
        command:  str,
        response: str = "",
        skill:    str = "",
    ) -> Optional[HistoryEntry]:
        """
        Save a command execution to the history log.

        Parameters
        ----------
        command  : The normalised command text (lowercased).
        response : The skill's return string.
        skill    : Name of the skill class that executed it.

        Returns
        -------
        HistoryEntry or None if history is disabled or the command is unsafe.
        """
        if not config.is_feature_enabled("history_enabled"):
            return None

        cmd = command.strip().lower()
        safe = _is_replayable(cmd)
        entry = HistoryEntry(
            command    = cmd,
            response   = response[:200],
            skill      = skill,
            timestamp  = _now_iso(),
            replayable = safe,
        )

        with self._lock:
            self._log.append(entry)
            # Trim to rolling window
            if len(self._log) > MAX_HISTORY:
                self._log = self._log[-MAX_HISTORY:]
            self._mark_dirty()

        logger.info(
            "History recorded: %r (skill=%s, replayable=%s)",
            cmd[:60], skill or "AI", safe,
        )
        return entry

    def clear(self) -> int:
        """Delete all history. Returns count removed."""
        with self._lock:
            count = len(self._log)
            self._log.clear()
            self._mark_dirty()
        logger.warning("History cleared — %d entries removed.", count)
        return count

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def last(self, skip_unsafe: bool = True) -> Optional[HistoryEntry]:
        """
        Return the most recent entry.

        Parameters
        ----------
        skip_unsafe : If True, only return a replayable entry.
        """
        with self._lock:
            entries = list(self._log)
        for entry in reversed(entries):
            if skip_unsafe and not entry.replayable:
                continue
            return entry
        return None

    def recent(self, n: int = 5, skip_unsafe: bool = True) -> list[HistoryEntry]:
        """
        Return the last `n` entries (newest first).

        Parameters
        ----------
        n           : Maximum number of entries.
        skip_unsafe : If True, only include replayable entries.
        """
        with self._lock:
            entries = list(self._log)
        filtered = [e for e in reversed(entries) if not skip_unsafe or e.replayable]
        return filtered[:n]

    def all_entries(self) -> list[HistoryEntry]:
        """Return all entries in chronological order (oldest first)."""
        with self._lock:
            return list(self._log)

    def __len__(self) -> int:
        with self._lock:
            return len(self._log)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def flush(self) -> None:
        """Force an immediate disk write."""
        with self._lock:
            self._save_now()

    def _load(self) -> None:
        if not self._path.exists():
            logger.debug("History file not found — starting with empty log.")
            return
        try:
            with open(self._path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            with self._lock:
                self._log = [HistoryEntry(**item) for item in raw if isinstance(item, dict)]
            logger.debug("History loaded: %d entries from %s.", len(self._log), self._path)
        except Exception as exc:
            logger.error("Failed to load history: %s — starting fresh.", exc)

    def _save_now(self) -> None:
        """Write log to disk (must hold self._lock)."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "w", encoding="utf-8") as fh:
                json.dump([asdict(e) for e in self._log], fh, indent=2)
            self._dirty = False
            logger.debug("History flushed to %s (%d entries).", self._path, len(self._log))
        except OSError as exc:
            logger.error("Failed to save history: %s", exc)

    def _mark_dirty(self) -> None:
        """Debounced async save — groups rapid writes into one disk op."""
        self._dirty = True
        if self._timer and self._timer.is_alive():
            self._timer.cancel()
        self._timer = threading.Timer(2.0, self._deferred_save)
        self._timer.daemon = True
        self._timer.start()

    def _deferred_save(self) -> None:
        with self._lock:
            if self._dirty:
                self._save_now()


# ---------------------------------------------------------------------------
# Safety helpers
# ---------------------------------------------------------------------------

def _is_replayable(command: str) -> bool:
    """Return True iff the command is safe to replay automatically."""
    if _UNSAFE_PATTERNS.search(command):
        return False
    return bool(_REPLAYABLE_PATTERNS.match(command))


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

history = HistoryManager()
