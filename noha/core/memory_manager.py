"""
memory_manager.py
-----------------
Phase 7: Persistent, thread-safe key-value memory store.

Stores user preferences, explicit notes, and tagged data in a single
JSON file (data/memory.json).  All operations are protected by a
threading.RLock, so the pipeline thread and automation engine can both
read/write safely.

Design decisions
----------------
1. JSON over SQLite
   The memory store is intentionally simple: a flat key→{value, tags, ts}
   dictionary.  JSON is human-editable, zero-dependency, and fast enough
   for hundreds of entries.  If the project ever needs full-text search
   or tens of thousands of entries, swapping to SQLite is a one-file change.

2. Lazy auto-save
   Every write marks the store dirty and schedules a background flush
   (via a short debounce timer).  This groups rapid successive writes
   (e.g. a bulk "remember" command) into a single disk write.

3. Tagged entries
   Each entry carries an optional list of string tags so skills can query
   by category: memory.list_by_tag("preference"), memory.list_by_tag("note").

4. Immutable read snapshot
   `list_all()` returns a deep copy dict so callers cannot accidentally
   mutate stored state.

5. Safe-import singleton
   The module-level `memory` instance is the single shared object.  Skills
   import it directly:  `from noha.core.memory_manager import memory`
"""

import json
import copy
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("noha.memory_manager")

_MEMORY_PATH = Path(__file__).parent.parent.parent / "data" / "memory.json"


class MemoryManager:
    """
    Thread-safe persistent key-value memory store.

    Each entry is stored as:
    {
        "value": <any JSON-serialisable value>,
        "tags":  [<str>, ...],
        "ts":    "2026-04-07T22:00:00Z"   (ISO-8601 UTC)
    }

    Usage
    -----
        from noha.core.memory_manager import memory

        memory.save("favorite_app", "Spotify", tags=["preference"])
        val = memory.get("favorite_app")          # → "Spotify"
        memory.delete("favorite_app")
        all_entries = memory.list_all()
    """

    def __init__(self, path: Path = _MEMORY_PATH) -> None:
        self._path  = path
        self._lock  = threading.RLock()
        self._data: dict[str, dict] = {}
        self._dirty = False
        self._save_timer: Optional[threading.Timer] = None
        self._load()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save(
        self,
        key:   str,
        value: Any,
        tags:  list[str] | None = None,
    ) -> None:
        """
        Store value under key, overwriting any existing entry.

        Parameters
        ----------
        key   : Unique identifier (lowercase slugs recommended).
        value : Any JSON-serialisable value.
        tags  : Optional category labels, e.g. ["preference", "app"].
        """
        key = _normalise_key(key)
        entry = {
            "value": value,
            "tags":  tags or [],
            "ts":    _now_iso(),
        }
        with self._lock:
            self._data[key] = entry
            self._mark_dirty()
        logger.info("Memory: saved %r = %r (tags=%s)", key, value, tags or [])

    def get(self, key: str, default: Any = None) -> Any:
        """Return the stored value for key, or default if absent."""
        key = _normalise_key(key)
        with self._lock:
            entry = self._data.get(key)
        if entry is None:
            return default
        return entry["value"]

    def get_entry(self, key: str) -> Optional[dict]:
        """Return the full entry dict (including tags and timestamp)."""
        key = _normalise_key(key)
        with self._lock:
            entry = self._data.get(key)
        return copy.deepcopy(entry) if entry is not None else None

    def delete(self, key: str) -> bool:
        """
        Remove key from memory.

        Returns True if the key existed and was removed, False otherwise.
        """
        key = _normalise_key(key)
        with self._lock:
            if key not in self._data:
                return False
            del self._data[key]
            self._mark_dirty()
        logger.info("Memory: deleted %r", key)
        return True

    def list_all(self) -> dict[str, dict]:
        """Return a deep-copy snapshot of all entries."""
        with self._lock:
            return copy.deepcopy(self._data)

    def list_by_tag(self, tag: str) -> dict[str, dict]:
        """Return all entries whose tags list contains the given tag."""
        with self._lock:
            return {
                k: copy.deepcopy(v)
                for k, v in self._data.items()
                if tag in v.get("tags", [])
            }

    def search(self, query: str) -> dict[str, dict]:
        """
        Case-insensitive substring search across keys and string values.
        Returns a dict of matching key → entry.
        """
        q = query.lower()
        results: dict[str, dict] = {}
        with self._lock:
            for k, v in self._data.items():
                val_str = str(v.get("value", "")).lower()
                if q in k or q in val_str:
                    results[k] = copy.deepcopy(v)
        return results

    def clear_all(self) -> int:
        """Delete every entry. Returns the number of entries removed."""
        with self._lock:
            count = len(self._data)
            self._data.clear()
            self._mark_dirty()
        logger.warning("Memory: cleared all %d entries.", count)
        return count

    def flush(self) -> None:
        """Force an immediate disk write (skips debounce)."""
        with self._lock:
            self._save_now()

    # ------------------------------------------------------------------
    # Context summary for AI engine
    # ------------------------------------------------------------------

    def build_ai_context(self, max_entries: int = 10) -> str:
        """
        Return a compact plaintext summary of the most recent memory
        entries, suitable for prepending to the AI system prompt.

        Example output
        --------------
            User memory:
              - favorite_app = Spotify  [preference]
              - home_city = London  [preference]
              - note_01 = Call dentist on Friday  [note]
        """
        with self._lock:
            entries = sorted(
                self._data.items(),
                key=lambda kv: kv[1].get("ts", ""),
                reverse=True,
            )[:max_entries]

        if not entries:
            return ""

        lines = ["User memory:"]
        for k, v in entries:
            tag_str = f"  [{', '.join(v['tags'])}]" if v.get("tags") else ""
            lines.append(f"  - {k} = {v['value']}{tag_str}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Read memory.json from disk; start with empty store on error."""
        if not self._path.exists():
            logger.debug("Memory file not found — starting with empty store.")
            return
        try:
            with open(self._path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            with self._lock:
                self._data = loaded
            logger.debug("Memory loaded: %d entries from %s.", len(self._data), self._path)
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("Failed to load memory file: %s — starting fresh.", exc)

    def _save_now(self) -> None:
        """Write _data to disk (must be called with self._lock held)."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "w", encoding="utf-8") as fh:
                json.dump(self._data, fh, indent=2, ensure_ascii=False)
            self._dirty = False
            logger.debug("Memory flushed to %s (%d entries).", self._path, len(self._data))
        except OSError as exc:
            logger.error("Failed to save memory: %s", exc)

    def _mark_dirty(self) -> None:
        """Schedule a deferred save 2 s after the last write (debounce)."""
        self._dirty = True
        # Cancel any existing pending save
        if self._save_timer and self._save_timer.is_alive():
            self._save_timer.cancel()
        self._save_timer = threading.Timer(2.0, self._deferred_save)
        self._save_timer.daemon = True
        self._save_timer.start()

    def _deferred_save(self) -> None:
        with self._lock:
            if self._dirty:
                self._save_now()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalise_key(key: str) -> str:
    """Convert spoken key to a safe slug: lowercase, spaces→underscore."""
    return key.strip().lower().replace(" ", "_").replace("-", "_")


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

memory = MemoryManager()
