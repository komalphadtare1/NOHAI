"""
memory_skill.py
---------------
Phase 7: Voice interface for the persistent memory store.

Allows users to store, retrieve, search, and delete personal notes and
preferences using natural spoken language.

Supported commands (examples)
------------------------------
  "remember that my favorite app is Spotify"
      → saves key="favorite_app", value="Spotify", tag=["preference"]

  "remember my home city is London"
      → saves key="home_city", value="London"

  "make a note call the dentist on Friday"
      → saves key="note_<timestamp>", value="call the dentist on Friday", tag=["note"]

  "what do you remember about me"
      → lists all stored entries

  "what do you remember about favorite"
      → searches for entries matching "favorite"

  "do you know my favorite app"
      → retrieves value for "favorite app"

  "forget my favorite app"
  "forget favorite app"
      → deletes entry "favorite_app"

  "forget everything"
      → clears all memory (asks for confirmation via response)

Architecture decisions
-----------------------
- All NLP is pure keyword / regex matching — no external dependency.
- The skill stores preferences tagged "preference" and free-form notes
  tagged "note" so the AI engine can filter by category when building context.
- "Forget everything" deletes immediately (no second confirmation required
  because memory is just a convenience store, not critical state).
"""

import re
import logging
from datetime import datetime

from noha.skills.base_skill import BaseSkill
from noha.core.memory_manager import memory
from noha.config.config_manager import config

logger = logging.getLogger("noha.skills.memory")

# ------------------------------------------------------------------
# Intent patterns (applied to lowercased text)
# ------------------------------------------------------------------

# SAVE patterns
_REMEMBER_THAT  = re.compile(
    r"remember (?:that |my |that my )?(.+?) is (.+)"
)
_NOTE_PATTERN   = re.compile(
    r"(?:make a note|note that|remember) (.+)"
)

# READ patterns
_RECALL_ABOUT   = re.compile(
    r"what do you (?:remember|know) (?:about|of) (.+)"
)
_RECALL_KEY     = re.compile(
    r"(?:do you know|what is|tell me) (?:my |the )?(.+)"
)

# DELETE patterns
_FORGET_ALL     = re.compile(r"forget everything|clear (?:all )?memory|delete all memory")
_FORGET_KEY     = re.compile(r"forget (?:my |the )?(.+)")

# Trigger verbs (used in can_handle)
_TRIGGER_WORDS = (
    "remember", "make a note", "note that",
    "what do you remember", "what do you know",
    "do you know my", "forget",
    "recall", "what is my",
    "show memory", "list memory",
    "delete memory", "clear memory",
)


class MemorySkill(BaseSkill):
    """
    Voice-command interface to MemoryManager.
    Priority: 8 (just below ToggleSkill at 5, before all other skills).
    """

    def can_handle(self, text: str) -> bool:
        if not config.is_feature_enabled("memory_enabled"):
            return False
        return any(t in text for t in _TRIGGER_WORDS)

    def execute(self, text: str) -> str:
        if not config.is_feature_enabled("memory_enabled"):
            return "Memory is disabled. Say 'enable memory' to turn it on."

        # ---- SAVE: "remember that X is Y" ----
        m = _REMEMBER_THAT.search(text)
        if m:
            return self._handle_save_kv(m.group(1).strip(), m.group(2).strip())

        # ---- NOTE: "make a note X" ----
        if text.startswith("make a note") or text.startswith("note that"):
            m2 = _NOTE_PATTERN.search(text)
            if m2:
                return self._handle_save_note(m2.group(1).strip())

        # ---- FORGET ALL ----
        if _FORGET_ALL.search(text):
            return self._handle_forget_all()

        # ---- FORGET key ----
        m3 = _FORGET_KEY.search(text)
        if m3 and "everything" not in text:
            return self._handle_forget(m3.group(1).strip())

        # ---- RECALL about query ----
        m4 = _RECALL_ABOUT.search(text)
        if m4:
            return self._handle_recall_search(m4.group(1).strip())

        # ---- RECALL specific key ("do you know my X") ----
        m5 = _RECALL_KEY.search(text)
        if m5:
            return self._handle_recall_key(m5.group(1).strip())

        # ---- LIST ALL ----
        if "show memory" in text or "list memory" in text:
            return self._handle_list_all()

        return "I didn't fully understand that memory command. Try 'remember that X is Y' or 'forget X'."

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------

    def _handle_save_kv(self, raw_key: str, value: str) -> str:
        """Store a named preference."""
        key = _to_key(raw_key)
        tag = "preference"
        memory.save(key, value, tags=[tag])
        logger.info("MemorySkill: saved %r = %r", key, value)
        return f"Got it, I'll remember that your {raw_key} is {value}."

    def _handle_save_note(self, text: str) -> str:
        """Store a free-form note with a timestamp-based key."""
        ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
        key = f"note_{ts}"
        memory.save(key, text, tags=["note"])
        logger.info("MemorySkill: saved note %r = %r", key, text)
        return f"Note saved: \"{text}\"."

    def _handle_recall_search(self, query: str) -> str:
        """Search memory entries by keyword."""
        if query.strip() in ("me", "everything", "all", "anything"):
            return self._handle_list_all()

        results = memory.search(query)
        if not results:
            return f"I don't have anything stored about \"{query}\"."

        lines = [f"Here's what I remember about \"{query}\":"]
        for k, v in list(results.items())[:8]:
            lines.append(f"  {k.replace('_', ' ')} = {v['value']}")
        return "\n".join(lines)

    def _handle_recall_key(self, raw_key: str) -> str:
        """Retrieve a specific stored value, trying multiple key variants."""
        # Try variants in order: exact → prefixed with 'my_'
        candidates = [
            _to_key(raw_key),
            _to_key("my_" + raw_key),
        ]
        # Also try memory.search for loose matching
        for key in candidates:
            val = memory.get(key)
            if val is not None:
                display = key.replace("_", " ")
                return f"Your {display} is {val}."

        # Fallback: search
        results = memory.search(raw_key)
        if results:
            k, v = next(iter(results.items()))
            return f"Your {k.replace('_', ' ')} is {v['value']}."

        return f"I don't have anything stored for \"{raw_key}\"."

    def _handle_forget(self, raw_key: str) -> str:
        """Delete a specific stored entry, trying multiple key variants."""
        for key in [_to_key(raw_key), _to_key("my_" + raw_key)]:
            if memory.delete(key):
                return f"Done — I've forgotten your {raw_key.replace('_', ' ')}."
        # Fallback: search and delete first match
        results = memory.search(raw_key)
        if results:
            k = next(iter(results))
            memory.delete(k)
            return f"Done — I've forgotten your {k.replace('_', ' ')}."
        return f"I didn't find anything stored for \"{raw_key}\"."

    def _handle_forget_all(self) -> str:
        """Clear the entire memory store."""
        count = memory.clear_all()
        return f"Memory cleared — removed {count} stored item(s)."

    def _handle_list_all(self) -> str:
        """List every stored memory entry."""
        all_entries = memory.list_all()
        if not all_entries:
            return "I don't have anything stored yet."

        lines = [f"I have {len(all_entries)} item(s) in memory:"]
        for k, v in sorted(all_entries.items()):
            tag_str = f" [{', '.join(v['tags'])}]" if v.get("tags") else ""
            lines.append(f"  {k.replace('_', ' ')} = {v['value']}{tag_str}")
        return "\n".join(lines[:20])  # cap display at 20


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_key(phrase: str) -> str:
    """Convert a spoken phrase to a normalised memory key slug."""
    return phrase.strip().lower().replace(" ", "_").replace("-", "_")
