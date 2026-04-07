"""
replay_skill.py
---------------
Phase 12: Replay previous commands by voice.

Accepted trigger phrases (case-insensitive, after strip):
  "do that again"
  "repeat that"
  "repeat last"
  "repeat last task"
  "repeat previous"
  "repeat previous task"
  "again"

Multi-level replay:
  "repeat last 2"        → re-executes the last 2 replayable commands
  "repeat last 3 commands"

Design decisions
-----------------
1. Injected executor, not imported
   ReplaySkill receives the SkillExecutor via set_executor() instead of
   importing it, preventing a circular import (executor → skills → executor).

2. Injected history, not imported singleton
   The HistoryManager is also injected.  This makes ReplaySkill fully
   testable in isolation with a mock history.

3. TTS confirmation before replay
   Before executing, the skill announces what it is about to replay.
   The TTS worker is optional; if absent, the confirmation is only returned
   as a string (the pipeline will display it on screen / in the UI).

4. Safety is enforced by HistoryManager.recent(skip_unsafe=True)
   ReplaySkill never inspects or modifies the safety flag — it only ever
   requests replayable entries.  The safety boundary lives in one place.

5. Replay does NOT record itself
   The re-executed command is sent directly to executor.execute() and the
   result returned without re-recording in history.  This prevents a "replay
   of a replay" chain that would clog the history with noise.
"""

import logging
import re
from typing import Optional

from noha.skills.base_skill import BaseSkill
from noha.config.config_manager import config

logger = logging.getLogger("noha.skills.replay")

# ---------------------------------------------------------------------------
# Trigger phrases
# ---------------------------------------------------------------------------

_SINGLE_TRIGGERS: frozenset[str] = frozenset({
    "do that again",
    "repeat that",
    "repeat last",
    "repeat last task",
    "repeat previous",
    "repeat previous task",
    "again",
    "redo that",
    "redo last",
})

# Matches "repeat last <N>" or "repeat last <N> commands/tasks"
_MULTI_RE = re.compile(
    r"repeat\s+(?:last\s+)?(\d+)\s*(?:commands?|tasks?|things?)?$"
)


# ---------------------------------------------------------------------------
# ReplaySkill
# ---------------------------------------------------------------------------

class ReplaySkill(BaseSkill):
    """
    Replays the last N commands from the history log.

    This skill is registered at priority 2 (just after ShutdownSkill, before
    all content skills) so it intercepts replay requests before anything else.
    """

    def __init__(self) -> None:
        self._executor  = None   # SkillExecutor — injected by SkillExecutor
        self._history   = None   # HistoryManager — injected by SkillExecutor
        self._tts       = None   # TTSWorker (optional) — for pre-replay announcement

    # ------------------------------------------------------------------
    # Injection API
    # ------------------------------------------------------------------

    def set_executor(self, executor) -> None:
        self._executor = executor

    def set_history(self, history_manager) -> None:
        self._history = history_manager

    def set_tts(self, tts_worker) -> None:
        self._tts = tts_worker

    # ------------------------------------------------------------------
    # BaseSkill interface
    # ------------------------------------------------------------------

    def can_handle(self, text: str) -> bool:
        if not config.is_feature_enabled("history_enabled"):
            return False
        # Single replay
        if text in _SINGLE_TRIGGERS:
            return True
        # Multi-level: "repeat last 2"
        if _MULTI_RE.match(text):
            return True
        # Partial match for convenience: "repeat last command"
        if text.startswith("repeat last") or text.startswith("repeat previous"):
            return True
        return False

    def execute(self, text: str) -> str:
        if not config.is_feature_enabled("history_enabled"):
            return "Command history is disabled."

        if self._history is None:
            logger.error("ReplaySkill: HistoryManager not injected.")
            return "I can't access my command history right now."

        if self._executor is None:
            logger.error("ReplaySkill: SkillExecutor not injected.")
            return "I can't replay commands right now — executor not available."

        # Determine how many commands to replay
        n = self._parse_count(text)
        entries = self._history.recent(n=n, skip_unsafe=True)

        if not entries:
            return "I don't have any previous commands to repeat."

        if n == 1:
            return self._replay_one(entries[0])
        else:
            return self._replay_many(entries)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_count(text: str) -> int:
        """Extract the number of commands to replay from the utterance."""
        m = _MULTI_RE.match(text)
        if m:
            n = int(m.group(1))
            return max(1, min(n, 5))  # cap at 5 for safety
        return 1

    def _announce(self, message: str) -> None:
        """Speak the pre-replay confirmation via TTS if available."""
        if self._tts:
            try:
                self._tts.speak(message)
            except Exception as exc:
                logger.warning("ReplaySkill TTS announce failed: %s", exc)

    def _replay_one(self, entry) -> str:
        """Announce and replay a single history entry."""
        announcement = f"Repeating last action: {entry.short_desc()}."
        logger.info("ReplaySkill: replaying %r (skill=%s).", entry.command, entry.skill)
        self._announce(announcement)

        try:
            response = self._executor.execute(entry.command)
            logger.info("ReplaySkill: result — %r", response[:120])
            # Return the announcement + result so the pipeline shows both
            return f"{announcement}\n{response}"
        except Exception as exc:
            logger.error("ReplaySkill: replay execution failed: %s", exc)
            return f"I tried to repeat '{entry.short_desc()}' but something went wrong."

    def _replay_many(self, entries: list) -> str:
        """Announce and replay multiple history entries in order (oldest first)."""
        count   = len(entries)
        preview = ", ".join(f'"{e.short_desc()}"' for e in entries[:3])
        summary_msg = f"Replaying {count} commands: {preview}."
        logger.info("ReplaySkill: replaying %d commands.", count)
        self._announce(summary_msg)

        results = []
        # entries are newest-first from recent(); reverse to replay oldest first
        for entry in reversed(entries):
            try:
                resp = self._executor.execute(entry.command)
                results.append(f"• {entry.short_desc()}: {resp}")
                logger.info("ReplaySkill: replayed %r → %r", entry.command[:60], resp[:60])
            except Exception as exc:
                results.append(f"• {entry.short_desc()}: [error: {exc}]")
                logger.error("ReplaySkill: error replaying %r: %s", entry.command[:60], exc)

        return summary_msg + "\n" + "\n".join(results)
