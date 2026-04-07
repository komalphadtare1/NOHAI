"""
suggestion_engine.py
---------------------
Phase 10: Proactive Suggestion System.

The engine runs a low-priority daemon thread that periodically analyses
user behaviour and generates context-aware suggestions.  Suggestions are
delivered via a callback (which main.py wires to TTS + UI queue).

Architecture
------------

    SuggestionEngine
        │
        ├── CommandTracker         (rolling command-frequency log)
        │
        ├── Rule evaluators        (each returns Optional[Suggestion])
        │   ├── FrequentAppRule    – opens Spotify/app at usual time
        │   ├── IdleRule           – no activity for extended period
        │   └── RepeatPatternRule  – same command used many times
        │
        └── Anti-spam guard        (suggestion cooldown + deduplication)

Design decisions
-----------------
1. Rules are plain functions / small classes — zero framework needed.
   Adding a new rule is a 10-line addition to _RULES and the evaluator list.

2. CommandTracker is separate from MemoryManager.
   The suggestion engine needs fine-grained timestamps per command class;
   MemoryManager is a key-value store with no built-in time-binning.
   CommandTracker is RAM-only (not persisted) to avoid coupling.

3. Suggestions are delivered via a callback, not a direct UI import.
   main.py injects a callback that posts to the ui_queue and speaks via TTS.
   This keeps the engine fully decoupled from the UI layer.

4. Anti-spam: two-level guard.
   a. Per-suggestion cooldown: the same suggestion text will not be repeated
      within SUGGESTION_COOLDOWN_MINUTES minutes.
   b. Global cooldown: at most one suggestion per GLOBAL_COOLDOWN_MINUTES.

5. User response is handled in the pipeline via ShortCircuitSkill hook.
   When the user says "yes" after a suggestion, the pending action is
   executed.  "no" clears the pending state.  This is wired by main.py.

Config
------
    "suggestions_enabled": true   (in settings.json / ConfigManager)
"""

import logging
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional

from noha.config.config_manager import config

logger = logging.getLogger("noha.suggestion_engine")

# ---------------------------------------------------------------------------
# Tuning constants
# ---------------------------------------------------------------------------

LOOP_INTERVAL_SEC         = 120   # check every 2 minutes
GLOBAL_COOLDOWN_MIN       = 12    # at most 1 suggestion per 12 minutes
PER_SUGGESTION_COOLDOWN_H = 3     # same suggestion text: wait 3 hours
IDLE_THRESHOLD_MIN        = 8     # suggest after 8 minutes of silence
FREQUENT_APP_MIN_USES     = 3     # need 3 opens in same hour-block to suggest
REPEAT_CMD_THRESHOLD      = 4     # 4+ identical commands → suggest automation
HOUR_BLOCK_WIDTH          = 2     # ±1 hour tolerance for time-of-day matching
HISTORY_WINDOW_HOURS      = 72    # look back up to 3 days for patterns


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Suggestion:
    """
    A single proactive suggestion ready to show and speak.

    Attributes
    ----------
    text   : Full human-readable suggestion string.
    action : Skill action to execute if user confirms (may be empty).
    params : Params for the action (may be empty).
    key    : Deduplication key — same key will not fire within cooldown window.
    """
    text:   str
    action: str = ""
    params: str = ""
    key:    str = ""   # defaults to text if not set

    def dedup_key(self) -> str:
        return self.key or self.text


@dataclass
class CommandRecord:
    """One logged command with a timestamp."""
    command:   str
    timestamp: float   # time.monotonic() epoch


# ---------------------------------------------------------------------------
# CommandTracker
# ---------------------------------------------------------------------------

class CommandTracker:
    """
    Thread-safe rolling log of recent commands.

    Stores the last MAX_ENTRIES commands with wall-clock timestamps
    so rules can detect frequency, time-of-day patterns, and repetition.
    """

    MAX_ENTRIES = 500

    def __init__(self) -> None:
        self._lock    = threading.Lock()
        self._log: deque[CommandRecord] = deque(maxlen=self.MAX_ENTRIES)
        self._last_command_time: float = time.time()   # wall-clock

    def record(self, command: str) -> None:
        """Log a command.  Call this from the pipeline after every execution."""
        with self._lock:
            self._log.append(CommandRecord(
                command   = command.strip().lower(),
                timestamp = time.time(),
            ))
            self._last_command_time = time.time()
        logger.debug("CommandTracker: recorded %r (%d total).", command[:60], len(self._log))

    def recent(self, hours: float = HISTORY_WINDOW_HOURS) -> list[CommandRecord]:
        """Return all records newer than `hours` hours ago."""
        cutoff = time.time() - hours * 3600
        with self._lock:
            return [r for r in self._log if r.timestamp >= cutoff]

    def idle_minutes(self) -> float:
        """Minutes since the last recorded command (wall-clock)."""
        with self._lock:
            return (time.time() - self._last_command_time) / 60.0


# ---------------------------------------------------------------------------
# Rule helpers
# ---------------------------------------------------------------------------

def _extract_app_name(command: str) -> Optional[str]:
    """Return the app name from 'open <app>' commands, else None."""
    for prefix in ("open ", "launch ", "start ", "run "):
        if command.startswith(prefix):
            return command[len(prefix):].strip() or None
    return None


def _hour_block(ts: float) -> int:
    """Map a unix timestamp to a 2-hour block (0-11)."""
    return datetime.fromtimestamp(ts).hour // HOUR_BLOCK_WIDTH


def _current_hour_block() -> int:
    return datetime.now().hour // HOUR_BLOCK_WIDTH


# ---------------------------------------------------------------------------
# Individual rules
# ---------------------------------------------------------------------------

class FrequentAppRule:
    """
    If the user opens a specific app ≥N times at this hour-of-day block,
    suggest opening it now.
    """

    def evaluate(self, tracker: CommandTracker) -> Optional[Suggestion]:
        records    = tracker.recent(hours=HISTORY_WINDOW_HOURS)
        cur_block  = _current_hour_block()

        # Count (app, hour_block) occurrences
        counts: dict[tuple[str, int], int] = defaultdict(int)
        for rec in records:
            app = _extract_app_name(rec.command)
            if app:
                blk = _hour_block(rec.timestamp)
                counts[(app, blk)] += 1

        # Find apps that are frequently opened at THIS hour block
        candidates = [
            (app, cnt)
            for (app, blk), cnt in counts.items()
            if blk == cur_block and cnt >= FREQUENT_APP_MIN_USES
        ]
        if not candidates:
            return None

        # Pick the most frequent
        app_name, _ = max(candidates, key=lambda t: t[1])
        hour_label  = f"{_current_hour_block() * HOUR_BLOCK_WIDTH:02d}:00"

        return Suggestion(
            text   = f"You usually open {app_name.title()} around {hour_label}. Want me to open it?",
            action = "open_app",
            params = app_name,
            key    = f"freq_app_{app_name}",
        )


class IdleRule:
    """
    If the assistant has been idle for a while, offer a helpful nudge.
    """

    _NUDGES = [
        ("What would you like to do? I can search the web, play music, or answer questions.", "", ""),
        ("You've been quiet for a while. Say a command or ask me anything!", "", ""),
        ("Still here! Try saying 'what can you do' for a list of commands.", "", ""),
    ]
    _nudge_idx = 0

    def evaluate(self, tracker: CommandTracker) -> Optional[Suggestion]:
        if tracker.idle_minutes() < IDLE_THRESHOLD_MIN:
            return None

        nudge = self._NUDGES[self.__class__._nudge_idx % len(self._NUDGES)]
        self.__class__._nudge_idx += 1

        return Suggestion(
            text   = nudge[0],
            action = nudge[1],
            params = nudge[2],
            key    = "idle_nudge",
        )


class RepeatPatternRule:
    """
    If the user has run the exact same command ≥N times total,
    suggest creating an automation rule for it.
    """

    def evaluate(self, tracker: CommandTracker) -> Optional[Suggestion]:
        records = tracker.recent(hours=HISTORY_WINDOW_HOURS)

        freq: dict[str, int] = defaultdict(int)
        for rec in records:
            # Only consider non-trivial commands (skip tiny keywords)
            if len(rec.command) > 4:
                freq[rec.command] += 1

        # Find any command used frequently enough to automate
        heavy_hitters = [
            (cmd, cnt) for cmd, cnt in freq.items()
            if cnt >= REPEAT_CMD_THRESHOLD
        ]
        if not heavy_hitters:
            return None

        cmd_text, cnt = max(heavy_hitters, key=lambda t: t[1])
        return Suggestion(
            text   = (
                f"I've noticed you say \"{cmd_text}\" a lot ({cnt} times). "
                f"Want me to set up an automatic reminder for that?"
            ),
            action = "",
            params = "",
            key    = f"repeat_{cmd_text[:40]}",
        )


# ---------------------------------------------------------------------------
# SuggestionEngine
# ---------------------------------------------------------------------------

class SuggestionEngine:
    """
    Background engine that analyses behaviour and generates suggestions.

    Usage
    -----
        tracker  = CommandTracker()
        engine   = SuggestionEngine()
        engine.set_tracker(tracker)
        engine.set_delivery_callback(lambda s: tts.speak(s.text))
        engine.start()

        # From the pipeline, after every command execution:
        tracker.record("open spotify")

        # When user confirms:
        if engine.has_pending():
            engine.confirm()   # executes the pending action
        elif user_said_no:
            engine.dismiss()
    """

    def __init__(self) -> None:
        self._lock           = threading.Lock()
        self._tracker:  Optional[CommandTracker] = None
        self._executor  = None  # SkillExecutor — injected by main.py
        self._delivery:  Optional[Callable[[Suggestion], None]] = None
        self._stop_evt   = threading.Event()
        self._thread:    Optional[threading.Thread] = None

        # Anti-spam state
        self._last_global_suggestion: float = 0.0          # wall-clock
        self._suggestion_history: dict[str, float] = {}    # key→last sent

        # Pending suggestion (awaiting user yes/no)
        self._pending:  Optional[Suggestion] = None

        # Rules (evaluated in order — first non-None wins per cycle)
        self._rules = [
            FrequentAppRule(),
            RepeatPatternRule(),
            IdleRule(),   # IdleRule last: it's the least specific
        ]

    # ------------------------------------------------------------------
    # Injection API
    # ------------------------------------------------------------------

    def set_tracker(self, tracker: CommandTracker) -> None:
        self._tracker = tracker

    def inject_executor(self, executor) -> None:
        """Inject SkillExecutor for executing confirmed suggestions."""
        self._executor = executor
        logger.debug("SuggestionEngine: executor injected.")

    def set_delivery_callback(self, fn: Callable[[Suggestion], None]) -> None:
        """
        Set the function called when a suggestion fires.
        In main.py this posts a SuggestionEvent to the ui_queue and speaks via TTS.
        """
        self._delivery = fn
        logger.debug("SuggestionEngine: delivery callback set.")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        if not config.is_feature_enabled("suggestions_enabled"):
            logger.info("SuggestionEngine: disabled in config — not starting.")
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target = self._loop,
            name   = "noha-suggestions",
            daemon = True,
        )
        self._thread.start()
        logger.info("SuggestionEngine started (interval=%ds).", LOOP_INTERVAL_SEC)

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("SuggestionEngine stopped.")

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------
    # User response API
    # ------------------------------------------------------------------

    def has_pending(self) -> bool:
        """True if a suggestion is waiting for a yes/no response."""
        with self._lock:
            return self._pending is not None

    def confirm(self) -> Optional[str]:
        """
        User said 'yes' — execute the pending suggestion's action.
        Returns the skill response string, or None if no pending suggestion.
        """
        with self._lock:
            pending = self._pending
            self._pending = None

        if pending is None:
            return None

        if pending.action and self._executor:
            command = f"{pending.action.replace('_', ' ')} {pending.params}".strip()
            # Map action key back to a naturalistic command string
            _ACTION_CMDS = {
                "open_app":      f"open {pending.params}",
                "play_youtube":  f"play {pending.params} on youtube",
                "web_search":    f"search for {pending.params}",
                "control_volume": pending.params,
            }
            command = _ACTION_CMDS.get(pending.action, command)
            logger.info("SuggestionEngine: user confirmed — executing %r.", command)
            try:
                return self._executor.execute(command)
            except Exception as exc:
                logger.error("SuggestionEngine: confirm execution failed: %s", exc)
                return "I had trouble executing that."
        return "Okay, continuing."

    def dismiss(self) -> None:
        """User said 'no' — clear the pending suggestion."""
        with self._lock:
            dismissed = self._pending
            self._pending = None
        if dismissed:
            logger.info("SuggestionEngine: suggestion dismissed: %r.", dismissed.text[:60])

    # ------------------------------------------------------------------
    # Background loop
    # ------------------------------------------------------------------

    def _loop(self) -> None:
        logger.debug("SuggestionEngine loop started.")
        while not self._stop_evt.is_set():
            if config.is_feature_enabled("suggestions_enabled"):
                try:
                    self._evaluate()
                except Exception as exc:
                    logger.error("SuggestionEngine: evaluation error: %s", exc, exc_info=True)
            # Sleep in small increments so stop_evt is responsive
            for _ in range(LOOP_INTERVAL_SEC // 5):
                if self._stop_evt.is_set():
                    break
                time.sleep(5)
        logger.debug("SuggestionEngine loop exited.")

    def _evaluate(self) -> None:
        """Run each rule and deliver the first valid, non-spammy suggestion."""
        if self._tracker is None:
            return

        # Don't suggest while a suggestion is already pending a response
        with self._lock:
            if self._pending is not None:
                return

        # Global cooldown
        now = time.time()
        if (now - self._last_global_suggestion) < GLOBAL_COOLDOWN_MIN * 60:
            return

        for rule in self._rules:
            suggestion = rule.evaluate(self._tracker)
            if suggestion is None:
                continue

            # Per-suggestion cooldown
            key = suggestion.dedup_key()
            last_sent = self._suggestion_history.get(key, 0.0)
            if (now - last_sent) < PER_SUGGESTION_COOLDOWN_H * 3600:
                logger.debug(
                    "SuggestionEngine: suppressed %r (per-key cooldown).", key
                )
                continue

            # Deliver
            self._send(suggestion, now)
            return

    def _send(self, suggestion: Suggestion, now: float) -> None:
        """Deliver a suggestion and update anti-spam bookkeeping."""
        with self._lock:
            self._pending = suggestion
            self._last_global_suggestion = now
            self._suggestion_history[suggestion.dedup_key()] = now

        logger.info(
            "SuggestionEngine: suggestion → action=%r params=%r text=%r",
            suggestion.action, suggestion.params, suggestion.text[:100],
        )

        if self._delivery:
            try:
                self._delivery(suggestion)
            except Exception as exc:
                logger.error("SuggestionEngine: delivery callback raised: %s", exc)


# ---------------------------------------------------------------------------
# Module-level singleton + tracker
# ---------------------------------------------------------------------------

command_tracker    = CommandTracker()
suggestion_engine  = SuggestionEngine()
