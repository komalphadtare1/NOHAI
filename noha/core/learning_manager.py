"""
learning_manager.py
--------------------
Phase 13: Lightweight Behavioral Learning System.

Tracks command usage with exponential time-decay so recent behaviour weighs
more than old habits.  Exposes a simple preference API that the router and
suggestion engine use to make smarter decisions without touching skill logic.

Architecture
------------

    Every pipeline execution
            │
            ▼
    LearningManager.observe(action, params, hour)
            │
            ├── Updates action_counts[action][params]  (raw freq)
            ├── Updates time_bins[action][hour_block]  (when-of-day)
            └── Schedules debounced JSON flush
                    │
                    ▼
            data/learning.json

    IntentRouter (after intent extraction, after context rewrite)
            │
            ▼
    LearningManager.preferred_params(action)
            │  → "spotify" if user mostly opens spotify
            ▼
    Rewrite synthesised command if preferences exist

    SuggestionEngine.LearnedPreferenceRule
            │
            ▼
    LearningManager.top_action_for_hour(hour_block)
            │  → "open_app", "play_youtube"
            ▼
    "You usually listen to Spotify at this time."

Design decisions
-----------------
1. Exponential decay, not a fixed window
   Each observation contributes a score = 1.0.  On every hourly decay pass,
   all scores are multiplied by DECAY_FACTOR (≈ 0.97 / hour, half-life ≈22 h).
   This means a preference from 3 days ago weighs ~0.11 of a fresh one.
   This is more memory-efficient and adaptive than a rolling time window.

2. Hour-block binning (2-hour slots, same as context_manager)
   Time-of-day patterns are stored per 2-hour block (0-11) so
   "play music at night" is learned without needing minute-level precision.

3. Normalised action names match IntentExtractor.ALLOWED_ACTIONS
   The observer extracts an action label from the raw command using the same
   prefix parsing used in the suggest engine — no new parsing layer.

4. Preference rewrite is non-destructive
   The router only rewrites when learning confidence meets a minimum threshold
   (MIN_CONFIDENCE_SCORE).  Below that, the original command is used unchanged.

5. Persistence is debounced — identical pattern to MemoryManager / HistoryManager.
   Rapid successive observations (burst of commands) result in one disk write.

6. Zero import-time coupling
   LearningManager imports nothing from the skill or router layer.
   Router and SuggestionEngine import it lazily inside methods to avoid cycles.
"""

import json
import logging
import math
import re
import threading
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from noha.config.config_manager import config

logger = logging.getLogger("noha.learning_manager")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_LEARNING_PATH = Path(__file__).parent.parent.parent / "data" / "learning.json"

DECAY_FACTOR          = 0.97    # per-hour score multiplier (half-life ≈ 22 h)
DECAY_INTERVAL_SEC    = 3600    # run decay pass every hour
MIN_CONFIDENCE_SCORE  = 2.0     # minimum decayed score to act on a preference
HOUR_BLOCK_WIDTH      = 2       # match context_manager.py
MAX_PARAMS_TRACKED    = 20      # per action, to cap memory

# Maps command prefixes → action category (same vocab as ALLOWED_ACTIONS)
_PREFIX_TO_ACTION: list[tuple[str, str, str]] = [
    # (prefix, action, strip_prefix?)
    ("play ",          "play_youtube",   True),
    ("search for ",    "web_search",     True),
    ("open ",          "open_app",       True),
    ("launch ",        "open_app",       True),
    ("start ",         "open_app",       True),
    ("volume ",        "control_volume", False),
    ("set volume",     "control_volume", False),
    ("mute",           "control_volume", False),
    ("unmute",         "control_volume", False),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _current_hour_block() -> int:
    return datetime.now().hour // HOUR_BLOCK_WIDTH


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_action_params(command: str) -> tuple[Optional[str], Optional[str]]:
    """
    Parse a normalised command string into (action, params).
    Returns (None, None) if the command doesn't match any known prefix.
    """
    for prefix, action, do_strip in _PREFIX_TO_ACTION:
        if command.startswith(prefix):
            params = command[len(prefix):].strip() if do_strip else command.strip()
            # Strip trailing noise ("on youtube", "in browser")
            params = re.sub(r"\s+on\s+youtube$", "", params).strip()
            params = re.sub(r"\s+in\s+\w+$", "", params).strip()
            return action, params or None
    return None, None


# ---------------------------------------------------------------------------
# Data model (JSON-serialisable)
# ---------------------------------------------------------------------------

@dataclass
class ActionStats:
    """
    Learning statistics for one (action, params) pair.

    score      : Current decayed usage score.
    raw_count  : Total number of times observed (not decayed).
    hour_bins  : score contribution per 2-hour block index (0-11).
    last_seen  : ISO-8601 timestamp of last observation.
    last_decay : Unix timestamp of last decay pass.
    """
    score:      float = 0.0
    raw_count:  int   = 0
    hour_bins:  dict  = field(default_factory=lambda: {str(i): 0.0 for i in range(12)})
    last_seen:  str   = ""
    last_decay: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# LearningManager
# ---------------------------------------------------------------------------

class LearningManager:
    """
    Tracks user command preferences with time-decay and hour-of-day binning.

    Public API
    ----------
    observe(command)
        Call after every skill execution.  Extracts action+params and updates
        the internal model.  Thread-safe, non-blocking.

    preferred_params(action) → str | None
        Return the highest-scored params for a given action, or None if
        confidence is below the threshold.
        Example: preferred_params("open_app") → "spotify"

    top_action_for_hour(hour_block) → tuple[str, str] | None
        Return the (action, params) pair most frequently seen in the given
        2-hour block, or None.  Used by LearnedPreferenceRule.

    preference_summary() → dict
        Compact serialisable view of current top preferences (for logging/AI).

    apply_preference_rewrite(action, params, original_command) → str
        If a strong preference exists that differs from params, return a
        better command string; otherwise return original_command unchanged.
    """

    def __init__(self, path: Path = _LEARNING_PATH) -> None:
        self._path   = path
        self._lock   = threading.RLock()
        # action → params_key → ActionStats
        self._model: dict[str, dict[str, ActionStats]] = {}
        self._dirty  = False
        self._timer: Optional[threading.Timer] = None
        self._decay_thread: Optional[threading.Thread] = None
        self._stop_evt = threading.Event()
        self._load()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the background hourly decay thread."""
        if not config.is_feature_enabled("learning_enabled"):
            logger.info("LearningManager: disabled in config — not starting decay thread.")
            return
        self._stop_evt.clear()
        self._decay_thread = threading.Thread(
            target = self._decay_loop,
            name   = "noha-learning-decay",
            daemon = True,
        )
        self._decay_thread.start()
        logger.info("LearningManager started (decay_factor=%.2f/hr).", DECAY_FACTOR)

    def stop(self) -> None:
        self._stop_evt.set()
        if self._decay_thread:
            self._decay_thread.join(timeout=5)
        # Final flush
        with self._lock:
            self._save_now()
        logger.info("LearningManager stopped and flushed.")

    # ------------------------------------------------------------------
    # Core observe / query API
    # ------------------------------------------------------------------

    def observe(self, command: str) -> None:
        """
        Record one command execution.  Silently no-ops if disabled or if
        the command doesn't match a known action prefix.
        """
        if not config.is_feature_enabled("learning_enabled"):
            return

        action, params = _extract_action_params(command.strip().lower())
        if not action or not params:
            return

        hour_block = str(_current_hour_block())

        with self._lock:
            if action not in self._model:
                self._model[action] = {}
            if params not in self._model[action]:
                # Trim if too many params tracked for this action
                if len(self._model[action]) >= MAX_PARAMS_TRACKED:
                    # Drop lowest-scored entry
                    worst = min(self._model[action], key=lambda k: self._model[action][k].score)
                    del self._model[action][worst]
                self._model[action][params] = ActionStats()

            stats = self._model[action][params]
            stats.score      += 1.0
            stats.raw_count  += 1
            stats.hour_bins[hour_block] = stats.hour_bins.get(hour_block, 0.0) + 1.0
            stats.last_seen   = _now_iso()
            self._mark_dirty()

        logger.info(
            "Learning: observed action=%r params=%r (score=%.2f, raw=%d).",
            action, params,
            self._model[action][params].score,
            self._model[action][params].raw_count,
        )

    def preferred_params(self, action: str) -> Optional[str]:
        """
        Return the highest-confidence params for an action, or None.

        Only returns a value when the leading option has score ≥ MIN_CONFIDENCE_SCORE
        AND is clearly ahead of the second option (score ratio ≥ 1.5x).
        This prevents flip-flopping when preferences are ambiguous.
        """
        with self._lock:
            bucket = self._model.get(action)
        if not bucket:
            return None

        ranked = sorted(bucket.items(), key=lambda kv: kv[1].score, reverse=True)
        best_key, best_stats = ranked[0]

        if best_stats.score < MIN_CONFIDENCE_SCORE:
            return None

        # Require a clear winner — not just slightly ahead
        if len(ranked) > 1:
            second_score = ranked[1][1].score
            if second_score > 0 and (best_stats.score / second_score) < 1.5:
                return None   # too close to call

        return best_key

    def top_action_for_hour(self, hour_block: Optional[int] = None) -> Optional[tuple[str, str]]:
        """
        Return the (action, params) pair most commonly used at `hour_block`.

        Parameters
        ----------
        hour_block : int | None
            2-hour block index (0-11).  Defaults to the current block.

        Returns
        -------
        (action, params) or None.
        """
        blk = str(hour_block if hour_block is not None else _current_hour_block())

        best_score  = 0.0
        best_action = None
        best_params = None

        with self._lock:
            for action, bucket in self._model.items():
                for params, stats in bucket.items():
                    bin_score = stats.hour_bins.get(blk, 0.0)
                    if bin_score > best_score and bin_score >= MIN_CONFIDENCE_SCORE:
                        best_score  = bin_score
                        best_action = action
                        best_params = params

        if best_action and best_params:
            return best_action, best_params
        return None

    def apply_preference_rewrite(
        self,
        action:           str,
        params:           str,
        original_command: str,
    ) -> str:
        """
        If a strong learned preference exists for `action` that differs from
        `params`, return a rewritten command using the preferred params.
        Otherwise return `original_command` unchanged.

        Only rewrites for actions where alternative params are meaningful:
        - play_youtube  → preferred music content
        - open_app      → preferred app
        """
        if action not in ("play_youtube", "open_app"):
            return original_command

        preferred = self.preferred_params(action)
        if not preferred or preferred == params:
            return original_command

        # Build a rewritten command using the preference
        _TEMPLATES = {
            "play_youtube": f"play {preferred} on youtube",
            "open_app":     f"open {preferred}",
        }
        rewritten = _TEMPLATES.get(action, original_command)
        logger.info(
            "Learning rewrite: action=%r params=%r → preferred=%r command=%r",
            action, params, preferred, rewritten,
        )
        return rewritten

    def preference_summary(self) -> dict:
        """Return a compact view of top preferences for each action."""
        summary = {}
        with self._lock:
            for action, bucket in self._model.items():
                ranked = sorted(bucket.items(), key=lambda kv: kv[1].score, reverse=True)
                if ranked:
                    top_key, top_stats = ranked[0]
                    summary[action] = {
                        "preferred":  top_key,
                        "score":      round(top_stats.score, 2),
                        "raw_count":  top_stats.raw_count,
                        "last_seen":  top_stats.last_seen,
                    }
        return summary

    # ------------------------------------------------------------------
    # Decay
    # ------------------------------------------------------------------

    def _decay_loop(self) -> None:
        """Apply exponential decay every DECAY_INTERVAL_SEC seconds."""
        logger.debug("LearningManager decay loop started.")
        while not self._stop_evt.is_set():
            self._stop_evt.wait(DECAY_INTERVAL_SEC)
            if self._stop_evt.is_set():
                break
            self._apply_decay()
        logger.debug("LearningManager decay loop exited.")

    def _apply_decay(self) -> None:
        """Multiply every score by DECAY_FACTOR — simulates forgetting."""
        changed = False
        with self._lock:
            for action, bucket in self._model.items():
                to_delete = []
                for params, stats in bucket.items():
                    stats.score *= DECAY_FACTOR
                    for blk in stats.hour_bins:
                        stats.hour_bins[blk] *= DECAY_FACTOR
                    stats.last_decay = time.time()
                    # Prune effectively-zero entries (< 0.01)
                    if stats.score < 0.01:
                        to_delete.append(params)
                    else:
                        changed = True
                for k in to_delete:
                    del bucket[k]
            if changed:
                self._mark_dirty()
        logger.debug("LearningManager: decay pass complete (factor=%.2f).", DECAY_FACTOR)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if not self._path.exists():
            logger.debug("Learning file not found — starting fresh.")
            return
        try:
            with open(self._path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            with self._lock:
                for action, bucket in raw.items():
                    self._model[action] = {}
                    for params, stats_dict in bucket.items():
                        self._model[action][params] = ActionStats(**stats_dict)
            logger.debug(
                "Learning loaded: %d actions from %s.",
                len(self._model), self._path,
            )
        except Exception as exc:
            logger.error("Failed to load learning data: %s — starting fresh.", exc)

    def _save_now(self) -> None:
        """Write model to disk — must hold self._lock."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            serialisable = {
                action: {
                    params: asdict(stats)
                    for params, stats in bucket.items()
                }
                for action, bucket in self._model.items()
            }
            with open(self._path, "w", encoding="utf-8") as fh:
                json.dump(serialisable, fh, indent=2)
            self._dirty = False
            logger.debug(
                "Learning flushed to %s (%d actions).",
                self._path, len(self._model),
            )
        except OSError as exc:
            logger.error("Failed to save learning data: %s", exc)

    def _mark_dirty(self) -> None:
        """Debounced async save — same pattern as MemoryManager."""
        self._dirty = True
        if self._timer and self._timer.is_alive():
            self._timer.cancel()
        self._timer = threading.Timer(3.0, self._deferred_save)
        self._timer.daemon = True
        self._timer.start()

    def _deferred_save(self) -> None:
        with self._lock:
            if self._dirty:
                self._save_now()

    def flush(self) -> None:
        """Force immediate disk write."""
        with self._lock:
            self._save_now()


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

learning = LearningManager()
