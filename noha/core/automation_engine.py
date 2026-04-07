"""
automation_engine.py
--------------------
Phase 7: Trigger-based background automation engine.

The engine runs a single low-priority daemon thread that wakes once per
minute, evaluates all registered rules, and fires matching actions via
the SkillExecutor.

Rule format (stored in data/automations.json)
---------------------------------------------
{
  "id": "rule_20260407_221034",
  "description": "every day at 22:00 lower volume",
  "trigger": {
    "type": "time",         # "time" | "condition"
    "hour": 22,
    "minute": 0,
    "days": [0,1,2,3,4,5,6]   # 0=Mon ... 6=Sun  (all days if absent)
  },
  "action": {
    "type": "skill",
    "command": "volume down"
  },
  "enabled": true,
  "last_fired": null,       # ISO timestamp or null
  "fire_count": 0
}

Design decisions
----------------
1. One thread / one-minute resolution
   Sleeping 60 s between checks is accurate enough for "run at HH:MM"
   triggers and costs virtually zero CPU.  Sub-minute automation is out of
   scope for a voice assistant.

2. Fire-once-per-minute guard
   Each rule stores `last_fired` and is skipped if it already fired within
   the current clock-minute, preventing the 60 s sleep-jitter from doubling.

3. Action types
   - "skill": route the command string through SkillExecutor.execute().
     This reuses every Phase 1–6 skill without any duplication.
   - Future types (script, http_request) can be added to _execute_action().

4. No executor import at module level
   AutomationEngine receives the executor via inject_executor() to avoid
   circular imports (executor imports skills, skills could import engine).

5. Thread safety
   The rules list is protected by a threading.RLock.  Rule CRUD operations
   from the voice skill are safe while the background loop is running.

6. Safety limits
   - Max 50 rules (prevents runaway automation spam).
   - command strings are validated: may not contain shell metacharacters.
   - Disabled rules are never evaluated.
"""

import json
import logging
import re
import threading
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from noha.config.config_manager import config

logger = logging.getLogger("noha.automation_engine")

_RULES_PATH = Path(__file__).parent.parent.parent / "data" / "automations.json"
MAX_RULES   = 50

# Shell metacharacters we refuse to store in action commands
_UNSAFE_CHARS = re.compile(r"[;&|<>`$\\/]")


class AutomationEngine:
    """
    Background automation engine.

    Usage
    -----
        engine = AutomationEngine()
        engine.inject_executor(skill_executor)
        engine.start()

        rule_id = engine.add_rule(
            description = "lower volume every evening",
            trigger     = {"type": "time", "hour": 22, "minute": 0},
            action      = {"type": "skill", "command": "volume down"},
        )
        engine.stop()
    """

    def __init__(self) -> None:
        self._lock      = threading.RLock()
        self._rules: list[dict] = []
        self._executor  = None   # injected after construction
        self._stop_evt  = threading.Event()
        self._thread    = threading.Thread(
            target = self._run,
            name   = "noha-automation",
            daemon = True,
        )
        self._load()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def inject_executor(self, executor) -> None:
        """Provide the SkillExecutor after SkillExecutor has loaded skills."""
        self._executor = executor

    def start(self) -> None:
        if not config.is_feature_enabled("automation_enabled"):
            logger.info("AutomationEngine: disabled in config — not starting.")
            return
        self._stop_evt.clear()
        if not self._thread.is_alive():
            self._thread = threading.Thread(
                target = self._run, name="noha-automation", daemon=True,
            )
        self._thread.start()
        logger.info("AutomationEngine started (%d rules loaded).", len(self._rules))

    def stop(self) -> None:
        self._stop_evt.set()
        self._thread.join(timeout=3)
        logger.info("AutomationEngine stopped.")

    # ------------------------------------------------------------------
    # Rule CRUD
    # ------------------------------------------------------------------

    def add_rule(
        self,
        description: str,
        trigger:     dict,
        action:      dict,
    ) -> str:
        """
        Add a new automation rule.

        Returns the rule id on success.
        Raises ValueError on validation failure.
        Raises RuntimeError if the rule limit is reached.
        """
        with self._lock:
            if len(self._rules) >= MAX_RULES:
                raise RuntimeError(f"Maximum of {MAX_RULES} automation rules reached.")

        _validate_trigger(trigger)
        _validate_action(action)

        rule_id = f"rule_{datetime.now(tz=timezone.utc).strftime('%Y%m%d_%H%M%S%f')}"
        rule = {
            "id":          rule_id,
            "description": description[:200],
            "trigger":     deepcopy(trigger),
            "action":      deepcopy(action),
            "enabled":     True,
            "last_fired":  None,
            "fire_count":  0,
        }

        with self._lock:
            self._rules.append(rule)
        self._save()
        logger.info("AutomationEngine: added rule %r — %r", rule_id, description)
        return rule_id

    def remove_rule(self, rule_id: str) -> bool:
        """Remove a rule by id. Returns True if found and removed."""
        with self._lock:
            before = len(self._rules)
            self._rules = [r for r in self._rules if r["id"] != rule_id]
            removed = len(self._rules) < before
        if removed:
            self._save()
            logger.info("AutomationEngine: removed rule %r", rule_id)
        return removed

    def set_enabled(self, rule_id: str, enabled: bool) -> bool:
        """Enable or disable a rule without deleting it."""
        with self._lock:
            for rule in self._rules:
                if rule["id"] == rule_id:
                    rule["enabled"] = enabled
                    break
            else:
                return False
        self._save()
        return True

    def list_rules(self) -> list[dict]:
        """Return a deep-copy snapshot of all rules."""
        with self._lock:
            return deepcopy(self._rules)

    def get_rule(self, rule_id: str) -> Optional[dict]:
        """Return a deep copy of a specific rule, or None."""
        with self._lock:
            for rule in self._rules:
                if rule["id"] == rule_id:
                    return deepcopy(rule)
        return None

    def clear_all(self) -> int:
        """Delete all rules. Returns count removed."""
        with self._lock:
            count = len(self._rules)
            self._rules.clear()
        self._save()
        logger.warning("AutomationEngine: cleared all %d rules.", count)
        return count

    # ------------------------------------------------------------------
    # Background loop
    # ------------------------------------------------------------------

    def _run(self) -> None:
        """Main automation loop — wakes every 60 s to check triggers."""
        logger.debug("AutomationEngine loop started.")
        while not self._stop_evt.is_set():
            self._evaluate_all()
            # Sleep in 5-second increments so stop_evt is responsive
            for _ in range(12):
                if self._stop_evt.is_set():
                    break
                time.sleep(5)
        logger.debug("AutomationEngine loop exited.")

    def _evaluate_all(self) -> None:
        """Check every enabled rule against current conditions."""
        if not config.is_feature_enabled("automation_enabled"):
            return

        now = datetime.now()
        with self._lock:
            rules_snapshot = deepcopy(self._rules)

        for rule in rules_snapshot:
            if not rule.get("enabled", True):
                continue
            try:
                if self._should_fire(rule, now):
                    self._fire(rule, now)
            except Exception as exc:
                logger.error(
                    "AutomationEngine: error evaluating rule %r: %s",
                    rule.get("id"), exc, exc_info=True,
                )

    def _should_fire(self, rule: dict, now: datetime) -> bool:
        """Return True if this rule's trigger condition is currently met."""
        trigger = rule.get("trigger", {})
        ttype   = trigger.get("type")

        if ttype == "time":
            return self._check_time_trigger(rule, trigger, now)
        # Future: "condition" type
        logger.debug("Unknown trigger type %r — skipping.", ttype)
        return False

    def _check_time_trigger(self, rule: dict, trigger: dict, now: datetime) -> bool:
        """Fire once per day at the specified HH:MM."""
        hour    = trigger.get("hour", -1)
        minute  = trigger.get("minute", 0)
        days    = trigger.get("days")   # None = every day; list of 0-6

        if now.hour != hour or now.minute != minute:
            return False

        if days is not None and now.weekday() not in days:
            return False

        # Fire-once guard: don't fire again in the same clock-minute
        last = rule.get("last_fired")
        if last:
            try:
                last_dt = datetime.fromisoformat(last)
                if last_dt.date() == now.date() and last_dt.hour == now.hour \
                        and last_dt.minute == now.minute:
                    return False
            except ValueError:
                pass

        return True

    def _fire(self, rule: dict, now: datetime) -> None:
        """Execute the rule's action and update its metadata."""
        action = rule.get("action", {})
        atype  = action.get("type")
        rule_id = rule.get("id")

        logger.info(
            "AutomationEngine: firing rule %r (%s)",
            rule_id, rule.get("description", ""),
        )

        # Execute the action
        if atype == "skill" and self._executor:
            command  = action.get("command", "")
            try:
                response = self._executor.execute(command)
                logger.info("AutomationEngine: rule %r → %r", rule_id, response)
            except Exception as exc:
                logger.error("AutomationEngine: skill action failed: %s", exc)
        else:
            logger.warning("AutomationEngine: unknown action type %r or no executor.", atype)

        # Update stored rule metadata
        ts_now = now.isoformat()
        with self._lock:
            for stored in self._rules:
                if stored["id"] == rule_id:
                    stored["last_fired"] = ts_now
                    stored["fire_count"] = stored.get("fire_count", 0) + 1
                    break
        self._save()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if not _RULES_PATH.exists():
            return
        try:
            with open(_RULES_PATH, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            with self._lock:
                self._rules = loaded if isinstance(loaded, list) else []
            logger.debug("AutomationEngine: %d rules loaded.", len(self._rules))
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("Failed to load automations: %s", exc)

    def _save(self) -> None:
        try:
            _RULES_PATH.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                snapshot = deepcopy(self._rules)
            with open(_RULES_PATH, "w", encoding="utf-8") as fh:
                json.dump(snapshot, fh, indent=2)
        except OSError as exc:
            logger.error("Failed to save automations: %s", exc)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate_trigger(trigger: dict) -> None:
    ttype = trigger.get("type")
    if ttype == "time":
        hour   = trigger.get("hour")
        minute = trigger.get("minute", 0)
        if not isinstance(hour, int) or not (0 <= hour <= 23):
            raise ValueError(f"Invalid trigger hour: {hour!r}")
        if not isinstance(minute, int) or not (0 <= minute <= 59):
            raise ValueError(f"Invalid trigger minute: {minute!r}")
        days = trigger.get("days")
        if days is not None:
            if not all(isinstance(d, int) and 0 <= d <= 6 for d in days):
                raise ValueError("trigger.days must be a list of integers 0-6")
    else:
        raise ValueError(f"Unknown trigger type: {ttype!r}")


def _validate_action(action: dict) -> None:
    atype = action.get("type")
    if atype == "skill":
        command = action.get("command", "")
        if not command:
            raise ValueError("skill action requires a non-empty 'command'.")
        if _UNSAFE_CHARS.search(command):
            raise ValueError(f"Unsafe characters in action command: {command!r}")
    else:
        raise ValueError(f"Unknown action type: {atype!r}")


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

automation_engine = AutomationEngine()
