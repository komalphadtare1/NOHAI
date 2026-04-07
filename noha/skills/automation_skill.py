"""
automation_skill.py
-------------------
Phase 7: Voice interface for the AutomationEngine.

Allows users to create, list, and delete time-based automation rules
using natural spoken language.

Supported commands (examples)
------------------------------
  "every day at 10 PM lower volume"
      → daily rule: 22:00 → skill("volume down")

  "every day at 7 AM increase volume"
      → daily rule: 07:00 → skill("volume up")

  "every weekday at 9 AM open notepad"
      → Mon-Fri rule: 09:00 → skill("open notepad")

  "list automations"
  "show automations"
      → lists all current rules

  "delete automation rule_XXXXXXXX_XXXXXX"
      → removes a specific rule by id

  "clear all automations"
      → removes every rule

Architecture decisions
-----------------------
- Time parsing is done with a simple regex covering:
    HH:MM / H AM / H PM / H o'clock  
  This covers the vast majority of spoken time formats.
- Weekday detection: "weekday", "weekdays" → Mon-Fri list [0..4]
  "weekend", "weekends" → Sat-Sun list [5, 6]
  Everything else → all 7 days.
- The action command is everything after the time expression.  SkillExecutor
  will route it exactly as if the user spoke it, so any valid Noha command
  can be automated.
- Rule creation errors (invalid time, too many rules) are returned as
  informative strings — the skill never raises.
"""

import re
import logging

from noha.skills.base_skill import BaseSkill
from noha.core.automation_engine import automation_engine, _validate_trigger, _validate_action
from noha.config.config_manager import config

logger = logging.getLogger("noha.skills.automation")

# ------------------------------------------------------------------
# Trigger phrases for can_handle
# ------------------------------------------------------------------
_TRIGGER_WORDS = (
    "every day at",
    "every night at",
    "every morning at",
    "every evening at",
    "every weekday at",
    "every weekend at",
    "every monday",
    "automate",
    "schedule",
    "list automations",
    "show automations",
    "delete automation",
    "remove automation",
    "clear all automations",
    "cancel automation",
)

# ------------------------------------------------------------------
# Time parsing patterns
# ------------------------------------------------------------------

# "at 10 PM", "at 22:30", "at 7 am", "at 9 o'clock"
_TIME_PATTERN = re.compile(
    r"at\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm|o'clock|oclock)?",
    re.IGNORECASE,
)

# Day-scope words
_WEEKDAY_WORDS  = ("weekday", "weekdays", "work day", "work days")
_WEEKEND_WORDS  = ("weekend", "weekends")


class AutomationSkill(BaseSkill):
    """
    Voice-command interface to AutomationEngine.
    Priority: 9 (just above other skills, below MemorySkill at 8 and ToggleSkill at 5).
    """

    def can_handle(self, text: str) -> bool:
        if not config.is_feature_enabled("automation_enabled"):
            return False
        return any(t in text for t in _TRIGGER_WORDS)

    def execute(self, text: str) -> str:
        if not config.is_feature_enabled("automation_enabled"):
            return "Automation is disabled. Say 'enable automation' to turn it on."

        # ---- LIST ----
        if "list automations" in text or "show automations" in text:
            return self._handle_list()

        # ---- CLEAR ALL ----
        if "clear all automations" in text:
            return self._handle_clear()

        # ---- DELETE by id ----
        if "delete automation" in text or "remove automation" in text \
                or "cancel automation" in text:
            return self._handle_delete(text)

        # ---- CREATE ----
        return self._handle_create(text)

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------

    def _handle_create(self, text: str) -> str:
        """Parse and register a new automation rule."""
        # Extract time
        m = _TIME_PATTERN.search(text)
        if not m:
            return (
                "I couldn't find a time in that command. "
                "Try: 'every day at 10 PM lower the volume'."
            )

        hour_raw   = int(m.group(1))
        minute_raw = int(m.group(2)) if m.group(2) else 0
        ampm       = (m.group(3) or "").lower().replace("'", "")

        # Normalise to 24-hour
        hour = _to_24h(hour_raw, minute_raw, ampm)
        if hour is None:
            return f"I couldn't interpret the time. Please use a format like '10 PM' or '22:00'."

        # Determine day scope
        days = _parse_days(text)

        # Extract the action command (everything after time expression)
        action_cmd = _extract_command_after_time(text, m.end())
        if not action_cmd:
            return "I couldn't tell what action to automate. Try: 'every day at 10 PM volume down'."

        trigger = {"type": "time", "hour": hour, "minute": minute_raw, "days": days}
        action  = {"type": "skill", "command": action_cmd}

        # Human-readable description
        time_str = f"{hour:02d}:{minute_raw:02d}"
        day_str  = _days_label(days)
        description = f"{day_str} at {time_str}: {action_cmd}"

        try:
            rule_id = automation_engine.add_rule(
                description = description,
                trigger     = trigger,
                action      = action,
            )
            logger.info("AutomationSkill: created %r — %r", rule_id, description)
            return (
                f"Done! I'll {action_cmd} every {day_str} at {time_str}. "
                f"Rule ID: {rule_id}"
            )
        except (ValueError, RuntimeError) as exc:
            logger.warning("AutomationSkill: create failed — %s", exc)
            return f"Couldn't create that automation: {exc}"

    def _handle_list(self) -> str:
        rules = automation_engine.list_rules()
        if not rules:
            return "No automations are set up yet."

        lines = [f"{len(rules)} automation(s):"]
        for r in rules:
            status = "on" if r.get("enabled", True) else "off"
            fired  = r.get("fire_count", 0)
            lines.append(
                f"  [{status}] {r['id']}: {r['description']} "
                f"(fired {fired}x)"
            )
        return "\n".join(lines)

    def _handle_delete(self, text: str) -> str:
        # Try to find a rule_id in the text
        m = re.search(r"(rule_\w+)", text)
        if m:
            rule_id = m.group(1)
            removed = automation_engine.remove_rule(rule_id)
            if removed:
                return f"Automation {rule_id} deleted."
            return f"No automation found with ID {rule_id}."

        # No id found — try matching by description keyword
        rules = automation_engine.list_rules()
        if not rules:
            return "There are no automations to delete."
        return (
            "Please say the rule ID to delete it. "
            "Say 'list automations' to see all IDs."
        )

    def _handle_clear(self) -> str:
        count = automation_engine.clear_all()
        return f"Cleared {count} automation(s)."


# ---------------------------------------------------------------------------
# Time parsing helpers
# ---------------------------------------------------------------------------

def _to_24h(hour: int, minute: int, ampm: str) -> int | None:
    """Convert to 24-hour format.  Returns None on invalid input."""
    if ampm in ("pm", "oclock") or ampm == "":
        # Ambiguous: treat 12-hour only when ampm is explicit
        pass

    if ampm == "am":
        return 0 if hour == 12 else hour
    if ampm == "pm":
        return hour if hour == 12 else hour + 12

    # No am/pm: if hour > 12, assume 24h already; else assume literal
    if not (0 <= hour <= 23):
        return None
    return hour


def _parse_days(text: str) -> list[int]:
    """Return a list of weekday ints (0=Mon … 6=Sun)."""
    if any(w in text for w in _WEEKDAY_WORDS):
        return [0, 1, 2, 3, 4]
    if any(w in text for w in _WEEKEND_WORDS):
        return [5, 6]
    # Day-specific keywords
    day_map = {
        "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
        "friday": 4, "saturday": 5, "sunday": 6,
    }
    found = [v for k, v in day_map.items() if k in text]
    return found if found else [0, 1, 2, 3, 4, 5, 6]


def _extract_command_after_time(text: str, time_match_end: int) -> str:
    """
    Extract the action command from everything after the time expression.
    Also strip day-scope words and filler phrases.
    """
    tail = text[time_match_end:].strip()
    # Strip leading filler
    for filler in ("please", "could you", "i want to", "i'd like to", "would you",
                   "do", "to", "just"):
        if tail.startswith(filler + " "):
            tail = tail[len(filler):].strip()
    return tail.strip()


def _days_label(days: list[int]) -> str:
    if days == [0, 1, 2, 3, 4, 5, 6]:
        return "day"
    if days == [0, 1, 2, 3, 4]:
        return "weekday"
    if days == [5, 6]:
        return "weekend"
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    return ", ".join(names[d] for d in days if 0 <= d <= 6)
