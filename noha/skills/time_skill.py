"""
time_skill.py
-------------
Reports the current local date and time when the user asks.

Trigger phrases (case-insensitive — IntentRouter normalises before calling):
  "what time is it", "current time", "what's the time",
  "tell me the time", "what is the date", "today's date", "what day is it"
"""

import logging
from datetime import datetime
from noha.skills.base_skill import BaseSkill

logger = logging.getLogger("noha.skills.time")

# Ordered from most specific to least (prevents partial false matches with
# shorter phrases accidentally catching longer unrelated sentences).
_TRIGGER_PHRASES = (
    "what time is it",
    "what's the time",
    "current time",
    "tell me the time",
    "what is the time",
    "what is the date",
    "what's the date",
    "today's date",
    "what day is it",
    "what day is today",
)


class TimeSkill(BaseSkill):
    """Responds with the current local time and date."""

    def can_handle(self, text: str) -> bool:
        return any(phrase in text for phrase in _TRIGGER_PHRASES)

    def execute(self, text: str) -> str:
        now = datetime.now()
        # strftime %-d (Linux) / %#d (Windows) — use a portable workaround.
        day_no    = str(now.day)          # e.g. "7" or "14" — no leading zero
        formatted = now.strftime(f"%A, %B {day_no}, %Y at %I:%M %p")
        response = f"It's {formatted}."
        logger.info("TimeSkill executed → %s", response)
        return response
