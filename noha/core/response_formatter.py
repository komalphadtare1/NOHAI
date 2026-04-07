"""
response_formatter.py
---------------------
Phase 15: Natural Voice Personality Layer.

Transforms raw, robotic skill outputs into natural, slightly conversational
speech with built-in variation. Ensures the assistant sounds friendly, calm,
and efficient without randomly hallucinating new meanings or being overly chatty.

Design decisions
-----------------
1. Regex-based pattern matching
   Instead of asking an LLM to rewrite responses (which is slow, expensive,
   and prone to hallucination/changing the meaning), we use deterministic
   regex matching on known skill outputs.

2. Random selection from curated lists
   Each pattern maps to a curated list of safe, natural variations. This
   guarantees the tone never strays from the desired calm/efficient persona.

3. Optional punctuation pauses
   We use ellipses (`...`) and commas to naturally pace the TTS engine,
   making it sound as if it's "thinking" or acknowledging before acting.

4. Config toggle
   `personality_enabled` defaults to True. When disabled, the formatter just
   passes the raw string back instantly.
"""

import logging
import random
import re

from noha.config.config_manager import config

logger = logging.getLogger("noha.response_formatter")

_RULES = [
    # ---- Action Responses (Open App) ----
    (
        re.compile(r"^Opening (.+)$", re.IGNORECASE),
        [
            "Alright... opening {0}.",
            "Sure, launching {0}.",
            "Opening {0} now.",
            "Got it. Starting {0}.",
            "Alright, here is {0}.",
        ]
    ),
    (
        re.compile(r"^That's already open — (.+) is the active window\.$", re.IGNORECASE),
        [
            "Looks like {0} is already open and active.",
            "You're already looking at {0}.",
            "{0} is already running right here.",
        ]
    ),

    # ---- Action Responses (YouTube) ----
    (
        re.compile(r"^Searching YouTube for (.+)\.?$", re.IGNORECASE),
        [
            "Alright... searching YouTube for {0}.",
            "Sure, playing {0} on YouTube.",
            "Looking up {0} now.",
            "Got it. Playing {0}.",
        ]
    ),

    # ---- Action Responses (Web Search) ----
    (
        re.compile(r"^Searching the web for (.+)\.?$", re.IGNORECASE),
        [
            "Okay... looking up {0}.",
            "Searching for {0} now.",
            "Alright, let's look up {0}.",
            "Sure, pulling up results for {0}.",
        ]
    ),

    # ---- Suggestion Prompts ----
    (
        # e.g. "Want me to open it?" or "Want me to set up an automatic reminder for that?"
        re.compile(r"^(.*?)\s*Want me to (.+)\?$", re.IGNORECASE),
        [
            "{0} Should I {1}?",
            "{0} Do you want me to {1}?",
            "{0} Would you like me to {1}?",
        ]
    ),

    # ---- Error Responses ----
    (
        re.compile(r"^I didn't understand (?:that|what you meant)\.?$", re.IGNORECASE),
        [
            "I'm not sure I got that.",
            "Sorry, could you say that again?",
            "I missed that... what did you say?",
            "I didn't quite catch that.",
        ]
    ),
    (
        re.compile(r"^I ran into an error carrying out that command\.$", re.IGNORECASE),
        [
            "Oops... something went wrong while trying to do that.",
            "I ran into a problem completing that task.",
            "Sorry... I couldn't finish that command.",
        ]
    ),
]


class ResponseFormatter:
    """Applies natural conversational variations to raw text output."""

    def format(self, text: str) -> str:
        """
        Transform raw text to a conversational variant.
        Returns the original text if personality is disabled or no rule matches.
        """
        if not text:
            return text

        if not config.is_feature_enabled("personality_enabled"):
            return text

        text_stripped = text.strip()

        for pattern, templates in _RULES:
            match = pattern.match(text_stripped)
            if match:
                chosen_template = random.choice(templates)
                try:
                    formatted = chosen_template.format(*match.groups())
                    logger.debug("Personality applied: %r → %r", text_stripped[:40], formatted[:40])
                    return formatted
                except Exception as exc:
                    logger.warning("Formatter failed on template %r: %s", chosen_template, exc)
                    return text_stripped

        # Fallback: minor punctuation fixes for TTS timing if totally unmatched
        # e.g., turning "Okay, doing it" -> "Okay... doing it" if it starts aggressively
        if text_stripped.startswith("Okay, "):
            return text_stripped.replace("Okay, ", "Okay... ", 1)
        if text_stripped.startswith("Alright, "):
            return text_stripped.replace("Alright, ", "Alright... ", 1)

        return text_stripped


# Singleton
response_formatter = ResponseFormatter()
