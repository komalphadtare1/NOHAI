"""
intent_extractor.py
--------------------
AI-based intent extraction: converts vague natural language into structured
action/params dicts that the existing skill system can execute directly.

Where it fits in the pipeline
------------------------------
                  User utterance
                       │
              IntentRouter.route()
                       │
              ┌────────▼────────┐
              │  Skill matching  │  ← deterministic, keyword-based
              │  (priority order)│
              └────────┬────────┘
                       │ no match
                       ▼
             IntentExtractor.extract()   ← THIS MODULE
                       │
              ┌────────▼────────────────────┐
              │ Structured intent returned?  │
              └──────┬─────────────┬────────┘
               valid │             │ action == "none"
                     ▼             ▼
           Synthesise command   AIEngine.ask()  ← conversational fallback
           → re-route to skill

Design decisions
-----------------
1. Dedicated module, not part of AIEngine
   Intent extraction uses a completely different prompt format: terse,
   structured, zero-explanation.  Mixing it with the chat prompt would make
   both prompts worse.  The extractor is its own class with its own ContextMemory
   (empty — we never want chat history contaminating a one-shot extraction).

2. POST /api/generate, not /api/chat
   For one-shot structured extraction we use the older /api/generate endpoint
   with a plain-text prompt.  This avoids the message-list format and is
   easier to constrain to a single-format reply.

3. Strict allowlist of actions
   Only actions in ALLOWED_ACTIONS are accepted.  Any other action name
   returned by the model is silently replaced with "none", preventing prompt-
   injection attempts from unlocking arbitrary skill execution.

4. Synthesised command strings
   Rather than exposing a new interface to every skill, we construct a
   command string that the skill's existing can_handle()/execute() already
   understands.  This means:
     - Zero changes to any skill
     - Full cooldown / feature-flag / config checks still apply
     - The pipeline sees a plain string — identical to a voice command

5. Non-blocking safety
   The extractor is only used when Ollama is confirmed reachable (is_available
   is checked once upstream in IntentRouter).  If Ollama goes away mid-call,
   the URLError is caught and None is returned, which tells the router to
   fall through to the normal AI chat fallback.
"""

import json
import logging
import re
import urllib.request
import urllib.error
from dataclasses import dataclass
from typing import Optional

from noha.config.config_manager import config

logger = logging.getLogger("noha.intent_extractor")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_OLLAMA_URL  = "http://localhost:11434"
DEFAULT_TIMEOUT_SEC = 10.0   # tighter than the chat timeout — extraction is fast

# Only these action names are legal.  Anything else → treat as "none".
ALLOWED_ACTIONS: frozenset[str] = frozenset({
    "play_youtube",
    "web_search",
    "open_app",
    "open_file",
    "control_volume",
    "none",
})

# Maps action name → how to synthesise a command string the skill understands.
# The template receives format key {params}.
_ACTION_TEMPLATES: dict[str, str] = {
    "play_youtube":    "play {params} on youtube",
    "web_search":      "search for {params}",
    "open_app":        "open {params}",
    "open_file":       "find my {params}",
    "control_volume":  "{params}",     # params IS the volume command, e.g. "volume up"
}

# The instruction prompt for the extraction model.
# Keep it under 300 tokens so it fits comfortably in any context window.
_EXTRACTION_PROMPT_TEMPLATE = """\
You are a command parser for an AI assistant called Noha.
Your ONLY job is to analyse the user's input and return a structured action.

You MUST reply with ONLY these two lines — nothing else:
ACTION: <action>
PARAMS: <parameters>

Allowed actions (use ONLY these — no others):
  play_youtube   → user wants to play or search on YouTube
  web_search     → user wants to search the internet
  open_app       → user wants to open an application
  open_file      → user wants to open a local file or document (resume, notes, downloads)
  control_volume → user wants to change volume (mute, unmute, up, down, set)
  none           → input is a question or conversation, not a command

Rules:
- If the intent is unclear, use ACTION: none
- PARAMS must be a short phrase, NOT a full sentence
- Never add explanations, apologies, or extra lines
- For control_volume, PARAMS must be one of: volume up, volume down, mute, unmute, set volume to <number>

User input: {user_input}
"""

_PARSE_RE = re.compile(
    r"ACTION:\s*(?P<action>\w+)\s*\n\s*PARAMS:\s*(?P<params>.+)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Intent:
    """
    Structured intent extracted from a user utterance.

    Attributes
    ----------
    action : str
        One of ALLOWED_ACTIONS.
    params : str
        Parameter string — passed to the skill via a synthesised command.
    raw_command : str | None
        The synthesised command string ready for IntentRouter.route().
        None when action == "none".
    """
    action:      str
    params:      str
    raw_command: Optional[str]


# ---------------------------------------------------------------------------
# IntentExtractor
# ---------------------------------------------------------------------------

class IntentExtractor:
    """
    Sends a one-shot structured prompt to Ollama and parses the reply into
    an Intent object.

    Usage
    -----
        extractor = IntentExtractor()

        intent = extractor.extract("play something relaxing")
        if intent and intent.raw_command:
            response = router.route(intent.raw_command)
        else:
            response = ai_engine.ask(original_text)

    Thread-safety
    -------------
    The extractor is stateless — every call creates an independent prompt.
    Safe to call from multiple threads simultaneously.
    """

    def __init__(
        self,
        model:       Optional[str] = None,
        base_url:    str = DEFAULT_OLLAMA_URL,
        timeout_sec: Optional[float] = None,
    ) -> None:
        self._model       = model or config.get("ai_model", "llama3")
        self._base_url    = base_url.rstrip("/")
        self._timeout_sec = timeout_sec or DEFAULT_TIMEOUT_SEC
        self._url         = f"{self._base_url}/api/generate"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, user_text: str) -> Optional[Intent]:
        """
        Attempt to extract a structured action/params from `user_text`.

        Returns
        -------
        Intent
            Parsed intent (action may be "none" if no command matched).
        None
            If Ollama is unreachable or the response cannot be parsed.
            The caller should fall back to AI chat in this case.
        """
        prompt = _EXTRACTION_PROMPT_TEMPLATE.format(user_input=user_text.strip())
        payload = {
            "model":  self._model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.0,   # fully deterministic for structured output
                "num_predict": 48,    # ACTION + PARAMS is never longer than this
            },
        }

        logger.debug("IntentExtractor: extracting intent for %r", user_text[:100])

        try:
            body = json.dumps(payload).encode("utf-8")
            req  = urllib.request.Request(
                self._url,
                data    = body,
                headers = {"Content-Type": "application/json"},
                method  = "POST",
            )
            with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))

        except urllib.error.URLError as exc:
            logger.warning("IntentExtractor: Ollama unreachable — %s", exc)
            return None
        except TimeoutError:
            logger.warning("IntentExtractor: timed out after %.0f s.", self._timeout_sec)
            return None
        except Exception as exc:
            logger.error("IntentExtractor: unexpected HTTP error — %s", exc)
            return None

        raw_response = data.get("response", "")
        return self._parse(raw_response, user_text)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _parse(self, raw: str, original_text: str) -> Optional[Intent]:
        """
        Parse the model's text response into an Intent object.

        Enforces the ALLOWED_ACTIONS allowlist — any unrecognised action name
        is silently normalised to "none".
        """
        match = _PARSE_RE.search(raw.strip())
        if not match:
            logger.warning(
                "IntentExtractor: could not parse response for %r — raw=%r",
                original_text[:80], raw[:200],
            )
            return None

        action = match.group("action").strip().lower()
        params = match.group("params").strip()

        # Safety: enforce allowlist
        if action not in ALLOWED_ACTIONS:
            logger.warning(
                "IntentExtractor: disallowed action %r — treating as 'none'.", action
            )
            action = "none"

        # Build synthesised command string
        raw_command: Optional[str] = None
        if action != "none" and params:
            template = _ACTION_TEMPLATES.get(action)
            if template:
                raw_command = template.format(params=params)

        intent = Intent(action=action, params=params, raw_command=raw_command)
        logger.info(
            "IntentExtractor: action=%r params=%r command=%r",
            intent.action, intent.params, intent.raw_command,
        )
        return intent
