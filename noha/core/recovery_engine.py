"""
recovery_engine.py
------------------
Phase 14: Smart Error Recovery System.

Intercepts ambiguous or failed intents, generates 2-3 structured suggestions
using the LLM (informed by context and learning data), and handles the user's
subsequent selection (e.g., "1" or "Spotify").

Design decisions
-----------------
1. JSON mode for Ollama
   We use `format="json"` in the Ollama /api/generate call to ensure the
   output strictly adheres to our required {"options": [...]} schema.

2. Stateless generation, stateful pending
   Generating options blocks to ask the LLM, returning a formatted string.
   The options are cached in `_pending_options` and await user input to resolve.

3. Integration with main pipeline
   Similar to SuggestionEngine, main.py checks `has_pending()` and routes
   subsequent input to `resolve()`.  If a match is found, it executes it and
   clears the state.  Otherwise, the state drops (timeout/discard).

4. Action vocabulary
   Shares the exact same `ALLOWED_ACTIONS` as `intent_extractor.py`, ensuring
   we only ever suggest safely executable commands.
"""

import json
import logging
import re
import threading
import time
import urllib.request
import urllib.error
from dataclasses import dataclass
from typing import Optional

from noha.config.config_manager import config
from noha.core.intent_extractor import ALLOWED_ACTIONS, DEFAULT_OLLAMA_URL

logger = logging.getLogger("noha.recovery_engine")

_RECOVERY_PROMPT = """\
You are an error recovery module for an AI assistant.
The user's command was ambiguous, incomplete, or failed to match exactly.
Generate 2 to 3 the most likely interpretations of what the user meant.

Available actions you can use:
  play_youtube   → play music, videos, or search on YouTube
  web_search     → search the internet
  open_app       → open an application
  open_file      → open a local file or document
  control_volume → volume up, volume down, mute, unmute, set volume to <number>

Context:
Active window: {active_app}
Current time: {time_of_day}

Learning preferences (if any):
{learning_data}

User's input: "{user_input}"

Format strictly as a JSON object matching this schema:
{{
  "options": [
    {{"action": "action_name", "params": "parameters string"}},
    ...
  ]
}}
Do not write explanations. Just output JSON.
"""

@dataclass
class RecoveryOption:
    index: int
    action: str
    params: str
    raw_command: str
    label: str


class RecoveryEngine:
    """Generates options for failed intents and resolves user selections."""

    def __init__(self, base_url: str = DEFAULT_OLLAMA_URL) -> None:
        self._url = f"{base_url.rstrip('/')}/api/generate"
        self._lock = threading.Lock()
        self._pending_options: list[RecoveryOption] = []
        self._pending_time: float = 0.0

    def generate_options(self, user_text: str) -> Optional[str]:
        """
        Query the LLM for interpretations.
        Returns the human-readable formatted options "Did you mean:\n1..."
        or None if failed.
        """
        # Gather context
        app = "unknown"
        tod = "unknown"
        try:
            from noha.core.context_manager import context_manager
            snap = context_manager.get()
            app = snap.active_app or "unknown"
            tod = snap.time_of_day or "unknown"
        except Exception:
            pass

        # Gather learning data
        learning_str = "None"
        try:
            from noha.core.learning_manager import learning
            if config.is_feature_enabled("learning_enabled"):
                prefs = learning.preference_summary()
                if prefs:
                    learning_str = json.dumps(prefs, indent=2)
        except Exception:
            pass

        prompt = _RECOVERY_PROMPT.format(
            active_app=app,
            time_of_day=tod,
            learning_data=learning_str,
            user_input=user_text.strip(),
        )

        model = config.get("ai_model", "llama3")
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2}
        }

        logger.debug("RecoveryEngine: asking for interpretations for %r", user_text)

        try:
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                self._url, data=body, headers={"Content-Type": "application/json"}, method="POST"
            )
            with urllib.request.urlopen(req, timeout=12.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parsed = json.loads(data.get("response", "{}"))
        except Exception as exc:
            logger.warning("RecoveryEngine: generation failed - %s", exc)
            return None

        options = parsed.get("options", [])
        if not options or not isinstance(options, list):
            return None

        # Process and validate options
        valid_options = []
        idx = 1
        
        # We need the templates to map action -> natural command
        from noha.core.intent_extractor import _ACTION_TEMPLATES
        
        for opt in options[:3]:  # Cap at 3
            act = str(opt.get("action", "")).strip().lower()
            prm = str(opt.get("params", "")).strip()
            
            if act not in ALLOWED_ACTIONS or act == "none" or not prm:
                continue
                
            template = _ACTION_TEMPLATES.get(act)
            if not template:
                continue
                
            raw_cmd = template.format(params=prm)
            
            # Create a pretty label like "Play relaxing music on YouTube"
            label = self._humanize(act, prm)
            
            valid_options.append(RecoveryOption(
                index=idx, action=act, params=prm, raw_command=raw_cmd, label=label
            ))
            idx += 1

        if not valid_options:
            return None

        with self._lock:
            self._pending_options = valid_options
            self._pending_time = time.time()

        # Build TTS/Display output
        lines = ["Did you mean:"]
        for opt in valid_options:
            lines.append(f"{opt.index}. {opt.label}")
        
        output = "\n".join(lines)
        logger.info("RecoveryEngine: generated options: %r", [o.label for o in valid_options])
        return output

    def _humanize(self, action: str, params: str) -> str:
        if action == "play_youtube":
            return f"Play {params} on YouTube"
        elif action == "web_search":
            return f"Search for {params}"
        elif action == "open_app":
            return f"Open {params.title()}"
        elif action == "open_file":
            return f"Find file: {params}"
        elif action == "control_volume":
            return f"Change volume: {params}"
        return params.title()

    def has_pending(self) -> bool:
        with self._lock:
            # 30-second timeout to answer a recovery question
            if self._pending_options and (time.time() - self._pending_time) < 30.0:
                return True
            if self._pending_options:
                self._pending_options.clear()
            return False

    def resolve(self, text: str) -> Optional[str]:
        """
        Check if the user input selects one of the pending options.
        Returns the 'raw_command' to execute if matched, else None.
        Clears pending state regardless.
        """
        with self._lock:
            options = self._pending_options
            self._pending_options = []  # Always clear on next input

        if not options:
            return None

        normalised = text.strip().lower()
        
        # Check explicit numbered response: "1", "one", "option 1", "the first one"
        for opt in options:
            if normalised == str(opt.index) or \
               normalised == f"option {opt.index}" or \
               (opt.index == 1 and "one" in normalised) or \
               (opt.index == 2 and "two" in normalised) or \
               (opt.index == 3 and "three" in normalised):
                logger.info("RecoveryEngine: matched by number %s -> %r", opt.index, opt.raw_command)
                return opt.raw_command
                
        # Check semantic response: "Spotify" -> matches open_app (spotify)
        for opt in options:
            if opt.params.lower() in normalised or normalised in opt.params.lower():
                logger.info("RecoveryEngine: matched by param %r -> %r", opt.params, opt.raw_command)
                return opt.raw_command

        return None


# Singleton
recovery_engine = RecoveryEngine()
