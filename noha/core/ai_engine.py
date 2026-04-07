"""
ai_engine.py
------------
Phase 5+: Production-grade AI Engine connecting Noha to a local Ollama instance.

Ollama provides a fully offline LLM runtime — no cloud, no API key.
Install from https://ollama.com and pull a model once:
    ollama pull llama3

Design
------
This engine acts EXCLUSIVELY as a fallback — the IntentRouter only calls it
when NO registered skill matched the user's input.

It NEVER executes system commands, opens files, or modifies state.
It only reads context and returns plain text.

Architecture decisions
----------------------
1. Dual endpoint support
   Tries /api/chat first (multi-turn, stateful context). Falls back to the
   simpler /api/generate endpoint if the model doesn't support chat.
   Both use stdlib urllib — zero extra dependencies.

2. Short-circuit on unavailability
   is_available() calls /api/tags with a 2-second timeout. The router calls
   this before every AI request, so users get an instant message rather than
   waiting 30 s for a timeout.

3. Configurable timeout & model
   Reads ai_model and ai_timeout_sec from ConfigManager at instantiation.
   Override during tests by passing model= or timeout_sec= directly.

4. Aggressive response sanitisation
   LLMs often produce markdown even when told not to. We strip:
     - Code fences (```...```)
     - Inline code (`...`)
     - Bold/italic markers (**, *, __)
     - Heading markers (#)
     - Multiple blank lines
   This ensures TTS always receives clean, speakable plain text.

5. Context memory
   Keeps the last N (user, assistant) turns via ContextMemory.
   The system prompt (in context_memory.py) includes all safety rules.

6. Persistent memory injection
   If a MemoryManager is attached (via set_memory_store()), its user
   preferences are prepended to every system message for personalisation.

7. generate() alias
   Public alias for ask() so callers can use either name without confusion.
"""

import json
import logging
import re
import urllib.request
import urllib.error
from typing import Optional

from noha.core.context_memory import ContextMemory
from noha.config.config_manager import config

logger = logging.getLogger("noha.ai_engine")

# ---------------------------------------------------------------------------
# Defaults — can be overridden via settings.json
# ---------------------------------------------------------------------------
DEFAULT_MODEL       = "llama3"           # `ollama pull llama3`
DEFAULT_OLLAMA_URL  = "http://localhost:11434"
DEFAULT_TIMEOUT_SEC = 30.0

_FALLBACK_MESSAGE = (
    "I'm having trouble thinking right now, but I'm still here. "
    "Please try again in a moment."
)

# Patterns to strip from LLM output before returning to the user.
# Order matters: remove fenced code blocks first (multi-line), then inline.
_SANITIZE_PATTERNS = [
    # Fenced code blocks (```...```) — greedy, handles language tags
    (re.compile(r"```[\s\S]*?```", re.MULTILINE), " "),
    # Inline code
    (re.compile(r"`[^`]+`"), ""),
    # Bold/italic with **, *, __
    (re.compile(r"(\*{1,3}|_{1,2})(.+?)\1"), r"\2"),
    # Heading markers at start of line
    (re.compile(r"^#{1,6}\s?", re.MULTILINE), ""),
    # Collapse 3+ consecutive newlines to 2
    (re.compile(r"\n{3,}"), "\n\n"),
]


class AIEngine:
    """
    Thin, production-grade wrapper around the Ollama REST API.

    Usage
    -----
        engine = AIEngine()

        if engine.is_available():
            reply = engine.ask("What is the capital of France?")
            # or equivalently:
            reply = engine.generate("What is the capital of France?")
    """

    def __init__(
        self,
        memory:      Optional[ContextMemory] = None,
        model:       Optional[str] = None,
        base_url:    str = DEFAULT_OLLAMA_URL,
        timeout_sec: Optional[float] = None,
    ) -> None:
        self._memory      = memory or ContextMemory()
        self._model       = model or config.get("ai_model", DEFAULT_MODEL)
        self._base_url    = base_url.rstrip("/")
        self._timeout_sec = timeout_sec or float(
            config.get("ai_timeout_sec", DEFAULT_TIMEOUT_SEC)
        )
        self._chat_url     = f"{self._base_url}/api/chat"
        self._generate_url = f"{self._base_url}/api/generate"
        self._tags_url     = f"{self._base_url}/api/tags"
        self._mem_store    = None   # injected by SkillExecutor.attach_ai()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def model(self) -> str:
        return self._model

    @property
    def memory(self) -> ContextMemory:
        return self._memory

    def is_available(self) -> bool:
        """
        Return True if the Ollama daemon is reachable.

        Hits /api/tags with a 2-second timeout — fast enough to call before
        every request without introducing perceptible latency.
        """
        try:
            req = urllib.request.Request(self._tags_url, method="GET")
            with urllib.request.urlopen(req, timeout=2.0):
                return True
        except Exception:
            return False

    def set_memory_store(self, mem_store) -> None:
        """
        Inject a MemoryManager instance so persistent user preferences are
        prepended to every AI prompt as additional system context.
        """
        self._mem_store = mem_store
        logger.info("AIEngine: persistent memory store attached.")

    def ask(self, user_text: str) -> str:
        """
        Send `user_text` to an LLM and return a clean plain-text response.
        
        Phase 17: Hybrid Routing
        Checks ai_selector first. If the query requires cloud power AND the
        internet is available, uses OnlineAIEngine. Falls back to local Ollama.
        """
        if not config.is_feature_enabled("ai_chat"):
            return "AI chat is disabled. Say 'enable AI chat' to turn it on."

        # --- Phase 17: Online AI Router ---
        try:
            if config.is_feature_enabled("hybrid_mode") and config.is_feature_enabled("online_ai_enabled"):
                from noha.core.ai_selector import ai_selector
                if ai_selector.should_use_online(user_text):
                    from noha.core.online_ai_engine import online_ai_engine
                    history = self._memory.get_recent(5)  # dict format already
                    cloud_response = online_ai_engine.ask(user_text, history=history)
                    if cloud_response:
                        self._memory.add(user_text, cloud_response)
                        return cloud_response
        except Exception as exc:
            logger.warning("AIEngine: Online AI failed, falling back to local offline AI: %s", exc)

        logger.info("AIEngine.ask (Offline): model=%r input=%r", self._model, user_text[:120])

        # --- Primary: /api/chat (multi-turn) ---
        try:
            response = self._call_chat(user_text)
            clean = self._sanitise(response)
            logger.info("AIEngine: response=%r", clean[:200])
            self._memory.add(user_text, clean)
            return clean
        except _OllamaUnavailable:
            logger.warning("AIEngine: Ollama not reachable — returning fallback message.")
            return (
                "No skill matched and my AI brain is offline. "
                "Start Ollama with `ollama serve` to enable conversational responses."
            )
        except _OllamaTimeout:
            logger.error("AIEngine: request timed out after %.0f s.", self._timeout_sec)
            return "The AI took too long to respond. Please try a shorter question."
        except _OllamaChatUnsupported:
            # Fall through to /api/generate
            logger.info("AIEngine: /api/chat unsupported by model — trying /api/generate.")
        except Exception as exc:
            logger.error("AIEngine: unexpected error in /api/chat: %s", exc, exc_info=True)
            return _FALLBACK_MESSAGE

        # --- Fallback: /api/generate (single-turn prompt) ---
        try:
            response = self._call_generate(user_text)
            clean = self._sanitise(response)
            logger.info("AIEngine (generate): response=%r", clean[:200])
            self._memory.add(user_text, clean)
            return clean
        except _OllamaUnavailable:
            return (
                "My AI brain is offline. "
                "Start Ollama with `ollama serve` and try again."
            )
        except _OllamaTimeout:
            return "The AI took too long to respond. Please try a shorter question."
        except Exception as exc:
            logger.error("AIEngine: unexpected error in /api/generate: %s", exc, exc_info=True)
            return _FALLBACK_MESSAGE

    # generate() is a public alias for ask() — same behaviour, different name.
    generate = ask

    def clear_context(self) -> None:
        """Wipe conversation history (e.g. voice command: 'forget everything')."""
        self._memory.clear()
        logger.info("AIEngine: conversation context cleared.")

    def extract_intent(self, user_text: str) -> "Optional[object]":
        """
        Delegate to IntentExtractor to convert natural language into a
        structured action/params dict.

        Returns an Intent object (with .action, .params, .raw_command) or
        None if extraction fails.  Importing here avoids a circular import
        at module load time.
        """
        from noha.core.intent_extractor import IntentExtractor
        extractor = IntentExtractor(
            model       = self._model,
            base_url    = self._base_url,
            timeout_sec = 10.0,
        )
        return extractor.extract(user_text)

    # ------------------------------------------------------------------
    # Internal — Ollama HTTP calls
    # ------------------------------------------------------------------

    def _call_chat(self, user_text: str) -> str:
        """
        POST to /api/chat with the full message history.

        Raises
        ------
        _OllamaUnavailable
            Ollama is not running or connection refused.
        _OllamaTimeout
            Response took longer than self._timeout_sec.
        _OllamaChatUnsupported
            The model returned an error indicating /chat is unsupported.
        """
        messages = self._build_messages(user_text)
        payload = {
            "model":    self._model,
            "messages": messages,
            "stream":   False,
            "options": {
                "temperature": 0.4,   # semi-deterministic, focused answers
                "num_predict": 256,   # cap tokens → faster voice-assistant replies
            },
        }
        data = self._post(self._chat_url, payload)

        if "error" in data:
            # Some older Ollama builds return {"error": "..."} for /api/chat
            if "does not support" in str(data.get("error", "")).lower():
                raise _OllamaChatUnsupported()
            raise ValueError(f"Ollama /api/chat error: {data['error']}")

        try:
            return data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Unexpected /api/chat response shape: {exc}") from exc

    def _call_generate(self, user_text: str) -> str:
        """
        POST to /api/generate with an inline prompt string.

        Constructs the system context + history manually so the model
        still sees the safety rules and prior conversation turns.
        """
        prompt = self._build_generate_prompt(user_text)
        payload = {
            "model":  self._model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.4,
                "num_predict": 256,
            },
        }
        data = self._post(self._generate_url, payload)

        if "error" in data:
            raise ValueError(f"Ollama /api/generate error: {data['error']}")

        try:
            return data["response"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Unexpected /api/generate response shape: {exc}") from exc

    def _post(self, url: str, payload: dict) -> dict:
        """
        Shared HTTP POST helper with standardised error translation.

        Raises
        ------
        _OllamaUnavailable, _OllamaTimeout, json.JSONDecodeError, ValueError
        """
        try:
            body = json.dumps(payload).encode("utf-8")
            req  = urllib.request.Request(
                url,
                data    = body,
                headers = {"Content-Type": "application/json"},
                method  = "POST",
            )
            with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise _OllamaUnavailable(str(exc)) from exc
        except TimeoutError as exc:
            raise _OllamaTimeout(str(exc)) from exc

    # ------------------------------------------------------------------
    # Internal — prompt construction
    # ------------------------------------------------------------------

    def _build_messages(self, user_text: str) -> list[dict]:
        """Build the message list for /api/chat, injecting persistent memory."""
        messages = self._memory.as_messages(user_text)

        if self._mem_store is not None:
            try:
                mem_ctx = self._mem_store.build_ai_context(max_entries=8)
                if mem_ctx:
                    messages[0]["content"] += "\n\n" + mem_ctx
            except Exception as exc:
                logger.warning("AIEngine: failed to inject memory context: %s", exc)

        return messages

    def _build_generate_prompt(self, user_text: str) -> str:
        """
        Build a flat prompt string for /api/generate, embedding all safety
        rules and recent conversation history.
        """
        from noha.core.context_memory import SYSTEM_PROMPT
        lines = [SYSTEM_PROMPT, ""]

        # Inject persistent memory if available
        if self._mem_store is not None:
            try:
                mem_ctx = self._mem_store.build_ai_context(max_entries=8)
                if mem_ctx:
                    lines += [mem_ctx, ""]
            except Exception:
                pass

        # Recent conversation history
        history = self._memory.as_messages(user_text)
        for msg in history[1:-1]:   # skip system and current user turn
            role = "User" if msg["role"] == "user" else "Assistant"
            lines.append(f"{role}: {msg['content']}")

        lines += ["", f"User: {user_text}", "Assistant:"]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal — sanitisation
    # ------------------------------------------------------------------

    @staticmethod
    def _sanitise(text: str) -> str:
        """
        Strip markdown and formatting from LLM output so it is speakable
        plain text. Applied in order (code blocks first, then inline).
        """
        for pattern, replacement in _SANITIZE_PATTERNS:
            text = pattern.sub(replacement, text)
        return text.strip()


# ---------------------------------------------------------------------------
# Private exception hierarchy — keeps error handling readable
# ---------------------------------------------------------------------------

class _OllamaUnavailable(Exception):
    """Ollama is not running or connection was refused."""

class _OllamaTimeout(Exception):
    """Response took longer than the configured timeout."""

class _OllamaChatUnsupported(Exception):
    """The model does not support the /api/chat endpoint."""
