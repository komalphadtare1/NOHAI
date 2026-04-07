"""
context_memory.py
-----------------
Short-term rolling conversation memory for the AI engine.

Stores the last N (user, assistant) exchange pairs and formats them as a
structured message list suitable for Ollama's /api/chat endpoint.

Design decisions
----------------
- Fixed-size deque (maxlen) is the most efficient rolling buffer in Python:
  appending to a full deque automatically evicts the oldest entry — no manual
  trimming needed.
- Thread-safe: a threading.Lock guards every read and write because the
  processing pipeline and any future concurrent skill threads both access this.
- Separation of concerns: ContextMemory knows nothing about HTTP or LLM
  internals.  AIEngine pulls the formatted history it needs via `as_messages()`.
- A `system_prompt` is prepended to every history snapshot so the model
  always knows its role, regardless of how many turns have elapsed.
- `clear()` is intentionally public so ToggleSkill or a "forget everything"
  voice command can wipe the buffer cleanly.
"""

import threading
import logging
from collections import deque
from typing import NamedTuple

logger = logging.getLogger("noha.context_memory")

# System prompt injected at position 0 of every chat history.
# Keep it concise — it counts against the context window.
SYSTEM_PROMPT = (
    "You are Noha, a fully offline AI voice assistant running on Windows. "
    "Your role is to assist users with general questions and conversation. "
    "\n\n"
    "IMPORTANT RULES you must always follow:\n"
    "1. You NEVER execute system commands, open files, control applications, or modify any system state. "
    "   If the user asks you to perform a system action, you must suggest the action but state clearly "
    "   that execution goes through the voice command system, not through you.\n"
    "2. You NEVER claim to be able to control the computer directly.\n"
    "3. Keep every response SHORT — ideally 1 to 3 sentences. Never write essays or long lists.\n"
    "4. Use plain text only. No markdown, no bullet points, no asterisks, no hashtags.\n"
    "5. Be helpful, clear, and conversational. Speak as if you are a voice assistant."
)


class Turn(NamedTuple):
    """One exchange: what the user said and what the assistant replied."""
    user:      str
    assistant: str


class ContextMemory:
    """
    Rolling conversation buffer.

    Parameters
    ----------
    max_turns : int
        Maximum number of (user, assistant) pairs to keep.
        Older turns are silently evicted when the buffer is full.

    Usage
    -----
        memory = ContextMemory(max_turns=5)
        memory.add("what time is it", "It is 10 PM.")
        messages = memory.as_messages("tell me more")
        # → [{role: system, ...}, {role: user, ...}, {role: assistant, ...}, ...]
    """

    def __init__(self, max_turns: int = 5) -> None:
        self._lock  = threading.Lock()
        self._turns: deque[Turn] = deque(maxlen=max_turns)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add(self, user_text: str, assistant_text: str) -> None:
        """Record one completed exchange."""
        with self._lock:
            self._turns.append(Turn(user=user_text, assistant=assistant_text))
        logger.debug(
            "ContextMemory: stored turn (%d/%d in buffer).",
            len(self._turns), self._turns.maxlen,
        )

    def as_messages(self, current_user_text: str) -> list[dict]:
        """
        Build an Ollama-compatible message list for the current turn.

        Format
        ------
        [
          {"role": "system",    "content": SYSTEM_PROMPT},
          {"role": "user",      "content": "<past user turn>"},
          {"role": "assistant", "content": "<past assistant turn>"},
          ...  (repeating for each stored turn)
          {"role": "user",      "content": current_user_text},
        ]
        """
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

        with self._lock:
            turns_snapshot = list(self._turns)

        for turn in turns_snapshot:
            messages.append({"role": "user",      "content": turn.user})
            messages.append({"role": "assistant", "content": turn.assistant})

        messages.append({"role": "user", "content": current_user_text})
        return messages

    def clear(self) -> None:
        """Wipe all stored turns (e.g. after a session reset command)."""
        with self._lock:
            self._turns.clear()
        logger.info("ContextMemory cleared.")

    def __len__(self) -> int:
        with self._lock:
            return len(self._turns)
