"""
shutdown_skill.py
-----------------
Handles voice-triggered shutdown of the Noha assistant.

Design decisions
----------------
- Uses *exact phrase* matching (full-string equality after normalisation) to
  prevent accidental triggers from partial sentences, e.g. "stop" in "stop
  playing music" will NOT fire a shutdown.
- Registered at priority 1 in SKILL_PRIORITIES -- the very first skill
  checked, overriding all others.
- The actual shutdown callback (_shutdown_fn) is injected by main.py via
  SkillExecutor.inject_shutdown_callback() after the stop_event is created.
  This keeps the skill decoupled from threading primitives.
- TTS "Goodbye" is spoken BEFORE the shutdown callback is invoked so the
  engine has a chance to enqueue the phrase; the TTSWorker's own stop() will
  complete speech before joining.
- If no TTS worker is attached (e.g. TTS failed to start), shutdown still
  works silently.

Accepted commands (case-insensitive, after strip):
    "shutdown assistant"
    "exit noha"
    "stop listening"
"""

import logging
import threading
import time
from typing import Callable, Optional

from noha.skills.base_skill import BaseSkill
from noha.config.config_manager import config

logger = logging.getLogger("noha.skills.shutdown")

# ---------------------------------------------------------------------------
# Exact trigger phrases (lowercased).
# Add new phrases here -- nowhere else.
# ---------------------------------------------------------------------------
SHUTDOWN_PHRASES: frozenset[str] = frozenset(
    {
        "shutdown assistant",
        "shut down assistant",
        "exit noha",
        "stop listening",
        "goodbye noha",
        "quit noha",
        "turn off noha",
    }
)



class ShutdownSkill(BaseSkill):
    """
    Listens for exact shutdown phrases and triggers a graceful shutdown.

    Usage (via SkillExecutor.inject_shutdown_callback):
        skill = ShutdownSkill()
        skill.set_tts_worker(tts)
        skill.set_shutdown_callback(lambda: stop_event.set())
    """

    def __init__(self) -> None:
        self._shutdown_fn: Optional[Callable[[], None]] = None
        self._tts_worker = None   # Optional[TTSWorker] -- injected later

    # ------------------------------------------------------------------
    # Injection API (called by SkillExecutor / main.py)
    # ------------------------------------------------------------------

    def set_shutdown_callback(self, fn: Callable[[], None]) -> None:
        """
        Register the function to call when shutdown is triggered.
        Typically: lambda: _trigger_shutdown(reason="voice command")
        """
        self._shutdown_fn = fn
        logger.debug("ShutdownSkill: shutdown callback registered.")

    def set_tts_worker(self, tts_worker) -> None:
        """
        Inject the TTSWorker so 'Goodbye' can be spoken before exit.
        Pass None if TTS is unavailable.
        """
        self._tts_worker = tts_worker
        logger.debug(
            "ShutdownSkill: TTS worker %s.",
            "attached" if tts_worker is not None else "not available",
        )

    # ------------------------------------------------------------------
    # BaseSkill interface
    # ------------------------------------------------------------------

    def can_handle(self, text: str) -> bool:
        """
        Return True ONLY if the *entire* normalised utterance is a known
        shutdown phrase.  Partial matches are intentionally rejected to
        prevent false triggers.
        """
        return text.strip() in SHUTDOWN_PHRASES

    def execute(self, text: str) -> str:
        """
        Speak 'Goodbye', then asynchronously trigger the shutdown so the
        pipeline can still return this response string to the UI/console.
        """
        logger.info("ShutdownSkill: shutdown phrase matched: %r", text)
        response = "Goodbye! Shutting down Noha."

        # ---- Speak farewell ------------------------------------------------
        if self._tts_worker is not None:
            try:
                self._tts_worker.speak("Goodbye")
                logger.info("ShutdownSkill: 'Goodbye' queued to TTS.")
            except Exception as exc:
                logger.warning("ShutdownSkill: TTS speak failed: %s", exc)

        # ---- Fire shutdown in a background thread --------------------------
        # We delay slightly so:
        #   1. The pipeline can emit the response to the UI/console.
        #   2. The TTS queue can drain the 'Goodbye' phrase.
        # The actual shutdown happens on a daemon thread so it won't block
        # the pipeline's current call stack.
        def _deferred_shutdown() -> None:
            # Short grace period for the pipeline to finish emitting the response text
            time.sleep(0.5) 
            if self._shutdown_fn is not None:
                logger.info("ShutdownSkill: firing shutdown callback.")
                try:
                    self._shutdown_fn()
                except Exception as exc:
                    logger.error(
                        "ShutdownSkill: shutdown callback raised: %s", exc
                    )
            else:
                logger.error(
                    "ShutdownSkill: no shutdown callback registered -- "
                    "cannot shut down gracefully!"
                )

        thread = threading.Thread(
            target=_deferred_shutdown,
            name="noha-voice-shutdown",
            daemon=True,
        )
        thread.start()

        return response
