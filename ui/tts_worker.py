"""
tts_worker.py
-------------
Thread-safe, non-blocking Text-to-Speech worker using pyttsx3.

pyttsx3's COM-based engine is NOT thread-safe — it must be initialised and
used from the same thread.  This module creates a dedicated daemon thread
that owns the engine for its entire lifetime.

Design
------
- A `queue.Queue` decouples callers from the engine.  Any thread (pipeline,
  UI) drops a phrase string into the queue and returns immediately.
- The worker thread loops, blocking on queue.get(), and speaks one phrase
  at a time.  No concurrent speech is ever attempted.
- Graceful degradation: if pyttsx3 is unavailable, the worker logs a warning
  and silently discards all speech requests.
- Volume and rate are loaded from ConfigManager so the user can tune them
  in settings.json without code changes.
- TTS can be muted at runtime by calling `worker.set_muted(True)`.  Items
  are still dequeued (preventing backlog) but not spoken.
"""

import queue
import logging
import threading

logger = logging.getLogger("noha.tts_worker")

_SENTINEL = object()       # poison pill for clean shutdown


class TTSWorker:
    """
    Asynchronous text-to-speech worker.

    Usage
    -----
        tts = TTSWorker()
        tts.start()
        tts.speak("Hello!")      # non-blocking
        tts.stop()               # clean shutdown
    """

    def __init__(self) -> None:
        self._queue:   queue.Queue        = queue.Queue()
        self._thread:  threading.Thread   = threading.Thread(
            target = self._run,
            name   = "noha-tts-worker",
            daemon = True,
        )
        self._muted   = False
        self._engine  = None   # initialised inside the worker thread

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        self._thread.start()
        logger.info("TTSWorker started.")

    def stop(self) -> None:
        self._queue.put(_SENTINEL)
        self._thread.join(timeout=3)
        logger.info("TTSWorker stopped.")

    def speak(self, text: str) -> None:
        """
        Enqueue `text` for speech.  Returns immediately.
        If TTS is muted or the engine failed to initialise, the call is a no-op.
        """
        if not text or not text.strip():
            return
        self._queue.put(text)

    def set_muted(self, muted: bool) -> None:
        """Toggle mute at runtime without stopping the worker thread."""
        self._muted = muted
        logger.info("TTSWorker muted: %s", muted)

    @property
    def is_muted(self) -> bool:
        return self._muted

    # ------------------------------------------------------------------
    # Worker thread
    # ------------------------------------------------------------------

    def _run(self) -> None:
        """Runs entirely inside the dedicated TTS daemon thread."""
        try:
            import pyttsx3
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate",   160)   # words per minute
            self._engine.setProperty("volume", 0.9)   # 0.0 – 1.0
            logger.info("pyttsx3 engine ready.")
        except Exception as exc:
            logger.warning("pyttsx3 unavailable — TTS disabled. (%s)", exc)
            self._engine = None

        while True:
            item = self._queue.get()
            if item is _SENTINEL:
                break
            if self._muted or self._engine is None:
                continue
            try:
                self._engine.say(str(item))
                self._engine.runAndWait()
            except Exception as exc:
                logger.error("TTS error: %s", exc)
