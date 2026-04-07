"""
whisper_engine.py
-----------------
Responsible for:
  1. Loading the faster-whisper model ONCE at startup (expensive operation).
  2. Transcribing raw PCM bytes into text on demand.
  3. Exposing a thread-safe transcribe() method callable from any thread.

Phase 2 additions
-----------------
- `is_loaded` property: lets the pipeline safely gate calls without try/except.
- Minimum audio guard: PCM shorter than MIN_AUDIO_SEC is rejected before
  touching the model — prevents spurious hallucinations on micro-bursts.
- Transcription timing: each call logs its wall-clock duration so latency
  regressions are immediately visible in noha.log.
- `num_workers` parameter wires into CTranslate2's intra-op thread pool.
  On machines with many cores, raising this can reduce latency by ~40 %.
"""

import time
import threading
import logging
import numpy as np
from faster_whisper import WhisperModel

from noha.core.logging_setup import log_slow

logger = logging.getLogger("noha.whisper_engine")

# --- Model defaults --- change these here, not scattered across call sites ---
DEFAULT_MODEL_SIZE   = "base"
DEFAULT_DEVICE       = "cpu"          # "cuda" for NVIDIA GPU
DEFAULT_COMPUTE_TYPE = "int8"         # int8 = best CPU perf; float16 for GPU
DEFAULT_NUM_WORKERS  = 1              # CTranslate2 intra-op threads

# Reject audio shorter than this to prevent Whisper hallucinating on noise.
MIN_AUDIO_SEC = 0.5


class WhisperEngine:
    """
    Thread-safe wrapper around faster-whisper.

    The model is loaded once via load() and reused for every transcribe()
    call.  A threading.Lock serialises concurrent transcription requests so
    model state is never corrupted by parallel threads.

    Usage
    -----
        engine = WhisperEngine()
        engine.load()
        text = engine.transcribe(pcm_bytes)   # pcm_bytes: int16, 16 kHz, mono
    """

    def __init__(
        self,
        model_size:   str = DEFAULT_MODEL_SIZE,
        device:       str = DEFAULT_DEVICE,
        compute_type: str = DEFAULT_COMPUTE_TYPE,
        language:     str = "en",
        num_workers:  int = DEFAULT_NUM_WORKERS,
    ):
        self._model_size   = model_size
        self._device       = device
        self._compute_type = compute_type
        self._language     = language
        self._num_workers  = num_workers

        self._model: WhisperModel | None = None
        # Serialise transcription — only one call runs the model at a time.
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        """True after load() has completed successfully."""
        return self._model is not None

    def is_alive(self) -> bool:
        """
        Return True while the engine is in a usable state.
        WhisperEngine is stateless between calls so 'alive' means 'loaded'.
        Used by ComponentWatchdog; always True after load() succeeds.
        """
        return self._model is not None

    def restart(self) -> None:
        """
        Reload the model.  Called by ComponentWatchdog if is_alive() returns False.
        Should not normally happen unless the CTranslate2 process dies.
        """
        logger.warning("WhisperEngine: reloading model after unexpected state.")
        try:
            self.load()
        except Exception as exc:
            logger.error("WhisperEngine: reload failed: %s", exc, exc_info=True)

    def load(self) -> None:
        """
        Download (first run only) and load the model into process memory.
        Blocking — call once at startup before any threads start.
        """
        logger.info(
            "Loading faster-whisper model '%s' on %s (%s, %d worker(s)) ...",
            self._model_size, self._device, self._compute_type, self._num_workers,
        )
        t0 = time.monotonic()
        self._model = WhisperModel(
            self._model_size,
            device         = self._device,
            compute_type   = self._compute_type,
            num_workers    = self._num_workers,
        )
        logger.info("WhisperEngine ready in %.1f s.", time.monotonic() - t0)

    def transcribe(self, pcm_bytes: bytes) -> str:
        """
        Convert raw int16 PCM bytes (16 kHz, mono) to text.

        Returns
        -------
        str
            Recognised text, or empty string if audio is too short / inaudible.

        Raises
        ------
        RuntimeError
            If load() has not been called yet.
        """
        if not self.is_loaded:
            raise RuntimeError("WhisperEngine.load() must be called before transcribe().")

        # --- Minimum duration guard ---
        # Reject anything shorter than MIN_AUDIO_SEC samples regardless of
        # what the VAD said — webrtcvad can pass very short bursts.
        num_samples = len(pcm_bytes) // 2           # int16 → 2 bytes per sample
        duration_sec = num_samples / 16_000
        if duration_sec < MIN_AUDIO_SEC:
            logger.debug(
                "Audio too short (%.2f s, min %.1f s) — skipped.",
                duration_sec, MIN_AUDIO_SEC,
            )
            return ""

        # --- Convert bytes → float32 in [-1, 1] ---
        # faster-whisper's transcribe() accepts numpy float32 arrays directly,
        # so we avoid any temp-file I/O.
        audio_np = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        t0 = time.monotonic()
        with self._lock:
            segments, _info = self._model.transcribe(
                audio_np,
                language                   = self._language,
                beam_size                  = 5,
                # Whisper's built-in VAD removes silent leading/trailing frames
                # before inference — reduces hallucination on quiet audio.
                vad_filter                 = True,
                vad_parameters             = dict(min_silence_duration_ms=300),
                # Disable context conditioning: each utterance is independent,
                # preventing prior transcriptions from biasing the next result.
                condition_on_previous_text = False,
                # No speaker timestamps needed in Phase 2.
                word_timestamps            = False,
            )
            # Segments is a lazy generator — materialise under lock so the
            # model state isn't modified by a concurrent call post-release.
            text = " ".join(seg.text.strip() for seg in segments).strip()

        elapsed = time.monotonic() - t0
        if text:
            logger.info(
                "Transcribed [%.2f s audio in %.2f s]: %r",
                duration_sec, elapsed, text,
            )
            log_slow("WhisperEngine.transcribe", elapsed, threshold=5.0)
        else:
            logger.debug(
                "Empty transcription (audio=%.2f s, inference=%.2f s).",
                duration_sec, elapsed,
            )

        return text
