"""
audio_listener.py
-----------------
Responsible for:
  1. Opening a single persistent microphone stream (no repeated open/close).
  2. Running WebRTC VAD to detect speech vs. silence frame-by-frame.
  3. Accumulating a complete speech utterance and enqueuing it for transcription.

Phase 2 additions
-----------------
- `state_callback`: optional callable(PipelineState) invoked on every
  LISTENING → RECORDING → LISTENING transition so the main pipeline can
  update its own state machine without polling.
- Raw-queue maxsize cap (RAW_QUEUE_MAXSIZE): if the VAD worker falls behind
  (e.g. CPU spike), oldest frames are discarded instead of RAM growing
  unboundedly.  A warning is logged when overflow occurs.
- Explicit `ring_buffer.clear()` after each utterance flush so partial-speech
  pre-roll never leaks across utterance boundaries.
- `_recording` flag exposed so external callers can query whether capture
  is actively buffering speech right now.
"""

import queue
import threading
import collections
import logging
from typing import Callable, Optional

import sounddevice as sd
import webrtcvad

from noha.core.pipeline_state import PipelineState

logger = logging.getLogger("noha.audio_listener")

# ----- tuneable constants ----------------------------------------------------
SAMPLE_RATE   = 16000          # Hz — required by both webrtcvad and faster-whisper
CHANNELS      = 1              # Mono
FRAME_MS      = 30             # ms per VAD frame (10 / 20 / 30 ms are valid choices)
FRAME_SAMPLES = (SAMPLE_RATE * FRAME_MS) // 1000   # 480 samples per frame
FRAME_BYTES   = FRAME_SAMPLES * 2                  # int16 → 2 bytes/sample

VAD_AGGRESSIVENESS   = 2       # 0 (permissive) – 3 (aggressive noise rejection)
SILENCE_THRESHOLD_MS = 1200    # ms of trailing silence before utterance is closed
PADDING_CHUNKS       = 10      # ring-buffer size of pre-speech frames to prepend
MAX_UTTERANCE_SEC    = 15      # hard cap — flushes even if speech never ends
MIN_UTTERANCE_SEC    = 0.3     # discard utterances shorter than this (noise bursts)

SILENCE_CHUNKS   = SILENCE_THRESHOLD_MS // FRAME_MS   # 40 frames
MAX_FRAMES       = (MAX_UTTERANCE_SEC * 1000) // FRAME_MS
MIN_FRAMES       = int((MIN_UTTERANCE_SEC * 1000) / FRAME_MS)

# Overflow protection: if VAD worker can't keep up, drop oldest raw frames
# rather than accumulating unbounded RAM.  1 000 frames ≈ 30 seconds buffer.
RAW_QUEUE_MAXSIZE = 1_000

# How many times to retry opening the microphone on transient errors
MIC_OPEN_RETRIES = 3
MIC_RETRY_DELAY  = 2.0   # seconds between mic-open attempts


class AudioListener:
    """
    Continuously reads from the microphone and places complete utterances
    (raw PCM bytes, 16-bit 16 kHz mono) onto `self.audio_queue`.

    Parameters
    ----------
    state_callback : callable(PipelineState), optional
        Called each time the internal VAD state transitions so the outer
        pipeline can update its own state display without polling.

    Usage
    -----
        def on_state(s): print(s)

        listener = AudioListener(state_callback=on_state)
        listener.start()
        pcm_bytes = listener.audio_queue.get()   # blocks until utterance ready
    """

    def __init__(self, state_callback: Optional[Callable[[PipelineState], None]] = None):
        self._vad            = webrtcvad.Vad(VAD_AGGRESSIVENESS)
        self.audio_queue     = queue.Queue()
        # Bounded raw queue — prevents unbounded memory if worker lags
        self._raw_queue      = queue.Queue(maxsize=RAW_QUEUE_MAXSIZE)
        self._thread: Optional[threading.Thread] = None
        self._stop_event     = threading.Event()
        self._stream: Optional[sd.RawInputStream] = None
        self._state_callback = state_callback

        self.running         = True   # Phase 9: Shared flag
        # Read-only property: True while speech is being buffered
        self._recording      = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_recording(self) -> bool:
        """True while speech onset has been detected and frames are buffering."""
        return self._recording

    def is_alive(self) -> bool:
        """
        Return True if the VAD worker thread is running.
        Used by ComponentWatchdog to detect unexpected thread death.
        """
        return self._thread is not None and self._thread.is_alive()

    def restart(self) -> None:
        """
        Stop and restart the listener cleanly.
        Called by ComponentWatchdog after unexpected thread death.
        """
        logger.warning("AudioListener: restarting after unexpected stop.")
        try:
            self.stop()
        except Exception as exc:
            logger.debug("AudioListener.stop() during restart: %s", exc)
        self.start()

    def start(self) -> None:
        """Open the microphone stream and launch the VAD worker thread."""
        if self._thread and self._thread.is_alive():
            logger.warning("AudioListener already running — ignoring duplicate start().")
            return

        self._stop_event.clear()

        # Open stream ONCE — never closed until stop() is called.
        # Retry on transient hardware errors (e.g. device still releasing).
        last_exc: Exception | None = None
        for attempt in range(1, MIC_OPEN_RETRIES + 1):
            try:
                import time as _time
                self._stream = sd.RawInputStream(
                    samplerate = SAMPLE_RATE,
                    channels   = CHANNELS,
                    dtype      = "int16",
                    blocksize  = FRAME_SAMPLES,
                    callback   = self._sd_callback,
                )
                self.running = True
                self._stream.start()
                logger.info(
                    "Microphone stream opened (%d Hz, %d ms frames).",
                    SAMPLE_RATE, FRAME_MS,
                )
                break
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Mic open failed (attempt %d/%d): %s",
                    attempt, MIC_OPEN_RETRIES, exc,
                )
                if attempt < MIC_OPEN_RETRIES:
                    import time as _time
                    _time.sleep(MIC_RETRY_DELAY)
        else:
            logger.error(
                "AudioListener: could not open microphone after %d attempts: %s",
                MIC_OPEN_RETRIES, last_exc,
            )
            return   # start failed — do not launch worker thread

        self._thread = threading.Thread(
            target = self._vad_worker,
            name   = "noha-vad-worker",
            daemon = True,
        )
        self._thread.start()
        self._notify_state(PipelineState.LISTENING)
        logger.info("AudioListener started — listening for speech.")

    def stop(self) -> None:
        """Gracefully shut down the mic stream and VAD worker."""
        self.running = False
        self._stop_event.set()
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if self._thread:
            self._thread.join(timeout=3)
            self._thread = None
        self._recording = False
        logger.info("AudioListener stopped.")

    # ------------------------------------------------------------------
    # Internal — sounddevice callback (hot path, must stay minimal)
    # ------------------------------------------------------------------

    def _sd_callback(self, indata, frames, time_info, status) -> None:
        """
        Invoked by sounddevice's internal thread for every audio block.
        MUST be minimal — any heavy work here causes audible dropouts.
        We use put_nowait + overflow detection so this never blocks.
        """
        if status:
            logger.debug("sounddevice status: %s", status)
        try:
            self._raw_queue.put_nowait(bytes(indata))
        except queue.Full:
            # Discard oldest frame to make room — log once per overflow run
            # to avoid flooding the log.
            try:
                self._raw_queue.get_nowait()   # drain oldest
                self._raw_queue.put_nowait(bytes(indata))
                logger.warning(
                    "Raw audio queue overflow — oldest frame discarded. "
                    "Consider reducing VAD_AGGRESSIVENESS or MAX_UTTERANCE_SEC."
                )
            except queue.Empty:
                pass

    # ------------------------------------------------------------------
    # Internal — VAD state machine (runs in noha-vad-worker thread)
    # ------------------------------------------------------------------

    def _vad_worker(self) -> None:
        """
        Reads raw PCM frames from _raw_queue, runs VAD, and assembles
        complete utterances into self.audio_queue.

        State machine
        -------------
          LISTENING  → speech frame detected                            → RECORDING
          RECORDING  → SILENCE_CHUNKS consecutive silent frames        → flush → LISTENING
          RECORDING  → MAX_UTTERANCE_SEC reached                       → flush → LISTENING
          Either     → MIN_UTTERANCE_SEC not met after flush           → discard (noise)
        """
        ring_buffer   = collections.deque(maxlen=PADDING_CHUNKS)
        voiced_frames: list[bytes] = []
        in_speech     = False
        silence_count = 0

        while self.running and not self._stop_event.is_set():
            try:
                frame = self._raw_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            # webrtcvad requires exactly FRAME_BYTES bytes — skip malformed blocks
            if len(frame) != FRAME_BYTES:
                logger.debug("Skipping malformed frame of %d bytes (expected %d).", len(frame), FRAME_BYTES)
                continue

            is_speech = self._is_speech(frame)

            # ---- WAITING FOR SPEECH ONSET --------------------------------
            if not in_speech:
                ring_buffer.append(frame)
                if is_speech:
                    in_speech     = True
                    silence_count = 0
                    self._recording = True
                    # Pre-roll: prepend ring buffer so onset syllable is captured
                    voiced_frames = list(ring_buffer)
                    self._notify_state(PipelineState.RECORDING)
                    logger.debug("Speech onset detected.")

            # ---- RECORDING SPEECH ----------------------------------------
            else:
                voiced_frames.append(frame)
                if is_speech:
                    silence_count = 0
                else:
                    silence_count += 1

                utterance_complete = (
                    silence_count >= SILENCE_CHUNKS        # natural speech end
                    or len(voiced_frames) >= MAX_FRAMES    # hard cap
                )

                if utterance_complete:
                    self._flush_utterance(voiced_frames)
                    # --- Reset all state cleanly ---
                    voiced_frames = []
                    in_speech     = False
                    silence_count = 0
                    self._recording = False
                    ring_buffer.clear()            # ← prevent pre-roll bleed
                    self._notify_state(PipelineState.LISTENING)

    def _flush_utterance(self, voiced_frames: list[bytes]) -> None:
        """
        Join frames, apply minimum-duration filter, and push to audio_queue.
        Short bursts (< MIN_UTTERANCE_SEC) are discarded as noise.
        Also emits a perf log so utterance capture latency is visible.
        """
        import time as _time
        t0 = _time.monotonic()
        if len(voiced_frames) < MIN_FRAMES:
            logger.debug(
                "Utterance too short (%d frames, min %d) — discarded as noise.",
                len(voiced_frames), MIN_FRAMES,
            )
            return

        pcm      = b"".join(voiced_frames)
        duration = len(voiced_frames) * FRAME_MS / 1000
        elapsed  = _time.monotonic() - t0
        logger.debug(
            "Utterance captured: %.2f s (%d bytes, flush=%.3f s).",
            duration, len(pcm), elapsed,
        )
        self.audio_queue.put(pcm)

    def _is_speech(self, frame: bytes) -> bool:
        """Wrapper around webrtcvad with error isolation."""
        try:
            return self._vad.is_speech(frame, SAMPLE_RATE)
        except Exception as exc:
            logger.debug("VAD error (frame skipped): %s", exc)
            return False

    def _notify_state(self, state: PipelineState) -> None:
        """Fire the optional state callback safely (never lets it crash the worker)."""
        if self._state_callback is None:
            return
        try:
            self._state_callback(state)
        except Exception as exc:
            logger.debug("state_callback raised: %s", exc)
