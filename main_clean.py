"""
main.py
-------
Noha Phase 9   Headless Mode & Voice Shutdown

Architecture
------------

                                                                      
     Thread: noha-vad-worker  (AudioListener)                        
       Mic   WebRTC VAD   audio_queue (utterance PCM bytes)          
                                                                       
                               Queue.put()
                                                                       
     Thread: noha-processing-pipeline                                
       audio_queue.get()                                             
            WhisperEngine.transcribe()   [PROCESSING]               
            dedup check                                             
            SkillExecutor.execute()      [EXECUTING]                
            UIEvent   ui_queue           [  UI thread]              
                                                                      
                                                                      
     Thread: noha-tts-worker   (pyttsx3   active in ALL modes)      
                                                                      
                                                                      
     Thread: noha-automation   (AutomationEngine trigger loop)       
                                                                      
                                                                      
     Thread: noha-watchdog     (ComponentWatchdog health monitor)    
                                                                      
                                                                      
     Thread: noha-tray         (pystray system tray   UI mode only)  
                                                                      
                                                                      
     Main thread: Tkinter mainloop (NohaWindow)  [--no-ui/--headless: wait]  
                                                                      

Phase 9 changes
---------------
1. --headless flag: no GUI, no system tray.  Core pipeline + TTS still run.
   Use case: running Noha as a background service / on a headless server.
2. TTS (pyttsx3) now starts in ALL modes (GUI, --no-ui, --headless) so that
   voice shutdown ("exit noha" / "shutdown assistant" / ...) can speak
   "Goodbye" before terminating.
3. ShutdownSkill is wired via executor.inject_shutdown_callback() with the
   same _trigger_shutdown() function used by SIGINT/SIGTERM/window-close.
   This guarantees one consistent shutdown path regardless of trigger source.
4. --headless and --no-ui are functionally equivalent for the core loop;
   --headless is the canonical name going forward.

Phase 8 changes (retained)
----------------------------
1. Logging through noha.core.logging_setup.configure().
2. ComponentWatchdog monitors and auto-restarts threads.
3. Per-operation timing and slow warnings.
4. Graceful ordered shutdown sequence.
5. Config saved on clean shutdown.
6. --no-ui and --verbose flags remain fully supported.
"""   
                                                                      
     Thread: noha-tray         (pystray system tray)                 
                                                                      
                                                                      
     Main thread: Tkinter mainloop (NohaWindow)     [--no-ui: wait]  
                                                                      

Phase 8 changes
---------------
1. Logging now goes through noha.core.logging_setup.configure() which:
   - Sets up UTF-8 console + rotating file handler in one call.
   - Installs sys.excepthook and threading.excepthook so every unhandled
     exception is captured in noha.log even from daemon threads.
2. ComponentWatchdog monitors AudioListener, ProcessingPipeline, and
   AutomationEngine; restarts them automatically on unexpected death.
3. ProcessingPipeline tracks per-operation timing and calls log_slow()
   for transcription and skill execution steps.
4. Startup is wrapped in a try/except so a bad component (e.g. missing
   mic driver) causes a graceful log+exit rather than a raw traceback.
5. Shutdown sequence is fully ordered:
     stop_event   pipeline.join   listener.stop  
     automation.stop   watchdog.stop   memory.flush   tts.stop
6. Config is saved on clean shutdown so any runtime toggles survive restarts.
7. --no-ui and --verbose flags remain fully supported.
"""

import sys
import time
import queue
import signal
import logging
import threading

# ---- Phase 8: logging must be configured FIRST before any other import ----
# We import logging_setup early so its configure() call can be made before
# any component grabs its module-level logger.
from noha.core import logging_setup   # noqa: E402 (order is intentional)

from noha.core.audio_listener   import AudioListener
from noha.core.whisper_engine   import WhisperEngine
from noha.core.skill_executor   import SkillExecutor
from noha.core.pipeline_state   import PipelineState
from noha.core.watchdog         import watchdog

from ui.ui_events import (
    StateChangedEvent, UserSpokeEvent,
    NohaRespondedEvent, ErrorEvent, ShutdownEvent,
)

logger = logging.getLogger("noha.main")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEDUP_WINDOW_SEC     = 3.0    # suppress repeat commands within this window
SLOW_SKILL_THRESHOLD = 2.0    # log.warning if skill takes longer than this


# ---------------------------------------------------------------------------
# ProcessingPipeline
# ---------------------------------------------------------------------------

class ProcessingPipeline:
    """
    Single-threaded audio   transcribe   execute pipeline.

    Phase 8 additions
    -----------------
    - Per-step timing with log_slow() warnings.
    - Failsafe response string on unexpected errors.
    - is_alive() / restart() for watchdog integration.
    - All UI events emitted through a try/except so a broken UI queue
      never crashes the pipeline.
    """

    FAILSAFE_RESPONSE = "Something went wrong, but I'm still running."

    def __init__(
        self,
        audio_queue: queue.Queue,
        whisper:     WhisperEngine,
        executor:    SkillExecutor,
        stop_event:  threading.Event,
        ui_queue:    queue.Queue | None = None,
    ) -> None:
        self._audio_queue = audio_queue
        self._whisper     = whisper
        self._executor    = executor
        self._stop_event  = stop_event
        self._ui_queue    = ui_queue

        self._state      = PipelineState.IDLE
        self._last_text  = ""
        self._last_time  = 0.0

        self._thread = threading.Thread(
            target = self._run,
            name   = "noha-processing-pipeline",
            daemon = True,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._thread.is_alive():
            logger.warning("ProcessingPipeline already running   ignoring start().")
            return
        self._thread = threading.Thread(
            target = self._run, name="noha-processing-pipeline", daemon=True,
        )
        self._thread.start()
        logger.info("ProcessingPipeline started.")

    def join(self, timeout: float = 5.0) -> None:
        self._thread.join(timeout=timeout)

    def is_alive(self) -> bool:
        """Used by ComponentWatchdog."""
        return self._thread.is_alive()

    def restart(self) -> None:
        """Called by ComponentWatchdog on unexpected thread death."""
        logger.warning("ProcessingPipeline: restarting after unexpected stop.")
        self.start()

    # ------------------------------------------------------------------
    # Internal loop
    # ------------------------------------------------------------------

    def _run(self) -> None:
        """Main processing loop."""
        logger.info("ProcessingPipeline loop begin.")
        self._set_state(PipelineState.LISTENING)

        while not self._stop_event.is_set():
            try:
                pcm_bytes = self._audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            except Exception as exc:
                logger.error("Pipeline: unexpected queue error: %s", exc, exc_info=True)
                continue

            # ---- TRANSCRIPTION ------------------------------------------
            self._set_state(PipelineState.PROCESSING)
            t0   = time.monotonic()
            text = self._transcribe(pcm_bytes)
            logging_setup.log_slow("Pipeline.transcribe", time.monotonic() - t0, 5.0)

            if not text:
                self._set_state(PipelineState.LISTENING)
                continue

            if self._is_duplicate(text):
                logger.info("Duplicate command suppressed: %r", text)
                self._set_state(PipelineState.LISTENING)
                continue

            self._record_seen(text)
            self._emit_user_spoke(text)

            # ---- SKILL EXECUTION ----------------------------------------
            self._set_state(PipelineState.EXECUTING)
            t1       = time.monotonic()
            response = self._execute(text)
            logging_setup.log_slow("Pipeline.execute", time.monotonic() - t1, SLOW_SKILL_THRESHOLD)

            self._emit_response(response)
            self._set_state(PipelineState.LISTENING)

        self._set_state(PipelineState.IDLE)
        self._emit(ShutdownEvent())
        logger.info("ProcessingPipeline loop end.")

    # ------------------------------------------------------------------
    # Step helpers   fully isolated so exceptions cannot cascade
    # ------------------------------------------------------------------

    def _transcribe(self, pcm_bytes: bytes) -> str:
        try:
            return self._whisper.transcribe(pcm_bytes)
        except Exception as exc:
            logger.error("Transcription failed: %s", exc, exc_info=True)
            self._emit(ErrorEvent(f"Transcription error: {exc}"))
            return ""

    def _execute(self, text: str) -> str:
        try:
            return self._executor.execute(text)
        except Exception as exc:
            logger.error(
                "Skill execution failed for %r: %s", text, exc, exc_info=True,
            )
            return self.FAILSAFE_RESPONSE

    # ------------------------------------------------------------------
    # Deduplication
    # ------------------------------------------------------------------

    def _is_duplicate(self, text: str) -> bool:
        return (
            text == self._last_text
            and (time.monotonic() - self._last_time) < DEDUP_WINDOW_SEC
        )

    def _record_seen(self, text: str) -> None:
        self._last_text = text
        self._last_time = time.monotonic()

    # ------------------------------------------------------------------
    # State machine
    # ------------------------------------------------------------------

    def _set_state(self, state: PipelineState) -> None:
        if state == self._state:
            return
        self._state = state
        logger.debug("State: %s", state.name)
        self._emit(StateChangedEvent(state))

        if self._ui_queue is None:
            label = {
                PipelineState.IDLE:       "[IDLE]       Noha standby.",
                PipelineState.LISTENING:  "[LISTENING]  Waiting for speech ...",
                PipelineState.RECORDING:  "[RECORDING]  Speech detected ...",
                PipelineState.PROCESSING: "[PROCESSING] Transcribing ...",
                PipelineState.EXECUTING:  "[EXECUTING]  Running skill ...",
            }.get(state, f"[{state.name}]")
            print(f"\n  >> {label}")

    def _emit_user_spoke(self, text: str) -> None:
        logger.info("Recognised: %r", text)
        self._emit(UserSpokeEvent(text)) if self._ui_queue else print(f'\n  You said: "{text}"')

    def _emit_response(self, text: str) -> None:
        logger.info("Response: %r", text)
        self._emit(NohaRespondedEvent(text)) if self._ui_queue else print(f'  Noha:     "{text}"')

    def _emit(self, event) -> None:
        if self._ui_queue is None:
            return
        try:
            self._ui_queue.put_nowait(event)
        except queue.Full:
            logger.warning("UI event queue full   dropping event: %r", event)
        except Exception as exc:
            logger.debug("UI emit error: %s", exc)


# ---------------------------------------------------------------------------
# Audio state   pipeline bridge
# ---------------------------------------------------------------------------

def _make_audio_state_callback(pipeline: ProcessingPipeline):
    def _cb(audio_state: PipelineState) -> None:
        if audio_state == PipelineState.RECORDING:
            pipeline._set_state(PipelineState.RECORDING)
    return _cb


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # ---- Phase 8/9: configure logging FIRST, before any component import ----
    verbose  = "--verbose" in sys.argv or "-v" in sys.argv
    no_ui    = "--no-ui" in sys.argv
    headless = "--headless" in sys.argv
    # --headless implies --no-ui (no window, no tray)
    if headless:
        no_ui = True
    logging_setup.configure(verbose=verbose)

    logger.info("=" * 60)
    logger.info("Noha Phase 9 -- Headless Mode & Voice Shutdown")
    logger.info("=" * 60)
    logger.info(
        "PID=%d  verbose=%s  no_ui=%s  headless=%s",
        __import__("os").getpid(), verbose, no_ui, headless,
    )

    # ---- Build and load core components -----------------------------------
    # Each step is wrapped so a single component failure doesn't crash the
    # entire startup   it logs a clear error and exits cleanly.
    try:
        whisper  = WhisperEngine()
        executor = SkillExecutor()
        whisper.load()
        executor.load_skills()
        executor.attach_ai()
    except Exception as exc:
        logger.critical("Fatal startup error: %s", exc, exc_info=True)
        print(f"\n  FATAL: Could not start Noha   {exc}\n  See noha.log for details.")
        sys.exit(1)

    # ---- Phase 7: Automation engine ---------------------------------------
    try:
        from noha.core.automation_engine import automation_engine
        automation_engine.inject_executor(executor)
        automation_engine.start()
    except Exception as exc:
        logger.error("AutomationEngine failed to start: %s", exc, exc_info=True)
        automation_engine = None

    # ---- Shutdown coordination --------------------------------------------
    stop_event = threading.Event()

    def _trigger_shutdown(*, reason: str = "signal") -> None:
        if stop_event.is_set():
            return  # already shutting down
        logger.info("Shutdown triggered by: %s", reason)
        print("\n\n  Shutting down Noha ... please wait.")
        stop_event.set()

    def _handle_signal(sig, frame) -> None:
        _trigger_shutdown(reason=f"signal {sig}")

    signal.signal(signal.SIGINT,  _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # ---- Wire objects -------------------------------------------------------
    ui_queue: queue.Queue | None = queue.Queue(maxsize=256) if not no_ui else None

    listener = AudioListener()
    pipeline = ProcessingPipeline(
        audio_queue = listener.audio_queue,
        whisper     = whisper,
        executor    = executor,
        stop_event  = stop_event,
        ui_queue    = ui_queue,
    )
    listener._state_callback = _make_audio_state_callback(pipeline)

    # ---- TTS (all modes -- required for voice-shutdown 'Goodbye') ---------
    tts = None
    try:
        from ui.tts_worker import TTSWorker
        tts = TTSWorker()
        tts.start()
    except Exception as exc:
        logger.warning("TTS unavailable: %s", exc)

    # ---- Phase 9: Wire ShutdownSkill so voice commands can exit gracefully --
    executor.inject_shutdown_callback(
        fn         = lambda: _trigger_shutdown(reason="voice command"),
        tts_worker = tts,
    )

    # ---- Start backend threads --------------------------------------------
    try:
        pipeline.start()
        listener.start()
    except Exception as exc:
        logger.critical("Failed to start core threads: %s", exc, exc_info=True)
        sys.exit(1)

    # ---- Phase 8: Watchdog -----------------------------------------------
    watchdog.register(
        name         = "AudioListener",
        is_alive     = listener.is_alive,
        restart      = listener.restart,
        max_restarts = 5,
        cooldown_sec = 15.0,
    )
    watchdog.register(
        name         = "ProcessingPipeline",
        is_alive     = pipeline.is_alive,
        restart      = pipeline.restart,
        max_restarts = 5,
        cooldown_sec = 10.0,
    )
    if automation_engine is not None:
        watchdog.register(
            name         = "AutomationEngine",
            is_alive     = automation_engine._thread.is_alive,
            restart      = automation_engine.start,
            max_restarts = 3,
            cooldown_sec = 30.0,
        )
    watchdog.start()

    # ==========================================================
    # UI MODE (default)
    # ==========================================================
    if not no_ui:
        try:
            from ui.main_window import NohaWindow
            from ui.system_tray import SystemTrayIcon
            from noha.config.config_manager import config as _cfg
            from noha.core.ai_engine import AIEngine as _AIE

            ai_model   = _cfg.get("ai_model", "llama3")
            ai_enabled = _cfg.is_feature_enabled("ai_chat")
            if ai_enabled:
                _ae = _AIE()
                ai_status = (
                    f"{ai_model} (online)"
                    if _ae.is_available()
                    else f"{ai_model} (Ollama not running)"
                )
            else:
                ai_status = "disabled"

            logger.info("Skills: %s", executor.skill_names())
            logger.info("AI fallback: %s", ai_status)

            window = NohaWindow(
                ui_queue   = ui_queue,
                tts_worker = tts,
                on_close   = lambda: _trigger_shutdown(reason="window close"),
            )

            tray = SystemTrayIcon(
                window     = window,
                on_exit    = lambda: _trigger_shutdown(reason="tray exit"),
                tts_worker = tts,
            )
            window._tray = tray
            tray.start()

            ui_queue.put_nowait(
                NohaRespondedEvent(
                    f"Hello! I'm Noha (Phase 8).\n"
                    f"Skills: {', '.join(executor.skill_names())}\n"
                    f"AI: {ai_status}"
                )
            )

            window.run()   # blocks until window is closed
            _trigger_shutdown(reason="mainloop exit")

        except Exception as exc:
            logger.critical("UI layer crashed: %s", exc, exc_info=True)
            _trigger_shutdown(reason="UI crash")

    # ==========================================================
    # CLI FALLBACK MODE (--no-ui) or HEADLESS MODE (--headless)
    # ==========================================================
    else:
        from noha.config.config_manager import config as _cfg
        from noha.core.ai_engine import AIEngine as _AIE

        ai_model   = _cfg.get("ai_model", "llama3")
        ai_enabled = _cfg.is_feature_enabled("ai_chat")
        if ai_enabled:
            _ae       = _AIE()
            ai_status = (
                f"{ai_model} (online)"
                if _ae.is_available()
                else f"{ai_model} (Ollama not running)"
            )
        else:
            ai_status = "disabled"

        if headless:
            print()
            print("  +----------------------------------------------------+")
            print("  |  Noha  [HEADLESS MODE] -- no GUI, no tray          |")
            print("  |  Say 'exit noha' or 'shutdown assistant' to stop  |")
            print("  |  Or press Ctrl+C                                  |")
            print("  +----------------------------------------------------+")
        else:
            print()
            print("  +----------------------------------------------------+")
            print("  |  Noha Phase 9 listening ...   (Ctrl+C to quit)    |")
            print("  +----------------------------------------------------+")
        print()
        print("  Skills loaded:", executor.skill_names())
        print(f"  AI fallback:   {ai_status}")
        print("  Watchdog:      active")
        print("  Voice shutdown: 'exit noha' / 'shutdown assistant' / 'stop listening'")
        print()

        try:
            stop_event.wait()
        except KeyboardInterrupt:
            _trigger_shutdown(reason="KeyboardInterrupt")

    # ==========================================================
    # Ordered shutdown
    # ==========================================================
    logger.info("--- Shutdown sequence begin ---")

    logger.info("Stopping watchdog ...")
    try:
        watchdog.stop()
    except Exception as exc:
        logger.debug("Watchdog stop error: %s", exc)

    logger.info("Stopping processing pipeline ...")
    try:
        pipeline.join(timeout=5)
    except Exception as exc:
        logger.debug("Pipeline join error: %s", exc)

    logger.info("Stopping audio listener ...")
    try:
        listener.stop()
    except Exception as exc:
        logger.debug("Listener stop error: %s", exc)

    logger.info("Stopping automation engine ...")
    if automation_engine is not None:
        try:
            automation_engine.stop()
        except Exception as exc:
            logger.debug("Automation stop error: %s", exc)

    logger.info("Flushing memory to disk ...")
    try:
        from noha.core.memory_manager import memory as _mem
        _mem.flush()
    except Exception as exc:
        logger.debug("Memory flush error: %s", exc)

    logger.info("Saving config ...")
    try:
        from noha.config.config_manager import config as _cfg
        _cfg.save()
    except Exception as exc:
        logger.debug("Config save error: %s", exc)

    if tts:
        logger.info("Stopping TTS worker ...")
        try:
            tts.stop()
        except Exception as exc:
            logger.debug("TTS stop error: %s", exc)

    logger.info("--- Shutdown sequence complete ---")
    logger.info("Noha stopped cleanly. Goodbye.")
    print("\n  Noha stopped. Goodbye.\n")


if __name__ == "__main__":
    main()
