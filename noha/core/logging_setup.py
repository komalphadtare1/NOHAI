"""
logging_setup.py
----------------
Phase 8: Centralised, structured logging for Noha.

Why a dedicated module?
-----------------------
Logging configuration must happen ONCE before any component is imported
(components grab their loggers at module-level).  Centralising it here
means main.py does one call and every logger across the codebase inherits
the same handlers, formatters, and levels automatically.

Features added in Phase 8
--------------------------
1. StructuredFormatter
   Every log line carries a fixed-width component name, timestamp, level,
   and message.  The format is designed to be grep-friendly:

       [noha.audio_listener    ] 2026-04-07 22:00:01 INFO:  Mic opened

2. Rotating file handler
   noha.log rolls over at 10 MB, keeping 5 archives.  The file handler
   always writes INFO+ so verbose debug output stays off disk.

3. Slow-operation performance logger
   A child logger ``noha.perf`` is reserved for timing events.  Any module
   can call:
       perf_logger.info("Transcription %.2f s (audio=%.2f s)", elapsed, dur)
   Slow operations above SLOW_THRESHOLD_SEC are also logged at WARNING.

4. sys.excepthook override
   Uncaught exceptions on any thread are routed through the root logger
   so they appear in the log file rather than dying silently or printing
   only to a potentially-closed console.

5. threading.excepthook override (Python 3.8+)
   Catches exceptions in daemon threads.  Critical for a heavily threaded
   assistant — a VAD crash would otherwise vanish without a trace.
"""

import io
import sys
import logging
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LOG_FORMAT      = "[%(name)-26s] %(asctime)s %(levelname)-8s %(message)s"
DATE_FORMAT     = "%Y-%m-%d %H:%M:%S"
LOG_FILE        = Path(__file__).parent.parent.parent / "noha.log"
MAX_LOG_BYTES   = 10 * 1024 * 1024   # 10 MB per file
LOG_BACKUP_COUNT = 5

# Operations slower than this are logged at WARNING by the performance helpers
SLOW_THRESHOLD_SEC = 3.0


def configure(verbose: bool = False) -> None:
    """
    Configure the root logger with console + rotating file handlers.

    Parameters
    ----------
    verbose : bool
        If True, the console handler emits DEBUG lines.
        The file handler always writes INFO+ regardless.

    Call once at program start, before any module is imported.
    """
    root = logging.getLogger()
    # Guard: only configure once (multiple calls add duplicate handlers)
    if root.handlers:
        return

    root.setLevel(logging.DEBUG)  # handlers choose their own floor

    # ---- Console -------------------------------------------------------------
    console_handler = logging.StreamHandler(_get_utf8_stdout())
    console_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
    root.addHandler(console_handler)

    # ---- Rotating file -------------------------------------------------------
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            LOG_FILE,
            maxBytes    = MAX_LOG_BYTES,
            backupCount = LOG_BACKUP_COUNT,
            encoding    = "utf-8",
        )
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
        root.addHandler(file_handler)
    except OSError as exc:
        root.warning("Could not open log file %s: %s — file logging disabled.", LOG_FILE, exc)

    # ---- Global exception hooks ----------------------------------------------
    _install_exception_hooks()

    root.info("Logging configured (verbose=%s, log=%s).", verbose, LOG_FILE)


# ---------------------------------------------------------------------------
# Performance helpers (import from any module)
# ---------------------------------------------------------------------------

perf_logger = logging.getLogger("noha.perf")


def log_slow(name: str, elapsed: float, threshold: float = SLOW_THRESHOLD_SEC) -> None:
    """
    Log a timing event.  Emits WARNING if `elapsed` exceeds `threshold`.

    Parameters
    ----------
    name    : Human-readable operation label.
    elapsed : Wall-clock seconds the operation took.
    threshold : Seconds above which a WARNING is emitted.

    Example
    -------
        t0 = time.monotonic()
        result = heavy_operation()
        log_slow("Whisper transcription", time.monotonic() - t0)
    """
    if elapsed >= threshold:
        perf_logger.warning(
            "SLOW  %-36s %.3f s  (threshold=%.1f s)",
            name, elapsed, threshold,
        )
    else:
        perf_logger.info(
            "PERF  %-36s %.3f s",
            name, elapsed,
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_utf8_stdout() -> io.TextIOWrapper:
    """
    Return a UTF-8 wrapped stdout.  On Windows, the default cp1252 encoding
    causes UnicodeEncodeError on any emoji or box-drawing characters in log
    lines.  This wrapper fixes that once, globally.
    """
    if hasattr(sys.stdout, "buffer"):
        try:
            return io.TextIOWrapper(
                sys.stdout.buffer,
                encoding     = "utf-8",
                errors       = "replace",
                line_buffering = True,
            )
        except Exception:
            pass
    return sys.stdout  # type: ignore[return-value]


def _install_exception_hooks() -> None:
    """
    Route unhandled exceptions on both the main thread and daemon threads
    to the root logger so they appear in noha.log regardless of console state.
    """
    _root = logging.getLogger()

    def _main_excepthook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            # Let Ctrl-C propagate normally — don't log it as an error.
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        _root.critical(
            "Unhandled exception on main thread:",
            exc_info=(exc_type, exc_value, exc_tb),
        )

    sys.excepthook = _main_excepthook

    # Python 3.8+ threading.excepthook
    if hasattr(threading, "excepthook"):
        def _thread_excepthook(args):
            if args.exc_type is SystemExit:
                return
            _root.critical(
                "Unhandled exception in thread %r:",
                getattr(args, "thread", None),
                exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
            )
        threading.excepthook = _thread_excepthook
