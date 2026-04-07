"""
Phase 8 smoke test: logging_setup, watchdog, config validation, failsafe pipeline.
No mic, no Ollama, no UI required.
"""
import sys
import time
import threading

# Must configure logging before anything else (Phase 8 requirement)
from noha.core import logging_setup
logging_setup.configure(verbose=False)

import logging
logger = logging.getLogger("test.phase8")

# =========================================================
# 1. logging_setup
# =========================================================
print("=== logging_setup ===")
root = logging.getLogger()
assert len(root.handlers) >= 1, "No handlers registered after configure()"
assert logging_setup.perf_logger is not None
print("  configure(): handlers registered OK")

# log_slow: fast path (should emit INFO)
logging_setup.log_slow("fast_op", 0.1, threshold=2.0)
# log_slow: slow path (should emit WARNING)
logging_setup.log_slow("slow_op", 5.0, threshold=2.0)
print("  log_slow() fast + slow: OK")

# =========================================================
# 2. ComponentWatchdog
# =========================================================
from noha.core.watchdog import ComponentWatchdog

print("\n=== ComponentWatchdog ===")
wd = ComponentWatchdog()

restart_count = [0]
always_dead   = lambda: False
always_alive  = lambda: True

def _restart():
    restart_count[0] += 1

# Register a healthy component — should never restart
wd.register("healthy", always_alive, _restart, max_restarts=3, cooldown_sec=0.1)
# Register a dead component with short cooldown
wd.register("dead",    always_dead,  _restart, max_restarts=3, cooldown_sec=0.1)

wd.start()
time.sleep(0.5)   # let watchdog run one check cycle... after WATCH_INTERVAL_SEC

# Can't wait 15s in a unit test — invoke _check_all directly
wd._check_all()
wd._check_all()   # second call — cooldown check

status = wd.status()
assert status["healthy"]["alive"] is True
assert status["healthy"]["restarts"] == 0, "Healthy component should not have been restarted"
assert status["dead"]["restarts"] >= 1, f"Dead component should have been restarted, got {status['dead']['restarts']}"
print(f"  Healthy: {status['healthy']['restarts']} restarts (expected 0) OK")
print(f"  Dead:    {status['dead']['restarts']} restarts (expected >=1) OK")

# Max restarts protection
wd2 = ComponentWatchdog()
wd2.register("crasher", always_dead, _restart, max_restarts=2, cooldown_sec=0.0)
for _ in range(5):
    wd2._check_all()
rec = wd2._components["crasher"]
assert rec.disabled, "Should be disabled after max_restarts exceeded"
print("  Max restart protection: OK")

wd.stop()

# =========================================================
# 3. Config type validation
# =========================================================
from noha.config.config_manager import config, ConfigManager
from pathlib import Path

print("\n=== Config type validation ===")
# Valid set
config.set("memory_enabled", True)
config.set("memory_enabled", False)
config.set("memory_enabled", True)
print("  bool set: OK")

# Type mismatch — should raise TypeError
try:
    config.set("memory_enabled", "yes")  # string for bool key
    assert False, "Should have raised TypeError"
except TypeError as e:
    print(f"  TypeError on bad type: {e!r} OK")

# Protected key — should raise PermissionError
try:
    config.set("cooldown_sec", 2)
    assert False, "Should have raised PermissionError"
except PermissionError as e:
    print(f"  PermissionError on protected key: OK")

# Unknown key
try:
    config.set("nonexistent_key_xyz", True)
    assert False, "Should have raised KeyError"
except KeyError:
    print("  KeyError on unknown key: OK")

# =========================================================
# 4. ProcessingPipeline failsafe response
# =========================================================
from main import ProcessingPipeline
from noha.core.pipeline_state import PipelineState
from noha.core.skill_executor import SkillExecutor

print("\n=== ProcessingPipeline failsafe ===")

class BrokenWhisper:
    is_loaded = True
    def transcribe(self, _): raise RuntimeError("Simulated transcription crash")
    def is_alive(self): return True

class BrokenExecutor:
    def execute(self, _): raise RuntimeError("Simulated skill crash")
    def skill_names(self): return []

import queue
aq = queue.Queue()
stop = threading.Event()
pipe = ProcessingPipeline(
    audio_queue = aq,
    whisper     = BrokenWhisper(),
    executor    = BrokenExecutor(),
    stop_event  = stop,
    ui_queue    = None,
)

# transcribe failsafe
result = pipe._transcribe(b"\x00" * 3200)
assert result == "", f"Expected empty string on transcribe error, got {result!r}"
print("  _transcribe failsafe: OK")

# execute failsafe
result2 = pipe._execute("open notepad")
assert result2 == ProcessingPipeline.FAILSAFE_RESPONSE, f"Unexpected: {result2!r}"
print(f"  _execute failsafe: {result2!r} OK")

# is_alive / restart
pipe.start()
time.sleep(0.1)
assert pipe.is_alive(), "Thread should be alive after start()"
stop.set()
pipe.join(timeout=2)
print("  is_alive/restart cycle: OK")

# =========================================================
# 5. AudioListener is_alive / restart API
# =========================================================
from noha.core.audio_listener import AudioListener

print("\n=== AudioListener.is_alive ===")
al = AudioListener()
assert not al.is_alive(), "Should not be alive before start()"
print("  is_alive before start: OK")
# Don't call start() — no mic in CI. Just confirm method exists.
assert callable(al.restart), "restart() must be callable"
print("  restart() is callable: OK")

print("\n=== ALL PASSED ===")
sys.exit(0)
