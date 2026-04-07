"""
Phase 7 smoke test: MemoryManager, AutomationEngine, MemorySkill, AutomationSkill.
No mic, no Ollama, no UI. Runs to completion in ~5 seconds.
"""
import sys
import time

# =========================================================
# 1. MemoryManager
# =========================================================
from noha.core.memory_manager import MemoryManager
from pathlib import Path

print("=== MemoryManager ===")
# Use a temp file, not the real data/memory.json
TMP_MEM = Path(__file__).parent / "data" / "_test_memory.json"
TMP_MEM.unlink(missing_ok=True)

mem = MemoryManager(path=TMP_MEM)

# save / get
mem.save("favorite_app", "Spotify", tags=["preference"])
assert mem.get("favorite_app") == "Spotify", "get() failed"
print("  save/get: OK")

# tagged retrieval
results = mem.list_by_tag("preference")
assert "favorite_app" in results
print("  list_by_tag: OK")

# search
hits = mem.search("spotify")
assert "favorite_app" in hits
print("  search: OK")

# delete
assert mem.delete("favorite_app") is True
assert mem.get("favorite_app") is None
print("  delete: OK")

# clear all
mem.save("k1", "v1")
mem.save("k2", "v2")
count = mem.clear_all()
assert count == 2
print("  clear_all: OK")

# build_ai_context
mem.save("home_city", "London", tags=["preference"])
ctx = mem.build_ai_context()
assert "home_city" in ctx and "London" in ctx
print("  build_ai_context: OK")

# persist + reload
mem.flush()
mem2 = MemoryManager(path=TMP_MEM)
assert mem2.get("home_city") == "London"
print("  persist/reload: OK")

TMP_MEM.unlink(missing_ok=True)

# =========================================================
# 2. AutomationEngine
# =========================================================
from noha.core.automation_engine import AutomationEngine
from pathlib import Path

print("\n=== AutomationEngine ===")
TMP_AUTO = Path(__file__).parent / "data" / "_test_automations.json"
TMP_AUTO.unlink(missing_ok=True)

import noha.core.automation_engine as _ae_mod
_ae_mod._RULES_PATH = TMP_AUTO

eng = AutomationEngine()

# add_rule validation
try:
    eng.add_rule("bad trigger", {"type": "unknown"}, {"type": "skill", "command": "volume down"})
    assert False, "should have raised"
except ValueError:
    print("  bad trigger rejected: OK")

try:
    eng.add_rule("bad cmd", {"type": "time", "hour": 22, "minute": 0},
                 {"type": "skill", "command": "rm -rf /"})
    assert False, "should have raised for unsafe chars"
except ValueError:
    print("  unsafe command rejected: OK")

# add valid rule
rid = eng.add_rule(
    "test rule",
    {"type": "time", "hour": 23, "minute": 59},
    {"type": "skill", "command": "volume down"},
)
assert rid.startswith("rule_")
print(f"  add_rule: OK ({rid})")

# list
rules = eng.list_rules()
assert len(rules) == 1
print("  list_rules: OK")

# disable
eng.set_enabled(rid, False)
assert eng.get_rule(rid)["enabled"] is False
print("  set_enabled: OK")

# remove
removed = eng.remove_rule(rid)
assert removed is True
assert len(eng.list_rules()) == 0
print("  remove_rule: OK")

TMP_AUTO.unlink(missing_ok=True)

# =========================================================
# 3. MemorySkill
# =========================================================
from noha.skills.memory_skill import MemorySkill
from noha.core.memory_manager import MemoryManager
from noha.config.config_manager import config

print("\n=== MemorySkill ===")
config.set("memory_enabled", True)
skill = MemorySkill()

assert skill.can_handle("remember that my favorite app is Spotify")
resp = skill.execute("remember that my favorite app is spotify")
assert "spotify" in resp.lower(), f"Unexpected: {resp!r}"
print(f"  save: {resp!r} OK")

assert skill.can_handle("what do you remember about favorite")
resp2 = skill.execute("what do you remember about favorite")
assert "spotify" in resp2.lower(), f"Unexpected: {resp2!r}"
print(f"  recall search: {resp2[:60]!r} OK")

assert skill.can_handle("do you know my favorite app")
resp3 = skill.execute("do you know my favorite app")
assert "spotify" in resp3.lower(), f"Unexpected: {resp3!r}"
print(f"  recall key: {resp3!r} OK")

assert skill.can_handle("forget my favorite app")
resp4 = skill.execute("forget my favorite app")
assert "forgotten" in resp4.lower() or "done" in resp4.lower(), f"Unexpected: {resp4!r}"
print(f"  forget: {resp4!r} OK")

# note saving
assert skill.can_handle("make a note call dentist on friday")
resp5 = skill.execute("make a note call dentist on friday")
assert "note saved" in resp5.lower(), f"Unexpected: {resp5!r}"
print(f"  note: {resp5!r} OK")

# =========================================================
# 4. AutomationSkill
# =========================================================
from noha.skills.automation_skill import AutomationSkill

print("\n=== AutomationSkill ===")
config.set("automation_enabled", True)
auto_skill = AutomationSkill()

# can_handle
assert auto_skill.can_handle("every day at 10 pm lower volume")
assert auto_skill.can_handle("list automations")
assert auto_skill.can_handle("clear all automations")
print("  can_handle: OK")

# create rule
resp6 = auto_skill.execute("every day at 10 pm volume down")
assert "rule_" in resp6.lower() or "done" in resp6.lower(), f"Unexpected: {resp6!r}"
print(f"  create rule: {resp6[:80]!r} OK")

# list
resp7 = auto_skill.execute("list automations")
assert "automation" in resp7.lower(), f"Unexpected: {resp7!r}"
print(f"  list: {resp7[:80]!r} OK")

# clear
resp8 = auto_skill.execute("clear all automations")
assert "cleared" in resp8.lower(), f"Unexpected: {resp8!r}"
print(f"  clear all: {resp8!r} OK")

# =========================================================
# 5. Config keys
# =========================================================
from noha.config.config_manager import config

print("\n=== Config Phase 7 keys ===")
for key in ("memory_enabled", "automation_enabled"):
    val = config.get(key)
    print(f"  {key:22s} = {val!r}")
    assert val is not None, f"Missing key: {key!r}"

print("\n=== ALL PASSED ===")
sys.exit(0)
