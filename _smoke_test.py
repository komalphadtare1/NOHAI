"""
Phase 5 smoke test — AI engine, context memory, fallback routing.
No mic, no browser, no keypress. Ollama availability is probed but not required.
"""
import sys

# ---- ContextMemory ----
from noha.core.context_memory import ContextMemory

print("=== ContextMemory ===")
mem = ContextMemory(max_turns=3)
assert len(mem) == 0

mem.add("what time is it", "It is 10 PM.")
mem.add("open youtube", "Opening YouTube.")
msgs = mem.as_messages("tell me more")

# Check structure
assert msgs[0]["role"] == "system",    f"First msg should be system, got {msgs[0]['role']}"
assert msgs[1]["role"] == "user",      f"Second msg should be user, got {msgs[1]['role']}"
assert msgs[1]["content"] == "what time is it"
assert msgs[2]["role"] == "assistant"
assert msgs[-1]["role"] == "user"
assert msgs[-1]["content"] == "tell me more"
print(f"  as_messages(): {len(msgs)} messages (system + 2 turns + current). OK")

# Rolling eviction
mem.add("A", "B")
mem.add("C", "D")  # now at max (3), oldest "what time is it" evicted
msgs2 = mem.as_messages("?")
assert len(msgs2) == 1 + 3*2 + 1, f"Expected 8 msgs, got {len(msgs2)}"
print("  Rolling eviction: OK")

mem.clear()
assert len(mem) == 0
print("  clear(): OK")

# ---- AIEngine ----
from noha.core.ai_engine import AIEngine, DEFAULT_OLLAMA_URL
from noha.config.config_manager import config as _cfg_early

# Ensure ai_chat is on before testing (a prior test run may have saved it off)
_cfg_early.set("ai_chat", True); _cfg_early.save()

print("\n=== AIEngine ===")
engine = AIEngine(memory=ContextMemory(max_turns=5))
print(f"  model:    {engine.model!r}")
print(f"  base_url: {DEFAULT_OLLAMA_URL}")

available = engine.is_available()
print(f"  Ollama available: {available}")

if available:
    reply = engine.ask("In one sentence: what is Python?")
    assert isinstance(reply, str) and len(reply) > 0
    print(f"  ask() response: {reply[:80]!r}...")
    # Memory recorded
    assert len(engine.memory) == 1
    print("  Context stored after ask(): OK")
else:
    # Should return graceful offline message
    reply = engine.ask("hello")
    assert "ollama" in reply.lower() or "ai" in reply.lower() or "brain" in reply.lower()
    print(f"  Graceful offline message: {reply!r}")

# ---- Sanitiser ----
from noha.core.ai_engine import AIEngine as AE, _MD_STRIP
raw = "**Hello** world\n\n\n# Title\n`code`"
clean = AE._sanitise(raw)
assert "**" not in clean and "#" not in clean and "`" not in clean
print(f"  _sanitise(): {clean!r} — OK")

# ---- Config new keys ----
from noha.config.config_manager import config
print("\n=== Config Phase 5 keys ===")
for key in ("ai_chat", "ai_model", "ai_context_turns", "ai_timeout_sec"):
    val = config.get(key)
    print(f"  {key:20s} = {val!r}")
    assert val is not None, f"{key!r} missing from config!"

# ---- IntentRouter fallback wiring ----
from noha.core.intent_router import IntentRouter
from noha.skills.time_skill  import TimeSkill

print("\n=== IntentRouter AI fallback ===")
router = IntentRouter()
router.register(TimeSkill())

# No AI attached — no-match response expected
resp = router.route("tell me a story")
assert "didn't understand" in resp.lower(), f"Unexpected no-AI response: {resp!r}"
print("  No AI attached -> NO_MATCH_RESPONSE: OK")

# Attach engine
router.set_ai_fallback(engine)
if available:
    resp2 = router.route("tell me a very short joke")
    assert len(resp2) > 0 and "didn't understand" not in resp2.lower()
    print(f"  AI fallback response: {resp2[:60]!r}... OK")
else:
    resp2 = router.route("tell me a story")
    assert "ollama" in resp2.lower() or "running" in resp2.lower() or "brain" in resp2.lower()
    print(f"  AI offline fallback message: {resp2!r} OK")

# Skill still wins over AI
resp3 = router.route("what time is it")
assert "it's" in resp3.lower() or "am" in resp3.lower() or "pm" in resp3.lower()
print(f"  Skill still wins over AI: {resp3!r} OK")

# ---- ToggleSkill ai_chat alias ----
from noha.core.intent_router import IntentRouter as R2
from noha.skills.toggle_skill import ToggleSkill

print("\n=== ToggleSkill ai_chat ===")
r2 = R2()
r2.register_with_priority(ToggleSkill(), 5)
resp4 = r2.route("disable ai chat")
assert "disabled" in resp4.lower(), f"Expected 'disabled' in: {resp4!r}"
print(f"  'disable ai chat' -> {resp4!r} OK")
config.set("ai_chat", True); config.save()  # restore

# ---- SkillExecutor.attach_ai() ----
from noha.core.skill_executor import SkillExecutor
ex = SkillExecutor()
ex.load_skills()
ex.attach_ai()   # should not raise even if Ollama offline
print("\n  SkillExecutor.attach_ai(): OK")

print("\n=== ALL PASSED ===")
sys.exit(0)
