"""
skill_executor.py
-----------------
Responsible for:
  1. Auto-discovering all BaseSkill subclasses from noha/skills/ via pkgutil.
  2. Registering them with IntentRouter at the correct priority.
  3. Providing execute() as the single entry point for the pipeline.
  4. (Phase 5) Optionally attaching an AIEngine as a no-match fallback.

Phase 5 — AI integration
-------------------------
- attach_ai() builds an AIEngine + ContextMemory from config values and
  passes them to the router via set_ai_fallback().  Called by main.py after
  load_skills() so AI is always last in the dispatch chain.
- SKILL_PRIORITIES unchanged — ToggleSkill remains highest priority.

Full dispatch priority order (Phase 5):
    5   ToggleSkill    — feature toggle + status queries
   10   YouTubeSkill   — YouTube search + playback
   20   WebSkill       — web search + site opening
   30   VolumeSkill    — volume / mute
   30   TimeSkill      — date / time
   50   OpenAppSkill   — native Windows apps
  100   (default)      — new skills automatically placed here
  ---   AIEngine       — fallback: only when ALL skills fail to match
"""

import pkgutil
import importlib
import inspect
import logging
from typing import List, Optional

import noha.skills as skills_pkg
from noha.skills.base_skill import BaseSkill
from noha.core.intent_router import IntentRouter, DEFAULT_PRIORITY
from noha.config.config_manager import config

logger = logging.getLogger("noha.skill_executor")

# Priority table — class name (str) → priority int.
# Skills absent from this dict get DEFAULT_PRIORITY (100).
#
# Phase 4 order (lower = checked first):
#    5  ToggleSkill    — must match before anything else ("enable youtube")
#   10  YouTubeSkill   — most specific patterns ("play X on youtube")
#   20  WebSkill       — medium specificity ("search for X", "open github")
#   30  VolumeSkill    — offline, unambiguous keywords
#   30  TimeSkill      — offline, unambiguous keywords
#   50  OpenAppSkill   — broad verb+map pattern; after WebSkill
#  100  (default)      — anything new added to skills/
SKILL_PRIORITIES: dict[str, int] = {
    "ShutdownSkill":    1,    # Phase 9: highest priority -- must be first
    "ReplaySkill":      2,    # Phase 12: replay before all content skills
    "ToggleSkill":      5,
    "MemorySkill":      8,    # Phase 7: must run before generic skills
    "AutomationSkill": 9,    # Phase 7: must run before generic skills
    "YouTubeSkill":     10,
    "WebSkill":         20,
    "VolumeSkill":      30,
    "TimeSkill":        30,
    "FileSkill":        40,    # Phase 16: file finding (must run before OpenAppSkill)
    "OpenAppSkill":     50,
}


class SkillExecutor:
    """
    Discovers, prioritises, and registers all skills found in noha/skills/.

    Usage
    -----
        executor = SkillExecutor()
        executor.load_skills()
        response = executor.execute("open notepad")
    """

    def __init__(self) -> None:
        self._router = IntentRouter()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_skills(self) -> None:
        """
        Walk `noha.skills`, import every module, instantiate every concrete
        BaseSkill subclass, and register it at the configured priority.
        """
        discovered: List[BaseSkill] = []

        for _finder, module_name, _is_pkg in pkgutil.walk_packages(
            path   = skills_pkg.__path__,
            prefix = skills_pkg.__name__ + ".",
        ):
            try:
                module = importlib.import_module(module_name)
            except Exception as exc:
                logger.error("Failed to import skill module '%s': %s", module_name, exc)
                continue

            for _attr_name, obj in inspect.getmembers(module, inspect.isclass):
                if (
                    issubclass(obj, BaseSkill)
                    and obj is not BaseSkill
                    and obj.__module__ == module_name   # skip re-imported classes
                ):
                    try:
                        instance = obj()
                        discovered.append(instance)
                        logger.debug("Discovered skill: %s", obj.__name__)
                    except Exception as exc:
                        logger.error(
                            "Failed to instantiate '%s': %s", obj.__name__, exc
                        )

        # Register each skill at its configured priority
        for skill in discovered:
            priority = SKILL_PRIORITIES.get(skill.__class__.__name__, DEFAULT_PRIORITY)
            self._router.register_with_priority(skill, priority)

        logger.info(
            "SkillExecutor ready — %d skill(s) loaded: %s",
            len(discovered),
            [(s.__class__.__name__, SKILL_PRIORITIES.get(s.__class__.__name__, DEFAULT_PRIORITY))
             for s in sorted(discovered, key=lambda s: SKILL_PRIORITIES.get(s.__class__.__name__, DEFAULT_PRIORITY))],
        )

    def execute(self, text: str) -> str:
        """
        Route text through the skill pipeline and return the response.

        Records every successful execution into HistoryManager (Phase 12).
        History recording is skipped for replays (to avoid recursive history).
        """
        response = self._router.route(text)
        # Record in history (lazy import to avoid circular import at load time)
        try:
            from noha.core.history_manager import history
            if config.is_feature_enabled("history_enabled"):
                # Identify which skill handled it (best-effort: scan entries)
                skill_name = self._find_skill_name(text.strip().lower())
                history.record(
                    command  = text.strip().lower(),
                    response = response,
                    skill    = skill_name,
                )
        except Exception as exc:
            logger.warning("History recording failed: %s", exc)
        return response

    def _find_skill_name(self, normalised: str) -> str:
        """Return the class name of the first skill that can_handle() the text."""
        for skill in self._router._skills:
            try:
                if skill.can_handle(normalised):
                    return skill.__class__.__name__
            except Exception:
                pass
        return "AI"

    def attach_ai(self) -> None:
        """
        Build an AIEngine + ContextMemory from current config and attach them
        to the router as the no-match fallback.  Also injects a MemoryManager
        reference so the AI context includes stored user preferences.

        Called by main.py after load_skills(). Safe to call multiple times.
        """
        if not config.is_feature_enabled("ai_chat"):
            logger.info("AI fallback not attached -- ai_chat disabled in config.")
            return

        try:
            from noha.core.ai_engine     import AIEngine
            from noha.core.context_memory import ContextMemory

            max_turns = int(config.get("ai_context_turns", 5))
            memory    = ContextMemory(max_turns=max_turns)
            engine    = AIEngine(memory=memory)

            # Inject persistent memory context into the AI system prompt
            if config.is_feature_enabled("memory_enabled"):
                from noha.core.memory_manager import memory as mem_store
                engine.set_memory_store(mem_store)

            self._router.set_ai_fallback(engine)
            logger.info(
                "AI fallback configured: model=%r, context_turns=%d.",
                engine.model, max_turns,
            )
        except Exception as exc:
            logger.error("Failed to attach AI engine: %s", exc, exc_info=True)

    def attach_context(self, ctx_manager) -> None:
        """
        Inject a ContextManager into the router for context-aware intent routing.

        Safe to call before or after load_skills().
        Omitting this call leaves routing unchanged (passthrough).
        """
        try:
            self._router.set_context_manager(ctx_manager)
            logger.info("ContextManager injected into IntentRouter.")
        except Exception as exc:
            logger.error("Failed to attach ContextManager: %s", exc, exc_info=True)

    def inject_history(self, tts_worker=None) -> None:
        """
        Wire HistoryManager and SkillExecutor into the ReplaySkill instance.

        Call this after load_skills() so ReplaySkill is already registered.
        Optionally pass the TTS worker for pre-replay voice announcements.
        """
        if not config.is_feature_enabled("history_enabled"):
            logger.info("ReplaySkill: history_enabled=False — wiring skipped.")
            return
        from noha.skills.replay_skill import ReplaySkill
        from noha.core.history_manager import history
        for skill in self._router._skills:
            if isinstance(skill, ReplaySkill):
                skill.set_executor(self)
                skill.set_history(history)
                if tts_worker:
                    skill.set_tts(tts_worker)
                logger.info(
                    "ReplaySkill wired: executor=self, history=%d entries, tts=%s.",
                    len(history),
                    "attached" if tts_worker else "none",
                )
                return
        logger.warning("inject_history: ReplaySkill not found — ensure replay_skill.py is in noha/skills/.")

    def inject_shutdown_callback(self, fn, tts_worker=None) -> None:
        """
        Wire the voice-shutdown trigger into the ShutdownSkill instance.

        Parameters
        ----------
        fn : Callable[[], None]
            The shutdown function (e.g. lambda: _trigger_shutdown(reason='voice command')).
        tts_worker : TTSWorker | None
            Optional TTS worker so 'Goodbye' can be spoken before shutdown.
        """
        from noha.skills.shutdown_skill import ShutdownSkill  # lazy import
        for skill in self._router._skills:
            if isinstance(skill, ShutdownSkill):
                skill.set_shutdown_callback(fn)
                skill.set_tts_worker(tts_worker)
                logger.info(
                    "ShutdownSkill wired: callback=%r, tts=%s",
                    fn,
                    "attached" if tts_worker is not None else "none",
                )
                return
        logger.warning(
            "inject_shutdown_callback: ShutdownSkill not found in loaded skills. "
            "Ensure shutdown_skill.py is in noha/skills/."
        )

    def skill_names(self) -> list[str]:
        """Return skill class names in priority order (for CLI banner)."""
        return [s.__class__.__name__ for s in self._router._skills]
