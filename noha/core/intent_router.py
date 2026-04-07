"""
intent_router.py
----------------
Phase 5: Hybrid Skill + AI Dispatch
Phase 10: AI Intent Extraction second-pass

Routing pipeline
----------------

  User input (normalised)
        │
        ▼
  ┌─────────────────────┐
  │  Skill matching     │  ← checked in priority order
  │  (deterministic)    │
  └──────┬──────────────┘
         │ match found
         ▼
  skill.execute()  ──────────────────────────────────► return response
         │ no match
         ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  AI Intent Extraction pass (Phase 10)                           │
  │  Uses IntentExtractor.extract() to convert vague language into  │
  │  a structured action+params synthesised command string.         │
  │  Example: "play something relaxing" →                           │
  │    ACTION: play_youtube  PARAMS: relaxing music                 │
  │    → synthesised: "play relaxing music on youtube"              │
  │    → re-routed through skill matching                           │
  └──────────────────────────────┬──────────────────────────────────┘
                                 │ action == "none" or extraction fails
                                 ▼
  ┌─────────────────────────────────────────────────┐
  │  AI Chat Fallback (optional, configurable)       │
  │  Requires:                                       │
  │    • ai_chat flag enabled in settings.json       │
  │    • AIEngine attached via set_ai_fallback()     │
  │    • Ollama daemon reachable (is_available())    │
  └──────────────────────────────┬──────────────────┘
                                 ▼
                        AIEngine.ask(text)  ──────────► return response
                                 │ unavailable
                                 ▼
                        NO_MATCH_RESPONSE

Design decisions
----------------
- The router still knows nothing about specific skill classes (pure dispatcher).
- AIEngine is injected via set_ai_fallback() rather than imported directly,
  preventing circular imports (AIEngine imports config, skills import router).
- Intent extraction reuses the same Ollama instance and model as the AI engine.
- Extracted intents are re-routed through the SAME skill priority chain,
  meaning all cooldowns, feature flags, and guards still apply.
- ContextManager is injected via set_context_manager(); absent = passthrough.
- is_available() is called once per no-match and shared between extraction
  and chat — only one HTTP check per interaction.
- The raw user text (not normalised-lower) is passed to the AI so the LLM
  sees correct capitalisation.  Normalisation is only for keyword matching.
"""

import logging
from typing import TYPE_CHECKING, List, Optional, Tuple

from noha.skills.base_skill import BaseSkill
from noha.config.config_manager import config

if TYPE_CHECKING:
    from noha.core.ai_engine      import AIEngine    # avoid circular import at runtime
    from noha.core.context_manager import ContextManager

logger = logging.getLogger("noha.intent_router")

NO_MATCH_RESPONSE = "I didn't understand that. Could you try again?"
DEFAULT_PRIORITY  = 100


class IntentRouter:
    """
    Priority-ordered skill dispatcher with optional AI fallback.

    Skills are stored as (priority, insertion_order, skill) tuples,
    sorted ascending by priority.  Lower number = checked first.

    Usage
    -----
        router = IntentRouter()
        router.register_with_priority(YouTubeSkill(), priority=10)
        router.register_with_priority(WebSkill(),     priority=20)
        router.register(TimeSkill())    # gets DEFAULT_PRIORITY = 100

        # Phase 5: attach AI fallback
        from noha.core.ai_engine import AIEngine
        router.set_ai_fallback(AIEngine())

        response = router.route("tell me a joke")
    """

    def __init__(self) -> None:
        self._entries: List[Tuple[int, int, BaseSkill]] = []
        self._counter: int = 0
        self._ai_engine: Optional["AIEngine"] = None
        self._ctx_manager: Optional["ContextManager"] = None
        # Raw (any-case) text of the most recent utterance — passed to AI
        self._last_raw_text: str = ""

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, skill: BaseSkill) -> None:
        """Add a skill at DEFAULT_PRIORITY (backward compatible)."""
        self.register_with_priority(skill, DEFAULT_PRIORITY)

    def register_with_priority(self, skill: BaseSkill, priority: int) -> None:
        """Add a skill at an explicit numeric priority (lower = first)."""
        self._entries.append((priority, self._counter, skill))
        self._counter += 1
        self._entries.sort(key=lambda t: (t[0], t[1]))
        logger.debug(
            "Registered skill '%s' at priority %d.", skill.__class__.__name__, priority
        )

    def register_many(self, skills: List[BaseSkill]) -> None:
        """Register multiple skills at DEFAULT_PRIORITY (SkillExecutor compat)."""
        for skill in skills:
            self.register(skill)

    # ------------------------------------------------------------------
    # AI fallback
    # ------------------------------------------------------------------

    def set_ai_fallback(self, engine: "AIEngine") -> None:
        """
        Attach an AIEngine instance to use when no skill matches.

        Call this after all skills are registered so the fallback is a last
        resort and not accidentally triggered by partially-loaded skill sets.
        """
        self._ai_engine = engine
        logger.info(
            "AI fallback attached: model=%r, available=%s",
            engine.model,
            engine.is_available(),
        )

    def set_context_manager(self, ctx_manager: "ContextManager") -> None:
        """
        Inject a ContextManager so the router can apply context-aware rewrites
        to AI-extracted intents before routing them to skills.

        Call this from main.py after the ContextManager has been started.
        Omitting this call leaves routing unchanged (safe passthrough).
        """
        self._ctx_manager = ctx_manager
        snap = ctx_manager.get()
        logger.info(
            "ContextManager attached: app=%r time=%r",
            snap.active_app or "unknown",
            snap.time_of_day,
        )

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def route(self, text: str) -> str:
        """
        Find and execute the first matching skill, or fall back to AI.

        Parameters
        ----------
        text : str
            Raw transcribed text (any case). Normalised internally for skill
            matching; original case preserved for AI.

        Returns
        -------
        str
            Skill response, AI response, or NO_MATCH_RESPONSE.
        """
        if not text or not text.strip():
            logger.debug("route() called with empty text — no-match.")
            return NO_MATCH_RESPONSE

        normalised = text.strip().lower()
        logger.debug(
            "Routing: %r (%d skill(s) registered, AI=%s)",
            normalised,
            len(self._entries),
            "attached" if self._ai_engine else "none",
        )

        # ---- Skill pass ------------------------------------------------
        for priority, _, skill in self._entries:
            try:
                matched = skill.can_handle(normalised)
            except Exception as exc:
                logger.error(
                    "can_handle() raised in '%s': %s", skill.__class__.__name__, exc
                )
                continue

            if matched:
                logger.info(
                    "Matched '%s' (priority=%d) for: %r",
                    skill.__class__.__name__, priority, normalised,
                )
                try:
                    return skill.execute(normalised)
                except Exception as exc:
                    logger.error(
                        "execute() raised in '%s': %s",
                        skill.__class__.__name__, exc,
                        exc_info=True,
                    )
                    return "I ran into an error carrying out that command."

        logger.info("No skill matched for: %r — checking AI fallback.", normalised)

        # ---- AI fallback -----------------------------------------------
        return self._try_ai_fallback(text)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _try_ai_fallback(self, raw_text: str) -> str:
        """
        Two-phase AI fallback:

        Phase 1 — Intent Extraction
            Ask the LLM to classify the utterance into a known action + params.
            If it returns a valid action, synthesise a command string and
            re-route it through the existing skill pipeline.

        Phase 2 — Conversational Chat
            If intent extraction yields action="none" or fails entirely, pass
            the original utterance to the AI for a natural-language reply.

        Checks (in order):
        1. ai_chat feature flag enabled?
        2. AIEngine instance attached?
        3. Ollama daemon reachable? (one check, shared between both phases)
        """
        if not config.is_feature_enabled("ai_chat"):
            logger.debug("AI fallback skipped — ai_chat disabled in config.")
            return NO_MATCH_RESPONSE

        if self._ai_engine is None:
            logger.debug("AI fallback skipped — no AIEngine attached.")
            return NO_MATCH_RESPONSE

        if not self._ai_engine.is_available():
            logger.warning(
                "AI fallback: Ollama not reachable at %s.",
                "http://localhost:11434",
            )
            return (
                "No skill matched and my AI brain is offline. "
                "Start Ollama with `ollama serve` to enable conversational responses."
            )

        # ---- Phase 1: Intent Extraction --------------------------------
        try:
            intent = self._ai_engine.extract_intent(raw_text)
        except Exception as exc:
            logger.warning("Intent extraction failed unexpectedly: %s", exc)
            intent = None

        if intent is not None and intent.action != "none" and intent.raw_command:
            logger.info(
                "AI intent extracted: action=%r params=%r → routing %r",
                intent.action, intent.params, intent.raw_command,
            )

            # ---- Context rewrite ----------------------------------------
            synthesised = intent.raw_command.strip().lower()
            if self._ctx_manager is not None:
                try:
                    from noha.core.context_manager import apply_context_rules
                    snap = self._ctx_manager.get()
                    logger.debug(
                        "Context: app=%r title=%r time=%r",
                        snap.active_app, snap.active_title[:40], snap.time_of_day,
                    )
                    rewritten = apply_context_rules(
                        snap   = snap,
                        action = intent.action,
                        params = intent.params,
                        ctx_mgr = self._ctx_manager,
                    )
                    if rewritten is not None:
                        if not rewritten:   # empty string = "already open" case
                            return f"That's already open — {snap.active_app} is the active window."
                        logger.info(
                            "Context rewrite: %r → %r",
                            synthesised, rewritten,
                        )
                        synthesised = rewritten.strip().lower()
                except Exception as exc:
                    logger.warning("Context rewrite failed: %s — using original.", exc)

            # ---- Learning preference rewrite ----------------------------
            # Applies only after context; only for ambiguous multi-option
            # actions (play_youtube, open_app).  Skipped when context already
            # made a definitive rewrite (the action param may have changed).
            try:
                from noha.core.learning_manager import learning
                if config.is_feature_enabled("learning_enabled"):
                    synthesised = learning.apply_preference_rewrite(
                        action           = intent.action,
                        params           = intent.params,
                        original_command = synthesised,
                    )
            except Exception as exc:
                logger.warning("Learning rewrite failed: %s — using context result.", exc)

            # Re-route the (possibly rewritten) command through the skill pipeline.
            for priority, _, skill in self._entries:
                try:
                    if skill.can_handle(synthesised):
                        logger.info(
                            "Intent routed to '%s' (priority=%d).",
                            skill.__class__.__name__, priority,
                        )
                        return skill.execute(synthesised)
                except Exception as exc:
                    logger.error(
                        "Skill '%s' raised during intent routing: %s",
                        skill.__class__.__name__, exc, exc_info=True,
                    )
            logger.warning(
                "Intent extraction returned %r but no skill accepted it — "
                "synthesised command was %r.",
                intent.action, synthesised,
            )

        # ---- Phase 1.5: Error Recovery ---------------------------------
        # If intent extraction gave us nothing (action "none") or no skill could
        # handle it, try generating a smart recovery suggestion.
        if intent is None or intent.action == "none":
            try:
                from noha.core.recovery_engine import recovery_engine
                recovery_output = recovery_engine.generate_options(raw_text)
                if recovery_output:
                    logger.info("Error recovery rules triggered for: %r", raw_text[:60])
                    return recovery_output
            except Exception as exc:
                logger.warning("RecoveryEngine failed: %s", exc)

        # ---- Phase 2: Conversational Chat ------------------------------
        logger.info("AI chat fallback triggered for: %r", raw_text)
        return self._ai_engine.ask(raw_text)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def _skills(self) -> List[BaseSkill]:
        """Backward-compat property — returns skills in priority order."""
        return [skill for _, _, skill in self._entries]
