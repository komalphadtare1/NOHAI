"""
toggle_skill.py
---------------
Voice-driven feature toggle for Noha.

Allows users to enable or disable any feature flag in settings.json by
speaking natural commands.  Changes take effect immediately in-memory and
are persisted to disk so they survive a restart.

Supported commands (examples)
------------------------------
  "enable internet features"         → online_mode = True
  "disable web search"               → web_search  = False
  "turn off youtube control"         → youtube_control = False
  "turn on volume control"           → volume_control  = True
  "enable youtube"                   → youtube_search + youtube_control = True
  "disable all online features"      → online_mode, web_search,
                                        website_open, youtube_search = False
  "what features are enabled"        → status report
  "show settings"                    → status report

Feature vocabulary (spoken phrase → config key)
-----------------------------------------------
The FEATURE_MAP is the single source of truth.  Adding a new config key
requires only a new entry here — no other code needs changing.

Architecture decisions
----------------------
- ToggleSkill is registered at priority 5 (highest in the system) so it
  always matches toggle/status commands before any other skill fires.
- `can_handle` uses intent verbs (enable/disable/turn on/off) combined with
  at least one known feature alias — preventing false positives on sentences
  like "disable notifications" that might otherwise partially match.
- `config.set()` + `config.save()` are always called together so disk state
  never diverges from memory state after a toggle.
- A STATUS_TRIGGERS tuple handles "what is enabled" queries cleanly without
  needing a separate StatusSkill.
- PROTECTED_KEYS from ConfigManager are respected: attempting to disable them
  returns a clear refusal without touching the config file.
"""

import logging
from noha.skills.base_skill import BaseSkill
from noha.config.config_manager import config, PROTECTED_KEYS

logger = logging.getLogger("noha.skills.toggle")

# ------------------------------------------------------------------
# Feature vocabulary: spoken alias → config key(s)
# Multiple config keys can be bundled under one alias (e.g. "youtube"
# toggles both youtube_search and youtube_control simultaneously).
# ------------------------------------------------------------------
FEATURE_MAP: dict[str, list[str]] = {
    # Internet / online
    "internet":              ["online_mode"],
    "internet features":     ["online_mode"],
    "online mode":           ["online_mode"],
    "online":                ["online_mode"],

    # Web search
    "web search":            ["web_search"],
    "google search":         ["web_search"],
    "search":                ["web_search"],

    # Website opening
    "website open":          ["website_open"],
    "website opening":       ["website_open"],
    "open websites":         ["website_open"],

    # YouTube (bundle)
    "youtube":               ["youtube_search", "youtube_control"],
    "youtube features":      ["youtube_search", "youtube_control"],

    # YouTube granular
    "youtube search":        ["youtube_search"],
    "youtube control":       ["youtube_control"],
    "youtube playback":      ["youtube_control"],

    # System / apps
    "system control":        ["system_control"],
    "app launcher":          ["app_launcher"],
    "app":                   ["app_launcher"],
    "apps":                  ["app_launcher"],

    # Volume
    "volume control":        ["volume_control"],
    "volume":                ["volume_control"],

    # Time
    "time":                  ["time_skill"],
    "time skill":            ["time_skill"],

    # AI / conversational
    "ai":                    ["ai_chat"],
    "ai chat":               ["ai_chat"],
    "artificial intelligence": ["ai_chat"],
    "ai brain":              ["ai_chat"],
    "chat":                  ["ai_chat"],

    # Memory
    "memory":               ["memory_enabled"],
    "memory system":        ["memory_enabled"],
    "remember things":      ["memory_enabled"],

    # Automation
    "automation":           ["automation_enabled"],
    "automations":          ["automation_enabled"],
    "automation system":    ["automation_enabled"],
    "scheduled tasks":      ["automation_enabled"],

    # Special bulk aliases
    "all online features":   ["online_mode", "web_search",
                              "website_open", "youtube_search"],
    "all features":          ["online_mode", "web_search",
                              "website_open", "youtube_search",
                              "youtube_control", "system_control",
                              "volume_control", "app_launcher", "time_skill",
                              "ai_chat", "memory_enabled", "automation_enabled"],
}

# Intent verbs — used to detect toggle commands
_ENABLE_VERBS  = ("enable", "turn on", "switch on", "activate", "start")
_DISABLE_VERBS = ("disable", "turn off", "switch off", "deactivate", "stop")

# Status query triggers
_STATUS_TRIGGERS = (
    "what features are enabled",
    "what is enabled",
    "show settings",
    "show features",
    "what's enabled",
    "list features",
    "feature status",
    "settings status",
    "what are the settings",
)


def _detect_intent(text: str) -> str | None:
    """Return 'enable', 'disable', or None."""
    for verb in _DISABLE_VERBS:
        if verb in text:
            return "disable"
    for verb in _ENABLE_VERBS:
        if verb in text:
            return "enable"
    return None


def _detect_feature_alias(text: str) -> str | None:
    """
    Find the longest matching feature alias in text.
    Longest-first matching prevents 'youtube' from shadowing 'youtube control'.
    """
    for alias in sorted(FEATURE_MAP, key=len, reverse=True):
        if alias in text:
            return alias
    return None


class ToggleSkill(BaseSkill):
    """
    Handles voice commands that enable/disable feature flags in real time.
    Registered at priority 5 — checked before all other skills.
    """

    # ------------------------------------------------------------------
    # BaseSkill interface
    # ------------------------------------------------------------------

    def can_handle(self, text: str) -> bool:
        # Status queries
        if any(trigger in text for trigger in _STATUS_TRIGGERS):
            return True
        # Toggle: must have intent verb + at least one known feature alias
        intent = _detect_intent(text)
        if intent and _detect_feature_alias(text):
            return True
        return False

    def execute(self, text: str) -> str:
        # --- Status report ---
        if any(trigger in text for trigger in _STATUS_TRIGGERS):
            return self._build_status_report()

        intent = _detect_intent(text)
        alias  = _detect_feature_alias(text)

        if not intent or not alias:
            return "I didn't catch which feature or action you wanted to toggle."

        new_value = (intent == "enable")
        keys      = FEATURE_MAP[alias]

        results: list[str] = []
        skipped: list[str] = []

        for key in keys:
            if key in PROTECTED_KEYS:
                skipped.append(key)
                logger.warning(
                    "ToggleSkill: attempted to change protected key %r — refused.", key
                )
                continue

            try:
                config.set(key, new_value)
                config.save()
                action = "enabled" if new_value else "disabled"
                results.append(f"{key} {action}")
            except KeyError:
                logger.error("ToggleSkill: unknown config key %r — skipping.", key)
                skipped.append(key)
            except Exception as exc:
                logger.error("ToggleSkill: failed to set %r: %s", key, exc)
                skipped.append(key)

        if not results and skipped:
            return (
                f"I couldn't change that setting. "
                f"{', '.join(skipped)} cannot be modified."
            )

        response_parts = [r.replace("_", " ").replace("  ", " ") for r in results]
        response = f"{', '.join(response_parts).capitalize()}."

        if skipped:
            response += f" (Could not change: {', '.join(skipped)}.)"

        logger.info(
            "ToggleSkill: %s → %s", alias, "enabled" if new_value else "disabled"
        )
        return response

    # ------------------------------------------------------------------
    # Status report
    # ------------------------------------------------------------------

    def _build_status_report(self) -> str:
        """Generate a readable summary of all current feature states."""
        all_cfg = config.all_features()

        # Only show boolean flags (not numeric like cooldown_sec)
        flags = {k: v for k, v in all_cfg.items() if isinstance(v, bool)}

        if not flags:
            return "No feature flags found in settings."

        on_list  = [k.replace("_", " ") for k, v in sorted(flags.items()) if v]
        off_list = [k.replace("_", " ") for k, v in sorted(flags.items()) if not v]

        lines = ["Current feature status:"]
        if on_list:
            lines.append(f"  Enabled:  {', '.join(on_list)}")
        if off_list:
            lines.append(f"  Disabled: {', '.join(off_list)}")
        if not off_list:
            lines.append("  All features are currently enabled.")

        return "\n".join(lines)
