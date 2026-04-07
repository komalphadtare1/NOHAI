"""
open_app_skill.py
-----------------
Opens native Windows applications (executables) by spoken name.

Phase 3 note
------------
Browser executables (chrome, firefox, edge) and all website names have been
removed from APP_MAP.  They are now handled exclusively by WebSkill and
YouTubeSkill so that:
  - "open chrome"   → WebSkill (opens chrome browser to homepage)
  - "open youtube"  → WebSkill (opens youtube.com)
  - "open notepad"  → OpenAppSkill (launches notepad.exe)   ← correct

This prevents the routing ambiguity where "open youtube" would previously
hit OpenAppSkill before WebSkill ever saw it.

Supported commands:
  "open notepad", "open calculator", "open paint",
  "open file explorer", "open task manager", "open settings",
  "open word", "open excel", "open powershell", "open cmd" …

Architecture:
  - Trigger: verb (open/launch/start/run) + known APP_MAP key.
  - subprocess.Popen is non-blocking and raises FileNotFoundError cleanly.
"""

import subprocess
import logging
from noha.skills.base_skill import BaseSkill
from noha.config.config_manager import config

logger = logging.getLogger("noha.skills.open_app")

# Maps spoken name (lowercase) → Windows executable or path.
# Phase 3: browser + website names removed — handled by WebSkill/YouTubeSkill.
APP_MAP: dict[str, str] = {
    # --- Productivity ---
    "notepad":          "notepad.exe",
    "calculator":       "calc.exe",
    "calc":             "calc.exe",
    "paint":            "mspaint.exe",
    "file explorer":    "explorer.exe",
    "explorer":         "explorer.exe",
    "task manager":     "taskmgr.exe",
    # --- Office ---
    "word":             "winword",
    "excel":            "excel",
    "powerpoint":       "powerpnt",
    # --- Dev tools ---
    "cmd":              "cmd.exe",
    "command prompt":   "cmd.exe",
    "powershell":       "powershell.exe",
    "vs code":          "code",
    "vscode":           "code",
    # --- System ---
    "settings":         "ms-settings:",   # Windows Settings (shell URI)
    # --- Media / comm --- (desktop apps, NOT web versions)
    "spotify":          "spotify",
    "discord":          "discord",
    "teams":            "teams",
    "zoom":             "zoom",
    "vlc":              "vlc",
    "obs":              "obs64",
}

_TRIGGER_VERBS = ("open", "launch", "start", "run")


class OpenAppSkill(BaseSkill):
    """Opens a Windows application based on its name in the spoken command."""

    def can_handle(self, text: str) -> bool:
        # Must contain a trigger verb AND at least one recognised app name.
        has_verb = any(verb in text for verb in _TRIGGER_VERBS)
        has_app  = any(app in text for app in APP_MAP)
        return has_verb and has_app

    def execute(self, text: str) -> str:
        if not config.is_feature_enabled("app_launcher"):
            return "App launcher is disabled. Say 'enable app launcher' to turn it on."

        # Find first matching app name
        target_name = next((name for name in APP_MAP if name in text), None)
        if target_name is None:
            return "I couldn't identify which application to open."

        executable = APP_MAP[target_name]
        try:
            # Use shell=True only for ms-settings: URI scheme; otherwise avoid it.
            if executable.startswith("ms-"):
                subprocess.Popen(["start", executable], shell=True)
            else:
                subprocess.Popen([executable], shell=False)

            response = f"Opening {target_name}."
            logger.info("OpenAppSkill: %s → %s", target_name, executable)
            return response

        except FileNotFoundError:
            logger.warning("OpenAppSkill: executable not found for '%s'.", executable)
            return (
                f"I tried to open {target_name}, but it doesn't seem to be installed "
                f"or accessible on your system."
            )
        except Exception as exc:
            logger.error("OpenAppSkill unexpected error: %s", exc)
            return f"Something went wrong while trying to open {target_name}."
