"""
youtube_skill.py
----------------
Two YouTube capabilities in one skill:

  A. Search / Play (requires internet)
     Triggers: "play <query> on youtube", "search youtube for <query>",
               "youtube <query>", "watch <query> on youtube"
     Action:   Opens the YouTube search results page in the default browser.

  B. Playback Control (fully offline — keyboard automation via pyautogui)
     Triggers: "pause", "resume", "play video", "next video", "previous video",
               "forward", "rewind", "skip", "mute video", "fullscreen"
     Action:   Sends the appropriate YouTube keyboard shortcut to the OS.

YouTube keyboard shortcuts used
--------------------------------
  k or Space     → play / pause
  l              → seek forward 10 s
  j              → seek back 10 s
  n              → next video (playlist)
  p              → previous video (playlist)
  m              → mute / unmute
  f              → toggle fullscreen

Architecture decisions
----------------------
- pyautogui.press() posts a key event to whatever window has OS focus.
  The user must have the YouTube tab focused for playback controls to work;
  this is the standard approach for desktop media control helpers.
- If pyautogui is not installed, playback control degrades gracefully with a
  clear message — search still works.
- Query extraction mirrors WebSkill's prefix-stripping approach for consistency.
- Cooldown only applies to browser-open actions, not to keypress controls
  (which are near-instant and have no observable side-effect if repeated).
"""

import time
import urllib.parse
import webbrowser
import logging

from noha.skills.base_skill import BaseSkill
from noha.core.net_check import is_online
from noha.config.config_manager import config


logger = logging.getLogger("noha.skills.youtube")

# ------------------------------------------------------------------
# Trigger phrase sets
# ------------------------------------------------------------------
_SEARCH_TRIGGERS = (
    "play",
    "search youtube for",
    "youtube search",
    "watch",
    "put on",
    "play on youtube",
    "search youtube",
)

_SEARCH_PREFIXES = (
    "search youtube for",
    "search youtube",
    "play on youtube",
    "youtube search",
    "play",
    "watch",
    "put on",
)

# Commands that route to keyboard control (checked before search)
_CTRL_TRIGGERS: dict[str, str] = {
    # spoken phrase → pyautogui key name
    "pause video":      "k",
    "pause":            "k",
    "resume":           "k",
    "play video":       "k",
    "next video":       "n",
    "skip video":       "n",
    "skip":             "n",
    "previous video":   "p",
    "go back":          "p",
    "forward":          "l",
    "fast forward":     "l",
    "rewind":           "j",
    "go back 10":       "j",
    "mute video":       "m",
    "unmute video":     "m",
    "fullscreen":       "f",
    "full screen":      "f",
}

# Keywords that distinguish YouTube search intent from plain "play music" etc.
_YOUTUBE_CONTEXT_WORDS = ("youtube", "video", "on tube")


def _strip_youtube_prefix(text: str) -> str:
    """Remove command prefix and 'on youtube' / 'youtube' suffix."""
    for prefix in sorted(_SEARCH_PREFIXES, key=len, reverse=True):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
            break
    # Remove trailing "on youtube", "youtube", "on tube"
    for suffix in ("on youtube", "youtube", "on tube"):
        if text.endswith(suffix):
            text = text[: -len(suffix)].strip()
    return text


class YouTubeSkill(BaseSkill):
    """
    YouTube search (browser) and playback control (keyboard shortcuts).
    """

    def __init__(self) -> None:
        self._last_search_time: float = 0.0

    # ------------------------------------------------------------------
    # BaseSkill interface
    # ------------------------------------------------------------------

    def can_handle(self, text: str) -> bool:
        # Playback control — no internet needed
        if any(ctrl in text for ctrl in _CTRL_TRIGGERS):
            return True

        # YouTube-specific search: must mention youtube/video context OR
        # use an explicit "play X on youtube" phrasing
        has_search_verb = any(t in text for t in _SEARCH_TRIGGERS)
        has_yt_context  = any(w in text for w in _YOUTUBE_CONTEXT_WORDS)
        if has_search_verb and has_yt_context:
            return True

        return False

    def execute(self, text: str) -> str:
        # Playback control is checked first — no internet gate needed
        for phrase, key in _CTRL_TRIGGERS.items():
            if phrase in text:
                return self._handle_playback(phrase, key)

        # YouTube search
        return self._handle_search(text)

    # ------------------------------------------------------------------
    # Playback control
    # ------------------------------------------------------------------

    def _handle_playback(self, phrase: str, key: str) -> str:
        if not config.is_feature_enabled("youtube_control"):
            return "YouTube control is disabled. Say 'enable youtube control' to turn it on."
        try:
            import pyautogui
            pyautogui.press(key)
            response = {
                "k": "Toggled play / pause.",
                "n": "Skipped to next video.",
                "p": "Went back to previous video.",
                "l": "Jumped forward 10 seconds.",
                "j": "Jumped back 10 seconds.",
                "m": "Toggled mute.",
                "f": "Toggled fullscreen.",
            }.get(key, f"Sent key '{key}'.")
            logger.info("YouTubeSkill: playback control '%s' → key '%s'.", phrase, key)
            return response
        except ImportError:
            logger.warning("pyautogui not installed — YouTube playback control unavailable.")
            return (
                "Playback control needs pyautogui. "
                "Install it with: pip install pyautogui"
            )
        except Exception as exc:
            logger.error("YouTubeSkill playback error: %s", exc)
            return "I couldn't send the playback command."

    # ------------------------------------------------------------------
    # YouTube search
    # ------------------------------------------------------------------

    def _handle_search(self, text: str) -> str:
        if not config.is_feature_enabled("online_mode"):
            return "Online mode is disabled. Say 'enable internet' to turn it on."
        if not config.is_feature_enabled("youtube_search"):
            return "YouTube search is disabled. Say 'enable youtube search' to turn it on."
        if not is_online():
            return "I can't reach the internet right now."

        # Cooldown: prevent rapid-fire tab opening
        elapsed = time.monotonic() - self._last_search_time
        if elapsed < config.cooldown_sec:
            return "Please wait a moment before searching again."

        query = _strip_youtube_prefix(text)
        if not query:
            return "What would you like me to find on YouTube?"

        encoded = urllib.parse.quote_plus(query)
        url     = f"https://www.youtube.com/results?search_query={encoded}"
        webbrowser.open(url, new=2)
        self._last_search_time = time.monotonic()
        logger.info("YouTubeSkill: searching for %r → %s", query, url)
        return f'Searching YouTube for "{query}".'
