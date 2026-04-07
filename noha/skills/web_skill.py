"""
web_skill.py
------------
Handles two categories of online command in one skill class:

  1. Web search
     Triggers: "search for ...", "google ...", "look up ...", "search ..."
     Action:   Opens default browser at https://www.google.com/search?q=<query>

  2. Website opening
     Triggers: "open <site>", "go to <site>", "visit <site>"
     Action:   Opens a curated URL from WEBSITE_MAP in the default browser.

Architecture decisions
----------------------
- Both behaviours live in one class because they share the same internet
  gate, cooldown logic, and trigger verb set.  Splitting them into two files
  would duplicate that boilerplate with zero benefit.
- Website opening is checked BEFORE web search so "open youtube" hits the
  direct URL, not a Google query for "youtube".
- Query extraction uses simple prefix-stripping (no regex) — robust enough
  for natural spoken commands and trivially understandable.
- Cooldown is enforced here (not in the router) so it only applies to browser
  opens, not to the whole assistant pipeline.
- `webbrowser.open()` is non-blocking by default on all platforms.
- Feature flags are respected per action type so a user can disable search
  without disabling direct website opens, or vice-versa.
"""

import time
import urllib.parse
import webbrowser
import logging

from noha.skills.base_skill import BaseSkill
from noha.core.net_check import is_online
from noha.config.config_manager import config


logger = logging.getLogger("noha.skills.web")

# ------------------------------------------------------------------
# Website dictionary — spoken name (lowercase) → URL
# ------------------------------------------------------------------
WEBSITE_MAP: dict[str, str] = {
    "youtube":        "https://www.youtube.com",
    "google":         "https://www.google.com",
    "gmail":          "https://mail.google.com",
    "instagram":      "https://www.instagram.com",
    "twitter":        "https://twitter.com",
    "x":              "https://x.com",
    "facebook":       "https://www.facebook.com",
    "reddit":         "https://www.reddit.com",
    "github":         "https://github.com",
    "stackoverflow":  "https://stackoverflow.com",
    "stack overflow": "https://stackoverflow.com",
    "wikipedia":      "https://www.wikipedia.org",
    "netflix":        "https://www.netflix.com",
    "spotify":        "https://open.spotify.com",
    "amazon":         "https://www.amazon.com",
    "whatsapp":       "https://web.whatsapp.com",
    "chatgpt":        "https://chat.openai.com",
    "openai":         "https://www.openai.com",
    "gemini":         "https://gemini.google.com",
    "notion":         "https://www.notion.so",
    "linkedin":       "https://www.linkedin.com",
    "twitch":         "https://www.twitch.tv",
}

# Trigger verbs shared across both modes
_OPEN_VERBS   = ("open", "go to", "visit", "navigate to", "take me to")
_SEARCH_VERBS = ("search for", "search", "google", "look up", "find", "look for")

# Extracted prefixes we strip from the raw text to isolate the query
_SEARCH_PREFIXES = (
    "search for",
    "look for",
    "look up",
    "google",
    "search",
    "find",
)


def _strip_prefix(text: str, prefixes: tuple[str, ...]) -> str:
    """
    Remove the first matching prefix from text and return the remainder.
    Returns the original text unmodified if no prefix matches.
    """
    for prefix in sorted(prefixes, key=len, reverse=True):   # longest first
        if text.startswith(prefix):
            return text[len(prefix):].strip()
    return text


class WebSkill(BaseSkill):
    """
    Online web search and direct website navigation via the default browser.

    can_handle() returns True for:
      - "open <known_website>"
      - "go to <known_website>"
      - "search for something"
      - "google something"
      - "look up something"
    """

    def __init__(self) -> None:
        self._last_open_time: float = 0.0

    # ------------------------------------------------------------------
    # BaseSkill interface
    # ------------------------------------------------------------------

    def can_handle(self, text: str) -> bool:
        # Website open: trigger verb + a known website name
        if self._is_website_open(text):
            return True
        # Web search: any search trigger verb present
        if any(verb in text for verb in _SEARCH_VERBS):
            return True
        return False

    def execute(self, text: str) -> str:
        # --- Feature gate: online mode ---
        if not config.is_feature_enabled("online_mode"):
            return "Online mode is disabled. Say 'enable internet' to turn it on."

        # --- Cooldown: prevent rapid-fire browser tabs ---
        elapsed = time.monotonic() - self._last_open_time
        if elapsed < config.cooldown_sec:
            wait = config.cooldown_sec - elapsed
            logger.debug("WebSkill cooldown: %.1f s remaining.", wait)
            return f"Please wait {wait:.0f} second(s) before opening another page."

        # --- Dispatch to correct handler ---
        if self._is_website_open(text):
            return self._handle_website_open(text)
        return self._handle_web_search(text)

    # ------------------------------------------------------------------
    # Website open
    # ------------------------------------------------------------------

    def _is_website_open(self, text: str) -> bool:
        """Return True if text is a known-website open command."""
        has_verb = any(verb in text for verb in _OPEN_VERBS)
        has_site = any(site in text for site in WEBSITE_MAP)
        return has_verb and has_site

    def _handle_website_open(self, text: str) -> str:
        if not config.is_feature_enabled("website_open"):
            return "Website opening is disabled. Say 'enable website opening' to turn it on."
        if not is_online():
            return "I can't reach the internet right now."

        site_name = next((s for s in WEBSITE_MAP if s in text), None)
        if site_name is None:
            return "I couldn't identify which website to open."

        url = WEBSITE_MAP[site_name]
        self._open_browser(url)
        logger.info("WebSkill: opened website '%s' → %s", site_name, url)
        return f"Opening {site_name}."

    # ------------------------------------------------------------------
    # Web search
    # ------------------------------------------------------------------

    def _handle_web_search(self, text: str) -> str:
        if not config.is_feature_enabled("web_search"):
            return "Web search is disabled. Say 'enable web search' to turn it on."
        if not is_online():
            return "I can't reach the internet right now."

        query = _strip_prefix(text, _SEARCH_PREFIXES)
        if not query:
            return "What would you like me to search for?"

        encoded = urllib.parse.quote_plus(query)
        url     = f"https://www.google.com/search?q={encoded}"
        self._open_browser(url)
        logger.info("WebSkill: searched Google for %r → %s", query, url)
        return f'Searching Google for "{query}".'

    # ------------------------------------------------------------------
    # Shared browser open with cooldown tracking
    # ------------------------------------------------------------------

    def _open_browser(self, url: str) -> None:
        webbrowser.open(url, new=2)          # new=2 → open in new browser tab
        self._last_open_time = time.monotonic()
