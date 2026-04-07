"""
ai_selector.py
--------------
Phase 17: Hybrid AI Selector.

Evaluates user queries via fast, rule-based heuristics to route them to
either the fast, private offline AI (Ollama) or the powerful online AI (OpenAI).

Design decisions
-----------------
1. Fast local heuristics
   We use regex patterns and length checks rather than an LLM to decide routing,
   ensuring the decision is instantaneous and doesn't consume tokens.

2. Privacy override
   If a prompt contains keywords like "password", "private", or local commands,
   it is structurally forced to the offline engine, regardless of complexity.

3. Fast internet check
   Uses a non-blocking 1.5s socket check to ensure the cloud is reachable
   before attempting to route online.
"""

import logging
import re
import socket
from typing import Optional

from noha.config.config_manager import config
from noha.core.online_ai_engine import online_ai_engine

logger = logging.getLogger("noha.ai_selector")

_COMPLEX_PATTERNS = re.compile(
    r"(explain|summarize|summarise|how to|difference between|compare|translate|"
    r"who won|latest news|current events|write a (poem|story|script|function)|"
    r"what is the meaning of|why does)",
    re.IGNORECASE
)

_PRIVATE_PATTERNS = re.compile(
    r"\b(password|secret|private|local|my ip|credit card|ssn|token|key)\b",
    re.IGNORECASE
)

class AISelector:
    
    def __init__(self) -> None:
        self._last_net_check: float = 0.0
        self._net_available: bool = False

    def should_use_online(self, text: str) -> bool:
        """
        Evaluate if a query warrants the online cloud AI.
        """
        if not config.is_feature_enabled("hybrid_mode"):
            return False
            
        if not config.is_feature_enabled("online_ai_enabled"):
            return False
            
        if not online_ai_engine.is_configured():
            return False

        # 1. Privacy Override (Offline strictly)
        if _PRIVATE_PATTERNS.search(text):
            logger.info("AISelector: routing OFFLINE (privacy keywords detected).")
            return False

        # 2. Complexity / Up-to-date Need
        is_complex = bool(_COMPLEX_PATTERNS.search(text)) or len(text.strip()) > 70

        if not is_complex:
            logger.debug("AISelector: routing OFFLINE (simple query).")
            return False

        # 3. Internet Availability Check
        if not self._has_internet():
            logger.info("AISelector: routing OFFLINE (internet unavailable).")
            return False

        logger.info("AISelector: routing ONLINE (complex/up-to-date query detected).")
        return True

    def _has_internet(self) -> bool:
        """Fast ping to check connectivity."""
        try:
            # 1.1.1.1 is Cloudflare DNS, highly reliable
            socket.create_connection(("1.1.1.1", 53), timeout=1.0)
            return True
        except OSError:
            return False

ai_selector = AISelector()
