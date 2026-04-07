"""
online_ai_engine.py
-------------------
Phase 17: Hybrid AI Mode — Online Engine.

Connects to cloud-based LLM providers (e.g., OpenAI) for complex or 
up-to-date queries. Falls back gracefully if the network is down or
the API key is invalid/missing.

Design decisions
-----------------
1. Zero dependencies
   Uses Python's built-in `urllib` to make HTTP POST requests to the
   OpenAI-compatible REST API. No need for the `openai` pip package.

2. Privacy first
   Never receives local system context, active window info, or learning
   data. It only receives the bare conversation history and the query.

3. Graceful failure
   If the API key is missing or the network drops, it raises an exception
   so the selector can instantly failover to the local Ollama engine.
"""

import json
import logging
import os
import urllib.request
import urllib.error
from typing import Optional

from noha.config.config_manager import config

logger = logging.getLogger("noha.online_ai_engine")

DEFAULT_ONLINE_MODEL = "gpt-4o-mini"
DEFAULT_ONLINE_URL   = "https://api.openai.com/v1/chat/completions"
TIMEOUT_SEC          = 15.0

class OnlineAIEngine:
    def __init__(self) -> None:
        self._url = config.get("online_ai_url", DEFAULT_ONLINE_URL)
        self._model = config.get("online_ai_model", DEFAULT_ONLINE_MODEL)

    def is_configured(self) -> bool:
        """Return True if an API key is available via env or config."""
        return bool(self._get_api_key())

    def _get_api_key(self) -> str:
        key = config.get("openai_api_key", "")
        if not key:
            key = os.environ.get("OPENAI_API_KEY", "")
        return key

    def ask(self, user_text: str, history: list[dict] = None) -> str:
        """
        Send the query to the online AI provider.
        Raises an exception if it fails, so the caller can fall back.
        """
        api_key = self._get_api_key()
        if not api_key:
            raise ValueError("No API key available for Online AI.")

        messages = []
        messages.append({
            "role": "system",
            "content": "You are Noha, a highly intelligent and helpful AI assistant. Keep responses helpful, natural, and concise."
        })

        if history:
            for msg in history:
                messages.append({"role": msg["role"], "content": msg["content"]})

        messages.append({"role": "user", "content": user_text})

        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": 0.5,
            "max_tokens": 500,
        }

        logger.info("OnlineAIEngine: routing query to %s model=%s", self._url, self._model)

        try:
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                self._url, data=body, headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}"
                }, method="POST"
            )
            with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                
            reply = data["choices"][0]["message"]["content"].strip()
            logger.info("OnlineAIEngine: received response (%d chars)", len(reply))
            return reply

        except urllib.error.URLError as exc:
            logger.error("OnlineAIEngine: network error - %s", exc)
            raise
        except Exception as exc:
            logger.error("OnlineAIEngine: unexpected error - %s", exc)
            raise

online_ai_engine = OnlineAIEngine()
