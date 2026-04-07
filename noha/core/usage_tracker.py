"""
usage_tracker.py
----------------
Phase 18: Usage Tracking (Local Only).

Tracks total commands launched, breakdown of skills used, and errors.
Crucial for offline product telemetry to understand what users actually do
with the assistant, strictly maintained locally for privacy.
"""

import json
import logging
import threading
from pathlib import Path

from noha.config.config_manager import ROOT_DIR

logger = logging.getLogger("noha.usage_tracker")

class UsageTracker:
    def __init__(self):
        self._path = ROOT_DIR / "data" / "usage.json"
        self._lock = threading.Lock()
        self._stats = {
            "total_commands": 0,
            "total_errors": 0,
            "skills": {}
        }
        self._load()

    def _load(self):
        if self._path.exists():
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    self._stats = json.load(f)
            except Exception as exc:
                logger.warning("Could not load usage data: %s", exc)

    def _save(self):
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(self._stats, f, indent=4)
        except Exception as exc:
            logger.warning("Could not save usage data: %s", exc)

    def record_command(self, skill_name: str):
        """Track a successful skill execution."""
        with self._lock:
            self._stats["total_commands"] = self._stats.get("total_commands", 0) + 1
            if "skills" not in self._stats:
                self._stats["skills"] = {}
            
            s_count = self._stats["skills"].get(skill_name, 0)
            self._stats["skills"][skill_name] = s_count + 1
            self._save()

    def record_error(self):
        """Track failures."""
        with self._lock:
            self._stats["total_errors"] = self._stats.get("total_errors", 0) + 1
            self._save()

usage_tracker = UsageTracker()
