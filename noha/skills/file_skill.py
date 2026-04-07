"""
file_skill.py
-------------
Phase 16: File Intelligence Skill.

Interprets natural language queries for local files and uses FileEngine
to locate and launch them via the OS default application.

Trigger phrases:
  "open my resume"
  "open resume.pdf"
  "find my notes"
  "open last downloaded file"
  "open the last download"
"""

import logging
import os
import re
import subprocess
import sys
from typing import Optional

from noha.skills.base_skill import BaseSkill
from noha.core.file_engine import file_engine

logger = logging.getLogger("noha.skills.file")

_OPEN_RE = re.compile(
    r"^(?:open|find|launch)\s+(?:my\s+|the\s+)?(.+)$",
    re.IGNORECASE
)

_LAST_DL_PHRASES = {
    "last downloaded file",
    "last download",
    "latest download",
    "recent download",
}

class FileSkill(BaseSkill):
    """
    Finds and opens local files.
    Registered at priority 40 — before OpenAppSkill so "open my resume"
    matches here before OpenApp tries to launch an app called "my resume".
    """

    def can_handle(self, text: str) -> bool:
        # Check explicit latest-download phrase
        for prefix in ("open ", "find ", "launch ", "show "):
            for dl in _LAST_DL_PHRASES:
                if text.startswith(prefix) and dl in text:
                    return True

        # Otherwise, check if it looks like a file request
        m = _OPEN_RE.match(text)
        if m:
            target = m.group(1).strip()
            # If it has an extension, it's definitely a file
            if "." in target and len(target.split(".")[-1]) in (2,3,4):
                return True
            
            # If they used "my", it's usually a file
            if text.startswith("open my ") or text.startswith("find my "):
                return True
                
            # Let intent extractor handle "open_file {params}"
            if target.startswith("file "):
                return True
        return False

    def execute(self, text: str) -> str:
        # 1. Handle last download
        for prefix in ("open ", "find ", "launch ", "show "):
            for dl in _LAST_DL_PHRASES:
                if text.startswith(prefix) and dl in text:
                    path = file_engine.get_last_download()
                    if not path:
                        return "I couldn't find any recent files in your Downloads folder."
                    self._open_file(str(path))
                    return f"Opening your most recent download: {path.name}."

        # 2. Extract keyword
        m = _OPEN_RE.match(text)
        if not m:
            return "I couldn't figure out which file you wanted to open."
            
        keyword = m.group(1).strip()
        if keyword.startswith("file "):
            keyword = keyword[5:].strip()

        # 3. Search
        path = file_engine.find_file(keyword)
        if not path:
            return f"I couldn't find a file matching '{keyword}' in your Documents, Downloads, or Desktop."

        # 4. Open
        success = self._open_file(str(path))
        if success:
            return f"Opening '{path.name}'."
        return f"I found '{path.name}', but there was an error trying to open it."

    def _open_file(self, filepath: str) -> bool:
        """Launch a file with its default OS handler."""
        try:
            if sys.platform == "win32":
                os.startfile(filepath)
            elif sys.platform == "darwin":
                subprocess.call(["open", filepath])
            else:
                subprocess.call(["xdg-open", filepath])
            logger.info("FileSkill: launched %r", filepath)
            return True
        except Exception as exc:
            logger.error("FileSkill: failed to launch %r: %s", filepath, exc)
            return False
