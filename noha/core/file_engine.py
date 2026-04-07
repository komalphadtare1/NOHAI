"""
file_engine.py
--------------
Phase 16: File Intelligence.

Searches common user directories recursively for files matching a keyword,
prioritising recently modified files. Exposes a clean API for FileSkill.

Design decisions
-----------------
1. Scoped search
   We do not scan C:\\ entirely, which would be extremely slow and invasive.
   We only scan standard user folders: Desktop, Documents, Downloads.

2. OS-agnostic path resolution (mostly)
   Uses pathlib to resolve `~` to the current user's profile home.

3. Performance
   Maintains a short-lived internal cache (LRU-like dict) to avoid re-walking
   directories if the user asks for the same file twice in one session.

4. Graceful handling of locked/missing folders
   Ignores PermissionError when traversing directories.
"""

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger("noha.file_engine")

_SEARCH_DIRS = [
    "Desktop",
    "Documents",
    "Downloads",
]

_COMMON_EXTS = {".pdf", ".docx", ".doc", ".txt", ".csv", ".xlsx", ".md", ".json"}


@dataclass
class FileResult:
    path: Path
    mtime: float
    size: int


class FileEngine:
    def __init__(self) -> None:
        self._home = Path.home()
        self._cache: dict[str, tuple[float, FileResult]] = {}
        self._cache_ttl = 300.0  # 5 mins

    def find_file(self, keyword: str) -> Optional[Path]:
        """
        Search for a file containing `keyword` in its name.
        Returns the path of the most recently modified matching file, or None.
        """
        keyword = keyword.strip().lower()
        if not keyword:
            return None

        # Ignore generic words that might mess up the search
        if keyword in ("file", "document", "spreadsheet", "notes"):
            return None

        # Cache check
        if keyword in self._cache:
            mtime, result = self._cache[keyword]
            if (time.time() - mtime) < self._cache_ttl and result.path.exists():
                logger.debug("FileEngine: cache hit for %r -> %s", keyword, result.path)
                return result.path

        logger.info("FileEngine: scanning for %r...", keyword)
        matches: list[FileResult] = []

        for d in _SEARCH_DIRS:
            target_dir = self._home / d
            if not target_dir.exists():
                continue

            for root, _, files in os.walk(target_dir):
                for f in files:
                    if keyword in f.lower():
                        # We found a match. Stats it so we can rank by recent.
                        try:
                            full_path = Path(root) / f
                            st = full_path.stat()
                            matches.append(FileResult(
                                path=full_path,
                                mtime=st.st_mtime,
                                size=st.st_size
                            ))
                        except (OSError, PermissionError):
                            pass

        if not matches:
            logger.info("FileEngine: no matches found for %r.", keyword)
            return None

        # Sort by most recently modified (highest mtime first)
        matches.sort(key=lambda mr: mr.mtime, reverse=True)
        best = matches[0]

        # Cache it
        self._cache[keyword] = (time.time(), best)
        
        logger.info("FileEngine: best match for %r is %s", keyword, best.path)
        return best.path

    def get_last_download(self) -> Optional[Path]:
        """Return the most recently modified file in the Downloads folder."""
        dl_dir = self._home / "Downloads"
        if not dl_dir.exists():
            return None

        latest = 0.0
        latest_path = None
        
        try:
            for item in dl_dir.iterdir():
                if item.is_file():
                    mt = item.stat().st_mtime
                    if mt > latest:
                        latest = mt
                        latest_path = item
        except Exception as exc:
            logger.warning("FileEngine: could not scan Downloads: %s", exc)

        return latest_path

file_engine = FileEngine()
