"""
settings_manager.py
-------------------
Phase 4 backward-compatibility shim.

Phase 2 and Phase 3 code imports:
    from noha.config.settings_manager import settings

This module re-exports `config` from config_manager under the old name
`settings` so every existing call site continues to work unchanged:

    settings.online_mode            → config.online_mode
    settings.feature("web_search")  → config.feature("web_search")
    settings.cooldown_sec           → config.cooldown_sec
    settings.get("features.x")      → config.get("x")   (flat key space)

New Phase 4 code should import `config` directly:
    from noha.config.config_manager import config
"""

from noha.config.config_manager import config  # noqa: F401

# Backward-compat alias — never remove; existing skills depend on this name
settings = config
