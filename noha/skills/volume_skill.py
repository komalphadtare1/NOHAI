"""
volume_skill.py
---------------
Adjusts Windows master volume using pycaw (Windows Audio Session API).

Supported commands (examples):
  "set volume to 50"         → sets master volume to 50 %
  "volume up"                → raises volume by STEP_PCT percent
  "increase volume"          → same as volume up
  "volume down"              → lowers volume by STEP_PCT percent
  "decrease volume"          → same as volume down
  "mute"                     → mutes audio
  "unmute"                   → unmutes audio

Architecture decision:
  - pycaw gives direct access to the Windows IAudioEndpointVolume COM
    interface, making it more reliable than simulating keyboard presses
    and completely offline.
  - Volume is always clamped to [0.0, 1.0] before writing so we cannot
    accidentally go out of range even if parsed values are wild.
  - Parsing is done with a simple regex; no NLP dependency required.
"""

import re
import logging
from noha.skills.base_skill import BaseSkill
from noha.config.config_manager import config

logger = logging.getLogger("noha.skills.volume")

STEP_PCT = 10   # how many percent to step up/down per command

# Matches "set volume to <number>" or "volume <number>"
_SET_PATTERN = re.compile(r"(?:set\s+)?volume\s+to\s+(\d{1,3})|volume\s+(\d{1,3})")

_TRIGGER_UP    = ("volume up", "increase volume", "turn up", "louder")
_TRIGGER_DOWN  = ("volume down", "decrease volume", "turn down", "quieter", "lower volume")
_TRIGGER_SET   = ("set volume", "volume to")
_TRIGGER_MUTE  = ("mute",)
_TRIGGER_UNMUTE = ("unmute",)


def _get_volume_interface():
    """
    Returns a pycaw IAudioEndpointVolume-compatible object.

    pycaw >= 20230407 exposes EndpointVolume directly on the AudioDevice
    object returned by AudioUtilities.GetSpeakers(), so no Activate /
    QueryInterface calls are needed.
    """
    try:
        from pycaw.pycaw import AudioUtilities
        device = AudioUtilities.GetSpeakers()
        return device.EndpointVolume   # pycaw >= 20230407
    except Exception as exc:
        logger.error("Could not access Windows Audio API: %s", exc)
        return None


class VolumeSkill(BaseSkill):
    """Controls Windows master volume via pycaw."""

    def can_handle(self, text: str) -> bool:
        triggers = _TRIGGER_UP + _TRIGGER_DOWN + _TRIGGER_MUTE + _TRIGGER_UNMUTE
        if any(t in text for t in triggers):
            return True
        if _SET_PATTERN.search(text):
            return True
        return False

    def execute(self, text: str) -> str:
        if not config.is_feature_enabled("volume_control"):
            return "Volume control is disabled. Say 'enable volume control' to turn it on."

        vol = _get_volume_interface()
        if vol is None:
            return "Sorry, I couldn't access the Windows audio system."

        # --- Mute / Unmute ---
        if any(t in text for t in _TRIGGER_UNMUTE):
            vol.SetMute(0, None)
            logger.info("VolumeSkill: unmuted")
            return "Audio unmuted."

        if any(t in text for t in _TRIGGER_MUTE):
            vol.SetMute(1, None)
            logger.info("VolumeSkill: muted")
            return "Audio muted."

        # --- Set absolute level ---
        match = _SET_PATTERN.search(text)
        if match:
            raw = int(match.group(1) or match.group(2))
            level = max(0, min(100, raw)) / 100.0
            vol.SetMasterVolumeLevelScalar(level, None)
            logger.info("VolumeSkill: set to %d%%", int(level * 100))
            return f"Volume set to {int(level * 100)} percent."

        # --- Step up / down ---
        current = vol.GetMasterVolumeLevelScalar()

        if any(t in text for t in _TRIGGER_UP):
            new_level = min(1.0, current + STEP_PCT / 100.0)
            vol.SetMasterVolumeLevelScalar(new_level, None)
            logger.info("VolumeSkill: increased to %d%%", int(new_level * 100))
            return f"Volume increased to {int(new_level * 100)} percent."

        if any(t in text for t in _TRIGGER_DOWN):
            new_level = max(0.0, current - STEP_PCT / 100.0)
            vol.SetMasterVolumeLevelScalar(new_level, None)
            logger.info("VolumeSkill: decreased to %d%%", int(new_level * 100))
            return f"Volume decreased to {int(new_level * 100)} percent."

        return "I understood you wanted to change the volume, but I wasn't sure how."
