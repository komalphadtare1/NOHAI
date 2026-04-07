"""
ui_events.py
------------
Typed event objects that travel from backend threads → UI thread via a Queue.

Using a typed event bus instead of direct callback calls means:
  - No UI imports in backend code
  - No locks needed in the UI — one thread writes, one thread reads
  - Easy to add new event types without touching existing code
  - Events accumulate safely if the UI is briefly busy

All events are frozen dataclasses (immutable) so there is no risk of a
backend thread mutating an event after posting it.
"""

from dataclasses import dataclass
from noha.core.pipeline_state import PipelineState


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UIEvent:
    """Abstract base — never posted directly."""


# ---------------------------------------------------------------------------
# Concrete events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StateChangedEvent(UIEvent):
    """Pipeline state machine transitioned to a new state."""
    state: PipelineState


@dataclass(frozen=True)
class UserSpokeEvent(UIEvent):
    """Whisper produced a non-empty transcription."""
    text: str


@dataclass(frozen=True)
class NohaRespondedEvent(UIEvent):
    """A skill or the AI engine produced a response."""
    text: str


@dataclass(frozen=True)
class ErrorEvent(UIEvent):
    """A non-fatal error occurred in the backend."""
    message: str


@dataclass(frozen=True)
class ShutdownEvent(UIEvent):
    """Backend requested graceful UI shutdown."""


@dataclass(frozen=True)
class SuggestionEvent(UIEvent):
    """
    A proactive suggestion is ready to be shown and spoken.

    Attributes
    ----------
    text    : Human-readable suggestion text (shown in UI, spoken via TTS).
    action  : Skill action name (e.g. 'open_app', 'play_youtube'). May be empty.
    params  : Parameters for the action (e.g. 'spotify'). May be empty.
    """
    text:   str
    action: str = ""
    params: str = ""
