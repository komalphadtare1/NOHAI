"""
base_skill.py
-------------
Defines the abstract contract every Noha skill must satisfy.

Architecture decision:
  - Using Python's `abc.ABC` + `@abstractmethod` enforces the interface at
    class-definition time, not at runtime — bad skills are caught immediately.
  - `can_handle` receives already-lowercased text so individual skills can
    use simple `in` checks or regex without worrying about case.
  - `execute` returns a plain str; future phases can evolve this to a 
    richer SkillResponse dataclass (with TTS markup, UI flags, etc.).
  - Skills are instantiated with zero arguments so SkillExecutor can discover
    and create them dynamically.  Constructor dependencies should use optional
    keyword arguments with sensible defaults.
"""

from abc import ABC, abstractmethod


class BaseSkill(ABC):
    """
    Abstract base class for all Noha skills.

    Subclass this, implement `can_handle` and `execute`, drop the file into
    the `noha/skills/` folder, and it will be auto-loaded on next startup.
    """

    @abstractmethod
    def can_handle(self, text: str) -> bool:
        """
        Return True if this skill should handle the given (lowercased) text.

        Parameters
        ----------
        text : str
            Lowercased, stripped transcription from WhisperEngine.

        Returns
        -------
        bool
        """

    @abstractmethod
    def execute(self, text: str) -> str:
        """
        Carry out the action and return a human-readable response string.

        Parameters
        ----------
        text : str
            Lowercased, stripped transcription (same as passed to can_handle).

        Returns
        -------
        str
            Description of what was done or an error message.
        """

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}>"
