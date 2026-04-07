"""
pipeline_state.py
-----------------
Canonical state enum for the Noha processing pipeline.

Centralising state here means every component (AudioListener, the processing
pipeline, future GUI) can import the same type without circular imports.

States
------
IDLE        - system is running but not actively capturing speech
LISTENING   - VAD has not yet triggered; background mic capture is active
RECORDING   - VAD has detected speech onset; frames are being accumulated
PROCESSING  - an utterance is being transcribed by WhisperEngine
EXECUTING   - a skill is running in response to recognised text
"""

from enum import Enum, auto


class PipelineState(Enum):
    IDLE       = auto()   # warm standby — mic on, no speech in progress
    LISTENING  = auto()   # actively sampling; no speech detected yet
    RECORDING  = auto()   # speech in progress; frames accumulating (VAD active)
    PROCESSING = auto()   # Whisper transcription running
    EXECUTING  = auto()   # matched skill is executing
