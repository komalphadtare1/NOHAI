"""
settings_window.py
------------------
Phase 18: Productization — Settings UI.

A CustomTkinter modal window to toggle major assistant features.
Saves directly to config/settings.json via config_manager.
"""

import customtkinter as ctk
from typing import Callable

from noha.config.config_manager import config

class SettingsWindow(ctk.CTkToplevel):
    def __init__(self, parent, on_close: Callable = None):
        super().__init__(parent)
        self.title("Noha Settings")
        self.geometry("380x420")
        self.resizable(False, False)
        
        self._on_close = on_close
        self.protocol("WM_DELETE_WINDOW", self._handle_close)

        # Make it modal
        self.transient(parent)
        self.grab_set()

        # Build UI
        self._build_ui()
        
    def _build_ui(self):
        title = ctk.CTkLabel(self, text="Application Settings", font=("Segoe UI", 18, "bold"))
        title.pack(pady=(20, 10))

        # Toggles
        self._add_toggle("ai_chat", "Conversational AI Fallback")
        self._add_toggle("online_ai_enabled", "Enable Cloud AI (GPT) for complex tasks")
        self._add_toggle("suggestions_enabled", "Proactive Suggestions")
        self._add_toggle("personality_enabled", "Natural Voice Personality")
        self._add_toggle("learning_enabled", "Behavioral Learning")
        self._add_toggle("history_enabled", "Command Replay")

        close_btn = ctk.CTkButton(self, text="Done", command=self._handle_close)
        close_btn.pack(side="bottom", pady=20)

    def _add_toggle(self, key: str, label: str):
        frame = ctk.CTkFrame(self, fg_color="transparent")
        frame.pack(fill="x", padx=20, pady=8)
        
        current_val = config.is_feature_enabled(key)
        
        var = ctk.BooleanVar(value=current_val)
        
        def on_toggle():
            config.set(key, var.get())
            
        switch = ctk.CTkSwitch(
            frame, text=label, variable=var,
            font=("Segoe UI", 12), command=on_toggle,
            fg_color="#3b82f6", progress_color="#10b981"
        )
        switch.pack(side="left")

    def _handle_close(self):
        self.grab_release()
        self.destroy()
        if self._on_close:
            self._on_close()
