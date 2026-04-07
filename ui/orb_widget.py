"""
orb_widget.py
-------------
Floating status orb: a compact, always-on-top indicator window that shows
the current pipeline state as an animated circle, positioned at the
bottom-right corner of the screen.

Behaviour
---------
- IDLE / LISTENING  → soft grey pulse (slow, subtle)
- RECORDING         → cyan glow (fast pulse, "I can hear you")
- PROCESSING        → amber spin-ring (Whisper thinking)
- EXECUTING         → green flash (skill running)

The orb auto-hides after AUTO_HIDE_SEC seconds of IDLE/LISTENING state
and reappears as soon as a new state arrives.

Threading: all Tkinter calls happen on the main thread via after().
State is delivered from the backend via the UIEvent queue (no direct
coupling to the orb from worker threads).
"""

import math
import logging
import tkinter as tk

from noha.core.pipeline_state import PipelineState

logger = logging.getLogger("noha.ui.orb")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ORB_SIZE      = 64        # canvas width and height in pixels
PULSE_PERIOD  = 40        # ms between animation frames
AUTO_HIDE_SEC = 8         # seconds of IDLE before orb hides itself

# Palette: state → (orb_color, ring_color, animation_mode)
_STATE_STYLE: dict[PipelineState, tuple[str, str, str]] = {
    PipelineState.IDLE:       ("#2a2a2a", "#3a3a3a", "pulse_slow"),
    PipelineState.LISTENING:  ("#1a3a4a", "#1e6080", "pulse_slow"),
    PipelineState.RECORDING:  ("#003d5c", "#00c8ff", "pulse_fast"),
    PipelineState.PROCESSING: ("#3d2800", "#ff9500", "spin"),
    PipelineState.EXECUTING:  ("#003d1a", "#00e676", "flash"),
}

_STATE_LABEL: dict[PipelineState, str] = {
    PipelineState.IDLE:       "",
    PipelineState.LISTENING:  "Listening",
    PipelineState.RECORDING:  "Hearing...",
    PipelineState.PROCESSING: "Thinking...",
    PipelineState.EXECUTING:  "Executing",
}


class OrbWidget:
    """
    A small floating Tk toplevel window that displays the pipeline state.

    Parameters
    ----------
    root : tk.Tk
        The parent root window (must already exist).
    """

    def __init__(self, root: tk.Tk) -> None:
        self._root          = root
        self._state         = PipelineState.IDLE
        self._angle         = 0.0      # for spin animation
        self._phase         = 0.0      # for pulse animation
        self._idle_ticks    = 0        # frames spent in IDLE/LISTENING
        self._hidden        = False

        self._win   = self._build_window()
        self._canvas, self._orb_id, self._ring_id, self._label_var = \
            self._build_canvas()

        self._position_bottom_right()
        self._tick()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_state(self, state: PipelineState) -> None:
        """Update the displayed state (call from main thread only)."""
        self._state      = state
        self._idle_ticks = 0
        if self._hidden:
            self._show()

    # ------------------------------------------------------------------
    # Window construction
    # ------------------------------------------------------------------

    def _build_window(self) -> tk.Toplevel:
        win = tk.Toplevel(self._root)
        win.title("")
        win.overrideredirect(True)       # no title bar
        win.attributes("-topmost", True)
        win.attributes("-alpha", 0.92)
        win.configure(bg="#111111")
        win.resizable(False, False)
        # Allow dragging
        win.bind("<ButtonPress-1>",   self._drag_start)
        win.bind("<B1-Motion>",       self._drag_motion)
        return win

    def _build_canvas(self):
        frame = tk.Frame(self._win, bg="#111111", padx=6, pady=4)
        frame.pack()

        canvas = tk.Canvas(
            frame, width=ORB_SIZE, height=ORB_SIZE,
            bg="#111111", highlightthickness=0,
        )
        canvas.pack()

        # Outer glow ring
        ring_id = canvas.create_oval(4, 4, ORB_SIZE-4, ORB_SIZE-4,
                                     outline="#1e6080", width=3, fill="")
        # Inner orb
        orb_id  = canvas.create_oval(12, 12, ORB_SIZE-12, ORB_SIZE-12,
                                     fill="#1a3a4a", outline="")

        # Label below canvas
        label_var = tk.StringVar(value="Listening")
        tk.Label(
            frame, textvariable=label_var,
            font=("Segoe UI", 8), fg="#aaaaaa", bg="#111111",
        ).pack(pady=(2, 0))

        return canvas, orb_id, ring_id, label_var

    def _position_bottom_right(self) -> None:
        sw = self._win.winfo_screenwidth()
        sh = self._win.winfo_screenheight()
        self._win.geometry(f"+{sw - 110}+{sh - 130}")

    # ------------------------------------------------------------------
    # Drag support
    # ------------------------------------------------------------------

    def _drag_start(self, event) -> None:
        self._drag_x = event.x_root - self._win.winfo_x()
        self._drag_y = event.y_root - self._win.winfo_y()

    def _drag_motion(self, event) -> None:
        x = event.x_root - self._drag_x
        y = event.y_root - self._drag_y
        self._win.geometry(f"+{x}+{y}")

    # ------------------------------------------------------------------
    # Animation loop
    # ------------------------------------------------------------------

    def _tick(self) -> None:
        """Called every PULSE_PERIOD ms on the main thread."""
        style = _STATE_STYLE.get(self._state, _STATE_STYLE[PipelineState.IDLE])
        _, ring_color, mode = style

        self._phase = (self._phase + 0.08) % (2 * math.pi)
        self._angle = (self._angle + 6) % 360

        if mode == "pulse_slow":
            alpha = 0.35 + 0.25 * math.sin(self._phase * 0.5)
            self._set_ring_alpha(ring_color, alpha)
        elif mode == "pulse_fast":
            alpha = 0.45 + 0.55 * abs(math.sin(self._phase * 2))
            self._set_ring_alpha(ring_color, alpha)
            self._draw_spin_arc(ring_color, self._angle, 270)
        elif mode == "spin":
            self._draw_spin_arc(ring_color, self._angle, 120)
        elif mode == "flash":
            alpha = 0.6 + 0.4 * abs(math.sin(self._phase * 3))
            self._set_ring_alpha(ring_color, alpha)

        # Update label
        label = _STATE_LABEL.get(self._state, "")
        self._label_var.set(label)

        # Update orb fill colour
        orb_color = style[0]
        self._canvas.itemconfig(self._orb_id, fill=orb_color)

        # Auto-hide after sustained IDLE/LISTENING
        if self._state in (PipelineState.IDLE, PipelineState.LISTENING):
            self._idle_ticks += 1
            if self._idle_ticks > (AUTO_HIDE_SEC * 1000 // PULSE_PERIOD):
                self._hide()
        else:
            self._idle_ticks = 0

        self._win.after(PULSE_PERIOD, self._tick)

    def _set_ring_alpha(self, color: str, alpha: float) -> None:
        """Approximate alpha blending by interpolating color with background."""
        blended = _blend_hex(color, "#111111", alpha)
        self._canvas.itemconfig(self._ring_id, outline=blended, dash=())

    def _draw_spin_arc(self, color: str, start: float, extent: int) -> None:
        """Draw a spinning arc overlay for PROCESSING/RECORDING states."""
        c = ORB_SIZE // 2
        r = c - 5
        # Update the ring to look like an arc by rotating dash pattern
        self._canvas.itemconfig(
            self._ring_id,
            outline=color,
            dash=(8, 6),
            dashoffset=int(self._angle),
        )

    def _show(self) -> None:
        self._win.deiconify()
        self._hidden      = False
        self._idle_ticks  = 0

    def _hide(self) -> None:
        self._win.withdraw()
        self._hidden = True


# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------

def _blend_hex(fg: str, bg: str, alpha: float) -> str:
    """Blend fg onto bg at the given alpha (0=bg, 1=fg)."""
    def parse(h: str) -> tuple[int, int, int]:
        h = h.lstrip("#")
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)

    fr, fg_, fb = parse(fg)
    br, bgv, bb = parse(bg)
    r = int(fr * alpha + br * (1 - alpha))
    g = int(fg_ * alpha + bgv * (1 - alpha))
    b = int(fb * alpha + bb * (1 - alpha))
    return f"#{r:02x}{g:02x}{b:02x}"
