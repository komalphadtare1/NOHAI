"""
system_tray.py
--------------
Windows system tray icon using pystray + Pillow.

Features
--------
- Animated tray icon that reflects current pipeline state
- Right-click context menu: Open UI / Mute TTS / Exit
- Clicking the icon opens the main window

Threading: pystray runs in its own daemon thread.  All UI interactions
(show/hide window) are marshalled back to the Tk main thread via after().
"""

import logging
import threading
from typing import Optional, Callable

logger = logging.getLogger("noha.ui.tray")


def _make_icon_image(color: str = "#3b82f6") -> "Image":
    """
    Generate a 64×64 PNG in memory for the tray icon.
    Draws a simple circle with the letter N on a dark background.
    """
    from PIL import Image, ImageDraw, ImageFont

    size  = 64
    img   = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw  = ImageDraw.Draw(img)

    # Dark background circle
    draw.ellipse([2, 2, size-2, size-2], fill="#13161e")

    # Accent ring
    r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
    draw.ellipse([4, 4, size-4, size-4], outline=(r, g, b, 230), width=4)

    # Letter N
    draw.text((22, 15), "N", fill=(r, g, b, 255), font=None)

    return img


class SystemTrayIcon:
    """
    Manages the pystray icon lifecycle.

    Parameters
    ----------
    window :
        NohaWindow instance — for show/hide calls.
    on_exit :
        Callable invoked when "Exit" is chosen from the tray menu.
    tts_worker :
        TTSWorker instance — for Mute TTS menu item.
    """

    def __init__(
        self,
        window,
        on_exit:    Callable,
        tts_worker  = None,
    ) -> None:
        self._window    = window
        self._on_exit   = on_exit
        self._tts       = tts_worker
        self._icon      = None
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Launch the tray icon in a daemon thread."""
        self._thread = threading.Thread(
            target = self._run,
            name   = "noha-tray",
            daemon = True,
        )
        self._thread.start()
        logger.info("SystemTray started.")

    def stop(self) -> None:
        if self._icon:
            self._icon.stop()
        logger.info("SystemTray stopped.")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run(self) -> None:
        try:
            import pystray
            from PIL import Image

            img  = _make_icon_image("#3b82f6")
            menu = pystray.Menu(
                pystray.MenuItem("Open Noha",     self._open_ui, default=True),
                pystray.MenuItem(
                    "Mute TTS",
                    self._toggle_tts,
                    checked = lambda item: self._tts.is_muted if self._tts else False,
                ),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("Exit",          self._exit),
            )

            self._icon = pystray.Icon(
                name    = "Noha",
                icon    = img,
                title   = "Noha — AI Voice Assistant",
                menu    = menu,
            )
            self._icon.run()

        except ImportError as exc:
            logger.warning("pystray/Pillow not installed — tray disabled. (%s)", exc)
        except Exception as exc:
            logger.error("Tray error: %s", exc, exc_info=True)

    def _open_ui(self, icon=None, item=None) -> None:
        """Called from the tray thread — marshal to Tk thread via after()."""
        try:
            # Use root.after() to safely call Tk from a non-Tk thread
            self._window._root.after(0, self._window.show_from_tray)
        except Exception as exc:
            logger.error("Tray show_ui error: %s", exc)

    def _toggle_tts(self, icon=None, item=None) -> None:
        if self._tts:
            self._tts.set_muted(not self._tts.is_muted)

    def _exit(self, icon=None, item=None) -> None:
        if self._icon:
            self._icon.stop()
        self._on_exit()
