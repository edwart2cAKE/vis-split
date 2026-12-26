"""GUI package — PySide6-based Prism Launcher-style interface."""

from __future__ import annotations

import sys
from pathlib import Path

from ..live_hooks import RunCli, RunLive


def launch_gui(config_path: str | None, run_live: RunLive, run_cli: RunCli) -> int:
    """Create QApplication, build MainWindow, exec event loop.

    With no ``config_path``, opens the config used last time.
    Returns the QApplication exit code.
    """
    try:
        from PySide6.QtGui import QIcon
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print(
            "PySide6 is required for the GUI.\nInstall it with: uv sync --extra gui",
            file=sys.stderr,
        )
        return 1

    from .log_stream import LogStream
    from .main_window import MainWindow

    app = QApplication(sys.argv[:1])
    app.setApplicationName("vis-split")
    app.setApplicationDisplayName("AutoSplitter")
    # Wayland finds the taskbar icon through vis-split.desktop (scripts/install_desktop.py);
    # X11 uses the window icon.
    app.setDesktopFileName("vis-split")
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("app_icon.svg"))))

    window = MainWindow(config_path, run_live, run_cli)
    window.show()

    # The live loop and the tools report with print(); show it in the log.
    stdout, stderr = sys.stdout, sys.stderr
    sys.stdout = LogStream(window.log_line.emit, stdout)
    sys.stderr = LogStream(window.log_line.emit, stderr)
    try:
        return app.exec()
    finally:
        sys.stdout, sys.stderr = stdout, stderr
