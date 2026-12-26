"""QApplication setup: a dark theme in the style of Prism Launcher."""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def setup_app() -> None:
    """Apply the global style and palette (high-DPI scaling is on by default in Qt6)."""
    from PySide6.QtGui import QColor, QPalette
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if not isinstance(app, QApplication):
        return
    app.setStyle("Fusion")

    roles = QPalette.ColorRole
    colors = {
        roles.Window: "#313131",
        roles.WindowText: "#ffffff",
        roles.Base: "#222222",
        roles.AlternateBase: "#2a2a2a",
        roles.ToolTipBase: "#2a82da",
        roles.ToolTipText: "#ffffff",
        roles.Text: "#ffffff",
        roles.Button: "#303030",
        roles.ButtonText: "#ffffff",
        roles.BrightText: "#ff0000",
        roles.Link: "#2fa3c6",
        roles.Highlight: "#96db59",
        roles.HighlightedText: "#000000",
        roles.PlaceholderText: "#808080",
    }
    palette = QPalette()
    for role, color in colors.items():
        palette.setColor(role, QColor(color))
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#808080"))
    app.setPalette(palette)
