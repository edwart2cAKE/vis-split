"""Terminal-style log panel."""

from __future__ import annotations

from datetime import UTC, datetime
from html import escape

from PySide6.QtGui import QFont, QTextCursor
from PySide6.QtWidgets import QPlainTextEdit, QWidget


class LogPanel(QPlainTextEdit):
    """Read-only terminal-style log. Auto-scrolls to bottom.

    Captures status lines the CLI prints. Max 10,000 lines (ring buffer).
    """

    MAX_LINES: int = 10_000

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(self.MAX_LINES)

        # Monospace font
        font = QFont("monospace")
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPointSize(10)
        self.setFont(font)

    def append_line(self, text: str) -> None:
        """Append a normal log line with timestamp."""
        timestamp = datetime.now(tz=UTC).strftime("%H:%M:%S")
        self.appendHtml(
            f'<span style="color:#909090;">[{timestamp}]</span> ' +
            f'<span style="white-space:pre-wrap;">{escape(text)}</span>'
        )
        self._auto_scroll()

    def append_error(self, text: str) -> None:
        """Append an error line in red."""
        timestamp = datetime.now(tz=UTC).strftime("%H:%M:%S")
        self.appendHtml(
            f'<span style="color:#909090;">[{timestamp}]</span> ' +
            f'<span style="color:#ef4444; font-weight:bold;">ERROR: {escape(text)}</span>'
        )
        self._auto_scroll()

    def append_split(self, split_id: int, name: str) -> None:
        """Append a split event line in green."""
        timestamp = datetime.now(tz=UTC).strftime("%H:%M:%S")
        self.appendHtml(
            f'<span style="color:#909090;">[{timestamp}]</span> ' +
            '<span style="color:#96db59; font-weight:bold;">' +
            f"SPLIT #{split_id}: {escape(name)}</span>"
        )
        self._auto_scroll()

    def append_start(self, name: str) -> None:
        """Append a start event line in yellow."""
        timestamp = datetime.now(tz=UTC).strftime("%H:%M:%S")
        self.appendHtml(
            f'<span style="color:#909090;">[{timestamp}]</span> ' +
            f'<span style="color:#facc15; font-weight:bold;">START: {escape(name)}</span>'
        )
        self._auto_scroll()

    def _auto_scroll(self) -> None:
        """Scroll to bottom."""
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.setTextCursor(cursor)
        self.ensureCursorVisible()
