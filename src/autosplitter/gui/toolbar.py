"""The two toolbars: settings along the top, run actions down the right side."""

from __future__ import annotations

from PySide6.QtCore import QObject, QSize, Qt, Signal, SignalInstance
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QLabel, QToolBar, QWidget

from .icons import make_icon


class Toolbar(QObject):
    """Top bar: Record, LiveSplit, Loop, Reload. Side bar: Start, Stop, Split, Start Timer."""

    start_clicked: Signal = Signal()
    stop_clicked: Signal = Signal()
    record_clicked: Signal = Signal()
    livesplit_clicked: Signal = Signal()
    loop_clicked: Signal = Signal()
    reload_clicked: Signal = Signal()
    split_clicked: Signal = Signal()
    start_timer_clicked: Signal = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.main: QToolBar = self._make_bar("Main Toolbar", 24, parent)
        self.side: QToolBar = self._make_bar("Run Toolbar", 20, parent)

        self._record: QAction = self._add(self.main, "record", "Record", self.record_clicked)
        self._livesplit: QAction = self._add(self.main, "livesplit", "LiveSplit", self.livesplit_clicked)
        self._loop: QAction = self._add(self.main, "loop", "Loop", self.loop_clicked)
        for action in (self._record, self._livesplit, self._loop):
            action.setCheckable(True)
        _ = self.main.addSeparator()
        _ = self._add(self.main, "reload", "Reload", self.reload_clicked)

        # Name of the loaded game, above the run actions.
        self._title: QLabel = QLabel()
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title.setWordWrap(True)
        self._title.setFixedWidth(140)
        self._title.setStyleSheet("font-weight: bold; padding: 8px 4px;")
        _ = self.side.addWidget(self._title)
        _ = self.side.addSeparator()

        self._start: QAction = self._add(self.side, "start", "Start", self.start_clicked)
        self._stop: QAction = self._add(self.side, "stop", "Stop", self.stop_clicked)
        _ = self.side.addSeparator()
        self._split: QAction = self._add(self.side, "split", "Split", self.split_clicked)
        self._start_timer: QAction = self._add(self.side, "timer", "Start Timer", self.start_timer_clicked)
        self.set_running(False)

        # Side-bar buttons share one width, so their icons line up.
        for action in (self._start, self._stop, self._split, self._start_timer):
            self.side.widgetForAction(action).setFixedWidth(140)

    @staticmethod
    def _make_bar(title: str, icon_size: int, parent: QWidget | None) -> QToolBar:
        bar = QToolBar(title, parent)
        bar.setMovable(False)
        bar.setFloatable(False)
        bar.setIconSize(QSize(icon_size, icon_size))
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        bar.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        return bar

    def _add(self, bar: QToolBar, icon: str, text: str, signal: SignalInstance) -> QAction:
        action = QAction(make_icon(icon), text, self)
        _ = action.triggered.connect(lambda _checked=False: signal.emit())
        bar.addAction(action)
        return action

    def set_title(self, title: str) -> None:
        """Show the game name above the run actions."""
        self._title.setText(title)

    def set_running(self, running: bool) -> None:
        """Update action states based on pipeline running state."""
        self._start.setEnabled(not running)
        self._stop.setEnabled(running)
        self._split.setEnabled(running)
        self._start_timer.setEnabled(running)

    def set_recording(self, recording: bool) -> None:
        """Update recording action state."""
        self._record.setChecked(recording)
        self._record.setText("Stop Rec" if recording else "Record")

    def set_livesplit(self, enabled: bool) -> None:
        """Update LiveSplit action state."""
        self._livesplit.setChecked(enabled)

    def set_loop(self, enabled: bool) -> None:
        """Update Loop action state."""
        self._loop.setChecked(enabled)
