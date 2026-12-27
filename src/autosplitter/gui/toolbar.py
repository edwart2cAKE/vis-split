"""The two toolbars: settings along the top, run actions down the right side."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import cast

from PySide6.QtCore import QObject, QSize, Qt, Signal, SignalInstance
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QComboBox, QLabel, QMenu, QToolBar, QToolButton, QWidget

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
    config_selected: Signal = Signal(str)
    open_clicked: Signal = Signal()
    new_clicked: Signal = Signal()
    wizard_clicked: Signal = Signal()
    check_clicked: Signal = Signal()
    probe_clicked: Signal = Signal()
    snapshot_clicked: Signal = Signal()
    detect_clicked: Signal = Signal()
    import_names_clicked: Signal = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.main: QToolBar = self._make_bar("Main Toolbar", 24, parent)
        self.side: QToolBar = self._make_bar("Run Toolbar", 20, parent)

        self._configs: QComboBox = QComboBox()
        self._configs.setMinimumWidth(190)
        self._configs.setToolTip("Game config")
        _ = self._configs.activated.connect(self._on_config_picked)
        _ = self.main.addWidget(self._configs)
        new = self._add(self.main, "new", "New", self.new_clicked)
        wizard = self._add(self.main, "tools", "Setup wizard", self.wizard_clicked)
        opener = self._add(self.main, "open", "Open", self.open_clicked)
        _ = self.main.addSeparator()

        self._record: QAction = self._add(self.main, "record", "Record", self.record_clicked)
        self._livesplit: QAction = self._add(self.main, "livesplit", "LiveSplit", self.livesplit_clicked)
        self._loop: QAction = self._add(self.main, "loop", "Loop", self.loop_clicked)
        for action in (self._record, self._livesplit, self._loop):
            action.setCheckable(True)
        _ = self.main.addSeparator()
        reload = self._add(self.main, "reload", "Reload", self.reload_clicked)

        tools = QToolButton()
        tools.setText("Tools")
        tools.setIcon(make_icon("tools"))
        tools.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        tools.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(tools)
        for text, signal in (
            ("Check config", self.check_clicked),
            ("Measure color in region (current frame)", self.probe_clicked),
            ("Save current frame...", self.snapshot_clicked),
            ("Test images...", self.detect_clicked),
            ("Import split names from .lss or .xml...", self.import_names_clicked),
        ):
            action = menu.addAction(text)
            _ = action.triggered.connect(self._emitter(signal))
        tools.setMenu(menu)
        _ = self.main.addWidget(tools)
        # Settings that only apply to the next run.
        self._locked: tuple[QAction | QComboBox, ...] = (
            self._configs, new, wizard, opener, reload, self._record, self._livesplit, self._loop,
        )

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
        self._record_available: bool = False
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
        _ = action.triggered.connect(self._emitter(signal))
        bar.addAction(action)
        return action

    @staticmethod
    def _emitter(signal: SignalInstance) -> Callable[..., None]:
        def emit(_checked: bool = False) -> None:
            signal.emit()

        return emit

    def _on_config_picked(self, index: int) -> None:
        path = cast(object, self._configs.itemData(index))
        if isinstance(path, str):
            self.config_selected.emit(path)

    def set_configs(self, paths: list[str], current: str) -> None:
        """Fill the config picker and select ``current``."""
        self._configs.clear()
        for path in paths:
            self._configs.addItem(Path(path).stem, path)
        self._configs.setCurrentIndex(paths.index(current) if current in paths else -1)

    def set_title(self, title: str) -> None:
        """Show the game name above the run actions."""
        self._title.setText(title)

    def set_running(self, running: bool) -> None:
        """Update action states based on pipeline running state."""
        self._start.setEnabled(not running)
        self._stop.setEnabled(running)
        self._split.setEnabled(running)
        self._start_timer.setEnabled(running)
        for widget in self._locked:
            widget.setEnabled(not running)
        self._record.setEnabled(self._record_available and not running)

    def set_record_available(self, available: bool) -> None:
        self._record_available = available
        self._record.setEnabled(available and self._start.isEnabled())
        self._record.setToolTip("" if available else "Add a record: section to the config")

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
