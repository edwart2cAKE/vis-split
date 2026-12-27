"""Main window — Prism Launcher-style layout."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import override

import cv2
import numpy as np
from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtGui import QCloseEvent, QImage
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QInputDialog,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import ConfigError, load
from ..configs_dir import config_dir, list_configs, new_config
from ..live_hooks import RunCli, RunLive
from ..split_names import import_split_names
from .app import setup_app
from .config_editor import ConfigEditor
from .log_panel import LogPanel
from .status_panels import StatusPanels
from .test_images import TestImagesDialog
from .toolbar import Toolbar
from .video_widget import VideoWidget
from .wizard import SetupWizard
from .workers import PipelineWorker

log = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Main window.

    Layout::

        ┌ top toolbar: Record, LiveSplit, Loop, Reload ────────────────┐
        ├───────────────────────────┬────────────────┬─────────────────┤
        │ Video preview             │ Status panels  │ Game name       │
        ├───────────────────────────┤ and splits     │ Start, Stop     │
        │ Tabs: Log | Config        │                │ Split, Timer    │
        ├───────────────────────────┴────────────────┴─────────────────┤
        │ Status bar                                                   │
        └──────────────────────────────────────────────────────────────┘
    """

    log_line: Signal = Signal(str)  # printed text, from any thread

    def __init__(
        self,
        config_path: str | None,
        run_live: RunLive,
        run_cli: RunCli,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._run_live: RunLive = run_live
        self._run_cli: RunCli = run_cli
        self._settings: QSettings = QSettings("vis-split", "vis-split")
        self._configs_dir: Path = config_dir()
        self._config_path: str = str(Path(config_path or self._last_config()).absolute())
        self._pipeline_running: bool = False
        self._livesplit_enabled: bool = False
        self._loop_enabled: bool = False
        self._record_enabled: bool = False
        self._record_config: str = ""  # the config the Record choice belongs to

        self._worker: PipelineWorker | None = None

        setup_app()
        self._setup_ui()
        self._setup_worker()
        _ = self.log_line.connect(self._log.append_line)
        self._load_config()

    def _last_config(self) -> str:
        last = self._settings.value("config", "")
        if isinstance(last, str) and last and Path(last).is_file():
            return last
        return str(self._configs_dir / "template.yaml")

    def _setup_ui(self) -> None:
        """Build the layout."""
        self.setWindowTitle("AutoSplitter")
        self.setMinimumSize(900, 600)
        self.resize(1200, 700)

        # Central widget
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(4, 4, 4, 4)

        # Video preview
        video_group = QGroupBox("Preview")
        video_layout = QVBoxLayout(video_group)
        video_layout.setContentsMargins(4, 4, 4, 4)
        self._video: VideoWidget = VideoWidget()
        video_layout.addWidget(self._video)

        # Log and config editor share the space under the preview
        self._log: LogPanel = LogPanel()
        self._config_editor: ConfigEditor = ConfigEditor()
        tabs = QTabWidget()
        tabs.addTab(self._log, "Log")
        tabs.addTab(self._config_editor, "Config")

        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(video_group)
        left.addWidget(tabs)
        left.setStretchFactor(0, 3)
        left.setStretchFactor(1, 1)
        left.setSizes([450, 220])

        self._status: StatusPanels = StatusPanels()
        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(self._status)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        main_layout.addWidget(splitter)

        # Toolbars and status bar
        self._toolbar: Toolbar = Toolbar(self)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self._toolbar.main)
        self.addToolBar(Qt.ToolBarArea.RightToolBarArea, self._toolbar.side)
        self.statusBar().showMessage("Ready")

        # Connect toolbar signals
        self._toolbar.start_clicked.connect(self._on_start)
        self._toolbar.stop_clicked.connect(self._on_stop)
        self._toolbar.record_clicked.connect(self._on_record_toggle)
        self._toolbar.livesplit_clicked.connect(self._on_livesplit_toggle)
        self._toolbar.loop_clicked.connect(self._on_loop_toggle)
        self._toolbar.reload_clicked.connect(self._on_reload)
        self._toolbar.split_clicked.connect(self._on_manual_split)
        self._toolbar.start_timer_clicked.connect(self._on_manual_start)
        self._toolbar.config_selected.connect(self._switch_config)
        self._toolbar.open_clicked.connect(self._on_open)
        self._toolbar.new_clicked.connect(self._on_new)
        self._toolbar.wizard_clicked.connect(self._on_wizard)
        self._toolbar.check_clicked.connect(self._on_check)
        self._toolbar.probe_clicked.connect(self._on_probe)
        self._toolbar.snapshot_clicked.connect(self._on_snapshot)
        self._toolbar.detect_clicked.connect(self._on_detect)
        self._toolbar.import_names_clicked.connect(self._on_import_names)

        # Connect config editor signals
        self._config_editor.config_reloaded.connect(self._on_config_reloaded)
        self._config_editor.config_error.connect(self._on_config_error)

    def _setup_worker(self) -> None:
        """Create the pipeline worker (QThread subclass) and connect signals."""
        self._worker = PipelineWorker(self._run_live)

        # Worker → GUI connections (auto-queued because worker is on its own thread)
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.state_changed.connect(self._status.update_state)
        self._worker.match_ratio_updated.connect(self._status.update_match)
        self._worker.fps_updated.connect(self._status.update_fps)
        self._worker.split_index_updated.connect(
            self._status.update_split_index
        )
        self._worker.ls_connection_changed.connect(
            self._status.update_ls_connection
        )
        self._worker.ls_status_updated.connect(
            self._status.update_ls_status
        )
        self._worker.recording_changed.connect(
            self._status.update_recording
        )
        self._worker.ocr_text_updated.connect(self._status.update_ocr)
        self._worker.split_fired.connect(self._on_split_fired)
        self._worker.start_fired.connect(self._on_start_fired)
        self._worker.pipeline_error.connect(self._on_pipeline_error)
        self._worker.finished.connect(self._on_pipeline_finished)

    def _load_config(self) -> None:
        """Show the current config everywhere."""
        self._config_editor.load_config(self._config_path)
        self._log.append_line(f"Loaded config: {self._config_path}")
        self._settings.setValue("config", self._config_path)
        self._toolbar.set_title(Path(self._config_path).stem)
        self._show_picker()
        self._toolbar.set_livesplit(self._livesplit_enabled)
        self._toolbar.set_loop(self._loop_enabled)
        records = self._apply_config()
        if self._record_config != self._config_path:
            self._record_config = self._config_path
            self._record_enabled = records
        self._show_recording(records)

    def _show_picker(self) -> None:
        paths = [str(p) for p in list_configs(self._configs_dir)]
        if self._config_path not in paths:
            paths.append(self._config_path)
        self._toolbar.set_configs(paths, self._config_path)

    def _show_recording(self, available: bool) -> None:
        """Record only works when the config has a ``record:`` section."""
        self._toolbar.set_record_available(available)
        self._toolbar.set_recording(available and self._record_enabled)

    def _apply_config(self) -> bool:
        """Update the preview and split list. True if the config records."""
        try:
            cfg = load(self._config_path)
        except ConfigError as exc:
            self._log.append_error(f"Failed to load config: {exc}")
            self._status.set_splits([], [], [])
            return False
        self._video.set_roi(cfg.roi.x, cfg.roi.y, cfg.roi.width, cfg.roi.height)
        ocr = cfg.ocr.roi if cfg.ocr is not None and cfg.ocr.enabled else None
        self._video.set_ocr_roi(
            None if ocr is None else (ocr.x, ocr.y, ocr.width, ocr.height)
        )
        self._status.set_splits(
            [s.name for s in cfg.splits],
            [s.color for s in cfg.splits],
            [s.threshold for s in cfg.splits],
        )
        return cfg.record is not None

    def _keep_edits(self) -> bool:
        """Before leaving a config with unsaved edits, ask. False = stay."""
        if not self._config_editor.is_modified():
            return True
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self,
            "Unsaved config",
            f"Save changes to {Path(self._config_path).name}?",
            buttons.Save | buttons.Discard | buttons.Cancel,
        )
        if answer == buttons.Save:
            return self._config_editor.save()
        return answer == buttons.Discard

    def _switch_config(self, path: str) -> None:
        path = str(Path(path).absolute())
        if path == self._config_path:
            return
        if not self._keep_edits():
            self._show_picker()
            return
        self._config_path = path
        assert self._worker is not None
        self._worker.last_frame = None
        self._load_config()

    def _on_open(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open config", str(self._configs_dir), "Configs (*.yaml *.yml)"
        )
        if path:
            self._switch_config(path)

    def _on_new(self) -> None:
        name, ok = QInputDialog.getText(self, "New config", "Game name:")
        if not ok or not self._keep_edits():
            return
        try:
            path = new_config(self._configs_dir, name)
        except (OSError, ValueError) as exc:
            _ = QMessageBox.warning(self, "New config", str(exc))
            return
        self._config_path = str(path)
        self._load_config()

    def _on_wizard(self) -> None:
        if not self._keep_edits():
            return
        wizard = SetupWizard(self._configs_dir, self)
        if wizard.exec() and wizard.saved_path is not None:
            self._config_path = str(wizard.saved_path)
            self._load_config()
        wizard.deleteLater()  # it holds every full-size example image

    # --- Slots: Tools (their output is printed, so it lands in the log) ---

    def _run_tool(self, *args: str) -> None:
        _ = self._run_cli(["--config", self._config_path, *args])

    def _on_check(self) -> None:
        self._run_tool("--check")

    def _current_frame(self) -> np.ndarray | None:
        assert self._worker is not None
        if self._worker.last_frame is None:
            self._log.append_error("No frame yet. Press Start and wait for the preview.")
        return self._worker.last_frame

    def _on_probe(self) -> None:
        frame = self._current_frame()
        if frame is None:
            return
        with tempfile.TemporaryDirectory() as directory:
            image = str(Path(directory) / "frame.png")
            if cv2.imwrite(image, frame):
                self._run_tool("--probe", image)

    def _on_snapshot(self) -> None:
        frame = self._current_frame()
        if frame is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save frame", str(Path.home() / "snap.png"), "Images (*.png)"
        )
        if not path:
            return
        saved = cv2.imwrite(path if path.endswith(".png") else path + ".png", frame)
        self._log.append_line(f"Saved {path}" if saved else f"Could not write {path}")

    def _on_detect(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Test images, in order", str(Path.home()), "Images (*.png *.jpg)"
        )
        if not paths:
            return
        try:
            config = load(self._config_path)
        except ConfigError as exc:
            self._log.append_error(f"Failed to load config: {exc}")
            return

        def run_in_sequence(images: list[str]) -> None:
            self._run_tool("--detect", *images)

        dialog = TestImagesDialog(config, paths, run_in_sequence, self)
        _ = dialog.exec()
        dialog.deleteLater()

    def _on_import_names(self) -> None:
        lss, _ = QFileDialog.getOpenFileName(
            self, "LiveSplit splits", str(Path.home()), "LiveSplit splits (*.lss *.xml);;All files (*)"
        )
        if not lss or not self._keep_edits():
            return
        try:
            changes = import_split_names(Path(self._config_path), Path(lss))
        except (OSError, ValueError) as exc:
            _ = QMessageBox.warning(self, "Import split names", str(exc))
            return
        self._log.append_line(f"Imported split names: {changes} changed")
        self._load_config()

    # --- Slots: Pipeline events ---

    def _on_frame(self, image: QImage) -> None:
        """Update video display."""
        self._video.set_frame(image)

    def _on_split_fired(self, split_id: int, name: str) -> None:
        """Handle split event."""
        self._status.highlight_split(split_id)
        self._log.append_split(split_id, name)

    def _on_start_fired(self, name: str) -> None:
        """Handle start event."""
        self._log.append_start(name)

    def _on_pipeline_finished(self) -> None:
        """The worker thread ended (DONE, Stop, end of source, or error)."""
        if not self.statusBar().currentMessage().startswith("Error"):
            self.statusBar().showMessage("Stopped")
        self._toolbar.set_running(False)
        self._pipeline_running = False

    def _on_pipeline_error(self, error: str) -> None:
        """Handle pipeline error."""
        self.statusBar().showMessage(f"Error: {error}")
        self._log.append_error(error)

    # --- Slots: Toolbar actions ---

    def _on_start(self) -> None:
        """Start the pipeline."""
        if self._pipeline_running or not self._keep_edits():
            return
        self._show_recording(self._apply_config())  # also clears last run's marks
        self._pipeline_running = True
        self._toolbar.set_running(True)
        self.statusBar().showMessage("Running")
        assert self._worker is not None
        self._worker.set_params(
            self._config_path,
            self._record_enabled,
            self._livesplit_enabled,
            self._loop_enabled,
        )
        self._worker.start()

    def _on_stop(self) -> None:
        """Ask the run to stop; ``_on_pipeline_finished`` follows."""
        if not self._pipeline_running:
            return
        assert self._worker is not None
        self._worker.request_stop()
        self.statusBar().showMessage("Stopping...")

    def _on_record_toggle(self) -> None:
        """Toggle recording."""
        self._record_enabled = not self._record_enabled
        self._toolbar.set_recording(self._record_enabled)
        status = "enabled" if self._record_enabled else "disabled"
        self._log.append_line(f"Recording: {status}")

    def _on_livesplit_toggle(self) -> None:
        """Toggle LiveSplit."""
        self._livesplit_enabled = not self._livesplit_enabled
        self._toolbar.set_livesplit(self._livesplit_enabled)
        status = "enabled" if self._livesplit_enabled else "disabled"
        self._log.append_line(f"LiveSplit: {status}")

    def _on_loop_toggle(self) -> None:
        """Toggle loop mode."""
        self._loop_enabled = not self._loop_enabled
        self._toolbar.set_loop(self._loop_enabled)
        status = "enabled" if self._loop_enabled else "disabled"
        self._log.append_line(f"Loop: {status}")

    def _on_reload(self) -> None:
        """Re-read the file, dropping unsaved edits only if the user agrees."""
        if self._keep_edits():
            self._load_config()

    def _on_manual_split(self) -> None:
        """Manual split — emit signal to worker thread."""
        assert self._worker is not None
        if not self._livesplit_enabled:
            self._log.append_error("Turn LiveSplit on before you start.")
        self._worker.send_command("split")

    def _on_manual_start(self) -> None:
        """Manual start timer — emit signal to worker thread."""
        assert self._worker is not None
        if not self._livesplit_enabled:
            self._log.append_error("Turn LiveSplit on before you start.")
        self._worker.send_command("start")

    # --- Slots: Config editor events ---

    def _on_config_reloaded(self, path: str) -> None:
        """The editor saved a valid config."""
        self._log.append_line(f"Saved config: {path}")
        if not self._pipeline_running:
            self._show_recording(self._apply_config())

    def _on_config_error(self, error: str) -> None:
        """Handle config error from editor."""
        self._log.append_error(f"Config error: {error}")

    @override
    def closeEvent(self, event: QCloseEvent) -> None:
        """Clean up on window close."""
        if not self._keep_edits():
            event.ignore()
            return
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self._worker.wait()  # includes the recording's .mp4 conversion
        super().closeEvent(event)
