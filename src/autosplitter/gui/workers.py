"""Pipeline worker: runs the same live loop as the command line on a thread."""

from __future__ import annotations

import queue
import time
from pathlib import Path
from typing import cast, override

import cv2
import numpy as np
from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtGui import QImage

from ..config import ConfigError, load
from ..detection import SplitEvent, StartEvent, TransitionDetector
from ..live_hooks import RunLive
from ..record import resolve_path


class PipelineWorker(QThread):
    """``set_params`` then ``start``. Implements ``LiveHooks`` for ``run_live``."""

    frame_ready: Signal = Signal(QImage)            # throttled, for video display
    state_changed: Signal = Signal(str)             # machine.state.name
    split_fired: Signal = Signal(int, str)          # split_id, split_name
    start_fired: Signal = Signal(str)               # start name
    match_ratio_updated: Signal = Signal(float)     # 0.0-1.0
    fps_updated: Signal = Signal(float)             # rolling fps
    split_index_updated: Signal = Signal(int, int)  # current_index, total
    ls_connection_changed: Signal = Signal(bool)    # connected
    ls_status_updated: Signal = Signal(str, str)    # phase, split_name
    ocr_text_updated: Signal = Signal(str)          # latest OCR text
    recording_changed: Signal = Signal(bool, str)   # is_recording, path
    pipeline_error: Signal = Signal(str)            # fatal error message

    def __init__(self, run_live: RunLive, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._run_live: RunLive = run_live
        self._config_path: str = ""
        self._record: bool = False
        self._livesplit: bool = False
        self._loop: bool = False
        self._stop: bool = False
        self._commands: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._total: int = 0
        self._last_emit: float = 0.0
        self.last_frame: np.ndarray | None = None

    def set_params(self, config_path: str, record: bool, livesplit: bool, loop: bool) -> None:
        """Store run options. Call before start()."""
        self._config_path = config_path
        self._record = record
        self._livesplit = livesplit
        self._loop = loop
        self._stop = False
        self._commands = queue.SimpleQueue()
        self.last_frame = None

    def request_stop(self) -> None:
        self._stop = True

    def send_command(self, command: str) -> None:
        """Queue a manual ``"split"`` or ``"start"`` for the loop thread."""
        self._commands.put(command)

    @override
    def run(self) -> None:
        try:
            cfg = load(self._config_path)
            record_path: str | None = None
            if self._record and cfg.record is not None:
                record_path = resolve_path(cfg.record.path_template, self._config_path)
                self.recording_changed.emit(True, record_path)
            self._total = len(cfg.splits)
            code = self._run_live(
                cfg,
                None,
                None,
                None,
                None,
                None,
                livesplit_enabled=self._livesplit,
                loop_enabled=self._loop,
                record_path=record_path,
                record_cfg=cfg.record if record_path is not None else None,
                config_path=Path(self._config_path),
                hooks=self,
            )
            if code != 0:
                self.pipeline_error.emit("The run failed; see the log")
        except ConfigError as exc:
            self.pipeline_error.emit(f"Config error: {exc}")
        except Exception as exc:  # noqa: BLE001 - a thread would otherwise die silently
            self.pipeline_error.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self.recording_changed.emit(False, "")

    # --- LiveHooks (called on this thread) ---

    def stop_requested(self) -> bool:
        return self._stop

    def take_commands(self) -> tuple[str, ...]:
        commands: list[str] = []
        while not self._commands.empty():
            commands.append(self._commands.get())
        return tuple(commands)

    def on_frame(
        self,
        frame: np.ndarray,
        machine: TransitionDetector,
        ratio: float,
        fps: float,
        event: SplitEvent | StartEvent | None,
        ls_connected: bool,
        ls_phase: str | None,
        ls_name: str | None,
    ) -> None:
        if isinstance(event, SplitEvent):
            self.split_fired.emit(event.split_id, event.name)
        elif event is not None:
            self.start_fired.emit(event.name)

        now = time.monotonic()
        if event is None and now - self._last_emit < 0.1:
            return
        self._last_emit = now
        self.last_frame = frame.copy()
        rgb = cast(np.ndarray, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        height, width = cast(tuple[int, int], rgb.shape[:2])
        image = QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888)
        self.frame_ready.emit(image.copy())
        self.state_changed.emit(machine.state.name)
        self.match_ratio_updated.emit(ratio)
        self.fps_updated.emit(fps)
        self.split_index_updated.emit(machine.current_split_index, self._total)
        if self._livesplit:
            self.ls_connection_changed.emit(ls_connected)
            self.ls_status_updated.emit(ls_phase or "Unknown", ls_name or "-")
        if machine.ocr_text:
            self.ocr_text_updated.emit(machine.ocr_text)
