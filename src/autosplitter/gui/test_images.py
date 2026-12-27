"""Try a config's colors on still images."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..config import Config, Roi
from ..detection.color_detector import ColorDetector, build_detector, roi_bounds
from .image_view import ImageView

_HIGHLIGHT = (255, 0, 255)  # BGR magenta


def highlight_matches(frame: np.ndarray, roi: Roi, config: Config, color: str) -> np.ndarray:
    """A copy of ``frame`` with the ROI pixels matching ``color`` painted."""
    out = frame.copy()
    target = config.color(color)
    height, width = cast("tuple[int, int]", out.shape[:2])
    x1, y1, x2, y2 = roi_bounds(roi, width, height)
    crop = out[y1:y2, x1:x2]
    bgr = np.array(target.rgb[::-1], dtype=np.int16)
    mask = (np.abs(crop.astype(np.int16) - bgr) <= target.tolerance).all(axis=2)
    crop[mask] = _HIGHLIGHT
    return out


class TestImagesDialog(QDialog):
    """Pick an image, see the region, the matching pixels and every color's match."""

    def __init__(
        self,
        config: Config,
        paths: list[str],
        run_in_sequence: Callable[[list[str]], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Test images")
        self.resize(900, 600)
        self._config: Config = config
        self._paths: list[str] = paths
        self._frame: np.ndarray | None = None

        self._list: QListWidget = QListWidget()
        self._list.addItems([Path(p).name for p in paths])
        self._color: QComboBox = QComboBox()
        self._color.addItems(list(config.colors))
        self._view: ImageView = ImageView()
        self._matches: QLabel = QLabel()
        self._matches.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        sequence = QPushButton("Run in sequence (result in the log)")
        _ = sequence.clicked.connect(lambda: run_in_sequence(self._paths))

        left = QVBoxLayout()
        left.addWidget(self._list, stretch=1)
        left.addWidget(sequence)
        right = QVBoxLayout()
        right.addWidget(QLabel("Highlight color"))
        right.addWidget(self._color)
        right.addWidget(self._view, stretch=1)
        right.addWidget(self._matches)
        layout = QHBoxLayout(self)
        layout.addLayout(left, stretch=1)
        layout.addLayout(right, stretch=3)

        _ = self._list.currentRowChanged.connect(self._show)
        _ = self._color.currentTextChanged.connect(self._repaint)
        self._list.setCurrentRow(0)

    def _show(self, row: int) -> None:
        self._frame = cv2.imread(self._paths[row], cv2.IMREAD_COLOR) if row >= 0 else None
        if self._frame is None:
            self._view.set_frame(None)
            self._matches.setText("Cannot read this image.")
            return
        lines = [
            f"{name}: {ColorDetector(self._config.roi, color).detect(self._frame).percent:.2f}%"
            for name, color in self._config.colors.items()
        ]
        gate = self._config.start_transition
        if gate is not None and gate.roi_override is not None:
            percent = build_detector(self._config, gate).detect(self._frame).percent
            lines.append(f"{gate.name} (its own region): {percent:.2f}%")
        self._matches.setText("\n".join(lines))
        self._repaint()

    def _repaint(self) -> None:
        if self._frame is None:
            return
        color = self._color.currentText()
        # The run-start color is watched in its own region, if it has one.
        roi = self._config.roi
        gate = self._config.start_transition
        gate_only = all(split.color != color for split in self._config.splits)
        if gate is not None and gate.roi_override is not None and gate.color == color and gate_only:
            roi = gate.roi_override
        self._view.set_roi(roi)
        self._view.set_frame(highlight_matches(self._frame, roi, self._config, color))
