"""Still-image preview: ROI outline, matching pixels, and drag-to-select."""

from __future__ import annotations

from typing import cast, override

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from ..config import Roi


def to_qimage(frame: np.ndarray) -> QImage:
    """Copy a BGR frame into an RGB QImage."""
    rgb = np.ascontiguousarray(frame[:, :, 2::-1])
    height, width = cast("tuple[int, int]", rgb.shape[:2])
    return QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()


class ImageView(QWidget):
    """Shows one image with an ROI. With ``editable``, drag to draw a new one."""

    roi_changed: Signal = Signal()

    def __init__(self, editable: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._editable: bool = editable
        self._image: QImage | None = None
        self._origin: QPoint | None = None
        self.roi: Roi | None = None
        self.setMinimumSize(360, 220)

    def set_frame(self, frame: np.ndarray | None) -> None:
        self._image = None if frame is None else to_qimage(frame)
        self.update()

    def set_roi(self, roi: Roi | None) -> None:
        self.roi = roi
        self.update()

    def _target(self) -> QRect:
        """Where the image is drawn: scaled to fit, centered."""
        assert self._image is not None
        size = self._image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRect(
            (self.width() - size.width()) // 2,
            (self.height() - size.height()) // 2,
            size.width(),
            size.height(),
        )

    @override
    def paintEvent(self, event: QPaintEvent) -> None:
        if self._image is None:
            return
        painter = QPainter(self)
        area = self._target()
        painter.drawImage(area, self._image)
        if self.roi is not None:
            painter.setPen(QPen(QColor(0, 255, 0), 2))
            painter.drawRect(
                round(area.x() + self.roi.x * area.width()),
                round(area.y() + self.roi.y * area.height()),
                round(self.roi.width * area.width()),
                round(self.roi.height * area.height()),
            )
        _ = painter.end()

    def _drag_to(self, point: QPoint) -> None:
        if self._origin is None or self._image is None:
            return
        area = self._target()
        if area.width() == 0 or area.height() == 0:
            return
        xs = sorted(
            min(max((p.x() - area.x()) / area.width(), 0.0), 1.0) for p in (self._origin, point)
        )
        ys = sorted(
            min(max((p.y() - area.y()) / area.height(), 0.0), 1.0) for p in (self._origin, point)
        )
        x, y = round(xs[0], 4), round(ys[0], 4)
        width, height = round(xs[1] - x, 4), round(ys[1] - y, 4)
        if width > 0 and height > 0:
            self.set_roi(Roi(x, y, width, height))
            self.roi_changed.emit()

    @override
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._editable:
            self._origin = event.position().toPoint()

    @override
    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._drag_to(event.position().toPoint())

    @override
    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_to(event.position().toPoint())
        self._origin = None
