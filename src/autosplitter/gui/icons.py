"""Small flat icons drawn at runtime, so the GUI needs no image files or icon theme."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF

GREEN = "#96db59"
RED = "#e5534b"
BLUE = "#4ea8de"
YELLOW = "#e8c547"
GREY = "#d0d0d0"


def make_icon(kind: str) -> QIcon:
    """Return the icon named ``kind`` (32x32, transparent background)."""
    pixmap = QPixmap(32, 32)
    pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)

    def fill(color: str) -> None:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color))

    def stroke(color: str) -> None:
        p.setPen(QPen(QColor(color), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)

    def triangle(x: float, width: float) -> None:
        p.drawPolygon(QPolygonF([QPointF(x, 6), QPointF(x + width, 16), QPointF(x, 26)]))

    if kind == "start":
        fill(GREEN)
        triangle(8, 19)
    elif kind == "stop":
        fill(RED)
        p.drawRoundedRect(QRectF(7, 7, 18, 18), 3, 3)
    elif kind == "record":
        fill(RED)
        p.drawEllipse(QRectF(6, 6, 20, 20))
    elif kind == "split":
        fill(BLUE)
        triangle(6, 15)
        p.drawRoundedRect(QRectF(22, 6, 5, 20), 1, 1)
    elif kind == "timer":
        stroke(YELLOW)
        p.drawEllipse(QRectF(5, 5, 22, 22))
        p.drawLine(QPointF(16, 16), QPointF(16, 10))
        p.drawLine(QPointF(16, 16), QPointF(21, 16))
    elif kind == "new":
        stroke(GREEN)
        p.drawLine(QPointF(16, 7), QPointF(16, 25))
        p.drawLine(QPointF(7, 16), QPointF(25, 16))
    elif kind == "open":
        fill(YELLOW)
        p.drawRoundedRect(QRectF(4, 8, 11, 6), 2, 2)
        p.drawRoundedRect(QRectF(4, 11, 24, 16), 2, 2)
    elif kind == "tools":
        stroke(GREY)
        for y, x in ((8, 20), (16, 10), (24, 18)):
            p.drawLine(QPointF(5, y), QPointF(27, y))
            p.drawEllipse(QRectF(x - 2, y - 2, 4, 4))
    elif kind == "livesplit":
        fill(GREEN)
        for x, y, height in ((5, 17, 10), (13, 11, 16), (21, 5, 22)):
            p.drawRoundedRect(QRectF(x, y, 6, height), 1, 1)
    elif kind in ("loop", "reload"):
        stroke(BLUE if kind == "loop" else GREY)
        p.drawArc(QRectF(6, 6, 20, 20), 60 * 16, 290 * 16)
        fill(BLUE if kind == "loop" else GREY)
        p.drawPolygon(QPolygonF([QPointF(19, 2), QPointF(29, 7), QPointF(19, 13)]))
    p.end()
    return QIcon(pixmap)
