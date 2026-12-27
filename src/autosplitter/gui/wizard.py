"""Setup wizard: build a game config from example images."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import override

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QWizard,
    QWizardPage,
)

from ..calibrate import (
    Calibration,
    Sample,
    Settings,
    Target,
    calibrate,
    render_config,
    save_config,
)
from ..config import DEFAULT_ROI, ConfigError
from ..split_names import read_split_names
from .image_view import ImageView

_CALIBRATION_HINT = "Margin is the gap between your split images and 'no split' images."
_START = "Run start"
_NEGATIVE = "No split (death, pause, loading...)"


class _SplitsPage(QWizardPage):
    def __init__(self, directory: Path) -> None:
        super().__init__()
        self._directory: Path = directory
        self.setTitle("Splits")
        self.setSubTitle("One split per line, in run order.")
        self.name: QLineEdit = QLineEdit()
        self.names: QPlainTextEdit = QPlainTextEdit()
        self.start: QCheckBox = QCheckBox("Detect the run start (menu to gameplay)")
        self.auto_start: QCheckBox = QCheckBox(
            "Start the LiveSplit timer on it (otherwise start it yourself)"
        )
        self.auto_start.setEnabled(False)
        _ = self.start.toggled.connect(self.auto_start.setEnabled)
        lss = QPushButton("Import from .lss or .xml...")
        _ = lss.clicked.connect(self._import)
        self._error: QLabel = QLabel()
        layout = QFormLayout(self)
        layout.addRow("Game name", self.name)
        layout.addRow("Splits", self.names)
        layout.addRow(lss)
        layout.addRow(self.start)
        layout.addRow(self.auto_start)
        layout.addRow(self._error)
        _ = self.name.textChanged.connect(self.completeChanged)
        _ = self.names.textChanged.connect(self.completeChanged)

    def split_names(self) -> list[str]:
        return [line.strip() for line in self.names.toPlainText().splitlines() if line.strip()]

    def target_path(self) -> Path:
        return self._directory / f"{self.name.text().strip().removesuffix('.yaml')}.yaml"

    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "LiveSplit splits", str(Path.home()), "LiveSplit splits (*.lss *.xml);;All files (*)"
        )
        if not path:
            return
        try:
            names = read_split_names(Path(path))
            self.names.setPlainText(
                "\n".join(name or f"Split {number}" for number, name in enumerate(names, 1))
            )
            self._error.setText("")
        except ValueError as exc:
            self._error.setText(str(exc))

    @override
    def isComplete(self) -> bool:
        stem = self.name.text().strip().removesuffix(".yaml")
        valid = bool(stem) and not set(stem) & set("/\\") and not stem.startswith(".")
        taken = valid and self.target_path().exists()
        self._error.setText(f"{self.target_path().name} already exists." if taken else "")
        return valid and not taken and bool(self.split_names())


class _ImagesPage(QWizardPage):
    def __init__(self, splits: _SplitsPage) -> None:
        super().__init__()
        self._splits: _SplitsPage = splits
        self.setTitle("Example images")
        self.setSubTitle(
            "Screenshots on which each split must fire, and 'no split' images that resemble "
            + "one. Use frames from the preview or recording; timing cannot be checked."
        )
        # Keyed by what the images are for, so editing the split list keeps them.
        self._images: dict[tuple[str, str], list[Sample]] = {}
        self._keys: list[tuple[str, str]] = []
        self._slots: QListWidget = QListWidget()
        self._files: QListWidget = QListWidget()
        self._view: ImageView = ImageView()
        add = QPushButton("Add images...")
        remove = QPushButton("Remove")
        _ = add.clicked.connect(self._add)
        _ = remove.clicked.connect(self._remove)
        _ = self._slots.currentRowChanged.connect(self._show_files)
        _ = self._files.currentRowChanged.connect(self._preview)

        buttons = QHBoxLayout()
        buttons.addWidget(add)
        buttons.addWidget(remove)
        right = QVBoxLayout()
        right.addWidget(self._files, stretch=1)
        right.addLayout(buttons)
        right.addWidget(self._view, stretch=2)
        layout = QHBoxLayout(self)
        layout.addWidget(self._slots, stretch=1)
        layout.addLayout(right, stretch=2)

    @override
    def initializePage(self) -> None:
        keys = [("start", "")] if self._splits.start.isChecked() else []
        names = self._splits.split_names()
        keys += [("split", f"{name}\n{names[:i].count(name)}") for i, name in enumerate(names)]
        self._keys = keys + [("negative", "")]
        self._refresh(0)

    def _label(self, key: tuple[str, str]) -> str:
        text = {"start": _START, "negative": _NEGATIVE}.get(key[0])
        if text is None:
            number = [k for k in self._keys if k[0] == "split"].index(key) + 1
            text = f"{number}. {key[1].rsplit(chr(10), 1)[0]}"
        return f"{text}  [{len(self._images.get(key, []))}]"

    def _refresh(self, row: int) -> None:
        self._slots.clear()
        self._slots.addItems([self._label(k) for k in self._keys])
        self._slots.setCurrentRow(row)
        self.completeChanged.emit()

    def _current(self) -> list[Sample]:
        row = self._slots.currentRow()
        if row < 0:
            return []
        return self._images.setdefault(self._keys[row], [])

    def _show_files(self) -> None:
        self._files.clear()
        self._files.addItems([sample.label for sample in self._current()])
        self._files.setCurrentRow(0)
        self._preview(self._files.currentRow())

    def _preview(self, row: int) -> None:
        images = self._current()
        self._view.set_frame(images[row].frame if 0 <= row < len(images) else None)

    def _add(self) -> None:
        row = self._slots.currentRow()
        if row < 0:
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Images", str(Path.home()), "Images (*.png *.jpg *.jpeg)"
        )
        self.add_images(row, paths)

    def add_images(self, row: int, paths: list[str]) -> None:
        images = self._images.setdefault(self._keys[row], [])
        unreadable: list[str] = []
        for path in paths:
            frame = cv2.imread(path, cv2.IMREAD_COLOR)
            if frame is None:
                unreadable.append(Path(path).name)
            else:
                images.append(Sample(Path(path).name, frame))
        self._refresh(row)
        if unreadable:
            _ = QMessageBox.warning(self, "Images", "Cannot read: " + ", ".join(unreadable))

    def _remove(self) -> None:
        row, file_row = self._slots.currentRow(), self._files.currentRow()
        images = self._current()
        if 0 <= file_row < len(images):
            del images[file_row]
            self._refresh(row)

    def samples(self, key: tuple[str, str]) -> list[Sample]:
        return list(self._images.get(key, []))

    def slot_keys(self) -> list[tuple[str, str]]:
        return self._keys

    @override
    def isComplete(self) -> bool:
        return all(self.samples(k) for k in self._keys)


class _RegionPage(QWizardPage):
    def __init__(self, images: _ImagesPage) -> None:
        super().__init__()
        self._images: _ImagesPage = images
        self.setTitle("Region")
        self.setSubTitle("Drag over the area where the transition color appears.")
        self.view: ImageView = ImageView(editable=True)
        self.view.set_roi(DEFAULT_ROI)
        self._pick: QListWidget = QListWidget()
        self._frames: list[np.ndarray] = []
        _ = self._pick.currentRowChanged.connect(self._show_row)
        layout = QHBoxLayout(self)
        layout.addWidget(self._pick, stretch=1)
        layout.addWidget(self.view, stretch=3)

    def _show_row(self, row: int) -> None:
        self.view.set_frame(self._frames[row] if 0 <= row < len(self._frames) else None)

    @override
    def initializePage(self) -> None:
        samples = [s for k in self._images.slot_keys() for s in self._images.samples(k)]
        self._frames = [s.frame for s in samples]
        self._pick.clear()
        self._pick.addItems([s.label for s in samples])
        self._pick.setCurrentRow(0)


class _CalibratePage(QWizardPage):
    def __init__(
        self,
        splits: _SplitsPage,
        images: _ImagesPage,
        region: _RegionPage,
        fps: Callable[[], float],
    ) -> None:
        super().__init__()
        self._splits: _SplitsPage = splits
        self._images: _ImagesPage = images
        self._region: _RegionPage = region
        self._fps: Callable[[], float] = fps
        self.result: Calibration | None = None
        self.setTitle("Calibration")
        self._table: QTableWidget = QTableWidget(0, 5)
        self._table.setHorizontalHeaderLabels(["Split", "Color", "Tolerance", "Threshold", "Margin"])
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._problems: QLabel = QLabel()
        self._problems.setWordWrap(True)
        self._problems.setStyleSheet("color: #ef4444; font-weight: bold;")
        layout = QVBoxLayout(self)
        layout.addWidget(self._table)
        layout.addWidget(self._problems)

    @override
    def initializePage(self) -> None:
        self.setSubTitle(_CALIBRATION_HINT)  # drop an old save error
        start: Target | None = None
        targets: list[Target] = []
        keys = self._images.slot_keys()
        names = iter(self._splits.split_names())
        for key in keys:
            if key[0] == "start":
                start = Target("Run Start", self._images.samples(key))
            elif key[0] == "split":
                targets.append(Target(next(names), self._images.samples(key)))
        roi = self._region.view.roi or DEFAULT_ROI
        negatives = self._images.samples(("negative", ""))
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            result = calibrate(roi, self._fps(), targets, negatives, start)
        finally:
            QApplication.restoreOverrideCursor()
        self.result = result
        self._problems.setText("\n".join(result.problems))

        colors = {c.name: c for c in result.colors}
        rows = ([result.start] if result.start else []) + list(result.splits)
        self._table.setRowCount(len(rows))
        for row, split in enumerate(rows):
            color = colors[split.color]
            cells = [
                split.name,
                f"{color.name} {color.rgb}",
                str(color.tolerance),
                f"{split.threshold:.3f}",
                f"{color.margin * 100:.0f}%",
            ]
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if column == 1:
                    item.setBackground(QColor(*color.rgb))
                    dark = sum(color.rgb) < 384
                    item.setForeground(QColor("#ffffff" if dark else "#000000"))
                self._table.setItem(row, column, item)
        self.completeChanged.emit()

    @override
    def isComplete(self) -> bool:
        return self.result is not None and not self.result.problems


class _SettingsPage(QWizardPage):
    def __init__(self) -> None:
        super().__init__()
        self.setTitle("Capture and LiveSplit")
        self.setSubTitle("Size and frame rate must match the OBS sidecar output.")
        defaults = Settings()
        self._url: QLineEdit = QLineEdit(defaults.stream_url)
        self._width: QSpinBox = self._spin(16, 7680, defaults.width)
        self._height: QSpinBox = self._spin(16, 4320, defaults.height)
        self.fps: QDoubleSpinBox = QDoubleSpinBox()
        self.fps.setRange(1.0, 480.0)
        self.fps.setValue(defaults.fps)
        self._host: QLineEdit = QLineEdit(defaults.host)
        self._port: QSpinBox = self._spin(1, 65535, defaults.port)
        self._follow: QCheckBox = QCheckBox("Follow the LiveSplit timer (undo, skip, reset)")
        layout = QFormLayout(self)
        layout.addRow("Stream URL", self._url)
        layout.addRow("Width", self._width)
        layout.addRow("Height", self._height)
        layout.addRow("Frame rate", self.fps)
        layout.addRow("LiveSplit host", self._host)
        layout.addRow("LiveSplit port", self._port)
        layout.addRow(self._follow)

    @staticmethod
    def _spin(low: int, high: int, value: int) -> QSpinBox:
        box = QSpinBox()
        box.setRange(low, high)
        box.setValue(value)
        return box

    def settings(self) -> Settings:
        return Settings(
            fps=self.fps.value(),
            stream_url=self._url.text().strip(),
            width=self._width.value(),
            height=self._height.value(),
            host=self._host.text().strip(),
            port=self._port.value(),
            follow_timer=self._follow.isChecked(),
        )


class SetupWizard(QWizard):
    """After ``exec()`` accepts, ``saved_path`` is the new config."""

    def __init__(self, directory: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Setup wizard")
        self.resize(900, 620)
        self.saved_path: Path | None = None
        self.splits_page: _SplitsPage = _SplitsPage(directory)
        self.images_page: _ImagesPage = _ImagesPage(self.splits_page)
        self.region_page: _RegionPage = _RegionPage(self.images_page)
        # Settings come before calibration: required_frames depends on fps.
        self.settings_page: _SettingsPage = _SettingsPage()
        self.calibrate_page: _CalibratePage = _CalibratePage(
            self.splits_page, self.images_page, self.region_page, self.settings_page.fps.value
        )
        for page in (
            self.splits_page,
            self.images_page,
            self.region_page,
            self.settings_page,
            self.calibrate_page,
        ):
            _ = self.addPage(page)

    def _save(self) -> None:
        result = self.calibrate_page.result
        assert result is not None
        roi = self.region_page.view.roi or DEFAULT_ROI
        settings = replace(
            self.settings_page.settings(),
            auto_start_timer=self.splits_page.auto_start.isChecked(),
        )
        text = render_config(result, roi, settings)
        path = self.splits_page.target_path()
        save_config(path, text)
        self.saved_path = path
        # A new folder each time: never mix with or overwrite older images.
        directory, number = path.with_suffix(".samples"), 2
        while directory.exists():
            directory, number = path.with_suffix(f".samples-{number}"), number + 1
        self._save_samples(directory)

    def _save_samples(self, directory: Path) -> None:
        """Keep the example images beside the config, for re-testing."""
        split = 0
        for key in self.images_page.slot_keys():
            split += key[0] == "split"
            folder = directory / (f"split{split:02d}" if key[0] == "split" else key[0])
            folder.mkdir(parents=True)
            for index, sample in enumerate(self.images_page.samples(key)):
                encoded, data = cv2.imencode(".png", sample.frame)
                if not encoded:
                    raise OSError(f"cannot encode {sample.label}")
                _ = (folder / f"{index:02d}.png").write_bytes(data.tobytes())

    @override
    def accept(self) -> None:
        try:
            self._save()
        except (ConfigError, OSError) as exc:
            if self.saved_path is None:
                self.calibrate_page.setSubTitle(f"Could not save: {exc}")
                return
            print(f"WARN: config saved, but not its example images: {exc}")
        super().accept()
