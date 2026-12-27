"""Derive colors, tolerances and thresholds from labelled frames.

A pixel matches as in the live ``ColorDetector``: every channel within the
tolerance. One histogram of per-pixel distances then gives the match ratio at
every tolerance at once.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np

from autosplitter.config import Roi
from autosplitter.detection.color_detector import roi_bounds

_TOLERANCES = range(10, 62, 2)
# Screenshots are cleaner than the stream (encoder noise, color range), so take
# the passing tolerance nearest this, not the tightest one that works.
_PREFERRED_TOLERANCE = 24
# How far below the weakest positive a threshold may sit, and reset below that.
_HEADROOM = 0.10
# A frame needs at least this share of the region near one color.
_MIN_DOMINANCE = 0.5
# Required gap between the weakest positive and the strongest negative.
_MIN_MARGIN = 0.10


@dataclass(frozen=True)
class Sample:
    """One labelled BGR frame; ``label`` is only used in messages."""

    label: str
    frame: np.ndarray


@dataclass(frozen=True)
class Target:
    """A split (or the run start) and the frames on which it must fire."""

    name: str
    samples: Sequence[Sample]


@dataclass(frozen=True)
class ColorResult:
    name: str
    rgb: tuple[int, int, int]
    tolerance: int
    # Weakest positive ratio minus strongest negative ratio.
    margin: float


@dataclass(frozen=True)
class SplitResult:
    name: str
    color: str
    threshold: float


@dataclass(frozen=True)
class Calibration:
    """``problems`` is non-empty when no config should be written."""

    colors: tuple[ColorResult, ...]
    splits: tuple[SplitResult, ...]
    start: SplitResult | None
    required_frames: int
    reset_threshold: float
    problems: tuple[str, ...]


@dataclass(frozen=True)
class _Fit:
    """A color shared by the targets in ``members``."""

    members: tuple[int, ...]
    rgb: tuple[int, int, int]
    tolerance: int
    positives: tuple[float, ...]  # weakest ratio of each member
    negative: float  # strongest ratio over the negatives

    @property
    def margin(self) -> float:
        return min(self.positives) - self.negative


def _crop(roi: Roi, frame: np.ndarray) -> np.ndarray:
    height, width = cast("tuple[int, int]", frame.shape[:2])
    x1, y1, x2, y2 = roi_bounds(roi, width, height)
    return frame[y1:y2, x1:x2, :3]


def _median_rgb(roi: Roi, samples: Sequence[Sample]) -> tuple[int, int, int]:
    pixels = np.concatenate([_crop(roi, s.frame).reshape(-1, 3) for s in samples])
    b, g, r = cast("list[float]", np.median(pixels, axis=0).tolist())
    return round(r), round(g), round(b)


def _ratios(roi: Roi, rgb: tuple[int, int, int], sample: Sample) -> list[float]:
    """Share of the region within each tolerance 0..255 of ``rgb``."""
    crop = _crop(roi, sample.frame)
    difference = cv2.absdiff(crop, np.full_like(crop, rgb[::-1]))
    distance = cast("np.ndarray", np.max(difference, axis=2))
    counts = np.bincount(distance.ravel(), minlength=256)
    return cast("list[float]", (np.cumsum(counts) / max(distance.size, 1)).tolist())


def _fit(
    roi: Roi,
    targets: Sequence[Target],
    members: tuple[int, ...],
    negatives: Sequence[Sample],
) -> _Fit | str:
    """Best color for ``members``, or why there is none."""
    rgb = _median_rgb(roi, [s for i in members for s in targets[i].samples])
    positive = [[(_ratios(roi, rgb, s), s.label) for s in targets[i].samples] for i in members]
    negative = [(_ratios(roi, rgb, s), s.label) for s in negatives]
    fits: list[_Fit] = []
    weakest = closest = ""
    dominance = -1.0
    for tolerance in _TOLERANCES:
        per_member = [min((r[tolerance], label) for r, label in group) for group in positive]
        lowest, low_label = min(per_member)
        highest, high_label = max((r[tolerance], label) for r, label in negative)
        fit = _Fit(members, rgb, tolerance, tuple(p for p, _ in per_member), highest)
        if lowest > dominance:
            dominance, weakest, closest = lowest, low_label, high_label
        if lowest >= _MIN_DOMINANCE and fit.margin >= _MIN_MARGIN:
            fits.append(fit)
    names = ", ".join(targets[i].name for i in members)
    if not fits:
        if dominance < _MIN_DOMINANCE:
            return (
                f"{names}: no dominant color in the region ({weakest}). "
                + "Choose another image or region."
            )
        return (
            f"{names}: the color also shows up in the 'no split' image {closest}. "
            + "Choose another region."
        )
    best = max(f.margin for f in fits)
    good = [f for f in fits if f.margin >= best - 0.01]
    return min(good, key=lambda f: abs(f.tolerance - _PREFERRED_TOLERANCE))


def _overlap(a: _Fit, b: _Fit) -> bool:
    return all(abs(x - y) <= a.tolerance + b.tolerance for x, y in zip(a.rgb, b.rgb))


def _merge(
    roi: Roi, targets: Sequence[Target], fits: list[_Fit], negatives: Sequence[Sample]
) -> list[_Fit]:
    """Join colors whose tolerance ranges overlap, when one color still works."""
    merged = True
    while merged:
        merged = False
        for i in range(len(fits)):
            for j in range(i + 1, len(fits)):
                if not _overlap(fits[i], fits[j]):
                    continue
                members = tuple(sorted(fits[i].members + fits[j].members))
                joined = _fit(roi, targets, members, negatives)
                weaker = min(fits[i].margin, fits[j].margin)
                if isinstance(joined, _Fit) and joined.margin >= weaker - _HEADROOM:
                    fits[i] = joined
                    del fits[j]
                    merged = True
                    break
            if merged:
                break
    return fits


def _color_name(rgb: tuple[int, int, int], taken: set[str]) -> str:
    named = {
        "black": (0, 0, 0),
        "white": (255, 255, 255),
        "gray": (128, 128, 128),
        "red": (255, 0, 0),
        "green": (0, 255, 0),
        "blue": (0, 0, 255),
        "yellow": (255, 255, 0),
        "cyan": (0, 255, 255),
        "magenta": (255, 0, 255),
        "orange": (255, 128, 0),
    }
    base = min(named, key=lambda n: sum((a - b) ** 2 for a, b in zip(named[n], rgb)))
    name, number = base, 2
    while name in taken:
        name, number = f"{base}_{number}", number + 1
    return name


def _floor3(value: float) -> float:
    return math.floor(value * 1000) / 1000


def calibrate(
    roi: Roi,
    fps: float,
    splits: Sequence[Target],
    negatives: Sequence[Sample],
    start: Target | None = None,
) -> Calibration:
    """Calibrate every split against its own frames and the shared negatives."""
    targets = ([start] if start is not None else []) + list(splits)
    required = max(1, round(fps / 20))
    problems: list[str] = []
    if not splits:
        problems.append("Add at least one split.")
    if not negatives:
        problems.append("Add at least one 'no split' image.")
    problems += [f"{t.name}: add at least one image." for t in targets if not t.samples]
    if problems:
        return Calibration((), (), None, required, 0.0, tuple(problems))

    fits: list[_Fit] = []
    for index in range(len(targets)):
        fit = _fit(roi, targets, (index,), negatives)
        if isinstance(fit, str):
            problems.append(fit)
        else:
            fits.append(fit)
    if problems:
        return Calibration((), (), None, required, 0.0, tuple(problems))
    fits = _merge(roi, targets, fits, negatives)

    colors: list[ColorResult] = []
    results: dict[int, SplitResult] = {}
    for fit in fits:
        name = _color_name(fit.rgb, {c.name for c in colors})
        colors.append(ColorResult(name, fit.rgb, fit.tolerance, fit.margin))
        for index, positive in zip(fit.members, fit.positives):
            threshold = _floor3(positive - min(_HEADROOM, (positive - fit.negative) / 2))
            results[index] = SplitResult(targets[index].name, name, threshold)

    # One global value: below every threshold, yet above what ordinary frames
    # reach, or the machine would never re-arm.
    lowest = min(r.threshold for r in results.values())
    highest_negative = max(f.negative for f in fits)
    reset = min(0.80, lowest - _HEADROOM)
    if reset <= highest_negative:
        reset = (highest_negative + lowest) / 2
    reset = _floor3(reset)
    if not highest_negative < reset < lowest:
        problems.append(
            "No reset threshold fits: a 'no split' image matches one color more than "
            + "another split's threshold. Choose another region."
        )

    ordered = [results[i] for i in range(len(targets))]
    gate = ordered.pop(0) if start is not None else None
    return Calibration(
        tuple(colors), tuple(ordered), gate, required, reset, tuple(problems)
    )
