"""Tests for the setup wizard's calibration (no Qt)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from autosplitter.calibrate import (
    Calibration,
    Sample,
    Settings,
    Target,
    calibrate,
    render_config,
    save_config,
)
from autosplitter.config import Color, ConfigError, Roi, load
from autosplitter.detection.color_detector import ColorDetector
from autosplitter.detection.state_machine import (
    SplitEvent,
    StartEvent,
    TransitionDetector,
)

ROI = Roi(0.25, 0.25, 0.5, 0.5)


def solid(rgb: tuple[int, int, int], label: str = "img") -> Sample:
    frame = np.full((40, 40, 3), rgb[::-1], dtype=np.uint8)
    return Sample(label, frame)


def noise(label: str = "noise") -> Sample:
    rng = np.random.default_rng(1)
    return Sample(label, rng.integers(0, 256, (40, 40, 3), dtype=np.uint8))


def run(splits: list[Target], negatives: list[Sample], start: Target | None = None) -> Calibration:
    return calibrate(ROI, 60.0, splits, negatives, start)


def test_splits_on_the_same_transition_share_one_color() -> None:
    result = run(
        [
            Target("a", [solid((0, 0, 0))]),
            Target("b", [solid((255, 255, 255))]),
            Target("c", [solid((4, 4, 4))]),
        ],
        [noise()],
    )
    assert result.problems == ()
    assert [c.name for c in result.colors] == ["black", "white"]
    assert [s.color for s in result.splits] == ["black", "white", "black"]
    assert result.required_frames == 3
    assert all(result.reset_threshold < s.threshold for s in result.splits)


def test_only_the_region_is_measured() -> None:
    frame = noise().frame.copy()
    frame[10:30, 10:30] = (0, 0, 255)  # BGR red
    result = run([Target("a", [Sample("x", frame)])], [noise("other")])
    assert result.colors[0].rgb == (255, 0, 0)


def test_no_dominant_color_is_a_problem() -> None:
    result = run([Target("a", [noise("busy.png")])], [solid((0, 0, 0))])
    assert "no dominant color" in result.problems[0]
    assert "busy.png" in result.problems[0]
    assert result.splits == ()


def test_negative_with_the_same_color_is_a_problem() -> None:
    result = run([Target("a", [solid((0, 0, 0))])], [solid((0, 0, 0), "death.png")])
    assert "death.png" in result.problems[0]


@pytest.mark.parametrize(
    ("splits", "negatives"),
    [
        ([], [noise()]),
        ([Target("a", [solid((0, 0, 0))])], []),
        ([Target("a", [])], [noise()]),
    ],
)
def test_missing_input_is_a_problem(splits: list[Target], negatives: list[Sample]) -> None:
    assert run(splits, negatives).problems


def test_saved_config_splits_on_its_samples(tmp_path: Path) -> None:
    gate = Target("Run Start", [solid((0, 255, 0))])
    result = run(
        [Target('Boss: "one"', [solid((0, 0, 0))]), Target("End", [solid((255, 255, 255))])],
        [noise()],
        gate,
    )
    path = tmp_path / "game.yaml"
    save_config(path, render_config(result, ROI, Settings()))
    cfg = load(path)
    assert [s.name for s in cfg.splits] == ['Boss: "one"', "End"]
    assert cfg.start_transition is not None

    machine = TransitionDetector(cfg)
    events: list[object] = []
    for rgb in [(0, 255, 0), (0, 0, 0), (255, 255, 255)]:
        for frame in [solid(rgb).frame] * 5 + [noise().frame]:
            event = machine.feed_frame(frame)
            if isinstance(event, (StartEvent, SplitEvent)):
                events.append(event.name)
    assert events == ["Run Start", 'Boss: "one"', "End"]


def test_save_never_overwrites_and_validates(tmp_path: Path) -> None:
    result = run([Target("a", [solid((0, 0, 0))])], [noise()])
    path = tmp_path / "game.yaml"
    _ = path.write_text("mine", encoding="utf-8")
    with pytest.raises(FileExistsError):
        save_config(path, render_config(result, ROI, Settings()))
    assert path.read_text(encoding="utf-8") == "mine"
    bad = tmp_path / "bad.yaml"
    with pytest.raises(ConfigError):
        save_config(bad, render_config(result, ROI, Settings(stream_url="nope")))
    assert not bad.exists()


def test_thresholds_survive_stream_noise_and_color_shift() -> None:
    result = run([Target("a", [solid((200, 30, 30))])], [noise()])
    color, split = result.colors[0], result.splits[0]
    detector = ColorDetector(ROI, Color("c", color.rgb, float(color.tolerance)))
    jitter = np.random.default_rng(2).normal(0, 6, (40, 40, 3))
    noisy = np.clip(solid((200, 30, 30)).frame + jitter, 0, 255).astype(np.uint8)
    for frame in (noisy, solid((212, 42, 42)).frame):
        assert detector.detect(frame).ratio >= split.threshold
