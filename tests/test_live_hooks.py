"""The GUI drives the CLI's live loop through hooks."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from autosplitter import configs_dir
from autosplitter.config import load
from autosplitter.detection import SplitEvent, StartEvent, TransitionDetector
from autosplitter.gui.log_stream import LogStream
from autosplitter.main import _run_live  # pyright: ignore[reportPrivateUsage]

ROOT = Path(__file__).parent.parent
TS_FIXTURE = str(ROOT / "tests" / "fixtures" / "testsrc_64x64.ts")


class Hooks:
    def __init__(self, stop_after: int | None = None) -> None:
        self.frames: int = 0
        self.stop_after: int | None = stop_after

    def stop_requested(self) -> bool:
        return self.stop_after is not None and self.frames >= self.stop_after

    def take_commands(self) -> tuple[str, ...]:
        return ()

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
        _ = (frame, machine, ratio, fps, event, ls_connected, ls_phase, ls_name)
        self.frames += 1


def run(hooks: Hooks) -> int:
    cfg = load(str(ROOT / "configs" / "test-white.yaml"))
    return _run_live(cfg, TS_FIXTURE, None, 64, 64, None, hooks=hooks)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_hooks_see_every_frame() -> None:
    hooks = Hooks()
    assert run(hooks) == 0
    assert hooks.frames == 30


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_stop_request_ends_the_run() -> None:
    hooks = Hooks(stop_after=5)
    assert run(hooks) == 0
    assert hooks.frames == 5


def test_log_stream_forwards_lines_and_drops_status_redraws() -> None:
    lines: list[str] = []
    stream = LogStream(lines.append)
    print("\r#1  60 fps", end="", file=stream)
    print("\nSPLIT fired", file=stream)
    print("part", end="", file=stream)
    print("ial", file=stream)
    assert lines == ["SPLIT fired", "partial"]


def test_new_config_copies_template_and_refuses_bad_names(tmp_path: Path) -> None:
    path = configs_dir.new_config(tmp_path, "My Game")
    assert load(str(path)).splits
    assert configs_dir.list_configs(tmp_path) == [path]
    for bad in ("My Game", "../x", "", ".hidden"):
        with pytest.raises(ValueError):
            _ = configs_dir.new_config(tmp_path, bad)


def test_standalone_config_dir_seeds_without_overwriting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys._MEIPASS", str(ROOT), raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    target = configs_dir.config_dir()
    assert target == tmp_path / "vis-split" / "configs"
    _ = (target / "template.yaml").write_text("mine")
    _ = configs_dir.config_dir()
    assert (target / "template.yaml").read_text() == "mine"
    assert (target / "mr_rich.yaml").is_file()
