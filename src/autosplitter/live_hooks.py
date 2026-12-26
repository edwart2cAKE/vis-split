"""How a front end (the GUI) watches and controls the live loop."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from .detection import SplitEvent, StartEvent, TransitionDetector

RunLive = Callable[..., int]  # main._run_live
RunCli = Callable[[list[str]], int]  # main.main


class LiveHooks(Protocol):
    def stop_requested(self) -> bool:
        """Polled once per loop pass; True ends the run."""
        ...

    def take_commands(self) -> tuple[str, ...]:
        """Manual ``"split"`` / ``"start"`` requests made since the last call."""
        ...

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
        """Called for every frame. ``frame`` is reused: copy it to keep it."""
        ...
