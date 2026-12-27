"""Run ``scripts/sync_split_names.py`` from inside the app."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import cast

from .configs_dir import resource


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "sync_split_names", resource("scripts/sync_split_names.py")
    )
    if spec is None or spec.loader is None:
        raise ValueError("sync_split_names.py is missing")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def read_split_names(lss: Path) -> list[str]:
    """Segment names in a ``.lss`` file. Raises ValueError with the script's message."""
    read = cast("Callable[[Path], list[str]]", _script().read_lss_names)
    try:
        return read(lss)
    except SystemExit as exc:
        raise ValueError(str(exc)) from exc


def import_split_names(config: Path, lss: Path) -> int:
    """Copy ``.lss`` segment names into ``config``. Returns how many changed.

    Raises ValueError with the script's message (e.g. split counts differ)."""
    script = _script()
    read = cast("Callable[[Path], list[str]]", script.read_lss_names)
    update = cast(
        "Callable[[str, list[str]], tuple[str, list[tuple[str, str]]]]",
        script.update_config_text,
    )
    try:
        text, changes = update(config.read_text(encoding="utf-8"), read(lss))
    except SystemExit as exc:  # how the script reports bad input
        raise ValueError(str(exc)) from exc
    changed = sum(old != new for old, new in changes)
    if changed:
        _ = config.write_text(text, encoding="utf-8")
    return changed
