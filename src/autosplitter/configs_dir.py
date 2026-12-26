"""Where game configs live, and how to make a new one."""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path
from typing import cast


def resource(relative: str) -> Path:
    """A file shipped with the app: the repository, or the standalone bundle."""
    bundle = cast("str | None", getattr(sys, "_MEIPASS", None))
    root = Path(bundle) if bundle is not None else Path(__file__).resolve().parents[2]
    return root / relative


def config_dir() -> Path:
    """``configs/`` in a checkout. The standalone app uses
    ``~/.config/vis-split/configs``, seeded with the shipped configs without
    ever overwriting the user's copies."""
    if getattr(sys, "_MEIPASS", None) is None:
        return resource("configs")
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    target = Path(base) / "vis-split" / "configs"
    target.mkdir(parents=True, exist_ok=True)
    for source in resource("configs").glob("*.yaml"):
        if not (target / source.name).exists():
            _ = shutil.copy(source, target / source.name)
    return target


def list_configs(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.yaml"))


def new_config(directory: Path, name: str) -> Path:
    """Copy the template to ``<name>.yaml``. Raises ValueError on a bad or taken name."""
    stem = name.strip().removesuffix(".yaml")
    if not re.fullmatch(r"[\w][\w .-]*", stem):
        raise ValueError("Use letters, digits, spaces, dots, dashes, or underscores.")
    target = directory / f"{stem}.yaml"
    if target.exists():
        raise ValueError(f"{target.name} already exists.")
    _ = shutil.copy(resource("configs/template.yaml"), target)
    return target
