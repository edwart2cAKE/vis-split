"""Turn a calibration into a validated config file."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml

from autosplitter.config import Roi, load

from .calibrator import Calibration


@dataclass(frozen=True)
class Settings:
    fps: float = 60.0
    stream_url: str = "udp://127.0.0.1:9733?pkt_size=1316"
    width: int = 1920
    height: int = 1080
    host: str = "127.0.0.1"
    port: int = 16834
    follow_timer: bool = False
    # Only used with a run start.
    auto_start_timer: bool = False


def render_config(result: Calibration, roi: Roi, settings: Settings) -> str:
    """YAML text for a calibration without problems."""
    if result.problems:
        raise ValueError("; ".join(result.problems))
    data: dict[str, object] = {
        "capture": {
            "fps": settings.fps,
            "stream_url": settings.stream_url,
            "width": settings.width,
            "height": settings.height,
        },
        "roi": {"x": roi.x, "y": roi.y, "width": roi.width, "height": roi.height},
        "detection": {
            "required_frames": result.required_frames,
            "reset_threshold": result.reset_threshold,
        },
        "colors": {
            c.name: {"rgb": list(c.rgb), "tolerance": c.tolerance} for c in result.colors
        },
    }
    if result.start is not None:
        data["start_transition"] = {
            "name": result.start.name,
            "color": result.start.color,
            "threshold": result.start.threshold,
            "auto_start_timer": settings.auto_start_timer,
        }
    data["splits"] = [
        {"id": number, "name": s.name, "color": s.color, "threshold": s.threshold}
        for number, s in enumerate(result.splits, start=1)
    ]
    data["livesplit"] = {
        "host": settings.host,
        "port": settings.port,
        "follow_timer": settings.follow_timer,
    }
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    return "# Written by the vis-split setup wizard.\n" + text


def save_config(path: Path, text: str) -> None:
    """Validate with ``config.load`` and create ``path``; never overwrites.

    Raises ConfigError for invalid settings, FileExistsError if it exists.
    """
    with tempfile.TemporaryDirectory() as directory:
        candidate = Path(directory) / path.name
        _ = candidate.write_text(text, encoding="utf-8")
        _ = load(candidate)
    with path.open("x", encoding="utf-8") as handle:
        _ = handle.write(text)
