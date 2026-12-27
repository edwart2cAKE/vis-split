"""Setup-wizard calibration: labelled frames in, a game config out. No Qt."""

from .calibrator import Calibration, ColorResult, Sample, SplitResult, Target, calibrate
from .writer import Settings, render_config, save_config

__all__ = [
    "Calibration",
    "ColorResult",
    "Sample",
    "Settings",
    "SplitResult",
    "Target",
    "calibrate",
    "render_config",
    "save_config",
]
