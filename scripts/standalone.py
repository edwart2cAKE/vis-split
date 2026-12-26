"""Entry point of the standalone app (built by scripts/build_standalone.sh)."""

from __future__ import annotations

import os
import sys


def run() -> int:
    # PyInstaller points LD_LIBRARY_PATH at its bundled libraries, which can
    # break the system ffmpeg and tesseract that the splitter starts.
    original = os.environ.pop("LD_LIBRARY_PATH_ORIG", None)
    if original is not None:
        os.environ["LD_LIBRARY_PATH"] = original
    else:
        _ = os.environ.pop("LD_LIBRARY_PATH", None)

    from autosplitter.main import main

    return main(sys.argv[1:] or ["--gui"])


if __name__ == "__main__":
    sys.exit(run())
