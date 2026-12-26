"""Add the GUI to the app menu, so the desktop can show its taskbar icon.

Wayland takes a window's icon from the .desktop file named after the app ID
(``vis-split``). Run again if you move the repository:

    uv run python scripts/install_desktop.py                # runs from this folder
    uv run python scripts/install_desktop.py --standalone   # runs dist/vis-split
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    uv = shutil.which("uv") or "uv"
    command = f'"{uv}" run --directory "{REPO}" --extra gui python -m autosplitter.main --gui'
    if "--standalone" in sys.argv[1:]:
        binary = REPO / "dist/vis-split/vis-split"
        if not binary.is_file():
            sys.exit("Build it first: scripts/build_standalone.sh")
        command = f'"{binary}"'
    data_home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local/share")
    target = Path(data_home) / "applications" / "vis-split.desktop"
    target.parent.mkdir(parents=True, exist_ok=True)
    _ = target.write_text(
        "[Desktop Entry]\n"
        + "Type=Application\n"
        + "Name=vis-split\n"
        + "Comment=Visual autosplitter\n"
        + f"Exec={command}\n"
        + f"Icon={REPO / 'src/autosplitter/gui/app_icon.svg'}\n"
        + "Categories=Utility;\n"
        + "StartupWMClass=vis-split\n"
    )
    print(f"Installed {target}")


if __name__ == "__main__":
    main()
