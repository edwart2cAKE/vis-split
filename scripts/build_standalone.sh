#!/usr/bin/env bash
# Build dist/vis-split/: the app with its own Python and libraries.
# ffmpeg (and tesseract, for OCR) must still be installed on the system.
set -euo pipefail
cd "$(dirname "$0")/.."

uv run --extra gui --with pyinstaller pyinstaller \
  --noconfirm --clean --name vis-split --paths src \
  --specpath build \
  --add-data "$PWD/configs/*.yaml:configs" \
  --add-data "$PWD/scripts/sync_split_names.py:scripts" \
  --add-data "$PWD/src/autosplitter/gui/app_icon.svg:autosplitter/gui" \
  --hidden-import xml.etree.ElementTree \
  scripts/standalone.py

echo "Built dist/vis-split/vis-split"
echo "Add it to your app menu: uv run python scripts/install_desktop.py --standalone"
