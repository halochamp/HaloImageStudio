#!/bin/bash
# install.sh — get HaloImageStudio ready on an Apple Silicon Mac.
#
#   ./install.sh                  make .venv with the Python packages (about 1 GB) and list the models
#   ./install.sh ID [ID ...]      ... and download models here in the Terminal: qwen-image, qwen-image-quick, qwen-image-edit, sam
#
# The easy way to get models is the "โมเดล" button of the page: download, stop, delete. The same from the command line:
#   python3 imagestudio.py models          (then: models download|cancel|delete ID)
# Models go to ~/Models/ImageStudio (change ~/Models with HALO_MODELS_DIR); a download goes on where it stopped, and every big file is checked.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
case "${1:-}" in -h|--help) sed -n '2,9p' install.sh; exit 0 ;; -*) echo "unknown option: $1  (try --help)"; exit 2 ;; esac

echo "=== checking the system ==="
[ "$(uname -s)" = "Darwin" ] || { echo "[error] macOS only."; exit 1; }
[ "$(uname -m)" = "arm64" ] || { echo "[error] Apple Silicon (M1 or newer) is required; this Mac is $(uname -m)."; exit 1; }
RAM_GB=$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))
echo "macOS on Apple Silicon, ${RAM_GB} GB RAM - OK"
[ "$RAM_GB" -ge 16 ] || echo "[warn] under 16 GB RAM: use tier 512 and one picture per job."

echo "=== Python environment (.venv, about 1 GB) ==="
PY=""
for cand in python3.13 python3.12 python3.11 python3.10 python3 /opt/homebrew/bin/python3 /usr/local/bin/python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then PY="$(command -v "$cand")"; break; fi
done
[ -n "$PY" ] || { echo "[error] Python 3.10 or newer not found. Install it with:  brew install python@3.12"; exit 1; }
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt
.venv/bin/python -c "import mflux, PIL, numpy; print('packages OK, mflux', __import__('importlib.metadata').metadata.version('mflux'))"
# the small headless browser that writes words over pictures (about 190 MB, in ~/Library/Caches/ms-playwright)
.venv/bin/python -m playwright install --only-shell chromium || echo "[warn] the browser for text on pictures could not be downloaded; run ./install.sh again later. Everything else works."

if [ "$#" -gt 0 ]; then
  echo "=== downloading: $* ==="
  caffeinate -i python3 model_manager.py install "$@"
fi
echo
python3 model_manager.py list
echo
echo "Start it with:  ./start.sh    (or double-click 'Start HaloImageStudio.command'). Get models with the button at the top right of the page."
