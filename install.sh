#!/bin/bash
# install.sh — set up HaloImageStudio on an Apple Silicon Mac.
#
#   ./install.sh              create .venv and install the Python packages (about 1 GB)
#   ./install.sh --models     ... and download + convert the Qwen Image 2.1 weights (about 10.5 GB download, ~30 GB on disk)
#   ./install.sh --models --yes   do not ask before the big download
#
# Weights go to  $HALO_MODELS_DIR/ImageStudio  (default ~/Models/ImageStudio), outside the repository, and are shared with the
# other Halo studios. Nothing is downloaded without --models (or your "y" at the prompt).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

WITH_MODELS=0; ASSUME_YES=0
for arg in "$@"; do
  case "$arg" in
    --models) WITH_MODELS=1 ;;
    --yes|-y) ASSUME_YES=1 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg"; exit 2 ;;
  esac
done

echo "=== [1/4] checking the system ==="
[ "$(uname -s)" = "Darwin" ] || { echo "[error] macOS only (MLX runs on Apple Silicon)."; exit 1; }
[ "$(uname -m)" = "arm64" ] || { echo "[error] Apple Silicon (M1 or newer) is required; this Mac is $(uname -m)."; exit 1; }
RAM_GB=$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))
echo "macOS on Apple Silicon, ${RAM_GB} GB RAM - OK"
[ "$RAM_GB" -ge 16 ] || echo "[warn] under 16 GB RAM: use tier 512 and one picture per job."

echo "=== [2/4] looking for Python 3.10+ ==="
PY=""
for cand in python3.13 python3.12 python3.11 python3.10 python3 /opt/homebrew/bin/python3 /usr/local/bin/python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then PY="$(command -v "$cand")"; break; fi
  fi
done
[ -n "$PY" ] || { echo "[error] Python 3.10 or newer not found. Install it with:  brew install python@3.12"; exit 1; }
echo "using $PY ($("$PY" --version))"

echo "=== [3/4] creating .venv and installing packages ==="
if [ ! -x .venv/bin/python ]; then "$PY" -m venv .venv; fi
.venv/bin/python -m pip install --upgrade pip >/dev/null
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "import mflux, PIL, numpy; print('packages OK, mflux', __import__('importlib.metadata').metadata.version('mflux'))"

echo "=== [4/4] model weights ==="
MODELS="${HALO_MODELS_DIR:-$HOME/Models}/ImageStudio"
if [ "$WITH_MODELS" = "0" ] && [ -t 0 ] && [ ! -f "$MODELS/Qwen-Image-2.1-MLX-4bit-mflux/model_index.json" ]; then
  echo "The Qwen Image 2.1 4-bit weights (about 10.5 GB, Qwen Research License - non-commercial) are not installed yet."
  read -r -p "Download and convert them now into $MODELS ? [y/N] " answer
  case "$answer" in y|Y|yes) WITH_MODELS=1; ASSUME_YES=1 ;; esac
fi
if [ "$WITH_MODELS" = "1" ]; then
  if [ "$ASSUME_YES" = "0" ]; then
    read -r -p "Download ~10.5 GB into $MODELS ? [y/N] " answer
    case "$answer" in y|Y|yes) ;; *) echo "skipped."; WITH_MODELS=0 ;; esac
  fi
fi
if [ "$WITH_MODELS" = "1" ]; then
  mkdir -p "$MODELS"
  export HALO_MODELS_DIR="${HALO_MODELS_DIR:-$HOME/Models}" HF_HUB_DISABLE_XET=1
  if [ ! -f "$MODELS/Qwen-Image-2.1-MLX-4bit/model_index.json" ]; then .venv/bin/python download.py; fi
  MFLUX_VERSION="$(.venv/bin/python -c "import importlib.metadata as m; print(m.version('mflux'))")"
  [ -d "$MODELS/Qwen-Image-2.1-MLX-4bit-mflux" ]      || .venv/bin/python add_mflux_metadata.py "$MFLUX_VERSION"
  [ -d "$MODELS/Qwen-Image-2.1-MLX-4bit-mflux-edit" ] || .venv/bin/python add_mflux_metadata.py "$MFLUX_VERSION" --keep-vision
  [ -f "$MODELS/sam2.1-hiera-tiny/model.safetensors" ] || .venv/bin/python download_sam.py
  echo "weights ready in $MODELS (keep the original Qwen-Image-2.1-MLX-4bit folder: it is the conversion source)."
else
  echo "weights not installed. Later:  ./install.sh --models"
fi

echo
echo "Done. Start it with:  ./start.sh    (or double-click 'Start HaloImageStudio.command')"
echo "Then open http://127.0.0.1:8095"
