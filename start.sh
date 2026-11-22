#!/bin/bash
# Start the HaloImageStudio server (http://127.0.0.1:8095). Safe to run twice: if it is already up, it only opens the page.
#   ./start.sh               start (or reuse) the server and open the browser
#   ./start.sh --no-browser  headless, used by imagestudio.py
cd "$(dirname "$0")" || exit 1
PORT="${IMAGESTUDIO_PORT:-8095}"
URL="http://127.0.0.1:$PORT"

if lsof -ti "tcp:$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "HaloImageStudio is already running at $URL"
  [ "$1" != "--no-browser" ] && open "$URL"
  exit 0
fi

if [ ! -x .venv/bin/python ]; then
  echo "Missing .venv — create it with: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

[ "$1" != "--no-browser" ] && (sleep 2; open "$URL") &
exec .venv/bin/python server.py
