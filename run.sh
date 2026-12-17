#!/bin/zsh
# Start the Hold Picker web app on this Mac and open it in your browser.
# Usage: ./run.sh        (stop with Ctrl+C)
cd "$(dirname "$0")"
PORT=8000

if lsof -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Already running -> http://localhost:$PORT"
  open "http://localhost:$PORT"
  exit 0
fi

(sleep 1.5 && open "http://localhost:$PORT") &
echo "Hold Picker -> http://localhost:$PORT   (Ctrl+C to stop)"
exec .venv/bin/uvicorn server.app:app --host 127.0.0.1 --port $PORT
