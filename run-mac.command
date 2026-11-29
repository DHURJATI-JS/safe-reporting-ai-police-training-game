#!/bin/bash
# Double-click this file to play (macOS). Keep the window open while you play; close it (or press Ctrl+C) to stop.
# It needs Python 3.10 or newer - nothing else is installed.
cd "$(dirname "$0")" || exit 1

find_python() {
  # Prefer real installs (python.org, Homebrew) before the system stub, which may ask to install developer tools.
  for candidate in /Library/Frameworks/Python.framework/Versions/Current/bin/python3 /opt/homebrew/bin/python3 \
                   /usr/local/bin/python3 python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1 &&
       "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

PY="$(find_python)"
if [ -z "$PY" ]; then
  echo "This game needs Python 3.10 or newer."
  echo "Install it from https://www.python.org/downloads/ (or run: xcode-select --install), then double-click again."
  read -r -p "Press Enter to close..." _
  exit 1
fi
exec "$PY" server.py
