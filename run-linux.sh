#!/usr/bin/env bash
# Start this training game on Linux:  ./run-linux.sh   (Ctrl+C stops it)
# It needs Python 3.10 or newer - nothing else is installed.
cd "$(dirname "$0")" || exit 1

for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1 &&
     "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
    exec "$candidate" server.py
  fi
done
echo "This game needs Python 3.10 or newer."
echo "Install it with your package manager, e.g.:  sudo apt install python3   or   sudo dnf install python3"
exit 1
