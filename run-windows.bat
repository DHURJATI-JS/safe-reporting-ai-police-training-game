@echo off
REM Double-click to play (Windows). Keep this window open while you play; close it to stop.
REM It needs Python 3.10 or newer - nothing else is installed.
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
  if not errorlevel 1 (
    py -3 server.py
    goto :end
  )
)
where python >nul 2>nul
if %errorlevel%==0 (
  python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
  if not errorlevel 1 (
    python server.py
    goto :end
  )
)
echo This game needs Python 3.10 or newer.
echo Install it with:  winget install -e --id Python.Python.3.13
echo or download it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
:end
pause
