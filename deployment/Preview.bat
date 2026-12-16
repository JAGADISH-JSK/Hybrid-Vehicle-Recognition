@echo off
cd /d "%~dp0"
if not exist "dist\index.html" (
  echo Build the site first with python deployment/build.py from the project root.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:8080 in Chrome. Press Ctrl+C to stop.
python -m http.server 8080 --bind 127.0.0.1 --directory dist
if errorlevel 1 pause
