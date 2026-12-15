@echo off
cd /d "%~dp0"
set PYTHONPATH=%CD%\.deps;%PYTHONPATH%
python app.py --open
if errorlevel 1 pause
