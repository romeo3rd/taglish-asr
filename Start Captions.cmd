@echo off
setlocal
if not exist "%~dp0.venv\Scripts\pythonw.exe" (
  echo The local Python environment is missing. See README.md for setup.
  pause
  exit /b 1
)
start "Taglish Captions" "%~dp0.venv\Scripts\pythonw.exe" -X utf8 "%~dp0captions.py"
