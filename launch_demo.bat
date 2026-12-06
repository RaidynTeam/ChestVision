@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing the project Python environment. See README.md.
  exit /b 1
)
if /I "%~1"=="preflight" (
  ".venv\Scripts\python.exe" gui.py --preflight --offline
  if errorlevel 1 exit /b 1
  exit /b 0
)
".venv\Scripts\python.exe" gui.py --offline --open %*
