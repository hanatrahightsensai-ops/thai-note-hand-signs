@echo off
rem Thai Note Hand Signs: double-click, or run "start" in a terminal in this folder.
rem The first run downloads Python and the packages (a few hundred MB), later runs start at once.
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
    echo uv is not installed. Install it once with this command in PowerShell, then open a new terminal:
    echo.
    echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    echo.
    pause
    exit /b 1
)
uv run main.py %*
if errorlevel 1 pause
