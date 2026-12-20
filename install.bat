@echo off
rem MedDictate installer for Windows. Double-click to run.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
echo.
pause
