@echo off
cd /d "%~dp0"
python -m dtw_fala
if errorlevel 1 pause
