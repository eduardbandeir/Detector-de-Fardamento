@echo off
cd /d "%~dp0"
title Detector de Farda
where python >nul 2>nul
if %errorlevel%==0 (
    python interface.py
) else (
    py interface.py
)
pause
