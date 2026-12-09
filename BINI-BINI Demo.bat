@echo off
setlocal EnableExtensions
chcp 65001 >nul
title BINI-BINI demo
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "APP=%USERPROFILE%\binibini-demo"
set "VPY=%APP%\.venv\Scripts\python.exe"

if not exist "%VPY%" (
  echo.
  echo  The demo is not installed yet.
  echo  Double-click "BINI-BINI Setup.bat" first.
  echo.
  pause
  exit /b 1
)
cd /d "%APP%"

:menu
cls
echo.
echo  ==========================================
echo   BINI-BINI / MALOI demo
echo  ==========================================
echo.
echo   1  Live demo: mBERT Improved GWEN, single model
echo   2  Live demo: proposed ensemble spec-frag, with noise
echo   3  Full menu: benchmarks, noise lab, Groq ASR, explorer
echo   4  Guided tour for presenting
echo   5  Check which models are installed
echo   Q  Quit
echo.
echo   Inside a live demo: type a prompt and press Enter.
echo   /presets  /p 1  /noise combined  /config spec-frag  /quit
echo.
choice /c 12345Q /n /m "  Pick an option: "
if errorlevel 6 exit /b 0
if errorlevel 5 goto :check
if errorlevel 4 goto :tour
if errorlevel 3 goto :full
if errorlevel 2 goto :ensemble
goto :single

:single
"%VPY%" demo.py repl --config mbert-modgwen
goto :back
:ensemble
"%VPY%" demo.py repl --config spec-frag --with-noise
goto :back
:full
"%VPY%" demo.py
goto :back
:tour
"%VPY%" demo.py tour --pause
goto :back
:check
"%VPY%" demo.py live --check
goto :back

:back
echo.
pause
goto :menu
