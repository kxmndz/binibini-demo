@echo off
setlocal EnableExtensions
chcp 65001 >nul
title BINI-BINI demo setup

rem ------------------------------------------------------------------
rem  BINI-BINI / MALOI demo - one-time setup
rem  Installs everything into %USERPROFILE%\binibini-demo
rem  Safe to run again: finished steps are skipped, downloads resume.
rem ------------------------------------------------------------------

set "APP=%USERPROFILE%\binibini-demo"
set "REL=https://github.com/kxmndz/binibini-demo/releases/download/v1.0.0"
set "REPO_ZIP=https://github.com/kxmndz/binibini-demo/archive/refs/heads/main.zip"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

echo.
echo  ==========================================
echo   BINI-BINI demo setup
echo   Install folder: %APP%
echo  ==========================================
echo.

rem ---- Step 1: find Python 3.10 or newer --------------------------------
echo [1/6] Looking for Python 3.10 or newer...
set "PY="
call :try_path "%USERPROFILE%\anaconda3\python.exe"
call :try_path "%LOCALAPPDATA%\anaconda3\python.exe"
call :try_path "C:\ProgramData\anaconda3\python.exe"
call :try_path "%USERPROFILE%\miniconda3\python.exe"
call :try_path "%LOCALAPPDATA%\miniconda3\python.exe"
call :try_cmd py -3
call :try_cmd python
if not defined PY goto :nopython
echo       Using %PY%
"%PY%" --version

rem ---- Step 2: download the demo code -----------------------------------
echo.
if exist "%APP%\demo.py" goto :have_code
echo [2/6] Downloading the demo code from GitHub...
if not exist "%APP%" mkdir "%APP%"
curl -L --fail --retry 3 -o "%TEMP%\binibini-main.zip" "%REPO_ZIP%" || goto :fail
if exist "%TEMP%\binibini-extract" rmdir /s /q "%TEMP%\binibini-extract"
mkdir "%TEMP%\binibini-extract"
tar -xf "%TEMP%\binibini-main.zip" -C "%TEMP%\binibini-extract" || goto :fail
xcopy /e /i /y /q "%TEMP%\binibini-extract\binibini-demo-main\*" "%APP%\" >nul || goto :fail
goto :code_done
:have_code
echo [2/6] Demo code already downloaded.
:code_done
cd /d "%APP%" || goto :fail

rem ---- Step 3: virtual environment --------------------------------------
echo.
echo [3/6] Setting up a private Python environment in .venv ...
if not exist ".venv\Scripts\python.exe" "%PY%" -m venv .venv
if not exist ".venv\Scripts\python.exe" goto :fail
set "VPY=%APP%\.venv\Scripts\python.exe"

rem ---- Step 4: packages -------------------------------------------------
echo.
echo [4/6] Installing packages. PyTorch is big, this can take several minutes...
"%VPY%" -m pip install --upgrade pip --quiet
"%VPY%" -m pip install -r requirements.txt || goto :fail

rem ---- Step 5: data + first model ---------------------------------------
echo.
echo [5/6] Downloading demo data and the mBERT Improved GWEN model...
if not exist weights mkdir weights
call :get demo_data.zip "11 MB" || goto :fail
if not exist "Notebooks" tar -xf "weights\demo_data.zip" || goto :fail
call :get mbert_modified_gwen.zip "672 MB" || goto :fail

echo.
choice /c YN /m "Also download the proposed ensemble spec-frag, about 3.8 GB"
if errorlevel 2 goto :skip_ensemble
call :get mbert_ensemble_checkpoints.zip "1.2 GB" || goto :fail
call :get distilmbert_ensemble_checkpoints.zip "1.0 GB" || goto :fail
call :get xlm_roberta_ensemble_checkpoints.zip "1.6 GB" || goto :fail
:skip_ensemble

rem ---- Step 6: readiness check ------------------------------------------
echo.
echo [6/6] Checking what is ready...
"%VPY%" demo.py live --check

echo.
echo  ==========================================
echo   Setup finished.
echo   Double-click "BINI-BINI Demo.bat" on your Desktop to start.
echo   To add more models later, run this setup again.
echo  ==========================================
echo.
pause
exit /b 0

rem ======================================================================
:try_path
if defined PY exit /b 0
if not exist "%~1" exit /b 0
"%~1" -c "import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)" >nul 2>&1
if not errorlevel 1 set "PY=%~1"
exit /b 0

:try_cmd
if defined PY exit /b 0
for /f "delims=" %%I in ('%* -c "import sys; print(sys.executable) if sys.version_info>=(3,10) else None" 2^>nul') do set "PY=%%I"
exit /b 0

:get
if exist "weights\%~1" (
  echo       %~1 already downloaded.
  exit /b 0
)
echo       Downloading %~1 - %~2 ...
set /a TRIES=0
:get_again
set /a TRIES+=1
curl -L --fail --retry 5 --retry-all-errors --retry-delay 5 --speed-limit 1000 --speed-time 60 -C - -o "weights\%~1.part" "%REL%/%~1"
if not errorlevel 1 goto :get_done
if %TRIES% GEQ 15 exit /b 1
echo       Connection dropped. Resuming in 10 seconds, try %TRIES% of 15 ...
timeout /t 10 /nobreak >nul
goto :get_again
:get_done
move /y "weights\%~1.part" "weights\%~1" >nul || exit /b 1
exit /b 0

:nopython
echo.
echo  Could not find Python 3.10 or newer.
echo  Install it from https://www.python.org/downloads/
echo  and tick "Add python.exe to PATH" during install, then run this again.
echo.
pause
exit /b 1

:fail
echo.
echo  ******************************************
echo   Setup stopped because a step failed.
echo   Take a screenshot of this window and send it to the group chat.
echo   Running this file again continues where it stopped.
echo  ******************************************
echo.
pause
exit /b 1
