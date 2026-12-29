@echo off
setlocal
chcp 65001 >nul
set "check=import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 13))"
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -c "%check%" 2>nul
    if not errorlevel 1 (
        "%~dp0.venv\Scripts\python.exe" -X utf8 "%~dp0iniciar.py" %*
        goto end
    )
)
for %%V in (3.13 3.12 3.11 3.10) do (
    py -%%V -c "%check%" 2>nul
    if not errorlevel 1 (
        py -%%V -X utf8 "%~dp0iniciar.py" %*
        goto end
    )
)
python -c "%check%" 2>nul
if errorlevel 1 (
    echo Install Python 3.10 through 3.13 from https://www.python.org/downloads/
    pause
    exit /b 1
)
python -X utf8 "%~dp0iniciar.py" %*
:end
set "status=%errorlevel%"
if not "%status%"=="0" if not "%status%"=="130" pause
exit /b %status%
