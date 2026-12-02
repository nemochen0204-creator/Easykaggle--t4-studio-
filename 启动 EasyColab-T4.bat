@echo off
setlocal
cd /d "%~dp0"
set "VENV_SP=%~dp0.venv\Lib\site-packages"
set "BASE_HOME="
set "BASE_PYW="
if exist "%~dp0.venv\pyvenv.cfg" (
    for /f "usebackq tokens=1,* delims==" %%A in ("%~dp0.venv\pyvenv.cfg") do (
        if /i "%%A"=="home " set "BASE_HOME=%%B"
        if /i "%%A"=="home" set "BASE_HOME=%%B"
    )
)
if not defined BASE_HOME goto :fallback
for /f "tokens=* delims= " %%H in ("%BASE_HOME%") do set "BASE_HOME=%%H"
if not exist "%BASE_HOME%\pythonw.exe" goto :fallback
set "BASE_PYW=%BASE_HOME%\pythonw.exe"
if exist "%VENV_SP%" set "PYTHONPATH=%VENV_SP%;%PYTHONPATH%"
start "" "%BASE_PYW%" "%~dp0easycolab_t4_desktop.py"
goto :eof

:fallback
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0easycolab_t4_desktop.py"
