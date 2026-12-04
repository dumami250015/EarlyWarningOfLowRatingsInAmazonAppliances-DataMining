@echo off
setlocal
set "project_python=%~dp0.venv\Scripts\python.exe"
if not exist "%project_python%" (
    echo Chua co moi truong .venv. Xem README.md. 1>&2
    exit /b 2
)
"%project_python%" "%~dp0main.py" %*
exit /b %ERRORLEVEL%
