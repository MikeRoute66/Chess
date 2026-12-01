@echo off
setlocal

pushd "%~dp0" || exit /b 1

set "python=python"
if exist ".venv\Scripts\python.exe" set "python=.venv\Scripts\python.exe"

if "%~1"=="" goto launcher
"%python%" -m chessbots %*
goto finish

:launcher
"%python%" -m chessbots launcher

:finish
set "status=%errorlevel%"
popd
exit /b %status%
