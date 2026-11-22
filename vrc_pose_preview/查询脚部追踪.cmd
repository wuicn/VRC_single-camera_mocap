@echo off
setlocal
"%~dp0.venv\Scripts\python.exe" "%~dp0tracking_status.py"
set "statusExit=%errorlevel%"
echo.
pause
exit /b %statusExit%
