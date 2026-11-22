@echo off
setlocal
pushd "%~dp0" || exit /b 1
powershell.exe -NoProfile -Command "$heightCm = Read-Host 'Your height in cm (for example, 170)'; & '.\.venv\Scripts\python.exe' 'preview.py' '--osc' '--height-cm' $heightCm; exit $LASTEXITCODE"
set "trackerExit=%errorlevel%"
popd
if not "%trackerExit%"=="0" pause
exit /b %trackerExit%
