@echo off
rem One-time setup: virtual environment + requirements. Output also goes to setup_log.txt
cd /d "%~dp0"
set "PY=%USERPROFILE%\anaconda3\python.exe"
if not exist "%PY%" set "PY=python"
echo Creating virtual environment with %PY% ...
echo [setup] %DATE% %TIME% using %PY% > setup_log.txt
"%PY%" -m venv .venv >> setup_log.txt 2>&1
call .venv\Scripts\activate.bat
echo Installing requirements (torch is large, this can take several minutes) ...
python -m pip install --upgrade pip >> setup_log.txt 2>&1
pip install -r requirements.txt >> setup_log.txt 2>&1
python -c "import sys, torch, transformers, flask; print('SETUP OK | python', sys.version.split()[0], '| torch', torch.__version__, '| transformers', transformers.__version__)" >> setup_log.txt 2>&1
type setup_log.txt | findstr /C:"SETUP OK" /C:"ERROR" /C:"rror:"
echo.
echo Finished. Full log: setup_log.txt
pause
