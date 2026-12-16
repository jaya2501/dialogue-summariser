@echo off
rem Unpack the Colab export if needed, produce the evidence, then start the app.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
if not exist model\model.safetensors (
  if exist "%USERPROFILE%\Downloads\dialogue_summariser_model.zip" (
    echo Unpacking dialogue_summariser_model.zip into model\ ...
    powershell -NoProfile -Command "Expand-Archive -Force '%USERPROFILE%\Downloads\dialogue_summariser_model.zip' -DestinationPath '.'"
  ) else (
    echo dialogue_summariser_model.zip not found in Downloads. Run the export cell in Colab first.
    pause
    exit /b 1
  )
)
echo Running evidence (parity, unseen, invalid, timing) ...
python scripts\evidence.py > evidence_log.txt 2>&1
echo Evidence exit code %ERRORLEVEL% (0 = parity passed and all invalid inputs handled)
python -m pytest -q >> evidence_log.txt 2>&1
echo Starting the app at http://127.0.0.1:5000  (close this window to stop it)
start "" /min cmd /c "timeout /t 20 >nul & start http://127.0.0.1:5000"
python app.py
