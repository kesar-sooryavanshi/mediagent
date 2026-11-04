@echo off
echo ========================================================
echo Starting MediAgent Standalone ML Triage Prediction API
echo ========================================================
cd /d "%~dp0"
if exist "venv\Scripts\uvicorn.exe" (
    venv\Scripts\uvicorn.exe backend.ml_service.main:app --host 127.0.0.1 --port 8001 --reload
) else (
    uvicorn backend.ml_service.main:app --host 127.0.0.1 --port 8001 --reload
)
pause
