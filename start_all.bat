@echo off
echo ========================================================
echo Starting Clinix (MediAgent) Platform - Full Stack
echo ========================================================
echo Launching Backend server...
start "Clinix Backend (FastAPI)" cmd /c "%~dp0run_backend.bat"

echo Launching Frontend server...
start "Clinix Frontend (Vite)" cmd /c "%~dp0run_frontend.bat"

echo.
echo Both servers are launching:
echo   - Backend:  http://127.0.0.1:8000 (API docs at /docs)
echo   - Frontend: http://localhost:3000
echo.
