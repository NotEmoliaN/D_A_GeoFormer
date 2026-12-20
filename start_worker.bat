@echo off
REM Start local geoformer worker for dashboard-controlled training.
REM Reads GEOFORMER_WORKER_TOKEN from .env/.env.local if not already set.
REM Usage: start_worker.bat [port]

setlocal
set PORT=%1
if "%PORT%"=="" set PORT=8765

if not exist "%~dp0.venv312\Scripts\python.exe" (
  echo ERROR: .venv312 Python not found.
  exit /b 1
)

if "%GEOFORMER_WORKER_TOKEN%"=="" (
  for /f "usebackq delims=" %%T in (`"%~dp0.venv312\Scripts\python.exe" -c "from db.env import get_env; print(get_env('GEOFORMER_WORKER_TOKEN') or '')"`) do set GEOFORMER_WORKER_TOKEN=%%T
)

if "%GEOFORMER_WORKER_TOKEN%"=="" (
  echo ERROR: GEOFORMER_WORKER_TOKEN is not set.
  echo Add GEOFORMER_WORKER_TOKEN to .env or set it in this shell.
  exit /b 1
)

set GEOFORMER_PYTHON=%~dp0.venv312\Scripts\python.exe
set GEOFORMER_REPO_DIR=%~dp0
if "%DASHBOARD_URL%"=="" set DASHBOARD_URL=https://geoformer.vercel.app

echo Starting geoformer worker on port %PORT%...
"%~dp0.venv312\Scripts\python.exe" -m geoformer worker --mode webhook --host 0.0.0.0 --port %PORT%
