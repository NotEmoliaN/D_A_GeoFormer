@echo off
REM Start local geoformer worker for dashboard-controlled training.
REM Requires: .env with DATABASE_URL/BLOB_READ_WRITE_TOKEN, .venv312 installed.
REM Usage:
REM   set GEOFORMER_WORKER_TOKEN=<secret>
REM   start_worker.bat [port]

set PORT=%1
if "%PORT%"=="" set PORT=8765

if "%GEOFORMER_WORKER_TOKEN%"=="" (
  echo ERROR: GEOFORMER_WORKER_TOKEN is not set.
  echo Example: set GEOFORMER_WORKER_TOKEN=your-random-secret
  exit /b 1
)

if not exist "%~dp0.venv312\Scripts\python.exe" (
  echo ERROR: .venv312 Python not found.
  exit /b 1
)

set GEOFORMER_PYTHON=%~dp0.venv312\Scripts\python.exe
set GEOFORMER_REPO_DIR=%~dp0
if "%DASHBOARD_URL%"=="" set DASHBOARD_URL=https://geoformer.vercel.app

echo Starting geoformer worker on port %PORT%...
"%~dp0.venv312\Scripts\python.exe" -m geoformer worker --mode webhook --host 0.0.0.0 --port %PORT%
