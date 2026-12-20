@echo off
REM ============================================================================
REM D_A_GeoFormer - Dashboard-Controlled Training Setup (SAFE TEMPLATE)
REM ============================================================================
REM Starts the local worker + Cloudflare Tunnel so the Vercel dashboard can
REM dispatch training to this machine (RTX 3060).
REM
REM Prerequisites:
REM   - .env contains DATABASE_URL, BLOB_READ_WRITE_TOKEN, GEOFORMER_WORKER_TOKEN
REM   - .venv312 exists with geoformer installed
REM   - cloudflared.exe is in this folder (or on PATH)

setlocal
echo ============================================================================
echo  D_A_GeoFormer Dashboard-Controlled Training Setup
echo ============================================================================ 
echo.

if not exist "%~dp0.venv312\Scripts\python.exe" (
    echo ERROR: .venv312 not found. Create it and install deps first.
    exit /b 1
)

if not exist "%~dp0cloudflared.exe" (
    echo ERROR: cloudflared.exe not found in repo folder.
    echo Download from https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/
    exit /b 1
)

if "%GEOFORMER_WORKER_TOKEN%"=="" (
  for /f "usebackq delims=" %%T in (`"%~dp0.venv312\Scripts\python.exe" -c "from db.env import get_env; print(get_env('GEOFORMER_WORKER_TOKEN') or '')"`) do set GEOFORMER_WORKER_TOKEN=%%T
)

if "%GEOFORMER_WORKER_TOKEN%"=="" (
    echo ERROR: GEOFORMER_WORKER_TOKEN is not set.
    echo Add GEOFORMER_WORKER_TOKEN to .env or set it before running.
    exit /b 1
)

set GEOFORMER_PYTHON=%~dp0.venv312\Scripts\python.exe
set GEOFORMER_REPO_DIR=%~dp0
if "%DASHBOARD_URL%"=="" set DASHBOARD_URL=https://geoformer.vercel.app
if "%GEOFORMER_WORKER_PORT%"=="" set GEOFORMER_WORKER_PORT=8765

echo [1/3] Environment OK
echo   Repo: %GEOFORMER_REPO_DIR%
echo   Dashboard: %DASHBOARD_URL%
echo   Worker port: %GEOFORMER_WORKER_PORT%
echo.

echo [2/3] Starting Cloudflare Tunnel...
echo   If a public URL is printed, set it in Vercel Production:
echo     TRAINING_DISPATCH_WEBHOOK_URL=https://^<tunnel^>/webhook/train
echo     TRAINING_DISPATCH_TOKEN=^<same GEOFORMER_WORKER_TOKEN^>
echo     WORKER_PUBLIC_URL=https://^<tunnel^>
echo.
start "cloudflared-tunnel" cmd /k ""%~dp0start_tunnel.bat" %GEOFORMER_WORKER_PORT%"

echo [3/3] Starting geoformer worker...
start "geoformer-worker" cmd /k ""%~dp0start_worker.bat" %GEOFORMER_WORKER_PORT%"

echo.
echo Worker:   http://localhost:%GEOFORMER_WORKER_PORT%/health
echo Jobs:     http://localhost:%GEOFORMER_WORKER_PORT%/jobs
echo Dashboard: %DASHBOARD_URL%
echo.
echo After tunnel starts, update Vercel Production env vars with the tunnel URL,
echo redeploy/reload, then click Start training in the Training tab.
