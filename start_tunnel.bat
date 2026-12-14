@echo off
REM Cloudflare quick-tunnel helper for geoformer worker (no secrets).
REM Usage: start_tunnel.bat [port]

set PORT=%1
if "%PORT%"=="" set PORT=8765

if not exist "%~dp0cloudflared.exe" (
  echo ERROR: cloudflared.exe not found in %~dp0
  echo Download it from: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/
  exit /b 1
)

echo Starting Cloudflare quick tunnel to http://localhost:%PORT%
echo Copy the printed https://...trycloudflare.com URL for Vercel env vars.
"%~dp0cloudflared.exe" tunnel --url http://localhost:%PORT%
