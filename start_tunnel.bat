@echo off
REM Cloudflare tunnel helper for geoformer worker (no secrets).
REM Usage:
REM   start_tunnel.bat [port]                 -> quick trycloudflare tunnel
REM   set CLOUDFLARE_TUNNEL_TOKEN=...         -> named tunnel via token (local env only)
REM   start_tunnel.bat [port]

setlocal
set PORT=%1
if "%PORT%"=="" set PORT=8765

if not exist "%~dp0cloudflared.exe" (
  echo ERROR: cloudflared.exe not found in %~dp0
  echo Download it from: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/
  exit /b 1
)

if not "%CLOUDFLARE_TUNNEL_TOKEN%"=="" (
  echo Starting named Cloudflare tunnel using CLOUDFLARE_TUNNEL_TOKEN...
  "%~dp0cloudflared.exe" tunnel run --token %CLOUDFLARE_TUNNEL_TOKEN%
  exit /b %ERRORLEVEL%
)

echo Starting Cloudflare quick tunnel to http://localhost:%PORT%
echo Copy the printed https://...trycloudflare.com URL for Vercel env vars.
"%~dp0cloudflared.exe" tunnel --url http://localhost:%PORT%
