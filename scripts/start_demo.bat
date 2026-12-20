@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0.."

echo [1/6] Checking Docker Desktop...
docker info >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker Desktop is not running.
    echo         Please start Docker Desktop, wait until Engine is Running, and double-click start_demo.bat again.
    pause
    exit /b 1
)

echo [2/6] Checking local Ollama server (http://127.0.0.1:11434)...
curl.exe -fsS http://127.0.0.1:11434/api/tags >nul 2>&1
if errorlevel 1 (
    where ollama >nul 2>&1
    if errorlevel 1 (
        echo [WARN] Ollama CLI not found. System will run with similarity-only fallback.
        goto :start_docker
    )
    echo        Ollama not responding; starting "ollama serve" in background...
    start /b "" cmd /c "ollama serve >nul 2>&1"
    set /a _ollama_tries=0
    :wait_ollama
    set /a _ollama_tries+=1
    timeout /t 1 /nobreak >nul
    curl.exe -fsS http://127.0.0.1:11434/api/tags >nul 2>&1
    if not errorlevel 1 goto :ollama_up
    if !_ollama_tries! lss 15 goto :wait_ollama
    echo [WARN] Ollama did not respond within 15s; continuing with similarity-only fallback.
) else (
    :ollama_up
    echo        Ollama is running at http://127.0.0.1:11434.
)

:start_docker
echo [3/6] Starting Docker container (docker compose up -d --wait)...
docker compose up -d --wait
if errorlevel 1 (
    echo [ERROR] docker compose up failed. Check Docker Desktop logs.
    pause
    exit /b 1
)

echo [4/6] Waiting for API /health at http://127.0.0.1:8000/health...
set /a _api_tries=0
:wait_health
set /a _api_tries+=1
curl.exe -fsS http://127.0.0.1:8000/health >nul 2>&1
if not errorlevel 1 goto :health_ok
if !_api_tries! geq 30 (
    echo [ERROR] API /health did not respond within 60s.
    pause
    exit /b 1
)
timeout /t 2 /nobreak >nul
goto :wait_health

:health_ok
echo        API /health returned 200 OK.

echo [5/6] Sending throwaway warm-up requests (risk config + local Ollama)...
curl.exe -fsS http://127.0.0.1:8000/risk/config >nul 2>&1
curl.exe -fsS http://127.0.0.1:11434/api/chat -H "Content-Type: application/json" -d "{\"model\":\"qwen2.5:3b\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply JSON: {\\\"ok\\\":true}\"}],\"format\":\"json\",\"stream\":false,\"options\":{\"temperature\":0}}" >nul 2>&1

echo [6/6] Opening Live Viva Demo in Microsoft Edge...
if not "%VIVA_NO_BROWSER%"=="1" (
    start "" msedge "http://localhost:8000/dashboard/session-demo"
)

powershell -NoProfile -Command "Write-Host 'READY - Offline Viva Proctoring System is running at http://localhost:8000/dashboard/session-demo' -ForegroundColor Green"
exit /b 0
