@echo off
cd /d "%~dp0.."
echo Stopping Offline Viva Proctoring container (keeping database volume and Ollama untouched)...
docker compose stop
if errorlevel 1 (
    echo [ERROR] Failed to stop container. Is Docker Desktop running?
    exit /b 1
)
echo Container stopped.
exit /b 0
