@echo off
echo Launching Microsoft Edge in Kiosk mode: http://localhost:8000/dashboard/session-demo
echo NOTE: OS-level shortcuts such as Alt+Tab and the Windows key cannot be blocked by a web page.
start "" msedge --kiosk http://localhost:8000/dashboard/session-demo --edge-kiosk-type=fullscreen
