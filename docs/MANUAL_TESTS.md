# Manual Browser-Integrity Test Checklist

Run the server (local or Docker) and open `http://127.0.0.1:8000/dashboard/session-demo` (or launch `scripts\start_exam_kiosk.bat` for Edge kiosk mode). Ensure **Browser lock** and **Beep alerts** are checked (default ON), allow webcam/microphone permissions, and click **Start Session & Verify Identity**.

| Step | Action in Browser | Expected Result |
|---|---|---|
| 1 | Click **Start Session & Verify Identity** | `sessionState` switches `idle` -> `active`, browser enters fullscreen, `navigator.keyboard.lock()` engages (Chrome/Edge), `AudioContext` initializes inside click, and **Violations** starts at `0`. |
| 2 | Switch to another browser tab, wait ~5 s, then return | Returning logs `tab_switch` (`seconds_away` ~= `5.0`), plays **one 0.25 s 880 Hz beep** with brief screen flash, increments **Violations**, and shows `"Leaving the exam window was recorded (1 time)."` banner. |
| 3 | Press `Alt+Tab` or click another visible desktop window (page stays visible), wait >1.5 s, then click back | Logs `window_blur` (without double-logging `tab_switch`), plays one beep + flash, and ignores browser permission/file-picker prompts. |
| 4 | Press `Esc` (or exit fullscreen) while active | `fullscreen_exit` logs + plays one beep, and full-screen opaque overlay **"Return to fullscreen to continue"** blocks the exam UI until **Re-enter Fullscreen** is clicked. |
| 5 | Select text (`Ctrl+A`), `Ctrl+C`/`Ctrl+V`, right-click, `Ctrl+P`, `Ctrl+S`, `Ctrl+U`, `F12`, or `Ctrl+Shift+I/J/C` | Browser prevents the action (`preventDefault()` where allowed), logs `copy_paste_attempt` or `devtools_shortcut` (`1.5 s` debounce), and plays one beep + flash. |
| 6 | Trigger continuous monitor flag (e.g. hold phone in view for 10+ s) | Plays **one beep** when `cell_phone`/`unauthorized_object` is newly raised; does **not** beep on every 500 ms frame while active; beeps again only after the flag clears or after the `5 s` cooldown (max 1 beep/sec globally). |
| 7 | Click **End Session** (or complete final question) | `sessionState` switches `active` -> `ended`, exits fullscreen, calls `navigator.keyboard.unlock()`, detaches all blockers/listeners, stops `/frame` polling and beeps, shows `"Session ended - you may now leave this page"`, and **View Session Report** loads cleanly. |
| 8 | After **End Session**, test `Ctrl+C`/`Ctrl+V`, switch tabs, and leave page | Copy/paste works normally, switching tabs does not trigger violation logs or beeps, and leaving/closing the page triggers no warnings. |
