# Manual Browser-Integrity Test Checklist

Run the server (local or Docker) and open `http://127.0.0.1:8000/dashboard/session-demo`, ensure **Browser lock** is checked (default ON), allow webcam/microphone permissions, and click **Start Session & Verify Identity**.

| Step | Action in Browser | Expected Result |
|---|---|---|
| 1 | Click **Start Session & Verify Identity** | Browser enters fullscreen mode after the click; **Violations** counter reads `0`; webcam proctoring starts (`500 ms`). |
| 2 | Open a new tab or switch to another browser tab, wait ~5 s, then return to the viva tab | Returning logs one `tab_switch` event (`seconds_away` ~= `5.0`), red banner displays `"Leaving the exam window was recorded (1 time)."`, and **Violations** increments by `1`. |
| 3 | Press `Alt+Tab` or click another visible desktop window (keeping the viva tab visible), wait >1.5 s, then click back | Logs `window_blur` (without double-logging `tab_switch` for the same departure), updates the red banner count, and ignores file-picker (`Enroll Photo`) or browser mic/cam prompts. |
| 4 | Press `Esc` while in fullscreen | Logs `fullscreen_exit` and displays the **Re-enter Fullscreen** button on the red banner. |
| 5 | Select question text and press `Ctrl+C` / `Ctrl+V` or right-click for context menu | Browser blocks the copy/cut/paste/context-menu action via `preventDefault()` and logs `copy_paste_attempt` (debounced at `1.5 s`). |
| 6 | Press `F12`, `Ctrl+Shift+I`, `Ctrl+Shift+J`, or `Ctrl+U` | Shortcut is suppressed (`preventDefault()` where the browser allows) and logs `devtools_shortcut`. |
| 7 | Click **Re-enter Fullscreen** on the red banner | Browser re-enters fullscreen and hides the **Re-enter Fullscreen** button while keeping the recorded violation counter visible. |
| 8 | Try closing/refreshing the active viva tab | Browser triggers a native `beforeunload` leave-confirmation prompt while the session is active and **Browser lock** is ON. |
| 9 | Uncheck **Browser lock** (rehearsal mode) and open `/dashboard` or `/session/{id}/report` | Subsequent tab/focus/copy actions stop logging; instructor report groups all browser events under `browser_integrity` with counts per type, total `seconds_away`, and updated `overall_risk` (`medium` for `1–2`, `high` for `>=3` or `>30 s` away). |
