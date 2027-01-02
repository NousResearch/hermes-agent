# Auto-restart and boot autostart (Windows)

Recipes for keeping a modded server up: a launcher loop, the AutoRestart mod
(GeheimagentNr1, modid `auto_restart`), and a Windows Scheduled Task at sign-in
or (pre-logon) at system startup.

## 1. Launcher loop with the AutoRestart mod

`config/auto_restart-server.toml`:

- `[restart] use_external_restart_script = true` — the mod only stops the server and writes the status file; the launcher loop relaunches. With `false` it runs `restart_command` via `ProcessBuilder` on ServerStoppedEvent, which must launch the server itself (empty command logs `Restart failed, because of empty restart command`).
- `[auto_restart] enabled = true`, `times = ["04:00"]` (list of `HH:MM` local times), `on_crash = true`, `warning_times = ["5m", "1m", "30s", "10s"]` (broadcast to players on each match). The mod's timer starts 60 s after ServerStarted and ticks once a second, so warnings closer than ~60 s after boot are skipped on the first cycle.
- `[on_empty_restart]` and `[low_tps_restart]` stay off unless the user asks — `on_empty_restart` fires on any empty period longer than `delay`, so an idle server kept restarted forever.

Status file `auto_restart/restart`, relative to the JVM cwd (must be the server
dir). Values are `StopType.ordinal() - 1`:

| value | meaning |
|---|---|
| `-1` | EXCEPTION — written at `ServerStartingEvent`; what a crash / force-kill leaves |
| `0` | STOP — written on clean shutdown (`/stop`, console `stop`) |
| `1` | RESTART — written when the mod triggers a restart (time, crash with `on_crash`, low TPS, empty) |

The mod's `saveToFile` is `if (file.exists() || file.getParentFile().mkdirs() && file.createNewFile())`.
If `auto_restart/` exists but the file does not, `mkdirs()` returns false and
the write is skipped (`Restart File could not be created` in latest.log) — every
stop then looks like a crash. Seed the file before each launch; seeding also
covers a crash before ServerStartingEvent.

`run.bat` (CRLF, no BOM; generate with `printf '%s\r\n' ...`):

```bat
@echo off
REM AutoRestart status: 0 = clean stop (exit loop), 1 = restart, -1 = running/crashed
cd /d "%~dp0"
if not exist "auto_restart" mkdir "auto_restart"

:loop
REM The mod cannot create the status file when the folder already exists, so seed it.
>"auto_restart\restart" echo -1
"C:\Users\<user>\jre21\bin\java.exe" @user_jvm_args.txt @libraries\net\neoforged\neoforge\<VERSION>\win_args.txt nogui
set "STATUS="
if exist "auto_restart\restart" set /p STATUS=<"auto_restart\restart"
if "%STATUS%"=="0" goto stopped
echo.
echo Server exited (status %STATUS%). Restarting in 10 seconds...
ping -n 11 127.0.0.1 >nul
goto loop

:stopped
echo.
echo Server stopped cleanly.
```

Rules that make this safe:

- The loop is sequential: the next JVM starts only after `java` returns and a 10 s `timeout`. Never launch a second JVM while one is still stopping — the second fails with `another process has locked a portion of the file` on `session.lock`.
- A console `/stop` makes the mod write `0`, the loop exits, and the task completes. Without the status check a loop relaunches after an intentional stop; without seeding, a `0` never gets written and the loop never exits.
- No `pause` in a task-run bat (nothing answers it under Task Scheduler). Use `ping -n 11 127.0.0.1 >nul` for the restart wait: `timeout /t 10 /nobreak >nul` works in a task-launched *interactive* console but needs console input and errors when stdin is redirected (the headless SYSTEM task of Part 3 has no console); `ping` works in both.
- `set /p VAR=<file` reads a one-line file with no trailing newline (`0`, `1`, `-1`); forward slashes in `<"C:/..."` redirection fail — use backslashes or a relative path.
- Linux equivalent:
  ```bash
  while true; do
    java @user_jvm_args.txt @libraries/net/neoforged/neoforge/<VERSION>/unix_args.txt nogui
    s=$(cat auto_restart/restart 2>/dev/null)
    [ "$s" = "0" ] && break
    sleep 10
  done
  ```

### Verify the restart path live

1. Temporarily set `times` to a minute 2–3 ahead (e.g. `["18:06"]`), start the server, wait for `Done (Xs)!` and `auto_restart/restart` containing `-1`.
2. At the minute boundary latest.log shows the `warning_times` lines (`Restarting in 30 seconds...`), then `Auto restarting Server on auto restarting time` → `Saving restart status "RESTART" to file` → `Stopping server` → `All chunks are saved`; `auto_restart/restart` holds `1` while the loop waits.
3. ~10 s later a new `java` PID appears (`Get-Process java | Select Id,StartTime`), the new latest.log reaches `Done (Xs)!`, status is back to `-1`, port 25565 listens, task stays `Running`.
4. Restore the real `times`. The running JVM may keep the test time (already past) in memory until next start; the next boot/restart reads the real schedule.

## 2. Start at boot / sign-in (Windows Scheduled Task)

Non-elevated, current user, interactive — the console window stays on the
desktop and `stop` in it ends the loop cleanly:

```powershell
$user = "$env:USERDOMAIN\$env:USERNAME"
$action  = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument '/c run.bat' -WorkingDirectory 'C:\path\to\server'
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$trigger.Delay = 'PT20S'
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName 'Minecraft Modded Server' -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Force
```

- `-ExecutionTimeLimit ([TimeSpan]::Zero)` is mandatory — the 3-day default kills the task mid-run. `MultipleInstances IgnoreNew` blocks a double-start.
- `-Argument '/c run.bat'` + `-WorkingDirectory` avoids quoted spaced paths in `cmd.exe /c`, whose quote handling is brittle.
- `Register-ScheduledTask` for the current user works from a non-elevated shell; no UAC prompt needed.
- Runs at boot only if Windows signs the user in automatically. Do **not** infer that from an Active `console` session in `qwinsta` or from `LastBootUpTime` vs `net user <user>` last logon — someone may simply have signed in. Ask the user (or read `AutoAdminLogon`/`DefaultUserName` under Winlogon). If the machine does not sign in on its own, or the server must be up before anyone signs in, use the SYSTEM boot task in Part 3.
- Logoff/shutdown ends the task; that is the documented trade-off of an interactive session task.
- Test: `Start-ScheduledTask -TaskName 'Minecraft Modded Server'`; poll `logs/latest.log` for `Done (Xs)!`, `Test-NetConnection localhost -Port 25565`, `Get-Process java`; leave the server running as the end state.
- To stop a user-session server cleanly from automation, type `stop` + Enter into its console window with the `computer_use` tool (terminal windows reject background text input — retry in `delivery_mode="foreground"`; re-capture to confirm the text landed before pressing return) and require `Saving restart status "STOP"` in the log plus `auto_restart/restart` = `0`; the loop exits and the task goes back to `Ready` with LastTaskResult 0.

## 3. Pre-logon start: SYSTEM boot task

When the machine does not sign in automatically and the user wants the server
up anyway (or nobody is around to see a console), register a SYSTEM task with a
boot trigger from an elevated helper (see the `windows-scheduled-tasks` skill,
§4 and §8). Task XML body — no `<?xml …?>` declaration, `Register-ScheduledTask
-Xml` rejects a mismatched encoding declaration:

```xml
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Triggers><BootTrigger><Enabled>true</Enabled><Delay>PT30S</Delay></BootTrigger></Triggers>
  <Principals><Principal id="Author"><UserId>S-1-5-18</UserId><RunLevel>HighestAvailable</RunLevel></Principal></Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <Priority>7</Priority>
  </Settings>
  <Actions Context="Author"><Exec><Command>cmd.exe</Command><Arguments>/c run.bat</Arguments><WorkingDirectory>C:\path\to\server</WorkingDirectory></Exec></Actions>
</Task>
```

- `AllowStartOnDemand=true` lets the elevated helper test-run it immediately (`Start-ScheduledTask`); `-Force` or `Unregister-ScheduledTask` removes the earlier at-logon task.
- Runs as `NT AUTHORITY\SYSTEM` in session 0 with no window. The loop wait must be `ping -n 11 127.0.0.1 >nul` (Part 1); nothing reads stdin.
- Verify inside the elevated helper: poll `logs/latest.log` for a fresh `Done (Xs)!`, `Test-NetConnection localhost -Port 25565`, and check the java process owner/session (`Invoke-CimMethod -InputObject $p -MethodName GetOwner` → `NT AUTHORITY\SYSTEM`, `SessionId 0`). Non-elevated `Get-ScheduledTask` / `schtasks /query` cannot read this task.
- There is no console to type `stop` into. Crash and `times` restarts still work; in-game ops can use the mod's `/restart`. For manual stop/console commands propose RCON (`enable-rcon=true`, `rcon.password=<secret>`, port 25575) or another command endpoint; "End task" hard-kills and may orphan the java child.
