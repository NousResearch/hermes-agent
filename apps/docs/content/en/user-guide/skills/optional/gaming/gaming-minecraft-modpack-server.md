---
title: "Minecraft Modpack Server — Host modded Minecraft servers (CurseForge, Modrinth)"
sidebar_label: "Minecraft Modpack Server"
description: "Host modded Minecraft servers (CurseForge, Modrinth)"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Minecraft Modpack Server

Host modded Minecraft servers (CurseForge, Modrinth).

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/gaming/minecraft-modpack-server` |
| Path | `optional-skills/gaming/minecraft-modpack-server` |
| Version | `1.2.0` |
| Author | MadLlama25, Teknium (teknium1), Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Minecraft Modpack Server Setup

Works on Linux/macOS (bash) and Windows (PowerShell / cmd). Windows-specific
commands and caveats are called out per step. On a Windows host where the
terminal tool runs through git-bash, call PowerShell explicitly:
`powershell -NoProfile -Command '<script>'` — wrap the script in single quotes
so bash doesn't expand `$vars` (a double-quoted `$ws = ...` fails with
`= : The term '=' is not recognized`).

## When to use
- User wants to set up a modded Minecraft server from a server pack zip
- User already has a modded server and asks to check, tune, or fix it
- User needs help with NeoForge/Forge server configuration
- User asks about Minecraft server performance tuning or backups
- User wants the server to auto-restart (crash/scheduled) or start automatically at boot / sign-in

## Gather User Preferences First
Before starting setup, ask the user for:
- **Server name / MOTD** — what should it say in the server list?
- **Seed** — specific seed or random?
- **Difficulty** — peaceful / easy / normal / hard?
- **Gamemode** — survival / creative / adventure?
- **Online mode** — true (Mojang auth, legit accounts) or false (LAN/cracked friendly)?
- **Player count** — how many players expected? (affects RAM & view distance tuning)
- **RAM allocation** — or let agent decide based on mod count & available RAM?
- **View distance / simulation distance** — or let agent pick based on player count & hardware?
- **PvP** — on or off?
- **Whitelist** — open server or whitelist only?
- **Backups** — want automated backups? How often?

Use sensible defaults if the user doesn't care, but always ask before generating the config.

## Audit an Existing Server First
If the user already has a server, never assume the paths in Steps below (`~/minecraft-server/server`). Locate it and read its state first; propose changes, don't apply them until the user confirms.

**Is it running?**
```powershell
Get-Process java -ErrorAction SilentlyContinue | Select-Object Id, Path
Get-NetTCPConnection -State Listen -LocalPort 25565 -ErrorAction SilentlyContinue
Get-CimInstance Win32_Process | Where-Object Name -eq 'java.exe' | Select-Object ProcessId, CommandLine | Format-List
```
The last command is double-quoted so the inner single quotes survive; do not nest single quotes inside a bash single-quoted `-Command '...'` argument — bash strips them and PowerShell answers `Invalid query`.

**Where is it installed?** Search the home dir, Desktop and short roots (`C:\mc`) for folders holding `server.properties`, `eula.txt`, `mods/` and `libraries/net/neoforged/neoforge/<ver>/win_args.txt`. Resolve any desktop `.lnk` that targets a `run.bat` (`(New-Object -ComObject WScript.Shell).CreateShortcut(path).TargetPath`) — the target is usually the live server. Stale duplicate copies of the same server are common: the newest `logs/latest.log` / world-file mtime and the shortcut decide which copy is live.

**Record what the later steps depend on:** loader + version (from `libraries/net/neoforged/neoforge/`), mod count, installed Java runtimes, actual `level-name` in `server.properties`, free RAM and disk, backup setup (`simplebackups/` folder and `config/simplebackups-*.toml`), firewall rule (`Get-NetFirewallRule`) and scheduled tasks.

**Audit the usual breakages:**
- Launch `.bat` omits `nogui` → the server opens its Swing GUI (`MinecraftServerGui`); the tick watchdog hangs in `awt.dll`/`Window.dispose` and HotSpot can later die with `EXCEPTION_ACCESS_VIOLATION` in `awt.dll`. Add `nogui`.
- Launch `.bat` has a `:loop` / `goto loop` restart wrapper → by default replace it with a clean one-shot `java ... nogui` script and tell the user the server stays down after stop/crash. Keep a loop only when the user wants auto-restart, and then make it sequential and status-file guarded (Step 10). Overlapping JVMs (double-click during a stop, or relaunching before the last JVM exited) fail with `Failed to start the minecraft server ... another process has locked a portion of the file (session.lock)` — the loop construct itself is safe, overlap is not.
- `java` on PATH may be newer than the pack targets (e.g. a JDK 25 running an MC 1.21.1 / NeoForge 21.1.x pack that expects Java 21); AWT crashes cluster around the wrong runtime. Install the matching JRE and point the script at its `bin\java.exe`.
- Hardcoded `-Xms`/`-Xmx` on the java line overrides `user_jvm_args.txt`; the file only takes effect when the script passes `@user_jvm_args.txt`.
- Read the newest `hs_err_pid*.log` and `crash-reports/*.txt` before theorising — the failing frame and thread are named in the first lines.
- Backups: compare the newest backup's mtime with the newest file under `<level-name>/` (stale backups mean the timer never ran); check free disk against `backupsToKeep` × zip size (hourly full zips of a multi-GB world fill a drive); watch for a leftover `world/` folder sitting beside the real `<level-name>/` folder. SimpleBackups with `noPlayerBackups = false` makes no backup while nobody is online, so a server started but never played keeps showing a stale newest zip.
- `config/` can hold orphan files for mods that are not installed. Match a config to its mod through the jar (`unzip -p mods/<jar> META-INF/neoforge.mods.toml`, older mods `META-INF/mods.toml`) before trusting it — notably restart mods: check whether the installed mod's own config actually enables restarts before you remove the launch script's restart loop, then tell the user the server will stay down after a stop/crash until relaunched (or wire auto-restart as in Step 10).
- Before editing any existing server file keep a copy (`cp -p file file.bak-YYYYMMDD`) and diff afterwards; the server rewrites `server.properties` on shutdown, so confirm the edited values survived a run.

Report the findings and the fixes you propose; wait for the user's go-ahead.

## Steps

### 0. Check the Host First
Before picking a port for a fresh setup, check for an already-running server:
Linux/macOS: `ss -ltnp | grep 25565` and `pgrep -fa java`
Windows: `Get-NetTCPConnection -State Listen -LocalPort 25565 -ErrorAction SilentlyContinue` and `Get-Process java -ErrorAction SilentlyContinue`
If 25565 is taken, choose an unused `server-port` (e.g. 25566) or stop the other server — booting on an occupied port fails.

### 1. Download & Inspect the Pack
Linux/macOS:
```bash
mkdir -p ~/minecraft-server
cd ~/minecraft-server
wget -O serverpack.zip "<URL>"
unzip -o serverpack.zip -d server
ls server/
```
Windows (PowerShell):
```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\minecraft-server" | Out-Null
Set-Location "$env:USERPROFILE\minecraft-server"
Invoke-WebRequest -Uri "<URL>" -OutFile serverpack.zip
New-Item -ItemType Directory -Force server | Out-Null
tar.exe -xf serverpack.zip -C server
Get-ChildItem server
```
`tar.exe` (bsdtar, built into Windows 10 1803+) is much faster than `Expand-Archive` on large packs (seconds vs ~1 min for a 1.3 GB zip); `Expand-Archive -Path serverpack.zip -DestinationPath server -Force` works as a fallback. Pack contents often land directly in `server\` with no wrapper folder.

Look for: `startserver.sh` / `startserver.bat` / `run.bat`, installer jar (neoforge/forge), `user_jvm_args.txt`, `mods/` folder.
Check the script to determine: mod loader type, version, and required Java version (some packs bundle a `runtime\` folder).
On Windows, keep the install path short (e.g. `C:\mc`) to avoid the 260-char `MAX_PATH` limit, and avoid OneDrive-synced folders.

### 2. Install Java
- Minecraft 1.21+ → Java 21: `sudo apt install openjdk-21-jre-headless` (Linux) / `winget install EclipseAdoptium.Temurin.21.JRE` (Windows)
- Minecraft 1.18-1.20 → Java 17: `sudo apt install openjdk-17-jre-headless` (Linux) / `winget install EclipseAdoptium.Temurin.17.JRE` (Windows)
- Minecraft 1.16 and below → Java 8: `sudo apt install openjdk-8-jre-headless` (Linux) / `winget install EclipseAdoptium.Temurin.8.JRE` (Windows)
- Verify: `java -version` (on Windows, reopen the terminal after installing so PATH refreshes)
- If the pack ships its own `runtime\` folder or names a Java path in its start script, use that instead.
- Windows: `winget` triggers a UAC prompt. From a non-interactive shell add `--silent --accept-package-agreements --accept-source-agreements --disable-interactivity` and allow extra time — the command may time out while the prompt is up even though the MSI finishes afterwards. Already-open shells keep the old PATH — reopen them, or pin the absolute `java.exe` path in the launch `.bat`.
- Windows without admin rights: the `winget` MSI needs elevation (UAC), so install the matching JRE portably instead and pin its absolute `bin\java.exe` in the launch script. Read the zip link from the Adoptium API (swap `21` for the needed major), download it, unzip, and move the single extracted `jdk-*-jre/` folder to a stable short dir such as `$USERPROFILE/jre21` — the inner folder name is not stable, list after unzipping instead of hardcoding it:
```bash
curl -sS 'https://api.adoptium.net/v3/assets/latest/21/hotspot?architecture=x64&image_type=jre&os=windows&vendor=eclipse' | grep -o 'https[^"]*\.zip'
curl -sSL -o jre.zip '<zip-url>'
unzip -q jre.zip && mv jdk-*-jre "$USERPROFILE/jre21"
"$USERPROFILE/jre21/bin/java.exe" -version
```

### 3. Install the Mod Loader
Most server packs include an install script. Use the INSTALL_ONLY env var to install without launching:
Linux/macOS:
```bash
cd ~/minecraft-server/server
ATM10_INSTALL_ONLY=true bash startserver.sh
# Or for generic Forge packs:
# java -jar forge-*-installer.jar --installServer
```
Windows (PowerShell):
```powershell
Set-Location "$env:USERPROFILE\minecraft-server\server"
$env:ATM10_INSTALL_ONLY = "true"; .\startserver.bat
# Or in cmd.exe:  set ATM10_INSTALL_ONLY=true && startserver.bat
# Or for generic Forge packs:
# java -jar forge-*-installer.jar --installServer
```
This downloads libraries, patches the server jar, etc. On Windows the installer generates `win_args.txt` in addition to `unix_args.txt` — use `win_args.txt` on Windows. The install script also writes a starter `server.properties` (see Step 5).

### 4. Accept EULA
`write_file` `~/minecraft-server/server/eula.txt` (Linux/macOS) or `%USERPROFILE%\minecraft-server\server\eula.txt` (Windows) with the single line `eula=true`.

### 5. Configure server.properties
Edit the existing `server.properties` (the install script already creates one; create it if absent). The server rewrites the file on start/stop — it may add `level-name=world` and convert `\u00a7` escapes into literal UTF-8 `§` characters; edit it as UTF-8.
Key settings for modded/LAN:
```properties
motd=\u00a7b\u00a7lServer Name \u00a7r\u00a78| \u00a7aModpack Name
server-port=25565
online-mode=true          # false for LAN without Mojang auth
enforce-secure-profile=true  # match online-mode
difficulty=hard            # most modpacks balance around hard
allow-flight=true          # REQUIRED for modded (flying mounts/items)
spawn-protection=0         # let everyone build at spawn
max-tick-time=180000       # modded needs longer tick timeout
enable-command-block=true
```

Performance settings (scale to hardware):
```properties
# 2 players, beefy machine:
view-distance=16
simulation-distance=10

# 4-6 players, moderate machine:
view-distance=10
simulation-distance=6

# 8+ players or weaker hardware:
view-distance=8
simulation-distance=4
```

### 6. Tune JVM Args (user_jvm_args.txt)
Scale RAM to player count and mod count. Rule of thumb for modded:
- 100-200 mods: 6-12GB
- 200-350+ mods: 12-24GB
- Leave at least 8GB free for the OS/other tasks
- Scale `-Xms`/`-Xmx` to the actual host — the sample below targets a beefy machine. A 16 GB Windows host booted 468 mods (ATM10) in ~2 min with `-Xms2G -Xmx6G` (~6.4 GB working set); 6-8 GB is enough for a couple of players.

```
-Xms12G
-Xmx24G
-XX:+UseG1GC
-XX:+ParallelRefProcEnabled
-XX:MaxGCPauseMillis=200
-XX:+UnlockExperimentalVMOptions
-XX:+DisableExplicitGC
-XX:+AlwaysPreTouch
-XX:G1NewSizePercent=30
-XX:G1MaxNewSizePercent=40
-XX:G1HeapRegionSize=8M
-XX:G1ReservePercent=20
-XX:G1HeapWastePercent=5
-XX:G1MixedGCCountTarget=4
-XX:InitiatingHeapOccupancyPercent=15
-XX:G1MixedGCLiveThresholdPercent=90
-XX:G1RSetUpdatingPauseTimePercent=5
-XX:SurvivorRatio=32
-XX:+PerfDisableSharedMem
-XX:MaxTenuringThreshold=1
```
Windows: `-XX:+PerfDisableSharedMem` is accepted by Windows HotSpot (verified on Temurin 17/21/25) — keep or omit it; it is an optional Linux-oriented tuning flag, not an error.

### 7. Open Firewall
Linux:
```bash
sudo ufw allow 25565/tcp comment "Minecraft Server"
```
Check with: `sudo ufw status | grep 25565`

Windows (elevated PowerShell):
```powershell
Get-NetConnectionProfile
New-NetFirewallRule -DisplayName "Minecraft Server" -Direction Inbound -Protocol TCP -LocalPort 25565 -Action Allow -Profile Private
Get-NetFirewallRule -DisplayName "Minecraft Server"
```
The rule fails with `Access is denied` without elevation. Check `Get-NetConnectionProfile` first: if the active network profile is Public, `-Profile Private` is silently ineffective — use `-Profile Any` or switch the profile. Use `-Profile Any` if players connect from outside the local network (and forward TCP 25565 on the router). Windows may also prompt to allow `java.exe` on first launch — allow it; some installers already add inbound allow rules for `java.exe`/Minecraft.

### 8. Create Launch Script
Linux/macOS — `write_file` `~/start-minecraft.sh`:
```bash
#!/usr/bin/env bash
cd ~/minecraft-server/server
java @user_jvm_args.txt @libraries/net/neoforged/neoforge/<VERSION>/unix_args.txt nogui
```
Then `chmod +x ~/start-minecraft.sh`.
Note: For Forge (not NeoForge), the args file path differs. Check `startserver.sh` for the exact path.

Windows — `write_file` `%USERPROFILE%\start-minecraft.bat` (CRLF line endings, no BOM):
```bat
@echo off
cd /d "%USERPROFILE%\minecraft-server\server"
java @user_jvm_args.txt @libraries\net\neoforged\neoforge\<VERSION>\win_args.txt nogui
pause
```
`write_file` emits LF, so if the file is created that way build it with bash `printf` instead:
```bash
printf '%s\r\n' '@echo off' 'cd /d "C:\Users\<you>\minecraft-server\server"' '"C:\Users\<you>\jre21\bin\java.exe" @user_jvm_args.txt @libraries\net\neoforged\neoforge\<VERSION>\win_args.txt nogui' 'pause' > "$USERPROFILE/start-minecraft.bat"
```
Verify with `cat -A` (`^M$` at every line end) and `head -c 16 file | od -c` (no BOM). Double-click to run; `pause` keeps the window open if Java exits with an error.
Notes: use `win_args.txt` with backslashes (Forge's path differs — check `startserver.bat`). Point `java` at the pinned runtime from Step 2 when the machine's default Java is not the pack's version; if the `.bat` lives inside the server folder, `cd /d "%~dp0"` is enough. If invoking `java` directly from PowerShell instead of a `.bat`, quote the args-file arguments (`"@user_jvm_args.txt"`) because `@` is special syntax in PowerShell.

### 9. Set Up Automated Backups
Use the server's real `level-name` from `server.properties` in place of `world` below (custom names may contain spaces or apostrophes — keep them quoted) and the real install path instead of `~/minecraft-server/server`.

Linux/macOS — create the backup script with `write_file` `~/minecraft-server/backup.sh`:
```bash
#!/usr/bin/env bash
SERVER_DIR="$HOME/minecraft-server/server"
BACKUP_DIR="$HOME/minecraft-server/backups"
WORLD_DIR="$SERVER_DIR/world"
MAX_BACKUPS=24
mkdir -p "$BACKUP_DIR"
[ ! -d "$WORLD_DIR" ] && echo "[BACKUP] No world folder" && exit 0
TIMESTAMP=$(date +%Y-%m-%d_%H-%M-%S)
BACKUP_FILE="$BACKUP_DIR/world_${TIMESTAMP}.tar.gz"
echo "[BACKUP] Starting at $(date)"
tar -czf "$BACKUP_FILE" -C "$SERVER_DIR" world
SIZE=$(du -h "$BACKUP_FILE" | cut -f1)
echo "[BACKUP] Saved: $BACKUP_FILE ($SIZE)"
BACKUP_COUNT=$(ls -1t "$BACKUP_DIR"/world_*.tar.gz 2>/dev/null | wc -l)
if [ "$BACKUP_COUNT" -gt "$MAX_BACKUPS" ]; then
    REMOVE=$((BACKUP_COUNT - MAX_BACKUPS))
    ls -1t "$BACKUP_DIR"/world_*.tar.gz | tail -n "$REMOVE" | xargs rm -f
    echo "[BACKUP] Pruned $REMOVE old backup(s)"
fi
echo "[BACKUP] Done at $(date)"
```
Then `chmod +x ~/minecraft-server/backup.sh`.

Add hourly cron:
```bash
(crontab -l 2>/dev/null | grep -v "minecraft/backup.sh"; echo "0 * * * * $HOME/minecraft-server/backup.sh >> $HOME/minecraft-server/backups/backup.log 2>&1") | crontab -
```

Windows — create `write_file` `%USERPROFILE%\minecraft-server\backup.ps1`:
```powershell
$ServerDir  = "$env:USERPROFILE\minecraft-server\server"
$BackupDir  = "$env:USERPROFILE\minecraft-server\backups"
$WorldDir   = Join-Path $ServerDir "world"
$MaxBackups = 24

New-Item -ItemType Directory -Force $BackupDir | Out-Null
$LogFile = Join-Path $BackupDir "backup.log"
function Write-Log($Message) {
    $Line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message"
    Write-Host $Line
    [System.IO.File]::AppendAllText($LogFile, "$Line`r`n", [System.Text.UTF8Encoding]::new($false))
}

if (-not (Test-Path $WorldDir)) { Write-Log "[BACKUP] No world folder"; exit 0 }

$Stamp      = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$BackupFile = Join-Path $BackupDir "world_$Stamp.tar.gz"
Write-Log "[BACKUP] Starting"

# tar.exe (bsdtar) ships with Windows 10 1803+ and handles >2GB archives;
# Compress-Archive in Windows PowerShell 5.1 does not. session.lock is held
# exclusively by the running server (bsdtar aborts with "tar.exe: (null)");
# it is recreated on startup, so exclude it.
& "$env:SystemRoot\System32\tar.exe" -czf $BackupFile --exclude "session.lock" -C $ServerDir world
if ($LASTEXITCODE -ne 0) {
    Remove-Item -Force -ErrorAction SilentlyContinue $BackupFile
    Write-Log "[BACKUP] tar failed"
    exit 1
}

$SizeMB = [math]::Round((Get-Item $BackupFile).Length / 1MB, 1)
Write-Log "[BACKUP] Saved: $BackupFile (${SizeMB} MB)"

$Old = Get-ChildItem $BackupDir -Filter "world_*.tar.gz" |
       Sort-Object LastWriteTime -Descending |
       Select-Object -Skip $MaxBackups
if ($Old) {
    $Old | Remove-Item -Force
    Write-Log "[BACKUP] Pruned $($Old.Count) old backup(s)"
}
Write-Log "[BACKUP] Done"
```

`--exclude "session.lock"` is required while the server is running: the live JVM locks `world\session.lock`, so `tar.exe` fails with `tar.exe: (null)` and leaves a 0-byte archive (`Compress-Archive` fails with a file-in-use error too). The lock file is recreated on startup and is not needed in a backup.

Schedule it hourly with Task Scheduler (no cron on Windows). The script logs to
`backup.log` itself because Task Scheduler does not expand `%USERPROFILE%` or
handle `>>` redirection:
```powershell
$BackupScript = Join-Path $env:USERPROFILE "minecraft-server\backup.ps1"
$Action  = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$BackupScript`""
$Trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName "Minecraft Backup" -Action $Action -Trigger $Trigger -Description "Hourly Minecraft world backup" -Force
```
Confirm it runs: `Start-ScheduledTask -TaskName "Minecraft Backup"` then `Get-ScheduledTaskInfo -TaskName "Minecraft Backup"` (LastTaskResult `0`) and check `backup.log`. The task registers non-elevated as Interactive/Limited, so it only fires while the user is logged on; backups while logged out need an elevated task (SYSTEM / at boot).
Note: backing up a live world can produce an inconsistent snapshot — run `save-off` + `save-all` in the server console first, or use a backup mod (Simple Backups, FTB Backups Revisited).

Existing servers often already run a backup mod — tune its config instead of adding the scripts above: SimpleBackups keeps its settings in `config/simplebackups-common.toml` (`enabled`, `backupType`, timer in minutes, `backupsToKeep`, `maxDiskSize`, `outputPath`) and writes zips under `simplebackups/<level-name>/`. Size the cap as `backupsToKeep` × one zip (a FULL_BACKUPS zip is roughly the world folder size), keep `maxDiskSize` comfortably below the free disk space, and remember `noPlayerBackups = false` suppresses backups while nobody is online.

### 10. Auto-Restart and Boot Autostart
When the user wants auto-restart and/or start-at-boot (concrete templates and verification recipe in `references/auto-restart-and-autostart.md`):

- **Restarts need both halves wired.** The launcher loops (sequential `:loop`) and/or an installed restart mod triggers the stop. With the AutoRestart mod (`mods/AutoRestart-*.jar`, modid `auto_restart`, `config/auto_restart-server.toml`): set `restart.use_external_restart_script = true` so the mod only writes the status file `auto_restart/restart` and the loop relaunches; enable `auto_restart.enabled`, `times = ["HH:MM", ...]`, `on_crash = true`, `warning_times`. Status values: `-1` running/crashed, `0` clean stop (loop exits), `1` mod-requested restart.
- **Seed the status file before every launch** (`>"auto_restart\restart" echo -1`): the mod logs `Restart File could not be created` when the `auto_restart` folder exists but the file does not (its `file.exists() || mkdirs() && createNewFile()` short-circuits on the existing folder), so no `0` is ever written and an intentional `/stop` relaunches.
- **Boot/sign-in autostart — decide by asking, not by timing:** an at-logon task for the current user (`New-ScheduledTaskTrigger -AtLogOn -User ...`, `cmd.exe /c run.bat` with `-WorkingDirectory`, `ExecutionTimeLimit` zero, `MultipleInstances IgnoreNew`, `LogonType Interactive`) starts the server with its console window usable (stop in it ends the loop cleanly), but it fires at boot only if Windows signs the user in automatically — boot-vs-logon timestamps are not proof; ask the user. When the server must come up with nobody logged on, register a SYSTEM boot task instead (`BootTrigger` with `PT30S` delay, `S-1-5-18`, `Highest`, `PT0S`, `IgnoreNew`, `AllowStartOnDemand`; needs the elevated helper of the `windows-scheduled-tasks` skill) and say it has no console: the loop wait becomes `ping -n 11 127.0.0.1 >nul` (not `timeout`, which needs a console), and offer RCON (`enable-rcon=true` + password) or another command endpoint for manual control.
- **Verify live, then restore the config:** temporarily set `times` to a minute 2-3 ahead, `Start-ScheduledTask`, watch for the mod's warning lines → `Auto restarting Server on auto restarting time` → `All chunks are saved` → new java PID ~10 s later → second `Done (Xs)!`; then put the real times back and leave the verifiably running server up as the end state.

## Pitfalls
- ALWAYS set `allow-flight=true` for modded — mods with jetpacks/flight will kick players otherwise
- `max-tick-time=180000` or higher — modded servers often have long ticks during worldgen
- First startup is SLOW (several minutes for big packs) — don't panic
- "Can't keep up!" warnings on first launch are normal, settles after initial chunk gen
- If online-mode=false, set enforce-secure-profile=false too or clients get rejected
- The pack's startserver.sh/startserver.bat usually bundles an auto-restart loop — start from a clean one-shot launch script; add a status-file-guarded loop back only when the user asks for auto-restart (Step 10)
- `nogui` is not optional on Windows: without it the server opens its Swing GUI, the watchdog hangs inside `MinecraftServerGui`, and HotSpot can crash with `EXCEPTION_ACCESS_VIOLATION` in `awt.dll`
- Never run two JVMs against the same server folder (double-click while stopping, or relaunching before the previous JVM exited): the second dies with `another process has locked a portion of the file` on `session.lock`. A sequential `:loop` that waits for java to exit before relaunching is safe
- The backup scripts above hardcode `world` and `~/minecraft-server/server` — substitute the real `level-name` and install path or they archive the wrong (often stale) folder
- `logs/latest.log` keeps the previous session's content until the new JVM writes: grepping it right after launch can match an old `Done (...)!` or `Failed to start`. Touch a marker file before starting and require `logs/latest.log -nt marker`, or check the timestamp prefix on the matching line
- A `.bat` written with `write_file` gets LF endings — generate Windows scripts with `printf '%s\r\n' ...` and verify with `cat -A` (Step 8)
- Delete the world/ folder to regenerate with a new seed
- Some packs have env vars to control behavior (e.g., ATM10 uses ATM10_JAVA, ATM10_RESTART, ATM10_INSTALL_ONLY)
- Windows: use `win_args.txt` with backslashes (the installer also writes `unix_args.txt`; ignore it)
- Windows: `-XX:+PerfDisableSharedMem` is accepted on Windows HotSpot — keep or omit, it is not an error
- Windows: `.bat` files must use CRLF and no UTF-8 BOM (`@echo off` breaks with a BOM)
- Windows: keep the install path short (MAX_PATH 260 chars) and out of OneDrive-synced folders
- Windows: `.bat` files started from git-bash/Mintty can drop into an interactive cmd — run them from PowerShell/cmd or `MSYS2_ARG_CONV_EXCL='*' cmd.exe /c <file.bat>`
- Windows Defender real-time scanning slows mod loading — optionally exclude the server folder (elevated PowerShell: `Add-MpPreference -ExclusionPath "$env:USERPROFILE\minecraft-server"`)
- Modded packs log ERROR/WARN noise on first boot (missing data-map entries, invalid quest items) — only treat errors as fatal if startup stops before `Done (Xs)!`

## Verification
- `pgrep -fa neoforge` or `pgrep -fa minecraft` to check if running (Linux/macOS)
- Windows: `Get-Process java -ErrorAction SilentlyContinue`, or inspect the command line: `Get-CimInstance Win32_Process -Filter "Name='java.exe'" | Select-Object ProcessId, CommandLine`
- Windows: `CommandLine` can be blank for a java process owned by another user/session — then find the listener's owner: `Get-NetTCPConnection -LocalPort 25565 -State Listen | Select-Object -ExpandProperty OwningProcess`, then `Get-Process -Id <pid>`
- Check logs: `tail -f ~/minecraft-server/server/logs/latest.log` (Linux/macOS) or `Get-Content "$env:USERPROFILE\minecraft-server\server\logs\latest.log" -Tail 50 -Wait` (Windows)
- Look for "Done (Xs)!" in the log = server is ready; confirm the line's timestamp is from this launch (see the stale-log pitfall)
- Dry-run the JVM flags before booting: `"<java>" @user_jvm_args.txt -XX:+PrintFlagsFinal -version | grep -E 'MaxHeapSize|UseG1GC'` — validates the flags parse and prints the effective heap
- Boot-test the edited launch command end to end: cd into the server folder, start the same java line the `.bat` runs as a PTY background terminal (`terminal(background=true, pty=true)`), wait for a fresh `Done (Xs)!`, confirm `Test-NetConnection localhost -Port 25565`, then stop gracefully with `process_manage(action="submit", data="stop", session_id="<id>")` and require `All chunks are saved` in the log plus the port closed. Driving the java line directly from bash avoids cmd.exe quoting trouble with folder paths that contain spaces
- Windows: confirm the listener with `(Test-NetConnection localhost -Port 25565).TcpTestSucceeded` (expect `True`)
- Test connection: player adds server IP in Multiplayer
