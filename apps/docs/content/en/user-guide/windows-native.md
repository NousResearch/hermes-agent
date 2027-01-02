---
title: "Windows (Native) Guide"
description: "Run Hermes Agent natively on Windows 10 / 11 — install, feature matrix, UTF-8 console, Git Bash, gateway as a Scheduled Task, editor handling, PATH, uninstall, and common pitfalls"
sidebar_label: "Windows (Native)"
sidebar_position: 3
---

# Windows (Native) Guide

Hermes runs natively on Windows 10 and Windows 11 — no WSL, no Cygwin, no Docker. This page is the deep dive: what works natively, what's WSL-only, what the installer actually does, and the Windows-specific knobs you might need to touch.

If you just want to install, the one-liner on the [landing page](../index.mdx) or [Installation page](../getting-started/installation#windows-native) is all you need. Come back here when something surprises you.

:::tip[Want WSL instead?]
If you prefer a POSIX environment for `fork` semantics or Linux-style file watchers, see the **[Windows (WSL2) Guide](./windows-wsl-quickstart.md)**. Both coexist cleanly: native data lives under `%LOCALAPPDATA%\hermes`, WSL data lives under `~/.hermes`.
:::

## Quick install

Open **PowerShell** (or Windows Terminal) and run:

```powershell
iex (irm https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.ps1)
```

No admin rights required. The installer goes to `%LOCALAPPDATA%\hermes\` and adds `hermes` to your **User PATH** — open a new terminal after it finishes.

**Installer options** use a scriptblock:

```powershell
& ([scriptblock]::Create((irm https://hermesagent.com/install.ps1))) -NonInteractive -Channel main
```

| Parameter | Purpose |
|---|---|
| `-Channel stable\|main` | `stable` (default): the latest published release. `main`: every commit, saved like `hermes update --set-channel main`. `$env:HERMES_INSTALL_CHANNEL` sets it for a plain `irm \| iex`. |
| `-Branch NAME` | Select the source branch; default `main`. Another branch is installed at its tip. |
| `-Commit SHA` | Select a commit after the branch checkout. |
| `-HermesHome PATH` | Select the data directory. |
| `-InstallDir PATH` | Select the source checkout directory. |
| `-NonInteractive` | Skip setup and gateway stages that need input. |
| `-IncludeDesktop` | Build the desktop app and create shortcuts. |
| `-ShowResolvedPaths` | Print resolved paths as JSON without installing. |
| `-Verbose` | Stream every child command's output instead of one status line per step. |
| `-Manifest` / `-ProtocolVersion` | Inspect the stage protocol used by the bootstrap GUI. |
| `-Stage NAME -Json` | Run one stage and emit its result frame. |

The current script does not accept `-NoVenv` or `-Tag`. `-SkipSetup` is still accepted as a deprecated alias for `-NonInteractive` so older install wrappers keep binding.
To diagnose an unexpected short Windows path, use `-ShowResolvedPaths` first.

### MSIX / App Installer and Microsoft Store

The bundled desktop is separate from the source script. Both the Microsoft Store
package and the sideload `.appinstaller` MSIX bundle (x64 and ARM64) require
**Windows 11 22H2 or later (`10.0.22621.0`)**. Windows 10 source-script support
does not extend to MSIX packages: on Windows 10 or Windows 11 earlier than 22H2,
use the [Windows source installer (`install.ps1`)](#quick-install) above or
[WSL2](./windows-wsl-quickstart.md).

Install from the Microsoft Store, or open the downloaded `.appinstaller` file
with Windows App Installer. It installs a signed universal bundle and records
the update source. The package includes Python, Node, supported dependencies,
and prebuilt interfaces. It does not clone a checkout or build the base runtime
on first launch.

The MSIX execution aliases expose `hermes`, `hermes-agent`, and `hermes-acp`.
If another installation shadows an alias, inspect `Get-Command hermes -All`.
Windows Settings → Apps → Advanced app settings → App execution aliases
controls the aliases.

Sideload updates use the app's Update control and Windows App Installer.
Hermes downloads a local descriptor before teardown and registers automatic
relaunch. It does not require the `ms-appinstaller:` URL protocol. An unknown
update-check result is not a claim that the package is current. See
[Bundled desktop updates](../getting-started/updating.md#bundled-desktop-updates)
for package sizes and update timing.

The Microsoft Store variant uses its Partner Center package identity and Store
updates. It does not use the sideload feed. `hermes update` inside either
bundled runtime does not run Git against package files.

`Hermes-Setup.exe` is a different, bootstrap installer. It provisions a source
checkout through the scripts. Do not confuse it with the self-contained MSIX
package. See [Updating & Uninstalling](../getting-started/updating.md).

### Dependency bootstrap

PM owns managed tools. Feature code asks PM for the package it needs
(`pm.ensure("<package>")`, e.g. `cua-driver` for Computer Use) instead of
re-running the installer. Already installed tools are reused from PM's
recorded state; a missing optional tool is fetched on demand only when
[`security.allow_lazy_installs`](../reference/package-management.md#lazy-install-policy)
permits it. `install.ps1` has no `-Ensure` mode.

```powershell
hermes pm doctor
hermes pm install
```

## What the source installer does

1. Locate Git, or stage the verified Git for Windows pin when Git is absent.
2. Clone the selected repository branch and apply an optional commit pin.
3. Bootstrap uv and create the initial Python environment.
4. Run PM to provision Python 3.14, required tools, and the `all` Python extra.
5. Mint CLI launchers in the data home's `bin` directory and add it to User PATH.
6. Prepare configuration and invoke the interactive setup/gateway stages unless skipped.
7. If requested, build the desktop and create Start Menu/Desktop shortcuts.
8. Write the bootstrap-completion marker.

The runtime launcher executes PM's store Python and selects the dependency
environment before imports. PM can publish a new writable environment without
replacing libraries already loaded by a running process. There is no tiered
pip fallback to silently reduce the installed feature set.

:::tip[Skip provider hunting on Windows]
On Windows, per-tool API key setup (Firecrawl, FAL, Browser Use, OpenAI TTS) is the highest-friction part of getting a useful agent. A [Nous Portal](./features/tool-gateway.mdx) subscription covers the model **and** all of those tools through one OAuth login. After the installer finishes, run `hermes setup --portal` to wire everything up.
:::

## Feature matrix

Windows support is feature- and architecture-specific. The base interfaces run
natively, but some optional SDKs are excluded from particular targets.

| Feature | Native Windows | WSL2 |
|---|---|---|
| CLI (`hermes chat`, `hermes setup`, `hermes gateway`, …) | ✓ | ✓ |
| Interactive TUI (`hermes --tui`) | ✓ | ✓ |
| Messaging gateway (Telegram, Discord, Slack, WhatsApp, 15+ platforms) | ✓ | ✓ |
| Cron scheduler | ✓ | ✓ |
| Browser tool (Chromium via Node) | ✓ | ✓ |
| MCP servers (stdio and HTTP) | ✓ | ✓ |
| Local Ollama / LM Studio / llama-server | ✓ | ✓ (via WSL networking) |
| Web dashboard (sessions, jobs, metrics, config) | ✓ | ✓ |
| Dashboard `/chat` embedded terminal pane | ConPTY through `pywinpty` | POSIX PTY |
| Auto-start at login | ✓ (schtasks) | ✓ (systemd) |

The dashboard uses its `pywinpty`/ConPTY bridge on Windows and `ptyprocess`
on POSIX. A missing or broken native dependency can make the terminal
unavailable; WSL is an alternative, not a requirement of the current design.

### Optional dependency limits

- Native Windows ARM64 excludes the `google-chat` SDK extra and
  the openWakeWord engine. Sherpa supports native Windows ARM64 and is the
  automatic wake-word default on that target.
- Local speech-to-text (TinyASR) runs natively on Windows ARM64. Of the optional Whisper
  models only `base` is available there. Porcupine remains a wake-engine alternative.

The platform markers in `pyproject.toml` define the packaged dependency set.
A general gateway or voice feature claim does not override those markers.

## How Hermes runs shell commands on Windows

Hermes's terminal tool runs commands through **Git Bash**, same strategy Claude Code uses. This sidesteps the POSIX-vs-Windows gap without rewriting every tool.

`pm.shell()` owns Bash resolution. It first checks the Git package recorded in
PM facts, then the provisioned `PATH`. If a PATH candidate belongs to a WindowsApps
package, the resolver prefers a conventional Git for Windows installation when available.

Packaged tools are not general-purpose host installations. An external Python
process can fail to start a WindowsApps payload executable with `WinError 5`.
Use the package's own launcher, or use conventional tools for a source checkout.
Do not disable Windows security controls to work around that boundary.

The current installer does not set `HERMES_GIT_BASH_PATH`. MinGit is not a
replacement for Git for Windows with Bash.

## UTF-8 console on Windows

Python's default stdio on Windows uses the console's active code page (usually cp1252 or cp437). Hermes's banner, slash-command list, tool feed, Rich panels, and skill descriptions all contain Unicode. Without intervention, any of that crashes with `UnicodeEncodeError: 'charmap' codec can't encode character…`.

The fix is in `hermes_cli/stdio.py::configure_windows_stdio()`, called early in every entry point (`cli.py::main`, `hermes_cli/main.py::main`, `gateway/run.py::main`). It:

1. Flips the console code page to CP_UTF8 (65001) via `kernel32.SetConsoleCP` / `SetConsoleOutputCP`.
2. Reconfigures `sys.stdout` / `sys.stderr` / `sys.stdin` to UTF-8 with `errors='replace'`.
3. Sets `PYTHONIOENCODING=utf-8` and `PYTHONUTF8=1` (via `setdefault`, so explicit user values win) so child Python subprocesses inherit UTF-8.
4. Sets `EDITOR=notepad` if neither `EDITOR` nor `VISUAL` is set (see the Editor section below).

Idempotent. No-op on non-Windows.

**Opt out:** `HERMES_DISABLE_WINDOWS_UTF8=1` in the environment falls back to the legacy cp1252 stdio path. Useful for bisecting an encoding bug; unlikely to be the right setting in normal operation.

## No implicit current-folder search for bare program names

Windows looks for a bare program name (`git`, `rg`, `node`, `powershell`) in the **parent process's current directory before `PATH`** — both `CreateProcess` and `cmd.exe` do. Hermes's working directory is the repository it is working in, so a `git.exe` committed to that repo's root would run as you on the next `git status`.

Hermes's entry points (the CLI, gateway, TUI and desktop backend) import `hermes_bootstrap` first, which defines `NoDefaultCurrentDirectoryInExePath` in the process environment; the standalone update check sets the same variable (the OS checks only that the variable exists, not its value). That removes only the **implicit** current-directory lookup: an explicit path (`.\tools\foo.exe`) and a relative entry you put on `PATH` yourself (`.`) still work. On Python 3.11, in processes started through those entry points, `shutil.which()` skips the implicit entry for a bare program name looked up as an executable, as Python 3.12+ does when the variable is set; the standalone update check sets only the variable.

Child processes inherit the variable, including MCP stdio servers. bash (Hermes's terminal tool) never searched the current folder for its own lookups, so nothing changes there. Inside `cmd.exe` children, including npm/npx lifecycle scripts, a program in the current folder must be called as `.\foo`, not `foo`, if its folder is not already on `PATH`; the tools npm puts in `node_modules\.bin` are on `PATH` and keep working.

Most Windows tools Hermes runs for its own work (PowerShell for the clipboard, `taskkill`, `icacls` and similar) are started by their full path in the Windows system folder, so a same-named program elsewhere on `PATH` is not picked up. A few are still looked up by name, including the ones the gateway uses to list its processes and manage its Scheduled Task.

## The editor (`Ctrl-X Ctrl-E`, `/edit`)

Pre-#21561, pressing `Ctrl-X Ctrl-E` or typing `/edit` silently did nothing on Windows. prompt_toolkit has a hardcoded POSIX-absolute fallback list (`/usr/bin/nano`, `/usr/bin/pico`, `/usr/bin/vi`, …) that never resolves on Windows — even with full Git for Windows installed.

Hermes's Windows stdio shim now sets `EDITOR=notepad` as a default. Notepad ships with every Windows install and works as a blocking editor — `subprocess.call(["notepad", file])` blocks until the window closes.

**User overrides still win** (they're checked before the setdefault):

| Editor | PowerShell command |
|---|---|
| VS Code | `$env:EDITOR = "code --wait"` |
| Notepad++ | `$env:EDITOR = "'C:\Program Files\Notepad++\notepad++.exe' -multiInst -nosession"` |
| Neovim | `$env:EDITOR = "nvim"` |
| Helix | `$env:EDITOR = "hx"` |

The `--wait` flag on VS Code is critical — without it the editor returns immediately and Hermes gets a blank buffer back.

Set it permanently in your PowerShell profile:

```powershell
# In $PROFILE
$env:EDITOR = "code --wait"
```

Or as a User environment variable in System Settings so every new shell picks it up.

## `Ctrl+Enter` for newline in the CLI

Windows Terminal passes `Ctrl+Enter` through as a dedicated key sequence. Hermes binds it to "insert newline" so you can compose multi-line prompts in the CLI without falling back to `Esc`-then-`Enter`. Works in Windows Terminal, VS Code integrated terminal, and any modern Windows console host that honors VT escape sequences.

On legacy `cmd.exe` consoles `Ctrl+Enter` collapses to plain `Enter` — use `Esc Enter` instead, or upgrade to Windows Terminal (it's free and installed by default on Windows 11).

## Running the gateway at Windows login

`hermes gateway install` on Windows uses **Scheduled Tasks** with a Startup-folder fallback — no admin required.

### Install

```powershell
hermes gateway install
```

What happens under the hood:

1. `schtasks /Create /TN Hermes_Gateway /XML <file>` — registers a logon-triggered task whose XML principal (`InteractiveToken`, `LeastPrivilege`) runs it at your login with standard (non-elevated) permissions. Registering it asks for UAC once.
   On the built-in Administrator account with Admin Approval Mode on, Task Scheduler still hands the task the full administrator token, and a gateway started by an install or `hermes gateway start` you approved through UAC (or ran from an administrator prompt) inherits it too. A gateway that finds itself elevated while your desktop runs with the normal token restarts itself under the desktop's token, so the Desktop app and every normal window can reach it. With Admin Approval Mode off on that account every window is elevated, so they attach as is. `logs/gateway-exit-diag.log` records each elevated start (`gateway.elevated_start`) and what the gateway did.
2. If schtasks is blocked by group policy, falls back to writing a small `Hermes_Gateway.vbs` launcher (run hidden via `wscript.exe`) into `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup`. Same effect, slightly cruder. A VBScript is used rather than a `cmd.exe` shortcut because a console allocated at logon can receive a close event that kills the gateway before it finishes starting.
   Only one of the two is ever kept: a successful task install removes any Startup-folder entry (including a legacy `Hermes_Gateway.cmd`), the fallback is skipped while a task is still registered, and `hermes update` / `hermes doctor --fix` clean up older installs that have both, since both would launch the gateway at logon.
3. Spawns the gateway **detached via `pythonw.exe`** — not `python.exe`. `pythonw.exe` has no console attached, which immunizes it against `CTRL_C_EVENT` broadcasts from sibling processes (a real issue that used to kill the gateway when you Ctrl+C'd anything in the same process group).

Flags used when spawning: `DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW | CREATE_BREAKAWAY_FROM_JOB`.

On a terminal, `hermes gateway install` asks two questions, both defaulting to yes: start the gateway now, and start it automatically at login. Answer them ahead of time with `--start-now` / `--no-start-now` and `--start-on-login` / `--no-start-on-login`, or with `HERMES_GATEWAY_INSTALL_START_NOW` / `HERMES_GATEWAY_INSTALL_START_ON_LOGIN` set to `1` or `0`; without a terminal the defaults apply. `--start-on-login --no-start-now` registers login start without starting the gateway now. `--no-start-on-login` registers nothing: it only starts the gateway in the background (or, together with `--no-start-now`, does nothing and suggests `hermes gateway run`).

### Manage

```powershell
hermes gateway status      # Merged view: schtasks + Startup folder + running PID
hermes gateway start       # Starts the gateway in the background (asks about login auto-start only on a TTY when nothing is installed)
hermes gateway stop        # Writes the planned-stop marker, waits for the gateway to drain (≤ agent.restart_drain_timeout, capped at 30 s), then force-kills only if it is still alive
hermes gateway restart     # Same drain-first stop, then a fresh start
hermes gateway uninstall   # Removes schtasks entry, Startup shortcut, pid file
```

`hermes gateway status` is idempotent — call it a thousand times in a row and it will never accidentally kill the gateway. (Pre-PR #21561 it silently did, via `os.kill(pid, 0)` colliding with `CTRL_C_EVENT` at the C level — see "process management internals" below if you care about the story.)

Login auto-start is only ever installed on an explicit answer: `hermes gateway install`, a `Y` on a real terminal, or `HERMES_GATEWAY_INSTALL_START_ON_LOGIN=1`. A scripted or piped `hermes gateway start` (no TTY, or `HERMES_NONINTERACTIVE=1`) starts the gateway without touching the Scheduled Task or the Startup folder; set `HERMES_GATEWAY_INSTALL_START_ON_LOGIN=0` to skip the question on a terminal too.

### Why not a Windows Service?

Services require admin rights to install and tie the gateway's lifecycle to machine boot, not user login. The typical Hermes user wants: log in → gateway available, log out → gateway gone. Scheduled Tasks do exactly that without elevation. If you genuinely want a service, use `nssm` or `sc create` manually — but you probably don't. If you do, name it `Hermes*` or point its binary path inside the Hermes install (`venv\Scripts\hermes.exe`, the checkout, or `gateway-service\`): `hermes update` stops and restarts only services it can positively identify as Hermes-owned through the Service Control Manager, and pauses a Scheduled-Task-launched gateway by PID (Task Scheduler itself is never touched).

## Moving a dashboard backend to the gateway [#moving-a-dashboard-backend-to-the-gateway]

Hermes never sets up `hermes dashboard` or `hermes serve` to start by itself, so a dashboard that runs at sign-in on Windows is a Task Scheduler task or a Startup-folder entry you made. It is a second copy of Hermes beside the gateway: chats started in it run in its own process. The gateway's Webapp can serve its address instead. Automatic migration is not available on Windows. The preview exits 6, changes nothing and prints the steps for the backend it found, one command per line, each valid as typed in PowerShell or Command Prompt. When it exits 3 instead, something blocks the move and it prints no steps: fix what it names and run it again.

```powershell
hermes gateway migrate --backends
```

Run them one at a time, in the order printed; lines that start with `#` tell you what to do instead of being run. Every `hermes` command names the agent (`hermes -p default ...` for the default one), so an agent chosen with `hermes profile use` does not redirect it. Under a Hermes root other than the standard one, every `hermes` line also sets it (`$env:HERMES_HOME='C:\Teams\hermes'; hermes -p work ...`) and the steps start with `# these lines set HERMES_HOME for this Hermes root: run them in PowerShell, not Command Prompt`: those steps are PowerShell only. For a Task Scheduler task named `Hermes Dashboard` that runs `hermes dashboard --no-open --host 0.0.0.0 --port 9119` in the default agent, they are:

```powershell
hermes -p default webapp --build-only
hermes -p default config set webapp.enabled true
hermes -p default config set webapp.host 0.0.0.0
hermes -p default config set webapp.port 9119
schtasks /End /TN "Hermes Dashboard"
schtasks /Change /TN "Hermes Dashboard" /DISABLE
hermes -p default gateway status
# then by what it prints: 'Gateway is not running' (no service installed) -> hermes -p default gateway install; 'No gateway process detected' -> hermes -p default gateway start; 'Gateway process running' or 'Running manually' -> hermes -p default gateway restart
# the gateway takes a few seconds to serve the address: if the next line prints 'The gateway is not running', wait 5 seconds and run it again
hermes -p default webapp --status
```

For a shortcut in the Startup folder, the two `schtasks` lines are replaced by these (Windows tries to open any file left in the Startup folder, even a renamed one, so the shortcut is moved into the Hermes home instead):

```powershell
taskkill /PID <pid> /T /F
# this Startup-folder entry starts the same command; if it is what starts this backend at sign-in, move it out of the Startup folder (Windows tries to open any file left there, even a renamed one):
mkdir "<home>\backend_migration"
# (an 'already exists' error from mkdir is fine)
move "<shortcut>.lnk" "<home>\backend_migration\<shortcut>.lnk"
# to undo later: move "<home>\backend_migration\<shortcut>.lnk" "<shortcut>.lnk"
```

The printed steps hold the real PID, the Hermes home and the full path of the shortcut.

Pick the gateway line by what `hermes gateway status` prints. Whenever it shows a gateway process running ('Gateway process running' or 'Running manually'), run `hermes -p default gateway restart`, whether or not a Scheduled Task or Startup entry is registered: `hermes gateway start` only reports a gateway that already runs, and a running gateway reads `webapp.*` only when it restarts, so it would never take the port the old backend freed. Only with no gateway process: 'Gateway is not running' (no service installed) means `install`, and 'No gateway process detected' (a task or entry, stopped) means `start`. When `hermes webapp --status` shows the gateway serving the address, open the old address in a browser (the public `https://` one when there is one) and sign in.

- The sign-in stays: a username and password in `config.yaml` (`dashboard.basic_auth`) apply to the Webapp too. When the old backend got sign-in settings from its own environment, the steps name the `HERMES_DASHBOARD_*` variables to copy into the Hermes `.env` file (never their values).
- A public address stays only if you copy it. The Webapp builds its sign-in callback on `webapp.public_url` and never reads `HERMES_DASHBOARD_PUBLIC_URL` or `dashboard.public_url`. The old backend used the first of these that is an `http://` or `https://` URL (a blank or malformed value is skipped): `HERMES_DASHBOARD_PUBLIC_URL` in the Hermes `.env` file (it overrides the environment), then `HERMES_DASHBOARD_PUBLIC_URL` in the environment the task or shortcut gave it, then `dashboard.public_url` (`hermes -p default config get dashboard.public_url`). When it had one and `webapp.public_url` is unset, the steps add a line that says to copy it: open `config.yaml` with `hermes -p default config edit` and set `webapp.public_url` under `webapp:` to that address, before the gateway line. The steps never put the address on a command line, because PowerShell expands `$` inside double quotes.
- When a chat turn is running on the old backend, the command says how many: stopping it interrupts them, so let them finish first.
- Afterwards the task stays disabled (or the shortcut set aside) across restarts. Started by hand later on the same address, the old `hermes dashboard` finds the port taken and its message names the gateway. See [What clients notice after the move](./features/web-dashboard.md#after-the-move).

## Data layout

| Path | Contents |
|---|---|
| `%LOCALAPPDATA%\hermes\hermes-agent\` | Source checkout for the script installation; absent from an MSIX-only install. |
| `%LOCALAPPDATA%\hermes\tools\` | Writable managed-tool store. MSIX base tools remain inside the package. |
| `%LOCALAPPDATA%\hermes\installs\` | Per-install runtime selection, journals, and Python generations. |
| `%LOCALAPPDATA%\hermes\bin\` | Source-install CLI launchers. MSIX instead provides execution aliases. |
| `%LOCALAPPDATA%\hermes\` | User configuration, credentials, sessions, plugins, skills, and logs. |

These are default paths. `HERMES_HOME` and installer path arguments can change
them. A full deletion of `%LOCALAPPDATA%\hermes` also deletes user data and
can affect other installations that share it. Use the uninstall command or
Windows package removal instead of deleting that root to repair an app.

## Browser tool

The browser tool (`browser_exec`) is part of Hermes's Python environment, and
the self-contained MSIX ships its driver (`browser-harness`) in its payload.
For local browsing, Hermes launches the pinned Chromium that PM installs into
`%LOCALAPPDATA%\hermes\tools`. The source installer downloads it up front. With
the MSIX, the first browser use downloads it (gated by
`security.allow_lazy_installs`), or you can pre-install it with
`hermes pm install chromium`. That Chromium is signed with the app's certificate,
so Smart App Control allows it.

When a release has no signed download for its Chromium version yet, the MSIX
ships Chromium in its payload instead, signed with the app. Without the MSIX,
PM then installs an unsigned build that Smart App Control can block.

Set `browser.executable_path` to use another Chromium-family binary. Cloud
browsers are selected in `hermes tools`.

On Windows ARM64, the pinned Chromium is the x64 build and runs under
Windows' x64 emulation. This differs from the native ARM64 Python runtime.
See [Browser automation](./features/browser.md) for browser sources.

## Running Hermes on Windows — practical notes

### PATH after install

The installer adds `%LOCALAPPDATA%\hermes\bin` to your **User PATH** via `[Environment]::SetEnvironmentVariable`. Existing terminals don't pick this up — open a new PowerShell window (or Windows Terminal tab) after installation. Close-and-reopen, don't `$env:PATH += …` by hand unless you know what you're doing.

Verify:

```powershell
Get-Command hermes        # should print C:\Users\<you>\AppData\Local\hermes\bin\hermes.exe
hermes --version
```

### Environment variables

Hermes honors both `$env:X` (process-scope) and User environment variables (permanent, set in System Properties → Environment Variables). Setting API keys in `%LOCALAPPDATA%\hermes\.env` (your `HERMES_HOME`) is the normal path — same as Linux:

```
OPENROUTER_API_KEY=sk-or-...
TELEGRAM_BOT_TOKEN=...
```

Don't put secrets in User environment variables unless you specifically want every Windows process to see them (it isn't what you want).

### Windows-specific env vars

These only affect native Windows installs:

| Variable | Effect |
|---|---|
| `HERMES_DISABLE_WINDOWS_UTF8` | Set to `1` to disable the UTF-8 stdio shim and fall back to the locale code page. Useful for bisecting an encoding bug. |
| `EDITOR` / `VISUAL` | Your editor for `/edit` and `Ctrl-X Ctrl-E`. Hermes defaults to `notepad` if both are unset. |

## Uninstall

From PowerShell:

```powershell
hermes uninstall
```

For source installs, the uninstaller removes owned launchers, service entries,
and application files. Review `hermes uninstall --dry-run` before removal.
`--full` also removes data; `--data` removes data without removing packaged code.
For MSIX or Store installations, remove the app through Windows Settings →
Apps → Installed apps. The CLI refuses to delete package-owned code.

:::caution[User-data deletion]
Before deleting data, stop every Hermes process that uses the selected `HERMES_HOME` and make a backup.
Review `hermes uninstall --dry-run` before choosing a data-removal mode.
Do not recursively delete the default data root to repair one application or agent.
A custom `HERMES_HOME` can be elsewhere, and package removal does not remove that data.
:::

The `hermes uninstall` CLI subcommand also handles the case where the schtasks entry was registered under a different task name (older installs) — it searches by install path rather than by hardcoded task name.

## Process management internals

This is background material — skip unless you're debugging an "it's killing itself" weirdness.

On Linux and macOS, the POSIX idiom `os.kill(pid, 0)` is a no-op permission check: "is this PID alive and can I signal it?" On Windows, Python's `os.kill` maps `sig=0` to `CTRL_C_EVENT` — they collide at integer value 0 — and routes it through `GenerateConsoleCtrlEvent(0, pid)`, which broadcasts Ctrl+C to the **entire console process group** containing the target PID. That's [bpo-14484](https://bugs.python.org/issue14484), open since 2012. It won't be fixed because changing it would break scripts that depend on the current behavior.

Consequence: any codepath that said "check if this PID is alive" via `os.kill(pid, 0)` on Windows was silently killing the target. Hermes migrated every such site (14 across 11 files) to `gateway.status._pid_exists()`, which uses `psutil.pid_exists()` (which in turn uses `OpenProcess + GetExitCodeProcess` on Windows — no signals). If you're writing a plugin or patch, use `psutil.pid_exists()` directly or `gateway.status._pid_exists()` — never `os.kill(pid, 0)`.

`scripts/check-windows-footguns.py` enforces this in CI: any new `os.kill(pid, 0)` call fails the `Windows footguns (blocking)` check unless the line carries a `# windows-footgun: ok — <reason>` marker.

## Common pitfalls

**`hermes: command not found` right after install.**
Open a new PowerShell window. The installer added `%LOCALAPPDATA%\hermes\bin` to User PATH, but existing shells need to be restarted to pick it up. In the meantime you can run `& "$env:LOCALAPPDATA\hermes\bin\hermes.exe"`.

**`WinError 193: %1 is not a valid Win32 application` when running a tool.**
You hit a shebang-script invocation that bypassed the `.cmd` shim. Hermes resolves commands through `shutil.which(cmd, path=local_bin)` so PATHEXT picks up `.CMD` — if you're invoking the tool via a hardcoded path instead, switch to the `.cmd` variant (e.g., `npx.cmd`, not `npx`).

**`[scriptblock]::Create(...)` fails with `The assignment expression is not valid`.**
Your download of `install.ps1` picked up a UTF-8 BOM. The `irm | iex` form strips BOMs automatically; `[scriptblock]::Create((irm ...))` does not. Re-run with the simple `irm | iex` form, or download the script manually and save it without a BOM via `[IO.File]::WriteAllText($path, $text, (New-Object Text.UTF8Encoding $false))`.

**Hermes Desktop shows flicker, static, or speckled rectangles.**
If the artifacts are confined to Desktop, quit the app completely and try software rendering. Launch Desktop from the same PowerShell session as the override:

```powershell
$env:HERMES_DESKTOP_DISABLE_GPU = '1'
hermes desktop
```

The override affects a fresh launch, not a running Desktop instance. To restore automatic GPU detection, quit Desktop, run `Remove-Item Env:HERMES_DESKTOP_DISABLE_GPU` in that shell, and relaunch. Software rendering can use more CPU, so leave the override off if it does not help. When launching with `hermes desktop`, you can persist the workaround by setting `disable_gpu: true` under `desktop:` in the active `config.yaml`; reset it to `auto` to restore automatic detection. The environment override takes precedence. This YAML setting is not applied when opening a packaged app directly from the Start menu.

**Gateway won't stay running after restart.**
Check `hermes gateway status` — it merges the schtasks entry, the Startup-folder shortcut (if used), and the live PID. If schtasks is registered but not running, group policy may be blocking `ONLOGON` triggers. Run `schtasks /Query /TN Hermes_Gateway /V /FO LIST` (`Hermes_Gateway_<profile>` for a named agent) to see the task's failure reason. The Startup-folder fallback engages automatically only when `schtasks` itself fails to register the task; there is no environment variable or flag to force it.

**`/edit` still does nothing after setting `$env:EDITOR`.**
You set it in the current process only; close and reopen the shell, or set it at User scope in System Properties → Environment Variables. Verify with `echo $env:EDITOR` in a new PowerShell window.

**Browser tool launches but tools time out.**
Run `hermes doctor` and `hermes pm doctor`. Use `hermes tools` to inspect the
selected browser provider. A slow first Chromium start can be given more time
with `browser.command_timeout` (the launch timeout floor, in seconds). Do not
install an unrelated Playwright revision into a signed app payload.

**Chinese / Japanese / Arabic characters show as `?` in the CLI.**
The UTF-8 stdio shim didn't activate. Check that `HERMES_DISABLE_WINDOWS_UTF8` is NOT set (`Get-ChildItem env:HERMES_DISABLE_WINDOWS_UTF8`). If it's empty and you still see `?`, the console host (very old `cmd.exe`) may not support UTF-8 at all — switch to Windows Terminal.

**Gateway can't send Telegram photos — "`BadRequest: payload contains invalid characters`".**
This is unrelated to Windows but sometimes surfaces first there. Usually it means your file path contains unescaped backslashes in a JSON body. Telegram should be receiving paths Hermes normalizes, not raw Windows paths — if you're seeing this inside a custom plugin, make sure you're passing the Hermes-provided path, not `str(Path(...))` from user input.

**"Works on my other machine" encoding weirdness after `git pull`.**
If you edited Hermes config or a skill on Windows using a non-UTF-8 editor (Notepad on older Windows versions, some Chinese IMEs), the file may have been saved with a BOM. Hermes tolerates `utf-8-sig` on most config reads, but a BOM inside a folded YAML scalar (`description: >`) silently breaks YAML parsing. Re-save the file as plain UTF-8 without BOM.

## Where to go next

- **[Installation](../getting-started/installation.md)** — the full install page, including Linux/macOS/WSL2.
- **[Windows (WSL2) Guide](./windows-wsl-quickstart.md)** — if you want POSIX semantics or the dashboard terminal pane.
- **[CLI Reference](../reference/cli-commands.md)** — every `hermes` subcommand.
- **[FAQ](../reference/faq.md)** — common non-Windows-specific questions.
- **[Messaging Gateway](./messaging/index.md)** — running Telegram/Discord/Slack on Windows.
