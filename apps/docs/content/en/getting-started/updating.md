---
sidebar_position: 3
title: "Updating & Uninstalling"
description: "How to update Hermes Agent to the latest version or uninstall it"
---

# Updating & Uninstalling

## Updating

Choose the update method for the installation that is running:

| Installation | Update method |
|---|---|
| Managed source checkout | `hermes update`, or the source-built desktop's update handoff. |
| Windows sideload MSIX | The desktop Update control and Windows App Installer. |
| Microsoft Store package | Microsoft Store updates. |
| macOS bundled app | The desktop Update control, through `electron-updater`. |
| Linux bundled AppImage | The desktop Update control, through `electron-updater` (`AppImageUpdater`). |
| Docker image | Pull the chosen image and recreate the container with the same data mount. |
| Nix | Update the flake/profile and rebuild. |
| Termux APT | `pkg update`, then `pkg upgrade hermes-agent`. |

`hermes update` does not rewrite package-owned application files. PM manages
dependencies, not application distribution: `hermes pm update` is a maintainer
pin-update command, not an alternative application updater.

For a managed source installation:

```bash
hermes update
```

A source checkout of the official repository tracks the **stable** channel: the
latest published `vX.Y.Z` GitHub release (never a draft, prerelease or canary tag),
checked out at its exact commit. `hermes update` and the Desktop update button move
only from one release to the next, never commit by commit. Forks and mirrors keep
tracking their `main` branch. The update prepares dependencies through PM and
reports configuration changes and process-restart results.

```bash
hermes update --set-channel main     # follow every commit on main instead
hermes update --set-channel stable   # back to releases only
hermes update --channel main         # one run against main; nothing is saved
```

The choice is stored per install under `update.installs` in the root
`config.yaml` (shared across all agents using that checkout). An
install that never chose a channel only moves forward: a checkout already newer
than the latest release (for example one that tracked `main` before this default)
stays where it is until a newer release ships. Running `--set-channel stable`
pins the checkout to the exact release commit, even when that is older; the
Desktop names that move as a rollback to the release, and `hermes update --check`
says the checkout is newer, instead of announcing a new update.

The installers (`install.sh`, `install.ps1` and Hermes-Setup) put a new install
on the latest stable release too. Re-running one over an install that never
chose a channel moves it onto that release only when the release descends from
its checkout. Any other checkout (one that followed `main`, or one already past
the release) stays where it is, and `hermes update` decides that move: it refuses
a release that predates the session stores the checkout already uses. Over an
install that chose a channel other than `main`, a rerun keeps its checkout where
it is: only `hermes update` moves it.
To install the tip of `main` instead, pass `--channel main` (`-Channel main`
for `install.ps1`, or set `HERMES_INSTALL_CHANNEL=main` before an
`irm | iex` one-liner); the installer saves that choice the way
`hermes update --set-channel main` does. An explicit `--commit` pin still applies.
Windows Store, MSIX and bundled desktop installs are unaffected; their channel
is baked into the package (see below).

:::tip
`hermes update` automatically detects new configuration options and prompts you to add them. If you skipped that prompt, you can manually run `hermes config check` to see missing options, then `hermes config migrate` to interactively add them.
:::

### Bundled desktop updates

Packaged desktop bundles require **macOS 13 Ventura or later on Apple Silicon
(`arm64`)** (`Hermes Agent.app`), **Windows 11 22H2 or later (`10.0.22621.0`)**,
x64 or ARM64 (both Microsoft Store and `.appinstaller` MSIX), or **Linux**
AppImage on **Ubuntu 22.04 / Debian 12 (`glibc 2.35+`)** for `x86_64` (CUDA/ROCm
local inference engines need `glibc 2.38+`) or **Ubuntu 24.04 / Debian 13
(`glibc 2.39+`)** for `arm64`. Intel Macs, macOS 12 or earlier, and older/musl
Linux systems use the CLI / source installer (`install.sh`); Windows 10 and
Windows 11 earlier than 22H2 use `install.ps1` or
[WSL2](../user-guide/windows-wsl-quickstart.md).

On Windows, the sideload app checks the registered App Installer source. Apply
downloads the `.appinstaller` descriptor and stages the MSIX package before
stopping app-owned backends, then hands off to Windows to register and relaunch
the updated version. A detached waiter attempts automatic relaunch after the
package version changes. A waiter-registration failure produces a manual-reopen
warning.

Windows can replace the app only once its gateway has stopped. If Hermes is
working when you choose **Restart to update**, the update dialog lists that work
first. Hermes then closes, waits up to 10 minutes for the work to finish, updates
and reopens. Anything still running after 10 minutes is stopped.

#### Background update pre-staging

On Linux AppImage, macOS Squirrel/Zip, and Windows `.appinstaller` MSIX
installs, Hermes pre-downloads and pre-stages available updates in the
background by default while the app stays interactive, never restarting on its
own. Once staging finishes, the update button switches from **Update now** to
**Restart to update**. Microsoft Store installs and source checkouts do not use
background pre-staging.

On Linux, staging also unpacks the new version's runtime beside the current one,
so the restart only has to switch to it. Until the old version's copy is removed,
this takes about 2.8 GB of disk space. If less than about 4 GB is free, the new
version unpacks on its first launch instead, which takes longer to open.

To opt out (deferring download and staging until you click **Update now**),
turn off **Settings → About → Prepare updates in the background**, or set
`"backgroundPrestage": false` in `updates.json` inside the Desktop app's
Electron `userData` folder (the setting defaults to `true` when omitted).

On macOS, apply downloads the signed ZIP update and waits for Squirrel.Mac to
accept the signed app before stopping backends. Only that apply
flow requests install and relaunch. An ordinary quit does not install a pending
download. Download or verification failures leave backends running.

On Linux, AppImage builds check their channel feed (`releases/linux/<channel>/<channel>-linux{,-arm64}.yml`)
through `electron-updater` (`AppImageUpdater`). Apply first checks that the
AppImage's folder is writable; if it is not, Apply stops and asks you to download
the new AppImage and replace the file yourself. Otherwise it downloads the update
(a differential download against the AppImage's embedded blockmap when the feed
entry lists its `blockMapSize`, else, or if that fails, the full image), unpacks its
`agent-payload` into a new
`$XDG_DATA_HOME/hermes/bundles/<version>-<commit>-<build time>/` directory (when
Hermes runs from its FUSE mount), stops app-owned backends, moves the new AppImage
into the same folder, and relaunches into the new version, which updates CLI links. A versioned file name such as
`HermesBundled-<version>-linux-x86_64.AppImage` gives way to the new version's
file name; a file name without a version number is kept.
The version you had stays in its folder with `-previous` added to its name until
the new version's window has opened and connected, then Hermes removes it. If the
new version cannot start, quit Hermes and open the `-previous` file to go back.
An ordinary quit does not install a pending download, and local builds without a
baked feed URL are replaced externally.

Store packages use the Store instead of either sideload feed. A broken or
unavailable update check must not be interpreted as "already up to date."
The application and its bundled base runtime update together; user data stays
outside the package. See [Desktop installation](../user-guide/desktop.md#install).

**Download sizes and update timing:** bundled updates split into network
download time (which depends on your connection) and local verification/swap
time. The sizes below are approximate and change between releases:

- **macOS:** a fresh DMG install is ~948 MB, and choosing **Update** in the
  app downloads the signed update ZIP (~983 MB in full). After the ZIP finishes
  downloading, Squirrel.Mac unpack, code-signature verification, and bundle
  swap take roughly **50 seconds** on Apple Silicon (measured on an M4 Mac)
  before the app relaunches.
- **Windows:** full per-architecture MSIX packages are ~1.89 GB (ARM64) to
  ~2.86 GB (x64). Windows App Installer and the Microsoft Store download only
  your host architecture and apply differential block updates between releases,
  so incremental downloads are typically smaller than a fresh install, followed
  by local package deployment.
- **Linux (AppImage):** full AppImages are ~1.88 GiB (`x86_64`) and ~1.72 GiB
  (`arm64`). In-app updates download only the changed blocks, using HTTP range
  requests against the AppImage's embedded blockmap, when the feed entry lists
  its `blockMapSize`; otherwise, or if that download fails, they fetch the full
  image. Either is followed by the new build's payload copy under `$XDG_DATA_HOME/hermes/bundles/`
  on its first FUSE-mounted launch.

#### One-off commit bundles

One-off commit bundles are separate from both release channels and from other
commit bundles. They share your Hermes home, so back up your data before
testing one. Their red icons show the short build SHA, also used in the
`hermes-<short-sha>` CLI command. They do not check for or install updates,
including through `hermes update` or `hermes update --check`. They explain:

> This build doesn't get updates. Ask the developer who gave it to you for a new build.

### Canary (nightly builds) [#canary-nightly-builds]

**Hermes Agent Canary** (`hermes-canary`) is the nightly preview of Hermes
Desktop. It installs alongside **Hermes Agent** ([Stable](https://hermesagent.com/),
`hermes`) without replacing it, even on Windows. Look for Canary's yellow icon
(dark yellow in dark mode). Each app keeps its own desktop state and update
feed. To switch channels, open the other app. You can't change a bundled
app's channel in Settings or with `hermes update --set-channel`.

:::warning[Back up your Hermes home before trying Canary]
Stable and Canary share your agents, configuration, and sessions. Canary can
change stored data in ways an older build can't read. **Reopening Stable does
not roll back your data.** Run [`hermes backup`](../reference/cli-commands.md#hermes-backup)
before you first open Canary. Keep the archive private because it includes
credentials.

The default home is `~/.hermes/` on macOS and Linux and `%LOCALAPPDATA%\hermes\`
on Windows, or the location set in `HERMES_HOME`. The backup covers
that home and its named profiles, not just the active one. It skips folders
that are symlinks or Windows junctions, so back up linked profiles separately.
On an older Windows installation that still keeps its data in
`%USERPROFILE%\.hermes\`, set it in PowerShell before running the backup:
`$env:HERMES_HOME = "$env:USERPROFILE\.hermes"`.
:::

Download it from the [Canary downloads page](https://hermes-assets.nousresearch.com/releases/canary/index.html).
Choose **Hermes Desktop** to run the agent on this computer. **Hermes Light** is
a smaller app that connects to an agent already running on another computer
or server. On Linux you can also add a local agent to it later. To install Hermes Desktop:

- **macOS (Apple Silicon, macOS 13 or later):** open the DMG and copy
  `Hermes Agent Canary.app` to Applications. In-app updates use the signed ZIP
  from `canary-mac.yml`.
- **Windows 11 22H2 or later (x64 or ARM64):** open
  [`canary.appinstaller`](https://hermes-assets.nousresearch.com/releases/win32/canary/canary.appinstaller)
  with Windows App Installer, which also delivers updates. Canary installs
  outside the Microsoft Store. The Store still manages updates for Stable if
  you installed it there.
- **Linux:** when AppImages are listed, download the `x86_64` or `arm64` image,
  [make it executable](./installation.md#desktop-packages-on-macos-windows-and-linux)
  and run it. The update feeds are `canary-linux.yml` and
  `canary-linux-arm64.yml`, respectively. Both builds must pass install and
  chat checks before they appear on the page.

Canary builds run nightly, but not every night produces a new download. If a
Stable release moves ahead of Canary's base version, a catch-up build can
arrive between nightlies. It updates Canary without switching you to Stable.

Desktop and the standalone CLI warn when another installation is using the
same agent. The warning doesn't prevent both apps from writing to it. Each app
shows its own post-update notices, but the last app to register `hermes://`
handles those links for both.

### Passive update notices

Pinned or noninteractive installations can disable passive CLI version and banner update checks:

```bash
hermes config set updates.check false
```

This suppresses both cached update notices and passive update-check network requests. The default is `true`. Explicit `hermes update --check` and `hermes update` still work; this setting does not control the Desktop application's updater.

### What happens during an update

For an admitted source checkout, `hermes update` runs these phases:

1. **Pre-update snapshot** — Hermes saves selected state files for every agent in that agent's `state-snapshots/` directory. These include pairing data, cron jobs, `config.yaml`, `.env`, and `auth.json`. Automatic quick snapshots skip individual files larger than 1 GiB. `updates.pre_update_backup` selects `quick`, `full`, or `off`. Full archives use the [backup exclusions](../reference/faq.md#hermes-backup-vs-hermes-profile-export). Recovery uses [Snapshots and rollback](../user-guide/checkpoints-and-rollback.md). Quick snapshots recover state files, not application code. The snapshot is best-effort: if it fails, the update prints a `⚠ Pre-update snapshot FAILED` warning and continues, and the receipt records `pre_update_backup` as a failed step (a deliberate `off`/`--no-backup` lands in the receipt's skips with its reason instead).
2. **Code update** — applies the configured source branch or stable release tag and updates submodules. On Linux and macOS every gateway running from this install is paused immediately before the first change to the checkout (see [Gateway downtime during an update](#gateway-downtime-during-an-update)); an update that has nothing to apply, or that fails before it changes the checkout, stops nothing.
3. **Syntax validation before and after the move + auto-rollback** — before moving the checkout, Hermes compiles the startup files the target lists in its `pyproject.toml` (`[tool.hermes] update-startup-files`: the files every `hermes` invocation imports at startup), and refuses the update if one is missing or fails to parse. After the pull it checks them again. If any fails (e.g. an orphan merge-conflict marker, an accidentally truncated file, a file a refactor dropped), Hermes rolls the install back so your shell stays bootable: it resets the checkout to the commit it ran before the pull (`git reset --hard <pre-pull-sha>`), or, when the update switched away from a detached checkout or a parked feature branch, returns there with `git checkout --detach <sha>` / `git checkout <branch>` (a branch it cannot check out again is restored detached at the same commit). Re-run `hermes update` once the upstream fix lands. Releases from before that list existed are checked against the running updater's own list, skipping files they do not have.
4. **Dependency preparation** — PM provisions required tools and prepares a complete Python environment from the new lock, existing extras, and enabled plugin requirements. It validates that environment before publishing its selection. A plugin never fails the update. A plugin that no longer fits the new core is moved from `plugins.enabled` to `plugins.disabled` in every agent that enables it. A memory provider keeps its `memory.provider` selection; while the plugin is disabled, Hermes uses built-in memory and says so at startup, in `hermes memory status` and in `hermes doctor`. That covers a `requires-python` that excludes Hermes's Python, a `manifest_version` newer than this Hermes supports, and dependencies that the resolver proves can't resolve alongside core and earlier plugins in config order, or that fail their own build. A download or network failure gets one retry and is disabled if it fails again. The update prints `⚠ Disabled plugin '<name>' in <home>: <reason>`, records it in the receipt's warnings and under `plugins.disabled_by_update` in that agent's config, and continues. The next update retries a plugin disabled by a download failure; one the resolver or its own build rejected is retried by the first update where the plugin or Hermes's dependencies have changed. Retries run after the enabled plugins have built, and turns it back on (memory provider included) once it fits, for example after the plugin ships a compatible release or Hermes fixes what broke it. A retried plugin never displaces an enabled one. A provider-only record is retried only while `memory.provider` still names it. To turn it back on sooner, run `hermes plugins enable <name>`. To keep it off, run `hermes plugins disable <name>`, which stops the retries. Updates before this behaviour could leave a plugin listed in both `plugins.enabled` and `plugins.disabled`, where it loads nowhere; `hermes doctor` reports that state, and `hermes plugins enable <name>` or `hermes plugins disable <name>` settles it. A `requires_hermes` range, or a plugin requirement on `hermes-agent`, that the running version misses never disables a plugin, because a source checkout without release tags can read as an older release. That plugin sits out instead (`⚠ Left plugin '<name>' … out of this update`), stays enabled, and rejoins once Hermes reports a version it accepts. A secondary agent whose config cannot be read sits out the same way until the config is fixed. Only a core that cannot build on its own fails this step.
5. **Config migration** — detects new config options added since your version and prompts you to set them
6. **Desktop rebuild (stage-and-swap)** — if the Hermes Desktop app was built from this checkout, it is rebuilt so the GUI matches the new code. The rebuild packs into a temporary staging directory next to `apps/desktop/release/`, verifies the staged app, and only then renames it over the previous build (on Windows a real-time scanner briefly holding `release/win-unpacked` is ridden out with a few short retries). A rebuild that fails at any point — corrupt Electron download, missing dependency, disk full — leaves the previous app untouched and launchable; the update prints a `⚠` line, still finishes the remaining steps (config migration, gateway restart) and exits 0 with a `build` follow-up in its receipt, and the next launch, `hermes update` or `hermes desktop --build-only --force-build` retries the rebuild. On macOS the rebuilt bundle is then copied (with `ditto`, signature intact) over a stale `/Applications/Hermes.app` or `~/Applications/Hermes.app`, so the copy Finder and the Dock launch matches the backend; an installed copy that is currently running is left alone and the update tells you to quit it and run `hermes update` again. If a copy an earlier update installed has since been removed (including dragged to the Trash), the update rebuilds it if needed, puts it back and says so, so Finder, the Dock and Spotlight find Hermes again; `hermes uninstall` removes the app for good. On Windows, when the update finishes from inside the Desktop app it would rebuild (the app completing an interrupted update at launch), the rebuild is skipped with a notice instead: Windows locks a running app's files, and stopping the app would end the update with it. The rest of the update completes; quit Hermes Desktop and run `hermes desktop` from a terminal, or use **Update now** in **Settings → About**, to rebuild and reopen it.
7. **Gateway auto-restart**: before any gateway starts, the update rewrites each agent's gateway service definition (systemd unit, stopped launchd job's plist, Windows launcher scripts) that no longer matches the updated install. On Linux and macOS, gateways paused for the update are started again as soon as the dependencies are prepared and those definitions rewritten, before the product builds; on Windows they restart after the builds. Any other running gateway is refreshed after the update completes. Service-managed gateways (systemd on Linux, launchd on macOS) restart through the service manager. Manual gateways are relaunched when Hermes can map their PID to an agent. Manually launched `hermes serve` / `hermes dashboard` backends are different: the updater leaves them running and asks their owner to restart them. See [Manual backend restart reminders](#manual-backend-restart-reminders). Backends owned by a running Desktop app remain the app's responsibility.
8. **Multiplex migration (multi-agent installs)** — once the fleet is verified on the new code, an install with two or more agents that still run **one gateway per agent** is folded into a single multiplexed default gateway when nothing blocks it (same as `hermes gateway migrate --multiplex --yes`); if a blocker exists (a bot token shared by two agents, a secondary agent binding a port with no `/p/<profile>/` ingress) the update prints the blockers with their fixes and changes nothing. Single-agent installs are never touched. See [Migrating from per-agent gateways](../user-guide/multi-profile-gateways.md#migrating-from-per-profile-gateways).

### Gateway downtime during an update

On Linux and macOS, `hermes update` stops every gateway running from this install right before it first changes the checkout, and starts exactly that set again on the new code once the dependencies are prepared (before the web UI, TUI and Desktop builds, which can take minutes). Your bots are offline for that window: typically the git update plus the dependency sync. Before this, a gateway kept running old code while git rewrote the files under it, and any module it imported lazily in that window came from the new code.

- The update prints one line naming what it paused (`⏸ Paused for the update: hermes-gateway.service`) and one when it is back (`▶ Restarted paused gateway(s): …`).
- systemd units and launchd agents are stopped and started through systemd/launchd, so the service manager cannot restart them on old code mid-update. A gateway you started by hand (`hermes gateway run`) is drained and then started again in the background from the same command line and Hermes home; its output goes to `logs/gateway-update-resume.log` in that home instead of your terminal.
- `/update` from chat survives the pause: when the update runs inside the gateway's own systemd unit, it first moves itself into a scope of its own. A prompt asked while the gateways are paused takes its default immediately, because no gateway can relay it.
- The paused set is recorded in the Hermes home before the first stop. If the update is killed, the next `hermes` command (or `hermes update`) starts exactly those gateways again. A failed update that never changed the checkout restarts them on the old code. If the dependency sync fails after the checkout moved, they restart on the new code with the previous dependencies (the ones a `hermes` command runs on while its sync keeps failing), and the update says so before restarting them. They stay on those dependencies until they restart, even after a later `hermes update` finishes the sync: run `hermes update` again, then `hermes gateway restart`.
- A gateway the updater cannot stop through its supervisor (an s6 or custom systemd unit, `--external-supervisor`, a launchd job that started this update) is left running and refreshed after the update, as before.
- `--no-gateway-restart` stops nothing; you manage the gateways.
- `hermes update --force` (Linux and macOS) skips the wait for in-flight work. Each gateway is stopped at once and prints one `⏹ <gateway>: stopped by --force, interrupting N unit(s): …` line naming the chat turns, cron jobs and background delegations it was running. Those are interrupted (background delegations as resumable) and its tool and background processes are stopped; a gateway still alive about 12 seconds later is killed, and the background processes it recorded are stopped for it (`⏹ <gateway>: also stopped N background process(es) it left behind`). The update then runs and the gateways start again on the new code as usual. If a stop still has not finished after the kill (a systemd stop job still running, or a process that survives SIGKILL), the update stops before changing the checkout and names the unit or PID to check; nothing is started behind that stop, and the next `hermes` command restarts the stopped gateways once it has finished.
- The pause never blocks an update, apart from the unfinished `--force` stop above. If it cannot list, record or stop the gateways, it restarts anything it stopped, says so, and the update continues the way it did before the pause existed: gateways run through the swap and are restarted afterwards.

Windows already paused its gateways before the update (they lock files the dependency sync replaces) and restarts them once the update completes, after the builds.

### Upgrading to the gateway-owned session runtime

From this release one gateway per host owns every local session (CLI, TUI, Desktop,
API, ACP, cron, agent chat). What an existing install sees on its first update:

- **`cron.bot_chat_delivery_timeout_seconds` is retired.** Agent chat deliveries are
  admitted to the target agent's running gateway and tracked by receipt; there is no
  cron-side turn left to time out. Config migration v51 removes the key with a one-time
  note (also from an unversioned `config.yaml`). Without a running gateway the run is
  recorded `delivery_failed`; it is not redelivered automatically.
- **Legacy agent chat pending records** (`cron/bot_chat_pending/*.json`, left by the
  retired `hermes chat` delivery lane) are handed to the target's live owner on later
  scheduler ticks under their own IDs. A `claimed` record was an uncertain CLI turn and
  is never resent. Records are kept with their final status as evidence.
- **Work interrupted by the cutover restart is never replayed.** On the first gateway
  start, an input that was mid-turn (`started`) and any managed worker that was running
  become `unknown`; queued inputs behind it wait. Inspect the session, then acknowledge
  with `/discard <admission_id>` in `hermes chat` (or the Desktop/TUI equivalent), or from a
  script with `hermes sessions discard <session> --yes`, before later inputs run. A cron delivery a gateway had claimed but not finished is likewise
  fenced `unknown` and recorded `delivery_failed`.
- **A gateway from v2026.8.19 or older is not replaced for you.** It cannot say what it is still
  running, so the Desktop app and `hermes chat` leave it alone and show the command to run once its
  work is done: `hermes gateway stop`, or `hermes gateway uninstall` when a login service runs it.
  Then open Hermes again. To start the current gateway at login, turn **Settings → System → Startup
  → Run Hermes in the background at login** off and on again.
- **Rolling back is unsupported once the new gateway has written `state.db`.** See
  [Rolling back to an older release](#rolling-back-to-an-older-release).

### Rolling back to an older release

An older release cannot run on a `state.db` the gateway runtime has written. Each place
that could do it refuses instead of corrupting history:

- **`hermes update`** refuses a target (`--branch`, a channel switch, a pinned release)
  that predates the gateway runtime while any agent's `state.db` holds gateway runtime
  history. It stops before touching the checkout, lists the affected stores and the way
  back.
- **An older release run on the upgraded store** (a hand `git checkout` of an old tag)
  cannot delete or prune sessions with gateway runtime history. `hermes sessions delete`
  and `prune` stop with `Refused to delete a session that has gateway runtime history`.
  Older releases still print this inside a traceback, and `prune` rolls back its whole
  batch.
- **A running gateway** whose checkout is moved back to such a release stops itself
  within about 30 seconds, so the older release can start its own.
- **A gateway starting on a store a newer release marked as holding work this release
  cannot read** (a saved-state feature it does not know) refuses to take the store over
  before it recovers, replays or runs any of that work. For the launch profile the boot
  fails with `incompatible_saved_state` and names the blocking features; a served secondary
  profile is parked and the others are served. Desktop, the TUI and the CLI name this reason
  when they cannot start the gateway. Go back to the newer release to finish or
  cancel that work, or restore the pre-update state as below.

To go back anyway, restore the state from before the update instead of running the
older release on the upgraded database:

1. `hermes gateway stop`
2. Check out the older release.
3. Restore the newest pre-update snapshot (`/backup snapshot restore <id>`), or a full backup
   taken with `hermes update --backup` (`hermes import <backup.zip>`). Quick snapshots
   skip a `state.db` larger than 1 GiB; large stores need the full backup.

Sessions and messages created after the update are not in that snapshot.

### Why the gateway restart can take a while

The restart happens when the gateway is idle: the running gateway keeps serving normally (new turns, background-process notices and background-subagent completions all still run) and exits at the first moment no work is in flight (chat turns, cron jobs, API runs, background subagents, notify-watched background processes). Live work is never interrupted on a timer: every `agent.restart_after_turn_timeout` seconds (30 minutes by default) the gateway logs a warning naming what it is still waiting on and keeps waiting; only a forced restart stops it. While that wait is in progress the updater prints, every 30 seconds, what the gateway is still holding for — for example:

```
  → hermes-gateway: draining (up to 1875s)...
  ⏳ still waiting for idle — 1560s left of this wait (live work is never interrupted; past it the gateway keeps its restart pending)
     waiting on 1 active work unit(s):
       • cron job 6ba19dab68df (nightly-scout) in external worker pid 573597, running 6m40s
     finish or kill the work above to restart now, or `hermes update --force` to stop it now
```

Chat turns show their session key, model and current tool; cron jobs show the job id, name and the process running them (an external restart-safe worker on systemd installs, otherwise the gateway itself). `hermes gateway status` lists the same units while the gateway is draining. To stop waiting, finish or kill the listed work, or start the update with `hermes update --force`, which stops every gateway at once and interrupts that work (see [Gateway downtime during an update](#gateway-downtime-during-an-update)). A second `hermes update --force` cannot cut short an update that is already waiting: that update holds the update lock, so the second one is refused until it finishes.

On Linux and macOS the update also waits like this before it changes any files. During that first wait you can still open Hermes in a terminal: it connects to the running gateway as usual. Once the files are about to change, new connections are refused until the update finishes. The Desktop app is the exception: on the computer being updated it stays closed until the update is done.

The updater's wait is bounded (the `draining (up to …)` figure), the work is not: when that wait runs out on a gateway that is still doing work, the updater and the gateway restart command leave it running and print one line naming what it is still doing. The gateway keeps its restart pending and exits at its first idle moment; its service (systemd, launchd or an external supervisor) then starts it on the new code, and the update's fleet check lists it as `restart pending`, not stale. A gateway started by hand with `gateway run` exits the same way and needs starting again. The pre-swap pause works the same way: it stops nothing that is still working and the update carries on without the pause.

Wedged work does not hold the restart: a chat turn idle past `agent.gateway_timeout`, or a cron run older than the scheduler's in-flight allowance (`max(2 × the job's interval, cron.inflight_max_minutes)`, 30 minutes by default), is excluded from the wait and interrupted by the restart instead.

Work that outlives the gateway does not hold the restart either: a cron run already handed to a worker in its own systemd scope (`systemd-run --user --scope`, the normal case on a systemd install) keeps running when the gateway stops, and its result is delivered from the durable queue by whichever gateway comes up next — so the restart proceeds instead of waiting up to the full cap. A worker that could not get its own scope (no reachable user D-Bus session, see `cron.require_restart_safe_scope`) stays in the gateway's cgroup and is still awaited, because the restart would kill it mid-run.

### Missing Windows updater files

If the maintained updater script is missing (for example after antivirus quarantine), the legacy update forwarder fails instead of reporting a successful hand-off. Repair the installation and review the security software's quarantine report before retrying; do not disable antivirus protection. Before reporting success, the maintained updater checks the CLI import, Windows executable header, ASAR header and packaged main entry, readable renderer HTML with a local module entry, initial module files, and current build stamp. These are minimum artifact checks, not a full dependency audit or an application/backend launch test. Missing Python is reported before waiting for Desktop shutdown; dependency repair is still allowed to run as part of the update. Electron checks maintained handoff prerequisites before stopping backends when that layout is present; genuine legacy-flat updater layouts remain supported, so not every missing updater file is detected before backend shutdown.

On Windows, a Desktop reopened during packaging is stopped again immediately before the staged build is promoted. This cleanup is restricted to executables inside that checkout's Desktop release tree; unrelated installations are not stopped. A remaining lock still makes staged promotion fail rather than bypassing the rename error.

### Fetch fails with `not a git repository`

`hermes update` stops with "This Hermes checkout's git data is damaged" when the install's `.git` folder is still there but git no longer accepts it: a lost or empty `HEAD`, or a `.git` file pointing at a folder that is gone. A killed update, a crash mid-write, or a sync or antivirus tool touching `.git` can leave it that way. No update can fetch on such a checkout. Gateways the update paused are started again on the unchanged code, since nothing was written.

Run the installer again to repair it. It moves the damaged checkout aside as `hermes-agent.broken-<timestamp>` (nothing is deleted) and clones fresh; your config, sessions and other data live outside the checkout and are kept. The error prints the exact command for your checkout. For the default location it is:

- Linux / macOS / WSL2: `curl -fsSL https://hermesagent.com/install.sh | bash`
- Windows (PowerShell): `iex (irm https://hermesagent.com/install.ps1)`

A checkout installed somewhere else needs its directory passed again (`bash -s -- --dir <path>` on Linux/macOS, `-InstallDir <path>` on Windows), as in the printed command; without it the installer repairs the default location instead.

Once Hermes works again you can delete the `.broken-*` folder.

### Fetch fails with `should_include_obj should only be called on existing objects`

Git 2.53 and newer can crash while fetching into a partial clone when some of its pack files lack a
`.promisor` marker. That happens when a filtered fetch turned a full or shallow clone into a partial
one, or when markers were lost. `hermes update` marks those packs and retries the fetch once, and
an installer rerun marks them before it fetches. An install whose own updater predates that fix
can't fetch it: rerun the installer, or mark the packs by hand (with Hermes closed) and update again.

The checkout is `hermes-agent` under your Hermes home (`~/.hermes`, or `HERMES_HOME` when set;
on Windows `%LOCALAPPDATA%\hermes` unless `HERMES_HOME` is set).

```bash
# macOS / Linux
repo="${HERMES_HOME:-$HOME/.hermes}/hermes-agent"
for p in "$repo"/.git/objects/pack/pack-*.pack; do [ -e "${p%.pack}.promisor" ] || : > "${p%.pack}.promisor"; done
```

```powershell
# Windows
$repo = Join-Path ($(if ($env:HERMES_HOME) { $env:HERMES_HOME } else { "$env:LOCALAPPDATA\hermes" })) 'hermes-agent'
Get-ChildItem "$repo\.git\objects\pack\pack-*.pack" | ForEach-Object {
  $m = [IO.Path]::ChangeExtension($_.FullName, '.promisor')
  if (-not (Test-Path -LiteralPath $m)) { New-Item -ItemType File -Path $m | Out-Null }
}
```

The checkout stays a partial clone. Don't remove `remote.origin.promisor` / `partialclonefilter` to
get past the crash: objects that only release tags or update backups reach were never downloaded,
so a non-partial checkout then fails `git gc` with `bad tree object`. If you already did, fetch the
missing objects and check that none are left before turning automatic cleanup back on:

```bash
git -C "$repo" rev-list --objects --missing=print --all | grep '^?' | cut -c2- | git -C "$repo" fetch -q --no-tags --stdin origin
git -C "$repo" rev-list --objects --missing=error --all >/dev/null && echo complete
```

```powershell
git -C $repo rev-list --objects --missing=print --all | Where-Object { $_.StartsWith('?') } | ForEach-Object { $_.Substring(1) } | git -C $repo fetch -q --no-tags --stdin origin
git -C $repo rev-list --objects --missing=error --all | Out-Null; $LASTEXITCODE   # 0 = complete
```

### `.git` keeps growing in a partial clone

The installer's checkout is a blobless partial clone: every commit and directory listing is local,
and git downloads file contents on demand, each on-demand download written as its own small pack.
Installers from late September 2026 made treeless (`--filter=tree:0`) clones instead. git asks for
a missing tree without saying which ones it already has, so a treeless checkout downloaded complete
directory snapshots again on every checkout and path-filtered history walk. `hermes update`
converts such a checkout once, as its first step after pulling the new code and before the
dependency work: one `git fetch --refetch --filter=blob:none` brings every commit and tree (about
120 MB), and later updates stop re-downloading them. Re-running the installer over such a checkout
converts it the same way. If that fetch fails, the update prints a warning, carries on, and retries
the conversion next time.

A Hermes Desktop built before the conversion existed runs path-filtered history walks every few
minutes, so on a treeless checkout it could fill a disk with pack files (one report reached 434 GB)
and keep going after a failed update. To recover when that already happened:

1. Quit Hermes Desktop, then end any leftover `git rev-list`, `git maintenance` or
   `git commit-graph` processes; quitting the app does not stop them.
2. If the disk is completely full, delete the abandoned transfer files to get room back:
   `rm -f "$repo"/.git/objects/pack/tmp_pack_*` (Windows: delete `tmp_pack_*` in
   `.git\objects\pack`). Each update also removes them on its own once no git process is running.
3. Run `hermes update`. It converts the checkout first, then cleans the pack pile down over this
   and later updates as described below.

If `hermes update` itself cannot start, the conversion by hand is:

```bash
git -C "$repo" fetch --refetch --filter=blob:none origin
git -C "$repo" config remote.origin.partialclonefilter blob:none
``` `hermes update` and `hermes update --check`
set `maintenance.commit-graph.enabled`, `gc.writeCommitGraph` and `fetch.writeCommitGraph` to
`false` in that checkout, because a commit-graph write over commits the graph has not seen yet
downloads every one of their trees. Leave those settings alone, and leave `gc.auto` at its
default so git's own automatic gc can still fold packs.

Hermes keeps the commit-graph current itself, because without one every version lookup walks the
whole history: each `hermes update` (after the new code is in place) and each `hermes -w` launch
update a missing or day-old graph in the background, at most once every 6 hours, with
`git commit-graph write --reachable --split --no-changed-paths`, which reads commits only and never
downloads a tree. The update does not wait for it, and a write still running after 10 minutes is
stopped (asked to exit first, so git removes its own lock). A failed or stopped write is logged to
`logs/agent.log`. A checkout that is a linked worktree or submodule refreshes the graph of the
repository it shares objects with. A repo with `core.commitGraph=false` in its own, your global or
the system git config is left without a graph. A
`commit-graph.lock` or `multi-pack-index.lock` that a killed git left behind is removed by the same
stale-lock sweep as `index.lock` once it is 10 minutes old and no git process of any form (`git`,
`git-commit-graph`, `git.exe`, ...) is running; when Hermes cannot list running processes, no lock is
removed. In a repo you
launch `hermes -w` from, only those object-store locks are swept, never `index.lock` or `HEAD.lock`.

Each `hermes update` also spends at most 60 seconds cleaning those packs up, picking up where the
previous update stopped. It deletes packs whose every object is also stored in another pack, then
merges the smallest remaining packs while there are more than 50. Nothing stored locally is ever
lost, and nothing depends on GitHub still serving it. Packs that a killed `git fetch` left pinned
with a `.keep` file are included; git's own repack never touches those. To fold
everything at once by hand instead (with Hermes closed; on a large checkout this is a full repack
that can run for many minutes):

```bash
git -C "$repo" -c gc.writeCommitGraph=false gc --auto
```

### Updating against a non-default branch: `--branch`

`--branch NAME` is a one-run override that updates against a branch tip
instead of the selected channel:

```bash
hermes update --branch release-candidate
hermes update --check --branch experimental   # preview behindness only
```

If your local checkout is on a different branch, Hermes auto-stashes any uncommitted work, switches HEAD to the target branch, and then pulls. Branches that don't exist locally are auto-tracked from `origin/<name>` (`git checkout -B <name> origin/<name>`). Branches that don't exist anywhere fail cleanly — your stashed changes are restored before exit so you're never stranded in a weird state. The `main`-only fork-upstream sync logic is automatically skipped on non-`main` branches.

### Checkout parked on a feature branch

If the source checkout was left sitting on a feature branch (by tooling, a worktree experiment, or a manual checkout), `hermes update` switches it back to the update target automatically whenever the working tree is clean:

- **Branch fully merged** (every commit already contained in `origin/main` — `git cherry` reports nothing unmerged): the update says so — `Checkout was parked on '<branch>' (fully merged) — switched back to main` — and stays on `main` afterwards.
- **Branch has unmerged commits** but the tree is clean: the update still switches to `main` so the update can proceed — this is what non-interactive callers (the desktop update button, gateway `/update`, cron) rely on, since they have no way to resolve a skip. Your commits are untouched: `git checkout` never discards committed work, and the update prints a loud notice naming the branch and commit count, plus the `git checkout <branch>` command to pick the work back up later.

If you *deliberately* run a custom branch (local patches maintained on top of main), set `updates.parked_branch_strategy: update_in_place` in `config.yaml`. The update then merges `origin/main` **into** your branch instead of switching away from it — the checkout never moves, your commits survive, and the running code advances. Fast-forward when possible; on divergence a true merge behind a `pre-update-<stamp>` safety tag, stopping cleanly (nothing changed) on conflict. `hermes update --switch-branch` overrides back to the switch path for one run — useful on a deep feature branch that must not accumulate update-driven merge commits.

When the parked branch has **uncommitted changes** (dirty tree), Hermes does **not** touch it. The code update is marked **SKIPPED** with a loud warning naming the branch, how far behind `origin/main` it is, and the exact commands to resolve — instead of pretending the update succeeded. The completion line always shows the actual branch and HEAD (`✓ Update complete! [main @ 30fcf9580]`) so drift is visible at a glance. Set `updates.auto_switch_parked_branch: false` in `config.yaml` to disable the auto-switch entirely (the skip warning still fires).

### Local commits on the target branch

Commits made directly on the update target (`main`) stop fast-forwards once upstream moves, and the checkout cannot tell them apart from an upstream force-push, so the update resets `main` to `origin/main`. Before the reset it saves the old HEAD as `refs/hermes-update-backups/diverged-main-<stamp>-<sha>` and prints that ref along with how many commits leave the branch. `git log origin/main..<ref>` lists them; `git branch <name> <ref>` or `git cherry-pick` brings them back. Re-running the installer over an existing checkout (`install.sh` / `install.ps1`, which desktop bootstrap does) writes the same refs. Whenever `hermes update` writes one, it keeps the ten newest per kind and drops any older than 30 days. To carry patches across updates, keep them on a custom branch with `updates.parked_branch_strategy: update_in_place` instead.

### Local changes on non-interactive updates

When you run `hermes update` in a terminal, Hermes stashes any uncommitted source-tree changes, pulls, then **asks** whether to restore them — exactly as it always has. Nothing changes for interactive updates.

The autostash only ever covers *source-tree* changes. On a **flat install** — where the git checkout root is also `$HERMES_HOME` (for example an install made with `HERMES_INSTALL_DIR=$HERMES_HOME`, or one created by an older installer) — the agent's runtime state (`state.db` and its WAL/SHM sidecars, `state-snapshots/`, `backups/`, `sessions/`, `cron/jobs.json`, the `cron/*.db` stores, `config.yaml`, `auth.json`, `memories/`, lock/pid files, …) lives inside the checkout as untracked files. Those paths are git-ignored, so the autostash never touches them and the running gateway keeps its database through the update. If you keep other untracked files in a flat install's root, move them out of the checkout or add them to `.git/info/exclude`; anything untracked and not ignored is swept into the autostash like a source edit.

When the update runs **without a terminal** — from the desktop/chat app's "Update" button or a gateway-triggered update — there's no prompt to answer. The `updates.non_interactive_local_changes` setting decides what happens to your stashed changes:

```yaml
# ~/.hermes/config.yaml
updates:
  non_interactive_local_changes: stash   # default: keep + auto-restore
  # non_interactive_local_changes: discard  # throw local source edits away
```

- `stash` (default) — auto-stash, pull, then auto-restore your changes on top of the updated code. Nothing is lost; if a restore hits conflicts they're preserved in a git stash for manual recovery.
- `discard` — auto-stash and drop the stash after the pull, so the update always lands on a clean tree. Use this only on machines where you never intend to keep local edits to the Hermes source. It stash-drops (not `git reset --hard` + `git clean -fd`), so ignored paths like `node_modules`, `venv`, and build outputs are never touched.

In the desktop app this is **Settings → Advanced → In-App Update Local Changes**.

**Desktop updates never auto-restore.** The desktop updater invokes `hermes update --keep-stash`: local source edits are still stashed so the update can proceed, but they are **not** re-applied afterward — they stay parked in `git stash` and the update log prints the exact `git stash apply <ref>` command to bring them back. This prevents local edits from silently riding along across desktop updates and breaking the freshly updated install. (`non_interactive_local_changes: discard` still wins if you've opted into discarding.) To restore parked changes manually:

```bash
cd ~/.hermes/hermes-agent   # or your install root
git stash list --format='%gd %H %s'   # find the hermes-update-autostash entry
git stash apply stash@{0}
```

You can pass `--keep-stash` to a terminal `hermes update` too if you want the same never-reapply behavior interactively.

### Update from a configured git repository

`updates.repository_url` is opt-in. The key takes effect only when it is set to a URL or a non-empty list of URLs. `updates.repository_type` is `git` by default and has no effect unless the URL is set. The type applies to every entry in a list.

- Missing, `null`, empty, whitespace-only, or an empty list: `hermes update`, `hermes update --check`, and the version notice behave as they do today. Remotes, git commands, and prompts stay the same. Hermes does not write this key into `config.yaml` and does not contact another host.
- A list is tried in order. Every entry is validated before any network access. One bad, non-string, or blank entry stops the update and names that entry's position. Exact duplicates after normalisation are ignored. A normal clone URL ending in `.git` works with type `gitlab`. Hermes probes each entry with `git ls-remote` and moves to the next entry only when the source is unreachable: DNS failure, connection refused or reset, timeout, or HTTP 5xx. Authentication failure, TLS certificate failure, SSH host key failure, HTTP 404, and any error that cannot be classified stop the update. The first reachable entry is the source for the whole run, including a mirror that is behind. Hermes does not compare freshness and does not ask another source. If that source fails after it was selected, the update stops. If every entry is unreachable, the update stops and lists each entry with its reason. GitHub is contacted only when a GitHub URL is listed and is the selected source.
- A valid `https://` or SSH URL (`ssh://` or `git@host:path`): a git checkout updates from that repository, including a GitLab mirror with nested groups or a custom port. The branch fetch, the shallow-history fill, the release-tag refresh, and the downgrade guard all use that repository. A partial clone's later lazy object fetch also uses it for that process. Hermes redirects the stored `origin` URL with a process-only `insteadOf` rule, so `.git/config` stays unchanged and the stored URL is what confirmation reads. Stable and canary releases are read from tags on that repository, not from the GitHub API. If the mirror has no matching tag, or the repository cannot be reached, the update stops with an error and does not fall back to GitHub. If the downgrade guard cannot read the target from local objects or the configured repository, it keeps its existing unknown handling and does not ask GitHub.
- Remove the key later: the next update uses the default flow again. Hermes does not rewrite `origin`, so no GitLab remote is left behind.

Only `https://` and SSH are accepted. `http://`, `git://`, `file://`, and other git helpers are refused, and credentials must not be embedded in the URL. Use a git credential helper or SSH keys. TLS verification stays on; a private CA uses git's own `http.sslCAInfo` or the existing CA settings. The first time the source differs from `origin`, Hermes shows the URL and asks for confirmation. A non-interactive run needs `--yes`.

Confirmation is remembered per source URL in the Hermes home file `.update_repository_accepted`, one URL per line. A file written by an earlier version, with a single URL, still counts for that URL. Choosing a later list entry that is not already in that file needs the same prompt, or `--yes`. A non-interactive run without `--yes` stops rather than using an unconfirmed fallback. The version notice uses the same selection, stays within the probe timeout, and prints nothing when no listed source can be used.

`git` accepts an https or SSH clone URL from any git server. `gitlab` also accepts a pasted project page: Hermes strips a trailing slash, a query or fragment, and a `/-/...` suffix such as `/-/tree/main`, keeps nested groups and custom ports, and does not take the branch from that page. The confirmation shows the normalised clone URL. Set `repository_type` to `gitlab` before saving a project web URL. Any other type, when a URL is set, stops and names `git` and `gitlab`.

```yaml
# ~/.hermes/config.yaml — sandbox that can reach a GitLab mirror, not GitHub
updates:
  repository_type: gitlab
  repository_url: "https://gitlab.example.com/platform/mirrors/hermes-agent/-/tree/main"
```

```yaml
updates:
  repository_url:
    - https://gitlab.example.com/team/hermes-agent.git
    - https://github.com/NousResearch/hermes-agent.git
```

```bash
hermes config set updates.repository_url "git@gitlab.example.com:platform/mirrors/hermes-agent.git"
hermes update --check
hermes update --yes
```

This setting covers the git checkout update only. Packaged desktop updates still download signed artifacts from the official feed. A sandbox still needs its own mirrors for anything else the update installs, including PyPI, npm, uv, and Node, plus the release host used by preview channels.

### Unattended updates: `--yes`

`hermes update --yes` (or `-y`) runs without stopping at any prompt, which is what you want for a script or a cron job. It applies the config migration (skipping API-key entry; run `hermes config migrate` afterwards to fill those in), skips the fork-upstream prompt without adding a remote, and handles local source changes the same way as a non-interactive update: `updates.non_interactive_local_changes` decides whether they are restored or discarded.

### Preview-only: `hermes update --check`

`hermes update --check` compares the checkout with the selected channel's
target (the latest stable release by default, `origin/main` on the main channel)
without applying code, installing dependencies, or restarting gateways. The
comparison can fetch Git metadata; it is not a promise of zero filesystem writes.
Package-owned installs report their external update method.

### Fleet preview: `hermes update --plan`

Before updating a machine that runs several agents or services, run `hermes update --plan`. It prints the install kind, running Hermes services across agents, their supervisors and running code versions, and the restart mechanism for each service. Manually launched `hermes serve` / `hermes dashboard` backends appear with their recorded bind endpoint, but restart is deferred to their owner; the updater does not stop or relaunch them. Image- or package-managed installs report the external update command instead. The plan is read-only and safe on a live fleet.

The same inventory is embedded in every real update's receipt (`~/.hermes/logs/update_receipts/`), so after an update you can compare what the updater saw against what it did.

### Update receipts and the fleet version check

Every `hermes update` run writes a machine-readable receipt to `~/.hermes/logs/update_receipts/` (last 20 kept; `latest-update.json` always points at the most recent update, while `latest.json` names the newest receipt of any kind, a PM sync included): the pre-update fleet plan, each step taken, anything skipped and why, the gateway restart outcome, and the final fleet version matrix. The SQLite runtime repair is one of those steps (`sqlite_runtime_repair`): a failed repair records the actual reason (for example the `uv sync` error) and the SQLite version pair, a deferred or not-applicable repair lands in the skips with its reason. After the restart phase the updater compares each live gateway's running code against the freshly updated checkout and prints a per-agent matrix — a gateway still serving pre-update code is reported loudly with the exact restart command and recorded as a `gateway_restart` follow-up in the receipt; the code is already in place, so the update still exits 0, and every later command warns until the fleet serves the new code, so a mixed-version fleet is never silently healthy. Both `--plan` and the fleet check ask each running gateway directly over its local control socket (`gateway.sock` in the agent's data directory, a named pipe on Windows) when available, so version and supervisor information comes from the gateway itself; gateways from older versions are still discovered through their state files as before.

A multiplexed default gateway is one process serving several agents, so it appears once in the matrix and vouches for every agent in its `served_profiles` record. The same coverage clears the "A previous `hermes update` pulled new code but did not restart running gateways" hint: once that gateway (or, after a manual `git pull`, every gateway an update restarted) runs the current code, `hermes gateway restart` is enough — the hint no longer waits for the next `hermes update` to write a fresh receipt. The same is true of the restart obligation left by an update that died before recording which gateways it owed (or by an older updater that never recorded them): once every live gateway runs the current checkout, the obligation is retired and the hint stops. On a host that runs no gateway at all (the Desktop app alone), it is retired once no agent has a gateway that went away without a clean stop and every running backend is restarted by its own supervisor or has its own reminder. That obligation is recorded once per HOST, in the cross-agent rendezvous directory (`$HERMES_GATEWAY_LOCK_DIR`, else `$XDG_STATE_HOME/hermes/gateway-locks`) as `host-update-restart-<install key>.json` (one per installation, so a second Hermes checkout for the same user keeps its own; an older release's unkeyed `host-update-restart.json` is honoured and cleared only by an installation that has no record of its own, so another checkout still on that release keeps its debt), so every agent's CLI sees the same one: `hermes -p coder update` and `hermes -p writer update` restart the shared multiplexed gateway once between them, not once each. An obligation left behind by an older per-agent updater (`fleet_restart_pending` in one agent's Hermes home) is still read and cleared. An update whose pre-update plan found no gateway at all owes nothing and leaves no breadcrumb. A backend supervised by Desktop, systemd or launchd is restarted by its supervisor and never blocks this settlement; only a manual backend whose reminder could not be saved keeps the obligation open.

### Manual backend restart reminders

After updating, ask the owner of each manually launched backend to relaunch `hermes serve` or `hermes dashboard`; reconnect Desktop for an SSH backend. Restarting gateways alone does not refresh these processes.

For a verified live backend, the updater saves a reminder before recording its restart as `deferred`. This allows the update to complete if the remaining checks pass. An unknown process identity cannot qualify for fresh deferral.

Reminders live in `serve_restart_pending/` under the active Hermes home, separately from rotating update receipts. Each reminder identifies a process by PID and creation time. Startup warnings retain it while that process is alive or its liveness is unknown, and remove it only when that exact process is confirmed gone. A later update or a healthy gateway does not remove it.

If saving fails, Hermes warns and carries the unsaved obligation into later receipts for retry. Check storage permissions and free space, and restart the backend as instructed. If both reminder and receipt storage fail, durable retention cannot be guaranteed.

### Automated updates from inside the gateway: `--no-gateway-restart`

An update launched *by* the gateway (a cron job, the Desktop updater, any automation that is a
child of the gateway process) cannot survive its own fleet restart: the gateway drains on
`SIGUSR1` and systemd's `KillMode=mixed` then kills everything left in the cgroup, updater
included. `hermes update --no-gateway-restart` runs the full pipeline (pull, dependencies,
Node workspaces, web UI, maintenance) and skips only the restart and fleet verification; on Linux
and macOS it also skips the pause before the checkout changes, so nothing is stopped. The
pending-restart marker is kept, so the next CLI start warns and the next normal `hermes update`
(or `hermes gateway restart`) catches the fleet up. Pair it with a separate restart step, for
example a timer 10–15 minutes after the update job. The receipt records the deferral; a stale
fleet caused only by the deferral does not make the update `partial`.

### Interrupted gateway restarts

If an earlier update pulled code but did not finish restarting the fleet, the next `hermes update` retries even when the checkout is already current. An empty process scan does not prove recovery: failed systemd units and installed launchd jobs may have no live PID. If discovery or restart fails, or a requested service cannot be verified active, the marker stays pending: the update still exits 0 (the new code is in place), prints a `⚠` line and a `gateway_restart` follow-up in its receipt, every CLI start warns about the owed restart, and the next `hermes update` retries it. Recover the affected services with the printed commands, or rerun `hermes update`.

A failed historical receipt alone does not prove that gateways are still stale. Startup and gateway-status warnings, as well as update catch-up, check for a live successor on the current checkout for every gateway agent recorded in that receipt. A manual gateway restart can settle receipt-only advice without rewriting the historical outcome. Manual backend obligations must first transfer to their separate reminders.

A pending restart marker records its own pre-update runtime inventory and target commit. Recovery checks that inventory, never an older receipt's inventory. Settlement requires a nonempty verified current fleet, a successor at the target commit for every recorded gateway agent, and successful handling of any identified manual backend obligations. A manual backend that is still alive or whose liveness is unknown needs a saved reminder; a confirmed exited process needs no reminder. Missing gateways, unsupported runtimes, or failed reminder writes keep the marker pending.

Legacy markers without an inventory, and malformed or unsupported inventories, cannot be automatically cleared by startup or catch-up reconciliation. Restarting all visible gateways is not enough to establish what that update owed. The warning remains until a later update completes with a new marker containing its own inventory and settles successfully.

### Full pre-update backup: `--backup`

For high-value agents (production gateways, shared team installs) you can opt into a full pre-pull backup of `HERMES_HOME` (config, auth, sessions, skills, pairing):

```bash
hermes update --backup
```

Or make it the default for every run:

```yaml
# ~/.hermes/config.yaml
updates:
  pre_update_backup: full
```

`updates.pre_update_backup` has three modes:

- `quick` saves the selected state files described above. This is the default.
- `full` adds a zip archive with the [backup exclusions](../reference/faq.md#hermes-backup-vs-hermes-profile-export). Large data directories can take several minutes.
- `off` disables pre-update backups. `--no-backup` selects this mode for one run.

Legacy boolean values remain supported: `true` means `full`, and `false` means `off`.

:::tip[Moving to a new machine instead?]
Update backups protect an in-place update. If you're migrating your whole setup to different hardware, use `hermes backup` + `hermes import` instead — see [Exporting Hermes to another machine](../reference/faq.md#exporting-hermes-to-another-machine) and [`hermes backup` vs `hermes profile export`](../reference/faq.md#hermes-backup-vs-hermes-profile-export).
:::

### Windows process ownership and dependency changes

Windows can hold executable and native-extension files open while processes run.
PM therefore prepares dependency generations separately instead of replacing
imported libraries in place. A running process keeps its current imports until
it restarts.

Follow any blocker diagnostic for the specific process and installation. Do
not kill every process named Python or Hermes. Source updates and MSIX package
replacement have different owners and shutdown requirements.

On Windows, `--force` also lets the update proceed when another `hermes.exe` is
detected, and `--force-venv` mutates the venv while other processes hold it.
Neither is a normal update instruction or a guarantee that an OS file lock can be
bypassed. Inspect `hermes update --plan`, the update log, and `hermes pm status`
before retrying a failed update.

To see exactly which processes are holding the install's Python environment,
run `hermes update --list-venv-holders`. It changes nothing: it prints the
processes the update would refuse on as a JSON list of `{pid, exe, argv, kind}`
entries (`kind` is `gateway`, `backend` for a Desktop backend,
`hermes:<subcommand>`, or `python`) and exits `0` when the environment is free
or `3` when holders are present. A scheduled update can stop exactly those
processes and retry. On Linux and macOS the list is always empty.

### Recommended Post-Update Validation

After a source update, run the following diagnostics. For a bundled app, use
its About page and backend health instead of Git commands inside the package.

1. `git status --short` — if the tree is unexpectedly dirty, inspect before continuing
2. `hermes doctor` — checks config, dependencies, and service health
3. `hermes --version` — confirm the version bumped as expected
4. If you use the gateway: `hermes gateway status`
5. `hermes pm status` — inspect dependency preparation and any failed steps.

:::warning[Dirty working tree after update]
If `git status --short` shows unexpected changes after `hermes update`, stop and inspect them before continuing. This usually means local modifications were reapplied on top of the updated code, or a dependency step refreshed lockfiles.
:::

### If your terminal disconnects mid-update

`hermes update` protects itself against accidental terminal loss:

- The update ignores `SIGHUP`, so closing your SSH session or terminal window no longer kills it mid-install. `pip` and `git` child processes inherit this protection, so the Python environment cannot be left half-installed by a dropped connection.
- All output is mirrored to `~/.hermes/logs/update.log` while the update runs. If your terminal disappears, reconnect and inspect the log to see whether the update finished and whether the gateway restart succeeded:

```bash
tail -f ~/.hermes/logs/update.log
```

- `Ctrl-C` (SIGINT) and system shutdown (SIGTERM) are still honored — those are deliberate cancellations, not accidents. A `Ctrl-C` after the new code is in place exits 130 and says so: the remaining steps (dependencies, builds, gateway restart) are owed, and the next launch or `hermes update` finishes them.

You no longer need to wrap `hermes update` in `screen` or `tmux` to survive a terminal drop.

### When an update or launch refuses instead of guessing

A few situations stop with a message rather than carry on, because carrying on could leave a half-updated checkout or a gateway running old code:

- **Another launch is repairing an interrupted update.** When an update was killed while git moved the checkout, the next `hermes` launch puts the checkout back first. Launches that start together (a restarting gateway or Desktop backend next to your CLI) take turns. A launch that waits more than 10 seconds for another one's repair exits with status 1: `hermes: another Hermes launch is finishing an interrupted 'hermes update'; launch again in a moment.` Launch again once the other one finishes. A backend started by Hermes Desktop at that moment shows up as a failed start; reopening it is enough.
- **Windows git failure → ZIP fallback.** On Windows, a git error during `hermes update` falls back to downloading the release ZIP only when git has not touched the checkout yet: same commit and branch as when the update started, no stash taken, no tree move begun. Once git has stashed, switched branch or started moving files, the update reports the git error and exits 1 instead, because the ZIP overlay would bury that state. Re-run `hermes update` after fixing the git problem.
- **Desktop builds need a writable `.git`.** Building Hermes Desktop from a checkout with `hermes desktop` takes the same checkout lock as `hermes update` (which needs it too), kept in the checkout's git directory. If that directory is not writable for your user (for example a checkout owned by another account), the build refuses with `.../.git/hermes-update.lock is not writable` instead of building alongside a possible update. Fix the ownership or permissions of `.git`. On macOS/Linux, a lock file left read-only by a `sudo hermes update` is still usable.
- **Restart record not writable.** `hermes update` records the owed gateway restart before it moves the checkout, in the host state directory (`$HERMES_GATEWAY_LOCK_DIR`, else `$XDG_STATE_HOME/hermes/gateway-locks`). If that directory cannot be written, the record goes into the current agent's Hermes home instead. Only that agent reads it, so the update goes ahead only on an install with no other agent. If other agents exist, or the agent list cannot be read, the update refuses before moving anything. Make the state directory writable and run it again.

### Checking your current version

```bash
hermes --version
```

Compare against the latest release at the [GitHub releases page](https://github.com/NousResearch/hermes-agent/releases).

### Updating from Messaging Platforms

You can also update directly from Telegram, Discord, Slack, WhatsApp, or Teams by sending:

```
/update
```

This pulls the latest code, updates dependencies, and restarts running gateways. The bot will briefly go offline during the restart (typically 5–15 seconds) and then resume.

### Manual source maintenance and rollback

Use the [source-install guide](../user-guide/switching-to-source.md) for an
independent development checkout. Commit or otherwise preserve local work
before changing its Git revision. Stop the services you own before replacing
the code that those services run.

After changing the source revision, run that revision's dependency/bootstrap
procedure. PM-managed checkouts use `python -m pm.cli install` from the selected
source environment. A bare pip install is not equivalent: it does not prepare
the managed tool store or PM's runtime selection.

A code checkout alone is not a data rollback. Newer releases can migrate
configuration or databases in ways older code cannot read. Use a coherent
backup from before the update if an older release requires the earlier data
format. Preserve the current data before attempting a restore.

Package-owned installations use their package manager's rollback or reinstall
procedure. Do not run Git or pip inside a signed app or an immutable image.

### Python 3.14 and older interpreters

Hermes runs only on **Python 3.14**. `pyproject.toml` still declares
`requires-python = ">=3.11,<3.15"`, but every runtime dependency carries a
`python_version >= '3.14'` marker. The wider range exists for one reason: a
source install whose venv predates the PM migration (Python 3.11–3.13) must be
able to check out the new code and run `hermes update` once more. That update
hands off to a fresh completion process, PM provisions the pinned 3.14
interpreter from `pm/lock.json`, builds the dependency environment on it, and
repoints the launchers. After that the old interpreter is no longer used.

What this means outside `hermes update`:

- `pip install .`, `uv pip install .`, `pip install -e .`, or a Homebrew/PyPI
  package built on Python 3.11–3.13 installs `hermes-agent` with **no
  dependencies** and the package does not import. These install methods are
  [unsupported](./platform-support.md#unsupported); use the source installer or
  a packaged build.
- A Nix build outside the repo flake sees the same marker-gated dependency set
  and needs a 3.14 interpreter.
- A `hermes` launcher that still points at a pre-migration venv should be
  repaired with `hermes update` (or `python -m pm.cli install` from the
  checkout), not by reinstalling into the old venv.

### Image-managed installs (Docker): the provenance marker

Published Docker images bake a small read-only marker (`/etc/hermes/image-provenance.json`) that authoritatively identifies the filesystem as image-managed. `hermes update`, `hermes update --check`, and the dashboard's Update button all consult it before touching anything: on an image-managed install they refuse cleanly (exit code 2), print the actual update command (`docker pull nousresearch/hermes-agent:latest`), and write a `refused` receipt so fleet tooling can see the attempt happened. The marker wins even when a source checkout is bind-mounted into the container — the refusal is based on what the running filesystem *is*, not what it looks like. A damaged marker still refuses (fail-closed). Nix- and apt-managed installs refuse through the same gate using the existing detection.

### Note for Nix users

Nix is no longer an explicitly supported install path (best-effort only) — see [Nix Setup](./nix-setup.md). If you installed via Nix flake, updates are managed through the Nix package manager:

```bash
# Update the flake input
nix flake update hermes-agent

# Or rebuild with the latest
nix profile upgrade hermes-agent
```

Nix installations are immutable — rollback is handled by Nix's generation system:

```bash
nix profile rollback
```

See [Nix Setup](./nix-setup.md) for more details.

---

## Uninstalling

```bash
hermes uninstall
```

For source installs, review `hermes uninstall --dry-run` before removal.
The default removal can preserve configuration and user data. `--full` also
removes data. `--data` removes user data without deleting package-owned code.
These modes are destructive; make a backup first.

The default removal also deletes the tools and Python environments Hermes
downloaded (`tools/`, `installs/`, `environments/` and the `uv`, `pnpm` and
`partials` folders in `cache/`, all under the default Hermes home), usually a
few GB. It removes only entries Hermes created, does not
follow links, and prints what it keeps and why. The shared folders stay when
another Hermes install or a bundled Desktop app may still use them, or when a
Hermes process is still running. A tool folder you moved with
`HERMES_RUNTIME_DIR` is named but not deleted. What you chose not to install, such
as the browser, is remembered for a reinstall in the same place.

Every mode checks `HERMES_HOME` before it removes anything, and exits non-zero
with the reason (nothing removed) when the directory is a filesystem root, your
home folder or a folder above it, inside the installation directory, not a
directory at all, or holds no Hermes state: a `config.yaml` Hermes wrote (or one
with only keys Hermes reads; a project's own `config.yaml` does not count), a
`state.db` database, an `auth.json` credential store, or the installer's
`hermes-agent` checkout. `--data` leaves a small
`.hermes-data-removed` file behind so a later `--full` or default uninstall still
recognises the home it cleaned. `--full` also refuses a `HERMES_HOME`
that is itself a symlink; point `HERMES_HOME` at the real directory instead. A
full uninstall from the default agent keeps `profiles/` unless you agree to
remove the named agents, and `--yes --full` never removes them. If the home
cannot be fully removed, the uninstall exits non-zero and says what is left.

For MSIX/Store, use Windows Settings → Apps → Installed apps. For macOS,
quit Hermes and move the app for your channel to Trash: `Hermes Agent.app`
(stable), `Hermes Agent Canary.app` (canary), or `Hermes.app` for a
source-built desktop. Docker, Nix, and Termux use the
same manager that installed them. Their package files are not removed by the
source uninstaller. Data deletion is separate from package removal.

:::tip[Moving to a new machine rather than leaving?]
Run `hermes backup` before you remove the installation. The full archive includes
credentials but excludes downloaded runtimes, dependency environments, caches,
and browser profiles. Review its skipped-file report before you delete source data.
`hermes profile export` packs one agent without credentials.
See [`hermes backup` vs `hermes profile export`](../reference/faq.md#hermes-backup-vs-hermes-profile-export).
:::

### Manual Uninstall

```bash
rm -f ~/.local/bin/hermes
rm -rf /path/to/hermes-agent
rm -rf ~/.hermes            # Optional — keep if you plan to reinstall
```

:::info
If you installed the gateway as a system service, stop and disable it first:
```bash
hermes gateway stop
# Linux: systemctl --user disable hermes-gateway
# macOS: launchctl remove ai.hermes.gateway
```
:::
