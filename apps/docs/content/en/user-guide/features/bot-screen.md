---
title: Agent Screen
sidebar_position: 17
---

# Agent Screen [#bot-screen]

On a headless Linux machine (a server, a cloud VM, Hermes Cloud) each agent
gets its **own desktop**: an Xfce screen the agent's `computer_use` and headed
browser act on, streamed live into Hermes Desktop. Watch what the agent does,
**take over** when it hits a login, 2FA prompt, CAPTCHA or payment step, then
**hand control back** and let it continue with the session you just signed in
to. The agent keeps working after you close the app or turn off your laptop; the
screen lives on that machine, not on your laptop. If the gateway runs its
`terminal` in a sandbox (`terminal.backend: docker`, `ssh`, or a streaming plugin backend such as `singularity`),
the screen lives **inside that sandbox** instead, alongside the shell, so the
agent's `computer_use` and browser never act outside the boundary you drew (see
[Where the screen runs](#where-the-screen-runs)).

Every Hermes agent has its own screen by default, its own browser profile and
its own cookies. A screen provider may deliberately map multiple profiles to
one physical screen; those profiles then share control, as described under
[shared provider screens](#shared-provider-screens). Screens are work surfaces,
not security boundaries: the agents share the host's user account, files and
network (the same model as other hosted-agent products).

**Threat model.** The screen's RFB socket, the X display, the browser profile
and the control-lease file all belong to the gateway's OS user. Any process
running as that user — another agent on the same host, and the agent's own
`terminal` tool included — can reach them directly, bypassing the pane and the
lease. The lease is a tool-level fence on `computer_use` and the browser tools,
not an OS one. One boundary is wider than the OS user: Chromium's DevTools
port (the dock's Browser and every Chromium Hermes launches advertise one on
loopback so the agent can attach) is reachable by **any** local user on the
host, and Chromium offers no per-user restriction for it. Running each agent as
its own OS user is out of scope; if that isolation matters to you, or the host
has untrusted local users, put the agents on separate hosts. Two timing details
worth knowing: the WebSocket bridge caches its lease decision for up to 250 ms
between re-reads of the lease file, so a takeover made by another process is
enforced within that window (the agent's tool results are voided by the lease
epoch regardless of the window). And the viewer's single-use, 30-second
`display_ticket` travels as a URL query parameter on purpose — noVNC cannot
negotiate WebSocket subprotocols, so a header is not an option — which means a
reverse proxy's access log may record an already-spent ticket.

## Requirements

- The machine runs Linux. macOS and Windows hosts already have a real
  display; the pane is not offered there.
- TigerVNC's `Xvnc` and the Xfce core components are installed on the host.
  Nothing installs them silently: `hermes update` and fresh installs leave every
  machine as it is. When they are missing the Screen pane in Hermes Desktop shows
  **Install on host** — one click runs the package manager on the machine
  (it asks for that host's sudo password in a masked card; the password goes to
  that host only and is never stored) and streams the log. When Hermes itself
  runs as root — the usual case in a container — the installer runs the package
  manager directly, with no sudo and no password card. When it is not root and
  the host has no `sudo` at all, the pane and the CLI print the exact install
  command for you to run on the host instead of showing a card. The official
  Docker image (`nousresearch/hermes-agent`, which also powers Hermes Cloud) is
  that second case: the gateway runs as an unprivileged user and the image has no
  `sudo`, so the pane shows the `apt-get` line and an operator runs it once as
  root in the container (`docker exec -u 0 <container> apt-get install -y …`).
  Add `chromium` to that line if you want the dock's Browser icon; see
  [Browser sessions](#browser-sessions-that-survive-the-handoff) below. From a shell,
  `hermes computer-use screen status` prints the exact line and
  `hermes computer-use screen install` runs it:

  | Distro | Packages |
  |---|---|
  | Debian / Ubuntu | `tigervnc-standalone-server xfce4-panel xfwm4 xfdesktop4 xfce4-settings xfce4-terminal dbus-x11 x11-xserver-utils x11-utils xauth fonts-dejavu-core` |
  | Fedora | `tigervnc-x11-server xfce4-panel xfwm4 xfdesktop xfce4-settings xfce4-terminal dbus-daemon xsetroot xset xdpyinfo xprop xorg-x11-xauth setxkbmap dejavu-sans-fonts` |
  | Arch | `tigervnc xfce4-panel xfwm4 xfdesktop xfce4-settings xfce4-terminal xorg-xsetroot xorg-xset xorg-xdpyinfo xorg-xprop xorg-xauth xorg-setxkbmap ttf-dejavu` |

  On Fedora the `Xvnc` binary is in `tigervnc-x11-server` (not
  `tigervnc-server-minimal`) and `dbus-run-session` comes from `dbus-daemon`.
  Deliberately **not** the `xfce4` metapackage: it pulls in the screensaver,
  power manager and polkit agent that lock or prompt a headless desktop.
- [Computer Use](./computer-use.md) enabled for the agent (cua-driver installed).
- Memory. Measured in the official image: the gateway idles at ~300 MB, Xvnc +
  Xfce add ~220 MB, and the headed Chromium a human opens during a takeover adds
  0.5–1 GB (one page: ~550 MB). Plan on **~1.1–1.5 GB per open screen with a
  browser**; the desktop alone is cheap, the browser is the cost. CPU is not a
  constraint (idle desktop ≈ 0.01 core, live streaming ≈ 0.03 core). The packages
  take ~930 MB of disk on Debian 13.

  Before starting a screen, Hermes checks that the host — or its container
  cgroup, whichever is tighter — has `bot_desktop.min_free_memory_mb` free
  (default 1536; `0` disables the check). Below that the pane shows why in place
  of **Start screen** and
  `hermes computer-use screen start` refuses; a screen already running is never
  taken down by this check. A screen nobody uses is stopped after
  `bot_desktop.idle_stop_minutes` (default 30) and comes back on the next use, so
  an instance pays for a desktop only while something is on it. A
  `computer_use` session unused for that same window also closes its
  cua-driver, which a terminal sandbox that pauses when idle (Sprites, Modal)
  needs: the driver's open connection would otherwise keep it awake until the
  session ends. The screen
  applies that window itself too, so it also stops when the gateway that
  started it is gone and never restarts. A screen a human has taken over is
  kept while their viewer keeps it in use; once nothing has used it for four
  windows, and at least 10 minutes (a viewer whose link dropped and never came
  back), it stops as well and control returns to the agent. Practical guidance
  for small instances: 4 GB runs the desktop, 8 GB is where a takeover with a
  browser is comfortable.

### Baking the packages into a container image

An image for a hosted or unprivileged deployment cannot install anything at run
time, so the packages have to be built in. CI publishes two variants of every
version: the unsuffixed tags (`:latest`, `:v*`) without them, and the
**`-desktop` tags** (`:latest-desktop`, `:v*-desktop`) with them. A hosted
deployment (Fly Machines, Azure container instances) gets Agent Screen by pulling
the suffixed tag; a build argument could not reach it anyway, since it never
runs a build. Nothing in the provisioner selects `-desktop` yet, so a hosted
instance still comes up slim; pulling the suffixed tag yourself works today.

Build your own only if you want the packages in a custom image. The official
`Dockerfile` has an opt-in build argument, off by default so a plain
`docker build .` stays lean:

```bash
docker build --build-arg HERMES_BOT_DESKTOP=1 -t hermes-agent:screen .
```

It adds TigerVNC, the Xfce components and the distro `chromium` (the sandbox
fallback described under [Browser
sessions](#browser-sessions-that-survive-the-handoff)) — the apt layer measured
~930 MB on Debian 13. It adds no second Playwright browser: every image, slim
or `-desktop`, already carries PM's pinned full Chromium, which can open a
window. Nothing starts at boot; an image built this way costs no memory until a
screen is started.

## Using it

Every agent's computer is one click away in three places of Hermes Desktop:

- **Agents → an agent → Scheduled Jobs**: the agent's screen is the hero at the very
  top of the pane, above the title and the routines: a live preview of the
  desktop (refreshed every few seconds while the pane is visible) with who holds
  control; click the picture to expand into live access. While the screen is off
  or not installed the same box says so and offers Start / Install.
- **Agents → right-click an agent → Open Screen**. The same menu has **Auto-open
  Screen**: with it checked, the Screen tab comes forward on the
  agent's first `computer_use` or browser call of a run, so you watch it work
  instead of finding out afterwards. Off by default, per agent. It raises the
  tab without taking your keyboard focus, never fires for replayed history,
  at most once every 30 seconds, and if you close the tab mid-run it stays
  closed until the agent's next run.
- **Sessions sidebar**, grouped by machine / agent: the same **Screen** box
  sits under each agent's header, so an agent's screen is reachable from
  its conversations too.

1. Open the Screen with any of the entries above.
   The screen is **off by default** and nothing starts it for you: click
   **Start screen** in the pane, run `hermes computer-use screen start` on the
   host, or set `bot_desktop.auto_start: true` if you want a headless host to
   start the screen by itself on the agent's first `computer_use` call or first
   headed browser use (`browser.headed: true`) — off so that installing
   TigerVNC never yields a screen nobody asked for. A headed browser opens on
   the screen once it is running.
   The exception is a profile whose terminal runs in a sandbox: its tools
   start the sandbox's own screen when they first need one.
2. The pane streams the agent's desktop. The chip in the header says who is in
   control: **Agent is in control** by default.
3. Click **Take over**. The border turns red, your keyboard and mouse now drive
   the agent's screen. Sign in, solve the CAPTCHA, approve the payment.
4. Click **Hand back**. The agent regains control and re-captures the screen
   before continuing. Closing the pane also hands control back. A *dropped*
   connection is different: if your laptop lid closes or Wi-Fi drops while you
   hold control, you keep it — the agent stays locked out of a screen you may be
   mid-login on — until you reconnect and hand back. If you come back after a
   reload and the pane still says a human holds control, a **Hand back (force)**
   button appears to clear it. Control ends with the screen it was taken on: after
   the machine reboots or the screen is stopped, the next screen starts with the
   agent in control. When Hermes cannot tell that the old screen is gone, the
   person keeps control.

While you hold control, the agent's `computer_use` and browser tools are refused
with `human_has_control`, captures included. This is a tool-level fence, not an
OS one: the agent runs as the same user as its screen. Don't type secrets into an
agent you wouldn't trust with them.

When the agent hits a step it should not do itself (a login, 2FA, a CAPTCHA, a
payment) it says so in its reply and ends its turn; the ask reaches you in
whatever chat you are on. Take over when you are ready, do the step, hand back,
and tell the agent to continue. Nothing blocks on the agent's side while it waits:
taking over is always yours to start, and an agent never holds a tool call open
waiting for you.

Two viewers on one screen: the most recent **Take over** wins; the previous
controller drops back to watching.

## Shared provider screens

A provider can map more than one profile to the same screen. Those profiles use
one lease, so **Take over** from any profile pauses every agent on that screen;
profiles on other screens keep working. The shared record serializes control
across gateway processes too.

| Profiles | Screen | What happens when a person takes over |
|---|---|---|
| `vm-east-a`, `vm-east-b` | same VM screen | Both agents pause together. |
| `vm-west` | another VM screen | Its agent continues working. |

A provider's `screen_id` of `None` means a private screen. `"host"` is reserved
by core for the machine Hermes runs on; a provider showing that real desktop
must return exactly `"host"`. A takeover of the host screen also pauses every
other profile whose agent drives that desktop (`computer_use`, or a browser
window visible on it), even one with no provider. Without such a provider,
Bot Screen is core's own headless desktop, not a takeover path to the host's
real desktop.

A provider changes the screen you see, not where the agent's tools run.
`computer_use` and the browser follow the profile's terminal backend. With `ssh`
or `docker` they run inside that machine or container, on a separate headless
screen that Hermes starts there, not on the desktop the provider shows. **Take
over** on the provider's screen still pauses them, but a sign-in you make there
does not reach the agent's browser in the sandbox.

**Stop** is refused while a person holds the shared screen. When allowed, Stop
ends that screen for every profile using it, so providers should detach a
profile instead of stopping a machine that other profiles still need. Core's
idle cleanup never stops a provider screen or hands back its takeover. A
provider-screen takeover left behind after a dropped connection or crash has no
idle expiry, and a reboot of the Hermes machine or a new core screen does not
end it either. To recover, choose **Take over** and then **Hand back** from any
profile sharing the screen.

If Hermes crashed while moving a private takeover to a shared screen, reopen
**the profile that was being moved** and choose **Take over**, then **Hand back**
there. Using another profile can leave the private takeover in place and pause
the screen again when the original profile reconnects.

When several profiles share a screen, stop every older Hermes process before
the first new version starts. An older process may leave a takeover in only its
own private profile record: that profile stays paused, but other profiles on
the same screen can continue until the new version binds the first profile and
carries the takeover to the shared record.

A provider starting or stopping its own screen outside Hermes is not announced
to agents and does not update the Screen pane.

## Browser sessions that survive the handoff

While the screen runs, the agent's browser tool and the dock's **Browser** icon are
the same browser: the Chromium `browser_exec` drives, with one persistent
user-data-dir per agent (`<HERMES_HOME>/bot-desktop/browser-profile`; set
`browser.user_data_dir` to pin your own — `~` expands, and a relative path such
as `pin` resolves against that agent's `HERMES_HOME`, i.e. `<HERMES_HOME>/pin`).
Click Browser during a takeover and you
are in the agent's own windows and cookie jar; what you sign in to is what the agent
uses afterwards and in every later session, until the site expires the login.
Set `browser.headed: true` so the agent's own browsing is visible on the screen too.

The dock is seeded **once**, the first time the screen starts for an agent.
The guard is the panel layout file
`<HERMES_HOME>/bot-desktop/xdg/xfce4/xfconf/xfce-perchannel-xml/xfce4-panel.xml`:
while it exists the launcher leaves the panel alone, so changing
`browser.executable_path` or `browser.user_data_dir` and restarting the
screen does not re-pin the Browser icon. Delete that file and the dock is
rebuilt on the next `screen start` from whatever is installed then.

Which Chromium the dock and the agent use: an explicit
`browser.executable_path` wins; otherwise Hermes uses the PM-managed
Chromium and falls back to a system `chromium` / `google-chrome`. A non-root
user on a host with `kernel.apparmor_restrict_unprivileged_userns=1` (Ubuntu
23.10 and later) gets the reverse order, because there the managed build cannot
set up its sandbox and exits with `FATAL: No usable sandbox!`, while the
distro's Chromium ships with an AppArmor profile that allows it. If the pick is
wrong for your host, set `browser.executable_path: /usr/bin/chromium` (or
your Chrome path) in the agent's `config.yaml`. The official Docker image
records PM's pinned full Chromium in `/etc/hermes/chromium-executable-path`;
that build can draw a window, so the dock's Browser icon uses it. The
`-desktop` tags also carry the distro `chromium` — set
`browser.executable_path: /usr/bin/chromium` on hosts that refuse the pinned
build's sandbox. A Playwright *headless shell* is never used for the
icon: when it is the only browser, the pane / `screen status` report **no
headed browser** until you install a headed one (`apt-get install chromium`).
The dock icon starts the browser with the same sandbox settings Hermes's
Chromium launcher uses in that container, so the human's Browser and the agent's browser are one
and the same.

## CLI

```bash
hermes computer-use screen status          # installed? running? who holds control?
hermes computer-use screen start           # start this profile's screen
hermes computer-use screen stop            # stop it; refuses while a human holds control
hermes computer-use screen stop --force    # ...unless you say so (also frees a stuck lease)
hermes computer-use screen install [-y]    # apt/dnf/pacman the packages
hermes -p research computer-use screen start   # another bot's screen
```

## Where the screen runs

`computer_use`, the agent's browser and the screen they act on always run in the
same place. `bot_desktop.placement` decides where:

| `terminal.backend` | `placement: auto` (default) | What that means |
|---|---|---|
| `local` | gateway host | The terminal, the screen, the browser and `computer_use` all share the machine running the gateway. |
| `docker`, `ssh`, `singularity` (plugin) | **inside the sandbox** | Xvnc + Xfce, Chromium and cua-driver run in the container / on the SSH host, spawned through the same `docker exec` / `ssh` channel the terminal uses. The pane streams the sandbox's screen; nothing of the host desktop is reachable. |
| A plugin backend that declares `supports_streams` | **inside the sandbox** | Same as above, through the plugin's own exec channel. |
| `modal`, `daytona`, `vercel_sandbox`, other plugin backends | **refused** | These backends cannot host a display yet. Rather than quietly running the screen on the host beside the sandbox you chose for the agent, `Start` explains and points at `placement: gateway`. |

`placement: gateway` forces the pre-existing behaviour (screen on the gateway
host even with a sandboxed terminal) as an explicit opt-in; `placement:
terminal` forces the sandbox and errors when it cannot host one (with a
`local` backend the terminal *is* the gateway host, so it resolves there).

Placement is policy, not a snapshot of what happens to be running. When the
screen is placed in the sandbox, the first browser or `computer_use` call
brings it up there on demand (no `auto_start` opt-in needed: the sandbox is
the boundary you chose, and a screen inside it touches nothing outside it),
and when it cannot come up the call fails with the reason. The host is never
the fallback for a sandbox whose screen is down. A gateway restart does not
lose the screen either: the host-side marker records which container owns
it, so the restarted gateway re-attaches to a still-running sandbox, and
`Stop` takes down the screen where it actually runs even if you changed
`placement` in the meantime.

### The sandbox image

The sandbox needs the desktop stack. `nousresearch/hermes-sandbox:desktop` is
the default image for every container backend (Docker, Modal, Daytona,
Singularity): the `nikolaik/python-nodejs` base (Python 3.13 / Node 26) plus
TigerVNC, the Xfce components, a headed Chromium, `cua-driver`
and the everyday tools that base lacked (jq, ripgrep, fd, tmux, rsync, sudo for
the image's `pn` user). Its default user is root, like the old default, so
shell workflows do not change. An image you pinned yourself is left alone, and
the screen then tells you it needs this image or `bot_desktop.placement: gateway`:

```yaml
terminal:
  backend: docker
  docker_image: nousresearch/hermes-sandbox:desktop
```

With a plain image the Screen pane reports the missing binaries and names
this tag.

Under Singularity/Apptainer the same image is converted to a SIF
(`docker://nousresearch/hermes-sandbox:desktop`); Dockerfile `ENV` survives the
conversion, the image's `USER` does not: everything runs as you, so the browser
profile lands in your `$HOME` inside the container, which is the persistent
overlay by default. The instance runs `--containall`, so its temp dir (where the
screen's runtime state lives) is Apptainer's session tmpfs, 64 MiB unless your
admin raised `sessiondir max size`. This path is verified against the Apptainer
documentation, not exercised live.

An SSH host is whatever you point the backend at, so it carries the stack
itself: the same binaries (TigerVNC, Xfce, `cua-driver`, a headed Chromium),
reachable from a **non-interactive login session**. That
last part is where a host built from the desktop image differs from `docker exec`:
a Dockerfile `ENV` never reaches an ssh session, so the image also writes
`PLAYWRIGHT_BROWSERS_PATH` to `/etc/environment` for PAM to apply. A host of
your own needs the equivalent, or the browser finds no Chromium over ssh
while working in a local shell.

**Upgrading from the previous default.** A Docker sandbox you already have is
kept, not replaced: when `docker_image` is unset and a persisted container runs
another image (the old default, `nikolaik/python-nodejs:python3.11-nodejs20`),
the terminal keeps using that container and you decide the switch. The
interactive CLI asks once at startup; the Screen pane shows the same choice
with **Switch image** / **Keep current image**; `hermes config set
terminal.docker_image nousresearch/hermes-sandbox:desktop` is the same answer
from any shell. Either answer writes `terminal.docker_image`, and a written
image is a decision: the container is recreated on the next terminal call only
when you chose the new image, and only once the new image has been pulled (a
private or misspelled tag, or a registry outage, keeps your current container
running instead of leaving you with nothing). What a switch means: files under `/root` and
`/workspace` stay (they are host directories under `~/.hermes/sandboxes/`),
packages installed inside the container with `apt`/`pip`/`npm -g` are
reinstalled on demand, and Python 3.11 virtualenvs need a rebuild on 3.13.
Gateways and cron never decide; they keep the sandbox and log the notice.
Configs that literally held the old default were unset on upgrade (that value
was the template copied, not a pin). Modal restores its snapshot and Daytona
reuses its labeled sandbox regardless of the configured image, so an existing
sandbox there is untouched and only a fresh one gets the new image. Desktop processes run as the image's unprivileged `pn` (uid 1000);
Chromium gets `--no-sandbox` inside containers (Docker's seccomp profile
denies the user namespaces its own sandbox needs; the container is the
sandbox).

Runtime state inside the sandbox (X socket, cookie, launcher log) lives under
`<sandbox tmp>/hermes-bot-desktop/<profile>/`; the host keeps only a marker under
`<HERMES_HOME>/bot-desktop/`. The browser profile (logins, cookies) lives in the
desktop user's home inside the sandbox, `~/.hermes/bot-desktop/browser-profile`,
shared by the agent's browser and the dock's **Browser** icon. It follows the
container's own persistence: kept across stops and restarts of a persisted
container, gone with an ephemeral one or when you approve an image switch (the
container's writable layer is what a switch replaces). It is deliberately not
under the container's temp dir, which Docker mounts as a small tmpfs that is emptied on every stop.
Screenshots the browser tools take are copied back to the host so `MEDIA:`
paths keep working, the pane's thumbnail is grabbed inside the sandbox, and
`browser_exec` / the vault autofill reach the sandbox's Chromium through a port
forwarded over the same `docker exec` / `ssh` channel.

## Configuration

```yaml
bot_desktop:
  geometry: "1440x900"      # screen size; the viewer scales to fit the pane
  auto_start: false         # set true to start on the first computer_use call or headed browser use
  min_free_memory_mb: 1536  # refuse to start below this much free memory (0 = never check)
  idle_stop_minutes: 30     # stop a screen nobody used for this long, and close an unused computer_use driver (0 = keep both)
  placement: auto           # auto | terminal | gateway — see "Where the screen runs"
```

`auto_start` is off by default. Start the screen from the Desktop's Screen
pane (**Start screen**), from `hermes computer-use screen start`, or set the
flag to `true` for a headless host that should bring its screen up the first
time the agent calls `computer_use` or opens a headed browser (`browser.headed:
true`) and no display is available.

State lives under `<HERMES_HOME>/bot-desktop/` per agent (RFB Unix socket,
Xauthority, launcher log, per-agent xfconf).

## How it works

- **TigerVNC `Xvnc`** is the X server and the RFB server in one process, per
  agent, listening only on a `0600` Unix socket. No TCP port, no VNC
  password: only processes running as the gateway's user can reach it (see the
  threat model above), and the gateway's WebSocket bridge is the authenticated
  way in.
- **Xfce** starts component-wise (`xfsettingsd`, `xfwm4 --compositor=off`,
  `xfdesktop`, `xfce4-panel`) under a private D-Bus session, without
  `xfce4-session`, so nothing tries to lock the screen or reach `logind`.
- **Hermes Desktop** bundles noVNC. It asks the gateway for a single-use ticket
  (`display.observe`) over its normal authenticated connection and opens a
  sibling WebSocket to `/api/display/ws`; the gateway splices the RFB stream
  through. Nothing new is exposed; the pane works over local, SSH, URL+token
  and Hermes Cloud connections alike.
- **Control lease.** The gateway drops keyboard, pointer and clipboard messages
  from any viewer that does not hold the lease, at the RFB byte level; noVNC's
  view-only flag is only the UI hint. The same lease gates `computer_use` and
  the browser tools. It is a file under `<HERMES_HOME>/bot-desktop/`: no file
  means the agent holds control (a fresh agent); a file that exists but cannot
  be read or parsed fails closed — the agent is treated as locked out until the
  next successful hand-off rewrites it. Xvnc never pushes the screen's clipboard
  to viewers (`-SendCutText=0`), so watchers do not receive what the person in
  control copies; pasting into the screen still works.
- **Display binding.** The launcher publishes `DISPLAY`, `XAUTHORITY` and the
  D-Bus address; every cua-driver and headed-browser spawn for that agent
  inherits them, so the agent never acts on a display a human is sitting at.
- **Pluggable screens.** A plugin can serve an agent's screen itself instead of
  core's Linux desktop — another host, another OS, a remote machine — through
  `ctx.register_screen_provider()`; the pane, `/api/display/ws`, the ticket and
  the control lease are unchanged. Such a provider is asked per agent and only
  answers for the agents it opts into; see [Bot Screen Provider
  Plugins](../../developer-guide/screen-provider-plugin.md). Without one, nothing
  above changes.

## Troubleshooting

- **"Screen packages missing"** — click **Install on host** in the pane, or run
  the printed install line on the agent's machine (not on the computer running
  Hermes Desktop). The pane refuses a second install while one is running.
- **"The screen did not connect in time"** — the pane gives up after 30 seconds.
  Click **Reconnect**; if it repeats, reload the window or the browser tab.
- **Screen starts then stops** — read `<HERMES_HOME>/bot-desktop/launcher.log`.
- **Typing produces wrong characters during a takeover** — the screen runs a
  US keymap so RFB keysyms and cua-driver agree, and noVNC sends raw keycodes
  (QEMU extended key events) once Xvnc offers them, so on a non-US physical
  keyboard layout-dependent keys (Y/Z, symbols) land as their US counterparts
  while you hold control. Type passwords with that in mind, or change the layout
  with `setxkbmap` on that `DISPLAY`.
- **Agent says `human_has_control` after you left** — click **Hand back** in the
  pane (or **Hand back (force)** after a reload). From a shell,
  `hermes computer-use screen stop --force` releases the lease and stops the
  screen (without `--force` the command refuses while a human holds control, so a
  runbook can never yank a live takeover); `hermes computer-use screen start`
  brings it back with the agent in control.

### Testing under WSL

WSL2 counts as a supported Linux host: `screen status` reports it as such and
the pane is offered. One WSLg quirk gets in the way of the first start: WSLg
<!-- no-tmp: ok — the X11 socket directory is fixed by the protocol, not a scratch path -->
mounts `/tmp/.X11-unix` read-only, so `Xvnc` cannot create its display socket
and dies with `Cannot establish any listening sockets` in `launcher.log`.
Replace the mount with a writable directory before starting the screen:

```bash
sudo umount /tmp/.X11-unix  # no-tmp: ok — X11 socket directory, fixed by the protocol
sudo mkdir -p /tmp/.X11-unix && sudo chmod 1777 /tmp/.X11-unix  # no-tmp: ok — same
```

The mount comes back on the next WSL restart; repeat the two commands then.
