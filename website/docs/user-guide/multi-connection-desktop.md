---
sidebar_position: 5
---

# Connecting Desktop to Many Hermes Instances

Register every Hermes backend you own — the local runtime, remote gateways on
your LAN or VPS, SSH hosts, and Hermes Cloud instances — in one desktop app,
and use the agents on all of them side by side. Every registered gateway is
connected all the time: Desktop dials each one when it starts, keeps its
connection open, and redials it if it drops, so there is no switching cost and
background agents keep streaming whichever gateway you are looking at.

This is the desktop-side complement to
[Running Many Gateways at Once](./multi-profile-gateways.md): that page is
about hosting several gateways on one machine; this one is about one desktop
app talking to several machines.

## Where to find it

Everything lives on the unified **Settings → Gateways** page (older builds had
separate **Gateway** and **Connections** pages; legacy Connections deep links
redirect there). Three doors lead to it:

- **Settings → Gateways** — the page itself (**Cmd/Ctrl+,**, then
  **Gateways** in the settings nav). The connections registry is a section
  of that page, below the machine-level connection-mode controls.
- **The sidebar profile rail** — the plug button at the right end of the rail
  (tooltip: **"Connect another Hermes gateway…"**) deep-links straight to
  the Gateways page. It is always visible, even before you have created
  a second profile or a second connection.
- **The command palette** — **Cmd/Ctrl+K**, then type *Gateways* (also
  matches *connections*, *add gateway*, *remote*, *ssh*, *instances*).

## The gateway registry

The **Saved connections** page of **Settings → Gateways** manages a named
list of Hermes gateways. Its intro says it plainly: *"Manage this device and
every Hermes gateway it can reach through remote, SSH, or Cloud connections."*
Each entry is a *connection*:

| Kind | What it is | Auth |
|---|---|---|
| **Local** | "The Hermes runtime managed by this app." | automatic |
| **Remote gateway** | "A Hermes gateway reachable over HTTP(S) — LAN, Tailscale, or the internet." | session token or sign-in |
| **SSH** | "A Hermes install reached over SSH." The app opens the tunnel and attaches to the host's gateway (starting it if needed) | SSH key + per-request gateway tickets |
| **Hermes Cloud** | "A hosted instance discovered through your Hermes Cloud account." | portal sign-in |

Rules worth knowing:

- **Every connection needs a unique device name** ("Homelab", "Work laptop").
  The name shows up everywhere the instance appears — roster badges, handles,
  update results. Uniqueness is case-insensitive, so `Homelab` and `homelab`
  cannot coexist.
- The **local** entry is managed by the app (it wears an **App-managed** pill)
  and cannot be removed. Removing any other connection tears down its live
  backends and tunnels; the instance itself is untouched.
- One connection is always the **Primary** (pill on its row): it is the
  registry fallback for multi-gateway calls that do not name a gateway.
  **Make primary** does not switch the current Sessions workspace; removing
  the primary falls back to the local entry.
- **At startup, return to Sessions on the last-used gateway** controls which
  gateway Sessions opens after a full app restart. It is off by default, so
  Sessions opens on **Primary**. Turn it on to resume the most recent gateway
  that connected successfully. A failed switch is never remembered, and a
  removed or unavailable saved gateway falls back to Primary.
- **Test** probes the connection's own HTTP *and* WebSocket legs, so a pass
  (the *"Reachable"* toast) means chat will actually work — not just that the
  host pinged. In the Webapp, **Test** on an SSH row opens the same managed
  tunnel the gateway uses to reach that host, which starts (or reuses)
  `hermes serve` on the remote machine without cleaning it up afterwards. It
  stops when you remove the connection or stop the gateway, or on its own after
  the remote idle timeout (`dashboard.ssh_isolated_idle_grace_s`, 15 minutes by
  default) while no client is connected and no work is running.
- **Duplicates are rejected when you save**: there is only ever one **local**
  entry; **remote** and **cloud** entries are deduplicated on the normalized
  URL (trimmed, trailing slashes stripped, lowercased — and across both
  kinds, so a cloud entry and a remote entry can't point at the same URL);
  **SSH** entries are deduplicated on the normalized `user@host:port` plus
  remote profile.
- Cloud entries normally come from the Hermes Cloud sign-in/discovery flow at
  the top of the Gateways page — the **Hermes Cloud** kind in the add-connection
  editor points you there.

Every registered gateway stays connected, and the **Sessions** sidebar can
show all of them at once. Profiles, chats, messaging, and cron stay with their
own gateway; the app-managed window backend is still chosen by the
connection-mode controls above. **Primary** is the registry fallback and does
not change the current workspace.

## Organizing session groups

In the Sessions sidebar's view menu, choose **Gateway & profile** while viewing
all profiles. Each gateway gets its own collapsible section, with profile
subsections containing their sessions. Two gateways with a `default` profile
stay separate. Gateway headers start with the saved connection name; profile
headers show the profile name.

Use a gateway or profile section's menu to **Rename group**, **Reset name**, **Move up**, or
**Move down**. Renaming changes only the sidebar label, not the gateway or profile.
Gateways reorder as complete sections, and profiles reorder within their own gateway.
Drag the section header anywhere (its icon, its name, or the empty space) to
reorder it, or focus the header and use Space, arrow keys, then Space to place
it. Names, order, and collapsed sections
are remembered on this desktop. Collapsing a gateway preserves its profiles'
individual collapse states. Each profile's new-session action targets that
profile on its owning gateway.

The Hermes Cloud panel also lists **Saved Cloud gateways** when portal discovery
is signed out. **Use gateway** selects an existing saved connection without
changing the default gateway; **Active in this window** identifies the current
one. Adding a new instance uses its friendly Cloud name, while existing custom
connection names are preserved. Saved connections still need valid gateway
authentication; manage sign-in from the registered connection controls.

## Adding a connection, step by step

1. Open **Settings → Gateways → Saved connections** (or click the plug in the
   profile rail).
2. Click **Add connection**.
3. Pick the kind: **Local**, **Hermes Cloud**, **Remote gateway**, or **SSH**.
   (**Local** is disabled while the app-managed local entry exists — which is
   almost always; **Hermes Cloud** directs you to the cloud sign-in/discovery
   flow above.)
4. Fill the fields:
   - **Name** — required, unique; the "device name" shown everywhere this
     instance appears (placeholder: `Homelab`). Max 64 characters.
   - *Remote gateway only:*
     - **Gateway URL** — the base URL of a running `hermes serve` backend,
       e.g. `http://homelab.lan:9119`. Reverse-proxy path prefixes work.
     - **Authentication** — choose **Session token** (the default) or **Sign in**:
       - **Session token** — paste the dashboard session token from the
         remote gateway. When editing, *"Leave blank to keep the saved
         token."*
       - **Sign in** (the OAuth path) — the common browser sign-in path, not
         limited to Nous Portal. The app probes the entered gateway URL and
         normally labels the action **Sign in with `<provider>`**. If all
         advertised providers are password-based, it keeps the generic
         **Sign in** label, which opens the backend's `/login` page in an app
         window for the username and password. If probing fails or returns no
         providers, the label remains **Sign in with your identity provider**.
         The form itself never has username/password fields.
   - *SSH only:*
     - **SSH host** — one composite field in `user@host:22` form (user and
       port optional). Your SSH key is used. Over the tunnel the app gets
       per-request tickets from the host's gateway, or, on a host that keeps
       the private `serve --isolated` path (see below), adopts that
       dashboard's token. Remote probes run under the account's login
       shell; on a `zsh` login shell the probe watchdog cannot kill the whole
       process group, so a hung probe's grandchildren may linger on the remote
       (bash/sh remotes reap them).
     - **Hermes path (optional)** — full path to the `hermes` executable on
       the remote (for example `/opt/hermes/bin/hermes`). Leave blank to
       auto-detect. Set it when the remote's non-interactive shell does not
       have `hermes` on its `PATH` and **Test** reports *"Hermes is not
       installed on the remote host"*; clearing the field restores
       auto-detection.

     On a Linux or macOS host whose Hermes has `hermes gateway tickets`, the
     app attaches to that host's own gateway (`hermes gateway attach --start`)
     instead of starting a private `hermes serve --isolated` there. Chats then
     run in the host's gateway: they keep running when you quit Desktop or the
     SSH link drops, and Desktop picks them up again when it reconnects. An
     older Hermes without that command, and every Windows host, keeps the
     private `serve --isolated` path. On an attached host, each named profile
     you open gets its own SSH connection attached as that profile, so its
     chats and settings are that profile's. If the host does not answer
     whether it supports attaching (for example a probe that hangs), or its
     gateway refuses the attach or does not come up in time, the connection
     fails instead of falling back: the startup screen and **Settings →
     Gateways** show the gateway's own reason, followed by the way out. To keep
     every SSH connection on the private `serve --isolated` path, launch
     Desktop with `--no-ssh-gateway-attach`.
5. Click **Save connection** (or **Cancel**).
6. Click **Test** on the new row and wait for *"Reachable"*.

Edit any non-local entry later with the pencil button, or remove it with the
trash button — removal asks for confirmation and reminds you that *"The
instance itself is not touched — you can add it again any time."*

### Set up and verify an SSH connection

Before adding the gateway, confirm that the desktop machine can reach the
remote host and that Hermes is installed there:

```bash
ssh user@host
hermes --version
exit
```

Desktop cannot stop to ask for the remote account's password. Use an existing
SSH key, or create one on the desktop machine if you do not already have one:

```bash
ssh-keygen -t ed25519
```

Do not overwrite an existing key when `ssh-keygen` asks. Install its public
half on the remote host (this step asks for the account password once):

```bash
ssh-copy-id -i ~/.ssh/id_ed25519.pub user@host
```

On a machine without `ssh-copy-id`, use SSH itself:

```bash
cat ~/.ssh/id_ed25519.pub | ssh user@host \
  'umask 077; mkdir -p ~/.ssh; cat >> ~/.ssh/authorized_keys'
```

Now reproduce Desktop's passwordless, non-interactive authentication mode:

```bash
ssh -o BatchMode=yes -i ~/.ssh/id_ed25519 user@host \
  'echo SSH_OK; command -v hermes; hermes --version'
```

If the key has a passphrase, load it into the desktop machine's SSH agent
before opening Desktop:

```bash
ssh-add ~/.ssh/id_ed25519
```

The command should print `SSH_OK` and the Hermes version without prompting.
Configure the SSH gateway with these values:

| Desktop field | Value |
|---|---|
| **SSH host** | `user@host:22` (omit `:22` for the default port) |
| **Identity file** | The absolute path on the desktop machine, such as `/Users/alice/.ssh/id_ed25519` |
| **Hermes path** | Leave blank when `command -v hermes` printed a path; otherwise use the absolute remote executable path described below |

Save the connection and click **Test**. A *Reachable* result verifies both the
HTTP and WebSocket legs, not only the SSH login.

### Troubleshoot an SSH connection

Desktop starts Hermes through a non-interactive remote shell. A command that
works after a normal `ssh user@host` login can therefore still be absent from
the `PATH` that Desktop sees. If the batch-mode check reports
`hermes: command not found`, test the managed wrapper by its absolute path:

```bash
ssh -o BatchMode=yes -i ~/.ssh/id_ed25519 user@host \
  '$HOME/.local/bin/hermes serve --help'
```

When the absolute-path command works, edit the registered SSH gateway and set
**Hermes path** to the expanded remote path, for example
`/home/alice/.local/bin/hermes`. Use the executable wrapper, not the install
directory such as `/home/alice/.hermes/hermes-agent`; a directory is not a
valid Hermes path.

Read the exact failure in **Open logs** when Desktop's summary is not specific.
Common SSH failures map directly to the next check:

- `No route to host` — confirm the hostname or IP, network, and port from the
  desktop machine.
- `Permission denied (publickey,password)` — repeat the batch-mode command and
  verify **Identity file** or `ssh-add -l`.
- `Hermes is not installed` or an update-required message while the remote is
  current — verify **Hermes path** with the absolute-path command above.

If startup instead says that a remote Hermes update process is still running,
do not start another update concurrently. Quit Desktop, then check the PID
named in the message and the remote update log:

```bash
ssh user@host 'ps -o pid,ppid,stat,etime,cmd -p <pid>'
ssh user@host 'tail -n 100 ~/.hermes/logs/update.log'
```

Let a live updater finish. If the PID no longer exists, run one interactive
update by absolute path and wait for its final fleet version check before
reopening Desktop:

```bash
ssh -t user@host '$HOME/.local/bin/hermes update'
```

The updater reconciles an abandoned in-progress marker itself. Do not delete
the marker or kill a live updater merely to bypass the concurrency check.

:::info The remote backend is a running `hermes serve` process
Nothing here works unless the backend is actually up and reachable on the
other machine. The desktop app attaches to it; it does not start it for you
(except for SSH connections, where the app opens the tunnel and attaches to
the host's gateway, or starts a private dashboard on hosts that cannot attach,
when Desktop launches, since every gateway stays connected). See
[Connecting to a remote backend](./desktop.md#connecting-to-a-remote-backend)
for backend-side setup — auth providers, binding to a non-loopback address,
and Tailscale guidance.
:::

### Migrating from the single-connection settings

The first launch of a registry-capable build imports your existing settings
automatically: the global connection mode and any legacy per-profile
overrides from Settings → Gateway become named registry entries (deduplicated
by URL/host). (Newer builds no longer offer per-profile overrides in the
Gateways settings page — gateway connections are machine-level, and profiles
are discovered from the gateways you connect.)
The legacy settings file is left untouched, so older builds on the same
machine keep working. If a migrated name collided, it was suffixed
(`Homelab 2`).

## Agents across gateways

Every [profile](./profiles.md) on every registered connection is an *agent*.
The union roster is what multi-gateway surfaces (and the built-in
[Bot Mode](./bot-mode.md) roster) render:

- When the same profile name exists on several gateways, handles disambiguate
  as **`@name-device`** — `research` on your Homelab renders as
  `@research-homelab`, while a profile unique across all gateways keeps its
  bare name.
- Every registered gateway, SSH included, connects when Desktop starts and
  stays connected: its default profile holds one open connection for the life
  of the window and is redialed every 30 seconds while it is down. An
  unreachable gateway reports per-row instead of breaking the roster. With a
  remote primary, **This device** is kept connected too when Hermes is
  installed here, so its local gateway starts with Desktop. Terminals and
  running work on a gateway keep going when you pick another one.
- Opening an agent dials **its own gateway** — chats, sessions, and memory
  live on the machine that owns the profile, exactly as if you were using
  that instance directly.

Each `(connection, profile)` pair gets its own socket, and Desktop caches the
gateway descriptor it dialed so the next open joins the same connection —
background agents keep streaming while you look at another gateway. Desktop
never spawns or reaps a *remote* gateway; each one owns its own lifetime. For a
**local** profile, the first open runs `hermes gateway ensure`, which attaches
to that profile's running gateway or, when there is none, installs and starts a
persistent per-profile gateway (a systemd/launchd service where one exists,
otherwise a detached daemon). That gateway keeps running after you close the
app — it has no idle shutdown — until you stop it with `hermes gateway stop`.

Approval buttons route back to the session's owning backend, not whichever
profile is currently selected. For a local secondary profile, Desktop can use
the socket that delivered the request even when the cached session binding is
missing. Saved session ownership still takes precedence, and deleting or
renaming that local profile clears this temporary route rather than reconnecting
an obsolete backend.

### Gateways, profiles and scope

The sidebar foot follows one hierarchy: **gateway → profile → sessions**.
Gateways are machines or hosted backends; profiles are isolated Hermes agents
that live on one gateway.

- With one registered gateway, no gateway control is added. Local-only Desktop
  keeps the same profile rail and keyboard flow as before.
- With several gateways, the sidebar shows one named gateway selector. Its device,
  cloud, network, or terminal icon identifies the connection type; profile
  avatars remain a separate control after the divider. The same selector scales
  from two gateways to a larger fleet without turning backends into profile-like
  glyphs or crowding profile actions out of the rail. Picking a gateway is
  instant: it is already connected, nothing is wiped, there is no confirmation,
  and sessions on the gateway you leave keep running.
- Selecting a gateway restores the last profile used there. The home pill
  returns to its default profile and the layers pill shows **All profiles on
  this gateway**. **Cmd/Ctrl+1–9** continue to switch profiles within the
  active gateway whenever no pane has a tab strip to claim them.
- With several gateways the profile rail is a **fleet rail**: every registered
  gateway's profiles sit on the one strip, each group headed by that gateway's
  kind glyph (device, network, terminal, cloud) — the same glyph the gateway
  selector uses. Only the selected profile is highlighted; every other square,
  on any gateway, has the same unselected look. Hovering another gateway's
  square names its machine (`omer · This device`), so two same-named profiles
  on different machines never read alike.
- Clicking another gateway's square is a profile pick on that gateway, landing
  on that exact `(gateway, profile)` with a fresh draft there. A profile whose
  backend is not open yet spins while it is dialed; a dead target fails the
  click with a message and leaves everything you had in front untouched.
  Groups keep registry order whichever gateway is active, so a square never
  moves under the pointer that clicked it. Right-click on another gateway's
  square offers **Open**, **Color**, **Rename**, **Edit SOUL.md** and
  **Delete**, all executed on the square's own gateway; the delete
  confirmation names the machine. Picking **This device** asks for
  confirmation only when Hermes is not installed on this computer yet.
- A gateway the last enumeration could not reach keeps its squares, marked
  with an amber dot on its glyph — a sleeping box is still yours. Two
  registrations of one backend collapse to a single group. Past thirteen
  squares across the fleet, the strip condenses into one menu sectioned by
  gateway.
- The selected gateway survives a quit and relaunch only when **Settings →
  Gateways → At startup, return to Sessions on the last-used gateway** is on.
  The preference and gateway id live in the app's user-data registry, so
  replacing or updating the application bundle does not reset them.
- With more than thirteen profiles on the active gateway, their avatar strip
  condenses into a named profile selector. Large gateway and profile sets can
  therefore coexist without changing the **gateway → profile → sessions** model.
- **This device** remains a first-class gateway even when a remote connection is
  Primary. It can keep local sessions available during a remote outage, but the
  app does not call it "offline mode": the selected model or tools may still
  require internet access.
- The session list, messaging channels, cron jobs, settings, files, and memory
  are all scoped to the active `(gateway, profile)`. Switching from a Telegram
  gateway to a Signal gateway cannot leave the previous gateway's channel groups
  or sessions in the sidebar.
- Desktop loads the local connection registry at startup, even with the status
  bar hidden, and keeps it current when gateways are saved or removed. Opening
  Settings is not required. In Simple mode, the profile rail stays available
  when more than one gateway is registered, even with only a default profile.
  Every gateway in the registry is connected from startup; adding one connects
  it, removing one disconnects it.
- Hovering a profile pre-warms its backend so opening it doesn't pay a cold
  boot. On SSH gateways hovering never starts an extra profile backend on the
  remote — only opening one does.
- The **Capabilities** page (Skills / Tools / MCP) has a matching scope: its
  **Configuring** selector lists every `(profile, device)` agent from the
  union roster, and picking one reads and writes **that machine's** skills,
  toolsets, and MCP servers without switching the Sessions workspace. Hub
  installs, env keys, and MCP setup all land on the selected agent's backend.
  The MCP tab's *hot-reload into a live session* button appears only for agents
  on the gateway the window is connected to; edits on other machines apply on
  their next session.

Add, test, rename, or remove gateways in **Settings → Gateways**. The plug
button beside the profile actions is a shortcut to that single management
home, not a second add flow.

### Sessions and Bot Mode

With **All profiles** selected, the Sessions list shows the sessions of every
registered gateway at once; group it by **Gateway & profile** to give each
gateway its own section. Opening any of those sessions talks to its own
gateway directly — there is no gateway to switch to first. A new chat still
runs on exactly one `(gateway, profile)`: the one you picked, so files, tools,
channels and cron for that chat stay in one execution context. Bot Mode
presents the same union roster, grouped by gateway, so you can open one agent
on a NAS and another on a VPS from one surface.

Direct bot mentions and delegation remain gateway-local by default. Crossing a
backend boundary changes filesystem, credentials, tools, and trust context, so
cross-gateway execution should be an explicit bridge rather than an accidental
side effect of sharing one Desktop window.

## Updating every instance at once

**Settings → Gateways → Update all instances** (shown once more than one
connection is registered) dispatches `hermes update` to every eligible
connection in parallel:

- **Local** updates through the app's own update pipeline (the same flow as
  Settings → Updates).
- **Remote and SSH** connections are told to update themselves via their own
  backend — the update runs on *that* machine. An SSH connection attached to
  the host's gateway is skipped with a note: Desktop does not stop or restart
  that gateway, so run `hermes update` on the host and Desktop reconnects when
  its gateway is back.
- **Hermes Cloud** instances are skipped with a *"Managed by Hermes Cloud"*
  note: the platform manages their versions.

Each instance reports independently, so one unreachable box never wedges the
batch. Backends that manage updates externally (Docker, Nix) refuse politely
with their own message, per row.

You rarely need the Settings button, though: once more than one update target
exists, the app's regular update affordances (**Update now** on the About
panel, ⌘K **Update Hermes**, the update-ready toast) run the same fan-out
automatically — active backend first, then every other eligible gateway, then
the desktop app itself last. See
[Updating](./desktop.md#updating) in the desktop guide.

## Security notes

- **Where connections and tokens live.** The saved list is
  `gateway-connections.json` in your Hermes home (beside `ui-preferences.json`):
  labels, URLs, SSH hosts, and each connection's session token and extra
  headers. Sign-in (OAuth) credentials, keyed by connection, are in
  `gateway-connection-tokens.json` next to it. Both are owner-only (0600)
  files, written by the Electron main process and by the Webapp's server,
  which share them; the renderer and plugins never see token bytes.
- **Secrets are plain text inside those files.** File permissions are the
  protection: the Webapp's server has to read the credentials, so they are not
  run through the OS keychain. A secret an older build encrypted with the
  keychain is decrypted once when it is copied in; one that will not decrypt
  is kept as it was and listed in the file's `importNotices`, never dropped.
- **One-time import from the old files.** The first launch of a build with
  the shared list copies `connections.json`, `connection.json` and
  `native-oauth-tokens.json` from the app's user-data directory into the
  shared files. The old files are left untouched (older builds keep working)
  and are not read again, so removing a connection here or in the Webapp
  sticks across restarts. Removing a connection also clears its sign-in
  credentials and its cookie session.
- The plugin SDK's `host.connections()` deliberately returns labels, kinds,
  and the primary id — never token material.

## For plugin authors

The Desktop [plugin SDK](../developer-guide/desktop-plugin-sdk.md) exposes the
multi-gateway surface directly:

- `host.connections()` — the registered connection list (labels, kinds,
  primary; never token bytes).
- `host.agents()` — the union roster: one row per `(gateway, profile)` with
  the precomputed `@name-device` handle.
- `host.ensureAgent(connectionId, profile)` — activate an agent's gateway so
  subsequent `host.request` calls hit its backend.
- `host.warmAgent(connectionId, profile)` — fire-and-forget socket pre-warm
  (hover-intent).

All four are feature-detected: on an older Desktop build they're absent and a
plugin should fall back to the single-gateway `profiles.list` flow. Bot Mode's
multi-gateway roster is the reference consumer.

## Troubleshooting

- **"Connection test failed"** — the backend isn't reachable at that URL from
  this machine. Check that `hermes serve` is running on the remote host, the
  port is open, and (for token auth) the token is current. Re-run **Test**
  after fixing.
- **An agent shows but won't open** — run **Test** on its connection. The
  WebSocket leg failing while HTTP passes usually means a proxy, firewall, or
  gateway auth/origin guard is blocking `/api/ws`.
- **A remote gateway is missing from the roster** — its backend is down or
  unreachable; the roster lists it under gateways with the error, and Desktop
  keeps redialing it in the background.
- **"Update Hermes Desktop to chat with agents on other connections"** — the
  app predates the multi-connection stack; update the desktop app itself.
- **Duplicate device names** — not possible; names are enforced unique at
  save time. If a migrated name collided, it was suffixed (`Homelab 2`).
- **"Could not save the connection"** — most commonly a missing **Name**, a
  name already in use, or a malformed **Gateway URL** / **SSH host**; the
  error message names the exact violation.
