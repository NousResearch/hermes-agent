---
sidebar_position: 5
---

# Connecting Desktop to Many Hermes Instances

Register every Hermes backend you own — the local runtime, remote machines on
your LAN or VPS, SSH hosts, and Hermes Cloud instances — in one desktop app,
and use the agents on all of them side by side. Every registered machine is
connected all the time: Desktop dials each one when it starts, keeps its
connection open, and redials it if it drops, so there is no switching cost and
background agents keep streaming whichever machine you are looking at.

This is the desktop-side complement to
[Running Many Gateways at Once](./multi-profile-gateways.md): that page is
about hosting several gateways on one machine; this one is about one desktop
app talking to several machines.

## Where to find it

Everything lives on the unified **Settings → Machines** page (older builds had
separate **Gateway** and **Connections** pages; legacy Connections deep links
redirect there). Three doors lead to it:

- **Settings → Machines** — the page itself (**Cmd/Ctrl+,**, then
  **Machines** in the settings nav). The connections registry is a section
  of that page, below the machine-level connection-mode controls.
- **The sidebar agent rail** — the plug button at the right end of the rail
  (tooltip: **"Connect another Hermes gateway…"**) deep-links straight to
  the Machines page. It is always visible, even before you have created
  a second agent or a second connection.
- **The command palette** — **Cmd/Ctrl+K**, then type *Machines* (also
  matches *connections*, *add gateway*, *remote*, *ssh*, *instances*).

## The machine registry [#the-gateway-registry]

The **Saved connections** page of **Settings → Machines** manages a named
list of machines running Hermes. Its intro says it plainly: *"Manage this device and
every machine running Hermes it can reach through remote, SSH, or Cloud connections."*
Each entry is a *connection*:

| Kind | What it is | Auth |
|---|---|---|
| **Local** | "The Hermes runtime managed by this app." | automatic |
| **Remote machine** | "A machine running Hermes reachable over HTTP(S) — LAN, Tailscale, or the internet." | session token or sign-in |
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
  registry fallback for multi-machine calls that do not name a machine.
  **Make primary** does not switch the current Sessions workspace; removing
  the primary falls back to the local entry.
- **At startup, return to Chats on the last-used machine** controls which
  machine Sessions opens after a full app restart. It is off by default, so
  Sessions opens on **Primary**. Turn it on to resume the most recent machine
  that connected successfully. A failed switch is never remembered, and a
  removed or unavailable saved machine falls back to Primary.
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
  remote agent.
- Cloud entries normally come from the Hermes Cloud sign-in/discovery flow at
  the top of the Machines page — the **Hermes Cloud** kind in the add-connection
  editor points you there.

Every registered machine stays connected, and the **Sessions** sidebar can
show all of them at once. Agents, chats, messaging, and cron stay with their
own machine; the app-managed window backend is still chosen by the
connection-mode controls above. **Primary** is the registry fallback and does
not change the current workspace.

### Devices signed in to this machine

Removing a connection above changes only *this* Desktop's list. To see the
other devices signed in to a machine you host (a phone's Webapp, a laptop's
Desktop) and sign one of them out, the gateway keeps a per-device inventory:
each sign-in that machine completes for one device gets its own entry with the
device's label (the `X-Hermes-Device-Name` header, else its browser or app
name), the account and sign-in method, its scope (full access as that
account), and when and from which address it last made contact.

Revoking one entry signs out that device alone: its tokens stop working (API
calls, socket reconnects, refresh), its open live connections close, and the
sign-in provider is asked to end the session too. Every other device, the runs
they are watching, and the machine's saved connections are untouched.

In Desktop, open **Settings → Web access** on the machine itself: **Signed-in
devices** lists each one with its account, access and last contact. **Sign
out** asks first and signs out that device only; if the gateway refuses, the
dialog stays open with the reason. Sign-in methods whose devices share one
credential are named there with why none can be signed out alone.

- Listing and revoking are owner-only: `GET /api/webapp-access/viewers` and
  `POST /api/webapp-access/viewers/<id>/revoke` answer only the Hermes app on
  the machine itself (the same authority as Web Access); a remote viewer gets
  403.
- A native app signed in before the device list was available appears after
  it refreshes. If its provider cannot identify the same login across refreshes,
  signing it out blocks the refreshed credentials but cannot cancel the earlier
  access token or disconnect sockets opened with it. That token works until it
  expires, and those sockets can stay connected until they close.
- **Session token** connections cannot be revoked one at a time: every device
  holds the same deployment token. The inventory reports that method as not
  individually revocable; rotate the token (`hermes webapp --sign-out` for the
  Webapp's browser credential) to sign every such device out.
- The list and every revocation survive a gateway restart: a revoked device
  stays signed out and the others stay signed in. They are kept in
  `dashboard_auth/viewer-grants.json` in the gateway's home (owner-only file
  permissions), which holds fingerprints of the tokens, never the tokens
  themselves. A device revoked after a restart is refused by that record alone;
  for the Username & Password sign-in it also covers re-encoded copies of the
  same login.

## Organizing session groups

In the Sessions sidebar's view menu, choose **Machine & agent** while viewing
all agents. Each machine gets its own collapsible section, with agent
subsections containing their sessions. Two machines with a `default` agent
stay separate. Machine headers start with the saved connection name; agent
headers show the agent name.

Use a machine or agent section's menu to **Rename group**, **Reset name**, **Move up**, or
**Move down**. Renaming changes only the sidebar label, not the machine or agent.
Machines reorder as complete sections, and agents reorder within their own machine.
Drag the section header anywhere (its icon, its name, or the empty space) to
reorder it, or focus the header and use Space, arrow keys, then Space to place
it. Names, order, and collapsed sections
are remembered on this desktop. Collapsing a machine preserves its agents'
individual collapse states. Each agent's new-session action targets that
agent on its owning machine.

The Hermes Cloud panel also lists **Saved Cloud machines** when portal discovery
is signed out. **Use machine** selects an existing saved connection without
changing the default machine; **Active in this window** identifies the current
one. Adding a new instance uses its friendly Cloud name, while existing custom
connection names are preserved. Saved connections still need valid machine
authentication; manage sign-in from the registered connection controls.

## Adding a connection, step by step

1. Open **Settings → Machines → Saved connections** (or click the plug in the
   agent rail).
2. Click **Add connection**.
3. Pick the kind: **Local**, **Hermes Cloud**, **Remote machine**, or **SSH**.
   (**Local** is disabled while the app-managed local entry exists — which is
   almost always; **Hermes Cloud** directs you to the cloud sign-in/discovery
   flow above.)
4. Fill the fields:
   - **Name** — required, unique; the "device name" shown everywhere this
     instance appears (placeholder: `Homelab`). Max 64 characters.
   - *Remote machine only:*
     - **Machine URL** — the base URL of a running Hermes gateway Webapp
       listener (default port `9120`, or an HTTPS URL fronted by Tailscale
       Serve / Cloudflare Tunnel — e.g. `https://homelab.tailnet.ts.net` or
       `http://homelab.lan:9120`). Reverse-proxy path prefixes work.
     - **Authentication** — choose **Session token** (the default) or **Sign in**:
       - **Session token** — paste the dashboard session token from the
         remote machine. When editing, *"Leave blank to keep the saved
         token."*
       - **Sign in** (the OAuth path) — the common browser sign-in path, not
         limited to Nous Portal. The app probes the entered machine URL and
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
     private `serve --isolated` path. On an attached host, each named agent
     you open gets its own SSH connection attached as that agent, so its
     chats and settings are that agent's. If the host does not answer
     whether it supports attaching (for example a probe that hangs), or its
     gateway refuses the attach or does not come up in time, the connection
     fails instead of falling back: the startup screen and **Settings →
     Machines** show the gateway's own reason, followed by the way out. To keep
     every SSH connection on the private `serve --isolated` path, launch
     Desktop with `--no-ssh-gateway-attach`.
5. Click **Save connection** (or **Cancel**).
6. Click **Test** on the new row and wait for *"Reachable"*.

Edit any non-local entry later with the pencil button, or remove it with the
trash button — removal asks for confirmation and reminds you that *"The
instance itself is not touched — you can add it again any time."*

:::info[The remote backend is a running Hermes gateway]
Nothing here works unless the remote **Hermes gateway** is running with its
Webapp listener enabled (`hermes webapp --no-open`, default port `9120`,
fronted by **Tailscale Serve** or **Cloudflare Tunnel** for HTTPS). The desktop
app attaches to it; it does not start it for you (except for SSH connections,
where the app opens the tunnel and attaches to the host's gateway when Desktop
launches, since every machine stays connected). See
[Connecting to a remote backend](./desktop.md#connecting-to-a-remote-backend)
for backend-side setup — **Nous Portal OAuth**, **Tailscale Serve**, and
**Cloudflare Tunnel** guidance.
:::

### Migrating from the single-connection settings

The first launch of a registry-capable build imports your existing settings
automatically: the global connection mode and any legacy per-agent
overrides from Settings → Gateway become named registry entries (deduplicated
by URL/host). (Newer builds no longer offer per-agent overrides in the
Machines settings page — connections are machine-level, and agents
are discovered from the machines you connect.)
The legacy settings file is left untouched, so older builds on the same
machine keep working. If a migrated name collided, it was suffixed
(`Homelab 2`).

## Agents across machines [#agents-across-gateways]

Every [agent](./profiles.md) on every registered connection shows up here.
The union roster is what multi-machine surfaces (and the built-in
[Agents](./bot-mode.md) roster) render:

- When the same agent name exists on several machines, handles disambiguate
  as **`@name-device`** — `research` on your Homelab renders as
  `@research-homelab`, while an agent unique across all machines keeps its
  bare name.
- Every registered machine, SSH included, connects when Desktop starts and
  stays connected: its default agent holds one open connection for the life
  of the window and reconnects through the normal retry backoff when it drops.
  A machine that stops answering (powered off, VPN down) is retried at a
  slower pace, at most every 5 minutes, so it reconnects by itself once it is
  back. A permanent startup failure (a broken local install) stays parked until
  an explicit retry, recovery signal or connection edit. The
  machine's dot in the sidebar (and its status in the machine menu and on the
  Machines page) follows that connection: green while it is open, orange while
  it dials, grey once it drops. An unreachable machine reports per-row instead
  of breaking the roster. With a
  remote primary, **This device** is kept connected too when Hermes is
  installed here, so its local gateway starts with Desktop. Terminals and
  running work on a machine keep going when you pick another one.
- **Terminals run on the machine you pick.** A new terminal opens on the
  machine in front (the remote one when a remote is active); the chevron
  beside **+** in the terminal rail, or a right-click on **+**, opens one on
  This device or any other saved machine. Every tab on another machine carries
  that machine's name, and once tabs run on more than one machine This device
  tabs are named too. A tab keeps its machine for good. On an SSH machine the
  shell is a login shell over that SSH connection. On a URL or Cloud machine it
  is that gateway's own host terminal: the shell runs as the remote gateway's
  user under its `terminal` settings, opened with a one-use ticket that the
  connection's own sign-in mints and the socket presents outside its URL. A
  remote whose Hermes predates host terminals says so in the tab instead of
  opening a shell here. Removing a machine closes its terminals and ends their
  shells on it first.
- Opening an agent dials **its own machine** — chats, sessions, and memory
  live on the machine that owns the agent, exactly as if you were using
  that instance directly.

Each `(connection, profile)` pair gets its own socket, and Desktop caches the
gateway descriptor it dialed so the next open joins the same connection —
background agents keep streaming while you look at another machine. Desktop
never spawns or reaps a *remote* gateway; each one owns its own lifetime. For a
**local** agent, the first open runs `hermes gateway ensure`, which attaches
to that agent's running gateway or, when there is none, installs and starts a
persistent per-agent gateway (a systemd/launchd service where one exists,
otherwise a detached daemon). That gateway keeps running after you close the
app — it has no idle shutdown — until you stop it with `hermes gateway stop`.

Approval buttons route back to the session's owning backend, not whichever
agent is currently selected. For a local secondary agent, Desktop can use
the socket that delivered the request even when the cached session binding is
missing. Saved session ownership still takes precedence, and deleting or
renaming that local agent clears this temporary route rather than reconnecting
an obsolete backend.

### Machines, agents and scope [#gateways-profiles-and-scope]

The sidebar foot follows one hierarchy: **machine → agent → sessions**.
Machines are computers or hosted backends; each agent is isolated from the
others and lives on one machine.

- With one registered machine, no machine control is added. Local-only Desktop
  keeps the same agent rail and keyboard flow as before.
- With several machines, the sidebar shows one named machine selector. Its device,
  cloud, network, or terminal icon identifies the connection type; agent
  avatars remain a separate control after the divider. The same selector scales
  from two machines to a larger fleet without turning backends into agent-like
  glyphs or crowding agent actions out of the rail. Picking a machine is
  instant: it is already connected, nothing is wiped, there is no confirmation,
  and sessions on the machine you leave keep running.
- Selecting a machine restores the last agent used there. The home pill
  returns to its default agent and the layers pill shows **All agents on
  this machine**. **Cmd/Ctrl+1–9** continue to switch agents within the
  active machine whenever no pane has a tab strip to claim them.
- With several machines the agent rail is a **fleet rail**: every registered
  machine's agents sit on the one strip, each group headed by that machine's
  kind glyph (device, network, terminal, cloud) — the same glyph the machine
  selector uses. Only the selected agent is highlighted; every other square,
  on any machine, has the same unselected look. Hovering another machine's
  square names its machine (`omer · This device`), so two same-named agents
  on different machines never read alike.
- Clicking another machine's square is an agent pick on that machine, landing
  on that exact `(gateway, profile)` with a fresh draft there. An agent whose
  backend is not open yet spins while it is dialed; a dead target fails the
  click with a message and leaves everything you had in front untouched.
  Groups keep registry order whichever machine is active, so a square never
  moves under the pointer that clicked it. Right-click on another machine's
  square offers **Open**, **Color**, **Rename**, **Edit SOUL.md** and
  **Delete**, all executed on the square's own machine; the delete
  confirmation names the machine. Picking **This device** asks for
  confirmation only when Hermes is not installed on this computer yet.
- A machine the last enumeration could not reach keeps its squares, marked
  with an amber dot on its glyph — a sleeping box is still yours. Two
  registrations of one backend collapse to a single group. Past thirteen
  squares across the fleet, the strip condenses into one menu sectioned by
  machine.
- The selected machine survives a quit and relaunch only when **Settings →
  Machines → At startup, return to Chats on the last-used machine** is on.
  The preference and machine id live in the app's user-data registry, so
  replacing or updating the application bundle does not reset them.
- With more than thirteen agents on the active machine, their avatar strip
  condenses into a named agent selector. Large machine and agent sets can
  therefore coexist without changing the **machine → agent → sessions** model.
- **This device** remains a first-class machine even when a remote connection is
  Primary. It can keep local sessions available during a remote outage, but the
  app does not call it "offline mode": the selected model or tools may still
  require internet access.
- The session list, messaging channels, cron jobs, settings, files, and memory
  are all scoped to the active `(gateway, profile)`. Switching from a Telegram
  machine to a Signal machine cannot leave the previous machine's channel groups
  or sessions in the sidebar.
- Desktop loads the local connection registry at startup, even with the status
  bar hidden, and keeps it current when machines are saved or removed. Opening
  Settings is not required. In Simple mode, the agent rail stays available
  when more than one machine is registered, even with only a default agent.
  Every machine in the registry is connected from startup; adding one connects
  it, removing one disconnects it.
- Hovering an agent pre-warms its backend so opening it doesn't pay a cold
  boot. On SSH machines hovering never starts an extra agent backend on the
  remote — only opening one does.
- The **Capabilities** page (Skills / Tools / MCP) has a matching scope: its
  **Configuring** selector lists every `(profile, device)` agent from the
  union roster, and picking one reads and writes **that machine's** skills,
  toolsets, and MCP servers without switching the Sessions workspace. Hub
  installs, env keys, and MCP setup all land on the selected agent's backend.
  The MCP tab's *hot-reload into a live session* button appears only for agents
  on the machine the window is connected to; edits on other machines apply on
  their next session.

Add, test, rename, or remove machines in **Settings → Machines**. The plug
button beside the agent actions is a shortcut to that single management
home, not a second add flow.

### Sessions and the Agents pane [#sessions-and-bot-mode]

With **All agents** selected, the Sessions list shows the sessions of every
registered machine at once; group it by **Machine & agent** to give each
machine its own section. Opening any of those sessions talks to its own
machine directly — there is no machine to switch to first. A new chat still
runs on exactly one `(gateway, profile)`: the one you picked, so files, tools,
channels and cron for that chat stay in one execution context. The Agents pane
presents the same union roster, grouped by machine, so you can open one agent
on a NAS and another on a VPS from one surface.

Direct agent mentions and delegation remain machine-local by default. Crossing a
backend boundary changes filesystem, credentials, tools, and trust context, so
cross-machine execution should be an explicit bridge rather than an accidental
side effect of sharing one Desktop window.

## Seeing which machine is behind

Every row on **Settings → Machines** shows the Hermes version that machine is
running (for example `v1.0.3`), read from the machine itself. A machine with an
update waiting carries an **Update available (v1.0.2 → v1.0.3)** badge and its
own **Update** button, so you can update just that one. A Hermes Cloud machine
shows its version with **Updated by Hermes Cloud** and no button: the platform
updates it. A machine Hermes cannot reach right now reads **Version unknown**
rather than claiming it is up to date.

These background checks never wake a machine: Hermes asks only machines it
already has a connection open to, so it does not open an SSH tunnel or start a
backend just to read a version. A machine you have not opened since launch
reads **Version unknown** until you open it, or until **Update all** or its
**Update** asks it directly. This device's row follows the app's own updater,
which is what updates it.

**Settings → About & Updates** lists every saved machine once, in the same
order as Settings → Machines, whichever machine the window is on: each row
shows the machine's name, its version and its status (**Up to date**,
**Update available (v1.0.2 → v1.0.3)**, **Version unknown** or **Updated by
Hermes Cloud**), and its own **Update** button when it is behind. The machine
this window is on wears a **This window** tag; switching windows moves the
tag, never the row. **This device** is the desktop app and the Hermes agent it
runs: its version is the app's, and its **Update** is the app's own update,
which brings the local agent current too (a packaged app ships the agent
inside it; a source checkout's update runs `hermes update` on the tree the app
is built from). Its row also keeps **What's new**. Above the list,
**Check for updates** asks every machine again, and **Update all** updates
every machine that is behind (the same plan as Settings → Machines). The
update channel and background-download rows sit under **Updates** below the
list. When an update waits on any saved machine — not only the one the
window is on — the **Update available** row at the bottom of the left rail
appears (hover it to see which machine) and opens Settings → Machines. When the
window is on the machine that is behind, the updates window names it: *Cloud
box: update available — Currently on v1.0.2. Updating installs v1.0.3.*

## Updating every instance at once

**Settings → Machines → Update all instances** (shown once more than one
connection is registered) first asks every machine for its version, then lists
each one with what will happen to it — `v1.0.2 → v1.0.3`, **Up to date**, or
left as is when it could not be checked. Only the machines that are behind are
updated; when none are, Hermes says so and updates nothing (or names each
machine it could not check). Each machine gets one bounded check, so one that
is asleep or offline does not hold up the rest. It dispatches
`hermes update` to those connections in parallel:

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
automatically — active backend first, then every other eligible machine, then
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
multi-machine surface directly:

- `host.connections()` — the registered connection list (labels, kinds,
  primary; never token bytes).
- `host.agents()` — the union roster: one row per `(gateway, profile)` with
  the precomputed `@name-device` handle.
- `host.ensureAgent(connectionId, profile)` — activate an agent's machine so
  subsequent `host.request` calls hit its backend.
- `host.warmAgent(connectionId, profile)` — fire-and-forget socket pre-warm
  (hover-intent).

All four are feature-detected: on an older Desktop build they're absent and a
plugin should fall back to the single-machine `profiles.list` flow. The Agents
plugin's multi-machine roster is the reference consumer.

## Troubleshooting

- **"Connection test failed"** — the gateway Webapp isn't reachable at that URL
  from this machine. Check that the Hermes gateway is running with the Webapp
  listener enabled (`hermes webapp --status`) on the remote host, your
  Tailscale Serve / Cloudflare Tunnel / TLS reverse proxy is forwarding to it,
  and (for token auth) the token is current. Re-run **Test** after fixing.
- **An agent shows but won't open** — run **Test** on its connection. The
  WebSocket leg failing while HTTP passes usually means a proxy, firewall, or
  gateway auth/origin guard is blocking `/api/ws`.
- **A remote machine is missing from the roster** — its backend is down or
  unreachable; the roster lists it under machines with the error, and Desktop
  keeps redialing it in the background.
- **"Update Hermes Desktop to chat with agents on other connections"** — the
  app predates the multi-connection stack; update the desktop app itself.
- **Duplicate device names** — not possible; names are enforced unique at
  save time. If a migrated name collided, it was suffixed (`Homelab 2`).
- **"Could not save the connection"** — most commonly a missing **Name**, a
  name already in use, or a malformed **Machine URL** / **SSH host**; the
  error message names the exact violation.
