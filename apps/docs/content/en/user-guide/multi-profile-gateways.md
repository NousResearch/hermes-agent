---
sidebar_position: 4
---

# Running Many Gateways at Once

Operate multiple [agents](./profiles.md) — each with its own bot tokens,
sessions, and memory — as managed services on a single machine. This page
covers the operational concerns: starting them all together, viewing logs
across agents, preventing the host from sleeping, and recovering from common
launchd/systemd quirks.

If you only run one Hermes agent, you don't need this page — see
[Agents](./profiles.md) for the basics. And if your instances live on
*different* machines that one desktop app should reach simultaneously, see
[Connecting Desktop to Many Hermes Instances](./multi-connection-desktop.md).

## When to use this

You want this setup when you have two or more Hermes agents that should all
be online at the same time. Common reasons:

- A personal assistant on one Telegram bot and a coding agent on another
- One agent per family member or one per Slack workspace
- Sandbox + production instances of the same configuration
- A research agent + a writing agent + a cron-driven bot — each with isolated
  memory and skills

One gateway process per host serves every agent: the default agent's gateway
is the host, and it brings up each agent's enabled platforms under that
agent's own credentials. You install and supervise that one process — a
LaunchAgent, a systemd user service (or a system service with
`sudo hermes gateway install --system`, which runs as the invoking user via
`User=`), a Windows Scheduled Task, or an s6/Docker service. This guide covers
managing the agents it serves.

## Quick start

```bash
# Create profiles (once)
hermes profile create coder
hermes profile create personal-bot
hermes profile create research

# Configure each agent's bot tokens and model
hermes -p coder setup
hermes -p personal-bot setup
hermes -p research setup

# Install and start the one host gateway from the default agent
hermes gateway install
hermes gateway start
```

That's it — one gateway serves all three agents (and the default agent),
each with its own bots, sessions and memory, restarting automatically on
crash and on user login. A named agent's `gateway install` / `gateway start`
does not create a second process: it is refused with
"Profile 'coder' does not get a gateway of its own." (exit 78) unless the host
already serves it. To take one agent offline without stopping the others, see
[Stopping one agent](#stopping-one-profile-without-stopping-the-host). A
separate process per agent is only for the
[boundary cases](#no-new-per-profile-gateways) that need `--force`.

## One gateway for all agents (multiplexing) [#alternative-one-gateway-for-all-profiles-multiplexing]

The host is a **single multiplexing gateway**: one gateway process — whichever
agent launched it — becomes the sole inbound process and serves messages for
*every* agent on the box.

The default agent's lifecycle verbs target that process. Named agents can
stop or restart just their own bots without stopping the host:

- `hermes -p <name> gateway run` while it is live **attaches** instead of
  starting a second process: it prints the host gateway's PID and served set and
  exits 0. If `<name>` is not served yet, it asks the host gateway to re-scan
  `profiles/` and attaches once the answer includes it; it refuses (non-zero)
  only when the host gateway cannot be made to serve it.
- `hermes gateway start --all` / `restart --all` mean *the one host
  multiplexer*. They never sweep every gateway process on the box; an agent
  that still runs its own gateway is reported, never killed, with the
  `hermes gateway migrate --multiplex` one-liner.
- `hermes gateway run --replace` takes over the process **serving this
  agent**, whichever agent launched it. When the host owner is another
  agent's standalone gateway (an unmigrated per-agent fleet) it never serves
  this agent, so `--replace` starts beside it exactly as a plain `run` does,
  instead of refusing and respawn-storming under the supervisor. An older Hermes
  wrote a systemd drop-in (`hermes-gateway.service.d/20-replace.conf`) that
  forced `--replace` onto the unit; `hermes update` / `hermes gateway restart`
  now remove that file. `hermes gateway run --force` starts a separate gateway
  without asking the host process at all (the escape hatch when it is wedged or
  answering wrongly).
- Under a service supervisor the attach exits 75, not 0 — systemd, s6 and
  launchd all restart a 75 after a short delay, so the unit keeps retrying and
  takes over by itself the moment the host process goes away.
- Two units started at once can both see no host process yet; the host lock
  decides which one runs, and the loser exits 75 and attaches on the retry.
  `--replace` does not skip that check (every generated unit carries it), only
  `--force` does.

Multiplexing is **on by default** (`gateway.multiplex_profiles` defaults to
`true`), with one safety rule: an *unset* flag is a request the default gateway
settles at boot, never a verdict. Each start it runs the same preflight as
[`hermes gateway migrate --multiplex`](#migrating-from-per-profile-gateways) and
multiplexes only when the fold would have been safe — two
or more agents, no secondary still running its own gateway (live process or
installed service, or under s6 a per-agent slot that is actually *up*), no
duplicate bot credential, and no port-binding platform without a `/p/<profile>/`
ingress. **Unset means on**: when nothing blocks, the gateway multiplexes and
writes `gateway.multiplex_profiles: true` into the default agent's
`config.yaml` (comments preserved) so the file says what the runtime does.
Otherwise it comes up serving the default agent only and says so **loudly** on
a host with other agents: a boxed warning at gateway start naming the agents
that are not served, the blocker, and the fix; the same box in the `hermes
update` summary and `hermes gateway status`; a banner in the dashboard
(`/api/status` carries `multiplex_standalone_reason`). A single-agent install
is not warned — there is nothing to serve. Nothing is written on a refusal.

An **explicit** `true` bypasses migration preflight, except for a launching
agent that opts out with `gateway.standalone: true`:

- `gateway.multiplex_profiles: true` (what the migration writes) multiplexes
  regardless of the preflight — you, or the migration, made the call.
- `gateway.multiplex_profiles` has **one valid value right now: `true`**, and
  it is written for you. An unset key resolves on and is made explicit in the
  default agent's `config.yaml`. `false` is **retired**: the gateway rewrites
  it to `true` in place and prints a one-time boxed notice at that start and in
  the next `hermes update` summary — never a silent flip. A per-agent gateway
  is `gateway.standalone: true` in that agent's own config (a temporary shim,
  not a supported topology) or `--force` for the boundary cases below.
- `GATEWAY_MULTIPLEX_PROFILES` in the process environment overrides the
  unset-key decision the same way an explicit `true` does.
- `gateway.standalone: true` in a **named** agent's own `config.yaml`
  (`profiles/<name>/config.yaml`) is a **temporary compatibility shim** (see
  [below](#temporary-gatewaystandalone-true)): the host gateway does not serve
  that agent, and the agent runs its own gateway without `--force`. Its gateway serves only itself, even if
  `multiplex_profiles: true` is also set (see
  [No new per-agent gateways](#no-new-per-profile-gateways)). Set on the
  default agent it is ignored with a warning — the default agent is the
  host gateway. There is no environment variable for this key.

Other processes (`hermes -p <name> gateway start`, the dashboard, `hermes gateway
migrate`) never guess how an unset flag was settled: they read the running
default gateway's `served_profiles` record, and fall back to the explicit flag
only when no gateway runs.

### Why one host gateway [#when-to-prefer-multiplexing]

- No N supervisor units, N ports, and N PID files to keep in step on a
  container or VPS.
- Many low-traffic agents that don't each justify a full process.
- You want a single thing to start, monitor, and restart.

One-process-per-agent is no longer a topology to *choose* implicitly: a named
agent's `gateway install` / `gateway start` refuses without `--force` (see
[No new per-agent gateways](#no-new-per-profile-gateways)). An agent that
still needs its own gateway while a multiplexing gap is open can set the
temporary `gateway.standalone: true` in its own `config.yaml`; where a real
boundary blocks the fold — a fleet split across
UNIX users, or a `HERMES_HOME` outside `<default home>/profiles/` — every
agent keeps `--force` as its path.

### Pinning the flag

With the flag unset, the default gateway decides at each boot (above). To pin
it, set it on the agent whose gateway runs as the host process (usually the
**default agent**) and restart its gateway — `true` forces multiplexing even
where the boot preflight would have held back (`false` is retired and ignored):

```bash
hermes config set gateway.multiplex_profiles true
hermes gateway restart
```

Equivalently, in the default agent's `~/.hermes/config.yaml`:

```yaml
gateway:
  multiplex_profiles: true
```

(The flag is also accepted as a top-level `multiplex_profiles: true` for
convenience.) When multiplexing, the default gateway enumerates every agent,
brings up each agent's enabled platforms under that agent's own
credentials, and routes each inbound message to the agent it belongs to. Each
turn resolves the routed agent's config, skills, memory, SOUL, **and provider
keys** — credentials are never shared across agents.

The host automatically serves unparked secondary agents. Use `gateway start`
on a parked agent to bring it back online.

### Stopping one agent without stopping the host [#stopping-one-profile-without-stopping-the-host]

For a named agent served by the host multiplexer:

```bash
hermes -p coder gateway stop     # park coder; other profiles keep running
hermes -p coder gateway start    # unpark coder and serve it again
hermes -p coder gateway restart  # reconnect coder with its current configuration
```

`stop` writes `gateway.parked` in the agent home before asking the host to stop
that agent's adapters and exclude its cron jobs from subsequent ticks. The
marker persists across host restarts. Its contents are ignored; an empty file
is sufficient. Provisioning can pre-create
`<profiles-root>/coder/gateway.parked` so an installed agent stays offline.
Parking does not delete the agent, its sessions, or its scheduled jobs.

`start` removes the marker, then asks a running host to serve the agent.
Without a running host it removes the marker and follows the normal start
path; start the host from the default agent if prompted. `restart` unserves
and serves the agent without writing a parked marker, re-reading its config.
On a **parked** agent with no live per-agent gateway, `restart` behaves as
`start`: it removes the marker and hot-serves the agent (a gateway started
with `--force` beside the marker keeps its own restart instead).
These operations do not terminate work already dispatched by a cron tick.

The host also rescans every 30 seconds: adding the marker by hand unserves the
agent; removing it by hand makes it eligible again. If the control socket
does not confirm the request, the CLI says so and the next rescan applies the
marker state. Adapter teardown or connection can take additional time.
`hermes -p coder gateway status` reports
`parked (hermes -p coder gateway start)` while the marker exists.

The launch agent cannot be unserved. The default agent's marker is ignored
with a warning; its lifecycle verbs and the `--all` variants retain their
whole-host behavior. A separately running `--force` gateway retains its own
process lifecycle.

The dashboard and Desktop **Stop** / **Start** buttons for a served agent do the
same thing: Stop parks it (`/api/gateway/stop?profile=coder` spawns
`hermes -p coder gateway stop`), Start unparks it while a host gateway is live,
and `/api/status` lists `parked_profiles`. Start on a named agent that is
*not* parked still answers `409` — it would need a gateway of its own.

#### Parked vs `gateway.standalone: true`

The two never apply to the same agent at the same time, and neither one
implies the other:

| Agent | Host serves it | `-p X gateway stop` | `-p X gateway start` |
|---|---|---|---|
| Served (default case) | yes | parks it (marker + `unserve-profile`) | already served |
| Parked (`gateway.parked` exists) | no, until unparked | already parked | unparks (marker removed + `serve-profile`) |
| Standalone (`gateway.standalone: true`) | never | stops **its own** gateway process; writes no marker | starts its own gateway |

`gateway.standalone` wins: the host never writes `gateway.parked` for a
standalone agent and never serves it, parked or not, so `stop` and `start` on
that agent keep their per-process meaning. Parking is the multiplex-native way
to take one agent offline — it is what closes the "per-agent stop/restart"
gap the [temporary shim](#temporary-gatewaystandalone-true) was kept open for.

### Agents a plugin runs elsewhere [#profiles-a-plugin-runs-elsewhere]

A plugin that runs an agent's whole backend somewhere other than this host (for
example in a sandbox) marks the agent with
`<hermes root>/profiles_run_elsewhere/<profile>.json`, containing
`{"plugin": "<plugin name>", "since": "<ISO 8601 time>"}`. While that file
exists, nothing on the host runs the agent, whether or not the plugin is
running:

- the host gateway does not serve it (platforms, cron, Kanban watchers,
  `/p/<profile>/` routes), and the Desktop cron ticker skips it;
- no agent is built for it, one built before it was marked runs
  no further turn, and no cron ticker on the host (the gateway's, the
  Desktop's, a cron provider's built-in fallback) runs its jobs;
- `hermes -p <profile> chat`, `acp`, `cron run`, `cron tick`, `serve` and
  `dashboard` exit with a message naming the plugin;
- `hermes -p <profile> gateway run` exits 78, and `hermes gateway ensure`
  refuses it (`profile_runs_elsewhere`);
- the dashboard's cron, session, file and Webapp requests for it answer `409`,
  and the Kanban dispatcher leaves cards assigned to it in `ready`
  (`skipped_nonspawnable`).

The default agent can be marked too. The host gateway runs as the default
agent, so it then refuses to start; stop it before marking `default`. A
running host gateway drops a newly marked named agent at its next rescan
(30 seconds). A gateway or a `hermes serve` / `hermes dashboard` backend that
was started as the marked agent itself is not stopped by the marker: it runs
no further turn and no cron job for the agent, but it stays up until it is
stopped, so stop it before marking. A marker that cannot be read still counts;
only the plugin name is then unknown.

While an agent is marked, host processes load no env file and no secret source
from its home when they start: a `hermes -p <profile> …` command, and a plugin's
own host process started under that home, read no `.env` or `.op.env` there and
resolve none of its `secrets:` sources, and a host gateway or dashboard that
serves the agent resolves none of them either. The marking plugin supplies
what its own host process needs. A command that looks up one value later gets
none from that `.env` either, so `hermes -p <profile> status` and `hermes -p
<profile> config` show the agent's keys as not set, with one line saying why;
a key saved through the plugin's host process is still written to the file.
Host commands also start nothing the agent's own files name: `hermes -p
<profile> hooks test` runs no shell hook, and `hermes -p <profile> mcp test`
(or `mcp add`) refuses before it starts or calls an MCP server.

The marker lives under the Hermes root, never in an agent home, so the
agent's own backend cannot remove it. Host-side plugin code sets, reads and
clears it with three functions of the
[public plugin API](../developer-guide/plugins/public-api.md):

```python
from hermes_cli.profiles_run_elsewhere import (
    clear_profile_run_elsewhere, mark_profile_run_elsewhere, run_elsewhere,
)

mark_profile_run_elsewhere("ops", "my-plugin")   # before the backend starts elsewhere
entry = run_elsewhere("ops")                     # entry.plugin == "my-plugin"; None when unmarked
clear_profile_run_elsewhere("ops", "my-plugin")  # once that backend has stopped
```

`mark_profile_run_elsewhere` and `clear_profile_run_elsewhere` raise
`ValueError` for a marker another plugin owns. Other writers write the file
under a name that starts with `.` in that folder and rename it over
`<profile>.json`. Only a missing folder means that nothing is marked: if
anything else is in its place, or it cannot be read, the host runs no agent
until that is fixed. The one exception is a process that is denied the folder.
The plugin keeps the folder out of the backend it runs, so such a process
applies none of these refusals, and that backend keeps running its own
agent. To run the agent on this host again,
turn it off in the plugin. If the plugin is no longer installed or no longer
loads, the refusal names the marker file: deleting that file lets Hermes run
the agent on this host again. Do not delete it while the plugin still runs
the agent.

### No new per-agent gateways [#no-new-per-profile-gateways]

By default, one host gateway serves every agent, and a named agent does
not get a gateway of its own. Without the opt-out below,
`hermes -p coder gateway install` (or `start`, `run`, and
the service step of `hermes -p coder setup`) refuses with exit 78 whether or not
a host gateway is running right now:

```
❌ Profile 'coder' does not get a gateway of its own.
  Exactly one gateway per host is the inbound process for every
  profile. Starting a separate gateway for this profile would
  double-bind its platforms (two pollers on one bot token, port
  conflicts).

  Install or start the host gateway from the default profile; it serves this one too:

    hermes gateway install

  Or fold an existing per-profile fleet onto one host gateway:

    hermes gateway migrate --multiplex

  A separate per-profile gateway (for a fleet split across UNIX users or a
  HERMES_HOME outside profiles/) needs --force:  hermes -p coder gateway install --force

  Temporary compatibility path while multiplexing gaps are closed: set
  gateway.standalone: true in profiles/coder/config.yaml,
  then wait for the host gateway to rescan (<=30s) or send its rescan-profiles control verb.
  (gateway.standalone is a temporary compatibility shim while multiplexing gaps are fixed;
  it will be removed once they are — plan to fold this profile with `hermes gateway migrate --multiplex`.)
```

When the host gateway is already running and serves the agent, the first
line reads `The host gateway already serves profile 'coder'.` with the owner's
PID and served set, and the pointer is `hermes -p default gateway restart`.
The dashboard's **Start** button for a named agent returns the same refusal.

### Temporary: `gateway.standalone: true`

:::warning[Temporary backwards compatibility, not a topology we keep]
Multiplex-only is the direction: one gateway per host serves every agent. The
switch landed before every gap was closed — the WhatsApp bridge and relay on
secondary agents, and dashboard scoping are the open ones; per-agent
stop/start/restart is closed by
[parking](#stopping-one-profile-without-stopping-the-host) — and fleets that
relied on per-agent gateways lost them overnight.
`gateway.standalone: true` exists so those fleets keep working **while those
gaps are fixed**. It will be removed once they are, with a release-notes notice
ahead of time; every surface that prints it says so. Do not build new setups on
it: if you are starting fresh, run the host multiplexer. If a gap blocks you
today, set the key, and file or upvote the issue for the gap so we can remove
the shim sooner.
:::

Set `gateway.standalone: true` in the agent's own `config.yaml`:

```yaml
# profiles/coder/config.yaml
gateway:
  standalone: true
```

The host gateway then does not serve the agent, and the boot log
records `profile 'coder' is standalone (gateway.standalone: true); not served
by this gateway`. `hermes -p coder gateway install|start|run` works without
`--force`. If the running host still lists the agent in its served set,
the command refuses until it rescans: wait for the next rescan (at most 30
seconds under normal operation), or send the `rescan-profiles` control verb
to the host gateway. No host restart is required.

Removing the key makes the agent eligible for the host again. While the
agent's own gateway is live, the host skips adding it and logs that it must
be stopped first. Stop that gateway; the host takes the agent on its next
rescan.

A standalone agent's adapters, cron, webhook ingress and Kanban
notifications run only while its own gateway runs, not under the host
multiplexer or `hermes serve`. Point webhook clients at the standalone
gateway's own listener; the host's `/p/<profile>/` ingress no longer serves
it. That listener resolves its port from the agent's own `.env` or
`config.yaml`, so when both it and the host gateway enable the API server or
webhook ingress, give the agent its own `API_SERVER_PORT` / `WEBHOOK_PORT`;
two gateways left on the defaults both try to bind them. The cron destination picker still lists standalone agents as
`bot-chat:<name>` targets, but the host cannot deliver to those targets.

`hermes -p coder gateway status` prints `standalone by config
(gateway.standalone: true)` before the agent's own gateway state, and
`hermes gateway status` (default) lists it as `standalone by config: coder`
after the served set. `hermes gateway migrate --multiplex` leaves the agent
alone and prints it as `Standalone by config (gateway.standalone: true), left
alone`. The WhatsApp bridge and relay run in the agent's own gateway, as in
any standalone gateway.

`--force` is not the path for this shim; it remains the escape for the two
boundary cases the refusal names (a fleet split across UNIX users, a
`HERMES_HOME` outside `profiles/`): it installs a real per-agent service, and
that service (its `ExecStart` carries no `--force`) keeps starting normally
afterwards.

### What changes when multiplexing is on

Multiplexing changes how a few things behave. None of these apply to an agent
that opts out with `gateway.standalone: true` or runs a separate `--force`
gateway on a blocked host.

#### 1. Secondary agents must not start their own gateway [#1-secondary-profiles-must-not-start-their-own-gateway]

With a multiplexer running, a named agent's `gateway run` attaches to it;
`gateway install` refuses to create another process (exit code 78). The CLI
refuses before touching a service manager, preventing a permanently failed
systemd unit or a launchd respawn loop. Use the per-agent `stop`, `start`, and
`restart` commands above to manage a satellite inside the host. `hermes gateway
stop` on the default agent still takes every served agent offline.
The dashboard and Desktop app follow the CLI: for a served agent the "Stop" action
parks it and "Start" unparks it (see above); "Start" on an unparked named agent
answers `409` with the same explanation (rendered as an inline notice on the System
page). "Restart" restarts the multiplexer (the process that actually serves the
agent) instead of spawning a `-p coder gateway restart` that
could only fail. Because that restart reconnects every bot on the device, both apps
first ask *"Restart the shared gateway? All bots on this device reconnect: default,
coder, research"* (the list is the running gateway's `served_profiles`) and report
*"Shared gateway restarted (3 bots)"* when it completes. A standalone agent keeps
the plain restart. `/api/status?profile=coder` carries the same list as
`gateway_shared_with` (null for a standalone gateway).
"Served" is read from the running gateway's own record (`served_profiles` in the
default home's `gateway_state.json`), so it stays correct when the multiplexer was
enabled only through `GATEWAY_MULTIPLEX_PROFILES` in the default agent's
environment, or when agents were added after the gateway started.

The setup flows follow the same rule: `hermes -p coder setup gateway`, `hermes -p coder setup`,
`hermes -p coder gateway setup` and `hermes -p coder import` configure the agent's bots but
skip the "install the gateway background service" step for a served agent, printing
*"Agent 'coder' is already served by the default multiplexer"* instead of registering a
stray unit or plist that could only sit dead. Add the bot token and the running multiplexer
picks it up.

The multiplexer is the single inbound process; a second agent gateway would
double-bind that agent's platforms. An agent that deliberately wants a
separate process opts out with `gateway.standalone: true` (see
[No new per-agent gateways](#no-new-per-profile-gateways)); pass `--force`
(accepted by `run`, `start`, `install` and `restart`) only where a boundary
blocks the fold. The cross-agent
lifecycle wrapper script earlier on this page is therefore **not** used in
multiplex mode — manage the host or its named agents directly.

#### 2. HTTP-inbound platforms are reached via a `/p/<profile>/` URL prefix

HTTP-inbound traffic for a secondary agent arrives on the default agent's
**one** listener under an agent prefix, **not** a second port:

```
# default profile
POST http://host:8644/webhooks/<route>
# the "coder" profile, same listener
POST http://host:8644/p/coder/webhooks/<route>
```

An unknown or unconfigured agent in the prefix returns `404`. On the
`api_server` listener the body is
`{"error": "Unknown or unconfigured profile", "code": "profile_unknown"}`;
clients should key on `code` (gateways before it send the `error` sentence
alone). The shared
listener is the default agent's `api_server` port (or its `webhook` port when
no API server is enabled); it serves three kinds of agent-prefixed paths:

- **`api_server` and `webhook` are mirrored**, never duplicated. `/p/coder/v1/...`
  and `/p/coder/webhooks/<route>` are answered by the default agent's own
  adapter under coder's scope. A secondary must therefore **not** enable
  `api_server` or `webhook` itself (the dashboard refuses with `409`; an
  `API_SERVER_KEY` or `WEBHOOK_ENABLED` in the secondary's `.env` wires the
  credential without starting a listener).
- **Every other inbound-port platform runs in shared-listener mode.** A
  secondary that configures Twilio SMS, LINE, Teams, BlueBubbles, Microsoft
  Graph, WhatsApp Cloud, WeCom callback or Feishu webhook mode gets its **own**
  adapter instance built without a port; the default listener forwards
  `/p/<profile>/<the adapter's usual path>` to it. See
  [Inbound-port platforms under the multiplexer](#inbound-port-platforms-under-the-multiplexer).
- **WhatsApp (bridge) runs per paired agent.** Pair each secondary with
  `hermes -p work whatsapp`. Each agent uses its own session and bridge port;
  an unpaired agent is skipped with `whatsapp_unpaired` and a pairing remedy.
  See [WhatsApp multi-agent setup](messaging/whatsapp.md#multiple-profiles).
- **Relay remains shared ingress owned by the default agent.** Enable and
  configure Relay on the default agent, then route inbound to agents via
  `profile_routes`. A secondary-only Relay configuration is reported as not served.
  An agent that opted out with `gateway.standalone: true` runs its own relay
  in its own gateway, as any standalone gateway does.

Authentication follows the agent named in the URL. Unprefixed endpoints keep
using the default listener's existing credentials.

- `/p/coder/...` API-server requests must use `API_SERVER_KEY` from
  `~/.hermes/profiles/coder/.env`; the default listener key is rejected. Under
  the multiplexer that key only authenticates the prefix — it does not turn on a
  second `api_server` listener in the secondary agent, so you do not need to
  pin `platforms.api_server.enabled: false` in the secondary's `config.yaml`.
- A webhook route that targets `coder` must declare `profile: coder` beside
  its existing route-specific `secret` in the default agent's
  `config.yaml`. That secret is then accepted only at
  `/p/coder/webhooks/<route>` and is rejected on every other agent prefix.
- Webhook routes without `profile` remain default-agent routes and are not
  reachable through a named agent prefix. Dynamic subscriptions bind the same
  way: `hermes webhook subscribe <name> --route-profile coder` writes
  `profile: coder` into the default gateway's `webhook_subscriptions.json` and
  prints the `/p/coder/webhooks/<name>` URL (`hermes webhook ls` shows the
  binding). Use `--route-profile`, not the global `-p coder`: `-p` would write
  the subscription into coder's own subscriptions file, which the default
  gateway's webhook adapter never reads.
- Delivery follows the same binding. A `profile: coder` route's reply (or
  `deliver_only` message) goes out through **coder's** adapter for the
  `deliver` platform, falls back to **coder's** home channel when
  `deliver_extra.chat_id` is unset, and a `github_comment` delivery runs `gh`
  with `GH_TOKEN` / `GITHUB_TOKEN` from `profiles/coder/.env`. If coder has no
  adapter for that platform the delivery fails (502) rather than posting as
  another agent's bot; a default route likewise never borrows a platform that
  is enabled only on a secondary agent. A shared-bot satellite (no bot of
  its own, reached through `profile_routes`) delivers through the shared bot
  only to a chat a route maps to it, the same rule as its cron jobs and its
  `send_message` sends; any other target, including an unrouted
  home channel, fails (502). On every platform except Telegram, Slack, Matrix
  and Mattermost (whose thread ids are scoped to a chat), a `thread_id` target
  needs a route that names that `thread_id`; a chat-only route does not cover
  it.
- `/p/coder/api/platforms/<platform>/events` callbacks are verified and
  dispatched by coder's adapter; when coder has none the callback is a 503.

Named API requests fail closed when the target agent has no
`API_SERVER_KEY`. Security configuration errors remain fatal: for example, an
`open` own-policy platform without `GATEWAY_ALLOW_ALL_USERS` or its
platform-specific allow-all opt-in still aborts gateway startup rather than
silently dropping the unsafe agent.

#### Inbound-port platforms under the multiplexer

A standalone `hermes -p coder gateway run` binds coder's Twilio, LINE, Teams,
… webhook servers on their own ports. Under the multiplexer those adapters are
still coder's — same credentials from `profiles/coder/.env`, same
`config.yaml`, replies sent through coder's channel — but they bind **no port**.
The default agent's shared listener forwards `/p/coder/<path>` to them, where
`<path>` is exactly the path the adapter would serve standalone. The request is
verified by **coder's** adapter with **coder's** secret (Twilio auth token, LINE
channel secret, Teams app credentials, BlueBubbles password, …) and runs under
coder's runtime scope; the default agent's own `/path` is untouched, and a
agent that has no adapter for a path gets `404`, never another agent's bot.

| Platform | Secondary agent's callback URL on the shared listener | Verified with the named agent's |
|---|---|---|
| Twilio SMS (`sms`) | `https://<host>/p/<profile>/webhooks/twilio` | `TWILIO_AUTH_TOKEN` signature (`SMS_WEBHOOK_URL` must be this URL) |
| LINE (`line`) | `https://<host>/p/<profile>/line/webhook` (media: `/p/<profile>/line/media/...`) | `LINE_CHANNEL_SECRET` |
| Microsoft Teams (`teams`) | `https://<host>/p/<profile>/api/messages` | Bot Framework token for `TEAMS_CLIENT_ID` |
| BlueBubbles (`bluebubbles`) | `http://<host>/p/<profile>/bluebubbles-webhook` (registered with the server automatically) | `BLUEBUBBLES_PASSWORD` |
| Microsoft Graph (`msgraph_webhook`) | `https://<host>/p/<profile>/msgraph/webhook` | `extra.client_state` |
| WhatsApp Cloud (`whatsapp_cloud`) | `https://<host>/p/<profile>/whatsapp/webhook` | `WHATSAPP_CLOUD_APP_SECRET` / verify token |
| WeCom callback (`wecom_callback`) | `https://<host>/p/<profile>/wecom/callback` | the app's callback token / AES key |
| Feishu webhook mode (`feishu`) | `https://<host>/p/<profile>/feishu/webhook` | `FEISHU_VERIFICATION_TOKEN` / `FEISHU_ENCRYPT_KEY` |

`<host>` is the public hostname (tunnel, reverse proxy) in front of the default
agent's listener; a custom `webhook_path` in the agent's config moves the
path after `/p/<profile>` accordingly. The gateway logs the exact URL at
startup:

```
[sms] profile 'coder' is served on the default profile's shared listener:
http://127.0.0.1:8642/p/coder/webhooks/twilio (point the vendor's callback URL at this path ...)
```

and every status surface repeats it, so you know what to paste into the vendor
console:

```
$ hermes -p coder gateway status
✓ Gateway is running via the default-profile multiplexer
  Manage it from the default profile: hermes gateway status

Inbound callback URLs on the shared listener:
  line: http://127.0.0.1:8642/p/coder/line/webhook
  sms: http://127.0.0.1:8642/p/coder/webhooks/twilio
```

`hermes gateway status` and `hermes status` on the default agent list the same
URLs per served agent, and the dashboard's Channels page and the Desktop
Messaging page show them as each platform's `ingress_url` when viewing that
agent. The default's own `api_server` and `webhook` are reported the same way
for a served agent — as **connected** with `ingress_url`
`http://127.0.0.1:8642/p/coder/v1` (respectively `.../p/coder/webhooks/<route>`) —
since the agent has no adapter of its own for them; it is the default's listener
answering under the `/p/coder/` prefix. A per-agent
`SMS_WEBHOOK_PORT`, `LINE_PORT`, `TEAMS_PORT`, … in a secondary's `.env` is
ignored under the multiplexer (nothing binds); it applies again the moment that
agent runs its own standalone gateway.

#### 3. Per-credential platforms still need their own token per agent [#3-per-credential-platforms-still-need-their-own-token-per-profile]

Polling/connection platforms (Telegram, Discord, Slack, Matrix, Signal, …) work
fine multiplexed, but each agent that enables one must supply its **own** bot
token — the same token cannot be polled by two agents at once. If two agents
configure the same `(platform, token)`, the gateway logs an error naming both
agents and parks the **duplicate** adapter (it shows as `fatal /
duplicate_credential` in runtime status) while the first claimant and every
other agent keep running — the gateway itself does not exit. The default
agent's adapters connect first and claim their credentials, so the parked
adapter is always the secondary's (see
[Token-conflict safety](#token-conflict-safety) — the rule is unchanged, it's
just enforced inside the one process now).

#### 4. Session keys are namespaced by agent [#4-session-keys-are-namespaced-by-profile]

Each agent's sessions live under an `agent:<profile>:…` namespace so two
agents on the same platform/chat never collide in the shared session store.
The **default** agent keeps the historical `agent:main:…` namespace
byte-for-byte, so existing default-agent sessions are unaffected — no
migration, no orphaned history. Every gateway path that reads a key back —
delegation completions after a restart, shutdown notices, a per-user-thread
`/stop` of a sibling's run, `/undo`, QQ approval buttons — accepts the
`agent:<profile>:…` shape too, so secondary agents get the same behaviour
as the default one. The one agent name that would collide with the default's
namespace, an agent literally called `main`, is keyed `agent:main~:…` so it
keeps its own sessions and its own `profiles/main/state.db`.

Each agent's rows land in **its own** `state.db`: a named agent's under
`profiles/<name>/state.db`, the default agent's under the launch home — even
when the write happens inside another agent's routed turn or background tick.
The Desktop/TUI backend's own store is likewise pinned to the home it launched
under, and a Bot Chat's side agents (`prompt.background`) persist next to their
parent conversation.

#### 5. One PID/lock and one status surface

There is a single process-level PID and lock (the multiplexer, under the default home). `hermes status --full` on the default agent reports the multiplexer and lists the agents it serves (`Serves: coder, research`). `hermes -p coder status` and `hermes -p coder gateway status` report "running via the default-agent multiplexer" instead of "stopped". The dashboard's `/api/status?profile=coder` / Channels page report the multiplexer as coder's running gateway, with coder's own adapters as its platforms. The single `gateway_state.json` lives under the default home: secondary adapters appear there as `<profile>:<platform>` entries beside `served_profiles`; no per-agent gateway status file is written.

`hermes -p coder cron status` names the single host gateway and the agents it serves — `Scheduler host: the host gateway (PID 4211) serving profiles default, coder` — then checks coder's own ticker heartbeat and last successful tick. A missing or stale heartbeat produces a warning rather than an unconditional running verdict. `cron list` and `cron create` also warn when a served agent has no fresh heartbeat. `cron status` adds tick-failure details that those lightweight checks do not read.

When no gateway owns the host role, `cron status` tells you to start the **one** host gateway (`hermes --profile default gateway install` / `gateway run`) and to make sure it serves this agent. Installing a per-agent service is shown only under `LEGACY (pre-multiplex topology, not recommended)`: it would start a second gateway process on the host. `hermes doctor` follows the same rule — under s6 it reports `Host gateway: the host gateway (PID 4211) serving profiles default, coder` instead of a per-agent slot count, flags any still-supervised per-agent slot as LEGACY, and checks the host systemd unit's linger even when you run doctor from a served agent. The `state.db` holder lines name the shared host process too, so "3 process(es) holding the DB open" says which gateway and which agents stopping it would affect.

#### What does **not** change

Per-agent `.env` credential isolation is preserved and, if anything,
stricter: an agent's keys are resolved from its own scope and are never unioned
into a shared environment. Subprocesses like MCP servers and Kanban workers only
ever see their own agent's secrets — including credentials injected by an
external secret source (1Password, Bitwarden, …): a stdio MCP server started for
agent B receives B's value for such a name, or nothing if B has none, never the
default agent's. MCP servers are connected **per agent**: two agents that
both name a server `github` with their own token get two connections and each
sees only its own tools; agents whose `mcp_servers` entry is identical (same
route *and* credentials, including mTLS `client_cert`/`client_key`) share one
connection, and an owner's `/reload mcp`
re-registers the sharing agents' tools without them reloading. `auth: oauth`
servers are never shared across agents: each agent holds its own token under
its own `mcp-tokens/` and opens its own connection. Startup connects agents one
after another and, within an agent, at most `mcp.discovery_concurrency` servers at
once (default 4, `0` = unlimited), so a fleet of agents with many stdio servers
no longer spawns every helper process in the same instant. Trust policy stays per
agent: a `trust: untrusted` agent sharing a `trust: full` agent's
connection is still asked before every write-capable call, and
`supports_parallel_tool_calls` applies only to the agent that set it. Terminal settings
(`terminal.backend`, `terminal.cwd`, `terminal.docker_volumes`,
`terminal.docker_shared_container_key`, SSH targets, …) are likewise resolved
per agent on every routed turn: an agent that omits a terminal key gets the
documented default, never the launch agent's value, and an agent whose
`config.yaml`/`.env` cannot be parsed has terminal execution refused rather than
run under another agent's sandbox policy. The media-delivery credential
guard (the denylist behind `MEDIA:` attachments — `.env`, `auth.json`,
`config.yaml`, `state.db`, session transcripts, OAuth token stores) covers every
agent under `profiles/`, so no agent's turn can attach another agent's
secrets or chat history to a reply. Authorization is per agent too:
`GATEWAY_ALLOW_ALL_USERS`, `GATEWAY_ALLOWED_USERS` and every platform allowlist
or allow-all opt-in are read from the owning agent's `.env` — the default
agent opting into open access never opens a secondary agent's bot, and a
secondary that opts in only in its own `.env` is honored. The same holds for
per-bot behaviour written in an agent's `config.yaml` (`require_mention`,
`mention_patterns`, `allow_bots`, `reactions`, `auto_thread`, `free_response_auto_thread`, `dm_policy`,
`ignored_channels`, Matrix `session_scope`, …): a secondary agent's YAML never
lands in the shared process environment, so it cannot become the default
agent's policy, and the default agent's YAML never governs a secondary
bot. The `terminal.env_passthrough` allowlist, auto-designated
home channels, and the write guards protecting each agent's own `config.yaml`
are resolved per agent as well. Kanban, agent-scoped skills/memory/SOUL, and
model routing all behave per-agent exactly as they do with separate gateways.

Outbound identity is per agent too. A turn running for agent `P` that calls
the `send_message` tool (send, media) posts through `P`'s own bot;
so do the "Gateway shutting down/restarted" and `/update` notices for `P`'s
sessions, `/loop` wakeups set from `P`'s chats, and the Discord
unauthorized-slash operator alert of `P`'s Discord bot (to `P`'s home
channel). If `P` has no connected bot for that platform the send fails with a
clear error — it never falls back to the default agent's bot.

Tool and memory-provider credentials follow the same rule. Hosted OCR
(`FIRECRAWL_API_KEY`), Modal / Browser Use cloud gates, the mem0 OSS OpenAI
key, xAI video, and every memory-provider identity (`MEM0_USER_ID`,
`SUPERMEMORY_CONTAINER_TAG`, `OPENVIKING_ACCOUNT/USER`,
`HINDSIGHT_BANK_ID`, `HERMES_HONCHO_HOST`) are read from the routed agent's
`.env`, so a secondary agent's memories land in **its** account/bank/project
(or the provider's per-agent default), never the default agent's. Custom
endpoints travel with their keys — `OPENAI_BASE_URL`, `XAI_BASE_URL`,
`NOUS_INFERENCE_BASE_URL`, `GATEWAY_PROXY_URL`, Firecrawl / Browserbase /
Supermemory / Honcho / Hindsight URLs — so an agent's key is never
sent to another agent's proxy or self-hosted server. `WEIXIN_HOME_CHANNEL`,
`HERMES_LANGUAGE` and `display.language`, and `hooks.outbound[].secret_env` are
likewise per agent, and end-of-session memory extraction for an evicted
secondary session runs under that agent's scope.

Per-turn runtime settings follow the routed agent as well: `agent.max_turns`,
`fallback_providers`, `file_read_max_chars`, `tool_output.*`, `browser.*`
timeouts, `timezone` (including the `TZ` handed to `execute_code` sandboxes),
the media-delivery policy (`gateway.strict`, `media_delivery_allow_dirs`,
`media_delivery_caches`, `trust_recent_files*`) and the Nous `auth.json` used for auxiliary calls are all
read from the agent serving the turn, never from the agent the gateway was
launched under. The same holds for per-agent state files (`processes.json`,
`checkpoints/`, sandbox snapshot stores, Feishu comment rules/pairing) and for
gateway hooks: each agent's `hooks/` directory is loaded on its own and fires
only for that agent's events. Shell hooks run with the routed agent's
`HERMES_HOME`, without the default agent's secrets in their environment, and
their stdin payload carries a `profile` field naming the agent that fired them.

#### What is isolated per agent [#what-is-isolated-per-profile]

A quick reference for what a multiplexed turn resolves from **its own**
agent and never shares with the default or any sibling:

| Concern | Resolved from | Behaviour when the agent lacks it |
|---|---|---|
| Provider keys, bot tokens, `${VAR}` refs in `config.yaml` | The agent's own `.env` (its secret scope) | Unresolved / no adapter — never the default agent's value |
| Authorization (`GATEWAY_ALLOW_ALL_USERS`, `GATEWAY_ALLOWED_USERS`, per-platform allowlists and allow-all opt-ins) | The owning agent's `.env` and `config.yaml` | Closed — a default-agent opt-in never opens a secondary's bot |
| Slash-command gating (`allow_admin_from`, `user_allowed_commands`, `group_allow_admin_from`; see [Slash commands](../reference/slash-commands.md)) | The agent whose bot received the message — a secondary's own platform `extra` block governs its bots, not the default agent's | Fail closed: a served agent whose config the multiplexer has not loaded is gated with an **empty** admin list and no user-enabled commands, so only the always-allowed floor (`/help`, `/whoami`) runs — never the default agent's open policy |
| HTTP endpoints (`/p/<profile>/api/...`, `/p/<profile>/webhooks/...`, platform event callbacks) | The named agent's `API_SERVER_KEY`, `profile:`-bound webhook routes, and its own adapter | `401` (API server) or `404` (webhook routes, including a bad signature); delivery without an adapter is `502`/`503`, never another agent's bot |
| Inbound-port platforms (`/p/<profile>/webhooks/twilio`, `/p/<profile>/line/webhook`, `/p/<profile>/api/messages`, …) | The named agent's own adapter and its secret (Twilio auth token, LINE channel secret, Teams app, BlueBubbles password, …); replies leave through that adapter | `401`/`403` on a wrong secret, `404` when the agent has no such adapter — never the default agent's adapter |
| Adapter settings (`*_REQUIRE_MENTION`, `*_REACTIONS`, `*_ALLOW_BOTS`, `*_PROXY`, Discord `allow_mentions`, Matrix `allowed_users` / `ignore_user_patterns`, webhook host/port/URL, Matrix thread/session/E2EE policy, Discord backfill/attachment caps, Buzz reply mode, A2A agent card / public URL, WhatsApp bridge policy, Yuanbao home channel) | The owning agent, in this order: explicit `.env` value → its `config.yaml` → the adapter's default | The adapter's documented default — never the default agent's setting. Single-agent installs keep env-over-YAML exactly as each platform page documents |
| Discord channel backfill of a routed turn (`discord.history_backfill`, `history_backfill_limit`) | The receiving bot's profile, narrowed by the `config.yaml` of the profile serving the turn: `false` in either turns it off, the smaller limit applies | The bot's value; no backfill when the serving profile's `config.yaml` does not parse |
| `MEDIA:` attachment denylist | Every home under `profiles/` plus the default home, enumerated at check time | A turn can never attach another agent's `.env`, `auth.json`, `state.db`, sessions or token stores |
| Media caches a `MEDIA:` attachment may come from (`gateway.media_delivery_caches`) | The serving profile's `config.yaml`: `all` trusts every profile's caches and the Kanban attachments; `own` only its own `cache/{images,audio,videos,documents,screenshots,generated}`, legacy `*_cache` / `browser_screenshots` folders and connector downloads; `none` no cache. `media_delivery_allow_dirs` is trusted in every mode (list the Kanban attachments folder there to deliver Kanban artifacts under `own` or `none`) | `all`, as before. A `config.yaml` that does not parse keeps its last good value, or reads `none` if it never parsed; an unknown value reads `none`. Only the cache allowlist narrows: without `gateway.strict: true` any file outside the denylist is still delivered, other profiles' caches included, and with `gateway.trust_recent_files: true` any recent one. `own` and `none` close delivery only together with `strict: true` and `trust_recent_files: false` |
| stdio MCP child environment | Safe baseline + the agent's scoped values for secret-source names (Hermes-managed credentials excluded) + the server's own `env:` | A name the agent lacks is absent from the child — no default-agent fallthrough |
| Outbound egress (`send_message`, shutdown/restart/`/update` notices, `/loop` wakeups, `profile:`-bound webhook delivery, `github_comment` tokens) | The agent's own connected adapter and `.env` | Clear failure; never posts through the default agent's bot |
| Session namespace | `agent:<profile>:…` (default keeps `agent:main:…`) | Two agents on the same chat never share history |
| Logs | `agent.log` / `errors.log` / `gateway.log` under the agent's own home | — |
| Terminal sandbox settings (`terminal.*`, SSH targets) | The agent's `config.yaml` | Documented default; unparsable config → execution refused |
| Working directory of a turn (unset `terminal.cwd`) | Same rule as a standalone gateway: `$HOME` for the local backend, sandbox default otherwise | Never the directory the multiplexer process was launched from |
| Command approvals (`command_allowlist`, "always" choices) | The agent's own `config.yaml` | A default-agent "always" never pre-approves a secondary's command; a secondary's choice is saved to its own config |
| Sandbox credential-file mounts (`terminal.credential_files`), `security.redact_secrets`, `browser.*` engine/headed flags, `lsp.*`, auxiliary-provider health marks, `logs/mcp-stderr.log` | The agent's own `config.yaml` / `.env` | Documented default — never the launch agent's cached value |
| Cloud-SDK credential clients (Bedrock boto3 clients + model discovery, Azure Entra credential), credential-fetched catalogs (DeepInfra, plugin-provider context limits, Nous reasoning caps, Ramp Router efforts, xAI / OpenRouter image models, custom-endpoint `/models`), computer-use aux-vision routing, remote-backend probe text, learned image token costs, `display.skin`, guest-mint back-off, banner skills, Yuanbao "active" adapter, Langfuse client | The agent's own `.env` / `config.yaml` / `<home>/cache` | Documented default — never the launch agent's cached value or its credentials |
| Session-search knob (`sessions.search_slow_ms`) | The agent's `config.yaml` | Documented default — never the default agent's bridged value |
| RoomLink capability catalog and the signed execution policy it advertises to a remote Bot (`approvals.mode`, `agent.max_turns`, `platform_toolsets.api_server`) | The served agent named by the request (`/p/<profile>/v1/room-members/...`, the RPC `profile` param); `target_profile` is **required** on every catalog — there is no `HERMES_PROFILE` fallback | Invitation/capabilities fail with the offending `target_profile` named; an agent that does not exist is refused, never resolved from the launch agent's config |
| Platform proxies (`TELEGRAM_PROXY`, `DISCORD_PROXY`, `HTTPS_PROXY`, …) | The agent's own `.env` | Direct connection — never the default agent's proxy |
| MCP discovery in the Desktop/dashboard backend | Once per served agent home | An agent selected after another has already started still discovers its own `mcp_servers` |
| Settings changed from a Desktop / TUI session (`/busy`, `/verbose`, `/approval`, `/cwd`, theme and display toggles) | The `config.yaml` of the agent that owns the session, even when the RPC carries only the session id | The session's own agent is written; the launch agent's `config.yaml` and its `TERMINAL_CWD` are never touched |
| MCP connections in the Desktop/dashboard backend and the per-agent cron ticker | Keyed per served agent even with `gateway.multiplex_profiles` off — same rule as the multiplexer | A same-named `mcp_servers` entry with other credentials is its own connection; a served agent never calls a server as another agent |
| Dashboard actions (`hermes -p <name> …` spawned by the Desktop/dashboard) | A scrubbed child env pinned to that agent's `HERMES_HOME` | The child loads its own `.env`; the dashboard agent's tokens and ports are not inherited |
| Every child that acts for a served agent (slash worker, Bot Chat delivery, A2A forward, `key_cmd` helper, browser driver) | That agent's own `.env` + secret sources over a credential-scrubbed base — with or without `gateway.multiplex_profiles` (the Desktop/dashboard `?profile=` route counts) | Absent from the child — a key that reached the launch process only through systemd / Compose / the shell is never inherited by another agent's child |
| Authorization gates in a child spawned for another agent (`*_ALLOWED_USERS` / `*_ALLOWED_CHANNELS` / `*_IGNORED_CHANNELS` / `*_ALLOW_ALL_USERS` / `*_ALLOW_BOTS`, `GATEWAY_ALLOW*`) — dashboard `hermes -p <name>` actions, kanban workers, Bot Chat delivery, the post-update per-agent `gateway restart` | The child's own `.env` / `config.yaml`, loaded by the child itself | Closed (the adapter's documented default) — a gate exported into the spawning process by a unit file or the shell is dropped before the child starts, so agent B never enforces agent A's channel or user list; a same-agent child keeps it |
| Routed-agent detection in an embedding host that mirrors the served agent into the live `HERMES_HOME` env var for legacy readers (Hermes WebUI) | The launch home the host pinned with `hermes_constants.pin_process_hermes_home()`; MCP connection keys, the launch-env strip for a served agent's children, the bridged allow-all seed and the `terminal.*` env-bridge guard all compare against it | Without a pin the live env var is the launch home, exactly as before — a host that never mutates `HERMES_HOME` needs nothing |
| The launch (default) agent's own credentials in a `hermes serve` / dashboard process that also serves another agent | Its `.env` + secret sources over the process env **frozen the moment the first other agent is served**; not re-read afterwards | A credential rotated only in the process env (`systemctl set-environment`, a refreshed `op run` wrapper that did not re-exec) is not picked up until the process restarts — put rotating keys in `.env` or a secret source, or restart after rotating |
| Cron `.env` tuning (`HERMES_CRON_TIMEOUT`, `HERMES_MODEL` fallback, `HERMES_CRON_MAX_PARALLEL`, prefill file), worker / Bot Chat child env | The agent's own `.env`; children never inherit the default agent's `.env` settings or bridged `TERMINAL_*` policy | Cron defaults / model refusal, exactly as a standalone `hermes -p <name> gateway run` |
| Kanban workers and notifications for an agent's tasks | The assignee's `.env` + `config.yaml` (toolset pin, terminal backend, media policy, display language) | — |
| `/loop` ticks, `background_process_notifications` gate, `notice_delivery`, background-process checkpoint recovery | The owning agent's `state.db` / `config.yaml` / `processes.json` | — |
| Reply streaming (`streaming:` block: `enabled`, `transport`, edit pacing, cursor; also the `gateway.streaming` spelling) | The served agent's own `config.yaml`, loaded once at gateway start | The streaming default (off) — an agent with no `streaming:` block does not stream because the default agent does; enable it with `hermes -p <name> config set streaming.enabled true` |

What is **shared** by design: the process, its PID/lock and `gateway_state.json`
(default home), the one HTTP listener, and the `profile_routes` table (declared
on the default agent).

### Which agents are served [#which-profiles-are-served]

`gateway.multiplex_profiles: true` serves the default agent plus **every**
live named agent under `profiles/`, except the ones that opted out with
`gateway.standalone: true` in their own `config.yaml` — a standalone agent
runs its own gateway and is not enumerated by the host (see
[No new per-agent gateways](#no-new-per-profile-gateways)).
(The former `gateway.multiplex_profile_allowlist` key is retired; a config
migration removes it from `config.yaml`, and an agent you do not want served
but that has not opted out is archived or deleted instead —
`hermes profile delete <name>`, or move the
directory out of `profiles/`.) Deleted agents leave a tombstone and are never
enumerated; an agent whose directory is gone is never recreated by a served
turn, the cron ticker or log routing.

The served set controls `/p/<profile>/` API and webhook prefixes, runtime
status, agent-route eligibility, and which agents the in-process cron
scheduler ticks (the Desktop backend's ticker re-enumerates the same set on
every cycle — an agent created or deleted while Desktop runs joins or leaves
the ticked set without a restart — and stands down for any agent a running
multiplexer or its own gateway already serves). A
multiplexer started as `hermes -p <name> gateway run` always ticks its own
agent's cron store as well.

The served set is **live**. An agent created while the multiplexer is running
(`hermes profile create`, the dashboard, Desktop or the TUI) is served at once:
the creator pings the multiplexer over its control socket, and the multiplexer
also rescans `profiles/` every 30 seconds as a safety net. The new agent's
adapters are built the moment its `config.yaml`/`.env` carries a bot token
(creators usually create first, then add the token), `served_profiles` in the
default agent's `gateway_state.json` is updated, and `hermes -p <name> gateway
status` reports it as served — no restart, and the other agents' adapters and
in-flight turns are untouched. Deleting an agent stops and unroutes its
adapters the same way, and `hermes profile rename` unroutes the old name before
the directory moves and hot-serves the new one (the old name is not resurrected
by the adapters or the cron ticker that were still bound to it). The
one-credential-one-poller rule still applies: a
hot-added agent that reuses another agent's token is parked with a
`duplicate_credential` error, never started as a second poller.

Hot-serving also grows the multiplexer's **agent reservation**: the new
agent's `gateway.lock` is taken and its own session authority is built, so
`hermes -p <name>` finds the multiplexer as its owner (no stray per-agent
daemon) and the next `hermes gateway restart` reserves the whole set cleanly.
An agent whose `state.db` cannot be opened is **parked** — logged as
`Profile '<name>' not served`, left out of `served_profiles` — and every other
agent keeps booting; fix the store and re-run `hermes profile create` or wait
for the periodic rescan.

### Routing shared-bot chats to agents (`profile_routes`) [#routing-shared-bot-chats-to-profiles-profile_routes]

Multiplexing selects an agent per **credential** (each agent's own bot
token) or per **URL prefix** (`/p/<profile>/` for HTTP platforms). When several
communities share **one** bot token — for example one Discord bot serving many
guilds — you can additionally route specific users/guilds/channels/threads to
different agents with `gateway.profile_routes`:

```yaml
gateway:
  multiplex_profiles: true
  profile_routes:
    # An entire Discord server → one profile
    - name: acme-server
      platform: discord
      guild_id: "1234567890"
      profile: acme

    # One channel in that server → a different profile
    - name: acme-support
      platform: discord
      guild_id: "1234567890"
      chat_id: "9876543210"
      profile: acme-support

    # A Telegram group (no guild concept — chat_id only)
    - name: tg-group
      platform: telegram
      chat_id: "-1001234567890"
      profile: tg-profile

    # A WhatsApp DM — write the phone number; JID and LID forms also match
    - name: owner-whatsapp
      platform: whatsapp
      chat_id: "15551234567"
      profile: owner

    # One Teams user across DMs, groups, and channels (exact sender id)
    - name: teams-owner
      platform: teams
      user_id: "00000000-0000-0000-0000-000000000000"
      profile: owner
```

Routes are matched by additive specificity: `user_id` = 16, `thread_id` = 8,
`chat_id` = 4, and `guild_id` = 2. Thus `user_id + chat_id` (20) outranks
`user_id` alone (16), which outranks every location-only route (at most 14).
All declared fields must hold (AND), equal scores keep declaration order, and a
route keyed on a channel also matches threads/forum posts whose parent is that
channel. Messages that match no route stay on the default/active agent. The
routed agent gets the full per-agent isolation described above (config,
skills, memory, credentials, session namespace). Routing works on every
platform adapter, not just Discord.

`user_id` is the **sender** of the inbound message, compared for exact equality. It is only
as trustworthy as the adapter that reports it, so treat it as an authorization input only on
platforms whose ingress authenticates the sender. Sender ids are also namespaced per tenant
on some platforms — a Slack user id is workspace-local — so on a gateway serving more than
one workspace or server, pair `user_id` with the `guild_id` of that scope (Discord guild,
Slack workspace, Matrix server) rather than relying on the id alone.

Omitting `user_id` keeps the route unconstrained by sender for backward compatibility.
Setting it to `null`, an empty string, or whitespace invalidates that route instead of
broadening it to every sender on the platform.

Sender routing selects an agent; it is not deny-by-default authorization. A sender that
matches no route falls through to the default/active agent, exactly like an unrouted
channel, unless the platform is listed in `gateway.require_profile_route` (below). To give
one person a privileged agent and everyone else a restricted one, declare the privileged
sender route first, add a platform-wide catch-all route to the restricted agent after it,
and keep the platform's own ingress allowlist in place.

A route applies only to messages received by the **default agent's bot**
unless it names another bot with `bot_profile: <profile>`. Telegram DMs use the
same `chat_id` for every bot (the user's id), so without this a
`chat_id` route meant for the shared bot would also capture that user's DMs
with a secondary agent's dedicated bot. Messages arriving at a secondary
agent's own bot stay in that agent:

```yaml
    # Pin one user's DM with team_b's OWN bot to a third profile
    - name: teamb-owner-dm
      platform: telegram
      bot_profile: team_b
      chat_id: "72719239"
      profile: ops-for-team-b
```

Authorization for a routed message is always decided by the **receiving bot's
agent** (its token and allowlist), including follow-ups sent while the agent
is busy and mid-turn checks such as `/topic` or `/stop`; the routed agent
itself needs no copy of the allowlist. A routed agent without a bot of its
own also receives background notifications (process completions, heartbeats,
async delegation results) through the shared bot after a gateway restart.

On WhatsApp and WhatsApp Cloud, a `chat_id` route matches across user-identity
forms: a bare phone number (`15551234567`), a JID
(`15551234567@s.whatsapp.net`), and a LID (`…@lid`) all refer to the same
person once the bridge has paired them (the same canonicalization session keys
and adapter allowlists already use). You can put the phone number in
`profile_routes` and inbound DMs still match whether WhatsApp delivers a JID or
a LID. Without a LID mapping yet, the number form still matches a JID (the
suffix is stripped) but cannot resolve an unknown LID — that inbound falls
through to the default agent until the mapping appears. Group chats
(`…@g.us`) are not sender identities and still match exactly. Telegram numeric
ids are unchanged.

`profile_routes` requires `gateway.multiplex_profiles: true`; with
multiplexing off the routes are ignored. If an explicit route matches but its
target agent is not installed (or was deleted), the gateway rejects that ingress and logs the route and target. It does not run
the default agent. By default, traffic that matches no route keeps the historical
default-agent behavior; for a shared bot that requires a route instead, see the
[access groups recipe](#access-groups-recipe) below.

To make a route a requirement for a platform, list the platform in
`gateway.require_profile_route` (in the same config.yaml as `profile_routes`):

```yaml
gateway:
  multiplex_profiles: true
  require_profile_route: [discord]
  profile_routes:
    - {name: owner, platform: discord, user_id: "<your user id>", profile: default}
    - {name: everyone-else, platform: discord, profile: restricted}
```

A message of a listed platform that reaches the default profile's bot and matches
no route is then refused (dropped, with a warning in the gateway log) instead of
running in the default profile. So is every such message while the gateway runs
without multiplexing, the owner's included, and any message whose route cannot be
resolved because of an error. A deleted, misspelled (`platform: Discord`) or
skipped catch-all route then refuses messages instead of serving them in the
privileged profile. Messages to a secondary profile's own bot keep running in
that profile. Platform names are case-insensitive; a value that cannot be read as
platform names is read as every platform, and so is a list with a name no platform
answers to when a message arrives: a misspelling such as `disco`, or a platform no
plugin of this gateway has registered (a bundled platform always counts; one that
left core counts once its plugin is installed). From the moment a plugin registers
that platform, the list reads as written. Both are logged, and each refused message
says why. The setting is read when the gateway starts. If
the gateway cannot process config.yaml then and falls back to `.env` and
`gateway.json`, it still reads this setting from the file, or from the file's last
good copy when the YAML does not parse. With no good copy that holds it, a file that
sets it as a key (outside a comment, to anything but `[]`, `false` or an empty text)
reads as listing every platform; one that does not set it, or cannot be read at
all, runs without it. It applies to new messages: it does not refuse
a turn admitted before it took effect, or one resumed after a restart.

Cron jobs owned by a routed agent deliver through the shared bot too, but
only to targets an enabled route with a `chat_id`/`thread_id` maps to that
agent (a `guild_id + chat_id` route qualifies its channel) — a routed
agent's job targeting an unrouted chat (or a chat, topic or thread whose most
specific route names another agent) is never sent through the shared bot. Guild-only routes do not qualify a cron
target; add a `chat_id` route for the delivery channel. Routes declaring
`user_id` do not qualify either: cron has no authenticated inbound sender, so
they need a separate location-only route. Telegram DMs are the exception: a
Telegram DM's chat id is the user's id, so a `user_id` route qualifies cron
delivery to that user's DM without an extra route. The routed agent does not need its
own `platforms.<platform>` block for this: the shared bot's authorization comes
from the route, not from the satellite's config.

A routed agent's `send_message` sends, and plugin
`ctx.platform_actions`, follow the same target rule, with one addition: during a
turn, the conversation that turn came from also qualifies whenever the inbound
route matcher would hand it to that agent. That covers guild-only routes, a
thread under a routed channel, and `user_id` routes. The target is matched on
the thread the send actually reaches. A target without a thread is the chat's
top level (Telegram's General topic, a Slack/Matrix/Mattermost channel, a Feishu
or Google Chat group), so a route pinned to one topic or thread does not cover
the rest of the chat. On Discord, where a thread is its own channel, the thread's
channel id is that thread. A thread other than the turn's own qualifies only if
the most specific route matching it names the agent, the same route inbound
dispatch picks. A chat route therefore does not cover a topic or thread that a
more specific route pins to another agent. This holds for cron delivery too.
One known gap: a Discord thread addressed by its own channel id is matched as a
plain channel, so no route that names it as a thread (`thread_id`) or through
its parent channel or guild is consulted. A `chat_id` route on the thread's id
can therefore qualify it even when dispatch hands the thread to another agent.
Don't route a thread id to one agent while its parent channel, or a
`thread_id` route on it, names another.
If the primary's route table cannot be read, cron's own shared-bot view refuses
every target until it can. A routed agent that enables the platform in its own
config still falls back to the running gateway's check, which applies the same
rule to the routes the gateway has loaded.
A Google Chat send without a thread replies under the space's last inbound
thread, so once a route pins any thread of a space to another agent, a
routed agent's thread-less sends to that space are refused; name the thread
explicitly.
Webhook deliveries never qualify through the turn's conversation, because they
have no inbound conversation.
Reactions are checked against the chat and the thread named in the target, not
against the topic the reacted-to message is in. An agent routed to a chat can
therefore react to any message in it, including one in a topic routed to another
agent, and an agent routed to one topic names that topic in a `send_message`
reaction target (`telegram:<chat>:<topic>`). A plugin's
`ctx.platform_actions.add_reaction` names no thread; when it targets the turn's
own message, the turn's topic or thread is used.

### Access groups per server (`gateway.access_groups`) [#access-groups]

`profile_routes` choose a profile; they admit nobody. Access groups do both for
one server (a Discord guild): its messages run in the profile of the first group
that matches the sender, or not at all. A server listed here is **governed**.
Servers that are not listed, direct messages, other platforms and messages a
secondary profile's own bot receives keep the behaviour described above.

The key lives in the same `config.yaml` as `profile_routes` (the default root's
under multiplexing, otherwise the gateway's own home). Platform keys are the
platform's name as Hermes spells it (`discord`) and server keys the numeric id;
an entry under any other key governs nothing, which the gateway logs once and
`/policy status` names:

```yaml
gateway:
  access_groups:
    discord:
      "111111111111111111":            # server (guild) id
        paused: false                  # true: only admin groups pass
        enforce_checks: true           # false: a restricted profile failing its check only warns
        groups:                        # 1 to 32, first match wins
          - name: operators
            users: ["222222222222222222"]
            profile: default
            restricted: false
            admin: true
          - name: members
            roles: ["111111111111111111"]   # the server id is @everyone
            profile: members
            prompt: "You answer members of this server."
```

| Group field | Form | Default | Rule |
|---|---|---|---|
| `name` | `a-z`, `0-9`, `_`, `-`, up to 32 characters | required | unique in the server |
| `users` | list of user ids | `[]` | |
| `roles` | list of role ids in this server | `[]` | a group with roles is restricted |
| `users_from` | `[allow_admin_from]` | `[]` | counts the ids in the root `<platform>:` block's `allow_admin_from` of the same file as `users` (the bot's owners, without repeating them per server); a list written with a `${VAR}` names nobody here, and where another block also lists `allow_admin_from` for the platform, only ids both list count |
| `profile` | profile name | required | must be served by this gateway |
| `restricted` | bool | `true` | `false` only for a group without roles |
| `admin` | bool | `false` | `true` only without roles and with `restricted: false` |
| `prompt` | text, up to 4,000 characters | `""` | |
| `fields` | plugin id → field → value | `{}` | checked against the fields the plugin registers |

A group must list `users`, `roles` or `users_from`. Two groups of one server that
run in the same profile carry the same `prompt` and `fields` (sessions are keyed
by profile, not group). `${VAR}` references are not allowed anywhere in an entry,
because the table is re-read only when the file changes.

Rules for a governed server:

- **Groups are the whole admission.** `allow_from`, `DISCORD_ALLOWED_USERS`,
  `DISCORD_ALLOWED_ROLES`, `GATEWAY_ALLOW_ALL_USERS`, pairing, chat allowlists and
  `allow_bots` admit nobody there. A bot or webhook passes only a group that names
  its id under `users`; a message that arrived over a relay connector is refused.
- **Refused means dropped.** No matching group, a paused server (except admin
  groups), an invalid entry, a profile this gateway does not serve, or a
  restricted group whose profile fails its check: the message is dropped
  silently, never run in the bot's profile. The gateway logs each sender's and
  each group's refusal once per change.
- **A restricted group runs only in a profile that passes the
  [baseline check](#access-groups-baseline)** of restricted profiles; until it
  does, that group is refused and the server's other groups keep running.
- **An admitted message runs only in its group's profile.** A queued message or
  an internal event (auto-resume, heartbeat, plugin injection) is checked again
  before it runs and refused when no group of its sender runs in its profile any
  more: the group now names another profile, the server was paused, the entry
  became invalid, or the profile fails its check. For a message whose group
  depends on roles (matched through a role, or by a group listed after a role
  group the sender's roles did not match), Discord is asked for the sender's
  roles again before it runs, and those roles must pass the groups: the classic
  role allowlist's answer admits nothing, so a message whose server gets its
  entry while its roles are fetched is refused; an internal event
  carries no new input of the sender, so its roles are not looked up again. A follow-up already waiting
  inside a running turn still runs as it was admitted.
- **Live.** A change to the file applies without a restart, to messages that
  arrive from about a second later on (the file is checked at most once a
  second). If the file stops parsing, cannot be read or disappears, every server it
  governed refuses every message until it is back (the last good copy is not used
  here; a read error is tried again at the next check). A gateway that starts
  without the file governs nothing; one whose file sets `access_groups` and does
  not parse, or cannot be read, refuses every server of every platform until it
  can be read: which servers it governs is unknown until then. That includes
  platforms that send a workspace or server id with every message, direct
  messages too (Slack, Matrix, Teams); direct messages elsewhere keep their
  allowlists. A file that does not parse and names `access_groups` in a comment
  at most (the shipped template does) governs nothing, as before. A platform key
  whose value is not a mapping of servers refuses every server of that platform.
  A server the file no longer lists stops being governed once the file is two
  seconds old, and refuses every message until then (an editor that writes the
  file in place leaves it empty or cut short for a moment); `/policy disable`
  applies at once.
- **A restricted group needs a profile of its own.** The baseline check fails
  for the profile that owns the receiving bot (its adapter reads that profile's
  own environment first), so restricted groups need multiplexing and another
  profile.
- **Without multiplexing** only a group whose profile is the gateway's own can
  run; every other group is refused, and a restricted group there fails its
  check.
- **The platform must support it.** A listed server of a platform whose adapter
  does not declare access-group support (Discord does) refuses every message.

| Server state | Entry | Effect |
|---|---|---|
| not governed | none | as without access groups |
| governed, paused | `paused: true` | only admin groups pass |
| governed, active | `paused: false` | the rules above |

#### The baseline check of restricted profiles [#access-groups-baseline]

A restricted group's messages run only while the `config.yaml` of its profile
passes eight rules. `/policy check <profile>`, `/policy status` and the gateway
log name a failed rule as `R1` … `R8` with the key and the reason, never the
value:

| Rule | The profile's `config.yaml` | Keeps out |
|---|---|---|
| R1 | exists, parses and is a mapping | a profile running on defaults |
| R2 | names the platform in `platform_toolsets_exact`, saves a `platform_toolsets.<platform>` list, and the tools that list resolves to (composites, `all` and plugin toolsets expanded, `agent.disabled_toolsets` taken off) include none of the `cronjob`, `kanban` or `connections` tools and none the platform forbids restricted profiles (Discord: its `discord` and `discord_admin` tools); with `delegate_task` among them, `delegation.profile` is unset and `delegation.backend` is `default` | toolsets added beside the list; jobs and tasks created through those tools, which run outside the turn that made them (a cron job names its own toolsets, and a Kanban task may name any profile as its assignee, whose worker runs in that profile with its own toolsets); MCP servers and connector accounts that `manage_connections` adds to a running session; subagents that run as another profile, with its credentials and terminal policy (`delegation.profile`, or a backend such as `profile_routes` that picks agents); platform tools that take any channel, server or member id |
| R3 | sets `context_references.enabled: false` | files and URLs a member names with `@` |
| R4 | sets `gateway.media_delivery_caches` to `own` or `none`, `gateway.strict: true` and `gateway.trust_recent_files: false`, and lists in `gateway.media_delivery_allow_dirs` only directories below the profile's home | attachments from other profiles' caches and from recent files anywhere on the host |
| R5 | holds the values the platform requires of restricted profiles (Discord: `discord.history_backfill: false`), and belongs to a profile that does not own the receiving bot | other people's channel messages; settings the bot's adapter reads from its own environment before `config.yaml` |
| R6 | sets `terminal.cwd` to an absolute path of an existing directory inside the profile's home that lies in no git repository whose root is outside it | a working directory, and the project context files collected from it, outside the profile |
| R7 | names no external `memory.provider`, or one that registered access-group fields in this profile, with valid values set by the group | a memory provider that keeps one store for every group of the profile |
| R8 | lists nobody in `approvals.approvers` (unset, `[]` and `["*"]` pass), sets `approvals.mode: manual` (unset reads as the default, `smart`), sets none of `approvals.unattended_mode`, `approvals.cron_mode` and `approvals.single_query_mode` to approve, lists nothing in `command_allowlist`, keeps the built-in `security.approval.transport`, and the gateway does not run with `--yolo` | approvers who answer every turn of the profile; dangerous commands nobody is asked about, or only a model (`smart`), a saved allowlist or a plugin transport decides |

Each rule reads its key the way the setting's own reader does, and a key written
as a `${VAR}` reference fails its rule (the check and the turn would expand it in
different profiles' scopes).

The check runs whenever a restricted group resolves. Its result is kept until the
profile's `config.yaml` or the managed overlay, the registered field schemas, the
tool registry or the platform's required values or forbidden tools change, which is looked at at
most once a second: an edit on the host reaches the next message that arrives at
least a second later. While the profile fails and `enforce_checks` is `true`, the
group's messages are dropped and the gateway logs the first finding once per
change; the server's other groups keep running. `enforce_checks: false` lets the
group run and logs a warning at most once a minute, even for a profile without a
`config.yaml`, which then runs on Hermes' defaults; only a check that could not
judge the profile at all refuses either way. `/policy` writes no restricted group
whose profile fails, unless a bot owner adds `force=true`.

Which tools a restricted profile gets is the operator's decision. The check
keeps the list exact and keeps out the `cronjob`, `kanban` and `connections` tools and
the tools the platform forbids; it does not judge whether the rest is safe. A
profile left with terminal, file or code-execution tools reaches the host, and
with it the `hermes cron` and `hermes kanban` commands and `cron/jobs.json`. The
check also does not judge the profile's model and auxiliary endpoints, its system
prompt, which plugins it loads, or cron jobs the operator creates in it.

#### Commands and approvals in a governed server

Slash gating is always on in a governed server, whatever `allow_admin_from`,
`group_allow_admin_from` and `user_allowed_commands` say for the chat's scope:

- **Bot owners**, the ids in `allow_admin_from` of the root `<platform>:` block
  of the file the groups are read from, run every command. The list is read
  with the groups, so an id removed from it is no bot owner from about a second
  later on; a list written with a `${VAR}` names nobody, and where another
  block also lists `allow_admin_from` for the platform, only ids both list count.
- **Server admins**, users of an `admin: true` group who are no bot owners, run
  a fixed list of commands for their own session, chat and server, `/policy`
  for their server among them
  ([the list](messaging/discord.md#slash-commands-in-a-governed-server)).
- **Everyone else** runs `/help` and `/whoami` (and, as in every chat, gets
  answers to `/status` and `/context` sent while a turn is running).
- A restricted group runs no skill or bundle command (`/<skill-name>`), and a
  `type: exec` quick command runs for bot owners only.
- **Approvals** raised in a governed server are answered by the requester, the
  ids `approvals.approvers` lists (a `*` there counts for nothing) and the
  server's admins and bot owners, in place of the platform's admin lists. For a
  restricted group's turn the requester may only deny, as may any member the
  server admits; approving takes a listed approver or an admin. Only a bot owner
  approves permanently ("Always", `/approve always`). "Always" in any turn a
  restricted profile serves (a group's, a direct-message route's, or
  `hermes -p <profile>`) writes that profile's `command_allowlist`, which then
  fails R8, for every server using the profile, until the entry is removed.

#### Recipe: a privileged group and a restricted members group [#access-groups-recipe]

One bot serves you in the default profile and the members of many servers in a
restricted one. Access groups decide which profile serves a message; they do not
make profiles tenants. Both profiles run in one process under one OS user, and
what a restricted profile's tools, model endpoints and loaded plugins can reach,
its members can reach. For members you would not trust with that, run the
gateway in its own OS user or container
([SECURITY.md](https://github.com/NousResearch/hermes-agent/blob/main/SECURITY.md) §2.2).

The default profile, which owns the bot:

```yaml
# ~/.hermes/config.yaml
discord:
  allow_admin_from: ["<your user id>"]  # the bot's owners in governed servers and users_from: this block only
gateway:
  multiplex_profiles: true
  require_profile_route: [discord]      # nothing on Discord falls through to this profile
  profile_routes:                       # direct messages and servers without an entry
    - {name: operators-dm, platform: discord, user_id: "<your user id>", profile: default}
    - {name: dms, platform: discord, profile: members}
  access_groups:
    discord:
      "<server A id>":
        groups:
          - {name: operators, users_from: [allow_admin_from], profile: default, restricted: false, admin: true}
          - {name: members, roles: ["<server A id>"], profile: members}
      "<server B id>":
        groups:
          - {name: operators, users_from: [allow_admin_from], profile: default, restricted: false, admin: true}
          - {name: members, roles: ["<a role id in server B>"], profile: members}
```

The restricted profile `members`:

```yaml
# ~/.hermes/profiles/members/config.yaml
platform_toolsets: {discord: []}       # the toolsets members may use; nothing is added beside them
platform_toolsets_exact: [discord]
context_references: {enabled: false}
gateway: {strict: true, trust_recent_files: false, media_delivery_caches: none}
discord: {history_backfill: false}
terminal: {cwd: "<absolute path of the members profile>/workspace"}  # a directory that exists (R6)
memory: {provider: "", memory_enabled: false, user_profile_enabled: false}
approvals: {mode: manual}              # a person decides each flagged command (R8)
```

Four of these settings also work on their own, in any profile:
`platform_toolsets_exact`, `context_references.enabled`,
`gateway.media_delivery_caches` and a serving profile's
`discord.history_backfill`. With `gateway.strict`, `gateway.trust_recent_files`,
`terminal.cwd` and `approvals.mode` they make up the baseline the check asks for; the memory
block is the recipe's choice (an external provider would need the group's
fields, R7). The built-in
memory is off because it is one store for everyone the profile serves: with it
on, what one member tells the bot reaches the other members' turns. Sessions are
shared the same way, so a tool such as `session_search` in the list lets one
member read another's conversations. Everything the profile's tools read and
write (session search, memory, skills, the profile's `.env`) is shared by every
group and server that points to the profile: audiences that must stay apart need
a profile each. The check does not judge which of the remaining toolsets are
safe.

Set it up in this order:

1. Create the restricted profile with `hermes profile create members`, set its
   model and the one provider key it needs (`hermes -p members setup`), and give
   it the baseline above. Leave out `--clone`: it would also copy the default
   profile's `.env` keys, `SOUL.md`, skills, installed plugins and its
   `MEMORY.md` and `USER.md`. It has to be a profile of its own, because the
   check fails for `default`, the profile that owns the bot. Create the `workspace`
   directory; if the profile's home lies inside a git repository (a dotfiles
   repository in your home directory, say), also run `git init` in `workspace`,
   or R6 fails.
2. In the default profile, list yourself in `discord.allow_admin_from` and set
   `multiplex_profiles`, `require_profile_route` and the two routes. The
   `operators-dm` route keeps your own direct messages out of `members`.
3. Add the first server in the classic CLI (`hermes chat`), because a gateway
   answers `/policy` only once `gateway.access_groups` is set:
   `/policy enable server=<server id>`. It writes the server, paused, with a
   group `operators` that names the bot's owners (`users_from: [allow_admin_from]`,
   or the ids of `users=<id,…>`) and runs in the bot's profile. With an empty
   `allow_admin_from` and no `users=` it writes nothing.
4. `/policy group members profile=members roles=<server id> server=<server id>`
   adds the members (a server's own id is its `@everyone` role). Nothing is
   written while `members` fails the baseline check;
   `/policy check members server=<server id>` lists what fails.
5. `/policy resume server=<server id>` admits the groups.
6. Restart the gateway. Multiplexing, the routes and `require_profile_route` are
   read when it starts, and Discord lists `/policy` in its command menu only
   after the bot connects again; typed as a message, `/policy` works at once.
   From here on, changes to `gateway.access_groups` apply without a restart.

The CLI writes the default profile's `config.yaml`, the file a multiplexing
gateway reads. A gateway that runs a named profile without multiplexing reads
that profile's own `config.yaml` instead, which the CLI's `/policy` does not
write.

To run `/policy` from a direct message, the bot must admit you there: direct
messages keep the platform's own allowlists (`DISCORD_ALLOWED_USERS`, …), so a
member admitted only by a group cannot write to the bot. A server admin who is
no bot owner also needs `policy` in the direct messages' `user_allowed_commands`
(beside `allow_admin_from`). In a server channel, `/policy` acts on that server;
`status` and fields are shown and set only in a direct message or the CLI.

Keep the platform's allowlists to the people who may reach the bot outside
governed servers. They admit nobody in a governed server, but they decide direct
messages and servers without an entry, and every server when the gateway starts
without a readable `config.yaml` (then nothing is governed; see below).

#### What access groups do not do [#access-groups-limits]

- **Profiles are not tenants.** A model serving a restricted group reaches what
  its profile's toolsets, model and auxiliary endpoints and loaded plugins reach,
  inside one process and one OS user. Plugins loaded in the profile see the
  members' messages through their hooks and may call tools without going through
  the toolset list.
- **Only governed servers.** Direct messages, servers without an entry, other
  platforms and a secondary profile's own bot keep their own allowlists;
  `require_profile_route` and a catch-all route cover direct messages and servers
  without an entry.
- **No other surface.** The API server, cron jobs and local CLI, TUI and Desktop
  sessions carry no message of a governed server, so access groups do not apply
  to them. A job the operator creates in a restricted profile runs with the
  toolsets the job names.
- **The tool list is the operator's.** R2 keeps the `cronjob`, `kanban` and
  `connections` tools out of a restricted profile, not the host: a profile left with terminal, file
  or code-execution tools can reach `hermes cron`, `hermes kanban` and
  `cron/jobs.json` through them.
- **`enforce_checks: false` waives the check**, for a profile without a
  `config.yaml` too, which then runs on Hermes' defaults.
- **Roles decide restricted groups only.** Whoever may hand out roles in a
  Discord server can move people into its restricted groups, never into an admin
  or unrestricted group (those list user ids, and only bot owners set them).
- **Server admins work inside their server's profiles.** They point groups only
  at profiles a restricted group of their server already runs in; a bot owner
  brings a new profile into a server. Within the server they can give such a
  profile to more members, also one a bot owner's group uses for a trusted role.
- **Server admins set plugin fields**, all but `env_name` fields. A plugin whose
  field selects data (a tenant, a scope) declares it `env_name`, or checks that a
  value belongs to the group's server.
- **A memory provider's restraint is its own.** `restricted_profile` and empty
  `access_fields` tell a provider to read and write nothing; Hermes does not
  enforce that.
- **Changes reach new input.** A change to the groups or to a restricted profile
  reaches messages that arrive at least a second later; a turn already running
  finishes in its profile, and a follow-up already waiting inside it runs as it
  was admitted. An approval that turn raises once no group runs it there any
  more, or in a turn without the sender's roles (an internal event's), is
  approved by the server's admins and bot owners only. A server admin taken out
  of the admin group, or a bot owner taken off `allow_admin_from`, can still
  answer an approval raised before that change, by its button or a plain-text
  reply, until the prompt times out (`approvals.timeout`); a typed `/approve` is
  checked against the current groups and bot owners, while "always" counts the
  bot owners recorded with the prompt.
- **Some commands slip past the tiers.** `/status` and `/context` sent while a
  turn runs are answered before slash gating; Discord's native `/thread` admits
  by group but is not part of the tiers.
- **`/policy` and other writers.** `/policy` writes take one lock and re-check the
  file before they replace it; a change another program writes to `config.yaml`
  at that moment can be lost. `/policy` builds the table of the file it wrote
  off the event loop; after a change another program writes, the next message
  from a server builds it on the event loop (about half a second at a thousand
  governed servers). A server admin's changes are paced by their cost
  ([`/policy`](../reference/slash-commands.md#policy-access-groups)).

When a `config.yaml` stops parsing, each setting falls back differently. The
"last good copy" is the last copy this process parsed, else the newest good
backup Hermes keeps of the file:

| Setting | The file stops parsing | No good copy |
|---|---|---|
| `gateway.access_groups` (bot profile) | every server it governed refuses every message until the file parses again, and no one is a bot owner there (the CLI keeps its rights); a gateway that starts while it does not parse refuses every server of every platform until it parses (if the file sets the key outside a comment), and marks no profile restricted. No copy is used | the same |
| `gateway.require_profile_route` (bot profile, read at start) | the last good copy; every platform if that copy lacks it but the file sets it | every platform if the file sets it, else off |
| `discord.history_backfill` (serving profile) | no backfill for its turns; no copy is used | no backfill |
| `context_references.enabled` | the last good copy | references stay literal |
| `gateway.media_delivery_caches` (serving profile) | the last good copy | `none` |
| `platform_toolsets_exact` | the last good copy | unset: lists stay open |
| the baseline check (restricted profile) | R1 fails, so with `enforce_checks: true` the profile's restricted groups are refused | the same |

## Start, stop, or restart all gateways at once

Every agent is served by the one host gateway, so the default agent's
lifecycle commands already act on all of them:

```bash
hermes gateway start      # start the host gateway (serves every unparked agent)
hermes gateway stop       # stop it — every agent goes offline
hermes gateway restart    # restart it — every agent reconnects
hermes gateway status     # host status, including which agents it serves
hermes gateway list       # every agent and its gateway state
```

`hermes gateway stop --all` additionally stops any leftover per-agent gateway
processes on the box (for example a `--force` fleet member).

:::tip
The `default` agent is targeted with `hermes gateway <action>` (no `-p`).
:::

## Manage one agent [#manage-one-profile]

For a named agent served by the host, the lifecycle verbs act on that agent
only (see [Stopping one agent](#stopping-one-profile-without-stopping-the-host)):

```bash
coder gateway stop       # park coder; the host and other agents keep running
coder gateway start      # unpark coder and serve it again
coder gateway restart    # reconnect coder with its current configuration
coder gateway status     # coder's status on the host
```

These are equivalent to `hermes -p coder gateway <action>` — useful if an
agent alias is not on `PATH` or if you target agents dynamically from a
script. `coder gateway install` / `coder gateway run` do not create a second
process; they are refused unless the agent is one of the
[boundary cases](#no-new-per-profile-gateways) started with `--force`.

## Service files

The host gateway installs one service under the default agent's names:

| Platform | Path                                                     |
| -------- | -------------------------------------------------------- |
| macOS    | `~/Library/LaunchAgents/ai.hermes.gateway.plist`         |
| Linux    | `~/.config/systemd/user/hermes-gateway.service`          |

An agent that runs its own gateway with `--force` installs a separately named
service (`ai.hermes.gateway-<profile>.plist` /
`hermes-gateway-<profile>.service`), so the two never clash.

## Viewing logs

Each agent writes to its own log files:

```bash
# Default profile
tail -f ~/.hermes/logs/gateway.log
tail -f ~/.hermes/logs/gateway.error.log

# Named profile
tail -f ~/.hermes/profiles/<name>/logs/gateway.log
tail -f ~/.hermes/profiles/<name>/logs/gateway.error.log
```

Stream every agent's log simultaneously:

```bash
tail -f ~/.hermes/logs/gateway.log ~/.hermes/profiles/*/logs/gateway.log
```

The CLI also has a structured log viewer:

```bash
hermes logs -f                  # follow default profile
hermes -p coder logs -f         # follow one profile
hermes logs --help              # filters, levels, JSON output
```

## Identify what's actually running

```bash
hermes profile list             # profiles + model + gateway state
hermes gateway status           # host gateway and the agents it serves
launchctl list | grep hermes    # macOS — PIDs and labels
systemctl --user list-units 'hermes-gateway*'    # Linux — units
```

## Editing configuration

Every agent keeps its config inside its own directory:

```
~/.hermes/profiles/<name>/
├── .env              # API keys, bot tokens (chmod 600)
├── config.yaml       # model, provider, toolsets, gateway settings
└── SOUL.md           # personality / system prompt
```

The default agent uses `~/.hermes/` directly with the same three files.

Edit them with any editor or via the CLI:

```bash
hermes config set model.model anthropic/claude-sonnet-4    # default profile
coder config set model.model openai/gpt-5                  # named profile
```

After editing `.env` or `config.yaml`, restart the affected gateway:

```bash
coder gateway restart        # reconnect one agent
# or, for everything:
hermes gateway restart
```

## Keeping the host awake

The gateway process can run all day, but the operating system will still try
to sleep when idle. Two patterns:

### macOS — `caffeinate`

`caffeinate` is built into macOS and prevents sleep while it runs. No install.

```bash
caffeinate -dis                    # block display, idle, and system sleep
caffeinate -dis -t 28800           # same, auto-exit after 8 hours
caffeinate -i -w $(cat ~/.hermes/gateway.pid) &   # awake while default gateway runs

# Persistent: run in background and forget
nohup caffeinate -dis >/dev/null 2>&1 &
disown

# Inspect / stop
pmset -g assertions | grep -iE 'caffeinate|prevent|user is active'
pkill caffeinate
```

| Flag   | Effect                                            |
| ------ | ------------------------------------------------- |
| `-d`   | block display sleep                               |
| `-i`   | block idle system sleep (default)                 |
| `-m`   | block disk sleep                                  |
| `-s`   | block system sleep (AC-powered Macs only)         |
| `-u`   | simulate user activity (prevents screen lock)     |
| `-t N` | auto-exit after `N` seconds                       |
| `-w P` | exit when PID `P` exits                           |

:::warning[Lid-close still sleeps the Mac]
`caffeinate` cannot override the hardware-driven lid-close sleep on MacBooks.
For lid-closed operation, change your Energy Saver / Battery preferences or
use a third-party tool.
:::

### Linux — `systemd-inhibit` or `loginctl`

```bash
# Inhibit suspend while a command runs
systemd-inhibit --what=idle:sleep --who=hermes --why="gateways running" \
  sleep infinity &

# Allow user services to keep running after logout (recommended).
# `hermes gateway install` tries non-root `loginctl enable-linger` automatically first;
# run with `sudo` only if your system denies non-root lingering:
sudo loginctl enable-linger "$USER"
```

After enabling lingering, your systemd user units (including
`hermes-gateway-<profile>.service`) continue running across SSH disconnects
and reboots.

## Token-conflict safety

Each agent must use unique bot tokens for each platform. If two agents
share a Telegram, Discord, Slack, WhatsApp, or Signal token, the second
gateway refuses to start with an error naming the conflicting agent. Under
[multiplexing](#alternative-one-gateway-for-all-profiles-multiplexing) the same
rule parks only the duplicate agent's adapter and the shared gateway keeps
running.

To audit:

```bash
grep -H 'TELEGRAM_BOT_TOKEN\|DISCORD_BOT_TOKEN' \
     ~/.hermes/.env ~/.hermes/profiles/*/.env
```

## Migrating from per-agent gateways [#migrating-from-per-profile-gateways]

If your agents each run their own gateway today (one systemd unit or launchd
agent each, from a release before multiplex-only), the default gateway's
boot preflight keeps it standalone until they are folded (the unset default
never double-binds a running fleet). `hermes update` folds them for you unless a
real boundary blocks it (below); the same fold is one command, and re-running it
on a half-migrated host (flag on, a unit left behind, a crash between the two)
finishes the job instead of reporting "already multiplexed":

```bash
hermes gateway migrate --multiplex --dry-run   # print the plan and any blockers; changes nothing
hermes gateway migrate --multiplex             # apply (asks for confirmation on a TTY; -y skips)
```

There is no `--standalone` reverse command: a per-agent fleet is not a
supported target. A blocked fleet keeps running as it is, and each agent
keeps `hermes -p <name> gateway install --force` as its path — or opts out of
the host gateway with `gateway.standalone: true` (see
[No new per-agent gateways](#no-new-per-profile-gateways)), which
`hermes gateway migrate --multiplex` respects.

### Docker / Hermes Cloud (s6-supervised container)

Inside the official image every agent has an s6 slot
(`/run/hermes-service/gateway-<profile>`). The container's boot registers every *named*
slot down and folds its autostart intent into the root slot, so a fresh boot
already multiplexes. An **in-place** update no longer needs a container restart
to converge either: `hermes gateway migrate --multiplex` (and the hook `hermes
update` runs) parks any named slot that is still up (`s6-svc -d` plus a `down`
file so a supervisor restart does not revive it), folds its intent into the root
slot through the same rule the boot uses, and restarts the root slot. A
registered-down slot is never a blocker — only a slot that is actually up is.
The one thing the command still cannot do from inside is create a root slot the
boot never registered; that case names itself and asks for a container restart.

### What `hermes update` does

After a successful update, when the install has two or more agents, at least
one secondary agent runs its own gateway (a live process or an installed
service) and `gateway.multiplex_profiles` is off, `hermes update` runs the same
preflight:

- **Nothing blocks it** → the migration runs automatically (the same code path
  as `hermes gateway migrate --multiplex --yes`) and prints what it did. This
  is deterministic and never prompts, so it also runs on headless/cron updates.
- **Something blocks it** → a warning block lists each blocker with its exact
  fix and the one-liner to run later. Nothing is changed.

Single-agent installs are never migrated (there is nothing to gain), and an
install that is already multiplexing is left alone. `hermes update` also does
nothing when no secondary agent runs its own gateway — it never flips modes
on an install where nothing was running.

### Boundaries `hermes update` never crosses on its own

The unattended hook only folds agents that share **one UNIX user, one service
domain and one `profiles/` tree** — the shape `hermes profile create` produces.
A standalone secondary behind any of these boundaries stops the automatic path:

| boundary | example |
|---|---|
| different service manager or scope | default on user systemd, a secondary on **system** systemd (or launchd), or the default detached with a service-managed secondary |
| more than one installed unit on an agent | a user **and** a system unit for the same agent (the explicit command removes both) |
| different UNIX user | a system unit with its own `User=`, or a live gateway owned by another uid; a system unit whose `User=` this host cannot resolve — on the secondary **or** on the default — counts as unknown, never as "same user" |
| `HERMES_HOME` outside `<default home>/profiles/` | a unit pinning `HERMES_HOME=/opt/hermes/profiles/emma` |

In that case `hermes update` prints the boundary it found plus
`hermes gateway migrate --multiplex`, and changes nothing — no unit is removed
and the per-agent gateways keep running (`--force` remains their path where
a boundary like these blocks the fold; an agent free of them opts out with
`gateway.standalone: true`). Collapsing such a fleet replaces a
kernel-enforced boundary (file ownership, `User=`) with in-process isolation,
which is an operator's decision. The explicit command still makes it: the same
findings appear as **notices** in `hermes gateway migrate --multiplex --dry-run`
so you can read them first, and `--multiplex` proceeds when you confirm.

### Opting out of the automatic migration

Set `gateway.auto_multiplex_migration: false` on the **default** agent to keep
the automatic fold from ever running on this install:

```bash
hermes config set gateway.auto_multiplex_migration false
```

`hermes update` then leaves per-agent gateways exactly as they are, with no
output and no changes, however eligible the install looks. The setting lives in
config, so it survives updates — the decision is made once rather than
re-litigated on every release. It is read from the effective config like every
other setting, so a value pinned in the managed scope (`/etc/hermes/config.yaml`)
wins over the agent's own file. It governs the **automatic** path only:
`hermes gateway migrate --multiplex` is an explicit request and still migrates
(and is the supported way to opt back in). Absent or `true` keeps the default
behaviour described above.

The same setting covers a gateway that booted with only the default agent.
Normally, once you create a second agent (Desktop's New Agent or
`hermes profile create`), that gateway starts serving every agent in place,
with no restart. With `auto_multiplex_migration: false` it keeps serving only
its own agent, and the new agent is refused with that reason until you run
`hermes gateway migrate --multiplex` or set the key back to `true`. The key is
re-read on every agent rescan, so setting it back takes effect within about
30 seconds, with no restart.

The explicit command is different: `hermes gateway migrate --multiplex` with
two or more agents and **no** standalone secondary gateway still applies the
one remaining step — it sets `gateway.multiplex_profiles: true` and (re)starts
the default gateway. You asked for multiplex; you get multiplex.

:::tip[Clones do not carry channels]
`hermes profile create --clone` leaves the source's bot tokens and allowlists
behind (see [Agents → messaging channels are never cloned](./profiles.md#messaging-channels-are-never-cloned---clone-channels-to-opt-in)),
so a fleet of clones no longer trips the duplicate-credential blocker below.
Older clones that still carry them are flagged by `hermes profile list`.
:::

### What the migration does

1. Stops each secondary agent's standalone gateway and uninstalls its
   service (systemd user/system unit or launchd agent). What was removed is
   recorded in `~/.hermes/gateway_migration.json` for rollback.
2. Sets `gateway.multiplex_profiles: true` in the **default** agent's
   `config.yaml`.
3. Restarts the default gateway — or installs and starts it on the same service
   manager the secondaries were using, so a systemd-managed fleet stays
   systemd-managed.
4. Waits for the default gateway to record `served_profiles` covering every
   agent, then prints a summary.

### Blockers and fixes

| Blocker | Why | Fix |
|---|---|---|
| Two agents configure the same platform credential (e.g. the same `TELEGRAM_BOT_TOKEN`) | Under one process a bot token can only be polled once; the multiplexer would park the duplicate and that agent's bot would go silent | Remove the token from the second agent, or keep it in `default` and route that agent's chats with [`profile_routes`](#routing-shared-bot-chats-to-profiles-profile_routes) |
| A secondary agent enables a port-binding platform that has **no** `/p/<profile>/` ingress on the default listener | The multiplexer skips that whole agent (see [rule 2](#2-http-inbound-platforms-are-reached-via-a-pprofile-url-prefix)) | Disable the platform in that agent (`platforms.<name>.enabled: false`), or run the agent standalone: set `gateway.standalone: true` in its own `config.yaml` and wait for the host to rescan (at most 30 seconds), or send its `rescan-profiles` control verb. Use `hermes -p <name> gateway install --force` only where a boundary blocks the fold. |

The credential check reuses the gateway's own conflict detection, so its verdict
matches what the multiplexer does at startup. Which port-binding platforms have
a `/p/<profile>/` ingress is read from the adapters themselves (each declares
`serves_profile_prefix`), so the preflight stays correct as new HTTP-inbound
adapters gain the prefix.

### What changes for inbound-port agents [#what-changes-for-inbound-port-profiles]

A secondary agent that used `api_server` or `webhook` on its own port is
**not** blocked — but its URL changes. The preflight prints the exact new URL,
for example:

```
Profile 'coder': api_server moves onto the default listener at
http://127.0.0.1:8642/p/coder/v1/... (its key/secret is unchanged; update
clients that call the old per-profile port).
```

The agent's own `API_SERVER_KEY` / webhook secret keeps authenticating the
prefixed URL; nothing else about the key changes.

### Agents created after the migration [#profiles-created-after-the-migration]

An agent created while the multiplexer runs is served without a restart (see
above). `hermes profile create` confirms this when the live multiplexer picked the
agent up; it prints the `hermes gateway restart` reminder only when it could not
reach the multiplexer (for example, a gateway started from an older build).

### Failure handling and resuming

The migration is transactional. Failures it can see
coming from the plan (a system unit that would have to run as root without a
recorded `User=`, a config file it cannot rewrite) are refused before any
per-agent gateway is stopped. Anything that fails after the manifest is
written — the flag write, a later secondary's stop or unit removal, the
default's install or start — rolls back through the manifest on the spot, so no
agent is left without a gateway. Should the process die anywhere in that
window, the next `hermes gateway migrate --multiplex` sees the flag on, the
manifest, and no live multiplexer serving the migrated agents (an installed
but stopped default unit does not count) and resumes from the manifest instead
of reporting "already multiplexed". A manifest on disk always means
*unfinished*: it is the resume record, not a rollback command — there is no
`--standalone` reverse, and the compensator above only ever runs inside a
single failed apply so that no agent is left without a gateway.

Not covered automatically: s6-supervised containers — they converge on the next
container start (the per-agent slots are registered down and the root gateway
multiplexes; a `gateway.standalone: true` agent boots its own slot from its own
run intent instead). Windows Scheduled Tasks are folded by the command. The dashboard's
System page offers the same migration as a button when the preflight finds an
eligible install.

## Updating the code

`hermes update` pulls the latest code once and syncs new bundled skills into
every agent:

```bash
hermes update
```

Running gateways are restarted by the update itself; on an install that still
runs one gateway per agent, the update then runs the
[migration to a single multiplexed gateway](#migrating-from-per-profile-gateways)
— automatically when nothing blocks it, otherwise as a warning naming the
boundary (different UNIX user, `HERMES_HOME` outside `profiles/`) and the
one-liner to run yourself.

User-modified skills are never overwritten.

## Troubleshooting

### "Could not find service in domain for user gui: 501"

You ran `hermes gateway start` after a previous `hermes gateway stop`. The
CLI's `stop` does a full `launchctl unload`, which removes the service from
launchd's registry. The CLI catches this specific error on `start` and
automatically re-loads the plist (`↻ launchd job was unloaded; reloading
service definition`). The service starts normally. Nothing to fix.

### Stale PID after a crash

If an agent's gateway shows `not running` but a process is still alive:

```bash
ps -ef | grep "hermes_cli.*-p <profile>"
cat ~/.hermes/profiles/<profile>/gateway.pid
kill -TERM <pid>          # graceful
kill -KILL <pid>          # if that fails after a few seconds
<profile> gateway start
```

### Forcing a hard reset of one service

```bash
# macOS
launchctl unload ~/Library/LaunchAgents/ai.hermes.gateway-<profile>.plist
launchctl load   ~/Library/LaunchAgents/ai.hermes.gateway-<profile>.plist

# Linux
systemctl --user restart hermes-gateway-<profile>.service
```

### Health check

```bash
hermes doctor                  # default profile
hermes -p <profile> doctor     # one profile
```
