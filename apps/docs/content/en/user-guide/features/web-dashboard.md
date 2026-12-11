---
sidebar_position: 15
title: "Hermes Web Dashboard"
sidebar_label: "Web Dashboard (Deprecated)"
description: "Deprecated browser-based administration panel — replaced by the gateway Webapp (hermes webapp) and Hermes Desktop"
---

# Hermes Web Dashboard

:::warning[Deprecated — slated for removal]
The standalone web dashboard (`hermes dashboard`) is **deprecated and being removed**. Use the gateway's
[Webapp](../desktop.md#use-the-desktop-workspace-from-a-browser) (`hermes webapp`) or [Hermes Desktop](../desktop.md)
instead, and configure remote sign-in with [Webapp Authentication](./webapp-auth.md) (`hermes webapp register` /
`hermes webapp password`).

To migrate an existing dashboard backend to the gateway, preview the move with
`hermes gateway migrate --backends --apply --dry-run` (see
[Moving a dashboard backend to the gateway](#moving-a-dashboard-backend-to-the-gateway)). `hermes serve` is also
deprecated for hosting chats: the gateway is the supported backend for Hermes Desktop, the Webapp, and the mobile apps.
:::

The web dashboard is a legacy browser-based UI for managing your Hermes Agent installation.

:::tip
For remote sign-in on new setups, use [Webapp Authentication](./webapp-auth.md) (`hermes webapp register`). If you also want Nous Portal to wire up the model and tool gateway, see [Nous Portal](../../integrations/nous-portal.md).
:::

## Quick Start

```bash
hermes dashboard
```

This starts a local web server and opens `http://127.0.0.1:9119` in your browser. The dashboard runs entirely on your machine — no data leaves localhost.

On a loopback address the dashboard's pages never carry its session token, so another account on the machine (or a sandbox that can reach this port) cannot read it from `http://127.0.0.1:9119`. `hermes dashboard` instead prints a one-use link (valid for 60 seconds) and opens it in your browser; on macOS, the BSDs and WSL it opens the link through a page only you can read, or you open the printed link yourself. The link is printed only to a terminal: when the output goes to a log or a pipe (a service manager), the dashboard prints only a reminder to run `hermes dashboard` in a terminal. The link signs that browser tab in, and reloading the tab keeps working. A tab opened by typing the address, or a tab left open across a dashboard restart, asks you to run `hermes dashboard` again: with a dashboard already running, that command prints a new link for it (valid for 30 seconds). Scripts that read the token from the page must provision it instead with `HERMES_DASHBOARD_SESSION_TOKEN`, and `hermes serve` no longer serves a token page at `/`.

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--port` | `9119` | Port to run the web server on |
| `--host` | `127.0.0.1` | Bind address |
| `--no-open` | — | Don't auto-open the browser |
| `--insecure` | off | **Deprecated / no-op.** Formerly bypassed auth on a non-loopback bind; it no longer disables authentication — a public bind always requires an auth provider (password or OAuth) |
| `--isolated` | off | When launched from a named agent (`worker dashboard`), run a dedicated per-agent server instead of routing to the machine dashboard. It lists only that agent; this is not a security boundary (see [Managing multiple agents](#managing-multiple-profiles)) |

```bash
# Custom port
hermes dashboard --port 8080

# Start without opening browser
hermes dashboard --no-open
```

For remote/non-loopback browser access, use the gateway Webapp (`hermes webapp register` or `hermes webapp password`, followed by `hermes webapp --host 0.0.0.0`) — see [Webapp Authentication](./webapp-auth.md).

## Managing multiple agents [#managing-multiple-profiles]

The dashboard is a **machine-level** management surface: one server manages
every [agent](../profiles.md) on the machine. An agent switcher in the
sidebar (visible whenever more than one agent exists) decides which
agent the management pages read and write — Config, API Keys, Skills,
MCP, Models, and the Chat tab all follow it. While an agent other than
the dashboard's own is selected, an amber banner names the managed agent
so the write target is never ambiguous.

The selection lives in the URL (`?profile=<name>`), so deep links like
`http://127.0.0.1:9119/skills?profile=worker` land with the switcher
preselected and survive refresh.

Launching the dashboard from an agent alias routes to the machine
dashboard instead of starting a second server:

```bash
worker dashboard
# → already running: opens the browser at ?profile=worker
# → not running:     starts the machine dashboard with "worker" preselected
```

A dashboard started this way keeps `worker` as its fallback scope for the
whole server lifetime: a deep link that omits `?profile=` (for example a
`/chat?resume=<id>` link) still opens under `worker`, so the embedded chat
sees that agent's MCP servers, model and skills. An explicit `?profile=`
in the URL always wins.

Pass `--isolated` to opt out and run a dedicated server for that agent
(the pre-unification behavior). Its agent list, `/api/status` agent
names, unified session sidebar and the Desktop agent rail (and so its
SOUL editor) show only the launch agent.

:::warning[`--isolated` is not a security boundary]
`--isolated` is a routing and operations convenience, not tenant isolation.
Every agent under one OS user can read every other agent's files: on
the dedicated server, routes that take an agent selector, `/api/fs/*` and
the agent's own terminal and file tools can still reach sibling agents
(`~/.hermes/profiles/*`). Different auth per agent's server
does not change that. To keep people's data apart (family members,
customers, teams), run each tenant's Hermes as a **separate OS user** or in
a **separate container**. See [SECURITY.md](https://github.com/NousResearch/hermes-agent/blob/main/SECURITY.md) §2.2.
:::

The **Chat** tab follows the switcher too: a scoped chat spawns its PTY
child with the selected agent's `HERMES_HOME`, so the conversation runs
with that agent's model, skills, memory, and session history. Switching
agents starts a fresh terminal session.

Hub actions (skill install/update/uninstall, MCP add, toolset setup)
run with the target agent's own secret scope — its `.env` and configured
secret sources — not the dashboard process's environment; this includes
actions targeting the `default` agent from the machine dashboard.

What stays per-agent and is *not* absorbed by the switcher: gateway
processes (manage them via `hermes -p <name> gateway …`), each agent's
session database, and cron schedulers (the Cron page already aggregates
across agents with its own filter).

## Prerequisites

FastAPI, Uvicorn, and the platform PTY helper are core Hermes dependencies.
The `web` extra adds exact constraints for the HTTP stack. The `pty` extra is
empty because its dependencies are already core. Standard PM setup includes
`web` through `all`.

If these dependencies are damaged, run `hermes pm repair` and restart Hermes.
For source setup, use the [PM developer workflow](../../reference/package-management.md#developer-workflow).
Messaging and voice extras are separate requests, not implied by `all`.

When you run `hermes dashboard` without the dependencies, it will tell you what to install. If the frontend hasn't been built yet, it builds automatically on first launch with the Node and pnpm Hermes provisions.

The Chat tab is part of every `hermes dashboard` launch — the embedded browser chat pane (running the TUI over PTY/WebSocket) is always available, with no extra flag required.

## Pages

### Status

The landing page shows a live overview of your installation:

- **Agent version** and release date
- **Gateway status** — running/stopped, PID, connected platforms and their state
- **Active sessions** — count of sessions active in the last 5 minutes
- **Recent sessions** — list of the 20 most recent sessions with model, message count, token usage, and a preview of the conversation

The status page auto-refreshes every 5 seconds.

#### Resource pressure banner

When the host is running low on memory or disk, a banner appears at the top of
the dashboard (fed by the same status poll — no extra requests):

- **"Your agent is almost out of memory and may restart"** — system available
  memory has dropped to *elevated* (< 128 MiB or < 15%) or *critical*
  (< 64 MiB or < 5%) levels, as sampled by the gateway's 30-second heartbeat.
- **"Your agent restarted unexpectedly, most likely because it ran out of
  memory"** — the lifecycle ledger recorded an unclean exit under memory
  pressure on the previous boot (a suspected OOM kill).
- **Disk warnings** — the volume holding `~/.hermes` is nearly full
  (*elevated* below 512 MB free, *critical* below 256 MB free).

Only the most severe active warning shows at a time (disk critical > memory
critical > OOM restart > disk elevated > memory elevated). Dismissals are
scoped to the current gateway boot: dismissing a warning surfaces the next
active one, a gateway restart or an escalation (elevated → critical) re-opens
it, and a stale heartbeat renders nothing rather than a spurious alert.

### Chat

The **Chat** tab embeds the full Hermes TUI (the same interface you get from `hermes --tui`) directly in the browser. Everything you can do in the terminal TUI — slash commands, model picker, tool-call cards, markdown streaming, clarify/sudo/approval prompts, skin theming — works identically here, because the dashboard is running the real TUI binary and rendering its ANSI output through [xterm.js](https://xtermjs.org/) with its WebGL renderer for pixel-perfect cell layout.

**How it works:**

- `/api/pty` opens a WebSocket authenticated with the dashboard's session token
- The server spawns `hermes --tui` behind a POSIX pseudo-terminal
- Keystrokes travel to the PTY; ANSI output streams back to the browser
- xterm.js's WebGL renderer paints each cell to an integer-pixel grid; mouse tracking (SGR 1006), wide characters (Unicode 11), and box-drawing glyphs all render natively
- Resizing the browser window resizes the TUI via the `@xterm/addon-fit` addon
- A quiet PTY socket sends a small resize keepalive every 20 seconds, so reverse proxies with idle timeouts (nginx, Caddy) don't drop a chat that is merely waiting; proxies that cap a connection's total lifetime (some tunnels close a socket after ~30 seconds regardless of traffic) still close it, and the chat reattaches to the same session automatically; automatic reconnects pause while the browser tab is hidden or you are on another dashboard page, and resume when you come back

**Resume an existing session:** from the **Sessions** tab, click the play icon (▶) next to any session. That jumps to `/chat?resume=<id>` and launches the TUI with `--resume`, loading the full history.

**Session switcher (right rail):** the Chat tab carries its own ChatGPT-style conversation list in a thin right rail beside the terminal, so you can swap conversations without leaving the page. The rail stacks the model picker on top and the session list directly below it; the terminal takes up most of the screen. The list shows your most recent sessions for the active agent — title (falling back to a message preview), relative last-active time, message count, and the source channel for non-CLI sessions. Click any row to resume it in place (the terminal respawns with that conversation's history); the active session is highlighted. **New chat** starts a fresh session, and a refresh control re-pulls the list. The rail is read-only for switching — delete, rename, export, and bulk cleanup still live on the **Sessions** tab. On narrow screens it folds into a slide-over panel.

**Workspace picker:** a fresh chat starts wherever the dashboard process was launched — useless when you are driving Hermes from a phone and want it in `~/code/foo`. The rail's **workspace** selector lists the same directories the Desktop sidebar knows: your explicit projects (`hermes projects`) and every discovered git repository (session-derived plus the `desktop.repo_scan_roots` scan), most recently active first, with an **Other path…** entry for anything else. The choice is remembered per agent and applies to the next **New chat** (a resumed session keeps its own working directory); the rescan button re-walks the discovery roots on the host, so a repo you just cloned over SSH shows up without a restart. A path that no longer exists is refused with an error instead of silently starting in the launch directory. Backed by `GET /api/chat/workspaces` and the `cwd` parameter of the `/api/pty` WebSocket.

**Prerequisites:**

- Node.js (same requirement as `hermes --tui`; the TUI bundle is built on first launch)
- `ptyprocess` — a core dependency on POSIX
- POSIX kernel (Linux, macOS, or WSL2).  The `/chat` terminal pane specifically needs a POSIX PTY — native Windows Python has no equivalent, so on a native Windows install the rest of the dashboard (sessions, jobs, metrics, config editor) works but the `/chat` tab will show a banner telling you to use WSL2 for that feature.

Close the browser tab and the PTY is reaped cleanly on the server. Re-opening spawns a fresh session.

To point [Hermes Desktop](#connecting-hermes-desktop-to-a-remote-backend) at a dashboard running on another machine instead of its own bundled backend, see the remote-backend section below.

### Connecting Hermes Desktop to a remote backend

Hermes Desktop normally launches its own local backend, but it can also attach to a dashboard running on a remote machine (a VM, a homelab box, etc.) via **Settings → Machines → Remote machine**. This is the most common source of "Desktop says the backend is ready but chat never works" reports, because Desktop's readiness check verifies less than the live chat connection actually needs.

:::info[Prerequisite: a `hermes dashboard` must be running on the remote host]
The "remote backend" Desktop connects to **is** a `hermes dashboard` process running on the remote machine — the same server this page documents. It has to be up and reachable before any of the steps below matter; Desktop attaches to it, it doesn't start it for you. Keep it running under `systemd`/`tmux`/etc. so it survives logout and reboots. The **gateway** (Telegram/Discord/Slack/etc.) is a *separate* long-running process — start it independently if you rely on messaging channels; it is not the thing the desktop app connects to.
:::

Desktop's "remote backend is ready" probe only hits `GET /api/status`, which is a public endpoint — it answers as soon as *any* dashboard is running on the host. The live chat connection is a **separate** WebSocket to `/api/ws` (and `/api/pty`), and that socket is gated by two more checks the status probe never touches:

1. **You must be authenticated.** When bound to a non-loopback address it engages the sign-in gate (see [Webapp Authentication](./webapp-auth.md)). Desktop signs in once and reuses the resulting session for the WebSocket via a single-use ticket. Without a configured provider, a non-loopback listener **fails closed at startup**.
2. **The bind host must allow the client and match the Host header.** A loopback bind (`127.0.0.1`) only accepts loopback clients, so a remote machine is rejected at the socket layer regardless of credentials. Bind to a non-loopback address (`--host 0.0.0.0`) so the peer-IP guard lets the remote client through. The remote URL you enter in Desktop must reach the server by the same host it bound to — the DNS-rebinding guard requires the Host header to match.

#### Remote dashboard setup

For new remote setups, prefer the gateway Webapp (`hermes webapp register` or `hermes webapp password`, followed by `hermes webapp --host 0.0.0.0`) — see [Webapp Authentication](./webapp-auth.md) and [Desktop → Connecting to a remote backend](../desktop.md#connecting-to-a-remote-backend).

If you still run a legacy `hermes dashboard` under `systemd`:

```ini
[Service]
EnvironmentFile=%h/.hermes/.env
ExecStart=/path/to/venv/bin/python -m hermes_cli.main dashboard \
    --host 0.0.0.0 --port 9119 --no-open
Restart=always
RestartSec=10
# Exit 78 (EX_CONFIG) is a deliberate refusal ("this host is already served by PID … on
# another port"); parking on it beats an infinite restart loop with nothing listening.
RestartPreventExitStatus=78
```

One backend serves a whole host, so when `hermes dashboard` finds a live backend it cannot
serve your typed `--host`/`--port` with, it refuses with exit 78 and names the owner. Stop that
backend, or give the service its own dedicated server with `--isolated`. The Desktop app's own
loopback backends never claim host ownership, so the two can coexist without either flag.

Configure a sign-in provider (`hermes webapp password` or `HERMES_DASHBOARD_BASIC_AUTH_*` in `~/.hermes/.env`), then in Desktop enter the **Remote URL** (e.g. `http://VM_IP:9119`) and **Sign in**. See [Webapp Authentication → Username and password](./webapp-auth.md#username-password) for the full configuration surface.

:::tip[Verify the gate is on before retrying Desktop]
From any machine, check that the dashboard advertises the username/password provider:

```bash
curl -s http://VM_IP:9119/api/status | jq '.auth_required, .auth_providers'
# true
# ["basic"]
```

- `auth_required: true` and `"basic"` in the providers list → Desktop's **Sign in** flow will work.
- `auth_required: false` → the bind is loopback, or the gate didn't engage. Bind to a non-loopback address.
- `auth_required: true` but no `"basic"` provider → the username/password env vars aren't loaded. Fix those first.
:::

If `/api/status` shows the gate is on with the `"basic"` provider and Desktop *still* fails to connect after signing in, the issue is past basic setup — grab a fresh `desktop.log` (Settings → Machines → Open logs) plus the dashboard's logs from the same retry window and look for the `/api/ws` close code (4403 = chat WS rejected by the request guard, e.g. Host/peer mismatch; 4401 = the WS ticket didn't authenticate).

#### Dashboard chats run in the gateway (`dashboard.sessions`)

By default (`dashboard.sessions: gateway`, or unset) a standalone `hermes serve` / `hermes dashboard` hands each `/api/ws` chat to the gateway that owns the same agent instead of running it in its own process. To keep the old behavior, where serve runs each chat turn itself beside the gateway, set it in `config.yaml`:

```yaml
dashboard:
  sessions: legacy   # gateway (default) | legacy (false/off/no also mean legacy); read once when serve starts
```

On an agent that Hermes Cloud runs (the Portal sets `HERMES_HOSTING=nous_cloud`) the default is `legacy`: the dashboard keeps running its own chats, as before, unless that agent's config sets `dashboard.sessions: gateway`.

**Starting the dashboard starts a sessions-only gateway.** With the default, starting `hermes dashboard` or `hermes serve` starts this agent's gateway if none is running. A gateway the dashboard starts this way serves chats only: it does not connect the messaging platforms configured for the agent (Telegram, Discord, Slack and the rest) and does not run scheduled (cron) jobs on their schedule. **Run now** on the Cron page still works through it. It exits on its own once idle after the dashboard stops. If a gateway is already running (an installed gateway service, `hermes gateway run`, or the one Hermes Desktop starts), the dashboard uses it as it is, and if a gateway service is installed but stopped, the dashboard starts that service, which is the full gateway. Starting the full gateway later (an installed gateway service, `hermes gateway run`, Hermes Desktop, or `hermes webapp`) replaces the sessions-only one, so your bots and scheduled jobs come up. Set `dashboard.sessions: legacy` to keep the old behavior, where the dashboard runs chats itself and starts no gateway.

With `gateway`, each `/api/ws` socket is piped to that agent's gateway, which admits and runs every turn, so a turn keeps going when serve restarts or stops (except with `local_runtime.enabled` when serve started the managed local model server, which stops with serve). Serve starts the gateway when it starts and whenever a chat connects and none runs, and keeps it up while serve runs. A gateway you stop yourself stays stopped until a chat connects again; one serve started exits on its own once idle after serve stops. Hosted Bot rooms ride the same piped socket, so serve does not run its own hosted-room service beside the gateway.

- **Cron Run now:** the dashboard's Run now is handed to the gateway too, which runs the job with its live messaging connections. When no gateway answers, it returns `503` naming the relay's reason (the one `session_relay` shows on `GET /api/status`) and runs nothing.
- **`?profile=`:** a client's `/api/ws?profile=<name>` is honored, so its new chats land in that agent. With `legacy` the in-process path ignores it and they land in serve's own agent.
- **Unreachable gateway:** the socket closes with code `4513` and a named reason, also shown as `session_relay` on `GET /api/status`. `4514` means the gateway's socket ended without a close frame.
- **Session maintenance:** while a gateway owns the agent, the Sessions page's bulk delete, **Delete empty** and prune are carried out by that gateway; serve never writes the session store beside it. A backup import still needs the gateway stopped.
- **Not relayed:** the terminal socket (`/api/console`) still runs in serve's own process.
- **Hosts where serve may not start a gateway** (an elevated Windows service session, a NixOS / Home Manager install whose gateway is its own unit): while no gateway runs, chats stay in serve's process as with `legacy`, and `session_relay.state` reads `local`.
- **Older clients:** the old request shapes (a prompt with no submission id, `session.activate`, lazy resumes, old `session.create` options) are rewritten for the gateway, and approval and clarify prompts reach a client that sent one of those old shapes as the request cards it expects. A Desktop app older than v0.23.0 that only watches a session someone else started may not see those prompts; update it.
- The local backend an older Desktop shell starts for itself always keeps the in-process path.

### Config

A form-based editor for `config.yaml`. All 150+ configuration fields are auto-discovered from `DEFAULT_CONFIG` and organized into tabbed categories:

![Config admin page — section filters on the left, auto-discovered fields on the right](/img/dashboard/admin-config.png)


- **model** — default model, provider, base URL, reasoning settings
- **terminal** — backend (local/docker/ssh/modal), timeout, shell preferences
- **display** — skin, tool progress, resume display, spinner settings
- **agent** — max iterations, gateway timeout, service tier
- **delegation** — subagent limits, reasoning effort
- **memory** — provider selection, context injection settings
- **approvals** — dangerous command approval mode (smart/manual/off)
- And more — every section of config.yaml has corresponding form fields

Fields with known valid values (terminal backend, skin, approval mode, etc.) render as dropdowns. Booleans render as toggles. Everything else is a text input.

**Actions:**

- **Save** — writes changes to `config.yaml` immediately
- **Reset to defaults** — reverts all fields to their default values (doesn't save until you click Save)
- **Export** — downloads the current config as JSON
- **Import** — uploads a JSON config file to replace the current values

:::tip
Config changes take effect on the next agent session or gateway restart. The web dashboard edits the same `config.yaml` file that `hermes config set` and the gateway read from.
:::

### API Keys

Manage the `.env` file where API keys and credentials are stored. Keys are grouped by category:

- **LLM Providers** — OpenRouter, Anthropic, OpenAI, DeepSeek, etc.
- **Tool API Keys** — Browserbase, Firecrawl, Tavily, Keenable, ElevenLabs, etc.
- **Messaging Platforms** — Telegram, Discord, Slack bot tokens, etc.
- **Agent Settings** — non-secret env vars like `API_SERVER_ENABLED`

Each key shows:
- Whether it's currently set (with a redacted preview of the value)
- A description of what it's for
- A link to the provider's signup/key page
- An input field to set or update the value
- A delete button to remove it

Advanced/rarely-used keys are hidden by default behind a toggle.

### Sessions

Browse and inspect all agent sessions. Each row shows the session title, source platform icon (CLI, Telegram, Discord, Slack, cron), model name, message count, tool call count, and how long ago it was active. Live sessions are marked with a pulsing badge.

- **Filter** — **Chats / Automation / All** tabs scope the list: *Chats* (the default) shows human conversations and hides automation noise (cron, tool, API, ACP sessions); *Automation* shows only those; *All* shows everything. An exact-source dropdown narrows further to a single channel (e.g. only Telegram). Search respects the active filter.
- **Search** — full-text search across all message content using FTS5. Results show highlighted snippets and auto-scroll to the first matching message when expanded.
- **Stats** — a summary bar shows total sessions, how many are active in the store, archived count, total messages, and a per-source breakdown.
- **Expand** — click a session to load its full message history. Messages are color-coded by role (user, assistant, system, tool) and rendered as Markdown with syntax highlighting.
- **Tool calls** — assistant messages with tool calls show collapsible blocks with the function name and JSON arguments.
- **Rename** — set or clear a session's title inline (pencil icon).
- **Export** — download a session (metadata + full message history) as JSON (download icon).
- **Prune** — the header "Prune old sessions" button deletes ended sessions older than N days.
- **Delete** — remove a session and its message history with the trash icon.

![Sessions admin page — stats bar, prune, and per-row rename / export / delete](/img/dashboard/admin-sessions.png)

### Logs

View agent, gateway, and error log files with filtering and live tailing.

- **File** — switch between `agent`, `errors`, and `gateway` log files
- **Level** — filter by log level: ALL, DEBUG, INFO, WARNING, or ERROR
- **Component** — filter by source component: all, gateway, agent, tools, cli, or cron
- **Lines** — choose how many lines to display (50, 100, 200, or 500)
- **Auto-refresh** — toggle live tailing that polls for new log lines every 5 seconds
- **Color-coded** — log lines are colored by severity (red for errors, yellow for warnings, dim for debug)

### Analytics

Usage and cost analytics computed from session history. Select a time period (7, 30, or 90 days) to see:

- **Summary cards** — total tokens (input/output), cache hit percentage, total estimated or actual cost, and total session count with daily average
- **Daily token chart** — stacked bar chart showing input and output token usage per day, with hover tooltips showing breakdowns and cost
- **Daily breakdown table** — date, session count, input tokens, output tokens, cache hit rate, and cost for each day
- **Per-model breakdown** — table showing each model used, its session count, token usage, and estimated cost

### Cron

Create and manage scheduled cron jobs that run agent prompts on a recurring schedule.

- **Create** — fill in a name (optional), prompt, cron expression (e.g. `0 9 * * *`), and delivery target (local, Telegram, Discord, Slack, or email)
- **Job list** — each job shows its name, prompt preview, schedule expression, state badge (enabled/paused/error), delivery target, last run time, and next run time
- **Pause / Resume** — toggle a job between active and paused states
- **Edit** — open a pre-filled modal to change a job's prompt, schedule, name, or delivery target
- **Trigger now** — immediately execute a job outside its normal schedule
- **Delete** — permanently remove a cron job

### Profiles

Create and manage [agents](../profiles.md) — isolated Hermes instances with their own config, skills, and sessions.

- **Profile cards** — each shows its model/provider, skill count, gateway state, description, and badges (active, default, alias)
- **Create** — name + optional clone-from-default / clone-everything / no-bundled-skills, description, and model; the dedicated Profile Builder page (`/profiles/new`) offers the full flow (model, MCPs, skills)
- **Manage skills & tools** — jumps to the Skills page scoped to that agent (sets the sidebar agent switcher)
- **Set as active** — flips the sticky default that **future CLI/gateway runs** pick up (same as `hermes profile use`). This does *not* change what the dashboard manages — that's the agent switcher's job
- **Edit model / description / SOUL** — inline editors writing into that agent
- **Rename / Delete** — named agents only

### Skills

Browse, search, and toggle installed skills and toolsets, and install new ones from the hub. Skills are loaded from `~/.hermes/skills/` and grouped by category.

- **Search** — filter installed skills and toolsets by name, description, or category
- **Category filter** — click category pills to narrow the list (e.g. MLOps, MCP, Red Teaming, AI)
- **Toggle** — enable or disable individual skills with a switch. Changes take effect on the next session.
- **Toolsets** — a separate view shows built-in toolsets (file operations, web browsing, etc.) with their active/inactive status, setup requirements, and list of included tools
- **Browse hub** — a third view searches the skill hub across all sources (the same as `hermes skills search`), installs any result by identifier with a live install log, and offers an "Update all" button to refresh installed skills.

![Skills admin page — the Browse hub view: search, install, and update](/img/dashboard/admin-skills-hub.png)

### MCP

Manage [MCP](./mcp) servers without the CLI. The same `mcp_servers`
block in `config.yaml` that `hermes mcp` reads from.

**Your MCP servers:**

- **Add** — register an HTTP/SSE server (URL) or a stdio server (command + args), with optional `KEY=VALUE` environment variables for stdio servers
- **Enable / disable** — toggle a server on or off without deleting it. A disabled server stays in config so you can re-enable it later. Takes effect on the next gateway restart.
- **Test** — connect to a server, list its tools, and disconnect — verifies the connection before the agent depends on it
- **Remove** — delete a server from the config
- Secret-shaped env values are redacted in the list view

### Webhooks

Manage dynamic [webhook subscriptions](../messaging/webhooks.mdx). The
webhook platform must be enabled in messaging settings first; the page shows a
hint when it isn't.

- **Create** — name, description, event filter, delivery target, optional direct-delivery mode, and an agent prompt. On creation the page surfaces the route URL and the one-time HMAC secret to copy.
- **Enable / disable** — toggle a subscription on or off. Disabled routes stay in the subscriptions file but the gateway rejects their incoming events (403). The gateway hot-reloads the file, so the change takes effect on the next event — no restart needed.
- **List** — each subscription shows its URL, events, and delivery target
- **Delete** — remove a subscription

![Webhooks admin page — subscriptions with enable/disable toggles](/img/dashboard/admin-webhooks.png)

### Pairing

Approve and revoke messaging users without the CLI — how a remote admin
onboards Telegram/Discord/etc. users to a paired gateway. Full parity with
`hermes pairing`.

- **Pending requests** — each shows platform, code, user, and age, with an Approve button
- **Approved users** — each shows platform and user, with a Revoke button
- **Clear pending** — drop all outstanding pairing codes

![Pairing admin page](/img/dashboard/admin-pairing.png)

### Channels

Connect Hermes to any messaging platform from the browser — full parity with
`hermes setup gateway`. The page lists every supported channel (Telegram,
Discord, Slack, Matrix, Mattermost, WhatsApp, Signal, BlueBubbles/iMessage,
Email, SMS/Twilio, Feishu/Lark, plus
the API server and webhook endpoints) with its live connection status; platforms from installed plugins (WeChat, QQ Bot, Yuanbao, DingTalk, WeCom, Home Assistant, ...) appear too.

- **Configure** — open a per-platform form with exactly the fields that channel needs (bot token, app token, server URL, allowlist, etc.). Secrets render as password inputs and are stored redacted; leaving a field blank keeps the existing value. Required fields are marked and validated. A "Setup guide" link points to the platform's credential docs.
- **Enable / disable** — toggle a channel on or off. The credential stays on disk; only the active state changes.
- **Test** — check whether the channel is configured, enabled, and reporting a live connection from the gateway.
- **Restart gateway** — credentials are written to `~/.hermes/.env` and the enabled flag to `config.yaml`; the gateway connects each enabled channel on its next restart, which you can trigger right from the page. On a system-scope install (`hermes gateway install --system`) the dashboard runs the restart under `sudo -n`, so the dashboard user needs passwordless sudo; without it the request fails immediately instead of reporting a restart that the CLI then refuses.

![Channels admin page — every messaging platform with status, enable toggles, and per-platform setup forms](/img/dashboard/admin-channels.png)

### System

A consolidated administration panel for installation-wide operations:

- **Host** — live system stats: OS / kernel, architecture, hostname, Python and Hermes versions, CPU core count + utilization, memory, disk usage of the Hermes home, uptime, and load average. (CPU/memory/disk come from `psutil` when installed; identity fields are always shown.) The Hermes version shows an **update-status badge** (up to date / N commits behind) and a **Check for updates** button. When an update is available on a git install, an **Update now** button opens a confirmation dialog — showing how many commits you'll pull — before running `hermes update` in the background. On Docker/Nix installs the dashboard can't apply the update in place, so it shows the correct out-of-band command instead.
- **Nous Portal** — login status, the active inference provider, and the Tool Gateway routing table (which tools run via the Portal vs. locally), with a link to manage your subscription. Read-only mirror of `hermes portal`.
- **Skill curator** — the background skill-maintenance status (active / paused, interval, last run) with pause/resume and a run-now button. Mirrors `hermes curator`.
- **Gateway** — start, stop, and restart the messaging gateway, with live status (running/stopped, PID, state)
- **Memory** — pick the external memory provider (or built-in only), and reset the built-in `MEMORY.md` / `USER.md` stores
- **Credential pool** — add and remove the rotating API keys the agent round-robins through (per provider). Keys are redacted in the list; the raw value only ever reaches the agent.
- **Operations** — run `doctor`, a security audit, create a backup, restore from a backup archive, update skills, show the system-prompt size breakdown, generate a support dump, or migrate config for retired settings. Each spawns a background action whose live log streams into the page.
- **Checkpoints** — see the `/rollback` shadow store size and prune it
- **Shell hooks** — list configured hooks with their consent + executable status, **create** a hook (event, command, matcher, timeout, with an opt-in consent grant), and remove one. Hooks run arbitrary commands, so the create form carries a security warning and the hook only fires after consent is granted.
- **Move to a single Hermes** — shown only when an older Hermes server (`hermes dashboard` or `hermes serve`) still serves the selected agent's home, or when the last move needs reporting. See [Moving a dashboard backend to the gateway](#moving-a-dashboard-backend-to-the-gateway).

![System admin page — host stats and Nous Portal status](/img/dashboard/admin-system-top.png)

![System admin page — skill curator, gateway, memory, and credential pool](/img/dashboard/admin-system-curator.png)

![System admin page — operations, checkpoints, and shell hooks](/img/dashboard/admin-system-ops.png)

Creating a shell hook (note the consent checkbox and the run-arbitrary-commands warning):

![New shell hook modal](/img/dashboard/admin-hook-create.png)

:::warning[Security]
The web dashboard reads and writes your `.env` file, which contains API keys and secrets. It binds to `127.0.0.1` by default — only accessible from your local machine, with no login required. Binding to any non-loopback address (including `0.0.0.0`) engages the [sign-in gate](./webapp-auth.md): the server refuses to start until an auth provider (Nous Portal OAuth, username/password, or OIDC) is configured.
:::

## Reporting dashboard background services

Hermes never installs a service for `hermes dashboard` or `hermes serve`, so any that run in the
background were set up by hand: a systemd unit copied from this page, a launchd plist, the Nix
`hermes-backend` unit, the Docker image's `dashboard` slot or Compose sidecar, or a Desktop SSH
backend. To list them and their current ownership:

```bash
hermes gateway migrate --backends --dry-run          # human-readable report
hermes gateway migrate --backends --dry-run --json   # the same report as JSON
```

For each backend the report shows its supervisor (systemd unit name, scope and unit file; launchd
label and plist; Nix-managed; s6 slot; container; Desktop; detached process; or unknown), the
`HERMES_HOME` it serves, and its ownership. The report itself changes nothing; when one of them
serves this home, the report ends with the command that shows the plan for moving it (see
[Planning a move to the gateway](#planning-a-move-to-the-gateway-dry-run)). The report never
stops, restarts or kills anything, never edits or writes a service file, unit, plist or ledger, and opens no network
connection; it exits 0 even when a scan fails. Normal Hermes startup still runs first, as for any
`hermes` command: it creates the `HERMES_HOME` layout and a default `SOUL.md` if missing, records the
install under `HERMES_HOME/installs/`, opens `logs/agent.log` and `logs/errors.log`, and prunes
`cache/scratch`. Running backends are found by what they run, whatever the unit is called; units
that are enabled but not running are listed only when they are named `hermes-serve*`,
`hermes-dashboard*` or `hermes-backend*`. On macOS a backend started through the install's `hermes`
launcher is found too, and its `runs:` line shows the launcher's inline source as
`'<inline launcher source>'`.

### Planning a move to the gateway (dry run)

```bash
hermes gateway migrate --backends --apply --dry-run          # the plan and every blocker
hermes gateway migrate --backends --apply --dry-run --json   # the same plan as JSON
```

The dry run prints what moving this home's old `hermes dashboard` / `hermes serve` backend onto the
gateway's Webapp would do. The command itself changes nothing: no file, unit, plist, config, `.env` or
process. It reads `GET /api/health` and, when sign-in is required, `GET /api/auth/providers` for
interactive sign-in choices. A failed provider-list read leaves those choices unknown. A backend from Hermes before v2026.7.30 has no `/api/health`: the dry run then
stops and says to restart that backend with the updated hermes, then run the dry run again. Without
`--dry-run`, `--apply` makes the move (see
[Moving a dashboard backend to the gateway](#moving-a-dashboard-backend-to-the-gateway)).

The plan names the old backend (its supervisor, pid and address) and the address the Webapp would
take: the same bind and port (loopback stays loopback, a wildcard stays a wildcard, one IP address
stays that address). It says whether sign-in is required, which `HERMES_DASHBOARD_*` settings would be
copied into `.env` (names only; values are never printed; one `.env` already sets is not copied, and a
`.env` line that sets a sign-in setting as a `${VAR}` template reading a VAR from outside the `.env` blocks
the move when the gateway's service would not start with the value VAR has for the old backend (a gateway
service not installed yet is judged as `hermes gateway install` would write it: the user manager's
environment plus the unit's `Environment=` lines, or the LaunchAgent's variables), or when
the old unit's `env` launcher sets VAR: put the literal value in `.env`, or set VAR where the gateway
runs), the public URL it would copy into
`webapp.public_url` (only one the gateway accepts; a refused one is a blocker and is not printed — and
when an external secret source is enabled under `secrets:`, the planner never reads vault values to
guess whether it sets `HERMES_DASHBOARD_PUBLIC_URL`, so it blocks until `webapp.public_url` is set;
"public" here just means the browser-facing `http://` or `https://` address used for sign-in
callbacks and Host/Origin checks, so a LAN hostname/IP or a loopback URL such as
`http://127.0.0.1:9119` works for local or Desktop-only setups without exposing anything to the
internet), the
state of the gateway service and the
Webapp bundle, how many turns are running on the old backend, and the steps in order. To find this
out it probes the old backend on its address as above and reads `systemctl show` / `launchctl`
and `/proc`; normal Hermes startup runs first, as for the report. Options: `--address HOST:PORT` (plan
for one backend when several serve this home), `--keep-webapp-address` (keep an already enabled Webapp
where it is), `--force-interrupt` (plan the move although a turn is running or a gateway runs outside its
service), `--json`.

Exit codes: 0 the move could run, or no old backend serves this home; 2 invalid invocation; 3 blocked
(the blockers are listed, for example a running turn, an address that matches no backend, a bind the
gateway would refuse, a public URL it would refuse, or the Webapp already enabled on another address);
6 this kind of backend cannot be migrated automatically (Nix, s6 or another container, a systemd
system unit, Windows, or a host where the gateway cannot be a service). Exit 6 prints the steps to do
it by hand, one per line, each `hermes` command naming this home (`hermes -p PROFILE ...`; for the default
home `hermes -p default ...`, so an agent chosen with `hermes profile use` does not redirect it; under a
Hermes root other than the standard one they also set it, e.g. `HERMES_HOME=/srv/team-hermes hermes -p work ...`, or
`$env:HERMES_HOME='C:\Teams\hermes'; hermes -p work ...` in PowerShell). They stop the old backend first, then install, start or restart the gateway by the line `hermes
gateway status` prints (the steps quote it), and end with `hermes webapp --status`. A gateway that has just
started takes a few seconds to serve the address; until then that prints "The gateway is not running", so
wait a few seconds and run it again. A by-hand move passes the same checks as an automatic one: an address the gateway
would refuse, a Webapp already enabled elsewhere, or a `webapp:` block the gateway would still refuse
after the move blocks it (exit 3) with no steps printed. A named agent whose gateway is another home's (the live host gateway serves it) is not
planned: the dry run names that gateway and stops. When it cannot tell which gateway serves the agent
(no service of its own and no running gateway serving it), it blocks and asks you to identify it. For a system unit only one line, `sudo
systemctl disable --now UNIT`, needs root, and the next one shows the unit is no longer active. For Nix
and containers the steps say what to change in the Nix configuration or the container definition
instead (Nix refuses `hermes config set` on a managed install; the image ships the Webapp built). Where
the gateway cannot be a service, the last step is `hermes gateway run`, for the supervisor you use. A
stopped system unit counts for this home only when it runs as you (`User=`) and pins no other
`HERMES_HOME`, judged by the environment systemd gives it (`Environment=`, then each `EnvironmentFile=`
in order, the later value winning); when a file it needs cannot be read, the dry run is blocked instead
of guessing. An `env` launcher in its ExecStart (`/usr/bin/env HERMES_HOME=/srv/other hermes dashboard`)
runs after that environment, and `systemctl show` joins its arguments with spaces, so the planner does
not read values on that line: one that sets or unsets a home variable (`HERMES_HOME`, `HOME`), uses an
option that changes the environment as a whole (`-i`, `-S`) or one it does not know, or has a `$` anywhere
but inside another variable's value (`-u ${DROP}`), blocks the dry run for that unit. Put `HERMES_HOME` in the unit's `Environment=` instead, or stop and disable that unit by
hand. A line that sets or unsets only other variables leaves the home to the unit's environment. A `.env`
sign-in template that reads a variable from outside the `.env` blocks the move when that line sets that
variable, or has a `-u`, `-C` or `-S` option at all, because the joined line does not show what those
leave set: put the literal value in `.env`. A backend whose command line cannot be read shows no address, and no step that needs one. On Windows the report names the Task Scheduler task that starts the old backend, or the
Startup-folder entry whose target and arguments are exactly the backend's command (when more than one
matches, or a matching entry may not be what started it, the steps say so and ask you to pick). The
steps end and disable that task (`schtasks /End`, `schtasks /Change ... /DISABLE`) or set the entry
aside before the gateway is installed; they run as typed in PowerShell or Command Prompt. On macOS a
LaunchAgent is planned like a systemd user unit.

### Moving a dashboard backend to the gateway [#moving-a-dashboard-backend-to-the-gateway]

```bash
hermes gateway migrate --backends --apply --dry-run   # the plan and every blocker; changes nothing
hermes gateway migrate --backends --apply [--yes]     # migrate (asks on a terminal without --yes)
hermes gateway migrate --backends --restore [--yes]   # undo a finished migration
hermes gateway migrate --backends --status [--json]   # state of the last or ongoing run
```

#### What changes in the browser [#what-changes-in-the-browser]

After a move, the old backend's address is served by the gateway's **Webapp**, the browser version of
Hermes Desktop. The Web Dashboard is not served at that address any more, so its pages are not there:
Chat, Sessions, Files, Analytics, Models, Logs, Cron, Skills, Plugins, MCP, Channels, Webhooks, Pairing,
Profiles, Config, Keys and System. The Webapp is a different interface with its own layout.

How you get in afterwards depends on the address (details in
[What clients notice after the move](#after-the-move)):

- **An address that asks for sign-in** (a wildcard, one IP address, or a public URL): each browser signs
  in once more at the same address.
- **A loopback address with no sign-in** (`127.0.0.1`, `::1` or `localhost`): typing or reloading the
  address shows a notice instead of the Webapp. Run `hermes webapp` on that computer: it opens the Webapp
  through a one-use link.

The dry run's last lines and the **Move** card with its confirmation say this before anything changes.
When `hermes update` carries out the move by itself, or prints why it did not, it says the same (see
[Moving it during `hermes update`](#moving-it-during-hermes-update)).

An agent that Hermes Cloud runs (the Portal sets `HERMES_HOSTING=nous_cloud`) is never moved: the dry run, `--apply` (also with `--force-interrupt`) and the **Move** card answer "This agent is run by Hermes Cloud, whose Portal uses its dashboard, so it is not moved to the gateway here." and change nothing (exit 6); `--restore` and `--status` work as usual.

#### Keeping or restoring the dashboard [#keeping-or-restoring-the-dashboard]

- **To keep the Web Dashboard at its address, turn the automatic move off** before you update:
  `hermes -p default config set gateway.auto_old_backend_migration false`. Otherwise the move runs
  when you run `--apply`, confirm the **Move** card, or when `hermes update` finds a backend whose move
  nothing blocks (see [Moving it during `hermes update`](#moving-it-during-hermes-update)).
- **To undo a finished move**, run `hermes gateway migrate --backends --restore`. It puts back
  `config.yaml` and `.env` from the backups, the gateway service as it was, and the old backend on its
  address with the enablement it had. It refuses when one of those files changed after the move (see
  below). `--restore` undoes a move the command carried out: a move done by hand (the steps the plan
  prints where it cannot carry out the move itself) has no record to restore from.
- **After a move, `hermes dashboard` cannot start on the gateway's port**: it names the gateway and exits
  78. Its message offers `--port <other>` to run it beside the gateway. A dashboard started that way is a
  server of its own: a second copy of Hermes that runs its own chats, apart from the gateway, and
  `hermes update` names a running one as an old backend again. The old unit stays stopped and disabled,
  so such a dashboard needs its own launcher.
- **`--keep-webapp-address`** and a Webapp already enabled on another address decide where the *Webapp*
  serves, not whether the dashboard keeps running. With the Webapp already enabled on an address other
  than the old backend's, the plan stops and names `--keep-webapp-address`; with that option the Webapp
  stays where it is and the old backend's address stops answering. When the two addresses are the same,
  the Webapp stays on that address and the Web Dashboard's pages are not served there. Either way the
  move stops the old backend.

The gateway does not serve the dashboard's pages itself, at the moved address or beside the Webapp.

`--apply` serves the old backend's address from the gateway's Webapp instead: same bind (loopback stays
loopback, a wildcard stays a wildcard, one IP address stays that address, plus the loopback socket the
gateway adds beside it for this machine's own clients) and same port. Before changing anything it records
the current state in `backend_migration.json` in the home, with mode-600 backups of `config.yaml` and
`.env`. Then it builds the Webapp bundle if it is missing, copies `HERMES_DASHBOARD_*` sign-in settings
that exist only in the old unit's environment into `.env` (names are printed, values never), installs the
gateway as a user service (`hermes gateway install`, which also tries to enable lingering; a launchd agent
on macOS), stops and disables the old unit (its file is kept; a drop-in `UNIT.d/hermes-migrated.conf` with
`RestartPreventExitStatus=78` makes a later manual start exit once and stay down), starts the gateway and
checks every address it now listens on within 300 seconds: `/api/status` answers from the gateway and the
Webapp page itself is served. A backend you started by hand is stopped by its recorded process ID (only
while that ID is still the same process); there is nothing to disable. Any failure puts back what the run
had changed, and only that: the files, the gateway service exactly as it was, and the old unit with the
same enablement it had (`enabled`, `enabled-runtime`, `static` or `disabled`). The old backend is started
again only once the gateway no longer listens on its address; otherwise the run stops with manual steps
(exit 5) rather than run two backends side by side. A run that was interrupted (killed, or the machine
went down) is rolled back by the next `--apply` or `--restore` before anything else; it never continues
forward. `--restore` also removes the drop-in.

Nothing is changed (exit 3) while another old backend for this home is running, enabled or (on macOS)
loaded (also when `--address` picks one of them), when the old unit's enablement could not be put back
exactly (for example a `linked` unit), when a hand-started backend's start time cannot be read, when
`config.yaml` or `.env` is a symbolic link (replace it with a copy first), when `backend_migration/` or
`backend_migration.json` is a symbolic link (also for `--restore` and the rollback of an unfinished run: the
backups would land outside the home; put a real folder or file in its place), when the gateway's unit or
LaunchAgent of the same name belongs to another Hermes home, when a legacy `hermes.service` cannot be
replaced (a system-wide one, or one that serves another home or whose home cannot be read: remove it from the
home it serves first), when a config backend other than the file one is selected
(`HERMES_CONFIG_BACKEND`, for example `remote`: the backups and the undo cover `config.yaml` only; `--apply
--detach` checks it before it starts the background run), when the
old backend requires sign-in but its `/api/auth/providers` list cannot be read (the check after the move compares
it), when an administrator's managed config (`HERMES_MANAGED_DIR` or `/etc/hermes`) sets a `webapp.*` key
that would keep the gateway's Webapp off or elsewhere after the move (the gateway applies it last), when a
hand-started backend was launched by a relative path, a relative Python script or `python -m` and its working
directory cannot be read (the installed launcher's `python -c` bootstrap is not a script), when a hand-started
backend's working directory no longer exists or cannot be entered (it is started again there), when the old unit's `hermes-migrated.conf` drop-in (or, on macOS, the plist's
`.disabled` name) already exists, when the command runs inside
the gateway's own service (also for the rollback of an unfinished run), or when `backend_migration.json`
exists but cannot be read or holds a state the engine does not know (move it aside after checking the home by
hand; the backups are in `backend_migration/`). While a migration is `done`, `--apply` reports nothing to migrate and never
replaces its backups; `--restore` undoes it. `--restore` refuses (exit 3, the gateway keeps serving) when
`config.yaml` or `.env` changed after the migration wrote it or a backup cannot be read, since putting the backups
back would lose those edits; it checks again after you confirm, and prints the steps to restore by hand. The apply writes
`config.yaml` and `.env` only over the exact bytes it backed up: a file edited in between (the Webapp build can run
then) stops the move with the edit kept (exit 3 when nothing was written yet, otherwise the `.env` it wrote is put
back, exit 4). A rollback, `--restore` or the rollback of an interrupted run writes a file back only if it still
holds the exact bytes the migration wrote, checked right before the write: one edited since (or whose backup is gone) is left as it is with your edits, the old backend stays down and the
run ends with manual steps (exit 5). The manual steps (also in `--status`) are per file: a file that was put back is
listed as done, a file kept for its edits is never copied over or removed (the step names its backup and says to
merge the lines you need by hand before starting the old backend), and a missing backup is never copied. When the rollback cannot prove the gateway is off the old
address, the old backend stays down and the run ends with manual steps (exit 5). A run that ends
incomplete before it reached the old backend's stop says the old backend was not stopped, and its steps do
not enable, start or bootstrap the old backend. A `--detach` run never
starts a backend you started by hand again (its transient unit would stop it when the run ends): `--restore
--detach` refuses before it starts a background run (exit 3, under systemd), and a background rollback leaves it down (exit 5) and prints the
`--restore` command to run from a terminal, which starts it again as it ran.
On macOS the old backend's LaunchAgent is booted out, disabled (`launchctl disable gui/UID/LABEL`) and its plist
renamed to `.disabled`, so neither the next login nor a later `launchctl bootstrap` starts it; `--restore` and a
rollback undo all three.
After a migration, `hermes update` leaves the stopped old backend stopped, and a second `--apply` says
there is nothing to migrate.

#### Moving it during `hermes update` [#moving-it-during-hermes-update]

When an update finishes on the new code and it met an old `hermes dashboard` / `hermes serve` backend, it runs
the same dry run (`--apply --dry-run --json`) for that profile, and for each other profile whose backend it met,
after it has folded per-profile gateways into one (so each plan sees the gateways the fold left). If a plan has
no blocker and nothing that must be moved by hand, the update starts the move itself (`--apply --yes --detach`,
never `--force-interrupt`) and prints the result: the address now served by the gateway's Webapp, how to open or
sign in (a local-only address with no sign-in opens through `hermes webapp`, a one-use link; a signed-in address
prompts each browser to sign in again), and the `--restore` command that undoes it. The move runs in the background, outside
the updater's process group and service unit, so an update started by Hermes Desktop or the gateway's `/update`
moves it too. On Linux, when the dashboard runs as a systemd service, an update started with its **Update now**
button runs inside that service, and the update's restart of the service can end it before this step; a later
`hermes update` from a terminal that reaches this step, or `hermes gateway migrate --backends --apply`, then
carries out the move. The whole step waits at most 6 minutes; a move still running then keeps running, the
update says so and `--status` follows it. When a status read shows that this move's background process is gone
before the move finished, the update stops waiting, says so and prints the `--apply` command, which rolls the
interrupted move back (it does not finish it).

The update tells which profile a backend belongs to from the home recorded for its process, not from the
profile a dashboard was opened with. When it cannot tell (the process is gone and no single restarted process
has taken its address and port), the profile the backend was only labeled with, the updating profile included,
is planned and named, but not moved.

Otherwise it prints its notice, the reason, and the command to run:

- a chat turn is running on the old backend, or its activity cannot be read;
- anything else the dry run lists as a blocker (another profile's backend served by the default gateway after
  the fold, for example), or a backend moved by hand (exit 6: Docker, Nix, a system unit, Windows, a host
  without a user service manager);
- an earlier move of this profile was rolled back, failed, or was undone with `--restore`, or its
  `backend_migration.json` cannot be read: the update does not try again by itself;
- the update did not finish (a gateway restart or another follow-up is owed), the dry run did not finish in
  time, or the move could not be started: the printed `--apply` command moves it now, and a later update that
  reaches this step tries again (one that has no new code and skips its restart ends before it);
- the start was launched but did not answer in time, or nothing confirmed how the move ended: the outcome is
  not known yet, and the update prints the `--status` command instead;
- `gateway.auto_old_backend_migration` is `false` in the default profile's config (`hermes -p default config set
  gateway.auto_old_backend_migration false`). Only the automatic path reads it; `--apply` proceeds.

On an agent that Hermes Cloud runs (the Portal sets `HERMES_HOSTING=nous_cloud`), `hermes update` does none of
this: it leaves the dashboard as it is and prints nothing about it, because the Portal uses that dashboard.

Each profile's outcome is kept in `logs/backend-migration-update.json` in its home. The update itself never
fails because of this step. A move it started runs to its end (it is never stopped half-way); if it fails it
is rolled back like any other run, and `--status` shows it.

The plan's "The move also" list (JSON `takes_over`) names what the move stops or replaces besides the old
backend:

- **A legacy `hermes.service`** (a user unit from a pre-rename install that serves this home) is replaced by
  the gateway service. Its own `Environment=` and `EnvironmentFile=` lines are kept in a mode-600
  `hermes-gateway.service.d/hermes-legacy-environment.conf` drop-in (without the ones the gateway unit sets
  itself: `HOME`, `PATH`, `HERMES_HOME`, ...), and a private copy of its unit file is kept in
  `backend_migration/`. Bot tokens and pairings live in the home, so no messaging platform signs in again. A
  rollback or `--restore` removes the drop-in and puts the unit back, enabled and running as it was.
- **A gateway of this home running outside its service** is stopped right after the old backend, and the
  gateway service takes over its chats and bots. One that was started to end itself when idle (the gateway a
  dashboard or `hermes serve` starts for its own chats, or a chat window's) and has nothing running (no chat,
  cron job or background work; the gateway is asked, not its state file) needs no consent: stopping it
  interrupts nobody, and an open chat window reconnects to the gateway service. One with a chat or other work
  running, one whose activity cannot be read, and one started by hand need consent like a running turn:
  without `--force-interrupt` it blocks (exit 3), and one that starts, or work that starts on an idle one,
  after the check holds the old backend's stop (exit 4, nothing stopped). Work that starts while the old
  backend is being stopped keeps its gateway: the move is rolled back.

The dashboard's **Move** button is not held by what consent clears (running turns, unreadable turn
activity, a gateway outside its service that is not idle): its confirmation lists what is stopped, and confirming sends the
move with `--force-interrupt`. Every other blocker still holds the button.

Options: `--address HOST:PORT` (pick one backend when several serve this home), `--keep-webapp-address`
(retire the old backend but keep an already enabled Webapp where it is), `--force-interrupt` (proceed
although a turn is running on the old backend, its turn activity cannot be read, or a gateway of this home runs
outside its service, which is then stopped; without it each
blocks with exit 3, and a forced move past unreadable activity says so before it starts; a turn that starts,
or activity that becomes unreadable, after that check and before the old backend is stopped rolls the move back
with exit 4, the old backend never stopped; so does an old backend whose process changed since the check, for
example a unit restarted or started meanwhile: run the command again), `--detach` (with
`--apply` or `--restore`: run in the background, outside the caller's systemd unit; a background run that
refuses to start is reported by `--status` as `failed` with the reason; where the move is manual steps
only, such as Windows or a system unit, `--apply --detach` starts nothing and prints them with exit 6; exit 7, JSON `"outcome":
"unconfirmed"`, when it was started but did not confirm in time), `--expect TOKEN` (change nothing, exit 8
with JSON `"plan_changed": true`, unless the backend found now is the one whose `expect_token` the
`--dry-run --json` plan printed; a unit restarting keeps its token, a hand-started process replaced on the
same port does not), `--json`. Commands the engine prints
name this agent (`hermes -p NAME ...`). `--status --json`
includes `manual_steps` when a rollback was incomplete. Only one run (apply, restore, or the rollback of an
interrupted run) can change a home at a time: a second one started meanwhile exits 3 with "already
running" and changes nothing (the dashboard's buttons answer 409); `--status` and `--dry-run` never wait for it.

Exit codes: 0 done or nothing to do, 2 invalid invocation, 3 blocked (nothing changed), 4 failed and
rolled back, 5 rollback incomplete (numbered manual steps printed), 6 this kind of backend cannot be
migrated automatically (Nix, s6/containers, a systemd system unit, Windows; the steps are printed one
command per line, and for a system unit only one of them, `sudo systemctl disable --now UNIT`, needs
root). On Windows the report names the Task Scheduler task or Startup-folder entry that starts the old
backend, and the steps end and disable that task (`schtasks /End`, `schtasks /Change ... /DISABLE`) or set
the entry aside before `hermes gateway install`; they run as typed in PowerShell or Command Prompt. Every
browser signs in once more afterwards.

The dashboard's **System** page offers the same move as a **Move to a single Hermes** card. The card
appears only when an older server serves the home of the agent the dashboard manages, or when the
last run needs reporting (rolled back, failed or still running); otherwise the page looks as before. It
says what was found and what the move changes, shows the blockers in plain words, and asks for a
confirmation before it starts `hermes -p PROFILE gateway migrate --backends --apply --yes --detach` for
that agent. The move is bound to the backend and address you confirmed: if the server now finds a
different one, nothing starts, and the card shows what it found and asks you to confirm again. **Move
anyway** appears only when the sole blockers are running replies, which the move then interrupts. While
the move runs, the card follows `--status` across the switch. When the dashboard that served the page
stops, the same address answers from the gateway and asks you to sign in again (on a loopback address
with no sign-in it opens only through `hermes webapp`, and the card names that command instead). Before
you confirm, the card and its confirmation say that the address will serve the Webapp instead of this
dashboard's pages, and give the `--restore` command that undoes a finished move. A second click, or a
move started from another window, follows the run already going instead of starting another. When
nothing confirms that the move started (the start request gets no answer, or the background run does
not report in time), the card says the outcome is not known and gives the
`hermes -p PROFILE gateway migrate --backends --status` command. It reports that the move did not start
only when the run recorded why. After a finished move it gives the `--restore` command for undoing it,
and for a run whose process died part-way it gives the same command as the way back. Every command the
card shows names the agent. The card asks the server for the plan once per page load. The server
answers repeated loads for five minutes from one scan of this machine's processes and units, and
starting a move or an undo always scans again.

The card uses four routes, which other clients (Hermes Desktop's Web Access banner) use too:
`GET /api/gateway/migrate/backends/plan`, `POST .../apply`, `POST .../restore` and `GET .../status`.
Each takes `?profile=NAME` and acts on that agent's home, or on the server's own home without it. A
agent this server does not have gets a 404 with `"error": "unknown_profile"` and never falls back to
another home. They need the same sign-in as the dashboard's other routes, and `apply` and `restore`
count as writes. `apply` and `restore` answer 200 when the background run confirmed it holds the home's
run lock, and 202 with `"confirmed": false` when nothing confirmed it either way. A run already going or
unfinished, a home already migrated, and a run that could not be started outside this server
(`not_started`) get a 409, and so does an `apply` whose `expect` (the plan's opaque `expect_token`) no longer
matches the server's fresh plan (`plan_changed`, with that plan); the background run gets the same token
as `--expect` and checks it again before it changes anything. A `running` status also says whether the run's process is still
`alive`. Commands in the answers name the agent, spelled as the CLI prints them (an agent outside
the standard root keeps its `HERMES_HOME=…` pin; plan and status carry the status and restore commands
as `commands`), and no answer carries a URL's user name or password.

Where the command exits 6, the move is done by hand: [Docker and Compose](../docker.md#moving-a-dashboard-backend-to-the-gateway),
[Nix](../../getting-started/nix-setup.md#moving-the-backend-to-the-gateway),
[Windows](../windows-native.md#moving-a-dashboard-backend-to-the-gateway). There `--apply --detach` starts nothing
either: it prints the same steps and exits 6. When the command exits 3 instead, something blocks the move and it
prints no steps: fix what it names and run it again. After an update, `hermes update` names an old backend that
still serves this agent and points at the dry run; on these hosts it moves nothing itself. A backend still running a Hermes
older than v2026.7.30 has no `/api/health`, so the dry run stops and says to restart that backend with the updated
hermes first, then run the dry run again.

#### What clients notice after the move [#after-the-move]

The address stays the same, and so do the sign-in providers, but clients notice these changes, whether the move ran automatically or by hand:

- **An address that asks for sign-in: one more sign-in per browser and app.** On a wildcard address, one IP address
  or a public URL, the gateway's sign-in cookies are not the old backend's, so each browser and each app connected
  there signs in once more, with the same username and password or provider.
- **A loopback address: open the Webapp with `hermes webapp`.** On loopback the old dashboard put a session token in
  every page it served, with no sign-in. The private loopback Webapp does not: `hermes webapp` hands the browser a
  one-use link that carries its credential, and reloading or typing the address does not create one. A script or
  tool that read the token from the page has no credential any more.
- **A Webapp on one IP address also listens on loopback.** When the old backend listened on one specific IP address,
  the gateway serves that address and also loopback (`127.0.0.1`, or `::1` for an IPv6 address) on the same port,
  because the CLI, the TUI and Desktop on this machine attach only over loopback. That port must therefore be free on
  loopback too. Loopback is reachable only from this machine, so nothing is exposed further.
- **A dashboard tab left open through the move: reload it.** The tab still runs the old dashboard's page, and its
  next new chat shows an error. Reload the page: it opens the gateway's Webapp (then sign in, or on loopback open it
  with `hermes webapp` as above).

## `/reload` Slash Command

The dashboard PR also adds a `/reload` slash command to the interactive CLI. After changing API keys via the web dashboard (or by editing `.env` directly), use `/reload` in an active CLI session to pick up the changes without restarting:

```
You → /reload
  Reloaded .env (3 var(s) updated)
```

This re-reads `~/.hermes/.env` into the running process's environment. Useful when you've added a new provider key via the dashboard and want to use it immediately.

## REST API

The web dashboard exposes a REST API that the frontend consumes. You can also call these endpoints directly for automation:

:::tip[Agent-scoped endpoints]
The management endpoint families — `/api/config`, `/api/env`, `/api/skills`,
`/api/tools/toolsets`, `/api/mcp`,
`/api/model/{info,options,auxiliary,set,recommended-default}`,
`/api/cron/{delivery-targets,blueprints}`, `/api/audio/voice-config`,
`/api/ops/debug-share`, `/api/learning/{graph,node}`, and `/api/dashboard/plugins/hub` —
accept an optional `?profile=<name>` query parameter (or `"profile"` in the
JSON body for writes) that scopes the read/write to that agent's
`HERMES_HOME`. Omitted = the dashboard's own agent. Unknown agent names
return `404`. The `/api/pty` WebSocket accepts the same parameter to spawn
a chat under the selected agent.
:::

### GET /api/status

Returns agent version, gateway status, platform states, and active session count.

The response also carries two advisory resource blocks (they never affect the
`components`/`overall` health verdict):

- **`memory`** — distilled from the gateway's 30-second heartbeat and the
  lifecycle ledger. Fields: `pressure` (`ok` / `elevated` / `critical` /
  `unknown`), `gateway_rss_mb`, `system_total_mb`, `system_available_mb`,
  `swap_used_mb`, `sampled_at`, `boot_id`, `last_boot_unclean`,
  `last_boot_suspected_oom`, `last_boot_oom_kill` (`null`, `cgroup` or
  `host`: the gateway died uncleanly and, between its last heartbeat and this
  boot, the kernel OOM-killed a process in the gateway's cgroup (`cgroup`) /
  somewhere on the host (`host`); the counter does not say which process, and
  `host` also counts any other process on the machine. A systemd unit or
  container restart recreates the cgroup, so after one this is usually
  `host`; `cgroup` applies only when the gateway restarts inside a surviving
  cgroup. Compared only when the last heartbeat is at most 15 minutes old;
  Linux only), `last_boot_watchdog_exit` (the previous gateway
  life was ended by a watchdog: either the event-loop liveness watchdog or the
  shutdown watchdog), `last_boot_memory_starved` (that watchdog kill happened
  while host memory pressure was `critical`). Pressure is `elevated` below 128 MiB (or 15%) of
  available system memory and `critical` below 64 MiB (or 5%) — the same
  levels at which a subsequent unclean exit would be flagged as a suspected
  OOM kill. Heartbeats older than 150 seconds (or future-dated) keep their
  numbers but degrade `pressure` to `unknown`, so a dead gateway's last
  sample can't masquerade as a live reading.
- **`disk`** — a live `shutil.disk_usage()` sample of the volume holding
  `~/.hermes`. Fields: `pressure`, `free_mb`, `total_mb`, `used_percent`,
  `sampled_at`. Pressure is `elevated` below 512 MB free (or ≥85% used with
  under 4 GB headroom) and `critical` below 256 MB free (or ≥95% used with
  under 1 GB headroom).

Both collectors are fail-safe: any sampling error degrades the block to
`{"pressure": "unknown"}` instead of failing the status endpoint. The numbers
are coarse (whole MB, whole-percent) since `/api/status` is public.

### GET /api/chat/workspaces

Directories a fresh Chat-tab session may start in: the agent's projects (with folders) and discovered git repositories (`root`, `label`, `sessions`, `last_active`), plus `default_cwd` (where a chat lands when nothing is picked) and `home`. `?scan=1` rescans `desktop.repo_scan_roots` on the host first. Pair with `/api/pty?cwd=<path>`, which fails closed on a missing directory.

### GET /api/sessions

Returns the 20 most recent sessions with metadata (model, token counts, timestamps, preview).

### GET /api/config

Returns the current `config.yaml` contents as JSON.

### GET /api/config/defaults

Returns the default configuration values.

### GET /api/config/schema

Returns a schema describing every config field — type, description, category, and select options where applicable. The frontend uses this to render the correct input widget for each field.

### PUT /api/config

Saves a new configuration. Body: `{"config": {...}}`. The body is deep-merged over the saved file, so a key it leaves out is kept; to remove one, add `"unset"` with its key path, e.g. `{"config": {}, "unset": [["personalities", "poet"]]}`. Only one entry of `personalities` or `agent.personalities` can be unset; any other path refuses the whole request (422). Unset paths are removed before the merge, so unsetting an entry and sending it in `config` replaces it. A key path segment matches a YAML key by its text (`"42"` matches an unquoted `42:`). `GET /api/status` lists those blocks as `config_unset` (empty on a package-managed install); a backend without that field cannot remove keys. On a package-managed install (NixOS) every save is refused with 409, as Hermes does not write that `config.yaml`.

### GET /api/env

Returns all known environment variables with their set/unset status, redacted values, descriptions, and categories.

### PUT /api/env

Sets an environment variable. Body: `{"key": "VAR_NAME", "value": "secret"}`.

### DELETE /api/env

Removes an environment variable. Body: `{"key": "VAR_NAME"}`.

### GET /api/sessions/\{session_id\}

Returns metadata for a single session.

### GET /api/sessions/\{session_id\}/messages

Returns a bounded page of message history, including tool calls and timestamps. By default it returns the latest 500 messages in chronological order. Use `limit` (maximum 500), `offset`, and `order=oldest|latest` for explicit pagination.

### GET /api/sessions/search

Full-text search across message content. Query parameter: `q`. Returns matching session IDs with highlighted snippets.

### GET /api/profiles/sessions

The paged session list across agents (or one, with `profile=<name>`), with the same `limit`, `offset`, `archived`, `order`, `min_messages` and source filters as `/api/sessions`. Four filters narrow the rows on the server, so a client pages the matches instead of reading every page: `search` (case-insensitive text in the title, the first-message preview or the id), `active_before` (epoch seconds: rows last active before it), `max_messages` and `exclude_pinned` (drops a row whose delete would remove any pinned session: its own, an earlier or sibling segment of the conversation, or a delegate child). While one is set, `total` counts the matches, and the answer echoes the applied `search` back as `search`.

### DELETE /api/sessions/\{session_id\}

Deletes a session and its message history. The request must carry the mutation identity
the client read from `GET /api/sessions/{id}/mutation-snapshot` (`request_id`,
`expected_revision`, and `expected_generation`); a partial identity is answered `409
mutation_identity_required`, and a request with none of it (Desktop 0.22.2 and older) `409
client_upgrade_required` — the backend never applies an edit without the revision fence. The delete is executed by the agent's gateway, so a
session with a running or queued turn is refused with `409 session_busy` and one whose
last turn was lost across a gateway restart with `409 unknown_execution` — nothing is
removed in either case. With `keep_pinned=true` (Desktop's History clean-up sends it) the delete
is also refused with `409 session_pinned` when any session it would remove is pinned, checked in
the delete's own transaction. Deleting a session that has executed turns leaves small
terminal-receipt tombstones in the `state_meta` table (admission and worker identities
with the user text and history stripped); they let an exact retry of the same delete —
or of an API run that targeted the deleted session — return the same answer instead of
recreating the session, and stop the deleted ID from being re-imported. They are kept
indefinitely (a few hundred bytes per executed turn).

### Bulk maintenance while a gateway owns the store

A pinned session is kept by every sweep: **Delete empty** and prune skip it (and the
continuations of a pinned chat), as the idle auto-archive does; bulk delete removes exactly the
ids it names.

`POST /api/sessions/bulk-delete`, `DELETE /api/sessions/empty`, `POST /api/sessions/prune`
(non-dry-run) and `POST /api/sessions/owner-backfill` rewrite many rows at once and
bypass the per-session revision fence, so they are **offline maintenance**: they take the
agent's exclusive `gateway.lock`. While that agent's gateway is running they return
`409` with `Exclusive maintenance refused: Gateway runtime already owns profile <home>.
Drain and stop the gateway, then retry.` and change nothing. Stop the gateway
(`hermes gateway stop`), run the maintenance call, then start it again. `dry_run` prune
and every read endpoint keep working against a live gateway. The Desktop's one-shot legacy
owner backfill treats this `409` as the steady state of an attached gateway (like a backend
without the route) and does not retry it on every sidebar refresh.

### GET /api/logs

Returns log lines. Query parameters: `file` (agent/errors/gateway), `lines` (count), `level`, `component`.

### GET /api/analytics/usage

Returns token usage, cost, and session analytics. Query parameter: `days` (default 30). Response includes daily breakdowns and per-model aggregates.

### GET /api/cron/jobs

Returns all configured cron jobs with their state, schedule, and run history.

### POST /api/cron/jobs

Creates a new cron job. Body: `{"prompt": "...", "schedule": "0 9 * * *", "name": "...", "deliver": "local"}`.

### POST /api/cron/jobs/\{job_id\}/pause

Pauses a cron job.

### POST /api/cron/jobs/\{job_id\}/resume

Resumes a paused cron job.

### POST /api/cron/jobs/\{job_id\}/trigger

Immediately triggers a cron job outside its schedule.

### DELETE /api/cron/jobs/\{job_id\}

Deletes a cron job.

### GET /api/skills

Returns all skills with their name, description, category, and enabled status.

### PUT /api/skills/toggle

Enables or disables a skill. Body: `{"name": "skill-name", "enabled": true}`.

### GET /api/tools/toolsets

Returns all toolsets with their label, description, tools list, and active/configured status.

### Admin endpoints

These power the MCP, Channels, Webhooks, Pairing, and System pages. All sit behind the
same auth gate as the rest of `/api/`.

| Method & path | Purpose |
|---------------|---------|
| `GET /api/mcp/servers` | List configured MCP servers (env values redacted) |
| `POST /api/mcp/servers` | Add a server. Body: `{name, url?, command?, args?, env?, auth?}` |
| `POST /api/mcp/servers/{name}/test` | Connect, list tools, disconnect |
| `PUT /api/mcp/servers/{name}/enabled` | Enable / disable a server |
| `DELETE /api/mcp/servers/{name}` | Remove a server |
| `GET /api/mcp/catalog` | Removed catalog; kept for older clients, always `{entries: [], diagnostics: []}` |
| `POST /api/mcp/catalog/install` | Removed catalog; answers 410 pointing at `hermes mcp add` |
| `GET /api/messaging/platforms` | List every messaging channel with status + per-platform setup fields |
| `PUT /api/messaging/platforms/{id}` | Configure a channel. Body: `{enabled?, env?, clear_env?}` (env writes to `.env`, enabled to `config.yaml`) |
| `POST /api/messaging/platforms/{id}/test` | Report whether a channel is configured, enabled, and connected |
| `GET /api/pairing` | List pending + approved messaging users |
| `POST /api/pairing/approve` | Approve a code. Body: `{platform, code}` |
| `POST /api/pairing/revoke` | Revoke a user. Body: `{platform, user_id}` |
| `POST /api/pairing/clear-pending` | Drop all pending codes |
| `GET /api/webhooks` | List subscriptions + platform-enabled status |
| `POST /api/webhooks` | Create a subscription (returns one-time secret) |
| `DELETE /api/webhooks/{name}` | Remove a subscription |
| `GET /api/credentials/pool` | List pooled rotation keys (redacted) |
| `POST /api/credentials/pool` | Add a key. Body: `{provider, api_key, label?}` |
| `DELETE /api/credentials/pool/{provider}/{index}` | Remove a key (1-based index) |
| `GET /api/memory` | Active provider + available providers + built-in file sizes |
| `PUT /api/memory/provider` | Select a provider (empty = built-in only) |
| `POST /api/memory/reset` | Reset built-in memory. Body: `{target: all\|memory\|user}` |
| `POST /api/gateway/start` · `/stop` · `/restart` | Gateway lifecycle (backgrounded) |
| `POST /api/ops/doctor` · `/security-audit` · `/backup` · `/import` | Diagnostics & maintenance (backgrounded; tail via `/api/actions/{name}/status`) |
| `GET /api/ops/hooks` | Configured shell hooks + allowlist status |
| `GET /api/ops/checkpoints` · `POST .../prune` | Inspect / prune the `/rollback` store |
| `POST /api/ops/hooks` · `DELETE /api/ops/hooks` | Create / remove a shell hook (consent-gated) |
| `GET /api/system/stats` | Host stats — OS, CPU, memory, disk, uptime |
| `GET /api/hermes/update/check` | Report update availability (commits behind, install method) without applying. For git installs that are behind, also returns a `commits` list (`sha`, `summary`, `author`, `at`) of what's changed. `?force=1` busts the 24h cache (the check goes through the GitHub API, never `git fetch`) |
| `GET /api/curator` · `PUT .../paused` · `POST .../run` | Skill-curator status + pause/resume + run |
| `GET /api/portal` | Nous Portal auth + Tool Gateway routing (read-only) |
| `GET /api/cloud/machines` · `POST /api/cloud/machines/refresh` | Hermes Cloud machines of this Hermes's own Nous sign-in (the default agent's: the Nous sign-in is global, so every `/api/cloud/*` route reads it whichever agent the request names): `{portalBaseUrl, canDisconnect: true, accounts: [{account: {id, userId, label, org, canCreate, canConnect, source: install}, machines: [{id, name, status, dashboardUrl, dashboardGatewayState, isSleeping, asleep, health, accountId, connectionId, missing, disconnected, self}], state, error, listedAt}], self: {machineId}}`. The GET reads cached listings and re-lists any older than 60 s in the background; refresh (body `{accountId?}`) re-lists first, joining a re-list already running for the account. A Nous sign-in completed on this gateway lists on its own. The Webapp reaches a saved machine through this gateway's relay for every request (a sleeping one wakes on it); a read marked `X-Hermes-Background: 1` (the Webapp's roster poll) answers `409 {error: "machine_asleep"}` instead of waking it. The header means nothing to this gateway's own routes. Each successful listing saves connectable machines as `cloud` connections (a hand-saved row at the same address is adopted: it keeps its kind and label and gains the machine link; the machine this gateway is, `self`, never; machines listed in `disconnectedCloudMachines` are skipped until reconnected or signed out) |
| `GET /api/cloud/agents` | Hermes Cloud machines of this Hermes's own Nous sign-in (`?account=`, when given, must name it, else `404 unknown_account`): `{agents, org, account}`, or `{needsOrgSelection, orgs}` (pick with `?org=`). Not signed in → `409 portal_signin_required` |
| `POST /api/cloud/agents/{id}/start` | Start one machine (`?account=`): `{agent}` with `lastError` / `statusChangedAt`, `200` running or `202` still starting. Portal refusals keep their status and code (`402` carries `minBalanceUsd`) |
| `POST /api/cloud/agents/{id}/connect` | Reconnect one previously disconnected machine without waking it (`?account=`): clears its `disconnectedCloudMachines` entry and re-saves its connection atomically (re-listing if cached state is cold, errored, or not yet connectable), returning the refreshed `/api/cloud/machines` snapshot (`404 agent_not_found` / `409 not_connectable` / `409 busy` keep suppression intact) |
| `POST /api/cloud/agents/{id}/token` | A machine pass from the account's sign-in (`?account=`; RFC 8693 exchange; `Cache-Control: no-store`), reused from the relay's pass cache until about 60 s before it expires, so repeat calls cost one portal exchange; body `{rejectedToken}` names a pass the machine just refused, which is re-minted instead of returned. Only for a machine the account's listing names (re-listed once when it does not) → else `404 invalid_target`; a re-list the portal fails is `502`, never `invalid_target`. A portal that does not allow it → `409 exchange_unsupported` |
| `POST /api/ops/prompt-size` · `/dump` · `/config-migrate` | Diagnostics (backgrounded) |
| `POST /api/ops/debug-share` | Upload the allowlisted debug summary (no log lines or message text) to a public paste and return the URL (synchronous). Body: `{consent: true, redact?, lines?}`; without `"consent": true` it returns `400` and uploads nothing |
| `PUT /api/webhooks/{name}/enabled` | Enable / disable a webhook route |
| `POST /api/skills/hub/install` · `/uninstall` · `/update` | Skills hub actions (backgrounded) |
| `GET /api/skills/hub/search` | Search the skill hub across all sources |
| `GET /api/sessions/stats` | Session-store statistics |
| `PATCH /api/sessions/{id}` | Rename / archive a session |
| `GET /api/sessions/{id}/export` | Export a session (metadata + messages) as JSON |
| `POST /api/sessions/prune` | Delete ended sessions older than N days |
| `PUT /api/cron/jobs/{id}` | Edit a cron job's prompt / schedule / name / deliver |

## Authentication (gated mode) [#authentication-gated-mode]

Authentication and remote sign-in setup now live on the dedicated **[Webapp Authentication](./webapp-auth.md)** page.

Use `hermes webapp` to configure and serve authenticated remote access — do not use `hermes dashboard` for auth setup:

- **Nous Portal OAuth (LAN / Tailscale or HTTPS reverse proxy / tunnel):** `hermes webapp register` — see [Webapp Authentication → Nous Research](./webapp-auth.md#nous-research).
- **Username and password (trusted LAN / VPN only):** `hermes webapp password` — see [Webapp Authentication → Username and password](./webapp-auth.md#username-password).
- **Self-hosted OIDC (Keycloak, Authentik, Okta, etc.):** see [Webapp Authentication → Self-hosted OIDC](./webapp-auth.md#self-hosted-oidc).
- **Deployment session token (`HERMES_DASHBOARD_SESSION_TOKEN`):** see [Webapp Authentication → Deployment session token](./webapp-auth.md#deployment-session-token).
- **Public URL (`webapp.public_url`), `dashboard.trusted_proxies`, custom `DashboardAuthProvider` plugins, bearer/drain auth, and `/api/peer` passes:** see [Webapp Authentication](./webapp-auth.md).

For connecting Hermes Desktop to a remote machine, see [Desktop → Connecting to a remote backend](../desktop.md#connecting-to-a-remote-backend) and [Webapp Authentication](./webapp-auth.md).
## CORS

The web server grants CORS, and accepts browser WebSocket upgrades, only for its own origin: a
loopback origin (`localhost`, `127.0.0.1`, `[::1]`) on the port the server is bound to. That is
`http://127.0.0.1:9119` for a default `hermes dashboard`, the `--port` you chose, or the ephemeral
port a Desktop backend binds. The packaged desktop app loads from `file://` and is not affected.

A backend spawned by a desktop dev build also trusts that build's own renderer (the loopback
`HERMES_DESKTOP_DEV_SERVER` it inherits, such as an [`hgui` slot](../../developer-guide/worktree-ui-dev.md#hgui--desktop-app-from-the-worktree)
on `5174+N`). No fixed dev-server port is trusted: pages served from any other local port, including
Vite apps on `5173` or `5174`, get no CORS headers and their WebSocket upgrades are refused, so they
cannot read the session token or open the terminal.

Reached through a port forward (`ssh -L 8000:localhost:9119`, `docker -p 8080:9119`), the
dashboard's own page still opens its WebSocket upgrades: an Origin that names exactly the host and
port the upgrade was sent to is that page.

A reverse proxy on another loopback port that rewrites `Host` to the backend's address (nginx on
`https://localhost:8443` in front of `127.0.0.1:9119`) needs its address in `dashboard.public_url`
(`webapp.public_url` for the Webapp). That exact origin (scheme, host and port) is then trusted
too; other loopback ports still are not. The same rules apply on a `0.0.0.0` or `::` bind: sign-in
cookies are `SameSite=Lax`, and browsers send them from a page on another port of the same host.

A desktop dev build passes the variable to the backends it starts over SSH, and replaces a backend
it started earlier for a different renderer URL. The sockets Desktop opens to a gateway on the same
machine are one-use, ticketed native dials that carry no Origin, so a dev build can use a local
gateway that is already running without restarting it, and it does not pass the variable to a
gateway it starts (that gateway outlives the dev session). Only a connection that presents the dev
renderer's Origin to a backend Desktop did not start (for example a remote backend you start
yourself and reach directly) needs that backend started with `HERMES_DESKTOP_DEV_SERVER` set to the
build's renderer URL.

## Development

If you're contributing to the web dashboard frontend:

```bash
# Terminal 1: start the backend API
hermes dashboard --no-open

# Terminal 2: start the Vite dev server with HMR
cd web/
pnpm install
pnpm run dev
```

The Vite dev server at `http://localhost:5173` proxies `/api` requests, WebSockets included, to the FastAPI backend at `http://127.0.0.1:9119` (set `HERMES_DASHBOARD_URL` to use another backend). It serves no session token in any page. Start the backend and `pnpm run dev` with the same `HERMES_DASHBOARD_SESSION_TOKEN`; the dev server prints a one-use sign-in link (valid for 60 seconds) to its terminal, which signs one tab in through its sessionStorage. It forwards WebSocket upgrades with their `Host` and `Origin` unchanged, so the page's Origin names the host and port it dialled and the backend admits it as same-origin without trusting port `5173`. This holds when `HERMES_DASHBOARD_URL` points at a port forward to the backend (for example `http://127.0.0.1:8000` through `ssh -L 8000:localhost:9119`). Vite's own CORS is turned off, so other local pages cannot read the dev server's responses either.

The frontend is built with React 19, TypeScript, Tailwind CSS v4, and shadcn/ui-style components. Production builds output to `hermes_cli/web_dist/` which the FastAPI server serves as a static SPA.

The build is CPU- and memory-intensive (Vite 8's Rust-native Rolldown bundler parallelizes across cores), so it is **resource-bounded by default**: the V8 heap is capped (`--max-old-space-size`, sized from the container's memory limit) and the native bundler's thread pool is limited to half the available cores (`RAYON_NUM_THREADS`), preventing the 200%+ CPU spikes and OOMs small VPS hosts otherwise hit during a build (#63338). Override with `HERMES_WEB_BUILD_MAX_OLD_SPACE_SIZE` / `HERMES_WEB_BUILD_THREADS`; set `HERMES_WEB_BUILD_LIGHT=1` to tighten the caps (1 thread, 1 GB heap) when the host cannot spare full CPU.

## Automatic Build on Update

When you run `hermes update`, the web frontend is automatically rebuilt with the Node and pnpm Hermes provisions. This keeps the dashboard in sync with code updates. If the update cannot provision them (for example with lazy installs disabled), it skips the frontend build and `hermes dashboard` will build it on first launch.

## Themes & plugins

The dashboard ships with eight built-in themes and can be extended with user-defined themes, plugin tabs, and backend API routes — all drop-in, no repo clone needed.

**Switch themes live** from the header bar — click the palette icon next to the language switcher. Selection persists to `config.yaml` under `dashboard.theme` and is restored on page load.

**Change the font independently** from the same picker — the **Font** section below the theme list overrides the UI font of whatever theme is active. The choice persists across theme switches (`config.yaml` → `dashboard.font`); pick **Theme default** to clear it and return to the active theme's own font.

Built-in themes:

| Theme | Character |
|-------|-----------|
| **Hermes Teal** (`default`) | Dark teal + cream, system fonts, comfortable spacing |
| **Hermes Teal (Large)** (`default-large`) | Same as default with 18px text and roomier spacing |
| **Nous Blue** (`nous-blue`) | Nous-branded blue accents with airy spacing |
| **Midnight** (`midnight`) | Deep blue-violet, Inter + JetBrains Mono |
| **Ember** (`ember`) | Warm crimson + bronze, Spectral serif + IBM Plex Mono |
| **Mono** (`mono`) | Grayscale, IBM Plex, compact |
| **Cyberpunk** (`cyberpunk`) | Neon green on black, Share Tech Mono |
| **Rosé** (`rose`) | Pink + ivory, Fraunces serif, spacious |

To build your own theme, add a plugin tab, inject into shell slots, or expose plugin-specific REST endpoints, see **[Extending the Dashboard](./extending-the-dashboard)** — the complete guide covers:

- Theme YAML schema — palette, typography, layout, assets, componentStyles, colorOverrides, customCSS
- Layout variants — `standard`, `cockpit`, `tiled`
- Plugin manifest, SDK, shell slots, page-scoped slots (inject widgets into built-in pages without overriding them), backend FastAPI routes
- A full combined theme-plus-plugin walkthrough (Strike Freedom cockpit demo)
- Discovery, reload, and troubleshooting
