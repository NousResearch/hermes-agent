---
sidebar_position: 1
title: "Messaging Gateway"
description: "Chat with Hermes from Telegram, Discord, Slack, WhatsApp, Signal, SMS, Email, Home Assistant, Mattermost, Matrix, DingTalk, Yuanbao, Microsoft Teams, LINE, Raft, Webhooks, or any OpenAI-compatible frontend via the API server — architecture and setup overview"
---

# Messaging Gateway

Chat with Hermes from Telegram, Discord, Slack, WhatsApp, Signal, SMS, Email, Home Assistant, Mattermost, Matrix, DingTalk, Feishu/Lark, WeCom, Weixin, BlueBubbles (iMessage), QQ, Yuanbao, Microsoft Teams, LINE, ntfy, or your browser. The gateway is a single background process that connects to all your configured platforms, handles sessions, runs cron jobs, and delivers voice messages.

For the full voice feature set — including CLI microphone mode, spoken replies in messaging, and Discord voice-channel conversations — see [Voice Mode](../features/voice-mode.md) and [Use Voice Mode with Hermes](../../guides/use-voice-mode-with-hermes.md).

:::tip
Bots need both a model provider and tool providers (TTS, web). A [Nous Portal](../../integrations/nous-portal.md) subscription bundles all of them.
:::

:::note[Connecting Hermes Desktop]
Locally, Hermes Desktop starts or joins this agent's gateway (`hermes gateway ensure`), the same one your messaging channels use. A **Remote gateway** connection is different: it expects the URL of a `hermes serve` backend you run yourself on the other machine, not a messaging-platform setting. See [Connecting to a remote backend](../desktop.md#connecting-to-a-remote-backend). Desktop still shows the messaging status of the selected agent, as described below.
:::

## Messaging status in Desktop and the dashboard

Messaging status belongs to the selected agent on the selected machine. Credentials
saved by `hermes gateway setup` can enable a credential-based platform without a
`platforms` entry in `config.yaml`; an explicit `platforms.<name>.enabled: false`
still disables it. A different agent never inherits the server process's credentials.
Platforms without required credential fields are not enabled merely because that list
is empty.

Naming the server's own agent explicitly (for example `profile=default` on a
default-agent server) gives the same status as an unscoped request. **Saved** means
credentials are stored, not that the messaging gateway is running or the platform is
connected. An enabled platform can correctly show **Messaging gateway stopped**.

## Platform Comparison

| Platform | Voice | Images | Files | Threads | Reactions | Typing | Streaming |
|----------|:-----:|:------:|:-----:|:-------:|:---------:|:------:|:---------:|
| Telegram | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Discord | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Slack | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Google Chat | — | ✅ | ✅ | ✅ | — | ✅ | ✅ |
| WhatsApp | — | ✅ | ✅ | — | — | ✅ | ✅ |
| WhatsApp Cloud API | ✅ | ✅ | ✅ | — | — | ✅ | — |
| Signal | — | ✅ | ✅ | — | — | ✅ | — |
| SMS (Labs plugin) | — | — | — | — | — | — | — |
| Email | — | ✅ | ✅ | ✅ | — | — | — |
| Home Assistant (plugin) | — | — | — | — | — | — | — |
| Mattermost | ✅ | ✅ | ✅ | ✅ | — | ✅ | ✅ |
| Matrix | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| DingTalk (Labs plugin) | — | ✅ | ✅ | — | ✅ | — | ✅ |
| Feishu/Lark (plugin) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| WeCom (Labs plugin) | ✅ | ✅ | ✅ | — | — | — | — |
| WeCom Callback (Labs plugin) | — | — | — | — | — | — | — |
| Weixin (plugin) | ✅ | ✅ | ✅ | — | — | ✅ | — |
| BlueBubbles | — | ✅ | ✅ | — | ✅ | ✅ | — |
| Photon (iMessage) | ✅ | ✅ | ✅ | — | ✅ | ✅ | — |
| QQ (plugin) | ✅ | ✅ | ✅ | — | — | ✅ | — |
| Yuanbao (Labs plugin) | ✅ | ✅ | ✅ | — | — | ✅ | ✅ |
| Microsoft Teams | — | ✅ | — | ✅ | — | ✅ | — |
| LINE | — | ✅ | ✅ | — | — | ✅ | — |
| ntfy | — | — | — | — | — | — | — |
| Raft (Labs plugin) | — | — | — | — | — | — | — |
| IRC (Labs plugin) | — | — | — | — | — | — | — |
| Buzz | — | ✅ | — | ✅ | — | — | — |
| SimpleX (Labs plugin) | ✅ | ✅ | ✅ | — | — | ✅ | — |
| A2A (agent-to-agent) | — | — | — | — | — | — | — |

**Voice** = TTS audio replies and/or voice message transcription. **Images** = send/receive images. **Files** = send/receive file attachments. **Threads** = threaded conversations. **Reactions** = emoji reactions on messages. **Typing** = typing indicator while processing. **Streaming** = progressive message updates via editing.

:::note[Hermes Relay]
[Hermes Relay](./relay.md) (experimental) is not a chat platform itself — it is a connector system that fronts platforms like Discord, Telegram, Slack, and WhatsApp through an external connector that owns the platform credentials. Capabilities (media, native approval/clarify prompts, reactions, threads, typing, streaming) are negotiated per connector at handshake rather than fixed in the table above.
:::

## Architecture

```mermaid
flowchart TB
    subgraph Gateway["Hermes Gateway"]
        subgraph Adapters["Platform adapters"]
            tg[Telegram]
            dc[Discord]
            wa[WhatsApp]
            sl[Slack]
            gc[Google Chat]
            sig[Signal]
            sms["SMS (plugin)"]
            em[Email]
            ha[Home Assistant]
            mm[Mattermost]
            mx[Matrix]
            dt["DingTalk (plugin)"]
    fs["Feishu/Lark (plugin)"]
    wc[WeCom]
    wcb[WeCom Callback]
    wx["Weixin (plugin)"]
    bb[BlueBubbles]
    qq["QQ (plugin)"]
    yb["Yuanbao (plugin)"]
    ms[Microsoft Teams]
    api["API Server<br/>(OpenAI-compatible)"]
    wh[Webhooks]
        end

        store["Session store<br/>per chat"]
        agent["AIAgent<br/>run_agent.py"]
        cron["Cron scheduler<br/>ticks every 60s"]
    end

    tg --> store
    dc --> store
    wa --> store
    sl --> store
    gc --> store
    sig --> store
    sms --> store
    em --> store
    ha --> store
    mm --> store
    mx --> store
    dt --> store
    fs --> store
    wc --> store
    wcb --> store
    wx --> store
    bb --> store
    qq --> store
    yb --> store
    ms --> store
    api --> store
    wh --> store
    store --> agent
    cron --> store
```

Each platform adapter receives messages, routes them through a per-chat session store, and dispatches them to the AIAgent for processing. The gateway also runs the cron scheduler, ticking every 60 seconds to execute any due jobs.

## Intentional Silence Tokens

For group chats, hooks, and automation flows, Hermes supports explicit silence tokens. If the agent's final response is exactly one supported token, the gateway suppresses outbound delivery and sends nothing to the chat.

Supported tokens:

- `[SILENT]`
- `SILENT`
- `NO_REPLY`
- `NO REPLY`
- `[静默]` / `静默` and `[沉默]` / `沉默` — the Chinese renderings a model produces when it translates the sentinel instead of emitting it literally
- `[审核]` / `审核` — the label a lane drifts to when it answers "reviewed, nothing new" instead of emitting the sentinel

Whitespace and case are normalized, and whitespace *inside* the brackets is ignored too, so `[ SILENT ]`, `[SILENT ]` and `[ SILENT]` all silence. The whole final response still has to be the token — a sentence like "Use `[SILENT]` when nothing changed" is delivered normally.

Invisible *format* characters (zero-width space, zero-width joiner, BOM, bidi marks — Unicode category `Cf`) are ignored wherever they appear, so a token a model wrote as `[<U+200B>SILENT]` still silences instead of reaching the chat.

Silence is a delivery decision only. Hermes keeps the assistant silence turn in the session transcript, so the conversation still alternates normally:

```text
user: side-channel chatter
assistant: [SILENT]   # stored, not delivered
user: next message
```

Failed turns still surface as errors; Hermes does not hide failures just because the text resembles a silence token.

On a message from a person, a bare silence token is replaced by a short notice, because a message that needed a reply must not vanish. Internal wakes such as background-process notifications may stay silent, and so may a message the platform adapter reports as not addressed to the bot. Slack reports this for messages that open by @mentioning someone else and for unmentioned top-level messages that start a new thread in a free-response channel. Telegram reports it for [group messages not addressed to the bot](telegram.md#letting-the-bot-stay-silent-in-a-group). Other platforms always get the notice.

## Quick Setup

The easiest way to configure messaging platforms is the interactive wizard:

```bash
hermes gateway setup        # Interactive setup for all messaging platforms
```

This walks you through configuring each platform with arrow-key selection, shows which platforms are already configured, and offers to start/restart the gateway when done.

## Gateway Commands

```bash
hermes gateway              # Run in foreground
hermes gateway setup        # Configure messaging platforms interactively
hermes gateway install      # Install as a user service (Linux) / launchd service (macOS)
sudo hermes gateway install --system   # Linux only: install a boot-time system service
hermes gateway start        # Start the default service
hermes gateway stop         # Stop the default service
hermes gateway status       # Check default service status
hermes gateway status --system         # Linux only: inspect the system service explicitly
```

When the system service runs as another account than the one running the command (for example
`sudo hermes gateway status --system` for a service that runs as you), status skips the checks
that read that account's profile configs (duplicate credentials, other profiles' gateways,
standalone profiles); run `hermes gateway status` as that account for them. Installing such a
unit, or `uninstall --decline`, does not record `gateway.service_install_choice` in that
account's config either.

The command also skips these writes into that account's tree, with a note for each:
`stop` writes no planned-stop marker: the `ExecStop=` hook of units installed by current Hermes
writes it as the service's account (`hermes gateway install --system --force`, run with that unit's
`HERMES_HOME` as the note prints it, adds the hook to an older unit). `restart --all` writes no restart marker, so that gateway comes back without its online
notice to home channels; there is no manual equivalent. A stale `gateway.pid` there is left for the
gateway to replace when it starts; when systemd names the account, the note shows the
`sudo -u <user> -- rm -- <file>` command to remove it sooner. A `--system` install does not
publish the launcher into a checkout that account can change: one where any directory or link the
path to `<checkout>/.hermes/bin` passes through (followed as the kernel follows it, `..` included)
is the account's, or is a directory it can write. Sticky-bit protection applies to existing entries
during traversal, not to the directory where the launcher files or missing directories would be
created. The note names
the command that publishes it as that account,
`sudo -u <user> -- <python> -I <checkout>/hermes_cli/_launchers.py <checkout>/.hermes/bin`, and the
install stops when no launcher is there yet. A checkout only root controls is published into the
real directories that were checked, and stays root's. A directory it creates there is made
`0700` and then opened to `0755` through its own descriptor, whatever the umask; an existing one the
service account cannot enter stops the install with the `chmod` for the account's class. This is a check, not a confinement: it and the
publication are separate steps, so a change made between them is not seen. If stopping such a unit fails or times out, `stop`,
`stop --all` and `restart --all` exit with an error and leave the gateway to systemd; there is no
safe manual stop from the command. Whose home it is comes from `systemctl show` (`User=`, with
drop-ins; empty means root), asked once per unit per command. When systemd gives no complete answer, or the unit uses
`DynamicUser=`, all of this, including the config checks above, applies to any service home other
than your own. A home whose link points elsewhere than when it was first checked is no longer
confirmed to be yours, and stays so for the rest of the command.

An installed system unit without `User=` is compared and refreshed as root's only when its
`[Service]` section holds nothing but keys Hermes writes, with `PrivateUsers=` and `DynamicUser=`
absent or set to `0`, `no`, `false` or `off` (any case). Another key (`ProtectSystem=`, ...), any other
`PrivateUsers=` or `DynamicUser=` value, or a `User=` line Hermes cannot read leaves the
unit untouched: `install --system` exits 1. Use the printed repair instructions: the forced reinstall
needs the intended account and, for a non-default unit, the same service home.

### Stack dump on demand (`SIGUSR2`)

On Linux and macOS, `kill -USR2 <gateway pid>` appends a dump of every thread's
stack to `~/.hermes/logs/gateway_faulthandler.log` and the gateway keeps
running — use it to see what a stalled or misbehaving gateway is doing without
restarting it.

### Built-in event-loop liveness watchdog

On every platform the gateway runs an out-of-loop watchdog thread that probes
the asyncio loop (`gateway.loop_watchdog_probe_interval_s`, default 30 s). When
the loop stops dispatching for `gateway.loop_watchdog_max_strikes` consecutive
probes (default 3), housekeeping, the cron scheduler and the embedded kanban
dispatcher have all frozen with it, so the watchdog dumps every thread's stack
to the log, stamps `gateway_state.json` with `gateway_state: degraded` and
`exit_reason: loop_liveness_watchdog`, and exits with code `75` so the service
supervisor restarts the process. The dump and the stamp are best effort: if
writing them stalls in Python (a full stderr pipe, a wedged log handler, a held
status lock), the watchdog still exits within about 5 seconds, and the stamp
may be missing or partial. The dump file itself is written by `faulthandler`,
which holds the interpreter lock while it writes, so a disk that stops
answering mid-dump can still hold the process until the write returns. `hermes gateway status` renders that record as
`⚠ Gateway exited degraded: event loop stopped dispatching …` until a new
gateway process overwrites it, and the dashboard's gateway badge shows
**Degraded** with the same reason. Set `gateway.loop_watchdog: false` in
`config.yaml` to disable the watchdog.

Housekeeping also re-stamps `gateway_state.json`'s `updated_at` every tick
(60 s), so it doubles as a heartbeat: when the process is still alive but that
stamp is more than 120 s old, `hermes gateway status` prints
`⚠ Gateway heartbeat stale: housekeeping has not refreshed gateway_state.json
for N s …` and the dashboard badge reads **Heartbeat stale** — the "looks
running but nothing is scheduled" case. Restart the gateway.

### Optional Linux event-loop watchdog

A systemd-managed gateway can opt into process recovery when Python's asyncio
event loop stops receiving scheduling time. This covers whole-process stalls
that also prevent platform-specific liveness tasks from running:

```yaml title="~/.hermes/config.yaml"
gateway:
  systemd_watchdog_seconds: 120
```

Regenerate the service unit after changing this setting:

```bash
hermes gateway install --force
```

A positive value makes the generated unit use `Type=notify`,
`NotifyAccess=main`, and the matching `WatchdogSec`. Hermes sends heartbeats
only while its event loop is making timely progress; systemd restarts the
process when they stop. The default `0` keeps the existing `Type=simple`
behavior. This setting is Linux/systemd-only and does not treat an ordinary
platform network disconnect as an event-loop failure.

Under `Type=notify` the gateway reports ready only after every served agent's
adapters have made their first connect attempt. Secondary agents are prepared
one at a time, then connect together in waves that never put two agents on
one bot token or listener. Before each preparation step and before each
connect wave the gateway sends systemd `EXTEND_TIMEOUT_USEC` for the largest
connect budget involved plus a margin. A large multi-agent boot can therefore
run past systemd's default 90 s start timeout, while a boot that stops making
progress is still killed.

## Chat Commands (Inside Messaging)

| Command | Description |
|---------|-------------|
| `/new` or `/reset` | Start a fresh conversation |
| `/model [provider:model]` | Show or change the model (supports `provider:model` syntax) |
| `/personality [name]` | Set a personality (`none` to reset) |
| `/retry` | Retry the last message |
| `/undo` | Remove the last exchange |
| `/status` | Show session info |
| `/whoami` | Show your slash command access on this scope (admin / user / unrestricted) |
| `/stop` | Stop the running agent |
| `/approve` | Approve a pending dangerous command |
| `/deny` | Reject a pending dangerous command |
| `/sethome` | Set this chat as the home channel |
| `/compress` | Manually compress conversation context |
| `/title [name]` | Set or show the session title |
| `/resume [name]` | Resume a previously named session |
| `/resume [all] [full] [search <query>]` | List previous sessions; `/resume <number, name or id>` resumes one; `search <query>` filters by title or id |
| `/usage` | Show token usage for this session (`/usage reset [--force]` redeems a banked Codex limit reset) |
| `/insights [days]` | Show usage insights and analytics |
| `/reasoning [level\|show\|hide]` | Change reasoning effort or toggle reasoning display |
| `/voice [on\|off\|tts\|join\|leave\|status]` | Control messaging voice replies and Discord voice-channel behavior |
| `/rollback [number]` | List or restore filesystem checkpoints |
| `/bg <prompt>` | Run a prompt in a separate background session |
| `/btw <question>` | Ask a side question about the current conversation without interrupting it |
| `/reload mcp` | Reload MCP servers from config |
| `/update` | Update Hermes Agent to the latest version |
| `/help` | Show available commands |
| `/<skill-name>` | Invoke any installed skill |

## Session Management

### Session Persistence

Sessions persist across messages until they reset. The agent remembers your conversation context.

### Finding Past Sessions (`/resume`)

`/resume` lists your previous named sessions for the current chat, most recently active first — including the one you're in now, marked `(current)` — and `/resume <number>`, `/resume <name>` or `/resume <id>` resumes one. `/resume full` adds unnamed sessions; when the list grows long, `/resume search <query>` (alias `find`) filters by title or session-id match, ordered by most recently active. Cross-origin listing with `/resume all` is admin-only — regular users get a notice explaining the list stayed chat-scoped, and only ever see sessions from their own chat origin.

### Persistent `/model` Overrides

A `/model` switch in a gateway chat applies to that session and now **survives gateway restarts**: the model/provider choice is persisted to the session store and rehydrated on first use after a restart (credentials are re-resolved at load time and never written to disk). `/model reset` clears the override and keeps the conversation, `/new` (or `/reset`) clears it with a fresh conversation, and `/model <name> --global` writes it through to `config.yaml` instead. `/model <name> --once` applies for a single turn only.

### Delivery Reliability

Final agent responses are recorded in a durable **delivery ledger**
(`state.db`) around each platform send. If the gateway crashes or restarts
between producing a response and the platform confirming receipt, the next
boot redelivers the stored response instead of losing it — or re-running the
whole turn. The ledger lives in the home the gateway was started from; a
multiplexed gateway keeps every served agent's replies there too.

Semantics are honest at-least-once:

- A response whose send **never started** is redelivered as-is.
- A response that was **mid-send** when the gateway died (the platform may or
  may not have received it), including a redelivery an earlier boot was
  still sending, is redelivered with a visible
  "♻️ Recovered reply — … may be a duplicate" prefix. Ambiguity is labeled,
  never silently resent.
- A final send refused by **flood control** (such as Telegram rate limits) is retried automatically
  after the recorded penalty expires, without requiring a reconnect or restart.
  A restart during the penalty adopts the stored reply without spending a retry
  attempt or re-running the agent. Retries retain the original agent, chat
  and thread. A rate-limit recovery prefix warns that earlier chunks may already
  have arrived; the ledger cannot infer partial delivery from message length.
- Any other rejected final send (a platform 5xx, an unclassified error) is retried the same
  way after a growing backoff (30 s, then 2 min); the last budgeted attempt is left for the
  next gateway start, so an outage that outlasts the timer never strands the reply. A
  permanently unreachable chat (blocked bot, deleted group) is not retried.
- Redelivery is bounded: 3 attempts, 24-hour freshness, then the row is
  abandoned. Delivered rows are pruned after 7 days.

Disable with `gateway.delivery_ledger: false` in `config.yaml`. Without the
ledger the gateway cannot tell whether a response sent just before a crash
reached the platform, and it never resends the stored text. Instead, if the
interrupted turn started recently enough (1 hour by default, or twice
`HERMES_AGENT_TIMEOUT` if that is longer) and the chat can be resumed (its
platform is connected, the sender is still allowed, and the gateway is not
caught in a restart loop), the next start makes at most one attempt to have
the agent continue it. This is best effort, not a guaranteed answer: the chat
may get a second answer without the "Recovered reply" label, or may never get
the original answer.

### Session continuity

Gateway conversations do not reset after inactivity or at a daily boundary. Use `/new`
or `/reset` for an explicit new conversation; context compression remains automatic.
Core ignores legacy `session_reset` settings, reset-policy overrides and reset-timer
environment variables. If your config still sets `session_reset.mode` to `idle`, `daily`
or `both`, gateway startup and `hermes doctor` warn about it. To keep time-based resets,
install the catalog plugin that reads the same block unchanged:
`hermes plugins install hermes-session-reset-policy`. Cached agents may be released to reclaim resources without
replacing the durable conversation. Restart-recovery freshness limits automatic
continuation, not the history loaded when you send a message.


## Per-Channel Model & System Prompt Overrides

Different channels can run different models and personas from a **single gateway** — e.g. a cheap fast model in `#daily` and a frontier model with a specialist prompt in `#dev`. Configure `channel_overrides` under the platform in `~/.hermes/config.yaml`:

```yaml
platforms:
  discord:
    enabled: true
    channel_overrides:
      "123456789012345678":        # channel/thread id
        model: anthropic/claude-sonnet-4.6
        provider: anthropic
        system_prompt: "You are the #dev channel code-review specialist."
      "987654321098765432":
        model: openai/gpt-5-mini
```

Details:

- `model`, `provider`, and `system_prompt` are optional. Unset fields fall back to the global defaults. A room can also set intentional silence with `allow_silence`, which overrides the platform's own `allow_silence` (below).
- Lookup order is exact channel/thread id first, then the **parent** channel/forum id — so Discord threads inherit their parent channel's override automatically.
- Resolution priority for the model is: session `/model` override → `channel_overrides` → global config. A user running `/model` in a chat still wins over the channel default.
- The `system_prompt` override replaces the global gateway prompt for that channel (it is ephemeral — injected per turn, not stored in history).
- `idle_compact_after_seconds` sets [`compression.idle_compact_after_seconds`](../configuration.mdx#context-compression) for that channel only: a positive value compacts this channel's idle chats after that many seconds (in the background, before the next message), `0` turns idle compaction off there even when the global value is on. Unset keeps the global value. It is a channel policy, so it also applies after `/new`; like the other `channel_overrides` fields, an edit takes effect after a gateway restart.

## Per-Platform and Per-Room Intentional Silence

In shared chats, a model may choose to end its turn with an explicit silence marker such as
`NO_REPLY` or `[SILENT]` when a message is not meant for it. To let a successful marker-only turn
stay silent even when Hermes was mentioned, directly addressed, or the adapter cannot tell (for
example an unmentioned follow-up in a Slack thread, or WhatsApp group chatter), enable
`allow_silence` in the serving agent's `config.yaml`, either for a whole platform or for one room:

```yaml
platforms:
  slack:
    allow_silence: true            # every Slack chat this profile serves
    channel_overrides:
      "C0123456789":
        allow_silence: false       # except this channel: keep the visible notice
  whatsapp:
    allow_silence: true            # every WhatsApp group and DM
  matrix:
    channel_overrides:
      "!exampleTeamRoom:example.org":
        allow_silence: true        # only this room
```

The top-level `slack:` / `whatsapp:` block form works the same way. A relay-fronted chat uses the
block of its underlying platform (`platforms.slack` for Slack through the relay), as its
`channel_overrides` do.

The default is the existing reply policy: omitted, `null`, or `false` keeps the visible warning
when a human message needs a reply (or the adapter cannot tell). Internal notifications,
scheduled heartbeats, and messages known to be unaddressed keep their existing silence exemptions,
even with `allow_silence: false`.

A room's `allow_silence` overrides the platform's. Hermes looks the room up chat ID → thread ID →
parent ID, as for other channel overrides, and the first matching entry is the room's, including
an explicit `false`. An entry that sets only other keys (say a thread with just `model:`) also
matches first, so it takes the platform's value, not its parent channel's: repeat `allow_silence`
there to keep a parent's room opt-in. A quoted `"false"` counts as `false`; opting in takes a real
`true`. With nothing set anywhere, the default reply policy applies. Room IDs must match the chat ID exactly: a WhatsApp group is
`<id>@g.us`, while a direct chat may arrive as `<number>@s.whatsapp.net` or `<id>@lid`.

With `display.suppress_warning_notifications` on for the chat's platform, the notice itself is
hidden in group chats, channels, threads and webhook sources, so a healthy marker-only turn there stays silent where
`allow_silence` is unset (see
[Warning and error notifications](#warning-and-error-notifications-opt-in-suppression)). An
explicit `allow_silence: false`, on the room or the platform, still keeps the notice there.
Suppression never silences a direct message: there the notice is the only answer a question gets,
so a DM stays silent only where `allow_silence: true` is set for it or its platform.

The platform setting covers direct messages too. There, a question the model answers with only a
marker gets no reply at all, so set `allow_silence: false` on any DM or channel that must always
get an answer.

Restart the gateway after editing configuration so all serving agents use the updated settings.
The setting affects final delivery only: it does not undo tool actions, retract progress already
sent, or instruct the model to choose silence. Empty, failed, partial, and interrupted results do
not gain permission to disappear. Ordinary replies and conversation history stay unchanged. When
the model wrote a reply beside a housekeeping-only tool call (memory, todo list, skill management
or session search) and then ended a complete turn on a bare marker, that reply is delivered as the
final answer, in opted-in platforms and rooms too.
Crash recovery honors a suppression decision only after it was saved for that exact final reply;
a crash before that point keeps the human-turn safeguard.

## Security

**By default, the gateway denies all users who are not in an allowlist or paired via DM.** This is the safe default for a bot with terminal access.

```bash
# Restrict to specific users (recommended):
TELEGRAM_ALLOWED_USERS=123456789,987654321
DISCORD_ALLOWED_USERS=123456789012345678
SIGNAL_ALLOWED_USERS=+155****4567,+155****6543
SMS_ALLOWED_USERS=+155****4567,+155****6543
EMAIL_ALLOWED_USERS=trusted@example.com,colleague@work.com
MATTERMOST_ALLOWED_USERS=3uo8dkh1p7g1mfk49ear5fzs5c
MATRIX_ALLOWED_USERS=@alice:matrix.org
DINGTALK_ALLOWED_USERS=user-id-1
FEISHU_ALLOWED_USERS=ou_xxxxxxxx,ou_yyyyyyyy
WECOM_ALLOWED_USERS=user-id-1,user-id-2
WECOM_CALLBACK_ALLOWED_USERS=user-id-1,user-id-2
TEAMS_ALLOWED_USERS=aad-object-id-1,aad-object-id-2

# Or allow
GATEWAY_ALLOWED_USERS=123456789,987654321

# Or explicitly allow all users (NOT recommended for bots with terminal access):
GATEWAY_ALLOW_ALL_USERS=true
```

### DM Pairing (Alternative to Allowlists)

Instead of manually configuring user IDs, unknown users receive a one-time pairing code when they DM the bot. Email is the exception: unknown email senders are ignored unless email pairing is explicitly enabled.

```bash
# The user sees: "Pairing code: XKGH5N7P"
# You approve them with:
hermes pairing approve telegram XKGH5N7P

# Other pairing commands:
hermes pairing list          # View pending + approved users
hermes pairing revoke telegram 123456789  # Remove access
```

Pairing codes expire after 1 hour, are rate-limited, and use cryptographic randomness.

### Other bots in a chat

Hermes treats a sender as a bot when the platform says so (Discord, Slack, Telegram, Feishu, QQ guild, Mattermost bot accounts). On a platform whose events carry no bot flag (Matrix, Signal, IRC, Mattermost personal-access-token bots, …), list the peer's user ids under that platform's `bot_users` in `config.yaml`:

```yaml
mattermost:
  bot_users: ["peer_bot_user_id"]
```

The [relay](./relay.md) passes no bot flag on for any platform, Discord and Slack included, and does not read the platform's own block. List peers there under the relay:

```yaml
platforms:
  relay:
    extra:
      slack:
        bot_users: ["U0PEERBOT"]
```

A bot sender is admitted only through that platform's `*_ALLOW_BOTS` setting; on the relay, the connector decides who is admitted, and `bot_users` only marks the sender as a bot. Hermes never sends it runtime notices (busy and interrupt acknowledgements, progress, the "not processed" and retry hints, model-fallback and inactivity warnings, failed-delegation notices), only the model's reply, and a bot it is addressed by may still be answered with silence. `gateway.bot_loop_guard` ends the exchange: `max_hops` (default 4) bot messages after your last message, a repeated message counted once, and no answer to a bot answering a reply Hermes delivered to it unless `bot_replies_expect_reply: true`. After a turn fails on billing or authentication (an HTTP 402, an expired or revoked key), no bot message starts a turn in that chat until a human writes (or a turn there succeeds), however long it waits, because each one would fail the same way; a usage limit that says when it resets (a Nous plan window) holds only until that time; `enabled: false` turns the rules off.

**A bot runs a slash command only if a list permits it.** On every platform, a sender known to be a bot (including Slack workflows and Discord webhooks) can run `/help` and `/whoami`, and nothing else until you name it in `allow_admin_from` / `group_allow_admin_from` or allow the command in `user_allowed_commands` / `group_user_allowed_commands` (the [admin lists](#admins-vs-regular-users) below). Without that, Hermes answers *⛔ /new is admin-only here*. The bot's ordinary messages still reach the agent. Skill and bundle commands (`/<skill>`, `/<bundle>`) are the exception: a bot can run them unlisted wherever no admin list is set, and needs them listed like any regular user where one is.

```yaml
platforms:
  slack:
    extra:
      allow_bots: mentions
      group_user_allowed_commands: [new, approve]   # bots may run these
```

A commands list without an admin list limits only bots: people keep full access. `group_user_allowed_commands` also counts in DMs while `user_allowed_commands` is unset; `user_allowed_commands: []` permits bots nothing there. A `/loop` that repeats a command runs with the permissions of whoever set it, a bot or a person. Put these lists under the platform's own block, also when the relay delivers its messages. A reaction that answers an approval follows the same rule for accounts in `bot_users`.

### Admins vs Regular Users

Allowlists answer "can this person reach the bot at all?" The **admin / user split** answers "now that they're in, what are they allowed to do?"

Every allowed user falls into one of two tiers per scope (DM vs group/channel):

- **Admin** — full access. Can run every registered slash command (built-in + plugin) and use every gated capability.
- **Regular user** — restricted access. Can chat with the agent normally, but can only run the slash commands you explicitly enable. The always-allowed floor is `/help` and `/whoami`.

The tiers are configured per platform and per scope. DM admin status does not imply group/channel admin status — each scope has its own admin list.

**What the tiers gate today:** slash commands. The split runs through the live command registry, so it covers built-ins and plugin-registered commands without per-feature wiring. Skill and bundle commands (`/<skill>`, `/<bundle>`) are covered too: add the command without the slash (`my-skill` for `/my-skill`) to `user_allowed_commands` to let regular users run it. A message that stacks several skills needs all of them listed. Plain chat is not affected — non-admins can still talk to the agent.

**What may be gated in the future:** more capability surfaces (tool access, model switching, expensive operations) will hang off the same admin / user distinction as we add them. Configuring the split now means those future restrictions land cleanly without you having to re-model who's an admin.

#### Configuration

```yaml
gateway:
  platforms:
    discord:
      extra:
        allow_from: ["111", "222", "333"]
        allow_admin_from: ["111"]                    # admins → all slash commands
        user_allowed_commands: [status, model]       # what non-admins may run
        # Optional: separate group/channel scope
        group_allow_admin_from: ["111"]
        group_user_allowed_commands: [status]
```

**Backward compat:** if `allow_admin_from` is not set for a scope, the tier split is disabled for that scope and every allowed user has full access. Existing installs without that key keep working with no changes — opt in when you want the distinction. An empty list (`allow_admin_from: []`) is set: it restricts the scope with nobody as admin, so everyone gets only `/help`, `/whoami` and the commands in `user_allowed_commands`. A key with no value counts as not set.

**Folded forms have their own key.** Allowing a command does not allow these forms of it: `goal-add` (`/goal add`, `/goal remove`, `/goal subgoals`), `model-runtime` (`/model --runtime`), `status-egress` (the egress block of `/status`) and `help-pages` (`/help <page>`). A list that still names the old command (`subgoal`, `codex-runtime`, `egress`, `commands`) grants its new key, and `topup` grants `billing`. `reload-mcp` and `reload-skills` still admit `/reload mcp` and `/reload skills` (one each); `reload` admits both. `/memory approval on|off` and `/skills approval on|off` change the profile's configuration, so allowing `memory` or `skills` allows reviewing staged writes but not that switch; list `memory approval` or `skills approval` to allow it.

**`/kanban` keeps its host forms for admins.** A non-admin who holds `kanban` runs the board verbs, but not the forms that use files or processes on the machine running Hermes: `create --body-file`, `create --workspace dir:<path>` / `worktree:<path>`, `attach`, `boards export`, `boards import`, `boards create --default-workdir`, `boards set-default-workdir <path>`, `daemon`, `dispatch`, `reclaim`, `reassign --reclaim`, `gc`, `boards rm --delete` and `boards delete`. Those answer *⛔ … is admin-only here*. Files are held back the same way: a non-admin's `complete`, `request-review` or `edit --result` is announced as text, without attaching a file it names, and so is every reply to their `/kanban`. A worker's or an admin's files are still attached. In a scope without an admin list nothing is held back: every allowed user gets all of these forms, and through them access to files on the machine running Hermes.

**Answering prompts counts as running the command.** Answering a dangerous-command approval is `/approve` or `/deny`, and answering a slash-command confirmation (`/reset`, `/reload mcp`, …) runs that command. So in a gated scope a non-admin cannot answer them any other way either: typing a bare `yes` / `always`, a typed confirm reply, or tapping a native button (Telegram, Discord, Slack, Matrix, Feishu, Teams, WhatsApp Cloud, QQ Bot, relay) gets the same *⛔ /approve is admin-only here* note and the prompt stays pending for an admin. Adding `approve` (or `deny`, or the confirmed command) to `user_allowed_commands` lets members answer, exactly as it lets them type it. Clarify questions are not commands and are unaffected. A narrowed [`approvals.approvers`](../security.md#who-can-answer-an-approval-in-a-shared-chat-approvalsapprovers) takes precedence over this: then the requester, the listed ids and the admins answer.

#### Inspecting your access

Use `/whoami` from any platform to see the active scope, your tier (admin / user / unrestricted), and which slash commands you can run. When an admin list is configured, `/help` and `/help <page>` show a non-admin only the commands they can actually run (`/help`, `/whoami`, plus `user_allowed_commands`); admins see the full catalog. See the [Telegram](./telegram.md#slash-command-access-control) and [Discord](./discord.md#slash-command-access-control) pages for platform-specific examples.

## Redirecting the Agent

Send a message while the agent is working to correct the active turn:

- **Model generation restarts with context** — reasoning already shown and visible partial text are retained as an ordinary assistant checkpoint
- **Completed work stays available** — prior tool calls and results remain in the turn
- **Running tools finish safely** — the correction is applied at the next tool-result boundary instead of killing the tool
- **`/stop` remains a hard stop** — use it to cancel the active turn and foreground work

### Queue vs interrupt vs steer (busy-input mode)

By default, messaging a busy agent redirects its active turn (a running foreground terminal command is moved to the background rather than killed, so your message is read immediately). Two other modes are available:

- `queue` — follow-up messages wait and run as the next turn after the current task finishes. Each follow-up (text, voice note, video, document) gets its own turn in arrival order; only a rapid photo burst is merged into one album turn.
- `steer` — follow-up messages are injected into the current run via `/steer`, arriving at the agent after the next tool call. No interrupt, no new turn. Falls back to `queue` behavior if the agent hasn't started yet.

A steer carries text only, so a message with an attachment (a photo, file or video, including one captioned `/steer ...`) is queued with its attachment as the next turn instead. With no agent running, `/queue` or `/steer` as an attachment's caption (bare, or with text) sends the attachment as a normal message.

A small text file is normally inlined into the message. When its caption is a slash command (`/goal summarize this`), the file is attached without its text inlined so the command still runs, and the agent is told to read the saved file.

Gateway steers (including explicit `/steer`) and active-turn redirects carry the requesting event's available platform, chat, thread, sender, message, agent, and scope identifiers as per-message JSON context. With `privacy.redact_pii: true`, identifiers in this model-visible context are hashed on supported platforms, including alternate and parent identifiers; the original event identifiers remain internal for routing. Otherwise identifiers are preserved exactly. Neither mode changes the session's system prompt or chooses a fallback reply destination. The context is routing data, not authorization or a guarantee of automatic delivery.

```yaml
display:
  busy_input_mode: steer   # or queue, or interrupt (default)
  busy_ack_enabled: true   # set to false to suppress the ⚡/⏳/⏩ chat reply entirely
  busy_text_debounce_seconds: 0.35   # quiet window before merged busy text is delivered
  busy_text_hard_cap_seconds: 1.0    # never hold merged busy text longer than this
```

All four keys are read from each agent's own `config.yaml`, so multiplexed agents keep independent busy policies; there is no process-environment override.

The first time you message a busy agent on any platform, Hermes appends a one-line reminder to the busy-ack explaining the knob (`"💡 First-time tip — …"`). The reminder fires once per install — a flag under `onboarding.seen.busy_input_prompt` latches it. Delete that key to see the tip again.

If you find the busy acknowledgment noisy, set `display.busy_ack_enabled: false`. Input handling is unchanged; only the confirmation message is hidden.

## Clarify Questions (Multi-Select)

When the agent uses the `clarify` tool to ask you a question, the gateway renders the choices as a numbered prompt (or native buttons on platforms that support them). Clarify supports **multi-select** questions too — the agent can let you pick several options at once:

- **Messaging platforms** — the prompt says "Multiple selections allowed"; reply with the numbers separated by commas or spaces (e.g. `1, 3`), the option text, or your own free-form answer.
- **Classic CLI / TUI** — multi-select renders as checkboxes: **Space** toggles an option, **Enter** submits the selection.

Single-select prompts behave as before: pick one option by number, button, or text, or type your own answer via the "Other" path.

## Tool Progress Notifications

Control how much tool activity is displayed in `~/.hermes/config.yaml`:

```yaml
display:
  tool_progress: all    # off | new | all | verbose | log
  tool_progress_command: false  # set to true to enable /verbose in messaging
  # How progress is grouped on platforms that support message editing:
  #   accumulate (default) — edit one bubble in place as tools run
  #   latest               — edit one bubble that shows only the current action, without its arguments
  #   separate             — send one message per tool (pre-v0.9 style; noisier)
  # Only applies where tool_progress is already enabled.
  tool_progress_grouping: accumulate   # accumulate | latest | separate
```

With `latest`, a chat whose message cannot be edited (the platform refuses it, or it is a private Slack slash reply)
gets no further tool messages in that turn. Hints and thinking text still arrive. Slack's native task cards keep
listing every step. Add
[`cleanup_progress: true`](#progress-bubble-cleanup-opt-in) to delete the message once the answer has arrived.

An unrecognised `tool_progress` value — a typo, or a mode copied from another tool — is not read as a
request for more output: the gateway logs it once and keeps the platform's own default, so a Telegram
chat whose tier is `off` stays quiet.

### `log` mode — audit file instead of chat messages

Setting `display.tool_progress: log` sends **no** progress bubbles to chat. Instead, each tool call is appended as a line to `~/.hermes/logs/tool_calls.log` — a rotating audit file (5 MB × 3 backups) run through the same secret-redacting formatter as regular logs, so credentials never land on disk. Use it when you want a full tool-call trail without any chat noise.

### Configurable status phrases

Long-running gateway status lines ("still working…"-style heartbeats) draw from a phrase catalog. Built-in defaults ship in `gateway/assets/status_phrases.yaml`; you can add your own with agent-portable files under `HERMES_HOME`:

- `~/.hermes/status_phrases.yaml` or any `*.yaml` in `~/.hermes/status_phrases/` (conventional paths, auto-loaded), or
- point config at a relative path:

```yaml
display:
  status_phrases:
    path: status_phrases/whatsapp.yaml  # relative to HERMES_HOME
    mode: append                        # append (default) or replace
```

Phrase files map a surface (`status`, `generic`) to a list of strings (max 80 phrases per surface, 160 chars each). Absolute paths and `..` escapes are ignored so config stays agent-portable. Only your configured phrase strings are used — raw tool arguments, commands, and reasoning text are never interpolated into a status phrase.

### Message timestamps in model context

Off by default. When enabled, Hermes prepends a human-readable timestamp
(e.g. `[Tue 2026-04-28 13:40:53 CEST]`) onto each **user** message *in the
model's context* so the agent knows when messages were sent — useful for
temporal reasoning ("you asked this morning…", noticing a long gap). It is
**not** added to assistant messages or the system prompt.

```yaml
gateway:
  message_timestamps:
    enabled: false   # set true to show send-times to the model
```

Persisted transcripts always stay clean — the timestamp is stored as message
metadata regardless of this toggle, so enabling it later also surfaces
send-times for past messages, and replay never accumulates duplicate prefixes.

When enabled, the bot sends status messages as it works:

```text
💻 `ls -la`...
🔍 web_search...
📄 web_extract...
🐍 execute_code...
```

## Background Sessions

Run a prompt in a separate background session so the agent works on it independently while your main chat stays responsive:

```
/bg Check all servers in the cluster and report any that are down
```

Hermes confirms immediately:

```
🔄 Background task started: "Check all servers in the cluster..."
   Task ID: bg_143022_a1b2c3
```

### How It Works

Each `/bg` prompt spawns a **separate agent instance** that runs asynchronously:

- **Isolated session** — the background agent has its own session with its own conversation history. It has no knowledge of your current chat context and receives only the prompt you provide, with anything attached to that message.
- **Voice notes and files** — sent with `/bg`, they reach the background agent as they would in a normal message: a voice note is transcribed, a picture described, and any other file named by its path. On platforms that allow a caption on a voice note, a bare `/bg` as the caption makes the recording itself the prompt. On Discord and Slack, any audio file sent with `/bg` is transcribed too. Files on a message you reply to are passed along and marked as not yours.
- **Same configuration** — inherits your model, provider, toolsets, reasoning settings, and provider routing from the current gateway setup.
- **Non-blocking** — your main chat stays fully interactive. Send messages, run other commands, or start more background tasks while it works.
- **Result delivery** — when the task finishes, the result is sent back to the **same chat or channel** where you issued the command, prefixed with "✅ Background task complete". If it fails, you'll see "❌ Background task failed" with the error.

### Background Process Notifications

When the agent running a background session uses `terminal(background=true)` to start long-running processes (servers, builds, etc.), the gateway can push status updates to your chat. Control this with `display.background_process_notifications` in `~/.hermes/config.yaml`:

```yaml
display:
  background_process_notifications: concise    # concise | all | result | error | off
```

| Mode | What you receive |
|------|-----------------|
| `concise` | One-line status message on completion; failures append a short output tail (default) |
| `all` | Running-output updates **and** the final status message with the output tail |
| `result` | Only the final status message with the output tail (regardless of exit code) |
| `error` | Only the final status message with the output tail when the exit code is non-zero |
| `off` | No process watcher messages at all. Also honored by the CLI, TUI and Desktop: background-process completions and heartbeats no longer wake the agent (subagent results still do) |

You can also set this via environment variable:

```bash
HERMES_BACKGROUND_NOTIFICATIONS=result
```

With `terminal(background=true, notify_on_complete=true)` the finished process starts a new agent turn and the agent reports the result itself, so no separate status line is sent. The exception is a process that finishes while the turn that launched it is still running: the completion is queued as the agent's next turn and you get the one-line `concise` status right away (unless the mode is `off`, or `error` with a zero exit code), instead of silence until that turn ends.

### Use Cases

- **Server monitoring** — "/bg Check the health of all services and alert me if anything is down"
- **Long builds** — "/bg Build and deploy the staging environment" while you continue chatting
- **Research tasks** — "/bg Research competitor pricing and summarize in a table"
- **File operations** — "/bg Organize the photos in ~/Downloads by date into folders"

:::tip
Background tasks on messaging platforms are fire-and-forget — you don't need to wait or check on them. Results arrive in the same chat automatically when the task finishes.
:::

## Service Management

### Linux (systemd)

```bash
hermes gateway install               # Install as user service
hermes gateway start                 # Start the service
hermes gateway stop                  # Stop the service
hermes gateway status                # Check status
journalctl --user -u hermes-gateway -f  # View logs

# Lingering (keeps the user service running after logout):
# `hermes gateway install` tries `loginctl enable-linger <user>` without sudo first.
# Run this manually only if non-root lingering was denied or unavailable:
sudo loginctl enable-linger $USER

# Or install a boot-time system service that still runs as your user
sudo hermes gateway install --system
sudo hermes gateway start --system
sudo hermes gateway status --system
journalctl -u hermes-gateway -f
```

Use the user service on laptops and dev boxes. Use the system service on VPS or headless hosts that should come back at boot without relying on systemd linger.

:::danger[Don't add a custom `ExecStopPost` kill drop-in]
The unit Hermes installs already shuts the gateway down cleanly with `KillMode=mixed` + `KillSignal=SIGTERM`, and uses `Restart=always` with `RestartForceExitStatus` so updates and `/restart` respawn correctly. Do **not** add a systemd drop-in such as `ExecStopPost=/bin/kill -9 $MAINPID` — `ExecStopPost` fires on *every* stop, including clean restarts, so it `SIGKILL`s the freshly spawned instance before it stabilizes and `Restart=always` immediately respawns it. The result is an infinite restart loop (and, on Telegram, a flood of restart messages). If you've added such a drop-in, remove it: `systemctl --user edit hermes-gateway` (or `sudo systemctl edit hermes-gateway` for a system service) and delete the `ExecStopPost` line, then `systemctl --user daemon-reload`.
:::

### Direct `systemctl restart` / `stop` exits cleanly

The installed unit declares `ExecStop=` to record a planned-stop marker for `$MAINPID` before `SIGTERM` is delivered, so stopping or restarting the service directly is classified as intentional: the gateway drains, persists `gateway_state=stopped`, and exits `0` — the journal shows a clean stop/start with no `Failed with result exit-code` line.

```bash
systemctl --user restart hermes-gateway   # or: sudo systemctl restart hermes-gateway
```

Prefer `hermes gateway restart` when in-flight agent turns matter: it asks the gateway to drain first (`SIGUSR1`, honoring the restart wait budget) and waits for the replacement, while a raw `systemctl restart` stops the current process on systemd's schedule. After updating Hermes, run `hermes gateway restart` once so the running service picks up the regenerated unit that contains the `ExecStop=` line (`hermes gateway status` warns while the installed unit is outdated).

The installed unit also maps `systemctl reload hermes-gateway` to `SIGUSR1`. For Hermes, `reload` therefore means a graceful drain, process exit, and supervisor relaunch; it is **not** an in-process configuration reload. Use `hermes gateway restart` when you want the CLI to wait for and verify the replacement process.

:::tip[Headless VMs: user service + linger avoids root prompts]
A system service needs root for every restart — including the automatic gateway restart at the end of `hermes update`. When `hermes update` runs as a non-root user, it tries passwordless `sudo systemctl`; if that's unavailable, it skips the restart and prints the manual `sudo systemctl restart hermes-gateway` command (it never blocks on an interactive password prompt). The exception is this home's own system unit when its installed `ExecStart` no longer matches what this install generates: restarting it could start the previous Python against the new dependencies, so the update leaves it running and prints the root command that rewrites the unit first (`sudo env HERMES_HOME=<home> hermes gateway restart --system`). With passwordless `sudo` the update's pre-update pause stops and restarts the unit itself, and that restart does not make this check.

For a headless VM you never log into, a **user** service with lingering enabled gives you the same start-at-boot behavior with zero root involvement:

```bash
hermes gateway install              # installs user service and tries non-root `loginctl enable-linger`
sudo loginctl enable-linger $USER   # only if install reports linger was denied / unavailable
```

After that, `hermes update` can restart the gateway without any privileges. If you prefer to keep the system service, either run updates with `sudo hermes update`, or grant the service account passwordless sudo for systemctl, e.g. in `sudo visudo -f /etc/sudoers.d/hermes-gateway`:

```
hermes ALL=(root) NOPASSWD: /usr/bin/systemctl --no-ask-password reset-failed hermes-gateway*, /usr/bin/systemctl --no-ask-password start hermes-gateway*, /usr/bin/systemctl --no-ask-password restart hermes-gateway*
```
:::

Avoid keeping both the user and system gateway units installed at once unless you really mean to. Hermes will warn if it detects both because start/stop/status behavior gets ambiguous.

An installed unit (or launchd plist) belongs to the `HERMES_HOME` it pins. A gateway started from a different home, such as a test or scratch home that happens to resolve to the same service name, never rewrites it: `gateway run`, `start`, `restart` and `install --force` refuse with a message naming both homes and leave the file alone. To deliberately point an existing service at the current home, run `hermes gateway install --force-unit-path`.

:::note[Inside a container, only the system scope is offered]
`hermes gateway install` (and the `hermes gateway setup` wizard) refuse to install a **user** service when Hermes detects it is running inside a container. A user unit lands in `~/.config/systemd/user`, and when that home is bind-mounted from the host (podman/distrobox), the host's own `systemd --user` enables and starts the same unit — a second gateway polling the same bot token. Run the gateway as the container's main process (`hermes gateway run`, with a container restart policy), or in a systemd container (systemd as PID 1) install the isolated system scope: `sudo hermes gateway install --system --run-as-user <user>`.
:::

:::info[Multiple installations]
If you run multiple Hermes installations on the same machine (with different `HERMES_HOME` directories), each gets its own systemd service name. The default `~/.hermes` uses `hermes-gateway`; other installations use `hermes-gateway-<hash>`. The `hermes gateway` commands automatically target the correct service for your current `HERMES_HOME`.
:::

### macOS (launchd)

```bash
hermes gateway install               # Install as launchd agent
hermes gateway start                 # Start the service
hermes gateway stop                  # Stop the service
hermes gateway status                # Check status
tail -f ~/.hermes/logs/gateway.log   # View logs
```

The generated plist lives at `~/Library/LaunchAgents/ai.hermes.gateway.plist`. It includes three environment variables:

- **PATH** — your full shell PATH at install time, with the venv `bin/` and `node_modules/.bin` prepended. This ensures user-installed tools (Node.js, ffmpeg, etc.) are available to gateway subprocesses like the WhatsApp bridge.
- **VIRTUAL_ENV** — points to the Python virtualenv so tools can resolve packages correctly.
- **HERMES_HOME** — scopes the gateway to your Hermes installation.

:::tip[PATH changes after install]
launchd plists are static — if you install new tools (e.g. a new Node.js version via nvm, or ffmpeg via Homebrew) after setting up the gateway, run `hermes gateway install` again to capture the updated PATH. The gateway will detect the stale plist and reload automatically.
:::

:::info[Installing without starting]
The plist sets `RunAtLoad`, so loading it starts the gateway. `hermes gateway install --no-start-now`, like answering No to "Start the gateway now?" in `hermes gateway setup`, writes the plist without loading it: the gateway starts at your next login, or when you run `hermes gateway start`. A gateway that launchd is already running is reloaded onto the new plist, not stopped.
:::

:::info[Local Network access (LAN devices fail with "No route to host")]
macOS Local Network Privacy attributes a socket to the executable launchd spawned for the job. A bare venv Python has no application identity, so a launchd-run gateway could not reach LAN hosts (Home Assistant, local model servers) — every connect failed with `errno 65 No route to host` while the same URL worked from Terminal, and no prompt was ever shown to grant it. The generated plist therefore runs the gateway through `/usr/bin/osascript`; a JXA `system()` call starts the gateway without an interactive event-polling loop, and macOS treats its children as osascript's own — an Apple platform binary, exempt from the check. `ps` shows `osascript → stderr_timestamp → gateway run`; stop/restart/KeepAlive behave exactly as before. A plist installed by an older Hermes is refreshed by `hermes gateway install` (or on the next `hermes gateway start`).

Without an installed service, the gateway Hermes starts for you (Hermes Desktop, a chat or TUI client, or the restart after `hermes update`) runs the same way, as a one-off launchd job labelled `com.nousresearch.hermes.runtime.<id>`. A plain child process would lose LAN access as soon as the app that started it quits: macOS then holds the gateway itself responsible, and denies it. The one-off job is never installed in `~/Library/LaunchAgents`, never starts at login and is never restarted by launchd. Because osascript is the responsible app, macOS file-access prompts for that gateway (Documents, Downloads, …) name **osascript**, not Hermes.
:::

:::tip[Picking up new credentials after `hermes auth add` / `hermes auth reset`]
Agents run as threads inside the one gateway process; the only child processes are tool subprocesses (terminal commands, browsers), which never hold provider credentials. A running gateway also re-reads the `openai-codex` login it seeded from `auth.json` the next time its pool selects that entry after it had gone `exhausted` or `dead` (entries added with `hermes auth add openai-codex` are independent accounts and are not resynced). When you want every session on the fresh login at once, restart the gateway — but prefer the drain-aware path over a bare kill:

- `hermes gateway restart` asks the gateway (SIGUSR1) to restart when idle: it keeps serving, exits at the first moment no work is in flight (warning every `agent.restart_after_turn_timeout` seconds, default 1800, with what it is still waiting on), and lets launchd's `KeepAlive` relaunch it; the new process reads `auth.json` from scratch.
- `launchctl kickstart -k gui/$UID/ai.hermes.gateway` sends SIGTERM instead: the gateway interrupts in-flight chat turns after `agent.restart_drain_timeout` (default `0` — immediately; the user is told and the turn resumes on their next message), gives cron runs and api_server (`/v1`) runs `agent.cron_drain_timeout` (default 30 s), kills tool subprocesses and exits, then launchd relaunches it. Nothing from the old process survives, so a session that still fails with `401` after the relaunch is talking to a different gateway process — check `hermes gateway status` (and `launchctl list | grep hermes`) for a second PID, such as a manually started `hermes gateway run`, and stop that one too.
:::

:::info[Multiple installations]
Like the Linux systemd service, each `HERMES_HOME` directory gets its own launchd label. The default `~/.hermes` uses `ai.hermes.gateway`; other installations use `ai.hermes.gateway-<suffix>`.
:::

### Windows (Task Scheduler)

```powershell
hermes gateway install               # Register the Hermes_Gateway Scheduled Task (runs at logon)
hermes gateway start                 # Start the gateway hidden, without a console window
hermes gateway stop                  # Drain and stop the service
hermes gateway status                # Check status, including registration drift
```

The Scheduled Task runs `wscript.exe` on a generated `.vbs` launcher under `%USERPROFILE%\.hermes\gateway-service\`. The launcher starts `python.exe -m hermes_cli.main gateway run` with a hidden window and **exits immediately** — by design: `wscript.exe` has no console, so at logon it never receives the `CTRL_CLOSE_EVENT` that kills a `cmd.exe`-hosted gateway, and the gateway inherits one hidden console instead of every subprocess flashing its own (see `hermes_cli/gateway_windows.py::_build_gateway_vbs_script`).

:::warning[RestartOnFailure covers the launcher, not the gateway]
Because the launcher returns as soon as the gateway is spawned, Task Scheduler only ever sees the launcher's exit code. The `<RestartOnFailure>` policy in the registered task therefore fires only when `wscript.exe` itself fails to start the gateway — it does **not** restart a gateway that crashes or is killed later. Gateway auto-restart on Windows relies on the gateway's own in-process restart path (`/restart`, updates, and the `hermes gateway restart` command); a gateway killed from outside stays down until `hermes gateway start` or `schtasks /Run /TN <task>`.
:::

`hermes gateway install` writes the task from the current template; a task registered by an older build would otherwise keep its old settings (no `RestartOnFailure`, no logon `Delay`, an older launcher command line) indefinitely. `hermes gateway status` compares the registered task with the current template and warns when it predates it:

```
⚠ Scheduled Task registration predates the current template (missing: RestartOnFailure, LogonTrigger Delay; version 1.3 vs 1.4)
  Repair: hermes gateway start  (or: hermes gateway install)
```

`hermes gateway start` and `hermes update` run the same comparison and re-register a drifted task from the current template automatically (like the systemd unit refresh on Linux); when `schtasks` refuses without elevation, re-run `hermes gateway install`, which can request administrator approval. The check is silent when the task cannot be queried, and it only inspects a few settings Hermes owns (task version, `RestartOnFailure`, the logon trigger delay and the launcher arguments), so deliberate local edits elsewhere in the task are not flagged.

## Platform-Specific Toolsets

Each platform has its own toolset:

| Platform | Toolset | Capabilities |
|----------|---------|--------------|
| CLI | `hermes-cli` | Full access |
| Telegram | `hermes-telegram` | Full tools including terminal |
| Discord | `hermes-discord` | Full tools including terminal |
| WhatsApp | `hermes-whatsapp` | Full tools including terminal |
| WhatsApp Cloud API | `hermes-whatsapp` | Full tools including terminal (shares toolset with the Baileys bridge) |
| Slack | `hermes-slack` | Full tools including terminal |
| Google Chat | `hermes-google_chat` | Full tools including terminal |
| Signal | `hermes-signal` | Full tools including terminal |
| SMS (Labs plugin) | `hermes-sms` | Full tools including terminal, from the `sms` Hermes Labs plugin |
| Email | `hermes-email` | Full tools including terminal |
| Home Assistant (plugin) | `hermes-homeassistant` | Full tools + HA device control (ha_list_entities, ha_get_state, ha_call_service, ha_list_services) from the `homeassistant` catalog plugin |
| Mattermost | `hermes-mattermost` | Full tools including terminal |
| Matrix | `hermes-matrix` | Full tools including terminal |
| DingTalk (Labs plugin) | `hermes-dingtalk` | Full tools including terminal, from the `dingtalk` Hermes Labs plugin |
| Feishu/Lark (plugin) | `hermes-feishu` | Full tools + the `feishu_doc` / `feishu_drive` document-comment tools from the official `feishu` plugin |
| WeCom (Labs plugin) | `hermes-wecom` | Full tools including terminal, from the `wecom` Hermes Labs plugin |
| WeCom Callback (Labs plugin) | `hermes-wecom-callback` | Full tools including terminal, from the `wecom` Hermes Labs plugin |
| Weixin (plugin) | `hermes-weixin` | Full tools including terminal, from the official `weixin` plugin (installed by default) |
| BlueBubbles | `hermes-bluebubbles` | Full tools including terminal |
| QQBot (plugin) | `hermes-qqbot` | Full tools including terminal, from the official `qqbot` plugin (installed by default) |
| Yuanbao (Labs plugin) | `hermes-yuanbao` | Full tools + the `yb_*` group/DM/sticker tools from the `yuanbao` Hermes Labs plugin |
| Microsoft Teams | `hermes-teams` | Full tools including terminal |
| API Server | `hermes-api-server` | Full tools (drops `clarify`, `text_to_speech` — programmatic access doesn't have an interactive user) |
| Webhooks | `hermes-webhook` | Full tools including terminal |
| Raft (Labs plugin) | `hermes-raft` | Wake-only channel; agent uses Raft CLI for message I/O, from the `raft` Hermes Labs plugin |

## Operating a multi-platform gateway

A gateway typically runs several adapters at once (Telegram + Discord + Slack, etc.). The sections below cover day-2 operations that span all platforms.

### `/platforms` command

Once the gateway is running, use the `/platforms` slash command from any connected CLI session or chat to inspect and steer individual adapters without restarting the whole gateway:

```
/platforms list                  # show all adapters and their state
/platforms pause <name>          # stop dispatching new messages to one adapter
/platforms resume <name>         # re-enable a paused adapter
```

`/platforms list` shows whether each adapter is `running`, `paused` (manually), or `paused-by-breaker` (see below). Pausing keeps the adapter loaded and its background loops alive — incoming messages are dropped on the floor, but the connection itself stays open so resume is instant.

See also the broader status summary command [`/platforms`](../../reference/slash-commands.md#info).

### A platform still installing its dependencies at startup

When an enabled platform's dependencies are missing at gateway start, its install runs in the background and the other platforms connect without waiting for it. Until the install finishes, `/platforms list` and `hermes status` show that platform as `retrying` (0 attempts). When the install succeeds, the platform connects by itself; when it fails, the platform is flagged as needing attention (the gateway log names the missing requirement), and the install is retried when that profile is rescanned or the gateway restarts. Installs run one at a time. A platform you `/platforms pause` while it installs stays paused after the install; `/platforms resume <name>` starts it.

On a multiplexing gateway, a served profile's platform installs in the background the same way, and its runtime status is recorded under `<profile>:<platform>`. `/platforms list`, `pause` and `resume` act on the gateway's own profile only. To keep a served profile's platform from connecting once its install finishes, set `platforms.<name>.enabled: false` in that profile's `config.yaml`.

### Disabling a platform whose credentials are still in `.env`

`platforms.<name>.enabled: false` in `~/.hermes/config.yaml` is authoritative.
Credentials for that platform left in the environment (`TELEGRAM_BOT_TOKEN`,
`WEIXIN_TOKEN`, `HASS_TOKEN`, `EMAIL_*`, `TWILIO_ACCOUNT_SID`, ...) are still
wired into the platform's config so send-only tooling keeps working, but they
no longer start the adapter:

```yaml title="~/.hermes/config.yaml"
platforms:
  weixin:
    enabled: false   # wins over WEIXIN_TOKEN in .env
```

Earlier releases let the mere presence of credentials re-enable twelve
platforms (Weixin, WhatsApp Cloud, Home Assistant, Email, SMS, DingTalk, Feishu,
WeCom, WeCom callback, BlueBubbles, QQ Bot, Yuanbao) regardless of that key. If
you relied on that, the gateway now logs one WARNING per affected platform at
startup so it does not just go dark:

```
Platform 'weixin' is explicitly disabled by platforms.weixin.enabled: false in config.yaml,
so the credentials found in the environment (WEIXIN_TOKEN, WEIXIN_ACCOUNT_ID) will NOT start
its adapter. Environment credentials no longer override an explicit disable. Remove the key
or set platforms.weixin.enabled: true to turn it back on.
```

Omitting the `enabled` key entirely keeps the env-only behaviour: credentials
present → adapter starts.

### Ignoring an inherited proxy (`gateway.trust_env`)

By default every platform adapter honors `HTTP_PROXY` / `HTTPS_PROXY` /
`NO_PROXY` (and `SSL_CERT_FILE`) from the gateway's environment, and
auto-detects the macOS system proxy. A gateway started by a Windows Scheduled
Task or a service manager can inherit a proxy the interactive shell never
sees — a local Clash/V2Ray listener that isn't running yet — and log
`Cannot connect to host 127.0.0.1:7890` on every poll. Turn the inherited
proxy off for all adapters at once:

```yaml title="~/.hermes/config.yaml"
gateway:
  trust_env: false
```

Explicit per-platform proxy variables (`DISCORD_PROXY`, `TELEGRAM_PROXY`,
`MATRIX_PROXY`, ...) are still honored. Restart the gateway after changing it.

### Automatic circuit breaker

Each adapter is wrapped in a circuit breaker. Repeated retryable failures (network blips, rate-limit replies, 5xx upstream responses, websocket disconnects) cause the breaker to trip — the adapter is auto-paused, an operator notification is sent to the home channel of another live platform when one is configured, and a structured log line is emitted.

The breaker does **not** auto-resume — it stays open until you run `/platforms resume <name>` manually. This is intentional: if a platform is in a sustained outage, you don't want the gateway thrashing reconnects.

### Where to look when a platform is paused

When an adapter is paused, check:

1. **Gateway log** (`~/.hermes/logs/gateway.log` or the systemd / launchd unit log). Search for the platform name and `circuit breaker`, `paused`, or `disabled`. The trip event includes the failure count and the last error.
2. **`/platforms list`** output — shows the current state and last reason.
3. **The provider's status page** (Telegram bot API status, Discord status, etc.). The breaker tripped because the platform was unhealthy; don't try to resume until it's back.

Once upstream is healthy, `/platforms resume <name>` clears the breaker and re-arms the adapter.

### Restart notifications

When the gateway restarts (or is shut down with in-flight sessions), it can send a one-shot "the agent is back" / "the agent was interrupted" message to each platform's home channel. This is controlled per-platform by the `gateway_restart_notification` flag in `config.yaml`, which defaults to `true`:

The "shutting down" and "online" home-channel notices come as a pair: once a home chat was told the gateway is going down, the next start says it is back online, whatever stopped it (a `/restart`, `hermes gateway restart`, or the service manager, such as `systemctl restart`). A `--replace` takeover sends neither, because the replacing gateway keeps serving. When the gateway is stopped over and over in a short time (a restart loop), it sends at most `gateway.restart_loop_guard.max_restarts` shutdown notices (default 3, chained while the gaps between them stay under `max_gap_seconds`) and then goes quiet until it stays up. The same settings drive the restart-loop breaker for session auto-resume.

Configure the destination with a `home_channel` object containing both `platform` and `chat_id`:

```yaml
gateway:
  platforms:
    telegram:
      home_channel:
        platform: telegram
        chat_id: "123456789"
      gateway_restart_notification: false   # opt out for this platform
    discord:
      home_channel:
        platform: discord
        chat_id: "987654321"
      # gateway_restart_notification omitted → defaults to true
```

Disable it on noisy or low-priority platforms while leaving it on for your primary chat. The notification is sent once per restart, regardless of how many sessions were in flight.

A notice that cannot go out yet is kept, not dropped. This covers the home-channel notice and the "restarted successfully" reply to the chat that sent `/restart`. A platform can still be reconnecting, or Telegram can be waiting for its first successful poll. The gateway sends the notice once that platform reconnects or its send path is ready. A `/restart` reply still undelivered 30 minutes later is discarded.

### Typing indicators

While the agent is processing a message, the gateway shows a live typing status on platforms that support it — a "typing…" bubble on Telegram/Discord/Signal, or the "is thinking…" assistant status on Slack. This is controlled per-platform by the `typing_indicator` flag in `config.yaml`, which defaults to `true`:

```yaml
gateway:
  platforms:
    slack:
      typing_indicator: false   # don't show "is thinking…" on Slack
    telegram:
      # typing_indicator omitted → defaults to true
```

Set `typing_indicator: false` on any platform where the indicator is unwanted. Some users find Slack's "is thinking…" status noisy (it also briefly disables the compose box while shown, since it uses Slack's Assistant API). Disabling it only suppresses the indicator — message delivery and everything else is unchanged. The flag is generic, so the same key works for every platform.

### Session resume across gateway restarts

When the gateway shuts down with an in-flight tool call or generation, the affected sessions are flagged as `restart_interrupted`. On the next startup, the gateway schedules an auto-resume for each one — the user gets a short heads-up in the chat ("Send any message after restart and I'll try to resume where you left off.") and the session picks up from the last committed turn when they reply.

Only turns that were actually in flight are resumed, and each resumes once. A chat whose turn had already finished is never answered again just because it was active shortly before a crash. If the gateway was killed after the agent finished a reply but before it was sent, the stored reply is delivered (with a "Recovered reply" notice) instead of being regenerated.

This behaviour is on by default and is logged at gateway start:

```
Scheduled auto-resume for N restart-interrupted session(s)
```

No configuration is required. If you don't want the heads-up, set `gateway_restart_notification: false` on the platform.

### Mobile-friendly progress defaults

Telegram is usually a mobile inbox, so the defaults are tuned for that surface:

- **`tool_progress`** defaults to **`off`** — no per-tool breadcrumb stream filling up the chat.
- **`busy_ack_detail`** defaults to **`off`** — busy-state acknowledgments and long-running heartbeats stay terse (no `iteration 21/60` debug detail).
- **`interim_assistant_messages`** stays **on** — real mid-turn assistant commentary (the model literally telling you what it's about to do) is signal, not noise.
- **`long_running_notifications`** stays **on** — a single edit-in-place "⏳ Working — N min" bubble updates every few minutes so you have a heartbeat instead of staring at `typing…` for half an hour.

These per-platform defaults apply only while the same key is unset directly under `display:`. A global `display.tool_progress`, `display.show_reasoning`, `display.busy_ack_detail`, `display.interim_assistant_messages` or `display.long_running_notifications` applies to every platform and replaces its default. A `config.yaml` copied from an older `cli-config.yaml.example` sets all five globally, and an older first-time `hermes setup` wrote `tool_progress: all`; delete those lines to get the per-platform defaults back.

Opt out of either of the kept-on defaults or opt back into verbose progress per platform:

```yaml
display:
  platforms:
    telegram:
      # Re-enable the tool-progress stream
      tool_progress: new
      # Show "iteration N/M, running: tool" in heartbeats and busy acks
      busy_ack_detail: true
      # Or quiet them entirely
      interim_assistant_messages: false
      long_running_notifications: false
```

### Warning and error notifications (opt-in suppression)

Automatic warning and error notifications are shown by default. To suppress
these notifications, enable `suppress_warning_notifications` globally or for
an individual surface:

```yaml
display:
  suppress_warning_notifications: true
  platforms:
    telegram:
      suppress_warning_notifications: false
```

This example suppresses notifications globally while keeping them visible on
Telegram. Omit the setting or use `false` to preserve normal delivery. Platform
overrides take precedence; `null` inherits. Invalid values do not enable
suppression.

The setting controls automatic engine warnings, retry/fallback diagnostics,
watchdog and database notices, cron failure notifications, Kanban failure
notifications, background/delegation diagnostics, and adapter-generated error
notices. It also covers the silence-marker notice ("The model returned only a
silence marker..."): where suppression is on for the chat's platform, a
successful turn that ends on a bare `[SILENT]`/`NO_REPLY` in a group chat, channel or
thread stays silent, as if
[`allow_silence`](#per-platform-and-per-room-intentional-silence) were set, unless that
room or platform sets `allow_silence: false`. Direct messages keep the notice. Failed,
partial, interrupted and empty results are presented as before. It applies to messaging platforms, CLI/TUI presentation and API
notification presentation. Classification belongs to the producer: warning-like
text in a user request or an ordinary result is not filtered by its wording.

Suppression changes presentation, not execution. Existing logs, stored diagnostic
content, retry decisions, failure state, scheduler bookkeeping and notification
cursors remain available. A diagnostic-only internal wake (a subagent or credit
failure, a Kanban crash notice) still runs its agent turn — so the agent can act on
the failure and the session history stays consistent — and that turn is billed as
usual; only its unsolicited text, media and streaming presentation are muted. Structured
approval and clarification controls, direct command/API outcomes and requested
results are not converted into success or discarded. API failure flags, status
codes and usage remain truthful even when diagnostic text is hidden.

Cron `failure_deliver` still selects the destination; the destination's warning
policy determines whether an automatic failure notice is presented there.
Suppressed deliveries are settled without claiming a successful send. Already
admitted deliveries retain their delivery identity and outcome.

Policy is resolved for the owning agent and logical destination. Agent turns
use their turn policy; independent notifications and deferred deliveries evaluate
policy at their own delivery boundary. Already delivered messages are not removed.
Suppression does not fix an underlying failure or add another logging destination.

### Progress bubble cleanup (opt-in)

Tool-progress messages, the "still working…" heartbeat, and status-callback bubbles can also be auto-deleted after the final response lands. Enable per-platform via `display.platforms.<platform>.cleanup_progress`:

```yaml
display:
  platforms:
    telegram:
      cleanup_progress: true
    discord:
      cleanup_progress: true
```

Defaults to `false`. Only platforms whose adapter implements `delete_message` honor the setting (currently Telegram and Discord). Failed runs **skip** cleanup so the bubbles remain as breadcrumbs.

### Mirroring local turns to the platform (opt-in)

When you open a messaging session (say, your Telegram DM) in the **Desktop app**, the TUI, or the
dashboard and continue it there, that surface is the only one that sees the exchange — the
platform's own chat never receives it, so the record on your phone is missing that stretch of
the conversation.

With `mirror_local_turns` on for a platform, Hermes forwards each completed local turn back to
the session's own platform chat: your message as a quote block, then the assistant's reply.

```yaml
display:
  platforms:
    telegram:
      mirror_local_turns: true          # off by default
      mirror_local_turns_silent: true   # send with disable_notification (default)
      mirror_local_turns_4096_split: false
                                        # false: keep one message where possible; past the
                                        #   platform cap the remainder paginates
                                        # true: split into standalone ≤4096 messages
      mirror_local_turns_label: "📲"    # first-line marker; "" hides it
      mirror_local_turns_timestamp: false
                                        # append the local completion time to the marker
      mirror_local_turns_allow_groups: false
                                        # group/channel sessions: off by default (see below)
      mirror_local_turns_attachments: true
                                        # upload user images and reply MEDIA: files
```

Notes:

- Only complete exchanges are mirrored — synthetic activity (compaction notices, auto-continue,
  background-process notes) and silent responses are skipped.
- Delivery goes through the same standalone sender as `hermes send`, so no live gateway
  connection is required. Pending mirrors are persisted in the profile's outbox and drained
  **in order per chat**, with retries and the platform's flood wait, so a restart or a
  transient failure does not leave a silent hole.
- **Group and channel sessions are not mirrored by default.** Quoting a message you typed on the
  desktop into a group would show it to every member; enable `mirror_local_turns_allow_groups`
  only when that is what you want. A row with no stored `chat_type` is treated as non-DM too,
  so legacy sessions need that explicit opt-in as well.
- `mirror_local_turns_attachments` uploads images attached to the local turn and files referenced
  with `MEDIA:` in the reply (up to 10); the markers are removed from the text.
- Mirrored sends are silent by default, so a phone that already followed along on the desktop
  is not pinged twice.
- Mirroring copies your local messages and attachments into the platform chat — enable it only
  for sessions whose content you want to appear there.

## Next Steps

- [Telegram Setup](telegram.md)
- [Discord Setup](discord.md)
- [Slack Setup](slack.md)
- [Google Chat Setup](google_chat.md)
- [WhatsApp Setup](whatsapp.md)
- [WhatsApp Business Cloud API Setup](whatsapp-cloud.md)
- [Signal Setup](signal.md)
- [SMS (Twilio)](sms.md) (Hermes Labs plugin)
- [Email Setup](email.md)
- [Home Assistant Integration](homeassistant.md) (plugin catalog)
- [Mattermost Setup](mattermost.md)
- [Matrix Setup](matrix.md)
- [DingTalk](dingtalk.md) (Hermes Labs plugin)
- [Feishu/Lark](feishu.md) (official plugin)
- [WeCom](wecom.md) (Hermes Labs plugin)
- [WeCom Callback](wecom-callback.md) (Hermes Labs plugin)
- [Weixin (WeChat)](weixin.md) (official plugin, installed by default)
- [BlueBubbles Setup (iMessage)](bluebubbles.md)
- [Photon Setup (iMessage)](photon.md)
- [QQ Bot](qqbot.md) (official plugin, installed by default)
- [Yuanbao](yuanbao.md) (Hermes Labs plugin)
- [Microsoft Teams Setup](teams.md)
- [Teams Meetings Pipeline](teams-meetings.md)
- [Microsoft Graph Webhook Listener](msgraph-webhook.md)
- [LINE Setup](line.md)
- [ntfy Setup](ntfy.md)
- [SimpleX Chat](simplex.md) (Hermes Labs plugin)
- [Open WebUI + API Server](open-webui.md)
- [Raft](raft.md) (Hermes Labs plugin)
- [IRC](irc.md) (Hermes Labs plugin)
- [Buzz Setup](buzz.md)
- [A2A (Agent-to-Agent) Setup](a2a.md)
- [Webhooks](webhooks.mdx)
