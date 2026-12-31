---
sidebar_position: 5
title: "WhatsApp"
description: "Set up Hermes Agent as a WhatsApp bot via the built-in Baileys bridge"
---

# WhatsApp Setup

Hermes connects to WhatsApp through a built-in bridge based on **Baileys**. This works by emulating a WhatsApp Web session — **not** through the official WhatsApp Business API. No Meta developer account or Business verification is required.

> Run `hermes gateway setup` and pick **WhatsApp** for a guided walk-through.

:::tip[Two WhatsApp integrations]
This page is for the **Baileys bridge** — quick to set up, personal accounts, no public URL needed, ban risk.

If you're running a real business bot and want stability, see the **[WhatsApp Business Cloud API guide](./whatsapp-cloud.md)** instead. It's the official Meta-supported path: no account ban risk, but requires a Meta Business account and a public webhook URL.

The two adapters can also run in parallel against different phone numbers if you have a reason to.
:::

:::warning[Unofficial API — Ban Risk]
WhatsApp does **not** officially support third-party bots outside the Business API. Using a third-party bridge carries a small risk of account restrictions. To minimize risk:
- **Use a dedicated phone number** for the bot (not your personal number)
- **Don't send bulk/spam messages** — keep usage conversational
- **Don't automate outbound messaging** to people who haven't messaged first
:::

:::warning[WhatsApp Web Protocol Updates]
WhatsApp periodically updates their Web protocol, which can temporarily break compatibility
with third-party bridges. When this happens, Hermes will update the bridge dependency. If the
bot stops working after a WhatsApp update, pull the latest Hermes version first. A 405 reconnect
loop means WhatsApp refused the WhatsApp Web build, not that the account logged out: see
[WhatsApp Web version](#whatsapp-web-version) before re-pairing.
:::

## Multiple agents [#multiple-profiles]

The host multiplexer can serve a separate paired WhatsApp session for each agent.
Run `hermes -p work whatsapp` to pair a secondary agent, then enable WhatsApp
for that agent. An enabled agent without `creds.json` is skipped with the
`whatsapp_unpaired` status and its pairing command.

An explicit `platforms.whatsapp.extra.bridge_port` takes precedence. Otherwise,
a secondary selects the first free port in 3001 to 3999 that no other agent's
record claims, and saves it in its own `platforms/whatsapp/bridge_port` file for
subsequent starts. Operators can pre-create that file with a port number; delete
it to have a new port allocated. The launch agent uses port 3000 unless it
already has that file (from serving as a secondary), in which case its gateway
and `hermes send --to whatsapp:<chat_id>` both keep using the recorded port.

A secondary adopts a bridge already running on its port only when its own
session pidfile identifies that process (pid, kernel start time, and the port it
was started on), which is
what a gateway crash leaves behind. An unhealthy one is reaped by that same
identity and restarted. Any other process bound on the port is a fatal error
for that agent only. Set `platforms.whatsapp.extra.bridge_port` to a
distinct free port, or stop the process holding it. Other
agents continue running. `hermes gateway status --profile work` reports the
agent's own WhatsApp adapter rather than shared ingress.

Agents that each run their own gateway, rather than one multiplexed gateway,
all use port 3000 unless configured otherwise. Give each one a distinct port in
that agent's `config.yaml`:

```yaml
platforms:
  whatsapp:
    extra:
      bridge_port: 3001        # one distinct port per profile
```

A gateway identifies a running bridge by the session directory the bridge
reports in `/health`. A bridge serving another agent's session is never
adopted and never stopped: the second agent's WhatsApp fails to start with
`whatsapp_bridge_foreign_session`, naming the port and the other session. A
process that holds the port but does not answer `/health` in time is left
running too, and WhatsApp fails with the retryable
`whatsapp_bridge_unresponsive`. `hermes send --to whatsapp:<chat_id>` and cron
delivery check the same field and send nothing through another agent's bridge
or through one whose `/health` fails. If you
override `session_path`, keep it distinct per agent, or the agents share one
WhatsApp login. Bridges started by an older Hermes report no session directory
and are restarted once, as after a bridge update.

A bridge left running by a crashed gateway is adopted only when it was started
with the settings this gateway would start one with: DM and group policy,
allowlists, mode, reply prefix, read receipts and the other bridge settings,
plus the bridge's `package.json`. Otherwise it is restarted, without
re-pairing. A bridge with no such record (one started by an older Hermes) is
restarted once.

### Bridge API authentication

The bridge listens on loopback only, but loopback does not identify the caller:
any process on the same machine could otherwise read every inbound message
(`GET /messages`) or send as you (`POST /send`). Each session therefore has a
secret, `platforms/whatsapp/session/.bridge-token` (owner-only, created by the
gateway on first start), and the bridge requires it as a bearer token on every
route. Before adopting a bridge that is already running, the gateway first sends
a challenge to `GET /auth-proof` and adopts the listener only when it proves it
holds the secret, so an impostor that bound the port first never learns the
token. A listener that fails the proof (another agent's bridge, which holds
its own token, or an impostor) is never stopped by port: once this session's
own bridge has been stopped by its pidfile, a listener still holding the port
fails WhatsApp with `whatsapp_bridge_foreign_session`. Every newly spawned
bridge gets a fresh secret. Cron and `hermes send` deliveries read the same
file; they never create it, and a session that has not yet been started by the
gateway reports `No WhatsApp bridge token`. A bridge launched by hand without
`HERMES_WHATSAPP_BRIDGE_TOKEN` refuses to serve.

## Two Modes

| Mode | How it works | Best for |
|------|-------------|----------|
| **Separate bot number** (recommended) | Dedicate a phone number to the bot. People message that number directly. | Clean UX, multiple users, lower ban risk |
| **Personal self-chat** | Use your own WhatsApp. You message yourself to talk to the agent. | Quick setup, single user, testing |

---

## Prerequisites

- **Node.js v20+** and **npm** — the WhatsApp bridge runs as a Node.js process
- **A phone with WhatsApp** installed (for scanning the QR code)

Ordinary QR pairing does not need a browser. Accounts that require passkey verification
also need an installed Chrome or Edge browser with access to that account's passkey.

---

## Step 1: Run the Setup Wizard

```bash
hermes whatsapp
```

The wizard will:

1. Ask which mode you want (**bot** or **self-chat**)
2. Install bridge dependencies if needed
3. Display a **QR code** in your terminal
4. Wait for you to scan it

**To scan the QR code:**

1. Open WhatsApp on your phone
2. Go to **Settings → Linked Devices**
3. Tap **Link a Device**
4. Point your camera at the terminal QR code

Once paired, the wizard confirms the connection and exits. Your session is saved automatically.

### Accounts requiring a passkey

If WhatsApp requests a passkey after the QR scan, run the interactive setup with
the path to your installed Chrome or Edge executable:

```text
hermes whatsapp --passkey-browser "/absolute/path/to/browser"
```

The path above is a placeholder; replace it with the actual browser executable
on your machine. Setup opens WhatsApp Web in a temporary browser window to
complete its passkey request. Approve the request using your account's passkey.
If setup displays a confirmation code, compare it with your phone and confirm
only if the codes match. The browser closes when the request completes or is
cancelled. Hermes enables WhatsApp only after pairing succeeds.

The temporary window does not inherit your regular Chrome or Edge profile or
its signed-in password manager. Your passkey must be available through the
authentication options that window offers. Availability of phone and OS passkeys,
and real-account WhatsApp acceptance, still need end-to-end validation.

This path needs an interactive terminal and graphical browser on the machine
running setup. It is not available through dashboard onboarding or a headless
SSH session. The browser is needed during passkey pairing, not for normal
messaging after pairing.

:::tip
If the QR code looks garbled, make sure your terminal is at least 60 columns wide and supports
Unicode. You can also try a different terminal emulator.
:::

---

## Step 2: Getting a Second Phone Number (Bot Mode)

For bot mode, you need a phone number that isn't already registered with WhatsApp. Three options:

| Option | Cost | Notes |
|--------|------|-------|
| **Google Voice** | Free | US only. Get a number at [voice.google.com](https://voice.google.com). Verify WhatsApp via SMS through the Google Voice app. |
| **Prepaid SIM** | $5–15 one-time | Any carrier. Activate, verify WhatsApp, then the SIM can sit in a drawer. Number must stay active (make a call every 90 days). |
| **VoIP services** | Free–$5/month | TextNow, TextFree, or similar. Some VoIP numbers are blocked by WhatsApp — try a few if the first doesn't work. |

After getting the number:

1. Install WhatsApp on a phone (or use WhatsApp Business app with dual-SIM)
2. Register the new number with WhatsApp
3. Run `hermes whatsapp` and scan the QR code from that WhatsApp account

---

## Step 3: Configure Hermes

Add the following to your `~/.hermes/.env` file:

```bash
# Required
WHATSAPP_ENABLED=true
WHATSAPP_MODE=bot                          # "bot" or "self-chat"

# Access control — pick ONE of these options:
WHATSAPP_ALLOWED_USERS=15551234567         # Comma-separated phone numbers (with country code, no +)
# WHATSAPP_ALLOWED_USERS=*                 # OR use * to allow everyone
# WHATSAPP_ALLOW_ALL_USERS=true            # OR set this flag instead (same effect as *)
```

:::tip[Allow-all shorthand]
Setting `WHATSAPP_ALLOWED_USERS=*` allows **all** senders (equivalent to `WHATSAPP_ALLOW_ALL_USERS=true`).
This is consistent with [Signal group allowlists](../../reference/environment-variables.md).
To use the pairing flow instead, remove both variables and rely on the
[DM pairing system](../security.md#dm-pairing-system).
:::

Optional behavior settings in `~/.hermes/config.yaml`:

```yaml
unauthorized_dm_behavior: pair

whatsapp:
  unauthorized_dm_behavior: ignore
```

- `unauthorized_dm_behavior: pair` is the global default. Unknown DM senders get a pairing code.
- `whatsapp.unauthorized_dm_behavior: ignore` makes WhatsApp stay silent for unauthorized DMs, which is usually the better choice for a private number.

### Group chats (bot mode)

Groups are gated by **group policy**, not by the DM allowlist. `WHATSAPP_GROUP_POLICY` / `whatsapp.group_policy`
defaults to `pairing`, which forwards nothing from groups. `allowlist` plus `WHATSAPP_GROUP_ALLOWED_USERS` /
`whatsapp.group_allow_from` (comma-separated **group JIDs**, e.g. `120363001234567890@g.us`) admits the listed
groups; `open` admits every group the bot is a member of. The sender is then checked like any other gateway
principal: with `WHATSAPP_ALLOWED_USERS` set, a participant must be on it (or paired) — a sender WhatsApp
addresses by LID matches through the phone number Baileys supplies alongside it, so a first contact with no
`lid-mapping` file yet is not dropped; with no sender allowlist,
`allowlist` trusts the group-JID list alone and admits every participant of a listed group, while `open` still
needs the participant paired or `WHATSAPP_ALLOW_ALL_USERS=true`. By default the bot answers every admitted group
message; set `require_mention: true` / `WHATSAPP_REQUIRE_MENTION=true` to answer only @mentions, replies to the
bot, or slash commands such as `/help` (groups in `free_response_chats` are exempt). Regex wake words go in `mention_patterns`.
A typed mention counts only as a standalone `@<number>` or `@+<number>` with the bot's full number; order numbers,
invoices or emails that contain those digits do not wake it.
A captionless voice note can only match them with `voice_mention_patterns: true`, which transcribes the group
voice note first (off by default: every unaddressed voice note then goes to your speech-to-text provider; the
turn reuses that transcript).

Then start the gateway:

```bash
hermes gateway              # Foreground
hermes gateway install      # Install as a user service
sudo hermes gateway install --system   # Linux only: boot-time system service
```

The gateway starts the WhatsApp bridge automatically using the saved session.

### Environment variables

Set these in the agent's `.env`. Most also have a `config.yaml` key under `whatsapp:` (for example `require_mention`, `reply_prefix`, `send_read_receipts`, `web_version`).

| Variable | Default | Description |
|----------|---------|-------------|
| `WHATSAPP_ENABLED` | — | Enable the WhatsApp platform |
| `WHATSAPP_MODE` | `self-chat` | `bot` (separate number) or `self-chat` |
| `WHATSAPP_ALLOWED_USERS` | — | Comma-separated phone numbers allowed to message the bot, or `*` |
| `WHATSAPP_ALLOW_ALL_USERS` | `false` | Allow every sender |
| `WHATSAPP_DM_POLICY` | `pairing` | DM admission policy |
| `WHATSAPP_GROUP_POLICY` | `pairing` | Group admission policy: `pairing`, `allowlist` or `open` |
| `WHATSAPP_GROUP_ALLOWED_USERS` | — | Comma-separated group JIDs admitted by `allowlist` (`WHATSAPP_GROUP_ALLOW_FROM` is accepted too) |
| `WHATSAPP_REQUIRE_MENTION` | `false` | In groups, answer only @mentions, replies to the bot, or slash commands such as `/help` |
| `WHATSAPP_MENTION_PATTERNS` | — | JSON array of regex wake words for groups |
| `WHATSAPP_FREE_RESPONSE_CHATS` | — | Comma-separated group JIDs exempt from the mention requirement |
| `WHATSAPP_REPLY_PREFIX` | `☤ **Hermes Agent**` header | Prefix on every reply; empty disables it |
| `WHATSAPP_SEND_READ_RECEIPTS` | `false` | Mark accepted inbound messages as read (blue ticks) |
| `WHATSAPP_WEB_VERSION` | automatic | Pin the WhatsApp Web build (see [WhatsApp Web version](#whatsapp-web-version)) |
| `WHATSAPP_FORWARD_OWNER_MESSAGES` | `false` | Bot mode: forward messages you type from the linked phone in allowlisted chats to Hermes as owner messages, instead of dropping them |
| `WHATSAPP_MAX_MESSAGE_LENGTH` | `4096` | Characters per outgoing chunk |
| `WHATSAPP_CHUNK_DELAY_MS` | `300` | Delay between chunks of a long reply |
| `WHATSAPP_SEND_TIMEOUT_MS` | `60000` | Per-message send timeout in the bridge |
| `WHATSAPP_NPM_INSTALL_TIMEOUT` | `300` | Seconds allowed for the bridge's first `npm install` |
| `WHATSAPP_DEBUG` | `false` | Log raw message events to `bridge.log` |

### Sending from scripts with @mentions

`hermes send` can mention group participants natively. Repeat `--mention` for each person (a phone number or participant JID) and include the matching `@<number>` near the start of the text:

```bash
hermes send --to whatsapp:120363001234567890@g.us --mention 15551234567 "@15551234567 the build is green"
```

`--mention` works only for WhatsApp targets.

---

## Read-only live self-chat identity (internal callers)

`GET /api/messaging/whatsapp/identity` is a protected dashboard management API,
not a public WhatsApp or tenant-authentication endpoint. The concrete downstream
use case is sensitive self-chat delivery by internal services in issue #130469;
Reciclajes is the external consumer identified by the reporter in PR #130478.
No dashboard widget or Reciclajes integration is added here.

Use the existing dashboard session-token header (`X-Hermes-Session-Token`) or
its equivalent bearer authentication; deployments with the dashboard OAuth gate
must also satisfy that gate. Do not expose a management credential to tenants.

The response contains `connected`, `account_id`, `account_name`, `account_phone`
and `reason`. Identity is returned only when **all** of the following hold:

- the profile's gateway is running and its WhatsApp adapter reports `connected`;
- the setup mode is `self-chat`;
- the credentials in the session directory the adapter actually serves
  (`platforms.whatsapp.extra.session_path`, else the default session directory)
  carry a phone-addressable `@s.whatsapp.net` JID (7–15 ASCII digits, nonzero
  first digit, optional numeric device suffix);
- the bridge serving that same session directory answers its authenticated
  `/health` with `status: connected` and names that directory as its `session`.
  Adapter state alone is not enough: the adapter proceeds after a 30-second
  connection timeout, so a running gateway with an offline transport returns
  no identity.

Otherwise `connected` is false, all three identity fields are null, and
`reason` names the first failed check (`adapter_not_connected`,
`bridge_endpoint_unresolved`, `bridge_token_missing`, `bridge_unreachable`,
`bridge_unauthenticated`, `bridge_foreign_session`, `bridge_disconnected`,
`bridge_no_health`); `reason` is null when connected. This includes stored
credentials that remain after the gateway stops, a LID-only ID, and a
`creds.json` that is valid JSON but not an object. The call does not create,
cancel, or supersede onboarding sessions.

Without `profile`, the route reads the dashboard process's scoped profile.
An authenticated management caller may explicitly select an existing profile
with `?profile=worker`; dashboard `fetchJSON` attaches the management switcher's
selection. This follows existing management API semantics, rather than the
active-profile-only alternative described in #130469. A session token grants
management access, **not per-tenant profile authorization**: external services
must bind the target profile on their trusted side, never accept a tenant's
arbitrary profile parameter, and validate the returned phone against their
expected recipient before sending. This probe is a snapshot, not a delivery
lease or a guarantee that the account cannot change before delivery.

The onboarding payload intentionally differs: a connected LID-only pairing can
retain its raw `account_id` and name, but `account_phone` is null. Inbound gateway
LID resolution is unchanged.

---

## Session Persistence

The Baileys bridge saves its session under `~/.hermes/platforms/whatsapp/session`. This means:

- **Sessions survive restarts** — you don't need to re-scan the QR code every time
- The session data includes encryption keys and device credentials
- **Do not share or commit this session directory** — it grants full access to the WhatsApp account
- Hermes keeps the directory owner-only (`0700`) and has the bridge write its key files and `bridge.log` (which carries the QR pairing payloads) as `0600`. Managed (NixOS/systemd) installs and containers keep the modes their service umask or mount sets, so restrict those yourself

---

## Re-pairing

If the session breaks (phone reset, WhatsApp update, manually unlinked), you'll see connection
errors in the gateway logs. To fix it:

```bash
hermes whatsapp
```

This generates a fresh QR code. Scan it again and the session is re-established. The gateway
handles **temporary** disconnections (network blips, phone going offline briefly) automatically
with reconnection logic.

---

## WhatsApp Web version

The bridge connects as a WhatsApp Web client and has to present a WhatsApp Web build that WhatsApp
still accepts. By default it looks the build up on every connect: it asks both Baileys' published
version and web.whatsapp.com and uses the newer one. When neither answers, it reuses the newest
build it already saw in this run, and before any answer it falls back to the build bundled with
Baileys, which WhatsApp is the most likely to refuse.

When WhatsApp refuses the build, the connection closes with **405**. A 405 is not a logout, and
Hermes never deletes the session for it:

- **Gateway:** `bridge.log` names the build and where it came from on every connect and every 405
  (`WhatsApp refused WhatsApp Web 2.3000.1023456789 (automatic lookup) (405, 3 in a row)`); the
  source also says when the build is the last lookup answer or Baileys' bundled build because no
  version source answered.
  Consecutive 405s back off from 3 seconds up to 5 minutes between attempts, each one looking the
  build up again, so the bridge recovers by itself once a source reports the new build. The
  bridge's `/health` reports `waVersion`, `waVersionSource` and `versionRefusals`.
- **Pairing** (`hermes whatsapp`, dashboard): stops at once with WhatsApp's close code and the build
  it tried, instead of waiting for a QR that never comes.

If automatic resolution keeps getting 405, update Hermes first (`hermes update`). As an emergency
control you can pin the build in the agent's `config.yaml`:

```yaml
# ~/.hermes/config.yaml (or ~/.hermes/profiles/<name>/config.yaml)
whatsapp:
  web_version: "2.3000.1023456789"   # three dot-separated numbers; "" or absent = automatic
```

- The pin wins over automatic resolution and skips the lookups, so it also works while every
  version host is unreachable. It is read wherever config.yaml can hold a WhatsApp setting
  (`whatsapp:`, `platforms.whatsapp`, `gateway.platforms.whatsapp`, each with or without
  `extra:`), with the gateway's precedence: a value under `platforms.whatsapp.extra` wins.
  Pairing and the gateway always read the same value.
- It belongs to that agent only: other agents keep their own value or automatic resolution.
- A malformed value stops the WhatsApp connection (gateway status `whatsapp_web_version_invalid`)
  or pairing with an error naming the expected format. Nothing connects with a guessed build.
- Changes reach the gateway bridge on the next gateway restart (`hermes gateway restart`) and
  pairing on the next `hermes whatsapp` or dashboard pairing run.
- A pin goes stale the next time WhatsApp raises its minimum build. Remove it once automatic
  resolution connects again.

---

## Voice Messages

Hermes supports voice on WhatsApp:

- **Incoming:** Voice messages (`.ogg` opus) are automatically transcribed using the configured STT provider: local transcription (the default, no key), Groq Whisper (`GROQ_API_KEY`), or OpenAI Whisper (`VOICE_TOOLS_OPENAI_KEY`)
- **Outgoing:** TTS responses are sent as MP3 audio file attachments
- Agent responses are prefixed with "☤ **Hermes Agent**" by default. You can customize or disable this in `config.yaml`:

```yaml
# ~/.hermes/config.yaml
whatsapp:
  reply_prefix: ""                          # Empty string disables the header
  # reply_prefix: "🤖 *My Bot*\n──────\n"  # Custom prefix (supports \n for newlines)
  send_read_receipts: false                 # Mark accepted inbound messages as read (blue ticks)
```

When `send_read_receipts` is `true`, the adapter marks policy-accepted inbound messages as read after DM/group/mention filtering passes. Rejected messages (e.g., from non-allowlisted senders) are not marked read. Disabled by default for privacy. Changing this setting, like any other bridge setting (DM and group policy, allowlists, mention settings, mode, `reply_prefix`, `web_version`, debug, owner-message forwarding, message length, chunk delay, send timeout, the media cache directories) or the bridge's `package.json`, restarts the bridge subprocess on the next connection, without re-pairing.

Delivery and read status of the messages Hermes sends is logged to `gateway.log`, one line per status change (`server_ack`, `delivered`, `read`, `played`, or `error` with WhatsApp's error code). In groups, each recipient's receipt is its own line with `recipient=`. Messages typed by a person on the linked phone are not logged.

```
[WhatsApp] WhatsApp delivery status: message=3EB0A1 chat=15551234567@s.whatsapp.net status=read at=1760000000
```

---

## Message Formatting & Delivery

WhatsApp supports **streaming (progressive) responses** — the bot edits its message in real-time as the AI generates text, just like Discord and Telegram. Internally, WhatsApp is classified as a TIER_MEDIUM platform for delivery capabilities.

### Chunking

Long responses are automatically split into multiple messages at **4,096 characters** per chunk (WhatsApp's practical display limit). You don't need to configure anything — the gateway handles splitting and sends chunks sequentially.

### WhatsApp-Compatible Markdown

Standard Markdown in AI responses is automatically converted to WhatsApp's native formatting:

| Markdown | WhatsApp | Renders as |
|----------|----------|------------|
| `**bold**` | `*bold*` | **bold** |
| `~~strikethrough~~` | `~strikethrough~` | ~~strikethrough~~ |
| `# Heading` | `*Heading*` | Bold text (no native headings) |
| `[link text](url)` | `link text (url)` | Inline URL |

Code blocks and inline code are preserved as-is since WhatsApp supports triple-backtick formatting natively.

### Tool Progress

When the agent calls tools (web search, file operations, etc.), WhatsApp displays real-time progress indicators showing which tool is running. This is enabled by default — no configuration needed.

### Native Polls, Clarify-as-Poll, and Locations

The Baileys-bridge adapter (bot mode) supports several native WhatsApp message types:

- **Polls** — the agent can send a native WhatsApp poll (question + options) via the bridge's `/send-poll` endpoint. Poll votes flow back into the conversation.
- **Clarify questions as polls** — when the agent asks a multiple-choice clarify question, it's rendered as a native single-select poll; tapping an option answers the question. If the poll fails to send, the adapter falls back to a plain text question. Approval prompts are **never** mapped onto polls — polls are only used for genuine multiple-choice clarifies.
- **Location pins** — the agent can send a native location pin (latitude/longitude, optional name/address) via `/send-location`, and incoming shared locations (including live locations) are delivered to the agent as location messages.

All of this works out of the box in bot (Baileys) mode; no configuration needed.

### Message Batching (Debounce)

WhatsApp delivers each message individually, so a rapid burst (forwarded batches, paste-splits, multi-line text) would otherwise trigger a separate agent invocation per fragment — wasting tokens and producing several disjointed replies. The adapter buffers successive text messages from the same sender in the same chat and dispatches them as one combined request after a short quiet period (default **0.3s**, extended to **1s** for very long fragments; capped at 2s / 4s). Tune via `config.yaml`:

```yaml
# ~/.hermes/config.yaml
gateway:
  platforms:
    whatsapp:
      extra:
        text_batch_delay_seconds: 0.3         # quiet period before flushing a batch (max 2.0)
        text_batch_split_delay_seconds: 1.0   # extended delay near the split threshold (max 4.0)
```

Set `text_batch_delay_seconds: 0` to dispatch each message immediately (disables batching).

### Quoted Replies

Replying to (quoting) an earlier message gives the agent the quoted text as context. Quoting an image, voice note, video or document also attaches that file to the turn, so "what is this?" under a quoted image works — whether the attachment came from another person or from the bot itself (a cron-delivered chart, a generated image). WhatsApp only ships a thumbnail stub with a quote, so the file is resolved from the bridge's download cache (inbound media, in-memory for the bridge's lifetime) or from a local index of the bot's own sends (last 1000 messages); quotes of anything older arrive without the attachment.

---

## Customer-facing bot

Defaults assume the people on the allowlist are you and your team. If the bot number answers
customers (`WHATSAPP_ALLOWED_USERS=*`, `WHATSAPP_ALLOW_ALL_USERS=true`, or a list of customer
numbers), everyone on the allowlist is trusted the same way, so harden the gateway before going
live:

```yaml
# ~/.hermes/config.yaml
display:
  platforms:
    whatsapp:
      tool_progress: "off"              # or "log": no tool-progress bubbles in the chat
      interim_assistant_messages: false # no mid-turn commentary, only the final reply

platforms:
  whatsapp:
    home_channel:                       # or WHATSAPP_HOME_CHANNEL in ~/.hermes/.env
      platform: whatsapp
      chat_id: "15551234567@s.whatsapp.net"   # your operator chat, not a customer's
      name: Operator
    extra:
      allow_admin_from:                 # only these senders may run admin slash commands
        - "15551234567@s.whatsapp.net"
      group_allow_admin_from:           # same, for group chats (DM admins are not group admins)
        - "15551234567@s.whatsapp.net"
      # user_allowed_commands: [new]    # optional: commands customers may still run
```

- **`tool_progress`** defaults to `new` on WhatsApp, so customers see each tool the agent runs.
- **`interim_assistant_messages`** defaults to `true`, so customers see the agent's mid-turn commentary.
- **Home channel:** without one, every sender's first message in a new session (a new customer, or
  anyone after `/new`) gets a "type /sethome" prompt, and any sender who runs `/sethome` takes over
  cron and notification delivery. Set it to your own chat.
- **`allow_admin_from`** (DMs) and **`group_allow_admin_from`** (groups) turn on [slash-command access control](../../reference/slash-commands.md#permissions-and-adminuser-split):
  customers keep only `/help` and `/whoami` (plus anything in `user_allowed_commands`), can't run
  `/sethome`, and never get the `/sethome` prompt. Send `/whoami` from your own phone to get the
  exact ID to list.

`hermes whatsapp` prints a warning pointing here when bot mode allows everyone and no home channel is set.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| **QR code not scanning** | Ensure terminal is wide enough (60+ columns). Try a different terminal. Make sure you're scanning from the correct WhatsApp account (bot number, not personal). |
| **Pairing stops with "WhatsApp closed the connection before linking (405 …)"** | WhatsApp refused the connection before showing a QR (405 usually means it rejected this WhatsApp Web build). Run `hermes whatsapp` again; if it repeats, run `hermes update` and retry, or pin a current build with [`whatsapp.web_version`](#whatsapp-web-version). |
| **`bridge.log` repeats "WhatsApp refused WhatsApp Web … (405 …)"** | The session is fine; do not re-pair. Run `hermes update`, or pin a current build with [`whatsapp.web_version`](#whatsapp-web-version) and restart the gateway. |
| **QR code expires** | QR codes refresh every ~20 seconds. If it times out, restart `hermes whatsapp`. |
| **Session not persisting** | Check that `~/.hermes/platforms/whatsapp/session` exists and is writable. If containerized, mount it as a persistent volume. |
| **Logged out unexpectedly** | WhatsApp unlinks devices after long inactivity. Keep the phone on and connected to the network, then re-pair with `hermes whatsapp` if needed. |
| **Bridge crashes or reconnect loops** | Restart the gateway and update Hermes. For a 405 loop see [WhatsApp Web version](#whatsapp-web-version); re-pair only if the log says the session logged out. |
| **Bot stops working after WhatsApp update** | Update Hermes to get the latest bridge version. Re-pair only if the log says the session logged out. |
| **`bridge.log` says "WhatsApp cannot decrypt incoming messages … (Bad MAC)"** | The socket is up but the paired session no longer decrypts what contacts send (repeated `Bad MAC` / `No session record` with no successful decrypt since). The dashboard and desktop app show WhatsApp as `retrying` with this message, and the bridge's `/health` reports `healthy: false` with a `decrypt` block. Re-pair from the dashboard or run `hermes whatsapp`; the warning clears by itself if a message decrypts again. |
| **macOS: "Node.js not installed" but node works in terminal** | launchd services don't inherit your shell PATH. Run `hermes gateway install` to re-snapshot your current PATH into the plist, then `hermes gateway start`. See the [Gateway Service docs](./index.md#macos-launchd) for details. |
| **Messages not being received** | Verify `WHATSAPP_ALLOWED_USERS` includes the sender's number (with country code, no `+` or spaces), or set it to `*` to allow everyone. Set `WHATSAPP_DEBUG=true` in `.env` and restart the gateway to see raw message events in `bridge.log`. |
| **Bot replies to strangers with a pairing code** | Set `whatsapp.unauthorized_dm_behavior: ignore` in `~/.hermes/config.yaml` if you want unauthorized DMs to be silently ignored instead. |

---

## Security

:::warning
**Configure access control** before going live. Set `WHATSAPP_ALLOWED_USERS` with specific
phone numbers (including country code, without the `+`), use `*` to allow everyone, or set
`WHATSAPP_ALLOW_ALL_USERS=true`. Without any of these, the gateway **denies all incoming
messages** as a safety measure.
:::

By default, unauthorized DMs still receive a pairing code reply. If you want a private WhatsApp number to stay completely silent to strangers, set:

```yaml
whatsapp:
  unauthorized_dm_behavior: ignore
```

- The `~/.hermes/platforms/whatsapp/session` directory contains full session credentials — protect it like a password
- Set file permissions: `chmod 700 ~/.hermes/platforms/whatsapp/session`
- Use a **dedicated phone number** for the bot to isolate risk from your personal account
- If you suspect compromise, unlink the device from WhatsApp → Settings → Linked Devices
- Phone numbers in logs are partially redacted, but review your log retention policy
