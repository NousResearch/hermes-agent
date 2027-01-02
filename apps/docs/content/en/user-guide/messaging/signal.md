---
sidebar_position: 6
title: "Signal"
description: "Set up Hermes Agent as a Signal messenger bot via signal-cli daemon"
---

# Signal Setup

Hermes connects to Signal through the [signal-cli](https://github.com/AsamK/signal-cli) daemon running in HTTP mode. The adapter streams messages in real-time via SSE (Server-Sent Events) and sends responses via JSON-RPC.

Signal is the most privacy-focused mainstream messenger — end-to-end encrypted by default, open-source protocol, minimal metadata collection. This makes it ideal for security-sensitive agent workflows.

:::info[No New Python Dependencies]
The Signal adapter uses `httpx` (already a core Hermes dependency) for all communication. No additional Python packages are required. You just need signal-cli installed externally.
:::

---

## Prerequisites

- **signal-cli** — Java-based Signal client ([GitHub](https://github.com/AsamK/signal-cli))
- **Java 25+** for the [JVM build](https://github.com/AsamK/signal-cli#installation). The Linux native build runs without Java.
- **A phone number** with Signal installed (for linking as a secondary device), or a numberless Signal account for the same linking flow

### Installing signal-cli

```bash
# macOS
brew install signal-cli

# Linux (download latest release)
VERSION=$(curl -Ls -o /dev/null -w %{url_effective} \
  https://github.com/AsamK/signal-cli/releases/latest | sed 's/^.*\/v//')
curl -L -O "https://github.com/AsamK/signal-cli/releases/download/v${VERSION}/signal-cli-${VERSION}.tar.gz"
sudo tar xf "signal-cli-${VERSION}.tar.gz" -C /opt
sudo ln -sf "/opt/signal-cli-${VERSION}/bin/signal-cli" /usr/local/bin/
```

On Linux you can instead install the GraalVM native build
(`signal-cli-${VERSION}-Linux-native.tar.gz` from the same release page),
which needs no Java runtime at all. The JVM tarball above plus a Java 25+
JRE remains the fallback when no native build exists for your architecture.

:::caution
signal-cli is **not** in apt or snap repositories. The Linux install above downloads directly from [GitHub releases](https://github.com/AsamK/signal-cli/releases).

The signal-cli 0.14.x JVM builds require Java 25 or newer. Distro-packaged
Java 21 fails with `UnsupportedClassVersionError`, and older signal-cli 0.13.x
builds are rejected by Signal's servers as deprecated.
:::

If your distro does not ship Java 25 yet, install a current JRE explicitly and
point the daemon at it:

```bash
sudo mkdir -p /opt/java
case "$(uname -m)" in
  x86_64|amd64) ARCH=x64 ;;
  aarch64|arm64) ARCH=aarch64 ;;
  *) ARCH= ;;
esac
: "${ARCH:?Unsupported architecture $(uname -m): install a Java 25+ JRE manually}"
curl -fsSL "https://api.adoptium.net/v3/binary/latest/25/ga/linux/${ARCH}/jre/hotspot/normal/eclipse?project=jdk" \
  | sudo tar xz -C /opt/java
sudo ln -sf /opt/java/jdk-25* /opt/java/current
export JAVA_HOME=/opt/java/current
```

For a systemd service, set `Environment=JAVA_HOME=/opt/java/current` so
signal-cli does not fall back to an older system JRE.

:::warning[Use the native signal-cli HTTP daemon]
Hermes currently speaks to signal-cli's native `--http` daemon. Do not
substitute the popular `bbernhard/signal-cli-rest-api` Docker image unless your
Hermes version explicitly documents support for it. That image exposes a
different REST API (`/v1/about`, `/v2/send`, `/v1/health`, and different event
payloads) and is not compatible with the native-daemon adapter, even if a reverse
proxy makes the health check look green.
:::

---

## Step 1: Link Your Signal Account

Signal-cli works as a **linked device** — like WhatsApp Web, but for Signal. Your phone stays the primary device.

```bash
# Generate a linking URI (displays a QR code or link)
signal-cli link -n "HermesAgent"
```

1. Open **Signal** on your phone
2. Go to **Settings → Linked Devices**
3. Tap **Link New Device**
4. Scan the QR code or enter the URI

Linking works the same for a numberless (Signal Login) account as for a
phone-number account: signal-cli becomes a secondary device and your phone
stays primary. Registering standalone is the alternative only when the phone
app is not needed anymore — `signal-cli -a ACCOUNT register` unregisters any
existing client for that number, and recovering a numberless account as
primary (`signal-cli -a ACI register --recovery-key RECOVERY_KEY`) unregisters
the phone app.

A numberless account has no phone number to configure. Use its ACI (Account ID)
for `--account` in Step 2 and for `SIGNAL_ACCOUNT` in Step 3.

---

## Step 2: Start the signal-cli Daemon

```bash
# Replace +1234567890 with your Signal phone number (E.164 format)
signal-cli --account +1234567890 daemon --http 127.0.0.1:8080
```

:::tip
Keep this running in the background. You can use `systemd`, `tmux`, `screen`, or run it as a service.
:::

Verify it's running:

```bash
curl -sS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/api/v1/check
# Expect 200 even with an empty body. Use signal-cli --version to check the version.
```

---

## Step 3: Configure Hermes

The easiest way:

```bash
hermes gateway setup
```

Select **Signal** from the platform menu. The wizard will:

1. Check if signal-cli is installed
2. Prompt for the HTTP URL (default: `http://127.0.0.1:8080`)
3. Test connectivity to the daemon
4. Ask for your account phone number
5. Configure allowed users and access policies

### Manual Configuration

Add to `~/.hermes/.env`:

```bash
# Required
SIGNAL_HTTP_URL=http://127.0.0.1:8080
SIGNAL_ACCOUNT=+1234567890

# Security (recommended)
SIGNAL_ALLOWED_USERS=+1234567890,+0987654321    # Comma-separated E.164 numbers or UUIDs

# Optional
SIGNAL_GROUP_ALLOWED_USERS=groupId1,groupId2     # Enable groups (omit to disable, * for all)
SIGNAL_HOME_CHANNEL=+1234567890                  # Default delivery target for cron jobs
SIGNAL_REQUIRE_MENTION=false                     # true = in groups, answer only when the bot is @mentioned
SIGNAL_REACTIONS=true                            # false = no 👀 / outcome reactions on incoming messages
SIGNAL_IGNORE_STORIES=true                       # false = also process Signal story messages
```

Then start the gateway:

```bash
hermes gateway              # Foreground
hermes gateway install      # Install as a user service
sudo hermes gateway install --system   # Linux only: boot-time system service
```

---

## Access Control

### DM Access

DM access follows the same pattern as all other Hermes platforms:

1. **`SIGNAL_ALLOWED_USERS` set** → only those users can message
2. **No allowlist set** → unknown users get a DM pairing code (approve via `hermes pairing approve signal CODE`)
3. **`SIGNAL_ALLOW_ALL_USERS=true`** → anyone can message (use with caution)

With an allowlist set, DMs from unknown users are ignored by default — DM
pairing codes are only issued when no allowlist is configured.

Signal's Phone Number Privacy can expose inbound DMs by ACI UUID instead of by
E.164 phone number. If a trusted sender is rejected with a log line such as
`Unauthorized user: 00000000-aaaa-bbbb-cccc-000000000000 (DisplayName) on signal`,
add that UUID to `SIGNAL_ALLOWED_USERS` alongside the phone number:

```bash
SIGNAL_ALLOWED_USERS=+1234567890,+0987654321,00000000-aaaa-bbbb-cccc-000000000000
```

### Group Access

Group access is controlled by the `SIGNAL_GROUP_ALLOWED_USERS` env var:

| Configuration | Behavior |
|---------------|----------|
| Not set (default) | All group messages are ignored. The bot only responds to DMs. |
| Set with group IDs | Only listed groups are monitored (e.g., `groupId1,groupId2`). |
| Set to `*` | The bot responds in any group it's a member of. |

In an allowed group the bot answers every message by default. Set `SIGNAL_REQUIRE_MENTION=true` (or `require_mention: true` under `platforms.signal.extra` in `config.yaml`) to answer only messages that @mention it.

---

## Features

### Attachments

The adapter supports sending and receiving media in both directions.

**Incoming** (user → agent):

- **Images** — PNG, JPEG, GIF, WebP (auto-detected via magic bytes)
- **Audio** — MP3, OGG, WAV, M4A (voice messages transcribed if Whisper is configured)
- **Documents** — PDF, ZIP, and other file types

**Outgoing** (agent → user):

The agent can send media files via `MEDIA:` tags in responses. The following delivery methods are supported:

- **Images** — `send_multiple_images` and `send_image_file` send PNG, JPEG, GIF, WebP as native Signal attachments
- **Voice** — `send_voice` sends audio files (OGG, MP3, WAV, M4A, AAC) as attachments
- **Video** — `send_video` sends MP4 video files
- **Documents** — `send_document` sends any file type (PDF, ZIP, etc.)

All outgoing media goes through Signal's standard attachment API. Unlike some platforms, Signal does not distinguish between voice messages and file attachments at the protocol level.

Attachment size limit: **100 MB** (both directions).
:::warning
**Signal servers will rate-limit attachment uploads**, the adapter uses a scheduler for multiple image sending that batches images in groups of 32 and throttles uploads to match the Signal server policy.
:::

### Native Formatting, Reply Quotes, and Reactions

Signal messages render with **native formatting** instead of literal markdown characters. The adapter converts markdown (`**bold**`, `*italic*`, `` `code` ``, `~~strike~~`, `||spoiler||`, headings) into Signal `bodyRanges` so the text shows up with real styling on the recipient's client rather than as visible `**` / `` ` `` characters.

**Reply quotes.** When Hermes replies to a specific message, it now posts a native reply that quotes the original — same UI affordance Signal users see when they use "Reply" themselves. This is automatic for replies generated in response to an inbound message.

**Reactions.** The agent can react to messages via the standard reaction API; reactions surface in Signal as emoji reactions on the referenced message rather than as extra text.

None of this requires additional config — it ships on by default in recent signal-cli builds. If your `signal-cli` version is too old, Hermes falls back to plaintext delivery and logs a one-time warning.

### Long Messages

Signal caps a single message at **8,000 characters**. Hermes splits longer responses into numbered chunks (`(1/3)`, `(2/3)`, …) automatically instead of truncating them. This applies to every delivery path — live conversation replies, cron job deliveries, `hermes send`, and MCP `send_message` calls — and native formatting (bold, italic, code, spoilers) is preserved across chunk boundaries.

### Typing Indicators

The bot sends typing indicators while processing messages, refreshing every 8 seconds.

### Tool Progress Display

Signal does not support editing already-sent messages. Hermes therefore suppresses gateway tool-progress bubbles on Signal, even when `/verbose` is enabled and saves a non-`off` mode for the platform.

You can still see tool activity in the CLI, and final Signal replies can include normal assistant output. If you need live per-tool progress in chat, use a messaging platform with message editing support.

### Phone Number Redaction

All phone numbers are automatically redacted in logs:
- `+15551234567` → `+155****4567`
- This applies to both Hermes gateway logs and the global redaction system

### Note to Self (Single-Number Setup)

If you run signal-cli as a **linked secondary device** on your own phone number (rather than a separate bot number), you can interact with Hermes through Signal's "Note to Self" feature.

Just send a message to yourself from your phone — signal-cli picks it up and Hermes responds in the same conversation.

**How it works:**
- "Note to Self" messages arrive as `syncMessage.sentMessage` envelopes
- The adapter detects when these are addressed to the bot's own account and processes them as regular inbound messages
- Echo-back protection (sent-timestamp tracking) prevents infinite loops — the bot's own replies are filtered out automatically

**No extra configuration needed.** This works automatically as long as `SIGNAL_ACCOUNT` matches your phone number.

### Health Monitoring

The adapter monitors the SSE connection and automatically reconnects if:
- The connection drops (with exponential backoff: 2s → 60s)
- No activity is detected for 120 seconds (pings signal-cli to verify)

On reconnect the adapter sends `Last-Event-ID`, so a signal-cli daemon that keeps an event buffer (recent releases
keep the last 1000 events) first replays the messages that arrived while the stream was down. Older daemons ignore
the header and only new messages are delivered.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| **"Cannot reach signal-cli"** during setup | Ensure signal-cli daemon is running: `signal-cli --account +YOUR_NUMBER daemon --http 127.0.0.1:8080` |
| **HTTP rejection through an SSH loopback tunnel** | Use the same explicit port for the local forward, the remote loopback listener, and Hermes' Signal HTTP URL (`SIGNAL_HTTP_URL`), for example `ssh -L 18080:127.0.0.1:18080 ...`, `daemon --http 127.0.0.1:18080` and `SIGNAL_HTTP_URL=http://127.0.0.1:18080`. signal-cli 0.14.4 validates an explicit HTTP authority port against the daemon's listener port. If the port is occupied locally, choose another port on both ends rather than overriding the Host header or widening the listener's bind address. |
| **Messages not received** | Check that `SIGNAL_ALLOWED_USERS` includes the sender's E.164 phone number or ACI UUID. |
| **"signal-cli not found on PATH"** | Install signal-cli and ensure it's in your PATH. Do not substitute `bbernhard/signal-cli-rest-api` unless your Hermes version explicitly documents support for it. |
| **`UnsupportedClassVersionError` on startup** | Install Java 25+ and set `JAVA_HOME` for the signal-cli daemon. |
| **`Verify error: StatusCode: 499` / `DeprecatedVersionException`** | Upgrade to signal-cli 0.14.x or newer. Older clients are rejected by Signal's servers. |
| **`409 AlreadyVerifiedException` during registration** | For an existing account, use `signal-cli link`. **Never delete an active account to clear this error.** For a new bot number stuck after interrupted registration, the [reporter](https://github.com/NousResearch/hermes-agent/issues/31674) completed registration on the phone, [permanently deleted the temporary account](https://support.signal.org/hc/en-us/articles/360007061192-Delete-Account) in the app, then retried registration with a fresh CAPTCHA. |
| **`RATE_LIMIT_FAILURE` on the first message to a new recipient** | Signal can rate-limit a new account that starts conversations, with `retryAfterSeconds` as high as `86400` (24 hours). Let the recipient message the bot first, or wait out `retryAfterSeconds` and retry once. |
| **`updateAccount`, `updateProfile` or `listDevices` hangs** | The running daemon holds the account lock, so a second `signal-cli` process waits for it. Stop the daemon, run the command, then start the daemon again. |
| **Connection keeps dropping** | Check signal-cli logs for errors. For the JVM build, verify the daemon uses Java 25+. |
| **Gateway starts before signal-cli after reboot** | Add a systemd drop-in that waits for `http://127.0.0.1:8080/api/v1/check`, or rely on the gateway reconnect watcher to recover after startup. |
| **Group messages ignored** | Configure `SIGNAL_GROUP_ALLOWED_USERS` with specific group IDs, or `*` to allow all groups. |
| **Bot responds to no one** | Configure `SIGNAL_ALLOWED_USERS`, use DM pairing, or explicitly allow all users through gateway policy if you want broader access. |
| **Duplicate messages** | Ensure only one signal-cli instance is listening on your phone number |

---

## Security

:::warning
**Always configure access controls.** The bot has terminal access by default. Without `SIGNAL_ALLOWED_USERS` or DM pairing, the gateway denies all incoming messages as a safety measure.
:::

- Phone numbers are redacted in all log output
- Use DM pairing or explicit allowlists for safe onboarding of new users
- Keep groups disabled unless you specifically need group support, or allowlist only the groups you trust
- Signal's end-to-end encryption protects message content in transit
- The signal-cli session data in `~/.local/share/signal-cli/` contains account credentials — protect it like a password

---

## Environment Variables Reference

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `SIGNAL_HTTP_URL` | Yes | — | signal-cli HTTP endpoint |
| `SIGNAL_ACCOUNT` | Yes | — | Bot phone number (E.164) or ACI for a numberless account |
| `SIGNAL_ALLOWED_USERS` | No | — | Comma-separated phone numbers/UUIDs |
| `SIGNAL_GROUP_ALLOWED_USERS` | No | — | Group IDs to monitor, or `*` for all (omit to disable groups) |
| `SIGNAL_ALLOW_ALL_USERS` | No | `false` | Allow any user to interact (skip allowlist) |
| `SIGNAL_HOME_CHANNEL` | No | — | Default delivery target for cron jobs |
| `SIGNAL_REQUIRE_MENTION` | No | `false` | In groups, answer only messages that @mention the bot |
| `SIGNAL_REACTIONS` | No | `true` | React 👀 while processing and with the outcome when done; `false` disables it |
| `SIGNAL_IGNORE_STORIES` | No | `true` | Skip Signal story messages |
