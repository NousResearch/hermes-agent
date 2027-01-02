---
sidebar_position: 7
title: "Email"
description: "Set up Hermes Agent as an email assistant via IMAP/SMTP"
---

# Email Setup

Hermes can receive and reply to emails using standard IMAP and SMTP protocols. Send an email to the agent's address and it replies in-thread — no special client or bot API needed. Works with Gmail, Outlook, Yahoo, Fastmail, or any provider that supports IMAP/SMTP.

:::info[Gateway adapter only: no external dependencies]
This page covers the Email gateway adapter, which uses Python's built-in `imaplib`, `smtplib`, and `email` modules. No additional packages or external services are required for this gateway path.
:::

This is separate from the bundled [Himalaya email skill](../skills/bundled/email/email-himalaya.md), which lets the agent manage email through terminal commands and requires the external `himalaya` CLI plus a Himalaya config file.

| Use case | What to configure | External dependency |
|---|---|---|
| Let people email the Hermes agent and receive replies | Email gateway adapter on this page | None beyond an IMAP/SMTP email account |
| Let the agent inspect, compose, move, and manage mailbox messages from terminal tools | Himalaya email skill | `himalaya` CLI and `~/.config/himalaya/config.toml` |

---

## Prerequisites

- **A dedicated email account** for your Hermes agent (don't use your personal email)
- **IMAP enabled** on the email account
- **An app password** if using Gmail or another provider with 2FA

### Gmail Setup

1. Enable 2-Factor Authentication on your Google Account
2. Go to [App Passwords](https://myaccount.google.com/apppasswords)
3. Create a new App Password (select "Mail" or "Other")
4. Copy the 16-character password — you'll use this instead of your regular password

### Outlook / Microsoft 365

1. Go to [Security Settings](https://account.microsoft.com/security)
2. Enable 2FA if not already active
3. Create an App Password under "Additional security options"
4. IMAP host: `outlook.office365.com`, SMTP host: `smtp.office365.com`

### Other Providers

Most email providers support IMAP/SMTP. Check your provider's documentation for:
- IMAP host and port (usually port 993 with SSL)
- SMTP host and port (usually port 587 with STARTTLS)
- Whether app passwords are required

### Proton Mail Bridge / local relays

Proton Mail Bridge (and similar local relays such as a self-hosted MTA) listen on
loopback with **STARTTLS** and a self-signed certificate, so the defaults
(implicit TLS on IMAP 993, verified certificates) won't connect. Override the
transport in `~/.hermes/config.yaml`:

```yaml
platforms:
  email:
    enabled: true
    extra:
      imap_host: 127.0.0.1
      imap_security: starttls     # tls (default) | starttls | plain
      imap_tls_verify: false      # Bridge uses a self-signed cert
      smtp_host: 127.0.0.1
      smtp_security: starttls     # default: tls on port 465, starttls otherwise
      smtp_tls_verify: false
```

and set `EMAIL_IMAP_PORT=1143` / `EMAIL_SMTP_PORT=1025` alongside your Bridge
credentials in `~/.hermes/.env`. Unknown `*_security` values log a warning and
fall back to the secure default. Only disable `*_tls_verify` for loopback hosts —
Hermes logs a warning when verification is off for any other host.

---

## Step 1: Configure Hermes

The easiest way:

```bash
hermes gateway setup
```

Select **Email** from the platform menu. The wizard prompts for your email address, password, IMAP/SMTP hosts, and allowed senders.

### Manual Configuration

Add to `~/.hermes/.env`:

```bash
# Required
EMAIL_ADDRESS=hermes@gmail.com
EMAIL_PASSWORD=abcd efgh ijkl mnop    # App password (not your regular password)
EMAIL_IMAP_HOST=imap.gmail.com
EMAIL_SMTP_HOST=smtp.gmail.com

# Security (recommended)
EMAIL_ALLOWED_USERS=your@email.com,colleague@work.com
# Required: exact authserv-id on your receiving server's topmost
# Authentication-Results header (Gmail: mx.google.com).
# That server must strip inbound headers claiming this id before adding its own.
EMAIL_AUTHSERV_ID=mx.google.com

# Optional
EMAIL_IMAP_PORT=993                    # Default: 993 (IMAP SSL)
EMAIL_SMTP_PORT=587                    # Default: 587 (SMTP STARTTLS)
EMAIL_POLL_INTERVAL=15                 # Seconds between inbox checks (default: 15)
EMAIL_HOME_ADDRESS=your@email.com      # Default delivery target for cron jobs
```

---

## Step 2: Start the Gateway

```bash
hermes gateway              # Run in foreground
hermes gateway install      # Install as a user service
sudo hermes gateway install --system   # Linux only: boot-time system service
```

On startup, the adapter:
1. Tests IMAP and SMTP connections
2. Marks all existing inbox messages as "seen" (only processes new emails). Mail that arrived in the last day while the gateway was stopped, restarting or had crashed still counts as new
3. Starts polling for new messages

---

## How It Works

### Receiving Messages

The adapter polls the IMAP inbox for UNSEEN messages at a configurable interval (default: 15 seconds). For each new email:

- **Subject line** is included as context (e.g., `[Subject: Deploy to production]`)
- **Reply emails** (subject starting with `Re:`) skip the subject prefix — the thread context is already established
- **Attachments** are cached locally:
  - Images (JPEG, PNG, GIF, WebP) → available to the vision tool
  - Documents (PDF, ZIP, etc.) → available for file access
- **HTML-only emails** have tags stripped for plain text extraction
- **Self-messages** are filtered out to prevent reply loops
- **Automated/noreply senders** are silently ignored — `noreply@`, `mailer-daemon@`, `bounce@`, `no-reply@`, and emails with `Auto-Submitted`, `Precedence: bulk`, or `List-Unsubscribe` headers

### Sending Replies

Replies are sent via SMTP with proper email threading:

- **In-Reply-To** and **References** headers maintain the thread
- **Subject line** preserved with `Re:` prefix (no double `Re: Re:`)
- **Message-ID** generated with the agent's domain
- Responses are sent as plain text (UTF-8)

### File Attachments

The agent can send file attachments in replies. Include `MEDIA:/path/to/file` in the response and the file is attached to the outgoing email.

### Skipping Attachments

To ignore all incoming attachments (for malware protection or bandwidth savings), add to your `config.yaml`:

```yaml
platforms:
  email:
    skip_attachments: true
```

When enabled, attachment and inline parts are skipped before payload decoding. The email body text is still processed normally.

---

## Access Control

Email access is stricter by default than chat-style platforms:

1. **`EMAIL_ALLOWED_USERS` set** → only emails from those addresses (and from `GATEWAY_ALLOWED_USERS` or an approved pairing) are processed
2. **No allowlist set** → unknown senders are ignored silently
3. **`EMAIL_ALLOW_ALL_USERS=true`** → any sender is accepted (use with caution)
4. **`platforms.email.unauthorized_dm_behavior: pair`** → unknown senders receive a pairing code
5. **`platforms.email.unauthorized_dm_behavior: decline`** → an unknown sender receives one polite refusal, then nothing more for 24 hours

Allowlist entries match whole addresses. A bare entry such as `alice` (a chat username in `GATEWAY_ALLOWED_USERS`, say) never admits `alice@` at any domain, and mail from such an address is dropped rather than paired or declined.

### Sender authentication

Hermes checks the domain in `From:` before dispatch, pairing or sending a decline. Open access still requires authentication. An authenticated domain does not prove ownership of an individual mailbox. Keep the sender allowlist narrow.

**Pin your receiving servers.** Inspect the topmost `Authentication-Results` in a delivered message. Confirm the identifier before the first semicolon with your mail administrator. Set `EMAIL_AUTHSERV_ID=mx.google.com` for a receiver that stamps that name. For a fixed pool, use comma-separated exact IDs or a YAML list under `platforms.email.authserv_id`. A configured list replaces the environment value. Example for two relays

```yaml
platforms:
  email:
    authserv_id:
      - mx1.example.net
      - mx2.example.net
```

IDs match exactly, ignoring ASCII case. Use spaces or tabs before a numeric version in configuration (for example, `mx.example.org 1`). The corresponding separator in a received header may contain spaces, tabs or folded whitespace. Question marks and braces in strings are literal. Copy the receiver ID as reported, including punctuation such as +, : or / and any literal double quotes. For example, the YAML value '"mx.example.net"' matches a quoted ID only. Commas and spaces inside double quotes are part of the ID. Each entry can contain up to 1,024 printable ASCII characters. Empty entries, malformed quotes and unquoted asterisks invalidate the list. Without a valid pin, authenticated delivery stops. Prefer one stable receiver ID for a changing pool. Every relay must strip incoming fields claiming **any** pinned ID before prepending its own.

By default, Hermes reads only the topmost field. It accepts DMARC pass or an aligned SPF or DKIM pass. SPF envelope aliases include `smtp.mail`, `mailfrom` and `return-path`. For each passing DKIM signature the signing domain `header.d` takes precedence. Only when absent can a receiver-reported `header.i` supply a domain. This compatibility rule does not establish a DMARC verdict. The visible author cannot supply a DKIM identity.

### Optional receiver policies

Keep these options unset unless you operate the receiving servers or have verified their behavior. Each option selects a subset of `authserv_id`. An invalid selection disables that option. These settings never add a trusted receiver.

```yaml
platforms:
  email:
    authserv_id: ["mx1.example.net", "mx2.example.net"]
    split_authserv_ids: ["mx1.example.net"]
    smtp_authserv_ids: ["mx2.example.net"]
```

- **Split results** require a receiver that removes incoming stamps claiming any trusted name and writes its own results as a contiguous block. Hermes reads up to eight adjacent fields from the same first receiver. Another header or receiver ends the block. If one field reports a pass and another reports a failure or error, Hermes rejects the message in either order. A result of `none` is neutral. More than eight fields from that receiver cause rejection. IMAP first requests selected headers. Hermes requests the full header section only if those fields could form a split block. A visible intervening header or a different second receiver saves that request. A malformed or unsupported authentication method such as a bare `dkim` or `dkim2` prevents a later field from supplying a pass. If either header request is refused or the follow-up is empty, Hermes records the UID for retry, including after a restart within the recovery window. Each request is limited to 64 KiB. If the second response exceeds the limit, Hermes skips the body and leaves the message unread for manual review. A separate bounded cache suppresses repeat downloads of oversized headers until eviction or restart.
- **Authenticated submission** requires a receiver that validates and reports the submitting mailbox as `smtp.auth` (RFC 8601 §2.7.4). The only AUTH result must pass, the single authorization identity must match the entire From mailbox under Hermes ASCII folding, and any reported envelope identity in that clause must match too. This path applies only when the receiver reports no domain verdict or only `none`. A repeated SPF result or an incomplete or unsupported DMARC, DKIM or SPF result disables this fallback regardless of field order. An envelope alone, a login alias or a domain match is insufficient. This does not change how Hermes logs in to SMTP.

To expand numbered hosts at startup, use an explicit YAML range entry, for example `authserv_id: [{range: "mx{02..10}.example.net"}]`. Use the same entry in `split_authserv_ids` only when the receiver supports split results. A plain string never expands. Use at most six digits per endpoint and equal widths for padded ranges. Each list expands to at most 1,024 names.

**Encoded results.** Leave `platforms.email.allow_encoded_auth_results` off unless the receiver writes a wholly encoded field and removes inbound copies in both plain and encoded form. Set this option to a YAML list of pinned receiver IDs to enable decoding only for those receivers. Boolean `true` enables it for every pinned receiver. Hermes decodes a complete sequence of RFC 2047 Q or B words labeled UTF-8 or US-ASCII once, accepts printable ASCII output only, and still checks the receiver ID. It never decodes embedded fragments.

If the receiver supplies no usable result, ask the administrator to publish a verified stamp. A DKIM signature alone is insufficient. Disabling authentication trusts an unverified From address for replies and session identity.

:::warning
**Use a dedicated inbox and configure `EMAIL_ALLOWED_USERS` for normal operation.** Email pairing is opt-in because shared inboxes often contain unrelated unread messages, and Hermes should not reply to those contacts by default.
:::

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| **"IMAP connection failed"** at startup | Verify `EMAIL_IMAP_HOST` and `EMAIL_IMAP_PORT`. Ensure IMAP is enabled on the account. For Gmail, enable it in Settings → Forwarding and POP/IMAP. |
| **"SMTP connection failed"** at startup | Verify `EMAIL_SMTP_HOST` and `EMAIL_SMTP_PORT`. Check that your password is correct (use App Password for Gmail). |
| **Messages not received** | Check `EMAIL_ALLOWED_USERS` includes the sender's email. If the gateway log shows `authserv-id is not configured`, set `EMAIL_AUTHSERV_ID` to the exact id on the topmost `Authentication-Results` header your server writes. Check spam folder — some providers flag automated replies. |
| **"Authentication failed"** | For Gmail, you must use an App Password, not your regular password. Ensure 2FA is enabled first. |
| **Duplicate replies** | Ensure only one gateway instance is running. Check `hermes gateway status`. |
| **Slow response** | The default poll interval is 15 seconds. Reduce with `EMAIL_POLL_INTERVAL=5` for faster response (but more IMAP connections). |
| **Replies not threading** | The adapter uses In-Reply-To headers. Some email clients (especially web-based) may not thread correctly with automated messages. |

---

## Security

:::warning
**Use a dedicated email account.** Don't use your personal email — the agent stores the password in `.env` and has full inbox access via IMAP.
:::

- Use **App Passwords** instead of your main password (required for Gmail with 2FA)
- Set `EMAIL_ALLOWED_USERS` to restrict who can interact with the agent
- Set `EMAIL_AUTHSERV_ID` to the exact id of the receiving MTA's topmost `Authentication-Results` stamp, and verify that MTA strips inbound headers claiming that id
- The password is stored in `~/.hermes/.env` — protect this file (`chmod 600`)
- IMAP uses SSL (port 993) and SMTP uses STARTTLS (port 587) by default — connections are encrypted

---

## Environment Variables Reference

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `EMAIL_ADDRESS` | Yes | — | Agent's email address |
| `EMAIL_PASSWORD` | Yes | — | Email password or app password |
| `EMAIL_IMAP_HOST` | Yes | — | IMAP server host (e.g., `imap.gmail.com`) |
| `EMAIL_SMTP_HOST` | Yes | — | SMTP server host (e.g., `smtp.gmail.com`) |
| `EMAIL_IMAP_PORT` | No | `993` | IMAP server port |
| `EMAIL_SMTP_PORT` | No | `587` | SMTP server port |
| `EMAIL_POLL_INTERVAL` | No | `15` | Seconds between inbox checks |
| `EMAIL_ALLOWED_USERS` | No | — | Comma-separated allowed sender addresses |
| `EMAIL_AUTHSERV_ID` | Yes, unless sender authentication is off | — | One or more comma-separated exact receiver IDs for the topmost `Authentication-Results` header; without it every message needing an authenticated `From:` is dropped |
| `EMAIL_HOME_ADDRESS` | No | — | Default delivery target for cron jobs |
| `EMAIL_ALLOW_ALL_USERS` | No | `false` | Allow all senders (not recommended) |
| `EMAIL_IMAP_SECURITY` | No | `tls` | IMAP connection security: `tls`, `starttls` or `plain` |
| `EMAIL_SMTP_SECURITY` | No | `tls` on port 465, else `starttls` | SMTP connection security: `tls`, `starttls` or `plain` |
| `EMAIL_IMAP_TLS_VERIFY` | No | `true` | Verify the IMAP server certificate; disable only for loopback bridges |
| `EMAIL_SMTP_TLS_VERIFY` | No | `true` | Verify the SMTP server certificate; disable only for loopback bridges |
