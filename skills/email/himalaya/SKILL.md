---
name: himalaya
description: "Himalaya CLI: IMAP/SMTP email from terminal."
version: 3.0.0
author: community
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [Email, IMAP, SMTP, CLI, Communication]
    homepage: https://github.com/pimalaya/himalaya
prerequisites:
  commands: [himalaya]
---

# Himalaya Email CLI

Himalaya is a CLI email client that lets you manage emails from the terminal using IMAP, SMTP, Notmuch, or Sendmail backends.

This skill is separate from the Hermes Email gateway adapter. The gateway
adapter lets people email the agent and uses Hermes' built-in IMAP/SMTP
adapter; this skill lets the agent operate a mailbox from terminal tools and
requires the external `himalaya` CLI.

## References

- `references/configuration.md` (config file setup + IMAP/SMTP authentication)
- `references/message-composition.md` (MML syntax for composing emails)

## Prerequisites

1. Himalaya CLI installed (`himalaya --version` to verify)
2. A configuration file at `~/.config/himalaya/config.toml`
3. IMAP/SMTP credentials configured (password stored securely)

### Installation

**Version:** This skill targets Himalaya v3.0+, which introduced breaking configuration changes. The v3.0 schema uses dotted-key syntax (`imap.server = "imaps://..."`, `imap.sasl.plain.password.command = "..."`), replacing the v1.x nested tables (`backend.type = "imap"`, `backend.host = "..."`). The `install.sh` installer from the official repo installs the latest release (v3.0+). The installer puts the binary in `~/.local/bin`, which may not be on PATH — call it by full path or add the directory to PATH.

```bash
# Pre-built binary into ~/.local/bin (Linux/macOS — recommended).
# Download the installer to a file, then run it; don't pipe remote content into a shell.
curl -fsSL --create-dirs -o ~/.local/share/himalaya/install.sh https://raw.githubusercontent.com/pimalaya/himalaya/master/install.sh &&
PREFIX=~/.local sh ~/.local/share/himalaya/install.sh

# macOS via Homebrew
brew install himalaya

# Any platform with Rust (compiles from source, takes minutes)
cargo install himalaya --locked
```

## Configuration Setup

Create `~/.config/himalaya/config.toml` with the v3.0 dotted-key syntax:

```toml
[accounts.personal]
email = "you@example.com"
display-name = "Your Name"
default = true

# IMAP backend (v3.0 dotted-key syntax)
imap.server = "imaps://imap.example.com:993"
imap.sasl.plain.username = "you@example.com"
imap.sasl.plain.password.command = "pass show email/password"

# SMTP backend
smtp.server = "smtp://smtp.example.com:587"
smtp.starttls = true
smtp.sasl.plain.username = "you@example.com"
smtp.sasl.plain.password.command = "pass show email/password"

# Folder aliases (v3.0 uses mailbox.alias.NAME)
# Required when server folder names differ from canonical names
# (inbox/sent/drafts/trash). Gmail requires these — see
# `references/configuration.md` for the `[Gmail]/Sent Mail` mapping.
mailbox.alias.sent = "Sent"
mailbox.alias.drafts = "Drafts"
mailbox.alias.trash = "Trash"
```

## Hermes Integration Notes

- **Reading, listing, searching, moving, deleting** all work directly through the terminal tool
- **Composing/replying/forwarding** — piped input (`cat << EOF | himalaya template send`) is recommended for reliability
- Use `--json` or `--output json` for structured output that's easier to parse programmatically
- Most commands support `--help` for detailed usage

## Common Operations

### List Folders

```bash
himalaya mailbox list
```

### List Emails

List emails in INBOX (default):

```bash
himalaya envelope list
```

List emails in a specific folder:

```bash
himalaya envelope list --folder "Sent"
```

List with pagination:

```bash
himalaya envelope list --page 1 --page-size 20
```

### Search Emails

```bash
himalaya envelope search from:john@example.com subject:meeting
# Or with implicit search (v3.0+ syntax)
himalaya envelope list from:john@example.com subject:meeting
```

### Read an Email

Read email by ID (shows plain text):

```bash
himalaya message read 42
```

Export raw MIME:

```bash
himalaya message export 42 --full
```

### Reply to an Email

**Method 1: Raw RFC 5322 message** (for full control):

```bash
cat << 'EOF' | himalaya message send
From: you@example.com
To: sender@example.com
Subject: Re: Original Subject
In-Reply-To: <original-message-id>

Your reply here.
EOF
```

**Method 2: Build from flags** (simpler):

```bash
himalaya message reply <ID> --body "Your reply text" --send
```

### Forward an Email

```bash
himalaya message forward <ID> --to newrecipient@example.com --send
```

### Write a New Email

**Method 1: Raw RFC 5322 message via stdin** (use this from Hermes):

```bash
cat << 'EOF' | himalaya message send
From: you@example.com
To: recipient@example.com
Subject: Test Message

Hello from Himalaya v3.0!
EOF
```

**Method 2: Build from flags** (simpler for basic messages):

```bash
himalaya message compose --to recipient@example.com --subject "Test" --body "Message body" --send
```

Note: v3.0 removed the `template` command. Use `message send` for raw messages or `message compose` with `--send` flag.

### Move/Copy Emails

Move to folder (target folder comes first, then the message ID):

```bash
himalaya message move "Archive" 42
```

Copy to folder (target folder comes first, then the message ID):

```bash
himalaya message copy "Important" 42
```

### Delete an Email

```bash
himalaya message delete 42
```

### Manage Flags

Add flag:

```bash
himalaya flag add 42 --flag seen
```

Remove flag:

```bash
himalaya flag remove 42 --flag seen
```

## Multiple Accounts

List accounts:

```bash
himalaya account list
```

Use a specific account:

```bash
himalaya --account work envelope list
```

## Attachments

Save attachments from a message:

```bash
himalaya attachment download 42
```

Save to specific directory:

```bash
himalaya attachment download 42 --downloads-dir ~/Downloads
```

## Output Formats

Most commands support `--output` for structured output:

```bash
himalaya envelope list --output json
himalaya envelope list --output plain
```

## Debugging

Enable debug logging:

```bash
RUST_LOG=debug himalaya envelope list
```

Full trace with backtrace:

```bash
RUST_LOG=trace RUST_BACKTRACE=1 himalaya envelope list
```

## Tips

- Use `himalaya --help` or `himalaya <command> --help` for detailed usage.
- Message IDs are relative to the current folder; re-list after folder changes.
- For composing rich emails with attachments, use MML syntax (see `references/message-composition.md`).
- Store passwords with `pass` (or the system keyring) and reference them via `imap.sasl.plain.password.command = "pass show <entry>"`; avoid `.password.raw`.
- The user enters the secret themselves: have them run `pass insert <entry>` in their own shell. Do not ask for the App Password in chat. Afterwards verify with `himalaya envelope list --page-size 5` and report only success/failure.
- Config parse errors name the offending line/field; the v3.0 syntax is documented at https://docs.rs/crate/himalaya/latest
- If `pass` is not initialised yet, it needs a GPG key: run `gpg --list-keys` to find one, then `pass init <KEY_ID>`.
- himalaya (IMAP/SMTP + app password) is independent of the `google-workspace` skill (OAuth); setting up one does not touch the other. Use himalaya for personal accounts where OAuth consent screens aren't available.
