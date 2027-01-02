# Himalaya Configuration Reference (v3.0+)

Configuration file location: `~/.config/himalaya/config.toml`

## Minimal IMAP + SMTP Setup

```toml
[accounts.default]
email = "user@example.com"
display-name = "Your Name"
default = true

# IMAP backend (v3.0 dotted-key syntax)
imap.server = "imaps://imap.example.com:993"
imap.sasl.plain.username = "user@example.com"
imap.sasl.plain.password.command = "pass show email/password"
# Or for raw password (not recommended):
# imap.sasl.plain.password.raw = "your-password"

# SMTP backend
smtp.server = "smtp://smtp.example.com:587"
smtp.starttls = true
smtp.sasl.plain.username = "user@example.com"
smtp.sasl.plain.password.command = "pass show email/password"

# Folder aliases
mailbox.alias.sent = "Sent"
mailbox.alias.drafts = "Drafts"
mailbox.alias.trash = "Trash"
```

## Password Options

### Password from command (recommended)

```toml
imap.sasl.plain.password.command = "pass show email/password"
# Or with arguments as array:
# imap.sasl.plain.password.command = ["security", "find-generic-password", "-a", "user@example.com", "-s", "imap", "-w"]
```

### Raw password (testing only)

```toml
imap.sasl.plain.password.raw = "your-password"
```

## Gmail Configuration

```toml
[accounts.gmail]
email = "you@gmail.com"
display-name = "Your Name"
default = true

# IMAP backend
imap.server = "imaps://imap.gmail.com:993"
imap.sasl.plain.username = "you@gmail.com"
imap.sasl.plain.password.command = "pass show google/app-password"

# SMTP backend (Gmail uses smtps:// port 465)
smtp.server = "smtps://smtp.gmail.com:465"
smtp.sasl.plain.username = "you@gmail.com"
smtp.sasl.plain.password.command = "pass show google/app-password"

# Gmail folder mapping (REQUIRED for Gmail)
mailbox.alias.sent = "[Gmail]/Sent Mail"
mailbox.alias.drafts = "[Gmail]/Drafts"
mailbox.alias.trash = "[Gmail]/Trash"
mailbox.alias.archive = "[Gmail]/All Mail"
```

**Note:** Gmail requires an App Password if 2FA is enabled. Generate one at https://myaccount.google.com/apppasswords

## iCloud Configuration

```toml
[accounts.icloud]
email = "you@icloud.com"
display-name = "Your Name"

imap.server = "imaps://imap.mail.me.com:993"
imap.sasl.plain.username = "you@icloud.com"
imap.sasl.plain.password.command = "pass show icloud/app-password"

smtp.server = "smtp://smtp.mail.me.com:587"
smtp.starttls = true
smtp.sasl.plain.username = "you@icloud.com"
smtp.sasl.plain.password.command = "pass show icloud/app-password"

mailbox.alias.sent = "Sent Messages"
```

**Note:** Generate an app-specific password at appleid.apple.com

## Folder Aliases

Map canonical folder names to server-specific names:

```toml
mailbox.alias.inbox = "INBOX"
mailbox.alias.sent = "Sent"
mailbox.alias.drafts = "Drafts"
mailbox.alias.trash = "Trash"
mailbox.alias.archive = "Archive"
```

Always required for Gmail's `[Gmail]/` prefixed folders.

## Multiple Accounts

```toml
[accounts.personal]
email = "personal@example.com"
default = true
imap.server = "imaps://imap.example.com"
imap.sasl.plain.username = "personal@example.com"
imap.sasl.plain.password.command = "pass show email/personal"
smtp.server = "smtps://smtp.example.com"
smtp.sasl.plain.username = "personal@example.com"
smtp.sasl.plain.password.command = "pass show email/personal"

[accounts.work]
email = "work@company.com"
imap.server = "imaps://imap.company.com"
imap.sasl.plain.username = "work@company.com"
imap.sasl.plain.password.command = "pass show email/work"
smtp.server = "smtps://smtp.company.com"
smtp.sasl.plain.username = "work@company.com"
smtp.sasl.plain.password.command = "pass show email/work"
```

Switch accounts with `--account` or `-a`:

```bash
himalaya --account work envelope list
```

## OAuth2 Authentication

For providers supporting OAuth2 (Gmail API, Outlook, etc.), use tokens from [Ortie](https://github.com/pimalaya/ortie):

```toml
# Gmail API (alternative to IMAP/SMTP)
gmail.auth.token.command = ["ortie", "token", "show", "-a", "gmail"]

# Or for IMAP/SMTP with OAuth2:
imap.sasl.xoauth2.username = "you@gmail.com"
imap.sasl.xoauth2.token.command = ["ortie", "token", "show", "-a", "gmail"]

smtp.sasl.xoauth2.username = "you@gmail.com"
smtp.sasl.xoauth2.token.command = ["ortie", "token", "show", "-a", "gmail"]
```

## SMTP Encryption Options

### Implicit TLS (recommended for port 465)
```toml
smtp.server = "smtps://smtp.example.com:465"
```

### STARTTLS (for port 587)
```toml
smtp.server = "smtp://smtp.example.com:587"
smtp.starttls = true
```

## Additional Options

### Signature
```toml
signature = "Best regards,\nYour Name"
signature-delim = "-- \n"
```

### Downloads directory
```toml
downloads-dir = "~/Downloads/himalaya"
```

### From name override
```toml
from-name = "Display Name"
```
