---
title: Passwords & Logins
description: The agent signs into sites, pays and fills addresses for you without ever seeing a password.
---

# Passwords & Logins

Say **"log into GitHub"** and the agent signs in for you. The first time it
reaches a sign-in page it has no login for, it asks you, right there, in a
masked prompt. After that it just works. Passwords are encrypted on this
machine and injected straight into the page; the model never sees them.

There is nothing to set up.

## What it looks like

**CLI / TUI**

```
🔐 Save login for github.com
   The agent reached a sign-in page with no saved login for this site.
   Type the email / username you sign in with (shown), then Enter.
   ...
   Now the password (hidden). It is encrypted on this machine, bound to
   https://github.com, and filled into the page without the model ever seeing it.
```

**Desktop** — a "Save your github.com login?" card with an identifier field and
a masked password field. *Save & sign in* stores it and continues; *Don't save*
tells the agent to stop asking for this turn.

From then on the agent lists your saved logins and fills the identifier and the
password through Hermes: the identifier is typed as trusted browser input so
framework-controlled forms keep it, and the password is written straight into
its field, never as keystrokes another frame on the page could catch. A fill counts only once the page has held every value for a
moment; a page that reverts it, moves focus while it is being typed, or leaves
the login's site before the fill is checked gets a refusal instead. The tool result it sees is
`{filled_fields: 2, identifier_filled: true, origin: "https://github.com"}`
(when the form has no single box for the identifier, the fill skips it and
tells the agent to type it before submitting); the password is also
registered with the redactor so a later page read cannot echo it back.

### Desktop preview or managed browser

The Desktop preview and the managed automation browser are separate pages.
For a login open in the preview, the agent calls `browser_vault` (`fill`,
`save_login`, `enter_code`) with `target: "preview"`; in a Desktop session
with the in-app browser available an omitted target means the preview. This
uses the preview already open beside the chat and does not require a separate
browser runtime. `target: "browser"` uses the managed browser.

Keep the chat and its preview page selected while filling. Hermes binds each
operation to that window and page, and refuses if the target changes or navigates.
Vault requests are live-only and are not replayed after a reconnect. A failed
preview fill never switches to a different browser. Filling does not submit
the login form.

## Two-factor codes

Sites that ask for a code after the password are handled the same way:

- **Authenticator key saved with the login** (the "setup key" or `otpauth://`
  link a site shows when you enable 2FA; 1Password and Bitwarden items that
  hold a TOTP seed count too): Hermes generates the current code and enters
  it. Nobody is asked. Add the key in **Settings → Passwords & Logins → Add**
  or `hermes vault add`; the item shows a *2FA auto* badge. Like the
  password, the code is only generated for a page on the login's saved site.
- **Code sent to your phone or email**: a small prompt appears in your
  surface ("Verification code for github.com"), you type the code, Hermes
  enters it into the page. The code never enters the conversation either.
- **Passkeys, hardware keys, app approvals** ("tap Approve in Duo"): nothing
  to type. The agent tells you to complete it on your device and waits for
  the page to move on.

## Already using 1Password or Bitwarden?

Nothing to enable. If the `op` or `bw` command-line tool is installed and signed
in, Hermes picks it up automatically and its website logins become fillable
alongside the local ones. The first time the agent needs one of those logins it
asks you to unlock the manager in a masked prompt. An unlock from a chat ends
when that chat session ends. Hermes hands the master password to the manager’s
CLI through its non-interactive channel (`op signin` on stdin, `bw unlock
--passwordenv` in the child's environment) and keeps only the session token in
memory. The agent never sees the master password, the token, or any login.
A manager item that lists several websites (say `amazon.co.uk`,
`www.amazon.co.uk` and `eu.account.amazon.com`) fills on each of those exact
origins; nothing is inferred beyond the URLs saved on the item.

Prefer not to use a detected manager? `hermes vault sources --disable bitwarden`,
or the switch in **Settings → Passwords & Logins**.

## Logins saved in your real browser

If you turn on [real-profile browsing](browser.md#real-profile-browsing-use-your-own-logins)
(`browser.use_real_profile: true`), the passwords your everyday Chrome / Brave /
Edge has saved become a login source too, shown in the Browser bar's key-button
picker as **Browser profile — `your browser`** beside the Hermes vault and any
1Password / Bitwarden entries. Pick one and Hermes fills it into the in-app
browser just like a vault login.

It is **read-only** and needs no master password: Hermes reads only the site and
username from your profile's saved logins, and the password is filled by your own
browser (which decrypts its own store) and read back over the debugging protocol
at the moment of the fill — the agent never sees it, and it is scrubbed from every
tool result and log. Nothing is decrypted or copied out by Hermes, and there is no
separate switch: the source appears exactly while real-profile browsing is on, and
disappears (along with the profile snapshot) when you turn it off. This is the
saved-passwords companion to the real-profile **cookies** that the in-app browser
already carries.

## Paying and filling addresses

Cards and addresses work the same way as logins: saved once (**Settings →
Passwords & Logins → Add**, or `hermes vault add`), bound to the checkout site,
and filled by the agent on that site only. **Every card fill asks you first**,
with the same approval prompt as a dangerous command; declining writes nothing.
Headless sessions (cron, webhooks, the API server) cannot confirm and are
refused, so a prompt injection that reaches a checkout page can ask, but it
cannot spend. Address fills need no confirmation. Card and address values are
written straight into their fields like the password; only a login's identifier
is ever typed as browser input.

## Asking before a login fills

Logins fill without a prompt by default. To be asked first, list sites under
`vault.confirm_logins`. A fill there asks you on the session's approval surface
(on Telegram and other messaging platforms, a card with buttons) and declining
writes nothing.

```bash
hermes vault confirm bank.example mail.example   # add sites (subdomains included)
hermes vault confirm                             # show the list
hermes vault confirm --remove mail.example
hermes vault confirm "*"                         # ask before every login
```

```yaml
vault:
  confirm_logins: ["https://bank.example", "*"]
  login_grant_days: 30   # how long an "Always" answer lasts; 0 = Once / Deny only
```

A listed site covers its subdomains (`bank.example` also covers
`www.bank.example`). The card names the site and the account and offers:

- **Once**: this fill only.
- **This session**: this login on this site until the chat session ends.
- **Allow until the grant expires** (the "Always" tier): a grant for this login on this exact site for
  `login_grant_days`. Other chats and scheduled jobs reuse it without asking.
- **Deny**: nothing is filled and the agent is told not to retry.

A grant never covers another site, even one the same password-manager item is
bound to. The settings are read on every fill, so edits apply without a restart.
An entry Hermes cannot enforce (for example a bare string instead of a list)
refuses every login fill until it is fixed, rather than silently not asking.

```bash
hermes vault grants                       # active grants and when they expire
hermes vault grants --revoke bank.example # revoke grants on a site (subdomains too)
hermes vault grants --revoke-all
hermes vault grants --history 20          # the last 20 approval decisions
```

Grants are kept in `~/.hermes/vault/login_grants.json` and every decision is
appended to `login_audit.jsonl` beside it (site, saved-login label and handle,
never a password or the account name). Both files are private to your user.
YOLO mode and `approvals.mode: off` do not skip this prompt.

## Managing what's saved

- **Desktop or Webapp → Settings → Passwords & Logins**: view saved items, add or
  remove them, and unlock or lock a password manager. Hermes keeps a Settings
  unlock in memory until you select **Lock** or the background gateway stops.
  Closing the window or tab doesn’t lock the manager. Scheduled jobs and chats
  in that profile can keep using it while the manager’s own session is valid.
  Settings checks the lock state every 30 seconds and when the window regains
  focus. Locking a manager hides only its logins, not local, browser or plugin logins.
- **CLI**: `hermes vault list`, `hermes vault add`, `hermes vault rm <handle>`,
  `hermes vault sources`, `hermes vault key`, `hermes vault confirm`,
  `hermes vault grants`.

Items live encrypted under `~/.hermes/vault/`, scoped to the agent. Labels,
site origins and login identifiers are visible metadata; passwords and card
values never leave the vault except into the page.

## Where the vault key is kept

By default the encryption key sits in `~/.hermes/vault/vault.key` (`0600`),
next to the encrypted `vault.json.enc`. You can keep it in your operating
system's keychain instead (macOS Keychain, Windows Credential Manager, the
Secret Service / KWallet on Linux):

```bash
hermes vault key                          # where the key is now, and whether a keychain is reachable
hermes vault key migrate --to keychain    # move it (installs the small `keychain` feature if needed)
hermes vault key migrate --to file        # move it back
```

The move writes the key to the keychain, checks that the keychain copy decrypts
your vault, and only then deletes `vault.key`, so an interrupted move leaves a
working vault and running the command again finishes it. It also sets
`vault.key_storage`, which decides where a **new** vault's key goes:

```yaml
vault:
  key_storage: file        # default; or: keychain
```

With `keychain` and no reachable keychain (a headless Linux server, an SSH
session without a desktop keyring), a new vault's key goes to `vault.key` as
before, with a warning in the log. Each agent gets its own keychain entry,
named in `~/.hermes/vault/vault.keyref` (which holds no secret). An agent
made with `hermes profile create --clone-all` gets an entry of its own while it
is being created, so the original moving its key back to a file later cannot
leave the copy without a key; if the keychain cannot be reached at that moment,
the clone is refused with a message instead of sharing the original's entry. A
renamed agent switches to an entry of its own the first time it opens its
vault, and never deletes the entry it came from.

What changes in keychain mode:

- **Backups and copies hold the vault without its key.** `hermes backup`, a
  synced or copied `~/.hermes`, or a disk image no longer carries everything
  needed to open the vault. Before moving an agent to another machine, run
  `hermes vault key migrate --to file`.
- **The keychain may ask.** macOS can ask whether Hermes may use the entry
  (for example after an update replaces Hermes' Python), and a locked Linux
  keyring asks to be unlocked. Cron jobs that run while you are logged out
  cannot read the key, so their local logins fail with a clear error.
- **A lost entry means lost items.** If the keychain entry is deleted, the
  vault cannot be opened and Hermes says so instead of creating a new key over
  it. Restore the entry from a keychain backup, or delete `vault.json.enc` to
  start over.

That is why keychain storage is opt-in rather than the default.

## Headless sessions

Cron jobs, webhooks, the API server and `hermes chat -q` have nobody to answer a
prompt. Saved local logins keep working there (a site in
`vault.confirm_logins` fills only under an unexpired grant from an earlier
"Always" answer, and is refused otherwise); a locked password manager reports
`unavailable_in_this_session` and a missing login reports `prompt_unavailable`.
For jobs in the same gateway, unlock Bitwarden in Settings first. An unlock
is not shared with a separate process.

1Password expires interactive `op signin` sessions after 30 minutes of inactivity.
When `op` reports an expired session on the next read, Hermes clears the token
and Settings shows **Locked** on its next status refresh. For unattended
1Password access, use a service account token (`OP_SERVICE_ACCOUNT_TOKEN`).

```yaml
vault:
  onepassword:
    enabled: false          # opt OUT of a detected manager (default: on when installed)
    account: ""             # `op --account` shorthand; empty = default
    service_account_token_env: OP_SERVICE_ACCOUNT_TOKEN
  bitwarden:
    enabled: false
```

## What this does and does not guarantee

**Does:** the password never enters the model's context through Hermes: not in
tool results, logs, the session database, or the CLI arguments of any process.
Fills happen over the supervised browser session's direct CDP socket and are
refused unless the page origin exactly matches the saved origin, checked again
inside the page immediately before the write. With the Camofox browser plugin,
which has no CDP endpoint, the same checks run and the fill goes to the Camofox
tab through its REST evaluate endpoint, only when `CAMOFOX_URL` is loopback or
HTTPS. In the Hermes Desktop in-app Browser the fill goes to that exact tab
through the Desktop's authenticated preview request channel, with the same
origin checks; saved authenticator codes are bound to the login's origins too.
A browser with no CDP endpoint Hermes can attach to (a direct Browser Use Cloud
session started without one) and the Lightpanda engine cannot be filled: the
vault refuses with `supervisor_required` or `engine_unsupported` instead of
asking you to open a page that is already open. Use the local browser,
`/browser connect`, or `browser.engine: auto` for saved logins.

**Does not:** protect against the page itself. Once a password is typed into a
site, that site (and any script it runs) has it, exactly as when you type it
yourself. On a cloud browser backend the vendor's browser sees the page like any
other. The origin binding is the guard against filling on the wrong site, not
against a compromised right one.

### Who can get at the vault

| Who | `vault.key` file (default) | Keychain storage |
|---|---|---|
| Other users on this computer (not administrators) | Blocked: both files are `0600` | Blocked |
| Someone with a backup, sync copy or image of `~/.hermes` | Can decrypt: key and vault travel together | Gets ciphertext only |
| Someone with the powered-off disk and no full-disk encryption | Can decrypt | Needs whatever protects that keychain (on macOS and Windows, your login password; a Linux keyring left unencrypted protects nothing) |
| A program running as you, or a plugin running inside Hermes | Can decrypt | Can still ask the keychain, or call the vault code directly |
| An administrator / root, or malware with your privileges | Can decrypt | Can decrypt |

Password-manager session tokens (1Password, Bitwarden) stay in Hermes' memory
only, are dropped on Lock or process exit, and are handed only to the
single `op`/`bw` command that needs them, never to Hermes' own environment, the
terminal tool or any other child process. They are kept out of reach of a plain
import, which stops casual access by other code in the process, but not a
plugin determined to read Hermes' memory.

Plugins are the boundary that matters: a third-party plugin that runs inside
the Hermes process can do anything Hermes can, including filling a saved login.
If you save logins and install plugins you have not reviewed, run them out of
process with [`plugins.isolation: host`](plugins.md#running-plugins-out-of-process-pluginsisolation).
A plugin host still runs as your user and can read files you can read, unless
you start it in a sandbox with `plugins.host.launcher`. That sandbox confines the
plugin's own process, not what the plugin asks Hermes to do for it, such as
running a tool. Review a plugin before you install it either way.

