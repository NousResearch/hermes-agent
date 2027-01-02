---
title: "1Password — Set up op CLI, sign in, and read or inject secrets"
sidebar_label: "1Password"
description: "Set up op CLI, sign in, and read or inject secrets"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# 1Password

Set up op CLI, sign in, and read or inject secrets.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/security/1password` |
| Path | `optional-skills/security/1password` |
| Version | `1.2.0` |
| Author | arceus77-7, enhanced by Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows, freebsd |
| Tags | `security`, `secrets`, `1password`, `op`, `cli` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# 1Password CLI

Use this skill when the user wants secrets managed through 1Password instead of plaintext env vars or files.

## Requirements

- 1Password account
- 1Password CLI (`op`) installed
- For `op` in the Hermes terminal: desktop app integration (you approve access in the app)
- `tmux` available for stable authenticated sessions during Hermes terminal calls

Commands the model runs (terminal, `execute_code`, MCP servers) do not inherit 1Password credentials:
not `OP_SERVICE_ACCOUNT_TOKEN`, not the Connect settings (`OP_CONNECT_HOST`, `OP_CONNECT_TOKEN`) and not
the `op signin` session variables (`OP_SESSION`, `OP_SESSION_<account>`), even when they are in `.env`,
the environment Hermes was started from, or `terminal.env_passthrough`. A token or session reads
whatever its account is granted. Hermes' own 1Password lookups (`op://` references for its provider
keys, `hermes secrets onepassword setup`) keep them; to run `op` with them yourself, use your own shell.

## When to Use

- Install or configure 1Password CLI
- Sign in with `op signin`
- Read secret references like `op://Vault/Item/field`
- Inject secrets into config/templates using `op inject`
- Run commands with secret env vars via `op run`

## Authentication Methods

### Desktop App Integration (the Hermes terminal)

1. Enable in 1Password desktop app: Settings → Developer → Integrate with 1Password CLI
2. Ensure app is unlocked
3. Run `op signin` and approve the prompt in the app; it asks again once that approval expires

### Service Account (Hermes's own secret resolution, or your own shell)

A service-account token in `${HERMES_HOME:-~/.hermes}/.env` lets Hermes resolve `op://` references for
its own provider keys at startup (`hermes secrets onepassword setup`). It is stripped from the processes the
agent spawns, so `op` run through the Hermes terminal does not see it. To use the token with `op`
directly, run those commands in your own shell, outside Hermes:

```bash
export OP_SERVICE_ACCOUNT_TOKEN="your-token-here"
op whoami  # verify — should show Type: SERVICE_ACCOUNT
```

### Connect Server (self-hosted; your own shell)

Like the service-account token, the Connect settings are not passed to the Hermes terminal. Set them
in your own shell, outside Hermes:

```bash
export OP_CONNECT_HOST="http://localhost:8080"
export OP_CONNECT_TOKEN="your-connect-token"
```

## Setup

1. Install CLI:

```bash
# macOS
brew install 1password-cli

# Linux (official package/install docs)
# See references/get-started.md for distro-specific links.

# Windows (winget)
winget install AgileBits.1Password.CLI
```

2. Verify:

```bash
op --version
```

3. Choose an auth method above and configure it.

## Hermes Execution Pattern (desktop app flow)

Hermes terminal commands are non-interactive by default and can lose auth context between calls.
For reliable `op` use with desktop app integration, run sign-in and secret operations inside a dedicated tmux session.

Note: session variables from an `op signin` run before Hermes started, a service-account token and
the Connect settings are never available here (see Requirements). Sign in inside the tmux session.

```bash
SOCKET_DIR="${TMPDIR:-${HERMES_HOME:-$HOME/.hermes}/cache/scratch}/hermes-tmux-sockets"
mkdir -p "$SOCKET_DIR"
SOCKET="$SOCKET_DIR/hermes-op.sock"
SESSION="op-auth-$(date +%Y%m%d-%H%M%S)"

tmux -S "$SOCKET" new -d -s "$SESSION" -n shell

# Sign in (approve in desktop app when prompted)
tmux -S "$SOCKET" send-keys -t "$SESSION":0.0 -- "eval \"\$(op signin --account my.1password.com)\"" Enter

# Verify auth
tmux -S "$SOCKET" send-keys -t "$SESSION":0.0 -- "op whoami" Enter

# Example read
tmux -S "$SOCKET" send-keys -t "$SESSION":0.0 -- "op read 'op://Private/Npmjs/one-time password?attribute=otp'" Enter

# Capture output when needed
tmux -S "$SOCKET" capture-pane -p -J -t "$SESSION":0.0 -S -200

# Cleanup
tmux -S "$SOCKET" kill-session -t "$SESSION"
```

## Common Operations

### Read a secret

```bash
op read "op://app-prod/db/password"
```

### Get OTP

```bash
op read "op://app-prod/npm/one-time password?attribute=otp"
```

### Inject into template

```bash
echo "db_password: {{ op://app-prod/db/password }}" | op inject
```

### Run a command with secret env var

```bash
export DB_PASSWORD="op://app-prod/db/password"  # example op:// reference, resolved by `op run`
op run -- sh -c '[ -n "$DB_PASSWORD" ] && echo "DB_PASSWORD is set" || echo "DB_PASSWORD missing"'
```

## Guardrails

- Never print raw secrets back to user unless they explicitly request the value.
- Prefer `op run` / `op inject` instead of writing secrets into files.
- If command fails with "account is not signed in", run `op signin` again in the same tmux session.
- If desktop app integration is unavailable (headless/CI), `op` cannot run from the Hermes terminal: run it in the user's own shell (service account or Connect), or let Hermes resolve `op://` references itself.

## CI / Headless note

For non-interactive use outside Hermes, authenticate with `OP_SERVICE_ACCOUNT_TOKEN` or a Connect server and
avoid interactive `op signin`. Service accounts require CLI v2.18.0+. Neither reaches the Hermes terminal.

## References

- `references/get-started.md`
- `references/cli-examples.md`
- https://developer.1password.com/docs/cli/
- https://developer.1password.com/docs/service-accounts/
