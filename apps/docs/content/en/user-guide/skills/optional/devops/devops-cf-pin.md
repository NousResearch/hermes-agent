---
title: "Cf Pin — Share a local page on a Cloudflare Tunnel behind email + PIN"
sidebar_label: "Cf Pin"
description: "Share a local page on a Cloudflare Tunnel behind email + PIN"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Cf Pin

Share a local page on a Cloudflare Tunnel behind email + PIN.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/devops/cf-pin` |
| Path | `optional-skills/devops/cf-pin` |
| Version | `1.0.0` |
| Author | Boreal Bytes (@borealBytes) |
| License | Apache-2.0 |
| Platforms | linux, macos |
| Tags | `cloudflare`, `tunnel`, `access`, `otp`, `sharing`, `dashboards` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# cf-pin

Share a local file, folder, port or URL on a public HTTPS link gated by an
email + one-time PIN, served through a Cloudflare Tunnel. One binary, one
command, no inbound port.

Use this whenever the ask is "let someone else look at what I built" — a
dashboard, a report, a notebook export, a dev server — and the audience is
small and known. Do not reach for DNS edits, reverse proxies, or firewall
rules first.

## Commands

If `cf-pin` is not on your `PATH` yet, run `scripts/install.sh` from this
skill's directory first — it installs `cf` and `cloudflared` and links the CLI.

```bash
cf-pin init                                            # install deps, check auth
cf-pin up report.html --email user@email.com          # quick: no account, random URL
cf-pin up 3000 --email user@email.com                 # quick: running app
cf-pin up report.html --host dash.example.com --email user@email.com   # named
cf-pin allow --host dash.example.com --email teammate@email.com
cf-pin users --host dash.example.com                  # who's allowed (live)
cf-pin remove --host dash.example.com --email gone@email.com
cf-pin show                                            # what's up, who's allowed
cf-pin status --host dash.example.com                  # health + live gate probe
```

`TARGET` is auto-detected: a path is served statically (a single file becomes
`/`), a bare number is treated as an already-listening port, and `http(s)://`
is passed through untouched.

## First run: Cloudflare auth

`up` without `--host` needs no account. `--host` does, and the sign-in is
**per machine or workspace** — a new container means a new login. Always walk
the user through it before promising a named URL.

```bash
cf-pin login     # prints https://dash.cloudflare.com/oauth2/device/verify + a 5-min code
cf-pin init      # confirm: "auth  signed in as <email>", then list visible zones
```

Flow: run `cf-pin login`, surface the link and code verbatim, and end the turn —
the code expires in five minutes, so don't sit polling it. On the next turn,
check `cf-pin init`. Approve-then-forget is the usual failure: the user clicks
the link but never enters the code.

If the device page returns `request_forbidden` / "No CSRF value available in the
session cookie", have them open `dash.cloudflare.com` and sign in *first*, then
reopen the device link in that tab. Private windows and in-app browsers break
the OAuth callback.

No OAuth at all (headless, hostile browser, or they prefer least privilege):
have them write a scoped token to `~/.config/cf-pin/api-token`, mode 600, with
`Cloudflare Tunnel: Edit`, `Access: Apps and Policies: Edit`, `DNS: Edit`.
`cf-pin` picks it up as `CLOUDFLARE_API_TOKEN` and skips the device flow.
Never accept a token pasted into chat.

Access needs a Zero Trust organization, and accounts that have never used
Access don't have one. `cf-pin` checks after sign-in and creates it on the first
`--host` publish, printing `zerotrust created Team domain <team>.cloudflareaccess.com`.
If creation fails, the usual causes are a token without
`Access: Apps and Policies: Edit`, or a team name collision — re-running picks a
fresh domain. `cf-pin init` shows the current state.

## Choosing a mode — preference order

Pick the smallest thing that works, in this order:

1. **Nobody else needs it?** Don't publish. Open `localhost:PORT` yourself, or
   port-forward (Coder's port panel, `ssh -L`, `coder port-forward`). No
   Cloudflare, no tunnel, no gate, nothing to revoke later.
2. **Someone else needs it durably** — a deployed page, a review link that has
   to keep working, anything production-facing: **named tunnel** (`--host`).
   Stable hostname, allowlist you can edit later, survives restarts.
3. **Someone else needs it for minutes** — a quick look, a class demo, a
   throwaway test: **quick tunnel** (no `--host`). Random URL, no account, but
   it dies with the process and the allowlist is frozen at launch.

Say this out loud when recommending: quick is the demo path, named is the one
you deploy, and localhost beats both when you are the only viewer. Never present
the ephemeral option as the sensible choice for something that will be linked to
tomorrow.

## Keeping it up (optional)

`cf-pin service install --host H` makes the link come back after a restart;
`--method` chooses how, and `auto` (default) picks one that exists:

| Method | Needs | Fires when |
|---|---|---|
| `systemd` | systemd user session | boot (with linger) |
| `launchd` | macOS | login |
| `cron` | `crontab` + a running cron | boot |
| `shell` | a shell rc file | you open a shell |
| `script` | nothing | whatever you hook it to |

Pick deliberately when systemd is missing: containers usually have neither
systemd nor cron, so `auto` lands on `script` — say that plainly rather than
implying the link survives a rebuild. Use `cron` only after confirming a cron
daemon actually runs (`crontab -l` can succeed while nothing executes), and
`shell` only when "starts when I open a terminal" is acceptable. `print` renders
any method's artifact without installing it, which is the safe way to show a
user what will be written.

All methods exec the same idempotent runner (`pgrep` guard), so double-hooking
`@reboot` and a login shell still yields one tunnel.

Be precise about what that covers, because the distinction is the whole point:

| Shared target | What the service restarts |
|---|---|
| `--file` / `--dir` | everything — cf-pin owns a stdlib static server and the tunnel |
| `--port` / `--url` | **the tunnel only** — the app is somebody else's process |

For an app, say so out loud: the tunnel will come back, the origin won't, and
the URL serves `502` while `status` still says the tunnel is healthy. The app
needs its own autostart. `cf-pin start` already warns when the target port is
dead; echo that warning in the handoff instead of implying the link is durable.

In a container there is no init system: `install` falls back to writing
`~/.config/cf-pin/autostart-<host>.sh` for the host's start hook, and nothing
survives a rebuild.

## Verify before you report success

Never trust the banner. A share is only working when the public URL answers
`302` to `*.cloudflareaccess.com`:

```bash
curl -s -o /dev/null -w '%{http_code} %{redirect_url}\n' https://HOST
```

`200` means the gate is missing — stop and fix the allowlist before sending the
link anywhere. `403` from the edge is a bot check on non-browser clients, not a
broken gate; confirm in a real browser.

## Rules

- **Ask what to expose.** Never publish the first port you find. List what's
  actually listening and confirm the target, the subdomain, and the initial
  emails before touching Cloudflare.
- **An empty allowlist locks everyone out.** Require at least one address.
- **Never take a token or password in chat.** If OAuth is unusable, have the
  user write a scoped token to `~/.config/cf-pin/api-token` (mode 600); `cf`
  picks it up as `CLOUDFLARE_API_TOKEN`.
- **Say what "permanent" means.** In a dev container the tunnel dies with the
  container unless something runs `cf-pin start` at boot.
- **Quick tunnels are rate-limited** (`429 Tunnelstore request failed`). Space
  attempts by a minute; don't loop restarts.

Full docs, errors and fixes: [README.md](https://github.com/NousResearch/hermes-agent/blob/main/optional-skills/devops/cf-pin/../../README.md),
[references/troubleshooting.md](https://github.com/NousResearch/hermes-agent/blob/main/optional-skills/devops/cf-pin/references/troubleshooting.md).
