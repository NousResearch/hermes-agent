---
sidebar_position: 2
---

# Agents: Running Multiple Agents [#profiles-running-multiple-agents]

Run multiple independent Hermes agents on the same machine — each with its own config, API keys, memory, sessions, skills, and gateway state.

## What are agents? [#what-are-profiles]

An agent is a separate Hermes home directory. Each agent gets its own directory containing its own `config.yaml`, `.env`, `SOUL.md`, memories, sessions, skills, cron jobs, and state database. Hermes recognises a directory under `~/.hermes/profiles/` as an agent only when it carries one of those identity files (`config.yaml`, `.env`, `SOUL.md`, `profile.yaml`, `auth.json`, `state.db`); a bare directory left behind by logging or cron is ignored by `profile list`, gateways and `-p`. Agents let you run separate assistants for different purposes — a coding assistant, a personal bot, a research agent — without mixing up Hermes state.

:::caution[Give every running agent its own home]
Never point two agent processes at the same Hermes home. Both write memory automatically, and each loads the other's writes into its system prompt at session start — so two writers on one home compound each other's state until it stops being anything you configured. Agents exist exactly to prevent this; agents that need shared memory should use an [external memory provider](./features/memory-providers.md) instead.
:::

When you create an agent, it automatically becomes its own command. Create an agent called `coder` and you immediately have `coder chat`, `coder setup`, `coder gateway start`, etc.

### Agents, running agents, and bots [#profiles-agents-and-bots]

These terms describe different parts of Hermes:

- **Agent** is the persistent home for an assistant's configuration and data.
  It keeps the same state across conversations and restarts. Agents were called
  profiles before, which is why the CLI manages them with `hermes profile`.

- **Running agent** is the Hermes assistant process that uses that configuration
  and state. "Hermes Agent" also names the product.

- **Roster agent** is an agent presented as a named entry in the Desktop and
  Webapp [Agents](./bot-mode.md) roster, with an avatar and a persistent agent chat.
  The same agent remains accessible from the CLI. An agent joins the roster when
  the Agents pane stores its roster presentation (title, avatar, section, hidden
  state) in the agent's metadata and pins its canonical agent chat. An agent you
  only ever drive from the CLI, Docker, or a gateway and never add to the roster
  stays off it.

- **Messaging bot** is an account on a platform such as Telegram, Discord, or
  Slack, connected to Hermes through the gateway. Its
  [bot token](#different-bot-tokens) identifies that platform account.

- **Subagent** is a child assistant spawned by
  [`delegate_task`](./features/delegation.md) for a task, with a fresh
  conversation. A separate conversation is different from a separate agent.

## Quick start

```bash
hermes profile create coder       # creates profile + "coder" command alias
coder chat                        # start chatting (keys and model come from the current profile)
```

That's it. `coder` is now its own Hermes agent with its own config, memory, and state.

## Creating an agent [#creating-a-profile]

:::tip
Quickest setup: run `hermes setup --portal` inside the new agent to wire up models + tools at once. See [Nous Portal](../integrations/nous-portal.md).
:::

### Blank agent [#blank-profile]

```bash
hermes profile create mybot
```

Creates a fresh agent with bundled skills seeded. It gets the current agent's API keys (bot tokens and allowlists left out) and model, and shares the default agent's logins, the same as the Desktop **New agent** dialog's "Share keys & accounts" default. Run `mybot setup` for its gateway tokens.

If a cloned agent has no model selection of its own, creation inherits the current agent's model without querying the provider's model catalog. The selected provider and model stay pinned to the source selection; URL and credential references still use the new agent's environment. The source's model-level key, key pointer and context-length settings are not copied. Explicit model selections continue to be validated.

- `--isolated-auth` copies the logins (`auth.json`) once instead of sharing them. An agent created from a named agent always gets a copy of that agent's logins; its subscription (single-use OAuth) logins can't be copied, so for those providers the new agent reads the default agent's and `profile create` says which. The exception is a provider for which the copy's saved logins (`auth.json`) kept another credential (a stored API key, or for Nous an agent key): the new agent uses that instead.
- `--no-credentials` copies no keys, logins or model; run `mybot setup` afterwards.
- `--provider <provider> --model <model>` gives the agent its own model instead of the current agent's. A model the provider rejects creates nothing.

When a gateway is running for the current agent, `profile create` asks it to make the agent, so the CLI, the dashboard and the Desktop app all create through the same running process. With `HERMES_TUI_GATEWAY_URL` set, the agent is made on that gateway's machine; if it can't be reached the command fails and nothing is created locally. With no gateway running, the agent is made in the terminal's own process, as before.

If you plan to use this agent as a kanban worker (or want the kanban orchestrator to route work to it), pass `--description "<role>"` at create time so the orchestrator knows what it's good at:

```bash
hermes profile create researcher --description "Reads source code and external docs, writes findings."
```

You can also set or auto-generate the description later with `hermes profile describe` — see the [Kanban guide](./features/kanban#auto-vs-manual-orchestration) for the full routing model.

### Clone config only (`--clone`)

```bash
hermes profile create work --clone
```

Copies your current agent's `config.yaml`, `.env`, `SOUL.md`, skills, and the curated memory files `memories/MEMORY.md` and `memories/USER.md` into the new agent — memory is treated as part of the agent's identity, like `SOUL.md`. If `config.yaml` selects an external memory provider (`memory.provider`), that provider's own config travels too — its `<provider>/` directory or `<provider>.json` under the agent home, e.g. `hindsight/config.json` — so the clone's memory is available instead of silently off; a cloned `local_embedded` hindsight config still shares the source's embedded daemon and bank until you give the clone its own hindsight `profile`/`bank_id` ([#81815](https://github.com/NousResearch/hermes-agent/issues/81815)). Installed plugins travel too: `plugins/` (catalog, Git and hand-installed plugins, plus their install records) is copied, so a memory provider installed from the plugin catalog keeps working in the clone at the same revision and keeps its catalog install record. Plugin Python dependencies live in the shared environment and are not reinstalled. Sessions, `state.db`, cron jobs and everything else start empty. For a blank memory as well, create the agent without `--clone` or delete the two files afterwards; the agent never falls back to another agent's memory when they are absent. Edit `~/.hermes/profiles/work/.env` for different API keys, or `~/.hermes/profiles/work/SOUL.md` for a different personality.

#### Keep a clone's imported agent setups synced (`--sync-imports`)

If the source agent has run [`hermes import-agent`](./import-from-other-agents.md) (the `agent-importers` plugin), its `import-sync.json` records which external Claude Code / Codex / Cursor trees it imported. `--clone` leaves that manifest behind, so the clone gets a one-off copy of those skills and memories and stops there. Add `--sync-imports` to carry the manifest over:

```bash
hermes profile create work --clone --sync-imports
hermes -p work import-agent --sync        # pulls changes from the same ~/.claude / ~/.codex / ~/.cursor
```

This is explicit, opt-in and one-directional, and it links the clone to the **external agent trees only** — never to the source agent. Both agents stay independent islands: editing the source's `config.yaml`, `SOUL.md` or skills afterwards never reaches the clone. `--clone-all` copies the manifest as part of the full copy.

### Clone everything (`--clone-all`)

```bash
hermes profile create backup --clone-all
```

Copies **everything** — config, API keys, personality, all memories, skills, plugins. A complete working snapshot. Per-agent history is excluded (session history, `state.db`, `backups/`, `state-snapshots/`, `checkpoints/`) — these belong to the source agent and can reach tens of GB. When cloning from the default agent, the local-model runtime trees (`models/`, `runtimes/`, `node/` — downloaded weights and managed binaries, re-fetched on demand) are skipped too, as `hermes backup` already does, along with the host's own `portal-recovery/` and `lost+found/` at the root of `~/.hermes` (Hermes Cloud's recovery snapshots and the volume's `lost+found/`, often unreadable by the agent). Same-named folders inside a skill or a named agent are still copied. **Cron jobs are not cloned** either: they are scheduled work bound to the source agent and its delivery channel, and a clone that inherited them would run every job twice (two gateways, same job ids). The new agent starts with an empty `cron/`. For a full backup including history and cron jobs, use `hermes profile export` or `hermes backup` instead.

:::note[OAuth logins are shared, not copied]
Anthropic (Claude Pro/Max), OpenAI Codex, xAI OAuth, and Nous Portal logins use **single-use refresh tokens** — a copy of one is not a second credential, it is the same credential with two owners, and the first agent to refresh it revokes it for every other copy. `--clone-all` (and a logins copy made by `--isolated-auth` or from a named agent) therefore drops those OAuth rows from the copy. The new agent keeps reading the login from the root `~/.hermes/auth.json` unless the copy's saved logins (`auth.json`) kept another credential for that provider (a stored API key, or for Nous an agent key), which it uses instead. A key in the agent's `.env` does not shadow the root login. A token refresh performed inside any agent is written back to root, so all agents stay signed in. Static API keys are copied as usual. To give an agent its own separate OAuth login, run `hermes -p <name> auth add <provider>` inside it. That login is saved in the agent's own `auth.json`, also when root has no login for the provider yet, and from then on the agent uses it instead of the root login; root's `auth.json` is not changed. `hermes -p <name> auth list` and `hermes -p <name> auth status <provider>` print `inherited from the default profile` while the agent still uses root's login; [`auth.inherit_default_logins: false`](#own-logins-only) stops the sharing. If the login cannot be saved, the command fails with an error instead of printing `Added`.
:::

### Keep an agent on its own logins [#own-logins-only]

A named agent uses the default agent's logins and stored API keys for every provider it has none for, so those requests run and bill on the default agent's account. To stop that for one agent, set `auth.inherit_default_logins` to `false` (default: `true`) in its config and sign it in itself:

```bash
hermes -p work config set auth.inherit_default_logins false
hermes -p work auth add openai-codex
```

- A provider the agent has no login or key for now reads as signed out. Keys in the agent's own `.env` keep working.
- The Nous Portal sign-in that agents share is not offered to this agent, and signing it in or out of Nous leaves the shared one alone. That includes a login this agent itself shared before the setting was turned off: the other agents can still use it after `hermes -p work auth logout nous`.
- Logins and keys already copied into the agent's `auth.json` stay. Check with `hermes -p work auth list` and drop them with `hermes -p work auth remove`. Drop a copied OAuth login before the agent uses it: as each refresh of one copy revokes the other, it could sign the default agent out. A Nous login imported from the shared one is still the same account: sign the agent in to Nous again right after turning the setting off.
- Restart the agent's gateway and start new chats after changing the setting: a chat that is already running can keep sending the login it holds. A session with a frozen config, such as a Kanban worker's, keeps the value it started with.
- `hermes -p work cloud ...` always uses the default agent's Nous login, and a run with `--ignore-user-config` or `--safe-mode` ignores this setting like any other.
- With [Remote Config](./remote-config.md), the login that fetches the agent's settings at startup is chosen before this setting is known, so it can still be the shared one. After that the agent needs its own Nous login: without one it cannot save settings or receive changes until it restarts.

The setting does nothing in the default agent. It separates accounts and billing; it is not a security boundary, since agents of one OS user can read each other's files.

### Clone from a specific agent [#clone-from-a-specific-profile]

```bash
hermes profile create work --clone-from coder
```

`--clone-from <source>` selects the source agent directly and implies a config/skills/SOUL clone. Combine it with `--clone-all` when you want a full copy of that source agent:

```bash
hermes profile create work-backup --clone-from coder --clone-all
```

### Messaging channels are never cloned (`--clone-channels` to opt in)

Every clone — `--clone`, `--clone-from`, `--clone-all`, and the dashboard / Desktop / TUI
"clone from agent" option — copies the source **without its messaging channels**: bot tokens
and allowlists (`TELEGRAM_BOT_TOKEN`, `DISCORD_ALLOWED_USERS`, `WHATSAPP_ENABLED`,
`API_SERVER_KEY`, `WEBHOOK_SECRET`, …), the `platforms:` / `telegram:` / `discord:` sections of
`config.yaml`, `gateway.multiplex_profiles` / `profile_routes`, and (for `--clone-all`) the
pairing store, WhatsApp session and other per-bot state. Provider and tool API keys, the model
block, memory settings, skills and `SOUL.md` are copied as before. The command prints which
platforms were left behind.

The reason is that a bot can only belong to one agent: two standalone gateways holding the
same token fight over its long-poll, and a [multiplexed gateway](./multi-profile-gateways.md)
parks the duplicate adapter (and `hermes gateway migrate --multiplex` refuses with one
duplicate-credential blocker per platform). Configure the new agent's own bots with
`hermes -p <name> setup` or the dashboard Messaging page.

```bash
hermes profile create twin --clone --clone-channels   # keep the source's bots anyway
```

`--clone-channels` is refused when a running multiplexed gateway already serves the source
(the copy would be parked immediately) — from the CLI, the dashboard and the TUI alike — and
otherwise prints a warning naming the platforms now shared with the source. It is an error
without a clone flag. `hermes profile list` prints the same warning for any existing
agent whose bot credential is byte-identical to the default's, so older clones surface
before they bite.

**What counts as a channel setting** — the inventory is ownership-based and is judged in the
*source* agent's plugin scope (its private `plugins/` adapters included):

- every key an adapter declares (tokens, app/client ids, allowlists, allow-all switches, home
  channels) and every key under its `<PLATFORM>_` prefix, including historical aliases
  (`WECOM_*`, `SMS_*`/`TWILIO_*`, `QQ_*`, `HASS_*`, `EMAIL_*`);
- gateway-wide channel policy `GATEWAY_ALLOW_ALL_USERS` / `GATEWAY_ALLOWED_USERS` and the
  relay enrollment identity `GATEWAY_RELAY_ID` / `GATEWAY_RELAY_SECRET` / `GATEWAY_RELAY_DELIVERY_KEY`;
- for `--clone-all`, per-bot state files **and directories** (`platforms/`, pairing ledgers,
  `google_chat_user_tokens/`, `<platform>_*`).

Credentials that a messaging adapter shares with a non-channel capability — `HASS_TOKEN`/`HASS_URL`
(also the Home Assistant plugin's tools; plugin adapters declare these as `shared_env_prefixes`), `TWILIO_*` (also the telephony skill), `EMAIL_*` (also
mail-sending scripts) — are stripped **only when the source's gateway would run that adapter**
(the platform is enabled in its `config.yaml`, or its credential set is complete and not
explicitly disabled). A source with `platforms.homeassistant.enabled: false` uses `HASS_TOKEN`
as a tool key, so the clone keeps it. Allowlists and ports under those prefixes are always
channel-only and always stripped.

Clones are built in a hidden staging directory beside `profiles/` and published with one
rename after the strip, so a running multiplexer (which rescans `profiles/` on create) can
never start adapters on a half-copied tree. A symlinked source `.env`/`config.yaml` is
materialized as a private copy first — the clone never writes through to the source.

:::tip[Honcho memory + agents]
Memory providers get a hook when an agent that selects them is created or renamed. Honcho (1.2.0 and later) uses it to give a cloned agent its own AI peer in the same user workspace, and keeps that peer on rename; for an imported agent, run `hermes honcho sync`. Each agent builds its own observations and identity. See [Honcho -- multiple agents](./features/memory-providers.md#honcho) for details.
:::

## Using agents [#using-profiles]

### Command aliases

Every agent automatically gets a command alias at `~/.local/bin/<name>`:

```bash
coder chat                    # chat with the coder agent
coder setup                   # configure coder's settings
coder gateway start           # start coder's gateway
coder doctor                  # check coder's health
coder skills list             # list coder's skills
coder config set model.default anthropic/claude-sonnet-4
```

The alias works with every hermes subcommand — it's just `hermes -p <name>` under the hood.

### The `-p` flag

You can also target an agent explicitly with any command:

```bash
hermes -p coder chat
hermes --profile=coder doctor
hermes chat -p coder -q "hello"    # works in any position
```

### Sticky default (`hermes profile use`)

```bash
hermes profile use coder
hermes chat                   # now targets coder
hermes tools                  # configures coder's tools
hermes profile use default    # switch back
```

Sets a default so plain `hermes` commands target that agent. Like `kubectl config use-context`.

If the sticky agent's directory is deleted by hand, Hermes refuses to run ordinary commands
in the default agent instead, since they would read or write the wrong agent's state. Only
the ways out still run, with a warning: `hermes profile list`, `hermes profile use default`, and
`hermes uninstall` without `--data` or `--full` (those two stay refused; the interactive
uninstall menu still offers a full wipe of the default agent behind its confirmation prompts).

### Knowing where you are

The CLI always shows which agent is active:

- **Prompt**: `coder ❯` instead of `❯`
- **Banner**: Shows `Profile: coder` on startup
- **`hermes profile`**: Shows current agent name, path, model, gateway status

## Agents vs workspaces vs sandboxing [#profiles-vs-workspaces-vs-sandboxing]

Agents are often confused with workspaces or sandboxes, but they are different things:

- An **agent** gives Hermes its own state directory: `config.yaml`, `.env`, `SOUL.md`, sessions, memory, logs, cron jobs, and gateway state.
- A **workspace** or **working directory** is where terminal commands start. That is controlled separately by `terminal.cwd`.
- A **sandbox** is what limits filesystem access. Agents are **not** sandboxes.

On the default `local` terminal backend, the agent still has the same filesystem access as your user account. A separate agent does not stop it from accessing folders outside its own directory.

If you want an agent to start in a specific project folder, set an explicit absolute `terminal.cwd` in that agent's `config.yaml`:

```yaml
terminal:
  backend: local
  cwd: /absolute/path/to/project
```

Using `cwd: "."` on the local backend means "the directory Hermes was launched from", not "the agent directory".

Also note:

- `SOUL.md` can guide the model, but it does not enforce a workspace boundary.
- Changes to `SOUL.md` take effect cleanly on a new session. Existing sessions may still be using the old prompt state.
- Asking the model "what directory are you in?" is not a reliable isolation test. If you need a predictable starting directory for tools, set `terminal.cwd` explicitly.

## Running gateways

One gateway per machine serves every agent. Run it from the default agent; it connects each agent's own bot tokens and keeps each agent's sessions, memory and config separate:

```bash
hermes gateway start          # the host gateway: serves default, coder, assistant, ...
hermes gateway status
```

A named agent does not get a gateway of its own: `coder gateway start` or `coder gateway install` is refused and points you at the host gateway. If an older install still runs one gateway per agent, fold them onto one with `hermes gateway migrate --multiplex`. See [Running many gateways at once](./multi-profile-gateways.md#no-new-per-profile-gateways) for the details and the remaining exceptions.

### Different bot tokens

Each agent has its own `.env` file. Configure a different Telegram/Discord/Slack bot token in each:

```bash
# Edit coder's tokens
nano ~/.hermes/profiles/coder/.env

# Edit assistant's tokens
nano ~/.hermes/profiles/assistant/.env
```

### Safety: token locks

If two agents accidentally use the same bot token, the second gateway will be blocked with a clear error naming the conflicting agent. Supported for Telegram, Discord, Slack, WhatsApp, and Signal.

### Persistent services

```bash
hermes gateway install        # creates the hermes-gateway systemd/launchd service (Scheduled Task on Windows)
```

That one service serves every agent. A separate per-agent service (`hermes-gateway-<name>`) is only for a fleet split across UNIX users or a `HERMES_HOME` outside `profiles/`, and needs `--force`: `hermes -p coder gateway install --force`.

:::note[Inside the official Docker image]
Per-agent gateways are supervised by [s6-overlay](https://github.com/just-containers/s6-overlay) (PID 1 in the container), so `hermes profile create <name>` automatically registers an s6 service slot at `/run/hermes-service/gateway-<name>/`. `hermes -p <name> gateway start/stop/restart` dispatches to `s6-svc` instead of spawning a bare process — crashes are auto-restarted and `docker restart` preserves the previously-running set of gateways. See [Per-agent gateway supervision](./docker.md#per-profile-gateway-supervision) for details.
:::

## Configuring agents [#configuring-profiles]

Each agent has its own:

- **`config.yaml`** — model, provider, toolsets, all settings
- **`.env`** — API keys, bot tokens
- **`SOUL.md`** — personality and instructions

```bash
coder config set model.default anthropic/claude-sonnet-4
echo "You are a focused coding assistant." > ~/.hermes/profiles/coder/SOUL.md
```

If you want this agent to work in a specific project by default, also set its own `terminal.cwd`:

```bash
coder config set terminal.cwd /absolute/path/to/project
```

### From the dashboard

The [web dashboard](features/web-dashboard.md#managing-multiple-profiles)
is a machine-level surface that can manage **any** agent's config, API
keys, skills, MCPs, and model via the agent switcher in its sidebar — no
per-agent dashboard needed. `coder dashboard` routes to the machine
dashboard with the `coder` agent preselected. The dashboard's Chat tab
also follows the switcher, spawning a conversation under the selected
agent's home.

Note: "Set as active" on the dashboard's Profiles page is the sticky
default for **future CLI/gateway runs** (same as `hermes profile use`) —
to edit an agent from the dashboard, use the switcher instead.

## Updating

`hermes update` pulls code once (shared) and syncs new bundled skills to **all** agents automatically:

```bash
hermes update
# → Code updated (12 commits)
# → Skills synced: default (up to date), coder (+2 new), assistant (+2 new)
```

User-modified skills are never overwritten.

Dependency preparation reads every agent's `config.yaml` to compute the
plugin set the shared environment must carry. An agent whose `config.yaml`
does not parse (or whose `plugins` / `memory` sections have the wrong shape)
fails that step for the whole install — see
[Dependency preparation and preservation](./features/plugins.md#dependency-preparation-and-preservation).

## Managing agents [#managing-profiles]

```bash
hermes profile list           # show all profiles with status
hermes profile show coder     # detailed info for one profile
hermes profile rename coder dev-bot   # rename (updates alias; removes the old name's gateway service)
hermes profile migrate-identity coder dev-bot   # retry a rename's identity migration
hermes profile purge-identity dev-bot   # retry a delete's identity purge
hermes profile export coder   # pack into ~/.hermes/profile-exports/coder-<timestamp>.tar.gz (shareable; keys stripped)
hermes profile import coder.tar.gz   # install an archive as a new profile
```

In chat, the same two live as `/backup export` and `/backup import` — and in the desktop app as **⌘K → Export agent…** / **Import agent…**. See [Sharing an agent](#sharing-a-profile).

### Naming the default agent [#naming-the-default-profile]

The default agent's internal ID is always `default` — it can't be truly
renamed because `~/.hermes` is the installation root. Renaming it instead
sets a **display name**, which UI surfaces show in place of the bare ID:

```bash
hermes profile rename default Harumesu   # Unicode fine: 小助手
```

The display name appears in `hermes profile list`/`show`, the `/profile`
chat command, the dashboard, and the desktop app (including the Agents
roster). It is presentation-only: `-p default`, service names, cron jobs,
and every other reference keep using the canonical `default` ID. It is
stored as `display_name` in `~/.hermes/profile.yaml`; remove that line to
revert. Named agents can carry a `display_name` too (it survives a real
rename), but `rename` for them still renames the agent itself.

## Deleting an agent [#deleting-a-profile]

```bash
hermes profile delete coder
```

This stops the gateway, removes the systemd/launchd service, removes the command alias, and deletes all agent data. You'll be asked to type the agent name to confirm.

Use `--yes` to skip confirmation: `hermes profile delete coder --yes`

:::note
You cannot delete the default agent (`~/.hermes`). To remove everything, use `hermes uninstall`.
:::

## Tab completion

```bash
# Bash
eval "$(hermes completion bash)"

# Zsh
eval "$(hermes completion zsh)"
```

Add the line to your `~/.bashrc` or `~/.zshrc` for persistent completion. Completes agent names after `-p`, agent subcommands, and top-level commands.

## How it works

Agents use the `HERMES_HOME` environment variable. When you run `coder chat`, the wrapper script sets `HERMES_HOME=~/.hermes/profiles/coder` before launching hermes. Since 119+ files in the codebase resolve paths via `get_hermes_home()`, Hermes state automatically scopes to the agent's directory — config, sessions, memory, skills, state database, gateway PID, logs, and cron jobs.

This is separate from terminal working directory. Tool execution starts from `terminal.cwd` (or the launch directory when `cwd: "."` on the local backend), not automatically from `HERMES_HOME`.

On host installs, tool subprocesses keep your real OS-user `HOME` by default so
existing CLI credentials under `~` keep working across agents. Agent data is
isolated by `HERMES_HOME`, not by changing `HOME`. Container backends still use
`{HERMES_HOME}/home` for persistent tool state, and host users who need strict
per-agent tool config can opt in with `terminal.home_mode: profile`.

This means two things that are easy to mix up:

- `HERMES_HOME` is the agent boundary. It controls Hermes config, `.env`,
  memory, sessions, skills, logs, cron jobs, gateway state, and other Hermes
  data.
- `HOME` is the operating-system/user home that external CLIs expect. On host
  installs, Hermes keeps it as the real user home by default so tools like
  `git`, `ssh`, `gh`, `az`, `npm`, Claude Code, and Codex find the same
  credentials they use in your normal shell.

The tradeoff is that host agents share normal user-level CLI state by default.
If you need separate CLI identities per agent, set `terminal.home_mode:
profile` in that agent's `config.yaml`. In that mode Hermes launches tool
subprocesses with `HOME={HERMES_HOME}/home`; you then need to initialize or link
the agent-specific `~/.ssh`, `~/.gitconfig`, `~/.config/gh`, cloud CLI auth,
Claude/Codex auth, npm state, and similar files inside that agent home.

Hermes also exposes `HERMES_REAL_HOME` to subprocesses so scripts can still find
the actual account home when `home_mode: profile` is active.

The default agent is simply `~/.hermes` itself. No migration needed — existing installs work identically.

## Sharing an agent [#sharing-a-profile]

An agent you built on one machine can go to another — your own workstation, a teammate's laptop, or the community. Two paths:

**Send a file.** `/backup export` packs the agent into one `.tar.gz` — skills, memory, persona, crons, plugins, settings, and (from the desktop) your theme and layout. API keys are stripped. The recipient runs `/backup import`. Approvals stay with the machine that gave them: an imported agent starts without shell-hook approvals (`shell-hooks-allowlist.json`, `hooks_auto_accept`), plugin capability grants or saved `command_allowlist` entries, even when moving your own agent. The same goes for the directories you trusted (`skills.trusted_project_dirs`, `lsp.trusted_workspaces`) and for the settings that run a program while Hermes loads the agent's keys (`secrets.command`, `secrets.onepassword.binary_path`), and for the server that receives your Bitwarden or 1Password Connect token (`secrets.bitwarden.server_url`, or `BWS_SERVER_URL`, `BWS_CONFIG_FILE` and `OP_CONNECT_HOST`, also in the archive's `.env` or `.op.env`). When the shared agent named such a server, `secrets.bitwarden.enabled` or `secrets.onepassword.enabled` is left out too, so set the server before you turn that source back on. A `PATH` in the archive's `.env` or `.op.env` is not copied either. The import names the ones it left out, so you can set them again. Other names in these two files, and at the top level of `config.yaml`, are copied as shipped and not listed. That includes names the Bitwarden and 1Password programs use too, such as `HOME`, `BWS_PROFILE`, `OP_CONFIG_DIR` and the proxy and certificate settings. If the agent comes from someone else, read these files before you start it with your own Bitwarden or 1Password token. To review a user plugin’s capabilities, run `hermes -p <name> plugins enable <plugin>` interactively. Noninteractive sessions skip unapproved hooks. When replacing an existing distribution config, Hermes stops if either config cannot be read or parsed. Correct the file and retry to keep the recipient’s approvals.

Machine-specific PM state is not portable. Export, import, and distribution
install exclude `installs/`, `tools/`, and `cache/` at an agent's root.
Backup and restore apply the same rule to the default home and named agents.
Older archives cannot replace the destination machine's PM selections or tools.
Files such as `plugins/example/facts.json` and `skills/example/tools/helper.py`
remain user data and are preserved. Install dependencies on the destination
through [PM](../reference/package-management.md), rather than copying environments.

```bash
# In chat, run /export, hand over the file, and they run /import on it
hermes profile export coder -o ./coder.tar.gz
hermes profile import ./coder.tar.gz --name coder
```

**Publish a distribution.** Package the agent as a **git repository** so recipients install it with one command and pull versioned updates later. Carries the SOUL, config, skills, cron jobs, and MCP connections; credentials, memories, and sessions stay per-machine.

```bash
# Install a whole agent from a git repo
hermes profile install github.com/you/research-bot --alias

# Update later when the author ships a new version (keeps your memories + .env)
hermes profile update research-bot
```

Use an export file for a one-time handoff or a move; use a distribution for an agent you'll keep shipping. See **[Agent Distributions: Share a Whole Agent](./profile-distributions.md)** for both — the comparison table, authoring, publishing, update semantics, and the security model.
