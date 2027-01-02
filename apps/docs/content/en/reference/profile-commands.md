---
sidebar_position: 7
---

# Agent Commands Reference [#profile-commands-reference]

This page covers all commands related to [Hermes agents](../user-guide/profiles.md). For general CLI commands, see [CLI Commands Reference](./cli-commands.md).

## `hermes profile`

```bash
hermes profile <subcommand>
```

Top-level command for managing agents. Running `hermes profile` without a subcommand shows help.

| Subcommand | Description |
|------------|-------------|
| `list` | List all agents. |
| `use` | Set the active (default) agent. |
| `create` | Create a new agent. |
| `describe` | Read or set an agent's description (used by the kanban orchestrator for routing). |
| `configure` | Replace an agent's persona (SOUL.md) from a file, atomically. |
| `delete` | Delete an agent. |
| `show` | Show details about an agent. |
| `alias` | Regenerate the shell alias for an agent. |
| `rename` | Rename an agent. |
| `export` | Export an agent to a tar.gz archive. |
| `import` | Import an agent from a tar.gz archive. |
| `install` | Install an agent distribution from a git URL or local directory. See [Agent Distributions](../user-guide/profile-distributions.md). |
| `update` | Re-pull a distribution-managed agent and re-apply its bundle. For an agent from Hermes Market, review the update first. |
| `setup` | Review or retry the plugins of an agent from Hermes Market. |
| `validate` | Check an agent package before submitting it to the Marketplace. |
| `info` | Show distribution metadata for an agent (origin URL, commit, last update). |

## `hermes profile list`

```bash
hermes profile list
```

Lists all agents. The currently active agent is marked with `*`.

**Example:**

```bash
$ hermes profile list
  default
* work
  dev
  personal
```

No options.

## `hermes profile use`

```bash
hermes profile use <name>
```

Sets `<name>` as the active agent. All subsequent `hermes` commands (without `-p`) will use this agent.

| Argument | Description |
|----------|-------------|
| `<name>` | Agent name to activate. Use `default` to return to the base agent. |

**Example:**

```bash
hermes profile use work
hermes profile use default
```

## `hermes profile create`

```bash
hermes profile create <name> [options]
```

Creates a new agent.

| Argument / Option | Description |
|-------------------|-------------|
| `<name>` | Name for the new agent. Must be a valid directory name (alphanumeric, hyphens, underscores). |
| `--clone` | Copy `config.yaml`, `.env`, `SOUL.md`, skills, the curated `memories/MEMORY.md` / `memories/USER.md`, and the active `memory.provider`'s own config (`<provider>/` or `<provider>.json`, e.g. `hindsight/config.json`) from the current agent. Sessions, `state.db` and cron jobs are not copied. Messaging bot tokens and allowlists are left behind unless you add `--clone-channels`. |
| `--clone-all` | Copy everything (config, memories, skills, plugins) from the current agent. Excludes per-agent history: sessions, `state.db`, backups, state-snapshots, checkpoints — and cron jobs, which stay bound to the source agent (a clone that inherited them would fire every job twice). When the source is the default agent, the machine-scoped local-model trees (`models/`, `runtimes/`, `node/`) are also skipped — the same trees `hermes backup` excludes — and so are the host's own `portal-recovery/` and `lost+found/` at the root of `~/.hermes` (Hermes Cloud's recovery snapshots and the volume's `lost+found/`, often unreadable by the agent). `shared-plugin-data/` is skipped too, because every agent already uses the one copy at the root. |
| `--clone-from <profile>` | Clone config/skills/SOUL from a specific agent instead of the current one. Implies `--clone` unless paired with `--clone-all`. |
| `--clone-channels` | Also copy the source agent's messaging channels (bot tokens, allowlists, platform sections). Two agents holding one bot token collide, so this is refused while a running multiplexed gateway serves the source. See [Messaging channels are never cloned](../user-guide/profiles.md#messaging-channels-are-never-cloned---clone-channels-to-opt-in). |
| `--sync-imports` | With `--clone` / `--clone-from`: also carry over the [`hermes import-agent`](../user-guide/import-from-other-agents.md) sync manifest, so the new agent stays registered against the same Claude Code / Codex trees (`hermes -p <name> import-agent --sync`). Config is never synced from the source agent. |
| `--isolated-auth` | Copy the logins (`auth.json`) once instead of sharing the default agent's. Single-use OAuth logins are left out of the copy and read from the default agent, unless the copy kept another credential for that provider (an API key, or for Nous an agent key). Cloning from a named agent always copies its logins this way. |
| `--no-credentials` | Copy no API keys, logins or model from the launch agent; run `<name> setup` afterwards. Not combinable with `--clone*`, which copies the source's keys. The default agent's logins stay readable for any provider the new agent has not signed in to. |
| `--no-alias` | Skip wrapper script creation. |
| `--description "<text>"` | One- or two-sentence description of what this agent is good at. Used by the kanban orchestrator to route tasks based on role instead of agent name alone. Skip and add later via `hermes profile describe`. Persisted in `<profile_dir>/profile.yaml`. |
| `--no-skills` | Create an **empty** agent with zero bundled skills enabled. Writes a `.no-bundled-skills` marker into the agent so future `hermes update` runs won't re-seed the bundled set, and refuses to combine with `--clone`, `--clone-from`, or `--clone-all` (which would copy skills in anyway). Useful for narrow orchestrator agents or sandbox agents that should not inherit the full skill catalog. To toggle this on an already-created agent (including the default `~/.hermes`), use `hermes skills opt-out` / `hermes skills opt-in`. |

Creating an agent does **not** make that agent directory the default project/workspace directory for terminal commands. If you want an agent to start in a specific project, set `terminal.cwd` in that agent's `config.yaml`.

**Examples:**

```bash
# Blank profile — needs full setup
hermes profile create mybot

# Clone config only from current profile
hermes profile create work --clone

# Clone everything from current profile
hermes profile create backup --clone-all

# Clone config from a specific profile
hermes profile create work2 --clone-from work

# Clone everything from a specific profile
hermes profile create work2-backup --clone-from work --clone-all
```

## `hermes profile describe`

```bash
hermes profile describe [<name>] [options]
```

Read or set an agent's description. The description is consumed by the kanban orchestrator to route tasks based on what each agent is good at, rather than guessing from the agent name alone. Persisted in `<profile_dir>/profile.yaml` so it survives reboots and is shared with the gateway.

With no flags, prints the current description (or `(no description set for '<name>')` if empty).

| Argument / Option | Description |
|-------------------|-------------|
| `<name>` | Agent to describe. Required unless `--all --auto` is used. |
| `--text "<text>"` | Set the description to this exact text (user-authored). Overwrites any existing description. |
| `--auto` | Auto-generate a 1-2 sentence description via the auxiliary LLM, based on the agent's installed skills, configured model, and name. Configure the model under `auxiliary.profile_describer` in `config.yaml`. Auto-generated descriptions are marked `description_auto: true` so the dashboard can flag them for review. |
| `--overwrite` | With `--auto`, replace user-authored descriptions too (default: skip agents whose description was set explicitly). |
| `--all` | With `--auto`, sweep every agent missing a description. |

**Examples:**

```bash
# Read the current description
hermes profile describe researcher

# Set it explicitly
hermes profile describe researcher --text "Reads source code and writes findings."

# Let the LLM generate one
hermes profile describe researcher --auto

# Fill in descriptions for every profile that doesn't have one
hermes profile describe --all --auto
```

## `hermes profile configure`

```bash
hermes profile configure <name> --soul-file <path>
```

Replace an agent's persona file with the content of a local file, atomically. `<name>` is the agent to update; `default` always means the base home, even when the command runs inside a named profile — the target is resolved by name, not by the active `HERMES_HOME`. `--soul-file` is the UTF-8 file whose content replaces `<profile_dir>/SOUL.md`; the write goes through a temp file + atomic rename and preserves the existing file mode. Like `hermes profile create` and `hermes profile delete`, this is a host-side command at the same OS-user trust level: it does not relax the agent-side file guard, which still refuses writing another profile's SOUL.md from inside an agent. It is refused under `--ignore-user-config` / safe mode, like the gateway's persona editor. Only `SOUL.md` is replaced — `MEMORY.md` and `USER.md` are untouched.

| Argument / Option | Description |
|-------------------|-------------|
| `<name>` | Agent to update (or `default` for the base home). |
| `--soul-file <path>` | UTF-8 file whose content replaces `<profile_dir>/SOUL.md`. Required. |

**Examples:**

```bash
# Replace the researcher agent's persona from a local file
hermes profile configure researcher --soul-file ./soul.md

# Replace the base home's persona, even when run inside a named profile
hermes profile configure default --soul-file ./soul.md
```

## `hermes profile delete`

```bash
hermes profile delete <name> [options]
```

Deletes an agent and removes its shell alias.

| Argument / Option | Description |
|-------------------|-------------|
| `<name>` | Agent to delete. |
| `--yes`, `-y` | Skip confirmation prompt. |

**Example:**

```bash
hermes profile delete mybot
hermes profile delete mybot --yes
```

:::warning
This permanently deletes the agent's entire directory including all config, memories, sessions, and skills. The `default` agent (`~/.hermes`) cannot be deleted — use `hermes uninstall` to remove everything.
:::

## `hermes profile show`

```bash
hermes profile show <name>
```

Displays details about an agent including its home directory, configured model, gateway status, skills count, and configuration file status.

The skills count here (and in `hermes profile list`) is counted on the spot. The Desktop and dashboard agent lists are polled every few seconds, so they show the last known count instead and refresh it in the background — a freshly started backend may briefly show `0` skills for an agent until the first background count lands, and a skill you just installed appears in those lists within about a minute.

This shows the agent's Hermes home directory, not the terminal working directory. Terminal commands start from `terminal.cwd` (or the launch directory on the local backend when `cwd: "."`).

| Argument | Description |
|----------|-------------|
| `<name>` | Agent to inspect. |

**Example:**

```bash
$ hermes profile show work
Profile: work
Path:    ~/.hermes/profiles/work
Model:   anthropic/claude-sonnet-4 (anthropic)
Gateway: stopped
Skills:  12
.env:    exists
SOUL.md: exists
Alias:   ~/.local/bin/work
```

## `hermes profile alias`

```bash
hermes profile alias <name> [options]
```

Regenerates the shell alias script at `~/.local/bin/<name>` (`<name>.bat` on Windows). Useful if the alias was accidentally deleted or if you need to update it after moving your Hermes installation.

| Argument / Option | Description |
|-------------------|-------------|
| `<name>` | Agent to create/update the alias for. |
| `--remove` | Remove the wrapper script instead of creating it. Also removes an orphan alias whose agent was deleted: pass the alias name (`hermes doctor` lists them). |
| `--name <alias>` | Custom alias name (default: agent name). |

**Example:**

```bash
hermes profile alias work
# Creates/updates ~/.local/bin/work

hermes profile alias work --name mywork
# Creates ~/.local/bin/mywork

hermes profile alias work --remove
# Removes the wrapper script
```

## `hermes profile rename`

```bash
hermes profile rename <old-name> <new-name>
```

Renames an agent. Updates the directory and shell alias. A gateway service installed under the
old name (`hermes -p <old-name> gateway install`) is removed, whether or not the gateway is
running, because it would start the old name at the next login; reinstall it with
`hermes -p <new-name> gateway install`. Inside the Docker image the s6 gateway slot moves to the
new name.

| Argument | Description |
|----------|-------------|
| `<old-name>` | Current agent name. |
| `<new-name>` | New agent name. |

**Example:**

```bash
hermes profile rename mybot assistant
# ~/.hermes/profiles/mybot → ~/.hermes/profiles/assistant
# ~/.local/bin/mybot → ~/.local/bin/assistant
```

The rename also migrates the agent's persisted session/routing identity — session keys
(`agent:<old>:*`), `sessions.profile_name`, heartbeats, and routing/delivery rows — to the new
name. A live multiplexed gateway owns that migration (it holds the routing index in memory), so
when it is running the CLI delegates to it. Checkpoint (`/rollback`) history of workspaces that
live inside the agent directory is rekeyed to their new path as well, so it stays reachable
after the rename; `hermes profile migrate-identity` retries that step too if it was reported as
failed.

The agent keeps its seat in the group chats of every agent of the installation, with its tag, its memory of the
group and its pending work. An agent you create later under the old name is a new one: it gets none of them.
A group that still has the seat of a deleted agent with the new name stays as it is, and the command names it:
remove that seat in Manage members, then run `hermes profile migrate-identity <old-name> <new-name>`.
The same command finishes the move when `hosted_rooms.profiles` already maps the new name to another home (the
rename never overwrites that entry; change or remove it first) or when a running gateway could not make it.
Group chats left with the old name by a rename made before this version are repaired when the gateway starts, if
no agent has that name now and only one agent had it before.

## `hermes profile migrate-identity`

```bash
hermes profile migrate-identity <old-name> <new-name>
```

Retries the identity migration of a rename that already completed. Run it if `hermes profile
rename` warned that the live gateway could not migrate session identity: restart the gateway
(it reloads the routing index from the database, so the migration lands), or stop it — with no
gateway holding the store the command performs the durable rewrite itself.

The migration is driven by the rows that still name `<old>`, so `profiles/<old>` does not have
to exist; only `<new>` is checked. Idempotent — re-running a completed migration succeeds with
nothing left to rekey. Exits non-zero when a live gateway refuses the migration, when a
database rejects the rewrite (a routing collision, a lock, or one of the two databases failing
while the other succeeds), naming the database and error.

**Example:**

```bash
hermes profile rename mybot assistant
# ⚠ Profile was renamed, but the live gateway could not migrate session identity (…).
#   Restart the gateway, then run:
#     hermes profile migrate-identity mybot assistant

hermes profile migrate-identity mybot assistant
# ✓ Session/routing identity migrated: mybot → assistant
```

## `hermes profile purge-identity`

```bash
hermes profile purge-identity <name>
```

Retries the identity purge of a delete that already completed. Run it if `hermes profile delete`
reported that its session/routing identity settlement is still pending: restart the gateway (it
reloads the routing index from the database, so the purge lands), or stop it — with no gateway
holding the store the command performs the durable delete itself.

The purge keys off `<name>` alone, so the agent directory does not have to exist — but an agent
that is live again under that name is refused: identity is settled by name, so purging it would take
the new agent's routing with it. Routing keys (`agent:<name>:*`), heartbeat rows and the agent's
Telegram topic bindings/mode rows are deleted; `delivery_obligations` rows are marked `abandoned`
rather than dropped, so pending delivery state is not lost silently. Session rows are not deleted by
the purge itself — it settles identity, not history; whether a conversation record outlives a delete
is decided by `hermes profile delete`, which removes the agent's own `profiles/<name>/`, its
`state.db` included. Idempotent — re-running a completed purge succeeds with nothing left to purge.
Exits non-zero when the name is a live agent again, when a live gateway refuses the purge, or when
a database rejects the delete (a lock, or a partial failure).

**Example:**

```bash
hermes profile delete mybot
# ⚠ Profile was deleted, but the live gateway could not purge its session identity (…).
#   Restart the gateway, then run:
#     hermes profile purge-identity mybot

hermes profile purge-identity mybot
# ✓ Session/routing identity purged: mybot
```

## `hermes profile export`

```bash
hermes profile export <name> [options]
```

Exports an agent as a compressed tar.gz archive — a portable snapshot you can back up, move to another machine, or hand to someone else. `auth.json`, `.env` and the other credential stores are always excluded; see [what an export file contains](../user-guide/profile-distributions.md#what-an-export-file-contains).

Also available in chat as [`/backup export`](./slash-commands.md), and in the desktop app via **⌘K → Export agent…** or an agent square's right-click menu. A desktop export additionally stages `desktop.json` (skin, light/dark mode, custom themes, rail color, window layout) into the archive.

| Argument / Option | Description |
|-------------------|-------------|
| `<name>` | Agent to export. |
| `-o`, `--output <path>` | Output file path. Default: `~/.hermes/profile-exports/<name>-<timestamp>.tar.gz` (under the default Hermes home, never the current directory). If that directory sits inside a Git checkout, Hermes uses `~/.hermes-profile-exports/` or a per-user temp directory instead, and refuses with an error if every candidate is inside a checkout; pass `-o` in that case. |

**Example:**

```bash
hermes profile export work
# Creates ~/.hermes/profile-exports/work-<timestamp>.tar.gz and prints the path

hermes profile export work -o ./work-2026-03-29.tar.gz
```

See [Export and import an agent file](../user-guide/profile-distributions.md#export-and-import-a-profile-file) for exactly what lands in the archive and what to check before sending one to someone else.

## `hermes profile import`

```bash
hermes profile import <archive> [options]
```

Imports an agent from a tar.gz archive, as a new agent. Refuses to overwrite an existing agent, and cannot import as `default` (the built-in root agent) — pass `--name` in either case. A shell wrapper is created when the name doesn't collide with an existing command.

Also available in chat as [`/backup import`](./slash-commands.md), and in the desktop app via **⌘K → Import agent…** or the import button beside the agent rail's **+**. A desktop import also applies any bundled `desktop.json` overlay (theme, layout) and switches you into the new agent. It leaves out sign-ins (`auth.json`, MCP sign-ins) that an archive made by an older release may hold, because a copied sign-in stops working in one of the two agents; an archive's `.env` is kept.

| Argument / Option | Description |
|-------------------|-------------|
| `<archive>` | Path to the tar.gz archive to import. |
| `--name <name>` | Name for the imported agent (default: inferred from archive). |

**Example:**

```bash
hermes profile import ./work-2026-03-29.tar.gz
# Infers profile name from the archive

hermes profile import ./work-2026-03-29.tar.gz --name work-restored
```

## Distribution commands

:::tip
**New to distributions?** Start with the [Agent Distributions user guide](../user-guide/profile-distributions.md) — it covers the why, when, and how with full examples. The sections below are a dry CLI reference for when you know what you want.
:::

Distributions turn an agent into a shareable, versioned artifact published
as a **git repository**. A recipient installs the distribution with a single
command and can update it in place later without touching their local
memories, sessions, or credentials.

`auth.json` and `.env` are never part of a distribution — they stay on the
installing user's machine.

The recipient's user data (memories, sessions, auth, their own edits to
`.env`) is always preserved across the initial install and subsequent
updates.

:::info
Two ways to share an agent, and they complement each other. `hermes profile export` / `import` (also `/backup export` and `/backup import` in chat) produce a **single file** — no repo, no manifest, and a desktop export carries your theme and layout too. Distribution (`install` / `update` / `info`) publishes an agent as a **git repo** so recipients can pull versioned updates later. Backup and restore is the export file's other job. See [Two ways to share an agent](../user-guide/profile-distributions.md#two-ways-to-share-a-profile).
:::

### `hermes profile install`

```bash
hermes profile install <source> [--name <name>] [--alias] [--force] [--yes]
```

Installs an agent distribution from a git URL or a local directory.

| Option | Description |
|--------|-------------|
| `<source>` | Git URL (`github.com/user/repo`, `https://...`, `git@...`, `ssh://`, `git://`) or a local directory containing `distribution.yaml` at its root. |
| `--name NAME` | Override the agent name from the manifest. |
| `--alias` | Also create a shell wrapper (e.g. `telemetry` → `hermes -p telemetry`). |
| `--force` | Overwrite an existing agent of the same name. User data is still preserved. |
| `-y`, `--yes` | Skip the manifest-preview confirmation prompt. |

The installer shows the manifest, lists required env vars, and warns about
cron jobs before asking for confirmation. Required env vars go into a
`.env.EXAMPLE` file you copy to `.env` and fill in.

**Examples:**

```bash
# Install from a GitHub repo (shorthand)
hermes profile install github.com/kyle/telemetry-distribution --alias

# Install from a full HTTPS git URL
hermes profile install https://github.com/kyle/telemetry-distribution.git

# Install from SSH
hermes profile install git@github.com:kyle/telemetry-distribution.git

# Install from a local directory during development
hermes profile install ./telemetry/
```

### `hermes profile validate`

```bash
hermes profile validate <path> [--catalog-entry FILE] [--json]
```

Runs the agent catalog's admission checks on a package directory: private files, symlinks, keys, unreadable
files, hidden text, `distribution.yaml`, plugins, MCP servers and the security scan. It reads every file,
runs none of them, and lists all files, scripts and web addresses. Exits 1 when a check fails. See
[Submitting an agent](../developer-guide/agent-catalog-submission.md).

| Option | Description |
|--------|-------------|
| `--catalog-entry FILE` | The `agent-catalog/<name>.yaml` you will submit. Also checks that it matches the package and pins the commit checked out here. |
| `--json` | Print the report as JSON. |

### `hermes profile update`

```bash
hermes profile update <name> [--force-config] [--yes]
```

Re-clones the distribution from its recorded source and applies updates.
Distribution-owned files (SOUL.md, mcp.json) are overwritten and the
skills and cron jobs the distribution ships are replaced; skills or cron
jobs you added under `skills/` or `cron/` yourself stay in place. User data
(memories, sessions, auth, .env) is never touched. A symlinked `skills/`,
`cron/` or skill category directory is refused before anything is written — replace the link with a real
directory and re-run.

`config.yaml` is preserved by default to keep your local overrides.
Pass `--force-config` to reset it to the distribution's shipped config.

#### Agents from Hermes Market [#update-a-market-agent]

For an agent you added from Hermes Market, the same command shows a review
first: the old and new version, what changes, which of your edits are kept,
and each changed routine before and after. It then asks:

1. Whether to use the new source, if the agent now comes from another
   repository. Its routines are then paused.
2. Whether to keep each changed routine running, where you can choose. If you
   say no, the update pauses it.
3. Whether to apply the update.

Every question defaults to no. The command needs an interactive terminal to
apply an update. Without one, it prints the review and exits with status 1. It
refuses `--yes` and `--force-config`. If the new version requires a plugin
that is not ready, set that plugin up in Hermes Market first.

### `hermes profile setup`

```bash
hermes profile setup <name>
```

Shows the plugins an agent from Hermes Market asks for and whether each one is
ready. In a terminal, it offers to install or enable each plugin separately;
the default is no. Without a terminal, it only reports. An install uses the
plugin catalog's current version. A plugin already installed from an earlier
catalog version still counts.

It covers plugins only. It lists missing plugin keys but does not ask for them;
set those in the agent's **Keys** settings. The command exits with status 1
when a required plugin is not ready.

### `hermes profile info`

```bash
hermes profile info <name>
```

Prints the agent's distribution manifest — name, version, required
Hermes version, author, env var requirements, the source URL/path, and
the `Installed:` timestamp recorded when the distribution was last
`install`-ed or `update`-d. Useful for checking what a shared agent
needs before installing it, and for spotting "this agent was installed
6 months ago and hasn't been updated."

`hermes profile list` also shows the distribution name and version in a
`Distribution` column, and `hermes profile show <name>` / `delete <name>`
surface the source URL so you can tell at a glance which agents came
from a git repo vs. were created locally.

### Private distributions

A private git repository works as a distribution source with no extra
configuration — the install shells out to your normal `git` binary, so
whatever authentication your shell is already set up for (SSH key,
`git credential` helper, GitHub CLI's stored HTTPS credentials) applies
transparently.

```bash
# Uses your SSH key, the same as any other `git clone`
hermes profile install git@github.com:your-org/internal-assistant.git

# Uses your git credential helper
hermes profile install https://github.com/your-org/internal-assistant.git
```

If a clone prompts for credentials interactively in your terminal during
install, that prompt flows through. Set up your auth the way you'd
normally use `git clone` against the same repo first, then install.

### Distribution manifest (`distribution.yaml`)

Every distribution has a `distribution.yaml` at the root of its repository:

```yaml
name: telemetry
version: 0.1.0
description: "Compliance monitoring harness"
hermes_requires: ">=0.12.0"
author: "Your Name"
license: "MIT"
env_requires:
  - name: OPENAI_API_KEY
    description: "OpenAI API key"
    required: true
  - name: GRAPHITI_MCP_URL
    description: "Memory graph URL"
    required: false
    default: "http://127.0.0.1:8000/sse"
distribution_owned:   # optional; defaults to SOUL.md, config.yaml,
                      #   mcp.json, skills/, cron/, distribution.yaml
  - SOUL.md
  - skills/compliance/
  - cron/
```

`hermes_requires` supports `>=`, `<=`, `==`, `!=`, `>`, `<`, or a bare
version (treated as `>=`). Install fails with a clear error if the current
Hermes version doesn't satisfy the spec.

`distribution_owned` is optional. If set, only those paths are updated;
anything else in the agent stays user-owned. A directory of skills, such as
`skills/` or a category like `skills/research/`, is merged per skill: the skills
the distribution ships are replaced, and skills you added there stay. A skill
the author later drops from the distribution is left in place on update, as
with top-level `skills/`. If omitted, the defaults above apply.

### Publishing a distribution

Authoring a distribution is just a git push:

1. In your agent directory, create `distribution.yaml` with at least `name`
   and `version`.
2. Initialize a git repo (or use an existing one) and push to GitHub /
   GitLab / any host Hermes can clone from.
3. Tell recipients to run `hermes profile install <your-repo-url>`.

Use git tags for versioned releases — recipients who clone `HEAD` get your
latest state, and you can always bump `version:` in the manifest.

## `hermes -p` / `hermes --profile`

```bash
hermes -p <name> <command> [options]
hermes --profile <name> <command> [options]
```

Global flag to run any Hermes command under a specific agent without changing the sticky default. This overrides the active agent for the duration of the command.

| Option | Description |
|--------|-------------|
| `-p <name>`, `--profile <name>` | Agent to use for this command. |

**Examples:**

```bash
hermes -p work chat -q "Check the server status"
hermes --profile dev gateway start
hermes -p personal skills list
hermes -p work config edit
```

## `hermes completion`

```bash
hermes completion <shell>
```

Generates shell completion scripts. Includes completions for agent names and agent subcommands.

| Argument | Description |
|----------|-------------|
| `<shell>` | Shell to generate completions for: `bash`, `zsh`, or `fish`. |

**Examples:**

```bash
# Install completions
hermes completion bash >> ~/.bashrc
hermes completion zsh >> ~/.zshrc
hermes completion fish > ~/.config/fish/completions/hermes.fish

# Reload shell
source ~/.bashrc
```

After installation, tab completion works for:
- `hermes profile <TAB>` — subcommands (list, use, create, etc.)
- `hermes profile use <TAB>` — agent names
- `hermes -p <TAB>` — agent names

## See also

- [Agents User Guide](../user-guide/profiles.md)
- [CLI Commands Reference](./cli-commands.md)
- [FAQ — Agents section](./faq.md#profiles)
