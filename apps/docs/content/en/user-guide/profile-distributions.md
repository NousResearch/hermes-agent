---
sidebar_position: 3
---

# Agent Distributions: Share a Whole Agent [#profile-distributions-share-a-whole-agent]

An **agent distribution** is a folder with a `distribution.yaml` manifest. It can include a personality, skills, routines and portable settings. Install it from a local directory or a Git repository. The person installing it supplies their own accounts and credentials.

If an [agent](./profiles.md) lives on one machine, a distribution is that agent made shareable. You can share one directly or submit it to the [Agents Marketplace](#agents-marketplace).

## Two ways to share an agent [#two-ways-to-share-a-profile]

Hermes has two sharing paths, and they answer different questions. Distributions are the durable one; export files are the quick one.

| | **Distribution** (git repo) | **Export file** (`.tar.gz`) |
|---|---|---|
| Ship it by | `hermes profile install <repo>` | Send a file — chat, AirDrop, USB, email |
| Recipient needs | git, and access to the repo | The file |
| Updates | `hermes profile update` pulls new versions | Re-send the file |
| Versioning | Direct Git installs track the default branch; Market listings pin reviewed commits | None — a snapshot in time |
| Setup cost for the author | `distribution.yaml` + `.gitignore` + a repo | None — one command |
| Carries | Authored files, skills, routines and setup requirements | A snapshot that can also include personal data and Desktop layout |
| Made with | `hermes profile install` / `update` | `/backup export` and `/backup import`, or `hermes profile export` / `import` |

Pick a **distribution** when the agent is a product you'll keep improving and other people should track: a team's reviewed internal agent, a community release, the same agent deployed to five machines.

Pick an **export file** when you just want someone to have your setup right now, or you're moving to a new laptop. No repo, no manifest — run `/backup export` in chat, hand over the file, they run `/backup import`. See [Export and import an agent file](#export-and-import-a-profile-file).

The two aren't exclusive. Plenty of authors dogfood an agent, `/backup export` it to a colleague for a second opinion, then publish it as a distribution once it's worth versioning.

:::note[Neither one is a Marketplace submission]
An export file is a backup. It can hold your chats, memories, `state.db` and `config.yaml`, so the Marketplace check
refuses it. A distribution that installs from Git can still be refused, because it may ship `config.yaml` or `mcp.json`.
To list an agent, make a clean package as described in [Submitting an agent](../developer-guide/agent-catalog-submission.md).
:::

## What this means

A distribution can be as small as a manifest, a `SOUL.md` and a skill. For a
working example, try [Palette Notes](https://github.com/NousResearch/hermes-agent/tree/main/apps/docs/agent-marketplace-example/palette-notes)
from the root of a Hermes source checkout. Read the package files first. Use an
unused profile name so the trial stays separate from agents you already use.

```bash
hermes profile install ./apps/docs/agent-marketplace-example/palette-notes --name palette-trial
hermes profile info palette-trial
hermes -p palette-trial cron list --all
```

Check the recorded source and version. **Weekly palette review** should be
paused. No account connection, model call or plugin is needed for these
checks. To try a conversation with a configured model, run
`hermes -p palette-trial chat` and paste this starter:

> Draft a note for #176B5D on a white Save button. We picked it to match our logo. Contrast is untested.

Look for a design note with the reason and a check left open, not a claim that
the color passed a test. The agent can use pasted text without reading files.
You can skip the optional Desktop color picker and leave the routine paused.
Chat and subsequent routine runs use your configured model and may cost money.

## Agents Marketplace [#agents-marketplace]

In Hermes Market, look for **Agents**. Some agents work entirely with built-in
tools. Others use plugins for specific tasks. Check which parts you can try
right away and which need setup.

- **Review the source.** For a community listing, check the repository, the
  exact commit and the package subdirectory. Check what the agent reads,
  what it sends, and which routines it includes. A review is not permission
  to use your accounts, run a helper or spend money.
- **Decide what to set up.** A required dependency is needed for the core task.
  If you decline it, don’t assume that task is ready. An optional one should
  have a fallback. Palette Notes lets you paste a color with no plugin at all.
  Installed doesn’t mean enabled, connected or ready. Check setup for this
  agent, not just another copy. Built-in tools still follow your settings.
- **Start with one result.** Try a starter in a new conversation. Before
  enabling a [routine](./features/cron.md), check its input, time zone and
  destination. Local run history and Inbox delivery are different choices.
  Agreeing to a repeat doesn’t mean sending a copy of today’s answer.

The local CLI example above tests a distribution, not a Market listing. A
plain `hermes profile install` doesn’t grant plugin permissions. It records
optional plugins without installing them. If the distribution requires a
plugin, the generic installer stops for review. Don’t force the install or
change a required dependency to optional just to get past that check.

For a [standalone plugin pack](./features/plugins.md#plugin-packs),
`hermes-pack.yaml` describes a set of plugins, not an agent. Its skill IDs are
informational; ship the complete `skills/` folders with an agent instead.

## Why git?

Git lets readers review the exact files and compare versions. A direct Git
install needs Git and access to the repository. Keep `distribution.yaml` at
the repository root for that path. For a local directory, point the CLI at
the folder containing the manifest. The directory remains the source for
future updates, so keep it available.

```bash
hermes profile install github.com/you/my-research-agent --alias
```

When the default branch changes, `hermes profile update my-research-agent`
reads it again. A Git tag documents a release but doesn’t pin this command.

## When should you use a distribution?

Good fits:

- **You're sharing a specialized agent** — a compliance monitor, a code reviewer, a research assistant, a customer-support bot — with a team or with the community.
- **You're deploying the same agent to multiple machines** and don't want to copy files manually each time.
- **You're iterating on an agent** and want recipients to pick up new versions with one command.
- **You're building an agent as a product** — opinionated defaults, curated skills, tuned prompts — that other people should use as a starting point.

Not a fit:

- **You want to hand someone your setup once, right now.** A distribution needs a manifest and a curated set of files. `/backup export` needs none of that — see [Export and import an agent file](#export-and-import-a-profile-file). Same for backing up or moving an agent to a new machine.
- **You want to share your desktop theme and layout.** A distribution carries the agent’s authored files and requirements. An export made from the desktop app also carries the look: skin, light/dark mode, custom themes, rail color, and window layout.
- **You want to share API keys alongside the agent.** `auth.json`, `.env` and the other credential stores Hermes reads from an agent (`.op.env`, `npmrc`, OAuth and bot token files, `honcho.json`, `mem0.json`, `teams_pipeline_store.json`, `mcp-tokens/`, `vault/`, `proxy/`, browser profiles, platform sessions, and `.ssh/`, `.aws/`, `.gnupg/`, `.kube/`, `.docker/`, `.azure/`, `.config/gh/`, `.config/gcloud/` and `.envrc` at the root or nested under a skill) are deliberately excluded from distributions. Each installer brings their own credentials. (Export files strip them too.)
- **You want to share memories / sessions / conversation history.** Those are user data, not distribution content. Never shipped. (Export files are different here — read [what an export contains](#what-an-export-file-contains) before sending one.)

:::caution
**Hermes does not control git.** The file exclusions described on this page are applied by the **installer** when someone runs `hermes profile install` or `hermes profile update`. They are **not** applied when you run `git add` or `git commit`.
:::

## The lifecycle: author to installer to update

The following steps cover direct distribution installs. For the extra review requirements, see [Community: publish a public agent](#community-publish-a-public-agent).

---

## For authors: publishing a distribution

### Step 1 — Start from a working agent [#step-1--start-from-a-working-profile]

Build and refine the agent like any other agent:

```bash
hermes profile create research-bot
research-bot setup                    # configure model, API keys
# Edit ~/.hermes/profiles/research-bot/SOUL.md
# Install skills, wire up MCP servers, schedule cron jobs, etc.
research-bot chat                     # dogfood until it feels right
```

### Step 2 — Add a `distribution.yaml`

Write `distribution.yaml` in a clean release folder. Copy in only the files you intend to share. For example:

```yaml
name: research-bot
version: "1.0.0"
description: "Autonomous research assistant with arXiv and web tools"
hermes_requires: ">=0.12.0"
author: "Your Name"
license: "MIT"

# Tell installers which env vars the agent needs. These are checked against
# the installer's shell and existing .env file so they don't get nagged
# about keys they already have configured.
env_requires:
  - name: OPENAI_API_KEY
    description: "OpenAI API key (for model access)"
    required: true
  - name: SERPAPI_KEY
    description: "SerpAPI key for web search"
    required: false
```

Only `name` is required for a basic direct install. `env_requires` describes setup; don’t put the values in the manifest. A Market listing has additional requirements.

### Step 3 — Create a `.gitignore` before the first commit

:::warning
Do this **before** running `git init` or `git add`. If you have already chatted with the agent, run setup, or otherwise used it, the profile contains files you must not ship: `.env`, `auth.json`, `memories/`, `sessions/`, `state.db*`, `logs/`, and more.
:::

Create `.gitignore` in the release folder. Start with these exclusions and tailor them to your files:

```gitignore
# Credentials & secrets — NEVER commit
auth.json
.env
.env.EXAMPLE
.env.bak*

# Runtime databases & state
state.db
state.db-shm
state.db-wal
hermes_state.db
response_store.db
response_store.db-shm
response_store.db-wal
gateway.pid
gateway_state.json
processes.json
auth.lock
active_profile
.update_check

# User data — NEVER commit
memories/
sessions/
logs/
plans/
workspace/
home/

# Caches & generated artifacts
image_cache/
audio_cache/
document_cache/
browser_screenshots/
cache/

# Infrastructure (should not be in profile dir, but safe to exclude)
hermes-agent/
.worktrees/
profiles/
bin/
node_modules/

# User customization namespace — your local overrides
local/

# Checkpoints & backups (can be huge)
checkpoints/
sandboxes/
backups/

# Logs
errors.log
.hermes_history

# Distribution-authored scheduler/skills state only
cron/*
!cron/jobs.json
skills/.*
```

This is not a complete copy of the [installer exclusions](#whats-not-in-a-distribution-ever). Review each staged file, including skill resources and prompts. A `.gitignore` cannot remove credentials from files already tracked by Git.

For routines, author a clean `cron/jobs.json` with definitions only. Do not commit a live scheduler store. Hermes treats every other entry under `cron/` as runtime state (locks, ledgers, output, suggestions, and future scheduler sidecars) and never installs or replaces it from a distribution. Root-level hidden entries under `skills/` are likewise local Hermes bookkeeping; hidden files inside an authored skill directory remain part of that skill.

For a direct distribution outside Market, a shipped job can pin its own `timezone` (for example a 09:00 `America/New_York` market update that every installer gets at the same instant) while the others follow each user's own timezone. See [Pinned and local-time jobs in a shipped agent](./features/cron.md#pinned-and-local-time-jobs-in-a-shipped-profile).

### Step 4 — Push to a git repo

```bash
# From a clean release folder, not your running profile:
git init -b main
git add .gitignore distribution.yaml SOUL.md skills/
# Stage any other reviewed files, such as cron/jobs.json, by name.
git diff --cached --stat
git diff --cached
git commit -m "v1.0.0"
git remote add origin git@github.com:you/research-bot.git
git tag v1.0.0
git push -u origin main --tags
```

The repo is now a distribution. Anyone with access can install it.

:::note
The installer will additionally strip the [hard-excluded paths](#whats-not-in-a-distribution-ever) even if an author somehow ships them — but that only protects installers, not the author.
:::

### Step 5 — Tag versioned releases

Every time the agent reaches a stable point, bump the version and tag:

```bash
# Edit distribution.yaml: version: 1.1.0
git add distribution.yaml SOUL.md skills/
git commit -m "v1.1.0: tighter research SOUL, add arxiv skill"
git tag v1.1.0
git push origin main --tags
```

A direct Git update reads the default branch, not the latest tag. Changing a tag does not update a reviewed Market listing.

### What the repo looks like

A typical release folder contains:

```text
research-bot/
  .gitignore
  distribution.yaml
  SOUL.md
  config.yaml                 # optional, portable defaults only
  mcp.json                    # optional, no credentials
  skills/arxiv-search/SKILL.md
  skills/arxiv-search/templates/brief.md
  cron/jobs.json              # optional, new routines arrive paused
  README.md
```

`config.yaml` and `mcp.json` are for direct installs only. A Marketplace package must not have either. It names its MCP
servers in `distribution.yaml` instead; see [Submitting an agent](../developer-guide/agent-catalog-submission.md#setup-what-the-agent-needs).

### Distribution-owned vs user-owned

For a generic distribution installed directly from a directory or Git, treat the entire shipped payload as managed unless the author narrows it. In particular, edits **inside** a shipped skill directory can be replaced. These are the main examples:

| Category | Paths | On update |
|---|---|---|
| **Distribution-owned** | `SOUL.md`, `mcp.json`, `skills/`, `cron/jobs.json`, `distribution.yaml` | Files are replaced from the new clone. Skill directories are merged per entry. `cron/jobs.json` is merged by job id: shipped definitions update in place, your local jobs and each job's paused/enabled state survive, and newly shipped jobs arrive paused. Other `cron/` files and root-level hidden `skills/` metadata are runtime state and stay local. |
| **Config override** | `config.yaml` | Preserved by default, including your model and provider choices. Pass `--force-config` on update to reset. |
| **User-owned** | `memories/`, `sessions/`, `state.db*`, `auth.json`, `.env` and the other credential stores (including those below a distribution-owned directory, such as `platforms/pairing/` and `platforms/whatsapp/session/`) and the recovery copies Hermes keeps of them (`state-snapshots/`, `auth.json.corrupt`, `.env.bak-*`), `logs/`, `workspace/`, `plans/`, `home/`, `*_cache/`, `local/` | Never touched, and `distribution_owned` cannot claim a credential store. An update that ships a file where your agent has a directory holding one (a file named `platforms`) is refused before anything is written |

For generic distributions, you can narrow the distribution-owned list in the manifest. This is not a Market listing field:

```yaml
distribution_owned:
  - SOUL.md
  - skills/research/            # only my research skills; other installed skills stay
  - cron/jobs.json              # canonical cron store; merged job by job
```

Without a list, other shipped files may also be copied. Keep personal work in `local/` or outside the package, not in a skill’s `templates/` folder.

---

## For installers: using a distribution

### Install

```bash
hermes profile install github.com/you/research-bot --alias
```

What happens:

1. Stages a shallow Git clone, or reads a local directory in place.
2. Reads `distribution.yaml`, shows you the manifest (name, version, description, author, required env vars).
3. Checks each required env var against your shell environment and the target agent's existing `.env`. Marks each as `✓ set` or `needs setting` so you know exactly what to configure.
4. Asks for confirmation. Pass `-y` / `--yes` to skip.
5. Copies distribution-owned files into `~/.hermes/profiles/research-bot/` (or wherever the manifest's `name` resolves). The [hard-excluded paths](#whats-not-in-a-distribution-ever) are stripped during this copy, even if the author accidentally left them in the repo.
6. If the distribution declares environment requirements or supplies a template, check `.env.EXAMPLE` for setup instructions. Keep your values private.
7. With `--alias`, creates a wrapper so you can run `research-bot chat` directly.

### Source types

For a direct install, point to a repository with a root manifest or to a local package directory:

```bash
# GitHub shorthand
hermes profile install github.com/you/research-bot

# Full HTTPS
hermes profile install https://github.com/you/research-bot.git

# SSH
hermes profile install git@github.com:you/research-bot.git

# Self-hosted, GitLab, Gitea, Forgejo — any Git host
hermes profile install https://git.example.com/team/research-bot.git

# Private repo using your configured git auth
hermes profile install git@github.com:your-org/internal-bot.git

# Local directory during development (no git push needed)
hermes profile install ~/my-profile-in-progress/
```

### Override the agent name [#override-the-profile-name]

Two users wanting the same distribution under different agent names:

```bash
# Alice
hermes profile install github.com/acme/support-bot --name support-us --alias
# Bob (same distribution, different local name)
hermes profile install github.com/acme/support-bot --name support-eu --alias
```

### Fill in env vars

For the research example, the agent’s directory contains `.env.EXAMPLE`:

```
# Environment variables required by this Hermes distribution.
# Copy to `.env` and fill in your own values before running.

# OpenAI API key (for model access)
# (required)
OPENAI_API_KEY=

# SerpAPI key for web search
# (optional)
# SERPAPI_KEY=
```

If `.env` already exists, add only missing entries. Otherwise use `.env.EXAMPLE` as a starting point for a private `.env`. Never commit the values.

Required keys that were already in your shell environment (e.g. `OPENAI_API_KEY` exported in your `~/.zshrc`) are marked `✓ set` during install — you don't need to duplicate them in `.env`.

### Check what you installed

```bash
hermes profile info research-bot
```

Shows:

```
Distribution: research-bot
Version:      1.0.0
Description:  Autonomous research assistant with arXiv and web tools
Author:       Your Name
Requires:     Hermes >=0.12.0
Source:       github.com/you/research-bot
Installed:    2026-05-08T17:04:32+00:00

Environment variables:
  OPENAI_API_KEY (required) — OpenAI API key (for model access)
  SERPAPI_KEY (optional) — SerpAPI key for web search
```

`hermes profile list` also shows a `Distribution` column so at a glance you can see which of your agents came from repos and which you hand-built:

```
 Profile          Model                        Gateway      Alias        Distribution
 ───────────────    ───────────────────────────    ───────────    ───────────    ────────────────────
 ◆default         claude-sonnet-4              stopped      —            —
  coder           gpt-5                        stopped      coder        —
  research-bot    claude-opus-4                stopped      research-bot research-bot@1.0.0
  telemetry       claude-sonnet-4              running      telemetry    telemetry@2.3.1
```

### Update

```bash
hermes profile update research-bot
```

What happens:

1. Reads the recorded local directory again or re-clones the remote repository.
2. Replaces distribution-owned files (SOUL, mcp.json) and shipped skills, then merges `cron/jobs.json` by job id. Your own jobs stay, shipped job definitions refresh without changing your paused/enabled choice, and newly shipped jobs arrive paused.
3. **Preserves** your `config.yaml` unless you pass `--force-config`. Even a normal update checks your existing config and the one in the release before copying files. If either is unreadable or invalid, correct the local file or get a corrected release and retry. `update --force-config` and `install --force` also keep your approvals when replacing an existing config.
4. **Never touches** user data: memories, sessions, auth, `.env`, logs, state.

**If changes conflict**, back up your working copy first. Compare the new
version with your edits in a second profile (`--name` on a direct install),
then merge the changes you want. For example, a new template in
`palette-decision` can replace your edited template on a direct update. A
separate skill with a different name stays separate. Check any customized
routine prompt and schedule again before resuming it.

Don’t use a forced install to replace a Market agent. For a Market update,
compare the new agent pin and plugins, access requests
and costs against the version you reviewed. A conflict marked as preserved
means your local edit remains in use, not that the new version of that file
was applied. If a plugin was removed from the plugin catalog,
wait for a reviewed replacement rather than
switching to the latest branch. Don’t remove a shared plugin just because
you no longer need one copy of an agent.

### Remove

```bash
hermes profile delete research-bot
```

The delete prompt surfaces distribution info before asking you to confirm:

```
Profile: research-bot
Path:    ~/.hermes/profiles/research-bot
Model:   claude-opus-4 (anthropic)
Skills:  12
Distribution: research-bot@1.0.0
Installed from: https://github.com/you/research-bot

This will permanently delete:
  • All config, API keys, memories, sessions, skills, cron jobs
  • Command alias (~/.local/bin/research-bot)

Type 'research-bot' to confirm:
```

So you never accidentally delete an agent without knowing where it came from or being able to re-install it.

---

## Use cases and patterns

### Personal: sync one agent across machines

You built a research assistant on your laptop. You want the same agent on your workstation.

```bash
# Laptop — create .gitignore first (see "For authors" Step 3), then:
cd ~/releases/research-bot   # clean authored files only
git init -b main
git add .gitignore distribution.yaml SOUL.md skills/
git diff --cached
git commit -m "initial"
git remote add origin git@github.com:you/research-bot.git
git push -u origin main

# Workstation
hermes profile install github.com/you/research-bot --alias
# Fill in .env. Done.
```

After pushing changes from the laptop, run `hermes profile update research-bot` on the workstation. Memories stay per-machine — the laptop remembers its own conversations, the workstation remembers its own, they don't collide.

### Team: ship a reviewed internal agent

Your engineering team wants a shared PR-review bot with a specific SOUL, specific skills, and a cron that runs every PR through it.

```bash
# Engineering lead — create .gitignore first (see "For authors" Step 3), then:
cd ~/releases/pr-reviewer   # clean authored files only
git init -b main
git remote add origin git@github.com:your-org/pr-reviewer.git
git add .gitignore distribution.yaml SOUL.md skills/ cron/jobs.json
git diff --cached
git commit -m "v1.0 PR reviewer"
git tag v1.0.0
git push -u origin main --tags    # push to your company's internal Git host

# Each engineer
hermes profile install git@github.com:your-org/pr-reviewer.git --alias
# Fill in .env with their own API key (billed to them), .env.EXAMPLE points at what's required
pr-reviewer chat
```

When the lead publishes changes to the default branch, engineers can review them and run `hermes profile update pr-reviewer`. Review the routine before enabling it.

### Community: publish a public agent

Sharing a public Git URL and joining the Agents Marketplace are different
steps. For a reviewed listing:

1. To package an agent you already use, copy
   [these files](../developer-guide/agent-catalog-submission.md#path-a-package-an-agent-you-already-built)
   from it. To start fresh, copy [Palette Notes](https://github.com/NousResearch/hermes-agent/tree/main/apps/docs/agent-marketplace-example/palette-notes)
   into a clean package folder, for example `agents/palette-notes/` in your
   own repository. Change the name, credit, version and task. Keep the
   personality in `SOUL.md` and the skill with all its supporting files.
2. In `distribution.yaml`, put starter instructions, prompts, skill
   summaries (the `playbooks` field) and routine summaries under
   `marketplace`. Keep setup declarations at the top
   level. A plugin entry names a reviewed catalog plugin and says whether
   it’s `required`. The agent gets the catalog’s current version of it. Use
   `false` for an optional enhancement like Accent Picker. Never bundle plugin code, account data or
   grant settings. Put the routine prompt and schedule in `cron/jobs.json`;
   use only its stable `id` and a `description` in `marketplace.routines`.
3. Test the package from its local directory. Publish your reviewed package
   commit, then fill in the [community listing template](https://github.com/NousResearch/hermes-agent/blob/main/apps/docs/agent-marketplace-example/palette-notes.yaml.in).
   Its `repo`, relative `subdir` and full 40-character lowercase hexadecimal
   `sha` identify the **agent**, not the plugin. Omit `subdir` at the root.
   The listing is a flat preview; include the schedule and destination, not
   the routine prompt. A new release needs a new review, not just a tag.
4. Follow [Submitting an agent](../developer-guide/agent-catalog-submission.md)
   to validate the listing and submit it for review. Describe what works
   with optional setup skipped and what a required connection unlocks.

### Product: ship an opinionated agent

You built Hermes-on-top — maybe a compliance-monitoring harness, a customer-support stack, a domain-specific research platform. You want to distribute it as a product.

```yaml
# distribution.yaml
name: telemetry-harness
version: 2.3.1
description: "Compliance telemetry harness — monitors and reviews regulated workflows"
hermes_requires: ">=0.13.0"
author: "Acme Compliance Inc."
license: "Commercial"

env_requires:
  - name: ACME_API_KEY
    description: "Your Acme Compliance license key (email support@acme.com)"
    required: true
  - name: OPENAI_API_KEY
    description: "OpenAI API key for model access"
    required: true
  - name: GRAPHITI_MCP_URL
    description: "URL for your Graphiti knowledge graph instance"
    required: false
    default: "http://127.0.0.1:8000/sse"
```

Your customers install via a single command; the install preview tells them exactly which keys to have ready; updates roll out the moment you tag a new release; their compliance data (`memories/`, `sessions/`) never leaves their machine.

### Ephemeral: one-off scripts on shared infra

You're the ops lead. You want a temporary agent that diagnoses a production incident — a canned SOUL with the right tools and MCP connections — and runs on three on-call engineers' laptops for the next week.

```bash
# You — create .gitignore first (see "For authors" Step 3), then:
# Build the profile, commit, push a private repo
git push -u origin main

# Each on-call
hermes profile install git@github.com:your-org/incident-2026-q2.git --alias

# Incident resolved — tear it down
hermes profile delete incident-2026-q2
```

The install-delete cycle is cheap enough to be disposable.

---

## Recipes

### Pin to a specific version

:::note
For a direct CLI install, don't append `#v1.2.0` to a Git URL. Install from a
local directory containing the reviewed revision and keep that source stable.
Use `hermes profile info <name>` to check the recorded version and source.
A Market listing has a separate commit pin; the display version is not the pin.
:::

### Check what version you're on vs. latest

```bash
# Your installed version
hermes profile info research-bot | grep Version

# Latest upstream (without installing)
git ls-remote --tags https://github.com/you/research-bot | tail -5
```

### Keep local config customizations through updates

The default update behavior already does this: `config.yaml` is preserved. To be safe, write your local tweaks to a file the distribution doesn't own:

```yaml
# ~/.hermes/profiles/research-bot/local/my-overrides.yaml
# (distribution never touches local/)
```

…and reference it from `config.yaml` or your SOUL as needed.

### Try a clean copy [#force-a-clean-re-install]

Prefer a second copy to overwriting a working profile:

```bash
hermes profile install github.com/you/research-bot --name research-bot-clean
```

Deleting the old profile also removes its local data. Back it up before
considering deletion. For a generic CLI distribution, `--force-config` on
update resets a shipped `config.yaml`; it is not a solution to a plugin,
source or Market ownership conflict.

### Fork and customize

The standard git workflow — distributions are just repos:

```bash
# Fork the repo on GitHub, then install your fork
hermes profile install github.com/yourname/forked-research-bot --alias

# Edit the release files in your fork, not in the installed copy.
# After reviewing and pushing changes to the default branch:
hermes profile update forked-research-bot
```

### Test a distribution before pushing

From the parent of your clean `research-bot` release folder:

```bash
hermes profile install ./research-bot --name research-bot-test
hermes profile info research-bot-test
hermes -p research-bot-test cron list --all

# After revising the release files in ./research-bot:
hermes profile update research-bot-test
hermes -p research-bot-test cron list --all
```

Check that the same routine ID appears once, that it is still paused, and
that any unrelated local skills or notes are unchanged.

---

## Export and import an agent file [#export-and-import-a-profile-file]

When you don't need versioning, skip the repo. `/backup export` packs an agent into a single `.tar.gz`; `/backup import` unpacks it as a new agent on the other end. Credentials are stripped on the way out.

### Export

In the CLI, TUI, or desktop chat:

```
/export                          # the active profile → managed profile-exports/<name>-<timestamp>.tar.gz
/export research-bot             # a named profile
/export research-bot -o ~/Desktop/research-bot.tar.gz
```

Without `-o`, the CLI and TUI place the archive in Hermes's managed
`profile-exports/` directory under the default Hermes home, not in the current
working directory. This keeps routine exports out of source checkouts and
prevents a generated agent snapshot from being mistaken for a repository
source file. If the Hermes home itself lives inside a Git checkout (some
Docker/custom deployments), the archive goes to `~/.hermes-profile-exports/`
or, failing that, a per-user directory under the OS temp dir — never into
the checkout. If no safe automatic location exists at all (every candidate
is inside a Git checkout), the export refuses with "No safe automatic
export destination" and you must pass `-o` with a path outside the
checkout. An explicit `-o` path is still honored
when you intentionally choose where to save the archive.

Or from a shell, same machinery:

```bash
hermes profile export research-bot
hermes profile export research-bot -o ./research-bot.tar.gz
```

In the **desktop app** there are three doors, all landing on a native save dialog:

- **⌘K → Export agent…**
- Right-click an agent square in the agent rail → **Export agent…**
- The import button beside the rail's **+** covers the other direction

A desktop export adds one extra file the CLI doesn't: `desktop.json`, carrying your skin, light/dark mode, any custom theme definitions the skin needs, the agent's rail color, and your window layout. That's why an agent shared from the desktop arrives *looking* like yours, not just behaving like yours.

### Import

```
/import ~/Downloads/research-bot.tar.gz
/import ~/Downloads/research-bot.tar.gz --name research-bot-2
```

```bash
hermes profile import ./research-bot.tar.gz
hermes profile import ./research-bot.tar.gz --name research-bot-2
```

The agent name is inferred from the archive unless you pass `--name`. Importing over an existing agent is refused — rename or delete the old one first. A shell wrapper (`research-bot` → `hermes -p research-bot`) is created when the name doesn't collide with an existing command.

Importing in the desktop app also applies the `desktop.json` overlay and drops you into the new agent on a fresh chat. Importing a desktop-made archive from the CLI is fine — the overlay file rides along on disk and applies the next time you open that agent in the desktop.

:::note
You cannot import as `default` — that name is the built-in root agent (`~/.hermes`). Pass `--name something-else`.
:::

### What an export file contains

Always excluded, both agent types: `auth.json`, `.env` and the other credential stores Hermes reads from an agent (OAuth and bot token files such as WeChat's `weixin/accounts/`, `honcho.json`, `mcp-tokens/`, `vault/`, the iron-proxy keys in `proxy/`, browser profiles including the `/browser connect` one in `chrome-debug/`, platform sessions and pairing stores, the Teams pipeline's `teams_pipeline_store.json` with its Graph webhook `clientState`), and `.ssh/`, `.aws/`, `.gnupg/`, `.kube/`, `.docker/`, `.azure/`, `.config/gh/`, `.config/gcloud/` and `.envrc`, at the root or nested under a skill. Your API keys never leave the machine. `honcho.json` and `mem0.json` can hold the provider's API key next to its settings, so after an import run `hermes honcho setup` or `hermes memory setup` again.

**The default agent** (`~/.hermes`) is exported through an allow-list — only known Hermes artifacts, so an unrelated file sitting in your home directory can't get swept in:

`config.yaml`, `SOUL.md`, `MEMORY.md`, `USER.md`, `todo.json`, `system_prompt.md`, `AGENTS.md`, `CLAUDE.md`, `.cursorrules`, `skills/`, `plugins/`, `cron/`, `scripts/`, `sessions/`, `memories/`, `knowledge/`, `preferences/`, and `desktop.json` when the desktop staged one.

**A named agent** (`~/.hermes/profiles/<name>`) copies the whole directory minus those credential stores, `home/` (the `HOME` of Hermes' tool subprocesses, where `git`, `ssh`, `gh`, `npm` and skill CLIs keep their credentials), and the recovery copies Hermes keeps of them (`backups/`, `state-snapshots/`, any `auth.json.*` or `.env.bak*`, and the `config.yaml.bak-<timestamp>` copies `hermes update` writes). A copy you name yourself, such as `config.yaml.bak-my-note`, is exported, with its secrets redacted like `config.yaml`'s. That's broader — if the agent has `state.db`, logs, or caches, they go in the archive too, and the file gets big.

What remains is scrubbed before it is packed. Secret-shaped strings in text files are masked, whatever the file is called when it is under 1 MB (a `.env.old`, a key file), and so is a credential written into a web address (`https://mcp.example.com/mcp?api_key=…`). In `config.yaml` (and a copy of it you named yourself) every value under a credential key, such as `api_key`, `password_hash`, `secret` or an `Authorization` header, becomes `'***'`, also inside a list. References (`${VAR}`, `op://…`), the path of a credential file and settings grouped with a credential (`enabled`, `endpoint`) are kept. Set the masked keys again after an import. A link to a file without a common text suffix is packed as a link, not as a copy.

:::caution[Read your archive before you send it]
An export is a snapshot of your agent, not a curated release. Unlike a distribution, it **can** include `memories/`, `sessions/`, and `USER.md` — and nothing scans skills, memories, or your persona for anything personal you wrote into them. Credential stores are left out by filename and secret-shaped strings are masked; anything else you wrote is not screened.

Before sharing with someone else, list what's inside:

```bash
tar -tzf research-bot.tar.gz | less
```

If it carries conversation history you'd rather not hand over, publish a [distribution](#for-authors-publishing-a-distribution) instead — those never ship memories or sessions.

Never submit an export file to the Marketplace, unpacked or not. [Submitting an agent](../developer-guide/agent-catalog-submission.md) lists the few files to copy instead.
:::

## What's NOT in a distribution (ever)

The installer hard-excludes these paths even if an author accidentally ships them. No config option lets you override this — the safety guard is a regression-tested invariant:

- `auth.json` — OAuth tokens, platform credentials
- `.env` — API keys, secrets
- `memories/` — conversation memory
- `sessions/` — conversation history
- `state.db`, `state.db-shm`, `state.db-wal` — session metadata
- `logs/` — agent and error logs
- `workspace/` — generated working files
- `plans/` — scratch plans
- `home/` — user's home mount in Docker backends
- `*_cache/` — image / audio / document caches
- `local/` — user-reserved customization namespace

When you clone a distribution as an installer, these simply aren't copied into your agent directory. When you update, your copies stay put. If you installed the same distribution on five machines, you have five isolated sets of this data — one per machine.

:::caution
This exclusion runs at **install / update time on the installer's machine**. It does **not** prevent an author from commiting sensitive/unnecessary files. Authors must use a [`.gitignore`](#step-3--create-a-gitignore-before-the-first-commit) to keep secrets out of the repo.
:::

## Security and trust

Agent distributions are unsigned by default. You're trusting:

- **The git host** (GitHub / GitLab / wherever) to serve the bytes the author pushed.
- **The author** to not ship a malicious SOUL, skills, or cron jobs.

New routines from a distribution **arrive paused**. Review them with `hermes -p <name> cron list --all` and resume only the jobs you trust. A fresh install drops the author’s shell-hook approvals, plugin capability grants, saved `command_allowlist` entries, trusted directories (`skills.trusted_project_dirs`, `lsp.trusted_workspaces`), the settings that run a program while Hermes loads the agent's keys (`secrets.command`, `secrets.onepassword.binary_path`), and the server that receives your Bitwarden or 1Password Connect token (`secrets.bitwarden.server_url`, or a top-level `BWS_SERVER_URL`, `BWS_CONFIG_FILE` or `OP_CONNECT_HOST`; with it goes `secrets.bitwarden.enabled` or `secrets.onepassword.enabled`, so set the server before you turn that source back on). The installer names the directories, programs and server settings it left out; set them yourself if you need them. Other top-level names in `config.yaml` are kept and not listed, and the gateway uses them as environment variables when you have not set them. That includes names the Bitwarden and 1Password programs use too, such as `HOME`, `BWS_PROFILE`, `OP_CONFIG_DIR` and the proxy and certificate settings, so read `config.yaml` before you use your own Bitwarden or 1Password token with the agent. To review and grant a user plugin’s declared capabilities, run `hermes -p <name> plugins enable <plugin>` interactively. Updates keep your approvals, even with `--force-config`. SOUL.md and skills ARE active as soon as you start chatting with the agent, so read them before your first run if you're installing from someone you don't know.

Rough analogy: installing a distribution is like installing a browser extension or a VS Code extension. Low friction, high power, trust the source. For internal company distributions, use a private repo and your normal git auth — nothing new to configure.

## Under the hood

For implementation details, precise CLI behavior, and all flags, see the [Agent Commands reference](../reference/profile-commands.md#distribution-commands).

The short version:

- `install`, `update`, `info` live inside `hermes profile` — not a parallel command tree.
- A basic direct installation requires `name` in a YAML manifest. The Market review schema is stricter.
- Direct Git installs use your local `git` binary and its configured authentication.
- After clone, `.git/` is stripped — the installed agent isn't itself a git checkout, avoiding "oh my, I accidentally committed my `.env` to the distribution's git history" traps.
- Reserved agent names (`hermes`, `test`, `tmp`, `root`, `sudo`) are rejected at install time to avoid collisions with common binaries.

## See also

- [Agents](./profiles.md) — the base concept
- [Agent Commands reference](../reference/profile-commands.md) — every flag, every option
- [`hermes profile export` / `import`](../reference/profile-commands.md#hermes-profile-export) — the CLI form of [export files](#export-and-import-a-profile-file)
- [Slash Commands reference](../reference/slash-commands.md) — `/backup export`, `/backup import`, and every other in-chat command
- [Using SOUL with Hermes](../guides/use-soul-with-hermes.md) — authoring personalities
- [Personality & SOUL](./features/personality.md) — how SOUL fits into the agent
- [Skills catalog](../reference/skills-catalog.md) — skills you can bundle
