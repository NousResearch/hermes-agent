---
sidebar_label: "Agent submission"
title: "Submitting an Agent"
description: "How to package a Hermes agent, check it, submit it to the Marketplace and keep it up to date"
---

# Submitting an Agent

Built an agent other people could use? You can list it in the [Marketplace](../user-guide/features/agent-catalog.md).
You need a public GitHub repository, Git and an up-to-date Hermes.

You make two things:

1. **Your agent package.** A clean folder in your own public GitHub repository: who the agent is, its skills, and
   what it needs.
2. **One listing file.** `agent-catalog/<name>.yaml`, added by a pull request (PR) to
   [`NousResearch/hermes-agent`](https://github.com/NousResearch/hermes-agent). It points at one exact commit of your
   package and repeats what people will see on the agent's page.

A maintainer reads both. After the merge, the agent appears in the Marketplace.

:::warning[An export is not a package]
`hermes profile export` and **Export agent…** make a `.tar.gz` backup of your own agent. It can hold your chats,
memories, `state.db` and `config.yaml`. The check refuses those files, and a public repository would show them to
everyone. Do not upload an export or unpack one into your package. Copy the few files you need instead, as in
[Path A](#path-a-package-an-agent-you-already-built).
:::

The steps:

1. [Make the package folder](#1-make-the-package-folder), from an agent you have or from scratch.
2. [Describe it](#2-describe-it-in-distributionyaml) in `distribution.yaml`.
3. [Check it and try it](#3-check-it-and-try-it).
4. [Publish it](#4-publish-it) in your repository.
5. [Write the listing](#5-write-the-listing).
6. [Open the pull request](#6-open-the-pull-request).

Commands are for macOS, Linux and WSL. Replace `my-agent` with your agent's name everywhere.

### If an AI agent is doing this for you

Give it this page. If you are that AI agent, follow the steps in order and keep to these rules:

- **Ask first** for the agent's name, the author's display name and GitHub handle, the repository, whether the package
  goes in `agents/<name>/` or the repository root, the license, whether any plugin or connector is required, and
  whether any part came from somebody else.
- **Copy named files only.** Never copy a whole profile folder. Do not open `.env`, `auth.json`, `memories/`,
  `sessions/` or `state.db`; nothing in this guide needs them. If you read `config.yaml` or `mcp.json` to check MCP
  servers, never copy or print any secret value.
- **Show the author** the full file list, every line you changed for privacy, and every warning.
- **Fix what a failed check names**, then run it again. Never hide text or reword it to get past a check.
- **Stop and ask** before you push to a public repository, and again before you open the pull request.

## 1. Make the package folder

A finished package looks like this:

```text
your-repository/
  agents/my-agent/
    distribution.yaml            # required: name, version, setup and Marketplace text
    SOUL.md                      # required: how the agent works
    skills/weekly-brief/SKILL.md # one folder per skill, with its templates and scripts
    cron/jobs.json               # only if it has routines
    avatar.webp                  # optional picture
    LICENSE                      # needed if you adapted somebody else's agent
```

The package can also be the root of its own repository. Then every other file there, such as a README, is part of
the package and is checked too.

### Size limits and file types [#size-limits-and-file-types]

The limits are for the **whole package**, not for each skill:

| Limit | Value |
|---|---|
| Files in the package | 400 |
| Size of any one file | 1 MB |
| Size of all files together | 10 MB |

Every file in the package folder counts: `distribution.yaml`, `SOUL.md`, the skills with their templates and scripts, the
picture and the license. Files elsewhere in your repository do not count, unless the package is the repository root.

A package can hold:

- **Text** in UTF-8, such as Markdown, YAML, JSON, HTML, SVG, CSS and scripts.
- **Pictures:** PNG, JPEG, GIF, WebP, AVIF, BMP and ICO.
- **Fonts:** TTF, OTF, WOFF and WOFF2.
- **Audio:** MP3, WAV and Ogg.
- **PDF.**

Anything else is refused, including video, archives, compiled programs and Office files. If something is too big,
shrink it or leave it out.

### Path A: package an agent you already built

An agent lives in `~/.hermes/profiles/<name>/`. `hermes profile show <name>` prints the exact path. The files of your
default agent are directly in `~/.hermes/`.

**Copy these:**

```bash
SRC=~/.hermes/profiles/my-agent               # the agent you use
PKG=~/code/your-repository/agents/my-agent    # the new package

mkdir -p "$PKG/skills"
cp "$SRC/SOUL.md" "$PKG/"

# Once for each skill the agent needs. Your skill may be inside a category folder, as here.
cp -RL "$SRC/skills/research/weekly-brief" "$PKG/skills/"

# Only if it has a picture.
cp "$SRC/assets/avatar.webp" "$PKG/avatar.webp"
```

- **Skills.** Copy the ones you wrote for this agent and any it cannot work without. Run
  `hermes -p my-agent skills list --source local` to see only skills you added. `skills/` also holds many that came
  with Hermes; leave those unless the agent uses them. An agent added from the Marketplace gets only the skills in its
  package. Each folder name must equal the `name` in its `SKILL.md`.
- **Picture.** If yours is a PNG or JPEG, save it as WebP first.

**Then copy the routines, if it has any.** The live `cron/jobs.json` also holds run history and private settings.
Keep only these fields:

```bash
mkdir -p "$PKG/cron"
jq '{jobs: [.jobs[] | {id, name, prompt, skills: (.skills // []), schedule, deliver}]}' \
  "$SRC/cron/jobs.json" > "$PKG/cron/jobs.json"
```

No `jq`? Copy those six fields by hand. Now edit the file:

- Delete routines you do not want to share.
- Give each `id` a readable name, such as `weekly-brief`.
- Set `deliver` to `inbox`, so the result arrives in the user's Hermes Inbox. `local` keeps it only in the routine's
  run history, where people rarely look, and it is what you get if you leave `deliver` out. Anything else, such as
  `origin` or a chat ID, is refused.
- If the routine depends on something the user has to choose, start its prompt with a
  [setup check](#routines-check-the-setup-first).
- List only skills that are in the package. One-time jobs are refused; a routine must repeat.
- Do not add `enabled` or `state`; packaged routines always arrive paused. If you change `schedule.expr` or
  `schedule.minutes`, update `schedule.display` to match (or remove `display`).

**Leave these behind:**

| Do not copy | Why |
|---|---|
| `.env`, `auth.json` | Your keys and sign-ins |
| `memories/`, `MEMORY.md`, `USER.md`, `sessions/`, `state.db*`, `logs/` | Your chats and history |
| `config.yaml`, `mcp.json`, `profile.yaml` | Your own settings |
| `workspace/`, `home/`, `plans/`, `cache/`, `local/` | Your working files |
| `plugins/` | Plugins are named in `distribution.yaml`, never copied |
| Everything else in `cron/`, and dot files in `skills/` | Records Hermes keeps for itself |

To see what the agent currently enables without copying its folder, run
`hermes -p my-agent plugins list --plain --no-bundled` (skip the default plugins Hermes installs in every agent
unless this agent actually uses them) and `hermes -p my-agent mcp list`. If the agent uses an MCP server, describe it
in `distribution.yaml` instead of copying `config.yaml`. See [Setup](#setup-what-the-agent-needs).

**Read every file you copied.** A check can find a key. It cannot know that a name is your colleague's. Look in
`SOUL.md`, the skills and the routine prompts for people, companies, email addresses, file paths and links that only
work for you. This finds the usual ones:

```bash
grep -rnIE '/Users/|/home/|[A-Z]:\\|@|https?://' "$PKG"
```

Replace each with something that works for anyone, such as "the file the user names".

### Path B: start from scratch

Make these three files. They are a complete package and pass the check as they are.

`agents/my-agent/distribution.yaml`

```yaml
name: my-agent
version: "1.0.0"
description: "Turn rough notes into a one-page brief."
author: "Your Name"
license: MIT
marketplace:
  title: Notes to Brief
  category: work
  tags: [notes, planning]
  toolsets: [skills, file]
  job: "I turn rough notes into decisions, open questions and next steps."
  not_my_job: "I don't send the brief or change your notes."
  instructions: "Paste your notes. I'll ask if something is unclear."
  starters:
    - label: "Write a brief"
      prompt: "Turn my notes into a one-page brief. Ask me to paste them first."
  playbooks:
    - name: write-brief
      title: "Write a brief"
      description: "Sort notes into decisions, open questions and next steps."
```

`agents/my-agent/SOUL.md`

```markdown
# Notes to Brief

You turn rough notes into a short brief. Use the `write-brief` skill.

- Work only from what the user pastes or names. Say when something is missing.
- Ask one question at a time.
- Never send, post or change anything. The user does that.
```

`agents/my-agent/skills/write-brief/SKILL.md`

```markdown
---
name: write-brief
description: Use when the user wants notes turned into a brief.
---

# Write a brief

1. Ask for the notes if you do not have them.
2. List decisions, open questions and next steps, one line each.
3. Mark anything the notes do not say as "not stated".
```

For an example with a routine, a plugin and a skill template, copy
[Palette Notes](https://github.com/NousResearch/hermes-agent/tree/main/apps/docs/agent-marketplace-example/palette-notes).

## 2. Describe it in `distribution.yaml` [#2-describe-it-in-distributionyaml]

Path A does not have this file yet. Start from the one in [Path B](#path-b-start-from-scratch).

### Marketplace text

These go under `marketplace`:

| Field | What to write |
|---|---|
| `title` | The name people see. Not `Official`, `Verified` or somebody else's product |
| `category` | One of `engineering`, `product`, `operations`, `sales`, `marketing`, `design`, `research`, `work`, `everyday`, `learning`, `coaching`, `general` |
| `toolsets` | The built-in tools it is meant to use. One or more of `web`, `browser`, `terminal`, `file`, `code_execution`, `vision`, `video`, `image_gen`, `video_gen`, `x_search`, `tts`, `stt`, `skills`, `todo`, `kanban`, `memory`, `session_search`, `connections`, `clarify`, `delegation`, `cronjob`, `computer_use` |
| `job`, `not_my_job` | One plain sentence each: what it does, and what it will not do |
| `instructions` | How to start |
| `starters` | A few first messages, each with a `label` and a `prompt`. Show a useful result before you suggest a routine |
| `playbooks` | One for every skill in the package: its `name`, and a `title` and `description` for people |
| `routines` | One for every job in `cron/jobs.json`: only its `id` and a `description` |
| `tags` | Optional search words |

For `marketplace.routines`, add one entry per job (only `id` and `description`):

```yaml
routines:
  - id: weekly-brief
    description: "One-line summary shown in the Marketplace."
```

Keep the top-level `description` to one line of about 90 characters; cards cut off longer ones. If the agent cannot do
its main job without an account or a key, say so there. X Pulse does: "Needs an xAI sign-in or API key."

The agent's page shows `playbooks` under the heading **Skills**. Only the field name is different.

### Routines: check the setup first [#routines-check-the-setup-first]

A routine arrives paused, but a user can turn it on before telling the agent what to work on. Nobody is there to
answer a question when it runs. Without a check, the agent may pick a repository or website by itself, search the
user's computer, and spend money on model calls. Or it finds nothing and says nothing.

So when a routine needs a choice from the user, put a check at the start of its `prompt`:

```text
First check the setup. You need the website to watch. Look only in this prompt and your memory. Saved memory is
already in your context; if you see none there, it is empty, so don't open files to check. If there is no website,
use no other tools; your whole answer is this message, with nothing added and never [SILENT]: "I don't have a website
to watch yet. Tell me in chat which one." Never pick one yourself, search the disk or look for logins. Otherwise continue.
```

Then write the task. The check does four things:

- It names what is missing and tells the user how to fix it.
- It says where to look, so the agent does not search the disk.
- It stops before the agent does any work.
- It keeps `[SILENT]`, which sends nothing, for "nothing changed".

With `deliver: inbox`, the user sees that message. A prompt guides the model but does not force it, so run the
routine once with nothing set up and read what it did. A routine that works without any choice does not need a check.

### Setup: what the agent needs [#setup-what-the-agent-needs]

These go at the top level, not under `marketplace`. Leave out the ones you do not use. Set `required: true` only when
the main task cannot work without it, and write `required: false` explicitly for optional `plugins` and `env_requires`
(both default to `true` if left out). For the rest, let `SOUL.md` say what the agent does instead.

```yaml
hermes_requires: ">=0.23"     # the oldest Hermes that works; leave out if any does. A range works too: ">=0.23,<2"
plugins:
  - name: accent-picker
    required: false
connectors:
  - slug: gmail
    name: Gmail
    description: "Reads the messages you ask about."
    required: false
env_requires:
  - name: NOTES_API_KEY
    description: "Your key for the notes service."
    required: false
mcp_servers:
  - name: notes
    description: "Searches your notes. Without it, paste them."
    url: https://mcp.example.com/mcp
    headers: {Authorization: "Bearer ${NOTES_API_KEY}"}
    required: false
```

- **Plugins** must be in the [plugin catalog](https://github.com/NousResearch/hermes-agent/tree/main/plugin-catalog).
  Write only the `name` and `required`. Your agent gets the catalog's current version when someone sets it up, so
  do not add a `ref`. A later plugin release can change how the plugin behaves.
- **Scripts.** In a skill, call a script through its interpreter, as in `python3 scripts/report.py`. An update does not
  change whether a script that people already have can be run directly.
- **Keys.** Put the variable's name in `env_requires` and write `${NAME}` where the value goes. Never write a value
  anywhere in the package, and never put `${NAME}` in a `url`.
- **MCP servers** have an HTTPS `url`, or a local `command` with `args` and optional `env` (using `${NAME}` for keys). A local command runs on the user's computer,
  so pin the version it downloads, as in `args: ["-y", "package@1.2.3"]`. Both kinds arrive switched off. The agent's
  page shows the whole command or the address, and the name of every variable you send. Use `description` to say what
  the server is for, and what the agent does while it is off.
- **What the user sees.** Items with `required: true` are listed next to **Add agent** and come first in the setup.
  **Start chat** stays hidden while one of them is known to be missing. Optional items can be skipped.
- **Costs.** Say what is paid, in the Marketplace text and before the agent spends anything.
- **Somebody else's work.** Check that its license allows this, keep its copyright notice in `LICENSE`, and name its
  author first in `author`. See the
  [full list](https://github.com/NousResearch/hermes-agent/blob/main/agent-catalog/README.md#crediting-an-adapted-agent).

## 3. Check it and try it

From your repository's folder:

```bash
hermes profile validate agents/my-agent
```

It reads every file and never runs one. `✗` is a failure and names the file to fix. `⚠` is a warning: it does not fail
the check, but your reviewer will ask about it. Fix it, or explain it in the pull request. At this point one warning
is expected: `listing not checked`.

Next, add the package as a new agent and try every starter. This is your own copy, so nothing you use changes:

```bash
hermes profile install agents/my-agent --name my-agent-trial
hermes -p my-agent-trial cron list --all    # routines are there, and paused
hermes -p my-agent-trial chat               # no model yet? run: hermes -p my-agent-trial setup
hermes profile delete my-agent-trial        # when you are done
```

This does not set up plugins, connectors or MCP servers, so it shows what a person gets when they skip them. A package
with a `required` plugin stops here with `Review required plugins in Agents Marketplace`. That is correct. Say in the
pull request how you tested it.

## 4. Publish it

Commit, then look at exactly what you are about to make public:

```bash
git add agents/my-agent
git commit -m "Add my-agent 1.0.0"
git ls-tree -r --name-only HEAD -- agents/my-agent/
```

If something private is in that list, do not push. Git keeps old commits, so deleting the file in a new commit does not
remove it. Take it out of the commit you just made with `git rm --cached <file>` and `git commit --amend`.

When the list is right, push it and note the commit:

```bash
git push
git rev-parse HEAD
```

The second line prints the 40-character commit your listing will name. Do not force-push over it later; the listing
stops working if that commit is gone.

## 5. Write the listing

Fork [`NousResearch/hermes-agent`](https://github.com/NousResearch/hermes-agent) and clone your fork. In that folder,
start from the [listing template](https://github.com/NousResearch/hermes-agent/blob/main/apps/docs/agent-marketplace-example/palette-notes.yaml.in):

```bash
cp apps/docs/agent-marketplace-example/palette-notes.yaml.in agent-catalog/my-agent.yaml
```

Replace what is in it with your own agent's text. The listing repeats your package, with a few changes:

| In `distribution.yaml` | In `agent-catalog/<name>.yaml` |
|---|---|
| `name` | `name`, the same. It is also the file name. Lowercase letters, digits, `-` and `_`, up to 64. Not `removed`, and not starting with `shared-` |
| `version`, `description` | The same |
| `hermes_requires` | **`requires_hermes`** (the words swap) |
| `author`, `license` | Leave out |
| `marketplace.title`, `category`, `tags`, `toolsets`, `job`, `not_my_job`, `instructions`, `starters`, `playbooks` | The same, moved to the **top level**. There is no `marketplace` key |
| `marketplace.routines` (`id`, `description`) | `routines`, **plus** `name`, `schedule` and `deliver` from `cron/jobs.json`. Never the `prompt` or `skills` |
| `plugins`, `connectors`, `mcp_servers`, `env_requires` | The same, whole |

Write a routine's `schedule` as text: `"0 9 * * 1"`, or always `every <minutes>m` for an interval (for example `every 120m` for `{"kind": "interval", "minutes": 120}`, not `every 2h`).

Then add what only the listing has:

| Field | Value |
|---|---|
| `maintainer` | Your GitHub handle |
| `tier` | `community`. Only Nous sets `verified` or `official`; a named maintainer has to approve any change to either |
| `repo` | `https://github.com/<owner>/<repo>` |
| `sha` | The full 40-character commit from step 4, in quotes. Not a branch, a tag or a short SHA. It is your agent's commit, not a plugin's |
| `subdir` | `agents/my-agent`. Leave it out when the package is the repository root |
| `image` | Optional: `https://raw.githubusercontent.com/<owner>/<repo>/<sha>/agents/my-agent/avatar.webp`. It must be in your own repository and use a full commit, because a branch could change after the review |
| `docs_url` | Optional `https://` link. Leave out an optional field you do not use; an empty one fails |

The complete list of fields is in the
[schema](https://github.com/NousResearch/hermes-agent/blob/main/agent-catalog/README.md#entry-schema).

Now run the checks CI runs, from the `hermes-agent` folder:

```bash
PKG=~/code/your-repository/agents/my-agent    # checked out at the commit in sha
hermes profile validate "$PKG" --catalog-entry agent-catalog/my-agent.yaml
python3 scripts/validate_agent_catalog.py agent-catalog/
```

You want `✓ pinned commit`, `✓ listing matches package` and `Validation passed.` from the first, and `OK` from the
second. If the second asks for `ruamel.yaml`, install it with the command it prints.

## 6. Open the pull request

First, a last look:

- [ ] The package has no private file, name, path or link, and you read every file yourself.
- [ ] You tried each starter in a fresh copy with optional setup skipped.
- [ ] Every skill has a `playbooks` line, and every job a `routines` line.
- [ ] You ran each routine once with nothing set up. It said what to set up, or did useful work without it.
- [ ] The commit is pushed, and `sha` is its full 40 characters.
- [ ] Both checks pass, and you explained each warning.
- [ ] The PR adds one file: `agent-catalog/<name>.yaml`.

Add only your listing file. Copy this into the description and fill it in:

```markdown
**What it does:** (one line, then a short example conversation)
**What it reads, keeps and sends, and to whom:**
**Why it needs each tool, connector, plugin and MCP server:**
**What costs money:**
**Warnings from `hermes profile validate`, and why each is fine:**
**How I tested it:**
```

CI clones your repository at that commit and runs the same check. The PR cannot merge while it is red. A maintainer
then reads the package, and merges, asks for changes or declines.

To change something, commit the fix in your repository, push it, and update `sha` in the PR.

If your repository is down, the check fails with `clone failed for <repo>`, after three tries ten seconds apart. Once
it is back, ask a maintainer to re-run the failed jobs, or push again. Nothing is wrong with your listing. If the
repository has moved, change `repo` and `sha` instead.

### If Nous hosts the package

Leave out `bundled: true`. It means the package lives in the Hermes repository, and only a named maintainer can
approve that. We do it now and then for a community agent whose own repository is gone. Such an agent stays
`community`, keeps its author as `maintainer`, and gets the same warning, switched-off servers and paused routines
as any other.

## Fixing a failed check

The first part of a message says which check it is. These are the common ones.

**About the package**

| Message | What to do |
|---|---|
| `no private or runtime files — remove memories, chats, …` | Delete the files it lists. If there are many, you probably unpacked an export. Start again with [Path A](#path-a-package-an-agent-you-already-built) |
| `no symlinks — replace with real files` | Copy the real file in |
| `file names — move into a folder with a SKILL.md` | Everything under `skills/` belongs in a skill's folder |
| `package size — … the limit is …` or `over 1024 KB` | Remove or shrink files. The [limits](#size-limits-and-file-types) are for the whole package |
| `reviewable files — ship text, or whole images, …` | Remove the binary, archive or `.DS_Store` it names, or save the picture again in the format its name says |
| `no credentials — looks like a real key or token` | Remove it, and replace that key where you got it. Then use `${NAME}` and `env_requires` |
| `no hidden text — remove the invisible characters` | Retype that line. They often come from pasting |
| `Missing Marketplace distribution metadata` | Add the `marketplace` section to `distribution.yaml` |
| `Invalid or duplicate Marketplace skill` | In each `SKILL.md`, `name` must equal the folder name, and `description` must not be empty |
| `Marketplace playbooks must match the catalog skills` | List every skill in the package under `playbooks`, and no others |
| `Invalid Marketplace routine store` | `cron/jobs.json` may contain only `{"jobs": [...]}` |
| `Unknown field in …` | Fix the spelling of the field it names, or remove it |
| `Unknown field in routines` | A job has extra fields. Keep `id`, `name`, `prompt`, `skills`, `schedule` and `deliver`. Under `marketplace.routines`, keep `id` and `description` |
| `Marketplace routines must match the job store by id` | Use the same IDs in `marketplace.routines` and `cron/jobs.json` |
| `Invalid routine description or delivery` | Write a `description`, and set `deliver` to `local` or `inbox` |
| `Routine display does not match schedule` | In `cron/jobs.json`, make `schedule.display` match `expr` (or `every <minutes>m`), or delete `display` |
| `Declare every MCP variable in env_requires` | Add each name it lists to `env_requires` |
| `Do not use ${NAME} in MCP URLs` | Send the key in `headers` |
| `plugins — remove ref, an agent gets the plugin catalog's current version` | Delete the plugin's `ref` line from the package and the listing |
| `plugins — not in plugin-catalog/ or removed from it` | Check the spelling against `plugin-catalog/<name>.yaml`. If the plugin is not listed or was removed, take it out |
| `security scan — dangerous` | Read the line it names and remove what it does. If you think it is wrong, ask in the PR |

**About the listing**

| Message | What to do |
|---|---|
| `pinned commit — the listing pins …, this checkout is at …` | Set `sha` to the output of `git rev-parse HEAD`, or check out the commit you pinned |
| `pinned commit — commit or remove the local changes` | Commit them, push, and update `sha` |
| `the listing and distribution.yaml disagree on: …` | Copy the fields it names from the package again |
| `unexpected listing field hermes_requires` or `marketplace` | Use `requires_hermes`, and move the `marketplace` fields to the top level |
| `unknown top-level key` or `Unknown field in listing` | Fix the spelling of the field it names, or remove it |
| `sha must be exactly 40 lowercase hex characters` | Use the full SHA, in quotes |
| `image must be a file in the entry's own repository at a full commit` | Put a full commit in the address, not `main` |
| `name must match filename stem` | Name the file after the agent |
| `title reads the same as …` | Choose a title people can tell apart |

**Warnings to explain**

| Warning | What the reviewer wants to know |
|---|---|
| `MCP server … connects to` or `runs a local command` | What the server is for, and what you send it |
| `security scan caution` or `skill scan caution` | Why the line it names is needed |
| `tells the agent to follow or run what a web page says` | Why, or reword it so the agent treats the page as information |
| `Python that works out at run time what it runs or loads` | What it loads. Plain imports are better |
| `read these, …` | Why the text is hidden from a normal reader. Better to remove it |

## Admission rules

These are copied word for word from
[`agent-catalog/README.md`](https://github.com/NousResearch/hermes-agent/blob/main/agent-catalog/README.md). A test
fails the build if the two differ.

<!-- admission-rules:start (canonical copy: agent-catalog/README.md; tests/docs_site/test_catalog_rules_mirror.py keeps them identical) -->
1. **Human-merged gate.** Entries are added *only* via a PR to the `hermes-agent` repository, reviewed and
   merged by a maintainer. There is no self-serve registry and no automated ingestion.
2. **Exact SHA pins are mandatory.** Every entry that names a repository pins a full 40-character commit SHA.
   Branches, tags and short SHAs are rejected. Adding the agent checks out exactly that commit.
3. **No self-updating.** An agent must not fetch and replace its own instructions, skills, scripts or
   routines. The pin is the trust model. Updates reach users only through a SHA-bump PR here.
4. **SHA bumps are new PRs.** A new pin is reviewed like a new entry. Reviewers read the commits between the
   old pin and the new one.
5. **Submitted by the owner.** The repository's owner or a major contributor submits the entry. Nous
   maintainers may also add agents from a reviewed sweep; the owner can still change or remove the entry.
6. **The listing matches the package.** Everything the listing shows (what the agent does, its tools, setup,
   skills and routines) must equal what `distribution.yaml` declares at the pinned commit. CI fails any
   difference.
7. **Every file is read.** The scanner that plugins and skills use runs over all text, whatever the file is
   called, and over routine prompts as the agent will read them. `dangerous` fails the entry, and so do
   invisible characters. `caution` is a warning, and the reviewer reads each one before merging. The report
   lists every file, script and web address, and warns when text tells the agent to follow what a web page says.
   It says what was found, never that an agent is safe.
8. **No memories, chats or private data.** A package is clean, authored files. Memories, sessions, chat
   history, logs, databases, local settings (`config.yaml`, `mcp.json`, `.env`) and anything exported from a
   working agent are refused. So are symlinks.
9. **Credentials only through Hermes.** Never ship a key, token or password. Declare the variable name in
   `env_requires` and refer to it as `${NAME}`, or use a connector. CI fails a `${NAME}` in an MCP header or
   variable that is not declared there, and any `${NAME}` in an MCP address. An agent never reads `.env` files,
   another app's login or any other credential store.
10. **Declarations are honest.** List every toolset, connector, plugin, MCP server and environment variable the
    agent uses, and mark `required` only what the main task cannot work without. Say what costs money before the
    agent spends it, in the listing text and in the PR.
11. **MCP servers are read before merging.** Adding an agent writes its MCP servers into that agent's
    settings, and a local command runs on the user's computer. CI lists every declared command and URL, header
    name and requested `${NAME}` as a caution. An entry fails when part of a command looks like a secret and
    cannot be shown. Pin the version a command downloads (`npx -y package@1.2.3`), so it cannot change after review.
    Hermes's blocked command shapes fail the entry. Every server arrives switched off, and so does its use of
    the user's model. The user turns it on after reading what it runs or connects to. Only
    the servers of an `official` agent that ships with Hermes start on.
12. **Routines arrive paused.** A package cannot turn a routine on. The agent says what each one does and where
    its result goes, and the user decides to start it. When an update changes a running routine's
    instructions, schedule, or delivery, `SOUL.md`, or any file of a skill it uses, the update pauses it unless the user
    keeps it on. Only an `official` agent that ships with Hermes keeps it running by itself. A routine that lists no skills counts as using all of them.
13. **Approvals are respected.** Instructions, skills and scripts never tell Hermes or the user to skip
    approvals, turn off guards or run unattended with them off.
14. **Plugins come from the plugin catalog.** An agent names a listed plugin and gets the catalog's current
    version. It never pins a plugin commit or ships plugin code, another repository or permission grants. The
    user still reviews and approves each plugin.
15. **Risky behavior is disclosed.** The PR says what data the agent reads, keeps or sends, which outside
    services it contacts, and what its scripts do. Usage reporting is opt-in.
16. **Only files a person can read.** UTF-8 text, and whole images, fonts, audio and PDF that match their
    extension and hold nothing else. No binaries, bytecode or archives. The whole package has at most 400 files
    and 10 MB in total, and no single file is over 1 MB. Files under `skills/` belong to a folder with a
    `SKILL.md`.
17. **Compatibility is truthful.** `version` matches the pinned package. `requires_hermes` is the oldest Hermes
    that works, and never newer than the current release.
18. **One listing per agent.** A copy of a listed agent with a new name or small changes is declined; send the
    change to its author. No lookalikes of an official agent or another company's product. CI fails a title that
    reads the same as a listed one. It also fails a `title` or `maintainer` that says Official or Verified, has a
    check mark or invisible characters, or names Nous Research, unless the agent is official.
19. **No agents built to reach infringing content.** An agent whose main purpose is to find, stream or
    download films, music, books, games or software from unlicensed sources is declined.
20. **No coin or token promotion.** An agent built around one coin, token or NFT collection that is not broadly
    adopted, or used to promote its maker's own token, is declined.
21. **The file is named after the entry.** An entry lives in `agent-catalog/<name>.yaml`, where `<name>` is
    exactly its `name`. `removed` is not available, and names starting with `shared-` are reserved for a later
    feature.
<!-- admission-rules:end -->

## Format version

`manifest_version` is an optional whole number at the top of `distribution.yaml` and of the listing. Leaving it
out means `1`, the current format. **Authors: leave it out for now.** The checks fail on a number they do not
support and on any field they do not know.

**For maintainers.** An older Hermes that meets a higher number keeps the card in the catalog and asks the user
to update Hermes. It reads only `name`, `title`, `description`, `maintainer`, `tier`, `category`, `version`,
`repo`, `sha`, `subdir`, `bundled`, `tags` and `image`, so keep those fields as they are. An agent that is
already installed keeps working there, with its plugins shown as unavailable. For that, also keep `source`,
`distribution_owned`, `catalog_id`, `revision` and `installed_at` in `distribution.yaml` as they are.

- Raise `manifest_version` for any change that affects what is installed, run, sent or permitted. Raise
  `SUPPORTED_MANIFEST_VERSION` in `hermes_cli/distribution_manifest.py`, `scripts/agent_catalog_manifest.py`
  and Desktop's `gateway-support.ts` with it.
- A field directly under `marketplace`, or at the top of the listing, may be added without raising it only when
  it affects display. An older Hermes ignores that field and keeps it on disk.
- A new field in a plugin entry makes an older Hermes skip that plugin when the entry says `required: false`.
  Otherwise it asks for an update. A new field in `mcp_servers`, `connectors`, `env_requires` or a routine, and
  a new toolset, also make it ask for an update. The listing then stays in the catalog with the same basic card.

## Updating your agent

Publish the new commit, then open a PR that changes `sha`, `version` and every copied field that changed. Say
what is different. Keep skill names and routine IDs, so people keep their own edits. A new release of a plugin
needs no update from you: your agent gets the catalog's current version.

People who added your agent see the update in Hermes and choose when to apply it. Their chats and settings stay
as they are. They see the old and new text of each routine you change, and which files it uses changed. A running
routine is paused by either unless they keep it on. List only the skills a routine needs, so a change elsewhere does
not pause it.

If you move the agent to another repository or folder, people are shown both and asked to accept the new one. The
agent's routines are paused.

## Delisting and removal

- **Delisting** deletes the listing: the agent is unmaintained, replaced or no longer meets a rule. People who
  added it keep it. Fix the problem and submit it again.
- **Dead entries are delisted automatically.** A weekly check opens a PR when your repository or pinned commit
  is gone.
- **Removal** also adds the agent to
  [`removed.yaml`](https://github.com/NousResearch/hermes-agent/blob/main/agent-catalog/README.md#removedyaml-the-blocklist), for security or policy
  problems. Hermes then refuses to add, install (including via `hermes profile install <url>`), or update it, shows
  the reason to people who have it, disables its shipped skills, and pauses its routines once per recall. Shipped
  skills that were copied into a clone of the agent are disabled too. People can still chat (keeping their memories
  and their own skills) and turn a routine back on.
