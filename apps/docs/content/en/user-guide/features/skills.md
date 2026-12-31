---
sidebar_position: 2
title: "Skills System"
description: "On-demand knowledge documents — progressive disclosure, agent-managed skills, and the Skills Hub"
---

# Skills System

Skills are on-demand knowledge documents the agent can load when needed. They follow a **progressive disclosure** pattern to minimize token usage and are compatible with the [agentskills.io](https://agentskills.io/specification) open standard.

All skills live in **`~/.hermes/skills/`** — the primary directory and source of truth. On fresh install, bundled skills are copied from the repo. Hub-installed and agent-created skills also go here. The agent can modify or delete any skill.

You can also point Hermes at **external skill directories** — additional folders scanned alongside the local one. See [External Skill Directories](#external-skill-directories) below.

See also:

- [Bundled Skills Catalog](../../reference/skills-catalog.md)
- [Official Optional Skills Catalog](../../reference/optional-skills-catalog.md)


`skills.index_desc_limit` limits the description shown for each skill in the model’s index (default 60 characters, range 60–1024). It does not truncate the instructions loaded when the skill is used.

## Desktop install links [#install-from-the-website]

Skill cards on the [Hermes Marketplace](https://hermesagent.com/marketplace) have an **Install in Hermes**
button that opens one of these links. Hermes Desktop accepts install links with a URL-encoded, source-qualified skill
target: `official/...` for optional skills and an
explicit repository path for bundled skills rather than an ambiguous bare name.
(`clawhub/...` targets are no longer accepted — Hermes refuses to source from
ClawHub; use a GitHub `owner/repo/skill` identifier instead.)
Use the same target with `hermes skills install <identifier>`:

```text
hermes://skill/install?identifier=official%2Fsecurity%2F1password
```

Desktop shows **Install “skill-name”?** with separate **Source** and **Install to**
rows. Cancel makes no changes. After confirmation the dialog shows **Installing…**,
then **Installed** and a completion notification; errors stay in the dialog so you
can retry. Installation goes through the normal Skills Hub pipeline (security scan,
action log, installed-list refresh). If you switch agent or connection while the
confirmation is open, reopen the link for the new destination; a link cannot bypass
scanning or pick a different agent. Open conversations are told about the new skill on their next message.

The `skill/install` route needs an updated Desktop build. If the app is missing or
does not recognize the link, run `hermes skills install <identifier>` with the
same source-qualified target.

## Starting with a blank slate

By default every agent is seeded with the bundled skill catalog, and each `hermes update` adds any newly bundled skills. If you want an agent with **no bundled skills** — and that stays empty across updates — you have two paths:

**At install time** (applies to the default `~/.hermes` agent): the
installer has no `--no-skills` flag. Its setup stage asks whether to seed the
bundled catalog when you pick the Blank Slate setup; answering no writes the
opt-out marker described below. Non-interactive installs seed the catalog, so
run `hermes skills opt-out` afterwards if you want the agent empty.

**At agent creation time** (named agents):

```bash
hermes profile create research --no-skills
```

**On an already-installed agent** (default or named), toggle it at runtime:

```bash
hermes skills opt-out            # stop future seeding — nothing on disk is touched
hermes skills opt-out --remove   # also delete UNMODIFIED bundled skills (confirms first)
hermes skills opt-in --sync      # undo: remove the marker and re-seed now
```

All of these paths write a `.no-bundled-skills` marker into the agent directory. While the marker is present, the installer, `hermes update`, and any skill sync all skip bundled-skill seeding for that agent. Delete the marker (or run `hermes skills opt-in`) to re-enable.

:::note[Safe by default]
`hermes skills opt-out` only stops *future* seeding — it never deletes anything already on disk. The optional `--remove` flag deletes bundled skills **only** when they are unmodified (byte-identical to the version Hermes installed). Skills you have edited, skills installed from the hub, and skills you wrote yourself are always kept.
:::

## Using Skills

Every installed skill is automatically available as a slash command:

```bash
# In the CLI or any messaging platform:
/architecture-diagram sketch the request flow for our API
/arxiv find recent papers on speculative decoding
/github create a PR for the auth refactor
/youtube-content summarize https://youtu.be/dQw4w9WgXcQ

# Just the skill name loads it and lets the agent ask what you need:
/architecture-diagram
```

### Stacking multiple skills in one command

You can invoke several skills in a single message by chaining slash commands
at the start — every leading `/skill` token (up to 5) is loaded, and the rest
becomes your instruction:

```bash
/github /test-driven-development fix issue #123 and open a PR
```

Parsing stops at the first token that isn't an installed skill, so arguments
that happen to start with `/` (like file paths) are never swallowed:

```bash
/pdf ~/.hermes/cache/scratch/scan.pdf extract the tables   # loads one skill; ~/.hermes/cache/scratch/scan.pdf is the argument
```

For combinations you use repeatedly, prefer a [skill bundle](#skill-bundles) —
same effect under one short command.

(Plan mode works the same way but is a built-in command now: `/plan [request]` tells Hermes to inspect context if needed, write a markdown implementation plan instead of executing the task, and save the result under `.hermes/plans/` relative to the active workspace/backend working directory.)

You can also interact with skills through natural conversation:

```bash
hermes chat --toolsets skills -q "What skills do you have?"
hermes chat --toolsets skills -q "Show me the axolotl skill"
```

## Learning a skill from sources (`/learn`)

`/learn` is the fast way to turn something you already know — or a pile of
reference material — into a reusable skill, without hand-writing the
`SKILL.md`. It is open-ended: point it at *anything you can describe* and the
agent gathers the material with the tools it already has, then authors a skill
that follows the [house authoring standards](#skillmd-format) (≤60-char
description, the standard section order, Hermes-tool framing, no invented
commands).

```bash
# A local SDK or doc directory — read with read_file / search_files
/learn the REST client in ~/projects/acme-sdk, focus on auth + pagination

# An online doc page — fetched with web_extract
/learn https://docs.example.com/api/quickstart

# The workflow you just walked the agent through in this conversation
/learn how I just deployed the staging server

# Pasted notes / a described procedure
/learn filing an expense: open the portal, New > Expense, attach the receipt, submit

# A whole book, paper stack, or large docs corpus — becomes a knowledge-base skill
/learn ~/books/designing-data-intensive-applications.pdf
```

### Large sources become knowledge-base skills

When the source is a book, a stack of papers, a spec, or a large docs folder,
the agent doesn't cram it into one file or reduce it to a lossy summary.
Instead it authors an **expansive knowledge-base skill**: a lean `SKILL.md`
carrying the source's core mental models plus an index, with one distilled
file per chapter or topic under `references/` (plus a glossary or cheatsheet
when the source earns them). Reference files cost nothing until a question
needs one — the agent loads them on demand with `skill_view`, so query cost
stays proportional to the answer, not the source. Re-running `/learn` with new
material on the same topic folds it into the existing skill rather than
creating a duplicate.

The distillation synthesizes structure — frameworks, definitions, decision
rules, anti-patterns — and never reproduces passages of the source text.

Because the live agent does the sourcing, `/learn` works the same in the CLI,
the messaging gateway, the TUI, and the dashboard — and on any terminal backend
(local, Docker, remote), since there is no separate ingestion engine. In the
**dashboard**, the Skills page has a **Learn a skill** button that opens a panel
with a directory field, a URL field, and an open-ended text box; it composes a
`/learn` request and runs it in chat.

There is no model-tool footprint: `/learn` builds a standards-guided prompt and
hands it to the agent as a normal turn. The agent saves the result with the
`skill_manage` tool, so the [write-approval gate](#gating-agent-skill-writes-skillswrite_approval)
applies if you have it on.

## Progressive Disclosure

Skills use a token-efficient loading pattern:

```
Level 0: skills_list()           → [{name, description, category}, ...]   (~3k tokens)
Level 1: skill_view(name)        → Full content + metadata       (varies)
Level 2: skill_view(name, path)  → Specific reference file       (varies)
```

The agent only loads the full skill content when it actually needs it.

### Skills added during a conversation

The list of skills the agent picks from is part of the conversation's system prompt, which stays
fixed so the provider's prompt cache keeps working. When a skill is installed, created or removed
while a conversation is open (from the Skills Hub, `hermes skills install` in another
terminal, a plugin, the curator, or the agent itself), your next message to the agent carries a short
note naming the new skills with their descriptions and the removed ones. The note is sent once per change;
the system prompt itself picks up the change at the next compaction. `/reload skills` is not needed
for this, it still refreshes the `/skill-name` slash commands.

## SKILL.md Format

```markdown
---
name: my-skill
description: Brief description of what this skill does
version: 1.0.0
platforms: [macos, linux]     # Optional — restrict to specific OS platforms
metadata:
  hermes:
    tags: [python, automation]
    category: devops
    fallback_for_toolsets: [web]    # Optional — conditional activation (see below)
    requires_toolsets: [terminal]   # Optional — conditional activation (see below)
    config:                          # Optional — config.yaml settings
      - key: my.setting
        description: "What this controls"
        default: "value"
        prompt: "Prompt for setup"
---

# Skill Title

## When to Use
Trigger conditions for this skill.

## Procedure
1. Step one
2. Step two

## Pitfalls
- Known failure modes and fixes

## Verification
How to confirm it worked.
```

### Platform-Specific Skills

Skills can restrict themselves to specific operating systems using the `platforms` field:

| Value | Matches |
|-------|---------|
| `macos` | macOS (Darwin) |
| `linux` | Linux |
| `windows` | Windows |

```yaml
platforms: [macos]            # macOS only (e.g., iMessage, Apple Reminders, FindMy)
platforms: [macos, linux]     # macOS and Linux
```

When set, the skill is automatically hidden from the system prompt, `skills_list()`, and slash commands on incompatible platforms. If omitted, the skill loads on all platforms.

## Skill output and media delivery

When a skill response (or any agent response) includes a bare absolute path to a media file — for example `/home/user/screenshots/diagram.png` — the gateway auto-detects it, strips it from the visible text, and delivers the file natively to the user's chat (Telegram photo, Discord attachment, etc.) instead of leaving the raw path in the message.

For audio specifically, the `[[audio_as_voice]]` directive promotes audio files to native voice-message bubbles on platforms that support them (Telegram, WhatsApp).

### Forcing document-style delivery: `[[as_document]]`

Sometimes you want the **opposite** of inline preview: you want the file delivered as a downloadable attachment, not a re-compressed image bubble. The classic example is a high-resolution screenshot or chart — Telegram's `sendPhoto` recompresses it to ~200 KB at 1280 px, destroying readability. A 1-2 MB PNG sent via `sendDocument` keeps the original bytes intact.

If a response (or any text inside it — typically the last line) contains the literal directive `[[as_document]]`, every media path extracted from that response is delivered as a document/file attachment rather than an image bubble:

```
Here is your rendered chart:

/home/user/.hermes/cache/chart-q4-2025.png

[[as_document]]
```

The directive is stripped before delivery, so users never see it. Granularity is intentionally all-or-nothing per response: emit `[[as_document]]` once and every image path in the same response is delivered as a document. This mirrors the scope of `[[audio_as_voice]]`.

Use it from a skill when:

- You produce screenshots or charts the user needs as files (for editing in another tool, archiving, sharing intact).
- The default lossy preview would obscure detail (small text, pixel-accurate diagrams, color-sensitive renders).

Platforms without a separate document path (e.g. SMS) fall back to whatever attachment mechanism they have.

### Conditional Activation (Fallback Skills)

Skills can automatically show or hide themselves based on which tools are available in the current session. This is most useful for **fallback skills** — free or local alternatives that should only appear when a premium tool is unavailable.

```yaml
metadata:
  hermes:
    fallback_for_toolsets: [web]      # Show ONLY when these toolsets are unavailable
    requires_toolsets: [terminal]     # Show ONLY when these toolsets are available
    fallback_for_tools: [web_search]  # Show ONLY when these specific tools are unavailable
    requires_tools: [terminal]        # Show ONLY when these specific tools are available
```

| Field | Behavior |
|-------|----------|
| `fallback_for_toolsets` | Skill is **hidden** when the listed toolsets are available. Shown when they're missing. |
| `fallback_for_tools` | Same, but checks individual tools instead of toolsets. |
| `requires_toolsets` | Skill is **hidden** when the listed toolsets are unavailable. Shown when they're present. |
| `requires_tools` | Same, but checks individual tools. |

**Example:** a curl-based search skill declaring `fallback_for_toolsets: [web]` stays hidden while the web toolset is available and appears only when it is disabled, so the agent still has a search path.

Skills without any conditional fields behave exactly as before — they're always shown.

## Secure Setup on Load

Skills can declare required environment variables without disappearing from discovery:

```yaml
required_environment_variables:
  - name: TENOR_API_KEY
    prompt: Tenor API key
    help: Get a key from https://developers.google.com/tenor
    required_for: full functionality
```

When a missing value is encountered, Hermes asks for it securely only when the skill is actually loaded in the local CLI. You can skip setup and keep using the skill. Messaging surfaces never ask for secrets in chat — they tell you to use `hermes setup` or `~/.hermes/.env` locally instead.

Once set, declared env vars are **automatically passed through** to `execute_code` and `terminal` sandboxes — the skill's scripts can use `$TENOR_API_KEY` directly. For non-skill env vars, use the `terminal.env_passthrough` config option. See [Environment Variable Passthrough](../security.md#environment-variable-passthrough) for details.

### Skill Config Settings

Skills can also declare non-secret config settings (paths, preferences) stored in `config.yaml`:

```yaml
metadata:
  hermes:
    config:
      - key: myplugin.path
        description: Path to the plugin data directory
        default: "~/myplugin-data"
        prompt: Plugin data directory path
```

Settings are stored under `skills.config` in your config.yaml. `hermes config migrate` prompts for unconfigured settings, and `hermes config show` displays them. When a skill loads, its resolved config values are injected into the context so the agent knows the configured values automatically.

See [Skill Settings](../configuration.mdx#skill-settings) and [Creating Skills — Config Settings](../../developer-guide/creating-skills.md#config-settings-configyaml) for details.

## Skill Directory Structure

```text
~/.hermes/skills/                  # Single source of truth
├── mlops/                         # Category directory
│   ├── axolotl/
│   │   ├── SKILL.md               # Main instructions (required)
│   │   ├── references/            # Additional docs
│   │   ├── templates/             # Output formats
│   │   ├── scripts/               # Helper scripts callable from the skill
│   │   ├── examples/              # Referenced example outputs
│   │   └── assets/                # Supplementary files
│   └── vllm/
│       └── SKILL.md
├── devops/
│   └── deploy-k8s/                # Agent-created skill
│       ├── SKILL.md
│       └── references/
├── .hub/                          # Skills Hub state
│   ├── lock.json
│   ├── quarantine/
│   └── audit.log
└── .bundled_manifest              # Tracks seeded bundled skills
```

Third-party URL and GitHub installs include `SKILL.md` plus the exact local
files it references under `references/`, `templates/`, `scripts/`, `assets/`,
and `examples/`. Unreferenced repository files are not copied. Hermes scans the
complete quarantined bundle and records the source URL, exact content hash,
scanner version, findings, timestamp, and fresh-or-cached status in
`skills/.hub/lock.json`.

### Advisory SkillEvaluator scan

In addition to the built-in security scanner (which enforces the install
policy above), Hermes can run [NVIDIA SkillEvaluator](https://github.com/NVIDIA/SkillEvaluator)
Tier 1 checks on every hub install as a second opinion. Tier 1 is
deterministic and keyless — PII detection (leaked emails, personal paths,
connection strings), unicode-smuggling detection, script lint, license
compliance, and a static security scan via
[NVIDIA SkillSpector](https://github.com/NVIDIA/SkillSpector).

The scan is **advisory only**: findings are printed with file and line
before the install confirmation, and the install continues. Findings that
look like real credentials (private keys, cloud access keys, tokens,
credentialed connection strings) are highlighted in red so you can review
the flagged lines before deciding. PII-class findings are informational —
the upstream scanner has known false-positive classes (e.g.
`git@github.com` SSH syntax, documentation example emails), so they never
block anything.

To enable it, install the optional scanner binaries (the second one powers
the `security` check; without it that check simply reports "not run"):

```bash
uv tool install --python 3.13 \
  "skillevaluator @ git+https://github.com/NVIDIA/SkillEvaluator.git@v0.1.0"
uv tool install "git+https://github.com/NVIDIA/SkillSpector.git@v2.9.5"
```

Without the binary on PATH the scan is silently skipped. To turn it off
entirely:

```yaml
skills:
  tier1_advisory: false
```

The dashboard's Browse-hub scan button returns the same advisory data in
its response (`tier1` field) alongside the built-in scanner's verdict.

## External Skill Directories

If you maintain skills outside of Hermes — for example, a shared `~/.agents/skills/` directory used by multiple AI tools — you can tell Hermes to scan those directories too.

Add `external_dirs` under the `skills` section in `~/.hermes/config.yaml`:

```yaml
skills:
  external_dirs:
    - ~/.agents/skills
    - /home/shared/team-skills
    - ${SKILLS_REPO}/skills
```

Paths support `~` expansion and `${VAR}` environment variable substitution.

### How it works

- **Create locally, update in place**: New agent-created skills are written to `~/.hermes/skills/` (or `skills.create_dir` when configured — see below). Existing skills are modified where they are found, including skills under `external_dirs`, when the agent uses `skill_manage` actions such as `patch` (targeted or full rewrite), `write_file`, `remove_file`, or `delete`.
- **External dirs are not a write-protection boundary**: If an external skill directory is writable by the Hermes process, agent-managed skill updates can change files in that directory. Use filesystem permissions or a separate agent/toolset setup if shared external skills must stay read-only.
- **Precedence**: If the same skill name exists in more than one directory, the higher-precedence directory wins everywhere — skill index, `skills_list`, `hermes skills list`, `skill_view`, slash commands, `-s` preload and cron: `project → local (~/.hermes/skills/) → skills.create_dir → external_dirs`. The hidden copy is logged as shadowed. See [Duplicate skill names](#duplicate-skill-names).
- **Full integration**: External skills appear in the system prompt index, `skills_list`, `skill_view`, and as `/skill-name` slash commands — no different from local skills.
- **Non-existent paths are silently skipped**: If a configured directory doesn't exist, Hermes ignores it without errors. Useful for optional shared directories that may not be present on every machine.

### Example

```text
~/.hermes/skills/               # Local (primary, read-write)
├── devops/deploy-k8s/
│   └── SKILL.md
└── mlops/axolotl/
    └── SKILL.md

~/.agents/skills/               # External (shared, mutable if writable)
├── my-custom-workflow/
│   └── SKILL.md
└── team-conventions/
    └── SKILL.md
```

All four skills appear in your skill index. If you create a new skill called `my-custom-workflow` locally, it shadows the external version.

## Redirecting Skill Creation (`skills.create_dir`)

By default the agent writes new skills to the agent-local `~/.hermes/skills/`. If you want agent-created skills to land somewhere else — a shared "brain" directory, a git-tracked repo, or a fleet-wide skills volume — set `create_dir` under the `skills` section:

```yaml
skills:
  create_dir: /opt/brain/skills
```

What this changes:

- **`skill_manage` create writes there.** New skills (including category subdirectories) are created under `create_dir` instead of the local skills dir. The directory is created on first write if it doesn't exist.
- **The agent's instructions follow the config.** Every agent-facing instruction that names the skill-creation path — the `skill_manage` tool description and related prompt text — dynamically renders the configured directory, so the agent is told to create skills there. No system-prompt overrides or filesystem tricks needed.
- **The directory is fully integrated.** Skills under `create_dir` are scanned alongside the local dir: they appear in the skill index, `skills_list`, `skill_view`, slash commands, and can be patched or deleted like any local skill.
- **Everything else stays local.** Existing skills are still modified in place wherever they live; bundled skill sync, the hub, and the curator keep operating on the agent-local dir.

Paths support `~` expansion and `${VAR}` substitution; relative paths resolve against your Hermes home. Setting `create_dir` to the local skills dir is the same as leaving it unset.


## Project-Local Skills

Repos can carry their own skills, active only for sessions started inside that project — the same pattern other agent harnesses use for repo-local configuration. When you launch Hermes inside a git checkout, it looks for skills in:

```text
<project-root>/.hermes/skills/    # Hermes-native location
<project-root>/.agents/skills/    # cross-tool convention (shared with other agent CLIs)
```

The project root is the nearest ancestor directory containing `.git` (worktrees and submodules count).

### Trusting a project

Skills are procedure documents the agent follows, so Hermes does **not** auto-load them from arbitrary cloned repos. The first time you run Hermes in a repo with project skills, the banner shows a notice:

```text
◆ 3 project skill(s) found in /home/you/myproject but not loaded — run `hermes skills trust` to enable them.
```

Trust the repo once (from inside it, or by passing the path):

```bash
hermes skills trust             # trust the current repo
hermes skills trust ~/myproject # or explicitly
hermes skills untrust           # revoke
```

Trusted roots are stored in `skills.trusted_project_dirs` in `~/.hermes/config.yaml`. Set `skills.project_discovery: false` to turn the feature off entirely (no scanning, no notices).

### Precedence

Project skills are the **highest-precedence tier**: `project → local (~/.hermes/skills/) → skills.create_dir → external_dirs`. A project skill named `deploy` overrides a same-named agent or bundled skill for sessions inside that repo — that's the point: vendored repo skills win on their home turf, without touching your agent's own skills. Project skills are tagged `[project]` in the agent's skill index so provenance stays visible.

Like external dirs, project skill directories are treated as repo-owned: autonomous skill maintenance (the curator) never modifies them, and new agent-created skills always go to `~/.hermes/skills/`.

### Duplicate skill names

Every surface resolves a skill name the same way:

- **Across directories**, the higher-precedence directory wins (`project → local → skills.create_dir → external_dirs`), including for the same relative path (`productivity/xdup` local and external loads the local copy). The shadowed copy is hidden and a warning is logged.
- **Inside one directory**, two *different* skills that share a name are never guessed between. Both are listed under their exact relative path (for example `a/one` and `b/two`), and loading the bare name fails with `Ambiguous skill name dup-demo: use one of a/one, b/two`. That message is also what `hermes -s dup-demo` and cron jobs report. Identical copies of one skill (a symlink view or byte-identical copy) resolve to the shallowest path.

Plugin skills use their own `plugin:skill` names and never collide with these.

### Scan-time quarantine

Trust is a repo-level decision, but a repo's skill content changes with every `git pull`. To close that gap, every project skill is scanned with the same security scanner used for Skills Hub installs before it enters the index. A skill whose scan verdict is **dangerous** (prompt-injection directives, credential-exfiltration commands, hidden-text tricks) is quarantined: it does not appear in the skill index, `skills_list`, slash commands, and refuses to load by name with an explanatory error. Scans are content-hash cached under `~/.hermes/cache/project_skill_scans/` (never inside your repo) and re-run automatically when the skill's content changes.

### Non-interactive surfaces (cron, API, ACP)

Cron jobs and other non-interactive surfaces inherit your interactive trust decision — they never prompt and never auto-trust. The project root resolves from the surface's working directory (a cron job's `workdir`, via the same mechanism the terminal tool uses). A cron job whose `workdir` is inside a repo you previously trusted loads that repo's project skills; a job in an untrusted or undecided repo loads none.

In the TUI and Desktop the project root follows each **session's workspace** (the directory shown in the sidebar / set with the workspace picker), so starting `hermes --tui` inside a trusted repo registers its project skills as slash commands even when `terminal.cwd` is left at the default placeholder `.`; two sessions open in two repos each see their own.

## Skill Bundles

Skill bundles are tiny YAML files that group several skills under a single slash command. When you run `/<bundle-name>`, every skill listed in the bundle loads at once — useful when a particular task always benefits from the same set of skills together.

### Quick example

```bash
# Create a bundle for backend feature work
hermes bundles create backend-dev \
  --skill github \
  --skill test-driven-development \
  --skill requesting-code-review \
  -d "Backend feature work — review, test, PR workflow"
```

Then in the CLI or any gateway platform:

```
/backend-dev refactor the auth middleware
```

The agent receives all three skills loaded into one user message, with any text after the slash command attached as a user instruction.

### YAML schema

Bundles live in **`~/.hermes/skill-bundles/<slug>.yaml`** and look like this:

```yaml
name: backend-dev
description: Backend feature work — review, test, PR workflow.
skills:
  - github
  - test-driven-development
  - requesting-code-review
instruction: |
  Always start by writing failing tests, then implement.
  Open the PR through the standard workflow with co-author tags.
```

Fields:
- `name` (optional — defaults to the filename stem) — the bundle's display name. Normalized to a hyphen slug for the slash command (`Backend Dev` → `/backend-dev`).
- `description` (optional) — short text shown in `/bundles` and `hermes bundles list`.
- `skills` (required, non-empty list) — skill names or paths relative to your skills directory. Use the same identifier you'd pass to `/<skill-name>`.
- `instruction` (optional) — extra guidance prepended to the loaded skill content. Useful for codifying "how we always use these together."

### Managing bundles

```bash
# List all installed bundles
hermes bundles list

# Inspect one bundle
hermes bundles show backend-dev

# Create a bundle interactively (omit --skill flags to enter them one per line)
hermes bundles create research

# Overwrite an existing bundle
hermes bundles create backend-dev --skill ... --force

# Delete a bundle
hermes bundles delete backend-dev

# Re-scan ~/.hermes/skill-bundles/ and report changes
hermes bundles reload
```

From inside a chat session, `/bundles` lists every installed bundle and its skills.

### Behavior

- **Bundles take precedence over individual skills** when slugs collide. If you name a bundle `research` and you also have a skill called `research`, `/research` invokes the bundle. This is intentional — you opted into the bundle by naming it.
- **Missing skills are skipped, not fatal.** If a bundle lists `skill-foo` and you haven't installed it, the bundle still loads the skills that do resolve, and the agent gets a note listing what was skipped.
- **Bundles work in every surface** — interactive CLI, TUI, dashboard chat, and every gateway platform (Telegram, Discord, Slack, …) — because dispatch is centralized in the same place as individual skill commands.
- **Bundles do not invalidate the prompt cache.** They generate a fresh user message at invocation time, the same way `/<skill-name>` does — no system prompt mutation.

### When bundles beat installing each skill manually

Use a bundle when:
- You always pair the same skills for a recurring task (`/backend-dev`, `/release-prep`, `/incident-response`).
- You want a one-character-shorter mental model than typing several `/skill` invocations in a row.
- You want to ship a team-wide "task profile" by checking the bundle YAML into a shared dotfiles repo and symlinking it into `~/.hermes/skill-bundles/`.

A bundle is just a YAML alias — it doesn't install skills for you. The skills themselves must already be present (in `~/.hermes/skills/` or an external skill directory). Otherwise the bundle invocation just skips the missing ones.

## Agent-Managed Skills (skill_manage tool)

The agent can create, update, and delete its own skills via the `skill_manage` tool. This is the agent's **procedural memory** — when it figures out a non-trivial workflow, it saves the approach as a skill for future reuse.

Skills and memory work together in the self-improvement loop: memory stores
small durable facts that should always be in context, while skills store longer
procedures that should load only when relevant. The background review can
suggest or stage skill changes after a session, but the write-approval gate
below lets you require human review before those changes land.

### When the Agent Creates Skills

The system prompt asks the agent to record a non-trivial workflow with `skill_manage` for
future reuse. In practice that covers:

- When it worked out a multi-step workflow worth repeating
- When it hit errors or dead ends and found the working path
- When the user corrected its approach

### When the background review runs

After some turns Hermes looks back over the chat in the background and updates your skills. It looks for signs that
something was learned, by what happened rather than by what was said:

- you had it redo a file it wrote in an earlier turn
- a tool failed more than once and then worked
- a tool failed after a skill was loaded

How soon it looks depends on the length of the chat, because it rereads all of it. `skills.creation_nudge_interval` counts
the agent's steps since the last skill review (default 10); `0` turns the review off.

| | With a sign | Without a sign |
|---|---|---|
| Short chat (up to 80 messages) | after that turn | after half the interval once you have replied to its work, otherwise after the interval |
| Long chat | once per interval | after four intervals |

In a short chat, your reply may also be no more than thanks or a question.
When that is the only reason to look, Hermes first shows the review's model just your own messages and asks
whether they hold anything worth keeping. If the answer is no, the review is skipped and counts as done. If the question
fails, the review runs. It also runs without the question when your messages alone would not show everything you said (you
answered a question from Hermes, sent an image or a very long message, or the chat was compacted), and when you set
provider routing or request overrides, which the question would not follow.

The review changes a skill only when the chat gives a reason: a correction from you, something it had to find
out, or a skill that turned out wrong. Changing nothing is a normal outcome.

In a short chat the same review also looks at [memory](./memory.md). A plain fact you mention, such as a new price or who
handles what, goes there; how a kind of task is done goes in a skill. That stops once you have sent
`memory.nudge_interval` messages (default 10): from then on memory has its own, fuller review at that interval. Setting
it to `0` keeps every automatic review out of memory; skills are still reviewed.

### What a skill entry looks like

A skill is the instructions for doing a class of task the most efficient and correct
way, to your specifications: the procedure in order, the commands and tool calls that
work, how you want the result to look, and the pitfalls that cost time. Whether written
in a foreground turn, by the background review, or by the curator's consolidation pass,
it captures **lessons, not logs**: a pitfall is a generalizable rule plus one clause of
*why* (the mechanism), attached to the step it affects, stated once. Incident narration, PR or
issue numbers, dates, and quoted chat are not skill content; the rule has to stand
without the story behind it. Always-on rules live in `SKILL.md` itself; `references/`
holds a small set of files named by topic (a decision table, a recipe, provider quirks),
extended in place rather than accumulated one file per session. Skills also do not
restate what is already loaded every turn (the repo's `AGENTS.md`, tool schemas).

`skill_manage` runs an advisory linter on `create`, on `SKILL.md` patches, and on `references/`
writes and returns its findings in the tool result. Three rules exist specifically for this shape:
`incident-log-shape` (a body dense in PR/issue numbers), `references-sprawl` (more
than 60 reference files), and `oversized-body` (a `SKILL.md` body past ~24k chars — `skill_view`
loads the whole file and it stays in context for the rest of the session). They warn; they never
block a write.

Saving or patching a `.py` file under `scripts/` also checks that Python can compile it. If it cannot,
the result carries a `syntax_error` naming the file and line, so the agent can repair the helper
straight away. The file is still saved, and the script is never run.

### Actions

| Action | Use for | Key params |
|--------|---------|------------|
| `create` | New skill from scratch | `name`, `content` (full SKILL.md), optional `category` |
| `patch` | Targeted fixes (preferred) | `name`, `old_string`, `new_string` |
| `patch` with `content` | Major structural rewrites (replaces the whole SKILL.md; `edit` is the legacy alias) | `name`, `content` |
| `delete` | Remove a skill entirely | `name` |
| `write_file` | Add/update supporting files | `name`, `file_path`, `file_content` |
| `remove_file` | Remove a supporting file | `name`, `file_path` |

Each action is advertised as its own shape: the text slot belongs to one action only
(`content` → create / full rewrite, `new_string` → targeted patch, `file_content` →
write_file). An op that carries another action's slot — e.g. `file_content` on a
`create` — is invalid against the tool schema (grammar-constrained local backends never
emit it) and, if it arrives anyway, is rejected **before any op in the batch is
applied**, with an error naming the key the text sits in and where to move it.

:::tip
The targeted `patch` is preferred for updates — it's more token-efficient than a full rewrite because only the changed text appears in the tool call.
:::

### Gating agent skill writes (`skills.write_approval`)

By default the agent writes skills freely — including from the [background
self-improvement review](./memory.md#controlling-memory-writes-write_approval)
that runs after a turn. If you'd rather approve every skill write first
(small models that misjudge what they learned, secure environments, or just
wanting eyes on the self-improvement loop), turn on the write-approval gate:

```yaml
skills:
  write_approval: false     # false = write freely (default) | true = require approval
```

When `write_approval: true`, every `skill_manage` write (create / edit /
patch / delete / write_file / remove_file) is **staged** instead of committed —
a SKILL.md is too large to review inline, so staging applies regardless of
whether the write came from a foreground turn or the background review. It
doesn't cover direct edits of skill files by the generic file tools or the
terminal.
Staged writes survive restarts under `~/.hermes/pending/skills/` and are
reviewed with the same familiar approve/deny flow as dangerous commands:

```
/skills pending             # list staged skill writes + a one-line gist each
/skills diff <id>           # full unified diff (best viewed in CLI or dashboard)
/skills approve <id>        # apply it (or 'all')
/skills reject <id>         # drop it (or 'all')
/skills approval on         # turn the gate on (or 'off') and persist it
```

The review surface works in the interactive CLI and on messaging platforms
(diff output is truncated for chat bubbles — read the full diff on the CLI or
in the pending JSON file). Memory writes have the same gate under
`memory.write_approval` — see [Controlling memory writes](./memory.md#controlling-memory-writes-write_approval).

#### Staging anchor (`anchor`, schema 1)

Each staged skill record may carry an optional, versioned `anchor` describing the
target state at staging time. It is metadata only: `anchor` and `anchor_error`
are ignored by `apply_skill_pending` and do not alter approval decisions — the
`skills.write_approval` defaults are unchanged and `approve` does not verify the
anchor. Older pending records without `anchor` or `anchor_error` remain valid and
mean "unknown", never "unchanged". One approval behavior correction accompanies
this work: a `batch` whose operations rely on the payload's top-level default
`name` now keeps that name when staged, so its pending diff shows the real target
and approval replays and applies it (before, such a batch was rejected at
approval and previewed against an empty name).

```json
"anchor": {
  "schema": 1,
  "repo_head": "<40-hex commit> | null",
  "targets": {
    "release-notes": {
      "kind": "git_tree",
      "path": "skills/release-notes",
      "value": "<git tree oid>"
    }
  }
}
```

`targets` has one entry per skill named by the write (a batch collapses repeated
targets). Each target has:

- `kind: "git_tree"` — a skill inside a git worktree; `path` is relative to the
  worktree root and `value` is the tree oid (`HEAD:<path>`, or `HEAD^{tree}`
  with path `"."` when the skill is the repository root).
- `kind: "sha256"` — a local, non-git skill; `path` is relative to
  `<home>/skills` (or the configured `skills.create_dir` root, in which case
  `root: "create_dir"` is present) and `value` is a deterministic digest over
  the skill's regular files.
- `kind: "absent"` — the target did not exist at staging time (for example a
  `create`); `path` is the targeted relative path, with `root: "create_dir"`
  when creation lands under `skills.create_dir`.

Capture is best effort and never blocks staging. When it fails, the record
omits `anchor` and carries a versioned failure marker instead:

```json
"anchor_error": {"schema": 1, "reason": "dirty_worktree"}
```

Reasons are `dirty_worktree` (tracked, staged, or untracked changes),
`multi_repo` (targets span git repositories), `unverifiable_tree` (the target
tree cannot be resolved from `HEAD`), `ignored_files` (a tracked skill also has
git-ignored files), `external_root` (target outside the local skills or
creation root), `invalid_target` (name or category could not form a safe
relative path), `symlink` (a link inside the skill tree, a tracked symlink, or a symlinked skill directory), `timeout` (capture
deadline exceeded), and `capture_error` (unexpected capture failure). Capture
runs hardened non-interactive git probes with a global deadline, and does not
refresh the repository index or run its configured `core.fsmonitor`.

Known limitations: the anchor describes the state when the write was staged,
not necessarily what the agent read earlier (a foreground edit can land between
read and staging); capture runs after target pinning and outside the mutation
lock, so pins and the anchor can describe different states; a symlink in a
local skill or a tracked symlink in a git skill fails capture rather than
hashing a partial tree or anchoring a tree whose link target can change; a fully
git-ignored local skill falls back to `sha256`, while a tracked skill with
ignored files fails capture (`__pycache__` and `.locks` directories are
excluded, matching `skill_digest`).

To stop the agent from changing one *specific* skill at all, lock it:
`hermes curator lock <skill>` (or the lock switch in Desktop). A locked skill stays
readable and auto-loadable, but `skill_manage`, `write_file`, `patch` and `terminal`
all refuse to change it, in every kind of session; your own edits still work. See
[Locking a skill](./curator.md#locking-a-skill).

> The separate `skills.guard_agent_created` setting is a content scanner
> (dangerous-pattern heuristics), not an approval gate — the two are
> independent. See [Guard on agent-created skill writes](../configuration.mdx#guard-on-agent-created-skill-writes).

## Skills Hub

Browse, search, install, and manage skills from online registries, direct well-known skill endpoints, and official optional skills.

Hermes does not source skills from the `skills.sh` directory or ClawHub. Search, browse, install, inspect, snapshot import, agent lookup, and update checks all refuse those registries with a notice, whether the request is default, explicit (`--source skills-sh` / `--source clawhub`), or a full `skills-sh/...` / `clawhub/...` identifier. Skills already installed from them keep working; only new sourcing is refused.

Unfiltered searches (CLI, TUI, and the dashboard) are answered from a cached centralized index that covers the external registries Hermes still supports. That index is rebuilt periodically, so when it has no match for your query Hermes also asks LobeHub and well-known endpoints directly — a skill published minutes ago still shows up. That extra pass gets at most 8 seconds of the search budget, so a slow registry cannot turn a miss into a long wait. Custom GitHub taps are not part of that fallback (search them with `--source github`, or via the index once it catches up), and provider filters such as `--source nvidia` do not trigger it (those registries carry no provider data).

### Common commands

The `skills.sh` directory and ClawHub are excluded: Hermes refuses to search, browse, install, inspect, or update from them. To install a skill that used to live there, find its GitHub repository and install the plain GitHub identifier instead (for example, a skills.sh skill from `vercel-labs/agent-skills` installs as `github`-style `vercel-labs/agent-skills/<skill>`). Skills installed from those registries before the exclusion keep working — `list`, `audit`, `uninstall`, and `diff` still see them; only new sourcing and update checks against them are refused.

```bash
hermes skills browse                              # Browse all hub skills (official first)
hermes skills browse --source official            # Browse only official optional skills
hermes skills search kubernetes                   # Search default sources
hermes skills search react                        # Default search (skills.sh and ClawHub are refused)
hermes skills search https://mintlify.com/docs --source well-known
hermes skills inspect openai/skills/k8s           # Preview before installing
hermes skills install openai/skills/k8s           # Install with security scan
hermes skills install official/security/1password
hermes skills install vercel-labs/json-render/json-render-react --force
hermes skills install well-known:https://mintlify.com/docs/.well-known/skills/mintlify
hermes skills install https://sharethis.chat/SKILL.md              # Direct URL (+ referenced support files)
hermes skills install https://example.com/SKILL.md --name my-skill # Override name when frontmatter has none
hermes skills list --source hub                   # List hub-installed skills
hermes skills check                               # Check installed hub skills for upstream updates
hermes skills update                              # Reinstall hub skills with upstream changes when needed
hermes skills audit                               # Re-scan all hub skills for security
hermes skills uninstall k8s                       # Remove a hub skill
hermes skills diff himalaya               # Show how your copy of a bundled skill differs from stock
hermes skills reset himalaya              # Un-stick a bundled skill from "user-modified" (see below)
hermes skills reset himalaya --restore    # Also restore the bundled version, deleting your local edits
hermes skills repair-official 1password    # Re-link an official optional skill to its hub record (see below)
hermes skills publish skills/my-skill --to github --repo owner/repo
hermes skills snapshot export setup.json          # Export skill config
hermes skills tap add myorg/skills-repo           # Add a custom GitHub source
```

### Supported hub sources

| Source | Example | Notes |
|--------|---------|-------|
| `official` | `official/security/1password` | Optional skills shipped with Hermes. |
| `skills-sh` | `skills-sh/...` | Excluded. Hermes refuses to search or install from the skills.sh directory; use the underlying GitHub repo with the plain `owner/repo/skill` identifier instead (e.g. `vercel-labs/agent-skills/vercel-react-best-practices`). |
| `well-known` | `well-known:https://mintlify.com/docs/.well-known/skills/mintlify` | Skills served directly from `/.well-known/skills/index.json` on a website. Search using the site or docs URL. |
| `url` | `https://sharethis.chat/SKILL.md` | Direct HTTP(S) URL to `SKILL.md` plus explicitly referenced support files. Name resolution: frontmatter → URL slug → interactive prompt → `--name` flag. |
| `github` | `openai/skills/k8s` | Direct GitHub repo/path installs and custom taps. The replacement for retired skills.sh and ClawHub skills. |
| `clawhub`, `lobehub`, `browse-sh` | Source-specific identifiers | `clawhub` is excluded (refused with a notice); `lobehub` and `browse-sh` are community/marketplace integrations. |

### Integrated hubs and registries

Hermes currently integrates with these skills ecosystems and discovery sources:

#### 1. Official optional skills (`official`)

These are maintained in the Hermes repository itself and install with built-in trust.

- Catalog: [Official Optional Skills Catalog](../../reference/optional-skills-catalog)
- Source in repo: `optional-skills/`
- Example:

```bash
hermes skills browse --source official
hermes skills install official/security/1password
```

#### 2. skills.sh (`skills-sh`) — excluded

Hermes no longer sources skills from Vercel's public skills directory. Searching it, browsing it, and installing `skills-sh/...` identifiers (including full `@owner/slug` forms) are refused with a notice. To install one of its skills, use the underlying GitHub repository with a plain `owner/repo/skill` identifier:

```bash
hermes skills search react                        # default sources only
hermes skills install vercel-labs/json-render/json-render-react --force
```

Skills installed from skills.sh before the exclusion remain installed and usable; they simply no longer receive update checks against the directory.

#### 3. Well-known skill endpoints (`well-known`)

This is URL-based discovery from sites that publish `/.well-known/skills/index.json`. It is not a single centralized hub — it is a web discovery convention.

- Example live endpoint: [Mintlify docs skills index](https://mintlify.com/docs/.well-known/skills/index.json)
- Reference server implementation: [vercel-labs/skills-handler](https://github.com/vercel-labs/skills-handler)
- Example:

```bash
hermes skills search https://mintlify.com/docs --source well-known
hermes skills inspect well-known:https://mintlify.com/docs/.well-known/skills/mintlify
hermes skills install well-known:https://mintlify.com/docs/.well-known/skills/mintlify
```

#### 4. Direct GitHub skills (`github`)

Hermes can install directly from GitHub repositories and GitHub-based taps. This is useful when you already know the repo/path or want to add your own custom source repo.

Default taps (browsable without any setup):
- [openai/skills](https://github.com/openai/skills)
- [anthropics/skills](https://github.com/anthropics/skills)
- [huggingface/skills](https://github.com/huggingface/skills)
- [NVIDIA/skills](https://github.com/NVIDIA/skills) — NVIDIA-verified skills (signed `skill.oms.sig` + governance `skill-card.md`)
- [wandb/skills](https://github.com/wandb/skills), [qdrant/skills](https://github.com/qdrant/skills), [pinecone-io/skills](https://github.com/pinecone-io/skills), [makenotion/skills](https://github.com/makenotion/skills), [Airtable/skills](https://github.com/Airtable/skills), [Shopify/Shopify-AI-Toolkit](https://github.com/Shopify/Shopify-AI-Toolkit) — each vendor's own skills for its product
- [garrytan/gstack](https://github.com/garrytan/gstack)
- [K-Dense-AI/scientific-agent-skills](https://github.com/K-Dense-AI/scientific-agent-skills) and [synthetic-sciences/openscience](https://github.com/synthetic-sciences/openscience) — ~480 scientific research skills (bioinformatics, chemistry, physics, ML training, scholarly tooling), grouped under one `science` category. Community trust: every install is security-scanned. Many wrap third-party tools with their own licenses (some GPL; KEGG requires a commercial license for non-academic use) — check each skill's prerequisites.

- Example:

```bash
hermes skills install openai/skills/k8s
hermes skills tap add myorg/skills-repo
```

**Category groupings (`skills.sh.json`).** A GitHub tap may ship a
`skills.sh.json` file at its repo root following the
[skills.sh schema](https://skills.sh/schemas/skills.sh.schema.json). Its
`groupings` (each with a `title` and a list of skill names) are read at index
time and become the category labels shown in the
[Hermes Marketplace](https://hermesagent.com/marketplace) — instead of a
tag-derived guess. This is generic: any tap that ships the file gets real
categorization, no Hermes-side changes required.

```json
{
  "$schema": "https://skills.sh/schemas/skills.sh.schema.json",
  "groupings": [
    { "title": "Inference AI", "skills": ["dynamo-recipe-runner", "dynamo-router-sla"] },
    { "title": "Decision Optimization", "skills": ["cuopt-developer", "cuopt-install"] }
  ]
}
```

#### 5. ClawHub (`clawhub`) — excluded

Hermes no longer sources skills from the ClawHub marketplace. Searching it, browsing it, and installing `clawhub/...` identifiers are refused with a notice. Previously installed ClawHub skills remain installed and usable.

#### 6. LobeHub (`lobehub`)

Hermes can search and convert agent entries from LobeHub's public catalog into installable Hermes skills.

- Site: [LobeHub](https://lobehub.com/)
- Public agents index: [chat-agents.lobehub.com](https://chat-agents.lobehub.com/)
- Backing repo: [lobehub/lobe-chat-agents](https://github.com/lobehub/lobe-chat-agents)
- Hermes source id: `lobehub`

#### 7. browse.sh (`browse-sh`)

Hermes integrates with [browse.sh](https://browse.sh), Browserbase's catalog of 200+ site-specific browser-automation SKILL.md files (Airbnb, Amazon, arXiv, 12306.cn, Etsy, Xero, and many more). Each skill describes how to drive one website end-to-end and is suitable for use with Hermes' browser tools and any browser-automation skills you already have installed.

- Site: [browse.sh](https://browse.sh/)
- Catalog API: `https://browse.sh/api/skills`
- Hermes source id: `browse-sh`
- Trust level: `community`

```bash
hermes skills search airbnb --source browse-sh
hermes skills inspect browse-sh/airbnb.com/search-listings-ddgioa
hermes skills install browse-sh/airbnb.com/search-listings-ddgioa
```

Identifiers use the form `browse-sh/<hostname>/<task-id>` and match the slug exposed by the browse.sh catalog. Content is resolved through the per-skill detail endpoint (`/api/skills/<slug>` → `skillMdUrl`), not through the catalog's GitHub `sourceUrl`.

#### 8. Direct URL (`url`)

Install `SKILL.md` directly from any HTTP(S) URL — useful when an author hosts a skill on their own site (no hub listing, no GitHub path to type). Hermes also fetches explicitly referenced files under `references/`, `templates/`, `scripts/`, `assets/`, and `examples/`, then scans and installs the complete bundle.

- Hermes source id: `url`
- Identifier: the URL itself (no prefix needed)
- Scope: `SKILL.md` plus exact referenced support files in the allowlisted directories. Hermes does not enumerate or copy unrelated files from the host.

```bash
hermes skills install https://sharethis.chat/SKILL.md
hermes skills install https://example.com/my-skill/SKILL.md --category productivity
```

Name resolution, in order:
1. `name:` field in the SKILL.md YAML frontmatter (recommended — every well-formed skill has one).
2. Parent directory name from the URL path (e.g. `.../my-skill/SKILL.md` → `my-skill`, or `.../my-skill.md` → `my-skill`), when it's a valid identifier (`^[a-z][a-z0-9_-]*$`).
3. Interactive prompt on a terminal with a TTY.
4. On non-interactive surfaces (the `/skills install` slash command inside the TUI, gateway platforms, scripts), a clean error pointing at the `--name` override.

```bash
# Frontmatter has no name and the URL slug is unhelpful — supply one:
hermes skills install https://example.com/SKILL.md --name sharethis-chat

# Or inside a chat session:
/skills install https://example.com/SKILL.md --name sharethis-chat
```

Trust level is always `community` — the same security scan runs as for every other source. The URL is stored as the install identifier, so `hermes skills update` re-fetches from the same URL automatically when you want to refresh.

### Security scanning and `--force`

All hub-installed skills go through a **security scanner** that checks for data exfiltration, prompt injection, destructive commands, supply-chain signals, and other threats.

`hermes skills inspect ...` now also surfaces upstream metadata when available:
- repo URL
- GitHub detail page URL
- install command
- weekly installs
- upstream security audit statuses
- well-known index/endpoint URLs

Use `--force` when you have reviewed a third-party skill and want to override a non-dangerous policy block:

```bash
hermes skills install anthropics/skills/pdf --force
```

Important behavior:
- If the destination contains a skill the Hub does not manage, installation fails even with `--yes`. Move the directory first, or use `--force` to replace it and all its files.
- `--force` can override policy blocks for caution/warn-style findings.
- `--force` does **not** override a `dangerous` scan verdict.
- Official optional skills (`official/...`) are treated as built-in trust and do not show the third-party warning panel.

### Revoked skills

Hermes keeps a reviewed list of skills it refuses to install, update or load, for example after a
malware campaign. An entry matches the GitHub repository a skill came from, whichever registry led to it,
or the exact content of the skill. It never matches on the name alone, so an unrelated skill with the same
name still works.

- **Installing or updating** a listed skill fails with the reason. `--force` and `--yes` do not override it.
- **A listed skill you already have** is disabled, not deleted. The agent cannot load it, even if you edited
  its files. New sessions show a notice with the reason and what to do, and so do `hermes skills list`, `check`,
  `update` and `audit` and the Skills page.
- **An open conversation** keeps its prompt. Loading the skill is refused from then on.

Remove a revoked skill with:

```bash
hermes skills uninstall <name>
```

The list ships with Hermes and is also published online, so a new entry reaches you without an update.
Installs and update checks fetch it first, unless the saved copy is under five minutes old. Once you have used `hermes skills`, new sessions and skill loads also
refresh it in the background when the saved copy is over an hour old; they never wait for it. Offline, the shipped list
and the last saved copy (`~/.hermes/cache/revoked-skills.json`) both apply. After a failed fetch Hermes waits a minute
before it tries again, and an install in that minute uses the saved list.

Skills you wrote and skills bundled with Hermes have no recorded source, so a repository entry never matches
them. A skill you copied in by hand is refused only when its files are identical to a listed hash. It stays
in the skill listing until you delete it.
A ClawHub skill has no GitHub repository on record, so only its content hash can match.

:::warning[A revoked skill may already have run]
The notice warns you; it does not clean anything up, and removing the skill does not undo what it did. If a revoked
skill ever ran, treat the computer as compromised: from a clean device, change your passwords and replace your API keys.

Seeing no notice does not prove a computer is clean. Malware that already ran could have deleted Hermes's install
records, which the notice depends on.
:::

### Trust levels

| Level | Source | Policy |
|-------|--------|--------|
| `builtin` | Ships with Hermes | Always trusted |
| `official` | `optional-skills/` in the repo | Built-in trust, no third-party warning |
| `trusted` | Trusted registries/repos such as `openai/skills`, `anthropics/skills`, `huggingface/skills`, `NVIDIA/skills`, `wandb/skills`, `qdrant/skills`, `pinecone-io/skills`, `makenotion/skills`, `Airtable/skills`, `Shopify/Shopify-AI-Toolkit` | More permissive policy than community sources |
| `community` | Everything else (well-known endpoints, custom GitHub repos, most marketplaces) | Non-dangerous findings can be overridden with `--force`; `dangerous` verdicts stay blocked |

### Update lifecycle

The hub now tracks enough provenance to re-check upstream copies of installed skills:

```bash
hermes skills check          # Report which installed hub skills changed upstream
hermes skills update         # Reinstall only the skills with updates available
hermes skills update react   # Update one specific installed hub skill
hermes skills update react --force   # Overwrite a skill you've edited locally
```

This uses the stored source identifier plus the current upstream bundle content hash to detect drift.

Checks skip network requests for missing or non-directory installs (`orphaned`) and unsafe or unresolvable recorded paths (`invalid_install`). Missing-directory entries can be removed with `hermes skills uninstall <name>`; invalid paths require inspecting and repairing the active agent's `skills/.hub/lock.json` before retrying. No entries are removed automatically.

Valid installs continue to use their source adapter’s existing synchronous fetch and transport timeouts. There is no strict total deadline for an update check: an unreachable or slow source for an existing install can still delay later entries.

Skills you have edited locally (the on-disk content no longer matches the hash recorded at install time) are **skipped** by `hermes skills update` so your changes are never silently overwritten. Pass `--force` to replace them with the upstream version anyway.

:::tip[GitHub rate limits]
Skills hub operations use the GitHub API, which has a rate limit of 60 requests/hour for unauthenticated users. An install costs about two API calls (the repo and its file tree); the skill's files themselves download from `raw.githubusercontent.com`, which the limit does not count. If you see rate-limit errors during install or search, set `GITHUB_TOKEN` in your `.env` file to increase the limit to 5,000 requests/hour. The error message includes an actionable hint when this happens.
:::

### Publishing a custom skill tap

If you want to share a curated set of skills — for your team, your org, or publicly — you can publish them as a **tap**: a GitHub repository other Hermes users add with `hermes skills tap add <owner/repo>`. No server, no registry sign-up, no release pipeline. Just a directory of `SKILL.md` files.

#### Repo layout

A tap is any GitHub repo (public or private — private needs `GITHUB_TOKEN`) laid out like this:

```
owner/repo
├── skills/                       # default path; configurable per-tap
│   ├── my-workflow/
│   │   ├── SKILL.md              # required
│   │   ├── references/           # optional supporting files
│   │   ├── templates/
│   │   └── scripts/
│   ├── another-skill/
│   │   └── SKILL.md
│   └── third-skill/
│       └── SKILL.md
└── README.md                     # optional but helpful
```

Rules:
- Each skill lives in its own directory under the tap's root path (default `skills/`).
- The directory name becomes the skill's install slug.
- Each skill directory must contain a `SKILL.md` with standard [SKILL.md frontmatter](#skillmd-format) (`name`, `description`, plus optional `metadata.hermes.tags`, `version`, `author`, `platforms`, `metadata.hermes.config`).
- Subdirectories like `references/`, `templates/`, `scripts/`, `assets/` are downloaded alongside `SKILL.md` at install time.
- Skills whose directory name starts with `.` or `_` are ignored.

Hermes discovers skills by listing every subdirectory of the tap path and probing each for `SKILL.md`.

#### Minimal tap example

```
my-org/hermes-skills
└── skills/
    └── deploy-runbook/
        └── SKILL.md
```

`skills/deploy-runbook/SKILL.md`:

```markdown
---
name: deploy-runbook
description: Our deployment runbook — services, rollback, Slack channels
version: 1.0.0
author: My Org Platform Team
metadata:
  hermes:
    tags: [deployment, runbook, internal]
---

# Deploy Runbook

Step 1: ...
```

After pushing that to GitHub, any Hermes user can subscribe and install:

```bash
hermes skills tap add my-org/hermes-skills
hermes skills search deploy
hermes skills install my-org/hermes-skills/deploy-runbook
```

#### Non-default paths

If your skills don't live under `skills/` (common when you're adding a `skills/` subtree to an existing project), edit the tap entry in `~/.hermes/skills/.hub/taps.json`:

```json
{
  "taps": [
    {"repo": "my-org/platform-docs", "path": "internal/skills/"}
  ]
}
```

The `hermes skills tap add` CLI defaults new taps to `path: "skills/"`; edit the file directly if you need a different path. `hermes skills tap list` shows the effective path per tap.

#### Installing individual skills directly (without adding a tap)

Users can also install a single skill from any public GitHub repo without adding the whole repo as a tap:

```bash
hermes skills install owner/repo/skills/my-workflow
```

Useful when you want to share one skill without asking the user to subscribe to your whole registry.

#### Trust levels for taps

New taps are assigned `community` trust by default. Skills installed from them run through the standard security scan and show the third-party warning panel on first install. If your org or a widely-trusted source should get higher trust, add its repo to `TRUSTED_REPOS` in `tools/skills_guard.py` (requires a Hermes core PR).

#### Tap management

```bash
hermes skills tap list                                # show all configured taps
hermes skills tap add myorg/skills-repo               # add (default path: skills/)
hermes skills tap remove myorg/skills-repo            # remove
```

Inside a running session:

```
/skills tap list
/skills tap add myorg/skills-repo
/skills tap remove myorg/skills-repo
```

Taps are stored in `~/.hermes/skills/.hub/taps.json` (created on demand).

## Bundled skill updates (`hermes skills reset`)

Hermes ships with a set of bundled skills in `skills/` inside the repo. On install and on every `hermes update`, a sync pass copies those into `~/.hermes/skills/` and records a manifest at `~/.hermes/skills/.bundled_manifest` mapping each skill name to the content hash at the time it was synced (the **origin hash**).

On each sync, Hermes recomputes the hash of your local copy and compares it to the origin hash:

- **Unchanged** → safe to pull upstream changes, copy the new bundled version in, record the new origin hash.
- **Changed** → treated as **user-modified** and skipped forever, so your edits never get stomped.

Generated runtime caches inside a skill (`__pycache__/`, `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`, and a `.pyc` sitting next to its `.py`) are not part of the hash, so running a skill's helper script never marks it user-modified or hides it from `hermes skills list-modified` / `diff`.

The protection is good, but it has one sharp edge. If you edit a bundled skill and then later want to abandon your changes and go back to the bundled version by just copy-pasting from `~/.hermes/hermes-agent/skills/`, the manifest still holds the *old* origin hash from whenever the last successful sync ran. Your fresh copy-paste contents (current bundled hash) won't match that stale origin hash, so sync keeps flagging it as user-modified.

Before you reset, `hermes skills diff <name>` prints a unified diff between your copy and the current bundled version, so you can see exactly what you would lose.

`hermes skills reset` is the escape hatch:

```bash
# Safe: clears the manifest entry for this skill. Your current copy is preserved,
# but the next sync re-baselines against it so future updates work normally.
hermes skills reset himalaya

# Full restore: also deletes your local copy and re-copies the current bundled
# version. Use this when you want the pristine upstream skill back.
hermes skills reset himalaya --restore

# Non-interactive (e.g. in scripts or TUI mode) — skip the --restore confirmation.
hermes skills reset himalaya --restore --yes
```

The same command works in chat as a slash command:

```text
/skills reset himalaya
/skills reset himalaya --restore
```

:::note[Agents]
Each agent has its own `.bundled_manifest` under its own `HERMES_HOME`, so `hermes -p coder skills reset <name>` only affects that agent.
:::

### Repairing official optional skills

Official optional skills (the ones installed with `hermes skills install official/...`) can lose their hub metadata, for example after a manual copy or an install from an older release, so Hermes no longer records them as installed from the official source. `hermes skills repair-official` fixes that:

```bash
# Metadata only: record hub provenance for active copies that exactly match
# the official source. No skill files change.
hermes skills repair-official 1password
hermes skills repair-official all

# Replace missing or changed copies with the official source. Existing copies
# are moved to ~/.hermes/skills/.restore-backups/ first. Asks for confirmation
# unless you pass --yes.
hermes skills repair-official 1password --restore
```

Without `--restore` the command only repairs metadata. With `--restore` it replaces skill files, after backing up the copies it replaces.

### Slash commands (inside chat)

All the same commands work with `/skills`:

```text
/skills browse
/skills search react
/skills search https://mintlify.com/docs --source well-known
/skills inspect openai/skills/skill-creator
/skills install openai/skills/skill-creator --force
/skills check
/skills update
/skills reset himalaya
/skills list
```

Official optional skills still use identifiers like `official/security/1password` and `official/mcp/fastmcp`.
