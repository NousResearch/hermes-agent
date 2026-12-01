---
sidebar_position: 5
title: "Maintaining a Hermes Fork"
description: "Upstream sync, safe autonomy settings, and development rules for Hermes forks"
---

# Maintaining a Hermes Fork

This guide keeps a Hermes fork close to `NousResearch/hermes-agent` while making local changes reviewable and keeping runtime state out of source control.

## Source of truth

- Keep `upstream` pointed at `https://github.com/NousResearch/hermes-agent` and `origin` pointed at the fork.
- Check upstream `main` and release notes before implementing a new provider, platform, model, tool or UI capability. Prefer upstream's implementation and extend it at an existing edge.
- Keep fork-only changes small, isolated and documented. Avoid carrying duplicate features, prompt changes, tool schemas or dependency overrides without a concrete need.
- Work on `codex/*` branches. Review changes before publishing; do not force-push a shared branch or publish runtime credentials.

## Upstream update procedure

1. Fetch upstream branches and tags, then compare the fork with `upstream/main` and the latest release notes. Review changes to `AGENTS.md`, config defaults, security advisories, provider/platform registries, `pyproject.toml`/`uv.lock`, prompt assembly and the Docker runtime.
2. Create a dedicated sync branch from the current fork main. Integrate upstream changes using the repository's rebase/merge policy; preserve fork-only commits and resolve conflicts in favor of upstream behavior unless a documented fork requirement says otherwise.
3. Re-check each local patch against upstream. Drop patches that upstream has absorbed, and salvage authored fixes with cherry-picks when that keeps attribution intact.
4. Update docs and safe config snapshots with behavior changes. For prompt or tool-surface changes, regenerate and review the prompt-surface fixture and obtain the required maintainer approval.
5. Run the repository's required checks and focused behavior tests for the touched boundary. For config, security, path, profile or persistence changes, use a disposable `HERMES_HOME`; never test against the live Docker volume.
6. Review the final diff for secrets, profile leaks, weakened approvals, unexpected provider surface changes and third-party plugin crossings before pushing the branch.

## Runtime autonomy profile

The Windows Docker gateway bind-mounts the git-ignored `.hermes-docker/` directory as `/opt/data`; the agent's `terminal.backend: local` therefore runs inside the gateway container rather than on the Windows host. The image does not mount the Docker socket or a host workspace. Keep that boundary when changing Compose.

The intended autonomy level is moderate to high for reversible work inside the container:

- `approvals.mode: smart` lets routine commands proceed, denies clearly dangerous commands and asks when risk is uncertain. Never set it to `off` or enable YOLO as a persistent default.
- Keep `cron_mode`, `single_query_mode` and `unattended_mode` at `deny`; unattended work cannot answer its own approval prompt.
- Scheduled jobs request approval instead of working around a block. Attach the bundled `scheduled-autonomy` skill to every cron job (`--skill scheduled-autonomy`): the job does read, research and drafting work alone, prepares each action that needs a person (external messages, Git pushes, deletes, installs, `execute_code`, dangerous commands, config or policy changes) without running it, and ends its result with a numbered "Precisa do seu OK" block. `cron.mirror_delivery: true` makes that delivery a conversation, so a reply such as "ok 1" continues the job's session with the user present and the normal approval prompt applies. Give each job a narrow `enabled_toolsets` list and leave `terminal` out of jobs that do not need it.
- `approvals.smart_policy` does not govern cron jobs: the cron context resolves from `cron_mode` before the smart guardian runs. In a cron job only dangerous terminal commands, `execute_code` and plugin-escalated tools reach the gate; reads, web search, MCP tools and ordinary file writes run without one. The skill's tiers cover that gap by instruction, not enforcement.
- Allow ordinary repository inspection, edits, builds and required checks. Require human approval for destructive data operations, credential access, security-policy changes, plugin/system updates outside PM's pinned and scanned path, external messages, opening ports, Git pushes and releases.
- Keep private URL blocking, secret redaction and protected instruction-file writes enabled. Scan agent-created skills, but leave routine skill and memory writes autonomous.
- Keep interactive and unattended loop hard stops enabled. The current stop thresholds are 5 exact failures, 8 repeated failures of the same tool, or 5 idempotent calls without progress. Bound a single turn to 20 web searches and 8 subagents; these caps reset on each turn.
- Keep automatic plugin application disabled. Review updates and apply them explicitly through Hermes' supported update path.
- Before enabling shared messaging rooms, set user allowlists and finite approval IDs. Do not use wildcard room access or rely on the default wildcard approver list in a shared chat.

The checked-in `docker/hermes-runtime-config.json` is an allowlisted snapshot of model routing and safety/autonomy keys. Use `just sync-docker-runtime-config Export` to refresh it from the running gateway and `Import` after pulling a reviewed snapshot. The helper rejects keys outside its allowlist; `.env`, `auth.json`, sessions, memories and logs remain in `.hermes-docker/` and are never synced.

## Runtime and source control boundary

- Keep `.env`, OAuth state, `auth.json`, sessions, databases, logs, memory and plugin state inside `.hermes-docker/` (git-ignored). Do not commit it or copy `.hermes` into tracked paths.
- Commit only reviewed source, docs and the safe allowlisted config snapshot. A model ID or provider name is safe to share; API keys, tokens, account identifiers, private URLs and profile-specific allowlists are not.
- The original `%USERPROFILE%\.hermes` folder is a migration backup only. Do not point the running Compose services back to it.
- Docker Desktop bind mounts cross the Windows/WSL boundary, and OneDrive sync can rewrite files under it; both can corrupt SQLite WAL state. Prefer a checkout outside OneDrive, and switch `/opt/data` to a named volume if session databases show corruption.

## TARS persona and routines

Hermes loads only four persona-related files on its own: `$HERMES_HOME/SOUL.md` (identity, also in cron), `memories/USER.md` and `memories/MEMORY.md` (agent-managed, 1,375 and 2,200 characters), and one project file from the working directory (`.hermes.md`, then the `AGENTS.md` chain, `CLAUDE.md`, `.cursorrules`). The TARS layout maps onto those slots instead of adding files Hermes would never read:

| Source in the repo | Runtime target | Loaded |
| --- | --- | --- |
| `docker/SOUL.md` | `/opt/data/SOUL.md` | Always (identity, voice, reasoning, limits) |
| `docker/tars/memories/USER.md`, `MEMORY.md` | `/opt/data/memories/` | Always; seed entries only, the agent keeps the rest |
| `docker/tars/workspace/AGENTS.md` | `/opt/data/workspace/AGENTS.md` | Chats (`terminal.cwd`) and TARS routines (`workdir`) |
| `docker/tars/workspace/tars/*.md` | `/opt/data/workspace/tars/` | On demand, indexed by that AGENTS.md |
| `docker/tars/PERSONALITY.yaml` | `personalities.*` in `config.yaml` | When selected with `/personality` |
| `docker/tars/skills/*` | `/opt/data/skills/tars/` | Skill index; body on demand |
| `docker/tars-cron-jobs.json` | `/opt/data/cron/jobs.json` | Scheduled, with `scheduled-autonomy` |

The repository `AGENTS.md` and `SECURITY.md` stay the upstream contributor guide and vulnerability policy. `TOOLS.md` (MCP Brasil catalog) is mounted at `/opt/data/TOOLS.md` and referenced from the workspace manual. Personal data (name, city) never enters the repository: `USER.md` is a template whose placeholders the setup fills from `-OperatorName`, `-City` and `-TimeZone`.

`just tars-setup` (`scripts/tars_setup.ps1`) consolidates all of it into the running gateway without overwriting state:

- `SOUL.md` is installed only when missing or still the stock Hermes default. A customized file is kept and the TARS version is written beside it as `SOUL.tars.md`; `-ForceSoul` replaces it after a timestamped backup.
- Memory seeds are appended only when no entry with the same label exists and the file stays inside its limit.
- Workspace documents and skills are copied when missing; a differing file gets the shipped version beside it as `*.new.md`.
- `terminal.cwd`, `timezone` and each `personalities.<name>` are set only while unset or still the default.
- Each routine is created **paused** and skipped when a job with the same name exists (the script prints the `hermes cron edit` that would align it). Test with `hermes cron run <id>`, then `hermes cron resume <id>`.
- `-EnableKanban` initializes the board and enables the `kanban` toolset on Telegram. `kanban.review_dispatch: false` lives in the safe config snapshot: personal tasks are reviewed by the operator.

Telegram delivery needs `TELEGRAM_HOME_CHANNEL` in `.hermes-docker/.env`; without it cron preflight blocks the job once (`blocked_config`) without spending tokens. Routine runs keep `approvals.cron_mode: deny`.
