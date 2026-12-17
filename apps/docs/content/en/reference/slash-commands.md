---
sidebar_position: 2
title: "Slash Commands Reference"
description: "Complete reference for interactive CLI and messaging slash commands"
---

# Slash Commands Reference

Hermes has two slash-command surfaces, both driven by a central `COMMAND_REGISTRY` in `hermes_cli/commands.py`:

- **Interactive CLI slash commands** — dispatched by `cli.py`, with autocomplete from the registry
- **Messaging slash commands** — dispatched by `gateway/run.py`, with help text and platform menus generated from the registry

Installed skills are also exposed as dynamic slash commands on both surfaces. (`/plan` used to be one of these; it is now a built-in command — see the Session table below.) A skill whose name matches a built-in command (or one of its aliases) never gets its own `/<name>` — the built-in wins and the skill stays loadable via `/skill <name>`; `/skills list`, `/help skills` and the command palette mark such a skill with `slash command /<name> unavailable — name taken by built-in; use /skill <name>`.

## Permissions and admin/user split

Every messaging platform that supports a per-user allowlist (Telegram, Discord, Slack, Matrix, Mattermost, Signal, …) also supports a two-tier slash command split: **admins** get every registered command, **regular users** only get the names you list in `user_allowed_commands` (plus the always-allowed floor `/help` and `/whoami`). Configure `allow_admin_from` and `user_allowed_commands` (and the per-group equivalents `group_allow_admin_from` / `group_user_allowed_commands`) inside the platform's `extra:` block in `~/.hermes/config.yaml`.

A few forms that folded into another command keep their own `user_allowed_commands` key, so allowing the parent command does not allow them: `goal-add` (`/goal add`, `/goal remove`, `/goal subgoals`), `model-runtime` (`/model --runtime`), `status-egress` (the egress block of `/status`) and `help-pages` (`/help <page>`). A list that still names the old command (`subgoal`, `codex-runtime`, `egress`, `commands`) grants its new key, and `topup` grants `billing`. `reload-mcp` and `reload-skills` still admit `/reload mcp` and `/reload skills` (one each); `reload` admits both.

See the per-platform docs for examples — the structure is identical across platforms:

- [Telegram](../user-guide/messaging/telegram.md#slash-command-access-control)
- [Discord](../user-guide/messaging/discord.md)
- [Slack](../user-guide/messaging/slack.md)
- [Matrix](../user-guide/messaging/matrix.md)
- [Mattermost](../user-guide/messaging/mattermost.md)
- [Signal](../user-guide/messaging/signal.md)

If `allow_admin_from` is unset for a scope, that scope stays in unrestricted backward-compat mode — every allowed user can run every command.

## Interactive CLI slash commands

Type `/` in the CLI to open the autocomplete menu. Built-in commands are case-insensitive.

### Session

| Command | Description |
|---------|-------------|
| `/new [name]` (alias: `/reset`) | Start a new session (fresh session ID + history). Optional `[name]` sets the initial session title — e.g. `/new my-experiment` opens a fresh session already titled `my-experiment` so it's easy to find later with `/resume`. Append `now`, `--yes`, or `-y` to skip the confirmation modal — e.g. `/reset now`, `/new --yes my-experiment`. |
| `/clear` | Clear screen and start a new session |
| `/history` | Show conversation history (respects `/timestamps`) |
| `/save <json\|md\|html> [filename] [redact]` | Export the current session as a JSON snapshot, a Markdown transcript, or a standalone HTML page (`markdown` and `snapshot` are accepted aliases). `redact` scrubs API keys, tokens, and credentials before writing and always comes last, after the optional filename: `/save md notes.md redact`. The file is written on your machine, even when the session runs on a remote machine (an older Hermes there without `session.export` can only save default-named JSON on its own host). CLI and TUI: `filename` resolves against the current directory, otherwise the file is auto-named under `~/.hermes/sessions/saved/`. Desktop opens a save dialog (pre-filled with `filename` when given). A bare `/save` prints usage in the classic CLI and saves JSON in the TUI and Desktop. |
| `/prompt` (alias: `/compose`) | Compose your next prompt in `$EDITOR` (markdown) instead of the inline input — useful for long, multi-line, or carefully-formatted prompts. |
| `/retry` | Retry the last message (resend to agent) |
| `/undo` | Remove the last user/assistant exchange |
| `/rewind [N \| fork N]` | **Backtrack** (classic CLI; also `Esc`, `Esc` on an idle, empty prompt: the first shows `esc again to edit previous message`). Opens a transcript browser of your prompts and replies with the latest prompt selected in reverse video: `←`/`→` (`h`/`l`) pick a prompt, `↑`/`↓` (`k`/`j`) and `PgUp`/`PgDn` scroll. `Enter` puts it back in the composer for editing: sending the edit cuts the session back to just before that prompt (the later messages are archived, as with `/undo`) and sends the new text; cancelling with `Esc Esc`, `Ctrl+C` or an empty submit removes nothing. `f` forks instead: a new branched session holding only the history before that prompt, with the prompt prefilled (not sent); the original session is kept as it was. `Esc` or `q` closes. `/rewind N` edits prompt N directly and `/rewind fork N` forks before it. |
| `/title` | Set a title for the current session (usage: /title My Session Name) |
| `/compress [here [N] \| focus topic \| --preview]` | Manually compress conversation context (flush memories + summarize). `/compress here [N]` summarizes everything except the most recent N exchanges (default 2), kept verbatim — pick your own compression boundary. A focus topic narrows what a full summary preserves. `/compress --preview` (or `--dry-run`) shows what would be compressed without changing the conversation. |
| `/rollback` | List or restore filesystem checkpoints (usage: /rollback [number]) |
| `/diff [staged\|all\|session] [--stat] [path...]` | Show git changes in the working directory. Default: unstaged changes plus untracked files. `staged` shows what's staged for commit, `all` everything since HEAD, and `session` the cumulative diff of everything Hermes changed here (from the earliest retained checkpoint baseline — requires checkpoints to be enabled; complements `/rollback diff <N>`). `--stat` prints just the changed-file summary; path arguments restrict the diff. |
| `/backup` | **CLI only.** One command for state snapshots and agent archives: `snapshot`, `export`, `import` (below). Bare `/backup` lists the three. Desktop runs `/backup export [profile]` and `/backup import` with its own file dialogs; there, bare `/backup` or `/backup snapshot` shows those two forms. |
| `/backup snapshot [create\|restore <id>\|prune]` | **CLI only.** Create or restore state snapshots of Hermes config/state. `create [label]` saves a snapshot, `restore <id>` reverts to it, `prune [N]` removes old snapshots, or list all with no args. In classic `hermes chat`, restore closes the local readers and drains the local gateway before restoring offline, then reconnects with the restored history (or creates a new session if the snapshot predates it). A multiplexed secondary agent is stopped and re-served without restarting the other agents; restoring the launch agent drains the whole gateway. Database restoration retains its exclusive-maintenance gate and SQLite backup safety checks: a holder that cannot be stopped still prevents restoration. |
| `/stop` | Interrupt the running turn, then end this session's running background processes and its background subagents. Messaging `/stop` does the same for that chat's session: see [Messaging slash commands](#messaging-slash-commands). |
| `/pause [reason \| off]` | Global emergency stop, the in-session form of [`hermes pause`](./cli-commands.md): puts new cron, kanban and gateway work (CLI, TUI and Desktop turns included) on hold until `/pause off`. In-flight work finishes normally; slash commands keep working while paused. Same effect and wording as in a messaging chat. |
| `/discard <admission_id>` | Drop a turn the gateway lost in a restart without re-running it, so your next prompts can run. Hermes prints the id when it pauses on a lost turn; the turn is recorded as interrupted. |
| `/queue <prompt>` (alias: `/q`) | Queue a prompt for the next turn (doesn't interrupt the current agent response). In the CLI, `/queue` with no arguments lists the pending queue, and `/queue list`, `/queue edit N <new prompt>`, `/queue rm N`, `/queue move A B`, and `/queue clear` inspect and manage queued prompts before they are sent. Prompts that begin with a management word can be force-queued with `/queue add <prompt>`. On the gateway's session, prompts queued mid-run live in the gateway's shared queue for the session: `list`/`rm`/`edit`/`clear` act on every prompt queued there (other windows' too), and `move` is refused for prompts the gateway holds, because it runs them in order. |
| `/steer <prompt>` | Inject a mid-run note that arrives at the agent **after the next tool call** — no interrupt, no new user turn. The text is appended to the last tool result's content once the current tool completes, giving the agent new context without breaking the current tool-calling loop. Use this to nudge direction mid-task (e.g. "focus on the auth module" while the agent is running tests). |
| `/goal <text>` | Set a standing goal Hermes works toward across turns — our take on the Ralph loop. After each turn an auxiliary judge model decides whether the goal is done; if not, Hermes auto-continues. Subcommands: `/goal status`, `/goal show` (print the completion contract), `/goal pause`, `/goal resume [N]` / `/goal continue [N]` (start a fresh round of N turns after a pause; bare form reuses the goal's own budget), `/goal clear`; `/goal draft <text>` drafts a completion contract and sets it; extra criteria: `/goal add <criterion>`, `/goal subgoals` (list), `/goal remove <N>`, `/goal remove all`; `/goal gate add <cmd>` adds a quality gate that must pass first; `/goal wait <pid>` parks the loop until a background process exits and `/goal unwait` resumes it. Use `/goal -- <text>` for goal text that starts with a control word. Budget defaults to 250 turns (`goals.max_turns`); any real user message preempts the continuation loop, and state survives `/resume`. See [Persistent Goals](../user-guide/features/goals.md) for the full walkthrough. |
| `/loop [interval] <prompt> [--times N] [--forever] [--later] [--until <condition>]` | Re-run a prompt (or another slash command) on a recurring interval in **this session** — fixed cadence (`/loop 5m check the deploy`; `1.5h`, `10min`, `2hours`, `1d` spellings work too) or self-paced when no interval is given. `--times N` caps the run count (default cap: 100 runs, `loops.max_ticks`); `--forever` removes the cap; `--later` holds the first run one interval instead of firing now; `--until <condition>` lets an auxiliary judge stop the loop when the condition is met. `/loop 10m <prompt> --later --forever` is the old `/heartbeat every 10m <prompt>`. Subcommands: `/loop status`, `/loop pause`, `/loop resume`, `/loop stop` (or `off`). See [Loops](../user-guide/features/loops.md). |
| `/refine [focus]` | Run the background memory/skill self-improvement review **now** instead of waiting for the automatic post-turn trigger. Optional focus text steers the review (e.g. `/refine save the deploy workflow as a skill`). Runs in a background fork against a conversation snapshot — the live session and prompt cache are untouched; results are reported when done. |
| `/review [instructions]` | Spawn an independent, full-privilege reviewer subagent to review the work just discussed — a PR, code, docs, any artifact referenced in the last 10 chat messages. It investigates in the background (opens the PR, reads the diff, runs code) and its full review re-enters this session as a background-subagent completion the primary agent can act on. Pin a dedicated review model via `auxiliary.review` in config.yaml (defaults to your main model). See [Subagent Delegation](../user-guide/features/delegation.md#the-review-command). |
| `/moa <prompt>` | Run a single prompt through the default [Mixture of Agents](../user-guide/features/mixture-of-agents.md) preset, then restore your current model. One-shot — does not change your session model. |
| `/resume [name\|id\|number]` | The one way back into an earlier conversation. Bare `/resume` lists recent sessions (classic CLI: a numbered table, then type a number; TUI: the session switcher overlay); `/resume <name, id or number>` switches to it. In the TUI, `/resume new` starts another live session immediately. In the classic CLI this is refused while a turn is running — the CLI shares one agent across sessions, so switching mid-turn would file the rest of the running turn under the other session. |
| `/redraw` | Force a full UI repaint (recovers from terminal drift after tmux resize, mouse selection artifacts, etc.) |
| `/status` | Show session info — model, provider, agent, session ID, working directory, title, created/updated timestamps, token totals, agent-running state — followed by a local **Session recap** block (recent user/assistant turn counts, tool result count, top tools used, last few files touched, the latest user prompt, and the latest assistant reply). The recap is computed locally from the in-memory conversation; no LLM call, no prompt-cache impact. When the Docker egress proxy is enabled or set up, its status block follows — enabled/configured/running state, credential source, token mappings, uncovered providers, and the next remediation step. |
| `/context [all]` (alias: `/ctx`) | Visual context-window breakdown. On the CLI/TUI: a 5×20 glyph block grid (each cell ≈ 1% of the model window) plus an estimated per-category table — system prompt, tool definitions, rules, skills index, MCP, subagents, memory, conversation — versus free space. On messaging platforms: a usage gauge with auto-compression threshold/headroom, compression stats, cumulative throughput, and the same category table in plain text. On the CLI, messaging platforms, and TUI/Desktop sessions on a compute host, the output ends with a per-file **Context files** listing (.hermes.md, AGENTS.md chain, CLAUDE.md, .cursorrules + .cursor/rules/*.mdc, SOUL.md) showing each file's token estimate and whether it was loaded, truncated over `context_file_max_chars`, shadowed by a higher-priority context type, blocked by the injection scan, empty/unreadable, skipped because it resolves outside the project (or to a protected file), or suppressed by the install-tree guard — the answer to "why is my CLAUDE.md ignored?". `/context all` appends per-skill and per-toolset cost listings (index cost vs SKILL.md load cost; schema tokens per toolset). Read-only and computed locally — no LLM call, no prompt-cache impact. |
| `/agents` (alias: `/tasks`) | Show active agents and running tasks across the current session. |
| `/bg <prompt>` | Run a prompt in a separate background session. The agent processes your prompt independently — your current session stays free for other work. Results appear as a panel when the task finishes. See [CLI Background Sessions](../user-guide/cli.mdx#background-sessions). |
| `/btw <question>` | Ask a quick side question **about the current conversation** without interrupting it. A one-shot auxiliary LLM call answers from a read-only snapshot of the transcript — the live session's history and prompt cache are untouched, and the current turn keeps running. For independent work with a fresh context, use `/bg`. |
| `/branch [--here] [name]` (alias: `/fork`) | Branch the current session into an independent copy (explore a different path). On Discord, Telegram, Slack and Matrix the branch opens in a **new sibling thread** and the current chat stays on the original session; `--here` switches the current chat onto the branch instead (the pre-#66023 behaviour). The CLI and platforms without threads always branch in place. Classic CLI: refused mid-turn like `/handoff` — wait for the current response to finish, then retry. |
| `/worktree [new [--anyway] [name]\|list\|prune [--dry-run]]` | **CLI only.** Inspect, create, or prune isolated git worktrees mid-session (inspired by Copilot CLI's `/worktree new`). Bare `/worktree` shows the active worktree; `/worktree list` lists the repo's worktrees; `/worktree prune` removes safe (clean, merged) trees and fully merged local branches, never the tree this session is using, and `--dry-run` previews what it would remove; `/worktree new [name]` creates a worktree under `.worktrees/` (branched from the freshly-fetched remote tip, honoring `worktree_sync`) and retargets the session's terminal and file tools into it. On a nearly full disk it refuses (see `worktree_min_free_gb`); `--anyway` creates the tree regardless. Named trees use your name (`hermes/<name>` branch); unnamed ones get a random `hermes-<id>`. On exit a dirty or unpushed tree triggers the keep / archive / remove question — same lifecycle as `hermes -w`. See [Git Worktrees](../user-guide/git-worktrees.md). |
| `/handoff <platform>` | **CLI only.** Hand the current session off to a messaging platform (Telegram, Discord, Slack, WhatsApp, Signal, Matrix). The gateway picks it up immediately, creates a fresh thread on platforms that support threads (Telegram topics, Discord text-channel threads, Slack and Matrix message-anchored threads), re-binds the destination to your CLI session_id so the full role-aware transcript replays, and forges a synthetic user turn so the agent confirms it's working in the new place. Your CLI exits cleanly on success with a `/resume` hint; resume locally any time with `/resume <title>`. Refused mid-turn. Requires the gateway to be running and a home channel configured for the target platform (`/sethome` from the destination chat). See [Cross-Platform Handoff](../user-guide/sessions.mdx#cross-platform-handoff). |
| `/journey [list\|delete <id>\|edit <id>]` (aliases: `/learning`, `/memory-graph`) | Open the learning journey timeline of learned skills + memories. Works in the classic CLI, as a TUI overlay, and in the desktop app (Star Map panel). Not available on messaging platforms. See [Learning Journey](../user-guide/features/memory.md#learning-journey-journey). |

### Configuration

| Command | Description |
|---------|-------------|
| `/config` | Show current configuration |
| `/model [model-name]` | Show or change the current model. Supports: `/model claude-sonnet-4`, `/model provider:model` (switch providers), `/model custom:model` (custom endpoint), `/model custom:name:model` (named custom provider), `/model custom` (auto-detect from endpoint), OpenRouter account presets (`/model @preset/<slug>` or `/model <model>@preset/<slug>` — presets are account-scoped, so they skip the public model-listing check), and user-defined aliases (`/model fav`, `/model grok` — see [Custom model aliases](#custom-model-aliases)). Flags: `--global` persists the change to config.yaml; `--session` forces session-only; `--once` applies to the next turn only; `--refresh` re-fetches the provider's model list; `--provider <name>` switches backend (session-only unless `--global`); `--reasoning <level>` sets the reasoning effort (`none`, `minimal` … `ultra`) in the same step and with the same scope as the pick; `/model --runtime [auto\|codex_app_server\|on\|off]` toggles the optional [Codex app-server runtime](../user-guide/features/codex-app-server-runtime) for OpenAI/Codex models and named custom providers that are also defined in `~/.codex/config.toml`: `auto` (default) uses Hermes' standard chat completions; `codex_app_server` hands eligible turns to a `codex app-server` subprocess for native shell, apply_patch, ChatGPT subscription auth, and migrated Codex plugins. Effective on next session. `/model reset` (no flags) drops this session's pick and goes back to `config.yaml`'s model without losing the conversation. A plain `/model <name>` is session-only unless `model.persist_switch_by_default: true` is set — except when no `model.default`/`model.provider` is configured yet, in which case the first pick persists so the agent gets a real default. The same rule governs the desktop composer picker. **Interactive picker:** running `/model` with no arguments opens the provider→model picker; on the model list you can **type to fuzzy-filter** the models (e.g. type `grok` to narrow to matching models), Backspace to trim the filter, Esc to clear it (or close the picker). Selection always resolves to one concrete model — the filter only narrows the list, it never guesses. After the model, a third step offers the reasoning effort for that model (or **Keep current effort**); it is skipped when the catalog says the route has no reasoning control. **Note:** `/model` can only switch between already-configured providers. To add a new provider, exit the session and run `hermes model` from your terminal. **Cost note:** switching models mid-conversation resets the prompt cache — the cache key includes the model, so your next turn re-reads the entire conversation at full input price instead of the ~75%-discounted cached rate. Expected and unavoidable, but worth knowing on long sessions. |
| `/personality` | Set a predefined personality. `/personality none` (or `default` / `neutral`) clears the overlay and returns to base behavior. |
| `/verbose [off\|new\|all\|verbose]` | The one "how much detail do I see" command. Bare `/verbose` cycles tool progress display: off → new → all → verbose; a mode word sets it. `/verbose focus [on\|off\|status]` toggles **focus view** — a display-only reduced-output mode showing just your prompt and the final response: turning it on snaps tool progress to `off` and remembers your previous mode, and `/verbose focus off` restores it. Each turn ends with a dim recovery line (`⋯ 7 tool lines hidden · /verbose focus off to show`) and a persistent `◉ focus` badge sits in the status bar. Nothing is sent differently to the model — detail is hidden, never discarded. In the TUI, `/verbose details [...]` and `/verbose density [...]` set the details and density modes. Can be [enabled for messaging](#notes) via config. |
| `/fast [normal\|fast\|auto\|cold\|ultrafast\|status] [--global]` | Fast mode — OpenAI Priority Processing / Anthropic Fast Mode. `fast` = every request; `auto` = only requests in the first `agent.fast_auto_seconds` (default 60s) of each turn; `cold` = that same window on the first turn of a session only; `ultrafast` (shorthand `ultra`) = OpenAI Ultrafast, offered only on supported OpenAI models. Default `normal` (off). Changes apply to the session; add `--global` to save to `config.yaml`. See [Fast mode](../user-guide/configuration.mdx#fast-mode). |
| `/reasoning [level\|show\|hide\|full\|clamp] [--global]` | Manage reasoning effort and display. Levels include `none` / `minimal` / `low` / `medium` / `high` / `xhigh` / `max` / `ultra`. `show` / `hide` (or `on` / `off`) toggle reasoning display; `full` and `clamp` adjust how reasoning is shown. `--global` persists effort to config. |
| `/skin` | Show or change the display skin/theme |
| `/backup export [profile] [-o out.tar.gz]` | **CLI only.** Pack an agent into a shareable `.tar.gz` — skills, memory, persona, crons, plugins, settings, and (from the desktop) themes and layout. Credentials (`auth.json`, `.env`) are stripped. By default the active agent is exported to `profile-exports/<name>-<timestamp>.tar.gz` under the default Hermes home. See [profile export](./profile-commands.md) for fallback paths. Same archive as `hermes profile export`; for a versioned, updatable share use an [agent distribution](../user-guide/profile-distributions.md) instead. |
| `/backup import <archive.tar.gz> [--name <name>]` | **CLI only.** Install an agent archive as a new agent, inferring the name from the archive unless `--name` is given. Refuses to overwrite an existing agent and cannot import as `default`. Creates a shell wrapper when the name is free. See [Export and import an agent file](../user-guide/profile-distributions.md#export-and-import-a-profile-file). |
| `/statusbar` (alias: `/sb`) | Toggle the context/model status bar on or off. `/statusbar battery [on\|off\|status]` toggles a color-coded battery read-out as the first status-bar element (off by default; no-op without a battery). `/statusbar indicator [kaomoji\|emoji\|unicode\|ascii]` (CLI-only) picks the TUI busy-indicator style. |
| `/voice [on\|off\|tts\|status]` | Toggle CLI voice mode and spoken playback. Recording uses `voice.record_key` (default: `Ctrl+B`). |
| `/yolo` | Toggle YOLO mode — skip all dangerous command approval prompts. |
| `/approvals [manual\|smart\|off]` | Show or set the persistent dangerous-command approval mode. |
| `/footer [on\|off\|status]` | Toggle the gateway runtime-metadata footer on final replies (shows model, context %, and cwd). |
| `/busy [queue\|steer\|interrupt\|status]` | Control what happens when you message while Hermes is working — queue the new message, steer mid-turn, or interrupt immediately. Works in the CLI and messaging gateway. |
| `/policy [status\|enable\|disable\|pause\|resume\|group\|prompt\|field\|check] server=<id> …` | Manage the access groups of a server (`gateway.access_groups`) with a bot owner's rights; `platform=<name>` for a platform other than Discord. See [`/policy`](#policy-access-groups). |
| `/autoprune [on\|off\|later\|status]` | Decide automatic pruning of old ended sessions (off by default). Hermes asks once when the disk holding `state.db` runs low; `on`/`off` save `sessions.auto_prune` and end the question, `later` reminds you in a week. Works in the CLI, TUI, Desktop and messaging gateway (on Slack: `/hermes autoprune`). |
| `/timestamps [on\|off\|status]` | CLI-only: toggle `[HH:MM]` timestamps on messages and in `/history`. |
| `/wake [on\|off\|status]` | CLI-only: toggle the "Hey Hermes" wake word listener. |

### Tools & Skills

| Command | Description |
|---------|-------------|
| `/tools [list\|disable\|enable] [name...]` | Manage tools: list available tools, or disable/enable specific tools for the current session. Disabling a tool removes it from the agent's toolset and triggers a session reset. |
| `/mcp` | CLI-only. Open the interactive MCP server picker to inspect configured and plugin MCP servers, toggle individual tools live (zero reconnects), reconnect, enable/disable, or authenticate/deauthenticate OAuth servers. |
| `/toolsets` | List available toolsets |
| `/browser [connect\|disconnect\|status]` | Manage a local Chromium-family CDP connection. `connect` attaches browser tools to a running Chrome, Brave, Chromium, or Edge instance (default: `http://127.0.0.1:9222`). `disconnect` detaches. `status` shows current connection. Auto-launches a supported Chromium-family browser if no debugger is detected. |
| `/skills` | Search, install, inspect, or manage skills from online registries. Also the review surface for the skill write-approval gate: `/skills pending`, `/skills diff <id>`, `/skills approve <id>`, `/skills reject <id>`, `/skills approval on\|off`. See [Gating agent skill writes](../user-guide/features/skills.md#gating-agent-skill-writes-skillswrite_approval). |
| `/memory [pending\|approve\|reject\|approval] [id\|all\|on\|off]` | Review pending memory writes staged by the write-approval gate (`memory.write_approval`): `/memory approve <id\|all>`, `/memory reject <id\|all>`, and toggle the gate with `/memory approval on\|off`. See [Controlling memory writes](../user-guide/features/memory.md#controlling-memory-writes-write_approval). |
| `/bundles` | List configured skill bundles — `/<name>` slash aliases that preload several skills at once. Configure under `bundles:` in `~/.hermes/config.yaml`. See [Skill Bundles](../user-guide/features/skills.md#skill-bundles). |
| `/learn <what to learn from>` | Distill a reusable skill from anything you describe — a directory, a URL, the workflow you just walked the agent through, or pasted notes. Open-ended: the agent gathers the sources with its own tools and authors a `SKILL.md` following the house authoring standards. Works in the CLI, the messaging gateway, the TUI, and the dashboard Skills page. |
| `/plan [task]` | Write a markdown implementation plan to `.hermes/plans/` in the active workspace — planning only, no execution. Empty argument infers the task from the conversation. (Formerly the bundled `plan` skill; now built-in so it survives the Telegram/Discord command-menu caps.) |
| `/init [notes]` | Generate or update `AGENTS.md` project instructions from a repo scan (port of Codex `/init`). The agent inspects manifests, layout, and toolchain configs with its read-only tools, then writes a concise `AGENTS.md` — or, if one exists, merge-updates it preserving your content. Optional notes steer the emphasis. Works in the CLI, the messaging gateway, and the TUI. |
| `/cron` | Manage scheduled tasks (list, add/create, edit, pause, resume, run, remove) |
| `/suggestions [accept\|dismiss N\|catalog\|clear]` (alias: `/suggest`) | Review suggested automations. Use `/suggestions` to list pending suggestions, `/suggestions accept <id>` to create the proposed automation, `/suggestions dismiss <id>` to reject one, `/suggestions catalog` to add curated starter automations, and `/suggestions clear` to clear resolved suggestion records. Accepted jobs preserve the current surface as the delivery origin. |
| `/blueprint [name] [slot=value ...]` (alias: `/bp`) | Set up an automation from a blueprint template. Bare `/blueprint` lists the catalog; `/blueprint <name>` starts a guided slot-filling flow on the next agent turn; `/blueprint <name> slot=value ...` creates the job directly. |
| `/curator` | Background skill maintenance — `status`, `run`, `pin`, `archive`. See [Curator](../user-guide/features/curator.md). |
| `/kanban <action>` | Drive the multi-agent, multi-project collaboration board without leaving chat. Full `hermes kanban` surface is available: `/kanban list`, `/kanban show t_abc`, `/kanban create "title" --assignee X`, `/kanban comment t_abc "text"`, `/kanban unblock t_abc`, `/kanban dispatch`, etc. Multi-board support included: `/kanban boards list`, `/kanban boards create <slug>`, `/kanban boards switch <slug>`, `/kanban --board <slug> <action>`. See [Kanban slash command](../user-guide/features/kanban.md#kanban-slash-command). |
| `/connectors` | TUI-only. Open the connector accounts list: one row per account, `app · name · status`. Keys: ↑/↓ select, `r` rename (inline input; Enter saves, Esc cancels), `a` add another account (pick the app, enter a name, then open the link), `c` reconnect the selected account (offered only when it needs repair: failed, expired, revoked or inactive), `x` remove (asks to confirm), Tab show or hide retired accounts, Esc or `q` close. See [Multiple connector accounts](../user-guide/features/tool-gateway.mdx#multiple-connector-accounts). |
| `/reload [mcp\|skills]` | Bare `/reload` reloads `.env` variables into the running session (picks up new API keys without restarting). `/reload mcp` reloads MCP servers from config.yaml and re-probes tool availability (credentials/daemons that appeared mid-session); it asks first (Approve Once / Always Approve / Cancel), because it invalidates the prompt cache. `/reload skills` re-scans `~/.hermes/skills/` for newly installed or removed skills. |
| `/plugins [update\|auto-update [on\|off]]` | List installed plugins and their status; `update` updates every plugin that has an update, `auto-update` shows or sets unattended plugin updates |
| `/pet [toggle\|list\|scale <n>\|hatch <description>\|<slug>]` | Toggle or adopt a [petdex](../user-guide/features/pets.md) mascot. `/pet` toggles the pane, `/pet list` shows installed pets, `/pet <slug>` adopts a specific one, `/pet scale <n>` resizes the pet on every surface (saved as `display.pet.scale`), `/pet hatch <description>` generates a brand-new petdex pet from a text description, using the configured image backend (OpenRouter / Nous Portal). |

### Info

| Command | Description |
|---------|-------------|
| `/help` | Show available commands, grouped by category. Core commands are shown by default with skill commands collapsed to a one-line count; `/help skills` lists all skill commands, and `/help <text>` filters commands (and matching skills) by substring. |
| `/palette` | Open the fuzzy command palette (also **Ctrl+P**) — type to filter all commands + skills, ↑/↓ to move, Enter to insert the selected command into the composer (never auto-runs), Esc to cancel. Matching is ranked by command name first, so a short query stays precise. |
| `/version` | Show Hermes Agent version, build, and environment info. |
| `/whoami` | Show your slash command access level (admin / user). |
| `/usage [reset [--force]]` | Show token usage, cost breakdown, session duration, and — when available from the active provider — an **Account limits** section with remaining quota / credits / plan usage pulled live from the provider's API. On `openai-codex`, `/usage reset` redeems a banked ChatGPT usage-limit reset; Hermes refuses while your limits aren't exhausted unless you add `--force`. |
| `/billing [topup\|upgrade]` | Your Nous balance and plan. `/billing topup` shows your balance and manages billing on the portal; `/billing upgrade` views your plan and changes it in the browser. |
| `/login` | Sign in with a Nous account. Runs off-turn: the consent link and code arrive in the session, and the sign-in settles when you approve it in the browser. |
| `/insights` | Show usage insights and analytics (last 30 days) |
| `/update` | Update Hermes Agent to the latest version. |
| `/platforms [list\|pause <name>\|resume <name>]` | Bare `/platforms` (or `list`) shows messaging platform status on every surface. In a chat, `pause <name>` stops the reconnect watcher of an adapter that is already failing and `resume <name>` re-queues it; neither acts on a connected adapter. In the CLI and TUI, `pause`/`resume` point you to a messaging chat. |
| `/paste` | Attach a clipboard image |
| `/copy [number]` | Copy the last assistant response to clipboard (or the Nth-from-last with a number). CLI-only. |
| `/image <path>` | Attach a local image file for your next prompt. |
| `/debug [upload\|nous upload\|local]` | Debug report. Bare `/debug` shows the privacy notice and uploads nothing; `/debug upload` uploads to a public paste and returns shareable links, `/debug nous upload` uploads to Nous-internal storage (classic CLI only: messaging, the TUI and the desktop app refuse it and point to `hermes debug share --nous` or Desktop's Send diagnostics), `/debug local` prints the report without uploading. Also available in messaging. |
| `/update` | Update Hermes Agent to the latest version. |
| `/profile` | Show active agent name and home directory |

### Exit

| Command | Description |
|---------|-------------|
| `/quit` | Exit the CLI (also: `/exit`). |

### Dynamic CLI slash commands

| Command | Description |
|---------|-------------|
| `/<skill-name>` | Load any installed skill as an on-demand command. Example: `/youtube-content`, `/github`, `/pdf`. |
| `/skills ...` | Search, browse, inspect, install, audit, publish, and configure skills from registries and the official optional-skills catalog. |

### Quick Commands

User-defined quick commands map a short slash command to either a shell command or another slash command. Configure them in `~/.hermes/config.yaml`:

```yaml
quick_commands:
  status:
    type: exec
    command: systemctl status hermes-agent
  deploy:
    type: exec
    command: scripts/deploy.sh
  inbox:
    type: alias
    target: /gmail unread
```

Then type `/status`, `/deploy`, or `/inbox` in the CLI or a messaging platform. Quick commands are resolved at dispatch time and may not appear in every built-in autocomplete/help table.

String-only prompt shortcuts are not supported as quick commands. Put longer reusable prompts in a skill, or use `type: alias` to point at an existing slash command.

### Custom model aliases

Define your own short names for models you use often, then reach them with `/model <alias>` in a running session, `hermes chat --model <alias>` at startup, or any messaging platform. Aliases work identically in these paths, on session-only (default) and `--global` switches.

Two config formats are supported:

**Full form** — pin an exact model, provider, and optionally a base URL. Put this in `~/.hermes/config.yaml`:

```yaml
model_aliases:
  fav:
    model: claude-sonnet-4.6
    provider: anthropic
  grok:
    model: grok-4
    provider: x-ai
  ollama-qwen:
    model: qwen3-coder:30b
    provider: custom
    base_url: http://localhost:11434/v1
  theta:
    model: theta-1
    provider: custom
    base_url: https://theta.example.com/v1
    key_env: THETA_API_KEY        # or: api_key: "${THETA_API_KEY}"
```

An alias with its own `base_url` can carry that endpoint's credential via
`api_key` (a literal, or a `"${VAR}"` reference) or `key_env` (an environment
variable name); `api_key` wins if both are set. With neither set, the key is
resolved from the alias **host**
and never inherited from the provider that was active before the switch.

**Short form** — `provider/model` in one string. Set from the shell without editing YAML:

```bash
hermes config set model.aliases.fav anthropic/claude-opus-4.6
hermes config set model.aliases.grok x-ai/grok-4
```

Then in chat:

```
/model fav            # session-only
/model grok --global  # also persists current-model change to config.yaml
```

User aliases take precedence over built-in short names, so naming an alias `sonnet`, `kimi`, `opus`, etc. will shadow the built-in. Alias names are case-insensitive.

### Alias Resolution

Commands support prefix matching: typing `/h` resolves to `/help`, `/mod` resolves to `/model`. When a prefix is ambiguous (matches multiple commands), the first match in registry order wins. Full command names and registered aliases always take priority over prefix matches.

## Messaging slash commands

> **Slack thread commands (`!` prefix):**
> Slack itself blocks native slash commands inside message threads ("/queue is not supported in threads. Sorry!") and never delivers them to Hermes. Inside a Slack thread, use the `!` prefix instead — `!stop`, `!new`, `!status` — and the gateway dispatches it exactly like the slash form. `@Hermes !stop` and `@Hermes /stop` work in threads too. Only the first token is checked against the known command list, so messages like `!nice work` pass through to the agent unchanged. See [Using commands inside threads](../user-guide/messaging/slack.md#using-commands-inside-threads-the-cmd-prefix) for details.

The messaging gateway supports the following built-in commands inside Telegram, Discord, Slack, WhatsApp, Signal, Email, Home Assistant, and Teams chats:

| Command | Description |
|---------|-------------|
| `/start` | Platform-protocol command. Many chat platforms (Telegram, Discord, …) send `/start` automatically the first time a user opens a bot conversation. Hermes acknowledges the ping silently — no agent reply, no session burn — so first-contact handshakes don't waste a turn. You can also send it explicitly to confirm the gateway is reachable. |
| `/new [name]` (alias: `/reset`) | Start a new session (fresh session ID + history). Optional `[name]` sets the initial session title. Append `now`, `--yes`, or `-y` to skip the confirmation modal — e.g. `/reset now`, `/new --yes my-experiment`. |
| `/status` | Show session info, followed by a local **Session recap** block (recent turn counts, top tools used, files touched, latest prompt + reply). When the Docker egress proxy is enabled or set up, its status block follows. |
| `/stop` | Interrupt the running agent and its background subagents, and kill every background process this chat's session started, earlier turns included (also when no turn is running). Other chats' and other agents' processes keep running. |
| `/discard` | Drop a turn Hermes lost in a restart so this chat's queued messages run again. The lost turn is not re-run (only you know whether to send it again); it is recorded as interrupted. Hermes offers this when it pauses a conversation on a lost turn. On Slack use `/hermes discard`. |
| `/pause [reason \| off]` | Global emergency stop, the in-chat form of [`hermes pause`](./cli-commands.md): puts new cron, kanban and gateway work on hold until `/pause off`. In-flight work finishes normally, and slash commands keep working while paused, so a messaging-only operator can always lift it. |
| `/model [provider:model]` | Show or change the model. Supports provider switches (`/model zai:glm-5`), custom endpoints (`/model custom:model`), named custom providers (`/model custom:local:qwen`), auto-detect (`/model custom`), OpenRouter account presets (`/model @preset/<slug>` — account-scoped, skips the public model-listing check), and user-defined aliases (`/model fav`, `/model grok` — see [Custom model aliases](#custom-model-aliases)). `/model reset` clears this chat's session override (memory, the persisted copy, and any pending `--once` restore) so `channel_overrides` / config.yaml decide the model again, keeping the conversation. Use `--global` to persist the change to config.yaml; a successful `--global` pick (typed or picker) also drops this chat's session-only override, so config.yaml alone decides the model after a gateway restart (a chat with a `channel_overrides` model keeps the override, since the channel setting would otherwise outrank config.yaml; the CLI/TUI deliberately keep their per-session pin so resume restores the model that chat used). **Note:** `/model` can only switch between already-configured providers. To add a new provider or set up API keys, use `hermes model` from your terminal (outside the chat session). **Cost note:** a mid-session model switch resets the prompt cache (the cache key includes the model), so the next message re-reads the whole conversation at full input price. `/model --runtime [auto\|codex_app_server\|on\|off]` toggles the optional [Codex app-server runtime](../user-guide/features/codex-app-server-runtime): it persists to `model.openai_runtime` in config.yaml and evicts the cached agent so the next message picks up the new runtime (effective on next session). |
| `/personality [name]` | Set a personality overlay for the session. `/personality none` (or `default` / `neutral`) clears it. |
| `/fast [normal\|fast\|auto\|cold\|ultrafast\|status] [--global]` | Fast mode — OpenAI Priority Processing / Anthropic Fast Mode. `auto`/`cold` open a bounded fast window per turn / per session; `ultrafast` (`ultra`) uses OpenAI Ultrafast on supported models. `--global` saves the mode to `config.yaml`. |
| `/retry` | Retry the last message. |
| `/undo` | Remove the last exchange. |
| `/sethome` | Mark the current chat as the platform home channel for deliveries. |
| `/compress [here [N] \| focus topic \| --preview]` | Manually compress conversation context. `/compress here [N]` keeps the most recent N exchanges (default 2) verbatim and summarizes the rest. A focus topic narrows what a full summary preserves. `--preview` (or `--dry-run`) shows what would happen without compressing. |
| `/topic [off\|help\|session-id]` | **Telegram DM only.** Manage user-managed multi-session topic mode. `/topic` enables it or shows status; `/topic off` disables it and clears bindings; `/topic help` shows usage; `/topic <session-id>` inside a topic restores a previous session. See [Multi-session DM mode](../user-guide/messaging/telegram.md#multi-session-dm-mode-topic). |
| `/save <json\|md\|html> [filename] [redact]` | Export the current session as JSON, Markdown, or HTML and send the file into the chat as a document. Bare `/save` shows usage; `redact` scrubs secrets first. |
| `/title [name]` | Set or show the session title. |
| `/resume [all] [full] [search <query> \| <number\|name\|id>]` | Bare `/resume` lists this chat's named sessions ranked by most recent activity, the active one marked `(current)`; `/resume <number>` resumes that row (with the same `all`/`full` words), `/resume <name or id>` resumes it directly. `full` includes unnamed sessions, `search <query>` (alias `find`) filters by title/id match, `all` lists across origins (admin only — non-admins get a notice and the chat-scoped list). |
| `/usage [reset [--force]]` | Show token usage, estimated cost breakdown (input/output), context window state, session duration, and — when available from the active provider — an **Account limits** section with remaining quota / credits pulled live from the provider's API. On `openai-codex`, `/usage reset` redeems a banked usage-limit reset (`--force` redeems even while limits remain). |
| `/billing [topup\|upgrade]` | Your Nous balance; `/billing topup` is the same view, `/billing upgrade` links the plan page on the portal (Slack: `/hermes billing`). |
| `/login` | Sign in with a Nous account. **Paired direct messages only** — in a group, channel, or broadcast-shaped platform Hermes refuses. On Slack use `/hermes login`. |
| `/whoami` | Show your slash command access level (admin / user). |
| `/insights [days]` | Show usage analytics. |
| `/reasoning [level\|show\|hide\|full\|clamp] [--global]` | Change reasoning effort (levels up to `max` / `ultra`) or toggle reasoning display (`full` / `clamp` included). `--global` persists to config. |
| `/voice [on\|off\|tts\|join\|channel\|leave\|status]` | Control spoken replies in chat. `join`/`channel`/`leave` manage Discord voice-channel mode. |
| `/rollback [number]` | List or restore filesystem checkpoints. |
| `/diff [staged\|all\|session] [--stat]` | Show git changes in the working directory (fenced and truncated to platform message limits). `session` shows the cumulative diff of everything Hermes changed; `--stat` shows just the summary. |
| `/bg <prompt>` | Run a prompt in a separate background session. Results are delivered back to the same chat when the task finishes. See [Messaging Background Sessions](../user-guide/messaging/index.md#background-sessions). |
| `/btw <question>` | Ask a side question about the current conversation without interrupting it. Answered from a transcript snapshot; the answer is sent to the chat when ready. |
| `/queue [<prompt>\|list\|edit N <prompt>\|rm N\|move A B\|clear]` (alias: `/q`) | Queue a prompt for the next turn without interrupting the current one. `list`, `edit N`, `rm N`, and `clear` manage prompts already queued; `move` is refused for prompts the gateway holds, because it runs them in order. |
| `/steer <prompt>` | Inject a message after the next tool call without interrupting — the model picks it up on its next iteration rather than as a new turn. |
| `/goal <text>` | Set a standing goal Hermes works toward across turns — our take on the Ralph loop. A judge model checks after each turn; if not done, Hermes auto-continues until it is, you pause/clear it, or the turn budget (default 250) is hit. Subcommands: `/goal status`, `/goal show`, `/goal pause`, `/goal resume [N]` / `/goal continue [N]` (fresh round of N turns; bare form reuses the goal's budget), `/goal clear`, `/goal draft <text>`, `/goal add <criterion>`, `/goal subgoals`, `/goal remove <N\|all>`, `/goal gate add <cmd>` (requires a configured gateway admin), `/goal wait <pid>`, `/goal unwait`. Safe to run mid-agent for status/pause/clear; setting a new goal requires `/stop` first. See [Persistent Goals](../user-guide/features/goals.md). |
| `/loop [interval] <prompt> [--times N] [--forever] [--later] [--until <condition>]` | Re-run a prompt on a recurring interval in this session (`--forever`: no run cap; `--later`: first run after one interval). Subcommands: `status`, `pause`, `resume`, `stop` (or `off`). See [Loops](../user-guide/features/loops.md). |
| `/refine [focus]` | Run the memory/skill self-improvement review now, optionally with focus instructions. Works on a chat left idle (no message needed first): it reviews the stored conversation and posts the result in the same chat. On Slack use `/hermes refine …`. |
| `/review [instructions]` | Spawn an independent reviewer subagent for the work just discussed (PR, code, docs); its review re-enters this chat when done. On Slack use `/hermes review …`. |
| `/moa <prompt>` | Run one prompt through the default [Mixture of Agents](../user-guide/features/mixture-of-agents.md) preset, then restore the session model. |
| `/branch [--here] [name]` (alias: `/fork`) | Branch the current session. Thread-capable platforms (Discord, Telegram, Slack, Matrix) open the branch in a new sibling thread and keep this chat on the original; `--here` switches this chat onto the branch. |
| `/agents` (alias: `/tasks`) | Show active agents and running tasks. |
| `/context [all]` (alias: `/ctx`) | Context-window usage gauge and category breakdown (messaging-friendly text form). `/context all` adds per-skill / per-toolset cost detail. A prompt-cache line says until when the cached prompt stays warm (with how sure Hermes is: proven, declared or assumed), how long ago it expired, or that it is unknown. |
| `/init [notes]` | Generate or update `AGENTS.md` from a repo scan. |
| `/learn <what to learn from>` | Distill a reusable skill from anything you describe. |
| `/plan [task]` | Write a markdown implementation plan to `.hermes/plans/`; no execution. |
| `/bundles` | List configured skill bundles (`/<name>` aliases that preload several skills). |
| `/reload skills` | Re-scan `~/.hermes/skills/` for newly installed or removed skills. |
| `/footer [on\|off\|status]` | Toggle the runtime-metadata footer on final replies (shows model, context %, and cwd). |
| `/mute [duration]` | Toggle silence for this chat: `/mute` mutes, `/mute` again unmutes. While muted, the gateway drops incoming messages deterministically (no agent turn, no tokens, no reply, no typing indicator or reactions); slash commands still work, including the turns they start (`/queue`, `/goal`). `/mute 30m`, `/mute 2h`, `/mute 1d` mute for that long instead (bare numbers are minutes). Messages count by when they arrived: one sent just before `/mute` still runs, one sent while muted stays dropped. A turn already running finishes (use `/stop` to end it); messages sent meanwhile never reach it, except an answer to a question it is waiting on (a clarify prompt, or a bare `yes`/`no` to a command approval). The mute belongs to this bot in this chat and survives gateway restarts. |
| `/curator [status\|run\|pin\|archive]` | Background skill maintenance controls. |
| `/suggestions [accept\|dismiss N\|catalog\|clear]` | Review suggested automations right in chat. `/suggestions` lists pending suggestions, `catalog` adds curated starter automations, and `clear` prunes resolved suggestion records. Accepted suggestions keep this chat/thread as the job delivery origin. |
| `/blueprint [name] [slot=value ...]` | Browse cron blueprints, start a guided slot-filling conversation, or create a blueprint job directly. Directly created jobs deliver back to the current chat/thread. |
| `/memory [pending\|approve\|reject\|approval] [id\|all\|on\|off]` | Review pending memory writes staged by the write-approval gate (`memory.write_approval`) — approve or reject them right in chat by id or with `all` — and toggle the gate with `/memory approval on\|off`. See [Controlling memory writes](../user-guide/features/memory.md#controlling-memory-writes-write_approval). |
| `/skills [pending\|approve\|reject\|diff\|approval]` | Review pending **skill** writes staged by the write-approval gate (`skills.write_approval`). Shows a one-line gist per staged write; `/skills diff <id>` is truncated for chat — read the full diff on the CLI or in `~/.hermes/pending/skills/<id>.json`. Only appears when the gate is on (or staged writes remain); search/install stay CLI-only. |
| `/kanban <action>` | Drive the multi-agent, multi-project collaboration board from chat — identical argument surface to the CLI. Bypasses the running-agent guard, so `/kanban unblock t_abc`, `/kanban comment t_abc "…"`, `/kanban list --mine`, `/kanban boards switch <slug>`, etc. work mid-turn. `/kanban create …` auto-subscribes the originating chat to the new task's terminal events. See [Kanban slash command](../user-guide/features/kanban.md#kanban-slash-command). |
| `/platforms [list\|pause <name>\|resume <name>]` | Status of every adapter (bare or `list`); `pause <name>` stops retrying an adapter that is already failing, `resume <name>` re-queues a paused one. A connected adapter cannot be paused. |
| `/reload mcp` | Reload MCP servers from config and re-probe tool availability (asks first: it invalidates the prompt cache). Bare `/reload` lists both subcommands. |
| `/verbose [off\|new\|all\|verbose\|log]` | Cycle tool progress display, or set it with a mode word. **Off by default on messaging** — enable with `display.tool_progress_command: true` in `config.yaml`. |
| `/policy [status\|enable\|disable\|pause\|resume\|group\|prompt\|field\|check] …` | Manage the access groups of this server. Offered only while `gateway.access_groups` is set. See [`/policy`](#policy-access-groups). |
| `/yolo` | Toggle YOLO mode — skip all dangerous command approval prompts. Turning it on takes a gateway admin in a DM or per-user session; it is refused in shared chats and threads. |
| `/approve [session\|always]` | Approve and execute a pending dangerous command. `session` approves for this session only; `always` adds to permanent allowlist. |
| `/deny [all] [reason]` | Reject the oldest pending dangerous command; `/deny all` rejects every pending one. An optional one-line reason is relayed back to the agent. |
| `/update` | Update Hermes Agent to the latest version. |
| `/restart` | Gracefully restart the gateway after draining active runs. When the gateway comes back online, it sends a confirmation to the requester's chat/thread. |
| `/debug [upload\|local]` | Bare `/debug` shows the privacy notice and uploads nothing; `/debug local` is refused from a messaging chat, because the report cannot stay on your machine there; `/debug upload` uploads an allowlisted summary (versions, config key names, error counts; no log or message text) to a public paste and returns a shareable link; full logs go only to private storage via `hermes debug share --nous`. |
| `/help [page]` | Show messaging help; `/help <page>` browses all commands and skills page by page |
| `/<skill-name>` | Invoke any installed skill by name. |

## `/policy` (access groups) [#policy-access-groups]

`/policy` manages `gateway.access_groups`, the access groups of a server. The CLI always has it; a
messaging gateway answers it only while `gateway.access_groups` is set, so the first server is set up
in the CLI (`/policy enable server=<id>`). Discord lists the command in its menu after the next
gateway restart; typed as text it works at once.

| Command | Who | Writes |
|---------|-----|--------|
| `/policy [status]` | bot owners, the server's admins | nothing; a direct message or the CLI only (it names ids and field values) |
| `/policy enable` | bot owners | the server, paused, with a group `operators` (admin, unrestricted, the bot's profile): the caller in a chat; in the CLI `users=<id,…>`, else `users_from: [allow_admin_from]` |
| `/policy disable confirm` | bot owners | removes the server's entry: its old allowlists decide again |
| `/policy pause` / `resume` | bot owners, the server's admins | `paused` (paused: admin groups only) |
| `/policy group <name> profile=<p> [users=…] [roles=…] [restricted=…] [admin=…] [position=<n>] [<plugin>.<field>=<value> …]` | bot owners; server admins for restricted groups | adds or changes a group (and its fields, in one write) |
| `/policy group <name> remove` | bot owners; server admins for restricted groups | removes a group |
| `/policy prompt <group> <text>` / `clear` | bot owners; server admins for restricted groups | the group's `prompt`, for every group of the same profile |
| `/policy field <group> <plugin>.<field>=<value> …` / `clear [<plugin>]` | bot owners; server admins without `env_name` fields | several fields in one write, typed by the plugin's schema; `<plugin>.<field>=` unsets one; a direct message or the CLI only |
| `/policy check <profile>` | bot owners; server admins for a profile a restricted group of their server runs in | nothing; runs the baseline check of a restricted profile |

- **Bot owners** are `allow_admin_from` of the root `<platform>:` block in the bot's own profile's
  `config.yaml`, read like the groups (a change applies about a second later; an empty list, a list
  written with a `${VAR}`, and a file that does not parse name nobody; where another block of the
  file also lists `allow_admin_from` for the platform, only ids both list count); the CLI has their
  rights. **Server admins** are users of an `admin: true` group. They manage only their own
  server, and there only the restricted groups listed after every group a bot owner manages; they
  cannot set `restricted=false`, `admin=true`, `users_from`, the bot's profile, `env_name` fields or
  `force=true`. A group's profile they set must be one a restricted group of their server already runs
  in: a profile may serve other servers and audiences, so only a bot owner brings a new one into a
  server. Everyone else is refused.
- In a server channel the command acts on that server; from a direct message or the CLI it names
  `server=<id>`. A server admin who is no bot owner reaches `/policy` in a direct message only where
  the bot admits them there and the direct messages' slash gating lets them run it
  (`user_allowed_commands: [policy]` beside `allow_admin_from`).
- Server admins set every field but `env_name` ones: a plugin whose field selects data (a tenant, a
  scope) must not take a value it did not expect for that server, or declares the field `env_name`.
- Every change is one write of `config.yaml` that keeps its comments. It is validated first, and a
  restricted group's profile must pass the baseline check, or nothing is written; a bot owner may add
  `force=true` to write anyway (the group stays refused while its profile fails). A wrong field type,
  an unreadable `config.yaml` or a package-managed install also write nothing. Each change is logged
  at info level. The gateway builds the new access-group table on the command's own thread before it
  answers, so no message waits for that build.
- A server admin's changes are paced by what they cost: each one parses and rewrites the whole
  `config.yaml`, so the next one may start only ten times the processor time the last one took
  (the baseline check included) after it: about half a minute at a thousand governed servers. Until
  then `/policy` answers how long to wait and writes nothing. Bot owners and the CLI are not paced.

## Notes

- `/skin`, `/backup`, bare `/reload` (`.env`), `/tools`, `/mcp`, `/toolsets`, `/browser`, `/config`, `/cron`, `/paste`, `/image`, `/statusbar`, `/plugins`, `/wake`, `/journey`, `/redraw`, `/clear`, `/history`, `/copy`, `/handoff`, `/prompt`, `/pet`, `/timestamps`, and `/quit` are **CLI-only** commands.
- `/skills` is **CLI-only for search/browse/install**; its write-approval review subcommands (`pending`, `approve`, `reject`, `diff`, `approval`) also work on messaging platforms when `skills.write_approval` is on. `/memory` works on **both** surfaces.
- `/verbose` is **CLI-only by default**, but can be enabled for messaging platforms by setting `display.tool_progress_command: true` in `config.yaml`. When enabled, it cycles the `display.tool_progress` mode and saves to config.
- `/verbose focus` and the `/verbose` modes share one suppression path (`display.tool_progress`), so they can never contradict each other: `/verbose focus on` pins tool progress to `off` and stashes your mode under `display.focus_saved_tool_progress`; `/verbose focus off` restores it; cycling `/verbose` while focus is on takes the mode back and clears the focus badge. Focus view is display-only — it never changes conversation history, the system prompt, or anything sent to the model, so it has zero prompt-cache impact.
- `/sethome`, `/restart`, `/approve`, `/deny`, `/topic`, `/mute`, and `/start` are **messaging-only** commands. Typed in the CLI, they answer that they run in messaging chats instead of suggesting a different command. The TUI and Desktop do not offer them, except `/approve` and `/deny` (they answer a pending approval there too).
- `/discard` works in the CLI (`/discard <admission_id>`) and in messaging chats (bare `/discard`).
- The TUI and Desktop offer only the commands they run. The TUI does not suggest the classic-CLI-only `/handoff`, `/worktree`, `/backup`, `/pet hatch` or `/palette`; Desktop does not offer `/prompt`, `/statusbar battery`, `/verbose focus`, `/tools` or `/billing upgrade` (Settings shows the plan).
- `/status`, `/version`, `/whoami`, `/bg`, `/btw`, `/queue`, `/steer`, `/voice`, `/reload mcp`, `/reload skills`, `/rollback`, `/diff`, `/debug`, `/fast`, `/approvals`, `/busy`, `/footer`, `/curator`, `/kanban`, `/billing`, `/login`, `/suggestions`, `/blueprint`, `/learn`, `/init`, `/resume`, `/loop`, `/pause`, and `/yolo` work in **both** the CLI and the messaging gateway.
- `/voice join`, `/voice channel`, and `/voice leave` are only meaningful on Discord.
- `/connectors` is **TUI-only**.
- `/policy` runs in the classic CLI (`hermes chat`) and in messaging chats; the TUI and Desktop do not run it.
- In a server governed by [access groups](../user-guide/multi-profile-gateways.md#access-groups) (`gateway.access_groups`), slash gating is always on, whatever `allow_admin_from` and `user_allowed_commands` say for the chat: the bot's owners run every command, the server's admins the commands [listed on the Discord page](../user-guide/messaging/discord.md#slash-commands-in-a-governed-server), everyone else `/help` and `/whoami`. A restricted group runs no `/<skill-name>` or bundle command, and a `type: exec` quick command runs for bot owners only.
- In the TUI, bare `/resume` opens the session switcher (live sessions in this TUI process plus saved ones). `hermes --tui --resume <id-or-title>` opens a saved transcript at launch.

## Confirmation prompts for destructive commands

The CLI prompts before running slash commands that throw away unsaved session state. The current destructive set is:

| Command | What it destroys |
|---------|------------------|
| `/clear` | Clears the screen and starts a fresh session — current session ID and in-memory history are gone. |
| `/new` / `/reset` | Starts a fresh session (new session ID + empty history). |
| `/undo` | Removes the last user/assistant exchange from history. |
| `/exit --delete` / `/quit --delete` | Exits **and** permanently deletes the current session's SQLite history and on-disk transcripts. |

For each of these the CLI opens a three-choice modal: **Approve Once** (proceed this time), **Always Approve** (proceed and persist `approvals.destructive_slash_confirm: false` so future destructive commands run without prompting), or **Cancel**.

**Inline skip:** append `now`, `--yes`, or `-y` to bypass the modal for a single invocation — e.g. `/reset now`, `/new --yes my-session`, `/clear -y`, `/undo -y`. Useful when the modal doesn't render correctly on your terminal (see [issue #30768](https://github.com/NousResearch/hermes-agent/issues/30768) for native Windows PowerShell) or when scripting against the CLI.

Set `approvals.destructive_slash_confirm: false` in `~/.hermes/config.yaml` to disable the prompts globally; set it back to `true` to re-enable. See [Security — Destructive slash command confirmation](../user-guide/security.md#dangerous-command-approval) for context.

## Renamed commands

A renamed command runs nothing: typing the old name answers one line pointing at the new one. `_` and `-` are the same character in every command name (`/set_home` is `/set-home`), so underscore spellings are not listed.

| Old | New |
|---|---|
| `/set-home` | `/sethome` |
| `/platform` | `/platforms` |
| `/gateway` | `/platforms` |
| `/snapshot`, `/snap` | `/backup snapshot` |
| `/export` | `/backup export` |
| `/import` | `/backup import` |
| `/sessions`, `/session`, `/switch` | `/resume` (`/sessions all` → `/resume all`, `/sessions full` → `/resume full`, `/sessions search <q>` → `/resume search <q>`) |
| `/reload-mcp` | `/reload mcp` |
| `/reload-skills` | `/reload skills` |
| `/focus` | `/verbose focus` |
| `/battery` | `/statusbar battery` |
| `/indicator` | `/statusbar indicator` |
| `/egress` | `/status` (shows the egress block when the Docker egress proxy is enabled or set up) |
| `/codex-runtime` | `/model --runtime` |
| `/hatch`, `/generate-pet` | `/pet hatch` |
| `/subgoal` | `/goal add` (`/subgoal` → `/goal subgoals`, `/subgoal remove <N>` → `/goal remove <N>`, `/subgoal clear` → `/goal remove all`) |
| `/commands` | `/help` (`/commands <page>` → `/help <page>`) |
| `/topup` | `/billing topup` |
| `/subscription`, `/upgrade` | `/billing upgrade` |
| `/details`, `/detail` (TUI) | `/verbose details` |
| `/density` (TUI) | `/verbose density` |
| `/heartbeat`, `/hb` | `/loop … --later --forever` (`/heartbeat every 10m <prompt>` → `/loop 10m <prompt> --later --forever`; `/heartbeat clear` → `/loop stop`) |
| `/proactive` | `/loop` |
