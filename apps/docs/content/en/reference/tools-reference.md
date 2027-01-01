---
sidebar_position: 3
title: "Built-in Tools Reference"
description: "Authoritative reference for Hermes built-in tools, grouped by toolset"
---

# Built-in Tools Reference

This page documents Hermes' built-in tools, grouped by toolset. Availability varies by platform, credentials, and enabled toolsets.

**What's in the registry:** the exact number of tools depends on the platform, your configuration and the plugins you have installed, so this page groups tools by toolset instead of giving one total. Built-in groups include 4 browser tools (`browser_exec`, `browser_cdp`, `browser_dialog`, `browser_vault`), 4 file tools, 2 terminal tools (`terminal`, `process_manage`), 11 desktop-GUI tools (`read_terminal`, `close_terminal`, `desktop_preview`, `drive_preview`, `annotate_preview`, `read_window_below`, `focus_pane`, `react_to_message`, `gui_tour`, `show_tip`, `set_theme` — desktop-app sessions only), 2 web tools, 15 kanban tools (registered when the kanban dispatcher spawns the agent or the `kanban` toolset is enabled), 1 project tool (`desktop_project`; desktop/GUI sessions), 2 connection and catalog tools (`manage_connections`, `manage_catalog`), 2 Discord tools, 3 video tools (`video_generate`, `xai_video_edit`, `xai_video_extend`), and standalone tools (`memory`, `clarify`, `delegate_task`, `execute_code`, `cronjob_manage`, `session_search`, `skill_view`/`skill_manage`/`skills_list`, `text_to_speech`, `image_generate`, `vision_analyze`, `video_analyze`, `todo_list`, `computer_use`, `x_search`). The Hermes Mobile plugin, installed by default, adds the 16 [`mobile_device` tools](#mobile_device-toolset-hermes-mobile-plugin).

:::tip[MCP Tools]
In addition to built-in tools, Hermes can load tools dynamically from MCP servers. MCP tools appear with the prefix `mcp__<server>__` (e.g., `mcp__github__create_issue` for the `github` MCP server). See [MCP Integration](../user-guide/features/mcp.md) for configuration.
:::

## Agent-to-agent tools

Use [A2A](../user-guide/messaging/a2a.md) to work with a peer agent. `a2a_discover` reads its Agent Card, `a2a_list` shows known peers and conversations, and `a2a_history` recalls a saved conversation by context ID. `a2a_call` sends a message to one peer; `a2a_orchestrate` routes a request by advertised capability. Only send content you intend to share with the receiving agents.

## `browser` toolset

`browser_exec` and `browser_vault` drive the browser session — the Chromium Hermes launches, a cloud browser, or the browser attached with `/browser connect`. `browser_cdp` and `browser_dialog` are offered only while a CDP endpoint is configured (`/browser connect`, `BROWSER_CDP_URL` or `browser.cdp_url`) and act on that browser; they are absent for launched and cloud sessions. See [Browser Automation](../user-guide/features/browser.md).

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `browser_exec` | Drive a real web browser by running Python with pre-imported helpers (`new_tab`, `goto_url`, `wait_for_load`, `page_info`, `js`, `fill_input`, `click_at_xy`, `capture_screenshot`, `cdp`, `ensure_real_tab`). Browser state persists across calls; Python variables do not. `session` isolates concurrent work; `timeout_s` defaults to 300 (max 1800). | `terminal` toolset |
| `browser_cdp` | Send a raw Chrome DevTools Protocol command. Escape hatch for browser operations the `browser_exec` helpers don't cover. See https://chromedevtools.github.io/devtools-protocol/ | CDP endpoint |
| `browser_dialog` | Respond to a native JavaScript dialog (alert / confirm / prompt / beforeunload) blocking the page: `browser_dialog(action='accept'\|'dismiss')`, with `prompt_text` for `prompt()` and `dialog_id` when several are queued. | CDP endpoint |
| `browser_vault` | Use saved logins, passwords, cards, addresses and one-time codes on the current page without secrets entering the conversation. Actions: `list`, `fill`, `save_login`, `enter_code`, `unlock`. | — |

## `clarify` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `clarify` | Ask the user one or more questions when you need clarification, feedback, or a decision before proceeding. Every call passes `questions`, an array of 1–5 entries (a single question is a one-entry array). Each question supports three modes: 1. **Single-select multiple choice** — up to 4 choices; the user picks one or types their own answer via a 5th 'Other' option. 2. **Multi-select multiple choice** — `multi_select=true` renders checkboxes and returns a list of selected choices. 3. **Open-ended** — no choices; the user types a free-form response. Choices are ordered best-first, so the first one is labelled `(Recommended)` on every surface and is the default highlight; the label is presentation only and is stripped from the answer the agent reads. On the classic CLI multi-select uses Space-to-toggle checkboxes; on messaging platforms without native checkbox UIs the user replies with comma/space-separated numbers (e.g. "1, 3") or the option text. | — |

### Asking multiple questions at once

The `clarify` tool takes a `questions` array (1–5 independent questions, each with its own `choices` and `multi_select`) so the agent can batch several clarification needs into a single prompt instead of asking sequentially. The result is `{responses, outcome}`: a `responses` array in the same order, each entry with the question text, `choices_offered`, a `status` (`answered`, `skipped` or `unanswered`) and `user_response` (null unless answered). `outcome` is `submitted`, `cancelled`, `timed_out` or `undelivered`.

Per-surface behavior:

- **Desktop** shows every question on one card. Picks and typed answers stage locally, and one **Confirm and continue** button (enabled once at least one question has an answer) submits the whole batch; blank questions are skipped. Staged answers stay editable until that confirm. Skip cancels the whole batch.
- **TUI and CLI** show a compact status list (`✓` answered / `▸` active / `·` pending) with only the active question's choices expanded. Enter locks the active answer and jumps to the next unanswered question; Tab moves between questions to answer in any order; an empty submit skips that question; Esc cancels the batch.
- **Messaging platforms** (Telegram, Discord, …) ask the questions one at a time, one card per question. Reply `skip` to skip one question. If the user stops responding, the remaining questions are not sent.

If the prompt times out part-way, answers the user already locked are kept: the tool result carries them with `"outcome": "timed_out"` and marks the rest `"status": "unanswered"`, so the agent can distinguish a deliberate skip from an absent user. On messaging platforms the result also carries a `"notice"` saying why the wait ended (`[user did not respond within Nm]`, or `[clarify prompt could not be delivered]` when the platform rejected the card — Hermes first retries the question as a plain numbered-list message, and only reports this when that fails too; `[clarify prompt could not be delivered: no chat surface]` when the run has no chat to prompt in), so an undelivered prompt is never reported as user inactivity.

## `connections` toolset

One tool for both kinds of external app. A target is a hosted connector account (`"gmail"` or
`{"name": "gmail"}`, authorized through the Nous gateway) or a plain MCP server
(`{"name": "linear", "mcp": true}`, an entry in `mcp_servers`). MCP servers that an installed plugin
provides are not plain servers; manage them through the plugin.

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `manage_connections` | Managed actions: `display` (desktop app only: a card of every hosted connector, most used apps first, where clicking an app starts its sign-in; any `connectors` slugs are pinned at the top as Suggested; it waits until the user presses Continue or 300 seconds pass and returns `connected`, `newly_connected` and `suggested` slugs, and adds `timed_out: true` when the deadline ended it; on other surfaces it returns the `status` list and tells the user to connect from the desktop app or the portal), `status` (each connector lists its `accounts`: alias, label, status, active), `connect`, `reconnect` (repairs only what is not connected; `force: true` restarts a working one), `rename`. A connect or reconnect target may carry an account name (`{"name": "gmail", "alias": "work"}`): connect with a new name adds another account, and reconnect with a name repairs only that account and deletes nothing. `rename` takes one target, `{"name": "gmail", "alias": "work", "to": "office"}`; `alias` may be the app label of an unnamed account. Plain MCP actions, for `mcp: true` targets: `install` adds a server or updates one (`url` for a remote HTTP/OAuth server, or `command` with `args`/`cwd` for a local stdio server, plus optional `headers`, `env`, `env_keys` and `auth`; secrets are named in `env_keys` and referenced as `${VAR}`, never passed as raw values), `enable`, `disable`, `remove` (also clears its stored OAuth tokens) and `authorize` (OAuth). `status` lists both hosted connectors and plain MCP servers, each server with its `transport`, `state` (`connected`, `disabled`, `needs_auth`, `error`, `not_connected`), `tool_count` and a suggested `next_action`; it can be filtered by `kind`, `state` and `query`. Every change asks the user first. Cron jobs and other runs with nobody to approve can only call `status`, and a server that needs API keys cannot be installed where no card can collect them, because keys are never typed into the chat. In the desktop app, the terminal UI and the classic CLI every action shows a card and blocks until each target is connected, skipped, or the 300-second deadline passes; the result lists targets as `connected`, `skipped` or `not_connected` and carries no link. A connected MCP target carries `tools` (the registered names) and `tools_listing`, and those tools are callable through `tool_describe`/`tool_call` in the same turn. A target with `discovery_error` is authorized but its tools could not be listed; call `enable` or `authorize` for it again to retry discovery without new consent. On surfaces with no card (messaging, scripted dispatch) hosted targets return a `connect_url` per app for the user to open; an MCP change asks for approval through that surface's approval prompt, then runs: `authorize` returns the authorization URL and the other actions report the outcome. It cannot disconnect or revoke a hosted connector account; the user does that from the desktop app or the Nous Portal. | — |

The deadline for one call is five minutes, fixed by the backend when the call starts;
reopening the chat or restarting the desktop never extends it. Plain MCP server actions work on every
install. Hosted connector actions need a Nous Portal account with connectors enabled (the
`managed_tools` claim on its token); without it, `status` reports hosted connectors as unavailable.

## `code_execution` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `execute_code` | Run a Python script that can call Hermes tools programmatically. Use this when you need 3+ tool calls with processing logic between them, need to filter/reduce large tool outputs before they enter your context, need conditional branching (… | — |

## `cronjob` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `cronjob_manage` | Unified scheduled-task manager. Use `action="create"`, `"list"`, `"update"`, `"pause"`, `"resume"`, `"run"`, or `"remove"` to manage jobs. Supports skill-backed jobs with one or more attached skills, and `skills=[]` on update clears attached skills. Cron runs happen in fresh sessions with no current-chat context. | — |

## `delegation` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `delegate_task` | Spawn isolated subagents. Each gets its own conversation, terminal session, and toolset, and only its final summary returns to you. `tasks` takes one entry per subagent; Choose `spawn` (default), `list`, `steer`, `stop` or `continue` as the `action`. | — |

## `file` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `patch` | Targeted find-and-replace edits in files. Use this instead of sed/awk in terminal. Uses fuzzy matching (9 strategies) so minor whitespace/indentation differences won't break it. Returns a unified diff. Auto-runs syntax checks after editing… | — |
| `read_file` | Read numbered text or list a directory. `offset` starts at 1; a negative offset counts back from the end. Use `limit` to bound lines and `next_offset` to continue a truncated result. Supported documents return extracted text. | — |
| `search_files` | Search file contents or find files by name. Use this instead of grep/rg/find/ls in terminal. Ripgrep-backed, faster than shell equivalents. Content search (target='content'): Regex search inside files. Output modes: full matches with line… | — |
| `write_file` | Write content to a file, completely replacing existing content. Use this instead of echo/cat heredoc in terminal. Creates parent directories automatically. OVERWRITES the entire file — use 'patch' for targeted edits. For an existing file, call read_file first: write_file refuses (file untouched) when the task has no current full read/write of the file or the file changed on disk since — on refusal, read_file, merge, retry. Auto-runs syntax checks on .py/.json/.yaml/.toml and other linted languages; only NEW errors introduced by the write are surfaced. | — |

For local files, a full unredacted read (including all pages of the same file version), a successful `write_file`, or your own `patch` of a file you had read in full supplies a whole-file baseline. Reading a smaller region afterward does not discard that baseline while the bytes remain unchanged. A file changed by another writer, an unread file, a file patched without a full read, or a view with hidden/redacted or clamped content still needs a full current read before replacement; `patch` remains available for targeted edits. Writes made through terminal commands or `execute_code` do not establish a `write_file` baseline.

## `computer_use` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `computer_use` | Background desktop control via cua-driver — screenshots (SOM / vision / AX), click / drag / scroll / type / key / wait, list_apps, focus_app. Does NOT steal the user's cursor or keyboard focus. Works with any tool-capable model. macOS, Windows, and Linux. | `cua-driver` on `$PATH` (install via `hermes tools`). |


:::note
**Honcho tools** (`honcho_profile`, `honcho_search`, `honcho_context`, `honcho_reasoning`, `honcho_conclude`) are no longer built-in. They are available via the Honcho memory provider plugin from the plugin catalog (`hermes plugins install honcho`). See [Memory Providers](../user-guide/features/memory-providers.md) for installation and usage.

**Home Assistant tools** (`ha_list_entities`, `ha_get_state`, `ha_list_services`, `ha_call_service`, toolset `homeassistant`) are no longer built-in. They come from the `homeassistant` catalog plugin (`hermes plugins install homeassistant`). See [Home Assistant](../user-guide/messaging/homeassistant.md).

**Spotify tools** (`spotify_playback`, `spotify_devices`, `spotify_queue`, `spotify_search`, `spotify_playlists`, `spotify_albums`, `spotify_library`, toolset `spotify`) are no longer built-in. They come from the `spotify` catalog plugin (`hermes plugins install spotify`, then `hermes spotify login`). See [Spotify](../user-guide/features/spotify.md).

**Yuanbao tools** (`yb_query_group_info`, `yb_query_group_members`, `yb_send_dm`, `yb_search_sticker`, `yb_send_sticker`, toolset `yuanbao`) are no longer built-in. They come from the `yuanbao` Hermes Labs plugin (`hermes plugins install yuanbao`). See [Yuanbao](../user-guide/messaging/yuanbao.md).

**Feishu / Lark tools** (`feishu_doc_read`, `feishu_drive_list_comments`, `feishu_drive_list_comment_replies`, `feishu_drive_reply_comment`, `feishu_drive_add_comment`, toolsets `feishu_doc` / `feishu_drive`) are no longer built-in. They come from the official `feishu` plugin (`hermes plugins install feishu`; agents that already used Feishu get it automatically on upgrade), offered to the model only once Feishu's App ID and App Secret are set. See [Feishu / Lark](../user-guide/messaging/feishu.md).
:::

## `image_gen` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `image_generate` | Generate images from text prompts (text-to-image) or edit/transform an existing image (image-to-image) via the user-configured backend (FAL.ai, OpenAI, OpenAI Codex auth, xAI, Krea). Pass `image_url` to edit an image and `reference_image_urls` for style references; omit both for text-to-image. The model is user-configured and not selectable by the agent. Returns a single image URL or local path. | FAL_KEY / OPENAI_API_KEY / Codex OAuth / xAI OAuth / KREA_API_KEY |

## `kanban` toolset

Registered when the agent is either (a) spawned by the kanban dispatcher (`HERMES_KANBAN_TASK` env set) or (b) running under an agent whose config enables the `kanban` toolset. Task-scoped workers use lifecycle tools for their assigned task; orchestrator agents additionally get board-routing tools like `kanban_list` and `kanban_unblock`. See [Kanban Multi-Agent](../user-guide/features/kanban.md) for the full workflow.

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `kanban_show` | Show the active kanban task assigned to this worker (title, description, comments, dependencies). | `HERMES_KANBAN_TASK` or `kanban` toolset |
| `kanban_list` | List board tasks with filters. Orchestrator-only; hidden from dispatcher-spawned task workers. | profile with `kanban` toolset |
| `kanban_discover` | Read-only roster of the profiles this home can spawn work to: `default` plus every live named profile, with its optional `profile.yaml` descriptor metadata (display name, description, role), exactly as the dispatcher's roster and `hermes profile list` read them. Profiles live under the Hermes home rather than a board, so the optional `board` argument does not apply here. Profiles without a descriptor are listed with `descriptor.status: "missing"`; an unreadable or unparseable descriptor is reported as `unreadable` / `invalid` (never silently treated as absent, never an error). Nothing is written, no profile is generated and no describer runs — this is the same enumeration `kanban_create` and `kanban_reassign` validate against, so it is the authoritative list of valid assignees. Only descriptor fields are returned (no config, credentials, SOUL or prompt contents), each length-bounded. | `HERMES_KANBAN_TASK` or `kanban` toolset |
| `kanban_complete` | Mark the current task done with a structured handoff payload (results, artifacts, follow-ups). | `HERMES_KANBAN_TASK` or `kanban` toolset |
| `kanban_block` | Block the current task on a question for the user — the dispatcher pauses, surfaces the question, and resumes once a human replies. | `HERMES_KANBAN_TASK` or `kanban` toolset |
| `kanban_schedule` | Park the current task as `scheduled` while it waits for a time or an outside event. This ends the run. With an `until` deadline (or a `SCHEDULED_UNTIL=<ISO 8601>` marker in `reason`) the dispatcher wakes the task once the deadline passes; without one an orchestrator must unblock it. A deadline that cannot be read is refused. | `HERMES_KANBAN_TASK` or `kanban` toolset |
| `kanban_request_review` | Hand the implementation to a reviewer with `summary`, optional structured `metadata`, and an optional reviewer profile; when given, the task is reassigned to that profile before review dispatch. On a card created with a required reviewer, the saved gate wins and is preserved across retries and resume; any other reviewer is refused. Moves the same task to `review`; it is not a block and does not affect block-loop accounting. | `HERMES_KANBAN_TASK` or `kanban` toolset |
| `kanban_request_changes` | Reviewer verdict for an actively claimed review run. Closes the review run, reapplies parent gating, and routes the task back to the original implementer without using a block. | `HERMES_KANBAN_TASK` or `kanban` toolset |
| `kanban_heartbeat` | Send a progress heartbeat during a long-running operation so the dispatcher knows the worker is still alive. | `HERMES_KANBAN_TASK` or `kanban` toolset |
| `kanban_comment` | Add a comment to the task thread without changing its state — useful for surfacing intermediate findings. | `HERMES_KANBAN_TASK` or `kanban` toolset |
| `kanban_create` | Fan out child tasks from the current task. Used by orchestrators and follow-up-spawning workers. The `assignee` must name an installed profile (checked by the [Kanban plugin](../user-guide/features/built-in-plugins.md#kanban), on by default): it is checked against the same profile enumeration the CLI and the dispatcher's spawn gate use, **before the tool runs**, so a typo leaves no task row, edge, event or workspace behind. A named `reviewer` and every name in `skills` are validated by the board itself, with or without the plugin. Every name in `skills` must resolve in the assignee profile's effective skill library (its own skills plus shared, bundled, external and plugin skills); one missing name rejects the whole request atomically, naming the profile and the missing skills, before anything is written. Omit `skills` for default behaviour. An optional `review_policy` (`optional` default, `required`, `disabled`) sets the card's review policy; see [Review policy](../features/kanban.md#review-policy). | `HERMES_KANBAN_TASK` or `kanban` toolset |
| `kanban_reassign` | Move an existing task to a different profile through the same shared assign/reassign kernel `hermes kanban reassign` uses, so its lifecycle guards apply unchanged: a card still running under a live claim is refused and nothing changes, unless `reclaim` is set, which releases the claim first. The Kanban plugin requires the destination to be an installed profile (checked before the tool runs, so a typo is refused and no event, status or claim is touched); only the board this call opens is written, and success appends the shared `assigned` audit event ({assignee, from}) and reads the card back. Orchestrator-only; hidden from dispatcher-spawned task workers. | profile with `kanban` toolset |
| `kanban_link` | Link tasks with a parent → child dependency edge. The response reports the child's actual resulting status and remaining gates; a link that could not demote the child says so instead of claiming a transition that did not happen. | `HERMES_KANBAN_TASK` or `kanban` toolset |
| `kanban_unblock` | Move a blocked task to `ready` when all parents are done, or `todo` while any parent remains open. Orchestrator-only; hidden from dispatcher-spawned task workers. | profile with `kanban` toolset |
| `kanban_attach` | Attach a file to a task by passing its bytes inline (base64). Stored as a real attachment under the task's attachments dir, capped at 25 MB. | `HERMES_KANBAN_TASK` or `kanban` toolset |
| `kanban_attach_url` | Attach a file to a task by URL — Hermes downloads it server-side and stores it as a real attachment (capped at 25 MB). Only http/https URLs. | `HERMES_KANBAN_TASK` or `kanban` toolset |
| `kanban_attachments` | List the files attached to a task: id, filename, content_type, size, uploader, and the absolute on-disk path. | `HERMES_KANBAN_TASK` or `kanban` toolset |
| `kanban_graph` | Read-only direct parent/child graph for one task: its id, title and status plus each parent's and child's id, title and status. Strictly SELECT-only — it never writes status, events or edges and never recomputes readiness, so inspecting a graph can never move a card. Use `kanban_show` for the full record (comments, runs, events) and this when you only need the dependency shape. | `HERMES_KANBAN_TASK` or `kanban` toolset |
| `kanban_unlink` | Drop an existing `parent_id → child_id` dependency edge and report the child's *actual* resulting status, whether the removal promoted it, and any parents still gating it. Releasing the last open parent re-evaluates the child immediately instead of leaving it parked until the next dispatcher tick. A task-scoped worker may only release an edge whose child is its own card. Same edge validation and board scoping as `kanban_link`. The response reports whether the edge was removed, the child's actual status, and any parents still gating it; no transition is claimed unless it actually occurred. | `HERMES_KANBAN_TASK` or `kanban` toolset |
| `kanban_promote` | Promote a task out of `triage` into the normal flow — and only that: `ready` when every parent is already terminal, otherwise `todo` with the unmet parent gate(s) named back. Single guarded update, so a concurrent board change can never be overwritten, and the response always reports where the task actually landed. There is no arbitrary status setter: a 'running' or any other direct transition is not expressible through this tool. Orchestrator-only; hidden from dispatcher-spawned task workers. | profile with `kanban` toolset |
| `kanban_decompose` | Apply an agent-authored decomposition of a **`triage`** task into a graph of child tasks. No auxiliary/LLM call is made — the caller supplies the whole graph, which is validated first and applied atomically (missing title, bad parent index, a cycle or an unknown assignee writes no child rows, edges or events and leaves the root untouched). On success the root waits on the child graph and wakes when all children finish; the response returns the created child ids and the actual resulting status of the root and each child after eligibility is recomputed. This is *not* the LLM `decompose_task` / auto-decompose flow. Orchestrator-only; hidden from dispatcher-spawned task workers. | profile with `kanban` toolset |
| `kanban_archive` | Archive a task under the shared archive policy (`ready` / `running` / `review` refused, live worker or in-flight spawn refused) with a `reason` stored on the `archived` event as `{source, actor, reason}` (credential-shaped text in the reason is masked first, exactly like every other agent-authored free-text field on this board). The Kanban plugin rejects a missing, non-string or blank reason before anything changes. Returns the dependent-impact receipt plus the same-card review association (the card's own review run and linked children). The status check and archive are one atomic guarded transition: a task that changed state concurrently, or whose worker cannot be proven stopped, or whose spawn has started a worker whose PID is not yet published, is refused without being archived. Every other status archives directly, including legacy raw statuses such as `completed`; `archived` is the already-archived no-op. The receipt lists each dependent whose status changed (before/after), which are still waiting and why (remaining parent gates, holds, or both), and which are now `ready` and need dispatch follow-up. Orchestrator-only; hidden from dispatcher-spawned task workers. | profile with `kanban` toolset |

## `mobile_device` toolset (Hermes Mobile plugin) [#mobile_device-toolset-hermes-mobile-plugin]

These tools come from the official **Hermes Mobile** plugin (`hermes-mobile-app-connector`), which is installed by default on Hermes 0.23.6 and newer. They reach a phone paired with the Hermes Agent mobile app. The tools are registered whether or not a phone is paired, but every agent starts with no device access: the user grants each capability (Calendar, Reminders, Health, Contacts, location, alarms) per agent on the phone, and can narrow or revoke it there at any time. See [Phone access through Hermes Mobile](../user-guide/features/tools.md#phone-access-through-hermes-mobile) for pairing and privacy.

| Tool | Grant needed | Result |
|------|--------------|--------|
| `mobile_devices` | — | Paired devices for the current profile, their grants, selected calendars and shared Health categories |
| `mobile_request_result` | — | Status and result of an earlier device request |
| `mobile_calendar_events` | Calendar read | Up to 50 events from shared calendars over at most 31 days |
| `mobile_calendar_create` | Calendar write | One new event |
| `mobile_reminders_list` | Reminders read | A page of reminders with the user's lists |
| `mobile_reminder_create` | Reminders write | One reminder |
| `mobile_reminder_complete` | Reminders write | Completion of one reminder |
| `mobile_reminder_update` | Reminders write | Changes to one reminder (offered when a paired device supports it) |
| `mobile_health_summary` | Health read | Shared categories over up to two years |
| `mobile_health_log` | Health write | 1 to 20 new samples in categories shared for logging |
| `mobile_location` | Location read | Current location, timestamp and accuracy (foreground only) |
| `mobile_contacts_search` | Contacts read | Up to 10 people matching a query |
| `mobile_alarms_list` | Alarms | Alarms and timers this agent set |
| `mobile_alarm_create` | Alarms | One alarm, once or weekly |
| `mobile_timer_start` | Alarms | One countdown timer |
| `mobile_alarm_cancel` | Alarms | Cancellation of one alarm or timer |

Device requests are asynchronous. A tool waits up to 20 seconds (`wait_seconds`) for the phone, then returns a pending status; the agent can check later with `mobile_request_result`. Requests expire after five minutes. With `notify_when_ready` (default on), a pending request schedules one follow-up reply in the same profile when its result arrives or it expires. Reminders are iOS only; on Android those tools answer `unavailable`.

## `onboarding` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `setup_beat` | Shows a first-run setup card. Present only in the desktop app's onboarding chat; it cannot be enabled elsewhere. | — |

## `project` toolset

Tools for driving desktop [Projects](../user-guide/cli.mdx) — named, multi-folder workspaces. Registered when the `project` toolset is enabled (primarily the desktop app / dashboard surfaces).

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `desktop_project` | One action enum for the three Project verbs: `create` makes a desktop Project (a named workspace); pass `path` to anchor it to a repo/folder. The chat stays where it is and the active project is unchanged. `list` shows the desktop Projects and which one this chat is in (the active project, for CLI and messaging callers). `switch` moves this chat into an existing Project (by name, slug, or id), moving the session workspace to the project's primary folder; in a Desktop or TUI chat the move lands when the turn ends (`moved: "pending"`), and a chat that cannot move gets `moved: false` with the reason while the active project changes instead. | — |

## `memory` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `memory` | Save important information to persistent memory that survives across sessions. Your memory appears in your system prompt at session start -- it's how you remember things about the user and your environment between conversations. WHEN TO SA… | — |

## `catalog` toolset

Enabled for sessions whose source is the desktop app, whichever backend it's connected to. CLI, TUI, `hermes -z`, cron, kanban and messaging sessions never get it, even when a config list names it. `all` does not include it. Remove it with `agent.disabled_toolsets: [catalog]`.

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `manage_catalog` | Desktop sessions only, deferred behind `tool_search` by default. `search` lists catalog plugins and hub skills matching `query` (optionally one `kind`) with `id`, `kind`, `display`, `tier`, `platforms` and `installed` (present in this chat's agent); it changes nothing. `install` takes `items: [{kind, id}]` and shows one approval card with a row per item (Install, Advanced, Skip); an id the catalog does not know, or a plugin this OS cannot run, is drawn failed with the reason. An approved row installs into this chat's agent (or the agent chosen under Advanced) at the catalog's reviewed commit, with the same kill list, security scan and live activation as the Plugins tab, so the plugin's MCP tools and skills are usable in that agent's open chats at once. The result lists each row as `connected` (with `tools` and `skill`), `skipped`, `failed` (with `detail`) or `not_connected`; a failed row ends the wait like an installed or skipped one, and an install turns on a catalog plugin that is on disk but not enabled. The model cannot pass a source, commit, agent or setting. Anywhere else the call returns the `hermes plugins install` / `hermes skills install` command to run instead. | — |

## `session_search` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `session_search` | Search past sessions stored in the local session DB, or scroll inside one. FTS5-backed retrieval; returns actual messages from the DB (no LLM calls). Four shapes: discovery (pass `query`), scroll (pass `session_id` + `around_message_id`), read (pass `session_id` only), browse (no args). Discovery supports time bounds (`after`/`before` — ISO dates or relative durations like `7d`, `24h`, `2w`) and `exclude_session_ids` for iterative re-finding. | — |

## `skills` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `skill_manage` | Manage skills (create, update, delete). Skills are your procedural memory — reusable approaches for recurring task types. New skills go to ~/.hermes/skills/; existing skills can be modified wherever they live. Actions: create (full SKILL.m… | — |
| `skill_view` | Skills allow for loading information about specific tasks and workflows, as well as scripts and templates. Load a skill's full content or access its linked files (references, templates, scripts). First call returns SKILL.md content plus a… | — |
| `skills_list` | List available skills (name + description). Use skill_view(name) to load full content. | — |

## `terminal` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `process_manage` | Manage background processes started with terminal(background=true). Actions: 'list' (show all), 'poll' (check status + new output), 'log' (full output with pagination), 'wait' (block until done or timeout), 'kill' (terminate), 'write' (sen… | — |
| `terminal` | Execute shell commands on a Linux environment. Filesystem persists between calls. Set `background=true` for long-running servers. Set `notify_on_complete=true` (with `background=true`) to get an automatic notification when the process finishes — no polling needed. Add `heartbeat=N` (seconds, min 60) to also receive a periodic notification carrying the output produced since the previous one — for long bounded jobs such as a merge train or a full test suite, so a failure is seen within N seconds instead of at exit; a tick with no new output is skipped, and the wake is hidden from the transcript on Desktop/TUI (only the agent's reply shows). Do NOT use cat/head/tail — use read_file. Do NOT use grep/rg/find — use search_files. | — |

## `desktop_ui` toolset

Enabled for sessions whose source is the Hermes desktop app, on any backend it
is connected to (local, SSH, URL, or Hermes Cloud). Absent from CLI, TUI,
messaging, and cron sessions.

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `read_terminal` | Read what's currently shown in the in-app terminal pane of the Hermes desktop GUI (the embedded shell beside this chat). | — |
| `close_terminal` | Close the read-only terminal tab for a background process in the Hermes desktop GUI. Does NOT kill the process — only drops the tab/view; use process_manage(action='kill') to stop it. | — |
| `desktop_preview` | Drive the preview pane beside the chat in the Hermes desktop app: `open` a web URL, localhost dev-server URL, or file path (HTML renders live); `close` the whole pane (omit `url`) or one tab inside it (pass the URL or file path); `read` the rendered page, web or HTML file (URL, title and text, pageable with `start`/`count`), with the part on your screen and any text you selected; other file and artifact tabs answer identity only. | — |
| `drive_preview` | Interact with the page open in the in-app browser: `elements` inventories what's clickable and typable (each with a ref that names it, like `btn-sign-in` or `inp-email`, plus role, label, and value), then `click`, `hover`, `type`, `scroll`, and `press` act on a ref, and `back`/`forward`/`reload` drive the pane's history. The pointer and keyboard are real input, so hover menus open. A native dropdown is listed with its `options`; `type` with an option's text chooses it, since the open menu is drawn outside the page. A ref lasts until the page navigates, including across a re-render that rebuilds the element, so after the first inventory every action answers with just a delta — what was added, removed, changed, or rebound — instead of the whole page again. | — |
| `annotate_preview` | Outline an element in the in-app browser and leave the mark up until it's removed — the deliberate counterpart to the transient cues `drive_preview` draws as it works. `add` marks a ref with an optional short label, `remove` takes one down, `clear` takes them all. Marks follow their element and vanish with it, so a navigation clears them. | — |
| `read_window_below` | Identify the OS window directly underneath the Hermes desktop window — app name, title, bounds (metadata only, never pixels). On macOS, other apps' titles appear only when Screen Recording is already granted; the tool never prompts for it. | — |
| `focus_pane` | Reveal and focus a pane in the Hermes desktop app (chat, files, terminal, review, sessions). | — |
| `react_to_message` | React to a message with a single emoji, iMessage-tapback style. Opt-in via Settings → Appearance (`display.message_reactions`). | — |
| `gui_tour` | Give a live guided tour: dim the screen, highlight an element, and attach a narrated popover (driver.js). Works on the Hermes app's own UI and on any page open in the preview pane. `start` with no steps runs the app's built-in tour (`preset` `quick` or `full`, default `full`). For a custom tour, `targets` discovers what's on screen, `show` narrates step-by-step, and `start` with `steps` hands the user Next/Prev controls. | — |
| `show_tip` | Point at one element with a small accent bubble and an arrow — the quiet sibling of `gui_tour`, with no dimming, no spotlight, and no Next/Prev. Same `data-tour` handles and the same `tour(action='targets')` discovery call. | — |
| `set_theme` | Set the Hermes desktop app's accent colour (a swatch id, `theme`, or `#rrggbb`), light/dark/system mode, and layout preset (Simple: `sidebar-left`, `sidebar-right`; Advanced: `default`, `basic`, `focus`, `terminal-deck`, `quad`; or a saved layout's id). The result reports what was applied; an unknown value comes back with the available ids. `picker` (`accent` or `layout`) shows a picker card in the chat and waits up to 5 minutes for the pick. | — |

### Tours

For a general look around the app, `gui_tour(action='start')` with no steps runs the desktop app's built-in tour. `preset='quick'` shows four essentials (sessions, composer, new session, model); `preset='full'` (the default) adds the stops for the current interface mode. Stops whose element is not on screen are skipped. The built-in tour runs only on `surface='app'`, and `preset` cannot be combined with `steps`.

For a custom tour, the `gui_tour` tool discovers its own targets — call `action='targets'` and it returns every addressable element on screen with a selector, a label, and a `stable` flag. Stable selectors key off identity (`data-tour`, `id`, `data-testid`, `aria-label`) and survive a re-render; positional `nth-child` paths don't, so stable ones sort first and should be preferred.

To give an element a durable handle of your own, mark it up:

```html
<div data-tour="composer">…</div>
```

Handles are applied at the **primitive**, not the call site, so one edit names every instance. The ones that already exist:

| Handle | What it names |
|---|---|
| `overlay-nav` | the left nav of any route overlay (settings, cron, agents) |
| `nav-<id>` | one row in that nav — `nav-models`, `nav-appearance`, … |
| `field-<schemaKey>` | one settings row, by its config key — `field-model`, `field-provider`, … |
| `page-tabs` | the filter tabs on any `PageSearchShell` page (artifacts, skills, …) |
| `artifact-card` | an artifact card in the grid |

When adding a surface, tag its shared primitive the same way rather than tagging screens one by one — that keeps the tour vocabulary small and stops selectors from rotting.

The same engine backs curated (non-agent) tours in the desktop app, so a feature can ship its own walkthrough:

```ts
import { startTour, showTourStep, stopTour } from '@/lib/tour'

startTour([
  { selector: '[data-tour="composer"]', title: 'Composer', text: 'Type here.' },
  { selector: '[data-tour="files"]', title: 'Files', text: 'Browse your project.' }
])
```

A step can also move the app to where its target lives, and the tour puts things back when it ends:

```ts
startTour([
  { navigate: '/artifacts', selector: '[data-tour="page-tabs"]', title: 'Filters', text: '…' },
  { pane: 'sessions', selector: '[data-slot="sidebar"]', title: 'Sessions', text: '…' }
])
```

`navigate` takes a route path and `pane` a desktop pane name. Both run as the step is entered, targets that mount late are waited for, and closing the tour — by any route, including Esc — returns to wherever it started.

Pass `'preview'` as the second argument to run against the page in the preview pane instead of the app.

### Tips

A tip is a tour step without the production: one bubble, one arrow, no scrim and
nothing to page through. It's the right weight for a sentence that would be
clearer with a finger on the thing it's about — "the model name is a button" —
where dimming the whole app would not be.

The `show_tip` tool takes the same selectors `gui_tour(action='targets')` reports, so
discovery is one call for both, and the durable `data-tour` handles above name
targets for either. One tip is on screen at a time; a new one replaces the last.

The app can also show its own, walking a built-in catalog of app features in
order, paced like a game's loading-screen tips rather than a notification: a few
minutes into a launch at the earliest, then at most one every six hours, and
only at a genuinely idle moment. A tip from Hermes shares that cooldown, so it
also buys the user six hours of quiet from the rotation. The rotation is a single
lap: each catalog tip shows once, whether it timed out or was closed with the ✕,
and once every tip has had its turn the app goes quiet. The settings row starts
the lap over.

Both tips and tours are on by default and switched off in Settings → Appearance
(`display.in_app_tips`, `display.in_app_tours`). Off covers Hermes as well as
the app: the switch reaches the connected machine's config and the tool leaves
the model's schema, so the agent is never told about a surface it isn't allowed
to use. Like every schema change, that lands on the next session — a running
conversation keeps the toolset it started with, and the app declines the call in
the meantime.

## `todo` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `todo_list` | Manage your task list for the current session. Use for complex tasks with 3+ steps or when the user provides multiple tasks. Call with no parameters to read the current list. Items may nest: an item's optional `parent` field points at another item's id, making it a subtask — surfaces render the tree indented. | — |

## `vision` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `vision_analyze` | Analyze images using AI vision. On vision-capable main models, returns the raw image pixels as a multimodal tool result so the model sees them natively on its next turn. On text-only main models, falls back to an auxiliary vision model that describes the image and returns the description as text. Tool signature is identical either way. | — |

## `video` toolset

Opt-in toolset (not loaded in the default `hermes-cli` set). Add via `--toolsets video` or include `video` in your `toolsets:` config.

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `video_analyze` | Analyze video content from a URL or file path — captions, scene breakdowns, key timestamps, and visual descriptions. | — |

## `video_gen` toolset

Opt-in toolset (not loaded in the default `hermes-cli` set). Add via `--toolsets video_gen` or enable it in `hermes tools` → Video Generation, which also walks you through picking a backend.

Backends ship as plugins under `plugins/video_gen/<name>/`:

- **xAI Grok-Imagine** — text-to-video and image-to-video (SuperGrok OAuth or `XAI_API_KEY`).
- **FAL.ai** — Veo 3.1, Pixverse v6, Kling 3.0 / O3 / 4.5 Preview (Nous gateway or `FAL_KEY`). Kling 4.5 Preview runs 3-45 s at $0.049/s (480p) or $0.197/s (1080p). When the call gives no `duration`, Hermes sends 10 s, fal's own default; with no supported `resolution` it renders 1080p, so an unspecified clip costs about $1.97. Muse Video 2 (`muse-video-2`) runs 4-30 s at 720p with sound for $0.08/s; source clips for an edit are billed at the same rate.
- **OpenRouter** — every generative model on OpenRouter's video API (Veo 3.1, Sora 2 Pro, Kling 3, Seedance 2, Wan 3, Hailuo 3, Grok Imagine, FLUX 3 Video, …); text-to-video, image-to-video and reference-to-video; catalog and per-model limits fetched live (requires `OPENROUTER_API_KEY` or a credential added with `hermes auth add openrouter`, billed to your OpenRouter credit).
- **DeepInfra** — live `video-gen` catalog over the OpenAI-compatible videos endpoint (requires `DEEPINFRA_API_KEY`).

On **Nous Subscription** and direct FAL, the model you choose determines what `video_generate` can do. For example:

- **Replace an object:** select Seedance 2.5 or 2.6 and give Hermes the original clip and a replacement image. Ask it to use `model_options.task: editing` with `reference_video_urls` and `reference_image_urls`. Reference video and output video are both billable. Muse Video 2 takes the same two lists without a task setting, and also swaps people or restyles the clip.
- **Continue a clip:** use `model_options.task: extension` for Seedance 2.5 or 2.6. For a model with a dedicated clip endpoint, supply `video_url` and `model_options.operation: extend`.
- **Direct a sequence:** Kling O3 accepts recurring characters and timed shots. FLUX 3 accepts timed keyframes. Kling 4.5 Preview takes start and end frames, not a character list.

**Price check before a FAL video.** On Nous Subscription and direct FAL, Hermes asks the billing server what the exact video will cost before it starts. At $1 or more, or when the price is unknown, you get a **Start this paid video?** card with the price, model, length, resolution and, on Nous Subscription, what you have left. Nothing is sent unless you allow it, and each expensive video asks again. Cron jobs, one-shot runs and sessions with approvals turned off are never asked; the tool result names the price instead.

See [model limits and example calls](../developer-guide/video-gen-provider-plugin.md#reference-to-video-on-fal). The single `video_generate` tool covers both basic generation modes — pass `image_url` to animate a still, omit it to generate from text alone. The active backend auto-routes to the right endpoint. Some models also take source media: on FAL, **Grok Imagine 1.5** edits a clip passed as `video_url` (`xai/grok-imagine-video/edit-video`; the first 8 s are used), and **Infinitalk** turns `image_url` (a face) plus `audio_url` (speech) into a talking avatar (`fal-ai/infinitalk`, 2-28 s set by `duration`). Every result carries a `request_id` (after an upscale, the upscale job's); to edit an earlier result, pass its `video` as `video_url` and its `request_id` as `source_request_id`. An avatar result reports its length as `duration_seconds` (frames / 25 fps); an edit keeps its source's length and reports `duration: 0`. Grok edit takes `resolution` `auto`/`480p`/`720p` and nothing else; Infinitalk takes `resolution` (default `480p`), `duration` 2-28 and `seed` 0-4294967295; reference images/videos/audio, end frames and camera moves can't be combined with either. Limits: Grok edit uses only the first 8 s of the clip; Infinitalk audio may run up to 600 s but only `duration` seconds are animated; on the Nous route the upload route's audio cap applies (100 MiB by default; the speech uploads before the face, so a refused speech never leaves the face uploaded), and video/image size limits are the uploader's (250 MiB per local file; managed images over 50 MiB are downscaled). Use media you have permission to share. The managed route uploads local files to vendor storage; remote URLs must be fetchable by the vendor. Inputs the configured model can't take are refused, never silently dropped. As with `image_generate`, the model is user-configured (`video_gen.model`) and not selectable by the agent — none of the video tools take a `model` argument. The tool's description is rebuilt at session start to reflect the active backend's actual capabilities (modalities, aspect ratios, resolutions, duration range, max reference images, audio support). See [Video Generation Provider Plugins](../developer-guide/video-gen-provider-plugin.md) for backend authoring.

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `video_generate` | Generate a video from a text prompt (text-to-video) or animate a still image (image-to-video) using the user's configured video generation backend. Pass `image_url` to animate that image; omit it to generate from text alone. Models that support them also take an end frame (`end_image_url`), a camera move (`camera_motion`) and reference images, video clips or audio (`reference_image_urls` / `reference_video_urls` / `reference_audio_urls`, reference-to-video), or `video_url` (edit a clip, optionally with `source_request_id`) or `audio_url` (talking avatar from `image_url` + speech); some clip edits also take references. Use `model_options` for the selected model’s extra controls. The backend auto-routes to the right endpoint. Returns either an HTTP URL or an absolute file path in the `video` field. | Active `video_gen` plugin + its credential (e.g. `XAI_API_KEY`, `FAL_KEY`) |
| `xai_video_edit` | Edit an existing video with xAI Imagine. Provider-specific (separate from `video_generate`). `video_url` must be the public HTTPS MP4 URL from a prior Imagine result. | xAI Imagine credentials (SuperGrok OAuth or `XAI_API_KEY`) |
| `xai_video_extend` | Extend an existing video with xAI Imagine. Provider-specific (separate from `video_generate`). `video_url` must be the public HTTPS MP4 URL from a prior Imagine result. | xAI Imagine credentials (SuperGrok OAuth or `XAI_API_KEY`) |

## `web` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `web_search` | Search the web for information. Returns up to 5 results by default with titles, URLs, and descriptions. Accepts an optional `limit` (1-100, default 5). The query is passed through to the configured backend, so operators such as `site:domain`, `filetype:pdf`, `intitle:word`, `-term`, and `"exact phrase"` may work when the backend supports them. | EXA_API_KEY or PARALLEL_API_KEY or FIRECRAWL_API_KEY or TAVILY_API_KEY or PERPLEXITY_API_KEY or KEENABLE_API_KEY |
| `web_extract` | Extract content from web page URLs. Returns clean page content in markdown/text (no LLM summarization — fast). Also works with PDF URLs (arxiv papers, documents) — pass the PDF link directly. Pages within the char budget (default 15000) return whole; larger pages return a head+tail window with a footer pointing at the full text saved on disk. Max 5 URLs per call. | EXA_API_KEY or PARALLEL_API_KEY or FIRECRAWL_API_KEY or TAVILY_API_KEY or PERPLEXITY_API_KEY or KEENABLE_API_KEY |

## `x_search` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `x_search` | Search X (Twitter) posts, profiles, and threads using xAI's built-in `x_search` Responses tool. Read-only public X discovery for current discussion, reactions, or claims on public X (not general web pages). Does not post, reply, like, DM, upload media, delete, or inspect the authenticated X account — those need a separate authenticated X API surface (e.g. the `xurl` skill). Off by default — opt in via `hermes tools` → 🐦 X (Twitter) Search. Schema is only registered when xAI credentials are configured (check_fn-gated). | XAI_API_KEY **or** xAI Grok OAuth (SuperGrok / Premium+) login |

## `tts` toolset

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `text_to_speech` | Convert text to speech audio. Returns a MEDIA: path that the platform delivers as a voice message. On Telegram it plays as a voice bubble, on Discord/WhatsApp as an audio attachment. In CLI mode, saves to ~/voice-memos/. Voice and provider… | — |

## `discord` toolset

Registered on the `hermes-discord` platform toolset (gateway only). Uses the same bot token as the messaging adapter.

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `discord` | Read and participate in a Discord server. Actions include `search_members`, `fetch_messages`, `send_message`, `react`, `fetch_channel`, `list_channels`, and more. | `DISCORD_BOT_TOKEN` |

## `discord_admin` toolset

Registered on the `hermes-discord` platform toolset. Moderation actions require the bot to hold the matching Discord permissions.

| Tool | Description | Requires environment |
|------|-------------|----------------------|
| `discord_admin` | Manage a Discord server via the REST API: list guilds/channels/roles, create/edit/delete channels, manage role grants, timeouts, kicks, and bans. | `DISCORD_BOT_TOKEN` + bot permissions |

