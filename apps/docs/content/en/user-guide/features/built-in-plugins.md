---
sidebar_position: 12
sidebar_label: "Built-in Plugins"
title: "Built-in Plugins"
description: "Plugins shipped with Hermes Agent that run automatically via lifecycle hooks — disk-cleanup and friends"
---

# Built-in Plugins

Hermes ships a small set of plugins bundled with the repository. They live under `<repo>/plugins/<name>/` and load automatically alongside user-installed plugins in `~/.hermes/plugins/`. They use the same plugin surface as third-party plugins — hooks, tools, slash commands — just maintained in-tree.

See the [Plugins](./plugins.md) page for the general plugin system, and [Build a Hermes Plugin](../../developer-guide/plugins/index.md) to write your own.

## How discovery works

The `PluginManager` scans four sources, in order:

1. **Bundled** — `<repo>/plugins/<name>/` (what this page documents)
2. **User** — `~/.hermes/plugins/<name>/`
3. **Project** — `./.hermes/plugins/<name>/` (requires `HERMES_ENABLE_PROJECT_PLUGINS=1`)
4. **Pip entry points** — `hermes_agent.plugins`

On name collision, later sources win — a user plugin named `disk-cleanup` would replace the bundled one.

`plugins/memory/` and `plugins/context_engine/` are deliberately excluded from bundled scanning. Those directories use their own discovery paths because memory providers and context engines are single-select providers configured through `hermes memory setup` / `context.engine` in config.

## Bundled plugins are opt-in

Bundled plugins ship disabled. Discovery finds them (they appear in `hermes plugins list` and the interactive `hermes plugins` UI), but none load until you explicitly enable them:

```bash
hermes plugins enable disk-cleanup
```

Or via `~/.hermes/config.yaml`:

```yaml
plugins:
  enabled:
    - disk-cleanup
```

This is the same mechanism user-installed plugins use. Bundled plugins are never auto-enabled — not on fresh install, not for existing users upgrading to a newer Hermes. You always opt in explicitly.

To turn a bundled plugin off again:

```bash
hermes plugins disable disk-cleanup
# or: remove it from plugins.enabled in config.yaml
```

## Currently shipped

The repo ships these bundled plugins under `plugins/`. All are opt-in — enable them via `hermes plugins enable <name>`.

| Plugin | Kind | Purpose |
|---|---|---|
| `disk-cleanup` | hooks + slash command | Auto-track ephemeral files and clean them on session end |
| `spend-reserve` | llm_execution + auxiliary_execution middleware, CLI command | Local spend allowance: books each model call's estimated cost before it runs, keeps money set aside for named scheduled jobs, limits one run with its subagents and retries |
| `security-guidance` | hooks | Pattern-match dangerous code on `write_file`/`patch` and append a security warning (or block) — 25 rules (Apache-2.0 fork of Anthropic's `claude-plugins-official` patterns) |
| `image_gen/openai` | image backend | OpenAI GPT Image 2 and 2.5 Flare/Sunburst generation and editing (API key) |
| `image_gen/openai-codex` | image backend | OpenAI image generation via Codex OAuth |
| `image_gen/xai` | image backend | xAI `grok-2-image` backend |
| `hermes-achievements` | dashboard tab | Steam-style collectible badges generated from your real Hermes session history |
| `kanban/dashboard` | dashboard tab | Kanban board UI for the multi-agent dispatcher — tasks, comments, fan-out, board switching. See [Kanban Multi-Agent](./kanban.md). |

Memory providers (`plugins/memory/*`) and context engines (`plugins/context_engine/*`) are listed separately on [Memory Providers](./memory-providers.md) — they're managed through `hermes memory` and `hermes plugins` respectively. The full per-plugin detail for the two long-running hooks-based plugins follows.

### disk-cleanup

Auto-tracks and removes ephemeral files created during sessions — test scripts, temp outputs, cron logs, stale chrome profiles — without requiring the agent to remember to call a tool.

**How it works:**

| Hook | Behaviour |
|---|---|
| `post_tool_call` | When `write_file` / `terminal` / `patch` creates a file matching `test_*`, `tmp_*`, or `*.test.*` inside `HERMES_HOME` or `/tmp/hermes-*`, track it silently as `test` / `temp` / `cron-output`. | <!-- no-tmp: ok — documents the plugin's scope guard -->
| `on_session_end` | If any test files were auto-tracked during the turn, run the safe `quick` cleanup and log a one-line summary. Stays silent otherwise. |

**Deletion rules:**

| Category | Threshold | Confirmation |
|---|---|---|
| `test` | every session end | Never |
| `temp` | >7 days since tracked | Never |
| `cron-output` | >14 days since tracked | Never |
| empty dirs under HERMES_HOME | always | Never |
| `research` | >30 days, beyond 10 newest | Always (deep only) |
| `chrome-profile` | >14 days since tracked | Always (deep only) |
| files >500 MB | never auto | Always (deep only) |

**Slash command** — `/disk-cleanup` available in both CLI and gateway sessions:

```
/disk-cleanup status                     # breakdown + top-10 largest
/disk-cleanup dry-run                    # preview without deleting
/disk-cleanup quick                      # run safe cleanup now
/disk-cleanup deep                       # quick + list items needing confirmation
/disk-cleanup track <path> <category>    # manual tracking
/disk-cleanup forget <path>              # stop tracking (does not delete)
```

**State** — everything lives at `$HERMES_HOME/disk-cleanup/`:

| File | Contents |
|---|---|
| `tracked.json` | Tracked paths with category, size, and timestamp |
| `tracked.json.bak` | Atomic-write backup of the above |
| `cleanup.log` | Append-only audit trail of every track / skip / reject / delete |

<!-- no-tmp: ok — documents the plugin's scope guard -->
**Safety** — cleanup only ever touches paths under `HERMES_HOME` or `/tmp/hermes-*`. Windows mounts (`/mnt/c/...`) are rejected. Well-known top-level state dirs (`logs/`, `memories/`, `sessions/`, `cron/`, `cache/`, `skills/`, `plugins/`, `disk-cleanup/` itself) are never removed even when empty — a fresh install does not get gutted on first session end. User project trees (`workspace/`, `projects/`, `plans/`, `home/`) are never tracked or swept at all: a `test_*.py` or `tmp_*` file inside your project is source code, not scratch. `kanban/` (task attachments and workspaces) is never tracked either, and a tracked *directory* under a protected top level such as `cache/` is never removed — only the files inside it age out.

**Enabling:** `hermes plugins enable disk-cleanup` (or check the box in `hermes plugins`).

**Disabling again:** `hermes plugins disable disk-cleanup`.

### security-guidance

Fast pattern-matched security warnings on file writes. When the agent's `write_file` / `patch` / `skill_manage` calls carry content matching a known-dangerous code pattern — `pickle.load`, `yaml.load` without `SafeLoader`, `eval(`, `os.system`, `subprocess(...,  shell=True)`, JS `child_process.exec`, React `dangerouslySetInnerHTML`, raw `.innerHTML =` / `.outerHTML =` / `document.write`, Node `crypto.createCipher`, AES ECB mode, TLS verification disabled, XXE-prone `xml.etree` / `minidom` parsers, `<script src="//..." >` without SRI, `torch.load` without `weights_only=True`, GitHub Actions `${{ github.event.* }}` injection — the plugin appends a `⚠️ Security guidance` block to the tool's result.

The file is still written. The model reads the warning in the next turn's tool message and can either fix the code or document why the construct is safe in this context. Pattern matching has a non-trivial false-positive rate, which is why warn (not block) is the default.

**Coverage:** 25 rules total, covering unsafe deserialization, command injection, XSS sinks, crypto footguns, XXE, supply-chain (SRI), and CI/CD workflow injection. The pattern data is a verbatim Apache-2.0 fork of [Anthropic's `claude-plugins-official`](https://github.com/anthropics/claude-plugins-official/tree/main/plugins/security-guidance/hooks) — see the plugin's `LICENSE` and `NOTICE` files for attribution.

**Modes:**

| Env var | Effect |
|---|---|
| (unset) | **warn mode** (default) — file is written, warning appended to result |
| `SECURITY_GUIDANCE_BLOCK=1` | **block mode** — write refused, warning returned as the block reason |
| `SECURITY_GUIDANCE_DISABLE=1` | kill switch — plugin loads but does nothing |

**Enabling:** `hermes plugins enable security-guidance` (or check the box in `hermes plugins`).

**Disabling again:** `hermes plugins disable security-guidance`.

**What it does not do (yet):** the upstream Anthropic plugin has two more layers — an LLM diff review on each agent turn that touched files, and an agentic commit-time review that traces data flow across files. Neither is ported. The agent can already run those reviews on demand via `delegate_task`.

### spend-reserve

A local spending allowance for one profile. Every model call books its estimated cost before the provider is called: main-loop calls, subagents, and auxiliary calls (titles, compression, vision, MoA, cache keep-alives). When the call returns, the booking becomes the call's actual cost (from the usage the provider reports). A streamed auxiliary call settles when its stream ends. When the call fails or is stopped, the booking is given back. A booking stays held for as long as the process that made it is running, however long the call takes. A booking left by a process that exited without settling it is given back the next time the ledger is read.

The CLI, the gateway and cron on the same profile share one ledger (`$HERMES_HOME/plugin-data/spend-reserve/ledger.db`). The check and the booking happen in one database transaction, so two calls racing for the last of an allowance cannot both get it, even from different processes.

**Amounts are estimates from the rates you configure.** They are not a provider bill. A reserve keeps part of *your local allowance* for a job; it does not reserve capacity at a provider. When the provider itself is out of quota, the job is held by the provider and the status says so.

```yaml
plugins:
  enabled:
    - spend-reserve
  entries:
    spend-reserve:
      settings:
        daily_usd: 5.00            # today's allowance (local calendar day)
        reserves:                  # set aside for named cron jobs; ad hoc work cannot use it
          morning brief: 1.00
        per_task_usd: 2.00         # one top-level session or cron run, subagents and retries included
        prices:                    # USD per million tokens; model name or the part after the last "/"
          claude-sonnet-4.6: {input: 3.0, output: 15.0}
        allow_unpriced: false      # a model with no rate is held for review
        default_output_tokens: 4096  # output assumed when a request sets no max_tokens
```

Every limit is optional. With none set, the plugin only records spend.

- **Reserves.** A call made for a reserved cron job (by name or id), or by a subagent that job started, draws on that job's reserve first. Any other call is held when it would eat into money still set aside for a reserved job.
- **Per-run limit.** `per_task_usd` counts the whole delegation tree, parallel and background subagents included. A retry is a new booking against the same run, so retrying never resets the limit.
- **Held calls.** A held call never reaches the provider. The agent gets a short reply instead that says why the call was held and shows the allowance, spent, in-flight and set-aside amounts. The reply is built in the shape of whichever API the model is on (chat completions, Anthropic Messages, Responses, Bedrock), so it ends the turn and is never retried or sent to a fallback provider. Cron jobs see that reply as their result. A held subagent is reported to its parent as `status: failed` with `exit_reason: held` and the hold reason in `held_reason` (`daily`, `task`, `reserve` or `unpriced`), the reply as its `error`, so the parent never takes the notice for finished work. Work the subagent did before the hold is kept: its last text as the `summary`, its tool calls in `tool_trace`, and `api_calls` counting only the calls actually sent. A re-dispatched subagent is checked again when it runs, so whether it is held depends on what the run has spent by then.
- **Unknown prices.** A model with no rate under `prices` is held for review while any limit is set, unless `allow_unpriced: true`.
- **Auxiliary calls** (titles, compression, vision, MoA) pass the same check before they are sent and count against the same run. A held auxiliary call fails the way that task fails when its provider is unreachable: the title is skipped, compression falls back, and so on. A stream that reports no usage, or that the caller stops early, counts at its estimate. The status shows how many calls were counted that way. In a MoA turn, a held reference is left out like any failed reference; a held aggregator ends the turn with the held reply, so the references are not run again and no fallback provider is called.
- **Provider out of quota.** A call the provider refuses with HTTP 429 (whatever the message says) gives its booking back and is marked as held by the provider. The status then says a reserved job's local reserve is kept and that provider capacity is not guaranteed.

`hermes spend-reserve status` (add `--json` for the raw snapshot) shows today's allowance, spent, in-flight and set-aside amounts, the auxiliary share of the spend, what each reserved job has used and still has kept, and how many calls were held and why.

**Enabling:** `hermes plugins enable spend-reserve`, then add `settings` as above.

### Langfuse (moved to the plugin catalog)

Langfuse tracing is no longer bundled with Hermes. It ships as the official
[`langfuse`](https://github.com/NousResearch/hermes-official-plugins/tree/main/langfuse) catalog plugin, with the same hooks, `HERMES_LANGFUSE_*`
environment variables and capture modes:

```bash
hermes plugins install langfuse
```

Agents that had `observability/langfuse` enabled get the plugin installed and
enabled automatically by `hermes update` (or on the first start after updating),
and keep tracing to the same Langfuse project. Setup, tuning and capture modes
are documented in the [plugin's README](https://github.com/NousResearch/hermes-official-plugins/tree/main/langfuse).

### Google Meet and Teams meeting pipeline (moved to the plugin catalog)

The Google Meet participant and the Microsoft Teams meeting pipeline are no
longer bundled with Hermes. They ship as the official
[`google-meet`](https://github.com/NousResearch/hermes-official-plugins/tree/main/google-meet)
and [`teams-pipeline`](https://github.com/NousResearch/hermes-official-plugins/tree/main/teams-pipeline)
catalog plugins. Both stay opt-in — install only the one you want:

```bash
hermes plugins install google-meet --enable      # meet_join / meet_status / meet_transcript / meet_leave / meet_say
hermes plugins install teams-pipeline --enable   # Graph-backed Teams meeting summaries
```

Agents that had `google_meet` or `teams_pipeline` enabled get the matching
plugin installed and enabled automatically by `hermes update` (or on the next
agent or gateway start). The old names keep working as aliases in
`plugins.enabled` / `plugins.disabled`. Tool names, the `google_meet` toolset,
the `hermes meet` and `hermes teams-pipeline` commands, the `HERMES_MEET_*` and
`MSGRAPH_*` environment variables, `platforms.teams.extra.meeting_pipeline`
and the stored data (`workspace/meetings/`, `teams_pipeline_store.json`) are
unchanged.

What the `google-meet` plugin sends off the machine: the bot opens the Meet
URL in Playwright's Chromium (Google Meet sees the guest name and the bot's
camera and microphone, which are Chromium's fake devices in transcribe mode);
captions are scraped from the page into a local `transcript.txt` and reach
your model provider only as `meet_transcript` tool output. Realtime mode sends
the `meet_say` text (plus the session instructions and voice) to the OpenAI
Realtime API and plays the returned speech into the call; meeting audio is
never sent to OpenAI. A remote node is reached over a plain WebSocket with a
shared token. The plugin's README has the full list with code references.

Known limitation: Hermes runs `on_session_end` after every agent turn, and the
plugin's hook stops a running bot, so a meeting joined with `meet_join` is left
when that turn ends
([hermes-official-plugins#518](https://github.com/NousResearch/hermes-official-plugins/issues/518)).
Remote nodes run transcribe mode only.

The `hermes-agent[google-meet]` extra is gone: `hermes plugins install
google-meet` installs Playwright and `websockets` itself, and `hermes meet
install` still installs Chromium and the audio tools. The
[Microsoft Graph webhook adapter](../messaging/msgraph-webhook.md) and the
[Teams](../messaging/teams.md) chat platform stay in core; see
[Teams meetings](../messaging/teams-meetings.md) for pipeline setup.

### NeMo Relay native integration (migration note)

NeMo Relay no longer uses a bundled Hermes plugin. Hermes supports it directly, so do not run `hermes plugins enable observability/nemo_relay`.

See the [NeMo Relay guide](../../integrations/nemo-relay.md) for setup, plugin configuration, and trace export.

Configure Relay middleware or exporters through a standard Relay `plugins.toml`. Hermes loads Relay's user configuration (`~/.config/nemo-relay/plugins.toml`) and then its machine-wide system configuration (`/etc/nemo-relay/plugins.toml`, or `%ProgramData%\nemo-relay\plugins.toml` on Windows). Set `HERMES_NEMO_RELAY_PLUGINS_TOML` before starting Hermes only when you want an explicit file to replace the user configuration; the system configuration still has higher precedence. The policy is process-wide for every profile hosted by that Hermes process. Run `hermes doctor` to see which files apply. See the [NeMo Relay observability configuration](https://docs.nvidia.com/nemo/relay/configure-plugins/observability/about) for ATOF, ATIF, and OpenTelemetry options.

The old `HERMES_NEMO_RELAY_ATOF_*` and `HERMES_NEMO_RELAY_ATIF_*` settings no longer configure exporters. When `HERMES_NEMO_RELAY_PLUGINS_TOML` is unset, the gateway warns about remaining legacy variables and `hermes doctor` reports them. Independently discovered Relay user or system exporters still apply.

**Automatic migration.** `hermes update` (and `hermes migrate relay`, or `hermes migrate relay --all-profiles` for every agent home) converts the legacy variables into `<hermes home>/relay-plugins.toml`, sets `HERMES_NEMO_RELAY_PLUGINS_TOML` in that agent's `.env`, and comments the legacy lines out (nothing is deleted). Under a multiplexed gateway every agent home gets its own file. The generated file is validated through Relay before it is written; this is the shape it produces (note the `type = "file"` sink discriminator — a sink without it is rejected):

```toml
version = 1

[[components]]
kind = "observability"
enabled = true

[components.config]
version = 4
enable_full_payloads = false

[components.config.atof]
enabled = true

[[components.config.atof.sinks]]
type = "file"
output_directory = "/home/you/.hermes/telemetry/nemo-relay/atof"
filename = "hermes-atof.jsonl"
mode = "append"

[components.config.atif]
enabled = true
agent_name = "Hermes Agent"
model_name = "unknown"
output_directory = "/home/you/.hermes/telemetry/nemo-relay/atif"
filename_template = "trajectory-{session_id}.json"

[components.config.opentelemetry]
enabled = false
endpoints = []

[components.config.policy]
unknown_component = "warn"
unknown_field = "warn"
unsupported_value = "error"
```

Then add `HERMES_NEMO_RELAY_PLUGINS_TOML=/home/you/.hermes/relay-plugins.toml` to `.env` and restart the gateway.

#### Session-span segmentation (continuous sessions)

Relay exports a span when its scope closes. A continuous gateway session can keep its session span open for days even though each turn span exports normally. Optional segmentation rotates only the session scope at a turn boundary:

```yaml
gateway:
  telemetry:
    session_segments:
      on_compaction: false  # rotate after context compaction
      max_turns: 0          # 0 = unlimited; N = turns per segment
```

| Key | Default | Behavior |
|---|---:|---|
| `on_compaction` | `false` | Rotate after compaction completes, at the next turn boundary. |
| `max_turns` | `0` | Rotate after every N completed turns; `0` disables the cap. |

Both defaults preserve one session scope for the full session. Rotated spans retain the same `session_id` and add `hermes.session.segment` plus `hermes.session.segment_reason` (`compaction` or `max_turns`).

### hermes-achievements

Adds a **Steam-style achievements tab to the dashboard** — 60+ collectible, tiered badges generated from your real Hermes session history. Tool-chain feats, debugging patterns, vibe-coding streaks, skill/memory usage, model/provider variety, lifestyle quirks (weekend and night sessions). Originally authored by [@PCinkusz](https://github.com/PCinkusz) as an external plugin; brought in-tree so it stays in lockstep with Hermes feature changes.

**How it works:**

- Scans your entire `~/.hermes/state.db` session history on the dashboard backend
- Per-session stats are cached by `(started_at, last_active)` fingerprint, so only new or changed sessions re-analyze on subsequent scans
- First-ever scan runs in a background thread — the dashboard never blocks waiting for it, even on databases with thousands of sessions
- Unlock state is persisted to `$HERMES_HOME/plugins/hermes-achievements/state.json`

**Tier progression:** Copper → Silver → Gold → Diamond → Olympian. Each card exposes a "What counts" section listing the exact metric being tracked.

**Achievement states:**

| State | Meaning |
|---|---|
| Unlocked | At least one tier achieved |
| Discovered | Known achievement, progress visible, not yet earned |
| Secret | Hidden until Hermes detects the first related signal in your history |

**API** — routes mount under `/api/plugins/hermes-achievements/`:

| Endpoint | Purpose |
|---|---|
| `GET /achievements` | Full catalog with per-badge unlock state (returns a pending placeholder while the first cold scan is running) |
| `GET /scan-status` | State of the background scanner: `idle` / `running` / `failed`, last duration, run count |
| `GET /recent-unlocks` | Twenty most recently unlocked badges, newest first |
| `GET /sessions/{id}/badges` | Badges earned primarily in one specific session |
| `POST /rescan` | Manual synchronous rescan (blocks; use when the user clicks the rescan button) |
| `POST /reset-state` | Clear unlock history and cached snapshot |

**State files** — live under `$HERMES_HOME/plugins/hermes-achievements/`:

| File | Contents |
|---|---|
| `state.json` | Unlock history: which badges you've earned and when. Stable across Hermes updates. |
| `scan_snapshot.json` | Last completed scan payload (served immediately on dashboard load) |
| `scan_checkpoint.json` | Per-session stats cache keyed by fingerprint (makes warm rescans fast) |

**Performance notes:**

- Cold scan on ~8,000 sessions takes a few minutes. It runs in a background thread on first dashboard request; the UI sees a pending placeholder and polls `/scan-status`.
- **Incremental results during a cold scan** — the scanner publishes a partial snapshot every ~250 sessions so each dashboard refresh shows more badges unlocked as the scan progresses. No minute-long stare at zeros.
- Warm rescan reuses per-session stats for every session whose `started_at` + `last_active` fingerprint matches the checkpoint — completes in seconds even on large histories.
- The in-memory snapshot TTL is 120s; stale requests serve the old snapshot immediately and kick a background refresh. You never wait on a spinner just because TTL expired.

**Enabling:** Nothing to enable — `hermes-achievements` is a dashboard-only plugin (no lifecycle hooks, no model-visible tools). It auto-registers as a tab in `hermes dashboard` on first launch. The `plugins.enabled` config only gates lifecycle/tool plugins; dashboard plugins are discovered purely via their `dashboard/manifest.json`.

**Opting out:** Delete or rename `plugins/hermes-achievements/dashboard/manifest.json`, or override it with a user plugin of the same name in `~/.hermes/plugins/hermes-achievements/` that ships no dashboard. The plugin's state files under `$HERMES_HOME/plugins/hermes-achievements/` survive — reinstalling preserves your unlock history.

## Adding a bundled plugin

Bundled plugins are written exactly like any other Hermes plugin — see [Build a Hermes Plugin](../../developer-guide/plugins/index.md). The only differences are:

- Directory lives at `<repo>/plugins/<name>/` instead of `~/.hermes/plugins/<name>/`
- Manifest source is reported as `bundled` in `hermes plugins list`
- User plugins with the same name override the bundled version

A plugin is a good candidate for bundling when:

- It has no optional dependencies (or they are already in the declared `all` extra)
- The behaviour benefits most users and is opt-out rather than opt-in
- The logic ties into lifecycle hooks that the agent would otherwise have to remember to invoke
- It complements a core capability without expanding the model-visible tool surface

Counter-examples — things that should stay as user-installable plugins, not bundled: third-party integrations with API keys, niche workflows, large dependency trees, anything that would meaningfully change agent behaviour by default.
