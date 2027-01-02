---
sidebar_position: 8
title: "Memory Provider Plugins"
description: "How to build a memory provider plugin for Hermes Agent"
---

# Building a Memory Provider Plugin

:::caution[Legacy native API]
`ctx.register_memory_provider` is deprecated for Python plugins. Use `plugin.memory(factory)` with [`MemoryProvider`](./plugins/sdk/providers.md#memory-provider) and the [memory types](./plugins/sdk/memory.md); start with the [Python SDK guide](./plugins/sdk-guide.md).
Starting January 31, 2027, plugin catalog CI rejects Python plugins that still use it. [Migrate now](./plugins/sdk-guide.md#migrate-a-native-plugin).
:::

Memory provider plugins give Hermes Agent persistent, cross-session knowledge beyond the built-in MEMORY.md and USER.md. This guide covers how to build one.

:::tip
Memory providers are one of two **provider plugin** types. The other is [Context Engine Plugins](./context-engine-plugin.md), which replace the built-in context compressor. Both follow the same pattern: single-select, config-driven, managed via `hermes plugins`.
:::

## Installation Layouts

Hermes discovers memory providers from four sources, in this precedence order:

| Source | Location | Notes |
|---|---|---|
| Bundled | `plugins/memory/<name>/` | Ships with Hermes. Closed to new providers — see [CONTRIBUTING](https://github.com/NousResearch/hermes-agent/blob/main/CONTRIBUTING.md). |
| User | `$HERMES_HOME/plugins/<name>/` | Dropped in by the user, per agent. |
| Project | `./.hermes/plugins/<name>/` | Opt-in via `HERMES_ENABLE_PROJECT_PLUGINS=1`. |
| Package | `hermes_agent.memory_providers` entry point | Distribution supplied by the installation owner; nothing to copy. |

Earlier sources win on a name collision, so a directory dropped into a working
tree can never shadow a shipped provider.

:::note
This is the reverse of the general plugin system's later-wins order. A memory
provider is activated by *name* (`memory.provider`), so shadowing would
silently redirect the agent's memory rather than merely override a tool.
:::

Discovery only *enumerates* — it never imports a provider. Nothing runs until the
provider is turned on: `memory.provider` or `plugins.enabled` names it, and
`plugins.disabled` does not. Until then `hermes memory status`, the setup picker, the
dashboard and Desktop list it from its manifest `description` and do not run its
`external_dependencies` checks, so give it a clear one-line description. Naming one
provider (picking it, `hermes memory setup <name>`, opening its settings) loads and
checks that one.

Entry-point discovery does not install packages. Do not inject a provider into
Hermes's selected environment with pip. On PM-managed installations, ship a
directory provider with declared Python dependencies; plugin admission and
`hermes memory setup` prepare them through PM before use. Owner-managed builds
(such as Nix) can include an entry-point distribution declaratively.

CLI and dashboard setup share candidate preparation. PM includes the provider's
`pyproject.toml` or legacy `pip_dependencies` / `python_dependencies` alongside
the active plugin union; an importable module does not bypass declared version
constraints. Dashboard readiness checks the same inputs without installing
anything. A successful preparation may require restarting Hermes before the
running process can use the selected dependency generation. External sidecar
checks and setup commands remain separate from the Python union.

### Directory Provider

A directory provider lives in `plugins/memory/<name>/` when bundled with
Hermes, in `$HERMES_HOME/plugins/<name>/` when installed by a user, or in
`./.hermes/plugins/<name>/` for a project-local one:

```
plugins/memory/my-provider/
├── __init__.py      # MemoryProvider implementation + register() entry point
├── plugin.yaml      # Metadata (name, description, hooks)
└── README.md        # Setup instructions, config reference, tools
```

### Packaged Provider

A pip-installed provider publishes an entry point in the
`hermes_agent.memory_providers` group. The entry-point name is the provider
name users select in `memory.provider`; its value points to the provider's
`register(ctx)` function:

```toml title="pyproject.toml"
[project.entry-points."hermes_agent.memory_providers"]
my-provider = "my_provider:register"
```

Point the entry point at the **package**, or at a `register(ctx)` inside it, and
keep your implementation, skills, and other resources in the normal Python
package layout. No copy under `$HERMES_HOME/plugins/` is required.

A package entry point gets everything a directory install does, including the
two files Hermes reads from disk rather than importing — `config_schema.py`
(the dashboard config panel) and `cli.py` (your `hermes <provider>`
subcommands). Both are found next to your package's `__init__.py`, so point the
entry point at a package rather than a single module if you ship either.

## The MemoryProvider ABC

Your plugin implements the `MemoryProvider` abstract base class from `agent/memory_provider.py`:

```python
from agent.memory_provider import MemoryProvider
from agent.secret_scope import get_secret

class MyMemoryProvider(MemoryProvider):
    @property
    def name(self) -> str:
        return "my-provider"

    def is_available(self) -> bool:
        """Check if this provider can activate. NO network calls."""
        return bool(get_secret("MY_API_KEY"))

    def initialize(self, session_id: str, **kwargs) -> None:
        """Called once at agent startup.

        kwargs always includes:
          hermes_home (str): Active HERMES_HOME path. Use for storage.
        """
        self._api_key = get_secret("MY_API_KEY") or ""
        self._session_id = session_id

    # ... implement remaining methods
```

### Initialization context

`AIAgent` passes session context through `MemoryManager.initialize_all()` to
`initialize(session_id, **kwargs)`. Accept `**kwargs` and tolerate missing optional
fields; callers may initialize a provider without an agent or a session database.

| Keyword | Meaning |
|---|---|
| `hermes_home` | Active agent's storage directory. |
| `platform` | Session surface, such as `cli`, `gui`, `acp`, or `telegram`. |
| `session_title` | Stored session title, when available. A display label is not necessarily a user-selected identity. |
| `session_title_source` | Stored title provenance, when available: `derived`, `llm`, or `user`. Automatic sources must not be mistaken for explicit identity overrides; missing provenance retains a provider's legacy behavior. The values are `persistence.conversation.sessions.TitleSource`. |
| `cwd` | Non-empty logical workspace supplied as `AIAgent(cwd=...)`, available before provider initialization. Omitted for `None` or an empty string. |
| `gateway_session_key` | Stable messaging-chat identity for per-chat session isolation. |
| `user_id`, `user_id_alt`, `user_name`, `chat_id` | Gateway identity fields, included when present. |
| `agent_identity` | Active agent name, when available. |
| `resumed` | `True` when an earlier turn of this session id ran (the agent continues a stored transcript: `--resume`, a gateway chat after a restart, a reopened Desktop/TUI session). `False` for a new session id: a subagent, a cron run, a fresh chat. A `/branch` child seeded with copied history is `True`. A mid-process `/resume` arrives through `on_session_switch()` instead. |
| `message_count` | Messages already stored for this session id. On TUI/Desktop it can include the prompt being submitted, so a fresh chat may report `1` with `resumed` `False`. |
| `agent_workspace`, `agent_context` | Runtime agent scope. `agent_workspace` is `hermes`; `agent_context` is `cron` for scheduler runs, `subagent` for `delegate_task` children, `flush` for the gateway's temporary compaction agents (session hygiene and manual `/compress`), else `primary` — skip automatic writes for the non-primary values. A `flush` agent runs no turns and carries the conversation's own `platform` and gateway identity; it loads the provider only for `compression.checkpoint_required`, so a checkpoint provider must still honor `on_pre_compress(require_checkpoint=True)` there. A provider that opts in to keeping cron turns still never sees a run that delivered nothing: when the job's final reply is `[SILENT]` (or empty), the host skips that run's `sync_turn`, `queue_prefetch` and `on_session_end`. |
| `status_callback`, `warning_callback` | `callable(text)` on the interactive local surfaces that render status out-of-band: CLI, TUI and Desktop. Absent on messaging platforms (Telegram, Slack, Discord, …), where each line would arrive as a chat message, and for cron and subagent runs; check before calling. Status lines show as lifecycle status; warnings follow the user's `display.warning_notifications` setting. Safe to call from a background thread; a line emitted from `sync_turn` can land after the reply. |
| `notice_callback` | Call once with an `AgentNotice` (`agent.credits_tracker.AgentNotice`) when the provider pauses or degrades for the session — out of credits, rejected credential. Passed by every `AIAgent` build (read with `kwargs.get` and guard for `None`: older Hermes omits it, and a direct `MemoryManager.initialize_all()` call may too). It resolves against the active driver's notice sink at call time; emissions are not buffered, so a notice fired while no sink is attached is dropped. Gateway surfaces wire the sink per turn after the build — mid-session degradations are delivered, an emit during `initialize()` itself is not. Under `plugins.isolation: host` the callback crosses as a callable reference and behaves the same; a callback whose receiver is gone (a superseded turn) no-ops. |

Read optional keys with `kwargs.get(...)`; older Hermes versions omit the newer ones (`resumed`,
`message_count`).

`on_turn_start(turn_number, message, **kwargs)` receives `model` (the turn's primary model id at
turn start; `""` when unset, a preset name under mixture-of-agents) and the turn's author:
`author_id`, `author_name`, `author_is_bot`. Declare only the keywords you need; the manager passes
a provider only the ones its signature accepts.

It also receives `previous_message`: the text of the person's last message before this turn, taken
from the transcript Hermes holds (`""` on a first turn, or when that message was image-only). Known
runtime rows in the user role are skipped (continue nudges, task-list snapshots, single
background-process completion and watch-match notices, compaction summaries, mid-turn `/steer`
messages), a gateway timestamp prefix is removed, and the value is secret-scrubbed like `message`.
On a turn with an image, Hermes appends recalled memory and plugin or gateway notes to the message as
text; `previous_message` is the turn's own text, without them. It
is best-effort: an image turn stored by an older Hermes, or one that repair or compaction later merged
with another turn, still carries its plugin and gateway notes, and
other runtime notices a gateway replays after a restart (a cron delivery, a process
heartbeat, a watch-disabled or batched-completion notice) can still come through. A process
that resumed a session (`hermes chat --resume`, a gateway after a restart) never ran the previous
turn's end, so a provider that prepares recall in `queue_prefetch()` can redo that work from it, even
when it stores no transcript of its own. Older Hermes omits it: read it with `kwargs.get`.

Do not assume `os.getcwd()` identifies the conversation's workspace: one Desktop
or gateway backend can serve several sessions. If `cwd` is absent and directory
routing is needed, `agent.runtime_cwd.resolve_agent_cwd()` honors the session cwd
context, then scoped `terminal.cwd` (carried internally as `TERMINAL_CWD`), then
the launch directory. Construction-time workspace metadata does not require
changing the process cwd or rebuilding an existing conversation's system prompt.

Desktop/TUI workspace changes synchronize the live agent's `session_cwd` through
`tui_gateway/session_workdir.py::_register_session_cwd`, including when a deferred
agent is attached after a workspace move. This lets a first or restarted Codex
app-server session use the current workspace instead of its construction-time
cwd. It does not move an already-running Codex thread, reinitialize memory
providers, change an existing Honcho session identity, or invalidate the cached
system prompt. Provider initialization still receives the construction-time
workspace; absent or empty cwd remains unpinned.

## Session history

Implement `bind_store(self, store: MemoryStore)` to receive a read-only session reader
before `initialize` on a primary agent. Import `MemoryStore` from `agent.memory_provider`.
`store.recent(20)` looks at the most recent 20 active rows of the current session and returns
user and assistant text in chronological order. Each `MemoryMessage` has `role` and `text`.
Tool output, structured content and display-only rows are excluded. The host applies the same
redaction as for other memory callbacks. The limit must be between 1 and 100.

The reader follows session switches. A missing store, a different profile or a closed
manager yields no rows. Do not keep the reader across initializations.

## Required Methods

### Core Lifecycle

| Method | When Called | Must Implement? |
|--------|-----------|-----------------|
| `name` (property) | Always | **Yes** |
| `is_available()` | Agent init, before activation | **Yes** — no network calls |
| `initialize(session_id, **kwargs)` | Agent startup | **Yes** |
| `get_tool_schemas()` | After init, for tool injection | **Yes** |
| `handle_tool_call(tool_name, args, **kwargs)` | When agent uses your tools | **Yes** (if you have tools) |

### Config

| Method | Purpose | Must Implement? |
|--------|---------|-----------------|
| `get_config_schema()` | Declare config fields for `hermes memory setup` | **Yes** |
| `save_config(values, hermes_home)` | Write non-secret config to native location | **Yes** (unless env-var-only) |

### Optional Hooks

| Method | When Called | Use Case |
|--------|-----------|----------|
| `system_prompt_block()` | System prompt assembly | Static provider info |
| `prefetch(query, *, session_id="")` | Before each API call | Return recalled context |
| `queue_prefetch(query, *, session_id="")` | After each turn | Pre-warm for next turn |
| `sync_turn(user, assistant, *, session_id="", messages=None)` | After each completed turn | Persist conversation |
| `on_session_end(messages)` | Conversation ends | Final extraction/flush |
| `on_pre_compress(messages)` | Before context compression | Save insights before discard |
| `on_memory_write(action, target, content, metadata=None)` | Built-in memory writes | Mirror to your backend |
| `shutdown()` | Process exit | Clean up connections |
| `on_profile_created(profile_name, hermes_home)` | An agent selecting your provider was created (a clone carries `memory.provider`), from the CLI, dashboard or Desktop | Per-agent state: a peer, a host entry |
| `on_profile_renamed(old_name, new_name, hermes_home)` | That agent was renamed (`hermes_home` is the new directory) | Re-key state stored under the old name |

The two agent hooks run on an uninitialized instance with that agent's home and its own
secrets bound: its `.env` plus its configured secret sources (1Password and the like). A key it
lacks reads as unset: the caller's environment is never used. An exception (`SystemExit` included) is logged and never fails the create or rename. They run inside the
create/rename request on every surface, so do network work on a background thread. Under
`plugins.isolation: host` they run in a plugin host of their own, separate from the agent's shared host
and stopped when they return, so module-level state from the shared host's import isn't visible to them.

For native `replace` and `remove`, `metadata["previous_content"]` contains the full
entry selected under the native-store lock. Notifications are emitted only after
the complete write or batch succeeds. Batch notifications preserve operation order;
each operation's previous content reflects earlier operations in that batch.
`old_text` is the caller's search text, not the identity of the changed entry.
Older Hermes versions can omit `previous_content`. Providers that require exact
identity should skip destructive mirroring when it is absent.

An add whose entry is already in the store changes nothing and is not sent, so
repeating the same write reaches your provider once. Staged (awaiting approval)
and refused writes are never sent. `metadata["scope_version"]` is a content hash
of the target's committed entries after the write: identical content has the
same version in every process. A provider that consolidates in the background
can record versions with `agent.memory_provider.CommittedScopeVersions`:

```python
self.versions.note(target, metadata["scope_version"])   # in on_memory_write
examined = self.versions.pending()                       # before a review
...                                                      # review those scopes
self.versions.mark_examined(examined)                    # after it succeeds
```

`mark_examined` clears only the versions that review saw. A scope written again
while the review ran stays pending for the next one.

### Oversized prefetch results

External `prefetch()` results are returned in full by default, preserving the
provider's relevance-ranked recall, up to a safety ceiling of 100,000 characters
(or 10× `hooks.output_spill.max_chars` when that is set and more) above which they
still spill. Keep your own recall budget well under that. To opt into spilling oversized results for
the active agent, set:

```yaml
memory:
  prefetch_spill_enabled: true  # default: false
```

When enabled, results above `10,000` characters (or above
`hooks.output_spill.max_chars` when it is set) are written to a private spill file and replaced
with the configured head/tail preview plus its path. The default preview keeps
only the first and last `500` characters; the model must read the file to recover
the middle. Results at or below the threshold remain unchanged.

The shared `hooks.output_spill` preview lengths and directory still apply, and
`hooks.output_spill.enabled: false` disables spilling even with memory opt-in.
Both settings are snapshotted when the external provider is registered; restart
Hermes to apply changes to existing sessions. Built-in memory and normal
plugin-hook spilling are unaffected. See
[Plugins — oversized-context spill](./plugins/index.md#oversized-context-spill).

### Recall the model can already see

A prefetched block rides the user turn it was injected into and is replayed with that turn on every
later request, until compression drops or summarizes it. So before injecting, Hermes leaves out any
fact that a recall block the next request still sends already shows. A fact is a bullet (`- text`)
together with every indented line beneath it (details, provenance, a loose list's indented line),
under **the same heading path**: every non-bullet line at column 0 above it in your block (headings,
labels, prose). A changed detail, the same bullet under another parent heading, or a nested child
moved under another parent by indentation alone is a new fact (indentation counts relative to the
bullet). Only blocks Hermes itself injected count as visible: a recall block a user pasted into a
message, typed into an image turn or that a release before this rule wrote is never a reason to leave
a fact out, though any such block showing a different fact still makes earlier copies stale. That
includes a block quoted in the message being answered, which the request sends after every earlier
copy. Visible means visible in the request that is sent: on a Codex Responses route that replays a
native compaction checkpoint, only blocks after the newest checkpoint count, because older user rows
are kept only within a retention budget. When a later request of the turn needs a fact the turn start
left out, it goes into the turn's own memory block, which is rewritten as the one block full injection would
send; the user's text and plugin context keep their bytes. The memory block comes after the user's text and any
`pre_llm_call` plugin context, so a memory-like fence a plugin returns never reads as the newest value; on an
image or other multi-part turn, the saved-memory change note follows it as its own part. If native compaction
must cut that message, it keeps the user's text and as much plugin context (and note) as it would otherwise
keep, and the memory block whole.
Nothing is injected when every fact and heading of the new block is already visible. A fact is only
left out while it is still the latest word: if a later block shows a fact your provider no longer
returns (a possible correction), the earlier facts are injected again, so a value that changes back
appears at the end of the conversation. Return the same text for the same fact and a corrected fact
as changed text: a changed fact always passes, and an unchanged one comes back once the turn that
showed it is compressed away or no longer replayed. Multimodal turns and context engines that
override `select_context()` always receive the full recall.

### Recall outcomes

Each `prefetch_all()` records one content-free reason per provider, readable as
`MemoryManager.recall_outcomes()` and logged once per turn as an INFO line in `agent.log`
(`Memory recall outcome: <provider>=<code>`): `recalled`, `no_match` (your `prefetch()` returned
nothing), `truncated` (cut by the spill cap), `timed_out`, `skipped_stuck` (an earlier call is
still running), `failed` (your `prefetch()` raised) or `refused` (the caller is not the agent your
instance is bound to). A turn with no semantic signal ("thanks", "continue", or a bare `/skill`
invocation with no instruction) asks no provider and logs `skipped` (`refused` for a non-owner). A turn whose first request carries no recall the model lacks logs `already_visible`;
otherwise the recall indicator is shown, once, as that request goes out.
The line never carries the query, the recalled text or a count of what was left out.

## Pre-Compress Checkpoints (fail-closed)

`on_pre_compress()` is best-effort by default: if your provider raises, the
host logs the failure and compression proceeds. That is the right default for
insight extraction — and the wrong one for a provider whose job is to archive
transcript evidence to a durable store *before* the lossy rewrite. For that
case the host offers an opt-in checkpoint contract (API v2):

```python
from agent.memory_provider import MemoryProvider

class MyArchivingProvider(MemoryProvider):
    # Opt in: every successful on_pre_compress() return means the durable
    # checkpoint is committed. Raise on any failure — do not return partial
    # success. Version 1 (the inherited default) is the implicit historical
    # contract: best-effort semantics, raw message list.
    pre_compress_checkpoint_api_version = 2

    def on_pre_compress(self, messages, *, require_checkpoint=False):
        # require_checkpoint mirrors the operator's checkpoint_required
        # setting: True means a raise here blocks the lossy rewrite.
        ids = self._archive(messages)   # must be durable before returning
        return f"checkpoint: {ids}"     # forwarded into the summary prompt
```

Operators enable enforcement per deployment:

```yaml
compression:
  checkpoint_required: true   # default: false
```

With the gate on, compression **fails closed** before any lossy rewrite unless
an active provider advertising the API completed its checkpoint: the
uncompressed transcript is preserved, the compaction attempt errors with
`BLOCKED_MISSING_PREREQUISITE`, and it can be retried once your store
recovers. With the gate off (default), nothing changes for existing providers.

None of the providers bundled with Hermes advertise checkpoint API v2 — the
contract is opt-in and exists for third-party archiving providers. Enabling
`checkpoint_required` without one therefore blocks every compression attempt
(manual and automatic): agent init logs a warning naming the active provider,
and each refusal names `compression.checkpoint_required` as the key to disable.

The gate binds to every compaction authority the host runs, not just the
Hermes summarizer: server-side native compaction (`compression.codex_responses_native`)
is suppressed while the gate is armed, the
proactive tool-result prune (`compression.proactive_prune_tokens`) is
suppressed at its call site (off by default, so a default install has nothing
to suppress there), and the `codex_app_server` API mode is refused at agent
init — the codex agent compacts its own thread with no truthful
pre-compaction boundary, so a required checkpoint cannot be guaranteed there.
A plugin context engine's `compress()` is covered too: the host calls
`on_pre_compress()` before it. Not covered: a plugin context engine that
removes or rewrites host-transcript messages outside `compress()` (from
`on_turn_complete()`, say). The host cannot checkpoint that path and does not
refuse such an engine yet.

### Forks under an armed gate

Hermes runs a second agent without a provider in four places (delegated
subagents, the curator pass, the batch runner, the Feishu comment responder). With the gate off they stay provider-less. With
`checkpoint_required` armed such a fork arms the same gate and would fail its
first compaction with `BLOCKED_MISSING_PREREQUISITE`, so it loads the
configured provider, initialized with `agent_context="subagent"` (`platform`,
plus `parent_session_id` where the fork has a parent session, tells the shapes
apart). The detached review and `/btw` forks are different:
they persist nothing, so the gate does not apply to them. Two consequences:

- **One `initialize()` per fork** — a round trip per spawn for a
  network-backed store.
- **Fork transcripts reach the archive** through `on_pre_compress()`.

The fork's prompt stays as it was with `skip_memory=True`: the built-in
MEMORY.md/USER.md store is not loaded for `agent_context="subagent"`, unless
the fork requests the `memory` toolset (then it gets the store, gate or no
gate).

The host keeps everything else off for `agent_context="subagent"`, whether or
not your provider reads the label: no `prefetch()`/`queue_prefetch()`, no
`sync_turn()`, `on_turn_start()`, `on_session_end()` or `on_delegation()`.
`initialize()`, `on_session_switch()` and `on_pre_compress()` still run, so a
checkpoint provider must save on `on_pre_compress()` regardless of how it
scopes non-primary writes — skipping it there either breaks the checkpoint
contract (success without a save) or kills the fork at its first compaction.

What your provider receives depends on its declared API version. Version 1
providers (the implicit default — every pre-existing provider) keep the
historical raw-message contract, after Hermes removes host-only display data
such as a withheld prompt and a plugin card's text/directive. Version 2
checkpoint providers receive normalized direct evidence instead, with the
same host-only display data removed:
user/assistant text rows only — tool results, system messages, the
`tool_calls` payload of assistant messages (their prose is kept), and prior
compaction summaries are filtered host-side. Prior summaries are recognized
via a persistent `_compressed_summary` message marker that survives process
restarts, so a resumed session never feeds derivative summaries back into
your archive.

**Checkpoints must be idempotent.** After a fail-closed block, the next
compaction attempt calls `on_pre_compress()` again with the same transcript —
and a transcript that grew only slightly produces largely overlapping
evidence. Key your archive writes by content (for example a transcript
digest) and upsert, so retries and overlaps deduplicate instead of
accumulating duplicate archives.

Contract tests: `tests/agent/test_pre_compress_checkpoint_contract.py`.

## Setup UX — what a standalone provider keeps

Every setup surface Hermes gives a bundled provider is driven by files in the provider's
own directory, so a provider installed from the plugin catalog keeps all of them:

| Surface | What the provider ships |
|---|---|
| Desktop → Capabilities → Tools → Memory (config panel) | `config_schema.py` (below) |
| `hermes memory setup` wizard | `get_config_schema()` declares the fields the wizard prompts for, `save_config(config, hermes_home)` persists them, `post_setup(hermes_home, config)` runs afterwards for anything interactive (OAuth, first sync); `get_status_config()` feeds `hermes memory status` |
| `hermes <provider> …` subcommands | `cli.py` with `register_cli(subparser)` ([Adding CLI Commands](#adding-cli-commands)) |
| Python dependencies | `pyproject.toml` `[project] dependencies` (or `python_dependencies` in `plugin.yaml`); installed under Hermes' own pins at install time and re-applied across `hermes update` |

Your provider's name, `memory.<name>` config section, data directory and tool names are the
contract with existing users. A provider that moves out of core keeps all four; Hermes then
installs the catalog plugin automatically for anyone whose `memory.provider` still names it
(on `hermes update`, and once at agent start when `security.allow_lazy_installs` is on).

## Config Schema

`get_config_schema()` returns a list of field descriptors used by `hermes memory setup`:

```python
def get_config_schema(self):
    return [
        {
            "key": "api_key",
            "description": "My Provider API key",
            "secret": True,           # → written to .env
            "required": True,
            "env_var": "MY_API_KEY",   # explicit env var name
            "url": "https://my-provider.com/keys",  # where to get it
        },
        {
            "key": "region",
            "description": "Server region",
            "default": "us-east",
            "choices": ["us-east", "eu-west", "ap-south"],
        },
        {
            "key": "project",
            "description": "Project identifier",
            "default": "hermes",
        },
    ]
```

Fields with `secret: True` and `env_var` go to `.env`. Non-secret fields are passed to `save_config()`.

:::tip[Minimal vs Full Schema]
Every field in `get_config_schema()` is prompted during `hermes memory setup`. Providers with many options should keep the schema minimal — only include fields the user **must** configure (API key, required credentials). Document optional settings in a config file reference (e.g. `$HERMES_HOME/myprovider.json`) rather than prompting for them all during setup. This keeps the setup wizard fast while still supporting advanced configuration. See the [Supermemory provider](https://github.com/supermemoryai/hermes-supermemory) (a plugin catalog entry) for an example — it only prompts for the API key; all other options live in `supermemory.json`.
:::

### Provider-owned storage

`config_schema.py` imports its types (`ProviderConfigSchema`, `ProviderField`, the `KIND_*` and
`STORAGE_*` constants) from `plugins.memory.config_schema`, the one Hermes module it may import.
It defaults to `storage=STORAGE_FLAT_JSON`: core reads and writes
`$HERMES_HOME/<name>/config.json` for the panel. A provider whose config has its own layout
(several agents in one file, OAuth tokens beside settings) declares `storage=STORAGE_PROVIDER`
and implements two methods; core never opens the file:

```python
def read_config_fields(self, hermes_home: str) -> dict:
    # Stored natives by field key (absent = unset), plus what a blank field resolves to.
    return {"values": {"workspace": "ws1"}, "placeholders": {"aiPeer": "hermes_coder"}}

def write_config_fields(self, values: dict, hermes_home: str) -> None:
    # Only submitted keys; None clears one. Non-blank secrets arrive here too; core saves them to
    # .env under env_key only after this returns. Raise ValueError (a subclass such as
    # json.JSONDecodeError counts) to refuse the save (shown as a 400), e.g. when your file does not parse.
    ...
```

Declaring `storage=STORAGE_PROVIDER` without `write_config_fields` makes a save return 501; a
provider that fails to load returns 503; an unknown `storage` value shows no panel and refuses saves.

## Save Config

```python
def save_config(self, values: dict, hermes_home: str) -> None:
    """Write non-secret config to your native location."""
    import json
    from pathlib import Path
    config_path = Path(hermes_home) / "my-provider.json"
    config_path.write_text(json.dumps(values, indent=2))
```

For env-var-only providers, leave the default no-op.

## Plugin Entry Point

```python
def register(ctx) -> None:
    """Called by the memory plugin discovery system."""
    ctx.register_memory_provider(MyMemoryProvider())
```

A provider may also expose read-only skills from the same callback. Skills are
qualified by the entry-point name and are loaded only when that memory provider
is active:

```python
from pathlib import Path

SKILLS_DIR = Path(__file__).parent / "skills"

def register(ctx) -> None:
    ctx.register_memory_provider(MyMemoryProvider())
    ctx.register_skill(
        "maintenance",
        SKILLS_DIR / "maintenance" / "SKILL.md",
        "Maintain the provider's memory store",
    )
```

With the `my-provider` entry point active, the skill is available as
`my-provider:maintenance` through `skill_view()`.

## plugin.yaml

```yaml
name: my-provider
version: 1.0.0
description: "Short description of what this provider does."
hooks:
  - on_session_end    # list hooks you implement
```

## Threading Contract

**Reads and writes can overlap for the same session.** Hermes can call `prefetch()` on a `memory-prefetch-*` thread while `sync_turn()` is still running on a `mem-sync` worker. Protect shared state even within one instance.

The gateway releases an evicted agent in the background. Its replacement can start reading the same store while the old agent drains pending writes. For example, two providers initialized on the same worker thread might get the same cached database connection. A separate lock on each provider cannot protect that connection. Use a connection per operation or a thread-safe pool, and ensure that shutting down one instance cannot close a connection the other is using.

**`sync_turn()` MUST be non-blocking.** If your backend has latency (API calls, LLM processing), run the work in a daemon thread — spawned with `agent.memory_provider.spawn_context_thread`, never a bare `threading.Thread`. Agent isolation (the active `HERMES_HOME`, the per-turn secret scope) lives in `contextvars`, and a plain thread starts with an empty context: under multiplexed agents it would silently write into the *default* agent's store, and `get_secret()` fails closed there.

```python
from agent.memory_provider import spawn_context_thread

def sync_turn(self, user_content, assistant_content, *, session_id="", messages=None):
    def _sync():
        try:
            self._api.ingest(user_content, assistant_content, session_id=session_id, messages=messages)
        except Exception as e:
            logger.warning("Sync failed: %s", e)

    if self._sync_thread and self._sync_thread.is_alive():
        self._sync_thread.join(timeout=5.0)
    self._sync_thread = spawn_context_thread(_sync, name="myprovider-sync")
    self._sync_thread.start()
```

The same applies to prefetch and writer threads. Small JSON config sidecars (`$HERMES_HOME/<provider>.json`) are read with `utils.read_json_or_empty` and written with `utils.atomic_json_write`; anything under `config.yaml` goes through `hermes_cli.config.save_config(..., merge_existing=True)`.

`messages` is optional OpenAI-style conversation context as of the completed
turn. When present, it includes user/assistant messages, assistant tool calls,
and tool result messages. Providers that do not need raw turn context can omit
the `messages` parameter; Hermes will continue calling them with the legacy
signature.

Cloud providers should document what parts of `messages` are sent off-device.
Tool calls and tool results may contain file paths, command output, or other
workspace data.

## Agent Isolation [#profile-isolation]

All storage paths **must** use the `hermes_home` kwarg from `initialize()`, not hardcoded `~/.hermes`:

```python
# CORRECT — profile-scoped, bound on the instance
def initialize(self, session_id, **kwargs):
    self._data_dir = Path(kwargs["hermes_home"]) / "my-provider"

# WRONG — shared across all profiles
data_dir = Path("~/.hermes/my-provider").expanduser()
```

### Multiplexed gateways

One gateway process can serve several agents at once, and their turns run concurrently on different threads. Each agent gets its own `MemoryManager` and its own provider instance, initialized for one agent. Your provider must:

- **Return a new instance per load.** `register(ctx)` should construct the provider (`ctx.register_memory_provider(MyProvider())`), not hand back a module-level singleton. The manager refuses to initialize an instance that another agent's live manager already bound, on any host that serves several agents, multiplexed or not, and logs `memory_provider_instance_shared`.
- **Bind from `initialize()`.** Derive every store, path, client, bank and tenant from the `hermes_home` keyword (and secrets read through `get_secret()` during `initialize`), and keep that binding on `self`.
- **Keep nothing agent-specific at module or class level.** No global "current store", and no rebinding a shared binding on each call. Two agents' calls interleave, so a per-call rebind races.

The manager enforces the other half. It runs tool calls and every lifecycle hook (`prefetch`, `queue_prefetch`, `sync_turn`, `on_memory_write`, `on_session_end`, …) only from the agent the instance was initialized for. On a multiplexed gateway a caller that names no agent is refused, and the refusal is logged as `memory_caller_profile_unresolved` in the agent's `errors.log` (`hermes logs errors`) and in `gateway.log`. Background hooks run under the owning agent's `HERMES_HOME`. `handle_tool_call(..., **kwargs)` also receives `hermes_home`, `agent_identity` and `caller_gsk`. They name the agent your instance is already bound to, so you can assert on them, but don't rebind from them.

Hermes can't verify a provider's internals. A provider that keeps a process-wide binding still mixes agents' memories, even with these checks in place.

## Testing

Drive your provider through a real agent with `tests/plugins/memory/provider_harness.py`. It runs
real turns (the `AIAgent` facade, the real `MemoryManager` and turn loop, with only the model
faked), so hooks fire in the host's own order: `initialize`, then per turn `on_turn_start` →
`prefetch` → `sync_turn` → `queue_prefetch`, then `on_session_end` and `shutdown`. Hand-ordered
hook calls are how a provider ships green and blank: a test that calls `queue_prefetch` right
before `prefetch` hides a cache that `on_turn_start` resets.

```python
from tests.plugins.memory.provider_harness import ProviderHarness

def test_recall_reaches_the_model():
    with ProviderHarness(MyProvider(), platform="telegram") as h:
        h.turn("my cat is called Miso")
        h.turn("what is my cat called?")
        h.end_session()
    assert "Miso" in h.prefetched[-1]   # prefetch returned it on turn 2
    assert "Miso" in h.latest_recall    # and its <memory-context> block reached turn 2's message
    print(h.hook_order, h.init_kwargs)  # what the provider saw, in order
```

Check recall with `h.latest_recall`, not `h.requests[-1]`: each request also carries the earlier
turns as history, so text from turn 1 is there whether or not recall was injected.

Run it from a hermes-agent checkout with `scripts/run_tests.sh` (the suite isolates `HERMES_HOME`;
the harness writes `memory.provider` to that home's config).

Lower-level patterns: `tests/agent/test_memory_provider.py` and adjacent memory tests (`tests/agent/test_memory_session_switch.py`, `tests/agent/test_memory_user_id.py`, `tests/agent/test_memory_provider_init.py`) for end-to-end patterns.

```python
from agent.memory_manager import MemoryManager

mgr = MemoryManager()
mgr.add_provider(my_provider)
mgr.initialize_all(session_id="test-1", platform="cli")

# Test tool routing
result = mgr.handle_tool_call("my_tool", {"action": "add", "content": "test"})

# Test lifecycle
mgr.sync_all("user msg", "assistant msg")
mgr.on_session_end([])
mgr.shutdown_all()
```

## Adding CLI Commands

Memory provider plugins can register their own CLI subcommand tree (e.g. `hermes my-provider status`, `hermes my-provider config`). This uses a convention-based discovery system — no changes to core files needed.

### How it works

1. Add a `cli.py` file to your plugin directory
2. Define a `register_cli(subparser)` function that builds the argparse tree
3. The memory plugin system discovers it at startup via `discover_plugin_cli_commands()`
4. Your commands appear under `hermes <provider-name> <subcommand>`

**Active-provider gating:** Your CLI commands only appear when your provider is the active `memory.provider` in config. If a user hasn't configured your provider, your commands won't show in `hermes --help`.

### Example

```python
# plugins/memory/my-provider/cli.py

def my_command(args):
    """Handler dispatched by argparse."""
    sub = getattr(args, "my_command", None)
    if sub == "status":
        print("Provider is active and connected.")
    elif sub == "config":
        print("Showing config...")
    else:
        print("Usage: hermes my-provider <status|config>")

def register_cli(subparser) -> None:
    """Build the hermes my-provider argparse tree.

    Called by discover_plugin_cli_commands() at argparse setup time.
    """
    subs = subparser.add_subparsers(dest="my_command")
    subs.add_parser("status", help="Show provider status")
    subs.add_parser("config", help="Show provider config")
    subparser.set_defaults(func=my_command)
```

### Reference implementation

See the Honcho plugin's [`cli.py`](https://github.com/plastic-labs/honcho/blob/main/hermes-plugin-honcho/cli.py) for a full example with 13 subcommands, cross-agent management (`--target-profile`), and config read/write.

### Directory structure with CLI

```
plugins/memory/my-provider/
├── __init__.py      # MemoryProvider implementation + register()
├── plugin.yaml      # Metadata
├── cli.py           # register_cli(subparser) — CLI commands
└── README.md        # Setup instructions
```

## Single Provider Rule

Only **one** external memory provider can be active at a time. If a user tries to register a second, the MemoryManager rejects it with a warning. This prevents tool schema bloat and conflicting backends.

## `HERMES_HOME` survival contract (what wrappers can rely on)

For wrapper-style providers that keep their runtime in a sidecar venv outside Hermes-managed Python (no dependency surface — no `pyproject.toml`, `pip_dependencies`, or `python_dependencies` — at the scanned plugin root; a `pyproject.toml` belonging solely to an external or nested sidecar is not scanned):

- **Location.** `$HERMES_HOME/plugins/<name>/` is the agent-scoped plugin location, and `HERMES_HOME` follows the active context override, then `$HERMES_HOME`, then the platform default. Propagate `HERMES_HOME` when launching the wrapper or sidecar so agent isolation holds; `MemoryManager.initialize_all` injects the active `hermes_home` into every provider.
- **Survival.** Ordinary Hermes updates — including managed-venv rebuild/replacement by pm — do not delete or rewrite `$HERMES_HOME/plugins/**`. An installed wrapper directory and its marker file (e.g. `mnemosyne-wrapper.json`) survive. Explicit plugin updates and deletion flows (`hermes uninstall`, `hermes plugins remove`, agent deletion, user deletion) are excluded from this guarantee.
- **Sidecar isolation.** A plugin root with no dependency surface never joins the pm workspace dependency union; a resync or venv rebuild neither provisions deps for it nor touches its tree.
- **Conflicts.** For native shared-venv plugins, an unsatisfiable dependency union fails loudly: the candidate plugin stays unenabled and unimported (the admission authority refuses before publishing config, reporting the plugin identity plus the resolver's reason, with a re-enable/retry path and a machine-readable pm receipt). Dependency resolution does not automatically disable other plugins or run a bisect. Explicit plugin updates, removal, and independent security gates are separate operations.

