---
sidebar_position: 11
sidebar_label: "Plugins"
title: "Plugins"
description: "Extend Hermes with custom tools, hooks, and integrations via the plugin system"
---

# Plugins

Hermes has a plugin system for adding custom tools, hooks, and integrations without modifying core code.

If you want to create a custom tool for yourself, your team, or one project,
this is usually the right path. The developer guide's
[Adding Tools](../../developer-guide/adding-tools.md) page is for built-in Hermes
core tools that live in `tools/` and `tools/toolsets.py`.

**→ [Write a Python plugin](../../developer-guide/plugins/sdk-guide.md)** — Python SDK guide with a complete working example.

## Quick overview

:::caution[Legacy native API]
The layout and example in this section use `register(ctx)`, which is deprecated for Python plugins. Use [`@plugin.tool`](../../developer-guide/plugins/sdk/plugin.md#plugin-tool) and [`@plugin.on(...)`](../../developer-guide/plugins/sdk/hooks.md); start with [Put one tool in a package](../../developer-guide/plugins/sdk-guide.md#put-one-tool-in-a-package).
Starting January 31, 2027, plugin catalog CI rejects Python plugins that still use it. [Migrate now](../../developer-guide/plugins/sdk-guide.md#migrate-a-native-plugin).
:::

Drop a directory into `~/.hermes/plugins/` with a `plugin.yaml` and Python code:

```
~/.hermes/plugins/my-plugin/
├── plugin.yaml      # manifest
├── __init__.py      # register() — wires schemas to handlers
├── schemas.py       # tool schemas (what the LLM sees)
└── tools.py         # tool handlers (what runs when called)
```

Start Hermes — your tools appear alongside built-in tools. The model can call them immediately.

### Minimal working example

Here is a complete plugin that adds a `hello_world` tool and logs every tool call via a hook.

**`~/.hermes/plugins/hello-world/plugin.yaml`**

```yaml
name: hello-world
version: "1.0"
description: A minimal example plugin
provides_tools:
  - hello_world
provides_hooks:
  - post_tool_call
```

**`~/.hermes/plugins/hello-world/__init__.py`**

```python
"""Minimal Hermes plugin — registers a tool and a hook."""

import json


def register(ctx):
    # --- Tool: hello_world ---
    schema = {
        "name": "hello_world",
        "description": "Returns a friendly greeting for the given name.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Name to greet",
                }
            },
            "required": ["name"],
        },
    }

    def handle_hello(params, **kwargs):
        del kwargs
        name = params.get("name", "World")
        return json.dumps({"success": True, "greeting": f"Hello, {name}!"})

    ctx.register_tool(
        name="hello_world",
        toolset="hello_world",
        schema=schema,
        handler=handle_hello,
    )

    # --- Hook: log every tool call ---
    def on_tool_call(tool_name, args, result, **kwargs):
        print(f"[hello-world] tool called: {tool_name}")

    ctx.register_hook("post_tool_call", on_tool_call)
```

Drop both files into `~/.hermes/plugins/hello-world/`, restart Hermes, and the model can immediately call `hello_world`. The hook prints a log line after every tool invocation.

The model-facing tool description belongs in `schema["description"]`. The optional `ctx.register_tool(description=...)` value is separate `ToolEntry` registry metadata: when omitted, it defaults to the schema description, but Hermes does not copy it back into a schema that lacks `description`. Prefer defining the text once in the schema. If you provide both values, keep them synchronized; the model sees the schema value.

### Project-local plugins (`./.hermes/plugins/`) [#project-local-plugins]

The gateway does not load project-local plugins. Every Hermes session (`hermes`, `hermes --tui`, the Desktop app, messaging and cron) runs in the one gateway, which discovers plugins once for the whole process and never from the folder you started a session in. Setting `HERMES_ENABLE_PROJECT_PLUGINS=true` therefore has no effect on sessions: when a CLI or TUI session on the gateway's machine starts with it set in a folder whose `./.hermes/plugins/` has plugins, Hermes shows a warning at the start of that session and writes the same line to `gateway.log`.

A `hermes` command that loads plugins in its own process does load the enabled ones in the folder you run it from. With the variable set, `hermes plugins list` and `hermes plugins show` include that folder's plugins with source `project`, and `hermes plugins enable <name>` and `hermes plugins disable <name>` switch them. An enabled name applies in every folder that has a plugin of that name. When an installed plugin already has the name, the command acts on the installed one. A project plugin whose full key (`<category>/<folder>`) also names an installed plugin cannot be switched: rename its folder first. The other `hermes plugins` commands and the dashboard only work on installed plugins.

To use a plugin in sessions, install it as a user plugin (`~/.hermes/plugins/` or `hermes plugins install`) and enable it with `hermes plugins enable <name>`.

## What plugins can do

:::caution[Legacy native API]
The `ctx.*` calls in this table are deprecated for Python plugins. Use the [`Plugin`](../../developer-guide/plugins/sdk/plugin.md#plugin) declarations and [`Services`](../../developer-guide/plugins/sdk/services.md#services); start with the [Python SDK guide](../../developer-guide/plugins/sdk-guide.md). [Pluggable interfaces](#pluggable-interfaces--where-to-go-for-each) names the SDK call for each kind of plugin.
Starting January 31, 2027, plugin catalog CI rejects Python plugins that still use them. [Migrate now](../../developer-guide/plugins/sdk-guide.md#migrate-a-native-plugin).
:::

Every `ctx.*` API below is available inside a legacy plugin's `register(ctx)` function.

| Capability | How |
|-----------|-----|
| Add tools | `ctx.register_tool(name=..., toolset=..., schema=..., handler=...)` |
| Add hooks | `ctx.register_hook("post_tool_call", callback)` |
| Add slash commands | `ctx.register_command(name, handler, description)` — adds `/name` in CLI and gateway sessions |
| Dispatch tools from commands | `ctx.dispatch_tool(name, args)` — invokes a registered tool with parent-agent context auto-wired |
| Add CLI commands | `ctx.register_cli_command(name, help, setup_fn, handler_fn)` — adds `hermes <plugin> <subcommand>` |
| Inject messages | `ctx.inject_message(content, role="user", session_key=... \| origin=...)` - see [Injecting Messages](#injecting-messages) |
| Post and edit a status message | `handle = ctx.post_message(text)`, then `handle.edit(text)` — see [Posting a live message](#posting-a-live-message) |
| Post a card with no model turn | `ctx.post_card({"text": ..., "directive": ...}, session_key=...)` — see [Posting a card](#posting-a-card) |
| Ship data files | `Path(__file__).parent / "data" / "file.yaml"` |
| Bundle skills | `ctx.register_skill(name, path)` — namespaced as `plugin:skill`, loaded via `skill_view("plugin:skill")` |
| Gate on env vars | `requires_env: [API_KEY]` in plugin.yaml — prompted during `hermes plugins install` |
| Distribute via pip | `[project.entry-points."hermes_agent.plugins"]` |
| Register a gateway platform (Discord, Telegram, IRC, …) | `ctx.register_platform(name, label, adapter_factory, check_fn, ...)` — see [Adding Platform Adapters](../../developer-guide/adding-platform-adapters.md) |
| Register an image-generation backend | `ctx.register_image_gen_provider(provider)` — see [Image Generation Provider Plugins](../../developer-guide/image-gen-provider-plugin.md) |
| Register a delegation strategy (how each `delegate_task` subagent is routed) | `ctx.register_delegation_provider(provider)` — see [Delegation Provider Plugins](../../developer-guide/delegation-provider-plugin.md) |
| Register a video-generation backend | `ctx.register_video_gen_provider(provider)` — see [Video Generation Provider Plugins](../../developer-guide/video-gen-provider-plugin.md) |
| Register a context-compression engine | `ctx.register_context_engine(engine)` — see [Context Engine Plugins](../../developer-guide/context-engine-plugin.md) |
| Register a terminal execution backend (cloud sandbox) | `ctx.register_terminal_environment_provider(provider)` — see [Terminal Environment Plugins](../../developer-guide/terminal-environment-plugin.md) |
| Register a computer-use driver | `ctx.register_computer_use_provider(provider)` — selected by `computer_use.backend`; see [Computer-use backend plugins](../../developer-guide/plugins/index.md#computer-use-backend-plugins) |
| Route human approval prompts | `ctx.register_approval_transport(name, present_fn)` — see [Approval transports](#approval-transports) |
| Register a memory backend | Subclass `MemoryProvider` in `plugins/memory/<name>/__init__.py` — see [Memory Provider Plugins](../../developer-guide/memory-provider-plugin.md) (uses a separate discovery system) |
| Run a host-owned LLM call | `ctx.llm.complete(...)` / `ctx.llm.complete_structured(...)` — borrow the user's active model + auth for a one-shot completion with optional JSON schema validation. See [Plugin LLM Access](../../developer-guide/plugin-llm-access.md) |
| Call an MCP tool (capability-gated) | `ctx.call_mcp(server, tool, arguments, timeout=30)` — see [Calling MCP servers from plugins](#calling-mcp-servers-from-plugins) |
| Register an inference backend (LLM provider) | `register_provider(ProviderProfile(...))` in `plugins/model-providers/<name>/__init__.py` — see [Model Provider Plugins](../../developer-guide/model-provider-plugin.md) (uses a separate discovery system) |

:::note[Slash command handlers run in the gateway]
A `/command` declared with [`@plugin.command(...)`](../../developer-guide/plugins/sdk/plugin.md#plugin-command) or the legacy `ctx.register_command()` runs in the gateway process that owns the session, beside the plugin's hooks, tools and MCP servers. That includes commands typed in the classic `hermes chat` CLI. An SDK handler receives a [`CommandContext`](../../developer-guide/plugins/sdk/commands.md#command-context) with the calling session, and reads the working directory from `ctx.session.cwd`. A legacy handler should:

- **Return its text** instead of calling `print()`. Printed output goes to the gateway's stdout, not to the user's chat.
- **Read the session's working directory with `agent.runtime_cwd.resolve_agent_cwd()`**, not `os.getcwd()`, which is the gateway's own directory. The gateway pins the session's directory while the handler runs.
- **Take the calling session as handler keywords**: declare `session_id`, `session_key`, `platform` or `source` (the sender's `SessionSource`) and Hermes passes them; one-argument handlers keep working unchanged. The same values are bound as `HERMES_SESSION_*` around the handler (read them with `from gateway.session_context import get_session_env`, never `os.environ`), so a background job the handler starts records the session as its parent.

The classic CLI waits for the reply for as long as the handler runs. Ctrl+C stops the wait, not the handler: the handler finishes in the gateway and its reply is not shown. The command runs over its own connection to the gateway, so the session's prompts, interrupts and other commands are not held up while it runs.

See the [Python SDK guide](../../developer-guide/plugins/sdk-guide.md), or [Register slash commands (legacy)](../../developer-guide/plugins/index.md#register-slash-commands).
:::

## Plugin discovery

| Source | Path | Use case |
|--------|------|----------|
| Bundled | `<repo>/plugins/` | Ships with Hermes — see [Built-in Plugins](./built-in-plugins.md) |
| User | `~/.hermes/plugins/` | Personal plugins |
| Project | `.hermes/plugins/` | Not loaded by the gateway that runs sessions; see [Project-local plugins](#project-local-plugins) |
| pip | `hermes_agent.plugins` entry_points | Distributed packages |
| Nix | `services.hermes-agent.extraPlugins` / `extraPythonPackages` | NixOS declarative installs — see [Nix Setup](../../getting-started/nix-setup.md#plugins) |

Later sources override earlier ones on name collision, so a user plugin with the same name as a bundled plugin replaces it.

### Plugin sub-categories

Within each source, Hermes also recognizes sub-category directories that route plugins to specialized discovery systems:

| Sub-directory | What it holds | Discovery system |
|---|---|---|
| `plugins/` (root) | General plugins — tools, hooks, slash commands, CLI commands, bundled skills | `PluginManager` (kind: `standalone` or `backend`) |
| `plugins/platforms/<name>/` | Gateway channel adapters (`ctx.register_platform()`) | `PluginManager` (kind: `platform`, one level deeper) |
| `plugins/image_gen/<name>/` | Image-generation backends (`ctx.register_image_gen_provider()`) | `PluginManager` (kind: `backend`, one level deeper) |
| `plugins/delegation/<name>/` | Delegation strategies (`ctx.register_delegation_provider()`); `default` is today's routing | `PluginManager` (kind: `backend`, one level deeper) |
| `plugins/memory/<name>/` | Memory providers (subclass `MemoryProvider`) | **Own loader** in `plugins/memory/__init__.py` (kind: `exclusive` — one active at a time) |
| `plugins/context_engine/<name>/` | Context-compression engines (`ctx.register_context_engine()`) | **Own loader** in `plugins/context_engine/__init__.py` (one active at a time) |
| `plugins/model-providers/<name>/` | LLM provider profiles (`register_provider(ProviderProfile(...))`) | **Own loader** in `providers/__init__.py` (lazily scanned on first `get_provider_profile()` call) |

The registration calls in this table are the legacy ones. For the Python SDK call of each kind, see [Pluggable interfaces](#pluggable-interfaces--where-to-go-for-each).

User plugins at `~/.hermes/plugins/model-providers/<name>/` override bundled model providers of the same name (last-writer-wins in `register_provider()`), so you can replace a built-in provider profile without any repo edits. Memory providers resolve the other way round: for `~/.hermes/plugins/memory/<name>/` the **bundled** provider wins on a name collision (bundled, then user, then project, then entry points; first seen wins), so a user memory provider needs its own unique name.

## Plugins are opt-in (with a few exceptions)

**General plugins and user-installed backends are disabled by default** — discovery finds them (so they show up in `hermes plugins` and `/plugins`), but nothing with hooks or tools loads until you add the plugin's name to `plugins.enabled` in `~/.hermes/config.yaml`. This stops third-party code from running without your explicit consent.

:::note[`plugins.enabled` governs plugins only]
[Gateway event hooks](./hooks.md#gateway-event-hooks) under `~/.hermes/hooks/<name>/` are not plugins and are **not** gated by `plugins.enabled` or `plugins.disabled`. That directory is trusted by placement: any subdirectory holding a valid `HOOK.yaml` + `handler.py` is imported by the gateway at startup, and placing the files there is the opt-in. See the [gateway hook trust model](./hooks.md#gateway-hook-trust).
:::

```yaml
plugins:
  enabled:
    - my-tool-plugin
    - disk-cleanup
  disabled:       # optional deny-list — always wins if a name appears in both
    - noisy-plugin
  # Optional: deadline (seconds) for each Git clone, fetch or checkout
  # during plugin installation, including automatic memory-provider migration.
  # Default 300; values above 3600 are clamped. A subdirectory install
  # (owner/repo/path/to/plugin) downloads only that folder's files.
  clone_timeout_seconds: 300
  # Optional: wall-clock cap (seconds) for timeout-bounded in-process Python
  # plugin hook callbacks (hot-path observers + pre_tool_call). Default 30;
  # set 0 to disable; values above 600 are clamped. Timed-out pre_tool_call
  # callbacks fail closed (block the tool). Caller-thread hooks such as
  # subagent_stop are never moved onto a timeout worker.
  # Shell hooks keep their own per-entry timeout under the top-level hooks: key.
  hook_callback_timeout: 30
  # Optional: deadline (seconds) for one plugin's import + register() at load.
  # A plugin that overruns it is skipped with the reason "load timed out after
  # Ns" (reported like any other load failure: the startup warning and the
  # in-session `/plugins` listing) and the remaining plugins keep loading; the
  # stuck thread is abandoned. Default 10; set 0 to disable; values above 600
  # are clamped.
  load_timeout_seconds: 10
  # Optional: characters all plugin system-prompt sections share in one prompt.
  # Default 0: the limit a context file such as AGENTS.md gets for the session's model.
  system_prompt_sections_max_chars: 0
```

Three ways to flip state:

```bash
hermes plugins                    # interactive toggle (space to check/uncheck)
hermes plugins enable <name>      # add to allow-list
hermes plugins disable <name>     # remove from allow-list + add to disabled
```

If you saved a tool selection (`hermes tools`, so `platform_toolsets` lists toolsets explicitly), disabling a
plugin also takes its toolset out of those saved lists, and enabling it puts the toolset back. The CLI and the
Desktop/TUI/dashboard switch behave the same. With no saved selection the lists are left alone: a plugin's
toolset is on by default.

After `hermes plugins install owner/repo`, you're asked `Enable 'name' now? [y/N]` — defaults to no. Skip the prompt for scripted installs with `--enable` or `--no-enable`. A memory provider (a plugin whose `__init__.py` registers a `MemoryProvider`) asks `Use 'name' as the memory provider now?` instead: yes (or `--enable`) sets `memory.provider`, which is the only switch that activates a provider; no leaves it for `hermes memory setup`.

For a reproducible install, pin a full immutable commit (tags, branches, and
abbreviated SHAs are not accepted):

```bash
hermes plugins install owner/repo --ref 0123456789abcdef0123456789abcdef01234567
```

Hermes checks out the commit detached, verifies that `HEAD` exactly matches the
requested SHA, and records the canonical source, installed revision, and pin
status in the current agent. `hermes plugins update` refuses to move a pinned
plugin; choose a new exact commit explicitly with
`hermes plugins install <source> --force --ref <new-commit>`. Like an
update, a forced reinstall from the source the plugin was installed from
replaces its code but keeps your files: untracked and git-ignored files stay in
place, and edits to tracked files are copied to
`~/.hermes/plugins-backup/<name>-<sha>/`. A reinstall from a different source
starts clean; to reset a plugin completely, `hermes plugins remove` it first. The
agent-local install metadata contains no config values, environment values,
secrets, or capability grants.

The same pin is available in Hermes Desktop: **Skills → Plugins → Install from
Git** has a *Pin to commit* field that takes the full 40-character SHA, and the
plugins list shows a `pinned @ <sha8>` badge on every pinned install so a team
can confirm everyone is running the same commit. `hermes plugins list` prints
the pin in its Source column (`git pinned@<sha8>`). Pins work for private
repositories too, through the same stored credentials described below.

### Installing from a private repository

`hermes plugins install` clones non-interactively (it never prompts for a
username or password), so a private repo needs a credential Hermes can find on
its own. Every clone, pinned `--ref` fetch and `hermes plugins update` pull is
attempted anonymously first — public repos never see your credential, so a
stale or revoked token cannot break a public install. Only when the remote
refuses anonymous access does Hermes look for a credential. For an `https://`
source it tries, in order:

1. `GITHUB_TOKEN` or `GH_TOKEN` from your `.env` (GitHub hosts only).
2. The `gh` CLI's login (`gh auth login`), GitHub hosts only.
3. Your git credential helper (`git credential fill`) for that host — works for
   GitLab, Bitbucket and self-hosted servers if a credential is already stored.

The credential is sent as a one-shot HTTP header for that install or update;
it is never written into the plugin's `.git/config` or the install metadata.
SSH sources (`git@host:owner/repo.git`) authenticate through your ssh-agent as
before. The same resolution applies to `hermes plugins update`, catalog MCP
installs from git, and agent distributions fetched from a git URL.

`hermes doctor` sends a configured `GITHUB_TOKEN`/`GH_TOKEN` to `api.github.com`
(under **API Connectivity**) and, when GitHub rejects it, names the variable and the
`.env` file that carries the expired token so you can remove or replace it.

### What the allow-list does NOT gate

Several categories of plugin bypass `plugins.enabled` — they're part of Hermes' built-in surface and would break basic functionality if gated off by default:

| Plugin kind | How it's activated instead |
|---|---|
| **Bundled platform plugins** (IRC, Teams, etc. under `plugins/platforms/`) | Auto-loaded so every shipped gateway channel is available. The actual channel turns on via `gateway.platforms.<name>.enabled` in `config.yaml`. |
| **Bundled backends** (image-gen providers under `plugins/image_gen/`, etc.) | Auto-loaded so the default backend "just works". Selection happens via `<category>.provider` in `config.yaml` (e.g. `image_gen.provider: openai`). |
| **Memory providers** (`plugins/memory/`) | All discovered; exactly one is active, chosen by `memory.provider` in `config.yaml`. |
| **Context engines** (`plugins/context_engine/`) | All discovered; one is active, chosen by `context.engine` in `config.yaml`. |
| **Model providers** (`plugins/model-providers/`) | All bundled providers under `plugins/model-providers/` discover and register at the first `get_provider_profile()` call. The user picks one at a time via `--provider` or `config.yaml`. |
| **Pip-installed `backend` plugins** | Opt-in via `plugins.enabled` (same as general plugins). |
| **User-installed platforms** (under `~/.hermes/plugins/platforms/`) | Opt-in via `plugins.enabled` — third-party gateway adapters need explicit consent. |

In short: **bundled "always-works" infrastructure loads automatically; third-party general plugins are opt-in.** The `plugins.enabled` allow-list is the gate specifically for arbitrary code a user drops into `~/.hermes/plugins/`.

### Approval transports

An approval transport changes **where a human sees and answers** an existing
Hermes tool-approval request. It does not decide whether a command needs
approval and it is not an authorization-policy API.

```python
from hermes_sdk import Plugin

plugin = Plugin()


def present(request):
    # Deliver request.command and request.description to your UI, wait for
    # its authenticated human response, then return a request-bound decision.
    choice = send_to_my_ui_and_wait(request)  # once/session/always/deny
    return request.respond(choice)


plugin.approval_transport("my-ui", present)
```

Start with the [Python SDK guide](../../developer-guide/plugins/sdk-guide.md); [`Plugin.approval_transport`](../../developer-guide/plugins/sdk/plugin.md#plugin-approval-transport) is the reference.
Legacy plugins call `ctx.register_approval_transport("my-ui", present)` inside `register(ctx)`.

`present` may be synchronous or async. Hermes runs it on a bounded worker and
enforces the canonical `approvals.timeout` even if the plugin does not. The
request is immutable and contains redacted display text, its host presentation
class (`cli` or `gateway`), the host timeout, allowed choices, and an opaque
request ID/digest.
Return the result of
`request.respond(choice)`; unbound dictionaries and stale or changed request
IDs/digests are rejected. A plugin cannot return a scope that the host did not
offer (for example, `always` on a once-only request).

Registration alone does nothing. Enabling the plugin and explicitly selecting
its transport with `security.approval.transport` are separate consent steps:

```yaml
plugins:
  enabled: [my-approval-plugin]

security:
  approval:
    transport: my-ui
    transport_fallback: deny     # default
```

Transport exceptions, timeouts, unavailable registrations, invalid choices,
and stale responses deny by default. To deliberately show the prompt on the
ordinary CLI/TUI/gateway/ACP surface when the selected transport fails, set
`transport_fallback: builtin`. Without that exact opt-in, Hermes never
materializes the prompt on another surface.

Hermes still owns hardline blocks, sudo-stdin protection, user deny rules,
request binding, allowed scopes, persistence, hooks, and final authorization.
Hardline commands are blocked before any transport callback. There is
intentionally **no plugin approval policy, auto-allow callback, or required
`pre_tool_call` policy** in this interface. A future approval-policy capability
may use the plugin capability-consent model, but transport selection does not
grant it.

### Migration for existing users

When you upgrade to a version of Hermes that has opt-in plugins (config schema v21+), any user plugins already installed under `~/.hermes/plugins/` that weren't already in `plugins.disabled` are **automatically grandfathered** into `plugins.enabled`. Your existing setup keeps working. Bundled standalone plugins are NOT grandfathered — even existing users have to opt in explicitly. (Bundled platform/backend plugins never needed grandfathering because they were never gated.)

## Available hooks

Plugins can register the 51 lifecycle events currently accepted by `hermes_cli.plugins.VALID_HOOKS`. The **[Event Hooks catalog](./hooks.md#shipped-plugin-hook-catalog)** is canonical for exact timing, return handling, payload fields, and privacy notes. Python SDK plugins subscribe with `@plugin.on(...)`; the [hook targets](../../developer-guide/plugins/sdk/hooks.md) name the event behind each one.

| Descriptive category | Shipped hooks |
|---|---|
| **Directive/control** | `pre_tool_call`, `pre_llm_call`, `pre_verify`, `pre_gateway_dispatch` |
| **Transform** | `transform_tool_result`, `transform_terminal_output`, `transform_llm_output`, `pre_transcription` |
| **Observer** | `on_tool_start`, `post_tool_call`, `post_llm_call`, `pre_api_request`, `post_api_request`, `api_request_error`, `pre_auxiliary_call`, `post_auxiliary_call`, `on_stream_start`, `on_stream_delta`, `on_stream_end`, `on_interim_message`, `on_session_start`, `on_session_end`, `on_session_finalize`, `on_session_reset`, `post_compaction`, `post_curator_run`, `on_session_delete`, `agent_loop_stopped`, `on_skill_lifecycle`, `subagent_start`, `subagent_stop`, `pre_approval_request`, `post_approval_response`, `on_human_input_request`, `on_human_input_resolved`, `on_session_prompt`, `on_session_prompt_settled`, `pre_command`, `kanban_task_claimed`, `kanban_task_completed`, `kanban_task_blocked` |

These categories describe current behavior rather than defining future naming rules. Plugin middleware remains a separate registry/surface.
## Plugin types

Hermes has four kinds of plugins:

| Type | What it does | Selection | Location |
|------|-------------|-----------|----------|
| **General plugins** | Add tools, hooks, slash commands, CLI commands | Multi-select (enable/disable) | `~/.hermes/plugins/` |
| **Memory providers** | Replace or augment built-in memory | Single-select (one active) | `plugins/memory/` |
| **Context engines** | Replace the built-in context compressor | Single-select (one active) | `plugins/context_engine/` |
| **Model providers** | Declare an inference backend (OpenRouter, Anthropic, …) | Multi-register, picked by `--provider` / `config.yaml` | `plugins/model-providers/` |

Memory providers and context engines are **provider plugins** — only one of each type can be active at a time. Model providers are also plugins, but many load simultaneously; the user picks one at a time via `--provider` or `config.yaml`. General plugins can be enabled in any combination.

## Pluggable interfaces — where to go for each

The table above shows the four plugin categories, but within "General plugins" the Python SDK's `Plugin` object declares several distinct extension points — and Hermes also accepts extensions outside the Python plugin system (config-driven backends, shell-hooked commands, external servers, etc.). Use this table to find the right doc for what you want to build:

| Want to add… | How | Authoring guide |
|---|---|---|
| A **tool** the LLM can call | Python SDK — [`@plugin.tool`](../../developer-guide/plugins/sdk/plugin.md#plugin-tool) | [Python SDK guide](../../developer-guide/plugins/sdk-guide.md) · [legacy guide](../../developer-guide/plugins/index.md) · [Adding Tools](../../developer-guide/adding-tools.md) (core tools) |
| A **lifecycle hook** (pre/post LLM, session start/end, tool filter) | Python SDK — [`@plugin.on(...)`](../../developer-guide/plugins/sdk/hooks.md) | [Python SDK guide](../../developer-guide/plugins/sdk-guide.md) · [Hooks reference](./hooks.md) (legacy names and payloads) |
| A **slash command** for the CLI / gateway | Python SDK — [`@plugin.command(...)`](../../developer-guide/plugins/sdk/plugin.md#plugin-command) | [Python SDK guide](../../developer-guide/plugins/sdk-guide.md) · [legacy guide](../../developer-guide/plugins/index.md#register-slash-commands) · [Extending the CLI](../../developer-guide/extending-the-cli.md) |
| A **subcommand** for `hermes <thing>` | Python SDK — [`@plugin.cli_command(...)`](../../developer-guide/plugins/sdk/plugin.md#plugin-cli-command) | [Add a CLI subcommand](../../developer-guide/plugins/sdk-guide.md#add-a-cli-subcommand) · [legacy guide](../../developer-guide/plugins/index.md#register-cli-commands) · [Extending the CLI](../../developer-guide/extending-the-cli.md) |
| A bundled **skill** that your plugin ships | Python SDK — [`plugin.skill(...)`](../../developer-guide/plugins/sdk/plugin.md#plugin-skill) | [Python SDK guide](../../developer-guide/plugins/sdk-guide.md) · [legacy guide](../../developer-guide/plugins/index.md#bundle-skills) · [Creating Skills](../../developer-guide/creating-skills.md) |
| An **inference backend** (LLM provider: OpenAI-compat, Codex, Anthropic-Messages, Bedrock) | Python SDK — `plugin.model_provider(...)` or `plugin.provider(...)` with [`ProviderProfile`](../../developer-guide/plugins/sdk/provider-profile.md#provider-profile), in `plugins/model-providers/<name>/` | [Providers and platforms](../../developer-guide/plugins/sdk-guide.md#providers-and-platforms) · [legacy guide](../../developer-guide/model-provider-plugin.md) · [Adding Providers](../../developer-guide/adding-providers.md) |
| A **gateway channel** (Discord / Telegram / IRC / Teams / etc.) | Python SDK — `plugin.platform(...)` with [`Platform`](../../developer-guide/plugins/sdk/platform.md#platform) | [Providers and platforms](../../developer-guide/plugins/sdk-guide.md#providers-and-platforms) · [legacy guide](../../developer-guide/adding-platform-adapters.md) |
| A **memory backend** (Honcho, Mem0, Supermemory, …) | Python SDK — `plugin.memory(factory)` with [`MemoryProvider`](../../developer-guide/plugins/sdk/providers.md#memory-provider) | [Providers and platforms](../../developer-guide/plugins/sdk-guide.md#providers-and-platforms) · [legacy guide](../../developer-guide/memory-provider-plugin.md) |
| A **context-compression strategy** | Python SDK — `plugin.provider(...)` with [`ContextEngine`](../../developer-guide/plugins/sdk/providers.md#context-engine) | [Providers and platforms](../../developer-guide/plugins/sdk-guide.md#providers-and-platforms) · [legacy guide](../../developer-guide/context-engine-plugin.md) |
| An **image-generation backend** (DALL·E, SDXL, …) | Python SDK — `plugin.provider(...)` with [`ImageGenProvider`](../../developer-guide/plugins/sdk/providers.md#image-gen-provider) | [Providers and platforms](../../developer-guide/plugins/sdk-guide.md#providers-and-platforms) · [legacy guide](../../developer-guide/image-gen-provider-plugin.md) |
| A **delegation strategy** (an agent or named model per subagent) | Python SDK — `plugin.provider(...)` with [`DelegationProvider`](../../developer-guide/plugins/sdk/providers.md#delegation-provider), selected by `delegation.backend` | [Providers and platforms](../../developer-guide/plugins/sdk-guide.md#providers-and-platforms) · [legacy guide](../../developer-guide/delegation-provider-plugin.md) |
| A **video-generation backend** (Veo, Kling, Pixverse, Grok-Imagine, Runway, …) | Python SDK — `plugin.provider(...)` with [`VideoGenProvider`](../../developer-guide/plugins/sdk/providers.md#video-gen-provider) | [Providers and platforms](../../developer-guide/plugins/sdk-guide.md#providers-and-platforms) · [legacy guide](../../developer-guide/video-gen-provider-plugin.md) |
| A **computer-use driver** (desktop control behind the `computer_use` tool) | Python SDK — `plugin.provider(...)` with [`ComputerUseProvider`](../../developer-guide/plugins/sdk/providers.md#computer-use-provider), selected by `computer_use.backend` | [Providers and platforms](../../developer-guide/plugins/sdk-guide.md#providers-and-platforms) · [legacy guide](../../developer-guide/plugins/index.md#computer-use-backend-plugins) |
| A **TTS backend** (any CLI — Piper, VoxCPM, Kokoro, xtts, voice-cloning scripts, …) | Config-driven (recommended) — declare under `tts.providers.<name>` with `type: command` in `config.yaml`. OR Python SDK — `plugin.speech(...)` with [`TTSProvider`](../../developer-guide/plugins/sdk/providers.md#ttsprovider) for Python-SDK / streaming engines that need more than a shell template. | [TTS Setup](./tts.md#custom-command-providers) · [Bind speech providers](../../developer-guide/plugins/sdk-guide.md#bind-speech-providers-to-a-profile) · [legacy Python guide](./tts.md#python-plugin-providers) |
| An **STT backend** (any CLI — whisper.cpp, custom whisper binary, local ASR CLI) | Config-driven (recommended) — declare under `stt.providers.<name>` with `type: command` in `config.yaml`, or set `HERMES_LOCAL_STT_COMMAND` for the legacy single-command escape hatch. OR Python SDK — `plugin.speech(...)` with [`TranscriptionProvider`](../../developer-guide/plugins/sdk/providers.md#transcription-provider) for Python-SDK engines (OpenRouter, SenseAudio, Gemini-STT, etc.). | [STT Setup](./tts.md#stt-custom-command-providers) · [Bind speech providers](../../developer-guide/plugins/sdk-guide.md#bind-speech-providers-to-a-profile) · [legacy Python guide](./tts.md#python-plugin-providers-stt) |
| **External tools via MCP** (filesystem, GitHub, Linear, Notion, any MCP server) | Config-driven — declare `mcp_servers.<name>` with `command:` / `url:` in `config.yaml`. Hermes auto-discovers the server's tools and registers them alongside built-ins. | [MCP](./mcp.md) |
| **Additional skill sources** (custom GitHub repos, private skill indexes) | CLI — `hermes skills tap add <repo>` | [Skills Hub](./skills.md#skills-hub) · [Publishing a custom tap](./skills.md#publishing-a-custom-skill-tap) |
| **Gateway event hooks** (fire on `gateway:startup`, `session:start`, `agent:end`, `command:*`) | Drop `HOOK.yaml` + `handler.py` into `~/.hermes/hooks/<name>/` | [Event Hooks](./hooks.md#gateway-event-hooks) |
| **Shell hooks** (run a shell command on events — notifications, audit logs, desktop alerts) | Config-driven — declare under `hooks:` in `config.yaml` | [Shell Hooks](./hooks.md#shell-hooks) |

:::note
Not everything is a Python plugin. Some extension surfaces intentionally use **config-driven shell commands** (TTS, STT, shell hooks) so any CLI you already have becomes a plugin without writing Python. Others are **external servers** (MCP) the agent connects to and auto-registers tools from. And some are **drop-in directories** (gateway hooks) with their own manifest format. Pick the right surface for the integration style that fits your use case; the authoring guides in the table above each cover placeholders, discovery, and examples.
:::

## NixOS declarative plugins

On NixOS, plugins can be installed declaratively via the module options — no `hermes plugins install` needed. See the **[Nix Setup guide](../../getting-started/nix-setup.md#plugins)** for full details.

```nix
services.hermes-agent = {
  # Directory plugin (source tree with plugin.yaml)
  extraPlugins = [ (pkgs.fetchFromGitHub { ... }) ];
  # Entry-point plugin (pip package)
  extraPythonPackages = [ (config.services.hermes-agent.package.python.pkgs.buildPythonPackage { ... }) ];
  # Enable in config
  settings.plugins.enabled = [ "my-plugin" ];
};
```

Declarative plugins are symlinked with a `nix-managed-` prefix — they coexist with manually installed plugins and are cleaned up automatically when removed from the Nix config.

## Managing plugins

```bash
hermes plugins                               # unified interactive UI
hermes plugins list                          # table: enabled / disabled / not enabled (bundled backends,
                                             # platforms and the live memory.provider count as enabled)
hermes plugins search <term>                 # search the Hermes plugin catalog
hermes plugins install <name>                # install a catalog entry (repo @ reviewed pinned SHA)
hermes plugins install user/repo             # install from Git, then prompt Enable? [y/N]
hermes plugins install user/repo --enable    # request enable; dependency consent still applies
hermes plugins install user/repo --no-enable # install but leave disabled (no prompt)
hermes plugins update my-plugin              # pull latest (local edits are autostashed and re-applied)
hermes plugins update my-plugin --force      # same, accepting a caution security-scan verdict without the question
hermes plugins update                        # list every plugin with an update, then "Update all N? [Y/n]"
hermes plugins update --yes                  # same, without the question (scripts, cron; required without a terminal)
hermes plugins remove my-plugin              # uninstall; also drops it from plugins.enabled/disabled/entries
                                             # and resets memory.provider when it was the live provider
hermes plugins enable my-plugin              # add to allow-list
hermes plugins disable my-plugin             # remove from allow-list + add to disabled (bundled platforms:
                                             # either spelling works, e.g. photon-platform or platforms/photon)
hermes plugins capabilities [my-plugin]      # declared vs granted capabilities
hermes plugins config my-plugin              # view and edit the plugin's settings (interactive editor);
                                             # a terminal install also lists them and asks "Edit these now?"
hermes plugins idle-tasks [my-plugin]        # background idle jobs plugins registered: last run, next run
hermes plugins idle-tasks my-plugin --pause suggest   # stop one until --resume
hermes plugins check-updates                 # read-only: is any installed plugin outdated?
hermes plugins adopt my-plugin               # track a self-cloned plugin dir (read its git origin)
hermes plugins trust-update-url my-plugin    # confirm a changed update_url after review
```

### Update checks and provenance

Hermes records Git install source and revision in `.install-metadata.json`.
Unpinned tracked installs compare the saved source's remote HEAD, or a matching
saved `update_url` feed. Pinned installs remain pinned. Self-cloned directories
need `hermes plugins adopt NAME` before they become tracked installations.
A plugin directory that is a link to a checkout somewhere else is never
tracked, because Hermes does not change files outside the plugins directory:
pull updates in that checkout, and delete the link to remove the plugin.
Manually copied or provenance-drifted directories receive diagnostic guidance.
Pip entry-point plugins can report an owning distribution's available version;
that check does not turn them into Git-managed installs.

`hermes plugins check-updates` leaves plugin files unchanged. A scheduled gateway
check runs when `plugins.auto_update_check_hours` is due: default 24 hours,
`0` disables it. Its receipt is available through `hermes pm status` and the
desktop sync-status view. This is not a hard once-per-day limit if you configure
a different interval.

`hermes plugins update` with no name runs the same check and lists the
plugins it can move: catalog installs (re-pinned to the reviewed catalog
commit) and tracked Git installs (pulled). It names every plugin it skips and
why: pinned, held with `--ref`, needs fixing, status unknown, or a pip
distribution Hermes does not upgrade. In a terminal it asks once, then updates each plugin through the
same path as `hermes plugins update NAME`, so new capabilities, a widened
catalog pin and scan findings still prompt per plugin. One failure does not
stop the rest; the summary lists what updated, what was already current and
what failed with its reason (exit code 1 if any failed). Without a terminal
it prints the list and updates nothing unless you pass `--yes`; with `--yes`,
consent prompts fail closed as in any non-interactive update (new
capabilities stay ungranted, a widened `verified` or `community` catalog pin or an inactive `tier: official` catalog pin is not applied).

Auto-update is on by default (`plugins.auto_apply: true`): the gateway's
scheduled check applies the same catalog re-pins and tracked Git pulls on its
own. To turn it off, run `hermes plugins auto-update off` (or use the
**Auto-update** switch on the Desktop Plugins tab, or set
`plugins.auto_apply: false`); plugins then only update when you run
`hermes plugins update`. A value you set explicitly is kept. The next chat
you open, in any app, starts with a one-time notice naming each plugin that
was updated (old → new commit), and each one that needs your review with the
command to run. In Desktop, expand **Details** to see why the update paused and copy the command,
or choose **Open the Plugins tab** to view that agent’s plugins. Neither action installs the update. Both routes
use the update security scan, and an unattended update never accepts a widened
`verified` or `community` catalog pin, a widened inactive `tier: official` catalog
pin, or a widened Git update (new tools, hooks, capabilities, required environment variables or MCP server launches), new capabilities, or a caution scan verdict on a Git update: those
wait for you to run the update yourself. (A catalog re-pin accepts a caution
verdict, because a reviewer read that pin when it was admitted to the catalog.)
Catalog re-pins for active `tier: official` installs skip the widening prompt
and the new Python-dependency prompt; `dangerous` scans,
`requires_hermes`, `--ref` holds, inactive-to-`model-provider` activation, and
the separate host-capability grant store still apply, while disabled or inactive
`tier: official` installs, `verified`, `community`, and Git updates still prompt.
Auto-update does not manage pinned, manual, drifted, or pip-distribution rows,
nor a catalog plugin you installed with `--ref` at a commit other than its
catalog pin: that stays on the commit you chose until you name it
(`hermes plugins update <name>`); every Update all, `hermes plugins update`
with no name included, skips it. A `--ref` equal to the catalog pin is recorded
as an ordinary catalog install, so auto-update moves it with the catalog.
Auto-update never moves a catalog plugin to an older commit: when the live
catalog cannot be downloaded (offline, or slower than its 60-second download
budget) and the catalog shipped with your Hermes is older than the install, the
update is reported as unknown and nothing changes. New Python dependencies on
inactive `tier: official`, `verified`, `community`, or Git updates are never
installed unattended either: that update waits for `hermes plugins update <name>`
in a terminal. The same goes for an update that
turns on a plugin you have not enabled (its new version declares
`kind: model-provider`, which loads without a `plugins.enabled` entry): in a
terminal the update asks first, and unattended it is not applied. While `hermes update` has
replaced the code under a running gateway, the gateway waits for its restart
before applying plugin updates. It runs on the gateway's housekeeping thread, so it
never delays starting a session, and an offline check costs one warning.
Code the scheduled check updates loads in new sessions; a running session keeps
the code it already imported. The setting is per agent.

**An open Desktop app needs no restart.** When a plugin is updated on the same computer, from a terminal or by
auto-update, its page changes in every open window within about ten seconds. Other plugins and your chats are left
alone. A window where you have typed something that is not sent yet keeps its page until the text is sent, cleared or closed.

**Desktop connected to Hermes on another computer.** A plugin's page runs in the app, so Desktop keeps
its own copy. When the plugin is updated on the other computer, from its terminal, by auto-update or from
Desktop, the app fetches the same commit from the plugin's repository the next time it connects, within an
hour while connected, or right after an update you start in the app. For a private repository, Git on the
computer running Desktop needs a stored sign-in, for example from `gh auth login` followed by
`gh auth setup-git`. If the page cannot be fetched, the app keeps the old one and says why. Pages follow
the agent they were installed for; another agent on a different version does not change them.

The same switch and an "Update all" action are on every surface:

| Surface | Update all | Auto-update |
|---|---|---|
| CLI | `hermes plugins update` | `hermes plugins auto-update [on\|off]` |
| Chat (classic CLI and TUI) | `/plugins update` | `/plugins auto-update [on\|off]` |
| Desktop app | Plugins tab, **Update all** | Plugins tab, **Auto-update** switch |
| Web dashboard | Plugins page, **Update all** | Plugins page, **Auto-update** switch |

`/plugins update`, Desktop and the dashboard update without asking per plugin,
so a plugin that needs a review (widened `verified`/`community` or inactive `tier: official` pin, widened Git update, or caution scan of a Git update) is
listed as "needs review" with nothing changed; update it by name to review it.
Each plugin they update is reloaded right away, as an update from the plugin's
own Update action is: its MCP servers and skills reach open chats now, its
Python tools load in new sessions. Two
updates of the same plugin never run at once: the second one is refused and
changes nothing.

`hermes update` can move catalog pins. Installed catalog plugins stay on their
old pin until updated, so the update names them for every agent and asks
that agent's gateway to check again on its next tick (which applies them
unless auto-update is off).

If a manifest changes or introduces `update_url`, Hermes refuses the new address
until you approve it with `hermes plugins trust-update-url NAME`. This is a
feed-source check, not a sandbox against already trusted plugin code.

### Dependency preparation and preservation

Python dependency installation has a separate consent/admission step.
`plugins install --enable` does not bypass that step. A declined or
non-interactive dependency install can leave the plugin installed but disabled.
Node sidecar dependencies have a separate prompt and remain plugin-local.

PM prepares Python dependencies with core and the enabled plugin set before
publishing the new environment and configuration. A resolution failure preserves
the previous selection. Restart Hermes when a new selected environment is not
yet active in the running process.

The enabled set is the union over the default home **and every agent** under
`profiles/`, read from each `config.yaml` (`plugins.enabled`, `plugins.disabled`,
`memory.provider`). PM refuses to guess at a home it cannot read: a
`config.yaml` that is not valid YAML, is not a mapping, or has a non-list
`plugins.enabled`/`plugins.disabled` or non-string `memory.provider` fails
dependency preparation for **all** homes (`could not parse plugin selection:
<path>`), rather than silently dropping that agent's plugins from the next
environment. Fix or remove the offending file; an empty `config.yaml` is fine.

Ordinary Hermes application updates preserve user plugin directories, including
wrapper files and external sidecar links. Explicit plugin updates or removals
can change those files. See [Package management](../../reference/package-management.md)
and the [plugin authoring guide](../../developer-guide/plugins/index.md#lazy-install-optional-python-dependencies).
### One-click install links (Desktop)

Hermes Desktop registers the `hermes://` URL scheme, so a website, README, or
chat message can link straight to a plugin install:

```
hermes://plugin/install?catalog=NAME               # catalog entry, installs the reviewed pin
hermes://plugin/install?repo=owner/repo            # any git repo
hermes://plugin/install?repo=owner/repo&enable=1   # enable the agent plugin after install
hermes://plugin/install?repo=owner/repo&force=1    # replace an existing install
hermes://plugin/install?catalog=<name>             # reviewed catalog entry at its pinned commit
```

The `catalog=<name>` form is what the **Open in Hermes Desktop** button on
every [Plugin Catalog](./plugin-catalog.md) card uses. Desktop resolves the
name against the live catalog (the same feed the **Capabilities → Plugins**
picker shows) and opens the same **reviewed catalog entry** dialog an in-app
pick does: the agent half installs at the catalog's pinned commit, never the
branch tip. The link carries no repo URL, and a name that is not in the
catalog shows an error toast and nothing else — it is never reinterpreted as a
git path, so a link cannot smuggle an unreviewed repo behind a
familiar-looking name.

For a `repo=` link, clicking one opens Hermes and shows a **confirmation dialog** — the repo id,
a "Before you install" note, and GitHub browse + clone links — then
shallow-clones the repo to detect what it ships (an **agent plugin** —
backend Python, a **desktop plugin** — app UI, or both). You pick the
components with checkboxes and confirm. Nothing is installed until you do;
deep links never auto-install, and agent-plugin installs go through the same
[install-time security scanning](#install-time-security-scanning) as
`hermes plugins install`.

Hybrid repos (agent + desktop halves in one repo) use one link and one
dialog. The same modal is reachable without a link via **Capabilities →
Plugins → Install from Git**. Legacy `hermes://plugin-agent/…` and
`hermes://plugin-desktop/…` URLs route into the same dialog. In dev builds
(`pnpm run dev`) the scheme is `hermes-dev://`.

Websites need no SDK — a normal anchor works:

```html
<a href="hermes://plugin/install?repo=owner/repo&enable=1">Install in Hermes</a>
```

MCP servers have the equivalent link form — see
[Add to Hermes link](../../reference/mcp-config-reference.md#add-to-hermes-link).

### Plugin capabilities and consent

Plugins can declare the privileged host surfaces they want in their
`plugin.yaml`:

```yaml
name: my-plugin
capabilities:
  - tools.override        # replace built-in tools
  - llm.model_override    # pick the model for host-owned LLM calls
```

When a plugin declares capabilities, `hermes plugins install` (and
`hermes plugins enable`) shows the list with one-line risk descriptions and
asks once. Consenting records the grant under
`plugins.entries.<id>.granted_capabilities` together with a consent hash and
timestamp. Declining leaves the plugin enabled with those capabilities off —
a well-behaved plugin probes with `ctx.has_capability()` and degrades
gracefully.

**Update re-consent:** if a plugin update declares capabilities you haven't
granted, `hermes plugins update` surfaces the additions and asks again. New
capabilities stay off until you consent — a plugin update can never silently
widen its access. Catalog re-pins go one step further: when the new pin adds
tools, hooks, Python dependencies, host capabilities, a provider sign-in
(`requires_auth`), a new or changed OAuth client (`oauth:`), a newly required
environment variable (`requires_env`), a new or changed MCP server launch, or a Desktop UI half the installed version did not have, the CLI shows the delta and asks `y/N` before
anything moves, and the Desktop / dashboard **Update** button opens the same
confirmation. Declining (or a non-interactive session) leaves the plugin at
the old pin. Active `tier: official` catalog installs skip this widening prompt
and new Python-dependency prompts; disabled or inactive `tier: official`
installs (like `verified`, `community`, and Git updates) still prompt, and new
host capabilities still stay ungranted in the separate grant store until you consent.

An MCP server launch is one line per server in a portable plugin's `mcp.json`:
the command and arguments (or the remote URL), its working directory, the
names of the environment variables or headers it sets, and whether it asks
before writes (`trust: untrusted`). A new server, any change to that line, or a
dropped `trust: untrusted` counts as new. Values are never shown, since they are
often secrets, and the same manifest or `mcp.json` with its keys or lists
in another order changes nothing.

Unattended updates (auto-update, **Update all**, `/plugins update`) hold
any of these changes for review, for tracked Git installs as well as catalog
pins (active `tier: official` pins excepted, as above). Naming a tracked Git install (`hermes plugins update NAME`, or that
plugin's own **Update** button) still applies the update, since you chose that
source. It now names what the update added, for example
`⚠ This update adds hooks: on_session_start`, and the Desktop/dashboard update
result carries the same lines in `warnings`.

**Non-interactive sessions fail closed:** installing or updating without a
TTY completes the install, but declared capabilities are *not* granted. Run
`hermes plugins enable <id>` interactively to grant them later.

Inspect the state at any time:

```bash
hermes plugins capabilities             # all plugins with declared/granted capabilities
hermes plugins capabilities my-plugin   # one plugin, declared vs granted
```

Capability ids map 1:1 to the older per-feature config gates, which keep
working but are **deprecated** in favor of the consent flow:

| Capability | Legacy key (`plugins.entries.<id>.…`) |
|---|---|
| `tools.override` | `allow_tool_override` |
| `llm.provider_override` | `llm.allow_provider_override` |
| `llm.model_override` | `llm.allow_model_override` |
| `llm.agent_id_override` | `llm.allow_agent_id_override` |
| `llm.profile_override` | `llm.allow_profile_override` |
| `llm.task_override` | `llm.allow_task_override` |
| `gateway.platform_actions` | `allow_platform_actions` |
| `llm.side_question` | — |
| `llm.session_fork` | — |
| `skills.catalog` | — |
| `conversation.cards` | — |

A gate is open when *either* the capability is granted *or* the legacy key is
set — existing configs keep working unchanged.
`llm.side_question`, `llm.session_fork`, `skills.catalog` and `conversation.cards` have no legacy key: each is
open only when declared and granted through the consent flow.

:::warning[Not a sandbox]
Capabilities are a **consent and audit layer**, not isolation. Plugins run as
regular in-process Python: a malicious plugin can ignore every gate here.
Granting a capability is a statement of trust in the plugin author — it is
not a code audit, and Hermes has not reviewed the plugin's code. Only install
plugins from sources you trust.
:::

### Platform actions

`ctx.platform_actions` gives a plugin a minimal, capability-gated verb set for
acting on connected chat platforms through the live gateway adapter registry —
the sanctioned alternative to monkeypatching an adapter. **It is off by
default**: every call re-checks the `gateway.platform_actions` capability
(legacy key `plugins.entries.<id>.allow_platform_actions`), and an ungranted
call returns a structured error instead of acting.

v1 verbs (both `async`, both return a plain dict, and neither ever raises into
hook dispatch):

```python
result = await ctx.platform_actions.add_reaction(
    platform="telegram", chat_id="-100123", message_id="456", emoji="👍",
)
result = await ctx.platform_actions.set_thread_title(
    platform="discord", chat_id="123", thread_id="456", title="New title",
)
if not result["ok"]:
    print(result["error"], result.get("detail"))
```

Success is `{"ok": True, "action": <verb>}`. Failures are
`{"ok": False, "error": <code>, "detail": <str>}` with stable error codes:
`capability_not_granted`, `invalid_argument`, `gateway_unavailable`,
`unknown_platform`, `adapter_not_registered`, `adapter_disconnected`,
`unsupported_platform_action`, `action_failed`. Actions validate that the
target adapter exists and is connected before acting; a disconnected or
missing adapter degrades to a structured error, never an exception.

Platforms supported in v1: Telegram and Discord. Telegram's `add_reaction`
*sets* the bot's reaction (the Bot API replaces a previous bot reaction rather
than stacking). Every action — allowed or denied — is written to the log with
the plugin id, verb, platform, and outcome.

:::warning[Security note]
Platform actions are a **messaging-as-the-bot power**: a granted plugin can
react and rename threads in any chat the gateway bot can reach, not just the
chat that triggered the hook. Grant `gateway.platform_actions` only to plugins
you trust, and prefer plugins that document exactly which actions they take.
Raw platform SDK payload/handle access is deliberately **not** part of this
surface — per the #64176 round-2 design correction it requires its own
capability (`gateway.raw_events`) with a "no stability guarantee" label and a
separate design, and has not shipped.
:::

### Discovering plugins — the Hermes plugin catalog

`hermes plugins search <term>` searches the **Hermes plugin catalog** — the
curated, SHA-pinned catalog maintained in the hermes-agent repository
(`plugin-catalog/`). Matching covers entry names, descriptions, and declared
tools:

```bash
hermes plugins search telegram    # search the catalog
hermes plugins browse             # browse every entry
hermes plugins info <name>        # full details for one entry
```

Once you've found a plugin, install it by bare name — the name resolves to
the entry's repository at its **pinned commit SHA**, and catalog provenance is
recorded so `hermes plugins update` can re-pin when the catalog moves:

```bash
hermes plugins install <catalog-name>
```

Explicit `owner/repo` or Git-URL identifiers never touch the catalog and are
flagged as custom (unreviewed) sources. An explicit
`--ref <40-char commit SHA>` pins a custom install.

See [Plugin Catalog](./plugin-catalog.md) for the full trust model, admission
CI, and submission workflow.

:::warning[Cataloged ≠ audited]
A catalog entry means the entry's metadata and declared capabilities were
reviewed at admission — **it is not a code audit**. Installing still goes
through the normal consent flow (plugins install disabled by default,
enabling is an explicit step, and tool-override rights require a separate
grant). Review a plugin's source before enabling it.
:::

### Plugin packs

A **plugin pack** is a declarative, shareable YAML file (`hermes-pack.yaml`)
that pins a set of plugins — like sharing a modpack. Installing a pack fans
out to ordinary pinned installs; nothing new exists at runtime.

```yaml
name: voice-assistant-pack
description: STT + streaming TTS + approval relay
author: hyper
version: 1.0.0
plugins:
  - name: hermes-telegram-business       # bare plugin-catalog name…
    ref: e905f3bc5eeaa5a9dab9bc5155601b3ebec75757
  - repo: owner/approval-relay           # …or explicit owner/repo (or git URL)
    ref: 8f3c2d1a9b4e5f6071829304a5b6c7d8e9f00112
    subdir: plugins/relay                # optional monorepo path
config:                                  # optional, non-secret seeds only
  hermes-media-studio:
    default_model: flux-3
skills: []                               # declared list only (not auto-installed yet)
```

```bash
hermes plugins pack show ./hermes-pack.yaml     # dry-run review
hermes plugins pack install ./hermes-pack.yaml  # review → confirm → install
hermes plugins pack export > hermes-pack.yaml   # snapshot the current install
hermes plugins pack export --enabled-only       # only plugins.enabled
```

**Supply-chain posture.** Every entry's `ref` must be an exact 40-character
commit SHA — tags and branch names are rejected with an error naming the
entry, the same rule as the plugin catalog. Pack installs ride the exact
same pinned install path as `hermes plugins install --ref <sha>` and record
the same provenance in `plugins/.install-metadata.json`, so two installs of
the same pack resolve identically. Packs build on the
[manifest v2 fields](../../developer-guide/plugins/index.md#manifest-v2-reference) (`manifest_version`,
`api_version`, `requires_plugins`) — each plugin's own manifest still
validates through the normal install path.

**Consent is never bulk-granted.** `pack install` shows a mandatory review
screen (every plugin, source, pinned ref, and the capabilities it declares),
then asks **one** confirmation for the pack contents. After that, each
plugin's declared capabilities go through the standard per-plugin
capability-consent prompt — identical to a single `hermes plugins install`.
There is no `--yes`, and non-interactive sessions cannot install packs.

**Secrets never travel in packs.** `config:` seeds are limited to
non-secret `plugins.entries.<id>` keys — secret-shaped key names
(`*token*`, `*key*`, `*password*`, …), capability grants, and the deprecated
`allow_*` trust gates are rejected on install and stripped on export.
Plugins that need secrets declare them in their own `requires_env`, which
prompts during install as usual. Existing user values in
`plugins.entries.<id>` always win over pack seeds.

**Partial failure.** Each plugin installs independently; failures are
reported per plugin, the rest continue, and the command exits non-zero if
any plugin failed.

**Export caveats.** `pack export` only includes plugins with known Git
provenance (installed via `hermes plugins install`). Local-only plugins are
listed as warning comments in the emitted YAML, not as installable entries.

The `skills:` list is parsed and displayed at install time but not yet
auto-installed — install those manually for now (`hermes skills`). Wiring
skill-hub ids into pack install is a documented follow-up seam.

### Install-time security scanning

Every `hermes plugins install` and `hermes plugins update` runs a static
security scan over the plugin tree before it is activated (inspired by
Claude Cowork's skill & plugin security scanning). The scanner reuses the
same threat-pattern engine as the [Skills Hub guard](./skills.md)
— exfiltration of credential stores, reverse shells, destructive commands,
persistence mechanisms, obfuscated execution, and prompt injection in
documentation files — with plugin-aware exemptions: a provider plugin
reading its **own** API key from the environment (the documented
`requires_env` pattern) is not flagged.

Three verdicts, matching Cowork's pass/warn/fail:

| Verdict | Behavior |
|---|---|
| **safe** | Installs normally, no extra output |
| **caution** | Findings are shown; you confirm `Install anyway? [y/N]` (or pass `--force`) |
| **dangerous** | Blocked. `--force` does **not** override |

`hermes plugins update` scans the new code with the same rules before it
replaces the installed copy, so a plugin that picks up risky code in an update
is flagged before it runs. A caution verdict on a Git update asks
`Update anyway? [y/N]`, and `hermes plugins update NAME --force` accepts it
without the question. Hermes Desktop shows the same findings in a dialog with an
**Update anyway** button. Catalog updates move to a reviewed pin, so a caution
verdict there does not ask. In every case nothing changes until the update is
accepted.

Hermes Desktop shows an **Update** button on a Git-installed plugin when the
last update check found a newer commit. The gateway runs that check every
`plugins.auto_update_check_hours` (default 24), and `hermes plugins check-updates`
runs it on demand.

On `hermes plugins update`, a dangerous verdict on the updated tree
disables the plugin until you review the findings and re-enable it. A
dangerous block names the critical findings that caused it (e.g.
`1 critical of 42 findings (destructive_root_rm)`), so a single blocking
line is not hidden behind the total.

Text that cannot run on the host at install time is scored as **context**, not
as the plugin's behaviour, so it can lower a finding but never delete it —
every finding stays in the report with file and line:

- **Documentation prose** (`README.md`, `AGENTS.md`, `docs/**/*.md`, `.txt`,
  `.rst`, `.html`) can never on its own produce **dangerous**: a command or
  credential path quoted there (an uninstall step, a refusal list naming
  `~/.ssh`) steps down one severity, and a README removing the plugin's
  **own** install directory (`rm -rf "$HOME/.hermes/plugins/<name>"`) is a
  note. Agent-facing shapes keep full severity — prompt injection, Markdown
  exfil, agent-config edits, `curl … | sh` one-liners, an `authorized_keys`
  append, a leaked provider key — and so does anything under a bundled
  `skills/` tree or in `after-install.md`, which the agent reads as
  instructions.
- **Test trees and fixtures** (`tests/`, `test/`, `testing/`, `spec/`,
  `specs/`, `fixtures/` at the plugin root; `__tests__/` and `__fixtures__/`
  at any depth; `*.test.*`, `*.spec.*`, `test_*.py`, `*_test.*`) are still
  scanned — a plugin's `__init__.py` can import from them — but a quoted-only
  hostile string (`verdict_for("rm -rf /")`, a redaction corpus with a fake
  `sk-…` key) is a note, and test code that would execute on import
  (`os.system('rm -rf /')`) is capped at **caution**. The same finding in any
  other file (`setup.sh`, `src/spec/…`) is still **dangerous**.
- **Whole-line comments and `CHANGELOG.md`** describe a defense; they score as
  prose does.
- **Base64 that decodes to a media header** (PNG/JPEG/GIF/WOFF/PDF … in a
  data URI or JSON scenery) is informational; `base64 -d` piped into a text
  filter (`grep`, `jq`) is a note, piped into a shell or interpreter it keeps
  full severity; `sudo` / `env|` as an alternation member of a regex literal
  (`/approval|sudo|secret/`, a redaction pattern) is a note, in a command
  string (`subprocess.run("sudo …")`) it is not.

Likewise, a generic sample token (`hardcoded_secret`) inside a runtime `.py`
file's `if __name__ == "__main__":` self-test block is capped at **caution**
— the loader imports plugins and never runs that block — while every other
finding inside it (destructive commands, provider-shaped keys such as `sk-…`)
and the same token anywhere above the guard keep full severity.

Scanning is on by default; disable it in `config.yaml`:

```yaml
plugins:
  scan_on_install: false
```

### Running plugins out of process (`plugins.isolation`)

By default third-party Python plugins are imported into the Hermes process, as they always have been.
Setting `plugins.isolation: host` moves them into a **plugin host**: one separate Python process per
agent, started on demand, that imports the agent's user-installed plugins and talks to Hermes over a
private pipe.

```yaml
plugins:
  isolation: host        # default: in_process
  host:
    launcher: []         # optional argv prefix for the host, e.g. a sandbox runner
```

Plugins do not change. They receive the same `ctx` and register tools, hooks, slash commands, skills and
provider objects (image/video generation, web search, browser, TTS/STT, memory, context engines,
secret sources, `@` context references, model-provider profiles) exactly as before; Hermes registers
matching entries on its side that call into the host, and values cross as the types the provider base
class declares (a secret source's `fetch()` gets a `Path` and returns a `FetchResult`). Dashboard plugin APIs are served by the host too. Bundled plugins keep running in-process.
In-process dashboard API handlers share the gateway's event loop, so they must not block it (see
[Don't block the event loop](extending-the-dashboard.md#dont-block-the-event-loop)).

On a gateway serving several agents, every agent other than the one the gateway started with runs
its own dashboard plugins (installed under its own `plugins/` folder or the root `~/.hermes/plugins/`,
the agent's own copy winning a same-name conflict, and enabled in its own config) in its own plugin
host, whatever its `plugins.isolation` says: another agent's plugin code never runs inside the
gateway. The host does not carry websockets yet, so such a plugin's websocket routes are refused
(HTTP 501) for that agent; its HTTP routes work. A slow hosted handler holds only its own agent's
plugin requests, and a request the host has not answered after 60 s gets HTTP 504. Such a host starts
on the agent's first dashboard plugin request and runs until the gateway exits: one extra Python
process for each agent that has used a dashboard plugin.

What changes in `host` mode:

- **No shared interpreter.** A plugin's module never enters the Hermes process, so it cannot read
  another agent's data from memory or patch Hermes internals. Under the multiplex gateway every
  agent gets its own host, started with only that agent's environment and secrets.
- **Crashes stay contained.** A plugin that crashes or exits kills its host, not Hermes; the call in
  flight returns a tool error and Hermes restarts the host and reloads its plugins (bounded retries).
- **A reload replaces an open sandbox.** Installing, updating or toggling any plugin reloads them all. A
  command already running in a plugin's terminal sandbox finishes there; the chat's next command opens a
  new one, so variables it exported are gone. Without the plugin, commands are refused, never run unsandboxed.
- **A few surfaces need in-process code** and fail that plugin with a clear reason instead of loading:
  gateway platform adapters (`register_platform`), approval transports, Telegram/platform handlers,
  model-provider profiles that build their own SDK client (`create_client`; only that profile is refused,
  the plugin's other profiles keep running in the host), terminal backends (the
  backend's commands fail with this reason; the `singularity` plugin is one), streaming and websocket
  dashboard endpoints, and plugins that monkeypatch Hermes modules. Run those with `isolation: in_process`.
- **No cookies.** A hosted plugin's API answers are served from the gateway's own address, so Hermes
  drops any `Set-Cookie` header they carry (logging it once per plugin) rather than let a plugin set or
  overwrite the dashboard's cookies. This also applies to another agent's plugins, which always run in
  a host.
- **No gateway credentials.** A request Hermes forwards to a hosted plugin's API arrives without the
  dashboard's own `Authorization`, `Cookie`, session-token and gateway-ticket headers and without the
  query keys the gateway reads itself: `token`, `ticket`, `internal`, `display_ticket`, `attach` and
  `profile`. Give your own query parameters other names. A route that calls `_require_token` still
  works: the gateway's decision reaches the host on its private channel.

**What the launcher confines.** `plugins.host.launcher` confines the plugin's own process: the files it opens, the programs it starts and
the connections it makes, as far as your sandbox runner restricts them. That includes the locale files it
passes to `ctx.register_locale` and `ctx.register_locale_dir`, which the host reads itself.

It does not confine what a plugin asks Hermes to do through `ctx`. A tool the plugin calls with
`ctx.dispatch_tool` runs where Hermes runs that tool, and variables it registers with
`ctx.register_session_env` are set for the commands your agent's tools start. So a launcher does not
replace reviewing a plugin before you install it, and the terminal needs an isolated backend of its own.

**Locking it for a shared deployment.** `plugins.isolation` is ordinary agent config, so whoever can
edit an agent's `config.yaml` can turn it off. When the agents belong to people you are isolating from
each other, pin it in the [managed scope](../managed-scope.md) instead; the managed value wins over every
agent's own config and `hermes config set` refuses to change it:

```yaml
# /etc/hermes/config.yaml (root-owned, read by every profile on the machine)
plugins:
  isolation: host
  host:
    launcher: [...]      # pin the sandbox runner too, if you use one
```

Run the agents' terminal on an isolated backend (Docker, SSH, ...) as well: the launcher does not cover
it, and without one the agent's terminal commands can reach the operator's files.

`hermes plugins validate <dir>` and `hermes plugins show <name>` report whether a plugin runs in the host
and, if not, why. Across the plugin catalog at the time of writing, 299 of 348 entries run in the host
unchanged.

### Interactive UI

Running `hermes plugins` with no arguments opens a composite interactive screen:

```
Plugins
  ↑↓ navigate  SPACE toggle  ENTER configure/confirm  ESC done

  General Plugins
 → [✓] my-tool-plugin — Custom search tool
   [ ] webhook-notifier — Event hooks
   [ ] disk-cleanup — Auto-cleanup of ephemeral files [bundled]

  Provider Plugins
     Memory Provider          ▸ honcho
     Context Engine           ▸ compressor
```

- **General Plugins section** — checkboxes, toggle with SPACE. A row opens checked when the plugin is active right now: listed in `plugins.enabled`, or a bundled platform, backend or model provider (on without a list entry), or the selected provider of a category. Only rows you flip are written on exit: unticking adds the plugin to `plugins.disabled` (explicit off), ticking adds it to `plugins.enabled` and clears a stale disable. Opening the picker and leaving changes nothing.
- **Provider Plugins section** — shows current selection. Press ENTER to drill into a radio picker where you choose one active provider.
- Bundled plugins appear in the same list with a `[bundled]` tag.

Provider plugin selections are saved to `config.yaml`:

```yaml
memory:
  provider: "honcho"      # empty string = built-in only

context:
  engine: "compressor"    # default built-in compressor
```

### Enabled vs. disabled vs. neither

The CLI reports these states:

| State | Meaning | In `plugins.enabled`? | In `plugins.disabled`? |
|---|---|---|---|
| `enabled` | Loaded on next session | Yes | No |
| `invalid manifest` | Enabled, but `plugin.yaml` cannot be parsed. `list --enabled` keeps this row; `--plain` and `--json` send the reason to stderr. | Yes | No |
| `disabled` | Explicitly off — won't load even if also in `enabled` | (irrelevant) | Yes |
| `not enabled` | Discovered but never opted in | No | No |
| `missing` | Enabled, but its folder under `~/.hermes/plugins/` was deleted, so nothing loads | Yes | No |

The default for a newly-installed or bundled plugin is `not enabled`. `hermes plugins list` shows these states so you can tell what's been explicitly turned off vs. what's just waiting to be enabled.

For a `missing` plugin, `hermes plugins list` and `hermes doctor` print the command that reinstalls it. To forget it instead, run `hermes plugins remove <name>`, which also drops its settings, its sign-ins and its `plugins.enabled` entry.

In a running session, `/plugins` shows which plugins are currently loaded.

## Posting a live message

:::caution[Legacy native API]
`ctx.post_message` is deprecated for Python plugins. Use [`ctx.session.post(text)`](../../developer-guide/plugins/sdk/services.md#session-service-post) and edit the receipt it returns; start with the [Python SDK guide](../../developer-guide/plugins/sdk-guide.md).
Starting January 31, 2027, plugin catalog CI rejects Python plugins that still use it. [Migrate now](../../developer-guide/plugins/sdk-guide.md#migrate-a-native-plugin).
:::

A plugin can post one message into the conversation it is working for and update that same message
later, on any channel, with no per-platform code. Use it for live progress (a checklist while a long
tool runs, a plan card that changes as the plan is revised):

```python
def run_migration(args, **kwargs):
    status = ctx.post_message("Migrating: 0/3 tables")
    for i, table in enumerate(TABLES, 1):
        migrate(table)
        status.edit(f"Migrating: {i}/3 tables")
    status.edit("Migration done ✓")
    return tool_result({"migrated": len(TABLES)})
```

**Signatures:** `ctx.post_message(text: str) -> PluginMessage` and
`PluginMessage.edit(text: str) -> dict`. From `async` code that already runs on the gateway's event loop
(an async hook or slash-command handler) use `await ctx.apost_message(text)` and `await handle.aedit(text)`
instead; the sync forms refuse there with `error: "on_event_loop"` rather than deadlocking the loop.

**Which conversation.** The current conversation is the session bound to the calling code: a tool
handler or hook running in that session's turn, its slash command, or a hook fired for it. The plugin
never names a chat, so it cannot post anywhere else. A thread the plugin starts itself does not inherit
that binding (start it with `contextvars.copy_context().run(...)` if it should), and a timer, a cron
run or a process with no live gateway has no conversation at all.

**Never raises.** Every call returns a result. `handle.ok`, `handle.message_id` and `handle.error`
describe the last operation; `edit()` returns `{"ok", "message_id", "edited"}` plus
`"fallback": True` when it had to post a new message. Error codes: `no_conversation` (nothing is bound
in the calling context, the session is not live, or it belongs to another agent),
`gateway_unavailable`, `adapter_unavailable`, `send_failed`, `edit_failed`, `on_event_loop`, `timeout`.
A refused post returns a handle whose `edit()` is refused the same way, so the happy path needs no
branching. `timeout` means the gateway has not answered within 30 s: the operation keeps running and
its outcome still lands on the handle (`handle.pending` is true meanwhile), and the next `edit()` waits
for it first, so a slow post never leaves a message the handle cannot edit. An edit that the platform
refuses or that raises falls back to a fresh message the same way as a platform without edit support. Every post and edit is logged as `plugin_message plugin=<id> op=post|edit ...`.

What each surface does:

| Surface | `post_message` | `edit` |
|---|---|---|
| Messaging platforms that can edit (Telegram, Discord, Slack, Matrix, ...) | the adapter's normal `send` into the chat/thread | edits the same message in place |
| Platforms without edit support (SMS, email, plugin adapters that do not implement `edit_message`) | `send` | sends a new message; the handle follows it (`edited: False, fallback: True`) |
| Desktop and the Ink TUI | a keyed notice to the session's viewers (Desktop toast, TUI status line) | replaces that notice in place |
| Classic CLI (`hermes chat`) | queued as a notice line, printed at the end of the next turn (the classic CLI has no live notice slot) | each edit queues another line |

Text is clamped to the platform's message limit with an ellipsis (never split). It is plain text: an
adapter may render its own formatting, but the plugin should not depend on it. No permission is needed,
because the message can only reach the conversation that already invoked the plugin.
`ctx.post_message` is not available to plugins running in the out-of-process plugin host
(`plugins.isolation: host`): the handle is bound to the gateway's event loop and live adapter.

## Posting a card

:::caution[Not covered by the Python SDK yet]
`hermes_sdk` does not cover `ctx.post_card` yet. Starting January 31, 2027, plugin catalog CI rejects Python plugins that do not use the [Python SDK](../../developer-guide/plugins/sdk-guide.md). If your plugin needs this API, [ask for a seam now](../../developer-guide/plugins/sdk-guide.md#outside-the-current-sdk).
:::

:::caution[Experimental]
`ctx.post_card` is experimental, like [`ctx.fork_session`](../../developer-guide/plugin-llm-access.md#forking-the-sessions-own-agent-ctxfork_session):
the card shape and the result codes may change in a later release. Keep the call inside one small
function of your plugin that returns plain data. Treat a definite refusal as "no card", but never
fall back on an uncertain result as described below.
Under `plugins.isolation: host` a third-party plugin's `ctx.post_card` and `ctx.apost_card` exist but
raise `PluginHostUnsupported` (a `RuntimeError`), as `post_message` and `fork_session` do: the card is
admitted on the gateway's event loop into a session the Hermes process owns.
:::

A plugin can put a card into a conversation from anywhere, including a timer or its own background
thread, without starting a model turn. The card is saved in the session's history, so it is still there
after a reload. A card is display-only: people see it, and the model is told only that the plugin posted
a card with a core-derived opaque reference (one line, `[<plugin id> posted a card <opaque id>]`).
The reference is stable for that plugin and card id and saved in the row's content beside its display
metadata, so clients can match them. The plugin-chosen `id` stays in display metadata for rendering and
deduplication, never in model-facing content. A card saved by a Hermes version that wrote the plugin's
own id in that line keeps its row as it is, and an unchanged retry of it is still a `duplicate`. The model never reads the card's
text, directive or attrs. Hermes also strips those fields before handing transcript rows to memory
providers through `on_session_end()` or `on_pre_compress()`:

```python
result = ctx.post_card(
    {
        "id": "sugg_8f2c1a",
        "text": "Hermes thinks deploy-checklist could help your team.",
        "directive": {"name": "wisdom-share", "attrs": {"id": "sugg_8f2c1a"}},
    },
    session_key=session_key,
)
```

**Signature:** `ctx.post_card(card: dict, *, session_key: str | None = None, origin: Mapping | None = None) -> dict`,
and `await ctx.apost_card(...)` on the gateway's event loop. It never raises.

- `text` (1 to 2,000 characters) is required. It is what every surface without the plugin's card shows.
  It is never shown to the model.
- `directive` is optional. It names a [transcript directive](../../developer-guide/desktop-plugin-sdk.md) that
  the plugin's Desktop half registers in `transcript.directives`. Desktop renders that component with
  `attrs` (string values, at most 16 keys, 2,048 characters in all). If no plugin claims the name, the text
  is shown. The model never sees `attrs` either.
- `id` is optional. Posting the same `id` again with the same card does nothing (`status: "duplicate"`).
  Posting it with a different card is refused (`card_conflict`). A card is never edited: the plugin's
  component shows the current state for its `id`.

**Which conversation.** `session_key` names an existing session, and `origin` resolves an existing private-chat
session of the plugin's own agent. Unlike [`inject_message`](#injecting-messages), a card does not create a
new messaging session: there is no committed conversation to record it in yet. Without either target, the
session bound in the calling context is used. With no bound session either, the call is refused with
`no_conversation`. Group chats are refused (`group_not_allowed`).

**When it appears.** The card waits its place in the session's queue. An idle session shows it at once. A
running turn finishes first, and a message the person sent before the card runs before it. Posting a card
does not stop the session's background review or plugin forks, because no turn starts.

| Surface | What it shows |
|---|---|
| Desktop | the plugin's directive component inline in the transcript, or the text as a system row |
| Ink TUI, Web dashboard chat, and classic CLI | the text as a system line |
| Messaging platforms | nothing from core: the card is recorded in the session's history and the plugin sends its own native card through its adapter |

Result: `{"ok": True, "card_id", "status": "queued" | "duplicate"}`, or `{"ok": False, "error"}`.
`cancelled`, `post_failed` and `timeout` are **UNCERTAIN** and include `"certain": false`: the card
**may have landed**, even though no receipt reached the caller. Do not inject a fallback turn for
these results. Retry the same `id` and unchanged card to recover the durable duplicate receipt
without posting twice.
Expected refusals are `consent_required`, `invalid_target`, `no_conversation`, `group_not_allowed`,
`invalid_card`, `card_conflict`, `rate_limited` (more than 6 cards in 60 seconds for one session),
`gateway_unavailable` (no live gateway, or its loop closed while the card was on its way) and `on_event_loop`.
`cancelled` (the gateway stopped before answering), `post_failed` and `timeout` are uncertain as described
above. An internal admission refusal is reported as `refused`, not raised into the plugin. `refused` is certain:
nothing was queued, and the same card can be posted again. One expected case is a chat whose conversation moved
(for example a `/resume`) while the card was being admitted: the retry lands on the conversation the chat now has.
Like `inject_message`, the card is admitted from
the gateway's own context, never the caller's: a card posted from a session fork's tool handler or from a
hook inside a turn hands none of that turn's scopes to the session queue.

Cards need the `conversation.cards` capability. Declare it in `plugin.yaml` and grant it on the consent
screen. It is separate from `allow_gateway_injection` because a card runs no model and no tools, sends
nothing to a platform, and puts no plugin-authored text in front of the model or a memory provider: the
model is told a card was posted, never its text.

## Injecting Messages

:::caution[Legacy native API]
`ctx.inject_message` is deprecated for Python plugins. Use [`ctx.session.inject(text)`](../../developer-guide/plugins/sdk/services.md#session-service-inject) for the calling session; start with the [Python SDK guide](../../developer-guide/plugins/sdk-guide.md). The SDK does not cover the `session_key`, `origin` and `role` arguments yet: [ask for a seam](../../developer-guide/plugins/sdk-guide.md#outside-the-current-sdk) if you need them.
Starting January 31, 2027, plugin catalog CI rejects Python plugins that still use it. [Migrate now](../../developer-guide/plugins/sdk-guide.md#migrate-a-native-plugin).
:::

Plugins can inject messages into a CLI conversation, a known gateway session, or a new gateway session in a given chat using `ctx.inject_message()`:

```python
# The chat the plugin is working for (see "Without a session key" below; prefer passing session_key)
ctx.inject_message("New data arrived from the webhook", role="user")

# Existing gateway conversation
ctx.inject_message(
    "New data arrived from the webhook",
    role="user",
    session_key="agent:main:telegram:dm:123456789",
)

# Start (or continue) the session for a chat/thread, e.g. a Discord forum post the plugin just opened
ctx.inject_message(
    "Review the attached spec and post a plan here.",
    origin={
        "platform": "discord",
        "chat_id": "1290000000000000000",   # the forum post (thread) id
        "chat_type": "thread",
        "thread_id": "1290000000000000000",
        "user_id": "123456789012345678",    # who the turn runs as; must pass the gateway's allowlist
        "user_name": "Desk Orchestrator",
    },
)
```

**Signature:** `ctx.inject_message(content: str, role: str = "user", *, session_key: str | None = None, origin: Mapping[str, Any] | None = None) -> bool`

Plugins run in the gateway on every local surface (classic CLI, TUI and Desktop), so an injected message never cancels work in progress:

- If the target session is **idle**, the message starts a new turn.
- If it is **mid-turn**, the message waits in that session's queue and runs as the next turn after the current one finishes; the running tool is not interrupted.
- For non-`"user"` roles, the content is prefixed with `[role]` (e.g. `[system] ...`).
- Returns `True` when a host accepted the message (see the per-host rules below).

Without a session key (`session_key` and `origin` both omitted), when the plugin runs in the gateway (or its plugin host) — which is where plugins run for classic CLI, TUI and Desktop sessions — the gateway picks the chat:

1. If the plugin is handling a local session's own call (its slash command, a hook fired for that session, or a tool or hook in its turn), the message goes to that session. This never guesses, however many sessions are open.
2. With no session in the calling context (a timer, a background thread — a thread the plugin starts does not inherit the call's context), it goes to the one local session of the plugin's agent that was started by the classic CLI (`hermes chat`) and has a viewer attached. TUI and Desktop sessions, messaging chats and other agents' sessions are never picked this way.
3. Otherwise (no such session, or several) it is refused: `False`, nothing is injected anywhere, and the gateway log names the plugin and says to pass a session key.

The chosen session receives the text as a queued input, the same way as a keyed injection; it needs the `allow_gateway_injection` permission below. When that is a classic CLI session, the turn and its reply are in the session's transcript, but the attached classic CLI does not display them. A call made for a messaging chat without a key is refused, as before. Prefer passing `session_key`: a key-less call can be refused when the chat is ambiguous, and key-less injection may be retired later.

In gateway mode with a key:

- `session_key` must identify an existing gateway session. It is the stable routing key, not the CLI session ID.
- Hermes reuses that session's stored platform, chat, thread, agent, and conversation history. Plugins cannot change that route through `session_key`.
- The session must belong to the plugin's own agent: the key of another agent's chat or local session gets `False` right away, with the reason in the gateway log.
- Hermes rechecks the stored route against the gateway's current authorisation rules before dispatch.
- Routes that relied only on an adapter-time or upstream authorisation decision are rejected unless Hermes can revalidate them from current core allowlists, pairing, or explicit allow-all configuration.
- Injected text is always conversational input. It cannot invoke slash commands, approve tools, or resolve pending confirmation and clarification prompts.
- The route and conversation are pinned while dispatch is pending. Hermes drops the request if topic recovery changes the route or the session rotates before handling starts.
- The request enters the platform adapter's normal message path. Active sessions use the existing busy-session queue rather than starting a competing turn.
- Returns `True` when the live gateway accepts the request for asynchronous dispatch. This does not confirm that the agent turn or platform delivery has completed.
- Returns `False` when both `session_key` and `origin` are given, neither is given and no chat is chosen (above), the permission is not granted, or no live host can accept the request. Unknown or unroutable session keys discovered after asynchronous acceptance are written to the gateway log.

Starting a session with `origin` (gateway mode only):

- `origin` uses the same shape as a stored session origin (`SessionSource.to_dict()`): `platform` and `chat_id` are required; `chat_type`, `thread_id`, `user_id`, `user_name`, `chat_name` and the other origin fields are optional. Use it when no session exists yet — for example, a bot-authored forum post, which platforms like Discord never deliver back to the bot as an inbound message.
- The session is created in **the plugin's own agent** (the agent whose plugin manager loaded it) through the normal session path, with a fresh prompt and an empty history, and the reply is delivered to that chat/thread. If the chat already has a session in that agent, the text joins it exactly like a human message would (the busy-session queue applies), so a human follow-up in the same thread continues the same session.
- Under the gateway's session authority (every gateway-owned session), the plugin turn is committed to that session's durable FIFO and borrows the connector provenance of a human message already admitted there. An `origin` whose chat has **no human message admitted yet** (no session, or a session with no committed human turn) is therefore refused: `inject_message` returns `False` right away and the gateway log says "has no human message admitted yet". Hermes never mints platform provenance for a chat the platform did not deliver. Have the first message in that chat come from the platform (or a human), then inject with `origin` or `session_key`.
- A plugin can never target another agent. `False` is returned (with the reason in the gateway log) when the origin names a different `profile`, when the gateway's own agent routing sends that chat to a different agent, when the plugin's agent is not served by this gateway, or when that agent has no connected adapter for `platform` — another agent's bot is never borrowed. On a multiplexed gateway the turn runs under the plugin's agent home and secrets.
- Authorisation is not bypassed: the origin's user must pass the gateway's current allowlists, pairing, or allow-all configuration for that agent, the same check as the `session_key` path. Choose a `user_id` that is authorised, or the request is dropped at dispatch and logged.
- The same text rules apply: no slash commands, approvals, or prompt resolution. The permission below is read from the plugin's own agent `config.yaml`.

Ink TUI (`hermes --tui`) and the desktop / dashboard chat are a third host. They do not set the classic CLI reference and they do not register on the messaging-gateway injector — those two hosts stay separate so a live gateway cannot clobber the TUI (or the reverse). Pass the session's durable `session_key` (the `ses_…` id), not the ephemeral UI session id. Hermes queues the text on that session's prompt queue: a busy session keeps the message for the next turn, an idle session starts one. A key that is not a live TUI session is left for the messaging gateway when one is running, and is never rerouted to a different chat.

This enables plugins like remote control viewers, messaging bridges, or webhook receivers to feed messages into the conversation from external sources.

Gateway injection can send an agent response to an external messaging platform. It is disabled by default for every plugin. Grant it per plugin in `config.yaml`:

```yaml
plugins:
  entries:
    my-plugin:
      allow_gateway_injection: true
```

:::warning
Only grant gateway injection to plugins you trust. Hermes checks this host API permission, restricts it to existing session routes or new sessions in the plugin's own agent, and applies current authorisation, but Python plugins run in-process and this setting is not a sandbox.
:::

:::note
This plugin API does not expose a public HTTP endpoint or CLI command for external processes. The plugin must already know the target gateway `session_key`, for example from its own trusted configuration or previously retained session state.
:::

## Pausing and observing running session turns

`inject_message` queues input *behind* a running turn; it can neither observe nor stop a turn that is already running. Two companion calls cover that case on the live gateway's sessions:

```python
running = ctx.list_running_sessions()
# [{"session_key": "agent:main:telegram:dm:42", "session_id": "…", "model": "llama3-70b",
#   "platform": "telegram", "pending": False}, …]

stopped = ctx.interrupt_session("agent:main:telegram:dm:42")
```

- `list_running_sessions()` returns every session of the plugin's own agent with a turn in flight — enough to decide which turns a plugin can act on (for example, every session whose `model` is a local model) without touching runner internals. Sessions of another agent never appear. Each entry also carries the session's `platform` (e.g. `telegram`, `cli`, an automation adapter), so a plugin can exclude non-interactive runs from bulk actions, and `pending: true` for a queued follow-up that has not started generating yet — a plugin waiting for a true idle boundary sees queued work instead of a silently empty list. `[]` when no live gateway can answer (a classic CLI or TUI-only process).
- `interrupt_session(session_key)` hard-interrupts that session's running turn — the same Stop a user sends from the desktop or a messaging platform. The turn is **paused, not lost**: its context is kept, and the next message in that chat resumes it. `True` means the gateway accepted the request; the interrupt itself runs asynchronously and is checked against the turn's generation, so a turn that settled in the meantime is left alone and a newer turn is never touched. `False` (with the reason in the gateway log) when the key names no running turn (a queued `pending` turn is refused too — it has not started), the session belongs to another agent, or no live gateway is available.

Both calls are scoped to the plugin's own agent's sessions, exactly like keyed injection.

Example — managing a local model (the gaming-mode pattern): poll `list_running_sessions()`, and
before unloading the model from VRAM, wait until no session has a turn on it left. New local turns
stay blocked meanwhile with a `pre_llm_call` veto, and paused sessions resume with the next message
(or an injected `continue` via `inject_message`):

```python
local = {"qwen4-35b:latest"}
while True:
    active = [r for r in ctx.list_running_sessions() if r["model"] in local]
    if not active:
        break  # no local turn running anymore
    time.sleep(3)
```

Queued turns report no `model` yet (`pending: true`); if the plugin has no veto to stop a queued
local turn from starting, wait for those entries too before unloading.

Pausing turns is a control operation, so it carries its own opt-in, separate from injection:

```yaml
plugins:
  entries:
    my-plugin:
      allow_gateway_session_control: true
```

:::warning
Only grant session control to plugins you trust: a plugin with this permission can pause any running turn of its own agent's sessions (for example, to free a local model from VRAM while the user plays a game). It cannot see or stop sessions of other agents, and it cannot read a turn's conversation — only that a turn is running, in which session, with which model, and on which platform.
:::

## Plugin code inside the gateway

:::caution[Legacy native API]
The `ctx.*` and `hermes_cli.plugin_session` calls in this section are deprecated for Python plugins. Use [`ctx.session`](../../developer-guide/plugins/sdk/services.md#session-service), which has the working directory, surface, source, turn client, viewers and fork origin; start with the [Python SDK guide](../../developer-guide/plugins/sdk-guide.md). The SDK does not cover `active_clients()` yet: [ask for a seam](../../developer-guide/plugins/sdk-guide.md#outside-the-current-sdk) if you need it.
Starting January 31, 2027, plugin catalog CI rejects Python plugins that still use them. [Migrate now](../../developer-guide/plugins/sdk-guide.md#migrate-a-native-plugin).
:::

Hooks, tools and injected turns of every chat and every local session (CLI, TUI, Desktop) run in the one gateway process, not in the client you launched. Some process-level habits from the classic CLI do not carry over:

- `os.getcwd()` is the gateway's own directory, shared by every session; Hermes never changes it. Use `ctx.session_cwd()` for the working directory of the session the hook or tool runs for: the workspace a CLI/TUI/Desktop session was started in, or the agent's terminal cwd for a chat (`""` when there is none). Pass it as `cwd=` to subprocesses. It reads the session from the running turn, so it works in code that runs for a session: turn hooks, tool handlers and approval hooks. Ingress hooks such as `pre_gateway_dispatch` run before the message is admitted to any session; there it returns the agent's terminal cwd, or `""` when none is configured.
- `ctx.session_surface()` names the calling session's client: `"cli"`, `"tui"`, `"desktop"`, `"acp"`, or the messaging platform (`"telegram"`, …); `""` outside a session.
- `hermes_cli.plugin_session.session_client()` returns the client that created the calling local session, as it named itself on `session.create` (`{"name": "my-client", "version": "1.2.0"}`; `version` only when sent), or `None`: outside a session, for a messaging chat, and for a client that sent no name (the TUI, Desktop, the classic CLI and ACP send none today). Under `plugins.isolation: host` the plugin's process has no session context, so read `info["client"]` in a system prompt section instead. The name is a label the client chose, not an authentication: never grant anything, or skip a check, because of it.
- `hermes_cli.plugin_session.turn_client()` (also `ctx.turn_client()`) returns the client that submitted the turn running now, as its connection announced itself (`{"name": "hermes-desktop", "version": "2.1.0", "kind": "desktop"}`; `version` and `kind` only when sent), or `None`: outside a turn, in a delegated child, for a client that announced nothing, and for a messaging, cron or other automation turn. Desktop, the Webapp, the TUI (`{"name": "hermes-tui", "kind": "tui"}`) and the interactive classic CLI (`{"name": "hermes-cli", "kind": "cli"}`) announce themselves; a `/goal`, `/loop` or background-result turn in the TUI or the CLI reads `None`, and so does a one-shot `hermes chat -q` run. `hermes_cli.plugin_session.session_viewers()` (also `ctx.session_viewers()`) lists the clients attached to the calling session right now, one dict per connection: `name` and `kind` (`None` when it announced nothing), `idle_seconds` since the user's last input there (`None` when none was seen), `basis` (`"system"`: the device's idle clock, `"page"`: input inside the Hermes window, `"input"`: only what the gateway saw itself) and `can_alert` (whether that client can get the user's attention itself; `None` while no report of that client counts for this session, and a report that leaves it out says `True`). It is `[]` when the calling code is bound to no session, in a delegated child, in a managed worker, and when the session is not live. `hermes_cli.plugin_session.active_clients()` (also `ctx.active_clients()`) lists every live client connection across the gateway process with the same dict shape (`name`, `kind`, `idle_seconds`, `basis`, `can_alert`), reading connection-level presence across all served profiles rather than only viewers attached to the calling session (deduplicated per transport; `[]` in a delegated child, in a managed worker, and outside a gateway process). `hermes_cli.plugin_session.turn_origin()` (also `ctx.turn_origin()`) names the Hermes producer of the turn running now, only where Hermes knows it: `"process_notification"` for a turn a background process's completion, watch match or liveness tick started, `"delegation_result"` for an async delegation's result re-entering its parent session, and `"kanban_wake"` for a turn a Kanban card's terminal event woke in its subscriber's session. It is `None` for every other turn, whoever started it: typed in a client (whether or not its connection announced itself), sent on a messaging chat, an API request, a Bot Chat delivery or `hermes peer dm`, a restart resuming an interrupted turn, a goal continuation, cron, `/loop` ticks and other automation wakes, a message a plugin injected, and a steer or interrupt text that runs as the next turn. It is `None` too outside a turn, in a delegated child, in a detached fork (a plugin fork, a side question or a background review: `fork_origin()` is not empty), in a managed worker and in a plugin's own slash command. Once a person's input joins the running turn (an accepted steer or redirect: Steer or `/steer` in a client, a steered or redirected chat message), it is `None` for the rest of that turn, since the reply now answers that person too; a steer that is refused changes nothing. More values may be added later, so compare against the ones you handle rather than testing for `None`. `turn_client()` is `None` both for a client that announced nothing and for a process or delegation wake; `turn_origin()` tells those two apart. Under `plugins.isolation: host` the two forms answer differently: the module-level `plugin_session.turn_client()` / `turn_origin()` / `session_viewers()` / `active_clients()` run in the plugin's own process, which has no gateway and no turn, so they always return `None` / `None` / `[]` / `[]` there, while `ctx.turn_client()` / `ctx.turn_origin()` / `ctx.session_viewers()` / `ctx.active_clients()` call back into the gateway with the calling hook's context and answer as they would in-process. Use the `ctx` form in a plugin that may run hosted; the module-level form answers only inside the gateway process. Both read the calling context, so they answer for the right session in turn hooks such as `post_llm_call` and `on_session_end`. In the plugin's own slash command no turn is running: `turn_client()` is `None` there, and `session_viewers()` answers for the session the command was typed in. A notification plugin uses them to skip a phone alert while the user is active at a computer. Detect them with `getattr(plugin_session, "turn_client", None)` (and `"turn_origin"` / `"active_clients"`, which are newer). Like `session_client()`, these are labels and reports the clients chose: never grant anything on them.
- `hermes_cli.plugin_session.webhook_delivery_platforms()` (also `ctx.webhook_delivery_platforms()`) says where a turn a [webhook route](../messaging/webhooks.mdx) started already delivers its reply: the route's `deliver` target names, lower-cased, each once, in the route's order, such as `("push",)`, `("telegram",)` or `("github_comment",)`. A route that only logs (`deliver: log`) reads `()`. It is `None` for every turn no webhook route started, outside a turn, in a delegated child, in a detached fork (`fork_origin()` is not empty) and in a managed worker. A plugin rewrite of the event in `pre_gateway_dispatch` keeps it. It returns only target names, never secrets, chat ids, thread ids or the route's other delivery settings, so a platform plugin never has to read the webhook subscription file or another agent's config to learn it. A notification plugin uses it to skip its own alert when the webhook turn already delivers to its platform: `if "push" in (ctx.webhook_delivery_platforms() or ()): return`. As with `turn_origin()`, under `plugins.isolation: host` the module-level form always returns `None` in the plugin's own process; `ctx.webhook_delivery_platforms()` asks the gateway in the calling hook's context and answers as it would in-process.
- `hermes_cli.plugin_session.session_source()` (also `ctx.session_source()`) returns the label the calling session was created with, its `source`: `"cli"`, `"tui"`, `"gui"` or `"acp"` for a chat opened in that client, `"tool"` for a run a third-party integration launched (`hermes chat --source tool`), `"oneshot"` for a finite `chat -q` / `-z` run. Any other non-empty value is a label Hermes gives a session it starts itself. It is a launch label, not proof that a person is waiting. `""` says only that no launch policy is bound, not who started the session: it is what you get outside a session, for a person's messaging chat turn (use `session_surface()` for the platform there) and for a cron run (use `ctx.current_cron_execution()` to recognize one). A delegated child reads its parent session's label. It reads only the running turn, never the process environment.
- `hermes_cli.plugin_session.in_delegated_child()` (also `ctx.in_delegated_child()`) is `True` while the calling code runs for a `delegate_task` child, `False` otherwise. Pass `include_subprocesses=True` to also get `True` in a process a delegated child started, such as a terminal command it ran.
- `hermes_cli.plugin_session.fork_origin()` (also `ctx.fork_origin()`) is `""` for a session's own agent and every other regular agent (CLI, gateway, cron, subagent). Inside a detached fork Hermes runs beside a turn it returns the fork's label: `"background_review"` (the self-improvement review), `"side_question"` (`/btw` or `ctx.side_question()`), or `"plugin_fork:<plugin id>"` for a fork started with `ctx.fork_session()`. A notification plugin uses these three to alert only for the user's own turn: `if ctx.in_delegated_child() or ctx.fork_origin(): return`. Under `plugins.isolation: host` use the `ctx` forms: they run in the gateway in the calling hook's context, while the module-level forms answer for the plugin's own process.
- `print()` output goes to the gateway's `gateway-stdio.log`, not to your terminal. Use `logging` instead.
- `input()` gets end-of-file: the gateway has no terminal. Ask through a tool result or a slash command.

In the classic CLI process itself (for example a plugin slash command), `ctx.session_cwd()` is the launch directory and `ctx.session_surface()` is `"cli"`.

## A plugin with its own chat client

:::caution[Legacy native API]
`ctx.register_cli_command` is deprecated for Python plugins. Use [`@plugin.cli_command(...)`](../../developer-guide/plugins/sdk/plugin.md#plugin-cli-command); start with [Add a CLI subcommand](../../developer-guide/plugins/sdk-guide.md#add-a-cli-subcommand). The SDK does not cover the `hermes_cli` launcher and worktree helpers in this section yet: [ask for a seam](../../developer-guide/plugins/sdk-guide.md#outside-the-current-sdk) if you need them.
Starting January 31, 2027, plugin catalog CI rejects Python plugins that still use it. [Migrate now](../../developer-guide/plugins/sdk-guide.md#migrate-a-native-plugin).
:::

A plugin can add a command (`hermes <name>`, through `ctx.register_cli_command`) that starts its own chat frontend. The frontend attaches to the agent's shared gateway with `hermes gateway attach --json` (see [Programmatic integration](../../developer-guide/programmatic-integration.md)).

The command exists only when the plugin runs inside the Hermes process (`plugins.isolation: in_process`, the default). With `plugins.isolation: host`, Hermes skips `ctx.register_cli_command`, and `hermes <name>` is not a command.

Three imports do what the Hermes terminal client's launcher does around its own client:

- `hermes_cli.gateway_chat.shell_client_env()` returns the allowlisted variables of the shell that ran your command, as a dict. Call it in the launcher, before you change the environment, and send the dict as `client_env` on `session.create`. The session's commands then run with the user's `PATH`, virtual environment and toolchain variables. Names that look like credentials are left out, and the gateway filters the dict again by its own rules.
- `hermes_cli.chat_launch.hermes_command(args)` returns the argv that runs this Hermes install with `args`. It needs no `PYTHONPATH`; the child serves the agent named by the inherited `HERMES_HOME`. Give it to your frontend for `hermes gateway attach`, instead of `hermes` from `PATH` (which may be another install) or `sys.executable` (which an update may replace).
- `hermes_cli.chat_launch.print_exit_summary(session_id, command=...)` prints the lines Hermes shows when a chat ends: how to resume the session, its id, title, message count and tokens. Call it after your frontend exits, with your own command name. It prints nothing for a session with no messages. The lines name two ways to resume, `--resume <id>` (a short id) and `-c "<title>"`, so your command must accept both.

```python
import json
import os
import subprocess
import tempfile


def _arguments(parser):
    # The exit summary prints `hermes my-client --resume <id>` and `hermes my-client -c "<title>"`.
    parser.add_argument("--resume", "-r", metavar="ID")
    parser.add_argument("--continue", "-c", dest="title", metavar="TITLE")


def _session_to_resume(args):
    wanted = args.resume or args.title
    if not wanted:
        return None  # a new chat: a new profile has no session store to open yet
    from hermes_constants import get_hermes_home
    from hermes_state import SessionDB

    db = SessionDB(db_path=get_hermes_home() / "state.db", read_only=True)
    try:
        # The summary prints a short id: resolve_session_id takes a unique prefix.
        found = db.resolve_session_id(args.resume) if args.resume else db.resolve_session_by_title(args.title)
    finally:
        db.close()
    if not found:
        raise SystemExit(f"hermes my-client: no session matches {wanted!r}")
    return found


def _run_chat(args):
    from hermes_cli.chat_launch import hermes_command, print_exit_summary
    from hermes_cli.gateway_chat import shell_client_env

    env = dict(os.environ)
    env["MY_CLIENT_ENV"] = json.dumps(shell_client_env())
    env["MY_ATTACH_COMMAND"] = json.dumps(hermes_command(["gateway", "attach", "--json", "--start"]))
    env["MY_RESUME"] = _session_to_resume(args) or ""  # the frontend sends it with session.resume
    # One file for this launch: the frontend writes {"session_id": ...} there for the session it shows.
    fd, session_file = tempfile.mkstemp(prefix="my-client-", suffix=".json")
    os.close(fd)
    env["MY_SESSION_FILE"] = session_file
    try:
        subprocess.run(["my-client"], env=env)
        with open(session_file, encoding="utf-8") as f:
            shown = f.read()
    finally:
        os.unlink(session_file)
    if shown:  # empty when the client left before it opened a session
        print_exit_summary(json.loads(shown)["session_id"], command="hermes my-client")


def register(ctx):
    ctx.register_cli_command("my-client", "Chat in my client", _arguments, _run_chat)
```

### `-w`: run the session in a fresh worktree

The same launcher can offer `-w` the way `hermes --tui -w` does. It calls three functions from `hermes_cli.session_worktree`:

- `create()` before the client starts. It makes a new git worktree of the repository the user is in, under `<repo>/.worktrees/`, on its own `hermes/` branch. It returns `{"path", "branch", "repo_root", "base"}`, or `None` when no tree could be made (it has already printed why). Send `path` as the `cwd` of `session.create`.
- `restore(session_id)` before the client attaches to a resumed session. Pass the full session id. When that session ran in a `-w` tree that an earlier quit removed, it makes the tree again at the same path and returns the path. Otherwise it returns `None`. Without it, the gateway refuses every turn of that session with `workspace_unavailable`.
- `finish(info, session_id, ask=...)` after the client exits, in a `finally` block, so a client that fails to start does not leave the tree behind. Pass `ask=True` after a clean exit: a tree with uncommitted or unpushed work then gets a keep / archive / discard question on the terminal. Call it only after your client has given the terminal back. A clean tree that nothing still uses is removed with its branch. A kept tree is handed to `session_id`, so Hermes keeps it while that session can be resumed.

Do not make the tree yourself with `git worktree add`. Hermes regularly removes old idle trees under `.worktrees/`. It keeps a locked tree only when the lock reason is one Hermes wrote, so it can remove your tree while a stored session still runs in it.

```python
import os

from hermes_cli.session_worktree import create, finish, restore

resume = _session_to_resume(args)  # the full session id, from the launcher above
info = create() if args.worktree else None
if args.worktree and info is None:
    raise SystemExit(1)
if resume and not args.worktree:
    restore(resume)
code, session_id = None, resume
try:
    code, session_id = run_my_client(cwd=info["path"] if info else os.getcwd(), resume=resume)
finally:
    if info:  # also when the client did not start, or Ctrl+C reached the launcher
        finish(info, session_id, ask=code == 0)
```

## Calling MCP servers from plugins

:::caution[Legacy native API]
`ctx.call_mcp` is deprecated for Python plugins. Use [`services.mcp.call(server, tool, args)`](../../developer-guide/plugins/sdk/services.md#mcp-service-call), which needs the same `mcp_allowlist` grant; start with the [Python SDK guide](../../developer-guide/plugins/sdk-guide.md).
Starting January 31, 2027, plugin catalog CI rejects Python plugins that still use it. [Migrate now](../../developer-guide/plugins/sdk-guide.md#migrate-a-native-plugin).
:::

`ctx.call_mcp()` lets a plugin call a tool on one of the user's configured MCP servers — synchronously, from any hook or tool handler — routing through Hermes' existing native MCP client (same connections, trust-tier gates, circuit breaker, and reconnect logic as model-invoked MCP tools; never a parallel client).

```python
result = ctx.call_mcp(
    "knowledge_rag",            # server name from mcp.servers
    "query_knowledge",          # tool on that server
    {"query": "deploy runbook"},
    timeout=30,                 # seconds; clamped to 1–600
)
if result["ok"]:
    print(result["result"])
else:
    print("MCP error:", result["error"])
```

**Signature:** `ctx.call_mcp(server: str, tool: str, arguments: dict | None = None, timeout: float = 30) -> dict`

Returns a stable envelope: `{"ok": True, "result": ...}` (plus `structuredContent` when the server provides it) or `{"ok": False, "error": "..."}`. A JSON result or `structuredContent` always arrives whole and parseable. A text result or error over 100,000 characters is cut with a visible marker and flagged with `"truncated": True`.

### Security: default-off, per-server allowlist

A plugin has **no MCP access by default**. The operator must grant each server explicitly in `config.yaml`:

```yaml
plugins:
  entries:
    my-plugin:
      mcp_allowlist: ["knowledge_rag", "github"]
```

- Calling a server not in the list raises `PermissionError` naming the exact config key to set.
- The grant is per-server and per-plugin — never ambient authority over every configured server, and `"*"` wildcards are not honored.
- Every call has an enforced timeout (default 30 s) so a hung MCP server cannot stall the hook or tool pipeline that invoked it.
- MCP servers return untrusted content. Treat `result` as data, not instructions — don't feed it into privileged decisions (approvals, command execution) without validation.

:::warning
Granting `mcp_allowlist` gives the plugin the same access to that MCP server as the model has — including any write-capable tools the server exposes (subject to the server's `trust` tier gates). Grant only servers the plugin genuinely needs.
:::

See the **[Python SDK guide](../../developer-guide/plugins/sdk-guide.md)** for tools, hooks, services, testing and migration. The [legacy guide](../../developer-guide/plugins/index.md) documents `register(ctx)` handler contracts and schema format for existing plugins.
