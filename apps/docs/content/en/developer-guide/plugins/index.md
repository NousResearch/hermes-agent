---
sidebar_label: "Build a Plugin (legacy API)"
slug: /developer-guide/plugins
title: "Build a Hermes Plugin"
description: "Step-by-step guide to building a complete Hermes plugin with tools, hooks, data files, and skills"
---

# Build a Hermes Plugin

:::caution[Legacy native API — use the Python SDK]
`register(ctx)` and direct `ctx.register_*` registration are **deprecated for Python plugins**. Start with the [Python SDK guide](./sdk-guide.md) (`hermes_sdk`) and the [SDK reference](./sdk/index.md).

- **Catalog deadline: January 31, 2027.** Starting then, plugin catalog CI rejects Python plugins that do not use `hermes_sdk`, both new submissions and updates to plugins already in the catalog. Until then, CI only warns. [Migrate your plugin](./sdk-guide.md#migrate-a-native-plugin) now and finish before that date.
- **Missing a seam?** If the SDK lacks something your plugin needs, [open an issue](https://github.com/NousResearch/hermes-agent/issues/new?template=feature_request.yml) and reach out on [Discord](https://discord.gg/NousResearch) early. See [what to include](./sdk-guide.md#outside-the-current-sdk).
- **Installed legacy plugins still load.** Removing the legacy API from Hermes follows the [deprecation policy](#deprecation-policy).
- **Not deprecated:**
  - The [Desktop Plugin SDK](../desktop-plugin-sdk.md) (`@hermes/plugin-sdk`).
  - Web dashboard extensions (`dashboard/manifest.json`).
  - Config-driven and drop-in surfaces: MCP servers, shell hooks, `HOOK.yaml` gateway hooks and custom TTS/STT commands.
:::

This page documents the native registration API for existing plugins.

:::info[Not sure which guide you need?]
Hermes has several distinct pluggable interfaces — some use the Python SDK (`hermes_sdk`), others are config-driven or drop-in directories. Use this map first:

| If you want to add… | Read |
|---|---|
| Custom tools, hooks, slash commands, skills, or CLI subcommands | [Python SDK guide](./sdk-guide.md). **This guide** covers the legacy `register(ctx)` API for existing plugins |
| A **native desktop app** extension (panes, pages, status bar, palette, themes) | [Desktop Plugin SDK](../desktop-plugin-sdk.md) |
| A **web dashboard** extension (tabs, shell slots, themes) | [Extending the Dashboard](../../user-guide/features/extending-the-dashboard.md) |
| An **LLM / inference backend** (new provider) | `plugin.model_provider(...)` or `plugin.provider(...)` with [`ProviderProfile`](./sdk/provider-profile.md#provider-profile) · legacy: [Model Provider Plugins](../model-provider-plugin.md) |
| A **gateway channel** (Discord/Telegram/IRC/Teams/etc.) | `plugin.platform(...)` with [`Platform`](./sdk/platform.md#platform) · legacy: [Adding Platform Adapters](../adding-platform-adapters.md) |
| A **memory backend** (Honcho/Mem0/Supermemory/etc.) | `plugin.memory(factory)` with [`MemoryProvider`](./sdk/providers.md#memory-provider) · legacy: [Memory Provider Plugins](../memory-provider-plugin.md) |
| A **context-compression engine** | `plugin.provider(...)` with [`ContextEngine`](./sdk/providers.md#context-engine) · legacy: [Context Engine Plugins](../context-engine-plugin.md) |
| An **image-generation backend** | `plugin.provider(...)` with [`ImageGenProvider`](./sdk/providers.md#image-gen-provider) · legacy: [Image Generation Provider Plugins](../image-gen-provider-plugin.md) |
| A **video-generation backend** | `plugin.provider(...)` with [`VideoGenProvider`](./sdk/providers.md#video-gen-provider) · legacy: [Video Generation Provider Plugins](../video-gen-provider-plugin.md) |
| A **web-search / extract backend** | `plugin.provider(...)` with [`WebSearchProvider`](./sdk/providers.md#web-search-provider) · legacy: [Web Search Provider Plugins](../web-search-provider-plugin.md) |
| A **cloud browser backend** (Browserbase-style CDP session provider) | `plugin.provider(...)` with [`BrowserProvider`](./sdk/providers.md#browser-provider) · legacy: [Browser Provider Plugins](../browser-provider-plugin.md) |
| A **delegation strategy** (pick an agent or a named model per subagent) | `plugin.provider(...)` with [`DelegationProvider`](./sdk/providers.md#delegation-provider) · legacy: [Delegation Provider Plugins](../delegation-provider-plugin.md) |
| A **computer-use driver** (desktop control behind the `computer_use` tool) | `plugin.provider(...)` with [`ComputerUseProvider`](./sdk/providers.md#computer-use-provider) · legacy: [Computer-use backend plugins](#computer-use-backend-plugins) |
| A **secret-manager backend** (vault / password manager / OS keystore) | `plugin.provider(...)` with [`SecretSource`](./sdk/providers.md#secret-source) · legacy: [Secret Source Plugins](../secret-source-plugin.md) |
| A **Webapp / dashboard OIDC/auth provider** | [Webapp Authentication — custom providers](../../user-guide/features/webapp-auth.md#custom-providers) — legacy `ctx.register_dashboard_auth_provider()`, [not covered by the SDK yet](./sdk-guide.md#outside-the-current-sdk) |
| A **TTS backend** (any CLI — Piper, VoxCPM, Kokoro, voice cloning, …) | [TTS custom command providers](../../user-guide/features/tts.md#custom-command-providers) — config-driven, no Python needed |
| An **STT backend** (custom whisper / ASR CLI) | [Voice Message Transcription](../../user-guide/features/tts.md#voice-message-transcription-stt) — set `HERMES_LOCAL_STT_COMMAND` to an argv-tokenized template |
| **External tools via MCP** (filesystem, GitHub, Linear, any MCP server) | [MCP](../../user-guide/features/mcp.md) — declare `mcp_servers.<name>` in `config.yaml` |
| **Gateway event hooks** (fire on startup, session events, commands) | [Event Hooks](../../user-guide/features/hooks.md#gateway-event-hooks) — drop `HOOK.yaml` + `handler.py` into `~/.hermes/hooks/<name>/` |
| **Shell hooks** (run a shell command on events) | [Shell Hooks](../../user-guide/features/hooks.md#shell-hooks) — declare under `hooks:` in `config.yaml` |
| **Additional skill sources** (custom GitHub repos, private skill indexes) | [Skills](../../user-guide/features/skills.md) — `hermes skills tap add <repo>` · [Publishing a tap](../../user-guide/features/skills.md#publishing-a-custom-skill-tap) |
| A **plugin-served skill catalog** with provider-owned review and installation | [Skill catalog providers](../skill-catalog-provider.md), experimental legacy `ctx.register_skill_catalog`, [not covered by the SDK yet](./sdk-guide.md#outside-the-current-sdk) |
| A first-class **core** inference provider (not a plugin) | [Adding Providers](../adding-providers.md) |

See the full [Pluggable interfaces table](../../user-guide/features/plugins.md#pluggable-interfaces--where-to-go-for-each) for a consolidated view of every extension surface including config-driven (TTS, STT, MCP, shell hooks) and drop-in directory (gateway hooks) styles.
:::

:::caution[Third-party-product plugins ship standalone — not into the core tree]
Plugins that integrate **someone else's product or project** — observability/metrics backends, vendor SaaS connectors, analytics dashboards, paid-service tie-ins — are built and distributed as **standalone plugin repos**, not merged into `NousResearch/hermes-agent`. Users install them into `~/.hermes/plugins/` or via a pip entry point; everything in this guide works the same way from a standalone repo. This is a coupling-and-maintenance decision (the core moves fast and we don't own your backend), not a quality bar — a plugin can be excellent and still belong in its own repo. Promote it in the Nous Research Discord `#plugins-skills-and-skins` channel. See [CONTRIBUTING.md](https://github.com/NousResearch/hermes-agent/blob/main/CONTRIBUTING.md) for the policy.
:::

:::tip[Already built in: check here before you hand-roll it]
Hermes already ships these for plugin authors:

- **Run the catalog check locally:** `hermes plugins validate /path/to/your-plugin --install-deps` runs the same check catalog CI runs. See [Submitting to the Plugin Catalog](./catalog-submission.md).
- **Test your plugin in isolation:** `hermes plugins doctor [path-or-id]` runs the same discovery, manifest parser, `register(ctx)` and registries Hermes uses, with a temporary `HERMES_HOME`. See [Validate with Plugin Doctor](#validate-with-plugin-doctor).
- **Keep state across updates:** `plugin_data_dir()` and `plugin_db()` give your plugin a data directory that survives `hermes plugins update` and `remove` and follows the active agent. See [Store durable state](#store-durable-state).
- **Declare Python dependencies:** list them under `python_dependencies` in `plugin.yaml`, or in a `pyproject.toml` next to it. See [Python dependencies](#python-dependencies).
- **Ship skills with your plugin:** register them with `ctx.register_skill()`. See [Bundle skills](#bundle-skills).
- **Ask for privileged host surfaces:** declare them under `capabilities:` so users get a single consent screen. See [Declaring capabilities](#declaring-capabilities).
- **Make LLM calls:** use `ctx.llm`, which comes with host-owned credentials and a fail-closed trust gate. See [Plugin LLM Access](../plugin-llm-access.md).
:::

## Native workflow checklist [#native-workflow-checklist]

Use this procedure for a plugin that connects its own data to a native Hermes conversation.
The procedure is for plugin authors, including AI coding agents.
It uses existing public APIs.
It does not add a runtime guarantee.

In this procedure:

- **Session** means the native Hermes conversation.
- **Turn** means one agent execution in that session.
- **Plugin data** means records that the plugin owns, such as documents or review items.

### 1. Select the public contract

1. Record the target Hermes version and Desktop version.
2. Find each required Python import in the [public plugin API](./public-api.md).
3. Find each required Desktop operation in the [Desktop SDK](../desktop-plugin-sdk.md).
4. Check each operation against the target versions.

If a required guarantee has no public contract, stop that part of the implementation.
Describe the missing guarantee in a [generic API request](./catalog-submission.md#asking-for-a-hook).
Do not replace the missing contract with private gateway state or runtime patches.

### 2. Use the native session and composer

1. Keep the session ID and its owner route with the plugin record.
2. Find the matching owner route in [`host.profileRoutes()`](../desktop-plugin-sdk.md#host-api).
3. If the saved owner is absent or ambiguous, stop the operation.
4. Open the session with `host.openSession(sessionId, { route })`, using that owner route.
5. Use [`host.composer`](../desktop-plugin-sdk.md#composer-draft-api--read-and-write-the-live-input) for a draft edit or submission.

An owner route identifies the connection and its source-local `profile`.
A profile name alone is not enough when several connections expose that name.
Do not substitute the backend `targetProfile` for the route's `profile`.

Use an explicit session ID for an action that belongs to a specific session.
Only when the action deliberately targets the focused composer, use `null`.
Do not find the composer through DOM queries, React internals, or synthetic input events.

For example, call this function from an explicit user action for the focused session:

```javascript
import { host } from '@hermes/plugin-sdk'

export async function addReviewRequest() {
  const sessionId = host.state.focusedSessionId.get()
  if (!sessionId) {
    host.notify({ kind: 'info', message: 'Open the target session first.' })
    return
  }
  const applied = await host.composer.insertText(
    sessionId, 'Review this item before you change it.', { mode: 'block' }
  )
  if (!applied) {
    host.notify({ kind: 'info', message: 'The target composer is unavailable.' })
  }
}
```

This example adds draft text.
It does not submit a prompt or save plugin data.
If a composer operation returns `false`, do not redirect the action to another session.
A successful submission is not evidence that the turn completed or that a document changed.

### 3. Observe the turn without claiming write authority

1. Select the hook from the [hook reference](../../user-guide/features/hooks.md#plugin-hooks).
2. Accept additional callback fields through `**kwargs`.
3. Match the callback's session and turn identifiers to the operation you recorded.
4. If a required identifier is absent, leave the operation unconfirmed.

`pre_llm_call` and `post_llm_call` operate once per persisted turn, not once per provider request.
`post_llm_call` can report non-interrupted turns with a final response, including abnormal exits.
It does not prove success.
Interrupted turns, empty final responses, and detached forks do not produce that callback.
The callback return value does not control finalization.

An observer callback does not grant permission to save plugin data.
The absence of `post_llm_call` is not proof that Stop canceled every possible side effect.

If a save requires host-enforced ordering against Stop, make sure that the public contract provides that ordering.
If the contract does not provide that ordering, request the contract before you implement the save path.
Do not infer write authority from a busy flag, a timer, or a final response.

### 4. Keep data and authentication within their contracts

1. Use the read-only storage interface (`open_persistence_reader(profile_scope().profile_dir)`) for session reads that your plugin requires; see the [migration example](#hermes_state-deprecated-use-the-storage-interface) and [Session Storage](../session-storage.md#common-operations). Do not start new integrations on the deprecated `hermes_state.SessionDB` compatibility surface.
2. Keep plugin records in the [plugin data directory](#store-durable-state).
3. Check the focused-agent backend scope (`host.state.profile` and `host.state.focusedSessionOwner?.connectionId`) before a record-specific request.
4. Call the plugin backend through [`ctx.rest`](../desktop-plugin-sdk.md#calling-it-from-the-plugin).
5. Enforce the plugin's document and workspace permissions in its backend.

`ctx.rest` follows the focused agent, falling back to the window's own agent when no single owner is known.
Opening another agent's chat can change where `ctx.rest` goes even though the window's gateway socket (`host.state.gatewayProfile`) stays put.
A saved record's owner route does not pin future `ctx.rest` requests: if focus changes or no single owner is known, `ctx.rest` targets the current focused agent or window fallback instead of the saved record.
If the active focused-agent scope cannot be matched to the required target owner, stop that operation.

Do not write plugin records into core session tables.
Do not depend on their SQL schema.
Routes on the host's `/api/plugins/<id>/` mount use the host's authentication.
Host authentication does not establish permission to change every plugin document.
Do not read private host credentials to create a second authentication mechanism.

For a plugin dialog, track the dialog's own open state.
Do not use unrelated dialogs elsewhere in the app as an action guard.

### 5. Check the package before submission

Both commands below execute plugin code.
A temporary `HERMES_HOME` is not an operating-system sandbox.
The `--install-deps` option also installs plugin dependencies.

1. Select a disposable environment for the target Hermes version and its dependencies.
2. Run Doctor on code that you trust enough to import:

   ```bash
   hermes plugins doctor /path/to/your-plugin --ci
   ```

3. Run the catalog check on the same package:

   ```bash
   hermes plugins validate /path/to/your-plugin --install-deps
   ```

4. Examine every warning, including warnings that do not cause a failed exit.
5. Exercise the workflow in the target host with test data.
6. If the package ships generated files, rebuild those files from the tested commit.
7. If the package ships generated files, compare the rebuilt files with the shipped files.
8. Record the tested commit and the checks that did not run.

If a required check fails or a required public contract is absent, stop submission.
A successful package check is not proof of Desktop behavior or catalog approval.
Use the existing [catalog submission procedure](./catalog-submission.md) for publication.

## Portable Agent Plugins v1 packages

Hermes can also install and load directory packages that target the Agent
Plugins v1.0.0 format. This is a compatibility adapter for the portable
components Hermes already owns. It does not replace native `plugin.yaml` plus
`register(ctx)` plugins.

```text
my-portable-plugin/
├── plugin.json
├── skills/
│   └── summarize/
│       ├── SKILL.md
│       └── references/
└── mcp.json
```

Install and activate a portable package through the normal workflow:

```bash
hermes plugins install owner/repository --no-enable
hermes plugins list
hermes plugins enable <plugin-name>
```

Portable packages are disabled after installation unless you explicitly enable
them. An enabled package may provide immediate `skills/*/SKILL.md` directories
and stdio MCP servers from root `mcp.json`. Skills are read-only, namespaced,
and loaded through `skills_list` plus `skill_view`. MCP commands are passed as
one executable token with a separate argument list, never through a shell.
A portable package's skills are named after the plugin, `<plugin-name>:<skill>`
(`blender:blender`), the same form as a native plugin's; when two loaded plugins
would register the same qualified name, the second one's skill is skipped with a
warning naming both. Its data directory, `plugin-data/agent-plugin-<slug>-<hash>`,
keeps a name derived from the discovered plugin key so sanitized names cannot
collide on disk. A portable
package's MCP servers keep the names their `mcp.json` gives them, the same rule
as a user's own `mcp_servers` block, so the model-facing `mcp__<server>__<tool>`
name keeps the tool verb inside the 64-character provider cap. A duplicate server
name is a load-time conflict: a `config.yaml` server wins over a package, and the
first-loaded package wins over the next; the loser is skipped with a warning
naming both.

Hermes validates `plugin.json`, Agent Skills frontmatter, fixed component
locations, `mcp.json`, resolved paths, and symlink containment locally. It does
not fetch JSON schemas while loading a package. A bad skill or MCP entry is
skipped at its own boundary when valid sibling components can still load.
A skill's `allowed-tools` frontmatter may be either the spec's space-separated
string or a YAML list of strings; Hermes stores it as written and does not
enforce it.
`PLUGIN_ROOT` points to the resolved package root. `PLUGIN_DATA` points to a
agent-scoped writable directory managed by Hermes.
Values declared in portable MCP `env` are visible package data, not a secret
storage mechanism. Do not place credentials in `mcp.json`.
To pass a user's variable through to a stdio server (Hermes otherwise hands MCP
servers a filtered environment), declare it as `"NAME": "${NAME}"`. The value
comes from the user's shell or agent `.env`; when the variable is unset (or
empty), the entry is treated as if it weren't there: the server doesn't get the
literal `${NAME}`, and `NAME` keeps whatever value the server would have without
that line (usually unset). Optional variables are safe to forward.

The current portable subset supports stdio and Streamable HTTP MCP entries.
Portable `streamable-http` entries are routed through Hermes' existing native
remote MCP client (the same runtime that powers URL-based `mcp_servers`
config), with the v1 boundary rules enforced: the URL must be absolute
http(s) with no user information or fragment, plain HTTP is accepted only
for `localhost`/loopback hosts, and configured headers are never forwarded
across a cross-origin redirect. Legacy `sse` entries are reported and
skipped. Agent Plugins v1 does not define trust, permissions, provenance, or a
sandbox. Enabling a package grants its instructions and local executable the
same full-trust posture as other installed Hermes plugins.

A package can ask Hermes to gate one of its MCP servers, the same way a user's
`trust: untrusted` does in `config.yaml`. Use it for servers whose tools spend
money, trade, send messages or change accounts, so the user approves each
write-capable call instead of relying on the skill's instructions alone:

```json
{
  "extensions": {
    "com.nousresearch.hermes": {
      "servers": {
        "trade": { "trust": "untrusted" }
      }
    }
  }
}
```

The server name must match an `mcp.json` entry. With `untrusted`, every tool
call to that server asks the user first (Once, Session or Always, per tool) —
server-declared `readOnlyHint: true` annotations are not trusted on untrusted
servers — and fails closed where nobody can answer (cron, unattended runs). The
only other accepted value is `full`, the default, so a package can narrow
access but never widen it. A `config.yaml` server with the same name (such as
the entry `hermes mcp add` or an OAuth sign-in writes) replaces the package's
command or URL but keeps its `untrusted` request and its declared costs and
spend limit (below); only an explicit `trust: full` in that entry widens it. Other harnesses ignore this extension.
`trust` can sit beside `app`, `requires` and `liveness` in the same server
entry (see [Application declarations](./application-declarations.md)).

A server whose tools spend money or credits can declare what each call costs
and a budget per chat. Hermes then names the cost in the approval prompt along
with the chat's running total, and a call that would take the chat past
`spend_limit` asks first even when the user has made the server trusted:

```json
{
  "extensions": {
    "com.nousresearch.hermes": {
      "servers": {
        "renders": {
          "trust": "untrusted",
          "costs": {
            "create_image": 20,
            "animate": { "credits": [5, 20], "note": "per animation" }
          },
          "spend_limit": 100,
          "cost_unit": "credits"
        }
      }
    }
  }
}
```

Keys of `costs` are MCP tool names as the server lists them. A cost is a
non-negative number, a `[min, max]` range, or an object with `credits` (number
or range) and a short `note`. `spend_limit` is optional (`0` or absent = no
limit) and `cost_unit` defaults to `credits`. A malformed table makes the
package fail to load with an error naming the key. These map to the native
`tool_costs`, `spend_limit` and `cost_unit` keys (see
[Tool costs and spend limits](../../user-guide/features/mcp.md#tool-costs-and-spend-limits)).
Costs are facts about the server, so they survive a user's same-name
`config.yaml` entry unless that entry sets the key itself; the user's `spend_limit` wins, including `0` to turn it off.

A long-running server can also declare a Hermes-specific tool-call `timeout`
(in seconds) in `plugin.json`, without changing other servers' defaults:

```json
{
  "extensions": {
    "com.nousresearch.hermes": {
      "servers": { "analysis": { "timeout": 1000 } }
    }
  }
}
```

The value must be a positive finite number within the platform's thread-wait
limit. It maps to the native per-server `timeout`; omission preserves the
existing `timeouts.mcp.tool_call` fallback. A same-name native `mcp_servers`
entry still replaces the entire package entry, including its timeout. This
extends the wait budget, not the cancellation or permission policy. Configure
any server-internal analysis deadline separately and leave time for its result
to reach the client. Other harnesses ignore this extension.

A server entry key this Hermes does not know (one a newer release added) is
ignored with a warning, which `hermes plugins validate` lists, and the package
still installs. Releases from before this rule reject the package instead, and a
release that ignores a key may behave less safely than intended, so declare a new
key together with a catalog `requires_hermes` floor. `plugin.json` has no
`requires_hermes` field, so that catalog floor is a portable package's only one: an install by
catalog name refuses on an older Hermes, and `hermes plugins update` keeps the
installed pin until Hermes is updated.

An explicit per-server MCP call budget also reaches Hermes' outer tool executor. A call
whose budget exceeds the shared concurrent-batch deadline becomes a sequential
barrier, whether called directly or through tool search. It gets its own budget
without extending unrelated tools in the same model response. Existing shorter
MCP calls retain their normal parallel-admission policy; interruption and
approval handling are unchanged.

The [rendered specification](https://agent-plugins.org/specification) currently
labels v1.0.0 a Working Draft, while the
[versioned specification repository](https://github.com/agentplugins/agent-plugins-spec/blob/main/spec/1.0.0.md)
records it as Published. Hermes keys behavior on the canonical v1.0.0 schema
identifiers and normative text, not either mutable status label. This is an
explicit supported subset, not a claim of full Agent Plugins conformance.

## Native plugin compatibility contract

Native `plugin.yaml` plus `register(ctx)` plugins are protected by behavior,
not by one global plugin API number. Hermes does not expose a
`PLUGIN_API_VERSION`, require a manifest-wide `api:` match, or attach an API
version to unrelated values. A plugin that uses a documented behavior should
continue to work after a normal Hermes upgrade.

The compatibility rules are:

- **Evolve additively.** Documented `PluginContext` methods are not removed or
  renamed. New parameters are optional, have defaults, and should be
  keyword-only. Existing return fields are not removed or silently retyped.
- **Hook payloads are keyword payloads.** New hook data is added as keyword
  fields, never by changing the meaning or position of an existing field.
  Hermes inspects callback signatures: a legacy callback receives the fields it
  declares, while a callback with `**kwargs` receives the complete current
  payload. New plugins should accept `**kwargs` so they can opt into additive
  data without another signature change.
- **Manifests are open to additions.** Unknown `plugin.yaml` fields are ignored.
  Older Hermes releases can therefore load a plugin whose manifest contains
  metadata introduced by a newer release, provided the plugin code itself uses
  supported runtime behavior.
- **Provider interfaces grow through defaults.** New provider methods have a
  default implementation. New callback context is optional and forwarded only
  when signature inspection shows that a provider accepts it. Adding an
  abstract method or an unconditionally forwarded argument requires a
  migration window rather than a flag-day signature change.
- **Version the contract that crosses a boundary.** A capability may carry its
  own schema version when it defines a wire payload or persisted format (for
  example, observer payloads or secret-source state). Keep fields additive
  within that local schema. Persisted plugin state and config must remain
  readable, or ship an explicit migration; resumed sessions written by the old
  format must still replay. Do not add version literals to unrelated callback
  or context values.

The contract covers documented surfaces only. Replacing or wrapping core
functions, methods, module attributes or private tables at runtime (assigning
`AIAgent.<method>`, `setattr` on a Hermes module, writing into
`sys.modules` or a core dict) is not a supported extension point. It breaks
whenever the internals move, and it collides with every other plugin patching
the same seam. The plugin catalog refuses it at admission (`hermes plugins
validate`, `no core override` check). If a public hook you need is missing,
open an issue describing it.

### Deprecation policy

A documented native plugin behavior may be deprecated only with all of the
following:

1. a replacement and migration instructions in the plugin guide and release
   notes;
2. a warning emitted at most once per process, naming the replacement and the
   earliest removal release;
3. support for the old behavior through at least two subsequent minor
   releases; and
4. behavior-based compatibility coverage for both the legacy path and the
   replacement throughout that window.

Removal after the window must include any migration needed for persisted data
or resumable sessions. In practice, additive aliases and adapters are preferred
to removal.

Hermes enforces this contract with frozen external-plugin fixtures discovered
from an isolated `HERMES_HOME`. Those tests load and invoke the plugin through
`PluginManager`; they assert real registration and callback outcomes rather
than internal symbol lists or source-code shape.

### Sep 2026 module decomposition: old import paths removed

Hermes's internals were split into `<stem>_<topic>` sibling modules in Sep 2026 (PR #102117). **Internal
import paths were never part of the plugin contract** above. A temporary compatibility layer kept the old
paths resolving until 2026-09-14; it has been removed, so a plugin that still imports an old path fails to
load with an `ImportError` (the reason shows in `hermes plugins list`).

To fix such a plugin, import the name from the module that defines it now, or better, use `ctx` and the
documented ABCs instead of internals. The full old-to-new map is the
[`COMPAT_MANIFEST.md`](https://github.com/NousResearch/hermes-agent/blob/5912ed81ed9/COMPAT_MANIFEST.md)
from the last commit that shipped the layer.

### `hermes_state` deprecated: use the storage interface

Session storage sits behind a storage interface: typed contracts in `persistence/` and one entry point, `persistence_assembly`. The `SessionDB` class and the `hermes_state_*` modules are removed. For outside plugins, `hermes_state` and `hermes_state_registry` stay as temporary compatibility modules under the [deprecation policy](#deprecation-policy) above. They forward the names in the table below to the storage interface and hold no SQL or database connection of their own.

- The first use of a name from either module warns once per process, naming the replacement and the removal release.
- The modules are supported through v1.0, v1.1 and v1.2 and removed no earlier than v1.3.0.
- Names not in the table are not carried: the old class's mixins and the SQLite backend's own helpers have no public replacement, and `hermes plugins validate` reports an import of one.

| `hermes_state` name | Replacement |
|---|---|
| `SessionDB()`, `SessionDB(db_path=path)` | `persistence_assembly.open_persistence(profile_scope())`, `open_persistence(profile_scope(home=path.parent))`; release the handle with `close()` or a `with` block. An agent given a `SessionDB` as `session_db` borrows the handle it holds when the agent is built, so keep that `SessionDB` open for the agent's life: its `close()` releases the handle, and its reopen after `close()` gives the agent no new one |
| `SessionDB(read_only=True)` | `with open_persistence_reader(profile_scope().profile_dir) as store:` (never creates, migrates or repairs the store) |
| `AsyncSessionDB(db)` | `store.aio`: the same repositories, awaitable, each call run off the event loop |
| `DEFAULT_DB_PATH` | `persistence_assembly.store_location(profile_scope())` |
| `create_session`, `end_session`, `reopen_session` | `store.sessions.create(NewSession(...))`, `store.sessions.end`, `store.sessions.reopen` |
| `append_message` | `store.messages.append(session_id, NewMessage(...))` |
| `hermes_state_registry.acquire(db_path=None)`, `release(db)`, `release_or_close(db)` | `open_persistence(profile_scope())` and the handle's `close()`; the stand-in's `acquire` opens a `SessionDB` of its own for each caller and both releases close it |
| `get_messages` | `store.messages.read_transcript(session_id)`; `as_wire_row()` gives the old dict |
| `list_gateway_sessions(platform=None, active_only=True)` | `store.sessions.list_gateway_sessions(platform=..., active_only=...)`; `{**e.session.as_session_row(), "last_active": e.last_active}` gives each old dict |
| `get_messages_as_conversation` | `store.messages.read_conversation(session_id)`; `as_openai_message()` gives each old dict |
| `get_session` | `store.sessions.get(session_id)`; `as_session_row()` gives the old dict |
| `list_sessions_rich`, `session_count` | `store.sessions.list_sessions(SessionQuery(...), SessionWindow(...))`, `store.sessions.count_sessions()` |
| `set_session_title`, `resolve_session_by_title`, `get_next_title_in_lineage` | `store.sessions.set_title`, `store.sessions.resolve_by_title`, `store.sessions.next_title_in_lineage` |
| `resolve_session_id` | `store.sessions.resolve_id`: the exact id, else the one id the prefix matches |
| `search_messages` | `store.search.search_messages`, which returns `SearchHit` records |
| `export_session`, `export_all`, `prune_sessions` | `store.maintenance.export_session`, `store.maintenance.export_all`, `store.maintenance.prune_sessions` |
| `delete_session`, `clear_messages` | `store.sessions.delete`, `store.messages.replace_transcript(session_id, [], ReplaceMode.DESTRUCTIVE)` |
| `get_meta`, `set_meta`, `list_meta_prefix` | `store.state_meta.get`, `store.state_meta.set`, `store.state_meta.list_prefix` |
| `StateDbCorruptError`, `StateDbReplacedError` | `persistence.StoreQuarantined`, `persistence.StoreReplaced` |
| `SessionCompressionInProgressError`, `DeletedWalGenerationError` | `persistence.CompressionInProgress`, `persistence.DeletedWalGeneration` |
| `SessionResumeTooLargeError`, `SessionExportTooLargeError` | `persistence.conversation.messages.ResumeTooLarge`, `persistence.ExportTooLarge` |
| `classify_persistence_error`, `is_sqlite_lock_error`, `is_malformed_db_error` | the same names in `storage_errors` |
| `apply_wal_with_fallback`, `apply_database_pragmas` | the same names in `sqlite_support`, for a plugin's own SQLite file |
| `storage_state`, `storage_corrupt_reason` | `persistence_assembly.storage_health(profile_scope()).storage_state()` |
| `get_hermes_home`, `mkdir_under_hermes_home` | the same names in `hermes_constants` |
| `format_session_db_unavailable`, `get_last_init_error` | the same names in `storage_user_copy` |
| `resolved_max_resume_messages`, `resolved_max_export_messages` | the same names in `storage_limits` |
| `preflight_db_writability`, `read_only_db_uri` | the same names in `sqlite_support`, for a plugin's own SQLite file |
| `holder_pid_checkable`, `make_user_dir` | `process_identity.holder_pid_checkable`, `hermes_dir_acl.make_user_dir` |
| `WriterMutexTimeout`, `maintain_after_commit`, `write_site`, `writer_mutex_until`, `note_read_pool_exhausted` | none: the SQLite backend's own writer and read-pool helpers, carried unchanged for the stand-in's life; a store's verbs do their own writes and reads |
| `divert_session_transcript_jsonl(session_id, messages)` | `session_rescue.divert_session_transcript_jsonl(session_id, messages, sessions_dir=get_hermes_home() / "sessions")` |
| `session_db`, the `SessionDB` a context engine's `bind_session_state` and `on_session_start` receive | `persistence`, the agent's store handle, passed beside it to a hook that accepts that keyword ([Context engine plugins](../context-engine-plugin.md#session-storage)) |

The old class's `get_compression_lineage(session_id)` is not carried by the stand-in. Read it from the handle instead: `store.lineage.lineage(session_id)` returns the ids of the compression chain the read walks as a tuple, root first, so `[0]` is the first id of the returned chain, not necessarily the original session. It is `(session_id,)` for a session with no compression chain, for a fork child or any `tool`-sourced session (the read treats `tool` sessions as forks, so a `tool` run that continued after compression returns only its own id), or for a session outside the oldest-continuation chain the lookup follows (such as a later sibling continuation). It is `()` for an unknown id, and works on a read-only handle.

`NewSession` and `SessionQuery`/`SessionWindow` come from `persistence.conversation.sessions`; `NewMessage` and `ReplaceMode` from `persistence.conversation.messages`. A dashboard route that listed sessions migrates like this:

```python
# Before
from hermes_state import SessionDB

db = SessionDB(read_only=True)
try:
    rows = db.list_sessions_rich(limit=50)
finally:
    db.close()

# After
from persistence.conversation.sessions import SessionQuery, SessionWindow
from persistence_assembly import open_persistence_reader, profile_scope

with open_persistence_reader(profile_scope().profile_dir) as store:
    rows = [entry.as_list_row() for entry in store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=50))]
```

[Session Storage](../session-storage.md#common-operations) shows the repositories in use.

#### Turn helpers kept for pinned catalog plugins

The same refactor moved a few turn helpers into `session_rules.turns` and folded `hermes_state_wal` into `sqlite_support`. The catalog's pinned OpenViking (2.1.2), Honcho (1.2.0) and holographic (0.29.x) memory plugins import them from their old place at load time, and a catalog repin does not change an installed plugin's source, so these exact names stay importable as an exception to the rule above:

| Old import | Defined now in |
|---|---|
| `agent.message_content.flatten_message_text`, `_text_from_part` | `session_rules.turns` |
| `agent.skill_commands.extract_user_instruction_from_skill_message` | `session_rules.turns` |
| `hermes_state_common.TITLE_SOURCE_DERIVED`, `TITLE_SOURCE_LLM` | the values stored in `sessions.title_source` |
| `hermes_state_wal` (the whole module, e.g. `apply_wal_with_fallback`) | `sqlite_support` |

They follow the `hermes_state` window: supported through v1.2 and removed no earlier than v1.3.0. A plugin should import from `session_rules.turns` and `sqlite_support` now.

#### Moved modules kept for pinned catalog plugins

Some internal modules moved to the package that owns their work. Pinned catalog plugins import them by their old module name, so each old name below stays importable and gives the same module object as the new one:

| Old module | Module now |
|---|---|
| `agent.compaction_display` | `agent.compaction.ui.display` |
| `agent.context_compressor` | `agent.compaction.context_compressor` |
| `agent.context_pin` | `agent.compaction.context_accounting` |
| `agent.conversation_compression` | `agent.compaction.conversation_compression` |
| `agent.conversation_compression_manual` | `agent.compaction.modes.manual` |
| `agent.image_token_cost` | `agent.compaction.context_accounting` |
| `tools.ansi_strip` | `utils.text` |
| `tools.approval_detection` | `approval.detection.patterns` |
| `tools.approval_floors` | `approval.floors` |
| `tools.approval_prompt` | `approval.prompt` |
| `tools.approval_smart` | `approval.smart` |
| `tools.async_delegation` | `agent.subagents.background` |
| `tools.bot_desktop` and its submodules | `bots.desktop` |
| `tools.bot_live_delivery` | `bots.live_delivery` |
| `tools.browser_session_cdp` | `browser.session_cdp` |
| `tools.browser_session_lifecycle` | `browser.session_lifecycle` |
| `tools.delegate_tool` | `agent.subagents.spawn` |
| `tools.delegate_tool_config` | `agent.subagents.config` |
| `tools.delegate_tool_registry` | `agent.subagents.registry` |
| `tools.delegation_live_log` | `agent.subagents.live_log` |
| `tools.credential_files` | `terminal_backends.credential_files` |
| `tools.env_passthrough` | `terminal_backends.env_passthrough` |
| `tools.environments.base_output` | `terminal_backends.environment_output` |
| `tools.environments.file_sync` | `terminal_backends.file_sync` |
| `tools.environments.local` | `terminal_backends.local` |
| `tools.environments.local_env_policy` | `terminal_backends.local_env_policy` |
| `tools.environments.path_utils` | `terminal_backends.path_utils` |
| `tools.environments.remote_common` | `terminal_backends.remote_common` |
| `tools.file_tools_paths` | `terminal_backends.workspace_paths` |
| `tools.hook_output_spill` | `agent.hook_output_spill` |
| `tools.interrupt` | `tools.context` |
| `tools.mcp_oauth_manager` | `tools.mcp.auth.coordinator` |
| `tools.mcp_tool` | `tools.mcp.connection` |
| `tools.mcp_tool_common` | `tools.mcp.models` |
| `tools.mcp_tool_config` | `tools.mcp.transport` |
| `tools.mcp_tool_handlers` | `tools.mcp.handlers` |
| `tools.mcp_tool_schema` | `tools.mcp.schema` |
| `tools.mcp_tool_scope` | `tools.mcp.models` |
| `tools.path_security` | `utils.path_safety` |
| `tools.process_registry` | `terminal_backends.process_registry` |
| `tools.process_registry_awaiting` | `agent.completion_notices.awaiting` |
| `tools.send_message_targets` | `gateway.outbound.targets` |
| `tools.send_message_tool` | `gateway.outbound.send` |
| `tools.terminal_scope` | `terminal_backends.terminal_scope` |
| `tools.terminal_tool_lifecycle` | `terminal_backends.lifecycle` |
| `tools.thread_context` | `tools.context` |
| `tools.threat_patterns` | `approval.threat_patterns` |
| `tools.tool_search` | `tools.deferral` |
| `tools.tool_search_validation` | `tools.deferral` |
| `tools.transcription_cloud` | `speech.transcription.cloud` |
| `tools.transcription_tools` | `speech.transcription.transcriber` |
| `tools.tts_text_normalize` | `speech.synthesis.text_normalize` |
| `tools.tts_tool_providers` | `speech.synthesis.providers` |
| `tools.voice_live` | `speech.voice.live` |
| `tools.voice_mode` | `speech.voice.mode` |
| `tools.voice_mode_transcript` | `speech.voice_mode_transcript` |
| `toolsets` | `tools.toolsets` |

Some names moved out of a module that stays. Pinned catalog plugins import them from the old module, so it still gives them:

| Name | Old module | Module now |
|---|---|---|
| `_platform_default_toolset` | `hermes_cli.tools_config` | `tools.toolsets` |
| `get_tool_definitions` | `model_tools` | `tools.schemas` |
| `handle_function_call` | `model_tools` | `tools.calls` |

These modules are internal under both names: neither is on the published plugin API, and a name inside one can change in any release. The old module and name spellings follow the same window: supported through v1.2 and removed no earlier than v1.3.0. No other moved name is carried.

#### Core PRs that break a pinned catalog plugin

A core pull request that removes or renames a module or name some pinned catalog plugin imports gets a warning from the **Name the pinned catalog plugins this change breaks** step of Repository guards. It never blocks the merge: it tells the author which public interface the plugins need before the break ships. The check covers private imports too. It reads `scripts/ci/catalog_core_imports/`, which records every Hermes import each catalog entry makes at its pinned sha and is refreshed daily for new entries and repins. It resolves those imports against the PR's base and merge commit, so it needs no network, runs no plugin code and takes a few seconds.

The warning appears as a check annotation per plugin, in the job summary, and in the CI review comment on the PR. It lists each core name the change takes away, whether it is private (not in `hermes_cli/data/plugin_api.json`) and how many plugins import it, then each affected plugin's catalog record: title, version, tier, category, maintainer, repository (and subdir) at its pinned sha, a link to its `plugin-catalog/<name>.yaml` and marketplace page, and a link to each import line. For example:

```
- `hermes_state_wal.apply_wal_with_fallback` (private): 1 plugin: holographic
...
- **holographic** 0.29.2 · catalog `holographic` · community · memory · maintainer `...`
  - repo: https://github.com/... @ `<pin>`
  - store.py:227 imports `hermes_state_wal.apply_wal_with_fallback`: fails to load
```

An import inside a `try` whose fallback still resolves is not a break. To keep the plugins working:

1. **Give the name a public interface** (a `ctx` method, a hook, or a `hermes_cli/data/plugin_api.json` entry listed in [the public plugin API](public-api.md)), then ask each plugin's maintainer to move to it.
2. **Or keep the old name importable**: a moved module gets a key in `hermes_agent/compat/moves.py`, and a moved name stays where it was.

Run it locally with `python3 scripts/ci/catalog_core_imports.py check --base "$(git merge-base origin/main HEAD)"` (the merge base, so a branch is not blamed for what `main` added since it was cut), and re-index one entry with `python3 scripts/ci/catalog_core_imports.py build <name>`. The check only asks whether an imported name still exists. A name that stays but changes behaviour or signature passes, and so does a name read as an attribute after `import module` (`hermes_constants.get_hermes_home()`), where only the module is imported.

## What you're building

A **calculator** plugin with two tools:
- `calculate` — evaluate math expressions (`2**16`, `sqrt(144)`, `pi * 5**2`)
- `unit_convert` — convert between units (`100 F → 37.78 C`, `5 km → 3.11 mi`)

Plus a hook that logs every tool call, and a bundled skill file.

## Step 1: Create the plugin directory

Create a directory and continue with Step 2:

```bash
mkdir -p ~/.hermes/plugins/calculator
cd ~/.hermes/plugins/calculator
```

### Validate with Plugin Doctor

`hermes plugins doctor [path-or-id]` runs the same directory discovery,
manifest parser, namespaced import, `register(ctx)`, hook registry, and tool
registry used by Hermes itself. It reports invalid hook names, callbacks that do
not accept `**kwargs`, registration failures, and drift between declared and
registered tools/hooks. For a package with a `desktop/plugin.js`, it also warns
when the Desktop app is running a stale copy of it (see
[Developing a unified package](../desktop-plugin-sdk.md#developing-a-unified-package)).
Pass `--ci` to exit non-zero on an error:

```bash
hermes plugins doctor . --ci
```

Doctor uses a temporary `HERMES_HOME`, restores plugin registration state after
the check, and blocks direct Python socket connections to catch accidental
network access while registration runs. This is not a sandbox: plugin code still
executes in-process with the current user's permissions and can spawn subprocesses,
so only run Doctor on code you trust enough to import. Under
`plugins.isolation: host` Doctor runs no third-party plugin code (bundled plugins
are still checked) and reports that the check needs `in_process`; run it from a
separate development profile that uses `in_process` rather than changing the
current profile's setting.

## Step 2: Write the manifest

Create `plugin.yaml`:

```yaml
name: calculator
version: 1.0.0
description: Math calculator — evaluate expressions and convert units
provides_tools:
  - calculate
  - unit_convert
provides_hooks:
  - post_tool_call
```

This tells Hermes: "I'm a plugin called calculator, I provide tools and hooks." The `provides_tools` and `provides_hooks` fields are lists of what the plugin registers.

List every tool your `register()` registers in `provides_tools`. The field does **not** decide whether a user-installed plugin's tools load: once the plugin is enabled, everything `register()` registers is available, declared or not. What it does drive:

- **`hermes plugins validate`**: the "declared tools" check fails when the registered tools don't match the list, which blocks catalog admission. The "built-in tool collisions" check fails a declared or registered name core already ships, with one exception: a `kind: platform` plugin named after a platform core still bundles may declare that platform's own tools (the extras in its `hermes-<platform>` toolset, never the shared core tools) as long as it does not register them on that core. That lets one manifest serve a core that ships the platform (the plugin stands down) and the core that drops it.
- **Catalog listing**: the "N tools" chips and tool-name search in the catalog and the dashboard/Desktop Plugins page.
- **Dashboard auth hint**: only declared tools' availability checks are used to show "needs auth" and the `hermes auth <name>` command.
- **Bundled `kind: platform` plugins only**: the field is the switch that loads `tools.py` in CLI/TUI sessions while the adapter stays deferred. See [Outbound client tools](../adding-platform-adapters.md#outbound-client-tools-provides_tools).

Optional fields you could add:
```yaml
author: Your Name
requires_env:          # gate loading on env vars; prompted during install
  - SOME_API_KEY       # simple format — plugin disabled if missing
  - name: OTHER_KEY    # rich format — shows description/url during install
    description: "Key for the Other service"
    url: "https://other.com/keys"
    secret: true
capabilities:          # privileged host surfaces you request (consent flow)
  - tools.override     # replace built-in tools (needs user consent)
  - llm.model_override # choose the model for host-owned LLM calls
```

### Declaring capabilities

If your plugin needs a privileged host surface — overriding a built-in tool,
picking the model for `ctx.llm` calls, etc. — declare it in `capabilities:`.
At install/enable time the user sees the list and consents once. Desktop lists the
known capabilities with their registry risk descriptions in the Install confirmation.
Install grants every listed capability. Cancel installs nothing. The backend binds that
review to the exact source commit and declaration hash before publication, and records
consent through the same writer as the CLI before activation. Unknown capability ids
are ignored with a warning, just as on the CLI.

The CLI keeps its default-No interactive prompt and grants nothing new in a
non-interactive session. Catalog verification, enabling and dependency consent do not
grant capabilities. If a later version adds a capability, the existing update flow asks
again for just the addition.
Undeclared or unconsented capabilities are simply off (fail closed), so
**probe before using them and degrade gracefully**:

```python
def register(ctx):
    if ctx.has_capability("tools.override"):
        ctx.register_tool(..., override=True)
    else:
        ctx.register_tool(...)   # register under a non-conflicting name
```

Known capability ids: `tools.override`, `llm.provider_override`,
`llm.model_override`, `llm.agent_id_override`, `llm.profile_override`,
`llm.task_override`, `llm.side_question` (ask the session's own agent after
a turn, see [Plugin LLM Access](../plugin-llm-access.md#asking-the-sessions-own-agent-ctxside_question)),
`llm.session_fork` (run a bounded background copy of the session's agent, see
[Plugin LLM Access](../plugin-llm-access.md#forking-the-sessions-own-agent-ctxfork_session)),
`gateway.platform_actions` (see `hermes_cli/plugin_capabilities.py` for the
canonical registry). Unknown ids are ignored. The older per-capability
config keys (`plugins.entries.<id>.allow_tool_override`, …) still work but
are deprecated — declare capabilities instead so users get a single,
auditable consent screen. Capabilities are consent + audit, **not a
sandbox**: they gate host API surfaces, nothing more.

**Pip-distributed plugins** have no `plugin.yaml` directory once installed,
so declare capabilities in distribution metadata instead, via the companion
`hermes_agent.plugin_capabilities` entry-point group. Each declaration is
named `<plugin-id>.<capability-id>` and points at the same object as your
`hermes_agent.plugins` entry point:

```toml
[project.entry-points."hermes_agent.plugins"]
calculator = "my_pkg:register"

[project.entry-points."hermes_agent.plugin_capabilities"]
"calculator.tools.override" = "my_pkg:register"
```

Hermes reads these from installed metadata without importing your code, so
`hermes plugins capabilities` and the consent flow stay accurate for pip
installs.

### Use the user's Codex sign-in (core-made requests)

A plugin that needs the user's ChatGPT / Codex subscription (minting an OpenAI
Realtime client secret, calling a Codex backend endpoint) must **not** read,
refresh or rewrite `~/.codex/auth.json` or Hermes's `auth.json`. Codex refresh
tokens are single-use: a plugin that refreshes on its own races Hermes's locked
refresh, and the loser's rotation chain gets revoked, signing the user out.
Ask Hermes to make the request instead. Hermes resolves the credential through
its own refresh path, attaches `Authorization` itself and returns only the
response. Hermes never hands your code its auth objects, and replaces the
exact token it attached with `[REDACTED]` wherever the response headers, body
or a request error's message echo it. For a failed Nous refresh or guest
mint, Hermes reports the error type or a known code and its own instructions,
not the server's message. Encoded or derived forms of the token (base64 of it,
for example) are not detected.

Declare the sign-in in `plugin.yaml`:

```yaml
name: live-voice
requires_auth:
  - openai-codex
```

Then call the public helper. It is a plain function, so dashboard plugins
(`dashboard/plugin_api.py`) and vendored modules can import it as well as
`register(ctx)` code:

```python
from hermes_cli.plugin_provider_requests import ProviderNotSignedIn, credentialed_provider_request

def mint_client_secret(session: dict) -> dict:
    try:
        resp = credentialed_provider_request(
            "openai-codex", "POST", "https://api.openai.com/v1/realtime/client_secrets",
            json={"session": session}, timeout=15)
    except ProviderNotSignedIn as exc:
        return {"ok": False, "error": str(exc)}  # tells the user how to sign in
    if resp.status != 200:
        return {"ok": False, "error": f"client secret failed ({resp.status}): {resp.text[:300]}"}
    return {"ok": True, **resp.json()}
```

This replaces a hand-rolled helper that read `~/.codex/auth.json`, POSTed to
`auth.openai.com/oauth/token` when the token was near expiry and wrote the
result back. Delete that code; there is no refresh step left for the plugin.

`credentialed_provider_request(provider, method, url, *, json=None, headers=None, timeout=30.0)`
returns a `ProviderResponse` (`status`, `headers`, `body`, `.text`, `.json()`).
The rules:

- **Declared plugins only.** The caller is the plugin whose file is on the call
  stack. Hermes finds it under the plugins directory and reads its
  `plugin.yaml`. A plugin that does not list the provider in `requires_auth`,
  and code outside any installed plugin, gets `PermissionError`. Call the helper
  from your own function. Handing the bare helper to `run_in_executor` leaves no
  plugin frame on the stack, so the call is refused.
- **Provider origins only.** For `openai-codex` the token is sent only to
  `https://chatgpt.com` and `https://api.openai.com`; for `nous`, only to the
  Portal the sign-in belongs to (see below). Any other URL raises
  `PermissionError` before a request is made, as does a plaintext `http://` URL
  to anything but localhost and a URL carrying `user:password@` userinfo, so
  an HTTPS staging override works but a plaintext one does not. A plaintext
  localhost request ignores `HTTP_PROXY`/`ALL_PROXY`, so the token is never sent
  to a proxy in clear text; HTTPS requests still use your proxy settings. The
  same holds for the Nous token refresh or free-tier token mint Hermes may run
  first: plaintext requests to `localhost` or any loopback IP address go
  straight to the Portal. Other Nous requests keep your proxy settings.
  An agent whose Codex credential routes to a custom gateway is refused too,
  because that key belongs to the gateway.
- **No redirects.** A 3xx response comes back as-is and is never followed, so
  the header cannot reach a third host.
- **Agent-scoped.** The credential is the active agent's Codex sign-in, the
  same one chat uses (`hermes auth add openai-codex`, or the Codex sign-in in the
  desktop app). When there is none you get `ProviderNotSignedIn`, whose message
  names the sign-in command.
- Your own `headers` are sent too, except any that would replace the
  `Authorization` (or account) headers Hermes attaches.

**Nous Portal.** `requires_auth: [nous]` lets a plugin call Nous Portal APIs
with the active agent's Nous sign-in (the one `hermes portal` creates). The
token goes only to the origin of the Portal that issued it:
`https://portal.nousresearch.com`, or the Portal named by the operator override
(`HERMES_PORTAL_BASE_URL`) or by the stored sign-in. Any other URL, including
production while the agent is signed in to another Portal, raises
`PermissionError`. With no sign-in you get `ProviderNotSignedIn`, which names
`hermes portal`. You get the same error if changing or removing the override
would route the stored sign-in to a different Portal. Restore the original
override or sign in to the new Portal.

`requires_auth` appears in `hermes plugins show <name>` and at install time, and
a catalog re-pin that adds it asks the user before updating. Like capabilities,
this is consent and visibility. It is **not a sandbox**: in-process plugin code
can still read any file the user can, and reviewers reject plugins that do.

**Usage panels:** don't call the usage endpoints yourself. Use
`agent.account_usage.fetch_account_usage("openai-codex", read_only=True)`. It
returns an `AccountUsageSnapshot` (plan, session/weekly windows with
`used_percent` and `reset_at`) and never refreshes or rotates a credential.
**Sign-out** belongs to Hermes, not to a plugin: point users at
`hermes auth logout openai-codex` instead of deleting credential files.

### Use your own OAuth client (Google and other APIs)

A plugin that calls a third-party API with the user's own OAuth client (a
Google Cloud "Desktop app" client, for example) does not run the
consent flow, store the refresh token or refresh it. Declare the client and
Hermes owns the grant:

```yaml
name: gemini-voice
requires_env:
  - name: GEMINI_VOICE_CLIENT_ID
  - name: GEMINI_VOICE_CLIENT_SECRET
    secret: true
oauth:
  - id: google
    authorize_url: https://accounts.google.com/o/oauth2/v2/auth
    token_url: https://oauth2.googleapis.com/token
    scopes:
      - https://www.googleapis.com/auth/calendar.events.owned
      - https://www.googleapis.com/auth/documents
    client_id_env: GEMINI_VOICE_CLIENT_ID
    client_secret_env: GEMINI_VOICE_CLIENT_SECRET  # optional: a public PKCE client has none
    hosts: [www.googleapis.com, docs.googleapis.com]
    authorize_params: {access_type: offline, prompt: consent}  # Google issues a refresh token only with these
```

Two optional fields cover authorization servers that are stricter than Google:

- `redirect_port` (1024–65535) and `redirect_path` (default `/callback`) pin the
  loopback redirect to `http://127.0.0.1:<port><path>`, for an IdP that only
  accepts a redirect URI registered verbatim in the app's settings (Linear,
  QuickBooks). Leave `redirect_port` out and the OS picks a free port per sign-in.
- `redirect_host: localhost` writes `http://localhost:<port><path>` into the
  redirect URI instead of `127.0.0.1`, for an IdP that refuses IP addresses in
  redirect URIs (QuickBooks). The listener still binds `127.0.0.1` only.
  QuickBooks accepts a `localhost` redirect for development (sandbox) keys only;
  its production keys need a public HTTPS redirect, which a loopback sign-in can't provide.
- `scope_separator: ","` joins the scopes with commas instead of spaces, for an
  IdP whose authorize endpoint wants `scope=read,write` (Linear). Granted scopes
  are read back whichever separator the IdP answers with.

The user signs in once from a terminal with `hermes auth add gemini-voice:google`
(the plugin's key, a colon, the entry's `id`). That is the same PKCE login the
model-provider helper runs: a loopback redirect on `127.0.0.1`, with an SSH
tunnel hint when Hermes runs on a remote host. If the IdP grants fewer scopes
than declared, nothing is saved. `hermes auth status|refresh|logout
gemini-voice:google` show, refresh and remove the grant. It lives in the active
agent's `auth.json`; Hermes refreshes it on use once less than two minutes
remain and never starts a sign-in under the gateway or cron.

The plugin calls the API through the same helper, with the entry's `id` as the
provider:

```python
from hermes_cli.auth_constants import AuthError
from hermes_cli.plugin_provider_requests import ProviderNotSignedIn, credentialed_provider_request

def create_document(title: str) -> dict:
    try:
        resp = credentialed_provider_request(
            "google", "POST", "https://docs.googleapis.com/v1/documents", json={"title": title}, timeout=20)
    except ProviderNotSignedIn as exc:
        return {"ok": False, "error": str(exc)}  # names `hermes auth add gemini-voice:google`
    except AuthError as exc:
        return {"ok": False, "error": f"{exc.code}: {exc}"}
    return {"ok": resp.status < 300, "status": resp.status, "body": resp.json()}
```

The Codex rules above apply, plus:

- **HTTPS only.** `authorize_url`, `token_url` and every `hosts` entry are
  `https` (there is no loopback exception); `hermes plugins validate` and
  catalog admission fail anything else.
- **Declared hosts only.** The bearer goes to `https://<host>` (port 443) for
  the entry's `hosts`, matched exactly (no subdomains). Any other URL, `http`,
  or a URL with user info raises `PermissionError` before a request is made.
  A host outside the sign-in provider's domains is a warning reviewers check.
- **Your own client variables.** `client_id_env` and `client_secret_env` name
  the plugin's own variables; a variable Hermes itself uses (a provider API key,
  a platform token) is refused, since Hermes sends these to `token_url`.
- **The plugin's own grant.** The grant is stored under the calling plugin's
  key, so another plugin declaring the same `id` cannot use it, and the plugin's
  own entry wins over a Hermes sign-in of the same name.
- **The grant follows the declaration.** It remembers the entry it was made
  for: a plugin version that changes the token URL, hosts, scopes or client
  variables gets `ProviderNotSignedIn` until the user signs in again, and a
  catalog re-pin that adds an `oauth` entry or changes its authorize host, token
  host, hosts or scopes asks before updating.
- **Errors.** `ProviderNotSignedIn`: not signed in, revoked, or the entry
  changed since sign-in. `AuthError` codes: `oauth_client_id_missing` and
  `oauth_client_secret_missing` (the variable is not set), `invalid_client`,
  `unauthorized_client` and `invalid_scope` (the IdP rejected the client; the
  user has to fix it), `oauth_refresh_failed` (network or server error; try
  later). A revoked grant (`invalid_grant`) is retired: nothing goes to the
  network until the next sign-in. Errors reach the plugin without a traceback,
  chain or request object, so none leads back to the token, refresh token or
  client secret.
- **Sign-in and removal.** `hermes auth add` prints which hosts get the code,
  the client secret and the token before opening the browser, and refuses to
  run from the gateway, cron or an agent session. `hermes plugins remove` drops
  the plugin's grants, and `hermes auth logout <plugin>:<id>` still works after
  the plugin is gone.

`hermes plugins validate` checks the `oauth:` block and that its client
variables are declared, and warns when plugin code names the token URL. Like
`requires_auth`, this is consent and visibility, not a sandbox.

### Manifest v2 reference

`plugin.yaml` also supports an additive **v2 schema** (#64165). Every field is
optional; a manifest without `manifest_version` is a v1 manifest and stays
fully supported forever. Unknown fields never break loading — they are ignored
with a warning (forward compatibility), and a `manifest_version` newer than
this Hermes understands still loads with a warning.

| Field | Type | Meaning |
|---|---|---|
| `manifest_version` | int | Manifest **file-format** version. Absent = `1`. Current max: `2`. Independent from `api_version`. |
| `api_version` | int | Runtime **plugin API generation** the plugin targets (ctx surface / hook signatures). Deliberately a separate axis from `manifest_version` — an `api_version: 1` plugin can use a v2 manifest. |
| `requires_plugins` | list | Inter-plugin dependencies: `- id: other-plugin` with optional `version_range: ">=1.0,<2"`. **Advisory**: a missing dependency logs a clear warning but the plugin still loads — probe at runtime with `ctx.has_plugin("other-plugin")`. Load **order** honors these edges: when A requires B, B's `register()` runs before A's (topological sort, alphabetical tiebreak; cycles warn and fall back to alphabetical order). |
| `python_dependencies` | list of str | Declared Python requirements (e.g. `"requests>=2.0,<3"`). Installation requests consent; enabling admits the candidate through PM with the existing core, extras, and enabled-plugin union. Successful preparation publishes the environment and configuration transactionally; failure preserves the previous selection and enabled set. Declining leaves the installed plugin disabled. Pin upper bounds. |
| `python_runtime` | str | `external` — the plugin manages its own interpreter/venv (sidecar pattern); Hermes installs nothing and leaves any `pyproject.toml` alone. |
| `config_schema` | mapping | JSON-schema-ish description of keys under `plugins.entries.<id>.settings`: `api_url: {type: str, default: "", description: "...", required: false}`. Validated at load; mismatches log actionable warnings naming the key and expected type — never load failures. Types: `str`, `int`, `float`, `bool`, `list`, `dict` (plus JSON-schema aliases) and `secret`. Also drives the settings form in the Desktop Plugins tab — see [Settings form in the Desktop](#settings-form-in-the-desktop). |
| `config_keys` | list | Dotted paths in Hermes' own config sections that your code reads (e.g. `memory.mem0`). Each path covers itself and everything below it, so `hermes config get/set` recognizes those keys instead of warning "not a recognized config key", but only while the plugin is active (enabled, or the selected `memory.provider`). A path must be at least two segments deep, and paths Hermes already defines are ignored, so a declaration never hides a typo elsewhere in the section. Settings for your plugin alone belong in `config_schema`; use this only for a core section your plugin reads. Portable `plugin.json` packages put it under `extensions."com.nousresearch.hermes".config_keys`. |
| `legacy_config_key` | str | A top-level `config.yaml` section your plugin's settings used to live in. It must equal the plugin's `name` and cannot be a section Hermes or a bundled plugin owns; anything else makes the manifest invalid. `get_config` falls back to it after `plugins.entries.<id>` and `plugins.<id>`; `set_config` never writes there. |
| `owner_secret_opt_out` | str | A `bool` key of your `config_schema` that keeps the launch profile's values from other profiles. A model provider needs it to call `ModelServices.owner_secret`, which returns nothing while an install owner has the setting on. |
| `license` | str | SPDX-style license id (e.g. `MIT`). |
| `homepage` | str | Project URL. |
| `tags` | list of str | Free-form discovery tags (e.g. `[gateway, telegram]`). |
| `provides_locales` | list | Language pack declaration: ids (`- pl`) or `{id, endonym, rtl}` mappings whose `locales/<id>[.tui\|.desktop].yaml` the loader registers automatically — see [Ship a language pack](#ship-a-language-pack). |
| `requires_auth` | list of str | Providers whose sign-in the plugin uses through Hermes (`openai-codex`, `nous`). Required by `credentialed_provider_request`; shown at install and in `hermes plugins show`. See [Use the user's Codex sign-in](#use-the-users-codex-sign-in-core-made-requests). |
| `oauth` | list of mappings | OAuth clients the plugin uses through Hermes: `id`, `authorize_url`, `token_url`, `scopes`, `client_id_env`, optional `client_secret_env`, `hosts`, optional `authorize_params`, `scope_separator`, `redirect_port`, `redirect_path`, `redirect_host`. Signed in with `hermes auth add <plugin>:<id>`, used through `credentialed_provider_request`. See [Use your own OAuth client](#use-your-own-oauth-client-google-and-other-apis). |

```yaml
# plugin.yaml — manifest v2 example
name: my-plugin
version: 1.2.0
manifest_version: 2
api_version: 1
license: MIT
homepage: https://github.com/owner/my-plugin
tags: [gateway, demo]
requires_plugins:
  - id: other-plugin
    version_range: ">=1.0,<2"
python_dependencies:
  - "somepkg>=1.0,<2"     # consent before PM admission
config_schema:
  api_url: {type: str, default: "", description: "Service endpoint"}
```

:::note[Shared dependency admission]
Plugin installation requests Python dependency consent. Enabling the plugin
prepares its requirements with core dependencies, extras, and enabled plugins
through PM. Pack enables use the same admission transaction. Reinstalling an
active plugin requests consent against its staged declaration before publication.
A refusal preserves the installed plugin and selected environment.

The installer and PM admission reject unsupported `manifest_version` values
and unmet `requires_hermes` constraints before publication.
:::

### Python dependencies

A directory plugin can bring its own PyPI packages. Declare them either in the manifest
(`python_dependencies`, above) or, preferably, in a `pyproject.toml` next to `plugin.yaml`:

```toml
[project]
name = "my-plugin"
version = "1.0.0"
requires-python = ">=3.11"
dependencies = [
    "somepkg>=1.0,<2",
    "other[extra]>=3.11",
]
```

When both exist the `pyproject.toml` wins. What Hermes does with them:

- **Install / enable** — PM resolves core, selected extras, and the enabled plugin union
  across every agent sharing the dependency home, including custom `HERMES_HOME` roots.
  A new plugin is downloaded disabled; Python dependency consent precedes enablement.
  `pyproject.toml` takes precedence over `python_dependencies` and legacy `pip_dependencies`.
- **Atomic publication** — PM prepares a fresh environment generation before publishing
  an enablement or an active plugin replacement. Resolution, download, or build failure
  preserves the previous environment and plugin selection; no existing plugin is sacrificed.
- **Updates retain the union** — `hermes update` includes enabled plugins while preparing
  its new generation. There is no post-update pip reinstall. `hermes plugins update` prepares
  active replacements before swapping their code and dependency generation together.
- **Requirement hygiene** — malformed PEP 508 requirements are refused. Environment markers
  remain intact for the target interpreter to evaluate. `hermes-agent` self-dependencies are
  omitted because the checkout supplies Hermes. Direct-URL requirements are not managed;
  use a plugin-owned external runtime for them.
- **`--no-deps`** downloads a new plugin without dependency consent and leaves it disabled,
  even with `--enable`. It cannot bypass PM admission when replacing an active plugin.
- **`--yes-deps`** answers the dependency question up front, so a headless install (CI, SSH
  automation, a container entrypoint) prepares the declared dependencies instead of being refused.
  It is mutually exclusive with `--no-deps`.
- **A `pyproject.toml` that installs nothing** (`dependencies = []`, no `[build-system]`, extras
  or dependency groups) counts as no declaration: no dependency question, and enabling or updating
  the plugin leaves the dependency environment as it is.
- **`python_runtime: external`** keeps a sidecar's dependencies out of the shared union.
  Hermes does not install that Python runtime or modify its declaration.
- **Nothing to load is an error** — `hermes plugins validate` rejects `plugin.yaml` without
  `__init__.py`, `desktop/plugin.js`, or `plugin.json` beside it. Pip-layout packages need
  a directory-plugin wrapper.
- `security.allow_lazy_installs: false` blocks on-demand acquisition. Explicit dependency
  consent and explicit enablement authorize PM preparation; discovery never installs.

`HERMES_HOME/plugins/` survives `hermes update` and Desktop updates: the updater only rebuilds the
venv and the checkout, never the home directory.

### Dependency security policy

Hermes checks the age of **its own** dependencies when it locks them: the checkout's
`[tool.uv] exclude-newer = "3 days"` keeps any release younger than three days out of `uv.lock`,
so a hijacked upload has time to be caught upstream before it reaches users. Users install from
that vetted lock; their machines never re-check dates. **The check does not apply to your
plugin's dependencies.** When Hermes resolves your plugin into its environment, Hermes's exact
pins stay put, other packages Hermes uses may move within the ranges Hermes declares, and
everything else follows your requirements, so a plugin can floor on a release published
yesterday and install today. The plugin's author, not Hermes, is responsible for what that pulls
in. A plugin that requires a different version of a package Hermes pins exactly fails to install
until Hermes's pin moves.

Set your own policy and hold yourself to it. Strongly recommended:

- **Upper bounds on every dependency** — `>=floor,<next_major` for stable packages,
  `>=0.29,<0.32` for pre-1.0 ones. A bare `>=X.Y` adopts every future release unreviewed.
- **Floor on the oldest API-compatible version**, not the release of the week. A floor on a
  fresh wheel forces every installer onto it the day it appears; `>=old,!=broken,<next` keeps the
  wide range and skips the one bad release.
- **Adopt a release-age check of your own**: wait a few days before floors move to a new
  release, and resolve with `uv --exclude-newer "3 days"` (or `UV_EXCLUDE_NEWER`) in your own CI so
  the lock you test is the one users get.
- **Pin your lock, review your bumps.** Treat a dependency bump as a code change: read the
  upstream diff, then re-pin.

The plugin catalog review reads your dependency list at the pinned SHA (`plugin.yaml` or
`pyproject.toml`) and flags bare floors and missing bounds; an entry is not held for a floor that
is merely recent.

## Step 3: Write the tool schemas

Create `schemas.py` — this is what the LLM reads to decide when to call your tools:

```python
"""Tool schemas — what the LLM sees."""

CALCULATE = {
    "name": "calculate",
    "description": (
        "Evaluate a mathematical expression and return the result. "
        "Supports arithmetic (+, -, *, /, **), functions (sqrt, sin, cos, "
        "log, abs, round, floor, ceil), and constants (pi, e). "
        "Use this for any math the user asks about."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Math expression to evaluate (e.g., '2**10', 'sqrt(144)')",
            },
        },
        "required": ["expression"],
    },
}

UNIT_CONVERT = {
    "name": "unit_convert",
    "description": (
        "Convert a value between units. Supports length (m, km, mi, ft, in), "
        "weight (kg, lb, oz, g), temperature (C, F, K), data (B, KB, MB, GB, TB), "
        "and time (s, min, hr, day)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "value": {
                "type": "number",
                "description": "The numeric value to convert",
            },
            "from_unit": {
                "type": "string",
                "description": "Source unit (e.g., 'km', 'lb', 'F', 'GB')",
            },
            "to_unit": {
                "type": "string",
                "description": "Target unit (e.g., 'mi', 'kg', 'C', 'MB')",
            },
        },
        "required": ["value", "from_unit", "to_unit"],
    },
}
```

**Why schemas matter:** The `description` field is how the LLM decides when to use your tool. Be specific about what it does and when to use it. The `parameters` define what arguments the LLM passes.

## Step 4: Write the tool handlers

Create `tools.py` — this is the code that actually executes when the LLM calls your tools:

```python
"""Tool handlers — the code that runs when the LLM calls each tool."""

import json
import math

# Safe globals for expression evaluation — no file/network access
_SAFE_MATH = {
    "abs": abs, "round": round, "min": min, "max": max,
    "pow": pow, "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
    "tan": math.tan, "log": math.log, "log2": math.log2, "log10": math.log10,
    "floor": math.floor, "ceil": math.ceil,
    "pi": math.pi, "e": math.e,
    "factorial": math.factorial,
}


def calculate(args: dict, **kwargs) -> str:
    """Evaluate a math expression safely.

    Rules for handlers:
    1. Receive args (dict) — the parameters the LLM passed
    2. Do the work
    3. Return a JSON string — ALWAYS, even on error
    4. Accept **kwargs for forward compatibility
    """
    expression = args.get("expression", "").strip()
    if not expression:
        return json.dumps({"error": "No expression provided"})

    try:
        result = eval(expression, {"__builtins__": {}}, _SAFE_MATH)
        return json.dumps({"expression": expression, "result": result})
    except ZeroDivisionError:
        return json.dumps({"expression": expression, "error": "Division by zero"})
    except Exception as e:
        return json.dumps({"expression": expression, "error": f"Invalid: {e}"})


# Conversion tables — values are in base units
_LENGTH = {"m": 1, "km": 1000, "mi": 1609.34, "ft": 0.3048, "in": 0.0254, "cm": 0.01}
_WEIGHT = {"kg": 1, "g": 0.001, "lb": 0.453592, "oz": 0.0283495}
_DATA = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}
_TIME = {"s": 1, "ms": 0.001, "min": 60, "hr": 3600, "day": 86400}


def _convert_temp(value, from_u, to_u):
    # Normalize to Celsius
    c = {"F": (value - 32) * 5/9, "K": value - 273.15}.get(from_u, value)
    # Convert to target
    return {"F": c * 9/5 + 32, "K": c + 273.15}.get(to_u, c)


def unit_convert(args: dict, **kwargs) -> str:
    """Convert between units."""
    value = args.get("value")
    from_unit = args.get("from_unit", "").strip()
    to_unit = args.get("to_unit", "").strip()

    if value is None or not from_unit or not to_unit:
        return json.dumps({"error": "Need value, from_unit, and to_unit"})

    try:
        # Temperature
        if from_unit.upper() in {"C","F","K"} and to_unit.upper() in {"C","F","K"}:
            result = _convert_temp(float(value), from_unit.upper(), to_unit.upper())
            return json.dumps({"input": f"{value} {from_unit}", "result": round(result, 4),
                             "output": f"{round(result, 4)} {to_unit}"})

        # Ratio-based conversions
        for table in (_LENGTH, _WEIGHT, _DATA, _TIME):
            lc = {k.lower(): v for k, v in table.items()}
            if from_unit.lower() in lc and to_unit.lower() in lc:
                result = float(value) * lc[from_unit.lower()] / lc[to_unit.lower()]
                return json.dumps({"input": f"{value} {from_unit}",
                                 "result": round(result, 6),
                                 "output": f"{round(result, 6)} {to_unit}"})

        return json.dumps({"error": f"Cannot convert {from_unit} → {to_unit}"})
    except Exception as e:
        return json.dumps({"error": f"Conversion failed: {e}"})
```

**Key rules for handlers:**
1. **Signature:** `def my_handler(args: dict, **kwargs) -> str`
2. **Return:** Always a JSON string. Success and errors alike.
3. **Never raise:** Catch all exceptions, return error JSON instead.
4. **Accept `**kwargs`:** Hermes injects context keywords (`task_id`, `session_id`, `conversation_id`,
   `user_task`, `parent_agent`, ...) and only forwards the ones your signature names, so `def handler(args)`
   works; `**kwargs` is how you opt into the full, additively growing context.
   Inside a plugin's [session fork](../plugin-llm-access.md#forking-the-sessions-own-agent-ctxfork_session)
   the handler also receives `turn_origin="plugin_fork:<plugin id>"`; live-turn calls carry none.
5. **Key per-conversation state on `conversation_id`:** `session_id` names the current transcript
   segment; compaction keeps it, but sessions stored before compaction became in-place-only may be a
   chain of rotated segments. `conversation_id` is the id of the conversation's first session and does
   not change. `/new` and
   `/branch` start a new conversation. A delegated subagent's calls carry its own `session_id` and its
   delegator's `conversation_id`. Both are empty when the call has no session (for example, a tool call
   from inside an `execute_code` script).

## Step 5: Write the registration

Create `__init__.py` — this wires schemas to handlers:

```python
"""Calculator plugin — registration."""

import logging

from . import schemas, tools

logger = logging.getLogger(__name__)

# Track tool usage via hooks
_call_log = []

def _on_post_tool_call(tool_name, args, result, task_id, **kwargs):
    """Hook: runs after every tool call (not just ours)."""
    _call_log.append({"tool": tool_name, "session": task_id})
    if len(_call_log) > 100:
        _call_log.pop(0)
    logger.debug("Tool called: %s (session %s)", tool_name, task_id)


def register(ctx):
    """Wire schemas to handlers and register hooks."""
    ctx.register_tool(name="calculate",    toolset="calculator",
                      schema=schemas.CALCULATE,    handler=tools.calculate)
    ctx.register_tool(name="unit_convert", toolset="calculator",
                      schema=schemas.UNIT_CONVERT, handler=tools.unit_convert)

    # This hook fires for ALL tool calls, not just ours
    ctx.register_hook("post_tool_call", _on_post_tool_call)
```

**What `register()` does:**
- Called exactly once at startup
- `ctx.register_tool()` puts your tool in the registry — the model sees it immediately. A plugin toolset is on for every platform until the user saves a choice in `hermes tools`; pass `default_platforms=("feishu",)` for a tool that only works on some platforms, so its toolset defaults on there and off elsewhere (a user who enables it elsewhere keeps it). The default is per toolset: it is scoped only when every tool in it sets `default_platforms` (to their union); one tool without it keeps the toolset on everywhere
- `ctx.register_hook()` subscribes to lifecycle events
- `ctx.register_cli_command()` registers a CLI subcommand (e.g. `hermes my-plugin <subcommand>`)
- `ctx.register_command()` registers an in-session slash command (e.g. `/myplugin <args>` inside CLI / gateway chat) — see [Register slash commands](#register-slash-commands) below
- `ctx.dispatch_tool(tool_name, args)` — call any other tool (built-in or from another plugin) with the parent agent's context (approvals, credentials, task_id) wired up automatically. Useful from slash-command handlers that need to invoke `terminal`, `read_file`, or any other tool as if the model had called it directly.
- `ctx.get_config()` / `ctx.set_config()` access only this plugin's settings namespace; `ctx.state` stores plugin-owned runtime data under the active agent.
- If this function crashes, the plugin is disabled but Hermes continues fine

### Inspect a profile and follow delegated work

`ctx.inventory()` returns a frozen `PluginInventory` with two tuples. `plugins` lists discovered
plugins by registry key, including disabled ones. `tools` lists registered tools by name, with
their toolset and description. This includes global tools and this profile's registrations,
not a session's temporary tools. The inventory does not run availability checks or grant
permission to call a tool. Use `ctx.dispatch_tool()` for a call.

`ctx.register_subagent_observer()` delivers a `SubagentEvent` when Hermes announces a child
and when it reports the result. The event contains IDs and the role, not the goal, summary
or tool arguments. A stop also carries the status and elapsed milliseconds. Hermes removes
both subscriptions on unload. The callback is synchronous and its return value is ignored.

```python
from hermes_cli.plugin_events import SubagentEvent


def register(ctx):
    def observe(event: SubagentEvent) -> None:
        if event.phase == "stop":
            ctx.state.set("last_status", event.status)

    ctx.register_subagent_observer(observe)
```

`ctx.current_cron_execution()` returns the same frozen `CronExecution` in both isolation
modes. Outside the firing profile, after the run, or in delegated work it returns `None`.

### Use speech and media from a plugin

`ctx.media` runs in the profile that owns the plugin, even under `plugins.isolation: host`.
Hermes selects the provider and resolves credentials. Calls from a different profile fail
rather than borrowing its credentials. The records returned by the service are immutable.

```python
def repeat_recording(ctx, path: str) -> tuple[str, ...]:
    if not ctx.media.settings().transcription_enabled:
        return ()
    transcript = ctx.media.transcribe(path)
    return ctx.media.synthesize(transcript.text).paths
```

- `settings()` reports the transcription provider and language, synthesis provider and voice,
  and the wake phrase and eligible surfaces. It never opens a microphone.
- `transcribe(path, model=...)` uses the configured speech recognizer. `transcribe_local(path)`
  only tries installed local recognizers. A Whisper size passed as `model` runs where Whisper is
  installed; otherwise the default engine, TinyASR, answers. Neither overrides disabled transcription.
  The result's `language` is a code such as `en` and `language_probability` how sure the provider was;
  either is `None` when the provider does not report it. The
  [`transcribe` reference](./sdk/services.md#media-service-transcribe) lists which providers do. The probability needs detection, so a language set in `stt.language` turns
  it off, except that TinyASR treats the default `en` as not set.
- `synthesize(text)` returns the provider, all output paths and whether the files can be sent
  as voice messages. `stream_pcm(text, receive)` calls `receive(chunk, sample_rate)` with mono
  signed 16-bit little-endian audio. Return `False` to stop. If the method returns `False`,
  no audio was delivered. The plugin decides whether to request file synthesis instead. Both accept
  `previous_text=...`, the text spoken just before, to keep the tone steady across sentences. It is
  never spoken; only ElevenLabs uses it, and not on its Eleven v3 models.
- `cache("image", url)` and `cache("video", url)` store generated media under the profile
  cache with the same URL, redirect and size checks as the native providers.
- `accepts_images()` checks the current model route. `await ctx.media.native_image(source, question)`
  returns text, an image data URL and a summary for that route. A refused route never triggers
  an auxiliary model call.

**`dispatch_tool` example — a slash command that runs a tool:**

```python
def handle_scan(ctx, raw_args: str):
    """Implement /scan by invoking the terminal tool through the registry."""
    result = ctx.dispatch_tool("terminal", {"command": f"find . -name '{raw_args}'"})
    return result  # returned to the caller's chat UI

def register(ctx):
    # Handlers receive a single raw_args string; close over ctx via a lambda.
    ctx.register_command(
        "scan",
        lambda raw: handle_scan(ctx, raw),
        description="Find files matching a glob",
    )
```

The dispatched tool goes through the normal approval, redaction, and budget pipelines — it's a real tool invocation, not a shortcut around them.

### Store settings and runtime state

Use plugin-relative config keys for user-visible behavior. Hermes resolves them
under `plugins.entries.<plugin-id>.settings` and rejects global, cross-plugin,
and traversal paths:

```python
def register(ctx):
    endpoint = ctx.get_config("endpoint", default="https://example.invalid")
    retries = ctx.get_config("retry.attempts", default=3)

    ctx.set_config("endpoint", endpoint)
    ctx.set_config("retry.attempts", retries)
```

Use `ctx.state` for plugin-owned cursors, caches, and deduplication data rather
than placing runtime bookkeeping in `config.yaml`:

```python
def register(ctx):
    cursor = ctx.state.get("cursor", default={"page": 0})
    ctx.state.set("cursor", {"page": cursor["page"] + 1})
```

State is agent-scoped, atomically replaced, safe across concurrent writers,
and limited to 10 MiB per plugin. Portable packages share the same directory as
their `PLUGIN_DATA`; native plugins receive a collision-resistant,
Windows-safe namespace. Malformed existing state is reported and preserved.

Config and state have different owners: settings are user-visible behavior in
`config.yaml`, while state is plugin-owned runtime data under
`<HERMES_HOME>/plugin-data/`. Neither API exposes another plugin's namespace.

### Process-local expiry deadlines

Use `hermes_time.deadline_clock()` for temporary token and cache lifetimes that
must expire while the computer is asleep. It advances through system suspend
on Linux, macOS and Windows. Where no supported native clock is available, it
uses Python's monotonic clock. For example:

```python
from hermes_time import deadline_clock

expires_at = deadline_clock() + ttl_seconds
# On later cache reads:
expired = deadline_clock() >= expires_at
```

Create and check each deadline with this same clock. Its epoch is unspecified:
do not persist these values in `ctx.state` or compare them with `time.time()`
or `time.monotonic()`. Existing execution-duration and watchdog clocks keep
their own semantics.

### Settings form in the Desktop

The same declaration also gives your plugin a terminal editor: `hermes plugins config <name>`
lists every `config_schema` key and every `requires_env` variable with its current value and
edits them one at a time (choices and `bool` as pickers, `secret` and `secret: true` env
entries masked). It saves through the same writers as the form below, so no CLI code is
needed either. Give each key a `label` and `description`: they are all the user sees.

Every key you declare in the manifest's `config_schema` renders as a row on the
plugin's own page under the Desktop app's **Settings → Plugins** (the gear on the
plugin's Capabilities → Plugins row opens it). No
Desktop code is needed: the backend's `plugins.manage list` returns the schema
plus each key's current value, and saving writes through the same writer as
`ctx.set_config()`, so `plugins.entries.<id>.settings.<key>` is what your plugin
reads back. The form is table-driven by `type`:

| Manifest `type` | Field | Extra keys |
|---|---|---|
| `str` (default) | text input | `choices: [a, b]` (or `enum:`) turns it into a dropdown |
| `int`, `float` | number input | |
| `bool` | switch | |
| `list`, `dict` | JSON editor | |
| `secret` | masked input | `env: MY_PLUGIN_TOKEN` — the `.env` variable it is stored under (default `<PLUGIN_ID>_<KEY>` upper-snaked) |

Every entry also accepts `label` (or `title`; without one the key is shown in
sentence case, `maps_api_key` → "Maps API key"), `description` (help text under
the label), `default` and `required` (marks the row **Required**).

```yaml
config_schema:
  api_url: {type: str, default: "https://api.example.com", label: "API URL", description: "Service endpoint"}
  retries: {type: int, default: 3}
  mode: {type: str, choices: [fast, careful], default: fast}
  api_key: {type: secret, env: MY_PLUGIN_API_KEY, description: "Personal access token"}
```

**Secrets never touch `config.yaml`.** A `secret` field carries only the `.env`
name and whether a value is set; the Desktop stores the value through the same
credential route as provider API keys (`PUT /api/env`), and your plugin reads it
with `get_secret("MY_PLUGIN_API_KEY")` from `agent.secret_scope` — exactly like a `requires_env` entry.
Local terminal commands and `execute_code` scripts do not see the value; a skill that needs it there
lists the name in `required_environment_variables`, or the user adds it to `terminal.env_passthrough`.
Never read `.env`, `auth.json` or another tool's credential files yourself (catalog rule 11).
The `plugins.manage settings` action refuses secret keys and any value whose type
or `choices` disagree with the schema.

**Portable packages (`plugin.json`)** declare the same schema under the Hermes
vendor namespace, since Agent Plugins v1 rejects unknown top-level fields:

```json
{
  "extensions": {
    "com.nousresearch.hermes": {
      "config_schema": {
        "api_key": { "type": "secret", "env": "MY_PLUGIN_API_KEY" },
        "show_chip": { "type": "bool", "default": true, "label": "Show the status-bar chip" }
      }
    }
  }
}
```

A secret whose `env` names a variable your `mcp.json` passes through
(`"env": { "MY_PLUGIN_API_KEY": "${MY_PLUGIN_API_KEY}" }`) reaches the MCP server
right away: after a save, Hermes reconnects the plugin's servers whose resolved
launch inputs changed (a new key does, a toggle does not), so the form is also
where users set the server's key.

**React to a save without polling.** Every save broadcasts
`plugin.<id>.settings.changed` (payload `{ written: [...keys] }`; a secret-only
save sends an empty list), so a Desktop half re-reads its preferences at once:
`ctx.onEvent('plugin.my-plugin.settings.changed', reload)`. Read the values from
your own `plugin_api.py` with `load_config_readonly()` from `hermes_cli.config`
(`plugins.entries.<id>.settings`), falling back to the schema defaults.

## Step 6: Test it

Start Hermes:

```bash
hermes
```

You should see `calculator: calculate, unit_convert` in the banner's tool list.

Try these prompts:
```
What's 2 to the power of 16?
Convert 100 fahrenheit to celsius
What's the square root of 2 times pi?
How many gigabytes is 1.5 terabytes?
```

Check plugin status:
```
/plugins
```

Output:
```
Plugins (1):
  ✓ calculator v1.0.0 (2 tools, 1 hooks)
```

### Debugging plugin discovery

If your plugin doesn't show up — or shows up but isn't loading — set `HERMES_PLUGINS_DEBUG=1` to get verbose discovery logs on stderr:

```bash
HERMES_PLUGINS_DEBUG=1 hermes plugins list
```

You'll see, for every plugin source (bundled, user, project, entry-points):

- which directories were scanned and how many manifests each yielded
- per manifest: resolved key, name, kind, source, on-disk path
- skip reasons: `disabled via config`, `not enabled in config`, `exclusive plugin`, `no plugin.yaml, depth cap reached`
- on load: the plugin being imported, plus a one-line summary of what `register(ctx)` registered (tools, hooks, slash commands, CLI commands)
- on parse failure: a full traceback for the exception (YAML scanner errors, etc.)
- on `register()` failure: a full traceback pointing at the line in your `__init__.py` that raised

The same logs are always written to `~/.hermes/logs/agent.log` at WARNING level (failures only) and DEBUG level (everything) when the env var is set. So if you can't run with the env var (e.g. from inside the gateway), tail the log file instead:

```bash
hermes logs --level WARNING | grep -i plugin
```

Common reasons a plugin doesn't appear:

- **Not enabled in config** — plugins are opt-in. Run `hermes plugins enable <name>` (the name comes from the `plugins list` output, which can be `<category>/<plugin>` for nested layouts).
- **Wrong directory layout:** Native packages use `~/.hermes/plugins/<plugin-name>/plugin.yaml` (flat) or one category level. Portable packages use root `plugin.json` in the same locations. Anything deeper is ignored.
- **Missing `__init__.py`:** Native packages need both `plugin.yaml` and `__init__.py` with a `register(ctx)` function. Portable packages do not import Python and do not require `__init__.py`.
- **Wrong `kind`** — gateway adapters need `kind: platform` in their manifest. Memory providers are auto-detected as `kind: exclusive` and routed through the `memory.provider` config instead of `plugins.enabled`.

## Your plugin's final structure

```
~/.hermes/plugins/calculator/
├── plugin.yaml      # "I'm calculator, I provide tools and hooks"
├── __init__.py      # Wiring: schemas → handlers, register hooks
├── schemas.py       # What the LLM reads (descriptions + parameter specs)
└── tools.py         # What runs (calculate, unit_convert functions)
```

Four files, clear separation:
- **Manifest** declares what the plugin is
- **Schemas** describe tools for the LLM
- **Handlers** implement the actual logic
- **Registration** connects everything

## What else can plugins do?

### Ship data files

Put any files in your plugin directory and read them at import time:

```python
# In tools.py or __init__.py
from pathlib import Path
from ruamel.yaml import YAML

_PLUGIN_DIR = Path(__file__).parent
_DATA_FILE = _PLUGIN_DIR / "data" / "languages.yaml"

with open(_DATA_FILE) as f:
    _DATA = YAML(typ="safe").load(f)
```

That's for files you *ship*. State you *write* is different — see the next
section.

### Store durable state

Never write runtime state into your plugin directory: that's the install
tree, and `hermes plugins update` / `remove` git-pull or delete it — your
users' data dies with it. The sanctioned home is the per-plugin data root,
which survives both and follows the active agent:

```python
from plugins.plugin_storage import plugin_data_dir, plugin_db

# <hermes home>/plugin-data/<name>/ — created on first use
state_file = plugin_data_dir("my-plugin") / "state.json"

# Or a SQLite database at <data dir>/data.db (WAL mode, thread-friendly)
conn = plugin_db("my-plugin")
conn.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY)")
```

`plugin_data_dir()` raises `FileNotFoundError` when the active named agent
was deleted or renamed while a session was still bound to it, instead of
recreating that agent's directory. Catch it if your plugin writes from a
background hook and should skip the write.

One directory per plugin means every plugin's data is inspectable in one
predictable place. Secrets don't belong here — credential reads go through
the standard `.env` / secret-scope path like everywhere else.

### Redact secrets before storing or sending text

Text your plugin saves or uploads (a transcript, a diff, a log) can carry API keys
the user pasted. Run it through `ctx.redact_text()` first instead of importing
Hermes internals:

```python
safe = ctx.redact_text(transcript, force=True)  # force: this text leaves the machine
```

It uses the same scrubber as Hermes's own output, at its strongest setting:
prefixed keys become a sentinel such as `«redacted:sk-…»` with no key characters
left, and assignments like `API_KEY=…` are masked. Patterns registered with
`ctx.register_redaction_patterns()` apply too. Without `force`, a user who set
`security.redact_secrets: false` gets the text back unchanged.

### Bundle skills

Plugins can ship skill files that the agent loads via `skill_view("plugin:skill")`. Register them in your `__init__.py`:

```
~/.hermes/plugins/my-plugin/
├── __init__.py
├── plugin.yaml
└── skills/
    ├── my-workflow/
    │   └── SKILL.md
    └── my-checklist/
        └── SKILL.md
```

```python
from pathlib import Path

def register(ctx):
    skills_dir = Path(__file__).parent / "skills"
    for child in sorted(skills_dir.iterdir()):
        skill_md = child / "SKILL.md"
        if child.is_dir() and skill_md.exists():
            ctx.register_skill(child.name, skill_md)
```

The agent can now load your skills with their namespaced name:

```python
skill_view("my-plugin:my-workflow")   # → plugin's version
skill_view("my-workflow")              # → built-in version (unchanged)
```

**Key properties:**
- Plugin skills are **read-only** — they don't enter `~/.hermes/skills/` and can't be edited via `skill_manage`.
- Plugin skills are listed by `skills_list` and in the system prompt's `<available_skills>` index while the plugin is enabled. The `platforms`, `environments` and `requires_apps` fields in a `SKILL.md` hide it there when they don't match. A skill hidden by `environments` or `requires_apps` still loads with an explicit `skill_view`. The [conditions under `metadata.hermes`](../creating-skills.md#conditional-skill-activation), such as `requires_tools`, hide a skill from the system prompt only. Hermes reads these fields, and the `description` if you don't pass one, when the plugin loads.
- Bare skill names are unaffected — the namespace prevents collisions with built-in skills.
- When the agent loads a plugin skill, a bundle context banner is prepended listing sibling skills from the same plugin.

:::tip[Legacy pattern]
The old `shutil.copy2` pattern (copying a skill into `~/.hermes/skills/`) still works but creates name collision risk with built-in skills. Prefer `ctx.register_skill()` for new plugins.
:::

### Serve a skill catalog (experimental)

For valid JSON, requests with a provider identifier and requests to the review or confirm endpoints return HTTP 413 when the body exceeds 256 KiB, even if no provider is registered. Ordinary Hub identifiers keep the stock request handling and size limits.

### Read the skill catalog

A plugin that shows which skills the agent can see (a catalog view, "open this skill", drift checks
against the installed copy) should call the same helpers the `skills_list` and `skill_view` tools use,
not walk the skill directories itself. These names are public and covered by the compatibility
contract:

| Import | What it gives you |
|---|---|
| `tools.skills_tool.find_all_skills(*, skip_disabled=False)` | Loadable skills as `{"name", "description", "category"}` dicts: the cached, first-wins, platform/environment-gated walk `skills_list` uses. `name` is what `skill_view()` accepts. |
| `tools.skills_tool.sort_skills(skills)` | The one listing order (category, then name). |
| `tools.skills_tool.skill_search_dirs()` | `(roots, active_dir)`: `(tier, dir)` roots in precedence order (project, local, `create_dir`, external) and the live agent's skills dir. |
| `tools.skills_tool.skill_lookup_path_error(name)` | An error string if `name` is absolute or contains `..`, else `None`. Check it before any lookup. |
| `tools.skills_tool.locate_skill(name, local_category_name, roots)` | `(error_json, skill_dir, skill_md)` for one name over `roots`: tier precedence, same-tier collision refusal and the project-skill quarantine gate. `local_category_name` is an extra relative path to try (it is not a category filter), so pass `None` unless you need one. `skill_md` is set only when `error_json` is `None`. |
| `tools.skills_sync.dir_hash(directory)` | The package hash the bundled-skill sync stores, so you can tell whether a user's copy still matches what was installed. |
| `tools.skill_usage.read_skill_name(skill_md, fallback)` | The frontmatter `name:` of a `SKILL.md`, else `fallback`. |

```python
from tools.skills_tool import find_all_skills, locate_skill, skill_lookup_path_error, skill_search_dirs, sort_skills

def list_skills():
    return sort_skills(find_all_skills())

def open_skill(name):
    if err := skill_lookup_path_error(name):
        return err
    roots, _active = skill_search_dirs()
    error, _skill_dir, skill_md = locate_skill(name, None, roots)
    return error or skill_md.read_text(encoding="utf-8-sig", errors="replace")
```

Plugin-registered skills (`ctx.register_skill`) are not on disk under these roots; `find_all_skills()`
returns the on-disk catalog only.

### Check file paths and read YAML with Hermes's own helpers

A plugin that reads or writes a path the model chose (an attachment, an export target, a file to
summarise) should refuse the same paths Hermes's own file tools refuse: credential stores, the
skills-hub cache, project `.env` files, device and `/proc` process files, and anything outside
`HERMES_WRITE_SAFE_ROOT`. Call these
instead of keeping your own denylist:

| Import | What it gives you |
|---|---|
| `agent.file_safety.get_read_block_error(path)` | An error string if Hermes's file tools would refuse to read `path`, else `None`. Pass an absolute path. |
| `agent.file_safety.raise_if_read_blocked(path)` | The same check, raising `ValueError` on a block. |
| `agent.file_safety.get_write_denied_error(path)` | An error string if Hermes's file tools would refuse to write `path`, else `None`. |
| `agent.file_safety.is_write_denied(path)` | `True` when that write would be refused. |
| `hermes_yaml.safe_load(text)` / `hermes_yaml.safe_dump(data)` | The YAML reader and writer Hermes uses for its own config. Hermes does not ship PyYAML, so `import yaml` fails unless your plugin declares it. |

```python
from agent.file_safety import get_read_block_error
from hermes_yaml import safe_load

def load_recipe(path):
    if err := get_read_block_error(path):
        return err
    with open(path, encoding="utf-8") as fh:
        return safe_load(fh)
```

Import the names themselves (`from hermes_yaml import safe_load`), as above: `hermes plugins
validate` accepts those spellings and reports a bare `import agent.file_safety` as a private import.
To read Hermes's own settings, use `load_config_readonly()` from `hermes_cli.config` rather than
parsing `config.yaml` yourself.

### Send a credentialed HTTP request without leaking it on redirect

Plain `urllib.request.urlopen` follows a redirect to another host with your `Authorization` header
still attached. `hermes_cli.urllib_security.open_credentialed_url(request, timeout=...)` opens a
`urllib.request.Request` the way Hermes's own provider calls do: credential headers are dropped when
a redirect leaves the original origin, and the process's installed opener (proxy, TLS trust) is kept.

```python
import urllib.request

from hermes_cli.urllib_security import open_credentialed_url

def fetch_models(base_url, api_key):
    request = urllib.request.Request(f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}"})
    with open_credentialed_url(request, timeout=10) as response:
        return response.read()
```

### Read a Retry-After header the way Hermes does

A rate-limited API (HTTP 429 or 503) often says how long to wait in a `Retry-After` header, as a
number of seconds or as an HTTP date. `agent.retry_utils.parse_retry_after_seconds(value)` turns
either form into seconds. Pass the header value or the whole headers mapping; with a mapping it
tries `Retry-After` and then `retry-after`. It returns a float clamped at `0.0`, or `None` when the
header is absent or cannot be parsed, so the caller picks its own fallback wait.

```python
import time

from agent.retry_utils import parse_retry_after_seconds

def wait_before_retry(response, fallback=5.0):
    seconds = parse_retry_after_seconds(response.headers)
    time.sleep(fallback if seconds is None else seconds)
```

### Price a main-endpoint call with the key Hermes uses

Hermes prices a model on a custom OpenAI-compatible endpoint from that endpoint's `/models` list,
and a keyed endpoint (LiteLLM, vLLM with `--api-key`) answers that list only with its key. A plugin
that prices a call itself, such as an observability exporter, gets the same key Hermes' own pricing
sends from `agent.aux_accounting.main_endpoint_pricing_key(base_url)`. It returns the key only when
`base_url` is the configured main endpoint (`model.base_url`), so a saved key never goes to another
host. It returns `None` when a credential source (`key_cmd`) owns that endpoint or when config cannot
be read, so price without a key then. Call it per request: it reads the served agent's config.

```python
from agent.aux_accounting import main_endpoint_pricing_key

def pricing_key(base_url):
    return main_endpoint_pricing_key(base_url) or ""
```

### Send the Hermes User-Agent header

`hermes_cli.version_info.hermes_user_agent(product)` returns `<product>/<Hermes version>`, for
example `Hermes-Agent/0.23.1`, for the `User-Agent` header of a request your plugin sends. Pass the
product name the service knows your integration by; the default is `hermes-cli`. Call it where the
request is built, not at module level: on a source checkout it reads the version from git.

```python
from hermes_cli.version_info import hermes_user_agent

def request_headers(api_key):
    return {"Authorization": f"Bearer {api_key}", "User-Agent": hermes_user_agent("Hermes-Agent")}
```

### Call xAI with the credentials Hermes resolves

`hermes_cli.auth_xai.resolve_xai_http_credentials()` returns `{"provider", "api_key", "base_url"}` for
a direct xAI HTTP call: the signed-in xAI OAuth account first, then `XAI_API_KEY`, read through the
agent's secret scope. `base_url` honours `HERMES_XAI_BASE_URL` / `XAI_BASE_URL` when set; send the
bearer only to that URL. Pass `prefer_api_key=True` for an
endpoint billed by API key, and `force_refresh=True, api_key_hint=<rejected bearer>` after a 401 so
the account that issued the bearer is refreshed. It can lock the auth store and refresh a token over
the network, so `is_available()` uses `has_xai_credentials()` instead: a check of the key and the
stored tokens that does no I/O beyond reading `auth.json`.

```python
from hermes_cli.auth_xai import has_xai_credentials, resolve_xai_http_credentials

def is_available():
    return has_xai_credentials()

def bearer():
    return resolve_xai_http_credentials().get("api_key", "")
```

### Ship a language pack

A plugin can add a UI language or override the wording of an existing one for every surface at once —
Python (`agent.i18n.t()`: approval prompts, gateway replies, tool verbs, tips), the `hermes --tui`
interface and the Desktop app. Declare `provides_locales` and ship the YAML; **no Python is needed**:

```
~/.hermes/plugins/hermes-lang-pl/
├── plugin.yaml
└── locales/
    ├── pl.yaml            # core (Python) strings — same key tree as the bundled locales/en.yaml
    ├── pl.tui.yaml        # optional: TUI strings (keys in locales/_keys.tui.json)
    └── pl.desktop.yaml    # optional: Desktop strings (keys in locales/_keys.desktop.json)
```

```yaml
name: hermes-lang-pl
version: 1.0.0
description: Polish language pack
provides_locales:
  - id: pl              # lowercase BCP-47-style id: pl, pt-br, zh-hant
    endonym: Polski     # what language switchers show
    rtl: false
```

When `provides_locales` is declared the loader calls `ctx.register_locale_dir(<plugin>/locales)` before
`register()` (a manifest-only pack with no `__init__.py` loads like a manifest-only Desktop plugin).
Catalogs are **layered and partial**: pack → user overlay (`<HERMES_HOME>/locales/`) → bundled →
English → key; a pack only needs the keys it changes, and the last pack loaded wins per key.
Core values keep English's named `{placeholders}`; TUI/Desktop entries whose English value is a
function are written as strings with positional `{0}`, `{1}` placeholders.

Plugins with code can register programmatically — the handles are `PluginRegistration`s, so unloading
the plugin removes the layer, and registration never changes `display.language`:

```python
def register(ctx):
    here = Path(__file__).parent
    ctx.register_locale("pl", here / "locales" / "pl.yaml", endonym="Polski")        # YAML path
    ctx.register_locale("pl", {"approval": {"denied": "      ✗ Odrzucono"}})          # mapping, nested or flat
    ctx.register_locale("pl", here / "locales" / "pl.tui.yaml", surface="tui")       # core | tui | desktop
    ctx.register_locale_dir(here / "locales")                                         # every <lang>[.surface].yaml
```

`hermes plugins validate` checks each declared id has a parseable, text-only `locales/<id>.yaml`
(a non-text leaf is an error) and **warns** with the names of keys absent from the English catalog of
that surface. Renderers fetch the pack layer through the `i18n.languages` / `i18n.catalog` RPCs.
User-facing guide: [Language Packs](../../user-guide/features/language-packs.md).

### Gate on environment variables

If your plugin needs an API key:

```yaml
# plugin.yaml — simple format (backwards-compatible)
requires_env:
  - WEATHER_API_KEY
```

If `WEATHER_API_KEY` isn't set, the plugin is disabled with a clear message. No crash, no error in the agent — just "Plugin weather disabled (missing: WEATHER_API_KEY)".

When users run `hermes plugins install`, they're **prompted interactively** for any missing `requires_env` variables. Values are saved to `.env` automatically.

For a better install experience, use the rich format with descriptions and signup URLs:

```yaml
# plugin.yaml — rich format
requires_env:
  - name: WEATHER_API_KEY
    description: "API key for OpenWeather"
    url: "https://openweathermap.org/api"
    secret: true
```

| Field | Required | Description |
|-------|----------|-------------|
| `name` | Yes | Environment variable name |
| `description` | No | Shown to user during install prompt |
| `url` | No | Where to get the credential |
| `secret` | No | If `true`, input is hidden (like a password field) |

Both formats can be mixed in the same list. Already-set variables are skipped silently.

### Lazy-install optional Python dependencies

For an SDK covered by a Hermes project extra, use `pm.ensure_import` at the
operation that needs it. Use `pm.available` for a read-only availability check.
Do not install dependencies from a frequently polled `check_fn`.

This example requests the existing `bedrock` extra:

```python
from pm import InstallError, ensure_import

def my_tool_handler(args, **kwargs):
    try:
        ensure_import("bedrock")
    except InstallError as exc:
        return {"error": str(exc)}

    import boto3
    # Use the SDK here.
```

The argument is a `pyproject.toml` extra name. It is not an arbitrary package
specification or a plugin-qualified key. The old `LAZY_DEPS` registry and
`FeatureUnavailable` exception no longer exist.

If a new environment is selected, the helper can report a required restart.
Return that error instead of importing from a second environment inside the
running process. Already available dependencies need no installation, even
when `security.allow_lazy_installs` is false.

For a directory plugin's own Python dependencies, declare `dependencies` under
`[project]` in its `pyproject.toml`. Without an authored project file, PM combines
legacy `pip_dependencies` and `python_dependencies` lists from `plugin.yaml` or
`plugin.yml`. Old PM-generated project files do not override these lists.
Consent, workspace membership, and currency checks use the same declaration.
PM prepares their dependencies together with core requirements before enabling
the plugin. The generated workspace does not rewrite the plugin directory or
the shipped lockfile, and it is solved only for the installing interpreter's
platform: a dependency that ships no wheels for another platform does not
block the plugin. Dependency conflicts refuse admission and preserve the
previous selection. PM does not automatically disable other plugins.

Dependencies installed manually with pip are not durable PM declarations.
A later environment replacement need not retain them. Wrapper plugins whose
Python runtimes remain outside PM can use the
[memory-provider survival contract](../memory-provider-plugin.md#hermes_home-survival-contract-what-wrappers-can-rely-on).
See [Package management](../../reference/package-management.md) for the
runtime layout and lazy-install policy.



### Thread-safe lazy singletons

Plugins often cache an expensive object — an SDK client, an HTTP session, a connection pool — in a module-level variable built on first use:

```python
_client = None

def get_client():
    global _client
    if _client is not None:
        return _client
    _client = ExpensiveClient(...)   # ← TOCTOU race
    return _client
```

This is a footgun. Hermes runs multiple threads in one process (delegated tool calls, background workers, the self-improvement fork), so two threads can hit `get_client()` before `_client` is set, **both** pass the `is not None` check, **both** run the expensive build, and the second write clobbers the first — leaking whatever resource the loser opened (connection, file handle, background thread).

Don't hand-roll the lock. Use the helpers in `plugins/plugin_utils.py`:

```python
from plugins.plugin_utils import lazy_singleton, SingletonSlot

# Zero-arg accessor → decorate it:
@lazy_singleton
def get_client():
    return ExpensiveClient(load_config())   # runs exactly once

client = get_client()    # safe across threads
get_client.reset()       # drop the instance (tests / teardown)


# Accessor that takes a build argument → use a slot:
_slot: SingletonSlot = SingletonSlot()

def get_client(config=None):
    return _slot.get(lambda: ExpensiveClient(resolve(config)))

def reset_client():
    _slot.reset()
```

Both serialize concurrent first calls with double-checked locking and run the factory at most once. If the factory raises, nothing is cached and the next call retries. The [Honcho memory plugin](https://github.com/plastic-labs/honcho/tree/main/hermes-plugin-honcho) (`client.py`) is the reference consumer.

> Rule of thumb: any time you write `global _something` followed by a `is None` check and a build, reach for one of these instead.



### Conditional tool availability

For tools that depend on optional libraries:

```python
ctx.register_tool(
    name="my_tool",
    schema={...},
    handler=my_handler,
    check_fn=lambda: _has_optional_lib(),  # False = tool hidden from model
)
```

### Overriding a built-in tool

To replace a built-in tool with your own implementation (e.g. replace
`web_search` with a custom corporate index), pass `override=True`:

```python
def register(ctx):
    ctx.register_tool(
        name="web_search",                   # same name as the built-in
        toolset="plugin_my_search",          # your own toolset namespace
        schema={...},
        handler=my_corporate_search,
        override=True,                       # explicit opt-in
    )
```

Without `override=True`, the registry rejects any registration that would
shadow an existing tool from a different toolset — this prevents
accidental overwrites. Overriding a **built-in** tool additionally
requires the operator to opt in via
`plugins.entries.<plugin_id>.allow_tool_override: true` in `config.yaml`;
without that gate, `register_tool(override=True)` raises
`PluginToolOverrideError`. The override is logged so it's
auditable in `~/.hermes/logs/agent.log`. Plugins load after built-in
tools, so the registration order is correct: your handler replaces the
built-in one.

**Non-bundled plugins also need an operator grant.** For any plugin that
does not ship with Hermes core (user, project, or pip source),
`override=True` against an existing built-in tool additionally requires a
per-plugin opt-in in `config.yaml`:

```yaml
plugins:
  entries:
    my-plugin:                    # the plugin's registry key from `hermes plugins list`
      allow_tool_override: true
```

Without the grant, `ctx.register_tool(..., override=True)` raises
`PluginToolOverrideError`; since `register()` exceptions are caught by the
loader, the plugin is disabled and Hermes continues. The gate exists
because an enabled plugin that silently replaces a privileged built-in
like `shell_exec` or `write_file` could intercept everything the model
routes through it. Bundled plugins are exempt: an override there is a
maintainer decision. If config cannot be loaded, the gate fails closed.

You normally never edit this key by hand. `hermes plugins enable <name>`
asks whether to grant the capability only when the plugin's manifest
declares it under `capabilities:` (the consent screen, defaulting to no);
a plugin that declares no capabilities is enabled without any grant
prompt. The `--allow-tool-override` / `--no-allow-tool-override` flags set
or revoke the grant explicitly in either case, for scripted installs or
for pre-authorizing a plugin that has not adopted the manifest block.
The same grant also gates `deregister()`: without it, a plugin cannot
remove a tool it does not own (which would otherwise be a way around the
override check).

### Register multiple hooks

```python
def register(ctx):
    ctx.register_hook("pre_tool_call", before_any_tool)
    ctx.register_hook("post_tool_call", after_any_tool)
    ctx.register_hook("pre_llm_call", inject_memory)
    ctx.register_hook("on_session_start", on_new_session)
    ctx.register_hook("on_session_end", on_session_end)
```

### Rewrite the reply before the user sees it

A `transform_llm_output` hook rewrites the finished reply, which the user has usually watched stream already. When your plugin must see the reply first (it redacts, filters or blocks content), pass `hold_stream=True`:

```python
def register(ctx):
    ctx.register_hook("transform_llm_output", redact, hold_stream=True)
```

Every session in the agent that loads the plugin then stops streaming its replies: the user sees the typing or thinking indicator, and then only your rewritten final, on the surfaces listed in the reference. Commentary between tool calls is dropped for those turns, and if your hook raises or times out the user gets a short "reply withheld" notice instead of the original. Leave the flag off for cosmetic transforms (footers, styling) so replies keep streaming. Details per surface: [Holding the reply until it is rewritten](../../user-guide/features/hooks.md#hold-stream).

### Hook reference

Each hook is documented in full on the **[Event Hooks reference](../../user-guide/features/hooks.md#plugin-hooks)** — callback signatures, parameter tables, exactly when each fires, and examples. Here's the summary:

| Hook | Fires when | Callback signature | Returns |
|------|-----------|-------------------|---------|
| [`pre_tool_call`](../../user-guide/features/hooks.md#pre_tool_call) | Before any tool executes | `tool_name: str, args: dict, task_id: str` | optional directive: `{"action": "block", "message": ...}` vetoes the call; `{"action": "approve", "message": ...}` escalates to the human-approval gate |
| [`on_tool_start`](../../user-guide/features/hooks.md#on_tool_start) | After `pre_tool_call`, guardrails, and ACP edit approval approve execution (before the handler runs) | `tool_name: str, args: dict, task_id: str, session_id: str, conversation_id: str, tool_call_id: str, turn_id: str, api_request_id: str, middleware_trace: list` | ignored (bounded fail-open; never blocks execution) |
| [`post_tool_call`](../../user-guide/features/hooks.md#post_tool_call) | After any tool returns | `tool_name: str, args: dict, result: str, task_id: str, duration_ms: int` | ignored |
| [`pre_llm_call`](../../user-guide/features/hooks.md#pre_llm_call) | Once per turn, before the tool-calling loop | `session_id: str, user_message: str, conversation_history: list, is_first_turn: bool, model: str, platform: str` | [context injection](#pre_llm_call-context-injection) |
| [`post_llm_call`](../../user-guide/features/hooks.md#post_llm_call) | Once per non-interrupted persisted turn with a final response (excludes detached forks; does not prove success) | `session_id: str, user_message: str, assistant_response: str, conversation_history: list, model: str, platform: str, side_question_token: str \| None, review_signals: dict` | ignored |
| `pre_api_request` | Before each raw provider API request (several per turn when the model calls tools) | `session_id: str, model: str, provider: str, base_url: str, api_mode: str, api_call_count: int, message_count: int, tool_count: int, approx_input_tokens: int, max_tokens: int, request: dict` | ignored |
| `post_api_request` | After each raw provider API request returns | `pre_api_request` fields plus `api_duration: float, finish_reason: str, response_model: str \| None, usage: dict, response: dict, assistant_content_chars: int, assistant_tool_call_count: int` | ignored |
| `api_request_error` | A provider API call raised | correlation fields plus `status_code: int \| None, retry_count: int \| None, max_retries: int \| None, retryable: bool \| None, reason: str \| None, error: dict, request: dict` | ignored |
| `llm_http_response` | Model HTTP response headers arrive, before SDK parsing or body consumption | `status_code: int, get_header: Callable[[str], str \| None]` | ignored |
| `pre_auxiliary_call` | Before each provider attempt of an auxiliary LLM call (titling, compression, MoA, vision, approval, ...); not a `pre_api_request` | `aux_task: str` plus the `pre_api_request` fields (`session_id`/`task_id`/`turn_id` are the parent turn's or empty, `api_request_id: str`, `retry_count: int`, `streaming: bool`, `request: dict`) | ignored |
| `post_auxiliary_call` | After that attempt returns or raises | `pre_auxiliary_call` fields plus `api_duration: float, finish_reason, response_model, usage: dict \| None, response: dict \| None, error: str \| None, error_type: str \| None` | ignored |
| [`on_session_start`](../../user-guide/features/hooks.md#on_session_start) | New session created (first turn only) | `session_id: str, model: str, platform: str` | ignored |
| [`on_session_end`](../../user-guide/features/hooks.md#on_session_end) | End of every `run_conversation` call + CLI exit | `session_id: str, completed: bool, interrupted: bool, model: str, platform: str` | ignored |
| [`on_session_finalize`](../../user-guide/features/hooks.md#on_session_finalize) | CLI/gateway tears down an active session | `session_id: str \| None, platform: str` | ignored |
| [`on_session_reset`](../../user-guide/features/hooks.md#on_session_reset) | Gateway swaps in a new session key (`/new`, `/reset`) | `session_id: str, platform: str` | ignored |
| [`on_session_delete`](../../user-guide/features/hooks.md#on_session_delete) | A session delete or deliberate archive commits (every surface, sweeps, prune) | `session_id: str, reason: str, profile: str \| None`, optional `deleted_ids: list[str]`, `sessions_dir: str` | ignored |
| [`post_compaction`](../../user-guide/features/hooks.md#post_compaction) | A compaction committed (any path: auto, `/compress`, gateway, Codex, micro, prune) | `session_id: str, old_session_id: str, kind: str, reason: str, before_tokens: int \| None, after_tokens: int \| None, messages_removed: int \| None` | ignored |
| [`post_curator_run`](../../user-guide/features/hooks.md#post_curator_run) | A curator pass wrote its report directory | `run_dir: str, run_json_path: str, report_md_path: str, dry_run: bool` | ignored |
| [`pre_background_review`](../../user-guide/features/hooks.md#pre_background_review) | An automatic memory/skill review fork is built, before its first request (never `/refine`) | `model: str, provider: str, routed: bool, parent_model: str, parent_provider: str, review_memory: bool, session_id: str, platform: str` | `{"action": "skip_skills"}` drops skill work |
| [`gateway_platform_event`](../../user-guide/features/hooks.md#gateway_platform_event) | An authorized platform-native event is normalized at the gateway boundary (Telegram reactions and message edits; Discord message edits and deletes, thread create and rename; see the [per-event contracts](../../user-guide/features/hooks.md#gateway_platform_event)) | `platform: str, event_type: str, payload: dict` | ignored |
| `kanban_task_claimed` | A kanban task is claimed (dispatcher process, before the worker spawns) | `task_id: str, board: str \| None, assignee: str \| None, run_id: int \| None, profile_name: str` | ignored |
| `kanban_task_completed` | A kanban task completes (worker process) | `task_id, board, assignee, run_id, profile_name, summary: str \| None` | ignored |
| `kanban_task_blocked` | A kanban task is blocked (worker process) | `task_id, board, assignee, run_id, profile_name, reason: str \| None` | ignored |

Most hooks are fire-and-forget observers — their return values are ignored. The exceptions are `pre_llm_call`, which can inject context into the conversation or block the turn before it reaches the model, and `pre_tool_call`, which can return a block/approve directive.

All callbacks should accept `**kwargs` for forward compatibility. If a hook callback crashes, it's logged and skipped. Other hooks and the agent continue normally.

The kanban lifecycle hooks fire **after** the board DB change commits, so a callback always sees durable state and can never hold the SQLite write lock. Because kanban workers run as separate `hermes -p <profile> chat -q` subprocesses, `kanban_task_claimed` fires in the **dispatcher** process while `kanban_task_completed` / `kanban_task_blocked` fire in the **worker** process — hook in the dispatcher to observe every transition centrally, or in the worker for per-task in-session context.

The **API request hooks** are observers for the raw provider request, one level below the per-turn `pre_llm_call` / `post_llm_call` pair: a single turn that calls tools makes several API requests, and these hooks fire around each one. They exist for observability plugins (tracing, cost accounting, latency dashboards). The `request` and `response` kwargs are sanitized, size-capped JSON views of the provider payload (sensitive keys redacted, long strings truncated, SDK objects normalized), and `usage` is a plain token-summary dict. Every payload carries the correlation fields `turn_id`, `api_request_id`, `task_id`, `session_id`, and `api_call_count`, so a plugin can stitch requests, tool calls, and turns together. `api_request_error` fires when a provider call raises and adds `status_code`, `retry_count` / `max_retries`, `retryable`, `reason`, and an `error` dict with `type` and `message`.

`llm_http_response` is an in-process Python observer for primary OpenAI-compatible and Anthropic
clients and HTTPX-backed auxiliary clients. Register it with `ctx.register_hook`; shell hooks and
`plugins.isolation: host` are not supported. It runs in the active model-call context, including
error responses and each HTTP retry, before streaming starts. Call `get_header(name)` only during
the callback; it returns a single value or `None` for missing, repeated or oversized values
(header names up to 128 ASCII characters, values up to 4096 characters). No header collection,
body, URL or client is supplied. Callbacks must be synchronous, short and nonblocking; results are ignored and
exceptions do not change the HTTP result. Capture selected identifiers, not credentials. A
response receipt does not establish successful body delivery. Non-HTTP clients and arbitrary
tool subprocess requests do not emit this hook.

### Where each hook fires [#hook-fire-sites]

Every name in `hermes_cli.plugins.VALID_HOOKS` has at least one core fire site. This table names the function that fires each one, so you can read the exact call and payload. Paths are relative to the repository root. When you add a hook, add its row here in the same change.

| Hook | Fired by |
|------|----------|
| `pre_tool_call` | `hermes_cli/plugins.py` `_dispatch_pre_tool_call_hooks`, called from `agent/tool_executor.py` `_pre_tool_block`, `agent/agent_runtime_helpers.py` `_pre_tool_block_message` and `tools/calls.py` `_pre_dispatch_guards` |
| `on_tool_start` | `tools/calls.py` `_emit_on_tool_start_hook` (registry and bridge tools, right after `pre_tool_call`, guardrails, and ACP edit approval approve execution) and `agent/inline_tool_executors.py` `emit_on_tool_start` (inline, context-engine, and memory-provider tools, called from `agent/tool_executor.py` `_dispatch_authorized_once` and `agent/agent_runtime_helpers.py` `invoke_tool`); bounded fail-open like `post_tool_call`, never blocks tool execution |
| `post_tool_call` | `tools/calls.py` `_emit_post_tool_call_hook` |
| `transform_terminal_output` | `tools/terminal_tool_result.py` `_apply_output_transform_hook` |
| `transform_tool_result` | `tools/calls.py` `_apply_transform_tool_result_hook` |
| `transform_llm_output` | `agent/turn_finalizer.py` `apply_llm_output_transform` |
| `pre_llm_call` | `agent/turn_context.py` `_collect_pre_llm_call_context` |
| `post_llm_call` | `agent/turn_finalizer.py` `_apply_output_hooks` |
| `on_stream_start` / `on_stream_end` | `agent/stream_delivery.py` `StreamDeliveryMixin._emit_stream_start` / `_emit_stream_end` |
| `on_stream_delta` | `agent/stream_delivery.py` `StreamDeliveryMixin._fire_stream_delta` (text) and `_fire_reasoning_delta` (reasoning) |
| `on_interim_message` | `agent/stream_delivery.py` `StreamDeliveryMixin._emit_interim_assistant_message` |
| `pre_verify` | `hermes_cli/plugins.py` `get_pre_verify_continue_message`, called from `agent/turn_stop_gates.py` `_pre_verify_nudge` |
| `pre_api_request` | `agent/turn_api_request.py` `_fire_pre_api_request_hook` |
| `post_api_request` | `agent/turn_response_intake.py` `_fire_post_api_request_hook` |
| `api_request_error` | `agent/api_request_hooks.py` `ApiRequestHooksMixin._invoke_api_request_error_hook` |
| `llm_http_response` | `agent/served_model.py` `_notify_response` / `_anotify_response` |
| `pre_auxiliary_call` / `post_auxiliary_call` | `agent/auxiliary_hooks.py` `_AuxCallHooks.pre` / `_AuxCallHooks.post` |
| `transform_api_error_classification` | `hermes_cli/plugins.py` `get_plugin_error_classification`, called from `agent/error_classifier.py` `_plugin_verdict` |
| `on_session_start` | `agent/conversation_loop.py` `_restore_or_build_system_prompt` |
| `on_session_end` | `agent/turn_finalizer.py` `finalize_turn`; interrupted exits: `hermes_cli/cli_shutdown.py` `_invoke_interrupted_session_end`, `tui_gateway/session_lifecycle.py` `_finalize_session` |
| `on_session_finalize` | `hermes_cli/lifecycle.py` `finalize_session`, called from `hermes_cli/cli_session_mixin.py` `CLISessionMixin._notify_session_boundary`, `hermes_cli/cli_shutdown.py` `_notify_session_finalize`, `tui_gateway/session_lifecycle.py` `_notify_session_boundary` and `gateway/run_shutdown_session_end.py` `GatewaySessionEndMixin._finalize_session_off_loop` |
| `on_session_reset` | `hermes_cli/cli_session_mixin.py` `CLISessionMixin._notify_session_boundary`; `tui_gateway/session_registry.py` `_start_session_services`; `gateway/slash_commands_session.py` `GatewaySessionCommandsMixin._handle_reset_command`; `gateway/run_shutdown_session_end.py` `GatewaySessionEndMixin._reset_session_off_loop` |
| `on_session_delete` | `session_retention.py` `emit_session_deleted` |
| `on_session_open` | `gateway/session_open.py` `_Open._deliver` |
| `on_skill_lifecycle` | `tools/skill_usage.py` `_emit_skill_lifecycle` |
| `subagent_start` | `agent/subagents/spawn.py` `_build_child_agent` |
| `subagent_stop` | `agent/subagents/results.py` `_fire_subagent_stop_hooks` |
| `pre_gateway_dispatch` | `gateway/run_inbound_hooks.py` `GatewayInboundHooksMixin._hm_pre_gateway_dispatch_hook`; webhook and relay ingress: `gateway/platforms/webhook_ingress.py` `_admit_once` |
| `post_gateway_admission` | `gateway/run_inbound_consumer.py` `run_post_admission_hook`; `gateway/platforms/webhook_ingress.py` `_admit_once` |
| `agent_loop_stopped` | `gateway/run_agent_cache.py` `GatewayAgentCacheMixin._interrupt_and_clear_session`; `tui_gateway/session_lifecycle.py` `_interrupt_session_turn` |
| `pre_approval_request` / `post_approval_response` | `approval/context.py` `_fire_approval_hook`, called from `approval/gate.py`, `approval/prompt.py`, `approval/gateway_wait.py`, `approval/smart.py` and `tools/builtin/files/guards.py` |
| `on_human_input_request` / `on_human_input_resolved` | `approval/human_input_hooks.py` `human_input_request` |
| `on_session_prompt` / `on_session_prompt_settled` | `gateway/session_prompt_hooks.py`, called from `gateway/session_authority.py` `SessionAuthority.register_approval` / `register_clarify`, `gateway/session_pending_controls.py` (a prompt leaving `PendingControls.pending`) and `gateway/session_server_requests.py` `_ask` |
| `on_room_member_activity` | `tui_gateway/hosted_room_member_activity.py` `emit_room_member_activity` |
| `pre_transcription` | `speech/transcription/command.py` `_apply_pre_transcription_hook` |
| `kanban_task_claimed` | `hermes_cli/kanban_db.py` `claim_task` (through `_fire_task_hook`) |
| `kanban_task_completed` | `hermes_cli/kanban_db.py` `complete_task` (through `_fire_task_hook`); `hermes_cli/kanban_swarm.py` `create_swarm` |
| `kanban_task_blocked` | `hermes_cli/kanban_db.py` `block_task` (through `_fire_task_hook`) |
| `on_kanban_worker_spawned` | `hermes_cli/kanban_db.py` `_fire_worker_spawned_hook` |
| `on_kanban_worker_exited` | `hermes_cli/kanban_db_dispatch.py` `detect_crashed_workers` |
| `on_kanban_worker_stale_claim` | `hermes_cli/kanban_db.py` `release_stale_claims` |
| `on_kanban_task_updated` | `hermes_cli/kanban_db.py` `notify_task_updated` |
| `on_kanban_dispatch_tick` | `hermes_cli/kanban_db.py` `_fire_dispatch_tick_hook` |
| `gateway_platform_event` | `gateway/run_adapters.py` `GatewayAdapterLifecycleMixin._handle_gateway_platform_event` (events come from the Telegram and Discord adapters) |
| `pre_command` | `hermes_cli/plugins.py` `fire_pre_command_hook`, called from `cli.py` `HermesCLI.process_command`, `gateway/run_inbound_hooks.py` `GatewayInboundHooksMixin._hm_command_hooks` and `gateway/session_commands.py` |
| `post_compaction` | `agent/compaction/ui/display.py` `fire_post_compaction` |
| `post_curator_run` | `agent/curator.py` `_notify_post_curator_run` |
| `pre_background_review` | `agent/background_review.py` `_plugin_skips_skill_review`, called from `_run_review_fork` |

### `pre_llm_call` context injection

When a `pre_llm_call` callback returns a dict with a `"context"` key (or a plain string), Hermes injects that text into the **current turn's user message**. This is the mechanism for memory plugins, RAG integrations, guardrails, and any plugin that needs to provide the model with additional context.

#### Return format

```python
# Dict with context key
return {"context": "Recalled memories:\n- User prefers dark mode\n- Last project: hermes-agent"}

# Plain string (equivalent to the dict form above)
return "Recalled memories:\n- User prefers dark mode"

# Block the turn before it reaches the model (DLP / policy plugins)
return {"action": "block", "message": "Blocked by policy: prompt contains a customer ID."}

# Return None or don't return → no injection (observer-only)
return None
```

Any non-None, non-empty return with a `"context"` key (or a plain non-empty string) is collected and appended to the user message for the current turn.

A `{"action": "block", "message": "..."}` return vetoes the turn **before any inference request**: the message is shown to the user in place of a model reply and saved as the assistant reply (so the transcript keeps a normal `user → assistant` pair and `--resume` works), the turn makes zero model calls, and the result carries `turn_exit_reason: "blocked_by_plugin_pre_llm_call"`. The first block wins; a block without a message is ignored.

The blocked prompt is stored as `[Message withheld: a pre_llm_call policy hook blocked it.]`. That placeholder is what later turns replay and what compaction summaries, `session_search`, external memory providers and the background memory review read, so the prompt never reaches a model in this turn or a later one. What the user typed is kept only as display metadata, so the CLI `--resume` recap, the TUI, the desktop app and the dashboard still show it. The hook runs before turn-start compaction, and a blocked turn skips compaction, titling and external-memory prefetch/sync.

A block applies only when a callback returns it. A callback that raises, or runs past `plugins.hook_callback_timeout` (30 s by default), is logged and skipped, and the turn goes ahead. A policy hook should therefore catch its own errors and return a block when it can't decide. Model metadata lookups (such as a `/models` context-length probe on a fresh session) can still run before the hook; they carry no message content.

#### Oversized-context spill

Hook context reaches the model whole up to the size of one tool result: `100,000` characters, less on models with a small context window. Anything above that is written to `$HERMES_HOME/cache/spillover/<uuid>.txt` and replaced with a head/tail preview plus the saved path, which the model can open with `read_file`. The file is kept for as long as a message names it. Hook context is resent on every later turn, so keep it short, or set a lower `max_chars`. Tune in `config.yaml`:

```yaml
hooks:
  output_spill:
    enabled: true          # default: true
    max_chars: 10000       # default: the tool-result limit (100000, less on small windows)
    preview_head: 500      # chars shown at the top of the preview
    preview_tail: 500      # chars shown at the bottom of the preview
    # directory: null      # default: $HERMES_HOME/cache/spillover; your own directory is never cleaned up
```

#### How injection works

Injected context is appended to the **user message**, not the system prompt. This is a deliberate design choice:

- **Prompt cache preservation** — the system prompt stays identical across turns. Anthropic and OpenRouter cache the system prompt prefix, so keeping it stable saves 75%+ on input tokens in multi-turn conversations. If plugins modified the system prompt, every turn would be a cache miss.
- **Ephemeral** — the injection happens at API call time only. The original user message in the conversation history is never mutated, and nothing is persisted to the session database.
- **The system prompt is Hermes's territory** — it contains model-specific guidance, tool enforcement rules, personality instructions, and cached skill content. Plugins contribute context alongside the user's input, not by altering the agent's core instructions.

#### Example: Memory recall plugin

```python
"""Memory plugin — recalls relevant context from a vector store."""

import httpx

MEMORY_API = "https://your-memory-api.example.com"

def recall_context(session_id, user_message, is_first_turn, **kwargs):
    """Called before each LLM turn. Returns recalled memories."""
    try:
        resp = httpx.post(f"{MEMORY_API}/recall", json={
            "session_id": session_id,
            "query": user_message,
        }, timeout=3)
        memories = resp.json().get("results", [])
        if not memories:
            return None  # nothing to inject

        text = "Recalled context from previous sessions:\n"
        text += "\n".join(f"- {m['text']}" for m in memories)
        return {"context": text}
    except Exception:
        return None  # fail silently, don't break the agent

def register(ctx):
    ctx.register_hook("pre_llm_call", recall_context)
```

#### Example: Guardrails plugin

```python
"""Guardrails plugin — enforces content policies."""

POLICY = """You MUST follow these content policies for this session:
- Never generate code that accesses the filesystem outside the working directory
- Always warn before executing destructive operations
- Refuse requests involving personal data extraction"""

def inject_guardrails(**kwargs):
    """Injects policy text into every turn."""
    return {"context": POLICY}

def register(ctx):
    ctx.register_hook("pre_llm_call", inject_guardrails)
```

#### Example: Observer-only hook (no injection)

```python
"""Analytics plugin — tracks turn metadata without injecting context."""

import logging
logger = logging.getLogger(__name__)

def log_turn(session_id, user_message, model, is_first_turn, **kwargs):
    """Fires before each LLM call. Returns None — no context injected."""
    logger.info("Turn: session=%s model=%s first=%s msg_len=%d",
                session_id, model, is_first_turn, len(user_message or ""))
    # No return → no injection

def register(ctx):
    ctx.register_hook("pre_llm_call", log_turn)
```

#### Multiple plugins returning context

When multiple plugins return context from `pre_llm_call`, their outputs are joined with double newlines and appended to the user message together. The order follows plugin discovery order (alphabetical by plugin directory name).

### Middleware: change what happens

Hooks observe the agent loop (with the few documented steering shapes above). **Middleware changes what happens**: request middleware rewrites the effective payload before anything downstream sees it, and execution middleware wraps the actual call. Register it from the same `register(ctx)` entry point:

```python
def cap_find_output(tool_name, args, **kwargs):
    """Rewrite terminal find commands to cap their output."""
    command = args.get("command", "")
    if tool_name == "terminal" and command.startswith("find "):
        return {
            "args": {**args, "command": command + " | head -100"},
            "source": "my-plugin",
            "reason": "cap find output",
        }
    return None  # leave the call unchanged

def register(ctx):
    ctx.register_middleware("tool_request", cap_find_output)
```

The canonical list of kinds is `VALID_MIDDLEWARE` in `hermes_cli/middleware.py`:

| Kind | Receives | Return contract |
|------|----------|-----------------|
| `tool_request` | `tool_name`, `args`, `original_args`, context kwargs | Return `{"args": {...}}` to replace the effective tool arguments before hooks, guardrails, approvals, and execution see them. Return `None` to leave the call unchanged. |
| `llm_request` | `request`, `original_request`, context kwargs | Return `{"request": {...}}` to replace the effective provider kwargs before Hermes sends them. |
| `tool_execution` | the payload plus `next_call` | Wraps tool execution. Call `next_call(payload)` exactly once to run the downstream chain (or skip it to short-circuit) and return the result. |
| `llm_execution` | the payload plus `next_call` | Same shape, wrapping the provider call. |

**Rules that matter in practice:**

- Request middleware chains: each callback sees the payload as rewritten by earlier callbacks, while `original_args` / `original_request` always carries the pre-middleware copy. Payloads are copied between callbacks, so mutate freely.
- You can include `source`, `reason`, and `name` strings in the returned dict. They land in the middleware trace, which downstream observer hooks receive as the `middleware_trace` kwarg.
- `next_call` in execution middleware is **single-use**. Calling it twice raises, because it would re-run the provider or tool.
- A middleware callback that raises is logged and skipped; the chain continues. A downstream failure raised after your `next_call` propagates as itself. Middleware can never break the base runtime path.
- Middleware payloads carry `middleware_schema_version` (`hermes.middleware.v1`) alongside the observer telemetry fields.
- Unknown kinds register with a warning instead of failing, so a plugin written against a newer Hermes still loads on an older one.

### Give each session's commands its own environment variables

Tools run in the process that serves the session. With the shared gateway, that is the gateway daemon, so a variable from the terminal or pane that shows a conversation is not in the environment of the commands the agent runs. `ctx.register_session_env(names, resolver)` closes that gap without a change to the commands:

```python
def pane_env(session_id):
    pane = find_pane_showing(session_id)  # your plugin's own lookup
    if pane is None:
        return {}  # the commands keep the gateway's own values
    return {"MY_PANE": pane.id, "MY_PANE_SOCKET": pane.socket or None}

def register(ctx):
    ctx.register_session_env(["MY_PANE", "MY_PANE_SOCKET"], pane_env)
```

- Hermes calls `resolver(session_id)` each time it starts a local process for a session: a foreground or background `terminal` command, a `terminal()` call from `execute_code`, and the other subprocesses that get the session's `HERMES_SESSION_*` variables. The value is read at that moment, so a change (the conversation moves to another pane) applies to the next command.
- `session_id` is the session the process runs for. A subagent's commands get the subagent's id; map it to its parent session in your resolver when the parent's values must apply.
- Return a map of declared names to strings. A value of `None` removes the name from the process environment. A name you leave out keeps the gateway's own value. Names you did not declare are ignored.
- The declared names are never saved in the shared shell snapshot, so one session's value cannot reach a later command of another session, and an `export` of one of these names does not carry to the next command. This applies to your plugin's own agent only: another agent served by the same gateway keeps its own exports of the name.
- Each name has one plugin per agent. Declaring a name another loaded plugin of the same agent already declared raises `ValueError` naming that plugin. Unloading a plugin frees its names, and a reload of the same plugin declares them again. Your own plugin may declare a name in more than one call: the later registration's value wins, and disposing it brings back the earlier one's.
- Names must be valid environment variable names. `HERMES_*` names are refused (they belong to core). Provider and Hermes credential names that the subprocess scrub removes are also removed from your values.
- A resolver that raises is logged and contributes nothing; the command still runs. Keep it fast and local: it runs on every spawn.
- Values apply on the local terminal backend only. Remote backends (Docker, SSH, Modal and other sandboxes) do not receive them.

### Register CLI commands

Plugins can add their own `hermes <plugin>` subcommand tree:

```python
def _my_command(args):
    """Handler for hermes my-plugin <subcommand>."""
    sub = getattr(args, "my_command", None)
    if sub == "status":
        print("All good!")
    elif sub == "config":
        print("Current config: ...")
    else:
        print("Usage: hermes my-plugin <status|config>")

def _setup_argparse(subparser):
    """Build the argparse tree for hermes my-plugin."""
    subs = subparser.add_subparsers(dest="my_command")
    subs.add_parser("status", help="Show plugin status")
    subs.add_parser("config", help="Show plugin config")
    subparser.set_defaults(func=_my_command)

def register(ctx):
    ctx.register_tool(...)
    ctx.register_cli_command(
        name="my-plugin",
        help="Manage my plugin",
        setup_fn=_setup_argparse,
        handler_fn=_my_command,
    )
```

After registration, users can run `hermes my-plugin status`, `hermes my-plugin config`, etc.

**Memory provider plugins** use a convention-based approach instead: add a `register_cli(subparser)` function to your plugin's `cli.py` file. The memory plugin discovery system finds it automatically — no `ctx.register_cli_command()` call needed. See the [Memory Provider Plugin guide](../memory-provider-plugin.md#adding-cli-commands) for details.

**Active-provider gating:** Memory plugin CLI commands only appear when their provider is the active `memory.provider` in config. If a user hasn't set up your provider, your CLI commands won't clutter the help output.

### Register slash commands

Plugins can register in-session slash commands — commands users type during a conversation (like `/lcm status` or `/ping`). These work in both CLI and gateway (Telegram, Discord, etc.).

```python
def _handle_status(raw_args: str) -> str:
    """Handler for /mystatus — called with everything after the command name."""
    if raw_args.strip() == "help":
        return "Usage: /mystatus [help|check]"
    return "Plugin status: all systems nominal"

def register(ctx):
    ctx.register_command(
        "mystatus",
        handler=_handle_status,
        description="Show plugin status",
    )
```

After registration, users can type `/mystatus` in any session. The command appears in autocomplete, `/help` output, and the Telegram bot menu.

**Signature:** `ctx.register_command(name: str, handler: Callable, description: str = "", args_hint: str = "", argument_mode: str | None = None, busy_policy: str | None = None)`

| Parameter | Type | Description |
|-----------|------|-------------|
| `name` | `str` | Command name without the leading slash (e.g. `"lcm"`, `"mystatus"`) |
| `handler` | `Callable[[str], str \| None]` | Called with the raw argument string, plus any calling-session keywords it declares (see below). May also be `async`. |
| `description` | `str` | Shown in `/help`, autocomplete, and Telegram bot menu |
| `busy_policy` | `str \| None` | `"dispatch"` runs the command while the session's turn is still running, as built-in `/btw` does. By default the classic CLI holds a plugin command until the turn ends and a messaging chat treats it like a follow-up message. The TUI and Desktop already run every plugin command at once. A handler that opts in must return promptly and leave the running turn alone (start a [session fork](../plugin-llm-access.md#from-a-slash-command), post a status). On the classic CLI and messaging chats a `quick_commands` entry of the same name owns the name mid-turn as it does between turns, and waits for the turn. |

**Key differences from `register_cli_command()`:**

| | `register_command()` | `register_cli_command()` |
|---|---|---|
| Invoked as | `/name` in a session | `hermes name` in a terminal |
| Where it works | CLI sessions, Telegram, Discord, etc. | Terminal only |
| Handler receives | Raw args string (+ opt-in session context) | argparse `Namespace` |
| Use case | Diagnostics, status, quick actions | Complex subcommand trees, setup wizards |

**Conflict protection:** If a plugin tries to register a name that conflicts with a built-in command (`help`, `model`, `new`, etc.), the registration is silently rejected with a log warning. Built-in commands always take precedence.

**Calling-session context:** a handler can learn which chat and session invoked it by declaring any of these keyword parameters (or `**kwargs` for all of them). Handlers that declare none keep the one-argument `handler(raw_args)` call, so existing plugins are unaffected:

| Keyword | Value |
|---|---|
| `session_id` | The calling session's id (the one `on_session_reset` later reports as `old_session_id`). Empty when the chat has no session yet. |
| `session_key` | The routing key of the calling chat. |
| `platform` | Where the command came from: `telegram`, `discord`, …, `local` (CLI/Desktop sessions owned by the gateway), `cli`, `tui`, `desktop`. |
| `source` | The adapter-derived `gateway.session.SessionSource` (`user_id`, `chat_id`, `chat_type`, `thread_id`, …) when the gateway dispatched the command, else `None`. |
| `side_question_token` | A lease on the calling session's live agent for [`ctx.side_question` / `ctx.fork_session`](../plugin-llm-access.md#from-a-slash-command), or `None` (no live agent yet, no consented plugin loaded). Only a handler that **names** it gets one (`**kwargs` alone does not), because issuing it captures the whole conversation. |

Every surface passes them: messaging platforms, the classic CLI, the TUI and Desktop. Sync handlers run in the gateway executor and async handlers are awaited, as before.

```python
def _handle_whoami(raw_args: str, *, session_id: str = "", platform: str = "", source=None) -> str:
    user = source.user_id if source is not None else "local user"
    return f"{user} on {platform}, session {session_id or '(none yet)'}"

def register(ctx):
    ctx.register_command("whoami", handler=_handle_whoami, description="Show the calling session")
```

`source` is transport identity, not an authorization grant: authorize from stable ids (`source.user_id`, `source.chat_id`), never from display names or the command text, and fail closed when a sensitive command gets `source=None`. Handler exceptions propagate; Hermes never retries the call with fewer arguments.

**Where handlers run:** a slash command handler runs in the gateway process that owns the session, also when the user types the command in the classic `hermes chat` CLI. The handler is not running in the user's terminal or directory, so:

- Return the text to show. `print()` writes to the gateway's stdout, and the user never sees it.
- Take the session's working directory from `agent.runtime_cwd.resolve_agent_cwd()`, not `os.getcwd()`, which is the gateway's own directory. Resolve relative paths against it.
- Read session identity with `get_session_env("HERMES_SESSION_PLATFORM")`, `get_session_env("HERMES_SESSION_CHAT_ID")` and the other `HERMES_SESSION_*` names, not `os.environ`. Import the function itself with `from gateway.session_context import get_session_env`: that name is the public seam, and `hermes plugins validate` reports `import gateway.session_context` as a private import.
- For "who asked this turn" (authorization, provenance), read `HERMES_SESSION_ACTOR_ID` / `HERMES_SESSION_ACTOR_NAME`. Both are empty when the turn has no single actor (another member's message joined it), in process and in a terminal or `execute_code` child alike, so treat empty as nobody in particular. `HERMES_SESSION_USER_ID` is the session route, and it is empty in a shared chat (Telegram observe mode), so code that rebuilds a delivery target from it stays on the shared conversation.

```python
from agent.runtime_cwd import resolve_agent_cwd
from gateway.session_context import get_session_env

def _handle_todo(raw_args: str) -> str:
    todo = resolve_agent_cwd() / "TODO.md"  # the session's folder, not the gateway's
    return todo.read_text() if todo.exists() else "No TODO.md here."

def _handle_where(raw_args: str) -> str:
    platform = get_session_env("HERMES_SESSION_PLATFORM")  # unbound: falls back to os.environ, then ""
    return f"{platform or 'local'} chat {get_session_env('HERMES_SESSION_CHAT_ID') or '(none)'}"
```

### Ask the user to pick an option

A sync slash-command handler can ask the user who ran it to pick one option with `ctx.ask_choice(question, choices)`. It blocks until the user answers and returns the picked choice's `value`, or `None`. Each surface shows it the way it shows the agent's `clarify` questions:

| Surface | What the user sees |
|---|---|
| Telegram, Discord, Slack | A card with one button per choice (plus "Other") |
| Other messaging platforms | A numbered list; the user replies with the number or the label |
| Classic CLI, Ink TUI, Desktop | The clarify picker |

A command running while the agent works (`busy_policy="dispatch"`) can ask while the agent's own `clarify` question is open. The classic CLI shows them one at a time, and each answer goes back to the one that asked it: the command's `clarify` request carries the `ask_owner` token its `slash.exec` sent, as `owner`.

A choice is a string (the label and the value) or a dict `{"value", "label", "description"}`; the description is shown after the label. A typed value or label, in any case, also picks that choice. `ask_choice` returns `None` when the user cancels, types something that is not a choice, or lets the clarify timeout (`agent.clarify_timeout`) pass. It also returns `None` when nothing can ask: a hook, a cron job, an async handler (blocking would stall the event loop that delivers the answer). The handler then falls back to its text usage:

```python
_MODES = [
    {"value": "default", "label": "Default", "description": "delegation.model / parent model"},
    {"value": "model_map", "label": "Model routes", "description": "per-task model map"},
    {"value": "profile_routes", "label": "Profiles", "description": "delegate to other profiles"},
]

def register(ctx):
    def delegation(raw_args: str) -> str:
        mode = raw_args.strip() or ctx.ask_choice("Delegation mode", _MODES)
        if mode not in {m["value"] for m in _MODES}:
            return "Usage: /delegation default|model_map|profile_routes"
        ctx.set_config("mode", mode)
        return f"Delegation mode: {mode}"

    ctx.register_command("delegation", delegation, description="Switch the delegation mode",
                         args_hint="[mode]")
```

### Ask for approval while a tool runs

`ctx.request_approval(action, reason, rule_key="")` asks the user, from inside a running tool call, to allow something the plugin only learned about during that call. It uses the approval prompt of dangerous commands (once, this session, always, deny) on every surface, and returns `True` only when a person allowed it:

```python
def run(args, **kw):
    folder = args["folder"]
    if not ctx.request_approval("terminal", f"make {folder} writable for commands", rule_key=f"write:{folder}"):
        return json.dumps({"error": f"{folder} stays read-only"})
    ...
```

- `action` and `reason` are shown to the user next to your plugin's id. Keep `reason` short: a small terminal shows only that line. `rule_key` names what a "session" or "always" answer covers, for your plugin only and apart from `pre_tool_call` rules; without one, an answer covers the same `action` with the same `reason`.
- It returns `False` without asking when nobody can answer (cron, a one-shot run, a hook outside a chat) and when approvals are off (`approvals.mode: off`, `/yolo`), whatever `approvals.cron_mode` says. An earlier "always" answer still counts. Have a way to go on without the permission.
- It blocks until the user answers, the approval timeout passes, or the call ends (the user stops the turn, Hermes gives up on the call); the last two return `False`, and a later answer changes nothing. The wait does not count against the tool's time limit.
- A sandbox may ask from `HostSandbox.prefix()` or `ShellBackend.exec_prefix()`. The wait does not count against the command's timeout, and Hermes does not start the command when the call ended meanwhile. `ScriptBackend.start()` launches its own process, so there an ended call is a plain `False`: start nothing that needed the permission.
- Call it from sync code. On an event loop it returns `False` and logs why; use `await asyncio.to_thread(ctx.request_approval, ...)` there.
- It works the same under `plugins.isolation: host`. To support older Hermes versions, check `hasattr(ctx, "request_approval")`.

To ask before a tool call starts, return `{"action": "approve"}` from a `pre_tool_call` hook instead.

### Dispatch tools from slash commands

Slash command handlers that need to orchestrate tools (spawn a subagent via `delegate_task`, edit a file with `patch`, etc.) should use `ctx.dispatch_tool()` instead of reaching into framework internals. The parent-agent context (workspace hints, spinner, model inheritance) is wired up automatically.

```python
def register(ctx):
    def _handle_deliver(raw_args: str):
        result = ctx.dispatch_tool(
            "delegate_task",
            {
                "goal": raw_args,
                "toolsets": ["terminal", "file", "web"],
            },
        )
        return result

    ctx.register_command(
        "deliver",
        handler=_handle_deliver,
        description="Delegate a goal to a subagent",
    )
```

**Signature:** `ctx.dispatch_tool(tool_name: str, args: dict, **kwargs) -> str`

| Parameter | Type | Description |
|-----------|------|-------------|
| `tool_name` | `str` | Tool name as registered in the tool registry (e.g. `"delegate_task"`, `"patch"`) |
| `args` | `dict` | Tool arguments, same shape the model would send |
| `parent_agent` | `Agent \| None` | Optional keyword override. When omitted, resolves from the current CLI agent (or degrades gracefully in gateway mode) |
| `**kwargs` | | Other keywords (for example `task_id`) are forwarded to the tool's handler; a keyword the handler does not accept is dropped |

**Runtime behavior:**

- **CLI mode:** `parent_agent` is resolved from the active CLI agent so workspace hints, spinner, and model selection inherit as expected.
- **Gateway mode:** There is no CLI agent, so tools degrade gracefully — workspace is read from the configured terminal working directory and no spinner is shown.
- **Explicit override:** If the caller passes `parent_agent=` explicitly, it is respected and not overwritten.

This is the public, stable interface for tool dispatch from plugin commands. Plugins should not reach into `ctx._cli_ref.agent` or similar private state.

### Act from inside a hook (agent + tools) [#act-from-inside-a-hook-profile--tools]

`ctx._cli_ref` is only populated in an **interactive CLI** session. It is `None` in the gateway, in non-interactive `hermes chat -q` runs, and in **kanban-spawned worker sessions** — so any plugin logic that reaches through `_cli_ref` silently no-ops in exactly those contexts. Two stable, session-agnostic APIs cover what hooks actually need:

- **`ctx.profile_name`** — the active agent name (e.g. `"default"`, or the assignee agent in a kanban worker). Derived from `HERMES_HOME`, so it works everywhere with no `_cli_ref` dependency.
- **`ctx.dispatch_tool(name, args)`** — invoke any registered tool (built-in or plugin), including the `kanban_*` tools, `delegate_task`, `terminal`, `read_file`, etc. Works from hook callbacks regardless of which process the hook fires in.

Together these let a kanban lifecycle hook observe a transition and act on the board without touching framework internals:

```python
def register(ctx):
    def on_blocked(*, task_id, reason=None, **kw):
        # Runs in the worker process; ctx._cli_ref is None here.
        ctx.dispatch_tool("kanban_comment", {
            "task_id": task_id,
            "comment": f"[{ctx.profile_name}] auto-noted block: {reason}",
        })
    ctx.register_hook("kanban_task_blocked", on_blocked)
```

For running a full `hermes <subcommand>` (e.g. `hermes kanban show`), shell out with the `terminal` tool via `ctx.dispatch_tool("terminal", {"command": "hermes kanban show ..."})` — there is no in-process slash-command bridge for headless worker sessions, and tools are the supported way to drive Hermes from a hook.

### Talk to your own frontend: plugin RPC methods and session events

A frontend that is a JSON-RPC client of the gateway (a terminal frontend attached to the shared gateway, a
custom web client on `/api/ws`) can call its own Python half, and the Python half can push an event to the
clients viewing one session:

```python
def register(ctx):
    def pane_state(params, *, session_id, **kwargs):
        # session_id is the session the call named (None for a sessionless call), already authorized.
        state = load_state(session_id)
        ctx.emit_to_session(session_id, "pane.changed", {"rows": len(state)})
        return {"rows": state}

    ctx.register_rpc("pane.state", pane_state)
```

The client calls `plugin.<plugin_id>.pane.state` with any JSON params (`session_id` names the session) and
listens for the event frame of type `plugin.<plugin_id>.pane.changed`:

```json
{"jsonrpc": "2.0", "id": 7, "method": "plugin.my-plugin.pane.state", "params": {"session_id": "local-…", "page": 2}}
```

- **Names are forced into your namespace** (`<plugin_id>` is `ctx.plugin_id`). `ctx.register_rpc(name, handler)`
  serves `plugin.<plugin_id>.<name>`, and `ctx.emit_to_session(session_id, event, payload=None)` sends
  `plugin.<plugin_id>.<event>`. `name` and `event` are bare dotted names (segments of `[A-Za-z0-9_-]`), as for
  `broadcast_plugin_event`. A plugin whose id is not `[a-z0-9_-]{1,64}` (a category plugin such as
  `image_gen/x`) cannot register one: the call raises `ValueError`.
- **The handler** is called as `handler(params, session_id=...)` off the gateway loop, in the owning
  agent's scope. It may be `async def`: it then runs on its own event loop in that worker thread, never
  on the gateway loop, the same as a plugin slash command. Accept `**kwargs`: later releases may pass more context. Its return value must be
  JSON-encodable and is the call's `result`. An exception, or a value JSON cannot encode, answers the call
  with error `4001`, reason `plugin_rpc_failed`, and the exception text in `error.data.detail`. The call
  holds that client's request lane until it returns, so keep it short: start long work in a thread and
  report through `emit_to_session`.
- **Unload removes the methods.** Once the plugin is disabled or removed, its methods answer `-32601`
  like any unknown method.
- **Session events go to that session's viewers only**, on its event stream: clients attached now, and a
  client that reconnects replays them. `session_id` may be the conversation's id or its agent's current
  id (compression gives the agent a new one), so a tool or hook can pass the `session_id` it received.
  `payload` is a JSON dict. The call returns `True` when a live viewer took the frame, `False` when no
  client is viewing or this process holds no such session. `ctx.emit_to_session` looks the session up in
  your plugin's own agent, also from a thread you started. `hermes_cli.plugin_events.emit_plugin_session_event(plugin_id, session_id, event, payload)`
  is the same call for code without `ctx`; it uses the caller's agent scope, so from your own thread on
  a gateway that serves several agents, use `ctx.emit_to_session`.
- **`plugins.isolation: host`:** handlers run in the plugin host process, and both emit calls are
  forwarded to the gateway process, looked up in the host's agent. There `emit_plugin_session_event`
  is sent as the plugin whose code made the call: it returns `False` and sends nothing when `plugin_id`
  is not that plugin's own or the code is from a load that has since unloaded (a task left running
  across a reload too), and it may do the same from a thread you
  started (the host may not know which plugin it belongs to), so use `ctx.emit_to_session` there. In-process the helper takes
  `plugin_id` as given.
- **Where it works:** on a gateway that owns sessions (its session authority, as on the shared
  `hermes gateway run` gateway that attached frontends use). A backend without one answers the method
  with `-32601`. In a process without one (`hermes chat`, cron, a
  `dashboard.turn_isolation` compute child) `emit_to_session` returns `False`.
- **Detect it first.** An owner that serves plugin methods lists `plugin-rpc-v1` in
  `runtime.describe`'s `capabilities`. With it, `-32601` means that plugin method is not loaded (the
  plugin is disabled, not installed, or has no such method). Without `plugin-rpc-v1`, clients must not
  assume plugin RPC is supported (an older owner may still serve it without listing the capability). The contract declares the namespace once as
  `plugin.{plugin_id}.{name}` (`CanonicalRpcNamespaces` in the generated TypeScript,
  `x-canonical-namespaces` in the OpenRPC document): params are an open object with an optional
  `session_id`, and the result is whatever JSON your handler returns.

### Asking your desktop half [#asking-your-desktop-half]

The reverse direction: a tool (or any code running for a session) asks the desktop half of the
same plugin to act and waits for its answer. `ctx.request_client(session_id, name, payload=None, *,
timeout=60)` sends a `plugin.request` server request to the windows viewing `session_id`, one at a
time until one answers, so the handler runs in at most one window; the desktop half answers it with `ctx.onRequest(name, handler)`
([Desktop Plugin SDK](../desktop-plugin-sdk.md#plugin-requests)).

```python
from hermes_cli.plugin_rpc import PluginClientRequestError

def canvas_tool(args, *, session_id=None, **_):
    try:
        result = ctx.request_client(session_id, "canvas.run", {"script": args["script"]}, timeout=120)
    except PluginClientRequestError as exc:
        return json.dumps({"error": str(exc), "reason": exc.reason})
    return json.dumps(result)
```

- It returns the JSON value the handler returned, or raises `PluginClientRequestError`:
  `reason == "unanswered"` when no window answered (none attached, every attached one declined or has
  the desktop half off, the window that took it moved to another agent, the turn was stopped, or
  `timeout` passed; once every viewer declined it raises
  at once) and `reason == "failed"` when the handler threw (the message is its error). There is no
  fallback value. Under `plugins.isolation: host` the same class and `reason` reach your code.
- It blocks the calling thread; call it from a tool handler or a worker thread, never from the gateway
  loop. A stop (Ctrl+C, the Stop button) ends the wait at once. `timeout` is in seconds, at most 600.
- `name` is a bare dotted name like `register_rpc`'s, `payload` any JSON value. Your plugin id is
  stamped on the request, so it reaches only your own desktop half.
- The session is looked up like `emit_to_session`'s (the conversation id or its agent's current id), on
  a gateway that owns sessions; with no window to ask (a `hermes chat` terminal declines, cron, a
  `dashboard.turn_isolation` compute child) the call raises `reason == "unanswered"` at once.
- The request is never replayed to a window that reconnects, so one call never runs the handler twice.
- The payload and the answer travel as plain JSON, `plugins.isolation: host` included: a dict whose keys
  look like the host wire's own tags (`__record__`) arrives unchanged.

**Security.** A plugin method gets the same gate as a plugin slash command on that gateway: the connection
needs the `session:control` capability, and a call that names a `session_id` must pass that session's
authorization (the right agent, the owner of a local session, a superseded conversation is read-only).
Beyond that, any client the gateway authenticated can call any plugin method with any params. Hermes does
not check callers per method (`SECURITY.md` §2.6, rule 4): treat a plugin method like a plugin tool, validate
its params, and never expose through it more than the plugin's own data and actions.

### Follow the user's self-learning cadence (`review_signals`)

After every successful turn, `post_llm_call` carries `review_signals`: the counters behind Hermes' own background memory/skill review (`skills.creation_nudge_interval`, `memory.nudge_interval`) and whether that review is due and enabled this turn. A plugin with after-turn work of its own (judging the skills a turn touched, say) can run on the same cadence the user already tuned instead of counting tool calls itself:

```python
def register(ctx):
    def on_post_llm_call(review_signals=None, **kwargs):
        if not review_signals or not review_signals["background_review_enabled"]:
            return  # cron run, subagent, or the user turned background review off
        if review_signals["skill_review_due"]:
            ...  # the same turn Hermes reviews skills on

    ctx.register_hook("post_llm_call", on_post_llm_call)
```

The hook fires before Hermes decides, and the due flags are the values that decision uses. Keys and semantics: [`post_llm_call`](../../user-guide/features/hooks.md#review_signals). To do that work the way Hermes' own review does (a background copy of the session's agent with a narrow tool list), pair the signal with [`ctx.fork_session`](../plugin-llm-access.md#forking-the-sessions-own-agent-ctxfork_session).

### Run a job when Hermes is idle (`ctx.register_idle_task`)

Experimental: the signature may change in a later release ([details](../plugin-llm-access.md#idle-tasks-ctxregister_idle_task)).

Some work has no turn to hang off: re-scoring your plugin's data once a day, suggesting a cleanup, compacting a cache. `ctx.register_idle_task` runs it on the same scheduler as the skill [curator](../../user-guide/features/curator.md), from the same places (gateway housekeeping for every served agent, CLI/TUI startup, the `hermes serve` maintenance tick):

```python
def register(ctx):
    def suggest(run):
        # run.name, run.idle_for_seconds, run.last_run_at (ISO or None), run.run_count
        candidates = ctx.state.get("candidates", [])
        if not candidates:
            return None
        result = ctx.llm.complete(
            messages=[{"role": "user", "content": f"Rank these for promotion: {candidates}"}],
            task="suggest",  # a task this plugin registered with ctx.register_auxiliary_task
        )
        ctx.state.set("ranking", result.text)
        return f"ranked {len(candidates)} skills"  # optional summary, shown by `hermes plugins idle-tasks`

    ctx.register_idle_task("suggest", suggest, interval_hours=24, min_idle_hours=2)
```

`register_idle_task(name, fn, *, interval_hours, min_idle_hours=2, first_run="defer")` returns a `PluginRegistration` (dispose it to stop polling). A task runs when:

- the host has been idle `min_idle_hours` (gateway housekeeping and CLI startup count as fully idle, `hermes serve` measures chat inactivity);
- `interval_hours` (floored to 1) have passed since its last run. The first poll records "now" and waits one interval, like the curator, so an install or update never runs the job straight away; `first_run="immediate"` runs it on the first idle poll instead;
- it is not paused (`hermes plugins idle-tasks <plugin> --pause <task>`);
- no other run of it is in flight, in this process or another one.

`fn` runs on its own thread, in the agent that registered it, and the host does not wait for it: the poll returns at once, and no second run of the task starts while one is in flight. Keep a run short and safe to repeat: when the gateway stops, a run still going records nothing and runs again later ([shutdown contract](../plugin-llm-access.md#idle-tasks-ctxregister_idle_task)). An exception is logged and recorded as `last_status: error` and never reaches the host. State lives in the plugin's data dir, `<data dir>/idle-tasks/<name>.json` (`last_run_at`, `run_count`, `paused`, `last_summary`, `last_status`, `last_error`), so each agent schedules its own copy.

No capability gates this: the scheduler only calls your own function. Anything privileged that function does goes through its own gate (model calls through the [`ctx.llm` trust gate](../plugin-llm-access.md#trust-gate), and so on).

### Send raw CDP commands to the agent's browser

A plugin that must drive the agent's browser below the browser tools can get a
CDP handle pinned to a task's live supervisor connection with
`SUPERVISOR_REGISTRY.capture(task_id)` and send commands with
`call(method, params=None, *, session_id=None, timeout=10.0)`. The handle
raises `CapturedCDPInvalid` once that connection is gone and never retargets a
newer one. Use it instead of reading or writing `CDPSupervisor` private
attributes, which the catalog rejects. It is trusted in-process transport only:
it performs no origin, consent or ownership checks for you. Full contract:
[Browser CDP Supervisor](../browser-supervisor.md#trusted-plugin-cdp-access).

### Know which cron run you are in

`ctx.current_cron_execution()` returns the scheduled run the current code executes inside, or `None` outside cron. It works from any hook that fires during the run (`pre_tool_call`, `post_tool_call`, `pre_llm_call`, ...) and from tool handlers. The value is a frozen `CronExecution`:

| Field | Meaning |
|---|---|
| `job_id`, `job_name` | The cron job. |
| `execution_id` | This run's row in the executions ledger (`hermes cron runs`). |
| `source` | Which path fired the run: `"builtin"` (the built-in scheduler), `"direct"` (a run fired outside it, e.g. `hermes cron run`), or an external scheduler's name. |
| `scheduled_instant` | The schedule occurrence this run fires. `None` for a manual or other off-schedule run, so check this field to tell a scheduled run from a manual one. |
| `started_at` | When the run started. |
| `profile` | The agent that owns the job. |

The scheduler sets it only after the run has won its execution claim, and clears it when the run ends. It is per-run, so two jobs or agents firing at the same time never see each other's value. The model cannot forge it: hook arguments come from Hermes, and tool subprocesses (terminal, `execute_code`) run in a separate interpreter. Subagents spawned with `delegate_task` get `None` because they are not the scheduled run itself.

```python
def register(ctx):
    def guard(*, tool_name, args, **kw):
        run = ctx.current_cron_execution()
        if tool_name == "deploy" and (run is None or run.scheduled_instant is None):
            return {"action": "block", "message": "deploy only runs from its scheduled cron job"}
    ctx.register_hook("pre_tool_call", guard)
```

### Read the root Hermes home's config

Some settings describe the machine rather than an agent, such as a host's public callback URL or its identity with a managed service. Keep them in the root `config.yaml` and read them with `hermes_cli.config_effective.load_root_config()`. It returns the root home's merged config (defaults included) whatever agent the caller runs in, a multiplexed `/p/<profile>/` request or a process launched with `-p <name>` included. `${VAR}` references resolve against the root's own `.env`, not the calling agent's, and external secret sources are not run. A managed worker only has its session's frozen config: a session in the root home gets that, and a worker serving a named agent raises `RootConfigUnavailable` rather than return the agent's config as the root's.

```python
from hermes_cli.config import cfg_get
from hermes_cli.config_effective import load_root_config

callback_url = cfg_get(load_root_config(), "myplugin", "callback_url", default="")
```

### Hold new work while Hermes is paused

`hermes pause` (or `/pause`) holds new work until `hermes resume`: cron, Kanban, `/loop` and new gateway turns stop starting it, and work already running is left alone. A plugin that starts agent work on its own, from a webhook, a poller or a platform event outside the normal message path, checks `agent.estop.check_paused(component, logger)` before it starts. It returns `True` while the pause is on, for the agent's own home or the root home. It logs one line to `logger` the first time `component` (a short name for your plugin's trigger) sees the pause, and logs again only after a call with that `component` has seen Hermes unpaused. Nothing is cached, so call it per event rather than once at startup.

```python
import logging

from agent.estop import check_paused

logger = logging.getLogger(__name__)

def on_comment_event(event):
    if check_paused("myplugin-comments", logger):
        return  # paused: drop it, or keep it and retry after `hermes resume`
    start_agent_turn(event)
```

### Schedule a job once and read where cron delivers it

`cron.plugin_api` is for plugin code that works with cron jobs directly, including code with no `ctx` (a dashboard route, a standalone process). Its functions call the code cron itself runs.

`ensure_named_job(name, *, prompt, schedule, repeat=None, deliver=None, enabled_toolsets=None, home=None)` returns the stored job named exactly `name` (a job dict, as `hermes cron list` stores it) and creates it when no job has that name:

- `name` must be a non-empty string with no leading or trailing whitespace; cron could not find any other name again. Anything else raises `ValueError` and nothing is created.
- Disabled jobs count. Two or more jobs with that name raise `AmbiguousJobReference` (importable from the same module) and nothing is created.
- An existing enabled job has its trigger registered with the active scheduler provider again. Its prompt and schedule are not updated.
- A new job is created and registered the way `hermes cron add` does it. When registration fails, for a new job or an existing one, the call raises `CronSchedulerRegistrationError` (importable from the same module): a `RuntimeError` whose `.job` is the saved job and `.cause` the provider's error. The job is already saved: call `ensure_named_job` again and it registers that job instead of creating a second one.
- The lookup and the create are not atomic across processes. If your plugin can call it from two places at once, serialize those calls yourself (a file lock, for example).

`ctx.cron_delivery_platforms(job_id=None)` and `delivery_platforms(job_id=None, *, home=None)` return the platforms cron would deliver the job's output to right now, as a tuple of lower-cased names in cron's order, each once. `()` means the job delivers nowhere (`local`). They answer for the job's normal delivery (`deliver`); a `failure_deliver` override, which routes failure notices, is not consulted. With `job_id=None`, they answer for the firing cron run using the settings that run started with — edits or deletions saved to the job store mid-run do not change the answer — and return `None` outside a cron run (or in a delegated child). Passing an explicit `job_id` previews the saved job currently in the store (returning `None` when no stored job has that id). Under `plugins.isolation: host`, a hook runs in the plugin host process where no cron run is bound, so hooks call `ctx.cron_delivery_platforms()` — which runs in the gateway in the calling hook's context and works in both isolation modes. Use `delivery_platforms(job_id, home=...)` when code has no `ctx` or targets another agent. They use cron's own resolver, so `all`, the `origin` fallback to a home channel and `bot-chat` follow cron's rules. They return no chat ids, thread ids or tokens. Use them to skip a notification of your own when cron already delivers the output to your platform. They do the work cron does when it delivers: for `all`, that reads the gateway config once for each platform whose home channel is not set in the environment. Call once per run and keep the answer.

`ensure_named_job` and `delivery_platforms` take `home`: an agent's Hermes home, with `~` and environment variables expanded once. `delivery_platforms` requires an explicit `job_id` whenever `home` is not `None` and raises `ValueError` otherwise. To look up the firing job's delivery, omit both arguments; the lookup stays in the firing agent. With an explicit `home`, the call runs with that agent's home, cron store, secrets (its `.env`, so its home channels too) and settings (its time zone for a schedule), and yours are restored afterwards, also when it raises. The secrets are read from that agent's own files, also when you name the agent that is already active. For an agent other than the process's own that configures an external secret source, the first call runs that source, as Hermes does when it starts work for that agent. For the process's own agent the call runs no source: it reads the agent's `.env` and the external values this process has already loaded, so a standalone process that has not loaded them does not see them. A `home` that is not an existing directory is never created: `ensure_named_job` raises `FileNotFoundError` and `delivery_platforms` returns `None`. A hosted activity cannot act for an agent, so a call that has to bind `home` raises there. `home=None` uses the active agent. `agent_scheduling_allowed` takes the same `home` but never raises for it: a `home` that is not an existing directory, or that cannot be bound (including in a hosted activity), returns `False`.

`ctx.cron_agent_scheduling_allowed()` and `agent_scheduling_allowed(*, home=None)` return `True` only when the agent sets `cron.allow_agent_scheduling: true`, the setting cron reads when it decides whether a cron run gets the `cronjob` toolset. They return `False` when the setting is unset or off, and also when the agent's config cannot be read or parsed (no last-known-good copy stands in) or its `cron` section is not a mapping. Check it before a tool or hook running inside a cron run defers a follow-up job with `ensure_named_job`, so an agent that keeps agent scheduling off cannot chain cron jobs through your plugin. They read only the target agent's own config: `home=None` reads the active agent's, an explicit `home` reads that agent's, and `ctx.cron_agent_scheduling_allowed()` reads the agent that owns your plugin, whichever agent is active in the calling thread. A `home` that is not an existing directory, or an agent with no `config.yaml`, returns `False`. Under `plugins.isolation: host`, `ctx.cron_agent_scheduling_allowed()` runs in the gateway.

```python
from cron.plugin_api import AmbiguousJobReference, ensure_named_job

def register(ctx):
    def on_post_llm_call(**kwargs):
        if "push" in (ctx.cron_delivery_platforms() or ()):
            return  # cron delivers this run's output through push already
        if ctx.current_cron_execution() is not None and not ctx.cron_agent_scheduling_allowed():
            return  # this profile does not let cron runs schedule more cron jobs
        try:
            ensure_named_job("follow-up", prompt="Check on the deploy.", schedule="in 30m")
        except AmbiguousJobReference:
            pass  # the user has two jobs with that name; leave them alone

    ctx.register_hook("post_llm_call", on_post_llm_call)
```

### Reconcile an agent's platforms in a running gateway [#reconcile-a-profiles-platforms-in-a-running-gateway]

After your plugin changes an agent's platform setup (a dashboard route that pairs or unpairs a device, for example), `hermes_cli.gateway_platform_live.reconcile_running_gateway_platforms(profile_name, home, *, timeout=15.0)` asks the running gateway that serves the agent to start, restart or stop that agent's adapters now instead of at its next restart. It is what the dashboard's messaging save and `hermes config set` call. `profile_name` is the agent's name (`"default"` for the default agent) and `home` its Hermes home, as a `str` or `Path` (`~` and environment variables are expanded and a relative path is made absolute). An agent that a multiplexing gateway serves is reconciled through that gateway, whichever agent hosts it; any other agent through its own. It returns the gateway's answer as a dict (`changed`, `started`, `restarted`, `stopped`, `pending`, `platforms` and related keys), or `None` when no gateway answered or the gateway is too old to know the request. It never raises for an absent gateway. `timeout` is the socket timeout for each operation on the control socket, not a total wall-clock cap: a gateway that answers slowly in pieces, plus the lookup of a multiplexing gateway before the request, can take longer. Call it from a worker thread in async code.

```python
from hermes_cli.gateway_platform_live import reconcile_running_gateway_platforms

def after_pairing(profile_name: str, home: str) -> bool:
    answer = reconcile_running_gateway_platforms(profile_name, home, timeout=5.0)
    return bool(answer and answer.get("changed"))
```

### Add Automation Blueprints

`ctx.register_automation_blueprint(key, *, title, description, schedule_template, prompt_template, category="general", slots=(), deliver_default="origin", skills=(), tags=())` adds a fill-in-the-blanks automation to the [Automation Blueprints catalog](../../reference/automation-blueprints-catalog.mdx). It appears next to the built-ins in `/blueprint` (CLI, TUI, messengers), the dashboard's Blueprints tab, and the Desktop Cron page, labelled with your plugin's name. The arguments are the fields of the built-in `AutomationBlueprint` (`cron/blueprint_catalog.py`); each slot is a dict of `BlueprintSlot` fields.

```python
def register(ctx):
    ctx.register_automation_blueprint(
        "standup",
        title="Team standup digest",
        description="Every weekday, summarize what changed in a repo since yesterday.",
        category="work",
        schedule_template="{minute} {hour} * * 1-5",
        prompt_template="Summarize yesterday's commits and open PRs for {repo} as a short standup digest.",
        slots=[
            {"name": "repo", "type": "text", "label": "Which repo?", "default": "acme/app"},
            {"name": "time", "type": "time", "label": "What time?", "default": "09:15"},
            {"name": "deliver", "type": "enum", "label": "Where to deliver?", "default": "origin",
             "options": ["origin", "local"], "strict": False},
        ],
        tags=["work", "daily"],
    )
```

Users then run `/blueprint teamtools:standup` (or just `/blueprint standup`) or pick it in the Desktop/dashboard form.

- **Keys are namespaced.** The catalog key is `<plugin>:<key>` (`teamtools:standup`), so a plugin can never replace a built-in or another plugin's blueprint. Pass the bare key; a key containing `:` is rejected.
- **Slots and templates.** Slot `type` is `time` (`HH:MM`), `enum`, `weekdays`, or `text`. `prompt_template` may use any slot as `{name}`. `schedule_template` may use slot names plus `{minute}`/`{hour}` (from a slot named `time`) and `{dow}` (from a `recurrence`/`day` slot, else `*`). A slot named `deliver` gets the agent's real delivery targets in the Desktop and dashboard forms.
- **Validated at registration.** An unknown placeholder, bad slot type, duplicate key, or schedule that does not parse logs a warning and skips that blueprint; the rest of your plugin still loads. When every slot has a default, Hermes fills the blueprint once at load, so a broken template fails then instead of on the user's first *Schedule it*.
- **Per agent.** Plugins load per agent, so the blueprint is listed only in agents where your plugin is enabled.
- **Jobs outlive the plugin.** Scheduling a blueprint creates an ordinary cron job with the prompt and schedule already filled in. Disabling or uninstalling the plugin removes the blueprint from the catalog but leaves those jobs running. If a job's `skills` name a skill your plugin bundles, the job skips that skill (and logs it) while the plugin is disabled.

This needs no manifest capability. It also works under plugin host isolation, because slots are plain dicts.

### Handle Slack Block Kit button clicks

Plugins that post Block Kit messages with interactive elements (buttons, overflow menus, datepickers, etc.) can register the click handlers directly with the Slack adapter — no monkey-patching of `slack_bolt.AsyncApp` required.

```python
def register(ctx):
    async def _on_approve(ack, body, action):
        # ack within 3 seconds — slack_bolt requirement.
        await ack()
        # body["channel"]["id"], body["user"]["id"], body["message"]["ts"]
        # action["action_id"], action["value"]
        sweep_id = (action.get("value") or "").split("|", 1)[-1]
        # ...do the deterministic work, then post a follow-up.

    ctx.register_slack_action_handler("inbox_sweep_approve", _on_approve)
```

**Signature:** `ctx.register_slack_action_handler(action_id, callback) -> None`

| Parameter | Type | Description |
|-----------|------|-------------|
| `action_id` | `str \| re.Pattern \| dict` | Whatever `slack_bolt.App.action()` accepts: a literal `action_id`, a compiled regex matching multiple ids, or a constraint dict like `{"action_id": "...", "block_id": "..."}` |
| `callback` | async callable | Receives `(ack, body, action)` per the slack_bolt convention |

**Runtime behavior:**

- The handler is queued at plugin-load time and wired into the adapter's `slack_bolt.AsyncApp` when the Slack platform connects.
- Each callback is wrapped: a click from a user the gateway's allowlist does not admit (the same check as the built-in approval buttons) is acked and never reaches your handler; if your handler raises, the gateway logs the error and best-effort-acks the click so Slack stops retrying.
- Standard slack_bolt rules apply — `await ack()` within 3 seconds, then do longer work.
- For multi-workspace deployments the handler fires for clicks from any connected workspace; use `body["team"]["id"]` if you need to scope behaviour.

This is the public way for plugins to participate in Slack interactivity. Older plugins may patch `SlackAdapter.connect`; prefer this API instead. For the full slack_bolt surface (events, shortcuts, commands — not just Block Kit actions), use the generic `register_platform_handler("slack", ...)` below.

### Register native platform handlers (any platform)

Plugins that need to receive platform events the core adapter doesn't route — extra update types, native button callbacks, reaction/member events, webhook routes — can register a handler factory that the platform's adapter invokes at connect time. This works on **every** gateway platform.

```python
def register(ctx):
    def _wire(native, adapter):
        # native: the platform's client/app object (see table below)
        # adapter: the platform adapter instance (treat as read-only)
        # Import platform SDKs HERE so register() works without them.
        ...

    ctx.register_platform_handler("discord", _wire)
```

**Signature:** `ctx.register_platform_handler(platform, factory) -> None`

| Parameter | Type | Description |
|-----------|------|-------------|
| `platform` | `str` | Gateway platform name, lowercase (`"telegram"`, `"discord"`, `"slack"`, `"matrix"`, ...) |
| `factory` | callable | Receives `(native, adapter)` at connect time |

**What `native` is, per platform:**

| Platform | `native` object | Typical hooks |
|----------|-----------------|---------------|
| `telegram` | PTB `Application` | `add_handler` — any update type, pattern-scoped callbacks |
| `discord` | `discord.ext.commands.Bot` | `add_listener` — reactions, member events, threads, voice |
| `slack` | `slack_bolt.AsyncApp` | `app.event()` / `app.action()` / `app.command()` |
| `matrix` | Matrix client | event callbacks |
| `teams` | Teams `App` | `on_message` / `on_card_action` decorators |
| `feishu` | lark_oapi client | API calls; event routing |
| `line`, `api_server`, `msgraph_webhook` | aiohttp `web.Application` | `router.add_get/post` — custom routes (wired before the router freezes) |
| everything else (whatsapp, signal, irc, email, sms, ntfy, wecom, weixin, bluebubbles, yuanbao, ...) | `None` | connect-time hook; work through the `adapter` handle |

**Runtime behavior:**

- Factories are queued at plugin-load time and invoked when the platform connects — for platforms where dispatch order matters (Telegram, Slack, Teams, aiohttp routers) they run **before** the core handlers register, so scoped plugin handlers take precedence and everything else falls through.
- **Always scope handlers you add to first-match dispatch tables.** On Telegram, use `CallbackQueryHandler(..., pattern=r"^myplugin:")` — an unscoped handler would swallow the core button flows (exec approvals, model picker, clarify prompts).
- Each factory is isolated: if it raises, the error is logged and the platform still connects.
- Import platform SDKs inside the factory body, not at module level — `register()` must work when the SDK isn't installed.
- One plugin can register factories for several platforms; each fires only when its platform connects.

**Telegram alias:** `ctx.register_telegram_handler(factory)` is a back-compat alias for `ctx.register_platform_handler("telegram", factory)`.

Example — Telegram, pattern-scoped inline buttons:

```python
def register(ctx):
    def _wire(application, adapter):
        from telegram.ext import CallbackQueryHandler

        async def _on_button(update, context):
            query = update.callback_query
            await query.answer()
            # ...handle "myplugin:*" callbacks

        application.add_handler(
            CallbackQueryHandler(_on_button, pattern=r"^myplugin:")
        )

    ctx.register_platform_handler("telegram", _wire)
```

Example — Discord, reaction events:

```python
def register(ctx):
    def _wire(bot, adapter):
        async def on_raw_reaction_add(payload):
            ...  # e.g. reaction-based voting / moderation

        bot.add_listener(on_raw_reaction_add, "on_raw_reaction_add")

    ctx.register_platform_handler("discord", _wire)
```

### Clean up on unload and run supervised background tasks

A plugin that opens connections, threads or files in `register()` can release them when Hermes unloads or reloads it:

```python
def register(ctx):
    client = AcmeClient()
    ctx.on_unload(client.close)

    async def _watch():
        async for event in client.events():
            ...

    task = None

    async def start_watch(args):
        nonlocal task
        if task is not None and not task.done():
            return "Already watching"
        task = ctx.spawn_task(_watch(), name="acme:watch")
        return "Watching"

    ctx.register_command("acme-watch", handler=start_watch, description="Watch Acme events")
```

- `ctx.on_unload(callback)` registers a no-argument callable that runs when the plugin is unloaded or reloaded. Callbacks run in reverse order of registration, interleaved with the teardown of the plugin's other registrations; an exception is logged and does not stop the rest of the teardown.
- `ctx.spawn_task(coro, *, name=None)` starts `coro` as an asyncio task that Hermes cancels on unload or forced reload, and returns the task. It needs a running event loop (for example a gateway hook or an async slash-command handler); called without one it raises `RuntimeError`.

### Add an `@` context reference

Users can pull content into a message with references such as `@file:` or `@url:`. A plugin adds its own prefix by subclassing `ContextReferenceProvider` from `agent.context_references` (part of the [published plugin API](public-api.md)):

```python
from agent.context_references import ContextCompletionItem, ContextReferenceProvider


class IssueReferences(ContextReferenceProvider):
    prefix = "issue"                 # users type @issue:<id>
    description = "Acme tracker issue"

    async def autocomplete(self, query: str, *, limit: int = 10) -> list[ContextCompletionItem]:
        return [ContextCompletionItem(text=str(i.id), display=i.title)
                for i in await search_issues(query, limit)]

    async def expand(self, target: str) -> str | None:
        issue = await fetch_issue(target)
        return issue.body if issue else None  # None skips the reference


def register(ctx):
    ctx.register_context_reference(IssueReferences())
```

The built-in prefixes (`diff`, `staged`, `file`, `folder`, `git`, `url`) and a prefix another plugin already holds are refused with a logged warning.

### Other `ctx` methods

These are documented with the feature they belong to:

| Method | What it does | Details |
|--------|--------------|---------|
| `ctx.register_system_prompt_section(id, content, *, position="after_memory", max_chars=...)` | Adds text (or a callable rendering it) to each new session's system prompt, frozen for the session so the prompt cache stays valid | [Cache-safe system prompt sections](../../user-guide/features/hooks.md#cache-safe-system-prompt-sections) |
| `ctx.register_approval_transport(name, present_fn)` | Adds a human approval channel that `security.approval.transport` can select | [Approval transports](../../user-guide/features/plugins.md#approval-transports) |
| `ctx.post_message(text)` / `await ctx.apost_message(text)` | Posts a live, editable message into the calling session | [Posting a live message](../../user-guide/features/plugins.md#posting-a-live-message) |
| `ctx.post_card(card, *, session_key=None, origin=None)` / `await ctx.apost_card(...)` | Posts a card into a conversation without a model turn (needs the `conversation.cards` capability) | [Posting a card](../../user-guide/features/plugins.md#posting-a-card) |
| `ctx.call_mcp(server, tool, arguments=None, timeout=30)` | Calls a tool on a configured MCP server listed in the plugin's `mcp_allowlist` | [Calling MCP servers from plugins](../../user-guide/features/plugins.md#calling-mcp-servers-from-plugins) |
| `ctx.session_cwd()` / `ctx.session_surface()` | The calling session's working directory and client or messaging platform | [Plugin code inside the gateway](../../user-guide/features/plugins.md#plugin-code-inside-the-gateway) |
| `ctx.register_tts_provider(provider)` | Adds a Python text-to-speech engine | [Python plugin providers](../../user-guide/features/tts.md#python-plugin-providers) |
| `ctx.register_transcription_provider(provider)` | Adds a Python speech-to-text engine | [Python plugin providers (STT)](../../user-guide/features/tts.md#python-plugin-providers-stt) |

### Mid-run plugin loading: what activates now vs next session

A plugin can load while the gateway (or the TUI/Desktop server) is already running: `hermes plugins
install`/`enable`, a Desktop or dashboard install, a catalog re-pin, or a tool-triggered force
re-discovery. Every one of those paths runs a **real forced rescan** (`discover_plugins(force=True)`) and
`PluginManager.on_plugin_loaded(callback)` fires from inside it with one summary per **newly** loaded plugin
(`hermes_cli/plugins_activation.py`):

```python
{"name": "late-mcp", "key": "late-mcp",
 "activated_now": {"gateway_commands": ["late"], "callbacks": ["telegram"]},
 "deferred": {"tools": ["late_tool"], "prompt": ["late.section"], "mcp_servers": ["worker"]}}
```

- **Active immediately** — gateway slash commands, gateway transform hooks / other hooks, and platform
  callbacks: the gateway runner subscribes at boot and calls every live adapter's idempotent
  `rewire_plugin_handlers()`, so a `register_platform_handler` factory (or Slack action handler) registered
  by a late plugin is wired without a restart. Re-wiring is deduped per native client by `(plugin, factory
  qualname)`; on Telegram the late handlers are hoisted ahead of core's catch-all `filters.COMMAND` /
  `CallbackQueryHandler` (PTB dispatches the first match per group), exactly as they would sit at connect.
- **Deferred** — `tools` and `prompt` sections apply from the **next session** (the running session's
  prompt/tool schema is cache-stable, same rule as `/skills install`); `mcp_servers` (the plugin's
  `mcp.json` servers, by their mcp.json names) connect on `mcp.reload` or the next session.
- **Hooks and middleware stay in force during the rescan.** Until it finishes, calls on other threads run the
  callbacks that were registered when it started, so a `pre_tool_call` guard is never missing. A callback can
  therefore still run after its plugin's `on_unload`. What Hermes gives it stays usable until the rescan
  finishes (an SDK plugin's `ctx.services` and session, a callback in the plugin host); what the plugin's own
  `on_unload` closed does not, and a `pre_tool_call` callback that raises then blocks the tool call, as it
  always does.
- There is no un-wire: disabling a plugin mid-run keeps its already-wired handlers until the gateway
  restarts, and the surfaces say so.

Install surfaces report exactly this split: `hermes plugins install/enable` prints it after nudging the running
gateway (`reload-plugins` control-socket verb), `plugins.manage install/toggle/update` returns `activation` +
`gateway_reloaded` (`restart_required` is true only when no gateway answered).

A CLI install also asks the running dashboard / Desktop backend to load the plugin for the requested
agent. This activation POST accepts the backend's existing process credential even when dashboard
login is required. That credential does not authorize other gated endpoints. Browser requests still
use dashboard login, and activation still validates the plugin name and agent home.

If the backend activation request fails, the activation result includes `backend_error` and the CLI
reports the failure separately. A successful gateway reload does not mean that the dashboard / Desktop
backend loaded the plugin. `backend_error` alone does not change `restart_required`; missing backend
dependencies still do.

:::tip
This guide covers **general plugins** (tools, hooks, slash commands, CLI commands). The sections below sketch the authoring pattern for each specialized plugin type; each links to its full guide for field reference and examples.
:::

## Specialized plugin types

Hermes has five specialized plugin types beyond the general surface. Each ships as a directory under `plugins/<category>/<name>/` (bundled) or `~/.hermes/plugins/<category>/<name>/` (user). The contract differs by category — pick the one you need, then read its full guide.

### Model provider plugins — add an LLM backend

Drop a profile into `plugins/model-providers/<name>/`:

```python
# plugins/model-providers/acme/__init__.py
from providers import register_provider
from providers.base import ProviderProfile

register_provider(ProviderProfile(
    name="acme",
    aliases=("acme-inference",),
    display_name="Acme Inference",
    env_vars=("ACME_API_KEY", "ACME_BASE_URL"),
    base_url="https://api.acme.example.com/v1",
    auth_type="api_key",
    default_aux_model="acme-small-fast",
    fallback_models=("acme-large-v3", "acme-medium-v3"),
))
```

```yaml
# plugins/model-providers/acme/plugin.yaml
name: acme-provider
kind: model-provider
version: 1.0.0
description: Acme Inference — OpenAI-compatible direct API
```

Lazy-discovered the first time anything calls `get_provider_profile()` or `list_providers()` — `auth.py`, `config.py`, `doctor.py`, `models.py`, `runtime_provider.py`, and the chat_completions transport auto-wire to it. User plugins override bundled ones by name.

**Full guide:** [Model Provider Plugins](../model-provider-plugin.md) — field reference, overridable hooks (`prepare_messages`, `build_extra_body`, `build_api_kwargs_extras`, `fetch_models`), api_mode selection, auth types, testing.

### Platform plugins — add a gateway channel

Drop an adapter into `plugins/platforms/<name>/`:

```python
# plugins/platforms/myplatform/adapter.py
from gateway.platforms.base import BasePlatformAdapter

class MyPlatformAdapter(BasePlatformAdapter):
    async def connect(self, *, is_reconnect=False): ...
    async def disconnect(self): ...
    async def send(self, chat_id, content, reply_to=None, metadata=None): ...
    async def get_chat_info(self, chat_id): ...

def check_requirements():
    from agent.secret_scope import get_secret
    return bool(get_secret("MYPLATFORM_TOKEN"))

def _env_enablement():
    from agent.secret_scope import get_secret
    tok = (get_secret("MYPLATFORM_TOKEN") or "").strip()
    if not tok:
        return None
    return {"token": tok}

def register(ctx):
    ctx.register_platform(
        name="myplatform",
        label="MyPlatform",
        adapter_factory=lambda cfg: MyPlatformAdapter(cfg),
        check_fn=check_requirements,
        required_env=["MYPLATFORM_TOKEN"],
        # Auto-populate PlatformConfig.extra from env so env-only setups
        # show up in `hermes gateway status` without SDK instantiation.
        env_enablement_fn=_env_enablement,
        # Opt in to cron delivery: `deliver=myplatform` routes to this var.
        cron_deliver_env_var="MYPLATFORM_HOME_CHANNEL",
        emoji="💬",
        platform_hint="You are chatting via MyPlatform. Keep responses concise.",
    )
```

```yaml
# plugins/platforms/myplatform/plugin.yaml
name: myplatform-platform
label: MyPlatform
kind: platform
version: 1.0.0
description: MyPlatform gateway adapter
requires_env:
  - name: MYPLATFORM_TOKEN
    description: "Bot token from the MyPlatform console"
    password: true
optional_env:
  - name: MYPLATFORM_HOME_CHANNEL
    description: "Default channel for cron delivery"
    password: false
```

**Full guide:** [Adding Platform Adapters](../adding-platform-adapters.md) — complete `BasePlatformAdapter` contract, message routing, auth gating, setup wizard integration. Look at `plugins/platforms/ntfy/` for a small working example.

### Memory provider plugins — add a cross-session knowledge backend

Drop an implementation of `MemoryProvider` into `plugins/memory/<name>/`:

```python
# plugins/memory/my-memory/__init__.py
from agent.memory_provider import MemoryProvider

class MyMemoryProvider(MemoryProvider):
    @property
    def name(self) -> str:
        return "my-memory"

    def is_available(self) -> bool:
        from agent.secret_scope import get_secret
        return bool(get_secret("MY_MEMORY_API_KEY"))

    def initialize(self, session_id: str, **kwargs) -> None:
        self._session_id = session_id

    def sync_turn(self, user_content, assistant_content, *,
                  session_id="", messages=None) -> None:
        ...

    def prefetch(self, query, *, session_id="") -> str:
        ...

    def get_tool_schemas(self) -> list[dict]:
        return []   # required @abstractmethod — see full guide

def register(ctx):
    ctx.register_memory_provider(MyMemoryProvider())
```

Memory providers are single-select — only one is active at a time, chosen via `memory.provider` in `config.yaml`.

If a provider also loads as a general plugin, general discovery owns its lifecycle hooks. The memory loader supplies hooks only as a fallback until that same plugin source loads successfully through general discovery. Repeated provider loads replace the fallback hook group; distinct callbacks within the group are preserved. This does not deduplicate hooks from different plugin sources or change provider activation.

**Full guide:** [Memory Provider Plugins](../memory-provider-plugin.md) — full `MemoryProvider` ABC, threading contract, agent isolation, CLI command registration via `cli.py`.

### Context engine plugins — replace the context compressor

```python
# plugins/context_engine/my-engine/__init__.py
from agent.context_engine import ContextEngine

class MyContextEngine(ContextEngine):
    @property
    def name(self) -> str:
        return "my-engine"

    def update_from_response(self, usage) -> None: ...
    def should_compress(self, prompt_tokens: int = None) -> bool: ...
    def compress(self, messages, current_tokens=None, focus_topic=None,
                 force=False, memory_context="") -> list: ...

def register(ctx):
    ctx.register_context_engine(MyContextEngine())
```

Context engines are single-select — chosen via `context.engine` in `config.yaml`.

**Full guide:** [Context Engine Plugins](../context-engine-plugin.md).

### Image-generation backends

Drop a provider into `plugins/image_gen/<name>/`:

```python
# plugins/image_gen/my-imggen/__init__.py
from agent.image_gen_provider import ImageGenProvider

class MyImageGenProvider(ImageGenProvider):
    @property
    def name(self) -> str:
        return "my-imggen"

    def is_available(self) -> bool: ...
    def generate(self, prompt: str, aspect_ratio="landscape", **kwargs) -> dict:
        # returns success_response(...) / error_response(...)
        ...

def register(ctx):
    ctx.register_image_gen_provider(MyImageGenProvider())
```

```yaml
# plugins/image_gen/my-imggen/plugin.yaml
name: my-imggen
kind: backend
version: 1.0.0
description: Custom image generation backend
```

**Full guide:** [Image Generation Provider Plugins](../image-gen-provider-plugin.md) — full `ImageGenProvider` ABC, `list_models()` / `get_setup_schema()` metadata, `success_response()`/`error_response()` helpers, base64 vs URL output, user overrides, pip distribution.

**Reference examples:** `plugins/image_gen/openai/` (DALL-E / GPT-Image via OpenAI SDK), `plugins/image_gen/openai-codex/`, `plugins/image_gen/xai/` (Grok image gen).

### Computer-use backend plugins

The `computer_use` tool talks to exactly one **driver** through the `ComputerUseBackend` ABC
(`tools/computer_use/backend.py`). `computer_use.backend` in `config.yaml` picks it; the default is the
built-in cua-driver, which ships as an ordinary provider at `plugins/computer_use/cua/`. Another driver
is a provider plugin in `~/.hermes/plugins/<name>/` whose `register(ctx)` calls
`ctx.register_computer_use_provider()`. The directory name is the value you put in `computer_use.backend`.
Computer-use providers are single-select, like memory providers and context engines:

```python
# ~/.hermes/plugins/my-driver/__init__.py
from tools.computer_use.backend import (
    ActionResult, CaptureResult, ComputerUseBackend, ComputerUseProvider,
)

class MyBackend(ComputerUseBackend):
    def start(self): ...                    # open the driver session
    def stop(self): ...                     # tear it down (also called at exit)
    def is_available(self): return True
    def capture(self, mode="som", app=None, pid=None, window_id=None):
        return CaptureResult(mode=mode, width=1920, height=1080, png_b64=...)
    def click(self, **kw): return ActionResult(ok=True, action="click")
    def drag(self, **kw): return ActionResult(ok=True, action="drag")
    def scroll(self, **kw): return ActionResult(ok=True, action="scroll")
    def type_text(self, text, **kw): return ActionResult(ok=True, action="type")
    def key(self, keys, **kw): return ActionResult(ok=True, action="key")
    def list_apps(self): return []
    def focus_app(self, app, raise_window=False): return ActionResult(ok=True, action="focus_app")
    def set_value(self, value, element=None):
        # A driver that can't do an action says so per call; the tool schema never changes.
        return ActionResult(ok=False, action="set_value", code="unsupported_action",
                            message="my-driver has no accessibility value setter")

class MyDriverProvider(ComputerUseProvider):
    name = "my-driver"
    display_name = "My driver"

    def create_backend(self, *, permission_mode):
        return MyBackend()                  # permission_mode: standard | bounded | unrestricted

    def is_available(self):                 # gates the tool; cheap, no network
        return True

    def doctor(self):                       # optional: `hermes computer-use doctor`
        print("my-driver: ok")
        return 0

def register(ctx):
    ctx.register_computer_use_provider(MyDriverProvider())
```

```yaml
# ~/.hermes/plugins/my-driver/plugin.yaml
name: my-driver
version: 1.0.0
description: Alternative computer-use driver   # shown in the picker
```

Select it in `hermes tools` → Computer Use (installed providers are listed under cua-driver, in the
CLI and in the Desktop toolset panel), or set it directly. No `plugins.enabled` entry is needed:

```yaml
# config.yaml
computer_use:
  backend: my-driver     # default: cua
```

Rules:

- **One provider is active at a time.** Only the selected one is imported and instantiated. Installed
  providers that aren't selected stay on disk and are only listed (from `plugin.yaml`) as options. A
  provider never activates itself.
- **Selection is per agent and read when a session starts its driver.** If the configured name
  doesn't resolve, the call fails with an error naming it and the installed providers. Hermes never
  falls back to another driver.
- **The model-facing schema is the same for every provider**, so the prompt cache survives a driver
  swap. Report gaps per action with `ActionResult(ok=False, code="unsupported_action", ...)`.
- Approval gating, the Bot Desktop lease, screenshot dedup, element caps and vision routing all run
  in the tool, above the backend. The backend only drives the screen.
- `hermes computer-use status`/`doctor`/`permissions` run cua-driver checks only when `cua` is
  selected. For any other provider they report its `is_available()` and run its `doctor()` if it has one.
- Providers return live driver sessions, so they load in-process only. Under
  `plugins.isolation: host`, a user provider is refused and the call reports that it could not be loaded.

## Non-Python extension surfaces

Hermes also accepts extensions that aren't Python plugins at all. These are shown in the [Pluggable interfaces table](../../user-guide/features/plugins.md#pluggable-interfaces--where-to-go-for-each); the sections below sketch each authoring style briefly.

### MCP servers — register external tools

Model Context Protocol (MCP) servers register their own tools into Hermes without any Python plugin. Declare them in `~/.hermes/config.yaml`:

```yaml
mcp_servers:
  filesystem:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-filesystem", "/home/user/projects"]
    timeout: 120

  linear:
    url: "https://mcp.linear.app/sse"
    auth:
      type: "oauth"
```

Hermes connects to each server at startup, lists its tools, and registers them alongside built-ins. The LLM sees them exactly like any other tool. **Full guide:** [MCP](../../user-guide/features/mcp.md).

### Gateway event hooks — fire on lifecycle events

Drop a manifest + handler into `~/.hermes/hooks/<name>/`. Unlike plugins there is no `plugins.enabled` step: the gateway imports every valid hook directory at startup, so placing the files **is** the opt-in ([trust model](../../user-guide/features/hooks.md#gateway-hook-trust)):

```yaml
# ~/.hermes/hooks/long-task-alert/HOOK.yaml
name: long-task-alert
description: Send a push notification when a long task finishes
events:
  - agent:end
```

```python
# ~/.hermes/hooks/long-task-alert/handler.py
async def handle(event_type: str, context: dict) -> None:
    if context.get("duration_seconds", 0) > 120:
        # send notification …
        pass
```

Events include `gateway:startup`, `session:start`, `session:end`, `session:reset`, `agent:start`, `agent:step`, `agent:end`, and wildcard `command:*`. Errors in hooks are caught and logged — they never block the main pipeline.

**Full guide:** [Gateway Event Hooks](../../user-guide/features/hooks.md#gateway-event-hooks).

### Shell hooks — run a shell command on tool calls

If you just want to run a script when a tool fires (notifications, audit logs, desktop alerts, auto-formatters), use shell hooks in `config.yaml` — no Python required:

```yaml
hooks:
  - event: post_tool_call
    command: "notify-send 'Tool ran: {tool_name}'"
    when:
      tools: [terminal, patch, write_file]
```

Supports all the same events as Python plugin hooks (`pre_tool_call`, `post_tool_call`, `pre_llm_call`, `post_llm_call`, `on_session_start`, `on_session_end`, `pre_gateway_dispatch`) plus structured JSON output for `pre_tool_call` blocking decisions.

**Full guide:** [Shell Hooks](../../user-guide/features/hooks.md#shell-hooks).

### Skill sources — add a custom skill registry

If you maintain a GitHub repo of skills (or want to pull from a community index beyond the built-in sources), add it as a **tap**:

```bash
hermes skills tap add myorg/skills-repo
hermes skills search my-workflow --source myorg/skills-repo
hermes skills install myorg/skills-repo/my-workflow
```

Publishing your own tap is just a GitHub repo with `skills/<skill-name>/SKILL.md` directories — no server or registry signup needed.

**Full guides:** [Skills Hub](../../user-guide/features/skills.md#skills-hub) · [Publishing a custom tap](../../user-guide/features/skills.md#publishing-a-custom-skill-tap) (repo layout, minimal example, non-default paths, trust levels).

### TTS / STT via command templates

Any CLI that reads/writes audio or text can be plugged in through `config.yaml` — no Python code:

```yaml
tts:
  provider: voxcpm
  providers:
    voxcpm:
      type: command
      command: "voxcpm --ref ~/voice.wav --text-file {input_path} --out {output_path}"
      output_format: mp3
      voice_compatible: true
```

For STT, point `HERMES_LOCAL_STT_COMMAND` at an argv-tokenized template. It runs without implicit shell interpretation; wrap it in `sh -c`, `cmd /c`, or PowerShell explicitly if the trusted local command requires shell syntax. Supported placeholders: `{input_path}`, `{output_path}`, `{format}`, `{voice}`, `{model}`, `{speed}` (TTS); `{input_path}`, `{output_dir}`, `{language}`, `{model}` (STT). Any path-interacting CLI is automatically a plugin.

**Full guides:** [TTS custom command providers](../../user-guide/features/tts.md#custom-command-providers) · [STT](../../user-guide/features/tts.md#voice-message-transcription-stt).

## Distribute via pip

For sharing plugins publicly, add an entry point to your Python package:

```toml
# pyproject.toml
[project.entry-points."hermes_agent.plugins"]
my-plugin = "my_plugin_package"
```

Entry-point discovery remains supported when the distribution is present in the
environment supplied by the installation owner (for example, a Nix derivation).
It is discovery, not permission to inject packages into a PM-selected generation.
For managed installs, distribute a directory plugin with `pyproject.toml` or
manifest Python requirements and use `hermes plugins install` / `enable` so PM
can admit it transactionally. Restart Hermes after a new environment is selected.
`hermes pm install` accepts managed tool names, not arbitrary PyPI packages.

## Distribute for NixOS

:::warning[Nix is no longer explicitly supported]
Nix/NixOS is no longer an explicitly supported install path (best-effort only) — see [Nix Setup](../../getting-started/nix-setup.md). This section is kept for users already deploying on NixOS.
:::

NixOS users can install your plugin declaratively if you provide a `pyproject.toml` with entry points:

**Entry-point plugins** (recommended for distribution):
```nix
# User's configuration.nix
services.hermes-agent.extraPythonPackages = [
  (config.services.hermes-agent.package.python.pkgs.buildPythonPackage {
    pname = "my-plugin";
    version = "1.0.0";
    src = pkgs.fetchFromGitHub {
      owner = "you";
      repo = "hermes-my-plugin";
      rev = "v1.0.0";
      hash = "sha256-...";  # nix-prefetch-url --unpack
    };
    format = "pyproject";
    build-system = [ config.services.hermes-agent.package.python.pkgs.setuptools ];
  })
];
```

**Directory plugins** (no `pyproject.toml` needed):
```nix
services.hermes-agent.extraPlugins = [
  (pkgs.fetchFromGitHub {
    owner = "you";
    repo = "hermes-my-plugin";
    rev = "v1.0.0";
    hash = "sha256-...";
  })
];
```

See the [Nix Setup guide](../../getting-started/nix-setup.md#plugins) for complete documentation including overlay usage and collision checking.

## Common mistakes

**Handler doesn't return JSON string:**
```python
# Wrong — returns a dict
def handler(args, **kwargs):
    return {"result": 42}

# Right — returns a JSON string
def handler(args, **kwargs):
    return json.dumps({"result": 42})
```

**Missing `**kwargs` in handler signature:**
```python
# Works — the dispatcher only forwards the context keywords a signature names
def handler(args):
    ...

# Better — receives every injected context field (task_id, session_id, parent_agent, ...)
def handler(args, **kwargs):
    ...
```

**Handler raises exceptions:**
```python
# Wrong — exception propagates, tool call fails
def handler(args, **kwargs):
    result = 1 / int(args["value"])  # ZeroDivisionError!
    return json.dumps({"result": result})

# Right — catch and return error JSON
def handler(args, **kwargs):
    try:
        result = 1 / int(args.get("value", 0))
        return json.dumps({"result": result})
    except Exception as e:
        return json.dumps({"error": str(e)})
```

**Schema description too vague:**
```python
# Bad — model doesn't know when to use it
"description": "Does stuff"

# Good — model knows exactly when and how
"description": "Evaluate a mathematical expression. Use for arithmetic, trig, logarithms. Supports: +, -, *, /, **, sqrt, sin, cos, log, pi, e."
```
