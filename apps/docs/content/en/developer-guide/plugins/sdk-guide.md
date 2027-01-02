---
title: Write a Python plugin
sidebar_label: Python SDK guide
description: Build a tool and a reply hook, prepare plugin.yaml, and migrate a register(ctx) plugin without moving its data.
---

# Write a Python plugin

:::caution[Move catalog plugins to the SDK before January 31, 2027]
Starting January 31, 2027, plugin catalog CI rejects Python plugins that do not use `hermes_sdk`. This covers new submissions and updates to plugins already in the catalog. Until then, CI only warns.

- **Migrate now.** Start with [Migrate a native plugin](#migrate-a-native-plugin) and finish before that date.
- **Missing something?** If the SDK lacks a seam your plugin needs, [open an issue](https://github.com/NousResearch/hermes-agent/issues/new?template=feature_request.yml) and reach out on [Discord](https://discord.gg/NousResearch) early. [Outside the current SDK](#outside-the-current-sdk) lists what to include.
:::

The Python SDK ships with Hermes Agent. Use the checkout or installation that will run your plugin. `hermes plugins manifest --help` tells you whether that version includes the author command. The [SDK reference](./sdk/index.md) describes the API in this version of Hermes Agent. The [Desktop SDK](../desktop-plugin-sdk.md) is a separate JavaScript API.

Use `hermes_sdk.API_VERSION` (`"0.1.0-beta"`) to check the Python plugin API. It is independent of the Hermes release and your plugin's version.

## Put one tool in a package

Create a directory named `reply-note`. Save this as `plugin.yaml`:

```yaml
name: reply-note
version: 1.0.0
description: Attach a short note to the next reply in this chat.
```

Save this as `__init__.py` next to it:

```python
from hermes_sdk import Plugin, ToolCall

plugin = Plugin()
notes: dict[str, str] = {}

@plugin.tool
def attach_note(ctx: ToolCall, text: str) -> str:
    """Add text to the next reply in this chat."""
    notes[ctx.session_id] = text
    return "Note queued"
```

The model supplies `text`. Hermes supplies `ctx` and rejects a model argument named `ctx`. A tool that needs no session or services can omit `ctx` entirely. Strings pass through unchanged. Return a JSON-compatible object for structured output.

Append this hook to the same file:

```python
from hermes_sdk import HookContext, ModelOutput, model

@plugin.on(model.output, hold_stream=True)
def append_note(ctx: HookContext, event: ModelOutput) -> str | None:
    note = notes.pop(event.session_id, None)
    if note:
        return f"{event.response_text} ({note})"
    return None
```

If `attach_note` receives `draft` and the assistant replies `Ready`, the user sees `Ready (draft)`. The next reply is unchanged.

`hold_stream=True` delays delivery until the transform finishes:

- If an SDK hook requests the hold, each transform sees the previous edit.
- When only legacy hooks request it, every hook sees the original reply and the first nonempty rewrite wins.
- Hermes withholds a held reply if an SDK transform declared with `hold_stream=True` fails, or if any other transform fails and no hook supplies a rewrite.

An output hook is not a delivery receipt. This example stores one note per session in memory and loses pending notes on reload.

## Prepare and check the package

Run these commands from the parent directory. Only run them on code you trust. The subprocess imports the package, including its top-level code, but does not call `@plugin.setup`. A temporary profile is not a security sandbox.

```bash
hermes plugins manifest ./reply-note
hermes plugins manifest ./reply-note --check
hermes plugins validate ./reply-note --require-sdk
```

The first command updates `provides_tools`, `provides_hooks` and `provides_middleware` from the exported `plugin`. This example publishes `attach_note` and `transform_llm_output`. Empty lists can be absent. Keep the package name, version, description, dependencies and environment declarations in YAML. Review the diff and commit the manifest with the Python changes. Neither `--check` nor validation repairs stale files.

`--require-sdk` accepts Hermes imports only from `hermes_sdk` and its [public SDK modules](./sdk/index.md). Use relative imports for your own files. The rule covers helpers, type-only imports and fallback branches. The [legacy import list](./public-api.md) still applies to ordinary `register(ctx)` validation. A standalone `dashboard/plugin_api.py` runs separately. If the SDK package imports that entry point, it must follow the same SDK rule. Shared Python helpers always count.

Install the directory using the [plugin installation guide](../../user-guide/features/plugins.md#managing-plugins). Ask Hermes to call `attach_note` with `text` set to `draft`. Test with `plugins.isolation` set to `in_process` and `host` in separate disposable profiles. A passing validator does not prove your provider can connect or your hook can deliver a message.

## Add optional capabilities

- Use `@plugin.tool(available=check)` to leave a tool out of the model's list until a local check succeeds. `check()` takes no arguments. A predicate declared as `check(services)` receives the plugin's services, so it can read `services.secrets.get(name)` or settings. Keep the login command registered. Availability is not authorization.
- Return `ToolError("message", {"reason": "quota"})` for an expected failure. The model receives `{"error": "message", "reason": "quota"}`. Any other value except a string is sent as JSON.
- For structured inputs, subclass `ToolParams` and use one instance as the tool's only model input.
  - Pydantic field aliases become public parameter names, and `ctx` is always reserved. Declare defaults on the fields; a plain `default` appears in the schema, while `default_factory` keeps it out.
  - By default, Hermes rejects unknown keys, wrong primitive types and nonfinite numbers. If an existing tool ignored extra keys, `class Inputs(ToolParams, extra="ignore")` preserves that behavior.
  - Typed tool parameters reject `bytes`, `bytearray` and `memoryview` (including nested models, dataclasses, `TypedDict` and `TypeAliasType`); pass a base64-encoded `str` instead.
  - Hermes refuses invalid arguments before the tool runs and returns `{"error": ..., "error_type": "invalid_arguments"}`, naming each field, its constraint, the received value and the field's `description`. A `field_validator` that raises `ValueError("...")` supplies its own message. An `int` input accepts a whole number written as `2.0` and passes `2`.
- Keep an existing toolset name with `@plugin.tool(toolset="warehouse")` so saved selections still work. Without it, the toolset defaults to the plugin ID. `emoji` sets a display icon. `requires_env=("PACKING_ZONE",)` lists configuration names and does not grant access to secrets.
- `plugin.include(group)` copies declarations in order. Import and include each group explicitly. Use ordinary Python objects, bound methods or closures to share dependencies. Only the root plugin can declare setup.
- In `@plugin.setup`, call `ctx.on_cleanup(client.close)` immediately after acquiring a resource (or return a cleanup function).
  - Use `ctx.services.settings`, `ctx.services.secrets.get(name)` for declared names, `ctx.services.redaction`, `ctx.services.llm`, `ctx.services.data_dir` and `ctx.services.media_dir("audio")`. Files in a media directory reach the user when a reply includes `MEDIA:<path>`.
  - A setup context has no chat. A tool or hook can read `ctx.session.cwd` and `ctx.session.surface`. `ctx.task_id` on a `ToolCall` identifies the current task within a chat (`None` when unassigned).
  - Use `services.llm.complete(messages, task="label_vision", purpose="read_label", temperature=0.25, timeout=30)` to route through a task declared with `plugin.auxiliary_task`.
- Register commands, skills and RPC methods on `plugin`:
  - `@plugin.command("voice-login")` receives `(ctx, raw_args)`.
  - `@plugin.cli_command("voice-info", arguments=(CliArgument("user"),))` receives `(ctx, args)` with only declared values. Arguments can declare `kind=float`, `choices`, a `default`, `optional=True` for a positional and `repeat=True` for an option (arriving as a tuple). Return `CliResult(text, status)` to exit with a nonzero status.
  - `plugin.skill("listen", "guide/SKILL.md")` publishes a package-relative file as `reply-note:listen`.
  - `@plugin.rpc("voice.name")` serves an RPC method as `plugin.reply-note.voice.name`.

For model calls, Hermes repairs string-encoded integers and arrays when the schema
requires those types. Strict field validation still runs. An editor that returns no
change leaves the normal tool refusal and status intact. An event must be finite JSON
data with at most 64 levels of nesting and 1,000,000 values. If Hermes cannot build one,
an argument editor, a decision hook or `middleware.tool_request` refuses the tool call,
`tool.transform_result`, `terminal.transform_output` and `model.output` replace the tool
result, command output or reply with a notice that names the plugin, `turn.before_start`
blocks the turn and `middleware.llm_request` stops the request. No later SDK transform on
the same hook runs on withheld output; a separate downstream hook (such as
`tool.transform_result` after `terminal.transform_output`) still runs on the notice. A
reply held with `hold_stream=True` follows the hold rules above instead. Gateway and
observing hooks are skipped with one warning. For synchronous hook dispatch that runs
under a timeout, the same applies when Hermes cannot deliver the event in time, and
`plugins.hook_callback_timeout` counts from the moment the plugin has its event. A
middleware replacement that is not valid event data also refuses the tool call or request.

`@plugin.tool(summary="Search the web")` sets the short registry label. Keep the full
model-facing instructions in the function docstring. Without a summary the registry
uses the full description.

`services.settings.get(key)` reads `plugins.entries.<id>.settings`, then the entry's
`config`, then the original `plugins.<id>` section. Explicit false and null values win.
Writes go only to the first location. Use `services.profile_home` to reopen legacy files
in the serving profile. New plugin files belong in `services.data_dir`.

`services.shared_data_dir` is one folder for your plugin across every profile of the install,
`<install root>/shared-plugin-data/<plugin id>`. Use it only for data that must be the same everywhere,
such as one install-wide key. Create it before writing, and lock or atomically replace files, because
several profiles can write at once. Hermes raises `PermissionError` unless the plugin is bundled or
installed from the catalog at tier verified or official and at the reviewed commit. `ModelServices` has no
shared folder.

## Work in the serving profile

Keep the `Services` object passed to your plugin. `services.profile` identifies its profile.
`services.profiles` lists names, not permissions to switch profiles. `services.process_role`
describes the parent process even when your code runs in a plugin host.

| Task | Where to start | Boundary |
| --- | --- | --- |
| Read conversation history | `services.sessions` | List, search and read messages in this profile. Deletion refuses busy sessions. |
| Keep a transcript per notification | `services.sessions.record_delivery(text, title=...)` | For a bundled plugin, or a verified or official catalog install, that registered a platform. Needs a running gateway; without one it raises and saves nothing. |
| Post progress | `ctx.session.post(text)` | Keep the receipt to edit that message in the same chat. Check `ok` before editing. |
| Ask for a choice | `ctx.ask_choice(title, choices)` in a slash command | Cancellation or an unavailable picker returns `None`. For local commands use `CliUI`. |
| Ask for approval during a tool call | `ctx.request_approval(action, reason, rule_key=...)` on the `register(ctx)` context | `True` only when a person allowed it. See [Ask for approval while a tool runs](./index.md#ask-for-approval-while-a-tool-runs). |
| Call a tool | `services.tools.call(name, args)` | The running tool's selection, approvals and interruption state still apply. |
| Call an MCP server | `services.mcp.call(server, tool, args)` | The operator must grant the server in the plugin's `mcp_allowlist`. |
| Schedule work | `services.cron.create(schedule, prompt)` | Only this plugin's jobs can be listed, edited, paused, resumed or removed. A scheduler failure can leave a saved job. Check the list before retrying. |
| Choose a backend | `services.models` and `services.backends` | Use `update_config` for a backend you registered. Do not edit the profile file. |
| Offer the user the subagent choices the model has | `services.backends.task_choices()` | The selected backend's per-task fields and values, never its settings. Empty when it offers none or is not loaded. |
| Fetch data | `services.http.request` | The host checks destinations and applies declared authentication. |
| Store plugin state | `services.state` ([`StateService`](./sdk/services.md#state-service)) | JSON key-value store separate from `data_dir` files. |

For `services.state` and `services.settings`, pass `None` or another JSON value as a `get()` default — `object()` sentinel identity is not preserved in host mode. Use `services.skills()` for installed skill folders and `services.host_settings.get(key)` for
`display.language` or `terminal.backend`. `services.secrets.set` accepts only required names
and respects administrator pins. A plugin cannot use it to write another plugin's settings.

Declare templates with `plugin.blueprint` and `BlueprintSlot` from `hermes_sdk.services`.
Use `plugin.locale_dir` for translations inside the package. `@plugin.idle_task` runs when
Hermes is idle. In setup, `ctx.spawn(coro)` ties background work to the activation. Hermes
cancels pending work on unload. Put per-activation state in setup, not in module-level code.

## Choose the right point to change a call

| Goal | Declaration | Result |
| --- | --- | --- |
| Replace a tool request before validation | `@plugin.middleware(middleware.tool_request)` | `middleware.ReplaceArgs` with the full input, or `None` |
| Change individual arguments | `@plugin.on(tool.edit_args)` | `ModifyArgs` with a partial patch |
| Observe a proposed tool call | `@plugin.on(tool.observe_call)` | No return value. Unrepresentable inputs are skipped and observer failures never veto the call. |
| Decide whether to proceed | `@plugin.on(tool.before_call)` | `ToolBlock`, `RequestApproval` or `None` after edits and validation |
| Wrap a checked tool | `@plugin.middleware(middleware.tool_execution)` | Forward once or return `middleware.Return`. A late argument change cannot reuse approval. |
| Change model input | `@plugin.middleware(middleware.llm_request)` | `middleware.ReplaceRequest` with the complete visible fields |
| Observe a model attempt | `@plugin.middleware(middleware.llm_execution)` | Return the exact `Forward` produced by `next_call()`. Live streams and clients stay in Hermes. |

Import `middleware` and `tool` from `hermes_sdk`, and decision types from `hermes_sdk.hooks`. Request handlers receive `(ctx, event)`. Execution handlers also receive `next_call`, which expires when the handler returns. Returning `None` from a decision hook means no opinion. A block wins over a request for approval. Use `plugin.approval_transport` for a human-facing presenter. The presenter receives a redacted request and returns `request.respond(choice)`; Hermes checks the request ID, digest, deadline and permitted choices.

Middleware gets the current profile's `ctx.services`, just like a tool or hook.
Event data uses detached dictionaries and lists. You can copy, edit or JSON-encode
these values. Only a returned edit changes what Hermes sends downstream.
For a non-JSON tool result, `next_call()` returns a `Forward` with `lossy=True`
and a bounded text preview in `value`. Return that same `Forward` to preserve the
original result, or use `middleware.Return` to withhold it.

In a model request, `logit_bias` token IDs are strings, and Bedrock Converse image bytes and
redacted reasoning are base64 strings. Keep or replace them as base64. Hermes decodes them
before sending, and refuses the request if a replacement is not valid base64. Without a
replacement, the original request is sent unchanged.

Legacy output transforms see the original input. Their first usable answer feeds
SDK transforms, which run in registration order. If only a legacy plugin holds
the stream, the first nonempty reply still wins across all subscribers.

A `middleware.llm_request` callback can return `middleware.BlockRequest(message="Stopped locally")`
to refuse the entire send. `event.has_private_fields` tells you that the host retained
fields outside the editable view. A replacement alone cannot remove those fields.

On local routes a plugin may replace its own `X-<id>-Client`, `-Session`, `-Turn` and
`-Request-ID` attribution through `ReplaceRequest` and `extra_headers`. Values must be
`hermes` and the corresponding current IDs. A plugin named `example-metadata` may set
`telemetry_namespace: example` in its manifest to keep its existing header names.
Headers match without regard to case. Other plugins' existing headers stay intact.

Read `event.route_locality` to distinguish `loopback`, `private` and `remote` HTTP
routes without receiving the LAN address. `None` means unknown. The classification
is a routing hint, not permission to send private data or add headers.

To adjust provider reasoning without replacing transport options, return
`middleware.ReplaceRequest(event.request, reasoning=middleware.EffortEdit("high"))`.
Hermes follows `event.effort_carrier`, or uses `reasoning_effort` if none exists.
Use `carrier="output_config"` for adaptive reasoning, or `carrier="extra_body.reasoning"`
with `enabled=True` to enable nested reasoning. `EffortEdit(None)` removes the effort
key. The provider keeps unrelated fields. A model execution wrapper receives a
bounded copy of response text, choices, tool calls, log probabilities and usage
when available. Return the original `Forward` even when its view is unavailable.

## Providers and platforms

For diagnostics, `ctx.services.has_provider("transcription", "reader")` asks the host whether the active profile has a plugin registered in that slot. The query works in a hosted CLI too. It does not check credentials or contact the service.

Import provider base classes from `hermes_sdk.providers`. Pass an instance to `plugin.provider(instance)` for speech synthesis, transcription, image or video generation, browser, terminal, web search, delegation, context engines and references. A model package declares `kind: model-provider` and publishes `ModelProvider` or `ProviderProfile` instances. Use `plugin.memory(factory)` to give each memory manager a fresh instance. Memory selection and shutdown belong to the memory manager. If a package also needs general plugin discovery, declare `kind: standalone` explicitly and enable that package.

`plugin.platform(Platform(name="relay", label="Relay", available=available, create=create))` registers a gateway transport.
The gateway calls `create(services)` for each adapter. A connected adapter whose code did not change stays up when plugins
reload, and its `services` keep working until it is disconnected. Return a `PlatformAdapter` that
sends `Outbound` messages and returns a `Receipt`. Its `connect` method receives
`dispatch` and `report_failure`. Keep them for this connection only. Await
`dispatch(Inbound(...))` for incoming messages and `report_failure(reason, retryable=True)`
if the listener stops unexpectedly. Import the records from `hermes_sdk.platform`.
Set `cards=True` only if the transport renders `ApprovalCard` and `ClarifyCard` payloads.

To receive webhooks, let Hermes open the port instead of binding one in `connect`. This also works for
every profile of a gateway that serves several:

```python
from hermes_sdk.platform import Platform, PlatformTraits, RouteResponse, WebhookSpec

class Transport:  # plus connect, disconnect, send and get_chat_info
    async def webhook(self, request):
        if not self.signature_is_valid(request.headers.get("x-signature", ""), request.body):
            return RouteResponse(401, "Invalid signature")
        await self.dispatch(self.parse(request.body))
        return RouteResponse(200, "ok")

plugin.platform(Platform(
    name="courier", label="Courier", available=available, create=create,
    binds_port=lambda settings: settings.extra.get("mode") == "webhook",
    traits=PlatformTraits(
        listen_port=("webhook_port", 8765),
        webhook=WebhookSpec(host_key="webhook_host", path_key="webhook_path", default_path="/courier/webhook"),
    ),
))
```

Hermes accepts POST requests only, limits the body size and answers 503 when `webhook` takes longer than 30
seconds. **It does not check who sent a request.** Verify the signature or token over `request.body` before
you trust anything in it, and compare secrets with `hmac.compare_digest`. Leave out `binds_port` if the
platform always uses webhooks. The user sets the host, port and path in the platform's `extra` settings;
return them from `seed` to also accept environment variables. The default profile listens on that port.
Another profile's address is `/p/<profile>/courier/webhook` on the default profile's API server or webhook
listener. Only bundled plugins and official or verified catalog plugins at the reviewed version may declare
a webhook.

On the platform's own port, `request.body` holds the bytes as they were sent. If `content-encoding` says the
body is compressed, verify the signature first, then decompress it with a size limit of your own. The shared
listener may decompress a body before Hermes can pass it on, so another profile's webhook answers 415 to any
`Content-Encoding` other than `identity`. Set the service to send uncompressed requests there.

`max_body_bytes` can be up to 16 MiB on the platform's own port or a shared webhook listener. A shared API
server refuses requests that declare more than 10,000,000 bytes, whatever `max_body_bytes` says.

A service may resend a request after a 503 or a timeout, so deduplicate by the provider's message ID. Await
`dispatch` before you answer 2xx: it hands the message to the gateway without waiting for the agent's turn. If
the connection closes after a 2xx but before `dispatch`, the message is lost and the service does not resend it.

For Telegram, pair `button_data(prefix, value)` with `@plugin.button(prefix)`.
`@plugin.http_route(method, path)` mounts under `/plugins/<id>` on the API server.
The host checks access before calling either handler. Use `services.media.save_inbound`
to store incoming files. Set `access_policy=True` for direct and group message policy,
and `streaming_voice=True` only for a transport implementing `VoiceTransport`.

A transport can give some chats fewer tools than the rest of the platform: declare
`limits_chats=True` on the `Platform` and implement `ToolsetTransport`, and Hermes asks
`toolsets_for_chat(chat_id, chat_type)` before every turn.

```python
plugin.platform(Platform(name="rooms", label="Rooms", available=..., create=Rooms, limits_chats=True))

def toolsets_for_chat(self, chat_id, chat_type):
    if chat_id in self.trusted:
        return None  # everything this platform resolved to
    return ["web"] if chat_type == "group" else []  # only web, or no tools
```

The contract:

- The answer only removes toolsets: Hermes resolves what the user configured for the platform,
  then keeps the ones you name — plugin toolsets, MCP servers and other configured toolsets are
  dropped too unless you name them. Name individual toolsets; a preset such as `hermes-cli`
  matches nothing.
- `None` keeps the platform's toolsets. An answer that raises, returns something else, or cannot
  be reached gives that turn no tools — as does a turn whose adapter is gone (a retryable fatal
  error pops it) on a platform that declared the limit: the declaration lives on the
  registration, so it survives a failed build, a re-registration, and a profile that never built
  one. If the plugin is removed or fails to reload while the gateway runs, the declaration goes
  with it, so restart the gateway.
- The declaration and the transport must agree: `toolsets_for_chat` without `limits_chats=True`,
  or the reverse, is refused when the adapter builds. Declare the methods on the class — a
  hosted transport exposes declared methods only, so an `__init__` assignment works in-process
  but is refused under host isolation.
- Hermes asks off the event loop and takes the answer synchronously, with no timeout: answer from
  memory, guard shared state, return promptly — a method that never returns blocks its turn, and
  enough of them block other chats on the shared executor — and keep the answer stable, because a
  change rebuilds the conversation's prompt. Declare the method with a plain `def`: an `async def`
  method gives the turn no tools.

The limit covers the chat's own turns, `/background`, its subagents (a child recorded with no
tools resumes with none) and the cold reviewers `/review` and `/refine` dispatch. What it does
not cover:

- A cron job uses its own toolsets — leave `cronjob` out of a limited chat.
- `gateway.proxy_url` — the remote server chooses the tools.
- The Codex app-server runtime, which builds its tool list from `disabled_toolsets` only; Codex
  brings its own shell.
- Kanban workers, which run with the CLI toolsets.
- A chat allowed the `connections` toolset can add configured MCP servers mid-turn, widening what
  the limit resolved.

For a provider that needs profile services, pass a factory to `plugin.provider`.
Hermes calls it with `Services` at activation and when a dedicated loader requests a fresh
provider. Read profile values in the provider method, not during validation. Select a declared `ComputerUseProvider`
with `computer_use.backend`; drivers require `plugins.isolation: in_process`. Drivers can report their input destination with `input_target()`.

`ExternalProcess(acp=AcpOptions(...), ...)` uses the built-in ACP client in either loader.
Use `keep_env` for declared profile values, not literal credentials. A custom client supplies
`create` for synchronous completions and `acreate` for asynchronous ones. Its model factory
can read `services.login_dir` and `services.owner_setting(key)` without opening profile files.
Use `services.plugin_setting(key, default)` for a setting each profile chooses for itself. It reads the
serving profile's `plugins.entries.<id>.settings` on every call. `owner_setting` ignores the serving profile.
Start your own CLI with `services.process_env(keep)`. It includes the standard proxy and CA variables, and a
proxy URL may contain a password, so never log it. `services.env_present(names)` reports which declared names
are set, without their values.

One Hermes process can serve several profiles. `services.serves_other_profile` tells a model
package whether a call is for a profile other than the one the process started for. A bundled,
verified or official package can then share that profile's login with
`services.owner_secret("ACME_TOKEN")`. Name the setting that turns sharing off in `plugin.yaml`:

```yaml
optional_env: [ACME_TOKEN, ACME_LOGIN_DIR]
owner_secret_opt_out: isolate_logins
config_schema:
  isolate_logins: {type: bool, default: false}
```

Hermes reads that setting from the install owner's configs, never from the served profile's, and
`owner_secret` returns `None` while it is on. `services.is_owner_path("ACME_LOGIN_DIR", folder)`
still says whether a served profile's own folder is the shared one, without revealing the shared path.

For a model profile that stores a listing, use `plugin.model_provider(factory)`.
The factory takes `ModelServices` and returns a `ModelProvider` or `ProviderProfile`.
Use `services.version` for the release in `hermes-cli/<version>`. Import `ApiEndpoint`
or `ExternalProcess` from `hermes_sdk.models`. A custom process client, including one
that manages pooled CLI logins, requires `plugins.isolation: in_process`. Read
`services.data_dir` inside each provider call so a profile switch selects the
right directory. Managed plugin state keeps its existing hashed `plugin-data/agent-plugin-<slug>-<hash>` directory (or `plugin-data/<data_namespace>` when a portable `agent-plugin-*` `data_namespace` is set), while SDK `services.data_dir` uses the dedicated `sdk_data_dir` (`plugin-data/<id>` for canonical native package IDs).
Read `services.secrets.get(name)` inside the method, not while constructing the
profile. Declare the name in `requires_env` or `optional_env`. The extraction
process does not receive credentials. Never include secret values in profile fields.

After registration, `services.settings.provider("image_gen", "paint", "model")`
reads one setting from your own provider. Supported families are `image_gen`,
`video_gen`, `tts` and `transcription`. Public keys are `model`, `api` and
`key_env`. A configured environment name still requires a manifest declaration.
`services.media.cache("image", url)` returns a local path after the host checks
redirects and download size. Use `"video"` for video. `services.media.stream_pcm`
takes a synchronous receiver. Return `True` to request another chunk.

`services.inventory()` lists registered plugins and tools for this profile.
`ctx.session.cron` identifies the current cron execution, or returns `None` outside one.
`ctx.session.viewers` lists the clients showing this session. `ctx.session.active_clients` lists every client
connected to the gateway, across profiles, to tell whether the user is active anywhere. It requires a bundled,
verified or official plugin and raises `PermissionError` for any other.
A missing or non-mapping legacy `plugins.<id>` entry allows defaults.

Use `hermes_sdk.context` for turn snapshots and compaction events, and
`hermes_sdk.memory.MemoryStore` for the history bound to a session.
A terminal provider can return `HostSandbox.open(...)` from `create_environment`
in either mode. Import it from `hermes_sdk.terminal`. A `ScriptBackend` owns live
process handles and requires `in_process`.

`BrowserPageBackend` requires `in_process` and a bundled, verified or official
plugin. Its `evaluate` method returns a `PageValue`.

## Outside the current SDK

- **Global configuration:** plugins can read and write their own settings, not arbitrary keys in `config.yaml`. The host owns model selection and rollback.
- **Environment files:** plugins can read their declared secrets and show where the user can configure them. They cannot write arbitrary `.env` entries through the SDK.
- **Vault and routing:** Browser vault fills, raw provider authorization headers, credential stores and internal tier routing belong to the host. A browser provider does not grant access to vault operations. Use `services.oauth` for a declared OAuth client. The one exception is the pooled logins of a model provider your plugin ships: see [Manage your provider's logins](#manage-your-providers-logins).

If your plugin depends on one of these, or on anything else the SDK lacks, ask for a seam now. [Open an issue](https://github.com/NousResearch/hermes-agent/issues/new?template=feature_request.yml) that names the plugin, what it needs and the legacy API it uses today, and reach out on [Discord](https://discord.gg/NousResearch) early, well before the January 31, 2027 catalog deadline.

The SDK import check does not accept internal Hermes modules as substitutes.

### Manage your provider's logins

A model provider that signs users in itself can save and manage those logins in Hermes' credential pool. Hermes keeps the storage, the rotation and the cooldowns.

```python
def build(services: ModelServices) -> ProviderProfile:
    def auth(action, args):
        if action != "add":
            return False
        grant = sign_in()  # your OAuth flow, for example hermes_sdk.models.login
        services.logins("acme-plan").add(
            grant.access_token, label=grant.email, refresh_token=grant.refresh_token,
            expires_at=grant.expires_at, subject=grant.account_id)
        return True

    return ProviderProfile(name="acme-plan", auth_type="oauth_external", auth_handler=auth)
```

- **Who can use it:** any enabled model provider plugin, however it was installed, for the provider it ships.
- **Which logins:** only those of a provider this package registered, by its exact name. Anything else raises `PermissionError`: aliases, other plugins' providers, and the names Hermes uses for its own providers. So does a name that another loaded plugin also registers, or that `providers:` in `config.yaml` gives an endpoint of its own. Pick a name nobody else uses. A leftover folder with your folder's name (`plugins/<name>` and `plugins/model-providers/<name>` load as one) blocks the calls only if it registers the same provider name or alias, or if its code is not loaded, for example because it is disabled or fails to import. Hermes cannot tell then what it registers, and the error names the folder.
- **Who saved a login:** Hermes records the plugin folder that saved each login through this handle. If another plugin later takes over the provider name, it does not see those logins, and Hermes does not run its client on them. Chats use that plugin's own logins, or ask the user to sign in. Renaming your plugin's folder has the same effect, so users then sign in again, and new chats use the new login. The earlier logins stay stored: `hermes auth list` shows them, `hermes auth remove` deletes them, and they work again once the folder has its old name. A login saved any other way, or before your plugin used this handle, names no plugin. The profile that holds it lists it; see "Inherited logins" below for the other profiles.
- **Tokens stay in the pool.** `OwnedLogin` has no token. A provider using `ExternalProcess` can call `services.external_logins(name)`, which adds `current()` and `reference(login_id)`: the CLI needs the reference to open the right account. They answer only for logins stored as a CLI reference (`add` does that), never with an OAuth token or API key saved under the same name. An OAuth provider has no such call.
- **Same account twice:** pass a stable account ID as `subject`, and `add` replaces this profile's login for that account. If your plugin saved logins in the pool before it used this handle, open it with `services.logins(name, subject_extra_keys=config.subject_extra_keys)`, the same names you give `OAuthPKCEConfig`, so `add` recognizes and replaces those too. For a CLI login, check `find_reference(reference)` first.
- **Inherited logins:** a named profile lists the logins this plugin saved in the default profile with `inherited=True`. An inherited login that names no plugin is listed only for a plugin bundled with Hermes, or installed in that profile from the catalog at tier `verified` or `official` at the reviewed pin. With any other install, the user signs in again in the default profile, and your plugin saves that login through this handle. A named profile cannot remove, sign out or reinstate an inherited login. Adding a login there saves only the new one, and the profile then uses its own logins instead. Logins of an `ExternalProcess` provider are never inherited: each profile has its own.
- **Files beside a login:** keep them in `services.login_dir`. While a named profile inherits the default profile's logins, `services.inherited_login_dir` is this package's folder there, for example to refresh with a key saved at sign-in. It is `None` in the default profile and with `auth.inherit_default_logins: false`. That folder belongs to another profile, so this one property needs a plugin bundled with Hermes, or installed from the catalog at tier `verified` or `official` at the reviewed pin. Any other install gets `PermissionError`.
- **Resting logins:** `state` is `rate_limited` until `reset_at` for any login the pool is resting. `limit_bench` is true only after a 429, so call `reinstate` early only when it is set and you know the limit has reopened.
- **Inside `refresh_credential`:** you can read logins, but `add`, `remove`, `sign_out`, `reinstate` and `record_login_dir` raise `RuntimeError` at once, with either `plugins.isolation` setting. Hermes holds the login store until it has saved the login you are refreshing. If that login is dead, raise `hermes_sdk.models.AuthError` with `relogin_required=True`, and Hermes signs it out. Make any other change outside the hook. Catch the error if you already have new tokens, and return them: a single-use refresh token is spent by then.

Call these inside a provider method, never in the factory. Each call answers for the profile being served.

### Ship a model provider with another plugin

List the direct child directory under `provides_model_providers: [route]` in the parent manifest. Give `route/plugin.yaml` its own `kind: model-provider` and declare the `ProviderProfile` in `route/__init__.py`. Hermes loads it in place. Disabling or removing the parent withdraws the profile from new lookups and removes its cached extraction. Do not copy the folder into another plugin directory. The companion's data directory, login folder and `plugins.entries.<id>.settings` belong to `<plugin folder>/route`, not to the `name` in `route/plugin.yaml`. `services.plugin_setting(key)` in the companion reads the parent plugin's settings instead, so both share one section. `services.owner_setting` still reads the companion's own section. The setting named in `owner_secret_opt_out` turns sharing off from either section.

## Add a CLI subcommand

A space in the command name starts a subcommand. `hermes notes watch --seconds 2` runs this handler. A group with no handler requires a subcommand. A group with its own handler can also declare options, which go before the subcommand.

```python
from hermes_sdk import CliArgument, CliContext, Plugin

plugin = Plugin()

@plugin.cli_command("notes watch", arguments=(CliArgument("--seconds", kind=int, default=5),))
def watch(ctx: CliContext, args):
    ctx.echo("Watching notes. Press Ctrl-C to stop.")
    while not ctx.wait(args["seconds"]):
        ctx.echo("Still watching")
    return "Stopped"
```

Call `echo` and `wait` on the handler thread. The first Ctrl-C wakes `wait` for cleanup. A second exits with status 130. A hosted handler cannot read the terminal's stdin.

## Use a declared OAuth client

Declare `oauth:` in `plugin.yaml` and list its client ID setting under `optional_env`. Keep the login command available when signed out. Use `ctx.services.oauth.sign_in("reader")` from an interactive CLI and `ctx.services.oauth.status("reader").signed_in` to check readiness. `sign_out("reader")` clears this profile's grant.

Call `ctx.services.oauth.request("reader", "GET", "https://api.example.com/me")` for a declared HTTPS host. The host adds authorization, never follows redirects, refreshes under a lock and retries a rejected grant once. A revoked grant requires a new sign-in. Catch `OAuthError` and check `reason`; do not log response bodies. Plain (non-OAuth) `services.http.request` fetches cap response bodies at `10 MiB` (raising `HttpError(..., "refused")`; signed/OAuth provider requests are not currently covered by this cap).

The default store belongs to the plugin. For a migration from a profile's flat OAuth record, `store: provider` requires the client ID in the manifest to be the plugin's own name, not a built-in provider. A record without a fingerprint requires matching client ID, issuer and API origins. If they cannot be verified, ask the user to sign in again.

## Bind speech providers to a profile

Pass a provider class or factory to `plugin.speech(Voice)`. It receives the activation’s `Services` and returns a `TTSProvider` or `TranscriptionProvider`. Use `plugin.provider(instance)` for a provider that needs no services.

## Check host policy

`ctx.services.policy` asks the host that owns this profile. `version()` returns the base release. `is_managed("tts.provider")` checks whether writing that key would affect an operator pin, even if the effective value equals the default.

Before opening a file, pass its absolute path to `services.policy.check_read(path)` or `check_write(path)`. A refusal returns a message. `None` means the host did not deny that path; required approvals still apply.

For a local browser, call `check_navigation(url)` before navigation. On refusal, stop and return the decision's `error`. Otherwise use its normalized `url`. The check covers known secret patterns, metadata endpoints and the profile's website blocklist. It does not grant permission to fetch a URL from a server or authorize the next redirect.

`cache_path(path)` translates a saved cache path for the active terminal backend. `ctx.services.redaction.redact_registered(text)` masks exact values registered for this profile. Use `ctx.services.redaction.redact(text)` for general output redaction.

## Test a plugin offline

Use `TestHost` and `FakeServices` to exercise tools, hooks and commands in memory without touching your home directory or the network (see the [testing reference](./sdk/testing.md)).

```python
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.testing import FakeServices, TestHost

plugin = Plugin()

@plugin.tool
def greet(ctx: ToolCall, name: str) -> str:
    return f"{ctx.services.settings.get('prefix', 'hi')} {name}"

with TestHost(plugin, services=FakeServices(settings={"prefix": "hello"})) as host:
    assert host.call_tool("greet", {"name": "world"}) == "hello world"
```

In async tests whose setup spawns background tasks, use `async with TestHost(...)` (or `await host.aclose()`) so task cleanup finishes before fake services are disposed.

## Migrate a native plugin

Move related callbacks together. A separate `register(ctx)` still takes precedence over the exported SDK object. Remove the legacy entry point when the SDK declarations cover the whole package.

```diff
-def register(ctx):
-    ctx.register_hook("transform_llm_output", add_suffix)
+from hermes_sdk import Plugin, model
+plugin = Plugin()

-def add_suffix(response_text, **kwargs):
-    return response_text + " (draft)"
+@plugin.on(model.output)
+def add_suffix(ctx, event):
+    return event.response_text + " (draft)"
```

With SDK subscribers, output edits feed the next transform (pass `hold_stream=True` to `@plugin.on(model.output, hold_stream=True)` when a `model.output` hook needs to rewrite the reply shown to the user). An all-native list keeps its existing reduction rules. Use `turn.end` for per-turn cleanup, including interrupted turns, and `session.close` to release a whole conversation. Test both orders when two plugins edit a reply, then check the next turn for repeated output.

Keep your plugin ID and storage layout. Regenerate the manifest locally and compare real results before and after the change. Set `requires_hermes` to a Hermes version that includes `hermes_sdk`, so older installs do not load the plugin.

Starting January 31, 2027, catalog CI rejects [catalog submissions and updates](./catalog-submission.md) for Python plugins that do not use the SDK. Until then, it only warns. This is a catalog check: installed legacy plugins still load, and removing the legacy API from Hermes follows the [deprecation policy](./index.md#deprecation-policy).
