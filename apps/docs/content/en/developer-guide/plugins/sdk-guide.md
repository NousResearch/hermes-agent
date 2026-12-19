---
title: Write a Python plugin
sidebar_label: Python SDK guide
description: Build a tool and a reply hook, prepare plugin.yaml, and migrate a register(ctx) plugin without moving its data.
---

# Write a Python plugin

The Python SDK ships with Hermes Agent. `hermes-agent` is the single runtime owner of `hermes_sdk` — do **not** list `nous-hermes-plugin-sdk` in `python_dependencies`, `pip_dependencies`, or `pyproject.toml`. Use the checkout or installation that will run your plugin. `hermes plugins manifest --help` tells you whether that version includes the author command. The [SDK reference](./sdk/index.md) describes the API in this version of Agent. For migrating an existing `register(ctx)` plugin, see the [SDK migration guide](./sdk-migration.md). The [Desktop SDK](../desktop-plugin-sdk.md) is a separate JavaScript API.

In v1, SDK tool, hook, and middleware handlers are sync-only (async support is planned as a follow-up). Slash commands, `approval_transport` presenters, and `Platform` / `PlatformHandler` callbacks accept async handlers.

## Put one tool in a package

Create a directory named `reply-note`. Save this as `plugin.yaml`:

```yaml
name: reply-note
version: 1.0.0
description: Attach a short note to the next reply in this chat.
requires_hermes: ">=1.0.6" # replace with the minimum Hermes release you tested
```

Declare `requires_hermes` to match the oldest Hermes Agent release you actually tested, and keep a compatible release available if you still support older hosts without the SDK.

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

If `attach_note` receives `draft` and the assistant replies `Ready`, the user sees `Ready (draft)`. The next reply is unchanged. `hold_stream=True` delays delivery until the transform finishes. If an SDK hook requests the hold, each transform sees the previous edit. When only legacy hooks request it, every hook sees the original reply and the first nonempty rewrite wins. Hermes withholds a held reply if a holding SDK transform fails, or if a legacy transform fails and no hook supplies a rewrite. An output hook is not a delivery receipt. This example stores one note per session in memory and loses pending notes on reload.

## Prepare and check the package

Run these commands from the parent directory. Only run them on code you trust. The subprocess imports the package, including its top-level code, but does not call `@plugin.setup`. A temporary profile is not a security sandbox.

```bash
hermes plugins manifest ./reply-note
hermes plugins manifest ./reply-note --check
hermes plugins validate ./reply-note --require-sdk
```

The first command updates `provides_tools`, `provides_hooks` and `provides_middleware` from the exported `plugin`. This example publishes `attach_note` and `transform_llm_output`. Empty lists can be absent. Keep the package name, version, description, dependencies and environment declarations in YAML. Review the diff and commit the manifest with the Python changes. Neither `--check` nor validation repairs stale files.

`--require-sdk` requires the package to export `plugin = Plugin()` (without a module-level `register` binding) and to prefer `hermes_sdk` and its [public SDK modules](./sdk/index.md). Documented entries in the [public plugin API](./public-api.md) (`hermes_cli/data/plugin_api.json`) remain allowed alongside `Plugin()` as a transitional bridge where no SDK seam exists yet (except `gateway.hooks`). Use relative imports for your own files. `--require-sdk` rejects undocumented (non-`plugin_api.json`) core imports, `gateway.hooks` imports, private `hermes_sdk._*` or non-`__all__` `hermes_sdk.*` imports, `hermes_cli.plugin_sdk.*` imports, `HOOK.yaml` / `HOOK.yml` files, deprecated Kanban and stream hooks, private context/service/SDK attribute accesses (such as `ctx._manager`), and `nous-hermes-plugin-sdk` in `python_dependencies` (or `pip_dependencies` / `pyproject.toml`). The rule covers helpers, type-only imports, fallback branches, and companion `provides_model_providers` packages. A standalone `dashboard/plugin_api.py` runs separately; if the SDK package imports that entry point, it must follow the same rule. Shared Python helpers always count.

## Test offline with `TestHost`

Use [`TestHost`](./sdk/testing.md#test-host) from the parent directory of `reply-note` to exercise `Plugin()` setup, tools, hooks, and commands in memory without importing `hermes_cli` or touching your home directory:

```python
import importlib

from hermes_sdk import model
from hermes_sdk.testing import TestHost

plugin = importlib.import_module("reply-note").plugin

with TestHost(plugin, session_id="s1") as host:
    assert host.call_tool("attach_note", {"text": "draft"}) == "Note queued"
    assert host.fire_hook(
        model.output, {"session_id": "s1", "response_text": "Ready"}
    ) == ["Ready (draft)"]
```

Exiting the `with` block runs registered cleanup callbacks in reverse order, removes temporary `data_dir` / `media_dir` directories, and marks all fake services disposed (subsequent reads or writes raise `RuntimeError`). `TestHost.call_tool` returns raw Python values (including `ToolError` instances) rather than host-encoded JSON, and `FakeSecrets` returns `None` for undeclared keys unless you pass `declared=...` (the real host raises `ValueError` for undeclared names). `TestHost` tests one plugin in isolation; it does not simulate cross-plugin hook reducer ordering or `plugin_host` subprocess RPC.

Install the directory using the [plugin installation guide](./index.md). Ask Hermes to call `attach_note` with `text` set to `draft`. Test with `plugins.isolation` set to `in_process` and `host` in separate disposable profiles. A passing validator does not prove your provider can connect or your hook can deliver a message.

## Add optional capabilities

- Use `@plugin.tool(available=check)` to leave a tool out of the model's list until a local check succeeds. `check()` takes no arguments. A predicate declared as `check(services)` receives the plugin's services, so it can read `services.secrets.get(name)` or settings. Keep the login command registered. Availability is not authorization.
- Return `ToolError("message", {"reason": "quota"})` for an expected failure. The model receives `{"error": "message", "reason": "quota"}`. Any other value except a string is sent as JSON.
- For structured inputs, subclass `ToolParams` and use one instance as the tool's only model input. Pydantic field aliases become public parameter names. Declare defaults on the fields. By default, Hermes rejects unknown keys, wrong primitive types and nonfinite numbers. If an existing tool ignored extra keys, `class Inputs(ToolParams, extra="ignore")` preserves that behavior. `ctx` is always reserved. Hermes refuses invalid arguments before the tool runs and returns `{"error": ..., "error_type": "invalid_arguments"}`. The error names each field, its constraint, the received value and the field's `description`. A `field_validator` that raises `ValueError("...")` supplies its own message. Pydantic publishes a plain `default` in the schema; `default_factory` keeps it out.
- Keep an existing toolset name with `@plugin.tool(toolset="warehouse")` so saved selections still work. Without it, the toolset defaults to the plugin ID. `emoji` sets a display icon. `requires_env=("PACKING_ZONE",)` lists configuration names and does not grant access to secrets.
- `plugin.include(group)` copies declarations in order. Import and include each group explicitly. Use ordinary Python objects, bound methods or closures to share dependencies. Only the root plugin can declare setup.
- In `@plugin.setup`, call `ctx.on_cleanup(client.close)` immediately after acquiring a resource. Hermes also accepts a returned cleanup function. Use `ctx.services.settings`, `ctx.services.state` (`get` / `set` / `delete` durable plugin-owned JSON state), `ctx.services.secrets.get(name)` for declared names, `ctx.services.redaction`, `ctx.services.llm`, `ctx.services.oauth`, `ctx.services.data_dir` and `ctx.services.media_dir("audio")`. Files in a media directory reach the user when a reply includes `MEDIA:<path>`. A setup context has no chat. A tool or hook can read `ctx.session.cwd` and `ctx.session.surface`. `ctx.task_id` on a `ToolCall` identifies the current task within a chat. It is `None` when no task was assigned. Use `services.llm.complete(messages, task="label_vision", purpose="read_label", temperature=0.25, timeout=30)` to route through a task declared with `plugin.auxiliary_task`.
- `@plugin.command("voice-login")` receives `(ctx, raw_args)`. `@plugin.cli_command("voice-info", arguments=(CliArgument("user"),))` receives `(ctx, args)` with only declared values. Arguments can declare `kind=float`, `choices`, a `default`, `optional=True` for a positional and `repeat=True` for an option; repeated values arrive as a tuple. Return `CliResult(text, status)` to exit with a nonzero status. `plugin.skill("listen", "guide/SKILL.md")` publishes a package-relative file as `reply-note:listen`. RPC methods registered with `@plugin.rpc("voice.name")` are served as `plugin.reply-note.voice.name`.

For model calls, Hermes repairs string-encoded integers and arrays when the schema
requires those types. Strict field validation still runs. An optional argument editor
skips a call whose arguments cannot fit the JSON event format. A decision hook
still refuses an unrepresentable call. An editor that returns no change leaves the
normal tool refusal and status intact.

`@plugin.tool(summary="Search the web")` sets the short registry label. Keep the full
model-facing instructions in the function docstring. Without a summary the registry
uses the full description.

`services.settings.get(key)` reads `plugins.entries.<id>.settings`, then the entry's
`config`, then the original `plugins.<id>` section. Explicit false and null values win.
Writes go only to the first location. Use `services.profile_home` to reopen legacy files
in the serving profile. New plugin files belong in `services.data_dir`.

## Choose the right point to change a call

| Goal | Declaration | Result |
| --- | --- | --- |
| Replace a tool request before validation | `@plugin.middleware(middleware.tool_request)` | `middleware.ReplaceArgs` with the full input, or `None` |
| Change individual arguments | `@plugin.on(tool.edit_args)` | `ModifyArgs` with a partial patch |
| Decide whether to proceed | `@plugin.on(tool.before_call)` | `ToolBlock`, `RequestApproval` or `None` after edits and validation |
| Wrap a checked tool | `@plugin.middleware(middleware.tool_execution)` | Forward once or return `middleware.Return`. A late argument change cannot reuse approval. |
| Change model input | `@plugin.middleware(middleware.llm_request)` | `middleware.ReplaceRequest` with the complete visible fields |
| Observe a model attempt | `@plugin.middleware(middleware.llm_execution)` | Return the exact `Forward` produced by `next_call()`. Live streams and clients stay in Hermes. |

Import `middleware` and `tool` from `hermes_sdk`, and decision types from `hermes_sdk.hooks`. Request handlers receive `(ctx, event)`. Execution handlers also receive `next_call`, which expires when the handler returns. Returning `None` from a decision hook means no opinion. A block wins over a request for approval. Use `plugin.approval_transport` for a human-facing presenter. The presenter receives a redacted request and returns `request.respond(choice)`; Hermes checks the request ID, digest, deadline and permitted choices.

A `middleware.llm_request` callback can return `middleware.BlockRequest(message="Stopped locally")`
to refuse the entire send. `event.has_private_fields` tells you that the host retained
fields outside the editable view. A replacement alone cannot remove those fields.
`middleware.llm_request` and `middleware.tool_request` follow legacy fail-open semantics
on unhandled exceptions or unexpected return types (return `middleware.BlockRequest` to
refuse a model request), whereas `middleware.tool_execution` and `middleware.llm_execution`
fail closed when they raise before calling `next_call()` (and `llm_execution` failures stop
the turn immediately without retrying as a provider outage).

On local routes a plugin may replace its own `X-<id>-Client`, `-Session`, `-Turn` and
`-Request-ID` attribution through `ReplaceRequest` and `extra_headers`. Values must be
`hermes` and the corresponding current IDs. A plugin named `example-metadata` may set
`telemetry_namespace: example` in its manifest to keep its existing header names.
Headers match without regard to case. Other plugins' existing headers stay intact.

## Providers and platforms

For diagnostics, `ctx.services.has_provider("transcription", "reader")` asks the host whether the active profile has a plugin registered in that slot. The query works in a hosted CLI too. It does not check credentials or contact the service.

Import provider base classes from `hermes_sdk.providers`. Pass an instance to `plugin.provider(instance)` for speech synthesis, transcription, image or video generation, browser, terminal, web search, delegation, context engines, context references, and secret sources (`SecretSource`). When a provider class lives in a helper module outside `__init__.py`, declare `sdk_provider_role` in `plugin.yaml` (for example `sdk_provider_role: context_engine`) so discovery finds it without importing the package. A model package declares `kind: model-provider` and publishes only `ProviderProfile` instances. Use `plugin.memory(factory)` in a `kind: exclusive` package loaded via `memory.provider` to give each memory manager a fresh instance; keep general tools or hooks in a separate package. Memory selection and shutdown belong to the memory manager. Note that `hermes_sdk.providers` currently uses host-owned lazy PEP 562 re-exports from `agent.*` and `providers.base`; ownership inversion into pure SDK-owned ABCs is planned as a follow-up.

`plugin.platform(Platform(...))` registers an outbound-text-only transport. The gateway owns the adapter and configuration. `@plugin.platform_handler("discord.dm")` observes authorized human DMs. `@plugin.platform_handler("msgraph_webhook")` accepts verified Graph changes; finish durable acceptance before returning. `DirectMessage`, `GraphNotification`, and `PlatformHandler` are **experimental** (subject to replacement by generic ingress in a follow-up and outside the SDK no-removal ratchet). No native client crosses into the isolated host. A dashboard backend or Desktop component keeps its own entry point.

For a model profile that stores a listing, use `plugin.model_provider(factory)`.
The factory takes `ModelServices` and returns a `ProviderProfile`. Read
`services.data_dir` inside each provider call so a profile switch selects the
right directory. Native plugins keep existing `plugin-data/<id>` directories.

After registration, `services.settings.provider("image_gen", "paint", "model")`
reads one setting from your own provider. Supported families are `image_gen`,
`video_gen`, `tts` and `transcription`. Public keys are `model`, `api` and
`key_env`. A configured environment name still requires a manifest declaration.
`services.policy.download_image(url)` returns a local cache path after the host
checks each redirect and enforces its download size limit.

## Outside the v1 SDK

- **Global configuration:** plugins can read and write their own settings, not arbitrary keys in `config.yaml`. The host owns model selection and rollback.
- **Environment files:** plugins can read their declared secrets and show where the user can configure them. They cannot write arbitrary `.env` entries through the SDK.
- **Vault and routing:** `BrowserPageBackend`, browser vault fills, raw provider authorization headers, credential stores and internal tier routing belong to the host. A browser provider does not grant access to vault operations. Use `services.oauth` for a declared OAuth client.

Keep integrations that require these operations on their existing native contract. The SDK import check does not accept internal Hermes modules as substitutes.

### Ship a model provider with another plugin

List the direct child directory under `provides_model_providers: [route]` in the parent manifest. Give `route/plugin.yaml` its own `kind: model-provider` and declare the `ProviderProfile` in `route/__init__.py`. Hermes loads it in place. Disabling or removing the parent withdraws the profile from new lookups and removes its cached extraction. Do not copy the folder into another plugin directory.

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

Call `ctx.services.oauth.request("reader", "GET", "https://api.example.com/me")` for a declared HTTPS host. The host adds authorization, never follows redirects, refreshes under a lock and retries a rejected grant once. A revoked grant requires a new sign-in. Catch `OAuthError` and check `reason`; do not log response bodies.

The default store belongs to the plugin. For a migration from a profile's flat OAuth record, `store: provider` requires the client ID in the manifest to be the plugin's own name, not a built-in provider. A record without a fingerprint requires matching client ID, issuer and API origins. If they cannot be verified, ask the user to sign in again.

## Bind speech providers to a profile

Pass a provider class or factory to `plugin.speech(Voice)`. It receives the activation’s `Services` and returns a `TTSProvider` or `TranscriptionProvider`. Use `plugin.provider(instance)` for a provider that needs no services.

Before opening a file, pass its absolute path to `services.policy.check_read(path)` or `check_write(path)`. A refusal returns a message. `None` means the host did not deny that path; required approvals still apply.

## Check host policy

`ctx.services.policy` asks the host that owns this profile. `version()` returns the base release. `is_managed("tts.provider")` checks whether writing that key would affect an operator pin, even if the effective value equals the default.

For a local browser, call `check_navigation(url)` before navigation. On refusal, stop and return the decision's `error`. Otherwise use its normalized `url`. The check covers known secret patterns, metadata endpoints and the profile's website blocklist. It does not grant permission to fetch a URL from a server or authorize the next redirect.

`cache_path(path)` translates a saved cache path for the active terminal backend. `ctx.services.redaction.redact_registered(text)` masks exact values registered for this profile. Use `ctx.services.redaction.redact(text)` for general output redaction.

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

With SDK subscribers, output edits feed the next transform. An all-native list keeps its existing reduction rules. Use `turn.end` for per-turn cleanup, including interrupted turns, and `session.close` to release a whole conversation. Test both orders when two plugins edit a reply, then check the next turn for repeated output.

Keep your plugin ID and storage layout. Regenerate the manifest locally, test with `TestHost`, and compare real results before and after the change. New applicable Python [catalog submissions](./catalog-submission.md) and new bundled Python plugins must export `Plugin()` and pass `hermes plugins validate --require-sdk .`. Documented entries in `plugin_api.json` remain allowed as a transitional bridge alongside `Plugin()` where no SDK seam exists yet (except `gateway.hooks`), while non-`plugin_api.json` core imports, `HOOK.yaml` / `HOOK.yml`, deprecated Kanban and stream hooks, private context/SDK attribute accesses, and `nous-hermes-plugin-sdk` in `python_dependencies` are rejected. Existing installations — including legacy `register(ctx)` plugins and `HOOK.yaml` handlers — continue loading unchanged. No removal is scheduled. The [deprecation policy](./index.md#deprecation-policy) requires migration guidance and coverage through at least two subsequent minor releases. Allow at least one full calendar month after notice as well. See the full [SDK migration guide](./sdk-migration.md) for step-by-step mappings and a worked guard example.
