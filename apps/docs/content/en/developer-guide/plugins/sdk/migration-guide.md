---
title: "Migrate a plugin to hermes_sdk"
description: "Replace legacy registrations and host imports while keeping tool names, callback behavior and user settings intact."
sidebar_label: "Migration guide"
---

# Migrate a plugin to hermes_sdk

**An existing plugin does not need a rewrite to keep working.** Hermes still
loads `register(ctx)` entry points. Existing public imports, keyword callbacks,
result reducers and provider identities remain compatible. The SDK changes how
you write new Python plugins, not how users install or select existing ones.

## Decide what needs to change

| Situation | What to do |
| --- | --- |
| Existing bundled plugin or catalog repin | Grandfathered. No SDK retrofit is required. You can migrate one behavior at a time. |
| New bundled Python plugin or new Python catalog entry, GA kind | Use `hermes_sdk` at runtime. This includes tools, hooks, middleware and the [six GA provider roles](./providers-reference.md#ga). |
| New [transitional kind](./providers-reference.md#transitional) | Stay on the documented public API until concrete host adapters ship in a follow-up PR. No placeholder SDK import is needed. |
| Skills, MCP configuration or UI only | No Python SDK import is required. Follow the package or UI contract for that surface. |

The transitional kinds are `context_engine`, `secret_source`, `web_search`
(also `web`), `image_gen`, `video_gen`, `cron_providers`, `computer_use`,
`platform` and `model-provider` (role `model_provider`). The check reads
`kind` and `sdk_provider_role` in `plugin.yaml`. Use the actual role and keep
its existing loader. For example, a context engine can declare
`sdk_provider_role: context_engine` without changing `kind`.

The [public plugin API](../public-api.md) lists allowed legacy imports. It does
not exempt GA plugins. Both groups must avoid private core imports, private
SDK imports and private context attributes. Default validation can warn;
`hermes plugins validate --require-sdk .` makes these checks mandatory. This
static check cannot prove that a provider will activate or work on its first call.

**Keep one runtime owner.** `hermes-agent` ships `hermes_sdk`. Use
`requires_hermes` in `plugin.yaml`, not a plugin runtime dependency on
`nous-hermes-plugin-sdk`. Install that wheel only in separate environments for
development, type checking, offline tests or workers. The out-of-process SDK
worker and resolver are internal experiments, not a default deployment mode.
The new contribution policy does not change runtime loading.

## 1. Record the contract users depend on

Start with a working release. Save the manifest, effective tool names and
schemas, settings keys, state format and representative inputs and results.
Include at least one failure. For a hook, record whether its return is ignored,
merged, collected or selected. For a provider, record the configured name and
which loader creates the instance.

Keep ordinary Python helpers independent of the host. Replace imports of
Hermes runtime modules with public SDK types or an invocation-scoped service.
If you still require a live host object for a legacy feature, keep that feature
on the compatible path until an equivalent public interface exists.

## 2. Move a guard without changing its decision

**Before:** a legacy callback receives keyword arguments and returns a directive.

```python
def review(tool_name, args, **kwargs):
    if tool_name == "send_digest" and args.get("audience") == "all":
        return {"action": "approve", "message": "Send to everyone?", "rule_key": "digest"}
    return None


def register(ctx):
    ctx.register_hook("pre_tool_call", review)
```

**After:** one typed event comes in and the SDK converts the result back to the
same host directive. The loader still calls a function named `register`.

```python
from hermes_sdk import Plugin, current, hooks, middleware

plugin = Plugin("digest-review")


@plugin.on(hooks.pre_tool_call)
def review(event: hooks.ToolProposed) -> hooks.ToolAction | None:
    if event.tool_name == "send_digest" and event.args.get("audience") == "all":
        return hooks.RequestApproval(message="Send to everyone?", rule_key="digest")
    return None


register = plugin.register
```

The old `"approve"` spelling **requests** approval. It never grants it.
Register the new callback in the same relative order and remove the old
registration. Calling both versions would ask twice or apply a patch twice.
Keep `pre_tool_call` in `provides_hooks`.

For a gradual migration you can keep a synchronous `def register(ctx)` and call
`plugin.register(ctx)` once inside it alongside unrelated legacy registrations.
Do that **instead of** assigning `register = plugin.register`, not in addition.

## 3. Match the right replacement

| Legacy surface | SDK equivalent | Preserve |
| --- | --- | --- |
| `ctx.register_tool(...)` | `@plugin.tool` or `@plugin.tool(name="old_name")` | Parameter names, defaults, description and return format. Compare the generated schema before switching. |
| `ctx.get_config` / `ctx.set_config` | `current().settings.get` / `.set` | Plugin-relative keys and the user's existing choices. |
| `ctx.state.get` / `ctx.state.set` | `current().state.get` / `.set` | JSON shape and key names. Keep older releases able to read the data during rollout. |
| `ctx.register_hook("on_tool_start", ...)` | `@plugin.on(hooks.on_tool_start)` | Observation only. A start does not mean success. |
| `ctx.register_middleware("tool_request", ...)` | `@plugin.rewrite(middleware.tool_request)` | Replace **all** arguments with `middleware.ReplaceArgs`, not a partial patch. |
| `ctx.register_middleware("tool_execution", ...)` | `@plugin.around(middleware.tool_execution)` | Return the exact result of `call()` or an explicit `middleware.Return(value)`. Never replay the continuation. |
| Provider base import | `from hermes_sdk.providers import TTSProvider, MemoryProvider` | Keep the configured name and use a fresh instance per load. Check the [role and loader](./providers-reference.md#sdk_provider_role). |

Do not assume every `pre_` hook uses the same reducer.
[`pre_command`](./hooks-reference.md#pre_command) accepts `Allow`, `Block`,
`CommandHandled` or `CommandRewrite` on messaging gateway dispatch while
existing observer handlers returning `None` stay compatible. A
[`pre_tool_call`](./hooks-reference.md#pre_tool_call) patch is applied after
callbacks run, whereas [request middleware](./middleware-reference.md) passes
the next handler an updated payload. An empty terminal replacement is valid;
a [final reply transform](./hooks-reference.md#transform_llm_output) should
return `None` to decline.

Existing plugins that subscribe to legacy `kanban_*` / `on_stream_*` hooks or
user `~/.hermes/hooks/*/HOOK.yaml` handlers keep working after upgrading Hermes.
New plugin PRs must use active `hermes_sdk.hooks.*` selectors (such as
`hooks.on_gateway_startup` and `hooks.pre_command`) instead of `HOOK.yaml`,
`gateway.hooks`, or deprecated hook names.

## 4. Compare results before publishing

Append this check to a local copy of the migrated example or import its
`plugin` and `hooks` into a test module:

```python
from hermes_sdk.testing import TestHost

with TestHost(plugin) as host:
    for audience in ("team", "all"):
        results = host.fire_hook(
            hooks.pre_tool_call, tool_name="send_digest", args={"audience": audience}
        )
        expected = None if audience == "team" else {
            "action": "approve", "message": "Send to everyone?", "rule_key": "digest"
        }
        assert results == [expected]
```

This verifies one registered callback and its translated outcome. It does not
exercise the host's combined decision or a real approval prompt. Test those in
a development profile with the same host mode you intend to support.

## 5. Pass the new-plugin checks

1. Run `hermes plugins validate --require-sdk . --json` in your trusted plugin
   directory. Fix the first reported file and line. A test-only or type-only
   import does not satisfy the GA requirement. Replace core imports with SDK
   imports for GA kinds. For transitional kinds, keep only documented public APIs.
2. For a bundled contribution, `scripts/check_plugin_sdk_usage.py` checks new
   Python plugins against the existing plugin baseline. New catalog entries
   are checked at their pinned revision. Do not edit the baseline to admit a
   new plugin.
3. If the release requires the SDK, set `requires_hermes` in `plugin.yaml` to
   the minimum version you actually tested. Keep a compatible release available
   for older hosts. Test install, enable, invoke and disable before updating
   the [catalog pin](../catalog-submission.md).
