---
title: "Hermes Plugin SDK"
description: "Build Python tools, respond to lifecycle events and implement providers without importing the Hermes runtime."
sidebar_label: "Plugin SDK"
---

# Hermes Plugin SDK

Turn a typed Python function into a tool. Hermes uses the annotations for its
input schema and the docstring to tell the model when to call it.

```python
from hermes_sdk import Plugin

plugin = Plugin("word-count")


@plugin.tool
def count_words(text: str) -> int:
    """Count whitespace-separated words in a passage."""
    return len(text.split())


register = plugin.register

assert count_words("One small tool") == 3
```

The decorator leaves the function callable. Importing the module describes the
plugin; Hermes calls `register` to activate it. The same declarations work with
an in-memory test host, without a model or an account.

**[Build and test your first plugin →](./getting-started.md)**

## One runtime owner

`hermes-agent` ships `hermes_sdk`. Never add `nous-hermes-plugin-sdk` as a
plugin runtime dependency: both distributions provide the same import. Declare
the minimum compatible host with `requires_hermes` in `plugin.yaml`. Install
the standalone wheel only in a separate development, type-checking, offline-test
or worker environment.

The SDK's out-of-process worker and resolver are internal experiments, not a
default runtime deployment mode. Use the existing plugin loader. For new Python
contributions, check the [migration policy](./migration-guide.md) and the
[transitional provider kinds](./providers-reference.md#transitional).

## Choose an extension point

| I want to… | Start with | What Hermes does |
| --- | --- | --- |
| Give the model a new action | [Typed tool](./getting-started.md#tool) | Validates arguments and calls your function. |
| Count authorized tool starts | [Observer hook](./hooks-reference.md#on_tool_start) | Delivers a snapshot and ignores returns. |
| Ask before publishing a report | [Decision hook](./hooks-reference.md#pre_tool_call) | Combines decisions and applies host policy. |
| Change a reply before it is saved | [Reply transform](./hooks-reference.md#transform_llm_output) | Selects the first nonempty replacement. |
| Normalize arguments before checks | [Request middleware](./middleware-reference.md#tool_request) | Passes each replacement to the next handler. |
| Measure one execution | [Execution wrapper](./middleware-reference.md#tool_execution) | Gives you a single-use continuation. |
| Supply speech, memory or another backend | [Provider interface](./providers-reference.md) | Discovers implementations and selects one by role and configuration. |

Building a native pane? Use the [Desktop Plugin SDK](../../desktop-plugin-sdk.md).
A package containing only skills or MCP configuration does not need a Python
entry point.

## Know what runs where

**At import**, declare handlers. **Inside a callback**, call `current()` for
services such as the active plugin's settings and state. **After return**, keep
plain values, not service handles. A callback can run for a different profile
on the very next invocation.

A contract describes what a host can offer, not what a plugin has permission
to do. The [hook reference](./hooks-reference.md) distinguishes inline work
from queued observations. The [middleware reference](./middleware-reference.md)
explains which calls depend on a local continuation.

## Ship or upgrade

- [Migrate an existing plugin](./migration-guide.md) without changing its tool names or registering twice.
- [Prepare a catalog submission](../catalog-submission.md) and check the exact revision users will install.
- **Building editor tooling?** Read `hermes_cli/data/sdk_contracts.json` in the
  Hermes source distribution. Look up `hooks`, `middleware` or `providers` by
  name. Store the stable `id` (for example, `plugins.hooks.pre_tool_call`),
  not a page title. `availability` describes execution constraints, not runtime
  grants. Read each provider's `status` (`ga` or `transitional`) and check
  `transitional_kinds` for manifest spellings, including `platform`.
  `provider_types` lists supporting types that are not role keys.
