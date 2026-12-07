---
sidebar_label: "Plugin SDK"
title: "Plugin SDK"
description: "Write a Hermes plugin against one import path, hermes_sdk, that stays put while core moves"
---

# Plugin SDK

`hermes_sdk` is the one package a plugin imports from Hermes. You declare tools, hooks, slash commands and
providers on a `Plugin` object with decorators; Hermes applies them when it loads the plugin. Core modules
can move or split behind the SDK without breaking your plugin, because you never import them.

:::caution Draft
The SDK is new. Names in `hermes_sdk.experimental` may change in any release; everything else follows the
[deprecation policy](./index.md#deprecation-policy).
:::

## A plugin in one file

```python
# ~/.hermes/plugins/unit-converter/__init__.py
from typing import Literal

import hermes_sdk as hermes

plugin = hermes.Plugin("unit-converter")

_TO_METRES = {"m": 1.0, "km": 1000.0, "ft": 0.3048}


@plugin.tool(toolset="units")
def convert_length(value: float, from_unit: Literal["m", "km", "ft"], to_unit: Literal["m", "km", "ft"] = "m") -> dict:
    """Convert a length between metres, kilometres and feet.

    Args:
        value: The length to convert.
        from_unit: The unit of ``value``.
        to_unit: The unit to return.
    """
    if value < 0:
        raise hermes.ToolError("a length cannot be negative")
    return {"value": value * _TO_METRES[from_unit] / _TO_METRES[to_unit], "unit": to_unit}


register = plugin.register
```

```yaml
# ~/.hermes/plugins/unit-converter/plugin.yaml
name: unit-converter
version: "0.1.0"
description: Convert lengths
provides_tools: [convert_length]
```

`hermes plugins enable unit-converter`, start a session, and the model sees `convert_length` with this schema,
built from the signature and the docstring:

```json
{
  "name": "convert_length",
  "description": "Convert a length between metres, kilometres and feet.",
  "parameters": {
    "type": "object",
    "properties": {
      "value": {"type": "number", "description": "The length to convert."},
      "from_unit": {"type": "string", "enum": ["m", "km", "ft"], "description": "The unit of ``value``."},
      "to_unit": {"type": "string", "enum": ["m", "km", "ft"], "description": "The unit to return.", "default": "m"}
    },
    "required": ["value", "from_unit"]
  }
}
```

## Tools

`@plugin.tool` reads the function:

| From the function | Becomes |
|---|---|
| name | the tool name (override with `name=`) |
| docstring, first paragraph | the description the model reads to decide when to call it |
| `Args:` section | each parameter's description |
| `str`, `int`, `float`, `bool`, `list[T]`, `dict`, `Literal[...]`, an `Enum`, `T \| None` | the parameter's JSON type |
| a parameter without a default | a required parameter |
| `async def` | an async tool |

A parameter without a type hint, or with a type that has no JSON equivalent, raises `TypeError` when the
plugin loads, so you see it in `hermes plugins list` instead of the model getting a vague schema.

Return a `str` to send it as is, or anything JSON can encode. Raise `hermes.ToolError("...")` to hand the
model an error result. A call missing a required argument is refused before your function runs.

Options: `toolset=` (default: the plugin name), `requires_env=["API_KEY"]` hides the tool while a secret is
unset, `check=fn` hides it while `fn()` is false, `platforms=("telegram",)` limits where the toolset is on
by default, `emoji=`.

## Hooks and slash commands

```python
@plugin.hook("post_tool_call")
def log_call(tool_name: str, duration_ms: int) -> None:
    ...

@plugin.command("units", description="List known units")
def list_units(raw_args: str) -> str:
    return ", ".join(_TO_METRES)
```

The hook name is a `hermes.HookName` literal, so your editor completes it and a type checker rejects a typo.
A hook gets only the event fields it declares; add `**kwargs` for all of them. The plugin guide's
[hook reference](./index.md#hook-reference) lists what each event passes and what a return value does.

## Providers

Subclass a base from `hermes_sdk.providers` and hand an instance to `plugin.provide`:

```python
from hermes_sdk.providers import WebSearchProvider

class MySearch(WebSearchProvider):
    ...

plugin.provide(MySearch())
```

The SDK registers it by its base class: memory, context engine, context references, web search, image and
video generation, TTS, transcription, browser, terminal environment, delegation and secret sources. Model
providers are profiles: `hermes_sdk.providers.register_model_provider(ProviderProfile(...))` at import.
Messaging adapters build on `hermes_sdk.platforms`.

## Files, secrets and config

| Need | Call |
|---|---|
| a directory that survives updates | `plugin.data_dir()` |
| a SQLite database there | `plugin.db()` |
| this plugin's settings | `plugin.setting("key")` |
| a credential | `hermes.secrets.get("NAME")`, or `hermes.secrets.require("NAME")` to fail with a message naming it |
| a core config value | `hermes.config.get("tts.provider")` |
| the profile's home | `hermes.paths.home()` |

Each call resolves the active profile when it runs. One process can serve several profiles, so never cache
these or read credentials from `os.environ`.

## Anything else: `on_load`

For a `ctx` method the SDK does not wrap yet, take the full context at load:

```python
@plugin.on_load
def wire(ctx):
    ctx.register_system_prompt_section("units", "Lengths are in metres unless the user says otherwise.")
```

`plugin.context` returns the same object from inside a tool or hook.

## Stable and experimental

Everything under `hermes_sdk` except `hermes_sdk.experimental` is stable: a name is removed only after a
deprecation warning for two minor releases. `hermes_sdk.experimental` holds surfaces that still change
shape: `PluginLlm`, credentialed provider requests, event broadcast, redaction and scoped threads.

`hermes plugins validate` accepts every `hermes_sdk` import and warns on imports from core modules. The
generated [SDK reference](./sdk-reference.md) lists every name.
