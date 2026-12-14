---
title: "Build your first Python plugin"
description: "Create a greeting tool, add a policy hook, use plugin settings and state, and test each step without a model."
sidebar_label: "Getting started"
---

# Build your first Python plugin

Build a tool that greets a person in the user's preferred style. Reject blank
names before the call and remember which greeting style the tool used, without
saving the person's name. You'll test all three behaviors before installing
anything.

Use Python 3.11 or later. In the Hermes runtime, `hermes-agent` already ships
`hermes_sdk`. **Never add `nous-hermes-plugin-sdk` as a plugin runtime
dependency.** Set `requires_hermes` in `plugin.yaml` to the minimum host
version you have tested.

For this tutorial, use the Hermes interpreter or install the matching standalone
wheel in a fresh development environment. From the matching Hermes source tree,
run `python scripts/build_sdk_wheel.py --out-dir dist` with setuptools 70.1 or
later. In your separate environment, install the wheel from that directory:
`python -m pip install --no-index --find-links dist nous-hermes-plugin-sdk`.
Verify the installed copy outside the source tree with
`python -c "from hermes_sdk.testing import TestHost"`.

Use that wheel only for development, type checking, offline tests or a separate
worker environment. The out-of-process SDK worker and resolver are internal
experiments, not a default way to deploy plugins.

## 1. Create the manifest

In an empty working directory, run this Python snippet. It creates a `greeting`
package directory and writes its `plugin.yaml`. Stay in the parent directory
for the rest of the tutorial.

```python
from pathlib import Path

folder = Path("greeting")
folder.mkdir()
(folder / "plugin.yaml").write_text(
    """name: greeting
version: 1.0.0
description: Greet a person using the configured salutation.
provides_tools: [greet]
provides_hooks: [pre_tool_call]
config_schema:
  salutation:
    type: str
    default: Hello
    description: Word to put before the name.
""",
    encoding="utf-8",
)
```

The manifest tells Hermes what the package provides. Keep its `name` identical
to the plugin identifier in Python. `provides_tools` lists the tool name, not
its parameters; the function signature supplies those.

Placement does not change the declared name. For example, a plugin installed
under `team/demo` still uses `name: demo` and `Plugin("demo")`. The host passes
the nested registry key `team/demo` as `ctx.plugin_id` at registration.

## 2. Write a typed tool [#tool]

Create `greeting/__init__.py` with the following code:

```python
from hermes_sdk import Plugin, current, hooks, middleware

plugin = Plugin("greeting", version="1.0.0")


def format_greeting(salutation: str, name: str, excited: bool) -> str:
    ending = "!" if excited else "."
    return f"{salutation}, {name.strip()}{ending}"


@plugin.tool
def greet(name: str, excited: bool = True) -> str:
    """Greet one person by name, optionally with a quieter ending."""
    services = current()
    salutation = services.settings.get("salutation", "Hello")
    if not isinstance(salutation, str) or not salutation.strip():
        salutation = "Hello"
    message = format_greeting(salutation, name, excited)
    services.state.set("last_style", "excited" if excited else "quiet")
    return message
```

`name` is a required string. `excited` is an optional boolean with a default.
The SDK rejects missing required arguments, unknown keys and incompatible
values before the registered tool runs. Return text directly; a structured
JSON-compatible result is serialized by the adapter.

**Settings** belong to the user. Read `salutation` by its relative key, not by
a path into global configuration. **State** belongs to the plugin. Store small
JSON values there, not credentials or a copy of the conversation. The service
object from `current()` lasts only for this invocation. That is why the pure
formatting function takes ordinary arguments instead of reading settings itself.

## 3. Guard the call and expose the entry point

Append this to `greeting/__init__.py`:

```python
@plugin.on(hooks.pre_tool_call)
def require_name(event: hooks.ToolProposed) -> hooks.ToolAction | None:
    if event.tool_name != "greet":
        return None
    name = event.args.get("name")
    if isinstance(name, str) and not name.strip():
        return hooks.ToolBlock("Supply a nonblank name.")
    return None


register = plugin.register
```

The hook can see other tools, so check the tool name first. `None` means
“no decision,” not “approved.” The host combines decisions from all registered
handlers. A guard can also run on a different path from a direct Python call;
keep any invariant your function always needs inside the function itself.

**Checkpoint:** `python -c "from greeting import plugin; print(plugin.manifest_summary())"`
should show `greet` under `tools` and `pre_tool_call` under `hooks`. No host
services should run during import.

## 4. Exercise each boundary [#testing]

Save this as `check_greeting.py` beside the `greeting` directory. Run
`python check_greeting.py` from that directory's parent.

```python
from greeting import format_greeting, plugin
from hermes_sdk import hooks
from hermes_sdk.testing import TestHost

assert format_greeting("Hello", " Ada ", True) == "Hello, Ada!"

with TestHost(plugin, settings={"salutation": "Welcome"}) as host:
    schema = host.tools["greet"]["schema"]["parameters"]
    assert schema["required"] == ["name"]
    assert schema["properties"]["excited"]["default"] is True

    blocked = host.fire_hook(hooks.pre_tool_call, tool_name="greet", args={"name": " "})
    assert blocked == [{"action": "block", "message": "Supply a nonblank name."}]
    assert "last_style" not in host.state

    args = {"name": "Ada", "excited": False}
    assert host.fire_hook(hooks.pre_tool_call, tool_name="greet", args=args) == [None]
    assert host.invoke_tool("greet", args) == "Welcome, Ada."
    assert host.state.get("last_style") == "quiet"

assert not host.tools
print("Greeting checks passed")
```

Expect `Greeting checks passed`. Change `Welcome` in the fixture and run again:
the greeting assertion should fail until you update the expected text.

`TestHost` binds the actual SDK adapters to in-memory services and unloads them
when the `with` block ends. `fire_hook` returns individual results in their
legacy form, **before** host reduction. `invoke_tool` tests the tool adapter;
it does not run the full policy pipeline. That is why the test fires the guard
separately and never invokes the rejected request.

## 5. Validate the package

From the parent directory, run **`hermes plugins validate --require-sdk ./greeting`**.
Use `--json` for machine-readable checks. Validate only code you trust: the
registration probe imports your plugin and calls its entry point.

| If you see… | Check this first |
| --- | --- |
| Plugin identity mismatch | Match `Plugin("greeting")` to `name: greeting`. |
| Undeclared tool or hook | Compare `plugin.manifest_summary()` with `provides_tools` and `provides_hooks`. |
| No active invocation | Move `current()` inside a registered handler; call the pure helper directly in unit tests. |
| SDK import violation | Replace the runtime import with a public SDK symbol. See [migration](./migration-guide.md). |

Validation checks the package, not live model selection or a user's permissions.
To try the installed plugin, follow [plugin installation and enablement](../../../user-guide/features/plugins.md)
in a development profile, start a fresh session and ask Hermes to use `greet`
for Ada with `excited` set to false. With the default setting expect `Hello, Ada.`

## Next: normalize a request

To change incoming arguments for other handlers, use
[`@plugin.rewrite(middleware.tool_request)`](./middleware-reference.md#tool_request).
To run code before and after execution, use
[`@plugin.around(middleware.tool_execution)`](./middleware-reference.md#tool_execution).
Add each kind you register to `provides_middleware` and rerun validation.
