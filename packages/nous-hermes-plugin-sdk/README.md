# Hermes Plugin SDK

Write and test a plugin on Python 3.11+ without installing Hermes. The import name
is `hermes_sdk`; the distribution has no runtime dependencies.

**Use one SDK per interpreter.** `hermes-agent` ships `hermes_sdk` at runtime.
For a plugin targeting Hermes, declare the compatible host versions with
`requires_hermes` in `plugin.yaml`. Do not add `nous-hermes-plugin-sdk` as a
runtime dependency or install it alongside `hermes-agent`: both provide the
same import. Use the standalone wheel in a separate environment for development,
type checking, offline tests, or an isolated experimental worker.

```python
from hermes_sdk import Plugin, current

plugin = Plugin("greetings", version="1.0.0")

@plugin.tool
def greet(name: str, loud: bool = False) -> str:
    """Greet a person by name."""
    text = f"{current().setting('prefix', 'Hello')}, {name}!"
    return text.upper() if loud else text

register = plugin.register
```

Use the `name` from `plugin.yaml` for `Plugin(name)` and list capabilities in
that manifest. A plugin named `demo` installed as `team/demo` keeps `team/demo`
as its settings and state namespace. Importing the module only records declarations.
The host calls `register(ctx)` on each load. Existing hand-written `register(ctx)`
plugins need no changes. Inspect `plugin.manifest_summary()` without running any callback.

## Test offline

```python
from hermes_sdk.testing import TestHost

with TestHost(plugin, settings={"prefix": "Hi"}) as host:
    assert host.invoke_tool("greet", {"name": "Ada"}) == "Hi, Ada!"
```

`TestHost` also accepts initial `state`, supports `fire_hook(token, **payload)`
(returning lowered results in order, before host reduction), and runs middleware
with `run_middleware(token, next_call, **payload)`. Inside an event loop, use
`await host.ainvoke_tool(...)` and `await host.afire_hook(...)` for async code.
`RecordingContext(plugin_id)` can be passed to `register` directly. Inspect its
registrations, `messages` and `events`, then call `unload()`. Both `bind_*` and
`Plugin.provider` record validated instances in `provider_instances` by role;
`providers` retains the scoped factories from `Plugin.provider`. This kit surfaces
callback errors rather than simulating host scheduling or recovery policy.

Tool parameters are typed keyword arguments. Scalars, lists, string-keyed dicts,
`Literal` choices, optional values and JSON defaults are checked against the schema.
For `float` parameters, JSON integers become Python floats, including in optional
values, lists, dictionaries and defaults. Booleans and numeric strings are not numbers.
Return a string, JSON value, `ToolResult(value)` or `ToolError(message)`. Strings
pass through; other results become JSON strings. Only the handler receives
validated arguments; calling the original Python function directly is unchanged.

`current()` only works inside a bound callback. Use `setting`/`set_setting` for
plugin settings and `read_state`/`write_state` for durable plugin data. Don't keep
services or continuations past a call. Missing host capabilities raise
`ServiceUnavailableError`; expired scopes raise `StaleGenerationError`.
For session environment resolvers, use `@plugin.session_env(names=["MY_KEY"])`
and return a mapping from declared keys to values; the bare decorator declares
the function's name. Idle intervals are seconds; native hosts can impose a minimum.

## Build locally

From the repository root, with Python 3.11+ and setuptools 70.1+ in your build
environment, run `python scripts/build_sdk_wheel.py --out-dir dist`. The script
stages only SDK sources and package metadata, then builds a wheel and a standalone
source distribution offline. In a separate SDK-only environment, install with
`python -m pip install --no-deps dist/nous_hermes_plugin_sdk-*.whl`.

The internal, experimental worker needs a separate SDK-only interpreter. It is
not a supported deployment mode or a sandbox for untrusted Python.
