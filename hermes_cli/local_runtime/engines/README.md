# engines/ — pluggable local inference engines

Hermes manages one local inference server for the life of a session. **Which** server —
llama.cpp's `llama-server`, [mirai/uzu](https://github.com/trymirai/uzu), or any other
OpenAI-compatible engine — is an `EngineStrategy` selected by name. The supervisor and the binary
resolver drive the selected strategy and know nothing about which engine it is.

Adding an engine never edits `supervisor.py`, `binaries.py`, `bootstrap.py`, `base.py`, or
`registry.py`. You write one strategy class and register it. Open for extension, closed for
modification.

---

## Layout

```
engines/
├── base.py       EngineStrategy protocol + EngineSpec / LaunchContext / LaunchPlan dataclasses
├── registry.py   register_engine() / get_engine_strategy() / list_engines()  ← extension point
├── llamacpp.py   the built-in llama.cpp strategy (the default engine)
└── README.md     this file
```

---

## How it wires in

| Layer | What it reads from the strategy |
|-------|---------------------------------|
| `supervisor.py` | calls `build_launch_plan(ctx)` for the spawn command; reads `spec.health_route` for the readiness probe. The supervisor still owns host/port/key/model-dir policy and hands it over in a `LaunchContext`. |
| `binaries.py` | `backend_packages(engine)` returns the strategy's `spec.backend_packages` (hardware backend → PM package), so binary resolution has no hardcoded engine table. |
| `bootstrap.py` | reads `local_runtime.engine` from config, resolves the strategy via `get_engine_strategy()`, and passes it to the supervisor. |

Config selects the engine. `backend:` stays the **hardware** selector (cuda / vulkan / metal / …)
*within* an engine; `engine:` picks the engine itself:

```yaml
local_runtime:
  enabled: true
  engine: llamacpp   # name or alias; omit or "auto" for the default (llama.cpp)
  backend: auto      # hardware backend within that engine
```

---

## The contract

An engine is any object satisfying the `EngineStrategy` protocol (`base.py`):

- **`spec` → `EngineSpec`** — static identity:
  - `name` — canonical lowercase id, e.g. `"uzu"`.
  - `aliases` — every provider string that means "this engine's managed server"
    (`provider: <alias>` with no `base_url` resolves to it). Case-insensitive.
  - `binary_name` — the executable inside the installed engine package.
  - `backend_packages` — `{hardware_backend: pm_package_name}`. A single-build engine may use
    just `{"cpu": "<package>"}`.
  - `health_route` — the HTTP route that returns 200 once the process is up (default `/health`).
- **`build_launch_plan(ctx) → LaunchPlan`** — a *pure* function from the supervisor's
  `LaunchContext` (binary, models dir, host, port, api_key, api_key_file, models_max, preset_path,
  extra_args) to the spawn `argv`. Set `reads_key_from_file=True` when the key is passed via a file
  rather than inline, so the supervisor's `ps`/log masking matches.

### Two kinds of engine

1. **Speaks the llama.cpp router's OpenAI-compatible HTTP API** (`/health`, `/models`, `/slots`,
   `/metrics`, `/v1/chat/completions`). This is the common case — most OpenAI-compatible servers,
   and llama.cpp-compatible routers. Subclass `DefaultRouterStrategy` and implement only
   `build_launch_plan`. Every downstream reader (provider resolution, context probes, capability
   lookups) already speaks this API, so there is nothing else to write.
2. **Speaks a different HTTP surface.** Set a different `health_route`; the chat path still reaches
   it through the standard OpenAI-compatible transport. If it is not OpenAI-compatible at all, it
   belongs behind a provider profile (`providers/`), not here.

---

## Worked example: adding mirai/uzu

```python
# $HERMES_HOME/plugins/local-engines/uzu/engine.py  (or a module bundled in the repo)
from hermes_cli.local_runtime.engines.base import EngineSpec, LaunchContext, LaunchPlan
from hermes_cli.local_runtime.engines.llamacpp import DefaultRouterStrategy
from hermes_cli.local_runtime.engines.registry import register_engine


class UzuStrategy(DefaultRouterStrategy):
    _spec = EngineSpec(
        name="uzu",
        aliases=frozenset({"uzu", "mirai", "mirai-uzu"}),
        binary_name="uzu-server",
        backend_packages={"metal": "uzu-metal", "cpu": "uzu-cpu"},
        health_route="/health",
    )

    def build_launch_plan(self, ctx: LaunchContext) -> LaunchPlan:
        argv = [str(ctx.binary), "--host", ctx.host, "--port", str(ctx.port),
                "--api-key", ctx.api_key, "--model-dir", str(ctx.models_dir)]
        argv += list(ctx.extra_args)
        return LaunchPlan(argv=argv)


register_engine(UzuStrategy())
```

Then select it: `local_runtime.engine: uzu`. Nothing in the supervisor, binary resolver, or
bootstrap changes.

`register_engine` raises `EngineConflictError` if a name or alias is already taken by a different
engine, so a typo'd alias fails at registration instead of routing requests to the wrong server.
The first engine registered with `default=True` (llama.cpp) stays the default; a plugin cannot
silently displace it.
