---
sidebar_position: 15
title: "Local Engine Plugins"
description: "How to add a local model engine (a server that runs models on this machine) to Hermes Agent"
---

# Building a Local Engine Plugin

A **local engine** serves models from this machine behind an OpenAI-compatible endpoint. llama.cpp is built in; a plugin adds another (an Ollama-style daemon, a vendor runtime, and so on) with `ctx.register_local_engine()`. Once registered, the engine's models appear on the **Local Models** page and in the model picker's **Local** group, and a chat on one of them starts through your engine. The Strata plugin is one third-party example; the contract below is all a plugin relies on.

## The ABC

Subclass `agent.local_engine.LocalEngine` (a `ProviderBase`, so `name` and `display_name` come from it). Data crosses the boundary as frozen dataclasses from the same module: `EngineAvailability`, `EngineModel`, `EngineEndpoint`, `EngineStatus`, `EngineForm`/`EngineField`.

| Method | Required | Contract |
| --- | --- | --- |
| `availability()` | yes | `EngineAvailability(installed, version, update_available, reason)`. Runs on every picker paint: no network, no long waits. `is_available()` defaults to `availability().installed`. |
| `status()` | yes | `EngineStatus(server_running, stopped, detail)`. |
| `list_models()` | yes | `list[EngineModel]` with the engine's own (unqualified) ids; `state` is one of `stopped`, `not_running`, `unloaded`, `loading`, `loaded`, `unknown`. |
| `ensure_ready(model_id, budget_s)` | yes | Make the model servable (start the server, load the model) and return `EngineEndpoint(base_url, api_key)`. **Cheap when already ready**: it runs on every chat turn. Return within `budget_s` or raise. |
| `load(model_id)` / `eject(model_id)` | yes | Load into / unload from memory; return a one-line message for the user. |
| `start()` / `stop()` | yes | Start / stop the engine's server; return a one-line message. |
| `add_model_form()`, `add_model(values)`, `remove_model(model_id)` | no | Default: no add flow (`add_model_form()` returns `None`; the others raise `NotImplementedError`, which the REST layer reports as "does not support this action"). A form describes inputs as `EngineField(key, label, type, default, required, help, choices)`. |
| `capabilities(model_id)`, `loaded_vram_mib()`, `current_endpoint()` | no | Defaults `{}`, `None`, `None`. `current_endpoint()` returns the running server's endpoint with no side effects (the picker's "current" match). |

Two exceptions carry user-facing messages (shown as is):

- `EngineUnavailable`: the engine cannot serve the request now (not installed, model missing, could not start).
- `EngineBusy`: the engine is mid-operation (loading, starting); retry later.

## Names and model ids

- The engine `name` matches `^[a-z][a-z0-9-]{1,31}$` and is lower-cased. `llamacpp` is reserved for the built-in engine; registering it from a plugin is refused. So is any provider id or alias (`custom`, `local`, `ollama`, `vllm`, `lmstudio`, `openrouter`, `anthropic`, …): `<name>:<model>` would read as that provider's model.
- llama.cpp model ids stay bare. Every other engine's models are qualified as `<engine>:<model>` (`strata:qwen3`). Your methods always take and return your own **unqualified** ids; qualifying and splitting is the registry's job (`agent.local_engine_registry.qualify` and `split_model_id`), so never parse ids yourself. Only a prefix naming a registered non-builtin engine is split, so a bare id containing `:` stays llama.cpp's.
- The persisted provider for every local engine model is `llamacpp`, and the qualified id is `model.default`. Desktop labels that provider "Local".
- A chat whose model has an `<engine>:` prefix naming an engine that another profile in the same process has registered, but this profile has not (plugin disabled or uninstalled here), fails with "The local engine '<engine>' isn't installed or enabled in this profile". A prefix no profile has registered is not an engine: the id goes to llama.cpp unchanged, so external llama-server aliases such as `qwen3:8b` keep working.

## What happens on a chat turn

The runtime resolver calls `ensure_ready(model_id, budget_s=20.0)` in the caller's profile scope.

- `EngineBusy` becomes a **retryable** "starting" error: the chat surface tells the user to try again shortly.
- `EngineUnavailable` becomes a **non-retryable** error carrying your message.
- On success the resolver records the model as just used (for GPU sharing) and runs the chat against the returned endpoint. An explicit API key on the request wins over `EngineEndpoint.api_key`.

If `ensure_ready` cannot finish inside `budget_s` (a slow model load), start the work in the background and raise `EngineBusy`, so the next turn finds it ready.

Hermes enforces the deadlines. It runs your engine's calls on a worker thread and stops waiting after `budget_s` plus 10 s for `ensure_ready`, 30 s for `eject` during GPU sharing, and 10 s for `list_models` and `capabilities`. The caller then gets `EngineUnavailable` ("did not answer"). Your call is not killed: it keeps running, and a later call for the same operation and model (from the same profile) waits on it instead of starting another; once one caller has timed out on it, the rest fail at once until it returns. A hang therefore costs the user one stalled turn, never a frozen chat, but keep to the budget yourself so the answer is never thrown away.

## Profiles

One Hermes process serves many profiles, and a plugin registers into the profile that loaded it. Engine calls from REST routes and jobs run inside the owning profile's scope, so engine state you keep must not assume one global profile; derive paths and config from the active profile rather than caching them at import.

## Sharing the GPU

`agent.local_engine_gpu.make_room(requester, need_mib)` ejects *other* engines' loaded models, least recently used first, until `need_mib` is free or nothing is left. Hermes calls it itself only on the llama.cpp path: before a llama.cpp chat whose model will not fit beside other engines' loaded models, it evicts plugin engines' models automatically. A plugin engine's resolve path only records the model as used (`touch`); an engine that needs room for its own model calls `make_room(self.name, need_mib)` itself, before loading, and not while holding a lock of its own that its `eject` takes. It does nothing when `local_runtime.share_gpu` is `off` (see [Local Models](../user-guide/local-models.md#configuration)).

What this means for an engine:

- `list_models()` reports `state="loaded"` accurately, and `eject()` really frees the memory: that is how Hermes finds and evicts your models.
- `make_room` serialises calls under a module lock held while engines' `list_models` and `eject` run. **Do not hold a lock of your own across a `make_room` call that your `list_models` or `eject` would also take**: the two threads would wait on each other. Do not call `make_room` from `eject`; a nested call returns `[]` at once. The lock wait is bounded at 60 s, after which the call logs a warning and returns `[]`, and the chat starts without making room.
- Use order is tracked in memory: "used" means a Hermes chat resolved the model, not that your server served it.

## REST surface

The Local Models page and the Desktop app use these routes (all take `?profile=`). Slow actions are jobs in the local-models job table (`engine-action`), polled through `/api/local-models/jobs`.

| Route | Does |
| --- | --- |
| `GET /api/local-models/engines` | Every engine's availability, status, models (with `qualified_id`) and `can_add_models`; a failing engine reports an `error` instead of breaking the list. |
| `POST /api/local-models/engines/{name}/server` | `{"action": "start" \| "stop"}` (job). |
| `POST .../engines/{name}/models/{id}/load` | `load` (job). |
| `POST .../engines/{name}/models/{id}/activate` | Make the qualified id the default for new chats (job). |
| `POST .../engines/{name}/models/{id}/eject` | `eject`. |
| `GET .../engines/{name}/add-model-form` | The `EngineForm`, or `null`. |
| `POST .../engines/{name}/models` | `add_model(values)`. |
| `DELETE .../engines/{name}/models/{id}` | `remove_model`. |

Engine errors map to statuses: unknown engine 404, `EngineBusy` 409, `EngineUnavailable` or `ValueError` 422, `NotImplementedError` 400, anything else 500 naming the engine.

## A minimal engine

```python
# plugin __init__.py
from agent.local_engine import (
    EngineAvailability, EngineEndpoint, EngineModel, EngineStatus, EngineUnavailable, LocalEngine,
)


class MyEngine(LocalEngine):
    name = "my-engine"            # becomes ids like "my-engine:tiny"
    display_name = "My Engine"

    def availability(self):
        return EngineAvailability(installed=_binary_path() is not None, reason="my-engine is not installed")

    def status(self):
        return EngineStatus(server_running=_server_up())

    def list_models(self):
        return [EngineModel(id=m, display_name=m, state="loaded" if _is_loaded(m) else "unloaded")
                for m in _installed_models()]

    def ensure_ready(self, model_id, budget_s):
        if model_id not in _installed_models():
            raise EngineUnavailable(f"{model_id} is not installed in My Engine")
        _start_server_if_needed(budget_s)      # no-op when it is already up
        _load_if_needed(model_id, budget_s)    # no-op when it is already loaded
        return EngineEndpoint(base_url="http://127.0.0.1:11500/v1", api_key="no-key-required")

    def load(self, model_id):
        _load_if_needed(model_id, 120.0)
        return f"{model_id} loaded"

    def eject(self, model_id):
        _unload(model_id)
        return f"{model_id} unloaded"

    def start(self):
        _start_server_if_needed(30.0)
        return "My Engine started"

    def stop(self):
        _stop_server()
        return "My Engine stopped"


def register(ctx):
    ctx.register_local_engine(MyEngine())
```

Plugins use only `ctx` and the importable names listed in `hermes_cli/data/plugin_api.json` (`agent.local_engine`, `agent.local_engine_gpu:make_room`, the registry's `qualify` and `split_model_id`); `register_local_engine` is a method of the plugin context. Enable the plugin per profile like any other.

## Testing with a fake engine

`tests/_fixtures/local_engine.py` provides `FakeEngine`, a scriptable `LocalEngine`, and a `register_local_engine` pytest fixture that registers an engine and restores the registry afterwards. Use them to test anything that sits on top of an engine (resolver, routes, picker):

```python
from agent.local_engine import EngineBusy
from tests._fixtures.local_engine import FakeEngine, register_local_engine  # noqa: F401  (fixture)

def test_busy_engine_is_retryable(register_local_engine):
    engine = register_local_engine(FakeEngine(name="my-engine"))
    engine.error = EngineBusy("My Engine is loading q; try again shortly")
    ...
```

`FakeEngine` records `ensure_ready` calls as `(model_id, budget_s)` in `calls`, ejections in `ejected`, `start`/`stop`/`load` in `actions`, and raises `error`, `eject_error` or `list_error` when set. To test your own engine class, call its methods directly and fake the server it talks to; run tests with `scripts/run_tests.sh`.
