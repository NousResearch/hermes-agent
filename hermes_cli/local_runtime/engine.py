"""The built-in llama.cpp :class:`~agent.local_engine.LocalEngine` (adapter over this package).

Every method is a thin call into ``bootstrap`` / ``supervisor`` / ``binaries`` / ``endpoint``;
no llama.cpp logic lives here. Imports of those modules stay inside the methods so registering
the engine (``agent.local_engine_registry``) does not pull the runtime in at registry use.
"""

from __future__ import annotations

import logging
from pathlib import Path

from agent.local_engine import (
    EngineAvailability, EngineEndpoint, EngineModel, EngineState, EngineStatus, LocalEngine,
    EngineUnavailable,
)

logger = logging.getLogger(__name__)

# User-facing "no server" messages, shared with the llamacpp runtime resolver.
SERVER_STARTING_MESSAGE = ("The local model server isn't running. It may still be "
                           "starting — try again in a moment, or switch to another "
                           "model with /model.")
# Every chat surface (messaging, TUI, Webapp) shows this sentence, so it names both places a
# user can start the server and no Desktop-only pane; the Desktop client links its pane itself.
SERVER_OFF_MESSAGE = ("The local model server is turned off. Start it from the Hermes "
                      "desktop app or `hermes model` → Local models, or switch to "
                      "another model with /model.")
SERVER_START_FAILED_MESSAGE = "The local server could not start — check the runtime is installed"

# Router /models status value -> EngineState. Anything unlisted maps to "unknown".
_ROUTER_STATES: dict[str, EngineState] = {
    "loaded": "loaded", "ready": "loaded", "loading": "loading",
    "unloaded": "unloaded", "sleeping": "unloaded", "unloading": "unloaded",
}


def _config() -> dict:
    from hermes_cli.config import load_config

    return load_config() or {}


def _section(config: dict | None = None) -> dict:
    return ((config if config is not None else _config()).get("local_runtime")) or {}


def _enabled() -> bool:
    return bool(_section().get("enabled"))


def _set_runtime_enabled(enabled: bool) -> dict:
    """Persist ``local_runtime.enabled`` and return the config written (mirrors the router's writer)."""
    from hermes_cli import config as config_mod
    from hermes_cli.config_backend import CONFIG_MUTATION_LOCK

    # The read-modify-write span races the dashboard's debounced PUT /api/config autosave without the lock.
    with CONFIG_MUTATION_LOCK:
        config = config_mod.load_config()
        config.setdefault("local_runtime", {})["enabled"] = enabled
        config_mod.save_config(config)
    return config


def _staged_size(gguf: Path) -> int | None:
    from hermes_cli.local_runtime.gguf import split_parts

    try:
        return sum(p.stat().st_size for p in (split_parts(gguf) or [gguf]))
    except OSError as exc:
        logger.warning("local model size unavailable: %s: %s", gguf, exc)
        return None


class LlamaCppEngine(LocalEngine):
    @property
    def name(self) -> str:
        return "llamacpp"

    @property
    def display_name(self) -> str:
        return "llama.cpp"

    def availability(self) -> EngineAvailability:
        from hermes_cli.local_runtime import binaries

        requested = _section().get("backend", "auto")
        try:
            engine = binaries.installed_engine(requested, allow_outdated=True)
            if engine is None:
                return EngineAvailability(
                    installed=False, reason=binaries.unavailable_reason(binaries.resolve_backend(requested)))
            try:
                update = engine.tag != binaries.pinned_tag(engine.backend)
            except binaries.BinaryResolutionError:
                update = False
            return EngineAvailability(installed=True, version=engine.tag, update_available=update)
        except binaries.BinaryResolutionError as exc:
            return EngineAvailability(installed=False, reason=str(exc))

    def status(self) -> EngineStatus:
        from hermes_cli.local_runtime import bootstrap, endpoint

        running = bootstrap.get_supervisor() is not None or endpoint._state_endpoint() is not None
        return EngineStatus(server_running=running, stopped=not _enabled())

    def list_models(self) -> list[EngineModel]:
        from hermes_cli.local_runtime import bootstrap, endpoint
        from hermes_cli.local_runtime.gguf import model_id_from_stem

        sup = bootstrap.get_supervisor()
        running = sup is not None or endpoint._state_endpoint() is not None
        routed: dict[str, str] = {}
        if running:
            try:
                routed = sup.models(timeout_s=3) if sup is not None else self._external_router_states()
            except Exception:  # health: allow BLE001 -- a router read failing must not hide the staged list
                logger.warning("llama.cpp router model states unavailable", exc_info=True)
                routed = {}
        fallback: EngineState = "stopped" if not _enabled() else "not_running"
        out = []
        for gguf in bootstrap.staged_models():
            model_id = model_id_from_stem(gguf.stem)
            if running:
                state = _ROUTER_STATES.get(routed.get(model_id, "unloaded"), "unknown")
            else:
                state = fallback
            out.append(EngineModel(id=model_id, display_name=model_id, state=state,
                                   size_bytes=_staged_size(gguf)))
        return out

    @staticmethod
    def _external_router_states() -> dict[str, str]:
        """Router /models statuses of a managed server another process owns."""
        from hermes_cli.local_runtime import endpoint

        root = endpoint.managed_root()
        if root is None:
            return {}
        data = endpoint.managed_get_json(root[0], root[1], "/models", 3)
        models = data.get("data", []) if isinstance(data, dict) else []
        return {m["id"]: m.get("status", {}).get("value", "unknown") for m in models}

    def ensure_ready(self, model_id: str, budget_s: float) -> EngineEndpoint:
        from hermes_cli.local_runtime import endpoint

        config = _config()
        try:
            resolved = endpoint.resolve_llamacpp_endpoint(config=config, wait_for_boot_s=min(8, budget_s))
        except Exception:  # health: allow BLE001 -- a resolver failure is "no server", not a crash
            logger.debug("llama.cpp endpoint resolution failed", exc_info=True)
            resolved = None
        if not resolved:
            raise EngineUnavailable(
                SERVER_STARTING_MESSAGE if _section(config).get("enabled") else SERVER_OFF_MESSAGE)
        return EngineEndpoint(resolved["base_url"], str(resolved.get("api_key") or ""))

    def _supervisor(self):
        from hermes_cli.local_runtime import bootstrap

        sup = bootstrap.get_supervisor()
        if sup is None:
            raise EngineUnavailable(SERVER_STARTING_MESSAGE if _enabled() else SERVER_OFF_MESSAGE)
        return sup

    def load(self, model_id: str) -> str:
        sup = self._supervisor()
        # Same room-making as a chat on this model (only when a plugin engine holds a loaded model).
        from hermes_cli.runtime_provider_custom import _share_gpu_with_llamacpp

        _share_gpu_with_llamacpp(model_id, _config())
        sup.load_model(model_id)
        return f"Loaded {model_id}"

    def eject(self, model_id: str) -> str:
        self._supervisor().unload_model(model_id)
        return f"Ejected {model_id}"

    def start(self) -> str:
        from hermes_cli.local_runtime import bootstrap, endpoint

        config = _set_runtime_enabled(True)
        sup = bootstrap.ensure_local_runtime(config, force=True)
        if sup is None and endpoint._state_endpoint() is None:
            raise EngineUnavailable(SERVER_START_FAILED_MESSAGE)
        return "Local server started"

    def stop(self) -> str:
        from hermes_cli.local_runtime import bootstrap, endpoint

        if bootstrap.get_supervisor() is not None:
            bootstrap.shutdown_local_runtime()
        elif endpoint._state_endpoint() is not None:
            from hermes_cli.local_runtime.recovery import stop_recorded_orphan

            if not stop_recorded_orphan():
                raise EngineUnavailable(
                    "Another Hermes process owns this server, or its ownership could not be verified")
        _set_runtime_enabled(False)
        return "Local server stopped"

    def current_endpoint(self) -> EngineEndpoint | None:
        from hermes_cli.local_runtime import endpoint

        state = endpoint._state_endpoint()
        if not state:
            return None
        return EngineEndpoint(state["base_url"], str(state.get("api_key") or ""))
