"""Init-time local-server (Ollama) num_ctx detection and the compressor clamp to it."""

from __future__ import annotations

import logging
from typing import Any

from agent.agent_runtime_helpers import _ra
from agent.model_metadata import MINIMUM_CONTEXT_LENGTH, query_ollama_num_ctx
from agent.process_transport import is_local_server

logger = logging.getLogger("run_agent")


def _configure_ollama_num_ctx(agent, _model_cfg, _config_context_length):
    # Ollama defaults num_ctx to 2048, so detect the max window and send num_ctx per request.
    # model.ollama_num_ctx overrides; model.context_length caps the detected value (VRAM).
    agent._ollama_num_ctx: int | None = None
    _override = _model_cfg.get("ollama_num_ctx") if isinstance(_model_cfg, dict) else None
    if _override is not None:
        try:
            agent._ollama_num_ctx = int(_override)
        except (TypeError, ValueError):
            _ra().logger.debug("Invalid ollama_num_ctx config value: %r", _override)
    if agent._ollama_num_ctx is None and is_local_server(agent.base_url, agent.provider):
        try:
            # api_key may be a callable (Entra token provider); detection needs a string.
            _key = agent.api_key if isinstance(agent.api_key, str) else ""
            _detected = query_ollama_num_ctx(agent.model, agent.base_url, api_key=_key or "")
            if _detected and _detected > 0:
                agent._ollama_num_ctx = _detected
        except Exception as exc:
            _ra().logger.debug("Local server num_ctx detection failed: %s", exc)
    # Cap auto-detected num_ctx to the explicit context_length (GGUF metadata can advertise
    # 256K+ and Ollama would allocate that much VRAM); never override an explicit num_ctx.
    if (
        agent._ollama_num_ctx
        and _config_context_length
        and _override is None
        and agent._ollama_num_ctx > _config_context_length
    ):
        _ra().logger.info(
            "Ollama num_ctx capped: %d -> %d (model.context_length override)",
            agent._ollama_num_ctx, _config_context_length,
        )
        agent._ollama_num_ctx = _config_context_length
    if agent._ollama_num_ctx and not agent.quiet_mode:
        # Name the real source: a config override is honoured on any local server, /api/show is Ollama-only.
        _ra().logger.info(
            "Local server num_ctx: will request %d tokens (%s)",
            agent._ollama_num_ctx,
            "model.ollama_num_ctx" if _override is not None else "model max from Ollama /api/show",
        )


def _clamp_compressor_to_ollama_num_ctx(agent):
    # Recalibrate the compressor to the served window: every request runs at num_ctx, so a
    # trigger derived from the probed model window could sit above it and never fire.
    # A config that sets only model.ollama_num_ctx (without model.context_length) previously left the
    # compressor targeting the probed window while the server truncated/rejected at num_ctx — the compaction
    # trigger could sit several times ABOVE the real served window and never fire. Clamp the compressor's
    # window to the effective num_ctx so threshold math operates on the context the server actually serves.
    # (Overlaps #60103's silent-clamp dead zone; this is the init-order half.)
    _cc_window = getattr(agent.context_compressor, "context_length", 0) or 0
    if agent._ollama_num_ctx and agent._ollama_num_ctx > 0 and _cc_window and agent._ollama_num_ctx < _cc_window:
        _ra().logger.info(
            "Compressor window clamped to Ollama num_ctx: %d -> %d",
            _cc_window, agent._ollama_num_ctx,
        )
        agent.context_compressor.update_model(
            model=agent.model, context_length=agent._ollama_num_ctx, base_url=agent.base_url,
            api_key=getattr(agent, "api_key", ""), provider=agent.provider, api_mode=agent.api_mode,
        )


def _config_flag_enabled(value: Any) -> bool:
    """Coerce a YAML config flag to bool: real bools pass through, strings accept 1/true/yes/on."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(value, (int, float)):
        return value != 0
    return False


# Warn once per (model, window) that an explicit below-floor window is in use.
_BELOW_FLOOR_WARNED: set = set()


def _enforce_minimum_context(agent):
    # Reject windows below the 64K floor needed for reliable tool-calling; an explicit
    # positive model.context_length on LM Studio is allowed below the floor.
    _ctx = getattr(agent.context_compressor, "context_length", 0)
    # A local Ollama server serves num_ctx, not the GGUF's advertised window: a Modelfile or
    # model.ollama_num_ctx at 64K+ is a usable window even when the metadata says 40K (#100437).
    # Only a local endpoint can honour num_ctx, so a stale override never admits a hosted model.
    if agent._ollama_num_ctx and is_local_server(agent.base_url, agent.provider):
        _ctx = max(_ctx or 0, agent._ollama_num_ctx)
    _allow_lmstudio_explicit_below_floor = (
        str(agent.provider or "").strip().lower() == "lmstudio"
        and isinstance(agent._config_context_length, int)
        and not isinstance(agent._config_context_length, bool)
        and agent._config_context_length > 0
    )
    # General opt-in (#53347): model.allow_context_below_minimum lets any provider keep an
    # explicitly declared window below the floor (lightweight local models on 16GB boxes).
    # Only an explicit declaration counts — a stale auto-detected value must never opt in.
    _explicit_window = (
        isinstance(agent._config_context_length, int)
        and not isinstance(agent._config_context_length, bool)
        and agent._config_context_length > 0
    ) or bool(agent._ollama_num_ctx and is_local_server(agent.base_url, agent.provider))
    _allow_explicit_below_floor = _allow_lmstudio_explicit_below_floor or (
        bool(getattr(agent, "_allow_context_below_minimum", False)) and _explicit_window
    )
    if _ctx and _ctx < MINIMUM_CONTEXT_LENGTH and not _allow_explicit_below_floor:
        floor_k = MINIMUM_CONTEXT_LENGTH // 1000
        if is_local_server(agent.base_url, agent.provider):
            # Any OpenAI-compatible local server (llama.cpp, vLLM, Ollama, ...) — the window is the
            # server's runtime setting, not the model's; never assume Ollama here (#87075).
            remedy = (
                f"Your local server is serving a {_ctx:,}-token window.  Start it with at least "
                f"{floor_k}K context (llama.cpp: -c {MINIMUM_CONTEXT_LENGTH}; vLLM: --max-model-len; "
                f"Ollama: OLLAMA_CONTEXT_LENGTH={MINIMUM_CONTEXT_LENGTH} or a Modelfile num_ctx), "
                f"or set model.ollama_num_ctx in config.yaml to the window it really serves "
                f"(at least {floor_k}K)."
            )
        else:
            remedy = (
                f"Choose a model with at least {floor_k}K context.  If your server "
                f"reports a window smaller than the model's true window, set "
                f"model.context_length in config.yaml to the real value "
                f"(this must be at least {floor_k}K)."
            )
        raise ValueError(
            f"Model {agent.model} has a context window of {_ctx:,} tokens, "
            f"which is below the minimum {MINIMUM_CONTEXT_LENGTH:,} required "
            f"by Hermes Agent.  {remedy}"
        )
    if _ctx and _ctx < MINIMUM_CONTEXT_LENGTH:
        # Explicit opt-in (model.allow_context_below_minimum, or an LM Studio pin): the
        # session runs, but below the floor the tool-call loop has less room to recover.
        _key = (str(agent.model or ""), int(_ctx))
        if _key not in _BELOW_FLOOR_WARNED:
            _BELOW_FLOOR_WARNED.add(_key)
            logger.warning(
                "Model %s is running with a %s-token window, below the %s-token minimum Hermes "
                "requires for reliable tool-calling (model.allow_context_below_minimum is on). "
                "Long tool chains and compaction can degrade — keep sessions short, and raise the "
                "window to %s tokens if the server supports it.",
                agent.model, f"{_ctx:,}", f"{MINIMUM_CONTEXT_LENGTH:,}", f"{MINIMUM_CONTEXT_LENGTH:,}",
            )
