"""Init-time local-server (Ollama) num_ctx detection and the compressor clamp to it."""

from __future__ import annotations

from agent.agent_runtime_helpers import _ra
from agent.model_metadata import query_ollama_num_ctx
from agent.process_transport import is_local_server


def _configure_ollama_num_ctx(agent, _model_cfg, _config_context_length):
    """Resolve one num_ctx for the request and compressor before checking the context floor."""
    agent._ollama_num_ctx: int | None = None
    _override = _model_cfg.get("ollama_num_ctx") if isinstance(_model_cfg, dict) else None
    if _override is not None:
        try:
            _override = int(_override)
        except (TypeError, ValueError, OverflowError):
            _ra().logger.debug("Ignoring invalid model.ollama_num_ctx")
            _override = None

    try:
        if not is_local_server(agent.base_url, agent.provider):
            # The custom profile forwards options.num_ctx to remote Ollama. Don't probe remote routes.
            if _override is not None:
                from providers import get_provider_profile

                profile = get_provider_profile(agent.provider or "")
                if profile is not None and profile.name == "custom":
                    agent._ollama_num_ctx = _override
            return

        agent._ollama_num_ctx = _override
        # api_key may be a callable (Entra token provider); detection needs a string.
        _key = agent.api_key if isinstance(agent.api_key, str) else ""
        if _override is None:
            _detected = query_ollama_num_ctx(agent.model, agent.base_url, api_key=_key)
            if _detected and _detected > 0:
                agent._ollama_num_ctx = _detected
        elif _config_context_length:
            # A failed or inconclusive probe must not discard an explicit Ollama memory limit.
            from agent.model_metadata import detect_local_server_type

            server_type = detect_local_server_type(agent.base_url, api_key=_key)
            if server_type and server_type != "ollama":
                agent._ollama_num_ctx = None
    except Exception as exc:
        _ra().logger.debug("Could not resolve num_ctx for the active route: %s", type(exc).__name__)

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
