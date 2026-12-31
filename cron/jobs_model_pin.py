"""The main agent's current ``(provider, model)``, which ``pinned=True`` locks onto a cron job."""

from __future__ import annotations

import contextlib
from typing import Optional

from cron.job_model import alias_request
from hermes_constants import get_hermes_home


def _main_model_pin() -> tuple[Optional[str], Optional[str]]:
    """``(provider, model)`` the main agent runs on right now (``model.default`` + the provider it
    resolves to), for ``pinned=True`` jobs: the lock is a plain per-job pin, so the scheduler needs
    no second precedence axis. ``(None, None)`` when nothing is configured (the job stays unpinned).

    ``ValueError`` when the config backend cannot serve the profile (``ConfigBackendUnavailable``):
    answering "nothing configured" would silently drop the lock the caller asked for, so the
    create/update is refused like any other invalid input, and the caller's process lives on."""
    from cron.jobs import _normalize_job_optional_text  # late: the facade imports this module
    from hermes_cli.config_backend import ConfigBackendUnavailable, config_exists
    from hermes_cli.config_effective import load_user_config_effective
    cfg_path = get_hermes_home() / "config.yaml"
    try:
        cfg = load_user_config_effective(cfg_path) if config_exists(cfg_path) else {}
    except ConfigBackendUnavailable as exc:
        raise ValueError(f"cannot pin the job to the main model: {exc.code}") from exc
    model_cfg = cfg.get("model") or {}
    model = model_cfg.get("default") or model_cfg.get("model") if isinstance(model_cfg, dict) else model_cfg
    model = _normalize_job_optional_text(model)
    if not model:
        return None, None
    if alias_request({"model": model}, cfg):  # the alias is the whole route; a provider beside it would override it
        return None, model
    provider = None
    with contextlib.suppress(Exception):
        from hermes_cli.runtime_provider import resolve_runtime_provider
        runtime = resolve_runtime_provider(requested=None)
        provider = _normalize_job_optional_text(runtime.get("provider"))
        if provider and provider.lower() == "custom":
            requested = _normalize_job_optional_text(runtime.get("requested_provider"))
            from hermes_cli.runtime_provider import canonical_custom_identity
            from hermes_cli.runtime_provider_custom import _get_named_custom_provider

            if requested and requested.lower() not in {"custom", "auto"} and _get_named_custom_provider(requested) is None:
                # The resolver was asked for a route no configured entry names (a detected llama-server,
                # an ``ollama``/``vllm`` alias): that name replays the same route; bare ``custom`` would
                # not (#158383), and an entry that merely shares the URL holds another key.
                provider = requested
            else:
                # Bare "custom" is the billing class shared by every named entry — pinning it loses the
                # identity, and replaying it falls through the ladder to OpenRouter (#109765). Pin the
                # durable identity, the same lookup session persistence heals with.
                with contextlib.suppress(Exception):
                    provider = canonical_custom_identity(
                        base_url=str(runtime.get("base_url") or ""),
                        config_provider=str(requested or ""),
                        requested=str(requested or ""),
                    ) or provider
    return (provider.lower() if provider else None), model
