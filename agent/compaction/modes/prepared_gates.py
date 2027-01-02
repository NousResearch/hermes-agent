"""Where a background summary must not run: beside a local model on the same GPU, or in a session that ends with its turn.

Loaded at call time: a process updated in place may hold an older copy of every module that existed before this one.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

_LOCAL_SINGLE_GPU_PROVIDERS = frozenset({"ollama", "ollama-launch", "lmstudio", "lm-studio", "lm_studio"})
_LOCAL_SINGLE_GPU_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_LOCAL_SINGLE_GPU_PORTS = frozenset({11434, 1234, 8080, 9931, 18434})


@runtime_checkable
class _RouteHost(Protocol):
    provider: Any
    requested_provider: Any
    base_url: Any


def _endpoint_is_local_single_gpu(provider: str, base_url: str = "", requested_provider: str = "") -> bool:
    """True when ``(provider, requested_provider, base_url)`` targets a local single-GPU backend. A hosted URL wins
    over a local-sounding provider name (``ollama`` pointed at ollama.com)."""
    from agent.model_metadata import is_local_endpoint
    from hermes_cli.local_runtime.capabilities import is_managed_provider
    from hermes_cli.local_runtime.endpoint import LLAMACPP_ALIASES

    p = (provider or "").strip().lower()
    rp = (requested_provider or "").strip().lower()
    url = (base_url or "").strip()
    if url and not is_local_endpoint(url):
        return False
    local_aliases = _LOCAL_SINGLE_GPU_PROVIDERS | LLAMACPP_ALIASES
    if p in local_aliases or rp in local_aliases or is_managed_provider(p, url):
        return True
    from urllib.parse import urlsplit

    try:
        parsed = urlsplit(url)
        host, port = (parsed.hostname or "").lower(), parsed.port
    except ValueError:
        return False
    return port == 11434 or (host in _LOCAL_SINGLE_GPU_HOSTS and port in _LOCAL_SINGLE_GPU_PORTS)


def summary_shares_local_gpu(agent: Any) -> bool:
    """True when the chat AND its summaries run on a local single-GPU backend, so a background summary would hold up
    the reply. Either one elsewhere leaves nothing to compete for."""
    if not isinstance(agent, _RouteHost):
        return False
    if not _endpoint_is_local_single_gpu(agent.provider, agent.base_url, agent.requested_provider):
        return False
    from agent.auxiliary_client import _resolve_task_provider_model
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider

    provider, _model, base_url, _key, _mode = _resolve_task_provider_model("compression")
    if not base_url:
        if provider in ("auto", "main", "custom"):
            return True  # no endpoint of its own: summaries follow the chat
        base_url = (_get_named_custom_provider(provider, resolve_credentials=False) or {}).get("base_url")
    return _endpoint_is_local_single_gpu(provider, base_url or "")


def blocked_for_platform(agent: Any, origin: str) -> bool:
    """A turn-end pass in a session that ends with its turn (a cron run, a delegated child, a one-shot) is never
    used."""
    if origin != "turn-end":
        return False
    if agent.platform in ("cron", "subagent") or agent._delegate_depth > 0:
        return True
    from agent.oneshot_footprint import agent_is_oneshot

    return agent_is_oneshot(agent)  # ``chat -q``: the agent is released right after the reply
