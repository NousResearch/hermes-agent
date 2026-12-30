"""Provider-URL classification for auxiliary clients: the OpenAI-compatible URL a client built from a
provider URL calls (dual-surface hosts that serve both an Anthropic ``/anthropic`` route and an OpenAI
sibling map to the sibling), and which URLs the aux Anthropic path may be pointed at."""
from __future__ import annotations

import logging
from urllib.parse import urlparse

from agent.proxy_bypass import is_loopback_host
from utils import base_url_host_matches, base_url_hostname

logger = logging.getLogger("agent.auxiliary_client")


# Hosts exposing BOTH ``…/anthropic`` and a sibling OpenAI ``…/v1``. Matched on the URL *host*
# only: unconditional rewrites break Anthropic-only gateways.
_DUAL_SURFACE_ANTHROPIC_HOST_SUFFIXES = ("minimax.io", "minimax.chat", "minimaxi.com")
_DUAL_SURFACE_ANTHROPIC_HOST_PREFIXES = ("api.minimax.",)


def _is_dual_surface_anthropic_host(url: str) -> bool:
    """True when the URL's host is a known dual-surface (MiniMax-family) host."""
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return any(
        host == suffix or host.endswith("." + suffix) for suffix in _DUAL_SURFACE_ANTHROPIC_HOST_SUFFIXES
    ) or any(host.startswith(prefix) for prefix in _DUAL_SURFACE_ANTHROPIC_HOST_PREFIXES)


# Ollama's default port. The daemon speaks OpenAI under ``/v1``; its root answers ``/chat/completions``
# with 404, so an aux ``base_url`` of ``http://localhost:11434`` must gain ``/v1`` like the SDK needs.
# Loopback-only and port-anchored: a user proxy on another port keeps its root untouched.
_LOCAL_OLLAMA_PORTS = frozenset({11434})


def _is_local_ollama_root(url: str) -> bool:
    """True for a bare (no path) loopback URL on Ollama's default port."""
    try:
        parsed = urlparse(url)
        if not is_loopback_host(parsed.hostname):
            return False
        if parsed.port not in _LOCAL_OLLAMA_PORTS:
            return False
    except ValueError:
        return False
    return (parsed.path or "").strip("/") == ""


def _to_openai_base_url(base_url: str) -> str:
    """Normalize dual-surface Anthropic URLs to their OpenAI-compatible sibling.

    MiniMax-family: ``/anthropic`` → ``/v1``; ZAI Coding Plan → ``/coding/paas/v4`` (the general
    endpoint bills separately); Kimi Code ``/coding`` → ``/coding/v1`` (the OpenAI SDK path 404s
    without it). A local Ollama root (loopback, :11434, no path) → ``/v1``, same 404 reason.
    Anthropic-only gateways keep their path.
    """
    url = str(base_url or "").strip().rstrip("/")
    if base_url_hostname(url) == "api.actual.inc":
        from hermes_cli.auth import normalize_actual_base_url
        return normalize_actual_base_url(url)
    if url.endswith("/anthropic"):
        if base_url_host_matches(url, "open.bigmodel.cn") or base_url_host_matches(url, "api.z.ai"):
            rewritten = url[: -len("/anthropic")] + "/coding/paas/v4"
            logger.debug("Auxiliary client: rewrote ZAI base URL %s → %s", url, rewritten)
            return rewritten
        if _is_dual_surface_anthropic_host(url):
            rewritten = url[: -len("/anthropic")] + "/v1"
            logger.debug("Auxiliary client: rewrote dual-surface base URL %s → %s", url, rewritten)
            return rewritten
        logger.debug(
            "Auxiliary client: keeping Anthropic-only base URL %s (no dual-surface host match)", url)
        return url
    if base_url_host_matches(url, "api.kimi.com") and url.endswith("/coding"):
        rewritten = url + "/v1"
        logger.debug("Auxiliary client: rewrote Kimi base URL %s → %s", url, rewritten)
        return rewritten
    if _is_local_ollama_root(url):
        rewritten = url + "/v1"
        logger.debug("Auxiliary client: rewrote local Ollama base URL %s → %s", url, rewritten)
        return rewritten
    return url


# Hosts the aux Anthropic path may be pointed at via model.base_url; anything else falls back
# to the Anthropic default so a foreign host never leaks in.
_ANTHROPIC_COMPATIBLE_HOSTS = frozenset({"api.anthropic.com"})


def _is_anthropic_compatible_host(url: str) -> bool:
    """True for native Anthropic hosts and gateways serving Messages under a ``/anthropic`` path
    (same convention as runtime_provider / ``_wrap_if_needed``), so a configured ``model.base_url``
    whose gateway holds auth is not discarded. A bare non-Anthropic base_url is False."""
    if not url:
        return False
    try:
        parsed = urlparse(url)
        if (parsed.hostname or "").strip().lower().rstrip(".") in _ANTHROPIC_COMPATIBLE_HOSTS:
            return True
        path = (parsed.path or "").rstrip("/").lower()
        return path.endswith("/anthropic") or path.endswith("/anthropic/v1")
    except Exception:
        return False


def _is_aux_anthropic_target(url: str) -> bool:
    """Whether the aux Anthropic path may call *url*, from config.yaml or an explicit override alike:
    an Anthropic-compatible host, or the user's own loopback proxy root, bare or ``/v1`` (the SDK
    strips that and appends /v1/messages), as on the primary (#148400). A loopback URL whose path
    names another protocol (``/openai/v1``) is a foreign endpoint."""
    if _is_anthropic_compatible_host(url):
        return True
    parsed = urlparse(url)
    return is_loopback_host(parsed.hostname) and parsed.path.strip("/") in ("", "v1")
