"""Validate endpoint namespace without discovering or translating addresses."""
from __future__ import annotations

import ipaddress
import sys
from typing import Any, Mapping
from urllib.parse import urlsplit


class NetworkIntentError(ValueError):
    """The selected endpoint namespace cannot be used by this backend."""

    failure_class = "config_rejected"


def native_windows() -> bool:
    return sys.platform == "win32"


def network_intent_error(config: Mapping[str, Any]) -> str | None:
    if "network" not in config:
        return None  # Historical behavior: the backend's own namespace.
    network = config["network"]
    if not isinstance(network, str) or network not in ("local", "windows"):
        return "MCP network must be local or windows; automatic namespace selection is unsupported."
    if not config.get("url") or config.get("command"):
        return "MCP network is only supported for HTTP/SSE URL entries."
    if network == "local":
        return None
    if not native_windows():
        return ("MCP network=windows requires a native Windows backend. "
                "For WSL mirrored networking use network=local with the exact reachable URL; "
                "automatic NAT routing is unsupported.")
    try:
        url = config["url"]
        if not isinstance(url, str) or url != url.strip() or "\\" in url or any(ord(c) < 32 for c in url):
            raise ValueError
        parsed = urlsplit(url)
        host = parsed.hostname
        loopback = host == "localhost" or bool(host and ipaddress.ip_address(host).is_loopback)
        if (parsed.scheme not in ("http", "https") or not loopback
                or parsed.username is not None or parsed.password is not None):
            raise ValueError
        parsed.port  # validate any explicitly supplied port
    except (ValueError, TypeError, AttributeError):
        return "MCP network=windows requires an explicit HTTP/SSE loopback URL without userinfo."
    return None


def require_network_intent(config: Mapping[str, Any]) -> None:
    if error := network_intent_error(config):
        raise NetworkIntentError(error)
