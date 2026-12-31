#!/usr/bin/env python3
"""
REST API Call Tool - Make HTTP requests to external services

Provides the ability to make REST API calls to external HTTP services.
Supports GET, POST, PUT, DELETE, PATCH methods with headers, query parameters,
and JSON body. Returns response as JSON.

Security: only public http(s) destinations are allowed. Requests go through the
shared SSRF-safe httpx client (utils.url_safety.create_ssrf_safe_client), which
resolves/validates/dials the IP at connect time and revalidates every redirect
hop, so redirect-to-loopback and DNS-rebinding/TOCTOU targets are blocked.
"""

import ipaddress
import json
import urllib.parse
from typing import Any, Optional


_BLOCKED_HOSTNAMES = frozenset({
    "localhost", "localhost.localdomain", "metadata", "metadata.google.internal",
    "instance-data", "169.254.169.254",
})
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".home.arpa")


def _validate_url(url: str) -> Optional[str]:
    """Return an error string when *url* is not an allowed external http(s) target.

    Only http/https are accepted (file://, data:, ftp:, gopher:, etc. are refused so
    the tool cannot read local files or other schemes). Localhost, private, loopback,
    link-local, reserved, multicast and cloud-metadata hosts/addresses are blocked,
    and the shared public-only URL policy must return SAFE (UNRESOLVED/DNS failure is
    blocked too). The SSRF-safe client re-checks every connect and redirect hop.
    """
    if not isinstance(url, str) or not url.strip():
        return "Invalid URL: empty URL"
    try:
        parsed = urllib.parse.urlsplit(url.strip())
    except ValueError as exc:
        return f"Invalid URL: {exc}"
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return (
            f"Unsupported URL scheme '{scheme or '<empty>'}': only http and https "
            "are allowed (file/data/ftp and other schemes are refused)."
        )
    try:
        hostname = parsed.hostname
    except ValueError as exc:
        return f"Invalid URL hostname: {exc}"
    if not hostname:
        return "Invalid URL: missing hostname"
    host = hostname.rstrip(".").lower()
    if host in _BLOCKED_HOSTNAMES or host.endswith(_BLOCKED_HOST_SUFFIXES):
        return f"Blocked URL host '{host}': localhost/internal/metadata hosts are not allowed."
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and (
        ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
        or ip.is_multicast or ip.is_unspecified
    ):
        return f"Blocked URL host '{host}': private/loopback/link-local/reserved addresses are not allowed."
    try:
        from utils.url_safety import UrlVerdict, check_url
    except Exception as exc:
        return f"Blocked URL: URL safety policy unavailable ({exc})."
    try:
        verdict = check_url(url, public_only=True)
    except Exception as exc:
        return f"Blocked URL: URL safety check failed ({exc})."
    if verdict is not UrlVerdict.SAFE:
        verdict_text = getattr(verdict, "value", str(verdict))
        return (
            "Blocked URL: target is not a public, safe http(s) destination "
            f"(policy verdict: {verdict_text}); private/internal/metadata/unresolved "
            "targets are refused."
        )
    return None


def _parse_response_body(response_body: bytes, content_type: str) -> Any:
    """Parse a JSON response body, falling back to a decoded raw string."""
    if "application/json" in content_type:
        try:
            return json.loads(response_body.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass
    return {"raw": response_body.decode("utf-8", errors="replace")}


def rest_api_call(
    url: str,
    method: str = "GET",
    headers: Optional[dict[str, str]] = None,
    body: Optional[dict[str, Any]] = None,
    timeout: int = 30,
    verify_ssl: bool = True,
    task_id: Optional[str] = None,
) -> str:
    """
    Make a REST API call to an external HTTP service.

    Args:
        url: Full http(s) URL to call (file/data/ftp, localhost, private and metadata targets refused)
        method: HTTP method (GET, POST, PUT, DELETE, PATCH)
        headers: HTTP headers as key-value pairs
        body: Request body (for POST, PUT, PATCH)
        timeout: Request timeout in seconds
        verify_ssl: Deprecated; TLS verification is always enforced. Passing False is refused.
        task_id: Optional task ID for context tracking

    Returns:
        JSON string with response data or error information
    """
    url_error = _validate_url(url)
    if url_error:
        return json.dumps({"success": False, "error": url_error}, ensure_ascii=False)

    if verify_ssl is False:
        return json.dumps({
            "success": False,
            "error": (
                "verify_ssl=False is not allowed: TLS certificate verification is always "
                "enforced for rest_api_call."
            ),
        }, ensure_ascii=False)

    if headers is None:
        headers = {}

    if body is not None and "Content-Type" not in headers:
        headers["Content-Type"] = "application/json"

    try:
        # The SSRF-safe client validates/resolves/dials at connect time and revalidates
        # every redirect hop, closing the preflight-only bypass and DNS-rebinding TOCTOU.
        # trust_env=False keeps environment proxies from bypassing the guarded transport.
        from utils.url_safety import create_ssrf_safe_client

        with create_ssrf_safe_client(
            public_only=True,
            follow_redirects=True,
            timeout=timeout,
            trust_env=False,
        ) as client:
            response = client.request(
                method.upper(),
                url,
                headers=headers,
                json=body if body is not None else None,
            )
            status_code = response.status_code
            content_type = response.headers.get("Content-Type", "")
            parsed_body = _parse_response_body(response.content, content_type)

            if not 200 <= status_code < 300:
                return json.dumps({
                    "success": False,
                    "error": f"HTTP {status_code}: {response.reason_phrase}",
                    "status_code": status_code,
                    "body": parsed_body,
                }, ensure_ascii=False)

            return json.dumps({
                "success": True,
                "status_code": status_code,
                "headers": dict(response.headers),
                "body": parsed_body,
            }, ensure_ascii=False)

    except Exception as e:
        return json.dumps({
            "success": False,
            "error": f"URL error: {e!s}",
        }, ensure_ascii=False)


def check_rest_api_call_requirements() -> bool:
    """REST API call tool has no external requirements -- always available."""
    return True


REST_API_CALL_SCHEMA = {
    "name": "rest_api_call",
    "description": (
        "Make REST API calls to external HTTP services. Supports GET, POST, PUT, DELETE, "
        "PATCH methods with headers and JSON body. Use for interacting with REST APIs, "
        "webhooks, and HTTP services.\n\n"
        "Only public http:// and https:// URLs are allowed: file://, data:, ftp: and other schemes "
        "are refused, as are localhost, private, link-local, unresolved and cloud-metadata targets. "
        "Requests use the shared SSRF-safe client, which validates the destination at connect time "
        "and revalidates every redirect hop. TLS certificate verification is always enforced "
        "(no insecure opt-out).\n\n"
        "Returns:\n"
        "- success: boolean indicating if request succeeded\n"
        "- status_code: HTTP status code\n"
        "- headers: response headers\n"
        "- body: response body (parsed as JSON if possible)\n\n"
        "For errors, returns success: false with error details."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "Full URL to call"
            },
            "method": {
                "type": "string",
                "description": "HTTP method",
                "enum": ["GET", "POST", "PUT", "DELETE", "PATCH"]
            },
            "headers": {
                "type": "object",
                "description": "HTTP headers as key-value pairs (e.g., {\"Authorization\": \"Bearer token\"})"
            },
            "body": {
                "type": "object",
                "description": "Request body for POST, PUT, PATCH methods (will be sent as JSON)"
            },
            "timeout": {
                "type": "integer",
                "description": "Request timeout in seconds"
            }
        },
        "required": ["url"]
    }
}


from tools.registry import registry

registry.register(
    name="rest_api_call",
    toolset="api",
    schema=REST_API_CALL_SCHEMA,
    handler=lambda args, **kw: rest_api_call(
        url=args.get("url", ""),
        method=args.get("method", "GET"),
        headers=args.get("headers"),
        body=args.get("body"),
        timeout=args.get("timeout", 30),
    ),
    check_fn=check_rest_api_call_requirements,
    emoji="🌐",
)
