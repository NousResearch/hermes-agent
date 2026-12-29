#!/usr/bin/env python3
"""
REST API Call Tool - Make HTTP requests to external services

Provides the ability to make REST API calls to external HTTP services.
Supports GET, POST, PUT, DELETE, PATCH methods with headers, query parameters,
and JSON body. Returns response as JSON.
"""

import ipaddress
import json
import ssl
import urllib.request
import urllib.error
import urllib.parse
from typing import Any, Dict, Optional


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
    and the shared always-blocked URL floor is consulted as defense in depth.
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
        from utils.url_safety import check_url, UrlVerdict
        if check_url(url) is UrlVerdict.BLOCKED:
            return "Blocked URL: target is a private/internal/metadata or ambiguous URL."
    except Exception:
        pass
    return None


def rest_api_call(
    url: str,
    method: str = "GET",
    headers: Optional[Dict[str, str]] = None,
    body: Optional[Dict[str, Any]] = None,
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
        req = urllib.request.Request(
            url,
            method=method.upper(),
            headers=headers,
        )

        if body is not None:
            req.data = json.dumps(body).encode("utf-8")

        # TLS verification is always on (no insecure opt-out).
        context = ssl.create_default_context()
        context.check_hostname = True
        context.verify_mode = ssl.CERT_REQUIRED

        with urllib.request.urlopen(req, timeout=timeout, context=context) as response:
            response_body = response.read()
            content_type = response.headers.get("Content-Type", "")

            if "application/json" in content_type:
                try:
                    result = json.loads(response_body.decode("utf-8"))
                except json.JSONDecodeError:
                    result = {"raw": response_body.decode("utf-8", errors="replace")}
            else:
                result = {"raw": response_body.decode("utf-8", errors="replace")}

            return json.dumps({
                "success": True,
                "status_code": response.status,
                "headers": dict(response.headers),
                "body": result,
            }, ensure_ascii=False)

    except urllib.error.HTTPError as e:
        error_body = e.read()
        try:
            error_json = json.loads(error_body.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            error_json = {"raw": error_body.decode("utf-8", errors="replace")}

        return json.dumps({
            "success": False,
            "error": f"HTTP {e.code}: {e.reason}",
            "status_code": e.code,
            "body": error_json,
        }, ensure_ascii=False)

    except urllib.error.URLError as e:
        return json.dumps({
            "success": False,
            "error": f"URL error: {str(e.reason)}",
        }, ensure_ascii=False)

    except Exception as e:
        return json.dumps({
            "success": False,
            "error": f"Unexpected error: {str(e)}",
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
        "Only http:// and https:// URLs are allowed: file://, data:, ftp: and other schemes "
        "are refused, as are localhost, private, link-local and cloud-metadata targets. "
        "TLS certificate verification is always enforced (no insecure opt-out).\n\n"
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
