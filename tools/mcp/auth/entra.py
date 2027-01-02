"""What Microsoft Entra needs from an MCP sign-in beyond the OAuth standard."""

from __future__ import annotations

from urllib.parse import parse_qsl

# Entra's sign-in hosts: the public cloud, US Government, and China. External ID tenants use NAME.ciamlogin.com.
_ENTRA_LOGIN_HOSTS = frozenset({
    "login.microsoftonline.com", "login.microsoftonline.us", "login.partner.microsoftonline.cn"})


async def entra_refresh_retry(tokens, out, sent):
    """The refresh *out* again, naming the scope the sign-in *tokens* was granted, when Entra refused it for
    naming none: AADSTS90009, sent when the OAuth client is also the resource (an internal MCP server
    behind its own app registration). Refused once, every renewal is, so the user signed in hourly.
    None for any other answer, and when the stored sign-in does not record a scope: asking for the
    configured one instead could name permissions the user never approved."""
    scope = getattr(tokens, "scope", None)
    if (not scope or getattr(sent, "status_code", None) != 400 or out.method != "POST"
            or not (out.url.host in _ENTRA_LOGIN_HOSTS or out.url.host.endswith(".ciamlogin.com"))
            or b"AADSTS90009" not in await sent.aread()):
        return None
    form = dict(parse_qsl(out.content.decode(), keep_blank_values=True))
    if form.get("grant_type") != "refresh_token" or "scope" in form:
        return None
    headers = {name: value for name, value in out.headers.items() if name not in ("content-length", "host")}
    return type(out)("POST", out.url, data={**form, "scope": scope}, headers=headers, extensions=out.extensions)
