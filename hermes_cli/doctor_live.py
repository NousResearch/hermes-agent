"""``hermes doctor --live`` — opt-in bounded real-call tool-backend probes.

Opt-in only: these probes make real (cheap, metadata/read-only) network calls and may spend a
trivial amount of quota. They run ONLY when the user passes ``hermes doctor --live``.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional
from urllib.parse import unquote, urlsplit

from hermes_cli.browser_runtime import chromium_executable
from hermes_cli.doctor import _section, check_info
from hermes_cli.doctor_report import check_fail, check_ok, check_warn, credential_parts, format_probe_error, mask_credentials
from utils import normalize_proxy_env_vars

DEFAULT_PROBE_TIMEOUT = 10.0

# Metadata-only endpoints (none spend generation credits): name -> (url, env var, auth scheme).
_KEYED_PROBES = {
    "Firecrawl": ("https://api.firecrawl.dev/v2/team/credit-usage", "FIRECRAWL_API_KEY", "Bearer"),
    "FAL": ("https://fal.ai/api/models?page=1", "FAL_KEY", "Key"),
}
# TTS/STT providers that never touch the network (nothing to probe).
_LOCAL_AUDIO_PROVIDERS = {"", "local", "edge", "neutts", "kittentts", "piper"}
_AUDIO_PROBES = {
    "openai": ("https://api.openai.com/v1/models", "OPENAI_API_KEY", "Bearer"),
    "groq": ("https://api.groq.com/openai/v1/models", "GROQ_API_KEY", "Bearer"),
    "elevenlabs": ("https://api.elevenlabs.io/v1/voices", "ELEVENLABS_API_KEY", "xi"),
}
# Where a backend's own endpoint override lives besides ``<tts|stt>.<provider>.base_url``.
_KEYED_URL_ENV = {"Firecrawl": "FIRECRAWL_API_URL"}
# (OPENAI_BASE_URL: streamed speech only, but OPENAI_API_KEY belongs to that server.)
_AUDIO_URL_ENV = {("tts", "openai"): "OPENAI_BASE_URL",
                  ("stt", "openai"): "STT_OPENAI_BASE_URL", ("stt", "groq"): "GROQ_BASE_URL",
                  ("stt", "elevenlabs"): "ELEVENLABS_STT_BASE_URL"}
_STREAMED_ONLY = ("(OPENAI_BASE_URL is for streamed speech only; other speech calls api.openai.com "
                  "unless tts.openai.base_url is set; the key was not checked)")


@dataclass
class ProbeResult:
    """Outcome of one backend probe."""

    name: str
    status: str  # "pass" | "warn" | "fail" | "skip"
    detail: str = ""


# ── Small seams (monkeypatchable in tests, and single points of control) ──

def _http_get(url: str, headers: Optional[dict] = None, timeout: Optional[float] = None):
    """Single HTTP GET seam for all metadata probes."""
    import httpx
    # Sanitize at the seam (idempotent, no-op on a clean env): a bracketed-IPv6 NO_PROXY entry
    # ([::1], Clash Verge/mihomo) makes this bare trust_env client raise InvalidURL at
    # construction (#118159), which _run_one's catch-all would dress up as backend downtime.
    normalize_proxy_env_vars()
    return httpx.get(url, headers=headers or {}, timeout=timeout)


def _browser_available() -> bool:
    """Is there a Chromium for browser_exec's local launcher?"""
    return chromium_executable() is not None


def _launch_browser_probe(timeout: float) -> tuple:
    """Launch Chromium through browser_exec's own launcher, wait for its CDP endpoint, stop it.
    Returns (ok, detail); the probe owns the whole lifecycle and always cleans up."""
    from browser.launcher import launch_chromium, stop_browser

    key = "doctor-live-probe"
    try:
        browser, error = launch_chromium(key, ephemeral=True, timeout=timeout)
    finally:
        stop_browser(key)
    if browser is None:
        return (False, error or "launch failed")
    return (True, "launched + CDP ready + stopped")


def _probe_mcp_server(name: str, config: dict, timeout: float):
    """initialize + tools/list against one configured MCP server."""
    from hermes_cli.mcp_config import _probe_single_server

    # The probe's own redaction shortens or cuts up a token, and the rest no longer matches the whole value.
    def mask(text: str) -> str:
        # pydantic leaves out the middle of the server's reply it quotes, so the reply is not shown at all.
        return mask_credentials(re.sub("input_value=.*", "input_value=[REDACTED]", text), *_mcp_server_secrets(config))

    return _probe_single_server(name, config, connect_timeout=timeout, mask=mask)


# ── Per-backend probes. Each returns a ProbeResult; _run_one's catch-all handles crashes. ──

def _classify_http(name: str, resp, key_hint: str) -> ProbeResult:
    code = getattr(resp, "status_code", None)
    if code is not None and 200 <= code < 300:
        return ProbeResult(name, "pass", f"(HTTP {code})")
    return ProbeResult(name, "fail", f"(HTTP {code} — check {key_hint})" if code in (401, 403) else f"(HTTP {code})")


def _self_hosted(configured: object, probe_url: str) -> str:
    """The skip detail when *configured* names another host than the vendor's: the key belongs to that
    server, so it must not be sent to the vendor. "" when the probe applies."""
    url = str(configured or "").strip()
    try:
        same = not url or urlsplit(url).hostname == urlsplit(probe_url).hostname
    except ValueError:
        same = False
    return "" if same else "(self-hosted endpoint configured; the vendor probe does not apply)"


def _keyed_probe(name: str, url: str, env_var: str, scheme: str, timeout: float) -> ProbeResult:
    """Metadata GET authenticated by one env var (never a generation call)."""
    key = os.getenv(env_var, "").strip()
    if not key:
        return ProbeResult(name, "skip", "(not configured)")
    if name in _KEYED_URL_ENV and (detail := _self_hosted(os.getenv(_KEYED_URL_ENV[name]), url)):
        return ProbeResult(name, "skip", detail)
    resp = _http_get(url, headers={"Authorization": f"{scheme} {key}"}, timeout=timeout)
    return _classify_http(name, resp, env_var)


def _probe_browser(timeout: float) -> ProbeResult:
    if not _browser_available():
        return ProbeResult("Browser", "skip", "(not configured)")
    ok, detail = _launch_browser_probe(timeout)
    return ProbeResult("Browser", "pass" if ok else "fail", f"({detail})")


def _speech_has_key(kind: str, provider: str, env_var: str) -> bool:
    """Whether speech itself finds a key: config, env and credential pool count, and a local
    OpenAI-compatible transcription server needs none."""
    if provider != "openai":
        from tools.tool_backend_helpers import resolve_provider_secret
        return bool(resolve_provider_secret(env_var, provider))
    if kind == "tts":
        from speech.synthesis.openai_compatible import _has_openai_audio_backend
        return _has_openai_audio_backend()
    from speech.transcription.transcriber import _openai_audio_unavailable_reason
    return _openai_audio_unavailable_reason() is None


def _probe_audio(kind: str, config: dict, timeout: float) -> ProbeResult:
    """Shared TTS/STT metadata probe (voices/models list GET only)."""
    name = kind.upper()
    provider = (((config.get(kind) or {}).get("provider")) or "").strip().lower()
    if provider in _LOCAL_AUDIO_PROVIDERS:
        return ProbeResult(name, "skip", f"(provider '{provider or 'local'}' — no remote backend to probe)")
    if provider not in _AUDIO_PROBES:
        return ProbeResult(name, "skip", f"(provider '{provider}' — no live probe implemented)")
    url, env_var, scheme = _AUDIO_PROBES[provider]
    section = (config.get(kind) or {}).get(provider)
    # Groq transcription reads GROQ_BASE_URL only; a ``stt.groq.base_url`` changes nothing there.
    base_url = section.get("base_url") if isinstance(section, dict) and provider != "groq" else None
    base_url = str(base_url or "").strip()
    skip = _self_hosted(base_url or os.getenv(_AUDIO_URL_ENV.get((kind, provider), ""), ""), url)
    if skip and not base_url and (kind, provider) == ("tts", "openai"):
        skip = _STREAMED_ONLY
    key = os.getenv(env_var, "").strip()
    if not (_speech_has_key(kind, provider, env_var) if skip else key):
        return ProbeResult(name, "warn", f"(provider '{provider}' configured but {env_var} is not set)")
    if skip:
        return ProbeResult(name, "skip", f"({provider}) {skip}")
    headers = {"xi-api-key": key} if scheme == "xi" else {"Authorization": f"Bearer {key}"}
    result = _classify_http(name, _http_get(url, headers=headers, timeout=timeout), env_var)
    result.detail = f"({provider}) {result.detail}"
    return result


# ── Orchestration ──

_REPORTERS = {"pass": check_ok, "warn": check_warn, "fail": check_fail}


def _live_probe_secrets() -> list[str]:
    """Read the registered probes' keys with the same normalization as their requests."""
    specs = (*_KEYED_PROBES.values(), *_AUDIO_PROBES.values())
    return [os.getenv(env_var, "").strip() for _, env_var, _ in specs]


def _leaves(node: Any) -> list[str]:
    if isinstance(node, (dict, list)):
        return [leaf for child in (node.values() if isinstance(node, dict) else node) for leaf in _leaves(child)]
    return [] if node is None else [str(node)]


def _without_scheme(url: str) -> str:
    return re.sub(r"^[a-zA-Z][\w+.-]*://", "", url)


def _mcp_server_secrets(config: Any) -> list[str]:
    """Every value of one server entry that its errors may quote, resolved as the probe resolves them.

    A token in the URL looks like any other path segment or query value, so all of those count;
    ``format_probe_error`` leaves short ones such as ``/mcp`` readable. Scheme and host are not in the list."""
    if not isinstance(config, dict):
        return []
    from hermes_cli.mcp_config import _ENV_VAR_PATTERN, _resolve_mcp_server_config
    config = _resolve_mcp_server_config(config)

    def text(value: str) -> str:
        return _ENV_VAR_PATTERN.sub(" ", value)  # still a reference: unset, and the error has to name it

    headers, oauth, cert = map(config.get, ("headers", "oauth", "client_cert"))
    if isinstance(headers, dict):  # media types are no credentials, and an error names the expected ones
        headers = {name: value for name, value in headers.items() if str(name).lower() not in ("accept", "content-type")}
    values = [part for leaf in _leaves([headers, *map(config.get, ("identity_header", "env", "args")),
                                        oauth.get("client_secret") if isinstance(oauth, dict) else None,
                                        cert[2:] if isinstance(cert, list) else None])  # [cert, key, passphrase]
              for part in credential_parts(text(leaf))]
    url, _, fragment = _without_scheme(text(str(config.get("url") or "")).strip()).partition("#")
    location, _, query = url.partition("?")
    authority, *segments = location.split("/")
    userinfo, _, host = authority.rpartition("@")
    user, _, password = userinfo.partition(":")
    name, _, port = host.partition(":")
    if not userinfo and len(port) > 5 and not host.startswith("["):  # no port is longer
        host, password = name, port  # a "/", "?" or "#" in the password ended the authority early
    # The second split finds the token of a URL inside a value, which a server can repeat on its own.
    pairs = [pair.partition("=") for pair in (*query.split("&"), *fragment.split("&"),
                                              *re.split("[?#&]", f"{query}&{fragment}"))]
    # A bare token can end in base64 padding, so a pair without a value counts as a token.
    values += [*segments, userinfo, user, password,
               *(part for name, _, value in pairs for part in (value, value.rstrip("=") or name))]
    # A path such as /composio on mcp.composio.dev or an Origin header must not hide the host.
    return [value for value in (*values, *map(unquote, values)) if _without_scheme(value) not in host]


def _report(result: ProbeResult, issues: list[str]) -> None:
    reporter = _REPORTERS.get(result.status)
    if reporter is None:  # skip
        check_info(f"{result.name} {result.detail} — skipped")
        return
    reporter(result.name, result.detail)
    if result.status == "fail":
        issues.append(f"Live probe failed: {result.name} {result.detail}")


def _run_one(name: str, fn: Callable[[], ProbeResult], issues: list[str],
             secrets: Callable[[], Iterable[str]] = tuple) -> ProbeResult:
    """Run one probe with a catch-all so a crash never kills doctor. *secrets* gives the credentials
    this probe used beyond the registered keys; it is read after a failure, once the probe loaded ``.env``."""
    try:
        result = fn()
    except TimeoutError as exc:
        result = ProbeResult(name, "fail", f"(timed out: {format_probe_error(exc, *_live_probe_secrets(), *secrets())})")
    except Exception as exc:
        msg = format_probe_error(exc, *_live_probe_secrets(), *secrets())
        # Not msg: masking can remove the word. An MCP server's own output says nothing about a timeout.
        reason = (str(exc) or type(exc).__name__).partition("\nThe server wrote:\n")[0]
        timed_out = "time" in reason.lower()
        result = ProbeResult(name, "fail", f"(timed out: {msg})" if timed_out else f"({msg})")
    _report(result, issues)
    return result


def run_live_checks(issues: list[str]) -> list[ProbeResult]:
    """Run one bounded, read-only probe per configured tool backend — sequential by design (predictable output
    ordering). Appends a remediation line to ``issues`` per failed probe; skipped backends never append."""
    from hermes_cli.config import load_config_readonly
    from tools.mcp.models import mcp_server_enabled
    config = load_config_readonly()
    try:
        timeout = float((config.get("doctor") or {}).get("live_probe_timeout", DEFAULT_PROBE_TIMEOUT))
    except (TypeError, ValueError):
        timeout = DEFAULT_PROBE_TIMEOUT
    timeout = max(1.0, timeout)
    _section("Live Backend Probes (opt-in, real calls)")
    results: list[ProbeResult] = [
        _run_one(name, lambda n=name, spec=spec: _keyed_probe(n, *spec, timeout), issues)
        for name, spec in _KEYED_PROBES.items()
    ]
    results.append(_run_one("Browser", lambda: _probe_browser(timeout), issues))
    servers = config.get("mcp_servers") or {}
    if isinstance(servers, dict) and servers:
        for name in sorted(servers):
            def _probe(n=name, e=servers[name]) -> ProbeResult:
                if not isinstance(e, dict):
                    return ProbeResult(f"MCP: {n}", "skip", "(malformed config entry)")
                if not mcp_server_enabled(e):
                    return ProbeResult(f"MCP: {n}", "skip", "(turned off)")
                return ProbeResult(f"MCP: {n}", "pass", f"({len(_probe_mcp_server(n, e, timeout))} tool(s))")
            results.append(_run_one(f"MCP: {name}", _probe, issues, lambda e=servers[name]: _mcp_server_secrets(e)))
    else:
        results.append(ProbeResult("MCP", "skip", "(no servers configured)"))
        _report(results[-1], issues)
    for kind in ("tts", "stt"):
        results.append(_run_one(kind.upper(), lambda k=kind: _probe_audio(k, config, timeout), issues))
    return results


def maybe_run_live_checks(args, issues: list[str]):
    """Called from ``run_doctor`` after the static checks; no-op (None) unless ``--live`` was passed.
    A crash anywhere in the live subsystem must never break doctor."""
    if not getattr(args, "live", False):
        return None
    try:
        return run_live_checks(issues)
    except Exception as exc:  # catch-all: doctor must survive
        check_warn("Live backend probes crashed", f"({format_probe_error(exc, *_live_probe_secrets())})")
        return None
