"""API connectivity probes for ``hermes doctor`` (split out of ``doctor.py``).

Every probe is a pure function: one HTTP/SDK call returning a ``ProbeResult`` with the row(s) to
print and issue strings to append. No printing inside workers — the caller prints in submission order.
"""

from __future__ import annotations

from pm import install_hint
import concurrent.futures
import errno
import functools
import os
import socket
from typing import NamedTuple
from urllib.parse import urlsplit

from hermes_cli.colors import Colors, color
from hermes_cli.version_info import hermes_user_agent
from hermes_constants import OPENROUTER_MODELS_URL
from utils import base_url_host_matches, base_url_hostname, normalize_proxy_env_vars

_APIKEY_PROVIDERS_CACHE: list | None = None


class ProbeResult(NamedTuple):
    label: str
    lines: list  # [(glyph, label, detail)]
    issues: list


_GLYPH = {"ok": ("✓", Colors.GREEN), "warn": ("⚠", Colors.YELLOW), "fail": ("✗", Colors.RED)}


def _row(name: str, status: str, detail: str = "", issues: list | None = None, label: str | None = None) -> ProbeResult:
    glyph, col = _GLYPH[status]
    return ProbeResult(name, [(color(glyph, col), name if label is None else label, color(detail, Colors.DIM) if detail else "")],
                       list(issues or []))


def _skip(name: str) -> ProbeResult:
    return ProbeResult(name, [], [])


def _has_healthy_oauth_fallback_for_apikey_provider(provider_label: str) -> bool:
    """True when a failed direct API-key probe is non-blocking because the same provider family's OAuth
    runtime path is already healthy: the failed row is still shown, but not promoted into the summary."""
    getter = {"minimax": "get_minimax_oauth_auth_status", "xai": "get_xai_oauth_auth_status"}.get((provider_label or "").strip().lower())
    if not getter:
        return False
    try:
        from hermes_cli import auth
        return bool((getattr(auth, getter)() or {}).get("logged_in"))
    except Exception:
        return False


def _build_apikey_providers_list() -> list:
    """Build the API-key provider health-check list once and cache it.

    Tuple format: (name, env_vars, default_url, base_env, supports_models_endpoint). Base list augmented
    with any ProviderProfile with auth_type="api_key" not already present — adding
    plugins/model-providers/<name>/ is sufficient to get into doctor.
    """
    _static = [
        ("Z.AI / GLM",      ("GLM_API_KEY", "ZAI_API_KEY", "Z_AI_API_KEY"), "https://api.z.ai/api/paas/v4/models", "GLM_BASE_URL", True),
        ("Kimi / Moonshot",  ("KIMI_API_KEY",),                              "https://api.moonshot.ai/v1/models",   "KIMI_BASE_URL", True),
        ("StepFun Step Plan", ("STEPFUN_API_KEY",),                          "https://api.stepfun.ai/step_plan/v1/models", "STEPFUN_BASE_URL", True),
        ("Kimi / Moonshot (China)", ("KIMI_CN_API_KEY",),                    "https://api.moonshot.cn/v1/models",   None, True),
        ("Arcee AI",         ("ARCEEAI_API_KEY",),                           "https://api.arcee.ai/api/v1/models",  "ARCEE_BASE_URL", True),
        ("GMI Cloud",        ("GMI_API_KEY",),                               "https://api.gmi-serving.com/v1/models", "GMI_BASE_URL", True),
        ("DeepSeek",         ("DEEPSEEK_API_KEY",),                          "https://api.deepseek.com/v1/models",  "DEEPSEEK_BASE_URL", True),
        ("Hugging Face",     ("HF_TOKEN",),                                  "https://router.huggingface.co/v1/models", "HF_BASE_URL", True),
        ("NVIDIA NIM",       ("NVIDIA_API_KEY",),                            "https://integrate.api.nvidia.com/v1/models", "NVIDIA_BASE_URL", True),
        ("Alibaba/DashScope", ("DASHSCOPE_API_KEY",),                        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/models", "DASHSCOPE_BASE_URL", True),
        # MiniMax global: /v1 endpoint supports /models.
        ("MiniMax",          ("MINIMAX_API_KEY",),                           "https://api.minimax.io/v1/models",    "MINIMAX_BASE_URL", True),
        # MiniMax CN: /v1 endpoint does NOT support /models (returns 404).
        ("MiniMax (China)",  ("MINIMAX_CN_API_KEY",),                        "https://api.minimaxi.com/v1/models",  "MINIMAX_CN_BASE_URL", False),
        ("Vercel AI Gateway", ("AI_GATEWAY_API_KEY",),                       "https://ai-gateway.vercel.sh/v1/models", "AI_GATEWAY_BASE_URL", True),
        ("Kilo Code",        ("KILOCODE_API_KEY",),                          "https://api.kilo.ai/api/gateway/models", "KILOCODE_BASE_URL", True),
        ("OpenCode Zen",     ("OPENCODE_ZEN_API_KEY",),                      "https://opencode.ai/zen/v1/models",  "OPENCODE_ZEN_BASE_URL", True),
        # OpenCode Go has no shared /models endpoint; skip the health check.
        ("OpenCode Go",      ("OPENCODE_GO_API_KEY",),                       None,                                  "OPENCODE_GO_BASE_URL", False),
    ]
    _known_names = {t[0] for t in _static}
    # Providers with a dedicated health check (custom headers/auth): skip their pluggable profiles so
    # the generic Bearer loop doesn't run a duplicate, broken check (Anthropic needs x-api-key).
    _dedicated_canonical = {"anthropic", "openrouter", "bedrock"}
    # Canonical profile names of the static rows, so profiles without a display_name don't duplicate.
    _known_canonical = {
        "zai", "kimi-coding", "stepfun", "kimi-coding-cn", "arcee", "gmi", "deepseek", "huggingface", "nvidia",
        "alibaba", "minimax", "minimax-cn", "ai-gateway", "kilocode", "opencode-zen", "opencode-go",
    } | _dedicated_canonical
    try:
        from providers import list_providers
        from providers.base import ProviderProfile as _PP
        try:
            from hermes_cli.providers import normalize_provider as _normalize_provider
        except Exception:  # pragma: no cover - normalization is best-effort
            def _normalize_provider(_name: str) -> str:
                return (_name or "").strip().lower()
        for _pp in list_providers():
            if not isinstance(_pp, _PP) or _pp.auth_type != "api_key" or not _pp.env_vars:
                continue
            _label = _pp.display_name or _pp.name
            if _label in _known_names or _pp.name in _known_canonical:
                continue
            if {_normalize_provider(a) for a in (_pp.name, *(_pp.aliases or ()))} & _dedicated_canonical:
                continue
            # Key vars vs base-URL vars: the first found value goes out as Authorization: Bearer, never a URL.
            _is_url = lambda v: v.endswith("_BASE_URL") or v.endswith("_URL")
            _key_vars = tuple(v for v in _pp.env_vars if not _is_url(v))
            if not _key_vars:
                continue
            _base_var = next((v for v in _pp.env_vars if _is_url(v)), None)
            _models_url = (_pp.models_url or (_pp.base_url.rstrip("/") + "/models")) if _pp.base_url else None
            _static.append((_label, _key_vars, _models_url, _base_var, getattr(_pp, "supports_health_check", True)))
    except Exception:
        pass
    return _static


# HTTP status -> (detail, issue) for the OpenRouter probe; anything else is a generic HTTP failure.
_OPENROUTER_STATUS = {
    401: ("(invalid API key)", "Check OPENROUTER_API_KEY in .env"),
    402: ("(out of credits — payment required)",
          "OpenRouter account has insufficient credits. "
          "Fix: run 'hermes config set model.provider <provider>' "
          "to switch providers, or fund your OpenRouter account "
          "at https://openrouter.ai/settings/credits"),
    429: ("(rate limited)", "OpenRouter rate limit hit — consider switching to a different provider or waiting"),
}


def _probe_openrouter() -> ProbeResult:
    name = "OpenRouter API"
    from hermes_cli.auth_openrouter import resolve_openrouter_api_key
    key = resolve_openrouter_api_key()  # a `hermes auth add openrouter` key lives in the pool, not the env
    if not key:
        return _row(name, "warn", "(not configured)")
    try:
        import httpx
        r = httpx.get(OPENROUTER_MODELS_URL, headers={"Authorization": f"Bearer {key}"}, timeout=10)
    except Exception as e:
        return _row(name, "fail", f"({e})", ["Check network connectivity"])
    if r.status_code == 200:
        return _row(name, "ok")
    detail, issue = _OPENROUTER_STATUS.get(r.status_code, (f"(HTTP {r.status_code})", None))
    return _row(name, "fail", detail, [issue] if issue else None)


def _anthropic_probe_base() -> str:
    """The base URL native-Anthropic traffic really goes to, in the runtime's order: a trusted config
    ``model.base_url`` (provider anthropic), then the ``ANTHROPIC_BASE_URL`` the env pool rows carry."""
    from hermes_cli.config import get_env_value_prefer_dotenv
    from hermes_cli.runtime_provider import _anthropic_cfg_base_url
    env_base = get_env_value_prefer_dotenv("ANTHROPIC_BASE_URL") or ""
    return (_anthropic_cfg_base_url(_model_cfg()) or env_base).strip().rstrip("/")


def _anthropic_gateway_key(base: str, key: str) -> str:
    """The key chat sends to a non-anthropic.com *base*, or "" where chat refuses the route: a
    ``providers:`` entry owning ``model.base_url`` supplies its own key, Foundry never gets the
    Anthropic token (``runtime_provider._anthropic_env_runtime`` / ``anthropic_foundry_key``)."""
    from hermes_cli.runtime_provider import _owned_url_credential, anthropic_foundry_key
    declared, owned = _owned_url_credential(base, _model_cfg(), "anthropic")
    if declared:
        return str((owned() if callable(owned) else owned) or "")
    return anthropic_foundry_key(_model_cfg(), base) if base_url_host_matches(base, "azure.com") else key


def _is_anthropic_error_400(r) -> bool:
    """A 400 proves route + auth only when the Messages API itself sent it (``{"type": "error",
    "error": {...}}``); a proxy's HTML "Bad Host" 400 never reached Anthropic at all."""
    try:
        body = r.json()
    except ValueError:
        return False
    return r.status_code == 400 and isinstance(body, dict) and body.get("type") == "error" and isinstance(body.get("error"), dict)


def _probe_anthropic_gateway(name: str, base: str, key: str) -> ProbeResult:
    """The runtime posts to <base>/v1/messages there and gateways commonly have no GET /v1/models
    (#66756); probing api.anthropic.com instead 401s a gateway token as "invalid API key" (#143023).
    *key* is already the one chat sends to *base* (:func:`_anthropic_gateway_key`)."""
    host = urlsplit(base).hostname or base
    if not key:
        return _row(name, "fail", f"(no key configured for {host})")
    r = _anthropic_messages_probe(base, key)
    if r.status_code == 200 or _is_anthropic_error_400(r):
        return _row(name, "ok", f"({host})")
    if r.status_code in (401, 403):
        return _row(name, "fail", f"({host} rejected the key: HTTP {r.status_code})")
    return _row(name, "warn", f"(couldn't verify {host}: HTTP {r.status_code})")


def _probe_anthropic() -> ProbeResult:
    name = "Anthropic API"
    from hermes_cli.auth import get_anthropic_key
    from agent.anthropic_endpoints import _is_third_party_anthropic_endpoint
    key = get_anthropic_key()
    base = _anthropic_probe_base()
    try:
        import httpx
        if _is_third_party_anthropic_endpoint(base):
            # The route's key may be its owning entry's or Foundry's, with no ANTHROPIC_* key set at all.
            route_key = _anthropic_gateway_key(base, key)
            return _probe_anthropic_gateway(name, base, route_key) if key or route_key else _skip(name)
        if not key:
            return _skip(name)
        from agent.anthropic_adapter import _COMMON_BETAS, _OAUTH_ONLY_BETAS, _CONTEXT_1M_BETA
        from agent.anthropic_credentials import _is_oauth_token
        is_oauth = _is_oauth_token(key)
        headers = {"anthropic-version": "2023-06-01", **({"Authorization": f"Bearer {key}", "anthropic-beta": ",".join(_COMMON_BETAS + _OAUTH_ONLY_BETAS)}
                                                         if is_oauth else {"x-api-key": key})}
        url = "https://api.anthropic.com/v1/models"
        r = httpx.get(url, headers=headers, timeout=10)
        # OAuth subscriptions without 1M context reject with 400 "long context beta is not yet available";
        # retry once with that beta stripped so doctor doesn't falsely report Anthropic as unreachable.
        if is_oauth and r.status_code == 400 and "long context beta" in r.text.lower() and "not yet available" in r.text.lower():
            headers["anthropic-beta"] = ",".join([b for b in _COMMON_BETAS if b != _CONTEXT_1M_BETA] + list(_OAUTH_ONLY_BETAS))
            r = httpx.get(url, headers=headers, timeout=10)
    except Exception as e:
        return _row(name, "warn", f"({e})")
    return _row(name, *{200: ("ok",), 401: ("fail", "(invalid API key)")}.get(r.status_code, ("warn", "(couldn't verify)")))


def _probe_apikey_provider(pname, env_vars, default_url, base_env, supports_health_check) -> ProbeResult:
    key = next((k for k in (os.getenv(ev, "") for ev in env_vars) if k), "")
    if not key:
        return _skip(pname)
    label = pname.ljust(20)
    if not supports_health_check:
        return _row(pname, "ok", "(key configured)", label=label)
    try:
        import httpx
        base, url, headers = _apikey_request(key, base_env, default_url)
        if base.rstrip("/").endswith("/anthropic"):
            # Anthropic-only gateway (no OpenAI-compat sibling, so no /models): probe the route the runtime uses.
            r = _anthropic_messages_probe(base, key)
            if _is_anthropic_error_400(r):  # still proves route + auth (#66756)
                return _row(pname, "ok", label=label)
            if r.status_code == 403:
                return _row(pname, "fail", "(access denied)", [f"Check {env_vars[0]} in .env"], label=label)
        else:
            r = httpx.get(url, headers=headers, timeout=10)
        if pname == "Alibaba/DashScope" and not base and r.status_code == 401:
            r = httpx.get("https://dashscope.aliyuncs.com/compatible-mode/v1/models", headers=headers, timeout=10)
    except Exception as e:
        return _row(pname, "warn", f"({e})", label=label)
    if r.status_code == 401:
        return _row(pname, "fail", "(invalid API key)", [f"Check {env_vars[0]} in .env"], label=label)
    return _row(pname, "ok", label=label) if r.status_code == 200 else _row(pname, "warn", f"(HTTP {r.status_code})", label=label)


def _anthropic_messages_probe(base: str, key: str):
    """POST ``<base>/v1/messages`` with ``max_tokens=1`` exactly as the Anthropic adapter would: same
    auth family (Bearer for Azure Foundry, else x-api-key) and the same ``api-version`` query. Azure
    Foundry's ``/anthropic`` route 404s on ``GET /models`` even when chat works (#66756)."""
    import httpx
    from agent.anthropic_adapter import _base_client_kwargs
    from agent.anthropic_endpoints import _requires_bearer_auth
    normalized, kwargs = _base_client_kwargs(base, None)
    auth = {"Authorization": f"Bearer {key}"} if _requires_bearer_auth(normalized) else {"x-api-key": key}
    headers = {"anthropic-version": "2023-06-01", "User-Agent": hermes_user_agent(), **auth}
    # The adapter merges the route's custom_providers[].extra_headers last (Cloudflare Access service
    # tokens and the like); without them a protected gateway 403s doctor while chat works.
    from hermes_cli.config import get_custom_provider_extra_headers
    headers.update(get_custom_provider_extra_headers(base))
    model = str(_model_cfg().get("default") or "").strip() or "claude-sonnet-4-5"
    body = {"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "ping"}]}
    return httpx.post(normalized + "/v1/messages", headers=headers, params=kwargs.get("default_query"), json=body, timeout=10)


def _model_cfg() -> dict:
    try:
        from hermes_cli.config import load_config_readonly
        model_cfg = (load_config_readonly() or {}).get("model")
    except Exception:
        return {}
    return model_cfg if isinstance(model_cfg, dict) else {}


def bedrock_is_configured_provider() -> bool:
    """True when Bedrock (or an alias) is ``model.provider`` or an entry of the fallback chain. The doctor then
    keeps boto3's EC2 metadata lookup: on an instance-role host that is where the Bedrock credential comes from
    (#153434), and the Bedrock probe runs whether Bedrock is the primary or only a fallback."""
    from hermes_cli.config import load_config_readonly
    from hermes_cli.fallback_config import get_fallback_chain
    from hermes_cli.providers import normalize_provider
    config = load_config_readonly() or {}
    model_cfg = config.get("model") if isinstance(config.get("model"), dict) else {}
    providers = [str(model_cfg.get("provider") or "").strip(), *(e["provider"] for e in get_fallback_chain(config))]
    return any(normalize_provider(p) == "bedrock" for p in providers if p)


def _apikey_request(key: str, base_env, default_url) -> tuple:
    """(effective base, models URL, headers) for a generic Bearer-auth probe, with the per-vendor rewrites."""
    base = os.getenv(base_env, "") if base_env else ""
    # Azure Foundry's base URL is per-resource and normally lives in config (model.base_url), not the env var.
    if not base and base_env == "AZURE_FOUNDRY_BASE_URL" and str(_model_cfg().get("provider") or "").strip().lower() == "azure-foundry":
        base = str(_model_cfg().get("base_url") or "").strip()
    # Kimi Code keys (sk-kimi-) → api.kimi.com/coding/v1 (OpenAI-compat surface exposing /models).
    if not base and key.startswith("sk-kimi-"):
        base = "https://api.kimi.com/coding/v1"
    # Anthropic-compat endpoints (/anthropic, api.kimi.com/coding sans /v1) lack /models — use the OpenAI-compat /v1 surface.
    if base and base.rstrip("/").endswith("/anthropic"):
        from agent.auxiliary_client import _to_openai_base_url
        base = _to_openai_base_url(base)
    if base_url_host_matches(base, "api.kimi.com") and base.rstrip("/").endswith("/coding"):
        base = base.rstrip("/") + "/v1"
    url = (base.rstrip("/") + "/models") if base else default_url
    headers = {"Authorization": f"Bearer {key}", "User-Agent": hermes_user_agent()}
    if base_url_host_matches(base, "api.kimi.com"):
        headers["User-Agent"] = "claude-code/0.1.0"
    # Google's Generative Language API rejects ``Authorization: Bearer <api-key>`` with 401
    # ACCESS_TOKEN_TYPE_UNSUPPORTED (reserved for OAuth 2 tokens); plain keys use ``x-goog-api-key``.
    if url and (base_url_host_matches(url, "generativelanguage.googleapis.com")
                or base_url_host_matches(url, "aiplatform.googleapis.com")):
        from agent.gemini_urls import is_vertex_express_base_url, normalize_gemini_base_url
        root = url.rsplit("/models", 1)[0]
        if base_url_host_matches(url, "generativelanguage.googleapis.com") or is_vertex_express_base_url(root):
            # Normalize guarantees the version segment and completes an explicitly configured express
            # aiplatform base to the publishers form; the key itself never decides the surface — AQ.
            # keys exist for both AI Studio and Vertex express mode (#115306). The OAuth Vertex
            # ``…/endpoints/openapi`` base is OpenAI-compatible and stays exactly as configured.
            url = normalize_gemini_base_url(root) + "/models"
            headers.pop("Authorization", None)
            headers["x-goog-api-key"] = key
    return base, url, headers


def _probe_bedrock() -> ProbeResult:
    """Probe the Bedrock **control** plane (``bedrock:ListFoundationModels``).

    The row says which plane it checked, because a green tick here does not mean inference works: the
    reporter of #87195 read this row as healthy while every request to the configured runtime endpoint
    came back 401. ``_probe_bedrock_runtime`` below covers the data plane.
    """
    name = "AWS Bedrock"
    try:
        from agent.bedrock_adapter import has_aws_credentials, resolve_aws_auth_env_var, resolve_bedrock_region
    except ImportError:
        return _skip(name)
    if not has_aws_credentials():
        return _skip(name)
    auth_var, region, label = resolve_aws_auth_env_var(), resolve_bedrock_region(), name.ljust(20)
    try:
        import boto3
        from botocore.config import Config as _BotoConfig
        # Trim retries so a transient failure doesn't pad the doctor run by 30+ seconds.
        client = boto3.client("bedrock", region_name=region, config=_BotoConfig(connect_timeout=5, read_timeout=10, retries={"max_attempts": 1}))
        n = len(client.list_foundation_models().get("modelSummaries", []))
        return _row(name, "ok", f"({auth_var}, {region}, {n} models, control plane)", label=label)
    except ImportError:
        hint = ("From the Hermes environment, run: "
                f"{install_hint('bedrock')}. "
                "Then restart Hermes.")
        return _row(name, "warn", "(boto3 not installed)", [hint], label=label)
    except Exception as e:
        err_name = type(e).__name__
        return _row(name, "warn", f"({err_name}: {e})", [f"AWS Bedrock: {err_name} — check IAM permissions for bedrock:ListFoundationModels"], label=label)


# Hostname shape of the Bedrock API Key (OpenAI-compatible) endpoint, as written by
# ``hermes_cli/model_setup_flows_bedrock.py``: ``bedrock-mantle.<region>.api.aws``. The region varies, so
# this cannot be a literal host; kept a module constant so a test can point it at a local stand-in, the
# same way ``GITHUB_API_PROBE_URL`` is used by the GitHub-token probe.
_BEDROCK_RUNTIME_HOST_PARTS = ("bedrock-mantle.", ".api.aws")


def _is_bedrock_runtime_url(base_url: str) -> bool:
    prefix, suffix = _BEDROCK_RUNTIME_HOST_PARTS
    host = base_url_hostname(str(base_url or ""))
    return bool(host) and host.startswith(prefix) and host.endswith(suffix)


def _configured_bedrock_runtime() -> tuple:
    """``(base_url, key_var)`` when inference is routed at the Bedrock API Key endpoint, else ``("", "")``.

    The Bedrock API Key flow saves itself as ``model.provider: custom:bedrock-mantle`` with the endpoint
    and ``key_env`` under ``providers.bedrock-mantle``, so the host has to be read from config rather than
    from an env var. An explicit ``model.base_url`` pointed at the same host wins, because that is the URL
    the runtime will call.
    """
    try:
        from hermes_cli.config import load_config_readonly
        from hermes_cli.providers import resolve_custom_provider, resolve_user_provider
        cfg = load_config_readonly() or {}
    except Exception:
        return "", ""
    if not isinstance(cfg, dict):
        return "", ""
    model_cfg = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    provider = str(model_cfg.get("provider") or "").strip().lower().removeprefix("custom:")
    pdef = None
    if provider:
        try:
            pdef = (resolve_user_provider(provider, cfg.get("providers") or {})
                    or resolve_custom_provider(provider, cfg.get("custom_providers")))
        except Exception:
            pdef = None
    base = str(model_cfg.get("base_url") or "").strip() or (str(getattr(pdef, "base_url", "") or "").strip())
    if not _is_bedrock_runtime_url(base):
        return "", ""
    # The setup flow always writes key_env: AWS_BEARER_TOKEN_BEDROCK, so that is the fallback when the
    # route came from a bare model.base_url with no providers: entry behind it.
    key_var = next((v for v in (getattr(pdef, "api_key_env_vars", ()) or ()) if v), "") or "AWS_BEARER_TOKEN_BEDROCK"
    return base, key_var


def _probe_bedrock_runtime() -> ProbeResult:
    """Probe the Bedrock endpoint the agent is actually configured to call (#87195).

    ``_probe_bedrock`` above checks the control plane, which stays green while every inference request
    401s — that is the whole defect. The Bedrock API Key route is OpenAI-compatible, so ``GET
    <base>/models`` verifies the data plane's auth without billing an inference call. Measured against
    ``bedrock-mantle.us-east-1.api.aws/v1`` and ``…us-east-2…`` on 2026-09-25 (identical answers): no
    auth header returns 401 ``invalid_api_key`` "Missing 'authorization' or 'x-api-key' header"
    (x-amzn-RequestId ``req_dbpbb4byxg2q3rof2fwgbiz4b7df3raj7lyftrgojjkos2prgrlq``), and a bad token
    returns 401 ``invalid_api_key`` "Invalid bearer token"
    (``req_q6kzumhrytxyn77vapjvsrulqch5humhe5fcfch72fdz7kun6qfq``).

    Skipped unless the active config routes there, so the row never appears for SigV4/Converse users —
    the data plane has no free list call on that route, and guessing would cost the user an inference.
    """
    name = "AWS Bedrock runtime"
    label = name.ljust(20)
    base, key_var = _configured_bedrock_runtime()
    if not base:
        return _skip(name)
    key = os.getenv(key_var, "")
    if not key:
        return _row(name, "warn", f"({key_var} not set for {base})",
                    [f"AWS Bedrock runtime: {base} is the configured route but {key_var} is not set"], label=label)
    try:
        import httpx
        r = httpx.get(base.rstrip("/") + "/models", timeout=10,
                      headers={"Authorization": f"Bearer {key}", "User-Agent": hermes_user_agent()})
    except Exception as e:
        return _row(name, "warn", f"({e})", ["Check network connectivity"], label=label)
    if r.status_code == 200:
        return _row(name, "ok", f"({key_var}, {base})", label=label)
    if r.status_code in (401, 403):
        return _row(name, "fail", f"(HTTP {r.status_code} — {key_var} rejected by {base})",
                    [f"{key_var} is rejected by {base}. The AWS Bedrock row above only proves "
                     "bedrock:ListFoundationModels works on the control plane, not that inference does"], label=label)
    return _row(name, "warn", f"(HTTP {r.status_code} from {base})", label=label)


def _probe_azure_entra() -> ProbeResult:
    """Probe Azure Foundry Entra ID auth, parallel to ``_probe_bedrock``.

    Skipped unless the active config has ``model.provider: azure-foundry`` AND ``model.auth_mode: entra_id``
    — we don't probe the token-service / CLI chain for plain API-key Azure. Bounded by a 10s timeout.
    """
    name = "Azure Foundry (Entra ID)"
    label = name.ljust(28)
    try:
        from hermes_cli.config import load_config
        cfg = load_config()
        model_cfg = cfg.get("model") if isinstance(cfg, dict) else {}
        if not isinstance(model_cfg, dict):
            return _skip(name)
        if [str(model_cfg.get(k) or "").strip().lower() for k in ("provider", "auth_mode")] != ["azure-foundry", "entra_id"]:
            return _skip(name)
    except Exception:
        return _skip(name)
    try:
        from agent.azure_identity_adapter import (
            EntraIdentityConfig, SCOPE_AI_AZURE_DEFAULT, describe_active_credential, has_azure_identity_installed,
        )
    except Exception as exc:
        return _row(name, "warn", f"(adapter import failed: {exc})", [f"Azure Foundry adapter import failed: {exc}"], label=label)
    if not has_azure_identity_installed():
        return _row(name, "warn", "(azure-identity not installed)", ["From the Hermes environment, run: "
                     f"{install_hint('azure-identity')}. "
                     "Then restart Hermes."], label=label)
    entra_cfg = model_cfg.get("entra") or {}
    scope = (str(entra_cfg.get("scope") or "").strip() if isinstance(entra_cfg, dict) else "") or SCOPE_AI_AZURE_DEFAULT
    info = describe_active_credential(config=EntraIdentityConfig(scope=scope), timeout_seconds=10.0)
    if info.get("ok"):
        tag = ", ".join(info.get("env_sources") or []) or "default credential chain"
        return _row(name, "ok", f"({tag}, scope={scope})", label=label)
    err = info.get("error") or "credential chain exhausted"
    hint = info.get("hint") or "Run `az login`, set AZURE_TENANT_ID/AZURE_CLIENT_ID/AZURE_CLIENT_SECRET, or attach a managed identity to this VM."
    return _row(name, "warn", f"({err})", [f"Azure Foundry Entra: {err}. {hint}"], label=label)


def _load_network_config() -> dict:
    try:
        from hermes_cli.config import load_config_readonly
        net = (load_config_readonly() or {}).get("network")
    except Exception:
        return {}
    return net if isinstance(net, dict) else {}


def _tcp_connect(sockaddr, timeout: float) -> None:
    """Open + close one IPv6 TCP connection; raises OSError (TimeoutError on a dead route)."""
    with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(sockaddr)


_IPV6_PROBE_TIMEOUT = 2.0


def _probe_ipv6_path() -> ProbeResult:
    """Dead-IPv6-route detector (#114265): an advertised AAAA path that only times out makes every
    serial connect burn its full timeout before IPv4 answers. Name the remedy instead of stalling."""
    name = "IPv6 route"
    if _load_network_config().get("force_ipv4"):
        return _skip(name)  # IPv6 is never dialled
    host = urlsplit(OPENROUTER_MODELS_URL).hostname
    try:
        infos = socket.getaddrinfo(host, 443, socket.AF_INET6, socket.SOCK_STREAM)
    except OSError:
        infos = []
    if not infos:
        return _skip(name)  # no AAAA record / no IPv6 resolver: nothing to test
    try:
        _tcp_connect(infos[0][4], _IPV6_PROBE_TIMEOUT)
    except TimeoutError:
        remedy = "set `network.force_ipv4: true` in config.yaml (or fix the IPv6 route)"
        return _row(name, "warn", f"(IPv6 route to {host} advertised but dead: connect timed out after "
                    f"{_IPV6_PROBE_TIMEOUT:g}s — {remedy})",
                    [f"Dead IPv6 route: every IPv6-first connect stalls before IPv4 answers. Fix: {remedy}"])
    except OSError as e:
        if e.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.EADDRNOTAVAIL):
            return _row(name, "ok", "(no IPv6 route — IPv4 only)")  # fails fast, so no stall
    return _row(name, "ok", f"(IPv6 path to {host} reachable)")  # refused/reset also prove a live path


# /rate_limit is reachable by EVERY token type and does not count against the quota. /user answers
# 403 "Resource not accessible by integration" for App installation tokens (the GITHUB_TOKEN every
# Actions job exports), which would paint a valid token red.
GITHUB_API_PROBE_URL = "https://api.github.com/rate_limit"


def _probe_github_token() -> ProbeResult:
    """Validate a configured ``GITHUB_TOKEN``/``GH_TOKEN`` against api.github.com (#115257).

    A dead PAT in ``.env`` used to fail every git-auth clone with a message that never named the
    token; the resolver now falls through to the gh CLI, and this row tells the user WHICH file
    still carries the stale token so they can remove it.
    """
    name = "GitHub token"
    from hermes_cli.config import get_env_value, load_env
    var = next((v for v in ("GITHUB_TOKEN", "GH_TOKEN") if get_env_value(v)), None)
    if var is None:
        return _skip(name)  # the Skills Hub section already reports gh-CLI / no-token state
    from hermes_cli.doctor import _DHH
    where = f"{_DHH}/.env" if var in load_env() else "the environment"
    try:
        import httpx
        r = httpx.get(GITHUB_API_PROBE_URL, timeout=10, headers={
            "Authorization": f"Bearer {get_env_value(var)}", "User-Agent": hermes_user_agent(),
            "Accept": "application/vnd.github+json"})
    except Exception as e:
        return _row(name, "fail", f"({e})", ["Check network connectivity"])
    if r.status_code == 200:
        return _row(name, "ok", f"({var} from {where} accepted by api.github.com)")
    if r.status_code == 401:
        return _row(name, "fail", f"({var} in {where} rejected by api.github.com — expired or revoked)",
                    [f"{var} in {where} is expired or revoked: remove it (gh CLI login is used instead) or paste a fresh token"])
    return _row(name, "fail", f"(HTTP {r.status_code} from api.github.com)")


def build_probes() -> list:
    """(label, callable) pairs in display order."""
    global _APIKEY_PROVIDERS_CACHE
    if _APIKEY_PROVIDERS_CACHE is None:
        _APIKEY_PROVIDERS_CACHE = _build_apikey_providers_list()
    return [
        ("IPv6 route", _probe_ipv6_path),
        ("OpenRouter API", _probe_openrouter), ("Anthropic API", _probe_anthropic),
        # functools.partial binds each row's args so every callable keeps its own provider.
        *((row[0], functools.partial(_probe_apikey_provider, *row)) for row in _APIKEY_PROVIDERS_CACHE),
        ("AWS Bedrock", _probe_bedrock), ("AWS Bedrock runtime", _probe_bedrock_runtime),
        ("Azure Foundry (Entra ID)", _probe_azure_entra),
        ("GitHub token", _probe_github_token),
    ]


def run_probes(probes: list, *, aws_imds: bool = False) -> list:
    """Run every probe in a thread pool; results in submission order.

    Probes are independent HTTP calls (series cost ~5s wall, 2s of it boto3's IMDS lookup);
    parallel collapses the section to roughly the slowest single probe without changing the output.
    ``aws_imds=True`` keeps boto3's instance-metadata lookup for probes that must see an EC2 role.
    """
    # Disable boto3's EC2 instance-metadata probe (169.254.169.254, multi-second timeout off-EC2). Set on the
    # parent thread before submitting so it never races a worker; has_aws_credentials() already gates on real creds.
    normalize_proxy_env_vars()  # a bracketed-IPv6 NO_PROXY entry ([::1], Clash Verge/mihomo) makes every bare
    # trust_env client a probe builds raise InvalidURL at construction (#118159) — sanitize once, before any
    # worker runs, so no probe ever reports "(Invalid port: :1])" as provider downtime.
    _imds_prev = os.environ.get("AWS_EC2_METADATA_DISABLED")
    if not aws_imds:
        os.environ["AWS_EC2_METADATA_DISABLED"] = "true"
    try:
        # 8 workers is plenty — each probe is one HTTP call plus a TLS handshake.
        with concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="doctor-probe") as ex:
            return [f.result() for f in [ex.submit(fn) for _, fn in probes]]
    finally:
        if _imds_prev is None:
            os.environ.pop("AWS_EC2_METADATA_DISABLED", None)
        else:
            os.environ["AWS_EC2_METADATA_DISABLED"] = _imds_prev
