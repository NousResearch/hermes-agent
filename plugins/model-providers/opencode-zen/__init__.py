"""OpenCode provider profiles (Zen + Go).

Both route api_mode per model in core; these profiles carry the
chat_completions reasoning translations (GLM-5.2, Kimi K2, DeepSeek, Ox Alpha).
"""

from typing import Any, Callable

from agent import reasoning_effort as re_
from hermes_cli.version_info import hermes_user_agent
from providers import register_provider
from providers.base import LazyHeaders, ProviderProfile
from datetime import UTC

# Attribution headers (same values as OpenRouter / Vercel / Fireworks); via
# default_headers so they survive model switches and credential rotation.
_ATTRIBUTION_HEADERS = {
    "HTTP-Referer": "https://hermes-agent.nousresearch.com",
    "X-Title": "Hermes Agent",
    "User-Agent": lambda: hermes_user_agent("HermesAgent"),
}


def _flat_model_name(model: str | None) -> str:
    """Bare OpenCode model ID, tolerating aggregator prefixes."""
    return (model or "").strip().rsplit("/", 1)[-1].lower()


# Version-less DeepSeek ids that still carry the thinking/effort knobs on this wire: the retired
# ``deepseek-reasoner`` alias and the canonical ``deepseek-flash`` (2026-09 Flash refresh), for
# which the Go relay honours the same top-level ``reasoning_effort``/``thinking`` contract.
_THINKING_CAPABLE_IDS: frozenset[str] = frozenset({"deepseek-reasoner", "deepseek-flash"})


def _is_deepseek_thinking_model(model: str | None) -> bool:
    m = _flat_model_name(model)
    return (m.startswith("deepseek-v") and not m.startswith("deepseek-v3")) or m in _THINKING_CAPABLE_IDS


def _is_glm_5_2_model(model: str | None) -> bool:
    """GLM-5.2 across alias spellings (glm-5.2 / glm-5-2 / glm-5p2)."""
    m = _flat_model_name(model)
    return any(token in m for token in ("glm-5.2", "glm-5-2", "glm-5p2"))


def _is_structurally_free_model(model: str | None) -> bool:
    """Structural free-route naming convention (not mutable model-name lists)."""
    if not model:
        return False
    m = str(model).strip().lower()
    return m.endswith(":free") or m.startswith("stealth/") or "/free" in m or m.endswith("-free")


def _go_usage_limit_scope(body: Any, message: str) -> str | None:
    """Return the allowance scope for a Go plan-wall error, or None.

    ``GoUsageLimitError`` is the account's paid subscription allowance (5-hour/weekly/monthly
    window). It blocks paid Go routes sharing that subscription, while independently eligible
    free routes on the same credential remain selectable. Unknown scope stays credential-wide.
    """
    msg = (message or "").lower()
    if "gousagelimiterror" in msg or "go usage limit exceeded" in msg:
        return "go_subscription_paid"
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and "gousagelimit" in str(err.get("type") or "").lower():
            return "go_subscription_paid"
        if "gousagelimit" in str(body.get("type") or "").lower():
            return "go_subscription_paid"
    return None


def _classify_go_error(error, *, status_code, message, body=None, **_):
    """Go answers 429 for two different walls. ``GoUsageLimitError`` is the key's paid
    subscription allowance window (5-hour/weekly/monthly): bench paid subscription routes, but
    keep independently eligible free routes selectable on the same key. "Upstream request failed"
    is one model's upstream throttle: the key still serves every other model."""
    if status_code == 429 and "upstream request failed" in message:
        return {"reason": "upstream_rate_limit", "should_fallback": True}
    scope = _go_usage_limit_scope(body or {}, message)
    if scope is not None:
        return {
            "reason": "billing",
            "retryable": False,
            "should_rotate_credential": True,
            "should_fallback": True,
            "error_context": {"allowance_scope": scope, "allowance_free_exempt": True},
        }
    return None


def _go_allowance_scope_blocks_model(scope: str, model: str | None, free_exempt: bool) -> bool | None:
    """Go paid-subscription allowance blocks non-free routes; free routes stay eligible."""
    if scope in ("go_subscription_paid", "paid_subscription", "subscription_paid"):
        return not _is_structurally_free_model(model)
    return None


def _zen_free_usage_limit_scope(status_code: Any, body: Any, message: str) -> str | None:
    """Return Zen free-allowance scope for a FreeUsageLimitError (429), else None."""
    if status_code != 429:
        return None
    b = body if isinstance(body, dict) else {}
    raw_err = b.get("error")
    err = raw_err if isinstance(raw_err, dict) else {}
    err_type = str(err.get("type") or b.get("type") or "").lower()
    err_msg = str(err.get("message") or "").lower()
    text = f"{(message or '').lower()} {err_msg} {err_type}"
    if "freeusagelimiterror" in text or "free usage limit reached" in text:
        return "zen_free_usage"
    return None


def _classify_zen_error(error, *, status_code, message, body=None, **_):
    """Classify Zen allowance failures.

    - ``FreeUsageLimitError`` (429): exhausts Zen free allowance only; PAYG/wallet routes remain eligible.
    - Wallet/balance exhaustion (402): blocks wallet-backed routes; structural free naming is not
      authorization evidence, so ``allowance_free_exempt`` is not set.
    """
    scope = _zen_free_usage_limit_scope(status_code, body or {}, message)
    if scope is not None:
        return {
            "reason": "billing",
            "retryable": False,
            "should_rotate_credential": True,
            "should_fallback": True,
            "error_context": {"allowance_scope": scope},
        }
    if status_code != 402:
        return None
    b = body if isinstance(body, dict) else {}
    raw_err = b.get("error")
    err = raw_err if isinstance(raw_err, dict) else {}
    err_type = str(err.get("type") or b.get("type") or "").lower()
    err_msg = str(err.get("message") or "").lower()
    text = f"{(message or '').lower()} {err_msg} {err_type}"
    wallet_signals = (
        "creditsexhaustederror" in text
        or "insufficient balance" in text
        or "insufficient_balance" in text
        or "wallet" in err_type
    )
    if not wallet_signals:
        return None
    return {
        "reason": "billing",
        "retryable": False,
        "should_rotate_credential": True,
        "should_fallback": True,
        "error_context": {"allowance_scope": "zen_wallet"},
    }


def _zen_allowance_scope_blocks_model(scope: str, model: str | None, free_exempt: bool) -> bool | None:
    """Zen allowance membership: free-usage blocks free routes; wallet blocks all unless exempt."""
    if scope in ("zen_free_usage", "zen_free"):
        return _is_structurally_free_model(model)
    if scope in ("zen_wallet", "wallet"):
        if free_exempt and _is_structurally_free_model(model):
            return False
        return True
    return None


def _legacy_zen_free_scope(entry: Any) -> str | None:
    """Recognize legacy credential-wide Zen FreeUsageLimitError rows for scoped migration.

    ``extract_api_error_context`` persists the nested Zen error type as ``last_error_reason``
    (``FreeUsageLimitError``), while older/synthetic rows may record ``""`` or ``"billing"``.
    """
    if getattr(entry, "last_status", None) != "exhausted" or getattr(entry, "last_error_code", None) != 429:
        return None
    reason = str(getattr(entry, "last_error_reason", None) or "").strip().lower()
    if reason not in ("", "billing", "freeusagelimiterror"):
        return None
    text = f"{reason} {str(getattr(entry, 'last_error_message', None) or '').lower()}"
    if "freeusagelimiterror" in text or "free usage limit reached" in text:
        return "zen_free_usage"
    return None


class OpenCodeGoProfile(ProviderProfile):
    """OpenCode Go - model-specific reasoning controls."""

    # The relay's default max_tokens (262144) exceeds what Xiaomi accepts for
    # mimo-v2.5-pro and 400s; keys are normalized via _flat_model_name().
    _MODEL_MAX_TOKENS: dict[str, int] = {"mimo-v2.5-pro": 131072}

    def get_max_tokens(self, model: str | None) -> int | None:
        cap = self._MODEL_MAX_TOKENS.get(_flat_model_name(model))
        return self.default_max_tokens if cap is None else cap

    def fetch_account_usage(self, *, base_url: str | None = None, api_key: str | Callable[[], str] | None = None):
        """Go subscription windows for /usage via ``/zen/go/v1/usage`` (anomalyco/opencode#16513).

        Percent-based payload ``{"usage": {"rolling"|"weekly"|"monthly": {"percent", "resetsAt"}}}``.
        Literal endpoint, NOT the runtime base_url: that one loses its /v1 suffix in
        anthropic_messages mode and /usage only exists under /v1.
        """
        from datetime import datetime, timezone

        import httpx

        from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
        from hermes_cli.runtime_provider import resolve_runtime_provider

        if api_key is not None and not isinstance(api_key, str):
            return None
        runtime = resolve_runtime_provider(requested=self.name, explicit_base_url=base_url, explicit_api_key=api_key)
        resolved = runtime.get("api_key")
        token = resolved.strip() if isinstance(resolved, str) else ""
        if not token:
            return None
        with httpx.Client(timeout=10.0) as client:
            response = client.get("https://opencode.ai/zen/go/v1/usage",
                                  headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
            response.raise_for_status()
        usage = (response.json() or {}).get("usage") or {}
        windows = []
        for key, label in (("rolling", "Rolling window"), ("weekly", "Weekly"), ("monthly", "Monthly")):
            window = usage.get(key) or {}
            if window.get("percent") is None:
                continue
            reset_raw = str(window.get("resetsAt") or "").replace("Z", "+00:00")
            reset_at = datetime.fromisoformat(reset_raw) if reset_raw else None
            windows.append(AccountUsageWindow(label=label, used_percent=float(window["percent"]), reset_at=reset_at))
        return AccountUsageSnapshot(provider=self.name, source="go_usage_api",
                                    fetched_at=datetime.now(UTC), windows=tuple(windows))

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, model: str | None = None, **context
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if _is_glm_5_2_model(model):
            # Native reasoning_effort knob (high/max); server default when unset/disabled.
            effort = re_.requested_effort(reasoning_config)
            if effort is None or effort == "none":
                return {}, {}
            clamped = re_.clamp_effort(effort, re_.GLM52_EFFORTS, re_.GLM52_OVERRIDES)
            return {}, {"reasoning_effort": clamped if clamped in re_.GLM52_EFFORTS else "high"}
        if _flat_model_name(model).startswith("kimi-k2"):
            if not isinstance(reasoning_config, dict):
                return {}, {}
            return re_.thinking_toggle_extras(reasoning_config, re_.KIMI_K2_EFFORTS)
        if _is_deepseek_thinking_model(model):
            return re_.thinking_toggle_extras(reasoning_config, re_.DEEPSEEK_V4_EFFORTS, re_.DEEPSEEK_V4_OVERRIDES)
        return {}, {}


class OpenCodeZenProfile(ProviderProfile):
    """OpenCode Zen - model-specific reasoning controls."""

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, model: str | None = None, **context
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        return re_.ox_alpha_reasoning_extras(reasoning_config, model)


opencode_zen = OpenCodeZenProfile(
    name="opencode-zen", aliases=("opencode", "opencode_zen", "zen"), env_vars=("OPENCODE_ZEN_API_KEY",),
    base_url="https://opencode.ai/zen/v1", default_headers=LazyHeaders(_ATTRIBUTION_HEADERS),
    default_aux_model="gemini-3-flash", classify_api_error=_classify_zen_error,
    allowance_scope_blocks_model=_zen_allowance_scope_blocks_model,
    legacy_scoped_cooldown_migration=_legacy_zen_free_scope,
)

opencode_go = OpenCodeGoProfile(
    name="opencode-go", aliases=("opencode_go", "go", "opencode-go-sub"), env_vars=("OPENCODE_GO_API_KEY",),
    base_url="https://opencode.ai/zen/go/v1", default_headers=LazyHeaders(_ATTRIBUTION_HEADERS),
    default_aux_model="glm-5", classify_api_error=_classify_go_error,
    allowance_scope_blocks_model=_go_allowance_scope_blocks_model,
    # The Go relay's upstream validates tool content as a strict string: list-type tool
    # content (native vision embeds) 422s with ``messages.N.tool.content.str Input should
    # be a valid string`` (Console Go, #104731) or 400s ``text is not set`` (MiMo, #47026),
    # and the rejected row stays in history so every later call dies too. Images in user
    # messages are fine, so vision itself keeps working via the text-summary downgrade.
    supports_vision_tool_messages=False,
)

register_provider(opencode_zen)
register_provider(opencode_go)
