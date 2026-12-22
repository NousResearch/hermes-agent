"""Model facts, account limits and call prices for SDK plugins, read in the plugin's profile.

`HostModels` is `ctx.models`, a remote facade on the owning process: every answer is plain
data without credentials, so the same object serves both plugin loaders.
"""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, cast
from urllib.parse import urlsplit

from .adapters import _rebuilt

if TYPE_CHECKING:
    from agent.account_usage import AccountUsageSnapshot
    from hermes_cli.providers import ProviderDef
    from hermes_sdk.models import AccountUsage, CostBreakdown, ModelRoute, ProviderRow, UsageCost
    from .activation import Registrar


def _count(usage: Mapping[str, object], name: str) -> int:
    value = usage.get(name)
    return value if type(value) is int else 0


def usage_cost(model: str, usage: Mapping[str, object], provider: str, base_url: str | None) -> "UsageCost":
    """Price *usage* (`CanonicalUsage` buckets) as Hermes prices its own calls.

    No key is passed on: the price lookup itself uses the one configured for exactly *base_url*.
    """
    from agent.turn_usage import usage_cost_or_unknown
    from agent.usage_pricing import CanonicalUsage

    tiers = usage.get("cache_write_by_ttl")
    tiered = tuple(
        (str(pair[0]), pair[1]) for pair in tiers
        if isinstance(pair, (list, tuple)) and len(pair) == 2 and type(pair[1]) is int
    ) if isinstance(tiers, (list, tuple)) else ()
    counted = CanonicalUsage(
        input_tokens=_count(usage, "input_tokens"),
        output_tokens=_count(usage, "output_tokens"),
        cache_read_tokens=_count(usage, "cache_read_tokens"),
        cache_write_tokens=_count(usage, "cache_write_tokens"),
        reasoning_tokens=_count(usage, "reasoning_tokens"),
        cache_write_by_ttl=tiered,
    )
    result = usage_cost_or_unknown(model, counted, provider=provider, base_url=base_url or None)
    amount = result.amount_usd
    cost: UsageCost = {
        "amount_usd": None if amount is None else float(amount), "status": result.status, "label": result.label,
    }
    if result.breakdown:
        cost["breakdown"] = cast("CostBreakdown", {kind: float(dollars) for kind, dollars in result.breakdown})
    return cost


def event_cost(payload: Mapping[str, object]) -> "UsageCost | None":
    """The price of the model call a `post_api_request` / `post_auxiliary_call` payload reports."""
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    model = payload.get("response_model") or payload.get("model")
    base_url = payload.get("base_url")
    return usage_cost(
        str(model or ""), {str(key): value for key, value in usage.items()}, str(payload.get("provider") or ""),
        base_url if isinstance(base_url, str) else None,
    )


def _public_url(value: object) -> str:
    if not isinstance(value, str) or not value:
        return ""
    url = urlsplit(value)
    host = url.netloc.rpartition("@")[2]
    return f"{url.scheme}://{host}{url.path}" if url.scheme and host else ""


def _account_usage(snapshot: "AccountUsageSnapshot") -> "AccountUsage":
    from hermes_sdk.models import AccountUsage, UsageWindow

    windows = tuple(
        UsageWindow(
            window.label,
            window.used_percent,
            None if window.reset_at is None else window.reset_at.timestamp(),
            window.detail or "",
            "model" if window.scope == "model" else "account",
        )
        for window in snapshot.windows
    )
    return AccountUsage(
        snapshot.provider, snapshot.title, snapshot.fetched_at.timestamp(), snapshot.plan or "", windows,
        tuple(snapshot.details), snapshot.unavailable_reason or "",
    )


@contextmanager
def _serving_scope(home: Path) -> Iterator[None]:
    """The profile's home and, where another profile's environment could answer, its own variables too."""
    from agent.runtime_scope import bind_state, scope_for_profile
    from agent.secret_scope import serves_routed_profile
    from hermes_cli.plugins_loader import _plugin_home_scope

    with _plugin_home_scope(home):
        if not serves_routed_profile():
            yield
            return
        with bind_state(scope_for_profile(home), hydrate_secrets=False, terminal=False):
            yield


def _main_model(config: Mapping[str, object]) -> dict[str, object]:
    """The `model` section as the runtime reads it, without asking a local server which model it has loaded."""
    from hermes_cli.config import split_model_config_default

    section = config.get("model")
    if not isinstance(section, dict):
        return {}
    paired = split_model_config_default(section.get("default") or section.get("model"))[1]
    return {**section, "provider": section.get("provider") or paired}


def _builtin_url(provider: str, model: str, config: Mapping[str, object]) -> str:
    """The endpoint the runtime calls for a built-in *provider*, in its own precedence and without a credential.

    A pool row seeded from the environment carries the provider's URL variable, so that value stands in for the row.
    """
    from agent.bedrock_adapter import bedrock_openai_base_url, bedrock_openai_uses_mantle, resolve_bedrock_runtime_region
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.auth_declared_providers import provider_env_base_url
    from hermes_cli.runtime_provider import _pool_entry_mode_and_url
    from hermes_cli.runtime_provider_backends import _openrouter_endpoint

    if provider == "bedrock":
        return bedrock_openai_base_url(resolve_bedrock_runtime_region()) if bedrock_openai_uses_mantle(model) else ""
    if provider == "custom":
        return _openrouter_endpoint(provider, _main_model(config), None)[0]
    registered = PROVIDER_REGISTRY.get(provider)
    row_url = provider_env_base_url(registered).rstrip("/") if registered else ""
    return _pool_entry_mode_and_url(provider, None, _main_model(config), model, row_url)[1]


class HostModels:
    """`hermes_sdk.models.ModelFacts` for the profile at *home*, plus call pricing for the SDK adapter."""

    def __init__(self, home: Callable[[], Path]) -> None:
        self._home = home

    def _rows(self) -> list[dict[str, object]]:
        from hermes_cli.inventory import build_aux_picker_rows
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            return build_aux_picker_rows()

    def providers(self) -> "tuple[ProviderRow, ...]":
        from hermes_sdk.models import ProviderRow

        rows = []
        for row in self._rows():
            slug, custom = str(row.get("slug") or ""), row.get("is_user_defined") is True
            if slug:
                url = _public_url(row.get("api_url")) if custom else ""
                rows.append(ProviderRow(slug, str(row.get("name") or slug), custom, url))
        return tuple(rows)

    def models(self, provider: str) -> tuple[str, ...]:
        wanted = provider.strip().lower()
        for row in self._rows():
            listed = row.get("models")
            if str(row.get("slug") or "").lower() == wanted and isinstance(listed, list):
                return tuple(str(model) for model in listed)
        return ()

    def efforts(self, provider: str, model: str) -> tuple[str, ...]:
        from hermes_cli.main_provider_setup import _main_model_reasoning_efforts
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            levels = _main_model_reasoning_efforts(model, provider) or ()
        return tuple(level for level in levels if level != "none")

    def known(self, provider: str) -> bool:
        return self._definition(provider) is not None

    def _definition(self, provider: str) -> "ProviderDef | None":
        from hermes_cli.config import get_compatible_custom_providers, load_config_readonly
        from hermes_cli.plugins_loader import _plugin_home_scope
        from hermes_cli.providers import resolve_provider_full

        with _plugin_home_scope(self._home()):
            config = load_config_readonly() or {}
            return resolve_provider_full(provider, config.get("providers"), get_compatible_custom_providers(config))

    def normalize_provider(self, name: str) -> str:
        from hermes_cli.config import load_config_readonly
        from hermes_cli.models import normalize_provider
        from hermes_cli.plugins_loader import _plugin_home_scope
        from hermes_cli.runtime_provider_custom import _get_named_custom_provider

        raw = name.strip().lower()
        with _plugin_home_scope(self._home()):
            # An endpoint the user named `ollama` or `claude` is theirs, though both are also aliases.
            if not raw or _get_named_custom_provider(
                    raw, config=load_config_readonly() or {}, resolve_credentials=False):
                return raw
            return normalize_provider(raw)

    def service_tier(self, provider: str, model: str, tier: str) -> str | None:
        from agent.fast_mode import STATIC_TIERS, parse_exact_service_tier, service_tier_word
        from hermes_cli.config import load_config_readonly
        from hermes_cli.models import normalize_provider, resolve_fast_mode_overrides
        from hermes_cli.runtime_provider_custom import _get_named_custom_provider, expand_direct_api_alias

        wire = parse_exact_service_tier(tier)
        if wire and wire not in STATIC_TIERS:
            raise ValueError(f"unknown service tier: {tier}")  # `auto` and `cold` are session modes, not tiers
        if not wire:
            return service_tier_word(wire)
        with _serving_scope(self._home()):
            config = load_config_readonly() or {}
            named = _get_named_custom_provider(provider, config=config, resolve_credentials=False)
            if named:
                route, url = "custom", named["base_url"]
            else:
                expanded, url = expand_direct_api_alias(provider, None)
                route = normalize_provider(expanded) if expanded else ""
                # Only a provider whose own host offers the tier needs its endpoint. A bare `custom` can be OpenAI's.
                official = "openai-api" if route == "custom" else route
                if route and not url and (route == "bedrock" or resolve_fast_mode_overrides(
                        model, provider=official, tier=wire)):
                    url = _builtin_url(route, model, config)
            offered = resolve_fast_mode_overrides(model, provider=route, base_url=url, tier=wire)
        return service_tier_word(wire) if offered else None

    def route(self) -> "ModelRoute":
        from agent.auxiliary_client import _read_main_model, _read_main_provider
        from hermes_cli.plugins_loader import _plugin_home_scope
        from hermes_sdk.models import ModelRoute

        with _plugin_home_scope(self._home()):
            return ModelRoute(_read_main_provider() or "", _read_main_model() or "")

    def account_usage(self, provider: str) -> "AccountUsage | None":
        from agent.account_usage import fetch_account_usage
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            snapshot = fetch_account_usage(provider, read_only=True)
        return None if snapshot is None else _account_usage(snapshot)

    def usage_cost(self, provider: str, model: str, usage: Mapping[str, object]) -> "UsageCost":
        """Price a completion this plugin received from `ctx.llm`, at *provider*'s own endpoint."""
        from hermes_cli.plugins_loader import _plugin_home_scope

        definition = self._definition(provider)
        with _plugin_home_scope(self._home()):
            return usage_cost(model, usage, provider, definition.base_url if definition else None)


class _Models:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def providers(self) -> "tuple[ProviderRow, ...]":
        from hermes_sdk.models import ProviderRow

        self._check()
        return tuple(_rebuilt(ProviderRow, row) for row in self._ctx.models.providers())

    def models(self, provider: str) -> tuple[str, ...]:
        self._check()
        return tuple(str(model) for model in self._ctx.models.models(provider))

    def efforts(self, provider: str, model: str) -> tuple[str, ...]:
        self._check()
        return tuple(str(level) for level in self._ctx.models.efforts(provider, model))

    def known(self, provider: str) -> bool:
        self._check()
        return self._ctx.models.known(provider) is True

    def normalize_provider(self, name: str) -> str:
        self._check()
        return str(self._ctx.models.normalize_provider(name))

    def service_tier(self, provider: str, model: str, tier: str) -> str | None:
        self._check()
        offered = self._ctx.models.service_tier(provider, model, tier)
        return None if offered is None else str(offered)

    def route(self) -> "ModelRoute":
        from hermes_sdk.models import ModelRoute

        self._check()
        return _rebuilt(ModelRoute, self._ctx.models.route())

    def account_usage(self, provider: str) -> "AccountUsage | None":
        from hermes_sdk.models import AccountUsage, UsageWindow

        self._check()
        value = self._ctx.models.account_usage(provider)
        if value is None or isinstance(value, AccountUsage):
            return value
        if not isinstance(value, Mapping):
            raise TypeError(f"Expected AccountUsage, got {type(value).__name__}")
        fields = {str(key): item for key, item in value.items()}
        windows = fields.pop("windows", ())
        details = fields.pop("details", ())
        if not isinstance(windows, (list, tuple)) or not isinstance(details, (list, tuple)):
            raise TypeError("Expected AccountUsage windows and details")
        return _rebuilt(AccountUsage, {
            **fields,
            "windows": tuple(_rebuilt(UsageWindow, window) for window in windows),
            "details": tuple(str(detail) for detail in details),
        })
