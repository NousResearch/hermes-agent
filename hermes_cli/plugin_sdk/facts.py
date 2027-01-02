"""Model facts, account limits and call prices for SDK plugins, read in the plugin's profile.

`HostModels` is `ctx.models`, a remote facade on the owning process: every answer is plain
data without credentials, so the same object serves both plugin loaders.
"""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from urllib.parse import urlsplit

from .adapters import _public_url, _rebuilt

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
        raw_usage={key: usage[key] for key in ("service_tier", "speed") if isinstance(usage.get(key), str)} or None,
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
    # A MoA payload names the virtual preset. Session accounting prices the aggregator's slot, and so does this.
    aggregator = payload.get("moa_aggregator")
    route = cast("Mapping[str, object]", aggregator) if isinstance(aggregator, dict) else payload
    model = route.get("response_model") or route.get("model")
    base_url = payload.get("base_url")
    return usage_cost(
        str(model or ""), {str(key): value for key, value in usage.items()}, str(route.get("provider") or ""),
        base_url if isinstance(base_url, str) else None,
    )


def readable_reasoning(message: object) -> str | None:
    """The reasoning text of a normalized reply, as the transcript stores it: secrets redacted, and without
    signatures or sealed blocks, which only the provider can read."""
    from agent.agent_runtime_helpers import extract_reasoning
    from agent.reasoning_summaries import readable_reasoning_text

    def parts(value: object) -> object:
        # The extractor prints a lone object that has no text, sealed data included. In a list it skips it.
        return value if value is None or isinstance(value, (str, list)) else [value]

    details = getattr(message, "reasoning_details", None)
    view = SimpleNamespace(
        content=getattr(message, "content", None),
        reasoning=parts(getattr(message, "reasoning", None)),
        reasoning_content=parts(getattr(message, "reasoning_content", None)),
        reasoning_details=[{key: parts(value) for key, value in detail.items()}
                           for detail in details if isinstance(detail, dict)] if isinstance(details, list) else [])
    return readable_reasoning_text(extract_reasoning(None, view) or "") or None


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
        tuple((str(model), float(share)) for model, share in snapshot.model_shares),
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


def _builtin_endpoint(provider: str, model: str, config: Mapping[str, object]) -> tuple[str, str]:
    """The API mode and endpoint the runtime starts from for a built-in *provider*, in its own precedence and
    without a credential. The runtime still puts the URL in its final form (`_finalize_base_url`).

    A pool row seeded from the environment carries the provider's URL variable, so that value stands in for the row.
    """
    from agent.bedrock_adapter import bedrock_openai_base_url, bedrock_openai_uses_mantle, resolve_bedrock_runtime_region
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.auth_declared_providers import provider_env_base_url
    from hermes_cli.runtime_provider import _pool_entry_mode_and_url
    from hermes_cli.runtime_provider_backends import _openrouter_endpoint

    if provider == "bedrock":
        mantle = bedrock_openai_uses_mantle(model)
        return "", bedrock_openai_base_url(resolve_bedrock_runtime_region()) if mantle else ""
    if provider == "custom":
        return "", _openrouter_endpoint(provider, _main_model(config), None)[0]
    registered = PROVIDER_REGISTRY.get(provider)
    row_url = provider_env_base_url(registered).rstrip("/") if registered else ""
    mode, url = _pool_entry_mode_and_url(provider, None, _main_model(config), model, row_url)
    return mode, url.rstrip("/")


def _address(url: object) -> str:
    """*url* without credentials, query and fragment; empty unless it is a full address."""
    public = (_public_url(url) or "").rstrip("/")
    try:
        parts = urlsplit(public)
        parts.port  # noqa: B018 -- urllib checks the port only when it is read
    except ValueError:
        return ""
    return public if parts.scheme and parts.hostname else ""


def _with_model(row: dict[str, object], model: str) -> None:
    listed = row.get("models")
    models = listed if isinstance(listed, list) else []
    if model and model not in models:
        row.update(models=[model, *models], total_models=(_count(row, "total_models") or len(models)) + 1)


def _with_endpoint(rows: list[dict[str, object]], model: str, base_url: str) -> list[dict[str, object]]:
    """The profile's *rows* plus a custom endpoint at *base_url*, unless one of them already is that endpoint.

    A row answers to its configured URL and to the public form a plugin reads in `ProviderRow.base_url`. An exact
    match wins over one that differs by a trailing `/v1` only.
    """
    from hermes_cli.route_identity import normalize_route_base_url

    def key(url: object, suffix: str = "") -> str:
        path, mark, query = normalize_route_base_url(str(url or "").strip()).partition("?")
        return path.rstrip("/").removesuffix(suffix).rstrip("/") + mark + query  # the query is compared as it is

    wanted = key(base_url)
    named = [(row, {key(row.get("api_url")), key(_address(row.get("api_url")))} - {""})
             for row in rows if row.get("is_user_defined") is True]
    known = next((row for row, urls in named if wanted in urls), None) or next(
        (row for row, urls in named if key(base_url, "/v1") in {key(url, "/v1") for url in urls}), None)
    rows = [row for row in rows if row is known or row.get("slug") != "custom"]
    if known is None:
        rows.insert(0, {"slug": "custom", "name": "Custom endpoint", "is_user_defined": True, "api_url": base_url})
        known = rows[0]
    _with_model(known, model)
    return rows


def _configured_url(base_url: str, main: Mapping[str, object]) -> str:
    """*base_url*, or the value `model.base_url` has when the caller read it from config.yaml as an unexpanded
    `${VAR}`. Only that exact text is looked up: no variable the caller names is expanded."""
    from hermes_cli.config import read_raw_config_readonly

    section = read_raw_config_readonly().get("model") if "${" in base_url else None
    raw = section.get("base_url") if isinstance(section, dict) else None
    return str(main.get("base_url") or "") if isinstance(raw, str) and raw.strip() == base_url.strip() else base_url


def _is_main_route(provider: str, main: Mapping[str, object]) -> bool:
    """Whether *provider* names the main route, so `model.base_url` is its endpoint too."""
    from hermes_cli.models import normalize_provider
    from hermes_cli.runtime_provider import uses_local_endpoint

    own = "custom" if uses_local_endpoint(dict(main)) else str(main.get("provider") or "").strip().lower()
    asked = provider.strip().lower()
    # The local-server names (`ollama`, `vllm`) all normalize to `custom`, yet each is a route of its own.
    return asked == own or normalize_provider(asked) == normalize_provider(own or "auto") != "custom"


class HostModels:
    """`hermes_sdk.models.ModelFacts` for the profile at *home*, plus call pricing for the SDK adapter."""

    def __init__(self, home: Callable[[], Path]) -> None:
        self._home = home

    def _rows(self, provider: str = "", model: str = "", base_url: str = "") -> list[dict[str, object]]:
        """The picker's rows, with the caller's current route in place of the profile's main one.

        The picker calls the current URL for its catalog, with the current provider's key. So it only ever gets
        the main route's own provider and URL together; the caller's *base_url* is listed, never contacted.
        """
        from hermes_cli.config import load_config_readonly
        from hermes_cli.inventory import build_aux_picker_rows
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            main = _main_model(load_config_readonly() or {})
            custom = (provider or str(main.get("provider") or "")).strip().lower() == "custom"
            if custom and base_url.strip():
                return _with_endpoint(build_aux_picker_rows(), model, _configured_url(base_url, main))
            rows = build_aux_picker_rows(
                current_provider=provider, current_model=model,
                current_base_url="" if not provider or _is_main_route(provider, main) else None)
            for row in rows:
                if custom and row.get("slug") == "custom":
                    _with_model(row, model)
            return rows

    def providers(
        self, *, current_provider: str = "", current_model: str = "", current_base_url: str = "",
    ) -> "tuple[ProviderRow, ...]":
        from hermes_cli.auth_plugin_providers import registry_lookup
        from hermes_cli.plugins_loader import _plugin_home_scope
        from hermes_sdk.models import ProviderRow

        listed = self._rows(current_provider, current_model, current_base_url)
        rows = []
        with _plugin_home_scope(self._home()):  # a plugin's registry row is visible in its own home only
            for row in listed:
                slug, custom = str(row.get("slug") or ""), row.get("is_user_defined") is True
                if not slug:
                    continue
                registered = None if custom else registry_lookup(slug)
                models = row.get("models")
                rows.append(ProviderRow(
                    slug, str(row.get("name") or slug), custom, _address(row.get("api_url")) if custom else "",
                    registered is not None and registered.auth_type.startswith("oauth"),
                    _count(row, "total_models") or (len(models) if isinstance(models, list) else 0)))
        return tuple(rows)

    def models(self, provider: str, *, current_model: str = "", current_base_url: str = "") -> tuple[str, ...]:
        wanted = provider.strip().lower()
        current = provider if current_model or current_base_url else ""
        for row in self._rows(current, current_model, current_base_url):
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

    def service_tier(self, provider: str, model: str, tier: str, *, base_url: str | None = None) -> str | None:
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
                route, url = "custom", base_url or named["base_url"]
            else:
                expanded, url = expand_direct_api_alias(provider, base_url)
                route = normalize_provider(expanded) if expanded else ""
                # Only a provider whose own host offers the tier needs its endpoint. A bare `custom` can be OpenAI's.
                official = "openai-api" if route == "custom" else route
                if route and not url and (route == "bedrock" or resolve_fast_mode_overrides(
                        model, provider=official, tier=wire)):
                    url = _builtin_endpoint(route, model, config)[1]
            offered = resolve_fast_mode_overrides(model, provider=route, base_url=url, tier=wire)
        return service_tier_word(wire) if offered else None

    def daybreak_offered(self, provider: str, model: str, *, base_url: str | None = None) -> bool:
        from agent.codex_headers import is_official_codex_base_url
        from agent.codex_service_tiers import daybreak_offered
        from hermes_cli.config import load_config_readonly

        with _serving_scope(self._home()):
            config = load_config_readonly() or {}
            # The Codex app-server runtime never sends the request field.
            if str(_main_model(config).get("openai_runtime") or "").strip().lower() == "codex_app_server":
                return False
            route = self.normalize_provider(provider)
            if route in ("", "custom") and is_official_codex_base_url(base_url or ""):
                route = "openai-codex"  # what the endpoint alone resolves to
            if route != "openai-codex":
                return False
            return daybreak_offered(
                model, provider=route, base_url=base_url or _builtin_endpoint(route, model, config)[1])

    def route(self) -> "ModelRoute":
        from agent.auxiliary_client import _read_main_model, _read_main_provider, _runtime_main_value
        from hermes_cli.config import load_config_readonly
        from hermes_cli.runtime_provider_backends import preview_base_url
        from hermes_sdk.models import ModelRoute

        with _serving_scope(self._home()):
            provider, model = _read_main_provider() or "", _read_main_model() or ""
            # A running turn's provider pairs with that turn's URL only, never with the saved one.
            if _runtime_main_value("provider"):
                codex = _runtime_main_value("api_mode") == "codex_app_server"  # codex calls its own endpoint
                url = "" if codex else _address(_runtime_main_value("base_url"))
            else:
                config = load_config_readonly() or {}
                url = _address(preview_base_url(provider, model, {**config, "model": _main_model(config)}))
        return ModelRoute(provider, model, url if url.startswith(("http://", "https://")) else "")

    def alias(self, name: str) -> "ModelRoute | None":
        from hermes_cli.config import load_config_readonly
        from hermes_cli.model_switch_providers import configured_alias
        from hermes_sdk.models import ModelRoute

        with _serving_scope(self._home()):
            alias = configured_alias(name, dict(load_config_readonly() or {}))
        if alias is None:
            return None
        # An endpoint speaks for itself: Hermes resolves it by its host, never by the entry's provider label.
        return ModelRoute("custom" if alias.base_url else alias.provider, alias.model, _address(alias.base_url))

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

    def providers(
        self, *, current_provider: str = "", current_model: str = "", current_base_url: str = "",
    ) -> "tuple[ProviderRow, ...]":
        from hermes_sdk.models import ProviderRow

        self._check()
        rows = self._ctx.models.providers(
            current_provider=current_provider, current_model=current_model, current_base_url=current_base_url)
        return tuple(_rebuilt(ProviderRow, row) for row in rows)

    def models(self, provider: str, *, current_model: str = "", current_base_url: str = "") -> tuple[str, ...]:
        self._check()
        listed = self._ctx.models.models(provider, current_model=current_model, current_base_url=current_base_url)
        return tuple(str(model) for model in listed)

    def efforts(self, provider: str, model: str) -> tuple[str, ...]:
        self._check()
        return tuple(str(level) for level in self._ctx.models.efforts(provider, model))

    def known(self, provider: str) -> bool:
        self._check()
        return self._ctx.models.known(provider) is True

    def normalize_provider(self, name: str) -> str:
        self._check()
        return str(self._ctx.models.normalize_provider(name))

    def service_tier(self, provider: str, model: str, tier: str, *, base_url: str | None = None) -> str | None:
        self._check()
        offered = self._ctx.models.service_tier(provider, model, tier, base_url=base_url)
        return None if offered is None else str(offered)

    def daybreak_offered(self, provider: str, model: str, *, base_url: str | None = None) -> bool:
        self._check()
        return self._ctx.models.daybreak_offered(provider, model, base_url=base_url) is True

    def route(self) -> "ModelRoute":
        from hermes_sdk.models import ModelRoute

        self._check()
        return _rebuilt(ModelRoute, self._ctx.models.route())

    def alias(self, name: str) -> "ModelRoute | None":
        from hermes_sdk.models import ModelRoute

        self._check()
        found = self._ctx.models.alias(name)
        return None if found is None else _rebuilt(ModelRoute, found)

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
        shares = fields.pop("model_shares", ())
        if not all(isinstance(rows, (list, tuple)) for rows in (windows, details, shares)):
            raise TypeError("Expected AccountUsage windows, details and model shares")
        return _rebuilt(AccountUsage, {
            **fields,
            "windows": tuple(_rebuilt(UsageWindow, window) for window in windows),
            "details": tuple(str(detail) for detail in details),
            "model_shares": tuple((str(model), float(share)) for model, share in shares),
        })
