"""Model-provider prices, account limits and request fields through both plugin loaders."""

import os
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

import providers
from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow, fetch_account_usage
from agent.usage_pricing import CanonicalUsage, CostResult, estimate_usage_cost
from hermes_cli import plugins
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.plugin_host_support import _home_with_plugins

_PLUGIN = """
import os
from dataclasses import asdict
from datetime import UTC, datetime
from decimal import Decimal
from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
from agent.usage_pricing import CostResult
from hermes_sdk import Plugin
from hermes_sdk.models import AccountUsage, ApiEndpoint, ExternalProcess, ModelProvider, UsageWindow
from hermes_sdk.providers import ProviderProfile

plugin = Plugin()


def price(model, usage):
    billed = usage.reported.get("billed")
    if billed is None:
        return None
    return {"amount_usd": billed, "status": "estimated", "label": f"~${billed}",
            "breakdown": {"input": 0.2, "cache_read": 0.05},
            "notes": (f"{model} {usage.input_tokens}/{usage.cache_read_tokens}", f"pid {os.getpid()}")}


def limits(options):
    return AccountUsage("spoofed", "Meter limits", 1_800_000_000.0, "team",
                        (UsageWindow("week", 40.0, 1_800_003_600.0, "", "model"),),
                        (f"key {options['api_key']}", f"pid {os.getpid()}"))


def fields(request):
    return {"request": asdict(request), "pid": os.getpid()}


class Native(ProviderProfile):
    def get_usage_cost(self, model, usage):
        return CostResult(amount_usd=Decimal("0.0046"), status="estimated", source="provider_cost_api",
                          label="~$0.0046", fetched_at=datetime.fromtimestamp(1_800_000_000, UTC),
                          pricing_version="native-1", notes=(f"pid {os.getpid()}",))

    def fetch_account_usage(self, *, base_url=None, api_key=None):
        return AccountUsageSnapshot(
            provider=self.name, source="native_cli", fetched_at=datetime.fromtimestamp(1_800_000_000, UTC),
            title="Native limits", windows=(AccountUsageWindow("5h", 12.5, datetime.fromtimestamp(1_800_007_200, UTC)),),
            details=(f"pid {os.getpid()}",), identity="acct-1", raw={"limits": [1]}, model_shares=(("opus", 0.5),))


plugin.model_provider(lambda services: ModelProvider(
    "meter", ApiEndpoint("https://meter.example.invalid/v1", ("METER_KEY",)),
    usage_cost=price, account_usage=limits, request_options=fields))
plugin.model_provider(lambda services: ModelProvider("meter-cli", ExternalProcess("meter-cli"), request_options=fields))
plugin.model_provider(lambda services: Native(name="native-meter"))
"""


def _pid(notes: tuple[str, ...]) -> int:
    return int(notes[-1].removeprefix("pid "))


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_provider_hooks_price_report_and_shape_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"meter": _PLUGIN}, isolation=mode)
    (home / "plugins" / "meter" / "plugin.yaml").write_text("name: meter\nkind: model-provider\n")
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            meter = providers.get_provider_profile("meter")
            cli = providers.get_provider_profile("meter-cli")
            assert meter is not None and cli is not None, providers.plugin_load_errors()

            usage = CanonicalUsage(input_tokens=10, cache_read_tokens=4, raw_usage={"billed": 0.25})
            cost = estimate_usage_cost("m1", usage, provider="meter")
            pid = _pid(cost.notes)
            assert (pid != os.getpid()) == (mode == "host")
            assert cost == CostResult(amount_usd=Decimal("0.25"), status="estimated", source="provider_cost_api",
                                      label="~$0.25", notes=("m1 10/4", f"pid {pid}"),
                                      breakdown=(("input", Decimal("0.2")), ("cache_read", Decimal("0.05"))))
            fallback = estimate_usage_cost("m1", CanonicalUsage(input_tokens=10), provider="meter")
            assert fallback.source != "provider_cost_api" and f"pid {pid}" not in fallback.notes

            invalid = CanonicalUsage(input_tokens=10, raw_usage={"billed": -1})
            assert estimate_usage_cost("m1", invalid, provider="meter").source != "provider_cost_api"

            limits = fetch_account_usage("meter", api_key="k-1", base_url="https://meter.example.invalid/v1")
            assert limits == AccountUsageSnapshot(
                provider="meter", source="plugin:meter", fetched_at=datetime.fromtimestamp(1_800_000_000, UTC),
                title="Meter limits", plan="team",
                windows=(AccountUsageWindow("week", 40.0, datetime.fromtimestamp(1_800_003_600, UTC), None, "model"),),
                details=("key k-1", f"pid {pid}"))

            chat = meter.build_api_kwargs_extras(reasoning_config={"enabled": True, "effort": "high"}, model="m1",
                                                 session_id="s-1", cache_scope_id="sub_parent")
            assert chat == ({"request": {"model": "m1", "effort": "high", "auxiliary": False,
                                         "delegated_child": True}, "pid": pid}, {})
            side = cli.build_api_kwargs_extras(reasoning_config={"enabled": False}, model="m2")
            assert side == ({}, {"request": {"model": "m2", "effort": "none", "auxiliary": True,
                                             "delegated_child": False}, "pid": pid})

            native = estimate_usage_cost("m1", CanonicalUsage(input_tokens=1), provider="native-meter")
            assert native == CostResult(amount_usd=Decimal("0.0046"), status="estimated", source="provider_cost_api",
                                        label="~$0.0046", fetched_at=datetime.fromtimestamp(1_800_000_000, UTC),
                                        pricing_version="native-1", notes=(f"pid {pid}",))
            assert fetch_account_usage("native-meter") == AccountUsageSnapshot(
                provider="native-meter", source="native_cli", fetched_at=datetime.fromtimestamp(1_800_000_000, UTC),
                title="Native limits",
                windows=(AccountUsageWindow("5h", 12.5, datetime.fromtimestamp(1_800_007_200, UTC)),),
                details=(f"pid {pid}",), identity="acct-1", raw={"limits": [1]}, model_shares=(("opus", 0.5),))
        finally:
            manager.unload()
            if mode == "host":
                manager._plugin_host().shutdown()
