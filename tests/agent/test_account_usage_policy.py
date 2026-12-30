"""The declarative ``ProviderProfile.account_usage_policy()`` seam: any provider (built-in or plugin)
opts into on-demand fetching and a persistent pooled-allowance display with a plain dict; every
provider that declares nothing keeps today's behavior byte-for-byte."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest

from agent import account_usage
from agent.account_usage import (
    AccountUsageSnapshot,
    AccountUsageWindow,
    account_usage_policy,
    declared_account_usage_policy,
    normalize_account_usage_policy,
    render_account_usage_lines,
)
from providers.base import ProviderProfile

SLUG = "acme-pooled"
POLICY = {
    "fetch_mode": "on_demand", "display_mode": "persistent", "precision": 1,
    "warn_used_percent": 70.0, "danger_used_percent": 90.0, "show_in_status": True,
    "show_unavailable": True, "summary_label": "Acme pooled allowance",
}
DEFAULTS = {
    "fetch_mode": "background", "display_mode": "low_only", "precision": 0,
    "warn_used_percent": 80.0, "danger_used_percent": 95.0, "show_in_status": False,
    "show_unavailable": False, "summary_label": None,
}


class _PolicyProfile(ProviderProfile):
    def __init__(self, *, policy=POLICY, snapshot=None, error=None, name=SLUG, **kw):
        super().__init__(name=name, **kw)
        self._policy, self._snapshot, self._error, self.calls = policy, snapshot, error, 0

    def account_usage_policy(self):
        if isinstance(self._policy, Exception):
            raise self._policy
        return self._policy

    def fetch_account_usage(self, *, base_url=None, api_key=None):
        self.calls += 1
        if self._error:
            raise self._error
        return self._snapshot


def _register(monkeypatch, profile):
    import providers

    monkeypatch.setattr(providers, "_REGISTRY", dict(providers._REGISTRY))
    monkeypatch.setattr(providers, "_ALIASES", dict(providers._ALIASES))
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    providers.register_provider(profile)
    return profile


def _snapshot(used, *, shares=((("model-a", 75.0), ("model-b", 25.0))), reset_days=10, provider=SLUG, **kw):
    reset = datetime.now(UTC) + timedelta(days=reset_days)
    return AccountUsageSnapshot(
        provider=provider, source="test", fetched_at=datetime.now(UTC),
        windows=(AccountUsageWindow("Monthly allowance", used, reset),), model_shares=shares, **kw)


# ── normalization ─────────────────────────────────────────────────────────


def test_persistent_defaults_follow_display_mode():
    assert normalize_account_usage_policy({"display_mode": "persistent"}) == {
        **DEFAULTS, "display_mode": "persistent", "precision": 1, "show_unavailable": True}


@pytest.mark.parametrize("raw", [
    {"fetch_mode": "sometimes", "display_mode": 3, "precision": 2, "warn_used_percent": "80",
     "danger_used_percent": math.nan, "show_in_status": "yes", "show_unavailable": 1,
     "summary_label": "   ", "unknown": object()},
    {"precision": True, "warn_used_percent": 120.0, "danger_used_percent": -1, "summary_label": 7},
    {"warn_used_percent": 96.0, "danger_used_percent": 50.0},
    {"warn_used_percent": 10**400, "danger_used_percent": -(10**400)},
    "not a mapping", 42, ["fetch_mode", "on_demand"],
])
def test_bad_or_unknown_values_fall_back_without_raising(raw):
    assert normalize_account_usage_policy(raw) == DEFAULTS


def test_a_raising_or_non_mapping_hook_fails_open(monkeypatch):
    _register(monkeypatch, _PolicyProfile(policy=RuntimeError("boom")))
    assert declared_account_usage_policy(SLUG) is None and account_usage_policy(SLUG) == DEFAULTS
    _register(monkeypatch, _PolicyProfile(policy=["on_demand"]))
    assert declared_account_usage_policy(SLUG) is None


# ── rendering ─────────────────────────────────────────────────────────────


def test_persistent_render_is_one_pooled_allowance(monkeypatch):
    _register(monkeypatch, _PolicyProfile())
    lines = render_account_usage_lines(_snapshot(42.25), markdown=True)
    assert lines[0] == "Acme pooled allowance: 42.2% used (57.8% remaining)"
    assert lines[1] == "[" + "#" * 8 + "-" * 12 + "]" and sum("[" in line for line in lines) == 1
    assert lines[2].startswith("Resets in ")
    assert lines[3:] == ["Share of usage by model:", "  model-a: 75.0%", "  model-b: 25.0%"]


def test_persistent_render_zero_used_omits_shares_and_label_falls_back(monkeypatch):
    _register(monkeypatch, _PolicyProfile(policy={"display_mode": "persistent", "precision": 0}))
    lines = render_account_usage_lines(_snapshot(0.0, title="Acme plan"))
    assert lines[0] == "Acme plan: 0% used (100% remaining)" and lines[1] == "[" + "-" * 20 + "]"
    assert not any("Share of usage" in line for line in lines)


@pytest.mark.parametrize("snapshot", [
    AccountUsageSnapshot(SLUG, "test", datetime.now(UTC), unavailable_reason="down"),
    AccountUsageSnapshot(SLUG, "test", datetime.now(UTC), windows=(AccountUsageWindow("M", None),)),
    AccountUsageSnapshot(SLUG, "test", datetime.now(UTC), windows=(AccountUsageWindow("M", math.nan),)),
    _snapshot(10.0, reset_days=-1),
])
def test_persistent_render_unavailable(monkeypatch, snapshot):
    profile = _register(monkeypatch, _PolicyProfile())
    assert render_account_usage_lines(snapshot) == ["Usage temporarily unavailable"]
    profile._policy = {**POLICY, "show_unavailable": False}
    assert render_account_usage_lines(snapshot) == []


def test_undeclared_providers_render_byte_for_byte(monkeypatch):
    reset = datetime.now(UTC) + timedelta(hours=3)
    snap = AccountUsageSnapshot(
        provider="openai-codex", source="test", fetched_at=datetime.now(UTC), plan="Pro",
        windows=(AccountUsageWindow("Session", 15.0, reset), AccountUsageWindow("Weekly", None)),
        details=("Credits balance: $12.50",), model_shares=(("ignored", 100.0),))
    lines = render_account_usage_lines(snap, markdown=True)
    assert lines[:2] == ["📈 **Account limits**", "Provider: openai-codex (Pro)"]
    assert lines[2].startswith("Session: 85% remaining (15% used) • resets in ")
    assert lines[3:] == ["Weekly: unavailable", "Credits balance: $12.50"]
    # A low_only policy keeps the built-in layout too.
    _register(monkeypatch, _PolicyProfile(policy={"fetch_mode": "on_demand"}))
    assert render_account_usage_lines(_snapshot(42.0))[0] == "📈 Account limits"


def test_failed_persistent_fetch_reports_unavailable_but_others_stay_silent(monkeypatch):
    profile = _register(monkeypatch, _PolicyProfile(error=RuntimeError("transport")))
    assert account_usage.account_limit_lines(SLUG) == ["Usage temporarily unavailable"]
    profile._policy = {"fetch_mode": "on_demand"}
    assert account_usage.fetch_account_usage(SLUG) is None


# ── catalog + explicit picker read ────────────────────────────────────────


@pytest.fixture
def signed_in(monkeypatch):
    from hermes_cli import auth, models

    monkeypatch.setattr(auth, "read_credential_pool", dict)
    monkeypatch.setattr(models, "_provider_has_credentials", lambda slug: slug == SLUG)
    return _register(monkeypatch, _PolicyProfile(snapshot=_snapshot(99.9, raw={"private": "x"})))


def test_catalog_never_fetches_on_demand_rows_but_codex_path_is_unchanged(monkeypatch, signed_in):
    from agent import account_usage_cache
    from hermes_cli import inventory

    refreshed = []
    monkeypatch.setattr(account_usage_cache, "refresh_account_usage_async", refreshed.extend)
    monkeypatch.setattr(account_usage_cache, "cached_account_usage", lambda slug: _snapshot(50.0, provider=slug))
    monkeypatch.setitem(account_usage._USAGE_FETCHERS, "openai-codex", lambda *_: None)
    rows = [{"slug": SLUG, "authenticated": True}, {"slug": "openai-codex", "authenticated": True}]
    inventory._apply_usage(rows)
    assert signed_in.calls == 0 and refreshed == ["openai-codex"]
    assert rows[0]["usage"] == {
        "on_demand": True, "display_mode": "persistent", "precision": 1, "warn_used_percent": 70.0,
        "danger_used_percent": 90.0, "show_unavailable": True, "summary_label": "Acme pooled allowance"}
    assert set(rows[1]["usage"]) == {"windows"}


def test_signed_out_or_multi_login_on_demand_rows_are_not_fetched(monkeypatch, signed_in):
    from hermes_cli import auth, inventory
    from hermes_cli.model_picker_usage import on_demand_usage_payload

    rows = [{"slug": SLUG, "authenticated": False}]
    inventory._apply_usage(rows)
    assert "usage" not in rows[0]
    monkeypatch.setattr(auth, "read_credential_pool", lambda: {SLUG: [{}, {}]})
    assert on_demand_usage_payload() == {"providers": []} and signed_in.calls == 0


@pytest.mark.parametrize("chat,chat_provider,visible", [
    ("cold", "openai-codex", True), ("cold", SLUG, False), ("live", SLUG, True)])
def test_explicit_picker_read_answers_the_rows_a_chat_catalog_offers(signed_in, chat, chat_provider, visible):
    from types import SimpleNamespace

    from hermes_cli.inventory import _apply_usage, build_model_options_payload, session_picker_context

    route = SimpleNamespace(provider=chat_provider, model="m", base_url="https://acme.invalid", api_key="k")
    ctx = session_picker_context(route if chat == "live" else None, policy=route, session_requested=True)
    row = {"slug": SLUG, "authenticated": True}
    _apply_usage([row], context=ctx)
    assert bool(row.get("usage")) is visible
    assert bool(build_model_options_payload(ctx, picker_usage=True)["providers"]) is visible


def test_explicit_picker_read_is_normalized_and_never_leaks_raw(signed_in):
    from hermes_cli.inventory import build_model_options_payload, load_picker_context
    from tui_gateway.contracts.config_free_tier_control import ModelOptionsResult

    payload = build_model_options_payload(load_picker_context(), picker_usage=True)
    ModelOptionsResult.model_validate(payload)
    (row,) = payload["providers"]
    assert row["slug"] == SLUG and row["models"] == [] and "private" not in str(payload)
    usage = row["usage"]
    assert usage["on_demand"] is True and usage["unavailable"] is False
    assert usage["windows"][0]["used_percent"] == 99.9
    assert usage["model_shares"] == [{"model_id": "model-a", "percent": 75.0},
                                     {"model_id": "model-b", "percent": 25.0}]
    assert (usage["display_mode"], usage["precision"], usage["warn_used_percent"],
            usage["danger_used_percent"], usage["show_unavailable"]) == ("persistent", 1, 70.0, 90.0, True)
    assert signed_in.calls == 1


@pytest.mark.parametrize("used", [None, math.nan, math.inf, -math.inf, 0.0])
def test_explicit_picker_read_requires_a_finite_percent(signed_in, used):
    from hermes_cli.model_picker_usage import on_demand_usage_payload

    signed_in._snapshot = AccountUsageSnapshot(SLUG, "t", datetime.now(UTC), windows=(AccountUsageWindow("M", used),))
    usage = on_demand_usage_payload()["providers"][0]["usage"]
    if used == 0.0:
        assert usage["unavailable"] is False and usage["windows"][0]["used_percent"] == 0.0
    else:
        assert usage["unavailable"] is True and "windows" not in usage and "model_shares" not in usage


def test_background_providers_are_not_in_the_explicit_read(monkeypatch, signed_in):
    from hermes_cli.model_picker_usage import on_demand_usage_payload

    signed_in._policy = {"display_mode": "persistent"}
    assert on_demand_usage_payload() == {"providers": []} and signed_in.calls == 0


# ── /status ───────────────────────────────────────────────────────────────


def test_status_section_only_when_policy_opts_in(signed_in):
    from hermes_cli.status_report import account_usage_status_lines

    lines = account_usage_status_lines(SLUG)
    assert lines[0] == "" and lines[1].startswith("Acme pooled allowance: 99.9% used (0.1% remaining)")
    signed_in._policy = {**POLICY, "show_in_status": False}
    assert account_usage_status_lines(SLUG) == []
    assert account_usage_status_lines("openai-codex") == []


# ── fix-pass regressions ─────────────────────────────────────────────────


def test_an_overflowing_int_threshold_falls_back_on_every_surface(monkeypatch, signed_in):
    from hermes_cli.inventory import build_model_options_payload, load_picker_context
    from hermes_cli.model_picker_usage import on_demand_usage_payload
    from hermes_cli.status_report import account_usage_status_lines

    signed_in._policy = {**POLICY, "warn_used_percent": 10**400}
    assert declared_account_usage_policy(SLUG)["warn_used_percent"] == 80.0
    build_model_options_payload(load_picker_context(), explicit_only=True)
    assert on_demand_usage_payload()["providers"][0]["usage"]["warn_used_percent"] == 80.0
    assert account_usage_status_lines(SLUG)[1].startswith("Acme pooled allowance")
    assert account_usage.account_limit_lines(SLUG)


def test_signed_out_oauth_status_hook_is_not_read_but_signed_in_is(monkeypatch, signed_in):
    from hermes_cli.model_picker_usage import on_demand_usage_payload, on_demand_usage_providers

    status = {"logged_in": False, "configured": True}
    monkeypatch.setattr(signed_in, "account_status", lambda: status, raising=False)
    assert on_demand_usage_providers() == {} and signed_in.calls == 0
    assert on_demand_usage_payload() == {"providers": []} and signed_in.calls == 0
    status.update(logged_in=True, inherited_from_default=True)
    assert list(on_demand_usage_providers()) == [SLUG]
    assert on_demand_usage_payload()["providers"][0]["usage"]["unavailable"] is False
    assert signed_in.calls == 1

    def broken():
        raise RuntimeError("keychain locked")

    monkeypatch.setattr(signed_in, "account_status", broken, raising=False)
    assert on_demand_usage_providers() == {}


def test_oauth_profile_without_status_hook_needs_a_real_login(monkeypatch, signed_in):
    from hermes_cli import auth
    from hermes_cli.model_picker_usage import on_demand_usage_providers

    signed_in.auth_type = "oauth_external"
    state = {"logged_in": False, "configured": True}
    monkeypatch.setattr(auth, "get_auth_status", lambda slug: dict(state))
    assert on_demand_usage_providers() == {}
    state["logged_in"] = True
    assert list(on_demand_usage_providers()) == [SLUG]


def test_persistent_background_row_projects_display_and_shares_codex_unchanged(monkeypatch, signed_in):
    from agent import account_usage_cache
    from hermes_cli import inventory

    signed_in._policy = {"display_mode": "persistent", "precision": 1, "summary_label": "Allowance"}
    monkeypatch.setattr(account_usage_cache, "refresh_account_usage_async", lambda slugs: None)
    monkeypatch.setattr(account_usage_cache, "cached_account_usage", lambda slug: _snapshot(99.9, provider=slug))
    monkeypatch.setitem(account_usage._USAGE_FETCHERS, "openai-codex", lambda *_: None)
    rows = [{"slug": SLUG, "authenticated": True}, {"slug": "openai-codex", "authenticated": True}]
    inventory._apply_usage(rows)
    usage = rows[0]["usage"]
    assert (usage["display_mode"], usage["precision"], usage["summary_label"], usage["show_unavailable"],
            usage["warn_used_percent"], usage["danger_used_percent"]) == ("persistent", 1, "Allowance", True, 80.0, 95.0)
    assert usage["windows"][0]["used_percent"] == 99.9 and "on_demand" not in usage
    assert usage["model_shares"] == [{"model_id": "model-a", "percent": 75.0},
                                     {"model_id": "model-b", "percent": 25.0}]
    assert set(rows[1]["usage"]) == {"windows"}

    down = AccountUsageSnapshot(SLUG, "t", datetime.now(UTC), unavailable_reason="provider down")
    monkeypatch.setattr(account_usage_cache, "cached_account_usage", lambda slug: down if slug == SLUG else None)
    rows = [{"slug": SLUG, "authenticated": True}]
    inventory._apply_usage(rows)
    assert rows[0]["usage"]["unavailable"] is True and "windows" not in rows[0]["usage"]

    signed_in._policy = {"display_mode": "low_only"}
    monkeypatch.setattr(account_usage_cache, "cached_account_usage", lambda slug: _snapshot(50.0, provider=slug))
    rows = [{"slug": SLUG, "authenticated": True}]
    inventory._apply_usage(rows)
    assert set(rows[0]["usage"]) == {"windows"}


# ── review-fix regressions ───────────────────────────────────────────────


@pytest.mark.parametrize(("precision", "kept"), [(0, ["  ok: 60%", "  int: 40%"]),
                                                 (1, ["  ok: 60.0%", "  int: 40.0%"])])
def test_status_drops_nonfinite_or_out_of_range_shares(monkeypatch, signed_in, precision, kept):
    from hermes_cli import status_report

    monkeypatch.setattr(status_report, "egress_status_lines", list)
    signed_in._policy = {**POLICY, "precision": precision}
    signed_in._snapshot = _snapshot(50.0, shares=(("ok", 60.0), ("nan", math.nan), ("inf", math.inf),
                                                  ("huge", 10**400), ("int", 40)))
    lines = status_report.status_sections(SLUG)
    assert lines[1].startswith("Acme pooled allowance: 50") and lines[2] == "[" + "#" * 10 + "-" * 10 + "]"
    assert lines[-3:] == ["Share of usage by model:", *kept]
    signed_in._snapshot = _snapshot(50.0, shares=(("nan", math.nan), ("inf", math.inf), ("huge", 10**400)))
    lines = status_report.status_sections(SLUG)
    assert lines[1].startswith("Acme pooled allowance: 50") and not any("Share of usage" in x for x in lines)


def test_on_demand_low_only_read_keeps_every_window(signed_in):
    from hermes_cli.model_picker_usage import on_demand_usage_payload

    signed_in._policy = {"fetch_mode": "on_demand"}
    reset = datetime.now(UTC) + timedelta(days=2)
    signed_in._snapshot = AccountUsageSnapshot(SLUG, "t", datetime.now(UTC), windows=(
        AccountUsageWindow("Session", 10.0), AccountUsageWindow("Weekly", 99.0, reset, scope="model")))
    usage = on_demand_usage_payload()["providers"][0]["usage"]
    assert usage["windows"] == [
        {"label": "Session", "used_percent": 10.0, "resets_at": None, "scope": "account"},
        {"label": "Weekly", "used_percent": 99.0, "resets_at": reset.isoformat(), "scope": "model"}]


def test_low_only_on_demand_rows_carry_no_persistent_display_keys(monkeypatch, signed_in):
    from agent import account_usage_cache
    from hermes_cli import inventory
    from hermes_cli.model_picker_usage import on_demand_usage_payload

    signed_in._policy = {"fetch_mode": "on_demand", "precision": 1, "summary_label": "x"}
    monkeypatch.setattr(account_usage_cache, "refresh_account_usage_async", lambda slugs: None)
    rows = [{"slug": SLUG, "authenticated": True}]
    inventory._apply_usage(rows)
    assert rows[0]["usage"] == {"on_demand": True} and signed_in.calls == 0
    usage = on_demand_usage_payload()["providers"][0]["usage"]
    assert set(usage) == {"on_demand", "unavailable", "windows", "model_shares"}
    assert usage["windows"][0]["used_percent"] == 99.9 and usage["unavailable"] is False


def test_failed_background_refresh_reports_unavailable_through_the_real_cache(monkeypatch, signed_in):
    from agent import account_usage_cache
    from hermes_cli import inventory

    for name in ("_snapshots", "_started", "_last_try", "_failed"):
        monkeypatch.setattr(account_usage_cache, name, {}, raising=False)
    signed_in._policy = {"display_mode": "persistent", "summary_label": "Allowance"}
    codex = {"result": RuntimeError("codex down")}

    def codex_fetch(*_):
        if isinstance(codex["result"], Exception):
            raise codex["result"]
        return codex["result"]

    monkeypatch.setitem(account_usage._USAGE_FETCHERS, "openai-codex", codex_fetch)

    def read(*, snapshot=None, error=None):
        signed_in._snapshot, signed_in._error = snapshot, error
        account_usage_cache._last_try.clear()  # a new refresh round; _apply_usage's own is then throttled
        for thread in account_usage_cache.refresh_account_usage_async([SLUG, "openai-codex"]):
            thread.join(5)
        rows = [{"slug": SLUG, "authenticated": True}, {"slug": "openai-codex", "authenticated": True}]
        inventory._apply_usage(rows)
        return rows[0].get("usage"), rows[1].get("usage")

    unavailable = {"display_mode": "persistent", "precision": 1, "warn_used_percent": 80.0,
                   "danger_used_percent": 95.0, "show_unavailable": True, "summary_label": "Allowance",
                   "unavailable": True}
    assert read(error=RuntimeError("transport")) == (unavailable, None)  # (a) fetch raises
    down = AccountUsageSnapshot(SLUG, "t", datetime.now(UTC), unavailable_reason="down")
    assert read(snapshot=down) == (unavailable, None)  # (b) windowless snapshot
    codex["result"] = AccountUsageSnapshot("openai-codex", "t", datetime.now(UTC),
                                           windows=(AccountUsageWindow("Session", 15.0),))
    usage, codex_usage = read(snapshot=_snapshot(40.0))
    assert usage["windows"][0]["used_percent"] == 40.0 and "unavailable" not in usage
    assert set(codex_usage) == {"windows"}
    assert read(error=RuntimeError("transport"))[0] == unavailable  # (c) never the stale 40%
    usage, _ = read(snapshot=_snapshot(55.0))  # (d) a later success restores the gauge
    assert usage["windows"][0]["used_percent"] == 55.0 and "unavailable" not in usage
    codex["result"] = RuntimeError("codex down")  # (e) undeclared rows keep the cached reading, dated
    _, codex_usage = read(snapshot=_snapshot(55.0))
    assert codex_usage["windows"] == [] and "unavailable" not in codex_usage
    assert codex_usage["last_known"]["windows"][0]["used_percent"] == 15.0
    assert codex_usage["last_known"]["reason"] == "failed"
    assert account_usage_cache.cached_account_usage("openai-codex").windows[0].used_percent == 15.0
    signed_in._policy = {"display_mode": "persistent", "show_unavailable": False}
    assert read(error=RuntimeError("transport"))[0] is None  # opt-out cannot resurrect a live 55%

def test_first_failed_saved_login_reports_unavailable_only_for_that_login(monkeypatch, tmp_path):
    import json

    from agent import account_usage_cache as cache
    from hermes_cli import inventory

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    profile = _register(monkeypatch, _PolicyProfile(policy={"display_mode": "persistent", "show_unavailable": True},
                                                    error=RuntimeError("offline")))

    def login(token):
        entry = {"id": "1", "auth_type": "api_key", "source": "manual", "access_token": token}
        (tmp_path / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {SLUG: [entry]}}))

    login("fake-a")
    for worker in cache.refresh_account_usage_async([SLUG]):
        worker.join(10)
    row: dict = {"slug": SLUG, "authenticated": True}
    inventory._apply_usage([row])
    assert profile.calls == 1 and row["usage"]["unavailable"] is True
    login("fake-b")
    assert not cache.account_usage_refresh_failed(SLUG)
