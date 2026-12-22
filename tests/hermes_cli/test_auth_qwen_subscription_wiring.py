"""Wiring tests for qwen-subscription: auth add, model picker, status, dashboard, pool (#156945)."""

import json
import time
from types import SimpleNamespace

import pytest

from hermes_cli import auth as auth_mod
from hermes_cli import auth_commands as ac
from hermes_cli.auth_constants import (
    QWEN_SUBSCRIPTION_AUTH_BASE_URL, QWEN_SUBSCRIPTION_BASE_URL, QWEN_SUBSCRIPTION_CLIENT_ID,
)


def _write_creds(tmp_path, access_token="wiring-at"):
    qwen_dir = tmp_path / ".qwen"
    qwen_dir.mkdir(parents=True, exist_ok=True)
    path = qwen_dir / "subscription_credentials.json"
    path.write_text(json.dumps({
        "revision": "rev-1",
        "baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL,
        "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
        "tokens": {"access_token": access_token, "refresh_token": "rt", "token_type": "Bearer",
                   "scope": "model:invoke profile:read", "expires_in": 3600,
                   "expiresAt": int((time.time() + 3600) * 1000)},
        "models": ["qwen4-max"],
    }), encoding="utf-8")
    return path


@pytest.fixture()
def sub_path(tmp_path, monkeypatch):
    path = tmp_path / ".qwen" / "subscription_credentials.json"
    monkeypatch.setattr("hermes_cli.auth._qwen_subscription_auth_path", lambda: path)
    return path


# ---------------------------------------------------------------------------
# hermes auth add qwen-subscription
# ---------------------------------------------------------------------------

def test_add_registers_independent_account_without_reusing_cli_login(sub_path, tmp_path, monkeypatch):
    # `hermes auth add` mints a NEW account via a fresh device flow; it never reuses the CLI
    # singleton, so a second account can be registered beside the first.
    _write_creds(tmp_path)
    before = sub_path.read_bytes()
    calls = []

    def fake_device_login(**kwargs):
        calls.append(kwargs)
        return {"provider": "qwen-subscription", "base_url": QWEN_SUBSCRIPTION_BASE_URL,
                "api_key": "device-at", "refresh_token": "device-rt", "source": "device_code",
                "expires_at_ms": int((time.time() + 3600) * 1000), "auth_file": str(sub_path)}

    monkeypatch.setattr("hermes_cli.auth_qwen_subscription._qwen_subscription_device_code_login", fake_device_login)
    creds = ac._qwen_subscription_login(argparse_namespace(no_browser=True))
    assert creds["api_key"] == "device-at"
    assert creds["source"] == "device_code"
    assert calls and calls[0]["write_shared_file"] is False
    # The shared CLI singleton is left exactly as it was.
    assert sub_path.read_bytes() == before
    assert auth_mod.get_active_provider() == "qwen-subscription"


def test_add_without_login_runs_device_flow(sub_path, monkeypatch):
    calls = []

    def fake_device_login(**kwargs):
        calls.append(kwargs)
        return {"provider": "qwen-subscription", "base_url": QWEN_SUBSCRIPTION_BASE_URL,
                "api_key": "device-at", "refresh_token": "device-rt", "source": "device_code",
                "expires_at_ms": int((time.time() + 3600) * 1000), "auth_file": str(sub_path)}

    monkeypatch.setattr("hermes_cli.auth_qwen_subscription._qwen_subscription_device_code_login", fake_device_login)
    creds = ac._qwen_subscription_login(argparse_namespace(no_browser=True, timeout=7))
    assert calls == [{"timeout_seconds": 7.0, "open_browser": False, "write_shared_file": False}]
    assert creds["api_key"] == "device-at"
    assert auth_mod.get_active_provider() == "qwen-subscription"


def test_add_does_not_read_or_refresh_the_cli_singleton(sub_path, tmp_path, monkeypatch):
    # The independent add path never resolves/refreshes the shared singleton: a singleton refresh
    # failure cannot be masked by a new login because the singleton is not consulted at all.
    _write_creds(tmp_path)
    resolve_calls = []

    def boom(**kwargs):
        resolve_calls.append(kwargs)
        raise auth_mod.AuthError("refresh exploded", provider="qwen-subscription", code="qwen_subscription_refresh_failed")

    monkeypatch.setattr("hermes_cli.auth.resolve_qwen_subscription_runtime_credentials", boom)
    monkeypatch.setattr("hermes_cli.auth_qwen_subscription._qwen_subscription_device_code_login",
                        lambda **kw: {"base_url": QWEN_SUBSCRIPTION_BASE_URL, "api_key": "device-at",
                                      "refresh_token": "device-rt", "source": "device_code"})
    creds = ac._qwen_subscription_login(argparse_namespace())
    assert creds["api_key"] == "device-at"
    assert resolve_calls == []


def test_add_spec_source_and_fields():
    spec = ac._OAUTH_ADD_SPECS["qwen-subscription"]
    assert spec.login is ac._qwen_subscription_login
    assert spec.source({"source": "device_code"}) == "manual:device_code"
    assert spec.source({"source": "qwen-cli-subscription"}) == "manual:qwen-cli-subscription"
    fields = spec.fields({"base_url": QWEN_SUBSCRIPTION_BASE_URL, "expires_at_ms": 123,
                          "refresh_token": "rt-1"}, "qwen-subscription")
    assert fields == {"refresh_token": "rt-1", "base_url": QWEN_SUBSCRIPTION_BASE_URL, "expires_at_ms": 123}
    assert "qwen-subscription" in ac._OAUTH_CAPABLE_PROVIDERS


def argparse_namespace(**kwargs):
    import argparse
    return argparse.Namespace(**kwargs)


# ---------------------------------------------------------------------------
# hermes model picker flow
# ---------------------------------------------------------------------------

def test_model_flow_logged_in_uses_cached_models(sub_path, tmp_path, monkeypatch):
    _write_creds(tmp_path)
    from hermes_cli import model_setup_flows as flows

    monkeypatch.setattr("hermes_cli.auth.get_qwen_subscription_auth_status", lambda: {"logged_in": True})
    monkeypatch.setattr("hermes_cli.model_setup_flows_common._prompt_auth_credentials_choice", lambda _title, **_kw: "use")
    monkeypatch.setattr("hermes_cli.models.fetch_api_models", lambda *a, **k: None)
    picked = {}
    monkeypatch.setattr("hermes_cli.auth._prompt_model_selection",
                        lambda models, **kw: picked.update(models=models, **kw) or models[0])
    activated = {}
    monkeypatch.setattr(flows, "_activate_provider_model",
                        lambda *a, **k: activated.update(args=a, kwargs=k))

    flows._model_flow_qwen_subscription({}, current_model="")

    assert picked["models"] == ["qwen4-max"]
    assert picked["confirm_provider"] == "qwen-subscription"
    assert activated["args"][0] == "qwen4-max"
    assert activated["args"][1] == "qwen-subscription"
    assert activated["args"][2] == QWEN_SUBSCRIPTION_BASE_URL


def test_model_flow_logged_out_starts_login(sub_path, monkeypatch):
    from hermes_cli import model_setup_flows as flows

    monkeypatch.setattr("hermes_cli.auth.get_qwen_subscription_auth_status", lambda: {"logged_in": False})
    logins = []
    monkeypatch.setattr("hermes_cli.auth._login_qwen_subscription",
                        lambda *a, **k: logins.append((a, k)))
    monkeypatch.setattr("hermes_cli.auth.resolve_qwen_subscription_runtime_credentials",
                        lambda **kw: {"api_key": "device-at", "base_url": QWEN_SUBSCRIPTION_BASE_URL})
    monkeypatch.setattr("hermes_cli.models.fetch_api_models", lambda *a, **k: ["qwen3.8-max"])
    monkeypatch.setattr("hermes_cli.auth._prompt_model_selection", lambda models, **kw: models[0])
    activated = {}
    monkeypatch.setattr(flows, "_activate_provider_model",
                        lambda *a, **k: activated.update(args=a))

    flows._model_flow_qwen_subscription({}, current_model="")

    assert len(logins) == 1
    assert activated["args"][1] == "qwen-subscription"


def test_model_flow_refresh_failure_stops(sub_path, tmp_path, monkeypatch, capsys):
    _write_creds(tmp_path)
    from hermes_cli import model_setup_flows as flows

    monkeypatch.setattr("hermes_cli.auth.get_qwen_subscription_auth_status", lambda: {"logged_in": True})
    monkeypatch.setattr("hermes_cli.model_setup_flows_common._prompt_auth_credentials_choice", lambda _title, **_kw: "use")

    def boom(**kwargs):
        raise auth_mod.AuthError("Qwen Plus refresh rejected.", provider="qwen-subscription",
                                 code="qwen_subscription_refresh_failed")

    monkeypatch.setattr("hermes_cli.auth.resolve_qwen_subscription_runtime_credentials", boom)
    prompted = []
    monkeypatch.setattr("hermes_cli.auth._prompt_model_selection",
                        lambda *a, **k: prompted.append(1))

    flows._model_flow_qwen_subscription({}, current_model="")

    out = capsys.readouterr().out
    assert "Qwen Plus refresh rejected." in out
    assert prompted == []


# ---------------------------------------------------------------------------
# Status / dashboard / pool / guidance
# ---------------------------------------------------------------------------

def test_generic_auth_status_dispatch(sub_path, tmp_path):
    _write_creds(tmp_path)
    status = auth_mod.get_auth_status("qwen-subscription")
    assert status["logged_in"] is True
    assert status["api_key"] == "wiring-at"


def test_status_block_registered():
    from hermes_cli import status_auth
    names = [row[0] for row in status_auth._OAUTH_BLOCKS]
    assert "Qwen Plus/Pro" in names
    row = next(r for r in status_auth._OAUTH_BLOCKS if r[0] == "Qwen Plus/Pro")
    assert row[1] == "get_qwen_subscription_auth_status"
    assert row[2] == "hermes auth add qwen-subscription"


def test_status_getter_refresh_flag_passthrough(sub_path, tmp_path, monkeypatch):
    # #68004: the picker gate refresh-validates (refresh=True default); the read-only
    # status snapshot must not burn a refresh token (refresh=False).
    _write_creds(tmp_path)
    seen = {}

    def rec_resolve(*, force_refresh=False, refresh_if_expiring=True, **kw):
        seen["refresh_if_expiring"] = refresh_if_expiring
        return {"api_key": "***", "source": "qwen-cli-subscription",
                "expires_at_ms": 1, "base_url": "https://api.qwen.ai/compatible-mode/v1"}

    monkeypatch.setattr(auth_mod, "resolve_qwen_subscription_runtime_credentials", rec_resolve)
    assert auth_mod.get_qwen_subscription_auth_status()["logged_in"] is True
    assert seen["refresh_if_expiring"] is True
    assert auth_mod.get_qwen_subscription_auth_status(refresh=False)["logged_in"] is True
    assert seen["refresh_if_expiring"] is False


def test_status_render_refresh_free_and_fetches_all_oauth(monkeypatch):
    # #68004: the status snapshot must call the Qwen Plus getter ONLY refresh-free (refresh=False)
    # and must fetch every other OAuth block (MiniMax included) regardless of block order — a
    # positional slice would drop blocks, and a no-arg call would burn a refresh token during status.
    import types
    from hermes_cli import auth
    from hermes_cli import status_auth
    calls = {}

    def spy(name, retval):
        def fn(*a, **k):
            calls.setdefault(name, []).append((a, k))
            return retval
        return fn

    monkeypatch.setattr(auth, "get_nous_auth_status_local", dict)
    monkeypatch.setattr(auth, "get_codex_auth_status", spy("codex", {"logged_in": False}))
    monkeypatch.setattr(auth, "get_qwen_auth_status", spy("qwen", {"logged_in": False}))
    monkeypatch.setattr(auth, "get_minimax_oauth_auth_status", spy("minimax", {"logged_in": True}))
    monkeypatch.setattr(auth, "get_xai_oauth_auth_status", spy("xai", {"logged_in": False}))
    monkeypatch.setattr(auth, "get_qwen_subscription_auth_status", spy("qwen_sub", {"logged_in": True}))
    monkeypatch.setattr(status_auth._status, "_section", lambda *a, **k: None)
    monkeypatch.setattr(status_auth._status, "_row", lambda *a, **k: None)
    monkeypatch.setattr(status_auth._status, "_detail", lambda *a, **k: None)
    status_auth._render_auth_providers(types.SimpleNamespace(config={}))
    assert calls["qwen_sub"] == [((), {"refresh": False})]  # never no-arg / refresh=True
    assert "minimax" in calls  # MiniMax status fetched, not dropped by a positional slice


def test_status_expiry_huge_finite_does_not_crash():
    # A finite-but-huge expiresAt passes the credential gate (year > 9999); the status
    # formatter must report the raw value, not raise ValueError outside the guarded fetch.
    from hermes_cli.status_auth import _qwen_expiry
    assert _qwen_expiry(10 ** 18) == str(10 ** 18)


def test_dashboard_card_huge_finite_expiry_stays_logged_in():
    # The dashboard card shares the CLI status formatter's guard: a finite-but-huge expiresAt
    # that passes the credential gate must not degrade a valid login to a logged-out error card.
    from hermes_cli.web_routers.oauth import _epoch_ms_to_iso, _PROVIDER_STATUS
    assert _epoch_ms_to_iso(10 ** 18) == str(10 ** 18)
    _, shape = _PROVIDER_STATUS["qwen-subscription"]
    card = shape({"logged_in": True, "api_key": "***", "expires_at_ms": 10 ** 18, "has_refresh_token": True})
    assert card["logged_in"] is True
    assert card["expires_at"] == str(10 ** 18)


def test_status_render_calls_subscription_getter_refresh_free(monkeypatch):
    # The `hermes status` display block must request the refresh-free snapshot.
    from types import SimpleNamespace
    from hermes_cli import status_auth
    seen = {}
    monkeypatch.setattr(status_auth, "_status", SimpleNamespace(
        _section=lambda *a, **k: None, _row=lambda *a, **k: None))
    import hermes_cli.auth as auth_mod
    monkeypatch.setattr(auth_mod, "get_nous_auth_status_local", dict, raising=False)
    monkeypatch.setattr(auth_mod, "get_xai_oauth_auth_status", dict, raising=False)
    for getter in status_auth._STATUS_NOARG_GETTERS:
        monkeypatch.setattr(auth_mod, getter, dict, raising=False)
    monkeypatch.setattr(auth_mod, "get_qwen_subscription_auth_status",
                        lambda **kw: seen.update(kw) or {}, raising=False)
    ctx = SimpleNamespace()
    status_auth._render_auth_providers(ctx)
    assert seen.get("refresh") is False


def test_dashboard_status_card_shape(sub_path, tmp_path):
    _write_creds(tmp_path)
    from hermes_cli.web_routers.oauth import _PROVIDER_STATUS
    getter, shape = _PROVIDER_STATUS["qwen-subscription"]
    assert getter == "get_qwen_subscription_auth_status"
    card = shape(getattr(auth_mod, getter)())
    assert card["logged_in"] is True
    assert card["source"] == "qwen_cli_subscription"
    assert card["has_refresh_token"] is True
    assert card["expires_at"]  # ISO string from epoch ms


def test_dashboard_catalog_card():
    from hermes_cli.web_server_oauth import _OAUTH_PROVIDER_CATALOG
    card = next(c for c in _OAUTH_PROVIDER_CATALOG if c["id"] == "qwen-subscription")
    assert card["cli_command"] == "hermes auth add qwen-subscription"
    assert card["flow"] == "external"


def test_pool_seeds_subscription_singleton(sub_path, tmp_path):
    _write_creds(tmp_path)
    from agent.credential_pool import _seed_from_singletons
    changed, active_sources = _seed_from_singletons("qwen-subscription", [])
    assert changed is True
    assert "qwen-cli-subscription" in active_sources


def test_pool_seed_row_content(sub_path, tmp_path):
    _write_creds(tmp_path)
    from agent import credential_pool as cp
    pool = cp.load_pool("qwen-subscription")
    rows = pool.entries()
    assert len(rows) == 1
    assert rows[0].access_token == "wiring-at"
    assert rows[0].source == "qwen-cli-subscription"
    assert rows[0].base_url == QWEN_SUBSCRIPTION_BASE_URL


def test_discontinued_guidance_names_the_subscription_provider():
    from hermes_cli.auth_qwen import QWEN_OAUTH_DISCONTINUED
    assert "hermes auth add qwen-subscription" in QWEN_OAUTH_DISCONTINUED
    # The legacy guidance keeps naming the API-key alternatives.
    assert "Alibaba Cloud (Token Plan)" in QWEN_OAUTH_DISCONTINUED


def test_models_dev_mapping():
    from agent.models_dev import PROVIDER_TO_MODELS_DEV
    assert PROVIDER_TO_MODELS_DEV["qwen-subscription"] == "alibaba"


def test_kanban_preflight_base_url_env():
    from hermes_cli.kanban_worker_preflight import _RUNTIME_BASE_URL_ENV
    assert _RUNTIME_BASE_URL_ENV["qwen-subscription"] == "HERMES_QWEN_SUBSCRIPTION_BASE_URL"


def test_picker_catalog_row():
    from hermes_cli.models_catalog_static import CANONICAL_PROVIDERS
    row = next(p for p in CANONICAL_PROVIDERS if p.slug == "qwen-subscription")
    # exact pair, not a substring: "Qwen Plus" alone must not pass this pin
    assert "Qwen Plus/Pro" in row.label


def test_providers_overlay():
    from hermes_cli.providers import get_provider
    p = get_provider("qwen-subscription", allow_network=False)
    assert p is not None
    assert p.auth_type == "oauth_external"
    assert p.base_url == "https://api.qwen.ai/compatible-mode/v1"
    assert p.base_url_env_var == "HERMES_QWEN_SUBSCRIPTION_BASE_URL"
    assert p.source == "hermes"


def test_providers_overlay_wins_over_catalog(monkeypatch):
    # With the models.dev catalog loaded, the overlay must still win: without it the
    # provider silently reroutes to DashScope as api_key.
    from types import SimpleNamespace
    import hermes_cli.providers as prov
    monkeypatch.setattr(prov, "_models_dev_info", lambda canonical, allow_network=True: SimpleNamespace(
        env=["DASHSCOPE_API_KEY"], name="Alibaba", api="https://dashscope.aliyuncs.com/compatible-mode/v1", doc=""))
    p = prov.get_provider("qwen-subscription")
    assert p is not None
    assert p.auth_type == "oauth_external"
    assert p.base_url == "https://api.qwen.ai/compatible-mode/v1"
    assert p.base_url_env_var == "HERMES_QWEN_SUBSCRIPTION_BASE_URL"


def test_prefix_strip():
    from hermes_cli.model_normalize import normalize_model_for_provider
    assert normalize_model_for_provider("qwen-subscription/qwen3.8-max", "qwen-subscription") == "qwen3.8-max"


def test_pool_seed_is_offline_even_with_expiring_token(sub_path, tmp_path, monkeypatch):
    # Pool discovery never refreshes (refresh_if_expiring=False): an expiring token is
    # seeded as-is rather than triggering a network refresh during discovery.
    path = _write_creds(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    data["tokens"]["expiresAt"] = int((time.time() - 10) * 1000)
    path.write_text(json.dumps(data), encoding="utf-8")
    seen = {}

    def rec(*, force_refresh=False, refresh_if_expiring=True, **kw):
        seen["refresh_if_expiring"] = refresh_if_expiring
        return {"api_key": "***", "source": "qwen-cli-subscription",
                "expires_at_ms": data["tokens"]["expiresAt"],
                "base_url": QWEN_SUBSCRIPTION_BASE_URL, "auth_file": str(path)}

    monkeypatch.setattr(auth_mod, "resolve_qwen_subscription_runtime_credentials", rec)
    from hermes_cli.auth_qwen_subscription import qwen_subscription_pool_seed
    assert qwen_subscription_pool_seed() is not None
    assert seen["refresh_if_expiring"] is False


def test_qwen_subscription_terminal_refresh_codes():
    from hermes_cli.auth import OAUTH_PROVIDER_FLOWS
    flow = OAUTH_PROVIDER_FLOWS["qwen-subscription"]
    for code in ("qwen_subscription_refresh_invalid_grant", "qwen_subscription_refresh_token_missing"):
        exc = auth_mod.AuthError("dead grant", provider="qwen-subscription", code=code, relogin_required=True)
        assert flow.is_terminal_refresh_error(exc) is True
    transient = auth_mod.AuthError("rate limited", provider="qwen-subscription",
                                   code="qwen_subscription_rate_limited", retryable=True)
    assert flow.is_terminal_refresh_error(transient) is False


def test_auxiliary_degraded_mode_keeps_qwen_subscription(monkeypatch):
    # When the catalog is unavailable, the degraded fallback set must still keep the
    # subscription route (it is provider-backed, not a custom api_key route).
    import agent.auxiliary_client as aux
    import hermes_cli.providers as prov

    def boom(name):
        raise RuntimeError("catalog unavailable")

    monkeypatch.setattr(prov, "get_provider", boom)
    assert aux._builtin_provider_present("qwen-subscription") is True


def test_credential_sources_removal_step_qwen_subscription():
    from agent import credential_sources as cs
    step = next((s for s in cs._REGISTRY if s.provider == "qwen-subscription"), None)
    assert step is not None
    assert step.source_id == "qwen-cli-subscription"
    assert step.match_fn is not None
    assert step.match_fn("qwen-cli-subscription") is True
    assert step.match_fn("manual:qwen-cli-subscription") is True
    # A device-flow-added credential (manual:device_code) must route here too, so removal
    # suppresses the canonical seed source (Codex parity) instead of falling through to the
    # auth-store step that suppresses nothing.
    assert step.match_fn("device_code") is True
    assert step.match_fn("manual:device_code") is True


def test_qwen_subscription_removal_suppresses_canonical_seed_source(tmp_path, monkeypatch):
    # Removing a manual:device_code entry must suppress qwen-cli-subscription so the next
    # load does not re-seed from the still-present CLI file (the Codex precedent).
    from agent import credential_sources as cs
    import hermes_cli.auth as auth_mod

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    suppressed = []
    monkeypatch.setattr(auth_mod, "suppress_credential_source",
                        lambda provider, source: suppressed.append((provider, source)))
    step = next(s for s in cs._REGISTRY if s.provider == "qwen-subscription")
    removed = SimpleNamespace(source="manual:device_code")
    result = step.remove_fn("qwen-subscription", removed)
    assert ("qwen-subscription", "qwen-cli-subscription") in suppressed
    assert any("qwen-cli-subscription" in h for h in result.hints)


def test_login_force_new_runs_device_flow_and_unsuppresses(monkeypatch):
    # Explicit re-login runs the device flow and clears the suppression marker left by removal.
    import hermes_cli.auth_device_flow as flow_mod
    from hermes_cli.auth_qwen_subscription import _login_qwen_subscription

    calls = []
    monkeypatch.setattr(auth_mod, "unsuppress_credential_source",
                        lambda p, s: calls.append(("unsuppress", p, s)))
    monkeypatch.setattr(auth_mod, "_update_config_for_provider", lambda p, b: "/cfg")
    monkeypatch.setattr(auth_mod, "_print_login_success", lambda *a, **k: None)
    monkeypatch.setattr(auth_mod, "_is_remote_session", lambda: True)
    monkeypatch.setattr("hermes_cli.auth_qwen_subscription._qwen_subscription_device_code_login",
                        lambda **k: {"base_url": "https://api.qwen.ai/compatible-mode/v1"})
    _login_qwen_subscription(SimpleNamespace(timeout=30.0, no_browser=True), None, force_new_login=True)
    assert ("unsuppress", "qwen-subscription", "qwen-cli-subscription") in calls


def test_login_reuses_existing_credentials_without_device_flow(monkeypatch):
    # A valid existing CLI login offered and accepted is reused: no device flow, no unsuppress.
    import hermes_cli.auth_device_flow as flow_mod
    from hermes_cli.auth_qwen_subscription import _login_qwen_subscription

    future_ms = int(time.time() * 1000) + 3_600_000
    monkeypatch.setattr(auth_mod, "resolve_qwen_subscription_runtime_credentials",
                        lambda: {"expires_at_ms": future_ms, "auth_file": "/f",
                                 "base_url": "https://api.qwen.ai/compatible-mode/v1"})
    monkeypatch.setattr(flow_mod, "_prompt_yes_no", lambda *a, **k: True)
    monkeypatch.setattr(auth_mod, "_update_config_for_provider", lambda p, b: "/cfg")
    monkeypatch.setattr(auth_mod, "_print_login_success", lambda *a, **k: None)
    device_called = []
    monkeypatch.setattr("hermes_cli.auth_qwen_subscription._qwen_subscription_device_code_login",
                        lambda **k: device_called.append(1) or {})
    _login_qwen_subscription(SimpleNamespace(timeout=30.0, no_browser=True), None, force_new_login=False)
    assert device_called == []


# ---------------------------------------------------------------------------
# Picker identity and provider-owned catalog seams
# ---------------------------------------------------------------------------

class _CatalogResp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_picker_label_override_beats_models_dev_name(monkeypatch):
    # The picker row is named by get_label; the models.dev catalog calls the vendor
    # "Alibaba", which must not stand in for the subscription login's own identity.
    import hermes_cli.providers as prov
    monkeypatch.setattr(prov, "_models_dev_info", lambda canonical, allow_network=True: SimpleNamespace(
        env=["DASHSCOPE_API_KEY"], name="Alibaba", api="https://dashscope.aliyuncs.com/compatible-mode/v1", doc=""))
    assert prov.get_label("qwen-subscription") == "Qwen Plus/Pro (Qwen CLI login)"


def test_profile_catalog_seams():
    from providers import get_provider_profile
    prof = get_provider_profile("qwen-subscription")
    assert prof is not None
    assert callable(prof.picker_catalog)
    assert prof.fallback_models and all(isinstance(model, str) for model in prof.fallback_models)
    assert prof.static_models == prof.fallback_models
    assert prof.catalog_credential_files == ("~/.qwen/subscription_credentials.json",)


def test_static_catalog_row_registered():
    from hermes_cli import models
    row = models.static_catalog("qwen-subscription")
    assert row and all(isinstance(model, str) for model in row)


def test_picker_catalog_live_ids(sub_path, monkeypatch):
    _write_creds(sub_path.parent.parent)
    monkeypatch.delenv("HERMES_QWEN_SUBSCRIPTION_BASE_URL", raising=False)
    from providers import get_provider_profile
    prof = get_provider_profile("qwen-subscription")
    seen = {}

    def fake_get(url, *, headers=None, timeout=None, **kw):
        seen["url"] = url
        seen["headers"] = headers
        return _CatalogResp({"data": [{"id": "qwen4-max"}, {"id": "qwen3.8-max"}, {"id": "qwen3.8-flash"}]})

    monkeypatch.setattr("httpx.get", fake_get)
    assert prof.picker_catalog(False) == ["qwen4-max", "qwen3.8-max", "qwen3.8-flash"]
    assert seen["url"] == QWEN_SUBSCRIPTION_BASE_URL.rstrip("/") + "/models"
    assert seen["headers"]["Authorization"].startswith("Bearer ")


def test_picker_catalog_never_force_refreshes_credentials(sub_path, monkeypatch):
    # A catalog open must not redeem the rotating grant. Even when the picker is asked to
    # force-refresh the catalog, the credential layer resolves with force_refresh=False; catalog
    # freshness is handled upstream by cached_provider_model_ids, so the flag never reaches it.
    import hermes_cli.auth_qwen_subscription as aqs
    from providers import get_provider_profile
    prof = get_provider_profile("qwen-subscription")
    calls = []

    def fake_resolve(**kw):
        calls.append(kw)
        return {"base_url": QWEN_SUBSCRIPTION_BASE_URL, "api_key": "***"}

    monkeypatch.setattr(aqs, "resolve_qwen_subscription_runtime_credentials", fake_resolve)
    monkeypatch.setattr("httpx.get", lambda *a, **k: _CatalogResp({"data": [{"id": "qwen4-max"}]}))
    assert prof.picker_catalog(True) == ["qwen4-max"]
    # Both flags, not just force_refresh: `refresh_if_expiring` defaults True, so a catalog open
    # inside the resolver's expiry skew would POST the refresh token and rewrite the shared CLI
    # file — reachable from `hermes status` and the stale-while-revalidate warmer, i.e. from
    # surfaces nobody asked to refresh anything.
    assert calls == [{"force_refresh": False, "refresh_if_expiring": False}]


def test_picker_catalog_probe_failure_uses_cli_cache(sub_path, monkeypatch):
    _write_creds(sub_path.parent.parent)  # CLI-cached models: ["qwen4-max"]
    from providers import get_provider_profile
    prof = get_provider_profile("qwen-subscription")

    def boom(*a, **k):
        import httpx
        raise httpx.ConnectError("synthetic transport failure")

    monkeypatch.setattr("httpx.get", boom)
    assert prof.picker_catalog(False) == ["qwen4-max"]


def test_picker_catalog_signed_out_falls_through_to_curated(sub_path):
    # No CLI login: the hook declines (None) and the generic path serves fallback_models.
    from providers import get_provider_profile
    from hermes_cli import models
    prof = get_provider_profile("qwen-subscription")
    assert prof.picker_catalog(False) is None
    ids = models.provider_model_ids("qwen-subscription")
    assert ids and all(isinstance(model, str) for model in ids)
    assert ids == list(prof.fallback_models)


# ---------------------------------------------------------------------------
# Runtime credential self-heal (the 401 refresh-and-retry facility)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reason", ["unauthorized", "stale", "auxiliary_unauthorized"])
def test_refresh_hook_remints_when_file_still_holds_rejected_token(sub_path, monkeypatch, reason):
    # The CLI's getAccessToken(rejectedToken) guard: the file still holds the refused bearer,
    # so the hook re-mints once (re-read first, then a single forced refresh).
    import hermes_cli.auth_qwen_subscription as aqs
    from providers import get_provider_profile
    prof = get_provider_profile("qwen-subscription")
    calls = []

    def fake_resolve(**kw):
        calls.append(kw)
        token = "old-at" if not kw.get("force_refresh") else "new-at"
        return {"api_key": token, "base_url": QWEN_SUBSCRIPTION_BASE_URL}

    monkeypatch.setattr(aqs, "resolve_qwen_subscription_runtime_credentials", fake_resolve)
    assert prof.refresh_runtime_credentials(reason=reason, rejected_token="old-at") == (
        "new-at", QWEN_SUBSCRIPTION_BASE_URL)
    assert calls == [{"force_refresh": False}, {"force_refresh": True}]


def test_refresh_hook_adopts_fresher_file_token_without_reminting(sub_path, monkeypatch):
    # The anti-rotation-storm guard: another request/process already minted a fresher token,
    # so the hook adopts it and never redeems the rotating grant a second time.
    import hermes_cli.auth_qwen_subscription as aqs
    from providers import get_provider_profile
    prof = get_provider_profile("qwen-subscription")
    calls = []

    def fake_resolve(**kw):
        calls.append(kw)
        return {"api_key": "fresh-at", "base_url": QWEN_SUBSCRIPTION_BASE_URL}

    monkeypatch.setattr(aqs, "resolve_qwen_subscription_runtime_credentials", fake_resolve)
    assert prof.refresh_runtime_credentials(reason="unauthorized", rejected_token="old-at") == (
        "fresh-at", QWEN_SUBSCRIPTION_BASE_URL)
    assert calls == [{"force_refresh": False}]


def test_refresh_hook_adopts_when_no_rejected_token(sub_path, monkeypatch):
    # With no rejected bearer to compare, a valid file token is adopted without a forced refresh.
    import hermes_cli.auth_qwen_subscription as aqs
    from providers import get_provider_profile
    prof = get_provider_profile("qwen-subscription")
    calls = []

    def fake_resolve(**kw):
        calls.append(kw)
        return {"api_key": "fresh-at", "base_url": QWEN_SUBSCRIPTION_BASE_URL}

    monkeypatch.setattr(aqs, "resolve_qwen_subscription_runtime_credentials", fake_resolve)
    assert prof.refresh_runtime_credentials(reason="stale") == ("fresh-at", QWEN_SUBSCRIPTION_BASE_URL)
    assert calls == [{"force_refresh": False}]


def test_refresh_hook_single_flight_serializes_concurrent_401(sub_path, monkeypatch):
    # Two concurrent 401s in one process: the lock serializes them so exactly ONE forced refresh
    # happens; the second adopts the first's re-minted token (the CLI's locked getAccessToken).
    import threading
    import time
    import hermes_cli.auth_qwen_subscription as aqs
    from providers import get_provider_profile
    prof = get_provider_profile("qwen-subscription")
    state = {"file_token": "old-at", "mints": 0, "active": 0, "max_active": 0}
    guard = threading.Lock()
    barrier = threading.Barrier(2)

    def fake_resolve(**kw):
        if kw.get("force_refresh"):
            with guard:
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            time.sleep(0.05)  # health: allow HX013 -- the delay IS the concurrency window under test: it forces an unserialized caller to overlap so the single-flight lock is observable
            with guard:
                state["active"] -= 1
                state["mints"] += 1
                state["file_token"] = f"minted-{state['mints']}"
                token = state["file_token"]
            return {"api_key": token, "base_url": QWEN_SUBSCRIPTION_BASE_URL}
        with guard:
            return {"api_key": state["file_token"], "base_url": QWEN_SUBSCRIPTION_BASE_URL}

    monkeypatch.setattr(aqs, "resolve_qwen_subscription_runtime_credentials", fake_resolve)
    results = []

    def worker():
        barrier.wait()
        results.append(prof.refresh_runtime_credentials(reason="unauthorized", rejected_token="old-at"))

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    # The lock serializes the forced refresh: never two at once, exactly one mint, both adopt it.
    assert state["max_active"] == 1
    assert state["mints"] == 1
    assert all(r == ("minted-1", QWEN_SUBSCRIPTION_BASE_URL) for r in results)


def test_refresh_hook_none_on_auth_error(sub_path, monkeypatch):
    # A rate-limited or dead refresh declines; the caller surfaces the sign-in card.
    import hermes_cli.auth_qwen_subscription as aqs
    from hermes_cli.auth_constants import AuthError
    from providers import get_provider_profile
    prof = get_provider_profile("qwen-subscription")

    def deny(**kw):
        raise AuthError("refresh rate-limited", provider="qwen-subscription",
                        code="qwen_subscription_rate_limited", retry_after=30.0, retryable=True)

    monkeypatch.setattr(aqs, "resolve_qwen_subscription_runtime_credentials", deny)
    assert prof.refresh_runtime_credentials(reason="unauthorized", rejected_token="old-at") is None


def test_refresh_hook_none_on_empty_token(sub_path, monkeypatch):
    import hermes_cli.auth_qwen_subscription as aqs
    from providers import get_provider_profile
    prof = get_provider_profile("qwen-subscription")
    monkeypatch.setattr(aqs, "resolve_qwen_subscription_runtime_credentials",
                        lambda **kw: {"api_key": "", "base_url": QWEN_SUBSCRIPTION_BASE_URL})
    assert prof.refresh_runtime_credentials(reason="unauthorized", rejected_token="old-at") is None


def test_refresh_hook_base_url_none_when_absent(sub_path, monkeypatch):
    import hermes_cli.auth_qwen_subscription as aqs
    from providers import get_provider_profile
    prof = get_provider_profile("qwen-subscription")
    monkeypatch.setattr(aqs, "resolve_qwen_subscription_runtime_credentials",
                        lambda **kw: {"api_key": "new-at"})
    assert prof.refresh_runtime_credentials(reason="unauthorized", rejected_token="new-at") == ("new-at", None)


def test_aux_refresh_forwards_the_failed_bearer(sub_path, monkeypatch):
    # The auxiliary 401 path forwards the failed api_key as rejected_token to the profile hook.
    import agent.auxiliary_client as aux
    from providers import get_provider_profile
    prof = get_provider_profile("qwen-subscription")
    seen = {}

    def spy(*, reason, rejected_token=None):
        seen["reason"] = reason
        seen["rejected_token"] = rejected_token
        return ("fresh-at", QWEN_SUBSCRIPTION_BASE_URL)

    monkeypatch.setattr(prof, "refresh_runtime_credentials", spy)
    monkeypatch.setattr(aux, "_evict_cached_clients", lambda *a, **k: None)
    assert aux._refresh_provider_credentials("qwen-subscription", failed_api_key="old-at") is True
    assert seen == {"reason": "auxiliary_unauthorized", "rejected_token": "old-at"}


def test_refresh_notice_names_the_login():
    from providers import get_provider_profile
    prof = get_provider_profile("qwen-subscription")
    notice = prof.credential_refresh_notice(reason="unauthorized")
    assert notice and "Qwen Plus/Pro" in notice


def test_route_profiles_selects_the_subscription_refresh_override():
    # The exact lookup the 401 recovery path runs: provider name -> our override.
    from agent.provider_route_hooks import route_profiles
    from providers import get_provider_profile
    prof = get_provider_profile("qwen-subscription")
    found = route_profiles("refresh_runtime_credentials", "qwen-subscription", QWEN_SUBSCRIPTION_BASE_URL)
    assert found and found[0] is prof
