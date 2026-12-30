"""Nous free tier core: identity lifecycle, token-acquisition seam, routing pin, opt-out.

Behaviour contracts on the public seams (``ensure_portal_identity``, ``resolve_provider``,
``resolve_runtime_provider``, ``normalize_model_for_provider``), driven through a fake portal so
the wire contract is exercised, never mocked away.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest

from hermes_cli import anon_auth
from hermes_cli.auth import _load_auth_store, resolve_provider
from tests.hermes_cli.anon_portal import PORTAL, WELCOME, claimed_trial, install_portal, make_jwt as _jwt, off_local_desktop


@pytest.fixture
def portal(monkeypatch, tmp_path):
    return install_portal(monkeypatch, tmp_path)


def _write_config(monkeypatch, **nous):
    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text("nous:\n" + "".join(f"  {k}: {str(v).lower()}\n" for k, v in nous.items()))
    from hermes_cli import config as cfg_mod
    for attr in ("_config_cache", "_cached_config"):
        if hasattr(cfg_mod, attr):
            monkeypatch.setattr(cfg_mod, attr, None, raising=False)


def _shared_store(tmp_path) -> dict:
    p = tmp_path / "shared-store" / "nous_auth.json"
    return json.loads(p.read_text()) if p.exists() else {}


class TestIdentityLifecycle:
    def test_connector_guest_mints_once_and_never_carries_inference(self, portal, tmp_path):
        """``ensure_portal_identity(explicit=True)`` (the connector creator) mints one guest, shared
        through the store, but without the welcome-trial claim it never answers the resolver."""
        state = anon_auth.ensure_portal_identity(explicit=True)
        assert anon_auth.is_guest_state(state)
        assert "refresh_token" not in state
        assert not state.get(anon_auth.WELCOME_CLAIM_FLAG)
        store = _load_auth_store()
        assert "active_provider" not in store
        with pytest.raises(anon_auth.AuthError):
            resolve_provider("auto")
        assert anon_auth.is_guest_state(store["providers"]["nous"])
        assert _shared_store(tmp_path).get("anon_token") == state["anon_token"]
        assert portal.minted == 1
        # Second call: identity exists, zero network.
        before = len(portal.calls)
        assert anon_auth.ensure_portal_identity(explicit=True)["anon_token"] == state["anon_token"]
        assert len(portal.calls) == before

    def test_second_profile_under_same_root_adopts_from_shared_store(self, portal, tmp_path, monkeypatch):
        first = anon_auth.ensure_portal_identity(explicit=True)
        other_home = tmp_path / "profiles" / "two"
        other_home.mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(other_home))
        before = len(portal.calls)
        second = anon_auth.ensure_portal_identity(explicit=True)
        assert second["anon_token"] == first["anon_token"]
        assert len(portal.calls) == before, "adoption must not touch the network"
        assert portal.minted == 1

    def test_gate_closed_persists_nothing_and_raises_gate_code(self, portal):
        portal.gate_closed = True
        with pytest.raises(anon_auth.AuthError) as exc:
            anon_auth.ensure_portal_identity(explicit=True)
        assert exc.value.code == "anon_gate_closed"
        assert "nous" not in _load_auth_store().get("providers", {})
        # A process tries once: later bootstrap sites must not hit the portal again.
        assert anon_auth.ensure_portal_identity(explicit=True) is None
        assert [p for _, p in portal.calls].count("/api/anonymous/create") == 1

    def test_opt_out_bool_disables_everything(self, portal, monkeypatch):
        _write_config(monkeypatch, guest=False)
        # A developer machine's ~/.aws would answer the Bedrock rung and hide the AuthError.
        monkeypatch.setattr("agent.bedrock_adapter.has_aws_credentials", lambda *_a, **_kw: False)
        assert anon_auth.ensure_portal_identity(explicit=True) is None
        assert portal.calls == []
        with pytest.raises(anon_auth.AuthError):
            resolve_provider("auto")

    def test_a_claimed_trial_carries_inference_on_every_surface(self, portal, monkeypatch):
        claimed_trial(monkeypatch)
        off_local_desktop(monkeypatch)     # a CLI shell beside the desktop
        assert anon_auth.free_inference_active() is True
        assert resolve_provider("auto") == "nous"


class TestExplicitProvision:
    """``ensure_portal_identity(explicit=True)`` is the creator under both the welcome-trial claim and
    the connectors path. It mints once; every later caller adopts that identity through the shared
    store, so two callers never create two identities. ``nous.guest: false`` still wins."""

    def test_provision_mints_once_then_everything_adopts(self, portal, monkeypatch, tmp_path):
        assert anon_auth.is_guest_state(claimed_trial(monkeypatch))
        assert portal.minted == 1
        token = _load_auth_store()["providers"]["nous"]["anon_token"]
        # A second provision is idempotent, and the runtime now serves nous/welcome on the welcome host.
        anon_auth.ensure_portal_identity(explicit=True)
        from hermes_cli.runtime_provider import resolve_runtime_provider
        runtime = resolve_runtime_provider(requested="nous", target_model=anon_auth.GUEST_MODEL)
        assert runtime["base_url"].rstrip("/") == WELCOME
        assert resolve_provider("auto") == "nous"
        # A sibling profile adopts the same identity implicitly; no second create call.
        sibling = tmp_path / "sibling-profile"
        sibling.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(sibling))
        adopted = anon_auth.ensure_portal_identity(explicit=True)
        assert adopted and adopted["anon_token"] == token
        assert portal.minted == 1

    @pytest.mark.parametrize("raw, body", [
        ("true", {"preview_full_connectors": True}),
        ("1", {"preview_full_connectors": True}),
        ("false", {"preview_full_connectors": False}),
        ("0", {"preview_full_connectors": False}),
        (None, {}),
        ("yes", {}),
    ])
    def test_preview_full_connectors_rides_the_create_call(self, portal, monkeypatch, raw, body):
        """The cohort reaches the account service on the one call that creates the account, as a
        real boolean. "1" and "true" turn it on, "0" and "false" off; an unrecognised value leaves the
        body empty (the service default)."""
        if raw is None:
            monkeypatch.delenv(anon_auth.PREVIEW_FULL_CONNECTORS_ENV, raising=False)
        else:
            monkeypatch.setenv(anon_auth.PREVIEW_FULL_CONNECTORS_ENV, raw)
        anon_auth.ensure_portal_identity(explicit=True)
        assert portal.create_requests == [body]


class TestResolverIsUnchanged:
    def test_guest_is_last_resort_and_explicit_key_wins(self, portal, monkeypatch):
        claimed_trial(monkeypatch)
        assert resolve_provider("auto") == "nous"
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        assert resolve_provider("auto") == "openrouter"

    def test_runtime_routes_to_welcome_host(self, portal, monkeypatch):
        claimed_trial(monkeypatch)
        from hermes_cli.runtime_provider import resolve_runtime_provider
        runtime = resolve_runtime_provider()
        assert runtime["provider"] == "nous"
        assert runtime["base_url"].rstrip("/") == WELCOME
        assert runtime["api_key"]


class TestRouteFallback:
    """A guest never falls back to the paid host: the gateway cross-refuses an anonymous JWT there."""

    def test_exchange_without_inference_url_routes_to_welcome_literal(self, portal, monkeypatch):
        portal.inference_base_url = None
        claimed_trial(monkeypatch)
        from hermes_cli.runtime_provider import resolve_runtime_provider
        runtime = resolve_runtime_provider()
        assert runtime["base_url"].rstrip("/") == WELCOME
        state = _load_auth_store()["providers"]["nous"]
        assert state["inference_base_url"].rstrip("/") == WELCOME

    def test_disallowed_inference_host_heals_to_welcome_literal(self, portal, monkeypatch):
        portal.inference_base_url = "https://welcome-api.staging-nousresearch.com/v1"
        claimed_trial(monkeypatch)
        from hermes_cli.runtime_provider import resolve_runtime_provider
        runtime = resolve_runtime_provider()
        assert runtime["base_url"].rstrip("/") == WELCOME

    def test_guest_state_without_url_never_resolves_to_the_paid_host(self, portal):
        from hermes_cli.auth_nous import _nous_effective_routing
        guest = {"auth_method": "anonymous", "anon_token": "anon_x"}
        _portal, stored, effective, _client = _nous_effective_routing(guest)
        assert stored.rstrip("/") == WELCOME and effective.rstrip("/") == WELCOME
        _portal, stored, _effective, _client = _nous_effective_routing({"refresh_token": "r"})
        assert stored.rstrip("/") == "https://inference-api.nousresearch.com/v1"

    def test_shared_store_shape_keeps_a_guest_on_the_welcome_host(self, portal):
        from hermes_cli.auth_nous import _nous_shared_shape
        shape = _nous_shared_shape({"auth_method": "anonymous", "anon_token": "anon_x"})
        assert shape["inference_base_url"].rstrip("/") == WELCOME


class TestTokenAcquisitionSeam:
    def test_expired_guest_jwt_reexchanges_and_never_hits_oauth_token(self, portal, monkeypatch):
        claimed_trial(monkeypatch)
        from hermes_cli.auth import _auth_store_lock, _save_auth_store
        with _auth_store_lock():
            store = _load_auth_store()
            store["providers"]["nous"]["access_token"] = _jwt(exp=int(time.time()) - 10)
            store["providers"]["nous"]["expires_at"] = "2000-01-01T00:00:00+00:00"
            _save_auth_store(store)
        portal.calls.clear()
        from hermes_cli.auth_nous import resolve_nous_runtime_credentials
        creds = resolve_nous_runtime_credentials()
        paths = [p for _, p in portal.calls]
        assert paths == ["/api/anonymous/token"]
        assert "/api/oauth/token" not in paths
        assert creds["base_url"].rstrip("/") == WELCOME
        assert "quarantine" not in json.dumps(_load_auth_store())

    def test_dead_credential_is_retired_and_never_replaced(self, portal, monkeypatch):
        """The trial is claimed once per OS user: a guest NAS no longer knows is cleared and the
        error surfaces; inference never mints a replacement."""
        first = claimed_trial(monkeypatch)
        portal.dead_tokens.add(first["anon_token"])
        from hermes_cli.auth_nous import resolve_nous_runtime_credentials
        with pytest.raises(anon_auth.AnonCredentialDead):
            resolve_nous_runtime_credentials(force_refresh=True)
        assert "nous" not in _load_auth_store().get("providers", {})
        assert portal.minted == 1

    def test_tool_gateway_token_path_reexchanges(self, portal):
        anon_auth.ensure_portal_identity(explicit=True)
        from hermes_cli.auth import _auth_store_lock, _save_auth_store, resolve_nous_access_token
        with _auth_store_lock():
            store = _load_auth_store()
            store["providers"]["nous"]["expires_at"] = "2000-01-01T00:00:00+00:00"
            _save_auth_store(store)
        portal.calls.clear()
        token = resolve_nous_access_token()
        assert token
        assert [p for _, p in portal.calls] == ["/api/anonymous/token"]


class TestModelPin:
    """The pin is a property of the selected ROUTE (welcome host), never of profile state: a paid
    pool credential routed to the portal host keeps its model even beside a guest singleton."""

    def test_pin_keys_on_the_welcome_host_not_on_guest_state(self, portal):
        anon_auth.ensure_portal_identity(explicit=True)  # guest singleton exists
        assert anon_auth.route_is_welcome_host(WELCOME)
        assert not anon_auth.route_is_welcome_host("https://inference-api.nousresearch.com/v1")
        assert not anon_auth.route_is_welcome_host("")

    def test_agent_init_pins_only_on_welcome_route(self, portal):
        anon_auth.ensure_portal_identity(explicit=True)
        from run_agent import AIAgent
        welcome = AIAgent(provider="nous", base_url=WELCOME, api_key="k", model="openai/gpt-5",
                          quiet_mode=True, skip_context_files=True, skip_memory=True)
        paid = AIAgent(provider="nous", base_url="https://inference-api.nousresearch.com/v1", api_key="k",
                       model="nous/paid-model", quiet_mode=True, skip_context_files=True, skip_memory=True)
        assert welcome.model == anon_auth.GUEST_MODEL
        assert paid.model == "nous/paid-model"


class TestLogout:
    def test_logout_with_only_free_tier_is_a_true_noop(self, portal):
        from types import SimpleNamespace
        from hermes_cli.auth import _auth_file_path, logout_command
        anon_auth.ensure_portal_identity(explicit=True)
        before = _auth_file_path().read_bytes()
        logout_command(SimpleNamespace(provider=None))
        assert _auth_file_path().read_bytes() == before

    def test_logout_of_real_account_clears_shared_store(self, portal, tmp_path):
        from types import SimpleNamespace
        from hermes_cli.auth import logout_command
        from hermes_cli.auth_nous import persist_nous_credentials
        persist_nous_credentials({"access_token": _jwt(client_id="hermes-cli", account_tier="free"),
                                  "refresh_token": "rt-1", "expires_at": "2030-01-01T00:00:00+00:00",
                                  "auth_method": "oauth_device_code"})
        assert _shared_store(tmp_path).get("refresh_token") == "rt-1"
        logout_command(SimpleNamespace(provider="nous"))
        assert _shared_store(tmp_path) == {}
        assert "nous" not in _load_auth_store().get("providers", {})

    def test_logout_names_a_shared_login_it_could_not_remove(self, portal, tmp_path, monkeypatch, capsys):
        """The next start signs in from that file again, so the command must not report a finished logout."""
        from types import SimpleNamespace
        from hermes_cli import auth_nous
        from hermes_cli.auth import logout_command
        auth_nous.persist_nous_credentials({"access_token": _jwt(client_id="hermes-cli", account_tier="free"),
                                            "refresh_token": "rt-1", "expires_at": "2030-01-01T00:00:00+00:00",
                                            "auth_method": "oauth_device_code"})

        def _locked_by_another_process(*_args, **_kwargs):
            raise TimeoutError("lock busy")

        monkeypatch.setattr(auth_nous, "_nous_shared_store_lock", _locked_by_another_process)
        with pytest.raises(SystemExit) as stopped:
            logout_command(SimpleNamespace(provider="nous"))
        assert str(tmp_path / "shared-store" / "nous_auth.json") in str(stopped.value)
        assert "Logged out" not in capsys.readouterr().out
        assert _shared_store(tmp_path)["refresh_token"] == "rt-1"
        assert "nous" not in _load_auth_store().get("providers", {})  # this profile is signed out all the same

    def test_logout_removes_the_shared_login_before_it_touches_the_config(self, portal, tmp_path, monkeypatch):
        """A config.yaml that cannot be written must not leave the shared login behind."""
        from types import SimpleNamespace
        from hermes_cli import auth, auth_nous
        auth_nous.persist_nous_credentials({"access_token": _jwt(client_id="hermes-cli", account_tier="free"),
                                            "refresh_token": "rt-1", "expires_at": "2030-01-01T00:00:00+00:00",
                                            "auth_method": "oauth_device_code"})

        def _read_only():
            raise PermissionError("config.yaml")

        monkeypatch.setattr(auth, "_should_reset_config_provider_on_logout", lambda _target: True)
        monkeypatch.setattr(auth, "_reset_config_provider", _read_only)
        with pytest.raises(PermissionError):
            auth.logout_command(SimpleNamespace(provider="nous"))
        assert _shared_store(tmp_path) == {}

    @pytest.mark.platforms("posix")
    @pytest.mark.parametrize(("folder_mode", "file_mode"), [(0o000, 0o600), (0o500, 0o000)],
                             ids=["folder-cannot-be-entered", "file-cannot-be-read"])
    def test_logout_does_not_take_an_unreadable_shared_login_for_a_removed_one(
            self, portal, tmp_path, capsys, folder_mode, file_mode):
        from types import SimpleNamespace
        from hermes_cli import auth_nous
        from hermes_cli.auth import logout_command
        if os.geteuid() == 0:
            pytest.skip("root is not held back by file modes")
        auth_nous.persist_nous_credentials({"access_token": _jwt(client_id="hermes-cli", account_tier="free"),
                                            "refresh_token": "rt-1", "expires_at": "2030-01-01T00:00:00+00:00",
                                            "auth_method": "oauth_device_code"})
        shared = tmp_path / "shared-store" / "nous_auth.json"
        shared.chmod(file_mode)
        shared.parent.chmod(folder_mode)
        try:
            with pytest.raises(SystemExit) as stopped:
                logout_command(SimpleNamespace(provider="nous"))
        finally:
            shared.parent.chmod(0o700)
            shared.chmod(0o600)
        assert str(shared) in str(stopped.value)
        assert "Logged out" not in capsys.readouterr().out
        assert _shared_store(tmp_path)["refresh_token"] == "rt-1"

    def test_logout_names_the_shared_login_even_when_the_config_reset_fails(
            self, portal, tmp_path, monkeypatch, capsys):
        from types import SimpleNamespace
        from hermes_cli import auth, auth_nous
        auth_nous.persist_nous_credentials({"access_token": _jwt(client_id="hermes-cli", account_tier="free"),
                                            "refresh_token": "rt-1", "expires_at": "2030-01-01T00:00:00+00:00",
                                            "auth_method": "oauth_device_code"})

        def _locked_by_another_process(*_args, **_kwargs):
            raise TimeoutError("lock busy")

        def _read_only():
            raise PermissionError("config.yaml")

        monkeypatch.setattr(auth_nous, "_nous_shared_store_lock", _locked_by_another_process)
        monkeypatch.setattr(auth, "_should_reset_config_provider_on_logout", lambda _target: True)
        monkeypatch.setattr(auth, "_reset_config_provider", _read_only)
        with pytest.raises(PermissionError, match="config.yaml"):
            auth.logout_command(SimpleNamespace(provider="nous"))
        assert str(tmp_path / "shared-store" / "nous_auth.json") in capsys.readouterr().err


class TestModelSwitchCopy:
    def test_switching_away_from_welcome_names_the_account_path_not_another_provider(self, portal, monkeypatch):
        anon_auth.ensure_portal_identity(explicit=True)
        from hermes_cli import model_switch
        monkeypatch.setattr(model_switch, "list_provider_models", lambda *a, **k: [], raising=False)
        result = model_switch.switch_model("gpt-5", "nous", anon_auth.GUEST_MODEL, WELCOME)
        assert not result.success


class TestRotationNeverRewritesTheConversationModel:
    """A credential rotation adopts an entry only if its route can serve the conversation's model.
    The model is never changed by a swap; an ineligible entry is refused (swap returns False)."""

    def _agent(self, api_mode="chat_completions", model="nous/paid-model"):
        from types import SimpleNamespace
        return SimpleNamespace(provider="nous", api_mode=api_mode, base_url="https://inference-api.nousresearch.com/v1",
                               api_key="k", model=model, _client_kwargs={}, _credential_pool_entry_id="p",
                               _reapply_route_client_config=lambda **kw: None, _replace_primary_openai_client=lambda **kw: None,
                               _anthropic_client=SimpleNamespace(close=lambda: None),
                               _build_direct_anthropic_client=lambda key, url: object(), _anthropic_oauth_flag=lambda key: False)

    def test_paid_conversation_refuses_a_welcome_route_on_every_wire_mode(self, portal):
        from types import SimpleNamespace
        from agent.client_lifecycle import ClientLifecycleMixin
        for mode, model in (("chat_completions", "nous/paid-model"), ("anthropic_messages", "anthropic/claude-sonnet")):
            agent = self._agent(mode, model)
            ok = ClientLifecycleMixin._swap_credential(agent, SimpleNamespace(id="g", runtime_api_key="jwt", runtime_base_url=WELCOME))
            assert ok is False
            assert agent.model == model and agent.api_key == "k" and agent._credential_pool_entry_id == "p"

    def test_welcome_conversation_may_move_to_the_portal_host(self, portal):
        from types import SimpleNamespace
        from agent.client_lifecycle import ClientLifecycleMixin
        agent = self._agent(model=anon_auth.GUEST_MODEL); agent.base_url = WELCOME
        ok = ClientLifecycleMixin._swap_credential(agent, SimpleNamespace(id="p2", runtime_api_key="key", runtime_base_url="https://inference-api.nousresearch.com/v1"))
        assert ok is True and agent.model == anon_auth.GUEST_MODEL


class TestBootstrapNeverCreates:
    """``free_tier_bootstrap.run_bootstrap`` only records who carries inference: it never mints.
    The welcome-trial claim and the connectors path are the creators; every other site is a read."""

    def _fresh(self):
        from hermes_cli import free_tier_bootstrap as fb
        fb.reset_for_tests()
        return fb

    def test_bootstrap_on_a_fresh_machine_mints_nothing(self, portal, monkeypatch):
        monkeypatch.setattr("agent.bedrock_adapter.has_aws_credentials", lambda *_a, **_kw: False)
        from tests.hermes_cli.anon_portal import as_local_desktop_backend
        as_local_desktop_backend(monkeypatch)              # the trial is claimable here; boot still never claims it
        record = self._fresh().run_bootstrap(announce=False)
        assert record.has_identity is False and record.free_tier_account is False
        assert portal.calls == [], "boot never reaches the portal"

    def test_bootstrap_records_a_claimed_trial_and_a_second_run_is_free(self, portal, monkeypatch):
        claimed_trial(monkeypatch)
        fb = self._fresh()
        record = fb.run_bootstrap(announce=False)
        assert record.free_tier_account and record.has_identity and record.provider_configured
        assert record.inference_provider == "nous" and record.other_providers is False
        again = fb.run_bootstrap(announce=False)
        assert again is record and portal.minted == 1
        assert fb.wait_for_record(timeout=0) is record

    def test_concurrent_bootstrap_waiter_never_blocks_or_duplicates_owner(self, portal, monkeypatch):
        fb = self._fresh()
        owner_entered = threading.Event()
        waiter_entered = threading.Event()
        release_owner = threading.Event()
        inventory_calls = 0
        original_wait = fb._done.wait

        def slow_inventory():
            nonlocal inventory_calls
            inventory_calls += 1
            if inventory_calls == 1:
                owner_entered.set()
                assert release_owner.wait(5)
            return False

        def observed_wait(timeout=None):
            waiter_entered.set()
            return original_wait(timeout)

        monkeypatch.setattr(fb, "_inventory_other_providers", slow_inventory)
        monkeypatch.setattr(fb, "SETUP_READY_WAIT_SECONDS", 2.0)
        monkeypatch.setattr(fb._done, "wait", observed_wait)
        records = []
        owner = threading.Thread(target=lambda: records.append(fb.run_bootstrap(announce=False)))
        waiter = threading.Thread(target=lambda: records.append(fb.run_bootstrap(announce=False)))
        owner.start()
        try:
            assert owner_entered.wait(5)
            waiter.start()
            assert waiter_entered.wait(5)
        finally:
            release_owner.set()
            owner.join(5)
            if waiter.ident is not None:
                waiter.join(5)

        assert not owner.is_alive() and not waiter.is_alive()
        assert inventory_calls == 1
        assert portal.calls == [], "bootstrap inventory never reaches the portal"
        assert len(records) == 2 and records[0] is records[1]

    def test_timed_out_waiter_returns_not_ready_without_replacing_owner(self, portal, monkeypatch):
        fb = self._fresh()
        owner_entered = threading.Event()
        release_owner = threading.Event()
        inventory_calls = 0

        def slow_inventory():
            nonlocal inventory_calls
            inventory_calls += 1
            if inventory_calls == 1:
                owner_entered.set()
                assert release_owner.wait(5)
            return False

        monkeypatch.setattr(fb, "_inventory_other_providers", slow_inventory)
        monkeypatch.setattr(fb, "SETUP_READY_WAIT_SECONDS", 0)
        records = []
        owner = threading.Thread(target=lambda: records.append(fb.run_bootstrap(announce=False)))
        owner.start()
        try:
            assert owner_entered.wait(5)
            waiting = fb.run_bootstrap(announce=False)
            assert fb.current_record() is None
            assert not fb._done.is_set()
        finally:
            release_owner.set()
            owner.join(5)

        assert not owner.is_alive() and len(records) == 1
        assert waiting.error == "free tier bootstrap is still running" and not waiting.has_identity
        assert inventory_calls == 1
        assert portal.calls == [], "bootstrap inventory never reaches the portal"
        assert fb.run_bootstrap(announce=False) is records[0]

    def test_own_key_keeps_inference_and_a_connector_guest_stays_off_active_provider(self, portal, monkeypatch):
        anon_auth.ensure_portal_identity(explicit=True)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-own-key")
        record = self._fresh().run_bootstrap(announce=False)
        assert record.other_providers is True and record.has_identity is True
        assert record.free_tier_account is False, "a connector guest does not carry inference"
        assert record.inference_provider == "openrouter"
        assert _load_auth_store().get("active_provider") != "nous"
        assert portal.minted == 1

    def test_reads_never_mint(self, portal, monkeypatch):
        """status, provider resolution and the connector bearer are reads: with no identity they
        answer 'nothing' and touch no network."""
        monkeypatch.setattr("agent.bedrock_adapter.has_aws_credentials", lambda *_a, **_kw: False)
        from tools.managed_tool_gateway import read_nous_access_token
        assert read_nous_access_token() is None
        with pytest.raises(anon_auth.AuthError):
            resolve_provider("auto")
        from hermes_cli.main import _has_any_provider_configured
        _has_any_provider_configured()
        assert not anon_auth.has_guest()
        assert portal.calls == [], "no read path may reach the portal"
        with pytest.raises(ValueError):
            anon_auth.ensure_portal_identity(explicit=False)

class TestIdentityOfRecordIsTheSharedStore:
    def test_stale_profile_guest_adopts_a_newer_shared_account(self, portal, tmp_path):
        anon_auth.ensure_portal_identity(explicit=True)
        # A sibling profile signed in: the shared store now holds a real account.
        from hermes_cli.auth_nous import _write_shared_nous_state
        _write_shared_nous_state({"access_token": _jwt(client_id="hermes-cli", account_tier="free"),
                                  "refresh_token": "rt-sibling", "expires_at": "2030-01-01T00:00:00+00:00",
                                  "auth_method": "oauth_device_code"}, renewal=False)
        state = anon_auth.ensure_portal_identity(explicit=True)
        assert not anon_auth.is_guest_state(state)
        assert state["refresh_token"] == "rt-sibling"
        assert _load_auth_store()["providers"]["nous"]["refresh_token"] == "rt-sibling"
        assert _shared_store(tmp_path)["refresh_token"] == "rt-sibling", "the profile must never overwrite the shared account"

    def test_shared_guest_never_replaces_a_profile_account(self, portal, tmp_path):
        from hermes_cli.auth_nous import _write_shared_nous_state, persist_nous_credentials
        persist_nous_credentials({"access_token": _jwt(client_id="hermes-cli", account_tier="free"),
                                  "refresh_token": "rt-account", "expires_at": "2030-01-01T00:00:00+00:00",
                                  "auth_method": "oauth_device_code"})
        # A sibling's guest lands in the store afterwards (a mint, or this profile's own shared write
        # having failed); the account's refreshes are then only kept beside it.
        _write_shared_nous_state({"auth_method": anon_auth.ANON_AUTH_METHOD, "anon_token": "anon_sibling",
                                  "account_tier": "anonymous"}, renewal=False)
        before_minted = portal.minted
        state = anon_auth.ensure_portal_identity(explicit=True)
        assert not anon_auth.is_guest_state(state)
        assert state["refresh_token"] == "rt-account"
        assert _load_auth_store()["providers"]["nous"]["refresh_token"] == "rt-account"
        assert portal.minted == before_minted, "must not mint over a profile account"

    def test_shared_guest_never_replaces_an_account_awaiting_relogin(self, portal, tmp_path):
        from hermes_cli.auth import _auth_store_lock, _save_auth_store
        from hermes_cli.auth_nous import _write_shared_nous_state
        _write_shared_nous_state({"auth_method": anon_auth.ANON_AUTH_METHOD, "anon_token": "anon_sibling",
                                  "account_tier": "anonymous"}, renewal=False)
        with _auth_store_lock():
            store = _load_auth_store()
            store.setdefault("providers", {})["nous"] = {
                "auth_method": "oauth_device_code", "portal_base_url": PORTAL,
                "last_auth_error": {"relogin_required": True, "code": "nous_refresh_failed", "provider": "nous"}}
            _save_auth_store(store)
        state = anon_auth.ensure_portal_identity(explicit=True)
        assert state["auth_method"] == "oauth_device_code"
        assert state["last_auth_error"]["relogin_required"] is True, "the re-login prompt must survive"
        assert not anon_auth.is_guest_state(_load_auth_store()["providers"]["nous"])

    def test_mint_persists_before_any_exchange_and_first_use_exchanges_once(self, portal, monkeypatch):
        first = claimed_trial(monkeypatch)
        assert anon_auth.is_guest_state(first) and "access_token" not in first
        assert [p for _, p in portal.calls] == ["/api/anonymous/create"], "mint alone; exchange is lazy"
        from hermes_cli.auth_nous import resolve_nous_runtime_credentials
        creds = resolve_nous_runtime_credentials()
        assert creds["api_key"]
        assert portal.minted == 1, "a stored credential is exchanged, never re-minted"
        assert [p for _, p in portal.calls].count("/api/anonymous/token") == 1

    def test_clearing_a_dead_guest_leaves_a_sibling_identity_alone(self, portal, tmp_path):
        anon_auth.ensure_portal_identity(explicit=True)
        from hermes_cli.auth_nous import _write_shared_nous_state
        _write_shared_nous_state({"access_token": _jwt(client_id="hermes-cli"), "refresh_token": "rt-sibling",
                                  "expires_at": "2030-01-01T00:00:00+00:00", "auth_method": "oauth_device_code"},
                                 renewal=False)
        anon_auth.clear_dead_guest("test")
        assert "nous" not in _load_auth_store().get("providers", {})
        assert _shared_store(tmp_path)["refresh_token"] == "rt-sibling"

    def test_lock_order_is_profile_then_shared(self, portal, monkeypatch):
        order = []
        from hermes_cli import auth as auth_mod, auth_nous
        real_profile, real_shared = auth_mod._auth_store_lock, auth_nous._nous_shared_store_lock
        from contextlib import contextmanager

        @contextmanager
        def profile(*a, **k):
            order.append("profile")
            with real_profile(*a, **k):
                yield

        @contextmanager
        def shared(*a, **k):
            order.append("shared")
            with real_shared(*a, **k):
                yield
        monkeypatch.setattr(auth_mod, "_auth_store_lock", profile)
        monkeypatch.setattr(auth_nous, "_nous_shared_store_lock", shared)
        anon_auth.ensure_portal_identity(explicit=True)
        assert order[:2] == ["profile", "shared"]


class TestConnectorTokenPath:
    def test_opt_out_hides_the_free_tier_from_connectors_including_cached_tokens(self, portal, monkeypatch):
        anon_auth.ensure_portal_identity(explicit=True)
        from tools import managed_tool_gateway as mtg
        assert mtg.read_nous_access_token()  # now a cached, valid JWT exists
        _write_config(monkeypatch, guest=False)
        assert mtg.peek_nous_access_token() is None
        assert mtg.read_nous_access_token() is None

    def test_connector_path_replaces_a_dead_credential_once(self, portal):
        first = anon_auth.ensure_portal_identity(explicit=True)
        from hermes_cli.auth import _auth_store_lock, _save_auth_store
        with _auth_store_lock():
            store = _load_auth_store()
            store["providers"]["nous"]["expires_at"] = "2000-01-01T00:00:00+00:00"
            store["providers"]["nous"]["access_token"] = _jwt(exp=1)
            _save_auth_store(store)
        portal.dead_tokens.add(first["anon_token"])
        from tools import managed_tool_gateway as mtg
        token = mtg.read_nous_access_token()
        assert token and token != _jwt(exp=1)
        assert _load_auth_store()["providers"]["nous"]["anon_token"] != first["anon_token"]
        assert portal.minted == 2
