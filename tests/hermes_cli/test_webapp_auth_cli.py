"""Tests for ``hermes webapp register``, ``hermes webapp password``, CLI parsing,
and updated auth-gate / plugin skip messages.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import hermes_yaml as yaml
import pytest

from hermes_cli import dashboard_password, webapp_access, webapp_launcher


def _reg_args(**overrides) -> argparse.Namespace:
    defaults = {
        "lan": False,
        "public_url": None,
        "redirect_uri": None,
        "name": None,
        "portal_url": None,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


@pytest.fixture()
def reg_env(tmp_path, monkeypatch):
    """Isolated HERMES_HOME + fake Nous Portal (no network) for ``hermes webapp register`` tests."""
    from hermes_cli import auth, dashboard_register

    root = tmp_path / "hermes-home"
    root.mkdir(mode=0o700)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
    monkeypatch.delenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", raising=False)
    monkeypatch.delenv("HERMES_DASHBOARD_PUBLIC_URL", raising=False)
    monkeypatch.setenv("HERMES_DASHBOARD_PORTAL_URL", "https://portal.example.test")

    clients: dict[str, dict] = {}
    requests: list[dict] = []

    def fake_register(
        *,
        access_token,
        portal_base_url,
        name,
        custom_redirect_uri,
        existing_client_id=None,
        timeout=15.0,
    ):
        requests.append({
            "access_token": access_token,
            "portal": portal_base_url,
            "name": name,
            "callback": custom_redirect_uri,
            "client_id": existing_client_id,
        })
        if existing_client_id and existing_client_id in clients and clients[existing_client_id]["portal"] == portal_base_url:
            client_id = existing_client_id
            effective_name = name or clients[client_id]["name"]
        else:
            client_id = f"agent:webapp-{len(clients) + 1}"
            effective_name = name or "webapp_auto"
        clients[client_id] = {
            "portal": portal_base_url,
            "name": effective_name,
            "callback": custom_redirect_uri,
        }
        return {"client_id": client_id, "name": effective_name}

    monkeypatch.setattr(dashboard_register, "_register_self_hosted_client", fake_register)
    monkeypatch.setattr(auth, "resolve_nous_access_token", lambda: "tok_test_nous")
    monkeypatch.setattr(webapp_access, "lan_address", lambda: "192.168.1.42")
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: False)
    return SimpleNamespace(root=root, clients=clients, requests=requests)


def _read_registration(home: Path) -> dict:
    return json.loads((home / "webapp" / "sign-in-registration.json").read_text(encoding="utf-8"))


def _read_config(home: Path) -> dict:
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8")) or {}


# ---------------------------------------------------------------------------
# hermes webapp register — default auto-detection
# ---------------------------------------------------------------------------


class TestWebappRegisterDefaults:
    def test_uses_configured_public_url_first(self, reg_env, capsys):
        (reg_env.root / "config.yaml").write_text(
            "webapp:\n  enabled: true\n  host: 100.64.1.5\n  public_url: https://my.example.test\n",
            encoding="utf-8",
        )
        assert webapp_access.cmd_webapp_register(_reg_args()) == 0
        assert reg_env.requests[-1]["callback"] == "https://my.example.test/auth/callback"
        assert reg_env.requests[-1]["name"].startswith("webapp_")
        record = _read_registration(reg_env.root)
        assert record == {
            "own_client": True,
            "portal": "https://portal.example.test",
            "client_id": "agent:webapp-1",
            "callback": "https://my.example.test/auth/callback",
        }
        out = capsys.readouterr().out
        assert "agent:webapp-1" in out
        assert "https://my.example.test/auth/callback" in out
        assert "plain HTTP" not in out
        assert "hermes dashboard" not in out

    @pytest.mark.parametrize(
        ("host", "port", "expected_cb"),
        [
            ("100.64.1.5", 9120, "http://100.64.1.5:9120/auth/callback"),
            ("fd7a:115c:a1e0::5", 9333, "http://[fd7a:115c:a1e0::5]:9333/auth/callback"),
        ],
    )
    def test_uses_specific_host_when_no_public_url(self, reg_env, capsys, host, port, expected_cb):
        (reg_env.root / "config.yaml").write_text(
            f"webapp:\n  enabled: true\n  host: {host}\n  port: {port}\n",
            encoding="utf-8",
        )
        assert webapp_access.cmd_webapp_register(_reg_args()) == 0
        assert reg_env.requests[-1]["callback"] == expected_cb
        out = capsys.readouterr().out
        assert "plain HTTP" in out

    def test_falls_back_to_detected_lan_ip(self, reg_env, capsys):
        (reg_env.root / "config.yaml").write_text("webapp:\n  port: 9444\n", encoding="utf-8")
        assert webapp_access.cmd_webapp_register(_reg_args()) == 0
        assert reg_env.requests[-1]["callback"] == "http://192.168.1.42:9444/auth/callback"
        out = capsys.readouterr().out
        assert "http://192.168.1.42:9444/auth/callback" in out
        assert "plain HTTP" in out
        assert "hermes webapp --host 0.0.0.0" in out

    def test_no_lan_ip_exits_nonzero_with_flag_hint(self, reg_env, monkeypatch, capsys):
        monkeypatch.setattr(webapp_access, "lan_address", lambda: None)
        assert webapp_access.cmd_webapp_register(_reg_args()) == 1
        assert reg_env.requests == []
        out = capsys.readouterr().out
        assert "--public-url" in out and "--redirect-uri" in out


# ---------------------------------------------------------------------------
# hermes webapp register — --lan, --public-url, --redirect-uri
# ---------------------------------------------------------------------------


class TestWebappRegisterModes:
    def test_lan_enables_wildcard_clears_public_url_preserves_comments_and_leaves_dotenv_alone(
        self, reg_env, capsys
    ):
        (reg_env.root / "config.yaml").write_text(
            "# top comment\nmodel: foo  # keep\nwebapp:\n  enabled: false\n  public_url: https://old.example.test\n",
            encoding="utf-8",
        )
        env_path = reg_env.root / ".env"
        env_path.write_text(
            "HERMES_DASHBOARD_OAUTH_CLIENT_ID=agent:dashboard-99\n"
            "HERMES_DASHBOARD_PUBLIC_URL=https://dash.example.test\n",
            encoding="utf-8",
        )
        env_before = env_path.read_bytes()

        assert webapp_access.cmd_webapp_register(_reg_args(lan=True)) == 0
        assert reg_env.requests[-1]["callback"] == "http://192.168.1.42:9120/auth/callback"
        assert reg_env.requests[-1]["client_id"] is None  # never touches dashboard's client id

        raw_cfg = (reg_env.root / "config.yaml").read_text(encoding="utf-8")
        assert "# top comment" in raw_cfg and "# keep" in raw_cfg
        cfg = _read_config(reg_env.root)
        assert cfg["webapp"]["enabled"] is True
        assert cfg["webapp"]["host"] == "0.0.0.0"
        assert "public_url" not in cfg["webapp"]
        assert env_path.read_bytes() == env_before

        out = capsys.readouterr().out
        assert "Cleared webapp.public_url" in out
        assert "plain HTTP" in out
        assert "gateway restart" in out
        assert "hermes dashboard" not in out

    def test_lan_preserves_existing_specific_host_ip(self, reg_env):
        (reg_env.root / "config.yaml").write_text(
            "webapp:\n  enabled: false\n  host: 100.64.2.8\n  port: 9222\n",
            encoding="utf-8",
        )
        assert webapp_access.cmd_webapp_register(_reg_args(lan=True)) == 0
        assert reg_env.requests[-1]["callback"] == "http://100.64.2.8:9222/auth/callback"
        cfg = _read_config(reg_env.root)
        assert cfg["webapp"]["enabled"] is True
        assert cfg["webapp"]["host"] == "100.64.2.8"

    def test_public_url_validates_saves_config_and_registers_callback(self, reg_env, capsys):
        (reg_env.root / "config.yaml").write_text("# keep me\nmodel: foo\n", encoding="utf-8")
        assert webapp_access.cmd_webapp_register(
            _reg_args(public_url="https://hermes.example.test/sub/")
        ) == 0
        assert reg_env.requests[-1]["callback"] == "https://hermes.example.test/sub/auth/callback"
        raw_cfg = (reg_env.root / "config.yaml").read_text(encoding="utf-8")
        assert "# keep me" in raw_cfg
        cfg = _read_config(reg_env.root)
        assert cfg["webapp"]["enabled"] is True
        assert cfg["webapp"]["public_url"] == "https://hermes.example.test/sub"
        out = capsys.readouterr().out
        assert "https://hermes.example.test/sub/auth/callback" in out
        assert "plain HTTP" not in out

    def test_public_url_allows_non_loopback_http_with_warning(self, reg_env, capsys):
        (reg_env.root / "config.yaml").write_text("model: foo\n", encoding="utf-8")
        assert webapp_access.cmd_webapp_register(_reg_args(public_url="http://10.0.0.5:9120")) == 0
        assert reg_env.requests[-1]["callback"] == "http://10.0.0.5:9120/auth/callback"
        assert _read_config(reg_env.root)["webapp"]["public_url"] == "http://10.0.0.5:9120"
        assert "plain HTTP" in capsys.readouterr().out

    @pytest.mark.parametrize(
        "bad_url",
        [
            "http://127.0.0.1:9120",
            "https://localhost:9120",
            "http://[::1]:9120",
            "https://foo.localhost:9120",
            "https://user:secret@hermes.example.test",
            "https://hermes.example.test?a=1",
            "https://hermes.example.test#frag",
            "ftp://hermes.example.test",
            "hermes.example.test",
            "",
        ],
    )
    def test_public_url_rejects_invalid_values_without_portal_call(self, reg_env, bad_url):
        (reg_env.root / "config.yaml").write_text("model: foo\n", encoding="utf-8")
        before = (reg_env.root / "config.yaml").read_bytes()
        assert webapp_access.cmd_webapp_register(_reg_args(public_url=bad_url)) == 1
        assert reg_env.requests == []
        assert (reg_env.root / "config.yaml").read_bytes() == before

    def test_redirect_uri_https_non_loopback_saves_public_url(self, reg_env):
        (reg_env.root / "config.yaml").write_text("model: foo\n", encoding="utf-8")
        assert webapp_access.cmd_webapp_register(
            _reg_args(redirect_uri="https://box.example.test/app/auth/callback")
        ) == 0
        assert reg_env.requests[-1]["callback"] == "https://box.example.test/app/auth/callback"
        assert _read_config(reg_env.root)["webapp"]["public_url"] == "https://box.example.test/app"

    def test_redirect_uri_http_or_loopback_does_not_write_public_url(self, reg_env):
        (reg_env.root / "config.yaml").write_text("model: foo\n", encoding="utf-8")
        for uri in ("http://192.168.1.42:9120/auth/callback", "https://localhost:9120/auth/callback"):
            assert webapp_access.cmd_webapp_register(_reg_args(redirect_uri=uri)) == 0
            assert "webapp" not in _read_config(reg_env.root)

    def test_redirect_uri_https_refuses_when_managed_public_url_disagrees_and_allows_matching(
        self, reg_env, tmp_path, monkeypatch, capsys
    ):
        managed = tmp_path / "managed"
        managed.mkdir()
        (managed / "config.yaml").write_text(
            "webapp:\n  public_url: https://admin.example.test\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
        (reg_env.root / "config.yaml").write_text("model: foo\n", encoding="utf-8")

        # Disagreeing HTTPS callback must be refused before contacting Portal.
        assert webapp_access.cmd_webapp_register(
            _reg_args(redirect_uri="https://other.example.test/auth/callback")
        ) == 1
        assert reg_env.requests == []
        assert "managed by your administrator" in capsys.readouterr().out
        assert "webapp" not in _read_config(reg_env.root)

        # Matching HTTPS callback succeeds without writing the managed key.
        assert webapp_access.cmd_webapp_register(
            _reg_args(redirect_uri="https://admin.example.test/auth/callback")
        ) == 0
        assert reg_env.requests[-1]["callback"] == "https://admin.example.test/auth/callback"
        assert "webapp" not in _read_config(reg_env.root)

    def test_redirect_uri_http_refuses_when_public_url_already_set_and_disagrees(self, reg_env, capsys):
        (reg_env.root / "config.yaml").write_text(
            "webapp:\n  public_url: https://old.example.test\n",
            encoding="utf-8",
        )
        before = (reg_env.root / "config.yaml").read_bytes()
        assert webapp_access.cmd_webapp_register(
            _reg_args(redirect_uri="http://192.168.1.42:9120/auth/callback")
        ) == 1
        assert reg_env.requests == []
        assert (reg_env.root / "config.yaml").read_bytes() == before
        out = capsys.readouterr().out
        assert "webapp.public_url" in out
        assert "https://old.example.test" in out

    def test_lan_clears_explicit_null_public_url_via_replace(self, reg_env):
        (reg_env.root / "config.yaml").write_text(
            "webapp:\n  enabled: false\n  public_url: null\n",
            encoding="utf-8",
        )
        assert webapp_access.cmd_webapp_register(_reg_args(lan=True)) == 0
        cfg = _read_config(reg_env.root)
        assert cfg["webapp"]["enabled"] is True
        assert cfg["webapp"]["host"] == "0.0.0.0"
        assert "public_url" not in cfg["webapp"]

    @pytest.mark.parametrize(
        "bad_uri",
        [
            "https://hermes.example.test/wrong",
            "ftp://hermes.example.test/auth/callback",
            "https://u:p@hermes.example.test/auth/callback",
            "https://hermes.example.test/auth/callback?x=1",
            "https://hermes.example.test/auth/callback#frag",
            "not-a-uri",
        ],
    )
    def test_redirect_uri_rejects_invalid_values(self, reg_env, bad_uri):
        assert webapp_access.cmd_webapp_register(_reg_args(redirect_uri=bad_uri)) == 1
        assert reg_env.requests == []


# ---------------------------------------------------------------------------
# hermes webapp register — idempotency, flags, refusals, profiles, E2E
# ---------------------------------------------------------------------------


class TestWebappRegisterLifecycleAndSecurity:
    def test_idempotent_rerun_and_in_place_update_and_explicit_name_and_portal(self, reg_env, capsys):
        (reg_env.root / "config.yaml").write_text("model: foo\n", encoding="utf-8")

        # 1. Initial registration with --name
        assert webapp_access.cmd_webapp_register(_reg_args(lan=True, name="lab_box")) == 0
        assert len(reg_env.requests) == 1
        assert reg_env.requests[0]["name"] == "lab_box"
        assert reg_env.requests[0]["client_id"] is None
        assert 'Registered Webapp OAuth client "lab_box"' in capsys.readouterr().out

        reg_file = reg_env.root / "webapp" / "sign-in-registration.json"
        if os.name != "nt":
            assert stat.S_IMODE(reg_file.stat().st_mode) == 0o600
            assert stat.S_IMODE(reg_file.parent.stat().st_mode) == 0o700

        # 2. Same callback, same portal, no --name -> skips redundant Portal POST
        assert webapp_access.cmd_webapp_register(_reg_args(lan=True)) == 0
        assert len(reg_env.requests) == 1
        assert "Updated Webapp OAuth client" in capsys.readouterr().out

        # 3. Same callback, explicit --name -> posts rename to Portal in place
        assert webapp_access.cmd_webapp_register(_reg_args(lan=True, name="lab_box_v2")) == 0
        assert len(reg_env.requests) == 2
        assert reg_env.requests[-1]["client_id"] == "agent:webapp-1"
        assert reg_env.requests[-1]["name"] == "lab_box_v2"

        # 4. Different callback -> updates existing client in place
        assert webapp_access.cmd_webapp_register(_reg_args(public_url="https://moved.example.test")) == 0
        assert len(reg_env.requests) == 3
        assert reg_env.requests[-1]["client_id"] == "agent:webapp-1"
        assert reg_env.requests[-1]["callback"] == "https://moved.example.test/auth/callback"
        assert _read_registration(reg_env.root)["client_id"] == "agent:webapp-1"

        # 5. Different --portal-url -> registers a new client on that portal
        assert webapp_access.cmd_webapp_register(
            _reg_args(public_url="https://moved.example.test", portal_url="https://staging.portal.test")
        ) == 0
        assert len(reg_env.requests) == 4
        assert reg_env.requests[-1]["portal"] == "https://staging.portal.test"
        assert reg_env.requests[-1]["client_id"] is None
        assert _read_registration(reg_env.root)["portal"] == "https://staging.portal.test"

    def test_managed_install_refuses_cleanly(self, reg_env, monkeypatch, capsys):
        monkeypatch.setattr("hermes_cli.config.is_managed", lambda: True)
        assert webapp_access.cmd_webapp_register(_reg_args(lan=True)) == 1
        assert reg_env.requests == []
        assert "not available in a managed" in capsys.readouterr().out

    def test_managed_config_key_refuses_before_hitting_portal(self, reg_env, tmp_path, monkeypatch, capsys):
        managed = tmp_path / "managed"
        managed.mkdir()
        (managed / "config.yaml").write_text("webapp:\n  host: 127.0.0.1\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
        (reg_env.root / "config.yaml").write_text("model: foo\n", encoding="utf-8")
        before = (reg_env.root / "config.yaml").read_bytes()

        assert webapp_access.cmd_webapp_register(_reg_args(lan=True)) == 1
        assert reg_env.requests == []
        assert (reg_env.root / "config.yaml").read_bytes() == before
        assert "managed by your administrator" in capsys.readouterr().out

    def test_not_logged_in_exits_nonzero_with_setup_hint(self, reg_env, monkeypatch, capsys):
        from hermes_cli.auth import AuthError

        err = AuthError("not logged in", provider="nous", relogin_required=True)
        monkeypatch.setattr("hermes_cli.auth.resolve_nous_access_token", lambda: (_ for _ in ()).throw(err))
        assert webapp_access.cmd_webapp_register(_reg_args()) == 1
        out = capsys.readouterr().out
        assert "not logged into Nous Portal" in out
        assert "hermes setup" in out

    def test_named_profile_targets_multiplexed_gateway_home(self, reg_env, monkeypatch):
        (reg_env.root / "config.yaml").write_text("model: default\n", encoding="utf-8")
        profile = reg_env.root / "profiles" / "work"
        profile.mkdir(parents=True)
        (profile / "config.yaml").write_text("model: work\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(profile))

        assert webapp_access.cmd_webapp_register(_reg_args(public_url="https://work.example.test")) == 0
        # Multiplexed profile writes to the default gateway home, leaving profile config untouched.
        assert _read_registration(reg_env.root)["callback"] == "https://work.example.test/auth/callback"
        assert not (profile / "webapp" / "sign-in-registration.json").exists()
        assert _read_config(reg_env.root)["webapp"]["public_url"] == "https://work.example.test"
        assert (profile / "config.yaml").read_text(encoding="utf-8") == "model: work\n"

    def test_named_profile_resolves_nous_account_and_portal_in_target_gateway_home(self, reg_env, monkeypatch):
        from agent.secret_scope import get_secret
        from hermes_constants import get_hermes_home

        (reg_env.root / "config.yaml").write_text("model: default\n", encoding="utf-8")
        (reg_env.root / ".env").write_text("HERMES_DASHBOARD_PORTAL_URL=https://gateway.portal.test\n", encoding="utf-8")
        profile = reg_env.root / "profiles" / "work"
        profile.mkdir(parents=True)
        (profile / "config.yaml").write_text("model: work\n", encoding="utf-8")
        (profile / ".env").write_text("HERMES_DASHBOARD_PORTAL_URL=https://profile.portal.test\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(profile))
        monkeypatch.delenv("HERMES_DASHBOARD_PORTAL_URL", raising=False)

        observed: list[tuple[str, Path, str]] = []

        def fake_token():
            observed.append(("token", get_hermes_home().resolve(), get_secret("HERMES_DASHBOARD_PORTAL_URL") or ""))
            return "tok-default-gateway"

        def fake_portal(override=None):
            observed.append(("portal", get_hermes_home().resolve(), str(override or "")))
            return (override or "https://portal.example.test").rstrip("/")

        monkeypatch.setattr("hermes_cli.auth.resolve_nous_access_token", fake_token)
        monkeypatch.setattr("hermes_cli.dashboard_register._resolve_portal_base_url", fake_portal)

        assert webapp_access.cmd_webapp_register(_reg_args(public_url="https://work.example.test")) == 0
        assert observed == [
            ("portal", reg_env.root.resolve(), "https://gateway.portal.test"),
            ("token", reg_env.root.resolve(), "https://gateway.portal.test"),
        ]
        assert reg_env.requests[-1]["portal"] == "https://gateway.portal.test"
        # Caller profile's HERMES_HOME must be restored after registration.
        assert get_hermes_home().resolve() == profile.resolve()

    def test_standalone_profile_targets_own_home(self, reg_env, monkeypatch):
        profile = reg_env.root / "profiles" / "solo"
        profile.mkdir(parents=True)
        (profile / "config.yaml").write_text("gateway:\n  standalone: true\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(profile))

        assert webapp_access.cmd_webapp_register(_reg_args(lan=True)) == 0
        assert _read_registration(profile)["callback"] == "http://192.168.1.42:9120/auth/callback"
        assert not (reg_env.root / "webapp" / "sign-in-registration.json").exists()
        assert _read_config(profile)["webapp"]["host"] == "0.0.0.0"

    def test_deleted_profile_is_refused(self, reg_env, monkeypatch, capsys):
        ghost = reg_env.root / "profiles" / "ghost"
        monkeypatch.setenv("HERMES_HOME", str(ghost))
        assert webapp_access.cmd_webapp_register(_reg_args()) == 1
        assert reg_env.requests == []
        assert "Error:" in capsys.readouterr().err

    def test_use_own_sign_in_activates_registered_client_without_dotenv(self, reg_env, tmp_path, monkeypatch):
        from gateway.webapp_listener import WebappMount, use_own_sign_in
        from hermes_cli.dashboard_auth import clear_providers, get_provider, listener_client
        from hermes_cli.dashboard_auth.registry import register_global_provider
        from plugins.dashboard_auth import nous as nous_plugin

        for attr in ("_current", "_swap"):
            monkeypatch.setattr(listener_client, attr, None)
        clear_providers()
        try:
            assert webapp_access.cmd_webapp_register(_reg_args(lan=True)) == 0
            assert not (reg_env.root / ".env").exists()

            # Register the Nous plugin with NO .env client_id — it skips initial registration
            # but still offers its listener_client swap hook.
            ctx = SimpleNamespace(register_dashboard_auth_provider=register_global_provider)
            nous_plugin.register(ctx)
            assert get_provider("nous") is None

            undo = use_own_sign_in(WebappMount(dist=tmp_path, home=reg_env.root))
            assert undo is not None
            try:
                provider = get_provider("nous")
                assert provider is not None
                assert provider._client_id == "agent:webapp-1"
                assert provider._portal_url == "https://portal.example.test"
            finally:
                undo()
            assert get_provider("nous") is None
        finally:
            clear_providers()


# ---------------------------------------------------------------------------
# hermes webapp password (and backward-compat hermes dashboard password)
# ---------------------------------------------------------------------------


class TestWebappPassword:
    def _run_password(self, tmp_path, monkeypatch, *, command: str, password: str, username: str | None = "ops"):
        from plugins.dashboard_auth.basic import _verify_password

        home = tmp_path / f"home-{command}"
        home.mkdir(mode=0o700)
        (home / "config.yaml").write_text("model: x\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
        monkeypatch.setattr("hermes_cli.config.is_managed", lambda: False)
        monkeypatch.setattr("hermes_cli.web_server_port_holder.running_gateway", lambda: None)
        monkeypatch.setattr("hermes_cli.main_dashboard._find_stale_dashboard_pids", lambda **_kw: [])

        fake_stdin = io.TextIOWrapper(io.BytesIO((password + "\n").encode("utf-8")), encoding="utf-8")
        monkeypatch.setattr("sys.stdin", fake_stdin)

        args = argparse.Namespace(username=username, password_stdin=True)
        fn = dashboard_password.cmd_webapp_password if command == "webapp" else dashboard_password.cmd_dashboard_password
        rc = fn(args)
        assert rc == 0
        basic = _read_config(home)["dashboard"]["basic_auth"]
        assert basic["username"] == (username or "admin")
        assert _verify_password(password, basic["password_hash"])
        assert basic["secret"]
        return home

    def test_webapp_password_writes_hash_and_prints_webapp_wording(self, tmp_path, monkeypatch, capsys):
        secret_pw = "throwaway-webapp-pw-941"
        self._run_password(tmp_path, monkeypatch, command="webapp", password=secret_pw)
        out = capsys.readouterr().out
        assert secret_pw not in out
        assert "Webapp sign-in set for user 'ops'" in out
        assert "hermes webapp --host 0.0.0.0" in out
        assert "hermes gateway restart" in out
        assert "hermes dashboard" not in out

    def test_dashboard_password_keeps_backward_compatible_wording(self, tmp_path, monkeypatch, capsys):
        secret_pw = "throwaway-dash-pw-942"
        self._run_password(tmp_path, monkeypatch, command="dashboard", password=secret_pw)
        out = capsys.readouterr().out
        assert secret_pw not in out
        assert "Dashboard sign-in set for user 'ops'" in out
        assert "A gateway or hermes dashboard / hermes serve started from now on uses it." in out

    def test_webapp_password_profile_scope_names_webapp_password(self, tmp_path, monkeypatch):
        root = tmp_path / ".hermes"
        profile = root / "profiles" / "work"
        profile.mkdir(parents=True)
        monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
        monkeypatch.setattr("hermes_cli.gateway._profile_arg", lambda _h: "--profile work")
        lines = dashboard_password._profile_scope_lines(profile, command_name="webapp")
        joined = "\n".join(lines)
        assert "hermes -p default webapp password." in joined
        assert "dashboard password" not in joined


# ---------------------------------------------------------------------------
# Full CLI argparse routing for hermes webapp & subcommands
# ---------------------------------------------------------------------------


class TestWebappArgparse:
    def test_full_cli_parser_routes_bare_webapp_and_nested_subcommands(self):
        from hermes_cli import main as cli_main
        from hermes_cli.subcommands import webapp as webapp_subcmd

        parser, subparsers = cli_main._build_cli_parser()

        bare = cli_main._parse_cli_args(parser, subparsers, ["webapp"])
        assert bare.func is cli_main.cmd_webapp
        assert bare.host is None and bare.status is False

        hosted = cli_main._parse_cli_args(parser, subparsers, ["webapp", "--host", "0.0.0.0"])
        assert hosted.func is cli_main.cmd_webapp
        assert hosted.host == "0.0.0.0"

        status = cli_main._parse_cli_args(parser, subparsers, ["webapp", "--status"])
        assert status.func is cli_main.cmd_webapp
        assert status.status is True

        reg_lan = cli_main._parse_cli_args(
            parser, subparsers, ["webapp", "register", "--lan", "--name", "my_box"]
        )
        assert reg_lan.func is webapp_subcmd._cmd_webapp_register
        assert reg_lan.lan is True and reg_lan.name == "my_box"

        reg_pub = cli_main._parse_cli_args(
            parser,
            subparsers,
            [
                "webapp",
                "register",
                "--public-url",
                "https://h.example.test",
                "--portal-url",
                "https://p.example.test",
            ],
        )
        assert reg_pub.func is webapp_subcmd._cmd_webapp_register
        assert reg_pub.public_url == "https://h.example.test"
        assert reg_pub.portal_url == "https://p.example.test"

        reg_cb = cli_main._parse_cli_args(
            parser, subparsers, ["webapp", "register", "--redirect-uri", "https://h.example.test/auth/callback"]
        )
        assert reg_cb.func is webapp_subcmd._cmd_webapp_register
        assert reg_cb.redirect_uri == "https://h.example.test/auth/callback"

        with pytest.raises(SystemExit):
            cli_main._parse_cli_args(
                parser, subparsers, ["webapp", "register", "--lan", "--public-url", "https://h.example.test"]
            )

        pw = cli_main._parse_cli_args(
            parser, subparsers, ["webapp", "password", "--username", "ops", "--password-stdin"]
        )
        assert pw.func is webapp_subcmd._cmd_webapp_password
        assert pw.username == "ops" and pw.password_stdin is True


# ---------------------------------------------------------------------------
# Cleaned-up plugin skip reasons & auth-gate error messages
# ---------------------------------------------------------------------------


class TestAuthHintMessages:
    def test_plugin_skip_reasons_omit_insecure_and_point_to_webapp_cli(self, monkeypatch):
        from plugins.dashboard_auth import basic, nous, self_hosted

        ctx = MagicMock()

        monkeypatch.delenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", raising=False)
        monkeypatch.delenv("HERMES_DASHBOARD_PORTAL_URL", raising=False)
        monkeypatch.setattr(nous, "_load_config_oauth_section", dict)
        nous.register(ctx)
        assert "--insecure" not in nous.LAST_SKIP_REASON
        assert "hermes webapp register" in nous.LAST_SKIP_REASON
        assert "HERMES_DASHBOARD_OAUTH_CLIENT_ID" in nous.LAST_SKIP_REASON
        assert "dashboard.oauth.client_id" in nous.LAST_SKIP_REASON

        monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "bad-prefix")
        nous.register(ctx)
        assert "--insecure" not in nous.LAST_SKIP_REASON
        assert "Fly" not in nous.LAST_SKIP_REASON
        assert "hermes webapp register" in nous.LAST_SKIP_REASON

        monkeypatch.delenv("HERMES_DASHBOARD_BASIC_AUTH_USERNAME", raising=False)
        monkeypatch.setattr(basic, "_load_config_basic_auth_section", dict)
        basic.register(ctx)
        assert "--insecure" not in basic.LAST_SKIP_REASON
        assert "hermes webapp password" in basic.LAST_SKIP_REASON

        monkeypatch.delenv("HERMES_DASHBOARD_OIDC_ISSUER", raising=False)
        monkeypatch.delenv("HERMES_DASHBOARD_OIDC_CLIENT_ID", raising=False)
        monkeypatch.setattr(self_hosted, "_load_config_oauth_section", dict)
        self_hosted.register(ctx)
        assert "--insecure" not in self_hosted.LAST_SKIP_REASON

    def test_no_auth_provider_message_and_gated_note_point_to_webapp_cli(self, monkeypatch):
        from hermes_cli import web_server

        # Webapp listener (listener_public_url set on app.state) points solely to hermes webapp.
        monkeypatch.setattr(web_server.app.state, "listener_public_url", "", raising=False)
        webapp_msg = web_server._no_auth_provider_message("0.0.0.0")
        assert "--insecure" not in webapp_msg
        assert "hermes dashboard register" not in webapp_msg
        assert "hermes webapp password" in webapp_msg
        assert "hermes webapp register" in webapp_msg
        assert "dashboard.basic_auth" in webapp_msg
        assert "HERMES_DASHBOARD_SESSION_TOKEN" in webapp_msg

        # Legacy standalone dashboard/serve listener (listener_public_url absent) includes
        # dashboard.oauth.client_id / HERMES_DASHBOARD_OAUTH_CLIENT_ID so standalone restarts work.
        monkeypatch.delattr(web_server.app.state, "listener_public_url", raising=False)
        standalone_msg = web_server._no_auth_provider_message("0.0.0.0")
        assert "--insecure" not in standalone_msg
        assert "dashboard.oauth.client_id" in standalone_msg
        assert "HERMES_DASHBOARD_OAUTH_CLIENT_ID" in standalone_msg
        assert "hermes webapp register" in standalone_msg

        note = webapp_launcher._gated_note("0.0.0.0")
        assert note is not None
        assert "hermes webapp register" in note
        assert "hermes webapp password" in note
        assert "hermes dashboard password" not in note

    def test_no_auth_provider_message_reads_skip_reasons_from_registry(self, monkeypatch):
        from hermes_cli import web_server
        from hermes_cli.dashboard_auth.registry import clear_providers, record_skip_reason

        clear_providers()
        try:
            record_skip_reason("nous", "client_id missing")
            msg = web_server._no_auth_provider_message("0.0.0.0")
            assert "• nous: client_id missing" in msg
            record_skip_reason("nous", "")
            assert "• nous: client_id missing" not in web_server._no_auth_provider_message("0.0.0.0")
        finally:
            clear_providers()

    def test_auth_plugin_unload_clears_skip_reason_only_for_owning_home(self, tmp_path):
        import logging
        from hermes_cli import web_server
        from hermes_cli.dashboard_auth.registry import clear_providers, list_skip_reasons, record_skip_reason
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        from plugins.dashboard_auth._shared import SkipRegistration, register_provider

        class _FakeProvider:
            name = "basic"
            supports_session = True
            interactive_login = True

        unload_cbs = []

        class _FakeCtx:
            def on_unload(self, cb):
                unload_cbs.append(cb)

            def register_dashboard_auth_provider(self, _provider):
                raise AssertionError("should not register when skipped")

        def _missing_settings():
            raise SkipRegistration("dashboard.basic_auth.username is not set")

        home_a = tmp_path / "home-a"
        home_b = tmp_path / "home-b"
        clear_providers()
        try:
            tok_b = set_hermes_home_override(home_b)
            try:
                record_skip_reason("basic", "home-b reason")
            finally:
                reset_hermes_home_override(tok_b)

            tok_a = set_hermes_home_override(home_a)
            try:
                register_provider(_FakeCtx(), logging.getLogger("test"), "basic", _FakeProvider, _missing_settings)
                assert "• basic: dashboard.basic_auth.username is not set" in web_server._no_auth_provider_message("0.0.0.0")
                assert len(unload_cbs) == 1
                # Simulates disabling the plugin and reloading under home_a.
                unload_cbs[0]()
                assert "basic" not in list_skip_reasons()
                assert "• basic:" not in web_server._no_auth_provider_message("0.0.0.0")
            finally:
                reset_hermes_home_override(tok_a)

            # Home B's skip reason must remain untouched.
            assert list_skip_reasons(scope=str(home_b)).get("basic") == "home-b reason"
        finally:
            clear_providers()
