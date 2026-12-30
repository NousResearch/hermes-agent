"""Tests for hermes_cli/webhook.py — webhook subscription CLI."""

import json
import os
import pytest
import stat
import threading
from argparse import Namespace

from agent.secret_scope import (
    reset_multiplex_context, reset_secret_scope, set_multiplex_context, set_secret_scope,
)
from hermes_cli.webhook import (
    webhook_command,
    _get_webhook_base_url,
    _get_webhook_config,
    _is_webhook_enabled,
    _load_subscriptions,
    _mutate_subscriptions,
    _subscriptions_path,
)

@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    # Default: webhooks enabled (most tests need this)
    monkeypatch.setattr(
        "hermes_cli.webhook._is_webhook_enabled", lambda: True
    )

def _make_args(**kwargs):
    defaults = {
        "webhook_action": None,
        "name": "",
        "prompt": "",
        "events": "",
        "description": "",
        "skills": "",
        "deliver": "log",
        "deliver_chat_id": "",
        "secret": "",
        "route_profile": None,
        "payload": "",
        "script": "",
    }
    defaults.update(kwargs)
    return Namespace(**defaults)

@pytest.mark.parametrize("host", [None, "", "0.0.0.0", "::"])
def test_webhook_base_url_maps_wildcard_hosts_to_localhost(monkeypatch, host):
    monkeypatch.setattr(
        "hermes_cli.webhook._get_webhook_config",
        lambda: {"extra": {"host": host, "port": 9123}},
    )
    assert _get_webhook_base_url() == "http://localhost:9123"

class TestSubscribe:

    def test_auto_secret(self):
        webhook_command(_make_args(webhook_action="subscribe", name="s"))
        secret = _load_subscriptions()["s"]["secret"]
        assert len(secret) > 20

    @pytest.mark.parametrize("given", ["", "operator-supplied-hmac-secret-value"])
    def test_output_never_contains_full_secret(self, capsys, given):
        for _ in range(2):  # create, then update
            webhook_command(_make_args(webhook_action="subscribe", name="s", secret=given))
            out = capsys.readouterr().out
            secret = _load_subscriptions()["s"]["secret"]
            assert secret not in out
            assert "webhook_subscriptions.json" in out

    def test_profile_binding_and_secret_survive_update(self, tmp_path, capsys):
        profile_dir = tmp_path / "profiles" / "compta"
        profile_dir.mkdir(parents=True)
        (profile_dir / "config.yaml").write_text("{}\n")  # identity marker

        webhook_command(_make_args(
            webhook_action="subscribe", name="notifier", route_profile="compta"
        ))
        created = _load_subscriptions()["notifier"]
        first_secret = created["secret"]
        assert created["profile"] == "compta"
        assert "/p/compta/webhooks/notifier" in capsys.readouterr().out

        webhook_command(_make_args(
            webhook_action="subscribe", name="notifier", description="updated"
        ))
        updated = _load_subscriptions()["notifier"]
        assert updated["profile"] == "compta"
        assert updated["secret"] == first_secret

    def test_rejects_unknown_profile_without_replacing_subscription(self, capsys):
        webhook_command(_make_args(
            webhook_action="subscribe", name="notifier", secret="original"
        ))
        webhook_command(_make_args(
            webhook_action="subscribe", name="notifier", route_profile="missing"
        ))

        assert _load_subscriptions()["notifier"]["secret"] == "original"

    def test_stale_update_cannot_restore_concurrently_removed_or_disabled_route(self, monkeypatch):
        import hermes_cli.webhook as webhook_module

        webhook_command(_make_args(
            webhook_action="subscribe", name="notifier", secret="original"
        ))
        original_load = _load_subscriptions
        pause = {"loaded": threading.Event(), "allow": threading.Event()}
        errors = []

        def load_with_paused_update():
            subscriptions = original_load()
            if threading.current_thread().name == "stale-webhook-update":
                pause["loaded"].set()
                if not pause["allow"].wait(timeout=5):
                    raise AssertionError("timed out waiting to resume stale update")
            return subscriptions

        monkeypatch.setattr("hermes_cli.webhook._load_subscriptions", load_with_paused_update)

        def update_route():
            try:
                webhook_command(_make_args(
                    webhook_action="subscribe", name="notifier", description="stale update"
                ))
            except BaseException as exc:  # surfaced in the test thread below
                errors.append(exc)

        def start_stale_update():
            worker = threading.Thread(target=update_route, name="stale-webhook-update")
            worker.start()
            assert pause["loaded"].wait(timeout=5)
            return worker

        worker = start_stale_update()
        webhook_command(_make_args(webhook_action="remove", name="notifier"))
        pause["allow"].set()
        worker.join(timeout=5)

        assert not worker.is_alive()
        assert errors == []
        assert "notifier" not in original_load()

        webhook_command(_make_args(
            webhook_action="subscribe", name="notifier", secret="replacement"
        ))
        pause = {"loaded": threading.Event(), "allow": threading.Event()}
        worker = start_stale_update()

        def disable(subscriptions):
            subscriptions["notifier"]["enabled"] = False

        webhook_module._mutate_subscriptions(disable)
        pause["allow"].set()
        worker.join(timeout=5)

        assert not worker.is_alive()
        assert errors == []
        assert original_load()["notifier"]["enabled"] is False

    def test_profile_rebind_rotates_secret_without_exposing_mixed_record(
        self, tmp_path, monkeypatch
    ):
        from gateway.config import PlatformConfig
        from gateway.platforms.webhook import WebhookAdapter

        profile_dir = tmp_path / "profiles" / "compta"
        profile_dir.mkdir(parents=True)
        (profile_dir / "config.yaml").write_text("{}\n")  # identity marker
        monkeypatch.setattr("hermes_cli.webhook.time.strftime", lambda *_a: "2026-01-01T00:00:00Z")
        # One char shorter than the rotated secret: "default" -> "compta" then keeps the file size equal.
        webhook_command(_make_args(
            webhook_action="subscribe", name="notifier", secret="old-profile-secret-ab"
        ))

        old_record = _load_subscriptions()["notifier"]
        adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={"secret": "global"}))
        adapter._reload_dynamic_routes()
        initial_stat = _subscriptions_path().stat()
        monkeypatch.setattr("hermes_cli.webhook.secrets.token_urlsafe", lambda _n: "rotated-profile-secret")
        webhook_command(_make_args(
            webhook_action="subscribe", name="notifier", route_profile="compta"
        ))

        new_record = _load_subscriptions()["notifier"]
        new_state = (new_record["profile"], new_record["secret"])
        # Same size + restored mtime: only the rename's new inode reveals the change to the gateway.
        os.utime(
            _subscriptions_path(),
            ns=(initial_stat.st_atime_ns, initial_stat.st_mtime_ns),
        )
        assert _subscriptions_path().stat().st_size == initial_stat.st_size
        adapter._reload_dynamic_routes()
        _subscriptions_path().write_text("{torn")  # unreadable file must keep the last good routes
        adapter._reload_dynamic_routes()
        assert new_state == ("compta", "rotated-profile-secret")
        assert new_record["secret"] != old_record["secret"]
        assert (
            adapter._routes["notifier"]["profile"],
            adapter._routes["notifier"]["secret"],
        ) == new_state

class TestCronJobSubscribe:
    """--cron-job: event-triggered cron jobs."""

    def test_cron_job_plus_deliver_only_rejected(self, capsys):
        webhook_command(_make_args(
            webhook_action="subscribe",
            name="ev",
            cron_job="sweeper",
            deliver_only=True,
            deliver="telegram",
        ))
        assert "ev" not in _load_subscriptions()

class TestRemove:

    def test_selective_remove(self):
        webhook_command(_make_args(webhook_action="subscribe", name="keep"))
        webhook_command(_make_args(webhook_action="subscribe", name="drop"))
        webhook_command(_make_args(webhook_action="remove", name="drop"))
        subs = _load_subscriptions()
        assert "keep" in subs
        assert "drop" not in subs

class TestPersistence:

    def test_corrupted_file(self):
        path = _subscriptions_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("broken{{{")
        assert _load_subscriptions() == {}

    @pytest.mark.platforms("posix")  # POSIX mode bits are platform-specific
    def test_save_creates_secret_file_owner_only_under_permissive_umask(self):
        old_umask = os.umask(0o022)
        try:
            _mutate_subscriptions(lambda s: s.update(demo={"secret": "TOPSECRET", "prompt": "x"}))
        finally:
            os.umask(old_umask)

        path = _subscriptions_path()
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert "TOPSECRET" in path.read_text(encoding="utf-8")

    @pytest.mark.platforms("posix")  # POSIX mode bits are platform-specific
    def test_save_narrows_existing_broad_secret_file_mode(self):
        # Simulate a pre-existing 0o644 file from before this hardening landed.
        path = _subscriptions_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"old": {"secret": "stale", "prompt": "x"}}))
        path.chmod(0o644)

        _mutate_subscriptions(lambda s: s.update(demo={"secret": "FRESH", "prompt": "x"}))

        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert "FRESH" in path.read_text(encoding="utf-8")

class TestWebhookEnabledGate:

    def test_blocks_list_when_disabled(self, capsys, monkeypatch):
        monkeypatch.setattr("hermes_cli.webhook._is_webhook_enabled", lambda: False)
        webhook_command(_make_args(webhook_action="list"))
        out = capsys.readouterr().out
        assert "not enabled" in out.lower()

    @pytest.mark.parametrize(("config", "env", "url", "extra"), [
        pytest.param(None, {"WEBHOOK_ENABLED": "on", "WEBHOOK_PORT": "9101"}, "http://localhost:9101",
                     {"port": 9101}, id="env-only"),
        pytest.param({"enabled": True, "extra": {"host": "10.0.0.5", "port": 9000}}, {"WEBHOOK_PORT": "9102"},
                     "http://10.0.0.5:9102", {"host": "10.0.0.5", "port": 9102}, id="yaml-enabled-env-port"),
        pytest.param({"enabled": True, "extra": {"port": 9000}}, {}, "http://localhost:9000",
                     {"port": 9000}, id="yaml-only"),
        pytest.param({"enabled": False}, {"WEBHOOK_ENABLED": "true", "WEBHOOK_PORT": "9103"}, None,
                     {"port": 9103}, id="yaml-disable-wins"),
        pytest.param(None, {"WEBHOOK_PORT": "9104", "WEBHOOK_SECRET": "s"}, None, {}, id="port-only"),
        pytest.param({}, {"WEBHOOK_PORT": "9104", "WEBHOOK_SECRET": "s"}, None,
                     {"port": 9104, "secret": "s"}, id="empty-block-port-only"),
    ])
    @pytest.mark.parametrize("scoped", [False, True], ids=["process-env", "profile-scope"])
    def test_gate_and_url_follow_the_gateway(self, tmp_path, capsys, monkeypatch, config, env, url, extra, scoped):
        """The real gate, reading env as the gateway does: under a multiplexer the profile's own values only."""
        monkeypatch.setattr("hermes_cli.webhook._is_webhook_enabled", _is_webhook_enabled)
        if config is not None:
            (tmp_path / "config.yaml").write_text(json.dumps({"platforms": {"webhook": config}}), encoding="utf-8")
        launch = {"WEBHOOK_ENABLED": "true", "WEBHOOK_PORT": "9999", "WEBHOOK_SECRET": "launch"} if scoped else env
        for name in ("WEBHOOK_ENABLED", "WEBHOOK_PORT", "WEBHOOK_SECRET"):
            monkeypatch.delenv(name, raising=False)
        for name, value in launch.items():
            monkeypatch.setenv(name, value)

        multiplex = set_multiplex_context(scoped)
        scope = set_secret_scope(env if scoped else None, profile_home=str(tmp_path))
        try:
            result = webhook_command(_make_args(webhook_action="subscribe", name="s"))
            resolved = _get_webhook_config()["extra"]
        finally:
            reset_secret_scope(scope)
            reset_multiplex_context(multiplex)

        out = capsys.readouterr().out
        assert resolved == extra
        if url is None:
            assert result == 1 and "not enabled" in out and not _load_subscriptions()
        else:
            assert f"URL:    {url}/webhooks/s\n" in out

    def test_env_secret_and_yaml_public_url_reach_the_resolved_config(self, tmp_path, monkeypatch):
        (tmp_path / "config.yaml").write_text(json.dumps({"platforms": {"webhook": {
            "enabled": True, "public_url": "https://hook.example", "extra": {"secret": "yaml"}}}}), encoding="utf-8")
        monkeypatch.delenv("WEBHOOK_ENABLED", raising=False)
        monkeypatch.setenv("WEBHOOK_SECRET", "from-env")

        extra = _get_webhook_config()["extra"]

        assert (extra["secret"], extra["public_url"]) == ("from-env", "https://hook.example")
