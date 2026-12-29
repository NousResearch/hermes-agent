"""A running multiplexer routes by an edited ``gateway.profile_routes`` without a restart."""
import asyncio
import json

import hermes_yaml as yaml

from gateway.config import Platform
from gateway.session import SessionSource


def _write(root, routes):
    (root / "config.yaml").write_text(
        yaml.safe_dump({"gateway": {"multiplex_profiles": True, "profile_routes": routes}}), encoding="utf-8")


def test_an_edited_route_table_reaches_the_next_message_through_the_real_reconcile(tmp_path, monkeypatch):
    """Add, remove and a half-written file, each through the reconcile the watcher and the control socket run."""
    from gateway.config import load_gateway_config
    from gateway.run import GatewayRunner
    from gateway.run_platform_reconcile import _credential_print
    from gateway.status import flush_runtime_status, read_runtime_status
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "profiles" / "acme").mkdir(parents=True)
    (tmp_path / "profiles" / "acme" / "config.yaml").write_text("{}\n", encoding="utf-8")
    _write(tmp_path, [])
    runner = GatewayRunner(load_gateway_config())
    runner._primary_build_prints = {}
    runner._primary_credential_print = _credential_print(tmp_path)  # no credential change: no plugin recovery
    runner._running = True
    message = SessionSource(platform=Platform.TELEGRAM, chat_id="111", user_id="111", chat_type="dm")

    def reconcile():
        return asyncio.run(runner.reconcile_profile_platforms(None, reason="test"))

    assert runner._profile_name_for_source(message) is None
    _write(tmp_path, [{"name": "one", "platform": "telegram", "chat_id": "111", "profile": "acme"}])
    assert reconcile()["applied"] is True
    assert runner._profile_name_for_source(message) == "acme"
    flush_runtime_status()
    assert (read_runtime_status() or {}).get("profile_routes") == [
        {"name": "one", "platform": "telegram", "profile": "acme", "chat_id": "111", "enabled": True}], json.dumps(
            read_runtime_status(), default=str)

    (tmp_path / "config.yaml").write_text("gateway: [\n", encoding="utf-8")  # an editor mid-save
    assert reconcile()["applied"] is False
    assert runner._profile_name_for_source(message) == "acme"

    _write(tmp_path, [])
    assert reconcile()["applied"] is True
    assert runner._profile_name_for_source(message) is None
