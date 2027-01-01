"""A chat opened before its owner set up ``fallback_providers`` uses them once its own model's login fails (#171321):
each backup on the profile's CURRENT provider definition, the chat's own route on its frozen one."""
import json
from types import SimpleNamespace

import pytest

from hermes_cli.auth import AuthError

ENTRY = {"provider": "mybackup", "model": "fb-model"}
PRIMARY = {"default": "own-model", "provider": "anthropic"}


def _profile(port, key):
    return {"model": PRIMARY, "fallback_providers": [ENTRY],
            "providers": {"mybackup": {"base_url": f"http://127.0.0.1:{port}/v1", "api_key": key}}}


CURRENT, STALE = _profile(8111, "sk-current-backup"), _profile(8222, "sk-stale-backup")


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """``(authority, policy(snapshot, **launch))`` over a real profile config.yaml that now names a backup."""
    from gateway.session_policy import build_policy
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(json.dumps(CURRENT), encoding="utf-8")
    authority = SimpleNamespace(profile_id=str(tmp_path), runner=SimpleNamespace())
    monkeypatch.setattr("gateway.session_persistence.authority_persistence",
                        lambda _a: SimpleNamespace(scope=SimpleNamespace(profile_dir=tmp_path)))
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda _r: authority)

    def policy(snapshot, **launch):
        return build_policy({"cwd": str(tmp_path), "model": "own-model", "toolsets": [], **launch}, snapshot, private_secrets={},
                            profile_terminal=False)
    return authority, policy


def _turn(authority, policy, monkeypatch):
    from gateway.run_turn_prepare import _resolve_policy_agent_runtime
    from hermes_cli import runtime_provider as rp
    real, primary_configs = rp.resolve_runtime_provider, []

    def signed_out(requested=None, **kw):
        if requested != "anthropic":
            return real(requested=requested, **kw)
        primary_configs.append(rp.load_config())
        raise AuthError("quota exhausted (429)")
    monkeypatch.setattr(rp, "resolve_runtime_provider", signed_out)
    try:
        return _resolve_policy_agent_runtime(authority.runner, policy)
    finally:
        assert primary_configs[0]["fallback_providers"] == json.loads(policy.config_json).get("fallback_providers", [])


@pytest.mark.parametrize("providers", [{}, STALE["providers"]], ids=["undefined-at-open", "older-definition"])
def test_an_older_chat_uses_the_backup_as_defined_now(chat, monkeypatch, providers):
    """In process, and in a managed worker: its one frozen config carries the definition, its own route unmoved."""
    authority, policy = chat
    opened = policy({"model": PRIMARY, "providers": providers})
    model, runtime = _turn(authority, opened, monkeypatch)
    assert (model, runtime["base_url"], runtime["api_key"]) == ("fb-model", "http://127.0.0.1:8111/v1", "sk-current-backup")
    from gateway.session_policy import later_backups
    from gateway.session_worker_construct import with_backup_entries
    worker = with_backup_entries(opened.config(), later_backups(authority, opened))
    assert worker["providers"] == CURRENT["providers"] and worker["model"] == opened.config()["model"]
    on_it = policy({"model": {**PRIMARY, "provider": "mybackup"}, "providers": STALE["providers"]}).config()
    assert with_backup_entries(on_it, CURRENT) == on_it


@pytest.mark.parametrize("snapshot, launch", [
    ({"model": PRIMARY}, {"safe_mode": True}),
    ({"model": PRIMARY}, {"ignore_user_config": True}),
    # Its rotated key made secret recovery drop this backup from the effective chain.
    (STALE, {}),
], ids=["safe-mode", "ignore-user-config", "declared-then-dropped"])
def test_a_bypass_or_a_dropped_backup_never_reads_the_profile_chain(chat, monkeypatch, snapshot, launch):
    authority, policy = chat
    opened = policy(snapshot, **launch)
    dropped = {k: v for k, v in opened.config().items() if k != "fallback_providers"}
    monkeypatch.setattr(type(opened), "effective", lambda self, *_a, **_kw: (dropped, "own-model"))
    monkeypatch.setattr("gateway.session_policy.route_launch_key", lambda *_a: None)
    from gateway.run_turn_prepare import _resolve_policy_agent_runtime
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider",
                        lambda **kw: (_ for _ in ()).throw(AuthError("quota exhausted (429)")) if kw["requested"] == "anthropic"
                        else {"provider": "mybackup", "api_key": "walked"})
    with pytest.raises(AuthError, match="quota exhausted"):
        _resolve_policy_agent_runtime(authority.runner, opened)
