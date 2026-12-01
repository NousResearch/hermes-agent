"""``hermes send`` under an installed read-only secret scope.

``set_secret_scope`` takes any Mapping. ``send``'s env load bridges top-level ``config.yaml``
scalars into the installed scope when that scope takes writes (a dict, a store's live scope); a
read-only Mapping must not be written in place, or ``send`` fails with ``TypeError`` before it sends.
"""

from collections.abc import Iterator, Mapping

from agent import secret_scope


class _ReadOnlyScope(Mapping):
    def __getitem__(self, name):
        raise KeyError(name)

    def __iter__(self) -> Iterator[str]:
        return iter(())

    def __len__(self):
        return 0


def test_send_env_load_takes_a_read_only_scope_and_leaves_the_process_env(tmp_path, monkeypatch):
    import os
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_SECRET_STORE", raising=False)
    for name in ("SEND_BRIDGED_SCALAR", "SEND_PROFILE_ONLY_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "config.yaml").write_text("SEND_BRIDGED_SCALAR: bridged\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SEND_PROFILE_ONLY_TOKEN=profile-only\n", encoding="utf-8")
    monkeypatch.setattr(secret_scope, "is_multiplex_active", lambda: True)
    from hermes_cli import send_cmd
    with secret_scope.set_secret_scope(_ReadOnlyScope(), profile_home=tmp_path):
        send_cmd._load_hermes_env()
        assert secret_scope.current_secret_scope()["SEND_BRIDGED_SCALAR"] == "bridged"
    assert "SEND_BRIDGED_SCALAR" not in os.environ
    assert "SEND_PROFILE_ONLY_TOKEN" not in os.environ


def test_send_env_load_bridges_into_a_writable_live_scope(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("SEND_BRIDGED_SCALAR", raising=False)
    (tmp_path / "config.yaml").write_text("SEND_BRIDGED_SCALAR: bridged\n", encoding="utf-8")
    monkeypatch.setattr(secret_scope, "is_multiplex_active", lambda: True)
    scope = secret_scope.LiveSecretScope(({},))
    from hermes_cli import send_cmd
    with secret_scope.set_secret_scope(scope, profile_home=tmp_path):
        send_cmd._load_hermes_env()
    assert scope["SEND_BRIDGED_SCALAR"] == "bridged"
    assert "SEND_BRIDGED_SCALAR" not in __import__("os").environ
