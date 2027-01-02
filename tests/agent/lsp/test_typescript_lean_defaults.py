"""typescript-language-server starts without the syntax-only tsserver, and a user's
``initialization_options`` override single options, not the whole ``tsserver`` object."""

import pytest

from agent.lsp import servers


def _init(tmp_path, monkeypatch, overrides, trusted):
    monkeypatch.setattr(servers, "_typescript_sdk_dir", lambda trees: "/hermes/sdk")
    binary = tmp_path / "typescript-language-server"
    binary.write_text("", encoding="utf-8")
    ts = next(s for s in servers.SERVERS if s.server_id == "typescript")
    ctx = servers.ServerContext(workspace_root=str(tmp_path), install_strategy="off", trusted=trusted,
                                binary_overrides={"typescript": [str(binary)]},
                                init_overrides={"typescript": overrides})
    return ts.build_spawn(str(tmp_path), ctx).initialization_options


@pytest.mark.parametrize("trusted", [True, False])
def test_one_configured_option_keeps_the_builtin_ones(tmp_path, monkeypatch, trusted):
    init = _init(tmp_path, monkeypatch, {"tsserver": {"logVerbosity": "terse"}}, trusted)
    pin = {} if trusted else {"path": "/hermes/sdk"}  # an untrusted checkout's own SDK never loads
    assert init == {"tsserver": {"useSyntaxServer": "never", "logVerbosity": "terse", **pin}}


def test_an_empty_tsserver_key_keeps_the_pin(tmp_path, monkeypatch):
    init = _init(tmp_path, monkeypatch, {"tsserver": None}, False)
    assert init["tsserver"] == {"useSyntaxServer": "never", "path": "/hermes/sdk"}


def test_configured_options_win_over_the_builtin_ones(tmp_path, monkeypatch):
    chosen = {"tsserver": {"useSyntaxServer": "auto"}, "disableAutomaticTypingAcquisition": True}
    assert _init(tmp_path, monkeypatch, chosen, True) == chosen
