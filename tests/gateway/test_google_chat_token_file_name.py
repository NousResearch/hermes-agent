"""Google Chat per-user OAuth token files: one file per address, existing names kept."""


def test_users_differing_only_in_replaced_characters_keep_separate_tokens(tmp_path, monkeypatch):
    """One user's sign-in must not become another's: addresses that the
    file-name cleaning maps to the same text still get their own token
    file and their own pending sign-in file."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins.platforms.google_chat import oauth

    oauth._write_private_json(oauth._token_path("o_brien@x.io"), {"refresh_token": "tok-TEST"})
    oauth._save_pending_auth(state="s", code_verifier="v", email="o_brien@x.io")

    # The apostrophe, plus and space forms all clean to ``o_brien@x.io``.
    others = ("o'brien@x.io", "o+brien@x.io", "o brien@x.io")
    for other in others:
        assert not oauth._token_path(other).exists(), other
        assert not oauth._pending_auth_path(other).exists(), other
        assert oauth._token_path(other).parent == tmp_path / "google_chat_user_tokens"
    assert len({oauth._token_path(a) for a in others}) == 3


def test_existing_token_file_names_are_kept(tmp_path, monkeypatch):
    """Plain addresses (any letter case) and the ``users/<id>`` name that
    ``/setup-files`` stores under keep the file they already have."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins.platforms.google_chat.oauth import _token_path

    tokens = tmp_path / "google_chat_user_tokens"
    assert _token_path("Ramon.Lopez-1@NTTData.com") == tokens / "ramon.lopez-1@nttdata.com.json"
    assert _token_path("o_brien@x.io") == tokens / "o_brien@x.io.json"
    assert _token_path("users/1234567890") == tokens / "users_1234567890.json"
