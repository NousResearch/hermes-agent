"""Catalog fingerprints honor the external-login opt-out (refs #161554)."""

import os

import pytest


@pytest.mark.parametrize("provider", ["gemini", "anthropic"])
def test_external_login_optout_skips_borrowed_files(tmp_path, monkeypatch, provider):
    from agent.credential_sources import adopt_external_logins_enabled
    from hermes_cli.models import _credential_fingerprint
    from utils import file_cache_version

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what expanduser reads on Windows
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(
        "auth:\n  adopt_external_logins: false\n", encoding="utf-8"
    )
    assert not adopt_external_logins_enabled()

    external = tmp_path / ".claude" / ".credentials.json"
    external.parent.mkdir()
    external.write_text('{"token": "before"}', encoding="utf-8")
    visited = []

    def track(path, **kwargs):
        visited.append(os.fspath(path))
        return file_cache_version(path, **kwargs)

    monkeypatch.setattr("utils.file_cache_version", track)
    before = _credential_fingerprint(provider)
    external.write_text('{"token": "after"}', encoding="utf-8")
    after = _credential_fingerprint(provider)

    assert not [path for path in visited if not path.startswith(str(home) + os.sep)]
    assert before == after
    assert str(home / "auth.json") in visited

    # Hermes-owned credentials must still invalidate a cached account catalog.
    (home / "auth.json").write_text('{"version": 1}', encoding="utf-8")
    assert _credential_fingerprint(provider) != after

    # The default opt-in must still detect external credential rotation.
    (home / "config.yaml").write_text("auth: {}\n", encoding="utf-8")
    assert adopt_external_logins_enabled()
    opted_in = _credential_fingerprint(provider)
    external.write_text('{"token": "rotated-again"}', encoding="utf-8")
    assert _credential_fingerprint(provider) != opted_in
