"""Env-keyed providers' catalog fingerprints ignore unrelated credential-file churn.

A provider whose API key comes from the environment (e.g. kimi-coding with
KIMI_API_KEY set) is fully identified by those env values. Folding auth.json
and other credential files into its fingerprint meant every credential-pool
lease refresh invalidated its disk-cached catalog seconds after a warm,
pinning the /model picker to the static curated list. Providers keyed by
credential files keep the old invalidation behaviour.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def _rewrite_auth_json(home, marker):
    (home / "auth.json").write_text(f'{{"marker": "{marker}"}}', encoding="utf-8")


def test_env_keyed_provider_ignores_auth_json_churn(hermes_home, monkeypatch):
    monkeypatch.setenv("KIMI_API_KEY", "sk-test-key")
    from hermes_cli.models import _credential_fingerprint

    _rewrite_auth_json(hermes_home, "one")
    before = _credential_fingerprint("kimi-coding")
    _rewrite_auth_json(hermes_home, "two")

    assert _credential_fingerprint("kimi-coding") == before


def test_env_key_rotation_still_invalidates(hermes_home, monkeypatch):
    monkeypatch.setenv("KIMI_API_KEY", "sk-test-key")
    from hermes_cli.models import _credential_fingerprint

    _rewrite_auth_json(hermes_home, "one")
    before = _credential_fingerprint("kimi-coding")
    monkeypatch.setenv("KIMI_API_KEY", "sk-rotated-key")

    assert _credential_fingerprint("kimi-coding") != before


def test_file_keyed_provider_still_tracks_auth_json(hermes_home, monkeypatch):
    monkeypatch.delenv("KIMI_API_KEY", raising=False)
    from hermes_cli.models import _credential_fingerprint

    _rewrite_auth_json(hermes_home, "one")
    before = _credential_fingerprint("kimi-coding")
    _rewrite_auth_json(hermes_home, "two")

    assert _credential_fingerprint("kimi-coding") != before
