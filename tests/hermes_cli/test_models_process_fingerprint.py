"""An external-process provider's cached /model catalog survives vendor token refreshes.

Regression for #129094: Claude Code rewrites ``~/.claude/.credentials.json`` on every OAuth
refresh, and that file was folded into every provider's catalog fingerprint, so the DirectSDK
picker kept dropping its live list. A process provider is keyed on its own declared files only.
"""

from __future__ import annotations

import json

import pytest

import providers as _providers
from providers.base import ProviderProfile


@pytest.fixture
def process_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    _providers._discover_providers()
    monkeypatch.setattr(_providers, "_REGISTRY", dict(_providers._REGISTRY))
    monkeypatch.setattr(_providers, "_ALIASES", dict(_providers._ALIASES))
    monkeypatch.setattr(_providers, "_PROVIDER_LIST_CACHE", None)
    _providers.register_provider(ProviderProfile(
        name="fp-process", auth_type="external_process", base_url="process://fp-process",
        process_command="fp-process-cli-not-installed", catalog_credential_files=("~/.fp-process/account.json",),
    ))
    return tmp_path


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_vendor_token_rewrite_keeps_the_process_catalog_fingerprint(process_provider):
    from hermes_cli.models import _credential_fingerprint

    _write(process_provider / ".claude" / ".credentials.json", '{"accessToken": "a"}')
    before = _credential_fingerprint("fp-process")
    _write(process_provider / ".claude" / ".credentials.json", '{"accessToken": "b"}')

    assert _credential_fingerprint("fp-process") == before


def test_the_profiles_own_credential_file_still_invalidates(process_provider):
    from hermes_cli.models import _credential_fingerprint

    _write(process_provider / ".fp-process" / "account.json", '{"account": "one"}')
    before = _credential_fingerprint("fp-process")
    _write(process_provider / ".fp-process" / "account.json", '{"account": "two"}')

    assert _credential_fingerprint("fp-process") != before


@pytest.mark.platforms("posix")
def test_retargeting_an_override_symlink_invalidates(process_provider, monkeypatch):
    # The override text stays the same while an upgrade repoints the symlink it names.
    from hermes_cli.models import _credential_fingerprint

    monkeypatch.setattr(_providers._REGISTRY["fp-process"], "process_command_env_vars", ("FP_PROCESS_COMMAND",))
    for version in ("1", "2"):
        _write(process_provider / "versions" / version / "fp", "#!/bin/sh\n")
        (process_provider / "versions" / version / "fp").chmod(0o755)
    link = process_provider / "bin" / "fp"
    link.parent.mkdir()
    link.symlink_to(process_provider / "versions" / "1" / "fp")
    monkeypatch.setenv("FP_PROCESS_COMMAND", str(link))
    before = _credential_fingerprint("fp-process")
    link.unlink()
    link.symlink_to(process_provider / "versions" / "2" / "fp")

    assert _credential_fingerprint("fp-process") != before


ACCOUNT_PROVIDER = "fp-account"


@pytest.fixture
def account_provider(tmp_path, monkeypatch):
    """A process provider declaring no credential files: only its identity hook may re-key it."""
    monkeypatch.setenv("HOME", str(tmp_path))
    _providers._discover_providers()
    monkeypatch.setattr(_providers, "_REGISTRY", dict(_providers._REGISTRY))
    monkeypatch.setattr(_providers, "_ALIASES", dict(_providers._ALIASES))
    monkeypatch.setattr(_providers, "_PROVIDER_LIST_CACHE", None)
    profile = ProviderProfile(
        name=ACCOUNT_PROVIDER, auth_type="external_process", base_url="process://fp-account",
        process_command="fp-account-cli-not-installed")

    def identity() -> str:
        import json
        try:
            claims = json.loads((tmp_path / ".fp-account" / "account.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return "missing"
        return f"{claims.get('auth_method') or ''}|{claims.get('id_token_email') or ''}".lower()

    monkeypatch.setattr(profile, "catalog_account_identity", identity, raising=False)
    _providers.register_provider(profile)
    return tmp_path


def _account(home, email: str) -> None:
    _write(home / ".fp-account" / "account.json",
           json.dumps({"auth_method": "consumer", "id_token_email": email}))


def test_account_identity_hook_rekeys_the_catalog(account_provider):
    from hermes_cli.models import _credential_fingerprint

    _account(account_provider, "one@example.com")
    before = _credential_fingerprint(ACCOUNT_PROVIDER)
    _account(account_provider, "two@example.com")

    assert _credential_fingerprint(ACCOUNT_PROVIDER) != before


def test_routine_token_rotation_keeps_the_fingerprint(account_provider):
    # The rotating token file is not folded in: doing so would drop the catalog on every refresh
    # (#129094). Only the account's identity claims may re-key it.
    from hermes_cli.models import _credential_fingerprint

    _account(account_provider, "one@example.com")
    token = account_provider / ".fp-account" / "token"
    token.write_text('{"access_token": "a", "expiry": 1}', encoding="utf-8")
    before = _credential_fingerprint(ACCOUNT_PROVIDER)
    token.write_text('{"access_token": "b", "expiry": 2}', encoding="utf-8")

    assert _credential_fingerprint(ACCOUNT_PROVIDER) == before


def test_a_raising_identity_hook_does_not_break_the_fingerprint(account_provider, monkeypatch):
    from hermes_cli.models import _credential_fingerprint

    def boom() -> str:
        raise RuntimeError("provider hook failed")

    monkeypatch.setattr(_providers._REGISTRY[ACCOUNT_PROVIDER], "catalog_account_identity", boom,
                        raising=False)

    assert len(_credential_fingerprint(ACCOUNT_PROVIDER)) == 16


def test_a_profile_without_identity_keeps_its_fingerprint(account_provider, monkeypatch):
    # Same command, one provider with no identity concept and one whose hook answers "": the two
    # catalogs must be keyed identically, or every un-hooked process provider drops its row once.
    from hermes_cli.models import _credential_fingerprint

    for name in ("fp-plain", "fp-blank"):
        _providers.register_provider(ProviderProfile(
            name=name, auth_type="external_process", base_url=f"process://{name}",
            process_command="fp-account-cli-not-installed"))
    monkeypatch.setattr(_providers._REGISTRY["fp-blank"], "catalog_account_identity", lambda: "",
                        raising=False)

    assert _credential_fingerprint("fp-plain") == _credential_fingerprint("fp-blank")
    monkeypatch.setattr(_providers._REGISTRY["fp-blank"], "catalog_account_identity", lambda: "x",
                        raising=False)
    assert _credential_fingerprint("fp-plain") != _credential_fingerprint("fp-blank")
