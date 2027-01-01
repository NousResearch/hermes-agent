"""A basic-auth password_hash no password can verify declines the provider with a reason (#110069)."""

import json

import pytest

from plugins.dashboard_auth import basic

# What ``"scrypt$16384$8$1$SALT$DK"`` becomes as a double-quoted bash argument.
_SHELL_MANGLED = "scrypt6384==="
# Well-formed, but n=2**15, r=8 needs more memory than the verifier's scrypt cap allows.
_OVER_MEMORY_CAP = "scrypt$32768$8$1$c2FsdHNhbHRzYWx0c2FsdA==$" + "A" * 43 + "="
# r past a C unsigned long: hashlib.scrypt raises OverflowError, not ValueError.
_OUT_OF_RANGE = "scrypt$16384$18446744073709551616$1$c2FsdHNhbHRzYWx0c2FsdA==$" + "A" * 43 + "="


class _Ctx:
    def __init__(self):
        self.providers = []

    def register_dashboard_auth_provider(self, provider):
        self.providers.append(provider)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for var in ("USERNAME", "PASSWORD", "PASSWORD_HASH", "SECRET", "TTL_SECONDS"):
        monkeypatch.delenv(f"HERMES_DASHBOARD_BASIC_AUTH_{var}", raising=False)
    return tmp_path


def _write_config(home, section):
    (home / "config.yaml").write_text(json.dumps({"dashboard": {"basic_auth": section}}), encoding="utf-8")


@pytest.mark.parametrize("source, encoded", [
    ("dashboard.basic_auth.password_hash", _SHELL_MANGLED),
    ("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD_HASH", _SHELL_MANGLED),
    ("dashboard.basic_auth.password_hash", _OVER_MEMORY_CAP),
    ("dashboard.basic_auth.password_hash", _OUT_OF_RANGE),
])
def test_unverifiable_hash_declines_the_provider_and_names_its_source(home, monkeypatch, source, encoded):
    section = {"username": "admin", "password": "config-plaintext", "secret": "s" * 40}
    if source.startswith("HERMES_"):
        monkeypatch.setenv(source, encoded)
    else:
        section["password_hash"] = encoded
    _write_config(home, section)
    ctx = _Ctx()

    basic.register(ctx)

    assert ctx.providers == []
    assert basic.LAST_SKIP_REASON.startswith(f"{source} is malformed")


def test_env_password_still_rotates_over_an_unverifiable_config_hash(home, monkeypatch):
    _write_config(home, {"username": "admin", "password_hash": _SHELL_MANGLED, "secret": "s" * 40})
    monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD", "env-password")
    ctx = _Ctx()

    basic.register(ctx)

    assert basic.LAST_SKIP_REASON == ""
    assert ctx.providers[0].complete_password_login(username="admin", password="env-password").user_id == "admin"
