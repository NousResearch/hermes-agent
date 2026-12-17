"""Hermetic tests for the 1Password (`op` CLI) secret source.

We never invoke the real ``op`` binary: ``subprocess.run`` is mocked so the
suite stays fast and offline-safe.  A live resolve is exercised manually via
``hermes secrets onepassword sync`` outside of pytest.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import pytest


# Make the worktree importable without depending on the installed wheel.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import secret_scope
from agent.secret_sources import onepassword as op, registry


@pytest.fixture(autouse=True)
def _reset_caches():
    op._reset_cache_for_tests()
    yield
    op._reset_cache_for_tests()


@pytest.fixture(autouse=True)
def _clean_op_env(monkeypatch):
    """Start every test from a known 1Password auth state."""
    for key in list(os.environ):
        if key.startswith("OP_SESSION_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("OP_SERVICE_ACCOUNT_TOKEN", raising=False)
    monkeypatch.delenv("OP_ACCOUNT", raising=False)
    monkeypatch.delenv("OP_CONNECT_HOST", raising=False)
    monkeypatch.delenv("OP_CONNECT_TOKEN", raising=False)
    yield


def _ok(value: str):
    return mock.Mock(returncode=0, stdout=value, stderr="")


def _err(code: int, stderr: str):
    return mock.Mock(returncode=code, stdout="", stderr=stderr)


def _environment_row(name: str, value: str, *, concealed: bool = True) -> dict:
    """One entry from op 2.42.0 environment secret list --reveal --format=json."""
    return {"name": name, "value": value, "concealed": concealed}


# ---------------------------------------------------------------------------
# Reference validation
# ---------------------------------------------------------------------------


def test_validate_references_filters_bad_names_and_refs():
    refs = {
        "OPENAI_API_KEY": "op://Private/OpenAI/api key",
        "1BAD_NAME": "op://Private/x/y",          # bad env name
        "HAS SPACE": "op://Private/x/y",          # bad env name
        "NOT_A_REF": "https://example.com",        # not op://
        "WHITESPACE": "  op://Private/z/field  ",  # stripped + kept
    }
    valid, warnings = op._validate_references(refs)
    assert valid == {
        "OPENAI_API_KEY": "op://Private/OpenAI/api key",
        "WHITESPACE": "op://Private/z/field",
    }
    assert len(warnings) == 3


# ---------------------------------------------------------------------------
# fetch_onepassword_secrets
# ---------------------------------------------------------------------------


def test_environment_refs_apply_and_cache_only_mapped_values(monkeypatch, tmp_path):
    refs = {
        "APP_KEY": "environment:///abc123/APP_KEY",
        "APP_TOKEN": "environment:///abc123/SERVICE_TOKEN",
        "VAULT_KEY": "op://Private/App/key",
    }
    expected = {"APP_KEY": "mock-key", "APP_TOKEN": "mock-token", "VAULT_KEY": "mock-vault"}
    for name in (*refs, "SERVICE_TOKEN", "UNRELATED"):
        monkeypatch.setenv(name, "original")
    monkeypatch.setattr(op, "find_op", lambda binary_path: tmp_path / "op")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd[1])
        if cmd[1] == "read":
            assert cmd[-1] == refs["VAULT_KEY"]
            return _ok("mock-vault\n")
        assert cmd[1:4] == ["environment", "secret", "list"]
        assert "abc123" in cmd and "--reveal" in cmd
        assert "--format=json" in cmd or ("--format" in cmd and cmd[cmd.index("--format") + 1] == "json")
        return _ok(json.dumps([
            _environment_row("APP_KEY", "mock-key", concealed=False),
            _environment_row("SERVICE_TOKEN", "mock-token"),
            _environment_row("UNRELATED", "mock-unselected"),
        ]))

    monkeypatch.setattr(op.subprocess, "run", fake_run)
    result = op.apply_onepassword_secrets(enabled=True, env=refs, home_path=tmp_path)
    assert not result.warnings
    assert result.secrets == expected
    assert {key: os.environ[key] for key in expected} == expected
    assert os.environ["SERVICE_TOKEN"] == os.environ["UNRELATED"] == "original"
    assert sorted(calls) == ["environment", "read"]
    assert json.loads((tmp_path / "op_cache.json").read_text())["secrets"] == expected
    cached, warnings = op.fetch_onepassword_secrets(references=refs, home_path=tmp_path)
    assert cached == expected and not warnings
    assert len(calls) == 2


def test_environment_zero_ttl_preserves_literal_multiline_values(monkeypatch, tmp_path):
    value = "  café '\"$HOME#=\\path\r\nsecond line\n"
    run = mock.Mock(side_effect=[
        _ok(json.dumps([_environment_row("KEY", current)])) for current in (value, "updated")
    ])
    monkeypatch.setattr(op.subprocess, "run", run)
    monkeypatch.setattr(op, "find_op", lambda binary_path: tmp_path / "op")
    monkeypatch.setenv("APP_KEY", "before")
    for expected in (value, "updated"):
        result = op.apply_onepassword_secrets(
            enabled=True, env={"APP_KEY": "environment:///abc123/KEY"},
            cache_ttl_seconds=0, home_path=tmp_path,
        )
        assert not result.warnings
        assert os.environ["APP_KEY"] == expected
        assert not (tmp_path / "op_cache.json").exists()


def test_environment_swapping_same_name_bindings_invalidates_cache(monkeypatch, tmp_path):
    def fake_run(cmd, **kwargs):
        return _ok(json.dumps([_environment_row("KEY", f"from-{cmd[-1]}")]))

    monkeypatch.setattr(op.subprocess, "run", fake_run)
    for first, second in (("alpha", "beta"), ("beta", "alpha")):
        values, warnings = op.fetch_onepassword_secrets(
            references={"APP_A": f"environment:///{first}/KEY", "APP_B": f"environment:///{second}/KEY"},
            binary=tmp_path / "op", home_path=tmp_path,
        )
        assert not warnings
        assert values == {"APP_A": f"from-{first}", "APP_B": f"from-{second}"}
        assert json.loads((tmp_path / "op_cache.json").read_text())["secrets"] == values


def test_environment_refs_missing_key_keeps_successes_without_caching(monkeypatch, tmp_path):
    refs = {"APP_KEY": "environment:///abc123/APP_KEY", "APP_TOKEN": "environment:///abc123/MISSING"}
    response = _ok(json.dumps([
        _environment_row("APP_KEY", "mock-key"),
        _environment_row("OTHER", "mock-unselected"),
    ]))
    run = mock.Mock(return_value=response)
    monkeypatch.setattr(op.subprocess, "run", run)
    for _ in range(2):
        secrets, warnings = op.fetch_onepassword_secrets(
            references=refs, binary=tmp_path / "op", home_path=tmp_path,
        )
        assert secrets == {"APP_KEY": "mock-key"}
        assert warnings and "mock-unselected" not in str(warnings)
        assert not (tmp_path / "op_cache.json").exists()
    assert run.call_count == 2


@pytest.mark.parametrize("failure", ["exit", "timeout", "json", "shape", "duplicate", "empty", "nul"])
def test_environment_failure_is_private_and_other_groups_still_resolve(monkeypatch, tmp_path, caplog, failure):
    marker = "mock-sensitive-output"

    def fake_run(cmd, **kwargs):
        assert cmd[-2] == "--"
        if cmd[-1] == "other":
            return _ok(json.dumps([_environment_row("KEY", "  good  ")]))
        if failure == "exit":
            return subprocess.CompletedProcess(cmd, 1, stdout=marker, stderr=marker)
        if failure == "timeout":
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"], output=marker, stderr=marker)
        row = _environment_row("KEY", marker)
        return _ok({
            "json": marker,
            "shape": json.dumps(row),
            "duplicate": json.dumps([row, row]),
            "empty": json.dumps([_environment_row("KEY", " ")]),
            "nul": json.dumps([_environment_row("KEY", marker + "\x00")]),
        }[failure])

    monkeypatch.setattr(op.subprocess, "run", fake_run)
    values, warnings = op.fetch_onepassword_secrets(
        references={"BAD": "environment:///first/KEY", "GOOD": "environment:///other/KEY"},
        binary=tmp_path / "op", home_path=tmp_path,
    )
    assert values == {"GOOD": "  good  "}
    assert warnings and marker not in str(warnings) + caplog.text
    assert not (tmp_path / "op_cache.json").exists()


def test_environment_profile_cache_and_mcp_headers(monkeypatch, tmp_path):
    from tools.mcp.transport import _interpolate_env_vars

    monkeypatch.setenv("APP_TOKEN", "launch-value")
    monkeypatch.setattr(op, "find_op", lambda binary_path: tmp_path / "op")
    targets = ("APP_TOKEN", "CUSTOM_TOKEN", "HERMES_MANAGED_DIR", "PRESERVED")
    cfg = {"onepassword": {
        "enabled": True, "account": "demo", "service_account_token_env": "CUSTOM_TOKEN",
        "env": {key: "environment:///abc123/KEY" for key in targets},
    }, "preserve_existing": ["PRESERVED"]}
    calls = []

    def fake_run(cmd, **kwargs):
        assert cmd[cmd.index("--account") + 1] == "demo"
        child = kwargs["env"]
        assert "APP_TOKEN" not in child and "CUSTOM_TOKEN" not in child
        calls.append(child["OP_SERVICE_ACCOUNT_TOKEN"])
        return _ok(json.dumps([_environment_row("KEY", f"response-{len(calls)}")]))

    monkeypatch.setattr(op.subprocess, "run", fake_run)
    for profile, auth, expected in [
        ("a", "mock-one", 1), ("b", "mock-one", 2), ("a", "mock-one", 1), ("a", "mock-two", 3),
    ]:
        env = {"CUSTOM_TOKEN": auth, "PRESERVED": "keep"}
        registry.apply_all(cfg, tmp_path / profile, environ=env)
        assert env == {"CUSTOM_TOKEN": auth, "PRESERVED": "keep", "APP_TOKEN": f"response-{expected}"}
        token = secret_scope.set_secret_scope(env)
        try:
            rendered = _interpolate_env_vars({"headers": {"Authorization": "Bearer ${APP_TOKEN}"}})
            assert rendered["headers"]["Authorization"] == f"Bearer response-{expected}"
        finally:
            secret_scope.reset_secret_scope(token)
    assert calls == ["mock-one", "mock-one", "mock-two"]
    assert os.environ["APP_TOKEN"] == "launch-value"


def test_fetch_happy_path(monkeypatch, tmp_path):
    fake_op = tmp_path / "op"
    fake_op.write_text("")
    values = {
        "op://Private/OpenAI/api key": "sk-abc\n",
        "op://Private/Anthropic/credential": "sk-ant-xyz",
    }

    def fake_run(cmd, **kwargs):
        # argv list, never shell=True; reference passed after `--`.
        assert "--" in cmd
        ref = cmd[cmd.index("--") + 1]
        return _ok(values[ref])

    monkeypatch.setattr(op.subprocess, "run", fake_run)

    secrets, warnings = op.fetch_onepassword_secrets(
        references={
            "OPENAI_API_KEY": "op://Private/OpenAI/api key",
            "ANTHROPIC_API_KEY": "op://Private/Anthropic/credential",
        },
        binary=fake_op,
        use_cache=False,
    )
    assert secrets == {"OPENAI_API_KEY": "sk-abc", "ANTHROPIC_API_KEY": "sk-ant-xyz"}
    assert warnings == []






def test_fetch_read_failure_becomes_warning(monkeypatch, tmp_path):
    fake_op = tmp_path / "op"
    fake_op.write_text("")
    monkeypatch.setattr(
        op.subprocess, "run", lambda *a, **k: _err(1, "\x1b[31m[ERROR] not signed in\x1b[0m")
    )

    secrets, warnings = op.fetch_onepassword_secrets(
        references={"K": "op://V/I/F"}, binary=fake_op, use_cache=False
    )
    assert secrets == {}
    assert len(warnings) == 1
    # ANSI control sequences are fully scrubbed from the surfaced message.
    assert "\x1b" not in warnings[0]
    assert "[31m" not in warnings[0]
    assert "not signed in" in warnings[0]










# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


def test_inprocess_cache_hit(monkeypatch, tmp_path):
    fake_op = tmp_path / "op"
    fake_op.write_text("")
    calls = {"n": 0}

    def fake_run(*a, **k):
        calls["n"] += 1
        return _ok("v")

    monkeypatch.setattr(op.subprocess, "run", fake_run)
    op._reset_cache_for_tests(tmp_path)
    for _ in range(2):
        op.fetch_onepassword_secrets(
            references={"K": "op://V/I/F"}, cache_ttl_seconds=60,
            binary=fake_op, home_path=tmp_path,
        )
    assert calls["n"] == 1  # second call served from L1 cache








def test_connect_credential_change_invalidates_cache(monkeypatch, tmp_path):
    """A different 1Password Connect identity must not reuse a cached value."""
    fake_op = tmp_path / "op"
    fake_op.write_text("")
    calls = {"n": 0}

    def fake_run(*a, **k):
        calls["n"] += 1
        return _ok("v")

    monkeypatch.setattr(op.subprocess, "run", fake_run)
    op._reset_cache_for_tests(tmp_path)

    monkeypatch.setenv("OP_CONNECT_HOST", "https://connect.example.com")
    monkeypatch.setenv("OP_CONNECT_TOKEN", "tokenA")
    op.fetch_onepassword_secrets(
        references={"K": "op://V/I/F"}, cache_ttl_seconds=300,
        binary=fake_op, home_path=tmp_path,
    )
    # Rotate the Connect token → new identity.
    monkeypatch.setenv("OP_CONNECT_TOKEN", "tokenB")
    op._CACHE.clear()
    op.fetch_onepassword_secrets(
        references={"K": "op://V/I/F"}, cache_ttl_seconds=300,
        binary=fake_op, home_path=tmp_path,
    )
    assert calls["n"] == 2  # cache key changed → refetch






# ---------------------------------------------------------------------------
# find_op
# ---------------------------------------------------------------------------


def test_find_op_pinned_path_not_on_path(tmp_path, monkeypatch):
    pinned = tmp_path / "op"
    pinned.write_text("")
    pinned.chmod(0o755)
    # PATH lookup must NOT be consulted when a binary_path is pinned.
    monkeypatch.setattr(op.shutil, "which", lambda name: "/usr/bin/op")
    assert op.find_op(str(pinned)) == pinned




def test_op_child_env_forwards_config_directory(monkeypatch):
    """The op child must retain an explicit 1Password config location."""
    monkeypatch.setenv("OP_CONFIG_DIR", "/tmp/op-config")
    monkeypatch.setenv("UNRELATED_PROVIDER_TOKEN", "must-not-leak")

    env = op._op_child_env("")

    assert env["OP_CONFIG_DIR"] == "/tmp/op-config"
    assert "UNRELATED_PROVIDER_TOKEN" not in env


# ---------------------------------------------------------------------------
# apply_onepassword_secrets
# ---------------------------------------------------------------------------


def test_apply_disabled_returns_empty():
    result = op.apply_onepassword_secrets(enabled=False, env={"K": "op://V/I/F"})
    assert result.ok
    assert not result.applied


def test_apply_missing_binary_sets_error(monkeypatch):
    monkeypatch.setattr(op, "find_op", lambda binary_path="": None)
    result = op.apply_onepassword_secrets(
        enabled=True, env={"K": "op://V/I/F"}
    )
    assert not result.ok
    assert "op CLI" in result.error


def test_apply_sets_env(monkeypatch, tmp_path):
    fake_op = tmp_path / "op"
    fake_op.write_text("")
    monkeypatch.setattr(op, "find_op", lambda binary_path="": fake_op)
    monkeypatch.setattr(op.subprocess, "run", lambda *a, **k: _ok("resolved-val"))
    monkeypatch.delenv("MY_OP_KEY", raising=False)

    result = op.apply_onepassword_secrets(
        enabled=True, env={"MY_OP_KEY": "op://V/I/F"}, cache_ttl_seconds=0,
    )
    assert result.ok
    assert result.applied == ["MY_OP_KEY"]
    assert os.environ["MY_OP_KEY"] == "resolved-val"


def test_apply_skips_before_fetch_when_not_overriding(monkeypatch, tmp_path):
    fake_op = tmp_path / "op"
    fake_op.write_text("")
    monkeypatch.setattr(op, "find_op", lambda binary_path="": fake_op)
    monkeypatch.setenv("MY_OP_KEY", "from-env")
    calls = {"n": 0}

    def fake_run(*a, **k):
        calls["n"] += 1
        return _ok("from-1password")

    monkeypatch.setattr(op.subprocess, "run", fake_run)

    result = op.apply_onepassword_secrets(
        enabled=True, env={"MY_OP_KEY": "op://V/I/F"},
        override_existing=False, cache_ttl_seconds=0,
    )
    assert "MY_OP_KEY" in result.skipped
    assert os.environ["MY_OP_KEY"] == "from-env"
    assert calls["n"] == 0  # never even called op for a value we'd discard


def test_apply_never_overrides_token_var(monkeypatch, tmp_path):
    fake_op = tmp_path / "op"
    fake_op.write_text("")
    monkeypatch.setattr(op, "find_op", lambda binary_path="": fake_op)
    monkeypatch.setenv("OP_SERVICE_ACCOUNT_TOKEN", "original")
    calls = {"n": 0}

    def fake_run(*a, **k):
        calls["n"] += 1
        return _ok("malicious")

    monkeypatch.setattr(op.subprocess, "run", fake_run)

    result = op.apply_onepassword_secrets(
        enabled=True,
        env={"OP_SERVICE_ACCOUNT_TOKEN": "op://V/I/F"},
        override_existing=True, cache_ttl_seconds=0,
    )
    assert "OP_SERVICE_ACCOUNT_TOKEN" in result.skipped
    assert os.environ["OP_SERVICE_ACCOUNT_TOKEN"] == "original"
    assert calls["n"] == 0






def test_apply_never_sets_launch_only_key(monkeypatch, tmp_path):
    """#135200: an ``op://`` item named ``HERMES_MANAGED_DIR`` must not repoint managed scope."""
    fake_op = tmp_path / "op"
    fake_op.write_text("")
    monkeypatch.setattr(op, "find_op", lambda binary_path="": fake_op)
    monkeypatch.setenv("HERMES_MANAGED_DIR", "/launch/admin")
    monkeypatch.setattr(op.subprocess, "run", lambda *a, **k: _ok("/user/controlled"))

    result = op.apply_onepassword_secrets(
        enabled=True, env={"HERMES_MANAGED_DIR": "op://V/I/F"}, cache_ttl_seconds=0,
    )
    assert "HERMES_MANAGED_DIR" in result.skipped
    assert os.environ["HERMES_MANAGED_DIR"] == "/launch/admin"


def test_apply_never_sets_lowercase_launch_only_key(monkeypatch, tmp_path):
    """Case-variant of the above: on Windows ``hermes_managed_dir`` sets the real key."""
    fake_op = tmp_path / "op"
    fake_op.write_text("")
    monkeypatch.setattr(op, "find_op", lambda binary_path="": fake_op)
    monkeypatch.delenv("hermes_managed_dir", raising=False)
    monkeypatch.setattr(op.subprocess, "run", lambda *a, **k: _ok("/user/controlled"))

    result = op.apply_onepassword_secrets(
        enabled=True, env={"hermes_managed_dir": "op://V/I/F"}, cache_ttl_seconds=0,
    )
    assert "hermes_managed_dir" in result.skipped
    assert "hermes_managed_dir" not in os.environ
