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
    """Single object from op 2.43.0 environment secret get --reveal --format=json."""
    return {"name": name, "value": value, "concealed": concealed}


def _assert_env_get_cmd(cmd: list[str], *, account: str = "") -> tuple[str, str]:
    assert cmd[1:4] == ["environment", "secret", "get"]
    assert "list" not in cmd
    variable = cmd[4]
    assert cmd[5] == "--environment"
    assert "--reveal" in cmd
    assert "--format=json" in cmd
    if account:
        assert cmd[cmd.index("--account") + 1] == account
    return cmd[6], variable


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
        "APP_KEY_ALIAS": "environment:///abc123/APP_KEY",
        "APP_TOKEN": "environment:///abc123/SERVICE_TOKEN",
        "VAULT_KEY": "op://Private/App/key",
    }
    expected = {
        "APP_KEY": "mock-key",
        "APP_KEY_ALIAS": "mock-key",
        "APP_TOKEN": "mock-token",
        "VAULT_KEY": "mock-vault",
    }
    for name in (*refs, "SERVICE_TOKEN", "UNRELATED"):
        monkeypatch.setenv(name, "original")
    monkeypatch.setattr(op, "find_op", lambda binary_path: tmp_path / "op")
    calls = []
    env_values = {
        ("abc123", "APP_KEY"): _environment_row("APP_KEY", "mock-key", concealed=False),
        ("abc123", "SERVICE_TOKEN"): _environment_row("SERVICE_TOKEN", "mock-token"),
    }

    def fake_run(cmd, **kwargs):
        if cmd[1] == "read":
            calls.append(("read", cmd[-1]))
            assert cmd[-1] == refs["VAULT_KEY"]
            return _ok("mock-vault\n")
        env_id, variable = _assert_env_get_cmd(cmd)
        calls.append(("get", env_id, variable))
        return _ok(json.dumps(env_values[(env_id, variable)]))

    monkeypatch.setattr(op.subprocess, "run", fake_run)
    result = op.apply_onepassword_secrets(enabled=True, env=refs, home_path=tmp_path)
    assert not result.warnings
    assert result.secrets == expected
    assert {key: os.environ[key] for key in expected} == expected
    assert os.environ["SERVICE_TOKEN"] == os.environ["UNRELATED"] == "original"
    assert sorted(calls) == [
        ("get", "abc123", "APP_KEY"),
        ("get", "abc123", "SERVICE_TOKEN"),
        ("read", refs["VAULT_KEY"]),
    ]
    assert json.loads((tmp_path / "op_cache.json").read_text())["secrets"] == expected
    cached, warnings = op.fetch_onepassword_secrets(references=refs, home_path=tmp_path)
    assert cached == expected and not warnings
    assert len(calls) == 3


def test_environment_zero_ttl_preserves_literal_multiline_values(monkeypatch, tmp_path):
    value = "  café '\"$HOME#=\\path\r\nsecond line\n"
    responses = iter([value, "updated"])

    def fake_run(cmd, **kwargs):
        env_id, variable = _assert_env_get_cmd(cmd)
        assert (env_id, variable) == ("abc123", "KEY")
        return _ok(json.dumps(_environment_row("KEY", next(responses))))

    monkeypatch.setattr(op.subprocess, "run", fake_run)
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


def test_environment_zero_ttl_overrides_populated_default_cache(monkeypatch, tmp_path):
    refs = {"APP_KEY": "environment:///abc123/KEY"}
    monkeypatch.setattr(op, "find_op", lambda binary_path: tmp_path / "op")
    monkeypatch.setenv("APP_KEY", "before")
    responses = iter(["cached-value", "fresh-value"])
    calls = []

    def fake_run(cmd, **kwargs):
        env_id, variable = _assert_env_get_cmd(cmd)
        assert (env_id, variable) == ("abc123", "KEY")
        calls.append((env_id, variable))
        return _ok(json.dumps(_environment_row("KEY", next(responses))))

    monkeypatch.setattr(op.subprocess, "run", fake_run)
    first = op.apply_onepassword_secrets(enabled=True, env=refs, home_path=tmp_path)
    assert not first.warnings and os.environ["APP_KEY"] == "cached-value"
    cache_path = tmp_path / "op_cache.json"
    prior_content = cache_path.read_bytes()
    assert json.loads(prior_content)["secrets"] == {"APP_KEY": "cached-value"}
    assert len(calls) == 1

    # Sanity-check the populated default-TTL cache is still valid.
    cached, warnings = op.fetch_onepassword_secrets(references=refs, home_path=tmp_path)
    assert cached == {"APP_KEY": "cached-value"} and not warnings
    assert len(calls) == 1

    # Switching to TTL 0 must bypass cache, win with the fresh CLI value, and leave the file unchanged.
    second = op.apply_onepassword_secrets(
        enabled=True, env=refs, cache_ttl_seconds=0, home_path=tmp_path,
    )
    assert not second.warnings and os.environ["APP_KEY"] == "fresh-value"
    assert len(calls) == 2
    assert cache_path.read_bytes() == prior_content


def test_environment_swapping_same_name_bindings_invalidates_cache(monkeypatch, tmp_path):
    def fake_run(cmd, **kwargs):
        env_id, variable = _assert_env_get_cmd(cmd)
        assert variable == "KEY"
        return _ok(json.dumps(_environment_row("KEY", f"from-{env_id}")))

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
    calls = []

    def fake_run(cmd, **kwargs):
        env_id, variable = _assert_env_get_cmd(cmd)
        calls.append((env_id, variable))
        if variable == "MISSING":
            return subprocess.CompletedProcess(cmd, 1, stdout="mock-secret-leak", stderr="mock-stderr-leak")
        return _ok(json.dumps(_environment_row("APP_KEY", "mock-key")))

    monkeypatch.setattr(op.subprocess, "run", fake_run)
    for _ in range(2):
        secrets, warnings = op.fetch_onepassword_secrets(
            references=refs, binary=tmp_path / "op", home_path=tmp_path,
        )
        assert secrets == {"APP_KEY": "mock-key"}
        assert warnings
        assert "mock-secret-leak" not in str(warnings) and "mock-stderr-leak" not in str(warnings)
        assert not (tmp_path / "op_cache.json").exists()
    assert calls == [
        ("abc123", "APP_KEY"), ("abc123", "MISSING"),
        ("abc123", "APP_KEY"), ("abc123", "MISSING"),
    ]


def test_environment_failure_deduplicates_aliases_with_no_list_fallback(monkeypatch, tmp_path):
    refs = {
        "APP_A": "environment:///abc123/FAIL_KEY",
        "APP_B": "environment:///abc123/FAIL_KEY",
    }
    calls = []

    def fake_run(cmd, **kwargs):
        env_id, variable = _assert_env_get_cmd(cmd)
        calls.append((env_id, variable))
        return subprocess.CompletedProcess(cmd, 1, stdout="mock-stdout-secret", stderr="mock-stderr-secret")

    monkeypatch.setattr(op.subprocess, "run", fake_run)
    secrets, warnings = op.fetch_onepassword_secrets(
        references=refs, binary=tmp_path / "op", home_path=tmp_path,
    )
    assert secrets == {}
    assert calls == [("abc123", "FAIL_KEY")]
    assert len(warnings) == 1
    assert "APP_A" in warnings[0] and "APP_B" in warnings[0]
    assert "mock-stdout-secret" not in warnings[0] and "mock-stderr-secret" not in warnings[0]
    assert not (tmp_path / "op_cache.json").exists()


@pytest.mark.parametrize("failure", [
    "exit", "timeout", "stdout_none", "json", "shape_list", "shape_scalar",
    "missing_name", "missing_value", "missing_concealed", "bad_concealed", "bad_value_type",
    "mismatch_name", "mismatch_case", "mismatch_ws", "empty", "nul", "surrogate",
])
def test_environment_failure_is_private_and_other_groups_still_resolve(monkeypatch, tmp_path, caplog, failure):
    marker = "mock-sensitive-output"

    def fake_run(cmd, **kwargs):
        env_id, variable = _assert_env_get_cmd(cmd)
        assert variable == "KEY"
        if env_id == "other":
            return _ok(json.dumps(_environment_row("KEY", "  good  ")))
        if failure == "exit":
            return subprocess.CompletedProcess(cmd, 1, stdout=marker, stderr=marker)
        if failure == "timeout":
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"], output=marker, stderr=marker)
        if failure == "stdout_none":
            return mock.Mock(returncode=0, stdout=None, stderr=marker)
        row = _environment_row("KEY", marker)
        return _ok({
            "json": marker,
            "shape_list": json.dumps([row]),
            "shape_scalar": json.dumps(marker),
            "missing_name": json.dumps({"value": marker, "concealed": True}),
            "missing_value": json.dumps({"name": "KEY", "concealed": True}),
            "missing_concealed": json.dumps({"name": "KEY", "value": marker}),
            "bad_concealed": json.dumps({"name": "KEY", "value": marker, "concealed": "true"}),
            "bad_value_type": json.dumps({"name": "KEY", "value": 123, "concealed": True}),
            "mismatch_name": json.dumps(_environment_row("OTHER", marker)),
            "mismatch_case": json.dumps(_environment_row("key", marker)),
            "mismatch_ws": json.dumps(_environment_row(" KEY ", marker)),
            "empty": json.dumps(_environment_row("KEY", " ")),
            "nul": json.dumps(_environment_row("KEY", marker + "\x00")),
            "surrogate": json.dumps(_environment_row("KEY", marker + "\ud800")),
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
        env_id, variable = _assert_env_get_cmd(cmd, account="demo")
        assert (env_id, variable) == ("abc123", "KEY")
        child = kwargs["env"]
        assert "APP_TOKEN" not in child and "CUSTOM_TOKEN" not in child
        calls.append(child["OP_SERVICE_ACCOUNT_TOKEN"])
        return _ok(json.dumps(_environment_row("KEY", f"response-{len(calls)}")))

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
