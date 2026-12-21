"""Regression tests for #40597: _APPLIED_HOMES must be marked AFTER a real
fetch attempt, so early failures (malformed config, disabled sources) stay
retryable within the process instead of being permanently skipped."""
from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import env_loader
from hermes_constants import hermes_home_key


@pytest.fixture(autouse=True)
def _reset():
    env_loader.reset_secret_source_cache()
    yield
    env_loader.reset_secret_source_cache()
    from agent.secret_sources import registry
    registry._reset_registry_for_tests()


def _write_enabled_config(home: Path):
    (home / "config.yaml").write_text(
        "secrets:\n"
        "  bitwarden:\n"
        "    enabled: true\n"
        "    project_id: proj\n"
    )


def test_malformed_config_does_not_permanently_skip(tmp_path, monkeypatch):
    """Config error on first call → fixed config on second call must apply."""
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("secrets: [unclosed")  # malformed YAML

    env_loader._apply_external_secret_sources(home)
    assert hermes_home_key(home) not in env_loader._APPLIED_HOMES

    # User fixes the config; same process must now attempt the fetch.
    _write_enabled_config(home)
    monkeypatch.setenv("BWS_ACCESS_TOKEN", "0.t")

    import agent.secret_sources.bitwarden as bw
    calls = {"n": 0}

    def fake_fetch(**kwargs):
        calls["n"] += 1
        return {"NEW_KEY_40597": "val"}, []

    monkeypatch.setattr(bw, "find_bws", lambda install_if_missing=True: home / "bws")
    monkeypatch.setattr(bw, "fetch_bitwarden_secrets", fake_fetch)
    monkeypatch.delenv("NEW_KEY_40597", raising=False)

    from agent.secret_sources import registry
    registry._reset_registry_for_tests()

    env_loader._apply_external_secret_sources(home)
    assert calls["n"] == 1
    assert hermes_home_key(home) in env_loader._APPLIED_HOMES
    monkeypatch.delenv("NEW_KEY_40597", raising=False)


def test_no_secrets_section_does_not_mark_applied(tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("model:\n  provider: openrouter\n")
    env_loader._apply_external_secret_sources(home)
    assert hermes_home_key(home) not in env_loader._APPLIED_HOMES


def test_disabled_sources_do_not_mark_applied(tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        "secrets:\n  bitwarden:\n    enabled: false\n    project_id: p\n"
    )
    from agent.secret_sources import registry
    registry._reset_registry_for_tests()
    env_loader._apply_external_secret_sources(home)
    assert hermes_home_key(home) not in env_loader._APPLIED_HOMES


def test_fetch_error_still_marks_applied(tmp_path, monkeypatch):
    """A real fetch attempt that FAILS still marks the home — otherwise every
    import-time load_hermes_dotenv() would re-fetch and re-print the same
    error 3-5x per startup."""
    home = tmp_path / ".hermes"
    home.mkdir()
    _write_enabled_config(home)
    monkeypatch.setenv("BWS_ACCESS_TOKEN", "0.dead")

    import agent.secret_sources.bitwarden as bw
    calls = {"n": 0}

    def boom(**kwargs):
        calls["n"] += 1
        raise RuntimeError("bws exited 1: network unreachable")

    monkeypatch.setattr(bw, "find_bws", lambda install_if_missing=True: home / "bws")
    monkeypatch.setattr(bw, "fetch_bitwarden_secrets", boom)

    from agent.secret_sources import registry
    registry._reset_registry_for_tests()

    env_loader._apply_external_secret_sources(home)
    env_loader._apply_external_secret_sources(home)  # second call = no-op
    assert calls["n"] == 1
    assert hermes_home_key(home) in env_loader._APPLIED_HOMES


def test_success_marks_applied_and_second_call_noop(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    _write_enabled_config(home)
    monkeypatch.setenv("BWS_ACCESS_TOKEN", "0.t")
    monkeypatch.delenv("KEY_OK_40597", raising=False)

    import agent.secret_sources.bitwarden as bw
    calls = {"n": 0}

    def fake_fetch(**kwargs):
        calls["n"] += 1
        return {"KEY_OK_40597": "v"}, []

    monkeypatch.setattr(bw, "find_bws", lambda install_if_missing=True: home / "bws")
    monkeypatch.setattr(bw, "fetch_bitwarden_secrets", fake_fetch)

    from agent.secret_sources import registry
    registry._reset_registry_for_tests()

    env_loader._apply_external_secret_sources(home)
    env_loader._apply_external_secret_sources(home)
    assert calls["n"] == 1
    monkeypatch.delenv("KEY_OK_40597", raising=False)


def test_hydration_locks_per_home_and_still_fetches_once(tmp_path, monkeypatch):
    """#152902: a slow pull for home A holds only A's lock. An already-hydrated home and a cold home B
    return without waiting; a second caller for A waits for the first and reuses its result."""
    import threading

    from agent.secret_sources import registry

    homes = {name: tmp_path / name for name in ("a", "b", "c")}
    for home in homes.values():
        home.mkdir()
    for name in ("a", "c"):
        (homes[name] / "config.yaml").write_text("secrets:\n  command:\n    enabled: true\n    command: \"true\"\n")
    from types import SimpleNamespace

    entered, release, calls = threading.Event(), threading.Event(), []

    def _apply_all(cfg, home, environ=None):  # a successful source on every OS (``command`` is POSIX-only)
        calls.append(Path(home).name)
        if Path(home).name == "a":
            entered.set()
            release.wait(timeout=20)
        ok = SimpleNamespace(name="fake", result=SimpleNamespace(ok=True), skipped_existing=())
        return SimpleNamespace(sources=[ok], provenance={})

    monkeypatch.setattr(registry, "apply_all", _apply_all)
    env_loader.hydrate_profile_secret_sources(homes["c"])
    assert hermes_home_key(homes["c"]) in env_loader._APPLIED_HOMES
    first = threading.Thread(target=env_loader.hydrate_profile_secret_sources, args=(homes["a"],), daemon=True)
    second = threading.Thread(target=env_loader.hydrate_profile_secret_sources, args=(homes["a"],), daemon=True)
    first.start()
    try:
        assert entered.wait(timeout=10)
        second.start()
        for name in ("b", "c"):
            done = threading.Event()
            threading.Thread(target=lambda h=homes[name]: (env_loader.hydrate_profile_secret_sources(h), done.set()),
                             daemon=True).start()
            assert done.wait(timeout=5), f"home {name} waited for home a's pull"
        assert second.is_alive()  # same home: serialized behind the first pull
    finally:
        release.set()
        first.join(timeout=10)
        second.join(timeout=10)
    assert calls == ["c", "a"]


def test_a_reset_during_a_pull_discards_that_pull_and_re_pulls(tmp_path, monkeypatch):
    """Review of #152902's fix: a reset that lands while a pull is in flight (a cron fire after a config
    edit) must win. The in-flight result is discarded and the home re-pulled, never recorded as loaded
    with the pre-reset value (or with no value at all)."""
    from types import SimpleNamespace

    from agent.secret_sources import registry

    home = tmp_path / "x"
    home.mkdir()
    (home / "config.yaml").write_text("secrets:\n  command:\n    enabled: true\n    command: \"true\"\n")
    served = iter(["before", "after"])

    def _apply_all(cfg, h, environ=None):
        value = next(served)
        if value == "before":  # the operator rotates the value and resets the home mid-pull
            env_loader.reset_secret_source_cache(h)
        environ["W2_KEY"] = value
        ok = SimpleNamespace(name="fake", result=SimpleNamespace(ok=True), skipped_existing=())
        return SimpleNamespace(sources=[ok], provenance={"W2_KEY": SimpleNamespace(source="fake", authoritative=True)})

    monkeypatch.setattr(registry, "apply_all", _apply_all)
    assert env_loader.hydrate_profile_secret_sources(home) == {"W2_KEY": "after"}
    assert hermes_home_key(home) in env_loader._APPLIED_HOMES
    assert env_loader.get_secret_source_values(home) == {"W2_KEY": "after"}
    assert env_loader.hydrate_profile_secret_sources(home) == {"W2_KEY": "after"}


def test_helper_with_no_key_value_map_stays_retryable(tmp_path, monkeypatch):
    """#166299: a ``secrets.command`` helper that answers ok with zero KEY=VALUE secrets is a
    misconfiguration, not a completed apply — fixing it in-process must take effect on the next load."""
    import os

    home = tmp_path / ".hermes"
    home.mkdir()
    secret_file = tmp_path / "secret.env"
    secret_file.write_text("REPRO_TOKEN_166299 is not a KEY=VALUE map yet\n")
    helper = tmp_path / "helper.sh"
    helper.write_text(f"#!/bin/sh\ncat {secret_file}\n")
    helper.chmod(0o755)
    (home / "config.yaml").write_text(
        "secrets:\n"
        "  command:\n"
        "    enabled: true\n"
        f"    command: {helper}\n"
    )
    monkeypatch.delenv("REPRO_TOKEN_166299", raising=False)

    from agent.secret_sources import registry
    registry._reset_registry_for_tests()

    env_loader._apply_external_secret_sources(home)
    assert hermes_home_key(home) not in env_loader._APPLIED_HOMES
    assert "REPRO_TOKEN_166299" not in os.environ

    secret_file.write_text("REPRO_TOKEN_166299=abc123\n")
    env_loader._apply_external_secret_sources(home)
    assert hermes_home_key(home) in env_loader._APPLIED_HOMES
    assert os.environ["REPRO_TOKEN_166299"] == "abc123"
    monkeypatch.delenv("REPRO_TOKEN_166299", raising=False)


def test_an_ok_source_with_failed_reads_still_latches_the_home(tmp_path, monkeypatch):
    """#166299 narrows the retryable case to the command helper's empty map: an ok source whose
    warnings are failed reads (1Password) still latches, so repeated loads do not re-run them."""
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        "secrets:\n"
        "  onepassword:\n"
        "    enabled: true\n"
        "    env:\n"
        "      ANTHROPIC_API_KEY: 'op://Private/Anthropic/credential'\n"
    )
    import agent.secret_sources.onepassword as op_module

    calls = {"n": 0}

    def fake_fetch(**kwargs):
        calls["n"] += 1
        return {}, ["op read failed for op://Private/Anthropic/credential"]

    monkeypatch.setattr(op_module, "find_op", lambda *_a, **_kw: Path("/fake/op"))
    monkeypatch.setattr(op_module, "fetch_onepassword_secrets", fake_fetch)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    from agent.secret_sources import registry
    registry._reset_registry_for_tests()

    env_loader._apply_external_secret_sources(home)
    env_loader._apply_external_secret_sources(home)

    assert calls["n"] == 1
    assert hermes_home_key(home) in env_loader._APPLIED_HOMES


def test_mixed_report_with_applied_source_and_command_empty_map_stays_retryable(tmp_path, monkeypatch):
    """F4: another source applying a secret in the same pass must not latch a home whose command
    helper answered with no map, or fixing the helper in-process still does nothing."""
    import os

    home = tmp_path / ".hermes"
    home.mkdir()
    secret_file = tmp_path / "secret.env"
    secret_file.write_text("MIXED_COMMAND_TOKEN is not a KEY=VALUE map yet\n")
    helper = tmp_path / "helper.sh"
    helper.write_text(f"#!/bin/sh\ncat {secret_file}\n")
    helper.chmod(0o755)
    (home / "config.yaml").write_text(
        "secrets:\n"
        "  command:\n"
        "    enabled: true\n"
        f"    command: {helper}\n"
        "  onepassword:\n"
        "    enabled: true\n"
        "    env:\n"
        "      MIXED_ONEPASSWORD_KEY: 'op://Private/Mixed/credential'\n"
    )
    import agent.secret_sources.onepassword as op_module

    monkeypatch.setattr(op_module, "find_op", lambda *_a, **_kw: Path("/fake/op"))
    monkeypatch.setattr(
        op_module,
        "fetch_onepassword_secrets",
        lambda **_kw: ({"MIXED_ONEPASSWORD_KEY": "from-op"}, []),
    )
    monkeypatch.delenv("MIXED_ONEPASSWORD_KEY", raising=False)
    monkeypatch.delenv("MIXED_COMMAND_TOKEN", raising=False)

    from agent.secret_sources import registry
    registry._reset_registry_for_tests()

    env_loader._apply_external_secret_sources(home)
    key = hermes_home_key(home)
    assert os.environ["MIXED_ONEPASSWORD_KEY"] == "from-op"
    assert key not in env_loader._APPLIED_HOMES

    secret_file.write_text("MIXED_COMMAND_TOKEN=fixed-in-process\n")
    env_loader._apply_external_secret_sources(home)
    assert os.environ["MIXED_COMMAND_TOKEN"] == "fixed-in-process"
    assert key in env_loader._APPLIED_HOMES
    monkeypatch.delenv("MIXED_ONEPASSWORD_KEY", raising=False)
    monkeypatch.delenv("MIXED_COMMAND_TOKEN", raising=False)


def test_hydration_keeps_command_empty_map_retryable(tmp_path):
    """F5: hydrate_profile_secret_sources must not latch a warning-only ok command report either."""
    home = tmp_path / ".hermes"
    home.mkdir()
    secret_file = tmp_path / "secret.env"
    secret_file.write_text("HYDRATE_TOKEN is not a KEY=VALUE map yet\n")
    helper = tmp_path / "helper.sh"
    helper.write_text(f"#!/bin/sh\ncat {secret_file}\n")
    helper.chmod(0o755)
    (home / "config.yaml").write_text(
        "secrets:\n"
        "  command:\n"
        "    enabled: true\n"
        f"    command: {helper}\n"
    )

    from agent.secret_sources import registry
    registry._reset_registry_for_tests()

    assert env_loader.hydrate_profile_secret_sources(home) == {}
    key = hermes_home_key(home)
    assert key not in env_loader._APPLIED_HOMES

    secret_file.write_text("HYDRATE_TOKEN=fixed-value\n")
    assert env_loader.hydrate_profile_secret_sources(home) == {"HYDRATE_TOKEN": "fixed-value"}
    assert key in env_loader._APPLIED_HOMES


def test_no_map_command_helper_is_ready_but_still_retryable(tmp_path, monkeypatch):
    """F6: after an apply where only the command helper's empty map blocked latching, the home is
    settled for loop-side callers (secret_sources_ready True) without entering the retry cache
    (_APPLIED_HOMES), so fixing the helper still applies on the next in-process call."""
    import os

    home = tmp_path / ".hermes"
    home.mkdir()
    secret_file = tmp_path / "secret.env"
    secret_file.write_text("F6_TOKEN is not a KEY=VALUE map yet\n")
    helper = tmp_path / "helper.sh"
    helper.write_text(f"#!/bin/sh\ncat {secret_file}\n")
    helper.chmod(0o755)
    (home / "config.yaml").write_text(
        "secrets:\n"
        "  command:\n"
        "    enabled: true\n"
        f"    command: {helper}\n"
    )
    monkeypatch.delenv("F6_TOKEN", raising=False)

    from agent.secret_sources import registry
    registry._reset_registry_for_tests()

    env_loader._apply_external_secret_sources(home)
    key = hermes_home_key(home)
    assert key not in env_loader._APPLIED_HOMES
    assert env_loader.secret_sources_ready(home) is True
    assert env_loader._loaded_snapshot(key) is None

    secret_file.write_text("F6_TOKEN=fixed-without-restart\n")
    env_loader._apply_external_secret_sources(home)
    assert os.environ["F6_TOKEN"] == "fixed-without-restart"
    assert key in env_loader._APPLIED_HOMES
    monkeypatch.delenv("F6_TOKEN", raising=False)


def test_hydration_no_map_command_helper_is_ready_but_still_retryable(tmp_path):
    """F6 (hydrate path): a hydrated home whose command helper returned no map is settled for
    secret_sources_ready but stays retryable, and fixing the helper applies on the next hydrate."""
    home = tmp_path / ".hermes"
    home.mkdir()
    secret_file = tmp_path / "secret.env"
    secret_file.write_text("F6_HYDRATE_TOKEN is not a KEY=VALUE map yet\n")
    helper = tmp_path / "helper.sh"
    helper.write_text(f"#!/bin/sh\ncat {secret_file}\n")
    helper.chmod(0o755)
    (home / "config.yaml").write_text(
        "secrets:\n"
        "  command:\n"
        "    enabled: true\n"
        f"    command: {helper}\n"
    )

    from agent.secret_sources import registry
    registry._reset_registry_for_tests()

    assert env_loader.hydrate_profile_secret_sources(home) == {}
    key = hermes_home_key(home)
    assert key not in env_loader._APPLIED_HOMES
    assert env_loader.secret_sources_ready(home) is True

    secret_file.write_text("F6_HYDRATE_TOKEN=fixed-value\n")
    assert env_loader.hydrate_profile_secret_sources(home) == {"F6_HYDRATE_TOKEN": "fixed-value"}
    assert key in env_loader._APPLIED_HOMES


def _script_home(tmp_path: Path):
    home = tmp_path / ".hermes"
    home.mkdir()
    secret_file = tmp_path / "f8-secret.env"
    secret_file.write_text("F8_TOKEN is not a KEY=VALUE map yet\n")
    helper = tmp_path / "f8-helper.sh"
    helper.write_text(f"#!/bin/sh\ncat {secret_file}\n")
    helper.chmod(0o755)
    return home, helper


def _command_config(helper: Path, extra: str = "") -> str:
    return (
        "secrets:\n"
        "  command:\n"
        "    enabled: true\n"
        f"    command: {helper}\n"
        + extra
    )


def _run_secret_pass(pass_path: str, home: Path) -> None:
    if pass_path == "apply":
        env_loader._apply_external_secret_sources(home)
    else:
        env_loader.hydrate_profile_secret_sources(home)


@pytest.mark.parametrize("pass_path", ["apply", "hydrate"])
def test_failing_mixed_report_discards_attempted_home(tmp_path, monkeypatch, pass_path):
    """F8: once a home is in _ATTEMPTED_HOMES, a later report with the warning-only command
    helper plus a failing source (Bitwarden enabled without its token) must discard the marker,
    not leave secret_sources_ready() true for a home whose last pass failed."""
    home, helper = _script_home(tmp_path)
    (home / "config.yaml").write_text(_command_config(helper))
    monkeypatch.delenv("BWS_ACCESS_TOKEN", raising=False)

    from agent.secret_sources import registry
    registry._reset_registry_for_tests()

    _run_secret_pass(pass_path, home)
    key = hermes_home_key(home)
    assert key in env_loader._ATTEMPTED_HOMES

    (home / "config.yaml").write_text(_command_config(
        helper, "  bitwarden:\n    enabled: true\n    project_id: proj\n"))
    _run_secret_pass(pass_path, home)
    assert key not in env_loader._ATTEMPTED_HOMES
    assert key not in env_loader._APPLIED_HOMES
    assert env_loader.secret_sources_ready(home) is False


@pytest.mark.parametrize("pass_path", ["apply", "hydrate"])
def test_disabled_config_discards_attempted_home(tmp_path, pass_path):
    """F8: an early return for a disabled source config must discard a stale _ATTEMPTED_HOMES
    entry, so secret_sources_ready() cannot stay true from the previous pass."""
    home, helper = _script_home(tmp_path)
    (home / "config.yaml").write_text(_command_config(helper))

    from agent.secret_sources import registry
    registry._reset_registry_for_tests()

    _run_secret_pass(pass_path, home)
    key = hermes_home_key(home)
    assert key in env_loader._ATTEMPTED_HOMES

    (home / "config.yaml").write_text(
        "secrets:\n  bitwarden:\n    enabled: false\n    project_id: proj\n"
    )
    _run_secret_pass(pass_path, home)
    assert key not in env_loader._ATTEMPTED_HOMES
    assert env_loader.secret_sources_ready(home) is False


def test_scope_state_reads_ready_and_retry_pending_atomically(tmp_path):
    """F11: secret_sources_scope_state is the one-lock composition of ready and retry-pending:
    attempted-but-unloaded is not ready and still retry-pending, loaded is ready, and a home with
    no secrets section is ready."""
    home = tmp_path / "scope_state"
    home.mkdir()
    (home / "config.yaml").write_text(
        "secrets:\n  command:\n    enabled: true\n    command: \"true\"\n"
    )
    key = hermes_home_key(home)
    assert env_loader.secret_sources_scope_state(home) == (False, False)

    with env_loader._SECRET_SOURCE_RECORD_LOCK:
        env_loader._ATTEMPTED_HOMES.add(key)
    assert env_loader.secret_sources_ready(home) is True
    assert env_loader.secret_sources_retry_pending(home) is True
    assert env_loader.secret_sources_scope_state(home) == (False, True)

    with env_loader._SECRET_SOURCE_RECORD_LOCK:
        env_loader._ATTEMPTED_HOMES.discard(key)
        env_loader._APPLIED_HOMES.add(key)
    assert env_loader.secret_sources_scope_state(home) == (True, False)

    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "config.yaml").write_text("model:\n  provider: openrouter\n")
    assert env_loader.secret_sources_scope_state(plain) == (True, False)


@pytest.mark.parametrize("pass_path", ["apply", "hydrate"])
def test_removed_secrets_config_discards_attempted_home(tmp_path, pass_path):
    """F8: an early return for an empty/removed secrets config must discard a stale
    _ATTEMPTED_HOMES entry; readiness then comes from the absent section, not the old pass."""
    home, helper = _script_home(tmp_path)
    (home / "config.yaml").write_text(_command_config(helper))

    from agent.secret_sources import registry
    registry._reset_registry_for_tests()

    _run_secret_pass(pass_path, home)
    key = hermes_home_key(home)
    assert key in env_loader._ATTEMPTED_HOMES

    (home / "config.yaml").write_text("model:\n  provider: openrouter\n")
    _run_secret_pass(pass_path, home)
    assert key not in env_loader._ATTEMPTED_HOMES
    assert env_loader.secret_sources_ready(home) is True
