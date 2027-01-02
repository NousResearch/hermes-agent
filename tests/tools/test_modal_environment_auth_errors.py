"""Diagnosis of Modal authentication failures (#47264).

Exercises ``terminal_backends.modal`` directly with fake SDK objects — no real Modal
import or network access.
"""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest

from terminal_backends import modal as modal_env

SERVER_MESSAGE = "Token ID is malformed"
LONG_SDK_MESSAGE = (
    "Token missing. Could not authenticate client. If you have token "
    "credentials, see modal.com/docs/reference/modal.config for setup help. "
    "If you are a new user, register an account at modal.com, then run "
    "`modal token new`.")
assert len(LONG_SDK_MESSAGE) == 219


class FakeAuthError(Exception):
    """Stand-in for modal.exception.AuthError."""


def _install_fake_sdk(tmp_path: Path, monkeypatch):
    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    lookup_calls: list[tuple[str, object]] = []

    class _FakeImage:
        @staticmethod
        def from_id(image_id: str):
            return {"kind": "snapshot", "image_id": image_id}

        @staticmethod
        def from_registry(image: str, setup_dockerfile_commands=None):
            return {"kind": "registry", "image": image}

    async def _lookup_aio(name: str, create_if_missing: bool = False, client=None):
        lookup_calls.append((name, client))
        raise FakeAuthError(SERVER_MESSAGE)

    fake_modal = types.SimpleNamespace(
        Image=_FakeImage,
        App=types.SimpleNamespace(lookup=types.SimpleNamespace(aio=_lookup_aio)),
        exception=types.SimpleNamespace(AuthError=FakeAuthError),
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    monkeypatch.setattr(modal_env, "ensure_lazy_dep", lambda _extra: None)
    monkeypatch.setattr(modal_env, "_routed_token_pair", lambda: None)

    return {
        "hermes_home": hermes_home,
        "snapshot_store": hermes_home / "modal_snapshots.json",
        "lookup_calls": lookup_calls,
    }


def test_auth_diagnosis_names_the_credential_source_the_sdk_actually_read(tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_HOME", raising=False)
    present = tmp_path / "present-modal.toml"
    present.write_text("[default]\ntoken_id = 'tn-unknown'\n")
    absent = tmp_path / "absent-modal.toml"

    # Partial env pair with existing file: lookup wording only, never "comes from".
    branch_a = modal_env._diagnose_modal_auth_error(
        ValueError(SERVER_MESSAGE),
        environ={"MODAL_TOKEN_ID": "tk-secret-looking-value"},
        config_path=str(present),
    )
    assert SERVER_MESSAGE in branch_a and "tk-secret-looking-value" not in branch_a
    assert str(present) in branch_a and "~/.modal.toml" not in branch_a
    source_a = branch_a.splitlines()[1]
    assert "MODAL_TOKEN_ID in the environment" in source_a
    assert "MODAL_TOKEN_SECRET is not set, so the SDK looks for that half in" in source_a
    assert "comes from" not in source_a
    assert len(branch_a) <= 640

    # Partial env pair with absent file.
    branch_a_no_file = modal_env._diagnose_modal_auth_error(
        ValueError(SERVER_MESSAGE),
        environ={"MODAL_TOKEN_ID": "tk-secret-looking-value"},
        config_path=str(absent),
    )
    source_a_no_file = branch_a_no_file.splitlines()[1]
    assert f"{absent} supplied nothing" in source_a_no_file
    assert "no complete credential pair" in source_a_no_file
    assert len(branch_a_no_file) <= 640

    # Complete env pair.
    branch_a_complete = modal_env._diagnose_modal_auth_error(
        ValueError(SERVER_MESSAGE),
        environ={"MODAL_TOKEN_ID": "tk-a", "MODAL_TOKEN_SECRET": "ts-b"},
        config_path=str(present),
    )
    source_a_complete = branch_a_complete.splitlines()[1]
    assert "MODAL_TOKEN_ID/MODAL_TOKEN_SECRET in the environment supplies both halves" in source_a_complete
    assert f"nothing is read from {present}" in source_a_complete

    # No env vars + existing file: lookup-location wording (does not claim file supplied valid creds).
    branch_b = modal_env._diagnose_modal_auth_error(
        ValueError("Token not found"), environ={}, config_path=str(present),
    )
    assert "Token not found" in branch_b
    assert f"the SDK looks in {present}" in branch_b
    assert "the Modal profile in" not in branch_b
    assert "modal token new" in branch_b

    # No env vars + absent file.
    branch_c = modal_env._diagnose_modal_auth_error(
        ValueError(LONG_SDK_MESSAGE), environ={}, config_path=str(absent),
    )
    assert "Source: no Modal credentials found" in branch_c
    assert str(absent) in branch_c
    assert LONG_SDK_MESSAGE not in branch_c

    # Empty MODAL_TOKEN_ID="" still counts by membership in os.environ.
    branch_empty_token = modal_env._diagnose_modal_auth_error(
        ValueError(SERVER_MESSAGE), environ={"MODAL_TOKEN_ID": ""}, config_path=str(absent),
    )
    assert "MODAL_TOKEN_ID in the environment" in branch_empty_token
    assert "no Modal credentials found" not in branch_empty_token

    # Default path resolution: MODAL_CONFIG_PATH honored, unset falls back to ~/.modal.toml.
    branch_modalcfg = modal_env._diagnose_modal_auth_error(
        ValueError(SERVER_MESSAGE), environ={"MODAL_CONFIG_PATH": str(present)},
    )
    assert f"the SDK looks in {present}" in branch_modalcfg

    branch_default = modal_env._diagnose_modal_auth_error(ValueError(SERVER_MESSAGE), environ={})
    expanded_default = os.path.expanduser("~/.modal.toml")
    assert expanded_default in branch_default
    assert "~/.modal.toml" not in branch_default


def test_auth_diagnosis_distinguishes_empty_modal_config_path_from_unset():
    empty_cfg = modal_env._diagnose_modal_auth_error(
        ValueError(SERVER_MESSAGE), environ={"MODAL_CONFIG_PATH": ""},
    )
    assert "MODAL_CONFIG_PATH is explicitly empty" in empty_cfg
    assert os.path.expanduser("~/.modal.toml") not in empty_cfg

    empty_cfg_partial = modal_env._diagnose_modal_auth_error(
        ValueError(SERVER_MESSAGE), environ={"MODAL_TOKEN_ID": "tk-a", "MODAL_CONFIG_PATH": ""},
    )
    assert "MODAL_CONFIG_PATH is explicitly empty" in empty_cfg_partial
    assert "no complete credential pair" in empty_cfg_partial


def test_auth_diagnosis_routed_profile_ignores_launch_env(tmp_path, monkeypatch):
    profile_home = tmp_path / "profiles" / "worker"
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    monkeypatch.setenv("MODAL_TOKEN_ID", "tk-launch-should-not-blame")
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(tmp_path / "launch-modal.toml"))

    msg = modal_env._diagnose_modal_auth_error(ValueError(SERVER_MESSAGE), routed=True)
    assert "this routed profile's MODAL_TOKEN_ID/MODAL_TOKEN_SECRET" in msg
    assert "not launch-process os.environ or ~/.modal.toml" in msg
    assert "launch-modal.toml" not in msg
    assert "tk-launch-should-not-blame" not in msg
    assert len(msg) <= 640


def test_auth_diagnosis_worst_case_fits_budget_and_caps_detail_on_words(monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(Path.home() / ".hermes/profiles/coder"))
    raw_detail = (" ".join(["abcdef"] * 72))[:500]
    path60 = "/m/" + "d" * 55 + "/a"
    assert len(raw_detail) == 500 and len(path60) == 60

    message = modal_env._diagnose_modal_auth_error(
        ValueError(raw_detail),
        environ={"MODAL_TOKEN_ID": "tk-a", "MODAL_TOKEN_SECRET": "ts-b"},
        config_path=path60,
    )
    assert len(message) <= 640
    assert message.splitlines()[-1].startswith("Fix:")

    no_file = modal_env._diagnose_modal_auth_error(
        ValueError(raw_detail), environ={"MODAL_TOKEN_ID": "tk-a"}, config_path=path60,
    )
    assert len(no_file) <= 640 and f"{path60} supplied nothing" in no_file

    prefix = "Modal authentication failed ("
    first = message.splitlines()[0]
    kept = first[len(prefix):-3]
    assert raw_detail.startswith(kept) and raw_detail[len(kept)] == " "

    token = "X" * 200
    spacey = modal_env._diagnose_modal_auth_error(
        ValueError("Error: " + token), environ={}, config_path="/nonexistent/x.toml",
    ).splitlines()[0]
    kept_spacey = spacey[len(prefix):-3]
    assert kept_spacey.startswith("Error: ") and len(kept_spacey) == 200

    token2 = "Y" * 250
    spaceless = modal_env._diagnose_modal_auth_error(
        ValueError(token2), environ={}, config_path="/nonexistent/x.toml",
    ).splitlines()[0]
    assert spaceless[len(prefix):-3] == token2[:200]


def test_auth_failure_becomes_diagnosed_runtime_error_preserving_cause(tmp_path, monkeypatch):
    monkeypatch.setenv("MODAL_TOKEN_ID", "tk-not-an-id")
    state = _install_fake_sdk(tmp_path, monkeypatch)

    class _RecordingWorker(modal_env._AsyncWorker):
        stops = 0

        def stop(self):
            type(self).stops += 1
            super().stop()

    monkeypatch.setattr(modal_env, "_AsyncWorker", _RecordingWorker)
    with pytest.raises(RuntimeError) as excinfo:
        modal_env.ModalEnvironment(image="python:3.11", task_id="auth-task")

    assert state["lookup_calls"] == [("hermes-agent", None)]
    assert str(excinfo.value).startswith(f"Modal authentication failed ({SERVER_MESSAGE}).")
    assert "MODAL_TOKEN_ID" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, FakeAuthError)
    assert _RecordingWorker.stops == 1


def test_auth_failure_on_snapshot_path_keeps_the_recorded_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("MODAL_TOKEN_ID", "tk-not-an-id")
    state = _install_fake_sdk(tmp_path, monkeypatch)
    state["snapshot_store"].write_text(json.dumps({"direct:snap-task": "im-keepme"}))

    with pytest.raises(RuntimeError):
        modal_env.ModalEnvironment(image="python:3.11", task_id="snap-task")

    assert json.loads(state["snapshot_store"].read_text()) == {"direct:snap-task": "im-keepme"}
