"""Setup wizards must validate replacement credentials before persisting them."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import onepassword_secrets_cli as op_cli
from hermes_cli import secrets_cli as bw_cli


def _bw_args() -> argparse.Namespace:
    return argparse.Namespace(
        access_token="0.candidate",
        server_url="https://vault.bitwarden.com",
        project_id="project-1",
    )


def _prepare_bitwarden(monkeypatch, tmp_path, events: list[str]) -> None:
    monkeypatch.setattr(
        bw_cli.bw,
        "find_bws",
        lambda install_if_missing=False: Path("/fake/bws"),
    )
    monkeypatch.setattr(bw_cli, "_bws_version", lambda binary: "2.0.0")
    monkeypatch.setattr(
        bw_cli,
        "load_config",
        lambda: {"secrets": {"bitwarden": {"access_token_env": "BWS_ACCESS_TOKEN"}}},
    )
    monkeypatch.setattr(bw_cli, "get_env_path", lambda: tmp_path / ".env")
    monkeypatch.setattr(
        bw_cli,
        "save_env_value",
        lambda name, value: events.append("save_env"),
    )
    monkeypatch.setattr(
        bw_cli,
        "save_config",
        lambda config: events.append("save_config"),
    )


def test_bitwarden_setup_rejected_token_does_not_replace_working_token(
    monkeypatch, tmp_path
):
    events: list[str] = []
    _prepare_bitwarden(monkeypatch, tmp_path, events)
    monkeypatch.setenv("BWS_ACCESS_TOKEN", "0.working")

    def reject_candidate(**kwargs):
        events.append("fetch")
        raise RuntimeError("candidate rejected")

    monkeypatch.setattr(bw_cli.bw, "fetch_bitwarden_secrets", reject_candidate)

    assert bw_cli.cmd_setup(_bw_args()) == 1
    assert events == ["fetch"]
    assert bw_cli.os.environ["BWS_ACCESS_TOKEN"] == "0.working"


# ``op whoami`` stand-ins. The interpreter runs as the op binary, so ``op whoami`` becomes
# ``python whoami``: ./whoami from the cwd (portable, no shell scripts).
_OP_WHOAMI = {
    "accepted": "print('svc@example')",
    "rejected": "import sys; sys.stderr.write('[ERROR] invalid service account token'); sys.exit(1)",
}


def _op_args(binary_path: str) -> argparse.Namespace:
    return argparse.Namespace(
        account="",
        binary_path=binary_path,
        token="candidate-token",
        token_env="OP_SERVICE_ACCOUNT_TOKEN",
    )


def _prepare_onepassword(monkeypatch, tmp_path, events: list) -> None:
    monkeypatch.setattr(op_cli, "_op_version", lambda binary: "2.30.0")
    monkeypatch.setattr(op_cli, "load_config", dict)
    monkeypatch.setattr(op_cli, "get_env_path", lambda: tmp_path / ".env")
    monkeypatch.setattr(
        op_cli,
        "save_env_value",
        lambda name, value: events.append(("save_env", name, value)),
    )
    monkeypatch.setattr(
        op_cli,
        "save_config",
        lambda config: events.append("save_config"),
    )


@pytest.mark.parametrize(
    ("outcome", "rc", "message"),
    [
        ("accepted", 0, "token accepted (svc@example)"),
        ("rejected", 1, "op did not accept the token: [ERROR] invalid service account token"),
        # op that cannot start (here: a directory) leaves the token unverified, not rejected.
        ("unrunnable", 1, "Could not verify the token: op did not run"),
    ],
)
def test_onepassword_setup_saves_only_a_verified_token(
    monkeypatch, tmp_path, capsys, outcome, rc, message
):
    events: list = []
    _prepare_onepassword(monkeypatch, tmp_path, events)
    monkeypatch.setenv("OP_SERVICE_ACCOUNT_TOKEN", "working-token")
    monkeypatch.chdir(tmp_path)
    if outcome == "unrunnable":
        binary = tmp_path / "op-dir"
        binary.mkdir()
    else:
        (tmp_path / "whoami").write_text(_OP_WHOAMI[outcome], encoding="utf-8")
        binary = Path(sys.executable)

    assert op_cli.cmd_setup(_op_args(str(binary))) == rc

    assert message in " ".join(capsys.readouterr().out.split())
    if rc == 0:
        assert events == [("save_env", "OP_SERVICE_ACCOUNT_TOKEN", "candidate-token"), "save_config"]
        assert op_cli.os.environ["OP_SERVICE_ACCOUNT_TOKEN"] == "candidate-token"
    else:
        assert events == []
        assert op_cli.os.environ["OP_SERVICE_ACCOUNT_TOKEN"] == "working-token"


def test_onepassword_candidate_token_probe_runs_without_connect_credentials(monkeypatch):
    """op prefers OP_CONNECT_* over OP_SERVICE_ACCOUNT_TOKEN: the candidate's whoami child
    must carry only the candidate, or a working Connect server vouches for a bad token."""
    monkeypatch.setenv("OP_CONNECT_HOST", "https://connect.invalid")
    monkeypatch.setenv("OP_CONNECT_TOKEN", "connect-token")
    seen: dict = {}

    def fake_run(cmd, env=None, **kw):
        seen.update(env or {})
        return subprocess.CompletedProcess(cmd, 0, stdout="sa@example\n", stderr="")

    monkeypatch.setattr(op_cli.subprocess, "run", fake_run)

    assert op_cli._op_whoami(Path("op"), "", token_value="candidate") is not None
    assert seen.get("OP_SERVICE_ACCOUNT_TOKEN") == "candidate"
    assert not {"OP_CONNECT_HOST", "OP_CONNECT_TOKEN"} & set(seen)
