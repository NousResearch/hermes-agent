"""The machine's saved-gateways store never travels with a profile.

Contracts: ``profile create --clone-all`` leaves ``gateway-connections.json``,
``gateway-connection-tokens.json`` and their lock/corrupt sidecars behind (they are root state every
profile reads at the root); ``profile export`` ships none of them, and any ``{encoding, value}`` secret
envelope that reaches an export in another JSON file is masked. Driven through the real CLI.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from tests.fixtures.child_env import hermes_child_env

SECRET = "SECRET-SESSION-TOKEN-123"
REPO = Path(__file__).resolve().parents[2]


def _hermes(home: Path, *args: str) -> subprocess.CompletedProcess:
    env = hermes_child_env(lambda k: not k.startswith("HERMES_"))
    env.update(HOME=str(home), PYTHONPATH=str(REPO))
    return subprocess.run([sys.executable, "-m", "hermes_cli.main", *args], env=env, cwd=home,
                          capture_output=True, text=True, timeout=120, check=False)


def _seed_root(home: Path) -> Path:
    root = home / ".hermes"
    root.mkdir(parents=True)
    (root / "config.yaml").write_text("model: test\n", encoding="utf-8")
    env = hermes_child_env(lambda k: not k.startswith("HERMES_"))
    env.update(HOME=str(home), HERMES_HOME=str(root), PYTHONPATH=str(REPO))
    script = ("from hermes_cli import gateway_connections as g\n"
              f"g.save_connection({{'kind': 'remote', 'label': 'Box', 'url': 'http://10.0.0.5:9119', 'token': '{SECRET}'}})\n"
              "c, _ = g.save_connection({'kind': 'remote', 'label': 'Gw', 'url': 'https://gw.example', 'authMode': 'oauth'})\n"
              "g.write_tokens(c['id'], {'accessToken': 'AT-123456789012345', 'refreshToken': 'RT-123456789012345'})\n")
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=60)
    (root / "gateway-connections.json.corrupt-1700000000000").write_text(
        json.dumps({"connections": [{"token": {"encoding": "plain", "value": SECRET}}]}), encoding="utf-8")
    (root / "gateway-connections.json.lock").mkdir()
    return root


def test_clone_all_and_export_leave_the_saved_gateways_store_and_its_secrets_behind(tmp_path):
    home = tmp_path / "home"
    root = _seed_root(home)
    assert SECRET in (root / "gateway-connections.json").read_text()

    created = _hermes(home, "profile", "create", "cl", "--clone-all", "--no-alias")
    assert created.returncode == 0, created.stderr + created.stdout
    clone = root / "profiles" / "cl"
    assert clone.is_dir()
    assert not [p.name for p in clone.iterdir() if p.name.startswith("gateway-connection")]

    # A store copied in by hand (an older clone) still never ships, and neither does an envelope.
    for name in ("gateway-connections.json", "gateway-connection-tokens.json",
                 "gateway-connections.json.corrupt-1700000000000"):
        (clone / name).write_bytes((root / name).read_bytes())
    (clone / ".gateway-connection-tokens_ab12cd.tmp").write_bytes((root / "gateway-connection-tokens.json").read_bytes())
    (clone / "notes.json").write_text(json.dumps({"saved": {"encoding": "plain", "value": SECRET}}))
    out = tmp_path / "cl.tar.gz"
    exported = _hermes(home, "profile", "export", "cl", "-o", str(out))
    assert exported.returncode == 0, exported.stderr + exported.stdout
    with tarfile.open(out) as archive:
        names = archive.getnames()
        blob = b"".join(archive.extractfile(m).read() for m in archive.getmembers() if m.isfile())
    assert not [n for n in names if "gateway-connection" in n], names
    assert "cl/notes.json" in names
    assert SECRET.encode() not in blob


def test_no_agent_facing_door_opens_the_saved_gateways_or_the_portal_login(tmp_path, monkeypatch):
    """Desktop keeps the person's own Portal login in the tokens store. An agent that could read it could
    answer, as that person, the questions the Portal asks before it lets an agent act."""
    import agent.file_safety as fs
    from gateway.platforms import base as gateway_base
    from gateway.media_fetch import remote_path_is_denied
    from hermes_cli import gateway_connections
    from hermes_cli.ssh_workspace_fs import _ssh_rename_payload
    from hermes_cli.web_routers.files import _is_sensitive_path
    from tools.builtin.files.tool import read_file_tool, search_tool

    root = tmp_path / ".hermes"
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.setattr(gateway_base, "_HERMES_HOME", profile)
    monkeypatch.setattr(gateway_base, "_HERMES_ROOT", root)
    stores = [gateway_connections.store_path(root), gateway_connections.tokens_path(root)]
    copies = [root / f"{stores[1].name}.corrupt-1700000000000", root / f".{stores[1].stem}_ab12cd.tmp"]
    for path in (*stores, *copies, root / "notes.json"):
        path.write_text(json.dumps({"unbound": {"https://portal.example": {"refreshToken": SECRET}}}), encoding="utf-8")

    rename_guard = json.loads(_ssh_rename_payload("a", "b", "/home/u"))["sensitive_file_pattern"]
    for path in (*stores, *copies):
        assert "Access denied" in read_file_tool(str(path)), path
        assert _is_sensitive_path(path), path
        assert fs.is_write_denied(str(path)), path
        assert fs.deny_key(path.resolve()) in fs.credential_locations()[0], path  # what an upload scan leaves out
        assert gateway_base.validate_media_delivery_path(str(path)) is None, path
        assert re.fullmatch(rename_guard, path.name), path
        assert remote_path_is_denied(f"/home/u/.hermes/{path.name}", "/home/u"), path  # a sandbox's own login
    found = search_tool(SECRET, path=str(root))
    assert "notes.json" in found and "gateway-connection" not in found
    assert gateway_base.validate_media_delivery_path(str(root / "notes.json"))
    assert not remote_path_is_denied("/home/u/.hermes/notes.json", "/home/u")
