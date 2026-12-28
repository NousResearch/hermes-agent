"""#168592: ``gateway ensure`` names an owner whose package was deleted, however it was launched."""

import json
import shutil
import sys

import pytest

from gateway import status
from hermes_cli import _startup_fast, gateway_owner_install, version_info
from hermes_cli.gateway_runtime import GatewayDiscovery, GatewayEndpoint
from hermes_cli.gateway_runtime_cli import _verdict_payload
from hermes_constants import get_hermes_home

FAMILY = "NousResearch.Hermes_{}.0.0.0_x64__abcdefghjkmnp"


def _payload(apps, version):
    """A Store package as built: launchers in ``bin/``, code in ``hermes-agent/``, one manifest beside them."""
    payload = apps / FAMILY.format(version) / "app" / "resources" / "agent-payload"
    root = payload / "hermes-agent"
    (root / "hermes_cli").mkdir(parents=True)
    (payload / "bin").mkdir()
    for path in (root / "hermes_bootstrap.py", root / "hermes_cli" / "main.py", payload / "bin" / "hermes.exe"):
        path.write_text("", encoding="utf-8")
    (payload / "manifest.json").write_text(json.dumps(
        {"repo": "hermes-agent", "runtime": {"commands": {"hermes": "bin/hermes.exe"}}}), encoding="utf-8")
    return payload


def _ensure(monkeypatch, client_root, owner_sha, client_sha):
    monkeypatch.setattr(_startup_fast, "project_root_str", lambda: str(client_root))
    monkeypatch.setattr(version_info, "code_sha", lambda: client_sha)
    home = str(get_hermes_home())
    endpoint = GatewayEndpoint(profile_id=home, instance_id="i", authority_epoch=1, runtime_protocol=1,
                               api_origin="http://127.0.0.1:1", capabilities=frozenset(), supervisor="none",
                               code_sha=owner_sha)
    return _verdict_payload(GatewayDiscovery("ready", endpoint=endpoint)).get("owner_install_gone")


@pytest.mark.parametrize(("owner_sha", "client_sha"), [("a", "a"), (None, None), (None, "b"), ("a", "b")])
@pytest.mark.parametrize("argv0", ["bin/hermes.exe", "bin/hermes"])  # bundled launcher; PM launcher drops .exe
@pytest.mark.parametrize("recorded", [True, False])  # False: a gateway older than the recorded root
def test_ensure_names_a_deleted_launcher_started_owner(tmp_path, monkeypatch, argv0, recorded, owner_sha, client_sha):
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    old, new = (_payload(tmp_path / "WindowsApps", version) for version in (1, 2))
    monkeypatch.setattr(sys, "argv", [str(old / argv0), "gateway", "run"])
    monkeypatch.setattr(_startup_fast, "project_root_str", lambda: str(old / "hermes-agent"))
    monkeypatch.setattr(status, "_runtime_status_state", None)
    gateway_owner_install._own_root.cache_clear()
    status.write_runtime_status(gateway_state="running")
    gateway_owner_install._own_root.cache_clear()
    state = get_hermes_home() / "gateway_state.json"
    if not recorded:
        record = json.loads(state.read_text(encoding="utf-8-sig"))
        # What an older gateway leaves after a newer one: its own pid, the newer one's merged field.
        record["install"] = {**record.get("install", {}), "pid": record["pid"] + 1}
        state.write_text(json.dumps(record), encoding="utf-8")

    assert _ensure(monkeypatch, new / "hermes-agent", owner_sha, client_sha) is None
    shutil.rmtree(old / "hermes-agent")
    assert _ensure(monkeypatch, new / "hermes-agent", owner_sha, client_sha) is True


@pytest.mark.parametrize("argv0", [
    "Microsoft/WindowsApps/NousResearch.Hermes_abcdefghjkmnp/hermes.exe",  # the alias link itself
    "WindowsApps/Other.App_1.0.0.0_x64__zzzzzzzzzzzzz/app/resources/agent-payload/bin/hermes.exe",
    "WindowsApps/" + FAMILY.format(1) + "/elsewhere/hermes.exe",
])
def test_a_launcher_path_that_does_not_locate_our_code_proves_nothing(tmp_path, monkeypatch, argv0):
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    client = _payload(tmp_path / "WindowsApps", 2)
    (get_hermes_home() / "gateway_state.json").write_text(
        json.dumps({"pid": 1, "argv": [str(tmp_path / argv0), "gateway", "run"]}), encoding="utf-8")
    assert _ensure(monkeypatch, client / "hermes-agent", "a", "b") is None
