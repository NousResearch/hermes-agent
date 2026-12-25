"""Containers of ``docker run`` MCP servers end with the connection, and nobody else's is touched."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import psutil
import pytest

from hermes_cli.process_identity import worker_birth
from tests.tools.mcp.fixtures import reset_mcp_state, stdio_server_config
from tools.mcp.docker_containers import DockerRunServer, _pid_scope
from tools.mcp.manager import register_mcp_servers
from tools.mcp.runtime import shutdown_mcp_servers

# One JSON file per running container; ``log`` records every signal and unexpected call. A STUBBORN
# container ignores EOF and SIGTERM, so only a plain ``kill`` ends it, and as with the real CLI its
# ``run`` client stays until then.
_FAKE_DOCKER = textwrap.dedent('''\
    #!{python}
    import json, os, signal, subprocess, sys, time
    from pathlib import Path
    state, argv = Path({state!r}), sys.argv[1:]
    def log(*entry):
        with open({log!r}, "a") as f:
            print(*entry, file=f)
    if argv[0] == "run":
        labels = dict(argv[i + 1].split("=", 1) for i, a in enumerate(argv) if a == "--label")
        me, image = state / "mine", next(i for i, a in enumerate(argv) if a in ("STUBBORN", "POLITE"))
        signal.signal(signal.SIGTERM, lambda *_: log("client-signalled"))
        me.write_text(json.dumps(labels))
        subprocess.run([sys.executable, *argv[image + 1:]])
        if argv[image] == "POLITE":
            me.unlink()
        while me.exists():
            time.sleep(0.01)
    if argv[0] == "ps":
        key, _, value = argv[argv.index("--filter") + 1].removeprefix("label=").partition("=")
        for p in state.iterdir():
            if json.loads(p.read_text()).get(key) == value:
                print(p.name)
    if argv[0] == "inspect":
        for cid in argv[3:]:
            print(cid, json.loads((state / cid).read_text()).get("hermes-mcp-owner", ""))
    if argv[0] == "kill":
        log(*argv)
        for cid in argv[1:] if argv[1] != "--signal" else ():
            (state / cid).unlink()
    if argv[0] not in ("run", "ps", "inspect", "kill"):
        log("unexpected", *argv)
    ''')


@pytest.mark.skipif(os.name == "nt", reason="the fake docker CLI is a shebang script")
@pytest.mark.parametrize(("image", "eof_grace", "stop_calls"), [
    # Stopped during the client's teardown: the SDK never has to signal the client (2s after EOF).
    ("STUBBORN", 0, ["kill --signal TERM mine", "kill mine"]),
    # stdin closes first, and the wait ends with the server.
    ("POLITE", 600, []),
])
def test_a_connection_stops_its_own_and_dead_owners_containers_only(
    hermes_home, tmp_path: Path, monkeypatch, image, eof_grace, stop_calls,
) -> None:
    monkeypatch.setattr("tools.mcp.docker_containers._EOF_GRACE", eof_grace, raising=False)
    monkeypatch.setattr("tools.mcp.docker_containers._TERM_GRACE", 0, raising=False)
    log = tmp_path / "log"
    state = tmp_path / "containers"
    state.mkdir()
    docker = tmp_path / "docker"
    docker.write_text(_FAKE_DOCKER.format(python=sys.executable, state=str(state), log=str(log)), encoding="utf-8")
    docker.chmod(0o755)

    def owner(pid: int, birth: float, scope: str = _pid_scope()) -> str:
        return f"{pid}:{birth:.3f}:{scope}"

    gone = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    gone_birth = worker_birth(psutil.Process(gone.pid))
    gone.communicate()
    sibling = psutil.Process(os.getppid())
    keep = {
        "by-hand": {},
        "same-name-no-owner": {"hermes-mcp-server": "srv"},
        "live-sibling": {"hermes-mcp-server": "srv", "hermes-mcp-owner": owner(sibling.pid, worker_birth(sibling))},
        "other-host": {"hermes-mcp-server": "srv", "hermes-mcp-owner": owner(gone.pid, gone_birth, "elsewhere")},
        "other-server": {"hermes-mcp-server": "x", "hermes-mcp-owner": owner(gone.pid, gone_birth)},
    }
    orphan = {"orphan": {"hermes-mcp-server": "srv", "hermes-mcp-owner": owner(gone.pid, gone_birth)}}
    for name, labels in {**keep, **orphan}.items():
        (state / name).write_text(json.dumps(labels), encoding="utf-8")

    config = stdio_server_config(extra={"trust": "full"})
    config["args"] = ["run", "-i", "--rm", image, *config["args"]]
    config["command"] = str(docker)
    with reset_mcp_state():
        assert register_mcp_servers({"srv": config})
        assert {p.name for p in state.iterdir()} == {*keep, "mine"}
        shutdown_mcp_servers()
        assert {p.name for p in state.iterdir()} == set(keep)
    assert log.read_text(encoding="utf-8").splitlines() == ["kill orphan", *stop_calls]


@pytest.mark.parametrize(("command", "args", "cli"), [
    ("/usr/bin/docker", ["run", "-i", "img"], ["/usr/bin/docker"]),
    ("podman", ["run", "--init", "--name", "mine", "--cidfile", "f", "img"], ["podman"]),
    ("docker", ["--context", "remote", "container", "run", "img"], ["docker", "--context", "remote"]),
    ("docker", ["run", "-i", "hermes-mcp-server"], ["docker"]),
    ("docker", ["run", "--label", "hermes-mcp-server=mine", "img"], None),
    ("docker", ["run", "-lhermes-mcp-owner=mine", "img"], None),
    ("docker", ["exec", "-i", "ctr", "run"], None),
    ("docker", ["mcp", "gateway", "run"], None),
    ("npx", ["run", "img"], None),
])
def test_only_a_docker_run_argv_is_labelled_and_user_arguments_survive(command, args, cli) -> None:
    server, labelled = DockerRunServer.from_argv("srv", command, args, {})
    if cli is None:
        assert server is None and labelled is args
        return
    assert server is not None and server.cli == cli
    at = args.index("run") + 1
    added = len(labelled) - len(args)
    assert labelled[:at] + labelled[at + added:] == args
    assert labelled[at:at + added:2] == ["--label"] * 3
