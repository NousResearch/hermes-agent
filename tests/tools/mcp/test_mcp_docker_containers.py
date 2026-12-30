"""The container of a ``docker run`` MCP server ends with its connection, and nobody else's is touched."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest

from hermes_cli.mcp_config import _probe_single_server
from tests.tools.mcp.fixtures import reset_mcp_state, stdio_server_config
from tests.waiting import wait_until
from tools.mcp.docker_containers import ConnectionContainer
from tools.mcp.manager import register_mcp_servers
from tools.mcp.runtime import shutdown_mcp_servers

# One file per running container, holding its labels; ``log`` records every signal. A STUBBORN container ignores
# EOF and SIGTERM, so only a plain ``kill`` ends it, and as with the real CLI its ``run`` client stays until then.
_FAKE_DOCKER = textwrap.dedent('''\
    #!{python}
    import json, signal, subprocess, sys, time
    from pathlib import Path
    state, argv = Path({state!r}), sys.argv[1:]
    if argv[0] == "run":
        labels = [argv[i + 1] for i, a in enumerate(argv) if a == "--label"]
        me, image = state / "mine", next(i for i, a in enumerate(argv) if a in ("STUBBORN", "POLITE"))
        signal.signal(signal.SIGTERM, lambda *_: None)
        me.write_text(json.dumps(labels))
        subprocess.run(argv[image + 1:])
        if argv[image] == "POLITE":
            me.unlink()
        give_up = time.monotonic() + 60
        while me.exists() and time.monotonic() < give_up:
            time.sleep(0.01)
    elif argv[0] == "ps":
        wanted = argv[argv.index("--filter") + 1].removeprefix("label=")
        print(*(p.name + " running" for p in state.iterdir() if wanted in json.loads(p.read_text())), sep="\\n")
    else:
        with open({log!r}, "a") as f:
            print(*argv, file=f)
        for cid in argv[1:] if argv[1] != "--signal" else ():
            (state / cid).unlink()
    ''')
_OTHERS = {"by-hand": [], "another-hermes": ["hermes-mcp-connection=0123456789abcdef"]}


@pytest.fixture
def docker(hermes_home, tmp_path: Path):
    state, log, cli = tmp_path / "containers", tmp_path / "log", tmp_path / "docker"
    state.mkdir()
    log.touch()
    for name, labels in _OTHERS.items():
        (state / name).write_text(json.dumps(labels), encoding="utf-8")
    cli.write_text(_FAKE_DOCKER.format(python=sys.executable, state=str(state), log=str(log)), encoding="utf-8")
    cli.chmod(0o755)
    with reset_mcp_state():
        yield cli, lambda: {p.name for p in state.iterdir()}, lambda: log.read_text(encoding="utf-8").splitlines()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("image", "signals"), [("STUBBORN", ["kill --signal TERM mine", "kill mine"]), ("POLITE", [])])
def test_a_closed_connection_ends_its_own_container_only(docker, image, signals) -> None:
    cli, running, log = docker
    server = stdio_server_config(extra={"trust": "full"})
    assert register_mcp_servers({"srv": {**server, "command": str(cli), "args": ["run", "-i", image, server["command"], *server["args"]]}})
    assert running() == {*_OTHERS, "mine"}
    shutdown_mcp_servers()
    assert running() == set(_OTHERS)
    assert log() == signals


@pytest.mark.platforms("posix")
def test_a_connect_that_times_out_still_ends_its_container(docker) -> None:
    """The loop is torn down around the unfinished connection; the container's stop outlives it."""
    cli, running, _log = docker
    hang = {"command": str(cli), "args": ["run", "-i", "STUBBORN", sys.executable, "-c", "import time; time.sleep(600)"]}
    with pytest.raises(TimeoutError):
        _probe_single_server("srv", hang, connect_timeout=3)
    wait_until(lambda: running() == set(_OTHERS), timeout=30)


@pytest.mark.parametrize(("command", "args", "cli"), [
    ("/usr/bin/docker", ["run", "-i", "img"], ["/usr/bin/docker"]),
    ("podman", ["run", "--init", "--name", "mine", "--cidfile", "f", "img"], ["podman"]),
    ("docker", ["--context", "remote", "container", "run", "img"], ["docker", "--context", "remote"]),
    ("docker", ["exec", "-i", "ctr", "run"], None),
    ("docker", ["mcp", "gateway", "run"], None),
    ("npx", ["run", "img"], None),
])
def test_only_a_docker_run_command_is_labelled_and_user_arguments_survive(command, args, cli) -> None:
    container = ConnectionContainer.of("srv", command, args, {}, None)
    if cli is None:
        assert container is None
        return
    assert container is not None and container._cli == cli
    at = args.index("run") + 1
    assert container.args == [*args[:at], "--label", container.label, *args[at:]]
